use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::nn::{BrainFile, GenerationMetrics, NeuralNet};
use crate::physics::{
    reflect_y, speed_for_level, AirHockeyEnv, ScriptedBot, Side, Vec2, FIXED_DT, GOAL_HALF_H,
    HALF_W, OVERDRIVE_SPEED_THRESHOLD,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingSpeedPreset {
    Rapid,
    Balanced,
    ProDeep,
}

impl TrainingSpeedPreset {
    pub fn label(self) -> &'static str {
        match self {
            TrainingSpeedPreset::Rapid => "RAPID",
            TrainingSpeedPreset::Balanced => "BALANCED",
            TrainingSpeedPreset::ProDeep => "PRO DEEP",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainerConfig {
    pub speed_preset: TrainingSpeedPreset,
    pub population_size: usize, // Total antithetic rollouts (pairs * 2)
    pub learning_rate: f32,     // AdamW base step size
    pub base_sigma: f32,        // Exploration noise std-dev
    pub match_ticks: u32,       // Simulation ticks per scenario bout
    pub matches_per_eval: usize,
    pub self_play_ratio: f32,
    pub adaptive_sigma: bool,
}

impl TrainerConfig {
    pub fn from_preset(preset: TrainingSpeedPreset) -> Self {
        match preset {
            TrainingSpeedPreset::Rapid => Self {
                speed_preset: preset,
                population_size: 64, // 32 antithetic pairs
                learning_rate: 0.048,
                base_sigma: 0.088,
                match_ticks: 320,
                matches_per_eval: 6,
                self_play_ratio: 0.35,
                adaptive_sigma: true,
            },
            TrainingSpeedPreset::Balanced => Self {
                speed_preset: preset,
                population_size: 96, // 48 antithetic pairs
                learning_rate: 0.034,
                base_sigma: 0.074,
                match_ticks: 420,
                matches_per_eval: 8,
                self_play_ratio: 0.40,
                adaptive_sigma: true,
            },
            TrainingSpeedPreset::ProDeep => Self {
                speed_preset: preset,
                population_size: 144, // 72 antithetic pairs — ultra-low-variance gradients for deep nets
                learning_rate: 0.026,
                base_sigma: 0.064,
                match_ticks: 480,
                matches_per_eval: 8,
                self_play_ratio: 0.45,
                adaptive_sigma: true,
            },
        }
    }
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self::from_preset(TrainingSpeedPreset::Balanced)
    }
}

#[derive(Clone, Debug)]
pub struct TrainingSnapshot {
    pub brain_id: String,
    pub champion: NeuralNet,
    pub top_elites: Vec<NeuralNet>,
    pub hall_of_fame: Vec<NeuralNet>,
    pub generation: u64,
    pub total_matches: u64,
    pub elo: f32,
    pub best_fitness: f32,
    pub benchmark_win_rate: f32,
    pub avg_goals_for: f32,
    pub avg_goals_against: f32,
    pub gens_per_sec: f32,
    pub matches_per_sec: f32,
    pub current_sigma: f32,
    pub curriculum_level: f32,
    pub history: Vec<GenerationMetrics>,
    pub version: u64,
}

#[derive(Clone, Copy)]
struct EvalStats {
    fitness: f32,
    goals_for: f32,
    goals_against: f32,
    touches: f32,
    saves: f32,
}

#[derive(Clone)]
enum ScenarioOpponent {
    Scripted(ScriptedBot),
    HofIdx(usize),
}

#[derive(Clone)]
struct ScenarioSpec {
    puck_pos: Vec2,
    puck_vel: Vec2,
    left_y: f32,
    right_y: f32,
    init_speed_level: u32,
    init_last_speed_touch: Option<Side>,
    init_breaker_by: Option<Side>,
    init_right_disabled: f32,
    opponent: ScenarioOpponent,
}

pub struct TrainerHandle {
    running: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    config: Arc<Mutex<TrainerConfig>>,
    snapshot: Arc<Mutex<TrainingSnapshot>>,
    thread: Option<JoinHandle<()>>,
}

impl TrainerHandle {
    pub fn start_from_brain(brain: &BrainFile, config: TrainerConfig) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let config_arc = Arc::new(Mutex::new(config.clone()));

        let last_m = brain.history.last();
        let initial_snapshot = TrainingSnapshot {
            brain_id: brain.id.clone(),
            champion: brain.net.clone(),
            top_elites: vec![brain.net.clone()],
            hall_of_fame: brain.hall_of_fame.clone(),
            generation: brain.generation,
            total_matches: brain.total_matches,
            elo: brain.elo,
            best_fitness: brain.best_fitness,
            benchmark_win_rate: brain.benchmark_win_rate,
            avg_goals_for: last_m.map(|m| m.avg_goals_for).unwrap_or(0.0),
            avg_goals_against: last_m.map(|m| m.avg_goals_against).unwrap_or(0.0),
            gens_per_sec: 0.0,
            matches_per_sec: 0.0,
            current_sigma: config.base_sigma,
            curriculum_level: ((brain.elo - 900.0) / 900.0).clamp(0.22, 0.98),
            history: brain.history.clone(),
            version: 0,
        };
        let snapshot_arc = Arc::new(Mutex::new(initial_snapshot));

        let r_clone = Arc::clone(&running);
        let s_clone = Arc::clone(&stop_flag);
        let c_clone = Arc::clone(&config_arc);
        let snap_clone = Arc::clone(&snapshot_arc);
        let seed_brain = brain.clone();

        let thread = thread::spawn(move || {
            trainer_loop(seed_brain, r_clone, s_clone, c_clone, snap_clone);
        });

        Self {
            running,
            stop_flag,
            config: config_arc,
            snapshot: snapshot_arc,
            thread: Some(thread),
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn set_running(&self, run: bool) {
        self.running.store(run, Ordering::Relaxed);
    }

    pub fn update_config(&self, cfg: TrainerConfig) {
        if let Ok(mut guard) = self.config.lock() {
            *guard = cfg;
        }
    }

    pub fn snapshot(&self) -> TrainingSnapshot {
        self.snapshot.lock().unwrap().clone()
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TrainerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// High-throughput Antithetic OpenAI-ES + AdamW + Gradient Clipping + Common Random Numbers,
/// featuring Overdrive Breaker Parry drills, Disabled-Enemy Punish drills, and Hall-of-Fame Self-Play.
fn trainer_loop(
    seed_brain: BrainFile,
    running: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    config_arc: Arc<Mutex<TrainerConfig>>,
    snapshot_arc: Arc<Mutex<TrainingSnapshot>>,
) {
    let mut rng = SmallRng::from_os_rng();

    let mut center_net = seed_brain.net.clone();
    let mut theta = center_net.to_flat_params();
    let dim = theta.len();

    // AdamW optimizer moments
    let mut adam_m = vec![0.0_f32; dim];
    let mut adam_v = vec![0.0_f32; dim];
    let mut adam_step: u64 = 0;

    let mut generation = seed_brain.generation;
    let mut total_matches = seed_brain.total_matches;
    let mut hall_of_fame = seed_brain.hall_of_fame.clone();
    if hall_of_fame.is_empty() && generation > 0 {
        hall_of_fame.push(center_net.clone());
    }

    let mut best_ever_elo = seed_brain.elo;
    let mut best_champion_net = center_net.clone();
    let mut best_champion_theta = theta.clone();
    let mut dip_streak: u32 = 0;
    let mut stagnation_gens: u32 = 0;
    let mut polish_factor: f32 = 1.0;
    let mut current_elo = seed_brain.elo;
    let mut current_bench_wr = seed_brain.benchmark_win_rate;
    let mut history = seed_brain.history;
    let mut version: u64 = 0;
    let mut smoothed_gps = 0.0_f32;

    while !stop_flag.load(Ordering::Relaxed) {
        if !running.load(Ordering::Relaxed) {
            thread::sleep(std::time::Duration::from_millis(25));
            continue;
        }

        let gen_start = Instant::now();
        let cfg = config_arc.lock().unwrap().clone();
        generation += 1;
        adam_step += 1;
        stagnation_gens += 1;

        // Progressive opponent curriculum scaled cleanly across Novice -> Club -> Pro -> Apex
        let curriculum_level = ((current_elo - 880.0) / 1020.0).clamp(0.20, 0.98);
        // Dimension-aware exploration scaling stabilizes both compact (600p) and titan (3300p) nets
        let dim_scale = (950.0 / (dim as f32).max(250.0)).powf(0.22).clamp(0.65, 1.12);
        let sigma = if cfg.adaptive_sigma {
            (cfg.base_sigma * dim_scale * polish_factor * (1.14 - 0.50 * curriculum_level))
                .clamp(0.025, 0.20)
        } else {
            cfg.base_sigma * dim_scale
        };

        // 1. Build ONE shared batch of diverse scenarios (Common Random Numbers!)
        let scenarios = build_scenario_batch(
            cfg.matches_per_eval.max(2),
            curriculum_level,
            hall_of_fame.len(),
            cfg.self_play_ratio,
            &mut rng,
        );

        // 2. Parallel antithetic pair rollouts across all hardware CPU cores
        let num_pairs = (cfg.population_size / 2).max(8);
        let pair_seeds: Vec<u64> = (0..num_pairs).map(|_| rng.random()).collect();
        let hof_ref = &hall_of_fame;
        let center_ref = &center_net;

        let pair_results: Vec<(Vec<f32>, EvalStats, EvalStats)> = pair_seeds
            .par_iter()
            .map(|&seed| {
                let mut prng = SmallRng::seed_from_u64(seed);
                let mut eps = Vec::with_capacity(dim);
                for _ in 0..dim {
                    eps.push(sample_standard_normal(&mut prng));
                }
                let net_pos = center_ref.clone_perturbed(&eps, sigma);
                let net_neg = center_ref.clone_perturbed(&eps, -sigma);
                let stats_pos =
                    evaluate_on_batch(&net_pos, &scenarios, hof_ref, cfg.match_ticks, generation);
                let stats_neg =
                    evaluate_on_batch(&net_neg, &scenarios, hof_ref, cfg.match_ticks, generation);
                (eps, stats_pos, stats_neg)
            })
            .collect();

        let total_rollouts = num_pairs * 2;
        let matches_this_gen = (total_rollouts * scenarios.len()) as u64;
        total_matches += matches_this_gen;

        // 3. Exact symmetric Centered Rank Shaping (Salimans et al., OpenAI-ES)
        // Preserves full antithetic pair variance reduction across every single pair!
        let mut flat_fits = Vec::with_capacity(total_rollouts);
        for (_, sp, sn) in &pair_results {
            flat_fits.push(sp.fitness);
            flat_fits.push(sn.fitness);
        }
        let utilities = compute_centered_ranks(&flat_fits);

        // 4. Antithetic gradient estimate + L2 gradient norm clipping
        let mut grad = vec![0.0_f32; dim];
        let norm_factor = 1.0 / (num_pairs as f32 * sigma.max(1e-4));
        for (pair_idx, (eps, _, _)) in pair_results.iter().enumerate() {
            let r_pos = utilities[pair_idx * 2];
            let r_neg = utilities[pair_idx * 2 + 1];
            let diff = (r_pos - r_neg) * norm_factor;
            if diff.abs() > 1e-8 {
                for j in 0..dim {
                    grad[j] += diff * eps[j];
                }
            }
        }

        let grad_norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        let max_grad_norm = 3.5_f32 * (dim as f32 / 900.0).sqrt().max(1.0);
        if grad_norm > max_grad_norm {
            let scale = max_grad_norm / grad_norm;
            for g in &mut grad {
                *g *= scale;
            }
        }

        // 5. AdamW step with smooth skill-based annealing
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps_adam = 1e-8_f32;
        let bc1 = 1.0 - beta1.powi(adam_step.min(10_000) as i32);
        let bc2 = 1.0 - beta2.powi(adam_step.min(10_000) as i32);
        let lr = cfg.learning_rate * polish_factor * (1.0 - 0.50 * curriculum_level).max(0.28);
        let weight_decay = 0.0015_f32;

        let mut step_norm_sq = 0.0_f32;
        for j in 0..dim {
            let g = grad[j];
            adam_m[j] = beta1 * adam_m[j] + (1.0 - beta1) * g;
            adam_v[j] = beta2 * adam_v[j] + (1.0 - beta2) * g * g;
            let m_hat = adam_m[j] / bc1;
            let v_hat = adam_v[j] / bc2;
            let delta = lr * (m_hat / (v_hat.sqrt() + eps_adam) - weight_decay * theta[j]);
            theta[j] = (theta[j] + delta).clamp(-4.8, 4.8);
            step_norm_sq += delta * delta;
        }
        center_net.load_flat_params(&theta);

        // Generation telemetry
        let mut sorted_fits = flat_fits.clone();
        sorted_fits.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let best_fit = sorted_fits[0];
        let top10_n = (total_rollouts / 10).max(1);
        let top10_fit: f32 = sorted_fits[..top10_n].iter().sum::<f32>() / top10_n as f32;
        let mean_fit: f32 = flat_fits.iter().sum::<f32>() / total_rollouts as f32;
        let min_fit = *sorted_fits.last().unwrap();

        let mut gf_sum = 0.0_f32;
        let mut ga_sum = 0.0_f32;
        let mut touch_sum = 0.0_f32;
        let mut save_sum = 0.0_f32;
        for (_, sp, sn) in &pair_results {
            gf_sum += sp.goals_for + sn.goals_for;
            ga_sum += sp.goals_against + sn.goals_against;
            touch_sum += sp.touches + sn.touches;
            save_sum += sp.saves + sn.saves;
        }
        let inv_r = 1.0 / total_rollouts as f32;
        let avg_gf = gf_sum * inv_r;
        let avg_ga = ga_sum * inv_r;
        let avg_touches = touch_sum * inv_r;
        let avg_saves = save_sum * inv_r;
        let diversity = (step_norm_sq / dim as f32).sqrt() * 10.0 + sigma;

        // 6. Honest 10-bout benchmark (Novice, Club, Pro, Apex + Breaker Parry survival)
        if generation == 1 || generation % 5 == 0 {
            let (bench_elo, bench_wr, _, _) = run_benchmark_elo(&center_net);
            if generation == 1 {
                current_elo = bench_elo;
                best_ever_elo = bench_elo;
                best_champion_net = center_net.clone();
                best_champion_theta = theta.clone();
            } else {
                current_elo = current_elo * 0.30 + bench_elo * 0.70;
            }
            current_bench_wr = bench_wr;

            if bench_elo >= best_ever_elo {
                let prev_best = best_ever_elo;
                best_ever_elo = bench_elo;
                best_champion_net = center_net.clone();
                best_champion_theta = theta.clone();
                dip_streak = 0;
                stagnation_gens = 0;
                polish_factor = (polish_factor * 0.96 + 0.04).clamp(0.55, 1.15);

                if bench_elo > prev_best + 20.0 || hall_of_fame.len() < 5 {
                    hall_of_fame.push(center_net.clone());
                    if hall_of_fame.len() > 12 {
                        hall_of_fame.remove(1);
                    }
                }
            } else if bench_elo < best_ever_elo - 160.0 {
                // Only rescue if policy genuinely collapses; never choke healthy exploration!
                dip_streak += 1;
                if dip_streak >= 4 {
                    for j in 0..dim {
                        theta[j] = theta[j] * 0.50 + best_champion_theta[j] * 0.50;
                        adam_m[j] *= 0.4;
                    }
                    center_net.load_flat_params(&theta);
                    dip_streak = 0;
                }
            } else {
                dip_streak = 0;
                if stagnation_gens > 110 {
                    polish_factor = 1.15;
                    stagnation_gens = 0;
                } else if stagnation_gens > 45 {
                    polish_factor = (polish_factor * 0.92).max(0.55);
                }
            }
        }

        let elapsed = gen_start.elapsed().as_secs_f32().max(0.0005);
        let inst_gps = 1.0 / elapsed;
        smoothed_gps = if smoothed_gps <= 0.01 {
            inst_gps
        } else {
            smoothed_gps * 0.8 + inst_gps * 0.2
        };

        let metrics = GenerationMetrics {
            generation,
            best_fitness: best_fit,
            top10_fitness: top10_fit,
            mean_fitness: mean_fit,
            min_fitness: min_fit,
            elo: best_ever_elo.max(current_elo),
            benchmark_win_rate: current_bench_wr,
            avg_goals_for: avg_gf,
            avg_goals_against: avg_ga,
            avg_touches,
            avg_saves,
            population_diversity: diversity,
            mutation_sigma: sigma,
            curriculum_level,
            gens_per_sec: smoothed_gps,
        };

        history.push(metrics);
        if history.len() > 4000 {
            let mut compacted = Vec::with_capacity(2200);
            for (i, item) in history.iter().enumerate() {
                if i < 3000 {
                    if i % 2 == 0 {
                        compacted.push(item.clone());
                    }
                } else {
                    compacted.push(item.clone());
                }
            }
            history = compacted;
        }

        let mut ranked_candidates: Vec<(f32, usize, bool)> = Vec::with_capacity(total_rollouts);
        for (pi, (_, sp, sn)) in pair_results.iter().enumerate() {
            ranked_candidates.push((sp.fitness, pi, true));
            ranked_candidates.push((sn.fitness, pi, false));
        }
        ranked_candidates
            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut top_elites = Vec::with_capacity(9);
        top_elites.push(best_champion_net.clone());
        for &(_, pi, is_pos) in ranked_candidates.iter().take(8) {
            let s = if is_pos { sigma } else { -sigma };
            top_elites.push(center_net.clone_perturbed(&pair_results[pi].0, s));
        }

        version += 1;
        if let Ok(mut snap) = snapshot_arc.lock() {
            snap.champion = best_champion_net.clone();
            snap.top_elites = top_elites;
            snap.hall_of_fame = hall_of_fame.clone();
            snap.generation = generation;
            snap.total_matches = total_matches;
            snap.elo = best_ever_elo.max(current_elo);
            snap.best_fitness = best_fit;
            snap.benchmark_win_rate = current_bench_wr;
            snap.avg_goals_for = avg_gf;
            snap.avg_goals_against = avg_ga;
            snap.gens_per_sec = smoothed_gps;
            snap.matches_per_sec = smoothed_gps * matches_this_gen as f32;
            snap.current_sigma = sigma;
            snap.curriculum_level = curriculum_level;
            snap.history = history.clone();
            snap.version = version;
        }
    }
}

fn build_scenario_batch(
    count: usize,
    curriculum: f32,
    hof_len: usize,
    self_play_ratio: f32,
    rng: &mut impl Rng,
) -> Vec<ScenarioSpec> {
    let mut batch = Vec::with_capacity(count);
    for idx in 0..count {
        let opponent = if hof_len > 0 && idx >= 4 && rng.random::<f32>() < self_play_ratio {
            ScenarioOpponent::HofIdx(rng.random_range(0..hof_len))
        } else {
            let opp_skill = match idx % 4 {
                0 => (curriculum * 0.80).clamp(0.20, 0.90),
                1 => curriculum.clamp(0.26, 0.96),
                2 => (curriculum * 1.08).clamp(0.32, 0.98),
                _ => (curriculum * 0.95).clamp(0.28, 0.96),
            };
            ScenarioOpponent::Scripted(ScriptedBot {
                skill: opp_skill,
                aggression: (0.45 + 0.50 * opp_skill).clamp(0.4, 0.96),
            })
        };

        let spec = match idx % 8 {
            0 => {
                // S0: Open Attack & Corner Aiming (puck on Left half, defender active)
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(-0.42..-0.10), rng.random_range(-0.38..0.38)),
                    puck_vel: Vec2::new(rng.random_range(-0.45..0.10), rng.random_range(-0.35..0.35)),
                    left_y: rng.random_range(-0.22..0.22),
                    right_y: rng.random_range(-0.22..0.22),
                    init_speed_level: rng.random_range(0..=6),
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            1 => {
                // S1: Fast Incoming Corner Snipe Defense (tests GOAL Y reading!)
                let target_y = rng.random_range(-GOAL_HALF_H * 0.95..GOAL_HALF_H * 0.95);
                let start_x = rng.random_range(0.18..0.55);
                let start_y = rng.random_range(-0.44..0.44);
                let lvl = rng.random_range(4..=14);
                let speed = speed_for_level(lvl) * 0.92;
                let dir = Vec2::new(-HALF_W - start_x, target_y - start_y).normalized();
                ScenarioSpec {
                    puck_pos: Vec2::new(start_x, start_y),
                    puck_vel: Vec2::new(dir.x * speed, dir.y * speed),
                    left_y: rng.random_range(-0.24..0.24),
                    right_y: 0.0,
                    init_speed_level: lvl,
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            2 => {
                // S2: Steep Wall Bank Rebound (tests bounce-aware INTERCEPT Y!)
                let top = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                let lvl = rng.random_range(4..=12);
                let spd = speed_for_level(lvl) * 0.9;
                let dir = Vec2::new(rng.random_range(-1.4..-0.7), -top * rng.random_range(0.9..1.5))
                    .normalized();
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(-0.05..0.42), top * 0.44),
                    puck_vel: Vec2::new(dir.x * spd, dir.y * spd),
                    left_y: -top * 0.14,
                    right_y: 0.0,
                    init_speed_level: lvl,
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            3 => {
                // S3: Classic Stationary Center Face-Off (SPD 0 human game opening!)
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(-0.08..0.06), rng.random_range(-0.12..0.12)),
                    puck_vel: Vec2::new(rng.random_range(-0.20..0.15), rng.random_range(-0.20..0.20)),
                    left_y: 0.0,
                    right_y: 0.0,
                    init_speed_level: 0,
                    init_last_speed_touch: None,
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            4 => {
                // S4: High-Speed Rally near Overdrive (SPD 16-20 -> teaches Click-Hit to arm Breaker!)
                let lvl = rng.random_range(16..=20);
                let spd = speed_for_level(lvl) * 0.88;
                let dir = Vec2::new(-1.0, rng.random_range(-0.35..0.35)).normalized();
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(0.05..0.35), rng.random_range(-0.28..0.28)),
                    puck_vel: Vec2::new(dir.x * spd, dir.y * spd),
                    left_y: rng.random_range(-0.18..0.18),
                    right_y: rng.random_range(-0.18..0.18),
                    init_speed_level: lvl,
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            5 => {
                // S5: LETHAL INCOMING OVERDRIVE BREAKER (SPD 20-24!! Must Click-Hit Parry or get DISABLED!)
                let lvl = rng.random_range(OVERDRIVE_SPEED_THRESHOLD..=OVERDRIVE_SPEED_THRESHOLD + 4);
                let spd = speed_for_level(lvl);
                let target_y = rng.random_range(-GOAL_HALF_H * 0.85..GOAL_HALF_H * 0.85);
                let start_x = rng.random_range(0.30..0.62);
                let start_y = rng.random_range(-0.30..0.30);
                let dir = Vec2::new(-HALF_W - start_x, target_y - start_y).normalized();
                ScenarioSpec {
                    puck_pos: Vec2::new(start_x, start_y),
                    puck_vel: Vec2::new(dir.x * spd, dir.y * spd),
                    left_y: rng.random_range(-0.15..0.15),
                    right_y: 0.0,
                    init_speed_level: lvl,
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: Some(Side::Right),
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
            6 => {
                // S6: Guard-Break Punish Drill (Enemy disabled -> finish immediately into open net!)
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(-0.35..-0.05), rng.random_range(-0.30..0.30)),
                    puck_vel: Vec2::new(rng.random_range(-0.5..0.2), rng.random_range(-0.3..0.3)),
                    left_y: 0.0,
                    right_y: rng.random_range(-0.18..0.18),
                    init_speed_level: 10,
                    init_last_speed_touch: Some(Side::Right),
                    init_breaker_by: None,
                    init_right_disabled: 2.0,
                    opponent,
                }
            }
            _ => {
                // S7: Full Dynamic Midfield Duel vs Hall-of-Fame / Strong Sparring Rival
                let dir_x = if rng.random_bool(0.5) { -0.8 } else { 0.8 };
                ScenarioSpec {
                    puck_pos: Vec2::new(rng.random_range(-0.10..0.10), rng.random_range(-0.24..0.24)),
                    puck_vel: Vec2::new(dir_x, rng.random_range(-0.65..0.65)),
                    left_y: 0.0,
                    right_y: 0.0,
                    init_speed_level: rng.random_range(0..=8),
                    init_last_speed_touch: None,
                    init_breaker_by: None,
                    init_right_disabled: 0.0,
                    opponent,
                }
            }
        };
        batch.push(spec);
    }
    batch
}

fn evaluate_on_batch(
    net: &NeuralNet,
    scenarios: &[ScenarioSpec],
    hof: &[NeuralNet],
    match_ticks: u32,
    generation: u64,
) -> EvalStats {
    let mut total_fit = 0.0_f32;
    let mut total_gf = 0.0_f32;
    let mut total_ga = 0.0_f32;
    let mut total_touches = 0.0_f32;
    let mut total_saves = 0.0_f32;

    // Shaping fades cleanly to 0.08 in late generations so pure winning, corner-sniping,
    // and SPD 20+ Breaker mastery completely dominate at high Elo!
    let shaping_scale = (1.0 - (generation as f32 / 260.0)).clamp(0.08, 1.0);

    for sc in scenarios {
        let mut env = AirHockeyEnv::new(false);
        env.reset_match();
        env.left.pos = Vec2::new(-0.78, sc.left_y);
        env.right.pos = Vec2::new(0.78, sc.right_y);
        env.puck.pos = sc.puck_pos;
        env.puck.vel = sc.puck_vel;
        env.speed_level = sc.init_speed_level;
        env.last_speed_touch = sc.init_last_speed_touch;
        env.last_touch = sc.init_last_speed_touch;
        env.overdrive_armed_by = sc.init_breaker_by;
        env.right_disabled_timer = sc.init_right_disabled;

        let mut fit = 0.0_f32;
        let mut touches = 0u32;
        let mut saves = 0u32;
        let mut strike_cap = 0.0_f32;
        let mut power_strikes = 0u32;

        for tick in 0..match_ticks {
            let obs_l = env.observe(Side::Left);
            let (vel_l, strike_l) =
                AirHockeyEnv::action_to_world_cmd(Side::Left, net.forward_fast(&obs_l));

            let (vel_r, strike_r) = match sc.opponent {
                ScenarioOpponent::Scripted(bot) => bot.decide_cmd(&env, Side::Right),
                ScenarioOpponent::HofIdx(i) => {
                    if let Some(opp_net) = hof.get(i) {
                        let obs_r = env.observe(Side::Right);
                        AirHockeyEnv::action_to_world_cmd(Side::Right, opp_net.forward_fast(&obs_r))
                    } else {
                        ScriptedBot::PRO.decide_cmd(&env, Side::Right)
                    }
                }
            };

            let ev = env.step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, true);

            // 1. Overdrive Guard-Break & Breaker Parry Rewards (HUGE strategic payoff!)
            if ev.disabled_player == Some(Side::Right) {
                fit += 120.0; // Shattered enemy guard!
            } else if ev.disabled_player == Some(Side::Left) {
                fit -= 105.0; // Failed to parry enemy SPD 20+ Breaker!
            }

            if ev.power_strike_by == Some(Side::Left) {
                if ev.power_strike_parry {
                    fit += 75.0; // Nailed a Clutch Breaker Parry!
                } else if power_strikes < 5 {
                    power_strikes += 1;
                    fit += if ev.power_strike_armed_breaker { 42.0 } else { 20.0 };
                }
            } else if ev.strike_armed_by == Some(Side::Left) {
                // Use time-to-contact (ETA) instead of raw distance so the AI is NEVER penalized
                // for clicking early enough to parry a blazing-fast SPD 20+ Breaker!
                let dx = env.puck.pos.x - env.left.pos.x;
                let dy = env.puck.pos.y - env.left.pos.y;
                let dist = (dx * dx + dy * dy).sqrt();
                let closing = if dist > 1e-4 {
                    (-(dx * (env.puck.vel.x - env.left.vel.x)
                        + dy * (env.puck.vel.y - env.left.vel.y))
                        / dist)
                        .max(0.2)
                } else {
                    1.0
                };
                let eta = (dist - 0.116).max(0.0) / closing;
                if eta > 0.24 && dist > 0.34 {
                    fit -= 0.70;
                }
            }

            // 2. Clean Forward Shot, Bank-Shot & Open-Corner Sniping Reward
            if ev.left_hit_puck {
                touches += 1;
                if env.puck.vel.x > 0.25 && strike_cap < 58.0 {
                    let speed_term = ev.left_shot_speed * 4.2;
                    let t_goal =
                        ((HALF_W - env.puck.pos.x) / env.puck.vel.x.max(0.1)).clamp(0.0, 2.8);
                    let raw_y = env.puck.pos.y + env.puck.vel.y * t_goal;
                    let banked = raw_y.abs() > (crate::physics::HALF_H - crate::physics::PUCK_RADIUS);
                    let y_at_goal = reflect_y(raw_y);
                    let aim_term = if y_at_goal.abs() < GOAL_HALF_H * 1.05 {
                        // Big reward for sniping open corners away from opponent + bank-shot bonus!
                        let open_sep = (y_at_goal - env.right.pos.y).abs();
                        12.0 + (open_sep * 20.0).min(12.0) + if banked { 6.0 } else { 0.0 }
                    } else if y_at_goal.abs() < GOAL_HALF_H * 1.6 {
                        3.5
                    } else {
                        0.5
                    };
                    let r = (speed_term + aim_term).min(28.0);
                    fit += r;
                    strike_cap += r;
                }
            }

            // 3. Defensive Save Reward
            if ev.left_saved && saves < 4 {
                saves += 1;
                fit += 18.0;
            }

            // 4. Goal Rewards (strongly incentivize decisive offensive finishing!)
            if let Some(scorer) = ev.scored_by {
                match scorer {
                    Side::Left => {
                        let speed_bonus = 45.0 * (1.0 - tick as f32 / match_ticks as f32);
                        fit += 260.0 + speed_bonus;
                    }
                    Side::Right => {
                        fit -= 210.0;
                    }
                }
            }

            // 5. Dense Tactical Shaping (bounce-aware intercept + attack alignment + recovery)
            if tick % 2 == 0 {
                let px = env.puck.pos.x;
                let py = env.puck.pos.y;
                let mx = env.left.pos.x;
                let my = env.left.pos.y;

                if env.puck.vel.x < -0.25 && px > mx {
                    let t_hit = ((mx - px) / env.puck.vel.x).clamp(0.0, 1.0);
                    let pred_y = reflect_y(py + env.puck.vel.y * t_hit);
                    let err_y = (my - pred_y).abs();
                    fit += (0.40 - err_y).clamp(-0.30, 0.40) * 0.44 * shaping_scale;
                } else if px <= 0.10 {
                    let target_x = (px - 0.04).clamp(-HALF_W + 0.10, -0.08);
                    let d = ((mx - target_x).powi(2) + (my - py).powi(2)).sqrt();
                    fit += (0.55 - d).clamp(-0.35, 0.55) * 0.30 * shaping_scale;
                    if px < mx - 0.05 {
                        fit -= 0.12 * shaping_scale;
                    }
                } else {
                    let ideal_x = -0.82;
                    let ideal_y = (py * 0.48).clamp(-GOAL_HALF_H * 0.95, GOAL_HALF_H * 0.95);
                    let d = ((mx - ideal_x).powi(2) + (my - ideal_y).powi(2)).sqrt();
                    fit += (0.45 - d).clamp(-0.25, 0.45) * 0.18 * shaping_scale;
                }
            }
        }

        // Bout win margin bonus + subtle passive 0-0 draw penalty so AI actively attacks!
        if env.score_left > env.score_right {
            fit += 75.0;
        } else if env.score_left < env.score_right {
            fit -= 55.0;
        } else if env.score_left == 0 {
            fit -= 22.0;
        }

        total_fit += fit;
        total_gf += env.score_left as f32;
        total_ga += env.score_right as f32;
        total_touches += touches as f32;
        total_saves += saves as f32;
    }

    let inv = 1.0 / scenarios.len().max(1) as f32;
    EvalStats {
        fitness: total_fit * inv,
        goals_for: total_gf * inv,
        goals_against: total_ga * inv,
        touches: total_touches * inv,
        saves: total_saves * inv,
    }
}

/// Symmetric centered rank shaping in [-0.5, +0.5] (Salimans et al., OpenAI-ES).
fn compute_centered_ranks(values: &[f32]) -> Vec<f32> {
    let n = values.len();
    if n <= 1 {
        return vec![0.0; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut ranks = vec![0.0_f32; n];
    let denom = (n - 1) as f32;
    for (rank, &idx) in order.iter().enumerate() {
        ranks[idx] = (rank as f32 / denom) - 0.5;
    }
    ranks
}

#[inline]
fn sample_standard_normal(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.random_range(1e-6_f32..1.0_f32);
    let u2: f32 = rng.random_range(0.0_f32..std::f32::consts::TAU);
    (-2.0 * u1.ln()).sqrt() * u2.cos()
}

/// Honest 10-bout deterministic benchmark across Novice, Club, Pro, AND Apex bots,
/// including corner snipes, bank rebounds, center face-offs, and SPD 20+ Breaker parries!
/// Returns `(elo, win_rate, avg_goals_for, avg_goals_against)`.
pub fn run_benchmark_elo(net: &NeuralNet) -> (f32, f32, f32, f32) {
    // (bot, opp_elo, puck_pos, puck_vel, speed_lvl, breaker_by)
    let suite: [(ScriptedBot, f32, Vec2, Vec2, u32, Option<Side>); 10] = [
        // 2x Novice
        (ScriptedBot::NOVICE, 1050.0, Vec2::new(-0.28, 0.18), Vec2::new(-0.25, -0.15), 0, None),
        (ScriptedBot::NOVICE, 1050.0, Vec2::new(0.35, -0.26), Vec2::new(-1.80, 0.42), 4, None),
        // 2x Club
        (ScriptedBot::CLUB, 1320.0, Vec2::new(0.0, -0.15), Vec2::new(-0.95, 0.42), 4, None),
        (ScriptedBot::CLUB, 1320.0, Vec2::new(0.40, 0.28), Vec2::new(-2.15, -0.48), 8, None),
        // 3x Pro (including SPD 20 Breaker defense!)
        (ScriptedBot::PRO, 1600.0, Vec2::new(0.36, -0.30), Vec2::new(-2.45, 0.60), 10, None),
        (ScriptedBot::PRO, 1600.0, Vec2::new(0.22, 0.44), Vec2::new(-1.55, -1.35), 10, None),
        (ScriptedBot::PRO, 1600.0, Vec2::new(0.42, 0.18), Vec2::new(-4.35, -0.35), 20, Some(Side::Right)),
        // 3x Apex (top-tier corner snipe, bank shot, SPD 22 Breaker!)
        (ScriptedBot::APEX, 1850.0, Vec2::new(-0.18, 0.14), Vec2::new(0.55, -0.35), 6, None),
        (ScriptedBot::APEX, 1850.0, Vec2::new(0.45, -0.22), Vec2::new(-4.60, 0.50), 22, Some(Side::Right)),
        (ScriptedBot::APEX, 1850.0, Vec2::new(0.0, 0.0), Vec2::new(-0.40, 0.25), 0, None),
    ];

    let mut points = 0.0_f32;
    let mut weighted_elo = 0.0_f32;
    let mut gf_total = 0.0_f32;
    let mut ga_total = 0.0_f32;

    for &(bot, opp_elo, p_pos, p_vel, init_spd, breaker_by) in &suite {
        let mut env = AirHockeyEnv::new(false);
        env.reset_match();
        env.puck.pos = p_pos;
        env.puck.vel = p_vel;
        env.speed_level = init_spd;
        env.last_speed_touch = breaker_by.or(Some(Side::Right));
        env.last_touch = breaker_by.or(Some(Side::Right));
        env.overdrive_armed_by = breaker_by;

        let mut left_touches = 0u32;
        for _ in 0..600 {
            let obs_l = env.observe(Side::Left);
            let (vel_l, strike_l) =
                AirHockeyEnv::action_to_world_cmd(Side::Left, net.forward_fast(&obs_l));
            let (vel_r, strike_r) = bot.decide_cmd(&env, Side::Right);
            let ev = env.step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, true);
            if ev.left_hit_puck {
                left_touches += 1;
            }
        }

        let gf = env.score_left as f32;
        let ga = env.score_right as f32;
        gf_total += gf;
        ga_total += ga;

        let diff = gf - ga;
        let score = if diff > 0.0 {
            1.0
        } else if diff == 0.0 {
            if left_touches >= 2 { 0.45 } else { 0.10 }
        } else {
            0.0
        };
        points += score;
        let perf = opp_elo + (score - 0.5) * 620.0 + (diff.clamp(-4.0, 4.0) * 36.0);
        weighted_elo += perf;
    }

    let n = suite.len() as f32;
    let elo = (weighted_elo / n).clamp(800.0, 2200.0);
    (elo, points / n, gf_total / n, ga_total / n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn adamw_es_trains_deep_20_input_brain_strongly() {
        let mut rng = SmallRng::seed_from_u64(2026);
        let brain = BrainFile::new("ULTRA-32x24x16", &[32, 24, 16], &mut rng);
        let (elo0, wr0, gf0, ga0) = run_benchmark_elo(&brain.net);
        println!(
            "\n=== ULTRA 32x24x16 (1915p) Deep Run ===\nBEFORE: ELO={elo0:.1} WR={:.0}% GF={gf0:.2} GA={ga0:.2}",
            wr0 * 100.0
        );

        let mut handle = TrainerHandle::start_from_brain(
            &brain,
            TrainerConfig::from_preset(TrainingSpeedPreset::Balanced),
        );
        for sec in 1..=10 {
            std::thread::sleep(Duration::from_millis(1000));
            let snap = handle.snapshot();
            if sec == 3 || sec == 6 || sec == 10 {
                let (e, wr, gf, ga) = run_benchmark_elo(&snap.champion);
                println!(
                    "T={sec:2}s  Gen={:3} ({:.1} g/s, {:.0} m/s)  ELO={e:.1}  WR={:.0}%  GF={gf:.2}  GA={ga:.2}",
                    snap.generation,
                    snap.gens_per_sec,
                    snap.matches_per_sec,
                    wr * 100.0
                );
            }
        }
        handle.stop();
        let snap = handle.snapshot();
        let (elo1, wr1, gf1, ga1) = run_benchmark_elo(&snap.champion);
        // Count real Click-Hits, Breaker Parries, and Guard-Breaks across benchmark suite
        let (mut strikes, mut parries, mut disables) = (0u32, 0u32, 0u32);
        for &(bot, p_pos, p_vel, init_spd, breaker_by) in &[
            (ScriptedBot::PRO, Vec2::new(0.42, 0.18), Vec2::new(-4.35, -0.35), 20u32, Some(Side::Right)),
            (ScriptedBot::APEX, Vec2::new(0.45, -0.22), Vec2::new(-4.60, 0.50), 22u32, Some(Side::Right)),
            (ScriptedBot::CLUB, Vec2::new(-0.22, 0.10), Vec2::new(-0.4, 0.2), 18u32, None),
        ] {
            let mut env = AirHockeyEnv::new(false);
            env.reset_match();
            env.puck.pos = p_pos;
            env.puck.vel = p_vel;
            env.speed_level = init_spd;
            env.last_speed_touch = breaker_by.or(Some(Side::Right));
            env.last_touch = breaker_by.or(Some(Side::Right));
            env.overdrive_armed_by = breaker_by;
            for _ in 0..480 {
                let obs_l = env.observe(Side::Left);
                let (vel_l, strike_l) =
                    AirHockeyEnv::action_to_world_cmd(Side::Left, snap.champion.forward_fast(&obs_l));
                let (vel_r, strike_r) = bot.decide_cmd(&env, Side::Right);
                let ev = env.step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, true);
                if ev.power_strike_by == Some(Side::Left) {
                    strikes += 1;
                    if ev.power_strike_parry {
                        parries += 1;
                    }
                }
                if ev.disabled_player == Some(Side::Right) {
                    disables += 1;
                }
            }
        }
        println!(
            "FINAL ULTRA: ELO={elo1:.1} WR={:.0}% GF={gf1:.2} GA={ga1:.2}  |  PowerStrikes={strikes}  BreakerParries={parries}  EnemyDisables={disables}",
            wr1 * 100.0
        );
        assert!(elo1 > elo0 + 350.0, "Expected massive Elo climb: before={elo0:.1}, after={elo1:.1}");
    }
}
