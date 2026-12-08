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
    AirHockeyEnv, ScriptedBot, Side, Vec2, FIXED_DT, GOAL_HALF_H, HALF_H, HALF_W, PUCK_RADIUS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingSpeedPreset {
    Rapid,    // Maximum learning speed: compact rollouts, aggressive Adam LR (~80-120 gen/s)
    Balanced, // Fast & strong generalizer (~50-75 gen/s)
    Precision, // Larger batch + longer rallies for peak Pro/Apex skill (~25-40 gen/s)
}

impl TrainingSpeedPreset {
    pub fn label(self) -> &'static str {
        match self {
            TrainingSpeedPreset::Rapid => "RAPID",
            TrainingSpeedPreset::Balanced => "BALANCED",
            TrainingSpeedPreset::Precision => "PRECISION",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainerConfig {
    pub speed_preset: TrainingSpeedPreset,
    pub population_size: usize, // Total rollouts (rounded to even number of antithetic pairs)
    pub learning_rate: f32,     // Adam step size for OpenAI-ES
    pub base_sigma: f32,        // Exploration noise std-dev
    pub match_ticks: u32,       // Ticks per scenario bout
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
                learning_rate: 0.085,
                base_sigma: 0.12,
                match_ticks: 220,
                matches_per_eval: 5,
                self_play_ratio: 0.35,
                adaptive_sigma: true,
            },
            TrainingSpeedPreset::Balanced => Self {
                speed_preset: preset,
                population_size: 96, // 48 antithetic pairs
                learning_rate: 0.065,
                base_sigma: 0.10,
                match_ticks: 280,
                matches_per_eval: 6,
                self_play_ratio: 0.40,
                adaptive_sigma: true,
            },
            TrainingSpeedPreset::Precision => Self {
                speed_preset: preset,
                population_size: 128, // 64 antithetic pairs
                learning_rate: 0.045,
                base_sigma: 0.08,
                match_ticks: 360,
                matches_per_eval: 6,
                self_play_ratio: 0.50,
                adaptive_sigma: true,
            },
        }
    }
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self::from_preset(TrainingSpeedPreset::Rapid)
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
            curriculum_level: ((brain.elo - 920.0) / 760.0).clamp(0.22, 0.96),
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

/// High-speed Antithetic OpenAI-ES + Adam optimizer with Common Random Numbers (CRN),
/// centered rank fitness shaping, progressive curriculum, and Hall-of-Fame self-play.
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

    // Adam optimizer moments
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

        // Progressive opponent curriculum scaled cleanly by real benchmark Elo
        let curriculum_level = ((current_elo - 880.0) / 820.0).clamp(0.20, 0.95);
        // Gentle dimension scaling keeps deep 3-layer brains (1000-3000+ params) rock-solid
        let dim_scale = (520.0 / (dim as f32).max(200.0)).powf(0.22).clamp(0.62, 1.08);
        let sigma = if cfg.adaptive_sigma {
            (cfg.base_sigma * dim_scale * (1.15 - 0.55 * curriculum_level)).clamp(0.03, 0.22)
        } else {
            cfg.base_sigma * dim_scale
        };

        // 1. Build ONE shared batch of scenarios for this generation (Common Random Numbers!)
        // Every candidate faces the EXACT same serves/opponents -> zero luck noise!
        let scenarios = build_scenario_batch(
            cfg.matches_per_eval.max(2),
            curriculum_level,
            hall_of_fame.len(),
            cfg.self_play_ratio,
            &mut rng,
        );

        // 2. Generate antithetic Gaussian perturbation pairs (theta + sigma*eps, theta - sigma*eps)
        let num_pairs = (cfg.population_size / 2).max(8);
        let pair_seeds: Vec<u64> = (0..num_pairs).map(|_| rng.random()).collect();
        let hof_ref = &hall_of_fame;
        let center_ref = &center_net;

        // 3. Evaluate all antithetic pairs in parallel across all CPU cores via rayon!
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

        // 4. Centered rank transformation (robust OpenAI-ES fitness shaping)
        let mut flat_fits = Vec::with_capacity(total_rollouts);
        for (_, sp, sn) in &pair_results {
            flat_fits.push(sp.fitness);
            flat_fits.push(sn.fitness);
        }
        let centered_ranks = compute_centered_ranks(&flat_fits);

        // 5. Compute antithetic gradient estimate
        let mut grad = vec![0.0_f32; dim];
        let norm_factor = 1.0 / (num_pairs as f32 * sigma.max(1e-4));
        for (pair_idx, (eps, _, _)) in pair_results.iter().enumerate() {
            let r_pos = centered_ranks[pair_idx * 2];
            let r_neg = centered_ranks[pair_idx * 2 + 1];
            let diff = (r_pos - r_neg) * norm_factor;
            if diff.abs() > 1e-8 {
                for j in 0..dim {
                    grad[j] += diff * eps[j];
                }
            }
        }

        // Light L2 weight decay keeps weights crisp, bounded, and prevents saturation
        let weight_decay = 0.0025_f32;
        for j in 0..dim {
            grad[j] -= weight_decay * theta[j];
        }

        // 6. Adam gradient ascent step on theta
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps_adam = 1e-8_f32;
        let bc1 = 1.0 - beta1.powi(adam_step.min(10_000) as i32);
        let bc2 = 1.0 - beta2.powi(adam_step.min(10_000) as i32);
        let lr = cfg.learning_rate * (1.0 - 0.35 * curriculum_level).max(0.45);

        let mut step_norm_sq = 0.0_f32;
        for j in 0..dim {
            let g = grad[j];
            adam_m[j] = beta1 * adam_m[j] + (1.0 - beta1) * g;
            adam_v[j] = beta2 * adam_v[j] + (1.0 - beta2) * g * g;
            let m_hat = adam_m[j] / bc1;
            let v_hat = adam_v[j] / bc2;
            let delta = lr * m_hat / (v_hat.sqrt() + eps_adam);
            theta[j] = (theta[j] + delta).clamp(-4.8, 4.8);
            step_norm_sq += delta * delta;
        }
        center_net.load_flat_params(&theta);

        // Gather rich generation telemetry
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

        // Effective step magnitude / exploration spread metric
        let diversity = (step_norm_sq / dim as f32).sqrt() * 10.0 + sigma;

        // 7. Honest standardized benchmark every 5 generations (and gen 1)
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

            // Preserve peak benchmarked champion so noisy steps never regress the saved brain
            if bench_elo >= best_ever_elo {
                let prev_best = best_ever_elo;
                best_ever_elo = bench_elo;
                best_champion_net = center_net.clone();
                best_champion_theta = theta.clone();
                dip_streak = 0;

                if bench_elo > prev_best + 22.0 || hall_of_fame.len() < 4 {
                    hall_of_fame.push(center_net.clone());
                    if hall_of_fame.len() > 8 {
                        hall_of_fame.remove(1);
                    }
                }
            } else if bench_elo < best_ever_elo - 45.0 {
                dip_streak += 1;
                // Soft trust-region pullback if Adam overshoots into a valley wall
                if dip_streak >= 2 {
                    for j in 0..dim {
                        theta[j] = theta[j] * 0.55 + best_champion_theta[j] * 0.45;
                        adam_m[j] *= 0.5;
                    }
                    center_net.load_flat_params(&theta);
                    dip_streak = 0;
                }
            } else {
                dip_streak = 0;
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
            elo: current_elo,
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

        // Build top elites for the 4x / 9x live parallel arenas preview
        // Center net is #0, plus the top-performing perturbed variants from this generation!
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
        let opponent = if hof_len > 0 && idx >= 3 && rng.random::<f32>() < self_play_ratio {
            ScenarioOpponent::HofIdx(rng.random_range(0..hof_len))
        } else {
            let opp_skill = match idx % 3 {
                0 => (curriculum * 0.85).clamp(0.18, 0.88),
                1 => curriculum.clamp(0.24, 0.94),
                _ => (curriculum * 1.05).clamp(0.30, 0.96),
            };
            ScenarioOpponent::Scripted(ScriptedBot {
                skill: opp_skill,
                aggression: (0.45 + 0.45 * opp_skill).clamp(0.4, 0.95),
            })
        };

        let (puck_pos, puck_vel, left_y, right_y) = match idx % 6 {
            0 => {
                // Direct offensive opportunity on Left's half (teaches striking & aiming at goal!)
                let py = rng.random_range(-0.30..0.30);
                (
                    Vec2::new(rng.random_range(-0.32..-0.08), py),
                    Vec2::new(
                        rng.random_range(-0.45..0.10),
                        rng.random_range(-0.35..0.35),
                    ),
                    rng.random_range(-0.18..0.18),
                    rng.random_range(-0.16..0.16),
                )
            }
            1 => {
                // Fast aimed shot toward Left's goal corners (teaches crisp goal-line defense!)
                let target_y = rng.random_range(-GOAL_HALF_H * 0.95..GOAL_HALF_H * 0.95);
                let start_x = rng.random_range(0.15..0.42);
                let start_y = rng.random_range(-0.36..0.36);
                let speed = rng.random_range(1.45..2.35);
                let dir = Vec2::new(-HALF_W - start_x, target_y - start_y).normalized();
                (
                    Vec2::new(start_x, start_y),
                    Vec2::new(dir.x * speed, dir.y * speed),
                    rng.random_range(-0.22..0.22),
                    0.0,
                )
            }
            2 => {
                // Angled bank-shot incoming off top/bottom cushion
                let top = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                (
                    Vec2::new(rng.random_range(-0.05..0.32), top * 0.34),
                    Vec2::new(
                        rng.random_range(-1.55..-0.85),
                        -top * rng.random_range(0.85..1.45),
                    ),
                    -top * 0.12,
                    0.0,
                )
            }
            3 => {
                // True stationary/slow face-off drop (teaches winning live human face-offs!)
                (
                    Vec2::new(rng.random_range(-0.10..0.04), rng.random_range(-0.14..0.14)),
                    Vec2::new(rng.random_range(-0.25..0.15), rng.random_range(-0.25..0.25)),
                    0.0,
                    0.0,
                )
            }
            4 => {
                // Corner-clearing & counter-attack setup in Left's defensive zone
                let side_y = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                (
                    Vec2::new(rng.random_range(-0.65..-0.32), side_y * rng.random_range(0.22..0.42)),
                    Vec2::new(rng.random_range(-0.5..0.3), -side_y * rng.random_range(0.2..0.6)),
                    0.0,
                    rng.random_range(-0.2..0.2),
                )
            }
            _ => {
                // Opponent serve & sustained rally
                (
                    Vec2::new(0.28, rng.random_range(-0.24..0.24)),
                    Vec2::new(rng.random_range(-0.8..0.2), rng.random_range(-0.5..0.5)),
                    rng.random_range(-0.15..0.15),
                    rng.random_range(-0.15..0.15),
                )
            }
        };

        batch.push(ScenarioSpec {
            puck_pos,
            puck_vel,
            left_y,
            right_y,
            opponent,
        });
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

    // Dense shaping stays helpful throughout, gently tapering so goal scoring always dominates
    let shaping_scale = (1.0 - (generation as f32 / 260.0)).clamp(0.32, 1.0);

    for sc in scenarios {
        let mut env = AirHockeyEnv::new(false);
        env.reset_match();
        env.left.pos = Vec2::new(-0.64, sc.left_y);
        env.right.pos = Vec2::new(0.64, sc.right_y);
        env.puck.pos = sc.puck_pos;
        env.puck.vel = sc.puck_vel;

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
                        ScriptedBot::CLUB.decide_cmd(&env, Side::Right)
                    }
                }
            };

            let ev = env.step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, true);

            // Reward genuine precision-timed Power Strikes & stacked Clashes; lightly penalize wild whiffs
            if ev.power_strike_by == Some(Side::Left) && power_strikes < 3 {
                power_strikes += 1;
                fit += 18.0 + 10.0 * ev.power_strike_stack as f32;
            } else if ev.strike_armed_by == Some(Side::Left) {
                let d_puck = ((env.puck.pos.x - env.left.pos.x).powi(2)
                    + (env.puck.pos.y - env.left.pos.y).powi(2))
                .sqrt();
                if d_puck > 0.34 {
                    fit -= 0.45;
                }
            }

            // 1. Strike quality reward (capped so it cannot stall-farm touches)
            if ev.left_hit_puck {
                touches += 1;
                if env.puck.vel.x > 0.30 {
                    if strike_cap < 42.0 {
                        let speed_term = ev.left_shot_speed * 5.0;
                        // Check alignment toward opponent goal mouth
                        let t_goal =
                            ((HALF_W - env.puck.pos.x) / env.puck.vel.x.max(0.1)).clamp(0.0, 2.0);
                        let y_at_goal = reflect_y_local(env.puck.pos.y + env.puck.vel.y * t_goal);
                        let aim_term = if y_at_goal.abs() < GOAL_HALF_H * 1.05 {
                            11.0
                        } else if y_at_goal.abs() < GOAL_HALF_H * 1.65 {
                            4.0
                        } else {
                            0.5
                        };
                        let r = (speed_term + aim_term).min(18.0);
                        fit += r;
                        strike_cap += r;
                    }
                } else if env.puck.vel.x < -0.25 {
                    // Actively punish swatting the puck backward toward your own goal!
                    fit -= 10.0;
                }
            }

            // 2. Defensive save reward (capped to prevent rebound jitter farming)
            if ev.left_saved && saves < 3 {
                saves += 1;
                fit += 22.0;
            }

            // 3. Goal rewards (dominant objective!)
            if let Some(scorer) = ev.scored_by {
                match scorer {
                    Side::Left => {
                        let speed_bonus = 24.0 * (1.0 - tick as f32 / match_ticks as f32);
                        fit += 165.0 + speed_bonus;
                    }
                    Side::Right => {
                        fit -= 160.0;
                        if env.last_touch == Some(Side::Left) {
                            fit -= 35.0; // Own-goal penalty
                        }
                    }
                }
            }

            // 4. Clean dense interception + attack alignment shaping (gives OpenAI-ES an immediate smooth gradient!)
            if tick % 2 == 0 {
                let px = env.puck.pos.x;
                let py = env.puck.pos.y;
                let mx = env.left.pos.x;
                let my = env.left.pos.y;

                if env.puck.vel.x < -0.35 && px > mx {
                    // Shot incoming: reward aligning Y with the predicted intercept line!
                    let t_hit = ((mx - px) / env.puck.vel.x).clamp(0.0, 0.8);
                    let pred_y = reflect_y_local(py + env.puck.vel.y * t_hit);
                    let err_y = (my - pred_y).abs();
                    fit += (0.35 - err_y).clamp(-0.25, 0.35) * 0.48 * shaping_scale;
                } else if px <= 0.06 {
                    // Puck in own half: reward positioning behind puck and driving through it
                    let target_x = (px - 0.04).clamp(-HALF_W + 0.09, -0.08);
                    let d = ((mx - target_x).powi(2) + (my - py).powi(2)).sqrt();
                    fit += (0.50 - d).clamp(-0.35, 0.50) * 0.34 * shaping_scale;
                    if px < mx - 0.04 {
                        // Puck got behind mallet — slight penalty encourages staying goal-side
                        fit -= 0.14 * shaping_scale;
                    }
                } else {
                    // Puck in opponent half: reward poised mid-goal defensive stance
                    let ideal_x = -0.68;
                    let ideal_y = (py * 0.48).clamp(-GOAL_HALF_H * 0.95, GOAL_HALF_H * 0.95);
                    let d = ((mx - ideal_x).powi(2) + (my - ideal_y).powi(2)).sqrt();
                    fit += (0.40 - d).clamp(-0.25, 0.40) * 0.22 * shaping_scale;
                }
            }
        }

        // Bout win/loss margin bonus
        if env.score_left > env.score_right {
            fit += 35.0;
        } else if env.score_left < env.score_right {
            fit -= 35.0;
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

/// Centered rank utility transformation in [-0.5, +0.5] (Salimans et al., OpenAI-ES).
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

#[inline]
fn reflect_y_local(mut y: f32) -> f32 {
    let lim = HALF_H - PUCK_RADIUS;
    for _ in 0..2 {
        if y > lim {
            y = 2.0 * lim - y;
        } else if y < -lim {
            y = -2.0 * lim - y;
        }
    }
    y.clamp(-lim, lim)
}

/// Honest 8-bout deterministic benchmark across Novice, Club, and Pro opponents
/// including aimed corner snipes (so passive/stationary bots lose decisively and score ~850 Elo).
/// Returns `(elo, win_rate, avg_goals_for, avg_goals_against)`.
pub fn run_benchmark_elo(net: &NeuralNet) -> (f32, f32, f32, f32) {
    // (opponent, opp_elo, puck_pos, puck_vel)
    let suite: [(ScriptedBot, f32, Vec2, Vec2); 8] = [
        // 2x Novice: offensive attack + corner shot defense
        (
            ScriptedBot::NOVICE,
            1060.0,
            Vec2::new(-0.22, 0.16),
            Vec2::new(-0.25, -0.15),
        ),
        (
            ScriptedBot::NOVICE,
            1060.0,
            Vec2::new(0.28, -0.22),
            Vec2::new(-1.85, 0.42), // aimed at top corner of Left goal
        ),
        // 3x Club: center duel, low corner snipe, bank rebound
        (
            ScriptedBot::CLUB,
            1320.0,
            Vec2::new(0.0, -0.14),
            Vec2::new(-0.95, 0.45),
        ),
        (
            ScriptedBot::CLUB,
            1320.0,
            Vec2::new(0.32, 0.24),
            Vec2::new(-2.05, -0.46), // aimed at bottom corner of Left goal
        ),
        (
            ScriptedBot::CLUB,
            1320.0,
            Vec2::new(-0.18, -0.20),
            Vec2::new(-0.35, 0.35),
        ),
        // 3x Pro: fast corner snipe, bank shot, full rally
        (
            ScriptedBot::PRO,
            1620.0,
            Vec2::new(0.30, -0.26),
            Vec2::new(-2.25, 0.56),
        ),
        (
            ScriptedBot::PRO,
            1620.0,
            Vec2::new(0.18, 0.34),
            Vec2::new(-1.35, -1.15),
        ),
        (
            ScriptedBot::PRO,
            1620.0,
            Vec2::new(-0.15, 0.12),
            Vec2::new(0.65, -0.40),
        ),
    ];

    let mut points = 0.0_f32;
    let mut weighted_elo = 0.0_f32;
    let mut gf_total = 0.0_f32;
    let mut ga_total = 0.0_f32;

    for &(bot, opp_elo, p_pos, p_vel) in &suite {
        let mut env = AirHockeyEnv::new(false);
        env.reset_match();
        env.puck.pos = p_pos;
        env.puck.vel = p_vel;

        let mut left_touches = 0u32;
        for _ in 0..420 {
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
            // Passive 0-0 draws without touching the puck don't get free half-points
            if left_touches >= 2 { 0.45 } else { 0.10 }
        } else {
            0.0
        };
        points += score;
        let perf = opp_elo + (score - 0.5) * 620.0 + (diff.clamp(-4.0, 4.0) * 35.0);
        weighted_elo += perf;
    }

    let n = suite.len() as f32;
    let elo = (weighted_elo / n).clamp(800.0, 2000.0);
    (elo, points / n, gf_total / n, ga_total / n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn adam_es_trainer_learns_real_air_hockey_fast() {
        let mut rng = SmallRng::seed_from_u64(1337);
        let brain = BrainFile::new("ES-DEEP-BENCH", &[24, 16, 12], &mut rng);
        let (elo0, wr0, gf0, ga0) = run_benchmark_elo(&brain.net);
        println!(
            "BEFORE: ELO={elo0:.1} WR={:.0}% GF={gf0:.2} GA={ga0:.2}",
            wr0 * 100.0
        );

        let mut handle =
            TrainerHandle::start_from_brain(&brain, TrainerConfig::from_preset(TrainingSpeedPreset::Rapid));
        for sec in 1..=4 {
            std::thread::sleep(Duration::from_millis(1000));
            let snap = handle.snapshot();
            let (e, wr, gf, ga) = run_benchmark_elo(&snap.champion);
            println!(
                "T={sec}s  Gen={:3}  ({:.1} g/s, {:.0} m/s)  ELO={e:.1}  WR={:.0}%  GF={gf:.2}  GA={ga:.2}",
                snap.generation,
                snap.gens_per_sec,
                snap.matches_per_sec,
                wr * 100.0
            );
        }
        handle.stop();
        let snap = handle.snapshot();
        let (elo1, wr1, gf1, ga1) = run_benchmark_elo(&snap.champion);
        println!(
            "AFTER:  ELO={elo1:.1} WR={:.0}% GF={gf1:.2} GA={ga1:.2}",
            wr1 * 100.0
        );
        assert!(snap.generation >= 40, "Expected rapid multi-core training");
        assert!(
            elo1 > elo0 + 180.0,
            "Expected dramatic real Elo improvement: before={elo0:.1}, after={elo1:.1}"
        );
        assert!(
            gf1 > ga1 || gf1 >= 0.8,
            "Expected AI to actively score goals: gf={gf1:.2}, ga={ga1:.2}"
        );
    }
}
