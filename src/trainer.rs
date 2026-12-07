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
use crate::physics::{AirHockeyEnv, ScriptedBot, Side, FIXED_DT, GOAL_HALF_H, HALF_W};

#[derive(Clone, Debug)]
pub struct TrainerConfig {
    pub population_size: usize,
    pub elite_fraction: f32,
    pub base_sigma: f32,
    pub mutation_rate: f32,
    pub match_ticks: u32,
    pub matches_per_eval: usize,
    pub self_play_ratio: f32,
    pub adaptive_sigma: bool,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            population_size: 96,
            elite_fraction: 0.08,
            base_sigma: 0.14,
            mutation_rate: 0.28,
            match_ticks: 480, // 8 seconds of fast-paced game time per bout
            matches_per_eval: 4,
            self_play_ratio: 0.45,
            adaptive_sigma: true,
        }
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
    pub gens_per_sec: f32,
    pub matches_per_sec: f32,
    pub current_sigma: f32,
    pub curriculum_level: f32,
    pub history: Vec<GenerationMetrics>,
    pub version: u64,
}

struct EvalStats {
    fitness: f32,
    goals_for: f32,
    goals_against: f32,
    touches: f32,
    saves: f32,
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
            gens_per_sec: 0.0,
            matches_per_sec: 0.0,
            current_sigma: config.base_sigma,
            curriculum_level: ((brain.elo - 950.0) / 700.0).clamp(0.25, 0.95),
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

fn trainer_loop(
    seed_brain: BrainFile,
    running: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    config_arc: Arc<Mutex<TrainerConfig>>,
    snapshot_arc: Arc<Mutex<TrainingSnapshot>>,
) {
    let mut rng = SmallRng::from_os_rng();
    let cfg0 = config_arc.lock().unwrap().clone();
    let layer_sizes = seed_brain.net.layer_sizes();

    // Initialize population around the loaded brain (or fresh diversity if gen == 0)
    let mut population = build_initial_population(
        &seed_brain.net,
        &layer_sizes,
        seed_brain.generation > 0,
        cfg0.population_size,
        cfg0.base_sigma,
        &mut rng,
    );

    let mut generation = seed_brain.generation;
    let mut total_matches = seed_brain.total_matches;
    let mut hall_of_fame = seed_brain.hall_of_fame.clone();
    if hall_of_fame.is_empty() && generation > 0 {
        hall_of_fame.push(seed_brain.net.clone());
    }
    let mut best_ever_elo = seed_brain.elo;
    let mut current_elo = seed_brain.elo;
    let mut current_bench_wr = seed_brain.benchmark_win_rate;
    let mut current_sigma = cfg0.base_sigma;
    let mut stagnation_gens: u32 = 0;
    let mut prev_best_fit = f32::NEG_INFINITY;
    let mut history = seed_brain.history;
    let mut version: u64 = 0;

    let mut smoothed_gps = 0.0_f32;

    while !stop_flag.load(Ordering::Relaxed) {
        if !running.load(Ordering::Relaxed) {
            thread::sleep(std::time::Duration::from_millis(30));
            continue;
        }

        let gen_start = Instant::now();
        let cfg = config_arc.lock().unwrap().clone();

        // Adjust population size dynamically if user changed it
        if population.len() != cfg.population_size {
            let champ = population
                .first()
                .cloned()
                .unwrap_or_else(|| seed_brain.net.clone());
            population = build_initial_population(
                &champ,
                &layer_sizes,
                true,
                cfg.population_size,
                current_sigma,
                &mut rng,
            );
        }

        generation += 1;
        let curriculum_level = ((current_elo - 960.0) / 720.0).clamp(0.24, 0.94);
        let gen_seed: u64 = rng.random();
        let hof_snapshot = hall_of_fame.clone();

        // Parallel evaluation across all CPU cores via rayon!
        let eval_results: Vec<EvalStats> = population
            .par_iter()
            .enumerate()
            .map(|(idx, net)| {
                let mut local_rng = SmallRng::seed_from_u64(
                    gen_seed.wrapping_add((idx as u64).wrapping_mul(0x9E3779B97F4A7C15)),
                );
                evaluate_genome(
                    net,
                    &hof_snapshot,
                    curriculum_level,
                    generation,
                    &cfg,
                    &mut local_rng,
                )
            })
            .collect();

        let matches_this_gen = (population.len() * cfg.matches_per_eval) as u64;
        total_matches += matches_this_gen;

        // Rank population by fitness descending
        let mut order: Vec<usize> = (0..population.len()).collect();
        order.sort_by(|&a, &b| {
            eval_results[b]
                .fitness
                .partial_cmp(&eval_results[a].fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let best_idx = order[0];
        let champion = population[best_idx].clone();
        let best_fit = eval_results[best_idx].fitness;

        let n = order.len().max(1);
        let top10_count = (n / 10).max(1);
        let top10_fit: f32 = order[..top10_count]
            .iter()
            .map(|&i| eval_results[i].fitness)
            .sum::<f32>()
            / top10_count as f32;
        let mean_fit: f32 = eval_results.iter().map(|e| e.fitness).sum::<f32>() / n as f32;
        let min_fit = eval_results[*order.last().unwrap()].fitness;

        let avg_gf: f32 = eval_results.iter().map(|e| e.goals_for).sum::<f32>() / n as f32;
        let avg_ga: f32 = eval_results.iter().map(|e| e.goals_against).sum::<f32>() / n as f32;
        let avg_touches: f32 = eval_results.iter().map(|e| e.touches).sum::<f32>() / n as f32;
        let avg_saves: f32 = eval_results.iter().map(|e| e.saves).sum::<f32>() / n as f32;

        // Measure population diversity (average parameter distance from champion across sample)
        let div_sample = n.min(20);
        let mut div_sum = 0.0_f32;
        for &i in order.iter().skip(1).take(div_sample) {
            div_sum += champion.param_distance(&population[i]);
        }
        let diversity = if div_sample > 1 {
            div_sum / (div_sample - 1) as f32
        } else {
            0.0
        };

        // Run standardized benchmark every 4 generations (and on gen 1) for honest Elo curve
        if generation == 1 || generation % 4 == 0 {
            let (bench_elo, bench_wr) = run_benchmark_elo(&champion);
            // Smooth Elo slightly so the graph is responsive yet clean
            if generation == 1 {
                current_elo = bench_elo;
            } else {
                current_elo = current_elo * 0.45 + bench_elo * 0.55;
            }
            current_bench_wr = bench_wr;

            // Archive strong milestones into Hall of Fame (max 8 snapshots)
            if current_elo > best_ever_elo + 22.0 || (hall_of_fame.len() < 4 && generation % 12 == 0)
            {
                best_ever_elo = best_ever_elo.max(current_elo);
                hall_of_fame.push(champion.clone());
                if hall_of_fame.len() > 8 {
                    // Keep oldest milestone + most recent strong snapshots
                    hall_of_fame.remove(1);
                }
            }
        }

        // Adaptive sigma schedule
        if best_fit > prev_best_fit + 3.0 {
            prev_best_fit = best_fit;
            stagnation_gens = 0;
        } else {
            stagnation_gens += 1;
        }

        if cfg.adaptive_sigma {
            if stagnation_gens > 18 {
                current_sigma = (current_sigma * 1.18).min(cfg.base_sigma * 2.2);
                stagnation_gens = 0;
            } else {
                let target_sigma = (cfg.base_sigma * (1.0 - 0.45 * curriculum_level)).max(0.045);
                current_sigma = current_sigma * 0.985 + target_sigma * 0.015;
            }
        } else {
            current_sigma = cfg.base_sigma;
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
            mutation_sigma: current_sigma,
            curriculum_level,
            gens_per_sec: smoothed_gps,
        };

        history.push(metrics);
        // Cap in-memory history gracefully while preserving full long-run resolution via stride decimation if huge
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

        // Collect top elites for live parallel arena preview
        let top_elites: Vec<NeuralNet> = order
            .iter()
            .take(9)
            .map(|&i| population[i].clone())
            .collect();

        // Publish snapshot to UI
        version += 1;
        if let Ok(mut snap) = snapshot_arc.lock() {
            snap.champion = champion.clone();
            snap.top_elites = top_elites;
            snap.hall_of_fame = hall_of_fame.clone();
            snap.generation = generation;
            snap.total_matches = total_matches;
            snap.elo = current_elo;
            snap.best_fitness = best_fit;
            snap.benchmark_win_rate = current_bench_wr;
            snap.gens_per_sec = smoothed_gps;
            snap.matches_per_sec = smoothed_gps * matches_this_gen as f32;
            snap.current_sigma = current_sigma;
            snap.curriculum_level = curriculum_level;
            snap.history = history.clone();
            snap.version = version;
        }

        // Breed next generation
        let mut next_pop = Vec::with_capacity(cfg.population_size);
        let elite_count = ((cfg.population_size as f32 * cfg.elite_fraction).round() as usize)
            .clamp(2, cfg.population_size / 3);

        // 1. Elitism (untouched survivors)
        for &i in order.iter().take(elite_count) {
            next_pop.push(population[i].clone());
        }

        // 2. Fine-tuned direct offspring of champion (local hill-climbing boost)
        let champ_clones = (cfg.population_size / 8).max(2);
        for _ in 0..champ_clones {
            if next_pop.len() >= cfg.population_size {
                break;
            }
            let mut child = champion.clone();
            child.mutate(current_sigma * 0.55, cfg.mutation_rate * 0.75, &mut rng);
            next_pop.push(child);
        }

        // 3. Small exploratory immigrants to keep diversity alive
        let immigrants = (cfg.population_size / 24).max(1);
        for _ in 0..immigrants {
            if next_pop.len() >= cfg.population_size {
                break;
            }
            let mut explorer = if rng.random_bool(0.5) {
                champion.clone()
            } else {
                NeuralNet::new_random(&layer_sizes, &mut rng)
            };
            explorer.mutate(current_sigma * 2.4, 0.55, &mut rng);
            next_pop.push(explorer);
        }

        // 4. Tournament selection + BLX crossover + Gaussian mutation
        let parent_pool = (cfg.population_size / 2).max(elite_count + 2).min(n);
        while next_pop.len() < cfg.population_size {
            let p1 = tournament_pick(&order, &eval_results, parent_pool, 4, &mut rng);
            let p2 = tournament_pick(&order, &eval_results, parent_pool, 4, &mut rng);
            let mut child = if rng.random_bool(0.78) {
                NeuralNet::crossover(&population[p1], &population[p2], &mut rng)
            } else {
                population[p1].clone()
            };
            child.mutate(current_sigma, cfg.mutation_rate, &mut rng);
            next_pop.push(child);
        }

        population = next_pop;
    }
}

fn build_initial_population(
    seed: &NeuralNet,
    layer_sizes: &[usize],
    warm_start: bool,
    pop_size: usize,
    sigma: f32,
    rng: &mut impl Rng,
) -> Vec<NeuralNet> {
    let mut pop = Vec::with_capacity(pop_size);
    pop.push(seed.clone());
    for i in 1..pop_size {
        if warm_start || i < pop_size / 3 {
            let mut c = seed.clone();
            let scale = if warm_start {
                sigma * (0.5 + 1.5 * (i as f32 / pop_size as f32))
            } else {
                0.35
            };
            c.mutate(scale, 0.45, rng);
            pop.push(c);
        } else {
            pop.push(NeuralNet::new_random(layer_sizes, rng));
        }
    }
    pop
}

#[inline]
fn tournament_pick(
    ranked_order: &[usize],
    evals: &[EvalStats],
    pool_limit: usize,
    k: usize,
    rng: &mut impl Rng,
) -> usize {
    let mut best = ranked_order[rng.random_range(0..pool_limit)];
    for _ in 1..k {
        let cand = ranked_order[rng.random_range(0..pool_limit)];
        if evals[cand].fitness > evals[best].fitness {
            best = cand;
        }
    }
    best
}

enum Opponent<'a> {
    Scripted(ScriptedBot),
    Neural(&'a NeuralNet),
}

fn evaluate_genome(
    net: &NeuralNet,
    hof: &[NeuralNet],
    curriculum_level: f32,
    generation: u64,
    cfg: &TrainerConfig,
    rng: &mut impl Rng,
) -> EvalStats {
    let mut total_fit = 0.0_f32;
    let mut total_gf = 0.0_f32;
    let mut total_ga = 0.0_f32;
    let mut total_touches = 0.0_f32;
    let mut total_saves = 0.0_f32;

    let early_shaping = (1.0 - (generation as f32 / 90.0)).clamp(0.15, 1.0);
    let m_count = cfg.matches_per_eval.max(1);

    for m in 0..m_count {
        let opp = if !hof.is_empty() && m >= 2 && rng.random::<f32>() < cfg.self_play_ratio {
            let pick = rng.random_range(0..hof.len());
            Opponent::Neural(&hof[pick])
        } else if m % 2 == 0 {
            Opponent::Scripted(ScriptedBot {
                skill: curriculum_level,
                aggression: (curriculum_level * 0.9 + 0.1).clamp(0.3, 0.95),
            })
        } else {
            Opponent::Scripted(ScriptedBot {
                skill: (curriculum_level * 0.85).clamp(0.22, 0.88),
                aggression: 0.90,
            })
        };

        let mut env = AirHockeyEnv::new(false);
        env.reset_training_scenario(m, rng);

        let mut fit = 0.0_f32;
        let mut touches = 0u32;
        let mut saves = 0u32;
        let mut strike_reward_acc = 0.0_f32;

        for tick in 0..cfg.match_ticks {
            let obs_l = env.observe(Side::Left);
            let out_l = net.forward_fast(&obs_l);
            let vel_l = AirHockeyEnv::action_to_world_vel(Side::Left, out_l);

            let vel_r = match opp {
                Opponent::Scripted(bot) => bot.decide_vel(&env, Side::Right),
                Opponent::Neural(opp_net) => {
                    let obs_r = env.observe(Side::Right);
                    let out_r = opp_net.forward_fast(&obs_r);
                    AirHockeyEnv::action_to_world_vel(Side::Right, out_r)
                }
            };

            let ev = env.step(vel_l, vel_r, FIXED_DT, true);

            if ev.left_hit_puck {
                touches += 1;
                if strike_reward_acc < 38.0 {
                    // Reward strong forward shots aimed toward the opponent goal mouth
                    let forward_bonus = ev.left_shot_speed * 3.8;
                    let aim_bonus = if env.puck.vel.x > 0.35 {
                        let t_goal = ((HALF_W - env.puck.pos.x) / env.puck.vel.x).clamp(0.0, 2.0);
                        let y_at_goal = (env.puck.pos.y + env.puck.vel.y * t_goal).abs();
                        if y_at_goal < GOAL_HALF_H * 1.1 {
                            6.5
                        } else {
                            1.5
                        }
                    } else {
                        0.0
                    };
                    let r = (1.5 + forward_bonus + aim_bonus).min(12.0);
                    fit += r;
                    strike_reward_acc += r;
                }
            }

            if ev.left_saved {
                saves += 1;
                fit += 14.0;
            }

            if let Some(scorer) = ev.scored_by {
                match scorer {
                    Side::Left => {
                        let speed_bonus = 18.0 * (1.0 - tick as f32 / cfg.match_ticks as f32);
                        fit += 125.0 + speed_bonus;
                    }
                    Side::Right => {
                        fit -= 105.0;
                        // Penalize own-goals so AI learns clean defensive clears
                        if env.last_touch == Some(Side::Left) {
                            fit -= 30.0;
                        }
                    }
                }
            }

            // Gentle spatial shaping (stronger early on, fades once scoring dominates)
            if tick % 4 == 0 {
                if env.puck.pos.x < 0.0 {
                    let dx = env.puck.pos.x - env.left.pos.x;
                    let dy = env.puck.pos.y - env.left.pos.y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    fit += (0.55 - dist).max(0.0) * 0.22 * early_shaping;
                } else {
                    // Encourage holding sensible ready stance when puck is away
                    let ideal_x = -0.68;
                    let ideal_y = env.puck.pos.y * 0.45;
                    let d_home = ((env.left.pos.x - ideal_x).powi(2)
                        + (env.left.pos.y - ideal_y).powi(2))
                    .sqrt();
                    fit += (0.45 - d_home).max(0.0) * 0.10 * early_shaping;
                }
                // Tiny penalty for hiding pinned deep in the back corners
                if env.left.pos.y.abs() > 0.44 && env.left.pos.x < -0.82 {
                    fit -= 0.15;
                }
            }
        }

        // Win / draw bonus per bout
        if env.score_left > env.score_right {
            fit += 35.0;
        } else if env.score_left < env.score_right {
            fit -= 25.0;
        }

        total_fit += fit;
        total_gf += env.score_left as f32;
        total_ga += env.score_right as f32;
        total_touches += touches as f32;
        total_saves += saves as f32;
    }

    let inv = 1.0 / m_count as f32;
    EvalStats {
        fitness: total_fit * inv,
        goals_for: total_gf * inv,
        goals_against: total_ga * inv,
        touches: total_touches * inv,
        saves: total_saves * inv,
    }
}

/// Standardized deterministic 6-bout benchmark against Novice, Club, and Pro bots
/// returning an absolute comparable Elo rating (900..1850) and win rate (0..1).
pub fn run_benchmark_elo(net: &NeuralNet) -> (f32, f32) {
    let opponents = [
        (ScriptedBot::NOVICE, 1080.0_f32, 0usize),
        (ScriptedBot::NOVICE, 1080.0_f32, 1usize),
        (ScriptedBot::CLUB, 1340.0_f32, 2usize),
        (ScriptedBot::CLUB, 1340.0_f32, 3usize),
        (ScriptedBot::PRO, 1620.0_f32, 1usize),
        (ScriptedBot::PRO, 1620.0_f32, 0usize),
    ];

    let mut points = 0.0_f32;
    let mut weighted_elo = 0.0_f32;

    for (idx, &(bot, opp_elo, scen)) in opponents.iter().enumerate() {
        let mut rng = SmallRng::seed_from_u64(0xA170_C0DE_0000 + idx as u64 * 7919);
        let mut env = AirHockeyEnv::new(false);
        env.reset_training_scenario(scen, &mut rng);

        for _ in 0..540 {
            let obs_l = env.observe(Side::Left);
            let vel_l = AirHockeyEnv::action_to_world_vel(Side::Left, net.forward_fast(&obs_l));
            let vel_r = bot.decide_vel(&env, Side::Right);
            env.step(vel_l, vel_r, FIXED_DT, true);
        }

        let diff = env.score_left as f32 - env.score_right as f32;
        let score = if diff > 0.0 {
            1.0
        } else if diff == 0.0 {
            0.5
        } else {
            0.0
        };
        points += score;
        // Performance rating contribution with smooth goal-difference precision
        let perf = opp_elo + (score - 0.5) * 320.0 + (diff.clamp(-4.0, 4.0) * 28.0);
        weighted_elo += perf;
    }

    let n = opponents.len() as f32;
    let elo = (weighted_elo / n).clamp(850.0, 1950.0);
    let win_rate = points / n;
    (elo, win_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn trainer_evolves_fast_and_produces_metrics() {
        let mut rng = SmallRng::seed_from_u64(7);
        let brain = BrainFile::new("SPEED-TEST", &[16, 12], &mut rng);
        let mut handle = TrainerHandle::start_from_brain(&brain, TrainerConfig::default());
        std::thread::sleep(Duration::from_millis(1200));
        handle.stop();
        let snap = handle.snapshot();
        println!(
            "Trained {} gens in 1.2s ({:.1} gen/s, {:.0} matches/s), ELO={:.1}, best_fit={:.1}",
            snap.generation, snap.gens_per_sec, snap.matches_per_sec, snap.elo, snap.best_fitness
        );
        assert!(snap.generation >= 5, "Expected fast multi-core training");
        assert!(!snap.history.is_empty());
    }
}
