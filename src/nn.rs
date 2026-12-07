use chrono::Utc;
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const INPUT_SIZE: usize = 14;
pub const OUTPUT_SIZE: usize = 2;

pub const INPUT_LABELS: [&str; INPUT_SIZE] = [
    "SELF X",
    "SELF Y",
    "SELF VX",
    "SELF VY",
    "PUCK X",
    "PUCK Y",
    "PUCK VX",
    "PUCK VY",
    "REL X",
    "REL Y",
    "DIST",
    "OPP X",
    "OPP Y",
    "IN HALF",
];

pub const INPUT_DESCRIPTIONS: [&str; INPUT_SIZE] = [
    "Mallet X position within own half [-1, 1]",
    "Mallet Y position across rink height [-1, 1]",
    "Mallet X velocity normalized",
    "Mallet Y velocity normalized",
    "Puck X position across full table [-1, 1]",
    "Puck Y position across rink height [-1, 1]",
    "Puck X velocity normalized",
    "Puck Y velocity normalized",
    "Signed X delta from mallet to puck",
    "Signed Y delta from mallet to puck",
    "Euclidean distance from mallet to puck",
    "Opponent mallet X position in opponent half",
    "Opponent mallet Y position",
    "+1 when puck is in own half, -1 otherwise",
];

pub const OUTPUT_LABELS: [&str; OUTPUT_SIZE] = ["VEL X", "VEL Y"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major weights: index = out_idx * in_dim + in_idx
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

impl DenseLayer {
    pub fn random(in_dim: usize, out_dim: usize, rng: &mut impl Rng) -> Self {
        // Xavier / Glorot uniform initialization tuned for tanh
        let limit = (6.0 / (in_dim + out_dim) as f32).sqrt();
        let mut weights = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..(in_dim * out_dim) {
            weights.push(rng.random_range(-limit..limit));
        }
        let mut biases = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            biases.push(rng.random_range(-0.1..0.1));
        }
        Self {
            in_dim,
            out_dim,
            weights,
            biases,
        }
    }

    #[inline]
    pub fn weight(&self, out_i: usize, in_i: usize) -> f32 {
        self.weights[out_i * self.in_dim + in_i]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuralNet {
    pub layers: Vec<DenseLayer>,
}

#[derive(Clone, Debug)]
pub struct ForwardTrace {
    /// Activations for every layer including input (layer 0) through output (last layer).
    pub activations: Vec<Vec<f32>>,
    /// Pre-activation sums (z = Wx + b) for each dense layer (indexed 0..layers.len()).
    pub pre_activations: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default)]
pub struct LayerStats {
    pub weight_count: usize,
    pub bias_count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub l2_norm: f32,
    pub near_zero_frac: f32,
}

impl NeuralNet {
    /// Construct a new randomly initialized MLP with layer sizes e.g. `&[14, 16, 12, 2]`.
    pub fn new_random(layer_sizes: &[usize], rng: &mut impl Rng) -> Self {
        assert!(layer_sizes.len() >= 2);
        let mut layers = Vec::with_capacity(layer_sizes.len() - 1);
        for w in layer_sizes.windows(2) {
            layers.push(DenseLayer::random(w[0], w[1], rng));
        }
        Self { layers }
    }

    pub fn layer_sizes(&self) -> Vec<usize> {
        let mut sizes = Vec::with_capacity(self.layers.len() + 1);
        if let Some(first) = self.layers.first() {
            sizes.push(first.in_dim);
            for l in &self.layers {
                sizes.push(l.out_dim);
            }
        }
        sizes
    }

    pub fn architecture_label(&self) -> String {
        self.layer_sizes()
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join("-")
    }

    pub fn total_weights(&self) -> usize {
        self.layers.iter().map(|l| l.weights.len()).sum()
    }

    pub fn total_biases(&self) -> usize {
        self.layers.iter().map(|l| l.biases.len()).sum()
    }

    pub fn total_params(&self) -> usize {
        self.total_weights() + self.total_biases()
    }

    /// Zero-allocation fast forward pass for ultra-high-throughput training & gameplay.
    /// Supports layers up to 64 neurons wide without heap allocation.
    #[inline]
    pub fn forward_fast(&self, input: &[f32; INPUT_SIZE]) -> [f32; OUTPUT_SIZE] {
        let mut buf_a = [0.0_f32; 64];
        let mut buf_b = [0.0_f32; 64];

        let mut cur_len = INPUT_SIZE;
        buf_a[..INPUT_SIZE].copy_from_slice(input);

        let mut use_a_as_src = true;
        for layer in &self.layers {
            let (src, dst) = if use_a_as_src {
                (&buf_a[..cur_len], &mut buf_b[..layer.out_dim])
            } else {
                (&buf_b[..cur_len], &mut buf_a[..layer.out_dim])
            };

            let in_dim = layer.in_dim;
            for o in 0..layer.out_dim {
                let row = &layer.weights[o * in_dim..(o + 1) * in_dim];
                let mut sum = layer.biases[o];
                for i in 0..in_dim {
                    sum += row[i] * src[i];
                }
                dst[o] = sum.tanh();
            }

            cur_len = layer.out_dim;
            use_a_as_src = !use_a_as_src;
        }

        let out = if use_a_as_src { &buf_a } else { &buf_b };
        [out[0], out[1]]
    }

    /// Full instrumented forward pass returning every neuron's pre- and post-activation.
    pub fn forward_trace(&self, input: &[f32; INPUT_SIZE]) -> ForwardTrace {
        let mut activations = Vec::with_capacity(self.layers.len() + 1);
        let mut pre_activations = Vec::with_capacity(self.layers.len());

        activations.push(input.to_vec());

        for layer in &self.layers {
            let prev = activations.last().unwrap();
            let mut pre = Vec::with_capacity(layer.out_dim);
            let mut act = Vec::with_capacity(layer.out_dim);
            let in_dim = layer.in_dim;
            for o in 0..layer.out_dim {
                let row = &layer.weights[o * in_dim..(o + 1) * in_dim];
                let mut sum = layer.biases[o];
                for i in 0..in_dim {
                    sum += row[i] * prev[i];
                }
                pre.push(sum);
                act.push(sum.tanh());
            }
            pre_activations.push(pre);
            activations.push(act);
        }

        ForwardTrace {
            activations,
            pre_activations,
        }
    }

    /// Blend / Uniform-BLX crossover between two compatible parent networks.
    pub fn crossover(a: &Self, b: &Self, rng: &mut impl Rng) -> Self {
        let mut layers = Vec::with_capacity(a.layers.len());
        for (la, lb) in a.layers.iter().zip(&b.layers) {
            let mut weights = Vec::with_capacity(la.weights.len());
            for (&wa, &wb) in la.weights.iter().zip(&lb.weights) {
                let r: f32 = rng.random();
                if r < 0.42 {
                    weights.push(wa);
                } else if r < 0.84 {
                    weights.push(wb);
                } else {
                    let alpha = rng.random_range(-0.15_f32..1.15_f32);
                    weights.push((wa + alpha * (wb - wa)).clamp(-5.0, 5.0));
                }
            }
            let mut biases = Vec::with_capacity(la.biases.len());
            for (&ba, &bb) in la.biases.iter().zip(&lb.biases) {
                let alpha = rng.random_range(0.0_f32..1.0_f32);
                biases.push((ba + alpha * (bb - ba)).clamp(-4.0, 4.0));
            }
            layers.push(DenseLayer {
                in_dim: la.in_dim,
                out_dim: la.out_dim,
                weights,
                biases,
            });
        }
        Self { layers }
    }

    /// Multi-scale Gaussian mutation: fine-grained continuous adjustments + sparse exploratory jumps.
    pub fn mutate(&mut self, sigma: f32, rate: f32, rng: &mut impl Rng) {
        for layer in &mut self.layers {
            for w in &mut layer.weights {
                let r: f32 = rng.random();
                if r < rate {
                    let n = sample_standard_normal(rng);
                    let scale = if rng.random_bool(0.08) {
                        sigma * 2.8
                    } else {
                        sigma
                    };
                    *w = (*w + n * scale).clamp(-5.0, 5.0);
                }
            }
            for b in &mut layer.biases {
                if rng.random::<f32>() < rate {
                    let n = sample_standard_normal(rng);
                    *b = (*b + n * sigma * 0.8).clamp(-4.0, 4.0);
                }
            }
        }
    }

    /// Euclidean L2 parameter distance between two same-architecture brains.
    pub fn param_distance(&self, other: &Self) -> f32 {
        if self.layers.len() != other.layers.len() {
            return 0.0;
        }
        let mut sum_sq = 0.0_f32;
        let mut n = 0usize;
        for (la, lb) in self.layers.iter().zip(&other.layers) {
            if la.weights.len() != lb.weights.len() {
                return 0.0;
            }
            for (&a, &b) in la.weights.iter().zip(&lb.weights) {
                let d = a - b;
                sum_sq += d * d;
                n += 1;
            }
            for (&a, &b) in la.biases.iter().zip(&lb.biases) {
                let d = a - b;
                sum_sq += d * d;
                n += 1;
            }
        }
        if n > 0 {
            (sum_sq / n as f32).sqrt()
        } else {
            0.0
        }
    }

    pub fn layer_stats(&self, layer_idx: usize) -> LayerStats {
        let Some(layer) = self.layers.get(layer_idx) else {
            return LayerStats::default();
        };
        let n = layer.weights.len();
        if n == 0 {
            return LayerStats::default();
        }
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0_f32;
        let mut sum_sq = 0.0_f32;
        let mut near_zero = 0usize;
        for &w in &layer.weights {
            if w < min {
                min = w;
            }
            if w > max {
                max = w;
            }
            sum += w;
            sum_sq += w * w;
            if w.abs() < 0.08 {
                near_zero += 1;
            }
        }
        let mean = sum / n as f32;
        let var = (sum_sq / n as f32 - mean * mean).max(0.0);
        LayerStats {
            weight_count: n,
            bias_count: layer.biases.len(),
            min,
            max,
            mean,
            std: var.sqrt(),
            l2_norm: sum_sq.sqrt(),
            near_zero_frac: near_zero as f32 / n as f32,
        }
    }

    /// Compute a weight histogram across all layers (or a single layer if Some(idx)) in [-bound, bound].
    pub fn weight_histogram(&self, layer_filter: Option<usize>, bins: usize, bound: f32) -> Vec<usize> {
        let mut counts = vec![0usize; bins];
        for (idx, layer) in self.layers.iter().enumerate() {
            if let Some(f) = layer_filter {
                if idx != f {
                    continue;
                }
            }
            for &w in &layer.weights {
                let norm = ((w + bound) / (2.0 * bound)).clamp(0.0, 0.9999);
                let b = (norm * bins as f32) as usize;
                counts[b.min(bins - 1)] += 1;
            }
        }
        counts
    }
}

#[inline]
fn sample_standard_normal(rng: &mut impl Rng) -> f32 {
    // Box-Muller transform
    let u1: f32 = rng.random_range(1e-6_f32..1.0_f32);
    let u2: f32 = rng.random_range(0.0_f32..std::f32::consts::TAU);
    (-2.0 * u1.ln()).sqrt() * u2.cos()
}

/// Rich telemetry recorded for each training generation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GenerationMetrics {
    pub generation: u64,
    pub best_fitness: f32,
    pub top10_fitness: f32,
    pub mean_fitness: f32,
    pub min_fitness: f32,
    pub elo: f32,
    pub benchmark_win_rate: f32,
    pub avg_goals_for: f32,
    pub avg_goals_against: f32,
    pub avg_touches: f32,
    pub avg_saves: f32,
    pub population_diversity: f32,
    pub mutation_sigma: f32,
    pub curriculum_level: f32,
    pub gens_per_sec: f32,
}

/// Complete saved Brain artifact stored as JSON in `brains/`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BrainFile {
    pub id: String,
    pub name: String,
    pub created_at: String,
    pub updated_at: String,
    pub net: NeuralNet,
    pub generation: u64,
    pub total_matches: u64,
    pub elo: f32,
    pub best_fitness: f32,
    pub benchmark_win_rate: f32,
    pub history: Vec<GenerationMetrics>,
    pub hall_of_fame: Vec<NeuralNet>,
}

impl BrainFile {
    pub fn new(name: impl Into<String>, hidden_layers: &[usize], rng: &mut impl Rng) -> Self {
        let mut sizes = Vec::with_capacity(hidden_layers.len() + 2);
        sizes.push(INPUT_SIZE);
        sizes.extend_from_slice(hidden_layers);
        sizes.push(OUTPUT_SIZE);
        let now = Utc::now().to_rfc3339();
        let rand_suffix: u32 = rng.random_range(100000..999999);
        let name_str = name.into();
        let slug: String = name_str
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .take(24)
            .collect();
        let id = format!("{}_{}", slug.trim_matches('_'), rand_suffix);

        Self {
            id,
            name: name_str,
            created_at: now.clone(),
            updated_at: now,
            net: NeuralNet::new_random(&sizes, rng),
            generation: 0,
            total_matches: 0,
            elo: 1000.0,
            best_fitness: 0.0,
            benchmark_win_rate: 0.0,
            history: Vec::new(),
            hall_of_fame: Vec::new(),
        }
    }

    pub fn touch_updated(&mut self) {
        self.updated_at = Utc::now().to_rfc3339();
    }

    pub fn skill_tier(&self) -> &'static str {
        if self.generation == 0 {
            "UNTRAINED"
        } else if self.elo < 1120.0 {
            "NOVICE"
        } else if self.elo < 1280.0 {
            "AMATEUR"
        } else if self.elo < 1460.0 {
            "CLUB"
        } else if self.elo < 1640.0 {
            "PRO"
        } else {
            "APEX"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn fast_and_trace_forward_match_exactly() {
        let mut rng = SmallRng::seed_from_u64(42);
        let net = NeuralNet::new_random(&[INPUT_SIZE, 16, 12, OUTPUT_SIZE], &mut rng);
        let input = [
            -0.4, 0.25, 0.1, -0.3, 0.55, -0.18, 0.72, -0.44, 0.95, -0.43, 0.52, 0.6, 0.15, -1.0,
        ];
        let fast = net.forward_fast(&input);
        let trace = net.forward_trace(&input);
        let traced_out = trace.activations.last().unwrap();
        assert!((fast[0] - traced_out[0]).abs() < 1e-6);
        assert!((fast[1] - traced_out[1]).abs() < 1e-6);
    }

    #[test]
    fn brain_file_json_roundtrip() {
        let mut rng = SmallRng::seed_from_u64(99);
        let b = BrainFile::new("TEST-BRAIN", &[16, 12], &mut rng);
        let raw = serde_json::to_string(&b).unwrap();
        let parsed: BrainFile = serde_json::from_str(&raw).unwrap();
        assert_eq!(b.id, parsed.id);
        assert_eq!(b.net.total_params(), parsed.net.total_params());
    }
}
