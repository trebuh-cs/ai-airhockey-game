use std::f32::consts::TAU;

use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, OutputStreamHandle, Sink};

const SAMPLE_RATE: u32 = 44_100;

/// Procedural low-latency sound effects engine (zero external audio asset files).
/// Synthesizes crisp tactile air-hockey clacks, wall tocks, escalating Clash smashes,
/// and clean harmonic goal chimes directly in memory.
pub struct SoundEngine {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    pub enabled: bool,
    pub volume: f32,
}

impl SoundEngine {
    pub fn new() -> Self {
        match OutputStream::try_default() {
            Ok((stream, handle)) => Self {
                _stream: Some(stream),
                handle: Some(handle),
                enabled: true,
                volume: 0.72,
            },
            Err(_) => Self {
                _stream: None,
                handle: None,
                enabled: false,
                volume: 0.72,
            },
        }
    }

    fn play_samples(&self, samples: Vec<f32>, gain: f32) {
        if !self.enabled || self.volume <= 0.01 {
            return;
        }
        let Some(ref handle) = self.handle else {
            return;
        };
        if let Ok(sink) = Sink::try_new(handle) {
            sink.set_volume((self.volume * gain).clamp(0.0, 1.5));
            sink.append(SamplesBuffer::new(1, SAMPLE_RATE, samples));
            sink.detach();
        }
    }

    /// Crisp tactile acrylic/mallet clack on normal paddle-puck contact.
    pub fn play_paddle_hit(&self, intensity: f32) {
        let intens = intensity.clamp(0.2, 1.5);
        let dur_s = 0.068;
        let n = (SAMPLE_RATE as f32 * dur_s) as usize;
        let mut out = Vec::with_capacity(n);

        let f_body = 320.0 + intens * 190.0;
        let f_click = 1150.0 + intens * 420.0;
        let mut noise_state: u32 = 0x5A3C_91E7;

        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;
            // Short sharp transient click (first 7ms)
            let env_click = (-t * 360.0).exp();
            // Punchy hollow mallet body resonance
            let env_body = (-t * 58.0).exp();
            // Filtered percussive noise snap
            let env_snap = (-t * 280.0).exp();

            noise_state = noise_state.wrapping_mul(1664525).wrapping_add(1013904223);
            let white = ((noise_state >> 9) as f32 / ((1u32 << 23) as f32)) * 2.0 - 1.0;

            let s = (TAU * f_body * t).sin() * env_body * 0.52
                + (TAU * f_click * t).sin() * env_click * 0.34
                + white * env_snap * 0.28;
            out.push((s * (0.55 + 0.45 * intens)).tanh() * 0.78);
        }
        self.play_samples(out, 0.85);
    }

    /// Tight crisp rail ricochet tock on table cushion / corner bounce.
    pub fn play_wall_hit(&self, intensity: f32) {
        let intens = intensity.clamp(0.15, 1.3);
        let dur_s = 0.048;
        let n = (SAMPLE_RATE as f32 * dur_s) as usize;
        let mut out = Vec::with_capacity(n);

        let f1 = 680.0 + intens * 220.0;
        let f2 = f1 * 1.48;
        let mut noise_state: u32 = 0x1357_9BDF;

        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env1 = (-t * 95.0).exp();
            let env2 = (-t * 240.0).exp();

            noise_state = noise_state.wrapping_mul(1664525).wrapping_add(1013904223);
            let white = ((noise_state >> 9) as f32 / ((1u32 << 23) as f32)) * 2.0 - 1.0;

            let s = (TAU * f1 * t).sin() * env1 * 0.44
                + (TAU * f2 * t).sin() * env2 * 0.26
                + white * env2 * 0.16;
            out.push((s * (0.40 + 0.50 * intens)).clamp(-0.9, 0.9) * 0.62);
        }
        self.play_samples(out, 0.65);
    }

    /// Subtle mechanical click when arming the timed strike window (gives clear timing feel).
    pub fn play_strike_arm(&self) {
        let dur_s = 0.026;
        let n = (SAMPLE_RATE as f32 * dur_s) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = (-t * 185.0).exp();
            let f = 920.0 + t * 5500.0;
            let s = (TAU * f * t).sin() * env * 0.24;
            out.push(s);
        }
        self.play_samples(out, 0.55);
    }

    /// Explosive kinetic Power-Strike / Clash impact!
    /// Escalates musically in pitch, harmonics, and sub-bass punch with each consecutive `stack`!
    pub fn play_power_strike(&self, stack: u32) {
        let lvl = stack.clamp(1, 6);
        let dur_s = 0.22 + (lvl as f32 * 0.028);
        let n = (SAMPLE_RATE as f32 * dur_s) as usize;
        let mut out = Vec::with_capacity(n);

        // Rising pentatonic pitch scale per Clash stack (creates huge rally hype!)
        let semitones: [f32; 6] = [0.0, 2.0, 4.0, 7.0, 9.0, 12.0];
        let pitch_mult = 2.0_f32.powf(semitones[(lvl - 1) as usize] / 12.0);
        let ring_f = 520.0 * pitch_mult;
        let ring_f2 = ring_f * 1.5;

        let mut phase_sub = 0.0_f32;
        let mut noise_state: u32 = 0xDEAD_BEEF ^ (lvl * 7919);

        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;

            // 1. Deep sub-bass kinetic thump sweeping 210 Hz -> 48 Hz
            let f_sub = 48.0 + 165.0 * (-t * 28.0).exp();
            phase_sub += TAU * f_sub / SAMPLE_RATE as f32;
            let env_sub = (-t * 14.0).exp();
            let sub = phase_sub.sin() * env_sub * 0.72;

            // 2. Crisp kinetic crack burst (first 14ms)
            noise_state = noise_state.wrapping_mul(1664525).wrapping_add(1013904223);
            let white = ((noise_state >> 9) as f32 / ((1u32 << 23) as f32)) * 2.0 - 1.0;
            let env_crack = (-t * 170.0).exp();
            let crack = white * env_crack * 0.55;

            // 3. Rising crystalline/metallic clash harmonic
            let env_ring = (-t * (11.5 - lvl as f32 * 0.7).max(6.5)).exp();
            let ring = ((TAU * ring_f * t).sin() * 0.42
                + (TAU * ring_f2 * t).sin() * 0.24
                + (TAU * ring_f * 2.0 * t).sin() * 0.14 * (-t * 26.0).exp())
                * env_ring;

            let raw = (sub + crack + ring) * (0.95 + 0.08 * lvl as f32);
            // Clean soft-clip saturation for punch without digital harshness
            out.push((raw * 1.25).tanh() * 0.90);
        }
        self.play_samples(out, 1.0);
    }

    /// Clean rewarding goal chime + pocket thud.
    pub fn play_goal(&self, left_scored: bool) {
        let dur_s = 0.48;
        let n = (SAMPLE_RATE as f32 * dur_s) as usize;
        let mut out = Vec::with_capacity(n);

        // Rising crisp chord for Left/Player, deeper descending tone for Right/Opponent
        let (f_a, f_b, f_c) = if left_scored {
            (440.0_f32, 659.25_f32, 880.0_f32)
        } else {
            (392.0_f32, 311.13_f32, 261.63_f32)
        };

        let mut phase_thud = 0.0_f32;
        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;

            // Goal pocket thump
            let f_thud = 60.0 + 95.0 * (-t * 32.0).exp();
            phase_thud += TAU * f_thud / SAMPLE_RATE as f32;
            let thud = phase_thud.sin() * (-t * 18.0).exp() * 0.48;

            // Arpeggiated clean synth tones
            let env_a = (-t * 7.5).exp();
            let env_b = if t > 0.07 {
                (-(t - 0.07) * 6.5).exp()
            } else {
                0.0
            };
            let env_c = if t > 0.14 {
                (-(t - 0.14) * 5.2).exp()
            } else {
                0.0
            };

            let tone = (TAU * f_a * t).sin() * env_a * 0.30
                + (TAU * f_b * t).sin() * env_b * 0.30
                + (TAU * f_c * t).sin() * env_c * 0.26;

            out.push((thud + tone).tanh() * 0.82);
        }
        self.play_samples(out, 0.92);
    }
}
