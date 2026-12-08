/// Larger table dimensions in simulation units (~55% more playable rink area).
/// Horizontal table: X in [-HALF_W, HALF_W], Y in [-HALF_H, HALF_H].
/// Left player defends X = -HALF_W; Right player defends X = +HALF_W.
pub const HALF_W: f32 = 1.24;
pub const HALF_H: f32 = 0.70;
pub const CORNER_RADIUS: f32 = 0.16;
pub const GOAL_HALF_H: f32 = 0.215;
pub const GOAL_DEPTH: f32 = 0.12;

pub const MALLET_RADIUS: f32 = 0.072;
pub const PUCK_RADIUS: f32 = 0.044;

// Base ball speed lowered to ~70% of previous (2.55 -> 1.78).
// Alternating touches between players continuously build `speed_level` (walls do NOT break it!).
pub const BASE_PUCK_SPEED: f32 = 1.78;
pub const SPEED_STEP_BASE: f32 = 0.135; // +0.135 per speed level up to 20
pub const SPEED_STEP_HIGH: f32 = 0.095; // +0.095 per speed level above 20
pub const ABSOLUTE_MAX_PUCK_SPEED: f32 = 7.40;

pub const MAX_MALLET_SPEED: f32 = 2.05;
pub const MAX_HUMAN_TRACK_SPEED: f32 = 22.0; // Instant 1:1 cursor tracking; impact capped to MAX_MALLET_SPEED
pub const MALLET_ACCEL: f32 = 26.0;
pub const PUCK_DAMPING_PER_SEC: f32 = 0.996; // Very low air-table friction so rally speed stays alive
pub const WALL_RESTITUTION: f32 = 0.96;
pub const MALLET_RESTITUTION: f32 = 0.90;

// Timed Click-Hit / Overdrive Breaker mechanic
pub const STRIKE_WINDOW: f32 = 0.14;           // Active pre-hit click window (~8.5 frames)
pub const STRIKE_GRACE_AFTER_HIT: f32 = 0.055; // Brief post-hit human grace for standard hits
pub const STRIKE_COOLDOWN: f32 = 0.34;         // Recovery between click attempts
pub const OVERDRIVE_SPEED_THRESHOLD: u32 = 20; // Speed 20+ click-hit arms Guard-Break Disable!
pub const DISABLE_DURATION: f32 = 2.6;         // Enemy disabled for 2.6s if they fail to parry Breaker

pub const FIXED_DT: f32 = 1.0 / 60.0;
pub const BASE_PHYSICS_SUBSTEPS: usize = 6;

pub const HEATMAP_COLS: usize = 34;
pub const HEATMAP_ROWS: usize = 20;

/// Compute the target puck speed for a given rally `speed_level`.
#[inline]
pub fn speed_for_level(level: u32) -> f32 {
    if level <= OVERDRIVE_SPEED_THRESHOLD {
        BASE_PUCK_SPEED + level as f32 * SPEED_STEP_BASE
    } else {
        (BASE_PUCK_SPEED
            + OVERDRIVE_SPEED_THRESHOLD as f32 * SPEED_STEP_BASE
            + (level - OVERDRIVE_SPEED_THRESHOLD) as f32 * SPEED_STEP_HIGH)
            .min(ABSOLUTE_MAX_PUCK_SPEED)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    #[inline]
    pub fn opponent(self) -> Self {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn len_sq(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l = self.len();
        if l > 1e-6 {
            Self {
                x: self.x / l,
                y: self.y / l,
            }
        } else {
            Self::ZERO
        }
    }

    #[inline]
    pub fn clamp_len(self, max_len: f32) -> Self {
        let l2 = self.len_sq();
        if l2 > max_len * max_len {
            let s = max_len / l2.sqrt();
            Self {
                x: self.x * s,
                y: self.y * s,
            }
        } else {
            self
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pos: Vec2,
    pub vel: Vec2,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Spark {
    pub pos: Vec2,
    pub vel: Vec2,
    pub life: f32,
    pub max_life: f32,
    pub is_accent: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ImpactRipple {
    pub pos: Vec2,
    pub radius: f32,
    pub max_radius: f32,
    pub life: f32,
    pub max_life: f32,
    pub is_accent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BannerKind {
    PowerStrike,
    BreakerArmed,
    ClashParry,
    Disabled,
}

#[derive(Clone, Copy, Debug)]
pub struct StepEvents {
    pub scored_by: Option<Side>,
    pub left_hit_puck: bool,
    pub right_hit_puck: bool,
    pub left_shot_speed: f32,
    pub right_shot_speed: f32,
    pub left_saved: bool,
    pub right_saved: bool,
    pub wall_hit: bool,
    pub shield_bounce_by: Option<Side>,
    pub hit_intensity: f32,
    pub power_strike_by: Option<Side>,
    pub power_strike_parry: bool,
    pub power_strike_armed_breaker: bool,
    pub disabled_player: Option<Side>,
    pub strike_armed_by: Option<Side>,
    pub speed_level: u32,
}

impl Default for StepEvents {
    fn default() -> Self {
        Self {
            scored_by: None,
            left_hit_puck: false,
            right_hit_puck: false,
            left_shot_speed: 0.0,
            right_shot_speed: 0.0,
            left_saved: false,
            right_saved: false,
            wall_hit: false,
            shield_bounce_by: None,
            hit_intensity: 0.0,
            power_strike_by: None,
            power_strike_parry: false,
            power_strike_armed_breaker: false,
            disabled_player: None,
            strike_armed_by: None,
            speed_level: 0,
        }
    }
}

/// Complete air hockey match state.
/// Fast headless simulation when `track_fx = false`; rich hit-stop & visual telemetry when `track_fx = true`.
#[derive(Clone, Debug)]
pub struct AirHockeyEnv {
    pub left: Body,
    pub right: Body,
    pub puck: Body,
    pub score_left: u32,
    pub score_right: u32,
    pub last_touch: Option<Side>,
    pub ticks: u32,
    pub rally_ticks: u32,
    pub longest_rally_ticks: u32,
    pub goal_pause_timer: f32,
    pub last_scorer: Option<Side>,
    pub screen_shake: f32,
    pub stall_ticks: u32,
    pub track_fx: bool,

    // Alternating-touch rally speed system (only resets on a Goal!)
    pub speed_level: u32,
    pub last_speed_touch: Option<Side>,
    /// Set when a player lands a Click-Hit at `speed_level >= 20`.
    /// If the opponent touches the puck without landing a Click-Hit, the opponent is disabled!
    pub overdrive_armed_by: Option<Side>,

    // Per-side Click-Hit & Disabled timers
    pub left_strike_window: f32,
    pub left_strike_cooldown: f32,
    pub left_recent_hit_timer: f32,
    pub left_recent_hit_alternated: bool,
    pub left_disabled_timer: f32,

    pub right_strike_window: f32,
    pub right_strike_cooldown: f32,
    pub right_recent_hit_timer: f32,
    pub right_recent_hit_alternated: bool,
    pub right_disabled_timer: f32,

    pub hit_stop_frames: u32,

    // Visual telemetry (only populated when track_fx == true)
    pub puck_trail: Vec<Vec2>,
    pub sparks: Vec<Spark>,
    pub ripples: Vec<ImpactRipple>,
    pub heatmap: Vec<f32>,
    pub left_target_vel: Vec2,
    pub right_target_vel: Vec2,
    pub banner_timer: f32,
    pub banner_pos: Vec2,
    pub banner_kind: BannerKind,
    pub banner_speed_lvl: u32,
    pub banner_is_left: bool,
}

impl AirHockeyEnv {
    pub fn new(track_fx: bool) -> Self {
        let mut env = Self {
            left: Body {
                pos: Vec2::new(-0.78, 0.0),
                vel: Vec2::ZERO,
                radius: MALLET_RADIUS,
            },
            right: Body {
                pos: Vec2::new(0.78, 0.0),
                vel: Vec2::ZERO,
                radius: MALLET_RADIUS,
            },
            puck: Body {
                pos: Vec2::ZERO,
                vel: Vec2::ZERO,
                radius: PUCK_RADIUS,
            },
            score_left: 0,
            score_right: 0,
            last_touch: None,
            ticks: 0,
            rally_ticks: 0,
            longest_rally_ticks: 0,
            goal_pause_timer: 0.0,
            last_scorer: None,
            screen_shake: 0.0,
            stall_ticks: 0,
            track_fx,
            speed_level: 0,
            last_speed_touch: None,
            overdrive_armed_by: None,
            left_strike_window: 0.0,
            left_strike_cooldown: 0.0,
            left_recent_hit_timer: 0.0,
            left_recent_hit_alternated: false,
            left_disabled_timer: 0.0,
            right_strike_window: 0.0,
            right_strike_cooldown: 0.0,
            right_recent_hit_timer: 0.0,
            right_recent_hit_alternated: false,
            right_disabled_timer: 0.0,
            hit_stop_frames: 0,
            puck_trail: if track_fx {
                Vec::with_capacity(48)
            } else {
                Vec::new()
            },
            sparks: Vec::new(),
            ripples: Vec::new(),
            heatmap: if track_fx {
                vec![0.0; HEATMAP_COLS * HEATMAP_ROWS]
            } else {
                Vec::new()
            },
            left_target_vel: Vec2::ZERO,
            right_target_vel: Vec2::ZERO,
            banner_timer: 0.0,
            banner_pos: Vec2::ZERO,
            banner_kind: BannerKind::PowerStrike,
            banner_speed_lvl: 0,
            banner_is_left: true,
        };
        env.reset_faceoff(None, 0.0, 0.0);
        env
    }

    #[inline]
    pub fn is_disabled(&self, side: Side) -> bool {
        match side {
            Side::Left => self.left_disabled_timer > 0.0,
            Side::Right => self.right_disabled_timer > 0.0,
        }
    }

    #[inline]
    pub fn is_goal_sealed(&self, owner: Side) -> bool {
        self.last_touch == Some(owner)
    }

    pub fn reset_match(&mut self) {
        self.score_left = 0;
        self.score_right = 0;
        self.ticks = 0;
        self.rally_ticks = 0;
        self.longest_rally_ticks = 0;
        self.last_scorer = None;
        self.goal_pause_timer = 0.0;
        self.screen_shake = 0.0;
        self.hit_stop_frames = 0;
        self.banner_timer = 0.0;
        self.puck_trail.clear();
        self.sparks.clear();
        self.ripples.clear();
        for v in &mut self.heatmap {
            *v = 0.0;
        }
        self.reset_faceoff(None, 0.0, 0.0);
    }

    pub fn reset_faceoff(&mut self, serve_to: Option<Side>, init_vx: f32, init_vy: f32) {
        self.left.pos = Vec2::new(-0.78, 0.0);
        self.left.vel = Vec2::ZERO;
        self.right.pos = Vec2::new(0.78, 0.0);
        self.right.vel = Vec2::ZERO;
        self.puck.pos = match serve_to {
            Some(Side::Left) => Vec2::new(-0.28, 0.0),
            Some(Side::Right) => Vec2::new(0.28, 0.0),
            None => Vec2::ZERO,
        };
        self.puck.vel = Vec2::new(init_vx, init_vy);
        self.last_touch = None;
        self.rally_ticks = 0;
        self.stall_ticks = 0;

        // Only a goal / face-off resets speed buildup, breaker state, and disable timers
        self.speed_level = 0;
        self.last_speed_touch = None;
        self.overdrive_armed_by = None;

        self.left_strike_window = 0.0;
        self.left_strike_cooldown = 0.0;
        self.left_recent_hit_timer = 0.0;
        self.left_recent_hit_alternated = false;
        self.left_disabled_timer = 0.0;

        self.right_strike_window = 0.0;
        self.right_strike_cooldown = 0.0;
        self.right_recent_hit_timer = 0.0;
        self.right_recent_hit_alternated = false;
        self.right_disabled_timer = 0.0;

        self.hit_stop_frames = 0;
        self.puck_trail.clear();
    }

    /// Extract 20 high-signal canonical tactical inputs from the perspective of `side`.
    /// Includes bounce-aware intercept predictions, contact ETA, rally speed level,
    /// Breaker threat indicator, and disabled-player status.
    #[inline]
    pub fn observe(&self, side: Side) -> [f32; 20] {
        let (me, opp, sign, my_cd, my_dis, opp_dis) = match side {
            Side::Left => (
                &self.left,
                &self.right,
                1.0_f32,
                self.left_strike_cooldown,
                self.left_disabled_timer,
                self.right_disabled_timer,
            ),
            Side::Right => (
                &self.right,
                &self.left,
                -1.0_f32,
                self.right_strike_cooldown,
                self.right_disabled_timer,
                self.left_disabled_timer,
            ),
        };

        let sx = me.pos.x * sign;
        let sy = me.pos.y;
        let svx = me.vel.x * sign;
        let svy = me.vel.y;

        let px = self.puck.pos.x * sign;
        let py = self.puck.pos.y;
        let pvx = self.puck.vel.x * sign;
        let pvy = self.puck.vel.y;

        let ox = opp.pos.x * sign;
        let oy = opp.pos.y;

        let dx = px - sx;
        let dy = py - sy;
        let dist = (dx * dx + dy * dy).sqrt();

        // Bounce-aware predicted puck Y when crossing my current X (if approaching)
        let intercept_y = if pvx < -0.15 && px > sx {
            let t = ((sx - px) / pvx).clamp(0.0, 1.5);
            reflect_y(py + pvy * t)
        } else {
            py
        };

        // Bounce-aware predicted puck Y at my goal line (-HALF_W)
        let goal_line_y = if pvx < -0.15 {
            let t = ((-HALF_W - px) / pvx).clamp(0.0, 2.0);
            reflect_y(py + pvy * t)
        } else {
            py * 0.5
        };

        // Estimated closing time-to-contact (crucial for timing Click-Hits & Breaker parries!)
        let rel_vx = pvx - svx;
        let rel_vy = pvy - svy;
        let closing_speed = if dist > 1e-4 {
            (-(dx * rel_vx + dy * rel_vy) / dist).max(0.0)
        } else {
            0.0
        };
        let surface_gap = (dist - (MALLET_RADIUS + PUCK_RADIUS)).max(0.0);
        let t_contact = if closing_speed > 0.1 {
            (surface_gap / closing_speed).clamp(0.0, 1.0)
        } else {
            (surface_gap / 1.5).clamp(0.0, 1.0)
        };
        // Map so +1.0 = imminent contact right now, -1.0 = far away
        let contact_urgency = 1.0 - 2.0 * t_contact;

        let spd_norm = (self.speed_level as f32 / OVERDRIVE_SPEED_THRESHOLD as f32).clamp(0.0, 2.0);
        let breaker_signal = match self.overdrive_armed_by {
            Some(s) if s == side.opponent() => 1.0, // Incoming lethal Breaker! Parry or get disabled!
            Some(_) => -1.0,                        // Our own Breaker is active!
            None => 0.0,
        };
        let strike_ready = if my_cd <= 0.001 {
            1.0
        } else {
            (1.0 - 2.0 * (my_cd / STRIKE_COOLDOWN)).clamp(-1.0, 1.0)
        };
        let disable_signal = if opp_dis > 0.0 {
            (opp_dis / DISABLE_DURATION).clamp(0.2, 1.0)
        } else if my_dis > 0.0 {
            -(my_dis / DISABLE_DURATION).clamp(0.2, 1.0)
        } else {
            0.0
        };

        [
            ((sx + 0.5 * HALF_W) / (0.5 * HALF_W)).clamp(-1.0, 1.0), // 0: self_x
            (sy / HALF_H).clamp(-1.0, 1.0),                          // 1: self_y
            (svx / MAX_MALLET_SPEED).clamp(-1.2, 1.2),               // 2: self_vx
            (svy / MAX_MALLET_SPEED).clamp(-1.2, 1.2),               // 3: self_vy
            (px / HALF_W).clamp(-1.1, 1.1),                          // 4: puck_x
            (py / HALF_H).clamp(-1.0, 1.0),                          // 5: puck_y
            (pvx / (BASE_PUCK_SPEED * 1.5)).clamp(-2.8, 2.8),        // 6: puck_vx
            (pvy / (BASE_PUCK_SPEED * 1.5)).clamp(-2.8, 2.8),        // 7: puck_vy
            (dx / HALF_W).clamp(-2.0, 2.0),                          // 8: rel_puck_x
            (dy / HALF_H).clamp(-2.0, 2.0),                          // 9: rel_puck_y
            (dist / HALF_W).clamp(0.0, 2.0) - 0.5,                   // 10: puck_dist
            (intercept_y / HALF_H).clamp(-1.0, 1.0),                 // 11: intercept_y (bounce-aware!)
            (goal_line_y / HALF_H).clamp(-1.0, 1.0),                 // 12: goal_line_y (bounce-aware!)
            contact_urgency.clamp(-1.0, 1.0),                        // 13: time_to_contact urgency
            ((ox - 0.5 * HALF_W) / (0.5 * HALF_W)).clamp(-1.0, 1.0), // 14: opp_x
            (oy / HALF_H).clamp(-1.0, 1.0),                          // 15: opp_y
            spd_norm,                                                // 16: speed_level / 20
            breaker_signal,                                          // 17: incoming/active Breaker
            strike_ready,                                            // 18: click-hit cooldown ready
            disable_signal,                                          // 19: disabled state
        ]
    }

    #[inline]
    pub fn action_to_world_cmd(side: Side, out: [f32; 3]) -> (Vec2, bool) {
        let sign = match side {
            Side::Left => 1.0,
            Side::Right => -1.0,
        };
        let vel = Vec2::new(
            out[0].clamp(-1.0, 1.0) * sign * MAX_MALLET_SPEED,
            out[1].clamp(-1.0, 1.0) * MAX_MALLET_SPEED,
        )
        .clamp_len(MAX_MALLET_SPEED);
        let trigger_strike = out[2] > 0.42;
        (vel, trigger_strike)
    }

    pub fn step_human_left(
        &mut self,
        left_target_pos: Vec2,
        left_strike_click: bool,
        right_vel_cmd: Vec2,
        right_strike_cmd: bool,
        dt: f32,
    ) -> StepEvents {
        self.step_internal(
            Some(left_target_pos),
            Vec2::ZERO,
            left_strike_click,
            right_vel_cmd,
            right_strike_cmd,
            dt,
            false,
        )
    }

    pub fn step(
        &mut self,
        left_vel_cmd: Vec2,
        left_strike_cmd: bool,
        right_vel_cmd: Vec2,
        right_strike_cmd: bool,
        dt: f32,
        instant_reset_on_goal: bool,
    ) -> StepEvents {
        self.step_internal(
            None,
            left_vel_cmd,
            left_strike_cmd,
            right_vel_cmd,
            right_strike_cmd,
            dt,
            instant_reset_on_goal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        human_left_pos: Option<Vec2>,
        left_vel_cmd: Vec2,
        left_strike_cmd: bool,
        right_vel_cmd: Vec2,
        right_strike_cmd: bool,
        dt: f32,
        instant_reset_on_goal: bool,
    ) -> StepEvents {
        let mut events = StepEvents {
            speed_level: self.speed_level,
            ..Default::default()
        };
        self.ticks += 1;
        self.left_target_vel = left_vel_cmd;
        self.right_target_vel = right_vel_cmd;

        if self.track_fx {
            self.update_fx(dt);
        }

        // Hit-stop impact freeze frames (interactive visual play only — never slows training!)
        if self.track_fx && self.hit_stop_frames > 0 {
            self.hit_stop_frames -= 1;
            // Buffer human click during hit-stop so inputs are never dropped
            if left_strike_cmd && !self.is_disabled(Side::Left) && self.left_strike_cooldown <= 0.0
            {
                self.left_strike_window = STRIKE_WINDOW;
                self.left_strike_cooldown = STRIKE_COOLDOWN;
                events.strike_armed_by = Some(Side::Left);
            }
            return events;
        }

        // Goal celebration pause
        if self.goal_pause_timer > 0.0 {
            self.goal_pause_timer = (self.goal_pause_timer - dt).max(0.0);
            if let Some(target_pos) = human_left_pos {
                update_human_mallet(&mut self.left, Side::Left, target_pos, dt);
            }
            self.puck.vel.x *= 0.90;
            self.puck.vel.y *= 0.90;
            self.puck.pos.x += self.puck.vel.x * dt;
            self.puck.pos.y += self.puck.vel.y * dt;
            if self.goal_pause_timer <= 0.0 {
                let serve_to = self.last_scorer.map(|s| s.opponent());
                self.reset_faceoff(serve_to, 0.0, 0.0);
            }
            return events;
        }

        // Tick per-side timers
        self.left_strike_window = (self.left_strike_window - dt).max(0.0);
        self.left_strike_cooldown = (self.left_strike_cooldown - dt).max(0.0);
        self.left_recent_hit_timer = (self.left_recent_hit_timer - dt).max(0.0);
        self.left_disabled_timer = (self.left_disabled_timer - dt).max(0.0);

        self.right_strike_window = (self.right_strike_window - dt).max(0.0);
        self.right_strike_cooldown = (self.right_strike_cooldown - dt).max(0.0);
        self.right_recent_hit_timer = (self.right_recent_hit_timer - dt).max(0.0);
        self.right_disabled_timer = (self.right_disabled_timer - dt).max(0.0);

        // Process Click-Hit triggers (disabled players cannot arm strikes)
        if left_strike_cmd && !self.is_disabled(Side::Left) && self.left_strike_cooldown <= 0.0 {
            self.left_strike_cooldown = STRIKE_COOLDOWN;
            if self.left_recent_hit_timer > 0.0 && self.last_touch == Some(Side::Left) {
                self.left_recent_hit_timer = 0.0;
                let extra_inc = self.left_recent_hit_alternated;
                self.left_recent_hit_alternated = false;
                self.apply_retroactive_power_strike(Side::Left, extra_inc, &mut events);
            } else {
                self.left_strike_window = STRIKE_WINDOW;
                events.strike_armed_by = Some(Side::Left);
            }
        }
        if right_strike_cmd && !self.is_disabled(Side::Right) && self.right_strike_cooldown <= 0.0 {
            self.right_strike_cooldown = STRIKE_COOLDOWN;
            if self.right_recent_hit_timer > 0.0 && self.last_touch == Some(Side::Right) {
                self.right_recent_hit_timer = 0.0;
                let extra_inc = self.right_recent_hit_alternated;
                self.right_recent_hit_alternated = false;
                self.apply_retroactive_power_strike(Side::Right, extra_inc, &mut events);
            } else {
                self.right_strike_window = STRIKE_WINDOW;
                if events.strike_armed_by.is_none() {
                    events.strike_armed_by = Some(Side::Right);
                }
            }
        }

        // Dynamic substepping prevents tunneling even at SPD 30+ (7.4 speed!)
        let cur_speed_cap = speed_for_level(self.speed_level);
        let substeps = if self.speed_level >= 16 || human_left_pos.is_some() {
            BASE_PHYSICS_SUBSTEPS * 2
        } else {
            BASE_PHYSICS_SUBSTEPS
        };
        let sub_dt = dt / substeps as f32;
        let damp = PUCK_DAMPING_PER_SEC.powf(sub_dt * 60.0);

        let human_start = self.left.pos;
        let human_end = human_left_pos.map(|p| {
            let clamped = clamp_mallet_pos(Side::Left, p);
            let delta = Vec2::new(clamped.x - human_start.x, clamped.y - human_start.y);
            let max_step = MAX_HUMAN_TRACK_SPEED * dt;
            let clamped_delta = delta.clamp_len(max_step);
            clamp_mallet_pos(
                Side::Left,
                Vec2::new(
                    human_start.x + clamped_delta.x,
                    human_start.y + clamped_delta.y,
                ),
            )
        });

        for s in 0..substeps {
            // 1. Update mallets (players can still reposition while disabled, just cannot interact with puck)
            if let Some(end_pos) = human_end {
                let t = (s + 1) as f32 / substeps as f32;
                let prev = self.left.pos;
                let next = Vec2::new(
                    human_start.x + (end_pos.x - human_start.x) * t,
                    human_start.y + (end_pos.y - human_start.y) * t,
                );
                let raw_v = Vec2::new((next.x - prev.x) / sub_dt, (next.y - prev.y) / sub_dt);
                self.left.pos = next;
                self.left.vel = raw_v.clamp_len(MAX_MALLET_SPEED);
                self.left_target_vel = self.left.vel;
            } else {
                update_mallet(&mut self.left, Side::Left, left_vel_cmd, sub_dt);
            }
            update_mallet(&mut self.right, Side::Right, right_vel_cmd, sub_dt);

            // 2. Integrate puck
            self.puck.pos.x += self.puck.vel.x * sub_dt;
            self.puck.pos.y += self.puck.vel.y * sub_dt;
            self.puck.vel.x *= damp;
            self.puck.vel.y *= damp;
            let live_cap = speed_for_level(self.speed_level);
            self.puck.vel = self.puck.vel.clamp_len(live_cap.max(cur_speed_cap));

            // 3. Left Mallet-Puck interaction (skipped completely if Left is disabled!)
            if !self.is_disabled(Side::Left) && overlaps(&self.left, &self.puck) {
                self.handle_mallet_contact(Side::Left, &mut events);
            }

            // 4. Right Mallet-Puck interaction (skipped completely if Right is disabled!)
            if !self.is_disabled(Side::Right) && overlaps(&self.right, &self.puck) {
                self.handle_mallet_contact(Side::Right, &mut events);
            }

            // 5. Puck-Wall, Rounded Corners, Sealed Own-Goal Shield Wall, and Goal detection
            match resolve_puck_walls(&mut self.puck, self.last_touch) {
                WallResult::Goal(scorer) => {
                    events.scored_by = Some(scorer);
                    match scorer {
                        Side::Left => self.score_left += 1,
                        Side::Right => self.score_right += 1,
                    }
                    self.last_scorer = Some(scorer);
                    self.longest_rally_ticks = self.longest_rally_ticks.max(self.rally_ticks);

                    // ONLY a goal ends the rally speedup!
                    self.speed_level = 0;
                    self.last_speed_touch = None;
                    self.overdrive_armed_by = None;

                    if self.track_fx {
                        let gx = if scorer == Side::Left { HALF_W } else { -HALF_W };
                        self.spawn_goal_burst(
                            Vec2::new(gx, self.puck.pos.y.clamp(-GOAL_HALF_H, GOAL_HALF_H)),
                            scorer == Side::Left,
                        );
                        self.screen_shake = 0.026;
                    }

                    if instant_reset_on_goal {
                        let serve_to = Some(scorer.opponent());
                        self.reset_faceoff(serve_to, 0.0, 0.0);
                    } else {
                        self.goal_pause_timer = 0.95;
                    }
                    break;
                }
                WallResult::ShieldBounce(impact_pos, intensity, owner) => {
                    // Own-goal shield wall saved the goal! Does NOT break speed_level!
                    events.wall_hit = true;
                    events.shield_bounce_by = Some(owner);
                    events.hit_intensity = events.hit_intensity.max(intensity);
                    if self.track_fx {
                        self.spawn_impact(impact_pos, intensity.max(0.6), owner == Side::Left);
                    }
                }
                WallResult::Bounce(impact_pos, intensity) => {
                    // Walls do NOT break rally speedup or Breaker state!
                    events.wall_hit = true;
                    events.hit_intensity = events.hit_intensity.max(intensity);
                    if self.track_fx && intensity > 0.25 {
                        self.spawn_impact(impact_pos, intensity * 0.55, false);
                    }
                }
                WallResult::None => {}
            }
        }

        events.speed_level = self.speed_level;

        // Rally & anti-stall tracking
        self.rally_ticks += 1;
        if self.puck.vel.len_sq() < 0.005 {
            self.stall_ticks += 1;
            if self.stall_ticks > 150 {
                let to_center = Vec2::new(-self.puck.pos.x, -self.puck.pos.y).normalized();
                self.puck.vel.x += to_center.x * 0.45;
                self.puck.vel.y += to_center.y * 0.45;
                self.stall_ticks = 0;
            }
        } else {
            self.stall_ticks = 0;
        }

        if self.track_fx {
            self.puck_trail.push(self.puck.pos);
            let max_trail = if self.overdrive_armed_by.is_some() {
                44
            } else if self.speed_level >= 10 {
                34
            } else {
                24
            };
            while self.puck_trail.len() > max_trail {
                self.puck_trail.remove(0);
            }
            let cx = (((self.puck.pos.x + HALF_W) / (2.0 * HALF_W)) * HEATMAP_COLS as f32)
                .floor() as isize;
            let cy = (((self.puck.pos.y + HALF_H) / (2.0 * HALF_H)) * HEATMAP_ROWS as f32)
                .floor() as isize;
            if cx >= 0 && cx < HEATMAP_COLS as isize && cy >= 0 && cy < HEATMAP_ROWS as isize {
                let idx = cy as usize * HEATMAP_COLS + cx as usize;
                self.heatmap[idx] += 1.0;
            }
        }

        events
    }

    fn handle_mallet_contact(&mut self, hitter: Side, events: &mut StepEvents) {
        let strike_active = match hitter {
            Side::Left => self.left_strike_window > 0.0,
            Side::Right => self.right_strike_window > 0.0,
        };

        // 1. Check incoming Overdrive Breaker (SPD >= 20 enemy click-hit)!
        let incoming_breaker = self.overdrive_armed_by == Some(hitter.opponent());
        if incoming_breaker && !strike_active {
            // FAILED TO PARRY BREAKER -> DISABLE THIS PLAYER FOR 2.6 SECONDS!
            // Puck passes straight through unhindered (disabled player cannot interact with puck).
            match hitter {
                Side::Left => {
                    self.left_disabled_timer = DISABLE_DURATION;
                    self.left_strike_window = 0.0;
                    self.left_recent_hit_timer = 0.0;
                }
                Side::Right => {
                    self.right_disabled_timer = DISABLE_DURATION;
                    self.right_strike_window = 0.0;
                    self.right_recent_hit_timer = 0.0;
                }
            }
            self.overdrive_armed_by = None;
            events.disabled_player = Some(hitter);
            events.hit_intensity = 1.9;

            if self.track_fx {
                self.hit_stop_frames = 9;
                self.screen_shake = 0.032;
                let pos = match hitter {
                    Side::Left => self.left.pos,
                    Side::Right => self.right.pos,
                };
                self.banner_timer = 0.90;
                self.banner_pos = pos;
                self.banner_kind = BannerKind::Disabled;
                self.banner_speed_lvl = self.speed_level;
                self.banner_is_left = hitter == Side::Left;
                self.spawn_guard_break_fx(pos);
            }
            return;
        }

        // 2. Physical mallet-puck collision resolution
        let pre_vx = self.puck.vel.x;
        let mallet = match hitter {
            Side::Left => self.left,
            Side::Right => self.right,
        };
        let alternated = self.last_speed_touch != Some(hitter);

        // Compute provisional speed level for this touch
        let next_level = if alternated {
            self.speed_level + if strike_active { 2 } else { 1 }
        } else {
            self.speed_level
        };
        let target_speed = speed_for_level(next_level);

        let Some((impact_pos, intensity)) = resolve_mallet_puck(&mallet, &mut self.puck, target_speed)
        else {
            return;
        };

        self.last_touch = Some(hitter);
        events.hit_intensity = events.hit_intensity.max(intensity);

        if alternated {
            self.speed_level = next_level;
            self.last_speed_touch = Some(hitter);
        }

        if strike_active {
            // PERFECT CLICK-HIT!
            match hitter {
                Side::Left => {
                    self.left_strike_window = 0.0;
                    self.left_recent_hit_timer = 0.0;
                    self.left_recent_hit_alternated = false;
                }
                Side::Right => {
                    self.right_strike_window = 0.0;
                    self.right_recent_hit_timer = 0.0;
                    self.right_recent_hit_alternated = false;
                }
            }
            self.finalize_power_strike(hitter, incoming_breaker, events);
        } else {
            // Normal alternating touch — crisp speed floor matches earned `speed_level`
            if self.puck.vel.len() < target_speed * 0.90 {
                let dir = self.puck.vel.normalized();
                if dir.len_sq() > 0.1 {
                    let boost = target_speed * 0.90;
                    self.puck.vel = Vec2::new(dir.x * boost, dir.y * boost);
                }
            }
            match hitter {
                Side::Left => {
                    self.left_recent_hit_timer = STRIKE_GRACE_AFTER_HIT;
                    self.left_recent_hit_alternated = alternated;
                }
                Side::Right => {
                    self.right_recent_hit_timer = STRIKE_GRACE_AFTER_HIT;
                    self.right_recent_hit_alternated = alternated;
                }
            }
            if self.track_fx && intensity > 0.08 {
                self.spawn_impact(impact_pos, intensity, hitter == Side::Left);
            }
        }

        match hitter {
            Side::Left => {
                events.left_hit_puck = true;
                if self.puck.vel.x > 0.2 {
                    events.left_shot_speed = events.left_shot_speed.max(self.puck.vel.x);
                }
                if pre_vx < -0.35 && self.puck.vel.x > 0.15 {
                    events.left_saved = true;
                }
            }
            Side::Right => {
                events.right_hit_puck = true;
                if self.puck.vel.x < -0.2 {
                    events.right_shot_speed = events.right_shot_speed.max(-self.puck.vel.x);
                }
                if pre_vx > 0.35 && self.puck.vel.x < -0.15 {
                    events.right_saved = true;
                }
            }
        }
    }

    /// Post-contact human grace upgrade: clicking 1-3 frames right after a normal hit
    /// adds the extra +1 speed-up (for +2 total) and fires the full Power-Strike!
    fn apply_retroactive_power_strike(
        &mut self,
        hitter: Side,
        add_extra_speed: bool,
        events: &mut StepEvents,
    ) {
        if add_extra_speed {
            self.speed_level += 1;
        }
        self.finalize_power_strike(hitter, false, events);
    }

    fn finalize_power_strike(&mut self, hitter: Side, was_parry: bool, events: &mut StepEvents) {
        let target_speed = speed_for_level(self.speed_level);
        let (mallet, forward_x) = match hitter {
            Side::Left => (&self.left, 1.0_f32),
            Side::Right => (&self.right, -1.0_f32),
        };

        let mut dir = self.puck.vel;
        if dir.len() < 0.25 || dir.x * forward_x < 0.10 {
            let normal = Vec2::new(
                self.puck.pos.x - mallet.pos.x,
                self.puck.pos.y - mallet.pos.y,
            )
            .normalized();
            dir = Vec2::new(
                normal.x * 0.75 + forward_x * 0.55 + mallet.vel.x * 0.25,
                normal.y * 0.85 + mallet.vel.y * 0.25,
            );
            if dir.x * forward_x < 0.25 {
                dir.x = forward_x * 0.75;
            }
        }
        let unit = dir.normalized();
        self.puck.vel = Vec2::new(unit.x * target_speed, unit.y * target_speed);

        let armed_breaker = self.speed_level >= OVERDRIVE_SPEED_THRESHOLD;
        if armed_breaker {
            self.overdrive_armed_by = Some(hitter);
        } else if self.overdrive_armed_by == Some(hitter.opponent()) {
            self.overdrive_armed_by = None;
        }

        events.power_strike_by = Some(hitter);
        events.power_strike_parry = was_parry;
        events.power_strike_armed_breaker = armed_breaker;
        events.speed_level = self.speed_level;
        events.hit_intensity = (1.25 + 0.04 * self.speed_level as f32).min(2.4);

        if self.track_fx {
            // Longer, heavier hit-stop frames on perfect click-hit!
            // 7 frames standard, 10-12 frames on Overdrive Breaker / Clash Parry!
            self.hit_stop_frames = if was_parry {
                (11 + (self.speed_level.saturating_sub(OVERDRIVE_SPEED_THRESHOLD) / 6)).min(13)
            } else if armed_breaker {
                10
            } else {
                7
            };
            self.screen_shake = if armed_breaker { 0.030 } else { 0.019 };
            self.banner_timer = 0.72;
            self.banner_pos = self.puck.pos;
            self.banner_speed_lvl = self.speed_level;
            self.banner_is_left = hitter == Side::Left;
            self.banner_kind = if was_parry {
                BannerKind::ClashParry
            } else if armed_breaker {
                BannerKind::BreakerArmed
            } else {
                BannerKind::PowerStrike
            };
            self.spawn_power_strike_fx(self.puck.pos, armed_breaker, hitter == Side::Left);
        }
    }

    fn update_fx(&mut self, dt: f32) {
        self.screen_shake = (self.screen_shake - dt * 0.09).max(0.0);
        self.banner_timer = (self.banner_timer - dt).max(0.0);

        let mut i = 0;
        while i < self.sparks.len() {
            let s = &mut self.sparks[i];
            s.life -= dt;
            if s.life <= 0.0 {
                self.sparks.swap_remove(i);
            } else {
                s.pos.x += s.vel.x * dt;
                s.pos.y += s.vel.y * dt;
                s.vel.x *= 0.90;
                s.vel.y *= 0.90;
                i += 1;
            }
        }

        let mut j = 0;
        while j < self.ripples.len() {
            let r = &mut self.ripples[j];
            r.life -= dt;
            if r.life <= 0.0 {
                self.ripples.swap_remove(j);
            } else {
                let t = 1.0 - (r.life / r.max_life);
                r.radius = PUCK_RADIUS + (r.max_radius - PUCK_RADIUS) * (1.0 - (1.0 - t).powi(2));
                j += 1;
            }
        }
    }

    fn spawn_impact(&mut self, pos: Vec2, intensity: f32, is_accent: bool) {
        let clamped = intensity.clamp(0.15, 1.5);
        if clamped > 0.65 {
            self.screen_shake = self.screen_shake.max(0.007 * clamped);
        }
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS,
            max_radius: 0.09 + 0.11 * clamped,
            life: 0.22,
            max_life: 0.22,
            is_accent,
        });
        let count = (4 + (clamped * 5.0) as usize).min(11);
        let base_angle = (self.ticks as f32 * 1.618).rem_euclid(std::f32::consts::TAU);
        for k in 0..count {
            let angle = base_angle + (k as f32 / count as f32) * std::f32::consts::TAU;
            let speed = 0.45 + 1.0 * clamped * (0.65 + 0.35 * ((k * 37 % 10) as f32 / 10.0));
            self.sparks.push(Spark {
                pos,
                vel: Vec2::new(angle.cos() * speed, angle.sin() * speed),
                life: 0.18 + 0.07 * (k % 3) as f32,
                max_life: 0.25,
                is_accent,
            });
        }
    }

    fn spawn_power_strike_fx(&mut self, pos: Vec2, is_breaker: bool, is_accent: bool) {
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS,
            max_radius: if is_breaker { 0.34 } else { 0.24 },
            life: 0.34,
            max_life: 0.34,
            is_accent: true,
        });
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS * 1.3,
            max_radius: if is_breaker { 0.48 } else { 0.34 },
            life: 0.42,
            max_life: 0.42,
            is_accent,
        });
        let count = if is_breaker { 24 } else { 15 };
        let base_angle = (self.ticks as f32 * 2.13).rem_euclid(std::f32::consts::TAU);
        for k in 0..count {
            let angle = base_angle + (k as f32 / count as f32) * std::f32::consts::TAU;
            let speed = if is_breaker { 1.8 } else { 1.25 } + (k % 4) as f32 * 0.32;
            self.sparks.push(Spark {
                pos,
                vel: Vec2::new(angle.cos() * speed, angle.sin() * speed),
                life: 0.26 + 0.07 * (k % 3) as f32,
                max_life: 0.42,
                is_accent: k % 2 == 0 || is_accent,
            });
        }
    }

    fn spawn_guard_break_fx(&mut self, pos: Vec2) {
        self.ripples.push(ImpactRipple {
            pos,
            radius: MALLET_RADIUS,
            max_radius: 0.44,
            life: 0.45,
            max_life: 0.45,
            is_accent: false,
        });
        for k in 0..22 {
            let angle = (k as f32 / 22.0) * std::f32::consts::TAU;
            let speed = 1.2 + (k % 5) as f32 * 0.38;
            self.sparks.push(Spark {
                pos,
                vel: Vec2::new(angle.cos() * speed, angle.sin() * speed),
                life: 0.38,
                max_life: 0.45,
                is_accent: false,
            });
        }
    }

    fn spawn_goal_burst(&mut self, pos: Vec2, is_accent: bool) {
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS,
            max_radius: 0.42,
            life: 0.50,
            max_life: 0.50,
            is_accent,
        });
        let dir_x = if pos.x > 0.0 { -1.0 } else { 1.0 };
        for k in 0..22 {
            let spread = ((k as f32 / 21.0) - 0.5) * 2.2;
            let speed = 1.0 + (k % 5) as f32 * 0.38;
            self.sparks.push(Spark {
                pos,
                vel: Vec2::new(dir_x * spread.cos() * speed, spread.sin() * speed),
                life: 0.32 + (k % 4) as f32 * 0.07,
                max_life: 0.55,
                is_accent,
            });
        }
    }

    pub fn predict_trajectory(&self, max_bounces: usize, max_dist: f32) -> Vec<Vec2> {
        let mut pts = Vec::with_capacity(max_bounces + 2);
        pts.push(self.puck.pos);
        let speed = self.puck.vel.len();
        if speed < 0.08 {
            return pts;
        }
        let mut p = self.puck.pos;
        let mut d = Vec2::new(self.puck.vel.x / speed, self.puck.vel.y / speed);
        let mut remaining = max_dist;

        let min_x = -HALF_W + PUCK_RADIUS;
        let max_x = HALF_W - PUCK_RADIUS;
        let min_y = -HALF_H + PUCK_RADIUS;
        let max_y = HALF_H - PUCK_RADIUS;

        for _ in 0..=max_bounces {
            if remaining <= 0.01 {
                break;
            }
            let mut t_hit = remaining;
            let mut hit_x = false;
            let mut hit_y = false;

            if d.x > 1e-5 {
                let t = (max_x - p.x) / d.x;
                if t > 1e-4 && t < t_hit {
                    t_hit = t;
                    hit_x = true;
                    hit_y = false;
                }
            } else if d.x < -1e-5 {
                let t = (min_x - p.x) / d.x;
                if t > 1e-4 && t < t_hit {
                    t_hit = t;
                    hit_x = true;
                    hit_y = false;
                }
            }

            if d.y > 1e-5 {
                let t = (max_y - p.y) / d.y;
                if t > 1e-4 && t < t_hit {
                    t_hit = t;
                    hit_x = false;
                    hit_y = true;
                }
            } else if d.y < -1e-5 {
                let t = (min_y - p.y) / d.y;
                if t > 1e-4 && t < t_hit {
                    t_hit = t;
                    hit_x = false;
                    hit_y = true;
                }
            }

            p = Vec2::new(p.x + d.x * t_hit, p.y + d.y * t_hit);
            pts.push(p);
            remaining -= t_hit;

            let in_goal = p.y.abs() < GOAL_HALF_H - PUCK_RADIUS * 0.4;
            let hit_open_goal = hit_x
                && in_goal
                && ((d.x > 0.0 && !self.is_goal_sealed(Side::Right))
                    || (d.x < 0.0 && !self.is_goal_sealed(Side::Left)));
            if hit_open_goal {
                break;
            }
            if hit_x {
                d.x = -d.x;
            } else if hit_y {
                d.y = -d.y;
            } else {
                break;
            }
        }
        pts
    }
}

#[inline]
fn overlaps(mallet: &Body, puck: &Body) -> bool {
    let dx = puck.pos.x - mallet.pos.x;
    let dy = puck.pos.y - mallet.pos.y;
    let min_dist = mallet.radius + puck.radius;
    dx * dx + dy * dy < min_dist * min_dist
}

#[inline]
pub fn clamp_mallet_pos(side: Side, mut pos: Vec2) -> Vec2 {
    let r = MALLET_RADIUS;
    match side {
        Side::Left => {
            pos.x = pos.x.clamp(-HALF_W + r, -r * 0.95);
        }
        Side::Right => {
            pos.x = pos.x.clamp(r * 0.95, HALF_W - r);
        }
    }
    pos.y = pos.y.clamp(-HALF_H + r, HALF_H - r);

    let inner_x = HALF_W - CORNER_RADIUS;
    let inner_y = HALF_H - CORNER_RADIUS;
    if pos.x.abs() > inner_x && pos.y.abs() > inner_y {
        let cx = inner_x * pos.x.signum();
        let cy = inner_y * pos.y.signum();
        let dx = pos.x - cx;
        let dy = pos.y - cy;
        let max_d = (CORNER_RADIUS - r).max(0.005);
        let d2 = dx * dx + dy * dy;
        if d2 > max_d * max_d {
            let d = d2.sqrt();
            pos.x = cx + dx * (max_d / d);
            pos.y = cy + dy * (max_d / d);
        }
    }
    pos
}

#[inline]
fn update_human_mallet(mallet: &mut Body, side: Side, target_pos: Vec2, dt: f32) {
    let clamped = clamp_mallet_pos(side, target_pos);
    let delta = Vec2::new(clamped.x - mallet.pos.x, clamped.y - mallet.pos.y);
    let step = delta.clamp_len(MAX_HUMAN_TRACK_SPEED * dt);
    let next = clamp_mallet_pos(side, Vec2::new(mallet.pos.x + step.x, mallet.pos.y + step.y));
    let raw_v = Vec2::new(
        (next.x - mallet.pos.x) / dt.max(1e-4),
        (next.y - mallet.pos.y) / dt.max(1e-4),
    );
    mallet.pos = next;
    mallet.vel = raw_v.clamp_len(MAX_MALLET_SPEED);
}

#[inline]
fn update_mallet(mallet: &mut Body, side: Side, target_vel: Vec2, dt: f32) {
    let dvx = target_vel.x - mallet.vel.x;
    let dvy = target_vel.y - mallet.vel.y;
    let max_dv = MALLET_ACCEL * dt;
    let dv_sq = dvx * dvx + dvy * dvy;
    if dv_sq > max_dv * max_dv {
        let scale = max_dv / dv_sq.sqrt();
        mallet.vel.x += dvx * scale;
        mallet.vel.y += dvy * scale;
    } else {
        mallet.vel = target_vel;
    }

    let next_pos = Vec2::new(
        mallet.pos.x + mallet.vel.x * dt,
        mallet.pos.y + mallet.vel.y * dt,
    );
    let clamped = clamp_mallet_pos(side, next_pos);
    if (clamped.x - next_pos.x).abs() > 1e-6 {
        mallet.vel.x = 0.0;
    }
    if (clamped.y - next_pos.y).abs() > 1e-6 {
        mallet.vel.y = 0.0;
    }
    mallet.pos = clamped;
}

#[inline]
fn resolve_mallet_puck(mallet: &Body, puck: &mut Body, speed_cap: f32) -> Option<(Vec2, f32)> {
    let dx = puck.pos.x - mallet.pos.x;
    let dy = puck.pos.y - mallet.pos.y;
    let min_dist = mallet.radius + puck.radius;
    let dist_sq = dx * dx + dy * dy;

    if dist_sq < min_dist * min_dist {
        let dist = dist_sq.sqrt().max(1e-5);
        let nx = dx / dist;
        let ny = dy / dist;

        let overlap = min_dist - dist;
        puck.pos.x += nx * (overlap + 0.0006);
        puck.pos.y += ny * (overlap + 0.0006);

        let eff_vel = mallet.vel.clamp_len(MAX_MALLET_SPEED);
        let rvx = puck.vel.x - eff_vel.x;
        let rvy = puck.vel.y - eff_vel.y;
        let vn = rvx * nx + rvy * ny;

        if vn < 0.0 {
            let impulse = -(1.0 + MALLET_RESTITUTION) * vn;
            puck.vel.x += nx * impulse;
            puck.vel.y += ny * impulse;

            let tx = -ny;
            let ty = nx;
            let vt_mallet = eff_vel.x * tx + eff_vel.y * ty;
            puck.vel.x += tx * vt_mallet * 0.14;
            puck.vel.y += ty * vt_mallet * 0.14;

            puck.vel = puck.vel.clamp_len(speed_cap);
            let impact_pos = Vec2::new(
                mallet.pos.x + nx * mallet.radius,
                mallet.pos.y + ny * mallet.radius,
            );
            let intensity = (-vn / 1.75).clamp(0.12, 1.8);
            return Some((impact_pos, intensity));
        }
    }
    None
}

enum WallResult {
    None,
    Bounce(Vec2, f32),
    ShieldBounce(Vec2, f32, Side),
    Goal(Side),
}

#[inline]
fn resolve_puck_walls(puck: &mut Body, last_touch: Option<Side>) -> WallResult {
    let r = puck.radius;
    let in_goal_mouth = puck.pos.y.abs() < GOAL_HALF_H - r * 0.35;

    let left_sealed = last_touch == Some(Side::Left);
    let right_sealed = last_touch == Some(Side::Right);

    // Goal detection only when the target goal is NOT sealed by its owner's last touch!
    if in_goal_mouth {
        if !right_sealed && puck.pos.x > HALF_W + r * 0.55 {
            return WallResult::Goal(Side::Left);
        }
        if !left_sealed && puck.pos.x < -HALF_W - r * 0.55 {
            return WallResult::Goal(Side::Right);
        }
    }

    let mut bounced = false;
    let mut shield_owner: Option<Side> = None;
    let mut hit_pos = puck.pos;
    let mut hit_speed: f32 = 0.0;

    // Top & bottom walls
    if puck.pos.y + r > HALF_H {
        puck.pos.y = HALF_H - r;
        if puck.vel.y > 0.0 {
            hit_speed = hit_speed.max(puck.vel.y.abs());
            puck.vel.y = -puck.vel.y * WALL_RESTITUTION;
            bounced = true;
            hit_pos = Vec2::new(puck.pos.x, HALF_H);
        }
    } else if puck.pos.y - r < -HALF_H {
        puck.pos.y = -HALF_H + r;
        if puck.vel.y < 0.0 {
            hit_speed = hit_speed.max(puck.vel.y.abs());
            puck.vel.y = -puck.vel.y * WALL_RESTITUTION;
            bounced = true;
            hit_pos = Vec2::new(puck.pos.x, -HALF_H);
        }
    }

    // End walls & Sealed Own-Goal Shield Walls
    if !in_goal_mouth || right_sealed {
        if puck.pos.x + r > HALF_W {
            puck.pos.x = HALF_W - r;
            if puck.vel.x > 0.0 {
                hit_speed = hit_speed.max(puck.vel.x.abs());
                puck.vel.x = -puck.vel.x * WALL_RESTITUTION;
                bounced = true;
                if in_goal_mouth && right_sealed {
                    shield_owner = Some(Side::Right);
                }
                hit_pos = Vec2::new(HALF_W, puck.pos.y);
            }
        }
    }
    if !in_goal_mouth || left_sealed {
        if puck.pos.x - r < -HALF_W {
            puck.pos.x = -HALF_W + r;
            if puck.vel.x < 0.0 {
                hit_speed = hit_speed.max(puck.vel.x.abs());
                puck.vel.x = -puck.vel.x * WALL_RESTITUTION;
                bounced = true;
                if in_goal_mouth && left_sealed {
                    shield_owner = Some(Side::Left);
                }
                hit_pos = Vec2::new(-HALF_W, puck.pos.y);
            }
        }
    }

    // Goal post collisions on open goals
    if in_goal_mouth {
        for (post_x, sealed) in [(-HALF_W, left_sealed), (HALF_W, right_sealed)] {
            if sealed {
                continue;
            }
            for post_y in [-GOAL_HALF_H, GOAL_HALF_H] {
                let dx = puck.pos.x - post_x;
                let dy = puck.pos.y - post_y;
                let d2 = dx * dx + dy * dy;
                if d2 < r * r && d2 > 1e-7 {
                    let d = d2.sqrt();
                    let nx = dx / d;
                    let ny = dy / d;
                    puck.pos.x = post_x + nx * r;
                    puck.pos.y = post_y + ny * r;
                    let vn = puck.vel.x * nx + puck.vel.y * ny;
                    if vn < 0.0 {
                        hit_speed = hit_speed.max(-vn);
                        puck.vel.x -= (1.0 + WALL_RESTITUTION) * vn * nx;
                        puck.vel.y -= (1.0 + WALL_RESTITUTION) * vn * ny;
                        bounced = true;
                        hit_pos = Vec2::new(post_x, post_y);
                    }
                }
            }
        }
    }

    // Rounded corners
    let inner_x = HALF_W - CORNER_RADIUS;
    let inner_y = HALF_H - CORNER_RADIUS;
    if puck.pos.x.abs() > inner_x && puck.pos.y.abs() > inner_y {
        let cx = inner_x * puck.pos.x.signum();
        let cy = inner_y * puck.pos.y.signum();
        let dx = puck.pos.x - cx;
        let dy = puck.pos.y - cy;
        let max_d = CORNER_RADIUS - r;
        let d2 = dx * dx + dy * dy;
        if d2 > max_d * max_d {
            let d = d2.sqrt();
            let nx = -dx / d;
            let ny = -dy / d;
            puck.pos.x = cx - nx * max_d;
            puck.pos.y = cy - ny * max_d;
            let vn = puck.vel.x * nx + puck.vel.y * ny;
            if vn < 0.0 {
                hit_speed = hit_speed.max(-vn);
                puck.vel.x -= (1.0 + WALL_RESTITUTION) * vn * nx;
                puck.vel.y -= (1.0 + WALL_RESTITUTION) * vn * ny;
                bounced = true;
                hit_pos = Vec2::new(cx - nx * CORNER_RADIUS, cy - ny * CORNER_RADIUS);
            }
        }
    }

    if let Some(owner) = shield_owner {
        WallResult::ShieldBounce(hit_pos, (hit_speed / 1.8).clamp(0.2, 1.5), owner)
    } else if bounced {
        WallResult::Bounce(hit_pos, (hit_speed / 1.8).clamp(0.1, 1.4))
    } else {
        WallResult::None
    }
}

/// Upgraded Scripted Sparring & Benchmark Bots (Novice, Club, Pro, Apex)
/// featuring corner-aiming away from opponent, bounce reading, and Breaker parrying!
#[derive(Clone, Copy, Debug)]
pub struct ScriptedBot {
    pub skill: f32,
    pub aggression: f32,
}

impl ScriptedBot {
    pub const NOVICE: Self = Self {
        skill: 0.30,
        aggression: 0.35,
    };
    pub const CLUB: Self = Self {
        skill: 0.58,
        aggression: 0.62,
    };
    pub const PRO: Self = Self {
        skill: 0.85,
        aggression: 0.84,
    };
    pub const APEX: Self = Self {
        skill: 0.96,
        aggression: 0.92,
    };

    pub fn decide_cmd(&self, env: &AirHockeyEnv, side: Side) -> (Vec2, bool) {
        let sign = match side {
            Side::Left => 1.0,
            Side::Right => -1.0,
        };
        let (me, opp) = match side {
            Side::Left => (env.left, env.right),
            Side::Right => (env.right, env.left),
        };
        let mx = me.pos.x * sign;
        let my = me.pos.y;
        let oy = opp.pos.y;
        let px = env.puck.pos.x * sign;
        let py = env.puck.pos.y;
        let pvx = env.puck.vel.x * sign;
        let pvy = env.puck.vel.y;

        let max_spd = MAX_MALLET_SPEED * (0.48 + 0.52 * self.skill);
        let defend_x = -HALF_W + 0.24 + 0.14 * self.aggression;
        let incoming_breaker = env.overdrive_armed_by == Some(side.opponent());

        let (tx, ty) = if px < 0.12 {
            if pvx < -0.40 && px > mx {
                let t_arr = ((mx - px) / pvx.min(-0.1)).clamp(0.0, 0.70);
                let pred_y = reflect_y(py + pvy * t_arr * self.skill);
                if (px - mx).abs() < 0.36 && (self.aggression > 0.48 || incoming_breaker) {
                    (px + 0.05, pred_y)
                } else {
                    (
                        defend_x.max(mx - 0.12),
                        pred_y.clamp(-GOAL_HALF_H * 1.15, GOAL_HALF_H * 1.15),
                    )
                }
            } else if px < mx - 0.02 {
                // Wrap behind puck cleanly
                let offset_y = if py >= 0.0 { -0.15 } else { 0.15 };
                (
                    (px - 0.15).max(-HALF_W + MALLET_RADIUS + 0.02),
                    (py + offset_y).clamp(-HALF_H + 0.09, HALF_H - 0.09),
                )
            } else {
                // Aim away from opponent into the open corner of their goal!
                let open_corner = if oy > 0.02 {
                    -GOAL_HALF_H * 0.72
                } else {
                    GOAL_HALF_H * 0.72
                };
                let aim_y = open_corner * self.skill + py * (1.0 - self.skill) * 0.35;
                let gx = HALF_W - px;
                let gy = aim_y - py;
                let glen = (gx * gx + gy * gy).sqrt().max(0.01);
                let approach = 0.055 * (1.0 - self.aggression * 0.45);
                ((px - (gx / glen) * approach + 0.06).min(-MALLET_RADIUS), py - (gy / glen) * approach)
            }
        } else {
            let pred_y = reflect_y(py + pvy * 0.25 * self.skill);
            (
                defend_x,
                (pred_y * (0.45 + 0.32 * self.skill))
                    .clamp(-GOAL_HALF_H * 0.95, GOAL_HALF_H * 0.95),
            )
        };

        let gain = 7.5 + 8.5 * self.skill;
        let local_vel = Vec2::new((tx - mx) * gain, (ty - my) * gain).clamp_len(max_spd);

        // Precise click-hit timing based on closing distance & incoming Breaker threat
        let dist = ((px - mx).powi(2) + (py - my).powi(2)).sqrt();
        let near_contact = dist < MALLET_RADIUS + PUCK_RADIUS + 0.11;
        let strike = near_contact
            && px > mx - 0.03
            && ((incoming_breaker && self.skill >= 0.55)
                || (self.skill >= 0.72 && env.speed_level >= 8)
                || self.skill >= 0.90);

        (Vec2::new(local_vel.x * sign, local_vel.y), strike)
    }
}

#[inline]
pub fn reflect_y(mut y: f32) -> f32 {
    let lim = HALF_H - PUCK_RADIUS;
    for _ in 0..3 {
        if y > lim {
            y = 2.0 * lim - y;
        } else if y < -lim {
            y = -2.0 * lim - y;
        }
    }
    y.clamp(-lim, lim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_touches_speed_up_and_walls_do_not_reset() {
        let mut env = AirHockeyEnv::new(false);
        env.left.pos = Vec2::new(-0.35, 0.0);
        env.puck.pos = Vec2::new(-0.23, 0.0);
        env.puck.vel = Vec2::new(-0.8, 0.0);

        // Left normal touch -> SPD 1
        let ev1 = env.step(Vec2::new(1.0, 0.0), false, Vec2::ZERO, false, FIXED_DT, false);
        assert!(ev1.left_hit_puck);
        assert_eq!(env.speed_level, 1);

        // Left touches again without Right touching -> stays SPD 1!
        env.puck.pos = Vec2::new(env.left.pos.x + 0.10, 0.0);
        env.puck.vel = Vec2::new(-0.8, 0.0);
        env.step(Vec2::new(0.8, 0.0), false, Vec2::ZERO, false, FIXED_DT, false);
        assert_eq!(env.speed_level, 1);

        // Wall bounce does NOT reset SPD 1!
        env.puck.pos = Vec2::new(0.0, HALF_H - PUCK_RADIUS - 0.004);
        env.puck.vel = Vec2::new(1.0, 1.5);
        let ev_wall = env.step(Vec2::ZERO, false, Vec2::ZERO, false, FIXED_DT, false);
        assert!(ev_wall.wall_hit);
        assert_eq!(env.speed_level, 1);

        // Right click-hits -> doubles speedup (+2) -> SPD 3!
        env.right.pos = Vec2::new(0.35, 0.0);
        env.puck.pos = Vec2::new(0.24, 0.0);
        env.puck.vel = Vec2::new(1.4, 0.0);
        let ev_r = env.step(Vec2::ZERO, false, Vec2::new(-1.0, 0.0), true, FIXED_DT, false);
        assert_eq!(ev_r.power_strike_by, Some(Side::Right));
        assert_eq!(env.speed_level, 3);
    }

    #[test]
    fn overdrive_breaker_disables_unparried_enemy_and_phases_puck() {
        let mut env = AirHockeyEnv::new(true);
        env.speed_level = 20;
        env.last_speed_touch = Some(Side::Right);
        env.left.pos = Vec2::new(-0.35, 0.0);
        env.puck.pos = Vec2::new(-0.24, 0.0);
        env.puck.vel = Vec2::new(-1.2, 0.0);

        // Left lands Click-Hit at SPD 20 -> SPD 22 + arms Breaker + longer hit-stop!
        let ev1 = env.step(Vec2::new(1.2, 0.0), true, Vec2::ZERO, false, FIXED_DT, false);
        assert_eq!(ev1.power_strike_by, Some(Side::Left));
        assert!(ev1.power_strike_armed_breaker);
        assert_eq!(env.speed_level, 22);
        assert_eq!(env.overdrive_armed_by, Some(Side::Left));
        assert!(env.hit_stop_frames >= 9);

        // Drain hit-stop and send Breaker straight into Right WITHOUT Right clicking -> DISABLED!
        env.hit_stop_frames = 0;
        env.right.pos = Vec2::new(0.45, 0.0);
        env.puck.pos = Vec2::new(0.33, 0.0);
        let pre_vx = env.puck.vel.x;
        let ev2 = env.step(Vec2::ZERO, false, Vec2::ZERO, false, FIXED_DT, false);
        assert_eq!(ev2.disabled_player, Some(Side::Right));
        assert!(env.is_disabled(Side::Right));
        // Puck did NOT bounce backward off disabled Right!
        assert!(env.puck.vel.x > pre_vx * 0.85);
    }

    #[test]
    fn own_goal_acts_as_wall_when_owner_last_touched() {
        let mut env = AirHockeyEnv::new(false);
        env.last_touch = Some(Side::Left);
        env.puck.pos = Vec2::new(-HALF_W + PUCK_RADIUS + 0.005, 0.0);
        env.puck.vel = Vec2::new(-2.0, 0.0);

        let ev = env.step(Vec2::ZERO, false, Vec2::ZERO, false, FIXED_DT, false);
        assert_eq!(ev.scored_by, None);
        assert_eq!(ev.shield_bounce_by, Some(Side::Left));
        assert!(env.puck.vel.x > 0.5, "Puck should bounce off sealed own-goal wall");

        // When Right last touched it, Left's goal IS open and Right scores!
        env.last_touch = Some(Side::Right);
        env.puck.pos = Vec2::new(-HALF_W - PUCK_RADIUS * 0.4, 0.0);
        env.puck.vel = Vec2::new(-2.0, 0.0);
        let ev_goal = env.step(Vec2::ZERO, false, Vec2::ZERO, false, FIXED_DT, true);
        assert_eq!(ev_goal.scored_by, Some(Side::Right));
    }
}
