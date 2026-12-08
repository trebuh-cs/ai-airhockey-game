/// Table dimensions in simulation units.
/// Horizontal table: X in [-HALF_W, HALF_W], Y in [-HALF_H, HALF_H].
/// Left player defends X = -HALF_W; Right player defends X = +HALF_W.
pub const HALF_W: f32 = 1.0;
pub const HALF_H: f32 = 0.56;
pub const CORNER_RADIUS: f32 = 0.14;
pub const GOAL_HALF_H: f32 = 0.185;
pub const GOAL_DEPTH: f32 = 0.11;

pub const MALLET_RADIUS: f32 = 0.072;
pub const PUCK_RADIUS: f32 = 0.044;

// Base ball speed tuned to ~70% of original (3.65 -> 2.55) for crisp, readable rallies,
// making timed Power-Strikes and stacked Clashes feel dramatically faster and more impactful.
pub const MAX_MALLET_SPEED: f32 = 1.90;
pub const MAX_HUMAN_TRACK_SPEED: f32 = 18.0; // Snappy 1:1 cursor tracking; impact capped to MAX_MALLET_SPEED
pub const MALLET_ACCEL: f32 = 24.0;
pub const BASE_MAX_PUCK_SPEED: f32 = 2.55;
pub const ABSOLUTE_MAX_PUCK_SPEED: f32 = 6.20;
pub const PUCK_DAMPING_PER_SEC: f32 = 0.992;
pub const WALL_RESTITUTION: f32 = 0.91;
pub const MALLET_RESTITUTION: f32 = 0.88;

// Timed Power-Strike / Clash mechanic timing constants (seconds)
pub const STRIKE_WINDOW: f32 = 0.135;         // Active pre-hit timing window (~8 frames)
pub const STRIKE_GRACE_AFTER_HIT: f32 = 0.06; // Tiny post-contact human forgiveness (~3.5 frames)
pub const STRIKE_COOLDOWN: f32 = 0.34;        // Recovery between clicks (~20 frames)
pub const MAX_CLASH_STACK: u32 = 6;

pub const FIXED_DT: f32 = 1.0 / 60.0;
pub const PHYSICS_SUBSTEPS: usize = 6;

pub const HEATMAP_COLS: usize = 32;
pub const HEATMAP_ROWS: usize = 18;

#[inline]
pub fn clash_speed_for_stack(stack: u32) -> f32 {
    if stack == 0 {
        BASE_MAX_PUCK_SPEED
    } else {
        (BASE_MAX_PUCK_SPEED * (1.42 + 0.28 * (stack - 1) as f32)).min(ABSOLUTE_MAX_PUCK_SPEED)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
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
    pub hit_intensity: f32,
    pub power_strike_by: Option<Side>,
    pub power_strike_stack: u32,
    pub strike_armed_by: Option<Side>,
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
            hit_intensity: 0.0,
            power_strike_by: None,
            power_strike_stack: 0,
            strike_armed_by: None,
        }
    }
}

/// Complete air hockey match state.
/// Lean enough to simulate tens of thousands of matches per second when `track_fx = false`,
/// and rich with visual telemetry + hit-stop frames when `track_fx = true`.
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

    // Timed Power-Strike & Stacking Clash state
    pub left_strike_window: f32,
    pub left_strike_cooldown: f32,
    pub left_recent_hit_timer: f32,
    pub right_strike_window: f32,
    pub right_strike_cooldown: f32,
    pub right_recent_hit_timer: f32,

    pub clash_stack: u32,
    pub clash_last_hitter: Option<Side>,
    pub dynamic_speed_cap: f32,
    pub hit_stop_frames: u32,

    // Visual telemetry (only populated when track_fx == true)
    pub puck_trail: Vec<Vec2>,
    pub sparks: Vec<Spark>,
    pub ripples: Vec<ImpactRipple>,
    pub heatmap: Vec<f32>,
    pub left_target_vel: Vec2,
    pub right_target_vel: Vec2,
    pub clash_banner_timer: f32,
    pub clash_banner_pos: Vec2,
    pub clash_banner_stack: u32,
    pub clash_banner_is_left: bool,
}

impl AirHockeyEnv {
    pub fn new(track_fx: bool) -> Self {
        let mut env = Self {
            left: Body {
                pos: Vec2::new(-0.62, 0.0),
                vel: Vec2::ZERO,
                radius: MALLET_RADIUS,
            },
            right: Body {
                pos: Vec2::new(0.62, 0.0),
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
            left_strike_window: 0.0,
            left_strike_cooldown: 0.0,
            left_recent_hit_timer: 0.0,
            right_strike_window: 0.0,
            right_strike_cooldown: 0.0,
            right_recent_hit_timer: 0.0,
            clash_stack: 0,
            clash_last_hitter: None,
            dynamic_speed_cap: BASE_MAX_PUCK_SPEED,
            hit_stop_frames: 0,
            puck_trail: if track_fx {
                Vec::with_capacity(44)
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
            clash_banner_timer: 0.0,
            clash_banner_pos: Vec2::ZERO,
            clash_banner_stack: 0,
            clash_banner_is_left: true,
        };
        env.reset_faceoff(None, 0.0, 0.0);
        env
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
        self.clash_banner_timer = 0.0;
        self.puck_trail.clear();
        self.sparks.clear();
        self.ripples.clear();
        for v in &mut self.heatmap {
            *v = 0.0;
        }
        self.reset_faceoff(None, 0.0, 0.0);
    }

    pub fn reset_faceoff(&mut self, serve_to: Option<Side>, init_vx: f32, init_vy: f32) {
        self.left.pos = Vec2::new(-0.62, 0.0);
        self.left.vel = Vec2::ZERO;
        self.right.pos = Vec2::new(0.62, 0.0);
        self.right.vel = Vec2::ZERO;
        self.puck.pos = match serve_to {
            Some(Side::Left) => Vec2::new(-0.22, 0.0),
            Some(Side::Right) => Vec2::new(0.22, 0.0),
            None => Vec2::ZERO,
        };
        self.puck.vel = Vec2::new(init_vx, init_vy);
        self.last_touch = None;
        self.rally_ticks = 0;
        self.stall_ticks = 0;
        self.left_strike_window = 0.0;
        self.left_strike_cooldown = 0.0;
        self.left_recent_hit_timer = 0.0;
        self.right_strike_window = 0.0;
        self.right_strike_cooldown = 0.0;
        self.right_recent_hit_timer = 0.0;
        self.clash_stack = 0;
        self.clash_last_hitter = None;
        self.dynamic_speed_cap = BASE_MAX_PUCK_SPEED;
        self.hit_stop_frames = 0;
        self.puck_trail.clear();
    }

    /// Extract the 16 canonical neural inputs from the perspective of `side`.
    /// Right-side inputs are horizontally mirrored so any brain plays symmetrically on either side.
    #[inline]
    pub fn observe(&self, side: Side) -> [f32; 16] {
        let (me, opp, sign, my_cd) = match side {
            Side::Left => (&self.left, &self.right, 1.0_f32, self.left_strike_cooldown),
            Side::Right => (&self.right, &self.left, -1.0_f32, self.right_strike_cooldown),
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

        let rel_x = (px - sx) / HALF_W;
        let rel_y = (py - sy) / HALF_H;
        let dist = ((px - sx).powi(2) + (py - sy).powi(2)).sqrt() / HALF_W;

        let clash_norm = (self.clash_stack as f32 / 4.0).clamp(0.0, 1.5);
        let strike_ready = if my_cd <= 0.001 {
            1.0
        } else {
            (1.0 - 2.0 * (my_cd / STRIKE_COOLDOWN)).clamp(-1.0, 1.0)
        };

        [
            ((sx + 0.5 * HALF_W) / (0.5 * HALF_W)).clamp(-1.0, 1.0), // 0: self_x
            (sy / HALF_H).clamp(-1.0, 1.0),                          // 1: self_y
            (svx / MAX_MALLET_SPEED).clamp(-1.2, 1.2),               // 2: self_vx
            (svy / MAX_MALLET_SPEED).clamp(-1.2, 1.2),               // 3: self_vy
            (px / HALF_W).clamp(-1.1, 1.1),                          // 4: puck_x
            (py / HALF_H).clamp(-1.0, 1.0),                          // 5: puck_y
            (pvx / BASE_MAX_PUCK_SPEED).clamp(-2.4, 2.4),            // 6: puck_vx
            (pvy / BASE_MAX_PUCK_SPEED).clamp(-2.4, 2.4),            // 7: puck_vy
            rel_x.clamp(-2.0, 2.0),                                  // 8: rel_puck_x
            rel_y.clamp(-2.0, 2.0),                                  // 9: rel_puck_y
            dist.clamp(0.0, 2.0) - 0.5,                              // 10: puck_dist
            ((ox - 0.5 * HALF_W) / (0.5 * HALF_W)).clamp(-1.0, 1.0), // 11: opp_x
            (oy / HALF_H).clamp(-1.0, 1.0),                          // 12: opp_y
            if px <= 0.0 { 1.0 } else { -1.0 },                      // 13: puck_in_own_half
            clash_norm,                                              // 14: clash_stack level
            strike_ready,                                            // 15: strike cooldown ready
        ]
    }

    /// Convert canonical neural outputs [vx, vy, strike_logit] into world velocity & strike trigger.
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
        let trigger_strike = out[2] > 0.45;
        (vel, trigger_strike)
    }

    /// Step simulation where Left is controlled by snappy human cursor + Left Mouse Button strike.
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

    /// Step simulation with AI/velocity controls on both sides.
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
        let mut events = StepEvents::default();
        self.ticks += 1;
        self.left_target_vel = left_vel_cmd;
        self.right_target_vel = right_vel_cmd;

        if self.track_fx {
            self.update_fx(dt);
        }

        // Hit-stop impact freeze frames (interactive visual play only — never slows training!)
        if self.track_fx && self.hit_stop_frames > 0 {
            self.hit_stop_frames -= 1;
            // Allow player to queue a counter-strike arm even during hit-stop
            if left_strike_cmd && self.left_strike_cooldown <= 0.0 {
                self.left_strike_window = STRIKE_WINDOW;
                self.left_strike_cooldown = STRIKE_COOLDOWN;
                events.strike_armed_by = Some(Side::Left);
            }
            return events;
        }

        // Goal celebration pause (in interactive play mode)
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

        // Tick strike timers
        self.left_strike_window = (self.left_strike_window - dt).max(0.0);
        self.left_strike_cooldown = (self.left_strike_cooldown - dt).max(0.0);
        self.left_recent_hit_timer = (self.left_recent_hit_timer - dt).max(0.0);

        self.right_strike_window = (self.right_strike_window - dt).max(0.0);
        self.right_strike_cooldown = (self.right_strike_cooldown - dt).max(0.0);
        self.right_recent_hit_timer = (self.right_recent_hit_timer - dt).max(0.0);

        // Process Strike Triggers (including tiny post-contact human grace window!)
        if left_strike_cmd && self.left_strike_cooldown <= 0.0 {
            self.left_strike_cooldown = STRIKE_COOLDOWN;
            if self.left_recent_hit_timer > 0.0 && self.last_touch == Some(Side::Left) {
                self.left_recent_hit_timer = 0.0;
                self.apply_power_strike(Side::Left, &mut events);
            } else {
                self.left_strike_window = STRIKE_WINDOW;
                events.strike_armed_by = Some(Side::Left);
            }
        }
        if right_strike_cmd && self.right_strike_cooldown <= 0.0 {
            self.right_strike_cooldown = STRIKE_COOLDOWN;
            if self.right_recent_hit_timer > 0.0 && self.last_touch == Some(Side::Right) {
                self.right_recent_hit_timer = 0.0;
                self.apply_power_strike(Side::Right, &mut events);
            } else {
                self.right_strike_window = STRIKE_WINDOW;
                if events.strike_armed_by.is_none() {
                    events.strike_armed_by = Some(Side::Right);
                }
            }
        }

        // Smoothly bleed dynamic speed cap back toward base cap once clash stack resets to 0
        if self.clash_stack == 0 && self.dynamic_speed_cap > BASE_MAX_PUCK_SPEED {
            self.dynamic_speed_cap = (self.dynamic_speed_cap - dt * 5.0).max(BASE_MAX_PUCK_SPEED);
        }

        // Use extra substeps when human paddle moves rapidly or puck is in Clash overdrive
        let substeps = if human_left_pos.is_some() || self.clash_stack > 0 {
            PHYSICS_SUBSTEPS * 2
        } else {
            PHYSICS_SUBSTEPS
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
            // 1. Update mallets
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
            self.puck.vel = self.puck.vel.clamp_len(self.dynamic_speed_cap);

            // 3. Left Mallet-Puck collision
            let pre_vx = self.puck.vel.x;
            if let Some((impact_pos, intensity)) =
                resolve_mallet_puck(&self.left, &mut self.puck, self.dynamic_speed_cap)
            {
                events.left_hit_puck = true;
                events.hit_intensity = events.hit_intensity.max(intensity);
                self.last_touch = Some(Side::Left);

                if self.left_strike_window > 0.0 {
                    self.left_strike_window = 0.0;
                    self.left_recent_hit_timer = 0.0;
                    self.apply_power_strike(Side::Left, &mut events);
                } else {
                    // Normal contact resets Clash stack and opens tiny post-hit click grace
                    self.clash_stack = 0;
                    self.clash_last_hitter = None;
                    self.left_recent_hit_timer = STRIKE_GRACE_AFTER_HIT;
                    if self.track_fx && intensity > 0.10 {
                        self.spawn_impact(impact_pos, intensity, true);
                    }
                }

                if self.puck.vel.x > 0.2 {
                    events.left_shot_speed = events.left_shot_speed.max(self.puck.vel.x);
                }
                if pre_vx < -0.40 && self.puck.vel.x > 0.15 {
                    events.left_saved = true;
                }
            }

            // 4. Right Mallet-Puck collision
            let pre_vx = self.puck.vel.x;
            if let Some((impact_pos, intensity)) =
                resolve_mallet_puck(&self.right, &mut self.puck, self.dynamic_speed_cap)
            {
                events.right_hit_puck = true;
                events.hit_intensity = events.hit_intensity.max(intensity);
                self.last_touch = Some(Side::Right);

                if self.right_strike_window > 0.0 {
                    self.right_strike_window = 0.0;
                    self.right_recent_hit_timer = 0.0;
                    self.apply_power_strike(Side::Right, &mut events);
                } else {
                    self.clash_stack = 0;
                    self.clash_last_hitter = None;
                    self.right_recent_hit_timer = STRIKE_GRACE_AFTER_HIT;
                    if self.track_fx && intensity > 0.10 {
                        self.spawn_impact(impact_pos, intensity, false);
                    }
                }

                if self.puck.vel.x < -0.2 {
                    events.right_shot_speed = events.right_shot_speed.max(-self.puck.vel.x);
                }
                if pre_vx > 0.40 && self.puck.vel.x < -0.15 {
                    events.right_saved = true;
                }
            }

            // 5. Puck-Wall & Rounded Corner collisions + Goal detection
            match resolve_puck_walls(&mut self.puck) {
                WallResult::Goal(scorer) => {
                    events.scored_by = Some(scorer);
                    match scorer {
                        Side::Left => self.score_left += 1,
                        Side::Right => self.score_right += 1,
                    }
                    self.last_scorer = Some(scorer);
                    self.longest_rally_ticks = self.longest_rally_ticks.max(self.rally_ticks);
                    self.clash_stack = 0;
                    self.clash_last_hitter = None;
                    self.dynamic_speed_cap = BASE_MAX_PUCK_SPEED;

                    if self.track_fx {
                        let gx = if scorer == Side::Left { HALF_W } else { -HALF_W };
                        self.spawn_goal_burst(
                            Vec2::new(gx, self.puck.pos.y.clamp(-GOAL_HALF_H, GOAL_HALF_H)),
                            scorer == Side::Left,
                        );
                        self.screen_shake = 0.024;
                    }

                    if instant_reset_on_goal {
                        let serve_to = Some(scorer.opponent());
                        self.reset_faceoff(serve_to, 0.0, 0.0);
                    } else {
                        self.goal_pause_timer = 0.95;
                    }
                    break;
                }
                WallResult::Bounce(impact_pos, intensity) => {
                    events.wall_hit = true;
                    events.hit_intensity = events.hit_intensity.max(intensity);
                    // Hitting ANY wall breaks the Clash chain so stacking requires clean mid-air returns!
                    self.clash_stack = 0;
                    self.clash_last_hitter = None;
                    if self.track_fx && intensity > 0.28 {
                        self.spawn_impact(impact_pos, intensity * 0.55, false);
                    }
                }
                WallResult::None => {}
            }
        }

        // Rally & anti-stall tracking
        self.rally_ticks += 1;
        if self.puck.vel.len_sq() < 0.005 {
            self.stall_ticks += 1;
            if self.stall_ticks > 150 {
                let to_center = Vec2::new(-self.puck.pos.x, -self.puck.pos.y).normalized();
                self.puck.vel.x += to_center.x * 0.50;
                self.puck.vel.y += to_center.y * 0.50;
                self.stall_ticks = 0;
            }
        } else {
            self.stall_ticks = 0;
        }

        if self.track_fx {
            self.puck_trail.push(self.puck.pos);
            let max_trail = if self.clash_stack > 0 { 38 } else { 26 };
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

    /// Execute a timed Power Strike / Clash counter, escalating speed & hit-stop frames!
    fn apply_power_strike(&mut self, hitter: Side, events: &mut StepEvents) {
        if self.clash_stack > 0 && self.clash_last_hitter == Some(hitter.opponent()) {
            self.clash_stack = (self.clash_stack + 1).min(MAX_CLASH_STACK);
        } else {
            self.clash_stack = 1;
        }
        self.clash_last_hitter = Some(hitter);

        let target_speed = clash_speed_for_stack(self.clash_stack);
        self.dynamic_speed_cap = target_speed;

        // Determine crisp launch direction: use current puck velocity if already heading away
        // from hitter, otherwise combine mallet-to-puck normal & forward attack vector!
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
            // Ensure it drives cleanly forward toward the opponent half
            if dir.x * forward_x < 0.25 {
                dir.x = forward_x * 0.75;
            }
        }
        let unit = dir.normalized();
        let launch_speed = self.puck.vel.len().max(target_speed * 0.96).min(target_speed);
        self.puck.vel = Vec2::new(unit.x * launch_speed, unit.y * launch_speed);

        events.power_strike_by = Some(hitter);
        events.power_strike_stack = self.clash_stack;
        events.hit_intensity = (1.15 + 0.22 * self.clash_stack as f32).min(2.2);

        if self.track_fx {
            // Crisp tactile hit-stop impact freeze frames (scales up with Clash stack!)
            self.hit_stop_frames = (3 + self.clash_stack).min(8);
            self.screen_shake = (0.016 + 0.005 * self.clash_stack as f32).min(0.036);
            self.clash_banner_timer = 0.62;
            self.clash_banner_pos = self.puck.pos;
            self.clash_banner_stack = self.clash_stack;
            self.clash_banner_is_left = hitter == Side::Left;
            self.spawn_power_strike_fx(self.puck.pos, self.clash_stack, hitter == Side::Left);
        }
    }

    fn update_fx(&mut self, dt: f32) {
        self.screen_shake = (self.screen_shake - dt * 0.095).max(0.0);
        self.clash_banner_timer = (self.clash_banner_timer - dt).max(0.0);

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
            max_radius: 0.09 + 0.10 * clamped,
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

    fn spawn_power_strike_fx(&mut self, pos: Vec2, stack: u32, is_accent: bool) {
        // Double sharp geometric shockwave rings (flat, zero glow)
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS,
            max_radius: 0.20 + 0.045 * stack as f32,
            life: 0.30,
            max_life: 0.30,
            is_accent: true,
        });
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS * 1.2,
            max_radius: 0.30 + 0.055 * stack as f32,
            life: 0.38,
            max_life: 0.38,
            is_accent,
        });
        let count = (12 + stack as usize * 3).min(24);
        let base_angle = (self.ticks as f32 * 2.13).rem_euclid(std::f32::consts::TAU);
        for k in 0..count {
            let angle = base_angle + (k as f32 / count as f32) * std::f32::consts::TAU;
            let speed = 1.1 + 0.28 * stack as f32 + (k % 4) as f32 * 0.26;
            self.sparks.push(Spark {
                pos,
                vel: Vec2::new(angle.cos() * speed, angle.sin() * speed),
                life: 0.24 + 0.06 * (k % 3) as f32,
                max_life: 0.36,
                is_accent: k % 2 == 0 || is_accent,
            });
        }
    }

    fn spawn_goal_burst(&mut self, pos: Vec2, is_accent: bool) {
        self.ripples.push(ImpactRipple {
            pos,
            radius: PUCK_RADIUS,
            max_radius: 0.36,
            life: 0.48,
            max_life: 0.48,
            is_accent,
        });
        let dir_x = if pos.x > 0.0 { -1.0 } else { 1.0 };
        for k in 0..20 {
            let spread = ((k as f32 / 19.0) - 0.5) * 2.2;
            let speed = 0.9 + (k % 5) as f32 * 0.35;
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

            if hit_x && p.y.abs() < GOAL_HALF_H - PUCK_RADIUS * 0.4 {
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
        puck.pos.x += nx * (overlap + 0.0005);
        puck.pos.y += ny * (overlap + 0.0005);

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
            let intensity = (-vn / 1.85).clamp(0.1, 1.6);
            return Some((impact_pos, intensity));
        }
    }
    None
}

enum WallResult {
    None,
    Bounce(Vec2, f32),
    Goal(Side),
}

#[inline]
fn resolve_puck_walls(puck: &mut Body) -> WallResult {
    let r = puck.radius;
    let in_goal_mouth = puck.pos.y.abs() < GOAL_HALF_H - r * 0.35;

    if in_goal_mouth {
        if puck.pos.x > HALF_W + r * 0.55 {
            return WallResult::Goal(Side::Left);
        }
        if puck.pos.x < -HALF_W - r * 0.55 {
            return WallResult::Goal(Side::Right);
        }
    }

    let mut bounced = false;
    let mut hit_pos = puck.pos;
    let mut hit_speed: f32 = 0.0;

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

    if !in_goal_mouth {
        if puck.pos.x + r > HALF_W {
            puck.pos.x = HALF_W - r;
            if puck.vel.x > 0.0 {
                hit_speed = hit_speed.max(puck.vel.x.abs());
                puck.vel.x = -puck.vel.x * WALL_RESTITUTION;
                bounced = true;
                hit_pos = Vec2::new(HALF_W, puck.pos.y);
            }
        } else if puck.pos.x - r < -HALF_W {
            puck.pos.x = -HALF_W + r;
            if puck.vel.x < 0.0 {
                hit_speed = hit_speed.max(puck.vel.x.abs());
                puck.vel.x = -puck.vel.x * WALL_RESTITUTION;
                bounced = true;
                hit_pos = Vec2::new(-HALF_W, puck.pos.y);
            }
        }
    } else {
        for post_x in [-HALF_W, HALF_W] {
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

    if bounced {
        WallResult::Bounce(hit_pos, (hit_speed / 1.85).clamp(0.1, 1.4))
    } else {
        WallResult::None
    }
}

/// Scripted sparring & benchmark AI bot with configurable skill in [0.0, 1.0].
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
        aggression: 0.60,
    };
    pub const PRO: Self = Self {
        skill: 0.88,
        aggression: 0.85,
    };

    /// Returns `(desired_velocity, trigger_power_strike)`.
    pub fn decide_cmd(&self, env: &AirHockeyEnv, side: Side) -> (Vec2, bool) {
        let sign = match side {
            Side::Left => 1.0,
            Side::Right => -1.0,
        };
        let me = match side {
            Side::Left => env.left,
            Side::Right => env.right,
        };
        let mx = me.pos.x * sign;
        let my = me.pos.y;
        let px = env.puck.pos.x * sign;
        let py = env.puck.pos.y;
        let pvx = env.puck.vel.x * sign;
        let pvy = env.puck.vel.y;

        let max_spd = MAX_MALLET_SPEED * (0.45 + 0.55 * self.skill);
        let defend_x = -0.78 + 0.10 * self.aggression;

        let (tx, ty) = if px < 0.08 {
            if pvx < -0.45 && px > mx {
                let t_arr = ((mx - px) / pvx.min(-0.1)).clamp(0.0, 0.55);
                let pred_y = reflect_y(py + pvy * t_arr * self.skill);
                if (px - mx).abs() < 0.28 && self.aggression > 0.45 {
                    (px + 0.04, pred_y)
                } else {
                    (
                        defend_x.max(mx - 0.1),
                        pred_y.clamp(-GOAL_HALF_H * 1.15, GOAL_HALF_H * 1.15),
                    )
                }
            } else if px < mx - 0.02 {
                let offset_y = if py >= 0.0 { -0.14 } else { 0.14 };
                (
                    (px - 0.14).max(-HALF_W + MALLET_RADIUS + 0.02),
                    (py + offset_y).clamp(-HALF_H + 0.08, HALF_H - 0.08),
                )
            } else {
                let aim_y = (py * 0.35).clamp(-GOAL_HALF_H * 0.75, GOAL_HALF_H * 0.75);
                let gx = HALF_W - px;
                let gy = aim_y - py;
                let glen = (gx * gx + gy * gy).sqrt().max(0.01);
                let approach_dist = 0.06 * (1.0 - self.aggression * 0.5);
                let strike_x = px - (gx / glen) * approach_dist + 0.05;
                let strike_y = py - (gy / glen) * approach_dist;
                (strike_x.min(-MALLET_RADIUS), strike_y)
            }
        } else {
            let pred_y = reflect_y(py + pvy * 0.20 * self.skill);
            (
                defend_x,
                (pred_y * (0.45 + 0.30 * self.skill))
                    .clamp(-GOAL_HALF_H * 0.95, GOAL_HALF_H * 0.95),
            )
        };

        let gain = 7.0 + 7.0 * self.skill;
        let vx = (tx - mx) * gain;
        let vy = (ty - my) * gain;
        let local_vel = Vec2::new(vx, vy).clamp_len(max_spd);

        // Higher-skill scripted bots time Power-Strikes when puck is right in front of them
        let dist_to_puck = ((px - mx).powi(2) + (py - my).powi(2)).sqrt();
        let strike = self.skill >= 0.55
            && px > mx - 0.02
            && dist_to_puck < MALLET_RADIUS + PUCK_RADIUS + 0.075
            && (env.clash_stack > 0 || self.skill >= 0.78);

        (Vec2::new(local_vel.x * sign, local_vel.y), strike)
    }
}

#[inline]
fn reflect_y(mut y: f32) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_paddle_tracks_fast_while_impact_velocity_is_capped() {
        let mut env = AirHockeyEnv::new(false);
        env.left.pos = Vec2::new(-0.80, -0.35);
        env.puck.pos = Vec2::new(-0.55, 0.0);
        env.puck.vel = Vec2::ZERO;

        env.step_human_left(Vec2::new(-0.30, 0.25), false, Vec2::ZERO, false, FIXED_DT);

        let moved = ((env.left.pos.x + 0.80).powi(2) + (env.left.pos.y + 0.35).powi(2)).sqrt();
        assert!(moved > MAX_MALLET_SPEED * FIXED_DT * 3.0);
        assert!(env.left.vel.len() <= MAX_MALLET_SPEED + 1e-3);
    }

    #[test]
    fn power_strike_stacks_between_players_and_resets_on_wall() {
        let mut env = AirHockeyEnv::new(true);
        env.left.pos = Vec2::new(-0.30, 0.0);
        env.puck.pos = Vec2::new(-0.18, 0.0);
        env.puck.vel = Vec2::new(-1.0, 0.0);

        // Left clicks right before contact -> Stack 1 + Hit-stop frames!
        let ev1 = env.step(Vec2::new(1.2, 0.0), true, Vec2::ZERO, false, FIXED_DT, false);
        assert_eq!(ev1.power_strike_by, Some(Side::Left));
        assert_eq!(ev1.power_strike_stack, 1);
        assert!(env.hit_stop_frames >= 3);
        let spd1 = env.puck.vel.len();
        assert!(spd1 > BASE_MAX_PUCK_SPEED * 1.25);

        // Drain hit-stop frames
        env.hit_stop_frames = 0;

        // Right intercepts mid-air BEFORE any wall bounce and triggers Power-Strike -> Stack 2!
        env.right.pos = Vec2::new(0.28, 0.0);
        env.puck.pos = Vec2::new(0.16, 0.0);
        env.puck.vel = Vec2::new(spd1, 0.0);
        let ev2 = env.step(Vec2::ZERO, false, Vec2::new(-1.2, 0.0), true, FIXED_DT, false);
        assert_eq!(ev2.power_strike_by, Some(Side::Right));
        assert_eq!(ev2.power_strike_stack, 2);
        let spd2 = env.puck.vel.len();
        assert!(
            spd2 > spd1 + 0.35,
            "Stack 2 ({spd2}) should significantly exceed Stack 1 ({spd1})"
        );

        // Now send puck into top wall -> Clash stack resets to 0!
        env.hit_stop_frames = 0;
        env.puck.pos = Vec2::new(0.0, HALF_H - PUCK_RADIUS - 0.005);
        env.puck.vel = Vec2::new(-1.0, 2.5);
        let ev3 = env.step(Vec2::ZERO, false, Vec2::ZERO, false, FIXED_DT, false);
        assert!(ev3.wall_hit);
        assert_eq!(env.clash_stack, 0);
    }
}
