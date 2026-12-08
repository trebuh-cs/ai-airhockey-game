use egui::{Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Sense, Stroke, Ui, Vec2 as EguiVec2};

use crate::nn::{ForwardTrace, NeuralNet};
use crate::physics::{
    AirHockeyEnv, BannerKind, Side, Vec2, BASE_PUCK_SPEED, CORNER_RADIUS, DISABLE_DURATION,
    GOAL_DEPTH, GOAL_HALF_H, HALF_H, HALF_W, HEATMAP_COLS, HEATMAP_ROWS, MALLET_RADIUS,
    OVERDRIVE_SPEED_THRESHOLD, PUCK_RADIUS, STRIKE_WINDOW,
};
use crate::theme;

#[derive(Clone, Debug)]
pub struct VisualOptions {
    pub show_trail: bool,
    pub show_fx: bool,
    pub show_trajectory: bool,
    pub show_vectors: bool,
    pub show_heatmap: bool,
    pub show_ai_intent: bool,
    pub show_mini_brain: bool,
    pub show_air_grid: bool,
}

impl Default for VisualOptions {
    fn default() -> Self {
        Self {
            show_trail: true,
            show_fx: true,
            show_trajectory: false,
            show_vectors: false,
            show_heatmap: false,
            show_ai_intent: false,
            show_mini_brain: false,
            show_air_grid: true,
        }
    }
}

/// Transform helper between simulation coordinates [-HALF_W..HALF_W, -HALF_H..HALF_H] and screen pixels.
pub struct RinkTransform {
    pub table_rect: Rect,
    pub scale: f32,
    pub center: Pos2,
}

impl RinkTransform {
    pub fn fit(avail: Rect, shake_offset: EguiVec2) -> Self {
        let total_w = 2.0 * (HALF_W + GOAL_DEPTH + 0.05);
        let total_h = 2.0 * (HALF_H + 0.06);
        let scale = (avail.width() / total_w).min(avail.height() / total_h).max(10.0);
        let center = avail.center() + shake_offset;
        let table_w = 2.0 * HALF_W * scale;
        let table_h = 2.0 * HALF_H * scale;
        let table_rect = Rect::from_center_size(center, EguiVec2::new(table_w, table_h));
        Self {
            table_rect,
            scale,
            center,
        }
    }

    #[inline]
    pub fn to_screen(&self, p: Vec2) -> Pos2 {
        Pos2::new(self.center.x + p.x * self.scale, self.center.y + p.y * self.scale)
    }

    #[inline]
    pub fn to_world(&self, p: Pos2) -> Vec2 {
        Vec2::new(
            (p.x - self.center.x) / self.scale,
            (p.y - self.center.y) / self.scale,
        )
    }
}

pub struct RinkRenderOutput {
    pub pointer_world: Option<Vec2>,
    pub center: Pos2,
    pub scale: f32,
    pub interact_rect: Rect,
}

/// Render a full interactive Air Hockey rink with optional visual telemetry overlays.
pub fn draw_rink(
    ui: &mut Ui,
    avail: Rect,
    env: &AirHockeyEnv,
    opts: &VisualOptions,
    interactive: bool,
    compact_mode: bool,
    mini_brain: Option<(&NeuralNet, &ForwardTrace)>,
    badge_label: Option<&str>,
) -> RinkRenderOutput {
    let response = ui.allocate_rect(
        avail,
        if interactive {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        },
    );

    let painter = ui.painter_at(avail);

    // Subtle crisp tactile micro-shake on hard impacts / goals
    let shake = if opts.show_fx && !compact_mode && env.screen_shake > 0.0005 {
        let t = env.ticks as f32;
        let mag = env.screen_shake * 220.0;
        EguiVec2::new((t * 2.7).sin() * mag, (t * 3.9).cos() * mag)
    } else {
        EguiVec2::ZERO
    };

    let xf = RinkTransform::fit(avail, shake);
    let corner_px = CORNER_RADIUS * xf.scale;

    // 1. Outer precision chassis bezel
    let bezel_pad = if compact_mode { 4.0 } else { 10.0 };
    let bezel_rect = xf.table_rect.expand(bezel_pad);
    painter.rect_filled(
        bezel_rect,
        CornerRadius::same((corner_px + bezel_pad * 0.6).min(255.0) as u8),
        theme::BG_SURFACE,
    );
    painter.rect_stroke(
        bezel_rect,
        CornerRadius::same((corner_px + bezel_pad * 0.6).min(255.0) as u8),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    // 2. Playing surface (flat matte black/graphite)
    let r_u8 = corner_px.clamp(2.0, 255.0) as u8;
    painter.rect_filled(xf.table_rect, CornerRadius::same(r_u8), theme::BG_RINK);

    // 3. Optional subtle air-jet perforation matrix
    if opts.show_air_grid && !compact_mode {
        let cols = 22;
        let rows = 12;
        let dot_col = Color32::from_rgb(24, 28, 31);
        for gx in 1..cols {
            let x = -HALF_W + (gx as f32 / cols as f32) * 2.0 * HALF_W;
            for gy in 1..rows {
                let y = -HALF_H + (gy as f32 / rows as f32) * 2.0 * HALF_H;
                painter.circle_filled(xf.to_screen(Vec2::new(x, y)), 1.0, dot_col);
            }
        }
    }

    // 4. Optional live Puck Heatmap overlay (flat solid cells, zero blur)
    if opts.show_heatmap && !compact_mode && !env.heatmap.is_empty() {
        let max_v = env
            .heatmap
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            .max(1.0);
        let cell_w = (2.0 * HALF_W / HEATMAP_COLS as f32) * xf.scale;
        let cell_h = (2.0 * HALF_H / HEATMAP_ROWS as f32) * xf.scale;
        for row in 0..HEATMAP_ROWS {
            for col in 0..HEATMAP_COLS {
                let v = env.heatmap[row * HEATMAP_COLS + col] / max_v;
                if v > 0.03 {
                    let wx = -HALF_W + (col as f32 / HEATMAP_COLS as f32) * 2.0 * HALF_W;
                    let wy = -HALF_H + (row as f32 / HEATMAP_ROWS as f32) * 2.0 * HALF_H;
                    let p0 = xf.to_screen(Vec2::new(wx, wy));
                    let cell_rect =
                        Rect::from_min_size(p0, EguiVec2::new(cell_w - 1.0, cell_h - 1.0));
                    // Flat discrete stepped green tint (zero glow)
                    let alpha = (v.sqrt() * 110.0) as u8;
                    let col_fill = Color32::from_rgba_unmultiplied(57, 255, 20, alpha);
                    painter.rect_filled(cell_rect, CornerRadius::ZERO, col_fill);
                }
            }
        }
    }

    // 5. Crisp architectural table markings
    let mark_stroke = Stroke::new(if compact_mode { 1.0 } else { 1.5 }, theme::RINK_MARKING);
    // Center line
    painter.line_segment(
        [
            xf.to_screen(Vec2::new(0.0, -HALF_H)),
            xf.to_screen(Vec2::new(0.0, HALF_H)),
        ],
        mark_stroke,
    );
    // Center face-off circle
    painter.circle_stroke(xf.center, 0.16 * xf.scale, mark_stroke);
    painter.circle_filled(xf.center, if compact_mode { 2.0 } else { 3.5 }, theme::BORDER_STRONG);

    // Goal creases (crisp semi-circles drawn as polylines)
    draw_semicircle(
        &painter,
        xf.to_screen(Vec2::new(-HALF_W, 0.0)),
        GOAL_HALF_H * 1.18 * xf.scale,
        -std::f32::consts::FRAC_PI_2,
        std::f32::consts::FRAC_PI_2,
        mark_stroke,
    );
    draw_semicircle(
        &painter,
        xf.to_screen(Vec2::new(HALF_W, 0.0)),
        GOAL_HALF_H * 1.18 * xf.scale,
        std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI * 1.5,
        mark_stroke,
    );

    // 6. Outer table wall border
    painter.rect_stroke(
        xf.table_rect,
        CornerRadius::same(r_u8),
        Stroke::new(if compact_mode { 1.5 } else { 2.0 }, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );

    // 7. Recessed Goal Pockets (Left = Neon Green, Right = Rival White)
    let goal_h_px = GOAL_HALF_H * 2.0 * xf.scale;
    let goal_d_px = GOAL_DEPTH * xf.scale;
    let left_goal = Rect::from_min_size(
        Pos2::new(xf.table_rect.min.x - goal_d_px, xf.center.y - goal_h_px * 0.5),
        EguiVec2::new(goal_d_px + 2.0, goal_h_px),
    );
    painter.rect_filled(left_goal, CornerRadius::same(2), theme::BG_VOID);
    painter.rect_stroke(
        left_goal,
        CornerRadius::same(2),
        Stroke::new(if compact_mode { 1.5 } else { 2.0 }, theme::NEON_GREEN),
        egui::StrokeKind::Inside,
    );
    // Cover inner border over goal mouth (or draw crisp Own-Goal Shield Wall when sealed!)
    if env.is_goal_sealed(Side::Left) {
        draw_goal_shield(
            &painter,
            xf.table_rect.min.x,
            xf.center.y - goal_h_px * 0.5,
            xf.center.y + goal_h_px * 0.5,
            theme::NEON_GREEN,
            compact_mode,
        );
    } else {
        painter.line_segment(
            [
                Pos2::new(xf.table_rect.min.x + 1.0, xf.center.y - goal_h_px * 0.5 + 2.0),
                Pos2::new(xf.table_rect.min.x + 1.0, xf.center.y + goal_h_px * 0.5 - 2.0),
            ],
            Stroke::new(3.0, theme::BG_RINK),
        );
    }

    let right_goal = Rect::from_min_size(
        Pos2::new(xf.table_rect.max.x - 2.0, xf.center.y - goal_h_px * 0.5),
        EguiVec2::new(goal_d_px + 2.0, goal_h_px),
    );
    painter.rect_filled(right_goal, CornerRadius::same(2), theme::BG_VOID);
    painter.rect_stroke(
        right_goal,
        CornerRadius::same(2),
        Stroke::new(if compact_mode { 1.5 } else { 2.0 }, theme::RIVAL_WHITE),
        egui::StrokeKind::Inside,
    );
    if env.is_goal_sealed(Side::Right) {
        draw_goal_shield(
            &painter,
            xf.table_rect.max.x,
            xf.center.y - goal_h_px * 0.5,
            xf.center.y + goal_h_px * 0.5,
            theme::RIVAL_WHITE,
            compact_mode,
        );
    } else {
        painter.line_segment(
            [
                Pos2::new(xf.table_rect.max.x - 1.0, xf.center.y - goal_h_px * 0.5 + 2.0),
                Pos2::new(xf.table_rect.max.x - 1.0, xf.center.y + goal_h_px * 0.5 - 2.0),
            ],
            Stroke::new(3.0, theme::BG_RINK),
        );
    }

    // 8. Optional Predicted Bank-Shot Trajectory Raycast (crisp dashed line)
    if opts.show_trajectory && !compact_mode {
        let pts = env.predict_trajectory(2, 2.8);
        for seg in pts.windows(2) {
            draw_dashed_line(
                &painter,
                xf.to_screen(seg[0]),
                xf.to_screen(seg[1]),
                7.0,
                5.0,
                Stroke::new(1.25, theme::NEON_GREEN_MID),
            );
        }
        // Small crisp crosshairs at predicted bounce points
        for &bp in pts.iter().skip(1) {
            let sp = xf.to_screen(bp);
            painter.circle_stroke(sp, 3.5, Stroke::new(1.0, theme::NEON_GREEN));
        }
    }

    // 9. Optional Puck Trail (crisp flat tapered segments, NO GLOW)
    if opts.show_trail && env.puck_trail.len() >= 2 {
        let len = env.puck_trail.len();
        for i in 1..len {
            let t = i as f32 / len as f32;
            let p0 = xf.to_screen(env.puck_trail[i - 1]);
            let p1 = xf.to_screen(env.puck_trail[i]);
            let w = (if compact_mode { 2.0 } else { 4.2 }) * t;
            let alpha = (t * 140.0) as u8;
            painter.line_segment(
                [p0, p1],
                Stroke::new(w, Color32::from_rgba_unmultiplied(57, 255, 20, alpha)),
            );
        }
    }

    // 10. Optional Crisp Impact Ripples & Line Sparks (flat, NO GLOW)
    if opts.show_fx && !compact_mode {
        for r in &env.ripples {
            let alpha = ((r.life / r.max_life) * 190.0).clamp(0.0, 255.0) as u8;
            let col = if r.is_accent {
                Color32::from_rgba_unmultiplied(57, 255, 20, alpha)
            } else {
                Color32::from_rgba_unmultiplied(232, 236, 239, alpha)
            };
            painter.circle_stroke(xf.to_screen(r.pos), r.radius * xf.scale, Stroke::new(1.2, col));
        }
        for s in &env.sparks {
            let alpha = ((s.life / s.max_life) * 230.0).clamp(0.0, 255.0) as u8;
            let col = if s.is_accent {
                Color32::from_rgba_unmultiplied(57, 255, 20, alpha)
            } else {
                Color32::from_rgba_unmultiplied(232, 236, 239, alpha)
            };
            let p0 = xf.to_screen(s.pos);
            let tail = Vec2::new(s.pos.x - s.vel.x * 0.024, s.pos.y - s.vel.y * 0.024);
            painter.line_segment([p0, xf.to_screen(tail)], Stroke::new(1.5, col));
        }
    }

    // 11. Optional Velocity Vectors & AI Desired Intent Arrows
    if opts.show_ai_intent && !compact_mode {
        draw_arrow(
            &painter,
            xf.to_screen(env.left.pos),
            xf.to_screen(Vec2::new(
                env.left.pos.x + env.left_target_vel.x * 0.11,
                env.left.pos.y + env.left_target_vel.y * 0.11,
            )),
            theme::NEON_GREEN_MID,
            1.5,
        );
        draw_arrow(
            &painter,
            xf.to_screen(env.right.pos),
            xf.to_screen(Vec2::new(
                env.right.pos.x + env.right_target_vel.x * 0.11,
                env.right.pos.y + env.right_target_vel.y * 0.11,
            )),
            theme::TEXT_SECONDARY,
            1.5,
        );
    }

    if opts.show_vectors && !compact_mode {
        draw_arrow(
            &painter,
            xf.to_screen(env.puck.pos),
            xf.to_screen(Vec2::new(
                env.puck.pos.x + env.puck.vel.x * 0.13,
                env.puck.pos.y + env.puck.vel.y * 0.13,
            )),
            theme::AMBER,
            1.8,
        );
    }

    // 12. Mallets (Precision matte-machined discs + timing ring + Disabled broken state, NO GLOW)
    let left_pos = xf.to_screen(env.left.pos);
    let right_pos = xf.to_screen(env.right.pos);
    let mallet_r = MALLET_RADIUS * xf.scale;

    if !compact_mode && env.left_strike_window > 0.0 && !env.is_disabled(Side::Left) {
        let frac = (env.left_strike_window / STRIKE_WINDOW).clamp(0.0, 1.0);
        painter.circle_stroke(
            left_pos,
            mallet_r * (1.05 + 0.55 * frac),
            Stroke::new(1.8, theme::NEON_GREEN),
        );
    }
    if !compact_mode && env.right_strike_window > 0.0 && !env.is_disabled(Side::Right) {
        let frac = (env.right_strike_window / STRIKE_WINDOW).clamp(0.0, 1.0);
        painter.circle_stroke(
            right_pos,
            mallet_r * (1.05 + 0.55 * frac),
            Stroke::new(1.8, theme::RIVAL_WHITE),
        );
    }

    if env.is_disabled(Side::Left) {
        draw_disabled_mallet(
            &painter,
            left_pos,
            mallet_r,
            env.left_disabled_timer,
            compact_mode,
        );
    } else {
        draw_mallet(&painter, left_pos, mallet_r, theme::NEON_GREEN, compact_mode);
    }
    if env.is_disabled(Side::Right) {
        draw_disabled_mallet(
            &painter,
            right_pos,
            mallet_r,
            env.right_disabled_timer,
            compact_mode,
        );
    } else {
        draw_mallet(&painter, right_pos, mallet_r, theme::RIVAL_WHITE, compact_mode);
    }

    // 13. Puck (High-contrast machined flat disc; crisp Neon Green at high speed / Breaker!)
    let mut puck_center = xf.to_screen(env.puck.pos);
    if !compact_mode && env.hit_stop_frames > 0 {
        let j = if env.hit_stop_frames % 2 == 0 { 3.5 } else { -3.5 };
        puck_center.x += j;
        puck_center.y -= j * 0.65;
    }
    let puck_r = PUCK_RADIUS * xf.scale;
    let is_breaker = env.overdrive_armed_by.is_some();
    let is_fast = env.speed_level >= 10;
    let puck_fill = if is_breaker || is_fast {
        theme::NEON_GREEN
    } else {
        theme::RIVAL_WHITE
    };
    painter.circle_filled(puck_center, puck_r, puck_fill);
    painter.circle_stroke(
        puck_center,
        puck_r,
        Stroke::new(if compact_mode { 1.0 } else { 1.8 }, theme::BG_VOID),
    );
    if !compact_mode {
        painter.circle_stroke(
            puck_center,
            puck_r * 0.56,
            Stroke::new(1.0, Color32::from_rgb(35, 40, 44)),
        );
        // Unmistakable flat geometric Breaker indicator ring + diamond ticks (ZERO GLOW!)
        if is_breaker {
            let ring_r = puck_r * 1.48;
            painter.circle_stroke(puck_center, ring_r, Stroke::new(1.8, theme::AMBER));
            painter.circle_stroke(puck_center, ring_r + 3.5, Stroke::new(1.2, theme::NEON_GREEN));
        } else if env.speed_level >= OVERDRIVE_SPEED_THRESHOLD {
            painter.circle_stroke(puck_center, puck_r * 1.32, Stroke::new(1.4, theme::NEON_GREEN));
        }
    }

    // 13b. Crisp flat Callout Banner (SMASH / BREAKER / CLASH PARRY / GUARD BROKEN — ZERO GLOW)
    if !compact_mode && env.banner_timer > 0.0 {
        let (label, accent) = match env.banner_kind {
            BannerKind::PowerStrike => (
                format!("SMASH · SPD {}", env.banner_speed_lvl),
                if env.banner_is_left {
                    theme::NEON_GREEN
                } else {
                    theme::RIVAL_WHITE
                },
            ),
            BannerKind::BreakerArmed => (
                format!("BREAKER · SPD {}!", env.banner_speed_lvl),
                theme::AMBER,
            ),
            BannerKind::ClashParry => (
                format!("PARRY! · SPD {}", env.banner_speed_lvl),
                theme::NEON_GREEN,
            ),
            BannerKind::Disabled => ("GUARD BROKEN!".to_string(), theme::NEGATIVE_RED),
        };
        let lift = (1.0 - (env.banner_timer / 0.85)).clamp(0.0, 1.0) * 20.0;
        let anchor = xf.to_screen(env.banner_pos);
        let pill_center = Pos2::new(
            anchor.x.clamp(xf.table_rect.min.x + 82.0, xf.table_rect.max.x - 82.0),
            (anchor.y - 38.0 - lift)
                .clamp(xf.table_rect.min.y + 22.0, xf.table_rect.max.y - 22.0),
        );
        let pill = Rect::from_center_size(pill_center, EguiVec2::new(136.0, 24.0));
        painter.rect_filled(pill, CornerRadius::same(2), theme::BG_VOID);
        painter.rect_stroke(
            pill,
            CornerRadius::same(2),
            Stroke::new(1.5, accent),
            egui::StrokeKind::Inside,
        );
        painter.text(
            pill.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(10.5),
            accent,
        );
    }

    // 14. Goal Scored Clean Banner Overlay (flat matte pill, NO GLOW)
    if env.goal_pause_timer > 0.0 && !compact_mode {
        if let Some(scorer) = env.last_scorer {
            let (text, accent) = match scorer {
                Side::Left => ("GOAL // GREEN", theme::NEON_GREEN),
                Side::Right => ("GOAL // WHITE", theme::RIVAL_WHITE),
            };
            let pill = Rect::from_center_size(xf.center, EguiVec2::new(210.0, 42.0));
            painter.rect_filled(pill, CornerRadius::same(3), theme::BG_VOID);
            painter.rect_stroke(
                pill,
                CornerRadius::same(3),
                Stroke::new(1.5, accent),
                egui::StrokeKind::Inside,
            );
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                text,
                FontId::monospace(16.0),
                accent,
            );
        }
    }

    // 15. Optional compact badge label (for parallel arenas grid)
    if let Some(label) = badge_label {
        let tag_rect = Rect::from_min_size(
            Pos2::new(xf.table_rect.min.x + 8.0, xf.table_rect.min.y + 8.0),
            EguiVec2::new(108.0, 20.0),
        );
        painter.rect_filled(tag_rect, CornerRadius::same(2), theme::BG_VOID);
        painter.rect_stroke(
            tag_rect,
            CornerRadius::same(2),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
        painter.text(
            tag_rect.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(10.5),
            theme::TEXT_PRIMARY,
        );
    }

    // 16. Optional Mini Live Brain HUD (tucked cleanly in bottom-right corner)
    if opts.show_mini_brain && !compact_mode {
        if let Some((net, trace)) = mini_brain {
            let hud_w = 220.0;
            let hud_h = 112.0;
            let hud_rect = Rect::from_min_size(
                Pos2::new(
                    xf.table_rect.max.x - hud_w - 12.0,
                    xf.table_rect.max.y - hud_h - 12.0,
                ),
                EguiVec2::new(hud_w, hud_h),
            );
            draw_mini_brain_hud(&painter, hud_rect, net, trace);
        }
    }

    // Compute world mouse coordinate if pointer is over/interacting with rink
    let pointer_world = if interactive {
        ui.ctx()
            .pointer_latest_pos()
            .filter(|&pos| response.rect.contains(pos) || response.dragged())
            .map(|pos| xf.to_world(pos))
    } else {
        None
    };

    RinkRenderOutput {
        pointer_world,
        center: xf.center,
        scale: xf.scale,
        interact_rect: response.rect,
    }
}

fn draw_goal_shield(painter: &Painter, x: f32, y_top: f32, y_bot: f32, accent: Color32, compact: bool) {
    let w = if compact { 2.5 } else { 4.0 };
    painter.line_segment([Pos2::new(x, y_top), Pos2::new(x, y_bot)], Stroke::new(w, accent));
    if !compact {
        let ticks = 8;
        for i in 1..ticks {
            let y = y_top + (i as f32 / ticks as f32) * (y_bot - y_top);
            painter.line_segment(
                [Pos2::new(x - 4.0, y - 3.0), Pos2::new(x + 4.0, y + 3.0)],
                Stroke::new(1.2, theme::BG_VOID),
            );
        }
    }
}

fn draw_disabled_mallet(painter: &Painter, center: Pos2, r: f32, remaining: f32, compact: bool) {
    // Stark ghosted/broken matte outline (puck passes right through!)
    painter.circle_filled(center, r, Color32::from_rgba_unmultiplied(32, 14, 16, 140));
    painter.circle_stroke(
        center,
        r,
        Stroke::new(if compact { 1.4 } else { 2.0 }, theme::NEGATIVE_RED),
    );
    if !compact {
        // Broken X inside paddle
        let d = r * 0.42;
        painter.line_segment(
            [Pos2::new(center.x - d, center.y - d), Pos2::new(center.x + d, center.y + d)],
            Stroke::new(1.6, theme::NEGATIVE_RED),
        );
        painter.line_segment(
            [Pos2::new(center.x + d, center.y - d), Pos2::new(center.x - d, center.y + d)],
            Stroke::new(1.6, theme::NEGATIVE_RED),
        );
        // Remaining disable countdown arc
        let frac = (remaining / DISABLE_DURATION).clamp(0.0, 1.0);
        let start = -std::f32::consts::FRAC_PI_2;
        let end = start + std::f32::consts::TAU * frac;
        draw_semicircle(painter, center, r + 5.5, start, end, Stroke::new(2.0, theme::NEGATIVE_RED));
        painter.text(
            Pos2::new(center.x, center.y - r - 12.0),
            Align2::CENTER_BOTTOM,
            format!("OFF {:.1}s", remaining),
            FontId::monospace(9.5),
            theme::NEGATIVE_RED,
        );
    }
}

fn draw_mallet(painter: &Painter, center: Pos2, r: f32, accent: Color32, compact: bool) {
    // Matte charcoal body
    painter.circle_filled(center, r, Color32::from_rgb(18, 21, 24));
    // Crisp solid outer ring (NO GLOW)
    painter.circle_stroke(
        center,
        r,
        Stroke::new(if compact { 1.8 } else { 2.8 }, accent),
    );
    if !compact {
        // Inner machined recess ring + handle knob
        painter.circle_stroke(center, r * 0.52, Stroke::new(1.2, theme::BORDER_STRONG));
        painter.circle_filled(center, r * 0.24, accent);
    }
}

fn draw_semicircle(
    painter: &Painter,
    center: Pos2,
    radius: f32,
    start_angle: f32,
    end_angle: f32,
    stroke: Stroke,
) {
    let steps = 24;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = start_angle + (end_angle - start_angle) * t;
        pts.push(Pos2::new(center.x + a.cos() * radius, center.y + a.sin() * radius));
    }
    painter.add(egui::Shape::line(pts, stroke));
}

fn draw_dashed_line(
    painter: &Painter,
    p0: Pos2,
    p1: Pos2,
    dash: f32,
    gap: f32,
    stroke: Stroke,
) {
    let delta = p1 - p0;
    let len = delta.length();
    if len < 1.0 {
        return;
    }
    let dir = delta / len;
    let mut d = 0.0;
    while d < len {
        let end = (d + dash).min(len);
        painter.line_segment([p0 + dir * d, p0 + dir * end], stroke);
        d += dash + gap;
    }
}

fn draw_arrow(painter: &Painter, start: Pos2, end: Pos2, color: Color32, width: f32) {
    let delta = end - start;
    let len = delta.length();
    if len < 5.0 {
        return;
    }
    let dir = delta / len;
    let perp = EguiVec2::new(-dir.y, dir.x);
    painter.line_segment([start, end], Stroke::new(width, color));
    let head = 6.0;
    let left = end - dir * head + perp * (head * 0.55);
    let right = end - dir * head - perp * (head * 0.55);
    painter.line_segment([end, left], Stroke::new(width, color));
    painter.line_segment([end, right], Stroke::new(width, color));
}

fn draw_mini_brain_hud(painter: &Painter, rect: Rect, net: &NeuralNet, trace: &ForwardTrace) {
    painter.rect_filled(rect, CornerRadius::same(3), Color32::from_rgba_unmultiplied(10, 11, 12, 232));
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, theme::BORDER_STRONG),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(rect.min.x + 8.0, rect.min.y + 6.0),
        Align2::LEFT_TOP,
        "LIVE BRAIN",
        FontId::monospace(9.5),
        theme::NEON_GREEN,
    );

    let plot = rect.shrink2(EguiVec2::new(14.0, 20.0)).translate(EguiVec2::new(0.0, 5.0));
    let sizes = net.layer_sizes();
    let num_layers = sizes.len();
    if num_layers < 2 {
        return;
    }

    let mut positions: Vec<Vec<Pos2>> = Vec::with_capacity(num_layers);
    for (li, &count) in sizes.iter().enumerate() {
        let x = plot.min.x + (li as f32 / (num_layers - 1) as f32) * plot.width();
        let mut col = Vec::with_capacity(count);
        for ni in 0..count {
            let y = if count == 1 {
                plot.center().y
            } else {
                plot.min.y + (ni as f32 / (count - 1) as f32) * plot.height()
            };
            col.push(Pos2::new(x, y));
        }
        positions.push(col);
    }

    // Draw top-magnitude connections cleanly
    for (li, layer) in net.layers.iter().enumerate() {
        for o in 0..layer.out_dim {
            for i in 0..layer.in_dim {
                let w = layer.weight(o, i);
                if w.abs() < 0.35 {
                    continue;
                }
                let a_in = trace.activations[li][i];
                let sig = (w * a_in).abs().clamp(0.0, 1.0);
                let alpha = (35.0 + sig * 150.0) as u8;
                let col = if w >= 0.0 {
                    Color32::from_rgba_unmultiplied(57, 255, 20, alpha)
                } else {
                    Color32::from_rgba_unmultiplied(229, 72, 77, alpha)
                };
                painter.line_segment([positions[li][i], positions[li + 1][o]], Stroke::new(0.7, col));
            }
        }
    }

    // Draw neurons colored by current activation
    for (li, col) in positions.iter().enumerate() {
        for (ni, &pos) in col.iter().enumerate() {
            let a = trace
                .activations
                .get(li)
                .and_then(|v| v.get(ni))
                .copied()
                .unwrap_or(0.0);
            let fill = if a >= 0.0 {
                let t = a.clamp(0.0, 1.0);
                Color32::from_rgb(
                    (20.0 + t * 37.0) as u8,
                    (24.0 + t * 231.0) as u8,
                    (24.0 + t * -4.0) as u8,
                )
            } else {
                let t = (-a).clamp(0.0, 1.0);
                Color32::from_rgb(
                    (24.0 + t * 205.0) as u8,
                    (24.0 + t * 48.0) as u8,
                    (26.0 + t * 51.0) as u8,
                )
            };
            painter.circle_filled(pos, 2.6, fill);
        }
    }
}

/// Helper to read normalized speed readout for HUD (scales past 100% as rally speeds up!).
pub fn puck_speed_pct(env: &AirHockeyEnv) -> f32 {
    (env.puck.vel.len() / BASE_PUCK_SPEED).clamp(0.0, 4.5)
}
