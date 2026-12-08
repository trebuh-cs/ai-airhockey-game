use egui::{Align2, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use crate::nn::{BrainFile, NeuralNet};
use crate::physics::{AirHockeyEnv, ScriptedBot, Side, FIXED_DT};
use crate::theme;
use crate::trainer::{TrainerConfig, TrainingSpeedPreset};
use crate::ui::analytics_view::{draw_line_chart, draw_sparkline, format_compact_num, SeriesSpec};
use crate::ui::rink_view::{draw_rink, VisualOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainStageMode {
    ChampionLive,
    Grid4,
    Grid9,
    Turbo,
}

pub struct TrainViewState {
    pub stage_mode: TrainStageMode,
    pub show_hyperparams: bool,
    pub preview_envs: Vec<AirHockeyEnv>,
}

impl Default for TrainViewState {
    fn default() -> Self {
        let mut envs = Vec::with_capacity(9);
        for i in 0..9 {
            let mut env = AirHockeyEnv::new(i == 0);
            env.reset_faceoff(None, if i % 2 == 0 { 0.7 } else { -0.7 }, (i as f32 - 4.0) * 0.16);
            envs.push(env);
        }
        Self {
            stage_mode: TrainStageMode::ChampionLive,
            show_hyperparams: false,
            preview_envs: envs,
        }
    }
}

pub struct TrainViewActions {
    pub toggle_training: bool,
    pub save_brain: bool,
    pub config_changed: bool,
}

impl TrainViewState {
    /// Step live preview arenas smoothly at 60Hz for visual feedback during training.
    pub fn step_previews(&mut self, elites: &[NeuralNet], hof: &[NeuralNet], curriculum: f32) {
        if self.stage_mode == TrainStageMode::Turbo || elites.is_empty() {
            return;
        }
        let active_count = match self.stage_mode {
            TrainStageMode::ChampionLive => 1,
            TrainStageMode::Grid4 => 4,
            TrainStageMode::Grid9 => 9,
            TrainStageMode::Turbo => 0,
        };

        for idx in 0..active_count {
            let env = &mut self.preview_envs[idx];
            let net = &elites[idx % elites.len()];
            let obs_l = env.observe(Side::Left);
            let (vel_l, strike_l) =
                AirHockeyEnv::action_to_world_cmd(Side::Left, net.forward_fast(&obs_l));

            let (vel_r, strike_r) = if idx % 2 == 1 && !hof.is_empty() {
                let opp = &hof[idx % hof.len()];
                let obs_r = env.observe(Side::Right);
                AirHockeyEnv::action_to_world_cmd(Side::Right, opp.forward_fast(&obs_r))
            } else {
                let bot = ScriptedBot {
                    skill: curriculum.clamp(0.32, 0.90),
                    aggression: 0.72,
                };
                bot.decide_cmd(env, Side::Right)
            };

            let ev = env.step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, idx != 0);
            if ev.scored_by.is_some() && idx != 0 {
                // Keep grid arenas constantly lively
                env.puck.vel.x = if env.ticks % 2 == 0 { 0.85 } else { -0.85 };
                env.puck.vel.y = ((env.ticks % 7) as f32 - 3.0) * 0.22;
            }
            if env.ticks > 900 && env.score_left + env.score_right == 0 {
                env.reset_faceoff(None, 0.9, 0.35);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_train_view(
    ui: &mut Ui,
    brain: &BrainFile,
    is_training: bool,
    gens_per_sec: f32,
    matches_per_sec: f32,
    current_sigma: f32,
    curriculum_level: f32,
    config: &mut TrainerConfig,
    visual_opts: &VisualOptions,
    state: &mut TrainViewState,
    save_flash_sec: f32,
) -> TrainViewActions {
    let mut actions = TrainViewActions {
        toggle_training: false,
        save_brain: false,
        config_changed: false,
    };

    let rail_w = 304.0;
    let total_rect = ui.available_rect_before_wrap();
    let stage_w = (total_rect.width() - rail_w - 14.0).max(320.0);
    let total_h = total_rect.height().max(320.0);

    ui.horizontal_top(|ui| {
        // LEFT: Main Training Stage
        ui.vertical(|ui| {
            ui.set_width(stage_w);
            ui.set_min_height(total_h);

            // Stage mode switcher bar
            ui.horizontal(|ui| {
                for (mode, lbl, w) in [
                    (TrainStageMode::ChampionLive, "CHAMPION", 88.0),
                    (TrainStageMode::Grid4, "4× ARENAS", 86.0),
                    (TrainStageMode::Grid9, "9× ARENAS", 86.0),
                    (TrainStageMode::Turbo, "TURBO", 72.0),
                ] {
                    if theme::segmented_option(ui, lbl, state.stage_mode == mode, w, 28.0).clicked()
                    {
                        state.stage_mode = mode;
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let status_text = if is_training {
                        format!(
                            "TRAINING LIVE  ·  {:.0} MATCHES/S  ·  CURRICULUM {:.0}%",
                            matches_per_sec,
                            curriculum_level * 100.0
                        )
                    } else {
                        "IDLE  ·  READY TO EVOLVE".to_string()
                    };
                    ui.label(
                        egui::RichText::new(status_text)
                            .monospace()
                            .size(10.5)
                            .color(if is_training {
                                theme::NEON_GREEN
                            } else {
                                theme::TEXT_MUTED
                            }),
                    );
                });
            });

            ui.add_space(10.0);

            let stage_h = (total_h - 42.0).max(260.0);
            match state.stage_mode {
                TrainStageMode::ChampionLive => {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(stage_w, stage_h), Sense::hover());
                    let obs = state.preview_envs[0].observe(Side::Left);
                    let trace = brain.net.forward_trace(&obs);
                    draw_rink(
                        ui,
                        rect,
                        &state.preview_envs[0],
                        visual_opts,
                        false,
                        false,
                        Some((&brain.net, &trace)),
                        Some(&format!("CHAMPION · GEN {}", brain.generation)),
                    );
                }
                TrainStageMode::Grid4 => {
                    draw_arena_grid(ui, stage_w, stage_h, 2, 2, &state.preview_envs, visual_opts);
                }
                TrainStageMode::Grid9 => {
                    draw_arena_grid(ui, stage_w, stage_h, 3, 3, &state.preview_envs, visual_opts);
                }
                TrainStageMode::Turbo => {
                    show_turbo_stage(ui, stage_w, stage_h, brain, is_training, gens_per_sec, matches_per_sec);
                }
            }
        });

        ui.add_space(14.0);

        // RIGHT: Clean Inspector Rail
        ui.vertical(|ui| {
            ui.set_width(rail_w);
            egui::ScrollArea::vertical()
                .max_height(total_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    theme::card_frame().show(ui, |ui| {
                        let inner_w = ui.available_width();

                        // Primary CTA
                        if is_training {
                            if theme::flat_button(
                                ui,
                                "PAUSE TRAINING",
                                true,
                                Vec2::new(inner_w, 40.0),
                            )
                            .clicked()
                            {
                                actions.toggle_training = true;
                            }
                        } else if theme::primary_button(
                            ui,
                            "START TRAINING",
                            Vec2::new(inner_w, 40.0),
                        )
                        .clicked()
                        {
                            actions.toggle_training = true;
                        }

                        ui.add_space(10.0);

                        // Clean Speed Preset selector (RAPID / BALANCED / PRECISION)
                        ui.label(
                            egui::RichText::new("TRAINING SPEED")
                                .monospace()
                                .size(9.5)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let btn_w = (inner_w - 12.0) / 3.0;
                            for preset in [
                                TrainingSpeedPreset::Rapid,
                                TrainingSpeedPreset::Balanced,
                                TrainingSpeedPreset::Precision,
                            ] {
                                if theme::flat_button(
                                    ui,
                                    preset.label(),
                                    config.speed_preset == preset,
                                    Vec2::new(btn_w, 26.0),
                                )
                                .clicked()
                                {
                                    *config = TrainerConfig::from_preset(preset);
                                    actions.config_changed = true;
                                }
                            }
                        });

                        ui.add_space(10.0);

                        // 2x2 KPI Grid
                        let half_w = (inner_w - 8.0) * 0.5;
                        ui.horizontal(|ui| {
                            theme::kpi_card(
                                ui,
                                "GENERATION",
                                &format!("{}", brain.generation),
                                false,
                                half_w,
                            );
                            theme::kpi_card(
                                ui,
                                "ELO RATING",
                                &format!("{:.0}", brain.elo),
                                true,
                                half_w,
                            );
                        });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            theme::kpi_card(
                                ui,
                                "BENCH WIN %",
                                &format!("{:.0}%", brain.benchmark_win_rate * 100.0),
                                brain.benchmark_win_rate >= 0.5,
                                half_w,
                            );
                            theme::kpi_card(
                                ui,
                                "SPEED",
                                &format!("{:.1} g/s", gens_per_sec),
                                is_training,
                                half_w,
                            );
                        });

                        ui.add_space(10.0);

                        // Live Sparklines
                        let elo_series: Vec<f32> = brain.history.iter().map(|m| m.elo).collect();
                        let fit_series: Vec<f32> =
                            brain.history.iter().map(|m| m.best_fitness).collect();
                        draw_sparkline(ui, "ELO CURVE", &elo_series, theme::NEON_GREEN, 72.0);
                        ui.add_space(6.0);
                        draw_sparkline(ui, "BEST FITNESS", &fit_series, theme::RIVAL_WHITE, 72.0);

                        ui.add_space(10.0);

                        // Clean Save Button
                        let save_lbl = if save_flash_sec > 0.0 {
                            "SAVED TO DISK"
                        } else {
                            "SAVE BRAIN"
                        };
                        if theme::flat_button(
                            ui,
                            save_lbl,
                            save_flash_sec > 0.0,
                            Vec2::new(inner_w, 34.0),
                        )
                        .clicked()
                        {
                            actions.save_brain = true;
                        }

                        ui.add_space(10.0);

                        // Collapsible Hyperparameters (cleanly hidden by default!)
                        let hp_label = if state.show_hyperparams {
                            "HYPERPARAMETERS  ▾"
                        } else {
                            "HYPERPARAMETERS  ▸"
                        };
                        if ui
                            .selectable_label(
                                state.show_hyperparams,
                                egui::RichText::new(hp_label)
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            )
                            .clicked()
                        {
                            state.show_hyperparams = !state.show_hyperparams;
                        }

                        if state.show_hyperparams {
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new("ES Rollouts (Antithetic Pairs × 2)")
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(egui::Slider::new(&mut config.population_size, 32..=256).step_by(16.0))
                                .changed()
                            {
                                actions.config_changed = true;
                            }

                            ui.label(
                                egui::RichText::new("Adam Learning Rate")
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(egui::Slider::new(&mut config.learning_rate, 0.01..=0.16).fixed_decimals(3))
                                .changed()
                            {
                                actions.config_changed = true;
                            }

                            ui.label(
                                egui::RichText::new(format!("Exploration Sigma (live {:.3})", current_sigma))
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(egui::Slider::new(&mut config.base_sigma, 0.03..=0.28).fixed_decimals(3))
                                .changed()
                            {
                                actions.config_changed = true;
                            }

                            ui.label(
                                egui::RichText::new("Self-Play Ratio")
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(egui::Slider::new(&mut config.self_play_ratio, 0.0..=0.85).fixed_decimals(2))
                                .changed()
                            {
                                actions.config_changed = true;
                            }

                            ui.label(
                                egui::RichText::new("Bout Ticks (60Hz)")
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(egui::Slider::new(&mut config.match_ticks, 160..=600).step_by(20.0))
                                .changed()
                            {
                                actions.config_changed = true;
                            }

                            ui.add_space(4.0);
                            if theme::toggle_row(ui, "Adaptive Sigma", &mut config.adaptive_sigma) {
                                actions.config_changed = true;
                            }
                        }
                    });
                });
        });
    });

    actions
}

fn draw_arena_grid(
    ui: &mut Ui,
    width: f32,
    height: f32,
    cols: usize,
    rows: usize,
    envs: &[AirHockeyEnv],
    opts: &VisualOptions,
) {
    let gap = 8.0;
    let cell_w = (width - gap * (cols - 1) as f32) / cols as f32;
    let cell_h = (height - gap * (rows - 1) as f32) / rows as f32;
    let (grid_rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            if idx >= envs.len() {
                continue;
            }
            let x = grid_rect.min.x + c as f32 * (cell_w + gap);
            let y = grid_rect.min.y + r as f32 * (cell_h + gap);
            let cell = Rect::from_min_size(Pos2::new(x, y), Vec2::new(cell_w, cell_h));
            draw_rink(
                ui,
                cell,
                &envs[idx],
                opts,
                false,
                true,
                None,
                Some(&format!(
                    "ELITE #{}  {}-{}",
                    idx + 1,
                    envs[idx].score_left,
                    envs[idx].score_right
                )),
            );
        }
    }
}

fn show_turbo_stage(
    ui: &mut Ui,
    width: f32,
    height: f32,
    brain: &BrainFile,
    is_training: bool,
    gens_per_sec: f32,
    matches_per_sec: f32,
) {
    ui.vertical(|ui| {
        ui.set_width(width);
        // Hero flat matte speed banner
        let banner_h = 128.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(width, banner_h), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), theme::BG_SURFACE);
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(
                1.0,
                if is_training {
                    theme::NEON_GREEN
                } else {
                    theme::BORDER_SUBTLE
                },
            ),
            egui::StrokeKind::Inside,
        );

        let cols = [
            ("THROUGHPUT", format!("{:.0} matches/s", matches_per_sec), true),
            ("GENERATIONS / S", format!("{:.1} g/s", gens_per_sec), false),
            ("TOTAL MATCHES", format_compact_num(brain.total_matches), false),
            ("CURRENT TIER", brain.skill_tier().to_string(), true),
        ];
        let col_w = rect.width() / cols.len() as f32;
        for (i, (lbl, val, accent)) in cols.iter().enumerate() {
            let cx = rect.min.x + i as f32 * col_w + 22.0;
            if i > 0 {
                painter.line_segment(
                    [
                        Pos2::new(rect.min.x + i as f32 * col_w, rect.min.y + 20.0),
                        Pos2::new(rect.min.x + i as f32 * col_w, rect.max.y - 20.0),
                    ],
                    Stroke::new(1.0, theme::BORDER_SUBTLE),
                );
            }
            painter.text(
                Pos2::new(cx, rect.min.y + 30.0),
                Align2::LEFT_TOP,
                lbl,
                FontId::monospace(10.5),
                theme::TEXT_MUTED,
            );
            painter.text(
                Pos2::new(cx, rect.max.y - 30.0),
                Align2::LEFT_BOTTOM,
                val,
                FontId::monospace(24.0),
                if *accent {
                    theme::NEON_GREEN
                } else {
                    theme::TEXT_PRIMARY
                },
            );
        }

        ui.add_space(12.0);

        let chart_h = (height - banner_h - 68.0).max(160.0);
        let gens: Vec<u64> = brain.history.iter().map(|m| m.generation).collect();
        let elo_vals: Vec<f32> = brain.history.iter().map(|m| m.elo).collect();
        draw_line_chart(
            ui,
            "LIVE ELO TRAJECTORY (TURBO HEADLESS)",
            "Maximum multi-core CPU throughput across all hardware threads",
            &gens,
            &[SeriesSpec {
                name: "ELO",
                color: theme::NEON_GREEN,
                stroke_width: 2.2,
                values: elo_vals,
            }],
            None,
            None,
            chart_h,
        );
    });
}
