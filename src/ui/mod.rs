pub mod analytics_view;
pub mod brain_view;
pub mod rink_view;
pub mod train_view;

use std::time::Instant;

use egui::{Align2, CornerRadius, FontId, Key, Margin, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::audio::SoundEngine;
use crate::nn::{BrainFile, INPUT_SIZE};
use crate::physics::{
    AirHockeyEnv, Side, StepEvents, Vec2 as SimVec2, FIXED_DT, OVERDRIVE_SPEED_THRESHOLD,
};
use crate::storage;
use crate::theme;
use crate::trainer::{TrainerConfig, TrainerHandle};
use crate::ui::brain_view::{show_brain_view, BrainInspectorState};
use crate::ui::rink_view::{draw_rink, puck_speed_pct, VisualOptions};
use crate::ui::train_view::{show_train_view, TrainViewState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppTab {
    Play,
    Train,
    Analytics,
    Brain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayMode {
    HumanVsAi,
    AiVsAi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchPreset {
    Compact,
    Standard,
    Deep3L,
    Ultra3L,
    Apex3L,
}

impl ArchPreset {
    fn hidden_layers(self) -> &'static [usize] {
        match self {
            ArchPreset::Compact => &[16, 12],
            ArchPreset::Standard => &[24, 16],
            ArchPreset::Deep3L => &[24, 20, 12],
            ArchPreset::Ultra3L => &[32, 24, 16],
            ArchPreset::Apex3L => &[48, 32, 20],
        }
    }

    fn label(self) -> &'static str {
        match self {
            ArchPreset::Compact => "16×12 COMPACT",
            ArchPreset::Standard => "24×16 STD",
            ArchPreset::Deep3L => "24×20×12 DEEP",
            ArchPreset::Ultra3L => "32×24×16 ULTRA",
            ArchPreset::Apex3L => "48×32×20 TITAN",
        }
    }
}

pub struct AirHockeyApp {
    tab: AppTab,
    brains: Vec<BrainFile>,
    active_brain_idx: usize,
    rival_brain_idx: usize,

    // Play state
    play_mode: PlayMode,
    play_env: AirHockeyEnv,
    play_paused: bool,
    ai_match_speed: usize, // 1, 2, or 4
    last_pointer_world: SimVec2,
    last_rink_xf: Option<(Pos2, f32, Rect)>,
    pending_human_strike: bool,
    visual_opts: VisualOptions,
    show_visuals_popover: bool,
    show_matchup_popover: bool,
    sound: SoundEngine,

    // Training state
    trainer: Option<TrainerHandle>,
    trainer_cfg: TrainerConfig,
    last_synced_version: u64,
    gens_per_sec: f32,
    matches_per_sec: f32,
    current_sigma: f32,
    curriculum_level: f32,
    top_elites_cache: Vec<crate::nn::NeuralNet>,
    train_view: TrainViewState,

    // Brain Inspector state
    brain_inspector: BrainInspectorState,
    last_live_inputs: [f32; INPUT_SIZE],

    // Brain Manager modal state
    show_brain_manager: bool,
    new_brain_name: String,
    new_brain_preset: ArchPreset,
    rename_buffer: String,
    save_flash_sec: f32,
    status_toast: Option<(String, f32)>,

    // Fixed-step accumulator
    last_frame: Instant,
    sim_accum: f32,
}

impl AirHockeyApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let brains = storage::load_all_brains();
        let rival_idx = if brains.len() > 1 { 1 } else { 0 };
        let initial_rename = brains[0].name.clone();
        let initial_elites = vec![brains[0].net.clone()];
        let mut play_env = AirHockeyEnv::new(true);
        play_env.reset_faceoff(None, 0.0, 0.0);

        Self {
            tab: AppTab::Play,
            brains,
            active_brain_idx: 0,
            rival_brain_idx: rival_idx,
            play_mode: PlayMode::HumanVsAi,
            play_env,
            play_paused: false,
            ai_match_speed: 1,
            last_pointer_world: SimVec2::new(-0.62, 0.0),
            last_rink_xf: None,
            pending_human_strike: false,
            visual_opts: VisualOptions::default(),
            show_visuals_popover: false,
            show_matchup_popover: false,
            sound: SoundEngine::new(),
            trainer: None,
            trainer_cfg: TrainerConfig::default(),
            last_synced_version: 0,
            gens_per_sec: 0.0,
            matches_per_sec: 0.0,
            current_sigma: 0.14,
            curriculum_level: 0.25,
            top_elites_cache: initial_elites,
            train_view: TrainViewState::default(),
            brain_inspector: BrainInspectorState::default(),
            last_live_inputs: [0.0; INPUT_SIZE],
            show_brain_manager: false,
            new_brain_name: String::new(),
            new_brain_preset: ArchPreset::Deep3L,
            rename_buffer: initial_rename,
            save_flash_sec: 0.0,
            status_toast: None,
            last_frame: Instant::now(),
            sim_accum: 0.0,
        }
    }

    fn active_brain(&self) -> &BrainFile {
        &self.brains[self.active_brain_idx]
    }

    fn active_brain_mut(&mut self) -> &mut BrainFile {
        &mut self.brains[self.active_brain_idx]
    }

    fn rival_brain(&self) -> &BrainFile {
        let idx = self.rival_brain_idx.min(self.brains.len().saturating_sub(1));
        &self.brains[idx]
    }

    fn is_training_active(&self) -> bool {
        self.trainer.as_ref().map(|t| t.is_running()).unwrap_or(false)
    }

    fn toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), 2.6));
    }

    fn save_active_brain(&mut self) {
        self.sync_trainer_snapshot();
        self.active_brain_mut().touch_updated();
        let brain_clone = self.active_brain().clone();
        match storage::save_brain(&brain_clone) {
            Ok(_) => {
                self.save_flash_sec = 1.8;
                self.toast(format!("Saved \"{}\"", brain_clone.name));
            }
            Err(e) => {
                self.toast(format!("Save error: {e}"));
            }
        }
    }

    fn stop_and_commit_trainer(&mut self) {
        self.sync_trainer_snapshot();
        if let Some(mut t) = self.trainer.take() {
            t.stop();
        }
        self.gens_per_sec = 0.0;
        self.matches_per_sec = 0.0;
        self.active_brain_mut().touch_updated();
        let _ = storage::save_brain(self.active_brain());
    }

    fn toggle_training(&mut self) {
        if let Some(ref trainer) = self.trainer {
            if trainer.is_running() {
                trainer.set_running(false);
                self.sync_trainer_snapshot();
                self.active_brain_mut().touch_updated();
                let _ = storage::save_brain(self.active_brain());
                self.save_flash_sec = 1.2;
            } else {
                trainer.set_running(true);
            }
        } else {
            let brain = self.active_brain().clone();
            let handle = TrainerHandle::start_from_brain(&brain, self.trainer_cfg.clone());
            self.last_synced_version = 0;
            self.trainer = Some(handle);
        }
    }

    fn sync_trainer_snapshot(&mut self) {
        let Some(ref trainer) = self.trainer else {
            return;
        };
        let snap = trainer.snapshot();
        if snap.version == self.last_synced_version {
            return;
        }
        self.last_synced_version = snap.version;
        self.gens_per_sec = snap.gens_per_sec;
        self.matches_per_sec = snap.matches_per_sec;
        self.current_sigma = snap.current_sigma;
        self.curriculum_level = snap.curriculum_level;
        self.top_elites_cache = snap.top_elites;

        if let Some(b) = self.brains.iter_mut().find(|b| b.id == snap.brain_id) {
            b.net = snap.champion;
            b.generation = snap.generation;
            b.total_matches = snap.total_matches;
            b.elo = snap.elo;
            b.best_fitness = snap.best_fitness;
            b.benchmark_win_rate = snap.benchmark_win_rate;
            b.history = snap.history;
            b.hall_of_fame = snap.hall_of_fame;
        }
    }

    fn switch_active_brain(&mut self, new_idx: usize) {
        if new_idx >= self.brains.len() || new_idx == self.active_brain_idx {
            return;
        }
        self.stop_and_commit_trainer();
        self.active_brain_idx = new_idx;
        self.rename_buffer = self.brains[new_idx].name.clone();
        self.top_elites_cache = vec![self.brains[new_idx].net.clone()];
        self.brain_inspector.selected_neuron = None;
        self.toast(format!("Switched to \"{}\"", self.brains[new_idx].name));
    }

    fn create_new_brain(&mut self) {
        let mut rng = SmallRng::from_os_rng();
        let trimmed = self.new_brain_name.trim();
        let name = if trimmed.is_empty() {
            format!("NEURAL-{:02}", self.brains.len() + 1)
        } else {
            trimmed.to_string()
        };
        let brain = BrainFile::new(name.clone(), self.new_brain_preset.hidden_layers(), &mut rng);
        let _ = storage::save_brain(&brain);
        self.stop_and_commit_trainer();
        self.brains.insert(0, brain);
        self.active_brain_idx = 0;
        if self.brains.len() > 1 {
            self.rival_brain_idx = (self.rival_brain_idx + 1).min(self.brains.len() - 1);
        }
        self.rename_buffer = name.clone();
        self.new_brain_name.clear();
        self.top_elites_cache = vec![self.brains[0].net.clone()];
        self.brain_inspector.selected_neuron = None;
        self.toast(format!("Created brain \"{name}\""));
    }

    fn duplicate_brain_at(&mut self, idx: usize) {
        if idx >= self.brains.len() {
            return;
        }
        let src = self.brains[idx].clone();
        let copy_name = format!("{}-COPY", src.name);
        let copy = storage::duplicate_brain(&src, copy_name.clone());
        let _ = storage::save_brain(&copy);
        self.brains.insert(0, copy);
        self.active_brain_idx += 1;
        if self.rival_brain_idx < self.brains.len() - 1 {
            self.rival_brain_idx += 1;
        }
        self.toast(format!("Duplicated as \"{copy_name}\""));
    }

    fn delete_brain_at(&mut self, idx: usize) {
        if self.brains.len() <= 1 || idx >= self.brains.len() {
            return;
        }
        if idx == self.active_brain_idx {
            self.stop_and_commit_trainer();
        }
        let removed = self.brains.remove(idx);
        let _ = storage::delete_brain(&removed.id);
        if self.active_brain_idx >= self.brains.len() {
            self.active_brain_idx = self.brains.len() - 1;
        } else if idx < self.active_brain_idx {
            self.active_brain_idx -= 1;
        }
        if self.rival_brain_idx >= self.brains.len() {
            self.rival_brain_idx = self.brains.len() - 1;
        }
        self.rename_buffer = self.active_brain().name.clone();
        self.toast(format!("Deleted \"{}\"", removed.name));
    }

    fn step_simulations(&mut self, dt: f32) {
        self.sim_accum = (self.sim_accum + dt).min(0.08);
        while self.sim_accum >= FIXED_DT {
            self.sim_accum -= FIXED_DT;

            // Step Play match when on Play tab (or when Brain inspector is watching live!)
            if (self.tab == AppTab::Play || self.tab == AppTab::Brain) && !self.play_paused {
                let steps = if self.tab == AppTab::Play && self.play_mode == PlayMode::AiVsAi {
                    self.ai_match_speed
                } else {
                    1
                };
                for _ in 0..steps {
                    self.step_play_tick();
                }
            }

            // Step Training preview arenas when on Train tab
            if self.tab == AppTab::Train {
                let elites = if self.top_elites_cache.is_empty() {
                    vec![self.active_brain().net.clone()]
                } else {
                    self.top_elites_cache.clone()
                };
                let hof = self.active_brain().hall_of_fame.clone();
                self.train_view
                    .step_previews(&elites, &hof, self.curriculum_level);
                self.last_live_inputs = self.train_view.preview_envs[0].observe(Side::Left);
            }
        }
    }

    fn step_play_tick(&mut self) {
        let active_net = &self.brains[self.active_brain_idx].net;
        let rival_idx = self.rival_brain_idx.min(self.brains.len() - 1);
        let rival_net = &self.brains[rival_idx].net;

        let ev = match self.play_mode {
            PlayMode::HumanVsAi => {
                let click = self.pending_human_strike;
                self.pending_human_strike = false;
                let obs_r = self.play_env.observe(Side::Right);
                let out_r = active_net.forward_fast(&obs_r);
                let (vel_r, strike_r) = AirHockeyEnv::action_to_world_cmd(Side::Right, out_r);
                self.last_live_inputs = obs_r;
                self.play_env
                    .step_human_left(self.last_pointer_world, click, vel_r, strike_r, FIXED_DT)
            }
            PlayMode::AiVsAi => {
                let obs_l = self.play_env.observe(Side::Left);
                let (vel_l, strike_l) =
                    AirHockeyEnv::action_to_world_cmd(Side::Left, active_net.forward_fast(&obs_l));
                let obs_r = self.play_env.observe(Side::Right);
                let (vel_r, strike_r) =
                    AirHockeyEnv::action_to_world_cmd(Side::Right, rival_net.forward_fast(&obs_r));
                self.last_live_inputs = obs_l;
                self.play_env
                    .step(vel_l, strike_l, vel_r, strike_r, FIXED_DT, false)
            }
        };

        if self.tab == AppTab::Play {
            self.trigger_play_audio(&ev);
        }
    }

    fn trigger_play_audio(&self, ev: &StepEvents) {
        if let Some(scorer) = ev.scored_by {
            self.sound.play_goal(scorer == Side::Left);
            return;
        }
        if ev.disabled_player.is_some() {
            self.sound.play_guard_break();
            return;
        }
        if ev.power_strike_by.is_some() {
            self.sound.play_power_strike(
                ev.speed_level,
                ev.power_strike_armed_breaker,
                ev.power_strike_parry,
            );
            return;
        }
        if ev.left_hit_puck || ev.right_hit_puck {
            self.sound.play_paddle_hit(ev.hit_intensity);
        } else if ev.shield_bounce_by.is_some() {
            self.sound.play_shield_bounce(ev.hit_intensity);
        } else if ev.wall_hit {
            self.sound.play_wall_hit(ev.hit_intensity);
        } else if ev.strike_armed_by == Some(Side::Left) && self.play_mode == PlayMode::HumanVsAi {
            self.sound.play_strike_arm();
        }
    }

    fn show_header(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_header")
            .exact_height(50.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Left: Minimal flat brand mark (3px neon green bar + clean type, NO GLOW)
                    let (bar, _) = ui.allocate_exact_size(Vec2::new(3.0, 22.0), Sense::hover());
                    ui.painter()
                        .rect_filled(bar, CornerRadius::ZERO, theme::NEON_GREEN);
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("AIRHOCKEY")
                            .strong()
                            .size(14.5)
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.label(
                        egui::RichText::new("// NEURAL")
                            .monospace()
                            .size(12.0)
                            .color(theme::TEXT_MUTED),
                    );

                    ui.add_space(28.0);

                    // Center-left: Clean 4-tab segmented navigation
                    for (tab, label, w) in [
                        (AppTab::Play, "PLAY", 68.0),
                        (AppTab::Train, "TRAIN", 72.0),
                        (AppTab::Analytics, "ANALYTICS", 96.0),
                        (AppTab::Brain, "BRAIN", 74.0),
                    ] {
                        if theme::segmented_option(ui, label, self.tab == tab, w, 32.0).clicked() {
                            self.tab = tab;
                            self.show_visuals_popover = false;
                            self.show_matchup_popover = false;
                        }
                    }

                    // Right: Single sleek Active Brain Selector Pill
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let brain = self.active_brain();
                        let training = self.is_training_active();
                        let pill_text = format!(
                            "{}  ·  G{}  ·  ELO {:.0}  ▾",
                            brain.name, brain.generation, brain.elo
                        );
                        let galley = ui.painter().layout_no_wrap(
                            pill_text.clone(),
                            FontId::monospace(11.5),
                            theme::TEXT_PRIMARY,
                        );
                        let pill_w = (galley.size().x + 36.0).max(175.0);
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::new(pill_w, 32.0), Sense::click());

                        if ui.is_rect_visible(rect) {
                            let bg = if self.show_brain_manager || resp.hovered() {
                                theme::NEON_GREEN_TINT
                            } else {
                                theme::BG_ELEVATED
                            };
                            let border = if training || self.show_brain_manager || resp.hovered() {
                                theme::NEON_GREEN
                            } else {
                                theme::BORDER_STRONG
                            };
                            ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
                            ui.painter().rect_stroke(
                                rect,
                                CornerRadius::same(3),
                                Stroke::new(1.0, border),
                                egui::StrokeKind::Inside,
                            );
                            // Status dot
                            let dot_col = if training {
                                theme::NEON_GREEN
                            } else {
                                theme::TEXT_MUTED
                            };
                            ui.painter().circle_filled(
                                Pos2::new(rect.min.x + 13.0, rect.center().y),
                                3.5,
                                dot_col,
                            );
                            ui.painter().text(
                                Pos2::new(rect.min.x + 24.0, rect.center().y),
                                Align2::LEFT_CENTER,
                                pill_text,
                                FontId::monospace(11.5),
                                if training {
                                    theme::NEON_GREEN
                                } else {
                                    theme::TEXT_PRIMARY
                                },
                            );
                        }
                        if resp.clicked() {
                            self.show_brain_manager = !self.show_brain_manager;
                            self.rename_buffer = self.active_brain().name.clone();
                        }

                        // Subtle live training indicator badge if training while on another tab
                        if training && self.tab != AppTab::Train {
                            ui.add_space(8.0);
                            if theme::flat_button(
                                ui,
                                &format!("TRAINING {:.0}g/s", self.gens_per_sec),
                                true,
                                Vec2::new(124.0, 28.0),
                            )
                            .clicked()
                            {
                                self.tab = AppTab::Train;
                            }
                        }

                        // Transient toast message
                        if let Some((ref msg, _)) = self.status_toast {
                            ui.add_space(10.0);
                            ui.label(
                                egui::RichText::new(msg)
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::NEON_GREEN),
                            );
                        }
                    });
                });
            });
    }

    fn show_play_tab(&mut self, ui: &mut Ui) {
        // Slim clean match bar
        let mut visuals_btn_rect = Rect::NOTHING;
        let mut matchup_btn_rect = Rect::NOTHING;

        ui.horizontal(|ui| {
            if theme::segmented_option(
                ui,
                "HUMAN vs AI",
                self.play_mode == PlayMode::HumanVsAi,
                104.0,
                28.0,
            )
            .clicked()
            {
                if self.play_mode != PlayMode::HumanVsAi {
                    self.play_mode = PlayMode::HumanVsAi;
                    self.play_env.reset_match();
                }
            }
            if theme::segmented_option(
                ui,
                "AI vs AI",
                self.play_mode == PlayMode::AiVsAi,
                84.0,
                28.0,
            )
            .clicked()
            {
                if self.play_mode != PlayMode::AiVsAi {
                    self.play_mode = PlayMode::AiVsAi;
                    self.play_env.reset_match();
                    // Serve cleanly so AI vs AI jumps straight into action
                    self.play_env.puck.vel = SimVec2::new(0.85, 0.32);
                }
            }

            if self.play_mode == PlayMode::AiVsAi {
                ui.add_space(6.0);
                let resp = theme::flat_button(
                    ui,
                    "MATCHUP ▾",
                    self.show_matchup_popover,
                    Vec2::new(92.0, 28.0),
                );
                matchup_btn_rect = resp.rect;
                if resp.clicked() {
                    self.show_matchup_popover = !self.show_matchup_popover;
                    self.show_visuals_popover = false;
                }

                let spd_lbl = format!("{}×", self.ai_match_speed);
                if theme::flat_button(
                    ui,
                    &spd_lbl,
                    self.ai_match_speed > 1,
                    Vec2::new(40.0, 28.0),
                )
                .clicked()
                {
                    self.ai_match_speed = match self.ai_match_speed {
                        1 => 2,
                        2 => 4,
                        _ => 1,
                    };
                }
            }

            // Centered Scoreboard
            let left_name = match self.play_mode {
                PlayMode::HumanVsAi => "YOU".to_string(),
                PlayMode::AiVsAi => self.active_brain().name.clone(),
            };
            let right_name = match self.play_mode {
                PlayMode::HumanVsAi => self.active_brain().name.clone(),
                PlayMode::AiVsAi => self.rival_brain().name.clone(),
            };

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if theme::flat_button(ui, "RESET", false, Vec2::new(64.0, 28.0)).clicked() {
                    self.play_env.reset_match();
                    if self.play_mode == PlayMode::AiVsAi {
                        self.play_env.puck.vel = SimVec2::new(0.85, 0.28);
                    }
                }

                let pause_lbl = if self.play_paused { "RESUME" } else { "PAUSE" };
                if theme::flat_button(ui, pause_lbl, self.play_paused, Vec2::new(72.0, 28.0))
                    .clicked()
                {
                    self.play_paused = !self.play_paused;
                }

                let v_resp = theme::flat_button(
                    ui,
                    "VISUALS ▾",
                    self.show_visuals_popover,
                    Vec2::new(88.0, 28.0),
                );
                visuals_btn_rect = v_resp.rect;
                if v_resp.clicked() {
                    self.show_visuals_popover = !self.show_visuals_popover;
                    self.show_matchup_popover = false;
                }

                // Inline crisp score readout
                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new(right_name)
                        .monospace()
                        .size(11.5)
                        .color(theme::RIVAL_WHITE),
                );
                ui.label(
                    egui::RichText::new(format!("{}", self.play_env.score_right))
                        .monospace()
                        .strong()
                        .size(20.0)
                        .color(theme::RIVAL_WHITE),
                );
                ui.label(
                    egui::RichText::new("—")
                        .monospace()
                        .size(14.0)
                        .color(theme::TEXT_MUTED),
                );
                ui.label(
                    egui::RichText::new(format!("{}", self.play_env.score_left))
                        .monospace()
                        .strong()
                        .size(20.0)
                        .color(theme::NEON_GREEN),
                );
                ui.label(
                    egui::RichText::new(left_name)
                        .monospace()
                        .size(11.5)
                        .color(theme::NEON_GREEN),
                );
            });
        });

        ui.add_space(8.0);

        // Main large Air Hockey Table
        let footer_h = 24.0;
        let rink_avail = Rect::from_min_size(
            ui.cursor().min,
            Vec2::new(
                ui.available_width().max(320.0),
                (ui.available_height() - footer_h - 6.0).max(240.0),
            ),
        );

        let inspected_net = match self.play_mode {
            PlayMode::HumanVsAi => &self.brains[self.active_brain_idx].net,
            PlayMode::AiVsAi => &self.brains[self.active_brain_idx].net,
        };
        let trace = inspected_net.forward_trace(&self.last_live_inputs);

        let rink_out = draw_rink(
            ui,
            rink_avail,
            &self.play_env,
            &self.visual_opts,
            self.play_mode == PlayMode::HumanVsAi,
            false,
            Some((inspected_net, &trace)),
            None,
        );

        self.last_rink_xf = Some((rink_out.center, rink_out.scale, rink_out.interact_rect));
        if let Some(world_pt) = rink_out.pointer_world {
            self.last_pointer_world = world_pt;
        }

        ui.add_space(4.0);

        // Subtle minimal footer strip
        ui.horizontal(|ui| {
            let hint = match self.play_mode {
                PlayMode::HumanVsAi => {
                    "LMB on hit = +2 Speed  ·  SPD 20+ Click-Hit = Guard-Break Disable  ·  Own Goal Sealed after your touch"
                }
                PlayMode::AiVsAi => {
                    "Autonomous AI vs AI  ·  Alternating touches build speed until goal  ·  SPACE pause  ·  R reset"
                }
            };
            ui.label(egui::RichText::new(hint).size(11.0).color(theme::TEXT_MUTED));
            if self.active_brain().generation == 0 {
                ui.add_space(10.0);
                if theme::flat_button(ui, "TRAIN THIS BRAIN ->", true, Vec2::new(146.0, 22.0))
                    .clicked()
                {
                    self.tab = AppTab::Train;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let spd_pct = (puck_speed_pct(&self.play_env) * 100.0).round() as u32;
                let lvl = self.play_env.speed_level;
                let breaker_tag = if self.play_env.overdrive_armed_by.is_some() {
                    "BREAKER!  ·  "
                } else {
                    ""
                };
                let col = if self.play_env.overdrive_armed_by.is_some() {
                    theme::AMBER
                } else if lvl >= OVERDRIVE_SPEED_THRESHOLD {
                    theme::NEON_GREEN
                } else if lvl >= 10 {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                };
                ui.label(
                    egui::RichText::new(format!(
                        "{breaker_tag}SPD {lvl} ({spd_pct}%)  ·  RALLY {:.1}s",
                        self.play_env.rally_ticks as f32 / 60.0
                    ))
                    .monospace()
                    .size(10.5)
                    .color(col),
                );
            });
        });

        // Clean floating Visuals Popover (only visible when toggled)
        if self.show_visuals_popover {
            let pop_pos = Pos2::new(
                (visuals_btn_rect.max.x - 236.0).max(16.0),
                visuals_btn_rect.max.y + 6.0,
            );
            egui::Area::new(egui::Id::new("visuals_popover"))
                .fixed_pos(pop_pos)
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(214.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("VISUAL OVERLAYS")
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(theme::NEON_GREEN),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    self.show_visuals_popover = false;
                                }
                            });
                        });
                        ui.add_space(6.0);
                        theme::toggle_row(ui, "Puck Trail", &mut self.visual_opts.show_trail);
                        theme::toggle_row(ui, "Impact Sparks & Rings", &mut self.visual_opts.show_fx);
                        theme::toggle_row(
                            ui,
                            "Bank-Shot Raycast",
                            &mut self.visual_opts.show_trajectory,
                        );
                        theme::toggle_row(ui, "Velocity Vector", &mut self.visual_opts.show_vectors);
                        theme::toggle_row(ui, "Puck Heatmap", &mut self.visual_opts.show_heatmap);
                        theme::toggle_row(
                            ui,
                            "AI Intent Vectors",
                            &mut self.visual_opts.show_ai_intent,
                        );
                        theme::toggle_row(
                            ui,
                            "Mini Live Brain HUD",
                            &mut self.visual_opts.show_mini_brain,
                        );
                        theme::toggle_row(ui, "Air-Jet Table Grid", &mut self.visual_opts.show_air_grid);

                        ui.add_space(6.0);
                        ui.separator();
                        ui.add_space(4.0);
                        theme::toggle_row(ui, "Sound Effects", &mut self.sound.enabled);
                        if self.sound.enabled {
                            ui.add(
                                egui::Slider::new(&mut self.sound.volume, 0.0..=1.0)
                                    .fixed_decimals(2)
                                    .text("Vol"),
                            );
                        }
                    });
                });
        }

        // Clean floating AI vs AI Matchup Popover
        if self.show_matchup_popover && self.play_mode == PlayMode::AiVsAi {
            let pop_pos = Pos2::new(matchup_btn_rect.min.x, matchup_btn_rect.max.y + 6.0);
            egui::Area::new(egui::Id::new("matchup_popover"))
                .fixed_pos(pop_pos)
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(290.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("AI vs AI MATCHUP")
                                    .monospace()
                                    .strong()
                                    .size(10.5)
                                    .color(theme::NEON_GREEN),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    self.show_matchup_popover = false;
                                }
                            });
                        });
                        ui.add_space(8.0);

                        ui.label(
                            egui::RichText::new("GREEN (LEFT SIDE)")
                                .monospace()
                                .size(10.0)
                                .color(theme::NEON_GREEN),
                        );
                        let mut switch_left = None;
                        egui::ComboBox::from_id_salt("ai_left_pick")
                            .width(262.0)
                            .selected_text(format!(
                                "{} (ELO {:.0})",
                                self.active_brain().name,
                                self.active_brain().elo
                            ))
                            .show_ui(ui, |ui| {
                                for (i, b) in self.brains.iter().enumerate() {
                                    if ui
                                        .selectable_label(
                                            i == self.active_brain_idx,
                                            format!("{}  ·  G{}  ·  ELO {:.0}", b.name, b.generation, b.elo),
                                        )
                                        .clicked()
                                    {
                                        switch_left = Some(i);
                                    }
                                }
                            });
                        if let Some(i) = switch_left {
                            self.switch_active_brain(i);
                            self.play_env.reset_match();
                            self.play_env.puck.vel = SimVec2::new(0.85, 0.30);
                        }

                        ui.add_space(8.0);
                        ui.label(
                            egui::RichText::new("WHITE (RIGHT SIDE)")
                                .monospace()
                                .size(10.0)
                                .color(theme::RIVAL_WHITE),
                        );
                        egui::ComboBox::from_id_salt("ai_right_pick")
                            .width(262.0)
                            .selected_text(format!(
                                "{} (ELO {:.0})",
                                self.rival_brain().name,
                                self.rival_brain().elo
                            ))
                            .show_ui(ui, |ui| {
                                for (i, b) in self.brains.iter().enumerate() {
                                    if ui
                                        .selectable_label(
                                            i == self.rival_brain_idx,
                                            format!("{}  ·  G{}  ·  ELO {:.0}", b.name, b.generation, b.elo),
                                        )
                                        .clicked()
                                    {
                                        self.rival_brain_idx = i;
                                        self.play_env.reset_match();
                                        self.play_env.puck.vel = SimVec2::new(-0.85, -0.30);
                                    }
                                }
                            });
                    });
                });
        }
    }

    fn show_brain_manager_modal(&mut self, ctx: &egui::Context) {
        if !self.show_brain_manager {
            return;
        }

        let mut open = self.show_brain_manager;
        let mut action_switch: Option<usize> = None;
        let mut action_dup: Option<usize> = None;
        let mut action_del: Option<usize> = None;
        let mut action_pit_vs: Option<usize> = None;
        let mut action_create = false;
        let mut action_rename = false;
        let mut action_save = false;

        egui::Window::new("BRAIN VAULT")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(660.0, 510.0))
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_SURFACE)
                    .stroke(Stroke::new(1.0, theme::NEON_GREEN))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(18)),
            )
            .show(ctx, |ui| {
                // Active Brain Rename & Save strip
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("ACTIVE BRAIN")
                            .monospace()
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut self.rename_buffer)
                            .desired_width(210.0)
                            .font(FontId::monospace(12.5)),
                    );
                    if theme::flat_button(ui, "RENAME", false, Vec2::new(78.0, 26.0)).clicked() {
                        action_rename = true;
                    }
                    if theme::primary_button(ui, "SAVE", Vec2::new(68.0, 26.0)).clicked() {
                        action_save = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{} saved", self.brains.len()))
                                .monospace()
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(12.0);
                ui.separator();
                ui.add_space(10.0);

                // Saved Brains List
                egui::ScrollArea::vertical()
                    .max_height(265.0)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let count = self.brains.len();
                        for (idx, b) in self.brains.iter().enumerate() {
                            let is_active = idx == self.active_brain_idx;
                            egui::Frame::new()
                                .fill(if is_active {
                                    theme::NEON_GREEN_TINT
                                } else {
                                    theme::BG_ELEVATED
                                })
                                .stroke(Stroke::new(
                                    1.0,
                                    if is_active {
                                        theme::NEON_GREEN
                                    } else {
                                        theme::BORDER_SUBTLE
                                    },
                                ))
                                .corner_radius(CornerRadius::same(3))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    egui::RichText::new(&b.name)
                                                        .strong()
                                                        .size(13.0)
                                                        .color(if is_active {
                                                            theme::NEON_GREEN
                                                        } else {
                                                            theme::TEXT_PRIMARY
                                                        }),
                                                );
                                                ui.label(
                                                    egui::RichText::new(b.skill_tier())
                                                        .monospace()
                                                        .size(10.0)
                                                        .color(theme::TEXT_MUTED),
                                                );
                                            });
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "ARCH {}  ·  GEN {}  ·  ELO {:.0}  ·  {} params",
                                                    b.net.architecture_label(),
                                                    b.generation,
                                                    b.elo,
                                                    b.net.total_params()
                                                ))
                                                .monospace()
                                                .size(10.5)
                                                .color(theme::TEXT_SECONDARY),
                                            );
                                        });

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if count > 1
                                                    && theme::danger_button(
                                                        ui,
                                                        "DEL",
                                                        Vec2::new(44.0, 26.0),
                                                    )
                                                    .clicked()
                                                {
                                                    action_del = Some(idx);
                                                }
                                                if theme::flat_button(
                                                    ui,
                                                    "CLONE",
                                                    false,
                                                    Vec2::new(58.0, 26.0),
                                                )
                                                .clicked()
                                                {
                                                    action_dup = Some(idx);
                                                }
                                                if theme::flat_button(
                                                    ui,
                                                    "VS",
                                                    false,
                                                    Vec2::new(40.0, 26.0),
                                                )
                                                .on_hover_text("Pit this brain against the active brain in AI vs AI")
                                                .clicked()
                                                {
                                                    action_pit_vs = Some(idx);
                                                }
                                                if !is_active
                                                    && theme::flat_button(
                                                        ui,
                                                        "LOAD",
                                                        false,
                                                        Vec2::new(56.0, 26.0),
                                                    )
                                                    .clicked()
                                                {
                                                    action_switch = Some(idx);
                                                }
                                            },
                                        );
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(10.0);

                // Create New Brain Section
                ui.label(
                    egui::RichText::new("CREATE NEW BRAIN")
                        .monospace()
                        .strong()
                        .size(11.0)
                        .color(theme::NEON_GREEN),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_brain_name)
                            .hint_text("Brain name (e.g. APEX-03)")
                            .desired_width(210.0)
                            .font(FontId::monospace(12.0)),
                    );
                    if theme::primary_button(ui, "+ CREATE BRAIN", Vec2::new(124.0, 28.0)).clicked()
                    {
                        action_create = true;
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    for preset in [
                        ArchPreset::Compact,
                        ArchPreset::Standard,
                        ArchPreset::Deep3L,
                        ArchPreset::Ultra3L,
                        ArchPreset::Apex3L,
                    ] {
                        if theme::flat_button(
                            ui,
                            preset.label(),
                            self.new_brain_preset == preset,
                            Vec2::new(118.0, 26.0),
                        )
                        .clicked()
                        {
                            self.new_brain_preset = preset;
                        }
                    }
                });

                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Storage: {}",
                        storage::brains_dir().display()
                    ))
                    .monospace()
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
                );
            });

        self.show_brain_manager = open;

        if action_rename {
            let trimmed = self.rename_buffer.trim().to_string();
            if !trimmed.is_empty() {
                self.active_brain_mut().name = trimmed;
                self.save_active_brain();
            }
        }
        if action_save {
            self.save_active_brain();
        }
        if let Some(i) = action_switch {
            self.switch_active_brain(i);
        }
        if let Some(i) = action_dup {
            self.duplicate_brain_at(i);
        }
        if let Some(i) = action_del {
            self.delete_brain_at(i);
        }
        if let Some(i) = action_pit_vs {
            self.rival_brain_idx = i;
            self.play_mode = PlayMode::AiVsAi;
            self.play_env.reset_match();
            self.play_env.puck.vel = SimVec2::new(0.85, 0.30);
            self.tab = AppTab::Play;
            self.show_brain_manager = false;
            self.toast(format!(
                "AI Match: {} vs {}",
                self.active_brain().name,
                self.rival_brain().name
            ));
        }
        if action_create {
            self.create_new_brain();
        }
    }
}

impl eframe::App for AirHockeyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;

        if self.save_flash_sec > 0.0 {
            self.save_flash_sec = (self.save_flash_sec - dt).max(0.0);
        }
        if let Some((_, ref mut t)) = self.status_toast {
            *t -= dt;
            if *t <= 0.0 {
                self.status_toast = None;
            }
        }

        // Keyboard shortcuts (when not typing in a text field)
        if !ctx.wants_keyboard_input() {
            if ctx.input(|i| i.key_pressed(Key::Space)) && self.tab == AppTab::Play {
                self.play_paused = !self.play_paused;
            }
            if ctx.input(|i| i.key_pressed(Key::R)) && self.tab == AppTab::Play {
                self.play_env.reset_match();
                if self.play_mode == PlayMode::AiVsAi {
                    self.play_env.puck.vel = SimVec2::new(0.85, 0.30);
                }
            }
        }

        // Sample latest cursor position & LMB Power-Strike click BEFORE stepping physics
        if self.tab == AppTab::Play
            && self.play_mode == PlayMode::HumanVsAi
            && !self.show_brain_manager
            && !self.show_visuals_popover
        {
            if let Some((center, scale, rect)) = self.last_rink_xf {
                if let Some(pos) = ctx.pointer_latest_pos() {
                    if rect.contains(pos) {
                        self.last_pointer_world =
                            SimVec2::new((pos.x - center.x) / scale, (pos.y - center.y) / scale);
                        if ctx.input(|i| i.pointer.primary_pressed()) {
                            self.pending_human_strike = true;
                        }
                    }
                }
            }
        }

        // Sync background multi-core trainer state
        self.sync_trainer_snapshot();

        // Advance live interactive / preview simulations at fixed 60Hz
        self.step_simulations(dt);

        // Top Navigation Bar
        self.show_header(ctx);

        // Main Workspace
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_VOID)
                    .inner_margin(Margin::same(16)),
            )
            .show(ctx, |ui| match self.tab {
                AppTab::Play => self.show_play_tab(ui),
                AppTab::Train => {
                    let is_training = self.is_training_active();
                    let brain_snap = self.active_brain().clone();
                    let actions = show_train_view(
                        ui,
                        &brain_snap,
                        is_training,
                        self.gens_per_sec,
                        self.matches_per_sec,
                        self.current_sigma,
                        self.curriculum_level,
                        &mut self.trainer_cfg,
                        &self.visual_opts,
                        &mut self.train_view,
                        self.save_flash_sec,
                    );
                    if actions.toggle_training {
                        self.toggle_training();
                    }
                    if actions.save_brain {
                        self.save_active_brain();
                    }
                    if actions.config_changed {
                        if let Some(ref trainer) = self.trainer {
                            trainer.update_config(self.trainer_cfg.clone());
                        }
                    }
                }
                AppTab::Analytics => {
                    let active_clone = self.active_brain().clone();
                    if let Some(target_id) =
                        analytics_view::show_analytics_view(ui, &active_clone, &self.brains)
                    {
                        if let Some(idx) = self.brains.iter().position(|b| b.id == target_id) {
                            self.switch_active_brain(idx);
                        }
                    }
                }
                AppTab::Brain => {
                    let active_clone = self.active_brain().clone();
                    show_brain_view(
                        ui,
                        &active_clone,
                        self.last_live_inputs,
                        &mut self.brain_inspector,
                    );
                }
            });

        // Brain Manager Modal
        self.show_brain_manager_modal(ctx);

        // Smooth repaint cadence
        if self.tab == AppTab::Play
            || self.tab == AppTab::Brain
            || self.tab == AppTab::Train
            || self.is_training_active()
            || self.status_toast.is_some()
        {
            ctx.request_repaint();
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // Auto-save active brain gracefully on app exit so training is never lost
        self.stop_and_commit_trainer();
    }
}
