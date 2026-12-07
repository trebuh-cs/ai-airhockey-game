use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2};

use crate::nn::{BrainFile, GenerationMetrics};
use crate::theme;

pub struct SeriesSpec<'a> {
    pub name: &'a str,
    pub color: Color32,
    pub stroke_width: f32,
    pub values: Vec<f32>,
}

/// Draw a clean, publication-grade matte-black vector line chart with hover crosshair inspector.
pub fn draw_line_chart(
    ui: &mut Ui,
    title: &str,
    subtitle: &str,
    x_labels: &[u64],
    series: &[SeriesSpec<'_>],
    band: Option<(&[f32], &[f32], Color32)>,
    fixed_range: Option<(f32, f32)>,
    height: f32,
) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(title)
                    .size(12.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
            );
            ui.label(
                egui::RichText::new(subtitle)
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                for s in series.iter().rev() {
                    ui.horizontal(|ui| {
                        let (dot_r, _) =
                            ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                        ui.painter()
                            .rect_filled(dot_r, CornerRadius::same(1), s.color);
                        ui.label(
                            egui::RichText::new(s.name)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                    });
                    ui.add_space(6.0);
                }
            });
        });

        ui.add_space(6.0);
        let avail_w = ui.available_width().max(120.0);
        let (outer_rect, response) =
            ui.allocate_exact_size(Vec2::new(avail_w, height), Sense::hover());
        let painter = ui.painter_at(outer_rect);

        painter.rect_filled(outer_rect, CornerRadius::same(2), theme::BG_VOID);
        painter.rect_stroke(
            outer_rect,
            CornerRadius::same(2),
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );

        let pad_left = 48.0;
        let pad_right = 14.0;
        let pad_top = 12.0;
        let pad_bottom = 22.0;
        let plot = Rect::from_min_max(
            Pos2::new(outer_rect.min.x + pad_left, outer_rect.min.y + pad_top),
            Pos2::new(outer_rect.max.x - pad_right, outer_rect.max.y - pad_bottom),
        );

        if x_labels.len() < 2 {
            painter.text(
                plot.center(),
                Align2::CENTER_CENTER,
                "Run training to populate telemetry",
                FontId::proportional(12.0),
                theme::TEXT_MUTED,
            );
            return;
        }

        // Determine Y bounds
        let (mut y_min, mut y_max) = if let Some((lo, hi)) = fixed_range {
            (lo, hi)
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for s in series {
                for &v in &s.values {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            if let Some((b_lo, b_hi, _)) = band {
                for &v in b_lo.iter().chain(b_hi.iter()) {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                (0.0, 1.0)
            } else {
                let span = (hi - lo).max(1e-3);
                (lo - span * 0.08, hi + span * 0.10)
            }
        };
        if (y_max - y_min).abs() < 1e-4 {
            y_min -= 1.0;
            y_max += 1.0;
        }

        let n = x_labels.len();
        let to_pos = |idx: usize, val: f32| -> Pos2 {
            let tx = idx as f32 / (n - 1).max(1) as f32;
            let ty = ((val - y_min) / (y_max - y_min)).clamp(0.0, 1.0);
            Pos2::new(
                plot.min.x + tx * plot.width(),
                plot.max.y - ty * plot.height(),
            )
        };

        // Horizontal subtle gridlines + Y-axis labels
        let y_ticks = 4;
        for t in 0..=y_ticks {
            let frac = t as f32 / y_ticks as f32;
            let y = plot.max.y - frac * plot.height();
            let val = y_min + frac * (y_max - y_min);
            painter.line_segment(
                [Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
                Stroke::new(1.0, Color32::from_rgb(22, 25, 28)),
            );
            painter.text(
                Pos2::new(plot.min.x - 6.0, y),
                Align2::RIGHT_CENTER,
                format_axis_val(val),
                FontId::monospace(9.5),
                theme::TEXT_MUTED,
            );
        }

        // X-axis labels (start, mid, end generation)
        let x_indices = [0, n / 2, n - 1];
        for &xi in &x_indices {
            let x = plot.min.x + (xi as f32 / (n - 1).max(1) as f32) * plot.width();
            painter.text(
                Pos2::new(x, plot.max.y + 6.0),
                Align2::CENTER_TOP,
                format!("G{}", x_labels[xi]),
                FontId::monospace(9.5),
                theme::TEXT_MUTED,
            );
        }

        // Downsample stride so charts remain buttery 144Hz even with 4000 generations
        let max_pts = (plot.width() as usize).clamp(60, 480);
        let step = (n / max_pts).max(1);
        let mut indices: Vec<usize> = (0..n).step_by(step).collect();
        if *indices.last().unwrap_or(&0) != n - 1 {
            indices.push(n - 1);
        }

        // Optional flat translucent min-max band
        if let Some((b_lo, b_hi, col)) = band {
            if b_lo.len() == n && b_hi.len() == n {
                for w in indices.windows(2) {
                    let i0 = w[0];
                    let i1 = w[1];
                    let quad = vec![
                        to_pos(i0, b_hi[i0]),
                        to_pos(i1, b_hi[i1]),
                        to_pos(i1, b_lo[i1]),
                        to_pos(i0, b_lo[i0]),
                    ];
                    painter.add(Shape::convex_polygon(quad, col, Stroke::NONE));
                }
            }
        }

        // Plot series crisp polylines
        for s in series {
            if s.values.len() != n {
                continue;
            }
            let pts: Vec<Pos2> = indices.iter().map(|&i| to_pos(i, s.values[i])).collect();
            painter.add(Shape::line(pts, Stroke::new(s.stroke_width, s.color)));
        }

        // Interactive crosshair & floating matte inspection readout on hover
        if let Some(pointer) = response.hover_pos() {
            if plot.contains(pointer) {
                let frac = ((pointer.x - plot.min.x) / plot.width()).clamp(0.0, 1.0);
                let idx = ((frac * (n - 1) as f32).round() as usize).min(n - 1);
                let cx = plot.min.x + (idx as f32 / (n - 1).max(1) as f32) * plot.width();
                painter.line_segment(
                    [Pos2::new(cx, plot.min.y), Pos2::new(cx, plot.max.y)],
                    Stroke::new(1.0, theme::BORDER_STRONG),
                );
                for s in series {
                    if let Some(&v) = s.values.get(idx) {
                        let pt = to_pos(idx, v);
                        painter.circle_filled(pt, 3.0, s.color);
                    }
                }
                // Crisp tooltip box
                let mut tip_lines = vec![format!("GEN {}", x_labels[idx])];
                for s in series {
                    if let Some(&v) = s.values.get(idx) {
                        tip_lines.push(format!("{}: {:.2}", s.name, v));
                    }
                }
                let tip_text = tip_lines.join("  |  ");
                let tip_pos = if cx > plot.center().x {
                    Pos2::new(plot.min.x + 8.0, plot.min.y + 6.0)
                } else {
                    Pos2::new(plot.max.x - 8.0, plot.min.y + 6.0)
                };
                let align = if cx > plot.center().x {
                    Align2::LEFT_TOP
                } else {
                    Align2::RIGHT_TOP
                };
                let galley = painter.layout_no_wrap(
                    tip_text,
                    FontId::monospace(10.5),
                    theme::TEXT_PRIMARY,
                );
                let bg_rect = align.anchor_size(tip_pos, galley.size() + Vec2::new(12.0, 8.0));
                painter.rect_filled(bg_rect, CornerRadius::same(2), theme::BG_SURFACE);
                painter.rect_stroke(
                    bg_rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, theme::NEON_GREEN),
                    egui::StrokeKind::Inside,
                );
                painter.galley(bg_rect.min + Vec2::new(6.0, 4.0), galley, theme::TEXT_PRIMARY);
            }
        }
    });
}

/// Compact sparkline widget used inside the Train Studio side rail.
pub fn draw_sparkline(ui: &mut Ui, label: &str, values: &[f32], color: Color32, height: f32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(3), theme::BG_VOID);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, theme::BORDER_SUBTLE),
        egui::StrokeKind::Inside,
    );

    let last_str = values
        .last()
        .map(|v| format!("{:.1}", v))
        .unwrap_or_else(|| "—".to_string());
    painter.text(
        Pos2::new(rect.min.x + 8.0, rect.min.y + 6.0),
        Align2::LEFT_TOP,
        label,
        FontId::proportional(10.0),
        theme::TEXT_MUTED,
    );
    painter.text(
        Pos2::new(rect.max.x - 8.0, rect.min.y + 6.0),
        Align2::RIGHT_TOP,
        last_str,
        FontId::monospace(11.0),
        color,
    );

    if values.len() < 2 {
        return;
    }

    let plot = Rect::from_min_max(
        Pos2::new(rect.min.x + 8.0, rect.min.y + 22.0),
        Pos2::new(rect.max.x - 8.0, rect.max.y - 6.0),
    );
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in values {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let span = (hi - lo).max(1.0);
    let n = values.len();
    let step = (n / 120).max(1);
    let mut pts = Vec::new();
    for i in (0..n).step_by(step) {
        let tx = i as f32 / (n - 1) as f32;
        let ty = (values[i] - lo) / span;
        pts.push(Pos2::new(
            plot.min.x + tx * plot.width(),
            plot.max.y - ty * plot.height(),
        ));
    }
    if n > 1 {
        let ty = (values[n - 1] - lo) / span;
        pts.push(Pos2::new(plot.max.x, plot.max.y - ty * plot.height()));
    }
    painter.add(Shape::line(pts, Stroke::new(1.5, color)));
}

/// Full Analytics & Telemetry Tab.
pub fn show_analytics_view(
    ui: &mut Ui,
    active_brain: &BrainFile,
    all_brains: &[BrainFile],
) -> Option<String> {
    let mut switch_to_brain_id = None;
    let history: &[GenerationMetrics] = &active_brain.history;
    let gens: Vec<u64> = history.iter().map(|m| m.generation).collect();

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Top KPI overview strip
            ui.horizontal(|ui| {
                let card_w = ((ui.available_width() - 32.0) / 5.0).max(120.0);
                theme::kpi_card(ui, "GENERATIONS", &format!("{}", active_brain.generation), false, card_w);
                theme::kpi_card(
                    ui,
                    "BENCHMARK ELO",
                    &format!("{:.0}", active_brain.elo),
                    true,
                    card_w,
                );
                theme::kpi_card(
                    ui,
                    "BENCH WIN RATE",
                    &format!("{:.0}%", active_brain.benchmark_win_rate * 100.0),
                    active_brain.benchmark_win_rate >= 0.5,
                    card_w,
                );
                theme::kpi_card(
                    ui,
                    "TOTAL MATCHES",
                    &format_compact_num(active_brain.total_matches),
                    false,
                    card_w,
                );
                theme::kpi_card(
                    ui,
                    "SKILL TIER",
                    active_brain.skill_tier(),
                    active_brain.elo >= 1450.0,
                    card_w,
                );
            });

            ui.add_space(12.0);

            // Row 1: Elo & Benchmark Win Rate + Fitness Distribution
            ui.columns(2, |cols| {
                let elo_vals: Vec<f32> = history.iter().map(|m| m.elo).collect();
                draw_line_chart(
                    &mut cols[0],
                    "ELO RATING PROGRESSION",
                    "Standardized Novice / Club / Pro benchmark",
                    &gens,
                    &[SeriesSpec {
                        name: "ELO",
                        color: theme::NEON_GREEN,
                        stroke_width: 2.0,
                        values: elo_vals,
                    }],
                    None,
                    None,
                    215.0,
                );

                let best_f: Vec<f32> = history.iter().map(|m| m.best_fitness).collect();
                let top10_f: Vec<f32> = history.iter().map(|m| m.top10_fitness).collect();
                let mean_f: Vec<f32> = history.iter().map(|m| m.mean_fitness).collect();
                let min_f: Vec<f32> = history.iter().map(|m| m.min_fitness).collect();
                draw_line_chart(
                    &mut cols[1],
                    "POPULATION FITNESS",
                    "Best, Top-10%, Mean & spread band",
                    &gens,
                    &[
                        SeriesSpec {
                            name: "BEST",
                            color: theme::NEON_GREEN,
                            stroke_width: 2.0,
                            values: best_f.clone(),
                        },
                        SeriesSpec {
                            name: "TOP 10%",
                            color: theme::RIVAL_WHITE,
                            stroke_width: 1.3,
                            values: top10_f,
                        },
                        SeriesSpec {
                            name: "MEAN",
                            color: theme::TEXT_MUTED,
                            stroke_width: 1.1,
                            values: mean_f,
                        },
                    ],
                    Some((
                        &min_f,
                        &best_f,
                        Color32::from_rgba_unmultiplied(57, 255, 20, 18),
                    )),
                    None,
                    215.0,
                );
            });

            ui.add_space(12.0);

            // Row 2: Attack vs Defense (Goals For / Against) + Diversity & Sigma
            ui.columns(2, |cols| {
                let gf: Vec<f32> = history.iter().map(|m| m.avg_goals_for).collect();
                let ga: Vec<f32> = history.iter().map(|m| m.avg_goals_against).collect();
                let saves: Vec<f32> = history.iter().map(|m| m.avg_saves).collect();
                draw_line_chart(
                    &mut cols[0],
                    "SCORING & DEFENSE PER BOUT",
                    "Population mean goals & defensive saves",
                    &gens,
                    &[
                        SeriesSpec {
                            name: "GOALS FOR",
                            color: theme::NEON_GREEN,
                            stroke_width: 1.8,
                            values: gf,
                        },
                        SeriesSpec {
                            name: "CONCEDED",
                            color: theme::NEGATIVE_RED,
                            stroke_width: 1.5,
                            values: ga,
                        },
                        SeriesSpec {
                            name: "SAVES",
                            color: theme::AMBER,
                            stroke_width: 1.3,
                            values: saves,
                        },
                    ],
                    None,
                    None,
                    200.0,
                );

                let div: Vec<f32> = history.iter().map(|m| m.population_diversity).collect();
                let sig: Vec<f32> = history.iter().map(|m| m.mutation_sigma).collect();
                let curr: Vec<f32> = history.iter().map(|m| m.curriculum_level).collect();
                draw_line_chart(
                    &mut cols[1],
                    "EVOLUTION DYNAMICS",
                    "Weight L2 diversity, adaptive sigma & curriculum",
                    &gens,
                    &[
                        SeriesSpec {
                            name: "DIVERSITY",
                            color: theme::RIVAL_WHITE,
                            stroke_width: 1.6,
                            values: div,
                        },
                        SeriesSpec {
                            name: "SIGMA",
                            color: theme::AMBER,
                            stroke_width: 1.5,
                            values: sig,
                        },
                        SeriesSpec {
                            name: "CURRICULUM",
                            color: theme::NEON_GREEN,
                            stroke_width: 1.4,
                            values: curr,
                        },
                    ],
                    None,
                    None,
                    200.0,
                );
            });

            ui.add_space(12.0);

            // Row 3: Saved Brains Elo Leaderboard (clean comparative table)
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("SAVED BRAINS LEADERBOARD")
                            .size(12.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.label(
                        egui::RichText::new("Click any brain to inspect its telemetry & weights")
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );
                });
                ui.add_space(8.0);

                let mut ranked: Vec<&BrainFile> = all_brains.iter().collect();
                ranked.sort_by(|a, b| {
                    b.elo
                        .partial_cmp(&a.elo)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                egui::Grid::new("brain_leaderboard_grid")
                    .num_columns(7)
                    .spacing([18.0, 8.0])
                    .min_col_width(70.0)
                    .show(ui, |ui| {
                        for h in ["RANK", "BRAIN", "ARCH", "GEN", "ELO", "WIN %", "TIER"] {
                            ui.label(
                                egui::RichText::new(h)
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        ui.end_row();

                        for (idx, b) in ranked.iter().enumerate() {
                            let is_active = b.id == active_brain.id;
                            ui.label(
                                egui::RichText::new(format!("#{}", idx + 1))
                                    .monospace()
                                    .color(if idx == 0 {
                                        theme::NEON_GREEN
                                    } else {
                                        theme::TEXT_SECONDARY
                                    }),
                            );
                            if ui
                                .selectable_label(
                                    is_active,
                                    egui::RichText::new(&b.name)
                                        .strong()
                                        .color(if is_active {
                                            theme::NEON_GREEN
                                        } else {
                                            theme::TEXT_PRIMARY
                                        }),
                                )
                                .clicked()
                            {
                                switch_to_brain_id = Some(b.id.clone());
                            }
                            ui.label(
                                egui::RichText::new(b.net.architecture_label())
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.label(
                                egui::RichText::new(format!("{}", b.generation))
                                    .monospace()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(format!("{:.0}", b.elo))
                                    .monospace()
                                    .strong()
                                    .color(theme::NEON_GREEN),
                            );
                            ui.label(
                                egui::RichText::new(format!("{:.0}%", b.benchmark_win_rate * 100.0))
                                    .monospace()
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(b.skill_tier())
                                    .monospace()
                                    .size(10.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.end_row();
                        }
                    });
            });
        });

    switch_to_brain_id
}

fn format_axis_val(v: f32) -> String {
    if v.abs() >= 1000.0 {
        format!("{:.0}", v)
    } else if v.abs() >= 10.0 {
        format!("{:.1}", v)
    } else {
        format!("{:.2}", v)
    }
}

pub fn format_compact_num(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}
