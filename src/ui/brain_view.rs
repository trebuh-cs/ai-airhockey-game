use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use crate::nn::{BrainFile, ForwardTrace, INPUT_DESCRIPTIONS, INPUT_LABELS, INPUT_SIZE, OUTPUT_LABELS};
use crate::theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrainSubView {
    Topology,
    Matrices,
    Distributions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrainInputSource {
    Live,
    Probe,
}

#[derive(Clone, Debug)]
pub struct BrainInspectorState {
    pub sub_view: BrainSubView,
    pub input_source: BrainInputSource,
    pub weight_threshold: f32,
    pub modulate_by_signal: bool,
    pub show_matrix_numbers: bool,
    pub selected_neuron: Option<(usize, usize)>, // (layer_idx, neuron_idx)
    pub probe_inputs: [f32; INPUT_SIZE],
    pub dist_layer_filter: Option<usize>,
}

impl Default for BrainInspectorState {
    fn default() -> Self {
        Self {
            sub_view: BrainSubView::Topology,
            input_source: BrainInputSource::Live,
            weight_threshold: 0.0, // Show ALL weights by default!
            modulate_by_signal: false,
            show_matrix_numbers: false,
            selected_neuron: None,
            probe_inputs: [
                -0.25, 0.0, 0.0, 0.0, -0.35, 0.15, -0.55, 0.12, -0.10, 0.15, -0.25, 0.18, 0.22,
                0.75, 0.35, -0.10, 0.50, 0.0, 1.0, 0.0,
            ],
            dist_layer_filter: None,
        }
    }
}

pub fn show_brain_view(
    ui: &mut Ui,
    brain: &BrainFile,
    live_inputs: [f32; INPUT_SIZE],
    state: &mut BrainInspectorState,
) {
    let inputs = match state.input_source {
        BrainInputSource::Live => live_inputs,
        BrainInputSource::Probe => state.probe_inputs,
    };
    let trace = brain.net.forward_trace(&inputs);

    // Slim clean top toolbar inside Brain Inspector
    ui.horizontal(|ui| {
        if theme::segmented_option(
            ui,
            "TOPOLOGY",
            state.sub_view == BrainSubView::Topology,
            92.0,
            28.0,
        )
        .clicked()
        {
            state.sub_view = BrainSubView::Topology;
        }
        if theme::segmented_option(
            ui,
            "WEIGHT MATRICES",
            state.sub_view == BrainSubView::Matrices,
            126.0,
            28.0,
        )
        .clicked()
        {
            state.sub_view = BrainSubView::Matrices;
        }
        if theme::segmented_option(
            ui,
            "DISTRIBUTIONS",
            state.sub_view == BrainSubView::Distributions,
            114.0,
            28.0,
        )
        .clicked()
        {
            state.sub_view = BrainSubView::Distributions;
        }

        ui.add_space(12.0);
        ui.label(
            egui::RichText::new(format!(
                "{}  ·  {} weights  ·  {} biases  ·  {} params",
                brain.net.architecture_label(),
                brain.net.total_weights(),
                brain.net.total_biases(),
                brain.net.total_params()
            ))
            .monospace()
            .size(11.0)
            .color(theme::TEXT_SECONDARY),
        );

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if state.sub_view == BrainSubView::Topology {
                // Input source toggle (Live vs Manual Probe)
                if theme::flat_button(
                    ui,
                    "PROBE",
                    state.input_source == BrainInputSource::Probe,
                    Vec2::new(64.0, 26.0),
                )
                .clicked()
                {
                    state.input_source = BrainInputSource::Probe;
                }
                if theme::flat_button(
                    ui,
                    "LIVE",
                    state.input_source == BrainInputSource::Live,
                    Vec2::new(56.0, 26.0),
                )
                .clicked()
                {
                    state.input_source = BrainInputSource::Live;
                }

                ui.add_space(10.0);
                if theme::flat_button(
                    ui,
                    if state.modulate_by_signal {
                        "SIGNAL FLOW"
                    } else {
                        "RAW WEIGHTS"
                    },
                    state.modulate_by_signal,
                    Vec2::new(102.0, 26.0),
                )
                .clicked()
                {
                    state.modulate_by_signal = !state.modulate_by_signal;
                }

                ui.add_space(10.0);
                ui.add(
                    egui::Slider::new(&mut state.weight_threshold, 0.0..=1.5)
                        .fixed_decimals(2)
                        .show_value(true)
                        .text(""),
                );
                ui.label(
                    egui::RichText::new("MIN |W|")
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
            } else if state.sub_view == BrainSubView::Matrices {
                if theme::flat_button(
                    ui,
                    "SHOW NUMBERS",
                    state.show_matrix_numbers,
                    Vec2::new(112.0, 26.0),
                )
                .clicked()
                {
                    state.show_matrix_numbers = !state.show_matrix_numbers;
                }
            }
        });
    });

    ui.add_space(8.0);

    match state.sub_view {
        BrainSubView::Topology => show_topology_canvas(ui, brain, &trace, state),
        BrainSubView::Matrices => show_weight_matrices(ui, brain, &trace, state),
        BrainSubView::Distributions => show_distributions(ui, brain, state),
    }
}

fn show_topology_canvas(
    ui: &mut Ui,
    brain: &BrainFile,
    trace: &ForwardTrace,
    state: &mut BrainInspectorState,
) {
    let net = &brain.net;
    let sizes = net.layer_sizes();
    let num_layers = sizes.len();

    // Optional clean left Probe Rail when user selects PROBE mode
    let full_avail = ui.available_rect_before_wrap();
    let probe_w = if state.input_source == BrainInputSource::Probe {
        220.0
    } else {
        0.0
    };

    ui.horizontal(|ui| {
        if state.input_source == BrainInputSource::Probe {
            ui.vertical(|ui| {
                ui.set_width(probe_w - 10.0);
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("INPUT PROBE")
                                .size(11.0)
                                .strong()
                                .color(theme::NEON_GREEN),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button(
                                    egui::RichText::new("Zero")
                                        .size(10.0)
                                        .color(theme::TEXT_SECONDARY),
                                )
                                .clicked()
                            {
                                state.probe_inputs = [0.0; INPUT_SIZE];
                            }
                        });
                    });
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .max_height((full_avail.height() - 100.0).max(200.0))
                        .show(ui, |ui| {
                            for i in 0..INPUT_SIZE {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(INPUT_LABELS[i])
                                            .monospace()
                                            .size(10.0)
                                            .color(theme::TEXT_SECONDARY),
                                    )
                                    .on_hover_text(INPUT_DESCRIPTIONS[i]);
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut state.probe_inputs[i],
                                                    -1.5..=1.5,
                                                )
                                                .fixed_decimals(2)
                                                .trailing_fill(true),
                                            );
                                        },
                                    );
                                });
                            }
                        });
                });
            });
            ui.add_space(8.0);
        }

        // Main LARGE interactive topology canvas + bottom inspection bar
        ui.vertical(|ui| {
            let inspector_h = 74.0;
            let canvas_h = (ui.available_height() - inspector_h - 8.0).max(260.0);
            let canvas_w = ui.available_width().max(320.0);

            let (canvas_rect, resp) =
                ui.allocate_exact_size(Vec2::new(canvas_w, canvas_h), Sense::click());
            let painter = ui.painter_at(canvas_rect);

            // Matte obsidian background frame
            painter.rect_filled(canvas_rect, CornerRadius::same(4), theme::BG_SURFACE);
            painter.rect_stroke(
                canvas_rect,
                CornerRadius::same(4),
                Stroke::new(1.0, theme::BORDER_SUBTLE),
                egui::StrokeKind::Inside,
            );

            // Compute neuron positions with generous left/right label margins
            let pad_left = 136.0;
            let pad_right = 158.0;
            let pad_top = 42.0;
            let pad_bottom = 28.0;
            let graph = Rect::from_min_max(
                Pos2::new(canvas_rect.min.x + pad_left, canvas_rect.min.y + pad_top),
                Pos2::new(
                    canvas_rect.max.x - pad_right,
                    canvas_rect.max.y - pad_bottom,
                ),
            );

            let mut positions: Vec<Vec<Pos2>> = Vec::with_capacity(num_layers);
            for (li, &count) in sizes.iter().enumerate() {
                let x = if num_layers <= 1 {
                    graph.center().x
                } else {
                    graph.min.x + (li as f32 / (num_layers - 1) as f32) * graph.width()
                };
                let mut col = Vec::with_capacity(count);
                // Keep smaller layers centered vertically rather than stretched awkwardly to edges
                let span_frac = if count <= 3 {
                    0.34
                } else if count <= 8 {
                    0.76
                } else {
                    1.0
                };
                let used_h = graph.height() * span_frac;
                let top_y = graph.center().y - used_h * 0.5;
                for ni in 0..count {
                    let y = if count == 1 {
                        graph.center().y
                    } else {
                        top_y + (ni as f32 / (count - 1) as f32) * used_h
                    };
                    col.push(Pos2::new(x, y));
                }
                positions.push(col);
            }

            // Detect hovered neuron or click selection (scales smoothly even for deep 48-wide layers)
            let node_r = (graph.height() / (*sizes.iter().max().unwrap_or(&16) as f32 * 2.35))
                .clamp(4.2, 14.0);
            let mut hovered_neuron: Option<(usize, usize)> = None;
            if let Some(ptr) = resp.hover_pos() {
                let hit_r = node_r + 6.0;
                'outer: for (li, col) in positions.iter().enumerate() {
                    for (ni, &p) in col.iter().enumerate() {
                        if ptr.distance(p) <= hit_r {
                            hovered_neuron = Some((li, ni));
                            break 'outer;
                        }
                    }
                }
            }

            if resp.clicked() {
                if let Some(hn) = hovered_neuron {
                    if state.selected_neuron == Some(hn) {
                        state.selected_neuron = None;
                    } else {
                        state.selected_neuron = Some(hn);
                    }
                } else {
                    state.selected_neuron = None;
                }
            }

            let focus_neuron = hovered_neuron.or(state.selected_neuron);

            // Layer column headers
            for (li, &count) in sizes.iter().enumerate() {
                let x = positions[li][0].x;
                let title = if li == 0 {
                    format!("INPUT ({count})")
                } else if li == num_layers - 1 {
                    format!("OUTPUT ({count})")
                } else {
                    format!("HIDDEN {li} ({count})")
                };
                painter.text(
                    Pos2::new(x, canvas_rect.min.y + 18.0),
                    Align2::CENTER_CENTER,
                    title,
                    FontId::monospace(10.5),
                    theme::TEXT_SECONDARY,
                );
            }

            // Find max absolute weight for clean normalized visual scaling
            let max_abs_w = net
                .layers
                .iter()
                .flat_map(|l| l.weights.iter())
                .fold(0.5_f32, |m, &w| m.max(w.abs()));

            // Draw ALL weight connections!
            // Pass 1: Non-focused weights (background)
            // Pass 2: Focused neuron weights (crisp foreground)
            let mut hovered_edge: Option<(usize, usize, usize, f32)> = None;
            let ptr_opt = resp.hover_pos();
            let mut best_edge_dist = 7.0_f32;

            for pass in 0..2 {
                for (li, layer) in net.layers.iter().enumerate() {
                    for o in 0..layer.out_dim {
                        let p_out = positions[li + 1][o];
                        for i in 0..layer.in_dim {
                            let w = layer.weight(o, i);
                            if w.abs() < state.weight_threshold {
                                continue;
                            }
                            let is_incident = match focus_neuron {
                                Some((fl, fn_idx)) => {
                                    (fl == li && fn_idx == i) || (fl == li + 1 && fn_idx == o)
                                }
                                None => false,
                            };

                            if (pass == 0 && is_incident) || (pass == 1 && !is_incident) {
                                continue;
                            }

                            let p_in = positions[li][i];
                            let norm_w = (w.abs() / max_abs_w).clamp(0.0, 1.0);
                            let signal = if state.modulate_by_signal {
                                (w * trace.activations[li][i]).abs().clamp(0.0, 1.2)
                            } else {
                                norm_w
                            };

                            let (alpha, width) = if focus_neuron.is_some() {
                                if is_incident {
                                    ((70.0 + signal * 185.0).min(255.0) as u8, 0.9 + norm_w * 2.6)
                                } else {
                                    ((10.0 + norm_w * 16.0) as u8, 0.55)
                                }
                            } else {
                                ((24.0 + signal * 185.0).min(255.0) as u8, 0.6 + norm_w * 2.2)
                            };

                            let col = weight_color(w, alpha);
                            painter.line_segment([p_in, p_out], Stroke::new(width, col));

                            // Check edge hover only when no neuron is directly hovered
                            if hovered_neuron.is_none() {
                                if let Some(ptr) = ptr_opt {
                                    let d = point_to_segment_dist(ptr, p_in, p_out);
                                    if d < best_edge_dist {
                                        best_edge_dist = d;
                                        hovered_edge = Some((li, i, o, w));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Highlight exact hovered edge with crisp bright line + numeric tag
            if let Some((li, i, o, w)) = hovered_edge {
                let p_in = positions[li][i];
                let p_out = positions[li + 1][o];
                let col = if w >= 0.0 {
                    theme::NEON_GREEN
                } else {
                    theme::NEGATIVE_RED
                };
                painter.line_segment([p_in, p_out], Stroke::new(2.6, col));
                let mid = Pos2::new((p_in.x + p_out.x) * 0.5, (p_in.y + p_out.y) * 0.5);
                let tag = Rect::from_center_size(mid, Vec2::new(66.0, 18.0));
                painter.rect_filled(tag, CornerRadius::same(2), theme::BG_VOID);
                painter.rect_stroke(
                    tag,
                    CornerRadius::same(2),
                    Stroke::new(1.0, col),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    tag.center(),
                    Align2::CENTER_CENTER,
                    format!("{:+.3}", w),
                    FontId::monospace(10.0),
                    col,
                );
            }

            // Draw EVERY neuron with crisp flat activation fill + border
            for (li, col) in positions.iter().enumerate() {
                for (ni, &pos) in col.iter().enumerate() {
                    let act = trace.activations[li][ni];
                    let is_focus = focus_neuron == Some((li, ni));
                    let fill = activation_fill(act);
                    let border_col = if is_focus {
                        theme::NEON_GREEN
                    } else if act.abs() > 0.65 {
                        if act >= 0.0 {
                            theme::NEON_GREEN
                        } else {
                            theme::NEGATIVE_RED
                        }
                    } else {
                        theme::BORDER_STRONG
                    };

                    painter.circle_filled(pos, node_r, fill);
                    painter.circle_stroke(
                        pos,
                        node_r,
                        Stroke::new(if is_focus { 2.2 } else { 1.2 }, border_col),
                    );

                    // Numeric activation inside neuron if radius is roomy enough
                    if node_r >= 10.5 {
                        painter.text(
                            pos,
                            Align2::CENTER_CENTER,
                            format!("{:+.1}", act),
                            FontId::monospace(8.5),
                            if act > 0.55 {
                                theme::BG_VOID
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        );
                    }

                    // Input labels on left
                    if li == 0 {
                        let label_col = if is_focus {
                            theme::NEON_GREEN
                        } else {
                            theme::TEXT_SECONDARY
                        };
                        let name = INPUT_LABELS.get(ni).copied().unwrap_or("IN");
                        painter.text(
                            Pos2::new(pos.x - node_r - 8.0, pos.y),
                            Align2::RIGHT_CENTER,
                            format!("{name}  {:+.2}", act),
                            FontId::monospace(10.0),
                            label_col,
                        );
                    }

                    // Output labels on right
                    if li == num_layers - 1 {
                        let label_col = if is_focus {
                            theme::NEON_GREEN
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        let name = OUTPUT_LABELS.get(ni).copied().unwrap_or("OUT");
                        painter.text(
                            Pos2::new(pos.x + node_r + 10.0, pos.y),
                            Align2::LEFT_CENTER,
                            format!("{name}  {:+.2}", act),
                            FontId::monospace(11.0),
                            label_col,
                        );
                    }
                }
            }

            // Crisp Thrust Vector Compass below Output nodes
            if let Some(out_acts) = trace.activations.last() {
                if out_acts.len() >= 2 {
                    let compass_center = Pos2::new(
                        canvas_rect.max.x - 74.0,
                        canvas_rect.max.y - 68.0,
                    );
                    let r = 34.0;
                    painter.circle_filled(compass_center, r, theme::BG_VOID);
                    painter.circle_stroke(
                        compass_center,
                        r,
                        Stroke::new(1.0, theme::BORDER_STRONG),
                    );
                    painter.line_segment(
                        [
                            Pos2::new(compass_center.x - r, compass_center.y),
                            Pos2::new(compass_center.x + r, compass_center.y),
                        ],
                        Stroke::new(1.0, theme::BORDER_SUBTLE),
                    );
                    painter.line_segment(
                        [
                            Pos2::new(compass_center.x, compass_center.y - r),
                            Pos2::new(compass_center.x, compass_center.y + r),
                        ],
                        Stroke::new(1.0, theme::BORDER_SUBTLE),
                    );
                    let tip = Pos2::new(
                        compass_center.x + out_acts[0].clamp(-1.0, 1.0) * (r - 4.0),
                        compass_center.y + out_acts[1].clamp(-1.0, 1.0) * (r - 4.0),
                    );
                    painter.line_segment(
                        [compass_center, tip],
                        Stroke::new(2.2, theme::NEON_GREEN),
                    );
                    painter.circle_filled(tip, 3.5, theme::NEON_GREEN);
                    painter.text(
                        Pos2::new(compass_center.x, compass_center.y - r - 10.0),
                        Align2::CENTER_CENTER,
                        "THRUST",
                        FontId::monospace(9.5),
                        theme::TEXT_MUTED,
                    );
                }
            }

            // Legend corner (flat, minimal)
            painter.text(
                Pos2::new(canvas_rect.min.x + 12.0, canvas_rect.max.y - 12.0),
                Align2::LEFT_BOTTOM,
                "GREEN = +WEIGHT   ·   RED = -WEIGHT   ·   CLICK ANY NEURON TO PIN & INSPECT ALL SYNAPSES",
                FontId::monospace(9.5),
                theme::TEXT_MUTED,
            );

            ui.add_space(8.0);

            // Clean Bottom Synapse Inspector Bar
            theme::card_frame().show(ui, |ui| {
                ui.set_min_height(inspector_h - 28.0);
                if let Some((li, ni)) = focus_neuron {
                    let act = trace.activations[li][ni];
                    let layer_name = if li == 0 {
                        let lbl = INPUT_LABELS.get(ni).copied().unwrap_or("IN");
                        format!("INPUT [{}] · {}", ni, lbl)
                    } else if li == num_layers - 1 {
                        let lbl = OUTPUT_LABELS.get(ni).copied().unwrap_or("OUT");
                        format!("OUTPUT [{}] · {}", ni, lbl)
                    } else {
                        format!("HIDDEN {li} · NEURON {ni}")
                    };
                    let bias_str = if li > 0 {
                        format!(
                            "BIAS: {:+.4}   ·   PRE-ACT z: {:+.4}",
                            net.layers[li - 1].biases[ni],
                            trace.pre_activations[li - 1][ni]
                        )
                    } else {
                        INPUT_DESCRIPTIONS.get(ni).copied().unwrap_or("").to_string()
                    };

                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(layer_name)
                                .monospace()
                                .strong()
                                .size(12.0)
                                .color(theme::NEON_GREEN),
                        );
                        ui.label(
                            egui::RichText::new(format!("ACT: {:+.4}   ·   {}", act, bias_str))
                                .monospace()
                                .size(11.0)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });

                    // Show exact incoming weights list cleanly
                    if li > 0 {
                        let layer = &net.layers[li - 1];
                        egui::ScrollArea::horizontal().show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("IN WEIGHTS:")
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TEXT_MUTED),
                                );
                                for i in 0..layer.in_dim {
                                    let w = layer.weight(ni, i);
                                    let col = if w >= 0.0 {
                                        theme::NEON_GREEN
                                    } else {
                                        theme::NEGATIVE_RED
                                    };
                                    let prefix = if li == 1 {
                                        INPUT_LABELS.get(i).copied().unwrap_or("IN").to_string()
                                    } else {
                                        format!("N{i}")
                                    };
                                    ui.label(
                                        egui::RichText::new(format!("{prefix}:{w:+.3}"))
                                            .monospace()
                                            .size(10.0)
                                            .color(col),
                                    );
                                }
                            });
                        });
                    }
                } else if let Some((li, i, o, w)) = hovered_edge {
                    let src = if li == 0 {
                        INPUT_LABELS.get(i).copied().unwrap_or("IN").to_string()
                    } else {
                        format!("H{li}[{i}]")
                    };
                    let dst = if li == net.layers.len() - 1 {
                        OUTPUT_LABELS.get(o).copied().unwrap_or("OUT").to_string()
                    } else {
                        format!("H{}[{o}]", li + 1)
                    };
                    let signal = w * trace.activations[li][i];
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("SYNAPSE  {src} -> {dst}"))
                                .monospace()
                                .strong()
                                .size(12.0)
                                .color(theme::NEON_GREEN),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "WEIGHT: {:+.5}   ·   SOURCE ACT: {:+.4}   ·   SIGNAL (W·x): {:+.5}",
                                w, trace.activations[li][i], signal
                            ))
                            .monospace()
                            .size(11.0)
                            .color(theme::TEXT_PRIMARY),
                        );
                    });
                } else {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("INSPECTOR READY")
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.label(
                            egui::RichText::new(
                                "Hover any weight edge or click any neuron to pin and inspect every individual weight, bias, and live activation.",
                            )
                            .size(11.5)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                }
            });
        });
    });
}

fn show_weight_matrices(
    ui: &mut Ui,
    brain: &BrainFile,
    _trace: &ForwardTrace,
    state: &BrainInspectorState,
) {
    let net = &brain.net;
    let max_abs = net
        .layers
        .iter()
        .flat_map(|l| l.weights.iter().chain(l.biases.iter()))
        .fold(0.5_f32, |m, &w| m.max(w.abs()));

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (li, layer) in net.layers.iter().enumerate() {
                let stats = net.layer_stats(li);
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "LAYER {} WEIGHT MATRIX  [{} × {}]  + BIAS [{}]",
                                li + 1,
                                layer.out_dim,
                                layer.in_dim,
                                layer.out_dim
                            ))
                            .monospace()
                            .strong()
                            .size(12.0)
                            .color(theme::NEON_GREEN),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "MIN {:+.2}  ·  MAX {:+.2}  ·  STD {:.3}  ·  L2 {:.2}",
                                    stats.min, stats.max, stats.std, stats.l2_norm
                                ))
                                .monospace()
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                            );
                        });
                    });

                    ui.add_space(8.0);

                    let avail_w = ui.available_width().max(300.0);
                    let cols_total = layer.in_dim + 2; // weights + spacer + bias col
                    let label_left = 54.0;
                    let top_header = if li == 0 { 22.0 } else { 16.0 };
                    let cell_w = ((avail_w - label_left - 12.0) / cols_total as f32).clamp(16.0, 56.0);
                    let cell_h = (cell_w * 0.62).clamp(15.0, 30.0);
                    let total_h = top_header + layer.out_dim as f32 * cell_h + 6.0;

                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(avail_w, total_h), Sense::hover());
                    let painter = ui.painter_at(rect);

                    // Column headers
                    for c in 0..layer.in_dim {
                        let x = rect.min.x + label_left + c as f32 * cell_w + cell_w * 0.5;
                        let lbl = if li == 0 {
                            INPUT_LABELS
                                .get(c)
                                .and_then(|s| s.split_whitespace().next())
                                .unwrap_or("")
                        } else {
                            ""
                        };
                        let text = if li == 0 {
                            let full = INPUT_LABELS.get(c).copied().unwrap_or("");
                            if cell_w >= 42.0 {
                                full.to_string()
                            } else {
                                lbl.chars().take(4).collect()
                            }
                        } else {
                            format!("{c}")
                        };
                        painter.text(
                            Pos2::new(x, rect.min.y + top_header * 0.5),
                            Align2::CENTER_CENTER,
                            text,
                            FontId::monospace(8.5),
                            theme::TEXT_MUTED,
                        );
                    }
                    let bias_x = rect.min.x + label_left + (layer.in_dim as f32 + 0.6) * cell_w;
                    painter.text(
                        Pos2::new(bias_x + cell_w * 0.5, rect.min.y + top_header * 0.5),
                        Align2::CENTER_CENTER,
                        "BIAS",
                        FontId::monospace(8.5),
                        theme::AMBER,
                    );

                    let mut hovered_info: Option<String> = None;
                    let ptr = resp.hover_pos();

                    for r in 0..layer.out_dim {
                        let y = rect.min.y + top_header + r as f32 * cell_h;
                        let row_lbl = if li == net.layers.len() - 1 {
                            OUTPUT_LABELS.get(r).copied().unwrap_or("OUT").to_string()
                        } else {
                            format!("H{}[{r}]", li + 1)
                        };
                        painter.text(
                            Pos2::new(rect.min.x + label_left - 8.0, y + cell_h * 0.5),
                            Align2::RIGHT_CENTER,
                            row_lbl.clone(),
                            FontId::monospace(9.5),
                            theme::TEXT_SECONDARY,
                        );

                        for c in 0..layer.in_dim {
                            let w = layer.weight(r, c);
                            let x = rect.min.x + label_left + c as f32 * cell_w;
                            let cell = Rect::from_min_size(
                                Pos2::new(x, y),
                                Vec2::new(cell_w - 1.5, cell_h - 1.5),
                            );
                            let col = matrix_cell_color(w, max_abs);
                            painter.rect_filled(cell, CornerRadius::same(1), col);

                            let is_hov = ptr.map(|p| cell.contains(p)).unwrap_or(false);
                            if is_hov {
                                painter.rect_stroke(
                                    cell,
                                    CornerRadius::same(1),
                                    Stroke::new(1.5, theme::TEXT_PRIMARY),
                                    egui::StrokeKind::Inside,
                                );
                                let src = if li == 0 {
                                    INPUT_LABELS.get(c).copied().unwrap_or("IN").to_string()
                                } else {
                                    format!("H{li}[{c}]")
                                };
                                hovered_info = Some(format!(
                                    "W[{row_lbl} <- {src}] = {:+.5}",
                                    w
                                ));
                            }

                            if state.show_matrix_numbers && cell_w >= 34.0 && cell_h >= 16.0 {
                                let tcol = if w.abs() / max_abs > 0.65 && w > 0.0 {
                                    theme::BG_VOID
                                } else {
                                    theme::TEXT_PRIMARY
                                };
                                painter.text(
                                    cell.center(),
                                    Align2::CENTER_CENTER,
                                    format!("{:+.2}", w),
                                    FontId::monospace(8.5),
                                    tcol,
                                );
                            }
                        }

                        // Bias cell
                        let b = layer.biases[r];
                        let b_cell = Rect::from_min_size(
                            Pos2::new(bias_x, y),
                            Vec2::new(cell_w - 1.5, cell_h - 1.5),
                        );
                        painter.rect_filled(b_cell, CornerRadius::same(1), matrix_cell_color(b, max_abs));
                        if ptr.map(|p| b_cell.contains(p)).unwrap_or(false) {
                            painter.rect_stroke(
                                b_cell,
                                CornerRadius::same(1),
                                Stroke::new(1.5, theme::AMBER),
                                egui::StrokeKind::Inside,
                            );
                            hovered_info = Some(format!("BIAS[{row_lbl}] = {:+.5}", b));
                        }
                        if state.show_matrix_numbers && cell_w >= 34.0 && cell_h >= 16.0 {
                            painter.text(
                                b_cell.center(),
                                Align2::CENTER_CENTER,
                                format!("{:+.2}", b),
                                FontId::monospace(8.5),
                                theme::TEXT_PRIMARY,
                            );
                        }
                    }

                    if let Some(info) = hovered_info {
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new(info)
                                .monospace()
                                .size(11.5)
                                .color(theme::NEON_GREEN),
                        );
                    }
                });
                ui.add_space(10.0);
            }
        });
}

fn show_distributions(ui: &mut Ui, brain: &BrainFile, state: &mut BrainInspectorState) {
    let net = &brain.net;
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Layer filter pills
            ui.horizontal(|ui| {
                if theme::flat_button(
                    ui,
                    "ALL LAYERS",
                    state.dist_layer_filter.is_none(),
                    Vec2::new(92.0, 26.0),
                )
                .clicked()
                {
                    state.dist_layer_filter = None;
                }
                for li in 0..net.layers.len() {
                    if theme::flat_button(
                        ui,
                        &format!("LAYER {}", li + 1),
                        state.dist_layer_filter == Some(li),
                        Vec2::new(76.0, 26.0),
                    )
                    .clicked()
                    {
                        state.dist_layer_filter = Some(li);
                    }
                }
            });

            ui.add_space(10.0);

            // Weight Histogram Card
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    egui::RichText::new("WEIGHT VALUE HISTOGRAM  [-3.0 .. +3.0]")
                        .monospace()
                        .strong()
                        .size(12.0)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(8.0);
                let bins = 40;
                let bound = 3.0_f32;
                let counts = net.weight_histogram(state.dist_layer_filter, bins, bound);
                let max_c = counts.iter().copied().max().unwrap_or(1).max(1) as f32;

                let avail_w = ui.available_width().max(260.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 220.0), Sense::hover());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, CornerRadius::same(2), theme::BG_VOID);
                painter.rect_stroke(
                    rect,
                    CornerRadius::same(2),
                    Stroke::new(1.0, theme::BORDER_SUBTLE),
                    egui::StrokeKind::Inside,
                );

                let plot = rect.shrink2(Vec2::new(18.0, 22.0));
                let bar_w = plot.width() / bins as f32;
                let zero_x = plot.center().x;
                painter.line_segment(
                    [Pos2::new(zero_x, plot.min.y), Pos2::new(zero_x, plot.max.y)],
                    Stroke::new(1.0, theme::BORDER_STRONG),
                );

                for (bi, &c) in counts.iter().enumerate() {
                    let h = (c as f32 / max_c) * plot.height();
                    let x = plot.min.x + bi as f32 * bar_w;
                    let bar = Rect::from_min_max(
                        Pos2::new(x + 1.0, plot.max.y - h),
                        Pos2::new(x + bar_w - 1.0, plot.max.y),
                    );
                    let col = if bi >= bins / 2 {
                        theme::NEON_GREEN
                    } else {
                        theme::NEGATIVE_RED
                    };
                    painter.rect_filled(bar, CornerRadius::ZERO, col);
                }

                for (frac, lbl) in [(0.0, "-3.0"), (0.25, "-1.5"), (0.5, "0.0"), (0.75, "+1.5"), (1.0, "+3.0")] {
                    let x = plot.min.x + frac * plot.width();
                    painter.text(
                        Pos2::new(x, rect.max.y - 6.0),
                        Align2::CENTER_BOTTOM,
                        lbl,
                        FontId::monospace(9.5),
                        theme::TEXT_MUTED,
                    );
                }
            });

            ui.add_space(12.0);

            // Per-layer Statistics Table
            theme::card_frame().show(ui, |ui| {
                ui.label(
                    egui::RichText::new("LAYER PARAMETER SUMMARY")
                        .monospace()
                        .strong()
                        .size(12.0)
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(8.0);
                egui::Grid::new("layer_stats_grid")
                    .num_columns(9)
                    .spacing([18.0, 8.0])
                    .show(ui, |ui| {
                        for h in [
                            "LAYER", "SHAPE", "WEIGHTS", "BIASES", "MIN", "MAX", "MEAN", "STD",
                            "SPARSITY",
                        ] {
                            ui.label(
                                egui::RichText::new(h)
                                    .size(10.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                        ui.end_row();

                        for (li, layer) in net.layers.iter().enumerate() {
                            let s = net.layer_stats(li);
                            ui.label(
                                egui::RichText::new(format!("L{}", li + 1))
                                    .monospace()
                                    .color(theme::NEON_GREEN),
                            );
                            ui.label(
                                egui::RichText::new(format!("{} -> {}", layer.in_dim, layer.out_dim))
                                    .monospace(),
                            );
                            ui.label(egui::RichText::new(format!("{}", s.weight_count)).monospace());
                            ui.label(egui::RichText::new(format!("{}", s.bias_count)).monospace());
                            ui.label(egui::RichText::new(format!("{:+.3}", s.min)).monospace());
                            ui.label(egui::RichText::new(format!("{:+.3}", s.max)).monospace());
                            ui.label(egui::RichText::new(format!("{:+.3}", s.mean)).monospace());
                            ui.label(egui::RichText::new(format!("{:.3}", s.std)).monospace());
                            ui.label(
                                egui::RichText::new(format!("{:.1}%", s.near_zero_frac * 100.0))
                                    .monospace()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            ui.end_row();
                        }
                    });
            });
        });
}

#[inline]
fn weight_color(w: f32, alpha: u8) -> Color32 {
    if w >= 0.0 {
        Color32::from_rgba_unmultiplied(57, 255, 20, alpha)
    } else {
        Color32::from_rgba_unmultiplied(229, 72, 77, alpha)
    }
}

#[inline]
fn matrix_cell_color(w: f32, max_abs: f32) -> Color32 {
    let t = (w.abs() / max_abs).clamp(0.0, 1.0);
    if w >= 0.0 {
        Color32::from_rgb(
            (18.0 + t * 39.0) as u8,
            (20.0 + t * 235.0) as u8,
            (22.0 - t * 2.0).max(0.0) as u8,
        )
    } else {
        Color32::from_rgb(
            (20.0 + t * 209.0) as u8,
            (20.0 + t * 52.0) as u8,
            (22.0 + t * 55.0) as u8,
        )
    }
}

#[inline]
fn activation_fill(a: f32) -> Color32 {
    let t = a.abs().clamp(0.0, 1.0);
    if a >= 0.0 {
        Color32::from_rgb(
            (18.0 + t * 39.0) as u8,
            (21.0 + t * 234.0) as u8,
            (23.0 - t * 3.0).max(0.0) as u8,
        )
    } else {
        Color32::from_rgb(
            (20.0 + t * 209.0) as u8,
            (21.0 + t * 51.0) as u8,
            (23.0 + t * 54.0) as u8,
        )
    }
}

fn point_to_segment_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq();
    if len2 < 1e-4 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance(proj)
}
