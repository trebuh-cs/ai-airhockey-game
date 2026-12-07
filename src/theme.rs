use egui::{Color32, CornerRadius, FontId, Margin, Rect, Response, Sense, Shadow, Stroke, Ui, Vec2, Visuals};

// Strict Matte Black + Neon Green palette — ZERO GLOW, ZERO SHADOWS, FLAT CRISP SURFACES.
pub const BG_VOID: Color32 = Color32::from_rgb(10, 11, 12);         // #0A0B0C
pub const BG_SURFACE: Color32 = Color32::from_rgb(17, 19, 21);      // #111315
pub const BG_ELEVATED: Color32 = Color32::from_rgb(24, 27, 30);     // #181B1E
pub const BG_RINK: Color32 = Color32::from_rgb(13, 15, 16);         // #0D0F10

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(34, 38, 42);   // #22262A
pub const BORDER_STRONG: Color32 = Color32::from_rgb(52, 58, 64);   // #343A40
pub const RINK_MARKING: Color32 = Color32::from_rgb(33, 38, 41);    // #212629

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(237, 240, 242); // #EDF0F2
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(139, 148, 154);// #8B949A
pub const TEXT_MUTED: Color32 = Color32::from_rgb(86, 95, 102);     // #565F66

pub const NEON_GREEN: Color32 = Color32::from_rgb(57, 255, 20);     // #39FF14 (FLAT, NO GLOW)
pub const NEON_GREEN_MID: Color32 = Color32::from_rgb(36, 168, 16); // #24A810
pub const NEON_GREEN_TINT: Color32 = Color32::from_rgb(15, 28, 15); // #0F1C0F

pub const RIVAL_WHITE: Color32 = Color32::from_rgb(232, 236, 239);  // #E8ECEF
pub const NEGATIVE_RED: Color32 = Color32::from_rgb(229, 72, 77);   // #E5484D
pub const NEGATIVE_RED_TINT: Color32 = Color32::from_rgb(38, 16, 18);
pub const AMBER: Color32 = Color32::from_rgb(229, 166, 36);         // #E5A624

pub fn apply_matte_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_VOID;
    visuals.window_fill = BG_SURFACE;
    visuals.extreme_bg_color = BG_VOID;
    visuals.faint_bg_color = BG_ELEVATED;
    visuals.code_bg_color = BG_ELEVATED;

    // Strictly NO shadows / NO glow anywhere
    visuals.window_shadow = Shadow::NONE;
    visuals.popup_shadow = Shadow::NONE;
    visuals.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.menu_corner_radius = CornerRadius::same(4);

    visuals.selection.bg_fill = NEON_GREEN_TINT;
    visuals.selection.stroke = Stroke::new(1.0, NEON_GREEN);

    visuals.widgets.noninteractive.bg_fill = BG_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(3);

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(3);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(31, 35, 39);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(31, 35, 39);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, NEON_GREEN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(3);

    visuals.widgets.active.bg_fill = NEON_GREEN_TINT;
    visuals.widgets.active.weak_bg_fill = NEON_GREEN_TINT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, NEON_GREEN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, NEON_GREEN);
    visuals.widgets.active.corner_radius = CornerRadius::same(3);

    visuals.widgets.open.bg_fill = BG_ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, NEON_GREEN);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);

    visuals.slider_trailing_fill = true;

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.slider_width = 150.0;
    style.interaction.tooltip_delay = 0.25;
    ctx.set_style(style);
}

/// Crisp flat primary CTA button (solid Neon Green fill, matte black bold text, ZERO GLOW).
pub fn primary_button(ui: &mut Ui, label: &str, size: Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if resp.is_pointer_button_down_on() {
            NEON_GREEN_MID
        } else if resp.hovered() {
            Color32::from_rgb(95, 255, 64)
        } else {
            NEON_GREEN
        };
        ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            label,
            FontId::proportional(13.0),
            BG_VOID,
        );
    }
    resp
}

/// Crisp flat secondary button (matte elevated fill, 1px hairline border, neon green border on hover).
pub fn flat_button(ui: &mut Ui, label: &str, active: bool, size: Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let (fill, stroke_col, text_col) = if active {
            (NEON_GREEN_TINT, NEON_GREEN, NEON_GREEN)
        } else if resp.hovered() {
            (Color32::from_rgb(30, 34, 38), BORDER_STRONG, TEXT_PRIMARY)
        } else {
            (BG_ELEVATED, BORDER_SUBTLE, TEXT_PRIMARY)
        };
        ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, stroke_col),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.5),
            text_col,
        );
    }
    resp
}

/// Flat danger button (matte red tint, crimson border).
pub fn danger_button(ui: &mut Ui, label: &str, size: Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if resp.hovered() {
            Color32::from_rgb(62, 22, 25)
        } else {
            NEGATIVE_RED_TINT
        };
        ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, NEGATIVE_RED),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.0),
            NEGATIVE_RED,
        );
    }
    resp
}

/// Clean segmented tab pill used in top navigation and view mode switchers.
pub fn segmented_option(ui: &mut Ui, label: &str, selected: bool, width: f32, height: f32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    if ui.is_rect_visible(rect) {
        let fill = if selected {
            NEON_GREEN_TINT
        } else if resp.hovered() {
            BG_ELEVATED
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
        if selected {
            // Crisp flat 2px bottom indicator bar — zero glow
            let bar = Rect::from_min_max(
                egui::pos2(rect.min.x + 2.0, rect.max.y - 2.0),
                egui::pos2(rect.max.x - 2.0, rect.max.y),
            );
            ui.painter().rect_filled(bar, CornerRadius::ZERO, NEON_GREEN);
        }
        let text_col = if selected {
            NEON_GREEN
        } else if resp.hovered() {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        };
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            label,
            FontId::proportional(12.0),
            text_col,
        );
    }
    resp
}

/// Matte KPI stat tile with crisp label + big tabular number.
pub fn kpi_card(ui: &mut Ui, label: &str, value: &str, accent: bool, width: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 54.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, CornerRadius::same(3), BG_ELEVATED);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(3),
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            egui::pos2(rect.min.x + 10.0, rect.min.y + 10.0),
            egui::Align2::LEFT_TOP,
            label,
            FontId::proportional(10.0),
            TEXT_MUTED,
        );
        ui.painter().text(
            egui::pos2(rect.min.x + 10.0, rect.max.y - 10.0),
            egui::Align2::LEFT_BOTTOM,
            value,
            FontId::monospace(18.0),
            if accent { NEON_GREEN } else { TEXT_PRIMARY },
        );
    }
}

/// Clean matte card frame helper.
pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(14))
}

/// Compact toggle switch pill (clean matte flat toggle, zero slop).
pub fn toggle_row(ui: &mut Ui, label: &str, value: &mut bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(12.0).color(TEXT_PRIMARY));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 18.0), Sense::click());
            if resp.clicked() {
                *value = !*value;
                changed = true;
            }
            if ui.is_rect_visible(rect) {
                let bg = if *value { NEON_GREEN_TINT } else { BG_VOID };
                let border = if *value { NEON_GREEN } else { BORDER_STRONG };
                ui.painter().rect_filled(rect, CornerRadius::same(9), bg);
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(9),
                    Stroke::new(1.0, border),
                    egui::StrokeKind::Inside,
                );
                let knob_x = if *value {
                    rect.max.x - 9.0
                } else {
                    rect.min.x + 9.0
                };
                let knob_col = if *value { NEON_GREEN } else { TEXT_MUTED };
                ui.painter()
                    .circle_filled(egui::pos2(knob_x, rect.center().y), 5.5, knob_col);
            }
        });
    });
    changed
}
