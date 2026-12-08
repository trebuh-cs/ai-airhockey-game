#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod nn;
mod physics;
mod storage;
mod theme;
mod trainer;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let icon = build_app_icon();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("AIRHOCKEY // NEURAL")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([1020.0, 640.0])
            .with_icon(icon),
        ..Default::default()
    };

    eframe::run_native(
        "AIRHOCKEY // NEURAL",
        native_options,
        Box::new(|cc| {
            theme::apply_matte_theme(&cc.egui_ctx);
            Ok(Box::new(ui::AirHockeyApp::new(cc)))
        }),
    )
}

/// Generate a crisp 32x32 flat matte-black & neon-green geometric app icon (zero glow).
fn build_app_icon() -> egui::IconData {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let idx = (y * size + x) * 4;
            let dx = x as f32 - 15.5;
            let dy = y as f32 - 15.5;
            let r = (dx * dx + dy * dy).sqrt();
            let is_border = x == 0 || y == 0 || x == size - 1 || y == size - 1;

            let (cr, cg, cb) = if is_border {
                (42, 48, 52)
            } else if (r - 10.5).abs() < 1.8 {
                // Crisp flat neon green mallet ring
                (57, 255, 20)
            } else if r < 3.4 {
                // Center grip dot
                (57, 255, 20)
            } else {
                // Matte obsidian
                (10, 11, 12)
            };
            rgba[idx] = cr;
            rgba[idx + 1] = cg;
            rgba[idx + 2] = cb;
            rgba[idx + 3] = 255;
        }
    }
    egui::IconData {
        rgba,
        width: size as u32,
        height: size as u32,
    }
}
