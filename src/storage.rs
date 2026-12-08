use std::fs;
use std::path::PathBuf;

use rand::rngs::SmallRng;
use rand::SeedableRng;

use crate::nn::BrainFile;

pub fn brains_dir() -> PathBuf {
    // Prefer a portable `brains/` folder right next to the executable so the standalone
    // Windows app carries its saved brains cleanly wherever the user puts it.
    let base = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    // When running via `cargo run` inside target/debug or target/release, store in project root
    let dir = if base.ends_with("debug") || base.ends_with("release") {
        std::env::current_dir()
            .unwrap_or(base)
            .join("brains")
    } else {
        base.join("brains")
    };

    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn brain_path(id: &str) -> PathBuf {
    let safe_id: String = id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    brains_dir().join(format!("{}.json", safe_id))
}

pub fn save_brain(brain: &BrainFile) -> Result<PathBuf, String> {
    let path = brain_path(&brain.id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating brains dir: {e}"))?;
    }
    let tmp_path = path.with_extension("json.tmp");
    let json = serde_json::to_string_pretty(brain)
        .map_err(|e| format!("Failed serializing brain: {e}"))?;
    fs::write(&tmp_path, json).map_err(|e| format!("Failed writing brain temp file: {e}"))?;
    // Atomic-ish replace on Windows
    if path.exists() {
        let _ = fs::remove_file(&path);
    }
    fs::rename(&tmp_path, &path).map_err(|e| format!("Failed committing brain file: {e}"))?;
    Ok(path)
}

pub fn delete_brain(id: &str) -> Result<(), String> {
    let path = brain_path(id);
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("Failed deleting brain: {e}"))?;
    }
    Ok(())
}

pub fn load_all_brains() -> Vec<BrainFile> {
    let dir = brains_dir();
    let mut brains = Vec::new();

    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(raw) = fs::read_to_string(&path) {
                    if let Ok(brain) = serde_json::from_str::<BrainFile>(&raw) {
                        brains.push(brain);
                    }
                }
            }
        }
    }

    // Sort newest updated first
    brains.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));

    // Seed two starter brains if directory is empty so user can immediately play, train, or pit AI vs AI
    if brains.is_empty() {
        let mut rng = SmallRng::from_os_rng();
        let b1 = BrainFile::new("VORTEX-DEEP", &[24, 16, 12], &mut rng);
        let b2 = BrainFile::new("SPECTRE-02", &[16, 12], &mut rng);
        let _ = save_brain(&b1);
        let _ = save_brain(&b2);
        brains.push(b1);
        brains.push(b2);
    }

    brains
}

pub fn duplicate_brain(source: &BrainFile, new_name: String) -> BrainFile {
    let mut rng = SmallRng::from_os_rng();
    let mut copy = BrainFile::new(new_name, &[], &mut rng);
    copy.net = source.net.clone();
    copy.generation = source.generation;
    copy.total_matches = source.total_matches;
    copy.elo = source.elo;
    copy.best_fitness = source.best_fitness;
    copy.benchmark_win_rate = source.benchmark_win_rate;
    copy.history = source.history.clone();
    copy.hall_of_fame = source.hall_of_fame.clone();
    copy.touch_updated();
    copy
}
