# AIRHOCKEY // NEURAL

A standalone native Windows 2D Air Hockey application built in Rust (`eframe` / `egui` + `rayon`) where you train neural-network AI brains at **20,000+ simulated matches per second**, save and manage multiple brains, pit them against each other in **AI vs AI** matches, explore deep telemetry graphs, and inspect every single neuron and weight live.

## Highlights

- **Sub-stepped 2D Air Hockey Physics (360 Hz)**: Crisp low-friction air-cushion glide, rounded rink corners, recessed goal pockets with goal-post ricochets, velocity-clamped mallet inertia, and responsive 1:1 mouse control.
- **Blazing-Fast Multi-Core Neuroevolution**: Runs across all CPU threads via `rayon` (~50+ generations/sec, ~20,000+ matches/sec on modern desktops) with adaptive Gaussian mutation, BLX crossover, curriculum sparring, Hall-of-Fame self-play, and a standardized Novice/Club/Pro benchmark for honest Elo tracking.
- **Brain Vault (Save, Create, Switch, Clone, Rename, AI vs AI)**:
  - Portable JSON persistence stored locally in `brains/`.
  - Create brains with multiple architecture presets (`12×8`, `16×12`, `20×16`, `24×12`), clone/branch trained models, switch active brains in one click, and pit any two brains against each other at `1×`, `2×`, or `4×` speed.
- **Clean Matte Black + Neon Green UI (Zero Glow)**:
  - Flat, high-contrast industrial aesthetic with progressive disclosure (visual overlays and hyperparameters tuck cleanly into popovers/drawers instead of cluttering the screen).
- **Rich Visual Overlays**: Toggleable puck trail, flat geometric impact sparks & ripples, predicted bank-shot raycast, velocity vectors, live spatial puck heatmap, AI target intent vectors, and a corner Mini Live Brain HUD.
- **Meaningful Analytics & Graphs**: Interactive crosshair-inspectable plots for Elo progression, Population Fitness (Best / Top 10% / Mean + spread band), Goals Scored vs Conceded & Saves, Evolution Dynamics (Diversity / Sigma / Curriculum), and a Saved Brains Elo Leaderboard.
- **Full-Viewport Interactive Brain Inspector**:
  - **Topology View**: Displays every neuron and every weight connection with live activations (or manual **Input Probe** sliders), thrust vector compass, and click-to-pin synapse inspection.
  - **Weight Matrices**: Pixel-sharp heatmaps for every layer's weight matrix and bias vector with optional numeric overlays and exact hover values.
  - **Distributions**: Weight histograms and per-layer parameter statistics (min, max, mean, std, L2 norm, sparsity).

## Build & Run (Windows)

Requires the Rust toolchain (`rustc` + `cargo`, MSVC target):

```powershell
cargo build --release
.\target\release\ai-airhockey-game.exe
```

Run tests (includes a release-mode multi-core training benchmark):

```powershell
cargo test --release -- --nocapture
```
