# AIRHOCKEY // NEURAL

A standalone native Windows 2D Air Hockey application built in Rust (`eframe` / `egui` + `rayon` + `rodio`) featuring an escalating rally-speed & Overdrive Guard-Break combat loop, procedural synthesized SFX, multi-core AdamW OpenAI-ES neural network training, live analytics graphs, and a full-viewport interactive neural weight inspector.

## Game Mechanics

- **Expanded Rink & Readable Base Speed**: Larger tactical playing surface (`2.48 × 1.40` sim units) with a deliberate base puck speed (`1.78`) and zero-lag 1:1 human cursor tracking (with collision impact capped strictly to the AI's max paddle power).
- **Alternating-Touch Rally Speedup**: Every alternating touch between players increases the rally speed level (`SPD +1`). **Wall bounces never reset the speed** — only scoring a goal resets the rally back to `SPD 0`.
- **Perfect Click-Hit (`LMB` on Contact)**:
  - Clicking Left Mouse Button right on puck contact triggers a **Power Strike** with heavy kinetic **hit-stop freeze frames** (`7–13` frames) and **doubles the extra speed-up (`SPD +2`)**.
  - **Overdrive Guard-Break (`SPD 20+`)**: Landing a Click-Hit at `SPD 20+` arms an **Overdrive Breaker**. If the opponent fails to counter with their own Click-Hit Parry, their paddle is **DISABLED for 2.6 seconds** (puck phases straight through it!). Landing the counter Click-Hit triggers a **Clash Parry**, escalating speed further and flipping the Breaker right back!
- **Own-Goal Shield Wall**: Whenever the last player to touch the puck is the owner of a goal, that goal mouth seals into a solid wall — preventing accidental own-goals and opening up creative back-wall bank plays.

## AI Architecture & Training

- **20 Tactical Canonical Inputs → 3 Outputs (`VEL X`, `VEL Y`, `STRIKE`)**:
  - Includes bounce-aware predicted wall intercepts (`INTCPT Y`, `GOAL Y`), contact urgency (`ETA HIT`), rally speed level (`SPD LVL`), incoming Breaker alert (`BREAKER`), cooldown readiness, and disabled-player state.
  - Fast Padé `fast_tanh` zero-allocation forward pass supporting deep 3-layer networks up to 128 neurons wide:
    - `16×12 COMPACT` (~580p) · `24×16 STD` (~955p) · `24×20×12 DEEP` (~1,295p) · `32×24×16 ULTRA` (~1,915p) · `48×32×20 TITAN` (~3,300p).
- **Multi-Core AdamW OpenAI-ES + Common Random Numbers**:
  - Evaluates antithetic pairs in parallel across all CPU cores via `rayon` on an 8-scenario curriculum (open-corner sniping, corner defense, steep wall banks, center face-offs, high-speed Click-Hit drills, lethal `SPD 20+` Breaker Parry survival, Disabled-Enemy Punish drills, and Hall-of-Fame self-play).
  - Three training presets: `RAPID`, `BALANCED`, and `PRO DEEP`.
- **Procedural Audio (`rodio`)**: Tactile mallet clacks, rail tocks, own-goal shield pings, speed-escalating kinetic Power-Strike booms, Guard-Break shatter sweeps, and goal chimes — zero external audio files.
- **Clean Matte Black + Neon Green UI (Zero Glow)**: Decluttered 4-tab layout (`PLAY`, `TRAIN`, `ANALYTICS`, `BRAIN`), Brain Vault modal (create, save, switch, clone, rename, **AI vs AI** matches), toggleable visual overlays, crosshair-inspectable telemetry charts, and a full-viewport interactive Brain Inspector showing every neuron and weight.

## Build & Run (Windows)

Requires the Rust toolchain (`rustc` + `cargo`, MSVC target):

```powershell
cargo build --release
.\target\release\ai-airhockey-game.exe
```

Run tests & deep-brain benchmark:

```powershell
cargo test --release -- --nocapture
```
