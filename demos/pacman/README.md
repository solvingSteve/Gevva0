# Gevva0 Autonomous Arcade Pac-Man

An autonomous arcade Pac-Man showcase driven by the **Gevva0 Calibrated Decision Gateway** powered by local **Gemma 4 26B-A4B MoE (QAT Q4_K_XL)** via `llama.cpp` CUDA.
---

## Quickstart

Run with `uv` from the repository root:

```powershell
# 1. Run with live Gemma 4 26B-A4B Decision Engine on GPU
uv run python demos/pacman/run.py

# 2. Run in Simulated Mode (No GPU required, instant review)
uv run python demos/pacman/run.py --simulate

# 3. Headless Benchmarking & Automated Level Validation
uv run python demos/pacman/headless.py --games 3
```

### Keyboard Controls

| Key | Action |
| :--- | :--- |
| `SPACE` | Pause / Resume Game Simulation |
| `R` | Reset Maze & Restart Game |
| `W` / `UP` | Manual Override: Steer UP |
| `A` / `LEFT` | Manual Override: Steer LEFT |
| `S` / `DOWN` | Manual Override: Steer DOWN |
| `D` / `RIGHT` | Manual Override: Steer RIGHT |
| `ESC` | Exit Demo |

---

## File Architecture

```
demos/pacman/
├── maze.py          # Classic 28x31 arcade maze geometry, graph connectivity, warp tunnels
├── game.py          # Arcade-accurate game core, speed tables, ghost behaviors, deep clone
├── tactics.py       # Tactical perception layer, candidate generation, legal pruning
├── rollout.py       # Forward-simulation ghost path predictor
├── brain.py         # Pinned-prefix Gevva0 bridge, forked decoding, Platt scaling, CoT
├── pilot.py         # Predictive waypoint dispatcher, pre-buffered turn latch
├── renderer.py      # Dual-viewport 60 FPS Pygame renderer & Mission Control HUD
├── run.py           # Main executable launcher
├── test_suite.py    # Automated integration test suite
└── upgrades-prd.md  # Production specification & benchmark criteria
```
