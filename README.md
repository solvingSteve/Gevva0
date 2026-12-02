# Gevva0 (G0): 3-Tier Cascading Decision Engine

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python: 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![llama.cpp](https://img.shields.io/badge/Backend-llama.cpp%20CUDA-green.svg)](https://github.com/ggerganov/llama.cpp)
[![LUMEN Engine](https://img.shields.io/badge/Tier%201-LUMEN%20%2B%20Gemma%204-blueviolet.svg)](src/gevva0/tier1_lumen.py)
[![JevBench v1.6.1](https://img.shields.io/badge/JevBench%20v1.6.1-88.57%20FP%20%2F%2090.83%25%20Cascade-00f2fe)](benchmarks/latest_benchmarks_telemetry.json)
[![Decision Index 0.3](https://img.shields.io/badge/Decision%20Index%200.3-65.89%20Cascade%20(76.29%25)-ff007f)](benchmarks/latest_benchmarks_telemetry.json)
[![Calibration ECE](https://img.shields.io/badge/Calibration-ECE%200.0509-success.svg)](benchmarks/latest_benchmarks_telemetry.json)

**Gevva0** (**G0**) is a local, ultra-low-latency **3-Tier Cascading Decision Engine** that fuses **Project LUMEN**'s deterministic concept-bottleneck invariants with **Gemma 4 26B-A4B**'s $K=64$ Sparse Logit Micro-Head. Instead of paying the latency tax of autoregressive text generation on every request, G0 resolves each decision at the earliest tier whose confidence guarantees accuracy.

<p align="center">
  <a href="https://www.youtube.com/watch?v=G0aML-3515c">
    <img src="ui/web_dashboard/Gevva0-TV.jpg" alt="Watch the Gevva0 Walkthrough on YouTube" width="760" />
  </a>
  <br />
  <a href="https://www.youtube.com/watch?v=G0aML-3515c">
    <img src="https://img.shields.io/badge/Watch%20on%20YouTube-Gevva0%20Walkthrough-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch on YouTube" />
  </a>
</p>

---

## The 3-Tier Architecture

```mermaid
flowchart TD
    Req["Incoming Decision Request<br/>(Context + Candidate Options + Optional Image)"] --> T0

    subgraph T0["Tier 0: Static Rules & Route Gateway (< 50 µs)"]
        R0["RoutingRules/ Predicates & Regex<br/>- DIRECT_EXIT / FORCE_COT / Margin Tripwires<br/>- Zero GPU Overhead"]
    end

    T0 -->|"DIRECT_EXIT<br/>(< 50 µs, deterministic)"| Out0(["Return DecisionResponse"])
    T0 -->|"EVALUATE_ALL"| T1
    T0 -->|"FORCE_COT"| T2

    subgraph T1["Tier 1: LUMEN Fused with Gemma 4 (~50–64 ms p50)"]
        L1["LUMEN 1,000-PoU Bank + Modular Domain Cartridges<br/>5-Tick Cellular Automata Veto + 100-Landmark AMC Gate<br/>+ Gemma 4 26B-A4B K=64 Sparse Logit Micro-Head (99.98% GEMV reduction)"]
    end

    T1 -->|"High Confidence & Margin"| Out1(["Return Calibrated DecisionResponse"])
    T1 -->|"Low Confidence / High Entropy"| T2

    subgraph T2["Tier 2: Gemma 4 Bounded CoT (reuse_kv=True, <= 512 tokens)"]
        C2["Reuses Active Hot KV-Cache (0 Duplicate Prefill)<br/>Full Vocabulary Restored on Demand<br/>Bounded Scratchpad + Post-Decision Audit"]
    end

    T2 -->|"cot_verified"| Out2(["Return Verified DecisionResponse"])
```

| Tier | Role | Implementation | Typical Latency (`p50`) | What It Does |
| :---: | :--- | :--- | :---: | :--- |
| **Tier 0** | **Static Rules & Route Gateway** | `src/gevva0/rules.py` + `RoutingRules/` | **< 50 µs** | Pure CPU regex/predicate routing (`DIRECT_EXIT`, `FORCE_COT_*`, margin tripwires) with zero GPU overhead. |
| **Tier 1** | **LUMEN Fused with Gemma 4** | `src/gevva0/tier1_lumen.py` + `src/gevva0/sparse_logits.py` | **~50–64 ms** | Fuses LUMEN's 1,000-PoU bank (`pou_bank_1000.safetensors`), hot-swappable Domain Cartridges, 5-tick CA lateral inhibition, and 100-landmark AMC with Gemma 4's $K=64$ sparse micro-head logits via Platt-scaled Bayesian fusion. |
| **Tier 2** | **Gemma 4 Bounded CoT** | `src/gevva0/engine.py` | **~1.2–2.5 s** | Continues directly from Tier 1's hot KV-cache (`reuse_kv=True`), restores full vocabulary on demand, and runs bounded Chain-of-Thought ($\le 512$ tokens) for hard math, policy, and multi-hop queries. |

> For mathematical proofs and low-level `ggml_tensor` patching details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Latest Benchmarks (`2026-11-20`)

Measured on `Gemma 4 26B-A4B-it Q4_K_XL` ($K=64$ Dynamic Sparse Logit Head) + `LUMEN` (`1,000 PoUs + CA Lattice + AMC`). Full telemetry: [`benchmarks/latest_benchmarks_telemetry.json`](benchmarks/latest_benchmarks_telemetry.json) and [`docs/benchmarks/BENCHMARK_LATEST_DECISION_INDEX_03_AND_JEVBENCH-11-20-2026.md`](docs/benchmarks/BENCHMARK_LATEST_DECISION_INDEX_03_AND_JEVBENCH-11-20-2026.md).

| Benchmark Suite | Mode | Headline Score | Overall Accuracy | Key Breakdown | Calibration (`ECE`) | Latency (`p50` / `mean`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **JevBench v1.6.1** ($N=240$) | **Fast-Path (Tier 1)** | **88.57** *(82.41 GPU-Adj)* | **88.33%** | Easy 100.0% · Std 95.83% · Hard 77.48% · Vision 100.0% | `0.129` | **54.34 ms** / 94.67 ms |
| **JevBench v1.6.1** ($N=240$) | **3-Tier Cascade (T0→T1→T2)** | **87.36** *(81.34 GPU-Adj)* | **90.83%** | Easy 100.0% · Std 95.83% · **Hard 82.88%** · Vision 100.0% | **`0.0509`** | **50.09 ms** / 615.06 ms |
| **Decision Index 0.3** ($N=350$) | **Fast-Path (Tier 1)** | **63.33** | **72.86%** | Breadth Skill 63.33 | — | **64.33 ms** / 85.18 ms |
| **Decision Index 0.3** ($N=350$) | **3-Tier Cascade (T0→T1→T2)** | **65.89** | **76.29%** | Breadth Skill 65.89 | — | **143.61 ms** / 479.56 ms |

---

## Interactive Demos (`demos/`)

All demos use LUMEN Domain Cartridges fused with Gevva0's `DecisionBridge`.

### 1. Arcade Pac-Man (`demos/pacman`)
60 FPS pinned-prefix `DecisionBridge`, predictive waypoint dispatch (`submit_async`), `PacMan_Strategy` cartridge, and live HUD telemetry.

```bash
uv run python demos/pacman/run.py
uv run python demos/pacman/run.py --simulate --mute   # GPU-free simulated run
```
**Optional Flags:**
- `--simulate` — Run with simulated neural gateway (no GPU required)
- `--no-lumen` / `--no-pacman-cartridge` — Disable LUMEN Tier 1 fusion or skip auto-loading `PacMan_Strategy`
- `--no-cot` — Disable Tier 2 bounded CoT verification (`--cot-threshold`, `--temperature` to tune)
- `--speed <float>`, `--fps <int>`, `--fullscreen`, `--mute` (`--no-sound`), `--seed <int>`

### 2. American Blackjack (`demos/blackjack`)
Absorbing Markov GTO strategy + Hi-Lo Illustrious 18 True Count index warps (`HIT`, `STAND`, `DOUBLE`, `SPLIT`) using `American_Blackjack`.

```bash
uv run python demos/blackjack/run.py
uv run python demos/blackjack/run.py --sim --simulate   # 10x fast GPU-free simulation
```
**Optional Flags:**
- `--simulate` — GPU-free stand-in (real `American_Blackjack` evaluator + simulated Gemma 4)
- `--sim` — Start at 10x simulation speed (`--human` to play Seat 0 manually)
- `--no-lumen` / `--no-cartridge` — Disable LUMEN Tier 1 fusion or start with `American_Blackjack` unloaded
- `--cot` / `--no-cot` — Enable or disable Tier 2 CoT escalation (default: disabled)
- `--h17` (Dealer hits Soft 17), `--ndas` (disable Double After Split), `--no-surrender`, `--no-insurance`
- `--fps <int>`, `--fullscreen`, `--audit-log <path>`, `--seed <int>`

### 3. Chess (`demos/chess`)
Searchless `Chess_Leela_BT4` + `Chess_Leela_BT4_Blindspots` (128-PoU Metacognitive Gate) with optional Gemma 4 commentary and UCI support.

```bash
# Lightweight cartridge-only launch (skips 1,000-PoU bank & Teacher LLM):
uv run python demos/chess/run.py --no-pou-bank --no-llm --cartridge Chess_Leela_BT4_Blindspots

# Full Teacher LLM + Blindspots mode:
uv run python demos/chess/run.py --cartridge Chess_Leela_BT4_Blindspots
```
**Optional Flags (`demos/chess/run.py`):**
- `--cartridge <id>` — Select cartridge (e.g., `Chess_Leela_BT4_Blindspots`, `Chess_Leela_BT4`)
- `--no-pou-bank` (`--cartridge-only`) — Skip loading the 1,000-PoU bank (saves ~1 GB VRAM; use `--load-pou-bank` to force-load it)
- `--no-llm` — Run the Chess cartridge directly without loading the Gemma 4 Teacher LLM
- `--simulate` — CPU-only mode without Teacher LLM
- `--no-lumen` / `--no-cartridge` — Disable LUMEN fusion or cartridge loading
- `--mode <human_vs_bot|human_vs_human|bot_vs_bot>`, `--play-as <white|black>`, `--tc <10+0|unlimited>`
- `--mcts-sims <int>`, `--fps <int>`, `--fullscreen`, `--mute`, `--seed <int>`

**UCI Engine (`demos/chess/uci_engine.py`):**
```bash
uv run python demos/chess/uci_engine.py --depth 4
uv run python demos/chess/uci_engine.py --use-llm --load-pou-bank --limit-strength --elo 1500
```
Flags: `--use-llm`, `--load-pou-bank`, `--no-lumen`, `--limit-strength`, `--elo <int>`, `--depth <int>`, `--seed <int>`, `--log <path>`. See [`demos/chess/README.md`](demos/chess/README.md) for `lichess-bot` setup.

---

## Installation & LUMEN Setup

> **Project LUMEN is required** for Tier 1 neuro-symbolic fusion and all Domain Cartridges (enabled by default in `DecisionBridge` and every demo). You can run LLM-only without LUMEN by passing `--no-lumen` to the demos or `use_lumen=False` to `DecisionBridge`.

1. **Sync the Gevva0 environment from `uv.lock`:**
   ```bash
   uv sync
   ```
2. **Install Project LUMEN & download precompiled PoU weights and cartridges:**
   Clone `LUMEN` and install it into Gevva0's environment (or place it at `../LUMEN` or `../../LUMEN`, which Gevva0 also auto-detects), then pull the PoU bank and Domain Cartridges from Hugging Face (`solvingSteve/LUMEN`):
   ```bash
   uv pip install -e /path/to/LUMEN
   hf download solvingSteve/LUMEN --local-dir /path/to/LUMEN
   ```
   Cartridges are discovered automatically from `LUMEN/cartridges/` via `lumen.config.find_project_root()` (override with `LUMEN_PROJECT_ROOT` if needed, or drop local cartridges into `Gevva0/cartridges/`). No symlink is required for cartridges.
3. **Set up the `models/` directory (or share one via symlink/junction):**
   By default, Gevva0 (`llm_config.json`) and LUMEN (`config/settings.yaml`) look for weights under a `models/` directory with this layout:
   ```text
   models/
   ├── gemma-4-26B-A4B-it-qat-UD-Q4_K_XL/
   │   ├── gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf   # Gemma 4 Teacher LLM (Tier 1 & 2)
   │   └── mmproj-BF16.gguf                         # Optional multimodal projector
   ├── embeddings/
   │   └── embeddinggemma-2-onnx/                   # EmbeddingGemma-2 required by LUMEN Tier 1
   └── pou_probes/
       └── pou_bank_1000.safetensors                # 1,000-PoU bank from solvingSteve/LUMEN
   ```
   To avoid duplicating weights across both repos, store them in one central directory (e.g. `C:\code\models` or `/shared/models`) and link `models/` into both `Gevva0` and `LUMEN`:
   ```powershell
   # Windows (Command Prompt / PowerShell) — NTFS junction (no admin required)
   cmd /c mklink /J models C:\path\to\shared\models
   ```
   ```bash
   # Linux / macOS
   ln -s /path/to/shared/models models
   ```
   Alternatively, configure explicit paths without symlinks via `llm_config.json` and environment variables (`GEVVA0_MODEL`, `GEVVA0_MMPROJ`, `LUMEN_MODELS_DIR`, `LUMEN_PROJECT_ROOT`).

---

## Quick Start: `DecisionBridge` & API Server

### 1. Real-Time Loops via `DecisionBridge` (`src/gevva0/bridge.py`)
`DecisionBridge` pins your static system prompt into KV-cache Sequence 0 once at startup and forks Sequence 1 per turn for low-latency non-blocking decisions:

```python
from gevva0.bridge import DecisionBridge, DecisionRequest

bridge = DecisionBridge(
    system_prompt="You are a tactical game controller. Pick the optimal action.",
    exclusive_cartridge="PacMan_Strategy",  # optional LUMEN cartridge
    lumen_load_pou_bank=False,              # skip 1,000-PoU bank when using an exclusive cartridge
)

req = DecisionRequest(
    state_text="Power pellet active, ghost 2 tiles ahead on corridor.",
    options=["Move North toward ghost", "Retreat South"],
)

# Synchronous call:
res = bridge.decide(req)
print(res.label, res.confidence, res.latency_ms, res.mode)

# Or non-blocking dispatch for 60 FPS loops:
poll = bridge.submit_async(req)
while (async_res := poll()) is None:
    pass
```

### 2. HTTP Decision Server & Web Dashboard
```bash
uv run gevva0 serve
# or: uv run python -m gevva0.server
```
This starts the FastAPI inference server (`src/gevva0/server.py`) and serves the dashboard in `ui/web_dashboard/`.

---

## License
Gevva0 source code in this repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).  
Pretrained **Project LUMEN** weights and domain cartridges hosted on Hugging Face (`solvingSteve/LUMEN`) carry their own **CC BY-NC 4.0** and third-party license notices.
