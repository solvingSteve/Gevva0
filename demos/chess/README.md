# Gevva0 Chess Showcase: Chess.com Theme + LUMEN `Chess_Expert` (`demos/chess`)

Interactive **Chess.com-styled (Green `#769656` / Tan `#EEEED2` + Neo Pieces)** desktop chess arena, standard **UCI Engine** with **`UCI_LimitStrength` & `UCI_Elo` (600–2600)**, **Automated Elo Evaluation Runner**, and **`lichess-bot`** integration powered by:

```
LUMEN (+ ONLY Chess_Expert Cartridge) ──▶ Bayesian Logit Fuser ──▶ Gemma 4 26B fast_path
```

---

## Features

- **Chess.com Green/Tan Board & Supersampled Neo Pieces**: Crisp 4x supersampled Pillow pieces, inlaid `a–h` / `1–8` coordinates, legal move dots & capture rings, drag-and-drop & click-to-move, promotion picker, right-click square annotations, live evaluation bar, captured pieces + material diff, and procedural wooden audio.
- **Game Modes & Clock Settings**:
  - Play **Human vs Bot** (White or Black), **Human vs Human** (local 2-player), or **Bot vs Bot**.
  - Built-in clock presets (`1+0`, `2+1`, `3+0`, `3+2`, `5+0`, `10+0`, `15+10`, `30+0`, `∞` Unlimited) plus custom `+1/-1` base minute & increment controls, `< 20s` tenths display, and FIDE timeout vs insufficient material adjudication.
- **Exclusive `Chess_Expert` Cartridge + Low-VRAM Option**:
  - Loads LUMEN's 32-PoU `Chess_Expert` cartridge (`P1` Checkmate Lock, `P3` Mate Threat Veto, `P5` SEE Blunder Veto, `P6` Stalemate Guard, `P7..P32` PeSTO/Endgame PoUs) alongside Gemma 4 26B `fast_path`.
  - Defaults to `--no-pou-bank` (`~1 GB` VRAM saved) or pass `--simulate` for CPU-only evaluation.
- **Standard UCI Engine (`uci_engine.py`) with `UCI_LimitStrength` & `UCI_Elo`**:
  - Supports `UCI_LimitStrength` (`true`/`false`), `UCI_Elo` (`600`–`2600`), `SearchDepth` (`1`–`16`), `UseLumen`, `UseLLM`, `LoadPouBank`, `MoveOverhead`, and `Seed`.
- **CLI Elo Evaluation Runner (`elo_runner.py`) & `lichess-bot`**:
  - Run the 24-position Tactical & Endgame Suite, head-to-head UCI matches across a balanced 12-opening FEN book, or full Logistic MLE Elo gauntlets (auto-detecting Stockfish if installed, or using internal calibrated `UCI_Elo` anchors).

---

## Quickstart

### 1. Play Interactive Chess UI

```powershell
# Human vs Gevva0 Bot (Low-VRAM: Gemma 4 26B + ONLY Chess_Expert cartridge)
uv run python demos/chess/run.py --no-pou-bank

# CPU-only mode (real Chess_Expert search + simulated LLM logits, 5+0 Blitz, Elo 1400)
uv run python demos/chess/run.py --simulate --tc 5+0 --limit-strength --elo 1400

# Play vs Human (local 2-player board with Chess.com clocks)
uv run python demos/chess/run.py --mode human_vs_human --tc 10+0 --simulate
```

#### Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `N` | New Game |
| `F` | Flip Board |
| `U` / `Z` | Undo Move |
| `SPACE` | Pause / Resume Clock |
| `M` | Mute / Unmute Audio |
| `1` / `L` | Toggle **LUMEN Tier 1** ON/OFF |
| `2` | Toggle **`Chess_Expert` Cartridge** ON/OFF |
| `E` | Toggle **`UCI_LimitStrength`** ON/OFF |
| `ESC` | Cancel Promotion / Exit |

---

### 2. Evaluate Elo with the CLI Runner (`elo_runner.py`)

```powershell
# 1. Run 24-position Tactical & Endgame Benchmark Suite
uv run python demos/chess/elo_runner.py --mode suite --depth 3

# 2. Run Elo Gauntlet (auto-uses Stockfish UCI_LimitStrength if on PATH, else internal Elo anchors)
uv run python demos/chess/elo_runner.py --mode gauntlet --depth 3 --games 4 --movetime 180 --pgn games.pgn

# 3. Run Elo Gauntlet explicitly against Stockfish
uv run python demos/chess/elo_runner.py --mode gauntlet --stockfish C:\path\to\stockfish.exe --games 8

# 4. Head-to-head UCI match (e.g., Full Strength vs UCI_Elo 1200)
uv run python demos/chess/elo_runner.py --mode match --games 6 --movetime 150 `
  --e1-opt UCI_LimitStrength=false --e2-opt UCI_LimitStrength=true --e2-opt UCI_Elo=1200

# 5. Quick combined headless showcase
uv run python demos/chess/headless.py --simulate --games 2 --movetime 150
```

---

### 3. Use as a Standalone UCI Engine or with `lichess-bot`

Launch directly over stdin/stdout:

```powershell
# Fast CPU Chess_Expert UCI mode
uv run python demos/chess/uci_engine.py --depth 4

# GPU Gemma 4 26B + LUMEN Chess_Expert UCI mode
uv run python demos/chess/uci_engine.py --use-llm --depth 4
```

You can plug `demos/chess/uci_engine.py` into **Arena**, **CuteChess CLI**, **fastchess**, or **`lichess-bot`** (see [`lichess_bot_config.yml.example`](lichess_bot_config.yml.example)).
