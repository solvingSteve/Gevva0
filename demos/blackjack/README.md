# Gevva0 Tier 1 Showcase: American Blackjack 21 (`demos/blackjack`)

An interactive **American Blackjack** table and high-speed simulation arena powered by **Gevva0 Tier 1**:

```
LUMEN (+ ONLY American_Blackjack Cartridge) ──▶ Bayesian Logit Fuser ──▶ Gemma 4 26B fast_path
```

---

## Architecture Highlights

1. **Exclusive `American_Blackjack` Cartridge Loading**:
   - Loads **only** the `American_Blackjack` LUMEN cartridge (10 Space-Weighted PoUs + Winner-Take-All CA Action Mutex + `P10_InsuranceAndBadSplitVeto`) without loading unrelated domain cartridges.
2. **Optional Low-VRAM Cartridge-Only Mode (`--no-pou-bank` / `load_pou_bank=False`)**:
   - Skips LUMEN's `~803 MB` 1,000-PoU bank, 6-starter probes, and 100-landmark manifold, loading only `EmbeddingGemma 2`, the `American_Blackjack` cartridge (`~24 MB`), and the Bayesian Fuser — saving **~1 GB of GPU VRAM** alongside Gemma 4 26B `fast_path`.
3. **Bayesian Logit Fusion (`EXIT_1`)**:
   $$S(m) = \frac{L_{\text{LLM}}(m)}{T_{\text{llm}}} + w_{\text{LUMEN}} \cdot \alpha(H_m) \cdot E_{\text{LUMEN}}(m) - \lambda_{\text{veto}} \cdot V_{\text{CA}}(m)$$
   - `P4_ActionLegalityGate` vetoes illegal actions (Double/Split/Surrender on 3+ card hands, Surrender after split, Double after split under NDAS).
   - `P5..P9` mutually-inhibiting CA lattice locks the exact GTO action (`HIT`, `STAND`, `DOUBLE`, `SPLIT`, `SURRENDER`).
   - `P10_InsuranceAndBadSplitVeto` clamps negative-EV traps (Insurance, Even Money, splitting 10s/5s).
4. **Zero-Leakage & Fairness Audit Telemetry** (live in HUD & exportable via `--audit-log <file.jsonl>`):
   - **`prompt_sha256`**: SHA-256 of the exact rendered prompt sent to both `Gemma4_Baseline` and `Gevva0_LUMEN`, proving byte-identical inputs on shared states.
   - **`scribe_context_tokens_added: 0`**: Confirms zero `reason_map` text is appended to Gemma 4's prompt/KV cache; only `bonus_map` and `v_ca_map` modulate the logit head.
   - **`gemma4_raw_top1` vs. `lumen_fused_top1`**: Exposes Gemma 4's unmodulated top-1 instinct alongside the post-CA-veto fused winner in real time.
   - **`parsed_action_rate`**: Both models receive identical legal-only action menus (giving ~100% legal parse fairness) and breaks down Gemma 4 Baseline into GTO-correct vs. valid-but-wrong strategy vs. illegal raw choices.

---

## Canonical American Blackjack Rules Implemented

- **6-Deck Shoe** (4–8 deck casino standard).
- **Dealer Stands on Soft 17 (`S17`)** by default (live-toggleable to `H17` with `[4]` or `--h17`).
- **Double After Split (`DAS`)** allowed by default (live-toggleable to `NDAS` with `[5]` or `--ndas`).
- **Late Surrender (`LS`)** allowed on initial 2-card unsplit hands after Dealer Peek (live-toggleable with `[6]` or `--no-surrender`).
- **American Hole Card & Dealer Peek**: Dealer receives a hole card and peeks on Ace / 10-value upcards before player turns.
- **Insurance & Even Money**: Offered when Dealer shows Ace before peek (`P10` vetoes both at `-7.69%` EV).
- **Resplitting up to 4 hands** (`max_splits=3`); Split Aces receive 1 card each and stand; post-split 21 pays `1:1`; Natural Blackjack pays **3:2**.

---

## Quickstart

Seat 0 defaults to **Gemma 4 26B (No LUMEN)** facing the exact same duplicate-dealt cards and dealer as Seat 1 (**Gevva0 Tier 1: LUMEN + `American_Blackjack` -> Bayesian Fuser -> Gemma 4 26B**) — reusing the same GPU model with zero extra VRAM. Press `M` (or pass `--human`) at any time to play Seat 0 yourself.

```powershell
# 1. Head-to-Head: Gemma 4 26B (No LUMEN) vs LUMEN + ONLY American_Blackjack (Low-VRAM, skips 1,000-PoU bank)
uv run python demos/blackjack/run.py --no-pou-bank

# 2. Head-to-Head with full 1,000-PoU Bank + ONLY American_Blackjack Cartridge
uv run python demos/blackjack/run.py

# 3. Play Seat 0 yourself (1v1 Human vs Gevva0 Tier 1)
uv run python demos/blackjack/run.py --human --no-pou-bank

# 4. GPU-Free Stand-In Mode (runs real American_Blackjack evaluator + simulated Gemma 4 logits)
uv run python demos/blackjack/run.py --simulate

# 5. Headless Head-to-Head Tournament Benchmark
uv run python demos/blackjack/headless.py --hands 400 --no-pou-bank
uv run python demos/blackjack/headless.py --hands 400 --simulate
```

### Controls (Mouse + Keyboard)

| Key / Button | Action |
| :--- | :--- |
| `SPACE` | **Pause / Resume** head-to-head match (or **Hit / Decline Insurance** in Human mode) |
| `ENTER` | **Step 1 Action** in head-to-head mode (or **Stand** in Human mode) |
| `H` / `K` / `D` / `P` / `R` / `I` | Human mode: **Hit**, **Stand**, **Double**, **Split**, **Surrender**, **Take Insurance** |
| `1` / `L` | Toggle **LUMEN Tier 1** ON/OFF |
| `2` | Toggle **`American_Blackjack` Cartridge** ON/OFF |
| `3` / `C` | Toggle **Tier 2 CoT Escalation** ON/OFF |
| `4` / `5` / `6` | Toggle American Blackjack Rules: `S17/H17`, `DAS/NDAS`, `Late Surrender` |
| `O` | Cycle Seat 0 Opponent (`Gemma 4 26B No LUMEN`, `Timid Tourist`, `Dealer Mimic`, `Vegas Hunch`, `Casual Basic`) |
| `M` | Toggle **Gemma 4 vs LUMEN (AI vs AI)** $\leftrightarrow$ **Human Play** |
| `S` | Cycle Simulation Speed (`1x` $\rightarrow$ `10x` $\rightarrow$ `TURBO`) |
| `T` | Simulate **+50 Hands** at turbo speed |
| `N` | Deal Next Hand |
| `ESC` | Exit Demo |
