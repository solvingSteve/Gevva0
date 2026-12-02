"""Headless Benchmark & Elo Showcase for Gevva0 Chess (LUMEN + Chess_Leela_BT4_Blindspots + Gemma 4 26B).

Usage:
    uv run python demos/chess/headless.py --simulate --games 2 --movetime 150
    uv run python demos/chess/headless.py --no-pou-bank --depth 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import BaseChessBrain, ChessTier1Brain, SimulatedChessBrain
from elo_runner import TACTICAL_SUITE, run_gauntlet, run_tactical_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Gevva0 Chess Tier 1 Benchmark & Elo Gauntlet")
    parser.add_argument("--simulate", action="store_true", help="Run CPU-only SimulatedChessBrain + real Chess_Leela_BT4_Blindspots")
    parser.add_argument("--no-pou-bank", action="store_false", dest="load_pou_bank", default=False)
    parser.add_argument("--load-pou-bank", action="store_true", dest="load_pou_bank")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--games", type=int, default=2, help="Games per gauntlet tier")
    parser.add_argument("--movetime", type=int, default=150, help="ms/move for gauntlet UCI match")
    parser.add_argument("--stockfish", type=str, default=None, help="Optional path to Stockfish binary")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.simulate:
        brain: BaseChessBrain = SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=args.depth)
        brain.load()
    else:
        brain = ChessTier1Brain(
            use_lumen=True,
            chess_cartridge=True,
            load_pou_bank=args.load_pou_bank,
            use_llm=True,
            search_depth=args.depth,
        )
        brain.load()
        if not brain.ready:
            print(f"[Notice] Falling back to SimulatedChessBrain ({brain.error})")
            brain = SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=args.depth)
            brain.load()

    print(f"\n[Engine] {brain.model_name} ready in {time.perf_counter() - t0:.2f}s")

    # 1. Probe Tier 1 uncached latency across 8 tactical positions
    for pz in TACTICAL_SUITE[:8]:
        brain.choose_move(pz.fen, time_limit_ms=1000.0)
    p50, p95 = brain.latency_stats()
    last = brain.last_telemetry
    scribe_toks = last.scribe_context_tokens_added if last else 0
    print(f"[Latency] 8-probe Tier 1: p50={p50:.1f}ms, p95={p95:.1f}ms | ScribeCtxTokens={scribe_toks}")

    # 2. Full 24-position Tactical & Endgame Suite
    print("\n--- 1. 24-Position Tactical & Endgame Benchmark Suite ---")
    suite_res = run_tactical_suite(depth=args.depth, verbose=False)
    print(
        f"  Suite Accuracy: {suite_res['passed']}/{suite_res['total']} ({suite_res['accuracy_pct']}%) | "
        f"Est. Tactical Elo: {suite_res['estimated_tactical_elo']} | Mean: {suite_res['mean_ms']}ms"
    )

    # 3. Real Subprocess UCI Gauntlet
    print("\n--- 2. Subprocess UCI Elo Gauntlet ---")
    gauntlet_res = run_gauntlet(
        depth=args.depth,
        games_per_tier=args.games,
        movetime_ms=args.movetime,
        stockfish_path=args.stockfish,
        use_llm=False,
        verbose=True,
    )
    print(f"Done. MLE Elo = {gauntlet_res['mle_elo']} ± {gauntlet_res['ci95']}")
    brain.shutdown()


if __name__ == "__main__":
    main()
