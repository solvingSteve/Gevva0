"""
Headless Simulation & Tournament Benchmark for Gevva0 Tier 1 American Blackjack:
  LUMEN (+ ONLY American_Blackjack Cartridge) -> Bayesian Fuser -> Gemma 4 26B fast_path

Usage:
    uv run python demos/blackjack/headless.py --hands 400 --no-pou-bank
    uv run python demos/blackjack/headless.py --hands 400 --simulate
    uv run python demos/blackjack/headless.py --hands 200 --h17 --ndas --no-pou-bank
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

from brain import BlackjackTier1Brain, SimulatedTier1Brain
from game import HEURISTIC_PROFILES, AmericanBlackjackRules, BlackjackGame
from gto import get_blackjack_solver


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Headless American Blackjack Simulation (Tier 1 LUMEN + American_Blackjack -> Bayesian Fuser -> Gemma 4 26B)"
    )
    parser.add_argument("--hands", type=int, default=400, help="Hands to simulate per challenger heuristic")
    parser.add_argument("--simulate", action="store_true", help="Use GPU-free stand-in (real American_Blackjack evaluator)")
    parser.add_argument("--lumen", action="store_true", default=True, help="Enable LUMEN Tier 1 fusion (default: True)")
    parser.add_argument("--no-lumen", action="store_false", dest="lumen", help="Disable LUMEN Tier 1 (Gemma 4 fast_path only)")
    parser.add_argument("--cartridge", action="store_true", default=True, help="Load ONLY American_Blackjack cartridge (default: True)")
    parser.add_argument("--no-cartridge", action="store_false", dest="cartridge", help="Disable American_Blackjack cartridge")
    parser.add_argument(
        "--load-pou-bank",
        action="store_true",
        default=True,
        dest="load_pou_bank",
        help="Load LUMEN's 1,000-PoU bank alongside American_Blackjack cartridge",
    )
    parser.add_argument(
        "--no-pou-bank",
        "--cartridge-only",
        action="store_false",
        dest="load_pou_bank",
        help="Skip LUMEN's ~803 MB 1,000-PoU bank and load ONLY American_Blackjack cartridge to save VRAM",
    )
    parser.add_argument("--cot", action="store_true", default=False, help="Enable Tier 2 CoT escalation")
    parser.add_argument("--h17", action="store_true", help="Dealer hits Soft 17 (default: S17)")
    parser.add_argument("--ndas", action="store_true", help="Disable Double After Split (default: DAS)")
    parser.add_argument("--no-surrender", action="store_true", help="Disable Late Surrender (default: LS)")
    parser.add_argument("--no-insurance", action="store_true", help="Skip Dealer-Ace Insurance offers")
    parser.add_argument("--no-cache", action="store_true", help="Disable turbo state cache (run every hand live)")
    parser.add_argument("--audit-log", type=str, default=None, help="Optional JSONL path to record per-hand zero-leakage audit telemetry")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rules = AmericanBlackjackRules(
        dealer_hits_soft_17=args.h17,
        double_after_split=not args.ndas,
        late_surrender=not args.no_surrender,
        offer_insurance=not args.no_insurance,
    )

    solver = get_blackjack_solver()
    print(f"[GTO Solver] American Blackjack ({rules.summary_tag}) solved in {solver.solve_time_ms:.1f} ms.")

    if args.simulate:
        brain = SimulatedTier1Brain(
            use_lumen=args.lumen,
            blackjack_cartridge=args.cartridge,
            load_pou_bank=args.load_pou_bank,
            cot=args.cot,
            seed=args.seed,
        )
    else:
        brain = BlackjackTier1Brain(
            use_lumen=args.lumen,
            blackjack_cartridge=args.cartridge,
            load_pou_bank=args.load_pou_bank,
            cot=args.cot,
        )
    brain.load()
    if not brain.ready:
        print(f"[Notice] Falling back to SimulatedTier1Brain ({brain.error})")
        brain = SimulatedTier1Brain(
            use_lumen=args.lumen,
            blackjack_cartridge=args.cartridge,
            load_pou_bank=args.load_pou_bank,
            cot=args.cot,
            seed=args.seed,
        )
        brain.load()

    if args.audit_log:
        brain.open_audit_log(args.audit_log)
        print(f"[Audit] Logging per-hand zero-leakage telemetry to: {args.audit_log}")

    # Probe diverse American Blackjack canonical test states uncached
    sample_states = [
        # (tot, soft, pair, p_rk, up, dbl, spl, sur, split_h, n_cards, ranks, d_rank, ins)
        (11, False, False, 0, 6, True, False, True, False, 2, ["7", "4"], "6", False),      # DOUBLE
        (16, False, True, 8, 10, True, True, True, False, 2, ["8", "8"], "10", False),      # SPLIT
        (12, True, True, 11, 6, True, True, True, False, 2, ["A", "A"], "6", False),        # SPLIT
        (16, False, False, 0, 10, True, False, True, False, 2, ["10", "6"], "10", False),   # SURRENDER (R/H)
        (16, False, False, 0, 10, False, False, False, False, 3, ["6", "5", "5"], "10", False),  # 3-card HIT
        (15, False, False, 0, 10, True, False, True, False, 2, ["10", "5"], "10", False),   # SURRENDER (R/H)
        (18, True, False, 0, 6, True, False, True, False, 2, ["A", "7"], "6", False),       # DOUBLE (D/S)
        (18, True, False, 0, 6, False, False, False, False, 3, ["A", "3", "4"], "6", False),# 3-card STAND
        (18, True, False, 0, 10, True, False, True, False, 2, ["A", "7"], "10", False),     # HIT
        (20, False, True, 10, 6, True, True, True, False, 2, ["K", "Q"], "6", False),       # STAND (P10 Veto)
        (12, False, False, 0, 2, True, False, True, False, 2, ["10", "2"], "2", False),     # HIT
        (19, False, False, 0, 11, True, False, True, False, 2, ["10", "9"], "A", True),     # DECLINE INSURANCE
    ]
    probe_latencies: list[float] = []
    probe_gto_matches = 0
    probe_exit1 = 0
    for tot, soft, pair, p_rk, up, c_dbl, c_spl, c_sur, is_sp, n_c, rks, drk, is_ins in sample_states:
        sit = brain.build_situation(
            tot, soft, pair, p_rk, up,
            can_double=c_dbl, can_split=c_spl, can_surrender=c_sur,
            h17=rules.dealer_hits_soft_17, das=rules.double_after_split,
            is_split_hand=is_sp, num_cards=n_c, cards_ranks=rks, dealer_rank=drk,
            insurance_question=is_ins,
            assign_serial=False,
        )
        res = brain.decide(sit, use_turbo_cache=False, record_audit=False)
        probe_latencies.append(float(res.latency_ms))
        chosen_act = brain.resolve_legal_action(sit, res)
        expected_act = "DECLINE_INSURANCE" if sit.insurance_question else sit.gto.optimal_action
        if chosen_act == expected_act:
            probe_gto_matches += 1
        if res.tier <= 1:
            probe_exit1 += 1

    import numpy as np
    arr = np.array(probe_latencies, dtype=float)
    p50 = float(np.percentile(arr, 50)) if len(arr) else 0.0
    p95 = float(np.percentile(arr, 95)) if len(arr) else 0.0
    probe_gto_pct = (probe_gto_matches / len(sample_states)) * 100.0 if sample_states else 0.0
    probe_exit1_pct = (probe_exit1 / len(sample_states)) * 100.0 if sample_states else 0.0
    print(
        f"\n[Tier 1 Engine] {brain.model_name}\n"
        f"  VRAM Profile: {brain.vram_profile_label}\n"
        f"  Uncached Latency (12-probe warm-up): p50={p50:.2f}ms, p95={p95:.2f}ms | GTO Parity={probe_gto_pct:.1f}% | EXIT_1={probe_exit1_pct:.1f}%\n"
    )

    print(
        f"{'Challenger Heuristic':<40} | {'Hands':>5} | {'Gevva Net':>9} | {'Opp Net':>8} | "
        f"{'Edge':>8} | {'2xW':>4} | {'Spl':>4} | {'Sur':>4} | {'Time':>6}"
    )
    print("-" * 116)

    for idx, (prof_key, prof_name) in enumerate(HEURISTIC_PROFILES):
        game = BlackjackGame(seed=args.seed + idx * 100, rules=rules)
        game.heuristic_idx = idx
        t0 = time.perf_counter()
        game.run_turbo_hands(brain, num_hands=args.hands, use_turbo_cache=not args.no_cache)
        elapsed = time.perf_counter() - t0
        st = game.stats
        edge = st.gevva_edge_over_challenger_units
        extra_gto = (
            f"  [Gemma4 No-LUMEN GTO={brain.gemma_only_match_rate:.1f}% vs LUMEN GTO={brain.gto_match_rate:.1f}%]"
            if prof_key == "gemma_no_lumen"
            else ""
        )
        print(
            f"{prof_name:<40} | {st.hands_played:5d} | {st.gevva_net_units:+8.1f}u | "
            f"{st.challenger_net_units:+7.1f}u | {edge:+7.1f}u | {st.gevva_doubles_won:4d} | "
            f"{st.gevva_splits_played:4d} | {st.gevva_surrenders:4d} | {elapsed:5.2f}s{extra_gto}"
        )

    aud = brain.audit_summary()
    sample_rec = next((r for r in reversed(brain.audit_records) if r.prompt_hash_match is True), None)
    print("\n================ ZERO-LEAKAGE & FAIRNESS AUDIT TELEMETRY ================")
    print(
        f"  1. prompt_sha256 (Identical Input Hash) : {aud['shared_prompt_hash_matches']}/{aud['shared_prompt_comparisons']} "
        f"paired states matched ({aud['prompt_hash_match_rate_pct']:.1f}%)"
    )
    if sample_rec:
        print(f"     Sample Gemma4_Baseline SHA-256       : {sample_rec.gemma4_baseline_prompt_sha256}")
        print(f"     Sample Gevva0_LUMEN    SHA-256       : {sample_rec.prompt_sha256} (MATCH={sample_rec.prompt_hash_match})")
    print(
        f"  2. scribe_context_tokens_added          : {aud['scribe_context_tokens_added']} "
        f"(0 reason_map tokens in KV cache; logit-only bonus_map/v_ca_map modulation)"
    )
    print(
        f"  3. Pre- vs Post-Veto Overrides          : {aud['paired_prefrontal_overrides']} paired / "
        f"{aud['prefrontal_overrides']} total CA vetoes (gemma4_raw_top1 != lumen_fused_top1)"
    )
    for ex in aud["prefrontal_override_examples"]:
        print(f"       • {ex}")
    print(
        f"  4. parsed_action_rate (Fairness Check)  : {aud['parsed_action_rate_pct']:.1f}% legal raw outputs "
        f"(GTO={aud['gemma4_gto_correct']}, Valid-But-Wrong={aud['gemma4_valid_but_wrong']}, Illegal={aud['gemma4_illegal_raw']})"
    )
    print(
        f"  5. Paired Head-to-Head Parity           : Gemma4_Baseline={aud['paired_gemma4_gto_match_rate_pct']:.1f}% "
        f"vs Gevva0_LUMEN={aud['paired_gevva0_gto_match_rate_pct']:.1f}% "
        f"({aud['paired_head_to_head_steps']} prompt_hash_match==true steps)"
    )
    print(
        f"  6. Unpaired Post-Divergence Steps       : {aud['unpaired_post_divergence_steps']} continuation steps "
        f"(Gevva0_LUMEN={aud['unpaired_gevva0_gto_match_rate_pct']:.1f}% GTO; baseline fields null because "
        f"Gemma4_Baseline stood/busted/surrendered earlier in that round)"
    )
    print("=========================================================================\n")

    brain.shutdown()


if __name__ == "__main__":
    main()
