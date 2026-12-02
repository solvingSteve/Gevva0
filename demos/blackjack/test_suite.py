"""
Automated Test Suite for Gevva0 Tier 1 American Blackjack:
- Exact American Blackjack rules (6D, S17/H17, DAS/NDAS, Late Surrender, American Peek, Insurance/Even Money)
- Low-VRAM LUMEN loading (`load_pou_bank=False`) with ONLY `American_Blackjack` Cartridge
- Bayesian Fuser integration (`DecisionBridge` + `LumenTier1Engine` + `SimulatedTier1Brain`)
- Headless Pygame renderer smoke test
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import (
    CARTRIDGE_ID,
    BlackjackTier1Brain,
    SimulatedTier1Brain,
)
from game import AmericanBlackjackRules, BlackjackGame, Card, Hand
from gevva0.bridge import DecisionBridge, DecisionRequest
from gevva0.tier1_lumen import LumenTier1Engine
from gto import get_blackjack_solver


def test_exact_american_blackjack_gto_rules_and_variations():
    solver = get_blackjack_solver()

    # 1. Dealer S17 bust probability for upcard 6 is ~42.08%
    d_bust_6 = solver.get_dealer_probs(6, h17=False)[5]
    assert 0.415 <= d_bust_6 <= 0.428

    # 2. Hard 11 vs 6 -> DOUBLE; Hard 11 vs A -> HIT (S17) / DOUBLE (H17)
    assert solver.evaluate_hand(11, False, False, 0, 6, can_double=True).optimal_action == "DOUBLE"
    assert solver.evaluate_hand(11, False, False, 0, 11, can_double=True, h17=False).optimal_action == "HIT"
    assert solver.evaluate_hand(11, False, False, 0, 11, can_double=True, h17=True).optimal_action == "DOUBLE"

    # 3. Late Surrender (S17): Hard 16 vs 9/10/A and Hard 15 vs 10 -> SURRENDER; 3-card fallback -> HIT
    assert solver.evaluate_hand(16, False, False, 0, 10, can_surrender=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(16, False, False, 0, 9, can_surrender=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(16, False, False, 0, 11, can_surrender=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(15, False, False, 0, 10, can_surrender=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(16, False, False, 0, 10, can_surrender=True, num_cards=3).optimal_action == "HIT"
    assert solver.evaluate_hand(16, False, False, 0, 10, can_surrender=False).optimal_action == "HIT"

    # 4. Soft 18 (D/S): Double vs 3-6 on 2 cards, STAND vs 3-6 on 3 cards (NOT HIT!), HIT vs 9/10/A, STAND vs 2/7/8 (S17)
    assert solver.evaluate_hand(18, True, False, 0, 6, can_double=True, num_cards=2).optimal_action == "DOUBLE"
    assert solver.evaluate_hand(18, True, False, 0, 6, can_double=False, num_cards=3).optimal_action == "STAND"
    assert solver.evaluate_hand(18, True, False, 0, 10, can_double=True).optimal_action == "HIT"
    assert solver.evaluate_hand(18, True, False, 0, 7, can_double=True).optimal_action == "STAND"
    assert solver.evaluate_hand(18, True, False, 0, 2, can_double=True, h17=False).optimal_action == "STAND"
    assert solver.evaluate_hand(18, True, False, 0, 2, can_double=True, h17=True).optimal_action == "DOUBLE"

    # 5. Remaining H17 overrides: Hard 15 vs A -> SURRENDER, Soft 19 vs 6 -> DOUBLE, Pair 8,8 vs A -> SURRENDER (else SPLIT)
    assert solver.evaluate_hand(15, False, False, 0, 11, can_surrender=True, h17=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(19, True, False, 0, 6, can_double=True, h17=True).optimal_action == "DOUBLE"
    assert solver.evaluate_hand(16, False, True, 8, 11, can_split=True, can_surrender=True, h17=True).optimal_action == "SURRENDER"
    assert solver.evaluate_hand(16, False, True, 8, 11, can_split=True, can_surrender=False, h17=True).optimal_action == "SPLIT"

    # 6. Pair splitting + NDAS overrides + bad-split vetoes (10s & 5s)
    assert solver.evaluate_hand(16, False, True, 8, 10, can_split=True, h17=False).optimal_action == "SPLIT"
    assert solver.evaluate_hand(20, False, True, 10, 6, can_split=True).optimal_action == "STAND"
    assert solver.evaluate_hand(10, False, True, 5, 6, can_double=True, can_split=True).optimal_action == "DOUBLE"
    assert solver.evaluate_hand(8, False, True, 4, 5, can_split=True, das=True).optimal_action == "SPLIT"
    assert solver.evaluate_hand(8, False, True, 4, 5, can_split=True, das=False).optimal_action == "HIT"
    assert solver.evaluate_hand(12, False, True, 6, 2, can_split=True, das=True).optimal_action == "SPLIT"
    assert solver.evaluate_hand(12, False, True, 6, 2, can_split=True, das=False).optimal_action == "HIT"


def test_american_blackjack_game_mechanics():
    brain = SimulatedTier1Brain(use_lumen=True, blackjack_cartridge=True, load_pou_bank=False, seed=7)
    brain.load()

    # 1. Late Surrender forfeits exactly -0.5u and ends hand immediately
    game = BlackjackGame(seed=1, rules=AmericanBlackjackRules(late_surrender=True))
    game.challenger_hands = [Hand(cards=[Card("10", "♠", 10), Card("6", "♥", 6)], bet=game.BASE_BET)]
    game.gevva_hands = [Hand(cards=[Card("10", "♠", 10), Card("6", "♥", 6)], bet=game.BASE_BET)]
    game.dealer_hand = Hand(cards=[Card("10", "♦", 10), Card("9", "♣", 9)], bet=0.0)
    game.challenger_active_idx = 0
    game.gevva_active_idx = 0
    game.phase = "CHALLENGER_TURN"
    assert game.can_surrender_hand(game.active_challenger_hand) is True

    game.execute_challenger_action("SURRENDER", animate=False)
    assert game.challenger_hands[0].surrendered is True
    assert game.phase == "GEVVA_TURN"
    game.step_gevva_decision(brain, animate=False)
    assert game.gevva_hands[0].surrendered is True
    assert game.phase == "ROUND_OVER"
    assert game.gevva_hands[0].outcome == "SURRENDER"
    assert game.gevva_hands[0].net_units == -0.5

    # 2. DAS vs NDAS enforcement on post-split hand
    split_h = Hand(cards=[Card("8", "♠", 8), Card("3", "♥", 3)], bet=game.BASE_BET, is_split_hand=True)
    assert split_h.can_double_under(das=True) is True
    assert split_h.can_double_under(das=False) is False
    assert split_h.can_surrender_under(late_surrender=True) is False  # Never surrender after split

    # 3. S17 vs H17 dealer soft 17 behavior
    game_s17 = BlackjackGame(seed=2, rules=AmericanBlackjackRules(dealer_hits_soft_17=False))
    game_s17.dealer_hand = Hand(cards=[Card("A", "♠", 11), Card("6", "♦", 6)])
    assert game_s17._dealer_should_hit() is False

    game_h17 = BlackjackGame(seed=2, rules=AmericanBlackjackRules(dealer_hits_soft_17=True))
    game_h17.dealer_hand = Hand(cards=[Card("A", "♠", 11), Card("6", "♦", 6)])
    assert game_h17._dealer_should_hit() is True

    # 4. American Peek settles Dealer Natural Blackjack immediately before player turns
    game_peek = BlackjackGame(seed=3, rules=AmericanBlackjackRules(dealer_peeks=True, offer_insurance=True))
    game_peek.challenger_hands = [Hand(cards=[Card("10", "♠", 10), Card("9", "♥", 9)], bet=game_peek.BASE_BET)]
    game_peek.gevva_hands = [Hand(cards=[Card("10", "♠", 10), Card("9", "♥", 9)], bet=game_peek.BASE_BET)]
    game_peek.dealer_hand = Hand(cards=[Card("A", "♦", 11), Card("K", "♣", 10)], bet=0.0)
    game_peek.dealer_hole_revealed = False
    game_peek.phase = "INSURANCE_TURN"
    game_peek.resolve_insurance_turn(challenger_take=False, brain=brain, animate=False)
    assert game_peek.phase == "ROUND_OVER"
    assert game_peek.dealer_hole_revealed is True
    assert game_peek.gevva_took_insurance is False
    assert game_peek.gevva_hands[0].outcome == "LOSE"
    assert game_peek.gevva_hands[0].net_units == -1.0


def test_lumen_cartridge_only_no_pou_bank_loads_only_american_blackjack():
    """Verify `load_pou_bank=False` skips 1,000-PoU bank (~803 MB VRAM) and loads ONLY American_Blackjack."""
    eng = LumenTier1Engine(
        load_pou_bank=False,
        auto_load_cartridges=[CARTRIDGE_ID],
    )
    try:
        assert eng.is_loaded is True
        assert eng.pou_bank_loaded is False
        assert eng.bank1000 is None
        assert eng.lumen_engine is None

        loaded_ids = [c["id"] for c in eng.get_loaded_cartridges()]
        assert loaded_ids == [CARTRIDGE_ID]

        opts = {
            "A": "HIT: Draw another card.",
            "B": "STAND: Hold current total.",
            "C": "DOUBLE: Double down 2x wager.",
            "D": "SPLIT: Split matching pair.",
            "E": "SURRENDER: Late Surrender (-0.5u).",
        }
        # Hard 16 vs Dealer 10 (initial 2 cards, LS allowed): Bayesian Fuser + Cartridge overrides bad LLM STAND logit -> SURRENDER (E)
        res = eng.evaluate(
            context="American Blackjack (6-deck, S17, DAS, Late Surrender). Player hand: 10, 6 (Hard 16, 2 cards). Dealer upcard: 10.",
            options=opts,
            llm_logits=np.array([0.4, 2.8, -1.0, -2.0, -0.4]),
            raw_state={
                "player_cards": ["10", "6"],
                "dealer_upcard": "10",
                "s17": True,
                "das": True,
                "can_double": True,
                "can_split": False,
                "can_surrender": True,
                "is_split_hand": False,
                "num_cards": 2,
            },
        )
        assert res["decision"] == "E"
        assert res["action"] == "EXIT_1"
        assert res["telemetry"]["pou_bank_loaded"] is False
        assert res["telemetry"]["cartridge_only_mode"] is True
        assert res["telemetry"]["lumen_engine"] == "LUMEN-CartridgeOnly"
        assert any(c["cartridge_id"] == CARTRIDGE_ID for c in res["telemetry"]["active_cartridges"])
    finally:
        eng.unload()


def test_decision_bridge_passes_low_vram_and_exclusive_cartridge_params():
    """Verify DecisionBridge wires `lumen_load_pou_bank=False` and `lumen_cartridges=['American_Blackjack']` cleanly."""
    with patch("gevva0.engine.GemmaDecisionEngine.from_config") as mock_from_config:
        mock_engine = MagicMock()
        mock_llm = MagicMock()
        mock_llm.n_vocab.return_value = 1000
        mock_llm.tokenize.return_value = [1, 2, 3]
        mock_llm.token_eos.return_value = 1
        mock_engine.llm = mock_llm
        mock_from_config.return_value = mock_engine

        bridge = DecisionBridge(
            model_path="dummy.gguf",
            system_prompt="American Blackjack",
            use_lumen=True,
            lumen_load_pou_bank=False,
            lumen_cartridges=[CARTRIDGE_ID],
        )
        assert bridge.lumen_load_pou_bank is False
        assert bridge.lumen_cartridges == [CARTRIDGE_ID]
        bridge.close()


def test_simulated_tier1_brain_100_hands_and_parity():
    brain = SimulatedTier1Brain(
        use_lumen=True,
        blackjack_cartridge=True,
        load_pou_bank=False,
        cot=False,
        seed=123,
    )
    brain.load()
    # Default Seat 0 is GEMMA 4 26B (No LUMEN) vs Seat 1 Gevva0 Tier 1 (LUMEN + American_Blackjack)
    game = BlackjackGame(seed=123, rules=AmericanBlackjackRules())
    assert game.sim_mode is True
    assert game.is_gemma_vs_lumen is True
    assert "GEMMA 4" in game.challenger_name
    game.run_turbo_hands(brain, num_hands=120, use_turbo_cache=False)

    assert game.stats.hands_played == 120
    assert brain.total_decisions >= 120
    assert brain.gemma_only_decisions >= 120
    # LUMEN + American_Blackjack cartridge guarantees 100% American Blackjack Basic Strategy parity,
    # strictly beating Gemma 4 without LUMEN on GTO accuracy
    assert brain.gto_match_rate == 100.0
    assert brain.gemma_only_match_rate < 100.0
    assert brain.exit1_rate == 100.0
    assert game.stats.challenger_ev_blunders > 0

    # Verify all 4 Zero-Leakage & Fairness Audit Telemetry proofs + paired/unpaired split
    aud = brain.audit_summary()
    assert aud["shared_prompt_comparisons"] >= 100
    assert aud["paired_head_to_head_steps"] == aud["shared_prompt_comparisons"]
    assert aud["paired_gevva0_gto_match_rate_pct"] == 100.0
    assert aud["paired_gemma4_gto_match_rate_pct"] < 100.0
    assert aud["unpaired_post_divergence_steps"] >= 0
    assert aud["paired_head_to_head_steps"] + aud["unpaired_post_divergence_steps"] == len(brain.audit_records)
    assert all(
        r.comparison_status in ("PAIRED_HEAD_TO_HEAD", "UNPAIRED_POST_DIVERGENCE") and r.round_id >= 1
        for r in brain.audit_records
    )
    assert aud["prompt_hash_match_rate_pct"] == 100.0
    assert aud["scribe_context_tokens_added"] == 0
    assert aud["prefrontal_overrides"] > 0
    assert len(aud["prefrontal_override_examples"]) > 0
    assert aud["parsed_action_rate_pct"] == 100.0
    assert aud["gemma4_illegal_raw"] == 0
    assert aud["gemma4_valid_but_wrong"] > 0


def test_zero_leakage_audit_jsonl_and_veto_proof(tmp_path):
    """Explicitly verify Soft 18 vs 10 prefrontal veto (raw=STAND -> fused=HIT) and JSONL audit log."""
    import json

    log_file = tmp_path / "bj_audit.jsonl"
    brain = SimulatedTier1Brain(use_lumen=True, blackjack_cartridge=True, load_pou_bank=False, seed=9)
    brain.load()
    brain.open_audit_log(log_file)

    # Exact Soft 18 (A, 7) vs Dealer 10: legal menu is HIT, STAND, DOUBLE, SURRENDER (4 legal options)
    sit = brain.build_situation(
        18, True, False, 0, 10,
        can_double=True, can_split=False, can_surrender=True,
        cards_ranks=["A", "7"], dealer_rank="10",
        round_id=7, game_id=1, is_gemma_head_to_head=True,
    )
    assert sit.legal_actions == ["HIT", "STAND", "DOUBLE", "SURRENDER"]

    res_base = brain.decide_gemma_only(sit)
    res_lumen = brain.decide(sit)
    brain.shutdown()

    assert res_base.metadata["prompt_sha256"] == res_lumen.metadata["prompt_sha256"]
    assert res_lumen.metadata["scribe_context_tokens_added"] == 0

    rec = brain.last_audit
    assert rec is not None
    assert rec.round_id == 7
    assert rec.comparison_status == "PAIRED_HEAD_TO_HEAD"
    assert rec.prompt_hash_match is True
    assert rec.scribe_context_tokens_added == 0
    assert rec.gemma4_raw_top1 == "STAND"
    assert rec.lumen_fused_top1 == "HIT"
    assert rec.prefrontal_override is True
    assert rec.parsed_action_rate_pct == 100.0

    lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["round_id"] == 7
    assert lines[0]["comparison_status"] == "PAIRED_HEAD_TO_HEAD"
    assert lines[0]["prompt_sha256"] == res_base.metadata["prompt_sha256"]
    assert lines[0]["scribe_context_tokens_added"] == 0
    assert lines[0]["gemma4_raw_top1"] == "STAND"
    assert lines[0]["lumen_fused_top1"] == "HIT"
    assert lines[0]["prefrontal_override"] is True
    assert lines[0]["parsed_action_rate_pct"] == 100.0


def test_audit_cross_round_isolation_and_record_audit_false(tmp_path):
    """Verify round-scoped baseline pairing and non-polluting record_audit=False probes."""
    import json

    log_file = tmp_path / "bj_isolation.jsonl"
    brain = SimulatedTier1Brain(use_lumen=True, blackjack_cartridge=True, load_pou_bank=False, seed=11)
    brain.load()
    brain.open_audit_log(log_file)

    # Preview / warm-up probes must NOT pollute serials, decision counters, audit_records, or JSONL
    sit_probe = brain.build_situation(
        18, True, False, 0, 10,
        can_double=True, can_split=False, can_surrender=True,
        cards_ranks=["A", "7"], dealer_rank="10",
        round_id=1, game_id=1, assign_serial=False,
    )
    assert sit_probe.serial == 0
    brain.decide_gemma_only(sit_probe, use_turbo_cache=False, record_audit=False)
    brain.decide(sit_probe, use_turbo_cache=False, record_audit=False)
    assert brain.total_decisions == 0
    assert brain.gemma_only_decisions == 0
    assert len(brain.audit_records) == 0

    # Seat 0 runs in round 1; Seat 1 sees identical cards in round 2 -> must NOT cross-pair!
    sit_r1 = brain.build_situation(
        16, False, False, 0, 10,
        can_double=True, can_split=False, can_surrender=True,
        cards_ranks=["10", "6"], dealer_rank="10",
        round_id=1, game_id=1, is_gemma_head_to_head=True,
    )
    assert sit_r1.serial == 1
    brain.decide_gemma_only(sit_r1)

    sit_r2 = brain.build_situation(
        16, False, False, 0, 10,
        can_double=True, can_split=False, can_surrender=True,
        cards_ranks=["10", "6"], dealer_rank="10",
        round_id=2, game_id=1, is_gemma_head_to_head=True,
    )
    assert sit_r2.serial == 2
    brain.decide(sit_r2)
    brain.shutdown()

    rec = brain.last_audit
    assert rec is not None
    assert rec.round_id == 2
    assert rec.comparison_status == "UNPAIRED_POST_DIVERGENCE"
    assert rec.gemma4_baseline_prompt_sha256 is None
    assert rec.gemma4_baseline_action is None
    assert rec.prompt_hash_match is None

    aud = brain.audit_summary()
    assert aud["paired_head_to_head_steps"] == 0
    assert aud["unpaired_post_divergence_steps"] == 1
    assert aud["unpaired_gevva0_gto_match_rate_pct"] == 100.0

    lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["round_id"] == 2
    assert lines[0]["comparison_status"] == "UNPAIRED_POST_DIVERGENCE"
    assert lines[0]["gemma4_baseline_prompt_sha256"] is None


def test_blackjack_renderer_headless_smoke(monkeypatch):
    import pygame
    from renderer import BlackjackRenderer

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    renderer = BlackjackRenderer(fullscreen=False)
    brain = SimulatedTier1Brain(use_lumen=True, blackjack_cartridge=True, load_pou_bank=False, seed=42)
    brain.load()
    game = BlackjackGame(seed=42, rules=AmericanBlackjackRules())

    sit = brain.build_situation(
        16, False, False, 0, 10,
        can_double=True, can_split=False, can_surrender=True,
        cards_ranks=["10", "6"], dealer_rank="10",
    )
    brain.decide_gemma_only(sit)
    brain.decide(sit)
    renderer.render_loading("Loading Tier 1...", detail="Testing American Blackjack loading screen")
    renderer.render(game, brain, dt=0.016)

    assert "toggle_pause" in renderer.buttons
    assert "step_once" in renderer.buttons

    renderer.spawn_chips(300, 250, count=6)
    for _ in range(8):
        game.step_simulation(brain, animate=True)
        renderer.render(game, brain, dt=0.016)

    # Also test switching to Human interactive mode (M)
    game.sim_mode = False
    renderer.render(game, brain, dt=0.016)
    assert "toggle_lumen" in renderer.buttons
    assert "toggle_cartridge" in renderer.buttons
    assert "toggle_h17" in renderer.buttons
    assert "toggle_das" in renderer.buttons
    assert "toggle_ls" in renderer.buttons
    pygame.quit()
