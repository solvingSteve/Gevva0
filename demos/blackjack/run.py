"""
Gevva0 American Blackjack Showcase Runner:
Tier 1 Neuro-Symbolic Pipeline:
  LUMEN (+ ONLY American_Blackjack Cartridge) -> Bayesian Fuser -> Gemma 4 26B fast_path

Usage:
    uv run python demos/blackjack/run.py                      # Interactive Play vs Gevva0 Tier 1 (GPU)
    uv run python demos/blackjack/run.py --no-pou-bank        # Low-VRAM: Skip 1,000-PoU Bank, load ONLY American_Blackjack
    uv run python demos/blackjack/run.py --sim --no-pou-bank  # Launch directly into Simulation Arena (Low-VRAM)
    uv run python demos/blackjack/run.py --simulate           # GPU-free stand-in using real American_Blackjack evaluator
    uv run python demos/blackjack/run.py --h17 --ndas         # Custom American Blackjack table variations
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pygame

_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import BlackjackTier1Brain, SimulatedTier1Brain
from game import AmericanBlackjackRules, BlackjackGame
from gto import get_blackjack_solver
from renderer import BlackjackRenderer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gevva0 Tier 1 American Blackjack Showcase (LUMEN + American_Blackjack -> Bayesian Fuser -> Gemma 4 26B)"
    )
    parser.add_argument("--sim", action="store_true", help="Start at 10x Fast simulation speed")
    parser.add_argument("--human", action="store_true", help="Play Seat 0 manually as a human instead of Gemma 4 (No LUMEN)")
    parser.add_argument("--simulate", action="store_true", help="Use GPU-free stand-in (real American_Blackjack evaluator + simulated Gemma 4)")
    parser.add_argument("--lumen", action="store_true", default=True, help="Enable LUMEN Tier 1 Invariant Fusion (default: True)")
    parser.add_argument("--no-lumen", action="store_false", dest="lumen", help="Disable LUMEN Tier 1 (Gemma 4 fast_path only)")
    parser.add_argument("--cartridge", action="store_true", default=True, help="Load ONLY the American_Blackjack cartridge (default: True)")
    parser.add_argument("--no-cartridge", action="store_false", dest="cartridge", help="Start with American_Blackjack cartridge unloaded")
    parser.add_argument(
        "--load-pou-bank",
        action="store_true",
        default=True,
        dest="load_pou_bank",
        help="Load LUMEN's 1,000-PoU bank alongside American_Blackjack cartridge (default: True)",
    )
    parser.add_argument(
        "--no-pou-bank",
        "--cartridge-only",
        action="store_false",
        dest="load_pou_bank",
        help="Skip LUMEN's ~803 MB 1,000-PoU bank and load ONLY American_Blackjack cartridge to save VRAM",
    )
    parser.add_argument("--cot", action="store_true", default=False, help="Enable Tier 2 CoT escalation on low confidence (default: False)")
    parser.add_argument("--no-cot", action="store_false", dest="cot", help="Disable Tier 2 CoT escalation")
    parser.add_argument("--h17", action="store_true", help="Dealer hits Soft 17 (default: S17 Dealer stands on all 17s)")
    parser.add_argument("--ndas", action="store_true", help="Disable Double After Split (default: DAS allowed)")
    parser.add_argument("--no-surrender", action="store_true", help="Disable Late Surrender (default: Late Surrender allowed)")
    parser.add_argument("--no-insurance", action="store_true", help="Skip Dealer-Ace Insurance / Even Money offers")
    parser.add_argument("--fps", type=int, default=60, help="Target framerate (default: 60)")
    parser.add_argument("--fullscreen", action="store_true", help="Launch in fullscreen mode")
    parser.add_argument("--audit-log", type=str, default=None, help="Optional JSONL path to log zero-leakage audit telemetry per hand")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rules = AmericanBlackjackRules(
        dealer_hits_soft_17=args.h17,
        double_after_split=not args.ndas,
        late_surrender=not args.no_surrender,
        offer_insurance=not args.no_insurance,
    )

    renderer = BlackjackRenderer(fullscreen=args.fullscreen)

    print("\n============================================================================")
    print("  GEVVA0 TIER 1 SHOWCASE: AMERICAN BLACKJACK 21                             ")
    print("  PIPELINE: LUMEN + ONLY American_Blackjack -> Bayesian Fuser -> Gemma 4    ")
    print("============================================================================")
    print(f"Table Rules : {rules.summary_tag}")
    print(
        f"Tier 1 Mode : {'SIMULATE (GPU-free)' if args.simulate else 'GPU REAL INFERENCE'} | "
        f"LUMEN={'ON' if args.lumen else 'OFF'} | Cartridge={'American_Blackjack' if args.cartridge else 'OFF'} | "
        f"PoU Bank={'LOADED' if args.load_pou_bank else 'SKIPPED (VRAM-Saved)'} | CoT={'ON' if args.cot else 'OFF'}"
    )

    renderer.render_loading(
        "Solving Exact American Blackjack Absorbing Markov Chains...",
        detail=f"Rules: {rules.summary_tag}",
    )
    pygame.event.pump()
    solver = get_blackjack_solver()
    print(f"[GTO Solver] Solved American Blackjack S17/H17 Post-Peek Chains in {solver.solve_time_ms:.1f} ms.")

    if args.simulate:
        brain = SimulatedTier1Brain(
            use_lumen=args.lumen,
            blackjack_cartridge=args.cartridge,
            load_pou_bank=args.load_pou_bank,
            cot=args.cot,
            seed=args.seed,
        )
        detail_desc = "Simulated Tier 1 Stand-In (Real American_Blackjack Evaluator + Bayesian Fuser)"
    else:
        brain = BlackjackTier1Brain(
            use_lumen=args.lumen,
            blackjack_cartridge=args.cartridge,
            load_pou_bank=args.load_pou_bank,
            cot=args.cot,
        )
        pou_txt = "1,000-PoU Bank + American_Blackjack" if args.load_pou_bank else "Cartridge-Only (No PoU Bank — Low VRAM)"
        detail_desc = f"Loading Gemma 4 26B fast_path + LUMEN [{pou_txt}]..."

    renderer.render_loading(f"Initializing {brain.name}...", detail=detail_desc)
    pygame.event.pump()
    brain.load_async()

    clock = pygame.time.Clock()
    while not brain.ready and brain.loading:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                brain.shutdown()
                pygame.quit()
                return
        renderer.render_loading(f"Initializing {brain.name}...", detail=detail_desc)
        clock.tick(30)

    if not brain.ready and brain.error:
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
        print(f"[Audit] Logging zero-leakage per-hand telemetry to: {args.audit_log}")

    game = BlackjackGame(seed=args.seed, rules=rules)
    if args.human:
        game.sim_mode = False
    else:
        game.sim_mode = True
        game.heuristic_idx = 0  # Default Seat 0: GEMMA 4 26B (No LUMEN)
        game.sim_speed = 2 if args.sim else 1

    # Populate telemetry panel immediately with the initial hand (preview only; do not count or log audit row)
    h0 = game.active_gevva_hand
    init_sit = brain.build_situation(
        player_total=h0.total,
        is_soft=h0.is_soft,
        is_pair=h0.is_pair,
        pair_rank=h0.pair_rank,
        dealer_upcard=game.dealer_upcard_value,
        can_double=game.can_double_hand(h0),
        can_split=game.can_split_hand(game.gevva_hands, h0),
        can_surrender=game.can_surrender_hand(h0),
        h17=game.rules.dealer_hits_soft_17,
        das=game.rules.double_after_split,
        is_split_hand=h0.is_split_hand,
        num_cards=len(h0.cards),
        cards_ranks=h0.card_ranks(),
        dealer_rank=game.dealer_upcard_rank,
        cards_str=h0.format_cards(),
        insurance_question=(game.phase == "INSURANCE_TURN"),
        is_natural_bj=h0.is_blackjack,
        round_id=game.round_id,
        game_id=game.game_id,
        is_gemma_head_to_head=game.is_gemma_vs_lumen,
        assign_serial=False,
    )
    brain.decide(init_sit, record_audit=False)

    running = True
    while running:
        dt = clock.tick(args.fps) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    if game.sim_mode:
                        game.paused = not game.paused
                    elif game.phase == "INSURANCE_TURN":
                        game.resolve_insurance_turn(False, brain, animate=True)
                    elif game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("HIT", animate=True)
                    elif game.phase == "ROUND_OVER":
                        game.deal_new_round(animate=True)
                elif event.key == pygame.K_h:
                    if not game.sim_mode and game.phase == "INSURANCE_TURN":
                        game.resolve_insurance_turn(False, brain, animate=True)
                    elif not game.sim_mode and game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("HIT", animate=True)
                    elif game.phase == "ROUND_OVER":
                        game.deal_new_round(animate=True)
                elif event.key == pygame.K_i:
                    if not game.sim_mode and game.phase == "INSURANCE_TURN":
                        game.resolve_insurance_turn(True, brain, animate=True)
                elif event.key == pygame.K_RETURN:
                    if game.sim_mode:
                        game.paused = True
                        game.step_simulation(brain, animate=True, use_turbo_cache=False)
                    elif game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("STAND", animate=True)
                    elif game.phase == "ROUND_OVER":
                        game.deal_new_round(animate=True)
                elif event.key == pygame.K_k:
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("STAND", animate=True)
                    elif game.phase == "ROUND_OVER":
                        game.deal_new_round(animate=True)
                elif event.key == pygame.K_d:
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_double_hand(game.active_challenger_hand):
                        game.execute_challenger_action("DOUBLE", animate=True)
                elif event.key == pygame.K_p:
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_split_hand(game.challenger_hands, game.active_challenger_hand):
                        game.execute_challenger_action("SPLIT", animate=True)
                elif event.key == pygame.K_r:
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_surrender_hand(game.active_challenger_hand):
                        game.execute_challenger_action("SURRENDER", animate=True)
                elif event.key == pygame.K_m:
                    game.sim_mode = not game.sim_mode
                elif event.key == pygame.K_s:
                    game.sim_speed = (game.sim_speed % 3) + 1
                elif event.key == pygame.K_o:
                    game.cycle_heuristic()
                elif event.key == pygame.K_t:
                    game.run_turbo_hands(brain, num_hands=50)
                elif event.key == pygame.K_n:
                    game.deal_new_round(animate=True)
                elif event.key in (pygame.K_1, pygame.K_l):
                    brain.set_use_lumen(not brain.use_lumen)
                elif event.key == pygame.K_2:
                    brain.set_blackjack_cartridge(not brain.blackjack_cartridge)
                elif event.key in (pygame.K_3, pygame.K_c):
                    brain.set_cot_enabled(not brain.cot_enabled)
                elif event.key == pygame.K_4:
                    game.rules.dealer_hits_soft_17 = not game.rules.dealer_hits_soft_17
                elif event.key == pygame.K_5:
                    game.rules.double_after_split = not game.rules.double_after_split
                elif event.key == pygame.K_6:
                    game.rules.late_surrender = not game.rules.late_surrender
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked = renderer.button_at(event.pos)
                if clicked == "decline_insurance":
                    if not game.sim_mode and game.phase == "INSURANCE_TURN":
                        game.resolve_insurance_turn(False, brain, animate=True)
                elif clicked == "take_insurance":
                    if not game.sim_mode and game.phase == "INSURANCE_TURN":
                        game.resolve_insurance_turn(True, brain, animate=True)
                elif clicked == "hit":
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("HIT", animate=True)
                elif clicked == "stand":
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN":
                        game.execute_challenger_action("STAND", animate=True)
                elif clicked == "double":
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_double_hand(game.active_challenger_hand):
                        game.execute_challenger_action("DOUBLE", animate=True)
                elif clicked == "split":
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_split_hand(game.challenger_hands, game.active_challenger_hand):
                        game.execute_challenger_action("SPLIT", animate=True)
                elif clicked == "surrender":
                    if not game.sim_mode and game.phase == "CHALLENGER_TURN" and game.can_surrender_hand(game.active_challenger_hand):
                        game.execute_challenger_action("SURRENDER", animate=True)
                elif clicked == "toggle_pause":
                    if game.sim_mode:
                        game.paused = not game.paused
                elif clicked == "step_once":
                    if game.sim_mode:
                        game.paused = True
                        game.step_simulation(brain, animate=True, use_turbo_cache=False)
                elif clicked == "toggle_mode":
                    game.sim_mode = not game.sim_mode
                    game.paused = False
                elif clicked == "cycle_speed":
                    game.sim_speed = (game.sim_speed % 3) + 1
                elif clicked == "cycle_opponent":
                    game.cycle_heuristic()
                elif clicked == "turbo_50":
                    game.run_turbo_hands(brain, num_hands=50)
                elif clicked == "deal_hand":
                    game.deal_new_round(animate=True)
                elif clicked == "reset_stats":
                    game.stats.reset()
                    brain.reset_metrics()
                    game.deal_new_round(animate=True)
                elif clicked == "toggle_lumen":
                    brain.set_use_lumen(not brain.use_lumen)
                elif clicked == "toggle_cartridge":
                    brain.set_blackjack_cartridge(not brain.blackjack_cartridge)
                elif clicked == "toggle_cot":
                    brain.set_cot_enabled(not brain.cot_enabled)
                elif clicked == "toggle_h17":
                    game.rules.dealer_hits_soft_17 = not game.rules.dealer_hits_soft_17
                elif clicked == "toggle_das":
                    game.rules.double_after_split = not game.rules.double_after_split
                elif clicked == "toggle_ls":
                    game.rules.late_surrender = not game.rules.late_surrender

        # Step AI / Simulation Loop
        if game.sim_mode:
            if not game.paused:
                if game.sim_speed == 3:
                    game.run_turbo_hands(brain, num_hands=6)
                elif game.sim_speed == 2:
                    for _ in range(3):
                        game.step_simulation(brain, animate=False, use_turbo_cache=True)
                else:
                    game.ai_think_timer -= dt
                    if game.ai_think_timer <= 0.0:
                        game.step_simulation(brain, animate=True, use_turbo_cache=False)
        else:
            if game.phase == "GEVVA_TURN":
                game.ai_think_timer -= dt
                if game.ai_think_timer <= 0.0:
                    game.step_gevva_decision(brain, animate=True, use_turbo_cache=False)

        renderer.render(game, brain, dt)

    brain.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
