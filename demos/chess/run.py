"""Interactive Gevva0 Chess Demo Runner (Stateless LUMEN Cartridge + Teacher SCRIBE LLM).

Usage:
    uv run python demos/chess/run.py --no-pou-bank --no-llm
    uv run python demos/chess/run.py --no-pou-bank --cartridge Chess_Leela_BT4_Blindspots --llm gemma-4-E2B-it-qat-GGUF --personality teacher.jsonc
    uv run python demos/chess/run.py --no-pou-bank --cartridge Chess_Leela_BT4_Blindspots --llm Qwen3.5-4B-Instruct-Pure-GGUF --personality grandmaster.jsonc
    uv run python demos/chess/run.py --mode human_vs_human --tc 10+0 --no-llm
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import pygame

_DEMO_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _DEMO_DIR.parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--cartridge", type=str, default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.cartridge:
    os.environ["GEVVA0_CHESS_CARTRIDGE"] = _pre_args.cartridge

from brain import BaseChessBrain, ChessTier1Brain, PureLumenChessBrain, SimulatedChessBrain, is_stateless_cartridge
from cartridge_bridge import CARTRIDGE_ID, DEFAULT_CARTRIDGE_ID
from game import CLOCK_PRESET_MAP, ChessClock, ChessGame
from personality import load_personality
from renderer import ChessRenderer
from sound import ChessSound
from teacher_scribe import (
    ChessTeacherScribe,
    MoveExplainRequest,
    UserQuestionRequest,
    resolve_language,
    resolve_teacher_llm_path,
    short_model_label,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gevva0 Chess Showcase (Stateless LUMEN Cartridge + Teacher SCRIBE LLM)")
    parser.add_argument("--mode", choices=["human_vs_bot", "human_vs_human", "bot_vs_bot"], default="human_vs_bot")
    parser.add_argument("--play-as", choices=["white", "black"], default="white")
    parser.add_argument("--tc", type=str, default="10+0", help="Time control preset or 'M+S' or 'unlimited'")
    parser.add_argument("--simulate", action="store_true", help="CPU-only mode without Teacher LLM")
    parser.add_argument("--no-llm", action="store_true", help="Run Chess Cartridge directly without Teacher LLM")
    parser.add_argument(
        "--llm",
        "--model",
        dest="llm",
        type=str,
        default=None,
        help="LLM model folder/name or GGUF path from models/ for Teacher SCRIBE (e.g. gemma-4-E2B-it-qat-GGUF or Qwen3.5-4B-Instruct-Pure-GGUF)",
    )
    parser.add_argument(
        "--personality",
        type=str,
        default=None,
        help="Teacher personality .jsonc file from demos/chess/personalities/ or path (default: teacher.jsonc)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        help="Teacher output language code or name (e.g. en, es, zh, ja, fr, de, hi)",
    )
    parser.add_argument(
        "--cot",
        action="store_true",
        help="Enable Chain-of-Thought reasoning for interactive Teacher Q&A (recommended for 26B A4B)",
    )
    parser.add_argument(
        "--cartridge",
        type=str,
        default=os.environ.get("GEVVA0_CHESS_CARTRIDGE", DEFAULT_CARTRIDGE_ID),
        help=f"LUMEN chess cartridge ID (default: {DEFAULT_CARTRIDGE_ID}; e.g. Chess_Leela_BT4)",
    )
    parser.add_argument(
        "--engine",
        choices=["pure_lumen", "pure_lumen_system1", "hybrid"],
        default="pure_lumen",
        help="Engine mode for LUMEN execution",
    )
    parser.add_argument("--mcts-sims", type=int, default=400, help="Simulations parameter for compatible cartridges")
    parser.add_argument("--no-pou-bank", "--cartridge-only", action="store_false", dest="load_pou_bank", default=False, help="Skip 1,000-PoU bank (~1GB VRAM saved)")
    parser.add_argument("--load-pou-bank", action="store_true", dest="load_pou_bank", help="Load full 1,000-PoU bank alongside cartridge")
    parser.add_argument("--no-lumen", action="store_false", dest="lumen", default=True)
    parser.add_argument("--no-cartridge", action="store_false", dest="use_cartridge", default=True)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    resolved_llm: Path | None = None
    if args.llm:
        try:
            resolved_llm = resolve_teacher_llm_path(args.llm)
        except FileNotFoundError as exc:
            print(f"[Error] {exc}")
            sys.exit(2)

    try:
        personality = load_personality(args.personality)
        initial_lang = resolve_language(args.lang)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[Error] {exc}")
        sys.exit(2)

    llm_label = short_model_label(resolved_llm)
    renderer = ChessRenderer(fullscreen=args.fullscreen, llm_label=llm_label)
    pygame.key.stop_text_input()
    pygame.key.set_repeat(380, 35)
    sound = ChessSound(muted=args.mute)

    teacher_llm_on = (not args.no_llm) and (not args.simulate)
    stateless = is_stateless_cartridge()

    if stateless or (args.no_llm and not args.simulate and args.engine in ("pure_lumen", "pure_lumen_system1")):
        brain: BaseChessBrain = PureLumenChessBrain(
            engine_mode=args.engine,
            mcts_sims=args.mcts_sims,
            limit_strength=False,
            seed=args.seed,
        )
        brain.set_use_lumen(args.lumen)
        brain.set_chess_cartridge(args.use_cartridge)
        teacher_tag = f"{llm_label} Teacher" if teacher_llm_on else "Cartridge Scribe"
        detail = f"Stateless Cartridge [{CARTRIDGE_ID}] • {teacher_tag}"
    elif args.simulate or args.no_llm:
        brain = SimulatedChessBrain(
            use_lumen=args.lumen,
            chess_cartridge=args.use_cartridge,
            load_pou_bank=args.load_pou_bank,
            use_llm=not args.no_llm,
            limit_strength=False,
            seed=args.seed,
        )
        detail = f"Stateless Cartridge [{CARTRIDGE_ID}] (No LLM)" if args.no_llm else f"[{CARTRIDGE_ID}] + Simulated Teacher"
    else:
        tier1_kwargs: dict = dict(
            use_lumen=args.lumen,
            chess_cartridge=args.use_cartridge,
            load_pou_bank=args.load_pou_bank,
            use_llm=True,
            limit_strength=False,
            seed=args.seed,
        )
        if resolved_llm is not None:
            tier1_kwargs["model_path"] = resolved_llm
        brain = ChessTier1Brain(**tier1_kwargs)
        detail = f"Loading {llm_label} + LUMEN [{CARTRIDGE_ID}]..."

    renderer.render_loading(f"Initializing {brain.name}...", detail=detail)
    pygame.event.pump()
    brain.load_async()

    clock = pygame.time.Clock()
    while not brain.ready and brain.loading:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                brain.shutdown()
                pygame.quit()
                return
        renderer.render_loading(f"Initializing {brain.name}...", detail=detail)
        clock.tick(30)

    if not brain.ready and brain.error:
        print(f"[Notice] Falling back to SimulatedChessBrain ({brain.error})")
        brain = SimulatedChessBrain(
            use_lumen=args.lumen,
            chess_cartridge=args.use_cartridge,
            load_pou_bank=False,
            use_llm=False,
            limit_strength=False,
            seed=args.seed,
        )
        brain.load()

    teacher_eval_lock = threading.Lock()
    pending_teacher_eval_cp: int | None = None

    def _on_teacher_eval(white_cp: int) -> None:
        nonlocal pending_teacher_eval_cp
        with teacher_eval_lock:
            pending_teacher_eval_cp = int(white_cp)

    teacher = ChessTeacherScribe(
        use_llm=teacher_llm_on,
        model_path=resolved_llm,
        on_eval_update=_on_teacher_eval,
        personality=personality,
        language=initial_lang.code,
        enable_cot=args.cot,
    )
    if teacher_llm_on:
        teacher.load_llm_async()

    human_color = 1 if args.play_as == "white" else -1
    game = ChessGame(mode=args.mode, human_color=human_color, clock_preset_key=args.tc)

    # Background bot search state
    search_lock = threading.Lock()
    search_generation = 0
    bot_thinking = False
    bot_stop_event: threading.Event | None = None
    pending_bot_result: tuple[int, object] | None = None
    low_time_warned = {1: False, -1: False}

    def cancel_bot_search() -> None:
        nonlocal search_generation, bot_thinking, bot_stop_event, pending_bot_result
        with search_lock:
            search_generation += 1
            if bot_stop_event is not None:
                bot_stop_event.set()
            bot_thinking = False
            pending_bot_result = None

    def dispatch_bot_search() -> None:
        nonlocal bot_thinking, bot_stop_event
        with search_lock:
            if bot_thinking or not game.is_bot_turn():
                return
            gen = search_generation
            board_snap = game.board.copy()
            ev = threading.Event()
            bot_stop_event = ev
            bot_thinking = True

            if game.clock.unlimited:
                budget_ms = 2200.0
            else:
                rem = float(game.clock.time_for(board_snap.turn))
                budget_ms = max(60.0, min(3500.0, rem / 24.0 + 0.7 * game.clock.inc_ms))

        def _worker() -> None:
            nonlocal bot_thinking, pending_bot_result
            telem = brain.choose_move(board_snap, time_limit_ms=budget_ms, stop_event=ev)
            with search_lock:
                if gen == search_generation and not ev.is_set():
                    pending_bot_result = (gen, telem)
                bot_thinking = False

        threading.Thread(target=_worker, daemon=True, name="chess-gui-bot").start()

    def play_move_sound(rec) -> None:
        if game.game_over:
            sound.play("game_over")
        elif "+" in rec.san or "#" in rec.san:
            sound.play("check")
        elif rec.san.startswith("O-O"):
            sound.play("castle")
        elif "=" in rec.san:
            sound.play("promote")
        elif rec.captured_piece != 0:
            sound.play("capture")
        else:
            sound.play("move")

    def enqueue_teacher_explanation(
        *,
        fen_before: str,
        move_num: int,
        mover_side: int,
        mover_kind: str,
        mover_name: str,
        rec,
        telem=None,
    ) -> None:
        in_chk = game.board.in_check()
        is_mate = game.game_over and game.termination == "Checkmate"
        is_stale = game.game_over and game.termination == "Stalemate"
        wp = getattr(telem, "win_prob", None) if telem is not None else None
        score_cp = getattr(telem, "score_cp", None) if telem is not None else None
        scribe_pkt = getattr(telem, "scribe_packet", "") if telem is not None else ""
        pou_before = dict(getattr(telem, "pou_activations", {}) or {}) if telem is not None else {}
        blunder = getattr(telem, "blunder_avoided", None) if telem is not None else None
        cands = list(getattr(telem, "candidates", []) or []) if telem is not None else []
        num_legal = int(getattr(telem, "nodes", 0)) if telem is not None else 0
        best_alt_san = cands[0].san if cands else None
        best_alt_wp = wp if cands else None
        second_san = cands[1].san if len(cands) >= 2 else None
        second_wp = (1.0 / (1.0 + (2.718281828459045 ** (-0.00368208 * cands[1].score_cp)))) if len(cands) >= 2 else None

        req = MoveExplainRequest(
            generation=0,
            ply=rec.ply,
            move_num=move_num,
            mover_side=mover_side,
            mover_kind=mover_kind,
            mover_name=mover_name,
            san=rec.san,
            uci=rec.uci,
            fen_before=fen_before,
            fen_after=rec.fen_after,
            moved_piece=rec.moved_piece,
            captured_piece=rec.captured_piece,
            in_check=in_chk,
            is_checkmate=is_mate,
            is_stalemate=is_stale,
            game_over_desc=f"{game.result} ({game.termination})" if game.game_over else "",
            win_prob=wp,
            score_cp=score_cp,
            scribe_packet=scribe_pkt,
            pou_activations={},
            pou_before=pou_before,
            blunder_avoided=blunder,
            candidates=cands,
            best_alt_san=best_alt_san,
            best_alt_win_prob=best_alt_wp,
            second_best_san=second_san,
            second_best_win_prob=second_wp,
            num_legal_moves=num_legal,
            game_phase=int(getattr(telem, "phase", 12)) if telem is not None else 12,
        )
        renderer.teacher_scroll_offset = 0
        teacher.enqueue_move(req)

    def try_human_move(from_sq: int, to_sq: int, promo: int = 0) -> bool:
        if not game.is_human_turn():
            return False
        if promo == 0 and game.is_promotion_move(from_sq, to_sq):
            renderer.pending_promo = (from_sq, to_sq)
            return False
        mv = game.find_legal_move(from_sq, to_sq, promo=promo)
        if mv is None:
            return False
        fen_before = game.board.to_fen()
        mover_side = game.board.turn
        move_num = game.board.fullmove
        rec = game.apply_move(mv, mover_tag="Human")
        renderer.selected_sq = None
        renderer.pending_promo = None
        renderer.annotated_squares.clear()
        play_move_sound(rec)
        mover_name = "You" if game.mode == "human_vs_bot" else ("White" if mover_side == 1 else "Black")
        enqueue_teacher_explanation(
            fen_before=fen_before,
            move_num=move_num,
            mover_side=mover_side,
            mover_kind="human",
            mover_name=mover_name,
            rec=rec,
        )
        return True

    def set_chat_focus(active: bool) -> None:
        if renderer.chat_input_active == active:
            return
        renderer.chat_input_active = active
        if active:
            pygame.key.start_text_input()
        else:
            pygame.key.stop_text_input()

    def submit_chat_question() -> None:
        q = renderer.chat_input_text.strip()
        if not q:
            return
        hist_tokens: list[str] = []
        hist = game.move_history
        for i in range(0, len(hist), 2):
            mnum = i // 2 + 1
            if i + 1 < len(hist):
                hist_tokens.append(f"{mnum}. {hist[i].san} {hist[i + 1].san}")
            else:
                hist_tokens.append(f"{mnum}. {hist[i].san}")
        last_rec = hist[-1] if hist else None
        last_summary = (
            f"{(last_rec.ply + 1) // 2}{'...' if last_rec.ply % 2 == 0 else '.'} {last_rec.san} ({last_rec.mover_tag or 'Move'})"
            if last_rec is not None
            else "Game start"
        )
        req = UserQuestionRequest(
            generation=0,
            question=q,
            ply=len(hist),
            fullmove=game.board.fullmove,
            turn_side=game.board.turn,
            current_fen=game.board.to_fen(),
            move_list_san=" ".join(hist_tokens),
            white_clock_str=ChessClock.format_time(game.clock.white_ms, unlimited=game.clock.unlimited),
            black_clock_str=ChessClock.format_time(game.clock.black_ms, unlimited=game.clock.unlimited),
            time_control_label=game.clock_preset_key,
            clock_unlimited=game.clock.unlimited,
            game_mode=game.mode,
            human_color=game.human_color,
            game_over_desc=f"{game.result} ({game.termination})" if game.game_over else "",
            last_move_summary=last_summary,
        )
        renderer.chat_input_text = ""
        renderer.teacher_scroll_offset = 0
        teacher.enqueue_question(req)

    running = True
    while running:
        dt = clock.tick(args.fps) / 1000.0
        game.update_animation(dt)

        # Apply any pending human-move Cartridge eval update from Teacher Scribe
        with teacher_eval_lock:
            upd_cp = pending_teacher_eval_cp
            pending_teacher_eval_cp = None
        if upd_cp is not None:
            game.eval_cp_white = upd_cp

        # Apply completed bot search if generation matches
        with search_lock:
            done_item = pending_bot_result
            pending_bot_result = None
            cur_gen = search_generation
        if done_item is not None:
            gen, telem = done_item
            if gen == cur_gen and not game.game_over and game.is_bot_turn() and telem.chosen_move is not None:
                if telem.chosen_move in game.legal_moves:
                    fen_before = game.board.to_fen()
                    mover_side = game.board.turn
                    move_num = game.board.fullmove
                    rec = game.apply_move(telem.chosen_move, eval_cp_side=telem.score_cp, mover_tag="Gevva0")
                    play_move_sound(rec)
                    bot_label = "Gevva0" if game.mode == "human_vs_bot" else f"Gevva0 ({'W' if mover_side == 1 else 'B'})"
                    enqueue_teacher_explanation(
                        fen_before=fen_before,
                        move_num=move_num,
                        mover_side=mover_side,
                        mover_kind="bot",
                        mover_name=bot_label,
                        rec=rec,
                        telem=telem,
                    )

        # Tick clocks
        flagged = game.apply_clock_tick(dt)
        if flagged is not None:
            cancel_bot_search()
            sound.play("game_over")
        elif not game.clock.unlimited and not game.game_over:
            t_cur = game.clock.time_for(game.board.turn)
            if t_cur < 10_000 and not low_time_warned[game.board.turn]:
                low_time_warned[game.board.turn] = True
                sound.play("low_time")

        # Launch bot move automatically if it's bot's turn
        if game.is_bot_turn() and not bot_thinking:
            dispatch_bot_search()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.TEXTINPUT:
                if renderer.chat_input_active and len(renderer.chat_input_text) < 240:
                    renderer.chat_input_text += event.text
            elif event.type == pygame.KEYDOWN:
                if renderer.chat_input_active:
                    if event.key == pygame.K_ESCAPE:
                        set_chat_focus(False)
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        submit_chat_question()
                    elif event.key == pygame.K_BACKSPACE:
                        renderer.chat_input_text = renderer.chat_input_text[:-1]
                    continue

                if event.key == pygame.K_ESCAPE:
                    if renderer.lang_dropdown_open:
                        renderer.lang_dropdown_open = False
                    elif renderer.pending_promo is not None:
                        renderer.pending_promo = None
                    else:
                        running = False
                elif event.key == pygame.K_n:
                    cancel_bot_search()
                    game.new_game()
                    teacher.reset()
                    low_time_warned = {1: False, -1: False}
                    renderer.selected_sq = None
                    renderer.pending_promo = None
                    renderer.teacher_scroll_offset = 0
                elif event.key == pygame.K_f:
                    game.flipped = not game.flipped
                elif event.key in (pygame.K_u, pygame.K_z):
                    cancel_bot_search()
                    if game.undo_move():
                        teacher.on_undo(len(game.move_history))
                        renderer.selected_sq = None
                        renderer.pending_promo = None
                        renderer.teacher_scroll_offset = 0
                elif event.key == pygame.K_SPACE:
                    game.clock.paused = not game.clock.paused
                elif event.key == pygame.K_m:
                    sound.muted = not sound.muted
                    renderer.set_toast(f"Audio {'Muted' if sound.muted else 'On'}")
                elif event.key in (pygame.K_1, pygame.K_l):
                    brain.set_use_lumen(not brain.use_lumen)
                elif event.key == pygame.K_2:
                    brain.set_chess_cartridge(not brain.chess_cartridge)
                elif event.key == pygame.K_e:
                    renderer.show_eval_bar = not renderer.show_eval_bar
                    renderer.set_toast(f"Eval Bar {'Shown' if renderer.show_eval_bar else 'Hidden'}")

            elif event.type == pygame.MOUSEWHEEL:
                mpos = pygame.mouse.get_pos()
                if renderer.teacher_rect.collidepoint(mpos):
                    if event.y > 0:
                        renderer.teacher_scroll_offset = min(renderer._teacher_max_scroll, renderer.teacher_scroll_offset + 36)
                    elif event.y < 0:
                        renderer.teacher_scroll_offset = max(0, renderer.teacher_scroll_offset - 36)
                else:
                    if event.y > 0:
                        renderer.move_scroll_offset = min(max(0, len(game.move_history) // 2), renderer.move_scroll_offset + 1)
                    elif event.y < 0:
                        renderer.move_scroll_offset = max(0, renderer.move_scroll_offset - 1)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 3:
                    sq = renderer.square_at(event.pos, game.flipped)
                    if sq is not None:
                        if sq in renderer.annotated_squares:
                            renderer.annotated_squares.remove(sq)
                        else:
                            renderer.annotated_squares.add(sq)
                elif event.button == 1:
                    # 1. Promotion modal priority
                    if renderer.pending_promo is not None:
                        p_choice = renderer.promo_at(event.pos)
                        if p_choice is not None:
                            f_sq, t_sq = renderer.pending_promo
                            try_human_move(f_sq, t_sq, promo=p_choice)
                        else:
                            renderer.pending_promo = None
                        continue

                    # 1b. Language dropdown popup priority
                    if renderer.lang_dropdown_open:
                        lang_code = renderer.lang_option_at(event.pos)
                        if lang_code is not None:
                            spec = teacher.set_language(lang_code)
                            renderer.lang_dropdown_open = False
                            renderer.set_toast(f"Teacher language: {spec.english_name}")
                        else:
                            renderer.lang_dropdown_open = False
                        continue

                    # 1c. Android chat input & Send button priority
                    if renderer.chat_input_rect.collidepoint(event.pos):
                        set_chat_focus(True)
                        continue
                    if renderer.button_at(event.pos) == "chat_send":
                        submit_chat_question()
                        continue
                    if renderer.chat_input_active:
                        set_chat_focus(False)

                    # 2. Sidebar buttons
                    clicked = renderer.button_at(event.pos)
                    if clicked is not None:
                        if clicked == "mode_hvb":
                            cancel_bot_search()
                            game.set_mode("human_vs_bot")
                        elif clicked == "mode_hvh":
                            cancel_bot_search()
                            game.set_mode("human_vs_human")
                        elif clicked == "mode_bvb":
                            cancel_bot_search()
                            game.set_mode("bot_vs_bot")
                        elif clicked == "side_w":
                            cancel_bot_search()
                            game.set_human_color(1)
                        elif clicked == "side_b":
                            cancel_bot_search()
                            game.set_human_color(-1)
                        elif clicked == "new_game":
                            cancel_bot_search()
                            game.new_game()
                            teacher.reset()
                            low_time_warned = {1: False, -1: False}
                            renderer.selected_sq = None
                            renderer.teacher_scroll_offset = 0
                        elif clicked == "flip_board":
                            game.flipped = not game.flipped
                        elif clicked == "undo_move":
                            cancel_bot_search()
                            if game.undo_move():
                                teacher.on_undo(len(game.move_history))
                                renderer.selected_sq = None
                                renderer.teacher_scroll_offset = 0
                        elif clicked == "resign":
                            cancel_bot_search()
                            loser = game.human_color if game.mode == "human_vs_bot" else game.board.turn
                            game.resign(loser)
                            sound.play("game_over")
                        elif clicked == "toggle_clock_pause":
                            game.clock.paused = not game.clock.paused
                        elif clicked == "toggle_mute":
                            sound.muted = not sound.muted
                            renderer.set_toast(f"Audio {'Muted' if sound.muted else 'On'}")
                        elif clicked.startswith("tc_"):
                            cancel_bot_search()
                            key = clicked[3:]
                            game.set_clock_preset(key, reset_game=False)
                            renderer.set_toast(f"Clock set to {CLOCK_PRESET_MAP[key].label}")
                        elif clicked == "clk_base_m":
                            b_m = max(1, round(game.clock.base_ms / 60_000) - 1)
                            game.set_custom_clock(b_m, game.clock.inc_ms // 1000, unlimited=False)
                        elif clicked == "clk_base_p":
                            b_m = min(90, round(game.clock.base_ms / 60_000) + 1)
                            game.set_custom_clock(b_m, game.clock.inc_ms // 1000, unlimited=False)
                        elif clicked == "clk_inc_m":
                            i_s = max(0, (game.clock.inc_ms // 1000) - 1)
                            b_m = max(1, round(game.clock.base_ms / 60_000))
                            game.set_custom_clock(b_m, i_s, unlimited=False)
                        elif clicked == "clk_inc_p":
                            i_s = min(60, (game.clock.inc_ms // 1000) + 1)
                            b_m = max(1, round(game.clock.base_ms / 60_000))
                            game.set_custom_clock(b_m, i_s, unlimited=False)
                        elif clicked == "copy_fen":
                            fen = game.board.to_fen()
                            try:
                                pygame.scrap.init()
                                pygame.scrap.put(pygame.SCRAP_TEXT, fen.encode("utf-8"))
                            except Exception:
                                pass
                            print(f"[FEN] {fen}")
                            renderer.set_toast("FEN copied & logged to console")
                        elif clicked == "save_pgn":
                            out_dir = _DEMO_DIR / "games"
                            out_dir.mkdir(parents=True, exist_ok=True)
                            pgn_path = out_dir / f"gevva0_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pgn"
                            pgn_path.write_text(game.export_pgn(), encoding="utf-8")
                            print(f"[PGN] Saved to {pgn_path}")
                            renderer.set_toast(f"Saved {pgn_path.name}")
                        elif clicked == "toggle_lumen":
                            brain.set_use_lumen(not brain.use_lumen)
                        elif clicked == "toggle_cartridge":
                            brain.set_chess_cartridge(not brain.chess_cartridge)
                        elif clicked == "toggle_eval_bar":
                            renderer.show_eval_bar = not renderer.show_eval_bar
                            renderer.set_toast(f"Eval Bar {'Shown' if renderer.show_eval_bar else 'Hidden'}")
                        elif clicked == "toggle_teacher_llm":
                            enabled = teacher.set_llm_enabled(not teacher.llm_enabled)
                            if enabled and teacher.llm_status == "loading":
                                renderer.set_toast(f"Loading {teacher.llm_display_name} Teacher...")
                            elif enabled:
                                renderer.set_toast(f"{teacher.llm_display_name} Teacher ON")
                            else:
                                renderer.set_toast("Teacher: Cartridge Scribe")
                        elif clicked == "toggle_lang_dropdown":
                            renderer.lang_dropdown_open = not renderer.lang_dropdown_open
                        continue

                    # 3. Board click / drag start
                    sq = renderer.square_at(event.pos, game.flipped)
                    if sq is not None:
                        renderer.annotated_squares.clear()
                        if game.is_human_turn():
                            p = game.board.squares[sq]
                            is_own = p != 0 and ((p > 0) == (game.board.turn > 0))
                            if renderer.selected_sq is not None and sq != renderer.selected_sq:
                                if try_human_move(renderer.selected_sq, sq):
                                    continue
                            if is_own:
                                renderer.selected_sq = sq
                                renderer.dragging_sq = sq
                                renderer.drag_pos = event.pos
                            else:
                                renderer.selected_sq = None

            elif event.type == pygame.MOUSEMOTION:
                if renderer.dragging_sq is not None:
                    renderer.drag_pos = event.pos

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if renderer.dragging_sq is not None:
                    drop_sq = renderer.square_at(event.pos, game.flipped)
                    src_sq = renderer.dragging_sq
                    renderer.dragging_sq = None
                    if drop_sq is not None and drop_sq != src_sq:
                        try_human_move(src_sq, drop_sq)

        renderer.render(game, brain, dt, bot_thinking=bot_thinking, teacher=teacher)

    cancel_bot_search()
    teacher.shutdown()
    brain.shutdown()
    pygame.quit()


if __name__ == "__main__":
    main()
