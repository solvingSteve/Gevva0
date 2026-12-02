"""Comprehensive pytest suite for Gevva0 Chess Demo (LUMEN Chess_Expert + Clocks + UCI + Elo Runner)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pygame
import pytest

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import EloLimiter, PureLumenChessBrain, SimulatedChessBrain, is_stateless_cartridge, search_root_candidates
from cartridge_bridge import CARTRIDGE_ID, find_chess_cartridge_dir, load_chess_evaluator
from elo_runner import (
    TACTICAL_SUITE,
    default_gevva0_uci_command,
    elo_diff_and_los,
    estimate_elo_mle,
    run_tactical_suite,
    run_uci_match,
)
from game import CLOCK_PRESETS, ChessClock, ChessGame, has_sufficient_mating_material
from personality import MoveGradingConfig, load_personality, strip_jsonc_comments
from pieces import PieceSet
from renderer import ChessRenderer
from sound import ChessSound
from teacher_scribe import (
    TEACHER_LANGUAGES,
    ChessTeacherScribe,
    MoveExplainRequest,
    UserQuestionRequest,
    build_template_variables,
    compute_pou_deltas,
    describe_move_action,
    format_board_piece_map,
    grade_move,
    resolve_language,
    resolve_teacher_llm_path,
    sanitize_teacher_text,
    short_model_label,
    synthesize_fallback_explanation,
)

_EV = load_chess_evaluator()
ChessBoard = _EV.ChessBoard
STARTING_FEN: str = _EV.STARTING_FEN


def test_cartridge_loader_and_evaluator():
    if not os.environ.get("GEVVA0_CHESS_CARTRIDGE"):
        assert CARTRIDGE_ID == "Chess_Leela_BT4_Blindspots"
    cdir = find_chess_cartridge_dir()
    assert cdir is not None and cdir.name == CARTRIDGE_ID
    ev = load_chess_evaluator()
    assert hasattr(ev, "ChessBoard")
    assert (
        hasattr(ev, "evaluate_cartridge")
        or hasattr(ev, f"evaluate_{CARTRIDGE_ID}_cartridge")
        or hasattr(ev, "evaluate_Chess_Expert_cartridge")
    )
    b = ev.ChessBoard.from_fen(ev.STARTING_FEN)
    assert len(b.generate_legal_moves()) == 20


def test_chess_clock_and_timeout_adjudication():
    clk = ChessClock(base_ms=25_000, inc_ms=2_000, unlimited=False)
    assert ChessClock.format_time(25_000) == "0:25"
    assert ChessClock.format_time(14_350) == "0:14.3"
    assert ChessClock.format_time(1000, unlimited=True) == "∞"

    # Tick white clock down below 20s and commit move -> increment added
    assert clk.tick(6.0, 1) is None
    assert clk.white_ms == 19_000
    clk.on_move_committed(1)
    assert clk.white_ms == 21_000

    # Flagging
    assert clk.tick(22.0, 1) == 1
    assert clk.flagged_color == 1

    # Unlimited mode never flags
    uclk = ChessClock()
    uclk.apply_preset([p for p in CLOCK_PRESETS if p.unlimited][0])
    assert uclk.tick(9999.0, 1) is None
    assert ChessClock.format_time(uclk.white_ms, unlimited=uclk.unlimited) == "∞"

    # Timeout vs Insufficient Material -> Draw (White has pawn, Black only Knight -> White flags => Draw)
    game = ChessGame(mode="human_vs_human", clock_preset_key="1+0", start_fen="4k2n/8/8/8/8/8/4P3/4K3 w - - 0 1")
    assert has_sufficient_mating_material(game.board, 1)
    assert not has_sufficient_mating_material(game.board, -1)
    game.apply_move(game.board.parse_move("e2e4"), animate=False)
    game.apply_move(game.board.parse_move("h8f7"), animate=False)
    flagged = game.apply_clock_tick(65.0)
    assert flagged == 1
    assert game.game_over
    assert game.result == "1/2-1/2"
    assert "Insufficient" in game.termination


def test_chess_game_fide_rules_undo_and_pgn():
    # 1. Scholar's Mate checkmate detection
    g = ChessGame(mode="human_vs_human", clock_preset_key="10+0")
    for uci in ("e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"):
        mv = g.board.parse_move(uci)
        assert mv is not None
        g.apply_move(mv, animate=False)
    assert g.game_over
    assert g.result == "1-0"
    assert g.termination == "Checkmate"
    pgn = g.export_pgn()
    assert "Qxf7#" in pgn
    assert '[Result "1-0"]' in pgn

    # Undo restores ongoing state
    assert g.undo_move()
    assert not g.game_over
    assert g.result == "*"

    # 2. En passant & Castling & Promotion
    g_special = ChessGame(
        mode="human_vs_human",
        start_fen="r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
    )
    # Castling O-O
    mv_castle = g_special.board.parse_move("e1g1")
    assert mv_castle is not None
    # En passant exd6
    mv_ep = g_special.board.parse_move("e5d6")
    assert mv_ep is not None
    # Promotion b7b8q
    assert g_special.is_promotion_move(_EV.name_to_sq("b7"), _EV.name_to_sq("b8"))
    mv_promo = g_special.find_legal_move(_EV.name_to_sq("b7"), _EV.name_to_sq("b8"), promo=5)
    assert mv_promo is not None
    g_special.apply_move(mv_promo, animate=False)
    assert g_special.board.squares[_EV.name_to_sq("b8")] == 5

    # 3. Captured pieces & material
    cap_info = g_special.captured_pieces_and_material()
    assert cap_info["white_advantage"] > 0

    # 4. Human vs Bot undo pops 2 plies when it's human's turn
    g_hvb = ChessGame(mode="human_vs_bot", human_color=1)
    g_hvb.apply_move(g_hvb.board.parse_move("e2e4"), animate=False)
    g_hvb.apply_move(g_hvb.board.parse_move("e7e5"), animate=False)
    assert len(g_hvb.move_history) == 2
    assert g_hvb.undo_move()
    assert len(g_hvb.move_history) == 0


def test_elo_limiter_monotonicity():
    lim = EloLimiter(limit_strength=True, uci_elo=700, seed=7)
    p_low = lim.profile_for(700)
    p_mid = lim.profile_for(1500)
    p_high = lim.profile_for(2400)
    assert p_low.effective_depth <= p_mid.effective_depth <= p_high.effective_depth
    assert p_low.noise_sigma_cp > p_mid.noise_sigma_cp > p_high.noise_sigma_cp
    assert EloLimiter.clamp_elo(100) == EloLimiter.MIN_ELO
    assert EloLimiter.clamp_elo(4000) == EloLimiter.MAX_ELO

    b = SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=10)
    assert b.search_depth == 10
    assert b.set_search_depth(16) == 16
    assert b.set_search_depth(99) == 16


def test_lumen_chess_expert_vetoes_and_zero_leakage():
    brain = SimulatedChessBrain(use_lumen=True, chess_cartridge=True, use_llm=True, search_depth=2, seed=42)
    brain.load()

    # P1 Checkmate lock
    t_mate = brain.choose_move("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    assert t_mate.chosen_uci == "d1d8"
    assert t_mate.scribe_context_tokens_added == 0
    assert len(t_mate.prompt_sha256) == 64

    # P5 SEE Blunder Guard (never plays Qxe6?? into d7 pawn)
    t_see = brain.choose_move("4k3/3p4/4p3/8/8/8/4Q3/4K3 w - - 0 1")
    assert t_see.chosen_uci != "e2e6"
    e6_lbl = next((l for l, u in t_see.label_to_uci.items() if u == "e2e6"), None)
    if e6_lbl is not None:
        assert t_see.v_ca_map.get(e6_lbl, 0.0) >= 0.99

    # P6 Stalemate avoidance
    t_stale = brain.choose_move("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    assert t_stale.chosen_uci in ("g6g7", "g6e8")


def test_uci_subprocess_protocol():
    cmd = default_gevva0_uci_command(use_llm=False, depth=2)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("uci\n")
        proc.stdin.flush()
        uci_lines: list[str] = []
        while True:
            ln = proc.stdout.readline().strip()
            uci_lines.append(ln)
            if ln == "uciok":
                break
        joined = "\n".join(uci_lines)
        assert f"id name Gevva0 LUMEN {CARTRIDGE_ID}" in joined
        assert "option name UCI_LimitStrength type check" in joined
        assert "option name UCI_Elo type spin" in joined
        assert "option name SearchDepth type spin default 2 min 1 max 16" in joined

        proc.stdin.write("setoption name SearchDepth value 10\n")
        proc.stdin.write("setoption name UCI_LimitStrength value true\n")
        proc.stdin.write("setoption name UCI_Elo value 1400\n")
        proc.stdin.write("isready\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "readyok"

        proc.stdin.write("position startpos moves e2e4 e7e5\n")
        proc.stdin.write("go movetime 150\n")
        proc.stdin.flush()
        saw_info = False
        bestmove = ""
        while True:
            ln = proc.stdout.readline().strip()
            if ln.startswith("info "):
                saw_info = True
            elif ln.startswith("bestmove "):
                bestmove = ln.split()[1]
                break
        assert saw_info
        b_chk = ChessBoard.from_fen(STARTING_FEN)
        for m in ("e2e4", "e7e5"):
            b_chk.make_move(b_chk.parse_move(m))
        assert b_chk.parse_move(bestmove) is not None

        # Test go infinite + stop
        proc.stdin.write("go infinite\n")
        proc.stdin.flush()
        time.sleep(0.08)
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        bm_stop = ""
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < 3.0:
            ln = proc.stdout.readline().strip()
            if ln.startswith("bestmove "):
                bm_stop = ln.split()[1]
                break
        assert b_chk.parse_move(bm_stop) is not None

        proc.stdin.write("quit\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=3.0)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_elo_runner_math_suite_and_uci_match():
    # 1. Logistic MLE Elo math checks
    r_even, ci_even = estimate_elo_mle([(1500, 5.0, 10)])
    assert abs(r_even - 1500.0) < 1.0
    assert ci_even > 0.0

    r_strong, _ = estimate_elo_mle([(1200, 9.0, 10), (1400, 7.5, 10)])
    assert r_strong > 1500.0

    ediff, _, los = elo_diff_and_los(8, 2, 0)
    assert ediff > 200.0 and los > 95.0

    # 2. Tactical suite passes cleanly at depth 3
    suite_res = run_tactical_suite(depth=3, verbose=False)
    assert suite_res["total"] == len(TACTICAL_SUITE)
    assert suite_res["passed"] >= 22

    # 3. 2-game real UCI-vs-UCI match smoke test
    cmd = default_gevva0_uci_command(use_llm=False, depth=2)
    m_stats = run_uci_match(
        cmd,
        cmd,
        e1_opts={"UCI_LimitStrength": "false", "SearchDepth": "2"},
        e2_opts={"UCI_LimitStrength": "true", "UCI_Elo": "750", "Seed": "11"},
        games=2,
        movetime_ms=120,
        verbose=False,
    )
    assert m_stats.games == 2
    assert len(m_stats.pgns) == 2


def test_headless_pygame_renderer_and_pieces(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    try:
        ps = PieceSet()
        for code in (1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6):
            surf = ps.get_surface(code, 64)
            assert surf.get_size() == (64, 64)
            # Center pixel or bounding box has non-zero alpha
            alpha_sum = sum(surf.get_at((x, y)).a for x in range(16, 48, 4) for y in range(16, 48, 4))
            assert alpha_sum > 0

        renderer = ChessRenderer(fullscreen=False)
        sound = ChessSound(muted=True)
        sound.play("move")
        brain = PureLumenChessBrain() if is_stateless_cartridge() else SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=1)
        brain.load()
        teacher = ChessTeacherScribe(use_llm=False)
        game = ChessGame(mode="human_vs_bot", clock_preset_key="10+0")
        telem = brain.choose_move(game.board, time_limit_ms=300.0)
        assert telem.chosen_move is not None
        fen_before = game.board.to_fen()
        rec = game.apply_move(telem.chosen_move, eval_cp_side=telem.score_cp, animate=True)
        teacher.enqueue_move(
            MoveExplainRequest(
                generation=0,
                ply=rec.ply,
                move_num=1,
                mover_side=1,
                mover_kind="bot",
                mover_name="Gevva0",
                san=rec.san,
                uci=rec.uci,
                fen_before=fen_before,
                fen_after=rec.fen_after,
                win_prob=0.52,
                score_cp=telem.score_cp,
                pou_activations=telem.pou_activations,
            )
        )
        time.sleep(0.15)
        renderer.render(game, brain, dt=0.016, bot_thinking=False, teacher=teacher)
        assert "new_game" in renderer.buttons
        assert "toggle_eval_bar" in renderer.buttons
        assert "toggle_teacher_llm" in renderer.buttons
        for removed_key in ("toggle_limit_elo", "depth_minus", "depth_plus", "elo_m100", "elo_p100"):
            assert removed_key not in renderer.buttons
        assert not hasattr(renderer, "elo_slider_rect")
        assert renderer.teacher_rect.width > 200

        renderer.show_eval_bar = False
        renderer.render(game, brain, dt=0.016, bot_thinking=False, teacher=teacher)
        teacher.shutdown()
    finally:
        pygame.quit()


def test_teacher_scribe_sanitization_and_lifecycle():
    raw = "<|channel>thought\nInternal thinking<channel|>**Great move!** Controls `P13_CentralControlDomination`.\n- Nice!"
    cleaned = sanitize_teacher_text(raw)
    assert "Internal thinking" not in cleaned
    assert "<|channel>" not in cleaned
    assert "**" not in cleaned
    assert "P13_" not in cleaned
    assert "central control" in cleaned.lower()

    req = MoveExplainRequest(
        generation=0,
        ply=1,
        move_num=1,
        mover_side=1,
        mover_kind="human",
        mover_name="You",
        san="e4",
        uci="e2e4",
        fen_before=STARTING_FEN,
        fen_after="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        win_prob=0.53,
        pou_activations={"P13_CentralControlDomination": 0.92, "P14_DevelopmentAndTempoLead": 0.85},
    )
    fallback = synthesize_fallback_explanation(req)
    assert "1. e4" in fallback
    assert "P13_" not in fallback
    assert "central control" in fallback.lower()

    teacher = ChessTeacherScribe(use_llm=False)
    try:
        teacher.enqueue_move(req)
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline and len(teacher.get_messages()) < 2:
            time.sleep(0.05)
        msgs = teacher.get_messages()
        assert len(msgs) >= 2
        assert "1. e4" in msgs[-1].move_label
        teacher.on_undo(0)
        assert len(teacher.get_messages()) == 1
        teacher.reset()
        assert len(teacher.get_messages()) == 1
    finally:
        teacher.shutdown()


def test_llm_cli_resolution_and_labels():
    import run as chess_run

    parser = chess_run.build_arg_parser()
    assert parser.parse_args([]).cartridge == os.environ.get("GEVVA0_CHESS_CARTRIDGE", "Chess_Leela_BT4_Blindspots")
    a_qwen = parser.parse_args(
        ["--no-pou-bank", "--cartridge", "searchless_chess9M", "--llm", "Qwen3.5-4B-Instruct-Pure-GGUF"]
    )
    assert a_qwen.llm == "Qwen3.5-4B-Instruct-Pure-GGUF"
    assert a_qwen.no_llm is False

    a_e2b = parser.parse_args(
        ["--no-pou-bank", "--cartridge", "searchless_chess9M", "--llm", "gemma-4-E2B-it-qat-GGUF"]
    )
    assert a_e2b.llm == "gemma-4-E2B-it-qat-GGUF"
    assert a_e2b.no_llm is False

    assert short_model_label("Qwen3.5-4B-q8_0.gguf") == "Qwen 3.5 4B"
    assert short_model_label("gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf") == "Gemma 4 E2B"
    assert short_model_label("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf") == "Gemma 4 26B"

    models_dir = _DEMO_DIR.parents[1] / "models"
    if (models_dir / "gemma-4-E2B-it-qat-GGUF").is_dir():
        p_e2b = resolve_teacher_llm_path("gemma-4-E2B-it-qat-GGUF")
        assert p_e2b is not None and p_e2b.is_file() and p_e2b.suffix.lower() == ".gguf"
    if (models_dir / "Qwen3.5-4B-Instruct-Pure-GGUF").is_dir():
        p_qwen = resolve_teacher_llm_path("Qwen3.5-4B-Instruct-Pure-GGUF")
        assert p_qwen is not None and p_qwen.is_file() and p_qwen.suffix.lower() == ".gguf"

    with pytest.raises(FileNotFoundError):
        resolve_teacher_llm_path("definitely_nonexistent_model_xyz")


def test_personality_jsonc_grading_and_pou_deltas():
    import json
    import run as chess_run

    sample_jsonc = """
    /* Block comment // inside */
    {
      "url": "https://example.com//keep-slashes/*also*/", // trailing line comment
      "arr": [1, 2,],
    }
    """
    parsed = json.loads(strip_jsonc_comments(sample_jsonc))
    assert parsed["url"] == "https://example.com//keep-slashes/*also*/"
    assert parsed["arr"] == [1, 2]

    p_teacher = load_personality("teacher.jsonc")
    assert p_teacher.ui_title == "Teacher Says:"
    assert p_teacher.llm.max_tokens >= 60
    assert "{move_action_summary}" in p_teacher.user_prompt
    assert "{move_grade}" in p_teacher.user_prompt

    p_gm = load_personality("grandmaster")
    assert p_gm.ui_title == "GM Commentary:"
    assert p_gm.source_path is not None and p_gm.source_path.name == "grandmaster.jsonc"

    with pytest.raises(FileNotFoundError):
        load_personality("does_not_exist_personality.jsonc")

    args = chess_run.build_arg_parser().parse_args(["--personality", "grandmaster.jsonc"])
    assert args.personality == "grandmaster.jsonc"

    cfg = MoveGradingConfig()
    # Brilliant: best move with >= 12% margin over 2nd best
    g_bril, _, _, _, _ = grade_move(
        MoveExplainRequest(
            0, 1, 5, 1, "human", "You", "Qh5+", "d1h5", STARTING_FEN, STARTING_FEN,
            win_prob=0.78, best_alt_san="Qh5+", best_alt_win_prob=0.78,
            second_best_san="Nf3", second_best_win_prob=0.52, num_legal_moves=25,
        ),
        cfg,
    )
    assert g_bril == "Brilliant"

    # Best
    g_best, _, _, _, _ = grade_move(
        MoveExplainRequest(
            0, 1, 1, 1, "human", "You", "e4", "e2e4", STARTING_FEN, STARTING_FEN,
            win_prob=0.54, best_alt_san="e4", best_alt_win_prob=0.54,
            second_best_san="d4", second_best_win_prob=0.53, num_legal_moves=20,
        ),
        cfg,
    )
    assert g_best == "Best"

    # Very Good (~2.5% drop)
    g_vg, _, _, _, _ = grade_move(
        MoveExplainRequest(
            0, 1, 1, 1, "human", "You", "c4", "c2c4", STARTING_FEN, STARTING_FEN,
            win_prob=0.515, best_alt_san="e4", best_alt_win_prob=0.54,
        ),
        cfg,
    )
    assert g_vg == "Very Good"

    # Mistake (~10% drop)
    g_mis, _, _, _, _ = grade_move(
        MoveExplainRequest(
            0, 1, 4, 1, "human", "You", "a3", "a2a3", STARTING_FEN, STARTING_FEN,
            win_prob=0.45, best_alt_san="Nf3", best_alt_win_prob=0.55,
        ),
        cfg,
    )
    assert g_mis == "Mistake"

    # Blunder (likely lost the game: 58% -> 18%)
    g_blun, _, swing_blun, delta_blun, drop_blun = grade_move(
        MoveExplainRequest(
            0, 1, 10, 1, "human", "You", "Qxe6", "e2e6", STARTING_FEN, STARTING_FEN,
            win_prob=0.18, best_alt_san="Qd2", best_alt_win_prob=0.58,
        ),
        cfg,
    )
    assert g_blun == "Blunder"
    assert delta_blun == pytest.approx(-40.0, abs=0.2)
    assert drop_blun == pytest.approx(40.0, abs=0.2)
    assert "likely lost the game" in swing_blun.lower()

    # Directional PoU delta: P13_CentralControlDomination inverted from opponent's turn after move
    # Before: 0.50 for mover. After (opponent's perspective): 0.25 -> 1.0 - 0.25 = 0.75 for mover -> +0.25!
    deltas = compute_pou_deltas(
        {"P13_CentralControlDomination": 0.50, "P5_HangingPieceBlunderAlert": 0.10},
        {"P13_CentralControlDomination": 0.25, "P5_HangingPieceBlunderAlert": 0.10},
    )
    assert "central control" in deltas["pou_increased"].lower()
    assert "+0.25" in deltas["pou_increased"]

    p_verbose = load_personality("verbose_teacher.jsonc")
    assert p_verbose.ui_title == "Teacher Says:"
    assert p_verbose.llm.max_tokens >= 200
    v_vars = build_template_variables(
        MoveExplainRequest(
            0, 3, 1, 1, "human", "You", "Qxe6+", "e2e6", STARTING_FEN, STARTING_FEN,
            moved_piece=5, captured_piece=1, in_check=True,
            win_prob=0.18, best_alt_san="Qe5", best_alt_win_prob=0.58,
            opponent_best_reply="dxe6", opponent_reply_win_prob=0.82,
            material_balance_white=-9,
            pou_activations={"P5_HangingPieceBlunderAlert": 0.85, "P13_CentralControlDomination": 0.40},
        ),
        p_verbose.grading,
    )
    assert v_vars["opponent_best_reply"] == "dxe6"
    assert "Black leads by +9" in v_vars["material_summary"]
    assert "0.85" in v_vars["active_concepts_scored"]
    assert "hanging piece" in v_vars["tactical_warnings"].lower()


def test_multilingual_languages_and_dropdown(monkeypatch):
    import run as chess_run

    assert len(TEACHER_LANGUAGES) == 24
    assert len({lang.code for lang in TEACHER_LANGUAGES}) == 24
    assert resolve_language("es").english_name == "Spanish"
    assert resolve_language("Japanese").code == "ja"
    assert resolve_language("Français").code == "fr"
    with pytest.raises(ValueError):
        resolve_language("klingon_invalid_lang")

    args = chess_run.build_arg_parser().parse_args(["--lang", "es"])
    assert args.lang == "es"

    teacher = ChessTeacherScribe(use_llm=False, language="en")
    try:
        teacher.set_language("ja")
        req = MoveExplainRequest(
            0, 1, 1, 1, "human", "You", "e4", "e2e4", STARTING_FEN, STARTING_FEN, moved_piece=1
        )
        sys_p, usr_p = teacher._build_teacher_messages(req)
        assert "Japanese" in sys_p
        assert "Japanese" in usr_p
    finally:
        teacher.shutdown()

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    try:
        renderer = ChessRenderer(fullscreen=False)
        cjk_font = renderer._font_for_lang("zh", 13)
        wrapped = renderer._wrap_text("白方走出了非常精彩的一步棋来控制中心并准备出子", cjk_font, 140)
        assert len(wrapped) >= 2
        for line in wrapped:
            assert cjk_font.size(line)[0] <= 140

        brain = PureLumenChessBrain() if is_stateless_cartridge() else SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=1)
        brain.load()
        game = ChessGame(mode="human_vs_bot", clock_preset_key="10+0")
        t2 = ChessTeacherScribe(use_llm=False, language="ja")
        renderer.lang_dropdown_open = True
        renderer.render(game, brain, dt=0.016, bot_thinking=False, teacher=t2)
        assert "toggle_lang_dropdown" in renderer.buttons
        assert len(renderer.lang_option_rects) == 24
        t2.shutdown()
    finally:
        pygame.quit()


def test_android_chat_ui_and_qa_context(monkeypatch):
    import run as chess_run

    args = chess_run.build_arg_parser().parse_args(["--cot"])
    assert args.cot is True

    board = ChessBoard.from_fen(STARTING_FEN)
    pmap = format_board_piece_map(board)
    assert "White:" in pmap and "Black:" in pmap and "Ke1" in pmap and "Ke8" in pmap

    teacher = ChessTeacherScribe(use_llm=False, language="en")
    try:
        q_req = UserQuestionRequest(
            generation=0,
            question="Should I develop my knight to f3 next?",
            ply=2,
            fullmove=2,
            turn_side=1,
            current_fen="rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            move_list_san="1. e4 c5",
            white_clock_str="9:55",
            black_clock_str="9:58",
            time_control_label="10+0",
            clock_unlimited=False,
            last_move_summary="1... c5 (Gevva0)",
        )
        ctx = teacher._analyze_position_for_qa(q_req)
        sys_p, usr_p = teacher.build_qa_messages(q_req, ctx)
        assert "1. e4 c5" in usr_p
        assert "White 9:55 | Black 9:58" in usr_p
        assert "Active LUMEN PoU Concepts" in usr_p
        assert "Should I develop my knight to f3 next?" in usr_p

        teacher.enqueue_question(q_req)
        msgs_now = teacher.get_messages()
        assert any(m.mover_kind == "user_chat" and "knight to f3" in m.text for m in msgs_now)

        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline:
            if any(m.mover_kind == "teacher_chat" for m in teacher.get_messages()):
                break
            time.sleep(0.05)
        msgs_done = teacher.get_messages()
        assert any(m.mover_kind == "teacher_chat" for m in msgs_done)

        monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
        monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
        try:
            renderer = ChessRenderer(fullscreen=False)
            brain = PureLumenChessBrain() if is_stateless_cartridge() else SimulatedChessBrain(use_lumen=True, chess_cartridge=True, search_depth=1)
            brain.load()
            game = ChessGame(mode="human_vs_bot", clock_preset_key="10+0")
            renderer.chat_input_active = True
            renderer.chat_input_text = "What is Black's plan?"
            renderer.render(game, brain, dt=0.016, bot_thinking=False, teacher=teacher)
            assert renderer.teacher_rect.width >= 550
            assert renderer.moves_rect.left >= renderer.clock_card_rect.right
            assert renderer.chat_input_rect.width >= 400
            assert "chat_send" in renderer.buttons
            assert renderer.teacher_rect.bottom < renderer.SIDEBAR_Y + renderer.SIDEBAR_H
        finally:
            pygame.quit()
    finally:
        teacher.shutdown()


def test_human_vs_bot_pronouns_and_prompts():
    for fname in ("teacher.jsonc", "verbose_teacher.jsonc", "grandmaster.jsonc"):
        p = load_personality(fname)
        h_sys, h_usr = p.prompts_for("human")
        b_sys, b_usr = p.prompts_for("bot")
        assert h_sys != b_sys
        assert h_usr != b_usr
        assert "third person" in b_sys.lower()

    human_req = MoveExplainRequest(
        0, 1, 1, 1, "human", "You", "e4", "e2e4", STARTING_FEN, STARTING_FEN, moved_piece=1
    )
    bot_req = MoveExplainRequest(
        0, 2, 1, -1, "bot", "Gevva0", "c5", "c7c5", STARTING_FEN, STARTING_FEN, moved_piece=-1
    )
    assert describe_move_action(human_req)["move_action_summary"].startswith("You (White)")
    assert describe_move_action(bot_req)["move_action_summary"].startswith("The Bot (Black)")
    assert synthesize_fallback_explanation(bot_req).startswith("The Bot played")

    teacher = ChessTeacherScribe(use_llm=False, personality="teacher.jsonc")
    try:
        h_sys, h_usr = teacher._build_teacher_messages(human_req)
        b_sys, b_usr = teacher._build_teacher_messages(bot_req)
        assert "second person" in h_sys.lower()
        assert "third person" in b_sys.lower()
        assert "The Bot (Black)" in b_usr
        assert "You (White)" in h_usr
    finally:
        teacher.shutdown()
