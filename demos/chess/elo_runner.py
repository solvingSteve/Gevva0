"""Automated CLI Elo Evaluation Runner, UCI Match Driver, and Tactical Benchmark Suite.

Evaluates Gevva0 LUMEN + Chess_Expert (or any external UCI engine such as Stockfish) via:
  1. `--mode suite`   : 24-position Tactical & Endgame Benchmark Suite (Mate, Forks, Pins, SEE, Endgames).
  2. `--mode match`   : Head-to-head UCI-vs-UCI match across a balanced 12-opening FEN book (swapped colors).
  3. `--mode gauntlet`: Elo calibration gauntlet against Stockfish `UCI_LimitStrength` (if found) or
                        a multi-tier internal `UCI_Elo` anchor ladder, outputting Logistic MLE Elo + 95% CI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import EloLimiter, PureLumenChessBrain, SimulatedChessBrain, is_stateless_cartridge
from cartridge_bridge import CARTRIDGE_ID, load_chess_evaluator

_EV = load_chess_evaluator()
ChessBoard = _EV.ChessBoard
STARTING_FEN: str = _EV.STARTING_FEN


# 12 Balanced Opening Positions (each played twice with swapped colors)
OPENING_BOOK: list[tuple[str, str]] = [
    ("Startpos", STARTING_FEN),
    ("Ruy Lopez", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("Italian Game", "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ("French Winawer", "rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    ("Caro-Kann Classical", "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5"),
    ("Queen's Gambit Declined", "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4"),
    ("King's Indian", "rnbqkb1r/pppppp1p/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4"),
    ("Nimzo-Indian", "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    ("English Opening", "rnbqkbnr/pppp1ppp/8/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR w KQkq - 0 3"),
    ("Scotch Game", "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3"),
    ("Slav Defense", "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 3"),
]


@dataclass(frozen=True)
class TacticalPuzzle:
    puzzle_id: str
    category: str
    fen: str
    expected_uci: tuple[str, ...]
    forbidden_uci: tuple[str, ...] = ()
    elo_weight: int = 1400


# 24 Verified FIDE Tactical, Veto & Endgame Benchmark Positions
TACTICAL_SUITE: tuple[TacticalPuzzle, ...] = (
    TacticalPuzzle("M1_01", "P1 Checkmate (Back-Rank)", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", ("d1d8",), (), 900),
    TacticalPuzzle("M1_02", "P1 Checkmate (Smothered)", "6rk/6pp/8/6N1/8/8/8/6K1 w - - 0 1", ("g5f7",), (), 1100),
    TacticalPuzzle("M1_03", "P1 Checkmate (Q+B Battery)", "5rk1/5ppp/8/8/8/2Q5/1B3PPP/6K1 w - - 0 1", ("c3g7",), (), 1000),
    TacticalPuzzle("M1_04", "P1 Checkmate (Arabian)", "7k/2R5/5N2/8/8/8/8/6K1 w - - 0 1", ("c7h7",), (), 1200),
    TacticalPuzzle("M1_05", "P1 Checkmate (Anastasia)", "8/4N1pk/8/3R4/8/8/8/6K1 w - - 0 1", ("d5h5",), (), 1250),
    TacticalPuzzle("M1_06", "P1 Checkmate (Promotion)", "5rk1/4P1pp/8/2B5/8/8/8/6K1 w - - 0 1", ("e7f8q", "e7f8r"), (), 1300),
    TacticalPuzzle("P3_01", "P3 Back-Rank Mate Defense", "3r2k1/p4ppp/8/Q7/8/8/5PPP/6K1 w - - 0 1", ("h2h3", "g2g3", "h2h4", "g2g4", "a5e1", "a5a1", "a5d8"), ("a5b4", "a5a4"), 1350),
    TacticalPuzzle("P3_02", "P3 Stop Mate-in-1 Threat", "6k1/5ppp/8/8/8/2b5/5PPP/3rR1K1 w - - 0 1", ("e1d1",), ("e1e8",), 1200),
    TacticalPuzzle("P8_01", "P8 Knight Royal Fork", "4k3/1q6/8/1N6/8/8/8/4K3 w - - 0 1", ("b5d6",), (), 1250),
    TacticalPuzzle("P8_02", "P8 Knight Family Fork", "r3k3/8/4q3/1N6/8/8/8/6K1 w - - 0 1", ("b5c7",), (), 1400),
    TacticalPuzzle("P8_03", "P8 Pawn Fork", "4k3/8/2r1n3/8/3P4/8/8/4K3 w - - 0 1", ("d4d5",), (), 1150),
    TacticalPuzzle("P8_04", "P8 Queen Check+Rook Fork", "r5k1/8/8/8/8/8/3Q4/4K3 w - - 0 1", ("d2d5", "d2a2"), (), 1300),
    TacticalPuzzle("P9_01", "P9 Rook Skewer (K+Q)", "4k2q/8/8/8/8/8/8/R3K3 w - - 0 1", ("a1a8",), (), 1350),
    TacticalPuzzle("P9_02", "P9 Bishop Skewer (K+Q)", "6q1/8/4k3/8/8/8/8/3BK3 w - - 0 1", ("d1b3",), (), 1450),
    TacticalPuzzle("P10_01", "P10 Discovered Check Wins Q", "4k3/8/8/3q4/8/8/4B3/4R1K1 w - - 0 1", ("e2c4", "e2f3"), (), 1600),
    TacticalPuzzle("P5_01", "P5 SEE Blunder Guard (No Qxe6)", "4k3/3p4/4p3/8/8/8/4Q3/4K3 w - - 0 1", (), ("e2e6",), 1200),
    TacticalPuzzle("P5_02", "P5 Winning Capture (Rxa8+)", "r3k3/8/8/8/8/8/R7/4K3 w - - 0 1", ("a2a8",), (), 1000),
    TacticalPuzzle("P5_03", "P5 Free Queen Capture", "4k3/8/3q4/8/8/8/3R4/4K3 w - - 0 1", ("d2d6",), (), 950),
    TacticalPuzzle("P6_01", "P6 Avoid Stalemate & Mate", "7k/8/5KQ1/8/8/8/8/8 w - - 0 1", ("g6g7", "g6e8"), ("f6f7",), 1300),
    TacticalPuzzle("P4_01", "P4 Promotion Advance", "7k/4P3/8/8/8/8/8/4K3 w - - 0 1", ("e7e8q", "e7e8r"), (), 1050),
    TacticalPuzzle("P29_01", "P29 Rule of the Square", "8/8/8/P7/8/8/7k/4K3 w - - 0 1", ("a5a6",), (), 1400),
    TacticalPuzzle("P28_01", "P28 Endgame Opposition", "4k3/8/8/4PK2/8/8/8/8 w - - 0 1", ("f5e6", "f5f6", "f5g6", "e5e6"), (), 1500),
    TacticalPuzzle("P30_01", "P30 Rook Behind Passer", "8/8/P7/8/8/7k/R7/6K1 w - - 0 1", ("a6a7", "a2a3", "g1f2", "g1f1", "a2g2"), (), 1550),
    TacticalPuzzle("M2_01", "Mate-in-2 Forced", "2r3k1/3R1ppp/8/8/8/5Q2/8/6K1 w - - 0 1", ("f3f7",), (), 1700),
)


# ----------------------------------------------------------------------------
# Logistic MLE Elo & LOS Calculations
# ----------------------------------------------------------------------------

def elo_diff_and_los(wins: float, draws: float, losses: float) -> tuple[float, float, float]:
    """Compute (elo_diff, ci95_halfwidth, likelihood_of_superiority_pct) from W/D/L."""
    total = wins + draws + losses
    if total <= 0:
        return (0.0, 0.0, 50.0)
    score = (wins + 0.5 * draws) / total
    clipped = min(0.999, max(0.001, score))
    elo = -400.0 * math.log10(1.0 / clipped - 1.0)
    # Standard error of score
    s_w = wins * (1.0 - score) ** 2
    s_d = draws * (0.5 - score) ** 2
    s_l = losses * (0.0 - score) ** 2
    var = (s_w + s_d + s_l) / max(1.0, total * (total - 1.0))
    se = math.sqrt(max(1e-9, var))
    elo_plus = -400.0 * math.log10(1.0 / min(0.999, score + 1.96 * se) - 1.0)
    elo_minus = -400.0 * math.log10(1.0 / max(0.001, score - 1.96 * se) - 1.0)
    ci95 = 0.5 * abs(elo_plus - elo_minus)

    # Normal approximation LOS
    z = (score - 0.5) / se
    los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return (round(elo, 1), round(ci95, 1), round(los, 1))


def estimate_elo_mle(matchups: list[tuple[int, float, int]]) -> tuple[float, float]:
    """Estimate Logistic MLE Elo rating and 95% CI from [(opp_elo, points_scored, games), ...].

    Maximizes sum_i [ w_i * log(p_i) + (n_i - w_i) * log(1 - p_i) ] where
    p_i = 1 / (1 + 10^((opp_elo_i - R) / 400)).
    """
    valid = [(float(opp), float(pts), int(n)) for opp, pts, n in matchups if n > 0]
    if not valid:
        return (1500.0, 0.0)

    ln10_400 = math.log(10.0) / 400.0
    total_pts = sum(p for _, p, _ in valid)
    total_games = sum(n for _, _, n in valid)

    # Handle 0% or 100% boundary gracefully with slight Laplace regularization
    if total_pts <= 0.0:
        return (min(o for o, _, _ in valid) - 400.0, 200.0)
    if total_pts >= total_games:
        return (max(o for o, _, _ in valid) + 400.0, 200.0)

    r = sum(o * n for o, _, n in valid) / total_games
    for _ in range(60):
        grad = 0.0
        hess = 0.0
        for opp, pts, n in valid:
            p = 1.0 / (1.0 + math.pow(10.0, (opp - r) / 400.0))
            grad += ln10_400 * (pts - n * p)
            hess -= (ln10_400 ** 2) * n * p * (1.0 - p)
        if abs(hess) < 1e-12:
            break
        step = -grad / hess
        r = max(200.0, min(3500.0, r + step))
        if abs(step) < 1e-4:
            break

    fisher = 0.0
    for opp, _, n in valid:
        p = 1.0 / (1.0 + math.pow(10.0, (opp - r) / 400.0))
        fisher += (ln10_400 ** 2) * n * p * (1.0 - p)
    se = 1.0 / math.sqrt(max(1e-9, fisher))
    return (round(r, 1), round(1.96 * se, 1))


# ----------------------------------------------------------------------------
# Pure-Python Subprocess UCI Client
# ----------------------------------------------------------------------------

class UCIEngineClient:
    """Drives any UCI-compliant chess engine process over stdin/stdout pipes."""

    def __init__(self, command: list[str], name: str = "UCI-Engine") -> None:
        self.command = list(command)
        self.name = name
        self.options: dict[str, str] = {}
        self.proc: subprocess.Popen[str] | None = None

    def start(self, timeout_s: float = 20.0) -> None:
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            line = self._readline(timeout_s=max(0.2, deadline - time.perf_counter()))
            if line is None:
                continue
            if line.startswith("id name "):
                self.name = line[len("id name ") :].strip()
            elif line.startswith("option name "):
                parts = line.split(" type ", 1)
                opt_n = parts[0][len("option name ") :].strip()
                self.options[opt_n] = parts[1].strip() if len(parts) > 1 else ""
            elif line == "uciok":
                self.isready(timeout_s=timeout_s)
                return
        raise TimeoutError(f"Engine {self.command} timed out waiting for uciok")

    def _send(self, cmd: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("UCI process is not running")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _readline(self, timeout_s: float = 10.0) -> str | None:
        if self.proc is None or self.proc.stdout is None:
            return None
        # Windows-safe readline (subprocess stdout blocking line read)
        line = self.proc.stdout.readline()
        if not line:
            return None
        return line.strip()

    def setoption(self, name: str, value: Any) -> None:
        val_str = "true" if value is True else ("false" if value is False else str(value))
        self._send(f"setoption name {name} value {val_str}")

    def isready(self, timeout_s: float = 20.0) -> None:
        self._send("isready")
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            line = self._readline(timeout_s=timeout_s)
            if line == "readyok":
                return
        raise TimeoutError("Engine timed out waiting for readyok")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self.isready()

    def go(
        self,
        fen: str,
        moves: list[str] | None = None,
        movetime_ms: int | None = None,
        wtime_ms: int | None = None,
        btime_ms: int | None = None,
        winc_ms: int = 0,
        binc_ms: int = 0,
        depth: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if fen == STARTING_FEN:
            pos_cmd = "position startpos"
        else:
            pos_cmd = f"position fen {fen}"
        if moves:
            pos_cmd += " moves " + " ".join(moves)
        self._send(pos_cmd)

        go_parts = ["go"]
        if movetime_ms is not None:
            go_parts.extend(["movetime", str(int(movetime_ms))])
        elif wtime_ms is not None and btime_ms is not None:
            go_parts.extend(["wtime", str(int(wtime_ms)), "btime", str(int(btime_ms)), "winc", str(int(winc_ms)), "binc", str(int(binc_ms))])
        if depth is not None:
            go_parts.extend(["depth", str(int(depth))])
        self._send(" ".join(go_parts))

        last_info: dict[str, Any] = {}
        while True:
            line = self._readline(timeout_s=30.0)
            if line is None:
                raise RuntimeError(f"Engine {self.name} closed stdout unexpectedly during go")
            if line.startswith("info "):
                last_info = _parse_uci_info(line)
            elif line.startswith("bestmove "):
                toks = line.split()
                bm = toks[1] if len(toks) >= 2 else "0000"
                return (bm, last_info)

    def quit(self) -> None:
        if self.proc is None:
            return
        try:
            self._send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


def _parse_uci_info(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    toks = line.split()
    i = 1
    while i < len(toks):
        k = toks[i]
        if k in ("depth", "nodes", "nps", "time") and i + 1 < len(toks):
            try:
                out[k] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif k == "score" and i + 2 < len(toks):
            out["score_type"] = toks[i + 1]
            try:
                out["score_val"] = int(toks[i + 2])
            except ValueError:
                pass
            i += 3
        elif k == "pv":
            out["pv"] = toks[i + 1 :]
            break
        else:
            i += 1
    return out


def default_gevva0_uci_command(use_llm: bool = False, depth: int = 4) -> list[str]:
    cmd = [sys.executable, str(_DEMO_DIR / "uci_engine.py"), "--depth", str(depth)]
    if use_llm:
        cmd.append("--use-llm")
    return cmd


def find_stockfish_binary(explicit: str | None = None) -> str | None:
    if explicit and Path(explicit).is_file():
        return str(Path(explicit).resolve())
    env_sf = os.environ.get("STOCKFISH_PATH")
    if env_sf and Path(env_sf).is_file():
        return str(Path(env_sf).resolve())
    for cand in ("stockfish", "stockfish.exe", "stockfish-windows-x86-64-avx2.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return None


# ----------------------------------------------------------------------------
# Game / Match Runner
# ----------------------------------------------------------------------------

@dataclass
class MatchStats:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    pgns: list[str] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def points(self) -> float:
        return self.wins + 0.5 * self.draws


def play_uci_game(
    white: UCIEngineClient,
    black: UCIEngineClient,
    start_fen: str = STARTING_FEN,
    movetime_ms: int | None = 200,
    base_ms: int = 10_000,
    inc_ms: int = 150,
    max_plies: int = 220,
    event_name: str = "Gevva0 UCI Match",
) -> tuple[str, str, str]:
    """Play a complete game between two UCIEngineClient instances. Returns (result, termination, pgn)."""
    white.new_game()
    black.new_game()
    board = ChessBoard.from_fen(start_fen)
    uci_moves: list[str] = []
    san_moves: list[str] = []
    clocks = {1: base_ms, -1: base_ms}

    result = "*"
    termination = "Ongoing"

    for _ in range(max_plies):
        legal = board.generate_legal_moves()
        if not legal:
            if board.in_check():
                result = "0-1" if board.turn == 1 else "1-0"
                termination = "Checkmate"
            else:
                result = "1/2-1/2"
                termination = "Stalemate"
            break
        if board.is_insufficient_material():
            result = "1/2-1/2"
            termination = "Insufficient Material"
            break
        if board.is_threefold_repetition():
            result = "1/2-1/2"
            termination = "Threefold Repetition"
            break
        if board.is_fifty_move_draw():
            result = "1/2-1/2"
            termination = "50-Move Rule"
            break

        eng = white if board.turn == 1 else black
        t0 = time.perf_counter()
        if movetime_ms is not None:
            bm_str, _ = eng.go(start_fen, moves=uci_moves, movetime_ms=movetime_ms)
        else:
            bm_str, _ = eng.go(start_fen, moves=uci_moves, wtime_ms=clocks[1], btime_ms=clocks[-1], winc_ms=inc_ms, binc_ms=inc_ms)
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

        if movetime_ms is None:
            clocks[board.turn] = max(0, clocks[board.turn] - elapsed_ms)
            if clocks[board.turn] <= 0:
                result = "0-1" if board.turn == 1 else "1-0"
                termination = "Time Out"
                break
            clocks[board.turn] += inc_ms

        mv = board.parse_move(bm_str, legal_moves=legal)
        if mv is None:
            result = "0-1" if board.turn == 1 else "1-0"
            termination = f"Illegal Move ({bm_str})"
            break

        san_moves.append(board.move_to_san(mv, legal_moves=legal))
        uci_moves.append(board.move_to_uci(mv))
        board.make_move(mv)
    else:
        # Adjudicate by static evaluation if max_plies reached
        cp_w = _EV.evaluate_position_cp(board) * board.turn
        if cp_w >= 250:
            result, termination = "1-0", "Adjudicated Win"
        elif cp_w <= -250:
            result, termination = "0-1", "Adjudicated Win"
        else:
            result, termination = "1/2-1/2", "Max Plies Adjudicated Draw"

    # Build PGN
    pgn_lines = [
        f'[Event "{event_name}"]',
        f'[Date "{datetime.today().strftime("%Y.%m.%d")}"]',
        f'[White "{white.name}"]',
        f'[Black "{black.name}"]',
        f'[Result "{result}"]',
        f'[Termination "{termination}"]',
    ]
    if start_fen != STARTING_FEN:
        pgn_lines.append('[SetUp "1"]')
        pgn_lines.append(f'[FEN "{start_fen}"]')

    toks = []
    start_b = ChessBoard.from_fen(start_fen)
    i = 0
    if start_b.turn == -1 and san_moves:
        toks.append(f"{start_b.fullmove}... {san_moves[0]}")
        i = 1
    mnum = start_b.fullmove + (1 if start_b.turn == -1 else 0)
    while i < len(san_moves):
        if i + 1 < len(san_moves):
            toks.append(f"{mnum}. {san_moves[i]} {san_moves[i + 1]}")
            i += 2
        else:
            toks.append(f"{mnum}. {san_moves[i]}")
            i += 1
        mnum += 1
    toks.append(result)
    pgn = "\n".join(pgn_lines) + "\n\n" + " ".join(toks) + "\n"
    return (result, termination, pgn)


def run_uci_match(
    e1_cmd: list[str],
    e2_cmd: list[str],
    e1_opts: dict[str, str] | None = None,
    e2_opts: dict[str, str] | None = None,
    games: int = 6,
    movetime_ms: int | None = 200,
    base_ms: int = 10_000,
    inc_ms: int = 150,
    verbose: bool = True,
) -> MatchStats:
    e1 = UCIEngineClient(e1_cmd, name="Engine1")
    e2 = UCIEngineClient(e2_cmd, name="Engine2")
    stats = MatchStats()
    try:
        e1.start()
        e2.start()
        for k, v in (e1_opts or {}).items():
            e1.setoption(k, v)
        for k, v in (e2_opts or {}).items():
            e2.setoption(k, v)
        e1.isready()
        e2.isready()

        for g_idx in range(games):
            op_name, fen = OPENING_BOOK[(g_idx // 2) % len(OPENING_BOOK)]
            e1_is_white = (g_idx % 2 == 0)
            w_eng, b_eng = (e1, e2) if e1_is_white else (e2, e1)
            res, term, pgn = play_uci_game(
                w_eng,
                b_eng,
                start_fen=fen,
                movetime_ms=movetime_ms,
                base_ms=base_ms,
                inc_ms=inc_ms,
                event_name=f"Match Game {g_idx + 1}: {op_name}",
            )
            stats.pgns.append(pgn)
            if res == "1/2-1/2":
                stats.draws += 1
            elif (res == "1-0" and e1_is_white) or (res == "0-1" and not e1_is_white):
                stats.wins += 1
            else:
                stats.losses += 1
            if verbose:
                side = "W" if e1_is_white else "B"
                print(
                    f"  Game {g_idx + 1:>2}/{games} [{op_name:<20} | E1={side}] -> {res} ({term}) "
                    f"[+{stats.wins} ={stats.draws} -{stats.losses}]"
                )
    finally:
        e1.quit()
        e2.quit()
    return stats


def run_tactical_suite(
    depth: int = 3,
    limit_strength: bool = False,
    uci_elo: int = 1500,
    use_lumen: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    if is_stateless_cartridge():
        brain = PureLumenChessBrain(
            search_depth=depth,
            limit_strength=limit_strength,
            uci_elo=uci_elo,
            seed=42,
        )
    else:
        brain = SimulatedChessBrain(
            use_lumen=use_lumen,
            chess_cartridge=True,
            use_llm=True,
            search_depth=depth,
            limit_strength=limit_strength,
            uci_elo=uci_elo,
            seed=42,
        )
    brain.load()
    passed = 0
    weighted_sum = 0.0
    total_weight = 0.0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for pz in TACTICAL_SUITE:
        telem = brain.choose_move(pz.fen, time_limit_ms=1500.0)
        latencies.append(telem.total_ms)
        chosen = telem.chosen_uci or ""
        ok = True
        if pz.expected_uci and chosen not in pz.expected_uci:
            ok = False
        if pz.forbidden_uci and chosen in pz.forbidden_uci:
            ok = False
        if ok:
            passed += 1
            weighted_sum += pz.elo_weight
        total_weight += pz.elo_weight
        details.append({
            "id": pz.puzzle_id,
            "category": pz.category,
            "chosen_uci": chosen,
            "expected": list(pz.expected_uci),
            "forbidden": list(pz.forbidden_uci),
            "passed": ok,
            "ms": round(telem.total_ms, 1),
        })
        if verbose:
            mark = "PASS" if ok else "FAIL"
            exp_txt = "/".join(pz.expected_uci) if pz.expected_uci else f"not {','.join(pz.forbidden_uci)}"
            print(f"  [{mark}] {pz.puzzle_id:<6} {pz.category:<30} played={chosen:<6} expected={exp_txt:<18} ({telem.total_ms:.1f}ms)")

    acc = (passed / len(TACTICAL_SUITE)) * 100.0
    est_tactical_elo = round(900.0 + (passed / len(TACTICAL_SUITE)) * 1350.0, 1)
    return {
        "passed": passed,
        "total": len(TACTICAL_SUITE),
        "accuracy_pct": round(acc, 2),
        "estimated_tactical_elo": est_tactical_elo,
        "mean_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "details": details,
    }


def run_gauntlet(
    depth: int = 3,
    games_per_tier: int = 4,
    movetime_ms: int = 180,
    stockfish_path: str | None = None,
    use_llm: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    sf_bin = find_stockfish_binary(stockfish_path)
    hero_cmd = default_gevva0_uci_command(use_llm=use_llm, depth=depth)

    if sf_bin is not None:
        opp_source = f"Stockfish ({sf_bin})"
        opp_cmd = [sf_bin]
        tiers = [1320, 1500, 1700, 1900]
        extra_opp_opts: dict[str, str] = {}
    else:
        opp_source = "Gevva0 UCI_LimitStrength Calibrated Anchor Ladder"
        opp_cmd = default_gevva0_uci_command(use_llm=False, depth=4)
        tiers = [850, 1150, 1450, 1750]
        extra_opp_opts = {"Seed": "1337"}

    if verbose:
        print(f"\n=== GEVVA0 ELO GAUNTLET ({opp_source}) ===")
        print(f"  Hero: Gevva0 LUMEN + {CARTRIDGE_ID} (Depth={depth}, UseLLM={use_llm})")
        print(f"  Tiers: {tiers} ({games_per_tier} games/tier, {movetime_ms}ms/move)\n")

    matchups: list[tuple[int, float, int]] = []
    tier_rows: list[dict[str, Any]] = []
    all_pgns: list[str] = []

    for opp_elo in tiers:
        opp_opts = {"UCI_LimitStrength": "true", "UCI_Elo": str(opp_elo), **extra_opp_opts}
        if verbose:
            print(f"-- Tier {opp_elo} Elo --")
        st = run_uci_match(
            hero_cmd,
            opp_cmd,
            e1_opts={"UseLumen": "true", "UCI_LimitStrength": "false", "SearchDepth": str(depth)},
            e2_opts=opp_opts,
            games=games_per_tier,
            movetime_ms=movetime_ms,
            verbose=verbose,
        )
        matchups.append((opp_elo, st.points, st.games))
        tier_rows.append({
            "opp_elo": opp_elo,
            "wins": st.wins,
            "draws": st.draws,
            "losses": st.losses,
            "score_pct": round((st.points / max(1, st.games)) * 100.0, 1),
        })
        all_pgns.extend(st.pgns)

    mle_elo, ci95 = estimate_elo_mle(matchups)
    total_w = sum(r["wins"] for r in tier_rows)
    total_d = sum(r["draws"] for r in tier_rows)
    total_l = sum(r["losses"] for r in tier_rows)

    if verbose:
        print(f"\n=== GAUNTLET SUMMARY ===")
        print(f"  Record : +{total_w} ={total_d} -{total_l}")
        print(f"  MLE Elo: {mle_elo:.1f} ± {ci95:.1f} (95% CI) vs {opp_source}\n")

    return {
        "opponent_source": opp_source,
        "hero_depth": depth,
        "use_llm": use_llm,
        "tiers": tier_rows,
        "mle_elo": mle_elo,
        "ci95": ci95,
        "total_record": {"wins": total_w, "draws": total_d, "losses": total_l},
        "pgns": all_pgns,
    }


def _parse_kv_list(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gevva0 Chess Elo Evaluation Runner")
    parser.add_argument("--mode", choices=["suite", "match", "gauntlet"], default="suite")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--games", type=int, default=4, help="Games per gauntlet tier or total match games")
    parser.add_argument("--movetime", type=int, default=180, help="ms per move (when using fixed movetime)")
    parser.add_argument("--use-llm", action="store_true", help="Enable GPU Gemma 4 26B in UCI hero engine")
    parser.add_argument("--limit-strength", action="store_true")
    parser.add_argument("--elo", type=int, default=1500)
    parser.add_argument("--stockfish", type=str, default=None, help="Path to Stockfish UCI binary")
    parser.add_argument("--engine1", type=str, default=None, help="UCI command for engine 1 in match mode")
    parser.add_argument("--engine2", type=str, default=None, help="UCI command for engine 2 in match mode")
    parser.add_argument("--e1-opt", action="append", default=[], help="Key=Value UCI option for engine 1")
    parser.add_argument("--e2-opt", action="append", default=[], help="Key=Value UCI option for engine 2")
    parser.add_argument("--pgn", type=str, default=None, help="Write games to PGN file")
    parser.add_argument("--json", type=str, default=None, help="Write JSON telemetry report")
    args = parser.parse_args()

    report: dict[str, Any] = {}
    pgns: list[str] = []

    if args.mode == "suite":
        print("\n=== GEVVA0 CHESS_EXPERT TACTICAL & ENDGAME SUITE (24 POSITIONS) ===")
        report = run_tactical_suite(
            depth=args.depth,
            limit_strength=args.limit_strength,
            uci_elo=args.elo,
            verbose=True,
        )
        print(
            f"\nScore: {report['passed']}/{report['total']} ({report['accuracy_pct']}%) | "
            f"Mean Latency: {report['mean_ms']}ms | Est. Tactical Elo: {report['estimated_tactical_elo']}\n"
        )
    elif args.mode == "match":
        e1_cmd = shlex.split(args.engine1) if args.engine1 else default_gevva0_uci_command(use_llm=args.use_llm, depth=args.depth)
        e2_cmd = shlex.split(args.engine2) if args.engine2 else default_gevva0_uci_command(use_llm=False, depth=args.depth)
        print(f"\n=== UCI MATCH ({args.games} Games, {args.movetime}ms/move) ===")
        st = run_uci_match(
            e1_cmd,
            e2_cmd,
            e1_opts=_parse_kv_list(args.e1_opt),
            e2_opts=_parse_kv_list(args.e2_opt),
            games=args.games,
            movetime_ms=args.movetime,
            verbose=True,
        )
        ediff, ci95, los = elo_diff_and_los(st.wins, st.draws, st.losses)
        print(f"\nResult: +{st.wins} ={st.draws} -{st.losses} | Elo Diff: {ediff:+.1f} ± {ci95:.1f} | LOS: {los:.1f}%\n")
        pgns = st.pgns
        report = {
            "wins": st.wins,
            "draws": st.draws,
            "losses": st.losses,
            "elo_diff": ediff,
            "ci95": ci95,
            "los_pct": los,
        }
    else:
        report = run_gauntlet(
            depth=args.depth,
            games_per_tier=args.games,
            movetime_ms=args.movetime,
            stockfish_path=args.stockfish,
            use_llm=args.use_llm,
            verbose=True,
        )
        pgns = report.pop("pgns", [])

    if args.pgn and pgns:
        p = Path(args.pgn)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(pgns), encoding="utf-8")
        print(f"[PGN] Exported {len(pgns)} games to {p}")

    if args.json:
        jp = Path(args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[JSON] Exported report to {jp}")


if __name__ == "__main__":
    main()
