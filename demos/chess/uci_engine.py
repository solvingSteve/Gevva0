"""Standard UCI (Universal Chess Interface) engine wrapping Gevva0 LUMEN chess cartridges (default: Chess_Leela_BT4_Blindspots).

Supports `UCI_LimitStrength` and `UCI_Elo` (600..2600), time management, `stop`,
`ponder`-safe parsing, and optional GPU Gemma 4 26B Tier 1 fusion (`--use-llm`).

Critical UCI hygiene: All initialization output from llama.cpp / PyTorch / LUMEN is
redirected to `stderr` so `stdout` carries strictly valid UCI protocol responses.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import threading
import time
from pathlib import Path
from typing import Any

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from brain import (
    MAX_SEARCH_DEPTH,
    BaseChessBrain,
    ChessTier1Brain,
    EloLimiter,
    PureLumenChessBrain,
    SimulatedChessBrain,
    is_stateless_cartridge,
)
from cartridge_bridge import CARTRIDGE_ID, load_chess_evaluator

_EV = load_chess_evaluator()
ChessBoard = _EV.ChessBoard
STARTING_FEN: str = _EV.STARTING_FEN
MATE_SCORE: int = _EV.MATE_SCORE


class UCIServer:
    """Thread-safe UCI protocol loop."""

    def __init__(
        self,
        use_llm: bool = False,
        load_pou_bank: bool = False,
        use_lumen: bool = True,
        limit_strength: bool = False,
        uci_elo: int = 1500,
        search_depth: int = 4,
        move_overhead_ms: int = 50,
        seed: int = 0,
        log_path: str | None = None,
    ) -> None:
        self.use_llm = bool(use_llm)
        self.load_pou_bank = bool(load_pou_bank)
        self.use_lumen = bool(use_lumen)
        self.limit_strength = bool(limit_strength)
        self.uci_elo = EloLimiter.clamp_elo(uci_elo)
        self.search_depth = max(1, min(MAX_SEARCH_DEPTH, int(search_depth)))
        self.move_overhead_ms = max(0, int(move_overhead_ms))
        self.seed = int(seed)
        self.log_path = log_path
        self._log_fh = open(log_path, "a", encoding="utf-8") if log_path else None

        self.board: Any = ChessBoard.from_fen(STARTING_FEN)
        self.brain: BaseChessBrain | None = None
        self._stdout = sys.stdout
        self._out_lock = threading.Lock()
        self._search_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._search_lock = threading.Lock()

    def _emit(self, line: str) -> None:
        with self._out_lock:
            self._stdout.write(line + "\n")
            self._stdout.flush()
            if self._log_fh is not None:
                self._log_fh.write(f"> {line}\n")
                self._log_fh.flush()

    def _log_in(self, line: str) -> None:
        if self._log_fh is not None:
            self._log_fh.write(f"< {line}\n")
            self._log_fh.flush()

    def _ensure_brain(self) -> BaseChessBrain:
        if self.brain is not None and self.brain.ready:
            return self.brain
        with contextlib.redirect_stdout(sys.stderr):
            seed_val = None if self.seed == 0 else self.seed
            if self.use_llm:
                b: BaseChessBrain = ChessTier1Brain(
                    use_lumen=self.use_lumen,
                    chess_cartridge=True,
                    load_pou_bank=self.load_pou_bank,
                    use_llm=True,
                    search_depth=self.search_depth,
                    limit_strength=self.limit_strength,
                    uci_elo=self.uci_elo,
                    seed=seed_val,
                )
                b.load()
                if not b.ready:
                    sys.stderr.write(f"[UCI] ChessTier1Brain unavailable ({b.error}); falling back to CPU {CARTRIDGE_ID}.\n")
                    if is_stateless_cartridge():
                        b = PureLumenChessBrain(
                            search_depth=self.search_depth,
                            limit_strength=self.limit_strength,
                            uci_elo=self.uci_elo,
                            seed=seed_val or 42,
                        )
                    else:
                        b = SimulatedChessBrain(
                            use_lumen=self.use_lumen,
                            chess_cartridge=True,
                            load_pou_bank=False,
                            use_llm=False,
                            search_depth=self.search_depth,
                            limit_strength=self.limit_strength,
                            uci_elo=self.uci_elo,
                            seed=seed_val or 42,
                        )
                    b.load()
            else:
                if is_stateless_cartridge():
                    b = PureLumenChessBrain(
                        search_depth=self.search_depth,
                        limit_strength=self.limit_strength,
                        uci_elo=self.uci_elo,
                        seed=seed_val or 42,
                    )
                else:
                    b = SimulatedChessBrain(
                        use_lumen=self.use_lumen,
                        chess_cartridge=True,
                        load_pou_bank=False,
                        use_llm=False,
                        search_depth=self.search_depth,
                        limit_strength=self.limit_strength,
                        uci_elo=self.uci_elo,
                        seed=seed_val or 42,
                    )
                b.load()
            self.brain = b
        return self.brain

    def _stop_active_search(self, wait_timeout: float = 2.0) -> None:
        with self._search_lock:
            ev = self._stop_event
            th = self._search_thread
        if ev is not None:
            ev.set()
        if th is not None and th.is_alive():
            th.join(timeout=wait_timeout)

    def handle_uci(self) -> None:
        self._emit(f"id name Gevva0 LUMEN {CARTRIDGE_ID}")
        self._emit("id author Gevva0 + Project LUMEN")
        self._emit(f"option name UCI_LimitStrength type check default {'true' if self.limit_strength else 'false'}")
        self._emit(f"option name UCI_Elo type spin default {self.uci_elo} min {EloLimiter.MIN_ELO} max {EloLimiter.MAX_ELO}")
        self._emit(f"option name SearchDepth type spin default {self.search_depth} min 1 max {MAX_SEARCH_DEPTH}")
        self._emit(f"option name UseLumen type check default {'true' if self.use_lumen else 'false'}")
        self._emit(f"option name UseLLM type check default {'true' if self.use_llm else 'false'}")
        self._emit(f"option name LoadPouBank type check default {'true' if self.load_pou_bank else 'false'}")
        self._emit(f"option name MoveOverhead type spin default {self.move_overhead_ms} min 0 max 2000")
        self._emit(f"option name Seed type spin default {self.seed} min 0 max 999999")
        self._emit("uciok")

    def handle_setoption(self, tokens: list[str]) -> None:
        # Format: setoption name <name...> [value <val...>]
        try:
            name_idx = tokens.index("name") + 1
        except ValueError:
            return
        if "value" in tokens[name_idx:]:
            val_idx = tokens.index("value", name_idx)
            opt_name = " ".join(tokens[name_idx:val_idx]).strip().lower()
            opt_val = " ".join(tokens[val_idx + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[name_idx:]).strip().lower()
            opt_val = ""

        def _as_bool(v: str) -> bool:
            return v.strip().lower() in ("true", "1", "yes", "on")

        if opt_name == "uci_limitstrength":
            self.limit_strength = _as_bool(opt_val)
            if self.brain is not None:
                self.brain.set_limit_strength(self.limit_strength)
        elif opt_name == "uci_elo":
            try:
                self.uci_elo = EloLimiter.clamp_elo(int(opt_val))
                if self.brain is not None:
                    self.brain.set_uci_elo(self.uci_elo)
            except ValueError:
                pass
        elif opt_name == "searchdepth":
            try:
                self.search_depth = max(1, min(MAX_SEARCH_DEPTH, int(opt_val)))
                if self.brain is not None:
                    self.brain.set_search_depth(self.search_depth)
            except ValueError:
                pass
        elif opt_name == "uselumen":
            self.use_lumen = _as_bool(opt_val)
            if self.brain is not None:
                self.brain.set_use_lumen(self.use_lumen)
        elif opt_name == "usellm":
            new_llm = _as_bool(opt_val)
            if new_llm != self.use_llm:
                self.use_llm = new_llm
                if self.brain is not None:
                    self.brain.shutdown()
                    self.brain = None
        elif opt_name == "loadpoubank":
            new_pou = _as_bool(opt_val)
            if new_pou != self.load_pou_bank:
                self.load_pou_bank = new_pou
                if self.brain is not None and self.use_llm:
                    self.brain.shutdown()
                    self.brain = None
        elif opt_name == "moveoverhead":
            try:
                self.move_overhead_ms = max(0, min(2000, int(opt_val)))
            except ValueError:
                pass
        elif opt_name == "seed":
            try:
                self.seed = max(0, int(opt_val))
                if self.brain is not None:
                    seed_val = None if self.seed == 0 else self.seed
                    self.brain.elo_limiter.rng.seed(seed_val)
            except ValueError:
                pass

    def handle_position(self, tokens: list[str]) -> None:
        if len(tokens) < 2:
            return
        idx = 1
        if tokens[idx] == "startpos":
            board = ChessBoard.from_fen(STARTING_FEN)
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_parts: list[str] = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            board = ChessBoard.from_fen(" ".join(fen_parts))
        else:
            return

        if idx < len(tokens) and tokens[idx] == "moves":
            idx += 1
            for mv_str in tokens[idx:]:
                mv = board.parse_move(mv_str)
                if mv is not None:
                    board.make_move(mv)
        self.board = board

    def _compute_search_budget(self, params: dict[str, Any]) -> tuple[int, float | None]:
        depth = self.search_depth
        if "depth" in params:
            depth = max(1, min(MAX_SEARCH_DEPTH, int(params["depth"])))

        if params.get("infinite"):
            return (depth, None)

        if "movetime" in params:
            mt = max(20.0, float(params["movetime"]) - self.move_overhead_ms)
            return (depth, mt)

        wtime = params.get("wtime")
        btime = params.get("btime")
        my_time = wtime if self.board.turn == 1 else btime
        my_inc = (params.get("winc", 0) if self.board.turn == 1 else params.get("binc", 0)) or 0
        if my_time is not None:
            my_time_f = max(10.0, float(my_time))
            mtg = max(12, int(params.get("movestogo", 28)))
            budget = my_time_f / mtg + 0.75 * float(my_inc)
            max_cap = max(25.0, my_time_f * 0.25 - self.move_overhead_ms)
            budget = max(25.0, min(budget, max_cap))
            return (depth, budget)

        if "depth" in params:
            return (depth, None)

        return (depth, 2000.0)

    def handle_go(self, tokens: list[str]) -> None:
        self._stop_active_search()

        params: dict[str, Any] = {}
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "infinite":
                params["infinite"] = True
                i += 1
            elif tok in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "depth", "nodes"):
                if i + 1 < len(tokens):
                    try:
                        params[tok] = int(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                else:
                    i += 1
            else:
                i += 1

        req_depth, budget_ms = self._compute_search_budget(params)
        board_copy = self.board.copy()
        brain = self._ensure_brain()
        brain.set_search_depth(req_depth)
        brain.set_limit_strength(self.limit_strength)
        brain.set_uci_elo(self.uci_elo)

        stop_ev = threading.Event()
        with self._search_lock:
            self._stop_event = stop_ev

        def _on_info(d: int, score_cp: int, nodes: int, elapsed_ms: float, pv_uci: list[str]) -> None:
            t_ms = max(1, int(round(elapsed_ms)))
            nps = int(nodes * 1000.0 / max(1.0, elapsed_ms))
            if abs(score_cp) >= MATE_SCORE - 50:
                plies_to_mate = max(1, MATE_SCORE - abs(score_cp))
                mate_moves = (plies_to_mate + 1) // 2
                score_str = f"mate {mate_moves if score_cp > 0 else -mate_moves}"
            else:
                score_str = f"cp {score_cp}"
            pv_str = " ".join(pv_uci)
            self._emit(f"info depth {d} score {score_str} nodes {nodes} nps {nps} time {t_ms} pv {pv_str}".strip())

        def _worker() -> None:
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    telem = brain.choose_move(
                        board_copy,
                        time_limit_ms=budget_ms,
                        stop_event=stop_ev,
                        on_info=_on_info,
                    )
                if telem.chosen_uci:
                    self._emit(f"bestmove {telem.chosen_uci}")
                else:
                    self._emit("bestmove 0000")
            except Exception as exc:
                sys.stderr.write(f"[UCI] Search error: {exc}\n")
                legal = board_copy.generate_legal_moves()
                if legal:
                    self._emit(f"bestmove {board_copy.move_to_uci(legal[0])}")
                else:
                    self._emit("bestmove 0000")

        th = threading.Thread(target=_worker, daemon=True, name="uci-search")
        with self._search_lock:
            self._search_thread = th
        th.start()

    def run(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                self._log_in(line)
                tokens = line.split()
                cmd = tokens[0].lower()

                if cmd == "uci":
                    self.handle_uci()
                elif cmd == "isready":
                    self._ensure_brain()
                    self._emit("readyok")
                elif cmd == "setoption":
                    self.handle_setoption(tokens)
                elif cmd == "ucinewgame":
                    self._stop_active_search()
                    self.board = ChessBoard.from_fen(STARTING_FEN)
                elif cmd == "position":
                    self._stop_active_search()
                    self.handle_position(tokens)
                elif cmd == "go":
                    self.handle_go(tokens)
                elif cmd == "stop":
                    self._stop_active_search()
                elif cmd == "quit":
                    self._stop_active_search()
                    break
        finally:
            if self.brain is not None:
                with contextlib.redirect_stdout(sys.stderr):
                    self.brain.shutdown()
            if self._log_fh is not None:
                self._log_fh.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Gevva0 LUMEN {CARTRIDGE_ID} UCI Engine")
    parser.add_argument("--use-llm", action="store_true", help="Enable GPU Gemma 4 26B fast_path fusion")
    parser.add_argument("--load-pou-bank", action="store_true", help=f"Also load 1,000-PoU bank alongside {CARTRIDGE_ID}")
    parser.add_argument("--no-lumen", action="store_true", help="Disable LUMEN invariant fusion")
    parser.add_argument("--limit-strength", action="store_true", help="Enable UCI_LimitStrength on startup")
    parser.add_argument("--elo", type=int, default=1500, help="Initial UCI_Elo (600..2600)")
    parser.add_argument("--depth", type=int, default=4, help=f"Default SearchDepth (1..{MAX_SEARCH_DEPTH})")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed (0 = random)")
    parser.add_argument("--log", type=str, default=None, help="Optional UCI transcript log file")
    args = parser.parse_args()

    srv = UCIServer(
        use_llm=args.use_llm,
        load_pou_bank=args.load_pou_bank,
        use_lumen=not args.no_lumen,
        limit_strength=args.limit_strength,
        uci_elo=args.elo,
        search_depth=args.depth,
        seed=args.seed,
        log_path=args.log,
    )
    srv.run()


if __name__ == "__main__":
    main()
