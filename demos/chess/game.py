"""Canonical FIDE Chess game state, Chess.com-style clocks, modes, undo, and PGN export."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from cartridge_bridge import load_chess_evaluator

_EV = load_chess_evaluator()
ChessBoard = _EV.ChessBoard
STARTING_FEN: str = _EV.STARTING_FEN


@dataclass(frozen=True)
class ClockPreset:
    key: str
    label: str
    category: str
    base_seconds: int
    increment_seconds: int
    unlimited: bool = False


CLOCK_PRESETS: tuple[ClockPreset, ...] = (
    ClockPreset("1+0", "1 | 0", "Bullet", 60, 0),
    ClockPreset("2+1", "2 | 1", "Bullet", 120, 1),
    ClockPreset("3+0", "3 | 0", "Blitz", 180, 0),
    ClockPreset("3+2", "3 | 2", "Blitz", 180, 2),
    ClockPreset("5+0", "5 | 0", "Blitz", 300, 0),
    ClockPreset("10+0", "10 | 0", "Rapid", 600, 0),
    ClockPreset("15+10", "15 | 10", "Rapid", 900, 10),
    ClockPreset("30+0", "30 | 0", "Classical", 1800, 0),
    ClockPreset("unlimited", "Unlimited", "No Clock", 0, 0, unlimited=True),
)

CLOCK_PRESET_MAP: dict[str, ClockPreset] = {p.key: p for p in CLOCK_PRESETS}


def parse_time_control(tc_str: str) -> tuple[int, int, bool]:
    """Parse strings like '10+0', '3+2', '0.5+0', or 'unlimited' -> (base_ms, inc_ms, unlimited)."""
    raw = str(tc_str or "").strip().lower()
    if raw in ("unlimited", "inf", "none", "off", "∞"):
        return (0, 0, True)
    if raw in CLOCK_PRESET_MAP:
        p = CLOCK_PRESET_MAP[raw]
        return (p.base_seconds * 1000, p.increment_seconds * 1000, p.unlimited)
    if "+" in raw:
        b_part, i_part = raw.split("+", 1)
        base_min = float(b_part)
        inc_sec = float(i_part)
        return (max(1000, int(round(base_min * 60_000))), max(0, int(round(inc_sec * 1000))), False)
    base_min = float(raw)
    return (max(1000, int(round(base_min * 60_000))), 0, False)


@dataclass
class ChessClock:
    """Dual-player digital chess clock with Fischer increment and <20s tenths display."""

    base_ms: int = 600_000
    inc_ms: int = 0
    unlimited: bool = False
    white_ms: int | None = None
    black_ms: int | None = None
    paused: bool = False
    flagged_color: int | None = None

    def __post_init__(self) -> None:
        self.base_ms = max(0, int(self.base_ms))
        self.inc_ms = max(0, int(self.inc_ms))
        if self.white_ms is None:
            self.white_ms = self.base_ms
        if self.black_ms is None:
            self.black_ms = self.base_ms

    def reset(self, base_ms: int | None = None, inc_ms: int | None = None, unlimited: bool | None = None) -> None:
        if base_ms is not None:
            self.base_ms = max(0, int(base_ms))
        if inc_ms is not None:
            self.inc_ms = max(0, int(inc_ms))
        if unlimited is not None:
            self.unlimited = bool(unlimited)
        self.white_ms = self.base_ms
        self.black_ms = self.base_ms
        self.paused = False
        self.flagged_color = None

    def apply_preset(self, preset: ClockPreset) -> None:
        self.reset(
            base_ms=preset.base_seconds * 1000,
            inc_ms=preset.increment_seconds * 1000,
            unlimited=preset.unlimited,
        )

    def tick(self, dt_sec: float, turn: int) -> int | None:
        """Advance active side's clock by `dt_sec`. Returns flagged color (1 or -1) if expired."""
        if self.unlimited or self.paused or self.flagged_color is not None or dt_sec <= 0.0:
            return self.flagged_color
        delta_ms = int(round(dt_sec * 1000.0))
        if delta_ms <= 0:
            return None
        if turn == 1:
            self.white_ms = max(0, self.white_ms - delta_ms)
            if self.white_ms <= 0:
                self.flagged_color = 1
                return 1
        else:
            self.black_ms = max(0, self.black_ms - delta_ms)
            if self.black_ms <= 0:
                self.flagged_color = -1
                return -1
        return None

    def on_move_committed(self, mover_color: int) -> None:
        if self.unlimited or self.flagged_color is not None or self.inc_ms <= 0:
            return
        if mover_color == 1:
            self.white_ms += self.inc_ms
        else:
            self.black_ms += self.inc_ms

    def time_for(self, color: int) -> int:
        return self.white_ms if color == 1 else self.black_ms

    @staticmethod
    def format_time(ms: int, unlimited: bool = False) -> str:
        if unlimited:
            return "∞"
        ms = max(0, int(ms))
        if ms < 20_000:
            secs = ms // 1000
            tenths = (ms % 1000) // 100
            return f"0:{secs:02d}.{tenths}"
        total_secs = (ms + 999) // 1000
        hours = total_secs // 3600
        mins = (total_secs % 3600) // 60
        secs = total_secs % 60
        if hours > 0:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins}:{secs:02d}"


def has_sufficient_mating_material(board: Any, color: int) -> bool:
    """Check whether `color` has enough material to win by timeout under FIDE/Chess.com rules."""
    bishops_colors: set[int] = set()
    knights = 0
    for sq, p in enumerate(board.squares):
        if p == 0 or (p > 0) != (color > 0):
            continue
        pt = abs(p)
        if pt in (1, 4, 5):  # Pawn, Rook, Queen
            return True
        if pt == 3:
            bishops_colors.add(_EV.SQ_COLOR[sq])
        elif pt == 2:
            knights += 1
    if len(bishops_colors) >= 2:
        return True
    if len(bishops_colors) >= 1 and knights >= 1:
        return True
    if knights >= 3:
        return True
    return False


@dataclass
class MoveRecord:
    ply: int
    move: tuple[int, int, int]
    uci: str
    san: str
    fen_after: str
    moved_piece: int
    captured_piece: int
    eval_cp: int | None = None
    mover_tag: str = ""
    white_ms_after: int = 0
    black_ms_after: int = 0


_INITIAL_COUNTS = {1: 8, 2: 2, 3: 2, 4: 2, 5: 1}
_PIECE_MAT_VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}


class ChessGame:
    """Complete FIDE Chess game controller supporting Human vs Bot, Human vs Human, and Bot vs Bot."""

    VALID_MODES = ("human_vs_bot", "human_vs_human", "bot_vs_bot")

    def __init__(
        self,
        mode: str = "human_vs_bot",
        human_color: int = 1,
        clock_preset_key: str = "10+0",
        start_fen: str = STARTING_FEN,
    ) -> None:
        self.mode: str = mode if mode in self.VALID_MODES else "human_vs_bot"
        self.human_color: int = 1 if human_color >= 0 else -1
        self.flipped: bool = (self.human_color == -1)
        self.start_fen: str = start_fen

        self.clock = ChessClock()
        self.clock_preset_key: str = clock_preset_key
        if clock_preset_key in CLOCK_PRESET_MAP:
            self.clock.apply_preset(CLOCK_PRESET_MAP[clock_preset_key])
        else:
            b_ms, i_ms, unlim = parse_time_control(clock_preset_key)
            self.clock.reset(b_ms, i_ms, unlim)

        self.board: Any = ChessBoard.from_fen(self.start_fen)
        self._legal_cache: list[tuple[int, int, int]] = self.board.generate_legal_moves()
        self.move_history: list[MoveRecord] = []
        self._board_snapshots: list[Any] = [self.board.copy()]

        self.game_over: bool = False
        self.result: str = "*"         # "1-0", "0-1", "1/2-1/2", "*"
        self.termination: str = ""     # "Checkmate", "Stalemate", "Timeout", "Resignation", etc.
        self.winner: int | None = None # 1=White, -1=Black, 0=Draw, None=Ongoing

        # UI / Animation state
        self.last_move: tuple[int, int, int] | None = None
        self.anim_move: tuple[int, int, int] | None = None
        self.anim_piece: int = 0
        self.anim_progress: float = 1.0
        self.eval_cp_white: int = 0

    def set_mode(self, mode: str) -> None:
        if mode in self.VALID_MODES:
            self.mode = mode

    def set_human_color(self, color: int) -> None:
        self.human_color = 1 if color >= 0 else -1
        self.flipped = (self.human_color == -1)

    def set_clock_preset(self, preset_key: str, reset_game: bool = False) -> None:
        self.clock_preset_key = preset_key
        if preset_key in CLOCK_PRESET_MAP:
            self.clock.apply_preset(CLOCK_PRESET_MAP[preset_key])
        else:
            b_ms, i_ms, unlim = parse_time_control(preset_key)
            self.clock.reset(b_ms, i_ms, unlim)
        if reset_game:
            self.new_game(self.start_fen)

    def set_custom_clock(self, base_minutes: float, inc_seconds: int, unlimited: bool = False) -> None:
        self.clock_preset_key = "unlimited" if unlimited else f"{base_minutes:g}+{inc_seconds}"
        self.clock.reset(
            base_ms=max(0, int(round(base_minutes * 60_000))),
            inc_ms=max(0, int(inc_seconds) * 1000),
            unlimited=unlimited,
        )

    def new_game(self, fen: str | None = None) -> None:
        self.start_fen = fen or STARTING_FEN
        self.board = ChessBoard.from_fen(self.start_fen)
        self._legal_cache = self.board.generate_legal_moves()
        self.move_history.clear()
        self._board_snapshots = [self.board.copy()]
        self.clock.reset()
        self.game_over = False
        self.result = "*"
        self.termination = ""
        self.winner = None
        self.last_move = None
        self.anim_move = None
        self.anim_piece = 0
        self.anim_progress = 1.0
        self.eval_cp_white = 0
        self._check_terminal_state()

    def is_human_turn(self) -> bool:
        if self.game_over:
            return False
        if self.mode == "human_vs_human":
            return True
        if self.mode == "bot_vs_bot":
            return False
        return self.board.turn == self.human_color

    def is_bot_turn(self) -> bool:
        if self.game_over:
            return False
        if self.mode == "human_vs_human":
            return False
        if self.mode == "bot_vs_bot":
            return True
        return self.board.turn != self.human_color

    @property
    def legal_moves(self) -> list[tuple[int, int, int]]:
        return self._legal_cache

    def legal_moves_from(self, from_sq: int) -> list[tuple[int, int, int]]:
        return [m for m in self._legal_cache if m[0] == from_sq]

    def is_promotion_move(self, from_sq: int, to_sq: int) -> bool:
        return any(m[0] == from_sq and m[1] == to_sq and m[2] != 0 for m in self._legal_cache)

    def find_legal_move(self, from_sq: int, to_sq: int, promo: int = 0) -> tuple[int, int, int] | None:
        for m in self._legal_cache:
            if m[0] == from_sq and m[1] == to_sq:
                if promo == 0 and m[2] == 0:
                    return m
                if promo != 0 and m[2] == promo:
                    return m
        return None

    def apply_move(
        self,
        move: tuple[int, int, int],
        eval_cp_side: int | None = None,
        mover_tag: str = "",
        animate: bool = True,
    ) -> MoveRecord:
        if self.game_over:
            raise RuntimeError("Cannot apply move after game over.")
        if move not in self._legal_cache:
            raise ValueError(f"Illegal move: {move}")

        mover = self.board.turn
        from_sq, to_sq, _ = move
        moved_piece = self.board.squares[from_sq]
        captured_piece = self.board.squares[to_sq]
        if abs(moved_piece) == 1 and to_sq == self.board.ep_sq and captured_piece == 0:
            captured_piece = -mover

        san = self.board.move_to_san(move, legal_moves=self._legal_cache)
        uci = self.board.move_to_uci(move)
        self.board.make_move(move)

        # Update clock increment after commit (once play is underway)
        self.clock.on_move_committed(mover)

        white_cp = None
        if eval_cp_side is not None:
            white_cp = eval_cp_side if mover == 1 else -eval_cp_side
            self.eval_cp_white = white_cp

        rec = MoveRecord(
            ply=len(self.move_history) + 1,
            move=move,
            uci=uci,
            san=san,
            fen_after=self.board.to_fen(),
            moved_piece=moved_piece,
            captured_piece=captured_piece,
            eval_cp=white_cp,
            mover_tag=mover_tag,
            white_ms_after=self.clock.white_ms,
            black_ms_after=self.clock.black_ms,
        )
        self.move_history.append(rec)
        self._board_snapshots.append(self.board.copy())

        self.last_move = move
        if animate:
            self.anim_move = move
            self.anim_piece = moved_piece
            self.anim_progress = 0.0
        else:
            self.anim_move = None
            self.anim_progress = 1.0

        self._legal_cache = self.board.generate_legal_moves()
        self._check_terminal_state()
        return rec

    def update_animation(self, dt_sec: float) -> None:
        if self.anim_progress < 1.0:
            self.anim_progress = min(1.0, self.anim_progress + max(0.0, dt_sec) / 0.14)
            if self.anim_progress >= 1.0:
                self.anim_move = None

    def apply_clock_tick(self, dt_sec: float) -> int | None:
        """Advance clock if game is active and at least 1 move has been played (or bot_vs_bot)."""
        if self.game_over:
            return None
        if self.mode != "bot_vs_bot" and len(self.move_history) == 0:
            return None
        flagged = self.clock.tick(dt_sec, self.board.turn)
        if flagged is not None:
            opp = -flagged
            if has_sufficient_mating_material(self.board, opp):
                self.game_over = True
                self.winner = opp
                self.result = "1-0" if opp == 1 else "0-1"
                self.termination = "Time Out"
            else:
                self.game_over = True
                self.winner = 0
                self.result = "1/2-1/2"
                self.termination = "Timeout vs Insufficient Material"
        return flagged

    def _check_terminal_state(self) -> None:
        if not self._legal_cache:
            self.game_over = True
            if self.board.in_check():
                self.winner = -self.board.turn
                self.result = "1-0" if self.winner == 1 else "0-1"
                self.termination = "Checkmate"
            else:
                self.winner = 0
                self.result = "1/2-1/2"
                self.termination = "Stalemate"
            return

        if self.board.is_insufficient_material():
            self.game_over = True
            self.winner = 0
            self.result = "1/2-1/2"
            self.termination = "Insufficient Material"
            return

        if self.board.is_threefold_repetition():
            self.game_over = True
            self.winner = 0
            self.result = "1/2-1/2"
            self.termination = "Threefold Repetition"
            return

        if self.board.is_fifty_move_draw():
            self.game_over = True
            self.winner = 0
            self.result = "1/2-1/2"
            self.termination = "50-Move Rule"
            return

    def resign(self, color: int | None = None) -> None:
        if self.game_over:
            return
        loser = self.board.turn if color is None else (1 if color >= 0 else -1)
        self.winner = -loser
        self.result = "1-0" if self.winner == 1 else "0-1"
        self.termination = "Resignation"
        self.game_over = True

    def claim_or_agree_draw(self) -> None:
        if self.game_over:
            return
        self.winner = 0
        self.result = "1/2-1/2"
        self.termination = "Draw Agreed"
        self.game_over = True

    def undo_move(self) -> bool:
        if not self.move_history:
            return False
        plies = 1
        if self.mode == "human_vs_bot" and len(self.move_history) >= 2 and self.board.turn == self.human_color:
            plies = 2
        plies = min(plies, len(self.move_history))
        for _ in range(plies):
            self.move_history.pop()
            self._board_snapshots.pop()
        self.board = self._board_snapshots[-1].copy()
        self._legal_cache = self.board.generate_legal_moves()
        self.game_over = False
        self.result = "*"
        self.termination = ""
        self.winner = None
        self.anim_move = None
        self.anim_progress = 1.0
        self.last_move = self.move_history[-1].move if self.move_history else None
        self.eval_cp_white = self.move_history[-1].eval_cp or 0 if self.move_history else 0
        if self.move_history:
            self.clock.white_ms = self.move_history[-1].white_ms_after
            self.clock.black_ms = self.move_history[-1].black_ms_after
        else:
            self.clock.reset()
        self.clock.flagged_color = None
        return True

    def captured_pieces_and_material(self) -> dict[str, Any]:
        """Compute captured pieces per side and material advantage based on board counts."""
        on_board = {1: {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}, -1: {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}}
        mat = {1: 0, -1: 0}
        for p in self.board.squares:
            if p == 0 or abs(p) == 6:
                continue
            c = 1 if p > 0 else -1
            pt = abs(p)
            on_board[c][pt] = on_board[c].get(pt, 0) + 1
            mat[c] += _PIECE_MAT_VAL.get(pt, 0)

        captured_by_white: list[int] = []
        captured_by_black: list[int] = []
        for pt in (5, 4, 3, 2, 1):
            missing_b = max(0, _INITIAL_COUNTS[pt] - on_board[-1][pt])
            captured_by_white.extend([-pt] * missing_b)
            missing_w = max(0, _INITIAL_COUNTS[pt] - on_board[1][pt])
            captured_by_black.extend([pt] * missing_w)

        return {
            "captured_by_white": captured_by_white,
            "captured_by_black": captured_by_black,
            "white_advantage": mat[1] - mat[-1],
        }

    def export_pgn(
        self,
        white_name: str = "Human",
        black_name: str = "Gevva0 LUMEN",
        event: str = "Gevva0 Chess Showcase",
    ) -> str:
        tc_tag = "-" if self.clock.unlimited else f"{self.clock.base_ms // 1000}+{self.clock.inc_ms // 1000}"
        headers = [
            f'[Event "{event}"]',
            '[Site "Gevva0 Local"]',
            f'[Date "{date.today().strftime("%Y.%m.%d")}"]',
            f'[White "{white_name}"]',
            f'[Black "{black_name}"]',
            f'[Result "{self.result}"]',
            f'[TimeControl "{tc_tag}"]',
        ]
        if self.start_fen != STARTING_FEN:
            headers.append('[SetUp "1"]')
            headers.append(f'[FEN "{self.start_fen}"]')
        if self.termination:
            headers.append(f'[Termination "{self.termination}"]')

        tokens: list[str] = []
        # Handle initial move number when starting from custom FEN
        start_board = self._board_snapshots[0]
        ply_idx = 0
        if start_board.turn == -1 and self.move_history:
            tokens.append(f"{start_board.fullmove}... {self.move_history[0].san}")
            ply_idx = 1

        move_num = start_board.fullmove + (1 if start_board.turn == -1 else 0)
        while ply_idx < len(self.move_history):
            w_rec = self.move_history[ply_idx]
            if ply_idx + 1 < len(self.move_history):
                b_rec = self.move_history[ply_idx + 1]
                tokens.append(f"{move_num}. {w_rec.san} {b_rec.san}")
                ply_idx += 2
            else:
                tokens.append(f"{move_num}. {w_rec.san}")
                ply_idx += 1
            move_num += 1

        tokens.append(self.result)
        return "\n".join(headers) + "\n\n" + " ".join(tokens) + "\n"
