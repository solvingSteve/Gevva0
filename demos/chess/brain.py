"""Gevva0 Chess Brain powered by LUMEN + Chess_Expert Cartridge + Gemma 4 26B + UCI_Elo Limiter."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cartridge_bridge import CARTRIDGE_ID, find_chess_cartridge_dir, load_chess_evaluator

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from gevva0.bridge import DecisionBridge, DecisionRequest, DecisionResult

_EV = load_chess_evaluator()
ChessBoard = _EV.ChessBoard
STARTING_FEN: str = _EV.STARTING_FEN
MATE_SCORE: int = _EV.MATE_SCORE
INF_SCORE: int = _EV.INF_SCORE
POU_NAMES: list[str] = list(_EV.POU_NAMES)
CARTRIDGE_EVAL_LOCK = threading.Lock()


def is_stateless_cartridge() -> bool:
    """Return True when the active cartridge exposes a stateless neural engine."""
    return bool(hasattr(_EV, "SearchlessChessCartridgeEngine") or hasattr(_EV, "get_neural_engine"))

DEFAULT_MODEL_DIR = _PROJECT_ROOT / "models" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
ALPHABET = ["A", "B", "C", "D", "E", "F"]
MAX_SEARCH_DEPTH = 16

CHESS_RULEBOOK = f"""You are the tactical and positional Chess decision core powered by Gevva0 + LUMEN {CARTRIDGE_ID}.
Given a FIDE chess position in FEN and candidate legal moves ranked by search, select the single best move option letter.
Never choose a move that hangs material (negative SEE), misses Mate-in-1, permits opponent Mate-in-1, or stalemates when winning.
Decision: The single best option letter is:"""


class _StopDeadline:
    """Deadline proxy compatible with `time.perf_counter() >= deadline` checks inside evaluator._negamax."""

    def __init__(self, target_time: float | None, stop_event: threading.Event | None) -> None:
        self.target_time = target_time
        self.stop_event = stop_event

    def _triggered(self, now: float) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if self.target_time is not None and now >= self.target_time:
            return True
        return False

    def __le__(self, other: float) -> bool:
        return self._triggered(float(other))

    def __lt__(self, other: float) -> bool:
        return self._triggered(float(other))

    def __ge__(self, other: float) -> bool:
        return False

    def __gt__(self, other: float) -> bool:
        return False


@dataclass
class CandidateMove:
    move: tuple[int, int, int]
    uci: str
    san: str
    score_cp: int
    pv_uci: list[str]
    see_cp: int
    is_mate1: bool = False


@dataclass
class SearchSummary:
    best_move: tuple[int, int, int] | None
    best_uci: str | None
    best_san: str | None
    score_cp: int
    depth: int
    nodes: int
    elapsed_ms: float
    pv_uci: list[str]
    candidates: list[CandidateMove]
    pou_activations: dict[str, float]
    phase: int
    book_hit: bool = False
    opening_name: str | None = None


@dataclass
class EloProfile:
    uci_elo: int
    effective_depth: int
    qdepth: int
    noise_sigma_cp: float
    blunder_rate: float
    title: str


class EloLimiter:
    """Calibrated `UCI_LimitStrength` & `UCI_Elo` (600..2600) strength controller."""

    MIN_ELO = 600
    MAX_ELO = 2600

    def __init__(self, limit_strength: bool = False, uci_elo: int = 1500, seed: int | None = None) -> None:
        self.limit_strength: bool = bool(limit_strength)
        self.uci_elo: int = self.clamp_elo(uci_elo)
        self.rng = random.Random(seed)

    @classmethod
    def clamp_elo(cls, elo: int) -> int:
        return max(cls.MIN_ELO, min(cls.MAX_ELO, int(elo)))

    def set_elo(self, elo: int) -> int:
        self.uci_elo = self.clamp_elo(elo)
        return self.uci_elo

    def profile_for(self, elo: int | None = None) -> EloProfile:
        e = self.clamp_elo(self.uci_elo if elo is None else elo)
        if e < 900:
            t = (e - 600) / 300.0
            return EloProfile(e, effective_depth=1, qdepth=1, noise_sigma_cp=420.0 - 120.0 * t, blunder_rate=0.22 - 0.10 * t, title="Novice")
        if e < 1200:
            t = (e - 900) / 300.0
            return EloProfile(e, effective_depth=1, qdepth=2, noise_sigma_cp=300.0 - 120.0 * t, blunder_rate=0.12 - 0.06 * t, title="Casual")
        if e < 1550:
            t = (e - 1200) / 350.0
            return EloProfile(e, effective_depth=2, qdepth=3, noise_sigma_cp=180.0 - 85.0 * t, blunder_rate=0.06 - 0.04 * t, title="Club")
        if e < 1900:
            t = (e - 1550) / 350.0
            return EloProfile(e, effective_depth=3, qdepth=4, noise_sigma_cp=95.0 - 60.0 * t, blunder_rate=0.02 - 0.015 * t, title="Tournament")
        if e < 2250:
            t = (e - 1900) / 350.0
            return EloProfile(e, effective_depth=4, qdepth=4, noise_sigma_cp=35.0 - 25.0 * t, blunder_rate=0.005 * (1.0 - t), title="Candidate Master")
        t = (e - 2250) / 350.0
        if e < 2400:
            depth = 5
        elif e < 2525:
            depth = 6
        elif e < 2580:
            depth = 8
        else:
            depth = 10
        return EloProfile(e, effective_depth=depth, qdepth=4, noise_sigma_cp=max(0.0, 10.0 * (1.0 - t)), blunder_rate=0.0, title="Master")

    def select_candidate(self, candidates: list[CandidateMove]) -> CandidateMove:
        if len(candidates) <= 1 or not self.limit_strength:
            return candidates[0]

        prof = self.profile_for(self.uci_elo)
        # Preserve Mate-in-1 at Elo >= 1000
        if self.uci_elo >= 1000:
            for c in candidates:
                if c.is_mate1 or c.score_cp >= MATE_SCORE - 5:
                    return c

        # Occasional deliberate inaccuracy/blunder at low Elo
        if prof.blunder_rate > 0.0 and len(candidates) >= 2 and self.rng.random() < prof.blunder_rate:
            pool = candidates[1 : min(len(candidates), 5)]
            return self.rng.choice(pool)

        if prof.noise_sigma_cp <= 1e-6:
            return candidates[0]

        best_cand = candidates[0]
        best_noisy = -float("inf")
        for idx, cand in enumerate(candidates):
            # Keep truly forced mate lines slightly sticky at >= 1300 Elo
            base = float(cand.score_cp)
            noisy = base + self.rng.gauss(0.0, prof.noise_sigma_cp) - idx * 2.0
            if noisy > best_noisy:
                best_noisy = noisy
                best_cand = cand
        return best_cand


def search_root_candidates(
    board_or_fen: Any,
    max_depth: int = 4,
    time_limit_ms: float | None = None,
    top_k: int = 6,
    stop_event: threading.Event | None = None,
    on_info: Callable[[int, int, int, float, list[str]], None] | None = None,
    weights: dict[str, Any] | None = None,
    qdepth: int = 4,
    use_book: bool = True,
    book_variety: bool = True,
    book_path: str | Path | None = None,
) -> SearchSummary:
    """Iterative-deepening alpha-beta search returning ranked root candidates, P63 opening book hits, & 128-PoU activations."""
    t0 = time.perf_counter()
    board = ChessBoard.from_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen.copy()
    max_depth = max(1, min(MAX_SEARCH_DEPTH, int(max_depth)))
    w_cfg = weights or _EV.load_stockfish_weights()

    root_feats = _EV.extract_pou_features(board, weights=w_cfg, compute_root_tactics=True)
    legal = board.generate_legal_moves()
    if not legal:
        sc = -MATE_SCORE if board.in_check() else 0
        return SearchSummary(
            best_move=None,
            best_uci=None,
            best_san=None,
            score_cp=sc,
            depth=0,
            nodes=1,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            pv_uci=[],
            candidates=[],
            pou_activations=root_feats["pou_activations"],
            phase=root_feats["phase"],
        )

    if is_stateless_cartridge() and weights is None and hasattr(_EV, "analyze_position"):
        with CARTRIDGE_EVAL_LOCK:
            res = _EV.analyze_position(board, top_k=max(6, int(top_k)))
        raw_cands = list(res.get("candidates") or [])[: max(1, int(top_k))]
        cands = [
            CandidateMove(
                move=c["move"],
                uci=c["uci"],
                san=c["san"],
                score_cp=int(c["score_cp"]),
                pv_uci=list(c.get("pv_uci") or [c["uci"]]),
                see_cp=int(c.get("see_cp", 0)),
                is_mate1=bool(c.get("is_mate1", False)),
            )
            for c in raw_cands
        ]
        bd = res.get("eval_breakdown") or {}
        depth = int(res.get("depth", 1))
        nodes = int(res.get("nodes", 1))
        elapsed = (time.perf_counter() - t0) * 1000.0
        best = cands[0] if cands else None
        if on_info is not None and best is not None:
            on_info(depth, best.score_cp, nodes, elapsed, best.pv_uci)
        return SearchSummary(
            best_move=best.move if best else None,
            best_uci=best.uci if best else None,
            best_san=best.san if best else None,
            score_cp=best.score_cp if best else int(res.get("score_cp", 0)),
            depth=depth,
            nodes=nodes,
            elapsed_ms=elapsed,
            pv_uci=best.pv_uci if best else [],
            candidates=cands,
            pou_activations=dict(bd.get("pou_activations") or root_feats["pou_activations"]),
            phase=int(bd.get("phase", root_feats["phase"])),
        )

    # P63 Opening Book Database lookup (`opening_book.py`: Polyglot `.bin` + ~350 GM positions)
    if use_book and weights is None and hasattr(_EV, "probe_book"):
        bk = _EV.probe_book(board, book_path=book_path, variety=book_variety)
        if bk is not None:
            bk_mv = board.parse_move(bk["move_uci"], legal_moves=legal)
            if bk_mv is not None:
                bk_candidates: list[CandidateMove] = []
                seen_uci: set[str] = set()
                raw_entries = [{"uci": bk["move_uci"], "san": bk.get("move_san")}] + list(bk.get("candidates") or [])
                for ent in raw_entries:
                    u_str = str(ent.get("uci") or "")
                    if not u_str or u_str in seen_uci:
                        continue
                    mv_e = board.parse_move(u_str, legal_moves=legal)
                    if mv_e is None:
                        continue
                    seen_uci.add(u_str)
                    bk_candidates.append(
                        CandidateMove(
                            move=mv_e,
                            uci=u_str,
                            san=board.move_to_san(mv_e, legal_moves=legal),
                            score_cp=int(root_feats["score_cp"]),
                            pv_uci=[u_str],
                            see_cp=int(_EV.see(board, mv_e)),
                            is_mate1=False,
                        )
                    )
                    if len(bk_candidates) >= max(1, int(top_k)):
                        break
                if bk_candidates:
                    pou_act = dict(root_feats["pou_activations"])
                    pou_act["P63_GrandmasterOpeningBookOracle"] = 1.0
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    if on_info is not None:
                        on_info(0, bk_candidates[0].score_cp, 1, elapsed, bk_candidates[0].pv_uci)
                    return SearchSummary(
                        best_move=bk_candidates[0].move,
                        best_uci=bk_candidates[0].uci,
                        best_san=bk_candidates[0].san,
                        score_cp=bk_candidates[0].score_cp,
                        depth=0,
                        nodes=1,
                        elapsed_ms=elapsed,
                        pv_uci=bk_candidates[0].pv_uci,
                        candidates=bk_candidates,
                        pou_activations=pou_act,
                        phase=root_feats["phase"],
                        book_hit=True,
                        opening_name=bk.get("opening_name"),
                    )

    global_tt = getattr(_EV, "GLOBAL_TT", None) if weights is None else None
    tt: dict[int, tuple[int, int, int, tuple[int, int, int] | None]] = (
        global_tt if isinstance(global_tt, dict) else {}
    )
    killers: list[list[tuple[int, int, int] | None]] = [[None, None] for _ in range(64)]
    history: dict[tuple[int, int, int], int] = {}
    stats = {"nodes": 0}
    target_time = (t0 + time_limit_ms / 1000.0) if time_limit_ms is not None else None
    deadline = _StopDeadline(target_time, stop_event)

    # Precompute static metadata for root moves
    san_by_move = {mv: board.move_to_san(mv, legal_moves=legal) for mv in legal}
    uci_by_move = {mv: board.move_to_uci(mv) for mv in legal}
    see_by_move = {mv: _EV.see(board, mv) for mv in legal}
    mate1_by_move: dict[tuple[int, int, int], bool] = {}
    for mv in legal:
        u = board.make_move(mv)
        mate1_by_move[mv] = (
            board.is_checkmate()
            if hasattr(board, "is_checkmate")
            else (board.in_check() and not board.has_any_legal_move())
        )
        board.unmake_move(mv, u)

    # Maintain latest scores per root move
    move_scores: dict[tuple[int, int, int], int] = {
        mv: (MATE_SCORE - 1 if mate1_by_move[mv] else _EV.score_move_ordering(board, mv))
        for mv in legal
    }
    move_pvs: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {mv: [mv] for mv in legal}

    completed_depth = 0
    best_move = legal[0]
    best_score = 0
    best_pv: list[tuple[int, int, int]] = [best_move]

    ordered_root = sorted(legal, key=lambda m: move_scores[m], reverse=True)

    for depth in range(1, max_depth + 1):
        if stop_event is not None and stop_event.is_set():
            break
        if target_time is not None and depth > 1 and time.perf_counter() >= target_time:
            break

        iter_scores: dict[tuple[int, int, int], int] = {}
        iter_pvs: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
        alpha = -INF_SCORE
        beta = INF_SCORE
        aborted = False

        for idx, mv in enumerate(ordered_root):
            if stop_event is not None and stop_event.is_set():
                aborted = True
                break
            if target_time is not None and depth > 1 and time.perf_counter() >= target_time:
                aborted = True
                break

            if mate1_by_move[mv]:
                sc = MATE_SCORE - 1
                child_pv = []
                stats["nodes"] += 1
            else:
                u = board.make_move(mv)
                stats["nodes"] += 1
                try:
                    if depth == 1:
                        if (
                            board.is_stalemate()
                            or board.is_insufficient_material()
                            or board.is_threefold_repetition()
                            or board.is_fifty_move_draw()
                        ):
                            sc = 0
                        else:
                            sc = -_EV.quiescence_eval(
                                board, -INF_SCORE, INF_SCORE, qdepth=qdepth, weights=w_cfg, stats=stats
                            )
                        child_pv = []
                    elif idx == 0 or alpha <= -INF_SCORE:
                        sc, child_pv = _EV._negamax(
                            board, depth - 1, 1, -INF_SCORE, INF_SCORE,
                            tt, killers, history, w_cfg, stats, deadline, allow_null=True,
                        )
                        sc = -sc
                    else:
                        sc, child_pv = _EV._negamax(
                            board, depth - 1, 1, -alpha - 1, -alpha,
                            tt, killers, history, w_cfg, stats, deadline, allow_null=True,
                        )
                        sc = -sc
                        if sc > alpha:
                            sc, child_pv = _EV._negamax(
                                board, depth - 1, 1, -INF_SCORE, -alpha,
                                tt, killers, history, w_cfg, stats, deadline, allow_null=True,
                            )
                            sc = -sc
                        else:
                            # Null-window fail-low is only an upper bound (<= alpha); keep strictly below alpha
                            sc = min(move_scores.get(mv, alpha - 1), alpha - 1)
                except TimeoutError:
                    board.unmake_move(mv, u)
                    aborted = True
                    break

                board.unmake_move(mv, u)

            iter_scores[mv] = sc
            iter_pvs[mv] = [mv] + child_pv
            if sc > alpha:
                alpha = sc

        if aborted and not iter_scores:
            break

        if not aborted:
            for mv, sc in iter_scores.items():
                move_scores[mv] = sc
                move_pvs[mv] = iter_pvs[mv]
            ordered_root = sorted(legal, key=lambda m: move_scores[m], reverse=True)
            best_move = ordered_root[0]
            best_score = move_scores[best_move]
            best_pv = move_pvs[best_move]
            completed_depth = depth

            if on_info is not None:
                pv_uci_iter = _pv_to_uci(board, best_pv)
                on_info(completed_depth, best_score, stats["nodes"], (time.perf_counter() - t0) * 1000.0, pv_uci_iter)

            if abs(best_score) >= MATE_SCORE - 20:
                break
        else:
            # Partial depth completed: only promote if first move improved or nothing completed yet
            if completed_depth == 0 and iter_scores:
                best_part = max(iter_scores, key=lambda m: iter_scores[m])
                move_scores.update(iter_scores)
                move_pvs.update(iter_pvs)
                ordered_root = sorted(legal, key=lambda m: move_scores[m], reverse=True)
                best_move = best_part
                best_score = iter_scores[best_part]
                best_pv = iter_pvs[best_part]
                completed_depth = depth
            break

    ranked = sorted(legal, key=lambda m: move_scores[m], reverse=True)[: max(1, int(top_k))]
    candidates: list[CandidateMove] = []
    for mv in ranked:
        candidates.append(
            CandidateMove(
                move=mv,
                uci=uci_by_move[mv],
                san=san_by_move[mv],
                score_cp=int(move_scores[mv]),
                pv_uci=_pv_to_uci(board, move_pvs[mv]),
                see_cp=int(see_by_move[mv]),
                is_mate1=mate1_by_move[mv],
            )
        )

    return SearchSummary(
        best_move=candidates[0].move,
        best_uci=candidates[0].uci,
        best_san=candidates[0].san,
        score_cp=candidates[0].score_cp,
        depth=completed_depth,
        nodes=stats["nodes"],
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        pv_uci=candidates[0].pv_uci,
        candidates=candidates,
        pou_activations=root_feats["pou_activations"],
        phase=root_feats["phase"],
    )


def _pv_to_uci(board: Any, pv: list[tuple[int, int, int]]) -> list[str]:
    out: list[str] = []
    tmp = board.copy()
    for pm in pv:
        try:
            out.append(tmp.move_to_uci(pm))
            tmp.make_move(pm)
        except Exception:
            break
    return out


def compute_canonical_prompt_sha256(
    system_prompt: str,
    state_text: str,
    options: list[str],
    labels: list[str],
) -> str:
    rendered_options = "\n".join(f"{lbl}. {opt}" for lbl, opt in zip(labels, options))
    rendered_prompt = (
        f"State:\n{state_text}\n\n"
        f"Options:\n{rendered_options}\n\n"
        f"Best option?<turn|>\n"
        f"<|turn>model\n<|channel>thought\n<channel|>"
    )
    full_input = f"<|turn>user\n{system_prompt}\n\n{rendered_prompt}"
    return hashlib.sha256(full_input.encode("utf-8")).hexdigest()


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


@dataclass
class ChessDecisionTelemetry:
    chosen_move: tuple[int, int, int] | None
    chosen_uci: str | None
    chosen_san: str | None
    score_cp: int
    depth: int
    nodes: int
    search_ms: float
    total_ms: float
    pv_uci: list[str]
    candidates: list[CandidateMove]
    pou_activations: dict[str, float]
    phase: int
    option_labels: list[str]
    label_to_uci: dict[str, str]
    llm_raw_top1_uci: str | None = None
    lumen_fused_top1_uci: str | None = None
    prefrontal_override: bool = False
    bonus_map: dict[str, float] = field(default_factory=dict)
    v_ca_map: dict[str, float] = field(default_factory=dict)
    reason_map: dict[str, str] = field(default_factory=dict)
    probs: dict[str, float] = field(default_factory=dict)
    prompt_sha256: str = ""
    scribe_context_tokens_added: int = 0
    mode: str = "tier1_lumen"
    elo_limited: bool = False
    uci_elo: int = 1500
    arbitration_note: str = ""
    book_hit: bool = False
    opening_name: str | None = None
    win_prob: float | None = None
    scribe_packet: str = ""
    blunder_avoided: dict[str, Any] | None = None


class BaseChessBrain:
    """Shared interface for GPU (`ChessTier1Brain`) and CPU (`SimulatedChessBrain`) Chess engines."""

    name = "Tier1-Chess"
    simulated = False

    def __init__(
        self,
        use_lumen: bool = True,
        chess_cartridge: bool = True,
        load_pou_bank: bool = False,
        use_llm: bool = True,
        search_depth: int = 4,
        limit_strength: bool = False,
        uci_elo: int = 1500,
        seed: int | None = None,
    ) -> None:
        self.ready = False
        self.loading = True
        self.error: str | None = None
        self.use_lumen = bool(use_lumen)
        self.chess_cartridge = bool(chess_cartridge)
        self.load_pou_bank = bool(load_pou_bank)
        self.use_llm = bool(use_llm)
        self.search_depth = max(1, min(MAX_SEARCH_DEPTH, int(search_depth)))
        self.elo_limiter = EloLimiter(limit_strength=limit_strength, uci_elo=uci_elo, seed=seed)

        self.active_cartridge_name: str | None = None
        self.cartridge_status_msg: str = "Standby"
        self.pou_bank_loaded: bool = bool(load_pou_bank)
        self.model_name = f"Gemma 4 26B fast_path + LUMEN [{CARTRIDGE_ID}]"

        self.latencies: deque[float] = deque(maxlen=500)
        self.total_decisions = 0
        self.prefrontal_overrides = 0
        self.last_telemetry: ChessDecisionTelemetry | None = None

    @property
    def limit_strength(self) -> bool:
        return self.elo_limiter.limit_strength

    @limit_strength.setter
    def limit_strength(self, val: bool) -> None:
        self.elo_limiter.limit_strength = bool(val)

    @property
    def uci_elo(self) -> int:
        return self.elo_limiter.uci_elo

    @uci_elo.setter
    def uci_elo(self, val: int) -> None:
        self.elo_limiter.set_elo(int(val))

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)

    def set_chess_cartridge(self, enabled: bool) -> bool:
        self.chess_cartridge = bool(enabled)
        return self.chess_cartridge

    def set_use_llm(self, enabled: bool) -> None:
        self.use_llm = bool(enabled)

    def set_limit_strength(self, enabled: bool) -> None:
        self.elo_limiter.limit_strength = bool(enabled)

    def set_uci_elo(self, elo: int) -> int:
        return self.elo_limiter.set_elo(elo)

    def set_search_depth(self, depth: int) -> int:
        self.search_depth = max(1, min(MAX_SEARCH_DEPTH, int(depth)))
        return self.search_depth

    def latency_stats(self) -> tuple[float, float]:
        if not self.latencies:
            return 0.0, 0.0
        arr = np.asarray(self.latencies, dtype=np.float64)
        return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))

    def _effective_search_params(self) -> tuple[int, int]:
        if self.elo_limiter.limit_strength:
            prof = self.elo_limiter.profile_for()
            return (min(self.search_depth, prof.effective_depth), prof.qdepth)
        return (self.search_depth, 4)

    @staticmethod
    def _build_state_prompt(board: Any, candidates: list[CandidateMove]) -> tuple[str, list[str], list[str], dict[str, str]]:
        fen = board.to_fen()
        side = "White" if board.turn == 1 else "Black"
        labels = ALPHABET[: len(candidates)]
        options = [c.san for c in candidates]
        label_to_uci = {lbl: c.uci for lbl, c in zip(labels, candidates)}
        state_text = (
            f"Chess position (FEN): {fen}. Side to move: {side}. "
            f"Choose the strongest legal move from the candidate list."
        )
        return state_text, options, labels, label_to_uci

    def choose_move(
        self,
        board_or_fen: Any,
        time_limit_ms: float | None = 2500.0,
        stop_event: threading.Event | None = None,
        on_info: Callable[[int, int, int, float, list[str]], None] | None = None,
    ) -> ChessDecisionTelemetry:
        raise NotImplementedError

    def load(self) -> None:
        raise NotImplementedError

    def load_async(self) -> None:
        threading.Thread(target=self.load, daemon=True, name="chess-tier1-loader").start()

    def shutdown(self) -> None:
        pass


class ChessTier1Brain(BaseChessBrain):
    """Real GPU Gevva0 Tier 1 Brain: LUMEN (+ ONLY Chess_Expert) -> Bayesian Fuser -> Gemma 4 26B fast_path."""

    name = "Gevva0-Chess-Tier1"
    simulated = False

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        use_lumen: bool = True,
        chess_cartridge: bool = True,
        load_pou_bank: bool = False,
        use_llm: bool = True,
        search_depth: int = 4,
        limit_strength: bool = False,
        uci_elo: int = 1500,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            use_lumen=use_lumen,
            chess_cartridge=chess_cartridge,
            load_pou_bank=load_pou_bank,
            use_llm=use_llm,
            search_depth=search_depth,
            limit_strength=limit_strength,
            uci_elo=uci_elo,
            seed=seed,
        )
        self.model_path = Path(model_path)
        self.bridge: DecisionBridge | None = None
        self._lock = threading.Lock()
        found = find_chess_cartridge_dir()
        self.cartridge_status_msg = f"Available: {found.name}" if found else f"Missing ({CARTRIDGE_ID})"

    def set_use_lumen(self, enabled: bool) -> None:
        super().set_use_lumen(enabled)
        if not self.use_lumen and self.chess_cartridge:
            self.set_chess_cartridge(False)
        if self.bridge is not None:
            self.bridge.set_use_lumen(self.use_lumen)

    def set_chess_cartridge(self, enabled: bool) -> bool:
        self.chess_cartridge = bool(enabled)
        if self.bridge is None:
            return self.chess_cartridge
        if self.chess_cartridge:
            if not self.use_lumen:
                self.use_lumen = True
                self.bridge.set_use_lumen(True)
            res = self.bridge.load_cartridge(CARTRIDGE_ID, exclusive=True)
            if res is not None:
                self.active_cartridge_name = res.get("id", CARTRIDGE_ID)
                self.cartridge_status_msg = f"Loaded ONLY: {self.active_cartridge_name}"
                return True
            self.active_cartridge_name = None
            self.cartridge_status_msg = "Not found"
            return False
        self.bridge.unload_cartridge(None)
        self.active_cartridge_name = None
        self.cartridge_status_msg = "Unloaded (Standby)"
        return True

    def load(self) -> None:
        try:
            t0 = time.perf_counter()
            if self.use_llm:
                cartridges_arg: list[str] = [CARTRIDGE_ID] if self.chess_cartridge else []
                self.bridge = DecisionBridge(
                    model_path=self.model_path,
                    system_prompt=CHESS_RULEBOOK,
                    temperature=4.6045,
                    temperature_llm=1.450,
                    w_lumen=2.590,
                    lambda_veto=100.0,
                    cot_threshold=0.0,
                    use_lumen=self.use_lumen,
                    lumen_load_pou_bank=self.load_pou_bank,
                    lumen_cartridges=cartridges_arg,
                )
                self.bridge.set_allow_cot(False)
                if self.use_lumen:
                    lumen_eng = self.bridge.get_lumen_engine(auto_load=True)
                    if lumen_eng is not None:
                        self.pou_bank_loaded = bool(getattr(lumen_eng, "pou_bank_loaded", self.load_pou_bank))
                        loaded_ids = [c.get("id") for c in lumen_eng.get_loaded_cartridges()]
                        if self.chess_cartridge and loaded_ids != [CARTRIDGE_ID]:
                            self.bridge.load_cartridge(CARTRIDGE_ID, exclusive=True)
                            loaded_ids = [c.get("id") for c in lumen_eng.get_loaded_cartridges()]
                        elif not self.chess_cartridge and loaded_ids:
                            self.bridge.unload_cartridge(None)
                            loaded_ids = []
                        if loaded_ids:
                            self.active_cartridge_name = loaded_ids[0]
                            self.cartridge_status_msg = f"Loaded ONLY: {self.active_cartridge_name}"
                        else:
                            self.active_cartridge_name = None
                            self.cartridge_status_msg = "Unloaded (Standby)"
                pou_tag = "1000-PoU" if self.pou_bank_loaded else "Cartridge-Only"
                self.model_name = f"Gemma 4 26B fast_path + LUMEN [{pou_tag}]"
            else:
                self.active_cartridge_name = CARTRIDGE_ID if self.chess_cartridge else None
                self.cartridge_status_msg = f"Direct Cartridge: {CARTRIDGE_ID}" if self.chess_cartridge else "Unloaded"
                self.model_name = f"LUMEN {CARTRIDGE_ID} Search (No LLM)"

            self.ready = True
            self.loading = False
            print(
                f"[Gevva0 Chess Tier 1] Online in {time.perf_counter() - t0:.2f}s | "
                f"LLM={'ON' if self.use_llm else 'OFF'} | LUMEN={'ON' if self.use_lumen else 'OFF'} | "
                f"Cartridge={self.active_cartridge_name or 'NONE'}"
            )
        except Exception as exc:
            self.error = str(exc)
            self.loading = False
            print(f"[Gevva0 Chess Tier 1] Init failed ({exc})")

    def choose_move(
        self,
        board_or_fen: Any,
        time_limit_ms: float | None = 2500.0,
        stop_event: threading.Event | None = None,
        on_info: Callable[[int, int, int, float, list[str]], None] | None = None,
    ) -> ChessDecisionTelemetry:
        t0 = time.perf_counter()
        board = ChessBoard.from_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen.copy()
        eff_depth, qdepth = self._effective_search_params()

        # Reserve ~150 ms for GPU DecisionBridge evaluation when LLM is active
        search_budget = time_limit_ms
        if self.use_llm and self.bridge is not None and time_limit_ms is not None:
            search_budget = max(40.0, float(time_limit_ms) - 160.0)

        sr = search_root_candidates(
            board,
            max_depth=eff_depth,
            time_limit_ms=search_budget,
            top_k=6,
            stop_event=stop_event,
            on_info=on_info,
            qdepth=qdepth,
            use_book=not (self.elo_limiter.limit_strength and self.uci_elo < 1100),
        )

        if not sr.candidates:
            telem = ChessDecisionTelemetry(
                chosen_move=None,
                chosen_uci=None,
                chosen_san=None,
                score_cp=sr.score_cp,
                depth=sr.depth,
                nodes=sr.nodes,
                search_ms=sr.elapsed_ms,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                pv_uci=[],
                candidates=[],
                pou_activations=sr.pou_activations,
                phase=sr.phase,
                option_labels=[],
                label_to_uci={},
                mode="terminal",
                elo_limited=self.limit_strength,
                uci_elo=self.uci_elo,
            )
            self.last_telemetry = telem
            return telem

        state_text, options, labels, label_to_uci = self._build_state_prompt(board, sr.candidates)
        prompt_sha = compute_canonical_prompt_sha256(CHESS_RULEBOOK, state_text, options, labels)

        raw_top1_uci = sr.candidates[0].uci
        fused_top1_uci = sr.candidates[0].uci
        bonus_map: dict[str, float] = {}
        v_ca_map: dict[str, float] = {}
        reason_map: dict[str, str] = {}
        probs: dict[str, float] = {}
        prefrontal_override = False
        mode = "search_only"
        arbitration_note = f"Alpha-Beta {len(POU_NAMES)}-PoU Search"

        if self.use_llm and self.bridge is not None and len(options) >= 1 and not sr.book_hit and (stop_event is None or not stop_event.is_set()):
            lumen_state = {"chess": True, "fen": board.to_fen()}
            req = DecisionRequest(
                state_text=state_text,
                options=options,
                custom_labels=labels,
                allow_cot=False,
                use_lumen=self.use_lumen,
                lumen_state=lumen_state,
                cartridge_enabled=self.chess_cartridge,
            )
            with self._lock:
                res = self.bridge.decide(req)

            meta = res.metadata or {}
            raw_lbl = str(meta.get("gemma4_raw_top1_label") or res.fast_letter or res.label)
            raw_top1_uci = label_to_uci.get(raw_lbl, sr.candidates[0].uci)
            fused_top1_uci = label_to_uci.get(res.label, sr.candidates[0].uci)
            probs = {k: round(float(v), 4) for k, v in res.probs.items()}
            mode = res.mode

            if isinstance(res.lumen_telemetry, dict):
                telem_inner = res.lumen_telemetry.get("telemetry", res.lumen_telemetry)
                for c in telem_inner.get("active_cartridges", []) or []:
                    if isinstance(c, dict):
                        bonus_map = {str(k): round(float(v), 2) for k, v in (c.get("bonus_map") or {}).items()}
                        v_ca_map = {str(k): round(float(v), 2) for k, v in (c.get("v_ca_map") or {}).items()}
                        reason_map = {str(k): str(v) for k, v in (c.get("reason_map") or {}).items()}
                        break

            prefrontal_override = bool(self.use_lumen and self.chess_cartridge and (raw_top1_uci != fused_top1_uci))
            if prefrontal_override:
                self.prefrontal_overrides += 1

        # Arbitration
        cand_by_uci = {c.uci: c for c in sr.candidates}
        if self.elo_limiter.limit_strength:
            chosen = self.elo_limiter.select_candidate(sr.candidates)
            arbitration_note = f"UCI_Elo={self.uci_elo} ({self.elo_limiter.profile_for().title})"
        elif self.use_llm and self.bridge is not None and not self.use_lumen:
            # Gemma 4 Baseline (LUMEN OFF): follow Gemma 4 raw top-1
            chosen = cand_by_uci.get(raw_top1_uci, sr.candidates[0])
            arbitration_note = "Gemma 4 Baseline (LUMEN OFF)"
        else:
            top_cand = sr.candidates[0]
            fused_cand = cand_by_uci.get(fused_top1_uci, top_cand)
            if sr.book_hit:
                chosen = top_cand
                arbitration_note = f"Opening Book (P63): {sr.opening_name or 'GM Repertoire'}"
            elif top_cand.is_mate1 or abs(top_cand.score_cp) >= MATE_SCORE - 50:
                chosen = top_cand
                arbitration_note = "Forced Mate Lock"
            elif fused_cand != top_cand and (top_cand.score_cp - fused_cand.score_cp) < 80:
                chosen = fused_cand
                arbitration_note = "LUMEN + Gemma 4 Strategic Fusion"
            else:
                chosen = top_cand
                arbitration_note = f"Deep {sr.depth}-Ply + {len(POU_NAMES)}-PoU Optimal"

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies.append(total_ms)
        self.total_decisions += 1

        telem = ChessDecisionTelemetry(
            chosen_move=chosen.move,
            chosen_uci=chosen.uci,
            chosen_san=chosen.san,
            score_cp=chosen.score_cp,
            depth=sr.depth,
            nodes=sr.nodes,
            search_ms=sr.elapsed_ms,
            total_ms=total_ms,
            pv_uci=chosen.pv_uci,
            candidates=sr.candidates,
            pou_activations=sr.pou_activations,
            phase=sr.phase,
            option_labels=labels,
            label_to_uci=label_to_uci,
            llm_raw_top1_uci=raw_top1_uci,
            lumen_fused_top1_uci=fused_top1_uci,
            prefrontal_override=prefrontal_override,
            bonus_map=bonus_map,
            v_ca_map=v_ca_map,
            reason_map=reason_map,
            probs=probs,
            prompt_sha256=prompt_sha,
            scribe_context_tokens_added=0,
            mode=mode,
            elo_limited=self.limit_strength,
            uci_elo=self.uci_elo,
            arbitration_note=arbitration_note,
            book_hit=sr.book_hit,
            opening_name=sr.opening_name,
        )
        self.last_telemetry = telem
        return telem

    def shutdown(self) -> None:
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None


class SimulatedChessBrain(BaseChessBrain):
    """GPU-free Chess brain running REAL `Chess_Expert` search & cartridge evaluator + simulated Gemma 4 logits."""

    name = "Tier1-Chess-Sim"
    simulated = True

    def __init__(
        self,
        use_lumen: bool = True,
        chess_cartridge: bool = True,
        load_pou_bank: bool = False,
        use_llm: bool = True,
        search_depth: int = 4,
        limit_strength: bool = False,
        uci_elo: int = 1500,
        seed: int = 42,
    ) -> None:
        super().__init__(
            use_lumen=use_lumen,
            chess_cartridge=chess_cartridge,
            load_pou_bank=load_pou_bank,
            use_llm=use_llm,
            search_depth=search_depth,
            limit_strength=limit_strength,
            uci_elo=uci_elo,
            seed=seed,
        )
        self.rng = random.Random(seed)
        self._sync_status()

    def _sync_status(self) -> None:
        if self.use_lumen and self.chess_cartridge:
            self.active_cartridge_name = CARTRIDGE_ID
            self.cartridge_status_msg = f"Loaded ONLY: {CARTRIDGE_ID} (Sim)"
        else:
            self.active_cartridge_name = None
            self.cartridge_status_msg = "Unloaded (Standby)"
        self.model_name = f"SIM: Gemma 4 fast_path + LUMEN [{CARTRIDGE_ID}]"

    def set_use_lumen(self, enabled: bool) -> None:
        super().set_use_lumen(enabled)
        if not self.use_lumen:
            self.chess_cartridge = False
        self._sync_status()

    def set_chess_cartridge(self, enabled: bool) -> bool:
        super().set_chess_cartridge(enabled)
        if self.chess_cartridge:
            self.use_lumen = True
        self._sync_status()
        return self.chess_cartridge

    def load(self) -> None:
        _EV.load_stockfish_weights()
        self.ready = True
        self.loading = False

    def load_async(self) -> None:
        self.load()

    def _sim_llm_logits(self, candidates: list[CandidateMove]) -> np.ndarray:
        """Simulate realistic raw LLM choice logits (occasionally distracted by material/checks)."""
        logits = np.zeros(len(candidates), dtype=np.float64)
        top_cp = candidates[0].score_cp
        for idx, c in enumerate(candidates):
            # Raw LLM sees general preference + slight noise that can stumble into negative-SEE traps
            rel_cp = max(-800, min(800, c.score_cp - top_cp))
            trap_bias = 0.9 if (c.see_cp < -150 and idx > 0) else 0.0
            logits[idx] = 2.5 + (rel_cp / 180.0) + trap_bias + self.rng.uniform(-0.45, 0.45)
        return logits

    def choose_move(
        self,
        board_or_fen: Any,
        time_limit_ms: float | None = 2500.0,
        stop_event: threading.Event | None = None,
        on_info: Callable[[int, int, int, float, list[str]], None] | None = None,
    ) -> ChessDecisionTelemetry:
        t0 = time.perf_counter()
        board = ChessBoard.from_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen.copy()
        eff_depth, qdepth = self._effective_search_params()

        sr = search_root_candidates(
            board,
            max_depth=eff_depth,
            time_limit_ms=time_limit_ms,
            top_k=6,
            stop_event=stop_event,
            on_info=on_info,
            qdepth=qdepth,
            use_book=not (self.elo_limiter.limit_strength and self.uci_elo < 1100),
        )

        if not sr.candidates:
            telem = ChessDecisionTelemetry(
                chosen_move=None,
                chosen_uci=None,
                chosen_san=None,
                score_cp=sr.score_cp,
                depth=sr.depth,
                nodes=sr.nodes,
                search_ms=sr.elapsed_ms,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                pv_uci=[],
                candidates=[],
                pou_activations=sr.pou_activations,
                phase=sr.phase,
                option_labels=[],
                label_to_uci={},
                mode="terminal",
                elo_limited=self.limit_strength,
                uci_elo=self.uci_elo,
            )
            self.last_telemetry = telem
            return telem

        state_text, options, labels, label_to_uci = self._build_state_prompt(board, sr.candidates)
        prompt_sha = compute_canonical_prompt_sha256(CHESS_RULEBOOK, state_text, options, labels)

        raw_llm = self._sim_llm_logits(sr.candidates)
        fast_probs = _softmax(raw_llm / 1.45)
        raw_top_idx = int(np.argmax(raw_llm))
        raw_top1_uci = label_to_uci[labels[raw_top_idx]]

        bonus_map: dict[str, float] = {}
        v_ca_map: dict[str, float] = {}
        reason_map: dict[str, str] = {}
        probs: dict[str, float] = {lbl: round(float(fast_probs[i]), 4) for i, lbl in enumerate(labels)}
        fused_top1_uci = raw_top1_uci
        mode = "fast_path"

        if self.use_lumen and self.chess_cartridge and len(sr.candidates) >= 1:
            opt_dict = {lbl: opt for lbl, opt in zip(labels, options)}
            eval_fn = (
                getattr(_EV, "evaluate_cartridge", None)
                or getattr(_EV, f"evaluate_{CARTRIDGE_ID}_cartridge", None)
                or getattr(_EV, "evaluate_Chess_Expert_cartridge", None)
            )
            if eval_fn is not None:
                with CARTRIDGE_EVAL_LOCK:
                    cart_res = eval_fn(
                        {"fen": board.to_fen()},
                        state_text,
                        "Choose the best legal move.",
                        opt_dict,
                    )
            else:
                cart_res = None
            if cart_res and cart_res.get("matched"):
                bonus_map = {str(k): round(float(v), 2) for k, v in (cart_res.get("bonus_map") or {}).items()}
                v_ca_map = {str(k): round(float(v), 2) for k, v in (cart_res.get("v_ca_map") or {}).items()}
                reason_map = {str(k): str(v) for k, v in (cart_res.get("reason_map") or {}).items()}
                e_raw = np.array([6.0 * float(bonus_map.get(l, 0.0)) for l in labels], dtype=np.float64)
                v_ca = np.array([float(v_ca_map.get(l, 0.0)) for l in labels], dtype=np.float64)
                e_centered = e_raw - np.mean(e_raw)
                fused_scores = (raw_llm / 1.45) + 2.59 * (e_centered - 100.0 * v_ca)
                fused_probs = _softmax(fused_scores)
                probs = {lbl: round(float(fused_probs[i]), 4) for i, lbl in enumerate(labels)}
                fused_idx = int(np.argmax(fused_probs))
                fused_top1_uci = label_to_uci[labels[fused_idx]]
                mode = "tier1_lumen"

        prefrontal_override = bool(self.use_lumen and self.chess_cartridge and (raw_top1_uci != fused_top1_uci))
        if prefrontal_override:
            self.prefrontal_overrides += 1

        cand_by_uci = {c.uci: c for c in sr.candidates}
        if self.elo_limiter.limit_strength:
            chosen = self.elo_limiter.select_candidate(sr.candidates)
            arbitration_note = f"UCI_Elo={self.uci_elo} ({self.elo_limiter.profile_for().title})"
        elif sr.book_hit and self.use_lumen:
            chosen = sr.candidates[0]
            arbitration_note = f"Opening Book (P63): {sr.opening_name or 'GM Repertoire'}"
        elif not self.use_lumen:
            chosen = cand_by_uci.get(raw_top1_uci, sr.candidates[0])
            arbitration_note = "Simulated Gemma 4 Baseline (LUMEN OFF)"
        else:
            chosen = sr.candidates[0]
            arbitration_note = f"LUMEN {CARTRIDGE_ID} ({sr.depth}-Ply)"

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies.append(total_ms)
        self.total_decisions += 1

        telem = ChessDecisionTelemetry(
            chosen_move=chosen.move,
            chosen_uci=chosen.uci,
            chosen_san=chosen.san,
            score_cp=chosen.score_cp,
            depth=sr.depth,
            nodes=sr.nodes,
            search_ms=sr.elapsed_ms,
            total_ms=total_ms,
            pv_uci=chosen.pv_uci,
            candidates=sr.candidates,
            pou_activations=sr.pou_activations,
            phase=sr.phase,
            option_labels=labels,
            label_to_uci=label_to_uci,
            llm_raw_top1_uci=raw_top1_uci,
            lumen_fused_top1_uci=fused_top1_uci,
            prefrontal_override=prefrontal_override,
            bonus_map=bonus_map,
            v_ca_map=v_ca_map,
            reason_map=reason_map,
            probs=probs,
            prompt_sha256=prompt_sha,
            scribe_context_tokens_added=0,
            mode=mode,
            elo_limited=self.limit_strength,
            uci_elo=self.uci_elo,
            arbitration_note=arbitration_note,
            book_hit=sr.book_hit,
            opening_name=sr.opening_name,
        )
        self.last_telemetry = telem
        return telem


def _apply_threefold_repetition_override(
    board: Any,
    raw_cands: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Clamp Q(s,a) to 0.50 (0 cp) for moves that cause or allow an opponent threefold repetition draw."""
    if not raw_cands:
        return raw_cands, False

    orig_top_uci = raw_cands[0].get("uci")
    updated: list[dict[str, Any]] = []
    for cand in raw_cands:
        c = dict(cand)
        mv = c.get("move")
        if mv is not None:
            u = board.make_move(mv)
            causes_3fold = board.history_hashes.count(board.zobrist) >= 3
            allows_3fold = False
            if not causes_3fold:
                for opp_mv in board.generate_legal_moves():
                    ou = board.make_move(opp_mv)
                    if board.history_hashes.count(board.zobrist) >= 3:
                        allows_3fold = True
                        board.unmake_move(opp_mv, ou)
                        break
                    board.unmake_move(opp_mv, ou)
            board.unmake_move(mv, u)

            if causes_3fold or (allows_3fold and float(c.get("win_prob", 0.50)) > 0.50):
                c["win_prob"] = 0.50
                c["policy_prior"] = 0.50
                c["score_cp"] = 0
                c["rep_clamped"] = True
        updated.append(c)

    updated.sort(
        key=lambda c: (float(c.get("win_prob", c.get("policy_prior", 0.50))), int(c.get("score_cp", 0))),
        reverse=True,
    )
    overrode_top1 = updated[0].get("uci") != orig_top_uci
    return updated, overrode_top1


class PureLumenChessBrain(BaseChessBrain):
    """Cartridge-Only Pure LUMEN Brain (`Chess_Expert` v5.0: Searchless 270M PoU-MoE + 32-PoU SWP).

    Loads ONLY LUMEN's `Chess_Expert` v5.0 cartridge — NO Gemma 4 LLM, NO 1,000-PoU base bank,
    NO tree search, NO classical heuristics, and NO opening book.
    """

    name = "Pure-LUMEN-Chess-v5"
    simulated = False

    def __init__(
        self,
        engine_mode: str = "pure_lumen",
        mcts_sims: int = 1,
        search_depth: int = 1,
        limit_strength: bool = False,
        uci_elo: int = 1500,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            use_lumen=True,
            chess_cartridge=True,
            load_pou_bank=False,
            use_llm=False,
            search_depth=search_depth,
            limit_strength=limit_strength,
            uci_elo=uci_elo,
            seed=seed,
        )
        self.engine_mode = engine_mode if engine_mode in ("pure_lumen", "pure_lumen_system1") else "pure_lumen"
        self.mcts_sims = max(1, int(mcts_sims))
        self.active_cartridge_name = CARTRIDGE_ID
        self.cartridge_status_msg = f"Cartridge-Only: {CARTRIDGE_ID} (Stateless 32-PoU)"
        self.model_name = f"Pure LUMEN [{CARTRIDGE_ID} Stateless]"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)

    def set_chess_cartridge(self, enabled: bool) -> bool:
        self.chess_cartridge = bool(enabled)
        return self.chess_cartridge

    def load(self) -> None:
        try:
            t0 = time.perf_counter()
            _EV.get_neural_engine()
            self.ready = True
            self.loading = False
            print(
                f"[Gevva0 Pure LUMEN v5.0] Online in {time.perf_counter() - t0:.2f}s | "
                f"Mode={self.engine_mode} | Search=ZERO | Gemma4=OFF | Book=OFF | ClassicalEval=OFF"
            )
        except Exception as exc:
            self.error = str(exc)
            self.loading = False
            print(f"[Gevva0 Pure LUMEN v5.0] Init failed ({exc})")

    def choose_move(
        self,
        board_or_fen: Any,
        time_limit_ms: float | None = 2500.0,
        stop_event: threading.Event | None = None,
        on_info: Callable[[int, int, int, float, list[str]], None] | None = None,
    ) -> ChessDecisionTelemetry:
        t0 = time.perf_counter()
        board = ChessBoard.from_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen.copy()

        with CARTRIDGE_EVAL_LOCK:
            res = _EV.analyze_position(board, top_k=64) if hasattr(_EV, "analyze_position") else _EV.pure_lumen_system1(board, top_k=64)
        mode_str = str(res.get("engine_mode", "searchless_pou_moe_v5"))

        raw_cands, rep_overrode = _apply_threefold_repetition_override(board, list(res.get("candidates") or []))
        raw_cands = raw_cands[:6]
        if raw_cands:
            res = dict(res)
            res["candidates"] = raw_cands
            res["best_move_uci"] = raw_cands[0]["uci"]
            res["best_move_san"] = raw_cands[0]["san"]
            res["score_cp"] = int(raw_cands[0]["score_cp"])
            if "win_prob" in raw_cands[0]:
                res["win_prob"] = float(raw_cands[0]["win_prob"])

        note = _EV.format_scribe_packet(res) if hasattr(_EV, "format_scribe_packet") else "Pure LUMEN v5.0 Searchless"
        if rep_overrode:
            note += " | Rep-Draw Guard"
        cands = [
            CandidateMove(
                move=c["move"],
                uci=c["uci"],
                san=c["san"],
                score_cp=int(c["score_cp"]),
                pv_uci=list(c.get("pv_uci") or [c["uci"]]),
                see_cp=0,
                is_mate1=bool(c.get("is_mate1", False)),
            )
            for c in raw_cands
        ]
        bd = res.get("eval_breakdown") or {}
        pou_acts = dict(bd.get("pou_activations") or {})
        phase = int(bd.get("phase", 12))

        if not cands:
            telem = ChessDecisionTelemetry(
                chosen_move=None,
                chosen_uci=None,
                chosen_san=None,
                score_cp=int(res.get("score_cp", 0)),
                depth=0,
                nodes=int(res.get("nodes", 1)),
                search_ms=float(res.get("elapsed_ms", 0.0)),
                total_ms=(time.perf_counter() - t0) * 1000.0,
                pv_uci=[],
                candidates=[],
                pou_activations=pou_acts,
                phase=phase,
                option_labels=[],
                label_to_uci={},
                mode="terminal",
                elo_limited=self.limit_strength,
                uci_elo=self.uci_elo,
                arbitration_note="Terminal",
            )
            self.last_telemetry = telem
            return telem

        chosen = self.elo_limiter.select_candidate(cands) if self.elo_limiter.limit_strength else cands[0]
        if self.elo_limiter.limit_strength:
            note = f"Pure LUMEN UCI_Elo={self.uci_elo} ({self.elo_limiter.profile_for().title})"

        _, _, labels, label_to_uci = self._build_state_prompt(board, cands)
        vis_vals = [float(c.get("visits", c.get("policy_prior", 0.01))) for c in raw_cands]
        vis_tot = sum(vis_vals) or 1.0
        probs = {lbl: round(vis_vals[i] / vis_tot, 4) for i, lbl in enumerate(labels)}

        total_ms = (time.perf_counter() - t0) * 1000.0
        if on_info is not None:
            on_info(int(res.get("depth", 1)), chosen.score_cp, int(res.get("nodes", 1)), total_ms, chosen.pv_uci)
        self.latencies.append(total_ms)
        self.total_decisions += 1

        telem = ChessDecisionTelemetry(
            chosen_move=chosen.move,
            chosen_uci=chosen.uci,
            chosen_san=chosen.san,
            score_cp=chosen.score_cp,
            depth=int(res.get("depth", 1)),
            nodes=int(res.get("nodes", 1)),
            search_ms=float(res.get("elapsed_ms", total_ms)),
            total_ms=total_ms,
            pv_uci=chosen.pv_uci,
            candidates=cands,
            pou_activations=pou_acts,
            phase=phase,
            option_labels=labels,
            label_to_uci=label_to_uci,
            llm_raw_top1_uci=chosen.uci,
            lumen_fused_top1_uci=chosen.uci,
            prefrontal_override=False,
            probs=probs,
            mode=mode_str,
            elo_limited=self.limit_strength,
            uci_elo=self.uci_elo,
            arbitration_note=note,
            book_hit=False,
            opening_name=None,
            win_prob=float(res.get("win_prob", 0.5)),
            scribe_packet=note,
            blunder_avoided=res.get("blunder_avoided"),
        )
        self.last_telemetry = telem
        return telem
