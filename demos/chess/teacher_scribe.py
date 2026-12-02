"""Gemma 4 SCRIBE Chess Teacher: explains each move's chess concepts from LUMEN Cartridge telemetry."""

from __future__ import annotations

import math
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from brain import CARTRIDGE_EVAL_LOCK, CandidateMove, ChessBoard, _EV
from personality import (
    MoveGradingConfig,
    TeacherPersonality,
    load_personality,
    render_prompt_template,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from gevva0.config import (
    _resolve_single_model_candidate,
    format_friendly_name,
    resolve_model_path,
    scan_models,
)
from gevva0.prompt_formats import COMMON_STOP_STRINGS, get_turn_wrappers

_QUANT_SUFFIX_RE = re.compile(
    r"\s+(?:NVFP4|MXFP4|Q\d+_[A-Z0-9_]+|BF16|F16|F32)$",
    re.IGNORECASE,
)


def resolve_teacher_llm_path(llm_spec: str | Path | None) -> Path | None:
    """Resolve an explicit `--llm` model folder/name/path from `models/`, or raise FileNotFoundError."""
    if llm_spec is None:
        return None
    spec_str = str(llm_spec).strip()
    if not spec_str:
        return None

    local_models_cand = _PROJECT_ROOT / "models" / spec_str
    if local_models_cand.exists():
        resolved_local = _resolve_single_model_candidate(local_models_cand, allow_fuzzy=True)
        if resolved_local is not None:
            return resolved_local

    resolved = _resolve_single_model_candidate(spec_str, allow_fuzzy=True)
    if resolved is not None:
        return resolved

    avail = sorted({str(m.get("folder") or m["filename"]) for m in scan_models()})
    avail_str = ", ".join(avail) if avail else "(none found)"
    raise FileNotFoundError(f"LLM model '{spec_str}' not found in models/. Available: {avail_str}")


def short_model_label(model_path: str | Path | None) -> str:
    """Return a compact human-readable model label (e.g. 'Qwen 3.5 4B', 'Gemma 4 E2B')."""
    target: Path | None = None
    if model_path:
        target = Path(model_path)
    else:
        try:
            target = resolve_model_path(None)
        except Exception:
            target = None
    if target is None:
        return "LLM"
    friendly = format_friendly_name(target.name)
    cleaned = _QUANT_SUFFIX_RE.sub("", friendly).strip()
    return cleaned or friendly


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    english_name: str
    native_name: str
    font_family: str = "Segoe UI"


TEACHER_LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec("en", "English", "English", "Segoe UI"),
    LanguageSpec("es", "Spanish", "Español", "Segoe UI"),
    LanguageSpec("zh", "Chinese", "中文", "Microsoft YaHei UI"),
    LanguageSpec("hi", "Hindi", "हिन्दी", "Nirmala UI"),
    LanguageSpec("ar", "Arabic", "العربية", "Segoe UI"),
    LanguageSpec("fr", "French", "Français", "Segoe UI"),
    LanguageSpec("pt", "Portuguese", "Português", "Segoe UI"),
    LanguageSpec("ru", "Russian", "Русский", "Segoe UI"),
    LanguageSpec("de", "German", "Deutsch", "Segoe UI"),
    LanguageSpec("ja", "Japanese", "日本語", "Yu Gothic UI"),
    LanguageSpec("ko", "Korean", "한국어", "Malgun Gothic"),
    LanguageSpec("it", "Italian", "Italiano", "Segoe UI"),
    LanguageSpec("tr", "Turkish", "Türkçe", "Segoe UI"),
    LanguageSpec("vi", "Vietnamese", "Tiếng Việt", "Segoe UI"),
    LanguageSpec("id", "Indonesian", "Bahasa Indonesia", "Segoe UI"),
    LanguageSpec("pl", "Polish", "Polski", "Segoe UI"),
    LanguageSpec("nl", "Dutch", "Nederlands", "Segoe UI"),
    LanguageSpec("uk", "Ukrainian", "Українська", "Segoe UI"),
    LanguageSpec("th", "Thai", "ไทย", "Leelawadee UI"),
    LanguageSpec("bn", "Bengali", "বাংলা", "Nirmala UI"),
    LanguageSpec("sv", "Swedish", "Svenska", "Segoe UI"),
    LanguageSpec("el", "Greek", "Ελληνικά", "Segoe UI"),
    LanguageSpec("cs", "Czech", "Čeština", "Segoe UI"),
    LanguageSpec("ro", "Romanian", "Română", "Segoe UI"),
)

LANGUAGE_BY_CODE: dict[str, LanguageSpec] = {lang.code: lang for lang in TEACHER_LANGUAGES}


def resolve_language(spec: str | None = None) -> LanguageSpec:
    """Resolve a language code, English name, or native name to a `LanguageSpec`."""
    if spec is None or not str(spec).strip():
        return LANGUAGE_BY_CODE["en"]
    key = str(spec).strip().lower()
    if key in LANGUAGE_BY_CODE:
        return LANGUAGE_BY_CODE[key]
    for lang in TEACHER_LANGUAGES:
        if lang.english_name.lower() == key or lang.native_name.lower() == key:
            return lang
    avail = ", ".join(f"{l.code} ({l.english_name})" for l in TEACHER_LANGUAGES)
    raise ValueError(f"Unsupported language '{spec}'. Supported: {avail}")


POU_TEACHER_CONCEPTS: dict[str, str] = {
    "P1_CheckmateDeliveryLock": "delivering checkmate",
    "P2_ForcedCheckEvasionGate": "resolving check safely",
    "P3_MateThreatAlarm": "defending against a checkmate threat",
    "P4_SpecialRulesLegalityGate": "castling, en passant, or promotion rules",
    "P5_HangingPieceBlunderAlert": "avoiding hanging pieces",
    "P6_StalemateAndDrawGuard": "avoiding stalemate or draw traps",
    "P7_MaterialBalanceAdvantage": "material balance",
    "P8_KnightForkPattern": "knight fork tactics",
    "P9_PinAndSkewerRay": "pins and skewers along open lines",
    "P10_DiscoveredAndDoubleCheck": "discovered attacks and double checks",
    "P11_DeflectionAndOverload": "deflecting overloaded defenders",
    "P12_TrappedPieceSensor": "piece escape squares",
    "P13_CentralControlDomination": "central control (d4/e4/d5/e5)",
    "P14_DevelopmentAndTempoLead": "piece development and tempo",
    "P15_CastledKingShelter": "castled king pawn shelter",
    "P16_ExposedKingCrossfireAlert": "king safety against open lines",
    "P17_PawnStormAndShieldRip": "pawn storm pressure on the enemy king",
    "P18_BackRankWeaknessSensor": "back-rank safety",
    "P19_PassedPawnMomentum": "passed pawn advancement",
    "P20_RuleOfTheSquareWin": "pawn race and king square calculation",
    "P21_PawnStructureIntegrity": "healthy pawn structure",
    "P22_OutpostSquareControl": "strong piece outposts",
    "P23_SpaceClampAdvantage": "space advantage",
    "P24_BishopPairSynergy": "bishop pair coordination",
    "P25_PieceMobilityAndHarmony": "piece mobility and coordination",
    "P26_RookOpenFileAndSeventh": "rook activity on open files or the 7th rank",
    "P27_QueenActivityAndCoordination": "queen coordination",
    "P28_OppositeColorBishopDynamic": "opposite-colored bishop dynamics",
    "P29_EndgameKingActivityOpposition": "endgame king activity and opposition",
    "P30_DrawishFortressOrOCBScale": "fortress and draw dynamics",
    "P31_TacticalRefutationVeto": "tactical safety",
    "P32_EndgamePhaseTransition": "endgame transition",
}


@dataclass
class TeacherMessage:
    ply: int
    move_label: str
    text: str
    source: str
    mover_kind: str
    win_pct: float | None = None
    latency_ms: float = 0.0
    grade: str = ""
    win_delta: float | None = None
    language_code: str = "en"


@dataclass
class MoveExplainRequest:
    generation: int
    ply: int
    move_num: int
    mover_side: int
    mover_kind: str  # "human" | "bot"
    mover_name: str
    san: str
    uci: str
    fen_before: str
    fen_after: str
    moved_piece: int = 0
    captured_piece: int = 0
    in_check: bool = False
    is_checkmate: bool = False
    is_stalemate: bool = False
    game_over_desc: str = ""
    win_prob: float | None = None
    score_cp: int | None = None
    scribe_packet: str = ""
    pou_activations: dict[str, float] = field(default_factory=dict)
    pou_before: dict[str, float] = field(default_factory=dict)
    blunder_avoided: dict[str, Any] | None = None
    candidates: list[CandidateMove] = field(default_factory=list)
    best_alt_san: str | None = None
    best_alt_win_prob: float | None = None
    second_best_san: str | None = None
    second_best_win_prob: float | None = None
    num_legal_moves: int = 0
    game_phase: int = 12
    opponent_best_reply: str | None = None
    opponent_reply_win_prob: float | None = None
    top_candidates_raw: list[tuple[str, float]] = field(default_factory=list)
    material_balance_white: int | None = None


@dataclass
class UserQuestionRequest:
    generation: int
    question: str
    ply: int
    fullmove: int
    turn_side: int
    current_fen: str
    move_list_san: str = ""
    white_clock_str: str = ""
    black_clock_str: str = ""
    time_control_label: str = ""
    clock_unlimited: bool = False
    game_mode: str = "human_vs_bot"
    human_color: int = 1
    game_over_desc: str = ""
    last_move_summary: str = ""
    recent_chat: list[tuple[str, str]] = field(default_factory=list)


_FILES = "abcdefgh"
_RANKS = "12345678"
_SHORT_PIECE_CHAR = {1: "", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K"}


def format_board_piece_map(board: Any) -> str:
    """Return an explicit, unambiguous piece-to-square map for both sides."""
    w_maj: list[str] = []
    w_pawns: list[str] = []
    b_maj: list[str] = []
    b_pawns: list[str] = []
    for sq in range(64):
        p = board.squares[sq]
        if p == 0:
            continue
        sq_name = _FILES[sq & 7] + _RANKS[sq >> 3]
        pt = abs(p)
        if pt == 1:
            (w_pawns if p > 0 else b_pawns).append(sq_name)
        else:
            tok = f"{_SHORT_PIECE_CHAR.get(pt, '')}{sq_name}"
            (w_maj if p > 0 else b_maj).append(tok)

    # Put King/Queen/Rook/Bishop/Knight in canonical order
    order = {"K": 0, "Q": 1, "R": 2, "B": 3, "N": 4}
    w_maj.sort(key=lambda s: (order.get(s[0], 9), s))
    b_maj.sort(key=lambda s: (order.get(s[0], 9), s))
    w_str = ", ".join(w_maj) + (f", Pawns {','.join(w_pawns)}" if w_pawns else "")
    b_str = ", ".join(b_maj) + (f", Pawns {','.join(b_pawns)}" if b_pawns else "")
    return f"White: {w_str} | Black: {b_str}"


_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>\s*thought[\s\S]*?<channel\|>", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINKING_PREFIX_RE = re.compile(r"^\s*Thinking\s+Process\s*:\s*", re.IGNORECASE)
_TAG_RE = re.compile(r"<\|?/?(?:turn|channel|thought|think|end_of_turn|im_start|im_end)[^>\n]*\|?>", re.IGNORECASE)
_POU_PREFIX_RE = re.compile(r"\bP\d{1,2}_[A-Za-z0-9_]+\b")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+", re.MULTILINE)


def sanitize_teacher_text(raw_text: str) -> str:
    """Strip thought blocks, special tokens, markdown formatting, and excess whitespace."""
    txt = str(raw_text or "")
    txt = _THOUGHT_BLOCK_RE.sub(" ", txt)
    txt = _THINK_BLOCK_RE.sub(" ", txt)
    txt = _TAG_RE.sub(" ", txt)
    txt = _THINKING_PREFIX_RE.sub("", txt)
    txt = _BULLET_LINE_RE.sub("", txt)
    txt = txt.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    txt = re.sub(r"^#+\s*", "", txt, flags=re.MULTILINE)
    txt = _POU_PREFIX_RE.sub(
        lambda m: POU_TEACHER_CONCEPTS.get(m.group(0), m.group(0).split("_", 1)[-1]),
        txt,
    )
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _top_pou_concepts(pou_activations: dict[str, float], limit: int = 3) -> list[str]:
    if not pou_activations:
        return []
    ranked = sorted(
        pou_activations.items(),
        key=lambda kv: (float(kv[1]), 1.0 if kv[0].startswith(("P1_", "P3_", "P5_", "P13_", "P14_", "P15_", "P32_")) else 0.0),
        reverse=True,
    )
    concepts: list[str] = []
    for key, val in ranked:
        if float(val) < 0.45 and concepts:
            break
        label = POU_TEACHER_CONCEPTS.get(key)
        if not label:
            label = re.sub(r"([a-z])([A-Z])", r"\1 \2", key.split("_", 1)[-1]).lower()
        if label not in concepts:
            concepts.append(label)
        if len(concepts) >= limit:
            break
    return concepts


_PIECE_NAMES = {
    1: "Pawn",
    2: "Knight",
    3: "Bishop",
    4: "Rook",
    5: "Queen",
    6: "King",
}

_DIRECTIONAL_POUS = {
    "P7_MaterialBalanceAdvantage",
    "P13_CentralControlDomination",
    "P14_DevelopmentAndTempoLead",
    "P19_PassedPawnMomentum",
    "P22_OutpostSquareControl",
    "P23_SpaceClampAdvantage",
    "P24_BishopPairSynergy",
    "P26_RookOpenFileAndSeventh",
}


def _cp_to_win_prob(cp: int) -> float:
    x = max(-10.0, min(10.0, 0.00368208 * float(cp)))
    return 1.0 / (1.0 + math.exp(-x))


def _format_move_tag(move_num: int, mover_side: int, san: str) -> str:
    return f"{move_num}. {san}" if mover_side == 1 else f"{move_num}... {san}"


def _phase_label(phase: int) -> str:
    if phase >= 18:
        return "Opening"
    if phase >= 8:
        return "Middlegame"
    return "Endgame"


def describe_move_action(req: MoveExplainRequest) -> dict[str, str]:
    """Produce exact plain-English board-level facts for a move."""
    side_name = "White" if req.mover_side == 1 else "Black"
    opp_name = "Black" if req.mover_side == 1 else "White"
    piece_name = _PIECE_NAMES.get(abs(req.moved_piece), "")
    if not piece_name:
        lead = req.san.lstrip("+#")
        if lead.startswith("O-O"):
            piece_name = "King"
        elif lead and lead[0] in ("N", "B", "R", "Q", "K"):
            piece_name = {"N": "Knight", "B": "Bishop", "R": "Rook", "Q": "Queen", "K": "King"}[lead[0]]
        else:
            piece_name = "Pawn"

    from_sq = req.uci[:2] if len(req.uci) >= 4 else ""
    to_sq = req.uci[2:4] if len(req.uci) >= 4 else ""
    cap_name = _PIECE_NAMES.get(abs(req.captured_piece), "")
    captured_str = cap_name if cap_name else "none"

    flags: list[str] = []
    if req.san.startswith("O-O-O"):
        flags.append("queenside castling")
    elif req.san.startswith("O-O"):
        flags.append("kingside castling")
    if cap_name:
        flags.append(f"captured {opp_name}'s {cap_name}")
    if "=" in req.san:
        flags.append("pawn promotion")
    if req.is_checkmate:
        flags.append("checkmate")
    elif req.in_check:
        flags.append("check")
    if req.is_stalemate:
        flags.append("stalemate")
    move_type = ", ".join(flags) if flags else "quiet positional move"

    if req.mover_kind == "bot":
        actor = f"The Bot ({side_name})"
    elif req.mover_kind == "human" and req.mover_name == "You":
        actor = f"You ({side_name})"
    else:
        actor = side_name

    if req.san.startswith("O-O-O"):
        summary = f"{actor} castled queenside (O-O-O)"
    elif req.san.startswith("O-O"):
        summary = f"{actor} castled kingside (O-O)"
    elif cap_name:
        summary = f"{actor} moved {piece_name} from {from_sq} to {to_sq} ({req.san}), capturing {opp_name}'s {cap_name}"
    else:
        summary = f"{actor} moved {piece_name} from {from_sq} to {to_sq} ({req.san})"

    extra_notes: list[str] = []
    if "=" in req.san:
        extra_notes.append("promotion")
    if req.is_checkmate:
        extra_notes.append("checkmate!")
    elif req.in_check:
        extra_notes.append("check!")
    elif req.is_stalemate:
        extra_notes.append("stalemate")
    if not extra_notes and not cap_name and not req.san.startswith("O-O"):
        extra_notes.append("quiet move")
    if extra_notes:
        summary = f"{summary} ({', '.join(extra_notes)})"

    return {
        "piece_name": piece_name,
        "from_square": from_sq,
        "to_square": to_sq,
        "captured_piece": captured_str,
        "move_type": move_type,
        "move_action_summary": summary,
        "mover_actor": actor,
    }


def compute_pou_deltas(pou_before: dict[str, float], pou_after: dict[str, float]) -> dict[str, str]:
    """Compute perspective-corrected LUMEN 32-PoU deltas from before to after a move."""
    if not pou_before or not pou_after:
        return {
            "pou_increased": "none",
            "pou_decreased": "none",
            "pou_delta_summary": "no significant concept shifts",
        }

    deltas: list[tuple[str, float]] = []
    for k, raw_a in pou_after.items():
        if k not in pou_before:
            continue
        b_val = float(pou_before[k])
        a_val = (1.0 - float(raw_a)) if k in _DIRECTIONAL_POUS else float(raw_a)
        deltas.append((k, a_val - b_val))

    inc = sorted(((k, d) for k, d in deltas if d >= 0.05), key=lambda kv: kv[1], reverse=True)[:3]
    dec = sorted(((k, d) for k, d in deltas if d <= -0.05), key=lambda kv: kv[1])[:2]

    def _fmt_list(items: list[tuple[str, float]]) -> str:
        if not items:
            return "none"
        parts = []
        for key, d in items:
            lbl = POU_TEACHER_CONCEPTS.get(key) or re.sub(r"([a-z])([A-Z])", r"\1 \2", key.split("_", 1)[-1]).lower()
            parts.append(f"{lbl} ({d:+.2f})")
        return ", ".join(parts)

    inc_str = _fmt_list(inc)
    dec_str = _fmt_list(dec)
    summary_parts: list[str] = []
    if inc:
        summary_parts.append(f"gained: {inc_str}")
    if dec:
        summary_parts.append(f"lost: {dec_str}")
    summary = "; ".join(summary_parts) if summary_parts else "steady positional balance (no major concept swings)"
    return {
        "pou_increased": inc_str,
        "pou_decreased": dec_str,
        "pou_delta_summary": summary,
    }


def grade_move(
    req: MoveExplainRequest,
    cfg: MoveGradingConfig | None = None,
) -> tuple[str, str, str, float, float]:
    """Grade a move using Win% deltas and return `(grade, reason, win_swing_summary, win_delta_pct, drop_vs_best_pct)`."""
    g = cfg or MoveGradingConfig()
    played_wp = float(req.win_prob) if req.win_prob is not None else 0.50
    best_wp = float(req.best_alt_win_prob) if req.best_alt_win_prob is not None else played_wp
    best_san = req.best_alt_san or req.san

    win_before_pct = best_wp * 100.0
    win_after_pct = played_wp * 100.0
    win_delta_pct = win_after_pct - win_before_pct
    drop_vs_best_pct = max(0.0, win_before_pct - win_after_pct)

    margin_2nd_pct = 0.0
    if req.best_alt_win_prob is not None and req.second_best_win_prob is not None:
        margin_2nd_pct = max(0.0, (req.best_alt_win_prob - req.second_best_win_prob) * 100.0)

    is_best_move = (req.best_alt_san is None or req.best_alt_san == req.san or drop_vs_best_pct <= g.best_max_drop)
    if req.is_checkmate:
        grade = "Best"
        reason = "Delivers checkmate"
    elif (
        is_best_move
        and margin_2nd_pct >= g.brilliant_min_margin_vs_2nd
        and win_after_pct >= g.brilliant_min_win_pct
        and (req.num_legal_moves == 0 or req.num_legal_moves >= 4)
    ):
        grade = "Brilliant"
        reason = f"Only winning/strong move (+{margin_2nd_pct:.1f}% ahead of 2nd best)"
    elif drop_vs_best_pct <= g.best_max_drop:
        grade = "Best"
        reason = "Matches the engine's top choice" if best_san == req.san else f"Nearly identical to top choice {best_san}"
    elif drop_vs_best_pct <= g.very_good_max_drop:
        grade = "Very Good"
        reason = f"Strong play (within {drop_vs_best_pct:.1f}% of {best_san})"
    elif drop_vs_best_pct <= g.good_max_drop:
        grade = "Good"
        reason = f"Solid move ({drop_vs_best_pct:.1f}% behind {best_san})"
    elif drop_vs_best_pct <= g.mistake_max_drop:
        grade = "Mistake"
        reason = f"Drops {drop_vs_best_pct:.1f}% Win% compared to {best_san}"
    else:
        grade = "Blunder"
        reason = f"Drops {drop_vs_best_pct:.1f}% Win% compared to {best_san}"

    if req.is_checkmate:
        swing = "Checkmate delivered — game won!"
    elif req.is_stalemate:
        swing = "Stalemate draw."
    elif drop_vs_best_pct >= g.game_losing_drop and win_before_pct >= 40.0 and win_after_pct <= 30.0:
        swing = (
            f"Critical blunder: this move likely lost the game "
            f"(Win% plunged from {win_before_pct:.0f}% to {win_after_pct:.0f}%; {best_san} kept {win_before_pct:.0f}%)."
        )
    elif drop_vs_best_pct >= g.game_losing_drop and win_before_pct >= 65.0 and win_after_pct < 55.0:
        swing = (
            f"Major blunder: threw away a winning advantage "
            f"(Win% fell from {win_before_pct:.0f}% to {win_after_pct:.0f}%; {best_san} was much stronger)."
        )
    elif grade == "Blunder":
        swing = f"Serious blunder losing {drop_vs_best_pct:.0f}% Win% ({best_san} was far stronger)."
    elif grade == "Mistake":
        swing = f"Costly inaccuracy losing {drop_vs_best_pct:.0f}% Win% compared to {best_san}."
    elif grade == "Brilliant":
        swing = f"Found the critical forcing move ({win_after_pct:.0f}% Win%, +{margin_2nd_pct:.0f}% clearer than alternatives)."
    elif win_after_pct >= 70.0:
        swing = f"Maintains a commanding winning advantage ({win_after_pct:.0f}% Win%)."
    elif win_after_pct >= 56.0:
        swing = f"Keeps a healthy edge ({win_after_pct:.0f}% Win%)."
    elif win_after_pct >= 44.0:
        swing = f"Keeps the game balanced ({win_after_pct:.0f}% Win%)."
    elif win_after_pct >= 28.0:
        swing = f"Faces pressure ({win_after_pct:.0f}% Win%)."
    else:
        swing = f"Tough defensive position ({win_after_pct:.0f}% Win%)."

    return grade, reason, swing, win_delta_pct, drop_vs_best_pct


def build_template_variables(
    req: MoveExplainRequest,
    cfg: MoveGradingConfig | None = None,
    language: LanguageSpec | None = None,
) -> dict[str, str]:
    """Assemble all documented `{variable}` placeholders for personality prompt templates."""
    action = describe_move_action(req)
    pou_deltas = compute_pou_deltas(req.pou_before, req.pou_activations)
    grade, reason, swing, win_delta_pct, drop_pct = grade_move(req, cfg=cfg)

    played_wp = float(req.win_prob) if req.win_prob is not None else 0.50
    best_wp = float(req.best_alt_win_prob) if req.best_alt_win_prob is not None else played_wp
    best_san = req.best_alt_san or req.san
    second_san = req.second_best_san or "none"

    margin_2nd_str = "0.0%"
    if req.best_alt_win_prob is not None and req.second_best_win_prob is not None:
        margin_2nd_str = f"{(req.best_alt_win_prob - req.second_best_win_prob) * 100.0:+.1f}%"

    cand_parts: list[str] = []
    if req.top_candidates_raw:
        for idx, (c_san, c_wp) in enumerate(req.top_candidates_raw[:3], start=1):
            cand_parts.append(f"{idx}. {c_san} ({c_wp * 100.0:.1f}%)")
    else:
        if req.best_alt_san and req.best_alt_win_prob is not None:
            cand_parts.append(f"1. {req.best_alt_san} ({req.best_alt_win_prob * 100.0:.1f}%)")
        if req.second_best_san and req.second_best_win_prob is not None:
            cand_parts.append(f"2. {req.second_best_san} ({req.second_best_win_prob * 100.0:.1f}%)")
        if not cand_parts and req.candidates:
            for idx, c in enumerate(req.candidates[:3], start=1):
                c_wp = _cp_to_win_prob(c.score_cp) * 100.0
                cand_parts.append(f"{idx}. {c.san} ({c_wp:.1f}%)")
    top_cands_str = ", ".join(cand_parts) if cand_parts else f"1. {req.san} ({played_wp * 100.0:.1f}%)"

    concepts = _top_pou_concepts(req.pou_activations, limit=4)
    active_concepts_str = ", ".join(concepts) if concepts else "piece coordination and board balance"

    scored_concepts: list[str] = []
    if req.pou_activations:
        ranked_scored = sorted(
            req.pou_activations.items(),
            key=lambda kv: (float(kv[1]), 1.0 if kv[0].startswith(("P1_", "P3_", "P5_", "P13_", "P14_", "P15_", "P32_")) else 0.0),
            reverse=True,
        )
        for k, v in ranked_scored[:5]:
            if float(v) < 0.40 and scored_concepts:
                break
            lbl = POU_TEACHER_CONCEPTS.get(k) or re.sub(r"([a-z])([A-Z])", r"\1 \2", k.split("_", 1)[-1]).lower()
            scored_concepts.append(f"{lbl} ({float(v):.2f})")
    active_concepts_scored_str = ", ".join(scored_concepts) if scored_concepts else "piece coordination (0.50)"

    _ALERT_LABELS = {
        "P1_CheckmateDeliveryLock": "checkmate opportunity on the board",
        "P3_MateThreatAlarm": "opponent checkmate threat",
        "P5_HangingPieceBlunderAlert": "undefended or hanging piece alert",
        "P8_KnightForkPattern": "knight fork tactical motif",
        "P16_ExposedKingCrossfireAlert": "exposed king on open lines",
        "P18_BackRankWeaknessSensor": "back-rank weakness",
        "P31_TacticalRefutationVeto": "tactical refutation risk",
    }
    warn_list = [
        f"{msg} ({float(req.pou_activations[k]):.2f})"
        for k, msg in _ALERT_LABELS.items()
        if float(req.pou_activations.get(k, 0.0)) >= 0.50
    ]
    tactical_warnings_str = ", ".join(warn_list) if warn_list else "none"

    if req.material_balance_white is None:
        material_summary_str = "Equal material"
    elif req.material_balance_white == 0:
        material_summary_str = "Equal material"
    elif req.material_balance_white > 0:
        material_summary_str = f"White leads by +{req.material_balance_white} material"
    else:
        material_summary_str = f"Black leads by +{-req.material_balance_white} material"

    opp_reply_str = req.opponent_best_reply or "none"
    opp_wp_str = f"{req.opponent_reply_win_prob * 100.0:.1f}%" if req.opponent_reply_win_prob is not None else "unknown"

    ba_san = (
        req.blunder_avoided.get("san")
        if (req.blunder_avoided and req.blunder_avoided.get("san") and req.blunder_avoided.get("san") != req.san)
        else "none"
    )

    lang_spec = language or LANGUAGE_BY_CODE["en"]
    if req.mover_kind == "bot":
        pronoun_rule = (
            "The Bot (Gevva0) played this move, NOT the student. Refer to the mover strictly in third person "
            "('The Bot played...', 'Gevva0 chose...'). Never say 'You played' or 'Your move' for this move; "
            "address the student as 'you' only when suggesting how they should respond."
        )
    elif req.mover_kind == "human" and req.mover_name == "You":
        pronoun_rule = (
            "The student (You) played this move. Address the student directly in second person "
            "('You played...', 'Your move...')."
        )
    else:
        pronoun_rule = f"Refer to the mover ({action['mover_actor']}) in third person."

    return {
        "language": lang_spec.english_name,
        "language_code": lang_spec.code,
        "mover_name": req.mover_name,
        "mover_kind": req.mover_kind,
        "mover_actor": action["mover_actor"],
        "pronoun_rule": pronoun_rule,
        "mover_side": "White" if req.mover_side == 1 else "Black",
        "move_number": str(req.move_num),
        "move_san": req.san,
        "move_tag": _format_move_tag(req.move_num, req.mover_side, req.san),
        "move_uci": req.uci,
        "piece_name": action["piece_name"],
        "from_square": action["from_square"],
        "to_square": action["to_square"],
        "captured_piece": action["captured_piece"],
        "move_type": action["move_type"],
        "move_action_summary": action["move_action_summary"],
        "move_grade": grade,
        "grade_reason": reason,
        "win_pct_before": f"{best_wp * 100.0:.1f}%",
        "win_pct_after": f"{played_wp * 100.0:.1f}%",
        "win_pct_delta": f"{win_delta_pct:+.1f}%",
        "win_pct_drop_vs_best": f"{drop_pct:.1f}%",
        "win_swing_summary": swing,
        "best_move_san": best_san,
        "best_move_win_pct": f"{best_wp * 100.0:.1f}%",
        "second_best_san": second_san,
        "margin_vs_2nd": margin_2nd_str,
        "top_candidates_summary": top_cands_str,
        "blunder_avoided": str(ba_san),
        "opponent_best_reply": str(opp_reply_str),
        "opponent_reply_win_pct": opp_wp_str,
        "material_summary": material_summary_str,
        "active_concepts": active_concepts_str,
        "active_concepts_scored": active_concepts_scored_str,
        "tactical_warnings": tactical_warnings_str,
        "pou_increased": pou_deltas["pou_increased"],
        "pou_decreased": pou_deltas["pou_decreased"],
        "pou_delta_summary": pou_deltas["pou_delta_summary"],
        "game_phase": _phase_label(req.game_phase),
        "fen_before": req.fen_before,
        "fen_after": req.fen_after,
    }


def synthesize_fallback_explanation(
    req: MoveExplainRequest,
    cfg: MoveGradingConfig | None = None,
) -> str:
    """Create a concise, grounded 1-2 sentence teacher explanation without an LLM."""
    move_tag = _format_move_tag(req.move_num, req.mover_side, req.san)
    if req.mover_kind == "human" and req.mover_name == "You":
        subject = "You played"
    elif req.mover_kind == "bot":
        subject = "The Bot played"
    else:
        subject = f"{req.mover_name} played"
    concepts = _top_pou_concepts(req.pou_activations, limit=2)
    grade, _reason, swing, _delta, drop_pct = grade_move(req, cfg=cfg)

    if req.is_checkmate:
        return f"{subject} {move_tag} to deliver checkmate! Every escape square for the enemy king is covered."
    if req.is_stalemate:
        return f"{subject} {move_tag}, which leaves the opponent with no legal moves and no check, resulting in a stalemate draw."

    traits: list[str] = []
    if req.san.startswith("O-O-O"):
        traits.append("tucking the king safely to the queenside while activating the rook")
    elif req.san.startswith("O-O"):
        traits.append("castling kingside for king safety and bringing the rook toward the center")
    elif "=" in req.san:
        traits.append("promoting a pawn into a major piece")
    elif req.captured_piece != 0:
        traits.append("capturing material")

    if req.in_check:
        traits.append("putting the opponent's king in check")

    if grade in ("Blunder", "Mistake"):
        first_sent = f"[{grade}] {subject} {move_tag}."
    elif grade == "Brilliant":
        first_sent = f"[Brilliant] {subject} {move_tag}!"
    elif concepts:
        if traits:
            first_sent = f"{subject} {move_tag}, {traits[0]} and reinforcing {concepts[0]}."
        else:
            joined = " and ".join(concepts)
            first_sent = f"{subject} {move_tag}, focusing on {joined}."
    elif traits:
        first_sent = f"{subject} {move_tag}, {', '.join(traits)}."
    else:
        first_sent = f"{subject} {move_tag} to develop and improve piece coordination."

    if drop_pct >= 8.0 or grade in ("Mistake", "Blunder", "Brilliant"):
        return f"{first_sent} {swing}"
    if req.blunder_avoided:
        ba_san = req.blunder_avoided.get("san")
        if ba_san and ba_san != req.san:
            return f"{first_sent} It smartly sidesteps the blunder {ba_san}."
    return f"{first_sent} {swing}"


class ChessTeacherScribe:
    """Background SCRIBE coach that explains played moves using LUMEN telemetry and a configurable LLM personality."""

    def __init__(
        self,
        use_llm: bool = False,
        model_path: str | Path | None = None,
        on_eval_update: Callable[[int], None] | None = None,
        personality: TeacherPersonality | str | Path | None = None,
        language: str | None = None,
        enable_cot: bool = False,
    ) -> None:
        self.personality: TeacherPersonality = (
            personality if isinstance(personality, TeacherPersonality) else load_personality(personality)
        )
        self.language: LanguageSpec = resolve_language(language)
        self.enable_cot: bool = bool(enable_cot)
        self.ui_title: str = self.personality.ui_title
        self.WELCOME_TEXT: str = self.personality.welcome_message

        self.llm_enabled: bool = bool(use_llm)
        self.resolved_model_path: Path | None = resolve_teacher_llm_path(model_path) if model_path else None
        self.model_path: str | Path | None = self.resolved_model_path
        self.on_eval_update = on_eval_update

        try:
            effective_path = self.resolved_model_path or resolve_model_path(None)
        except Exception:
            effective_path = self.resolved_model_path
        self.llm_display_name: str = short_model_label(effective_path)
        self.llm_full_name: str = format_friendly_name(effective_path.name) if effective_path else self.llm_display_name

        self.llm_status: str = "loading" if self.llm_enabled else "off"
        self.llm_error: str | None = None
        self.thinking_label: str | None = None

        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._generation: int = 0
        self._engine: Any | None = None
        self._stop_event = threading.Event()
        self._queue: queue.Queue[MoveExplainRequest | UserQuestionRequest | None] = queue.Queue(maxsize=6)

        self.messages: list[TeacherMessage] = [
            TeacherMessage(
                ply=0,
                move_label=f"{self.personality.name} Ready",
                text=self.WELCOME_TEXT,
                source="Teacher Scribe",
                mover_kind="system",
            )
        ]

        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="chess-teacher-scribe")
        self._worker.start()

    def load_llm_async(self) -> None:
        """Load the LLM engine on a background thread when enabled."""
        if not self.llm_enabled:
            self.llm_status = "off"
            return
        with self._load_lock:
            if self._engine is not None:
                self.llm_status = "ready"
                return
            self.llm_status = "loading"
            self.llm_error = None

        def _loader() -> None:
            try:
                from gevva0 import GemmaDecisionEngine

                eng = GemmaDecisionEngine.from_config(
                    model_path=str(self.resolved_model_path) if self.resolved_model_path else None,
                    mmproj_path=None,
                    load_calibration=False,
                    n_ctx=self.personality.llm.n_ctx,
                    sparse_logit_proj=False,
                    verbose=False,
                )
                with self._load_lock:
                    if self._stop_event.is_set():
                        eng.close()
                        return
                    self._engine = eng
                    self.llm_display_name = short_model_label(eng.model_path)
                    self.llm_full_name = format_friendly_name(Path(eng.model_path).name)
                    self.llm_status = "ready"
                    self.llm_error = None
                print(
                    f"[Teacher Scribe] {self.llm_full_name} online "
                    f"(format={getattr(eng, '_prompt_format', 'unknown')}, personality={self.personality.name})."
                )
            except Exception as exc:
                with self._load_lock:
                    self.llm_status = "error"
                    self.llm_error = str(exc)
                print(f"[Teacher Scribe] {self.llm_display_name} unavailable ({exc}); using Cartridge Scribe fallback.")

        threading.Thread(target=_loader, daemon=True, name="chess-teacher-llm-loader").start()

    def set_llm_enabled(self, enabled: bool) -> bool:
        """Toggle Gemma 4 commentary ON/OFF, lazy-loading the model on first activation."""
        self.llm_enabled = bool(enabled)
        if not self.llm_enabled:
            if self._engine is not None:
                self.llm_status = "off"
            else:
                self.llm_status = "off"
            return False
        if self._engine is not None:
            self.llm_status = "ready"
        else:
            self.load_llm_async()
        return True

    def get_messages(self) -> list[TeacherMessage]:
        with self._lock:
            return list(self.messages)

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self.thinking_label = None
            self.messages = [
                TeacherMessage(
                    ply=0,
                    move_label="New Game",
                    text=self.WELCOME_TEXT,
                    source="Teacher Scribe",
                    mover_kind="system",
                )
            ]
        self._drain_queue()

    def on_undo(self, remaining_plies: int) -> None:
        with self._lock:
            self._generation += 1
            self.thinking_label = None
            self.messages = [m for m in self.messages if m.ply <= remaining_plies]
            if not self.messages:
                self.messages = [
                    TeacherMessage(
                        ply=0,
                        move_label="Teacher Ready",
                        text=self.WELCOME_TEXT,
                        source="Teacher Scribe",
                        mover_kind="system",
                    )
                ]
        self._drain_queue()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def enqueue_move(self, req: MoveExplainRequest) -> None:
        """Queue a played move for Teacher commentary without blocking the UI thread."""
        with self._lock:
            req.generation = self._generation
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(req)
        except queue.Full:
            pass

    def enqueue_question(self, req: UserQuestionRequest) -> None:
        """Append the user's question to chat immediately and queue a Teacher Q&A reply."""
        q_text = req.question.strip()
        if not q_text:
            return
        with self._lock:
            req.generation = self._generation
            lang_code = self.language.code
            if not req.recent_chat:
                req.recent_chat = [
                    (m.move_label, m.text) for m in self.messages[-6:] if m.mover_kind != "system"
                ]
            self.messages.append(
                TeacherMessage(
                    ply=req.ply,
                    move_label="You",
                    text=q_text,
                    source="Chat",
                    mover_kind="user_chat",
                    language_code=lang_code,
                )
            )
            if len(self.messages) > 60:
                self.messages = self.messages[-60:]
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(req)
        except queue.Full:
            pass

    def _analyze_position_for_qa(self, req: UserQuestionRequest) -> dict[str, Any]:
        """Gather full Cartridge + board telemetry for an interactive Q&A prompt."""
        board = ChessBoard.from_fen(req.current_fen)
        mat_vals = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
        w_mat = sum(mat_vals[p] for p in board.squares if p > 0 and p in mat_vals)
        b_mat = sum(mat_vals[-p] for p in board.squares if p < 0 and (-p) in mat_vals)
        mat_diff = w_mat - b_mat
        if mat_diff == 0:
            mat_str = "Equal material"
        elif mat_diff > 0:
            mat_str = f"White leads by +{mat_diff}"
        else:
            mat_str = f"Black leads by +{-mat_diff}"

        ctx: dict[str, Any] = {
            "piece_map": format_board_piece_map(board),
            "material_summary": mat_str,
            "in_check": board.in_check(),
            "castling": board.castling or "none",
            "win_prob": 0.5,
            "score_cp": 0,
            "white_eval_cp": 0,
            "phase": board.phase() if hasattr(board, "phase") else 12,
            "top_candidates": [],
            "active_concepts_scored": "none",
            "tactical_warnings": "none",
        }

        if hasattr(_EV, "analyze_position"):
            try:
                with CARTRIDGE_EVAL_LOCK:
                    res = _EV.analyze_position(board, top_k=5)
                bd = res.get("eval_breakdown") or {}
                wp = float(res.get("win_prob", 0.5))
                cp = int(res.get("score_cp", 0))
                ctx["win_prob"] = wp
                ctx["score_cp"] = cp
                ctx["white_eval_cp"] = cp if req.turn_side == 1 else -cp
                ctx["phase"] = int(bd.get("phase", ctx["phase"]))
                cands = res.get("candidates") or []
                ctx["top_candidates"] = [
                    (str(c.get("san", "")), float(c.get("win_prob", 0.5))) for c in cands[:5]
                ]
                pou_acts = dict(bd.get("pou_activations") or {})
                if pou_acts:
                    ranked = sorted(pou_acts.items(), key=lambda kv: float(kv[1]), reverse=True)[:8]
                    ctx["active_concepts_scored"] = ", ".join(
                        f"{POU_TEACHER_CONCEPTS.get(k, k.split('_', 1)[-1])} ({float(v):.2f})"
                        for k, v in ranked
                    )
                    alerts = [
                        f"{POU_TEACHER_CONCEPTS.get(k, k)} ({float(pou_acts[k]):.2f})"
                        for k in (
                            "P1_CheckmateDeliveryLock",
                            "P3_MateThreatAlarm",
                            "P5_HangingPieceBlunderAlert",
                            "P8_KnightForkPattern",
                            "P16_ExposedKingCrossfireAlert",
                            "P18_BackRankWeaknessSensor",
                            "P31_TacticalRefutationVeto",
                        )
                        if float(pou_acts.get(k, 0.0)) >= 0.45
                    ]
                    if alerts:
                        ctx["tactical_warnings"] = ", ".join(alerts)
            except Exception:
                pass
        return ctx

    def build_qa_messages(self, req: UserQuestionRequest, ctx: dict[str, Any]) -> tuple[str, str]:
        """Build system and user messages containing complete game, board, clock, and PoU context."""
        with self._lock:
            lang = self.language
        side_str = "White" if req.turn_side == 1 else "Black"
        human_str = "White" if req.human_color == 1 else "Black"
        clock_str = (
            "Unlimited (no clock)"
            if req.clock_unlimited
            else f"White {req.white_clock_str} | Black {req.black_clock_str} (TC: {req.time_control_label})"
        )
        cands_str = (
            ", ".join(f"{i}. {san} ({wp * 100.0:.1f}%)" for i, (san, wp) in enumerate(ctx["top_candidates"], start=1))
            or "none"
        )
        recent_str = (
            "\n".join(f"- {who}: {txt}" for who, txt in req.recent_chat[-4:])
            if req.recent_chat
            else "(no prior messages)"
        )
        phase_name = _phase_label(int(ctx.get("phase", 12)))

        system_inst = (
            f"You are {self.personality.name}, an insightful, interactive Chess Coach answering a student's question during a live game.\n"
            f"Answer clearly and directly in 2 to 5 plain-English sentences using the exact board pieces, move history, clock state, and LUMEN Cartridge evaluation provided.\n"
            f"Rules:\n"
            f"- Base all piece locations and move claims strictly on 'Board pieces' and 'Move history' — never invent pieces or squares.\n"
            f"- Reference relevant top candidate moves, Win%, active LUMEN concepts, or clock pressure when helpful to answer the question.\n"
            f"- Plain prose only: no markdown, no asterisks, no bullet lists, no raw probe codes like P13_."
        )
        if lang.code != "en":
            system_inst += (
                f"\nCRITICAL LANGUAGE REQUIREMENT: Write your entire answer strictly in {lang.english_name} ({lang.native_name}). "
                f"Keep standard chess algebraic notation (e4, Nf3, Qxe6+, O-O) unchanged."
            )

        user_body = (
            f"Game Mode: {req.game_mode} (Student plays {human_str}) | Status: {req.game_over_desc or f'{side_str} to move (Move {req.fullmove})'}\n"
            f"Clocks: {clock_str}\n"
            f"Phase & Material: {phase_name} | {ctx['material_summary']} | In Check: {'Yes' if ctx['in_check'] else 'No'} | Castling Rights: {ctx['castling']}\n"
            f"Last Move: {req.last_move_summary or 'Game start'}\n"
            f"Move History (SAN): {req.move_list_san or '(starting position)'}\n"
            f"Board Pieces: {ctx['piece_map']}\n"
            f"Current FEN: {req.current_fen}\n"
            f"Cartridge Eval ({side_str} to move): {ctx['win_prob'] * 100.0:.1f}% Win% (White eval: {ctx['white_eval_cp']:+d}cp)\n"
            f"Top Cartridge Moves Now: {cands_str}\n"
            f"Active LUMEN PoU Concepts (0-1): {ctx['active_concepts_scored']}\n"
            f"Tactical Alerts: {ctx['tactical_warnings']}\n"
            f"Recent Conversation:\n{recent_str}\n\n"
            f"Student Question: {req.question.strip()}\n"
            f"Coach Answer:"
        )
        if lang.code != "en":
            user_body += f"\nRespond strictly in {lang.english_name} ({lang.native_name})."
        return system_inst, user_body

    def _generate_qa_with_llm(self, req: UserQuestionRequest, ctx: dict[str, Any]) -> str | None:
        eng = self._engine
        if eng is None or getattr(eng, "llm", None) is None:
            return None
        system_inst, user_body = self.build_qa_messages(req, ctx)
        fmt = getattr(eng, "_prompt_format", "gemma4")
        llm_cfg = self.personality.llm
        qa_max_tokens = max(512 if self.enable_cot else 240, llm_cfg.max_tokens)

        with eng._lock:
            try:
                with eng._full_vocab_scope():
                    if fmt == "chatml_nothink" and not self.enable_cot:
                        full_prompt = (
                            f"<|im_start|>system\n{system_inst}<|im_end|>\n"
                            f"<|im_start|>user\n{user_body}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        )
                        stops = list(COMMON_STOP_STRINGS) + list(llm_cfg.stop)
                        out = eng.llm.create_completion(
                            full_prompt,
                            max_tokens=qa_max_tokens,
                            temperature=llm_cfg.temperature,
                            top_p=llm_cfg.top_p,
                            repeat_penalty=llm_cfg.repeat_penalty,
                            stop=stops,
                            echo=False,
                        )
                        raw = out["choices"][0]["text"] if out and out.get("choices") else ""
                    else:
                        call_kwargs: dict[str, Any] = {
                            "messages": [
                                {"role": "system", "content": system_inst},
                                {"role": "user", "content": user_body},
                            ],
                            "max_tokens": qa_max_tokens,
                            "temperature": llm_cfg.temperature,
                            "top_p": llm_cfg.top_p,
                            "repeat_penalty": llm_cfg.repeat_penalty,
                        }
                        if llm_cfg.stop:
                            call_kwargs["stop"] = list(llm_cfg.stop)
                        out = eng.llm.create_chat_completion(**call_kwargs)
                        msg_obj = out.get("choices", [{}])[0].get("message", {}) if isinstance(out, dict) else {}
                        raw = msg_obj.get("content", "") or ""
            finally:
                try:
                    eng.llm.reset()
                    eng.llm._ctx.kv_cache_clear()
                except Exception:
                    pass

        if _THINKING_PREFIX_RE.match(raw or "") and not self.enable_cot:
            return None
        # For CoT mode, if Thinking Process: appeared, drop up to last blank line if there's an answer after it
        if _THINKING_PREFIX_RE.match(raw or ""):
            parts = re.split(r"\n\s*\n", raw.strip())
            if len(parts) >= 2:
                raw = parts[-1]
            else:
                return None
        cleaned = sanitize_teacher_text(raw)
        return cleaned if len(cleaned) >= 12 else None

    @staticmethod
    def _synthesize_qa_fallback(req: UserQuestionRequest, ctx: dict[str, Any]) -> str:
        side = "White" if req.turn_side == 1 else "Black"
        cands = ctx.get("top_candidates") or []
        best_txt = f"Top engine choice for {side} is {cands[0][0]} ({cands[0][1] * 100.0:.1f}% win)." if cands else ""
        clock_note = "" if req.clock_unlimited else f" Clocks: White {req.white_clock_str}, Black {req.black_clock_str}."
        return (
            f"Right now it is {side} to move with an estimated {ctx['win_prob'] * 100.0:.1f}% win chance "
            f"({ctx['material_summary']}). {best_txt} Key themes: {ctx['active_concepts_scored']}.{clock_note}"
        ).strip()

    def _enrich_from_cartridge(self, req: MoveExplainRequest) -> None:
        """Populate Cartridge win%, candidate margins, and before/after PoUs for delta computation."""
        if not hasattr(_EV, "analyze_position"):
            return
        try:
            b_before = ChessBoard.from_fen(req.fen_before)
            b_after = ChessBoard.from_fen(req.fen_after)
            with CARTRIDGE_EVAL_LOCK:
                if req.best_alt_win_prob is None or not req.pou_before or req.win_prob is None:
                    res_before = _EV.analyze_position(b_before, top_k=256)
                    cands_b = res_before.get("candidates") or []
                    bd_before = res_before.get("eval_breakdown") or {}
                    if not req.pou_before:
                        req.pou_before = dict(bd_before.get("pou_activations") or {})
                    if req.num_legal_moves == 0:
                        req.num_legal_moves = int(res_before.get("nodes", len(cands_b)))
                    if cands_b:
                        if not req.top_candidates_raw:
                            req.top_candidates_raw = [
                                (str(c["san"]), float(c.get("win_prob", 0.5))) for c in cands_b[:3]
                            ]
                        req.best_alt_san = cands_b[0].get("san")
                        req.best_alt_win_prob = float(cands_b[0].get("win_prob", 0.5))
                        if len(cands_b) >= 2:
                            req.second_best_san = cands_b[1].get("san")
                            req.second_best_win_prob = float(cands_b[1].get("win_prob", 0.5))
                        for c in cands_b:
                            if c.get("uci") == req.uci:
                                req.win_prob = float(c.get("win_prob", 0.5))
                                req.score_cp = int(c.get("score_cp", 0))
                                break

                if not req.pou_activations or req.win_prob is None or req.opponent_best_reply is None:
                    res_after = _EV.analyze_position(b_after, top_k=1)
                    bd_after = res_after.get("eval_breakdown") or {}
                    if not req.pou_activations:
                        req.pou_activations = dict(bd_after.get("pou_activations") or {})
                    req.game_phase = int(bd_after.get("phase", req.game_phase))
                    opp_wp = float(res_after.get("win_prob", 0.5))
                    opp_cp = int(res_after.get("score_cp", 0))
                    if req.opponent_best_reply is None:
                        req.opponent_best_reply = res_after.get("best_move_san")
                        req.opponent_reply_win_prob = opp_wp
                    if req.win_prob is None:
                        req.win_prob = max(0.0, min(1.0, 1.0 - opp_wp))
                        req.score_cp = -opp_cp
                    if hasattr(_EV, "format_scribe_packet") and not req.scribe_packet:
                        req.scribe_packet = _EV.format_scribe_packet(res_after)
                    if self.on_eval_update is not None and req.mover_kind == "human":
                        white_cp = -opp_cp if req.mover_side == 1 else opp_cp
                        self.on_eval_update(int(white_cp))

            if req.material_balance_white is None:
                mat_vals = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
                w_mat = sum(mat_vals[p] for p in b_after.squares if p > 0 and p in mat_vals)
                b_mat = sum(mat_vals[-p] for p in b_after.squares if p < 0 and (-p) in mat_vals)
                req.material_balance_white = w_mat - b_mat
        except Exception:
            pass

    def set_language(self, spec: str) -> LanguageSpec:
        """Update the Teacher's output language in a thread-safe manner."""
        resolved = resolve_language(spec)
        with self._lock:
            self.language = resolved
        return resolved

    def _build_teacher_messages(self, req: MoveExplainRequest) -> tuple[str, str]:
        with self._lock:
            lang = self.language
        variables = build_template_variables(req, cfg=self.personality.grading, language=lang)
        sys_tmpl, usr_tmpl = self.personality.prompts_for(req.mover_kind)
        system_inst = render_prompt_template(sys_tmpl, variables)
        user_body = render_prompt_template(usr_tmpl, variables)
        if req.mover_kind == "bot" and "third person" not in system_inst.lower() and "never say 'you played'" not in system_inst.lower():
            system_inst += f"\nPERSPECTIVE RULE: {variables['pronoun_rule']}"
        if lang.code != "en":
            system_inst += (
                f"\nCRITICAL LANGUAGE REQUIREMENT: Write your entire response strictly in "
                f"{lang.english_name} ({lang.native_name}). Keep standard chess algebraic move notation "
                f"(such as e4, Nf3, Qxe6+, O-O) unchanged, and express all coaching explanations "
                f"naturally in {lang.english_name}."
            )
            user_body += f"\nRespond strictly in {lang.english_name} ({lang.native_name})."
        return system_inst, user_body

    def _generate_with_llm(self, req: MoveExplainRequest) -> str | None:
        eng = self._engine
        if eng is None or getattr(eng, "llm", None) is None:
            return None
        system_inst, user_body = self._build_teacher_messages(req)
        fmt = getattr(eng, "_prompt_format", "gemma4")
        llm_cfg = self.personality.llm

        with eng._lock:
            try:
                with eng._full_vocab_scope():
                    if fmt == "chatml_nothink":
                        full_prompt = (
                            f"<|im_start|>system\n{system_inst}<|im_end|>\n"
                            f"<|im_start|>user\n{user_body}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        )
                        stops = list(COMMON_STOP_STRINGS) + list(llm_cfg.stop)
                        if llm_cfg.max_tokens < 160:
                            stops.append("\n\n")
                        out = eng.llm.create_completion(
                            full_prompt,
                            max_tokens=llm_cfg.max_tokens,
                            temperature=llm_cfg.temperature,
                            top_p=llm_cfg.top_p,
                            repeat_penalty=llm_cfg.repeat_penalty,
                            stop=stops,
                            echo=False,
                        )
                        raw = out["choices"][0]["text"] if out and out.get("choices") else ""
                    else:
                        call_kwargs: dict[str, Any] = {
                            "messages": [
                                {"role": "system", "content": system_inst},
                                {"role": "user", "content": user_body},
                            ],
                            "max_tokens": llm_cfg.max_tokens,
                            "temperature": llm_cfg.temperature,
                            "top_p": llm_cfg.top_p,
                            "repeat_penalty": llm_cfg.repeat_penalty,
                        }
                        if llm_cfg.stop:
                            call_kwargs["stop"] = list(llm_cfg.stop)
                        out = eng.llm.create_chat_completion(**call_kwargs)
                        raw = (
                            out.get("choices", [{}])[0].get("message", {}).get("content", "")
                            if isinstance(out, dict)
                            else ""
                        )
            finally:
                try:
                    eng.llm.reset()
                    eng.llm._ctx.kv_cache_clear()
                except Exception:
                    pass

        if _THINKING_PREFIX_RE.match(raw or ""):
            return None
        cleaned = sanitize_teacher_text(raw)
        return cleaned if len(cleaned) >= 12 else None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                req = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if req is None:
                break

            with self._lock:
                if req.generation != self._generation:
                    continue
                if isinstance(req, UserQuestionRequest):
                    self.thinking_label = "your question"
                else:
                    move_tag = _format_move_tag(req.move_num, req.mover_side, req.san)
                    self.thinking_label = move_tag

            t0 = time.perf_counter()
            if isinstance(req, UserQuestionRequest):
                ctx = self._analyze_position_for_qa(req)
                with self._lock:
                    stale = req.generation != self._generation
                    active_lang_code = self.language.code
                if stale:
                    continue

                text: str | None = None
                source = "Cartridge Scribe"
                used_llm = False
                if self.llm_enabled and self.llm_status == "ready" and self._engine is not None:
                    try:
                        text = self._generate_qa_with_llm(req, ctx)
                        if text:
                            source = self.llm_display_name
                            used_llm = True
                    except Exception as exc:
                        print(f"[Teacher Scribe] {self.llm_display_name} Q&A fallback ({exc})")
                        text = None
                if not text:
                    text = self._synthesize_qa_fallback(req, ctx)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                msg = TeacherMessage(
                    ply=req.ply,
                    move_label=self.personality.name,
                    text=text,
                    source=source,
                    mover_kind="teacher_chat",
                    win_pct=float(ctx.get("win_prob", 0.5)) * 100.0,
                    latency_ms=elapsed_ms,
                    language_code=active_lang_code if used_llm else "en",
                )
            else:
                self._enrich_from_cartridge(req)
                grade, _reason, _swing, win_delta_pct, _drop_pct = grade_move(req, cfg=self.personality.grading)

                with self._lock:
                    stale = req.generation != self._generation
                    active_lang_code = self.language.code
                if stale:
                    continue

                text = None
                source = "Cartridge Scribe"
                used_llm = False
                if self.llm_enabled and self.llm_status == "ready" and self._engine is not None:
                    try:
                        text = self._generate_with_llm(req)
                        if text:
                            source = self.llm_display_name
                            used_llm = True
                    except Exception as exc:
                        print(f"[Teacher Scribe] {self.llm_display_name} generation fallback ({exc})")
                        text = None

                if not text:
                    text = synthesize_fallback_explanation(req, cfg=self.personality.grading)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                msg = TeacherMessage(
                    ply=req.ply,
                    move_label=f"{move_tag} ({req.mover_name})",
                    text=text,
                    source=source,
                    mover_kind=req.mover_kind,
                    win_pct=(req.win_prob * 100.0) if req.win_prob is not None else None,
                    latency_ms=elapsed_ms,
                    grade=grade,
                    win_delta=win_delta_pct,
                    language_code=active_lang_code if used_llm else "en",
                )

            with self._lock:
                if req.generation == self._generation:
                    self.messages.append(msg)
                    if len(self.messages) > 60:
                        self.messages = self.messages[-60:]
                self.thinking_label = None

    def shutdown(self) -> None:
        self._stop_event.set()
        self._drain_queue()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        with self._load_lock:
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception:
                    pass
                self._engine = None
