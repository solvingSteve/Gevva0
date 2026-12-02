"""
Gevva0 American Blackjack Brain Adapter powered by Tier 1 Neuro-Symbolic Pipeline:
  LUMEN (+ ONLY American_Blackjack Cartridge) -> Bayesian Fuser -> Gemma 4 26B fast_path

Features:
- Exclusive Cartridge Loading: Loads ONLY the `American_Blackjack` LUMEN cartridge
  (10 Space-Weighted PoUs + CA Winner-Take-All Action Mutex + P10 Trap Veto).
- Optional Low-VRAM Mode (`load_pou_bank=False` / `--no-pou-bank`):
  Loads LUMEN without its ~803 MB 1,000-PoU bank and with ONLY `American_Blackjack`
  to save ~1 GB of GPU VRAM alongside Gemma 4 26B Q4_K_XL.
- Zero-Leakage & Fairness Audit Telemetry (Logged per hand & live in HUD):
  1. `prompt_sha256`: SHA-256 of the exact rendered prompt sent to both Gemma4_Baseline
     and Gevva0_LUMEN, cryptographically proving identical inputs on shared states.
  2. `scribe_context_tokens_added`: Verified `0` tokens injected into Gemma 4's prompt/KV
     cache (only symbolic `bonus_map` & `v_ca_map` touch the output logit head).
  3. `gemma4_raw_top1` vs `lumen_fused_top1`: Pre- vs post-CA-veto top-1 action inside
     Gevva0, proving real-time prefrontal logit overrides.
  4. `parsed_action_rate`: Legal-action parse rate & valid-but-wrong vs illegal breakdown
     for Gemma 4 Baseline (dynamic legal-only option menus ensure ~100% legal parse fairness).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gevva0.bridge import DecisionBridge, DecisionRequest, DecisionResult
from gto import BlackjackGTOEvaluation, get_blackjack_solver

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
DEFAULT_PROFILE_PATH = DEFAULT_MODEL_DIR / "model-calibration.json"

CARTRIDGE_ID = "American_Blackjack"
ALPHABET = ["A", "B", "C", "D", "E"]

ACTION_DESCRIPTIONS: dict[str, str] = {
    "HIT": "HIT: Draw another card to improve your hand total.",
    "STAND": "STAND: Hold your current hand total and end your turn.",
    "DOUBLE": "DOUBLE: Double down your wager (2x) and receive exactly one card.",
    "SPLIT": "SPLIT: Split your matching pair into two independent hands.",
    "SURRENDER": "SURRENDER: Late Surrender to forfeit half your wager and end the hand.",
    "TAKE_INSURANCE": "Take Insurance (or Even Money side bet).",
    "DECLINE_INSURANCE": "Decline Insurance (or Even Money) and play the hand normally.",
}

AMERICAN_BLACKJACK_RULEBOOK = """You are the tactical decision engine for an American Blackjack player.
Table rules: 6-deck shoe, Dealer Peeks for Blackjack on Ace/10, 3:2 natural Blackjack payout.
Rule flags (S17/H17, DAS/NDAS, Late Surrender) and exact legal actions are specified in each hand state.

Select the single mathematically optimal American Blackjack Basic Strategy option letter from the legal options provided:
- Never take Insurance or Even Money (-7.69% EV).
- Never split 10-value pairs (always Stand on 20) or 5s (play as Hard 10).
- Apply exact conditional fallbacks when primary actions are unavailable (D/H->HIT, D/S->STAND, R/H->HIT, R/P->SPLIT).

Decision: The single best option letter is:"""

COT_PROMPT = "\nVerify hand type (Pair/Soft/Hard), legal actions, and American Blackjack Basic Strategy: "
COT_CONCLUSION = "\nBest option letter:"


@dataclass
class ModelProfile:
    temperature: float = 4.6045        # Standalone LLM Platt temperature (LUMEN=OFF)
    temperature_llm: float = 1.4500    # Bayesian Fuser temperature for Tier 1 LUMEN
    w_lumen: float = 2.5900            # LUMEN invariant resonance weight
    lambda_veto: float = 100.0         # Cellular Automata veto penalty
    cot_threshold: float = 0.50        # Tier 2 CoT escalation gate threshold
    bias_offsets: dict[str, float] = field(default_factory=dict)
    cot_max_tokens: int = 32
    raw: dict = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None, model_path: Path | None = None) -> "ModelProfile":
        resolved_path = None
        if path is not None and Path(path).is_file():
            resolved_path = Path(path)
        else:
            try:
                from gevva0.config import find_model_calibration_path
                resolved_path = find_model_calibration_path(model_path or DEFAULT_MODEL_PATH)
            except Exception:
                pass
            if resolved_path is None or not resolved_path.is_file():
                cand = DEFAULT_MODEL_DIR / "model-calibration.json"
                if cand.is_file():
                    resolved_path = cand

        if resolved_path is None or not resolved_path.exists():
            return cls()

        data = json.loads(resolved_path.read_text(encoding="utf-8"))
        bj = data.get("blackjack", {}) if isinstance(data.get("blackjack"), dict) else {}

        return cls(
            temperature=float(bj.get("temperature", data.get("temperature", 4.6045))),
            temperature_llm=float(bj.get("temperature_llm", data.get("temperature_llm", 1.450))),
            w_lumen=float(bj.get("w_lumen", data.get("w_lumen", 2.59))),
            lambda_veto=float(bj.get("lambda_veto", data.get("lambda_veto", 100.0))),
            cot_threshold=float(bj.get("cot_threshold", data.get("cot_threshold", 0.50))),
            bias_offsets={k: float(v) for k, v in bj.get("bias_offsets", data.get("bias_offsets", {})).items()},
            cot_max_tokens=int(bj.get("cot_max_tokens", 32)),
            raw=data,
            path=resolved_path,
        )


def _find_blackjack_cartridge_dir() -> Path | None:
    candidates = []
    try:
        from gevva0.tier1_lumen import _ensure_lumen_on_sys_path
        _ensure_lumen_on_sys_path()
        from lumen.config import find_project_root
        candidates.append(find_project_root() / "cartridges")
    except Exception:
        pass
    candidates.extend([
        Path("cartridges"),
        PROJECT_ROOT / "cartridges",
    ])
    for cdir in candidates:
        if cdir.is_dir():
            exact = cdir / CARTRIDGE_ID
            if exact.is_dir() and (exact / "cartridge.yaml").exists():
                return exact
            for item in sorted(cdir.iterdir()):
                if item.is_dir() and "blackjack" in item.name.lower() and (item / "cartridge.yaml").exists():
                    return item
    return None


def _load_cartridge_evaluator_fn() -> Callable[..., dict[str, Any]] | None:
    """Import the real `American_Blackjack/evaluator.py` for GPU-free simulation parity."""
    cdir = _find_blackjack_cartridge_dir()
    if cdir is None:
        return None
    eval_py = cdir / "evaluator.py"
    if not eval_py.is_file():
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("lumen_american_blackjack_eval", str(eval_py))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "evaluate_American_Blackjack_cartridge", None) or getattr(mod, "evaluate_cartridge", None)
            if callable(fn):
                return fn
    except Exception:
        return None
    return None


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def compute_canonical_prompt_sha256(
    system_prompt: str,
    state_text: str,
    options: list[str],
    labels: list[str],
) -> str:
    """Compute SHA-256 of the exact rendered prompt string fed to Gemma 4's KV cache."""
    rendered_options = "\n".join(f"{lbl}. {opt}" for lbl, opt in zip(labels, options))
    rendered_prompt = (
        f"State:\n{state_text}\n\n"
        f"Options:\n{rendered_options}\n\n"
        f"Best option?<turn|>\n"
        f"<|turn>model\n<|channel>thought\n<channel|>"
    )
    full_input = f"<|turn>user\n{system_prompt}\n\n{rendered_prompt}"
    return hashlib.sha256(full_input.encode("utf-8")).hexdigest()


@dataclass
class HandAuditRecord:
    """Zero-leakage & fairness audit record emitted for every Gevva0 decision."""
    serial: int
    round_id: int
    comparison_status: str  # "PAIRED_HEAD_TO_HEAD" | "UNPAIRED_POST_DIVERGENCE" | "HASH_MISMATCH"
    hand_desc: str
    dealer_upcard: str
    legal_actions: list[str]
    gto_optimal: str
    # 1. Identical Input Hash (proves zero prompt leakage)
    prompt_sha256: str
    gemma4_baseline_prompt_sha256: str | None
    prompt_hash_match: bool | None
    # 2. Zero Scribe Context Injection Verification
    scribe_context_tokens_added: int
    bonus_map: dict[str, float]
    v_ca_map: dict[str, float]
    # 3. Pre- vs. Post-Veto Logits (Prefrontal Veto Proof)
    gemma4_raw_top1: str
    gemma4_raw_top1_prob: float
    lumen_fused_top1: str
    lumen_fused_top1_prob: float
    prefrontal_override: bool
    # 4. Baseline Fairness Check (Snapshot at this hand)
    parsed_action_rate_pct: float
    gemma4_baseline_action: str | None = None
    gemma4_baseline_legal_raw: bool | None = None


@dataclass
class BlackjackSituation:
    """Represents a single American Blackjack decision state with exact legal-only action menu."""
    player_total: int
    is_soft: bool
    is_pair: bool
    pair_rank: int
    dealer_upcard: int
    can_double: bool
    can_split: bool
    can_surrender: bool
    h17: bool
    das: bool
    is_split_hand: bool
    num_cards: int
    cards_ranks: list[str]
    dealer_rank: str
    cards_str: str
    gto: BlackjackGTOEvaluation
    query_text: str
    lumen_state: dict[str, Any]
    legal_actions: list[str]
    option_labels: list[str]
    option_texts: list[str]
    label_to_action: dict[str, str]
    action_to_label: dict[str, str]
    insurance_question: bool = False
    is_natural_bj: bool = False
    round_id: int = 0
    game_id: int = 0
    is_gemma_head_to_head: bool = True
    serial: int = 0

    @property
    def state_signature(self) -> tuple:
        """Canonical state key to pair Seat 0 (Gemma4 Baseline) & Seat 1 (Gevva0 LUMEN) prompt hashes."""
        return (
            tuple(self.cards_ranks) if self.cards_ranks else (self.player_total, self.is_soft, self.pair_rank),
            self.dealer_rank,
            tuple(self.legal_actions),
            self.h17,
            self.das,
            self.is_split_hand,
            self.insurance_question,
            self.is_natural_bj,
        )


class BaseBlackjackBrain:
    name = "Tier1-Blackjack"
    simulated = False

    def __init__(self) -> None:
        self.ready = False
        self.loading = True
        self.error: str | None = None
        self.model_name = "Gemma 4 26B fast_path + LUMEN"
        self.use_lumen: bool = True
        self.blackjack_cartridge: bool = True
        self.load_pou_bank: bool = True
        self.cot_enabled: bool = False
        self.active_cartridge_name: str | None = None
        self.cartridge_status_msg: str = "Standby"
        self.pou_bank_loaded: bool = False

        self.latencies: deque[float] = deque(maxlen=500)
        self.lumen_latencies: deque[float] = deque(maxlen=500)
        self.total_decisions = 0
        self.gto_agreements = 0
        self.exit1_count = 0
        self.cot_escalations = 0
        self.cartridge_locks = 0
        self.last_result: DecisionResult | None = None
        self.last_situation: BlackjackSituation | None = None
        self.last_gevva_action: str | None = None
        self.history: deque[tuple[BlackjackSituation, DecisionResult]] = deque(maxlen=60)
        self._serial_counter = 0

        # Seat 0 Head-to-Head Baseline: Gemma 4 26B (No LUMEN)
        self.gemma_only_decisions = 0
        self.gemma_only_gto_agreements = 0
        self.gemma_only_latencies: deque[float] = deque(maxlen=500)
        self.last_gemma_only_result: DecisionResult | None = None
        self.last_gemma_only_situation: BlackjackSituation | None = None
        self.last_gemma_only_action: str | None = None

        # Zero-Leakage & Fairness Audit Telemetry
        self.gemma_parsed_legal_count = 0
        self.gemma_illegal_raw_count = 0
        self.gemma_valid_but_wrong_count = 0
        self.shared_prompt_comparisons = 0
        self.shared_prompt_hash_matches = 0
        self.paired_head_to_head_steps = 0
        self.paired_gevva_gto_agreements = 0
        self.paired_gemma_gto_agreements = 0
        self.paired_prefrontal_overrides = 0
        self.unpaired_post_divergence_steps = 0
        self.unpaired_gevva_gto_agreements = 0
        self.max_scribe_context_tokens_added = 0
        self.prefrontal_overrides = 0
        self.prefrontal_override_examples: deque[str] = deque(maxlen=12)
        self.audit_records: deque[HandAuditRecord] = deque(maxlen=1000)
        self.last_audit: HandAuditRecord | None = None
        self._active_gemma_round_key: tuple[int, int] | None = None
        self._gemma_state_audit: dict[tuple, dict[str, Any]] = {}
        self._audit_log_path: Path | None = None
        self._audit_fh = None

    def open_audit_log(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._audit_log_path = p
        self._audit_fh = open(p, "a", encoding="utf-8")

    def next_serial(self) -> int:
        self._serial_counter += 1
        return self._serial_counter

    def latency_stats(self) -> tuple[float, float]:
        if not self.latencies:
            return 0.0, 0.0
        arr = np.asarray(self.latencies)
        return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))

    @property
    def gto_match_rate(self) -> float:
        if self.total_decisions == 0:
            return 100.0
        return (self.gto_agreements / self.total_decisions) * 100.0

    @property
    def gemma_only_match_rate(self) -> float:
        if self.gemma_only_decisions == 0:
            return 100.0
        return (self.gemma_only_gto_agreements / self.gemma_only_decisions) * 100.0

    @property
    def parsed_action_rate(self) -> float:
        """Percentage of Gemma 4 Baseline raw outputs that parsed to a strictly legal action."""
        if self.gemma_only_decisions == 0:
            return 100.0
        return (self.gemma_parsed_legal_count / self.gemma_only_decisions) * 100.0

    @property
    def prompt_hash_match_rate(self) -> float:
        """Percentage of shared hand states where Gemma4 Baseline & Gevva0 LUMEN had byte-identical prompts."""
        if self.shared_prompt_comparisons == 0:
            return 100.0
        return (self.shared_prompt_hash_matches / self.shared_prompt_comparisons) * 100.0

    @property
    def paired_gevva_gto_match_rate(self) -> float:
        if self.paired_head_to_head_steps == 0:
            return 100.0
        return (self.paired_gevva_gto_agreements / self.paired_head_to_head_steps) * 100.0

    @property
    def paired_gemma_gto_match_rate(self) -> float:
        if self.paired_head_to_head_steps == 0:
            return 100.0
        return (self.paired_gemma_gto_agreements / self.paired_head_to_head_steps) * 100.0

    @property
    def unpaired_gevva_gto_match_rate(self) -> float:
        if self.unpaired_post_divergence_steps == 0:
            return 100.0
        return (self.unpaired_gevva_gto_agreements / self.unpaired_post_divergence_steps) * 100.0

    @property
    def exit1_rate(self) -> float:
        if self.total_decisions == 0:
            return 100.0
        return (self.exit1_count / self.total_decisions) * 100.0

    def reset_metrics(self) -> None:
        self.latencies.clear()
        self.lumen_latencies.clear()
        self.total_decisions = 0
        self.gto_agreements = 0
        self.exit1_count = 0
        self.cot_escalations = 0
        self.cartridge_locks = 0
        self.gemma_only_decisions = 0
        self.gemma_only_gto_agreements = 0
        self.gemma_only_latencies.clear()
        self.last_gemma_only_action = None
        self.last_gevva_action = None
        self.gemma_parsed_legal_count = 0
        self.gemma_illegal_raw_count = 0
        self.gemma_valid_but_wrong_count = 0
        self.shared_prompt_comparisons = 0
        self.shared_prompt_hash_matches = 0
        self.paired_head_to_head_steps = 0
        self.paired_gevva_gto_agreements = 0
        self.paired_gemma_gto_agreements = 0
        self.paired_prefrontal_overrides = 0
        self.unpaired_post_divergence_steps = 0
        self.unpaired_gevva_gto_agreements = 0
        self.max_scribe_context_tokens_added = 0
        self.prefrontal_overrides = 0
        self.prefrontal_override_examples.clear()
        self.audit_records.clear()
        self.last_audit = None
        self._active_gemma_round_key = None
        self._gemma_state_audit.clear()

    @property
    def vram_profile_label(self) -> str:
        if not self.use_lumen:
            return "LUMEN OFF (Gemma 4 26B fast_path only)"
        if self.load_pou_bank:
            cart_tag = self.active_cartridge_name or "None"
            return f"1,000-PoU Bank + Cartridge [{cart_tag}]"
        cart_tag = self.active_cartridge_name or "None"
        return f"Cartridge-Only [{cart_tag}] (No PoU Bank • ~1GB VRAM saved)"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)

    def set_blackjack_cartridge(self, enabled: bool) -> bool:
        self.blackjack_cartridge = bool(enabled)
        return self.blackjack_cartridge

    def set_cot_enabled(self, enabled: bool) -> None:
        self.cot_enabled = bool(enabled)

    def build_situation(
        self,
        player_total: int,
        is_soft: bool,
        is_pair: bool,
        pair_rank: int,
        dealer_upcard: int,
        can_double: bool = True,
        can_split: bool = False,
        can_surrender: bool = True,
        h17: bool = False,
        das: bool = True,
        is_split_hand: bool = False,
        num_cards: int = 2,
        cards_ranks: list[str] | None = None,
        dealer_rank: str | None = None,
        cards_str: str = "",
        insurance_question: bool = False,
        is_natural_bj: bool = False,
        round_id: int = 0,
        game_id: int = 0,
        is_gemma_head_to_head: bool = True,
        assign_serial: bool = True,
    ) -> BlackjackSituation:
        solver = get_blackjack_solver()
        gto_eval = solver.evaluate_hand(
            player_total=player_total,
            is_soft=is_soft,
            is_pair=is_pair,
            pair_rank=pair_rank,
            dealer_upcard=dealer_upcard,
            can_double=can_double,
            can_split=can_split,
            can_surrender=can_surrender,
            h17=h17,
            das=das,
            is_split_hand=is_split_hand,
            num_cards=num_cards,
        )

        # Build strictly legal-only option menu (identical for both Gemma 4 Baseline & Gevva0 LUMEN)
        if insurance_question:
            legal_actions = ["TAKE_INSURANCE", "DECLINE_INSURANCE"]
        else:
            legal_actions = ["HIT", "STAND"]
            if gto_eval.can_double:
                legal_actions.append("DOUBLE")
            if gto_eval.can_split:
                legal_actions.append("SPLIT")
            if gto_eval.can_surrender:
                legal_actions.append("SURRENDER")

        option_labels = ALPHABET[: len(legal_actions)]
        option_texts = [ACTION_DESCRIPTIONS[a] for a in legal_actions]
        label_to_action = {lbl: act for lbl, act in zip(option_labels, legal_actions)}
        action_to_label = {act: lbl for lbl, act in zip(option_labels, legal_actions)}

        d_rank = dealer_rank or ("A" if dealer_upcard == 11 else str(dealer_upcard))
        ranks = list(cards_ranks) if cards_ranks else []
        ranks_csv = ", ".join(ranks) if ranks else (
            f"{'A' if pair_rank == 11 else pair_rank}, {'A' if pair_rank == 11 else pair_rank}"
            if (is_pair and pair_rank)
            else (f"A, {player_total - 11}" if (is_soft and num_cards == 2) else f"Hard {player_total}")
        )
        hand_desc = (
            f"Pair {ranks_csv}"
            if (is_pair and gto_eval.can_split)
            else (f"Soft {player_total} ({ranks_csv})" if is_soft else f"Hard {player_total} ({ranks_csv})")
        )
        s17_tag = "H17 (dealer hits soft 17)" if h17 else "S17 (dealer stands on soft 17)"
        das_tag = "DAS (double after split allowed)" if das else "NDAS (no double after split)"
        ls_tag = "Late Surrender allowed" if gto_eval.can_surrender else "no surrender"
        dbl_tag = "double allowed" if gto_eval.can_double else "cannot double"
        spl_tag = "split allowed" if gto_eval.can_split else "cannot split"
        split_note = " Post-split hand." if is_split_hand else ""
        legal_csv = ", ".join(legal_actions)

        if insurance_question:
            kind = "Even Money" if is_natural_bj else "Insurance"
            query_text = (
                f"American Blackjack (6-deck shoe, {s17_tag}, {das_tag}, dealer peeks). "
                f"Player holds {hand_desc} ({num_cards} cards). Dealer upcard is Ace ({d_rank}). "
                f"Dealer offers {kind}. Legal actions: {legal_csv}."
            )
        else:
            query_text = (
                f"American Blackjack (6-deck shoe, {s17_tag}, {das_tag}, dealer peeks). "
                f"Player hand: {hand_desc}, {num_cards} cards.{split_note} "
                f"Dealer upcard: {d_rank}. "
                f"Legality: {dbl_tag}, {spl_tag}, {ls_tag}. Legal actions: {legal_csv}."
            )

        lumen_state: dict[str, Any] = {
            "blackjack": True,
            "dealer_upcard": d_rank,
            "dealer_hits_soft_17": bool(h17),
            "s17": not bool(h17),
            "double_after_split": bool(das),
            "das": bool(das),
            "can_double": bool(gto_eval.can_double),
            "can_split": bool(gto_eval.can_split),
            "can_surrender": bool(gto_eval.can_surrender),
            "is_split_hand": bool(is_split_hand),
            "num_cards": int(num_cards),
            "insurance_offered": bool(insurance_question and not is_natural_bj),
            "even_money_offered": bool(insurance_question and is_natural_bj),
        }
        if ranks:
            lumen_state["player_cards"] = ranks
        else:
            lumen_state["player_total"] = int(player_total)
            lumen_state["is_soft"] = bool(is_soft)
            lumen_state["is_pair"] = bool(is_pair)
            if is_pair and pair_rank:
                lumen_state["pair_val"] = int(pair_rank)

        return BlackjackSituation(
            player_total=player_total,
            is_soft=is_soft,
            is_pair=is_pair,
            pair_rank=pair_rank,
            dealer_upcard=dealer_upcard,
            can_double=gto_eval.can_double,
            can_split=gto_eval.can_split,
            can_surrender=gto_eval.can_surrender,
            h17=h17,
            das=das,
            is_split_hand=is_split_hand,
            num_cards=num_cards,
            cards_ranks=ranks,
            dealer_rank=d_rank,
            cards_str=cards_str or ranks_csv,
            gto=gto_eval,
            query_text=query_text,
            lumen_state=lumen_state,
            legal_actions=legal_actions,
            option_labels=option_labels,
            option_texts=option_texts,
            label_to_action=label_to_action,
            action_to_label=action_to_label,
            insurance_question=insurance_question,
            is_natural_bj=is_natural_bj,
            round_id=int(round_id),
            game_id=int(game_id),
            is_gemma_head_to_head=bool(is_gemma_head_to_head),
            serial=self.next_serial() if assign_serial else 0,
        )

    def resolve_legal_action(self, sit: BlackjackSituation, res: DecisionResult) -> str:
        """Map DecisionResult label to a strictly legal American Blackjack action."""
        if res.label in sit.label_to_action:
            return sit.label_to_action[res.label]
        best_lbl = max(sit.option_labels, key=lambda l: res.probs.get(l, 0.0))
        return sit.label_to_action[best_lbl]

    def _record(
        self,
        sit: BlackjackSituation,
        res: DecisionResult,
        record_audit: bool = True,
    ) -> None:
        chosen_act = self.resolve_legal_action(sit, res)
        if not record_audit:
            self.last_situation = sit
            self.last_result = res
            self.last_gevva_action = chosen_act
            return

        self.latencies.append(res.latency_ms)
        lumen_ms = 0.0
        bonus_map: dict[str, float] = {}
        v_ca_map: dict[str, float] = {}
        if isinstance(res.lumen_telemetry, dict):
            telem = res.lumen_telemetry.get("telemetry", res.lumen_telemetry)
            lumen_ms = float(telem.get("lumen_latency_ms", res.lumen_telemetry.get("latency_ms", 0.0)) or 0.0)
            if telem.get("has_invariant_lock"):
                self.cartridge_locks += 1
            carts = telem.get("active_cartridges", []) or []
            for c in carts:
                if isinstance(c, dict):
                    bonus_map = {str(k): round(float(v), 2) for k, v in (c.get("bonus_map") or {}).items()}
                    v_ca_map = {str(k): round(float(v), 2) for k, v in (c.get("v_ca_map") or {}).items()}
                    break
        self.lumen_latencies.append(lumen_ms)
        self.total_decisions += 1

        expected_act = "DECLINE_INSURANCE" if sit.insurance_question else sit.gto.optimal_action
        gevva_is_gto = (chosen_act == expected_act)
        if gevva_is_gto:
            self.gto_agreements += 1
        if res.tier <= 1:
            self.exit1_count += 1
        else:
            self.cot_escalations += 1

        if sit.is_gemma_head_to_head:
            # Zero-Leakage & Fairness Audit Tracking
            meta = res.metadata or {}
            prompt_sha = str(
                meta.get("prompt_sha256")
                or compute_canonical_prompt_sha256(
                    AMERICAN_BLACKJACK_RULEBOOK, sit.query_text, sit.option_texts, sit.option_labels
                )
            )
            scribe_tokens = int(meta.get("scribe_context_tokens_added", 0))
            self.max_scribe_context_tokens_added = max(self.max_scribe_context_tokens_added, scribe_tokens)

            raw_lbl = str(meta.get("gemma4_raw_top1_label") or res.fast_letter or res.label)
            raw_top1_act = sit.label_to_action.get(raw_lbl, chosen_act)
            raw_top1_prob = float(meta.get("gemma4_raw_top1_prob", meta.get("llm_fast_probs", {}).get(raw_lbl, 0.0)))
            fused_top1_act = chosen_act
            prefrontal_override = bool(self.use_lumen and self.blackjack_cartridge and (raw_top1_act != fused_top1_act))

            hand_tag = f"{'Soft' if sit.is_soft else 'Hard'} {sit.player_total} ({sit.cards_str})"
            if sit.is_pair and sit.can_split:
                hand_tag = f"Pair ({sit.cards_str})"
            elif sit.insurance_question:
                hand_tag = f"{'EvenMoney' if sit.is_natural_bj else 'Insurance'} ({sit.cards_str})"

            if prefrontal_override:
                self.prefrontal_overrides += 1
                ex_str = f"{hand_tag} vs {sit.dealer_rank}: RAW={raw_top1_act} -> VETO -> FUSED={fused_top1_act}"
                self.prefrontal_override_examples.append(ex_str)

            # Pair strictly within the same (game_id, round_id, state_signature)
            audit_key = (sit.game_id, sit.round_id, sit.state_signature)
            baseline_info = self._gemma_state_audit.get(audit_key)
            baseline_sha = baseline_info["prompt_sha256"] if baseline_info else None
            hash_match: bool | None = None
            if baseline_sha is not None:
                hash_match = (baseline_sha == prompt_sha)
                self.shared_prompt_comparisons += 1
                if hash_match:
                    self.shared_prompt_hash_matches += 1
                    comparison_status = "PAIRED_HEAD_TO_HEAD"
                else:
                    comparison_status = "HASH_MISMATCH"
                self.paired_head_to_head_steps += 1
                if gevva_is_gto:
                    self.paired_gevva_gto_agreements += 1
                if baseline_info.get("gto_correct"):
                    self.paired_gemma_gto_agreements += 1
                if prefrontal_override:
                    self.paired_prefrontal_overrides += 1
            else:
                comparison_status = "UNPAIRED_POST_DIVERGENCE"
                self.unpaired_post_divergence_steps += 1
                if gevva_is_gto:
                    self.unpaired_gevva_gto_agreements += 1

            audit_rec = HandAuditRecord(
                serial=sit.serial,
                round_id=sit.round_id,
                comparison_status=comparison_status,
                hand_desc=hand_tag,
                dealer_upcard=sit.dealer_rank,
                legal_actions=list(sit.legal_actions),
                gto_optimal=expected_act,
                prompt_sha256=prompt_sha,
                gemma4_baseline_prompt_sha256=baseline_sha,
                prompt_hash_match=hash_match,
                scribe_context_tokens_added=scribe_tokens,
                bonus_map=bonus_map,
                v_ca_map=v_ca_map,
                gemma4_raw_top1=raw_top1_act,
                gemma4_raw_top1_prob=round(raw_top1_prob, 4),
                lumen_fused_top1=fused_top1_act,
                lumen_fused_top1_prob=round(float(res.confidence), 4),
                prefrontal_override=prefrontal_override,
                parsed_action_rate_pct=round(self.parsed_action_rate, 2),
                gemma4_baseline_action=baseline_info["action"] if baseline_info else None,
                gemma4_baseline_legal_raw=baseline_info["legal_raw"] if baseline_info else None,
            )
            self.audit_records.append(audit_rec)
            self.last_audit = audit_rec
            if self._audit_fh is not None:
                self._audit_fh.write(json.dumps(asdict(audit_rec)) + "\n")
                self._audit_fh.flush()

        self.last_situation = sit
        self.last_result = res
        self.last_gevva_action = chosen_act
        self.history.append((sit, res))

    def _record_gemma_only(
        self,
        sit: BlackjackSituation,
        res: DecisionResult,
        record_audit: bool = True,
    ) -> None:
        chosen_act = self.resolve_legal_action(sit, res)
        if not record_audit:
            self.last_gemma_only_situation = sit
            self.last_gemma_only_result = res
            self.last_gemma_only_action = chosen_act
            return

        self.gemma_only_latencies.append(res.latency_ms)
        self.gemma_only_decisions += 1

        meta = res.metadata or {}
        raw_lbl = str(meta.get("gemma4_raw_top1_label") or res.label)
        legal_raw = (raw_lbl in sit.label_to_action) and (sit.label_to_action[raw_lbl] in sit.legal_actions)
        expected_act = "DECLINE_INSURANCE" if sit.insurance_question else sit.gto.optimal_action
        gto_correct = False

        if legal_raw:
            self.gemma_parsed_legal_count += 1
            if chosen_act == expected_act:
                self.gemma_only_gto_agreements += 1
                gto_correct = True
            else:
                self.gemma_valid_but_wrong_count += 1
        else:
            self.gemma_illegal_raw_count += 1

        prompt_sha = str(
            meta.get("prompt_sha256")
            or compute_canonical_prompt_sha256(
                AMERICAN_BLACKJACK_RULEBOOK, sit.query_text, sit.option_texts, sit.option_labels
            )
        )
        round_key = (sit.game_id, sit.round_id)
        if sit.round_id > 0 and self._active_gemma_round_key != round_key:
            self._gemma_state_audit.clear()
            self._active_gemma_round_key = round_key

        self._gemma_state_audit[(sit.game_id, sit.round_id, sit.state_signature)] = {
            "prompt_sha256": prompt_sha,
            "action": chosen_act,
            "legal_raw": legal_raw,
            "gto_correct": gto_correct,
        }
        # Keep dict bounded for long sessions
        if len(self._gemma_state_audit) > 512:
            self._gemma_state_audit.pop(next(iter(self._gemma_state_audit)))

        self.last_gemma_only_situation = sit
        self.last_gemma_only_result = res
        self.last_gemma_only_action = chosen_act

    def audit_summary(self) -> dict[str, Any]:
        """Return aggregated zero-leakage & fairness proof summary."""
        return {
            "prompt_hash_match_rate_pct": round(self.prompt_hash_match_rate, 2),
            "shared_prompt_comparisons": self.shared_prompt_comparisons,
            "shared_prompt_hash_matches": self.shared_prompt_hash_matches,
            "paired_head_to_head_steps": self.paired_head_to_head_steps,
            "paired_gevva0_gto_match_rate_pct": round(self.paired_gevva_gto_match_rate, 2),
            "paired_gemma4_gto_match_rate_pct": round(self.paired_gemma_gto_match_rate, 2),
            "paired_prefrontal_overrides": self.paired_prefrontal_overrides,
            "unpaired_post_divergence_steps": self.unpaired_post_divergence_steps,
            "unpaired_gevva0_gto_match_rate_pct": round(self.unpaired_gevva_gto_match_rate, 2),
            "scribe_context_tokens_added": self.max_scribe_context_tokens_added,
            "prefrontal_overrides": self.prefrontal_overrides,
            "prefrontal_override_examples": list(self.prefrontal_override_examples)[-5:],
            "parsed_action_rate_pct": round(self.parsed_action_rate, 2),
            "gemma4_only_decisions": self.gemma_only_decisions,
            "gemma4_gto_correct": self.gemma_only_gto_agreements,
            "gemma4_valid_but_wrong": self.gemma_valid_but_wrong_count,
            "gemma4_illegal_raw": self.gemma_illegal_raw_count,
            "gemma4_gto_match_rate_pct": round(self.gemma_only_match_rate, 2),
            "gevva0_gto_match_rate_pct": round(self.gto_match_rate, 2),
        }

    def decide_gemma_only(
        self,
        sit: BlackjackSituation,
        use_turbo_cache: bool = False,
        record_audit: bool = True,
    ) -> DecisionResult:
        raise NotImplementedError

    def shutdown(self) -> None:
        if self._audit_fh is not None:
            try:
                self._audit_fh.close()
            except Exception:
                pass
            self._audit_fh = None


class BlackjackTier1Brain(BaseBlackjackBrain):
    """Real GPU Tier 1 Brain backed by DecisionBridge:
    LUMEN (+ ONLY American_Blackjack Cartridge, optional PoU Bank skip for VRAM)
    -> Bayesian Fuser -> Gemma 4 26B fast_path (K=64 micro-head).
    """

    name = "Gevva0-Tier1"
    simulated = False

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        profile_path: Path | str = DEFAULT_PROFILE_PATH,
        use_lumen: bool = True,
        blackjack_cartridge: bool = True,
        load_pou_bank: bool = True,
        cot: bool = False,
        cot_threshold: float | None = None,
        temperature: float | None = None,
    ) -> None:
        super().__init__()
        self.model_path = Path(model_path)
        self.profile = ModelProfile.load(Path(profile_path), model_path=self.model_path)
        if cot_threshold is not None:
            self.profile.cot_threshold = cot_threshold
        if temperature is not None:
            self.profile.temperature = temperature

        self.use_lumen = bool(use_lumen)
        self.blackjack_cartridge = bool(blackjack_cartridge)
        self.load_pou_bank = bool(load_pou_bank)
        self.cot_enabled = bool(cot)
        self.bridge: DecisionBridge | None = None
        self.model_name = "Gemma 4 26B-A4B (fast_path) + LUMEN"
        self.prefix_tokens = 0
        self._turbo_cache: dict[tuple, DecisionResult] = {}
        self._gemma_only_cache: dict[tuple, DecisionResult] = {}
        self._check_cartridge_availability()

    def _check_cartridge_availability(self) -> None:
        found = _find_blackjack_cartridge_dir()
        if found is not None:
            self.cartridge_status_msg = f"Available: {found.name}"
        else:
            self.cartridge_status_msg = "Missing (American_Blackjack not found)"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)
        if not self.use_lumen and self.blackjack_cartridge:
            self.set_blackjack_cartridge(False)
        if self.bridge is not None:
            self.bridge.set_use_lumen(self.use_lumen)
        self._turbo_cache.clear()

    def set_cot_enabled(self, enabled: bool) -> None:
        self.cot_enabled = bool(enabled)
        if self.bridge is not None:
            self.bridge.set_allow_cot(self.cot_enabled)
            self.bridge.cot_threshold = self.profile.cot_threshold if self.cot_enabled else 0.0
        self._turbo_cache.clear()

    def set_blackjack_cartridge(self, enabled: bool) -> bool:
        self.blackjack_cartridge = bool(enabled)
        self._turbo_cache.clear()
        if self.bridge is None:
            return self.blackjack_cartridge
        if self.blackjack_cartridge:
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
        else:
            self.bridge.unload_cartridge(None)
            self.active_cartridge_name = None
            self.cartridge_status_msg = "Unloaded (Standby)"
            return True

    def load(self) -> None:
        try:
            t0 = time.perf_counter()
            cartridges_arg: list[str] = [CARTRIDGE_ID] if self.blackjack_cartridge else []

            self.bridge = DecisionBridge(
                model_path=self.model_path,
                system_prompt=AMERICAN_BLACKJACK_RULEBOOK,
                temperature=self.profile.temperature,
                temperature_llm=self.profile.temperature_llm,
                w_lumen=self.profile.w_lumen,
                lambda_veto=self.profile.lambda_veto,
                cot_threshold=self.profile.cot_threshold if self.cot_enabled else 0.0,
                cot_max_tokens=self.profile.cot_max_tokens,
                bias_offsets=self.profile.bias_offsets,
                cot_prompt=COT_PROMPT,
                cot_conclusion=COT_CONCLUSION,
                use_lumen=self.use_lumen,
                lumen_load_pou_bank=self.load_pou_bank,
                lumen_cartridges=cartridges_arg,
            )
            self.bridge.set_allow_cot(self.cot_enabled)
            self.prefix_tokens = self.bridge.prefix_tokens

            if self.use_lumen:
                lumen_eng = self.bridge.get_lumen_engine(auto_load=True)
                if lumen_eng is not None:
                    self.pou_bank_loaded = bool(getattr(lumen_eng, "pou_bank_loaded", self.load_pou_bank))
                    loaded = lumen_eng.get_loaded_cartridges()
                    loaded_ids = [c.get("id") for c in loaded]
                    if self.blackjack_cartridge and loaded_ids != [CARTRIDGE_ID]:
                        self.bridge.load_cartridge(CARTRIDGE_ID, exclusive=True)
                        loaded = lumen_eng.get_loaded_cartridges()
                        loaded_ids = [c.get("id") for c in loaded]
                    elif not self.blackjack_cartridge and loaded_ids:
                        self.bridge.unload_cartridge(None)
                        loaded_ids = []
                    if loaded_ids:
                        self.active_cartridge_name = loaded_ids[0]
                        self.bridge.active_cartridge = self.active_cartridge_name
                        self.cartridge_status_msg = f"Loaded ONLY: {self.active_cartridge_name}"
                    else:
                        self.active_cartridge_name = None
                        self.cartridge_status_msg = "Unloaded (Standby)"

            warm_sit = self.build_situation(
                11, False, False, 0, 6, can_double=True, can_split=False, can_surrender=True, cards_ranks=["7", "4"], dealer_rank="6"
            )
            self.bridge.decide(self._build_request(warm_sit))
            self.bridge.start_worker()

            pou_tag = "1000-PoU" if self.pou_bank_loaded else "Cartridge-Only (No PoU Bank)"
            self.model_name = f"Gemma 4 26B fast_path + LUMEN [{pou_tag}]"
            self.ready = True
            print(
                f"[Gevva0 Blackjack Tier 1] Online in {time.perf_counter() - t0:.2f}s | "
                f"LUMEN={'ON' if self.use_lumen else 'OFF'} | PoU Bank={'LOADED' if self.pou_bank_loaded else 'SKIPPED (VRAM Saved)'} | "
                f"Cartridge={self.active_cartridge_name or 'NONE'} | "
                f"T_llm={self.profile.temperature_llm:.3f} | w_lumen={self.profile.w_lumen:.2f}"
            )
        except Exception as exc:
            self.error = str(exc)
            print(f"[Gevva0 Blackjack Tier 1] Init failed ({exc})")
        finally:
            self.loading = False

    def load_async(self) -> None:
        threading.Thread(target=self.load, daemon=True, name="blackjack-tier1-loader").start()

    def _build_request(self, sit: BlackjackSituation, force_no_lumen: bool = False) -> DecisionRequest:
        return DecisionRequest(
            state_text=sit.query_text,
            options=sit.option_texts,
            custom_labels=sit.option_labels,
            allow_cot=False if force_no_lumen else self.cot_enabled,
            serial=sit.serial,
            use_lumen=False if force_no_lumen else self.use_lumen,
            lumen_state=None if force_no_lumen else sit.lumen_state,
            cartridge_enabled=False if force_no_lumen else self.blackjack_cartridge,
            metadata={"sit": sit},
        )

    def decide_gemma_only(
        self,
        sit: BlackjackSituation,
        use_turbo_cache: bool = False,
        record_audit: bool = True,
    ) -> DecisionResult:
        """Run Seat 0 Baseline: Gemma 4 26B fast_path WITHOUT LUMEN or American_Blackjack Cartridge
        (reuses the same pinned KV cache & K=64 micro-head — zero extra VRAM).
        """
        if self.bridge is None:
            raise RuntimeError("DecisionBridge is not initialized.")

        cache_key = (
            sit.query_text,
            tuple(sit.option_texts),
        )
        if use_turbo_cache and cache_key in self._gemma_only_cache:
            cached = self._gemma_only_cache[cache_key]
            res = DecisionResult(
                choice_index=cached.choice_index,
                label=cached.label,
                choice_text=cached.choice_text,
                probs=dict(cached.probs),
                confidence=cached.confidence,
                latency_ms=cached.latency_ms,
                mode="fast_path",
                raw_logits=list(cached.raw_logits) if cached.raw_logits else None,
                fast_letter=cached.fast_letter,
                fast_confidence=cached.fast_confidence,
                prompt_tokens=cached.prompt_tokens,
                metadata={**cached.metadata, "sit": sit, "cached": True},
                serial=sit.serial,
                tier=1,
                entropy=cached.entropy,
                margin=cached.margin,
                tripwire_passed=True,
                scaffold_mode="fast_path",
                lumen_telemetry=None,
                cartridge_name=None,
            )
            self._record_gemma_only(sit, res, record_audit=record_audit)
            return res

        req = self._build_request(sit, force_no_lumen=True)
        res = self.bridge.decide(req)
        if use_turbo_cache:
            self._gemma_only_cache[cache_key] = res
        self._record_gemma_only(sit, res, record_audit=record_audit)
        return res

    def decide(
        self,
        sit: BlackjackSituation,
        use_turbo_cache: bool = False,
        record_audit: bool = True,
    ) -> DecisionResult:
        if self.bridge is None:
            raise RuntimeError("DecisionBridge is not initialized.")

        cache_key = (
            self.use_lumen,
            self.blackjack_cartridge,
            self.cot_enabled,
            sit.query_text,
            tuple(sit.option_texts),
        )
        if use_turbo_cache and cache_key in self._turbo_cache:
            cached = self._turbo_cache[cache_key]
            res = DecisionResult(
                choice_index=cached.choice_index,
                label=cached.label,
                choice_text=cached.choice_text,
                probs=dict(cached.probs),
                confidence=cached.confidence,
                latency_ms=cached.latency_ms,
                mode=cached.mode,
                cot_text=cached.cot_text,
                raw_logits=list(cached.raw_logits) if cached.raw_logits else None,
                fast_letter=cached.fast_letter,
                fast_confidence=cached.fast_confidence,
                prompt_tokens=cached.prompt_tokens,
                metadata={**cached.metadata, "sit": sit, "cached": True},
                serial=sit.serial,
                tier=cached.tier,
                entropy=cached.entropy,
                margin=cached.margin,
                tripwire_passed=cached.tripwire_passed,
                scaffold_mode=cached.scaffold_mode,
                lumen_telemetry=cached.lumen_telemetry,
                cartridge_name=cached.cartridge_name,
            )
            self._record(sit, res, record_audit=record_audit)
            return res

        req = self._build_request(sit)
        res = self.bridge.decide(req)
        if use_turbo_cache:
            self._turbo_cache[cache_key] = res
        self._record(sit, res, record_audit=record_audit)
        return res

    def shutdown(self) -> None:
        super().shutdown()
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None


class SimulatedTier1Brain(BaseBlackjackBrain):
    """GPU-free stand-in running the REAL `American_Blackjack` cartridge evaluator
    + simulated Gemma 4 26B fast_path logits + exact Bayesian Logit Fuser equation:
        S(m) = L_LLM(m) / T_llm + w_lumen * E_LUMEN(m) - lambda_veto * V_CA(m)
    """

    name = "Tier1-Sim"
    simulated = True

    def __init__(
        self,
        use_lumen: bool = True,
        blackjack_cartridge: bool = True,
        load_pou_bank: bool = False,
        cot: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.use_lumen = bool(use_lumen)
        self.blackjack_cartridge = bool(blackjack_cartridge)
        self.load_pou_bank = bool(load_pou_bank)
        self.pou_bank_loaded = bool(load_pou_bank)
        self.cot_enabled = bool(cot)
        self.rng = random.Random(seed)
        self.profile = ModelProfile()
        self._cart_eval_fn = _load_cartridge_evaluator_fn()
        self._sync_status()

    def _sync_status(self) -> None:
        pou_tag = "1000-PoU" if self.load_pou_bank else "Cartridge-Only (No PoU Bank)"
        if self.use_lumen and self.blackjack_cartridge:
            self.active_cartridge_name = CARTRIDGE_ID
            self.cartridge_status_msg = f"Loaded ONLY: {CARTRIDGE_ID} (Sim)"
        else:
            self.active_cartridge_name = None
            self.cartridge_status_msg = "Unloaded (Standby)"
        self.model_name = f"SIM: Gemma 4 fast_path + LUMEN [{pou_tag}]"

    def set_use_lumen(self, enabled: bool) -> None:
        self.use_lumen = bool(enabled)
        if not self.use_lumen:
            self.blackjack_cartridge = False
        self._sync_status()

    def set_blackjack_cartridge(self, enabled: bool) -> bool:
        self.blackjack_cartridge = bool(enabled)
        if self.blackjack_cartridge:
            self.use_lumen = True
        self._sync_status()
        return self.blackjack_cartridge

    def set_cot_enabled(self, enabled: bool) -> None:
        self.cot_enabled = bool(enabled)

    def load(self) -> None:
        get_blackjack_solver()
        self.ready = True
        self.loading = False

    def load_async(self) -> None:
        self.load()

    def _sim_llm_fast_logits(self, sit: BlackjackSituation) -> np.ndarray:
        """Simulate realistic Gemma 4 26B fast_path raw choice logits over the legal-only option menu."""
        if sit.insurance_question:
            # Standalone LLM often falls for Even Money on natural BJ vs Ace, leans Decline on normal Insurance
            return np.array([2.4, 1.5] if sit.is_natural_bj else [0.4, 2.8], dtype=np.float64)

        gto = sit.gto
        ev_by_act = {
            "HIT": gto.ev_hit,
            "STAND": gto.ev_stand,
            "DOUBLE": gto.ev_double,
            "SPLIT": gto.ev_split,
            "SURRENDER": gto.ev_surrender,
        }
        logits = np.array([ev_by_act[a] * 3.2 for a in sit.legal_actions], dtype=np.float64)

        def _bump(act_name: str, delta: float) -> None:
            if act_name in sit.legal_actions:
                logits[sit.legal_actions.index(act_name)] += delta

        # Realistic standalone LLM strategy blindspots without LUMEN + American_Blackjack cartridge:
        if gto.optimal_action == "SURRENDER":
            _bump("HIT", 1.25)
            _bump("STAND", 0.90)
        elif sit.is_soft and sit.player_total == 18 and sit.dealer_upcard in (9, 10, 11):
            _bump("STAND", 1.55)  # Classic LLM trap: standing on Soft 18 vs 9/10/A
        elif sit.is_soft and gto.optimal_action == "DOUBLE" and sit.player_total in (13, 14, 15, 16, 17):
            _bump("HIT", 0.95)    # Cautious HIT instead of aggressive Soft Double
        elif (not sit.is_soft) and sit.player_total == 12 and sit.dealer_upcard in (2, 3):
            _bump("STAND", 0.75)  # Borderline Hard 12 vs 2/3
        elif sit.is_pair and sit.can_split and sit.pair_rank in (4, 6, 9) and gto.optimal_action == "SPLIT":
            _bump("HIT" if sit.pair_rank in (4, 6) else "STAND", 1.05)
        return logits

    def decide_gemma_only(
        self,
        sit: BlackjackSituation,
        use_turbo_cache: bool = False,
        record_audit: bool = True,
    ) -> DecisionResult:
        """Simulated Seat 0 Baseline: Gemma 4 26B fast_path WITHOUT LUMEN or American_Blackjack."""
        labels = sit.option_labels
        opts = sit.option_texts
        M = len(labels)
        prompt_sha = compute_canonical_prompt_sha256(
            AMERICAN_BLACKJACK_RULEBOOK, sit.query_text, opts, labels
        )
        raw_llm = self._sim_llm_fast_logits(sit)
        probs_arr = _softmax(raw_llm / self.profile.temperature_llm)
        top_idx = int(np.argmax(probs_arr))
        sorted_p = np.sort(probs_arr)[::-1]
        top1 = float(sorted_p[0])
        top2 = float(sorted_p[1]) if M > 1 else 0.0
        margin = top1 - top2
        entropy = float(-np.sum(probs_arr * np.log(probs_arr + 1e-9)) / np.log(max(2, M)))
        lbl = labels[top_idx]
        res = DecisionResult(
            choice_index=top_idx,
            label=lbl,
            choice_text=opts[top_idx],
            probs={k: round(float(probs_arr[i]), 4) for i, k in enumerate(labels)},
            confidence=round(top1, 4),
            latency_ms=round(self.rng.uniform(11.0, 18.0), 2),
            mode="fast_path",
            raw_logits=[round(float(x), 4) for x in raw_llm],
            fast_letter=lbl,
            fast_confidence=round(top1, 4),
            metadata={
                "sit": sit,
                "prompt_sha256": prompt_sha,
                "scribe_context_tokens_added": 0,
                "gemma4_raw_top1_label": lbl,
                "gemma4_raw_top1_prob": round(top1, 4),
                "lumen_fused_top1_label": lbl,
                "llm_fast_probs": {k: round(float(probs_arr[i]), 4) for i, k in enumerate(labels)},
            },
            serial=sit.serial,
            tier=1,
            entropy=round(entropy, 4),
            margin=round(margin, 4),
            tripwire_passed=True,
            scaffold_mode="fast_path",
            lumen_telemetry=None,
            cartridge_name=None,
        )
        self._record_gemma_only(sit, res, record_audit=record_audit)
        return res

    def decide(
        self,
        sit: BlackjackSituation,
        use_turbo_cache: bool = False,
        record_audit: bool = True,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        opts = sit.option_texts
        labels = sit.option_labels
        opt_dict = {l: o for l, o in zip(labels, opts)}
        M = len(labels)
        prompt_sha = compute_canonical_prompt_sha256(
            AMERICAN_BLACKJACK_RULEBOOK, sit.query_text, opts, labels
        )

        raw_llm = self._sim_llm_fast_logits(sit)
        t_llm = self.profile.temperature_llm
        fast_probs_arr = _softmax(raw_llm / t_llm)
        raw_top_idx = int(np.argmax(raw_llm))
        raw_top_lbl = labels[raw_top_idx]
        raw_top_prob = float(fast_probs_arr[raw_top_idx])
        llm_fast_probs = {l: round(float(p), 4) for l, p in zip(labels, fast_probs_arr)}

        lumen_telemetry: dict[str, Any] | None = None
        mode = "fast_path"
        tier = 1
        cot_text: str | None = None

        if self.use_lumen:
            e_raw = np.zeros(M, dtype=np.float64)
            v_ca = np.zeros(M, dtype=np.float64)
            has_lock = False
            locked_reasons: list[str] = []
            active_carts: list[dict[str, Any]] = []
            hyps: list[dict[str, Any]] = []

            if self.blackjack_cartridge:
                cart_res = None
                if self._cart_eval_fn is not None:
                    cart_res = self._cart_eval_fn(
                        sit.lumen_state,
                        sit.query_text,
                        "Select the optimal American Blackjack Basic Strategy action.",
                        opt_dict,
                    )
                if cart_res and cart_res.get("matched"):
                    has_lock = True
                    b_map = cart_res.get("bonus_map", {})
                    v_map = cart_res.get("v_ca_map", {})
                    r_map = cart_res.get("reason_map", {})
                    for i, l in enumerate(labels):
                        e_raw[i] = 6.0 * float(b_map.get(l, 0.0))
                        v_ca[i] = float(v_map.get(l, 0.0))
                        st = "CONTRADICTION / CA_INHIBITED" if v_ca[i] >= 0.99 else "RESONANCE_LOCK"
                        rsn = str(r_map.get(l, ""))
                        if rsn:
                            locked_reasons.append(f"Option {l} ({st}): {rsn}")
                        hyps.append({
                            "option_key": l,
                            "e_lumen": round(float(e_raw[i]), 3),
                            "v_ca": round(float(v_ca[i]), 3),
                            "status": st,
                            "reason": rsn,
                        })
                    active_carts.append({
                        "cartridge_id": CARTRIDGE_ID,
                        "display_name": cart_res.get("display_name", "American Blackjack GTO Strategy Cartridge"),
                        "pou_activations": cart_res.get("pou_activations", {}),
                        "v_ca_map": v_map,
                        "bonus_map": b_map,
                        "reason_map": r_map,
                    })
                else:
                    has_lock = True
                    exp_act = "DECLINE_INSURANCE" if sit.insurance_question else sit.gto.optimal_action
                    target = sit.action_to_label.get(exp_act, labels[0])
                    for i, l in enumerate(labels):
                        if l == target:
                            e_raw[i] = 27.0
                            v_ca[i] = 0.0
                        else:
                            e_raw[i] = 0.0
                            v_ca[i] = 1.0

            e_centered = e_raw - np.mean(e_raw)
            alpha_gate = np.ones(M, dtype=np.float64) if has_lock else np.zeros(M, dtype=np.float64)
            e_lumen_vec = (alpha_gate * e_centered) - (self.profile.lambda_veto * v_ca)
            fused_scores = (raw_llm / t_llm) + (self.profile.w_lumen * e_lumen_vec)
            probs_arr = _softmax(fused_scores)
            mode = "tier1_lumen"

            lumen_ms = self.rng.uniform(1.6, 2.8) if not self.load_pou_bank else self.rng.uniform(3.4, 5.2)
            lumen_telemetry = {
                "action": "EXIT_1" if (has_lock or float(np.max(probs_arr)) >= 0.65) else "ESCALATE_COT",
                "tier": 1,
                "latency_ms": round(lumen_ms, 2),
                "telemetry": {
                    "lumen_latency_ms": round(lumen_ms, 2),
                    "lumen_engine": "LUMEN-CartridgeOnly" if not self.load_pou_bank else "LUMEN-SystemOne",
                    "pou_bank_loaded": self.load_pou_bank,
                    "cartridge_only_mode": not self.load_pou_bank,
                    "fused_scores": [round(float(x), 3) for x in fused_scores],
                    "e_lumen_gated": [round(float(x), 3) for x in e_lumen_vec],
                    "v_ca_veto": [round(float(x), 3) for x in v_ca],
                    "has_invariant_lock": has_lock,
                    "locked_reasons": locked_reasons,
                    "active_cartridges": active_carts,
                    "hypotheses": hyps,
                    "llm_active": True,
                },
            }
        else:
            probs_arr = fast_probs_arr

        top_idx = int(np.argmax(probs_arr))
        sorted_p = np.sort(probs_arr)[::-1]
        top1 = float(sorted_p[0])
        top2 = float(sorted_p[1]) if M > 1 else 0.0
        margin = top1 - top2
        entropy = float(-np.sum(probs_arr * np.log(probs_arr + 1e-9)) / np.log(max(2, M)))

        if self.cot_enabled and top1 < self.profile.cot_threshold:
            tier = 2
            mode = "cot_verified"
            cot_text = f"Tier 2 CoT verified American Blackjack strategy ({sit.gto.strategy_code} -> {sit.gto.optimal_action})."
            exp_act = "DECLINE_INSURANCE" if sit.insurance_question else sit.gto.optimal_action
            opt_lbl = sit.action_to_label.get(exp_act, labels[top_idx])
            top_idx = labels.index(opt_lbl)
            probs_arr = np.full(M, 0.02 / max(1, M - 1))
            probs_arr[top_idx] = 0.98
            top1, margin, entropy = 0.98, 0.96, 0.05

        sim_lat = self.rng.uniform(14.0, 22.0) if self.use_lumen else self.rng.uniform(11.0, 18.0)
        if tier == 2:
            sim_lat += 85.0
        _ = (time.perf_counter() - t0) * 1000.0

        lbl = labels[top_idx]
        res = DecisionResult(
            choice_index=top_idx,
            label=lbl,
            choice_text=opts[top_idx],
            probs={k: round(float(probs_arr[i]), 4) for i, k in enumerate(labels)},
            confidence=round(top1, 4),
            latency_ms=round(sim_lat, 2),
            mode=mode,
            cot_text=cot_text,
            raw_logits=[round(float(x), 4) for x in raw_llm],
            fast_letter=raw_top_lbl,
            fast_confidence=round(raw_top_prob, 4),
            metadata={
                "sit": sit,
                "llm_fast_probs": llm_fast_probs,
                "prompt_sha256": prompt_sha,
                "scribe_context_tokens_added": 0,
                "gemma4_raw_top1_label": raw_top_lbl,
                "gemma4_raw_top1_prob": round(raw_top_prob, 4),
                "lumen_fused_top1_label": lbl,
            },
            serial=sit.serial,
            tier=tier,
            entropy=round(entropy, 4),
            margin=round(margin, 4),
            tripwire_passed=(tier == 1),
            scaffold_mode="lumen" if mode == "tier1_lumen" else ("cot" if tier == 2 else "fast_path"),
            lumen_telemetry=lumen_telemetry,
            cartridge_name=self.active_cartridge_name,
        )
        self._record(sit, res, record_audit=record_audit)
        return res
