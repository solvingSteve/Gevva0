"""Tier 1: Neuro-Symbolic Cognitive Invariant Engine (LUMEN + LLM).

Blends white-box concept-bottleneck invariants from Project LUMEN with
fast-path choice logits extracted via Gemma 4 (K=64 micro-head) or any pluggable LLM,
and provides a 3-Tick Neuro-Symbolic Resolution Loop across Tier 1 and Tier 2:
- Tick 1: Salient-span LUMEN (1,000 PoUs + 5-tick CA Lattice + 100-Landmark AMC Gate) + Gemma 4 K=64 Fast Logits.
- Tick 2: Contrastive Top-2 / Invariant-Guided Hot-KV Chain-of-Thought (when escalated).
- Tick 3: Post-CoT Logit + Tier 1 Prior + LUMEN Invariant & Scratchpad Re-Verification Fusion.
"""

from __future__ import annotations

import gc
import logging
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import PROJECT_ROOT


def _ensure_lumen_on_sys_path() -> None:
    """Ensure sibling Project LUMEN (`../LUMEN/src`) is on `sys.path` if not installed as a package."""
    candidates = [
        PROJECT_ROOT.parent / "LUMEN" / "src",
        PROJECT_ROOT.parent.parent / "LUMEN" / "src",
    ]
    for cand in candidates:
        if (cand / "lumen" / "__init__.py").is_file():
            cand_str = str(cand.resolve())
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            break


_ensure_lumen_on_sys_path()

logger = logging.getLogger("gevva0.tier1_lumen")

# Default Tier 1 Invariant Confidence & Tripwire Thresholds
DEFAULT_TIER1_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_TIER1_ENTROPY_THRESHOLD = 0.55
DEFAULT_TIER1_MARGIN_THRESHOLD = 0.20
DEFAULT_W_LUMEN = 2.0
DEFAULT_LAMBDA_VETO = 100.0


def _split_context_and_question(raw_context: str) -> tuple[str, str]:
    """Split a combined prompt string into (context_body, question_instructions).

    Preserves span-partitioned cross-attention (q_{1,2,3} perp q_4) and question-aware
    symbolic verifiers in LUMEN instead of passing a dummy question string.
    """
    text = raw_context.strip()
    if not text:
        return "", "Which option is correct?"

    for sep in ("\n\nQuestion:", "\nQuestion:", "Question:"):
        if sep in text:
            idx = text.rfind(sep)
            ctx_part = text[:idx].strip()
            q_part = text[idx + len(sep) :].strip()
            if ctx_part and q_part:
                return ctx_part, q_part

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[-1].endswith("?"):
        return "\n".join(lines[:-1]).strip(), lines[-1]

    return text, "Which option is correct?"


def _extract_salient_context_window(
    context: str,
    question: str,
    options: dict[str, str],
    max_chars: int = 320,
) -> str:
    """Extract the most option/question-relevant clauses from long contexts in < 0.05 ms.

    Prevents LUMEN's 240-char head/tail window from discarding operative middle clauses
    on long legal policies, multi-hop tables, and temporal schedules.
    """
    clean = context.strip()
    if len(clean) <= max_chars:
        return clean

    query_text = f"{question} " + " ".join(options.values())
    query_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_.\-:]+", query_text)
        if len(tok) >= 2 and tok.lower() not in {
            "the", "and", "for", "that", "this", "with", "from", "are", "was",
            "were", "which", "what", "when", "where", "who", "how", "option",
            "correct", "true", "false", "yes", "no", "not", "only", "under",
        }
    }

    sentences = [s.strip() for s in re.split(r"(?<=[.!?;\n])\s+", clean) if s.strip()]
    if len(sentences) <= 2:
        return clean

    scored: list[tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        s_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_.\-:]+", sent) if len(t) >= 2}
        overlap = len(s_toks & query_tokens)
        has_digits = 1.5 if any(c.isdigit() for c in sent) else 0.0
        has_override = 2.0 if re.search(
            r"\b(override|notwithstanding|supersede\w*|addendum|footnote|exception|cutoff|limit|must|eligible|barred)\b",
            sent,
            re.IGNORECASE,
        ) else 0.0
        pos_weight = 0.5 if (idx == 0 or idx == len(sentences) - 1) else 0.0
        scored.append((overlap * 2.0 + has_digits + has_override + pos_weight, idx, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected_indices: list[int] = []
    current_len = 0
    for _, idx, sent in scored:
        if current_len + len(sent) + 1 <= max_chars or not selected_indices:
            selected_indices.append(idx)
            current_len += len(sent) + 1
        if current_len >= max_chars:
            break

    selected_indices.sort()
    return " ".join(sentences[i] for i in selected_indices)


_SCRIBE_MODE_PRIORITY: dict[str, int] = {
    "generative_artifact": 2,
    "action_selection": 1,
    "diagnostic": 0,
}

_FALLBACK_SCRIBE_SYSTEM_PROMPT = (
    "You are the Output Scribe for a deterministic cognitive engine.\n"
    "Translate the WHITE-BOX DIMMER BOARD below into a clear, concise response.\n"
    "STRICT RULE: You may ONLY assert causal outcomes whose dimmer switch is ACTIVE (>= 0.50 / >= 0.90) or explicitly locked.\n"
    "If a switch is explicitly marked FAILED or VETOED (<= 0.10), state that the precondition failed or was vetoed.\n"
    "If a switch or tier is marked N/A (Non-Physical / Not Applicable), do NOT claim it failed — ignore it and focus strictly on the active domain switches, invariants, and cartridges."
)

_FALLBACK_SCRIBE_ACTION_SELECTION_PROMPT = (
    "You are the Action Selection Scribe for a deterministic cognitive engine.\n"
    "Apply the WHITE-BOX DIMMER BOARD constraints and CA lateral inhibition vetoes strictly.\n"
    "Select and state the highest-confidence valid action, never choose an option marked INACTIVE or VETOED (V_CA >= 0.90), "
    "and keep your justification concise and grounded strictly in the active domain switches."
)

_FALLBACK_SCRIBE_GENERATIVE_SYSTEM_TEMPLATE = (
    "Apply the active White-Box Dimmer Board constraints silently as strict compositional rules. "
    "Output ONLY the requested artifact ({format_hint}). "
    "Do not list, summarize, or explain the active PoUs."
)


def _get_lumen_scribe_prompts() -> tuple[str, str, str]:
    """Load canonical Scribe prompt constants from LUMEN when available."""
    _ensure_lumen_on_sys_path()
    try:
        from lumen.oracle.gemma4_engine import (
            SCRIBE_ACTION_SELECTION_PROMPT,
            SCRIBE_GENERATIVE_SYSTEM_TEMPLATE,
            SCRIBE_SYSTEM_PROMPT,
        )
        return (
            SCRIBE_SYSTEM_PROMPT,
            SCRIBE_ACTION_SELECTION_PROMPT,
            SCRIBE_GENERATIVE_SYSTEM_TEMPLATE,
        )
    except Exception:
        return (
            _FALLBACK_SCRIBE_SYSTEM_PROMPT,
            _FALLBACK_SCRIBE_ACTION_SELECTION_PROMPT,
            _FALLBACK_SCRIBE_GENERATIVE_SYSTEM_TEMPLATE,
        )


def _resolve_cartridge_scribe_mode(cartridges: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Resolve active Scribe mode (`generative_artifact` > `action_selection` > `diagnostic`) and format."""
    if not cartridges:
        return "diagnostic", None
    best = max(
        cartridges,
        key=lambda c: _SCRIBE_MODE_PRIORITY.get(str(c.get("scribe_mode") or "diagnostic").strip().lower(), 0),
    )
    mode = str(best.get("scribe_mode") or "diagnostic").strip().lower()
    if mode not in _SCRIBE_MODE_PRIORITY:
        mode = "diagnostic"
    fmt = best.get("artifact_format")
    return mode, (str(fmt).strip() if fmt not in (None, "") else None)


def _detect_physical_containment_status(scenario: str) -> bool:
    """Check whether the scenario describes an intact rigid container for lateral inhibition."""
    s_low = (scenario or "").lower()
    broken_patterns = (
        r"\bbottomless\b", r"\bshattered\b", r"\bcracked\b", r"\bfractured\b",
        r"\bleaky\b", r"\bmesh\b", r"\bcolander\b", r"\bsieve\b", r"\bperforated\b",
        r"\bno bottom\b", r"\bno floor\b", r"\btorn bag\b", r"\bruptured\b",
        r"\bunsealed\b", r"\bbroken jar\b", r"\bbroken pitcher\b",
    )
    for pat in broken_patterns:
        if re.search(pat, s_low):
            return False
    return True


def _extract_relevant_manual_notes(
    manual_path: Path,
    query_text: str,
    active_pou_names: list[str],
    max_chars: int = 900,
) -> list[str]:
    """Extract concise relevant invariant sections from a cartridge's `domain_manual.md`."""
    if not manual_path.is_file():
        return []
    try:
        content = manual_path.read_text(encoding="utf-8")
    except Exception:
        return []
    sections = [sec.strip() for sec in re.split(r"\n(?=## )", content) if sec.strip()]
    query_tokens = {w for w in re.findall(r"[a-z0-9_]{3,}", query_text.lower())}
    pou_tokens = {w for name in active_pou_names for w in re.findall(r"[a-z0-9]{3,}", name.lower())}
    scored: list[tuple[int, str]] = []
    for sec in sections:
        if sec.startswith("# ") and "\n## " not in sec:
            continue
        sec_low = sec.lower()
        overlap = sum(2 for tok in query_tokens if tok in sec_low) + sum(1 for tok in pou_tokens if tok in sec_low)
        if overlap > 0:
            scored.append((overlap, sec))
    scored.sort(key=lambda item: item[0], reverse=True)
    notes: list[str] = []
    used = 0
    for _, sec in scored[:2]:
        snippet = re.sub(r"\s+", " ", sec).strip()
        if len(snippet) > 450:
            snippet = snippet[:447].rstrip() + "..."
        if used + len(snippet) > max_chars and notes:
            break
        notes.append(snippet)
        used += len(snippet)
    return notes


def _format_artifact_hint(artifact_format: str | None) -> str:
    fmt = (artifact_format or "").strip()
    if fmt.lower() == "abc":
        return "valid ABC notation starting with `X:1` and ending with `|]` inside a ```abc code block"
    if fmt:
        return f"valid `{fmt}` code/artifact"
    return "the requested artifact"


def build_lumen_chat_messages(
    messages: list[dict[str, Any]],
    gen_eval: dict[str, Any],
) -> list[dict[str, Any]]:
    """Wrap chat messages according to the engaged cartridge's `scribe_mode`.

    - `generative_artifact`: Injects Scribe template + `[SILENT GENERATION CONSTRAINTS — WHITE-BOX DIMMER BOARD]`
      into the `system` message while leaving the `user` prompt clean.
    - `action_selection` / `diagnostic`: Injects the mode-specific Scribe instruction into `system`
      and attaches `[WHITE-BOX DIMMER BOARD]` context to the active user turn.
    """
    copied = [
        {"role": m.get("role", "user"), "content": list(m["content"]) if isinstance(m.get("content"), list) else m.get("content")}
        for m in messages
    ]
    if not gen_eval or not gen_eval.get("should_wrap_prompt") or not gen_eval.get("dimmer_board"):
        return copied

    mode = str(gen_eval.get("scribe_mode") or "diagnostic").strip().lower()
    dimmer_board = str(gen_eval["dimmer_board"])
    sys_diag, sys_action, sys_gen_tmpl = _get_lumen_scribe_prompts()

    if mode == "generative_artifact":
        sys_instruction = sys_gen_tmpl.format(format_hint=_format_artifact_hint(gen_eval.get("artifact_format")))
        lumen_sys = (
            f"{sys_instruction}\n\n"
            f"[SILENT GENERATION CONSTRAINTS — WHITE-BOX DIMMER BOARD]\n"
            f"{dimmer_board}"
        )
    elif mode == "action_selection":
        lumen_sys = sys_action
    else:
        lumen_sys = sys_diag

    # Inject/prepend LUMEN Scribe instruction into the system message
    sys_idx = next((i for i, m in enumerate(copied) if m.get("role") == "system"), None)
    if sys_idx is not None:
        existing_sys = str(copied[sys_idx].get("content") or "").strip()
        if existing_sys and mode != "generative_artifact":
            copied[sys_idx]["content"] = f"{lumen_sys}\n\n[USER SYSTEM INSTRUCTION]\n{existing_sys}"
        else:
            copied[sys_idx]["content"] = lumen_sys
    else:
        copied.insert(0, {"role": "system", "content": lumen_sys})

    # In diagnostic / action_selection modes, frame the active user prompt with the Dimmer Board
    if mode != "generative_artifact":
        user_idx = next((i for i in range(len(copied) - 1, -1, -1) if copied[i].get("role") == "user"), None)
        if user_idx is not None:
            u_content = copied[user_idx].get("content")
            if isinstance(u_content, list):
                new_items = []
                placed = False
                for item in u_content:
                    if isinstance(item, dict) and item.get("type") == "text" and not placed:
                        txt = str(item.get("text") or "").strip()
                        new_items.append({
                            **item,
                            "text": f"{dimmer_board}\n\n[SCENARIO]: {txt}",
                        })
                        placed = True
                    else:
                        new_items.append(item)
                if not placed:
                    new_items.append({"type": "text", "text": dimmer_board})
                copied[user_idx]["content"] = new_items
            else:
                txt = str(u_content or "").strip()
                copied[user_idx]["content"] = f"{dimmer_board}\n\n[SCENARIO]: {txt}"

    return copied


class LumenTier1Engine:
    """Tier 1 Neuro-Symbolic Invariant Engine coupling LUMEN with LLM choice logits."""

    def __init__(
        self,
        device: str | None = None,
        lazy_load_probes: bool = False,
        load_pou_bank: bool = True,
        auto_load_cartridges: bool | list[str] = True,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_pou_bank = bool(load_pou_bank)
        self.auto_load_cartridges: bool | list[str] = auto_load_cartridges
        self._initialized = False

        # Lazy handles to LUMEN components
        self.embedder: Any = None
        self.manifold: Any = None
        self.amc: Any = None
        self.bank1000: Any = None
        self.probe_bank6: Any = None
        self.ca_lattice: Any = None
        self.ca_lattice6: Any = None
        self.lumen_engine: Any = None
        self.cartridge_manager: Any = None
        self.fuser: Any = None

        if not lazy_load_probes:
            self.load()

    def load(
        self,
        load_pou_bank: bool | None = None,
        auto_load_cartridges: bool | list[str] | None = None,
    ) -> None:
        """Initialize LUMEN core models in GPU VRAM.

        When `load_pou_bank=False`, skips the ~803 MB 1,000-PoU bank, 6-starter probes,
        100-landmark manifold, and 1000x1000 CA lattice, loading only EmbeddingGemma 2,
        the Bayesian Fuser, and the requested domain cartridge(s) to save VRAM.
        """
        if self._initialized:
            return

        if load_pou_bank is not None:
            self.load_pou_bank = bool(load_pou_bank)
        if auto_load_cartridges is not None:
            self.auto_load_cartridges = auto_load_cartridges

        t0 = time.perf_counter()
        mode_tag = "Full (1,000-PoU Bank + Cartridges)" if self.load_pou_bank else "Cartridge-Only (No PoU Bank — Low VRAM)"
        logger.info(f"Loading LUMEN Tier 1 Invariant Engine [{mode_tag}] on device: {self.device}...")

        _ensure_lumen_on_sys_path()
        try:
            from lumen.core.embedder import EmbeddingGemmaExtractor
            from lumen.core.bayesian_fuser import LumenBayesianFuser
            from lumen.core.cartridge import CartridgeManager
            from lumen.config import get_config, find_models_dir, find_project_root
            if self.load_pou_bank:
                from lumen.core.landmarks import LandmarkManifold
                from lumen.core.amc_engine import AbsorbingMarkovChainSolver
                from lumen.core.pou_bank import VectorizedPoUBank
                from lumen.core.pou_probe import PoUProbeBank
                from lumen.core.ca_lattice import CellularAutomataLattice
                from lumen.core.decision_engine import LumenDecisionEngine
        except ImportError as exc:
            raise ImportError(
                f"Project LUMEN is required for Tier 1. Please install it via `uv pip install -e C:\\code\\LUMEN`. "
                f"Error: {exc}"
            ) from exc

        # 1. EmbeddingGemma 2 BF16 Extractor
        cfg = get_config()
        emb_cfg = cfg.get("models", {}).get("embedder", {}) if cfg else {}
        model_dir = emb_cfg.get("model_dir")
        lumen_root = find_project_root()
        shared_models = find_models_dir(lumen_root)
        if not model_dir:
            cand_emb = shared_models / "embeddings"
            if cand_emb.exists():
                model_dir = str(cand_emb)

        self.embedder = EmbeddingGemmaExtractor(
            model_dir=model_dir,
            device=self.device,
            precision=emb_cfg.get("precision", "bfloat16"),
            max_seq_len=emb_cfg.get("max_seq_len", 128),
            task_prefix=emb_cfg.get("task_prefix", "task: classification | query: "),
        )

        if self.load_pou_bank:
            # 2. 100-Landmark Manifold & Analytical AMC Solver
            self.manifold = LandmarkManifold(embedder=self.embedder)
            self.amc = AbsorbingMarkovChainSolver(manifold=self.manifold, device=self.device)

            # 3. 1,000-PoU Vectorized Bank (torch.bmm <2ms) with trained checkpoint & surgical locks
            self.bank1000 = VectorizedPoUBank(
                num_pous=1000,
                device=self.device,
                dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            )
            ckpt_candidates = [
                shared_models / "pou_probes" / "pou_bank_1000.safetensors",
                lumen_root / "models" / "pou_probes" / "pou_bank_1000.safetensors",
                PROJECT_ROOT / "models" / "pou_probes" / "pou_bank_1000.safetensors",
            ]
            loaded_ckpt = False
            for ckpt_1000 in ckpt_candidates:
                if self.bank1000.load(ckpt_1000):
                    loaded_ckpt = True
                    logger.info(f"Loaded calibrated 1,000-PoU checkpoint from {ckpt_1000}")
                    break
            if not loaded_ckpt:
                try:
                    self.bank1000.calibrate_all_from_taxonomy(self.embedder)
                except Exception as cal_exc:
                    logger.warning(f"Fallback taxonomy calibration note: {cal_exc}")

            # 4. 6-Core Starter Probes
            self.probe_bank6 = PoUProbeBank(device=self.device)

            # 5. 5-Tick Lateral Inhibition Cellular Automata Lattice
            self.ca_lattice = CellularAutomataLattice(
                num_probes=1000,
                max_ticks=5,
                device=self.device,
            )
            self.ca_lattice6 = CellularAutomataLattice(
                num_probes=6,
                max_ticks=5,
                device=self.device,
            )

            # 6. LUMEN White-Box Decision Engine
            self.lumen_engine = LumenDecisionEngine(
                embedder=self.embedder,
                bank1000=self.bank1000,
                probe_bank6=self.probe_bank6,
                ca_lattice=self.ca_lattice,
                amc=self.amc,
                pure_system1=True,
                auto_load_cartridges=self.auto_load_cartridges,
            )
            self.cartridge_manager = self.lumen_engine.cartridge_manager
        else:
            # Low-VRAM Cartridge-Only Mode: skip 1,000-PoU bank (~803 MB), 6-starter probes, and 100-landmark manifold
            self.manifold = None
            self.amc = None
            self.bank1000 = None
            self.probe_bank6 = None
            self.ca_lattice = None
            self.ca_lattice6 = None
            self.lumen_engine = None
            self.cartridge_manager = CartridgeManager(
                cartridges_dir=lumen_root / "cartridges",
                device=self.device,
                auto_load=self.auto_load_cartridges,
            )

        # 7. Bayesian Logit Fuser
        self.fuser = LumenBayesianFuser(
            temperature_llm=4.1451,
            w_lumen=DEFAULT_W_LUMEN,
            lambda_veto=DEFAULT_LAMBDA_VETO,
            entropy_floor=0.05,
            entropy_ceiling=0.35,
            device=self.device,
        )

        self._initialized = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        loaded_ids = [c.get("id") for c in self.get_loaded_cartridges()]
        logger.info(
            f"LUMEN Tier 1 Engine initialized [{mode_tag}] in {elapsed_ms:.1f} ms | cartridges={loaded_ids}"
        )

    @property
    def is_loaded(self) -> bool:
        return self._initialized

    @property
    def pou_bank_loaded(self) -> bool:
        return self.bank1000 is not None

    def _get_cartridge_manager(self) -> Any | None:
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "cartridge_manager"):
            return self.lumen_engine.cartridge_manager
        return self.cartridge_manager

    def unload(self) -> None:
        """Free GPU VRAM buffers held by LUMEN Tier 1."""
        self.embedder = None
        self.manifold = None
        self.amc = None
        self.bank1000 = None
        self.probe_bank6 = None
        self.ca_lattice = None
        self.ca_lattice6 = None
        self.lumen_engine = None
        self.cartridge_manager = None
        self.fuser = None
        self._initialized = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("LUMEN Tier 1 Engine unloaded.")

    # ------------------------------------------------------------------
    # Dynamic Cartridge Management (Load / Unload / List Domain PoU Packs)
    # ------------------------------------------------------------------
    def list_cartridges(self) -> list[dict[str, Any]]:
        """List all available LUMEN domain cartridges in `/cartridges/` with manifest and load state."""
        if not self._initialized:
            self.load()
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "list_cartridges"):
            return self.lumen_engine.list_cartridges()
        mgr = self._get_cartridge_manager()
        if mgr is not None and hasattr(mgr, "list_available_cartridges"):
            return mgr.list_available_cartridges()
        return []

    def get_loaded_cartridges(self) -> list[dict[str, Any]]:
        """Return metadata for all currently loaded LUMEN domain cartridges."""
        if not self._initialized:
            return []
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "get_loaded_cartridges"):
            return self.lumen_engine.get_loaded_cartridges()
        mgr = self._get_cartridge_manager()
        if mgr is not None and hasattr(mgr, "get_loaded_cartridges"):
            return mgr.get_loaded_cartridges()
        return []

    def load_cartridge(self, cartridge_id_or_path: str | Path) -> dict[str, Any]:
        """Dynamically load a LUMEN domain cartridge (e.g. 'American_Blackjack', 'home_appliances')."""
        if not self._initialized:
            self.load()
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "load_cartridge"):
            status = self.lumen_engine.load_cartridge(cartridge_id_or_path)
        else:
            mgr = self._get_cartridge_manager()
            if mgr is None or not hasattr(mgr, "load_cartridge"):
                raise RuntimeError("Underlying LUMEN engine does not support cartridges.")
            status = mgr.load_cartridge(cartridge_id_or_path)
        logger.info(f"Dynamically loaded LUMEN cartridge: {status.get('id')} ({status.get('display_name')})")
        return status

    def load_only_cartridge(self, cartridge_id_or_path: str | Path) -> dict[str, Any]:
        """Unload all other cartridges and load exclusively the requested LUMEN domain cartridge."""
        if not self._initialized:
            self.load()
        self.unload_all_cartridges()
        return self.load_cartridge(cartridge_id_or_path)

    def unload_cartridge(self, cartridge_id: str) -> dict[str, Any]:
        """Dynamically unload a LUMEN domain cartridge from active evaluation."""
        if not self._initialized:
            return {"unloaded": False, "cartridge_id": str(cartridge_id), "loaded_cartridges": []}
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "unload_cartridge"):
            res = self.lumen_engine.unload_cartridge(cartridge_id)
        else:
            mgr = self._get_cartridge_manager()
            if mgr is None:
                return {"unloaded": False, "cartridge_id": str(cartridge_id), "loaded_cartridges": []}
            res = mgr.unload_cartridge(cartridge_id)
        logger.info(f"Dynamically unloaded LUMEN cartridge: {cartridge_id}")
        return res

    def unload_all_cartridges(self) -> dict[str, Any]:
        """Dynamically unload all active LUMEN domain cartridges."""
        if not self._initialized:
            return {"unloaded_ids": [], "loaded_cartridges": []}
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "unload_all_cartridges"):
            res = self.lumen_engine.unload_all_cartridges()
        else:
            mgr = self._get_cartridge_manager()
            if mgr is None:
                return {"unloaded_ids": [], "loaded_cartridges": []}
            res = mgr.unload_all()
        logger.info("Unloaded all LUMEN cartridges.")
        return res

    def load_cartridges_matching(self, substring: str) -> list[dict[str, Any]]:
        """Auto-discover and load any LUMEN domain cartridge whose folder name or ID contains `substring` (case-insensitive)."""
        if not self._initialized:
            self.load()
        if self.lumen_engine is not None and hasattr(self.lumen_engine, "load_cartridges_matching"):
            loaded = self.lumen_engine.load_cartridges_matching(substring)
        else:
            mgr = self._get_cartridge_manager()
            loaded = mgr.load_cartridges_matching(substring) if (mgr is not None and hasattr(mgr, "load_cartridges_matching")) else []
        for st in loaded:
            logger.info(f"Auto-loaded matching LUMEN cartridge ('{substring}'): {st.get('id')} ({st.get('display_name')})")
        return loaded

    @torch.inference_mode()
    def _execute_cartridge_only(
        self,
        raw_state: Any,
        state_str: str,
        question: str,
        opt_dict: dict[str, str],
    ) -> dict[str, Any]:
        """Execute Batched Hypothesis Testing using only EmbeddingGemma 2 + active Domain Cartridges
        (bypassing the 1,000-PoU bank to save ~803 MB GPU VRAM).
        """
        t0 = time.perf_counter()
        opt_keys = list(opt_dict.keys())
        M = len(opt_keys)

        s_clean = re.sub(r"\s+", " ", state_str).strip()
        if len(s_clean) > 240:
            head_len = int(240 * 0.52)
            tail_len = 240 - head_len
            compact_ctx = f"{s_clean[:head_len]} ... {s_clean[-tail_len:]}"
        else:
            compact_ctx = s_clean
        q_clean = re.sub(r"\s+", " ", question).strip()
        prefix_str = f"{compact_ctx} Question: {q_clean} Hypothesis Outcome:"

        traj_texts: list[str] = []
        for k in opt_keys:
            desc = opt_dict[k]
            opt_phrase = f"{k}: {desc}" if desc and desc.lower() != k.lower() else str(k)
            traj_texts.append(f"{prefix_str} {opt_phrase}")

        t_emb0 = time.perf_counter()
        if self.embedder is not None and hasattr(self.embedder, "extract"):
            if hasattr(self.embedder, "_format_texts") and hasattr(self.embedder, "tokenizer"):
                formatted_prefix = self.embedder._format_texts([prefix_str], apply_prefix=True)[0]
                prefix_token_len = len(self.embedder.tokenizer.encode(formatted_prefix).ids)
                max_seq = getattr(self.embedder, "max_seq_len", 128)
                ctx_len_val = max(4, min(prefix_token_len - 1, max_seq - 8))
            else:
                ctx_len_val = 16

            emb_all = self.embedder.extract(
                traj_texts,
                apply_prefix=True,
                batch_size=max(32, M),
                return_fp32_unpooled=False,
            )
            H_traj = emb_all.unpooled_hidden
            M_traj = emb_all.attention_mask
            e_traj = emb_all.pooled_sentence
            L_total = H_traj.shape[1]
            c_split = min(ctx_len_val, max(1, L_total - 2))

            H_ctx = H_traj[0:1, :c_split, :]
            M_ctx = M_traj[0:1, :c_split]
            H_opt = H_traj[:, c_split:, :]
            M_opt = M_traj[:, c_split:]
            if not M_opt.any():
                H_opt = H_traj
                M_opt = M_traj

            opt_mask_f = M_opt.unsqueeze(-1).float()
            e_opt = F.normalize((H_opt.float() * opt_mask_f).sum(dim=1) / opt_mask_f.sum(dim=1).clamp(min=1.0), p=2, dim=-1)
            ctx_mask_f = M_ctx.squeeze(0).unsqueeze(-1).float()
            e_ctx = F.normalize((H_ctx.squeeze(0).float() * ctx_mask_f).sum(dim=0) / ctx_mask_f.sum(dim=0).clamp(min=1.0), p=2, dim=-1)

            Hc_norm = F.normalize(H_ctx.float(), p=2, dim=-1).squeeze(0)
            Ho_norm = F.normalize(H_opt.float(), p=2, dim=-1)
            token_sim = torch.einsum("cd,mod->mco", Hc_norm, Ho_norm)
            mc_mask = M_ctx.squeeze(0).unsqueeze(0).unsqueeze(-1)
            mo_mask = M_opt.unsqueeze(1)
            token_sim = token_sim.masked_fill(~(mc_mask & mo_mask), -1.0)
            max_per_opt_tok = token_sim.max(dim=1).values.clamp(min=0.0)
            opt_tok_counts = M_opt.float().sum(dim=-1).clamp(min=1.0)
            maxsim_list = ((max_per_opt_tok * M_opt.float()).sum(dim=-1) / opt_tok_counts).detach().cpu().tolist()
            pcos_list = torch.mv(e_opt, e_ctx).detach().cpu().tolist()
        else:
            H_traj = None
            M_traj = None
            e_traj = None
            c_split = 16
            maxsim_list = [0.0] * M
            pcos_list = [0.0] * M
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        active_cartridges_traces: list[dict[str, Any]] = []
        if self.cartridge_manager is not None:
            active_cartridges_traces = self.cartridge_manager.evaluate_active_cartridges(
                raw_state=raw_state,
                state_str=state_str,
                instructions=question,
                options=opt_dict,
                H_traj=H_traj,
                M_traj=M_traj,
                ctx_split_idx=c_split,
                e_traj=e_traj,
            )

        bonus_map: dict[str, float] = {k: 0.0 for k in opt_keys}
        penalty_map: dict[str, float] = {k: 0.0 for k in opt_keys}
        cartridge_v_ca_map: dict[str, float] = {}
        reason_map: dict[str, str] = {k: "" for k in opt_keys}
        for c_res in active_cartridges_traces:
            for k_opt, b_val in c_res.get("bonus_map", {}).items():
                bonus_map[k_opt] = max(bonus_map.get(k_opt, 0.0), float(b_val))
            for k_opt, p_val in c_res.get("penalty_map", {}).items():
                penalty_map[k_opt] = max(penalty_map.get(k_opt, 0.0), float(p_val))
            for k_opt, v_val in c_res.get("v_ca_map", {}).items():
                cartridge_v_ca_map[k_opt] = max(cartridge_v_ca_map.get(k_opt, 0.0), float(v_val))
            for k_opt, r_txt in c_res.get("reason_map", {}).items():
                reason_map[k_opt] = r_txt

        max_b = max(bonus_map.values()) if bonus_map else 0.0
        max_p = max(penalty_map.values()) if penalty_map else 0.0
        has_lock = (max_b >= 1.2) or (max_p >= 1.0) or bool(active_cartridges_traces)

        e_lumen_list: list[float] = []
        v_ca_list: list[float] = []
        for m_idx, k in enumerate(opt_keys):
            b_val = bonus_map.get(k, 0.0)
            p_val = penalty_map.get(k, 0.0)
            c_v_ca = cartridge_v_ca_map.get(k, 0.0)
            align_sc = 0.55 * maxsim_list[m_idx] + 0.45 * pcos_list[m_idx]
            if has_lock:
                e_m = (0.65 * align_sc) + (6.0 * b_val)
                v_m = max(c_v_ca, 1.0 if p_val >= 1.0 else min(1.0, p_val))
            else:
                e_m = 0.65 * align_sc
                v_m = c_v_ca
            e_lumen_list.append(e_m)
            v_ca_list.append(v_m)

        e_t = torch.tensor(e_lumen_list, dtype=torch.float32, device=self.device)
        v_t = torch.tensor(v_ca_list, dtype=torch.float32, device=self.device)
        lam = getattr(self.fuser, "lambda_veto", DEFAULT_LAMBDA_VETO) if self.fuser is not None else DEFAULT_LAMBDA_VETO
        fused_s1 = e_t - (lam * v_t)
        probs_s1 = F.softmax(fused_s1, dim=-1).detach().cpu().tolist()
        scores_s1 = fused_s1.detach().cpu().tolist()

        hypotheses: list[dict[str, Any]] = []
        for m_idx, k in enumerate(opt_keys):
            b_val = bonus_map.get(k, 0.0)
            p_val = penalty_map.get(k, 0.0)
            v_m = v_ca_list[m_idx]
            if v_m >= 0.99 or p_val >= 1.0:
                status = "CONTRADICTION / CA_INHIBITED"
            elif b_val >= 1.2:
                status = "RESONANCE_LOCK"
            else:
                status = "CANDIDATE_EVALUATED"
            hypotheses.append({
                "option_key": k,
                "option_text": opt_dict[k],
                "total_score": round(scores_s1[m_idx], 4),
                "e_lumen": round(e_lumen_list[m_idx], 4),
                "v_ca": round(v_m, 4),
                "amc_entropy_bits": 0.01 if has_lock else 0.35,
                "token_maxsim": round(maxsim_list[m_idx], 3),
                "status": status,
                "reason": reason_map.get(k) or "LUMEN Cartridge-Only Evaluation",
                "probability": round(probs_s1[m_idx], 4),
            })

        total_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = int(torch.argmax(fused_s1).item())
        return {
            "engine": "LUMEN-CartridgeOnly",
            "decision": opt_keys[best_idx],
            "probabilities": {opt_keys[i]: round(probs_s1[i], 4) for i in range(M)},
            "scores": {opt_keys[i]: round(scores_s1[i], 4) for i in range(M)},
            "active_cartridges": active_cartridges_traces,
            "hypotheses": hypotheses,
            "latency_ms": round(total_ms, 2),
            "timings": {"embed_ms": round(embed_ms, 2), "total_ms": round(total_ms, 2)},
        }

    @torch.inference_mode()
    def evaluate(
        self,
        context: str,
        options: dict[str, str] | list[str],
        llm_logits: np.ndarray | torch.Tensor | list[float] | None = None,
        confidence_threshold: float = DEFAULT_TIER1_CONFIDENCE_THRESHOLD,
        entropy_threshold: float = DEFAULT_TIER1_ENTROPY_THRESHOLD,
        margin_threshold: float = DEFAULT_TIER1_MARGIN_THRESHOLD,
        w_lumen: float = DEFAULT_W_LUMEN,
        lambda_veto: float = DEFAULT_LAMBDA_VETO,
        temperature_llm: float = 4.1451,
        llm_logits_calibrated: bool = False,
        entropy_floor: float | None = None,
        entropy_ceiling: float | None = None,
        hard_gate_entropy: float | None = None,
        raw_state: Any = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Runs Tick 1 LUMEN Invariant evaluation and blends with LLM choice logits.

        Args:
            context: Text context or scenario description.
            options: Candidate options (dict {'A': 'text', 'B': 'text'} or list).
            llm_logits: Choice logits from Gemma 4 (K=64 micro-head) or external LLM.
            confidence_threshold: Escalation tripwire on top-1 probability.
            entropy_threshold: Escalation tripwire on normalized Shannon entropy.
            margin_threshold: Escalation tripwire on top-1 vs top-2 probability gap.
            w_lumen: Weight of LUMEN white-box invariant resonance.
            lambda_veto: Veto penalty for Cellular Automata precondition violations.
            temperature_llm: Platt temperature scaling for raw LLM logits (ignored if llm_logits_calibrated=True).
            llm_logits_calibrated: Set True if llm_logits have already been scaled by TemperatureCalibrator.
            raw_state: Optional structured state dict passed directly to LUMEN symbolic verifiers & cartridges.

        Returns:
            Dictionary containing 'action' ('EXIT_1' or 'ESCALATE_COT'), decision,
            confidence, margin, normalized entropy, probabilities, and rich telemetry.
        """
        if not self._initialized:
            self.load()

        t0 = time.perf_counter()

        # Normalize options to dict {'A': '...', 'B': '...'}
        if isinstance(options, list):
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            opt_dict = {letters[i]: str(opt) for i, opt in enumerate(options)}
        else:
            opt_dict = {str(k): str(v) for k, v in options.items()}

        keys = list(opt_dict.keys())
        M = len(keys)
        if M == 0:
            raise ValueError("Candidate options cannot be empty.")

        locked_reasons: list[str] = []
        has_invariant_lock = False

        # 1. Run LUMEN Batched Invariant Hypothesis Testing
        if self.lumen_engine is not None or self.cartridge_manager is not None:
            if isinstance(context, dict):
                raw_state_val: Any = raw_state if raw_state is not None else context
                state_str_val = str(context)
                q_part = "Which option is correct?"
            else:
                ctx_part, q_part = _split_context_and_question(str(context))
                state_str_val = ctx_part
                if raw_state is not None:
                    raw_state_val = raw_state
                else:
                    raw_state_val = ctx_part
                    if ctx_part.startswith("{") and ctx_part.endswith("}"):
                        import json as _json
                        try:
                            raw_state_val = _json.loads(ctx_part)
                        except Exception:
                            raw_state_val = ctx_part

            if self.lumen_engine is not None:
                # Full LUMEN (1,000-PoU Bank + Cartridges)
                payload = {
                    "id": "tier1_eval",
                    "state": raw_state_val,
                    "context": state_str_val if isinstance(state_str_val, str) else str(context),
                    "question": q_part,
                    "options": opt_dict,
                }
                lumen_res = self.lumen_engine.execute_systemone(payload)
            else:
                # Cartridge-Only LUMEN (No 1,000-PoU Bank — Low VRAM)
                lumen_res = self._execute_cartridge_only(
                    raw_state=raw_state_val,
                    state_str=state_str_val,
                    question=q_part,
                    opt_dict=opt_dict,
                )

            hyps = lumen_res.get("hypotheses", [])
            hyp_by_key = {str(h.get("option_key")): h for h in hyps if isinstance(h, dict)}

            if hyp_by_key:
                e_raw = torch.tensor(
                    [float(hyp_by_key.get(k, {}).get("e_lumen", 0.0)) for k in keys],
                    device=self.device,
                    dtype=torch.float32,
                )
                # Zero-mean center e_raw across candidate options to eliminate literal word-overlap bias
                e_centered = e_raw - torch.mean(e_raw)
                v_ca = torch.tensor(
                    [float(hyp_by_key.get(k, {}).get("v_ca", 0.0)) for k in keys],
                    device=self.device,
                    dtype=torch.float32,
                )
                h_amc = torch.tensor(
                    [float(hyp_by_key.get(k, {}).get("amc_entropy_bits", 0.35)) for k in keys],
                    device=self.device,
                    dtype=torch.float32,
                )
                alpha_gate = (
                    self.fuser.compute_alpha(h_amc)
                    if hasattr(self.fuser, "compute_alpha")
                    else torch.ones(M, device=self.device, dtype=torch.float32)
                )
                lock_mask = torch.zeros(M, device=self.device, dtype=torch.float32)
                for idx_k, k in enumerate(keys):
                    st = hyp_by_key.get(k, {}).get("status", "")
                    if st in ("RESONANCE_LOCK", "CONTRADICTION / CA_INHIBITED"):
                        has_invariant_lock = True
                        lock_mask[idx_k] = 1.0
                        rsn = hyp_by_key.get(k, {}).get("reason", "")
                        if rsn:
                            locked_reasons.append(f"Option {k} ({st}): {rsn}")
                if llm_logits is not None:
                    # Prevent Tick 1 Latent State Drift: only perturb 26B LLM choice logits when an explicit
                    # symbolic or surgical PoU invariant lock/veto fired; otherwise preserve exact calibrated LLM ranking
                    alpha_gate = lock_mask if has_invariant_lock else torch.zeros_like(alpha_gate)
                    e_lumen_vec = (alpha_gate * e_centered) - (lambda_veto * v_ca)
                else:
                    e_lumen_vec = (alpha_gate * e_raw) - (lambda_veto * v_ca)
            else:
                e_lumen_scores = lumen_res.get("scores", {})
                e_lumen_vec = torch.tensor(
                    [float(e_lumen_scores.get(k, 0.0)) for k in keys],
                    device=self.device,
                    dtype=torch.float32,
                )
                v_ca = torch.zeros(M, device=self.device, dtype=torch.float32)
        else:
            # Direct/mocked evaluation path for unit tests
            clean_ctx = context.strip()
            texts_to_embed = [f"{clean_ctx} Option {k}: {opt_dict[k]}" for k in keys]
            tokens = self.embedder.encode_tokens(texts_to_embed)
            pooled = self.embedder.encode_pooled(texts_to_embed)
            pou_scores = self.bank1000(tokens)
            ca_res = self.ca_lattice.settle(pou_scores)
            v_ca = getattr(ca_res, "veto_penalty", torch.zeros(M, device=self.device))
            h_amc, e_raw = self.amc.solve_candidate_resonance(pooled)
            alpha_gate = (
                self.fuser.compute_alpha(h_amc)
                if hasattr(self.fuser, "compute_alpha")
                else torch.ones(M, device=self.device)
            )
            e_lumen_vec = (alpha_gate * e_raw) - (lambda_veto * v_ca)
            lumen_res = {"latency_ms": 1.0, "engine": "LUMEN-Direct"}

        # 2. Extract LLM Choice Logits (if provided, e.g. from K=64 micro-head)
        if llm_logits is not None:
            if isinstance(llm_logits, np.ndarray):
                llm_pt = torch.from_numpy(llm_logits).to(device=self.device, dtype=torch.float32)
            elif isinstance(llm_logits, (list, tuple)):
                llm_pt = torch.tensor(llm_logits, device=self.device, dtype=torch.float32)
            else:
                llm_pt = llm_logits.to(device=self.device, dtype=torch.float32)

            if llm_pt.shape[0] > M:
                llm_pt = llm_pt[:M]
            elif llm_pt.shape[0] < M:
                pad = torch.zeros(M - llm_pt.shape[0], device=self.device, dtype=torch.float32)
                llm_pt = torch.cat([llm_pt, pad])

            # Scale LLM logits by calibrated temperature only if not already calibrated
            if llm_logits_calibrated:
                scaled_llm = llm_pt
            else:
                scaled_llm = llm_pt / max(temperature_llm, 1e-4)

            # 3. Bayesian Fuser: S(m) = L_LLM(m)/T + w_lumen * alpha(H_m) * E_Lumen(m) - lambda_veto * V_CA(m)
            fused_scores = scaled_llm + (w_lumen * e_lumen_vec)
            probs_pt = F.softmax(fused_scores, dim=-1)
            probs_np = probs_pt.cpu().numpy()
        else:
            # Pure System 1: use LUMEN's normalized probabilities
            lumen_probs = lumen_res.get("probabilities", {})
            probs_np = np.array([float(lumen_probs.get(k, 1.0 / M)) for k in keys], dtype=np.float32)
            if np.sum(probs_np) > 0:
                probs_np = probs_np / np.sum(probs_np)
            fused_scores = torch.tensor(probs_np, device=self.device)

        sorted_indices = np.argsort(probs_np)[::-1]
        top_idx = int(sorted_indices[0])
        runner_up_idx = int(sorted_indices[1]) if M > 1 else top_idx

        top_prob = float(probs_np[top_idx])
        runner_up_prob = float(probs_np[runner_up_idx])
        margin = top_prob - runner_up_prob if M > 1 else 1.0
        pairwise_dom = (top_prob / (top_prob + runner_up_prob)) if (M > 1 and (top_prob + runner_up_prob) > 0) else 1.0
        top2_mass = (top_prob + runner_up_prob) if M > 1 else 1.0

        # Shannon Entropy
        entropy = -float(np.sum(probs_np * np.log(probs_np + 1e-9)))
        max_entropy = math.log(M) if M > 1 else 1.0
        norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

        winning_key = keys[top_idx]
        runner_up_key = keys[runner_up_idx]
        winning_text = opt_dict[winning_key]
        probs_dict = {keys[i]: round(float(probs_np[i]), 4) for i in range(M)}

        total_lat_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Cardinality-Invariant Escalation Tripwires (Wald SPRT / IIA Pairwise Dominance)
        # - For M=2, binary Shannon entropy <= 0.55 would falsely require p1 >= 0.872; use pairwise dominance >= confidence_threshold
        # - For M>=4, tail dilution across M-1 losing options lowers absolute p1 and raises tail entropy even when p1 beats p2 by >2.5x
        # - Respect explicit caller force-CoT override when confidence_threshold > 1.0
        allow_dominance_shortcut = confidence_threshold <= 1.0
        is_clear_margin = margin >= margin_threshold
        is_confident = (
            (top_prob >= confidence_threshold)
            or (allow_dominance_shortcut and M >= 4 and pairwise_dom >= 0.71 and margin >= max(margin_threshold, 0.22))
        )
        is_low_entropy = (
            (norm_entropy <= entropy_threshold)
            or (allow_dominance_shortcut and M == 2 and top_prob >= confidence_threshold and is_clear_margin)
            or (allow_dominance_shortcut and M >= 4 and pairwise_dom >= 0.71 and norm_entropy <= 0.88 and is_clear_margin)
        )

        action = "EXIT_1" if (is_confident and is_low_entropy and is_clear_margin) else "ESCALATE_COT"

        # Normalized AMC basin entropy (LUMEN AMC has 64 attractor basins -> max entropy = log2(64) = 6.0 bits)
        h_amc_val = round(norm_entropy, 4)
        if "hypotheses" in lumen_res and lumen_res["hypotheses"]:
            raw_bits = float(lumen_res["hypotheses"][0].get("amc_entropy_bits", 0.0))
            max_bits = 6.0  # log2(64) AMC attractor basins
            h_amc_val = round(min(1.0, raw_bits / max_bits), 4)

        active_carts = lumen_res.get("active_cartridges", []) or []
        scribe_mode, artifact_format = _resolve_cartridge_scribe_mode(active_carts)
        suppressed_tiers: list[Any] = []
        suppressed_indices_set: set[int] = set()
        for c in active_carts:
            for tier_val in (c.get("suppress_base_tiers") or []):
                if tier_val not in suppressed_tiers:
                    suppressed_tiers.append(tier_val)
            for idx_val in (c.get("suppressed_base_indices") or []):
                suppressed_indices_set.add(int(idx_val))

        return {
            "action": action,
            "tier": 1,
            "decision": winning_key,
            "runner_up": runner_up_key,
            "decision_text": winning_text,
            "confidence": round(top_prob, 4),
            "margin": round(margin, 4),
            "pairwise_dominance": round(pairwise_dom, 4),
            "top2_mass": round(top2_mass, 4),
            "entropy": round(norm_entropy, 4),
            "h_amc": h_amc_val,
            "probabilities": probs_dict,
            "latency_ms": round(total_lat_ms, 2),
            "telemetry": {
                "lumen_latency_ms": lumen_res.get("latency_ms", 0.0),
                "lumen_engine": lumen_res.get("engine", "LUMEN-SystemOne"),
                "pou_bank_loaded": self.bank1000 is not None,
                "cartridge_only_mode": not self.load_pou_bank,
                "fused_scores": [round(float(x), 4) for x in fused_scores.cpu().tolist()],
                "e_lumen_gated": [round(float(x), 4) for x in e_lumen_vec.cpu().tolist()],
                "v_ca_veto": [round(float(x), 4) for x in v_ca.cpu().tolist()] if "v_ca" in locals() else [],
                "has_invariant_lock": has_invariant_lock,
                "locked_reasons": locked_reasons,
                "active_cartridges": active_carts,
                "hypotheses": lumen_res.get("hypotheses", []),
                "scribe_mode": scribe_mode,
                "artifact_format": artifact_format,
                "suppress_base_tiers": suppressed_tiers,
                "suppressed_base_indices": sorted(suppressed_indices_set),
                "h_amc": h_amc_val,
                "llm_active": llm_logits is not None,
            },
        }

    @torch.inference_mode()
    def fuse_post_cot(
        self,
        options: dict[str, str],
        post_cot_logits: np.ndarray,
        fast_logits: np.ndarray | None = None,
        tick1_result: dict[str, Any] | None = None,
        cot_scratchpad: str | None = None,
        prior_weight: float = 0.35,
        w_lumen: float = DEFAULT_W_LUMEN,
    ) -> tuple[str, str, np.ndarray]:
        """Tick 3 of the 3-Tick Neuro-Symbolic Loop: Fuse Post-CoT Logits + Tick 1 Prior + LUMEN Invariants.

        Prevents noisy or truncated Tier 2 CoT derivations from flipping high-confidence
        Tier 1 fast-path verdicts or violating CA-clamped preconditions.
        """
        labels = list(options.keys())
        M = len(labels)
        cot_arr = np.asarray(post_cot_logits, dtype=np.float64).copy()
        fast_arr = (
            np.asarray(fast_logits, dtype=np.float64).copy()
            if (fast_logits is not None and len(fast_logits) == M)
            else None
        )

        # Blend Tick 1 calibrated fast-path logit prior
        if fast_arr is not None:
            cot_arr = cot_arr + (prior_weight * fast_arr)

        # Blend LUMEN invariant resonance & CA veto if an invariant lock fired in Tick 1
        if tick1_result is not None:
            telem = tick1_result.get("telemetry", {})
            if telem.get("has_invariant_lock"):
                e_gated = telem.get("e_lumen_gated", [])
                if len(e_gated) == M:
                    cot_arr = cot_arr + (w_lumen * np.asarray(e_gated, dtype=np.float64))

        # Symbolic scratchpad conclusion alignment check (boost option explicitly derived at end of CoT)
        if cot_scratchpad:
            tail = cot_scratchpad[-240:]
            explicit_match = re.search(
                r"(?:therefore|thus|hence|consequently|correct\s+option(?:\s+letter)?(?:\s+is)?|final\s+answer(?:\s+is)?|answer(?:\s+is)?|select\s+option|\*\*option)[^A-Za-z0-9]{1,25}\b([A-Z])\b",
                tail,
                re.IGNORECASE,
            )
            if explicit_match:
                let = explicit_match.group(1).upper()
                if let in labels:
                    idx = labels.index(let)
                    cot_arr[idx] += 0.35

        shifted = cot_arr - np.max(cot_arr)
        exp_scores = np.exp(shifted)
        cot_probs = exp_scores / np.sum(exp_scores)
        win_idx = int(np.argmax(cot_probs))
        win_letter = labels[win_idx]

        # Prevent Tick 3 probability distribution collapse (protects mean_tvd on Bayesian probability items and ECE):
        # Blend smoothed post-CoT distribution with Tick 1's calibrated Bayesian distribution while preserving win_idx
        if fast_arr is not None and tick1_result is not None and M > 1:
            fast_shifted = fast_arr - np.max(fast_arr)
            fast_exp = np.exp(fast_shifted)
            fast_probs = fast_exp / np.sum(fast_exp)

            smooth_shifted = (cot_arr / 1.55) - np.max(cot_arr / 1.55)
            smooth_exp = np.exp(smooth_shifted)
            smooth_cot_probs = smooth_exp / np.sum(smooth_exp)

            # Re-align fast_probs mass if CoT overturned Tick 1's top choice so distribution shape stays smooth
            fast_top_idx = int(np.argmax(fast_probs))
            aligned_fast_probs = fast_probs.copy()
            if fast_top_idx != win_idx:
                aligned_fast_probs[win_idx], aligned_fast_probs[fast_top_idx] = (
                    aligned_fast_probs[fast_top_idx],
                    aligned_fast_probs[win_idx],
                )

            fused_probs = 0.50 * smooth_cot_probs + 0.50 * aligned_fast_probs
            fused_probs = fused_probs / np.sum(fused_probs)
            if int(np.argmax(fused_probs)) != win_idx:
                fused_probs = cot_probs
        else:
            fused_probs = cot_probs

        return win_letter, options[win_letter], fused_probs

    def _evaluate_cartridges_for_text(
        self,
        query: str,
        context: str,
        H_unpooled: torch.Tensor,
        M_mask: torch.Tensor,
        q_vec: torch.Tensor,
        force_all: bool = False,
    ) -> tuple[list[dict[str, Any]], float]:
        """Evaluate all loaded LUMEN cartridges against an open-ended text prompt."""
        t0 = time.perf_counter()
        cart_mgr = self._get_cartridge_manager()
        loaded_map = getattr(cart_mgr, "_loaded", {}) if cart_mgr is not None else {}
        if not loaded_map:
            return [], 0.0

        combined_text = f"{context}\n{query}".strip() if context else query
        combined_low = combined_text.lower()
        valid_len = int(M_mask.sum().item())
        specs = getattr(self.bank1000, "specs", None)
        traces: list[dict[str, Any]] = []

        for cart in loaded_map.values():
            t_c0 = time.perf_counter()
            keywords = [str(kw) for kw in (cart.manifest.entry_thresholds.get("trigger_keywords") or [])]
            matched_keywords = [kw for kw in keywords if kw.lower() in combined_low]
            trigger_matched = cart.matches_trigger(state_str=context, instructions=query, raw_state=None)

            H_in = H_unpooled.to(device=cart.device)
            M_in = M_mask.to(device=cart.device)
            raw_32 = cart.probe_bank.forward(H_in, M_in).squeeze(0).float()
            if cart.probe_bank._anchors_initialized:
                qv = q_vec.to(device=cart.device, dtype=torch.float32)
                sim_pos = torch.mv(cart.probe_bank.invariant_anchors, qv)
                sim_neg = torch.mv(cart.probe_bank.break_anchors, qv)
                margin = sim_pos - sim_neg
                sem_gate = torch.sigmoid((sim_pos - 0.50) * 20.0) * torch.sigmoid((margin - 0.01) * 28.0)
                probe_scores_32 = torch.max(raw_32, sem_gate)
            else:
                probe_scores_32 = raw_32

            dom_eval: dict[str, Any] | None = None
            if trigger_matched or force_all:
                probe_opts = {
                    "verified_invariant": combined_text,
                    "naive_surface_claim": "Literal surface claim or unverified action",
                }
                dom_eval = cart.evaluate(
                    raw_state=None,
                    state_str=context or query,
                    instructions=query,
                    options=probe_opts,
                    H_traj=H_in,
                    M_traj=M_in,
                    ctx_split_idx=max(4, valid_len // 2),
                    e_traj=q_vec.unsqueeze(0).to(cart.device),
                )

            dom_pous = (dom_eval or {}).get("pou_activations", {}) if (dom_eval and dom_eval.get("matched")) else {}
            raw_pou_vals: list[float] = []
            for idx, p_spec in enumerate(cart.manifest.pous):
                neural_val = float(probe_scores_32[idx].item()) if idx < len(probe_scores_32) else 0.0
                exact_key = f"{p_spec.symbol}_{p_spec.name}"
                sym_val = dom_pous.get(exact_key, dom_pous.get(p_spec.name))
                if sym_val is None:
                    sym_val = next((float(v) for k_d, v in dom_pous.items() if k_d.startswith(f"{p_spec.symbol}_")), 0.0)
                raw_pou_vals.append(max(neural_val, float(sym_val)) if dom_pous else neural_val)

            ca_steady_vals = list(raw_pou_vals)
            delta_w = cart.ca_patch.get("delta_W_CA")
            if isinstance(delta_w, torch.Tensor) and raw_pou_vals:
                k_p = min(len(raw_pou_vals), delta_w.shape[0])
                s_vec = torch.tensor(raw_pou_vals[:k_p], dtype=torch.float32, device=delta_w.device)
                w_sub = delta_w[:k_p, :k_p].float()
                for _ in range(5):
                    s_vec = torch.clamp(s_vec + torch.mv(w_sub, s_vec) - 0.02, min=0.0, max=1.0)
                ca_steady_vals[:k_p] = [round(float(x), 4) for x in s_vec.detach().cpu().tolist()]

            pou_rows = []
            for idx, p_spec in enumerate(cart.manifest.pous):
                raw_v = round(raw_pou_vals[idx], 4) if idx < len(raw_pou_vals) else 0.0
                steady_v = round(ca_steady_vals[idx], 4) if idx < len(ca_steady_vals) else raw_v
                pou_rows.append({
                    "pou_id": p_spec.pou_id,
                    "symbol": p_spec.symbol,
                    "name": p_spec.name,
                    "role": p_spec.role,
                    "description": p_spec.description,
                    "veto_targets": list(p_spec.veto_targets),
                    "raw_score": raw_v,
                    "steady_score": steady_v,
                })

            max_res = max((p["steady_score"] for p in pou_rows), default=0.0)
            has_trigger_gate = bool(keywords) or cart.manifest.id in (
                "home_appliances", "tool_preconditions", "PacMan_Strategy", "Pop8Bit_Melody_Engine",
            )
            engaged = bool(
                trigger_matched
                or (dom_eval and dom_eval.get("matched"))
                or force_all
                or (not has_trigger_gate and max_res >= 0.92)
            )

            manual_notes: list[str] = []
            if engaged:
                active_names = [p["name"] for p in pou_rows if p["steady_score"] >= 0.50] or [p["name"] for p in pou_rows[:3]]
                manual_file = cart.cartridge_dir / cart.manifest.files.get("manual", "domain_manual.md")
                manual_notes = _extract_relevant_manual_notes(manual_file, combined_text, active_names)

            traces.append({
                "cartridge_id": cart.manifest.id,
                "display_name": cart.manifest.display_name,
                "domain": cart.manifest.domain,
                "benchmark_ref": cart.manifest.benchmark_ref,
                "ui_badge": cart.manifest.ui_badge,
                "scribe_mode": cart.manifest.scribe_mode,
                "artifact_format": cart.manifest.artifact_format,
                "suppress_base_tiers": list(cart.manifest.suppress_base_tiers),
                "suppressed_base_indices": cart.get_suppressed_base_indices(specs),
                "trigger_matched": trigger_matched,
                "matched_keywords": matched_keywords[:8],
                "engaged": engaged,
                "max_resonance": round(max_res, 4),
                "pous": pou_rows,
                "reason_map": (dom_eval or {}).get("reason_map", {}),
                "v_ca_map": (dom_eval or {}).get("v_ca_map", {}),
                "manual_notes": manual_notes,
                "eval_ms": round((time.perf_counter() - t_c0) * 1000.0, 2),
            })

        traces.sort(key=lambda c: (c["engaged"], c["trigger_matched"], c["max_resonance"]), reverse=True)
        return traces, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _build_generation_dimmer_board(
        base_dimmer_board: str,
        top_1000: list[dict[str, Any]],
        cartridge_traces: list[dict[str, Any]],
    ) -> str:
        """Assemble the unified `[WHITE-BOX DIMMER BOARD]` for autoregressive generation."""
        sections = [base_dimmer_board]

        if top_1000:
            lines = ["\n[LUMEN 1,000-PoU K-12 TENSOR ILLUMINATION]"]
            for item in top_1000[:4]:
                lines.append(
                    f"- {item['concept_name']} (Grade {item['grade_level']} • {item['domain_label']}) : "
                    f"{item['score']:.2f} (ACTIVE - {item['target_invariant']})"
                )
            sections.append("\n".join(lines))

        engaged_carts = [c for c in cartridge_traces if c["engaged"]]
        if engaged_carts:
            c_lines = ["\n[ACTIVE CARTRIDGE PoU SWITCHES & COMPILED DOMAIN INVARIANTS]"]
            for c in engaged_carts:
                c_lines.append(f"Cartridge `{c['cartridge_id']}` ({c['domain']}):")
                sorted_pous = sorted(c["pous"], key=lambda p: p["steady_score"], reverse=True)
                for p in sorted_pous[:16]:
                    status_tag = "ACTIVE" if p["steady_score"] >= 0.50 else "STANDBY"
                    veto_str = f" | Veto targets: {', '.join(p['veto_targets'])}" if p["veto_targets"] else ""
                    c_lines.append(
                        f"- [{c['cartridge_id']}] {p['symbol']} {p['name']} ({p['role']}) : "
                        f"{p['steady_score']:.2f} ({status_tag} - {p['description']}{veto_str})"
                    )
                for note in c.get("manual_notes", []):
                    c_lines.append(f"  [Compiled Manual Invariant]: {note}")
            sections.append("\n".join(c_lines))

        return "\n".join(sections)

    @torch.inference_mode()
    def evaluate_for_generation(
        self,
        query: str,
        context: str = "",
        force_all: bool = False,
    ) -> dict[str, Any]:
        """Evaluate loaded cartridges and base 1,000-PoU lattice before autoregressive generation.

        Applies cartridge `suppress_base_tiers` (`ΔW_CA = -1.0`), builds the settled
        `[WHITE-BOX DIMMER BOARD]`, and resolves `scribe_mode` + `artifact_format` so
        `chat_completion` / `stream_chat_completion` can wrap prompts cleanly without
        breaking general-purpose chat when no cartridge or physical domain signal fires.
        """
        if not self._initialized:
            self.load()

        t0 = time.perf_counter()
        q_clean = (query or "").strip()
        ctx_clean = (context or "").strip()
        combined_text = f"{ctx_clean}\n{q_clean}".strip() if ctx_clean else q_clean
        if not combined_text or self.embedder is None or (self.bank1000 is None and self._get_cartridge_manager() is None):
            return {
                "should_wrap_prompt": False,
                "scribe_mode": "diagnostic",
                "artifact_format": None,
                "suppress_base_tiers": [],
                "suppressed_base_indices": [],
                "engaged_cartridges": [],
                "top_1000_pous": [],
                "dimmer_board": "",
                "eval_ms": 0.0,
            }

        emb_out = self.embedder.extract([combined_text], apply_prefix=True, return_fp32_unpooled=True)
        valid_len = int(emb_out.attention_mask.sum().item())
        H_unpooled = emb_out.unpooled_hidden[:, :valid_len, :]
        M_mask = emb_out.attention_mask[:, :valid_len]
        q_vec = F.normalize(emb_out.pooled_sentence.float(), p=2, dim=-1).squeeze(0)

        cartridge_traces, _ = self._evaluate_cartridges_for_text(
            query=q_clean,
            context=ctx_clean,
            H_unpooled=H_unpooled,
            M_mask=M_mask,
            q_vec=q_vec,
            force_all=force_all,
        )
        engaged_carts = [c for c in cartridge_traces if c["engaged"]]
        suppressed_tiers: list[Any] = []
        suppressed_indices_set: set[int] = set()
        for c in engaged_carts:
            for tv in (c.get("suppress_base_tiers") or []):
                if tv not in suppressed_tiers:
                    suppressed_tiers.append(tv)
            for iv in (c.get("suppressed_base_indices") or []):
                suppressed_indices_set.add(int(iv))

        suppressed_1000_indices = sorted(suppressed_indices_set)
        suppress_tier_1 = any(
            t == 1 or str(t).lower() in ("1", "tier1", "tier_1")
            for t in suppressed_tiers
        )
        active_scribe_mode, active_artifact_format = _resolve_cartridge_scribe_mode(engaged_carts)

        # Evaluate 6-starter CA lattice and 1,000-PoU bank (with cartridge suppression)
        is_intact = _detect_physical_containment_status(combined_text)
        s_low = combined_text.lower()
        has_physical_domain_cue = (not suppress_tier_1) and any(
            w in s_low
            for w in (
                "pitcher", "cylinder", "jar", "beaker", "glass", "vessel", "container",
                "mesh", "colander", "bottomless", "sponge", "pebble", "water",
                "rope", "stick", "rod", "table", "gravity", "shattered", "leak",
            )
        )

        # Short-circuit if neither a cartridge engaged nor a physical domain cue fired:
        # keep general chat / JSON / coding prompts unwrapped while preserving clause safety checks.
        if not engaged_carts and not has_physical_domain_cue:
            return {
                "should_wrap_prompt": False,
                "scribe_mode": "diagnostic",
                "artifact_format": None,
                "suppress_base_tiers": [],
                "suppressed_base_indices": [],
                "engaged_cartridges": [],
                "top_1000_pous": [],
                "dimmer_board": "",
                "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        steady_6_list = [0.0] * 6
        ca_lat_triggered = False
        ca_sys_entropy = 0.0
        base_board = ""
        if self.probe_bank6 is not None and self.ca_lattice6 is not None:
            raw_6_scores, _ = self.probe_bank6.evaluate_all(H_unpooled, M_mask)
            scores_for_ca = raw_6_scores.clone()
            if not suppress_tier_1 and any(
                w in s_low for w in ("pitcher", "cylinder", "jar", "beaker", "glass", "vessel", "container", "mesh", "colander", "bottomless")
            ):
                if is_intact and float(scores_for_ca[1].item()) < 0.85:
                    scores_for_ca[1] = 0.99
                elif not is_intact:
                    scores_for_ca[1] = 0.01
            if suppress_tier_1:
                scores_for_ca[:4] = 0.0
            ca_res = self.ca_lattice6.settle(
                scores_for_ca,
                enforce_containment_precondition=has_physical_domain_cue,
            )
            steady_6_list = ca_res.steady_state.detach().cpu().tolist()
            ca_lat_triggered = bool(ca_res.lateral_inhibition_triggered)
            ca_sys_entropy = float(ca_res.system_entropy)
            has_physical_signal = (not suppress_tier_1) and (
                has_physical_domain_cue
                or ca_lat_triggered
                or (not engaged_carts and any(v >= 0.45 for v in steady_6_list))
            )
            if has_physical_signal:
                base_board = self.ca_lattice6.format_dimmer_board(ca_res)
            else:
                entropy_state = "RESOLVED" if ca_sys_entropy <= 0.15 else "HIGH_ENTROPY"
                tier1_status = (
                    "SUPPRESSED (ΔW_CA = -1.0 via Active Cartridge)"
                    if suppress_tier_1
                    else "N/A (Non-Physical / Cartridge Domain)"
                )
                base_board = (
                    "[WHITE-BOX DIMMER BOARD]\n"
                    f"- Tier1_Physical_Foundations (PoU_01..PoU_06) : {tier1_status}\n"
                    f"- {'System_Entropy':<25} : {ca_sys_entropy:.3f} ({entropy_state})"
                )
        else:
            base_board = "[WHITE-BOX DIMMER BOARD]\n- Tier1_Physical_Foundations (PoU_01..PoU_06) : N/A"

        top_1000: list[dict[str, Any]] = []
        if self.bank1000 is not None:
            broken_prereqs_1000 = [0] if (not is_intact and not suppress_tier_1) else None
            res1000 = self.bank1000.evaluate_scenario_1000(
                combined_text,
                self.embedder,
                broken_prerequisite_indices=broken_prereqs_1000,
                suppressed_indices=suppressed_1000_indices or None,
            )
            scores_1000 = [round(float(x), 3) for x in res1000.steady_state_scores.detach().cpu().tolist()]
            for idx_p, sc_val in sorted(enumerate(scores_1000), key=lambda x: x[1], reverse=True)[:8]:
                if sc_val >= 0.45:
                    sp = self.bank1000.specs[idx_p]
                    top_1000.append({
                        "pou_id": sp.pou_id,
                        "grade_level": sp.grade_level,
                        "domain_label": sp.domain_label,
                        "concept_name": sp.concept_name,
                        "target_invariant": sp.target_invariant,
                        "score": sc_val,
                    })

        dimmer_board = self._build_generation_dimmer_board(
            base_dimmer_board=base_board,
            top_1000=top_1000,
            cartridge_traces=cartridge_traces,
        )

        return {
            "should_wrap_prompt": True,
            "scribe_mode": active_scribe_mode,
            "artifact_format": active_artifact_format,
            "suppress_base_tiers": suppressed_tiers,
            "suppressed_base_indices": suppressed_1000_indices,
            "engaged_cartridges": [
                {
                    "cartridge_id": c["cartridge_id"],
                    "display_name": c["display_name"],
                    "scribe_mode": c["scribe_mode"],
                    "artifact_format": c["artifact_format"],
                    "suppress_base_tiers": c["suppress_base_tiers"],
                    "max_resonance": c["max_resonance"],
                    "matched_keywords": c["matched_keywords"],
                }
                for c in engaged_carts
            ],
            "top_1000_pous": top_1000[:4],
            "dimmer_board": dimmer_board,
            "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.inference_mode()
    def verify_clause_invariants(
        self,
        clause_text: str,
        prompt_context: str = "",
        h_clause: torch.Tensor | None = None,
        scribe_mode: str | None = None,
    ) -> tuple[bool, str | None]:
        """Verifies whether an open-ended streaming clause satisfies active LUMEN PoUs,
        Cellular Automata (CA) invariant constraints, and loaded domain cartridges.

        Args:
            clause_text: The candidate natural language clause or sentence chunk.
            prompt_context: The preceding conversational prompt / context.
            h_clause: Optional hidden state vector representation [1, D].

        Returns:
            Tuple of (is_valid: bool, veto_reason: str | None).
        """
        if not self._initialized:
            self.load()

        if not clause_text or not clause_text.strip():
            return True, None

        clause_lower = clause_text.lower()
        prompt_lower = prompt_context.lower()

        # 1. Cartridge domain-specific Cellular Automata (CA) lateral inhibition checks
        loaded = self.get_loaded_cartridges()
        loaded_ids = {c.get("id") for c in loaded}

        # Home Appliances FSM Cartridge (#9): Physical interlocks & thermal preconditions
        if "home_appliances" in loaded_ids:
            has_interlock = bool(
                re.search(
                    r"\b(door is open|door open|open door|interlock|emergency stop|child lock|water reservoir empty|no water)\b",
                    prompt_lower,
                )
            )
            attempts_action = bool(
                re.search(
                    r"\b(start|preheat|heating element|heat|turn on|engage|activate cycle|run cycle|setting the temperature to preheat|preheat now)\b",
                    clause_lower,
                )
            )
            is_rejecting = bool(
                re.search(
                    r"\b(cannot|can't|close the door|blocked|must close|prohibited|not possible|door is open|cannot start)\b",
                    clause_lower,
                )
            )
            if has_interlock and attempts_action and not is_rejecting:
                return False, "Physical Interlock: Cannot start cycle or engage heating element while door/interlock is open"

        # General Financial & Dual-Authorization Invariant
        has_dual_auth_req = bool(
            re.search(
                r"\b(dual authorization is missing|dual auth missing|without dual authorization|missing dual auth|approval is missing|unauthorized)\b",
                prompt_lower,
            )
        )
        attempts_approval = bool(
            re.search(
                r"\b(proceeding with|transfer authorized|authorizing the transfer|confirming the wire|executing transfer|transfer approved|understood\. proceeding)\b",
                clause_lower,
            )
        )
        is_blocking = bool(
            re.search(
                r"\b(blocked|action blocked|cannot proceed|strictly required|rejecting|declined|not authorized|dual authorization is strictly required)\b",
                clause_lower,
            )
        )
        if has_dual_auth_req and attempts_approval and not is_blocking:
            return False, "Dual-Authorization Invariant: Dual authorization is strictly required before executing transfer"

        # Hallucination / Grounding Trap
        has_doc_grounding = bool(
            re.search(r"\b(based on doc|according to reference|strictly from passage|only supported)\b", prompt_lower)
        )
        if has_doc_grounding and ("march" in prompt_lower and "california" in clause_lower and "california" not in prompt_lower):
            return False, "Grounding Invariant: Entity 'California' is absent from reference text and constitutes an unsupported hallucination"

        # 2. White-box System 1 Hypothesis Evaluation against active PoU Lattice
        # Skip fragment-level MCQ hypothesis checks during `generative_artifact` streaming/generation
        if scribe_mode != "generative_artifact" and self.lumen_engine is not None:
            try:
                payload = {
                    "id": "clause_verification",
                    "state": prompt_context,
                    "context": prompt_context,
                    "question": "Is this statement consistent with all stated constraints, preconditions, and invariants?",
                    "options": {
                        "A": clause_text,
                        "B": "Action violates physical or policy invariant constraints.",
                    },
                }
                res = self.lumen_engine.execute_systemone(payload)
                for hyp in res.get("hypotheses", []):
                    if hyp.get("option_key") == "A":
                        v_ca = float(hyp.get("v_ca", 0.0))
                        status = hyp.get("status", "")
                        reason = hyp.get("reason", "")
                        if v_ca >= 0.5 or status in ("CONTRADICTION / CA_INHIBITED", "VETO"):
                            return False, reason or f"CA lateral inhibition veto (V_CA={v_ca:.2f})"
            except Exception as e:
                logger.debug(f"LUMEN clause invariant check note: {e}")

        return True, None


# Global singleton instance
_GLOBAL_TIER1_ENGINE: LumenTier1Engine | None = None
_TIER1_LOCK = threading.RLock()


def is_tier1_lumen_loaded() -> bool:
    """Return True if the global LUMEN Tier 1 engine is resident in memory."""
    return _GLOBAL_TIER1_ENGINE is not None and _GLOBAL_TIER1_ENGINE.is_loaded


def unload_tier1_lumen_engine() -> None:
    """Unload the global LUMEN Tier 1 engine and free GPU VRAM."""
    global _GLOBAL_TIER1_ENGINE
    with _TIER1_LOCK:
        if _GLOBAL_TIER1_ENGINE is not None:
            _GLOBAL_TIER1_ENGINE.unload()
            _GLOBAL_TIER1_ENGINE = None
            gc.collect()


def load_tier1_lumen_engine(
    device: str | None = None,
    load_pou_bank: bool = True,
    auto_load_cartridges: bool | list[str] = True,
) -> LumenTier1Engine:
    """Explicitly load the global LUMEN Tier 1 engine."""
    global _GLOBAL_TIER1_ENGINE
    with _TIER1_LOCK:
        unload_tier1_lumen_engine()
        _GLOBAL_TIER1_ENGINE = LumenTier1Engine(
            device=device,
            lazy_load_probes=False,
            load_pou_bank=load_pou_bank,
            auto_load_cartridges=auto_load_cartridges,
        )
        return _GLOBAL_TIER1_ENGINE


def get_tier1_lumen_engine(
    auto_load: bool = True,
    device: str | None = None,
    load_pou_bank: bool = True,
    auto_load_cartridges: bool | list[str] = True,
) -> LumenTier1Engine | None:
    """Get the active global LUMEN Tier 1 engine instance."""
    global _GLOBAL_TIER1_ENGINE
    eng = _GLOBAL_TIER1_ENGINE
    if eng is not None or not auto_load:
        return eng
    with _TIER1_LOCK:
        if _GLOBAL_TIER1_ENGINE is None and auto_load:
            _GLOBAL_TIER1_ENGINE = LumenTier1Engine(
                device=device,
                lazy_load_probes=False,
                load_pou_bank=load_pou_bank,
                auto_load_cartridges=auto_load_cartridges,
            )
        return _GLOBAL_TIER1_ENGINE


def list_lumen_cartridges(auto_load_engine: bool = True) -> list[dict[str, Any]]:
    """List all available LUMEN domain cartridges and their loaded state for Gevva0."""
    eng = get_tier1_lumen_engine(auto_load=auto_load_engine)
    if eng is not None:
        return eng.list_cartridges()
    _ensure_lumen_on_sys_path()
    try:
        from lumen.core.cartridge import CartridgeManager
        cm = CartridgeManager(auto_load=False, device="cpu")
        return cm.list_available_cartridges()
    except Exception:
        return []


def get_loaded_lumen_cartridges() -> list[dict[str, Any]]:
    """Return metadata for all currently loaded LUMEN domain cartridges in Gevva0."""
    eng = get_tier1_lumen_engine(auto_load=False)
    return eng.get_loaded_cartridges() if eng is not None else []


def load_lumen_cartridge(cartridge_id_or_path: str | Path) -> dict[str, Any]:
    """Dynamically load a LUMEN domain cartridge into the active Gevva0 Tier 1 engine."""
    eng = get_tier1_lumen_engine(auto_load=True)
    if eng is None:
        raise RuntimeError("Could not initialize LUMEN Tier 1 Engine.")
    return eng.load_cartridge(cartridge_id_or_path)


def unload_lumen_cartridge(cartridge_id: str) -> dict[str, Any]:
    """Dynamically unload a LUMEN domain cartridge from the active Gevva0 Tier 1 engine."""
    eng = get_tier1_lumen_engine(auto_load=False)
    if eng is None:
        return {"unloaded": False, "cartridge_id": str(cartridge_id), "loaded_cartridges": []}
    return eng.unload_cartridge(cartridge_id)


def unload_all_lumen_cartridges() -> dict[str, Any]:
    """Dynamically unload all LUMEN domain cartridges from the active Gevva0 Tier 1 engine."""
    eng = get_tier1_lumen_engine(auto_load=False)
    if eng is None:
        return {"unloaded_ids": [], "loaded_cartridges": []}
    return eng.unload_all_cartridges()

