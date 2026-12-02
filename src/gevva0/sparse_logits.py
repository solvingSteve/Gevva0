"""
Native Sparse Logit Projection ("Micro-Head Scoring") via llama_set_sparse_output.

Eliminates the full-vocabulary output projection tax during Tier 1 Fast-Path and
Cyclic KV-Branching inference by projecting the final hidden state against only a
compact K=64 micro-head containing the 52 candidate option tokens (' A'..' Z' and 'A'..'Z').

Works across any LLM architecture (Gemma 4, Qwen 3/3.5, Llama 3/4, DeepSeek, Mistral, etc.)
when built with the native `llama_set_sparse_output` C API. Safely falls back to
full-vocabulary scoring when running on a stock llama-cpp-python wheel.

When Tier 2 Chain-of-Thought (CoT), post-verdict audit extraction, or autoregressive
chat completion runs, the full-vocabulary output head is transparently restored via
`full_vocab_scope()`.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
from pathlib import Path
from typing import Any

import llama_cpp.llama_cpp as lc
import numpy as np

from .config import LETTERS


def has_native_sparse_output() -> bool:
    """Return True iff the loaded llama shared library exports llama_set_sparse_output and llama_n_logits."""
    fn_set = getattr(lc, "llama_set_sparse_output", None)
    fn_n_logits = getattr(lc, "llama_n_logits", None)
    if not callable(fn_set) or not callable(fn_n_logits):
        return False
    if getattr(fn_set, "_is_missing_optional_ctypes_stub", False):
        return False
    if getattr(fn_n_logits, "_is_missing_optional_ctypes_stub", False):
        return False
    return True


def is_gemma4_model(llm: Any = None, model_path: str | Path | None = None) -> bool:
    """Auto-detect whether the loaded LLM or model path is a Gemma 4 architecture model."""
    if llm is not None:
        meta = getattr(llm, "metadata", None)
        if isinstance(meta, dict):
            arch = str(meta.get("general.architecture", "")).strip().lower()
            if arch == "gemma4":
                return True
            gen_name = str(meta.get("general.name", "")).strip().lower()
            if "gemma-4" in gen_name or "gemma4" in gen_name or "gemma 4" in gen_name:
                return True

    if model_path is not None:
        s = str(model_path).lower()
        if "gemma-4" in s or "gemma4" in s or "gemma_4" in s:
            return True

    return False


def resolve_sparse_logit_proj_flag(
    sparse_logit_proj: bool | str | None,
    llm: Any = None,
    model_path: str | Path | None = None,
) -> bool:
    """Resolve sparse_logit_proj setting ('auto', True, False) into a boolean.

    In 'auto' / None mode, enables Sparse Logit Projection for ANY model architecture
    when the native `llama_set_sparse_output` C API is available (and disables it on
    stock llama-cpp-python wheels lacking native sparse projection).
    """
    if isinstance(sparse_logit_proj, bool):
        return sparse_logit_proj
    if sparse_logit_proj is not None:
        val = str(sparse_logit_proj).strip().lower()
        if val in ("true", "1", "yes", "on", "enabled", "enable"):
            return True
        if val in ("false", "0", "no", "off", "disabled", "disable"):
            return False

    return has_native_sparse_output()


class SparseLogitProjector:
    """Manages native K=64 Micro-Head output projection via `llama_set_sparse_output`."""

    MICRO_HEAD_K = 64

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.active = False
        self.supported = False
        self.n_vocab: int = int(llm.n_vocab())
        self.k_rows: int = self.MICRO_HEAD_K
        self.label_to_micro_idx: dict[str, tuple[int, int]] = {}
        self.candidate_token_ids: list[int] = []

        self._ctx_ptr: int = 0
        self._c_token_ids: Any = None

        self._initialize()

    def _initialize(self) -> None:
        if not has_native_sparse_output():
            return

        ctx_obj = getattr(self.llm, "_ctx", None)
        ctx_ptr = getattr(ctx_obj, "ctx", None)
        if not isinstance(ctx_ptr, int) or ctx_ptr == 0:
            return

        if self.n_vocab <= self.k_rows:
            return

        cand_ids: list[int] = []
        label_map: dict[str, tuple[int, int]] = {}
        for i, ch in enumerate(LETTERS):
            toks_sp = self.llm.tokenize(f" {ch}".encode("utf-8"), add_bos=False)
            toks_no = self.llm.tokenize(ch.encode("utf-8"), add_bos=False)
            if not toks_sp or not toks_no:
                return
            tok_sp = int(toks_sp[0])
            tok_no = int(toks_no[0])
            if not (0 <= tok_sp < self.n_vocab and 0 <= tok_no < self.n_vocab):
                return
            idx_sp = 2 * i
            idx_no = 2 * i + 1
            cand_ids.append(tok_sp)
            cand_ids.append(tok_no)
            label_map[ch] = (idx_sp, idx_no)

        padded_ids = cand_ids + [cand_ids[0]] * (self.k_rows - len(cand_ids))
        c_token_ids = (lc.llama_token * self.k_rows)(*padded_ids)

        rc = int(lc.llama_set_sparse_output(ctx_ptr, c_token_ids, self.k_rows))
        if rc != 0:
            return

        self._ctx_ptr = ctx_ptr
        self._c_token_ids = c_token_ids
        self.candidate_token_ids = cand_ids
        self.label_to_micro_idx = label_map
        self.supported = True
        self.active = True

    def activate(self) -> None:
        """Enable compact K=64 Micro-Head projection in llama_context."""
        if not self.supported or self.active or self._c_token_ids is None:
            return
        ctx_ptr = getattr(getattr(self.llm, "_ctx", None), "ctx", None) or self._ctx_ptr
        if not ctx_ptr:
            return
        rc = int(lc.llama_set_sparse_output(ctx_ptr, self._c_token_ids, self.k_rows))
        if rc == 0:
            self.active = True

    def deactivate(self) -> None:
        """Restore full-vocabulary projection in llama_context."""
        if not self.supported or not self.active:
            return
        ctx_ptr = getattr(getattr(self.llm, "_ctx", None), "ctx", None) or self._ctx_ptr
        if ctx_ptr:
            lc.llama_set_sparse_output(ctx_ptr, None, 0)
        self.active = False

    @contextlib.contextmanager
    def full_vocab_scope(self):
        """Temporarily restore full-vocabulary output projection for token generation (CoT / chat / audit)."""
        was_active = self.active
        if was_active:
            self.deactivate()
        try:
            yield
        finally:
            if was_active:
                self.activate()

    def can_score_labels(self, labels: list[str]) -> bool:
        return self.supported and self.active and all(lbl in self.label_to_micro_idx for lbl in labels)

    def get_branch_output_id(self, tok_idx: int) -> int:
        """Return the compact output row index (0..n_outputs-1) for batch token `tok_idx`."""
        ctx_ptr = self.llm._ctx.ctx
        base_ptr = lc.llama_get_logits(ctx_ptr)
        ith_ptr = lc.llama_get_logits_ith(ctx_ptr, tok_idx)
        diff_bytes = ctypes.cast(ith_ptr, ctypes.c_void_p).value - ctypes.cast(base_ptr, ctypes.c_void_p).value
        stride = int(lc.llama_n_logits(ctx_ptr)) if has_native_sparse_output() else (
            self.k_rows if self.active else self.n_vocab
        )
        if stride <= 0:
            stride = self.k_rows if self.active else self.n_vocab
        return int(diff_bytes // (stride * 4))

    def get_micro_logits(self, branch_out_id: int = 0) -> np.ndarray:
        """Return the K=64 float logits for output `branch_out_id`."""
        ctx_ptr = self.llm._ctx.ctx
        base_ptr = lc.llama_get_logits(ctx_ptr)
        branch_addr = ctypes.cast(base_ptr, ctypes.c_void_p).value + branch_out_id * self.k_rows * 4
        branch_ptr = ctypes.cast(branch_addr, ctypes.POINTER(ctypes.c_float))
        return np.ctypeslib.as_array(branch_ptr, shape=(self.k_rows,)).astype(np.float64)

    def extract_marginalized_logits(self, labels: list[str], branch_out_id: int = 0) -> np.ndarray:
        """Compute logsumexp(logit(' X'), logit('X')) for each label in `labels` from the K=64 micro-head."""
        micro = self.get_micro_logits(branch_out_id=branch_out_id)
        out = np.empty(len(labels), dtype=np.float64)
        for i, lbl in enumerate(labels):
            idx_sp, idx_no = self.label_to_micro_idx[lbl]
            l_sp = float(micro[idx_sp])
            l_no = float(micro[idx_no])
            m = l_sp if l_sp >= l_no else l_no
            out[i] = m + math.log(math.exp(l_sp - m) + math.exp(l_no - m))
        return out
