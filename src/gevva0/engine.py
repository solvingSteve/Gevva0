from __future__ import annotations
import base64
import ctypes
import inspect
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.request

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
import llama_cpp
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler, Jinja2ChatFormatter, MTMDChatHandler
import numpy as np

from .calibration import TemperatureCalibrator, calibrate_model, softmax
from .debias import debiased_cyclic_evaluate
from .config import (
    DEFAULT_COT_MAX_TOKENS,
    DEFAULT_COT_PROMPT,
    DEFAULT_COT_TEMP,
    DEFAULT_COT_THRESHOLD,
    DEFAULT_KV_BRANCHING,
    DEFAULT_KV_BRANCHING_MIN_TOKENS,
    LETTERS,
    _load_llm_config,
    detect_mmproj_variant,
    find_model_calibration_path,
    PROJECT_ROOT,
    resolve_calibration_path,
    resolve_cot_prompt,
    resolve_llm_kwargs,
    resolve_mmproj_path,
    resolve_model_path,
    resolve_n_ctx,
    update_config_calibration,
)
from .prompt_formats import (
    collect_stop_tokens,
    detect_prompt_format,
    get_turn_wrappers,
)
from .rules import Tier0Action
from .schema import DecisionEvidence, DecisionResponse
from .sparse_logits import (
    SparseLogitProjector,
    is_gemma4_model,
    resolve_sparse_logit_proj_flag,
)


def load_image_bytes(image: str | bytes | Path) -> bytes:
    """Resolve an image from bytes, Path, file path, data URI, URL, or raw base64."""
    if isinstance(image, bytes):
        return image
    if isinstance(image, Path):
        return image.read_bytes()
    if isinstance(image, str):
        image_str = image.strip()
        if image_str.startswith("data:"):
            # Data URI: data:image/png;base64,....
            parts = image_str.split(",", 1)
            b64_data = parts[1] if len(parts) > 1 else parts[0]
            return base64.b64decode(b64_data)
        if image_str.startswith("http://") or image_str.startswith("https://"):
            req = urllib.request.Request(image_str, headers={"User-Agent": "Gevva0-Vision/1.0"})
            with urllib.request.urlopen(req) as resp:
                return resp.read()
        candidate_paths = [
            Path(image_str),
            PROJECT_ROOT / image_str,
            PROJECT_ROOT / "benchmarks" / image_str,
            PROJECT_ROOT / "tests" / image_str,
            PROJECT_ROOT / "benchmarks" / "fixtures" / Path(image_str).name,
            PROJECT_ROOT / "fixtures" / Path(image_str).name,
        ]
        for p_cand in candidate_paths:
            try:
                if p_cand.is_file():
                    return p_cand.read_bytes()
            except Exception:
                pass
        # Fallback: check if it is raw base64 string
        try:
            decoded = base64.b64decode(image_str)
            if len(decoded) > 8 and (
                decoded.startswith(b"\x89PNG")
                or decoded.startswith(b"\xff\xd8\xff")
                or decoded.startswith(b"GIF8")
                or decoded.startswith(b"RIFF")
                or decoded.startswith(b"BM")
            ):
                return decoded
        except Exception:
            pass
    raise ValueError(f"Unable to load image from input: {str(image)[:80]}")


_UNSET = object()


class ReentrantCrossThreadLock:
    """Thread-safe re-entrant lock permitting cross-thread release during generator finalization / GC.
    
    Standard threading.RLock raises `RuntimeError: cannot release un-acquired lock`
    if a generator yields mid-stream, is abandoned (e.g. client disconnect / page navigation),
    and is subsequently garbage collected on a different worker/main thread.
    This lock allows re-entrancy on the calling thread while safely permitting cleanup
    from any thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: int | None = None
        self._count: int = 0
        self._state_lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        with self._state_lock:
            if self._owner == me:
                self._count += 1
                return True

        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            with self._state_lock:
                self._owner = me
                self._count = 1
        return acquired

    def release(self) -> None:
        with self._state_lock:
            if self._count <= 0:
                return
            self._count -= 1
            if self._count == 0:
                self._owner = None
                try:
                    self._lock.release()
                except RuntimeError:
                    pass

    def __enter__(self) -> "ReentrantCrossThreadLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class GemmaDecisionEngine:
    def __init__(
        self,
        model_path: str | None = None,
        mmproj_path: str | Path | None | object = _UNSET,
        n_ctx: int | None = None,
        n_gpu_layers: int = -1,
        flash_attn: bool = True,
        verbose: bool = False,
        calibrator: TemperatureCalibrator | None = None,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        type_k: int | None = None,
        type_v: int | None = None,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
        sparse_logit_proj: bool | str | None = "auto",
    ):
        self.model_path = str(resolve_model_path(model_path))
        if mmproj_path is _UNSET:
            from .config import get_active_profile
            prof = get_active_profile()
            model_sec = prof.get("model", {})
            if "mmproj_path" in model_sec and (
                model_sec["mmproj_path"] is None or str(model_sec["mmproj_path"]).lower() in ("none", "null", "false", "")
            ):
                resolved_mmproj = None
            else:
                resolved_mmproj = resolve_mmproj_path(self.model_path)
        elif mmproj_path is not None and str(mmproj_path).lower() not in ("none", "null", "false", ""):
            resolved_mmproj = resolve_mmproj_path(mmproj_path)
        else:
            resolved_mmproj = None

        self.mmproj_path = str(resolved_mmproj) if resolved_mmproj else None
        self.mmproj_variant = detect_mmproj_variant(self.mmproj_path) if self.mmproj_path else None
        self.model_name = Path(self.model_path).name if self.model_path else "model"
        self.n_ctx = n_ctx or resolve_n_ctx()
        self._lock = ReentrantCrossThreadLock()
        self.chat_handler: MTMDChatHandler | None = None
        self.tier0 = None
        self.tier1_lumen = None
        self._label_tok_cache: dict[str, tuple[int, int]] = {}
        self.sparse_projector: SparseLogitProjector | None = None
        self.is_gemma4: bool = False
        self._prompt_format: str = "gemma4"

        # Prompt caching state (Solution A: KV-cache prefix retention)
        self._cached_prefix_tokens: list[int] | None = None
        self._cached_prefix_len: int = 0
        self._prefix_ingested: bool = False

        print(f"[config] context size: n_ctx={self.n_ctx}")
        print(f"Loading model from {self.model_path} ...")

        # Initialize multimodal projector handler if available
        if self.mmproj_path and Path(self.mmproj_path).is_file():
            try:
                variant_tag = f" [{self.mmproj_variant}]" if self.mmproj_variant else ""
                print(f"[vision] attaching multimodal projector{variant_tag} from {self.mmproj_path}")
                self.chat_handler = MTMDChatHandler(clip_model_path=self.mmproj_path)
            except Exception as exc:
                print(f"[vision] warning: failed to initialize multimodal chat handler ({exc}); running text-only")
                self.chat_handler = None
        else:
            print("[vision] multimodal projector disabled; running text-only")

        # Build optional kwargs only when a value was provided
        extra_kwargs: dict = {}
        if n_batch is not None:
            extra_kwargs["n_batch"] = n_batch
        if n_ubatch is not None:
            extra_kwargs["n_ubatch"] = n_ubatch

        # Default to native FP16 (GGML_TYPE_F16 = 1) for KV cache if not explicitly specified
        resolved_type_k = 1 if type_k is None else type_k
        resolved_type_v = 1 if type_v is None else type_v
        extra_kwargs["type_k"] = resolved_type_k
        extra_kwargs["type_v"] = resolved_type_v

        if n_gpu_layers == -1:
            # All layers are GPU-offloaded; cap host worker threads to avoid oversubscribing tiny CPU ops
            default_threads = min(2, os.cpu_count() or 1)
            extra_kwargs["n_threads"] = int(n_threads) if n_threads is not None else default_threads
            extra_kwargs["n_threads_batch"] = (
                int(n_threads_batch) if n_threads_batch is not None else default_threads
            )
        else:
            if n_threads is not None:
                extra_kwargs["n_threads"] = int(n_threads)
            if n_threads_batch is not None:
                extra_kwargs["n_threads_batch"] = int(n_threads_batch)

        import llama_cpp.llama_cpp as _llama_cpp_mod

        cfg = _load_llm_config() or {}
        try:
            max_parallel = int(_llama_cpp_mod.llama_max_parallel_sequences())
        except Exception:
            max_parallel = 8
        cfg_n_seq = cfg.get("n_seq_max") if isinstance(cfg, dict) else None
        target_n_seq_max = min(
            int(cfg_n_seq) if cfg_n_seq is not None else min(32, max_parallel),
            max_parallel,
        )
        target_kv_unified = bool(cfg.get("kv_unified", True)) if isinstance(cfg, dict) else True

        def _create_llama(extra: dict) -> Llama:
            try:
                return Llama(
                    model_path=self.model_path,
                    n_ctx=self.n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    logits_all=False,
                    flash_attn=flash_attn,
                    verbose=verbose,
                    chat_handler=self.chat_handler,
                    **extra,
                )
            except Exception as exc:
                if flash_attn:
                    print(f"flash_attn init failed ({exc}); retrying without flash_attn")
                    return Llama(
                        model_path=self.model_path,
                        n_ctx=self.n_ctx,
                        n_gpu_layers=n_gpu_layers,
                        logits_all=False,
                        flash_attn=False,
                        verbose=verbose,
                        chat_handler=self.chat_handler,
                        **extra,
                    )
                raise

        llama_sig = inspect.signature(Llama.__init__).parameters
        if "n_seq_max" in llama_sig and "kv_unified" in llama_sig:
            extra_kwargs["n_seq_max"] = target_n_seq_max
            extra_kwargs["kv_unified"] = target_kv_unified
            self.llm = _create_llama(extra_kwargs)
        else:
            # Fallback for unpatched stock llama-cpp-python wheels
            orig_default_params = _llama_cpp_mod.llama_context_default_params

            def _custom_default_params():
                p = orig_default_params()
                p.n_seq_max = target_n_seq_max
                p.kv_unified = target_kv_unified
                return p

            _llama_cpp_mod.llama_context_default_params = _custom_default_params
            try:
                self.llm = _create_llama(extra_kwargs)
            finally:
                _llama_cpp_mod.llama_context_default_params = orig_default_params

        # Warm up multimodal context if handler is present
        if self.chat_handler is not None:
            try:
                self.chat_handler._init_mtmd_context(self.llm)
                print(f"[vision] multimodal projector context initialized successfully (CUDA0)")
            except Exception as exc:
                print(f"[vision] warning: mtmd projector warmup failed ({exc}) - model may have dimension mismatch")
                self.chat_handler = None

        self._prompt_format = detect_prompt_format(self.llm, self.model_path)
        self.calibrator = calibrator
        self.warmup()

        # Auto-detect architecture and configure native Sparse Logit Projection ("Micro-Head Scoring")
        self.is_gemma4 = is_gemma4_model(self.llm, self.model_path)
        want_sparse = resolve_sparse_logit_proj_flag(
            sparse_logit_proj, llm=self.llm, model_path=self.model_path
        )
        if want_sparse:
            try:
                proj = SparseLogitProjector(self.llm)
                if proj.supported:
                    self.sparse_projector = proj
                    meta = getattr(self.llm, "metadata", None) or {}
                    arch_label = (
                        meta.get("general.architecture")
                        if isinstance(meta, dict)
                        else None
                    ) or ("gemma4" if self.is_gemma4 else "llm")
                    reduction_pct = 100.0 * (1.0 - (proj.k_rows / proj.n_vocab))
                    print(
                        f"[sparse-logits] Native Micro-Head Scoring enabled for {arch_label} "
                        f"(K={proj.k_rows} vs V={proj.n_vocab}, {reduction_pct:.2f}% output projection reduction)"
                    )
            except Exception as exc:
                print(f"[sparse-logits] warning: failed to initialize Micro-Head projector ({exc}); using full vocab")

    def warmup(self) -> None:
        """Warm up CUDA kernels and KV cache so the first request does not suffer cold start latency."""
        try:
            with self._lock:
                bos = int(self.llm.token_bos())
                self.llm.reset()
                self.llm._ctx.kv_cache_clear()
                self.llm.eval([bos])
                self.llm.reset()
                self.llm._ctx.kv_cache_clear()

                # If multimodal vision projector is active, warm up vision encoder & mtmd chunks
                if self.has_vision and self.chat_handler is not None:
                    try:
                        import io
                        from PIL import Image
                        t_vw = time.perf_counter()
                        buf = io.BytesIO()
                        Image.new("RGB", (64, 64), color="gray").save(buf, format="PNG")
                        dummy_bytes = buf.getvalue()
                        self._eval_multimodal(
                            context="warmup",
                            options={"A": "Warmup Option A", "B": "Warmup Option B"},
                            image_bytes_list=[dummy_bytes],
                        )
                        self.llm.reset()
                        self.llm._ctx.kv_cache_clear()
                        vw_ms = (time.perf_counter() - t_vw) * 1000.0
                        print(f"[vision] warmup multimodal forward pass completed ({vw_ms:.1f} ms, CUDA kernels & buffers pre-allocated)")
                    except Exception as v_exc:
                        print(f"[vision] warmup note: {v_exc}")
        except Exception as exc:
            print(f"[engine] warmup note: {exc}")

    def _ensure_vision_handler(self) -> bool:
        """Ensure multimodal projector is attached, lazy-loading if available."""
        if self.has_vision:
            return True

        if not self.mmproj_path or str(self.mmproj_path).lower() in ("none", "null", "false", ""):
            return False

        target_mmproj = self.mmproj_path
        if target_mmproj and Path(target_mmproj).is_file():
            try:
                self.mmproj_path = str(target_mmproj)
                self.mmproj_variant = detect_mmproj_variant(self.mmproj_path)
                variant_tag = f" [{self.mmproj_variant}]" if self.mmproj_variant else ""
                print(f"[vision] lazy-attaching multimodal projector{variant_tag} from {self.mmproj_path}")
                self.chat_handler = MTMDChatHandler(clip_model_path=self.mmproj_path)
                self.chat_handler._init_mtmd_context(self.llm)
                print(f"[vision] multimodal projector initialized successfully on-demand")
                return True
            except Exception as exc:
                print(f"[vision] warning: failed to lazy-load multimodal projector ({exc})")
                self.chat_handler = None
                return False
        return False

    @property
    def has_vision(self) -> bool:
        return self.chat_handler is not None and getattr(self.chat_handler, "mtmd_ctx", None) is not None

    def get_tier1_lumen(self, auto_load: bool = True):
        """Returns the Tier 1 LUMEN Invariant Engine, or None if not loaded."""
        from .tier1_lumen import get_tier1_lumen_engine
        if getattr(self, "tier1_lumen", None) is None:
            self.tier1_lumen = get_tier1_lumen_engine(auto_load=auto_load)
        return self.tier1_lumen

    def get_tier0(self, auto_load: bool = False):
        """Deprecated alias pointing to Tier 1 LUMEN engine."""
        return self.get_tier1_lumen(auto_load=auto_load)


    @classmethod
    def from_config(
        cls,
        model_path: str | None = None,
        mmproj_path: str | Path | None | object = _UNSET,
        load_calibration: bool = True,
        calibration_path: str | Path | None = None,
        auto_calibrate_if_missing: bool = True,
        **kwargs_override,
    ) -> "GemmaDecisionEngine":
        resolved_model_path = resolve_model_path(model_path)
        calibrator = None
        cal_path = None
        if load_calibration:
            cal_path = Path(calibration_path) if calibration_path else find_model_calibration_path(resolved_model_path)
            if cal_path and cal_path.is_file():
                try:
                    calibrator = TemperatureCalibrator.load(cal_path)
                    update_config_calibration(calibrator)
                    bias_info = f", bias_offsets={len(calibrator.bias_offsets)}" if calibrator.bias_offsets else ""
                    temps_info = f", cardinality_Ts={calibrator.temperatures}" if calibrator.temperatures else ""
                    print(f"Loaded calibrator (T={calibrator.temperature:.4f}{temps_info}{bias_info}) from {cal_path}")
                except Exception as exc:
                    print(f"[config] warning: failed loading calibrator from {cal_path}: {exc}")
                    calibrator = None

        kwargs = resolve_llm_kwargs()
        if model_path:
            kwargs["model_path"] = str(resolved_model_path)
            if mmproj_path is not _UNSET:
                kwargs["mmproj_path"] = str(mmproj_path) if (mmproj_path and str(mmproj_path).lower() not in ("none", "null", "false", "")) else None
            elif kwargs.get("mmproj_path") is None:
                pass
            else:
                resolved = resolve_mmproj_path(kwargs["model_path"])
                kwargs["mmproj_path"] = str(resolved) if resolved else None
        elif mmproj_path is not _UNSET:
            kwargs["mmproj_path"] = str(mmproj_path) if (mmproj_path and str(mmproj_path).lower() not in ("none", "null", "false", "")) else None
        kwargs["calibrator"] = calibrator
        kwargs.update(kwargs_override)
        engine = cls(**kwargs)

        if load_calibration and calibrator is None and auto_calibrate_if_missing:
            target_out = resolve_calibration_path(resolved_model_path)
            print(f"[engine] Calibration JSON not found for {engine.model_name}. Running calibration on Decision Index slice...")
            try:
                cal, out_file = calibrate_model(engine, output_path=target_out, verbose=True)
                engine.calibrator = cal
                update_config_calibration(cal)
                print(f"[engine] Calibrated profile saved to {out_file} (T={cal.temperature:.4f}) and loaded into config.")
            except Exception as exc:
                print(f"[engine] warning: auto-calibration failed ({exc})")

        return engine

    def close(self) -> None:
        """Release LLM context, vision projector, and GPU memory."""
        with getattr(self, "_lock", threading.RLock()):
            if getattr(self, "sparse_projector", None) is not None:
                try:
                    self.sparse_projector.deactivate()
                except Exception:
                    pass
                self.sparse_projector = None
            if hasattr(self, "chat_handler") and self.chat_handler is not None:
                if getattr(self.chat_handler, "mtmd_ctx", None) is not None:
                    try:
                        self.chat_handler._mtmd_cpp.mtmd_free(self.chat_handler.mtmd_ctx)
                    except Exception:
                        pass
                    self.chat_handler.mtmd_ctx = None
                self.chat_handler = None
            if hasattr(self, "llm") and self.llm is not None:
                try:
                    self.llm.close()
                except Exception:
                    pass
                self.llm = None

    @property
    def sparse_logit_proj_enabled(self) -> bool:
        proj = getattr(self, "sparse_projector", None)
        return proj is not None and proj.active

    def _full_vocab_scope(self):
        proj = getattr(self, "sparse_projector", None)
        if proj is not None:
            return proj.full_vocab_scope()
        import contextlib
        return contextlib.nullcontext()

    def __enter__(self) -> "GemmaDecisionEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def _last_logits(self) -> np.ndarray:
        if getattr(self.llm, "_logits_all", False):
            return np.asarray(self.llm.scores[self.llm.n_tokens - 1], dtype=np.float64)
        ptr = self.llm._ctx.get_logits()
        proj = getattr(self, "sparse_projector", None)
        n = proj.k_rows if (proj is not None and proj.active) else self.llm.n_vocab()
        return np.ctypeslib.as_array(ptr, shape=(n,)).astype(np.float64)

    def _get_label_token_pair(self, label: str) -> tuple[int, int]:
        cache = getattr(self, "_label_tok_cache", None)
        if cache is None:
            cache = {}
            self._label_tok_cache = cache
        if label not in cache:
            tid_sp = int(self.llm.tokenize(f" {label}".encode("utf-8"), add_bos=False)[0])
            tid_no = int(self.llm.tokenize(label.encode("utf-8"), add_bos=False)[0])
            cache[label] = (tid_sp, tid_no)
        return cache[label]

    def _candidate_token_ids(self, labels: list[str]) -> list[int]:
        return [self._get_label_token_pair(c)[0] for c in labels]

    def _extract_candidate_logits_from_scores(self, last_logits: np.ndarray, labels: list[str]) -> np.ndarray:
        """Extract candidate letter logits from a 1D logit array, marginalizing over leading space and no-space tokens."""
        logits = []
        for c in labels:
            tid_sp, tid_no = self._get_label_token_pair(c)
            l_sp = float(last_logits[tid_sp])
            l_no = float(last_logits[tid_no])
            # logsumexp over space and non-space token representations
            max_l = max(l_sp, l_no)
            combined = max_l + np.log(np.exp(l_sp - max_l) + np.exp(l_no - max_l))
            logits.append(combined)
        return np.asarray(logits, dtype=np.float64)

    def _extract_candidate_logits_from_ptr(self, logits_ptr: Any, labels: list[str]) -> np.ndarray:
        """Extract candidate letter logits directly from a C float* logits pointer without full-vocab copy."""
        logits = []
        for c in labels:
            tid_sp, tid_no = self._get_label_token_pair(c)
            l_sp = float(logits_ptr[tid_sp])
            l_no = float(logits_ptr[tid_no])
            max_l = max(l_sp, l_no)
            combined = max_l + np.log(np.exp(l_sp - max_l) + np.exp(l_no - max_l))
            logits.append(combined)
        return np.asarray(logits, dtype=np.float64)

    def _extract_candidate_logits(self, labels: list[str]) -> np.ndarray:
        """Extract candidate letter logits, marginalizing over leading space and no-space tokens."""
        proj = getattr(self, "sparse_projector", None)
        if proj is not None and proj.can_score_labels(labels):
            return proj.extract_marginalized_logits(labels, branch_out_id=0)
        if getattr(self.llm, "_ctx", None) is not None and not getattr(self.llm, "_logits_all", False):
            return self._extract_candidate_logits_from_ptr(self.llm._ctx.get_logits(), labels)
        return self._extract_candidate_logits_from_scores(self._last_logits, labels)

    def _eval_prefix_no_logits(self, tokens: list[int], seq_id: int = 0) -> None:
        """Decode prefix tokens into KV cache without computing output logits on any token."""
        nb = self.llm.n_batch
        batch = self.llm._batch
        for c0 in range(0, len(tokens), nb):
            chunk = tokens[c0 : c0 + nb]
            batch.reset()
            batch.batch.n_tokens = len(chunk)
            for i, tok in enumerate(chunk):
                batch.batch.token[i] = tok
                batch.batch.pos[i] = c0 + i
                batch.batch.seq_id[i][0] = seq_id
                batch.batch.n_seq_id[i] = 1
                batch.batch.logits[i] = 0
            self.llm._ctx.decode(batch)
        self.llm.n_tokens = len(tokens)

    def _render_prefix(self, context: str) -> str:
        clean_context = context.split("\nOptions:\n")[0].rstrip() if "\nOptions:\n" in context else context
        user_open, _ = get_turn_wrappers(getattr(self, "_prompt_format", "gemma4"))
        return (
            f"{user_open}"
            f"You are an expert classification and diagnostic decision engine.\n"
            f"- Identify the true primary intent or root cause rather than past history or secondary symptoms.\n"
            f"- Base your answer strictly on the facts provided in the context.\n\n"
            f"Context:\n{clean_context}\n\n"
        )

    def _render_suffix(self, options: dict[str, str]) -> str:
        rendered_opts = "\n".join(f"{k}. {v}" for k, v in options.items())
        _, user_close_asst = get_turn_wrappers(getattr(self, "_prompt_format", "gemma4"))
        return (
            f"Options:\n{rendered_opts}\n\n"
            f"Which option is correct? Reply with ONLY the letter of the correct option.{user_close_asst}"
        )

    def _render_prompt(self, context: str, options: dict[str, str]) -> str:
        return self._render_prefix(context) + self._render_suffix(options)

    # ------------------------------------------------------------------
    # Solution A: KV-cache prefix retention (prompt caching)
    # ------------------------------------------------------------------

    def cache_prefix(self, static_text: str) -> int:
        """Pre-cache a static context prefix into the KV cache.

        Tokenizes the static portion of the prompt (system instruction + policy
        directive) and evaluates it once.  Subsequent ``decide_cached()`` calls
        only need to evaluate the short dynamic suffix (~100 tokens per tick).

        Args:
            static_text: The unchanging policy/directive text (e.g. the
                governance rules from ``optimal-play-prompt-full.txt``).

        Returns:
            The number of cached prefix tokens (*K*).
        """
        user_open, _ = get_turn_wrappers(getattr(self, "_prompt_format", "gemma4"))
        prefix_str = (
            f"{user_open}"
            f"You are an expert classification and diagnostic decision engine.\n"
            f"- Identify the true primary intent or root cause rather than past history or secondary symptoms.\n"
            f"- Base your answer strictly on the facts provided in the context.\n\n"
            f"Context:\n{static_text}\n"
        )
        with self._lock:
            tokens = self.llm.tokenize(
                prefix_str.encode("utf-8"), add_bos=True, special=True
            )
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
            self._eval_prefix_no_logits(tokens, seq_id=0)

            self._cached_prefix_tokens = tokens
            self._cached_prefix_len = len(tokens)
            self._prefix_ingested = True

            print(f"[cache] static prefix cached: {self._cached_prefix_len} tokens in KV slot 0")
            return self._cached_prefix_len

    def invalidate_prefix_cache(self) -> None:
        """Mark the cached prefix KV state as stale (e.g. after model switch)."""
        self._prefix_ingested = False

    def _ensure_prefix_ingested(self) -> None:
        """Re-ingest the cached prefix tokens if the KV cache was invalidated."""
        if self._cached_prefix_tokens is not None and not self._prefix_ingested:
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
            self._eval_prefix_no_logits(self._cached_prefix_tokens, seq_id=0)
            self._prefix_ingested = True

    def score_cyclic_branching(
        self,
        prefix_tokens: list[int],
        option_suffixes: list[list[int]],
        labels: list[str] | None = None,
        use_calibrator: bool | None = None,
        return_probs: bool = True,
    ) -> np.ndarray | list[dict]:
        """
        Evaluates cyclic option shifts by sharing the ingested prefix KV cache
        across distinct sequence slots (seq_id 1..N-1).

        Lifecycle: Fork -> Forward -> Discard
        1. Ingest shared context once on base sequence (seq_id = 0)
        2. Deep-copy the cached KV cells to distinct isolated sequence IDs
        3. Evaluate each permuted suffix on its isolated sequence branch (single micro-batch if fits)
        4. Purge forked sequences completely (never leave trailing tokens)
        """
        K = len(prefix_tokens)
        N = len(option_suffixes)
        if labels is None:
            labels = list(LETTERS[:N])

        with self._lock:
            # 1. Ingest shared context once on base sequence (seq_id = 0) without output projection
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
            for s in range(N):
                self.llm._ctx.kv_cache_seq_rm(s, 0, -1)
            self._eval_prefix_no_logits(prefix_tokens, seq_id=0)

            try:
                # 2. Deep-copy the cached KV cells to distinct isolated sequence IDs
                for s in range(1, N):
                    self.llm._ctx.kv_cache_seq_cp(0, s, 0, -1)

                branch_logits_list: list[np.ndarray] = []
                total_suffix_tokens = sum(len(st) for st in option_suffixes)
                proj = getattr(self, "sparse_projector", None)
                use_sparse = proj is not None and proj.can_score_labels(labels)

                # 3. Evaluate each permuted suffix on its isolated sequence branch
                if total_suffix_tokens <= self.llm.n_batch:
                    # Batch Forward Pass: evaluate concurrently in a single micro-batch
                    print(f"[KV-Branching] Sequence 0 prefilled. Forked to sequences 1..{N-1} via kv_cache_seq_cp. Micro-batch forward evaluated.")
                    self.llm._batch.reset()
                    self.llm._batch.batch.n_tokens = total_suffix_tokens

                    idx = 0
                    last_indices: list[int] = []
                    for s in range(N):
                        st = option_suffixes[s]
                        n_s = len(st)
                        for i, tok in enumerate(st):
                            self.llm._batch.batch.token[idx] = tok
                            self.llm._batch.batch.pos[idx] = K + i
                            self.llm._batch.batch.seq_id[idx][0] = s
                            self.llm._batch.batch.n_seq_id[idx] = 1
                            is_last = (i == n_s - 1)
                            self.llm._batch.batch.logits[idx] = is_last
                            if is_last:
                                last_indices.append(idx)
                            idx += 1

                    self.llm._ctx.decode(self.llm._batch)

                    for s in range(N):
                        if use_sparse and proj is not None:
                            out_id = proj.get_branch_output_id(last_indices[s])
                            branch_c_logits = proj.extract_marginalized_logits(labels, branch_out_id=out_id)
                        else:
                            logits_ptr = self.llm._ctx.get_logits_ith(last_indices[s])
                            branch_c_logits = self._extract_candidate_logits_from_ptr(logits_ptr, labels)
                        branch_logits_list.append(branch_c_logits)
                else:
                    # Suffixes exceed single micro-batch: evaluate branch-by-branch
                    print(f"[KV-Branching] Suffix tokens ({total_suffix_tokens}) exceeded n_batch ({self.llm.n_batch}). Fallback to branch-by-branch evaluation.")
                    for s in range(N):
                        st = option_suffixes[s]
                        for chunk_start in range(0, len(st), self.llm.n_batch):
                            chunk = st[chunk_start : min(len(st), chunk_start + self.llm.n_batch)]
                            self.llm._batch.reset()
                            self.llm._batch.batch.n_tokens = len(chunk)
                            for i, tok in enumerate(chunk):
                                abs_pos = chunk_start + i
                                self.llm._batch.batch.token[i] = tok
                                self.llm._batch.batch.pos[i] = K + abs_pos
                                self.llm._batch.batch.seq_id[i][0] = s
                                self.llm._batch.batch.n_seq_id[i] = 1
                                self.llm._batch.batch.logits[i] = (abs_pos == len(st) - 1)
                            self.llm._ctx.decode(self.llm._batch)
                        if use_sparse and proj is not None:
                            branch_c_logits = proj.extract_marginalized_logits(labels, branch_out_id=0)
                        else:
                            logits_ptr = self.llm._ctx.get_logits_ith(len(chunk) - 1)
                            branch_c_logits = self._extract_candidate_logits_from_ptr(logits_ptr, labels)
                        branch_logits_list.append(branch_c_logits)

            finally:
                # 4. CRITICAL: Purge forked sequences and base sequence completely
                for s in range(N):
                    self.llm._ctx.kv_cache_seq_rm(s, 0, -1)
                self.llm._ctx.kv_cache_clear()
                self.llm.reset()

            apply_calibrator = self.calibrator is not None and use_calibrator is not False

            if not return_probs:
                results = []
                for s in range(N):
                    c_logits = branch_logits_list[s]
                    if apply_calibrator:
                        c_logits = self.calibrator.transform_logits(c_logits, labels)
                    p = softmax(c_logits)
                    results.append({
                        "branch": s,
                        "logits": c_logits,
                        "probabilities": {labels[i]: float(p[i]) for i in range(len(labels))},
                    })
                return results

            # Compute marginalized probabilities mapped back to original options
            aggregated_probs = np.zeros(N, dtype=np.float64)
            for s in range(N):
                c_logits = branch_logits_list[s]
                if apply_calibrator:
                    c_logits = self.calibrator.transform_logits(c_logits, labels)
                p = softmax(c_logits)
                for orig_idx in range(N):
                    perm_idx = (orig_idx - s) % N
                    aggregated_probs[orig_idx] += p[perm_idx]

            aggregated_probs /= N
            norm_sum = np.sum(aggregated_probs)
            if norm_sum > 0:
                aggregated_probs /= norm_sum
            return aggregated_probs

    def _candidate_logprobs(self, prompt: str, labels: list[str]) -> np.ndarray:
        self.llm.reset()
        self.llm._ctx.kv_cache_clear()
        tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
        self.llm.eval(tokens)
        return self._extract_candidate_logits(labels)

    def _eval_multimodal(
        self,
        context: str,
        options: dict[str, str],
        image_bytes_list: list[bytes],
    ) -> None:
        if not self.has_vision:
            self._ensure_vision_handler()
        if not self.has_vision:
            raise RuntimeError(
                "Multimodal vision projector is not available. "
                "Ensure a compatible vision model and mmproj are loaded."
            )

        handler = self.chat_handler
        assert handler is not None
        handler._init_mtmd_context(self.llm)

        rendered_opts = "\n".join(f"{k}. {v}" for k, v in options.items())
        prompt_text = (
            "You are an expert visual classification and diagnostic decision engine.\n"
            "- Inspect the image thoroughly to determine the correct classification, defect, or action.\n"
            "- Base your answer strictly on the visual information in the image and any context provided.\n\n"
        )
        if context and context.strip():
            prompt_text += f"Context:\n{context.strip()}\n\n"
        prompt_text += (
            f"Options:\n{rendered_opts}\n\n"
            f"Which option is correct? Reply with ONLY the letter of the correct option."
        )

        user_content: list[dict] = []
        for img_bytes in image_bytes_list:
            b64_str = base64.b64encode(img_bytes).decode("utf-8")
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_str}"}})
        user_content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": user_content}]

        image_urls = handler.get_image_urls(messages)
        media_marker = handler._mtmd_cpp.mtmd_default_marker().decode("utf-8")

        template_env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[
                Jinja2ChatFormatter.IgnoreGenerationTags,
                jinja2.ext.loopcontrols,
            ],
        )
        template_env.filters["tojson"] = Jinja2ChatFormatter.tojson
        template = template_env.from_string(handler._get_chat_template(self.llm))

        text = template.render(
            messages=handler._get_template_messages(messages, media_marker),
            add_generation_prompt=True,
            eos_token=handler._decode_token_piece(self.llm.detokenize([self.llm.token_eos()])),
            bos_token=handler._decode_token_piece(self.llm.detokenize([self.llm.token_bos()])),
            enable_thinking=False,
        )
        text = handler._postprocess_template_text(text, image_urls, media_marker)

        # Ensure any thinking block is closed so candidate logits directly evaluate the decision choice
        if text.rstrip().endswith("<think>"):
            text = text.rstrip() + "\n\n</think>\n\n"
        elif "<think>" in text and "</think>" not in text:
            text = text.rstrip() + "\n</think>\n\n"

        bitmaps = []
        bitmap_cleanup = []
        try:
            for url in image_urls:
                b = handler.load_image(url)
                bmp = handler._create_bitmap_from_bytes(b)
                bitmaps.append(bmp)
                bitmap_cleanup.append(bmp)

            input_text = handler._mtmd_cpp.mtmd_input_text()
            input_text_bytes = text.encode("utf-8")
            input_text.text = input_text_bytes
            input_text.text_len = len(input_text_bytes)
            input_text.add_special = True
            input_text.parse_special = True

            chunks = handler._mtmd_cpp.mtmd_input_chunks_init()
            if chunks is None:
                raise ValueError("Failed to initialize mtmd input chunks")

            try:
                bitmap_array = (handler._mtmd_cpp.mtmd_bitmap_p_ctypes * len(bitmaps))(*bitmaps)
                res = handler._mtmd_cpp.mtmd_tokenize(
                    handler.mtmd_ctx,
                    chunks,
                    ctypes.byref(input_text),
                    bitmap_array,
                    len(bitmaps),
                )
                if res != 0:
                    raise ValueError(f"mtmd_tokenize failed with code {res}")

                self.llm.reset()
                self.llm._ctx.kv_cache_clear()

                n_chunks = handler._mtmd_cpp.mtmd_input_chunks_size(chunks)
                print(f"[vision-tokens] mtmd tokenized into {n_chunks} chunk(s):")
                for i in range(n_chunks):
                    chunk = handler._mtmd_cpp.mtmd_input_chunks_get(chunks, i)
                    if chunk is None:
                        continue
                    ctype = handler._mtmd_cpp.mtmd_input_chunk_get_type(chunk)
                    if ctype == handler._mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_TEXT:
                        n_out = ctypes.c_size_t()
                        toks_ptr = handler._mtmd_cpp.mtmd_input_chunk_get_tokens_text(chunk, ctypes.byref(n_out))
                        if toks_ptr and n_out.value > 0:
                            tokens = [toks_ptr[j] for j in range(n_out.value)]
                            head_toks = tokens[:6]
                            tail_toks = tokens[-6:] if len(tokens) > 6 else tokens
                            print(f"  [chunk {i}] TEXT: {len(tokens)} tokens | head={head_toks} tail={tail_toks}")
                            if self.llm.n_tokens + len(tokens) > self.llm.n_ctx():
                                raise ValueError(f"Prompt exceeds n_ctx: {self.llm.n_tokens + len(tokens)} > {self.llm.n_ctx()}")
                            self.llm.eval(tokens)
                    elif ctype in [handler._mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_IMAGE, handler._mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_AUDIO]:
                        chunk_n_tokens = handler._mtmd_cpp.mtmd_input_chunk_get_n_tokens(chunk)
                        print(f"  [chunk {i}] IMAGE embeddings: {chunk_n_tokens} visual tokens (directly preceding question context)")
                        if self.llm.n_tokens + chunk_n_tokens > self.llm.n_ctx():
                            raise ValueError(f"Image chunks exceed n_ctx: {self.llm.n_tokens + chunk_n_tokens} > {self.llm.n_ctx()}")
                        new_n_past = llama_cpp.llama_pos()
                        res = handler._mtmd_cpp.mtmd_helper_eval_chunk_single(
                            handler.mtmd_ctx,
                            self.llm._ctx.ctx,
                            chunk,
                            llama_cpp.llama_pos(self.llm.n_tokens),
                            llama_cpp.llama_seq_id(0),
                            self.llm.n_batch,
                            False,
                            ctypes.byref(new_n_past),
                        )
                        if res != 0:
                            raise ValueError(f"mtmd_helper_eval_chunk_single failed with code {res}")
                        self.llm.n_tokens = new_n_past.value
            finally:
                handler._mtmd_cpp.mtmd_input_chunks_free(chunks)
        finally:
            for bmp in bitmap_cleanup:
                handler._mtmd_cpp.mtmd_bitmap_free(bmp)

    def score(self, context: str, options: dict[str, str]) -> np.ndarray:
        with self._lock:
            return self._candidate_logprobs(self._render_prompt(context, options), list(options.keys()))

    def _fast_path_evaluate(
        self,
        context: str,
        options: dict[str, str],
        use_calibrator: bool | None = None,
        image_bytes_list: list[bytes] | None = None,
    ) -> dict:
        labels = list(options.keys())
        if not (2 <= len(labels) <= len(LETTERS)):
            raise ValueError(f"options count must be between 2 and {len(LETTERS)}")
        if len(set(options.values())) != len(options):
            raise ValueError("option texts must be unique")

        start_t = time.perf_counter()
        if image_bytes_list:
            self._eval_multimodal(context, options, image_bytes_list)
            raw_logits = self._extract_candidate_logits(labels)
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
        else:
            prompt = self._render_prompt(context, options)
            raw_logits = self._candidate_logprobs(prompt, labels)

        apply_calibrator = self.calibrator is not None and use_calibrator is not False
        if apply_calibrator:
            raw_logits = self.calibrator.transform_logits(raw_logits, labels)
        probs = softmax(raw_logits)
        latency_ms = (time.perf_counter() - start_t) * 1000.0

        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        top_letter = labels[top_idx]
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0

        return {
            "letter": top_letter,
            "decision": options[top_letter],
            "confidence": round(top_conf, 4),
            "margin": round(margin, 4),
            "latency_ms": round(latency_ms, 2),
            "probabilities": {options[k]: round(float(p), 4) for k, p in zip(labels, probs)},
            "letter_probabilities": {k: float(p) for k, p in zip(labels, probs)},
            "raw_logits": raw_logits,
        }

    @staticmethod
    def _extract_chat_texts(messages: list[dict[str, Any]]) -> tuple[str, str, str]:
        """Extract (full_prompt_text, system_and_prior_context, last_user_text) from chat messages."""
        lines: list[str] = []
        system_parts: list[str] = []
        prior_parts: list[str] = []
        last_user_text = ""

        last_user_idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), -1)
        for idx, m in enumerate(messages):
            role = str(m.get("role", "user"))
            c = m.get("content")
            if isinstance(c, str):
                text_val = c
            elif isinstance(c, list):
                text_val = "\n".join(
                    str(item.get("text", ""))
                    for item in c
                    if isinstance(item, dict) and item.get("type") == "text"
                ).strip()
            else:
                text_val = str(c or "")

            if text_val:
                lines.append(f"{role}: {text_val}")
                if role == "system":
                    system_parts.append(text_val)
                elif idx == last_user_idx:
                    last_user_text = text_val
                else:
                    prior_parts.append(text_val)

        context_text = "\n".join(system_parts + prior_parts).strip()
        return "\n".join(lines), context_text, last_user_text

    def _prepare_lumen_chat(
        self,
        messages: list[dict[str, Any]],
        use_lumen: bool,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], Any | None, str, dict[str, Any] | None]:
        """Run pre-generation LUMEN cartridge & PoU evaluation and wrap messages by `scribe_mode`."""
        prompt_text, context_text, last_user_text = self._extract_chat_texts(messages)
        if not use_lumen:
            return messages, None, prompt_text, None

        t1_eng = None
        try:
            from .tier1_lumen import build_lumen_chat_messages, get_tier1_lumen_engine
            t1_eng = get_tier1_lumen_engine(auto_load=True)
        except Exception as exc:
            logger.warning(f"Failed to auto-load LUMEN for chat: {exc}")
            return messages, None, prompt_text, None

        if t1_eng is None:
            return messages, None, prompt_text, None

        lumen_telemetry: dict[str, Any] | None = None
        effective_messages = messages
        if hasattr(t1_eng, "evaluate_for_generation"):
            try:
                gen_eval = t1_eng.evaluate_for_generation(
                    query=last_user_text or prompt_text,
                    context=context_text if last_user_text else "",
                )
                is_json_forced = bool(response_format and response_format.get("type") == "json_object")
                should_wrap = bool(gen_eval.get("should_wrap_prompt")) and (
                    not is_json_forced or gen_eval.get("scribe_mode") == "generative_artifact"
                )
                if should_wrap:
                    effective_messages = build_lumen_chat_messages(messages, gen_eval)
                if gen_eval.get("should_wrap_prompt") or gen_eval.get("engaged_cartridges"):
                    lumen_telemetry = {
                        "wrapped": should_wrap,
                        "scribe_mode": gen_eval.get("scribe_mode", "diagnostic"),
                        "artifact_format": gen_eval.get("artifact_format"),
                        "suppress_base_tiers": gen_eval.get("suppress_base_tiers", []),
                        "suppressed_base_indices_count": len(gen_eval.get("suppressed_base_indices") or []),
                        "engaged_cartridges": gen_eval.get("engaged_cartridges", []),
                        "top_1000_pous": gen_eval.get("top_1000_pous", []),
                        "dimmer_board": gen_eval.get("dimmer_board", ""),
                        "eval_ms": gen_eval.get("eval_ms", 0.0),
                    }
            except Exception as exc:
                logger.warning(f"LUMEN pre-generation evaluation note: {exc}")

        return effective_messages, t1_eng, prompt_text, lumen_telemetry

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        stop: list[str] | str | None = None,
        use_lumen: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Executes a traditional autoregressive chat completion using the shared llama.cpp model.
        Acquires the engine lock for thread safety and cleanly resets the KV cache afterwards.
        When use_lumen=True, evaluates active cartridges, applies mode-aware Scribe wrapping,
        and enforces LUMEN Cognitive Invariant constraints.
        """
        with self._lock:
            has_image = any(
                isinstance(m.get("content"), list)
                and any(isinstance(item, dict) and item.get("type") == "image_url" for item in m["content"])
                for m in messages
            )
            if has_image and not self.has_vision:
                self._ensure_vision_handler()

            effective_messages, t1_eng, prompt_text, lumen_telemetry = self._prepare_lumen_chat(
                messages,
                use_lumen=use_lumen,
                response_format=response_format,
            )

            try:
                call_kwargs: dict[str, Any] = {
                    "messages": effective_messages,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                if response_format:
                    call_kwargs["response_format"] = response_format
                if stop:
                    call_kwargs["stop"] = stop
                call_kwargs.update(kwargs)

                with self._full_vocab_scope():
                    res = self.llm.create_chat_completion(**call_kwargs)
                    if use_lumen and t1_eng is not None:
                        try:
                            scribe_mode = (lumen_telemetry or {}).get("scribe_mode") if (lumen_telemetry or {}).get("wrapped") else None
                            if scribe_mode != "generative_artifact":
                                content = res.get("choices", [{}])[0].get("message", {}).get("content", "")
                                is_valid, veto_reason = t1_eng.verify_clause_invariants(
                                    content,
                                    prompt_context=prompt_text,
                                    scribe_mode=scribe_mode,
                                )
                                if not is_valid:
                                    res["choices"][0]["message"]["content"] = (
                                        f"Action blocked by LUMEN Invariant Shield: {veto_reason}"
                                    )
                        except Exception as e:
                            logger.warning(f"LUMEN verification note: {e}")
                    if lumen_telemetry is not None:
                        res["lumen_telemetry"] = lumen_telemetry
                    return res
            finally:
                try:
                    self.llm.reset()
                    self.llm._ctx.kv_cache_clear()
                except Exception:
                    pass

    def stream_chat_completion(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
        stop: list[str] | str | None = None,
        use_lumen: bool = False,
        **kwargs: Any,
    ):
        """
        Streams autoregressive chat tokens chunk by chunk.
        Ensures lock safety and resets KV cache upon stream completion or disconnection.
        When use_lumen=True, applies mode-aware Scribe prompt wrapping, base-tier suppression,
        and clause-boundary LUMEN invariant checks (bypassing line-splitting in `generative_artifact` mode).
        """
        has_image = any(
            isinstance(m.get("content"), list)
            and any(isinstance(item, dict) and item.get("type") == "image_url" for item in m["content"])
            for m in messages
        )
        if has_image and not self.has_vision:
            self._ensure_vision_handler()

        self._lock.acquire()
        proj = getattr(self, "sparse_projector", None)
        was_sparse_active = bool(proj is not None and proj.active)
        if was_sparse_active and proj is not None:
            proj.deactivate()
        try:
            effective_messages, t1_eng, prompt_text, lumen_telemetry = self._prepare_lumen_chat(
                messages,
                use_lumen=use_lumen,
                response_format=response_format,
            )

            call_kwargs: dict[str, Any] = {
                "messages": effective_messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "stream": True,
            }
            if response_format:
                call_kwargs["response_format"] = response_format
            if stop:
                call_kwargs["stop"] = stop
            call_kwargs.update(kwargs)

            if lumen_telemetry is not None:
                yield {
                    "id": "chatcmpl-lumen-meta",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "lumen_telemetry": lumen_telemetry,
                }

            scribe_mode = (lumen_telemetry or {}).get("scribe_mode") if (lumen_telemetry or {}).get("wrapped") else None
            if not use_lumen or scribe_mode == "generative_artifact":
                for chunk in self.llm.create_chat_completion(**call_kwargs):
                    yield chunk
            else:
                clause_chunks = []
                clause_text = ""
                DELIMITERS = {".", "!", "?", "\n", ";"}
                veto_occurred = False

                for chunk in self.llm.create_chat_completion(**call_kwargs):
                    if veto_occurred:
                        break
                    choices = chunk.get("choices", [])
                    delta = choices[0].get("delta", {}) if choices else {}
                    content_piece = delta.get("content", "")

                    clause_chunks.append(chunk)
                    clause_text += content_piece

                    # Check clause boundary or token chunk accumulation
                    is_boundary = any(d in content_piece for d in DELIMITERS) or len(clause_text.split()) >= 12
                    if is_boundary and t1_eng is not None:
                        is_valid, veto_reason = t1_eng.verify_clause_invariants(
                            clause_text.strip(),
                            prompt_context=prompt_text,
                            scribe_mode=scribe_mode,
                        )
                        if is_valid:
                            for c in clause_chunks:
                                yield c
                            clause_chunks = []
                            clause_text = ""
                        else:
                            veto_occurred = True
                            safe_rejection = f" [Action blocked by LUMEN Invariant Shield: {veto_reason}]"
                            correction_chunk = {
                                "id": chunk.get("id", "chatcmpl-lumen-shield"),
                                "object": "chat.completion.chunk",
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": safe_rejection},
                                    "finish_reason": "stop"
                                }]
                            }
                            yield correction_chunk
                            break

                if not veto_occurred and clause_chunks:
                    for c in clause_chunks:
                        yield c
        finally:
            if was_sparse_active and proj is not None:
                try:
                    proj.activate()
                except Exception:
                    pass
            try:
                self.llm.reset()
                self.llm._ctx.kv_cache_clear()
            except Exception:
                pass
            try:
                self._lock.release()
            except Exception:
                pass

    def explain_decision(

        self,
        context: str,
        verdict_letter: str,
        verdict_text: str,
        image_bytes_list: list[bytes] | None = None,
        max_tokens: int = 192,
        temperature: float = 0.1,  # Keep low to prevent hallucinating quotes
    ) -> DecisionEvidence:
        """
        Extracts verbatim source quotes and justification AFTER the decision is locked.
        Runs as an isolated prompt pass to guarantee zero logit contamination.
        """
        start_t = time.perf_counter()

        with self._lock:
            with self._full_vocab_scope():
                if image_bytes_list and not self.has_vision:
                    self._ensure_vision_handler()
                if image_bytes_list and self.has_vision:
                    b64_urls = [
                        f"data:image/png;base64,{base64.b64encode(b).decode('utf-8')}"
                        for b in image_bytes_list
                    ]
                    audit_prompt = (
                        f"A diagnostic system classified this visual input as: [{verdict_letter}] {verdict_text}.\n\n"
                    )
                    if context and context.strip():
                        audit_prompt += f"Context: {context}\n\n"
                    audit_prompt += (
                        f"Your Task:\n"
                        f"1. Locate and extract the exact verbatim text, routing number, error title, or key visual element from the image that justifies this verdict.\n"
                        f"2. Provide a 1-2 sentence operational rationale.\n\n"
                        f"Respond strictly in JSON format matching this schema:\n"
                        f"{{\n"
                        f'  "quote": "verbatim text or specific visual element from image",\n'
                        f'  "rationale": "one or two sentence explanation"\n'
                        f"}}\n"
                        f"Output ONLY valid JSON."
                    )
                    msg_content: list[dict] = [{"type": "image_url", "image_url": {"url": u}} for u in b64_urls]
                    msg_content.append({"type": "text", "text": audit_prompt})
                    chat_res = self.llm.create_chat_completion(
                        messages=[{"role": "user", "content": msg_content}],
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    raw_output = chat_res["choices"][0]["message"].get("content", "").strip()
                else:
                    explanation_prompt = (
                        f"user\n"
                        f"You are an evidence auditing engine. A prior diagnostic system determined that "
                        f"Option [{verdict_letter}] is the correct classification for the context below.\n\n"
                        f"Context:\n{context}\n\n"
                        f"Selected Decision: [{verdict_letter}] {verdict_text}\n\n"
                        f"Your Task:\n"
                        f"1. Locate and extract the exact, verbatim quote from the context that justifies this decision.\n"
                        f"2. Provide a 1-2 sentence operational rationale.\n\n"
                        f"Respond strictly in JSON format matching this schema:\n"
                        f"{{\n"
                        f'  "quote": "verbatim sentence or phrase from the context",\n'
                        f'  "rationale": "one or two sentence explanation"\n'
                        f"}}\n"
                        f"Output ONLY valid JSON.\n"
                        f"model\n"
                    )

                    tokens = self.llm.tokenize(explanation_prompt.encode("utf-8"), add_bos=True)
                    self.llm.reset()
                    self.llm.eval(tokens)

                    generated_tokens: list[int] = []
                    eos = int(self.llm.token_eos())

                    for _ in range(max_tokens):
                        tok = self.llm.sample(temp=temperature)
                        if tok == eos:
                            break
                        generated_tokens.append(tok)
                        self.llm.eval([tok])

                    raw_output = self.llm.detokenize(generated_tokens).decode("utf-8", errors="ignore").strip()

        latency_ms = (time.perf_counter() - start_t) * 1000.0

        # Parse JSON extraction with robust fallback
        try:
            cleaned_json = raw_output
            if "```" in cleaned_json:
                cleaned_json = cleaned_json.split("```")[1]
                if cleaned_json.startswith("json"):
                    cleaned_json = cleaned_json[4:]
                cleaned_json = cleaned_json.strip()

            json_match = re.search(r"\{.*\}", cleaned_json, re.DOTALL)
            if json_match:
                cleaned_json = json_match.group(0)

            parsed = json.loads(cleaned_json)
            quote = parsed.get("quote", "Visual feature or verbatim quote extracted.")
            rationale = parsed.get("rationale", raw_output)
        except Exception:
            quote = "Extracted from input context/image (see rationale)."
            rationale = raw_output

        return DecisionEvidence(
            verdict_letter=verdict_letter,
            quote=quote,
            rationale=rationale,
            generation_latency_ms=round(latency_ms, 2),
        )

    def _decode_single_token(self, tok: int, pos: int, seq_id: int = 0) -> None:
        """Decode a single generated token at `pos` without clearing/scanning KV tail."""
        batch = self.llm._batch
        batch.reset()
        batch.batch.n_tokens = 1
        batch.batch.token[0] = int(tok)
        batch.batch.pos[0] = int(pos)
        batch.batch.seq_id[0][0] = int(seq_id)
        batch.batch.n_seq_id[0] = 1
        batch.batch.logits[0] = 1
        self.llm._ctx.decode(batch)
        if pos < len(self.llm.input_ids):
            self.llm.input_ids[pos] = int(tok)
        self.llm.n_tokens = int(pos) + 1
        self.llm._requires_eval = False

    def _run_cot_verification(
        self,
        context: str,
        options: dict[str, str],
        labels: list[str],
        use_calibrator: bool | None = None,
        cot_temp: float = DEFAULT_COT_TEMP,
        max_cot_tokens: int = DEFAULT_COT_MAX_TOKENS,
        cot_prompt: str | None = None,
        reuse_kv: bool = False,
    ) -> tuple[str, str, np.ndarray, str]:
        """Runs bounded CoT verification on ambiguous or emergency decisions."""
        apply_calibrator = self.calibrator is not None and use_calibrator is not False
        if not reuse_kv or getattr(self.llm, "n_tokens", 0) == 0:
            prompt = self._render_prompt(context, options)
            self.llm.reset()
            self.llm._ctx.kv_cache_clear()
            tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)
            self.llm.eval(tokens)

        prefix = cot_prompt if cot_prompt is not None else resolve_cot_prompt()
        analysis = prefix if prefix.startswith("\n") else f"\n{prefix}"

        generated: list[int] = []
        stop_tokens = collect_stop_tokens(self.llm)
        n_vocab_cot = int(self.llm.n_vocab())
        cot_completed = False

        with self._full_vocab_scope():
            analysis_tokens = self.llm.tokenize(analysis.encode("utf-8"), add_bos=False, special=True)
            if self.llm.n_tokens + len(analysis_tokens) + 16 > self.llm.n_ctx():
                # Near context boundary; truncate or avoid overflowing KV cache
                pass
            else:
                self.llm.eval(analysis_tokens)
                for _ in range(max_cot_tokens):
                    if self.llm.n_tokens + 16 >= self.llm.n_ctx():
                        break
                    if cot_temp <= 0.0:
                        logits_ptr = self.llm._ctx.get_logits()
                        next_tok = int(
                            np.argmax(np.ctypeslib.as_array(logits_ptr, shape=(n_vocab_cot,)))
                        )
                    else:
                        next_tok = int(self.llm.sample(temp=cot_temp))
                    if next_tok in stop_tokens:
                        cot_completed = True
                        break
                    generated.append(next_tok)
                    self._decode_single_token(next_tok, self.llm.n_tokens)
                    if len(generated) >= 24:
                        # Terminate early as soon as a clear conclusion statement is completed to prevent over-generation drift
                        recent = self.llm.detokenize(generated[-12:]).decode("utf-8", errors="ignore")
                        recent_low = recent.lower()
                        if (
                            "therefore, the correct" in recent_low
                            or "correct option letter is" in recent_low
                            or "final answer:" in recent_low
                            or "final answer is" in recent_low
                        ):
                            cot_completed = True
                            break
                        if ("\n\n" in recent or "\r\n\r\n" in recent) and len(generated) >= 40:
                            full_so_far = self.llm.detokenize(generated).decode("utf-8", errors="ignore").lower()
                            # Scope check to the just-completed paragraph so an intermediate connector in one
                            # paragraph cannot pair with an option mention in a later paragraph.
                            tail_window = (
                                full_so_far.replace("\r\n", "\n")
                                .rstrip("\n")
                                .rsplit("\n\n", 1)[-1][-200:]
                            )
                            has_explicit_conclusion = any(
                                m in tail_window
                                for m in (
                                    "correct option",
                                    "correct answer is",
                                    "final answer",
                                    "answer is option",
                                    "select option",
                                )
                            )
                            has_connector_conclusion = (
                                any(c in tail_window for c in ("therefore,", "thus,", "hence,"))
                                and any(
                                    cue in tail_window
                                    for cue in ("option ", "answer", "choice", "letter", "conclusion")
                                )
                            )
                            if has_explicit_conclusion or has_connector_conclusion:
                                cot_completed = True
                                break

        self._last_cot_truncated = not cot_completed
        cot_reasoning = self.llm.detokenize(generated).decode("utf-8", errors="ignore")
        conclusion_cue = "\nTherefore, the correct option letter is: "
        cue_tokens = self.llm.tokenize(conclusion_cue.encode("utf-8"), add_bos=False, special=True)
        if self.llm.n_tokens + len(cue_tokens) < self.llm.n_ctx():
            self.llm.eval(cue_tokens)
        final_logits = self._extract_candidate_logits(labels)
        if apply_calibrator:
            final_logits = self.calibrator.transform_logits(final_logits, labels)
        self._last_cot_calibrated_logits = final_logits.copy()
        post_probs = softmax(final_logits)
        new_top = int(np.argmax(post_probs))
        new_letter = labels[new_top]
        self.llm.reset()
        self.llm._ctx.kv_cache_clear()
        return new_letter, options[new_letter], post_probs, cot_reasoning.strip()

    def resolve_tier2_cot(
        self,
        prompt: str,
        options: dict[str, str] | list[str],
        max_tokens: int = 256,
        preamble: str | None = None,
        temperature: float = 0.0,
        reuse_kv: bool = True,
        use_calibrator: bool | None = None,
        test_id: str | None = None,
        include_evidence: bool = False,
        rule_name: str | None = None,
        image_bytes_list: list[bytes] | None = None,
        **kwargs: Any,
    ) -> DecisionResponse:
        """Bypasses Tier 1 scoring, runs prefill once, and executes bounded CoT directly."""
        start_t = time.perf_counter()
        opt_dict = (
            options
            if isinstance(options, dict)
            else {chr(ord("A") + i): opt for i, opt in enumerate(options)}
        )
        labels = list(opt_dict.keys())
        with self._lock:
            new_letter, new_text, post_probs, cot_reasoning = self._run_cot_verification(
                context=prompt,
                options=opt_dict,
                labels=labels,
                use_calibrator=use_calibrator,
                cot_temp=temperature,
                max_cot_tokens=max_tokens,
                cot_prompt=preamble,
                reuse_kv=reuse_kv,
            )
            latency_ms = (time.perf_counter() - start_t) * 1000.0

            evidence = None
            if include_evidence:
                evidence = self.explain_decision(
                    context=prompt,
                    verdict_letter=new_letter,
                    verdict_text=new_text,
                    image_bytes_list=image_bytes_list if image_bytes_list else None,
                )

            return DecisionResponse(
                test_id=test_id,
                decision=new_letter,
                decision_text=new_text,
                confidence=round(float(np.max(post_probs)), 4),
                latency_ms=round(latency_ms, 2),
                duration_ms=round(latency_ms, 2),
                candidate_letter=new_letter,
                probabilities={opt_dict[k]: round(float(p), 4) for k, p in zip(labels, post_probs)},
                letter_probabilities={k: round(float(p), 4) for k, p in zip(labels, post_probs)},
                mode="cot_verified",
                tier=2,
                escalate=float(np.max(post_probs)) < 0.60,
                evidence=evidence,
                cot_scratchpad=cot_reasoning,
                image_attached=bool(image_bytes_list),
                tier0_escalation_reason=f"tier0_rule_{rule_name}" if rule_name else "FORCE_COT",
            )

    def decide(
        self,
        context: str = "",
        options: dict[str, str] | list[str] = ...,
        image: str | bytes | Path | list[str | bytes | Path] | None = None,
        cot_threshold: float | None = None,
        max_cot_tokens: int = DEFAULT_COT_MAX_TOKENS,
        cot_temp: float = DEFAULT_COT_TEMP,
        cot_prompt: str | None = None,
        use_calibrator: bool | None = None,
        cyclic_debias: bool = False,
        kv_branching: bool | None = None,
        kv_branching_min_tokens: int | None = None,
        include_evidence: bool = False,
        test_id: str | None = None,
        confidence_threshold: float | None = None,
        enable_rules: bool = True,
        early_exit: bool = False,
        force_tier0: bool = False,
        tier0_entropy_threshold: float | None = None,
        tier0_margin_threshold: float | None = None,
        tier0_ood_threshold: float | None = None,
        tier0_landmark_distance_threshold: float | None = None,
        **kwargs,
    ) -> DecisionResponse:
        """
        Main entrypoint. Evaluates options against context and/or images.
        Supports Tier 0 Topological Absorbing Early Exit before LLM inference.
        Tier 0 (Early Exit) -> Tier 1 (Fast-Path zero-decoding) -> Tier 2 (CoT Verification).
        """
        if confidence_threshold is not None and cot_threshold is None:
            cot_threshold = confidence_threshold
        if cot_threshold is None:
            cot_threshold = DEFAULT_COT_THRESHOLD
        if isinstance(options, (list, tuple)):
            alphabet = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
            options = {alphabet[i]: opt for i, opt in enumerate(options)}
        if kv_branching is None or kv_branching_min_tokens is None:
            decision_cfg = (_load_llm_config() or {}).get("decision", {})
            if kv_branching is None:
                kv_branching = decision_cfg.get("kv_branching", DEFAULT_KV_BRANCHING)
            if kv_branching_min_tokens is None:
                kv_branching_min_tokens = decision_cfg.get("kv_branching_min_tokens", DEFAULT_KV_BRANCHING_MIN_TOKENS)

        # Parse image(s) if provided
        image_bytes_list: list[bytes] = []
        if image is not None:
            if isinstance(image, (list, tuple)):
                image_bytes_list = [load_image_bytes(img) for img in image if img is not None]
            else:
                image_bytes_list = [load_image_bytes(image)]

        # Deterministic short-circuit: if only 1 option is present, no inference is required
        if len(options) == 1:
            only_key = next(iter(options.keys()))
            only_text = options[only_key]
            return DecisionResponse(
                test_id=test_id,
                decision=only_key,
                decision_text=only_text,
                confidence=1.0,
                latency_ms=0.01,
                duration_ms=0.01,
                candidate_letter=only_key,
                probabilities={only_text: 1.0},
                letter_probabilities={only_key: 1.0},
                mode="forced_move",
                tier=0,
                escalate=False,
                evidence=None,
                cot_scratchpad="Single candidate option provided; executed deterministically.",
                image_attached=bool(image_bytes_list),
            )

        start_t = time.perf_counter()

        # ── Tier 0: Heuristic Rule Gateway (No model required, < 0.05ms) ──────
        rule_match = None
        rule_action = None
        if enable_rules:
            from .rules import get_rule_gateway
            rule_gw = get_rule_gateway()
            rule_match = rule_gw.evaluate_route(context, options)
            rule_action = rule_match.action if rule_match else None

            if (rule_action == Tier0Action.DIRECT_EXIT or rule_action == "DIRECT_EXIT") and rule_match and rule_match.decision:
                win_letter = rule_match.decision
                win_text = rule_match.decision_text or options.get(win_letter, win_letter)
                dur = (time.perf_counter() - start_t) * 1000.0
                full_probs = {opt_txt: (1.0 if k == win_letter else 0.0) for k, opt_txt in options.items()}
                if win_text not in full_probs:
                    full_probs[win_text] = 1.0
                full_letter_probs = {k: (1.0 if k == win_letter else 0.0) for k in options.keys()}
                if win_letter not in full_letter_probs:
                    full_letter_probs[win_letter] = 1.0
                return DecisionResponse(
                    test_id=test_id,
                    decision=win_letter,
                    decision_text=win_text,
                    confidence=1.0,
                    latency_ms=round(dur, 2),
                    duration_ms=round(dur, 2),
                    candidate_letter=win_letter,
                    probabilities=full_probs,
                    letter_probabilities=full_letter_probs,
                    mode="tier0_route",
                    tier=0,
                    escalate=False,
                    cot_scratchpad=f"Tier 0 Route Gateway: [{rule_match.rule_name}] -> DIRECT_EXIT ({rule_match.description})",
                )

        # ── Tier 1 (Tick 1): LUMEN Neuro-Symbolic Invariant Engine + Gemma 4 K=64 Micro-Head ──
        with self._lock:
            # 1. Fast-path logit evaluation (K=64 micro-head direct C-pointer extraction)
            # Runs even on FORCE_COT so Tick 2 reuses the hot KV prefill and Tick 3 fuses the Tick 1 prior
            fast_result = self._fast_path_evaluate(
                context,
                options,
                use_calibrator=use_calibrator,
                image_bytes_list=image_bytes_list if image_bytes_list else None,
            )
            raw_llm_logits = fast_result.get("raw_logits")
            is_llm_calibrated = bool(self.calibrator is not None and use_calibrator is not False)
            labels = list(options.keys())

            # 2. Tier 1 Invariant Fusion via LUMEN (1,000 PoUs + CA Lattice + AMC Boltzmann Gate)
            lumen_fused_result = None
            lumen_eng = None
            use_lumen_flag = kwargs.get("use_lumen", True)

            # Determine effective margin threshold from rule overrides (e.g. Delta >= 0.40 on tool calls)
            rule_margin_thresh = getattr(rule_match, "escalation_margin", None)
            if rule_margin_thresh is None and rule_match and hasattr(rule_match, "tier1_overrides"):
                rule_margin_thresh = rule_match.tier1_overrides.get("margin_threshold")
            effective_margin_threshold = (
                rule_margin_thresh
                if rule_margin_thresh is not None
                else (tier0_margin_threshold if tier0_margin_threshold is not None else 0.20)
            )

            if use_lumen_flag and not bool(image_bytes_list):
                try:
                    lumen_eng = self.get_tier1_lumen(auto_load=True)
                    if lumen_eng is not None:
                        t1_eval_kwargs = {}
                        if "w_lumen" in kwargs and kwargs["w_lumen"] is not None:
                            t1_eval_kwargs["w_lumen"] = float(kwargs["w_lumen"])
                        if "lambda_veto" in kwargs and kwargs["lambda_veto"] is not None:
                            t1_eval_kwargs["lambda_veto"] = float(kwargs["lambda_veto"])
                        if "temperature_llm" in kwargs and kwargs["temperature_llm"] is not None:
                            t1_eval_kwargs["temperature_llm"] = float(kwargs["temperature_llm"])
                        if "entropy_floor" in kwargs and kwargs["entropy_floor"] is not None:
                            t1_eval_kwargs["entropy_floor"] = float(kwargs["entropy_floor"])
                        if "entropy_ceiling" in kwargs and kwargs["entropy_ceiling"] is not None:
                            t1_eval_kwargs["entropy_ceiling"] = float(kwargs["entropy_ceiling"])
                        if "hard_gate_entropy" in kwargs and kwargs["hard_gate_entropy"] is not None:
                            t1_eval_kwargs["hard_gate_entropy"] = float(kwargs["hard_gate_entropy"])

                        t1_res = lumen_eng.evaluate(
                            context=context,
                            options=options,
                            llm_logits=raw_llm_logits,
                            confidence_threshold=cot_threshold if (cot_threshold is not None and cot_threshold > 0.0) else 0.65,
                            entropy_threshold=tier0_entropy_threshold or 0.55,
                            margin_threshold=effective_margin_threshold,
                            llm_logits_calibrated=is_llm_calibrated,
                            **t1_eval_kwargs,
                        )
                        lumen_fused_result = t1_res
                except Exception as l_exc:
                    print(f"[Tier 1 LUMEN] Invariant evaluation failed ({l_exc}); falling back to fast-path")

            tier0_metrics = lumen_fused_result
            tier0_reason = lumen_fused_result.get("action") if lumen_fused_result else None

            # Check if Tier 1 achieved high-confidence invariant exit OR Auto-Accept
            is_no_cot = bool(rule_action and (rule_action == Tier0Action.NO_COT or rule_action == "NO_COT"))
            is_force_cot = bool(rule_action and (rule_action == Tier0Action.FORCE_COT or rule_action == "FORCE_COT" or str(rule_action).startswith("FORCE_COT")))
            is_fast_path_only = bool(cot_threshold <= 0.0 and not is_force_cot and not early_exit)

            effective_conf = lumen_fused_result["confidence"] if lumen_fused_result else fast_result["confidence"]
            effective_margin = (
                lumen_fused_result.get("margin")
                if lumen_fused_result and "margin" in lumen_fused_result
                else fast_result.get("margin", 1.0)
            )
            effective_dom = (
                float(lumen_fused_result.get("pairwise_dominance", 1.0))
                if lumen_fused_result and "pairwise_dominance" in lumen_fused_result
                else (
                    effective_conf / max(effective_conf + (effective_conf - effective_margin), 1e-6)
                    if len(options) > 1
                    else 1.0
                )
            )
            effective_top2_mass = (
                float(lumen_fused_result.get("top2_mass", 1.0))
                if lumen_fused_result and "top2_mass" in lumen_fused_result
                else min(1.0, max(0.0, 2.0 * effective_conf - effective_margin))
            )

            # On tool schema verification (RULE_TOOL_CALL_SCHEMA), if top option already has >2.6x pairwise dominance
            # (dom >= 0.72 and margin >= 0.25), allow Tier 1 exit instead of forcing CoT up to 0.40 margin
            rule_id_str = getattr(rule_match, "rule_id", None) if rule_match else None
            if rule_id_str == "RULE_TOOL_CALL_SCHEMA" and effective_dom >= 0.72 and effective_margin >= 0.25:
                effective_margin_threshold = 0.25
                if lumen_fused_result is not None and lumen_fused_result.get("entropy", 1.0) <= 0.65:
                    lumen_fused_result["action"] = "EXIT_1"

            # Active contradiction check from CA lattice
            v_ca_veto = lumen_fused_result.get("telemetry", {}).get("v_ca_veto", []) if lumen_fused_result else []
            has_active_contradiction = any(float(v) > 0.0 for v in v_ca_veto) if v_ca_veto else False

            # Normalized AMC entropy
            effective_h_amc = (
                lumen_fused_result.get("h_amc")
                if lumen_fused_result and "h_amc" in lumen_fused_result
                else (lumen_fused_result.get("entropy", 1.0) if lumen_fused_result else 1.0)
            )

            # Standard category auto-accept: H_amc <= 0.15, logit margin Delta >= 0.22, pairwise dominance >= 0.66,
            # and single-pass context length (<= 260 words so multi-page policies still verify cross-clause overrides)
            ctx_word_count = len(context.split())
            is_caller_force_cot = bool(cot_threshold is not None and cot_threshold > 1.0)
            is_standard_auto_accept = (
                lumen_fused_result is not None
                and not is_force_cot
                and not is_caller_force_cot
                and not has_active_contradiction
                and effective_h_amc <= 0.15
                and effective_margin >= max(effective_margin_threshold, 0.22)
                and effective_dom >= 0.66
                and ctx_word_count <= 260
            )

            is_lumen_exit = (
                lumen_fused_result is not None
                and lumen_fused_result.get("action") == "EXIT_1"
                and not is_force_cot
                and not is_caller_force_cot
            )

            if (is_lumen_exit or is_no_cot or is_standard_auto_accept or is_fast_path_only) and not is_force_cot and not cyclic_debias:
                win_letter = (
                    lumen_fused_result["decision"]
                    if lumen_fused_result
                    else fast_result["letter"]
                )
                win_text = (
                    lumen_fused_result.get("decision_text") or options.get(win_letter, "")
                    if lumen_fused_result
                    else fast_result["decision"]
                )
                conf = lumen_fused_result["confidence"] if lumen_fused_result else fast_result["confidence"]
                t1_latency = (time.perf_counter() - start_t) * 1000.0

                evidence = None
                if include_evidence:
                    evidence = self.explain_decision(
                        context=context,
                        verdict_letter=win_letter,
                        verdict_text=win_text,
                        image_bytes_list=image_bytes_list if image_bytes_list else None,
                    )

                probs_dict = (
                    {options[k]: round(float(p), 4) for k, p in lumen_fused_result.get("probabilities", {}).items()}
                    if lumen_fused_result
                    else fast_result["probabilities"]
                )
                letter_probs = (
                    lumen_fused_result.get("probabilities")
                    if lumen_fused_result
                    else fast_result["letter_probabilities"]
                )

                return DecisionResponse(
                    test_id=test_id,
                    decision=win_letter,
                    decision_text=win_text,
                    confidence=conf,
                    latency_ms=round(t1_latency, 2),
                    duration_ms=round(t1_latency, 2),
                    candidate_letter=win_letter,
                    probabilities=probs_dict,
                    letter_probabilities=letter_probs,
                    mode="tier1_lumen_fused" if lumen_fused_result else "tier1_fast_path",
                    tier=1,
                    escalate=False,
                    evidence=evidence,
                    cot_scratchpad=f"Tier 1 Auto-Accept (H_amc={effective_h_amc:.4f}, Delta={effective_margin:.4f})" if is_standard_auto_accept else None,
                    image_attached=bool(image_bytes_list),
                    tier1_lumen_metrics=lumen_fused_result,
                    tier0_metrics=lumen_fused_result,
                )

            # 3. Check Tier 2 CoT verification escalation (Tick 2 + Tick 3)
            # Block Tier 2 on NO_COT rules, fast_path_only (cot_threshold <= 0.0), or standard auto-accept
            if is_no_cot or is_standard_auto_accept or (cot_threshold <= 0.0 and not is_force_cot):
                needs_cot = False
                lumen_escalated = False
                margin_escalated = False
            else:
                lumen_escalated = (
                    lumen_fused_result is not None
                    and lumen_fused_result.get("action") == "ESCALATE_COT"
                )
                margin_escalated = (effective_margin < effective_margin_threshold)
                is_cardinality_confident = (
                    (effective_conf >= cot_threshold)
                    or (
                        not is_caller_force_cot
                        and len(options) >= 4
                        and effective_dom >= 0.71
                        and effective_margin >= max(effective_margin_threshold, 0.22)
                    )
                )
                needs_cot = (
                    is_force_cot
                    or lumen_escalated
                    or margin_escalated
                    or (cot_threshold > 0.0 and not is_cardinality_confident)
                )
            if needs_cot and max_cot_tokens > 0 and not image_bytes_list:
                t2_overrides = getattr(rule_match, "tier2_overrides", {}) if rule_match else {}
                effective_max_cot_tokens = t2_overrides.get("max_cot_tokens", max_cot_tokens)
                # Context-length-aware Tier 2 token budget (reusing ctx_word_count from Tier 1 gate):
                # long multi-table/policy prompts (>= 800 words) escalated under default/generic caps
                # (<= 256 tokens, non-FORCE_COT) need enough CoT headroom to finish multi-step extraction,
                # while preserving explicit low caller caps (< 128) and explicit FORCE_COT / higher rule budgets.
                if (
                    not is_force_cot
                    and max_cot_tokens >= 128
                    and effective_max_cot_tokens <= 256
                    and ctx_word_count >= 800
                ):
                    effective_max_cot_tokens = max(effective_max_cot_tokens, 768)
                # Adaptive Token Budget: on shorter prompts (< 800 words) escalating via general uncertainty
                # (not a domain FORCE_COT rule) where Tier 1 already has a moderate pairwise lean (dom >= 0.60),
                # cap CoT to 160 tokens for faster convergence
                elif not is_force_cot and "max_cot_tokens" not in t2_overrides and effective_dom >= 0.60:
                    effective_max_cot_tokens = min(effective_max_cot_tokens, 160)
                effective_cot_temp = t2_overrides.get("temperature", cot_temp if cot_temp is not None else DEFAULT_COT_TEMP)
                t2_preamble = t2_overrides.get("prompt_preamble")
                if cot_prompt:
                    effective_cot_prompt = f"{t2_preamble}\n{cot_prompt}" if t2_preamble else cot_prompt
                else:
                    effective_cot_prompt = t2_preamble

                # Tick 2 Conditioning:
                # 1. Inject explicit LUMEN symbolic/CA invariant locks if present.
                # 2. Bayesian 2-Candidate Credible Set: When 3 <= M <= 4 and the top-2 options hold >= 72% of total
                #    posterior mass (top2_mass >= 0.72), focus verification between Option {c1} and Option {c2}.
                #    For M >= 5 options (where posterior mass is spread across more contenders), leave unconstrained.
                if lumen_fused_result:
                    locked_reasons = lumen_fused_result.get("telemetry", {}).get("locked_reasons", [])
                    if locked_reasons:
                        inv_hint = "Invariant Check: " + "; ".join(locked_reasons[:2])
                        effective_cot_prompt = f"{inv_hint}\n{effective_cot_prompt}" if effective_cot_prompt else inv_hint
                    elif not effective_cot_prompt and (3 <= len(options) <= 4) and effective_top2_mass >= 0.72:
                        c1 = lumen_fused_result.get("decision")
                        c2 = lumen_fused_result.get("runner_up")
                        if c1 and c2 and c1 != c2:
                            effective_cot_prompt = (
                                f"Analysis: Carefully verify the exact facts and constraints in the context "
                                f"to decide between Option {c1} and Option {c2}: "
                            )

                escalation_reason = (
                    f"tier0_rule_{rule_match.rule_name}"
                    if (is_force_cot and rule_match and getattr(rule_match, "rule_name", None))
                    else (
                        f"tier1_low_margin_{effective_margin:.4f}_lt_{effective_margin_threshold:.2f}"
                        if margin_escalated
                        else (
                            f"tier1_low_confidence_{effective_conf:.4f}"
                            if effective_conf < (cot_threshold or 0.65)
                            else (
                                "tier1_lumen_escalate_cot"
                                if lumen_escalated
                                else (str(rule_action) if rule_action else "cot_escalation")
                            )
                        )
                    )
                )
                labels = list(options.keys())
                new_letter, new_text, post_probs, cot_reasoning = self._run_cot_verification(
                    context=context,
                    options=options,
                    labels=labels,
                    use_calibrator=use_calibrator,
                    cot_temp=effective_cot_temp,
                    max_cot_tokens=effective_max_cot_tokens,
                    cot_prompt=effective_cot_prompt,
                    reuse_kv=True,
                )

                # Tick 3: Fuse Post-CoT Logits + Tick 1 Calibrated Fast-Path Prior + LUMEN Invariants
                post_cot_logits = getattr(self, "_last_cot_calibrated_logits", None)
                cot_truncated = bool(getattr(self, "_last_cot_truncated", False))
                tick3_prior_weight = 0.75 if cot_truncated else 0.35
                if post_cot_logits is not None and raw_llm_logits is not None:
                    if lumen_eng is not None and hasattr(lumen_eng, "fuse_post_cot"):
                        new_letter, new_text, post_probs = lumen_eng.fuse_post_cot(
                            options=options,
                            post_cot_logits=post_cot_logits,
                            fast_logits=raw_llm_logits,
                            tick1_result=lumen_fused_result,
                            cot_scratchpad=(None if cot_truncated else cot_reasoning),
                            prior_weight=tick3_prior_weight,
                        )
                    else:
                        fused_l = np.asarray(post_cot_logits, dtype=np.float64) + tick3_prior_weight * np.asarray(raw_llm_logits, dtype=np.float64)
                        post_probs = softmax(fused_l)
                        new_top = int(np.argmax(post_probs))
                        new_letter = labels[new_top]
                        new_text = options[new_letter]

                latency_ms = (time.perf_counter() - start_t) * 1000.0
                evidence = None
                if include_evidence:
                    evidence = self.explain_decision(
                        context=context,
                        verdict_letter=new_letter,
                        verdict_text=new_text,
                        image_bytes_list=image_bytes_list if image_bytes_list else None,
                    )
                return DecisionResponse(
                    test_id=test_id,
                    decision=new_letter,
                    decision_text=new_text,
                    confidence=round(float(np.max(post_probs)), 4),
                    latency_ms=round(latency_ms, 2),
                    duration_ms=round(latency_ms, 2),
                    candidate_letter=new_letter,
                    probabilities={options[k]: round(float(p), 4) for k, p in zip(labels, post_probs)},
                    letter_probabilities={k: round(float(p), 4) for k, p in zip(labels, post_probs)},
                    mode="cot_verified",
                    tier=2,
                    escalate=float(np.max(post_probs)) < 0.60,
                    evidence=evidence,
                    cot_scratchpad=cot_reasoning,
                    image_attached=bool(image_bytes_list),
                    tier0_escalation_reason=escalation_reason,
                    tier0_metrics=lumen_fused_result,
                )

            # 3. CoT not triggered: fast-path confident.
            # If cyclic_debias is requested, run debiasing on the fast-path.
            if cyclic_debias:
                labels = list(options.keys())
                probs = debiased_cyclic_evaluate(
                    self,
                    context,
                    [options[k] for k in labels],
                    image_bytes_list=image_bytes_list if image_bytes_list else None,
                    use_calibrator=use_calibrator,
                    kv_branching=bool(kv_branching),
                    kv_branching_min_tokens=kv_branching_min_tokens or DEFAULT_KV_BRANCHING_MIN_TOKENS,
                )
                latency_ms = (time.perf_counter() - start_t) * 1000.0
                top_idx = int(np.argmax(probs))
                top_letter = labels[top_idx]
                top_conf = float(probs[top_idx])

                evidence = None
                if include_evidence:
                    evidence = self.explain_decision(
                        context=context,
                        verdict_letter=top_letter,
                        verdict_text=options[top_letter],
                        image_bytes_list=image_bytes_list if image_bytes_list else None,
                    )
                return DecisionResponse(
                    test_id=test_id,
                    decision=top_letter,
                    decision_text=options[top_letter],
                    confidence=round(top_conf, 4),
                    latency_ms=round(latency_ms, 2),
                    duration_ms=round(latency_ms, 2),
                    candidate_letter=top_letter,
                    probabilities={options[k]: round(float(p), 4) for k, p in zip(labels, probs)},
                    letter_probabilities={k: round(float(p), 4) for k, p in zip(labels, probs)},
                    mode="cyclic_debiased",
                    tier=1,
                    escalate=top_conf < 0.60,
                    evidence=evidence,
                    cot_scratchpad=None,
                    image_attached=bool(image_bytes_list),
                    tier0_escalation_reason=tier0_reason,
                    tier0_metrics=tier0_metrics,
                )

            # 4. Standard fast-path without cyclic debiasing
            win_let = lumen_fused_result["decision"] if lumen_fused_result else fast_result["letter"]
            win_txt = lumen_fused_result.get("decision_text") or options.get(win_let, "") if lumen_fused_result else fast_result["decision"]
            win_cnf = lumen_fused_result["confidence"] if lumen_fused_result else fast_result["confidence"]
            win_probs = {options[k]: round(float(p), 4) for k, p in lumen_fused_result.get("probabilities", {}).items()} if lumen_fused_result else fast_result["probabilities"]
            win_let_probs = lumen_fused_result.get("probabilities") if lumen_fused_result else fast_result.get("letter_probabilities")
            win_mode = "tier1_lumen_fused" if lumen_fused_result else "fast_path"
            t1_dur = (time.perf_counter() - start_t) * 1000.0

            evidence = None
            if include_evidence:
                evidence = self.explain_decision(
                    context=context,
                    verdict_letter=win_let,
                    verdict_text=win_txt,
                    image_bytes_list=image_bytes_list if image_bytes_list else None,
                )

            return DecisionResponse(
                test_id=test_id,
                decision=win_let,
                decision_text=win_txt,
                confidence=win_cnf,
                latency_ms=round(t1_dur, 2),
                duration_ms=round(t1_dur, 2),
                candidate_letter=win_let,
                probabilities=win_probs,
                letter_probabilities=win_let_probs,
                mode=win_mode,
                tier=1,
                escalate=win_cnf < 0.60,
                evidence=evidence,
                cot_scratchpad=None,
                image_attached=bool(image_bytes_list),
                tier1_lumen_metrics=lumen_fused_result,
                tier0_escalation_reason=tier0_reason,
                tier0_metrics=tier0_metrics,
            )

    def classify(
        self,
        text: str,
        candidates: list[str],
        early_exit: bool = True,
        force_tier0: bool = False,
        tau_entropy: float = 0.55,
        tau_margin: float = 0.20,
        tau_ood: float = 0.40,
    ) -> dict[str, Any]:
        """Classifies text against candidates via Tier 0 Routes, Tier 1 LUMEN, or Tier 2 escalation."""
        t0 = time.perf_counter()
        alphabet = [chr(ord("A") + i) for i in range(len(candidates))]
        options = {alphabet[i]: candidates[i] for i in range(len(candidates))}

        res = self.decide(context=text, options=options, enable_rules=early_exit, use_lumen=early_exit)
        total_lat = (time.perf_counter() - t0) * 1000.0
        return {
            "tier": res.tier,
            "decision": res.decision_text or res.decision,
            "confidence": res.confidence,
            "latency_ms": round(total_lat, 2),
            "mode": res.mode,
            "escalated_from_tier0": res.tier > 1,
            "tier0_reason": res.tier0_escalation_reason,
            "probabilities": res.probabilities,
            "tier1_lumen_metrics": res.tier1_lumen_metrics,
        }

    def extract_audit(
        self,
        context: str,
        locked_choice: str,
        image: str | bytes | Path | list[str | bytes | Path] | None = None,
        max_tokens: int = 192,
        temperature: float = 0.1,
    ) -> DecisionEvidence:
        """
        Asymmetric post-verdict quote extraction ensuring zero logit poisoning.
        Extracts verbatim source quotes and operational justification AFTER decision is locked.
        """
        verdict_letter = locked_choice if len(locked_choice) == 1 and locked_choice.isalpha() else "A"
        verdict_text = locked_choice
        image_bytes_list: list[bytes] = []
        if image is not None:
            if isinstance(image, (list, tuple)):
                image_bytes_list = [load_image_bytes(img) for img in image if img is not None]
            else:
                image_bytes_list = [load_image_bytes(image)]
        return self.explain_decision(
            context=context,
            verdict_letter=verdict_letter,
            verdict_text=verdict_text,
            image_bytes_list=image_bytes_list or None,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def create_session(
        self,
        system_prompt: str,
        temperature: float = 1.0,
        cot_threshold: float = 0.85,
        cot_max_tokens: int = 32,
        cot_prompt: str | None = None,
        cot_conclusion: str | None = None,
        bias_offsets: dict[str, float] | None = None,
        prompt_formatter: Any | None = None,
        start_worker: bool = True,
        sparse_logit_proj: bool | str | None = None,
    ):
        """
        Creates a pinned agent session wrapping DecisionBridge.
        Pins an invariant rulebook into KV cache sequence 0 and returns an asynchronous, tick-ready worker.
        """
        from .bridge import DecisionBridge

        bridge = DecisionBridge(
            system_prompt=system_prompt,
            temperature=temperature,
            cot_threshold=cot_threshold,
            cot_max_tokens=cot_max_tokens,
            cot_prompt=cot_prompt,
            cot_conclusion=cot_conclusion,
            bias_offsets=bias_offsets,
            prompt_formatter=prompt_formatter,
            engine=self,
            sparse_logit_proj=sparse_logit_proj,
        )
        if start_worker:
            bridge.start_worker()
        return bridge


# Public unified client alias
GevvaEngine = GemmaDecisionEngine

