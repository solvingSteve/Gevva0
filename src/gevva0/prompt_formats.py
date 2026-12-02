"""Model-family prompt formatting and stop-token helpers for multi-LLM compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .sparse_logits import is_gemma4_model

COMMON_STOP_STRINGS: tuple[str, ...] = (
    "<turn|>",
    "<end_of_turn>",
    "<|turn>",
    "<channel|>",
    "<|channel>",
    "<|im_end|>",
    "<|im_start|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|endoftext|>",
    "<|end|>",
    "</s>",
)


def detect_prompt_format(llm: Any = None, model_path: str | Path | None = None) -> str:
    """Detect the appropriate turn-wrapper format from GGUF metadata or model filename.

    Returns one of:
      'gemma4', 'gemma', 'chatml_nothink', 'chatml', 'llama3', 'mistral', 'generic'.
    Defaults to 'gemma4' when both `llm` and `model_path` are None so uninitialized
    `GemmaDecisionEngine.__new__` test fixtures retain byte-for-byte Gemma 4 tags.
    """
    if llm is None and model_path is None:
        return "gemma4"

    meta: dict[str, Any] = {}
    if llm is not None:
        raw_meta = getattr(llm, "metadata", None)
        if isinstance(raw_meta, dict):
            meta = raw_meta

    arch = str(meta.get("general.architecture", "")).strip().lower()
    gen_name = str(meta.get("general.name", "")).strip().lower()
    tmpl = str(meta.get("tokenizer.chat_template", ""))
    path_low = str(model_path or "").lower()
    combined = f"{arch} {gen_name} {path_low}"

    if arch == "gemma4" or "<|turn>" in tmpl or is_gemma4_model(llm=llm, model_path=model_path):
        return "gemma4"

    if arch in ("gemma", "gemma2", "gemma3", "gemma3n") or "<start_of_turn>" in tmpl or "gemma" in path_low:
        return "gemma"

    if (
        "<|im_start|>" in tmpl
        or arch.startswith(("qwen", "yi", "internlm", "smollm"))
        or any(k in path_low for k in ("qwen", "chatml"))
    ):
        is_qwen3_series = any(k in combined for k in ("qwen3", "qwen-3", "qwen_3"))
        if "<think>" in tmpl or is_qwen3_series:
            return "chatml_nothink"
        return "chatml"

    if "<|start_header_id|>" in tmpl or any(k in combined for k in ("llama-3", "llama3", "llama-4", "llama4")):
        return "llama3"

    if "[INST]" in tmpl or "mistral" in combined:
        return "mistral"

    return "generic"


def get_turn_wrappers(prompt_format: str) -> tuple[str, str]:
    """Return `(user_open, user_close_asst_open)` turn markers for the given format."""
    if prompt_format == "gemma4":
        return (
            "<|turn>user\n",
            "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
        )
    if prompt_format == "gemma":
        return (
            "<start_of_turn>user\n",
            "<end_of_turn>\n<start_of_turn>model\n",
        )
    if prompt_format == "chatml_nothink":
        return (
            "<|im_start|>user\n",
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    if prompt_format == "chatml":
        return (
            "<|im_start|>user\n",
            "<|im_end|>\n<|im_start|>assistant\n",
        )
    if prompt_format == "llama3":
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n",
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        )
    if prompt_format == "mistral":
        return (
            "[INST] ",
            " [/INST]",
        )
    return (
        "User:\n",
        "\n\nAssistant:\n",
    )


def collect_stop_tokens(llm: Any) -> set[int]:
    """Collect EOS + single-token special stop markers supported by `llm`'s tokenizer."""
    stops = {int(llm.token_eos())}
    for s in COMMON_STOP_STRINGS:
        toks = llm.tokenize(s.encode("utf-8"), add_bos=False, special=True)
        # Require a single special token so unknown markers never pollute stop tokens with '<'
        if toks and len(toks) == 1:
            stops.add(int(toks[0]))
    return stops
