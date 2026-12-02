"""Project Gevva0: 3-Tier Cascading Decision Engine.
Tier 0: Rule-Based Heuristic Routing System (Routes) [< 50 us]
Tier 1: Neuro-Symbolic Invariant Reasoning Engine (LUMEN + Gemma 4 / Pluggable LLM) [~40-50 ms]
Tier 2: Hot-KV Bounded Chain-of-Thought (256 Tokens) [~500 ms]
"""

from pathlib import Path
import sys

_VENDOR_LLAMA_DIR = str(Path(__file__).resolve().parents[2] / "vendor" / "llama_cpp_python")
if Path(_VENDOR_LLAMA_DIR).is_dir() and _VENDOR_LLAMA_DIR not in sys.path:
    sys.path.insert(0, _VENDOR_LLAMA_DIR)

from .calibration import TemperatureCalibrator, brier_score, ece, softmax
from .engine import GemmaDecisionEngine, GevvaEngine, debiased_cyclic_evaluate
from .tier1_lumen import LumenTier1Engine, get_tier1_lumen_engine
from .bridge import DecisionBridge, DecisionRequest, DecisionResult, Tier0DecisionBridge
from .audit import DecisionEvidence, explain_decision
from .profiles import HARDWARE_PRESETS, estimate_vram_usage
from .sparse_logits import SparseLogitProjector, is_gemma4_model

__version__ = "0.2.0"

__all__ = [
    "GevvaEngine",
    "GemmaDecisionEngine",
    "LumenTier1Engine",
    "get_tier1_lumen_engine",
    "debiased_cyclic_evaluate",
    "DecisionBridge",
    "Tier0DecisionBridge",
    "DecisionRequest",
    "DecisionResult",
    "TemperatureCalibrator",
    "brier_score",
    "ece",
    "softmax",
    "DecisionEvidence",
    "explain_decision",
    "HARDWARE_PRESETS",
    "estimate_vram_usage",
    "SparseLogitProjector",
    "is_gemma4_model",
    "__version__",
]
