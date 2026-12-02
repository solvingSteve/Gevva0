"""Dynamic loader for LUMEN's chess domain cartridge (`evaluator.py`, default `Chess_Leela_BT4_Blindspots`)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

DEFAULT_CARTRIDGE_ID = "Chess_Leela_BT4_Blindspots"
CARTRIDGE_ID = os.environ.get("GEVVA0_CHESS_CARTRIDGE", DEFAULT_CARTRIDGE_ID).strip() or DEFAULT_CARTRIDGE_ID
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EVAL_CACHE: dict[str, ModuleType] = {}


def set_chess_cartridge_id(cartridge_id: str) -> str:
    global CARTRIDGE_ID
    CARTRIDGE_ID = cartridge_id.strip() or DEFAULT_CARTRIDGE_ID
    os.environ["GEVVA0_CHESS_CARTRIDGE"] = CARTRIDGE_ID
    return CARTRIDGE_ID


def find_chess_cartridge_dir(cartridge_id: str | None = None) -> Path | None:
    """Locate the target chess LUMEN cartridge directory (e.g. `Chess_Leela_BT4_Blindspots`)."""
    target_id = (cartridge_id or CARTRIDGE_ID).strip()
    candidates: list[Path] = []
    try:
        if str(_PROJECT_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(_PROJECT_ROOT / "src"))
        from gevva0.tier1_lumen import _ensure_lumen_on_sys_path

        _ensure_lumen_on_sys_path()
        from lumen.config import find_project_root

        candidates.append(find_project_root() / "cartridges")
    except Exception:
        pass

    candidates.extend(
        [
            Path("cartridges"),
            _PROJECT_ROOT / "cartridges",
        ]
    )

    for cdir in candidates:
        if not cdir.is_dir():
            continue
        exact = cdir / target_id
        if exact.is_dir() and (exact / "cartridge.yaml").is_file() and (exact / "evaluator.py").is_file():
            return exact
        for item in sorted(cdir.iterdir()):
            if (
                item.is_dir()
                and target_id.lower() in item.name.lower()
                and (item / "cartridge.yaml").is_file()
                and (item / "evaluator.py").is_file()
            ):
                return item
    return None


def load_chess_evaluator(cartridge_id: str | None = None) -> ModuleType:
    """Load and cache `<cartridge_id>/evaluator.py` as a Python module."""
    target_id = (cartridge_id or CARTRIDGE_ID).strip()
    if target_id in _EVAL_CACHE:
        return _EVAL_CACHE[target_id]

    cdir = find_chess_cartridge_dir(target_id)
    if cdir is None:
        raise FileNotFoundError(
            f"Could not locate LUMEN {target_id} cartridge directory. "
            f"Expected C:\\code\\LUMEN\\cartridges\\{target_id}\\evaluator.py."
        )

    eval_py = cdir / "evaluator.py"
    mod_name = f"lumen_{target_id.lower()}_evaluator"
    spec = importlib.util.spec_from_file_location(mod_name, str(eval_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {eval_py}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _EVAL_CACHE[target_id] = mod
    return mod
