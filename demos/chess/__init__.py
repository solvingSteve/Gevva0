"""Gevva0 Chess Demo powered by LUMEN + Chess_Leela_BT4_Blindspots Cartridge + Gemma 4 26B."""

from __future__ import annotations

__all__ = [
    "CARTRIDGE_ID",
    "find_chess_cartridge_dir",
    "load_chess_evaluator",
]

try:
    from .cartridge_bridge import CARTRIDGE_ID, find_chess_cartridge_dir, load_chess_evaluator
except ImportError:
    from cartridge_bridge import CARTRIDGE_ID, find_chess_cartridge_dir, load_chess_evaluator
