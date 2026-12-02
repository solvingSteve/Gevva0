"""Chess.com "Neo"-inspired supersampled chess piece renderer using Pillow + Pygame."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import pygame
from PIL import Image, ImageDraw

# Piece codes matching Chess_Expert/evaluator.py
# White: 1=P, 2=N, 3=B, 4=R, 5=Q, 6=K
# Black: -1=p, -2=n, -3=b, -4=r, -5=q, -6=k

_WHITE_FILL = (249, 249, 247, 255)      # #F9F9F7 crisp ivory
_WHITE_SHADE = (224, 224, 217, 255)     # subtle right-side Neo shading
_WHITE_OUTLINE = (49, 46, 43, 255)      # #312E2B dark charcoal
_WHITE_DETAIL = (49, 46, 43, 255)

_BLACK_FILL = (72, 69, 66, 255)         # #484542 rich slate charcoal
_BLACK_SHADE = (53, 50, 48, 255)        # deeper right-side tone
_BLACK_OUTLINE = (31, 30, 28, 255)      # #1F1E1C crisp outline
_BLACK_DETAIL = (152, 149, 143, 255)    # crisp interior highlight lines


def _pt(cx: float, cy: float, s: float, x: float, y: float) -> Tuple[float, float]:
    """Map normalized coordinates [-0.5, 0.5] -> pixel coordinates in supersampled canvas."""
    return (cx + x * s, cy + y * s)


def _poly(cx: float, cy: float, s: float, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [_pt(cx, cy, s, x, y) for x, y in pts]


def _ellipse_box(cx: float, cy: float, s: float, x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [cx + x0 * s, cy + y0 * s, cx + x1 * s, cy + y1 * s]


def _draw_filled_poly(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    width: int,
) -> None:
    draw.polygon(pts, fill=fill)
    if len(pts) >= 2:
        draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def _draw_pawn(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.036)))

    # Base plinth
    base_pts = _poly(
        cx, cy, s,
        [
            (-0.26, 0.40), (-0.28, 0.34), (-0.21, 0.27),
            (0.21, 0.27), (0.28, 0.34), (0.26, 0.40),
        ],
    )
    # Stem / body
    stem_pts = _poly(
        cx, cy, s,
        [
            (-0.18, 0.27), (-0.11, 0.09), (-0.09, -0.05),
            (0.09, -0.05), (0.11, 0.09), (0.18, 0.27),
        ],
    )
    draw.polygon(stem_pts, fill=fill)
    # Right-side Neo shading on stem
    draw.polygon(
        _poly(cx, cy, s, [(0.02, -0.05), (0.09, -0.05), (0.11, 0.09), (0.18, 0.27), (0.03, 0.27)]),
        fill=shade,
    )
    draw.line(stem_pts + [stem_pts[0]], fill=out, width=w, joint="curve")

    # Base over stem bottom
    draw.polygon(base_pts, fill=fill)
    draw.polygon(
        _poly(cx, cy, s, [(0.02, 0.27), (0.21, 0.27), (0.28, 0.34), (0.26, 0.40), (0.02, 0.40)]),
        fill=shade,
    )
    draw.line(base_pts + [base_pts[0]], fill=out, width=w, joint="curve")

    # Collar ring
    collar = _ellipse_box(cx, cy, s, -0.15, -0.10, 0.15, -0.01)
    draw.rounded_rectangle(collar, radius=max(2, int(s * 0.03)), fill=fill, outline=out, width=w)

    # Head sphere
    head = _ellipse_box(cx, cy, s, -0.145, -0.35, 0.145, -0.06)
    draw.ellipse(head, fill=fill, outline=out, width=w)
    if not is_white:
        draw.arc(_ellipse_box(cx, cy, s, -0.11, -0.31, 0.08, -0.12), start=200, end=310, fill=det, width=max(1, w // 2))


def _draw_rook(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.036)))

    # Lower base
    base_pts = _poly(
        cx, cy, s,
        [
            (-0.30, 0.40), (-0.30, 0.32), (-0.23, 0.25),
            (0.23, 0.25), (0.30, 0.32), (0.30, 0.40),
        ],
    )
    # Tower shaft
    shaft_pts = _poly(
        cx, cy, s,
        [
            (-0.20, 0.25), (-0.17, -0.13), (0.17, -0.13), (0.20, 0.25),
        ],
    )
    # Battlements (crown)
    crown_pts = _poly(
        cx, cy, s,
        [
            (-0.18, -0.13), (-0.24, -0.21), (-0.24, -0.38),
            (-0.14, -0.38), (-0.14, -0.30), (-0.06, -0.30), (-0.06, -0.38),
            (0.06, -0.38), (0.06, -0.30), (0.14, -0.30), (0.14, -0.38),
            (0.24, -0.38), (0.24, -0.21), (0.18, -0.13),
        ],
    )

    draw.polygon(shaft_pts, fill=fill)
    draw.polygon(_poly(cx, cy, s, [(0.02, -0.13), (0.17, -0.13), (0.20, 0.25), (0.02, 0.25)]), fill=shade)
    draw.line(shaft_pts + [shaft_pts[0]], fill=out, width=w, joint="curve")

    draw.polygon(crown_pts, fill=fill)
    draw.polygon(
        _poly(cx, cy, s, [(0.02, -0.30), (0.06, -0.30), (0.06, -0.38), (0.14, -0.38), (0.14, -0.30), (0.24, -0.38), (0.24, -0.21), (0.18, -0.13), (0.02, -0.13)]),
        fill=shade,
    )
    draw.line(crown_pts + [crown_pts[0]], fill=out, width=w, joint="curve")

    draw.polygon(base_pts, fill=fill)
    draw.polygon(_poly(cx, cy, s, [(0.02, 0.25), (0.23, 0.25), (0.30, 0.32), (0.30, 0.40), (0.02, 0.40)]), fill=shade)
    draw.line(base_pts + [base_pts[0]], fill=out, width=w, joint="curve")

    # Crisp Neo horizontal detail lines
    line_col = out if is_white else det
    lw = max(1, int(round(s * 0.024)))
    draw.line([_pt(cx, cy, s, -0.17, -0.13), _pt(cx, cy, s, 0.17, -0.13)], fill=line_col, width=lw)
    draw.line([_pt(cx, cy, s, -0.20, 0.25), _pt(cx, cy, s, 0.20, 0.25)], fill=line_col, width=lw)


def _draw_knight(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.036)))

    base_pts = _poly(
        cx, cy, s,
        [
            (-0.29, 0.40), (-0.29, 0.33), (-0.22, 0.26),
            (0.22, 0.26), (0.29, 0.33), (0.29, 0.40),
        ],
    )
    horse_pts = _poly(
        cx, cy, s,
        [
            (-0.19, 0.26), (-0.15, 0.10), (-0.06, -0.02),
            (-0.14, -0.04), (-0.22, -0.01), (-0.27, -0.05),
            (-0.25, -0.14), (-0.12, -0.25), (-0.13, -0.37),
            (-0.04, -0.30), (0.02, -0.38), (0.09, -0.30),
            (0.21, -0.20), (0.26, -0.02), (0.24, 0.17), (0.20, 0.26),
        ],
    )

    draw.polygon(horse_pts, fill=fill)
    # Right-side Neo mane shading
    draw.polygon(
        _poly(
            cx, cy, s,
            [(0.06, -0.30), (0.21, -0.20), (0.26, -0.02), (0.24, 0.17), (0.20, 0.26), (0.07, 0.26), (0.12, 0.05)],
        ),
        fill=shade,
    )
    draw.line(horse_pts + [horse_pts[0]], fill=out, width=w, joint="curve")

    draw.polygon(base_pts, fill=fill)
    draw.polygon(_poly(cx, cy, s, [(0.02, 0.26), (0.22, 0.26), (0.29, 0.33), (0.29, 0.40), (0.02, 0.40)]), fill=shade)
    draw.line(base_pts + [base_pts[0]], fill=out, width=w, joint="curve")

    # Eye & nostril & mane accent
    eye_col = out if is_white else det
    draw.ellipse(_ellipse_box(cx, cy, s, -0.11, -0.21, -0.05, -0.15), fill=eye_col)
    draw.ellipse(_ellipse_box(cx, cy, s, -0.24, -0.11, -0.19, -0.06), fill=eye_col)
    if not is_white:
        draw.line(
            _poly(cx, cy, s, [(0.09, -0.22), (0.17, -0.06), (0.16, 0.14)]),
            fill=det,
            width=max(1, w // 2),
        )


def _draw_bishop(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.036)))

    # Ribbon base arcs
    left_rib = _poly(cx, cy, s, [(-0.30, 0.39), (-0.18, 0.30), (-0.02, 0.34), (-0.10, 0.42)])
    right_rib = _poly(cx, cy, s, [(0.30, 0.39), (0.18, 0.30), (0.02, 0.34), (0.10, 0.42)])
    _draw_filled_poly(draw, left_rib, fill, out, w)
    _draw_filled_poly(draw, right_rib, shade, out, w)

    # Pedestal + collar
    ped_pts = _poly(cx, cy, s, [(-0.18, 0.30), (-0.13, 0.17), (0.13, 0.17), (0.18, 0.30)])
    _draw_filled_poly(draw, ped_pts, fill, out, w)

    # Mitre body
    mitre_pts = _poly(
        cx, cy, s,
        [
            (-0.13, 0.17), (-0.19, 0.03), (-0.17, -0.13),
            (-0.07, -0.27), (0.0, -0.34), (0.07, -0.27),
            (0.17, -0.13), (0.19, 0.03), (0.13, 0.17),
        ],
    )
    draw.polygon(mitre_pts, fill=fill)
    draw.polygon(
        _poly(cx, cy, s, [(0.0, -0.34), (0.07, -0.27), (0.17, -0.13), (0.19, 0.03), (0.13, 0.17), (0.02, 0.17)]),
        fill=shade,
    )
    draw.line(mitre_pts + [mitre_pts[0]], fill=out, width=w, joint="curve")

    # Top finial knob
    draw.ellipse(_ellipse_box(cx, cy, s, -0.055, -0.42, 0.055, -0.31), fill=fill, outline=out, width=w)

    # Diagonal Neo mitre slit + collar line
    detail_col = out if is_white else det
    lw = max(2, int(round(s * 0.032)))
    draw.line([_pt(cx, cy, s, -0.07, -0.17), _pt(cx, cy, s, 0.08, -0.02)], fill=detail_col, width=lw)
    draw.line([_pt(cx, cy, s, -0.13, 0.17), _pt(cx, cy, s, 0.13, 0.17)], fill=detail_col, width=max(1, lw - 1))


def _draw_queen(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.035)))

    # 5-point crown rays
    body_pts = _poly(
        cx, cy, s,
        [
            (-0.24, 0.28), (-0.34, -0.17), (-0.17, 0.02),
            (-0.16, -0.28), (-0.06, -0.02), (0.0, -0.33),
            (0.06, -0.02), (0.16, -0.28), (0.17, 0.02),
            (0.34, -0.17), (0.24, 0.28),
        ],
    )
    draw.polygon(body_pts, fill=fill)
    draw.polygon(
        _poly(
            cx, cy, s,
            [(0.0, -0.33), (0.06, -0.02), (0.16, -0.28), (0.17, 0.02), (0.34, -0.17), (0.24, 0.28), (0.0, 0.28)],
        ),
        fill=shade,
    )
    draw.line(body_pts + [body_pts[0]], fill=out, width=w, joint="curve")

    # Coronet pearls on the 5 tips
    tips = [(-0.35, -0.21), (-0.17, -0.32), (0.0, -0.37), (0.17, -0.32), (0.35, -0.21)]
    r = 0.048
    for tx, ty in tips:
        draw.ellipse(_ellipse_box(cx, cy, s, tx - r, ty - r, tx + r, ty + r), fill=fill, outline=out, width=max(2, w - 1))

    # Double base band
    base_pts = _poly(
        cx, cy, s,
        [(-0.25, 0.28), (0.25, 0.28), (0.29, 0.35), (0.26, 0.41), (-0.26, 0.41), (-0.29, 0.35)],
    )
    _draw_filled_poly(draw, base_pts, fill, out, w)
    line_col = out if is_white else det
    draw.line([_pt(cx, cy, s, -0.23, 0.34), _pt(cx, cy, s, 0.23, 0.34)], fill=line_col, width=max(1, w // 2))


def _draw_king(draw: ImageDraw.ImageDraw, s: float, is_white: bool) -> None:
    cx = cy = s * 0.5
    fill = _WHITE_FILL if is_white else _BLACK_FILL
    shade = _WHITE_SHADE if is_white else _BLACK_SHADE
    out = _WHITE_OUTLINE if is_white else _BLACK_OUTLINE
    det = _WHITE_DETAIL if is_white else _BLACK_DETAIL
    w = max(2, int(round(s * 0.035)))

    # Top cross
    cw = max(2, int(round(s * 0.055)))
    cross_col = fill
    # Draw cross outline then fill
    draw.line([_pt(cx, cy, s, 0.0, -0.43), _pt(cx, cy, s, 0.0, -0.22)], fill=out, width=cw + w * 2)
    draw.line([_pt(cx, cy, s, -0.10, -0.34), _pt(cx, cy, s, 0.10, -0.34)], fill=out, width=cw + w * 2)
    draw.line([_pt(cx, cy, s, 0.0, -0.42), _pt(cx, cy, s, 0.0, -0.22)], fill=cross_col, width=cw)
    draw.line([_pt(cx, cy, s, -0.09, -0.34), _pt(cx, cy, s, 0.09, -0.34)], fill=cross_col, width=cw)

    # Crown lobes
    crown_pts = _poly(
        cx, cy, s,
        [
            (-0.24, 0.27), (-0.33, 0.03), (-0.31, -0.14), (-0.18, -0.21),
            (-0.06, -0.15), (0.0, -0.22), (0.06, -0.15), (0.18, -0.21),
            (0.31, -0.14), (0.33, 0.03), (0.24, 0.27),
        ],
    )
    draw.polygon(crown_pts, fill=fill)
    draw.polygon(
        _poly(
            cx, cy, s,
            [(0.0, -0.22), (0.06, -0.15), (0.18, -0.21), (0.31, -0.14), (0.33, 0.03), (0.24, 0.27), (0.0, 0.27)],
        ),
        fill=shade,
    )
    draw.line(crown_pts + [crown_pts[0]], fill=out, width=w, joint="curve")

    # Center rib line
    line_col = out if is_white else det
    draw.line([_pt(cx, cy, s, 0.0, -0.20), _pt(cx, cy, s, 0.0, 0.24)], fill=line_col, width=max(1, w // 2))

    # Base plinth
    base_pts = _poly(
        cx, cy, s,
        [(-0.26, 0.27), (0.26, 0.27), (0.30, 0.34), (0.27, 0.41), (-0.27, 0.41), (-0.30, 0.34)],
    )
    _draw_filled_poly(draw, base_pts, fill, out, w)
    draw.line([_pt(cx, cy, s, -0.24, 0.34), _pt(cx, cy, s, 0.24, 0.34)], fill=line_col, width=max(1, w // 2))


_DRAW_FN = {
    1: _draw_pawn,
    2: _draw_knight,
    3: _draw_bishop,
    4: _draw_rook,
    5: _draw_queen,
    6: _draw_king,
}


class PieceSet:
    """Caches 4x supersampled Chess.com Neo-style Pygame piece surfaces."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[int, int], pygame.Surface] = {}

    def get_surface(self, piece_code: int, size: int) -> pygame.Surface:
        size = max(12, int(size))
        key = (int(piece_code), size)
        surf = self._cache.get(key)
        if surf is not None:
            return surf

        ss_size = size * 4
        img = Image.new("RGBA", (ss_size, ss_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        pt = abs(int(piece_code))
        is_white = int(piece_code) > 0
        fn = _DRAW_FN.get(pt)
        if fn is not None:
            fn(draw, float(ss_size), is_white)

        down = img.resize((size, size), resample=Image.Resampling.LANCZOS)
        raw = down.tobytes()
        surf = pygame.image.fromstring(raw, (size, size), "RGBA")
        if pygame.display.get_surface() is not None:
            surf = surf.convert_alpha()
        self._cache[key] = surf
        return surf

    def prewarm(self, sizes: tuple[int, ...] = (76, 20)) -> None:
        for sz in sizes:
            for code in (1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6):
                self.get_surface(code, sz)
