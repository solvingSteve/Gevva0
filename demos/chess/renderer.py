"""Chess.com Green/Tan Board & Neo Piece Pygame Renderer + LUMEN & Gemma 4 Teacher SCRIBE."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pygame

from brain import BaseChessBrain
from cartridge_bridge import CARTRIDGE_ID, load_chess_evaluator
from game import CLOCK_PRESETS, ChessClock, ChessGame
from pieces import PieceSet
from teacher_scribe import LANGUAGE_BY_CODE, TEACHER_LANGUAGES

_EV = load_chess_evaluator()
MATE_SCORE: int = _EV.MATE_SCORE
FILES: str = _EV.FILES


class ChessRenderer:
    WIN_WIDTH = 1360
    WIN_HEIGHT = 860

    BOARD_X = 56
    BOARD_Y = 94
    SQ_SIZE = 84
    BOARD_SIZE = SQ_SIZE * 8  # 672
    EVAL_X = 18
    EVAL_W = 26

    SIDEBAR_X = 752
    SIDEBAR_Y = 20
    SIDEBAR_W = 590
    SIDEBAR_H = 820

    PALETTE = {
        "bg": (48, 46, 43),            # #302E2B Chess.com slate background
        "sidebar": (38, 36, 33),       # #262421
        "card": (49, 46, 43),          # #312E2B
        "card_alt": (57, 54, 50),
        "border": (72, 69, 65),
        "sq_light": (238, 238, 210),   # #EEEED2 Chess.com tan
        "sq_dark": (118, 150, 86),     # #769656 Chess.com green
        "hl_light": (246, 246, 105),   # #F6F669 last move / selected light
        "hl_dark": (186, 202, 43),     # #BACA2B last move / selected dark
        "annot_red": (235, 97, 80),    # #EB6150 right-click square mark
        "check_red": (232, 62, 54),
        "green_btn": (129, 182, 76),   # #81B64C Chess.com action green
        "green_dark": (89, 134, 48),
        "cyan": (56, 205, 225),
        "gold": (240, 195, 65),
        "amber": (245, 158, 45),
        "rose": (235, 87, 87),
        "white": (255, 255, 255),
        "text_dim": (186, 186, 182),
        "text_muted": (132, 130, 126),
        "clock_active_bg": (255, 255, 255),
        "clock_active_fg": (38, 36, 33),
        "clock_idle_bg": (43, 40, 38),
        "clock_idle_fg": (155, 152, 146),
        "clock_low_bg": (178, 52, 46),
    }

    def __init__(self, fullscreen: bool = False, llm_label: str = "Teacher LLM") -> None:
        pygame.init()
        flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((self.WIN_WIDTH, self.WIN_HEIGHT), flags)
        pygame.display.set_caption(f"GEVVA0 CHESS // LUMEN [{CARTRIDGE_ID}] + {llm_label}")
        self._init_fonts()
        self.pieces = PieceSet()
        self.pieces.prewarm((76, 22, 58))

        self.buttons: Dict[str, pygame.Rect] = {}
        self.promo_rects: Dict[int, pygame.Rect] = {}
        self.lang_option_rects: Dict[str, pygame.Rect] = {}
        self.lang_popup_rect: pygame.Rect = pygame.Rect(0, 0, 0, 0)
        self.clock_card_rect: pygame.Rect = pygame.Rect(0, 0, 1, 1)
        self.moves_rect: pygame.Rect = pygame.Rect(0, 0, 1, 1)
        self.teacher_rect: pygame.Rect = pygame.Rect(0, 0, 1, 1)
        self.chat_input_rect: pygame.Rect = pygame.Rect(0, 0, 1, 1)
        self._lang_fonts: Dict[Tuple[str, int], pygame.font.Font] = {}

        self.show_eval_bar: bool = True
        self.lang_dropdown_open: bool = False
        self.chat_input_active: bool = False
        self.chat_input_text: str = ""
        self.selected_sq: Optional[int] = None
        self.dragging_sq: Optional[int] = None
        self.drag_pos: Tuple[int, int] = (0, 0)
        self.pending_promo: Optional[Tuple[int, int]] = None
        self.annotated_squares: set[int] = set()
        self.move_scroll_offset: int = 0
        self.teacher_scroll_offset: int = 0
        self._teacher_max_scroll: int = 0
        self.toast_msg: str = ""
        self.toast_timer: float = 0.0
        self._display_eval_frac: float = 0.5

    def _init_fonts(self) -> None:
        sans = "Segoe UI"
        mono = "Consolas"
        self.f_giant = pygame.font.SysFont(sans, 24, bold=True)
        self.f_clock = pygame.font.SysFont(mono, 26, bold=True)
        self.f_title = pygame.font.SysFont(sans, 15, bold=True)
        self.f_bold = pygame.font.SysFont(sans, 13, bold=True)
        self.f_regular = pygame.font.SysFont(sans, 13)
        self.f_mono_b = pygame.font.SysFont(mono, 12, bold=True)
        self.f_mono = pygame.font.SysFont(mono, 12)
        self.f_small = pygame.font.SysFont(mono, 11)
        self.f_tiny = pygame.font.SysFont(mono, 10)
        self.f_coord = pygame.font.SysFont(sans, 11, bold=True)

    def set_toast(self, msg: str, duration: float = 2.2) -> None:
        self.toast_msg = msg
        self.toast_timer = duration

    def button_at(self, pos: Tuple[int, int]) -> Optional[str]:
        for name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                return name
        return None

    def promo_at(self, pos: Tuple[int, int]) -> Optional[int]:
        for promo_pt, rect in self.promo_rects.items():
            if rect.collidepoint(pos):
                return promo_pt
        return None

    def lang_option_at(self, pos: Tuple[int, int]) -> Optional[str]:
        for code, rect in self.lang_option_rects.items():
            if rect.collidepoint(pos):
                return code
        return None

    def _font_for_lang(self, lang_code: str, size: int = 13) -> pygame.font.Font:
        spec = LANGUAGE_BY_CODE.get(lang_code)
        family = spec.font_family if spec is not None else "Segoe UI"
        key = (family, size)
        cached = self._lang_fonts.get(key)
        if cached is not None:
            return cached
        try:
            f = pygame.font.SysFont(family, size)
        except Exception:
            f = pygame.font.SysFont("Segoe UI", size)
        self._lang_fonts[key] = f
        return f

    def square_at(self, pos: Tuple[int, int], flipped: bool) -> Optional[int]:
        mx, my = pos
        if not (self.BOARD_X <= mx < self.BOARD_X + self.BOARD_SIZE and self.BOARD_Y <= my < self.BOARD_Y + self.BOARD_SIZE):
            return None
        col = (mx - self.BOARD_X) // self.SQ_SIZE
        row = (my - self.BOARD_Y) // self.SQ_SIZE
        file_idx = (7 - col) if flipped else col
        rank_idx = row if flipped else (7 - row)
        return rank_idx * 8 + file_idx

    def square_rect(self, sq: int, flipped: bool) -> pygame.Rect:
        r, f = sq >> 3, sq & 7
        col = (7 - f) if flipped else f
        row = r if flipped else (7 - r)
        return pygame.Rect(
            self.BOARD_X + col * self.SQ_SIZE,
            self.BOARD_Y + row * self.SQ_SIZE,
            self.SQ_SIZE,
            self.SQ_SIZE,
        )

    def render_loading(self, title_msg: str, detail: str = "") -> None:
        self.screen.fill(self.PALETTE["bg"])
        cx, cy = self.WIN_WIDTH // 2, self.WIN_HEIGHT // 2
        box = pygame.Rect(cx - 340, cy - 125, 680, 250)
        pygame.draw.rect(self.screen, self.PALETTE["sidebar"], box, border_radius=12)
        pygame.draw.rect(self.screen, self.PALETTE["green_btn"], box, 2, border_radius=12)

        wk = self.pieces.get_surface(6, 76)
        bk = self.pieces.get_surface(-6, 76)
        self.screen.blit(wk, (cx - 290, cy - 38))
        self.screen.blit(bk, (cx + 214, cy - 38))

        t1 = self.f_giant.render(f"GEVVA0 CHESS // LUMEN [{CARTRIDGE_ID}]", True, self.PALETTE["white"])
        self.screen.blit(t1, t1.get_rect(center=(cx, cy - 58)))
        t2 = self.f_title.render(title_msg, True, self.PALETTE["green_btn"])
        self.screen.blit(t2, t2.get_rect(center=(cx, cy - 12)))
        if detail:
            t3 = self.f_small.render(detail, True, self.PALETTE["text_dim"])
            self.screen.blit(t3, t3.get_rect(center=(cx, cy + 26)))
        pygame.display.flip()

    def render(
        self,
        game: ChessGame,
        brain: BaseChessBrain,
        dt: float,
        bot_thinking: bool = False,
        teacher: Any = None,
    ) -> None:
        if self.toast_timer > 0.0:
            self.toast_timer = max(0.0, self.toast_timer - dt)
        self.buttons.clear()
        self.promo_rects.clear()
        self.lang_option_rects.clear()
        self.screen.fill(self.PALETTE["bg"])

        if self.show_eval_bar:
            self._draw_eval_bar(game, dt)
        self._draw_board(game)
        self._draw_player_banners(game, brain, bot_thinking)
        self._draw_sidebar(game, brain, bot_thinking, teacher=teacher)

        if self.lang_dropdown_open:
            self._draw_language_dropdown(teacher)
        if self.pending_promo is not None:
            self._draw_promotion_picker(game)
        if self.toast_timer > 0.0 and self.toast_msg:
            self._draw_toast()

        pygame.display.flip()

    # ------------------------------------------------------------------
    # EVALUATION BAR
    # ------------------------------------------------------------------
    def _draw_eval_bar(self, game: ChessGame, dt: float) -> None:
        cp = game.eval_cp_white
        if abs(cp) >= MATE_SCORE - 50:
            target = 1.0 if cp > 0 else 0.0
            eval_txt = f"M{max(1, (MATE_SCORE - abs(cp) + 1) // 2)}"
        else:
            target = 1.0 / (1.0 + math.exp(-cp / 350.0))
            pawns = cp / 100.0
            eval_txt = f"{abs(pawns):.1f}" if abs(pawns) >= 0.1 else "0.0"

        alpha = min(1.0, dt * 8.0)
        self._display_eval_frac += (target - self._display_eval_frac) * alpha

        bar_rect = pygame.Rect(self.EVAL_X, self.BOARD_Y, self.EVAL_W, self.BOARD_SIZE)
        pygame.draw.rect(self.screen, (62, 60, 56), bar_rect, border_radius=4)

        white_h = int(round(self.BOARD_SIZE * self._display_eval_frac))
        if not game.flipped:
            # White at bottom, Black at top
            b_h = self.BOARD_SIZE - white_h
            pygame.draw.rect(self.screen, (64, 61, 57), (self.EVAL_X, self.BOARD_Y, self.EVAL_W, b_h), border_radius=4)
            pygame.draw.rect(self.screen, (240, 240, 236), (self.EVAL_X, self.BOARD_Y + b_h, self.EVAL_W, white_h), border_radius=4)
            txt_y = self.BOARD_Y + self.BOARD_SIZE - 14 if cp >= 0 else self.BOARD_Y + 14
            txt_col = (38, 36, 33) if cp >= 0 else (235, 235, 230)
        else:
            # White at top, Black at bottom
            pygame.draw.rect(self.screen, (240, 240, 236), (self.EVAL_X, self.BOARD_Y, self.EVAL_W, white_h), border_radius=4)
            pygame.draw.rect(self.screen, (64, 61, 57), (self.EVAL_X, self.BOARD_Y + white_h, self.EVAL_W, self.BOARD_SIZE - white_h), border_radius=4)
            txt_y = self.BOARD_Y + 14 if cp >= 0 else self.BOARD_Y + self.BOARD_SIZE - 14
            txt_col = (38, 36, 33) if cp >= 0 else (235, 235, 230)

        pygame.draw.rect(self.screen, (25, 24, 22), bar_rect, 1, border_radius=4)
        lbl = self.f_tiny.render(eval_txt, True, txt_col)
        self.screen.blit(lbl, lbl.get_rect(center=(self.EVAL_X + self.EVAL_W // 2, txt_y)))

    # ------------------------------------------------------------------
    # BOARD, COORDINATES, LEGAL MOVE HINTS & PIECES
    # ------------------------------------------------------------------
    def _draw_board(self, game: ChessGame) -> None:
        flipped = game.flipped
        board = game.board
        last_from = game.last_move[0] if game.last_move else -1
        last_to = game.last_move[1] if game.last_move else -1
        in_chk = board.in_check()
        chk_sq = board.king_sq[board.turn] if in_chk else -1

        for sq in range(64):
            r, f = sq >> 3, sq & 7
            is_light = ((r + f) & 1) == 1
            rect = self.square_rect(sq, flipped)
            col = self.PALETTE["sq_light"] if is_light else self.PALETTE["sq_dark"]

            if sq == self.selected_sq or sq == last_from or sq == last_to:
                col = self.PALETTE["hl_light"] if is_light else self.PALETTE["hl_dark"]

            pygame.draw.rect(self.screen, col, rect)

            if sq in self.annotated_squares:
                ov = pygame.Surface((self.SQ_SIZE, self.SQ_SIZE), pygame.SRCALPHA)
                ov.fill((*self.PALETTE["annot_red"], 155))
                self.screen.blit(ov, rect.topleft)

            if sq == chk_sq:
                ov = pygame.Surface((self.SQ_SIZE, self.SQ_SIZE), pygame.SRCALPHA)
                pygame.draw.circle(ov, (*self.PALETTE["check_red"], 190), (self.SQ_SIZE // 2, self.SQ_SIZE // 2), self.SQ_SIZE // 2 - 4)
                self.screen.blit(ov, rect.topleft)

        # Chess.com inlaid coordinates on bottom rank and left file
        for idx in range(8):
            file_idx = (7 - idx) if flipped else idx
            rank_idx = idx if flipped else (7 - idx)
            # File letter on bottom row (row == 7)
            sq_b = (7 if flipped else 0) * 8 + file_idx
            is_light_b = (((sq_b >> 3) + (sq_b & 7)) & 1) == 1
            coord_col_b = self.PALETTE["sq_dark"] if is_light_b else self.PALETTE["sq_light"]
            f_lbl = self.f_coord.render(FILES[file_idx], True, coord_col_b)
            self.screen.blit(f_lbl, (self.BOARD_X + idx * self.SQ_SIZE + self.SQ_SIZE - 12, self.BOARD_Y + self.BOARD_SIZE - 16))

            # Rank number on left col (col == 0)
            sq_l = rank_idx * 8 + (7 if flipped else 0)
            is_light_l = (((sq_l >> 3) + (sq_l & 7)) & 1) == 1
            coord_col_l = self.PALETTE["sq_dark"] if is_light_l else self.PALETTE["sq_light"]
            r_lbl = self.f_coord.render(str(rank_idx + 1), True, coord_col_l)
            self.screen.blit(r_lbl, (self.BOARD_X + 5, self.BOARD_Y + idx * self.SQ_SIZE + 3))

        # Legal move dots/rings for selected square
        if self.selected_sq is not None and game.is_human_turn():
            legal_from = game.legal_moves_from(self.selected_sq)
            seen_targets: set[int] = set()
            for mv in legal_from:
                tsq = mv[1]
                if tsq in seen_targets:
                    continue
                seen_targets.add(tsq)
                t_rect = self.square_rect(tsq, flipped)
                ov = pygame.Surface((self.SQ_SIZE, self.SQ_SIZE), pygame.SRCALPHA)
                is_cap = board.squares[tsq] != 0 or (abs(board.squares[self.selected_sq]) == 1 and tsq == board.ep_sq)
                if is_cap:
                    pygame.draw.circle(ov, (20, 20, 20, 62), (self.SQ_SIZE // 2, self.SQ_SIZE // 2), self.SQ_SIZE // 2 - 5, width=7)
                else:
                    pygame.draw.circle(ov, (20, 20, 20, 56), (self.SQ_SIZE // 2, self.SQ_SIZE // 2), 14)
                self.screen.blit(ov, t_rect.topleft)

        # Draw pieces (skipping dragged or animating destination piece)
        anim_dest = game.anim_move[1] if (game.anim_move and game.anim_progress < 1.0) else -1
        p_sz = self.SQ_SIZE - 8
        for sq in range(64):
            p = board.squares[sq]
            if p == 0 or sq == self.dragging_sq or sq == anim_dest:
                continue
            rect = self.square_rect(sq, flipped)
            surf = self.pieces.get_surface(p, p_sz)
            self.screen.blit(surf, (rect.x + 4, rect.y + 4))

        # Smooth slide animation
        if game.anim_move is not None and game.anim_progress < 1.0 and game.anim_piece != 0:
            r0 = self.square_rect(game.anim_move[0], flipped)
            r1 = self.square_rect(game.anim_move[1], flipped)
            t = 1.0 - (1.0 - game.anim_progress) ** 2
            ax = int(round(r0.x + (r1.x - r0.x) * t)) + 4
            ay = int(round(r0.y + (r1.y - r0.y) * t)) + 4
            surf = self.pieces.get_surface(game.anim_piece, p_sz)
            self.screen.blit(surf, (ax, ay))

        # Dragged piece on top following cursor
        if self.dragging_sq is not None:
            p = board.squares[self.dragging_sq]
            if p != 0:
                surf = self.pieces.get_surface(p, p_sz + 6)
                self.screen.blit(surf, surf.get_rect(center=self.drag_pos))

        # Outer crisp border
        pygame.draw.rect(
            self.screen,
            (32, 30, 27),
            (self.BOARD_X - 1, self.BOARD_Y - 1, self.BOARD_SIZE + 2, self.BOARD_SIZE + 2),
            1,
        )

    def _draw_promotion_picker(self, game: ChessGame) -> None:
        if self.pending_promo is None:
            return
        _, to_sq = self.pending_promo
        promo_color = game.board.turn
        base_rect = self.square_rect(to_sq, game.flipped)
        go_down = base_rect.y < self.BOARD_Y + self.BOARD_SIZE // 2
        choices = (5, 2, 4, 3)  # Q, N, R, B

        panel_h = self.SQ_SIZE * 4
        panel_y = base_rect.y if go_down else (base_rect.y - self.SQ_SIZE * 3)
        panel_rect = pygame.Rect(base_rect.x, panel_y, self.SQ_SIZE, panel_h)
        pygame.draw.rect(self.screen, (250, 250, 246), panel_rect, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["green_btn"], panel_rect, 2, border_radius=8)

        mx, my = pygame.mouse.get_pos()
        for idx, pt in enumerate(choices):
            ry = panel_y + idx * self.SQ_SIZE
            r = pygame.Rect(base_rect.x, ry, self.SQ_SIZE, self.SQ_SIZE)
            if r.collidepoint((mx, my)):
                pygame.draw.rect(self.screen, (226, 236, 210), r.inflate(-4, -4), border_radius=6)
            surf = self.pieces.get_surface(promo_color * pt, self.SQ_SIZE - 10)
            self.screen.blit(surf, surf.get_rect(center=r.center))
            self.promo_rects[pt] = r

    # ------------------------------------------------------------------
    # PLAYER BANNERS & CHESS.COM DIGITAL CLOCKS
    # ------------------------------------------------------------------
    def _player_label_for(self, game: ChessGame, brain: BaseChessBrain, color: int) -> Tuple[str, str]:
        cart_tag = brain.active_cartridge_name or CARTRIDGE_ID
        if game.mode == "human_vs_human":
            return ("Human (White)", "Local 2P") if color == 1 else ("Human (Black)", "Local 2P")
        if game.mode == "bot_vs_bot":
            side_tag = "W" if color == 1 else "B"
            return (f"Gevva0 LUMEN ({side_tag})", cart_tag)
        if color == game.human_color:
            return ("Human", "White" if color == 1 else "Black")
        return (f"Gevva0 ({cart_tag})", "Stateless LUMEN")

    def _draw_player_banners(self, game: ChessGame, brain: BaseChessBrain, bot_thinking: bool) -> None:
        top_color = 1 if game.flipped else -1
        bot_color = -top_color
        mat_info = game.captured_pieces_and_material()

        self._draw_single_banner(
            y=20,
            color=top_color,
            game=game,
            brain=brain,
            bot_thinking=bot_thinking,
            captured=mat_info["captured_by_white"] if top_color == 1 else mat_info["captured_by_black"],
            mat_adv=mat_info["white_advantage"] if top_color == 1 else -mat_info["white_advantage"],
        )
        self._draw_single_banner(
            y=778,
            color=bot_color,
            game=game,
            brain=brain,
            bot_thinking=bot_thinking,
            captured=mat_info["captured_by_white"] if bot_color == 1 else mat_info["captured_by_black"],
            mat_adv=mat_info["white_advantage"] if bot_color == 1 else -mat_info["white_advantage"],
        )

    def _draw_single_banner(
        self,
        y: int,
        color: int,
        game: ChessGame,
        brain: BaseChessBrain,
        bot_thinking: bool,
        captured: list[int],
        mat_adv: int,
    ) -> None:
        rect = pygame.Rect(self.BOARD_X, y, self.BOARD_SIZE, 62)
        is_turn = (not game.game_over) and (game.board.turn == color)
        pygame.draw.rect(self.screen, self.PALETTE["sidebar"], rect, border_radius=8)
        bdr = self.PALETTE["green_btn"] if is_turn else self.PALETTE["border"]
        pygame.draw.rect(self.screen, bdr, rect, 2 if is_turn else 1, border_radius=8)

        # Avatar square
        av_rect = pygame.Rect(rect.x + 10, rect.y + 10, 42, 42)
        pygame.draw.rect(self.screen, self.PALETTE["card_alt"], av_rect, border_radius=6)
        k_surf = self.pieces.get_surface(color * 6, 36)
        self.screen.blit(k_surf, k_surf.get_rect(center=av_rect.center))

        name, badge = self._player_label_for(game, brain, color)
        n_surf = self.f_title.render(name, True, self.PALETTE["white"])
        self.screen.blit(n_surf, (av_rect.right + 12, rect.y + 8))

        badge_col = self.PALETTE["cyan"] if "Bot" in name or "LUMEN" in name else self.PALETTE["text_dim"]
        if bot_thinking and is_turn and not game.is_human_turn():
            badge_txt = f"{badge} • Thinking..."
            badge_col = self.PALETTE["gold"]
        else:
            badge_txt = badge
        b_surf = self.f_small.render(badge_txt, True, badge_col)
        self.screen.blit(b_surf, (av_rect.right + 12, rect.y + 29))

        # Mini captured pieces + material diff
        cx = av_rect.right + 225
        cy = rect.y + 20
        for p_code in captured[:12]:
            mini = self.pieces.get_surface(p_code, 22)
            self.screen.blit(mini, (cx, cy))
            cx += 15
        if mat_adv > 0:
            m_surf = self.f_bold.render(f"+{mat_adv}", True, self.PALETTE["green_btn"])
            self.screen.blit(m_surf, (cx + 6, cy + 2))

        # Digital clock box
        ms = game.clock.time_for(color)
        low_time = (not game.clock.unlimited) and ms < 20_000
        clk_rect = pygame.Rect(rect.right - 148, rect.y + 9, 136, 44)
        if game.clock.flagged_color == color:
            clk_bg, clk_fg = self.PALETTE["clock_low_bg"], self.PALETTE["white"]
        elif is_turn:
            clk_bg = self.PALETTE["clock_low_bg"] if low_time else self.PALETTE["clock_active_bg"]
            clk_fg = self.PALETTE["white"] if low_time else self.PALETTE["clock_active_fg"]
        else:
            clk_bg, clk_fg = self.PALETTE["clock_idle_bg"], self.PALETTE["clock_idle_fg"]

        pygame.draw.rect(self.screen, clk_bg, clk_rect, border_radius=6)
        t_str = ChessClock.format_time(ms, unlimited=game.clock.unlimited)
        t_surf = self.f_clock.render(t_str, True, clk_fg)
        self.screen.blit(t_surf, t_surf.get_rect(center=clk_rect.center))

    # ------------------------------------------------------------------
    # RIGHT SIDEBAR: MODE, CLOCKS, ELO, MOVES & LUMEN TELEMETRY
    # ------------------------------------------------------------------
    def _draw_button(
        self,
        key: str,
        rect: pygame.Rect,
        label: str,
        bg: Tuple[int, int, int],
        bdr: Tuple[int, int, int],
        fg: Tuple[int, int, int] = (255, 255, 255),
        font: Optional[pygame.font.Font] = None,
        enabled: bool = True,
        border_radius: int = 6,
    ) -> None:
        self.buttons[key] = rect
        f = font or self.f_bold
        mx, my = pygame.mouse.get_pos()
        hov = enabled and rect.collidepoint((mx, my))
        use_bg = tuple(min(255, c + (16 if hov else 0)) for c in bg) if enabled else (34, 32, 30)
        use_fg = fg if enabled else self.PALETTE["text_muted"]
        pygame.draw.rect(self.screen, use_bg, rect, border_radius=border_radius)
        pygame.draw.rect(self.screen, bdr, rect, 2 if hov else 1, border_radius=border_radius)
        s = f.render(label, True, use_fg)
        self.screen.blit(s, s.get_rect(center=rect.center))

    @staticmethod
    def _wrap_text(text: str, font: pygame.font.Font, max_w: int) -> List[str]:
        words = (text or "").split()
        if not words:
            return []
        lines: List[str] = []
        cur = ""
        for w in words:
            if font.size(w)[0] > max_w:
                if cur:
                    lines.append(cur)
                    cur = ""
                chunk = ""
                for ch in w:
                    if chunk and font.size(chunk + ch)[0] > max_w:
                        lines.append(chunk)
                        chunk = ch
                    else:
                        chunk += ch
                cur = chunk
            elif not cur:
                cur = w
            elif font.size(f"{cur} {w}")[0] <= max_w:
                cur = f"{cur} {w}"
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def _draw_sidebar(
        self,
        game: ChessGame,
        brain: BaseChessBrain,
        bot_thinking: bool,
        teacher: Any = None,
    ) -> None:
        sx, sy, sw, sh = self.SIDEBAR_X, self.SIDEBAR_Y, self.SIDEBAR_W, self.SIDEBAR_H
        panel = pygame.Rect(sx, sy, sw, sh)
        pygame.draw.rect(self.screen, self.PALETTE["sidebar"], panel, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["border"], panel, 1, border_radius=10)

        px = sx + 14
        pw = sw - 28
        y = sy + 12

        # 1. Header & Game Status Banner
        cart_lbl = brain.active_cartridge_name or CARTRIDGE_ID
        title_s = self.f_title.render(f"GEVVA0 CHESS  •  {cart_lbl}", True, self.PALETTE["white"])
        self.screen.blit(title_s, (px, y))
        status_txt = (
            f"{game.result} ({game.termination})"
            if game.game_over
            else ("Bot thinking..." if bot_thinking else f"{'White' if game.board.turn == 1 else 'Black'} to move")
        )
        status_col = self.PALETTE["gold"] if game.game_over else self.PALETTE["green_btn"]
        st_s = self.f_bold.render(status_txt, True, status_col)
        self.screen.blit(st_s, (px + pw - st_s.get_width(), y + 2))
        y += 26

        # Mode + Side + Quick Actions row
        modes = [("mode_hvb", "vs Bot", "human_vs_bot"), ("mode_hvh", "vs Human", "human_vs_human"), ("mode_bvb", "Bot vs Bot", "bot_vs_bot")]
        mw = 84
        for i, (k, lbl, mval) in enumerate(modes):
            active = game.mode == mval
            self._draw_button(
                k,
                pygame.Rect(px + i * (mw + 4), y, mw, 26),
                lbl,
                self.PALETTE["green_dark"] if active else self.PALETTE["card"],
                self.PALETTE["green_btn"] if active else self.PALETTE["border"],
                font=self.f_small,
            )

        self._draw_button(
            "side_w",
            pygame.Rect(px + 268, y, 42, 26),
            "W",
            self.PALETTE["green_dark"] if game.human_color == 1 else self.PALETTE["card"],
            self.PALETTE["green_btn"] if game.human_color == 1 else self.PALETTE["border"],
            font=self.f_small,
        )
        self._draw_button(
            "side_b",
            pygame.Rect(px + 314, y, 42, 26),
            "B",
            self.PALETTE["green_dark"] if game.human_color == -1 else self.PALETTE["card"],
            self.PALETTE["green_btn"] if game.human_color == -1 else self.PALETTE["border"],
            font=self.f_small,
        )
        self._draw_button("new_game", pygame.Rect(px + 366, y, 52, 26), "New", self.PALETTE["green_btn"], self.PALETTE["green_btn"], font=self.f_small)
        self._draw_button("flip_board", pygame.Rect(px + 422, y, 44, 26), "Flip", self.PALETTE["card_alt"], self.PALETTE["border"], font=self.f_small)
        self._draw_button("undo_move", pygame.Rect(px + 470, y, 46, 26), "Undo", self.PALETTE["card_alt"], self.PALETTE["border"], font=self.f_small)
        self._draw_button("resign", pygame.Rect(px + 520, y, 42, 26), "Res", (95, 42, 42), self.PALETTE["rose"], font=self.f_small, enabled=not game.game_over)
        y += 34

        # 2. Split Row: Clock Settings (Left) + Move History (Right)
        top_row_h = 132
        clk_w = 342
        moves_w = pw - clk_w - 8

        clk_card = pygame.Rect(px, y, clk_w, top_row_h)
        self.clock_card_rect = clk_card
        pygame.draw.rect(self.screen, self.PALETTE["card"], clk_card, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["border"], clk_card, 1, border_radius=8)
        self.screen.blit(self.f_mono_b.render("CLOCK", True, self.PALETTE["text_dim"]), (clk_card.x + 10, y + 6))

        pause_lbl = "Resume" if game.clock.paused else "Pause"
        self._draw_button("toggle_clock_pause", pygame.Rect(clk_card.right - 122, y + 4, 58, 20), pause_lbl, self.PALETTE["card_alt"], self.PALETTE["amber"] if game.clock.paused else self.PALETTE["border"], font=self.f_tiny)
        self._draw_button("toggle_mute", pygame.Rect(clk_card.right - 60, y + 4, 50, 20), "Audio", self.PALETTE["card_alt"], self.PALETTE["border"], font=self.f_tiny)

        # 9 Clock preset pills (2 compact rows: 5 + 4)
        for i, preset in enumerate(CLOCK_PRESETS[:5]):
            active = game.clock_preset_key == preset.key
            r = pygame.Rect(clk_card.x + 10 + i * 65, y + 28, 61, 22)
            self._draw_button(
                f"tc_{preset.key}",
                r,
                "∞" if preset.unlimited else preset.key,
                self.PALETTE["green_dark"] if active else (38, 36, 33),
                self.PALETTE["green_btn"] if active else self.PALETTE["border"],
                font=self.f_tiny,
            )
        for i, preset in enumerate(CLOCK_PRESETS[5:]):
            active = game.clock_preset_key == preset.key
            r = pygame.Rect(clk_card.x + 10 + i * 82, y + 54, 77, 22)
            self._draw_button(
                f"tc_{preset.key}",
                r,
                "∞" if preset.unlimited else preset.key,
                self.PALETTE["green_dark"] if active else (38, 36, 33),
                self.PALETTE["green_btn"] if active else self.PALETTE["border"],
                font=self.f_tiny,
            )

        # Custom clock adjusters + FEN/PGN buttons
        base_min = game.clock.base_ms / 60_000.0
        inc_sec = game.clock.inc_ms // 1000
        self.screen.blit(self.f_tiny.render(f"Base:{base_min:g}m", True, self.PALETTE["text_dim"]), (clk_card.x + 10, y + 83))
        self._draw_button("clk_base_m", pygame.Rect(clk_card.x + 76, y + 79, 26, 20), "-1", (38, 36, 33), self.PALETTE["border"], font=self.f_tiny)
        self._draw_button("clk_base_p", pygame.Rect(clk_card.x + 105, y + 79, 26, 20), "+1", (38, 36, 33), self.PALETTE["border"], font=self.f_tiny)

        self.screen.blit(self.f_tiny.render(f"Inc:+{inc_sec}s", True, self.PALETTE["text_dim"]), (clk_card.x + 150, y + 83))
        self._draw_button("clk_inc_m", pygame.Rect(clk_card.x + 212, y + 79, 26, 20), "-1", (38, 36, 33), self.PALETTE["border"], font=self.f_tiny)
        self._draw_button("clk_inc_p", pygame.Rect(clk_card.x + 241, y + 79, 26, 20), "+1", (38, 36, 33), self.PALETTE["border"], font=self.f_tiny)

        self._draw_button("copy_fen", pygame.Rect(clk_card.x + 10, y + 104, 158, 22), "Copy FEN", (38, 36, 33), self.PALETTE["cyan"], font=self.f_tiny)
        self._draw_button("save_pgn", pygame.Rect(clk_card.x + 174, y + 104, 158, 22), "Save PGN", (38, 36, 33), self.PALETTE["green_btn"], font=self.f_tiny)

        # Moves (SAN) Panel beside Clock Settings
        moves_rect = pygame.Rect(px + clk_w + 8, y, moves_w, top_row_h)
        self.moves_rect = moves_rect
        pygame.draw.rect(self.screen, self.PALETTE["card"], moves_rect, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["border"], moves_rect, 1, border_radius=8)
        self.screen.blit(self.f_mono_b.render("MOVES (SAN)", True, self.PALETTE["text_dim"]), (moves_rect.x + 10, moves_rect.y + 6))

        rows = []
        hist = game.move_history
        for i in range(0, len(hist), 2):
            mnum = i // 2 + 1
            w_san = hist[i].san
            b_san = hist[i + 1].san if i + 1 < len(hist) else ""
            rows.append((mnum, w_san, b_san))

        cnt_s = self.f_tiny.render(f"#{len(rows)}", True, self.PALETTE["text_muted"])
        self.screen.blit(cnt_s, (moves_rect.right - cnt_s.get_width() - 10, moves_rect.y + 8))

        max_vis = 5
        start_row = max(0, len(rows) - max_vis - self.move_scroll_offset)
        ry = moves_rect.y + 28
        for mnum, w_san, b_san in rows[start_row : start_row + max_vis]:
            self.screen.blit(self.f_small.render(f"{mnum:>2}.", True, self.PALETTE["text_muted"]), (moves_rect.x + 8, ry))
            self.screen.blit(self.f_mono_b.render(w_san[:7], True, self.PALETTE["white"]), (moves_rect.x + 38, ry))
            if b_san:
                self.screen.blit(self.f_mono.render(b_san[:7], True, self.PALETTE["text_dim"]), (moves_rect.x + 114, ry))
            ry += 20
        y += top_row_h + 8

        # 3. LUMEN Cartridge, Eval Bar, LLM & Language Controls Card
        eng_card = pygame.Rect(px, y, pw, 60)
        pygame.draw.rect(self.screen, self.PALETTE["card"], eng_card, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["border"], eng_card, 1, border_radius=8)

        eng_hdr = f"LUMEN CARTRIDGE  •  {cart_lbl} (Stateless)"
        self.screen.blit(self.f_mono_b.render(eng_hdr, True, self.PALETTE["cyan"]), (px + 10, y + 6))

        lang_spec = getattr(teacher, "language", None) if teacher is not None else None
        lang_name = lang_spec.english_name if lang_spec is not None else "English"
        arrow = "▲" if self.lang_dropdown_open else "▼"
        self._draw_button(
            "toggle_lang_dropdown",
            pygame.Rect(px + pw - 166, y + 4, 156, 20),
            f"Lang: {lang_name} {arrow}",
            (32, 68, 42) if self.lang_dropdown_open else (38, 36, 33),
            self.PALETTE["green_btn"] if self.lang_dropdown_open else self.PALETTE["border"],
            font=self.f_tiny,
        )

        short_cart = cart_lbl if len(cart_lbl) <= 14 else (cart_lbl[:13] + "…")
        self._draw_button(
            "toggle_lumen",
            pygame.Rect(px + 10, y + 28, 104, 24),
            f"LUMEN: {'ON' if brain.use_lumen else 'OFF'}",
            (32, 68, 42) if brain.use_lumen else (42, 40, 38),
            self.PALETTE["green_btn"] if brain.use_lumen else self.PALETTE["border"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_cartridge",
            pygame.Rect(px + 120, y + 28, 148, 24),
            f"{short_cart}: {'ON' if brain.chess_cartridge else 'OFF'}",
            (32, 68, 42) if brain.chess_cartridge else (42, 40, 38),
            self.PALETTE["green_btn"] if brain.chess_cartridge else self.PALETTE["border"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_eval_bar",
            pygame.Rect(px + 274, y + 28, 122, 24),
            f"Eval Bar: {'ON' if self.show_eval_bar else 'OFF'}",
            (32, 68, 42) if self.show_eval_bar else (42, 40, 38),
            self.PALETTE["green_btn"] if self.show_eval_bar else self.PALETTE["border"],
            font=self.f_tiny,
        )

        t_status = getattr(teacher, "llm_status", "off") if teacher is not None else "off"
        t_enabled = bool(getattr(teacher, "llm_enabled", False)) if teacher is not None else False
        t_name = getattr(teacher, "llm_display_name", "LLM") if teacher is not None else "LLM"
        btn_name = t_name if len(t_name) <= 12 else (t_name[:11] + "…")
        if t_enabled and t_status == "ready":
            t_lbl, t_bg, t_bdr = f"{btn_name}: ON", (32, 68, 42), self.PALETTE["green_btn"]
        elif t_enabled and t_status == "loading":
            t_lbl, t_bg, t_bdr = f"{btn_name}: ..", (74, 58, 28), self.PALETTE["amber"]
        elif t_enabled and t_status == "error":
            t_lbl, t_bg, t_bdr = f"{btn_name}: Err", (82, 38, 38), self.PALETTE["rose"]
        else:
            t_lbl, t_bg, t_bdr = f"{btn_name}: OFF", (42, 40, 38), self.PALETTE["border"]
        self._draw_button(
            "toggle_teacher_llm",
            pygame.Rect(px + 402, y + 28, 150, 24),
            t_lbl,
            t_bg,
            t_bdr,
            font=self.f_tiny,
        )
        y += 68

        # 4. Full-Width Android-Style Teacher Chat Panel
        chat_h = 336
        teacher_rect = pygame.Rect(px, y, pw, chat_h)
        self.teacher_rect = teacher_rect
        pygame.draw.rect(self.screen, self.PALETTE["card"], teacher_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["border"], teacher_rect, 1, border_radius=10)
        ui_title = getattr(teacher, "ui_title", "Teacher Says:") if teacher is not None else "Teacher Says:"
        self.screen.blit(self.f_title.render(ui_title, True, self.PALETTE["gold"]), (teacher_rect.x + 12, teacher_rect.y + 5))

        t_thinking = getattr(teacher, "thinking_label", None) if teacher is not None else None
        if t_thinking:
            badge_txt = f"Explaining {t_thinking}..."
            badge_col = self.PALETTE["gold"]
        elif t_enabled and t_status == "ready":
            badge_txt = f"{t_name} • Live"
            badge_col = self.PALETTE["green_btn"]
        elif t_enabled and t_status == "loading":
            badge_txt = f"{t_name} • Loading..."
            badge_col = self.PALETTE["amber"]
        else:
            badge_txt = "Cartridge Scribe"
            badge_col = self.PALETTE["cyan"]
        b_surf = self.f_tiny.render(badge_txt, True, badge_col)
        self.screen.blit(b_surf, (teacher_rect.right - b_surf.get_width() - 12, teacher_rect.y + 8))

        self._draw_teacher_chat(teacher_rect, teacher, t_thinking)
        y += chat_h + 8

        # 5. LUMEN 32-PoU Resonance Telemetry Card
        telem = brain.last_telemetry
        pou_h = (sy + sh) - y - 12
        pou_rect = pygame.Rect(px, y, pw, pou_h)
        pygame.draw.rect(self.screen, self.PALETTE["card"], pou_rect, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["border"], pou_rect, 1, border_radius=8)

        self.screen.blit(
            self.f_mono_b.render(f"LUMEN 32-PoU ACTIVATIONS [{cart_lbl}]", True, self.PALETTE["gold"]),
            (pou_rect.x + 10, pou_rect.y + 6),
        )
        p50, p95 = brain.latency_stats()
        active_cnt = sum(1 for v in (telem.pou_activations.values() if telem and telem.pou_activations else []) if float(v) >= 0.5)
        lat_s = self.f_tiny.render(f"p50={p50:.0f}ms p95={p95:.0f}ms • Active={active_cnt}/32", True, self.PALETTE["text_dim"])
        self.screen.blit(lat_s, (pou_rect.right - lat_s.get_width() - 10, pou_rect.y + 8))

        if telem and telem.pou_activations:
            items = list(telem.pou_activations.items())
            top_items = sorted(items, key=lambda kv: (1 if kv[0].startswith(("P1_", "P2_", "P3_", "P5_", "P32_")) else 0, kv[1]), reverse=True)[:14]
            col_w = (pw - 24) // 2
            for idx, (pname, val) in enumerate(top_items):
                c_idx = idx // 7
                r_idx = idx % 7
                bx = pou_rect.x + 10 + c_idx * (col_w + 6)
                by = pou_rect.y + 26 + r_idx * 22
                short = pname.split("_", 1)[0] + " " + pname.split("_", 1)[1][:15]
                self.screen.blit(self.f_tiny.render(short, True, self.PALETTE["text_dim"]), (bx, by))
                bar_bg = pygame.Rect(bx + 132, by + 2, col_w - 178, 10)
                pygame.draw.rect(self.screen, (32, 30, 28), bar_bg, border_radius=3)
                fill_w = max(2, int(round(bar_bg.width * max(0.0, min(1.0, float(val))))))
                b_col = self.PALETTE["rose"] if (pname.startswith(("P3_", "P5_")) and val >= 0.5) else self.PALETTE["green_btn"]
                pygame.draw.rect(self.screen, b_col, (bar_bg.x, bar_bg.y, fill_w, bar_bg.height), border_radius=3)
                v_s = self.f_tiny.render(f"{val:.2f}", True, self.PALETTE["white"])
                self.screen.blit(v_s, (bar_bg.right + 4, by))

    def _draw_teacher_chat(self, rect: pygame.Rect, teacher: Any, thinking_label: Optional[str]) -> None:
        viewport = pygame.Rect(rect.x + 8, rect.y + 28, rect.width - 16, rect.height - 74)
        msgs = teacher.get_messages() if teacher is not None else []
        line_h = self.f_regular.get_linesize()

        in_max_w = int(viewport.width * 0.84)
        out_max_w = int(viewport.width * 0.74)

        rendered_items: List[Tuple[str, str, str, Optional[float], str, Optional[float], pygame.font.Font, List[str], int, int]] = []
        for m in msgs:
            is_user = m.mover_kind == "user_chat"
            max_bw = out_max_w if is_user else in_max_w
            text_max_w = max_bw - 24
            m_font = self._font_for_lang(getattr(m, "language_code", "en"), 13)
            m_line_h = m_font.get_linesize()
            lines = self._wrap_text(m.text, m_font, text_max_w)
            max_line_w = max((m_font.size(ln)[0] for ln in lines), default=80)
            if is_user:
                hdr_w = self.f_bold.size(m.move_label)[0] + 24
                bw = min(max_bw, max(110, max(max_line_w + 24, hdr_w)))
                bh = 24 + max(1, len(lines)) * m_line_h + 8
            else:
                bw = max_bw
                bh = 26 + max(1, len(lines)) * m_line_h + 8
            rendered_items.append(
                (
                    m.move_label,
                    m.source,
                    m.mover_kind,
                    m.win_pct,
                    getattr(m, "grade", ""),
                    getattr(m, "win_delta", None),
                    m_font,
                    lines,
                    bw,
                    bh,
                )
            )

        if thinking_label:
            dots = "." * ((pygame.time.get_ticks() // 350) % 3 + 1)
            t_lines = self._wrap_text(f"Analyzing {thinking_label}{dots}", self.f_regular, in_max_w - 24)
            th = 24 + len(t_lines) * line_h + 8
            rendered_items.append((f"{thinking_label}", "Thinking...", "system", None, "", None, self.f_regular, t_lines, int(in_max_w * 0.72), th))

        if rendered_items:
            gap = 8
            total_h = sum(it[9] for it in rendered_items) + max(0, len(rendered_items) - 1) * gap
            max_scroll = max(0, total_h - viewport.height)
            self._teacher_max_scroll = max_scroll
            self.teacher_scroll_offset = max(0, min(max_scroll, self.teacher_scroll_offset))

            cur_y = viewport.y if total_h <= viewport.height else (viewport.bottom - total_h + self.teacher_scroll_offset)

            grade_colors = {
                "Brilliant": (40, 215, 225),
                "Best": (129, 182, 76),
                "Very Good": (150, 195, 110),
                "Good": (150, 195, 110),
                "Mistake": (245, 165, 50),
                "Blunder": (235, 87, 87),
            }

            self.screen.set_clip(viewport)
            for move_label, source, mover_kind, win_pct, grade, win_delta, m_font, lines, bw, bh in rendered_items:
                if cur_y + bh >= viewport.y and cur_y <= viewport.bottom:
                    is_user = mover_kind == "user_chat"
                    bx = (viewport.right - 8 - bw) if is_user else (viewport.x + 2)
                    b_rect = pygame.Rect(bx, cur_y, bw, bh)

                    if is_user:
                        bg, bdr, accent = (34, 96, 152), (68, 146, 212), (170, 220, 255)
                    elif mover_kind == "human":
                        bg, bdr, accent = (44, 54, 44), self.PALETTE["border"], self.PALETTE["green_btn"]
                    elif mover_kind == "bot":
                        bg, bdr, accent = (40, 50, 58), self.PALETTE["border"], self.PALETTE["cyan"]
                    elif mover_kind == "teacher_chat":
                        bg, bdr, accent = (46, 48, 60), (88, 94, 122), self.PALETTE["gold"]
                    else:
                        bg, bdr, accent = (48, 45, 38), self.PALETTE["border"], self.PALETTE["gold"]

                    pygame.draw.rect(self.screen, bg, b_rect, border_radius=12)
                    pygame.draw.rect(self.screen, bdr, b_rect, 1, border_radius=12)

                    if is_user:
                        hdr_s = self.f_tiny.render("You", True, accent)
                        self.screen.blit(hdr_s, (b_rect.right - hdr_s.get_width() - 10, b_rect.y + 5))
                        ty = b_rect.y + 21
                    else:
                        pygame.draw.rect(self.screen, accent, (b_rect.x + 1, b_rect.y + 8, 3, bh - 16), border_radius=2)
                        hdr_s = self.f_bold.render(move_label, True, accent)
                        self.screen.blit(hdr_s, (b_rect.x + 12, b_rect.y + 5))

                        if grade:
                            g_col = grade_colors.get(grade, self.PALETTE["text_dim"])
                            g_surf = self.f_tiny.render(grade, True, (24, 24, 22))
                            pill_w = g_surf.get_width() + 10
                            pill_x = b_rect.x + 12 + hdr_s.get_width() + 8
                            pill_rect = pygame.Rect(pill_x, b_rect.y + 6, pill_w, 15)
                            pygame.draw.rect(self.screen, g_col, pill_rect, border_radius=4)
                            self.screen.blit(g_surf, (pill_x + 5, b_rect.y + 7))

                        if win_pct is None:
                            meta_txt = source
                        elif win_delta is not None and abs(win_delta) >= 2.0:
                            meta_txt = f"{source} • {win_pct:.0f}% ({win_delta:+.0f}%)"
                        else:
                            meta_txt = f"{source} • {win_pct:.0f}%"
                        meta_s = self.f_tiny.render(meta_txt, True, self.PALETTE["text_muted"])
                        self.screen.blit(meta_s, (b_rect.right - meta_s.get_width() - 10, b_rect.y + 7))
                        ty = b_rect.y + 24

                    m_lh = m_font.get_linesize()
                    for ln in lines:
                        l_s = m_font.render(ln, True, self.PALETTE["white"])
                        self.screen.blit(l_s, (b_rect.x + 12, ty))
                        ty += m_lh
                cur_y += bh + gap
            self.screen.set_clip(None)

            if max_scroll > 0:
                sb_x = viewport.right - 3
                thumb_h = max(24, int(round(viewport.height * (viewport.height / float(total_h)))))
                frac = 1.0 - (self.teacher_scroll_offset / float(max_scroll))
                thumb_y = viewport.y + int(round((viewport.height - thumb_h) * frac))
                pygame.draw.rect(self.screen, (78, 75, 70), (sb_x, thumb_y, 3, thumb_h), border_radius=2)
        else:
            self._teacher_max_scroll = 0

        # Android-style bottom message composer bar
        comp_y = rect.bottom - 38
        input_w = rect.width - 82
        self.chat_input_rect = pygame.Rect(rect.x + 10, comp_y, input_w, 30)
        in_bdr = self.PALETTE["cyan"] if self.chat_input_active else self.PALETTE["border"]
        pygame.draw.rect(self.screen, (28, 27, 25), self.chat_input_rect, border_radius=15)
        pygame.draw.rect(self.screen, in_bdr, self.chat_input_rect, 2 if self.chat_input_active else 1, border_radius=15)

        txt_area = pygame.Rect(self.chat_input_rect.x + 12, comp_y + 4, input_w - 24, 22)
        self.screen.set_clip(txt_area)
        if self.chat_input_text:
            disp_str = self.chat_input_text
            if self.chat_input_active and (pygame.time.get_ticks() // 500) % 2 == 0:
                disp_str += "|"
            t_surf = self.f_regular.render(disp_str, True, self.PALETTE["white"])
            tx = txt_area.x if t_surf.get_width() <= txt_area.width else (txt_area.right - t_surf.get_width())
            self.screen.blit(t_surf, (tx, comp_y + 6))
        else:
            ph_txt = "| Ask Teacher about this move or position..." if self.chat_input_active else "Ask Teacher about this move or position..."
            ph_surf = self.f_regular.render(ph_txt, True, self.PALETTE["text_muted"])
            self.screen.blit(ph_surf, (txt_area.x, comp_y + 6))
        self.screen.set_clip(None)

        has_txt = bool(self.chat_input_text.strip())
        self._draw_button(
            "chat_send",
            pygame.Rect(rect.right - 66, comp_y, 56, 30),
            "Send",
            self.PALETTE["green_btn"] if has_txt else (46, 44, 41),
            self.PALETTE["green_btn"] if has_txt else self.PALETTE["border"],
            fg=self.PALETTE["white"] if has_txt else self.PALETTE["text_muted"],
            font=self.f_small,
            border_radius=15,
        )

    def _draw_language_dropdown(self, teacher: Any) -> None:
        anchor = self.buttons.get("toggle_lang_dropdown")
        pop_w = 368
        pop_h = 362
        if anchor is not None:
            px = min(self.WIN_WIDTH - pop_w - 12, max(12, anchor.right - pop_w))
            py = min(self.WIN_HEIGHT - pop_h - 12, anchor.bottom + 4)
        else:
            px = self.SIDEBAR_X + self.SIDEBAR_W - pop_w - 14
            py = 220

        popup = pygame.Rect(px, py, pop_w, pop_h)
        self.lang_popup_rect = popup
        pygame.draw.rect(self.screen, (32, 30, 28), popup, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["green_btn"], popup, 2, border_radius=8)

        hdr = self.f_mono_b.render("TEACHER OUTPUT LANGUAGE (Top 24)", True, self.PALETTE["gold"])
        self.screen.blit(hdr, (popup.x + 10, popup.y + 7))

        active_spec = getattr(teacher, "language", None) if teacher is not None else None
        active_code = active_spec.code if active_spec is not None else "en"

        mx, my = pygame.mouse.get_pos()
        col_w = (pop_w - 24) // 2
        row_h = 26
        start_y = popup.y + 28
        for idx, spec in enumerate(TEACHER_LANGUAGES):
            col = idx // 12
            row = idx % 12
            cx = popup.x + 10 + col * (col_w + 4)
            cy = start_y + row * (row_h + 1)
            cell = pygame.Rect(cx, cy, col_w, row_h)
            self.lang_option_rects[spec.code] = cell

            is_sel = spec.code == active_code
            hov = cell.collidepoint((mx, my))
            bg = (42, 76, 46) if is_sel else ((58, 55, 50) if hov else (40, 38, 35))
            bdr = self.PALETTE["green_btn"] if is_sel else (self.PALETTE["cyan"] if hov else self.PALETTE["border"])
            pygame.draw.rect(self.screen, bg, cell, border_radius=4)
            pygame.draw.rect(self.screen, bdr, cell, 1, border_radius=4)

            en_s = self.f_tiny.render(spec.english_name, True, self.PALETTE["white"] if is_sel else self.PALETTE["text_dim"])
            self.screen.blit(en_s, (cell.x + 6, cell.y + 6))

            nat_font = self._font_for_lang(spec.code, 11)
            nat_s = nat_font.render(spec.native_name, True, self.PALETTE["green_btn"] if is_sel else self.PALETTE["text_muted"])
            self.screen.blit(nat_s, (cell.right - nat_s.get_width() - 6, cell.y + 5))

    def _draw_toast(self) -> None:
        s = self.f_bold.render(self.toast_msg, True, self.PALETTE["white"])
        box = s.get_rect(center=(self.BOARD_X + self.BOARD_SIZE // 2, self.BOARD_Y + 28)).inflate(24, 12)
        pygame.draw.rect(self.screen, (30, 28, 26), box, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["green_btn"], box, 2, border_radius=8)
        self.screen.blit(s, s.get_rect(center=box.center))
