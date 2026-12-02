"""
Gevva0 American Blackjack: Interactive Casino Table & Tier 1 LUMEN Pipeline Renderer (Pygame).

Left Viewport:
- Canonical American Blackjack 6-Deck Table (S17/H17, DAS/NDAS, Late Surrender, American Peek)
- Side-by-side Seat 0 (Human / Challenger Bot) & Seat 1 (Gevva0 Tier 1: LUMEN + Gemma 4 26B)
- Interactive 5-action deck (HIT, STAND, DOUBLE 2x, SPLIT, LATE SURRENDER) + Insurance / Even Money prompt
- Live American Blackjack GTO Matrix Heatmap (H / S / D / P / R) dynamically reflecting S17/H17 & DAS/NDAS

Right Viewport:
- Live Tier 1 Neuro-Symbolic Pipeline Telemetry:
  (1) LUMEN + ONLY `American_Blackjack` Cartridge (10 Space-Weighted PoUs + CA Veto)
      with VRAM profile indicator (Full 1,000-PoU Bank vs Low-VRAM Cartridge-Only)
  (2) Gemma 4 26B `fast_path` (K=64 micro-head candidate logits L_LLM / T)
  (3) Bayesian Logit Fuser: S(m) = L_LLM(m)/T + w_lumen * E_LUMEN(m) - lambda_veto * V_CA(m)
- Live toggle buttons for LUMEN, American_Blackjack Cartridge, Tier 2 CoT, and American BJ rules
- High-Speed Simulation Scoreboard & EV Edge Tracker
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pygame

from brain import BaseBlackjackBrain
from game import BlackjackGame, Card, Hand
from gto import BlackjackGTOEvaluation


@dataclass
class ChipParticle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: Tuple[int, int, int]
    size: float


class BlackjackRenderer:
    WIN_WIDTH = 1320
    WIN_HEIGHT = 860

    PALETTE = {
        "bg": (12, 16, 24),
        "panel_bg": (18, 24, 36),
        "felt_bg": (16, 38, 34),
        "felt_dark": (12, 28, 25),
        "card_bg": (25, 31, 46),
        "panel_border": (48, 60, 84),
        "panel_header": (26, 34, 52),
        "cyber_cyan": (0, 235, 255),
        "cyber_mint": (50, 245, 165),
        "cyber_blue": (45, 130, 255),
        "gold": (255, 210, 45),
        "gold_dark": (195, 145, 15),
        "rose": (255, 75, 110),
        "amber": (255, 165, 35),
        "orange": (255, 130, 65),
        "purple": (180, 120, 255),
        "text_white": (245, 247, 252),
        "text_dim": (148, 158, 182),
        "text_muted": (96, 106, 130),
        "card_face": (248, 250, 255),
        "suit_red": (225, 45, 75),
        "suit_black": (24, 28, 42),
    }

    POU_SPECS = [
        ("P1_PairHandDetected", "P1 Pair"),
        ("P2_SoftAceActive", "P2 SoftAce"),
        ("P3_DealerBustCard", "P3 DlrBust"),
        ("P4_ActionLegalityGate", "P4 Legal"),
        ("P5_GTO_Action_HIT", "P5 HIT"),
        ("P6_GTO_Action_STAND", "P6 STAND"),
        ("P7_GTO_Action_DOUBLE", "P7 DOUBLE"),
        ("P8_GTO_Action_SPLIT", "P8 SPLIT"),
        ("P9_GTO_Action_SURRENDER", "P9 SURR"),
        ("P10_InsuranceAndBadSplitVeto", "P10 Veto"),
    ]

    def __init__(self, fullscreen: bool = False) -> None:
        pygame.init()
        flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((self.WIN_WIDTH, self.WIN_HEIGHT), flags)
        pygame.display.set_caption(
            "AMERICAN BLACKJACK 21 // GEVVA0 TIER 1 (LUMEN + American_Blackjack -> BAYESIAN FUSER -> GEMMA 4 26B)"
        )
        self._init_fonts()
        self.particles: List[ChipParticle] = []
        self.time_sec: float = 0.0
        self.buttons: Dict[str, pygame.Rect] = {}
        self._prev_gevva_wins = 0

    def _init_fonts(self) -> None:
        font_mono = "Consolas"
        font_sans = "Segoe UI"
        self.f_giant = pygame.font.SysFont(font_sans, 30, bold=True)
        self.f_huge = pygame.font.SysFont(font_sans, 21, bold=True)
        self.f_title = pygame.font.SysFont(font_sans, 15, bold=True)
        self.f_header = pygame.font.SysFont(font_mono, 13, bold=True)
        self.f_bold = pygame.font.SysFont(font_mono, 12, bold=True)
        self.f_regular = pygame.font.SysFont(font_mono, 12)
        self.f_small = pygame.font.SysFont(font_mono, 11)
        self.f_tiny = pygame.font.SysFont(font_mono, 10)
        self.f_card = pygame.font.SysFont(font_sans, 14, bold=True)
        self.f_suit = pygame.font.SysFont(font_sans, 17, bold=True)

    def spawn_chips(self, x: float, y: float, count: int = 14) -> None:
        for _ in range(count):
            ang = random.uniform(-math.pi * 0.85, -math.pi * 0.15)
            spd = random.uniform(75, 210)
            col = self.PALETTE["gold"] if random.random() < 0.6 else self.PALETTE["cyber_mint"]
            self.particles.append(
                ChipParticle(
                    x=x + random.uniform(-16, 16),
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    life=0.0,
                    max_life=random.uniform(0.50, 0.90),
                    color=col,
                    size=random.uniform(5, 8),
                )
            )

    def render_loading(self, title_msg: str, detail: str = "") -> None:
        self.screen.fill(self.PALETTE["bg"])
        cx, cy = self.WIN_WIDTH // 2, self.WIN_HEIGHT // 2
        box = pygame.Rect(cx - 360, cy - 135, 720, 270)
        pygame.draw.rect(self.screen, self.PALETTE["panel_bg"], box, border_radius=14)
        pygame.draw.rect(self.screen, self.PALETTE["cyber_cyan"], box, 2, border_radius=14)

        self._draw_playing_card(cx - 285, cy - 38, Card("A", "♠", 11), scale=1.1)
        self._draw_playing_card(cx + 235, cy - 38, Card("K", "♦", 10), scale=1.1)

        t_surf = self.f_huge.render("GEVVA0 TIER 1 // AMERICAN BLACKJACK 21", True, self.PALETTE["gold"])
        self.screen.blit(t_surf, t_surf.get_rect(center=(cx, cy - 70)))

        m_surf = self.f_title.render(title_msg, True, self.PALETTE["text_white"])
        self.screen.blit(m_surf, m_surf.get_rect(center=(cx, cy - 16)))

        if detail:
            d_surf = self.f_small.render(detail, True, self.PALETTE["cyber_cyan"])
            self.screen.blit(d_surf, d_surf.get_rect(center=(cx, cy + 20)))

        dots = "." * (int(pygame.time.get_ticks() / 300) % 4)
        w_surf = self.f_small.render(
            f"LUMEN + American_Blackjack Cartridge -> Bayesian Fuser -> Gemma 4 26B fast_path{dots:<3}",
            True,
            self.PALETTE["text_dim"],
        )
        self.screen.blit(w_surf, w_surf.get_rect(center=(cx, cy + 65)))
        pygame.display.flip()

    def button_at(self, pos: Tuple[int, int]) -> Optional[str]:
        for name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                return name
        return None

    def render(self, game: BlackjackGame, brain: BaseBlackjackBrain, dt: float) -> None:
        self.time_sec += dt
        if game.card_anim_timer > 0:
            game.card_anim_timer = max(0.0, game.card_anim_timer - dt)
        if game.banner_timer > 0:
            game.banner_timer = max(0.0, game.banner_timer - dt)

        if game.stats.gevva_wins > self._prev_gevva_wins and (not game.sim_mode or game.sim_speed == 1):
            self.spawn_chips(485, 290, count=12)
        self._prev_gevva_wins = game.stats.gevva_wins

        self.buttons.clear()
        self.screen.fill(self.PALETTE["bg"])

        self._draw_casino_panel(game, brain)
        self._draw_tier1_panel(game, brain)
        self._update_particles(dt)

        pygame.display.flip()

    # ------------------------------------------------------------------
    # PLAYING CARD & BUTTON PRIMITIVES
    # ------------------------------------------------------------------
    def _draw_playing_card(
        self,
        x: int,
        y: int,
        card: Optional[Card],
        hidden: bool = False,
        scale: float = 1.0,
        highlight_border: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        w = int(46 * scale)
        h = int(65 * scale)
        pygame.draw.rect(self.screen, (6, 8, 12), (x + 3, y + 4, w, h), border_radius=7)
        rect = pygame.Rect(x, y, w, h)

        if hidden or card is None:
            pygame.draw.rect(self.screen, (22, 42, 68), rect, border_radius=7)
            pygame.draw.rect(self.screen, self.PALETTE["cyber_cyan"], rect, 2, border_radius=7)
            inner = rect.inflate(-8, -8)
            pygame.draw.rect(self.screen, (16, 30, 50), inner, border_radius=4)
            q_lbl = self.f_bold.render("G0", True, self.PALETTE["cyber_cyan"])
            self.screen.blit(q_lbl, q_lbl.get_rect(center=rect.center))
            return

        pygame.draw.rect(self.screen, self.PALETTE["card_face"], rect, border_radius=7)
        bdr_col = highlight_border or (175, 185, 205)
        pygame.draw.rect(self.screen, bdr_col, rect, 2 if highlight_border else 1, border_radius=7)

        is_red = card.suit in ("♥", "♦")
        col = self.PALETTE["suit_red"] if is_red else self.PALETTE["suit_black"]
        r_surf = self.f_card.render(card.rank, True, col)
        s_surf = self.f_suit.render(card.suit, True, col)
        self.screen.blit(r_surf, (x + 4, y + 2))
        self.screen.blit(s_surf, s_surf.get_rect(center=(x + w // 2, y + int(h * 0.60))))

    def _draw_button(
        self,
        key: str,
        rect: pygame.Rect,
        label: str,
        bg_color: Tuple[int, int, int],
        border_color: Tuple[int, int, int],
        text_color: Tuple[int, int, int] = (245, 247, 252),
        enabled: bool = True,
        font: Optional[pygame.font.Font] = None,
    ) -> None:
        self.buttons[key] = rect
        f = font or self.f_bold
        mx, my = pygame.mouse.get_pos()
        hovered = enabled and rect.collidepoint((mx, my))
        if not enabled:
            bg = (22, 24, 34)
            bdr = (42, 46, 62)
            txt = (82, 88, 108)
        else:
            bg = tuple(min(255, c + (22 if hovered else 0)) for c in bg_color)
            bdr = border_color
            txt = text_color

        pygame.draw.rect(self.screen, bg, rect, border_radius=7)
        pygame.draw.rect(self.screen, bdr, rect, 2 if hovered else 1, border_radius=7)
        surf = f.render(label, True, txt)
        self.screen.blit(surf, surf.get_rect(center=rect.center))

    # ------------------------------------------------------------------
    # LEFT VIEWPORT: AMERICAN BLACKJACK TABLE
    # ------------------------------------------------------------------
    def _draw_casino_panel(self, game: BlackjackGame, brain: BaseBlackjackBrain) -> None:
        px, py, pw, ph = 16, 16, 636, self.WIN_HEIGHT - 32
        panel = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(self.screen, self.PALETTE["panel_bg"], panel, border_radius=12)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], panel, 1, border_radius=12)

        hdr = pygame.Rect(px, py, pw, 40)
        pygame.draw.rect(self.screen, self.PALETTE["panel_header"], hdr, border_top_left_radius=12, border_top_right_radius=12)
        t_lbl = self.f_title.render(
            f"♠ AMERICAN BLACKJACK 21 // {game.rules.summary_tag}",
            True,
            self.PALETTE["gold"],
        )
        self.screen.blit(t_lbl, (px + 14, py + 10))

        # Top Control Bar
        cy = py + 46
        if game.sim_mode:
            mode_lbl = "MODE: GEMMA 4 vs LUMEN (M)" if game.is_gemma_vs_lumen else "MODE: BOT vs LUMEN SIM (M)"
            mode_bg = (22, 58, 72)
            mode_bdr = self.PALETTE["cyber_cyan"]
        else:
            mode_lbl = "MODE: HUMAN vs LUMEN (M)"
            mode_bg = (58, 28, 64)
            mode_bdr = self.PALETTE["purple"]
        self._draw_button("toggle_mode", pygame.Rect(px + 12, cy, 224, 28), mode_lbl, mode_bg, mode_bdr, font=self.f_small)

        spd_names = {1: "SPEED: 1x (S)", 2: "SPEED: 10x (S)", 3: "SPEED: TURBO (S)"}
        self._draw_button(
            "cycle_speed",
            pygame.Rect(px + 242, cy, 128, 28),
            spd_names.get(game.sim_speed, "SPEED: 1x"),
            (28, 36, 56),
            self.PALETTE["amber"] if game.sim_speed > 1 else self.PALETTE["panel_border"],
            font=self.f_small,
        )
        self._draw_button(
            "turbo_50",
            pygame.Rect(px + 376, cy, 144, 28),
            "⚡ +50 SIM HANDS (T)",
            (26, 56, 46),
            self.PALETTE["cyber_mint"],
            font=self.f_small,
        )
        self._draw_button(
            "deal_hand",
            pygame.Rect(px + 526, cy, 98, 28),
            "NEXT HAND (N)",
            (36, 38, 56),
            self.PALETTE["panel_border"],
            font=self.f_small,
        )
        cy += 34

        # 1. Dealer Stage (American Hole Card & Peek Status)
        dealer_h = 100
        dealer_rect = pygame.Rect(px + 12, cy, pw - 24, dealer_h)
        pygame.draw.rect(self.screen, self.PALETTE["felt_bg"], dealer_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], dealer_rect, 1, border_radius=10)

        d_rule_str = "H17 - HITS SOFT 17" if game.rules.dealer_hits_soft_17 else "S17 - STANDS ALL 17s"
        self.screen.blit(
            self.f_bold.render(f"HOUSE DEALER ({d_rule_str})", True, self.PALETTE["gold"]),
            (dealer_rect.x + 14, dealer_rect.y + 8),
        )
        up_val = game.dealer_upcard_value
        d_bust_pct = game.solver.get_dealer_probs(up_val, h17=game.rules.dealer_hits_soft_17)[5] * 100.0
        if game.dealer_hole_revealed:
            d_status = f"Total: {game.dealer_hand.total}" + (" (BUST!)" if game.dealer_hand.is_busted else "")
        else:
            d_status = f"Upcard: {game.dealer_upcard_rank}  |  Post-Peek Bust: {d_bust_pct:.1f}%"
        self.screen.blit(self.f_small.render(d_status, True, self.PALETTE["text_white"]), (dealer_rect.x + 14, dealer_rect.y + 28))

        if game.dealer_peeked_no_bj and not game.dealer_hole_revealed:
            peek_txt = "✓ AMERICAN PEEK: NO DEALER BJ"
            self.screen.blit(self.f_tiny.render(peek_txt, True, self.PALETTE["cyber_mint"]), (dealer_rect.x + 14, dealer_rect.y + 48))
        elif game.phase == "INSURANCE_TURN":
            self.screen.blit(
                self.f_tiny.render("⚠ ACE UPCARD: INSURANCE / EVEN MONEY OFFER", True, self.PALETTE["amber"]),
                (dealer_rect.x + 14, dealer_rect.y + 48),
            )

        # Shoe & Rules Summary on right side of Dealer Stage
        shoe_txt = f"{game.rules.num_decks}-Deck Shoe: {game.decks_remaining:.1f}d left"
        self.screen.blit(self.f_tiny.render(shoe_txt, True, self.PALETTE["text_dim"]), (dealer_rect.right - 185, dealer_rect.y + 10))
        rules_sub = f"{'DAS' if game.rules.double_after_split else 'NDAS'} | {'Late Surrender' if game.rules.late_surrender else 'No Surrender'}"
        self.screen.blit(self.f_tiny.render(rules_sub, True, self.PALETTE["cyber_cyan"]), (dealer_rect.right - 185, dealer_rect.y + 26))
        self.screen.blit(self.f_tiny.render("BJ Pays 3:2 | Max 4 Hands", True, self.PALETTE["text_dim"]), (dealer_rect.right - 185, dealer_rect.y + 42))

        d_cards = game.dealer_hand.cards
        start_x = dealer_rect.x + 245
        for c_i, c in enumerate(d_cards):
            hide = (c_i == 1) and (not game.dealer_hole_revealed)
            self._draw_playing_card(start_x + c_i * 36, dealer_rect.y + 18, c, hidden=hide, scale=0.95)

        cy += dealer_h + 8

        # 2. Twin Player Seats (Seat 0: Human/Challenger vs Seat 1: Gevva0 Tier 1)
        seat_w = (pw - 32) // 2
        seat_h = 160
        s0_rect = pygame.Rect(px + 12, cy, seat_w, seat_h)
        s1_rect = pygame.Rect(px + 20 + seat_w, cy, seat_w, seat_h)

        self._draw_seat_card(
            s0_rect,
            title=game.challenger_name,
            hands=game.challenger_hands,
            active_idx=game.challenger_active_idx,
            is_turn=(game.phase in ("CHALLENGER_TURN", "INSURANCE_TURN")),
            is_gevva=False,
            bankroll=game.stats.challenger_bankroll,
            net_units=game.stats.challenger_net_units,
            game=game,
            brain=brain,
        )
        self._draw_seat_card(
            s1_rect,
            title="GEVVA0 TIER 1 (LUMEN+G4)",
            hands=game.gevva_hands,
            active_idx=game.gevva_active_idx,
            is_turn=(game.phase == "GEVVA_TURN"),
            is_gevva=True,
            bankroll=game.stats.gevva_bankroll,
            net_units=game.stats.gevva_net_units,
            game=game,
            brain=brain,
        )
        cy += seat_h + 8

        # 3. Head-to-Head Comparison Strip (AI vs AI) OR Interactive 5-Action Deck (Human Mode)
        act_h = 102
        act_rect = pygame.Rect(px + 12, cy, pw - 24, act_h)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], act_rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], act_rect, 1, border_radius=10)

        gto = game.current_active_gto()
        ev_d = f"{gto.ev_double:+.2f}" if gto.can_double else "N/A"
        ev_sp = f"{gto.ev_split:+.2f}" if gto.can_split else "N/A"
        ev_sur = f"{gto.ev_surrender:+.2f}" if gto.can_surrender else "N/A"
        ev_line = (
            f"AMERICAN BJ EV: H={gto.ev_hit:+.2f} S={gto.ev_stand:+.2f} "
            f"D={ev_d} P={ev_sp} R={ev_sur}  ▶ GTO[{gto.strategy_code}]: {gto.optimal_action}"
        )
        self.screen.blit(self.f_small.render(ev_line[:86], True, self.PALETTE["cyber_cyan"]), (act_rect.x + 12, act_rect.y + 8))

        if game.last_human_blunder:
            self.screen.blit(
                self.f_tiny.render(f"EV Blunder Alert: {game.last_human_blunder[:82]}", True, self.PALETTE["rose"]),
                (act_rect.x + 12, act_rect.y + 26),
            )
        elif game.banner_timer > 0 and game.banner_text:
            self.screen.blit(self.f_bold.render(game.banner_text[:76], True, game.banner_color), (act_rect.x + 12, act_rect.y + 25))
        else:
            self.screen.blit(
                self.f_tiny.render(f"Regime: {gto.regime_description[:88]}", True, self.PALETTE["text_dim"]),
                (act_rect.x + 12, act_rect.y + 26),
            )

        btn_y = act_rect.bottom - 46
        if game.sim_mode:
            # Head-to-Head Match Controls (Gemma 4 No LUMEN vs Gevva0 Tier 1 LUMEN)
            bw4 = (act_rect.width - 42) // 4
            pause_lbl = "▶ RESUME (SPACE)" if game.paused else "⏸ PAUSE (SPACE)"
            self._draw_button(
                "toggle_pause",
                pygame.Rect(act_rect.x + 12, btn_y, bw4, 36),
                pause_lbl,
                (22, 82, 66) if game.paused else (78, 56, 22),
                self.PALETTE["cyber_mint"] if game.paused else self.PALETTE["gold"],
                enabled=True,
                font=self.f_small,
            )
            self._draw_button(
                "step_once",
                pygame.Rect(act_rect.x + 18 + bw4, btn_y, bw4, 36),
                "⏭ STEP (ENTER)",
                (22, 62, 92),
                self.PALETTE["cyber_cyan"],
                enabled=True,
                font=self.f_small,
            )
            self._draw_button(
                "cycle_opponent",
                pygame.Rect(act_rect.x + 24 + bw4 * 2, btn_y, bw4, 36),
                "SEAT 0 OPP (O)",
                (64, 36, 92),
                self.PALETTE["purple"],
                enabled=True,
                font=self.f_small,
            )
            self._draw_button(
                "toggle_mode",
                pygame.Rect(act_rect.x + 30 + bw4 * 3, btn_y, bw4, 36),
                "HUMAN PLAY (M)",
                (38, 42, 62),
                self.PALETTE["panel_border"],
                enabled=True,
                font=self.f_small,
            )
        elif game.phase == "INSURANCE_TURN":
            kind = "EVEN MONEY" if game.challenger_hands[0].is_blackjack else "INSURANCE"
            bw2 = (act_rect.width - 30) // 2
            self._draw_button(
                "decline_insurance",
                pygame.Rect(act_rect.x + 12, btn_y, bw2, 36),
                f"✓ DECLINE {kind} (SPACE) [GTO OPTIMAL]",
                (20, 92, 74),
                self.PALETTE["cyber_mint"],
                enabled=True,
                font=self.f_small,
            )
            self._draw_button(
                "take_insurance",
                pygame.Rect(act_rect.x + 18 + bw2, btn_y, bw2, 36),
                f"⚠ TAKE {kind} (I) [-7.69% EV TRAP]",
                (92, 34, 48),
                self.PALETTE["rose"],
                enabled=True,
                font=self.f_small,
            )
        else:
            human_turn = (not game.sim_mode) and (game.phase == "CHALLENGER_TURN")
            h_cur = game.active_challenger_hand
            can_dbl = human_turn and game.can_double_hand(h_cur)
            can_spl = human_turn and game.can_split_hand(game.challenger_hands, h_cur)
            can_sur = human_turn and game.can_surrender_hand(h_cur)

            bw = (act_rect.width - 48) // 5
            self._draw_button(
                "hit",
                pygame.Rect(act_rect.x + 12, btn_y, bw, 36),
                "HIT (H)",
                (20, 92, 74),
                self.PALETTE["cyber_mint"],
                enabled=human_turn,
                font=self.f_small,
            )
            self._draw_button(
                "stand",
                pygame.Rect(act_rect.x + 18 + bw, btn_y, bw, 36),
                "STAND (K)",
                (108, 78, 18),
                self.PALETTE["gold"],
                enabled=human_turn,
                font=self.f_small,
            )
            self._draw_button(
                "double",
                pygame.Rect(act_rect.x + 24 + bw * 2, btn_y, bw, 36),
                "DOUBLE (D)",
                (20, 74, 108),
                self.PALETTE["cyber_cyan"],
                enabled=can_dbl,
                font=self.f_small,
            )
            self._draw_button(
                "split",
                pygame.Rect(act_rect.x + 30 + bw * 3, btn_y, bw, 36),
                "SPLIT (P)",
                (74, 38, 108),
                self.PALETTE["purple"],
                enabled=can_spl,
                font=self.f_small,
            )
            self._draw_button(
                "surrender",
                pygame.Rect(act_rect.x + 36 + bw * 4, btn_y, bw, 36),
                "SURR (R)",
                (96, 44, 28),
                self.PALETTE["orange"],
                enabled=can_sur,
                font=self.f_small,
            )
        cy += act_h + 8

        # 4. Live American Blackjack GTO Matrix Heatmap (Hard / Soft / Pairs vs 2..A)
        mat_h = 222
        mat_rect = pygame.Rect(px + 12, cy, pw - 24, mat_h)
        self._draw_strategy_matrix(mat_rect, game, gto)
        cy += mat_h + 8

        # 5. Live Action Feed
        feed_rect = pygame.Rect(px + 12, cy, pw - 24, py + ph - cy - 10)
        self._draw_action_feed(feed_rect, game)

    def _draw_seat_card(
        self,
        rect: pygame.Rect,
        title: str,
        hands: List[Hand],
        active_idx: int,
        is_turn: bool,
        is_gevva: bool,
        bankroll: float,
        net_units: float,
        game: BlackjackGame,
        brain: BaseBlackjackBrain,
    ) -> None:
        accent = self.PALETTE["cyber_cyan"] if is_gevva else self.PALETTE["purple"]
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], rect, border_radius=10)
        pygame.draw.rect(
            self.screen,
            accent if is_turn else self.PALETTE["panel_border"],
            rect,
            2 if is_turn else 1,
            border_radius=10,
        )

        self.screen.blit(self.f_bold.render(title[:26], True, accent), (rect.x + 10, rect.y + 8))
        u_col = self.PALETTE["cyber_mint"] if net_units >= 0 else self.PALETTE["rose"]
        bank_str = f"${bankroll:,.0f} ({net_units:+.1f}u)"
        b_surf = self.f_bold.render(bank_str, True, u_col)
        self.screen.blit(b_surf, (rect.right - b_surf.get_width() - 10, rect.y + 8))

        n_hands = len(hands)
        slot_w = (rect.width - 20) // max(1, min(n_hands, 4))
        scale = 0.94 if n_hands == 1 else (0.82 if n_hands == 2 else 0.70)
        c_step = 30 if n_hands == 1 else (20 if n_hands == 2 else 14)

        for h_idx, h in enumerate(hands[:4]):
            base_x = rect.x + 12 + h_idx * slot_w
            base_y = rect.y + 34
            is_curr_sub = is_turn and (h_idx == active_idx)
            for c_i, c in enumerate(h.cards[:6]):
                self._draw_playing_card(
                    base_x + c_i * c_step,
                    base_y,
                    c,
                    scale=scale,
                    highlight_border=accent if is_curr_sub else None,
                )

            tot_lbl = f"{'S' if h.is_soft else 'H'}{h.total}"
            if h.doubled:
                tot_lbl += "[2x]"
            if h.outcome:
                short_out = "SURR" if h.outcome == "SURRENDER" else ("EM" if h.outcome == "EVEN_MONEY" else h.outcome)
                out_col = (
                    self.PALETTE["cyber_mint"]
                    if h.outcome in ("WIN", "BLACKJACK", "EVEN_MONEY")
                    else (
                        self.PALETTE["orange"]
                        if h.outcome == "SURRENDER"
                        else (self.PALETTE["rose"] if h.outcome in ("LOSE", "BUST") else self.PALETTE["gold"])
                    )
                )
                tot_lbl += f" {short_out}({h.net_units:+.1f})"
            else:
                out_col = self.PALETTE["text_white"]
            self.screen.blit(self.f_tiny.render(tot_lbl[:22], True, out_col), (base_x, rect.bottom - 38))

        if not is_gevva:
            self._draw_button(
                "cycle_opponent",
                pygame.Rect(rect.right - 88, rect.bottom - 22, 80, 18),
                "SEAT 0 (O)",
                (35, 38, 58),
                self.PALETTE["panel_border"],
                font=self.f_tiny,
            )
            gto_s = f" | GTO:{brain.gemma_only_match_rate:.0f}%" if game.is_gemma_vs_lumen else ""
            w_txt = f"W/P/L:{game.stats.challenger_wins}/{game.stats.challenger_pushes}/{game.stats.challenger_losses}{gto_s}"
            self.screen.blit(self.f_tiny.render(w_txt, True, self.PALETTE["text_dim"]), (rect.x + 10, rect.bottom - 19))
        else:
            w_txt = (
                f"W/P/L:{game.stats.gevva_wins}/{game.stats.gevva_pushes}/{game.stats.gevva_losses} | "
                f"GTO:{brain.gto_match_rate:.0f}% Sr:{game.stats.gevva_surrenders}"
            )
            self.screen.blit(self.f_tiny.render(w_txt, True, self.PALETTE["text_dim"]), (rect.x + 10, rect.bottom - 19))

    def _draw_strategy_matrix(
        self,
        rect: pygame.Rect,
        game: BlackjackGame,
        gto: BlackjackGTOEvaluation,
    ) -> None:
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], rect, 1, border_radius=10)

        r = game.rules
        hdr_txt = (
            f"AMERICAN BJ MATRIX ({'H17' if r.dealer_hits_soft_17 else 'S17'}/"
            f"{'DAS' if r.double_after_split else 'NDAS'}/{'LS' if r.late_surrender else 'NoLS'}) "
            f"[H=Hit S=Stand D=Dbl P=Split R=Surr]"
        )
        self.screen.blit(self.f_small.render(hdr_txt, True, self.PALETTE["cyber_cyan"]), (rect.x + 10, rect.y + 7))

        rows = [
            ("Hard 17+", 17, False, False, 0),
            ("Hard 16", 16, False, False, 0),
            ("Hard 15", 15, False, False, 0),
            ("Hard 13-14", 14, False, False, 0),
            ("Hard 12", 12, False, False, 0),
            ("Hard 10-11", 11, False, False, 0),
            ("Soft 18 (A,7)", 18, True, False, 0),
            ("Pair 8,8 / A,A", 16, False, True, 8),
            ("Pair 4,4 / 9,9", 18, False, True, 9),
        ]
        upcards = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

        gx, gy = rect.x + 114, rect.y + 26
        cell_w = (rect.width - 124) // 10
        cell_h = 19

        for c_idx, up in enumerate(upcards):
            up_lbl = "A" if up == 11 else str(up)
            is_cur_col = up == gto.dealer_upcard
            col = self.PALETTE["gold"] if is_cur_col else self.PALETTE["text_dim"]
            s = self.f_tiny.render(up_lbl, True, col)
            self.screen.blit(s, s.get_rect(center=(gx + c_idx * cell_w + cell_w // 2, gy + 5)))

        gy += 14

        active_row_idx = 0
        if gto.can_split and gto.is_pair:
            active_row_idx = 7 if gto.pair_rank in (8, 11) else 8
        elif gto.is_soft:
            active_row_idx = 6
        elif gto.player_total >= 17:
            active_row_idx = 0
        elif gto.player_total == 16:
            active_row_idx = 1
        elif gto.player_total == 15:
            active_row_idx = 2
        elif gto.player_total in (13, 14):
            active_row_idx = 3
        elif gto.player_total == 12:
            active_row_idx = 4
        else:
            active_row_idx = 5

        act_colors = {
            "HIT": (22, 85, 68),
            "STAND": (115, 84, 20),
            "DOUBLE": (18, 78, 115),
            "SPLIT": (82, 42, 120),
            "SURRENDER": (118, 52, 32),
        }
        act_code = {"HIT": "H", "STAND": "S", "DOUBLE": "D", "SPLIT": "P", "SURRENDER": "R"}

        for r_idx, (r_label, tot, soft, pair, p_rank) in enumerate(rows):
            ry = gy + r_idx * cell_h
            is_cur_row = r_idx == active_row_idx
            r_surf = self.f_tiny.render(r_label, True, self.PALETTE["gold"] if is_cur_row else self.PALETTE["text_dim"])
            self.screen.blit(r_surf, (rect.x + 10, ry + 2))

            for c_idx, up in enumerate(upcards):
                cx = gx + c_idx * cell_w
                act, _ = game.solver.canonical_basic_strategy(
                    tot=tot,
                    is_soft=soft,
                    is_pair=pair,
                    pair_rank=p_rank,
                    up=up,
                    can_double=True,
                    can_split=pair,
                    can_surrender=r.late_surrender,
                    h17=r.dealer_hits_soft_17,
                    das=r.double_after_split,
                )
                c_rect = pygame.Rect(cx + 1, ry + 1, cell_w - 2, cell_h - 2)
                pygame.draw.rect(self.screen, act_colors.get(act, (30, 35, 50)), c_rect, border_radius=3)

                if is_cur_row and up == gto.dealer_upcard:
                    pygame.draw.rect(self.screen, (255, 255, 255), c_rect, 2, border_radius=3)

                code_s = self.f_tiny.render(act_code.get(act, "H"), True, self.PALETTE["text_white"])
                self.screen.blit(code_s, code_s.get_rect(center=c_rect.center))

    def _draw_action_feed(self, rect: pygame.Rect, game: BlackjackGame) -> None:
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], rect, 1, border_radius=10)

        self.screen.blit(
            self.f_bold.render("LIVE AMERICAN BLACKJACK ACTION & BAYESIAN FUSER LOG:", True, self.PALETTE["text_white"]),
            (rect.x + 12, rect.y + 6),
        )
        y = rect.y + 24
        recent = list(game.events)[-4:]
        if not recent:
            self.screen.blit(
                self.f_small.render(
                    "Play (H=Hit, K=Stand, D=Double, P=Split, R=Surrender) or press M for Sim!",
                    True,
                    self.PALETTE["text_dim"],
                ),
                (rect.x + 12, y + 4),
            )
            return

        for ev in reversed(recent):
            if y + 14 > rect.bottom - 4:
                break
            col = self.PALETTE["cyber_cyan"] if ev.actor == "GEVVA-T1" else self.PALETTE["purple"]
            if ev.action == "BUST":
                col = self.PALETTE["rose"]
            elif ev.action == "DOUBLE":
                col = self.PALETTE["gold"]
            elif ev.action == "SURRENDER":
                col = self.PALETTE["orange"]
            lat_tag = f" [{ev.latency_ms:.1f}ms]" if ev.latency_ms > 0 else ""
            line = f"[{ev.actor}] {ev.note} (GTO: {ev.gto_optimal}){lat_tag}"
            self.screen.blit(self.f_tiny.render(line[:88], True, col), (rect.x + 12, y))
            y += 15

    # ------------------------------------------------------------------
    # RIGHT VIEWPORT: TIER 1 LUMEN + CARTRIDGE -> BAYESIAN FUSER -> GEMMA 4 26B
    # ------------------------------------------------------------------
    def _draw_tier1_panel(self, game: BlackjackGame, brain: BaseBlackjackBrain) -> None:
        px, py, pw, ph = 664, 16, self.WIN_WIDTH - 680, self.WIN_HEIGHT - 32
        panel = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(self.screen, self.PALETTE["panel_bg"], panel, border_radius=12)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], panel, 1, border_radius=12)

        hdr = pygame.Rect(px, py, pw, 40)
        pygame.draw.rect(self.screen, self.PALETTE["panel_header"], hdr, border_top_left_radius=12, border_top_right_radius=12)
        t_lbl = self.f_title.render(
            "⚡ TIER 1 // LUMEN + American_Blackjack -> BAYESIAN FUSER -> GEMMA 4 26B",
            True,
            self.PALETTE["cyber_cyan"],
        )
        self.screen.blit(t_lbl, (px + 14, py + 10))

        cy = py + 46
        p50, p95 = brain.latency_stats()
        vram_col = self.PALETTE["cyber_mint"] if not brain.load_pou_bank else self.PALETTE["gold"]
        self.screen.blit(
            self.f_small.render(f"PIPELINE: {brain.vram_profile_label[:54]} | p50={p50:.1f}ms p95={p95:.1f}ms", True, vram_col),
            (px + 12, cy),
        )
        cy += 20

        # Toggle Strip Row 1: Pipeline Controls [1] LUMEN, [2] American_Blackjack Cartridge, [3] Tier 2 CoT
        bw3 = (pw - 32) // 3
        self._draw_button(
            "toggle_lumen",
            pygame.Rect(px + 12, cy, bw3, 25),
            f"[1] LUMEN: {'ON' if brain.use_lumen else 'OFF'}",
            (22, 68, 56) if brain.use_lumen else (46, 26, 36),
            self.PALETTE["cyber_mint"] if brain.use_lumen else self.PALETTE["rose"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_cartridge",
            pygame.Rect(px + 16 + bw3, cy, bw3, 25),
            f"[2] BJ Cartridge: {'ON' if brain.blackjack_cartridge else 'OFF'}",
            (24, 58, 86) if brain.blackjack_cartridge else (46, 26, 36),
            self.PALETTE["cyber_cyan"] if brain.blackjack_cartridge else self.PALETTE["rose"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_cot",
            pygame.Rect(px + 20 + bw3 * 2, cy, bw3, 25),
            f"[3] Tier 2 CoT: {'ON' if brain.cot_enabled else 'OFF'}",
            (62, 46, 20) if brain.cot_enabled else (26, 30, 44),
            self.PALETTE["gold"] if brain.cot_enabled else self.PALETTE["panel_border"],
            font=self.f_tiny,
        )
        cy += 29

        # Toggle Strip Row 2: American Blackjack Table Rule Controls [4] S17/H17, [5] DAS/NDAS, [6] Late Surrender
        r = game.rules
        self._draw_button(
            "toggle_h17",
            pygame.Rect(px + 12, cy, bw3, 23),
            f"[4] Dealer 17: {'H17 (Hits)' if r.dealer_hits_soft_17 else 'S17 (Stands)'}",
            (30, 38, 58),
            self.PALETTE["amber"] if r.dealer_hits_soft_17 else self.PALETTE["panel_border"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_das",
            pygame.Rect(px + 16 + bw3, cy, bw3, 23),
            f"[5] Split 2x: {'DAS (Yes)' if r.double_after_split else 'NDAS (No)'}",
            (30, 38, 58),
            self.PALETTE["cyber_cyan"] if r.double_after_split else self.PALETTE["amber"],
            font=self.f_tiny,
        )
        self._draw_button(
            "toggle_ls",
            pygame.Rect(px + 20 + bw3 * 2, cy, bw3, 23),
            f"[6] Late Surrender: {'ON' if r.late_surrender else 'OFF'}",
            (30, 38, 58),
            self.PALETTE["orange"] if r.late_surrender else self.PALETTE["panel_border"],
            font=self.f_tiny,
        )
        cy += 29

        res = brain.last_result
        sit = brain.last_situation

        # 1. Active Hand State Prompt Box
        q_box = pygame.Rect(px + 12, cy, pw - 24, 42)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], q_box, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["cyber_blue"], q_box, 1, border_radius=8)
        q_str = sit.query_text if sit else "Waiting for Gevva0 Tier 1 hand decision..."
        self.screen.blit(self.f_tiny.render(q_str[:88], True, self.PALETTE["text_white"]), (q_box.x + 10, q_box.y + 6))
        if len(q_str) > 88:
            self.screen.blit(self.f_tiny.render(q_str[88:176], True, self.PALETTE["text_dim"]), (q_box.x + 10, q_box.y + 22))
        cy += 48

        # 2. Split Stage Cards: (1) LUMEN American_Blackjack 10 PoUs vs (2) Gemma 4 26B fast_path Logits
        branch_w = (pw - 32) // 2
        branch_h = 160
        lumen_box = pygame.Rect(px + 12, cy, branch_w, branch_h)
        llm_box = pygame.Rect(px + 20 + branch_w, cy, branch_w, branch_h)

        # Left Card: LUMEN + ONLY American_Blackjack Cartridge (10 PoUs Dimmer Board)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], lumen_box, border_radius=8)
        l_active = brain.use_lumen and brain.blackjack_cartridge
        pygame.draw.rect(
            self.screen,
            self.PALETTE["cyber_cyan"] if l_active else self.PALETTE["panel_border"],
            lumen_box,
            2 if l_active else 1,
            border_radius=8,
        )
        self.screen.blit(
            self.f_bold.render("(1) LUMEN: American_Blackjack", True, self.PALETTE["cyber_cyan"]),
            (lumen_box.x + 10, lumen_box.y + 5),
        )
        pou_sub = (
            "10 PoUs + CA Mutex (No PoU Bank)"
            if (l_active and not brain.load_pou_bank)
            else ("10 PoUs + CA Mutex (+1000-PoU Bank)" if l_active else "Bypassed (Cartridge OFF)")
        )
        self.screen.blit(self.f_tiny.render(pou_sub, True, self.PALETTE["text_dim"]), (lumen_box.x + 10, lumen_box.y + 20))

        pou_acts: Dict[str, float] = {}
        if res and isinstance(res.lumen_telemetry, dict):
            telem = res.lumen_telemetry.get("telemetry", res.lumen_telemetry)
            carts = telem.get("active_cartridges", []) or []
            for c in carts:
                if isinstance(c, dict) and c.get("pou_activations"):
                    pou_acts = dict(c["pou_activations"])
                    break

        pill_w = (lumen_box.width - 26) // 2
        for idx_p, (p_key, p_lbl) in enumerate(self.POU_SPECS):
            col_i = idx_p % 2
            row_i = idx_p // 2
            px_p = lumen_box.x + 10 + col_i * (pill_w + 6)
            py_p = lumen_box.y + 36 + row_i * 23
            val = float(pou_acts.get(p_key, 0.0)) if l_active else 0.0
            is_on = val >= 0.50
            p_rect = pygame.Rect(px_p, py_p, pill_w, 19)
            is_veto = (p_key == "P10_InsuranceAndBadSplitVeto")
            if is_on:
                bg = (88, 28, 42) if is_veto else (18, 66, 54)
                bdr = self.PALETTE["rose"] if is_veto else self.PALETTE["cyber_mint"]
                tc = self.PALETTE["text_white"]
            else:
                bg = (16, 20, 30)
                bdr = (38, 44, 62)
                tc = self.PALETTE["text_muted"]
            pygame.draw.rect(self.screen, bg, p_rect, border_radius=4)
            pygame.draw.rect(self.screen, bdr, p_rect, 1, border_radius=4)
            txt = f"{p_lbl:<9} {val:.2f}"
            self.screen.blit(self.f_tiny.render(txt, True, tc), (px_p + 5, py_p + 3))

        # Right Card: (2) Gemma 4 26B fast_path Pre-Fusion Probabilities (Legal-Only Menu)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], llm_box, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["purple"], llm_box, 1, border_radius=8)
        self.screen.blit(
            self.f_bold.render("(2) GEMMA 4 26B fast_path", True, self.PALETTE["purple"]),
            (llm_box.x + 10, llm_box.y + 5),
        )
        self.screen.blit(
            self.f_tiny.render("Pre-Fusion K=64 Micro-Head P(m | L_LLM/T)", True, self.PALETTE["text_dim"]),
            (llm_box.x + 10, llm_box.y + 20),
        )

        is_ins = bool(sit and sit.insurance_question)
        fast_probs = (res.metadata.get("llm_fast_probs", {}) if (res and res.metadata) else {})
        act_to_lbl = sit.action_to_label if sit else {}
        if is_ins:
            action_specs = [
                ("TAKE_INSURANCE", "TAKE INS", self.PALETTE["rose"]),
                ("DECLINE_INSURANCE", "DECLINE", self.PALETTE["cyber_mint"]),
            ]
        else:
            action_specs = [
                ("HIT", "HIT", self.PALETTE["cyber_mint"]),
                ("STAND", "STAND", self.PALETTE["gold"]),
                ("DOUBLE", "DOUBLE", self.PALETTE["cyber_cyan"]),
                ("SPLIT", "SPLIT", self.PALETTE["purple"]),
                ("SURRENDER", "SURR", self.PALETTE["orange"]),
            ]
        row_step = 23 if not is_ins else 42
        for idx, (act_key, a_name, a_col) in enumerate(action_specs):
            k_lbl = act_to_lbl.get(act_key)
            if k_lbl is not None:
                lbl_txt = f"[{k_lbl}] {a_name}"
                p_val = float(fast_probs.get(k_lbl, 0.0))
                bar_col = a_col
            else:
                lbl_txt = f"[-] {a_name} (N/A)"
                p_val = 0.0
                bar_col = self.PALETTE["text_muted"]
            self._draw_compact_prob_row(
                llm_box.x + 10,
                llm_box.y + 38 + idx * row_step,
                llm_box.width - 20,
                lbl_txt,
                p_val,
                bar_col,
            )

        cy += branch_h

        # Merge lines into (3) Bayesian Fuser
        mid_x = px + pw // 2
        left_cx = px + pw // 4
        right_cx = px + (pw * 3) // 4
        pygame.draw.line(self.screen, self.PALETTE["cyber_cyan"], (left_cx, cy), (left_cx, cy + 4), 2)
        pygame.draw.line(self.screen, self.PALETTE["purple"], (right_cx, cy), (right_cx, cy + 4), 2)
        pygame.draw.line(self.screen, self.PALETTE["cyber_mint"], (left_cx, cy + 4), (right_cx, cy + 4), 2)
        pygame.draw.line(self.screen, self.PALETTE["cyber_mint"], (mid_x, cy + 4), (mid_x, cy + 8), 2)
        cy += 8

        # 3. Bayesian Logit Fuser Output Box
        fuse_h = 162
        fuse_box = pygame.Rect(px + 12, cy, pw - 24, fuse_h)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], fuse_box, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["cyber_mint"], fuse_box, 2, border_radius=8)

        self.screen.blit(
            self.f_bold.render(
                "(3) BAYESIAN FUSER // S(m) = L_LLM/T + w·E_LUMEN - λ·V_CA",
                True,
                self.PALETTE["cyber_mint"],
            ),
            (fuse_box.x + 12, fuse_box.y + 5),
        )

        f_probs = res.probs if res else {}
        win_lbl = res.label if res else "A"
        v_ca_by_lbl: Dict[str, float] = {}
        if res and isinstance(res.lumen_telemetry, dict) and sit:
            telem = res.lumen_telemetry.get("telemetry", res.lumen_telemetry)
            v_ca_list = list(telem.get("v_ca_veto", []) or [])
            for i_l, l_k in enumerate(sit.option_labels):
                if i_l < len(v_ca_list):
                    v_ca_by_lbl[l_k] = float(v_ca_list[i_l])

        if is_ins:
            full_labels = [
                ("TAKE_INSURANCE", "TAKE INSURANCE / EVEN MONEY", self.PALETTE["rose"]),
                ("DECLINE_INSURANCE", "DECLINE INSURANCE (GTO)", self.PALETTE["cyber_mint"]),
            ]
        else:
            full_labels = [
                ("HIT", "HIT (DRAW CARD)", self.PALETTE["cyber_mint"]),
                ("STAND", "STAND (HOLD TOTAL)", self.PALETTE["gold"]),
                ("DOUBLE", "DOUBLE DOWN (2x)", self.PALETTE["cyber_cyan"]),
                ("SPLIT", "SPLIT PAIR (2x)", self.PALETTE["purple"]),
                ("SURRENDER", "LATE SURRENDER (-0.5u)", self.PALETTE["orange"]),
            ]

        for idx, (act_key, full_txt, col) in enumerate(full_labels):
            k_lbl = act_to_lbl.get(act_key)
            if k_lbl is not None:
                vetoed = v_ca_by_lbl.get(k_lbl, 0.0) >= 0.90
                locked = (win_lbl == k_lbl) and l_active and (not vetoed)
                tag = "VETO" if vetoed else ("LOCK" if locked else "")
                row_lbl = f"[{k_lbl}] {full_txt}"
                p_val = float(f_probs.get(k_lbl, 0.0))
                is_sel = (win_lbl == k_lbl)
                row_col = col
            else:
                tag = "N/A"
                row_lbl = f"[-] {full_txt}"
                p_val = 0.0
                is_sel = False
                row_col = self.PALETTE["text_muted"]
            self._draw_fuser_bar(
                fuse_box.x + 12,
                fuse_box.y + 24 + idx * 27,
                fuse_box.width - 24,
                row_lbl,
                p_val,
                selected=is_sel,
                color=row_col,
                tag=tag,
            )
        cy += fuse_h + 6

        # 4. Zero-Leakage & Fairness Audit Telemetry Card (4 Cryptographic / Mathematical Proofs)
        audit_h = 110
        audit_box = pygame.Rect(px + 12, cy, pw - 24, audit_h)
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], audit_box, border_radius=8)
        pygame.draw.rect(self.screen, self.PALETTE["cyber_cyan"], audit_box, 1, border_radius=8)

        mode_s = res.mode if res else "tier1_lumen"
        aud = brain.last_audit
        self.screen.blit(
            self.f_bold.render("ZERO-LEAKAGE & FAIRNESS AUDIT TELEMETRY:", True, self.PALETTE["gold"]),
            (audit_box.x + 10, audit_box.y + 5),
        )

        # Field 1 & 2: prompt_sha256 + scribe_context_tokens_added: 0
        sha_short = aud.prompt_sha256[:12] if aud else "------------"
        if brain.shared_prompt_comparisons > 0:
            hash_tag = f"IDENTICAL ✓ ({brain.prompt_hash_match_rate:.0f}%)"
            h_col = self.PALETTE["cyber_mint"] if brain.prompt_hash_match_rate >= 99.9 else self.PALETTE["rose"]
        else:
            hash_tag = "READY"
            h_col = self.PALETTE["cyber_cyan"]
        line_a1 = f"1. prompt_sha256: {sha_short} [{hash_tag}] | scribe_ctx_tokens: {brain.max_scribe_context_tokens_added}"
        self.screen.blit(self.f_tiny.render(line_a1[:70], True, h_col), (audit_box.x + 10, audit_box.y + 23))

        # Field 3: gemma4_raw_top1 vs lumen_fused_top1 (Pre- vs Post-Veto Logits)
        if aud:
            raw_t1 = aud.gemma4_raw_top1
            fus_t1 = aud.lumen_fused_top1
            ov_tag = "PREFRONTAL VETO ✓" if aud.prefrontal_override else "ALIGNED"
            ov_col = self.PALETTE["amber"] if aud.prefrontal_override else self.PALETTE["text_white"]
            line_a2 = f"2. Pre->Post Veto: raw={raw_t1} -> fused={fus_t1} [{ov_tag}] (Overrides:{brain.prefrontal_overrides})"
        else:
            ov_col = self.PALETTE["text_dim"]
            line_a2 = "2. Pre->Post Veto: Waiting for decision..."
        self.screen.blit(self.f_tiny.render(line_a2[:70], True, ov_col), (audit_box.x + 10, audit_box.y + 41))

        # Field 4: parsed_action_rate (Baseline Fairness Check)
        line_a3 = (
            f"3. parsed_action_rate: {brain.parsed_action_rate:.1f}% "
            f"(GTO:{brain.gemma_only_gto_agreements} Valid-Wrong:{brain.gemma_valid_but_wrong_count} Illegal:{brain.gemma_illegal_raw_count})"
        )
        p_col = self.PALETTE["cyber_mint"] if brain.parsed_action_rate >= 99.0 else self.PALETTE["rose"]
        self.screen.blit(self.f_tiny.render(line_a3[:70], True, p_col), (audit_box.x + 10, audit_box.y + 59))

        # Proof log line: latest prefrontal override example or CA logit modulation status
        if brain.prefrontal_override_examples:
            ex_txt = f"4. Veto Proof: {brain.prefrontal_override_examples[-1]}"
            self.screen.blit(self.f_tiny.render(ex_txt[:88], True, self.PALETTE["cyber_cyan"]), (audit_box.x + 10, audit_box.y + 77))
        else:
            self.screen.blit(
                self.f_tiny.render(
                    "4. Logit-Only Modulation: bonus_map (+4.5) & v_ca_map (V_CA=1.0) — 0 KV tokens added",
                    True,
                    self.PALETTE["text_dim"],
                ),
                (audit_box.x + 10, audit_box.y + 77),
            )

        ent_v = res.entropy if res else 0.0
        mar_v = res.margin if res else 0.0
        self.screen.blit(
            self.f_tiny.render(
                f"   H={ent_v:.3f} | Margin Δ={mar_v:.3f} | Cart Locks={brain.cartridge_locks} | CoT={brain.cot_escalations}",
                True,
                self.PALETTE["text_dim"],
            ),
            (audit_box.x + 10, audit_box.y + 93),
        )

        badge_rect = pygame.Rect(audit_box.right - 134, audit_box.y + 8, 124, 44)
        if mode_s == "cot_verified":
            b_bg, b_bdr, b_t1, b_t2 = (66, 48, 16), self.PALETTE["gold"], "[ TIER 2 CoT ]", "Escalated"
        elif mode_s == "tier1_lumen":
            b_bg, b_bdr, b_t1, b_t2 = (18, 56, 44), self.PALETTE["cyber_mint"], "[ EXIT TIER 1 ]", "Logit Veto"
        else:
            b_bg, b_bdr, b_t1, b_t2 = (44, 30, 62), self.PALETTE["purple"], "[ FAST PATH ]", "Gemma 4 Only"
        pygame.draw.rect(self.screen, b_bg, badge_rect, border_radius=7)
        pygame.draw.rect(self.screen, b_bdr, badge_rect, 2, border_radius=7)
        t1_s = self.f_small.render(b_t1, True, b_bdr)
        t2_s = self.f_tiny.render(b_t2, True, self.PALETTE["text_white"])
        self.screen.blit(t1_s, t1_s.get_rect(center=(badge_rect.centerx, badge_rect.centery - 7)))
        self.screen.blit(t2_s, t2_s.get_rect(center=(badge_rect.centerx, badge_rect.centery + 9)))

        cy += audit_h + 6

        # 5. High-Speed Simulation Scoreboard
        sim_rect = pygame.Rect(px + 12, cy, pw - 24, py + ph - cy - 10)
        self._draw_sim_scoreboard(sim_rect, game, brain)

    def _draw_compact_prob_row(
        self,
        x: int,
        y: int,
        w: int,
        label: str,
        prob: float,
        color: Tuple[int, int, int],
    ) -> None:
        self.screen.blit(self.f_tiny.render(label, True, self.PALETTE["text_white"]), (x, y))
        pct_surf = self.f_tiny.render(f"{prob*100:5.1f}%", True, color)
        self.screen.blit(pct_surf, (x + w - pct_surf.get_width(), y))
        bar_y = y + 12
        pygame.draw.rect(self.screen, (14, 17, 26), (x, bar_y, w, 7), border_radius=3)
        fill_w = int(w * max(0.0, min(1.0, prob)))
        if fill_w > 0:
            pygame.draw.rect(self.screen, color, (x, bar_y, fill_w, 7), border_radius=3)

    def _draw_fuser_bar(
        self,
        x: int,
        y: int,
        w: int,
        label: str,
        prob: float,
        selected: bool,
        color: Tuple[int, int, int],
        tag: str = "",
    ) -> None:
        row_rect = pygame.Rect(x, y, w, 25)
        pygame.draw.rect(self.screen, (20, 26, 38) if selected else (15, 18, 28), row_rect, border_radius=5)
        pygame.draw.rect(
            self.screen,
            color if selected else self.PALETTE["panel_border"],
            row_rect,
            2 if selected else 1,
            border_radius=5,
        )
        prefix = "▶ " if selected else "  "
        lbl_surf = self.f_small.render(
            f"{prefix}{label}",
            True,
            self.PALETTE["text_white"] if selected else self.PALETTE["text_dim"],
        )
        self.screen.blit(lbl_surf, (x + 8, y + 5))

        bar_x = x + 230
        bar_w = w - 348
        pygame.draw.rect(self.screen, (11, 14, 22), (bar_x, y + 7, bar_w, 11), border_radius=4)
        fill_w = int(bar_w * max(0.0, min(1.0, prob)))
        if fill_w > 0:
            pygame.draw.rect(self.screen, color, (bar_x, y + 7, fill_w, 11), border_radius=4)

        pct_surf = self.f_bold.render(
            f"{prob*100:5.1f}%",
            True,
            color if selected else self.PALETTE["text_dim"],
        )
        self.screen.blit(pct_surf, (bar_x + bar_w + 8, y + 5))

        if tag:
            t_col = (
                self.PALETTE["rose"]
                if tag == "VETO"
                else (self.PALETTE["text_muted"] if tag == "N/A" else self.PALETTE["cyber_mint"])
            )
            t_surf = self.f_tiny.render(f"[{tag}]", True, t_col)
            self.screen.blit(t_surf, (row_rect.right - t_surf.get_width() - 8, y + 6))

    def _draw_sim_scoreboard(self, rect: pygame.Rect, game: BlackjackGame, brain: BaseBlackjackBrain) -> None:
        pygame.draw.rect(self.screen, self.PALETTE["card_bg"], rect, border_radius=10)
        pygame.draw.rect(self.screen, self.PALETTE["panel_border"], rect, 1, border_radius=10)

        self.screen.blit(
            self.f_bold.render("AMERICAN BLACKJACK SCOREBOARD & GTO EV ADVANTAGE:", True, self.PALETTE["gold"]),
            (rect.x + 12, rect.y + 7),
        )
        self._draw_button(
            "reset_stats",
            pygame.Rect(rect.right - 98, rect.y + 5, 86, 20),
            "CLEAR STATS",
            (40, 28, 38),
            self.PALETTE["panel_border"],
            font=self.f_tiny,
        )

        st = game.stats
        y = rect.y + 30
        edge_u = st.gevva_edge_over_challenger_units
        opp_tag = "GEMMA4" if game.is_gemma_vs_lumen else "OPP"
        line1 = (
            f"HANDS:{st.hands_played:4d} | LUMEN+G4:{st.gevva_net_units:+6.1f}u | "
            f"{opp_tag}:{st.challenger_net_units:+6.1f}u | EDGE:{edge_u:+5.1f}u"
        )
        self.screen.blit(self.f_bold.render(line1, True, self.PALETTE["text_white"]), (rect.x + 12, y))
        y += 22

        bar_w = rect.width - 24
        pygame.draw.rect(self.screen, (35, 25, 42), (rect.x + 12, y, bar_w, 12), border_radius=5)
        ratio = float(min(0.95, max(0.05, 0.5 + edge_u / max(20.0, st.hands_played * 0.25))))
        fill_w = int(bar_w * ratio)
        pygame.draw.rect(self.screen, self.PALETTE["cyber_mint"], (rect.x + 12, y, fill_w, 12), border_radius=5)
        mid_bar = rect.x + 12 + bar_w // 2
        pygame.draw.line(self.screen, self.PALETTE["text_white"], (mid_bar, y - 2), (mid_bar, y + 14), 2)
        y += 19

        if game.is_gemma_vs_lumen:
            line2 = (
                f"LUMEN GTO:{brain.gto_match_rate:5.1f}% vs GEMMA4(No-LUMEN) GTO:{brain.gemma_only_match_rate:5.1f}% | "
                f"Gemma4 Blunders:{st.challenger_ev_blunders:3d} | Surr:{st.gevva_surrenders:2d}"
            )
        else:
            line2 = (
                f"2x Won:{st.gevva_doubles_won:3d} | Splits:{st.gevva_splits_played:3d} | "
                f"Surrenders:{st.gevva_surrenders:3d} | Ins Vetoes:{st.gevva_insurance_declined:2d} | Opp Blunders:{st.challenger_ev_blunders:3d}"
            )
        self.screen.blit(self.f_tiny.render(line2, True, self.PALETTE["cyber_cyan"]), (rect.x + 12, y))

        hotkeys = "KEYS: [SPACE]Pause [ENTER]Step [S]Speed [T]+50 [O]Seat0 [M]Human [1-3]Tier1 [4-6]Rules"
        self.screen.blit(self.f_tiny.render(hotkeys, True, self.PALETTE["text_dim"]), (rect.x + 12, rect.bottom - 16))

    def _update_particles(self, dt: float) -> None:
        for p in self.particles[:]:
            p.life += dt
            if p.life >= p.max_life:
                self.particles.remove(p)
                continue
            p.vy += 320.0 * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            r = max(2, int(p.size * (1.0 - 0.5 * (p.life / p.max_life))))
            pygame.draw.circle(self.screen, p.color, (int(p.x), int(p.y)), r)
            pygame.draw.circle(self.screen, self.PALETTE["gold_dark"], (int(p.x), int(p.y)), r, 1)
