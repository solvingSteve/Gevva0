"""
American Blackjack Core Engine: Canonical 6-Deck Casino Table State Machine,
American Hole-Card Peek, Insurance / Even Money, Late Surrender, DAS/NDAS, S17/H17,
Challenger Heuristics, and High-Speed Duplicate-Deal Simulation Arena.
"""

from __future__ import annotations

import itertools
import random
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from brain import BaseBlackjackBrain
from gevva0.bridge import DecisionResult
from gto import BlackjackGTOEvaluation, get_blackjack_solver

SUITS = ("♠", "♥", "♦", "♣")
RANKS = (
    ("2", 2),
    ("3", 3),
    ("4", 4),
    ("5", 5),
    ("6", 6),
    ("7", 7),
    ("8", 8),
    ("9", 9),
    ("10", 10),
    ("J", 10),
    ("Q", 10),
    ("K", 10),
    ("A", 11),
)

HEURISTIC_PROFILES = [
    ("gemma_no_lumen", "GEMMA 4 26B (No LUMEN)"),
    ("never_bust", "Timid Tourist ('Never Bust >=12')"),
    ("mimic_dealer", "Dealer Mimic ('Hit <17, No 2x/Split')"),
    ("hunch_gambler", "Vegas Hunch ('Insurance, Split 10s')"),
    ("no_surrender_basic", "Casual Basic ('No Surrender / Soft 2x')"),
]


@dataclass
class AmericanBlackjackRules:
    """Canonical American Blackjack casino table rules (defaults match `American_Blackjack` cartridge)."""
    num_decks: int = 6
    dealer_hits_soft_17: bool = False  # False = S17 (default), True = H17
    double_after_split: bool = True    # True = DAS (default), False = NDAS
    late_surrender: bool = True        # True = Late Surrender allowed on initial 2-card hand
    dealer_peeks: bool = True          # American Hole Card Peek on 10 / Ace
    offer_insurance: bool = True       # Offer Insurance / Even Money when dealer upcard is Ace
    max_splits: int = 3                # Up to 4 hands total (standard American casino)
    resplit_aces: bool = False         # Split Aces receive 1 card each and stand immediately
    blackjack_payout: float = 1.5      # Natural 2-card Blackjack pays 3:2

    @property
    def summary_tag(self) -> str:
        s17 = "H17" if self.dealer_hits_soft_17 else "S17"
        das = "DAS" if self.double_after_split else "NDAS"
        ls = "LS" if self.late_surrender else "No-LS"
        return f"{self.num_decks}D · {s17} · {das} · {ls} · Peek · 3:2"


@dataclass(frozen=True)
class Card:
    rank: str
    suit: str
    value: int  # 2..10, or 11 for Ace

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"


@dataclass
class Hand:
    cards: List[Card] = field(default_factory=list)
    bet: float = 25.0
    doubled: bool = False
    is_split_hand: bool = False
    is_split_aces: bool = False
    surrendered: bool = False
    stood: bool = False
    outcome: str = ""  # "WIN", "BLACKJACK", "EVEN_MONEY", "LOSE", "BUST", "PUSH", "SURRENDER"
    net_units: float = 0.0

    @property
    def total_and_soft(self) -> Tuple[int, bool]:
        total = sum(c.value for c in self.cards)
        aces = sum(1 for c in self.cards if c.value == 11)
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        return total, (aces > 0 and total <= 21)

    @property
    def total(self) -> int:
        return self.total_and_soft[0]

    @property
    def is_soft(self) -> bool:
        return self.total_and_soft[1]

    @property
    def is_blackjack(self) -> bool:
        # Natural Blackjack only on initial unsplit 2-card 21 (post-split 21 pays 1:1)
        return len(self.cards) == 2 and not self.is_split_hand and self.total == 21

    @property
    def is_busted(self) -> bool:
        return self.total > 21

    @property
    def is_pair(self) -> bool:
        return len(self.cards) == 2 and self.cards[0].value == self.cards[1].value

    @property
    def pair_rank(self) -> int:
        return self.cards[0].value if self.is_pair else 0

    def can_double_under(self, das: bool = True) -> bool:
        if len(self.cards) != 2 or self.doubled or self.surrendered or self.is_split_aces:
            return False
        if self.is_split_hand and not das:
            return False
        return True

    def can_surrender_under(self, late_surrender: bool = True) -> bool:
        return (
            late_surrender
            and len(self.cards) == 2
            and not self.is_split_hand
            and not self.doubled
            and not self.surrendered
        )

    @property
    def can_double(self) -> bool:
        return self.can_double_under(das=True)

    @property
    def done(self) -> bool:
        return self.stood or self.doubled or self.surrendered or self.total >= 21

    def format_cards(self) -> str:
        return " ".join(str(c) for c in self.cards)

    def card_ranks(self) -> List[str]:
        return [c.rank for c in self.cards]


@dataclass
class ActionEvent:
    actor: str  # "PLAYER 1", "GEVVA-T1", "DEALER"
    action: str  # "HIT", "STAND", "DOUBLE", "SPLIT", "SURRENDER", "INSURANCE", "BUST"
    hand_desc: str
    gto_optimal: str
    ev_best: float
    latency_ms: float = 0.0
    note: str = ""


@dataclass
class BlackjackStats:
    hands_played: int = 0
    challenger_bankroll: float = 1000.0
    gevva_bankroll: float = 1000.0
    challenger_net_units: float = 0.0
    gevva_net_units: float = 0.0
    challenger_wins: int = 0
    gevva_wins: int = 0
    challenger_pushes: int = 0
    gevva_pushes: int = 0
    challenger_losses: int = 0
    gevva_losses: int = 0
    gevva_doubles_won: int = 0
    gevva_splits_played: int = 0
    gevva_surrenders: int = 0
    gevva_insurance_declined: int = 0
    challenger_insurance_taken: int = 0
    challenger_ev_blunders: int = 0
    gevva_rounds_ahead: int = 0

    @property
    def gevva_edge_over_challenger_units(self) -> float:
        return self.gevva_net_units - self.challenger_net_units

    @property
    def gevva_win_or_push_rate(self) -> float:
        total = self.gevva_wins + self.gevva_pushes + self.gevva_losses
        if total == 0:
            return 0.0
        return ((self.gevva_wins + self.gevva_pushes) / total) * 100.0

    def reset(self) -> None:
        self.hands_played = 0
        self.challenger_bankroll = 1000.0
        self.gevva_bankroll = 1000.0
        self.challenger_net_units = 0.0
        self.gevva_net_units = 0.0
        self.challenger_wins = 0
        self.gevva_wins = 0
        self.challenger_pushes = 0
        self.gevva_pushes = 0
        self.challenger_losses = 0
        self.gevva_losses = 0
        self.gevva_doubles_won = 0
        self.gevva_splits_played = 0
        self.gevva_surrenders = 0
        self.gevva_insurance_declined = 0
        self.challenger_insurance_taken = 0
        self.challenger_ev_blunders = 0
        self.gevva_rounds_ahead = 0


class BlackjackGame:
    """Canonical American Blackjack 6-Deck State Machine with Duplicate-Deal Seat Comparison."""

    BASE_BET = 25.0
    _GAME_ID_COUNTER = itertools.count(1)

    def __init__(
        self,
        seed: int | None = None,
        rules: AmericanBlackjackRules | None = None,
    ) -> None:
        self.game_id: int = next(self._GAME_ID_COUNTER)
        self.round_id: int = 0
        self.rng = random.Random(seed)
        self.rules = rules or AmericanBlackjackRules()
        self.solver = get_blackjack_solver()
        self.stats = BlackjackStats()

        # Mode configuration
        self.sim_mode: bool = True   # True = Seat 0 AI (default: Gemma 4 No LUMEN) vs Seat 1 Gevva0 LUMEN; False = Human Seat 0
        self.sim_speed: int = 1      # 1 = Animated, 2 = Fast, 3 = Turbo
        self.heuristic_idx: int = 0  # Default 0 = "gemma_no_lumen" (Gemma 4 26B without LUMEN)
        self.paused: bool = False

        # 6-Deck Shoe
        self.shoe: List[Card] = []
        self._build_and_shuffle_shoe()

        # Per-round duplicate draw stream so Seat 0 and Seat 1 face identical cards
        self._round_shared_draws: List[Card] = []
        self._seat_draw_cursor: List[int] = [0, 0]

        # Seat 0 (Human / Challenger Bot), Seat 1 (Gevva0 Tier 1), and Dealer
        self.challenger_hands: List[Hand] = [Hand()]
        self.challenger_active_idx: int = 0
        self.gevva_hands: List[Hand] = [Hand()]
        self.gevva_active_idx: int = 0
        self.dealer_hand: Hand = Hand()
        self.dealer_hole_revealed: bool = False
        self.dealer_peeked_no_bj: bool = False

        # Insurance / Even Money round state (when Dealer upcard is Ace)
        self.challenger_took_insurance: bool = False
        self.gevva_took_insurance: bool = False
        self._insurance_resolved: bool = False

        # Phase: "INSURANCE_TURN" -> "CHALLENGER_TURN" -> "GEVVA_TURN" -> "ROUND_OVER"
        self.phase: str = "CHALLENGER_TURN"
        self.ai_think_timer: float = 0.0
        self.card_anim_timer: float = 0.0
        self.banner_text: str = ""
        self.banner_color: Tuple[int, int, int] = (255, 210, 45)
        self.banner_timer: float = 0.0

        self.events: deque[ActionEvent] = deque(maxlen=16)
        self.last_human_blunder: Optional[str] = None

        self.deal_new_round(animate=False)

    def _build_and_shuffle_shoe(self) -> None:
        self.shoe = [
            Card(rank=r_str, suit=s, value=r_val)
            for _ in range(self.rules.num_decks)
            for s in SUITS
            for r_str, r_val in RANKS
        ]
        self.rng.shuffle(self.shoe)

    def _pop_shoe_card(self) -> Card:
        if len(self.shoe) < 52:
            self._build_and_shuffle_shoe()
        return self.shoe.pop()

    @property
    def decks_remaining(self) -> float:
        return max(0.5, len(self.shoe) / 52.0)

    @property
    def is_gemma_vs_lumen(self) -> bool:
        return self.sim_mode and HEURISTIC_PROFILES[self.heuristic_idx][0] == "gemma_no_lumen"

    @property
    def challenger_name(self) -> str:
        if not self.sim_mode:
            return "YOU (Seat 1)"
        return HEURISTIC_PROFILES[self.heuristic_idx][1]

    def cycle_heuristic(self) -> None:
        self.heuristic_idx = (self.heuristic_idx + 1) % len(HEURISTIC_PROFILES)

    @property
    def active_challenger_hand(self) -> Hand:
        idx = min(self.challenger_active_idx, len(self.challenger_hands) - 1)
        return self.challenger_hands[idx]

    @property
    def active_gevva_hand(self) -> Hand:
        idx = min(self.gevva_active_idx, len(self.gevva_hands) - 1)
        return self.gevva_hands[idx]

    @property
    def dealer_upcard_value(self) -> int:
        return self.dealer_hand.cards[0].value if self.dealer_hand.cards else 10

    @property
    def dealer_upcard_rank(self) -> str:
        return self.dealer_hand.cards[0].rank if self.dealer_hand.cards else "10"

    def can_split_hand(self, hands_list: List[Hand], hand: Hand) -> bool:
        if not hand.is_pair or hand.surrendered or hand.doubled:
            return False
        if len(hands_list) >= (self.rules.max_splits + 1):
            return False
        if hand.is_split_aces and not self.rules.resplit_aces:
            return False
        return True

    def can_double_hand(self, hand: Hand) -> bool:
        return hand.can_double_under(das=self.rules.double_after_split)

    def can_surrender_hand(self, hand: Hand) -> bool:
        return hand.can_surrender_under(late_surrender=self.rules.late_surrender)

    def current_active_gto(self) -> BlackjackGTOEvaluation:
        """Returns exact American Blackjack GTO evaluation for whichever seat is currently acting."""
        if self.phase == "CHALLENGER_TURN":
            h = self.active_challenger_hand
            can_sp = self.can_split_hand(self.challenger_hands, h)
        else:
            h = self.active_gevva_hand
            can_sp = self.can_split_hand(self.gevva_hands, h)
        return self.solver.evaluate_hand(
            player_total=h.total,
            is_soft=h.is_soft,
            is_pair=h.is_pair,
            pair_rank=h.pair_rank,
            dealer_upcard=self.dealer_upcard_value,
            can_double=self.can_double_hand(h),
            can_split=can_sp,
            can_surrender=self.can_surrender_hand(h),
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=h.is_split_hand,
            num_cards=len(h.cards),
        )

    def deal_new_round(self, animate: bool = True) -> None:
        """Deals a fresh American Blackjack round with American Peek & optional Insurance offer."""
        self.round_id += 1
        if len(self.shoe) < 65:
            self._build_and_shuffle_shoe()

        c1 = self._pop_shoe_card()
        c2 = self._pop_shoe_card()
        d_up = self._pop_shoe_card()
        d_hole = self._pop_shoe_card()

        self._round_shared_draws = []
        self._seat_draw_cursor = [0, 0]

        self.challenger_hands = [Hand(cards=[c1, c2], bet=self.BASE_BET)]
        self.challenger_active_idx = 0
        self.gevva_hands = [Hand(cards=[c1, c2], bet=self.BASE_BET)]
        self.gevva_active_idx = 0
        self.dealer_hand = Hand(cards=[d_up, d_hole], bet=0.0)
        self.dealer_hole_revealed = False
        self.dealer_peeked_no_bj = False
        self.challenger_took_insurance = False
        self.gevva_took_insurance = False
        self._insurance_resolved = False
        self.last_human_blunder = None

        if animate:
            self.card_anim_timer = 0.22

        # American Blackjack: When Dealer upcard is Ace, offer Insurance / Even Money BEFORE Dealer Peek
        if d_up.value == 11 and self.rules.offer_insurance:
            self.phase = "INSURANCE_TURN"
            self.ai_think_timer = 0.20 if animate else 0.0
            if animate:
                kind = "EVEN MONEY" if self.challenger_hands[0].is_blackjack else "INSURANCE"
                self.banner_text = f"DEALER SHOWS ACE — {kind} OFFERED BEFORE PEEK"
                self.banner_color = (255, 165, 35)
                self.banner_timer = 1.2
            return

        self._perform_american_peek_and_start(animate=animate)

    def _perform_american_peek_and_start(self, animate: bool = True) -> None:
        """Execute American Hole-Card Peek on Ace or 10-value upcard before player decisions."""
        up_val = self.dealer_upcard_value
        if self.rules.dealer_peeks and up_val in (10, 11):
            if self.dealer_hand.is_blackjack:
                self._reveal_and_settle_round(animate=animate)
                return
            self.dealer_peeked_no_bj = True

        # Player natural Blackjack settles immediately (3:2, or 1:1 if Even Money taken)
        if self.challenger_hands[0].is_blackjack:
            self._reveal_and_settle_round(animate=animate)
            return

        self.phase = "CHALLENGER_TURN"
        self.ai_think_timer = 0.22 if animate else 0.0

    def resolve_insurance_turn(
        self,
        challenger_take: bool | None,
        brain: BaseBlackjackBrain,
        animate: bool = True,
        use_turbo_cache: bool = False,
    ) -> Optional[DecisionResult]:
        """Resolve Insurance / Even Money offers for both seats, then run American Dealer Peek."""
        if self.phase != "INSURANCE_TURN":
            return None

        h0 = self.challenger_hands[0]
        kind = "EVEN MONEY" if h0.is_blackjack else "INSURANCE"

        # If Seat 0 is Gemma 4 (No LUMEN) and caller didn't force a choice, let raw Gemma 4 decide
        if challenger_take is None and self.is_gemma_vs_lumen:
            c_ins_sit = brain.build_situation(
                player_total=h0.total,
                is_soft=h0.is_soft,
                is_pair=h0.is_pair,
                pair_rank=h0.pair_rank,
                dealer_upcard=11,
                can_double=self.can_double_hand(h0),
                can_split=self.can_split_hand(self.challenger_hands, h0),
                can_surrender=self.can_surrender_hand(h0),
                h17=self.rules.dealer_hits_soft_17,
                das=self.rules.double_after_split,
                is_split_hand=False,
                num_cards=len(h0.cards),
                cards_ranks=h0.card_ranks(),
                dealer_rank=self.dealer_upcard_rank,
                cards_str=h0.format_cards(),
                insurance_question=True,
                is_natural_bj=h0.is_blackjack,
                round_id=self.round_id,
                game_id=self.game_id,
                is_gemma_head_to_head=self.is_gemma_vs_lumen,
            )
            c_res = brain.decide_gemma_only(c_ins_sit, use_turbo_cache=use_turbo_cache)
            c_act = brain.resolve_legal_action(c_ins_sit, c_res)
            self.challenger_took_insurance = (c_act == "TAKE_INSURANCE")
            self.events.append(
                ActionEvent(
                    actor="GEMMA-4",
                    action="INSURANCE",
                    hand_desc=h0.format_cards(),
                    gto_optimal="DECLINE_INSURANCE",
                    ev_best=0.0,
                    latency_ms=c_res.latency_ms,
                    note=f"{'Took' if self.challenger_took_insurance else 'Declined'} {kind} (No LUMEN)",
                )
            )
        else:
            self.challenger_took_insurance = bool(challenger_take)

        if self.challenger_took_insurance:
            self.stats.challenger_insurance_taken += 1
            self.stats.challenger_ev_blunders += 1
            who = "Gemma 4 (No LUMEN)" if self.is_gemma_vs_lumen else ("You" if not self.sim_mode else self.challenger_name)
            self.last_human_blunder = (
                f"{who} took {kind} vs Dealer A (P10 Veto: -7.69% EV in Basic Strategy!)"
            )

        # Gevva0 evaluates Insurance / Even Money through Tier 1 LUMEN + American_Blackjack Cartridge (P10)
        hg = self.gevva_hands[0]
        ins_sit = brain.build_situation(
            player_total=hg.total,
            is_soft=hg.is_soft,
            is_pair=hg.is_pair,
            pair_rank=hg.pair_rank,
            dealer_upcard=11,
            can_double=self.can_double_hand(hg),
            can_split=self.can_split_hand(self.gevva_hands, hg),
            can_surrender=self.can_surrender_hand(hg),
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=False,
            num_cards=len(hg.cards),
            cards_ranks=hg.card_ranks(),
            dealer_rank=self.dealer_upcard_rank,
            cards_str=hg.format_cards(),
            insurance_question=True,
            is_natural_bj=hg.is_blackjack,
            round_id=self.round_id,
            game_id=self.game_id,
            is_gemma_head_to_head=self.is_gemma_vs_lumen,
        )
        res = brain.decide(ins_sit, use_turbo_cache=use_turbo_cache)
        g_act = brain.resolve_legal_action(ins_sit, res)
        self.gevva_took_insurance = (g_act == "TAKE_INSURANCE")
        if not self.gevva_took_insurance:
            self.stats.gevva_insurance_declined += 1

        self.events.append(
            ActionEvent(
                actor="GEVVA-T1",
                action="INSURANCE",
                hand_desc=hg.format_cards(),
                gto_optimal="DECLINE_INSURANCE",
                ev_best=0.0,
                latency_ms=res.latency_ms,
                note=f"{'Declined' if not self.gevva_took_insurance else 'Took'} {kind} (P10 Veto)",
            )
        )
        self._insurance_resolved = True
        self._perform_american_peek_and_start(animate=animate)
        return res

    def _draw_for_seat(self, seat: int) -> Card:
        idx = self._seat_draw_cursor[seat]
        self._seat_draw_cursor[seat] += 1
        if idx < len(self._round_shared_draws):
            return self._round_shared_draws[idx]
        c = self._pop_shoe_card()
        self._round_shared_draws.append(c)
        return c

    # ------------------------------------------------------------------
    # SEAT 0 (HUMAN / CHALLENGER BOT) ACTIONS
    # ------------------------------------------------------------------
    def execute_challenger_action(self, action: str, animate: bool = True) -> None:
        if self.phase != "CHALLENGER_TURN":
            return
        h = self.active_challenger_hand
        can_sp = self.can_split_hand(self.challenger_hands, h)
        can_dbl = self.can_double_hand(h)
        can_sur = self.can_surrender_hand(h)
        gto = self.solver.evaluate_hand(
            player_total=h.total,
            is_soft=h.is_soft,
            is_pair=h.is_pair,
            pair_rank=h.pair_rank,
            dealer_upcard=self.dealer_upcard_value,
            can_double=can_dbl,
            can_split=can_sp,
            can_surrender=can_sur,
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=h.is_split_hand,
            num_cards=len(h.cards),
        )

        # Normalize illegal requests safely
        if action == "SPLIT" and not can_sp:
            action = "HIT" if gto.ev_hit >= gto.ev_stand else "STAND"
        if action == "DOUBLE" and not can_dbl:
            action = "STAND" if (h.is_soft and h.total >= 18) else "HIT"
        if action == "SURRENDER" and not can_sur:
            action = "HIT"

        if action != gto.optimal_action:
            self.stats.challenger_ev_blunders += 1
            who = "Gemma 4 (No LUMEN)" if self.is_gemma_vs_lumen else ("You" if not self.sim_mode else self.challenger_name)
            self.last_human_blunder = (
                f"{who} chose {action} on {h.format_cards()} vs {self.dealer_upcard_rank} "
                f"(American BJ GTO [{gto.strategy_code}]: {gto.optimal_action})"
            )

        self._apply_action_to_seat(
            seat=0,
            hands_list=self.challenger_hands,
            active_idx_attr="challenger_active_idx",
            action=action,
            gto=gto,
            latency_ms=0.0,
            animate=animate,
        )
        self._advance_turn_pointer(animate=animate)

    def step_challenger_gemma(
        self,
        brain: BaseBlackjackBrain,
        animate: bool = True,
        use_turbo_cache: bool = False,
    ) -> Optional[DecisionResult]:
        """Seat 0 Baseline: Gemma 4 26B fast_path WITHOUT LUMEN or American_Blackjack Cartridge."""
        if self.phase != "CHALLENGER_TURN":
            return None
        h = self.active_challenger_hand
        if h.done:
            self._advance_turn_pointer(animate=animate)
            return None

        can_sp = self.can_split_hand(self.challenger_hands, h)
        can_dbl = self.can_double_hand(h)
        can_sur = self.can_surrender_hand(h)
        sit = brain.build_situation(
            player_total=h.total,
            is_soft=h.is_soft,
            is_pair=h.is_pair,
            pair_rank=h.pair_rank,
            dealer_upcard=self.dealer_upcard_value,
            can_double=can_dbl,
            can_split=can_sp,
            can_surrender=can_sur,
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=h.is_split_hand,
            num_cards=len(h.cards),
            cards_ranks=h.card_ranks(),
            dealer_rank=self.dealer_upcard_rank,
            cards_str=h.format_cards(),
            round_id=self.round_id,
            game_id=self.game_id,
            is_gemma_head_to_head=self.is_gemma_vs_lumen,
        )
        res = brain.decide_gemma_only(sit, use_turbo_cache=use_turbo_cache)
        action = brain.resolve_legal_action(sit, res)

        if action != sit.gto.optimal_action:
            self.stats.challenger_ev_blunders += 1
            self.last_human_blunder = (
                f"Gemma 4 (No LUMEN) chose {action} on {h.format_cards()} vs {self.dealer_upcard_rank} "
                f"(GTO [{sit.gto.strategy_code}]: {sit.gto.optimal_action})"
            )

        self._apply_action_to_seat(
            seat=0,
            hands_list=self.challenger_hands,
            active_idx_attr="challenger_active_idx",
            action=action,
            gto=sit.gto,
            latency_ms=res.latency_ms,
            animate=animate,
            actor_override="GEMMA-4",
        )
        self._advance_turn_pointer(animate=animate)
        return res

    # ------------------------------------------------------------------
    # SEAT 1 (GEVVA0 TIER 1: LUMEN + American_Blackjack + GEMMA 4)
    # ------------------------------------------------------------------
    def step_gevva_decision(
        self,
        brain: BaseBlackjackBrain,
        animate: bool = True,
        use_turbo_cache: bool = False,
    ) -> Optional[DecisionResult]:
        if self.phase != "GEVVA_TURN":
            return None
        h = self.active_gevva_hand
        if h.done:
            self._advance_turn_pointer(animate=animate)
            return None

        can_sp = self.can_split_hand(self.gevva_hands, h)
        can_dbl = self.can_double_hand(h)
        can_sur = self.can_surrender_hand(h)
        sit = brain.build_situation(
            player_total=h.total,
            is_soft=h.is_soft,
            is_pair=h.is_pair,
            pair_rank=h.pair_rank,
            dealer_upcard=self.dealer_upcard_value,
            can_double=can_dbl,
            can_split=can_sp,
            can_surrender=can_sur,
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=h.is_split_hand,
            num_cards=len(h.cards),
            cards_ranks=h.card_ranks(),
            dealer_rank=self.dealer_upcard_rank,
            cards_str=h.format_cards(),
            round_id=self.round_id,
            game_id=self.game_id,
            is_gemma_head_to_head=self.is_gemma_vs_lumen,
        )
        res = brain.decide(sit, use_turbo_cache=use_turbo_cache)
        action = brain.resolve_legal_action(sit, res)

        self._apply_action_to_seat(
            seat=1,
            hands_list=self.gevva_hands,
            active_idx_attr="gevva_active_idx",
            action=action,
            gto=sit.gto,
            latency_ms=res.latency_ms,
            animate=animate,
        )
        self._advance_turn_pointer(animate=animate)
        return res

    def _apply_action_to_seat(
        self,
        seat: int,
        hands_list: List[Hand],
        active_idx_attr: str,
        action: str,
        gto: BlackjackGTOEvaluation,
        latency_ms: float,
        animate: bool,
        actor_override: Optional[str] = None,
    ) -> None:
        idx = getattr(self, active_idx_attr)
        h = hands_list[idx]
        actor = actor_override or ("GEVVA-T1" if seat == 1 else ("GEMMA-4" if self.is_gemma_vs_lumen else "SEAT 1"))
        desc_before = f"{'Soft' if h.is_soft else 'Hard'} {h.total} ({h.format_cards()})"

        if action == "STAND":
            h.stood = True
            self.events.append(
                ActionEvent(
                    actor=actor,
                    action="STAND",
                    hand_desc=desc_before,
                    gto_optimal=gto.optimal_action,
                    ev_best=gto.best_ev,
                    latency_ms=latency_ms,
                    note=f"Stood on {h.total} vs Dealer {self.dealer_upcard_rank}",
                )
            )
        elif action == "HIT":
            c = self._draw_for_seat(seat)
            h.cards.append(c)
            if animate:
                self.card_anim_timer = 0.18
            act_tag = "BUST" if h.is_busted else "HIT"
            self.events.append(
                ActionEvent(
                    actor=actor,
                    action=act_tag,
                    hand_desc=desc_before,
                    gto_optimal=gto.optimal_action,
                    ev_best=gto.best_ev,
                    latency_ms=latency_ms,
                    note=f"Hit +{c} -> {h.total}" + (" (BUST!)" if h.is_busted else ""),
                )
            )
        elif action == "DOUBLE":
            c = self._draw_for_seat(seat)
            h.cards.append(c)
            h.bet *= 2.0
            h.doubled = True
            h.stood = True
            if animate:
                self.card_anim_timer = 0.22
                self.banner_text = f"{actor} DOUBLES DOWN (2x) -> {h.total}!"
                self.banner_color = (255, 210, 45)
                self.banner_timer = 0.75
            self.events.append(
                ActionEvent(
                    actor=actor,
                    action="DOUBLE",
                    hand_desc=desc_before,
                    gto_optimal=gto.optimal_action,
                    ev_best=gto.best_ev,
                    latency_ms=latency_ms,
                    note=f"Doubled 2x +{c} -> {h.total}",
                )
            )
        elif action == "SURRENDER":
            h.surrendered = True
            h.stood = True
            if seat == 1:
                self.stats.gevva_surrenders += 1
            if animate:
                self.banner_text = f"{actor} LATE SURRENDER (-0.5u EV SALVAGE)"
                self.banner_color = (255, 145, 95)
                self.banner_timer = 0.75
            self.events.append(
                ActionEvent(
                    actor=actor,
                    action="SURRENDER",
                    hand_desc=desc_before,
                    gto_optimal=gto.optimal_action,
                    ev_best=gto.best_ev,
                    latency_ms=latency_ms,
                    note=f"Late Surrender on {h.total} vs {self.dealer_upcard_rank} (-0.5u)",
                )
            )
        elif action == "SPLIT":
            c_left = h.cards[0]
            c_right = h.cards[1]
            draw1 = self._draw_for_seat(seat)
            draw2 = self._draw_for_seat(seat)
            is_aces = (c_left.value == 11)
            h1 = Hand(cards=[c_left, draw1], bet=h.bet, is_split_hand=True, is_split_aces=is_aces)
            h2 = Hand(cards=[c_right, draw2], bet=h.bet, is_split_hand=True, is_split_aces=is_aces)
            # American Blackjack: Split Aces receive 1 card per Ace and stand immediately
            if is_aces:
                h1.stood = True
                h2.stood = True
            hands_list[idx] = h1
            hands_list.insert(idx + 1, h2)
            if seat == 1:
                self.stats.gevva_splits_played += 1
            if animate:
                self.card_anim_timer = 0.24
                self.banner_text = f"{actor} SPLITS {c_left.rank}s!"
                self.banner_color = (175, 115, 255)
                self.banner_timer = 0.75
            self.events.append(
                ActionEvent(
                    actor=actor,
                    action="SPLIT",
                    hand_desc=desc_before,
                    gto_optimal=gto.optimal_action,
                    ev_best=gto.best_ev,
                    latency_ms=latency_ms,
                    note=f"Split {c_left.rank}s -> [{h1.total}] & [{h2.total}]",
                )
            )

    def _advance_turn_pointer(self, animate: bool = True) -> None:
        if self.phase == "CHALLENGER_TURN":
            while self.challenger_active_idx < len(self.challenger_hands) and self.active_challenger_hand.done:
                self.challenger_active_idx += 1
            if self.challenger_active_idx >= len(self.challenger_hands):
                self.challenger_active_idx = len(self.challenger_hands) - 1
                self.phase = "GEVVA_TURN"
                self.ai_think_timer = 0.22 if animate else 0.0
                while self.gevva_active_idx < len(self.gevva_hands) and self.active_gevva_hand.done:
                    self.gevva_active_idx += 1
                if self.gevva_active_idx >= len(self.gevva_hands):
                    self.gevva_active_idx = len(self.gevva_hands) - 1
                    self._reveal_and_settle_round(animate=animate)
        elif self.phase == "GEVVA_TURN":
            while self.gevva_active_idx < len(self.gevva_hands) and self.active_gevva_hand.done:
                self.gevva_active_idx += 1
            if self.gevva_active_idx >= len(self.gevva_hands):
                self.gevva_active_idx = len(self.gevva_hands) - 1
                self._reveal_and_settle_round(animate=animate)

    def _dealer_should_hit(self) -> bool:
        tot, soft = self.dealer_hand.total_and_soft
        if tot < 17:
            return True
        if tot == 17 and soft and self.rules.dealer_hits_soft_17:
            return True
        return False

    def _reveal_and_settle_round(self, animate: bool = True) -> None:
        self.dealer_hole_revealed = True

        # Dealer draws only if at least one non-busted, non-surrendered, non-natural-BJ hand is live
        any_live = any(
            (not h.is_busted) and (not h.is_blackjack) and (not h.surrendered)
            for h in (self.challenger_hands + self.gevva_hands)
        )
        if any_live and not self.dealer_hand.is_blackjack:
            while self._dealer_should_hit():
                self.dealer_hand.cards.append(self._pop_shoe_card())
        self.dealer_hand.stood = True

        c_units = self._settle_seat_hands(
            self.challenger_hands, is_gevva=False, took_insurance=self.challenger_took_insurance
        )
        g_units = self._settle_seat_hands(
            self.gevva_hands, is_gevva=True, took_insurance=self.gevva_took_insurance
        )

        self.stats.hands_played += 1
        self.stats.challenger_net_units = round(self.stats.challenger_net_units + c_units, 2)
        self.stats.gevva_net_units = round(self.stats.gevva_net_units + g_units, 2)
        self.stats.challenger_bankroll = round(self.stats.challenger_bankroll + c_units * self.BASE_BET, 2)
        self.stats.gevva_bankroll = round(self.stats.gevva_bankroll + g_units * self.BASE_BET, 2)
        if g_units >= c_units:
            self.stats.gevva_rounds_ahead += 1

        self.phase = "ROUND_OVER"
        self.ai_think_timer = 0.50 if animate else 0.0
        if animate:
            if g_units > c_units:
                self.banner_text = f"GEVVA-T1 GAINS +{g_units - c_units:.2f}u EDGE ON THIS HAND!"
                self.banner_color = (50, 245, 165)
            elif g_units > 0:
                self.banner_text = f"GEVVA-T1 WINS +{g_units:.2f}u (DEALER {self.dealer_hand.total})"
                self.banner_color = (0, 235, 255)
            elif self.dealer_hand.is_busted:
                self.banner_text = f"DEALER BUSTS ({self.dealer_hand.total})!"
                self.banner_color = (255, 210, 45)
            elif self.dealer_hand.is_blackjack:
                self.banner_text = "DEALER NATURAL BLACKJACK (AMERICAN PEEK)"
                self.banner_color = (255, 75, 110)
            else:
                self.banner_text = f"DEALER HAS {self.dealer_hand.total}"
                self.banner_color = (255, 145, 185)
            self.banner_timer = 1.1

    def _settle_seat_hands(self, hands: List[Hand], is_gevva: bool, took_insurance: bool = False) -> float:
        d_tot = self.dealer_hand.total
        d_bj = self.dealer_hand.is_blackjack
        d_bust = self.dealer_hand.is_busted
        net_u = 0.0

        # Settle Insurance side bet (0.5u wager paying 2:1 if dealer has BJ)
        # Note: Even Money on Player Natural BJ pays flat +1.0u regardless of dealer hole card
        if took_insurance and len(hands) == 1 and hands[0].is_blackjack:
            h = hands[0]
            wager_u = h.bet / self.BASE_BET
            h.outcome = "EVEN_MONEY"
            h.net_units = wager_u  # Guaranteed 1:1 instead of 3:2/Push
            if is_gevva:
                self.stats.gevva_wins += 1
            else:
                self.stats.challenger_wins += 1
            return h.net_units

        ins_net = 0.0
        if took_insurance:
            ins_net = 1.0 if d_bj else -0.5  # 0.5u insurance bet pays 2:1 (+1.0u) on dealer BJ, else -0.5u

        for h in hands:
            wager_u = h.bet / self.BASE_BET
            if h.surrendered:
                h.outcome = "SURRENDER"
                h.net_units = -0.5 * wager_u
            elif h.is_busted:
                h.outcome = "BUST"
                h.net_units = -wager_u
            elif d_bj:
                if h.is_blackjack:
                    h.outcome = "PUSH"
                    h.net_units = 0.0
                else:
                    h.outcome = "LOSE"
                    h.net_units = -wager_u
            elif h.is_blackjack:
                h.outcome = "BLACKJACK"
                h.net_units = self.rules.blackjack_payout * wager_u
            elif d_bust or h.total > d_tot:
                h.outcome = "WIN"
                h.net_units = wager_u
                if is_gevva and h.doubled:
                    self.stats.gevva_doubles_won += 1
            elif h.total < d_tot:
                h.outcome = "LOSE"
                h.net_units = -wager_u
            else:
                h.outcome = "PUSH"
                h.net_units = 0.0

            net_u += h.net_units
            if h.net_units > 0:
                if is_gevva:
                    self.stats.gevva_wins += 1
                else:
                    self.stats.challenger_wins += 1
            elif h.net_units < 0:
                if is_gevva:
                    self.stats.gevva_losses += 1
                else:
                    self.stats.challenger_losses += 1
            else:
                if is_gevva:
                    self.stats.gevva_pushes += 1
                else:
                    self.stats.challenger_pushes += 1

        return net_u + ins_net

    # ------------------------------------------------------------------
    # CHALLENGER HEURISTIC BOT FOR SIMULATION MODE
    # ------------------------------------------------------------------
    def decide_challenger_insurance(self) -> bool:
        prof_key = HEURISTIC_PROFILES[self.heuristic_idx][0]
        if prof_key == "hunch_gambler":
            # Vegas Hunch foolishly takes Insurance & Even Money (-7.69% EV trap!)
            return True
        if prof_key == "never_bust" and self.challenger_hands[0].is_blackjack:
            # Timid Tourist takes Even Money on Natural Blackjack
            return True
        return False

    def decide_challenger_heuristic(self) -> str:
        h = self.active_challenger_hand
        up = self.dealer_upcard_value
        can_dbl = self.can_double_hand(h)
        can_sp = self.can_split_hand(self.challenger_hands, h)
        prof_key = HEURISTIC_PROFILES[self.heuristic_idx][0]

        if prof_key == "never_bust":
            # Timid Tourist: stands on any Hard 12+, never surrenders, never splits, rarely doubles
            if can_dbl and not h.is_soft and h.total == 11 and up <= 6:
                return "DOUBLE"
            if not h.is_soft and h.total >= 12:
                return "STAND"
            if h.is_soft and h.total >= 18:
                return "STAND"
            return "HIT"

        if prof_key == "mimic_dealer":
            # Dealer Mimic: hits until 17, stands on 17+; never doubles, splits, or surrenders
            return "STAND" if h.total >= 17 else "HIT"

        if prof_key == "hunch_gambler":
            # Vegas Hunch: splits 10s/5s, stands on 15/16 vs 10 instead of Late Surrender, stands Soft 18 vs 10
            if can_sp and h.pair_rank in (5, 10) and up <= 6:
                return "SPLIT"
            if h.total >= 15 and up >= 7:
                return "STAND"
            if not h.is_soft and h.total in (13, 14) and up in (2, 3, 4):
                return "HIT"
            if can_dbl and not h.is_soft and h.total == 11 and up <= 6:
                return "DOUBLE"
            return "STAND" if h.total >= 16 else "HIT"

        # no_surrender_basic: skips Late Surrender, misses soft doubles & Hard 9 doubles, stands Soft 18 vs 9-A
        if h.is_soft:
            return "STAND" if h.total >= 18 else "HIT"
        if can_dbl and h.total == 9:
            return "HIT"
        gto_basic = self.solver.evaluate_hand(
            player_total=h.total,
            is_soft=h.is_soft,
            is_pair=h.is_pair,
            pair_rank=h.pair_rank,
            dealer_upcard=up,
            can_double=can_dbl,
            can_split=can_sp,
            can_surrender=False,  # Misses all Late Surrender EV spots
            h17=self.rules.dealer_hits_soft_17,
            das=self.rules.double_after_split,
            is_split_hand=h.is_split_hand,
            num_cards=len(h.cards),
        )
        return gto_basic.optimal_action

    def step_simulation(
        self,
        brain: BaseBlackjackBrain,
        animate: bool = True,
        use_turbo_cache: bool = False,
    ) -> Optional[DecisionResult]:
        """Advances one step in either Interactive Play or High-Speed Simulation Mode."""
        if self.phase == "ROUND_OVER":
            self.deal_new_round(animate=animate)
            return None

        if self.phase == "INSURANCE_TURN":
            if not self.sim_mode:
                return None
            take_ins: bool | None = None if self.is_gemma_vs_lumen else self.decide_challenger_insurance()
            return self.resolve_insurance_turn(take_ins, brain, animate=animate, use_turbo_cache=use_turbo_cache)

        if self.phase == "CHALLENGER_TURN":
            if not self.sim_mode:
                return None
            if self.is_gemma_vs_lumen:
                return self.step_challenger_gemma(brain, animate=animate, use_turbo_cache=use_turbo_cache)
            act = self.decide_challenger_heuristic()
            self.execute_challenger_action(act, animate=animate)
            return None

        if self.phase == "GEVVA_TURN":
            return self.step_gevva_decision(brain, animate=animate, use_turbo_cache=use_turbo_cache)

        return None

    def run_turbo_hands(
        self,
        brain: BaseBlackjackBrain,
        num_hands: int = 50,
        use_turbo_cache: bool = True,
    ) -> None:
        """Simulates `num_hands` complete American Blackjack rounds at high speed."""
        was_sim = self.sim_mode
        self.sim_mode = True
        try:
            for _ in range(num_hands):
                if self.phase == "ROUND_OVER":
                    self.deal_new_round(animate=False)
                steps = 0
                while self.phase != "ROUND_OVER" and steps < 40:
                    self.step_simulation(brain, animate=False, use_turbo_cache=use_turbo_cache)
                    steps += 1
        finally:
            self.sim_mode = was_sim
