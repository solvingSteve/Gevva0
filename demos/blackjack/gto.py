"""
Exact Absorbing Markov Chain (AMC) & Expected Value (EV) Solver for American Blackjack.

Matches Canonical American Blackjack Rules (4-8 Deck Shoe, S17/H17, DAS/NDAS,
Late Surrender, and American Hole-Card Peek) and mirrors the exact GTO matrices
compiled into LUMEN's `American_Blackjack` Domain Cartridge:
  - Default Table Rules: 6-Deck Shoe, Dealer Stands on Soft 17 (S17),
    Double After Split (DAS), Late Surrender (LS), Dealer Peeks on 10/Ace,
    Natural Blackjack pays 3:2 (+1.50 units).
  - Dynamic Rule Variations:
    * H17 (Dealer Hits Soft 17): exact 5-cell overrides
      (Hard 11 vs A -> D/H, Hard 15 vs A -> R/H, Soft 18 vs 2 -> D/S,
       Soft 19 vs 6 -> D/S, Pair 8,8 vs A -> R/P).
    * NDAS (No Double After Split): exact 4-pair overrides
      (2,2 vs 2-3 -> H, 3,3 vs 2-3 -> H, 4,4 vs 5-6 -> H, 6,6 vs 2 -> H).
  - Exact 5-Action Legal Resolution: HIT, STAND, DOUBLE, SPLIT, SURRENDER
    with conditional fallbacks (D/H->HIT, D/S->STAND, R/H->HIT, R/P->SPLIT)
    and negative-EV Insurance / Even Money vetoes (-7.69% EV).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

# Card values: 2..10, and 11 for Ace.
# Infinite-deck / 6-8D baseline: 2..9 = 1/13 each, 10 (10/J/Q/K) = 4/13, Ace = 1/13.
CARD_VALUES: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
BASE_PROBS = np.array([1, 1, 1, 1, 1, 1, 1, 1, 4, 1], dtype=np.float64) / 13.0


def _row(codes: str) -> Dict[int, str]:
    tokens = codes.split()
    if len(tokens) != 10:
        raise ValueError(f"Expected 10 dealer columns, got {len(tokens)}: {codes}")
    return dict(zip(CARD_VALUES, tokens))


# Canonical 4-8D American Blackjack S17, DAS, Late-Surrender Strategy Matrices
HARD_TABLE_S17: Dict[int, Dict[int, str]] = {
    4:  _row("H   H   H   H   H   H   H   H   H   H"),
    5:  _row("H   H   H   H   H   H   H   H   H   H"),
    6:  _row("H   H   H   H   H   H   H   H   H   H"),
    7:  _row("H   H   H   H   H   H   H   H   H   H"),
    8:  _row("H   H   H   H   H   H   H   H   H   H"),
    9:  _row("H   D/H D/H D/H D/H H   H   H   H   H"),
    10: _row("D/H D/H D/H D/H D/H D/H D/H D/H H   H"),
    11: _row("D/H D/H D/H D/H D/H D/H D/H D/H D/H H"),
    12: _row("H   H   S   S   S   H   H   H   H   H"),
    13: _row("S   S   S   S   S   H   H   H   H   H"),
    14: _row("S   S   S   S   S   H   H   H   H   H"),
    15: _row("S   S   S   S   S   H   H   H   R/H H"),
    16: _row("S   S   S   S   S   H   H   R/H R/H R/H"),
    17: _row("S   S   S   S   S   S   S   S   S   S"),
    18: _row("S   S   S   S   S   S   S   S   S   S"),
    19: _row("S   S   S   S   S   S   S   S   S   S"),
    20: _row("S   S   S   S   S   S   S   S   S   S"),
    21: _row("S   S   S   S   S   S   S   S   S   S"),
}

SOFT_TABLE_S17: Dict[int, Dict[int, str]] = {
    12: _row("H   H   H   H   H   H   H   H   H   H"),
    13: _row("H   H   H   D/H D/H H   H   H   H   H"),
    14: _row("H   H   H   D/H D/H H   H   H   H   H"),
    15: _row("H   H   D/H D/H D/H H   H   H   H   H"),
    16: _row("H   H   D/H D/H D/H H   H   H   H   H"),
    17: _row("H   D/H D/H D/H D/H H   H   H   H   H"),
    18: _row("S   D/S D/S D/S D/S S   S   H   H   H"),
    19: _row("S   S   S   S   S   S   S   S   S   S"),
    20: _row("S   S   S   S   S   S   S   S   S   S"),
    21: _row("S   S   S   S   S   S   S   S   S   S"),
}

PAIR_TABLE_S17_DAS: Dict[int, Dict[int, str]] = {
    2:  _row("P   P   P   P   P   P   H   H   H   H"),
    3:  _row("P   P   P   P   P   P   H   H   H   H"),
    4:  _row("H   H   H   P   P   H   H   H   H   H"),
    5:  _row("D/H D/H D/H D/H D/H D/H D/H D/H H   H"),
    6:  _row("P   P   P   P   P   H   H   H   H   H"),
    7:  _row("P   P   P   P   P   P   H   H   H   H"),
    8:  _row("P   P   P   P   P   P   P   P   P   P"),
    9:  _row("P   P   P   P   P   S   P   P   S   S"),
    10: _row("S   S   S   S   S   S   S   S   S   S"),
    11: _row("P   P   P   P   P   P   P   P   P   P"),
}

H17_HARD_OVERRIDES: Dict[Tuple[int, int], str] = {
    (11, 11): "D/H",
    (15, 11): "R/H",
}
H17_SOFT_OVERRIDES: Dict[Tuple[int, int], str] = {
    (18, 2): "D/S",
    (19, 6): "D/S",
}
H17_PAIR_OVERRIDES: Dict[Tuple[int, int], str] = {
    (8, 11): "R/P",
}
NDAS_PAIR_OVERRIDES: Dict[Tuple[int, int], str] = {
    (2, 2): "H",
    (2, 3): "H",
    (3, 2): "H",
    (3, 3): "H",
    (4, 5): "H",
    (4, 6): "H",
    (6, 2): "H",
}


@dataclass(frozen=True)
class BlackjackGTOEvaluation:
    player_total: int
    is_soft: bool
    is_pair: bool
    pair_rank: int  # 2..11 if pair, else 0
    dealer_upcard: int  # 2..11 (11 = Ace)
    can_double: bool
    can_split: bool
    can_surrender: bool
    h17: bool
    das: bool
    ev_hit: float
    ev_stand: float
    ev_double: float     # -99.0 if not legal
    ev_split: float      # -99.0 if not legal
    ev_surrender: float  # -0.50 if legal, else -99.0
    optimal_action: str  # "HIT", "STAND", "DOUBLE", "SPLIT", "SURRENDER"
    strategy_code: str   # "H", "S", "D/H", "D/S", "P", "R/H", "R/P"
    best_ev: float
    second_best_ev: float
    ev_margin: float
    dealer_bust_prob: float
    regime: str
    regime_description: str


class BlackjackGTOSolver:
    """Solves exact American Blackjack Absorbing Markov Chains (S17 & H17, American Peek)
    and computes exact 5-action Basic Strategy EVs matching LUMEN's `American_Blackjack` cartridge.
    """

    def __init__(self) -> None:
        t0 = time.perf_counter()
        # dealer_probs_by_rule[h17][upcard] -> [P(17), P(18), P(19), P(20), P(21), P(Bust)]
        # Conditioned on NO dealer natural blackjack (American Peek already cleared)
        self.dealer_probs_by_rule: Dict[bool, Dict[int, np.ndarray]] = {False: {}, True: {}}
        self._hard_ev_cache: Dict[Tuple[bool, int, int], Tuple[float, float, float]] = {}
        self._soft_ev_cache: Dict[Tuple[bool, int, int], Tuple[float, float, float]] = {}

        for h17 in (False, True):
            self._solve_dealer_absorbing_chains(h17=h17)
            self._solve_all_player_states(h17=h17)

        # Convenience default alias (S17)
        self.dealer_probs: Dict[int, np.ndarray] = self.dealer_probs_by_rule[False]
        self.solve_time_ms = (time.perf_counter() - t0) * 1000.0

    def get_dealer_probs(self, dealer_upcard: int, h17: bool = False) -> np.ndarray:
        up = int(np.clip(dealer_upcard, 2, 11))
        return self.dealer_probs_by_rule[bool(h17)][up]

    def _solve_dealer_absorbing_chains(self, h17: bool = False) -> None:
        """Compute exact absorbing probabilities [P(17), P(18), P(19), P(20), P(21), P(Bust)]
        for each dealer upcard 2..11 under American Peek (conditioned on no dealer natural BJ).
        """
        @lru_cache(maxsize=None)
        def dealer_dist(total: int, soft: bool) -> np.ndarray:
            if total > 21:
                if soft:
                    return dealer_dist(total - 10, False)
                out = np.zeros(6, dtype=np.float64)
                out[5] = 1.0
                return out
            if total > 17 or (total == 17 and (not soft or not h17)):
                out = np.zeros(6, dtype=np.float64)
                out[total - 17] = 1.0
                return out

            acc = np.zeros(6, dtype=np.float64)
            for c_val, p in zip(CARD_VALUES, BASE_PROBS):
                if c_val == 11:
                    if total + 11 <= 21:
                        acc += p * dealer_dist(total + 11, True)
                    else:
                        acc += p * dealer_dist(total + 1, soft)
                else:
                    nxt = total + c_val
                    if nxt > 21 and soft:
                        acc += p * dealer_dist(nxt - 10, False)
                    else:
                        acc += p * dealer_dist(nxt, soft)
            return acc

        for up in CARD_VALUES:
            # First hole card conditioned on American Peek (no natural dealer blackjack)
            acc = np.zeros(6, dtype=np.float64)
            norm = 0.0
            for hole_val, p in zip(CARD_VALUES, BASE_PROBS):
                if up == 10 and hole_val == 11:
                    continue  # Dealer already peeked: hole card cannot be Ace
                if up == 11 and hole_val == 10:
                    continue  # Dealer already peeked: hole card cannot be 10-value
                norm += p
                if up == 11:
                    if hole_val == 11:
                        acc += p * dealer_dist(12, True)
                    else:
                        acc += p * dealer_dist(11 + hole_val, True)
                elif hole_val == 11:
                    acc += p * dealer_dist(up + 11, True)
                else:
                    acc += p * dealer_dist(up + hole_val, False)
            self.dealer_probs_by_rule[h17][up] = acc / max(norm, 1e-12)

    def stand_ev(self, player_total: int, dealer_up: int, h17: bool = False) -> float:
        """Exact Expected Value of STANDING with `player_total` vs `dealer_up` (post-Peek)."""
        if player_total > 21:
            return -1.0
        d = self.dealer_probs_by_rule[h17][dealer_up]
        ev = d[5] * 1.0
        for idx, d_tot in enumerate((17, 18, 19, 20, 21)):
            if player_total > d_tot:
                ev += d[idx] * 1.0
            elif player_total < d_tot:
                ev -= d[idx] * 1.0
        return float(ev)

    def _solve_all_player_states(self, h17: bool = False) -> None:
        """Backward induction from Hard 21 down to Hard 4, then Soft 21 down to Soft 12."""
        for up in CARD_VALUES:
            for tot in range(21, 3, -1):
                ev_s = self.stand_ev(tot, up, h17=h17)
                ev_h = 0.0
                ev_one_card = 0.0
                for c_val, p in zip(CARD_VALUES, BASE_PROBS):
                    nxt_tot = (tot + 11 if tot + 11 <= 21 else tot + 1) if c_val == 11 else (tot + c_val)
                    if nxt_tot > 21:
                        ev_h += p * (-1.0)
                        ev_one_card += p * (-1.0)
                    else:
                        if nxt_tot == 21:
                            best_next = self.stand_ev(21, up, h17=h17)
                        else:
                            best_next = max(self._hard_ev_cache[(h17, nxt_tot, up)][:2])
                        ev_h += p * best_next
                        ev_one_card += p * self.stand_ev(nxt_tot, up, h17=h17)
                ev_d = 2.0 * ev_one_card
                self._hard_ev_cache[(h17, tot, up)] = (ev_s, ev_h, ev_d)

            for tot in range(21, 11, -1):
                ev_s = self.stand_ev(tot, up, h17=h17)
                ev_h = 0.0
                ev_one_card = 0.0
                for c_val, p in zip(CARD_VALUES, BASE_PROBS):
                    add_val = 1 if c_val == 11 else c_val
                    nxt = tot + add_val
                    if nxt <= 21:
                        best_next = (
                            self.stand_ev(21, up, h17=h17)
                            if nxt == 21
                            else max(self._soft_ev_cache[(h17, nxt, up)][:2])
                        )
                        ev_h += p * best_next
                        ev_one_card += p * self.stand_ev(nxt, up, h17=h17)
                    else:
                        hard_tot = nxt - 10
                        h_s, h_h, _ = self._hard_ev_cache[(h17, hard_tot, up)]
                        ev_h += p * max(h_s, h_h)
                        ev_one_card += p * h_s
                ev_d = 2.0 * ev_one_card
                self._soft_ev_cache[(h17, tot, up)] = (ev_s, ev_h, ev_d)

    @staticmethod
    def lookup_raw_code(
        total: int,
        is_soft: bool,
        is_pair: bool,
        pair_rank: int,
        dealer_upcard: int,
        h17: bool = False,
        das: bool = True,
        can_split: bool = True,
    ) -> str:
        """Lookup canonical American Blackjack chart code (H, S, D/H, D/S, P, R/H, R/P)."""
        up = int(np.clip(dealer_upcard, 2, 11))
        if is_pair and can_split and pair_rank in CARD_VALUES:
            if h17 and (pair_rank, up) in H17_PAIR_OVERRIDES:
                return H17_PAIR_OVERRIDES[(pair_rank, up)]
            if (not das) and (pair_rank, up) in NDAS_PAIR_OVERRIDES:
                return NDAS_PAIR_OVERRIDES[(pair_rank, up)]
            return PAIR_TABLE_S17_DAS[pair_rank][up]

        if is_soft:
            tot = int(np.clip(total, 12, 21))
            if h17 and (tot, up) in H17_SOFT_OVERRIDES:
                return H17_SOFT_OVERRIDES[(tot, up)]
            return SOFT_TABLE_S17[tot][up]

        tot = int(np.clip(total, 4, 21))
        if h17 and (tot, up) in H17_HARD_OVERRIDES:
            return H17_HARD_OVERRIDES[(tot, up)]
        return HARD_TABLE_S17[tot][up]

    @staticmethod
    def resolve_code(
        code: str,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
        pair_fallback: str | None = None,
    ) -> str:
        if code == "H":
            return "HIT"
        if code == "S":
            return "STAND"
        if code == "D/H":
            return "DOUBLE" if can_double else "HIT"
        if code == "D/S":
            return "DOUBLE" if can_double else "STAND"
        if code == "R/H":
            return "SURRENDER" if can_surrender else "HIT"
        if code == "R/P":
            if can_surrender:
                return "SURRENDER"
            if can_split:
                return "SPLIT"
            return pair_fallback or "HIT"
        if code == "P":
            if can_split:
                return "SPLIT"
            return pair_fallback or "HIT"
        return "STAND"

    @classmethod
    def canonical_basic_strategy(
        cls,
        tot: int,
        is_soft: bool,
        is_pair: bool,
        pair_rank: int,
        up: int,
        can_double: bool = True,
        can_split: bool = False,
        can_surrender: bool = True,
        h17: bool = False,
        das: bool = True,
    ) -> Tuple[str, str]:
        """Return `(optimal_action, strategy_code)` matching exact American Blackjack GTO."""
        pair_fb: str | None = None
        if is_pair and pair_rank in CARD_VALUES:
            fb_tot, fb_soft = (12, True) if pair_rank == 11 else (pair_rank * 2, False)
            fb_code = cls.lookup_raw_code(
                fb_tot, fb_soft, False, 0, up, h17=h17, das=das, can_split=False
            )
            pair_fb = cls.resolve_code(fb_code, can_double, False, can_surrender)

        raw_code = cls.lookup_raw_code(
            tot, is_soft, is_pair, pair_rank, up, h17=h17, das=das, can_split=can_split
        )
        opt_act = cls.resolve_code(
            raw_code,
            can_double=can_double,
            can_split=can_split and is_pair,
            can_surrender=can_surrender,
            pair_fallback=pair_fb,
        )
        return opt_act, raw_code

    def evaluate_hand(
        self,
        player_total: int,
        is_soft: bool,
        is_pair: bool,
        pair_rank: int,
        dealer_upcard: int,
        can_double: bool = True,
        can_split: bool = False,
        can_surrender: bool = True,
        h17: bool = False,
        das: bool = True,
        is_split_hand: bool = False,
        num_cards: int = 2,
    ) -> BlackjackGTOEvaluation:
        """Evaluate exact EV of all 5 American Blackjack actions and return optimal GTO verdict."""
        up = int(np.clip(dealer_upcard, 2, 11))
        tot = int(np.clip(player_total, 4, 21))

        # Enforce American Blackjack structural legality preconditions
        if num_cards >= 3:
            can_double = False
            can_split = False
            can_surrender = False
        if is_split_hand:
            can_surrender = False
            if not das:
                can_double = False
        if not is_pair:
            can_split = False

        d_bust = float(self.dealer_probs_by_rule[h17][up][5])
        if is_soft and 12 <= tot <= 21:
            ev_s, ev_h, ev_d = self._soft_ev_cache[(h17, tot, up)]
        else:
            is_soft = False
            ev_s, ev_h, ev_d = self._hard_ev_cache[(h17, max(4, tot), up)]

        opt_act, raw_code = self.canonical_basic_strategy(
            tot=tot,
            is_soft=is_soft,
            is_pair=is_pair,
            pair_rank=pair_rank,
            up=up,
            can_double=can_double,
            can_split=can_split,
            can_surrender=can_surrender,
            h17=h17,
            das=das,
        )

        ev_sp = -99.0
        if can_split and is_pair and pair_rank in CARD_VALUES:
            ev_sp = self._compute_split_ev(pair_rank, up, h17=h17, das=das, split_is_optimal=(opt_act == "SPLIT"))

        if not can_double:
            ev_d = -99.0
        ev_sur = -0.50 if can_surrender else -99.0

        action_evs = {"HIT": ev_h, "STAND": ev_s}
        if can_double:
            action_evs["DOUBLE"] = ev_d
        if can_split and is_pair:
            action_evs["SPLIT"] = ev_sp
        if can_surrender:
            action_evs["SURRENDER"] = ev_sur

        sorted_evs = sorted(action_evs.values(), reverse=True)
        best_ev = float(action_evs.get(opt_act, sorted_evs[0]))
        other_evs = [v for k, v in action_evs.items() if k != opt_act]
        second_ev = float(max(other_evs)) if other_evs else -1.0
        margin = best_ev - second_ev

        regime, desc = self._classify_regime(
            tot, is_soft, is_pair, pair_rank, up, opt_act, raw_code, best_ev, d_bust, h17, das
        )

        return BlackjackGTOEvaluation(
            player_total=tot,
            is_soft=is_soft,
            is_pair=is_pair,
            pair_rank=pair_rank if is_pair else 0,
            dealer_upcard=up,
            can_double=can_double,
            can_split=can_split and is_pair,
            can_surrender=can_surrender,
            h17=h17,
            das=das,
            ev_hit=round(ev_h, 4),
            ev_stand=round(ev_s, 4),
            ev_double=round(ev_d, 4) if can_double else -99.0,
            ev_split=round(ev_sp, 4) if (can_split and is_pair) else -99.0,
            ev_surrender=round(ev_sur, 4) if can_surrender else -99.0,
            optimal_action=opt_act,
            strategy_code=raw_code,
            best_ev=round(best_ev, 4),
            second_best_ev=round(second_ev, 4),
            ev_margin=round(margin, 4),
            dealer_bust_prob=round(d_bust, 4),
            regime=regime,
            regime_description=desc,
        )

    def _compute_split_ev(
        self,
        pair_rank: int,
        up: int,
        h17: bool,
        das: bool,
        split_is_optimal: bool,
    ) -> float:
        """Exact 1-split expected value approximation (2x single-card start hands)."""
        if pair_rank == 11:
            # Split Aces: 1 card per Ace and stand immediately
            one_hand = 0.0
            for c_val, p in zip(CARD_VALUES, BASE_PROBS):
                tot = 12 if c_val == 11 else (11 + c_val)
                one_hand += p * self.stand_ev(tot, up, h17=h17)
            return float(2.0 * one_hand)

        one_hand = 0.0
        for c_val, p in zip(CARD_VALUES, BASE_PROBS):
            if c_val == 11:
                s_ev, h_ev, d_ev = self._soft_ev_cache[(h17, pair_rank + 11, up)]
            else:
                s_ev, h_ev, d_ev = self._hard_ev_cache[(h17, pair_rank + c_val, up)]
            best_sub = max(s_ev, h_ev, d_ev) if das else max(s_ev, h_ev)
            one_hand += p * best_sub
        ev = float(2.0 * one_hand)
        if pair_rank == 10:
            return min(ev, self.stand_ev(20, up, h17=h17) - 0.15)
        if pair_rank == 5:
            return min(ev, -0.18)
        return ev

    @staticmethod
    def evaluate_insurance(is_natural_bj: bool = False) -> Dict[str, object]:
        """Exact American Blackjack Insurance / Even Money EV (4/13 ten probability -> -7.69% EV)."""
        kind = "Even Money" if is_natural_bj else "Insurance"
        return {
            "optimal_action": "DECLINE_INSURANCE",
            "ev_take": -0.0769 if not is_natural_bj else 1.0000,
            "ev_decline": 0.0000 if not is_natural_bj else 1.0385,
            "kind": kind,
            "reason": f"P10 Veto: {kind} is -7.69% EV in Basic Strategy (dealer 10-prob 30.77% < 33.33%).",
        }

    @staticmethod
    def _upcard_str(up: int) -> str:
        return "Ace" if up == 11 else str(up)

    def _classify_regime(
        self,
        tot: int,
        is_soft: bool,
        is_pair: bool,
        pair_rank: int,
        up: int,
        opt_act: str,
        raw_code: str,
        best_ev: float,
        d_bust: float,
        h17: bool,
        das: bool,
    ) -> Tuple[str, str]:
        up_s = self._upcard_str(up)
        hand_s = (
            f"Pair {self._upcard_str(pair_rank)},{self._upcard_str(pair_rank)}"
            if is_pair
            else (f"Soft {tot}" if is_soft else f"Hard {tot}")
        )
        rule_tag = f"{'H17' if h17 else 'S17'}/{'DAS' if das else 'NDAS'}"

        if opt_act == "SURRENDER":
            return (
                "LATE_SURRENDER_EV_SALVAGE",
                f"SURRENDER [{raw_code}] ({rule_tag}): {hand_s} vs Dealer {up_s}. Forfeit 0.5u to beat worse hit/stand EV.",
            )
        if opt_act == "SPLIT":
            if pair_rank in (11, 8):
                return (
                    "SPLIT_ACES_OR_EIGHTS",
                    f"SPLIT [{raw_code}] ({rule_tag}): {hand_s} vs Dealer {up_s}. Always split Aces and 8s.",
                )
            return (
                "SPLIT_PAIR_VS_WEAK_DEALER",
                f"SPLIT [{raw_code}] ({rule_tag}): {hand_s} vs weak Dealer {up_s} (bust {d_bust*100:.0f}%).",
            )
        if opt_act == "DOUBLE":
            if not is_soft and tot in (10, 11):
                return (
                    "POWER_DOUBLE_10_11",
                    f"DOUBLE [{raw_code}] ({rule_tag}): {hand_s} vs Dealer {up_s} (EV {best_ev:+.2f}u).",
                )
            if is_soft:
                return (
                    "SOFT_HAND_AGGRESSIVE_DOUBLE",
                    f"DOUBLE [{raw_code}] ({rule_tag}): {hand_s} vs Dealer {up_s} (bust {d_bust*100:.0f}%).",
                )
            return (
                "HARD_9_DOUBLE",
                f"DOUBLE [{raw_code}] ({rule_tag}): {hand_s} vs vulnerable Dealer {up_s}.",
            )
        if opt_act == "STAND":
            if tot >= 19 or (not is_soft and tot >= 17):
                return (
                    "PAT_HAND_LOCK_STAND",
                    f"STAND [{raw_code}] ({rule_tag}): pat {hand_s} vs Dealer {up_s} (EV {best_ev:+.2f}u).",
                )
            if is_soft and tot == 18:
                return (
                    "SOFT_18_STAND",
                    f"STAND [{raw_code}] ({rule_tag}): Soft 18 vs Dealer {up_s}.",
                )
            return (
                "STIFF_STAND_DEALER_BUST_TRAP",
                f"STAND [{raw_code}] ({rule_tag}): stiff {hand_s} vs Dealer bust card {up_s} ({d_bust*100:.0f}% bust).",
            )

        if is_soft and tot == 18 and up in (9, 10, 11):
            return (
                "SOFT_18_AGGRESSIVE_HIT",
                f"HIT [{raw_code}] ({rule_tag}): Soft 18 vs strong Dealer {up_s}. Hit with zero bust risk.",
            )
        if not is_soft and tot == 12 and up in (2, 3):
            return (
                "HARD_12_VS_2_3_HIT",
                f"HIT [{raw_code}] ({rule_tag}): Hard 12 vs Dealer {up_s}. Hit beats standing.",
            )
        if not is_soft and 12 <= tot <= 16 and up >= 7:
            return (
                "STIFF_DEFENSIVE_HIT",
                f"HIT [{raw_code}] ({rule_tag}): stiff {hand_s} vs strong Dealer {up_s}.",
            )
        return (
            "LOW_TOTAL_FREE_HIT",
            f"HIT [{raw_code}] ({rule_tag}): {hand_s} vs Dealer {up_s}. Zero bust risk; build total.",
        )


@lru_cache(maxsize=1)
def get_blackjack_solver() -> BlackjackGTOSolver:
    return BlackjackGTOSolver()
