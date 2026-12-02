"""Tier 0: Rule-Based Heuristic Routing System (Routes).

Provides ultra-low-latency (< 50 microseconds) deterministic rule evaluation
before neural routing layers (Tier 0 and Tier 1). Rules are defined in JSON
configuration files in the `RoutingRules/` folder and can be hot-reloaded
at runtime without model re-initialization.
"""

from __future__ import annotations

from enum import Enum
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from .config import PROJECT_ROOT

logger = logging.getLogger("gevva0.rules")

ROUTING_RULES_DIR = PROJECT_ROOT / "RoutingRules"


class Tier0Action(str, Enum):
    """Action dispatched by Tier 0 Routing Rules & Heuristic Gateway."""

    DIRECT_EXIT = "DIRECT_EXIT"          # Instant heuristic exit (0 µs GPU)
    EVALUATE_ALL = "EVALUATE_ALL"        # Standard path -> Tier 1 (LUMEN + Gemma 4)
    FORCE_COT = "FORCE_COT"              # Direct handoff -> Tier 2 (Bypasses Tier 1)
    NO_COT = "NO_COT"                    # Clamp to Tier 1 (Never escalate to Tier 2)


class ActionStr(str):
    """Action string that transparently compares with both its specific action (e.g. FORCE_COT_512) and base action (e.g. FORCE_COT)."""

    def __eq__(self, other: object) -> bool:
        if super().__eq__(other):
            return True
        if isinstance(other, Enum):
            other = other.value
        if not isinstance(other, str):
            return False
        other_upper = other.strip().upper()
        self_upper = str(self).strip().upper()
        if other_upper == "FORCE_COT" and self_upper.startswith("FORCE_COT"):
            return True
        if self_upper == "FORCE_COT" and other_upper.startswith("FORCE_COT"):
            return True
        return False

    def __hash__(self) -> int:
        return super().__hash__()


class RulePredicate:
    """Pre-compiled rule predicate evaluating in sub-50 microseconds."""

    def __init__(self, rule_dict: dict[str, Any]):
        self.id: str | None = rule_dict.get("id")
        self.name: str = rule_dict.get("name", "Unnamed Rule")
        self.description: str = rule_dict.get("description", "")
        raw_action = rule_dict.get("action", "EVALUATE_ALL").strip().upper()
        # In 3-tier cascade, legacy SKIP_TIER0 maps to EVALUATE_ALL (Tier 1 standard path)
        if raw_action == "SKIP_TIER0":
            raw_action = Tier0Action.EVALUATE_ALL.value
        self.action: ActionStr = ActionStr(raw_action)
        self.priority: int = rule_dict.get("priority", 99)
        self.decision: str | None = rule_dict.get("decision")  # optional direct target label

        # Action metadata overrides (Tier 2 CoT overrides & Tier 1 thresholds)
        self.tier2_overrides: dict[str, Any] = dict(rule_dict.get("tier2_overrides", {}))
        self.tier1_overrides: dict[str, Any] = dict(rule_dict.get("tier1_overrides", {}))

        # Support FORCE_COT_512, FORCE_COT_256, FORCE_COT_384 parameterization
        if raw_action.startswith("FORCE_COT_"):
            suffix = raw_action[len("FORCE_COT_"):]
            if suffix.isdigit():
                inferred_tokens = int(suffix)
                if "max_cot_tokens" not in self.tier2_overrides:
                    self.tier2_overrides["max_cot_tokens"] = inferred_tokens

        # Support escalation margin directly or from tier1_overrides
        self.escalation_margin: float | None = None
        if "escalation_margin" in rule_dict:
            self.escalation_margin = float(rule_dict["escalation_margin"])
        elif "margin_threshold" in self.tier1_overrides:
            self.escalation_margin = float(self.tier1_overrides["margin_threshold"])

        match_clause = rule_dict.get("match")
        self.is_default: bool = False
        if (isinstance(match_clause, str) and match_clause.strip().upper() == "DEFAULT") or rule_dict.get("default") is True:
            self.is_default = True
            conds = {}
        else:
            conds = dict(rule_dict.get("conditions", {})) if isinstance(rule_dict.get("conditions"), dict) else {}
            if isinstance(match_clause, dict):
                for k, v in match_clause.items():
                    if k not in conds:
                        conds[k] = v
            if conds.get("default") is True:
                self.is_default = True

        self.min_words: int = int(conds.get("min_words", 0))
        max_w = conds.get("max_words")
        self.max_words: float = float(max_w) if max_w is not None else float("inf")

        # Numeric pattern requirement (e.g. for shift rostering / interval arithmetic)
        self.require_numeric_patterns: bool = bool(conds.get("require_numeric_patterns", False))
        self._numeric_re: re.Pattern | None = re.compile(r"\d") if self.require_numeric_patterns else None

        # Pre-compile regex once on load
        raw_regex = conds.get("regex_match") or conds.get("regex")
        self.raw_regex: str | None = raw_regex
        self.regex: re.Pattern | None = (
            re.compile(raw_regex, re.IGNORECASE) if raw_regex else None
        )

        # Lowercase keywords for instant substring checks
        kw_any = list(conds.get("keywords_any", [])) + list(conds.get("any_terms", []))
        self.keywords_any: list[str] = [
            str(k).lower().strip() for k in kw_any if str(k).strip()
        ]
        kw_all = list(conds.get("keywords_all", [])) + list(conds.get("all_terms", []))
        self.keywords_all: list[str] = [
            str(k).lower().strip() for k in kw_all if str(k).strip()
        ]
        self.target_option_keywords: list[str] = [
            str(k).lower().strip() for k in conds.get("target_option_keywords", []) if str(k).strip()
        ]
        raw_opt_regex = conds.get("option_regex")
        self.raw_option_regex: str | None = raw_opt_regex
        self.option_regex: re.Pattern | None = (
            re.compile(raw_opt_regex, re.IGNORECASE) if raw_opt_regex else None
        )

    def matches(self, text: str, word_count: int) -> bool:
        """Evaluates whether the given text matches this rule's conditions in < 50 us."""
        if self.is_default:
            return True

        if word_count < self.min_words or word_count > self.max_words:
            return False

        if self.require_numeric_patterns:
            if not (self._numeric_re and self._numeric_re.search(text)):
                return False

        text_lower = text.lower()

        # Check keywords_all / all_terms if specified
        if self.keywords_all:
            if not all(k in text_lower for k in self.keywords_all):
                return False

        # If keywords_any / any_terms specified, at least one must match
        if self.keywords_any:
            if any(k in text_lower for k in self.keywords_any):
                return True

        # If regex specified, pattern must match
        if self.regex and self.regex.search(text):
            return True

        # If conditions only specified word count, numeric pattern, or keywords_all, match
        if not self.keywords_any and not self.regex:
            return True

        return False

    def to_dict(self) -> dict[str, Any]:
        conds: dict[str, Any] = {}
        if self.min_words > 0:
            conds["min_words"] = self.min_words
        if self.max_words != float("inf"):
            conds["max_words"] = int(self.max_words)
        if self.require_numeric_patterns:
            conds["require_numeric_patterns"] = True
        if self.raw_regex:
            conds["regex_match"] = self.raw_regex
        if self.keywords_any:
            conds["keywords_any"] = self.keywords_any
        if self.keywords_all:
            conds["keywords_all"] = self.keywords_all
        if self.target_option_keywords:
            conds["target_option_keywords"] = self.target_option_keywords
        if self.raw_option_regex:
            conds["option_regex"] = self.raw_option_regex

        res: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "action": str(self.action),
            "priority": self.priority,
            "conditions": conds,
        }
        if self.id:
            res["id"] = self.id
        if self.tier2_overrides:
            res["tier2_overrides"] = self.tier2_overrides
        if self.tier1_overrides:
            res["tier1_overrides"] = self.tier1_overrides
        if self.escalation_margin is not None:
            res["escalation_margin"] = self.escalation_margin
        if self.decision:
            res["decision"] = self.decision
        return res


class RuleMatchResult:
    """Outcome of evaluating Tier 0 rules against a context."""

    def __init__(
        self,
        matched: bool,
        rule_name: str | None = None,
        action: str = "EVALUATE_ALL",
        description: str = "",
        priority: int = 99,
        decision: str | None = None,
        decision_text: str | None = None,
        rule_id: str | None = None,
        tier2_overrides: dict[str, Any] | None = None,
        tier1_overrides: dict[str, Any] | None = None,
        escalation_margin: float | None = None,
    ):
        self.matched = matched
        self.rule_name = rule_name
        self.action = ActionStr(action)
        self.description = description
        self.priority = priority
        self.decision = decision
        self.decision_text = decision_text
        self.rule_id = rule_id
        self.tier2_overrides = tier2_overrides or {}
        self.tier1_overrides = tier1_overrides or {}
        self.escalation_margin = escalation_margin

    def to_dict(self) -> dict[str, Any]:
        res: dict[str, Any] = {
            "matched": self.matched,
            "rule_name": self.rule_name,
            "action": str(self.action),
            "description": self.description,
            "priority": self.priority,
            "decision": self.decision,
            "decision_text": self.decision_text,
        }
        if self.rule_id:
            res["rule_id"] = self.rule_id
        if self.tier2_overrides:
            res["tier2_overrides"] = self.tier2_overrides
        if self.tier1_overrides:
            res["tier1_overrides"] = self.tier1_overrides
        if self.escalation_margin is not None:
            res["escalation_margin"] = self.escalation_margin
        return res


class ConfigurableGateway:
    """Tier 0 Rule-based gateway managing JSON rule sets and sub-millisecond evaluation."""

    def __init__(
        self,
        rules_dir: Path | str | None = None,
        active_file: str = "routing_rules.json",
    ):
        self.rules_dir = Path(rules_dir) if rules_dir else ROUTING_RULES_DIR
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        self.active_file: str = active_file
        self.version: str = "1.0"
        self.default_action: str = "EVALUATE_ALL"
        self.rules: list[RulePredicate] = []
        self.load_rules(self.active_file)

    @property
    def config_path(self) -> Path:
        return self.rules_dir / self.active_file

    def list_rule_files(self) -> list[dict[str, Any]]:
        """Scans the RoutingRules folder and returns metadata for all .json files."""
        if not self.rules_dir.is_dir():
            return []

        results: list[dict[str, Any]] = []
        for p in sorted(self.rules_dir.glob("*.json")):
            meta = {
                "filename": p.name,
                "is_active": p.name == self.active_file,
                "rule_count": 0,
                "version": "1.0",
                "default_action": "EVALUATE_ALL",
                "rules": [],
            }
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                meta["version"] = data.get("version", "1.0")
                meta["default_action"] = data.get("default_action", "EVALUATE_ALL")
                raw_rules = data.get("rules", [])
                meta["rule_count"] = len(raw_rules)
                meta["rules"] = raw_rules
            except Exception as e:
                meta["error"] = str(e)
            results.append(meta)
        return results

    def load_rules(self, filename: str | None = None) -> int:
        """Loads and pre-compiles rules from the specified JSON file or active file."""
        if filename:
            self.active_file = filename

        target_p = self.config_path
        if not target_p.exists():
            msg = f"[Tier 0] Config {target_p} not found. Running with no heuristic rules."
            print(msg)
            logger.info(msg)
            self.rules = []
            return 0

        try:
            with open(target_p, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.version = data.get("version", "1.0")
            raw_def = data.get("default_action", "EVALUATE_ALL").strip().upper()
            if raw_def == "SKIP_TIER0":
                raw_def = Tier0Action.EVALUATE_ALL.value
            self.default_action = raw_def
            raw_rules = sorted(data.get("rules", []), key=lambda r: r.get("priority", 99))
            self.rules = [RulePredicate(r) for r in raw_rules]
            msg = f"[Tier 0] Successfully loaded and compiled {len(self.rules)} rules from {target_p.name}"
            print(msg)
            logger.info(msg)
            return len(self.rules)
        except Exception as exc:
            msg = f"[Tier 0] Error parsing {target_p}: {exc}"
            print(msg)
            logger.error(msg)
            self.rules = []
            return 0

    def evaluate_route(
        self,
        context: str,
        options: dict[str, str] | list[str] | None = None,
    ) -> RuleMatchResult | None:
        """Evaluates rules sequentially in under 0.05 ms.

        Returns a RuleMatchResult if a rule matched, or None if no rule matched.
        """
        clean_text = context.strip()
        if not clean_text:
            return None

        word_count = len(clean_text.split())

        for rule in self.rules:
            if rule.matches(clean_text, word_count):
                resolved_decision: str | None = rule.decision
                resolved_text: str | None = None
                requires_option_match = bool(rule.target_option_keywords or rule.option_regex)

                if options:
                    if isinstance(options, dict):
                        if requires_option_match:
                            matched_opt = False
                            for letter, opt_txt in options.items():
                                opt_low = opt_txt.lower().strip()
                                let_low = letter.lower().strip()
                                if rule.option_regex and (
                                    rule.option_regex.search(opt_txt) or rule.option_regex.search(letter)
                                ):
                                    resolved_decision = letter
                                    resolved_text = opt_txt
                                    matched_opt = True
                                    break
                                if rule.target_option_keywords and any(
                                    k == opt_low or k == let_low or k in opt_low
                                    for k in rule.target_option_keywords
                                ):
                                    resolved_decision = letter
                                    resolved_text = opt_txt
                                    matched_opt = True
                                    break
                            if not matched_opt:
                                continue
                        elif resolved_decision and resolved_decision in options:
                            resolved_text = options[resolved_decision]
                        elif not resolved_decision:
                            # Try to match keywords to option labels
                            for letter, opt_txt in options.items():
                                if any(k in opt_txt.lower() for k in rule.keywords_any):
                                    resolved_decision = letter
                                    resolved_text = opt_txt
                                    break
                            if not resolved_decision:
                                resolved_decision = next(iter(options.keys()))
                                resolved_text = options[resolved_decision]
                    elif isinstance(options, list):
                        if requires_option_match:
                            matched_opt = False
                            for opt_txt in options:
                                opt_low = str(opt_txt).lower().strip()
                                if rule.option_regex and rule.option_regex.search(str(opt_txt)):
                                    resolved_decision = str(opt_txt)
                                    resolved_text = str(opt_txt)
                                    matched_opt = True
                                    break
                                if rule.target_option_keywords and any(
                                    k == opt_low or k in opt_low for k in rule.target_option_keywords
                                ):
                                    resolved_decision = str(opt_txt)
                                    resolved_text = str(opt_txt)
                                    matched_opt = True
                                    break
                            if not matched_opt:
                                continue
                        elif resolved_decision and resolved_decision in options:
                            resolved_text = resolved_decision
                        elif not resolved_decision and options:
                            resolved_decision = options[0]
                            resolved_text = options[0]
                elif requires_option_match and rule.action == "DIRECT_EXIT":
                    # Cannot resolve option-dependent DIRECT_EXIT without options
                    continue

                return RuleMatchResult(
                    matched=True,
                    rule_name=rule.name,
                    action=rule.action,
                    description=rule.description,
                    priority=rule.priority,
                    decision=resolved_decision,
                    decision_text=resolved_text,
                    rule_id=rule.id,
                    tier2_overrides=dict(rule.tier2_overrides),
                    tier1_overrides=dict(rule.tier1_overrides),
                    escalation_margin=rule.escalation_margin,
                )

        return None

    def evaluate(
        self,
        context: str,
        options: dict[str, str] | list[str] | None = None,
    ) -> RuleMatchResult | None:
        """Alias for evaluate_route providing standard Tier 0 gateway evaluation."""
        return self.evaluate_route(context, options)


_GLOBAL_GATEWAY: ConfigurableGateway | None = None


def get_rule_gateway(rules_dir: Path | str | None = None) -> ConfigurableGateway:
    """Returns global singleton ConfigurableGateway."""
    global _GLOBAL_GATEWAY
    if _GLOBAL_GATEWAY is None:
        _GLOBAL_GATEWAY = ConfigurableGateway(rules_dir=rules_dir)
    return _GLOBAL_GATEWAY
