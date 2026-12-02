"""Tier 0 / Tier 1 / Tier 2 Cascade Orchestration Engine.

Provides high-performance (< 50 us Tier 0 heuristic evaluation) cascade routing
and dynamic Tier 2 bounded CoT parameterization across the 3-Tier Cascade:
- Tier 0: Routing Rules & Heuristic Gateway (< 50 µs)
- Tier 1: LUMEN Invariant Engine (AMC + CA Lattice + PoUs) + Gemma 4 Fast-Path
- Tier 2: Hot-KV Bounded Chain-of-Thought
"""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol

from gevva0.rules import ConfigurableGateway, RuleMatchResult, Tier0Action, get_rule_gateway
from gevva0.schema import DecisionResponse

logger = logging.getLogger("gevva0.core.cascade")


class Tier2CoTEngineProtocol(Protocol):
    """Protocol for Tier 2 CoT resolution engine."""

    def resolve(
        self,
        prompt: str,
        options: dict[str, str] | list[str],
        max_tokens: int = 256,
        preamble: str | None = None,
        temperature: float = 0.0,
        reuse_kv: bool = True,
        **kwargs: Any,
    ) -> DecisionResponse:
        ...


class DefaultTier2CoTEngine:
    """Default implementation wrapping an underlying GemmaDecisionEngine or LLM engine."""

    def __init__(self, engine: Any = None):
        self._engine = engine

    def resolve(
        self,
        prompt: str,
        options: dict[str, str] | list[str],
        max_tokens: int = 256,
        preamble: str | None = None,
        temperature: float = 0.0,
        reuse_kv: bool = True,
        **kwargs: Any,
    ) -> DecisionResponse:
        if self._engine is not None and hasattr(self._engine, "resolve_tier2_cot"):
            return self._engine.resolve_tier2_cot(
                prompt=prompt,
                options=options,
                max_tokens=max_tokens,
                preamble=preamble,
                temperature=temperature,
                reuse_kv=reuse_kv,
                **kwargs,
            )
        elif self._engine is not None and hasattr(self._engine, "decide"):
            # Fallback to decide with forced CoT overrides
            return self._engine.decide(
                context=prompt,
                options=options,
                early_exit=False,
                enable_rules=False,
                cot_threshold=1.0,
                max_cot_tokens=max_tokens,
                cot_temp=temperature,
                cot_prompt=preamble,
                **kwargs,
            )
        else:
            # Standalone / mock resolution for testing
            opts_dict = (
                options
                if isinstance(options, dict)
                else {chr(ord("A") + i): opt for i, opt in enumerate(options)}
            )
            first_key = next(iter(opts_dict.keys()))
            return DecisionResponse(
                decision=first_key,
                decision_text=opts_dict[first_key],
                confidence=0.95,
                latency_ms=10.0,
                mode="cot_verified",
                tier=2,
                escalate=False,
                cot_scratchpad=f"Tier 2 CoT (max_tokens={max_tokens}, temp={temperature}, preamble={preamble})",
            )


def execute_cascade(
    prompt: str,
    candidate_options: dict[str, str] | list[str],
    routing_gateway: ConfigurableGateway | None = None,
    tier2_cot_engine: Tier2CoTEngineProtocol | None = None,
    tier1_engine: Any = None,
    **kwargs: Any,
) -> DecisionResponse:
    """Executes the Tier 0 -> Tier 1 -> Tier 2 cascade hand-off.

    Evaluates Tier 0 routing heuristics in < 50 microseconds.
    - DIRECT_EXIT: Instant heuristic exit (0 µs GPU) -> Tier 0
    - FORCE_COT (or dynamic FORCE_COT_512, etc.): Direct handoff -> Tier 2 (bypasses Tier 1)
    - NO_COT: Clamp to Tier 1 (Never escalate to Tier 2)
    - EVALUATE_ALL: Standard path -> Tier 1 (LUMEN + Gemma 4 Fast-Path), escalating to Tier 2 only if uncertain.
    """
    if routing_gateway is None:
        routing_gateway = get_rule_gateway()

    if tier2_cot_engine is None:
        tier2_cot_engine = DefaultTier2CoTEngine(tier1_engine)

    # Tier 0 Evaluation (< 50 microseconds)
    routing_match = routing_gateway.evaluate(prompt, candidate_options)

    # 1. DIRECT_EXIT: Instant heuristic exit (0 µs GPU)
    if routing_match and (routing_match.action == Tier0Action.DIRECT_EXIT or routing_match.action == "DIRECT_EXIT") and routing_match.decision:
        opts = (
            candidate_options
            if isinstance(candidate_options, dict)
            else {chr(ord("A") + i): o for i, o in enumerate(candidate_options)}
        )
        win_letter = routing_match.decision
        win_text = routing_match.decision_text or opts.get(win_letter, win_letter)
        return DecisionResponse(
            decision=win_letter,
            decision_text=win_text,
            confidence=1.0,
            latency_ms=0.05,
            duration_ms=0.05,
            mode="tier0_route",
            tier=0,
            escalate=False,
            cot_scratchpad=f"Tier 0 Route Gateway: [{routing_match.rule_name}] -> DIRECT_EXIT ({routing_match.description})",
        )

    # 2. FORCE_COT Rule: Direct handoff -> Tier 2 (Bypasses Tier 1)
    if routing_match and (
        routing_match.action == Tier0Action.FORCE_COT
        or routing_match.action == "FORCE_COT"
        or str(routing_match.action).startswith("FORCE_COT")
    ):
        token_budget = routing_match.tier2_overrides.get("max_cot_tokens", 256)
        preamble = routing_match.tier2_overrides.get("prompt_preamble", None)
        temp = routing_match.tier2_overrides.get("temperature", 0.0)
        return tier2_cot_engine.resolve(
            prompt=prompt,
            options=candidate_options,
            max_tokens=token_budget,
            preamble=preamble,
            temperature=temp,
            reuse_kv=True,
        )

    # 3. NO_COT Rule: Clamp to Tier 1 (Never escalate to Tier 2)
    if routing_match and (routing_match.action == Tier0Action.NO_COT or routing_match.action == "NO_COT"):
        if tier1_engine is not None and hasattr(tier1_engine, "decide"):
            call_kwargs = dict(kwargs)
            call_kwargs["cot_threshold"] = 0.0
            call_kwargs["max_cot_tokens"] = 0
            call_kwargs["early_exit"] = True
            return tier1_engine.decide(
                context=prompt,
                options=candidate_options,
                **call_kwargs,
            )
        opts = (
            candidate_options
            if isinstance(candidate_options, dict)
            else {chr(ord("A") + i): o for i, o in enumerate(candidate_options)}
        )
        first_k = next(iter(opts.keys()))
        return DecisionResponse(
            decision=first_k,
            decision_text=opts[first_k],
            confidence=0.95,
            latency_ms=45.0,
            mode="tier1_fast_path",
            tier=1,
            escalate=False,
            cot_scratchpad=f"Tier 0 Route Gateway: [{routing_match.rule_name}] -> NO_COT (Blocked Tier 2)",
        )

    # 4. Standard path (EVALUATE_ALL / default): Evaluate unified Tier 1 (LUMEN + Gemma 4 Fast-Path)
    if tier1_engine is not None and hasattr(tier1_engine, "decide"):
        call_kwargs = dict(kwargs)
        if routing_match:
            if routing_match.escalation_margin is not None:
                call_kwargs["tier0_margin_threshold"] = routing_match.escalation_margin
            if routing_match.tier2_overrides:
                if "max_cot_tokens" in routing_match.tier2_overrides:
                    call_kwargs["max_cot_tokens"] = routing_match.tier2_overrides["max_cot_tokens"]
                if "temperature" in routing_match.tier2_overrides:
                    call_kwargs["cot_temp"] = routing_match.tier2_overrides["temperature"]
                if "prompt_preamble" in routing_match.tier2_overrides:
                    call_kwargs["cot_prompt"] = routing_match.tier2_overrides["prompt_preamble"]

        return tier1_engine.decide(
            context=prompt,
            options=candidate_options,
            **call_kwargs,
        )

    # Fallback if no tier1_engine passed
    return tier2_cot_engine.resolve(
        prompt=prompt,
        options=candidate_options,
        max_tokens=256,
        temperature=0.1,
        reuse_kv=True,
    )
