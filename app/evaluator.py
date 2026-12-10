"""Spec-exact AST rule evaluator following Rule Language §§1.2-1.5."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

from app.features import _MISSING, get_path
from app.models import (
    BUILT_IN_FACTS,
    DEFINED_FEATURES,
    EVENT_FIELDS,
    AllCondition,
    AnyCondition,
    CompiledRuleset,
    Condition,
    Decision,
    LeafCondition,
    NotCondition,
    Operator,
    RuleOutcome,
)

_DECISION_SEVERITY: dict[Decision, int] = {
    Decision.APPROVE: 0,
    Decision.HOLD: 1,
    Decision.DECLINE: 2,
}


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    decision: Decision
    reason_codes: list[str]
    matched_rules: list[str]
    freeze: bool


def _strict_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _is_scalar(v: Any) -> bool:
    return type(v) in (bool, int, str)


def resolve_fact(name: str, raw_event: dict[str, Any], computed_facts: dict[str, Any]) -> Any:
    """Resolve event.<path>, built-in fact, or f.* feature; everything else is missing."""
    if name in EVENT_FIELDS:
        return get_path(raw_event, name[6:])
    if name in BUILT_IN_FACTS or name in DEFINED_FEATURES:
        val = computed_facts.get(name)
        return _MISSING if val is None else val
    return _MISSING


def eval_leaf(leaf: LeafCondition, raw_event: dict[str, Any], computed_facts: dict[str, Any]) -> bool:
    """Evaluate a single leaf condition with strict Rule Language §1.4 semantics."""
    val = resolve_fact(leaf.fact, raw_event, computed_facts)
    op = leaf.op
    target = leaf.value

    if op == Operator.IS_MISSING:
        return val is _MISSING or val is None

    if val is _MISSING or val is None:
        return False

    if op == Operator.EQ:
        return _is_scalar(val) and _is_scalar(target) and _strict_eq(val, target)

    if op == Operator.NEQ:
        if not (_is_scalar(val) and _is_scalar(target)):
            return False
        if type(val) is not type(target):
            return False
        return val != target

    if op in (Operator.GT, Operator.GTE, Operator.LT, Operator.LTE):
        if type(val) is not int or type(target) is not int:
            return False
        if op == Operator.GT:
            return val > target
        if op == Operator.GTE:
            return val >= target
        if op == Operator.LT:
            return val < target
        return val <= target

    if op == Operator.IN:
        if type(target) is not list:
            return False
        return any(_strict_eq(val, item) for item in target)

    if op == Operator.NOT_IN:
        if type(target) is not list:
            return False
        return not any(_strict_eq(val, item) for item in target)

    if op == Operator.CONTAINS_ANY:
        if type(val) is not str or type(target) is not list:
            return False
        if not all(type(item) is str for item in target):
            return False
        norm_val = unicodedata.normalize("NFC", val).lower()
        return any(
            unicodedata.normalize("NFC", item).lower() in norm_val for item in target
        )

    return False


def eval_condition(
    cond: Condition,
    raw_event: dict[str, Any],
    computed_facts: dict[str, Any],
) -> bool:
    """Recursively evaluate all / any / not / leaf conditions."""
    if isinstance(cond, LeafCondition):
        return eval_leaf(cond, raw_event, computed_facts)
    if isinstance(cond, AllCondition):
        return all(eval_condition(c, raw_event, computed_facts) for c in cond.all)
    if isinstance(cond, AnyCondition):
        return any(eval_condition(c, raw_event, computed_facts) for c in cond.any)
    if isinstance(cond, NotCondition):
        return not eval_condition(cond.not_, raw_event, computed_facts)
    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    raw_event: dict[str, Any],
    computed_facts: dict[str, Any],
) -> EvaluationResult:
    """Evaluate enabled rules sorted by (priority, id) and combine outcomes."""
    enabled_rules = sorted(
        (r for r in ruleset.rules if r.enabled and r.when is not None and r.then is not None),
        key=lambda r: (r.priority, r.id),
    )

    matched_rules: list[str] = []
    matched_outcomes: list[RuleOutcome] = []

    for rule in enabled_rules:
        assert rule.when is not None and rule.then is not None
        if eval_condition(rule.when, raw_event, computed_facts):
            matched_rules.append(rule.id)
            matched_outcomes.append(rule.then)
            if rule.stop:
                break

    if not matched_outcomes:
        return EvaluationResult(
            decision=ruleset.default_decision,
            reason_codes=[ruleset.default_reason.value],
            matched_rules=[],
            freeze=False,
        )

    final_decision = max(matched_outcomes, key=lambda o: _DECISION_SEVERITY[o.decision]).decision

    seen_reasons: set[str] = set()
    reason_codes: list[str] = []
    for outcome in matched_outcomes:
        if outcome.decision != final_decision:
            continue
        r_val = outcome.reason.value
        if r_val != "NONE" and r_val not in seen_reasons:
            seen_reasons.add(r_val)
            reason_codes.append(r_val)
    if not reason_codes:
        reason_codes = ["NONE"]

    freeze = final_decision == Decision.DECLINE and any(
        o.decision == Decision.DECLINE and o.freeze for o in matched_outcomes
    )

    return EvaluationResult(
        decision=final_decision,
        reason_codes=reason_codes,
        matched_rules=matched_rules,
        freeze=freeze,
    )
