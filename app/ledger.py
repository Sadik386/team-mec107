"""Per-session bank ledger state and exact 7-step Night Watch decision pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from app.evaluator import evaluate_ruleset
from app.features import HistoryStore, compute_required_facts
from app.models import (
    MONEY_IN_TYPES,
    CompiledRuleset,
    Decision,
    EventType,
    Rail,
    ReasonCode,
    Verdict,
)
from app.validation import ValidatedRequest

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}

_SIMPLE_NON_MONEY_TYPES: frozenset[EventType] = frozenset(
    {
        EventType.SESSION_END,
        EventType.LOGIN,
        EventType.SIM_SWAP,
        EventType.DEVICE_CHANGE,
        EventType.PASSWORD_RESET,
        EventType.BENEFICIARY_ADD,
    }
)


def make_ack_body() -> dict[str, Any]:
    """Return a fresh copy of the standard ACK response body."""
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


@dataclass(slots=True)
class AccountState:
    account_id: str
    customer_id: str
    balance: int
    frozen: bool = False


@dataclass(frozen=True, slots=True)
class OpenHold:
    seq: int
    account_id: str
    amount: int
    is_internal_transfer: bool
    receiver_account_id: str | None


@dataclass(slots=True)
class SessionState:
    session_id: str
    hold_capacity_per_hour: int
    gap_timeout_ms: int
    accounts: dict[str, AccountState]
    ruleset: CompiledRuleset
    history: HistoryStore = field(default_factory=HistoryStore)
    open_holds: dict[int, OpenHold] = field(default_factory=dict)
    holds_per_hour: dict[str, int] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    processed_transfers: dict[int, str] = field(default_factory=dict)


def _format_fact_value(val: Any) -> str:
    if val is None:
        return "null"
    if type(val) is bool:
        return "true" if val else "false"
    if type(val) is str:
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def _format_explanation(
    decision: Decision,
    matched_rules: list[str],
    reason_codes: list[str],
    actions: list[dict[str, str]],
    facts: dict[str, Any],
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_rules:
        head = f"{decision.value} by {', '.join(matched_rules)} ({reasons_str})"
    else:
        head = f"{decision.value} by default ({reasons_str})"

    if actions:
        action_desc = ", ".join(
            f"{a['type']} {a['account_id']}" for a in actions
        )
        head = f"{head} [{action_desc}]"

    if facts:
        facts_str = ", ".join(
            f"{k}={_format_fact_value(v)}" for k, v in facts.items()
        )
        return f"{head}; facts: {facts_str}."
    return f"{head}."


def _handle_analyst_verdict(state: SessionState, req: ValidatedRequest) -> dict[str, Any]:
    ref_seq: int = req.raw["ref_seq"]
    verdict: str = req.raw["verdict"]

    if verdict == Verdict.FRAUD.value and ref_seq in state.processed_transfers:
        state.confirmed_fraud_payees.add(state.processed_transfers[ref_seq])

    hold = state.open_holds.pop(ref_seq, None)
    if hold is not None:
        if verdict == Verdict.FRAUD.value:
            state.accounts[hold.account_id].balance += hold.amount
        elif verdict == Verdict.LEGIT.value:
            if hold.is_internal_transfer and hold.receiver_account_id is not None:
                state.accounts[hold.receiver_account_id].balance += hold.amount

    state.history.append(req.seq, req.ts_sec, req.event_type, req.raw)
    return make_ack_body()


def process_non_control_event(state: SessionState, req: ValidatedRequest) -> dict[str, Any]:
    """Execute one non-control event in seq order against SessionState (§10.2)."""
    et = req.event_type

    if et in _SIMPLE_NON_MONEY_TYPES:
        state.history.append(req.seq, req.ts_sec, et, req.raw)
        return make_ack_body()

    if et == EventType.ANALYST_VERDICT:
        return _handle_analyst_verdict(state, req)

    account_id: str = req.raw["account_id"]
    amount: int = req.raw["amount"]
    acc = state.accounts[account_id]

    # Step 1: Money coming in (always credited, even into a frozen account; no rules).
    if et in MONEY_IN_TYPES:
        acc.balance += amount
        state.history.append(req.seq, req.ts_sec, et, req.raw)
        return {
            "decision": Decision.APPROVE.value,
            "reason_codes": [ReasonCode.NONE.value],
            "matched_rules": [],
            "actions": [],
            "balance_after": acc.balance,
            "explanation": f"APPROVE {et.value} credit of {amount} Taka; balance_after={acc.balance}.",
        }

    # Step 2: Frozen account (money-out events).
    if acc.frozen:
        if et == EventType.TRANSFER:
            state.processed_transfers[req.seq] = req.raw["counterparty"]["account_id"]
        state.history.append(req.seq, req.ts_sec, et, req.raw)
        return {
            "decision": Decision.DECLINE.value,
            "reason_codes": [ReasonCode.ACCOUNT_FROZEN.value],
            "matched_rules": [],
            "actions": [],
            "balance_after": acc.balance,
            "explanation": f"DECLINE ({ReasonCode.ACCOUNT_FROZEN.value}): account {account_id} is frozen.",
        }

    # Step 3: Insufficient funds.
    if acc.balance < amount:
        if et == EventType.TRANSFER:
            state.processed_transfers[req.seq] = req.raw["counterparty"]["account_id"]
        state.history.append(req.seq, req.ts_sec, et, req.raw)
        return {
            "decision": Decision.DECLINE.value,
            "reason_codes": [ReasonCode.INSUFFICIENT_FUNDS.value],
            "matched_rules": [],
            "actions": [],
            "balance_after": acc.balance,
            "explanation": (
                f"DECLINE ({ReasonCode.INSUFFICIENT_FUNDS.value}): "
                f"available balance {acc.balance} is less than amount {amount}."
            ),
        }

    # Step 4: Rule engine (computed BEFORE appending current event to history).
    facts = compute_required_facts(
        ruleset=state.ruleset,
        event_type=et,
        raw=req.raw,
        ts_dt=req.ts_dt,
        ts_sec=req.ts_sec,
        available_balance=acc.balance,
        confirmed_fraud_payees=state.confirmed_fraud_payees,
        history=state.history,
    )
    eval_res = evaluate_ruleset(state.ruleset, req.raw, facts)
    decision = eval_res.decision
    reason_codes = list(eval_res.reason_codes)
    matched_rules = list(eval_res.matched_rules)

    # Step 5: Hold capacity (by Dhaka clock hour in which the event happened).
    if decision == Decision.HOLD:
        hour_bucket = req.ts_dt.strftime("%Y-%m-%dT%H")
        used_holds = state.holds_per_hour.get(hour_bucket, 0)
        if used_holds >= state.hold_capacity_per_hour:
            decision = Decision.APPROVE
            reason_codes = [ReasonCode.HOLD_CAPACITY_EXCEEDED.value]
        else:
            state.holds_per_hour[hour_bucket] = used_holds + 1

    # Step 6: Freeze (only when final decision is DECLINE and a matched DECLINE rule sets freeze).
    if decision == Decision.DECLINE and eval_res.freeze:
        actions: list[dict[str, str]] = [{"type": "FREEZE", "account_id": account_id}]
        acc.frozen = True
    else:
        actions = []

    # Step 7: Apply money effect, record transfer & history, return response.
    is_internal_transfer = (
        et == EventType.TRANSFER and req.raw.get("rail") == Rail.INTERNAL.value
    )
    receiver_id: str | None = (
        req.raw["counterparty"]["account_id"] if is_internal_transfer else None
    )

    if decision == Decision.APPROVE:
        acc.balance -= amount
        if is_internal_transfer and receiver_id is not None:
            state.accounts[receiver_id].balance += amount
    elif decision == Decision.HOLD:
        acc.balance -= amount
        state.open_holds[req.seq] = OpenHold(
            seq=req.seq,
            account_id=account_id,
            amount=amount,
            is_internal_transfer=is_internal_transfer,
            receiver_account_id=receiver_id,
        )

    if et == EventType.TRANSFER:
        state.processed_transfers[req.seq] = req.raw["counterparty"]["account_id"]

    state.history.append(req.seq, req.ts_sec, et, req.raw)

    explanation = _format_explanation(
        decision=decision,
        matched_rules=matched_rules,
        reason_codes=reason_codes,
        actions=actions,
        facts=facts,
    )
    return {
        "decision": decision.value,
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "actions": actions,
        "balance_after": acc.balance,
        "facts": facts,
        "explanation": explanation,
    }
