"""Ledger mechanics (hold capacity, INTERNAL transfers, verdicts, FREEZE) & compiler tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from app.main import create_app
from app.models import (
    CompiledRule,
    CompiledRuleset,
    Decision,
    LeafCondition,
    Operator,
    ReasonCode,
    RuleOutcome,
)
from tests.conftest import StubRuleCompiler

DHAKA_TZ = timezone(timedelta(hours=6))


def _ts(hour: int, minute: int, second: int = 0) -> str:
    return datetime(2026, 12, 10, hour, minute, second, tzinfo=DHAKA_TZ).isoformat()


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _session_start(
    sid: str,
    *,
    accounts: list[dict[str, Any]] | None = None,
    hold_capacity_per_hour: int = 2,
    version: str = "R-1",
    default: dict[str, str] | None = None,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t = _ts(22, 0, 0)
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": t,
        "received_at": t,
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": 500,
            "accounts": accounts
            or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
            ],
            "rules": {
                "version": version,
                "default": default or {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def _transfer(
    sid: str,
    seq: int,
    ts_str: str,
    *,
    amount: int = 5000,
    account_id: str = "A-1",
    cid: str = "C-1",
    rail: str = "NPSB",
    cp_id: str = "X-1",
    memo: str = "pay",
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts_str,
        "received_at": ts_str,
        "customer": _cust(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_id,
            "bank": "Byte City Bank" if rail == "INTERNAL" else "EBL",
            "name": "Payee",
            "first_seen": None,
        },
        "memo": memo,
    }


def _verdict(sid: str, seq: int, ts_str: str, ref_seq: int, verdict: str) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": seq,
        "type": "ANALYST_VERDICT",
        "ts": ts_str,
        "received_at": ts_str,
        "ref_seq": ref_seq,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 1. Hold Capacity Exhaustion & Non-Restoration on Verdict
# ---------------------------------------------------------------------------


async def test_hold_capacity_exhaustion_and_no_restoration_on_verdict() -> None:
    hold_rule = CompiledRuleset(
        version="R-HOLD",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-HOLD-ALL",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=1000),
                then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY),
                stop=True,
            )
        ],
    )
    app = create_app(compiler=StubRuleCompiler(by_version={"R-HOLD": hold_rule}))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post(
                    "/decide",
                    json=_session_start("S-CAP", hold_capacity_per_hour=2, version="R-HOLD"),
                )
            ).status_code == 200

            # Hold #1 in hour 22 -> HOLD (balance 95000)
            r2 = await client.post("/decide", json=_transfer("S-CAP", 2, _ts(22, 10), amount=5000))
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["reason_codes"] == ["MULE_ACTIVITY"]
            assert r2.json()["matched_rules"] == ["R-HOLD-ALL"]
            assert r2.json()["balance_after"] == 95000

            # Hold #2 in hour 22 -> HOLD (balance 90000)
            r3 = await client.post("/decide", json=_transfer("S-CAP", 3, _ts(22, 20), amount=5000))
            assert r3.json()["decision"] == "HOLD"
            assert r3.json()["balance_after"] == 90000

            # Hold #3 in same hour 22 -> APPROVE with HOLD_CAPACITY_EXCEEDED, keeping matched_rules!
            r4 = await client.post("/decide", json=_transfer("S-CAP", 4, _ts(22, 30), amount=5000))
            b4 = r4.json()
            assert b4["decision"] == "APPROVE"
            assert b4["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert b4["matched_rules"] == ["R-HOLD-ALL"]
            assert b4["balance_after"] == 85000

            # Resolve Hold #1 as FRAUD (refunds 5000 -> 90000) — capacity MUST NOT be restored!
            r5 = await client.post("/decide", json=_verdict("S-CAP", 5, _ts(22, 35), ref_seq=2, verdict="FRAUD"))
            assert r5.status_code == 200 and r5.json()["decision"] == "ACK"

            # Hold #4 still in hour 22 -> STILL HOLD_CAPACITY_EXCEEDED (90000 - 5000 = 85000)
            r6 = await client.post("/decide", json=_transfer("S-CAP", 6, _ts(22, 40), amount=5000))
            assert r6.json()["decision"] == "APPROVE"
            assert r6.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert r6.json()["matched_rules"] == ["R-HOLD-ALL"]
            assert r6.json()["balance_after"] == 85000

            # Next hour (23:xx) has fresh capacity -> HOLD!
            r7 = await client.post("/decide", json=_transfer("S-CAP", 7, _ts(23, 5), amount=5000))
            assert r7.json()["decision"] == "HOLD"
            assert r7.json()["reason_codes"] == ["MULE_ACTIVITY"]
            assert r7.json()["balance_after"] == 80000
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 2. INTERNAL Transfers (Immediate, Held+LEGIT, Held+FRAUD) & Verdict Side Effects
# ---------------------------------------------------------------------------


async def test_internal_transfers_and_verdicts() -> None:
    # Hold amounts >= 10000; approve amounts < 10000; decline confirmed_fraud payees
    ruleset = CompiledRuleset(
        version="R-INT",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-CONFIRMED-FRAUD",
                priority=5,
                enabled=True,
                when=LeafCondition(fact="counterparty.confirmed_fraud", op=Operator.EQ, value=True),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.SOCIAL_ENGINEERING_SCAM),
                stop=True,
            ),
            CompiledRule(
                id="R-HOLD-BIG",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=10000),
                then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY),
                stop=True,
            ),
        ],
    )
    app = create_app(compiler=StubRuleCompiler(by_version={"R-INT": ruleset}))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post(
                    "/decide",
                    json=_session_start(
                        "S-INT",
                        version="R-INT",
                        hold_capacity_per_hour=5,
                        accounts=[
                            {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                            {"account_id": "A-2", "customer_id": "C-2", "balance": 20000},
                            {"account_id": "A-3", "customer_id": "C-3", "balance": 10000},
                        ],
                    ),
                )
            ).status_code == 200
            sess = app.state.manager.get_session("S-INT")
            assert sess is not None

            # 1) Immediate APPROVED INTERNAL transfer A-1 -> A-2 (5000): credits A-2 immediately!
            r2 = await client.post(
                "/decide",
                json=_transfer("S-INT", 2, _ts(22, 5), amount=5000, rail="INTERNAL", cp_id="A-2"),
            )
            assert r2.json()["decision"] == "APPROVE"
            assert r2.json()["balance_after"] == 95000
            assert sess.accounts["A-2"].balance == 25000

            # 2) Held INTERNAL transfer A-1 -> A-2 (12000): reserves A-1 (83000), A-2 NOT credited yet (25000)
            r3 = await client.post(
                "/decide",
                json=_transfer("S-INT", 3, _ts(22, 10), amount=12000, rail="INTERNAL", cp_id="A-2"),
            )
            assert r3.json()["decision"] == "HOLD"
            assert r3.json()["balance_after"] == 83000
            assert sess.accounts["A-2"].balance == 25000

            # LEGIT verdict on seq=3 -> captures A-1 (still 83000) and credits A-2 (37000)
            r4 = await client.post("/decide", json=_verdict("S-INT", 4, _ts(22, 12), ref_seq=3, verdict="LEGIT"))
            assert r4.json()["decision"] == "ACK"
            assert sess.accounts["A-1"].balance == 83000
            assert sess.accounts["A-2"].balance == 37000

            # Repeated LEGIT verdict on seq=3 -> idempotent, NO double-credit!
            r5 = await client.post("/decide", json=_verdict("S-INT", 5, _ts(22, 13), ref_seq=3, verdict="LEGIT"))
            assert r5.json()["decision"] == "ACK"
            assert sess.accounts["A-2"].balance == 37000

            # 3) Held INTERNAL transfer A-1 -> A-3 (15000): reserves A-1 (68000), A-3 still 10000
            r6 = await client.post(
                "/decide",
                json=_transfer("S-INT", 6, _ts(22, 15), amount=15000, rail="INTERNAL", cp_id="A-3"),
            )
            assert r6.json()["decision"] == "HOLD"
            assert r6.json()["balance_after"] == 68000
            assert sess.accounts["A-3"].balance == 10000

            # FRAUD verdict on seq=6 -> refunds A-1 (83000), A-3 NEVER credited (10000), marks A-3 confirmed_fraud!
            r7 = await client.post("/decide", json=_verdict("S-INT", 7, _ts(22, 16), ref_seq=6, verdict="FRAUD"))
            assert r7.json()["decision"] == "ACK"
            assert sess.accounts["A-1"].balance == 83000
            assert sess.accounts["A-3"].balance == 10000

            # Repeated FRAUD verdict on seq=6 -> NO double-refund!
            r8 = await client.post("/decide", json=_verdict("S-INT", 8, _ts(22, 17), ref_seq=6, verdict="FRAUD"))
            assert r8.json()["decision"] == "ACK"
            assert sess.accounts["A-1"].balance == 83000

            # Subsequent transfer to A-3 sees counterparty.confirmed_fraud=True -> DECLINE!
            r9 = await client.post(
                "/decide",
                json=_transfer("S-INT", 9, _ts(22, 18), amount=1000, rail="INTERNAL", cp_id="A-3"),
            )
            assert r9.json()["decision"] == "DECLINE"
            assert r9.json()["facts"]["counterparty.confirmed_fraud"] is True
            assert r9.json()["balance_after"] == 83000
    finally:
        await app.state.manager.close()


async def test_fraud_verdict_on_approved_and_declined_transfers_sets_confirmed_fraud() -> None:
    ruleset = CompiledRuleset(
        version="R-CF",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-CF-CHECK",
                priority=5,
                enabled=True,
                when=LeafCondition(fact="counterparty.confirmed_fraud", op=Operator.EQ, value=True),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.SOCIAL_ENGINEERING_SCAM),
                stop=True,
            ),
            CompiledRule(
                id="R-DEC-BIG",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER),
                stop=True,
            ),
        ],
    )
    app = create_app(compiler=StubRuleCompiler(by_version={"R-CF": ruleset}))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.post("/decide", json=_session_start("S-CF", version="R-CF"))).status_code == 200

            # seq=2: APPROVED transfer to X-APP (balance 95000)
            r2 = await client.post("/decide", json=_transfer("S-CF", 2, _ts(22, 5), amount=5000, cp_id="X-APP"))
            assert r2.json()["decision"] == "APPROVE"
            assert r2.json()["balance_after"] == 95000

            # seq=3: RULE-DECLINED transfer to X-DEC (amount 60000)
            r3 = await client.post("/decide", json=_transfer("S-CF", 3, _ts(22, 6), amount=60000, cp_id="X-DEC"))
            assert r3.json()["decision"] == "DECLINE"
            assert r3.json()["balance_after"] == 95000

            # seq=4: INSUFFICIENT_FUNDS-DECLINED transfer to X-INSUFF (amount 200000)
            r4 = await client.post("/decide", json=_transfer("S-CF", 4, _ts(22, 7), amount=200000, cp_id="X-INSUFF"))
            assert r4.json()["decision"] == "DECLINE"
            assert r4.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

            # FRAUD verdicts on all three (none were HOLDs -> no balance change, ALL mark confirmed_fraud=True!)
            await client.post("/decide", json=_verdict("S-CF", 5, _ts(22, 8), ref_seq=2, verdict="FRAUD"))
            await client.post("/decide", json=_verdict("S-CF", 6, _ts(22, 9), ref_seq=3, verdict="FRAUD"))
            await client.post("/decide", json=_verdict("S-CF", 7, _ts(22, 10), ref_seq=4, verdict="FRAUD"))

            # Also verdict on non-existent future seq=999 -> safe ACK, no crash
            r8 = await client.post("/decide", json=_verdict("S-CF", 8, _ts(22, 11), ref_seq=999, verdict="FRAUD"))
            assert r8.status_code == 200 and r8.json()["decision"] == "ACK"

            for seq, cp_id in [(9, "X-APP"), (10, "X-DEC"), (11, "X-INSUFF")]:
                resp = await client.post("/decide", json=_transfer("S-CF", seq, _ts(22, 12 + seq), amount=1000, cp_id=cp_id))
                body = resp.json()
                assert body["decision"] == "DECLINE"
                assert body["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
                assert body["facts"]["counterparty.confirmed_fraud"] is True
                assert body["balance_after"] == 95000
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 3. Permanent FREEZE + Money-In Still Credited to Frozen Account
# ---------------------------------------------------------------------------


async def test_permanent_freeze_and_money_in_on_frozen_account() -> None:
    freeze_rules = CompiledRuleset(
        version="R-FRZ",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-FRZ-1",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                then=RuleOutcome(
                    decision=Decision.DECLINE,
                    reason=ReasonCode.ACCOUNT_TAKEOVER,
                    freeze=True,
                ),
                stop=True,
            )
        ],
    )
    app = create_app(compiler=StubRuleCompiler(by_version={"R-FRZ": freeze_rules}))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.post("/decide", json=_session_start("S-FRZ", version="R-FRZ"))).status_code == 200

            # seq=2 triggers DECLINE + FREEZE
            r2 = await client.post("/decide", json=_transfer("S-FRZ", 2, _ts(22, 5), amount=60000))
            b2 = r2.json()
            assert b2["decision"] == "DECLINE"
            assert b2["reason_codes"] == ["ACCOUNT_TAKEOVER"]
            assert b2["matched_rules"] == ["R-FRZ-1"]
            assert b2["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert b2["balance_after"] == 100000

            # seq=3 small transfer -> declined at step 2 with ACCOUNT_FROZEN (no rules, no facts)
            r3 = await client.post("/decide", json=_transfer("S-FRZ", 3, _ts(22, 6), amount=500))
            b3 = r3.json()
            assert b3["decision"] == "DECLINE"
            assert b3["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert b3["matched_rules"] == []
            assert b3["actions"] == []
            assert "facts" not in b3 or b3["facts"] == {}
            assert b3["balance_after"] == 100000

            # seq=4 SALARY_CREDIT into frozen account -> STILL CREDITED!
            t4 = _ts(22, 7)
            r4 = await client.post(
                "/decide",
                json={
                    "session_id": "S-FRZ",
                    "seq": 4,
                    "type": "SALARY_CREDIT",
                    "ts": t4,
                    "received_at": t4,
                    "customer": _cust("C-1"),
                    "account_id": "A-1",
                    "amount": 25000,
                    "source": "Employer",
                },
            )
            b4 = r4.json()
            assert b4["decision"] == "APPROVE"
            assert b4["reason_codes"] == ["NONE"]
            assert b4["matched_rules"] == []
            assert b4["balance_after"] == 125000

            # seq=5 REMITTANCE_IN into frozen account -> STILL CREDITED!
            t5 = _ts(22, 8)
            r5 = await client.post(
                "/decide",
                json={
                    "session_id": "S-FRZ",
                    "seq": 5,
                    "type": "REMITTANCE_IN",
                    "ts": t5,
                    "received_at": t5,
                    "customer": _cust("C-1"),
                    "account_id": "A-1",
                    "amount": 15000,
                    "source_country": "UAE",
                },
            )
            assert r5.json()["decision"] == "APPROVE"
            assert r5.json()["balance_after"] == 140000

            # seq=6 money-out STILL permanently frozen!
            r6 = await client.post("/decide", json=_transfer("S-FRZ", 6, _ts(22, 9), amount=100))
            assert r6.json()["decision"] == "DECLINE"
            assert r6.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert r6.json()["balance_after"] == 140000
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 4. Compiler Unit & Integration Tests (LRUCache, Verifier, Repair, 422)
# ---------------------------------------------------------------------------


def test_verify_compiled_rule_catches_stop_freeze_digits_quotes_and_decision() -> None:
    from app.compiler import verify_compiled_rule

    text = (
        'If the amount is 50000 Taka or more and the memo contains any of these, '
        'ignoring case: "Cash", "জরুরি টাকা", then decline it as an account takeover, '
        "freeze the account, and don't check any further rules."
    )

    good_rule = CompiledRule(
        id="R-1",
        priority=10,
        enabled=True,
        when={
            "all": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.memo", "op": "contains_any", "value": ["Cash", "জরুরি টাকা"]},
            ]
        },
        then={"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        stop=True,
    )
    assert verify_compiled_rule(text, good_rule) == []

    # Wrong stop=False
    bad_stop = good_rule.model_copy(update={"stop": False})
    assert len(verify_compiled_rule(text, bad_stop)) >= 1

    # Wrong freeze=False when text says "freeze the account"
    bad_freeze = good_rule.model_copy(
        update={"then": RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER, freeze=False)}
    )
    assert len(verify_compiled_rule(text, bad_freeze)) >= 1

    # Unexpected freeze=True when text does NOT say "freeze the account"
    text_no_freeze = (
        "If the amount is 50000 Taka or more, then decline it as an account takeover, "
        "and keep checking the rest."
    )
    extra_freeze = CompiledRule(
        id="R-2",
        priority=10,
        enabled=True,
        when={"fact": "event.amount", "op": "gte", "value": 50000},
        then={"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        stop=False,
    )
    assert len(verify_compiled_rule(text_no_freeze, extra_freeze)) >= 1

    # Wrong digit threshold (5000 instead of 50000)
    bad_digits = good_rule.model_copy(
        update={
            "when": {
                "all": [
                    {"fact": "event.amount", "op": "gte", "value": 5000},
                    {"fact": "event.memo", "op": "contains_any", "value": ["Cash", "জরুরি টাকা"]},
                ]
            }
        }
    )
    assert len(verify_compiled_rule(text, bad_digits)) >= 1

    # Modified quoted open-text string (case changed "cash" instead of "Cash")
    bad_quote = good_rule.model_copy(
        update={
            "when": {
                "all": [
                    {"fact": "event.amount", "op": "gte", "value": 50000},
                    {"fact": "event.memo", "op": "contains_any", "value": ["cash", "জরুরি টাকা"]},
                ]
            }
        }
    )
    assert len(verify_compiled_rule(text, bad_quote)) >= 1

    # Decision & reason mismatch
    bad_decision = good_rule.model_copy(
        update={"then": RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY, freeze=False)}
    )
    assert len(verify_compiled_rule(text, bad_decision)) >= 2

    # Typed string 'the string "7000"' and negative threshold -5
    text_typed = (
        'If the amount equals the string "7000" and days since first paid is more than -5, '
        "approve it with no fraud reason, and keep checking the rest."
    )
    good_typed = CompiledRule(
        id="R-TYPED",
        priority=10,
        enabled=True,
        when={
            "all": [
                {"fact": "event.amount", "op": "eq", "value": "7000"},
                {"fact": "counterparty.first_seen_days", "op": "gt", "value": -5},
            ]
        },
        then={"decision": "APPROVE", "reason": "NONE", "freeze": False},
        stop=False,
    )
    assert verify_compiled_rule(text_typed, good_typed) == []

    bad_typed_int = good_typed.model_copy(
        update={
            "when": {
                "all": [
                    {"fact": "event.amount", "op": "eq", "value": 7000},
                    {"fact": "counterparty.first_seen_days", "op": "gt", "value": -5},
                ]
            }
        }
    )
    assert len(verify_compiled_rule(text_typed, bad_typed_int)) >= 1


async def test_compiler_fallback_model_and_exhausted_repair_error() -> None:
    from app.compiler import CompilationError, GeminiRuleCompiler

    seen_models: list[str] = []

    async def fallback_generate(model: str, system_prompt: str, user_prompt: str) -> str:
        seen_models.append(model)
        if model == "primary-model":
            raise RuntimeError("Primary model overloaded")
        return json.dumps(
            {
                "rules": [
                    {
                        "id": "R-FB",
                        "when": {"fact": "event.amount", "op": "gte", "value": 1000},
                        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                        "stop": False,
                    }
                ]
            }
        )

    compiler = GeminiRuleCompiler(
        model="primary-model",
        fallback_model="fallback-model",
        generate_fn=fallback_generate,
    )
    raw = {
        "version": "R-FB",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-FB",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 1000 Taka or more, hold it for the analysts as mule activity, and keep checking the rest.",
            }
        ],
    }
    compiled = await compiler.compile_ruleset(raw)
    assert compiled.rules[0].id == "R-FB"
    assert "primary-model" in seen_models
    assert "fallback-model" in seen_models

    # Repair still fails -> raises CompilationError
    async def always_wrong(model: str, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "rules": [
                    {
                        "id": "R-BAD",
                        "when": {"fact": "event.amount", "op": "gte", "value": 999},
                        "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                        "stop": True,
                    }
                ]
            }
        )

    bad_compiler = GeminiRuleCompiler(generate_fn=always_wrong)
    with pytest.raises(CompilationError):
        await bad_compiler.compile_ruleset(
            {
                "version": "R-BAD",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-BAD",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 50000 Taka or more, decline it as card testing, and keep checking the rest.",
                    }
                ],
            }
        )

    # Also verify real GeminiRuleCompiler -> SessionManager 422 wiring end-to-end
    app = create_app(compiler=GeminiRuleCompiler(generate_fn=always_wrong))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r1 = await client.post(
                "/decide",
                json=_session_start(
                    "S-REAL-422",
                    version="R-REAL-BAD",
                    rules=[
                        {
                            "id": "R-BAD",
                            "priority": 10,
                            "enabled": True,
                            "text": "If the amount is 50000 Taka or more, decline it as card testing, and keep checking the rest.",
                        }
                    ],
                ),
            )
            assert r1.status_code == 422
            assert r1.json() == {"error": "COMPILATION_FAILED"}
    finally:
        await app.state.manager.close()


async def test_compiler_lru_cache_hit_and_disabled_rule_skip() -> None:
    from app.compiler import GeminiRuleCompiler

    calls: list[tuple[str, str, str]] = []

    async def fake_generate(model: str, system_prompt: str, user_prompt: str) -> str:
        calls.append((model, system_prompt, user_prompt))
        return json.dumps(
            [
                {
                    "id": "R-1",
                    "when": {"fact": "event.amount", "op": "gte", "value": 50000},
                    "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                    "stop": False,
                }
            ]
        )

    compiler = GeminiRuleCompiler(generate_fn=fake_generate)
    rule_text = "If the amount is 50000 Taka or more, hold it for the analysts as mule activity, and keep checking the rest."

    raw_ruleset_1 = {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "R-1", "priority": 10, "enabled": True, "text": rule_text},
            {"id": "R-OFF", "priority": 20, "enabled": False, "text": "Disabled rule text never compiled."},
        ],
    }
    compiled_1 = await compiler.compile_ruleset(raw_ruleset_1)
    assert len(calls) == 1
    assert len(compiled_1.rules) == 2
    assert compiled_1.rules[0].id == "R-1" and compiled_1.rules[0].enabled is True
    assert compiled_1.rules[1].id == "R-OFF" and compiled_1.rules[1].enabled is False and compiled_1.rules[1].when is None

    # Second ruleset with SAME text under a different rule id -> MUST hit LRUCache with 0 new LLM calls!
    raw_ruleset_2 = {
        "version": "R-2",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": "R-1-RENAMED", "priority": 5, "enabled": True, "text": rule_text},
        ],
    }
    compiled_2 = await compiler.compile_ruleset(raw_ruleset_2)
    assert len(calls) == 1  # cache hit!
    assert compiled_2.rules[0].id == "R-1-RENAMED"
    assert compiled_2.rules[0].priority == 5
    assert compiled_2.rules[0].then.decision == Decision.HOLD


async def test_compiler_targeted_repair_succeeds_on_second_pass() -> None:
    from app.compiler import GeminiRuleCompiler

    call_count = 0

    async def repairing_generate(model: str, system_prompt: str, user_prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Deliberately emit wrong stop=False and wrong digit 5000 on first pass
            return json.dumps(
                [
                    {
                        "id": "R-FIX",
                        "when": {"fact": "event.amount", "op": "gte", "value": 5000},
                        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                        "stop": False,
                    }
                ]
            )
        # Second (repair) pass fixes both issues
        return json.dumps(
            [
                {
                    "id": "R-FIX",
                    "when": {"fact": "event.amount", "op": "gte", "value": 50000},
                    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
                    "stop": True,
                }
            ]
        )

    compiler = GeminiRuleCompiler(generate_fn=repairing_generate)
    raw_ruleset = {
        "version": "R-REPAIR",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-FIX",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is 50000 Taka or more, decline it as an account takeover, freeze the account, and don't check any further rules.",
            }
        ],
    }
    compiled = await compiler.compile_ruleset(raw_ruleset)
    assert call_count == 2
    assert compiled.rules[0].stop is True
    assert compiled.rules[0].then.freeze is True


async def test_422_compilation_failed_session_start_and_rules_update() -> None:
    # 1) SESSION_START fails with 422 -> night exists with config, accounts & ruleset default; dup gets 422
    fail_start_compiler = StubRuleCompiler(fail_versions={"R-BAD-START"})
    app1 = create_app(compiler=fail_start_compiler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client:
            ss = _session_start(
                "S-422-START",
                version="R-BAD-START",
                default={"decision": "HOLD", "reason": "MULE_ACTIVITY"},
                rules=[{"id": "R-X", "priority": 10, "enabled": True, "text": "bad"}],
            )
            r1 = await client.post("/decide", json=ss)
            assert r1.status_code == 422
            assert r1.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate SESSION_START gets exact same 422!
            r1_dup = await client.post("/decide", json=ss)
            assert r1_dup.status_code == 422
            assert r1_dup.json() == {"error": "COMPILATION_FAILED"}

            # Night continues using default (HOLD / MULE_ACTIVITY) and accounts from config!
            r2 = await client.post("/decide", json=_transfer("S-422-START", 2, _ts(22, 5), amount=4000))
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["decision"] == "HOLD"
            assert b2["reason_codes"] == ["MULE_ACTIVITY"]
            assert b2["matched_rules"] == []
            assert b2["balance_after"] == 96000
    finally:
        await app1.state.manager.close()

    # 2) RULES_UPDATE fails with 422 -> keeps old ruleset; dup gets 422
    old_ruleset = CompiledRuleset(
        version="R-OLD",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-KEEP-ME",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=2000),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.CARD_TESTING),
                stop=True,
            )
        ],
    )
    compiler2 = StubRuleCompiler(
        by_version={"R-OLD": old_ruleset},
        fail_versions={"R-BAD-UPD"},
    )
    app2 = create_app(compiler=compiler2)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client:
            assert (await client.post("/decide", json=_session_start("S-422-UPD", version="R-OLD"))).status_code == 200

            upd = {
                "session_id": "S-422-UPD",
                "seq": 2,
                "type": "RULES_UPDATE",
                "ts": _ts(22, 5),
                "received_at": _ts(22, 5),
                "rules": {
                    "version": "R-BAD-UPD",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-NEW", "priority": 10, "enabled": True, "text": "broken"}],
                },
            }
            r2 = await client.post("/decide", json=upd)
            assert r2.status_code == 422
            assert r2.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate RULES_UPDATE also gets 422!
            r2_dup = await client.post("/decide", json=upd)
            assert r2_dup.status_code == 422
            assert r2_dup.json() == {"error": "COMPILATION_FAILED"}

            # seq=3 STILL evaluated under R-OLD (DECLINE by R-KEEP-ME)!
            r3 = await client.post("/decide", json=_transfer("S-422-UPD", 3, _ts(22, 10), amount=5000))
            assert r3.status_code == 200
            assert r3.json()["decision"] == "DECLINE"
            assert r3.json()["matched_rules"] == ["R-KEEP-ME"]
            assert r3.json()["reason_codes"] == ["CARD_TESTING"]
            assert r3.json()["balance_after"] == 100000
    finally:
        await app2.state.manager.close()
