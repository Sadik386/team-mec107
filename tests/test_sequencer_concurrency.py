"""Sequencer OOO waves, gap timeouts, deduplication, rush concurrency, and session isolation tests."""

from __future__ import annotations

import asyncio
import time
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


def _ts_str(seq: int) -> str:
    dt = datetime(2026, 12, 10, 22, 30, 0, tzinfo=DHAKA_TZ) + timedelta(seconds=seq * 10)
    return dt.isoformat()


def _customer(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _session_start(
    session_id: str,
    *,
    balance: int = 100000,
    gap_timeout_ms: int = 150,
    hold_capacity_per_hour: int = 10,
    version: str = "R-1",
    accounts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ts = _ts_str(1)
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": ts,
        "received_at": ts,
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts
            or [{"account_id": "A-1", "customer_id": "C-1", "balance": balance}],
            "rules": {
                "version": version,
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


def _transfer(
    session_id: str,
    seq: int,
    *,
    amount: int = 1000,
    account_id: str = "A-1",
    cid: str = "C-1",
    cp_id: str = "X-1",
    rail: str = "NPSB",
) -> dict[str, Any]:
    ts = _ts_str(seq)
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _customer(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_id,
            "bank": "EBL",
            "name": "Payee",
            "first_seen": None,
        },
        "memo": f"tx-{seq}",
    }


def _salary(
    session_id: str,
    seq: int,
    *,
    amount: int,
    account_id: str = "A-1",
    cid: str = "C-1",
) -> dict[str, Any]:
    ts = _ts_str(seq)
    return {
        "session_id": session_id,
        "seq": seq,
        "type": "SALARY_CREDIT",
        "ts": ts,
        "received_at": ts,
        "customer": _customer(cid),
        "account_id": account_id,
        "amount": amount,
        "source": "Employer",
    }


def _empty_compiler(**kwargs: Any) -> StubRuleCompiler:
    return StubRuleCompiler(**kwargs)


# ---------------------------------------------------------------------------
# 1. OOO Waves: [4, 3] and [5, 3, 2, 4]
# ---------------------------------------------------------------------------


async def test_ooo_wave_4_3_and_5_3_2_4() -> None:
    app = create_app(compiler=_empty_compiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Wave [4, 3] on S-OOO-1: balance=10000; seq 2 takes 5000 (->5000);
            # seq 3 credits 50000 (->55000); seq 4 transfers 40000 (->15000).
            # If seq 4 executed before seq 3, it would fail INSUFFICIENT_FUNDS!
            assert (await client.post("/decide", json=_session_start("S-OOO-1", balance=10000))).status_code == 200
            r2 = await client.post("/decide", json=_transfer("S-OOO-1", 2, amount=5000))
            assert r2.json()["balance_after"] == 5000

            async def delayed(delay: float, payload: dict[str, Any]) -> httpx.Response:
                await asyncio.sleep(delay)
                return await client.post("/decide", json=payload)

            r4, r3 = await asyncio.gather(
                delayed(0.0, _transfer("S-OOO-1", 4, amount=40000)),
                delayed(0.03, _salary("S-OOO-1", 3, amount=50000)),
            )
            assert r3.status_code == 200 and r3.json()["balance_after"] == 55000
            assert r4.status_code == 200 and r4.json()["decision"] == "APPROVE"
            assert r4.json()["balance_after"] == 15000

            # Scrambled wave [5, 3, 2, 4] on S-OOO-2:
            # Start 1000 -> seq2(+5000=6000), seq3(-2000=4000), seq4(-3500=500), seq5(+1000=1500)
            assert (await client.post("/decide", json=_session_start("S-OOO-2", balance=1000))).status_code == 200
            r5, r3b, r2b, r4b = await asyncio.gather(
                delayed(0.00, _salary("S-OOO-2", 5, amount=1000)),
                delayed(0.015, _transfer("S-OOO-2", 3, amount=2000)),
                delayed(0.030, _salary("S-OOO-2", 2, amount=5000)),
                delayed(0.045, _transfer("S-OOO-2", 4, amount=3500)),
            )
            assert r2b.json()["balance_after"] == 6000
            assert r3b.json()["balance_after"] == 4000
            assert r4b.json()["balance_after"] == 500
            assert r5.json()["balance_after"] == 1500
            sess = app.state.manager.get_session("S-OOO-2")
            assert sess is not None
            assert [rec.seq for rec in sess.history.records] == [1, 2, 3, 4, 5]
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 2. Single-Gap Drop (fast 120ms & spec 1500ms) + Multi-Gap Drop + 409 STALE_SEQ
# ---------------------------------------------------------------------------


async def test_single_gap_drop_fast_and_stale_seq() -> None:
    app = create_app(compiler=_empty_compiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post("/decide", json=_session_start("S-GAP-FAST", gap_timeout_ms=120))
            ).status_code == 200

            t0 = time.monotonic()
            r3 = await client.post("/decide", json=_transfer("S-GAP-FAST", 3, amount=2000))
            elapsed = time.monotonic() - t0
            assert r3.status_code == 200
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["balance_after"] == 98000
            assert 0.09 <= elapsed < 0.6

            # Late arrival of dropped seq=2 -> 409 STALE_SEQ
            r2_late = await client.post("/decide", json=_transfer("S-GAP-FAST", 2, amount=5000))
            assert r2_late.status_code == 409
            assert r2_late.json() == {"error": "STALE_SEQ"}
    finally:
        await app.state.manager.close()


async def test_single_gap_drop_1500ms_spec_timing() -> None:
    app = create_app(compiler=_empty_compiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post("/decide", json=_session_start("S-GAP-1500", gap_timeout_ms=1500))
            ).status_code == 200

            t0 = time.monotonic()
            r3 = await client.post("/decide", json=_transfer("S-GAP-1500", 3, amount=1000))
            elapsed = time.monotonic() - t0
            assert r3.status_code == 200
            assert 1.35 <= elapsed < 2.6

            r2_late = await client.post("/decide", json=_transfer("S-GAP-1500", 2, amount=1000))
            assert r2_late.status_code == 409
            assert r2_late.json() == {"error": "STALE_SEQ"}
    finally:
        await app.state.manager.close()


async def test_multi_gap_drop_waits_once_not_3x() -> None:
    """Dropping seq=2,3,4 must unblock seq=5 in ~1x gap_timeout_ms, NOT 3x."""
    app = create_app(compiler=_empty_compiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post("/decide", json=_session_start("S-MGAP", gap_timeout_ms=150))
            ).status_code == 200

            async def send_seq6_mid_wait() -> httpx.Response:
                await asyncio.sleep(0.05)
                return await client.post("/decide", json=_transfer("S-MGAP", 6, amount=1000))

            t0 = time.monotonic()
            r5, r6 = await asyncio.gather(
                client.post("/decide", json=_transfer("S-MGAP", 5, amount=2000)),
                send_seq6_mid_wait(),
            )
            elapsed = time.monotonic() - t0
            assert r5.status_code == 200 and r5.json()["balance_after"] == 98000
            assert r6.status_code == 200 and r6.json()["balance_after"] == 97000
            # Must be ~1x 150ms (well under 3x = 450ms!)
            assert 0.12 <= elapsed < 0.36

            for skipped_seq in (2, 3, 4):
                late = await client.post("/decide", json=_transfer("S-MGAP", skipped_seq, amount=500))
                assert late.status_code == 409
                assert late.json() == {"error": "STALE_SEQ"}
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 3. Duplicates (after RULES_UPDATE, in-flight, SESSION_START) & PAYLOAD_MISMATCH
# ---------------------------------------------------------------------------


async def test_duplicate_after_rules_update_and_payload_mismatch() -> None:
    decline_all = CompiledRuleset(
        version="R-2",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-DECLINE-ALL",
                priority=1,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=1),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.MULE_ACTIVITY),
                stop=True,
            )
        ],
    )
    compiler = StubRuleCompiler(by_version={"R-2": decline_all})
    app = create_app(compiler=compiler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.post("/decide", json=_session_start("S-DUP"))).status_code == 200

            tx2 = _transfer("S-DUP", 2, amount=3000)
            r2_first = await client.post("/decide", json=tx2)
            assert r2_first.status_code == 200
            assert r2_first.json()["decision"] == "APPROVE"
            assert r2_first.json()["balance_after"] == 97000

            # RULES_UPDATE at seq=3 switches to decline_all
            ts3 = _ts_str(3)
            r3 = await client.post(
                "/decide",
                json={
                    "session_id": "S-DUP",
                    "seq": 3,
                    "type": "RULES_UPDATE",
                    "ts": ts3,
                    "received_at": ts3,
                    "rules": {"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                },
            )
            assert r3.status_code == 200

            # Confirm new seq=4 IS declined under R-2
            r4 = await client.post("/decide", json=_transfer("S-DUP", 4, amount=1000))
            assert r4.json()["decision"] == "DECLINE"
            assert r4.json()["balance_after"] == 97000

            # Duplicate replay of seq=2 AFTER RULES_UPDATE must return exact first APPROVE (no double-debit!)
            r2_dup = await client.post("/decide", json=tx2)
            assert r2_dup.status_code == 200
            assert r2_dup.json() == r2_first.json()

            # Duplicate replay with a DIFFERENT valid received_at must also return cached 200 (NOT 409!)
            tx2_diff_recv = {**tx2, "received_at": _ts_str(25)}
            r2_dup_recv = await client.post("/decide", json=tx2_diff_recv)
            assert r2_dup_recv.status_code == 200
            assert r2_dup_recv.json() == r2_first.json()

            # Same seq=2 with mutated amount -> 409 PAYLOAD_MISMATCH
            tx2_bad = {**tx2, "amount": 9999}
            r2_mismatch = await client.post("/decide", json=tx2_bad)
            assert r2_mismatch.status_code == 409
            assert r2_mismatch.json() == {"error": "PAYLOAD_MISMATCH"}
    finally:
        await app.state.manager.close()


async def test_concurrent_inflight_duplicate_and_session_start_duplicate() -> None:
    compiler = StubRuleCompiler(delay_sec=0.08)
    app = create_app(compiler=compiler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Concurrent duplicate SESSION_START while first is still compiling
            ss = _session_start("S-INFLIGHT", balance=50000, gap_timeout_ms=500)
            ss_mismatch = _session_start("S-INFLIGHT", balance=99999, gap_timeout_ms=500)

            async def send_delayed(delay: float, payload: dict[str, Any]) -> httpx.Response:
                await asyncio.sleep(delay)
                return await client.post("/decide", json=payload)

            rs1, rs2, rs_bad = await asyncio.gather(
                client.post("/decide", json=ss),
                send_delayed(0.02, ss),
                send_delayed(0.03, ss_mismatch),
            )
            assert rs1.status_code == 200 and rs1.json()["decision"] == "ACK"
            assert rs2.status_code == 200 and rs2.json() == rs1.json()
            assert rs_bad.status_code == 409 and rs_bad.json() == {"error": "PAYLOAD_MISMATCH"}
            # Compiler was invoked ONLY ONCE for seq=1
            assert len(compiler.calls) == 1

            # Post-completion duplicate SESSION_START also returns 200 ACK
            rs_after = await client.post("/decide", json=ss)
            assert rs_after.status_code == 200 and rs_after.json() == rs1.json()
            assert len(compiler.calls) == 1

            # Concurrent in-flight duplicate on buffered future seq=3 waiting behind seq=2
            tx3 = _transfer("S-INFLIGHT", 3, amount=4000)
            tx3_bad = _transfer("S-INFLIGHT", 3, amount=7777)
            tx2 = _transfer("S-INFLIGHT", 2, amount=1000)

            r3_a, r3_b, r3_bad, r2 = await asyncio.gather(
                client.post("/decide", json=tx3),
                send_delayed(0.02, tx3),
                send_delayed(0.03, tx3_bad),
                send_delayed(0.06, tx2),
            )
            assert r2.status_code == 200 and r2.json()["balance_after"] == 49000
            assert r3_a.status_code == 200 and r3_a.json()["balance_after"] == 45000
            assert r3_b.status_code == 200 and r3_b.json() == r3_a.json()
            assert r3_bad.status_code == 409 and r3_bad.json() == {"error": "PAYLOAD_MISMATCH"}
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 4. 30 Concurrent Same-Account Rush Withdrawals (Zero Overdraft)
# ---------------------------------------------------------------------------


async def test_30_concurrent_same_account_rush_zero_overdraft() -> None:
    app = create_app(compiler=_empty_compiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (
                await client.post(
                    "/decide",
                    json=_session_start("S-RUSH", balance=10000, gap_timeout_ms=1500),
                )
            ).status_code == 200

            # Send 30 concurrent 1000-Taka withdrawals in reverse/scrambled order
            seqs = list(range(2, 32))
            send_order = seqs[::-1]  # worst-case reversed burst!

            responses = await asyncio.gather(
                *(
                    client.post("/decide", json=_transfer("S-RUSH", seq, amount=1000))
                    for seq in send_order
                )
            )
            by_seq = {seq: resp for seq, resp in zip(send_order, responses)}

            for seq in range(2, 12):
                body = by_seq[seq].json()
                assert by_seq[seq].status_code == 200
                assert body["decision"] == "APPROVE", f"seq={seq}"
                assert body["balance_after"] == 10000 - (seq - 1) * 1000

            for seq in range(12, 32):
                body = by_seq[seq].json()
                assert by_seq[seq].status_code == 200
                assert body["decision"] == "DECLINE", f"seq={seq}"
                assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert body["balance_after"] == 0

            sess = app.state.manager.get_session("S-RUSH")
            assert sess is not None
            assert sess.accounts["A-1"].balance == 0
            assert [rec.seq for rec in sess.history.records] == list(range(1, 32))
    finally:
        await app.state.manager.close()


# ---------------------------------------------------------------------------
# 5. 5 Parallel Isolated Sessions (Zero Leakage)
# ---------------------------------------------------------------------------


async def test_5_parallel_isolated_sessions_zero_leakage() -> None:
    rules_by_version = {
        "V-APPROVE": CompiledRuleset(
            version="V-APPROVE",
            default_decision=Decision.APPROVE,
            default_reason=ReasonCode.NONE,
            rules=[
                CompiledRule(
                    id="R-CHECK-FRAUD",
                    priority=10,
                    enabled=True,
                    when=LeafCondition(fact="counterparty.confirmed_fraud", op=Operator.EQ, value=True),
                    then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.SOCIAL_ENGINEERING_SCAM),
                    stop=True,
                )
            ],
        ),
        "V-HOLD": CompiledRuleset(
            version="V-HOLD",
            default_decision=Decision.APPROVE,
            default_reason=ReasonCode.NONE,
            rules=[
                CompiledRule(
                    id="R-HOLD",
                    priority=10,
                    enabled=True,
                    when=LeafCondition(fact="event.amount", op=Operator.GTE, value=1),
                    then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY),
                    stop=True,
                )
            ],
        ),
        "V-FREEZE": CompiledRuleset(
            version="V-FREEZE",
            default_decision=Decision.APPROVE,
            default_reason=ReasonCode.NONE,
            rules=[
                CompiledRule(
                    id="R-FREEZE",
                    priority=10,
                    enabled=True,
                    when=LeafCondition(fact="event.amount", op=Operator.GTE, value=1),
                    then=RuleOutcome(
                        decision=Decision.DECLINE,
                        reason=ReasonCode.ACCOUNT_TAKEOVER,
                        freeze=True,
                    ),
                    stop=True,
                )
            ],
        ),
    }

    app = create_app(compiler=StubRuleCompiler(by_version=rules_by_version))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def run_session(idx: int) -> dict[str, Any]:
                sid = f"S-ISO-{idx}"
                version = ["V-APPROVE", "V-HOLD", "V-APPROVE", "V-FREEZE", "V-APPROVE"][idx]
                start_bal = 10000 * (idx + 1)
                assert (
                    await client.post(
                        "/decide",
                        json=_session_start(sid, balance=start_bal, version=version),
                    )
                ).status_code == 200

                # All 5 sessions use identical account_id="A-1" and counterparty="X-SHARED"
                r2 = await client.post("/decide", json=_transfer(sid, 2, amount=2000, cp_id="X-SHARED"))
                if idx == 4:
                    # Session 4 marks X-SHARED as confirmed fraud via ANALYST_VERDICT
                    ts3 = _ts_str(3)
                    rv = await client.post(
                        "/decide",
                        json={
                            "session_id": sid,
                            "seq": 3,
                            "type": "ANALYST_VERDICT",
                            "ts": ts3,
                            "received_at": ts3,
                            "ref_seq": 2,
                            "verdict": "FRAUD",
                        },
                    )
                    assert rv.status_code == 200
                    r4 = await client.post("/decide", json=_transfer(sid, 4, amount=1000, cp_id="X-SHARED"))
                    return {"r2": r2.json(), "r_last": r4.json()}

                r3 = await client.post("/decide", json=_transfer(sid, 3, amount=1000, cp_id="X-SHARED"))
                return {"r2": r2.json(), "r_last": r3.json()}

            results = await asyncio.gather(*(run_session(i) for i in range(5)))

            # Session 0: APPROVE both -> 10000 - 2000 - 1000 = 7000; X-SHARED NOT confirmed fraud!
            assert results[0]["r2"]["decision"] == "APPROVE"
            assert results[0]["r_last"]["decision"] == "APPROVE"
            assert results[0]["r_last"]["balance_after"] == 7000
            assert results[0]["r_last"]["facts"]["counterparty.confirmed_fraud"] is False

            # Session 1: HOLD both -> 20000 - 2000 - 1000 = 17000
            assert results[1]["r2"]["decision"] == "HOLD"
            assert results[1]["r_last"]["decision"] == "HOLD"
            assert results[1]["r_last"]["balance_after"] == 17000

            # Session 2: APPROVE both -> 30000 - 2000 - 1000 = 27000; NOT frozen, NOT confirmed fraud
            assert results[2]["r_last"]["decision"] == "APPROVE"
            assert results[2]["r_last"]["balance_after"] == 27000
            assert results[2]["r_last"]["facts"]["counterparty.confirmed_fraud"] is False

            # Session 3: seq2 DECLINE+FREEZE, seq3 ACCOUNT_FROZEN; balance stays 40000
            assert results[3]["r2"]["decision"] == "DECLINE"
            assert results[3]["r2"]["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert results[3]["r_last"]["decision"] == "DECLINE"
            assert results[3]["r_last"]["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert results[3]["r_last"]["balance_after"] == 40000

            # Session 4: seq2 APPROVE (50000->48000), seq3 FRAUD verdict, seq4 DECLINE confirmed_fraud=True
            assert results[4]["r2"]["decision"] == "APPROVE"
            assert results[4]["r_last"]["decision"] == "DECLINE"
            assert results[4]["r_last"]["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]
            assert results[4]["r_last"]["facts"]["counterparty.confirmed_fraud"] is True
            assert results[4]["r_last"]["balance_after"] == 48000
    finally:
        await app.state.manager.close()
