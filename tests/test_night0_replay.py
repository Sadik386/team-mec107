"""Night 0 (problem_set/Night_Watch_Night_0.json) full replay tests."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.main import create_app
from app.models import (
    AllCondition,
    AnyCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    LeafCondition,
    Operator,
    ReasonCode,
    RuleOutcome,
)
from tests.conftest import StubRuleCompiler

NIGHT0_PATH = Path(__file__).resolve().parent.parent / "problem_set" / "Night_Watch_Night_0.json"


def _load_night0() -> dict[str, Any]:
    return json.loads(NIGHT0_PATH.read_text(encoding="utf-8"))


def _night0_stub_compiler() -> StubRuleCompiler:
    r_ato_02 = CompiledRule(
        id="R-ATO-02",
        priority=10,
        enabled=True,
        when=AllCondition(
            all=[
                LeafCondition(fact="f.mins_since_sim_swap", op=Operator.LTE, value=60),
                LeafCondition(fact="counterparty.is_new", op=Operator.EQ, value=True),
                AnyCondition(
                    any=[
                        LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                        LeafCondition(fact="f.out_count_10m", op=Operator.GTE, value=1),
                    ]
                ),
            ]
        ),
        then=RuleOutcome(
            decision=Decision.DECLINE,
            reason=ReasonCode.ACCOUNT_TAKEOVER,
            freeze=True,
        ),
        stop=True,
    )
    r_ato_03 = CompiledRule(
        id="R-ATO-03",
        priority=20,
        enabled=True,
        when=AllCondition(
            all=[
                LeafCondition(fact="f.failed_logins_45m", op=Operator.GTE, value=2),
                LeafCondition(fact="f.mins_since_sim_swap", op=Operator.LTE, value=60),
            ]
        ),
        then=RuleOutcome(
            decision=Decision.HOLD,
            reason=ReasonCode.ACCOUNT_TAKEOVER,
            freeze=False,
        ),
        stop=False,
    )
    return StubRuleCompiler(
        by_version={
            "R-1": CompiledRuleset(
                version="R-1",
                default_decision=Decision.APPROVE,
                default_reason=ReasonCode.NONE,
                rules=[r_ato_02],
            ),
            "R-2": CompiledRuleset(
                version="R-2",
                default_decision=Decision.APPROVE,
                default_reason=ReasonCode.NONE,
                rules=[r_ato_02, r_ato_03],
            ),
        }
    )


async def _replay_night0(app) -> None:
    data = _load_night0()
    deliveries = data["deliveries"]
    assert len(deliveries) == 7

    by_seq = {d["event"]["seq"]: d for d in deliveries}

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            responses: dict[int, httpx.Response] = {}

            # seq 1 (SESSION_START) and seq 2 (LOGIN) sequentially
            for seq in (1, 2):
                responses[seq] = await client.post("/decide", json=by_seq[seq]["event"])

            # Concurrent OOO wave [4, 3]: send seq=4 30ms before seq=3
            async def send_seq4() -> httpx.Response:
                return await client.post("/decide", json=by_seq[4]["event"])

            async def send_seq3() -> httpx.Response:
                await asyncio.sleep(0.03)
                return await client.post("/decide", json=by_seq[3]["event"])

            r4, r3 = await asyncio.gather(send_seq4(), send_seq3())
            responses[4] = r4
            responses[3] = r3

            # Verify strict seq order in session history (seq 3 recorded before seq 4)
            session = app.state.manager.get_session("S-014")
            assert session is not None
            assert [rec.seq for rec in session.history.records] == [1, 2, 3, 4]

            # seq 5 (RULES_UPDATE), seq 6 (TRANSFER), seq 7 (SESSION_END)
            for seq in (5, 6, 7):
                responses[seq] = await client.post("/decide", json=by_seq[seq]["event"])

            # Assert exact equality on every graded field across all 7 deliveries
            for d in deliveries:
                seq = d["event"]["seq"]
                resp = responses[seq]
                assert resp.status_code == d["status"], f"seq={seq} status mismatch: {resp.text}"
                got = resp.json()
                expected = d["body"]

                assert got["decision"] == expected["decision"], f"seq={seq}"
                assert got["reason_codes"] == expected["reason_codes"], f"seq={seq}"
                assert got["matched_rules"] == expected["matched_rules"], f"seq={seq}"
                assert got["actions"] == expected["actions"], f"seq={seq}"

                if "balance_after" in expected:
                    assert got["balance_after"] == expected["balance_after"], f"seq={seq}"
                else:
                    assert got.get("balance_after") is None, f"seq={seq}"

                if "facts" in expected:
                    assert got["facts"] == expected["facts"], f"seq={seq}"
                    assert isinstance(got.get("explanation"), str) and len(got["explanation"]) > 0
    finally:
        await app.state.manager.close()


async def test_night0_replay_deterministic_ooo() -> None:
    app = create_app(compiler=_night0_stub_compiler())
    await _replay_night0(app)


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
async def test_night0_replay_live_gemini_flash() -> None:
    from app.compiler import GeminiRuleCompiler

    app = create_app(compiler=GeminiRuleCompiler())
    await _replay_night0(app)
