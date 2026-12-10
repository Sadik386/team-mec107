"""Unit tests for all 8 built-in facts, all 49 f.* features, and §1.2-§1.5 AST evaluator."""

from __future__ import annotations

import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.evaluator import eval_condition, eval_leaf, evaluate_ruleset
from app.features import (
    FEATURE_SPECS,
    HistoryStore,
    compute_builtin_fact,
    compute_feature,
    compute_required_facts,
)
from app.models import (
    BUILT_IN_FACTS,
    DEFINED_FEATURES,
    AllCondition,
    AnyCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    EventType,
    LeafCondition,
    NotCondition,
    Operator,
    ReasonCode,
    RuleOutcome,
)

DHAKA_TZ = timezone(timedelta(hours=6))


def _dt(hour: int, minute: int = 0, second: int = 0, day: int = 10) -> datetime:
    return datetime(2026, 12, day, hour, minute, second, tzinfo=DHAKA_TZ)


def _ts(dt: datetime) -> int:
    return int(dt.timestamp())


def _base_customer(
    cid: str = "C-1",
    home_geo: str = "Dhaka",
    avg_monthly_out: int = 30000,
) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def _transfer(
    *,
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 10000,
    cp_id: str = "X-1",
    first_seen: str | None = None,
    device_id: str = "D-1",
    geo: str = "Dhaka",
    home_geo: str = "Dhaka",
    avg_monthly_out: int = 30000,
    memo: str | None = "rent",
    rail: str = "NPSB",
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "type": "TRANSFER",
        "account_id": account_id,
        "customer": _base_customer(cid, home_geo=home_geo, avg_monthly_out=avg_monthly_out),
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "EBL",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        raw["memo"] = memo
    return raw


def _cashout(
    *,
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 5000,
    agent_id: str = "AG-1",
    geo: str = "Dhaka",
    memo: str | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "type": "MFS_CASHOUT",
        "account_id": account_id,
        "customer": _base_customer(cid),
        "amount": amount,
        "agent_id": agent_id,
        "geo": geo,
    }
    if memo is not None:
        raw["memo"] = memo
    if device_id is not None:
        raw["device_id"] = device_id
    return raw


def _card(
    *,
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 100,
    card_id: str = "CARD-1",
) -> dict[str, Any]:
    return {
        "type": "CARD_TXN",
        "account_id": account_id,
        "customer": _base_customer(cid),
        "amount": amount,
        "card_id": card_id,
        "entry_mode": "ONLINE",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
    }


def _bill(
    *,
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 1200,
) -> dict[str, Any]:
    return {
        "type": "BILL_PAY",
        "account_id": account_id,
        "customer": _base_customer(cid),
        "amount": amount,
        "biller_category": "ELECTRICITY",
    }


def _login(
    *,
    cid: str = "C-1",
    device_id: str = "D-1",
    geo: str = "Dhaka",
    success: bool = False,
) -> dict[str, Any]:
    return {
        "type": "LOGIN",
        "customer": _base_customer(cid),
        "device_id": device_id,
        "geo": geo,
        "success": success,
    }


# ---------------------------------------------------------------------------
# 1. Registry Completeness
# ---------------------------------------------------------------------------


def test_registry_exact_counts() -> None:
    assert len(BUILT_IN_FACTS) == 8
    assert len(DEFINED_FEATURES) == 49
    assert set(FEATURE_SPECS.keys()) == DEFINED_FEATURES
    include_current_true = {k for k, v in FEATURE_SPECS.items() if v.include_current}
    assert include_current_true == {
        "f.agents_90m",
        "f.card_max_120m",
        "f.cp_senders_30m",
        "f.out_sum_30m_inc",
        "f.senders_15m",
        "f.senders_to_cp_60m",
    }


# ---------------------------------------------------------------------------
# 2. All 8 Built-in Facts
# ---------------------------------------------------------------------------


def test_all_eight_builtin_facts() -> None:
    history = HistoryStore()
    t_ben = _dt(22, 10, 10)
    history.append(
        1,
        _ts(t_ben),
        EventType.BENEFICIARY_ADD,
        {
            "type": "BENEFICIARY_ADD",
            "customer": _base_customer("C-1"),
            "beneficiary": {"account_id": "X-1", "bank": "EBL", "name": "Payee"},
        },
    )
    # 14m 59s later -> floor is 14 minutes
    t_now = _dt(22, 25, 9)
    tr = _transfer(
        amount=15000,
        cp_id="X-1",
        first_seen="2026-12-01",
        geo="Chattogram",
        home_geo="Dhaka",
        avg_monthly_out=30000,
    )

    def _b(name: str, et=EventType.TRANSFER, raw=tr, bal=80000, fraud=None):
        return compute_builtin_fact(
            name,
            et,
            raw,
            t_now,
            _ts(t_now),
            bal,
            fraud if fraud is not None else {"X-1"},
            history,
        )

    assert _b("account.balance") == 80000
    assert _b("txn.hour") == 22
    assert _b("txn.geo_is_home") is False
    assert _b("txn.amount_pct_of_monthly_avg") == 50
    assert _b("counterparty.is_new") is False
    assert _b("counterparty.first_seen_days") == 9
    assert _b("counterparty.confirmed_fraud") is True
    assert _b("counterparty.mins_since_beneficiary_add") == 14

    # Same geo -> True; avg_monthly_out=0 -> max(1, 0) = 1; first_seen=None -> is_new=True, first_seen_days=None
    tr_new = _transfer(
        amount=123,
        cp_id="X-NEW",
        first_seen=None,
        geo="Dhaka",
        home_geo="Dhaka",
        avg_monthly_out=0,
    )
    assert _b("txn.geo_is_home", raw=tr_new) is True
    assert _b("txn.amount_pct_of_monthly_avg", raw=tr_new) == 12300
    assert _b("counterparty.is_new", raw=tr_new) is True
    assert _b("counterparty.first_seen_days", raw=tr_new) is None
    assert _b("counterparty.confirmed_fraud", raw=tr_new) is False
    assert _b("counterparty.mins_since_beneficiary_add", raw=tr_new) is None

    # Non-TRANSFER money-out event (CARD_TXN): counterparty.* and txn.geo_is_home (no geo) are None
    card_raw = _card(amount=100)
    assert _b("account.balance", et=EventType.CARD_TXN, raw=card_raw) == 80000
    assert _b("txn.hour", et=EventType.CARD_TXN, raw=card_raw) == 22
    assert _b("txn.geo_is_home", et=EventType.CARD_TXN, raw=card_raw) is None
    assert _b("counterparty.is_new", et=EventType.CARD_TXN, raw=card_raw) is None
    assert _b("counterparty.first_seen_days", et=EventType.CARD_TXN, raw=card_raw) is None
    assert _b("counterparty.confirmed_fraud", et=EventType.CARD_TXN, raw=card_raw) is None
    assert _b("counterparty.mins_since_beneficiary_add", et=EventType.CARD_TXN, raw=card_raw) is None

    # Non-money-out event (SALARY_CREDIT): all money-out facts are None
    sal = {"type": "SALARY_CREDIT", "account_id": "A-1", "customer": _base_customer(), "amount": 1000, "source": "X"}
    for fname in BUILT_IN_FACTS:
        assert _b(fname, et=EventType.SALARY_CREDIT, raw=sal) is None


# ---------------------------------------------------------------------------
# 3. Exhaustive Tests for ALL 49 f.* Features
# ---------------------------------------------------------------------------


def test_all_49_features_exact_semantics() -> None:
    """Directly verify every single one of the 49 f.* features."""
    h = HistoryStore()
    t0 = _dt(23, 0, 0)  # current event time
    seq = 1

    def add(minutes_ago: int, seconds_offset: int, et: EventType, raw: dict[str, Any]) -> None:
        nonlocal seq
        dt = t0 - timedelta(minutes=minutes_ago) + timedelta(seconds=seconds_offset)
        h.append(seq, _ts(dt), et, raw)
        seq += 1

    # Populate history strictly in chronological order (oldest -> newest)
    # 120m ago (exact boundary for 120m): CARD_TXN 700
    add(120, 0, EventType.CARD_TXN, _card(amount=700, card_id="CARD-1"))
    # 91m ago (outside 90m window): MFS_CASHOUT agent AG-OLD, TRANSFER 99999
    add(91, 0, EventType.MFS_CASHOUT, _cashout(amount=9000, agent_id="AG-OLD"))
    add(90, -1, EventType.TRANSFER, _transfer(amount=99999, first_seen=None, cp_id="X-OLD"))
    # 90m ago (exact inclusive boundary for 90m): MFS_CASHOUT agent AG-1, TRANSFER new 5000
    add(90, 0, EventType.MFS_CASHOUT, _cashout(amount=1000, agent_id="AG-1", memo="old-cash-memo"))
    add(90, 0, EventType.TRANSFER, _transfer(amount=5000, first_seen=None, cp_id="X-1", memo="old-tr-memo"))
    # 60m ago (exact inclusive boundary for 60m):
    add(60, 0, EventType.SIM_SWAP, {"type": "SIM_SWAP", "customer": _base_customer("C-1")})
    add(60, 0, EventType.DEVICE_CHANGE, {"type": "DEVICE_CHANGE", "customer": _base_customer("C-1"), "old_device_id": "D-0", "new_device_id": "D-NEW-1"})
    add(60, 0, EventType.PASSWORD_RESET, {"type": "PASSWORD_RESET", "customer": _base_customer("C-1"), "device_id": "D-1", "method": "SMS_OTP"})
    add(60, 0, EventType.LOGIN, _login(cid="C-1", device_id="D-1", success=False))
    add(60, 0, EventType.LOGIN, _login(cid="C-2", device_id="D-1", success=True))
    add(60, 0, EventType.TRANSFER, _transfer(account_id="A-2", cid="C-2", amount=10000, cp_id="X-CP", device_id="D-1", first_seen="2026-01-01"))
    add(60, 0, EventType.MFS_CASHOUT, _cashout(account_id="A-1", cid="C-1", amount=2000, agent_id="AG-2", device_id="D-1"))
    # 45m ago (exact inclusive boundary for 45m):
    add(45, 0, EventType.LOGIN, _login(cid="C-1", device_id="D-2", success=False))
    add(45, 0, EventType.MFS_CASHOUT, _cashout(account_id="A-1", cid="C-1", amount=15000, agent_id="AG-2", device_id="D-1"))
    # 30m ago (exact inclusive boundary for 30m):
    add(30, 0, EventType.LOGIN, _login(cid="C-1", device_id="D-1", success=False))
    add(30, 0, EventType.CARD_TXN, _card(account_id="A-1", amount=450, card_id="CARD-1"))
    add(30, 0, EventType.TRANSFER, _transfer(account_id="A-3", cid="C-3", amount=3000, cp_id="X-CP", device_id="D-9", first_seen="2026-01-01"))
    # 25m ago:
    add(25, 0, EventType.LOGIN, _login(cid="C-1", device_id="D-1", success=False))
    add(25, 0, EventType.BILL_PAY, _bill(account_id="A-1", amount=500))
    # 20m ago:
    add(20, 0, EventType.LOGIN, _login(cid="C-1", device_id="D-3", success=False))
    add(20, 0, EventType.BILL_PAY, _bill(account_id="A-1", amount=600))
    # 15m ago:
    add(15, 0, EventType.CARD_TXN, _card(account_id="A-1", amount=80, card_id="CARD-1"))
    add(15, 0, EventType.TRANSFER, _transfer(account_id="A-1", cid="C-1", amount=12000, cp_id="X-CP", device_id="D-1", first_seen=None, memo="latest-tr-memo"))
    # 10m ago:
    add(10, 0, EventType.CARD_TXN, _card(account_id="A-1", amount=100, card_id="CARD-1"))
    add(10, 0, EventType.MFS_CASHOUT, _cashout(account_id="A-1", cid="C-1", amount=4000, agent_id="AG-3", memo="latest-cash-memo"))
    # 5m ago (with +1s so 4m59s ago -> floor is 4 mins):
    add(5, 1, EventType.CARD_TXN, _card(account_id="A-1", amount=101, card_id="CARD-1"))
    add(5, 1, EventType.LOGIN, _login(cid="C-1", device_id="D-1", success=True))
    add(5, 1, EventType.PASSWORD_RESET, {"type": "PASSWORD_RESET", "customer": _base_customer("C-1"), "device_id": "D-1", "method": "CALL_CENTER"})
    add(5, 1, EventType.DEVICE_CHANGE, {"type": "DEVICE_CHANGE", "customer": _base_customer("C-1"), "old_device_id": "D-NEW-1", "new_device_id": "D-NEW-2"})
    add(5, 1, EventType.SIM_SWAP, {"type": "SIM_SWAP", "customer": _base_customer("C-1")})

    # Current events for probing each key family at t0
    cur_transfer = _transfer(
        account_id="A-1",
        cid="C-1",
        amount=8000,
        cp_id="X-CP",
        device_id="D-1",
        first_seen=None,
        memo="cur-memo",
    )
    cur_cashout = _cashout(account_id="A-1", cid="C-1", amount=2500, agent_id="AG-4")
    cur_card = _card(account_id="A-1", cid="C-1", amount=950, card_id="CARD-1")

    def cf(name: str, et: EventType, raw: dict[str, Any]) -> Any:
        return compute_feature(name, et, raw, _ts(t0), h)

    # Track every feature we verify so we prove all 49 are covered!
    verified: dict[str, Any] = {}

    def check(name: str, et: EventType, raw: dict[str, Any], expected: Any) -> None:
        got = cf(name, et, raw)
        assert got == expected, f"{name}: expected {expected!r}, got {got!r}"
        verified[name] = got

    # 1. f.agents_90m (include_current=True): AG-1 (90m), AG-2 (60m, 45m), AG-3 (10m) + current AG-4 = 4
    check("f.agents_90m", EventType.MFS_CASHOUT, cur_cashout, 4)
    # 2. f.bills_20m: BILL_PAY at 20m (1); 25m excluded
    check("f.bills_20m", EventType.TRANSFER, cur_transfer, 1)
    # 3-8. Card features on CARD-1:
    # History CARD-1: 120m(700), 30m(450), 15m(80), 10m(100), 4m59s(101); current=950
    check("f.card_30m", EventType.CARD_TXN, cur_card, 4)
    check("f.card_cnt_5m", EventType.CARD_TXN, cur_card, 1)
    check("f.card_count_10m", EventType.CARD_TXN, cur_card, 2)
    check("f.card_max_120m", EventType.CARD_TXN, cur_card, 950)  # include_current=True beats 700
    check("f.card_max_30m", EventType.CARD_TXN, cur_card, 450)  # include_current=False ignores 950
    check("f.card_txn_15m", EventType.CARD_TXN, cur_card, 3)
    # 9-11. Cashout features:
    # C-1 / A-1 MFS_CASHOUT within 60m: 60m(2000), 45m(15000), 10m(4000)
    check("f.cash_count_60m", EventType.MFS_CASHOUT, cur_cashout, 3)
    check("f.cash_max_45m", EventType.MFS_CASHOUT, cur_cashout, 15000)
    check("f.cashouts_10m", EventType.MFS_CASHOUT, cur_cashout, 1)
    # 12. f.cp_senders_30m (include_current=True): X-CP within 30m has A-3 (30m), A-1 (15m), cur A-1 -> distinct {A-3, A-1} = 2
    # Wait: test with a NEW sender A-4 on cur_transfer too later! Here {A-3, A-1} = 2
    check("f.cp_senders_30m", EventType.TRANSFER, cur_transfer, 2)
    # 13. f.cust_amt_60m: TRANSFER/LOGIN of C-1 within 60m -> only 15m TRANSFER(12000), LOGINs have no amount and are skipped
    check("f.cust_amt_60m", EventType.TRANSFER, cur_transfer, 12000)
    # 14. f.dev_big_60m: TRANSFER/MFS_CASHOUT on D-1 with amount>=10000 within 60m:
    #     60m TRANSFER(10000), 45m MFS_CASHOUT(15000), 15m TRANSFER(12000) -> 3 (60m MFS_CASHOUT 2000 skipped)
    check("f.dev_big_60m", EventType.TRANSFER, cur_transfer, 3)
    # 15. f.dev_fail_30m: failed LOGIN on D-1 within 30m: 30m, 25m -> 2 (4m59s is success=True; 20m is D-3; 60m outside 30m)
    check("f.dev_fail_30m", EventType.TRANSFER, cur_transfer, 2)
    # 16. f.dev_people_60m: distinct customer.id on D-1 among LOGIN/TRANSFER within 60m: C-1, C-2 -> 2
    check("f.dev_people_60m", EventType.TRANSFER, cur_transfer, 2)
    # 17. f.devices_60m: distinct device_id among LOGIN of C-1 within 60m: D-1, D-2, D-3 -> 3
    check("f.devices_60m", EventType.TRANSFER, cur_transfer, 3)
    # 18-22. Failed logins of C-1: 60m, 45m, 30m, 25m, 20m
    check("f.failed_25m", EventType.TRANSFER, cur_transfer, 2)  # 25m, 20m
    check("f.failed_logins_20m", EventType.TRANSFER, cur_transfer, 1)  # 20m
    check("f.failed_logins_30m", EventType.TRANSFER, cur_transfer, 3)  # 30m, 25m, 20m
    check("f.failed_logins_45m", EventType.TRANSFER, cur_transfer, 4)  # 45m, 30m, 25m, 20m
    check("f.failed_logins_60m", EventType.TRANSFER, cur_transfer, 5)  # 60m, 45m, 30m, 25m, 20m
    # 23-25. Latest fields:
    check("f.last_memo", EventType.TRANSFER, cur_transfer, "latest-tr-memo")
    check("f.last_out_memo", EventType.TRANSFER, cur_transfer, "latest-cash-memo")
    check("f.last_reset_method", EventType.TRANSFER, cur_transfer, "CALL_CENTER")
    # 26-31. mins_since_* (all floor whole minutes):
    # 4m59s -> 4; latest failed login was at 20m -> 20
    check("f.mins_since_device_change", EventType.TRANSFER, cur_transfer, 4)
    check("f.mins_since_fail", EventType.TRANSFER, cur_transfer, 20)
    check("f.mins_since_login", EventType.TRANSFER, cur_transfer, 4)
    check("f.mins_since_out", EventType.TRANSFER, cur_transfer, 4)
    check("f.mins_since_reset", EventType.TRANSFER, cur_transfer, 4)
    check("f.mins_since_sim_swap", EventType.TRANSFER, cur_transfer, 4)
    # 32. f.new_device:
    check("f.new_device", EventType.TRANSFER, cur_transfer, "D-NEW-2")
    # 33-38. Outgoing counts for A-1:
    # History A-1 outgoing:
    #   90m: cashout(1000), transfer(5000)
    #   60m: cashout(2000)
    #   45m: cashout(15000)
    #   30m: card(450)
    #   25m: bill(500)
    #   20m: bill(600)
    #   15m: card(80), transfer(12000)
    #   10m: card(100), cashout(4000)
    #   4m59s: card(101)
    check("f.out_count_10m", EventType.TRANSFER, cur_transfer, 3)  # 10m(2) + 4m59s(1)
    check("f.out_count_15m", EventType.TRANSFER, cur_transfer, 5)  # + 15m(2)
    check("f.out_count_20m", EventType.TRANSFER, cur_transfer, 6)  # + 20m(1)
    check("f.out_count_25m", EventType.TRANSFER, cur_transfer, 7)  # + 25m(1)
    check("f.out_count_30m", EventType.TRANSFER, cur_transfer, 8)  # + 30m(1)
    check("f.out_cnt_60m", EventType.TRANSFER, cur_transfer, 10)  # + 45m(1) + 60m(1)
    # 39. f.out_new_sum_90m: A-1 TRANSFER with first_seen=None within 90m: 90m(5000) + 15m(12000) = 17000 (90m-1s excluded!)
    check("f.out_new_sum_90m", EventType.TRANSFER, cur_transfer, 17000)
    # 40-44. Outgoing sums for A-1:
    #   15m: 80 + 12000 + 100 + 4000 + 101 = 16281
    #   30m: 450 + 500 + 600 + 16281 = 17831
    #   30m_inc (with cur_transfer 8000): 17831 + 8000 = 25831
    #   60m: 2000 + 15000 + 17831 = 34831
    #   90m: 1000 + 5000 + 34831 = 40831
    check("f.out_sum_15m", EventType.TRANSFER, cur_transfer, 16281)
    check("f.out_sum_30m", EventType.TRANSFER, cur_transfer, 17831)
    check("f.out_sum_30m_inc", EventType.TRANSFER, cur_transfer, 25831)
    check("f.out_sum_60m", EventType.TRANSFER, cur_transfer, 34831)
    check("f.out_sum_90m", EventType.TRANSFER, cur_transfer, 40831)
    # 45-47. Counterparty distinct senders for X-CP using fresh sender A-NEW on current transfer:
    # History X-CP: 60m(A-2), 30m(A-3), 15m(A-1); current: A-NEW
    cur_new_sender = _transfer(account_id="A-NEW", cid="C-NEW", amount=1000, cp_id="X-CP")
    check("f.payers_60m", EventType.TRANSFER, cur_new_sender, 3)  # include_current=False: {A-2, A-3, A-1}
    check("f.senders_to_cp_60m", EventType.TRANSFER, cur_new_sender, 4)  # include_current=True: + A-NEW
    check("f.senders_15m", EventType.TRANSFER, cur_new_sender, 2)  # include_current=True: {A-1, A-NEW}
    # 48. f.small_card_10m: CARD-1 within 10m with amount<=100 -> 10m(100) only (4m59s is 101 > 100; 15m is outside 10m)
    check("f.small_card_10m", EventType.CARD_TXN, cur_card, 1)
    # 49. f.tr_max_60m: A-1 TRANSFER within 60m -> 15m(12000); 90m(5000) outside 60m; current(8000) not included
    check("f.tr_max_60m", EventType.TRANSFER, cur_transfer, 12000)

    # Guarantee we verified EVERY SINGLE ONE of the 49 features!
    assert set(verified.keys()) == DEFINED_FEATURES


def test_feature_edge_cases_missing_key_latest_only_and_distinct_types() -> None:
    h = HistoryStore()
    t0 = _dt(23, 0, 0)

    # Missing key on current event -> returns None (not 0!)
    bill = _bill(account_id="A-1")  # has no card_id, no device_id, no counterparty.account_id
    assert compute_feature("f.card_30m", EventType.BILL_PAY, bill, _ts(t0), h) is None
    assert compute_feature("f.dev_fail_30m", EventType.BILL_PAY, bill, _ts(t0), h) is None
    assert compute_feature("f.payers_60m", EventType.BILL_PAY, bill, _ts(t0), h) is None
    assert compute_feature("f.senders_to_cp_60m", EventType.BILL_PAY, bill, _ts(t0), h) is None

    # Empty history -> 0 for count/sum/distinct, None for max/mins_since/latest_field
    tr = _transfer(account_id="A-1", cp_id="X-1", amount=500)
    assert compute_feature("f.out_count_10m", EventType.TRANSFER, tr, _ts(t0), h) == 0
    assert compute_feature("f.out_sum_30m", EventType.TRANSFER, tr, _ts(t0), h) == 0
    assert compute_feature("f.out_sum_30m_inc", EventType.TRANSFER, tr, _ts(t0), h) == 500
    assert compute_feature("f.payers_60m", EventType.TRANSFER, tr, _ts(t0), h) == 0
    assert compute_feature("f.senders_to_cp_60m", EventType.TRANSFER, tr, _ts(t0), h) == 1
    assert compute_feature("f.tr_max_60m", EventType.TRANSFER, tr, _ts(t0), h) is None
    assert compute_feature("f.mins_since_sim_swap", EventType.TRANSFER, tr, _ts(t0), h) is None
    assert compute_feature("f.last_memo", EventType.TRANSFER, tr, _ts(t0), h) is None

    # f.last_* latest-only semantics: if the LATEST matching event has NO memo, return None (do NOT fall back to older memo!)
    h.append(1, _ts(t0 - timedelta(minutes=10)), EventType.TRANSFER, _transfer(account_id="A-1", memo="earlier memo"))
    h.append(2, _ts(t0 - timedelta(minutes=5)), EventType.TRANSFER, _transfer(account_id="A-1", memo=None))
    assert compute_feature("f.last_memo", EventType.TRANSFER, tr, _ts(t0), h) is None
    assert compute_feature("f.last_out_memo", EventType.TRANSFER, tr, _ts(t0), h) is None

    # Empty string memo "" IS present
    h.append(3, _ts(t0 - timedelta(minutes=2)), EventType.MFS_CASHOUT, _cashout(account_id="A-1", memo=""))
    assert compute_feature("f.last_out_memo", EventType.TRANSFER, tr, _ts(t0), h) == ""
    assert compute_feature("f.last_memo", EventType.TRANSFER, tr, _ts(t0), h) is None  # TRANSFER-only still sees seq 2

    # Distinct values of different types differ: (str, "1"), (int, 1), (bool, True) -> 3 distinct values!
    h2 = HistoryStore()
    h2.append(1, _ts(t0 - timedelta(minutes=5)), EventType.TRANSFER, _transfer(account_id="1", cp_id="X-T"))
    h2.append(2, _ts(t0 - timedelta(minutes=4)), EventType.TRANSFER, {**_transfer(cp_id="X-T"), "account_id": 1})
    h2.append(3, _ts(t0 - timedelta(minutes=3)), EventType.TRANSFER, {**_transfer(cp_id="X-T"), "account_id": True})
    assert compute_feature("f.payers_60m", EventType.TRANSFER, _transfer(account_id="A-Z", cp_id="X-T"), _ts(t0), h2) == 3
    assert compute_feature("f.senders_to_cp_60m", EventType.TRANSFER, _transfer(account_id="A-Z", cp_id="X-T"), _ts(t0), h2) == 4

    # include_current=True when current event type does NOT qualify (e.g. f.card_max_120m evaluated on TRANSFER doesn't have card_id;
    # f.agents_90m evaluated on TRANSFER with account_id="A-1" does NOT count current TRANSFER!)
    h3 = HistoryStore()
    h3.append(1, _ts(t0 - timedelta(minutes=5)), EventType.MFS_CASHOUT, _cashout(account_id="A-1", agent_id="AG-1"))
    assert compute_feature("f.agents_90m", EventType.TRANSFER, _transfer(account_id="A-1"), _ts(t0), h3) == 1
    assert compute_feature("f.agents_90m", EventType.MFS_CASHOUT, _cashout(account_id="A-1", agent_id="AG-1"), _ts(t0), h3) == 1
    assert compute_feature("f.agents_90m", EventType.MFS_CASHOUT, _cashout(account_id="A-1", agent_id="AG-2"), _ts(t0), h3) == 2

    # Exact twin f.out_sum_30m vs f.out_sum_30m_inc on non-qualifying SALARY_CREDIT vs qualifying TRANSFER
    # Append in chronological order (ts strictly increasing with seq)
    h4 = HistoryStore()
    h4.append(1, _ts(t0 - timedelta(minutes=30, seconds=1)), EventType.BILL_PAY, _bill(account_id="A-1", amount=9999))
    h4.append(2, _ts(t0 - timedelta(minutes=30)), EventType.BILL_PAY, _bill(account_id="A-1", amount=1000))
    assert compute_feature("f.out_sum_30m", EventType.TRANSFER, _transfer(account_id="A-1", amount=500), _ts(t0), h4) == 1000
    assert compute_feature("f.out_sum_30m_inc", EventType.TRANSFER, _transfer(account_id="A-1", amount=500), _ts(t0), h4) == 1500
    # Exactly at t (0s ago) also included
    h4.append(3, _ts(t0), EventType.TRANSFER, _transfer(account_id="A-1", amount=250))
    assert compute_feature("f.out_sum_30m", EventType.TRANSFER, _transfer(account_id="A-1", amount=500), _ts(t0), h4) == 1250


# ---------------------------------------------------------------------------
# 4. Strict §1.4 Operator & Condition Semantics
# ---------------------------------------------------------------------------


def test_missing_fact_semantics_and_not_flip() -> None:
    raw = _transfer(memo=None)
    facts: dict[str, Any] = {"f.mins_since_sim_swap": None}

    # Missing event field, null computed fact, undefined keyword, unlisted/envelope/dict event paths
    raw_with_extra = {
        **raw,
        "ts": "2026-12-10T23:00:00+06:00",
        "received_at": "2026-12-10T23:00:00+06:00",
        "seq": 2,
        "extra_unlisted": "ignored",
    }
    for missing_fact in (
        "event.memo",
        "f.mins_since_sim_swap",
        "f.__unknown_5m",
        "risk_score",
        "event.ts",
        "event.received_at",
        "event.seq",
        "event.customer",
        "event.extra_unlisted",
    ):
        assert eval_leaf(LeafCondition(fact=missing_fact, op=Operator.IS_MISSING, value=None), raw_with_extra, facts) is True
        for op, val in [
            (Operator.EQ, "abc"),
            (Operator.NEQ, "abc"),
            (Operator.GT, 0),
            (Operator.GTE, 0),
            (Operator.LT, 100),
            (Operator.LTE, 100),
            (Operator.IN, ["abc"]),
            (Operator.NOT_IN, ["abc"]),
            (Operator.NOT_IN, []),
            (Operator.CONTAINS_ANY, ["abc"]),
            (Operator.CONTAINS_ANY, [""]),
        ]:
            leaf = LeafCondition(fact=missing_fact, op=op, value=val)
            assert eval_leaf(leaf, raw_with_extra, facts) is False, f"{missing_fact} {op} {val} must be False"
            # Surrounding NOT turns False into True!
            assert eval_condition(NotCondition(**{"not": leaf}), raw_with_extra, facts) is True


def test_empty_string_is_present() -> None:
    raw = _transfer(memo="")
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.IS_MISSING), raw, {}) is False
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.EQ, value=""), raw, {}) is True
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.CONTAINS_ANY, value=[""]), raw, {}) is True


def test_strict_types_bool_vs_int_and_string() -> None:
    raw = _transfer(amount=1)
    facts = {"counterparty.is_new": True}

    # bool != int
    assert eval_leaf(LeafCondition(fact="counterparty.is_new", op=Operator.EQ, value=1), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="counterparty.is_new", op=Operator.NEQ, value=1), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="counterparty.is_new", op=Operator.GTE, value=1), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.EQ, value=True), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.NEQ, value=True), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.EQ, value="1"), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.NEQ, value="1"), raw, facts) is False

    # in / not_in strict type comparison
    assert eval_leaf(LeafCondition(fact="counterparty.is_new", op=Operator.IN, value=[1, "true"]), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="counterparty.is_new", op=Operator.NOT_IN, value=[1, "true"]), raw, facts) is True
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.IN, value=[True, "1"]), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.NOT_IN, value=[True, "1"]), raw, facts) is True
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.IN, value=[True, 1]), raw, facts) is True


def test_large_integers_and_negative_thresholds() -> None:
    huge = 10**25
    raw = _transfer(amount=huge)
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.EQ, value=huge), raw, {}) is True
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.GT, value=huge - 1), raw, {}) is True
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.LT, value=huge + 1), raw, {}) is True
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.GTE, value=-5), raw, {}) is True

    # Negative computed fact (e.g., negative threshold -5)
    facts = {"counterparty.first_seen_days": -3}
    assert eval_leaf(LeafCondition(fact="counterparty.first_seen_days", op=Operator.GT, value=-5), raw, facts) is True
    assert eval_leaf(LeafCondition(fact="counterparty.first_seen_days", op=Operator.LT, value=-5), raw, facts) is False
    assert eval_leaf(LeafCondition(fact="counterparty.first_seen_days", op=Operator.EQ, value=-3), raw, facts) is True


def test_unicode_nfc_bangla_contains_any_and_exact_eq() -> None:
    # 'ড়' can be NFC (U+09DC) or NFD (U+09A1 + U+09BC)
    nfc_word = unicodedata.normalize("NFC", "জরুরি টাকা ধার দাও ড়")
    nfd_needle = unicodedata.normalize("NFD", "টাকা ধার দাও ড়")
    assert nfc_word != nfd_needle

    raw = _transfer(memo=nfc_word)
    assert eval_leaf(
        LeafCondition(fact="event.memo", op=Operator.CONTAINS_ANY, value=[nfd_needle]),
        raw,
        {},
    ) is True

    # Case-insensitive English + Bangla mix
    raw_mix = _transfer(memo="URGENT বিকাশ Cash Out")
    assert eval_leaf(
        LeafCondition(fact="event.memo", op=Operator.CONTAINS_ANY, value=["বিকাশ cash"]),
        raw_mix,
        {},
    ) is True

    # eq is exact: case-sensitive, no trimming
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.EQ, value="urgent বিকাশ cash out"), raw_mix, {}) is False
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.EQ, value="URGENT বিকাশ Cash Out"), raw_mix, {}) is True

    # contains_any on non-string -> False
    assert eval_leaf(LeafCondition(fact="event.amount", op=Operator.CONTAINS_ANY, value=["10000"]), raw_mix, {}) is False


def test_empty_groups_and_empty_arrays() -> None:
    raw = _transfer(memo="hello")
    assert eval_condition(AllCondition(all=[]), raw, {}) is True
    assert eval_condition(AnyCondition(any=[]), raw, {}) is False
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.IN, value=[]), raw, {}) is False
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.NOT_IN, value=[]), raw, {}) is True
    assert eval_leaf(LeafCondition(fact="event.memo", op=Operator.CONTAINS_ANY, value=[]), raw, {}) is False


# ---------------------------------------------------------------------------
# 5. Multi-rule Evaluation, Priority, Stop Short-Circuit & Facts Scope
# ---------------------------------------------------------------------------


def test_multi_rule_priority_severity_dedup_and_stop() -> None:
    raw = _transfer(amount=60000)
    facts = {"f.out_count_10m": 2, "f.failed_logins_45m": 3, "counterparty.is_new": True}

    # Priority ties broken by id ascending codepoint: "R-A" before "R-B"
    ruleset = CompiledRuleset(
        version="R-TEST",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-B",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY),
                stop=False,
            ),
            CompiledRule(
                id="R-A",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="f.out_count_10m", op=Operator.GTE, value=1),
                then=RuleOutcome(decision=Decision.APPROVE, reason=ReasonCode.NONE),
                stop=False,
            ),
            CompiledRule(
                id="R-C",
                priority=20,
                enabled=True,
                when=LeafCondition(fact="f.failed_logins_45m", op=Operator.GTE, value=2),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER, freeze=True),
                stop=False,
            ),
            CompiledRule(
                id="R-D",
                priority=30,
                enabled=True,
                when=LeafCondition(fact="counterparty.is_new", op=Operator.EQ, value=True),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.MULE_ACTIVITY),
                stop=False,
            ),
            CompiledRule(
                id="R-E",
                priority=40,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER),  # duplicate winning reason!
                stop=False,
            ),
        ],
    )

    res = evaluate_ruleset(ruleset, raw, facts)
    assert res.decision == Decision.DECLINE
    assert res.matched_rules == ["R-A", "R-B", "R-C", "R-D", "R-E"]
    # Only winning decision (DECLINE) reasons included, deduplicated preserving order
    assert res.reason_codes == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]
    assert res.freeze is True


def test_reason_codes_only_from_winning_decision() -> None:
    """HOLD(SOCIAL_ENGINEERING_SCAM) + DECLINE(ACCOUNT_TAKEOVER) -> ONLY winning DECLINE reasons."""
    raw = _transfer(amount=60000)
    ruleset = CompiledRuleset(
        version="R-WIN",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R1",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=10000),
                then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.SOCIAL_ENGINEERING_SCAM),
                stop=False,
            ),
            CompiledRule(
                id="R2",
                priority=20,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER),
                stop=False,
            ),
        ],
    )
    res = evaluate_ruleset(ruleset, raw, {})
    assert res.decision == Decision.DECLINE
    assert res.matched_rules == ["R1", "R2"]
    assert res.reason_codes == ["ACCOUNT_TAKEOVER"]
    assert res.freeze is False


def test_stop_short_circuit_still_computes_all_enabled_rules_facts() -> None:
    history = HistoryStore()
    t0 = _dt(23, 20, 0)
    history.append(1, _ts(t0 - timedelta(minutes=15)), EventType.SIM_SWAP, {"type": "SIM_SWAP", "customer": _base_customer("C-1")})
    history.append(2, _ts(t0 - timedelta(minutes=10)), EventType.LOGIN, _login(cid="C-1", success=False))

    raw = _transfer(amount=60000, cid="C-1", first_seen=None)

    ruleset = CompiledRuleset(
        version="R-STOP",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-1",
                priority=10,
                enabled=True,
                when=AllCondition(
                    all=[
                        LeafCondition(fact="f.mins_since_sim_swap", op=Operator.LTE, value=60),
                        LeafCondition(fact="event.amount", op=Operator.GTE, value=50000),
                    ]
                ),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.ACCOUNT_TAKEOVER, freeze=True),
                stop=True,
            ),
            CompiledRule(
                id="R-2",
                priority=20,
                enabled=True,
                when=LeafCondition(fact="f.failed_logins_45m", op=Operator.GTE, value=1),
                then=RuleOutcome(decision=Decision.HOLD, reason=ReasonCode.MULE_ACTIVITY),
                stop=False,
            ),
            CompiledRule(
                id="R-DISABLED",
                priority=5,
                enabled=False,
                when=LeafCondition(fact="f.out_count_10m", op=Operator.GTE, value=0),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.CARD_TESTING),
                stop=True,
            ),
        ],
    )

    facts = compute_required_facts(
        ruleset,
        EventType.TRANSFER,
        raw,
        t0,
        _ts(t0),
        available_balance=80000,
        confirmed_fraud_payees=set(),
        history=history,
    )
    # Must contain facts from R-1 AND R-2 (even though R-1 will stop!), but NOT R-DISABLED and NOT event.amount!
    assert facts == {
        "f.mins_since_sim_swap": 15,
        "f.failed_logins_45m": 1,
    }

    res = evaluate_ruleset(ruleset, raw, facts)
    assert res.decision == Decision.DECLINE
    assert res.matched_rules == ["R-1"]  # R-2 short-circuited!
    assert res.reason_codes == ["ACCOUNT_TAKEOVER"]
    assert res.freeze is True


def test_default_decision_and_all_none_reasons() -> None:
    raw = _transfer(amount=100)
    ruleset = CompiledRuleset(
        version="R-DEF",
        default_decision=Decision.APPROVE,
        default_reason=ReasonCode.NONE,
        rules=[
            CompiledRule(
                id="R-NEVER",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.GT, value=999999),
                then=RuleOutcome(decision=Decision.DECLINE, reason=ReasonCode.CARD_TESTING, freeze=True),
                stop=True,
            ),
        ],
    )
    res = evaluate_ruleset(ruleset, raw, {})
    assert res.decision == Decision.APPROVE
    assert res.reason_codes == ["NONE"]
    assert res.matched_rules == []
    assert res.freeze is False

    # Rule matching with reason=NONE produces ["NONE"]
    ruleset_none = CompiledRuleset(
        version="R-NONE",
        default_decision=Decision.DECLINE,
        default_reason=ReasonCode.MULE_ACTIVITY,
        rules=[
            CompiledRule(
                id="R-ALLOW",
                priority=10,
                enabled=True,
                when=LeafCondition(fact="event.amount", op=Operator.LT, value=500),
                then=RuleOutcome(decision=Decision.APPROVE, reason=ReasonCode.NONE),
                stop=True,
            )
        ],
    )
    res2 = evaluate_ruleset(ruleset_none, raw, {})
    assert res2.decision == Decision.APPROVE
    assert res2.reason_codes == ["NONE"]
    assert res2.matched_rules == ["R-ALLOW"]
    assert res2.freeze is False
