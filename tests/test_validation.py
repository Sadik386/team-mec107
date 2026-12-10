"""Exhaustive HTTP 400 validation matrix and canonicalization tests."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import pytest

from app.validation import RequestValidationError, parse_and_validate


@dataclass
class _DummyAccount:
    account_id: str
    customer_id: str
    balance: int


@dataclass
class _DummySession:
    accounts: dict[str, _DummyAccount]


def _make_session() -> _DummySession:
    return _DummySession(
        accounts={
            "A-101": _DummyAccount("A-101", "C-101", 100000),
            "A-102": _DummyAccount("A-102", "C-102", 50000),
        }
    )


def _lookup_existing(session_id: str) -> _DummySession | None:
    if session_id == "S-1":
        return _make_session()
    return None


def _customer(cid: str = "C-101") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 0,
        "avg_monthly_out": 0,
        "home_geo": "Dhaka",
    }


def _base_envelope(event_type: str, seq: int = 2, session_id: str = "S-1") -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": event_type,
        "ts": "2026-12-10T22:40:00+06:00",
        "received_at": "2026-12-10T22:40:00+06:00",
    }


def _session_start_payload(session_id: str = "S-NEW") -> dict[str, Any]:
    ev = _base_envelope("SESSION_START", seq=1, session_id=session_id)
    ev["config"] = {
        "night_start": "2026-12-10T22:00:00+06:00",
        "night_end": "2026-12-11T04:00:00+06:00",
        "hold_capacity_per_hour": 5,
        "gap_timeout_ms": 1500,
        "accounts": [
            {"account_id": "A-101", "customer_id": "C-101", "balance": 100000},
            {"account_id": "A-102", "customer_id": "C-102", "balance": 0},
        ],
        "rules": {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [],
        },
    }
    return ev


def _transfer_payload(**overrides: Any) -> dict[str, Any]:
    ev = _base_envelope("TRANSFER", seq=2)
    ev.update(
        {
            "customer": _customer(),
            "account_id": "A-101",
            "amount": 5000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {
                "account_id": "X-999",
                "bank": "Pubali Bank",
                "name": "Receiver",
                "first_seen": None,
            },
            "memo": "rent",
        }
    )
    ev.update(overrides)
    return ev


def _validate(payload: dict[str, Any], lookup=_lookup_existing):
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return parse_and_validate(raw, lookup)


def _assert_400(raw_or_dict: bytes | dict[str, Any], expected_code: str, lookup=_lookup_existing) -> None:
    raw = (
        raw_or_dict
        if isinstance(raw_or_dict, bytes)
        else json.dumps(raw_or_dict, ensure_ascii=False).encode("utf-8")
    )
    with pytest.raises(RequestValidationError) as exc_info:
        parse_and_validate(raw, lookup)
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == expected_code


# ---------------------------------------------------------------------------
# 1. MALFORMED_JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"",
        b"{",
        b'{"session_id": "S-1",}',
        b'{"session_id": "S-1", "amount": NaN}',
        b'{"session_id": "S-1", "amount": Infinity}',
        b'{"session_id": "S-1", "amount": -Infinity}',
        b"[]",
        b'[{"session_id": "S-1"}]',
        b'"just a string"',
        b"12345",
        b"true",
        b"null",
        b"\xff\xfe\xfd",
        b'{"memo": "\x80\x81"}',
    ],
)
def test_malformed_json_cases(raw_bytes: bytes) -> None:
    _assert_400(raw_bytes, "MALFORMED_JSON")


# ---------------------------------------------------------------------------
# 2. Envelope: MISSING_FIELD, UNKNOWN_TYPE, UNKNOWN_SESSION, INVALID_FIELD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["session_id", "seq", "type", "ts", "received_at"])
def test_missing_or_null_envelope_fields(field: str) -> None:
    ev = _base_envelope("SESSION_END")
    del ev[field]
    _assert_400(ev, "MISSING_FIELD")

    ev_null = _base_envelope("SESSION_END")
    ev_null[field] = None
    _assert_400(ev_null, "MISSING_FIELD")


@pytest.mark.parametrize("bad_type", ["", "WIRE_TRANSFER", "transfer", "UNKNOWN", "HOLD"])
def test_unknown_type(bad_type: str) -> None:
    ev = _base_envelope(bad_type)
    _assert_400(ev, "UNKNOWN_TYPE")


def test_unknown_session_on_non_start() -> None:
    for et in ("SESSION_END", "RULES_UPDATE", "SIM_SWAP", "TRANSFER"):
        ev = _base_envelope(et, seq=2, session_id="S-DOES-NOT-EXIST")
        _assert_400(ev, "UNKNOWN_SESSION")


def test_session_start_seq_must_be_one() -> None:
    ev = _session_start_payload()
    ev["seq"] = 2
    _assert_400(ev, "INVALID_FIELD")


def test_received_at_before_ts_is_invalid() -> None:
    ev = _base_envelope("SESSION_END")
    ev["ts"] = "2026-12-10T22:40:01+06:00"
    ev["received_at"] = "2026-12-10T22:40:00+06:00"
    _assert_400(ev, "INVALID_FIELD")


def test_received_at_equal_or_after_ts_is_valid() -> None:
    ev = _base_envelope("SESSION_END")
    res = _validate(ev)
    assert res.seq == 2
    ev["received_at"] = "2026-12-10T22:45:00+06:00"
    res2 = _validate(ev)
    assert res2.seq == 2


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-12-10T22:40:00Z",
        "2026-12-10T22:40:00+00:00",
        "2026-12-10T22:40:00.123+06:00",
        "2026-12-10 22:40:00+06:00",
        "2026-02-30T22:40:00+06:00",
        "not-a-timestamp",
        1700000000,
    ],
)
def test_bad_timestamps(bad_ts: Any) -> None:
    ev = _base_envelope("SESSION_END")
    ev["ts"] = bad_ts
    _assert_400(ev, "INVALID_FIELD")


def test_bool_and_float_rejected_where_int_required() -> None:
    # seq=True (bool is a subclass of int in Python!)
    ev = _base_envelope("SESSION_END")
    ev["seq"] = True
    _assert_400(ev, "INVALID_FIELD")

    ev["seq"] = 2.0
    _assert_400(ev, "INVALID_FIELD")

    ev["seq"] = 0
    _assert_400(ev, "INVALID_FIELD")

    ev["seq"] = -1
    _assert_400(ev, "INVALID_FIELD")

    # amount=True, False, 1.5, 0, -5
    for bad_amt in (True, False, 100.0, 0, -5, "500"):
        tr = _transfer_payload(amount=bad_amt)
        _assert_400(tr, "INVALID_FIELD")

    # customer ints with bool or negative
    for cfield in ("account_age_days", "last_active_days", "avg_monthly_out"):
        tr = _transfer_payload()
        tr["customer"][cfield] = True
        _assert_400(tr, "INVALID_FIELD")
        tr["customer"][cfield] = -1
        _assert_400(tr, "INVALID_FIELD")

    # session_start config ints
    for cfg_field in ("hold_capacity_per_hour", "gap_timeout_ms"):
        ss = _session_start_payload()
        ss["config"][cfg_field] = False
        _assert_400(ss, "INVALID_FIELD")
        ss["config"][cfg_field] = -1
        _assert_400(ss, "INVALID_FIELD")

    ss = _session_start_payload()
    ss["config"]["accounts"][0]["balance"] = True
    _assert_400(ss, "INVALID_FIELD")
    ss["config"]["accounts"][0]["balance"] = -10
    _assert_400(ss, "INVALID_FIELD")

    # ANALYST_VERDICT ref_seq=True / 0
    av = _base_envelope("ANALYST_VERDICT")
    av["ref_seq"] = True
    av["verdict"] = "FRAUD"
    _assert_400(av, "INVALID_FIELD")
    av["ref_seq"] = 0
    _assert_400(av, "INVALID_FIELD")


# ---------------------------------------------------------------------------
# 3. counterparty.first_seen matrix
# ---------------------------------------------------------------------------


def test_counterparty_first_seen_matrix() -> None:
    # Missing key -> 400 MISSING_FIELD
    tr_missing = _transfer_payload()
    del tr_missing["counterparty"]["first_seen"]
    _assert_400(tr_missing, "MISSING_FIELD")

    # Explicit null -> VALID
    tr_null = _transfer_payload()
    tr_null["counterparty"]["first_seen"] = None
    assert _validate(tr_null).event_type.value == "TRANSFER"

    # Valid YYYY-MM-DD -> VALID
    tr_valid = _transfer_payload()
    tr_valid["counterparty"]["first_seen"] = "2026-06-15"
    assert _validate(tr_valid).event_type.value == "TRANSFER"

    # Invalid dates / types -> 400 INVALID_FIELD
    for bad_fs in (
        "2026-02-30",
        "2026-13-01",
        "2026/06/15",
        "2026-06-15T00:00:00+06:00",
        "",
        20260615,
        True,
    ):
        tr_bad = _transfer_payload()
        tr_bad["counterparty"]["first_seen"] = bad_fs
        _assert_400(tr_bad, "INVALID_FIELD")


# ---------------------------------------------------------------------------
# 4. Enums, optional memo, extra unknown fields, all 15 event types
# ---------------------------------------------------------------------------


def test_bad_enums() -> None:
    tr = _transfer_payload(rail="SWIFT")
    _assert_400(tr, "INVALID_FIELD")

    tr = _transfer_payload()
    tr["customer"]["segment"] = "VIP"
    _assert_400(tr, "INVALID_FIELD")

    tr = _transfer_payload()
    tr["customer"]["age_band"] = "60-70"
    _assert_400(tr, "INVALID_FIELD")

    card = _base_envelope("CARD_TXN")
    card.update(
        {
            "customer": _customer(),
            "account_id": "A-101",
            "amount": 500,
            "card_id": "CARD-1",
            "entry_mode": "ATM",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        }
    )
    _assert_400(card, "INVALID_FIELD")

    av = _base_envelope("ANALYST_VERDICT")
    av.update({"ref_seq": 2, "verdict": "MAYBE"})
    _assert_400(av, "INVALID_FIELD")


def test_login_success_must_be_bool() -> None:
    ev = _base_envelope("LOGIN")
    ev.update({"customer": _customer(), "device_id": "D-1", "geo": "Dhaka", "success": 1})
    _assert_400(ev, "INVALID_FIELD")
    ev["success"] = "true"
    _assert_400(ev, "INVALID_FIELD")
    ev["success"] = False
    assert _validate(ev).event_type.value == "LOGIN"


def test_optional_memo_and_extra_fields() -> None:
    # Absent memo -> valid
    tr = _transfer_payload()
    del tr["memo"]
    assert _validate(tr).event_type.value == "TRANSFER"

    # Null memo -> valid
    tr["memo"] = None
    assert _validate(tr).event_type.value == "TRANSFER"

    # Empty string memo -> valid
    tr["memo"] = ""
    assert _validate(tr).event_type.value == "TRANSFER"

    # Non-string memo -> INVALID_FIELD
    tr["memo"] = 123
    _assert_400(tr, "INVALID_FIELD")

    # Extra unknown fields must be ignored (allowed)
    tr["memo"] = "জরুরি সাহায্য"
    tr["extra_unlisted_field"] = {"foo": [1, 2, 3]}
    res = _validate(tr)
    assert "জরুরি সাহায্য" in res.canonical_json


def test_all_event_types_valid_and_missing_field_checks() -> None:
    valid_payloads: list[tuple[dict[str, Any], list[str]]] = [
        (_session_start_payload(), ["config"]),
        ({**_base_envelope("RULES_UPDATE"), "rules": {"version": "R-2", "default": {}, "rules": []}}, ["rules"]),
        (_base_envelope("SESSION_END"), []),
        ({**_base_envelope("ANALYST_VERDICT"), "ref_seq": 2, "verdict": "LEGIT"}, ["ref_seq", "verdict"]),
        ({**_base_envelope("SIM_SWAP"), "customer": _customer()}, ["customer"]),
        (
            {**_base_envelope("LOGIN"), "customer": _customer(), "device_id": "D-1", "geo": "Dhaka", "success": True},
            ["customer", "device_id", "geo", "success"],
        ),
        (
            {**_base_envelope("DEVICE_CHANGE"), "customer": _customer(), "old_device_id": "D-1", "new_device_id": "D-2"},
            ["customer", "old_device_id", "new_device_id"],
        ),
        (
            {**_base_envelope("PASSWORD_RESET"), "customer": _customer(), "device_id": "D-1", "method": "SMS_OTP"},
            ["customer", "device_id", "method"],
        ),
        (
            {
                **_base_envelope("BENEFICIARY_ADD"),
                "customer": _customer(),
                "beneficiary": {"account_id": "X-1", "bank": "EBL", "name": "Test"},
            },
            ["customer", "beneficiary"],
        ),
        (
            {**_base_envelope("SALARY_CREDIT"), "customer": _customer(), "account_id": "A-101", "amount": 50000, "source": "ACME"},
            ["customer", "account_id", "amount", "source"],
        ),
        (
            {
                **_base_envelope("REMITTANCE_IN"),
                "customer": _customer(),
                "account_id": "A-101",
                "amount": 20000,
                "source_country": "UAE",
            },
            ["customer", "account_id", "amount", "source_country"],
        ),
        (
            {
                **_base_envelope("BILL_PAY"),
                "customer": _customer(),
                "account_id": "A-101",
                "amount": 1500,
                "biller_category": "ELECTRICITY",
            },
            ["customer", "account_id", "amount", "biller_category"],
        ),
        (
            {
                **_base_envelope("MFS_CASHOUT"),
                "customer": _customer(),
                "account_id": "A-101",
                "amount": 3000,
                "agent_id": "AG-1",
                "geo": "Dhaka",
            },
            ["customer", "account_id", "amount", "agent_id", "geo"],
        ),
        (
            {
                **_base_envelope("CARD_TXN"),
                "customer": _customer(),
                "account_id": "A-101",
                "amount": 100,
                "card_id": "CARD-1",
                "entry_mode": "ONLINE",
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            },
            ["customer", "account_id", "amount", "card_id", "entry_mode", "merchant"],
        ),
        (_transfer_payload(), ["customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty"]),
    ]

    for payload, req_fields in valid_payloads:
        assert _validate(payload).event_type.value == payload["type"]
        for field in req_fields:
            mutated = copy.deepcopy(payload)
            del mutated[field]
            _assert_400(mutated, "MISSING_FIELD")


# ---------------------------------------------------------------------------
# 5. UNKNOWN_ACCOUNT and customer-account ownership
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        _transfer_payload(account_id="A-999"),
        {
            **_base_envelope("MFS_CASHOUT"),
            "customer": _customer(),
            "account_id": "A-999",
            "amount": 1000,
            "agent_id": "AG-1",
            "geo": "Dhaka",
        },
        {
            **_base_envelope("BILL_PAY"),
            "customer": _customer(),
            "account_id": "A-999",
            "amount": 1000,
            "biller_category": "GAS",
        },
        {
            **_base_envelope("CARD_TXN"),
            "customer": _customer(),
            "account_id": "A-999",
            "amount": 1000,
            "card_id": "CARD-1",
            "entry_mode": "POS",
            "merchant": {"id": "M-1", "category": "FUEL", "country": "BD"},
        },
        {
            **_base_envelope("SALARY_CREDIT"),
            "customer": _customer(),
            "account_id": "A-999",
            "amount": 1000,
            "source": "Employer",
        },
        {
            **_base_envelope("REMITTANCE_IN"),
            "customer": _customer(),
            "account_id": "A-999",
            "amount": 1000,
            "source_country": "UK",
        },
    ],
)
def test_unknown_sender_account(payload: dict[str, Any]) -> None:
    _assert_400(payload, "UNKNOWN_ACCOUNT")


def test_internal_transfer_counterparty_unknown_vs_known() -> None:
    # INTERNAL to unknown account -> UNKNOWN_ACCOUNT
    tr_bad = _transfer_payload(rail="INTERNAL")
    tr_bad["counterparty"]["account_id"] = "X-999"
    _assert_400(tr_bad, "UNKNOWN_ACCOUNT")

    # INTERNAL to known A-102 -> valid
    tr_ok = _transfer_payload(rail="INTERNAL")
    tr_ok["counterparty"]["account_id"] = "A-102"
    assert _validate(tr_ok).event_type.value == "TRANSFER"

    # NPSB to external X-999 -> valid
    tr_ext = _transfer_payload(rail="NPSB")
    tr_ext["counterparty"]["account_id"] = "X-999"
    assert _validate(tr_ext).event_type.value == "TRANSFER"


def test_customer_id_mismatch_with_account_owner() -> None:
    tr = _transfer_payload(account_id="A-101")
    tr["customer"]["id"] = "C-102"  # A-101 belongs to C-101
    _assert_400(tr, "INVALID_FIELD")


def test_canonical_json_key_order_independent() -> None:
    p1 = {"session_id": "S-1", "seq": 2, "type": "SESSION_END", "ts": "2026-12-10T22:40:00+06:00", "received_at": "2026-12-10T22:40:00+06:00"}
    p2 = {"received_at": "2026-12-10T22:40:00+06:00", "ts": "2026-12-10T22:40:00+06:00", "type": "SESSION_END", "seq": 2, "session_id": "S-1"}
    r1 = _validate(p1)
    r2 = _validate(p2)
    assert r1.canonical_json == r2.canonical_json


# ---------------------------------------------------------------------------
# 6. HTTP-level check: 400 does NOT consume seq or mutate state
# ---------------------------------------------------------------------------


async def test_http_400_does_not_consume_seq_or_change_state() -> None:
    import httpx
    from app.main import create_app
    from tests.conftest import StubRuleCompiler

    app = create_app(compiler=StubRuleCompiler())
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Start session S-400
            ss = _session_start_payload("S-400")
            r1 = await client.post("/decide", json=ss)
            assert r1.status_code == 200

            # Send invalid seq=2 requests (amount=0, missing first_seen, unknown account, malformed JSON)
            bad_amount = _transfer_payload(session_id="S-400", seq=2, amount=0)
            r_bad1 = await client.post("/decide", json=bad_amount)
            assert r_bad1.status_code == 400 and r_bad1.json() == {"error": "INVALID_FIELD"}

            bad_fs = _transfer_payload(session_id="S-400", seq=2)
            del bad_fs["counterparty"]["first_seen"]
            r_bad2 = await client.post("/decide", json=bad_fs)
            assert r_bad2.status_code == 400 and r_bad2.json() == {"error": "MISSING_FIELD"}

            bad_acc = _transfer_payload(session_id="S-400", seq=2, account_id="A-NOPE")
            r_bad3 = await client.post("/decide", json=bad_acc)
            assert r_bad3.status_code == 400 and r_bad3.json() == {"error": "UNKNOWN_ACCOUNT"}

            r_bad4 = await client.post(
                "/decide",
                content=b'{"session_id":"S-400","seq":2,"amount":NaN}',
                headers={"content-type": "application/json"},
            )
            assert r_bad4.status_code == 400 and r_bad4.json() == {"error": "MALFORMED_JSON"}

            # Verify balance and history are completely untouched after all 400s
            sess = app.state.manager.get_session("S-400")
            assert sess is not None
            assert sess.accounts["A-101"].balance == 100000
            assert len(sess.history.records) == 1

            # Now send a VALID event with the SAME seq=2 -> MUST succeed (not 409!)
            valid_seq2 = _transfer_payload(session_id="S-400", seq=2, amount=7000)
            r_ok = await client.post("/decide", json=valid_seq2)
            assert r_ok.status_code == 200
            assert r_ok.json()["decision"] == "APPROVE"
            assert r_ok.json()["balance_after"] == 93000
            assert [rec.seq for rec in sess.history.records] == [1, 2]
    finally:
        await app.state.manager.close()
