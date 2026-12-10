"""Request parsing, strict 400 validation, and canonical JSON serialization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from app.models import (
    MONEY_TYPES,
    AgeBand,
    EventType,
    EntryMode,
    Rail,
    Segment,
    Verdict,
)

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_VALID_EVENT_TYPES = {e.value for e in EventType}
_VALID_SEGMENTS = {e.value for e in Segment}
_VALID_AGE_BANDS = {e.value for e in AgeBand}
_VALID_RAILS = {e.value for e in Rail}
_VALID_ENTRY_MODES = {e.value for e in EntryMode}
_VALID_VERDICTS = {e.value for e in Verdict}


class RequestValidationError(Exception):
    """Raised when an incoming /decide payload fails HTTP 400 validation."""

    def __init__(self, status_code: int, code: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True, slots=True)
class ValidatedRequest:
    raw: dict[str, Any]
    canonical_json: str
    session_id: str
    seq: int
    event_type: EventType
    ts_dt: datetime
    ts_sec: int


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _req(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise RequestValidationError(400, "MISSING_FIELD")
    return obj[key]


def _req_str(obj: dict[str, Any], key: str, *, non_empty: bool = True) -> str:
    val = _req(obj, key)
    if type(val) is not str:
        raise RequestValidationError(400, "INVALID_FIELD")
    if non_empty and len(val) == 0:
        raise RequestValidationError(400, "INVALID_FIELD")
    return val


def _req_int(obj: dict[str, Any], key: str, *, min_val: int = 0) -> int:
    val = _req(obj, key)
    if type(val) is not int or val < min_val:
        raise RequestValidationError(400, "INVALID_FIELD")
    return val


def _req_bool(obj: dict[str, Any], key: str) -> bool:
    val = _req(obj, key)
    if type(val) is not bool:
        raise RequestValidationError(400, "INVALID_FIELD")
    return val


def _req_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _req(obj, key)
    if type(val) is not dict:
        raise RequestValidationError(400, "INVALID_FIELD")
    return val


def _req_enum(obj: dict[str, Any], key: str, allowed: set[str]) -> str:
    val = _req_str(obj, key)
    if val not in allowed:
        raise RequestValidationError(400, "INVALID_FIELD")
    return val


def _parse_ts(val: Any) -> datetime:
    if type(val) is not str or not _TS_RE.match(val):
        raise RequestValidationError(400, "INVALID_FIELD")
    try:
        return datetime.fromisoformat(val)
    except ValueError as exc:
        raise RequestValidationError(400, "INVALID_FIELD") from exc


def _validate_customer(obj: dict[str, Any]) -> dict[str, Any]:
    cust = _req_dict(obj, "customer")
    _req_str(cust, "id")
    _req_enum(cust, "segment", _VALID_SEGMENTS)
    _req_enum(cust, "age_band", _VALID_AGE_BANDS)
    _req_int(cust, "account_age_days", min_val=0)
    _req_int(cust, "last_active_days", min_val=0)
    _req_int(cust, "avg_monthly_out", min_val=0)
    _req_str(cust, "home_geo")
    return cust


def _validate_optional_memo(obj: dict[str, Any]) -> None:
    if "memo" in obj and obj["memo"] is not None:
        if type(obj["memo"]) is not str:
            raise RequestValidationError(400, "INVALID_FIELD")


def _validate_session_start(obj: dict[str, Any]) -> None:
    cfg = _req_dict(obj, "config")
    _parse_ts(_req(cfg, "night_start"))
    _parse_ts(_req(cfg, "night_end"))
    _req_int(cfg, "hold_capacity_per_hour", min_val=0)
    _req_int(cfg, "gap_timeout_ms", min_val=0)
    accounts = _req(cfg, "accounts")
    if type(accounts) is not list:
        raise RequestValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if type(acc) is not dict:
            raise RequestValidationError(400, "INVALID_FIELD")
        _req_str(acc, "account_id")
        _req_str(acc, "customer_id")
        _req_int(acc, "balance", min_val=0)
    _req_dict(cfg, "rules")


def parse_and_validate(
    raw_body: bytes,
    session_lookup: Callable[[str], Any],
) -> ValidatedRequest:
    """Parse raw request bytes, run all HTTP 400 checks, and build canonical JSON."""
    try:
        text = raw_body.decode("utf-8")
        data = json.loads(text, parse_constant=_reject_non_finite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RequestValidationError(400, "MALFORMED_JSON") from exc

    if type(data) is not dict:
        raise RequestValidationError(400, "MALFORMED_JSON")

    session_id = _req_str(data, "session_id")
    seq = _req_int(data, "seq", min_val=1)
    raw_type = _req_str(data, "type", non_empty=False)
    if raw_type not in _VALID_EVENT_TYPES:
        raise RequestValidationError(400, "UNKNOWN_TYPE")
    event_type = EventType(raw_type)

    ts_dt = _parse_ts(_req(data, "ts"))
    received_dt = _parse_ts(_req(data, "received_at"))
    if received_dt < ts_dt:
        raise RequestValidationError(400, "INVALID_FIELD")

    session = session_lookup(session_id)
    if event_type != EventType.SESSION_START and session is None:
        raise RequestValidationError(400, "UNKNOWN_SESSION")
    if event_type == EventType.SESSION_START and seq != 1:
        raise RequestValidationError(400, "INVALID_FIELD")

    # Event-specific required fields
    cust: dict[str, Any] | None = None
    account_id: str | None = None
    rail: str | None = None
    cp_account_id: str | None = None

    if event_type == EventType.SESSION_START:
        _validate_session_start(data)
    elif event_type == EventType.RULES_UPDATE:
        _req_dict(data, "rules")
    elif event_type == EventType.SESSION_END:
        pass
    elif event_type == EventType.ANALYST_VERDICT:
        _req_int(data, "ref_seq", min_val=1)
        _req_enum(data, "verdict", _VALID_VERDICTS)
    elif event_type == EventType.SIM_SWAP:
        cust = _validate_customer(data)
    elif event_type == EventType.LOGIN:
        cust = _validate_customer(data)
        _req_str(data, "device_id")
        _req_str(data, "geo")
        _req_bool(data, "success")
    elif event_type == EventType.DEVICE_CHANGE:
        cust = _validate_customer(data)
        _req_str(data, "old_device_id")
        _req_str(data, "new_device_id")
    elif event_type == EventType.PASSWORD_RESET:
        cust = _validate_customer(data)
        _req_str(data, "device_id")
        _req_str(data, "method")
    elif event_type == EventType.BENEFICIARY_ADD:
        cust = _validate_customer(data)
        ben = _req_dict(data, "beneficiary")
        _req_str(ben, "account_id")
        _req_str(ben, "bank")
        _req_str(ben, "name")
    elif event_type == EventType.SALARY_CREDIT:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        _req_str(data, "source")
    elif event_type == EventType.REMITTANCE_IN:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        _req_str(data, "source_country")
    elif event_type == EventType.BILL_PAY:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        _req_str(data, "biller_category")
    elif event_type == EventType.MFS_CASHOUT:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        _req_str(data, "agent_id")
        _req_str(data, "geo")
        _validate_optional_memo(data)
    elif event_type == EventType.CARD_TXN:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        _req_str(data, "card_id")
        _req_enum(data, "entry_mode", _VALID_ENTRY_MODES)
        merch = _req_dict(data, "merchant")
        _req_str(merch, "id")
        _req_str(merch, "category")
        _req_str(merch, "country")
    elif event_type == EventType.TRANSFER:
        cust = _validate_customer(data)
        account_id = _req_str(data, "account_id")
        _req_int(data, "amount", min_val=1)
        rail = _req_enum(data, "rail", _VALID_RAILS)
        _req_str(data, "device_id")
        _req_str(data, "geo")
        _validate_optional_memo(data)
        cp = _req_dict(data, "counterparty")
        cp_account_id = _req_str(cp, "account_id")
        _req_str(cp, "bank")
        _req_str(cp, "name")
        if "first_seen" not in cp:
            raise RequestValidationError(400, "MISSING_FIELD")
        fs = cp["first_seen"]
        if fs is not None:
            if type(fs) is not str or not _DATE_RE.match(fs):
                raise RequestValidationError(400, "INVALID_FIELD")
            try:
                date.fromisoformat(fs)
            except ValueError as exc:
                raise RequestValidationError(400, "INVALID_FIELD") from exc

    # Account checks for money events against initialized session
    if event_type in MONEY_TYPES and session is not None:
        assert account_id is not None and cust is not None
        accounts = session.accounts
        if account_id not in accounts:
            raise RequestValidationError(400, "UNKNOWN_ACCOUNT")
        if event_type == EventType.TRANSFER and rail == Rail.INTERNAL.value:
            if cp_account_id not in accounts:
                raise RequestValidationError(400, "UNKNOWN_ACCOUNT")
        if accounts[account_id].customer_id != cust["id"]:
            raise RequestValidationError(400, "INVALID_FIELD")

    canonical_data = {k: v for k, v in data.items() if k != "received_at"}
    canonical_json = json.dumps(
        canonical_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return ValidatedRequest(
        raw=data,
        canonical_json=canonical_json,
        session_id=session_id,
        seq=seq,
        event_type=event_type,
        ts_dt=ts_dt,
        ts_sec=int(ts_dt.timestamp()),
    )
