"""Session history store, 8 built-in facts, and all 49 concrete f.* features."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable

from app.models import (
    BUILT_IN_FACTS,
    DEFINED_FEATURES,
    MONEY_OUT_TYPES,
    CompiledRuleset,
    EventType,
    iter_leaves,
)

_MISSING = object()
_OUTGOING_TYPES: frozenset[EventType] = frozenset(
    {EventType.TRANSFER, EventType.MFS_CASHOUT, EventType.CARD_TXN, EventType.BILL_PAY}
)


def get_path(obj: dict[str, Any], path: str) -> Any:
    """Resolve a dotted field path on a raw event dict without indexing lists."""
    cur: Any = obj
    for part in path.split("."):
        if type(cur) is not dict or part not in cur:
            return _MISSING
        cur = cur[part]
    if cur is None:
        return _MISSING
    return cur


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    seq: int
    ts_sec: int
    event_type: EventType
    raw: dict[str, Any]


@dataclass(slots=True)
class IndexedBucket:
    records: list[HistoryRecord] = field(default_factory=list)
    timestamps: list[int] = field(default_factory=list)

    def append(self, rec: HistoryRecord) -> None:
        self.records.append(rec)
        self.timestamps.append(rec.ts_sec)

    def slice_window(self, min_ts_sec: int) -> list[HistoryRecord]:
        idx = bisect_left(self.timestamps, min_ts_sec)
        return self.records[idx:]


class HistoryStore:
    """Append-only per-session event history indexed by entity keys."""

    def __init__(self) -> None:
        self.records: list[HistoryRecord] = []
        self.by_account: dict[str, IndexedBucket] = {}
        self.by_customer: dict[str, IndexedBucket] = {}
        self.by_card: dict[str, IndexedBucket] = {}
        self.by_device: dict[str, IndexedBucket] = {}
        self.by_counterparty: dict[str, IndexedBucket] = {}

    def _add(self, index: dict[str, IndexedBucket], key: Any, rec: HistoryRecord) -> None:
        if key is _MISSING or key is None or type(key) is list or type(key) is dict:
            return
        bucket = index.get(key)
        if bucket is None:
            bucket = IndexedBucket()
            index[key] = bucket
        bucket.append(rec)

    def append(self, seq: int, ts_sec: int, event_type: EventType, raw: dict[str, Any]) -> None:
        rec = HistoryRecord(seq=seq, ts_sec=ts_sec, event_type=event_type, raw=raw)
        self.records.append(rec)
        self._add(self.by_account, get_path(raw, "account_id"), rec)
        self._add(self.by_customer, get_path(raw, "customer.id"), rec)
        self._add(self.by_card, get_path(raw, "card_id"), rec)
        self._add(self.by_device, get_path(raw, "device_id"), rec)
        self._add(self.by_counterparty, get_path(raw, "counterparty.account_id"), rec)

    def get_bucket(self, key_path: str, key_val: Any) -> IndexedBucket | None:
        if key_path == "account_id":
            return self.by_account.get(key_val)
        if key_path == "customer.id":
            return self.by_customer.get(key_val)
        if key_path == "card_id":
            return self.by_card.get(key_val)
        if key_path == "device_id":
            return self.by_device.get(key_val)
        if key_path == "counterparty.account_id":
            return self.by_counterparty.get(key_val)
        return None


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    kind: str  # "count", "sum", "max", "distinct", "mins_since", "latest_field"
    event_types: frozenset[EventType]
    key_path: str
    window_min: int | None = None
    include_current: bool = False
    value_path: str | None = None
    predicate: Callable[[dict[str, Any]], bool] | None = None


def _is_failed_login(raw: dict[str, Any]) -> bool:
    return raw.get("success") is False


def _is_success_login(raw: dict[str, Any]) -> bool:
    return raw.get("success") is True


def _amount_gte_10000(raw: dict[str, Any]) -> bool:
    amt = raw.get("amount")
    return type(amt) is int and amt >= 10000


def _amount_lte_100(raw: dict[str, Any]) -> bool:
    amt = raw.get("amount")
    return type(amt) is int and amt <= 100


def _cp_first_seen_missing(raw: dict[str, Any]) -> bool:
    return get_path(raw, "counterparty.first_seen") is _MISSING


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        "distinct", frozenset({EventType.MFS_CASHOUT}), "account_id", 90, True, "agent_id"
    ),
    "f.bills_20m": FeatureSpec(
        "count", frozenset({EventType.BILL_PAY}), "account_id", 20, False
    ),
    "f.card_30m": FeatureSpec(
        "count", frozenset({EventType.CARD_TXN}), "card_id", 30, False
    ),
    "f.card_cnt_5m": FeatureSpec(
        "count", frozenset({EventType.CARD_TXN}), "card_id", 5, False
    ),
    "f.card_count_10m": FeatureSpec(
        "count", frozenset({EventType.CARD_TXN}), "card_id", 10, False
    ),
    "f.card_max_120m": FeatureSpec(
        "max", frozenset({EventType.CARD_TXN}), "card_id", 120, True, "amount"
    ),
    "f.card_max_30m": FeatureSpec(
        "max", frozenset({EventType.CARD_TXN}), "card_id", 30, False, "amount"
    ),
    "f.card_txn_15m": FeatureSpec(
        "count", frozenset({EventType.CARD_TXN}), "card_id", 15, False
    ),
    "f.cash_count_60m": FeatureSpec(
        "count", frozenset({EventType.MFS_CASHOUT}), "customer.id", 60, False
    ),
    "f.cash_max_45m": FeatureSpec(
        "max", frozenset({EventType.MFS_CASHOUT}), "account_id", 45, False, "amount"
    ),
    "f.cashouts_10m": FeatureSpec(
        "count", frozenset({EventType.MFS_CASHOUT}), "account_id", 10, False
    ),
    "f.cp_senders_30m": FeatureSpec(
        "distinct", frozenset({EventType.TRANSFER}), "counterparty.account_id", 30, True, "account_id"
    ),
    "f.cust_amt_60m": FeatureSpec(
        "sum", frozenset({EventType.TRANSFER, EventType.LOGIN}), "customer.id", 60, False, "amount"
    ),
    "f.dev_big_60m": FeatureSpec(
        "count",
        frozenset({EventType.TRANSFER, EventType.MFS_CASHOUT}),
        "device_id",
        60,
        False,
        predicate=_amount_gte_10000,
    ),
    "f.dev_fail_30m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "device_id", 30, False, predicate=_is_failed_login
    ),
    "f.dev_people_60m": FeatureSpec(
        "distinct",
        frozenset({EventType.LOGIN, EventType.TRANSFER}),
        "device_id",
        60,
        False,
        "customer.id",
    ),
    "f.devices_60m": FeatureSpec(
        "distinct", frozenset({EventType.LOGIN}), "customer.id", 60, False, "device_id"
    ),
    "f.failed_25m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "customer.id", 25, False, predicate=_is_failed_login
    ),
    "f.failed_logins_20m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "customer.id", 20, False, predicate=_is_failed_login
    ),
    "f.failed_logins_30m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "customer.id", 30, False, predicate=_is_failed_login
    ),
    "f.failed_logins_45m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "customer.id", 45, False, predicate=_is_failed_login
    ),
    "f.failed_logins_60m": FeatureSpec(
        "count", frozenset({EventType.LOGIN}), "customer.id", 60, False, predicate=_is_failed_login
    ),
    "f.last_memo": FeatureSpec(
        "latest_field", frozenset({EventType.TRANSFER}), "account_id", value_path="memo"
    ),
    "f.last_out_memo": FeatureSpec(
        "latest_field",
        frozenset({EventType.TRANSFER, EventType.MFS_CASHOUT}),
        "account_id",
        value_path="memo",
    ),
    "f.last_reset_method": FeatureSpec(
        "latest_field", frozenset({EventType.PASSWORD_RESET}), "customer.id", value_path="method"
    ),
    "f.mins_since_device_change": FeatureSpec(
        "mins_since", frozenset({EventType.DEVICE_CHANGE}), "customer.id"
    ),
    "f.mins_since_fail": FeatureSpec(
        "mins_since", frozenset({EventType.LOGIN}), "customer.id", predicate=_is_failed_login
    ),
    "f.mins_since_login": FeatureSpec(
        "mins_since", frozenset({EventType.LOGIN}), "customer.id", predicate=_is_success_login
    ),
    "f.mins_since_out": FeatureSpec("mins_since", _OUTGOING_TYPES, "account_id"),
    "f.mins_since_reset": FeatureSpec(
        "mins_since", frozenset({EventType.PASSWORD_RESET}), "customer.id"
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        "mins_since", frozenset({EventType.SIM_SWAP}), "customer.id"
    ),
    "f.new_device": FeatureSpec(
        "latest_field",
        frozenset({EventType.DEVICE_CHANGE}),
        "customer.id",
        value_path="new_device_id",
    ),
    "f.out_cnt_60m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 60, False),
    "f.out_count_10m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 10, False),
    "f.out_count_15m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 15, False),
    "f.out_count_20m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 20, False),
    "f.out_count_25m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 25, False),
    "f.out_count_30m": FeatureSpec("count", _OUTGOING_TYPES, "account_id", 30, False),
    "f.out_new_sum_90m": FeatureSpec(
        "sum",
        frozenset({EventType.TRANSFER}),
        "account_id",
        90,
        False,
        "amount",
        predicate=_cp_first_seen_missing,
    ),
    "f.out_sum_30m_inc": FeatureSpec("sum", _OUTGOING_TYPES, "account_id", 30, True, "amount"),
    "f.out_sum_15m": FeatureSpec("sum", _OUTGOING_TYPES, "account_id", 15, False, "amount"),
    "f.out_sum_30m": FeatureSpec("sum", _OUTGOING_TYPES, "account_id", 30, False, "amount"),
    "f.out_sum_60m": FeatureSpec("sum", _OUTGOING_TYPES, "account_id", 60, False, "amount"),
    "f.out_sum_90m": FeatureSpec("sum", _OUTGOING_TYPES, "account_id", 90, False, "amount"),
    "f.payers_60m": FeatureSpec(
        "distinct", frozenset({EventType.TRANSFER}), "counterparty.account_id", 60, False, "account_id"
    ),
    "f.senders_15m": FeatureSpec(
        "distinct", frozenset({EventType.TRANSFER}), "counterparty.account_id", 15, True, "account_id"
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        "distinct", frozenset({EventType.TRANSFER}), "counterparty.account_id", 60, True, "account_id"
    ),
    "f.small_card_10m": FeatureSpec(
        "count", frozenset({EventType.CARD_TXN}), "card_id", 10, False, predicate=_amount_lte_100
    ),
    "f.tr_max_60m": FeatureSpec(
        "max", frozenset({EventType.TRANSFER}), "account_id", 60, False, "amount"
    ),
}


def compute_builtin_fact(
    name: str,
    event_type: EventType,
    raw: dict[str, Any],
    ts_dt: datetime,
    ts_sec: int,
    available_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: HistoryStore,
) -> Any:
    """Compute one of the 8 built-in facts, returning None if missing/not applicable."""
    if name == "account.balance":
        return available_balance if event_type in MONEY_OUT_TYPES else None

    if name == "txn.hour":
        return ts_dt.hour if event_type in MONEY_OUT_TYPES else None

    if name == "txn.geo_is_home":
        if event_type not in MONEY_OUT_TYPES:
            return None
        geo = get_path(raw, "geo")
        home = get_path(raw, "customer.home_geo")
        if geo is _MISSING or home is _MISSING:
            return None
        return geo == home

    if name == "txn.amount_pct_of_monthly_avg":
        if event_type not in MONEY_OUT_TYPES:
            return None
        amt = get_path(raw, "amount")
        avg = get_path(raw, "customer.avg_monthly_out")
        if type(amt) is not int or type(avg) is not int:
            return None
        return (amt * 100) // max(1, avg)

    if name == "counterparty.is_new":
        if event_type != EventType.TRANSFER:
            return None
        return get_path(raw, "counterparty.first_seen") is _MISSING

    if name == "counterparty.first_seen_days":
        if event_type != EventType.TRANSFER:
            return None
        fs = get_path(raw, "counterparty.first_seen")
        if fs is _MISSING or type(fs) is not str:
            return None
        return (ts_dt.date() - date.fromisoformat(fs)).days

    if name == "counterparty.confirmed_fraud":
        if event_type != EventType.TRANSFER:
            return None
        cp_id = get_path(raw, "counterparty.account_id")
        if cp_id is _MISSING:
            return None
        return cp_id in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        if event_type != EventType.TRANSFER:
            return None
        cust_id = get_path(raw, "customer.id")
        cp_id = get_path(raw, "counterparty.account_id")
        if cust_id is _MISSING or cp_id is _MISSING:
            return None
        bucket = history.by_customer.get(cust_id)
        if bucket is None:
            return None
        for rec in reversed(bucket.records):
            if rec.event_type == EventType.BENEFICIARY_ADD:
                if get_path(rec.raw, "beneficiary.account_id") == cp_id:
                    return (ts_sec - rec.ts_sec) // 60
        return None

    return None


def compute_feature(
    name: str,
    event_type: EventType,
    raw: dict[str, Any],
    ts_sec: int,
    history: HistoryStore,
) -> Any:
    """Compute one of the 49 concrete f.* features, returning None if missing."""
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return None

    key_val = get_path(raw, spec.key_path)
    if key_val is _MISSING or type(key_val) is list or type(key_val) is dict:
        return None

    bucket = history.get_bucket(spec.key_path, key_val)

    def _matches(et: EventType, r: dict[str, Any]) -> bool:
        if et not in spec.event_types:
            return False
        if spec.predicate is not None and not spec.predicate(r):
            return False
        return True

    if spec.kind == "latest_field":
        if bucket is None:
            return None
        for rec in reversed(bucket.records):
            if _matches(rec.event_type, rec.raw):
                val = get_path(rec.raw, spec.value_path or "")
                return None if val is _MISSING else val
        return None

    if spec.kind == "mins_since":
        if bucket is None:
            return None
        for rec in reversed(bucket.records):
            if _matches(rec.event_type, rec.raw):
                return (ts_sec - rec.ts_sec) // 60
        return None

    assert spec.window_min is not None
    min_ts = ts_sec - spec.window_min * 60
    candidates = bucket.slice_window(min_ts) if bucket is not None else []

    if spec.kind == "count":
        cnt = 0
        for rec in candidates:
            if _matches(rec.event_type, rec.raw):
                cnt += 1
        if spec.include_current and _matches(event_type, raw):
            cnt += 1
        return cnt

    if spec.kind == "sum":
        total = 0
        vpath = spec.value_path or ""
        for rec in candidates:
            if _matches(rec.event_type, rec.raw):
                val = get_path(rec.raw, vpath)
                if type(val) is int:
                    total += val
        if spec.include_current and _matches(event_type, raw):
            val = get_path(raw, vpath)
            if type(val) is int:
                total += val
        return total

    if spec.kind == "max":
        best: int | None = None
        vpath = spec.value_path or ""
        for rec in candidates:
            if _matches(rec.event_type, rec.raw):
                val = get_path(rec.raw, vpath)
                if type(val) is int and (best is None or val > best):
                    best = val
        if spec.include_current and _matches(event_type, raw):
            val = get_path(raw, vpath)
            if type(val) is int and (best is None or val > best):
                best = val
        return best

    if spec.kind == "distinct":
        seen: set[tuple[type, Any]] = set()
        vpath = spec.value_path or ""
        for rec in candidates:
            if _matches(rec.event_type, rec.raw):
                val = get_path(rec.raw, vpath)
                if val is not _MISSING and type(val) is not list and type(val) is not dict:
                    seen.add((type(val), val))
        if spec.include_current and _matches(event_type, raw):
            val = get_path(raw, vpath)
            if val is not _MISSING and type(val) is not list and type(val) is not dict:
                seen.add((type(val), val))
        return len(seen)

    return None


def compute_required_facts(
    ruleset: CompiledRuleset,
    event_type: EventType,
    raw: dict[str, Any],
    ts_dt: datetime,
    ts_sec: int,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: HistoryStore,
) -> dict[str, Any]:
    """Compute every built-in fact and f.* feature read by enabled rules."""
    ordered_names: list[str] = []
    seen_names: set[str] = set()
    for rule in ruleset.rules:
        if not rule.enabled or rule.when is None:
            continue
        for leaf in iter_leaves(rule.when):
            fname = leaf.fact
            if fname in seen_names:
                continue
            if fname in BUILT_IN_FACTS or fname in DEFINED_FEATURES:
                seen_names.add(fname)
                ordered_names.append(fname)

    facts: dict[str, Any] = {}
    for fname in ordered_names:
        if fname in BUILT_IN_FACTS:
            facts[fname] = compute_builtin_fact(
                fname,
                event_type,
                raw,
                ts_dt,
                ts_sec,
                available_balance,
                confirmed_fraud_payees,
                history,
            )
        else:
            facts[fname] = compute_feature(fname, event_type, raw, ts_sec, history)
    return facts
