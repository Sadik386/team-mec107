"""Domain enums, AST models, and exact keyword registries for Night Watch."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EventType(str, Enum):
    ANALYST_VERDICT = "ANALYST_VERDICT"
    BENEFICIARY_ADD = "BENEFICIARY_ADD"
    BILL_PAY = "BILL_PAY"
    CARD_TXN = "CARD_TXN"
    DEVICE_CHANGE = "DEVICE_CHANGE"
    LOGIN = "LOGIN"
    MFS_CASHOUT = "MFS_CASHOUT"
    PASSWORD_RESET = "PASSWORD_RESET"
    REMITTANCE_IN = "REMITTANCE_IN"
    RULES_UPDATE = "RULES_UPDATE"
    SALARY_CREDIT = "SALARY_CREDIT"
    SESSION_END = "SESSION_END"
    SESSION_START = "SESSION_START"
    SIM_SWAP = "SIM_SWAP"
    TRANSFER = "TRANSFER"


MONEY_IN_TYPES: frozenset[EventType] = frozenset(
    {EventType.SALARY_CREDIT, EventType.REMITTANCE_IN}
)

MONEY_OUT_TYPES: frozenset[EventType] = frozenset(
    {EventType.TRANSFER, EventType.MFS_CASHOUT, EventType.CARD_TXN, EventType.BILL_PAY}
)

MONEY_TYPES: frozenset[EventType] = MONEY_IN_TYPES | MONEY_OUT_TYPES


class Decision(str, Enum):
    APPROVE = "APPROVE"
    HOLD = "HOLD"
    DECLINE = "DECLINE"
    ACK = "ACK"


RULE_DECISIONS: frozenset[Decision] = frozenset(
    {Decision.APPROVE, Decision.HOLD, Decision.DECLINE}
)


class ReasonCode(str, Enum):
    ACCOUNT_TAKEOVER = "ACCOUNT_TAKEOVER"
    MULE_ACTIVITY = "MULE_ACTIVITY"
    SOCIAL_ENGINEERING_SCAM = "SOCIAL_ENGINEERING_SCAM"
    CARD_TESTING = "CARD_TESTING"
    DORMANT_REACTIVATION = "DORMANT_REACTIVATION"
    NONE = "NONE"
    ACCOUNT_FROZEN = "ACCOUNT_FROZEN"
    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
    HOLD_CAPACITY_EXCEEDED = "HOLD_CAPACITY_EXCEEDED"


FRAUD_REASONS: frozenset[ReasonCode] = frozenset(
    {
        ReasonCode.ACCOUNT_TAKEOVER,
        ReasonCode.MULE_ACTIVITY,
        ReasonCode.SOCIAL_ENGINEERING_SCAM,
        ReasonCode.CARD_TESTING,
        ReasonCode.DORMANT_REACTIVATION,
        ReasonCode.NONE,
    }
)


class Rail(str, Enum):
    NPSB = "NPSB"
    BEFTN = "BEFTN"
    RTGS = "RTGS"
    INTERNAL = "INTERNAL"


class EntryMode(str, Enum):
    ONLINE = "ONLINE"
    POS = "POS"


class Verdict(str, Enum):
    FRAUD = "FRAUD"
    LEGIT = "LEGIT"


class Segment(str, Enum):
    STUDENT = "STUDENT"
    SALARIED = "SALARIED"
    BUSINESS = "BUSINESS"
    ELDERLY = "ELDERLY"
    EXPAT_FAMILY = "EXPAT_FAMILY"
    GENERAL = "GENERAL"


class AgeBand(str, Enum):
    A18_25 = "18-25"
    A26_35 = "26-35"
    A36_45 = "36-45"
    A46_59 = "46-59"
    A60_PLUS = "60+"


class Operator(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    IN = "in"
    NOT_IN = "not_in"
    CONTAINS_ANY = "contains_any"
    IS_MISSING = "is_missing"


class LeafCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact: str
    op: Operator
    value: Any = None


class AllCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    all: list[Condition]


class AnyCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    any: list[Condition]


class NotCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    not_: Condition = Field(alias="not")


Condition = Annotated[
    Union[LeafCondition, AllCondition, AnyCondition, NotCondition],
    Field(),
]

AllCondition.model_rebuild()
AnyCondition.model_rebuild()
NotCondition.model_rebuild()


def condition_depth(cond: Condition) -> int:
    """Return the maximum nesting depth of a condition tree (leaf has depth 1)."""
    if isinstance(cond, LeafCondition):
        return 1
    if isinstance(cond, AllCondition):
        return 1 + (max((condition_depth(c) for c in cond.all), default=0))
    if isinstance(cond, AnyCondition):
        return 1 + (max((condition_depth(c) for c in cond.any), default=0))
    if isinstance(cond, NotCondition):
        return 1 + condition_depth(cond.not_)
    return 1


def extract_leaf_facts(cond: Condition) -> list[str]:
    """Return leaf fact names in pre-order traversal."""
    if isinstance(cond, LeafCondition):
        return [cond.fact]
    if isinstance(cond, AllCondition):
        out: list[str] = []
        for child in cond.all:
            out.extend(extract_leaf_facts(child))
        return out
    if isinstance(cond, AnyCondition):
        out = []
        for child in cond.any:
            out.extend(extract_leaf_facts(child))
        return out
    if isinstance(cond, NotCondition):
        return extract_leaf_facts(cond.not_)
    return []


def iter_leaves(cond: Condition) -> list[LeafCondition]:
    """Return all LeafCondition nodes in pre-order traversal."""
    if isinstance(cond, LeafCondition):
        return [cond]
    if isinstance(cond, AllCondition):
        out: list[LeafCondition] = []
        for child in cond.all:
            out.extend(iter_leaves(child))
        return out
    if isinstance(cond, AnyCondition):
        out = []
        for child in cond.any:
            out.extend(iter_leaves(child))
        return out
    if isinstance(cond, NotCondition):
        return iter_leaves(cond.not_)
    return []


class RuleOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Decision
    reason: ReasonCode
    freeze: bool = False

    @model_validator(mode="after")
    def _validate_outcome(self) -> RuleOutcome:
        if self.decision not in RULE_DECISIONS:
            raise ValueError(f"Invalid rule decision: {self.decision}")
        if self.reason not in FRAUD_REASONS:
            raise ValueError(f"Invalid rule reason: {self.reason}")
        if self.freeze and self.decision != Decision.DECLINE:
            raise ValueError("freeze=true is only valid on DECLINE rules")
        return self


class CompiledRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    priority: int
    enabled: bool = True
    when: Condition | None = None
    then: RuleOutcome | None = None
    stop: bool = False

    @model_validator(mode="after")
    def _validate_enabled_rule(self) -> CompiledRule:
        if self.enabled:
            if self.when is None or self.then is None:
                raise ValueError("Enabled rule must have both 'when' and 'then'")
            if condition_depth(self.when) > 5:
                raise ValueError("Condition nesting depth exceeds 5")
        return self


class CompiledRuleset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    default_decision: Decision
    default_reason: ReasonCode
    rules: list[CompiledRule]


BUILT_IN_FACTS: frozenset[str] = frozenset(
    {
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    }
)

DEFINED_FEATURES: frozenset[str] = frozenset(
    {
        "f.agents_90m",
        "f.bills_20m",
        "f.card_30m",
        "f.card_cnt_5m",
        "f.card_count_10m",
        "f.card_max_120m",
        "f.card_max_30m",
        "f.card_txn_15m",
        "f.cash_count_60m",
        "f.cash_max_45m",
        "f.cashouts_10m",
        "f.cp_senders_30m",
        "f.cust_amt_60m",
        "f.dev_big_60m",
        "f.dev_fail_30m",
        "f.dev_people_60m",
        "f.devices_60m",
        "f.failed_25m",
        "f.failed_logins_20m",
        "f.failed_logins_30m",
        "f.failed_logins_45m",
        "f.failed_logins_60m",
        "f.last_memo",
        "f.last_out_memo",
        "f.last_reset_method",
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.mins_since_sim_swap",
        "f.new_device",
        "f.out_cnt_60m",
        "f.out_count_10m",
        "f.out_count_15m",
        "f.out_count_20m",
        "f.out_count_25m",
        "f.out_count_30m",
        "f.out_new_sum_90m",
        "f.out_sum_30m_inc",
        "f.out_sum_15m",
        "f.out_sum_30m",
        "f.out_sum_60m",
        "f.out_sum_90m",
        "f.payers_60m",
        "f.senders_15m",
        "f.senders_to_cp_60m",
        "f.small_card_10m",
        "f.tr_max_60m",
    }
)

EVENT_FIELDS: frozenset[str] = frozenset(
    {
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    }
)
