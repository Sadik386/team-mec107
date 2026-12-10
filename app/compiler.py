"""LLM-backed Night Watch rule compiler with §1.7 deterministic verification and LRU caching."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

import stamina
import structlog
from aiolimiter import AsyncLimiter
from cachetools import LRUCache
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from app.models import (
    FRAUD_REASONS,
    RULE_DECISIONS,
    CompiledRule,
    CompiledRuleset,
    Decision,
    Operator,
    ReasonCode,
    condition_depth,
    iter_leaves,
)

logger = structlog.get_logger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.6-flash"
DEFAULT_EXTRA_FALLBACK_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash")
DEFAULT_RPM_LIMIT = 120
DEFAULT_TIMEOUT_SEC = 7.0
DEFAULT_HEDGE_DELAY_SEC = 2.6

_QUOTED_STRING_RE = re.compile(r'"([^"]*)"')
_DIGIT_TOKEN_RE = re.compile(r"(?<!\w)-?\d+(?!\w)")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

_DECISION_BASE_PATTERNS: dict[Decision, re.Pattern[str]] = {
    Decision.APPROVE: re.compile(r"\bapprove\b"),
    Decision.HOLD: re.compile(r"\bhold\b"),
    Decision.DECLINE: re.compile(r"\bdecline\b"),
}

_DECISION_INFLECTED_PATTERNS: dict[Decision, re.Pattern[str]] = {
    Decision.APPROVE: re.compile(r"\bapprov(?:ed|es|ing)\b"),
    Decision.HOLD: re.compile(r"\b(?:held|holding)\b"),
    Decision.DECLINE: re.compile(r"\bdeclin(?:ed|es|ing)\b"),
}

_REASON_PATTERNS: dict[ReasonCode, re.Pattern[str]] = {
    ReasonCode.ACCOUNT_TAKEOVER: re.compile(r"\baccount\s+takeover\b"),
    ReasonCode.MULE_ACTIVITY: re.compile(r"\bmule\s+activity\b"),
    ReasonCode.SOCIAL_ENGINEERING_SCAM: re.compile(r"\bsocial\s+engineering\s+scam\b"),
    ReasonCode.CARD_TESTING: re.compile(r"\bcard\s+testing\b"),
    ReasonCode.DORMANT_REACTIVATION: re.compile(r"\bdormant\s+reactivation\b"),
    ReasonCode.NONE: re.compile(r"\bno\s+fraud\s+reason\b"),
}

_FREEZE_RE = re.compile(r"\bfreeze\s+the\s+account\b")
_STOP_TRUE_RE = re.compile(r"\b(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\b")
_STOP_FALSE_RE = re.compile(r"\bkeep\s+checking\s+the\s+rest\b")

GenerateFn = Callable[[str, str, str], Awaitable[str]]


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled or fails post-verification."""


@runtime_checkable
class RuleCompiler(Protocol):
    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset: ...


SYSTEM_PROMPT = """You are the Night Watch Rule Compiler. Your ONLY job is to translate English fraud-desk rules into the exact Night Watch Rule Language JSON AST.
Return ONLY valid JSON matching the requested schema—no prose, no markdown fences, no commentary.

======================================================================
SECTION 1: OUTPUT SCHEMA & RULE LANGUAGE CONVENTIONS (§§1.1–1.7)
======================================================================
Return a JSON object:
{
  "rules": [
    {
      "id": "<exact input rule id>",
      "when": <condition>,
      "then": {
        "decision": "APPROVE" | "HOLD" | "DECLINE",
        "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
        "freeze": true | false
      },
      "stop": true | false
    }
  ]
}

1.1 CONDITION FORMS (max nesting depth 5; leaf = depth 1, each all/any/not adds 1):
- Leaf: {"fact": "<keyword>", "op": "<operator>", "value": <json_value>}
- All:  {"all": [<condition>, ...]}   (empty all [] is always true)
- Any:  {"any": [<condition>, ...]}   (empty any [] is always false)
- Not:  {"not": <condition>}
Do NOT wrap a single leaf in an unnecessary {"all": [...]} unless the text explicitly says an empty/grouped structure.

1.2 OPERATORS (§1.4) & EXACT PHRASING (§1.7):
- "eq"           : equals / is / matches. Exact type match; strings are case-sensitive, no trimming.
- "neq"          : "is not equal to", "is something other than". NEVER rewrite neq as {"not": {"op": "eq", ...}}!
- "gt"           : "more than X"  -> keep exact integer X (NEVER shift to gte X+1).
- "gte"          : "X or more", "at least X" -> keep exact integer X.
- "lt"           : "less than X"  -> keep exact integer X (NEVER shift to lte X-1).
- "lte"          : "X or less", "no more than X" -> keep exact integer X.
- "in"           : "is one of ..." -> value MUST be a JSON array (even for 1 element or 0 elements []).
- "not_in"       : "is none of ..." -> value MUST be a JSON array (even for 1 element like "is none of these: \"BD\"" -> {"op": "not_in", "value": ["BD"]}; NEVER turn "is none of" into neq!).
- "contains_any" : "contains any of these, ignoring case: ..." -> value MUST be a JSON array of strings (exact quoted strings unmodified!).
- "is_missing"   : "is missing or null" -> set "value": null.
- Negation group : "it is not the case that ..." -> {"not": <condition covering the whole negated group>}.

1.3 NUMBERS, QUOTED STRINGS, EMPTY LISTS/GROUPS & DELIBERATE TYPE MISMATCHES:
- Numbers are ALWAYS exact whole JSON integers (may be negative like -5 or exceed 64 bits like 10000000000000000000000000). NEVER use floats. NEVER alter digits.
- Open text values in double quotes (memo words, names, places, merchant/biller categories, reset methods, countries, or typed strings) MUST be copied CHARACTER-FOR-CHARACTER unmodified: preserve exact case, leading/trailing spaces, empty string "", and Bangla/Unicode text.
- Published enum values may appear in plain English without quotes:
  * event.rail: "NPSB", "BEFTN", "RTGS", "INTERNAL" (e.g., "sent by RTGS" -> "RTGS", "internal transfer" -> "INTERNAL").
  * event.customer.segment: "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL" (e.g., "elderly customers" -> "ELDERLY", "expat family" -> "EXPAT_FAMILY").
  * event.customer.age_band: "18-25", "26-35", "36-45", "46-59", "60+" (e.g., "aged 60 or more" -> {"fact": "event.customer.age_band", "op": "eq", "value": "60+"} — string enum, NOT integer >= 60!).
  * event.entry_mode: "ONLINE", "POS" (e.g., "point of sale" -> "POS", "online" -> "ONLINE").
  * event.verdict: "FRAUD", "LEGIT".
- DELIBERATE TYPE MISMATCHES: Enforce the text LITERALLY even when a value's type differs from the fact's type or looks like a mistake!
  * "whether the payee is new equals the number 1" -> {"fact": "counterparty.is_new", "op": "eq", "value": 1} (JSON int 1, NOT true!).
  * 'the amount equals the string "7000"' -> {"fact": "event.amount", "op": "eq", "value": "7000"} (JSON string "7000", NOT int 7000!).
  * Booleans are JSON true / false; null is JSON null.
- EMPTY LISTS / EMPTY GROUPS:
  * "one of an empty list of values, which is never true" -> {"fact": ..., "op": "in", "value": []}
  * "none of an empty list of values, which is always true" -> {"fact": ..., "op": "not_in", "value": []}
  * "contains any of an empty list..." -> {"fact": ..., "op": "contains_any", "value": []}
  * "all of an empty list of conditions are met, which is always true" -> {"all": []}
  * "any of an empty list of conditions is met, which is never true" -> {"any": []}
- NOTHING EXTRA: Do NOT add extra fraud checks or implied conditions. For example, "it's a transfer to a payee they have never paid before" is the exact definition of counterparty.is_new, so emit ONLY {"fact": "counterparty.is_new", "op": "eq", "value": true} (do NOT add an extra event.type == "TRANSFER" leaf unless the text separately states event type as its own condition).

1.4 OUTCOME WORDS (§1.7 & §2):
- Decision:
  * "approve" -> "APPROVE"
  * "hold" (e.g., "hold it for the analysts") -> "HOLD"
  * "decline" -> "DECLINE"
- Reason:
  * "account takeover" -> "ACCOUNT_TAKEOVER"
  * "mule activity" -> "MULE_ACTIVITY"
  * "social engineering scam" -> "SOCIAL_ENGINEERING_SCAM"
  * "card testing" -> "CARD_TESTING"
  * "dormant reactivation" -> "DORMANT_REACTIVATION"
  * "no fraud reason" -> "NONE"
- Freeze:
  * "freeze the account" present -> "freeze": true (ONLY on DECLINE).
  * absent -> "freeze": false.
- Stop:
  * "don't check any further rules" -> "stop": true.
  * "keep checking the rest" -> "stop": false.

1.5 UNDEFINED FACTS OR WINDOWS (§1.6 item 5 — CRITICAL!):
A rule may on purpose mention a fact, metric, risk score, or feature/window/key/include_current combination that is NOT defined in Section 2 below.
NEVER approximate a nearby window (e.g. do NOT map a 5-minute outgoing count to f.out_count_10m, do NOT map a 120-minute failed login count to f.failed_logins_60m, do NOT map an include-current sum over 60m to f.out_sum_60m).
Instead, emit a deterministic undefined slug: "f.__unknown_<short_snake_slug>" (e.g., "f.__unknown_risk_score", "f.__unknown_out_count_5m", "f.__unknown_out_sum_60m_inc").

======================================================================
SECTION 2: COMPLETE KEYWORD TABLE (§2)
======================================================================

--- 2.1 EVENT TYPES (12 values for event.type) ---
- LOGIN           : login (customer tried to log in, on a device, from a place; success says whether it worked)
- DEVICE_CHANGE   : device change (moved account from old device to new device)
- SIM_SWAP        : SIM swap (customer's SIM card was replaced)
- PASSWORD_RESET  : password reset (by a method such as SMS_OTP or CALL_CENTER)
- BENEFICIARY_ADD : beneficiary add (customer saved a new payee / beneficiary)
- TRANSFER        : transfer (money sent from customer's account to a payee account over a rail)
- MFS_CASHOUT     : MFS cash-out (cash taken out through a mobile financial services agent)
- CARD_TXN        : card payment (payment with customer's card at a merchant, online or POS)
- BILL_PAY        : bill payment (bill paid from customer's account, e.g. electricity, gas)
- SALARY_CREDIT   : salary credit (salary paid into customer's account)
- REMITTANCE_IN   : incoming remittance (money sent into customer's account from abroad)
- ANALYST_VERDICT : analyst verdict (FRAUD or LEGIT on an earlier event)

--- 2.2 EVENT FIELDS (36 keywords: event.<path>) ---
- event.type                      : The event type (one of the 12 above).
- event.amount                    : Amount in whole Taka (money events).
- event.account_id                : Customer's own account at the bank (money events).
- event.customer.id               : Customer ID.
- event.customer.segment          : Segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL.
- event.customer.age_band         : Age band: 18-25, 26-35, 36-45, 46-59, 60+.
- event.customer.account_age_days : Days since customer's account was opened.
- event.customer.last_active_days : Days since customer was last active before tonight.
- event.customer.avg_monthly_out  : Customer's average monthly outgoing amount in Taka.
- event.customer.home_geo         : Customer's usual city or district.
- event.geo                       : Where this event was made (TRANSFER, MFS_CASHOUT, LOGIN).
- event.device_id                 : Device used (TRANSFER, LOGIN, PASSWORD_RESET).
- event.rail                      : Transfer rail: NPSB, BEFTN, RTGS, INTERNAL.
- event.memo                      : Free text written on TRANSFER or MFS_CASHOUT; may be absent or null.
- event.counterparty.account_id   : Payee's account (TRANSFER).
- event.counterparty.bank         : Payee's bank (TRANSFER).
- event.counterparty.name         : Payee's name (TRANSFER).
- event.counterparty.first_seen   : Date customer first paid this payee, or null if never (TRANSFER).
- event.agent_id                  : MFS agent who paid the cash-out (MFS_CASHOUT).
- event.card_id                   : Card used (CARD_TXN).
- event.merchant.id               : Merchant (CARD_TXN).
- event.merchant.category         : What merchant sells, e.g. GROCERY (CARD_TXN).
- event.merchant.country          : Merchant's country, e.g. BD (CARD_TXN).
- event.entry_mode                : How card was used: ONLINE or POS (CARD_TXN).
- event.biller_category           : Kind of bill, e.g. ELECTRICITY (BILL_PAY).
- event.source                    : Who paid the salary (SALARY_CREDIT).
- event.source_country            : Where remittance came from (REMITTANCE_IN).
- event.success                   : Whether login worked (LOGIN).
- event.old_device_id             : Device before change (DEVICE_CHANGE).
- event.new_device_id             : Device after change (DEVICE_CHANGE).
- event.method                    : How password was reset, e.g. SMS_OTP or CALL_CENTER (PASSWORD_RESET).
- event.beneficiary.account_id    : Account saved as payee (BENEFICIARY_ADD).
- event.beneficiary.bank          : Saved payee's bank (BENEFICIARY_ADD).
- event.beneficiary.name          : Saved payee's name (BENEFICIARY_ADD).
- event.ref_seq                   : Seq of earlier event the verdict is about (ANALYST_VERDICT).
- event.verdict                   : FRAUD or LEGIT (ANALYST_VERDICT).

--- 2.3 BUILT-IN FACTS (8 keywords) ---
- account.balance                         (int)  : Spendable balance on account_id just before this event. Money-out only.
- txn.hour                                (int)  : Hour on Dhaka clock when event happened, 0-23. Money-out only.
- txn.geo_is_home                         (bool) : Whether geo is exactly customer.home_geo. Money-out with geo only.
- txn.amount_pct_of_monthly_avg           (int)  : floor(amount * 100 / max(1, avg_monthly_out)). Money-out only.
- counterparty.is_new                     (bool) : Whether this is a transfer to a payee this customer has never paid before (first_seen is null). TRANSFER only.
- counterparty.first_seen_days            (int)  : Calendar days in Dhaka since customer first paid this payee. Missing if first_seen is null. TRANSFER only.
- counterparty.confirmed_fraud            (bool) : Whether analysts confirmed this payee as a fraudster (earlier FRAUD verdict). TRANSFER only.
- counterparty.mins_since_beneficiary_add (int)  : Whole minutes elapsed since customer last added this payee as beneficiary. Missing if never. TRANSFER only.

--- 2.4 ALL 49 CONCRETE FEATURES (f.*) ---
CRITICAL — WATCH `include_current` AND EXACT SPELLINGS/WINDOWS!
ONLY these 6 features have `include_current = TRUE` ("the current event also counts if it qualifies"):
  1. f.agents_90m
  2. f.card_max_120m
  3. f.cp_senders_30m
  4. f.out_sum_30m_inc     <-- TWIN of f.out_sum_30m (which EXCLUDES current!)
  5. f.senders_15m
  6. f.senders_to_cp_60m   <-- TWIN of f.payers_60m (which EXCLUDES current!)
ALL OTHER 43 features have `include_current = FALSE` ("the current event does not count").

WATCH THESE NAMING TRAPS:
- Outgoing payments = all 4 kinds: TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY.
- Outgoing count of same account_id (excludes current):
  10m -> f.out_count_10m | 15m -> f.out_count_15m | 20m -> f.out_count_20m | 25m -> f.out_count_25m | 30m -> f.out_count_30m | 60m -> f.out_cnt_60m (NOTE: out_cnt_60m, NOT out_count_60m!). No other window exists!
- Outgoing sum of same account_id:
  15m excl -> f.out_sum_15m | 30m EXCL -> f.out_sum_30m | 30m INCL -> f.out_sum_30m_inc | 60m excl -> f.out_sum_60m | 90m excl -> f.out_sum_90m. No other window exists!
- Failed logins of same customer.id (excludes current):
  20m -> f.failed_logins_20m | 25m -> f.failed_25m (NOTE: failed_25m, NOT failed_logins_25m!) | 30m -> f.failed_logins_30m | 45m -> f.failed_logins_45m | 60m -> f.failed_logins_60m. (Same device_id 30m -> f.dev_fail_30m.) No other window exists!
- Card counts of same card_id (CARD_TXN, excludes current):
  5m -> f.card_cnt_5m | 10m -> f.card_count_10m | 15m -> f.card_txn_15m | 30m -> f.card_30m. No other window exists!
- Distinct senders (event.account_id) on TRANSFER to same counterparty.account_id:
  15m INCL -> f.senders_15m | 30m INCL -> f.cp_senders_30m | 60m EXCL -> f.payers_60m | 60m INCL -> f.senders_to_cp_60m.
- MFS cash-out counts (excludes current):
  10m same account_id -> f.cashouts_10m | 60m same customer.id -> f.cash_count_60m.
- Latest memo (same account_id):
  TRANSFER only -> f.last_memo | TRANSFER or MFS_CASHOUT -> f.last_out_memo.

COMPLETE LIST OF ALL 49 FEATURES:
1.  f.agents_90m              : Distinct event.agent_id among MFS_CASHOUT of same account_id in 90m. [INCLUDES CURRENT]. 0 if none.
2.  f.bills_20m               : Count of earlier BILL_PAY of same account_id in 20m. [EXCLUDES CURRENT]. 0 if none.
3.  f.card_30m                : Count of earlier CARD_TXN of same card_id in 30m. [EXCLUDES CURRENT]. 0 if none.
4.  f.card_cnt_5m             : Count of earlier CARD_TXN of same card_id in 5m. [EXCLUDES CURRENT]. 0 if none.
5.  f.card_count_10m          : Count of earlier CARD_TXN of same card_id in 10m. [EXCLUDES CURRENT]. 0 if none.
6.  f.card_max_120m           : Max event.amount among CARD_TXN of same card_id in 120m. [INCLUDES CURRENT]. Missing if none.
7.  f.card_max_30m            : Max event.amount among earlier CARD_TXN of same card_id in 30m. [EXCLUDES CURRENT]. Missing if none.
8.  f.card_txn_15m            : Count of earlier CARD_TXN of same card_id in 15m. [EXCLUDES CURRENT]. 0 if none.
9.  f.cash_count_60m          : Count of earlier MFS_CASHOUT of same customer.id in 60m. [EXCLUDES CURRENT]. 0 if none.
10. f.cash_max_45m            : Max event.amount among earlier MFS_CASHOUT of same account_id in 45m. [EXCLUDES CURRENT]. Missing if none.
11. f.cashouts_10m            : Count of earlier MFS_CASHOUT of same account_id in 10m. [EXCLUDES CURRENT]. 0 if none.
12. f.cp_senders_30m          : Distinct event.account_id among TRANSFER of same counterparty.account_id in 30m. [INCLUDES CURRENT]. 0 if none.
13. f.cust_amt_60m            : Sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m (events without amount skipped). [EXCLUDES CURRENT]. 0 if none.
14. f.dev_big_60m             : Count of earlier TRANSFER or MFS_CASHOUT of same device_id with event.amount >= 10000 in 60m. [EXCLUDES CURRENT]. 0 if none.
15. f.dev_fail_30m            : Count of earlier LOGIN (event.success == false) of same device_id in 30m. [EXCLUDES CURRENT]. 0 if none.
16. f.dev_people_60m          : Distinct event.customer.id among earlier LOGIN or TRANSFER of same device_id in 60m. [EXCLUDES CURRENT]. 0 if none.
17. f.devices_60m             : Distinct event.device_id among earlier LOGIN of same customer.id in 60m. [EXCLUDES CURRENT]. 0 if none.
18. f.failed_25m              : Count of earlier LOGIN (event.success == false) of same customer.id in 25m. [EXCLUDES CURRENT]. 0 if none.
19. f.failed_logins_20m       : Count of earlier LOGIN (event.success == false) of same customer.id in 20m. [EXCLUDES CURRENT]. 0 if none.
20. f.failed_logins_30m       : Count of earlier LOGIN (event.success == false) of same customer.id in 30m. [EXCLUDES CURRENT]. 0 if none.
21. f.failed_logins_45m       : Count of earlier LOGIN (event.success == false) of same customer.id in 45m. [EXCLUDES CURRENT]. 0 if none.
22. f.failed_logins_60m       : Count of earlier LOGIN (event.success == false) of same customer.id in 60m. [EXCLUDES CURRENT]. 0 if none.
23. f.last_memo               : event.memo of latest earlier TRANSFER of same account_id. Missing if none or no memo.
24. f.last_out_memo           : event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id. Missing if none or no memo.
25. f.last_reset_method       : event.method of latest earlier PASSWORD_RESET of same customer.id. Missing if none or no method.
26. f.mins_since_device_change: Whole minutes (rounded down) since latest earlier DEVICE_CHANGE of same customer.id. Missing if none.
27. f.mins_since_fail         : Whole minutes (rounded down) since latest earlier failed LOGIN (event.success == false) of same customer.id. Missing if none.
28. f.mins_since_login        : Whole minutes (rounded down) since latest earlier successful LOGIN (event.success == true) of same customer.id. Missing if none.
29. f.mins_since_out          : Whole minutes (rounded down) since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id. Missing if none.
30. f.mins_since_reset        : Whole minutes (rounded down) since latest earlier PASSWORD_RESET of same customer.id. Missing if none.
31. f.mins_since_sim_swap     : Whole minutes (rounded down) since latest earlier SIM_SWAP of same customer.id. Missing if none.
32. f.new_device              : event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id. Missing if none or no new_device_id.
33. f.out_cnt_60m             : Count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 60m. [EXCLUDES CURRENT]. 0 if none.
34. f.out_count_10m           : Count of earlier outgoing payments (4 kinds) of same account_id in 10m. [EXCLUDES CURRENT]. 0 if none.
35. f.out_count_15m           : Count of earlier outgoing payments (4 kinds) of same account_id in 15m. [EXCLUDES CURRENT]. 0 if none.
36. f.out_count_20m           : Count of earlier outgoing payments (4 kinds) of same account_id in 20m. [EXCLUDES CURRENT]. 0 if none.
37. f.out_count_25m           : Count of earlier outgoing payments (4 kinds) of same account_id in 25m. [EXCLUDES CURRENT]. 0 if none.
38. f.out_count_30m           : Count of earlier outgoing payments (4 kinds) of same account_id in 30m. [EXCLUDES CURRENT]. 0 if none.
39. f.out_new_sum_90m         : Sum of event.amount over earlier TRANSFER of same account_id where event.counterparty.first_seen is missing or null in 90m. [EXCLUDES CURRENT]. 0 if none.
40. f.out_sum_30m_inc         : Sum of event.amount over outgoing payments (4 kinds) of same account_id in 30m. [INCLUDES CURRENT]. 0 if none.
41. f.out_sum_15m             : Sum of event.amount over earlier outgoing payments (4 kinds) of same account_id in 15m. [EXCLUDES CURRENT]. 0 if none.
42. f.out_sum_30m             : Sum of event.amount over earlier outgoing payments (4 kinds) of same account_id in 30m. [EXCLUDES CURRENT]. 0 if none.
43. f.out_sum_60m             : Sum of event.amount over earlier outgoing payments (4 kinds) of same account_id in 60m. [EXCLUDES CURRENT]. 0 if none.
44. f.out_sum_90m             : Sum of event.amount over earlier outgoing payments (4 kinds) of same account_id in 90m. [EXCLUDES CURRENT]. 0 if none.
45. f.payers_60m              : Distinct event.account_id among earlier TRANSFER of same counterparty.account_id in 60m. [EXCLUDES CURRENT]. 0 if none.
46. f.senders_15m             : Distinct event.account_id among TRANSFER of same counterparty.account_id in 15m. [INCLUDES CURRENT]. 0 if none.
47. f.senders_to_cp_60m       : Distinct event.account_id among TRANSFER of same counterparty.account_id in 60m. [INCLUDES CURRENT]. 0 if none.
48. f.small_card_10m          : Count of earlier CARD_TXN of same card_id with event.amount <= 100 in 10m. [EXCLUDES CURRENT]. 0 if none.
49. f.tr_max_60m              : Max event.amount among earlier TRANSFER of same account_id in 60m. [EXCLUDES CURRENT]. Missing if none.

======================================================================
SECTION 3: WORKED EXAMPLES
======================================================================

Example 1 (Night 0 — R-ATO-02, R-1 phrasing):
Input:
{"id": "R-ATO-02", "text": "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."}
Output rule:
{
  "id": "R-ATO-02",
  "when": {
    "all": [
      {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
      {"fact": "counterparty.is_new", "op": "eq", "value": true},
      {
        "any": [
          {"fact": "event.amount", "op": "gte", "value": 50000},
          {"fact": "f.out_count_10m", "op": "gte", "value": 1}
        ]
      }
    ]
  },
  "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true},
  "stop": true
}

Example 2 (Night 0 — R-ATO-02 R-2 phrasing & R-ATO-03):
Input rules:
- {"id": "R-ATO-02", "text": "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."}
- {"id": "R-ATO-03", "text": "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."}
Output:
{
  "rules": [
    {
      "id": "R-ATO-02",
      "when": {
        "all": [
          {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
          {"fact": "counterparty.is_new", "op": "eq", "value": true},
          {
            "any": [
              {"fact": "event.amount", "op": "gte", "value": 50000},
              {"fact": "f.out_count_10m", "op": "gte", "value": 1}
            ]
          }
        ]
      },
      "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true},
      "stop": true
    },
    {
      "id": "R-ATO-03",
      "when": {
        "all": [
          {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
          {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}
        ]
      },
      "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false},
      "stop": false
    }
  ]
}

Example 3 (Type mismatch, single-item not_in, undefined window, empty group):
- "whether the payee is new equals the number 1"
  -> {"fact": "counterparty.is_new", "op": "eq", "value": 1}
- 'the amount equals the string "7000"'
  -> {"fact": "event.amount", "op": "eq", "value": "7000"}
- 'the merchant country is none of these: "BD"'
  -> {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}
- 'the memo contains any of these, ignoring case: "Cash", "জরুরি"'
  -> {"fact": "event.memo", "op": "contains_any", "value": ["Cash", "জরুরি"]}
- "the account sent 3 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 5 minutes before this one" (5m outgoing count is NOT in §2!)
  -> {"fact": "f.__unknown_out_count_5m", "op": "gte", "value": 3}
- "all of an empty list of conditions are met, which is always true"
  -> {"all": []}
- "the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this one, including this event, is 100000 Taka or more"
  -> {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 100000}
- "the sum of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this one (not counting this event) is 100000 Taka or more"
  -> {"fact": "f.out_sum_30m", "op": "gte", "value": 100000}
- "the number of different accounts that transferred to this payee in the 60 minutes before this event, not counting this event, is 3 or more"
  -> {"fact": "f.payers_60m", "op": "gte", "value": 3}
- "the number of different accounts that transferred to this payee in the 60 minutes before this event, counting this event as well, is 3 or more"
  -> {"fact": "f.senders_to_cp_60m", "op": "gte", "value": 3}
"""


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def verify_compiled_rule(text: str, rule: CompiledRule) -> list[str]:
    """Deterministic Rule Language §1.7 post-verifier for a compiled rule.

    Returns a list of human-readable error strings (empty list means valid).
    """
    if not rule.enabled:
        return []

    if rule.when is None or rule.then is None:
        return ["Enabled rule must have both 'when' and 'then'"]

    errors: list[str] = []

    quoted_strings = _QUOTED_STRING_RE.findall(text)
    quoted_set = set(quoted_strings)

    # Strip double-quoted open-text values before checking outcome words & numeric tokens.
    unquoted = _QUOTED_STRING_RE.sub(" ", text)
    unquoted_norm = (
        unquoted.replace("\u2019", "'").replace("\u2018", "'").replace("\u2212", "-")
    )
    unquoted_lower = unquoted_norm.lower()

    # 1. stop flag check
    has_stop_true = bool(_STOP_TRUE_RE.search(unquoted_lower))
    has_stop_false = bool(_STOP_FALSE_RE.search(unquoted_lower))
    if has_stop_true and has_stop_false:
        errors.append("Rule text contains both stop and continue phrases")
    elif has_stop_true and not rule.stop:
        errors.append(
            "stop mismatch: text says \"don't check any further rules\" so stop must be true"
        )
    elif has_stop_false and rule.stop:
        errors.append(
            'stop mismatch: text says "keep checking the rest" so stop must be false'
        )

    # 2. freeze flag check
    has_freeze = bool(_FREEZE_RE.search(unquoted_lower))
    if has_freeze:
        if not rule.then.freeze:
            errors.append(
                'freeze mismatch: text says "freeze the account" so then.freeze must be true'
            )
        if rule.then.decision != Decision.DECLINE:
            errors.append(
                'freeze mismatch: text says "freeze the account" so then.decision must be DECLINE'
            )
    else:
        if rule.then.freeze:
            errors.append(
                'freeze mismatch: text does not say "freeze the account" so then.freeze must be false'
            )

    if rule.then.freeze and rule.then.decision != Decision.DECLINE:
        errors.append("freeze=true is only valid when then.decision is DECLINE")

    # 3. decision word check
    matched_decisions = [
        dec for dec, pat in _DECISION_BASE_PATTERNS.items() if pat.search(unquoted_lower)
    ]
    if not matched_decisions:
        matched_decisions = [
            dec
            for dec, pat in _DECISION_INFLECTED_PATTERNS.items()
            if pat.search(unquoted_lower)
        ]
    if len(matched_decisions) == 1:
        if rule.then.decision != matched_decisions[0]:
            errors.append(
                f"decision mismatch: text specifies {matched_decisions[0].value}, "
                f"got {rule.then.decision.value}"
            )
    elif len(matched_decisions) > 1:
        if rule.then.decision not in matched_decisions:
            expected = "/".join(d.value for d in matched_decisions)
            errors.append(
                f"decision mismatch: text mentions {expected}, got {rule.then.decision.value}"
            )

    # 4. reason phrase check
    matched_reasons = [
        reason for reason, pat in _REASON_PATTERNS.items() if pat.search(unquoted_lower)
    ]
    if len(matched_reasons) == 1:
        if rule.then.reason != matched_reasons[0]:
            errors.append(
                f"reason mismatch: text specifies {matched_reasons[0].value}, "
                f"got {rule.then.reason.value}"
            )
    elif len(matched_reasons) > 1:
        if rule.then.reason not in matched_reasons:
            expected = "/".join(r.value for r in matched_reasons)
            errors.append(
                f"reason mismatch: text mentions {expected}, got {rule.then.reason.value}"
            )

    # 5. nesting depth <= 5
    depth = condition_depth(rule.when)
    if depth > 5:
        errors.append(f"Condition nesting depth {depth} exceeds maximum 5")

    # 6. numeric thresholds & quoted open-text strings
    digit_tokens = set(_DIGIT_TOKEN_RE.findall(unquoted_norm))
    leaf_string_values: set[str] = set()

    for leaf in iter_leaves(rule.when):
        if not leaf.fact or not leaf.fact.strip() or any(ch.isspace() for ch in leaf.fact):
            errors.append(f"Invalid empty or whitespace fact name: {leaf.fact!r}")

        val = leaf.value
        op = leaf.op

        if type(val) is float:
            errors.append(f"Float value {val!r} is not allowed on fact {leaf.fact}")
        elif type(val) is list:
            for item in val:
                if type(item) is float:
                    errors.append(
                        f"Float list element {item!r} is not allowed on fact {leaf.fact}"
                    )

        if op in (Operator.IN, Operator.NOT_IN, Operator.CONTAINS_ANY):
            if type(val) is not list:
                errors.append(
                    f"Operator {op.value} on fact {leaf.fact} requires a list value, "
                    f"got {type(val).__name__}"
                )
            elif op == Operator.CONTAINS_ANY:
                for item in val:
                    if type(item) is not str:
                        errors.append(
                            f"Operator contains_any on fact {leaf.fact} requires string elements, "
                            f"got {type(item).__name__}"
                        )
                    else:
                        leaf_string_values.add(item)
            else:
                for item in val:
                    if type(item) is str:
                        leaf_string_values.add(item)
                    elif type(item) is int:
                        if str(item) not in digit_tokens:
                            errors.append(
                                f"Numeric value {item} in {op.value} on {leaf.fact} "
                                f"does not appear as an exact digit token in rule text"
                            )
        elif op in (Operator.GT, Operator.GTE, Operator.LT, Operator.LTE):
            if type(val) is int:
                if str(val) not in digit_tokens:
                    errors.append(
                        f"Numeric threshold {val} ({op.value} on {leaf.fact}) "
                        f"does not appear as an exact digit token in rule text"
                    )
            elif type(val) is str:
                leaf_string_values.add(val)
                if val not in quoted_set:
                    errors.append(
                        f"Operator {op.value} on fact {leaf.fact} got unquoted string {val!r}; "
                        f"expected integer"
                    )
            elif type(val) is bool:
                if ("true" if val else "false") not in unquoted_lower:
                    errors.append(
                        f"Operator {op.value} on fact {leaf.fact} got boolean {val!r} "
                        f"not present in rule text"
                    )
            else:
                errors.append(
                    f"Operator {op.value} on fact {leaf.fact} has invalid value {val!r}"
                )
        elif op in (Operator.EQ, Operator.NEQ):
            if type(val) is int:
                if str(val) not in digit_tokens:
                    errors.append(
                        f"Numeric threshold {val} ({op.value} on {leaf.fact}) "
                        f"does not appear as an exact digit token in rule text"
                    )
            elif type(val) is str:
                leaf_string_values.add(val)

    for q in quoted_strings:
        if q not in leaf_string_values:
            errors.append(
                f'Quoted open-text string "{q}" from rule text does not appear unmodified '
                f"in any string leaf value"
            )

    return errors


@dataclass(frozen=True, slots=True)
class _RawRule:
    id: str
    priority: int
    enabled: bool
    text: str


def _parse_raw_ruleset(
    raw_ruleset: dict[str, Any],
) -> tuple[str, Decision, ReasonCode, list[_RawRule]]:
    if type(raw_ruleset) is not dict:
        raise CompilationError("Ruleset must be a JSON object")

    version = raw_ruleset.get("version")
    if type(version) is not str or not version:
        raise CompilationError("Ruleset missing valid string 'version'")

    default_obj = raw_ruleset.get("default")
    if type(default_obj) is not dict:
        raise CompilationError("Ruleset missing valid object 'default'")

    try:
        default_decision = Decision(default_obj.get("decision"))
        default_reason = ReasonCode(default_obj.get("reason"))
    except ValueError as exc:
        raise CompilationError(f"Invalid default outcome: {exc}") from exc

    if default_decision not in RULE_DECISIONS:
        raise CompilationError(f"Invalid default decision: {default_decision}")
    if default_reason not in FRAUD_REASONS:
        raise CompilationError(f"Invalid default reason: {default_reason}")

    raw_rules = raw_ruleset.get("rules")
    if type(raw_rules) is not list:
        raise CompilationError("Ruleset missing list 'rules'")

    parsed: list[_RawRule] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_rules):
        if type(entry) is not dict:
            raise CompilationError(f"Rule at index {idx} must be a JSON object")
        rid = entry.get("id")
        priority = entry.get("priority")
        enabled = entry.get("enabled", True)
        text = entry.get("text", "")

        if type(rid) is not str or not rid:
            raise CompilationError(f"Rule at index {idx} has invalid 'id'")
        if rid in seen_ids:
            raise CompilationError(f"Duplicate rule id: {rid!r}")
        seen_ids.add(rid)

        if type(priority) is not int:
            raise CompilationError(f"Rule {rid!r} has non-integer 'priority'")
        if type(enabled) is not bool:
            raise CompilationError(f"Rule {rid!r} has non-boolean 'enabled'")
        if enabled and (type(text) is not str or not text.strip()):
            raise CompilationError(f"Enabled rule {rid!r} has missing or empty 'text'")
        if not enabled and type(text) is not str:
            text = ""

        parsed.append(_RawRule(id=rid, priority=priority, enabled=enabled, text=text))

    return version, default_decision, default_reason, parsed


def _strip_code_fences(raw_text: str) -> str:
    m = _CODE_FENCE_RE.match(raw_text)
    if m:
        return m.group(1)
    return raw_text.strip()


def _parse_llm_rules_json(
    raw_output: str,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Parse LLM JSON text into a mapping of rule_id -> rule_dict.

    Returns (mapping, parse_error). parse_error is None on success.
    """
    cleaned = _strip_code_fences(raw_output)
    try:
        parsed = json.loads(cleaned, parse_constant=_reject_non_finite)
    except (json.JSONDecodeError, ValueError) as exc:
        return {}, f"Invalid JSON from compiler: {exc}"

    items: list[Any]
    if type(parsed) is dict:
        if "rules" in parsed and type(parsed["rules"]) is list:
            items = parsed["rules"]
        elif "id" in parsed and "when" in parsed:
            items = [parsed]
        else:
            return {}, "Compiler JSON object must contain a 'rules' array"
    elif type(parsed) is list:
        items = parsed
    else:
        return {}, f"Compiler JSON must be an object or array, got {type(parsed).__name__}"

    by_id: dict[str, dict[str, Any]] = {}
    for entry in items:
        if type(entry) is dict and type(entry.get("id")) is str:
            by_id[entry["id"]] = entry
    return by_id, None


def _validate_and_verify_item(
    rule_id: str,
    priority: int,
    rule_text: str,
    item: dict[str, Any] | None,
) -> tuple[CompiledRule | None, list[str]]:
    if item is None:
        return None, [f"Rule id {rule_id!r} was omitted from compiler JSON output"]

    errors: list[str] = []
    if "when" not in item or item["when"] is None:
        errors.append("Missing 'when' condition object")
    if "then" not in item or type(item["then"]) is not dict:
        errors.append("Missing or non-object 'then' outcome")
    if "stop" not in item or type(item["stop"]) is not bool:
        errors.append("Missing or non-boolean 'stop' flag")

    then_raw = item.get("then")
    if type(then_raw) is dict and "freeze" in then_raw and type(then_raw["freeze"]) is not bool:
        errors.append("Non-boolean 'then.freeze' flag")

    if errors:
        return None, errors

    assert type(then_raw) is dict
    then_clean: dict[str, Any] = {
        "decision": then_raw.get("decision"),
        "reason": then_raw.get("reason"),
        "freeze": then_raw.get("freeze", False),
    }

    try:
        compiled = CompiledRule.model_validate(
            {
                "id": rule_id,
                "priority": priority,
                "enabled": True,
                "when": item["when"],
                "then": then_clean,
                "stop": item["stop"],
            }
        )
    except (ValidationError, ValueError) as exc:
        return None, [f"Pydantic schema validation failed: {exc}"]

    verify_errors = verify_compiled_rule(rule_text, compiled)
    if verify_errors:
        return None, verify_errors

    return compiled, []


def _to_cache_entry(rule: CompiledRule) -> tuple[dict[str, Any], dict[str, Any], bool]:
    assert rule.when is not None and rule.then is not None
    when_dict = rule.when.model_dump(by_alias=True)
    then_dict = rule.then.model_dump(mode="json")
    return (copy.deepcopy(when_dict), copy.deepcopy(then_dict), bool(rule.stop))


def _build_batch_prompt(misses: list[tuple[str, str]]) -> str:
    payload = [{"id": rid, "text": text} for rid, text in misses]
    return (
        "Compile every rule below into the exact Night Watch Rule Language JSON format.\n"
        'Return ONLY a JSON object of shape {"rules": [{"id": ..., "when": ..., '
        '"then": {"decision": ..., "reason": ..., "freeze": ...}, "stop": ...}]}.\n'
        "Preserve every rule id, every exact integer threshold, and every double-quoted string "
        "character-for-character.\n\n"
        f"INPUT RULES:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _build_repair_prompt(
    failures: list[tuple[str, str, Any, list[str]]],
) -> str:
    payload = [
        {
            "id": rid,
            "text": text,
            "previous_output": prev,
            "errors": errs,
        }
        for rid, text, prev, errs in failures
    ]
    return (
        "The following rule(s) failed deterministic Night Watch schema or §1.7 verification.\n"
        "Fix EVERY listed error while keeping full compliance with Rule Language §§1.1-1.7 and §2.\n"
        'Return ONLY a JSON object of shape {"rules": [{"id": ..., "when": ..., '
        '"then": {"decision": ..., "reason": ..., "freeze": ...}, "stop": ...}]} '
        "containing ONLY these failing rule id(s).\n\n"
        f"FAILING RULES:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, CompilationError)):
        return False
    if isinstance(exc, genai_errors.ClientError):
        return exc.code == 408
    if isinstance(exc, genai_errors.ServerError):
        return False
    return True


def _parse_extra_fallbacks() -> tuple[str, ...]:
    raw = os.getenv("GEMINI_EXTRA_FALLBACK_MODELS")
    if raw is None:
        return DEFAULT_EXTRA_FALLBACK_MODELS
    return tuple(m.strip() for m in raw.split(",") if m.strip())


async def _race_tasks_first_success(
    tasks: dict[asyncio.Task[str], str],
    deadline: float,
    prior_errors: list[str] | None = None,
) -> tuple[str, str]:
    """Wait on running model tasks and return (model_name, text) of the first success."""
    errors: list[str] = list(prior_errors) if prior_errors else []
    pending: set[asyncio.Task[str]] = set(tasks.keys())
    try:
        while pending:
            rem = deadline - time.monotonic()
            if rem <= 0.02:
                errors.append("TimeoutError: compilation deadline reached")
                break
            done, pending = await asyncio.wait(
                pending, timeout=rem, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                errors.append("TimeoutError: compilation deadline reached")
                break
            for t in done:
                mname = tasks[t]
                try:
                    return mname, t.result()
                except CompilationError:
                    raise
                except Exception as exc:
                    err_str = f"{mname}: {type(exc).__name__}: {exc}"
                    errors.append(err_str)
                    logger.warning(
                        "compiler.model_attempt_failed",
                        model=mname,
                        error=f"{type(exc).__name__}: {exc}",
                    )
    finally:
        for t in list(tasks.keys()):
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks.keys(), return_exceptions=True)

    raise CompilationError(
        "All compiler model attempts failed: " + "; ".join(errors)
    )


def _thinking_config_for_model(model_name: str) -> types.ThinkingConfig | None:
    norm = model_name.lower().removeprefix("models/")
    if norm.startswith("gemini-2.5"):
        return types.ThinkingConfig(thinking_budget=0)
    if norm.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level="MINIMAL")
    return None


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class GeminiRuleCompiler:
    """Async batch Gemini rule compiler with LRU cache, rate limiting, retries, fallback, and repair."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        rpm_limit: int | None = None,
        timeout_sec: float | None = None,
        generate_fn: GenerateFn | None = None,
        cache_maxsize: int = 4096,
        vertexai: bool | None = None,
    ) -> None:
        self.api_key: str | None = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        )
        self.model: str = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.fallback_model: str | None = (
            fallback_model
            if fallback_model is not None
            else (os.getenv("GEMINI_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL)
        )
        self.rpm_limit: int = (
            rpm_limit
            if rpm_limit is not None
            else int(os.getenv("GEMINI_RPM_LIMIT", str(DEFAULT_RPM_LIMIT)))
        )
        self.timeout_sec: float = (
            timeout_sec
            if timeout_sec is not None
            else float(os.getenv("COMPILE_TIMEOUT_SEC", str(DEFAULT_TIMEOUT_SEC)))
        )
        self.vertexai: bool = (
            vertexai if vertexai is not None else _parse_bool_env("GEMINI_VERTEXAI", False)
        )
        self.extra_fallback_models: tuple[str, ...] = _parse_extra_fallbacks()
        self._generate_fn: GenerateFn | None = generate_fn
        self.cache: LRUCache[str, tuple[dict[str, Any], dict[str, Any], bool]] = LRUCache(
            maxsize=cache_maxsize
        )
        self._limiter: AsyncLimiter = AsyncLimiter(max(1, self.rpm_limit), 60)
        self._client: genai.Client | None = None
        self._no_thinking_models: set[str] = set()

    def _get_client(self) -> genai.Client:
        if self._client is None:
            key = self.api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise CompilationError("GEMINI_API_KEY is not configured")
            if self.vertexai:
                self._client = genai.Client(vertexai=True, api_key=key)
            else:
                self._client = genai.Client(api_key=key)
        return self._client

    async def _call_single_model_once(
        self,
        model_name: str,
        user_prompt: str,
        timeout: float,
    ) -> str:
        if timeout <= 0.02:
            raise asyncio.TimeoutError("Compilation timeout budget exhausted")

        if self._generate_fn is not None:
            async def _run_fake() -> str:
                async with self._limiter:
                    return await self._generate_fn(model_name, SYSTEM_PROMPT, user_prompt)  # type: ignore[misc]

            return await asyncio.wait_for(_run_fake(), timeout=timeout)

        client = self._get_client()
        thinking_cfg = (
            None
            if model_name in self._no_thinking_models
            else _thinking_config_for_model(model_name)
        )
        started = time.monotonic()

        async def _do_request(t_cfg: types.ThinkingConfig | None) -> str:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0.02:
                raise asyncio.TimeoutError("Per-model compilation timeout exceeded")

            cfg_kwargs: dict[str, Any] = {
                "system_instruction": SYSTEM_PROMPT,
                "temperature": 0.0,
                "response_mime_type": "application/json",
            }
            if t_cfg is not None:
                cfg_kwargs["thinking_config"] = t_cfg
            config = types.GenerateContentConfig(**cfg_kwargs)

            async def _limited_call() -> Any:
                async with self._limiter:
                    return await client.aio.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=config,
                    )

            resp = await asyncio.wait_for(_limited_call(), timeout=remaining)
            text = resp.text
            if not text:
                raise RuntimeError(f"Empty response from Gemini model {model_name}")
            return text

        try:
            return await _do_request(thinking_cfg)
        except genai_errors.ClientError as exc:
            if thinking_cfg is not None and (exc.code == 400 or "thinking" in str(exc).lower()):
                logger.warning(
                    "compiler.thinking_config_rejected",
                    model=model_name,
                    error=str(exc),
                )
                self._no_thinking_models.add(model_name)
                return await _do_request(None)
            raise

    async def _call_model_with_retries(
        self,
        model_name: str,
        user_prompt: str,
        budget_sec: float,
    ) -> str:
        model_deadline = time.monotonic() + budget_sec
        async for attempt in stamina.retry_context(
            on=_is_retryable_error,
            attempts=2,
            timeout=max(0.05, budget_sec),
            wait_initial=0.05,
            wait_max=0.25,
            wait_jitter=0.02,
        ):
            with attempt:
                remaining = model_deadline - time.monotonic()
                if remaining <= 0.02:
                    raise asyncio.TimeoutError("Model retry budget exhausted")
                return await self._call_single_model_once(model_name, user_prompt, remaining)
        raise RuntimeError(f"Exhausted retries for model {model_name}")

    async def _invoke_llm(self, user_prompt: str, deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise CompilationError("Compilation timeout budget exhausted")

        fallbacks: list[str] = []
        if self.fallback_model and self.fallback_model != self.model:
            fallbacks.append(self.fallback_model)
        if self._generate_fn is None:
            for m in self.extra_fallback_models:
                if m and m != self.model and m not in fallbacks:
                    fallbacks.append(m)

        # Deterministic sequential path for injected test generate_fn (or when no fallbacks).
        if self._generate_fn is not None or not fallbacks:
            has_fallback = bool(fallbacks)
            primary_budget = remaining * 0.70 if has_fallback else remaining
            primary_err: Exception | None = None
            try:
                return await self._call_model_with_retries(
                    self.model, user_prompt, primary_budget
                )
            except CompilationError:
                raise
            except Exception as exc:
                primary_err = exc
                logger.warning(
                    "compiler.primary_model_failed",
                    model=self.model,
                    fallback_model=fallbacks[0] if has_fallback else None,
                    error=f"{type(exc).__name__}: {exc}",
                )

            if has_fallback:
                fallback_remaining = deadline - time.monotonic()
                if fallback_remaining > 0.05:
                    try:
                        return await self._call_model_with_retries(
                            fallbacks[0], user_prompt, fallback_remaining
                        )
                    except CompilationError:
                        raise
                    except Exception as fallback_exc:
                        logger.error(
                            "compiler.fallback_model_failed",
                            fallback_model=fallbacks[0],
                            error=f"{type(fallback_exc).__name__}: {fallback_exc}",
                        )
                        raise CompilationError(
                            f"Primary ({self.model}: {type(primary_err).__name__}: {primary_err}) and fallback "
                            f"({fallbacks[0]}: {type(fallback_exc).__name__}: {fallback_exc}) compilation failed"
                        ) from fallback_exc

            raise CompilationError(
                f"Compilation failed on {self.model}: {type(primary_err).__name__}: {primary_err}"
            ) from primary_err

        # Live Gemini path: fast single-call happy path, immediate parallel failover on 503/429,
        # and hedged parallel fallback if primary takes longer than DEFAULT_HEDGE_DELAY_SEC.
        primary_task: asyncio.Task[str] = asyncio.create_task(
            self._call_single_model_once(self.model, user_prompt, remaining)
        )
        hedge_wait = min(DEFAULT_HEDGE_DELAY_SEC, remaining * 0.55)
        done, _ = await asyncio.wait({primary_task}, timeout=hedge_wait)

        prior_errors: list[str] = []
        race_tasks: dict[asyncio.Task[str], str] = {}

        if done:
            try:
                return primary_task.result()
            except CompilationError:
                raise
            except Exception as exc:
                prior_errors.append(f"{self.model}: {type(exc).__name__}: {exc}")
                logger.warning(
                    "compiler.primary_fast_failover",
                    model=self.model,
                    fallbacks=fallbacks,
                    error=f"{type(exc).__name__}: {exc}",
                )
                rem_after = deadline - time.monotonic()
                if rem_after <= 0.05:
                    raise CompilationError(
                        f"Compilation failed on {self.model} with no budget left: {type(exc).__name__}: {exc}"
                    ) from exc

                # Retry primary once after a tiny pause alongside all fallbacks in parallel.
                async def _delayed_primary_retry(rem_budget: float) -> str:
                    await asyncio.sleep(0.25)
                    return await self._call_single_model_once(
                        self.model, user_prompt, max(0.05, rem_budget - 0.25)
                    )

                race_tasks[asyncio.create_task(_delayed_primary_retry(rem_after))] = (
                    f"{self.model}#retry"
                )
        else:
            # Primary is still in-flight past hedge_wait -> keep it alive and hedge fallbacks!
            logger.info(
                "compiler.hedging_fallbacks",
                model=self.model,
                fallbacks=fallbacks,
                elapsed_sec=round(hedge_wait, 2),
            )
            race_tasks[primary_task] = self.model

        rem_now = deadline - time.monotonic()
        if rem_now <= 0.05:
            if not primary_task.done():
                primary_task.cancel()
                await asyncio.gather(primary_task, return_exceptions=True)
            raise CompilationError(
                "Compilation timeout budget exhausted: " + "; ".join(prior_errors)
            )

        for fb_model in fallbacks:
            race_tasks[
                asyncio.create_task(
                    self._call_single_model_once(fb_model, user_prompt, rem_now)
                )
            ] = fb_model

        winner_model, winner_text = await _race_tasks_first_success(
            race_tasks, deadline, prior_errors=prior_errors
        )
        if winner_model != self.model:
            logger.info("compiler.fallback_won", winner=winner_model)
        return winner_text

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        """Compile a raw ruleset JSON dict into a verified CompiledRuleset."""
        version, default_decision, default_reason, parsed_rules = _parse_raw_ruleset(
            raw_ruleset
        )

        resolved_by_text: dict[str, tuple[dict[str, Any], dict[str, Any], bool]] = {}
        misses: list[tuple[str, str]] = []
        miss_priority: dict[str, int] = {}
        seen_miss_texts: set[str] = set()

        for rule in parsed_rules:
            if not rule.enabled:
                continue
            cached = self.cache.get(rule.text)
            if cached is not None:
                resolved_by_text[rule.text] = cached
            elif rule.text not in seen_miss_texts:
                seen_miss_texts.add(rule.text)
                misses.append((rule.id, rule.text))
                miss_priority[rule.id] = rule.priority

        if misses:
            deadline = time.monotonic() + self.timeout_sec
            batch_prompt = _build_batch_prompt(misses)
            raw_output = await self._invoke_llm(batch_prompt, deadline)
            parsed_map, parse_error = _parse_llm_rules_json(raw_output)

            failures: list[tuple[str, str, Any, list[str]]] = []
            for rep_id, rule_text in misses:
                if parse_error is not None:
                    failures.append((rep_id, rule_text, raw_output[:1000], [parse_error]))
                    continue
                item = parsed_map.get(rep_id)
                compiled, errs = _validate_and_verify_item(
                    rep_id, miss_priority[rep_id], rule_text, item
                )
                if compiled is not None:
                    entry = _to_cache_entry(compiled)
                    resolved_by_text[rule_text] = entry
                    self.cache[rule_text] = entry
                else:
                    failures.append((rep_id, rule_text, item, errs))

            if failures:
                if deadline - time.monotonic() <= 0.05:
                    raise CompilationError(
                        "Compilation failed verification and timeout budget exhausted before repair: "
                        + "; ".join(f"{rid}: {errs}" for rid, _, _, errs in failures)
                    )

                logger.warning(
                    "compiler.repair_attempt",
                    failing_rule_ids=[rid for rid, _, _, _ in failures],
                    errors={rid: errs for rid, _, _, errs in failures},
                )
                repair_prompt = _build_repair_prompt(failures)
                repair_output = await self._invoke_llm(repair_prompt, deadline)
                repair_map, repair_parse_err = _parse_llm_rules_json(repair_output)

                still_failing: list[str] = []
                for rep_id, rule_text, _, _ in failures:
                    if repair_parse_err is not None:
                        still_failing.append(f"{rep_id}: [{repair_parse_err}]")
                        continue
                    item = repair_map.get(rep_id)
                    compiled, errs = _validate_and_verify_item(
                        rep_id, miss_priority[rep_id], rule_text, item
                    )
                    if compiled is not None:
                        entry = _to_cache_entry(compiled)
                        resolved_by_text[rule_text] = entry
                        self.cache[rule_text] = entry
                    else:
                        still_failing.append(f"{rep_id}: {errs}")

                if still_failing:
                    raise CompilationError(
                        "Compilation failed after targeted repair: "
                        + "; ".join(still_failing)
                    )

        compiled_rules: list[CompiledRule] = []
        for rule in parsed_rules:
            if not rule.enabled:
                compiled_rules.append(
                    CompiledRule(
                        id=rule.id,
                        priority=rule.priority,
                        enabled=False,
                        when=None,
                        then=None,
                        stop=False,
                    )
                )
            else:
                when_dict, then_dict, stop_bool = resolved_by_text[rule.text]
                compiled_rules.append(
                    CompiledRule.model_validate(
                        {
                            "id": rule.id,
                            "priority": rule.priority,
                            "enabled": True,
                            "when": copy.deepcopy(when_dict),
                            "then": copy.deepcopy(then_dict),
                            "stop": stop_bool,
                        }
                    )
                )

        return CompiledRuleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=compiled_rules,
        )
