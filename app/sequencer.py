"""Per-session out-of-order sequencer, gap timer, deduplicator, and concurrency manager."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import structlog

from app.ledger import (
    AccountState,
    SessionState,
    make_ack_body,
    process_non_control_event,
)
from app.models import (
    FRAUD_REASONS,
    RULE_DECISIONS,
    CompiledRuleset,
    Decision,
    EventType,
    ReasonCode,
)
from app.validation import ValidatedRequest

if TYPE_CHECKING:
    from app.compiler import RuleCompiler
else:

    class RuleCompiler(Protocol):
        async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset: ...


logger = structlog.get_logger(__name__)

_COMPILATION_FAILED_RESP: tuple[int, dict[str, Any]] = (422, {"error": "COMPILATION_FAILED"})
_PAYLOAD_MISMATCH_RESP: tuple[int, dict[str, Any]] = (409, {"error": "PAYLOAD_MISMATCH"})
_STALE_SEQ_RESP: tuple[int, dict[str, Any]] = (409, {"error": "STALE_SEQ"})
_UNKNOWN_SESSION_RESP: tuple[int, dict[str, Any]] = (400, {"error": "UNKNOWN_SESSION"})


def _is_compilation_error(exc: Exception) -> bool:
    try:
        from app.compiler import CompilationError as CompilerCompilationError
    except ImportError:
        return type(exc).__name__ == "CompilationError"
    return isinstance(exc, CompilerCompilationError)


def _build_default_ruleset(raw_rules: dict[str, Any]) -> CompiledRuleset:
    """Construct an empty CompiledRuleset preserving the ruleset's default outcome."""
    version = str(raw_rules.get("version", ""))
    default_decision = Decision.APPROVE
    default_reason = ReasonCode.NONE

    default_block = raw_rules.get("default")
    if isinstance(default_block, dict):
        raw_dec = default_block.get("decision")
        raw_rsn = default_block.get("reason")
        if isinstance(raw_dec, str):
            try:
                dec = Decision(raw_dec)
                if dec in RULE_DECISIONS:
                    default_decision = dec
            except ValueError:
                pass
        if isinstance(raw_rsn, str):
            try:
                rsn = ReasonCode(raw_rsn)
                if rsn in FRAUD_REASONS:
                    default_reason = rsn
            except ValueError:
                pass

    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=[],
    )


@dataclass(slots=True)
class PendingSlot:
    req: ValidatedRequest
    waiters: list[asyncio.Future[tuple[int, dict[str, Any]]]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CompletedSlot:
    canonical_json: str
    status: int
    body: dict[str, Any]


class SessionRunner:
    """Single-driver asyncio sequencer guaranteeing strict seq order per session."""

    def __init__(self, state: SessionState, compiler: RuleCompiler) -> None:
        self.state = state
        self._compiler = compiler
        self.next_seq: int = 1
        self.pending: dict[int, PendingSlot] = {}
        self.completed: dict[int, CompletedSlot] = {}
        self.skipped: set[int] = set()
        self.wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(
                self._run_loop(),
                name=f"session-runner-{self.state.session_id}",
            )

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, req: ValidatedRequest) -> tuple[int, dict[str, Any]]:
        """Deduplicate, reject stale/mismatched seqs, or enqueue and await turn."""
        seq = req.seq

        # 1. Check completed cache first (exact duplicate vs payload mismatch).
        done = self.completed.get(seq)
        if done is not None:
            if done.canonical_json == req.canonical_json:
                return (done.status, done.body)
            return _PAYLOAD_MISMATCH_RESP

        # 2. Check in-flight / buffered pending slots.
        slot = self.pending.get(seq)
        if slot is not None:
            if slot.req.canonical_json == req.canonical_json:
                fut: asyncio.Future[tuple[int, dict[str, Any]]] = (
                    asyncio.get_running_loop().create_future()
                )
                slot.waiters.append(fut)
                return await fut
            return _PAYLOAD_MISMATCH_RESP

        # 3. Check skipped / stale sequence numbers.
        if seq in self.skipped or seq < self.next_seq:
            return _STALE_SEQ_RESP

        # 4. Buffer new event and wake the session driver.
        fut = asyncio.get_running_loop().create_future()
        self.pending[seq] = PendingSlot(req=req, waiters=[fut])
        self.wake.set()
        return await fut

    async def _execute_request(self, req: ValidatedRequest) -> tuple[int, dict[str, Any]]:
        et = req.event_type

        if et == EventType.SESSION_START:
            raw_rules = req.raw["config"]["rules"]
            try:
                compiled = await self._compiler.compile_ruleset(raw_rules)
            except Exception as exc:
                if _is_compilation_error(exc):
                    logger.warning(
                        "session_start_compilation_failed",
                        session_id=self.state.session_id,
                        seq=req.seq,
                        error=str(exc),
                    )
                    return _COMPILATION_FAILED_RESP
                raise
            self.state.ruleset = compiled
            self.state.history.append(req.seq, req.ts_sec, et, req.raw)
            return (200, make_ack_body())

        if et == EventType.RULES_UPDATE:
            raw_rules = req.raw["rules"]
            try:
                compiled = await self._compiler.compile_ruleset(raw_rules)
            except Exception as exc:
                if _is_compilation_error(exc):
                    logger.warning(
                        "rules_update_compilation_failed",
                        session_id=self.state.session_id,
                        seq=req.seq,
                        error=str(exc),
                    )
                    return _COMPILATION_FAILED_RESP
                raise
            self.state.ruleset = compiled
            self.state.history.append(req.seq, req.ts_sec, et, req.raw)
            return (200, make_ack_body())

        body = process_non_control_event(self.state, req)
        return (200, body)

    def _skip_gap(self) -> None:
        target_seq = min(self.pending)
        for missing_seq in range(self.next_seq, target_seq):
            self.skipped.add(missing_seq)
        logger.info(
            "sequencer_gap_skipped",
            session_id=self.state.session_id,
            from_seq=self.next_seq,
            to_seq=target_seq,
        )
        self.next_seq = target_seq

    async def _run_loop(self) -> None:
        loop = asyncio.get_running_loop()
        gap_wait_start: float | None = None
        try:
            while True:
                # 1. Execute next_seq immediately if present.
                if self.next_seq in self.pending:
                    gap_wait_start = None
                    seq = self.next_seq
                    slot = self.pending[seq]
                    try:
                        status, body = await self._execute_request(slot.req)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.exception(
                            "session_event_execution_error",
                            session_id=self.state.session_id,
                            seq=seq,
                        )
                        del self.pending[seq]
                        self.next_seq = seq + 1
                        for fut in slot.waiters:
                            if not fut.done():
                                fut.set_exception(exc)
                        continue

                    self.completed[seq] = CompletedSlot(
                        canonical_json=slot.req.canonical_json,
                        status=status,
                        body=body,
                    )
                    del self.pending[seq]
                    self.next_seq = seq + 1
                    for fut in slot.waiters:
                        if not fut.done():
                            fut.set_result((status, body))
                    continue

                # 2. Nothing buffered: sleep indefinitely until an event arrives.
                if not self.pending:
                    gap_wait_start = None
                    self.wake.clear()
                    await self.wake.wait()
                    continue

                # 3. Buffered future events exist while next_seq is missing: wait up to gap_timeout.
                now = loop.time()
                if gap_wait_start is None:
                    gap_wait_start = now

                timeout_sec = self.state.gap_timeout_ms / 1000.0
                remaining = timeout_sec - (now - gap_wait_start)
                if remaining <= 0:
                    self._skip_gap()
                    gap_wait_start = None
                    continue

                self.wake.clear()
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=remaining)
                except TimeoutError:
                    if self.next_seq not in self.pending and self.pending:
                        self._skip_gap()
                        gap_wait_start = None
        except asyncio.CancelledError:
            for slot in self.pending.values():
                for fut in slot.waiters:
                    if not fut.done():
                        fut.cancel()
            raise


class SessionManager:
    """Registry of isolated per-session runners."""

    def __init__(self, compiler: RuleCompiler) -> None:
        self._compiler = compiler
        self._runners: dict[str, SessionRunner] = {}

    def get_session(self, session_id: str) -> SessionState | None:
        runner = self._runners.get(session_id)
        return runner.state if runner is not None else None

    async def handle(self, req: ValidatedRequest) -> tuple[int, dict[str, Any]]:
        runner = self._runners.get(req.session_id)
        if runner is None:
            if req.event_type != EventType.SESSION_START:
                return _UNKNOWN_SESSION_RESP
            cfg = req.raw["config"]
            accounts = {
                acc["account_id"]: AccountState(
                    account_id=acc["account_id"],
                    customer_id=acc["customer_id"],
                    balance=acc["balance"],
                )
                for acc in cfg["accounts"]
            }
            state = SessionState(
                session_id=req.session_id,
                hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
                gap_timeout_ms=cfg["gap_timeout_ms"],
                accounts=accounts,
                ruleset=_build_default_ruleset(cfg["rules"]),
            )
            runner = SessionRunner(state=state, compiler=self._compiler)
            self._runners[req.session_id] = runner
            runner.start()

        return await runner.submit(req)

    async def close(self) -> None:
        runners = list(self._runners.values())
        if runners:
            await asyncio.gather(*(r.close() for r in runners), return_exceptions=True)
