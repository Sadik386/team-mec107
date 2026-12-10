"""Shared pytest configuration and test helpers for Night Watch."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models import (  # noqa: E402
    CompiledRule,
    CompiledRuleset,
    Decision,
    ReasonCode,
)


class StubRuleCompiler:
    """Deterministic in-memory RuleCompiler for unit & integration tests.

    Maps either ruleset version or individual rule text/id to precompiled
    CompiledRule objects, or raises CompilationError when configured to fail.
    """

    def __init__(
        self,
        *,
        by_version: dict[str, CompiledRuleset] | None = None,
        by_rule_id: dict[str, CompiledRule] | None = None,
        by_text: dict[str, CompiledRule] | None = None,
        fail_versions: set[str] | None = None,
        delay_sec: float = 0.0,
    ) -> None:
        self.by_version = by_version or {}
        self.by_rule_id = by_rule_id or {}
        self.by_text = by_text or {}
        self.fail_versions = fail_versions or set()
        self.delay_sec = delay_sec
        self.calls: list[dict[str, Any]] = []

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        import asyncio
        from app.compiler import CompilationError

        self.calls.append(raw_ruleset)
        if self.delay_sec > 0:
            await asyncio.sleep(self.delay_sec)

        version = raw_ruleset.get("version", "")
        if version in self.fail_versions:
            raise CompilationError(f"Simulated compilation failure for {version}")

        if version in self.by_version:
            return self.by_version[version]

        default = raw_ruleset.get("default") or {}
        default_decision = Decision(default.get("decision", "APPROVE"))
        default_reason = ReasonCode(default.get("reason", "NONE"))

        compiled_rules: list[CompiledRule] = []
        for raw_rule in raw_ruleset.get("rules", []):
            rid = raw_rule["id"]
            prio = raw_rule["priority"]
            enabled = raw_rule.get("enabled", True)
            text = raw_rule.get("text", "")
            if not enabled:
                compiled_rules.append(
                    CompiledRule(id=rid, priority=prio, enabled=False, when=None, then=None, stop=False)
                )
                continue
            template = self.by_text.get(text) or self.by_rule_id.get(rid)
            if template is None:
                raise CompilationError(f"StubRuleCompiler has no mapping for rule {rid!r}")
            compiled_rules.append(
                CompiledRule(
                    id=rid,
                    priority=prio,
                    enabled=True,
                    when=template.when,
                    then=template.then,
                    stop=template.stop,
                )
            )
        return CompiledRuleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=compiled_rules,
        )
