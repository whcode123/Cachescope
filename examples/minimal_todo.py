from __future__ import annotations

from cachescope.canonical import sha256_json
from cachescope.safe_memory_boundary import (
    SafeBoundaryConfig,
    SafeTodoMemoryBoundary,
)
from cachescope.selective_materialization import TodoCandidate, TodoItem
from cachescope.types import CacheUsageReport, FieldValidity


def todo(content: str, status: str, priority: str) -> TodoItem:
    return TodoItem(content=content, status=status, priority=priority)


initial = (
    todo("Inspect the behavior", "in_progress", "high"),
    todo("Verify the change", "pending", "medium"),
)
controller = SafeTodoMemoryBoundary(
    initial,
    SafeBoundaryConfig(safety_margin_tokens=0),
    cache_boundary_tokens_before_edit=2_000,
)
controller.advance(call_index=1, displayed_report=None)

usage = {"total": 10_000, "cached": 8_000}
report = CacheUsageReport(
    provider="example",
    source_call_index=1,
    total_input_tokens=usage["total"],
    cached_input_tokens=usage["cached"],
    cache_creation_input_tokens=None,
    validity=FieldValidity(True, True, False),
    raw_usage_sha256=sha256_json(usage),
)
proposal = TodoCandidate.create(
    "status-update-1",
    (
        todo("Inspect the behavior", "completed", "high"),
        todo("Verify the change", "in_progress", "medium"),
    ),
)
transition = controller.advance(
    call_index=2,
    displayed_report=report,
    candidate=proposal,
)
print(transition.decision.action)
print(transition.decision.reason)
print(transition.decision.certificate.net_saving_units)
