"""Selective physical placement for native Todo memory updates.

The host agent still decides the complete Todo snapshot.  This module makes
that snapshot logically visible at once in an ordered shadow journal and uses
lag-one provider cache usage only to choose when to fold the journal into the
stable prompt prefix.  Cache feedback cannot create, edit, rank, or delete a
Todo item.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import Iterable

from .canonical import canonical_json, sha256_bytes, sha256_json
from .shadow_memory import MaterializationReceipt, MemoryPatch, PatchOperation, ShadowMemory
from .types import CacheUsageReport


TODO_MEMORY_KEY = "native_todo_state"
TODO_STATUSES = frozenset({"pending", "in_progress", "completed", "cancelled"})
TODO_PRIORITIES = frozenset({"high", "medium", "low"})


@dataclass(frozen=True)
class TodoItem:
    """One item in the host agent's native Todo snapshot."""

    content: str
    status: str
    priority: str

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("todo content must be non-empty")
        if self.status not in TODO_STATUSES:
            raise ValueError(f"unsupported todo status: {self.status}")
        if self.priority not in TODO_PRIORITIES:
            raise ValueError(f"unsupported todo priority: {self.priority}")

    def as_dict(self) -> dict[str, str]:
        return {
            "content": self.content,
            "status": self.status,
            "priority": self.priority,
        }


def canonical_todo_payload(items: Iterable[TodoItem]) -> str:
    """Serialize a complete ordered Todo snapshot."""

    snapshot = tuple(items)
    if any(not isinstance(item, TodoItem) for item in snapshot):
        raise TypeError("items must contain TodoItem values")
    return canonical_json({"todos": [item.as_dict() for item in snapshot]})


def parse_todo_payload(payload: str) -> tuple[TodoItem, ...]:
    """Parse and validate the canonical snapshot stored in memory."""

    if not isinstance(payload, str):
        raise TypeError("payload must be a string")
    value = json.loads(payload)
    if not isinstance(value, dict) or set(value) != {"todos"}:
        raise ValueError("todo payload must contain exactly the todos field")
    rows = value["todos"]
    if not isinstance(rows, list):
        raise ValueError("todos must be a list")
    result: list[TodoItem] = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "content",
            "priority",
            "status",
        }:
            raise ValueError("each todo must contain content, status, and priority")
        if any(not isinstance(row[key], str) for key in row):
            raise ValueError("todo fields must be strings")
        result.append(
            TodoItem(
                content=row["content"],
                status=row["status"],
                priority=row["priority"],
            )
        )
    canonical = canonical_todo_payload(result)
    if payload != canonical:
        raise ValueError("todo payload is not canonical")
    return tuple(result)


@dataclass(frozen=True)
class TodoCandidate:
    """Immutable complete update emitted by the native Todo policy."""

    candidate_id: str
    items: tuple[TodoItem, ...]
    payload: str
    payload_sha256: str

    @classmethod
    def create(
        cls,
        candidate_id: str,
        items: Iterable[TodoItem],
    ) -> "TodoCandidate":
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        snapshot = tuple(items)
        payload = canonical_todo_payload(snapshot)
        return cls(
            candidate_id=candidate_id,
            items=snapshot,
            payload=payload,
            payload_sha256=sha256_bytes(payload.encode("utf-8")),
        )

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        expected = canonical_todo_payload(self.items)
        if self.payload != expected:
            raise ValueError("candidate payload differs from its Todo snapshot")
        if self.payload_sha256 != sha256_bytes(self.payload.encode("utf-8")):
            raise ValueError("candidate payload hash is invalid")

    def as_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "todos": [item.as_dict() for item in self.items],
            "payload": self.payload,
            "payload_sha256": self.payload_sha256,
        }

    def as_patch(self) -> MemoryPatch:
        return MemoryPatch(
            edit_id=self.candidate_id,
            key=TODO_MEMORY_KEY,
            operation=PatchOperation.SET,
            value=self.payload,
        )


class PlacementAction(str, Enum):
    NOOP = "noop"
    HOLD = "hold"
    MATERIALIZE = "materialize"


class PlacementReason(str, Enum):
    EMPTY_JOURNAL = "empty_journal"
    FINAL_OR_COMPACTION = "final_or_compaction"
    NONPOSITIVE_CACHE_MARGIN = "nonpositive_cache_margin"
    JOURNAL_SIZE_BOUND = "journal_size_bound"
    DEFERRAL_BOUND = "deferral_bound"
    REUSABLE_PREFIX = "reusable_prefix"
    FEEDBACK_UNAVAILABLE = "feedback_unavailable"


@dataclass(frozen=True)
class SelectiveMaterializationConfig:
    """Safety bounds and provider prices; no learned reuse threshold."""

    max_pending_candidates: int = 3
    max_deferral_calls: int = 3
    uncached_input_price_units: int = 300
    cached_read_price_units: int = 60
    cache_write_price_units: int = 375

    def __post_init__(self) -> None:
        for name, value in (
            ("max_pending_candidates", self.max_pending_candidates),
            ("max_deferral_calls", self.max_deferral_calls),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be positive")
        prices = (
            self.cached_read_price_units,
            self.uncached_input_price_units,
            self.cache_write_price_units,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in prices):
            raise TypeError("price units must be integers")
        if not 0 <= prices[0] < prices[1] <= prices[2]:
            raise ValueError(
                "prices must satisfy 0 <= cached read < uncached input <= cache write"
            )


def cache_margin_units(
    report: CacheUsageReport | None,
    config: SelectiveMaterializationConfig,
) -> int | None:
    """Return realized cache value minus cache-write premium.

    Prices may be scaled by any common positive factor.  A nonpositive margin
    means the provider spent at least as much cache-write premium as it saved
    through cached reads on that call.
    """

    if report is None:
        return None
    if not (
        report.validity.cached_input
        and report.validity.cache_creation
        and report.cached_input_tokens is not None
        and report.cache_creation_input_tokens is not None
    ):
        return None
    reuse_credit = report.cached_input_tokens * (
        config.uncached_input_price_units - config.cached_read_price_units
    )
    write_premium = report.cache_creation_input_tokens * (
        config.cache_write_price_units - config.uncached_input_price_units
    )
    return reuse_credit - write_premium


@dataclass(frozen=True)
class _QueuedCandidate:
    candidate_id: str
    staged_call_index: int


@dataclass(frozen=True)
class PlacementDecision:
    call_index: int
    action: str
    reason: str
    report_sha256: str | None
    cache_margin_units: int | None
    materialized_candidate_ids: tuple[str, ...]
    pending_candidate_ids: tuple[str, ...]


class SelectiveMaterializationGate:
    """Choose physical placement without access to candidate payloads."""

    def __init__(
        self,
        config: SelectiveMaterializationConfig | None = None,
    ) -> None:
        self.config = config or SelectiveMaterializationConfig()
        self._next_call_index = 1
        self._pending: list[_QueuedCandidate] = []
        self._seen_ids: set[str] = set()

    @property
    def next_call_index(self) -> int:
        return self._next_call_index

    @property
    def pending_candidate_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self._pending)

    def decide(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        staged_candidate_ids: Iterable[str] = (),
        force_materialization: bool = False,
    ) -> PlacementDecision:
        if call_index != self._next_call_index:
            raise ValueError(
                f"expected call_index={self._next_call_index}, got {call_index}"
            )
        if displayed_report is not None:
            expected_source = call_index - 1
            if (
                expected_source < 1
                or displayed_report.source_call_index != expected_source
            ):
                raise ValueError(
                    "displayed report must come from the immediately preceding call"
                )
        if not isinstance(force_materialization, bool):
            raise TypeError("force_materialization must be a boolean")

        submitted = tuple(staged_candidate_ids)
        submitted_ids: set[str] = set()
        for candidate_id in submitted:
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise ValueError("candidate IDs must be non-empty strings")
            if candidate_id in self._seen_ids or candidate_id in submitted_ids:
                raise ValueError(f"duplicate candidate_id: {candidate_id}")
            submitted_ids.add(candidate_id)
        for candidate_id in submitted:
            self._seen_ids.add(candidate_id)
            self._pending.append(_QueuedCandidate(candidate_id, call_index))

        action = PlacementAction.HOLD
        reason = PlacementReason.FEEDBACK_UNAVAILABLE
        released: tuple[str, ...] = ()
        margin = cache_margin_units(displayed_report, self.config)

        if not self._pending:
            action = PlacementAction.NOOP
            reason = PlacementReason.EMPTY_JOURNAL
        elif force_materialization:
            action = PlacementAction.MATERIALIZE
            reason = PlacementReason.FINAL_OR_COMPACTION
        elif margin is not None and margin <= 0:
            action = PlacementAction.MATERIALIZE
            reason = PlacementReason.NONPOSITIVE_CACHE_MARGIN
        elif len(self._pending) >= self.config.max_pending_candidates:
            action = PlacementAction.MATERIALIZE
            reason = PlacementReason.JOURNAL_SIZE_BOUND
        elif (
            call_index - self._pending[0].staged_call_index
            >= self.config.max_deferral_calls
        ):
            action = PlacementAction.MATERIALIZE
            reason = PlacementReason.DEFERRAL_BOUND
        elif margin is not None:
            reason = PlacementReason.REUSABLE_PREFIX

        if action is PlacementAction.MATERIALIZE:
            released = self.pending_candidate_ids
            self._pending.clear()

        decision = PlacementDecision(
            call_index=call_index,
            action=action.value,
            reason=reason.value,
            report_sha256=(
                None
                if displayed_report is None
                else sha256_json(displayed_report.as_dict())
            ),
            cache_margin_units=margin,
            materialized_candidate_ids=released,
            pending_candidate_ids=self.pending_candidate_ids,
        )
        self._next_call_index += 1
        return decision


@dataclass(frozen=True)
class TodoPlacementTransition:
    call_index: int
    staged_candidate: TodoCandidate | None
    decision: PlacementDecision
    materialization: MaterializationReceipt | None
    stable_memory_sha256: str
    stable_prefix_sha256: str
    shadow_suffix_sha256: str
    logical_memory_sha256: str
    logical_payload_sha256: str
    candidate_stream_sha256: str


class TodoSelectiveMaterializer:
    """Minimal adapter from native Todo snapshots to stable/shadow placement."""

    def __init__(
        self,
        initial_items: Iterable[TodoItem] = (),
        config: SelectiveMaterializationConfig | None = None,
    ) -> None:
        initial_payload = canonical_todo_payload(initial_items)
        self.memory = ShadowMemory({TODO_MEMORY_KEY: initial_payload})
        self.gate = SelectiveMaterializationGate(config)
        self._candidate_stream: list[tuple[str, str]] = []

    @property
    def logical_items(self) -> tuple[TodoItem, ...]:
        return parse_todo_payload(self.memory.logical_view[TODO_MEMORY_KEY])

    @property
    def candidate_stream(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._candidate_stream)

    def rendered_memory_bytes(self, preamble: bytes = b"") -> bytes:
        """Render memory only; cache reports have no path into task text."""

        return self.memory.stable_prefix_bytes(preamble) + self.memory.shadow_suffix_bytes()

    def advance(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        candidate: TodoCandidate | None = None,
        force_materialization: bool = False,
    ) -> TodoPlacementTransition:
        if call_index != self.gate.next_call_index:
            raise ValueError(
                f"expected call_index={self.gate.next_call_index}, got {call_index}"
            )
        if displayed_report is not None:
            expected_source = call_index - 1
            if (
                expected_source < 1
                or displayed_report.source_call_index != expected_source
            ):
                raise ValueError(
                    "displayed report must come from the immediately preceding call"
                )
        if not isinstance(force_materialization, bool):
            raise TypeError("force_materialization must be a boolean")

        staged_ids: tuple[str, ...] = ()
        if candidate is not None:
            if not isinstance(candidate, TodoCandidate):
                raise TypeError("candidate must be a TodoCandidate")
            if candidate.candidate_id in {
                candidate_id for candidate_id, _ in self._candidate_stream
            }:
                raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
            self.memory.stage((candidate.as_patch(),))
            self._candidate_stream.append(
                (candidate.candidate_id, candidate.payload_sha256)
            )
            staged_ids = (candidate.candidate_id,)

        decision = self.gate.decide(
            call_index=call_index,
            displayed_report=displayed_report,
            staged_candidate_ids=staged_ids,
            force_materialization=force_materialization,
        )
        materialization = (
            self.memory.materialize(decision.materialized_candidate_ids)
            if decision.materialized_candidate_ids
            else None
        )
        logical_payload = self.memory.logical_view[TODO_MEMORY_KEY]
        return TodoPlacementTransition(
            call_index=call_index,
            staged_candidate=candidate,
            decision=decision,
            materialization=materialization,
            stable_memory_sha256=self.memory.stable_sha256,
            stable_prefix_sha256=sha256_bytes(self.memory.stable_prefix_bytes()),
            shadow_suffix_sha256=sha256_bytes(self.memory.shadow_suffix_bytes()),
            logical_memory_sha256=self.memory.logical_sha256,
            logical_payload_sha256=sha256_bytes(logical_payload.encode("utf-8")),
            candidate_stream_sha256=sha256_json(self._candidate_stream),
        )
