"""Prefix-preserving shadow memory for cache-sensitive materialization.

An existing memory policy still decides *what* to remember.  CacheScope places
those edits in an ordered suffix-resident shadow log, where they are visible
immediately, and uses the lagged provider report only to decide *when* to fold
the log into the stable memory prefix.

For committed memory ``M`` and shadow log ``J``, the agent reads the logical
view ``V = apply(M, J)``.  Materialization replaces ``M`` with ``V`` and clears
``J``.  It therefore changes prompt placement without changing memory
semantics.  This module is deliberately a small state machine, not a memory
framework or edit generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping

from .canonical import canonical_json, sha256_bytes, sha256_json
from .commit_scheduler import (
    CacheAwareCommitScheduler,
    CommitDecision,
    EditCandidate,
)
from .types import CacheUsageReport


class PatchOperation(str, Enum):
    SET = "set"
    DELETE = "delete"


class PlacementAction(str, Enum):
    """Placement chosen by the agent after seeing the displayed report."""

    NOOP = "noop"
    STAGE = "stage"
    MATERIALIZE = "materialize"


@dataclass(frozen=True)
class MemoryPatch:
    """One semantic edit emitted by an unchanged upstream memory policy."""

    edit_id: str
    key: str
    operation: PatchOperation
    value: str | None = None
    semantic_urgent: bool = False

    def __post_init__(self) -> None:
        if not self.edit_id.strip():
            raise ValueError("edit_id must be non-empty")
        if not self.key.strip():
            raise ValueError("key must be non-empty")
        if not isinstance(self.operation, PatchOperation):
            raise TypeError("operation must be a PatchOperation")
        if self.operation is PatchOperation.SET and not isinstance(self.value, str):
            raise ValueError("a set patch requires a string value")
        if self.operation is PatchOperation.DELETE and self.value is not None:
            raise ValueError("a delete patch cannot carry a value")
        if not isinstance(self.semantic_urgent, bool):
            raise TypeError("semantic_urgent must be a boolean")

    def as_dict(self) -> dict[str, object]:
        return {
            "edit_id": self.edit_id,
            "key": self.key,
            "operation": self.operation.value,
            "value": self.value,
            "semantic_urgent": self.semantic_urgent,
        }


def apply_patches(
    base: Mapping[str, str],
    patches: Iterable[MemoryPatch],
) -> dict[str, str]:
    """Apply an ordered patch sequence without mutating ``base``."""

    result = dict(base)
    for patch in patches:
        if not isinstance(patch, MemoryPatch):
            raise TypeError("patches must contain MemoryPatch values")
        if patch.operation is PatchOperation.SET:
            assert patch.value is not None
            result[patch.key] = patch.value
        else:
            result.pop(patch.key, None)
    return result


@dataclass(frozen=True)
class MaterializationReceipt:
    committed_edit_ids: tuple[str, ...]
    stable_before_sha256: str
    stable_after_sha256: str
    logical_before_sha256: str
    logical_after_sha256: str


class ShadowMemory:
    """Maintain a stable committed prefix and an immediately visible log."""

    def __init__(self, initial: Mapping[str, str]) -> None:
        if not isinstance(initial, Mapping):
            raise TypeError("initial must be a mapping")
        if any(not isinstance(key, str) or not key.strip() for key in initial):
            raise ValueError("memory keys must be non-empty strings")
        if any(not isinstance(value, str) for value in initial.values()):
            raise ValueError("memory values must be strings")
        self._committed = dict(initial)
        self._journal: list[MemoryPatch] = []
        self._seen_ids: set[str] = set()

    @property
    def committed_view(self) -> dict[str, str]:
        return dict(self._committed)

    @property
    def logical_view(self) -> dict[str, str]:
        return apply_patches(self._committed, self._journal)

    @property
    def pending(self) -> tuple[MemoryPatch, ...]:
        return tuple(self._journal)

    @property
    def stable_sha256(self) -> str:
        return sha256_json(self._committed)

    @property
    def logical_sha256(self) -> str:
        return sha256_json(self.logical_view)

    def stable_prefix_bytes(self, preamble: bytes = b"") -> bytes:
        """Serialize only bytes that precede the mutable shadow log."""

        if not isinstance(preamble, bytes):
            raise TypeError("preamble must be bytes")
        memory = canonical_json(self._committed).encode("utf-8")
        return preamble + b"\n<persistent_memory>" + memory + b"</persistent_memory>"

    def shadow_suffix_bytes(self) -> bytes:
        """Serialize the ordered logical overrides after the stable prefix."""

        payload = [patch.as_dict() for patch in self._journal]
        return (
            b"\n<shadow_memory_log>"
            + canonical_json(payload).encode("utf-8")
            + b"</shadow_memory_log>"
        )

    def stage(self, patches: Iterable[MemoryPatch]) -> tuple[MemoryPatch, ...]:
        staged = tuple(patches)
        staged_ids: set[str] = set()
        for patch in staged:
            if not isinstance(patch, MemoryPatch):
                raise TypeError("patches must contain MemoryPatch values")
            if patch.edit_id in self._seen_ids or patch.edit_id in staged_ids:
                raise ValueError(f"duplicate edit_id: {patch.edit_id}")
            staged_ids.add(patch.edit_id)
        for patch in staged:
            self._seen_ids.add(patch.edit_id)
            self._journal.append(patch)
        return staged

    def materialize(
        self,
        edit_ids: Iterable[str] | None = None,
    ) -> MaterializationReceipt:
        """Fold an ordered journal prefix into committed memory.

        Prefix-only materialization preserves edit order.  The scheduler used
        by CacheScope drains the full pending batch, but accepting an explicit
        prefix makes the invariant independently checkable at integration
        boundaries.
        """

        selected = (
            tuple(patch.edit_id for patch in self._journal)
            if edit_ids is None
            else tuple(edit_ids)
        )
        available = tuple(patch.edit_id for patch in self._journal[: len(selected)])
        if selected != available:
            raise ValueError("materialization must consume an ordered journal prefix")

        stable_before = self.stable_sha256
        logical_before = self.logical_sha256
        committed = self._journal[: len(selected)]
        self._committed = apply_patches(self._committed, committed)
        del self._journal[: len(selected)]
        receipt = MaterializationReceipt(
            committed_edit_ids=selected,
            stable_before_sha256=stable_before,
            stable_after_sha256=self.stable_sha256,
            logical_before_sha256=logical_before,
            logical_after_sha256=self.logical_sha256,
        )
        if receipt.logical_before_sha256 != receipt.logical_after_sha256:
            raise AssertionError("materialization changed the logical memory view")
        return receipt


@dataclass(frozen=True)
class ShadowTransition:
    call_index: int
    staged: tuple[MemoryPatch, ...]
    commit_decision: CommitDecision
    materialization: MaterializationReceipt | None
    stable_prefix_sha256: str
    logical_view_sha256: str
    pending_edit_ids: tuple[str, ...]


@dataclass(frozen=True)
class AgentPlacementTransition:
    call_index: int
    displayed_report_sha256: str | None
    placement: str
    staged: tuple[MemoryPatch, ...]
    materialization: MaterializationReceipt | None
    stable_prefix_sha256: str
    logical_view_sha256: str
    pending_edit_ids: tuple[str, ...]


class AgentDirectedShadowMemory:
    """Execute, but never choose, the agent's memory-placement action.

    The provider report is accepted solely to bind the causal clock and the
    resulting trace.  The caller (the frozen agent integration) supplies the
    placement action; this executor does not silently turn telemetry into a
    hidden system policy.
    """

    def __init__(self, initial: Mapping[str, str]) -> None:
        self.memory = ShadowMemory(initial)
        self._next_call_index = 1

    @property
    def next_call_index(self) -> int:
        return self._next_call_index

    def advance(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        placement: PlacementAction,
        patches: Iterable[MemoryPatch] = (),
    ) -> AgentPlacementTransition:
        if call_index != self._next_call_index:
            raise ValueError(
                f"expected call_index={self._next_call_index}, got {call_index}"
            )
        if not isinstance(placement, PlacementAction):
            raise TypeError("placement must be a PlacementAction")
        if displayed_report is not None:
            expected_source = call_index - 1
            if (
                expected_source < 1
                or displayed_report.source_call_index != expected_source
            ):
                raise ValueError(
                    "displayed report must come from the immediately preceding call"
                )

        staged = tuple(patches)
        if placement is PlacementAction.NOOP and staged:
            raise ValueError("noop cannot carry memory patches")
        if placement is PlacementAction.STAGE and not staged:
            raise ValueError("stage requires at least one memory patch")
        if placement is PlacementAction.MATERIALIZE and not (
            staged or self.memory.pending
        ):
            raise ValueError("materialize requires staged or pending memory")

        if staged:
            self.memory.stage(staged)
        materialization = (
            self.memory.materialize()
            if placement is PlacementAction.MATERIALIZE
            else None
        )
        transition = AgentPlacementTransition(
            call_index=call_index,
            displayed_report_sha256=(
                None
                if displayed_report is None
                else sha256_json(displayed_report.as_dict())
            ),
            placement=placement.value,
            staged=staged,
            materialization=materialization,
            stable_prefix_sha256=sha256_bytes(self.memory.stable_prefix_bytes()),
            logical_view_sha256=self.memory.logical_sha256,
            pending_edit_ids=tuple(item.edit_id for item in self.memory.pending),
        )
        self._next_call_index += 1
        return transition


class CacheScopedShadowMemory:
    """Deterministic reference scheduler used for eligibility and rule controls."""

    def __init__(
        self,
        initial: Mapping[str, str],
        scheduler: CacheAwareCommitScheduler | None = None,
    ) -> None:
        self.memory = ShadowMemory(initial)
        self.scheduler = scheduler or CacheAwareCommitScheduler()

    def advance(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        patches: Iterable[MemoryPatch] = (),
        force_materialization: bool = False,
    ) -> ShadowTransition:
        if call_index != self.scheduler.next_call_index:
            raise ValueError(
                f"expected call_index={self.scheduler.next_call_index}, got {call_index}"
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
        staged = self.memory.stage(patches)
        candidates = tuple(
            EditCandidate(
                edit_id=patch.edit_id,
                action_name=f"memory_{patch.operation.value}",
                arguments_sha256=sha256_json(patch.as_dict()),
                early_prefix_edit=True,
                # Staging already satisfies semantic urgency: the patch is in
                # the logical view before the next call.  Cache state governs
                # only physical placement, never whether the fact is visible.
                semantic_urgent=False,
            )
            for patch in staged
        )
        decision = self.scheduler.decide(
            call_index=call_index,
            displayed_report=displayed_report,
            candidates=candidates,
            force_commit=force_materialization,
        )
        committed_ids = tuple(item.edit_id for item in decision.committed)
        materialization = (
            self.memory.materialize(committed_ids) if committed_ids else None
        )
        stable_prefix_sha256 = sha256_bytes(self.memory.stable_prefix_bytes())
        return ShadowTransition(
            call_index=call_index,
            staged=staged,
            commit_decision=decision,
            materialization=materialization,
            stable_prefix_sha256=stable_prefix_sha256,
            logical_view_sha256=self.memory.logical_sha256,
            pending_edit_ids=tuple(item.edit_id for item in self.memory.pending),
        )
