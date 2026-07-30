"""Baseline-preserving placement for agent-proposed Todo updates.

The task policy proposes the complete Todo snapshot without cache feedback.
This module freezes that proposal, makes it logically visible immediately, and
allows lag-one provider feedback to change only its physical placement:

* ``PASS`` materializes the candidate exactly as the cache-blind baseline;
* ``HOLD`` keeps a status-only candidate in a suffix-resident shadow journal;
* ``FLUSH`` folds the pending journal into the stable prefix.

``HOLD`` is available only when a conservative, independently recomputable
one-call cost certificate is positive.  Missing telemetry, semantic changes,
final boundaries, and expired deferrals all fall back to immediate
materialization.  The controller cannot create or modify Todo content and has
no task-tool interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .canonical import canonical_json, sha256_bytes, sha256_json
from .selective_materialization import (
    TODO_MEMORY_KEY,
    TodoCandidate,
    TodoItem,
    canonical_todo_payload,
    parse_todo_payload,
)
from .shadow_memory import MaterializationReceipt, MemoryPatch, ShadowMemory
from .types import CacheUsageReport


class TodoUpdateClass(str, Enum):
    NO_OP = "no_op"
    STATUS_ONLY = "status_only"
    SEMANTIC = "semantic"


class SafePlacementAction(str, Enum):
    NOOP = "noop"
    PASS = "pass"
    HOLD = "hold"
    FLUSH = "flush"


class SafePlacementReason(str, Enum):
    EMPTY = "empty"
    BASELINE_NO_OP = "baseline_no_op"
    SEMANTIC_CHANGE = "semantic_change"
    SEMANTIC_URGENCY = "semantic_urgency"
    FINAL_BOUNDARY = "final_boundary"
    EXPLICIT_FLUSH = "explicit_flush"
    DEFERRAL_LIMIT = "deferral_limit"
    FEEDBACK_UNAVAILABLE = "feedback_unavailable"
    BOUNDARY_UNAVAILABLE = "boundary_unavailable"
    NONPOSITIVE_CERTIFICATE = "nonpositive_certificate"
    POSITIVE_CERTIFICATE = "positive_certificate"


@dataclass(frozen=True)
class SafeBoundaryConfig:
    """Provider prices and a one-call semantic-safety bound.

    Prices use arbitrary common integer units per million tokens.  The
    certificate is scale invariant.  ``safety_margin_tokens`` is charged at
    the uncached-input price and prevents knife-edge HOLD decisions.
    """

    uncached_input_price_units: int = 300
    cached_input_price_units: int = 60
    safety_margin_tokens: int = 256
    boundary_calibration_padding_tokens: int = 256
    max_deferral_calls: int = 1

    def __post_init__(self) -> None:
        for name, value in (
            ("uncached_input_price_units", self.uncached_input_price_units),
            ("cached_input_price_units", self.cached_input_price_units),
            ("safety_margin_tokens", self.safety_margin_tokens),
            (
                "boundary_calibration_padding_tokens",
                self.boundary_calibration_padding_tokens,
            ),
            ("max_deferral_calls", self.max_deferral_calls),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.uncached_input_price_units <= 0:
            raise ValueError("uncached input price must be positive")
        if not 0 <= self.cached_input_price_units < self.uncached_input_price_units:
            raise ValueError(
                "cached input price must be non-negative and below uncached input"
            )
        if self.safety_margin_tokens < 0:
            raise ValueError("safety margin must be non-negative")
        if self.boundary_calibration_padding_tokens < 0:
            raise ValueError("boundary calibration padding must be non-negative")
        if self.max_deferral_calls != 1:
            raise ValueError("the safe boundary permits exactly one deferred call")


@dataclass(frozen=True)
class PlacementCertificate:
    """A conservative lower bound on one-call input-cost savings."""

    source_call_index: int | None
    report_sha256: str | None
    cache_boundary_tokens_before_edit: int | None
    cached_tokens: int | None
    reusable_tokens_behind_edit: int | None
    shadow_delta_tokens: int | None
    gross_saving_units: int | None
    shadow_overhead_units: int | None
    safety_margin_units: int
    net_saving_units: int | None
    eligible: bool


@dataclass(frozen=True)
class BoundaryCalibration:
    """One immutable structural calibration of the prefix before Todo memory."""

    cache_boundary_tokens_before_edit: int
    observed_cached_tokens: int
    padding_tokens: int
    source_call_index: int
    source_report_sha256: str


def classify_todo_update(
    before: Iterable[TodoItem],
    after: Iterable[TodoItem],
) -> TodoUpdateClass:
    """Classify a complete snapshot without interpreting its natural language."""

    left = tuple(before)
    right = tuple(after)
    if canonical_todo_payload(left) == canonical_todo_payload(right):
        return TodoUpdateClass.NO_OP
    if len(left) != len(right):
        return TodoUpdateClass.SEMANTIC
    for old, new in zip(left, right, strict=True):
        if old.content != new.content or old.priority != new.priority:
            return TodoUpdateClass.SEMANTIC
    return TodoUpdateClass.STATUS_ONLY


def placement_certificate(
    report: CacheUsageReport | None,
    *,
    cache_boundary_tokens_before_edit: int | None,
    shadow_delta_tokens: int | None,
    config: SafeBoundaryConfig,
) -> PlacementCertificate:
    """Compute a HOLD certificate from lag-one provider-native measurements.

    The gross term values only cached tokens strictly behind the edit boundary.
    The shadow journal is pessimistically charged as entirely uncached input.
    Cache-write savings are ignored, making this a lower rather than upper
    estimate under the frozen price ordering.
    """

    for name, value in (
        ("cache_boundary_tokens_before_edit", cache_boundary_tokens_before_edit),
        ("shadow_delta_tokens", shadow_delta_tokens),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer or None")

    margin = config.safety_margin_tokens * config.uncached_input_price_units
    valid = (
        report is not None
        and report.validity.cached_input
        and report.cached_input_tokens is not None
        and cache_boundary_tokens_before_edit is not None
        and shadow_delta_tokens is not None
    )
    if not valid:
        return PlacementCertificate(
            source_call_index=(
                None if report is None else report.source_call_index
            ),
            report_sha256=(
                None if report is None else sha256_json(report.as_dict())
            ),
            cache_boundary_tokens_before_edit=cache_boundary_tokens_before_edit,
            cached_tokens=(
                None if report is None else report.cached_input_tokens
            ),
            reusable_tokens_behind_edit=None,
            shadow_delta_tokens=shadow_delta_tokens,
            gross_saving_units=None,
            shadow_overhead_units=None,
            safety_margin_units=margin,
            net_saving_units=None,
            eligible=False,
        )

    assert report is not None
    assert report.cached_input_tokens is not None
    assert cache_boundary_tokens_before_edit is not None
    assert shadow_delta_tokens is not None
    reusable = max(
        report.cached_input_tokens - cache_boundary_tokens_before_edit,
        0,
    )
    gross = reusable * (
        config.uncached_input_price_units - config.cached_input_price_units
    )
    overhead = shadow_delta_tokens * config.uncached_input_price_units
    net = gross - overhead - margin
    return PlacementCertificate(
        source_call_index=report.source_call_index,
        report_sha256=sha256_json(report.as_dict()),
        cache_boundary_tokens_before_edit=cache_boundary_tokens_before_edit,
        cached_tokens=report.cached_input_tokens,
        reusable_tokens_behind_edit=reusable,
        shadow_delta_tokens=shadow_delta_tokens,
        gross_saving_units=gross,
        shadow_overhead_units=overhead,
        safety_margin_units=margin,
        net_saving_units=net,
        eligible=net > 0,
    )


def conservative_shadow_token_upper_bound(
    patches: Iterable[MemoryPatch],
) -> int:
    """Upper-bound the added shadow tokens without a provider tokenizer.

    The bound is the added UTF-8 byte count relative to an empty shadow log.
    For ordinary prompt text, every token encodes at least one byte.  The live
    controller therefore cannot understate its own shadow overhead, while an
    downstream auditor can recompute the bound from the immutable patches.
    """

    snapshot = tuple(patches)
    if any(not isinstance(patch, MemoryPatch) for patch in snapshot):
        raise TypeError("patches must contain MemoryPatch values")
    empty = (
        b"\n<shadow_memory_log>"
        + canonical_json([]).encode("utf-8")
        + b"</shadow_memory_log>"
    )
    staged = (
        b"\n<shadow_memory_log>"
        + canonical_json([patch.as_dict() for patch in snapshot]).encode("utf-8")
        + b"</shadow_memory_log>"
    )
    return max(len(staged) - len(empty), 0)


@dataclass(frozen=True)
class SafePlacementDecision:
    call_index: int
    action: str
    reason: str
    update_class: str | None
    candidate_id: str | None
    candidate_payload_sha256: str | None
    certificate: PlacementCertificate
    materialized_candidate_ids: tuple[str, ...]
    pending_candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class SafeBoundaryTransition:
    call_index: int
    decision: SafePlacementDecision
    materialization: MaterializationReceipt | None
    stable_memory_sha256: str
    stable_prefix_sha256: str
    shadow_suffix_sha256: str
    logical_memory_sha256: str
    logical_payload_sha256: str
    candidate_stream_sha256: str


@dataclass(frozen=True)
class _PendingCandidate:
    candidate_id: str
    staged_call_index: int


class SafeTodoMemoryBoundary:
    """Apply the cache-blind candidate first, then gate placement only."""

    def __init__(
        self,
        initial_items: Iterable[TodoItem] = (),
        config: SafeBoundaryConfig | None = None,
        *,
        cache_boundary_tokens_before_edit: int | None = None,
    ) -> None:
        if cache_boundary_tokens_before_edit is not None and (
            isinstance(cache_boundary_tokens_before_edit, bool)
            or not isinstance(cache_boundary_tokens_before_edit, int)
            or cache_boundary_tokens_before_edit < 0
        ):
            raise ValueError(
                "cache_boundary_tokens_before_edit must be a "
                "non-negative integer or None"
            )
        initial_payload = canonical_todo_payload(initial_items)
        self.memory = ShadowMemory({TODO_MEMORY_KEY: initial_payload})
        self.config = config or SafeBoundaryConfig()
        self._cache_boundary_tokens_before_edit = (
            cache_boundary_tokens_before_edit
        )
        self._boundary_calibration: BoundaryCalibration | None = None
        self._next_call_index = 1
        self._pending: list[_PendingCandidate] = []
        self._seen_ids: set[str] = set()
        self._candidate_stream: list[tuple[str, str]] = []

    @property
    def next_call_index(self) -> int:
        return self._next_call_index

    @property
    def logical_items(self) -> tuple[TodoItem, ...]:
        return parse_todo_payload(self.memory.logical_view[TODO_MEMORY_KEY])

    @property
    def committed_items(self) -> tuple[TodoItem, ...]:
        return parse_todo_payload(self.memory.committed_view[TODO_MEMORY_KEY])

    @property
    def pending_candidate_ids(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self._pending)

    @property
    def candidate_stream(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._candidate_stream)

    @property
    def cache_boundary_tokens_before_edit(self) -> int | None:
        return self._cache_boundary_tokens_before_edit

    @property
    def boundary_calibration(self) -> BoundaryCalibration | None:
        return self._boundary_calibration

    def freeze_cache_boundary_from_report(
        self,
        report: CacheUsageReport,
    ) -> BoundaryCalibration:
        """Calibrate once after an immediate semantic Todo materialization.

        The current call's surviving cached prefix locates the immutable prompt
        before the changed Todo block.  A frozen padding is added so the value
        is conservative.  This structural calibration does not become the
        lagged reuse signal used by the placement decision.
        """

        if not isinstance(report, CacheUsageReport):
            raise TypeError("report must be a CacheUsageReport")
        if self._cache_boundary_tokens_before_edit is not None:
            raise ValueError("cache boundary is already frozen")
        if self.memory.pending:
            raise ValueError("cannot calibrate with pending shadow memory")
        if (
            not report.validity.cached_input
            or report.cached_input_tokens is None
        ):
            raise ValueError("calibration requires valid cached-input tokens")
        if report.source_call_index != self._next_call_index:
            raise ValueError(
                "calibration report must describe the just-completed call"
            )
        padding = self.config.boundary_calibration_padding_tokens
        boundary = report.cached_input_tokens + padding
        calibration = BoundaryCalibration(
            cache_boundary_tokens_before_edit=boundary,
            observed_cached_tokens=report.cached_input_tokens,
            padding_tokens=padding,
            source_call_index=report.source_call_index,
            source_report_sha256=sha256_json(report.as_dict()),
        )
        self._cache_boundary_tokens_before_edit = boundary
        self._boundary_calibration = calibration
        return calibration

    def rendered_memory_bytes(self, preamble: bytes = b"") -> bytes:
        return (
            self.memory.stable_prefix_bytes(preamble)
            + self.memory.shadow_suffix_bytes()
        )

    def advance(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        candidate: TodoCandidate | None = None,
        semantic_urgent: bool = False,
        final_boundary: bool = False,
        force_flush: bool = False,
    ) -> SafeBoundaryTransition:
        self._validate_clock(call_index, displayed_report)
        for name, value in (
            ("semantic_urgent", semantic_urgent),
            ("final_boundary", final_boundary),
            ("force_flush", force_flush),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")
        if candidate is not None and not isinstance(candidate, TodoCandidate):
            raise TypeError("candidate must be a TodoCandidate")
        if candidate is None and semantic_urgent:
            raise ValueError("semantic urgency requires a candidate")

        before = self.logical_items
        update_class: TodoUpdateClass | None = None
        if candidate is not None:
            if candidate.candidate_id in self._seen_ids:
                raise ValueError(f"duplicate candidate_id: {candidate.candidate_id}")
            self._seen_ids.add(candidate.candidate_id)
            self._candidate_stream.append(
                (candidate.candidate_id, candidate.payload_sha256)
            )
            update_class = classify_todo_update(before, candidate.items)
            if update_class is not TodoUpdateClass.NO_OP:
                self.memory.stage((candidate.as_patch(),))
                self._pending.append(
                    _PendingCandidate(candidate.candidate_id, call_index)
                )

        certificate = placement_certificate(
            displayed_report,
            cache_boundary_tokens_before_edit=(
                self._cache_boundary_tokens_before_edit
            ),
            shadow_delta_tokens=conservative_shadow_token_upper_bound(
                self.memory.pending
            ),
            config=self.config,
        )
        action = SafePlacementAction.NOOP
        reason = SafePlacementReason.EMPTY

        if not self._pending:
            if update_class is TodoUpdateClass.NO_OP:
                reason = SafePlacementReason.BASELINE_NO_OP
        elif force_flush:
            action = SafePlacementAction.FLUSH
            reason = SafePlacementReason.EXPLICIT_FLUSH
        elif final_boundary:
            action = SafePlacementAction.FLUSH
            reason = SafePlacementReason.FINAL_BOUNDARY
        elif update_class is TodoUpdateClass.SEMANTIC:
            action = SafePlacementAction.PASS
            reason = SafePlacementReason.SEMANTIC_CHANGE
        elif semantic_urgent:
            action = SafePlacementAction.PASS
            reason = SafePlacementReason.SEMANTIC_URGENCY
        elif self._deferral_limit_reached(call_index):
            action = SafePlacementAction.FLUSH
            reason = SafePlacementReason.DEFERRAL_LIMIT
        elif displayed_report is None or not displayed_report.validity.cached_input:
            action = SafePlacementAction.PASS
            reason = SafePlacementReason.FEEDBACK_UNAVAILABLE
        elif self._cache_boundary_tokens_before_edit is None:
            action = SafePlacementAction.PASS
            reason = SafePlacementReason.BOUNDARY_UNAVAILABLE
        elif not certificate.eligible:
            action = SafePlacementAction.PASS
            reason = SafePlacementReason.NONPOSITIVE_CERTIFICATE
        else:
            action = SafePlacementAction.HOLD
            reason = SafePlacementReason.POSITIVE_CERTIFICATE

        materialization: MaterializationReceipt | None = None
        materialized: tuple[str, ...] = ()
        if action in {SafePlacementAction.PASS, SafePlacementAction.FLUSH}:
            materialized = self.pending_candidate_ids
            materialization = self.memory.materialize(materialized)
            self._pending.clear()

        decision = SafePlacementDecision(
            call_index=call_index,
            action=action.value,
            reason=reason.value,
            update_class=(
                None if update_class is None else update_class.value
            ),
            candidate_id=(
                None if candidate is None else candidate.candidate_id
            ),
            candidate_payload_sha256=(
                None if candidate is None else candidate.payload_sha256
            ),
            certificate=certificate,
            materialized_candidate_ids=materialized,
            pending_candidate_ids=self.pending_candidate_ids,
        )
        transition = SafeBoundaryTransition(
            call_index=call_index,
            decision=decision,
            materialization=materialization,
            stable_memory_sha256=self.memory.stable_sha256,
            stable_prefix_sha256=sha256_bytes(
                self.memory.stable_prefix_bytes()
            ),
            shadow_suffix_sha256=sha256_bytes(
                self.memory.shadow_suffix_bytes()
            ),
            logical_memory_sha256=self.memory.logical_sha256,
            logical_payload_sha256=sha256_bytes(
                self.memory.logical_view[TODO_MEMORY_KEY].encode("utf-8")
            ),
            candidate_stream_sha256=sha256_json(self._candidate_stream),
        )
        self._next_call_index += 1
        return transition

    def _validate_clock(
        self,
        call_index: int,
        displayed_report: CacheUsageReport | None,
    ) -> None:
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

    def _deferral_limit_reached(self, call_index: int) -> bool:
        if not self._pending:
            return False
        return (
            call_index - self._pending[0].staged_call_index
            >= self.config.max_deferral_calls
        )
