"""Cache-aware commit timing for existing memory-edit candidates.

The scheduler does not create, rewrite, rank, or delete memory content.  An
upstream frozen memory policy supplies immutable edit candidates.  This module
only decides when prefix-affecting candidates become visible to later provider
requests, using the one-call-lagged provider report already normalized by
CacheScope.

This is deliberately a small policy seam rather than a memory framework.  A
host integration keeps the executable payloads in its native representation
and keys them by ``edit_id``; the scheduler handles only hashes and timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .types import CacheUsageReport


class CacheBand(str, Enum):
    WARM = "warm"
    COLD = "cold"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"


class CommitAction(str, Enum):
    HOLD = "hold"
    APPLY = "apply"


class CommitReason(str, Enum):
    IDLE = "idle"
    WARM_PREFIX = "warm_prefix"
    UNCERTAIN_PREFIX = "uncertain_prefix"
    FEEDBACK_UNAVAILABLE = "feedback_unavailable"
    COLD_WINDOW = "cold_window"
    SEMANTIC_URGENCY = "semantic_urgency"
    EXPLICIT_FLUSH = "explicit_flush"
    DEFERRAL_DEADLINE = "deferral_deadline"
    NO_PREFIX_DAMAGE = "no_prefix_damage"


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


@dataclass(frozen=True)
class EditCandidate:
    """Opaque edit proposed by an unchanged upstream memory policy."""

    edit_id: str
    action_name: str
    arguments_sha256: str
    early_prefix_edit: bool
    semantic_urgent: bool = False

    def __post_init__(self) -> None:
        if not self.edit_id.strip():
            raise ValueError("edit_id must be non-empty")
        if not self.action_name.strip():
            raise ValueError("action_name must be non-empty")
        if not _is_sha256(self.arguments_sha256):
            raise ValueError("arguments_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.early_prefix_edit, bool):
            raise TypeError("early_prefix_edit must be a boolean")
        if not isinstance(self.semantic_urgent, bool):
            raise TypeError("semantic_urgent must be a boolean")


@dataclass(frozen=True)
class CommitSchedulerConfig:
    """Frozen cache bands and a bounded semantic-delay fallback."""

    cold_reuse_threshold: float = 0.10
    warm_reuse_threshold: float = 0.50
    max_deferral_calls: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.cold_reuse_threshold < self.warm_reuse_threshold <= 1.0:
            raise ValueError(
                "cache thresholds must satisfy 0 <= cold < warm <= 1"
            )
        if isinstance(self.max_deferral_calls, bool) or not isinstance(
            self.max_deferral_calls, int
        ):
            raise TypeError("max_deferral_calls must be an integer")
        if self.max_deferral_calls < 1:
            raise ValueError("max_deferral_calls must be positive")


@dataclass(frozen=True)
class QueuedEdit:
    candidate: EditCandidate
    enqueued_call_index: int


@dataclass(frozen=True)
class CommitDecision:
    call_index: int
    cache_band: str
    action: str
    reason: str
    committed: tuple[EditCandidate, ...]
    pending: tuple[EditCandidate, ...]


def classify_cache_report(
    report: CacheUsageReport | None,
    config: CommitSchedulerConfig,
) -> CacheBand:
    """Map a provider-native report to a frozen, missingness-aware band."""

    if report is None or report.normalized_reuse is None:
        return CacheBand.UNAVAILABLE
    reuse = report.normalized_reuse
    if reuse <= config.cold_reuse_threshold:
        return CacheBand.COLD
    if reuse >= config.warm_reuse_threshold:
        return CacheBand.WARM
    return CacheBand.UNCERTAIN


class CacheAwareCommitScheduler:
    """Gate existing prefix-affecting edits without changing their content.

    The causal clock is strict: a report from call ``t`` may first govern the
    decision at call ``t + 1``.  Warm or uncertain reports hold negotiable
    edits, a cold report releases the complete pending batch, and semantic
    urgency overrides cache preservation.  Missing feedback cannot defer an
    edit past the same frozen deadline used by the fixed-batch control.
    """

    def __init__(self, config: CommitSchedulerConfig | None = None) -> None:
        self.config = config or CommitSchedulerConfig()
        self.reset()

    def reset(self) -> None:
        self._next_call_index = 1
        self._pending: list[QueuedEdit] = []
        self._seen_ids: set[str] = set()

    @property
    def next_call_index(self) -> int:
        return self._next_call_index

    @property
    def pending(self) -> tuple[EditCandidate, ...]:
        return tuple(item.candidate for item in self._pending)

    def decide(
        self,
        *,
        call_index: int,
        displayed_report: CacheUsageReport | None,
        candidates: Iterable[EditCandidate] = (),
        force_commit: bool = False,
    ) -> CommitDecision:
        if call_index != self._next_call_index:
            raise ValueError(
                f"expected call_index={self._next_call_index}, got {call_index}"
            )
        if displayed_report is not None:
            expected_source = call_index - 1
            if expected_source < 1 or displayed_report.source_call_index != expected_source:
                raise ValueError(
                    "displayed report must come from the immediately preceding call"
                )
        if not isinstance(force_commit, bool):
            raise TypeError("force_commit must be a boolean")

        submitted = tuple(candidates)
        for candidate in submitted:
            if not isinstance(candidate, EditCandidate):
                raise TypeError("candidates must contain EditCandidate values")
            if candidate.edit_id in self._seen_ids:
                raise ValueError(f"duplicate edit_id: {candidate.edit_id}")
            self._seen_ids.add(candidate.edit_id)

        immediate = tuple(item for item in submitted if not item.early_prefix_edit)
        prefix_affecting = tuple(item for item in submitted if item.early_prefix_edit)
        self._pending.extend(
            QueuedEdit(candidate=item, enqueued_call_index=call_index)
            for item in prefix_affecting
        )

        band = classify_cache_report(displayed_report, self.config)
        committed: tuple[EditCandidate, ...] = immediate
        reason = CommitReason.IDLE

        if self._pending and force_commit:
            committed += self._drain_pending()
            reason = CommitReason.EXPLICIT_FLUSH
        elif any(item.candidate.semantic_urgent for item in self._pending):
            committed += self._drain_pending()
            reason = CommitReason.SEMANTIC_URGENCY
        elif self._pending and band is CacheBand.COLD:
            committed += self._drain_pending()
            reason = CommitReason.COLD_WINDOW
        elif self._pending and self._deadline_reached(call_index):
            committed += self._drain_pending()
            reason = CommitReason.DEFERRAL_DEADLINE
        elif immediate:
            reason = CommitReason.NO_PREFIX_DAMAGE
        elif self._pending and band is CacheBand.WARM:
            reason = CommitReason.WARM_PREFIX
        elif self._pending and band is CacheBand.UNCERTAIN:
            reason = CommitReason.UNCERTAIN_PREFIX
        elif self._pending:
            reason = CommitReason.FEEDBACK_UNAVAILABLE

        action = CommitAction.APPLY if committed else CommitAction.HOLD
        decision = CommitDecision(
            call_index=call_index,
            cache_band=band.value,
            action=action.value,
            reason=reason.value,
            committed=committed,
            pending=self.pending,
        )
        self._next_call_index += 1
        return decision

    def _deadline_reached(self, call_index: int) -> bool:
        oldest = self._pending[0]
        return call_index - oldest.enqueued_call_index >= self.config.max_deferral_calls

    def _drain_pending(self) -> tuple[EditCandidate, ...]:
        committed = tuple(item.candidate for item in self._pending)
        self._pending.clear()
        return committed
