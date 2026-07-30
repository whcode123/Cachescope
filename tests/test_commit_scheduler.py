from __future__ import annotations

from hashlib import sha256
import unittest

from cachescope.canonical import sha256_json
from cachescope.commit_scheduler import (
    CacheAwareCommitScheduler,
    CacheBand,
    CommitReason,
    CommitSchedulerConfig,
    EditCandidate,
    classify_cache_report,
)
from cachescope.types import CacheUsageReport, FieldValidity


def report(call: int, *, cached: int, total: int) -> CacheUsageReport:
    return CacheUsageReport(
        provider="provider",
        source_call_index=call,
        total_input_tokens=total,
        cached_input_tokens=cached,
        cache_creation_input_tokens=None,
        validity=FieldValidity(True, True, False),
        raw_usage_sha256=sha256_json(
            {"call": call, "cached": cached, "total": total}
        ),
    )


def edit(
    identifier: str,
    *,
    early: bool = True,
    urgent: bool = False,
) -> EditCandidate:
    return EditCandidate(
        edit_id=identifier,
        action_name="memory_insert",
        arguments_sha256=sha256(identifier.encode("utf-8")).hexdigest(),
        early_prefix_edit=early,
        semantic_urgent=urgent,
    )


class CacheBandTests(unittest.TestCase):
    def test_bands_are_missingness_aware_and_boundary_inclusive(self) -> None:
        config = CommitSchedulerConfig(
            cold_reuse_threshold=0.10,
            warm_reuse_threshold=0.50,
        )
        self.assertIs(classify_cache_report(None, config), CacheBand.UNAVAILABLE)
        self.assertIs(
            classify_cache_report(report(1, cached=100, total=1000), config),
            CacheBand.COLD,
        )
        self.assertIs(
            classify_cache_report(report(1, cached=500, total=1000), config),
            CacheBand.WARM,
        )
        self.assertIs(
            classify_cache_report(report(1, cached=300, total=1000), config),
            CacheBand.UNCERTAIN,
        )


class CommitSchedulerTests(unittest.TestCase):
    def test_warm_holds_then_cold_releases_unchanged_ordered_batch(self) -> None:
        scheduler = CacheAwareCommitScheduler()
        scheduler.decide(call_index=1, displayed_report=None)
        first = edit("edit-a")
        second = edit("edit-b")
        held = scheduler.decide(
            call_index=2,
            displayed_report=report(1, cached=900, total=1000),
            candidates=(first, second),
        )
        self.assertEqual(held.reason, CommitReason.WARM_PREFIX.value)
        self.assertEqual(held.committed, ())
        self.assertEqual(held.pending, (first, second))

        released = scheduler.decide(
            call_index=3,
            displayed_report=report(2, cached=10, total=1000),
        )
        self.assertEqual(released.reason, CommitReason.COLD_WINDOW.value)
        self.assertEqual(released.committed, (first, second))
        self.assertEqual(released.pending, ())

    def test_semantic_urgency_flushes_backlog_even_when_warm(self) -> None:
        scheduler = CacheAwareCommitScheduler()
        scheduler.decide(call_index=1, displayed_report=None)
        negotiable = edit("negotiable")
        scheduler.decide(
            call_index=2,
            displayed_report=report(1, cached=900, total=1000),
            candidates=(negotiable,),
        )
        urgent = edit("urgent", urgent=True)
        decision = scheduler.decide(
            call_index=3,
            displayed_report=report(2, cached=900, total=1000),
            candidates=(urgent,),
        )
        self.assertEqual(decision.reason, CommitReason.SEMANTIC_URGENCY.value)
        self.assertEqual(decision.committed, (negotiable, urgent))

    def test_deadline_releases_pending_batch(self) -> None:
        scheduler = CacheAwareCommitScheduler(
            CommitSchedulerConfig(max_deferral_calls=2)
        )
        candidate = edit("bounded")
        scheduler.decide(
            call_index=1,
            displayed_report=None,
            candidates=(candidate,),
        )
        held = scheduler.decide(call_index=2, displayed_report=None)
        self.assertEqual(held.reason, CommitReason.FEEDBACK_UNAVAILABLE.value)
        released = scheduler.decide(call_index=3, displayed_report=None)
        self.assertEqual(released.reason, CommitReason.DEFERRAL_DEADLINE.value)
        self.assertEqual(released.committed, (candidate,))

    def test_non_prefix_edit_executes_without_flushing_prefix_backlog(self) -> None:
        scheduler = CacheAwareCommitScheduler()
        scheduler.decide(call_index=1, displayed_report=None)
        prefix = edit("prefix")
        scheduler.decide(
            call_index=2,
            displayed_report=report(1, cached=900, total=1000),
            candidates=(prefix,),
        )
        late = edit("late", early=False)
        decision = scheduler.decide(
            call_index=3,
            displayed_report=report(2, cached=900, total=1000),
            candidates=(late,),
        )
        self.assertEqual(decision.reason, CommitReason.NO_PREFIX_DAMAGE.value)
        self.assertEqual(decision.committed, (late,))
        self.assertEqual(decision.pending, (prefix,))

    def test_explicit_flush_releases_pending_batch(self) -> None:
        scheduler = CacheAwareCommitScheduler()
        candidate = edit("checkpoint")
        scheduler.decide(
            call_index=1,
            displayed_report=None,
            candidates=(candidate,),
        )
        decision = scheduler.decide(
            call_index=2,
            displayed_report=report(1, cached=900, total=1000),
            force_commit=True,
        )
        self.assertEqual(decision.reason, CommitReason.EXPLICIT_FLUSH.value)
        self.assertEqual(decision.committed, (candidate,))
        self.assertEqual(decision.pending, ())

    def test_clock_and_edit_identity_are_strict(self) -> None:
        scheduler = CacheAwareCommitScheduler()
        with self.assertRaisesRegex(ValueError, "expected call_index=1"):
            scheduler.decide(call_index=2, displayed_report=None)
        scheduler.decide(call_index=1, displayed_report=None)
        with self.assertRaisesRegex(ValueError, "immediately preceding"):
            scheduler.decide(
                call_index=2,
                displayed_report=report(2, cached=0, total=1000),
            )

        scheduler = CacheAwareCommitScheduler()
        candidate = edit("same")
        scheduler.decide(
            call_index=1,
            displayed_report=None,
            candidates=(candidate,),
        )
        with self.assertRaisesRegex(ValueError, "duplicate edit_id"):
            scheduler.decide(
                call_index=2,
                displayed_report=report(1, cached=900, total=1000),
                candidates=(candidate,),
            )


if __name__ == "__main__":
    unittest.main()
