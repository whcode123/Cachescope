from __future__ import annotations

import unittest

from cachescope.canonical import sha256_json
from cachescope.selective_materialization import (
    PlacementAction,
    PlacementReason,
    SelectiveMaterializationConfig,
    TodoCandidate,
    TodoItem,
    TodoSelectiveMaterializer,
    cache_margin_units,
    canonical_todo_payload,
    parse_todo_payload,
)
from cachescope.types import CacheUsageReport, FieldValidity


def todo(
    content: str,
    status: str = "pending",
    priority: str = "medium",
) -> TodoItem:
    return TodoItem(content=content, status=status, priority=priority)


def report(
    call_index: int,
    cached_input: int | None,
    cache_creation: int = 100,
) -> CacheUsageReport:
    if cached_input is None:
        return CacheUsageReport.unavailable("provider", call_index)
    total = max(1000, cached_input + cache_creation)
    return CacheUsageReport(
        provider="provider",
        source_call_index=call_index,
        total_input_tokens=total,
        cached_input_tokens=cached_input,
        cache_creation_input_tokens=cache_creation,
        validity=FieldValidity(True, True, True),
        raw_usage_sha256=sha256_json(
            {
                "call_index": call_index,
                "cached_input": cached_input,
                "cache_creation": cache_creation,
            }
        ),
    )


class TodoPayloadTests(unittest.TestCase):
    def test_round_trip_preserves_order_and_empty_snapshot(self) -> None:
        items = (
            todo("inspect repository", priority="high"),
            todo("run tests", status="in_progress", priority="low"),
        )
        payload = canonical_todo_payload(items)
        self.assertEqual(parse_todo_payload(payload), items)
        self.assertEqual(parse_todo_payload(canonical_todo_payload(())), ())

    def test_candidate_binds_exact_payload_hash(self) -> None:
        candidate = TodoCandidate.create("candidate-1", (todo("write patch"),))
        self.assertEqual(parse_todo_payload(candidate.payload), candidate.items)
        self.assertEqual(candidate.as_patch().value, candidate.payload)


class SelectiveMaterializationTests(unittest.TestCase):
    def controller(
        self,
        *,
        size_bound: int = 3,
        age_bound: int = 3,
    ) -> TodoSelectiveMaterializer:
        return TodoSelectiveMaterializer(
            (todo("inspect repository"),),
            SelectiveMaterializationConfig(
                max_pending_candidates=size_bound,
                max_deferral_calls=age_bound,
            ),
        )

    def test_staged_update_is_immediately_visible_while_prefix_stays_fixed(self) -> None:
        controller = self.controller()
        before = controller.memory.stable_sha256
        candidate = TodoCandidate.create(
            "candidate-1",
            (todo("inspect repository", status="completed"), todo("write patch")),
        )
        transition = controller.advance(
            call_index=1,
            displayed_report=None,
            candidate=candidate,
        )

        self.assertEqual(transition.decision.action, PlacementAction.HOLD.value)
        self.assertEqual(
            transition.decision.reason,
            PlacementReason.FEEDBACK_UNAVAILABLE.value,
        )
        self.assertEqual(controller.logical_items, candidate.items)
        self.assertEqual(controller.memory.stable_sha256, before)
        self.assertEqual(
            transition.logical_payload_sha256,
            candidate.payload_sha256,
        )

    def test_positive_margin_holds_and_nonpositive_margin_materializes(self) -> None:
        controller = self.controller()
        first = TodoCandidate.create("candidate-1", (todo("write patch"),))
        controller.advance(
            call_index=1,
            displayed_report=None,
            candidate=first,
        )
        held = controller.advance(
            call_index=2,
            displayed_report=report(1, 800),
        )
        self.assertEqual(held.decision.action, PlacementAction.HOLD.value)
        self.assertEqual(
            held.decision.reason,
            PlacementReason.REUSABLE_PREFIX.value,
        )

        logical_before = controller.memory.logical_sha256
        released = controller.advance(
            call_index=3,
            displayed_report=report(2, 0),
        )
        self.assertEqual(
            released.decision.action,
            PlacementAction.MATERIALIZE.value,
        )
        self.assertEqual(
            released.decision.reason,
            PlacementReason.NONPOSITIVE_CACHE_MARGIN.value,
        )
        self.assertEqual(released.materialization.logical_before_sha256, logical_before)
        self.assertEqual(released.materialization.logical_after_sha256, logical_before)
        self.assertEqual(controller.memory.pending, ())
        self.assertEqual(controller.logical_items, first.items)

    def test_missing_feedback_is_bounded_by_age(self) -> None:
        controller = self.controller(size_bound=10, age_bound=2)
        candidate = TodoCandidate.create("candidate-1", (todo("write patch"),))
        controller.advance(
            call_index=1,
            displayed_report=None,
            candidate=candidate,
        )
        held = controller.advance(
            call_index=2,
            displayed_report=report(1, None),
        )
        self.assertEqual(held.decision.action, PlacementAction.HOLD.value)
        released = controller.advance(
            call_index=3,
            displayed_report=None,
        )
        self.assertEqual(
            released.decision.reason,
            PlacementReason.DEFERRAL_BOUND.value,
        )
        self.assertEqual(controller.memory.pending, ())

    def test_size_bound_and_final_boundary_drain_complete_ordered_batch(self) -> None:
        controller = self.controller(size_bound=2, age_bound=20)
        one = TodoCandidate.create("candidate-1", (todo("first"),))
        two = TodoCandidate.create("candidate-2", (todo("second"),))
        controller.advance(call_index=1, displayed_report=None, candidate=one)
        released = controller.advance(
            call_index=2,
            displayed_report=report(1, 900),
            candidate=two,
        )
        self.assertEqual(
            released.decision.reason,
            PlacementReason.JOURNAL_SIZE_BOUND.value,
        )
        self.assertEqual(
            released.decision.materialized_candidate_ids,
            ("candidate-1", "candidate-2"),
        )
        self.assertEqual(controller.logical_items, two.items)

        three = TodoCandidate.create("candidate-3", (todo("third"),))
        final = controller.advance(
            call_index=3,
            displayed_report=report(2, 900),
            candidate=three,
            force_materialization=True,
        )
        self.assertEqual(
            final.decision.reason,
            PlacementReason.FINAL_OR_COMPACTION.value,
        )
        self.assertEqual(final.decision.materialized_candidate_ids, ("candidate-3",))

    def test_empty_journal_is_noop(self) -> None:
        transition = self.controller().advance(
            call_index=1,
            displayed_report=None,
            force_materialization=True,
        )
        self.assertEqual(transition.decision.action, PlacementAction.NOOP.value)
        self.assertEqual(
            transition.decision.reason,
            PlacementReason.EMPTY_JOURNAL.value,
        )

    def test_clock_is_strict_and_rejection_does_not_stage_candidate(self) -> None:
        controller = self.controller()
        candidate = TodoCandidate.create("candidate-1", (todo("write patch"),))
        with self.assertRaisesRegex(ValueError, "immediately preceding"):
            controller.advance(
                call_index=1,
                displayed_report=report(1, 0),
                candidate=candidate,
            )
        self.assertEqual(controller.memory.pending, ())
        self.assertEqual(controller.gate.next_call_index, 1)

    def test_report_bytes_cannot_enter_rendered_task_memory(self) -> None:
        controller = self.controller()
        unique_provider = "CACHE_REPORT_MUST_NOT_ENTER_TASK_TEXT"
        usage = CacheUsageReport.unavailable(unique_provider, 1)
        candidate = TodoCandidate.create("candidate-1", (todo("write patch"),))
        controller.advance(call_index=1, displayed_report=None, candidate=candidate)
        controller.advance(call_index=2, displayed_report=usage)
        rendered = controller.rendered_memory_bytes(b"system")

        self.assertNotIn(unique_provider.encode("utf-8"), rendered)
        self.assertNotIn(usage.raw_usage_sha256.encode("ascii"), rendered)
        self.assertIn(b"write patch", rendered)

    def test_report_changes_placement_but_not_logical_content(self) -> None:
        warm = self.controller()
        cold = self.controller()
        candidate = TodoCandidate.create("candidate-1", (todo("write patch"),))
        warm.advance(call_index=1, displayed_report=None, candidate=candidate)
        cold.advance(call_index=1, displayed_report=None, candidate=candidate)

        warm_transition = warm.advance(
            call_index=2,
            displayed_report=report(1, 900),
        )
        cold_transition = cold.advance(
            call_index=2,
            displayed_report=report(1, 0),
        )
        self.assertNotEqual(
            warm_transition.decision.action,
            cold_transition.decision.action,
        )
        self.assertEqual(warm.logical_items, cold.logical_items)
        self.assertEqual(
            warm_transition.logical_payload_sha256,
            cold_transition.logical_payload_sha256,
        )
        self.assertNotEqual(
            warm_transition.stable_memory_sha256,
            cold_transition.stable_memory_sha256,
        )

    def test_cache_margin_uses_provider_price_inequality(self) -> None:
        config = SelectiveMaterializationConfig()
        warm = report(1, cached_input=1000, cache_creation=100)
        cold = report(1, cached_input=100, cache_creation=1000)
        self.assertGreater(cache_margin_units(warm, config), 0)
        self.assertLess(cache_margin_units(cold, config), 0)


if __name__ == "__main__":
    unittest.main()
