from __future__ import annotations

import unittest

from cachescope.canonical import sha256_json
from cachescope.safe_memory_boundary import (
    SafeBoundaryConfig,
    SafePlacementAction,
    SafePlacementReason,
    SafeTodoMemoryBoundary,
    TodoUpdateClass,
    classify_todo_update,
    placement_certificate,
)
from cachescope.selective_materialization import TodoCandidate, TodoItem
from cachescope.types import CacheUsageReport, FieldValidity


def todo(
    content: str,
    status: str = "pending",
    priority: str = "medium",
) -> TodoItem:
    return TodoItem(content=content, status=status, priority=priority)


def report(
    call_index: int,
    *,
    cached: int | None,
    total: int = 10_000,
) -> CacheUsageReport:
    if cached is None:
        return CacheUsageReport.unavailable("provider", call_index)
    return CacheUsageReport(
        provider="provider",
        source_call_index=call_index,
        total_input_tokens=total,
        cached_input_tokens=cached,
        cache_creation_input_tokens=None,
        validity=FieldValidity(True, True, False),
        raw_usage_sha256=sha256_json(
            {"call_index": call_index, "cached": cached, "total": total}
        ),
    )


class TodoUpdateClassificationTests(unittest.TestCase):
    def test_update_classes_are_structural(self) -> None:
        initial = (todo("inspect", status="in_progress"), todo("test"))
        self.assertEqual(
            classify_todo_update(initial, initial),
            TodoUpdateClass.NO_OP,
        )
        status = (
            todo("inspect", status="completed"),
            todo("test", status="in_progress"),
        )
        self.assertEqual(
            classify_todo_update(initial, status),
            TodoUpdateClass.STATUS_ONLY,
        )
        self.assertEqual(
            classify_todo_update(initial, status + (todo("finish"),)),
            TodoUpdateClass.SEMANTIC,
        )
        self.assertEqual(
            classify_todo_update(
                initial,
                (todo("inspect differently", status="in_progress"), todo("test")),
            ),
            TodoUpdateClass.SEMANTIC,
        )


class PlacementCertificateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SafeBoundaryConfig(safety_margin_tokens=0)

    def test_positive_certificate_uses_only_tokens_behind_edit(self) -> None:
        certificate = placement_certificate(
            report(1, cached=8_000),
            cache_boundary_tokens_before_edit=2_000,
            shadow_delta_tokens=200,
            config=self.config,
        )
        self.assertEqual(certificate.reusable_tokens_behind_edit, 6_000)
        self.assertEqual(certificate.gross_saving_units, 1_440_000)
        self.assertEqual(certificate.shadow_overhead_units, 60_000)
        self.assertEqual(certificate.net_saving_units, 1_380_000)
        self.assertTrue(certificate.eligible)

    def test_missing_or_nonpositive_certificate_cannot_hold(self) -> None:
        unavailable = placement_certificate(
            report(1, cached=None),
            cache_boundary_tokens_before_edit=2_000,
            shadow_delta_tokens=200,
            config=self.config,
        )
        self.assertFalse(unavailable.eligible)
        self.assertIsNone(unavailable.net_saving_units)

        cold = placement_certificate(
            report(1, cached=2_050),
            cache_boundary_tokens_before_edit=2_000,
            shadow_delta_tokens=200,
            config=self.config,
        )
        self.assertFalse(cold.eligible)
        self.assertLess(cold.net_saving_units, 0)


class SafeTodoMemoryBoundaryTests(unittest.TestCase):
    def controller(self) -> SafeTodoMemoryBoundary:
        return SafeTodoMemoryBoundary(
            (todo("inspect", status="in_progress"), todo("test")),
            SafeBoundaryConfig(safety_margin_tokens=0),
            cache_boundary_tokens_before_edit=2_000,
        )

    def prime(self, controller: SafeTodoMemoryBoundary) -> None:
        transition = controller.advance(
            call_index=1,
            displayed_report=None,
        )
        self.assertEqual(
            transition.decision.action,
            SafePlacementAction.NOOP.value,
        )

    def test_positive_status_only_candidate_is_visible_and_held(self) -> None:
        controller = self.controller()
        self.prime(controller)
        before_stable = controller.memory.stable_sha256
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        transition = controller.advance(
            call_index=2,
            displayed_report=report(1, cached=8_000),
            candidate=candidate,
        )

        self.assertEqual(
            transition.decision.action,
            SafePlacementAction.HOLD.value,
        )
        self.assertEqual(
            transition.decision.reason,
            SafePlacementReason.POSITIVE_CERTIFICATE.value,
        )
        self.assertEqual(controller.logical_items, candidate.items)
        self.assertNotEqual(controller.committed_items, candidate.items)
        self.assertEqual(controller.memory.stable_sha256, before_stable)
        self.assertEqual(
            transition.decision.pending_candidate_ids,
            ("candidate-1",),
        )
        self.assertGreater(
            transition.decision.certificate.shadow_delta_tokens,
            0,
        )

    def test_missing_feedback_passes_through_immediately(self) -> None:
        controller = self.controller()
        self.prime(controller)
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        transition = controller.advance(
            call_index=2,
            displayed_report=report(1, cached=None),
            candidate=candidate,
        )

        self.assertEqual(
            transition.decision.action,
            SafePlacementAction.PASS.value,
        )
        self.assertEqual(
            transition.decision.reason,
            SafePlacementReason.FEEDBACK_UNAVAILABLE.value,
        )
        self.assertEqual(controller.logical_items, candidate.items)
        self.assertEqual(controller.committed_items, candidate.items)
        self.assertEqual(controller.pending_candidate_ids, ())

    def test_unfrozen_edit_boundary_passes_through(self) -> None:
        controller = SafeTodoMemoryBoundary(
            (todo("inspect", status="in_progress"), todo("test")),
            SafeBoundaryConfig(safety_margin_tokens=0),
        )
        self.prime(controller)
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        transition = controller.advance(
            call_index=2,
            displayed_report=report(1, cached=8_000),
            candidate=candidate,
        )

        self.assertEqual(
            transition.decision.action,
            SafePlacementAction.PASS.value,
        )
        self.assertEqual(
            transition.decision.reason,
            SafePlacementReason.BOUNDARY_UNAVAILABLE.value,
        )
        self.assertEqual(controller.committed_items, candidate.items)

    def test_boundary_calibration_is_conservative_and_one_shot(self) -> None:
        controller = SafeTodoMemoryBoundary(
            (todo("inspect", status="in_progress"), todo("test")),
            SafeBoundaryConfig(
                safety_margin_tokens=0,
                boundary_calibration_padding_tokens=128,
            ),
        )
        self.prime(controller)
        calibration = controller.freeze_cache_boundary_from_report(
            report(2, cached=3_000)
        )

        self.assertEqual(
            calibration.cache_boundary_tokens_before_edit,
            3_128,
        )
        self.assertEqual(
            controller.cache_boundary_tokens_before_edit,
            3_128,
        )
        with self.assertRaisesRegex(ValueError, "already frozen"):
            controller.freeze_cache_boundary_from_report(
                report(2, cached=3_000)
            )

    def test_semantic_and_urgent_updates_always_pass(self) -> None:
        semantic = self.controller()
        self.prime(semantic)
        changed = TodoCandidate.create(
            "semantic",
            (
                todo("inspect", status="completed"),
                todo("write patch", status="in_progress"),
                todo("test"),
            ),
        )
        transition = semantic.advance(
            call_index=2,
            displayed_report=report(1, cached=9_000),
            candidate=changed,
        )
        self.assertEqual(
            transition.decision.reason,
            SafePlacementReason.SEMANTIC_CHANGE.value,
        )
        self.assertEqual(semantic.committed_items, changed.items)

        urgent = self.controller()
        self.prime(urgent)
        status = TodoCandidate.create(
            "urgent",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        transition = urgent.advance(
            call_index=2,
            displayed_report=report(1, cached=9_000),
            candidate=status,
            semantic_urgent=True,
        )
        self.assertEqual(
            transition.decision.reason,
            SafePlacementReason.SEMANTIC_URGENCY.value,
        )
        self.assertEqual(urgent.committed_items, status.items)

    def test_hold_is_bounded_to_exactly_one_provider_call(self) -> None:
        controller = self.controller()
        self.prime(controller)
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        controller.advance(
            call_index=2,
            displayed_report=report(1, cached=8_000),
            candidate=candidate,
        )
        released = controller.advance(
            call_index=3,
            displayed_report=report(2, cached=8_500),
        )

        self.assertEqual(
            released.decision.action,
            SafePlacementAction.FLUSH.value,
        )
        self.assertEqual(
            released.decision.reason,
            SafePlacementReason.DEFERRAL_LIMIT.value,
        )
        self.assertEqual(controller.pending_candidate_ids, ())
        self.assertEqual(controller.committed_items, candidate.items)

    def test_cache_state_changes_placement_not_logical_content(self) -> None:
        warm = self.controller()
        cold = self.controller()
        self.prime(warm)
        self.prime(cold)
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        warm_transition = warm.advance(
            call_index=2,
            displayed_report=report(1, cached=8_000),
            candidate=candidate,
        )
        cold_transition = cold.advance(
            call_index=2,
            displayed_report=report(1, cached=2_050),
            candidate=candidate,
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
        self.assertEqual(
            warm_transition.decision.candidate_payload_sha256,
            cold_transition.decision.candidate_payload_sha256,
        )

    def test_clock_and_candidate_identity_are_strict(self) -> None:
        controller = self.controller()
        with self.assertRaisesRegex(ValueError, "expected call_index=1"):
            controller.advance(call_index=2, displayed_report=None)
        with self.assertRaisesRegex(ValueError, "immediately preceding"):
            controller.advance(
                call_index=1,
                displayed_report=report(1, cached=8_000),
            )

        self.prime(controller)
        candidate = TodoCandidate.create(
            "candidate-1",
            (
                todo("inspect", status="completed"),
                todo("test", status="in_progress"),
            ),
        )
        controller.advance(
            call_index=2,
            displayed_report=report(1, cached=8_000),
            candidate=candidate,
        )
        with self.assertRaisesRegex(ValueError, "duplicate candidate_id"):
            controller.advance(
                call_index=3,
                displayed_report=report(2, cached=8_000),
                candidate=candidate,
            )


if __name__ == "__main__":
    unittest.main()
