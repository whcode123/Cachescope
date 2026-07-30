from __future__ import annotations

import random
import unittest

from cachescope.canonical import sha256_json
from cachescope.commit_scheduler import CacheAwareCommitScheduler, CommitSchedulerConfig
from cachescope.shadow_memory import (
    AgentDirectedShadowMemory,
    CacheScopedShadowMemory,
    MemoryPatch,
    PatchOperation,
    PlacementAction,
    ShadowMemory,
    apply_patches,
)
from cachescope.types import CacheUsageReport, FieldValidity


def report(call: int, reuse: float) -> CacheUsageReport:
    total = 1000
    cached = round(total * reuse)
    return CacheUsageReport(
        provider="provider",
        source_call_index=call,
        total_input_tokens=total,
        cached_input_tokens=cached,
        cache_creation_input_tokens=None,
        validity=FieldValidity(True, True, False),
        raw_usage_sha256=sha256_json({"call": call, "reuse": reuse}),
    )


def set_patch(
    identifier: str,
    key: str,
    value: str,
    *,
    urgent: bool = False,
) -> MemoryPatch:
    return MemoryPatch(
        edit_id=identifier,
        key=key,
        operation=PatchOperation.SET,
        value=value,
        semantic_urgent=urgent,
    )


class ShadowMemoryTests(unittest.TestCase):
    def test_stage_is_visible_without_changing_stable_prefix(self) -> None:
        memory = ShadowMemory({"fact-1": "old"})
        before = memory.stable_prefix_bytes(b"system")
        memory.stage((set_patch("e1", "fact-1", "new"),))

        self.assertEqual(memory.committed_view, {"fact-1": "old"})
        self.assertEqual(memory.logical_view, {"fact-1": "new"})
        self.assertEqual(memory.stable_prefix_bytes(b"system"), before)
        self.assertIn(b'"value":"new"', memory.shadow_suffix_bytes())

    def test_materialization_changes_placement_not_semantics(self) -> None:
        memory = ShadowMemory({"a": "1", "b": "2"})
        memory.stage(
            (
                set_patch("e1", "a", "3"),
                MemoryPatch("e2", "b", PatchOperation.DELETE),
            )
        )
        logical_before = memory.logical_view
        stable_before = memory.stable_sha256
        receipt = memory.materialize()

        self.assertEqual(memory.logical_view, logical_before)
        self.assertEqual(memory.committed_view, logical_before)
        self.assertEqual(memory.pending, ())
        self.assertNotEqual(receipt.stable_after_sha256, stable_before)
        self.assertEqual(
            receipt.logical_before_sha256,
            receipt.logical_after_sha256,
        )

    def test_only_an_ordered_journal_prefix_can_materialize(self) -> None:
        memory = ShadowMemory({})
        memory.stage(
            (
                set_patch("e1", "a", "1"),
                set_patch("e2", "b", "2"),
            )
        )
        with self.assertRaisesRegex(ValueError, "ordered journal prefix"):
            memory.materialize(("e2",))
        receipt = memory.materialize(("e1",))
        self.assertEqual(receipt.committed_edit_ids, ("e1",))
        self.assertEqual(tuple(item.edit_id for item in memory.pending), ("e2",))

    def test_rejected_stage_is_atomic(self) -> None:
        memory = ShadowMemory({})
        duplicate = set_patch("same", "a", "1")
        with self.assertRaisesRegex(ValueError, "duplicate edit_id"):
            memory.stage((duplicate, duplicate))
        self.assertEqual(memory.pending, ())
        self.assertEqual(memory.logical_view, {})

    def test_logical_view_matches_eager_updates_across_many_sequences(self) -> None:
        rng = random.Random(173)
        memory = ShadowMemory({"a": "0", "b": "0", "c": "0"})
        eager = memory.logical_view
        next_id = 0

        for _ in range(100):
            key = rng.choice(("a", "b", "c"))
            next_id += 1
            if rng.random() < 0.2:
                patch = MemoryPatch(
                    f"e{next_id}",
                    key,
                    PatchOperation.DELETE,
                )
            else:
                patch = set_patch(f"e{next_id}", key, str(rng.randrange(10)))
            memory.stage((patch,))
            eager = apply_patches(eager, (patch,))
            self.assertEqual(memory.logical_view, eager)

            if rng.random() < 0.35:
                before = memory.logical_sha256
                memory.materialize()
                self.assertEqual(memory.logical_sha256, before)
                self.assertEqual(memory.logical_view, eager)


class CacheScopedShadowMemoryTests(unittest.TestCase):
    def controller(self) -> CacheScopedShadowMemory:
        scheduler = CacheAwareCommitScheduler(
            CommitSchedulerConfig(max_deferral_calls=5)
        )
        return CacheScopedShadowMemory({"fact": "v1"}, scheduler)

    def test_report_contrast_mechanically_changes_materialization(self) -> None:
        aligned = self.controller()
        external = self.controller()
        aligned.advance(call_index=1, displayed_report=None)
        external.advance(call_index=1, displayed_report=None)
        patch = set_patch("e1", "fact", "v2")

        aligned.advance(
            call_index=2,
            displayed_report=report(1, 0.90),
            patches=(patch,),
        )
        external.advance(
            call_index=2,
            displayed_report=report(1, 0.90),
            patches=(patch,),
        )
        aligned_transition = aligned.advance(
            call_index=3,
            displayed_report=report(2, 0.02),
        )
        external_transition = external.advance(
            call_index=3,
            displayed_report=report(2, 0.90),
        )

        self.assertEqual(aligned_transition.commit_decision.action, "apply")
        self.assertEqual(external_transition.commit_decision.action, "hold")
        self.assertEqual(aligned.memory.logical_view, external.memory.logical_view)
        self.assertNotEqual(
            aligned_transition.stable_prefix_sha256,
            external_transition.stable_prefix_sha256,
        )

    def test_urgent_update_is_visible_without_forcing_prefix_rewrite(self) -> None:
        controller = self.controller()
        controller.advance(call_index=1, displayed_report=None)
        controller.advance(
            call_index=2,
            displayed_report=report(1, 0.90),
            patches=(set_patch("e1", "optional", "saved"),),
        )
        transition = controller.advance(
            call_index=3,
            displayed_report=report(2, 0.90),
            patches=(set_patch("e2", "urgent", "now", urgent=True),),
        )

        self.assertEqual(transition.commit_decision.reason, "warm_prefix")
        self.assertIsNone(transition.materialization)
        self.assertEqual(
            tuple(item.edit_id for item in controller.memory.pending),
            ("e1", "e2"),
        )
        self.assertEqual(
            controller.memory.logical_view,
            {"fact": "v1", "optional": "saved", "urgent": "now"},
        )

        checkpoint = controller.advance(
            call_index=4,
            displayed_report=report(3, 0.90),
            force_materialization=True,
        )
        self.assertEqual(checkpoint.commit_decision.reason, "explicit_flush")
        self.assertEqual(
            checkpoint.materialization.committed_edit_ids,
            ("e1", "e2"),
        )
        self.assertEqual(controller.memory.pending, ())


class AgentDirectedShadowMemoryTests(unittest.TestCase):
    def test_executor_records_agent_choice_without_hidden_scheduling(self) -> None:
        executor = AgentDirectedShadowMemory({"fact": "v1"})
        first = executor.advance(
            call_index=1,
            displayed_report=None,
            placement=PlacementAction.NOOP,
        )
        before = first.stable_prefix_sha256
        staged = executor.advance(
            call_index=2,
            displayed_report=report(1, 0.90),
            placement=PlacementAction.STAGE,
            patches=(set_patch("e1", "fact", "v2"),),
        )
        self.assertEqual(staged.stable_prefix_sha256, before)
        self.assertEqual(executor.memory.logical_view, {"fact": "v2"})
        self.assertEqual(executor.memory.committed_view, {"fact": "v1"})

        committed = executor.advance(
            call_index=3,
            displayed_report=report(2, 0.02),
            placement=PlacementAction.MATERIALIZE,
        )
        self.assertNotEqual(committed.stable_prefix_sha256, before)
        self.assertEqual(executor.memory.logical_view, {"fact": "v2"})
        self.assertEqual(executor.memory.committed_view, {"fact": "v2"})


if __name__ == "__main__":
    unittest.main()
