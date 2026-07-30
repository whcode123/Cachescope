from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cachescope.deferred_todo import finalize_pending_todo


def _todo(status: str) -> list[dict[str, str]]:
    return [
        {
            "content": "Inspect the target behavior",
            "status": status,
            "priority": "high",
        },
        {
            "content": "Implement and verify the fix",
            "status": "pending" if status != "completed" else "completed",
            "priority": "medium",
        },
    ]


def _write(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


class TodoEndFinalizationTests(unittest.TestCase):
    def test_latest_pending_state_is_committed_after_provider_end(self) -> None:
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            _write(
                runtime / "todo_state.json",
                {
                    "schema_version": "cachescope.todo-state.v1",
                    "revision": 2,
                    "todos": _todo("in_progress"),
                },
            )
            latest = _todo("completed")
            _write(
                runtime / "pending_todo_state.json",
                {
                    "schema_version": "cachescope.pending-todo-state.v1",
                    "base_revision": 2,
                    "proposal_count": 3,
                    "first_provider_call_index": 7,
                    "latest_provider_call_index": 13,
                    "latest_call_id": "call-example",
                    "todos": latest,
                },
            )

            report = finalize_pending_todo(
                runtime, last_provider_call_index=24
            )

            self.assertTrue(report["applied"])
            self.assertEqual(report["proposal_count"], 3)
            self.assertEqual(
                report["provider_effect"],
                "none_post_final_provider_call",
            )
            self.assertFalse((runtime / "pending_todo_state.json").exists())
            state = json.loads(
                (runtime / "todo_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(state["revision"], 3)
            self.assertEqual(state["todos"], latest)
            self.assertTrue(report["all_terminal_after"])

    def test_nonterminal_latest_state_is_valid_consistency_flush(self) -> None:
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            committed = _todo("in_progress")
            _write(
                runtime / "todo_state.json",
                {
                    "schema_version": "cachescope.todo-state.v1",
                    "revision": 1,
                    "todos": committed,
                },
            )
            _write(
                runtime / "pending_todo_state.json",
                {
                    "schema_version": "cachescope.pending-todo-state.v1",
                    "base_revision": 1,
                    "proposal_count": 1,
                    "first_provider_call_index": 4,
                    "latest_provider_call_index": 4,
                    "latest_call_id": "call-4",
                    "todos": _todo("in_progress"),
                },
            )

            report = finalize_pending_todo(
                runtime, last_provider_call_index=5
            )

            self.assertTrue(report["applied"])
            self.assertFalse(report["all_terminal_after"])

    def test_no_pending_proposal_is_audited_and_idempotent(self) -> None:
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            _write(
                runtime / "todo_state.json",
                {
                    "schema_version": "cachescope.todo-state.v1",
                    "revision": 0,
                    "todos": [],
                },
            )
            first = finalize_pending_todo(
                runtime, last_provider_call_index=8
            )
            second = finalize_pending_todo(
                runtime, last_provider_call_index=8
            )
            self.assertEqual(first, second)
            self.assertFalse(first["applied"])
            self.assertEqual(first["reason"], "no_pending_proposal")

    def test_revision_mismatch_is_rejected_without_mutation(self) -> None:
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            state = {
                "schema_version": "cachescope.todo-state.v1",
                "revision": 3,
                "todos": _todo("in_progress"),
            }
            _write(runtime / "todo_state.json", state)
            _write(
                runtime / "pending_todo_state.json",
                {
                    "schema_version": "cachescope.pending-todo-state.v1",
                    "base_revision": 2,
                    "proposal_count": 1,
                    "first_provider_call_index": 4,
                    "latest_provider_call_index": 4,
                    "latest_call_id": "call-4",
                    "todos": _todo("completed"),
                },
            )
            with self.assertRaisesRegex(ValueError, "base revision"):
                finalize_pending_todo(
                    runtime, last_provider_call_index=6
                )
            self.assertEqual(
                json.loads(
                    (runtime / "todo_state.json").read_text(encoding="utf-8")
                ),
                state,
            )
            self.assertTrue((runtime / "pending_todo_state.json").exists())

    def test_pending_call_after_provider_end_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            _write(
                runtime / "todo_state.json",
                {
                    "schema_version": "cachescope.todo-state.v1",
                    "revision": 0,
                    "todos": _todo("in_progress"),
                },
            )
            _write(
                runtime / "pending_todo_state.json",
                {
                    "schema_version": "cachescope.pending-todo-state.v1",
                    "base_revision": 0,
                    "proposal_count": 1,
                    "first_provider_call_index": 5,
                    "latest_provider_call_index": 6,
                    "latest_call_id": "call-6",
                    "todos": _todo("completed"),
                },
            )
            with self.assertRaisesRegex(ValueError, "after the final"):
                finalize_pending_todo(
                    runtime, last_provider_call_index=5
                )


if __name__ == "__main__":
    unittest.main()
