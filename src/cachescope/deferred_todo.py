"""Small persistence helpers for cache-conditioned Todo memory.

The online policy may keep the latest non-urgent status-only proposal outside
the stable provider prefix.  ``finalize_pending_todo`` is a post-provider
consistency operation: after a trajectory has ended, it persists that latest
proposal locally without making another model request.  Consequently, the
operation is never counted as a cache or provider-cost improvement.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any

from .canonical import canonical_json


STATE_SCHEMA = "cachescope.todo-state.v1"
PENDING_SCHEMA = "cachescope.pending-todo-state.v1"
FINALIZATION_SCHEMA = "cachescope.todo-end-finalization.v1"
_TODO_KEYS = {"content", "priority", "status"}
_STATUSES = {"pending", "in_progress", "completed", "cancelled"}
_PRIORITIES = {"high", "medium", "low"}


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        canonical_json(value) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _validate_todos(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("todos must be a list")
    todos: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict) or set(item) != _TODO_KEYS:
            raise ValueError("Todo fields differ")
        content = item.get("content")
        status = item.get("status")
        priority = item.get("priority")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Todo content is invalid")
        if status not in _STATUSES:
            raise ValueError("Todo status is invalid")
        if priority not in _PRIORITIES:
            raise ValueError("Todo priority is invalid")
        todos.append(
            {
                "content": content,
                "status": str(status),
                "priority": str(priority),
            }
        )
    active = sum(item["status"] == "in_progress" for item in todos)
    unfinished = any(
        item["status"] in {"pending", "in_progress"} for item in todos
    )
    if unfinished and active != 1:
        raise ValueError("unfinished Todo state must have one in-progress item")
    return todos


def _validate_state(value: dict[str, Any]) -> dict[str, Any]:
    if set(value) != {"schema_version", "revision", "todos"}:
        raise ValueError("Todo state fields differ")
    revision = value.get("revision")
    if (
        value.get("schema_version") != STATE_SCHEMA
        or isinstance(revision, bool)
        or not isinstance(revision, int)
        or revision < 0
    ):
        raise ValueError("Todo state metadata is invalid")
    return {
        "schema_version": STATE_SCHEMA,
        "revision": revision,
        "todos": _validate_todos(value.get("todos")),
    }


def _validate_pending(value: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version",
        "base_revision",
        "proposal_count",
        "first_provider_call_index",
        "latest_provider_call_index",
        "latest_call_id",
        "todos",
    }
    if set(value) != required:
        raise ValueError("pending Todo fields differ")
    integers = (
        "base_revision",
        "proposal_count",
        "first_provider_call_index",
        "latest_provider_call_index",
    )
    if value.get("schema_version") != PENDING_SCHEMA:
        raise ValueError("pending Todo schema differs")
    for field in integers:
        item = value.get(field)
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"pending Todo {field} is invalid")
    if (
        value["base_revision"] < 0
        or value["proposal_count"] < 1
        or value["first_provider_call_index"] < 1
        or value["latest_provider_call_index"]
        < value["first_provider_call_index"]
        or not isinstance(value.get("latest_call_id"), str)
        or not value["latest_call_id"]
    ):
        raise ValueError("pending Todo metadata is invalid")
    return {
        **value,
        "todos": _validate_todos(value.get("todos")),
    }


def _hash(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _all_terminal(todos: list[dict[str, str]]) -> bool:
    return bool(todos) and all(
        item["status"] in {"completed", "cancelled"} for item in todos
    )


def finalize_pending_todo(
    runtime_dir: Path,
    *,
    last_provider_call_index: int,
) -> dict[str, Any]:
    """Persist the latest pending proposal after all provider calls have ended.

    This function must be called by the trajectory runner only after the model
    process has exited and the final provider call index is known.  It never
    issues or schedules a provider request.
    """

    if (
        isinstance(last_provider_call_index, bool)
        or not isinstance(last_provider_call_index, int)
        or last_provider_call_index < 1
    ):
        raise ValueError("last_provider_call_index must be positive")
    runtime_dir = runtime_dir.resolve()
    state_path = runtime_dir / "todo_state.json"
    pending_path = runtime_dir / "pending_todo_state.json"
    audit_path = runtime_dir / "todo_end_finalization.json"

    if audit_path.exists():
        existing = _read_object(audit_path)
        if (
            existing.get("schema_version") != FINALIZATION_SCHEMA
            or existing.get("last_provider_call_index")
            != last_provider_call_index
        ):
            raise ValueError("existing Todo finalization audit differs")
        return existing

    state = _validate_state(_read_object(state_path))
    state_before_sha256 = _hash(state)
    if not pending_path.exists():
        report = {
            "schema_version": FINALIZATION_SCHEMA,
            "applied": False,
            "reason": "no_pending_proposal",
            "last_provider_call_index": last_provider_call_index,
            "proposal_count": 0,
            "revision_before": state["revision"],
            "revision_after": state["revision"],
            "state_before_sha256": state_before_sha256,
            "state_after_sha256": state_before_sha256,
            "all_terminal_after": _all_terminal(state["todos"]),
            "provider_effect": "none_post_final_provider_call",
        }
        _write_json_atomic(audit_path, report)
        return report

    pending = _validate_pending(_read_object(pending_path))
    if pending["base_revision"] != state["revision"]:
        raise ValueError("pending Todo base revision differs")
    if pending["latest_provider_call_index"] > last_provider_call_index:
        raise ValueError("pending Todo occurs after the final provider call")

    next_state = {
        "schema_version": STATE_SCHEMA,
        "revision": state["revision"] + 1,
        "todos": pending["todos"],
    }
    _write_json_atomic(state_path, next_state)
    pending_path.unlink()
    report = {
        "schema_version": FINALIZATION_SCHEMA,
        "applied": True,
        "reason": "trajectory_end_local_flush",
        "last_provider_call_index": last_provider_call_index,
        "first_pending_provider_call_index": pending[
            "first_provider_call_index"
        ],
        "latest_pending_provider_call_index": pending[
            "latest_provider_call_index"
        ],
        "proposal_count": pending["proposal_count"],
        "latest_call_id_sha256": sha256(
            pending["latest_call_id"].encode("utf-8")
        ).hexdigest(),
        "revision_before": state["revision"],
        "revision_after": next_state["revision"],
        "state_before_sha256": state_before_sha256,
        "state_after_sha256": _hash(next_state),
        "all_terminal_after": _all_terminal(next_state["todos"]),
        "provider_effect": "none_post_final_provider_call",
    }
    _write_json_atomic(audit_path, report)
    return report
