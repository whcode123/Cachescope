import {
  appendFile,
  mkdir,
  readFile,
  readdir,
  rename,
  unlink,
  writeFile,
} from "node:fs/promises"
import { createHash } from "node:crypto"
import path from "node:path"

import {
  CacheScopePlugin as DeferredPersistencePlugin,
} from "./deferred_persistence"

type Todo = {
  content: string
  status: "pending" | "in_progress" | "completed" | "cancelled"
  priority: "high" | "medium" | "low"
}

type TodoState = {
  schema_version: "cachescope.todo-state.v1"
  revision: number
  todos: Todo[]
}

type PendingState = {
  schema_version: "cachescope.pending-todo-state.v1"
  base_revision: number
  proposal_count: number
  first_provider_call_index: number
  latest_provider_call_index: number
  latest_call_id: string
  todos: Todo[]
}

const MAX_DEFERRED_PROVIDER_REQUESTS = 3
const runtimeRoot = process.env.CACHESCOPE_RUNTIME_DIR
if (!runtimeRoot || !path.isAbsolute(runtimeRoot)) {
  throw new Error("CACHESCOPE_RUNTIME_DIR must be an absolute path")
}
const statePath = path.join(runtimeRoot, "todo_state.json")
const pendingPath = path.join(runtimeRoot, "pending_todo_state.json")
const boundaryPath = path.join(runtimeRoot, "todo_boundary_commits.jsonl")
const rawRoot = path.join(runtimeRoot, "raw")

function canonical(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonical).join(",")}]`
  }
  if (value && typeof value === "object") {
    return `{${Object.entries(value as Record<string, unknown>)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`)
      .join(",")}}`
  }
  return JSON.stringify(value)
}

function sha256(value: unknown): string {
  return createHash("sha256")
    .update(canonical(value), "utf8")
    .digest("hex")
}

async function writeJsonAtomic(
  file: string,
  value: unknown,
): Promise<void> {
  const temporary = `${file}.tmp-${process.pid}-${Date.now()}`
  await writeFile(temporary, canonical(value) + "\n", "utf8")
  await rename(temporary, file)
}

async function appendJsonl(file: string, value: unknown): Promise<void> {
  await mkdir(runtimeRoot, { recursive: true })
  await appendFile(file, canonical(value) + "\n", "utf8")
}

function validTodo(value: unknown): value is Todo {
  if (!value || typeof value !== "object") return false
  const item = value as Record<string, unknown>
  return (
    canonical(Object.keys(item).sort()) ===
      canonical(["content", "priority", "status"]) &&
    typeof item.content === "string" &&
    item.content.trim() !== "" &&
    ["pending", "in_progress", "completed", "cancelled"].includes(
      String(item.status),
    ) &&
    ["high", "medium", "low"].includes(String(item.priority))
  )
}

function todos(value: unknown): Todo[] {
  if (!Array.isArray(value) || !value.every(validTodo)) {
    throw new Error("Todo payload is invalid")
  }
  const active = value.filter((item) => item.status === "in_progress")
  const unfinished = value.some(
    (item) => item.status === "pending" || item.status === "in_progress",
  )
  if (unfinished && active.length !== 1) {
    throw new Error("unfinished Todo memory must have one in-progress item")
  }
  return value.map((item) => ({ ...item }))
}

async function state(): Promise<TodoState> {
  const value = JSON.parse(
    await readFile(statePath, "utf8"),
  ) as TodoState
  if (
    value.schema_version !== "cachescope.todo-state.v1" ||
    !Number.isInteger(value.revision) ||
    value.revision < 0
  ) {
    throw new Error("todo_state.json is invalid")
  }
  return {
    schema_version: "cachescope.todo-state.v1",
    revision: value.revision,
    todos: todos(value.todos),
  }
}

async function pending(): Promise<PendingState | null> {
  let text: string
  try {
    text = await readFile(pendingPath, "utf8")
  } catch (error: any) {
    if (error?.code === "ENOENT") return null
    throw error
  }
  const value = JSON.parse(text) as PendingState
  if (
    value.schema_version !== "cachescope.pending-todo-state.v1" ||
    !Number.isInteger(value.base_revision) ||
    value.base_revision < 0 ||
    !Number.isInteger(value.proposal_count) ||
    value.proposal_count < 1 ||
    !Number.isInteger(value.first_provider_call_index) ||
    value.first_provider_call_index < 1 ||
    !Number.isInteger(value.latest_provider_call_index) ||
    value.latest_provider_call_index <
      value.first_provider_call_index ||
    typeof value.latest_call_id !== "string" ||
    value.latest_call_id === ""
  ) {
    throw new Error("pending_todo_state.json is invalid")
  }
  return {...value, todos: todos(value.todos)}
}

async function nextProviderCallIndex(): Promise<number> {
  let names: string[]
  try {
    names = await readdir(rawRoot)
  } catch (error: any) {
    if (error?.code === "ENOENT") return 1
    throw error
  }
  const indexes = names
    .map((name) => {
      const match = /^provider-call-([0-9]{4})\.request\.json$/.exec(name)
      return match ? Number(match[1]) : null
    })
    .filter((item): item is number => item !== null)
    .sort((left, right) => left - right)
  for (let offset = 0; offset < indexes.length; offset += 1) {
    if (indexes[offset] !== offset + 1) {
      throw new Error("provider request files are not contiguous")
    }
  }
  return indexes.length + 1
}

async function releaseAtDeadline(sessionID?: string): Promise<void> {
  const held = await pending()
  if (!held) return
  const nextCall = await nextProviderCallIndex()
  if (
    nextCall <= held.latest_provider_call_index ||
    held.latest_provider_call_index < held.first_provider_call_index
  ) {
    throw new Error("pending Todo provider clock differs")
  }
  const deferredRequests =
    nextCall - held.first_provider_call_index - 1
  if (deferredRequests < MAX_DEFERRED_PROVIDER_REQUESTS) return

  const committed = await state()
  if (held.base_revision !== committed.revision) {
    throw new Error("pending Todo base revision differs")
  }
  const next: TodoState = {
    schema_version: "cachescope.todo-state.v1",
    revision: committed.revision + 1,
    todos: held.todos,
  }
  await writeJsonAtomic(statePath, next)
  await unlink(pendingPath)
  await appendJsonl(boundaryPath, {
    schema_version: "cachescope.boundary-commit.v1",
    session_id: sessionID ?? null,
    decision: "commit",
    reason: "deferral_deadline",
    provider_call_index: nextCall,
    first_pending_provider_call_index:
      held.first_provider_call_index,
    latest_pending_provider_call_index:
      held.latest_provider_call_index,
    deferred_provider_requests: deferredRequests,
    maximum_deferred_provider_requests:
      MAX_DEFERRED_PROVIDER_REQUESTS,
    proposal_count: held.proposal_count,
    revision_before: committed.revision,
    revision_after: next.revision,
    state_before_sha256: sha256(committed),
    state_after_sha256: sha256(next),
  })
}

export const CacheScopePlugin = async (...args: any[]) => {
  const base = await (DeferredPersistencePlugin as any)(...args)
  const transform = base["experimental.chat.system.transform"]
  if (typeof transform !== "function") {
    throw new Error("base CacheScope system transform is absent")
  }
  return {
    ...base,
    "experimental.chat.system.transform": async (
      input: { sessionID?: string },
      output: { system: string[] },
    ) => {
      await releaseAtDeadline(input.sessionID)
      await transform(input, output)
    },
  }
}
