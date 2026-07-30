import {
  appendFile,
  mkdir,
  readFile,
  rename,
  unlink,
  writeFile,
} from "node:fs/promises"
import { createHash } from "node:crypto"
import path from "node:path"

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

type Feedback = {
  provider_call_index: number
  source_call_index: number
  reuse_permille: number
  valid_tcw: string
  regime: "warm" | "cold" | "unavailable"
  raw_request_sha256: string
}

const REPORT_MARKER = "<!-- cachescope-ephemeral-tail-v1 -->"
const WARM_THRESHOLD_PERMILLE = 500
const runtimeRoot = process.env.CACHESCOPE_RUNTIME_DIR
if (!runtimeRoot || !path.isAbsolute(runtimeRoot)) {
  throw new Error("CACHESCOPE_RUNTIME_DIR must be an absolute path")
}
const cacheNamespace = process.env.CACHESCOPE_CACHE_NAMESPACE
if (!cacheNamespace || !/^ns_[0-9a-f]{12}$/.test(cacheNamespace)) {
  throw new Error("CACHESCOPE_CACHE_NAMESPACE is invalid")
}

const statePath = path.join(runtimeRoot, "todo_state.json")
const pendingPath = path.join(runtimeRoot, "pending_todo_state.json")
const actionsPath = path.join(runtimeRoot, "todo_actions.jsonl")
const detailsPath = path.join(runtimeRoot, "todo_action_details.jsonl")
const decisionsPath = path.join(runtimeRoot, "todo_decisions.jsonl")
const callsPath = path.join(runtimeRoot, "tool_calls.jsonl")
const injectionsPath = path.join(runtimeRoot, "memory_injections.jsonl")
const activeProviderCallPath = path.join(
  runtimeRoot,
  "active_provider_call.json",
)
const claimsRoot = path.join(runtimeRoot, "todo_action_claims")
let injectionIndex = 0
let toolCallIndex = 0

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex")
}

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

async function appendJsonl(file: string, value: unknown): Promise<void> {
  await mkdir(runtimeRoot, { recursive: true })
  await appendFile(file, canonical(value) + "\n", "utf8")
}

async function writeJsonAtomic(
  file: string,
  value: unknown,
): Promise<void> {
  const temporary = `${file}.tmp-${process.pid}-${Date.now()}`
  await writeFile(temporary, canonical(value) + "\n", "utf8")
  await rename(temporary, file)
}

async function removeIfPresent(file: string): Promise<void> {
  try {
    await unlink(file)
  } catch (error: any) {
    if (error?.code !== "ENOENT") throw error
  }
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

function validateTodos(value: unknown): Todo[] {
  if (!Array.isArray(value) || !value.every(validTodo)) {
    throw new Error("todowrite payload is invalid")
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

async function readState(): Promise<TodoState> {
  const value = JSON.parse(await readFile(statePath, "utf8")) as TodoState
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
    todos: validateTodos(value.todos),
  }
}

async function readPending(): Promise<PendingState | null> {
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
  return {
    ...value,
    todos: validateTodos(value.todos),
  }
}

async function activeProviderCall(): Promise<number> {
  const value = JSON.parse(
    await readFile(activeProviderCallPath, "utf8"),
  ) as Record<string, unknown>
  const index = Number(value.provider_call_index)
  if (
    value.schema_version !== "cachescope.active-provider-call.v1" ||
    !Number.isInteger(index) ||
    index < 1
  ) {
    throw new Error("active provider-call clock is invalid")
  }
  return index
}

function field(text: string, name: string, width: number): string {
  const pattern = new RegExp(`^${name}=([0-9]{${width}})$`, "gm")
  const matches = [...text.matchAll(pattern)]
  if (matches.length !== 1) {
    throw new Error(`CacheScope ${name} field differs`)
  }
  return matches[0][1]
}

async function displayedFeedback(
  providerCallIndex: number,
): Promise<Feedback> {
  const requestPath = path.join(
    runtimeRoot,
    "raw",
    `provider-call-${providerCallIndex.toString().padStart(4, "0")}.request.json`,
  )
  const requestText = await readFile(requestPath, "utf8")
  if (requestText.split(REPORT_MARKER).length !== 2) {
    throw new Error("outgoing request must contain exactly one report")
  }
  const request = JSON.parse(requestText) as Record<string, unknown>
  const messages = request.messages
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new Error("outgoing request has no messages")
  }
  const final = messages[messages.length - 1] as Record<string, unknown>
  const content = final?.content
  if (final?.role !== "user" || !Array.isArray(content) || !content.length) {
    throw new Error("CacheScope tail is not on the final user message")
  }
  const last = content[content.length - 1] as Record<string, unknown>
  const tail = last?.text
  if (
    last?.type !== "text" ||
    typeof tail !== "string" ||
    !tail.startsWith(REPORT_MARKER + "\n") ||
    !tail.includes('<cachescope_v1 read_only="true">') ||
    !tail.endsWith("</cachescope_v1>")
  ) {
    throw new Error("CacheScope tail boundary differs")
  }
  const sourceCallIndex = Number(field(tail, "source_call", 8))
  const reusePermille = Number(field(tail, "reuse_permille", 4))
  const validTcw = field(tail, "valid_tcw", 3)
  if (
    validTcw === "111" &&
    sourceCallIndex !== providerCallIndex - 1
  ) {
    throw new Error("valid feedback is not lag-one")
  }
  const regime =
    validTcw !== "111"
      ? "unavailable"
      : reusePermille >= WARM_THRESHOLD_PERMILLE
        ? "warm"
        : "cold"
  return {
    provider_call_index: providerCallIndex,
    source_call_index: sourceCallIndex,
    reuse_permille: reusePermille,
    valid_tcw: validTcw,
    regime,
    raw_request_sha256: sha256(requestText),
  }
}

async function claim(callID: string): Promise<boolean> {
  await mkdir(claimsRoot, { recursive: true })
  try {
    await mkdir(path.join(claimsRoot, sha256(callID)))
    return true
  } catch (error: any) {
    if (error?.code === "EEXIST") return false
    throw error
  }
}

function memoryBlock(state: TodoState): string {
  return [
    '<persistent_task_memory_v1 editable="via-todowrite-only">',
    `revision=${state.revision.toString().padStart(6, "0")}`,
    canonical(state.todos),
    "</persistent_task_memory_v1>",
  ].join("\n")
}

function topology(todos: Todo[]): unknown {
  return todos.map((item) => ({
    content: item.content,
    priority: item.priority,
  }))
}

function updateClass(
  before: Todo[],
  after: Todo[],
): "no_op" | "status_only" | "plan_change" {
  if (canonical(before) === canonical(after)) return "no_op"
  if (canonical(topology(before)) === canonical(topology(after))) {
    return "status_only"
  }
  return "plan_change"
}

function statusCounts(todos: Todo[]): Record<string, number> {
  const counts: Record<string, number> = {
    pending: 0,
    in_progress: 0,
    completed: 0,
    cancelled: 0,
  }
  for (const todo of todos) counts[todo.status] += 1
  return counts
}

function allTerminal(todos: Todo[]): boolean {
  return (
    todos.length > 0 &&
    todos.every(
      (todo) =>
        todo.status === "completed" || todo.status === "cancelled",
    )
  )
}

function networkCommand(command: string): boolean {
  return (
    /(^|[;&|]\s*)(curl|wget|git\s+(clone|fetch|pull)|(?:python\s+-m\s+)?pip\s+install|uv\s+pip\s+install|npm\s+(?:i|install)|pnpm|bun\s+(?:add|install)|apt(?:-get)?|apk|dnf|yum|docker|podman|ssh|scp|sftp|nc|ncat)\b/i.test(
      command,
    ) ||
    /https?:\/\/|(?:urllib|requests|httpx|socket)\s*(?:\.|\()/i.test(
      command,
    )
  )
}

export const CacheScopePlugin = async () => {
  await mkdir(runtimeRoot, { recursive: true })
  return {
    "experimental.chat.system.transform": async (
      input: { sessionID?: string },
      output: { system: string[] },
    ) => {
      const state = await readState()
      const block = memoryBlock(state)
      if (output.system.length < 1) {
        throw new Error("system prompt namespace boundary is invalid")
      }
      const namespaceBlock = [
        `<cache_namespace_v1 opaque="true">${cacheNamespace}`,
        "</cache_namespace_v1>",
      ].join("\n")
      if (output.system[0].includes(namespaceBlock)) {
        if (!output.system[0].startsWith(namespaceBlock + "\n")) {
          throw new Error("system prompt namespace boundary differs")
        }
      } else {
        output.system[0] = namespaceBlock + "\n" + output.system[0]
      }
      injectionIndex += 1
      output.system.push(block)
      await appendJsonl(injectionsPath, {
        schema_version: "cachescope.memory-injection.v1",
        injection_index: injectionIndex,
        session_id: input.sessionID ?? null,
        revision: state.revision,
        todo_count: state.todos.length,
        memory_sha256: sha256(block),
      })
    },
    "tool.execute.before": async (
      input: { tool: string; sessionID: string; callID: string },
      output: { args: any },
    ) => {
      const argsText = canonical(output.args)
      toolCallIndex += 1
      await appendJsonl(callsPath, {
        schema_version: "cachescope.tool-call.v1",
        tool_call_index: toolCallIndex,
        phase: "before",
        session_id: input.sessionID,
        call_id: input.callID,
        tool: input.tool,
        args_sha256: sha256(argsText),
        bash_command:
          input.tool === "bash"
            ? String(output.args?.command ?? "")
            : null,
      })
      if (
        input.tool === "bash" &&
        networkCommand(String(output.args?.command ?? ""))
      ) {
        throw new Error("network, containers, and package installs are disabled")
      }
    },
    "tool.execute.after": async (
      input: {
        tool: string
        sessionID: string
        callID: string
        args: any
      },
      _output: { title: string; output: string; metadata: any },
    ) => {
      if (input.tool !== "todowrite") return
      if (!(await claim(input.callID))) return

      const committed = await readState()
      const pending = await readPending()
      if (pending && pending.base_revision !== committed.revision) {
        throw new Error("pending Todo base revision differs")
      }
      const proposed = validateTodos(input.args?.todos)
      const providerCallIndex = await activeProviderCall()
      const feedback = await displayedFeedback(providerCallIndex)
      const classFromCommitted = updateClass(
        committed.todos,
        proposed,
      )
      const effectiveBefore = pending?.todos ?? committed.todos
      const classFromEffective = updateClass(
        effectiveBefore,
        proposed,
      )
      const terminal = allTerminal(proposed)
      const pendingCountBefore = pending?.proposal_count ?? 0
      let decision: "commit" | "defer" | "drop_no_op"
      let reason: string
      let revisionAfter = committed.revision
      let pendingCountAfter = pendingCountBefore

      if (classFromCommitted === "no_op") {
        decision = "drop_no_op"
        reason = pending ? "reverted_to_committed_state" : "exact_no_op"
        pendingCountAfter = 0
        await removeIfPresent(pendingPath)
      } else if (terminal) {
        decision = "commit"
        reason = "final_completion"
      } else if (classFromCommitted === "plan_change") {
        decision = "commit"
        reason = "plan_change"
      } else if (feedback.regime === "warm") {
        decision = "defer"
        reason = "warm_nonterminal_status"
        const nextPending: PendingState = {
          schema_version: "cachescope.pending-todo-state.v1",
          base_revision: committed.revision,
          proposal_count: pendingCountBefore + 1,
          first_provider_call_index:
            pending?.first_provider_call_index ?? providerCallIndex,
          latest_provider_call_index: providerCallIndex,
          latest_call_id: input.callID,
          todos: proposed,
        }
        pendingCountAfter = nextPending.proposal_count
        await writeJsonAtomic(pendingPath, nextPending)
      } else {
        decision = "commit"
        reason =
          feedback.regime === "cold"
            ? "cold_release"
            : "feedback_unavailable"
      }

      if (decision === "commit") {
        const next: TodoState = {
          schema_version: "cachescope.todo-state.v1",
          revision: committed.revision + 1,
          todos: proposed,
        }
        await writeJsonAtomic(statePath, next)
        await removeIfPresent(pendingPath)
        revisionAfter = next.revision
        pendingCountAfter = 0
        await appendJsonl(actionsPath, {
          schema_version: "cachescope.todo-action.v1",
          session_id: input.sessionID,
          call_id: input.callID,
          provider_call_index: providerCallIndex,
          revision_before: committed.revision,
          revision_after: next.revision,
          todo_count_before: committed.todos.length,
          todo_count_after: proposed.length,
          state_before_sha256: sha256(canonical(committed.todos)),
          state_after_sha256: sha256(canonical(proposed)),
          update_class: classFromCommitted,
          commit_reason: reason,
          batched_proposal_count: pendingCountBefore,
        })
        await appendJsonl(detailsPath, {
          schema_version: "cachescope.todo-action-detail.v1",
          session_id: input.sessionID,
          call_id: input.callID,
          provider_call_index: providerCallIndex,
          todo_count: proposed.length,
          status_counts: statusCounts(proposed),
          all_terminal: terminal,
          topology_sha256: sha256(canonical(topology(proposed))),
        })
      }

      await appendJsonl(decisionsPath, {
        schema_version: "cachescope.todo-decision.v1",
        session_id: input.sessionID,
        call_id: input.callID,
        provider_call_index: providerCallIndex,
        feedback_source_call_index: feedback.source_call_index,
        reuse_permille: feedback.reuse_permille,
        valid_tcw: feedback.valid_tcw,
        feedback_regime: feedback.regime,
        raw_request_sha256: feedback.raw_request_sha256,
        warm_threshold_permille: WARM_THRESHOLD_PERMILLE,
        update_class_from_committed: classFromCommitted,
        update_class_from_effective: classFromEffective,
        all_terminal: terminal,
        decision,
        reason,
        revision_before: committed.revision,
        revision_after: revisionAfter,
        committed_memory_before_sha256: sha256(memoryBlock(committed)),
        committed_memory_after_sha256:
          decision === "commit"
            ? sha256(
                memoryBlock({
                  schema_version: "cachescope.todo-state.v1",
                  revision: revisionAfter,
                  todos: proposed,
                }),
              )
            : sha256(memoryBlock(committed)),
        proposed_state_sha256: sha256(canonical(proposed)),
        pending_proposal_count_before: pendingCountBefore,
        pending_proposal_count_after: pendingCountAfter,
      })
    },
  }
}
