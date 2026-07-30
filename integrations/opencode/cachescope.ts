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

import {
  CacheScopePlugin as BoundedPersistencePlugin,
} from "./bounded_persistence"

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
  total_input_tokens: number
  uncached_input_tokens: number
  cached_read_tokens: number
  cache_write_tokens: number
  reuse_permille: number
  valid_tcw: string
  raw_request_sha256: string
}

type Materialization = {
  event: "native_commit" | "deadline_commit"
  revision: number
  first_materialized_provider_call_index: number
}

type Certificate = {
  available: boolean
  calibration_event: string | null
  calibration_revision: number | null
  calibration_first_materialized_provider_call_index: number | null
  calibration_display_provider_call_index: number | null
  calibration_source_call_index: number | null
  calibration_cached_read_tokens: number | null
  cache_boundary_tokens_before_edit: number | null
  reusable_tokens_behind_edit: number | null
  gross_saving_units: number | null
  safety_margin_units: number
  net_saving_units: number | null
  eligible: boolean
}

const REPORT_MARKER = "<!-- cachescope-ephemeral-tail-v1 -->"
const UNCACHED_INPUT_PRICE_UNITS = 300
const CACHED_READ_PRICE_UNITS = 60
const BOUNDARY_PADDING_TOKENS = 256
const SAFETY_MARGIN_TOKENS = 256
const MAX_DEFERRED_PROVIDER_REQUESTS = 3

const runtimeRoot = process.env.CACHESCOPE_RUNTIME_DIR
if (!runtimeRoot || !path.isAbsolute(runtimeRoot)) {
  throw new Error("CACHESCOPE_RUNTIME_DIR must be an absolute path")
}
const statePath = path.join(runtimeRoot, "todo_state.json")
const pendingPath = path.join(runtimeRoot, "pending_todo_state.json")
const actionsPath = path.join(runtimeRoot, "todo_actions.jsonl")
const detailsPath = path.join(runtimeRoot, "todo_action_details.jsonl")
const decisionsPath = path.join(runtimeRoot, "todo_decisions.jsonl")
const boundaryPath = path.join(runtimeRoot, "todo_boundary_commits.jsonl")
const claimsRoot = path.join(runtimeRoot, "todo_action_claims")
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

function hashText(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex")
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

async function readJsonl(file: string): Promise<Record<string, any>[]> {
  let text: string
  try {
    text = await readFile(file, "utf8")
  } catch (error: any) {
    if (error?.code === "ENOENT") return []
    throw error
  }
  return text
    .split(/\r?\n/)
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as Record<string, any>)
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
  return { ...value, todos: validateTodos(value.todos) }
}

async function activeProviderCall(): Promise<number> {
  const value = JSON.parse(
    await readFile(
      path.join(runtimeRoot, "active_provider_call.json"),
      "utf8",
    ),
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

function field(text: string, name: string, width: number): number {
  const pattern = new RegExp(`^${name}=([0-9]{${width}})$`, "gm")
  const matches = [...text.matchAll(pattern)]
  if (matches.length !== 1) {
    throw new Error(`CacheScope ${name} field differs`)
  }
  return Number(matches[0][1])
}

function requestTail(request: Record<string, any>): string {
  const messages = request.messages
  if (!Array.isArray(messages) || !messages.length) {
    throw new Error("outgoing request has no messages")
  }
  const final = messages[messages.length - 1]
  const content = final?.content
  if (final?.role !== "user" || !Array.isArray(content) || !content.length) {
    throw new Error("CacheScope tail is not on the final user message")
  }
  const last = content[content.length - 1]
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
  return tail
}

async function displayedFeedback(
  providerCallIndex: number,
): Promise<Feedback> {
  const requestPath = path.join(
    rawRoot,
    `provider-call-${providerCallIndex.toString().padStart(4, "0")}.request.json`,
  )
  const requestText = await readFile(requestPath, "utf8")
  if (requestText.split(REPORT_MARKER).length !== 2) {
    throw new Error("outgoing request must contain exactly one report")
  }
  const request = JSON.parse(requestText) as Record<string, any>
  const tail = requestTail(request)
  const source = field(tail, "source_call", 8)
  const valid = [...tail.matchAll(/^valid_tcw=([01]{3})$/gm)]
  if (valid.length !== 1) {
    throw new Error("CacheScope valid_tcw field differs")
  }
  const validTcw = valid[0][1]
  if (validTcw === "111" && source !== providerCallIndex - 1) {
    throw new Error("valid feedback is not lag-one")
  }
  return {
    provider_call_index: providerCallIndex,
    source_call_index: source,
    total_input_tokens: field(tail, "total_input", 10),
    uncached_input_tokens: field(tail, "uncached_input", 10),
    cached_read_tokens: field(tail, "cached_read", 10),
    cache_write_tokens: field(tail, "cache_write", 10),
    reuse_permille: field(tail, "reuse_permille", 4),
    valid_tcw: validTcw,
    raw_request_sha256: hashText(requestText),
  }
}

function memoryRevision(request: Record<string, any>): number {
  const text = JSON.stringify(request.system)
  const matches = [...text.matchAll(/revision=([0-9]{6})/g)]
  if (matches.length !== 1) {
    throw new Error("persistent Todo revision boundary differs")
  }
  return Number(matches[0][1])
}

async function materializationForRevision(
  revision: number,
): Promise<Materialization | null> {
  if (revision === 0) return null
  const actions = await readJsonl(actionsPath)
  const boundaries = await readJsonl(boundaryPath)
  const candidates: Materialization[] = []
  for (const row of actions) {
    if (Number(row.revision_after) === revision) {
      candidates.push({
        event: "native_commit",
        revision,
        first_materialized_provider_call_index:
          Number(row.provider_call_index) + 1,
      })
    }
  }
  for (const row of boundaries) {
    if (Number(row.revision_after) === revision) {
      candidates.push({
        event: "deadline_commit",
        revision,
        first_materialized_provider_call_index:
          Number(row.provider_call_index),
      })
    }
  }
  if (candidates.length !== 1) {
    throw new Error("Todo materialization event is absent or duplicated")
  }
  return candidates[0]
}

function unavailableCertificate(): Certificate {
  return {
    available: false,
    calibration_event: null,
    calibration_revision: null,
    calibration_first_materialized_provider_call_index: null,
    calibration_display_provider_call_index: null,
    calibration_source_call_index: null,
    calibration_cached_read_tokens: null,
    cache_boundary_tokens_before_edit: null,
    reusable_tokens_behind_edit: null,
    gross_saving_units: null,
    safety_margin_units:
      SAFETY_MARGIN_TOKENS * UNCACHED_INPUT_PRICE_UNITS,
    net_saving_units: null,
    eligible: false,
  }
}

async function costCertificate(
  providerCallIndex: number,
  revision: number,
  current: Feedback,
): Promise<Certificate> {
  if (current.valid_tcw !== "111") return unavailableCertificate()
  const event = await materializationForRevision(revision)
  if (!event) return unavailableCertificate()
  const displayCall =
    event.first_materialized_provider_call_index + 1
  if (displayCall >= providerCallIndex) return unavailableCertificate()
  const calibration = await displayedFeedback(displayCall)
  if (
    calibration.valid_tcw !== "111" ||
    calibration.source_call_index !==
      event.first_materialized_provider_call_index
  ) {
    return unavailableCertificate()
  }
  const calibrationRequest = JSON.parse(
    await readFile(
      path.join(
        rawRoot,
        `provider-call-${displayCall.toString().padStart(4, "0")}.request.json`,
      ),
      "utf8",
    ),
  ) as Record<string, any>
  if (memoryRevision(calibrationRequest) !== revision) {
    return unavailableCertificate()
  }
  const boundary =
    calibration.cached_read_tokens + BOUNDARY_PADDING_TOKENS
  const reusable = Math.max(
    current.cached_read_tokens - boundary,
    0,
  )
  const gross =
    reusable *
    (UNCACHED_INPUT_PRICE_UNITS - CACHED_READ_PRICE_UNITS)
  const margin =
    SAFETY_MARGIN_TOKENS * UNCACHED_INPUT_PRICE_UNITS
  const net = gross - margin
  return {
    available: true,
    calibration_event: event.event,
    calibration_revision: revision,
    calibration_first_materialized_provider_call_index:
      event.first_materialized_provider_call_index,
    calibration_display_provider_call_index: displayCall,
    calibration_source_call_index: calibration.source_call_index,
    calibration_cached_read_tokens:
      calibration.cached_read_tokens,
    cache_boundary_tokens_before_edit: boundary,
    reusable_tokens_behind_edit: reusable,
    gross_saving_units: gross,
    safety_margin_units: margin,
    net_saving_units: net,
    eligible: net > 0,
  }
}

async function claim(callID: string): Promise<boolean> {
  await mkdir(claimsRoot, { recursive: true })
  try {
    await mkdir(path.join(claimsRoot, hashText(callID)))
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
  if (
    before.length === after.length &&
    before.every(
      (item, index) =>
        item.content === after[index].content &&
        item.priority === after[index].priority,
    )
  ) {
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

export const CacheScopePlugin = async (...args: any[]) => {
  const base = await (BoundedPersistencePlugin as any)(...args)
  return {
    ...base,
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
      const certificate = await costCertificate(
        providerCallIndex,
        committed.revision,
        feedback,
      )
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
      } else if (certificate.eligible) {
        decision = "defer"
        reason = "positive_cost_certificate"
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
        reason = certificate.available
          ? "nonpositive_cost_certificate"
          : "certificate_unavailable"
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
          state_before_sha256: hashText(canonical(committed.todos)),
          state_after_sha256: hashText(canonical(proposed)),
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
          topology_sha256: hashText(canonical(topology(proposed))),
        })
      }

      await appendJsonl(decisionsPath, {
        schema_version: "cachescope.todo-decision.v1",
        session_id: input.sessionID,
        call_id: input.callID,
        provider_call_index: providerCallIndex,
        feedback_source_call_index: feedback.source_call_index,
        total_input_tokens: feedback.total_input_tokens,
        uncached_input_tokens: feedback.uncached_input_tokens,
        cached_read_tokens: feedback.cached_read_tokens,
        cache_write_tokens: feedback.cache_write_tokens,
        reuse_permille: feedback.reuse_permille,
        valid_tcw: feedback.valid_tcw,
        raw_request_sha256: feedback.raw_request_sha256,
        calibration_event: certificate.calibration_event,
        calibration_revision: certificate.calibration_revision,
        calibration_first_materialized_provider_call_index:
          certificate.calibration_first_materialized_provider_call_index,
        calibration_display_provider_call_index:
          certificate.calibration_display_provider_call_index,
        calibration_source_call_index:
          certificate.calibration_source_call_index,
        calibration_cached_read_tokens:
          certificate.calibration_cached_read_tokens,
        boundary_padding_tokens: BOUNDARY_PADDING_TOKENS,
        cache_boundary_tokens_before_edit:
          certificate.cache_boundary_tokens_before_edit,
        reusable_tokens_behind_edit:
          certificate.reusable_tokens_behind_edit,
        uncached_input_price_units: UNCACHED_INPUT_PRICE_UNITS,
        cached_read_price_units: CACHED_READ_PRICE_UNITS,
        gross_saving_units: certificate.gross_saving_units,
        safety_margin_tokens: SAFETY_MARGIN_TOKENS,
        safety_margin_units: certificate.safety_margin_units,
        net_saving_units: certificate.net_saving_units,
        certificate_available: certificate.available,
        certificate_eligible: certificate.eligible,
        maximum_deferred_provider_requests:
          MAX_DEFERRED_PROVIDER_REQUESTS,
        update_class_from_committed: classFromCommitted,
        update_class_from_effective: classFromEffective,
        all_terminal: terminal,
        decision,
        reason,
        revision_before: committed.revision,
        revision_after: revisionAfter,
        committed_memory_before_sha256:
          hashText(memoryBlock(committed)),
        committed_memory_after_sha256:
          decision === "commit"
            ? hashText(
                memoryBlock({
                  schema_version: "cachescope.todo-state.v1",
                  revision: revisionAfter,
                  todos: proposed,
                }),
              )
            : hashText(memoryBlock(committed)),
        proposed_state_sha256: hashText(canonical(proposed)),
        pending_proposal_count_before: pendingCountBefore,
        pending_proposal_count_after: pendingCountAfter,
      })
    },
  }
}
