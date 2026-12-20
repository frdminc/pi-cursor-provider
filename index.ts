/**
 * Pi Cursor Provider Extension
 *
 * Routes Pi model requests through the Cursor Agent CLI (`agent`) so that any
 * active Cursor subscription can be used from inside Pi.
 *
 * Authentication is handled by the CLI itself — run `agent login` (or set the
 * CURSOR_API_KEY environment variable) before using this provider.
 *
 * Usage:
 *   pi install npm:@netandreus/pi-cursor-provider
 *   # Then /model cursor/<model-id>, e.g. /model cursor/auto
 *
 * Configuration env vars:
 *   CURSOR_AGENT_PATH   Path to the Cursor Agent CLI binary (default: "agent")
 *   CURSOR_API_KEY      API key for Cursor (used by the agent subprocess if set)
 *   CURSOR_MODELS_CACHE Path to cached model catalog JSON (default: ~/.pi/agent/cursor-models-cache.json)
 */

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import type {
  Api,
  AssistantMessage,
  AssistantMessageEventStream,
  Context,
  Model,
  SimpleStreamOptions,
  TextContent,
  ThinkingContent,
  ToolCall,
} from "@mariozechner/pi-ai";
import { createAssistantMessageEventStream } from "@mariozechner/pi-ai";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import {
  createBashToolDefinition,
  createEditToolDefinition,
  createFindToolDefinition,
  createGrepToolDefinition,
  createLsToolDefinition,
  createReadToolDefinition,
  createWriteToolDefinition,
} from "@mariozechner/pi-coding-agent";

// ---------------------------------------------------------------------------
// Cursor-owned tool call passthrough state
// ---------------------------------------------------------------------------

/** Results from Cursor CLI tool runs, keyed by Pi toolCall id — used to block re-execution. */
interface CursorPendingResult {
  content: Array<{ type: "text"; text: string }>;
  details: Record<string, unknown>;
  exitCode?: number;
  isError: boolean;
}

const cursorOwnedToolCalls = new Set<string>();
const cursorPendingResults = new Map<string, CursorPendingResult>();
const lastTurnCursorCallIds = new Set<string>();

/**
 * Pi's TUI always renders ToolExecutionComponents *after* the assistant bubble.
 * Cursor packs tools + final answer into one stream, so a single message looks
 * backwards (answer first, tools last). We hold post-tool thinking/text and emit
 * it on the next streamSimple turn after tool passthrough.
 */
interface CursorFollowUp {
  thinking: string;
  text: string;
}
let pendingCursorFollowUp: CursorFollowUp | null = null;
/** When true, Cursor-owned tool executes must not terminate the agent loop. */
let cursorExpectFollowUp = false;

const CURSOR_FALLBACK_TOOL_NAME = "cursor_tool";
const DEFAULT_INACTIVE_BUILTIN_TOOLS = new Set(["grep", "find", "ls"]);

function isToolFollowUpTurn(context: Context): boolean {
  const msgs = context.messages;
  if (msgs.length === 0) return false;
  return msgs[msgs.length - 1]?.role === "toolResult";
}

function clearCursorCallIds(ids: Iterable<string>): void {
  for (const id of ids) {
    cursorOwnedToolCalls.delete(id);
    cursorPendingResults.delete(id);
  }
}

function clearLastTurnCursorCallIds(): void {
  clearCursorCallIds(lastTurnCursorCallIds);
  lastTurnCursorCallIds.clear();
}

function appendSegment(existing: string, next: string): string {
  if (!next) return existing;
  if (!existing) return next;
  if (/\s$/.test(existing) || /^\s/.test(next)) return existing + next;
  return `${existing}\n\n${next}`;
}

interface SystemToolDeltaMessage {
  role?: string;
  toolsAdded?: Array<{ name?: string }>;
  toolsRemoved?: Array<{ name?: string }>;
}

/**
 * Resolve active tool names across both Pi 0.x (`context.tools`) and Pi 1.x
 * (`TranscriptContext` system message `toolsAdded` / `toolsRemoved` deltas).
 */
export function resolveActiveToolNames(context: Context): Set<string> {
  const active = new Set<string>();
  const directTools = (context as { tools?: ReadonlyArray<{ name?: string }> }).tools;
  if (Array.isArray(directTools) && directTools.length > 0) {
    for (const tool of directTools) {
      if (typeof tool?.name === "string" && tool.name.length > 0) active.add(tool.name);
    }
    return active;
  }
  const messages = (context.messages ?? []) as readonly SystemToolDeltaMessage[];
  for (const msg of messages) {
    if (msg.role !== "system") continue;
    for (const tool of msg.toolsRemoved ?? []) {
      if (typeof tool?.name === "string") active.delete(tool.name);
    }
    for (const tool of msg.toolsAdded ?? []) {
      if (typeof tool?.name === "string" && tool.name.length > 0) active.add(tool.name);
    }
  }
  return active;
}

// ---------------------------------------------------------------------------
// Model definitions
// ---------------------------------------------------------------------------

interface CursorModelDef {
  id: string;
  name: string;
  reasoning: boolean;
  contextWindow: number;
  maxTokens: number;
}

/**
 * Static fallback list. Used when `agent models` fails or times out, and as
 * an attribute lookup table for models discovered dynamically.
 *
 * Source: `agent models` output (Cursor Agent CLI v2026.02.13-41ac335).
 */
const STATIC_MODELS: CursorModelDef[] = [
  // Auto — CLI may emit thinking deltas even on Auto; mark reasoning so Pi shows the trail.
  { id: "auto", name: "Auto", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  // Composer
  { id: "composer-1.5", name: "Composer 1.5", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "composer-1", name: "Composer 1", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  // Claude Opus
  { id: "opus-4.6-thinking", name: "Claude 4.6 Opus (Thinking)", reasoning: true, contextWindow: 200000, maxTokens: 32000 },
  { id: "opus-4.6", name: "Claude 4.6 Opus", reasoning: false, contextWindow: 200000, maxTokens: 32000 },
  { id: "opus-4.5-thinking", name: "Claude 4.5 Opus (Thinking)", reasoning: true, contextWindow: 200000, maxTokens: 32000 },
  { id: "opus-4.5", name: "Claude 4.5 Opus", reasoning: false, contextWindow: 200000, maxTokens: 32000 },
  // Claude Sonnet
  { id: "sonnet-4.6-thinking", name: "Claude 4.6 Sonnet (Thinking)", reasoning: true, contextWindow: 200000, maxTokens: 32000 },
  { id: "sonnet-4.6", name: "Claude 4.6 Sonnet", reasoning: false, contextWindow: 200000, maxTokens: 32000 },
  { id: "sonnet-4.5-thinking", name: "Claude 4.5 Sonnet (Thinking)", reasoning: true, contextWindow: 200000, maxTokens: 32000 },
  { id: "sonnet-4.5", name: "Claude 4.5 Sonnet", reasoning: false, contextWindow: 200000, maxTokens: 32000 },
  // GPT-5 series
  { id: "gpt-5.3-codex", name: "GPT-5.3 Codex", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-low", name: "GPT-5.3 Codex Low", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-high", name: "GPT-5.3 Codex High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-xhigh", name: "GPT-5.3 Codex Extra High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-fast", name: "GPT-5.3 Codex Fast", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-low-fast", name: "GPT-5.3 Codex Low Fast", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-high-fast", name: "GPT-5.3 Codex High Fast", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.3-codex-xhigh-fast", name: "GPT-5.3 Codex Extra High Fast", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2", name: "GPT-5.2", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-high", name: "GPT-5.2 High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex", name: "GPT-5.2 Codex", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-high", name: "GPT-5.2 Codex High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-low", name: "GPT-5.2 Codex Low", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-xhigh", name: "GPT-5.2 Codex Extra High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-fast", name: "GPT-5.2 Codex Fast", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-high-fast", name: "GPT-5.2 Codex High Fast", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-low-fast", name: "GPT-5.2 Codex Low Fast", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.2-codex-xhigh-fast", name: "GPT-5.2 Codex Extra High Fast", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.1-high", name: "GPT-5.1 High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.1-codex-max", name: "GPT-5.1 Codex Max", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.1-codex-max-high", name: "GPT-5.1 Codex Max High", reasoning: true, contextWindow: 200000, maxTokens: 32768 },
  { id: "gpt-5.1-codex-mini", name: "GPT-5.1 Codex Mini", reasoning: false, contextWindow: 200000, maxTokens: 32768 },
  // Gemini
  { id: "gemini-3-pro", name: "Gemini 3 Pro", reasoning: false, contextWindow: 1000000, maxTokens: 65536 },
  { id: "gemini-3-flash", name: "Gemini 3 Flash", reasoning: false, contextWindow: 1000000, maxTokens: 65536 },
  // Grok
  { id: "grok", name: "Grok", reasoning: false, contextWindow: 131072, maxTokens: 32768 },
];

/** Fast lookup: static model id → definition */
const STATIC_MODELS_MAP = new Map<string, CursorModelDef>(
  STATIC_MODELS.map((m) => [m.id, m]),
);

// ---------------------------------------------------------------------------
// Canonical model ID mapping
// Maps canonical IDs (e.g. claude-sonnet-4-5) to CLI model IDs. When Pi
// provides a reasoning/thinking level, the corresponding variant is used.
// ---------------------------------------------------------------------------

type ReasoningLevel = "minimal" | "low" | "medium" | "high" | "xhigh";

interface ModelVariants {
  default: string;
  minimal?: string;
  low?: string;
  medium?: string;
  high?: string;
  xhigh?: string;
}

const MODEL_MAP: Record<string, ModelVariants> = {
  "claude-sonnet-4-5": {
    default: "sonnet-4.5",
    minimal: "sonnet-4.5-thinking",
    low: "sonnet-4.5-thinking",
    medium: "sonnet-4.5-thinking",
    high: "sonnet-4.5-thinking",
    xhigh: "sonnet-4.5-thinking",
  },
  "claude-sonnet-4-6": {
    default: "sonnet-4.6",
    minimal: "sonnet-4.6-thinking",
    low: "sonnet-4.6-thinking",
    medium: "sonnet-4.6-thinking",
    high: "sonnet-4.6-thinking",
    xhigh: "sonnet-4.6-thinking",
  },
  "claude-opus-4-5": {
    default: "opus-4.5",
    minimal: "opus-4.5-thinking",
    low: "opus-4.5-thinking",
    medium: "opus-4.5-thinking",
    high: "opus-4.5-thinking",
    xhigh: "opus-4.5-thinking",
  },
  "claude-opus-4-6": {
    default: "opus-4.6",
    minimal: "opus-4.6-thinking",
    low: "opus-4.6-thinking",
    medium: "opus-4.6-thinking",
    high: "opus-4.6-thinking",
    xhigh: "opus-4.6-thinking",
  },
  "gpt-5.2": {
    default: "gpt-5.2",
    high: "gpt-5.2-high",
    xhigh: "gpt-5.2-high",
  },
  "gpt-5.2-codex": {
    default: "gpt-5.2-codex",
    minimal: "gpt-5.2-codex-low",
    low: "gpt-5.2-codex-low",
    high: "gpt-5.2-codex-high",
    xhigh: "gpt-5.2-codex-xhigh",
  },
  "gpt-5.2-codex-fast": {
    default: "gpt-5.2-codex-fast",
    minimal: "gpt-5.2-codex-low-fast",
    low: "gpt-5.2-codex-low-fast",
    high: "gpt-5.2-codex-high-fast",
    xhigh: "gpt-5.2-codex-xhigh-fast",
  },
  "gpt-5.3-codex": {
    default: "gpt-5.3-codex",
    minimal: "gpt-5.3-codex-low",
    low: "gpt-5.3-codex-low",
    high: "gpt-5.3-codex-high",
    xhigh: "gpt-5.3-codex-xhigh",
  },
  "gpt-5.3-codex-fast": {
    default: "gpt-5.3-codex-fast",
    minimal: "gpt-5.3-codex-low-fast",
    low: "gpt-5.3-codex-low-fast",
    high: "gpt-5.3-codex-high-fast",
    xhigh: "gpt-5.3-codex-xhigh-fast",
  },
  "gpt-5.1": {
    default: "gpt-5.1-high",
  },
  "gpt-5.1-codex-max": {
    default: "gpt-5.1-codex-max",
    high: "gpt-5.1-codex-max-high",
    xhigh: "gpt-5.1-codex-max-high",
  },
  "gemini-3-pro-preview": { default: "gemini-3-pro" },
  "gemini-3-flash-preview": { default: "gemini-3-flash" },
  "grok-code-fast-1": { default: "grok" },
};

const cursorDefaultToCanonical = new Map<string, string>();
const allMappedCursorIds = new Set<string>();
for (const [canonicalId, variants] of Object.entries(MODEL_MAP)) {
  if (variants.default) cursorDefaultToCanonical.set(variants.default, canonicalId);
  for (const cursorId of Object.values(variants)) {
    if (cursorId) allMappedCursorIds.add(cursorId);
  }
}

/**
 * Convert a Cursor CLI model ID to its canonical ID.
 * Returns null for variant-only IDs (e.g. thinking); they are not shown as separate models.
 * Returns the id as-is for unmapped models.
 */
function toCanonicalId(cursorId: string): string | null {
  const canonical = cursorDefaultToCanonical.get(cursorId);
  if (canonical) return canonical;
  if (allMappedCursorIds.has(cursorId)) return null;
  return cursorId;
}

/**
 * Resolve a canonical model ID (and optional reasoning level) to the Cursor CLI model ID.
 * Returns the id as-is for unmapped models.
 */
function toCursorId(canonicalId: string, reasoning?: string): string {
  const family = MODEL_MAP[canonicalId];
  if (!family) return canonicalId;
  const level = reasoning as ReasoningLevel | undefined;
  const variant = level && family[level];
  return variant ?? family.default ?? canonicalId;
}

// ---------------------------------------------------------------------------
// Dynamic model discovery via `agent models`
// ---------------------------------------------------------------------------

/** Timeout (ms) for `agent models` discovery call. */
const DISCOVERY_TIMEOUT_MS = 15_000;

/**
 * Infer the `reasoning` flag for a model that is not in the static list.
 * Models whose id ends with -thinking, -high, -xhigh, -max-high, or -max are
 * treated as reasoning/extended-thinking models.
 */
function inferReasoning(id: string): boolean {
  return /(-thinking|-high|-xhigh|-max-high)$/.test(id);
}

/**
 * Parse the text output of `agent models` into a list of model definitions.
 *
 * Expected format (one model per line after the header, before the tip):
 *   <id> - <name>  [(current[, default] | default)]
 *
 * Example lines:
 *   "auto - Auto"
 *   "opus-4.6-thinking - Claude 4.6 Opus (Thinking)  (default)"
 *   "sonnet-4.6 - Claude 4.6 Sonnet  (current)"
 */
export function parseAgentModelsOutput(output: string): CursorModelDef[] {
  const results: CursorModelDef[] = [];
  // Match lines like: "model-id - Display Name  (optional flags)"
  const lineRe = /^([a-zA-Z0-9][a-zA-Z0-9._-]*)\s+-\s+(.+?)(?:\s+\((?:current|default|current,\s*default)\))?$/;

  for (const line of output.split("\n")) {
    // Some Cursor CLI releases emit trailing zero-width spaces (e.g. grok-4.7-low-fast).
    const trimmed = line.replace(/[\u200B-\u200D\uFEFF]/g, "").trim();
    if (!trimmed || trimmed.startsWith("Available") || trimmed.startsWith("Tip:")) continue;
    const match = lineRe.exec(trimmed);
    if (!match) continue;

    const id = match[1].trim();
    const rawName = match[2].trim();

    // Use static attributes if available, otherwise infer
    const known = STATIC_MODELS_MAP.get(id);
    results.push({
      id,
      name: rawName,
      reasoning: known?.reasoning ?? inferReasoning(id),
      contextWindow: known?.contextWindow ?? 200000,
      maxTokens: known?.maxTokens ?? 32768,
    });
  }
  return results;
}

/**
 * Run `agent models` and return the parsed model list.
 * Rejects if the CLI exits with an error, produces no usable output, or
 * exceeds the discovery timeout.
 */
function runAgentModels(agentPath: string): Promise<CursorModelDef[]> {
  return new Promise((resolve, reject) => {
    const args = ["models"];
    if (process.env["CURSOR_API_KEY"]) {
      args.unshift("--api-key", process.env["CURSOR_API_KEY"]);
    }

    let stdout = "";
    let stderr = "";
    const child = spawn(agentPath, args, {
      stdio: ["ignore", "pipe", "pipe"],
      env: process.env,
    });

    const timeout = setTimeout(() => {
      child.kill("SIGTERM");
      reject(new Error(`agent models timed out after ${DISCOVERY_TIMEOUT_MS}ms`));
    }, DISCOVERY_TIMEOUT_MS);

    child.stdout?.on("data", (chunk: Buffer) => { stdout += chunk.toString(); });
    child.stderr?.on("data", (chunk: Buffer) => { stderr += chunk.toString(); });

    child.on("error", (err) => {
      clearTimeout(timeout);
      reject(err);
    });

    child.on("close", (code) => {
      clearTimeout(timeout);
      if (code !== 0) {
        reject(new Error(`agent models exited with code ${code}: ${stderr.trim()}`));
        return;
      }
      const models = parseAgentModelsOutput(stdout);
      if (models.length === 0) {
        reject(new Error("agent models returned no models"));
        return;
      }
      resolve(models);
    });
  });
}

// ---------------------------------------------------------------------------
// Prompt serialisation
// Serialises the Pi context into a single text prompt for the CLI.
// The prompt is delivered on stdin (not argv): a single Linux argv cannot
// exceed MAX_ARG_STRLEN (131072), and long Pi sessions hit that during
// auto-compaction summarization. Multi-turn history is a prefixed transcript.
// ---------------------------------------------------------------------------

/**
 * Linux rejects a single argv string longer than MAX_ARG_STRLEN (131072 bytes).
 * Long Pi sessions (especially auto-compaction summarization) exceed that when
 * the full transcript is passed as a CLI prompt argument, producing
 * `spawn E2BIG` and "Auto-compaction failed: Summarization failed: spawn E2BIG".
 * Always deliver the print prompt on stdin instead of argv.
 */
export function spawnAgentPrint(
  agentPath: string,
  args: string[],
  prompt: string,
  env: NodeJS.ProcessEnv = process.env,
): ReturnType<typeof spawn> {
  const child = spawn(agentPath, args, {
    stdio: ["pipe", "pipe", "pipe"],
    env,
  });
  // Ignore EPIPE when the child exits before draining stdin.
  child.stdin?.on("error", () => {});
  child.stdin?.end(prompt, "utf8");
  return child;
}

/**
 * Convert a content block (text or image) to a plain string for the CLI prompt.
 * Images are serialised as a textual placeholder because the Cursor Agent CLI
 * (v2026.02.13) does not support image attachments in the `--print` prompt.
 * The placeholder preserves the image's MIME type and byte-size so the model
 * can at least acknowledge that an image was intended.
 */
function contentBlockToText(block: TextContent | import("@mariozechner/pi-ai").ImageContent): string {
  if (block.type === "text") return block.text;
  // ImageContent: { type: "image", data: string (base64), mimeType: string }
  const bytes = Math.round((block.data.length * 3) / 4);
  return `[Image: ${block.mimeType}, ~${bytes} bytes — note: image input is not supported by the Cursor Agent CLI; the visual content cannot be passed through]`;
}

/**
 * Pi 1.x hands providers a TranscriptContext: `context.systemPrompt` is unset
 * and the prompt lives in transcript system messages (`content` plus named
 * `sections`). Older Pi versions set the field directly, so prefer it and
 * replay the system messages only when it is absent. The replay mirrors
 * pi-ai's `getCurrentSystemPrompt`.
 */
type SystemMessageLike = {
  role?: string;
  content?: unknown;
  sections?: Record<string, string | null>;
};

function systemContentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter(
      (block): block is TextContent =>
        typeof block === "object" &&
        block !== null &&
        (block as TextContent).type === "text" &&
        typeof (block as TextContent).text === "string",
    )
    .map((block) => block.text)
    .join("\n");
}

export function resolveSystemPrompt(context: Context): string {
  if (context.systemPrompt) return context.systemPrompt;
  const messages = (context.messages ?? []) as readonly SystemMessageLike[];
  const content: string[] = [];
  const sections = new Map<string, string>();
  for (const message of messages) {
    if (message.role !== "system") continue;
    const text = systemContentText(message.content);
    if (text.length > 0) content.push(text);
    for (const [name, value] of Object.entries(message.sections ?? {})) {
      if (value === null) sections.delete(name);
      else sections.set(name, value);
    }
  }
  return [content.join("\n\n"), ...sections.values()]
    .filter((part) => part.length > 0)
    .join("\n\n");
}

export function serializeContext(context: Context): string {
  const lines: string[] = [];

  const systemPrompt = resolveSystemPrompt(context);
  if (systemPrompt) {
    lines.push(`[System]\n${systemPrompt}\n`);
  }

  for (const msg of context.messages) {
    if (msg.role === "user") {
      const text =
        typeof msg.content === "string"
          ? msg.content
          : msg.content.map(contentBlockToText).join("\n");
      lines.push(`[User]\n${text}`);
    } else if (msg.role === "assistant") {
      const parts: string[] = [];
      for (const c of msg.content) {
        if (c.type === "text" && c.text.trim()) parts.push(c.text);
        else if (c.type === "toolCall") {
          parts.push(`[Tool call: ${c.name}] ${JSON.stringify(c.arguments)}`);
        }
      }
      if (parts.length > 0) {
        lines.push(`[Assistant]\n${parts.join("\n")}`);
      }
    } else if (msg.role === "toolResult") {
      const text = msg.content.map(contentBlockToText).join("\n");
      if (text.trim()) {
        lines.push(`[Tool result: ${msg.toolName}]\n${text}`);
      }
    }
  }

  return lines.join("\n\n");
}

// ---------------------------------------------------------------------------
// NDJSON event types — Cursor CLI stream-json shape
// ---------------------------------------------------------------------------

interface CursorAssistantEvent {
  type: "assistant";
  message: { role: "assistant"; content: Array<{ type: "text"; text: string }> };
  session_id: string;
}

/**
 * Cursor CLI thinking trail (stream-json).
 * Deltas carry `text`; `completed` closes the block (no text).
 */
interface CursorThinkingEvent {
  type: "thinking";
  subtype: "delta" | "completed";
  text?: string;
  session_id: string;
}

/**
 * A single Cursor CLI tool call (the value keyed by tool name).
 * The key is the tool name in camelCase (e.g. "shellToolCall", "readToolCall").
 * args are present on both started and completed; result only on completed.
 */
interface CursorToolCallPayload {
  args: Record<string, unknown>;
  result?: {
    success?: Record<string, unknown>;
    rejected?: { reason?: string };
    error?: { message?: string };
  };
}

interface CursorToolCallEvent {
  type: "tool_call";
  subtype: "started" | "completed";
  call_id?: string;
  /** Payload keyed by tool name (e.g. "shellToolCall"); may include extra metadata keys. */
  tool_call: Record<string, CursorToolCallPayload | unknown>;
}

interface CursorUsage {
  inputTokens?: number;
  outputTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  reasoningTokens?: number;
}

interface CursorResultEvent {
  type: "result";
  subtype: string;
  duration_ms: number;
  usage?: CursorUsage;
}

type CursorStreamEvent =
  | CursorAssistantEvent
  | CursorThinkingEvent
  | CursorToolCallEvent
  | CursorResultEvent
  | { type: string };

function parseLine(line: string): CursorStreamEvent | null {
  const trimmed = line.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed) as CursorStreamEvent;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Tool mapping — Cursor CLI tools → Pi built-in tool names + sanitized args
// (plus hidden `cursor_tool` passthrough for unmapped/inactive tools).
// Cursor already executed the tool — passthrough execute returns the cached result.
// ---------------------------------------------------------------------------

interface PiToolMapping {
  name: string;
  args: (raw: Record<string, unknown>) => Record<string, unknown> | null;
}

function str(v: unknown): string | undefined {
  return typeof v === "string" && v.length > 0 ? v : undefined;
}

function strOrEmpty(v: unknown): string | undefined {
  return typeof v === "string" ? v : undefined;
}

const PI_TOOL_MAP: Record<string, PiToolMapping> = {
  shellToolCall: {
    name: "bash",
    args: (a) => {
      const command = str(a.command);
      return command ? { command } : null;
    },
  },
  readToolCall: {
    name: "read",
    args: (a) => {
      const path = str(a.path) ?? str(a.targetFile) ?? str(a.filePath) ?? str(a.absolutePath);
      if (!path) return null;
      const out: Record<string, unknown> = { path };
      if (typeof a.offset === "number") out.offset = a.offset;
      if (typeof a.limit === "number") out.limit = a.limit;
      return out;
    },
  },
  writeToolCall: {
    name: "write",
    args: (a) => {
      const path = str(a.path) ?? str(a.filePath) ?? str(a.absolutePath);
      const content =
        strOrEmpty(a.content) ??
        strOrEmpty(a.contents) ??
        strOrEmpty(a.fileText) ??
        strOrEmpty(a.newString) ??
        strOrEmpty(a.new_string);
      return path && content !== undefined ? { path, content } : null;
    },
  },
  editToolCall: {
    name: "edit",
    args: (a) => {
      const path = str(a.path) ?? str(a.filePath) ?? str(a.absolutePath);
      if (!path) return null;
      if (Array.isArray(a.edits)) return { path, edits: a.edits };
      const oldText = strOrEmpty(a.oldText) ?? strOrEmpty(a.old_string) ?? strOrEmpty(a.oldString);
      const newText = strOrEmpty(a.newText) ?? strOrEmpty(a.new_string) ?? strOrEmpty(a.newString);
      if (oldText === undefined || newText === undefined) return null;
      return { path, edits: [{ oldText, newText }] };
    },
  },
  grepToolCall: {
    name: "grep",
    args: (a) => {
      const pattern = str(a.pattern) ?? str(a.query) ?? str(a.regex);
      if (!pattern) return null;
      const out: Record<string, unknown> = { pattern };
      const path = str(a.path) ?? str(a.dir) ?? str(a.directory);
      if (path) out.path = path;
      if (str(a.glob)) out.glob = a.glob;
      if (typeof a.caseInsensitive === "boolean") out.ignoreCase = a.caseInsensitive;
      if (typeof a.ignoreCase === "boolean") out.ignoreCase = a.ignoreCase;
      return out;
    },
  },
  globToolCall: {
    name: "find",
    args: (a) => {
      const pattern = str(a.globPattern) ?? str(a.pattern) ?? str(a.glob);
      if (!pattern) return null;
      const out: Record<string, unknown> = { pattern };
      const path = str(a.path) ?? str(a.targetDirectory) ?? str(a.dir);
      if (path) out.path = path;
      return out;
    },
  },
  findToolCall: {
    name: "find",
    args: (a) => {
      const pattern = str(a.pattern) ?? str(a.globPattern) ?? str(a.glob);
      if (!pattern) return null;
      const out: Record<string, unknown> = { pattern };
      const path = str(a.path) ?? str(a.targetDirectory) ?? str(a.dir);
      if (path) out.path = path;
      return out;
    },
  },
  lsToolCall: {
    name: "ls",
    args: (a) => {
      const out: Record<string, unknown> = {};
      const path = str(a.path) ?? str(a.dir) ?? str(a.directory) ?? str(a.targetDirectory);
      if (path) out.path = path;
      if (typeof a.limit === "number") out.limit = a.limit;
      return out;
    },
  },
};

const FALLBACK_TOOL_LABEL: Record<string, string> = {
  shellToolCall: "bash",
  readToolCall: "read",
  editToolCall: "edit",
  writeToolCall: "write",
  deleteToolCall: "delete",
  grepToolCall: "grep",
  globToolCall: "find",
  lsToolCall: "ls",
  todoToolCall: "todo",
  updateTodosToolCall: "todo",
  findToolCall: "find",
  webFetchToolCall: "web_fetch",
  webSearchToolCall: "web_search",
  mcpToolCall: "mcp",
};

const TOOL_CALL_METADATA_KEYS = new Set([
  "description",
  "hookAdditionalContexts",
  "toolCallId",
  "startedAtMs",
  "completedAtMs",
]);

function cliToolKey(toolCall: Record<string, unknown>): string | undefined {
  const keys = Object.keys(toolCall);
  const known = keys.find(
    (k) => k in PI_TOOL_MAP || k in FALLBACK_TOOL_LABEL || k.endsWith("ToolCall"),
  );
  if (known) return known;
  return keys.find((k) => {
    if (TOOL_CALL_METADATA_KEYS.has(k)) return false;
    const v = toolCall[k];
    return v !== null && typeof v === "object" && !Array.isArray(v);
  });
}

/**
 * Normalize a Cursor CLI tool call ID into an <= 80-char Pi toolCall ID.
 * When truncation is required, append a deterministic SHA-256 suffix so long
 * IDs sharing a prefix (e.g. `call-UUID-N\nfc_UUID_0` vs `_1`) never collide.
 */
export function normalizeToolCallId(raw: string | undefined, fallbackIndex: number): string {
  if (!raw) return `cursor-tool-${fallbackIndex}`;
  const cleaned = raw.replace(/\s+/g, "-");
  if (cleaned.length === 0) return `cursor-tool-${fallbackIndex}`;
  if (cleaned.length <= 80) return cleaned;
  const hash = createHash("sha256").update(raw).digest("hex").slice(0, 12);
  return `${cleaned.slice(0, 67)}-${hash}`;
}

export function formatCursorToolResult(payload: CursorToolCallPayload): CursorPendingResult {
  const result = payload.result;
  if (!result) {
    return { content: [{ type: "text", text: "(no result)" }], details: {}, isError: false };
  }
  if (result.rejected) {
    return {
      content: [{ type: "text", text: result.rejected.reason ?? "Rejected" }],
      details: {},
      isError: true,
    };
  }
  if (result.error) {
    return {
      content: [{ type: "text", text: result.error.message ?? "Error" }],
      details: {},
      isError: true,
    };
  }
  const success = result.success;
  if (success && typeof success === "object") {
    const s = success as Record<string, unknown>;
    const details: Record<string, unknown> = {};
    const diff = str(s.diff) ?? str(s.patch) ?? str(s.unifiedDiff);
    if (diff) details.diff = diff;

    // Shell-like
    if ("stdout" in s || "stderr" in s || "exitCode" in s || "interleavedOutput" in s) {
      const exitCode = typeof s.exitCode === "number" ? s.exitCode : 0;
      details.exitCode = exitCode;
      const out =
        str(s.interleavedOutput) ??
        [str(s.stdout) ?? "", str(s.stderr) ?? ""].filter(Boolean).join("\n");
      const text = out || `(exit ${exitCode})`;
      return { content: [{ type: "text", text }], details, exitCode, isError: exitCode !== 0 };
    }
    // Read / generic content
    if (typeof s.content === "string") {
      return { content: [{ type: "text", text: s.content }], details, isError: false };
    }
    if (typeof s.contents === "string") {
      return { content: [{ type: "text", text: s.contents }], details, isError: false };
    }
    if (Array.isArray(s.lines)) {
      return {
        content: [{ type: "text", text: s.lines.map(String).join("\n") }],
        details,
        isError: false,
      };
    }
    try {
      return {
        content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
        details,
        isError: false,
      };
    } catch {
      return { content: [{ type: "text", text: String(result) }], details, isError: false };
    }
  }
  try {
    return {
      content: [{ type: "text", text: JSON.stringify(result, null, 2) }],
      details: {},
      isError: false,
    };
  } catch {
    return { content: [{ type: "text", text: String(result) }], details: {}, isError: false };
  }
}

function consumeCursorResult(toolCallId: string) {
  const cached = cursorPendingResults.get(toolCallId) ?? {
    content: [{ type: "text", text: "(Cursor CLI result missing)" }],
    details: {},
    isError: true,
  };
  cursorOwnedToolCalls.delete(toolCallId);
  cursorPendingResults.delete(toolCallId);
  lastTurnCursorCallIds.delete(toolCallId);
  // Return isError + terminate directly rather than throwing: throwing drops
  // terminate in Pi's agent loop and triggers a duplicate Cursor invocation.
  return {
    content: cached.content,
    details: cached.details,
    ...(cached.exitCode !== undefined ? { exitCode: cached.exitCode } : {}),
    isError: cached.isError,
    terminate: !cursorExpectFollowUp,
  };
}

interface PiRuntimeSettingsLike {
  shellPath?: string;
  shellCommandPrefix?: string;
  images?: { autoResize?: boolean };
}

/**
 * Override built-in tools so Cursor-owned call ids return the CLI result, and
 * register a hidden `cursor_tool` passthrough for unmapped or inactive tools.
 * Non-Cursor calls delegate to the real built-in tool with user settings.
 */
function registerCursorToolPassthroughs(pi: ExtensionAPI): void {
  const getSettings = (pi as { getSettings?: () => PiRuntimeSettingsLike }).getSettings;
  const factories = [
    createBashToolDefinition,
    createReadToolDefinition,
    createWriteToolDefinition,
    createEditToolDefinition,
    createGrepToolDefinition,
    createFindToolDefinition,
    createLsToolDefinition,
  ] as const;

  for (const create of factories) {
    const probe = create(process.cwd());
    const wrapped = {
      ...probe,
      ...(DEFAULT_INACTIVE_BUILTIN_TOOLS.has(probe.name) ? { defaultActive: false } : {}),
      async execute(
        toolCallId: string,
        params: unknown,
        signal: AbortSignal | undefined,
        onUpdate: unknown,
        ctx: { cwd: string },
      ) {
        if (cursorOwnedToolCalls.has(toolCallId)) {
          return consumeCursorResult(toolCallId);
        }
        const settings = typeof getSettings === "function" ? getSettings() : undefined;
        let tool: typeof probe;
        if (probe.name === "bash") {
          const opts: { commandPrefix?: string; shellPath?: string } = {};
          if (settings?.shellCommandPrefix !== undefined) {
            opts.commandPrefix = settings.shellCommandPrefix;
          }
          if (settings?.shellPath !== undefined) {
            opts.shellPath = settings.shellPath;
          }
          tool = (createBashToolDefinition as (cwd: string, options?: typeof opts) => typeof probe)(
            ctx.cwd,
            Object.keys(opts).length > 0 ? opts : undefined,
          );
        } else if (probe.name === "read") {
          const opts: { autoResizeImages?: boolean } = {};
          if (settings?.images?.autoResize !== undefined) {
            opts.autoResizeImages = settings.images.autoResize;
          }
          tool = (createReadToolDefinition as (cwd: string, options?: typeof opts) => typeof probe)(
            ctx.cwd,
            Object.keys(opts).length > 0 ? opts : undefined,
          );
        } else {
          tool = create(ctx.cwd);
        }
        return tool.execute(
          toolCallId,
          params as never,
          signal,
          onUpdate as never,
          ctx as never,
        );
      },
    };
    pi.registerTool(wrapped as never);
  }

  // Hidden generic passthrough so unmapped Cursor CLI tools (web search/fetch,
  // MCP, delete, todo, askQuestion, etc.) and inactive built-ins (`grep`/`find`/`ls`)
  // emit real tool_call timeline rows instead of polluting assistant text.
  pi.registerTool({
    name: CURSOR_FALLBACK_TOOL_NAME,
    label: "Cursor tool",
    description: "Internal passthrough for Cursor CLI tool calls.",
    parameters: {
      type: "object",
      properties: {
        tool: { type: "string" },
        input: {},
      },
      required: ["tool"],
      additionalProperties: true,
    },
    prepareLoadout: () => ({ hiddenDeclarations: [CURSOR_FALLBACK_TOOL_NAME] }),
    async execute(toolCallId: string) {
      if (cursorOwnedToolCalls.has(toolCallId)) {
        return consumeCursorResult(toolCallId);
      }
      return {
        content: [
          {
            type: "text",
            text: `${CURSOR_FALLBACK_TOOL_NAME} is reserved for Cursor CLI passthrough calls.`,
          },
        ],
        details: {},
        isError: true,
      };
    },
  } as never);
}

/** Emit a buffered post-tool answer without spawning Cursor again. */
function streamCursorFollowUp(
  model: Model<Api>,
  follow: CursorFollowUp,
  options?: SimpleStreamOptions,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();

  (async () => {
    const startTime = Date.now();
    const output: AssistantMessage & { duration?: number; ttft?: number } = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    };

    stream.push({ type: "start", partial: output });

    if (options?.signal?.aborted) {
      output.stopReason = "aborted";
      output.duration = Date.now() - startTime;
      stream.push({ type: "error", reason: "aborted", error: output });
      stream.end();
      return;
    }

    if (follow.thinking.trim()) {
      output.content.push({ type: "thinking", thinking: "" });
      const idx = output.content.length - 1;
      stream.push({ type: "thinking_start", contentIndex: idx, partial: output });
      const block = output.content[idx] as ThinkingContent;
      block.thinking = follow.thinking;
      stream.push({
        type: "thinking_delta",
        contentIndex: idx,
        delta: follow.thinking,
        partial: output,
      });
      stream.push({
        type: "thinking_end",
        contentIndex: idx,
        content: follow.thinking,
        partial: output,
      });
    }

    if (follow.text.trim()) {
      output.content.push({ type: "text", text: "" });
      const idx = output.content.length - 1;
      stream.push({ type: "text_start", contentIndex: idx, partial: output });
      const block = output.content[idx] as TextContent;
      block.text = follow.text;
      stream.push({
        type: "text_delta",
        contentIndex: idx,
        delta: follow.text,
        partial: output,
      });
      stream.push({
        type: "text_end",
        contentIndex: idx,
        content: follow.text,
        partial: output,
      });
    }

    output.duration = Date.now() - startTime;
    output.ttft = 0;
    stream.push({ type: "done", reason: "stop", message: output });
    stream.end();
  })();

  return stream;
}

// ---------------------------------------------------------------------------
// streamSimple — the custom backend for the cursor provider
// ---------------------------------------------------------------------------

function streamCursorCli(
  model: Model<Api>,
  context: Context,
  options?: SimpleStreamOptions,
): AssistantMessageEventStream {
  // Second agent-loop turn: deliver buffered post-tool answer in order.
  if (pendingCursorFollowUp && isToolFollowUpTurn(context)) {
    const follow = pendingCursorFollowUp;
    pendingCursorFollowUp = null;
    cursorExpectFollowUp = false;
    return streamCursorFollowUp(model, follow, options);
  }
  // Stale buffer or unconsumed tool IDs from an earlier/aborted turn.
  pendingCursorFollowUp = null;
  cursorExpectFollowUp = false;
  clearLastTurnCursorCallIds();

  const stream = createAssistantMessageEventStream();
  const activeToolNames = resolveActiveToolNames(context);
  const turnCallIds: string[] = [];

  (async () => {
    const startTime = Date.now();
    let firstTokenTime: number | undefined;

    const output: AssistantMessage & { duration?: number; ttft?: number } = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    };

    const setTiming = () => {
      output.duration = Date.now() - startTime;
      output.ttft = firstTokenTime != null ? firstTokenTime - startTime : undefined;
    };

    const cleanupTurnIds = () => {
      clearCursorCallIds(turnCallIds);
      for (const id of turnCallIds) lastTurnCursorCallIds.delete(id);
    };

    try {
      const agentPath =
        process.env["CURSOR_AGENT_PATH"] ??
        process.env["AGENT_PATH"] ??
        "agent";

      const workspacePath = process.cwd();
      const prompt = serializeContext(context);
      const reasoningLevel = (options as { reasoning?: string })?.reasoning;
      const cliModelId = toCursorId(model.id, reasoningLevel);

      // Prompt stays off argv — see spawnAgentPrint / Linux MAX_ARG_STRLEN.
      const args = [
        "--print",
        "--output-format", "stream-json",
        "--model", cliModelId,
        "--trust",
        "--workspace", workspacePath,
      ];

      if (process.env["CURSOR_API_KEY"]) {
        args.unshift("--api-key", process.env["CURSOR_API_KEY"]);
      }

      stream.push({ type: "start", partial: output });

      const child = spawnAgentPrint(agentPath, args, prompt);

      const onAbort = () => {
        child.kill("SIGTERM");
      };
      options?.signal?.addEventListener("abort", onAbort, { once: true });

      const stderrChunks: string[] = [];
      child.stderr?.on("data", (chunk: Buffer) => {
        stderrChunks.push(chunk.toString());
      });

      let textBlockOpen = false;
      let thinkingBlockOpen = false;
      let accumulatedText = "";
      let accumulatedThinking = "";
      let toolSeq = 0;
      /** Once Cursor starts tools, later thinking/text go to the follow-up message. */
      let toolsStarted = false;
      let bufferedFollowThinking = "";
      let needsFollowThinkingBreak = false;
      let bufferedFollowText = "";
      /** call_id → contentIndex for open native/fallback toolCall blocks */
      const openToolCalls = new Map<string, number>();
      /** Fallback queue when Cursor omits call_id / args.toolCallId. */
      const pendingIdsByKey = new Map<string, string[]>();

      const closeTextBlock = () => {
        if (!textBlockOpen) return;
        const idx = output.content.length - 1;
        const block = output.content[idx] as TextContent;
        stream.push({ type: "text_end", contentIndex: idx, content: block.text, partial: output });
        textBlockOpen = false;
      };

      const closeThinkingBlock = () => {
        if (!thinkingBlockOpen) return;
        const idx = output.content.length - 1;
        const block = output.content[idx] as ThinkingContent;
        stream.push({
          type: "thinking_end",
          contentIndex: idx,
          content: block.thinking,
          partial: output,
        });
        thinkingBlockOpen = false;
      };

      const ensureTextBlock = () => {
        if (textBlockOpen) return;
        closeThinkingBlock();
        output.content.push({ type: "text", text: "" });
        const idx = output.content.length - 1;
        stream.push({ type: "text_start", contentIndex: idx, partial: output });
        textBlockOpen = true;
      };

      const ensureThinkingBlock = () => {
        if (thinkingBlockOpen) return;
        closeTextBlock();
        output.content.push({ type: "thinking", thinking: "" });
        const idx = output.content.length - 1;
        stream.push({ type: "thinking_start", contentIndex: idx, partial: output });
        thinkingBlockOpen = true;
      };

      const rl = createInterface({ input: child.stdout!, crlfDelay: Infinity });

      rl.on("line", (line: string) => {
        const event = parseLine(line);
        if (!event) return;

        // Forward CLI thinking trail → Pi thinking_* events (was previously dropped).
        if (event.type === "thinking") {
          const te = event as CursorThinkingEvent;
          if (te.subtype === "delta") {
            const delta = te.text ?? "";
            if (!delta) return;
            if (firstTokenTime === undefined) firstTokenTime = Date.now();
            if (toolsStarted) {
              if (needsFollowThinkingBreak && bufferedFollowThinking) {
                bufferedFollowThinking = appendSegment(bufferedFollowThinking, delta);
              } else {
                bufferedFollowThinking += delta;
              }
              needsFollowThinkingBreak = false;
              accumulatedThinking += delta;
              return;
            }
            ensureThinkingBlock();
            const idx = output.content.length - 1;
            const thinkingBlock = output.content[idx] as ThinkingContent;
            thinkingBlock.thinking += delta;
            accumulatedThinking += delta;
            stream.push({
              type: "thinking_delta",
              contentIndex: idx,
              delta,
              partial: output,
            });
            return;
          }
          if (te.subtype === "completed") {
            if (toolsStarted) {
              if (bufferedFollowThinking) needsFollowThinkingBreak = true;
            } else {
              closeThinkingBlock();
            }
            return;
          }
          return;
        }

        if (event.type === "assistant") {
          const ae = event as CursorAssistantEvent;
          for (const block of ae.message.content) {
            if (block.type !== "text") continue;
            if (!block.text.trim()) continue;

            if (firstTokenTime === undefined) firstTokenTime = Date.now();
            if (toolsStarted) {
              bufferedFollowText = appendSegment(bufferedFollowText, block.text);
              accumulatedText = appendSegment(accumulatedText, block.text);
              if (bufferedFollowThinking) needsFollowThinkingBreak = true;
              continue;
            }
            ensureTextBlock();

            const idx = output.content.length - 1;
            const textBlock = output.content[idx] as TextContent;
            const addition =
              textBlock.text.length > 0 && !/\s$/.test(textBlock.text) && !/^\s/.test(block.text)
                ? `\n\n${block.text}`
                : block.text;
            textBlock.text += addition;
            accumulatedText = appendSegment(accumulatedText, block.text);
            stream.push({ type: "text_delta", contentIndex: idx, delta: addition, partial: output });
          }
          return;
        }

        if (event.type === "result") {
          const re = event as CursorResultEvent;
          const u = re.usage;
          if (u && typeof u === "object") {
            const input = typeof u.inputTokens === "number" ? u.inputTokens : 0;
            const outputTokens = typeof u.outputTokens === "number" ? u.outputTokens : 0;
            const cacheRead = typeof u.cacheReadTokens === "number" ? u.cacheReadTokens : 0;
            const cacheWrite = typeof u.cacheWriteTokens === "number" ? u.cacheWriteTokens : 0;
            output.usage.input = input;
            output.usage.output = outputTokens;
            output.usage.cacheRead = cacheRead;
            output.usage.cacheWrite = cacheWrite;
            output.usage.totalTokens = input + outputTokens + cacheRead + cacheWrite;
          }
          return;
        }

        // Native Pi tool cards when mapped and active; hidden `cursor_tool` passthrough
        // otherwise — never emit text markers into assistant_message.
        if (event.type === "tool_call") {
          const tce = event as CursorToolCallEvent;
          const cliKey = cliToolKey(tce.tool_call as Record<string, unknown>);
          if (!cliKey) return;
          const rawPayload = tce.tool_call[cliKey];
          if (!rawPayload || typeof rawPayload !== "object") return;
          const payload = rawPayload as CursorToolCallPayload;
          const rawId = tce.call_id ?? str(payload.args?.toolCallId);

          if (tce.subtype === "started") {
            const callId = rawId
              ? normalizeToolCallId(rawId, 0)
              : `cursor-tool-${++toolSeq}`;
            if (firstTokenTime === undefined) firstTokenTime = Date.now();
            if (!toolsStarted) {
              closeTextBlock();
              closeThinkingBlock();
              toolsStarted = true;
            }
            const mapping = PI_TOOL_MAP[cliKey];
            const piArgs = mapping?.args(payload.args ?? {});
            const useNative =
              mapping !== undefined &&
              piArgs !== null &&
              piArgs !== undefined &&
              (activeToolNames.size === 0 || activeToolNames.has(mapping.name));
            const fallbackLabel = FALLBACK_TOOL_LABEL[cliKey] ?? cliKey.replace(/ToolCall$/, "");
            const toolCall: ToolCall = useNative
              ? {
                  type: "toolCall",
                  id: callId,
                  name: mapping.name,
                  arguments: piArgs as ToolCall["arguments"],
                }
              : {
                  type: "toolCall",
                  id: callId,
                  name: CURSOR_FALLBACK_TOOL_NAME,
                  arguments: {
                    tool: fallbackLabel,
                    input: payload.args ?? {},
                  } as ToolCall["arguments"],
                };
            output.content.push(toolCall);
            const idx = output.content.length - 1;
            openToolCalls.set(callId, idx);
            cursorOwnedToolCalls.add(callId);
            turnCallIds.push(callId);
            lastTurnCursorCallIds.add(callId);
            const queue = pendingIdsByKey.get(cliKey) ?? [];
            queue.push(callId);
            pendingIdsByKey.set(cliKey, queue);
            stream.push({ type: "toolcall_start", contentIndex: idx, partial: output });
            stream.push({
              type: "toolcall_end",
              contentIndex: idx,
              toolCall,
              partial: output,
            });
            return;
          }

          if (tce.subtype === "completed") {
            let callId: string | undefined;
            const queue = pendingIdsByKey.get(cliKey);
            if (rawId) {
              callId = normalizeToolCallId(rawId, 0);
              if (queue) {
                const pos = queue.indexOf(callId);
                if (pos !== -1) queue.splice(pos, 1);
              }
            } else if (queue && queue.length > 0) {
              callId = queue.shift();
            }
            if (!callId) return;
            const formatted = formatCursorToolResult(payload);
            if (openToolCalls.has(callId) || cursorOwnedToolCalls.has(callId)) {
              cursorOwnedToolCalls.add(callId);
              cursorPendingResults.set(callId, formatted);
              openToolCalls.delete(callId);
            }
          }
        }
      });

      await new Promise<void>((resolve) => {
        child.on("close", (code) => {
          options?.signal?.removeEventListener("abort", onAbort);

          closeThinkingBlock();
          closeTextBlock();

          if (options?.signal?.aborted) {
            pendingCursorFollowUp = null;
            cursorExpectFollowUp = false;
            cleanupTurnIds();
            output.stopReason = "aborted";
            setTiming();
            stream.push({ type: "error", reason: "aborted", error: output });
            stream.end();
            resolve();
            return;
          }

          const hasTools = output.content.some((c) => c.type === "toolCall");
          if (code !== 0 && !accumulatedText && !accumulatedThinking && !hasTools) {
            pendingCursorFollowUp = null;
            cursorExpectFollowUp = false;
            cleanupTurnIds();
            const stderr = stderrChunks.join("").trim();
            output.stopReason = "error";
            output.errorMessage = stderr || `Cursor CLI exited with code ${code}`;
            setTiming();
            stream.push({ type: "error", reason: "error", error: output });
            stream.end();
            resolve();
            return;
          }

          const followThinking = bufferedFollowThinking.trim();
          const followText = bufferedFollowText.trim();
          if (hasTools && (followThinking || followText)) {
            pendingCursorFollowUp = { thinking: followThinking, text: followText };
            cursorExpectFollowUp = true;
          } else {
            pendingCursorFollowUp = null;
            cursorExpectFollowUp = false;
          }

          const reason = hasTools ? "toolUse" : "stop";
          output.stopReason = reason;
          setTiming();
          stream.push({ type: "done", reason, message: output });
          stream.end();
          resolve();
        });

        child.on("error", (err) => {
          options?.signal?.removeEventListener("abort", onAbort);
          pendingCursorFollowUp = null;
          cursorExpectFollowUp = false;
          cleanupTurnIds();
          output.stopReason = "error";
          output.errorMessage = err.message;
          setTiming();
          stream.push({ type: "error", reason: "error", error: output });
          stream.end();
          resolve();
        });
      });
    } catch (error) {
      pendingCursorFollowUp = null;
      cursorExpectFollowUp = false;
      cleanupTurnIds();
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      output.errorMessage = error instanceof Error ? error.message : String(error);
      setTiming();
      stream.push({ type: "error", reason: output.stopReason, error: output });
      stream.end();
    }
  })();

  return stream;
}

// ---------------------------------------------------------------------------
// Auth helpers
// ---------------------------------------------------------------------------

/**
 * Spawn `agent login` in an interactive child process so the user can
 * authenticate with Cursor from within a Pi session.
 * Returns a promise that resolves when login completes (exit 0) and rejects
 * on non-zero exit or spawn error.
 */
function runAgentLogin(agentPath: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const args: string[] = ["login"];
    // Suppress browser-open so login is purely CLI-driven (prints URL/code)
    const env = { ...process.env, NO_OPEN_BROWSER: "1" };

    const child = spawn(agentPath, args, {
      stdio: "inherit",
      env,
    });

    child.on("error", (err) => reject(err));
    child.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`agent login exited with code ${code}`));
    });
  });
}

/**
 * Run `agent status` and return the trimmed output (e.g. "✓ Logged in as …").
 */
function runAgentStatus(agentPath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    let out = "";
    const child = spawn(agentPath, ["status"], {
      stdio: ["ignore", "pipe", "pipe"],
      env: process.env,
    });
    child.stdout?.on("data", (c: Buffer) => { out += c.toString(); });
    child.stderr?.on("data", (c: Buffer) => { out += c.toString(); });
    child.on("error", (err) => reject(err));
    child.on("close", () => resolve(out.trim()));
  });
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

/**
 * Build a ProviderModelConfig array from a list of CursorModelDef entries.
 * Uses canonical IDs where a mapping exists and omits variant-only entries.
 */
function toProviderModels(defs: CursorModelDef[]) {
  const seen = new Set<string>();
  return defs.flatMap((m) => {
    const canonicalId = toCanonicalId(m.id);
    if (canonicalId === null) return []; // variant-only; hide
    const id = canonicalId !== m.id ? canonicalId : m.id;
    if (seen.has(id)) return [];
    seen.add(id);
    return [
      {
        id,
        name: `${m.name} (Cursor)`,
        reasoning: m.reasoning,
        input: ["text"] as ("text" | "image")[],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: m.contextWindow,
        maxTokens: m.maxTokens,
      },
    ];
  });
}

// ---------------------------------------------------------------------------
// Model catalog cache (non-blocking startup)
// ---------------------------------------------------------------------------

/**
 * Cursor's `agent models` commonly takes ~2–3s. Awaiting it inside the
 * extension factory blocks Pi startup for every session. Instead we register
 * immediately from a disk cache (falling back to STATIC_MODELS) and refresh
 * the catalog from `session_start` when the cache is stale.
 *
 * Override path with CURSOR_MODELS_CACHE. Default TTL is 24h.
 */
const CACHE_PATH =
  process.env["CURSOR_MODELS_CACHE"] ??
  join(homedir(), ".pi", "agent", "cursor-models-cache.json");
const CACHE_TTL_MS = 24 * 60 * 60 * 1000;

interface ModelsCache {
  at: number;
  models: CursorModelDef[];
}

function loadModelsCache(): CursorModelDef[] | null {
  try {
    const parsed = JSON.parse(readFileSync(CACHE_PATH, "utf-8")) as ModelsCache;
    if (Array.isArray(parsed?.models) && parsed.models.length > 0) return parsed.models;
  } catch {
    // no cache yet
  }
  return null;
}

function saveModelsCache(models: CursorModelDef[]): void {
  try {
    mkdirSync(dirname(CACHE_PATH), { recursive: true });
    const tmpPath = `${CACHE_PATH}.${process.pid}.tmp`;
    writeFileSync(
      tmpPath,
      JSON.stringify({ at: Date.now(), models } satisfies ModelsCache),
    );
    renameSync(tmpPath, CACHE_PATH);
  } catch {
    // cache write is best-effort
  }
}

function cacheIsFresh(): boolean {
  try {
    const parsed = JSON.parse(readFileSync(CACHE_PATH, "utf-8")) as ModelsCache;
    return typeof parsed?.at === "number" && Date.now() - parsed.at < CACHE_TTL_MS;
  } catch {
    return false;
  }
}

/** Refresh cache from `agent models`. Safe to call without awaiting at session start. */
async function refreshModelsCache(agentPath: string): Promise<CursorModelDef[] | null> {
  try {
    const defs = await runAgentModels(agentPath);
    saveModelsCache(defs);
    return defs;
  } catch {
    return null;
  }
}

function registerCursorProvider(pi: ExtensionAPI, modelDefs: CursorModelDef[]): void {
  pi.registerProvider("cursor", {
    baseUrl: "cli://cursor-agent",
    apiKey: "CURSOR_API_KEY",
    api: "cursor-cli" as Api,
    models: toProviderModels(modelDefs),
    streamSimple: streamCursorCli,
  });
}

export default function (pi: ExtensionAPI) {
  const agentPath =
    process.env["CURSOR_AGENT_PATH"] ??
    process.env["AGENT_PATH"] ??
    "agent";

  // Non-blocking startup: register from cache (or static list) immediately.
  // Background discovery is deferred to session_start so factory-only
  // invocations (e.g. --list-models) do not spawn `agent models`.
  registerCursorProvider(pi, loadModelsCache() ?? STATIC_MODELS);

  registerCursorToolPassthroughs(pi);

  pi.on("session_start", () => {
    if (!cacheIsFresh()) {
      void (async () => {
        const defs = await refreshModelsCache(agentPath);
        if (defs) registerCursorProvider(pi, defs);
      })();
    }
  });

  // ---------------------------------------------------------------------------
  // Slash commands for Cursor auth management
  // ---------------------------------------------------------------------------

  pi.registerCommand("cursor-models-refresh", {
    description: "Refresh cached Cursor model catalog (run `agent models`)",
    handler: async (_args, ctx) => {
      const defs = await refreshModelsCache(agentPath);
      if (defs) {
        registerCursorProvider(pi, defs);
        ctx.ui.notify(
          `Cursor model catalog refreshed (${defs.length} models).`,
          "info",
        );
      } else {
        ctx.ui.notify(
          "Failed to refresh Cursor model catalog (agent models error); keeping cached list.",
          "error",
        );
      }
    },
  });

  pi.registerCommand("cursor-login", {
    description: "Log in to Cursor (runs `agent login`)",
    handler: async (_args, ctx) => {
      ctx.ui.notify("Starting Cursor login (NO_OPEN_BROWSER=1 — copy the URL from the output)…", "info");
      try {
        await runAgentLogin(agentPath);
        ctx.ui.notify("Cursor login successful.", "info");
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        ctx.ui.notify(`Cursor login failed: ${msg}`, "error");
      }
    },
  });

  pi.registerCommand("cursor-status", {
    description: "Show Cursor authentication status (runs `agent status`)",
    handler: async (_args, ctx) => {
      try {
        const status = await runAgentStatus(agentPath);
        ctx.ui.notify(status || "No output from `agent status`.", "info");
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        ctx.ui.notify(`Could not get Cursor status: ${msg}`, "error");
      }
    },
  });

  pi.registerCommand("cursor-logout", {
    description: "Log out of Cursor (runs `agent logout`)",
    handler: async (_args, ctx) => {
      try {
        await new Promise<void>((resolve, reject) => {
          const child = spawn(agentPath, ["logout"], {
            stdio: "inherit",
            env: process.env,
          });
          child.on("error", reject);
          child.on("close", (code) => {
            if (code === 0) resolve();
            else reject(new Error(`agent logout exited with code ${code}`));
          });
        });
        ctx.ui.notify("Logged out of Cursor.", "info");
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        ctx.ui.notify(`Cursor logout failed: ${msg}`, "error");
      }
    },
  });
}
