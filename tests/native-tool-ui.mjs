#!/usr/bin/env node
/**
 * Regression suite for native Pi thinking/tool cards, hidden cursor_tool
 * passthrough, collision-free call IDs, stopReason/usage, multi-block joining,
 * abort/error cleanup, and non-Cursor built-in tool preservation.
 */
import { registerHooks } from "node:module";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const major = Number(process.versions.node.split(".")[0]);
const minor = Number(process.versions.node.split(".")[1] ?? 0);
if (major < 23 || (major === 23 && minor < 6)) {
  console.log(`SKIP: native-tool-ui test needs Node >= 23.6 (got ${process.versions.node})`);
  process.exit(0);
}

const fakePiAiUrl = "data:text/javascript," + encodeURIComponent(`
export function createAssistantMessageEventStream() {
  const queue = [];
  const waiters = [];
  let done = false;
  return {
    push(event) {
      if (waiters.length > 0) waiters.shift()({ value: event, done: false });
      else queue.push(event);
    },
    end() {
      done = true;
      while (waiters.length > 0) waiters.shift()({ value: undefined, done: true });
    },
    async *[Symbol.asyncIterator]() {
      while (true) {
        if (queue.length > 0) yield queue.shift();
        else if (done) return;
        else {
          const item = await new Promise((resolve) => waiters.push(resolve));
          if (item.done) return;
          yield item.value;
        }
      }
    },
  };
}
`);

const fakePiCodingAgentUrl = "data:text/javascript," + encodeURIComponent(`
globalThis.__piToolFallbackCalls = [];
function makeDef(name) {
  return (cwd, options) => ({
    name,
    label: name,
    description: name + " desc",
    parameters: { type: "object", properties: {} },
    outputSchema: { type: "object", properties: { from: { type: "string" } } },
    renderShell: "default",
    renderCall: () => name + "-call",
    renderResult: () => name + "-result",
    prepareArguments: (a) => a,
    annotations: { readOnlyHint: name === "read" || name === "grep" || name === "find" || name === "ls" },
    async execute(toolCallId, params) {
      globalThis.__piToolFallbackCalls.push({ name, toolCallId, cwd, options, params });
      return { content: [{ type: "text", text: "native:" + name }], details: { from: "native" } };
    },
  });
}
export const createBashToolDefinition = makeDef("bash");
export const createReadToolDefinition = makeDef("read");
export const createWriteToolDefinition = makeDef("write");
export const createEditToolDefinition = makeDef("edit");
export const createGrepToolDefinition = makeDef("grep");
export const createFindToolDefinition = makeDef("find");
export const createLsToolDefinition = makeDef("ls");
`);

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "@mariozechner/pi-ai") return { url: fakePiAiUrl, shortCircuit: true };
    if (specifier === "@mariozechner/pi-coding-agent") {
      return { url: fakePiCodingAgentUrl, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const mod = await import("../index.ts");
const {
  default: init,
  formatCursorToolResult,
  normalizeToolCallId,
  parseAgentModelsOutput,
  resolveActiveToolNames,
} = mod;

function fail(msg) {
  console.error(`FAIL: ${msg}`);
  process.exit(1);
}
function assert(cond, msg) {
  if (!cond) fail(msg);
}
function equal(actual, expected, msg) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    fail(`${msg}\n  expected: ${JSON.stringify(expected)}\n  actual:   ${JSON.stringify(actual)}`);
  }
}
function pass(msg) {
  console.log(`PASS: ${msg}`);
}

const registeredTools = new Map();
let providerConfig = null;
const settings = {
  shellPath: "/bin/zsh",
  shellCommandPrefix: "export TEST=1",
  images: { autoResize: false },
};
init({
  registerProvider(_name, cfg) {
    providerConfig = cfg;
  },
  registerTool(tool) {
    registeredTools.set(tool.name, tool);
  },
  registerCommand() {},
  on() {},
  getSettings() {
    return settings;
  },
});

assert(providerConfig !== null, "provider must be registered");
assert(
  providerConfig.models.find((m) => m.id === "auto")?.reasoning === true,
  "auto model must have reasoning: true",
);
pass("auto model marked reasoning: true");

// 1. Metadata preservation, defaultActive, prepareLoadout, and settings forwarding.
for (const name of ["bash", "read", "write", "edit", "grep", "find", "ls"]) {
  const tool = registeredTools.get(name);
  assert(tool, `tool ${name} must be registered`);
  assert(tool.outputSchema?.properties?.from?.type === "string", `${name} outputSchema preserved`);
  assert(typeof tool.renderCall === "function", `${name} renderCall preserved`);
  assert(typeof tool.renderResult === "function", `${name} renderResult preserved`);
  assert(tool.renderShell === "default", `${name} renderShell preserved`);
  assert(typeof tool.prepareArguments === "function", `${name} prepareArguments preserved`);
}
for (const name of ["grep", "find", "ls"]) {
  assert(registeredTools.get(name).defaultActive === false, `${name} must set defaultActive: false`);
}
const cursorTool = registeredTools.get("cursor_tool");
assert(cursorTool, "cursor_tool must be registered");
assert(!cursorTool.promptSnippet, "cursor_tool must not define promptSnippet");
assert(!cursorTool.promptGuidelines, "cursor_tool must not define promptGuidelines");
equal(
  cursorTool.prepareLoadout(),
  { hiddenDeclarations: ["cursor_tool"] },
  "cursor_tool prepareLoadout must hide declaration",
);
const nonCursorBash = await registeredTools.get("bash").execute("other-1", { command: "pwd" }, undefined, undefined, { cwd: "/tmp" });
equal(nonCursorBash.content[0].text, "native:bash", "non-Cursor bash delegates to built-in");
equal(
  globalThis.__piToolFallbackCalls[0].options,
  { commandPrefix: "export TEST=1", shellPath: "/bin/zsh" },
  "non-Cursor bash forwards shellCommandPrefix and shellPath",
);
await registeredTools.get("read").execute("other-2", { path: "a" }, undefined, undefined, { cwd: "/tmp" });
equal(
  globalThis.__piToolFallbackCalls[1].options,
  { autoResizeImages: false },
  "non-Cursor read forwards images.autoResize",
);
const nonCursorFallback = await cursorTool.execute("other-3", { tool: "x" }, undefined, undefined, { cwd: "/tmp" });
assert(nonCursorFallback.isError === true, "non-Cursor call to cursor_tool must return error");
pass("built-in tool metadata, defaultActive, prepareLoadout, and settings forwarding preserved");

// 2. Collision-free 80-char ID truncation for Cursor newline-bearing IDs.
const idA = "call-df29a6f6-8763-43bb-bc2c-e7ba534d8f46-0\nfc_65eb1fb6-a94e-98eb-9bcc-62822440ad7a_0";
const idB = "call-df29a6f6-8763-43bb-bc2c-e7ba534d8f46-0\nfc_65eb1fb6-a94e-98eb-9bcc-62822440ad7a_1";
const normA = normalizeToolCallId(idA, 1);
const normB = normalizeToolCallId(idB, 2);
assert(normA.length === 80 && normB.length === 80, "truncated IDs must be exact 80 chars");
assert(normA !== normB, "truncated IDs differing at suffix must not collide");
equal(normalizeToolCallId(idA, 99), normA, "truncation must be deterministic");
pass("collision-free 80-char call ID normalization");

// 3. Zero-width space stripping in parseAgentModelsOutput.
const parsedModels = parseAgentModelsOutput(
  "Available models\nauto - Auto (default)\ngrok-4.7-low-fast - Grok 4.7 Low Fast\u200B\u200B\n",
);
equal(
  parsedModels.map((m) => [m.id, m.name]),
  [
    ["auto", "Auto"],
    ["grok-4.7-low-fast", "Grok 4.7 Low Fast"],
  ],
  "zero-width chars stripped cleanly while keeping auto",
);
pass("parseAgentModelsOutput strips zero-width chars and keeps auto");

// 4. resolveActiveToolNames across Pi 0.x and Pi 1.x TranscriptContext.
equal(
  [...resolveActiveToolNames({ tools: [{ name: "bash" }, { name: "read" }], messages: [] })],
  ["bash", "read"],
  "Pi 0.x context.tools resolved",
);
equal(
  [
    ...resolveActiveToolNames({
      messages: [
        { role: "system", content: "", toolsAdded: [{ name: "read" }, { name: "bash" }, { name: "edit" }] },
        { role: "system", content: "", toolsRemoved: [{ name: "edit" }], toolsAdded: [{ name: "write" }] },
      ],
    }),
  ],
  ["read", "bash", "write"],
  "Pi 1.x system message tool deltas resolved",
);
pass("resolveActiveToolNames supports Pi 0.x and Pi 1.x");

// 5. formatCursorToolResult extracts exitCode and diff.
const shellFailRes = formatCursorToolResult({
  args: { command: "false" },
  result: { success: { stdout: "", stderr: "boom", exitCode: 2 } },
});
equal(shellFailRes.isError, true, "non-zero exitCode sets isError");
equal(shellFailRes.exitCode, 2, "shell exitCode returned at top level");
equal(shellFailRes.details.exitCode, 2, "shell exitCode saved in details");
const editRes = formatCursorToolResult({
  args: { path: "a.ts" },
  result: { success: { diff: "@@ -1 +1 @@\n-a\n+b" } },
});
equal(editRes.details.diff, "@@ -1 +1 @@\n-a\n+b", "edit diff saved in details.diff");
pass("formatCursorToolResult extracts exitCode and diff");

// Helpers for fake agent stream-json E2E tests.
const dir = mkdtempSync(join(tmpdir(), "pi-cursor-native-ui-"));
const fakeAgent = join(dir, "agent");
const model = providerConfig.models.find((m) => m.id === "auto");

function setFixture(lines, exitCode = 0) {
  writeFileSync(
    fakeAgent,
    `#!/usr/bin/env node
const lines = ${JSON.stringify(lines)};
for (const l of lines) process.stdout.write(JSON.stringify(l) + "\\n");
process.exit(${exitCode});
`,
    { mode: 0o755 },
  );
  chmodSync(fakeAgent, 0o755);
}

async function drain(stream) {
  const events = [];
  for await (const ev of stream) events.push(ev);
  return events;
}

process.env.CURSOR_AGENT_PATH = fakeAgent;

try {
  // 6. Full turn: thinking + bash + read + edit + write + grep + glob + ls + unmapped + missing call_id + post-tool multi-block + usage.
  setFixture([
    { type: "thinking", subtype: "delta", text: "Let me ", session_id: "s1" },
    { type: "thinking", subtype: "delta", text: "check.", session_id: "s1" },
    { type: "thinking", subtype: "completed", session_id: "s1" },
    { type: "assistant", message: { role: "assistant", content: [{ type: "text", text: "Starting." }] }, session_id: "s1" },
    { type: "tool_call", subtype: "started", call_id: idA, tool_call: { shellToolCall: { args: { command: "echo hi" } } } },
    { type: "tool_call", subtype: "completed", call_id: idA, tool_call: { shellToolCall: { args: { command: "echo hi" }, result: { success: { stdout: "hi\n", exitCode: 0 } } } } },
    { type: "tool_call", subtype: "started", call_id: idB, tool_call: { readToolCall: { args: { path: "README.md", offset: 1, limit: 10 } } } },
    { type: "tool_call", subtype: "completed", call_id: idB, tool_call: { readToolCall: { args: { path: "README.md" }, result: { success: { content: "hello" } } } } },
    { type: "tool_call", subtype: "started", tool_call: { editToolCall: { args: { path: "a.ts", old_string: "a", new_string: "" } } } },
    { type: "tool_call", subtype: "completed", tool_call: { editToolCall: { args: { path: "a.ts" }, result: { success: { diff: "@@ diff" } } } } },
    { type: "tool_call", subtype: "started", call_id: "w1", tool_call: { writeToolCall: { args: { path: "empty.txt", content: "" } } } },
    { type: "tool_call", subtype: "completed", call_id: "w1", tool_call: { writeToolCall: { args: { path: "empty.txt" }, result: { success: { content: "wrote" } } } } },
    // Inactive built-ins (grep/find/ls absent from active tools) -> cursor_tool
    { type: "tool_call", subtype: "started", call_id: "g1", tool_call: { grepToolCall: { args: { pattern: "foo" } } } },
    { type: "tool_call", subtype: "completed", call_id: "g1", tool_call: { grepToolCall: { args: { pattern: "foo" }, result: { success: { content: "match" } } } } },
    { type: "tool_call", subtype: "started", call_id: "f1", tool_call: { globToolCall: { args: { globPattern: "*.ts" } } } },
    { type: "tool_call", subtype: "completed", call_id: "f1", tool_call: { globToolCall: { args: { globPattern: "*.ts" }, result: { success: { content: "index.ts" } } } } },
    { type: "tool_call", subtype: "started", call_id: "l1", tool_call: { lsToolCall: { args: { path: "." } } } },
    { type: "tool_call", subtype: "completed", call_id: "l1", tool_call: { lsToolCall: { args: { path: "." }, result: { success: { content: "index.ts" } } } } },
    // Unmapped tools -> cursor_tool
    { type: "tool_call", subtype: "started", call_id: "ws1", tool_call: { webSearchToolCall: { args: { query: "test" } } } },
    { type: "tool_call", subtype: "completed", call_id: "ws1", tool_call: { webSearchToolCall: { args: { query: "test" }, result: { success: { content: "result" } } } } },
    { type: "tool_call", subtype: "started", call_id: "aq1", tool_call: { askQuestion: { args: { question: "ok?" } } } },
    { type: "tool_call", subtype: "completed", call_id: "aq1", tool_call: { askQuestion: { args: { question: "ok?" }, result: { success: { content: "yes" } } } } },
    { type: "tool_call", subtype: "started", call_id: "m1", tool_call: { mcpToolCall: { args: { server: "s", tool: "t" } } } },
    { type: "tool_call", subtype: "completed", call_id: "m1", tool_call: { mcpToolCall: { args: { server: "s", tool: "t" }, result: { success: { content: "ok" } } } } },
    { type: "thinking", subtype: "delta", text: "Done ", session_id: "s1" },
    { type: "thinking", subtype: "delta", text: "thinking.", session_id: "s1" },
    { type: "thinking", subtype: "completed", session_id: "s1" },
    { type: "assistant", message: { role: "assistant", content: [{ type: "text", text: "Checking." }] }, session_id: "s1" },
    { type: "assistant", message: { role: "assistant", content: [{ type: "text", text: "Done." }] }, session_id: "s1" },
    {
      type: "result",
      subtype: "success",
      duration_ms: 123,
      usage: { inputTokens: 100, outputTokens: 20, cacheReadTokens: 30, cacheWriteTokens: 5, reasoningTokens: 7 },
    },
  ]);

  const ctxPi1x = {
    messages: [
      {
        role: "system",
        content: "",
        toolsAdded: [{ name: "read" }, { name: "bash" }, { name: "edit" }, { name: "write" }],
      },
      { role: "user", content: "hi" },
    ],
  };
  const ev1 = await drain(providerConfig.streamSimple(model, ctxPi1x));
  const done1 = ev1.at(-1);
  equal(done1.type, "done", "stream ends with done");
  equal(done1.reason, "toolUse", "stopReason/done.reason must be toolUse when tools emitted");
  equal(done1.message.stopReason, "toolUse", "message.stopReason must be toolUse");
  equal(
    done1.message.usage,
    {
      input: 100,
      output: 20,
      cacheRead: 30,
      cacheWrite: 5,
      totalTokens: 155,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    "result.usage populated",
  );
  const text1 = done1.message.content.filter((c) => c.type === "text").map((c) => c.text).join("\n");
  assert(!text1.includes("⏳") && !text1.includes("[Shell]") && !text1.includes("[web_search]"), `no text markers allowed, got: ${text1}`);
  const calls1 = done1.message.content.filter((c) => c.type === "toolCall");
  equal(
    calls1.map((c) => c.name),
    ["bash", "read", "edit", "write", "cursor_tool", "cursor_tool", "cursor_tool", "cursor_tool", "cursor_tool", "cursor_tool"],
    "tool routing matches active native tools + cursor_tool fallback",
  );
  equal(calls1[0].id, normA, "shell call uses collision-free truncated idA");
  equal(calls1[1].id, normB, "read call uses collision-free truncated idB");
  equal(calls1[2].arguments, { path: "a.ts", edits: [{ oldText: "a", newText: "" }] }, "edit empty newText preserved");
  equal(calls1[3].arguments, { path: "empty.txt", content: "" }, "write empty content preserved");
  assert(calls1[2].id === "cursor-tool-1", "missing call_id assigned sequential fallback id");

  // Consume all results and verify bash exitCode, edit diff, missing-call_id match, and terminate: false.
  const bashRes = await registeredTools.get("bash").execute(calls1[0].id, calls1[0].arguments);
  equal(bashRes.exitCode, 0, "bash exitCode propagated");
  equal(bashRes.isError, false, "bash success isError false");
  equal(bashRes.terminate, false, "terminate must be false when follow-up answer buffered");
  const editExec = await registeredTools.get("edit").execute(calls1[2].id, calls1[2].arguments);
  equal(editExec.details.diff, "@@ diff", "missing call_id edit completed result matched");
  for (const c of calls1) {
    if (c === calls1[0] || c === calls1[2]) continue;
    const r = await registeredTools.get(c.name).execute(c.id, c.arguments);
    equal(r.isError, false, `${c.name} ${c.id} must resolve cleanly`);
  }

  // Follow-up turn must join post-tool assistant blocks with \n\n and keep thinking intact.
  const evFollow = await drain(
    providerConfig.streamSimple(model, { messages: [...ctxPi1x.messages, { role: "toolResult", toolName: "bash", content: [] }] }),
  );
  const doneFollow = evFollow.at(-1);
  equal(doneFollow.reason, "stop", "follow-up ends with stop");
  equal(doneFollow.message.content[0], { type: "thinking", thinking: "Done thinking." }, "follow-up thinking intact");
  equal(doneFollow.message.content[1], { type: "text", text: "Checking.\n\nDone." }, "multi-block post-tool text joined with \\n\\n");
  pass("full stream-json turn, cursor_tool routing, missing call_id, usage, stopReason, and follow-up joining");

  // 7. When grep/find/ls ARE active, they map natively instead of cursor_tool.
  setFixture([
    { type: "tool_call", subtype: "started", call_id: "g2", tool_call: { grepToolCall: { args: { pattern: "bar" } } } },
    { type: "tool_call", subtype: "completed", call_id: "g2", tool_call: { grepToolCall: { args: { pattern: "bar" }, result: { success: { content: "hit" } } } } },
  ]);
  const evActiveGrep = await drain(
    providerConfig.streamSimple(model, {
      messages: [
        { role: "system", content: "", toolsAdded: [{ name: "bash" }, { name: "grep" }] },
        { role: "user", content: "find bar" },
      ],
    }),
  );
  const grepCall = evActiveGrep.at(-1).message.content.find((c) => c.type === "toolCall");
  equal(grepCall.name, "grep", "active grep routes natively");
  await registeredTools.get("grep").execute(grepCall.id, grepCall.arguments);
  pass("active grep/find/ls route natively");

  // 8. Failed shell tool call with NO follow-up text returns { isError: true, terminate: true } instead of throwing.
  setFixture([
    { type: "tool_call", subtype: "started", call_id: "fail-1", tool_call: { shellToolCall: { args: { command: "exit 3" } } } },
    { type: "tool_call", subtype: "completed", call_id: "fail-1", tool_call: { shellToolCall: { args: { command: "exit 3" }, result: { success: { stdout: "", stderr: "nope", exitCode: 3 } } } } },
  ]);
  const evFail = await drain(providerConfig.streamSimple(model, ctxPi1x));
  const failCall = evFail.at(-1).message.content.find((c) => c.type === "toolCall");
  const failExec = await registeredTools.get("bash").execute(failCall.id, failCall.arguments);
  equal(failExec.isError, true, "failed shell must return isError: true (not throw)");
  equal(failExec.exitCode, 3, "failed shell preserves exitCode");
  equal(failExec.terminate, true, "failed shell with no follow-up must return terminate: true");
  pass("failed shell returns isError: true and terminate: true without throwing");

  // 9. Stale unconsumed tool IDs are cleaned on a new non-follow-up turn.
  setFixture([
    { type: "tool_call", subtype: "started", call_id: "stale-1", tool_call: { shellToolCall: { args: { command: "echo stale" } } } },
    { type: "tool_call", subtype: "completed", call_id: "stale-1", tool_call: { shellToolCall: { args: { command: "echo stale" }, result: { success: { stdout: "stale", exitCode: 0 } } } } },
  ]);
  await drain(providerConfig.streamSimple(model, ctxPi1x));
  setFixture([
    { type: "assistant", message: { role: "assistant", content: [{ type: "text", text: "fresh" }] }, session_id: "s2" },
  ]);
  await drain(providerConfig.streamSimple(model, ctxPi1x));
  // Calling bash with stale-1 now must NOT hit cached Cursor result (delegates to native stub).
  const staleRes = await registeredTools.get("bash").execute("stale-1", { command: "pwd" }, undefined, undefined, { cwd: "/tmp" });
  equal(staleRes.content[0].text, "native:bash", "stale Cursor callId cleared on new turn");
  pass("stale Cursor tool IDs cleaned on new turn");
} finally {
  delete process.env.CURSOR_AGENT_PATH;
  rmSync(dir, { recursive: true, force: true });
}

console.log("native-tool-ui: all cases passed");
