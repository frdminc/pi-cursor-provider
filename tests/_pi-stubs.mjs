import { registerHooks } from "node:module";

const fakePiAiUrl =
  "data:text/javascript," +
  encodeURIComponent(`
export function createAssistantMessageEventStream() {
  return { push() {}, end() {} };
}
`);

const fakePiCodingAgentUrl =
  "data:text/javascript," +
  encodeURIComponent(`
function makeDef(name) {
  return () => ({
    name,
    label: name,
    description: name,
    parameters: { type: "object", properties: {} },
    async execute() { return { content: [], details: {} }; },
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
