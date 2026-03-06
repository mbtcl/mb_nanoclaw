/**
 * NanoClaw Agent Runner
 * Runs inside a container, receives config via stdin, outputs result to stdout
 *
 * Input protocol:
 *   Stdin: Full ContainerInput JSON (read until EOF, like before)
 *   IPC:   Follow-up messages written as JSON files to /workspace/ipc/input/
 *          Files: {type:"message", text:"..."}.json — polled and consumed
 *          Sentinel: /workspace/ipc/input/_close — signals session end
 *
 * Stdout protocol:
 *   Each result is wrapped in OUTPUT_START_MARKER / OUTPUT_END_MARKER pairs.
 *   Multiple results may be emitted (one per agent teams result).
 *   Final marker after loop ends signals completion.
 */

import fs from 'fs';
import path from 'path';
import { exec, execFile, spawn } from 'child_process';
import { promisify } from 'util';
import { fileURLToPath } from 'url';

const execAsync = promisify(exec);
const execFileAsync = promisify(execFile);

interface ContainerInput {
  prompt: string;
  sessionId?: string;
  groupFolder: string;
  chatJid: string;
  isMain: boolean;
  isScheduledTask?: boolean;
  assistantName?: string;
  secrets?: Record<string, string>;
}

interface ContainerOutput {
  status: 'success' | 'error';
  result: string | null;
  newSessionId?: string;
  error?: string;
}

interface SessionEntry {
  sessionId: string;
  fullPath: string;
  summary: string;
  firstPrompt: string;
}

interface SessionsIndex {
  entries: SessionEntry[];
}

interface SDKUserMessage {
  type: 'user';
  message: { role: 'user'; content: string };
  parent_tool_use_id: null;
  session_id: string;
}

const IPC_INPUT_DIR = '/workspace/ipc/input';
const IPC_INPUT_CLOSE_SENTINEL = path.join(IPC_INPUT_DIR, '_close');
const IPC_POLL_MS = 500;
const MAX_CLI_BUFFER_BYTES = 10 * 1024 * 1024;

type AgentBackend = 'claude' | 'codex';

/**
 * Push-based async iterable for streaming user messages to the SDK.
 * Keeps the iterable alive until end() is called, preventing isSingleUserTurn.
 */
class MessageStream {
  private queue: SDKUserMessage[] = [];
  private waiting: (() => void) | null = null;
  private done = false;

  push(text: string): void {
    this.queue.push({
      type: 'user',
      message: { role: 'user', content: text },
      parent_tool_use_id: null,
      session_id: '',
    });
    this.waiting?.();
  }

  end(): void {
    this.done = true;
    this.waiting?.();
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<SDKUserMessage> {
    while (true) {
      while (this.queue.length > 0) {
        yield this.queue.shift()!;
      }
      if (this.done) return;
      await new Promise<void>(r => { this.waiting = r; });
      this.waiting = null;
    }
  }
}

async function readStdin(): Promise<string> {
  return new Promise((resolve, reject) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', chunk => { data += chunk; });
    process.stdin.on('end', () => resolve(data));
    process.stdin.on('error', reject);
  });
}

const OUTPUT_START_MARKER = '---NANOCLAW_OUTPUT_START---';
const OUTPUT_END_MARKER = '---NANOCLAW_OUTPUT_END---';

function writeOutput(output: ContainerOutput): void {
  console.log(OUTPUT_START_MARKER);
  console.log(JSON.stringify(output));
  console.log(OUTPUT_END_MARKER);
}

function log(message: string): void {
  console.error(`[agent-runner] ${message}`);
}

function getSessionSummary(sessionId: string, transcriptPath: string): string | null {
  const projectDir = path.dirname(transcriptPath);
  const indexPath = path.join(projectDir, 'sessions-index.json');

  if (!fs.existsSync(indexPath)) {
    log(`Sessions index not found at ${indexPath}`);
    return null;
  }

  try {
    const index: SessionsIndex = JSON.parse(fs.readFileSync(indexPath, 'utf-8'));
    const entry = index.entries.find(e => e.sessionId === sessionId);
    if (entry?.summary) {
      return entry.summary;
    }
  } catch (err) {
    log(`Failed to read sessions index: ${err instanceof Error ? err.message : String(err)}`);
  }

  return null;
}

// Secrets to strip from Bash tool subprocess environments.
const SECRET_ENV_VARS = ['ANTHROPIC_API_KEY', 'CLAUDE_CODE_OAUTH_TOKEN'];

function sanitizeFilename(summary: string): string {
  return summary
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 50);
}

function generateFallbackName(): string {
  const time = new Date();
  return `conversation-${time.getHours().toString().padStart(2, '0')}${time.getMinutes().toString().padStart(2, '0')}`;
}

interface ParsedMessage {
  role: 'user' | 'assistant';
  content: string;
}

function parseTranscript(content: string): ParsedMessage[] {
  const messages: ParsedMessage[] = [];

  for (const line of content.split('\n')) {
    if (!line.trim()) continue;
    try {
      const entry = JSON.parse(line);
      if (entry.type === 'user' && entry.message?.content) {
        const text = typeof entry.message.content === 'string'
          ? entry.message.content
          : entry.message.content.map((c: { text?: string }) => c.text || '').join('');
        if (text) messages.push({ role: 'user', content: text });
      } else if (entry.type === 'assistant' && entry.message?.content) {
        const textParts = entry.message.content
          .filter((c: { type: string }) => c.type === 'text')
          .map((c: { text: string }) => c.text);
        const text = textParts.join('');
        if (text) messages.push({ role: 'assistant', content: text });
      }
    } catch {
    }
  }

  return messages;
}

function formatTranscriptMarkdown(messages: ParsedMessage[], title?: string | null, assistantName?: string): string {
  const now = new Date();
  const formatDateTime = (d: Date) => d.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    hour12: true
  });

  const lines: string[] = [];
  lines.push(`# ${title || 'Conversation'}`);
  lines.push('');
  lines.push(`Archived: ${formatDateTime(now)}`);
  lines.push('');
  lines.push('---');
  lines.push('');

  for (const msg of messages) {
    const sender = msg.role === 'user' ? 'User' : (assistantName || 'Assistant');
    const content = msg.content.length > 2000
      ? msg.content.slice(0, 2000) + '...'
      : msg.content;
    lines.push(`**${sender}**: ${content}`);
    lines.push('');
  }

  return lines.join('\n');
}

/**
 * Check for _close sentinel.
 */
function shouldClose(): boolean {
  if (fs.existsSync(IPC_INPUT_CLOSE_SENTINEL)) {
    try { fs.unlinkSync(IPC_INPUT_CLOSE_SENTINEL); } catch { /* ignore */ }
    return true;
  }
  return false;
}

/**
 * Drain all pending IPC input messages.
 * Returns messages found, or empty array.
 */
function drainIpcInput(): string[] {
  try {
    fs.mkdirSync(IPC_INPUT_DIR, { recursive: true });
    const files = fs.readdirSync(IPC_INPUT_DIR)
      .filter(f => f.endsWith('.json'))
      .sort();

    const messages: string[] = [];
    for (const file of files) {
      const filePath = path.join(IPC_INPUT_DIR, file);
      try {
        const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
        fs.unlinkSync(filePath);
        if (data.type === 'message' && data.text) {
          messages.push(data.text);
        }
      } catch (err) {
        log(`Failed to process input file ${file}: ${err instanceof Error ? err.message : String(err)}`);
        try { fs.unlinkSync(filePath); } catch { /* ignore */ }
      }
    }
    return messages;
  } catch (err) {
    log(`IPC drain error: ${err instanceof Error ? err.message : String(err)}`);
    return [];
  }
}

/**
 * Wait for a new IPC message or _close sentinel.
 * Returns the messages as a single string, or null if _close.
 */
function waitForIpcMessage(): Promise<string | null> {
  return new Promise((resolve) => {
    const poll = () => {
      if (shouldClose()) {
        resolve(null);
        return;
      }
      const messages = drainIpcInput();
      if (messages.length > 0) {
        resolve(messages.join('\n'));
        return;
      }
      setTimeout(poll, IPC_POLL_MS);
    };
    poll();
  });
}

/**
 * Run a single query and stream results via writeOutput.
 * Uses MessageStream (AsyncIterable) to keep isSingleUserTurn=false,
 * allowing agent teams subagents to run to completion.
 * Also pipes IPC messages into the stream during the query.
 */
async function runQuery(
  prompt: string,
  sessionId: string | undefined,
  mcpServerPath: string,
  containerInput: ContainerInput,
  sdkEnv: Record<string, string | undefined>,
  resumeAt?: string,
): Promise<{ newSessionId?: string; lastAssistantUuid?: string; closedDuringQuery: boolean }> {
  const stream = new MessageStream();
  stream.push(prompt);

  // Poll IPC for follow-up messages and _close sentinel during the query
  let ipcPolling = true;
  let closedDuringQuery = false;
  const pollIpcDuringQuery = () => {
    if (!ipcPolling) return;
    if (shouldClose()) {
      log('Close sentinel detected during query, ending stream');
      closedDuringQuery = true;
      stream.end();
      ipcPolling = false;
      return;
    }
    const messages = drainIpcInput();
    for (const text of messages) {
      log(`Piping IPC message into active query (${text.length} chars)`);
      stream.push(text);
    }
    setTimeout(pollIpcDuringQuery, IPC_POLL_MS);
  };
  setTimeout(pollIpcDuringQuery, IPC_POLL_MS);

  let newSessionId: string | undefined;
  let lastAssistantUuid: string | undefined;
  let messageCount = 0;
  let resultCount = 0;

  // Load global CLAUDE.md as additional system context (shared across all groups)
  const globalClaudeMdPath = '/workspace/global/CLAUDE.md';
  let globalClaudeMd: string | undefined;
  if (!containerInput.isMain && fs.existsSync(globalClaudeMdPath)) {
    globalClaudeMd = fs.readFileSync(globalClaudeMdPath, 'utf-8');
  }

  // Discover additional directories mounted at /workspace/extra/*
  // These are passed to the SDK so their CLAUDE.md files are loaded automatically
  const extraDirs: string[] = [];
  const extraBase = '/workspace/extra';
  if (fs.existsSync(extraBase)) {
    for (const entry of fs.readdirSync(extraBase)) {
      const fullPath = path.join(extraBase, entry);
      if (fs.statSync(fullPath).isDirectory()) {
        extraDirs.push(fullPath);
      }
    }
  }
  if (extraDirs.length > 0) {
    log(`Additional directories: ${extraDirs.join(', ')}`);
  }

  const backend = resolveBackend(sdkEnv);
  const model = resolveModel(sdkEnv, backend);
  log(`Using backend: ${backend}`);
  log(`Using model: ${model || 'default'}`);

  log('Starting query with CLI...');
  log(`CWD: /workspace/group`);

  const env = { ...process.env, ...sdkEnv };
  const result = backend === 'codex'
    ? await runCodexQuery(prompt, model, env, mcpServerPath, containerInput)
    : await runClaudeQuery(prompt, model, env);

  writeOutput({
    status: 'success',
    result: result.trim(),
    newSessionId: sessionId || `${backend}-session`
  });

  ipcPolling = false;
  log(`Query done`);
  return { newSessionId: sessionId || `${backend}-session`, lastAssistantUuid: undefined, closedDuringQuery: false };
}

function resolveBackend(sdkEnv: Record<string, string | undefined>): AgentBackend {
  const configured = (sdkEnv.NANOCLAW_AGENT_BACKEND || 'claude').toLowerCase();
  if (configured === 'codex') return 'codex';
  return 'claude';
}

function resolveModel(
  sdkEnv: Record<string, string | undefined>,
  backend: AgentBackend,
): string | undefined {
  if (backend === 'codex') {
    return sdkEnv.CODEX_MODEL || sdkEnv.OPENAI_MODEL || sdkEnv.DEFAULT_MODEL;
  }
  return sdkEnv.CLAUDE_CODE_MODEL || sdkEnv.DEFAULT_MODEL || 'claude-sonnet-4-6';
}

async function runClaudeQuery(
  prompt: string,
  model: string | undefined,
  env: Record<string, string | undefined>,
): Promise<string> {
  const args = ['-p', prompt, '--allowedTools', 'Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch'];
  if (model) {
    args.push('--model', model);
  }
  const { stdout, stderr } = await execFileAsync('claude', args, {
    cwd: '/workspace/group',
    env,
    maxBuffer: MAX_CLI_BUFFER_BYTES,
  });
  if (stderr) {
    log(`Claude stderr: ${stderr}`);
  }
  return stdout;
}

async function runCodexQuery(
  prompt: string,
  model: string | undefined,
  env: Record<string, string | undefined>,
  mcpServerPath: string,
  containerInput: ContainerInput,
): Promise<string> {
  const codexEnv = normalizeCodexEnv(env);
  await codexLoginWithApiKey(codexEnv);
  await configureCodexMcpServer(codexEnv, mcpServerPath, containerInput);
  const outputPath = '/tmp/codex-last-message.txt';
  try {
    fs.unlinkSync(outputPath);
  } catch {
    // ignore stale output
  }

  const args = [
    'exec',
    '--skip-git-repo-check',
    '--sandbox',
    'workspace-write',
    '--dangerously-bypass-approvals-and-sandbox',
    '--cd',
    '/workspace/group',
    '--output-last-message',
    outputPath,
  ];
  if (model) {
    args.push('--model', model);
  }
  args.push(prompt);

  const { stdout, stderr } = await execFileAsync('codex', args, {
    cwd: '/workspace/group',
    env: codexEnv,
    maxBuffer: MAX_CLI_BUFFER_BYTES,
  });

  if (stderr) {
    log(`Codex stderr: ${stderr}`);
  }

  if (fs.existsSync(outputPath)) {
    return fs.readFileSync(outputPath, 'utf-8');
  }
  return stdout;
}

async function codexLoginWithApiKey(
  env: Record<string, string | undefined>,
): Promise<void> {
  const key = firstNonEmpty(env.OPENAI_API_KEY, env.OPENAI_AUTH_TOKEN);
  if (!key) {
    throw new Error('Codex backend requires OPENAI_API_KEY or OPENAI_AUTH_TOKEN.');
  }

  await new Promise<void>((resolve, reject) => {
    const child = spawn('codex', ['login', '--with-api-key'], {
      cwd: '/workspace/group',
      env,
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    let stderr = '';
    child.stderr.on('data', chunk => {
      stderr += chunk.toString();
    });

    child.on('error', reject);
    child.on('close', code => {
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(`codex login failed (exit ${code}): ${stderr.trim()}`));
      }
    });

    child.stdin.write(`${key}\n`);
    child.stdin.end();
  });
}

async function configureCodexMcpServer(
  env: Record<string, string | undefined>,
  mcpServerPath: string,
  containerInput: ContainerInput,
): Promise<void> {
  // Ensure HOME is stable/writable for Codex auth + MCP config.
  env.HOME = env.HOME || '/home/node';
  fs.mkdirSync(env.HOME, { recursive: true });

  // Best effort remove to avoid duplicate-name errors across turns.
  try {
    await execFileAsync('codex', ['mcp', 'remove', 'nanoclaw'], {
      cwd: '/workspace/group',
      env,
      maxBuffer: MAX_CLI_BUFFER_BYTES,
    });
  } catch {
    // Ignore if server is not configured yet.
  }

  const args = [
    'mcp',
    'add',
    'nanoclaw',
    '--env',
    `NANOCLAW_CHAT_JID=${containerInput.chatJid}`,
    '--env',
    `NANOCLAW_GROUP_FOLDER=${containerInput.groupFolder}`,
    '--env',
    `NANOCLAW_IS_MAIN=${containerInput.isMain ? '1' : '0'}`,
    '--',
    'node',
    mcpServerPath,
  ];

  const { stderr } = await execFileAsync('codex', args, {
    cwd: '/workspace/group',
    env,
    maxBuffer: MAX_CLI_BUFFER_BYTES,
  });
  if (stderr) {
    log(`Codex MCP add stderr: ${stderr}`);
  }
}

function normalizeCodexEnv(
  env: Record<string, string | undefined>,
): Record<string, string | undefined> {
  const resolved = { ...env };

  // Prefer explicit OpenAI-style vars for Codex.
  // Compatibility fallback exists for existing NanoClaw env setups.
  const configuredBase =
    resolved.OPENAI_BASE_URL || resolved.CODEX_BASE_URL || resolved.ANTHROPIC_BASE_URL;
  if (configuredBase) {
    // Preserve explicit /v1 when users provide it (many OpenAI-compatible
    // gateways require this path segment for the Responses API).
    resolved.OPENAI_BASE_URL = configuredBase.trim().replace(/\/+$/, '');
  }

  const candidateKey =
    firstNonEmpty(
      resolved.OPENAI_API_KEY,
      resolved.OPENAI_AUTH_TOKEN,
      resolved.CODEX_API_KEY,
      resolved.ANTHROPIC_AUTH_TOKEN,
      resolved.ANTHROPIC_API_KEY,
    );
  if (candidateKey && !isPlaceholderSecret(candidateKey)) {
    // Set both names for compatibility across Codex CLI versions/providers.
    resolved.OPENAI_API_KEY = candidateKey;
    resolved.OPENAI_AUTH_TOKEN = candidateKey;
  }

  const baseUrl = resolved.OPENAI_BASE_URL || 'https://api.openai.com/v1';
  log(`Codex API base: ${baseUrl}`);
  log(`Codex API key present: ${resolved.OPENAI_API_KEY ? 'yes' : 'no'}`);
  if (resolved.OPENAI_API_KEY) {
    log(`Codex API key length: ${resolved.OPENAI_API_KEY.length}`);
  }
  if (!resolved.OPENAI_API_KEY) {
    throw new Error(
      'Codex backend is missing API credentials. Set OPENAI_API_KEY (recommended) or OPENAI_AUTH_TOKEN.',
    );
  }

  return resolved;
}

function firstNonEmpty(...values: Array<string | undefined>): string | undefined {
  for (const value of values) {
    if (value && value.trim()) return value.trim();
  }
  return undefined;
}

function isPlaceholderSecret(value: string): boolean {
  const normalized = value.trim().toLowerCase();
  return ['not-needed', 'none', 'null', 'dummy', 'changeme', 'your-token-here'].includes(normalized);
}

async function main(): Promise<void> {
  // Ensure HOME is set
  if (!process.env.HOME) process.env.HOME = '/home/node';

  let containerInput: ContainerInput;

  try {
    const stdinData = await readStdin();
    containerInput = JSON.parse(stdinData);
    // Delete the temp file the entrypoint wrote — it contains secrets
    try { fs.unlinkSync('/tmp/input.json'); } catch { /* may not exist */ }
    log(`Received input for group: ${containerInput.groupFolder}`);
  } catch (err) {
    writeOutput({
      status: 'error',
      result: null,
      error: `Failed to parse input: ${err instanceof Error ? err.message : String(err)}`
    });
    process.exit(1);
  }

  // Debug: log received secrets
  log(`Received secrets keys: ${Object.keys(containerInput.secrets || {}).join(', ') || 'none'}`);

  // Set secrets in process.env for SDK to use
  // Note: Bash tool commands will have these stripped via PreToolUse hook
  for (const [key, value] of Object.entries(containerInput.secrets || {})) {
    if (value) process.env[key] = value;
  }

  // Log env vars for debugging
  log(`NANOCLAW_AGENT_BACKEND: ${process.env.NANOCLAW_AGENT_BACKEND || 'not set'}`);
  log(`ANTHROPIC_BASE_URL: ${process.env.ANTHROPIC_BASE_URL || 'not set'}`);
  log(`OPENAI_BASE_URL: ${process.env.OPENAI_BASE_URL || 'not set'}`);
  log(`OPENAI_API_KEY: ${process.env.OPENAI_API_KEY ? 'set' : 'not set'}`);

  // SDK reads from process.env, but we pass sdkEnv to runQuery for model detection
  const sdkEnv: Record<string, string | undefined> = { ...process.env };

  const __dirname = path.dirname(fileURLToPath(import.meta.url));
  const mcpServerPath = path.join(__dirname, 'ipc-mcp-stdio.js');

  let sessionId = containerInput.sessionId;
  fs.mkdirSync(IPC_INPUT_DIR, { recursive: true });

  // Clean up stale _close sentinel from previous container runs
  try { fs.unlinkSync(IPC_INPUT_CLOSE_SENTINEL); } catch { /* ignore */ }

  // Build initial prompt (drain any pending IPC messages too)
  let prompt = containerInput.prompt;
  if (containerInput.isScheduledTask) {
    prompt = `[SCHEDULED TASK - The following message was sent automatically and is not coming directly from the user or group.]\n\n${prompt}`;
  }
  const pending = drainIpcInput();
  if (pending.length > 0) {
    log(`Draining ${pending.length} pending IPC messages into initial prompt`);
    prompt += '\n' + pending.join('\n');
  }

  // Query loop: run query → wait for IPC message → run new query → repeat
  let resumeAt: string | undefined;
  try {
    while (true) {
      log(`Starting query (session: ${sessionId || 'new'}, resumeAt: ${resumeAt || 'latest'})...`);

      const queryResult = await runQuery(prompt, sessionId, mcpServerPath, containerInput, sdkEnv, resumeAt);
      if (queryResult.newSessionId) {
        sessionId = queryResult.newSessionId;
      }
      if (queryResult.lastAssistantUuid) {
        resumeAt = queryResult.lastAssistantUuid;
      }

      // If _close was consumed during the query, exit immediately.
      // Don't emit a session-update marker (it would reset the host's
      // idle timer and cause a 30-min delay before the next _close).
      if (queryResult.closedDuringQuery) {
        log('Close sentinel consumed during query, exiting');
        break;
      }

      // Emit session update so host can track it
      writeOutput({ status: 'success', result: null, newSessionId: sessionId });

      log('Query ended, waiting for next IPC message...');

      // Wait for the next message or _close sentinel
      const nextMessage = await waitForIpcMessage();
      if (nextMessage === null) {
        log('Close sentinel received, exiting');
        break;
      }

      log(`Got new message (${nextMessage.length} chars), starting new query`);
      prompt = nextMessage;
    }
  } catch (err) {
    const errorMessage = err instanceof Error ? err.message : String(err);
    log(`Agent error: ${errorMessage}`);
    writeOutput({
      status: 'error',
      result: null,
      newSessionId: sessionId,
      error: errorMessage
    });
    process.exit(1);
  }
}

main();
