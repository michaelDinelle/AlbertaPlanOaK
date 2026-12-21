import type { ServerWebSocket, WebSocketHandler } from 'bun';
import { join } from 'node:path';
import { RECORDED_ENGINE, type Policy } from './src/data/layout';
import { type TextRequest, type TextFrame, verifyText, TEXT_CHUNK, TEXT_HISTORY } from './src/data/textInference';

export interface TextSession {
  cwd: string;
  policyRoot: string;
  recording: string;
  policy: Policy;
  seed: number;
  steps: number;
  transitionsPerByte: number;
  rewardHash: string;
  textDigest: string;
  process?: ReturnType<typeof launch>;
  pending?: TextRequest;
  timer?: ReturnType<typeof setTimeout>;
  last?: TextFrame;
}

const launch = (s: TextSession) => Bun.spawn([join(s.policyRoot, RECORDED_ENGINE), 'text', s.policyRoot, String(s.seed)], {
  cwd: s.cwd, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe',
});
const active = new Set<TextSession>();

function stop(s: TextSession): void {
  clearTimeout(s.timer);
  active.delete(s);
  const child = s.process;
  s.process = undefined;
  if (child && child.exitCode === null) child.kill();
}

process.on('exit', () => { for (const session of active) stop(session); });

function fail(ws: ServerWebSocket<TextSession>, error: unknown): void {
  stop(ws.data);
  if (ws.readyState !== 1) return;
  ws.send(JSON.stringify({ error: error instanceof Error ? error.message : String(error) }));
  ws.close(1011, 'Text replay failed');
}

function arm(ws: ServerWebSocket<TextSession>): void {
  clearTimeout(ws.data.timer);
  ws.data.timer = setTimeout(() => {
    if (ws.data.pending) return fail(ws, 'Text replay timed out');
    stop(ws.data);
    ws.close(1000, 'Idle');
  }, 120000);
}

async function readFrames(ws: ServerWebSocket<TextSession>, child: ReturnType<typeof launch>): Promise<void> {
  const s = ws.data;
  const stderr = new Response(child.stderr).text();
  const decoder = new TextDecoder();
  let buffer = '';
  for await (const data of child.stdout) {
    if (s.process !== child) return;
    buffer += decoder.decode(data, { stream: true });
    if (!buffer.endsWith('\n')) continue;
    if (!s.pending) throw new Error('Unexpected Text response');
    const reply = JSON.parse(buffer) as TextFrame & { error?: string };
    if (reply.error) throw new Error(reply.error);
    if (reply.policy !== s.policy || reply.recording !== s.recording || reply.rewardHash !== s.rewardHash ||
        reply.transitionsPerByte !== s.transitionsPerByte || reply.textDigest !== s.textDigest || reply.seed !== s.seed || reply.steps !== s.steps) {
      throw new Error('Text reply disagrees with the recorded lane');
    }
    verifyText(reply, s.pending, s.last);
    s.pending = undefined;
    s.last = reply;
    if (ws.send(buffer) === 0) throw new Error('Text reply could not be delivered');
    buffer = '';
    arm(ws);
  }
  const [code, reason] = await Promise.all([child.exited, stderr]);
  if (s.process === child) throw new Error(reason.trim() || `Text replay stopped (exit ${code})`);
}

export const textSocket: WebSocketHandler<TextSession> = {
  maxPayloadLength: 256,
  idleTimeout: 0,
  open: arm,
  async message(ws, message) {
    const s = ws.data;
    try {
      if (s.pending || typeof message !== 'string') throw new Error('Unexpected Text command');
      const { cursor, count, history } = JSON.parse(message) as TextRequest;
      if (!Number.isSafeInteger(count) || count < 0 || count > TEXT_CHUNK ||
          !Number.isSafeInteger(history) || history < 0 || history > TEXT_HISTORY ||
          (cursor === undefined ? s.last === undefined || !count : count !== 0 || !Number.isSafeInteger(cursor) || cursor < 0 || cursor > s.steps)) {
        throw new Error('Invalid Text request');
      }
      if (!s.process) {
        if (active.size >= 4) throw new Error('Close an inactive Text replay to open another');
        s.process = launch(s);
        active.add(s);
        void readFrames(ws, s.process).catch(error => fail(ws, error));
      }
      arm(ws);
      s.pending = { cursor, count, history };
      s.process.stdin.write(JSON.stringify(s.pending) + '\n');
      await s.process.stdin.flush();
    } catch (error) {
      fail(ws, error);
    }
  },
  close(ws) { stop(ws.data); },
};
