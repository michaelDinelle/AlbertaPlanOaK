import type { FrameUpdate } from '@kit/types';
import { EMPTY_EVENT_STREAM } from '@sim/types';
import { TEXT_CHUNK, TEXT_HISTORY, textComplete, textProgress, verifyText, type TextFrame, type TextRequest } from '../data/textInference';
import type { Target } from './stage';

const empty = new Float32Array(0);
const noPose = (): never => { throw new Error('Text has no pose tape'); };

export function textUpdate(text: TextFrame | undefined, position: number, controlHz: number, dtReal: number): FrameUpdate {
  const lastLoss = text?.losses.at(-1);
  return {
    text, position, controlHz, dtReal,
    state: { step: position, simTime: position / controlHz, pose: empty, observations: empty,
      reward: lastLoss === undefined ? NaN : -lastLoss, done: false, reset: false },
    prev: null, events: [], eventLog: EMPTY_EVENT_STREAM, scrubbed: !text?.generatedOffset, frameAt: noPose, poseAt: noPose,
  };
}

export class TextReplay {
  readonly geometry = {};
  readonly environment;
  readonly seed;
  readonly ticks = [];
  readonly frameCount;
  frame?: TextFrame;
  error: Error | null = null;
  onChange = () => {};
  private socket?: WebSocket;
  private last?: TextFrame;
  private request?: TextRequest;
  private anchor?: number;
  private queued = 0;
  private elapsed = 0;
  private dropped = false;

  constructor(private target: Target) {
    this.environment = target.environment;
    this.seed = target.seed;
    this.frameCount = target.horizon + 1;
    window.addEventListener('pagehide', this.disconnect);
  }

  hasFrame(position: number) { return this.frame?.cursor === position; }

  seek(cursor: number, dragging: boolean) {
    if (!dragging && cursor === this.anchor) return;
    this.frame = undefined;
    this.anchor = dragging ? undefined : cursor;
    this.queued = this.elapsed = 0;
    if (this.request) this.disconnect();
    if (!dragging) queueMicrotask(() => this.send());
    this.onChange();
  }

  advance(seconds: number) {
    if (!this.frame || this.error) return;
    if (this.queued) return;
    this.elapsed += seconds;
    if (this.request) return;
    const count = Math.min(TEXT_CHUNK, Math.floor(this.elapsed));
    if (!count) return;
    this.elapsed -= count;
    this.step(count);
  }

  pause() { this.elapsed = 0; }

  step(count: number) {
    this.queued += count;
    this.send();
  }

  private disconnect = () => {
    const old = this.socket;
    this.socket = this.last = this.request = undefined;
    old?.close();
  };

  drop() {
    this.dropped = true;
    this.disconnect();
    window.removeEventListener('pagehide', this.disconnect);
  }

  private fail(error: unknown) {
    this.error = error instanceof Error ? error : new Error(String(error));
    this.disconnect();
    this.onChange();
  }

  private connect() {
    const url = new URL('/api/runs/' + encodeURIComponent(this.target.selectionId) + '/text', location.origin);
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    url.searchParams.set('policy', this.target.policy);
    url.searchParams.set('seed', String(this.seed));
    const socket = this.socket = new WebSocket(url);
    socket.onopen = () => { if (this.socket === socket) this.send(); };
    socket.onmessage = event => {
      if (this.socket !== socket) return;
      try {
        const f = JSON.parse(event.data) as TextFrame & { error?: string };
        if (f.error) throw new Error(f.error);
        if (!this.request || f.recording !== this.target.runId || f.seed !== this.seed || f.steps !== this.target.horizon ||
            f.policy !== this.target.policy || f.rewardHash !== this.target.hash.toString(16).padStart(16, '0')) {
          throw new Error('Unexpected Text lane or policy');
        }
        verifyText(f, this.request, this.last);
        this.request = undefined;
        this.last = f;
        const paused = this.frame;
        if (paused && textProgress(f) <= textProgress(paused)) {
          if (textProgress(f) === textProgress(paused) && (f.cursor !== paused.cursor || f.generatedOffset !== paused.generatedOffset ||
              f.totalLossBits !== paused.totalLossBits || f.generationComplete !== paused.generationComplete ||
              f.sourceHistory.some((b, i) => b !== paused.sourceHistory[i]) || f.probabilities.some((p, i) => p !== paused.probabilities[i]) ||
              f.generatedHistory.some((b, i) => b !== paused.generatedHistory[i]) || f.generatedNext?.some((p, i) => p !== paused.generatedNext?.[i]))) {
            throw new Error('Restored writing diverged from the paused stream');
          }
        } else {
          this.frame = f;
          this.anchor = undefined;
          this.onChange();
        }
        this.send();
      } catch (error) { this.fail(error); }
    };
    socket.onclose = event => {
      if (this.socket !== socket) return;
      if (event.code !== 1000 || this.request) this.fail(new Error(event.reason || 'Could not connect to the native Text replay'));
      else this.disconnect();
    };
  }

  private send() {
    if (this.dropped || this.error || this.request || (this.anchor === undefined && !this.queued)) return;
    if (this.frame && textComplete(this.frame)) {
      this.queued = 0;
      return;
    }
    if (!this.socket) { this.connect(); return; }
    if (this.socket.readyState !== WebSocket.OPEN) return;
    const cursor = this.anchor ?? (!this.last ? this.frame?.origin : undefined);
    const restore = this.frame && this.last ? textProgress(this.frame) - textProgress(this.last) : 0;
    const count = cursor === undefined ? Math.min(TEXT_CHUNK, restore || this.queued) : 0;
    if (!restore) this.queued -= count;
    this.request = { cursor, count, history: TEXT_HISTORY };
    this.socket.send(JSON.stringify(this.request));
  }
}
