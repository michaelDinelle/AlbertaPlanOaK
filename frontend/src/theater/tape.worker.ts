import type { EnvDescriptor } from '../data/envs';
import type { Policy } from '../data/layout';
import type { TapeHeader } from '../data/replay';
import { sceneOf } from '../scenes/table';
import { blockOf, deriveBlock, frameOf } from '../sim/events';
import type { EnvDecoder, EventBlock } from '../sim/types';

declare var self: Worker;

interface OakWasm {
  memory: WebAssembly.Memory;
  wasm_alloc(bytes: number): number;
  wasm_free(ptr: number): void;
  wasm_shared_bytes(): number;
  wasm_env_id_by_name(namePtr: number): number;
  wasm_load_all_shared(src: number, bytes: number): number;
  wasm_init_frame(envId: number, seed: number, horizon: number): number;
  wasm_slot_begin(slot: number, hdrPtr: number, hdrLen: number): number;
  wasm_slot_append_chunk(slot: number, chunkPtr: number, chunkLen: number): number;
  wasm_slot_select(slot: number): number;
  wasm_slot_free(slot: number): void;
  wasm_slot_bytes(slot: number): number;
  wasm_slot_loaded(slot: number): number;
  wasm_eval_range(startStep: number, count: number): number;
  wasm_eval_buf_ptr(): number;
  wasm_width(): number;
  wasm_controls(): number;
}

interface SlotInfo {
  slot: number;
  key: string;
  complete: boolean;
  loadedSteps: number;
  bytes: number;
  lastUsed: number;
  width: number;
  controls: number;
  horizon: number;
  keyStride: number;
  keyCount: number;
}

interface PrefetchItem {
  runId: string;
  lane: number;
  key: string;
  envId: string;
  policy: Policy;
  seed: number;
  horizon: number;
  expectedHash: string;
}

const BLOCK_FRAMES = 256;
const HEADER_BYTES = 80;
const CHUNK_HEADER_BYTES = 16;
const FOOTER_BYTES = 16;
const BUNDLE_MAGIC = 0x424b414f;
const CHUNK_MAGIC = 0x4b48434f;
const FOOTER_MAGIC = 0x544f4f46;
const MAX_SLOTS = 8;
const WASM_SLOT_BUDGET = 200 * 1024 * 1024;

let wasmPromise: Promise<OakWasm> | null = null;
let compiledModule: WebAssembly.Module | null = null;
let sharedPromise: Promise<void> | null = null;
let sharedReady = false;
const envNumIds = new Map<string, number>();

let scratchPtr = 0;
let scratchCap = 0;

function getScratch(w: OakWasm, need: number): number {
  if (need <= scratchCap && scratchPtr !== 0) return scratchPtr;
  if (scratchPtr !== 0) w.wasm_free(scratchPtr);
  const alloc = Math.max(need, 256 * 1024);
  scratchPtr = w.wasm_alloc(alloc);
  scratchCap = alloc;
  return scratchPtr;
}

function resolveEnvNumId(w: OakWasm, envId: string): number {
  const hit = envNumIds.get(envId);
  if (hit !== undefined) return hit;
  const encoded = new TextEncoder().encode(`${envId}\0`);
  const ptr = getScratch(w, encoded.byteLength);
  new Uint8Array(w.memory.buffer, ptr, encoded.byteLength).set(encoded);
  const id = w.wasm_env_id_by_name(ptr);
  if (id >= 0) envNumIds.set(envId, id);
  return id;
}

async function getWasm(): Promise<OakWasm> {
  if (wasmPromise) return wasmPromise;
  wasmPromise = (async () => {
    const mod = compiledModule ?? await WebAssembly.compileStreaming(fetch('/oak.wasm', { cache: 'no-cache' })).catch(async () => WebAssembly.compile(await (await fetch('/oak.wasm', { cache: 'no-cache' })).arrayBuffer()));
    const inst = await WebAssembly.instantiate(mod, {
      env: { emscripten_notify_memory_growth: () => {} },
      wasi_snapshot_preview1: {
        fd_close: () => 0,
        fd_write: () => 0,
        fd_seek: () => 0,
        proc_exit: (code: number) => { throw new Error(`oak.wasm exited (${code})`); },
      },
    });
    const w = inst.exports as unknown as OakWasm;
    startSharedLoad(w);
    return w;
  })();
  return wasmPromise;
}

function startSharedLoad(w: OakWasm): void {
  if (sharedPromise) return;
  sharedPromise = (async () => {
    try {
      const res = await fetch('/api/shared.bin');
      if (!res.ok) return;
      const bytes = new Uint8Array(await res.arrayBuffer());
      if (bytes.byteLength !== (w.wasm_shared_bytes() >>> 0)) return;
      const ptr = w.wasm_alloc(bytes.byteLength);
      new Uint8Array(w.memory.buffer, ptr, bytes.byteLength).set(bytes);
      w.wasm_load_all_shared(ptr, bytes.byteLength);
      w.wasm_free(ptr);
      sharedReady = true;
    } catch {}
  })();
}

async function ensureSharedIfSlow(envId: string): Promise<void> {
  if (!sharedReady && sharedPromise && (envId.startsWith('Sokoban-') || envId.startsWith('Chess-'))) {
    await sharedPromise;
  }
}

const slots: (SlotInfo | null)[] = Array.from({ length: MAX_SLOTS }, () => null);
let lruClock = 0;

function totalSlotBytes(): number {
  let sum = 0;
  for (const s of slots) if (s) sum += s.bytes;
  return sum;
}

function freeSlot(w: OakWasm, slot: number): void {
  if (slots[slot]) {
    w.wasm_slot_free(slot);
    slots[slot] = null;
  }
}

function allocSlot(w: OakWasm, protectedSlot: number): number {
  for (let i = 0; i < MAX_SLOTS; i++) {
    if (!slots[i]) return i;
  }
  let victim = -1;
  let oldest = Infinity;
  for (let i = 0; i < MAX_SLOTS; i++) {
    if (i === protectedSlot) continue;
    const s = slots[i]!;
    if (!s.complete) continue;
    if (s.lastUsed < oldest) {
      oldest = s.lastUsed;
      victim = i;
    }
  }
  if (victim < 0) {
    for (let i = 0; i < MAX_SLOTS; i++) {
      if (i === protectedSlot) continue;
      if (slots[i]!.lastUsed < oldest) {
        oldest = slots[i]!.lastUsed;
        victim = i;
      }
    }
  }
  if (victim < 0) victim = 0;
  freeSlot(w, victim);
  return victim;
}

function enforceBudget(w: OakWasm, protectedSlot: number, secondProtected: number): void {
  while (totalSlotBytes() > WASM_SLOT_BUDGET) {
    let victim = -1;
    let oldest = Infinity;
    for (let i = 0; i < MAX_SLOTS; i++) {
      if (i === protectedSlot || i === secondProtected || !slots[i] || !slots[i]!.complete) continue;
      if (slots[i]!.lastUsed < oldest) {
        oldest = slots[i]!.lastUsed;
        victim = i;
      }
    }
    if (victim < 0) break;
    freeSlot(w, victim);
  }
}

function evalBlock(w: OakWasm, header: TapeHeader, decoder: EnvDecoder, blockIndex: number, maxStep: number): { from: number; count: number; buffer: ArrayBuffer; events: EventBlock } | null {
  const from = blockIndex * BLOCK_FRAMES;
  if (from > maxStep) return null;
  const count = Math.min(BLOCK_FRAMES, maxStep + 1 - from);
  const startStep = from > 0 ? from - 1 : 0;
  const need = from > 0 ? count + 1 : count;
  const emitted = w.wasm_eval_range(startStep, need);
  if (emitted < need) return null;
  const strideBytes = header.width * 4;
  const evalBase = w.wasm_eval_buf_ptr();
  const rawBytes = new Uint8Array(w.memory.buffer, evalBase, emitted * strideBytes);
  const blockBuf = (from > 0 ? rawBytes.slice(strideBytes, (1 + count) * strideBytes) : rawBytes.slice(0, count * strideBytes)).buffer;
  const prev = from > 0 ? frameOf(blockOf(rawBytes.slice(0, strideBytes).buffer), 0, from - 1, header) : null;
  const events = deriveBlock(blockOf(blockBuf), from, header, decoder, prev);
  return { from, count, buffer: blockBuf, events };
}

let yieldCallback: (() => void) | null = null;
const channel = new MessageChannel();
channel.port1.onmessage = () => {
  const fn = yieldCallback;
  yieldCallback = null;
  fn?.();
};

function scheduleYield(fn: () => void): void {
  yieldCallback = fn;
  channel.port2.postMessage(null);
}

function cancelRange(): void {
  rangeEpoch++;
  yieldCallback = null;
  blockQueue.length = 0;
  rangeRunning = false;
}

let rangeEpoch = 0;
let rangeRunning = false;
let currentOpId = 0;
let currentSlot = -1;
let currentHorizon = 0;
let currentLoaded = 0;
let currentHeader: TapeHeader | null = null;
let currentDecoder: EnvDecoder | null = null;
const blockQueue: number[] = [];

interface ActivePrefetch {
  key: string;
  slot: number;
  ctrl: AbortController;
  meta: { width: number; controls: number; keyStride: number; keyCount: number; horizon: number } | null;
  keyBuf: Uint8Array | null;
  loadedSteps: number;
  loadedKeys: number;
  promotedOpId: number;
  environment: EnvDescriptor | null;
  policy: Policy;
  seed: number;
  lane: number;
}

let activeAbort: AbortController | null = null;
let prefetchAbort: AbortController | null = null;
let activePrefetch: ActivePrefetch | null = null;
let prefetchQueue: PrefetchItem[] = [];
let prefetchRunning = false;

function cancelPrefetch(): void {
  prefetchQueue = [];
  if (prefetchAbort) {
    prefetchAbort.abort();
    prefetchAbort = null;
  }
  if (activePrefetch && activePrefetch.promotedOpId === 0) {
    activePrefetch.ctrl.abort();
    activePrefetch = null;
  }
  prefetchRunning = false;
}

function blockEndStep(blockIndex: number): number {
  return Math.min(currentHorizon, (blockIndex + 1) * BLOCK_FRAMES - 1);
}

function pumpBlocks(w: OakWasm, opId: number, immediateCount: number): void {
  if (opId !== currentOpId || !currentHeader || !currentDecoder || currentSlot < 0) return;
  const epoch = rangeEpoch;
  const runOne = (): boolean => {
    if (epoch !== rangeEpoch || opId !== currentOpId || !currentHeader || !currentDecoder || currentSlot < 0) {
      rangeRunning = false;
      return false;
    }
    let idx = -1;
    for (let i = 0; i < blockQueue.length; i++) {
      const bIdx = blockQueue[i]!;
      if (bIdx * BLOCK_FRAMES > currentHorizon) {
        blockQueue.splice(i, 1);
        i--;
        continue;
      }
      if (blockEndStep(bIdx) <= currentLoaded) {
        idx = i;
        break;
      }
    }
    if (idx < 0) {
      rangeRunning = false;
      return false;
    }
    const blockIndex = blockQueue.splice(idx, 1)[0]!;
    w.wasm_slot_select(currentSlot);
    const b = evalBlock(w, currentHeader, currentDecoder, blockIndex, currentHorizon);
    if (b) {
      self.postMessage(
        { type: 'block', opId, blockIndex, from: b.from, count: b.count, buffer: b.buffer, events: b.events },
        [b.buffer],
      );
    }
    return blockQueue.some((cand) => cand * BLOCK_FRAMES <= currentHorizon && blockEndStep(cand) <= currentLoaded);
  };
  const step = () => {
    if (runOne()) {
      scheduleYield(step);
    } else {
      rangeRunning = false;
      if (!activeAbort && blockQueue.length === 0 && prefetchQueue.length > 0) void drainPrefetch(w);
    }
  };
  if (immediateCount > 0) {
    rangeRunning = true;
    let more = false;
    for (let k = 0; k < immediateCount; k++) {
      more = runOne();
      if (!more) break;
    }
    if (more) {
      scheduleYield(step);
    } else {
      rangeRunning = false;
      if (!activeAbort && blockQueue.length === 0 && prefetchQueue.length > 0) void drainPrefetch(w);
    }
    return;
  }
  if (!rangeRunning) {
    rangeRunning = true;
    scheduleYield(step);
  }
}

function queueBlocks(w: OakWasm, opId: number, blocks: readonly number[], replace: boolean, immediateCount: number): void {
  if (replace) cancelRange();
  for (const b of blocks) {
    if (Number.isInteger(b) && b >= 0 && b * BLOCK_FRAMES <= currentHorizon && !blockQueue.includes(b)) {
      blockQueue.push(b);
    }
  }
  if (blockQueue.length > 0) pumpBlocks(w, opId, immediateCount);
}

function fulfillPending(w: OakWasm, opId: number): void {
  if (opId !== currentOpId || currentSlot < 0 || !currentHeader) return;
  if (blockQueue.length > 0) pumpBlocks(w, opId, rangeRunning ? 0 : Math.min(2, blockQueue.length));
}

class ByteQueue {
  buf = new Uint8Array(256 * 1024);
  head = 0;
  tail = 0;

  get length(): number {
    return this.tail - this.head;
  }

  push(chunk: Uint8Array): void {
    const len = this.tail - this.head;
    const need = len + chunk.byteLength;
    if (need > this.buf.byteLength) {
      let cap = this.buf.byteLength;
      while (cap < need) cap *= 2;
      const next = new Uint8Array(cap);
      if (len > 0) next.set(this.buf.subarray(this.head, this.tail), 0);
      this.buf = next;
      this.head = 0;
      this.tail = len;
    } else if (this.head > 0 && this.tail + chunk.byteLength > this.buf.byteLength) {
      this.buf.copyWithin(0, this.head, this.tail);
      this.head = 0;
      this.tail = len;
    }
    this.buf.set(chunk, this.tail);
    this.tail += chunk.byteLength;
  }

  consume(n: number): void {
    this.head += n;
    if (this.head === this.tail) {
      this.head = 0;
      this.tail = 0;
    }
  }
}

async function streamBundleIntoSlot(
  w: OakWasm,
  slot: number,
  url: string,
  expectedHash: bigint,
  signal: AbortSignal,
  restoreActiveSlot: () => void,
  onMeta: (width: number, controls: number, keyStride: number, keyCount: number, horizon: number, initBuf: ArrayBuffer) => void,
  onKeys: (loadedSteps: number, firstKeyIdx: number, count: number, keysBuf: ArrayBuffer) => void,
): Promise<{ width: number; controls: number; horizon: number; keyStride: number; keyCount: number }> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${(await res.text()).slice(0, 200)}`);
  if (!res.body) throw new Error('Readable stream unavailable');
  const reader = res.body.getReader();
  const q = new ByteQueue();
  let phase: 'header' | 'init' | 'chunks' | 'footer' | 'done' = 'header';
  let width = 0;
  let controls = 0;
  let horizon = 0;
  let keyStride = 1000;
  let keyCount = 0;
  let chunkCount = 0;
  let chunksRead = 0;
  let loadedSteps = 0;

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      if (value && value.byteLength > 0) q.push(value);

      let batchFirstKey = -1;
      let batchKeysCount = 0;
      const batchSlices: Uint8Array[] = [];
      let batchBytes = 0;

      for (;;) {
        if (phase === 'header') {
          if (q.length < HEADER_BYTES) break;
          const dv = new DataView(q.buf.buffer, q.buf.byteOffset + q.head, HEADER_BYTES);
          if (dv.getUint32(0, true) !== BUNDLE_MAGIC) throw new Error('Invalid bundle magic');
          horizon = dv.getUint32(16, true);
          width = dv.getUint32(20, true);
          controls = dv.getUint32(24, true);
          keyStride = dv.getUint32(40, true);
          keyCount = dv.getUint32(60, true);
          chunkCount = dv.getUint32(72, true);
          const ptr = getScratch(w, HEADER_BYTES);
          new Uint8Array(w.memory.buffer, ptr, HEADER_BYTES).set(q.buf.subarray(q.head, q.head + HEADER_BYTES));
          const gotWidth = w.wasm_slot_begin(slot, ptr, HEADER_BYTES);
          restoreActiveSlot();
          if (!gotWidth || gotWidth !== width) throw new Error('Incompatible bundle header');
          q.consume(HEADER_BYTES);
          phase = 'init';
        }
        if (phase === 'init') {
          const initBytes = width * 4;
          if (q.length < initBytes) break;
          const initBuf = q.buf.slice(q.head, q.head + initBytes).buffer;
          q.consume(initBytes);
          onMeta(width, controls, keyStride, keyCount, horizon, initBuf);
          phase = chunksRead < chunkCount ? 'chunks' : 'footer';
        }
        if (phase === 'chunks') {
          if (q.length < CHUNK_HEADER_BYTES) break;
          const dv = new DataView(q.buf.buffer, q.buf.byteOffset + q.head, CHUNK_HEADER_BYTES);
          const magic = dv.getUint32(0, true);
          const startStep = dv.getUint32(4, true);
          const nSteps = dv.getUint32(8, true);
          const payloadBytes = dv.getUint32(12, true);
          if (magic !== CHUNK_MAGIC) throw new Error('Invalid chunk magic');
          const fullChunk = CHUNK_HEADER_BYTES + payloadBytes;
          if (q.length < fullChunk) break;
          const ptr = getScratch(w, fullChunk);
          new Uint8Array(w.memory.buffer, ptr, fullChunk).set(q.buf.subarray(q.head, q.head + fullChunk));
          const newLoaded = w.wasm_slot_append_chunk(slot, ptr, fullChunk);
          if (newLoaded === 0xffffffff) throw new Error(`Corrupt chunk at step ${startStep}`);
          const endStep = startStep + nSteps;
          const keysInChunk = Math.floor(endStep / keyStride) - Math.floor(startStep / keyStride);
          const keyBytes = keysInChunk * width * 4;
          if (keysInChunk > 0) {
            const firstIdx = Math.floor(startStep / keyStride) + 1;
            if (batchFirstKey < 0) batchFirstKey = firstIdx;
            const keyStart = q.head + fullChunk - keyBytes;
            batchSlices.push(q.buf.slice(keyStart, keyStart + keyBytes));
            batchBytes += keyBytes;
            batchKeysCount += keysInChunk;
          }
          loadedSteps = newLoaded;
          chunksRead++;
          q.consume(fullChunk);
          if (chunksRead === chunkCount) phase = 'footer';
          continue;
        }
        if (phase === 'footer') {
          if (q.length < FOOTER_BYTES) break;
          const dv = new DataView(q.buf.buffer, q.buf.byteOffset + q.head, FOOTER_BYTES);
          if (dv.getUint32(0, true) !== FOOTER_MAGIC) throw new Error('Invalid bundle footer');
          const actualHash = (BigInt(dv.getUint32(8, true)) << 32n) | BigInt(dv.getUint32(4, true));
          if (expectedHash !== 0n && actualHash !== expectedHash) {
            throw new Error(`Reward hash mismatch (${actualHash.toString(16)} != ${expectedHash.toString(16)})`);
          }
          q.consume(FOOTER_BYTES);
          phase = 'done';
        }
        break;
      }

      if (batchBytes > 0) {
        const merged = new Uint8Array(batchBytes);
        let off = 0;
        for (const s of batchSlices) { merged.set(s, off); off += s.byteLength; }
        onKeys(loadedSteps, batchFirstKey, batchKeysCount, merged.buffer);
      } else if (loadedSteps > 0 && phase === 'chunks') {
        onKeys(loadedSteps, 0, 0, new ArrayBuffer(0));
      }

      if (phase === 'done') {
        void reader.cancel().catch(() => {});
        return { width, controls, horizon, keyStride, keyCount };
      }
      if (done) throw new Error('Truncated bundle stream');
    }
  } finally {
    try { reader.releaseLock(); } catch {}
  }
}

async function drainPrefetch(w: OakWasm): Promise<void> {
  if (prefetchRunning) return;
  prefetchRunning = true;
  while (prefetchQueue.length > 0) {
    if (activeAbort || blockQueue.length > 0 || rangeRunning) break;
    const item = prefetchQueue.shift()!;
    if (slots.some(s => s && s.key === item.key && s.complete)) continue;
    const ctrl = new AbortController();
    prefetchAbort = ctrl;
    const slot = allocSlot(w, currentSlot);
    const ap: ActivePrefetch = {
      key: item.key,
      slot,
      ctrl,
      meta: null,
      keyBuf: null,
      loadedSteps: 0,
      loadedKeys: 0,
      promotedOpId: 0,
      environment: null,
      policy: item.policy,
      seed: item.seed,
      lane: item.lane,
    };
    activePrefetch = ap;
    slots[slot] = {
      slot,
      key: item.key,
      complete: false,
      loadedSteps: 0,
      bytes: 0,
      lastUsed: ++lruClock,
      width: 0,
      controls: 0,
      horizon: item.horizon,
      keyStride: 1000,
      keyCount: 0,
    };
    try {
      await ensureSharedIfSlow(item.envId);
      if (ctrl.signal.aborted) { freeSlot(w, slot); break; }
      const url = `/api/runs/${encodeURIComponent(item.runId)}/replay/${item.lane}`;
      const expected = BigInt(`0x${item.expectedHash}`);
      const res = await streamBundleIntoSlot(
        w,
        slot,
        url,
        expected,
        ctrl.signal,
        () => {
          if (ap.promotedOpId > 0 && ap.promotedOpId === currentOpId) w.wasm_slot_select(slot);
          else if (currentSlot >= 0) w.wasm_slot_select(currentSlot);
        },
        (width, controls, keyStride, keyCount, horizon, initBuf) => {
          ap.meta = { width, controls, keyStride, keyCount, horizon };
          ap.keyBuf = new Uint8Array(keyCount * width * 4);
          ap.keyBuf.set(new Uint8Array(initBuf), 0);
          ap.loadedKeys = 1;
          if (ap.promotedOpId > 0 && ap.promotedOpId === currentOpId && ap.environment) {
            currentHorizon = horizon;
            currentHeader = {
              descriptor: { environment: ap.environment, seed: ap.seed, horizon, policy: ap.policy, lane: ap.lane, controls },
              offset: 0,
              width,
              frames: horizon + 1,
              blockFrames: BLOCK_FRAMES,
            };
            self.postMessage({ type: 'meta', opId: ap.promotedOpId, width, controls, keyStride, keyCount, horizon, buffer: initBuf }, [initBuf]);
          }
        },
        (loadedSteps, firstKeyIdx, count, keysBuf) => {
          ap.loadedSteps = loadedSteps;
          if (ap.keyBuf && ap.meta && count > 0) {
            ap.keyBuf.set(new Uint8Array(keysBuf), firstKeyIdx * ap.meta.width * 4);
            ap.loadedKeys = Math.max(ap.loadedKeys, firstKeyIdx + count);
          }
          if (ap.promotedOpId > 0 && ap.promotedOpId === currentOpId) {
            currentLoaded = loadedSteps;
            self.postMessage(
              { type: 'chunks', opId: ap.promotedOpId, loadedSteps, firstKeyIdx, count, buffer: keysBuf },
              keysBuf.byteLength > 0 ? [keysBuf] : [],
            );
            fulfillPending(w, ap.promotedOpId);
          }
        },
      );
      if (activePrefetch === ap) activePrefetch = null;
      if (prefetchAbort === ctrl) prefetchAbort = null;
      if (ap.promotedOpId > 0 && activeAbort === ctrl) activeAbort = null;
      const bytes = w.wasm_slot_bytes(slot);
      slots[slot] = {
        slot,
        key: item.key,
        complete: true,
        loadedSteps: res.horizon,
        bytes,
        lastUsed: ++lruClock,
        width: res.width,
        controls: res.controls,
        horizon: res.horizon,
        keyStride: res.keyStride,
        keyCount: res.keyCount,
      };
      enforceBudget(w, currentSlot, slot);
      if (ap.promotedOpId > 0 && ap.promotedOpId === currentOpId) {
        currentLoaded = res.horizon;
        self.postMessage({ type: 'complete', opId: ap.promotedOpId, loadedSteps: res.horizon });
        fulfillPending(w, ap.promotedOpId);
      } else if (ap.keyBuf && ap.meta) {
        const buf = ap.keyBuf.buffer as ArrayBuffer;
        self.postMessage(
          {
            type: 'prefetched',
            key: item.key,
            envId: item.envId,
            policy: item.policy,
            seed: item.seed,
            lane: item.lane,
            horizon: res.horizon,
            width: res.width,
            controls: res.controls,
            keyStride: res.keyStride,
            keyCount: res.keyCount,
            keysBuffer: buf,
          },
          [buf],
        );
      }
    } catch (error) {
      if (activePrefetch === ap) activePrefetch = null;
      if (prefetchAbort === ctrl) prefetchAbort = null;
      if (ap.promotedOpId > 0 && activeAbort === ctrl) activeAbort = null;
      freeSlot(w, slot);
      if (ap.promotedOpId > 0 && ap.promotedOpId === currentOpId) {
        if (currentSlot === slot) currentSlot = -1;
        if (!(error instanceof DOMException && error.name === 'AbortError')) {
          self.postMessage({ type: 'error', opId: ap.promotedOpId, message: error instanceof Error ? error.message : String(error) });
        }
      }
      if (ctrl.signal.aborted) break;
    }
  }
  prefetchRunning = false;
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;
  if (msg.type === 'init') {
    compiledModule = msg.module ?? null;
    await getWasm();
    return;
  }
  if (msg.type === 'probe_init') {
    const reqId: number = msg.reqId;
    const envId: string = msg.envId;
    const seed: number = msg.seed;
    const horizon: number = msg.horizon;
    try {
      const w = await getWasm();
      await ensureSharedIfSlow(envId);
      const envNum = resolveEnvNumId(w, envId);
      if (envNum < 0) {
        self.postMessage({ type: 'probe_init_res', reqId, ok: false });
        return;
      }
      const width = w.wasm_init_frame(envNum, seed, horizon);
      if (!width) {
        self.postMessage({ type: 'probe_init_res', reqId, ok: false });
        return;
      }
      const controls = w.wasm_controls();
      const buf = new Uint8Array(w.memory.buffer, w.wasm_eval_buf_ptr(), width * 4).slice().buffer;
      self.postMessage({ type: 'probe_init_res', reqId, ok: true, width, controls, buffer: buf }, [buf]);
    } catch {
      self.postMessage({ type: 'probe_init_res', reqId, ok: false });
    }
    return;
  }
  if (msg.type === 'cancel') {
    if (msg.opId === undefined || msg.opId === currentOpId) {
      cancelRange();
      if (activeAbort) {
        activeAbort.abort();
        activeAbort = null;
      }
    }
    return;
  }
  if (msg.type === 'prefetch') {
    const items: PrefetchItem[] = Array.isArray(msg.items) ? msg.items : [];
    const activeKey = activePrefetch && activePrefetch.promotedOpId === 0 ? activePrefetch.key : null;
    if (activeKey && !items.some(i => i.key === activeKey)) {
      cancelPrefetch();
    }
    prefetchQueue = activeKey && items.some(i => i.key === activeKey) ? items.filter(i => i.key !== activeKey) : items;
    if (!activeAbort && (prefetchQueue.length > 0)) {
      const w = await getWasm();
      if (!activeAbort) void drainPrefetch(w);
    }
    return;
  }
  if (msg.type === 'prefetch_front') {
    const item = msg.item as PrefetchItem | undefined;
    if (!item || slots.some(s => s && s.key === item.key && s.complete)) return;
    if (activePrefetch && activePrefetch.key === item.key) return;
    prefetchQueue = [item, ...prefetchQueue.filter(i => i.key !== item.key)].slice(0, 6);
    if (!activeAbort) {
      const w = await getWasm();
      if (!activeAbort) void drainPrefetch(w);
    }
    return;
  }
  if (msg.type === 'open') {
    cancelRange();
    const opId: number = msg.opId;
    const key: string = msg.key;
    const runId: string = msg.runId;
    const lane: number = msg.lane;
    const environment: EnvDescriptor = msg.environment;
    const policy: Policy = msg.policy;
    const seed: number = msg.seed;
    const horizon: number = msg.horizon;
    const expectedHash = BigInt(`0x${msg.expectedHash}`);
    const initialStep: number = Math.max(0, Math.min(horizon, Math.floor(msg.initialStep ?? 0)));
    const lookaheadBlocks: number = msg.windowBlocks ?? 8;
    const historyBlocks: number = msg.historyBlocks ?? 12;
    const needInit: boolean = Boolean(msg.needInit);

    const promoteCandidate = activePrefetch && activePrefetch.key === key && activePrefetch.promotedOpId === 0 ? activePrefetch : null;
    if (promoteCandidate) {
      prefetchQueue = [];
    } else {
      cancelPrefetch();
    }
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }

    currentOpId = opId;
    currentSlot = -1;
    currentLoaded = 0;
    currentHeader = null;
    currentHorizon = horizon;
    currentDecoder = sceneOf(environment).decoder;
    const anchorBlock = Math.floor(initialStep / BLOCK_FRAMES);
    if (anchorBlock > 0) blockQueue.push(anchorBlock - 1);
    blockQueue.push(anchorBlock);
    for (let k = 1; k < lookaheadBlocks; k++) {
      if ((anchorBlock + k) * BLOCK_FRAMES <= horizon) blockQueue.push(anchorBlock + k);
    }
    const histStart = Math.max(0, anchorBlock - historyBlocks);
    for (let b = histStart; b <= anchorBlock - 2; b++) blockQueue.push(b);

    let mySlot = -1;
    let myCtrl: AbortController | null = null;
    try {
      const w = await getWasm();
      if (opId !== currentOpId) return;
      await ensureSharedIfSlow(environment.envId);
      if (opId !== currentOpId) return;

      const warm = slots.find(s => s && s.key === key && s.complete);
      if (warm) {
        warm.lastUsed = ++lruClock;
        currentSlot = warm.slot;
        currentLoaded = warm.horizon;
        w.wasm_slot_select(warm.slot);
        currentHeader = {
          descriptor: { environment, seed, horizon, policy, lane, controls: warm.controls },
          offset: 0,
          width: warm.width,
          frames: horizon + 1,
          blockFrames: BLOCK_FRAMES,
        };
        if (needInit) {
          const emitted = w.wasm_eval_range(0, 1);
          if (emitted > 0) {
            const initBuf = new Uint8Array(w.memory.buffer, w.wasm_eval_buf_ptr(), warm.width * 4).slice().buffer;
            self.postMessage({ type: 'init', opId, width: warm.width, controls: warm.controls, buffer: initBuf }, [initBuf]);
          }
        }
        self.postMessage({ type: 'complete', opId, loadedSteps: warm.horizon });
        fulfillPending(w, opId);
        if (prefetchQueue.length > 0) void drainPrefetch(w);
        return;
      }

      if (promoteCandidate && activePrefetch === promoteCandidate && !promoteCandidate.ctrl.signal.aborted) {
        promoteCandidate.promotedOpId = opId;
        promoteCandidate.environment = environment;
        promoteCandidate.policy = policy;
        promoteCandidate.seed = seed;
        promoteCandidate.lane = lane;
        if (prefetchAbort === promoteCandidate.ctrl) prefetchAbort = null;
        activeAbort = promoteCandidate.ctrl;
        currentSlot = promoteCandidate.slot;
        currentLoaded = promoteCandidate.loadedSteps;
        w.wasm_slot_select(promoteCandidate.slot);
        if (promoteCandidate.meta && promoteCandidate.keyBuf) {
          const pm = promoteCandidate.meta;
          currentHorizon = pm.horizon;
          currentHeader = {
            descriptor: { environment, seed, horizon: pm.horizon, policy, lane, controls: pm.controls },
            offset: 0,
            width: pm.width,
            frames: pm.horizon + 1,
            blockFrames: BLOCK_FRAMES,
          };
          const rowBytes = pm.width * 4;
          const initSlice = promoteCandidate.keyBuf.slice(0, rowBytes).buffer;
          self.postMessage({ type: 'meta', opId, width: pm.width, controls: pm.controls, keyStride: pm.keyStride, keyCount: pm.keyCount, horizon: pm.horizon, buffer: initSlice }, [initSlice]);
          if (promoteCandidate.loadedSteps > 0) {
            const extraKeys = Math.max(0, promoteCandidate.loadedKeys - 1);
            const keysSlice = extraKeys > 0 ? promoteCandidate.keyBuf.slice(rowBytes, (1 + extraKeys) * rowBytes).buffer : new ArrayBuffer(0);
            self.postMessage(
              { type: 'chunks', opId, loadedSteps: promoteCandidate.loadedSteps, firstKeyIdx: 1, count: extraKeys, buffer: keysSlice },
              keysSlice.byteLength > 0 ? [keysSlice] : [],
            );
            fulfillPending(w, opId);
          }
        } else if (needInit) {
          const envNum = resolveEnvNumId(w, environment.envId);
          if (envNum >= 0) {
            const width = w.wasm_init_frame(envNum, seed, horizon);
            if (width > 0) {
              const controls = w.wasm_controls();
              const initBuf = new Uint8Array(w.memory.buffer, w.wasm_eval_buf_ptr(), width * 4).slice().buffer;
              self.postMessage({ type: 'init', opId, width, controls, buffer: initBuf }, [initBuf]);
            }
          }
        }
        return;
      }

      if (needInit) {
        const envNum = resolveEnvNumId(w, environment.envId);
        if (envNum >= 0) {
          const width = w.wasm_init_frame(envNum, seed, horizon);
          if (width > 0) {
            const controls = w.wasm_controls();
            const initBuf = new Uint8Array(w.memory.buffer, w.wasm_eval_buf_ptr(), width * 4).slice().buffer;
            self.postMessage({ type: 'init', opId, width, controls, buffer: initBuf }, [initBuf]);
          }
        }
      }

      const slot = allocSlot(w, -1);
      mySlot = slot;
      slots[slot] = {
        slot,
        key,
        complete: false,
        loadedSteps: 0,
        bytes: 0,
        lastUsed: ++lruClock,
        width: 0,
        controls: 0,
        horizon,
        keyStride: 1000,
        keyCount: 0,
      };
      currentSlot = slot;
      currentLoaded = 0;
      const ctrl = new AbortController();
      myCtrl = ctrl;
      activeAbort = ctrl;
      const url = `/api/runs/${encodeURIComponent(runId)}/replay/${lane}`;

      const res = await streamBundleIntoSlot(
        w,
        slot,
        url,
        expectedHash,
        ctrl.signal,
        () => { if (opId === currentOpId) w.wasm_slot_select(slot); },
        (width, controls, keyStride, keyCount, hzn, initBuf) => {
          if (opId !== currentOpId) return;
          currentHorizon = hzn;
          currentHeader = {
            descriptor: { environment, seed, horizon: hzn, policy, lane, controls },
            offset: 0,
            width,
            frames: hzn + 1,
            blockFrames: BLOCK_FRAMES,
          };
          self.postMessage({ type: 'meta', opId, width, controls, keyStride, keyCount, horizon: hzn, buffer: initBuf }, [initBuf]);
        },
        (loadedSteps, firstKeyIdx, count, keysBuf) => {
          if (opId !== currentOpId) return;
          currentLoaded = loadedSteps;
          self.postMessage(
            { type: 'chunks', opId, loadedSteps, firstKeyIdx, count, buffer: keysBuf },
            keysBuf.byteLength > 0 ? [keysBuf] : [],
          );
          fulfillPending(w, opId);
        },
      );

      if (activeAbort === ctrl) activeAbort = null;
      if (opId !== currentOpId) {
        freeSlot(w, slot);
        return;
      }
      const bytes = w.wasm_slot_bytes(slot);
      slots[slot] = {
        slot,
        key,
        complete: true,
        loadedSteps: res.horizon,
        bytes,
        lastUsed: ++lruClock,
        width: res.width,
        controls: res.controls,
        horizon: res.horizon,
        keyStride: res.keyStride,
        keyCount: res.keyCount,
      };
      currentLoaded = res.horizon;
      enforceBudget(w, slot, -1);
      self.postMessage({ type: 'complete', opId, loadedSteps: res.horizon });
      fulfillPending(w, opId);
      if (prefetchQueue.length > 0) void drainPrefetch(w);
    } catch (error) {
      if (activeAbort === myCtrl) activeAbort = null;
      if (mySlot >= 0) {
        const w = await getWasm().catch(() => null);
        if (w) freeSlot(w, mySlot);
        if (opId === currentOpId && currentSlot === mySlot) currentSlot = -1;
      }
      if (opId === currentOpId && !(error instanceof DOMException && error.name === 'AbortError')) {
        self.postMessage({ type: 'error', opId, message: error instanceof Error ? error.message : String(error) });
      }
    }
    return;
  }
  if (msg.type === 'jump') {
    if (msg.opId !== currentOpId) return;
    const w = await getWasm();
    if (msg.opId !== currentOpId) return;
    const list: number[] = Array.isArray(msg.blocks) ? msg.blocks : [];
    const immediateCount: number = typeof msg.immediateCount === 'number' ? msg.immediateCount : 2;
    queueBlocks(w, currentOpId, list, true, immediateCount);
    return;
  }
  if (msg.type === 'range') {
    if (msg.opId !== currentOpId) return;
    const w = await getWasm();
    if (msg.opId !== currentOpId) return;
    const list: number[] = Array.isArray(msg.blocks) ? msg.blocks : [];
    queueBlocks(w, currentOpId, list, false, 0);
  }
};
