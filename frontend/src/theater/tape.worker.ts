import { needsSharedTable, type EnvDescriptor } from '../data/envs';
import { HEALTH_ALIVE, POLICIES, type Policy } from '../data/layout';
import type { TapeHeader } from '../data/replay';
import { decoderFor } from '../scenes/table';
import { blockOf, deriveBlock, frameOf } from '../sim/events';
import type { EnvDecoder, EventBlock } from '../sim/types';
import { tickAccumulator } from './recording';

declare var self: Worker;

interface OakWasm {
  memory: WebAssembly.Memory;
  wasm_alloc(bytes: number): number;
  wasm_free(ptr: number): void;
  wasm_env_id_by_name(namePtr: number): number;
  wasm_shared_buffer(envId: number, bytes: number): number;
  wasm_init_frame(envId: number, seed: number, horizon: number): number;
  wasm_slot_begin(slot: number, hdrPtr: number, hdrLen: number): number;
  wasm_slot_append_chunk(slot: number, chunkPtr: number, chunkLen: number): number;
  wasm_slot_select(slot: number): number;
  wasm_slot_free(slot: number): void;
  wasm_slot_bytes(slot: number): number;
  wasm_slot_loaded(slot: number): number;
  wasm_eval_range(startStep: number, count: number): number;
  wasm_eval_buf_ptr(): number;
  wasm_scan_range(slot: number, startStep: number, count: number): number;
  wasm_scan_buf_ptr(): number;
  wasm_width(): number;
  wasm_controls(): number;
}

interface SlotInfo {
  slot: number;
  key: string;
  expectedHash: bigint;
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
const LOOKAHEAD_BLOCKS = 8;
const HISTORY_BLOCKS = 12;
const SCAN_SLICE_MS = 4;
const SCAN_FLUSH_MS = 150;
const HEADER_BYTES = 80;
const CHUNK_HEADER_BYTES = 16;
const FOOTER_BYTES = 16;
const BUNDLE_MAGIC = 0x424b414f;
const CHUNK_MAGIC = 0x4b48434f;
const FOOTER_MAGIC = 0x544f4f46;
const MAX_SLOTS = 8;
const WASM_SLOT_BUDGET = 200 * 1024 * 1024;

let wasmPromise: Promise<OakWasm> | null = null;
let wasmInstance: OakWasm | null = null;
let compiledModule: WebAssembly.Module | null = null;
const shared = new Map<string, { runId: string; ready: Promise<void> }>();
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
  if (wasmInstance) return wasmInstance;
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
    wasmInstance = w;
    return w;
  })();
  return wasmPromise;
}

async function ensureShared(w: OakWasm, envId: string, runId?: string): Promise<void> {
  if (!needsSharedTable(envId)) return;
  const family = envId.replace(/^(Chess|Sokoban)-.*/, '$1');
  const hit = shared.get(family);
  if (hit && (!runId || hit.runId === runId)) return hit.ready;
  if (!runId) throw new Error(`No active recording for ${envId}`);
  const env = resolveEnvNumId(w, envId);
  if (env < 0) throw new Error(`The replay module lacks ${envId}`);
  const ready = (async () => {
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/shared/${encodeURIComponent(envId)}`);
    if (!res.ok) throw new Error(`Missing ${envId} shared data for ${runId}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (shared.get(family)?.runId !== runId) return;
    const ptr = w.wasm_shared_buffer(env, bytes.byteLength);
    if (!ptr) throw new Error(`Shared table size mismatch for ${envId}`);
    new Uint8Array(w.memory.buffer, ptr, bytes.byteLength).set(bytes);
  })();
  shared.set(family, { runId, ready });
  try { await ready; } catch (error) {
    if (shared.get(family)?.ready === ready) shared.delete(family);
    throw error;
  }
}

const slots: (SlotInfo | null)[] = Array.from({ length: MAX_SLOTS }, () => null);

function completedSlot(key: string, hash: bigint): SlotInfo | undefined {
  return slots.find((s): s is SlotInfo => !!s && s.key === key && s.complete && s.expectedHash === hash);
}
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

function scanBlockEvents(w: OakWasm, slot: number, header: TapeHeader, decoder: EnvDecoder, blockIndex: number, maxStep: number): EventBlock | null {
  const from = blockIndex * BLOCK_FRAMES;
  if (from > maxStep) return null;
  const count = Math.min(BLOCK_FRAMES, maxStep + 1 - from);
  const startStep = from > 0 ? from - 1 : 0;
  const need = from > 0 ? count + 1 : count;
  const emitted = w.wasm_scan_range(slot, startStep, need);
  if (emitted < need) return null;
  const strideWords = header.width;
  const scanBase = w.wasm_scan_buf_ptr();
  const mem = w.memory.buffer;
  if (from > 0) {
    const prevBlock = { u32: new Uint32Array(mem, scanBase, strideWords), f32: new Float32Array(mem, scanBase, strideWords) };
    const prev = frameOf(prevBlock, 0, from - 1, header);
    const curOff = scanBase + strideWords * 4;
    const curBlock = { u32: new Uint32Array(mem, curOff, count * strideWords), f32: new Float32Array(mem, curOff, count * strideWords) };
    return deriveBlock(curBlock, from, header, decoder, prev);
  }
  const curBlock = { u32: new Uint32Array(mem, scanBase, count * strideWords), f32: new Float32Array(mem, scanBase, count * strideWords) };
  return deriveBlock(curBlock, from, header, decoder, null);
}

let currentOpId = 0;
let currentSlot = -1;
let currentHorizon = 0;
let currentLoaded = 0;
let currentAnchor = 0;
let currentHeader: TapeHeader | null = null;
let currentDecoder: EnvDecoder | null = null;
const sentBlocks = new Set<number>();

let scanEnabled = false;
let scanCursor = 0;
let scanTotalBlocks = 0;
let scanLastFlush = 0;
let scanAcc: ReturnType<typeof tickAccumulator> | null = null;
const derivedBlocks = new Set<number>();
let pendingEventBatch: Array<{ blockIndex: number; events: EventBlock }> = [];

let activeAbort: AbortController | null = null;
let prefetchAbort: AbortController | null = null;
let prefetchQueue: PrefetchItem[] = [];
let prefetchRunning = false;
let pumpScheduled = false;

function blockEndStep(blockIndex: number): number {
  return Math.min(currentHorizon, (blockIndex + 1) * BLOCK_FRAMES - 1);
}

function nextWantedBlock(): number {
  if (currentSlot < 0 || !currentHeader || !currentDecoder) return -1;
  const totalBlocks = Math.ceil((currentHorizon + 1) / BLOCK_FRAMES);
  const anchor = Math.max(0, Math.min(totalBlocks - 1, currentAnchor));
  const check = (b: number): boolean => b >= 0 && b < totalBlocks && !sentBlocks.has(b) && blockEndStep(b) <= currentLoaded;

  if (anchor > 0 && check(anchor - 1)) return anchor - 1;
  if (check(anchor)) return anchor;
  const aheadEnd = Math.min(totalBlocks, anchor + LOOKAHEAD_BLOCKS);
  for (let b = anchor + 1; b < aheadEnd; b++) {
    if (check(b)) return b;
  }
  const histStart = Math.max(0, anchor - HISTORY_BLOCKS);
  for (let b = histStart; b <= anchor - 2; b++) {
    if (check(b)) return b;
  }
  return -1;
}

function hasScanWork(): boolean {
  if (!scanEnabled || currentSlot < 0 || !currentHeader || !currentDecoder) return false;
  while (scanCursor < scanTotalBlocks && derivedBlocks.has(scanCursor)) scanCursor++;
  return scanCursor < scanTotalBlocks && blockEndStep(scanCursor) <= currentLoaded;
}

function flushScanBatch(opId: number, done: boolean): void {
  if (!scanAcc) return;
  if (pendingEventBatch.length === 0 && !done) return;
  const batch = pendingEventBatch;
  pendingEventBatch = [];
  const transfer: Transferable[] = [];
  for (const item of batch) {
    transfer.push(item.events.steps.buffer, item.events.kinds.buffer, item.events.cellX.buffer, item.events.cellY.buffer, item.events.values.buffer);
  }
  self.postMessage({ type: 'events_batch', opId, blocks: batch, ticks: scanAcc.ticks(), done }, transfer);
  scanLastFlush = performance.now();
}

function emitOneBlock(w: OakWasm): boolean {
  if (currentSlot < 0 || !currentHeader || !currentDecoder) return false;
  const opId = currentOpId;
  const blockIndex = nextWantedBlock();
  if (blockIndex < 0) return false;
  try {
    w.wasm_slot_select(currentSlot);
    const b = evalBlock(w, currentHeader, currentDecoder, blockIndex, currentHorizon);
    if (!b) return false;
    sentBlocks.add(blockIndex);
    if (scanAcc && !derivedBlocks.has(blockIndex)) {
      derivedBlocks.add(blockIndex);
      scanAcc.add(b.events);
    }
    self.postMessage(
      { type: 'block', opId, blockIndex, from: b.from, count: b.count, buffer: b.buffer, events: b.events },
      [b.buffer],
    );
    return true;
  } catch (error) {
    if (opId === currentOpId) {
      self.postMessage({ type: 'error', opId, message: error instanceof Error ? error.message : String(error) });
    }
    return false;
  }
}

function runScanSlice(w: OakWasm): boolean {
  if (!hasScanWork() || !currentHeader || !currentDecoder || !scanAcc) return false;
  const opId = currentOpId;
  const t0 = performance.now();
  while (scanCursor < scanTotalBlocks && blockEndStep(scanCursor) <= currentLoaded) {
    if (derivedBlocks.has(scanCursor)) {
      scanCursor++;
      continue;
    }
    const bIdx = scanCursor++;
    const events = scanBlockEvents(w, currentSlot, currentHeader, currentDecoder, bIdx, currentHorizon);
    if (!events) break;
    derivedBlocks.add(bIdx);
    scanAcc.add(events);
    pendingEventBatch.push({ blockIndex: bIdx, events });
    if (performance.now() - t0 >= SCAN_SLICE_MS) break;
  }
  while (scanCursor < scanTotalBlocks && derivedBlocks.has(scanCursor)) scanCursor++;
  const finished = scanCursor >= scanTotalBlocks && currentLoaded >= currentHorizon;
  if (finished) {
    scanEnabled = false;
    flushScanBatch(opId, true);
    return false;
  }
  if (performance.now() - scanLastFlush >= SCAN_FLUSH_MS) {
    flushScanBatch(opId, false);
  }
  return hasScanWork();
}

const channel = new MessageChannel();
channel.port1.onmessage = () => {
  pumpScheduled = false;
  const w = wasmInstance;
  if (!w) return;
  try {
    if (nextWantedBlock() >= 0) {
      const needPair = currentAnchor > 0 && !sentBlocks.has(currentAnchor) && !sentBlocks.has(currentAnchor - 1) && blockEndStep(currentAnchor) <= currentLoaded;
      if (needPair) {
        emitOneBlock(w);
        if (nextWantedBlock() === currentAnchor) emitOneBlock(w);
      } else {
        emitOneBlock(w);
      }
      if (nextWantedBlock() >= 0 || hasScanWork()) {
        schedulePump();
      } else if (!activeAbort && prefetchQueue.length > 0) {
        void drainPrefetch(w);
      }
      return;
    }
    if (!activeAbort && prefetchQueue.length > 0 && !prefetchRunning) {
      void drainPrefetch(w);
    }
    if (hasScanWork()) {
      if (runScanSlice(w) || nextWantedBlock() >= 0) {
        schedulePump();
      }
    }
  } catch (error) {
    if (currentOpId > 0) {
      self.postMessage({ type: 'error', opId: currentOpId, message: error instanceof Error ? error.message : String(error) });
    }
  }
};

function schedulePump(): void {
  if (pumpScheduled) return;
  pumpScheduled = true;
  channel.port2.postMessage(null);
}

function cancelPrefetch(): void {
  prefetchQueue = [];
  if (prefetchAbort) {
    prefetchAbort.abort();
    prefetchAbort = null;
  }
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
  target: Pick<PrefetchItem, 'envId' | 'seed' | 'policy' | 'horizon'>,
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
          if (dv.getUint32(4, true) !== resolveEnvNumId(w, target.envId) || POLICIES[dv.getUint32(8, true)] !== target.policy ||
              dv.getUint32(12, true) !== target.seed || horizon !== target.horizon || dv.getBigUint64(48, true) !== expectedHash) {
            throw new Error('Replay does not match the requested recording');
          }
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
          if (dv.getUint32(12, true) !== HEALTH_ALIVE || loadedSteps !== horizon) throw new Error('Incomplete or unhealthy replay');
          const actualHash = dv.getBigUint64(4, true);
          if (actualHash !== expectedHash) {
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
  try {
    while (prefetchQueue.length > 0) {
      if (activeAbort || nextWantedBlock() >= 0) break;
      const item = prefetchQueue.shift()!;
      const expected = BigInt(`0x${item.expectedHash}`);
      if (completedSlot(item.key, expected)) continue;
      const ctrl = new AbortController();
      prefetchAbort = ctrl;
      const slot = allocSlot(w, currentSlot);
      const entry: SlotInfo = {
        slot,
        key: item.key,
        expectedHash: expected,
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
      slots[slot] = entry;
      let keyBuf: Uint8Array | null = null;
      let metaWidth = 0;
      try {
        await ensureShared(w, item.envId);
        if (ctrl.signal.aborted) { if (slots[slot] === entry) freeSlot(w, slot); break; }
        const url = `/api/runs/${encodeURIComponent(item.runId)}/replay/${item.lane}`;
        const res = await streamBundleIntoSlot(
          w,
          slot,
          url,
          item,
          expected,
          ctrl.signal,
          () => { if (currentSlot >= 0) w.wasm_slot_select(currentSlot); },
          (width, _controls, _keyStride, keyCount, _horizon, initBuf) => {
            metaWidth = width;
            keyBuf = new Uint8Array(keyCount * width * 4);
            keyBuf.set(new Uint8Array(initBuf), 0);
          },
          (_loadedSteps, firstKeyIdx, count, keysBuf) => {
            if (keyBuf && metaWidth > 0 && count > 0) {
              keyBuf.set(new Uint8Array(keysBuf), firstKeyIdx * metaWidth * 4);
            }
          },
        );
        if (prefetchAbort === ctrl) prefetchAbort = null;
        const bytes = w.wasm_slot_bytes(slot);
        slots[slot] = {
          slot,
          key: item.key,
          expectedHash: expected,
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
        if (keyBuf) {
          const buf = (keyBuf as Uint8Array).buffer as ArrayBuffer;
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
      } catch {
        if (prefetchAbort === ctrl) prefetchAbort = null;
        if (slots[slot] === entry) freeSlot(w, slot);
        if (ctrl.signal.aborted) break;
      }
    }
  } finally {
    prefetchRunning = false;
  }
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
      await ensureShared(w, envId);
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
      currentOpId = 0;
      currentSlot = -1;
      currentHeader = null;
      sentBlocks.clear();
      scanEnabled = false;
      scanAcc = null;
      derivedBlocks.clear();
      pendingEventBatch = [];
      if (activeAbort) {
        activeAbort.abort();
        activeAbort = null;
      }
    }
    return;
  }
  if (msg.type === 'prefetch') {
    const items: PrefetchItem[] = Array.isArray(msg.items) ? msg.items : [];
    prefetchQueue = items;
    if (!activeAbort && nextWantedBlock() < 0 && prefetchQueue.length > 0) {
      const w = await getWasm();
      if (!activeAbort && nextWantedBlock() < 0) void drainPrefetch(w);
    }
    return;
  }
  if (msg.type === 'prefetch_front') {
    const item = msg.item as PrefetchItem | undefined;
    if (!item || completedSlot(item.key, BigInt(`0x${item.expectedHash}`))) return;
    prefetchQueue = [item, ...prefetchQueue.filter(i => i.key !== item.key)].slice(0, 6);
    if (!activeAbort && nextWantedBlock() < 0) {
      const w = await getWasm();
      if (!activeAbort && nextWantedBlock() < 0) void drainPrefetch(w);
    }
    return;
  }
  if (msg.type === 'evict') {
    if (msg.opId !== currentOpId) return;
    const list: number[] = Array.isArray(msg.blocks) ? msg.blocks : [];
    for (const b of list) sentBlocks.delete(b);
    return;
  }
  if (msg.type === 'focus') {
    if (msg.opId !== currentOpId) return;
    const anchor = Math.max(0, Math.floor(msg.anchor ?? 0));
    currentAnchor = anchor;
    if (msg.force) {
      sentBlocks.delete(anchor);
      if (anchor > 0) sentBlocks.delete(anchor - 1);
    }
    if (prefetchAbort && nextWantedBlock() >= 0) {
      prefetchAbort.abort();
      prefetchAbort = null;
    }
    if (wasmInstance && (nextWantedBlock() >= 0 || hasScanWork())) {
      schedulePump();
    }
    return;
  }
  if (msg.type === 'open') {
    cancelPrefetch();
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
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
    const needInit: boolean = Boolean(msg.needInit);
    const skipScan: boolean = Boolean(msg.skipScan);

    currentOpId = opId;
    currentSlot = -1;
    currentLoaded = 0;
    currentHeader = null;
    currentHorizon = horizon;
    currentDecoder = decoderFor(environment);
    currentAnchor = Math.floor(initialStep / BLOCK_FRAMES);
    sentBlocks.clear();
    derivedBlocks.clear();
    pendingEventBatch = [];
    scanTotalBlocks = Math.ceil((horizon + 1) / BLOCK_FRAMES);
    scanCursor = 0;
    scanEnabled = !skipScan;
    scanAcc = skipScan ? null : tickAccumulator(horizon + 1);
    scanLastFlush = performance.now();

    let mySlot = -1;
    let myEntry: SlotInfo | null = null;
    let myCtrl: AbortController | null = null;
    try {
      const w = await getWasm();
      if (opId !== currentOpId) return;
      await ensureShared(w, environment.envId, runId);
      if (opId !== currentOpId) return;

      const warm = completedSlot(key, expectedHash);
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
        schedulePump();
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
      myEntry = {
        slot,
        key,
        expectedHash,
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
      slots[slot] = myEntry;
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
        { envId: environment.envId, seed, policy, horizon },
        expectedHash,
        ctrl.signal,
        () => { if (opId === currentOpId) w.wasm_slot_select(slot); },
        (width, controls, keyStride, keyCount, hzn, initBuf) => {
          if (opId !== currentOpId) return;
          currentHorizon = hzn;
          scanTotalBlocks = Math.ceil((hzn + 1) / BLOCK_FRAMES);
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
          if (nextWantedBlock() >= 0 || hasScanWork()) schedulePump();
        },
      );

      if (activeAbort === ctrl) activeAbort = null;
      if (opId !== currentOpId) {
        if (slots[slot] === myEntry) freeSlot(w, slot);
        return;
      }
      const bytes = w.wasm_slot_bytes(slot);
      slots[slot] = {
        slot,
        key,
        expectedHash,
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
      if (nextWantedBlock() >= 0 || hasScanWork()) schedulePump();
      else if (prefetchQueue.length > 0) void drainPrefetch(w);
    } catch (error) {
      if (activeAbort === myCtrl) activeAbort = null;
      if (mySlot >= 0) {
        const w = wasmInstance ?? await getWasm().catch(() => null);
        if (w && slots[mySlot] === myEntry) freeSlot(w, mySlot);
        if (opId === currentOpId && currentSlot === mySlot) currentSlot = -1;
      }
      if (opId === currentOpId && !(error instanceof DOMException && error.name === 'AbortError')) {
        self.postMessage({ type: 'error', opId, message: error instanceof Error ? error.message : String(error) });
      }
    }
  }
};
