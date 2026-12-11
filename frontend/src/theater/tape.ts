import type { EnvDescriptor } from '../data/envs';
import type { Policy } from '../data/layout';
import type { TapeHeader } from '../data/replay';
import { sceneOf } from '../scenes/table';
import { blockOf, frameOf, type Block } from '../sim/events';
import { emptyStream, NO_EVENTS, SIM_EVENT_TYPES, type EnvDecoder, type EnvFrame, type EnvGeometry, type EventStream, type SimEvent } from '../sim/types';
import { tickAccumulator, type Tick } from './recording';

export const WINDOW_BLOCKS = 32;
const KEEP_BEHIND_BLOCKS = 14;
const KEEP_AHEAD_BLOCKS = 20;
const KEYFRAME_CACHE_MAX = 256;
const INIT_CACHE_MAX = 512;
const EVENT_CACHE_MAX = 64;
const BLOCK_FRAMES = 256;
const DEFAULT_KEY_STRIDE = 1000;

export interface Tape {
  readonly environment: EnvDescriptor;
  readonly seed: number;
  readonly decoder: EnvDecoder;
  readonly geometry: EnvGeometry | null;
  readonly events: EventStream;
  readonly frameCount: number;
  readonly ticks: Tick[];
  readonly error: Error | null;
  onChange: () => void;
  hasFrame(index: number): boolean;
  frameAt(index: number): EnvFrame;
  scrubFrame(step: number): EnvFrame | null;
  eventsAt(step: number): SimEvent[];
  follow(position: number): void;
  seek(position: number, dragging?: boolean): void;
  nudge(position: number): void;
  drop(): void;
}

export interface BundleRef {
  runId: string;
  lane: number;
  key: string;
  envId?: string;
  policy?: Policy;
  seed?: number;
  horizon?: number;
  expectedHash?: string;
}

interface InitEntry {
  width: number;
  controls: number;
  header: TapeHeader;
  initial: EnvFrame;
  geometry: EnvGeometry;
}

interface KeyframeStore {
  header: TapeHeader;
  keyStride: number;
  keyCount: number;
  keyBlock: Block;
  keyBytes: Uint8Array;
  loadedKeys: number;
  loadedSteps: number;
  complete: boolean;
  initial: EnvFrame;
  geometry: EnvGeometry;
}

interface CachedEvents {
  stream: EventStream;
  ticks: Tick[];
  complete: boolean;
}

const initCache = new Map<string, InitEntry>();
const keyframeCache = new Map<string, KeyframeStore>();
const eventCache = new Map<string, CachedEvents>();
const envById = new Map<string, EnvDescriptor>();

export function bundleKey(runId: string, envId: string, policy: Policy, seed: number, horizon: number, hash: bigint): string {
  return `${runId}:${envId}:${policy}:${seed}:${horizon}:${hash.toString(16)}`;
}

function initKey(envId: string, seed: number, horizon: number): string {
  return `${envId}:${seed}:${horizon}`;
}

function putInit(key: string, entry: InitEntry): void {
  if (initCache.has(key)) initCache.delete(key);
  while (initCache.size >= INIT_CACHE_MAX) {
    const oldest = initCache.keys().next().value;
    if (oldest === undefined) break;
    initCache.delete(oldest);
  }
  initCache.set(key, entry);
}

function putKeyframes(key: string, store: KeyframeStore): void {
  if (keyframeCache.has(key)) keyframeCache.delete(key);
  while (keyframeCache.size >= KEYFRAME_CACHE_MAX) {
    const oldest = keyframeCache.keys().next().value;
    if (oldest === undefined) break;
    keyframeCache.delete(oldest);
  }
  keyframeCache.set(key, store);
}

function putEvents(key: string, entry: CachedEvents): void {
  if (eventCache.has(key)) eventCache.delete(key);
  while (eventCache.size >= EVENT_CACHE_MAX) {
    const oldest = eventCache.keys().next().value;
    if (oldest === undefined) break;
    eventCache.delete(oldest);
  }
  eventCache.set(key, entry);
}

let wasmModulePromise: Promise<WebAssembly.Module> | null = null;
function getCompiledWasm(): Promise<WebAssembly.Module> {
  wasmModulePromise ??= WebAssembly.compileStreaming(fetch('/oak.wasm', { cache: 'no-cache' })).catch(async () =>
    WebAssembly.compile(await (await fetch('/oak.wasm', { cache: 'no-cache' })).arrayBuffer()),
  );
  return wasmModulePromise;
}

let decoderWorker: Worker | null = null;
let nextOpId = 1;
let nextProbeId = 1;
let activeHandler: ((msg: any) => void) | null = null;
let activeFail: ((err: Error) => void) | null = null;
const probeWaiters = new Map<number, (res: { width: number; controls: number; buffer: ArrayBuffer } | null) => void>();
const inFlightProbes = new Map<string, Promise<EnvGeometry | null>>();
const workerBootStamp = Date.now();

function handlePrefetched(m: any): void {
  const env = envById.get(m.envId);
  if (!env) return;
  const decoder = sceneOf(env).decoder;
  const header: TapeHeader = {
    descriptor: { environment: env, seed: m.seed, horizon: m.horizon, policy: m.policy, lane: m.lane, controls: m.controls },
    offset: 0,
    width: m.width,
    frames: m.horizon + 1,
    blockFrames: BLOCK_FRAMES,
  };
  const keyBlock = blockOf(m.keysBuffer);
  const initial = frameOf(keyBlock, 0, 0, header);
  const geometry = decoder.geometry(header.descriptor, initial);
  putInit(initKey(env.envId, m.seed, m.horizon), { width: m.width, controls: m.controls, header, initial, geometry });
  putKeyframes(m.key, {
    header,
    keyStride: m.keyStride,
    keyCount: m.keyCount,
    keyBlock,
    keyBytes: new Uint8Array(m.keysBuffer),
    loadedKeys: m.keyCount,
    loadedSteps: m.horizon,
    complete: true,
    initial,
    geometry,
  });
}

function resetWorker(reason: string): void {
  if (decoderWorker) {
    decoderWorker.terminate();
    decoderWorker = null;
  }
  for (const [, waiter] of probeWaiters) waiter(null);
  probeWaiters.clear();
  activeFail?.(new Error(reason));
}

function ensureWorker(): Worker {
  if (!decoderWorker) {
    decoderWorker = new Worker(`/workers/tape.worker.js?b=${workerBootStamp}`, { type: 'module' });
    decoderWorker.onmessage = (ev: MessageEvent) => {
      if (ev.data?.type === 'probe_init_res') {
        const waiter = probeWaiters.get(ev.data.reqId);
        if (waiter) {
          probeWaiters.delete(ev.data.reqId);
          waiter(ev.data.ok ? { width: ev.data.width, controls: ev.data.controls, buffer: ev.data.buffer } : null);
        }
        return;
      }
      if (ev.data?.type === 'prefetched') {
        handlePrefetched(ev.data);
        return;
      }
      activeHandler?.(ev.data);
    };
    decoderWorker.onerror = (ev: ErrorEvent) => {
      resetWorker(ev.message || 'Replay worker crashed');
    };
    decoderWorker.onmessageerror = () => {
      resetWorker('Replay worker message deserialization failed');
    };
    void getCompiledWasm().then((module) => {
      decoderWorker?.postMessage({ type: 'init', module });
    }).catch(() => {});
  }
  return decoderWorker;
}

void getCompiledWasm().catch(() => {});

export function requestInitGeometry(environment: EnvDescriptor, seed: number, horizon: number): Promise<EnvGeometry | null> {
  const iKey = initKey(environment.envId, seed, horizon);
  const hit = initCache.get(iKey);
  if (hit) return Promise.resolve(hit.geometry);
  const existing = inFlightProbes.get(iKey);
  if (existing) return existing;
  const worker = ensureWorker();
  const reqId = nextProbeId++;
  const promise = new Promise<EnvGeometry | null>((resolve) => {
    probeWaiters.set(reqId, (res) => {
      if (!res) {
        resolve(null);
        return;
      }
      const decoder = sceneOf(environment).decoder;
      const header: TapeHeader = {
        descriptor: { environment, seed, horizon, policy: 'oak', lane: 0, controls: res.controls },
        offset: 0,
        width: res.width,
        frames: horizon + 1,
        blockFrames: BLOCK_FRAMES,
      };
      const initial = frameOf(blockOf(res.buffer), 0, 0, header);
      const geometry = decoder.geometry(header.descriptor, initial);
      putInit(iKey, { width: res.width, controls: res.controls, header, initial, geometry });
      resolve(geometry);
    });
    worker.postMessage({ type: 'probe_init', reqId, envId: environment.envId, seed, horizon });
  }).finally(() => {
    if (inFlightProbes.get(iKey) === promise) inFlightProbes.delete(iKey);
  });
  inFlightProbes.set(iKey, promise);
  return promise;
}

let prewarmEpoch = 0;
let lastPrewarmAt = 0;
let pendingPrewarmTimer = 0;
let queuedPrewarmItems: readonly BundleRef[] = [];

function flushServerPrewarm(): void {
  pendingPrewarmTimer = 0;
  const items = queuedPrewarmItems;
  if (items.length === 0) return;
  lastPrewarmAt = performance.now();
  const epoch = ++prewarmEpoch;
  void fetch('/api/prewarm', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ epoch, items: items.slice(0, 12).map((i) => ({ runId: i.runId, lane: i.lane })) }),
  }).catch(() => {});
}

export function prewarmBundles(items: readonly BundleRef[]): void {
  const worker = ensureWorker();
  const missing = items.filter((item) => !keyframeCache.get(item.key)?.complete);
  if (missing.length > 0) {
    queuedPrewarmItems = missing;
    const now = performance.now();
    if (now - lastPrewarmAt >= 50) {
      if (pendingPrewarmTimer) { clearTimeout(pendingPrewarmTimer); pendingPrewarmTimer = 0; }
      flushServerPrewarm();
    } else if (!pendingPrewarmTimer) {
      pendingPrewarmTimer = window.setTimeout(flushServerPrewarm, 50);
    }
  }
  const workerPrefetch = items
    .filter((i) => i.envId && i.policy && i.seed !== undefined && i.horizon !== undefined && i.expectedHash)
    .slice(0, 3)
    .map((i) => ({
      runId: i.runId,
      lane: i.lane,
      key: i.key,
      envId: i.envId!,
      policy: i.policy!,
      seed: i.seed!,
      horizon: i.horizon!,
      expectedHash: i.expectedHash!,
    }));
  if (workerPrefetch.length > 0) {
    worker.postMessage({ type: 'prefetch', items: workerPrefetch });
  }
}

let boostTimer = 0;
export function boostBundle(item: BundleRef, immediate = false): void {
  const worker = ensureWorker();
  if (keyframeCache.get(item.key)?.complete) return;
  const fire = () => {
    void fetch('/api/prewarm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items: [{ runId: item.runId, lane: item.lane }] }),
    }).catch(() => {});
    if (item.envId && item.policy && item.seed !== undefined && item.horizon !== undefined && item.expectedHash) {
      worker.postMessage({
        type: 'prefetch_front',
        item: {
          runId: item.runId,
          lane: item.lane,
          key: item.key,
          envId: item.envId,
          policy: item.policy,
          seed: item.seed,
          horizon: item.horizon,
          expectedHash: item.expectedHash,
        },
      });
    }
  };
  if (boostTimer) { clearTimeout(boostTimer); boostTimer = 0; }
  if (immediate) {
    fire();
    return;
  }
  boostTimer = window.setTimeout(() => {
    boostTimer = 0;
    fire();
  }, 25);
}

export function openTape(
  runId: string,
  lane: number,
  environment: EnvDescriptor,
  seed: number,
  horizon: number,
  hash: bigint,
  policy: Policy = 'oak',
  initialStep = 0,
): Tape {
  envById.set(environment.envId, environment);
  const worker = ensureWorker();
  const opId = nextOpId++;
  const key = bundleKey(runId, environment.envId, policy, seed, horizon, hash);
  const iKey = initKey(environment.envId, seed, horizon);
  const decoder = sceneOf(environment).decoder;

  let header: TapeHeader | null = null;
  let initial: EnvFrame | null = null;
  let geometry: EnvGeometry | null = null;
  let keyStore: KeyframeStore | null = null;
  let workerLoadedSteps = 0;
  let error: Error | null = null;
  let closed = false;
  const cachedEvents = eventCache.get(key);
  let stream: EventStream = cachedEvents ? cachedEvents.stream : emptyStream(BLOCK_FRAMES);
  let accumulator: ReturnType<typeof tickAccumulator> | null = null;
  let ticks: Tick[] = cachedEvents ? cachedEvents.ticks : [];
  let targetBlock = Math.floor(Math.max(0, initialStep) / BLOCK_FRAMES);
  let lastForceAnchor = -1;
  let lastForceAt = 0;

  const blocks = new Map<number, Block>();
  let rafId = 0;

  let handle: Tape;

  const flushNotify = () => {
    rafId = 0;
    if (!closed) handle.onChange();
  };

  const notify = (immediate = false) => {
    if (closed) return;
    if (immediate) {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      flushNotify();
      return;
    }
    if (!rafId) rafId = requestAnimationFrame(flushNotify);
  };

  const cachedKf = keyframeCache.get(key);
  const cachedInit = initCache.get(iKey);
  if (cachedKf) {
    keyStore = cachedKf;
    header = {
      ...cachedKf.header,
      descriptor: { ...cachedKf.header.descriptor, lane, policy },
    };
    initial = cachedKf.initial;
    geometry = cachedKf.geometry;
    accumulator = tickAccumulator(header.frames);
  } else if (cachedInit) {
    header = {
      ...cachedInit.header,
      descriptor: { ...cachedInit.header.descriptor, lane, policy },
    };
    initial = cachedInit.initial;
    geometry = cachedInit.geometry;
    accumulator = tickAccumulator(header.frames);
  }

  const trim = (anchor: number) => {
    const keepFrom = Math.max(0, anchor - KEEP_BEHIND_BLOCKS);
    const keepTo = anchor + KEEP_AHEAD_BLOCKS;
    const evicted: number[] = [];
    for (const block of blocks.keys()) {
      if (block !== 0 && (block < keepFrom || block >= keepTo)) {
        blocks.delete(block);
        evicted.push(block);
      }
    }
    if (evicted.length > 0 && !closed && decoderWorker === worker) {
      worker.postMessage({ type: 'evict', opId, blocks: evicted });
    }
  };

  const applyInitBuffer = (width: number, controls: number, buffer: ArrayBuffer) => {
    const nextHeader: TapeHeader = {
      descriptor: { environment, seed, horizon, policy, lane, controls },
      offset: 0,
      width,
      frames: horizon + 1,
      blockFrames: BLOCK_FRAMES,
    };
    const initBlock = blockOf(buffer);
    const nextInitial = frameOf(initBlock, 0, 0, nextHeader);
    const nextGeometry = decoder.geometry(nextHeader.descriptor, nextInitial);
    putInit(iKey, { width, controls, header: nextHeader, initial: nextInitial, geometry: nextGeometry });
    header = nextHeader;
    initial = nextInitial;
    geometry = nextGeometry;
    accumulator ??= tickAccumulator(nextHeader.frames);
  };

  const handler = (m: any) => {
    if (closed || m.opId !== opId) return;
    if (m.type === 'init') {
      if (!geometry) {
        applyInitBuffer(m.width, m.controls, m.buffer);
        notify(true);
      }
    } else if (m.type === 'meta') {
      if (!geometry) applyInitBuffer(m.width, m.controls, m.buffer);
      if (!keyStore || !keyStore.complete) {
        const keyStride = m.keyStride || DEFAULT_KEY_STRIDE;
        const keyCount = m.keyCount || Math.floor(horizon / keyStride) + 1;
        const totalKeyBytes = keyCount * m.width * 4;
        const arrBuf = new ArrayBuffer(totalKeyBytes);
        const bytes = new Uint8Array(arrBuf);
        bytes.set(new Uint8Array(m.buffer), 0);
        const kb = blockOf(arrBuf);
        const h: TapeHeader = header ?? {
          descriptor: { environment, seed, horizon, policy, lane, controls: m.controls },
          offset: 0,
          width: m.width,
          frames: horizon + 1,
          blockFrames: BLOCK_FRAMES,
        };
        const initFrame = initial ?? frameOf(kb, 0, 0, h);
        const geom = geometry ?? decoder.geometry(h.descriptor, initFrame);
        keyStore = {
          header: h,
          keyStride,
          keyCount,
          keyBlock: kb,
          keyBytes: bytes,
          loadedKeys: 1,
          loadedSteps: 0,
          complete: false,
          initial: initFrame,
          geometry: geom,
        };
        putKeyframes(key, keyStore);
      }
      notify(true);
    } else if (m.type === 'chunks') {
      workerLoadedSteps = Math.max(workerLoadedSteps, m.loadedSteps);
      if (keyStore) {
        keyStore.loadedSteps = Math.max(keyStore.loadedSteps, m.loadedSteps);
        if (m.count > 0 && m.buffer && m.buffer.byteLength > 0) {
          const offset = m.firstKeyIdx * keyStore.header.width * 4;
          if (offset + m.buffer.byteLength <= keyStore.keyBytes.byteLength) {
            keyStore.keyBytes.set(new Uint8Array(m.buffer), offset);
            keyStore.loadedKeys = Math.max(keyStore.loadedKeys, m.firstKeyIdx + m.count);
          }
        }
      }
      notify(false);
    } else if (m.type === 'complete') {
      workerLoadedSteps = Math.max(workerLoadedSteps, m.loadedSteps);
      if (keyStore) {
        keyStore.loadedSteps = Math.max(keyStore.loadedSteps, m.loadedSteps);
        keyStore.complete = true;
      }
      notify(true);
    } else if (m.type === 'events_batch') {
      if (Array.isArray(m.blocks)) {
        for (const item of m.blocks) {
          if (!stream.blocks[item.blockIndex]) {
            stream.blocks[item.blockIndex] = item.events;
            stream.count += item.events.steps.length;
          }
        }
      }
      if (Array.isArray(m.ticks)) ticks = m.ticks;
      if (m.done) putEvents(key, { stream, ticks, complete: true });
      notify(false);
    } else if (m.type === 'block') {
      if (!header || !accumulator) return;
      const block = blockOf(m.buffer);
      blocks.set(m.blockIndex, block);
      if (!stream.blocks[m.blockIndex]) {
        stream.blocks[m.blockIndex] = m.events;
        stream.count += m.events.steps.length;
        accumulator.add(m.events);
        if (!cachedEvents?.complete && ticks.length === 0) ticks = accumulator.ticks();
      }
      trim(targetBlock);
      notify(true);
    } else if (m.type === 'error') {
      error = new Error(String(m.message));
      notify(true);
    }
  };
  const onFail = (err: Error) => {
    if (closed) return;
    error = err;
    notify(true);
  };
  activeHandler = handler;
  activeFail = onFail;

  worker.postMessage({
    type: 'open',
    opId,
    key,
    runId,
    lane,
    environment,
    policy,
    seed,
    horizon,
    expectedHash: hash.toString(16).padStart(16, '0'),
    initialStep,
    needInit: geometry === null,
    skipScan: Boolean(cachedEvents?.complete),
  });

  const keyframeFor = (step: number): EnvFrame | null => {
    if (!header) return null;
    if (step === 0) return initial;
    if (!keyStore || keyStore.loadedKeys <= 0) return null;
    if (step > keyStore.loadedSteps + keyStore.keyStride * 0.5) return null;
    const idx = Math.max(0, Math.min(keyStore.loadedKeys - 1, Math.round(step / keyStore.keyStride)));
    return frameOf(keyStore.keyBlock, idx, idx * keyStore.keyStride, header);
  };

  const hasFrame = (i: number): boolean => {
    if (closed || !header) return false;
    const step = Math.floor(i);
    if (step < 0 || step >= header.frames) return false;
    if (step === 0) return initial !== null;
    if (step > workerLoadedSteps) return false;
    const blockIndex = Math.floor(step / header.blockFrames);
    const block = blocks.get(blockIndex);
    if (!block) return false;
    const row = step - blockIndex * header.blockFrames;
    return row >= 0 && (row + 1) * header.width <= block.u32.length;
  };

  const frameAt = (i: number): EnvFrame => {
    if (!header || !initial) throw new Error('Replay header is not ready');
    const step = Math.max(0, Math.min(header.frames - 1, Math.floor(i)));
    if (step === 0) return initial;
    const blockIndex = Math.floor(step / header.blockFrames);
    const block = blocks.get(blockIndex);
    if (block) return frameOf(block, step - blockIndex * header.blockFrames, step, header);
    throw new Error(`Replay step ${step} is unavailable`);
  };

  const scrubFrame = (step: number): EnvFrame | null => {
    if (!header) return null;
    if (hasFrame(step)) return frameAt(step);
    return keyframeFor(step);
  };

  const sendFocus = (anchor: number, force: boolean) => {
    if (closed || decoderWorker !== worker) return;
    worker.postMessage({ type: 'focus', opId, anchor, force });
  };

  handle = {
    environment,
    seed,
    decoder,
    get geometry() { return geometry; },
    get events() { return stream; },
    get frameCount() { return workerLoadedSteps + 1; },
    get ticks() { return ticks; },
    get error() { return error; },
    onChange: () => {},
    hasFrame,
    frameAt,
    scrubFrame,
    eventsAt: (i) => {
      if (!header || !hasFrame(i)) return NO_EVENTS;
      const step = Math.floor(i);
      const block = stream.blocks[Math.floor(step / header.blockFrames)];
      if (block) {
        let lo = 0, hi = block.steps.length;
        while (lo < hi) { const mid = (lo + hi) >>> 1; if (block.steps[mid]! < step) lo = mid + 1; else hi = mid; }
        if (lo >= block.steps.length || block.steps[lo] !== step) return NO_EVENTS;
        const out: SimEvent[] = [];
        for (let at = lo; at < block.steps.length && block.steps[at] === step; at++) {
          const type = SIM_EVENT_TYPES[block.kinds[at]!]!;
          if (type === 'collection') out.push({ type, item: (['banana', 'onion', 'jellyBean', 'truffle'] as const)[block.values[at]!]!, reward: frameAt(step).reward as -1 | 0 | 1, x: block.cellX[at]!, y: block.cellY[at]! });
          else if (type === 'cue' || type === 'place') out.push({ type, value: block.values[at]! });
          else if (type === 'key') out.push({ type, index: block.values[at]! });
          else if (type === 'door') out.push({ type, index: block.values[at]! & 0xffff, open: block.values[at]! >>> 16 !== 0 });
          else out.push({ type });
        }
        return out;
      }
      if (step <= 0 || !hasFrame(step - 1)) return NO_EVENTS;
      return decoder.deriveEvents(frameAt(step - 1), frameAt(step));
    },
    follow(position) {
      if (closed || !header) return;
      const step = Math.max(0, Math.min(header.frames - 1, Math.floor(position)));
      const anchor = Math.floor(step / header.blockFrames);
      if (anchor !== targetBlock) {
        targetBlock = anchor;
        trim(anchor);
        sendFocus(anchor, !blocks.has(anchor));
      }
    },
    seek(position, dragging = false) {
      if (closed) return;
      const step = Math.max(0, Math.min(horizon, Math.floor(position)));
      const anchor = Math.floor(step / BLOCK_FRAMES);
      targetBlock = anchor;
      if (dragging) return;
      trim(anchor);
      const missing = !blocks.has(anchor) || (anchor > 0 && !blocks.has(anchor - 1));
      const now = performance.now();
      const force = missing && (anchor !== lastForceAnchor || now - lastForceAt >= 250);
      if (force) {
        lastForceAnchor = anchor;
        lastForceAt = now;
      }
      sendFocus(anchor, force);
    },
    nudge(position) {
      if (closed) return;
      const step = Math.max(0, Math.min(horizon, Math.floor(position)));
      const anchor = Math.floor(step / BLOCK_FRAMES);
      targetBlock = anchor;
      lastForceAnchor = anchor;
      lastForceAt = performance.now();
      sendFocus(anchor, true);
    },
    drop() {
      if (closed) return;
      closed = true;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      blocks.clear();
      if (activeHandler === handler) activeHandler = null;
      if (activeFail === onFail) activeFail = null;
      if (decoderWorker === worker) worker.postMessage({ type: 'cancel', opId });
    },
  };

  return handle;
}
