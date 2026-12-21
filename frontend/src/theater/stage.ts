import * as THREE from 'three/webgpu';
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { celebrationPulse } from '@kit/celebrate';
import { disposeLight2D } from '@kit/light2d';
import { createComposer, GLASS_RECTS, type ComposerHandle, type GlassRect } from '@kit/post';
import type { Tick } from './recording';
import { TOKENS } from '@kit/tokens';
import type { FrameState, FrameUpdate, LegendSpec, SceneContext, SceneModule, SceneSize } from '@kit/types';
import { EMPTY_EVENT_STREAM, type EnvGeometry, type SimEvent } from '@sim/types';
import { nextEvent } from '@sim/events';
import type { EnvDescriptor } from '../data/envs';
import type { Policy } from '../data/layout';
import { textComplete, textProgress, type TextFrame } from '../data/textInference';
import { TextReplay, textUpdate } from './text';
import { sceneOf } from '../scenes/table';
import { EMPTY_STAGE, patch, setStage, store } from '../store';
import { openTape, requestInitGeometry, type Tape } from './tape';

export interface Target {
  selectionId: string;
  runId: string;
  policy: Policy;
  environment: EnvDescriptor;
  lane: number;
  seed: number;
  horizon: number;
  hash: bigint;
}

export interface Frame {
  step: number;
  simTime: number;
  requestedStep: number;
  loadedSteps: number;
}

export interface Stage {
  setTarget(target: Target | null): void;
  play(): void;
  pause(): void;
  setSpeed(speed: number): void;
  seekStep(step: number, dragging?: boolean): void;
  stepBy(delta: number): void;
  textFrame(): TextFrame | undefined;
  clearText(): void;
  writeFromHere(): void;
  nextEvent(type: SimEvent['type']): number | undefined;
  setDebug(on: boolean): void;
  legend(): LegendSpec | null;
  resetCamera(): void;
  prewarmScene(environment: EnvDescriptor, seed: number, horizon: number): void;
  destroy(): void;
}

export interface Progress { frameCount: number; ticks: Tick[] }

export const frameListeners = new Set<(frame: Frame) => void>();
export const progressListeners = new Set<(progress: Progress) => void>();

const MAX_CATCHUP_FRAMES = 12;
const MAX_PIXEL_RATIO = 1.5;
const GLASS_EVERY_FRAMES = 10;
const SCENE_CACHE_MAX = 48;
const LOADING_DEBOUNCE_MS = 80;

function fnvMix(h: number, v: number): number {
  return Math.imul((h ^ (v | 0)) >>> 0, 16777619) >>> 0;
}

function geometryHash(g: EnvGeometry): string {
  if (!g.grid && !g.classic) return '0';
  let h = 2166136261;
  if (g.grid) {
    const gr = g.grid;
    h = fnvMix(fnvMix(h, gr.w), gr.h);
    for (let i = 0; i < gr.walls.length; i++) h = fnvMix(h, gr.walls[i]!);
    if (gr.goal) h = fnvMix(fnvMix(h, gr.goal.x), gr.goal.y);
    if (gr.doors) { h = fnvMix(h, gr.doors.length); for (const c of gr.doors) h = fnvMix(fnvMix(h, c.x), c.y); }
    if (gr.keys) { h = fnvMix(h, gr.keys.length); for (const c of gr.keys) h = fnvMix(fnvMix(h, c.x), c.y); }
    if (gr.hallways) { h = fnvMix(h, gr.hallways.length); for (const c of gr.hallways) h = fnvMix(fnvMix(h, c.x), c.y); }
    if (gr.actionMask) { h = fnvMix(h, gr.actionMask.length); for (let i = 0; i < gr.actionMask.length; i++) h = fnvMix(h, gr.actionMask[i]!); }
    if (gr.carvedPath) { h = fnvMix(h, gr.carvedPath.length); for (const c of gr.carvedPath) h = fnvMix(fnvMix(h, c.x), c.y); }
  }
  if (g.classic) {
    const keys = Object.keys(g.classic.anchors).sort();
    for (const k of keys) {
      for (let i = 0; i < k.length; i++) h = fnvMix(h, k.charCodeAt(i));
      const p = g.classic.anchors[k]!;
      h = fnvMix(fnvMix(fnvMix(h, Math.round(p[0] * 1000)), Math.round(p[1] * 1000)), Math.round(p[2] * 1000));
    }
  }
  return h.toString(16);
}

function sampleFrame(decoder: Tape['decoder'], controlHz: number, frame: ReturnType<Tape['frameAt']>, a: Float32Array, out: FrameState): void {
  decoder.decode(frame, a);
  out.pose.set(a);
  out.observations = frame.observations;
  out.reward = frame.reward;
  out.reset = frame.reset;
  out.done = frame.done !== 0;
  out.step = frame.step;
  out.simTime = frame.step / controlHz;
}

const frameState = (slots = 0): FrameState => ({ pose: new Float32Array(slots), observations: new Float32Array(0), reward: 0, reset: false, done: false, step: 0, simTime: 0 });

function sample(source: Tape, controlHz: number, position: number, a: Float32Array, b: Float32Array, out: FrameState): void {
  const i = Math.floor(position), frame = source.frameAt(i), decoder = source.decoder;
  const next = source.hasFrame(i + 1) ? source.frameAt(i + 1) : frame;
  decoder.decode(frame, a);
  decoder.decode(next, b);
  const alpha = decoder.discrete || next.reset ? 0 : position - i, wrap = decoder.wrap ?? 0;
  for (let k = 0; k < a.length; k++) {
    let d = b[k]! - a[k]!;
    if (((wrap >>> k) & 1) !== 0) d -= 2 * Math.PI * Math.round(d / (2 * Math.PI));
    out.pose[k] = a[k]! + d * alpha;
  }
  out.observations = frame.observations;
  out.reward = frame.reward;
  out.reset = frame.reset;
  out.done = frame.done !== 0;
  out.step = frame.step;
  out.simTime = frame.step / controlHz;
}

const radii = new WeakMap<Element, number>();

function glassRects(dpr: number): GlassRect[] {
  const out: GlassRect[] = [];
  for (const el of document.querySelectorAll('.glass')) {
    if (out.length === GLASS_RECTS) break;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) continue;
    let radius = radii.get(el);
    if (radius === undefined) radii.set(el, (radius = parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0));
    out.push({ x: rect.left * dpr, y: rect.top * dpr, width: rect.width * dpr, height: rect.height * dpr, radius: radius * dpr });
  }
  return out;
}

interface CachedScene {
  module: SceneModule;
  w: number;
  h: number;
  dpr: number;
}

export function mountStage(container: HTMLElement): Stage {
  const canvas = document.createElement('canvas');
  canvas.className = 'theater-canvas';
  container.appendChild(canvas);
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance' });
  renderer.setClearColor(0x05070c, 1);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  let target: Target | null = null;
  let recording: Tape | TextReplay | null = null;
  let scene: SceneModule | null = null;
  let composer: ComposerHandle | null = null;
  let generation = 0;
  let destroyed = false;
  let playing = true;
  let speed = 1;
  let debug = false;
  let seconds = 0;
  let position = 0;
  let sceneKey: string | null = null;
  let sceneMatchesTarget = false;
  let buildingKey: string | null = null;
  let sizeDirty = true;
  let glassDirty = true;
  let glassCountdown = 0;
  let dragging = false;
  let lastDragMoveAt = 0;
  let dragDecodedAnchor = -1;
  let bufferingSince = 0;
  let lastNudgeAt = 0;
  let lastWall = 0;
  let lastIndex = -1;
  let hasPrevious = false;
  let awaitingFrame = true;
  let broken: string | null = null;
  let appliedW = 0, appliedH = 0, appliedDpr = 0;
  let pendingStateTimer: ReturnType<typeof setTimeout> | null = null;
  let pendingStatus: 'loading' | 'buffering' | null = null;
  let debouncedStatus: 'loading' | 'buffering' | null = null;
  let state = frameState();
  let previous = frameState();
  let scratchA = new Float32Array(0), scratchB = new Float32Array(0), scratchPose = new Float32Array(0);
  const sceneCache = new Map<string, CachedScene>();
  const seedDependentEnvs = new Set<string>();
  const inFlightScenes = new Map<string, Promise<{ key: string; entry: CachedScene } | null>>();
  const prewarmQueue: Array<{ environment: EnvDescriptor; seed: number; horizon: number }> = [];
  let activeBuildCount = 0;
  let promotedKey: string | null = null;
  let prewarmRunning = false;
  let prewarmEpoch = 0;
  let prewarmTimer: ReturnType<typeof setTimeout> | null = null;
  const events: SimEvent[] = [];
  const update: FrameUpdate = { state, prev: null, events, eventLog: EMPTY_EVENT_STREAM, dtReal: 0, scrubbed: true, position: 0, controlHz: 1, frameAt: () => { throw new Error('No replay frame selected'); }, poseAt: () => { throw new Error('No replay frame selected'); } };
  const frame: Frame = { step: -1, simTime: 0, requestedStep: 0, loadedSteps: 0 };

  const sizeOf = (): SceneSize => ({
    width: Math.max(1, container.clientWidth),
    height: Math.max(1, container.clientHeight),
    dpr: Math.min(MAX_PIXEL_RATIO, window.devicePixelRatio || 1),
  });
  const ensureRendererSize = (size: SceneSize): void => {
    if (size.width !== appliedW || size.height !== appliedH || size.dpr !== appliedDpr) {
      appliedW = size.width;
      appliedH = size.height;
      appliedDpr = size.dpr;
      renderer.setPixelRatio(size.dpr);
      renderer.setSize(size.width, size.height, false);
    }
  };
  const ready = renderer.init().then(() => {
    if (!('isWebGPUBackend' in renderer.backend)) throw new Error('WebGPU is unavailable in this browser');
    if (destroyed) return;
    ensureRendererSize(sizeOf());
    composer = createComposer(renderer);
  });
  const applySize = (): void => {
    const size = sizeOf();
    ensureRendererSize(size);
    if (scene && sceneKey) {
      const entry = sceneCache.get(sceneKey);
      if (!entry || entry.w !== size.width || entry.h !== size.height || entry.dpr !== size.dpr) {
        scene.resize(size);
        if (entry) { entry.w = size.width; entry.h = size.height; entry.dpr = size.dpr; }
      }
    } else {
      scene?.resize(size);
    }
  };
  let lastPublishedFrames = -1;
  let lastPublishedTicks: Tick[] | null = null;
  let lastGlassSig = '';
  const markGlassDirty = (): void => { glassDirty = true; };
  const releaseDrag = (): void => {
    if (!dragging || destroyed) return;
    seekPosition(position, false);
  };
  const checkDragButtons = (event: PointerEvent): void => {
    if (dragging && event.buttons === 0) seekPosition(position, false);
  };
  const observer = new ResizeObserver(() => { sizeDirty = true; glassDirty = true; });
  observer.observe(container);
  window.addEventListener('resize', markGlassDirty);
  window.addEventListener('pointerup', releaseDrag, true);
  window.addEventListener('pointercancel', releaseDrag, true);
  window.addEventListener('mouseup', releaseDrag, true);
  window.addEventListener('blur', releaseDrag);
  window.addEventListener('pointermove', checkDragButtons, true);

  const resetCursor = (): void => {
    lastIndex = -1;
    hasPrevious = false;
    events.length = 0;
  };
  const seekPosition = (next: number, activeDrag = false): void => {
    if (recording === null || target === null) return;
    dragging = activeDrag;
    position = Math.min(target.horizon, Math.max(0, next));
    if (activeDrag) {
      lastDragMoveAt = performance.now();
      dragDecodedAnchor = -1;
    } else {
      dragDecodedAnchor = -1;
      bufferingSince = 0;
    }
    if (recording instanceof TextReplay) {
      position = Math.floor(position);
      scene?.clearReplay?.(true);
    }
    recording.seek(position, activeDrag);
    awaitingFrame = !activeDrag && !recording.hasFrame(position);
    resetCursor();
    if (!activeDrag) publish();
  };
  const clearPendingStatus = (): void => {
    if (pendingStateTimer !== null) {
      clearTimeout(pendingStateTimer);
      pendingStateTimer = null;
    }
    pendingStatus = null;
    debouncedStatus = null;
  };
  const schedulePendingStatus = (kind: 'loading' | 'buffering'): void => {
    if (debouncedStatus === kind || pendingStatus === kind) return;
    if (pendingStateTimer !== null) {
      clearTimeout(pendingStateTimer);
      pendingStateTimer = null;
    }
    pendingStatus = kind;
    pendingStateTimer = setTimeout(() => {
      pendingStateTimer = null;
      pendingStatus = null;
      debouncedStatus = kind;
      publish();
    }, LOADING_DEBOUNCE_MS);
  };
  const publish = (): void => {
    if (recording === null || target === null) return;
    const error = broken ?? recording.error?.message ?? null;
    if (error !== null) {
      clearPendingStatus();
      setStage({ status: 'error', note: error, totalSteps: target.horizon });
    } else if (scene === null) {
      clearPendingStatus();
      setStage({ status: 'loading', note: null, totalSteps: target.horizon });
    } else if (!sceneMatchesTarget || recording.geometry === null) {
      if (debouncedStatus === 'loading') {
        setStage({ status: 'loading', note: null, totalSteps: target.horizon });
      } else {
        schedulePendingStatus('loading');
      }
    } else if (!dragging && !recording.hasFrame(position)) {
      if (debouncedStatus === 'buffering') {
        setStage({ status: 'buffering', note: null, totalSteps: target.horizon });
      } else {
        schedulePendingStatus('buffering');
      }
    } else {
      clearPendingStatus();
      setStage({ status: 'ready', note: null, totalSteps: target.horizon });
    }
    if (recording.frameCount !== lastPublishedFrames || recording.ticks !== lastPublishedTicks) {
      lastPublishedFrames = recording.frameCount;
      lastPublishedTicks = recording.ticks;
      const progress: Progress = { frameCount: recording.frameCount, ticks: recording.ticks };
      for (const listener of progressListeners) listener(progress);
    }
  };
  const failStage = (what: string, error: unknown): void => {
    clearPendingStatus();
    broken = `${what}: ${error instanceof Error ? error.message : String(error)}`;
    setStage({ status: 'error', note: broken });
  };

  const cacheKeyFor = (envId: string, seed: number, geometry: EnvGeometry): string =>
    seedDependentEnvs.has(envId) ? `${envId}:s:${seed}` : `${envId}:g:${geometryHash(geometry)}`;

  const touchCache = (key: string, entry: CachedScene): void => {
    if (sceneCache.has(key)) sceneCache.delete(key);
    sceneCache.set(key, entry);
    while (sceneCache.size > SCENE_CACHE_MAX) {
      let victim: string | undefined;
      for (const k of sceneCache.keys()) {
        if (k !== key && k !== sceneKey) { victim = k; break; }
      }
      if (victim === undefined) break;
      const evicted = sceneCache.get(victim)!;
      sceneCache.delete(victim);
      evicted.module.dispose();
    }
  };

  const activateCached = (key: string, hit: CachedScene): void => {
    touchCache(key, hit);
    scene = hit.module;
    composer?.setScene(hit.module.scene, hit.module.camera, hit.module.post);
    sceneKey = key;
    sceneMatchesTarget = true;
    buildingKey = null;
    glassDirty = true;
    scene.setDebug(debug);
    applySize();
    resetCursor();
    awaitingFrame = true;
    publish();
  };

  const compileModuleIntoCache = async (
    environment: EnvDescriptor,
    seed: number,
    geometry: EnvGeometry,
    isCancelled: () => boolean,
  ): Promise<{ key: string; entry: CachedScene } | null> => {
    const spec = sceneOf(environment);
    let module: SceneModule | null = null;
    try {
      const [loaded] = await Promise.all([spec.load(), MeshoptSimplifier.ready, ready]);
      if (destroyed || isCancelled() || composer === null) return null;
      module = loaded.default();
      const size = sizeOf();
      let usedSeed = false;
      const context: SceneContext = {
        renderer,
        canvas,
        size,
        tokens: TOKENS,
        envId: environment.envId,
        environment,
        geometry,
        get seed() { usedSeed = true; return seed; },
        time: () => seconds,
      };
      await module.init(context);
      if (destroyed || isCancelled()) { module.dispose(); return null; }
      ensureRendererSize(size);
      await composer.compile(module.scene, module.camera, () => destroyed || isCancelled());
      if (destroyed || isCancelled()) { module.dispose(); return null; }
      if (usedSeed) seedDependentEnvs.add(environment.envId);
      const finalKey = cacheKeyFor(environment.envId, seed, geometry);
      const entry: CachedScene = { module, w: size.width, h: size.height, dpr: size.dpr };
      touchCache(finalKey, entry);
      return { key: finalKey, entry };
    } catch (error) {
      module?.dispose();
      throw error;
    }
  };

  const schedulePrewarmPump = (delayMs: number): void => {
    if (destroyed || prewarmRunning || prewarmQueue.length === 0) return;
    if (prewarmTimer !== null) clearTimeout(prewarmTimer);
    prewarmTimer = setTimeout(() => {
      prewarmTimer = null;
      void drainPrewarm();
    }, delayMs);
  };

  const drainPrewarm = async (): Promise<void> => {
    if (prewarmRunning || destroyed) return;
    if (activeBuildCount > 0 || !sceneMatchesTarget) {
      schedulePrewarmPump(150);
      return;
    }
    prewarmRunning = true;
    try {
      while (prewarmQueue.length > 0 && !destroyed) {
        if (activeBuildCount > 0 || !sceneMatchesTarget) {
          schedulePrewarmPump(150);
          return;
        }
        const item = prewarmQueue.shift()!;
        const pEpoch = prewarmEpoch;
        const geometry = await requestInitGeometry(item.environment, item.seed, item.horizon);
        if (!geometry || destroyed || pEpoch !== prewarmEpoch) continue;
        const key = cacheKeyFor(item.environment.envId, item.seed, geometry);
        if (sceneCache.has(key) || inFlightScenes.has(key)) continue;
        const isCancelled = () => (pEpoch !== prewarmEpoch || activeBuildCount > 0) && promotedKey !== key;
        const promise = compileModuleIntoCache(item.environment, item.seed, geometry, isCancelled)
          .catch(() => null)
          .finally(() => { if (inFlightScenes.get(key) === promise) inFlightScenes.delete(key); });
        inFlightScenes.set(key, promise);
        await promise;
        if (!destroyed && prewarmQueue.length > 0) {
          await new Promise<void>((resolve) => setTimeout(resolve, 40));
        }
      }
    } finally {
      prewarmRunning = false;
      if (!destroyed && prewarmQueue.length > 0) schedulePrewarmPump(120);
    }
  };

  const buildScene = async (source: Tape | TextReplay): Promise<void> => {
    if (source.geometry === null || recording !== source) return;
    const key = cacheKeyFor(source.environment.envId, source.seed, source.geometry);
    if (buildingKey === key || (sceneKey === key && sceneMatchesTarget)) return;
    const hit = sceneCache.get(key);
    if (hit) {
      activateCached(key, hit);
      return;
    }
    sceneMatchesTarget = false;
    publish();
    const gen = ++generation, environment = source.environment;
    buildingKey = key;
    activeBuildCount++;
    try {
      const existing = inFlightScenes.get(key);
      if (existing) {
        promotedKey = key;
        const joined = await existing;
        if (promotedKey === key) promotedKey = null;
        if (destroyed || gen !== generation || recording !== source) return;
        if (joined) {
          activateCached(joined.key, joined.entry);
          return;
        }
      }
      const isCancelled = () => gen !== generation || recording !== source;
      const promise = compileModuleIntoCache(environment, source.seed, source.geometry, isCancelled);
      inFlightScenes.set(key, promise);
      const built = await promise.finally(() => { if (inFlightScenes.get(key) === promise) inFlightScenes.delete(key); });
      if (destroyed || gen !== generation || recording !== source || !built) return;
      activateCached(built.key, built.entry);
    } catch (error) {
      if (gen === generation) {
        scene = null;
        sceneKey = null;
        sceneMatchesTarget = false;
        buildingKey = null;
        failStage(`Could not build ${environment.envId}`, error);
      }
    } finally {
      activeBuildCount = Math.max(0, activeBuildCount - 1);
      if (promotedKey === key) promotedKey = null;
      if (prewarmQueue.length > 0 && activeBuildCount === 0) schedulePrewarmPump(120);
    }
  };

  let raf = 0;
  const tick = (now: number): void => {
    raf = requestAnimationFrame(tick);
    if (scene === null || composer === null || recording === null || target === null) {
      lastWall = 0;
      return;
    }
    if (sizeDirty) {
      sizeDirty = false;
      applySize();
    }
    const ui = store.get();
    const glassSig = `${ui.panelOpen ? 1 : 0}:${ui.panel}:${ui.envId ?? ''}:${ui.error ?? ''}:${ui.stage.note ?? ''}`;
    if (glassSig !== lastGlassSig) {
      lastGlassSig = glassSig;
      glassDirty = true;
    }
    const loadedSteps = Math.max(0, recording.frameCount - 1);
    const updateGlass = () => {
      if (glassDirty || --glassCountdown <= 0) {
        glassDirty = false;
        glassCountdown = GLASS_EVERY_FRAMES;
        composer!.setGlass(glassRects(renderer.getPixelRatio()));
      }
    };
    if (!sceneMatchesTarget) {
      updateGlass();
      composer.render();
      frame.requestedStep = Math.floor(position);
      frame.loadedSteps = loadedSteps;
      for (const listener of frameListeners) listener(frame);
      return;
    }
    const dt = lastWall === 0 ? 0 : Math.min(0.1, (now - lastWall) / 1000);
    lastWall = now;
    const source = recording, controlHz = scene.controlHz;
    if (source instanceof TextReplay) {
      const current = source.frame;
      if (playing && current && textComplete(current)) {
        playing = false;
        patch({ playing: false });
      }
      if (playing && !dragging && !document.hidden) source.advance(dt * speed * controlHz);
      if (current) seconds = (current.origin + textProgress(current)) / controlHz;
      scene.update(textUpdate(current, position, controlHz, dt));
      composer.setBloomPulse(0);
      updateGlass();
      composer.render();
      frame.step = frame.requestedStep = position;
      frame.loadedSteps = loadedSteps;
      frame.simTime = seconds;
      for (const listener of frameListeners) listener(frame);
      return;
    }
    source.follow(position);
    if (!dragging) {
      const curStep = Math.floor(position);
      const hasCurrent = source.hasFrame(curStep);
      const hasNextOrEnd = curStep >= target.horizon || source.hasFrame(curStep + 1);
      if (playing && hasPrevious && !awaitingFrame && hasCurrent && hasNextOrEnd) {
        position = Math.min(target.horizon, position + dt * speed * controlHz);
        if (!source.hasFrame(position)) {
          source.seek(position, false);
          publish();
        }
        if (position === target.horizon) patch({ playing: false });
      }
      if (!source.hasFrame(position)) {
        awaitingFrame = true;
        const step = Math.floor(position);
        if (loadedSteps >= step) {
          if (bufferingSince === 0) bufferingSince = now;
          else if (now - bufferingSince >= 350 && now - lastNudgeAt >= 500) {
            lastNudgeAt = now;
            source.nudge(position);
          }
        } else {
          bufferingSince = 0;
        }
        if (debouncedStatus !== 'buffering' && pendingStatus !== 'buffering') publish();
        updateGlass();
        composer.render();
        frame.requestedStep = step;
        frame.loadedSteps = loadedSteps;
        for (const listener of frameListeners) listener(frame);
        return;
      }
      bufferingSince = 0;
      if (debouncedStatus !== null || pendingStatus !== null) publish();
      awaitingFrame = false;
      seconds = position / controlHz;
      if (hasPrevious) {
        previous.pose.set(state.pose);
        previous.done = state.done;
        previous.step = state.step;
        previous.simTime = state.simTime;
        previous.observations = state.observations; previous.reward = state.reward; previous.reset = state.reset;
      }
      sample(source, controlHz, position, scratchA, scratchB, state);
      const index = Math.floor(position);
      const sequential = hasPrevious && index >= lastIndex && index - lastIndex <= MAX_CATCHUP_FRAMES;
      events.length = 0;
      if (sequential) for (let i = lastIndex + 1; i <= index; i++) events.push(...source.eventsAt(i));
      update.prev = hasPrevious ? previous : null;
      update.eventLog = source.events;
      update.dtReal = dt;
      update.scrubbed = !sequential;
      update.position = position;
      update.controlHz = controlHz;
      update.frameAt = (i) => { const step = Math.max(0, Math.min(target!.horizon, Math.floor(i))); return source.frameAt(source.hasFrame(step) ? step : index); };
      update.poseAt = (i) => { source.decoder.decode(update.frameAt(i), scratchPose); return scratchPose; };
      lastIndex = index;
      hasPrevious = true;
    } else {
      bufferingSince = 0;
      const anchor = Math.floor(Math.floor(position) / 256);
      if (now - lastDragMoveAt >= 150 && dragDecodedAnchor !== anchor && !source.hasFrame(position)) {
        dragDecodedAnchor = anchor;
        source.seek(position, false);
      }
      const preview = source.scrubFrame(position);
      if (preview === null) {
        updateGlass();
        composer.render();
        frame.requestedStep = Math.floor(position);
        frame.loadedSteps = loadedSteps;
        for (const listener of frameListeners) listener(frame);
        return;
      }
      sampleFrame(source.decoder, controlHz, preview, scratchA, state);
      seconds = state.simTime;
      events.length = 0;
      update.prev = null;
      update.eventLog = source.events;
      update.dtReal = dt;
      update.scrubbed = true;
      update.position = state.step;
      update.controlHz = controlHz;
      update.frameAt = (i) => { const step = Math.max(0, Math.min(target!.horizon, Math.floor(i))); return source.hasFrame(step) ? source.frameAt(step) : preview; };
      update.poseAt = (i) => { source.decoder.decode(update.frameAt(i), scratchPose); return scratchPose; };
      lastIndex = state.step;
      hasPrevious = true;
    }
    scene.update(update);
    composer.setBloomPulse(celebrationPulse(scene.scene).bloom);
    updateGlass();
    composer.render();
    frame.step = state.step;
    frame.simTime = state.simTime;
    frame.requestedStep = dragging ? state.step : Math.floor(position);
    frame.loadedSteps = loadedSteps;
    for (const listener of frameListeners) listener(frame);
  };
  raf = requestAnimationFrame(tick);

  return {
    setTarget(next) {
      if (target !== null && next !== null && target.selectionId === next.selectionId && target.runId === next.runId && target.policy === next.policy && target.lane === next.lane && target.hash === next.hash && recording?.error === null && broken === null) return;
      prewarmEpoch++;
      prewarmQueue.length = 0;
      if (prewarmTimer !== null) {
        clearTimeout(prewarmTimer);
        prewarmTimer = null;
      }
      const sameEnvironment = target?.environment.envId === next?.environment.envId;
      scene?.clearReplay?.(sameEnvironment && target?.seed === next?.seed);
      if (recording !== null) { recording.onChange = () => {}; recording.drop(); recording = null; }
      clearPendingStatus();
      target = next; broken = null; dragging = false; resetCursor(); lastWall = 0;
      if (!sameEnvironment) { position = 0; seconds = 0; frame.step = -1; }
      if (next === null) {
        generation++; buildingKey = null; sceneKey = null; sceneMatchesTarget = false;
        scene = null;
        setStage(EMPTY_STAGE);
        return;
      }
      const initialStep = sameEnvironment ? Math.floor(position) : 0;
      let opened: Tape | TextReplay;
      try { opened = next.environment.envId === 'Text' ? new TextReplay(next) : openTape(next.runId, next.lane, next.environment, next.seed, next.horizon, next.hash, next.policy, initialStep); }
      catch (error) { failStage(`Could not open ${next.environment.envId}`, error); return; }
      recording = opened;
      const slots = opened instanceof TextReplay ? 0 : opened.decoder.slots;
      state = frameState(slots); previous = frameState(slots); update.state = state;
      scratchA = new Float32Array(slots); scratchB = new Float32Array(slots); scratchPose = new Float32Array(slots);

      if (opened.geometry !== null) {
        const key = cacheKeyFor(next.environment.envId, next.seed, opened.geometry);
        if (key === sceneKey) {
          sceneMatchesTarget = true;
          buildingKey = null;
        } else {
          const hit = sceneCache.get(key);
          if (hit) {
            activateCached(key, hit);
          } else {
            generation++; buildingKey = null; sceneMatchesTarget = false;
            void buildScene(opened).catch(error => { if (recording === opened) { buildingKey = null; failStage('Scene initialization failed', error); } });
          }
        }
      } else {
        const maybeReuse = sameEnvironment && !seedDependentEnvs.has(next.environment.envId) && sceneKey !== null && sceneKey.startsWith(`${next.environment.envId}:g:`);
        if (!maybeReuse) {
          generation++; buildingKey = null; sceneMatchesTarget = false;
          void sceneOf(next.environment).load().catch(() => {});
          void MeshoptSimplifier.ready;
        }
      }

      opened.onChange = () => {
        if (recording !== opened) return;
        if (opened instanceof TextReplay && opened.frame) position = opened.frame.cursor;
        publish();
        if (opened.error === null && opened.geometry !== null) {
          void buildScene(opened).catch(error => { if (recording === opened) { buildingKey = null; failStage('Scene initialization failed', error); } });
        }
      };
      lastPublishedFrames = -1;
      lastPublishedTicks = null;
      seekPosition(position, false);
      publish();
    },
    play() { playing = true; },
    pause() {
      playing = false;
      if (recording instanceof TextReplay) recording.pause();
    },
    setSpeed(next) { speed = next; },
    seekStep: (step, activeDrag = false) => seekPosition(step, activeDrag),
    stepBy(delta) {
      if (recording instanceof TextReplay && recording.frame && delta > 0) recording.step(delta);
      else seekPosition(Math.floor(position) + delta, false);
    },
    textFrame: () => recording instanceof TextReplay ? recording.frame : undefined,
    clearText() {
      if (!(recording instanceof TextReplay)) return;
      recording.drop();
      recording = null;
      scene?.clearReplay?.(false);
      composer?.render();
      for (const listener of frameListeners) listener(frame);
      clearPendingStatus();
      setStage(EMPTY_STAGE);
    },
    writeFromHere() {
      if (!(recording instanceof TextReplay) || !recording.frame) return;
      seekPosition(position);
      patch({ playing: true });
    },
    nextEvent: type => recording instanceof TextReplay
      ? type === 'cue' ? recording.frame?.nextRule ?? undefined : undefined
      : recording ? nextEvent(recording.events, type, Math.floor(position)) : undefined,
    setDebug(on) {
      debug = on;
      scene?.setDebug(on);
    },
    legend: () => scene?.legend ?? null,
    resetCamera: () => scene?.resetCamera(),
    prewarmScene(environment, seed, horizon) {
      if (destroyed) return;
      prewarmQueue.length = 0;
      prewarmQueue.push({ environment, seed, horizon });
      schedulePrewarmPump(180);
    },
    destroy() {
      destroyed = true;
      generation++;
      clearPendingStatus();
      if (prewarmTimer !== null) {
        clearTimeout(prewarmTimer);
        prewarmTimer = null;
      }
      prewarmQueue.length = 0;
      cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener('resize', markGlassDirty);
      window.removeEventListener('pointerup', releaseDrag, true);
      window.removeEventListener('pointercancel', releaseDrag, true);
      window.removeEventListener('mouseup', releaseDrag, true);
      window.removeEventListener('blur', releaseDrag);
      window.removeEventListener('pointermove', checkDragButtons, true);
      recording?.drop();
      for (const entry of sceneCache.values()) {
        entry.module.dispose();
      }
      sceneCache.clear();
      scene = null;
      composer?.dispose();
      composer = null;
      disposeLight2D(renderer);
      renderer.dispose();
      canvas.remove();
    },
  };
}
