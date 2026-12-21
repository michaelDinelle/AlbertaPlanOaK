import * as THREE from 'three/webgpu';
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { celebrationPulse } from '@kit/celebrate';
import { createComposer } from '@kit/post';
import { disposeLight2D } from '@kit/light2d';
import { TOKENS } from '@kit/tokens';
import type { FrameState, SceneSize } from '@kit/types';
import { environmentName, type EnvDescriptor } from './data/envs';
import { fetchCatalog, fetchRuns, fetchSummary } from './data/oak';
import { TEXT_HISTORY } from './data/textInference';
import { TextReplay, textUpdate } from './theater/text';
import { envLanes } from './derive';
import { sceneOf } from './scenes/table';
import { openTape, type Tape } from './theater/tape';

const STEP = 500_000;
const SIZE: SceneSize = { width: 1280, height: 720, dpr: 1 };
const POSTER = { width: 512, height: 288 };

function waitForStep(tape: Tape, step: number): Promise<void> {
  const ready = () => tape.hasFrame(step);
  if (ready()) return Promise.resolve();
  return new Promise((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    tape.onChange = () => {
      if (tape.error) {
        tape.onChange = () => {};
        if (timer) clearTimeout(timer);
        reject(tape.error);
        return;
      }
      if (tape.frameCount > step && !tape.hasFrame(step)) tape.seek(step, false);
      if (ready()) {
        tape.onChange = () => {};
        if (timer) clearTimeout(timer);
        resolve();
      }
    };
    timer = setTimeout(() => { tape.onChange = () => {}; reject(new Error(`Timed out at step ${step}`)); }, 120000);
  });
}

function textPoster(stream: TextReplay) {
  return new Promise<void>((resolve, reject) => {
    stream.onChange = () => {
      if (stream.error) reject(stream.error);
      else if (stream.frame?.cursor === STEP) resolve();
      else if (stream.frame) stream.step(STEP - stream.frame.cursor);
    };
    stream.seek(STEP - TEXT_HISTORY, false);
  });
}

export async function renderPosters(names: readonly string[]): Promise<void> {
  const failed: string[] = [], began = performance.now();
  let written = 0;
  try {
    const runId = new URLSearchParams(location.search).get('run') ?? (await fetchRuns()).find(run => run.role === 'best')!.id;
    const [catalog, recording] = await Promise.all([fetchCatalog(runId), fetchSummary(runId)]);
    const canvas = document.body.appendChild(document.createElement('canvas'));
    const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance' });
    renderer.setClearColor(0x05070c, 1);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    await Promise.all([renderer.init(), MeshoptSimplifier.ready]);
    renderer.setPixelRatio(SIZE.dpr);
    renderer.setSize(SIZE.width, SIZE.height, false);
    const composer = createComposer(renderer);
    const out = new OffscreenCanvas(POSTER.width, POSTER.height), draw = out.getContext('2d')!;
    const first = new Map<string, EnvDescriptor>();
    for (const environment of catalog) if (!first.has(environmentName(environment))) first.set(environmentName(environment), environment);
    for (const [name, environment] of first) {
      if (names.length && !names.includes(name)) continue;
      let tape: Tape | null = null;
      let stream: TextReplay | null = null;
      try {
        const spec = sceneOf(environment);
        const { lanes, seeds } = envLanes(recording.meta, environment.envId);
        const seed = seeds[0]!, lane = lanes[0]!, hash = recording.hash[lane]!, horizon = recording.meta.steps;
        if (environment.envId === 'Text') {
          stream = new TextReplay({ selectionId: runId, runId, lane, environment, seed, hash, horizon, policy: 'oak' });
        } else {
          tape = openTape(runId, lane, environment, seed, horizon, hash, 'oak');
        }
        const [loaded] = await Promise.all([spec.load(), stream ? textPoster(stream) : waitForStep(tape!, STEP)]);
        const module = loaded.default();
        const geometry = stream ? stream.geometry : tape!.geometry!;
        await module.init({ renderer, canvas, size: SIZE, tokens: TOKENS, envId: environment.envId, environment, geometry, seed, time: () => STEP / module.controlHz });
        composer.setScene(module.scene, module.camera, module.post);
        module.resize(SIZE);
        if (stream) {
          module.update(textUpdate(stream.frame, STEP, module.controlHz, 0));
        } else if (tape) {
          const decoder = tape.decoder;
          const frame = tape.frameAt(STEP), pose = new Float32Array(decoder.slots), scratch = new Float32Array(decoder.slots);
          decoder.decode(frame, pose);
          const state: FrameState = { pose, observations: frame.observations, reward: frame.reward, reset: frame.reset, done: frame.done !== 0, step: frame.step, simTime: frame.step / module.controlHz };
          module.update({ state, prev: null, events: [], eventLog: tape.events, dtReal: 0, scrubbed: true, position: STEP, controlHz: module.controlHz, frameAt: tape.frameAt, poseAt: (i) => { decoder.decode(tape!.frameAt(i), scratch); return scratch; } });
        }
        await composer.compile(module.scene, module.camera);
        composer.setBloomPulse(celebrationPulse(module.scene).bloom);
        composer.setGlass([]);
        composer.render();
        draw.drawImage(canvas, 0, 0, POSTER.width, POSTER.height);
        module.dispose();
        await fetch(`/api/posters/${name}`, { method: 'POST', body: await out.convertToBlob({ type: 'image/webp', quality: 0.92 }) });
        written++;
      } catch (error) {
        failed.push(`${name}: ${error instanceof Error ? error.message : String(error)}`);
      } finally {
        stream?.drop();
        tape?.drop();
      }
    }
    composer.dispose();
    disposeLight2D(renderer);
  } catch (error) {
    failed.push(error instanceof Error ? error.message : String(error));
  }
  document.title = `posters: ${written} written in ${((performance.now() - began) / 1000).toFixed(1)} s${failed.length ? `; failed ${failed.join(' | ')}` : ''}`;
}
