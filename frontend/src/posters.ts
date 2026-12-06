import * as THREE from 'three/webgpu';
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { celebrationPulse } from '@kit/celebrate';
import { createComposer } from '@kit/post';
import { disposeLight2D } from '@kit/light2d';
import { TOKENS } from '@kit/tokens';
import type { FrameState, SceneSize } from '@kit/types';
import { emptyStream } from '@sim/types';
import { environmentName, type EnvDescriptor } from './data/envs';
import { fetchCatalog, fetchRuns, fetchSummary } from './data/oak';
import { envLanes } from './derive';
import { sceneOf } from './scenes/table';
import { openTape, type Tape } from './theater/tape';

const STEP = 500_000;
const SIZE: SceneSize = { width: 1280, height: 720, dpr: 1 };
const POSTER = { width: 512, height: 288 };

function waitForStep(tape: Tape, step: number): Promise<void> {
  if (tape.hasFrame(step)) return Promise.resolve();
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
      if (tape.hasFrame(step)) {
        tape.onChange = () => {};
        if (timer) clearTimeout(timer);
        resolve();
      }
    };
    timer = setTimeout(() => { tape.onChange = () => {}; reject(new Error(`Timed out at step ${step}`)); }, 120000);
  });
}

export async function renderPosters(names: readonly string[]): Promise<void> {
  const failed: string[] = [], began = performance.now();
  let written = 0;
  try {
    const [catalog, runs] = await Promise.all([fetchCatalog(), fetchRuns()]);
    const best = runs.find((run) => run.role === 'best')!, recording = await fetchSummary(best.id);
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
      try {
        const spec = sceneOf(environment), decoder = spec.decoder, { lanes, seeds } = envLanes(recording.meta, environment.envId);
        const lane = lanes[0]!;
        tape = openTape(best.id, lane, environment, seeds[0]!, recording.meta.steps, recording.hash[lane]!, 'oak');
        const [loaded] = await Promise.all([spec.load(), waitForStep(tape, STEP)]);
        const module = loaded.default();
        await module.init({ renderer, canvas, size: SIZE, tokens: TOKENS, envId: environment.envId, environment, geometry: tape.geometry!, seed: seeds[0]!, time: () => STEP / module.controlHz });
        composer.setScene(module.scene, module.camera, module.post);
        module.resize(SIZE);
        const frame = tape.frameAt(STEP), pose = new Float32Array(decoder.slots), scratch = new Float32Array(decoder.slots);
        decoder.decode(frame, pose);
        const state: FrameState = { pose, observations: frame.observations, reward: frame.reward, reset: frame.reset, done: frame.done !== 0, step: frame.step, simTime: frame.step / module.controlHz };
        module.update({ state, prev: null, events: [], eventLog: emptyStream(256), dtReal: 0, scrubbed: true, position: STEP, controlHz: module.controlHz, frameAt: tape.frameAt, poseAt: (i) => { decoder.decode(tape!.frameAt(i), scratch); return scratch; } });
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
