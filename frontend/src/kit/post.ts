import * as THREE from 'three/webgpu';
import { Break, Fn, If, Loop, abs, convertToTexture, distance, dot, float, length, max, min, mix, pass, renderOutput, screenSize, smoothstep, uniform, uniformArray, uv, vec2, vec3, vec4 } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import type { FogRecipe, ScenePost } from './types';
import { TOKENS } from './tokens';
import { prepareInstances } from './instances';
import { lightCompileTarget } from './light2d';
export const MSAA_SAMPLES = 4;

const BLOOM_THRESHOLD = 0.85;
const BLOOM_SCALE = 3;

function resolveFog(recipe: FogRecipe): THREE.Color {
  const color = new THREE.Color(TOKENS.palettes[recipe.from[0]][recipe.from[1]]);
  for (const [token, k] of recipe.blend ?? []) {
    color.lerp(new THREE.Color(TOKENS.palettes[token[0]][token[1]]), k);
  }
  return color;
}

export interface ComposerHandle {
  setScene(scene: THREE.Scene, camera: THREE.Camera, post: ScenePost): void;
  setBloomPulse(t01: number): void;
  render(): void;
  setGlass(rects: readonly GlassRect[]): void;
  compile(scene: THREE.Scene, camera: THREE.Camera, shouldAbort?: () => boolean): Promise<void>;
  dispose(): void;
}

export const BLOOM_RESOLUTION_SCALE = 0.125;

export function pulsedBloomStrength(base: number, t01: number): number {
  const t = t01 < 0 ? 0 : t01 > 1 ? 1 : t01;
  return base * (1 + 1.2 * t);
}

export interface GlassRect {
  x: number;
  y: number;
  width: number;
  height: number;
  radius: number;
}

export const GLASS_RECTS = 16;

const SCALE = -112;
const CHROMA = 6;
const BORDER = 0.07;
const MAP_BLUR = 12;
const BLUR = 3;
const SATURATE = 1.5;

type N<T extends string> = THREE.Node<T>;

const rounded = (p: N<'vec2'>, rect: N<'vec4'>, inset: N<'float'> | number, radius: N<'float'>): N<'float'> => {
  const half = rect.zw.mul(0.5);
  const r = max(radius.sub(inset), 2);
  const q = abs(p.sub(rect.xy).sub(half)).sub(half.sub(inset).sub(r));
  return length(max(q, 0)).add(min(max(q.x, q.y), 0)).sub(r);
};

const hookedScenes = new WeakSet<THREE.Scene>();

interface CompileWorkItem {
  object: THREE.Object3D;
  material: THREE.Material;
  scene: THREE.Scene;
  camera: THREE.Camera;
  lightsNode: unknown;
  group: unknown;
  clippingContext: unknown;
  passId: unknown;
  renderContext: unknown;
}

async function collectRenderPass(
  renderer: THREE.WebGPURenderer,
  scene: THREE.Scene,
  camera: THREE.Camera,
  renderTarget: THREE.RenderTarget,
  out: CompileWorkItem[],
): Promise<boolean> {
  const r = renderer as unknown as Record<string, unknown>;
  if (
    typeof r._createObjectPipeline !== 'function' ||
    !r._objects || !r._nodes || !r._geometries || !r._bindings || !r._pipelines
  ) {
    return false;
  }
  const origCreate = r._createObjectPipeline;
  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(renderTarget);
  r._createObjectPipeline = function (
    this: Record<string, unknown>,
    object: THREE.Object3D,
    material: THREE.Material,
    sc: THREE.Scene,
    cam: THREE.Camera,
    lightsNode: unknown,
    group: unknown,
    clippingContext: unknown,
    passId: unknown,
  ) {
    out.push({ object, material, scene: sc, camera: cam, lightsNode, group, clippingContext, passId, renderContext: this._currentRenderContext });
  };
  try {
    await renderer.compileAsync(scene, camera);
    return true;
  } finally {
    r._createObjectPipeline = origCreate;
    renderer.setRenderTarget(prevTarget);
  }
}

async function compileItemsParallel(
  renderer: THREE.WebGPURenderer,
  items: CompileWorkItem[],
  shouldAbort?: () => boolean,
): Promise<void> {
  const r = renderer as unknown as {
    _objects: { get: (...args: unknown[]) => { drawRange: unknown; group: unknown } };
    _nodes: {
      getForRender: (ro: unknown, useAsync: boolean) => unknown;
      updateBefore: (ro: unknown) => void;
      updateForRender: (ro: unknown) => void;
      updateAfter: (ro: unknown) => void;
    };
    _geometries: { updateForRender: (ro: unknown) => void };
    _bindings: { updateForRender: (ro: unknown) => void };
    _pipelines: { getForRender: (ro: unknown, promises: Promise<unknown>[]) => void };
  };
  const allPipelines: Promise<unknown>[] = [];
  let sliceStart = performance.now();
  for (let i = 0; i < items.length; i++) {
    if (shouldAbort?.()) break;
    const item = items[i]!;
    const ro = r._objects.get(
      item.object,
      item.material,
      item.scene,
      item.camera,
      item.lightsNode,
      item.renderContext,
      item.clippingContext,
      item.passId,
    );
    ro.drawRange = (item.object as THREE.Mesh).geometry?.drawRange;
    ro.group = item.group;
    r._nodes.getForRender(ro, false);
    r._nodes.updateBefore(ro);
    r._geometries.updateForRender(ro);
    r._nodes.updateForRender(ro);
    r._bindings.updateForRender(ro);
    r._pipelines.getForRender(ro, allPipelines);
    r._nodes.updateAfter(ro);
    if (i + 1 < items.length && performance.now() - sliceStart >= 6) {
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
      sliceStart = performance.now();
    }
  }
  if (allPipelines.length > 0) {
    await Promise.all(allPipelines);
  }
}

function attachInstancesHook(scene: THREE.Scene): void {
  if (hookedScenes.has(scene)) return;
  hookedScenes.add(scene);
  const beforeRender = scene.onBeforeRender;
  scene.onBeforeRender = (...args) => {
    beforeRender.apply(scene, args);
    prepareInstances(scene, args[2], args[3] as unknown as THREE.RenderTarget | null);
  };
}

export function createComposer(renderer: THREE.WebGPURenderer): ComposerHandle {
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = TOKENS.exposure;

  const dummyScene = new THREE.Scene();
  const dummyCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  const scenePass = pass(dummyScene, dummyCamera, { samples: MSAA_SAMPLES });
  const color = scenePass.getTextureNode('output');
  let baseBloom = 0.25;
  const glow = bloom(color, baseBloom * BLOOM_SCALE, 0.6, BLOOM_THRESHOLD);
  glow.setResolutionScale(BLOOM_RESOLUTION_SCALE);

  const tint = uniform(new THREE.Color(0x05070c));
  const graded = Fn(() => {
    const col = min(max(color.rgb, 0), 32).add(min(max(glow.rgb, 0), 16)).toVar();
    col.addAssign(vec3(0.004).mul(smoothstep(0, 0.35, col).oneMinus()));
    col.assign(mix(col, col.mul(tint), 0.14));
    col.mulAssign(smoothstep(0.34, 0.86, distance(uv(), vec2(0.5))).mul(0.34).oneMinus());
    return vec4(max(col, 0), 1);
  })();
  const display = convertToTexture(renderOutput(graded));

  const rects = uniformArray(Array.from({ length: GLASS_RECTS }, () => new THREE.Vector4()), 'vec4' as const);
  const radii = uniformArray(new Array<number>(GLASS_RECTS).fill(0), 'float' as const);
  const count = uniform(0, 'int');
  const blurred = (px: N<'vec2'>): N<'vec3'> => {
    const t = vec2(1).div(screenSize), at = px.mul(t);
    return display.sample(at.add(vec2(BLUR, 0).mul(t))).rgb.add(display.sample(at.sub(vec2(BLUR, 0).mul(t))).rgb)
      .add(display.sample(at.add(vec2(0, BLUR).mul(t))).rgb).add(display.sample(at.sub(vec2(0, BLUR).mul(t))).rgb).mul(0.25);
  };
  const glass = Fn(() => {
    const px = uv().mul(screenSize);
    const rect = vec4(0).toVar(), radius = float(0).toVar(), best = float(1e30).toVar();
    Loop(GLASS_RECTS, ({ i }) => {
      If(i.greaterThanEqual(count), () => { Break(); });
      const r = rects.element(i);
      If(rounded(px, r, 0, radii.element(i)).lessThanEqual(0).and(r.z.mul(r.w).lessThan(best)), () => {
        best.assign(r.z.mul(r.w));
        rect.assign(r);
        radius.assign(radii.element(i));
      });
    });
    const out = display.sample(uv()).toVar();
    If(best.lessThan(1e30), () => {
      const centred = px.sub(rect.xy).div(rect.zw).sub(0.5);
      const open = smoothstep(-MAP_BLUR, MAP_BLUR, rounded(px, rect, min(rect.z, rect.w).mul(BORDER), radius)).oneMinus().mul(0.93).oneMinus();
      const col = vec3(
        blurred(px.add(centred.mul(open.mul(SCALE)))).r,
        blurred(px.add(centred.mul(open.mul(SCALE + CHROMA)))).g,
        blurred(px.add(centred.mul(open.mul(SCALE + 2 * CHROMA)))).b,
      );
      out.assign(vec4(mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, SATURATE), 1));
    });
    return out;
  })();

  const pipeline = new THREE.RenderPipeline(renderer, glass);
  pipeline.outputColorTransform = false;
  scenePass.renderTarget.texture.type = renderer.getOutputBufferType();
  pipeline.render();

  return {
    setScene(scene: THREE.Scene, camera: THREE.Camera, post: ScenePost) {
      attachInstancesHook(scene);
      scenePass.scene = scene;
      scenePass.camera = camera;
      baseBloom = post.bloom;
      glow.strength.value = pulsedBloomStrength(baseBloom, 0) * BLOOM_SCALE;
      tint.value.copy(resolveFog(post.fog));
    },
    setBloomPulse(t01: number) {
      glow.strength.value = pulsedBloomStrength(baseBloom, t01) * BLOOM_SCALE;
    },
    render() {
      pipeline.render();
    },
    setGlass(list) {
      count.value = Math.min(GLASS_RECTS, list.length);
      for (let i = 0; i < count.value; i++) {
        const r = list[i]!;
        (rects.array[i] as THREE.Vector4).set(r.x, r.y, r.width, r.height);
        radii.array[i] = r.radius;
      }
    },
    async compile(scene: THREE.Scene, camera: THREE.Camera, shouldAbort?: () => boolean) {
      attachInstancesHook(scene);
      scene.updateMatrixWorld(true);
      camera.updateMatrixWorld();
      prepareInstances(scene, camera, scenePass.renderTarget);
      const items: CompileWorkItem[] = [];
      const collected = await collectRenderPass(renderer, scene, camera, scenePass.renderTarget, items);
      if (!collected) {
        const target = renderer.getRenderTarget();
        renderer.setRenderTarget(scenePass.renderTarget);
        await renderer.compileAsync(scene, camera);
        renderer.setRenderTarget(target);
        return;
      }
      const lt = lightCompileTarget(renderer, scene, camera);
      if (lt && !shouldAbort?.()) {
        const savedBg = scene.background;
        scene.background = null;
        try {
          await collectRenderPass(renderer, scene, lt.eye, lt.field, items);
        } finally {
          scene.background = savedBg;
        }
      }
      await compileItemsParallel(renderer, items, shouldAbort);
    },
    dispose() {
      scenePass.scene = dummyScene;
      scenePass.camera = dummyCamera;
      pipeline.dispose();
      glow.dispose();
      scenePass.dispose();
    },
  };
}
