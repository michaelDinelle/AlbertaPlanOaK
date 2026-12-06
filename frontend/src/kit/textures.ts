import * as THREE from 'three/webgpu';
import { hash2f } from './rng';

const MAX_TEXTURE_SIZE = 1024;

function clampSize(size: number): number {
  const s = Math.max(4, Math.min(MAX_TEXTURE_SIZE, Math.floor(size) || 4));
  return 1 << Math.floor(Math.log2(s));
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function smootherstep(t: number): number {
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function wrapIndex(i: number, period: number): number {
  return ((i % period) + period) % period;
}

export function valueNoise2(x: number, y: number, period: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = smootherstep(x - ix);
  const fy = smootherstep(y - iy);
  const x0 = wrapIndex(ix, period);
  const y0 = wrapIndex(iy, period);
  const x1 = wrapIndex(ix + 1, period);
  const y1 = wrapIndex(iy + 1, period);
  const n00 = hash2f(x0, y0, seed);
  const n10 = hash2f(x1, y0, seed);
  const n01 = hash2f(x0, y1, seed);
  const n11 = hash2f(x1, y1, seed);
  return lerp(lerp(n00, n10, fx), lerp(n01, n11, fx), fy);
}

export interface FbmOptions {
  size?: number;
  frequency?: number;
  octaves?: number;
  gain?: number;
}

const FBM_CACHE_MAX = 32;
const fbmCache = new Map<string, Float32Array>();

export function fbmField(seed: number, opts: FbmOptions = {}): { size: number; data: Float32Array } {
  const size = clampSize(opts.size ?? 256);
  const frequency = Math.max(1, Math.floor(opts.frequency ?? 4));
  const octaves = Math.max(1, Math.min(8, Math.floor(opts.octaves ?? 4)));
  const gain = opts.gain ?? 0.5;
  const cacheKey = `${seed}:${size}:${frequency}:${octaves}:${gain}`;
  const hit = fbmCache.get(cacheKey);
  if (hit) {
    fbmCache.delete(cacheKey);
    fbmCache.set(cacheKey, hit);
    return { size, data: hit };
  }

  const data = new Float32Array(size * size);
  let norm = 0;
  {
    let amp = 1;
    for (let o = 0; o < octaves; o++) {
      norm += amp;
      amp *= gain;
    }
  }
  const invNorm = norm > 0 ? 1 / norm : 1;

  const x0Arr = new Int32Array(size);
  const x1Arr = new Int32Array(size);
  const fxArr = new Float64Array(size);
  const y0Arr = new Int32Array(size);
  const y1Arr = new Int32Array(size);
  const fyArr = new Float64Array(size);
  const accum = new Float64Array(size * size);

  let amp = 1;
  let freq = frequency;
  for (let o = 0; o < octaves; o++) {
    const octSeed = seed + o * 7919;
    const lattice = new Float64Array(freq * freq);
    for (let gy = 0; gy < freq; gy++) {
      const row = gy * freq;
      for (let gx = 0; gx < freq; gx++) lattice[row + gx] = hash2f(gx, gy, octSeed);
    }
    for (let p = 0; p < size; p++) {
      const coord = (p / size) * freq;
      const i = Math.floor(coord);
      const t = smootherstep(coord - i);
      const i0 = wrapIndex(i, freq);
      const i1 = wrapIndex(i + 1, freq);
      x0Arr[p] = i0;
      x1Arr[p] = i1;
      fxArr[p] = t;
      y0Arr[p] = i0 * freq;
      y1Arr[p] = i1 * freq;
      fyArr[p] = t;
    }
    for (let py = 0; py < size; py++) {
      const row0 = y0Arr[py]!;
      const row1 = y1Arr[py]!;
      const fy = fyArr[py]!;
      const outRow = py * size;
      for (let px = 0; px < size; px++) {
        const x0 = x0Arr[px]!;
        const x1 = x1Arr[px]!;
        const fx = fxArr[px]!;
        const n00 = lattice[row0 + x0]!;
        const n10 = lattice[row0 + x1]!;
        const n01 = lattice[row1 + x0]!;
        const n11 = lattice[row1 + x1]!;
        const n = lerp(lerp(n00, n10, fx), lerp(n01, n11, fx), fy);
        accum[outRow + px] = accum[outRow + px]! + amp * n;
      }
    }
    amp *= gain;
    freq *= 2;
  }

  for (let i = 0; i < data.length; i++) data[i] = clamp01(accum[i]! * invNorm);

  if (fbmCache.size >= FBM_CACHE_MAX) {
    const oldest = fbmCache.keys().next().value;
    if (oldest !== undefined) fbmCache.delete(oldest);
  }
  fbmCache.set(cacheKey, data);
  return { size, data };
}

export function fbm(seed: number, opts: FbmOptions = {}): THREE.DataTexture {
  const { size, data } = fbmField(seed, opts);
  return grayTexture(data, size, 'oak-fbm');
}


function fieldToRGBA(field: Float32Array): Uint8Array {
  const rgba = new Uint8Array(field.length * 4);
  for (let i = 0; i < field.length; i++) {
    const v = (clamp01(field[i] as number) * 255) | 0;
    const o = i * 4;
    rgba[o] = v;
    rgba[o + 1] = v;
    rgba[o + 2] = v;
    rgba[o + 3] = 255;
  }
  return rgba;
}

function grayTexture(field: Float32Array, size: number, name: string): THREE.DataTexture {
  return makeDataTexture(fieldToRGBA(field), size, size, name);
}

export function makeDataTexture(data: Uint8Array, width: number, height: number, name = 'oak-data'): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.name = name;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = height > 1 ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  tex.generateMipmaps = height > 1;
  tex.anisotropy = 1;
  tex.needsUpdate = true;
  return tex;
}

export function radialSprite(size = 64, power = 2): THREE.DataTexture {
  const s = clampSize(size);
  const data = new Uint8Array(s * s * 4);
  const c = (s - 1) / 2;
  for (let y = 0; y < s; y++) {
    for (let x = 0; x < s; x++) {
      const dx = (x - c) / c;
      const dy = (y - c) / c;
      const d = Math.sqrt(dx * dx + dy * dy);
      const a = Math.pow(clamp01(1 - d), power);
      const o = (y * s + x) * 4;
      data[o] = 255;
      data[o + 1] = 255;
      data[o + 2] = 255;
      data[o + 3] = (clamp01(a) * 255) | 0;
    }
  }
  const tex = makeDataTexture(data, s, s, 'oak-radial');
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  return tex;
}
