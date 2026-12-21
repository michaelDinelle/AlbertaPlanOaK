import { HEALTH_ALIVE, type Meta, type Recording } from './data/layout';

const metaEnvs = new WeakMap<Meta, string[]>();
const metaLanes = new WeakMap<Meta, Map<string, { lanes: number[]; seeds: number[] }>>();
const EMPTY_LANES = { lanes: [] as number[], seeds: [] as number[] };

export function runEnvs(meta: Meta): string[] {
  let out = metaEnvs.get(meta);
  if (out !== undefined) return out;
  const seen = new Set<string>();
  out = [];
  for (const entry of meta.envSchedule) {
    if (!seen.has(entry.envId)) {
      seen.add(entry.envId);
      out.push(entry.envId);
    }
  }
  metaEnvs.set(meta, out);
  return out;
}

export function envLanes(meta: Meta, envId: string): { lanes: number[]; seeds: number[] } {
  let byEnv = metaLanes.get(meta);
  if (byEnv === undefined) {
    const laneOfSeed = new Map<number, number>();
    for (let lane = 0; lane < meta.seeds.length; lane++) laneOfSeed.set(meta.seeds[lane]!, lane);
    byEnv = new Map();
    for (const entry of meta.envSchedule) {
      let bucket = byEnv.get(entry.envId);
      if (bucket === undefined) {
        bucket = { lanes: [], seeds: [] };
        byEnv.set(entry.envId, bucket);
      }
      for (let seed = entry.seedStart; seed <= entry.seedEnd; seed++) {
        const lane = laneOfSeed.get(seed);
        if (lane !== undefined) {
          bucket.lanes.push(lane);
          bucket.seeds.push(seed);
        }
      }
    }
    metaLanes.set(meta, byEnv);
  }
  return byEnv.get(envId) ?? EMPTY_LANES;
}

const at = (slice: Float32Array, width: number, row: number, col: number): number => slice[row * width + col] ?? NaN;

const derived = new WeakMap<Uint32Array, Map<string, { slice: Float32Array | undefined; value: unknown }>>();

export function cached<T>(rec: Recording, key: string, make: () => T): T {
  let byKey = derived.get(rec.ends);
  if (byKey === undefined) derived.set(rec.ends, (byKey = new Map()));
  const slash = key.indexOf('/');
  const envId = slash >= 0 ? key.slice(slash + 1) : '';
  const slice = envId ? rec.envSeries[envId] : undefined;
  const hit = byKey.get(key);
  if (hit !== undefined && hit.slice === slice) return hit.value as T;
  const value = make();
  byKey.set(key, { slice, value });
  return value;
}

export function percentileSorted(sorted: readonly number[], q: number): number {
  const pos = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const a = sorted[lo] ?? NaN;
  const b = sorted[Math.ceil(pos)] ?? NaN;
  return a + (b - a) * (pos - lo);
}

export function iqmSorted(sorted: readonly number[]): number {
  const drop = Math.floor(sorted.length / 4);
  const slice = sorted.length - 2 * drop > 0 ? sorted.slice(drop, sorted.length - drop) : sorted;
  return slice.reduce((sum, v) => sum + v, 0) / slice.length;
}

export interface Rates {
  x: number[];
  perLane: (number | null)[][];
  iqm: (number | null)[];
  p10: (number | null)[];
  p90: (number | null)[];
}

export const rateWindow = (steps: number): number => Math.max(Math.floor(steps / 5), 1);

export function windowedRates(rec: Recording, envId: string, lanes: readonly number[], win: number, rate = (sum: number, steps: number) => sum / steps): Rates {
  const slice = rec.envSeries[envId];
  if (!slice) return { x: [], perLane: lanes.map(() => []), iqm: [], p10: [], p90: [] };
  const allLanes = envLanes(rec.meta, envId).lanes;
  const cols = lanes.map(l => allLanes.indexOf(l));
  const width = allLanes.length;
  const windows = Math.min(rec.windows, Math.floor(slice.length / Math.max(1, width)));
  const priorRow = new Int32Array(windows);
  const spans = new Float64Array(windows);
  let j = 0;
  for (let i = 0; i < windows; i++) {
    const endI = rec.ends[i] ?? 0;
    while (j < windows && (rec.ends[j] ?? 0) <= endI - win) j++;
    priorRow[i] = j - 1;
    spans[i] = endI - (j < 1 ? 0 : rec.ends[j - 1] ?? 0);
  }
  const out: Rates = { x: [], perLane: lanes.map(() => []), iqm: [], p10: [], p90: [] };
  for (let r = 0; r < windows; r++) {
    const finite: number[] = [];
    const jj = priorRow[r] ?? -1;
    const span = spans[r] ?? 0;
    cols.forEach((col, i) => {
      const si = col >= 0 ? at(slice, width, r, col) : NaN;
      const sj = col >= 0 && jj >= 0 ? at(slice, width, jj, col) : 0;
      const v = span > 0 ? rate(si - sj, span) : NaN;
      out.perLane[i]!.push(Number.isFinite(v) ? v : null);
      if (Number.isFinite(v)) finite.push(v);
    });
    finite.sort((a, b) => a - b);
    out.x.push(rec.ends[r] ?? 0);
    out.iqm.push(finite.length > 0 ? iqmSorted(finite) : null);
    out.p10.push(finite.length > 0 ? percentileSorted(finite, 10) : null);
    out.p90.push(finite.length > 0 ? percentileSorted(finite, 90) : null);
  }
  return out;
}

export function deliveredRate(rec: Recording, lane: number): number | null {
  const v = rec.finalRate[lane];
  return v !== undefined && Number.isFinite(v) ? v : null;
}

export function deathStep(rec: Recording, lane: number): number | null {
  const step = rec.health[lane];
  return step === undefined || step === HEALTH_ALIVE ? null : step;
}

export function survival(rec: Recording, envId: string, lanes: readonly number[]): { x: number[]; surviving: number[]; positive: number[] } {
  const slice = rec.envSeries[envId];
  const allLanes = envLanes(rec.meta, envId).lanes;
  const cols = lanes.map((lane) => allLanes.indexOf(lane));
  const width = allLanes.length;
  const deaths = lanes.map((lane) => deathStep(rec, lane) ?? Infinity);
  const out = { x: [] as number[], surviving: [] as number[], positive: [] as number[] };
  const n = Math.max(1, lanes.length);
  for (let r = 0; r < rec.windows; r++) {
    const step = rec.ends[r] ?? 0;
    out.x.push(step);
    out.surviving.push(deaths.filter((d) => d > step).length / n);
    out.positive.push(slice ? cols.filter((col) => col >= 0 && at(slice, width, r, col) > 0).length / n : 0);
  }
  return out;
}
