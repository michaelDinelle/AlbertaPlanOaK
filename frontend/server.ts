import { watch } from 'node:fs';
import { mkdir, readFile, readdir, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import index from './index.html';
import wgsl from './wgsl';
import type { EnvDescriptor } from './src/data/envs';
import { ENGINE_FILES, JUDGE_FILE, RECORDED_ENGINE, packSummary, type Baselines, type Meta, type Policy, type RunIndexEntry } from './src/data/layout';

const REPO = resolve(import.meta.dir, '..');
const BENCH = join(REPO, '.oak-benchmarks');
const PUBLIC = resolve(import.meta.dir, 'public');
const BEST = join(REPO, 'best');
const BUNDLER_BIN = resolve(import.meta.dir, '.cache', 'oak-bundler');
const BUNDLER_BUILD = resolve(import.meta.dir, 'native', 'build.sh');
const BUNDLER_SOCK = resolve(import.meta.dir, '.cache', `oak-bundler.${process.pid}.sock`);
const POLICY_INDEX: Record<Policy, number> = { oak: 0, ppo: 1, random: 2, oracle: 3 };
const FOOTER_MAGIC = 0x544f4f46;

class HttpError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

const missing = (error: unknown): boolean => (error as NodeJS.ErrnoException).code === 'ENOENT';
const present = async (path: string): Promise<boolean> => stat(path).then(() => true, error => { if (missing(error)) return false; throw error; });
const meta = async (root: string): Promise<Meta> => {
  const m = JSON.parse(await readFile(join(root, ENGINE_FILES.meta), 'utf8')) as Meta;
  for (const field of ['seeds', 'steps', 'batch', 'window', 'policy', 'startedAt', 'envSchedule'] as const) {
    if (!(field in m)) throw new HttpError(500, `${root}/meta.json lacks ${field}`);
  }
  if (m.seeds.length !== m.batch || m.envSchedule.flatMap(e => Array.from({ length: e.seedEnd - e.seedStart + 1 }, (_, i) => e.seedStart + i)).some((seed, i) => seed !== m.seeds[i])) throw new HttpError(500, 'Recording lane schedule is inconsistent');
  return m;
};

async function runRoot(id: string): Promise<string> {
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(id)) throw new HttpError(400, 'Invalid recording ID');
  const root = join(BENCH, id);
  if (!(await present(join(root, ENGINE_FILES.meta)))) throw new HttpError(404, `Unknown recording ${id}`);
  return root;
}

interface RecordedEngine {
  path: string;
  catalog: EnvDescriptor[];
}

const engines = new Map<string, { stamp: string; engine: Promise<RecordedEngine> }>();
async function recordedEngine(root: string): Promise<RecordedEngine> {
  const path = join(root, RECORDED_ENGINE);
  const info = await stat(path).catch(error => { if (missing(error)) throw new HttpError(500, `${root} carries no recorded engine`); throw error; });
  const stamp = `${info.mtimeMs}/${info.size}`, hit = engines.get(root);
  if (hit?.stamp === stamp) return hit.engine;
  const engine = (async () => {
    const proc = Bun.spawn([path, 'envs'], { cwd: REPO, stdout: 'pipe', stderr: 'pipe' });
    const [text, errors, exit] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
    if (exit) throw new Error(`Environment catalog failed: ${errors}`);
    const catalog = JSON.parse(text) as EnvDescriptor[];
    if (!catalog.length || new Set(catalog.map(e => e.envId)).size !== catalog.length) throw new Error('Invalid environment catalog');
    return { path, catalog };
  })();
  engines.set(root, { stamp, engine });
  engine.catch(() => { if (engines.get(root)?.engine === engine) engines.delete(root); });
  return engine;
}

const bestId = async (): Promise<string> => (await readFile(BEST, 'utf8')).trim();

const metas = new Map<string, { stamp: number; meta: Promise<Meta> }>();
async function cachedMeta(root: string): Promise<Meta | null> {
  const stamp = await stat(join(root, ENGINE_FILES.meta)).then(info => info.mtimeMs, error => { if (missing(error)) return null; throw error; });
  if (stamp === null) return null;
  const hit = metas.get(root);
  if (hit?.stamp === stamp) return hit.meta;
  const pending = meta(root);
  metas.set(root, { stamp, meta: pending });
  pending.catch(() => { if (metas.get(root)?.meta === pending) metas.delete(root); });
  return pending;
}

const hashCache = new Map<string, { stamp: number; hashes: Promise<BigUint64Array> }>();
async function cachedHashes(root: string): Promise<BigUint64Array> {
  const p = join(root, ENGINE_FILES.hash);
  const stamp = (await stat(p)).mtimeMs;
  const hit = hashCache.get(root);
  if (hit?.stamp === stamp) return hit.hashes;
  const pending = readFile(p).then(b => new BigUint64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
  hashCache.set(root, { stamp, hashes: pending });
  pending.catch(() => { if (hashCache.get(root)?.hashes === pending) hashCache.delete(root); });
  return pending;
}

function laneDescriptor(m: Meta, lane: number): { envId: string; seed: number } {
  let cursor = 0;
  for (const row of m.envSchedule) {
    const count = row.seedEnd - row.seedStart + 1;
    if (lane < cursor + count) return { envId: row.envId, seed: row.seedStart + (lane - cursor) };
    cursor += count;
  }
  throw new HttpError(404, `Unknown lane ${lane}`);
}

let bundlerProc: ReturnType<typeof Bun.spawn> | null = null;
let bundlerReady: Promise<string> | null = null;
let bundlerBuildPromise: Promise<void> | null = null;

async function ensureBundlerBinary(): Promise<void> {
  if (await present(BUNDLER_BIN)) return;
  bundlerBuildPromise ??= (async () => {
    const proc = Bun.spawn(['sh', BUNDLER_BUILD], { cwd: REPO, stdout: 'pipe', stderr: 'pipe' });
    const [err, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
    if (code !== 0) throw new Error(`oak-bundler build failed: ${err}`);
  })();
  try {
    await bundlerBuildPromise;
  } finally {
    bundlerBuildPromise = null;
  }
}

async function getBundlerSock(): Promise<string> {
  if (bundlerReady) return bundlerReady;
  const boot = (async (): Promise<string> => {
    await ensureBundlerBinary();
    await unlink(BUNDLER_SOCK).catch(() => {});
    const proc = Bun.spawn([BUNDLER_BIN, BUNDLER_SOCK], { cwd: REPO, stdin: 'pipe', stdout: 'pipe', stderr: 'inherit' });
    bundlerProc = proc;
    const reader = (proc.stdout as ReadableStream<Uint8Array>).getReader();
    const decoder = new TextDecoder();
    let text = '';
    while (!text.includes('\n')) {
      const { value, done } = await reader.read();
      if (done) throw new Error('oak-bundler exited before READY');
      text += decoder.decode(value, { stream: true });
    }
    reader.releaseLock();
    if (!text.trim().startsWith('READY')) throw new Error(`Unexpected oak-bundler banner: ${text}`);
    void proc.exited.then(() => {
      if (bundlerProc === proc) {
        bundlerProc = null;
        bundlerReady = null;
      }
    });
    return BUNDLER_SOCK;
  })();
  bundlerReady = boot;
  boot.catch(() => { if (bundlerReady === boot) bundlerReady = null; });
  return boot;
}

process.on('exit', () => {
  try { bundlerProc?.kill(); } catch {}
  try { void unlink(BUNDLER_SOCK); } catch {}
});

const BUNDLE_RAM_BUDGET = 128 * 1024 * 1024;
const BUNDLE_RAM_MAX_ITEM = 8 * 1024 * 1024;
const bundleRamCache = new Map<string, Uint8Array<ArrayBuffer>>();
let bundleRamBytes = 0;

function getRamBundle(key: string): Uint8Array<ArrayBuffer> | null {
  const hit = bundleRamCache.get(key);
  if (!hit) return null;
  bundleRamCache.delete(key);
  bundleRamCache.set(key, hit);
  return hit;
}

function putRamBundle(key: string, buf: Uint8Array<ArrayBuffer>): void {
  if (buf.byteLength > BUNDLE_RAM_MAX_ITEM) return;
  const prev = bundleRamCache.get(key);
  if (prev) {
    bundleRamBytes -= prev.byteLength;
    bundleRamCache.delete(key);
  }
  while (bundleRamBytes + buf.byteLength > BUNDLE_RAM_BUDGET) {
    const oldest = bundleRamCache.keys().next().value;
    if (oldest === undefined) break;
    const oldVal = bundleRamCache.get(oldest)!;
    bundleRamBytes -= oldVal.byteLength;
    bundleRamCache.delete(oldest);
  }
  bundleRamCache.set(key, buf);
  bundleRamBytes += buf.byteLength;
}

interface StreamListener {
  push(chunk: Uint8Array): void;
  close(): void;
  fail(err: Error): void;
}

interface StreamJob {
  key: string;
  prio: 0 | 1;
  epoch: number;
  promoted: boolean;
  started: boolean;
  done: boolean;
  aborted: boolean;
  error: Error | null;
  chunks: Uint8Array[];
  totalBytes: number;
  socket: { end(): void; terminate(): void } | null;
  listeners: Set<StreamListener>;
}

const activeStreams = new Map<string, StreamJob>();
let prewarmEpoch = 0;

function hasValidFooter(chunks: Uint8Array[], totalBytes: number): boolean {
  if (totalBytes < 96) return false;
  const tail = new Uint8Array(16);
  let need = 16;
  for (let i = chunks.length - 1; i >= 0 && need > 0; i--) {
    const c = chunks[i]!;
    const take = Math.min(need, c.byteLength);
    tail.set(c.subarray(c.byteLength - take), need - take);
    need -= take;
  }
  const view = new DataView(tail.buffer);
  return view.getUint32(0, true) === FOOTER_MAGIC;
}

function abortStream(job: StreamJob): void {
  if (job.done || job.aborted) return;
  job.aborted = true;
  if (activeStreams.get(job.key) === job) activeStreams.delete(job.key);
  try { job.socket?.terminate(); } catch {}
  job.socket = null;
  const err = new Error('Bundle stream cancelled');
  for (const listener of job.listeners) listener.fail(err);
  job.listeners.clear();
}

function startStreamJob(root: string, lane: number, m: Meta, prio: 0 | 1, epoch: number): StreamJob {
  const key = `${root}:${lane}`;
  const job: StreamJob = {
    key,
    prio,
    epoch,
    promoted: prio === 0,
    started: false,
    done: false,
    aborted: false,
    error: null,
    chunks: [],
    totalBytes: 0,
    socket: null,
    listeners: new Set(),
  };
  activeStreams.set(key, job);

  void (async () => {
    try {
      const dir = join(root, 'bundles');
      const diskPath = join(dir, `${lane}.oakb`);
      const [{ envId, seed }, hashes, sockPath] = await Promise.all([
        Promise.resolve(laneDescriptor(m, lane)),
        cachedHashes(root),
        getBundlerSock(),
      ]);
      await mkdir(dir, { recursive: true });
      if (job.aborted) return;
      const expectedHex = hashes[lane]!.toString(16).padStart(16, '0');
      const reqLine = `${prio} STREAM ${envId} ${POLICY_INDEX[m.policy]} ${seed} ${m.steps} ${diskPath} ${expectedHex}\n`;

      const sock = await Bun.connect({
        unix: sockPath,
        socket: {
          open(s) {
            if (job.aborted) {
              s.terminate();
              return;
            }
            s.write(reqLine);
          },
          data(_s, raw) {
            if (job.aborted) return;
            const copy = new Uint8Array(raw.byteLength);
            copy.set(raw);
            job.started = true;
            job.chunks.push(copy);
            job.totalBytes += copy.byteLength;
            for (const listener of job.listeners) listener.push(copy);
          },
          close() {
            job.socket = null;
            if (activeStreams.get(key) === job) activeStreams.delete(key);
            if (job.aborted || job.done) return;
            job.done = true;
            if (!hasValidFooter(job.chunks, job.totalBytes)) {
              const err = new Error(`Incomplete or invalid bundle stream for ${envId} lane ${lane}`);
              job.error = err;
              for (const listener of job.listeners) listener.fail(err);
              job.listeners.clear();
              return;
            }
            if (job.totalBytes <= BUNDLE_RAM_MAX_ITEM) {
              const full = new Uint8Array(new ArrayBuffer(job.totalBytes));
              let off = 0;
              for (const c of job.chunks) { full.set(c, off); off += c.byteLength; }
              putRamBundle(key, full);
            }
            for (const listener of job.listeners) listener.close();
            job.listeners.clear();
          },
          error(_s, err) {
            job.socket = null;
            if (activeStreams.get(key) === job) activeStreams.delete(key);
            if (job.aborted || job.done) return;
            job.done = true;
            const e = err instanceof Error ? err : new Error(String(err));
            job.error = e;
            for (const listener of job.listeners) listener.fail(e);
            job.listeners.clear();
          },
        },
      });
      if (job.aborted) {
        sock.terminate();
      } else {
        job.socket = sock;
      }
    } catch (err) {
      if (activeStreams.get(key) === job) activeStreams.delete(key);
      if (!job.aborted && !job.done) {
        job.done = true;
        const e = err instanceof Error ? err : new Error(String(err));
        job.error = e;
        for (const listener of job.listeners) listener.fail(e);
        job.listeners.clear();
      }
    }
  })();

  return job;
}

function attachStreamResponse(job: StreamJob): Response {
  let listener: StreamListener | null = null;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of job.chunks) controller.enqueue(c);
      if (job.error) {
        controller.error(job.error);
        return;
      }
      if (job.done) {
        controller.close();
        return;
      }
      if (job.aborted) {
        controller.error(new Error('Bundle stream aborted'));
        return;
      }
      listener = {
        push(chunk) { try { controller.enqueue(chunk); } catch {} },
        close() { try { controller.close(); } catch {} },
        fail(err) { try { controller.error(err); } catch {} },
      };
      job.listeners.add(listener);
    },
    cancel() {
      if (listener) {
        job.listeners.delete(listener);
        listener = null;
      }
      if (job.listeners.size === 0) {
        job.promoted = false;
        if (job.prio === 0 && !job.done) abortStream(job);
        else if (job.prio === 1 && job.epoch < prewarmEpoch && !job.done) abortStream(job);
      }
    },
  });
  return new Response(body, {
    headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store' },
  });
}

async function bundleResponse(root: string, lane: number): Promise<Response> {
  const m = await cachedMeta(root);
  if (!m) throw new HttpError(404, 'Unknown recording');
  if (!Number.isInteger(lane) || lane < 0 || lane >= m.batch) throw new HttpError(404, `Invalid lane ${lane}`);
  const key = `${root}:${lane}`;
  const ram = getRamBundle(key);
  if (ram) {
    return new Response(ram, {
      headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'public, max-age=31536000, immutable' },
    });
  }
  const diskPath = join(root, 'bundles', `${lane}.oakb`);
  const diskFile = Bun.file(diskPath);
  if (await diskFile.exists()) {
    return new Response(diskFile, {
      headers: { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'public, max-age=31536000, immutable' },
    });
  }
  let job = activeStreams.get(key);
  if (job && job.prio === 1 && !job.started) {
    abortStream(job);
    job = undefined;
  }
  if (job) {
    job.promoted = true;
    return attachStreamResponse(job);
  }
  job = startStreamJob(root, lane, m, 0, prewarmEpoch);
  return attachStreamResponse(job);
}

async function prewarmLane(root: string, lane: number, epoch: number): Promise<void> {
  if (epoch < prewarmEpoch) return;
  const m = await cachedMeta(root);
  if (!m || !Number.isInteger(lane) || lane < 0 || lane >= m.batch) return;
  const key = `${root}:${lane}`;
  if (bundleRamCache.has(key) || activeStreams.has(key)) return;
  if (await present(join(root, 'bundles', `${lane}.oakb`))) return;
  if (epoch < prewarmEpoch || activeStreams.has(key)) return;
  startStreamJob(root, lane, m, 1, epoch);
}

let sharedGzPromise: Promise<Uint8Array<ArrayBuffer>> | null = null;
async function sharedPayload(): Promise<Uint8Array<ArrayBuffer>> {
  if (sharedGzPromise) return sharedGzPromise;
  const p = (async (): Promise<Uint8Array<ArrayBuffer>> => {
    const diskPath = join(BENCH, '.shared.bin.gz');
    await ensureBundlerBinary();
    const binStamp = (await stat(BUNDLER_BIN)).mtimeMs;
    const diskInfo = await stat(diskPath).catch(err => { if (missing(err)) return null; throw err; });
    if (diskInfo && diskInfo.mtimeMs >= binStamp) {
      const b = await readFile(diskPath);
      return new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)) as Uint8Array<ArrayBuffer>;
    }
    const rawTmp = join(BENCH, `.shared.${process.pid}.${Date.now()}.bin`);
    try {
      const sockPath = await getBundlerSock();
      const reply = await new Promise<string>((resolvePromise, rejectPromise) => {
        let text = '';
        void Bun.connect({
          unix: sockPath,
          socket: {
            open(s) { s.write(`0 SHARED ${rawTmp}\n`); },
            data(_s, d) { text += new TextDecoder().decode(d); },
            close() { resolvePromise(text.trim()); },
            error(_s, err) { rejectPromise(err); },
          },
        }).catch(rejectPromise);
      });
      if (!reply.startsWith('OK ')) throw new Error(`SHARED failed: ${reply}`);
      const rawBuf = await readFile(rawTmp);
      const gz = Bun.gzipSync(new Uint8Array(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength), { level: 6 }) as Uint8Array<ArrayBuffer>;
      const gzTmp = `${diskPath}.tmp.${process.pid}`;
      await writeFile(gzTmp, gz);
      await rename(gzTmp, diskPath);
      return gz;
    } finally {
      await unlink(rawTmp).catch(() => {});
    }
  })();
  sharedGzPromise = p;
  p.catch(() => { if (sharedGzPromise === p) sharedGzPromise = null; });
  return p;
}

async function runs(): Promise<RunIndexEntry[]> {
  const best = await bestId(), horizon = (await meta(join(BENCH, best))).steps;
  const entries = await Promise.all((await readdir(BENCH, { withFileTypes: true })).filter(entry => entry.isDirectory() && !entry.name.startsWith('.')).map(async directory => {
    const id = directory.name;
    const m = await cachedMeta(join(BENCH, id));
    if (!m || m.policy !== 'oak' || m.steps !== horizon || m.timingOnly) return null;
    return { id, envIds: m.envSchedule.map(e => e.envId), steps: m.steps, startedAt: m.startedAt, inFlight: m.finishedAt === undefined, policy: m.policy, role: id === best ? 'best' : null } satisfies RunIndexEntry;
  }));
  return entries.filter((entry): entry is NonNullable<typeof entry> => entry !== null).sort((a, b) => b.startedAt.localeCompare(a.startedAt) || b.id.localeCompare(a.id));
}

interface EncodedPayload {
  raw: Uint8Array<ArrayBuffer>;
  gz: Uint8Array<ArrayBuffer>;
}

function encodePayload(raw: Uint8Array<ArrayBuffer>): EncodedPayload {
  return { raw, gz: Bun.gzipSync(raw) };
}

function sendEncoded(req: Request, payload: EncodedPayload, contentType: string, cacheControl: string): Response {
  const acceptsGzip = /\bgzip\b/.test(req.headers.get('Accept-Encoding') ?? '');
  const body = acceptsGzip ? payload.gz : payload.raw;
  const headers: Record<string, string> = { 'Content-Type': contentType, 'Cache-Control': cacheControl, 'Vary': 'Accept-Encoding' };
  if (acceptsGzip) headers['Content-Encoding'] = 'gzip';
  return new Response(new Uint8Array(body), { headers });
}

function sendGz(req: Request, gz: Uint8Array<ArrayBuffer>, contentType: string, cacheControl: string): Response {
  const acceptsGzip = /\bgzip\b/.test(req.headers.get('Accept-Encoding') ?? '');
  if (acceptsGzip) {
    return new Response(new Uint8Array(gz), {
      headers: { 'Content-Type': contentType, 'Content-Encoding': 'gzip', 'Cache-Control': cacheControl, 'Vary': 'Accept-Encoding' },
    });
  }
  return new Response(new Uint8Array(Bun.gunzipSync(gz)), {
    headers: { 'Content-Type': contentType, 'Cache-Control': cacheControl, 'Vary': 'Accept-Encoding' },
  });
}

const summaries = new Map<string, { stamp: number; data: Promise<EncodedPayload> }>();
async function summaryPayload(root: string): Promise<EncodedPayload> {
  const stamp = (await stat(join(root, ENGINE_FILES.meta))).mtimeMs;
  if (summaries.get(root)?.stamp === stamp) return summaries.get(root)!.data;
  const data = (async () => {
    const [m, baselineText, ends, sums, hashes, health] = await Promise.all([
      meta(root), readFile(join(root, JUDGE_FILE), 'utf8').catch(error => { if (missing(error)) return '{}'; throw error; }),
      ...[ENGINE_FILES.ends, ENGINE_FILES.rewardSum, ENGINE_FILES.hash, ENGINE_FILES.health].map(file => readFile(join(root, file))),
    ]);
    const bytes = (b: Buffer): ArrayBuffer => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
    const endsU32 = new Uint32Array(bytes(ends!));
    const sumsF32 = new Float32Array(bytes(sums!));
    const lanes = m.batch;
    const windows = Math.min(endsU32.length, Math.floor(sumsF32.length / lanes));
    const finalRate = new Float32Array(lanes).fill(NaN);
    for (let lane = 0; lane < lanes; lane++) {
      for (let r = windows - 1; r >= 0; r--) {
        const v = sumsF32[r * lanes + lane]!;
        const step = endsU32[r] ?? 0;
        if (step > 0 && Number.isFinite(v)) { finalRate[lane] = v / step; break; }
      }
    }
    const packed = packSummary(m, JSON.parse(baselineText) as Baselines, endsU32.subarray(0, windows), finalRate, new BigUint64Array(bytes(hashes!)), new Uint32Array(bytes(health!)));
    return encodePayload(new Uint8Array(packed));
  })();
  summaries.set(root, { stamp, data });
  data.catch(() => { if (summaries.get(root)?.data === data) summaries.delete(root); });
  return data;
}

interface RewardMatrix {
  m: Meta;
  windows: number;
  lanes: number;
  sums: Float32Array;
}

const rewardMatrices = new Map<string, { stamp: number; data: Promise<RewardMatrix> }>();
async function cachedRewardMatrix(root: string): Promise<RewardMatrix> {
  const stamp = (await stat(join(root, ENGINE_FILES.meta))).mtimeMs;
  const hit = rewardMatrices.get(root);
  if (hit?.stamp === stamp) return hit.data;
  const data = (async () => {
    const [m, ends, sumsBuf] = await Promise.all([
      cachedMeta(root).then(v => { if (!v) throw new HttpError(404, 'Unknown recording'); return v; }),
      readFile(join(root, ENGINE_FILES.ends)),
      readFile(join(root, ENGINE_FILES.rewardSum)),
    ]);
    const lanes = m.batch;
    const windows = Math.min(Math.floor(ends.byteLength / 4), Math.floor(sumsBuf.byteLength / 4 / lanes));
    const sums = new Float32Array(sumsBuf.buffer.slice(sumsBuf.byteOffset, sumsBuf.byteOffset + windows * lanes * 4));
    return { m, windows, lanes, sums };
  })();
  rewardMatrices.set(root, { stamp, data });
  data.catch(() => { if (rewardMatrices.get(root)?.data === data) rewardMatrices.delete(root); });
  return data;
}

const ENV_SERIES_LRU_MAX = 256;
const envSeriesCache = new Map<string, { stamp: number; data: Promise<EncodedPayload> }>();
async function envSeriesPayload(root: string, envId: string): Promise<EncodedPayload> {
  const stamp = (await stat(join(root, ENGINE_FILES.meta))).mtimeMs;
  const key = `${root}:${envId}`;
  const hit = envSeriesCache.get(key);
  if (hit && hit.stamp === stamp) {
    envSeriesCache.delete(key);
    envSeriesCache.set(key, hit);
    return hit.data;
  }
  const data = (async () => {
    const { m, windows, lanes, sums } = await cachedRewardMatrix(root);
    const cols: number[] = [];
    let cursor = 0;
    for (const row of m.envSchedule) {
      const count = row.seedEnd - row.seedStart + 1;
      if (row.envId === envId) for (let i = 0; i < count; i++) cols.push(cursor + i);
      cursor += count;
    }
    if (cols.length === 0) throw new HttpError(404, `Unknown environment ${envId}`);
    const out = new Float32Array(windows * cols.length);
    for (let r = 0; r < windows; r++) {
      const srcBase = r * lanes;
      const dstBase = r * cols.length;
      for (let c = 0; c < cols.length; c++) out[dstBase + c] = sums[srcBase + cols[c]!]!;
    }
    return encodePayload(new Uint8Array(out.buffer));
  })();
  if (envSeriesCache.size >= ENV_SERIES_LRU_MAX) {
    const oldest = envSeriesCache.keys().next().value;
    if (oldest !== undefined) envSeriesCache.delete(oldest);
  }
  envSeriesCache.set(key, { stamp, data });
  data.catch(() => { if (envSeriesCache.get(key)?.data === data) envSeriesCache.delete(key); });
  return data;
}

let cachedWasm: { stamp: number; etag: string; payload: Promise<EncodedPayload> } | null = null;
async function wasmPayload(): Promise<{ etag: string; payload: EncodedPayload }> {
  const path = join(PUBLIC, 'oak.wasm');
  const info = await stat(path).catch(error => { if (missing(error)) throw new HttpError(404, 'oak.wasm is not built'); throw error; });
  const etag = `"${Math.floor(info.mtimeMs)}-${info.size}"`;
  if (cachedWasm && cachedWasm.stamp === info.mtimeMs && cachedWasm.etag === etag) {
    return { etag, payload: await cachedWasm.payload };
  }
  const payload = readFile(path).then(buf => encodePayload(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)));
  cachedWasm = { stamp: info.mtimeMs, etag, payload };
  payload.catch(() => { if (cachedWasm?.payload === payload) cachedWasm = null; });
  return { etag, payload: await payload };
}

type WorkerFiles = Map<string, Blob>;
let workers: Promise<WorkerFiles> | null = null, previousWorkers: WorkerFiles = new Map();
const buildWorkers = async (): Promise<WorkerFiles> => {
  const build = await Bun.build({ entrypoints: ['src/scenes/jbw/scentfield.worker.ts', 'src/theater/tape.worker.ts'].map(path => resolve(import.meta.dir, path)), target: 'browser', naming: { entry: '[name].[ext]' }, splitting: true, minify: true, plugins: [wgsl] });
  if (!build.success) throw new AggregateError(build.logs, 'Worker bundle failed');
  return new Map(build.outputs.map(output => [output.path.split('/').at(-1)!, output]));
};
const workerFile = async (name: string): Promise<Blob | undefined> => {
  workers ??= buildWorkers();
  return (await workers).get(name) ?? previousWorkers.get(name);
};
watch(resolve(import.meta.dir, 'src'), { recursive: true }, () => {
  if (workers === null) return;
  const stale = workers;
  workers = null;
  void stale.then(files => { previousWorkers = files; }, () => {});
});
await workerFile('tape.worker.js');
void sharedPayload().catch(() => {});

async function warmStartup(): Promise<void> {
  const best = await bestId();
  const root = join(BENCH, best);
  const [m, baselineText] = await Promise.all([
    cachedMeta(root),
    readFile(join(root, JUDGE_FILE), 'utf8').catch(() => '{}'),
    summaryPayload(root),
  ]);
  if (!m || m.envSchedule.length === 0) return;
  const baselines = JSON.parse(baselineText) as Baselines;
  const baselineIds = new Set<string>();
  for (const row of Object.values(baselines)) {
    for (const id of Object.values(row)) if (id) baselineIds.add(id);
  }
  await Promise.all([...baselineIds].map(id => runRoot(id).then(r => summaryPayload(r)).catch(() => {})));
  const firstEnv = m.envSchedule[0]!.envId;
  const epoch = prewarmEpoch;
  void prewarmLane(root, 0, epoch);
  for (const byEnv of Object.values(baselines)) {
    const bId = byEnv?.[firstEnv];
    if (!bId) continue;
    void runRoot(bId).then(async bRoot => {
      const bm = await cachedMeta(bRoot);
      if (!bm) return;
      let cursor = 0;
      for (const row of bm.envSchedule) {
        if (row.envId === firstEnv) {
          void prewarmLane(bRoot, cursor, epoch);
          break;
        }
        cursor += row.seedEnd - row.seedStart + 1;
      }
    }).catch(() => {});
  }
}
void warmStartup().catch(() => {});

async function publicFile(req: Request, cacheControl = 'public, max-age=86400'): Promise<Response> {
  const rel = decodeURIComponent(new URL(req.url).pathname).split('/').filter(s => s !== '' && s !== '..').join('/');
  const file = Bun.file(join(PUBLIC, rel));
  if (!(await file.exists())) throw new HttpError(404, `No file ${rel}`);
  return new Response(file, { headers: { 'Cache-Control': cacheControl } });
}

const server = Bun.serve({
  port: Number(process.env.PORT ?? 3000),
  development: { hmr: true, console: true },
  idleTimeout: 0,
  routes: {
    '/': index,
    '/api/catalog': async () => Response.json((await recordedEngine(join(BENCH, await bestId()))).catalog),
    '/api/runs': async () => Response.json(await runs()),
    '/api/runs/:id/summary': async req => sendEncoded(req, await summaryPayload(await runRoot(req.params.id)), 'application/octet-stream', 'no-cache'),
    '/api/runs/:id/env/:envId': async req => sendEncoded(req, await envSeriesPayload(await runRoot(req.params.id), decodeURIComponent(req.params.envId)), 'application/octet-stream', 'public, max-age=3600'),
    '/api/runs/:id/replay/:lane': async req => bundleResponse(await runRoot(req.params.id), Number(req.params.lane)),
    '/api/shared.bin': async req => sendGz(req, await sharedPayload(), 'application/octet-stream', 'public, max-age=31536000, immutable'),
    '/api/prewarm': {
      POST: async req => {
        const body = await req.json().catch(() => null) as { epoch?: number; items?: Array<{ runId?: string; lane?: number }> } | null;
        const rawItems = Array.isArray(body?.items) ? body.items.slice(0, 12) : [];
        const resolved: Array<{ root: string; lane: number; key: string }> = [];
        const keepKeys = new Set<string>();
        for (const item of rawItems) {
          if (typeof item?.runId !== 'string' || !Number.isInteger(item.lane)) continue;
          try {
            const root = await runRoot(item.runId);
            const key = `${root}:${item.lane}`;
            keepKeys.add(key);
            resolved.push({ root, lane: item.lane!, key });
          } catch {}
        }
        if (typeof body?.epoch === 'number' && Number.isFinite(body.epoch) && body.epoch > prewarmEpoch) {
          prewarmEpoch = body.epoch;
          for (const job of [...activeStreams.values()]) {
            if (job.prio !== 1 || job.promoted) continue;
            if (keepKeys.has(job.key)) {
              job.epoch = prewarmEpoch;
            } else if (job.epoch < prewarmEpoch) {
              abortStream(job);
            }
          }
        }
        const epoch = prewarmEpoch;
        for (const item of resolved) {
          void prewarmLane(item.root, item.lane, epoch).catch(() => {});
        }
        return new Response(null, { status: 204 });
      },
    },
    '/oak.wasm': async req => {
      const { etag, payload } = await wasmPayload();
      if (req.headers.get('If-None-Match') === etag) {
        return new Response(null, { status: 304, headers: { ETag: etag, 'Cache-Control': 'no-cache' } });
      }
      const res = sendEncoded(req, payload, 'application/wasm', 'no-cache');
      res.headers.set('ETag', etag);
      return res;
    },
    '/workers/:name': async req => {
      const file = await workerFile(req.params.name);
      return file
        ? new Response(file, { headers: { 'Content-Type': 'text/javascript; charset=utf-8', 'Cache-Control': 'no-store' } })
        : new Response('Unknown worker', { status: 404 });
    },
    '/posters/*': async req => publicFile(req).catch(error => { if (error instanceof HttpError && error.status === 404) return new Response(null, { status: 204 }); throw error; }),
    '/api/posters/:name': { POST: async req => { await Bun.write(join(PUBLIC, 'posters', `${req.params.name.replace(/[^\w-]/g, '')}.webp`), await req.arrayBuffer()); return new Response(null, { status: 204 }); } },
    '/terrain/*': req => publicFile(req, 'public, max-age=31536000, immutable'),
    '/textures/*': req => publicFile(req, 'public, max-age=31536000, immutable'),
  },
  fetch: () => new Response('Unknown endpoint', { status: 404 }),
  error: error => new Response(String(error), { status: error instanceof HttpError ? error.status : 500 }),
});
console.log(`serving ${BENCH} on ${server.url}`);
