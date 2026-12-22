import { createHash } from 'node:crypto';
import { watch } from 'node:fs';
import { mkdir, readFile, readdir, realpath, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import index from './index.html';
import wgsl from './wgsl';
import { textSocket, type TextSession } from './textServer';
import { needsSharedTable, type EnvDescriptor } from './src/data/envs';
import { POLICIES, ENGINE_FILES, HEALTH_ALIVE, JUDGE_FILE, RECORDED_ENGINE, packSummary, type Baselines, type Meta, type RunIndexEntry } from './src/data/layout';

const REPO = resolve(import.meta.dir, '..');
const BENCH = join(REPO, '.oak-benchmarks');
const PUBLIC = resolve(import.meta.dir, 'public');
const BEST = join(REPO, 'best');
const BUNDLER_BUILD = resolve(import.meta.dir, 'native', 'build.sh');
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
  const seeds = m.envSchedule.flatMap(e => Array.from({ length: e.seedEnd - e.seedStart + 1 }, (_, i) => e.seedStart + i));
  if (seeds.length !== m.batch || m.seeds.length !== m.batch || seeds.some((seed, i) => seed !== m.seeds[i])) throw new HttpError(500, 'Recording lane schedule is inconsistent');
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

async function selection() {
  const best = (await readFile(BEST, 'utf8')).trim();
  const path = join(BENCH, `suite-${best}`);
  const current = await present(path) ? (await readFile(path, 'utf8')).trim() : best;
  if (!/^[a-f0-9]{40}$/.test(current)) throw new Error('Invalid suite recording');
  return { best, current };
}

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

const binaries = new Map<string, Promise<string>>();
const sockets = new Map<string, Promise<string>>();
const bundlers = new Map<string, ReturnType<typeof Bun.spawn>>();
let buildQueue = Promise.resolve();
let nextSocket = 0;

function bundlerBinary(root: string): Promise<string> {
  const existing = binaries.get(root);
  if (existing) return existing;
  const pending = buildQueue.then(async () => {
    const proc = Bun.spawn(['sh', BUNDLER_BUILD, root], { cwd: REPO, stdout: 'pipe', stderr: 'pipe' });
    const [output, err, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
    if (code !== 0 || !output.trim()) throw new Error(`oak-bundler build failed: ${err}`);
    return output.trim();
  });
  buildQueue = pending.then(() => {}, () => {});
  binaries.set(root, pending);
  pending.catch(() => { binaries.delete(root); });
  return pending;
}

async function getBundlerSock(root: string): Promise<string> {
  const binary = await bundlerBinary(root);
  const existing = sockets.get(binary);
  if (existing) return existing;
  const socket = resolve(import.meta.dir, '.cache', `oak-bundler.${process.pid}.${nextSocket++}.sock`);
  const boot = (async () => {
    await unlink(socket).catch(err => { if (!missing(err)) throw err; });
    const proc = Bun.spawn([binary, socket], { cwd: REPO, stdin: 'pipe', stdout: 'pipe', stderr: 'inherit' });
    bundlers.set(socket, proc);
    void proc.exited.then(() => {
      bundlers.delete(socket);
      if (sockets.get(binary) === boot) sockets.delete(binary);
    });
    const reader = proc.stdout.getReader();
    const decoder = new TextDecoder();
    let text = '';
    try {
      while (!text.includes('\n')) {
        const { value, done } = await reader.read();
        if (done) throw new Error('oak-bundler exited before READY');
        text += decoder.decode(value, { stream: true });
      }
      if (!text.trim().startsWith('READY')) throw new Error(`Unexpected oak-bundler banner: ${text}`);
      return socket;
    } catch (error) {
      proc.kill();
      throw error;
    } finally {
      reader.releaseLock();
    }
  })();
  sockets.set(binary, boot);
  boot.catch(() => { if (sockets.get(binary) === boot) sockets.delete(binary); });
  return boot;
}

process.on('exit', () => {
  for (const [socket, proc] of bundlers) {
    proc.kill();
    void unlink(socket).catch(() => {});
  }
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

function hasValidFooter(chunks: Uint8Array[], totalBytes: number, expected: bigint): boolean {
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
  return view.getUint32(0, true) === FOOTER_MAGIC && view.getBigUint64(4, true) === expected && view.getUint32(12, true) === HEALTH_ALIVE;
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
        getBundlerSock(root),
      ]);
      await mkdir(dir, { recursive: true });
      if (job.aborted) return;
      const expectedHex = hashes[lane]!.toString(16).padStart(16, '0');
      if (!POLICIES.includes(m.policy)) throw new HttpError(400, 'Unknown policy');
      const reqLine = `${prio} STREAM ${envId} ${POLICIES.indexOf(m.policy)} ${seed} ${m.steps} ${diskPath} ${expectedHex}\n`;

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
            if (!hasValidFooter(job.chunks, job.totalBytes, hashes[lane]!)) {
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
  if (laneDescriptor(m, lane).envId === 'Text') throw new HttpError(400, 'Text requires a native stream');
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
  if (!m || !Number.isInteger(lane) || lane < 0 || lane >= m.batch || laneDescriptor(m, lane).envId === 'Text') return;
  const key = `${root}:${lane}`;
  if (bundleRamCache.has(key) || activeStreams.has(key)) return;
  if (await present(join(root, 'bundles', `${lane}.oakb`))) return;
  if (epoch < prewarmEpoch || activeStreams.has(key)) return;
  startStreamJob(root, lane, m, 1, epoch);
}

const sharing = new Map<string, Promise<Uint8Array<ArrayBuffer>>>();
async function sharedPayload(id: string, envId: string): Promise<Uint8Array<ArrayBuffer>> {
  if (!needsSharedTable(envId) || !/^[\w-]+$/.test(envId)) throw new HttpError(400, 'Invalid shared table');
  const root = await runRoot(id);
  const binary = await bundlerBinary(root);
  const diskPath = join(dirname(binary), `shared-${envId}.bin.gz`);
  const hit = sharing.get(diskPath);
  if (hit) return hit;
  const p = (async (): Promise<Uint8Array<ArrayBuffer>> => {
    if (await present(diskPath)) {
      const b = await readFile(diskPath);
      return new Uint8Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)) as Uint8Array<ArrayBuffer>;
    }
    const rawTmp = `${diskPath}.${process.pid}.raw`;
    try {
      const sockPath = await getBundlerSock(root);
      const reply = await new Promise<string>((resolvePromise, rejectPromise) => {
        let text = '';
        void Bun.connect({
          unix: sockPath,
          socket: {
            open(s) { s.write(`0 SHARED ${envId} ${rawTmp}\n`); },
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
  sharing.set(diskPath, p);
  try { return await p; } finally { sharing.delete(diskPath); }
}

async function textRecordings(root: string, selected: Meta) {
  const block = selected.envSchedule.find(env => env.envId === 'Text');
  if (!block || !selected.finishedAt || selected.timingOnly || selected.policy !== 'oak' ||
      !await present(join(root, 'text-replay.json'))) return null;
  const [manifest, report] = await Promise.all([
    readFile(join(root, JUDGE_FILE), 'utf8'), readFile(join(root, 'text-replay.json'), 'utf8'),
  ]);
  const links: Baselines = JSON.parse(manifest);
  const replay = JSON.parse(report);
  if (replay.recording !== basename(root) || replay.bytes !== selected.steps * (block.seedEnd + 1 - block.seedStart) ||
      replay.generatedBytesPerPeer !== replay.bytes || !Array.isArray(replay.policies) || replay.policies.length !== POLICIES.length ||
      !Number.isSafeInteger(replay.transitionsPerByte) || replay.transitionsPerByte <= 0) return null;
  const ids = new Map<Meta['policy'], string>();
  for (const policy of POLICIES) {
    const id = policy === 'oak' ? basename(root) : links[policy]?.Text;
    const rows = replay.policies.filter((row: { policy: string }) => row.policy === policy);
    if (!id || rows.length !== 1 || rows[0].recording !== id || !/^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(id)) return null;
    ids.set(policy, id);
  }
  if (new Set(ids.values()).size !== POLICIES.length) return null;
  const files = [RECORDED_ENGINE, 'text-state/proof.json', 'text-playback.json'];
  const ready = await Promise.all([...ids.values()].flatMap(id => files.map(file => present(join(BENCH, id, file)))));
  if (!ready.every(Boolean)) return null;
  return { block, ids, transitionsPerByte: replay.transitionsPerByte as number };
}

async function runs(): Promise<RunIndexEntry[]> {
  const { best, current } = await selection(), horizon = (await meta(join(BENCH, current))).steps;
  const entries = await Promise.all((await readdir(BENCH, { withFileTypes: true })).filter(entry => entry.isDirectory() && !entry.name.startsWith('.')).map(async directory => {
    const id = directory.name;
    const m = await cachedMeta(join(BENCH, id));
    if (!m || m.policy !== 'oak' || m.steps !== horizon || m.timingOnly) return null;
    const textReady = Boolean(await textRecordings(join(BENCH, id), m));
    return { id, current: id === current, textReady, envIds: m.envSchedule.map(e => e.envId), steps: m.steps, startedAt: m.startedAt, inFlight: m.finishedAt === undefined, policy: m.policy, role: id === best ? 'best' : null } satisfies RunIndexEntry;
  }));
  if (!entries.some(entry => entry?.current && !entry.inFlight)) throw new Error('Incomplete suite recording');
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

function validatedSeries(m: Meta, ends: Buffer, sums: Buffer): { ends: Uint32Array; sums: Float32Array } {
  if (!m.finishedAt || !Number.isSafeInteger(m.steps) || m.steps <= 0 || !Number.isSafeInteger(m.window) || m.window <= 0 || m.batch <= 0) {
    throw new HttpError(500, 'Invalid or unfinished recording');
  }
  const windows = Math.ceil(m.steps / m.window);
  if (ends.byteLength !== windows * Uint32Array.BYTES_PER_ELEMENT || sums.byteLength !== windows * m.batch * Float32Array.BYTES_PER_ELEMENT) {
    throw new HttpError(500, 'Incomplete reward series');
  }
  const endpoints = new Uint32Array(ends.buffer.slice(ends.byteOffset, ends.byteOffset + ends.byteLength));
  for (let i = 0; i < windows; i++) {
    if (endpoints[i] !== Math.min((i + 1) * m.window, m.steps)) throw new HttpError(500, 'Invalid reward endpoint');
  }
  return { ends: endpoints, sums: new Float32Array(sums.buffer.slice(sums.byteOffset, sums.byteOffset + sums.byteLength)) };
}

const summaries = new Map<string, { stamp: number; data: Promise<EncodedPayload> }>();
async function summaryPayload(root: string): Promise<EncodedPayload> {
  const stamp = (await stat(join(root, ENGINE_FILES.meta))).mtimeMs;
  if (summaries.get(root)?.stamp === stamp) return summaries.get(root)!.data;
  const data = (async () => {
    const m = await meta(root);
    const [baselineText, ends, sums, hashes, health] = await Promise.all([
      m.policy === 'oak' ? readFile(join(root, JUDGE_FILE), 'utf8') : '{}',
      ...[ENGINE_FILES.ends, ENGINE_FILES.rewardSum, ENGINE_FILES.hash, ENGINE_FILES.health].map(file => readFile(join(root, file))),
    ]);
    const bytes = (b: Buffer): ArrayBuffer => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
    const series = validatedSeries(m, ends!, sums!);
    const status = new Uint32Array(bytes(health!));
    const lanes = m.batch;
    const finalRate = new Float32Array(lanes);
    const offset = series.sums.length - lanes;
    for (let lane = 0; lane < lanes; lane++) {
      const total = series.sums[offset + lane]!;
      if (!Number.isFinite(total) || status[lane] !== HEALTH_ALIVE) throw new HttpError(500, `Unhealthy lane ${lane}`);
      finalRate[lane] = total / m.steps;
    }
    const links = JSON.parse(baselineText) as Baselines;
    if (m.policy === 'oak') {
      for (const { envId } of m.envSchedule) {
        for (const policy of POLICIES) {
          if (policy !== 'oak' && !links[policy]?.[envId]) throw new HttpError(500, `Missing ${policy} baseline for ${envId}`);
        }
      }
    }
    const packed = packSummary(m, links, series.ends, finalRate, new BigUint64Array(bytes(hashes!)), status);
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
    const series = validatedSeries(m, ends, sumsBuf);
    return { m, windows: series.ends.length, lanes: m.batch, sums: series.sums };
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

async function warmStartup(): Promise<void> {
  const root = join(BENCH, (await selection()).current);
  const [m, baselineText] = await Promise.all([
    cachedMeta(root),
    readFile(join(root, JUDGE_FILE), 'utf8'),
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

async function textEvidence(root: string, policy: Meta['policy'], seed: number, steps: number) {
  const [sources, proof, playback] = await Promise.all([
    readFile(join(root, 'sources.json'), 'utf8'),
    readFile(join(root, 'text-state', 'proof.json'), 'utf8'),
    readFile(join(root, 'text-playback.json'), 'utf8'),
  ]);
  const identity = JSON.parse(sources);
  const digest = identity.envs.Text;
  const data = JSON.parse(proof);
  const checked = JSON.parse(playback);
  if (checked.proofSHA256 !== createHash('sha256').update(proof).digest('hex') || checked.seeds !== data.audit.lanes) {
    throw new HttpError(400, 'Text playback evidence disagrees with the recording');
  }
  const { transitionsPerByte, streams, lanes, bytesPerLane, withheldOutcomesPerLane } = data.audit;
  const feedback = steps * transitionsPerByte;
  if (!Number.isSafeInteger(transitionsPerByte) || transitionsPerByte <= 0 || !Number.isSafeInteger(feedback) ||
      !Number.isSafeInteger(withheldOutcomesPerLane) || withheldOutcomesPerLane <= 0 ||
      bytesPerLane !== steps || !Array.isArray(streams) || streams.length !== lanes ||
      streams.some(row => row.sourceFeedback !== feedback || row.generatedFeedback !== feedback ||
        row.drawChecks !== feedback || row.outcomeChecks !== withheldOutcomesPerLane)) {
    throw new HttpError(400, 'Incomplete Text feedback, draw or outcome evidence');
  }
  const lane = streams.find((row: { seed: number }) => row.seed === seed);
  if (identity.policy !== policy || identity.policyDigest !== data.policyDigest ||
      data.policy !== policy || data.recording !== basename(root) || !digest || data.textDigest !== digest || !lane?.visibleSHA256) {
    throw new HttpError(400, 'Invalid Text proof');
  }
  return { digest, transitionsPerByte, source: lane.visibleSHA256, hash: lane.rewardHash, binary: data.recordedBinarySHA256 };
}

async function textSession(id: string, query: URLSearchParams): Promise<TextSession> {
  const policy = POLICIES.find(p => p === query.get('policy'));
  const seed = Number(query.get('seed'));
  if (!policy || !query.has('seed') || !Number.isSafeInteger(seed)) throw new HttpError(400, 'Invalid Text selection');
  const root = await runRoot(id);
  const selected = await cachedMeta(root);
  if (!selected) throw new HttpError(404, 'Unknown recording');
  const replay = await textRecordings(root, selected);
  const recording = replay?.ids.get(policy);
  if (!replay || !recording) throw new HttpError(409, 'Incomplete Text replay evidence');
  const { block } = replay;
  if (seed < block.seedStart || seed > block.seedEnd) throw new HttpError(400, 'Unknown Text seed');
  const policyRoot = await runRoot(recording);
  const binary = join(policyRoot, RECORDED_ENGINE);
  if (await realpath(root) !== root || await realpath(policyRoot) !== policyRoot || await realpath(binary) !== binary) {
    throw new HttpError(400, 'Invalid Text recording path');
  }
  const primary = textEvidence(root, selected.policy, seed, selected.steps);
  const evidence = policyRoot === root ? primary : textEvidence(policyRoot, policy, seed, selected.steps);
  const [m, hashes, expected, measured, executable] = await Promise.all([
    cachedMeta(policyRoot), cachedHashes(policyRoot), primary, evidence, readFile(binary),
  ]);
  const schedule = m?.envSchedule.find(row => row.envId === 'Text');
  const lane = m?.seeds.indexOf(seed) ?? -1;
  const selectedLane = selected.seeds.indexOf(seed);
  if (!m?.finishedAt || m.timingOnly || m.policy !== policy || m.steps !== selected.steps ||
      !schedule || block.seedStart !== schedule.seedStart || block.seedEnd !== schedule.seedEnd ||
      measured.binary !== createHash('sha256').update(executable).digest('hex') || !block.actions || block.actions !== schedule.actions || block.obs !== schedule.obs || block.box !== schedule.box ||
      expected.transitionsPerByte !== measured.transitionsPerByte || replay.transitionsPerByte !== measured.transitionsPerByte ||
      selectedLane < 0 || lane < 0 || laneDescriptor(selected, selectedLane).envId !== 'Text' || laneDescriptor(m, lane).envId !== 'Text' ||
      hashes.length !== m.batch || measured.digest !== expected.digest || measured.source !== expected.source ||
      measured.hash !== hashes[lane]!.toString(16).padStart(16, '0')) {
    throw new HttpError(400, 'Text recording does not match this selection');
  }
  return { cwd: REPO, policyRoot, policy, seed, recording, steps: m.steps, transitionsPerByte: measured.transitionsPerByte,
    textDigest: measured.digest, rewardHash: measured.hash };
}

const server = Bun.serve({
  websocket: textSocket,
  port: Number(process.env.PORT ?? 3000),
  development: { hmr: true, console: true },
  idleTimeout: 0,
  routes: {
    '/': index,
    '/api/catalog': async req => Response.json((await recordedEngine(await runRoot(new URL(req.url).searchParams.get('run') ?? (await selection()).current))).catalog),
    '/api/runs': async () => Response.json(await runs()),
    '/api/runs/:id/text': async (req, server) => {
      const url = new URL(req.url);
      if (!['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname) || req.headers.get('origin') !== url.origin) throw new HttpError(403, 'Local Text replay only');
      const data = await textSession(req.params.id, url.searchParams);
      if (!server.upgrade(req, { data })) throw new HttpError(400, 'Text requires WebSocket');
    },
    '/api/runs/:id/summary': async req => sendEncoded(req, await summaryPayload(await runRoot(req.params.id)), 'application/octet-stream', 'no-cache'),
    '/api/runs/:id/env/:envId': async req => sendEncoded(req, await envSeriesPayload(await runRoot(req.params.id), decodeURIComponent(req.params.envId)), 'application/octet-stream', 'public, max-age=3600'),
    '/api/runs/:id/replay/:lane': async req => bundleResponse(await runRoot(req.params.id), Number(req.params.lane)),
    '/api/runs/:id/shared/:envId': async req => sendGz(req, await sharedPayload(req.params.id, req.params.envId), 'application/octet-stream', 'public, max-age=31536000, immutable'),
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
