import { environmentName, isTextStream, recordedEnvironments, type EnvDescriptor } from './data/envs';
import { useCallback, useEffect, useMemo, useRef } from 'react';
import { POLICIES, type Policy, type Recording, type RunIndexEntry } from './data/layout';
import { fetchCatalog, fetchEnvSeries, fetchRuns, fetchSummary } from './data/oak';
import { deliveredRate, envLanes, runEnvs } from './derive';
import { formatDate, formatStep } from './format';
import { BEST_TOKEN, POLICY_NAMES, POLICY_TOKENS } from './panels/charts';
import { EnvPicker } from './panels/EnvPicker';
import { HealthView } from './panels/HealthView';
import { AUTHOR_LINKS } from './panels/links';
import { TextActions, PlaybackBar, PolicySwitch } from './panels/PlaybackBar';
import { RewardView, type Comparison } from './panels/RewardView';
import { SceneLegend } from './panels/SceneLegend';
import { StandingsView } from './panels/StandingsView';
import { sceneOf } from './scenes/table';
import { addRecording, cycleSpeed, fail, patch, selectEnv, selectRun, setEnvSeries, stepJump, store, takeLinkedStep, type Panel } from './store';
import { boostBundle, bundleKey, prewarmBundles, type BundleRef } from './theater/tape';
import { mountStage, type Stage } from './theater/stage';

const PANELS: Record<Panel, string> = { reward: 'Reward', standings: 'Standings', health: 'Health' };
const loading = new Set<string>();
const loadingEnv = new Set<string>();

async function ensure(id: string, refresh = false): Promise<void> {
  if (loading.has(id) || (!refresh && store.get().recordings[id] !== undefined)) return;
  loading.add(id);
  try {
    addRecording(await fetchSummary(id));
  } catch (error) {
    fail(error);
  } finally {
    loading.delete(id);
  }
}

export async function ensureEnv(id: string, envId: string, refresh = false): Promise<void> {
  const key = `${id}:${envId}`;
  const rec = store.get().recordings[id];
  if (loadingEnv.has(key) || rec === undefined || (!refresh && rec.envSeries[envId] !== undefined)) return;
  loadingEnv.add(key);
  try {
    setEnvSeries(id, envId, await fetchEnvSeries(id, envId));
  } catch (error) {
    fail(error);
  } finally {
    loadingEnv.delete(key);
  }
}

export const baselineId = (run: Recording | null, policy: Policy, envId: string | null): string | null =>
  policy === 'oak' ? run?.id ?? null : envId === null ? null : run?.baselines[policy]?.[envId] ?? null;

const runLabel = (run: RunIndexEntry): string =>
  [formatDate(run.startedAt), run.role === 'best' ? 'best' : null, run.inFlight ? 'live' : null, run.id.slice(0, 7), `${run.envIds.length} configurations · ${formatStep(run.steps)} steps`]
    .filter((part) => part !== null)
    .join(' · ');

export function App() {
  const s = store.use();
  const host = useRef<HTMLDivElement | null>(null);
  const stage = useRef<Stage | null>(null);
  const entry = s.runs?.find((run) => run.id === s.runId) ?? null;
  const run = s.runId === null ? null : s.recordings[s.runId] ?? null;
  const bestId = s.runs?.find((candidate) => candidate.role === 'best' && s.envId !== null && candidate.envIds.includes(s.envId) && (!isTextStream(s.envId) || candidate.textReady))?.id;
  const textBlocked = isTextStream(s.envId) && !entry?.textReady;
  const activeId = textBlocked ? null : baselineId(run, s.policy, s.envId);
  const active = activeId === null ? null : s.recordings[activeId] ?? null;
  const activeMeta = active?.meta ?? null;
  const live = s.policy === 'oak' && entry?.inFlight === true;
  const envs = useMemo(() => (run === null ? [] : runEnvs(run.meta)), [run?.meta]);
  const environments = useMemo(() => s.catalog.length ? recordedEnvironments(s.catalog, envs) : [], [s.catalog, envs]);
  const environment = s.catalog.find(env => env.envId === s.envId);
  const allBaselineIds = useMemo(() => {
    if (run === null) return [];
    const ids = new Set<string>();
    for (const envId of envs) for (const policy of POLICIES) {
      const id = baselineId(run, policy, envId);
      if (policy !== 'oak' && id !== null) ids.add(id);
    }
    return [...ids];
  }, [run?.baselines, envs]);
  const referenced = useMemo(() => {
    if (run === null || s.envId === null) return [];
    return POLICIES.map(policy => baselineId(run, policy, s.envId)).filter((id): id is string => id !== null);
  }, [run?.baselines, s.envId]);
  const envBaselinesReady = useMemo(() => {
    if (run === null || s.envId === null) return '';
    return POLICIES.map((p) => {
      const id = baselineId(run, p, s.envId);
      return id !== null && s.recordings[id] !== undefined ? p : '';
    }).join(',');
  }, [run?.baselines, s.envId, s.recordings]);
  const bestReady = bestId !== undefined && s.recordings[bestId] !== undefined;
  const available = useMemo(() => Object.fromEntries(POLICIES.map((policy) => [policy, baselineId(run, policy, s.envId) !== null])) as Partial<Record<Policy, boolean>>, [run?.baselines, s.envId]);
  const lanes = useMemo(() => (activeMeta === null || s.envId === null ? null : envLanes(activeMeta, s.envId)), [activeMeta, s.envId]);
  const seed = useMemo(() => {
    if (lanes === null || lanes.seeds.length === 0) return null;
    if (s.seed !== null && lanes.seeds.includes(s.seed)) return s.seed;
    return lanes.seeds[0]!;
  }, [lanes, s.seed]);
  const compare = useMemo<Comparison[]>(() => {
    const recs = store.get().recordings;
    const out: Comparison[] = [];
    for (const policy of POLICIES) {
      const id = baselineId(run, policy, s.envId);
      if (policy !== s.policy && id !== null && recs[id] !== undefined) out.push({ key: policy, label: POLICY_NAMES[policy], tone: POLICY_TOKENS[policy], runId: id });
    }
    if (bestId !== undefined && bestId !== s.runId && bestReady) out.push({ key: 'best', label: 'Best', tone: BEST_TOKEN, runId: bestId });
    return out;
  }, [run?.baselines, s.runId, s.policy, s.envId, envBaselinesReady, bestId, bestReady]);

  useEffect(() => {
    let lastRunsSig = '';
    const poll = (): Promise<void> => fetchRuns().then((runs) => {
      const sig = JSON.stringify(runs);
      if (sig !== lastRunsSig || store.get().error !== null) {
        lastRunsSig = sig;
        patch({ runs, error: null });
      }
    }, fail);
    void poll();
    const timer = setInterval(() => { void poll(); }, 5000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    if (s.runId !== null || s.runs === null) return;
    const pick = s.runs.find((candidate) => candidate.role === 'best') ?? s.runs.find((candidate) => candidate.policy === 'oak');
    if (pick !== undefined) patch({ runId: pick.id });
  }, [s.runs, s.runId]);

  useEffect(() => {
    if (s.runId === null) return;
    let current = true;
    void fetchCatalog(s.runId).then(catalog => { if (current) patch({ catalog }); }, error => { if (current) fail(error); });
    return () => { current = false; };
  }, [s.runId]);

  useEffect(() => {
    for (const id of [s.runId, activeId, s.panelOpen && s.panel === 'reward' ? bestId : null, ...allBaselineIds, ...referenced]) {
      if (id !== null && id !== undefined) void ensure(id);
    }
  }, [s.runId, activeId, bestId, allBaselineIds, referenced, s.panelOpen, s.panel]);

  useEffect(() => {
    if (s.envId === null) return;
    const recs = store.get().recordings;
    for (const id of [s.runId, activeId, bestId, ...referenced]) {
      if (id && recs[id] && envLanes(recs[id].meta, s.envId).lanes.length) void ensureEnv(id, s.envId);
    }
  }, [s.envId, s.runId, activeId, bestId, referenced, envBaselinesReady, bestReady]);

  useEffect(() => {
    if (s.runId === null || entry?.inFlight !== true || s.recordings[s.runId] === undefined) return;
    void ensure(s.runId, true);
    if (s.envId !== null) void ensureEnv(s.runId, s.envId, true);
  }, [s.runs]);

  useEffect(() => {
    const first = envs[0];
    if (first !== undefined && (s.envId === null || !envs.includes(s.envId))) selectEnv(first);
  }, [envs, s.envId]);

  useEffect(() => {
    const mounted = mountStage(host.current!);
    stage.current = mounted;
    return () => {
      mounted.destroy();
      stage.current = null;
    };
  }, []);

  useEffect(() => { stage.current?.[s.playing ? 'play' : 'pause'](); }, [s.playing]);
  useEffect(() => { stage.current?.setSpeed(s.speed); }, [s.speed]);
  useEffect(() => { stage.current?.setDebug(s.debug); }, [s.debug]);

  useEffect(() => {
    const recs = store.get().recordings;
    const currentRun = s.runId === null ? null : recs[s.runId] ?? null;
    const currentActive = activeId === null ? null : recs[activeId] ?? null;
    if (currentActive === null || environment === undefined || seed === null || lanes === null) {
      stage.current?.clearText();
      return;
    }
    const lane = lanes.lanes[lanes.seeds.indexOf(seed)]!;
    stage.current?.setTarget({ selectionId: s.runId!, runId: currentActive.id, policy: s.policy, environment, seed, lane, horizon: currentActive.meta.steps, hash: currentActive.hash[lane]! });
    const step = takeLinkedStep();
    if (step !== null) stage.current?.seekStep(step);
    if (store.get().playing) stage.current?.play();
    if (isTextStream(environment.envId)) return;
    const jobs: BundleRef[] = [];
    const makeRef = (rec: Recording, envDesc: EnvDescriptor, policy: Policy, targetSeed: number): BundleRef | null => {
      if (isTextStream(envDesc.envId)) return null;
      const info = envLanes(rec.meta, envDesc.envId);
      const idx = info.seeds.indexOf(targetSeed);
      if (idx < 0) return null;
      const targetLane = info.lanes[idx];
      if (targetLane === undefined || rec.hash[targetLane] === undefined) return null;
      return {
        runId: rec.id,
        lane: targetLane,
        key: bundleKey(rec.id, envDesc.envId, policy, targetSeed, rec.meta.steps, rec.hash[targetLane]!),
        envId: envDesc.envId,
        policy,
        seed: targetSeed,
        horizon: rec.meta.steps,
        expectedHash: rec.hash[targetLane]!.toString(16).padStart(16, '0'),
      };
    };
    const fastPolicyOrder: readonly Policy[] = ['random', 'oracle', 'ppo', 'oak'];
    for (const policy of fastPolicyOrder) {
      if (policy === s.policy) continue;
      const bId = baselineId(currentRun, policy, environment.envId);
      const bRec = bId !== null ? recs[bId] : undefined;
      if (!bRec) continue;
      const job = makeRef(bRec, environment, policy, seed);
      if (job) jobs.push(job);
    }
    if (lanes.seeds.length > 1) {
      const rankedSeeds = lanes.seeds
        .map((candidateSeed, i) => ({ seed: candidateSeed, rate: deliveredRate(currentActive, lanes.lanes[i]!) ?? -Infinity }))
        .sort((a, b) => b.rate - a.rate || a.seed - b.seed)
        .slice(0, 3)
        .map((r) => r.seed);
      const curIdx = lanes.seeds.indexOf(seed);
      const neighborSeeds = [
        lanes.seeds[(curIdx + 1) % lanes.seeds.length]!,
        lanes.seeds[(curIdx - 1 + lanes.seeds.length) % lanes.seeds.length]!,
        ...rankedSeeds,
      ];
      const seenSeeds = new Set<number>([seed]);
      for (const ns of neighborSeeds) {
        if (seenSeeds.has(ns)) continue;
        seenSeeds.add(ns);
        const job = makeRef(currentActive, environment, s.policy, ns);
        if (job) jobs.push(job);
      }
    }
    if (environments.length > 1 && currentRun !== null) {
      const envAt = environments.findIndex((g) => g.configurations.some((c) => c.envId === environment.envId));
      if (envAt >= 0) {
        for (const offset of [1, -1]) {
          const nextEnv = environments[(envAt + offset + environments.length) % environments.length]?.configurations[0];
          if (!nextEnv) continue;
          void sceneOf(nextEnv).load().catch(() => {});
          void ensureEnv(currentRun.id, nextEnv.envId);
          const bId = baselineId(currentRun, s.policy, nextEnv.envId);
          const bRec = bId !== null ? recs[bId] : currentRun;
          if (bRec) {
            const firstSeed = envLanes(bRec.meta, nextEnv.envId).seeds[0];
            if (firstSeed !== undefined) {
              const job = makeRef(bRec, nextEnv, s.policy, firstSeed);
              if (job) jobs.push(job);
            }
          }
        }
      }
    }
    if (jobs.length > 0) prewarmBundles(jobs);
  }, [s.runId, activeId, activeMeta, s.policy, environment, seed, lanes, envBaselinesReady, environments]);

  const boostTarget = useCallback((envDesc: EnvDescriptor, policy: Policy, targetSeed: number | null, immediate = false): void => {
    if (isTextStream(envDesc.envId)) return;
    const currentRun = s.runId === null ? null : store.get().recordings[s.runId] ?? null;
    if (currentRun === null) return;
    const bId = baselineId(currentRun, policy, envDesc.envId);
    if (bId === null) return;
    void ensure(bId).then(() => {
      const bRec = store.get().recordings[bId];
      if (!bRec) return;
      const info = envLanes(bRec.meta, envDesc.envId);
      const idx = targetSeed !== null ? info.seeds.indexOf(targetSeed) : 0;
      const useIdx = idx >= 0 ? idx : 0;
      const chosenSeed = info.seeds[useIdx];
      const chosenLane = info.lanes[useIdx];
      if (chosenSeed === undefined || chosenLane === undefined || bRec.hash[chosenLane] === undefined) return;
      boostBundle({
        runId: bRec.id,
        lane: chosenLane,
        key: bundleKey(bRec.id, envDesc.envId, policy, chosenSeed, bRec.meta.steps, bRec.hash[chosenLane]!),
        envId: envDesc.envId,
        policy,
        seed: chosenSeed,
        horizon: bRec.meta.steps,
        expectedHash: bRec.hash[chosenLane]!.toString(16).padStart(16, '0'),
      }, immediate);
    });
  }, [s.runId]);

  const onHoverPolicy = useCallback((policy: Policy): void => {
    if (environment === undefined || seed === null) return;
    boostTarget(environment, policy, seed, true);
  }, [environment, seed, boostTarget]);

  const onHoverSeed = useCallback((hoveredSeed: number): void => {
    if (environment === undefined) return;
    boostTarget(environment, s.policy, hoveredSeed, false);
  }, [environment, s.policy, boostTarget]);

  const onHoverEnv = useCallback((envDesc: EnvDescriptor): void => {
    const currentRun = s.runId === null ? null : store.get().recordings[s.runId] ?? null;
    if (currentRun === null) return;
    void sceneOf(envDesc).load().catch(() => {});
    void ensureEnv(currentRun.id, envDesc.envId);
    const bId = baselineId(currentRun, s.policy, envDesc.envId);
    if (bId !== null && bId !== currentRun.id) void ensure(bId).then(() => void ensureEnv(bId, envDesc.envId));
    const firstSeed = envLanes(currentRun.meta, envDesc.envId).seeds[0];
    if (firstSeed !== undefined && !isTextStream(envDesc.envId)) stage.current?.prewarmScene(envDesc, firstSeed, currentRun.meta.steps);
    boostTarget(envDesc, s.policy, null, false);
  }, [s.runId, s.policy, boostTarget]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.metaKey || event.ctrlKey || event.altKey || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
      const state = store.get();
      const cycleEnv = (direction: 1 | -1): void => {
        const at = environments.findIndex(environment => environment.configurations.some(config => config.envId === state.envId));
        const next = environments[(at + direction + environments.length) % environments.length]?.configurations[0];
        if (next !== undefined) selectEnv(next.envId);
      };
      const cycleConfiguration = (direction: 1 | -1): void => {
        const environment = environments.find(entry => entry.configurations.some(config => config.envId === state.envId));
        if (environment === undefined) return;
        const at = environment.configurations.findIndex(config => config.envId === state.envId);
        const next = environment.configurations[(at + direction + environment.configurations.length) % environment.configurations.length];
        if (next !== undefined) selectEnv(next.envId);
      };
      const cyclePolicy = (): void => {
        const open = POLICIES.filter((p) => available[p]);
        const next = open[(open.indexOf(state.policy) + 1) % open.length];
        if (next !== undefined) patch({ policy: next });
      };
      const jump = stepJump(state) * (event.shiftKey ? 10 : 1);
      const actions: Record<string, () => void> = {
        ' ': () => patch({ playing: !state.playing }),
        k: () => patch({ playing: !state.playing }),
        ArrowLeft: () => { patch({ playing: false }); stage.current?.stepBy(-jump); },
        ArrowRight: () => { patch({ playing: false }); stage.current?.stepBy(jump); },
        '[': () => cycleEnv(-1),
        ']': () => cycleEnv(1),
        ',': () => cycleConfiguration(-1),
        '.': () => cycleConfiguration(1),
        g: () => patch({ debug: !state.debug, ...(isTextStream(state.envId) && !state.debug ? { panelOpen: true, panel: 'reward' } : {}) }),
        x: cycleSpeed,
        p: cyclePolicy,
        c: () => patch({ panelOpen: !state.panelOpen }),
        '1': () => patch({ panel: 'reward', panelOpen: true }),
        '2': () => patch({ panel: 'standings', panelOpen: true }),
        '3': () => patch({ panel: 'health', panelOpen: true }),
        f: () => { void (document.fullscreenElement === null ? document.documentElement.requestFullscreen() : document.exitFullscreen()); },
      };
      const action = actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (action === undefined) return;
      event.preventDefault();
      action();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [environments, available]);

  const notice = s.error
    ?? s.stage.note
    ?? (s.runs !== null && s.runId === null ? 'No run to show yet' : null)
    ?? (textBlocked && s.runs !== null ? 'No verified Text replay for this recording' : null)
    ?? (!textBlocked && s.policy !== 'oak' && run !== null && activeId === null ? `No recorded ${POLICY_NAMES[s.policy]} baseline for this environment` : null);

  return (
    <div data-text-stream={isTextStream(s.envId) || undefined} className="fixed inset-0 overflow-hidden bg-ground">
      {environment !== null && environment !== undefined && !isTextStream(s.envId) && (s.stage.status === 'empty' || s.stage.status === 'loading') && (
        <img
          src={`/posters/${environmentName(environment)}.webp`}
          alt=""
          className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-65 transition-opacity duration-200"
        />
      )}
      <div ref={host} className="absolute inset-0" />
      {notice !== null && (
        <div className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center p-6">
          <div className="glass max-w-md rounded-lg px-5 py-4 font-mono text-sm text-ink">{notice}{s.stage.status === 'error' && <button type="button" className="pointer-events-auto ml-3 text-accent" onClick={() => { if (active && environment && seed !== null && lanes) { const lane = lanes.lanes[lanes.seeds.indexOf(seed)]!; stage.current?.setTarget({ selectionId: s.runId!, runId: active.id, policy: s.policy, environment, seed, lane, horizon: active.meta.steps, hash: active.hash[lane]! }); } }}>Retry</button>}</div>
        </div>
      )}
      <div className="absolute left-4 top-4 z-20 flex items-center gap-2">
        <select value={s.runId ?? ''} onChange={(event) => selectRun(event.target.value)} className="glass h-9 rounded-lg px-3 font-mono text-xs text-ink">
          {s.runs?.filter(run => run.policy === 'oak').map((run) => <option key={run.id} value={run.id} disabled={isTextStream(s.envId) && run.envIds.includes('Text') && !run.textReady}>{runLabel(run)}</option>)}
        </select>
        <button type="button" onClick={() => stage.current?.resetCamera()} title="Reset camera" className="glass flex h-9 items-center gap-2 rounded-lg px-3 text-xs text-ink-dim hover:bg-white/10 hover:text-ink">⟲<span className="hidden sm:inline">Reset camera</span></button>
        {isTextStream(s.envId) && <TextActions stage={stage} />}
      </div>
      <aside id="side-panel" hidden={!s.panelOpen} className="glass absolute bottom-20 right-4 top-4 z-20 flex w-[400px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-lg pb-2.5">
        <header className="mx-3 mb-2 flex h-10 shrink-0 items-center gap-3 border-b border-white/10 pb-1 pr-9">
          <span className="min-w-0 text-xs text-ink-dim">Michael Dinelle</span>
          <nav aria-label="Michael Dinelle’s links" className="ml-auto flex items-center gap-1">
            {AUTHOR_LINKS.map(({ href, label, Mark }) => (
              <a key={href} href={href} target="_blank" rel="noreferrer" aria-label={`Michael Dinelle on ${label}`} title={`Michael Dinelle on ${label}`} className="flex size-8 items-center justify-center rounded-md text-ink-dim hover:bg-white/10 hover:text-accent">
                <Mark className="size-3.5" />
              </a>
            ))}
          </nav>
        </header>
        <div className="panel-tabs flex items-center gap-1 px-2 pb-2">
          {(Object.keys(PANELS) as Panel[]).map((panel, i) => {
            const label = panel === 'reward' && isTextStream(s.envId) ? 'Text' : PANELS[panel];
            return (
              <button key={panel} type="button" onClick={() => patch({ panel })} title={`${label} (${i + 1})`} className={`rounded-md px-2.5 py-1 text-xs ${s.panel === panel ? 'bg-accent/20 text-accent' : 'text-ink-dim hover:bg-white/10 hover:text-ink'}`}>{label}</button>
            );
          })}
        </div>
        {s.panel === 'reward' && active !== null && s.envId !== null && seed !== null && <RewardView stage={stage} runId={active.id} envId={s.envId} seed={seed} compare={compare} onHoverSeed={onHoverSeed} />}
        {s.panel === 'standings' && <StandingsView />}
        {s.panel === 'health' && active !== null && s.envId !== null && <HealthView runId={active.id} envId={s.envId} />}
      </aside>
      <button type="button" onClick={() => patch({ panelOpen: !store.get().panelOpen })} aria-controls="side-panel" aria-expanded={s.panelOpen} aria-label="Side panel" title={`${s.panelOpen ? 'Hide' : 'Show'} the side panel (c)`} className={`absolute right-4 top-4 z-30 flex size-9 touch-manipulation items-center justify-center rounded-lg text-ink-dim hover:bg-white/10 hover:text-ink ${s.panelOpen ? '' : 'glass'}`}><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="size-4" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2" /><path d="M15 3v18" /></svg></button>
      <div id="theater-controls" className="absolute inset-x-0 bottom-4 z-30 grid grid-cols-[1fr_minmax(0,760px)_1fr] items-end gap-3 px-4">
        <div className="flex flex-col items-start gap-3">
          <SceneLegend stage={stage} />
          <EnvPicker environments={environments} run={run} seed={seed} onHoverEnv={onHoverEnv} />
        </div>
        <PlaybackBar stage={stage} live={live} />
        <div className="justify-self-end"><PolicySwitch available={available} onHoverPolicy={onHoverPolicy} /></div>
      </div>
    </div>
  );
}
