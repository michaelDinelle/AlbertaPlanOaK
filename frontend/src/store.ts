import { useSyncExternalStore } from 'react';
import { isTextStream, type EnvDescriptor } from './data/envs';
import { POLICIES, type Policy, type Recording, type RunIndexEntry } from './data/layout';

export type Panel = 'reward' | 'standings' | 'health';

export interface StageMeta {
  status: 'empty' | 'loading' | 'buffering' | 'ready' | 'error';
  note: string | null;
  totalSteps: number;
}

export const EMPTY_STAGE: StageMeta = { status: 'empty', note: null, totalSteps: 0 };

export interface State {
  runs: RunIndexEntry[] | null;
  catalog: EnvDescriptor[];
  recordings: Record<string, Recording>;
  runId: string | null;
  policy: Policy;
  envId: string | null;
  seed: number | null;
  panel: Panel;
  panelOpen: boolean;
  playing: boolean;
  speed: number;
  debug: boolean;
  stage: StageMeta;
  error: string | null;
}

const link = new URLSearchParams(location.search);
let linkedStep = link.has('step') ? Number(link.get('step')) : null;
if (!Number.isSafeInteger(linkedStep)) linkedStep = null;

export function takeLinkedStep(): number | null {
  const step = linkedStep;
  linkedStep = null;
  return step;
}

let value: State = {
  runs: null,
  catalog: [],
  recordings: {},
  runId: link.get('run'),
  policy: POLICIES.find(p => p === link.get('policy')) ?? 'oak',
  envId: link.get('env'),
  seed: link.has('seed') ? Number(link.get('seed')) : null,
  panel: 'reward',
  panelOpen: link.get('panel') !== '0',
  playing: linkedStep === null || link.get('play') === '1',
  speed: 1,
  debug: link.get('debug') === '1',
  stage: EMPTY_STAGE,
  error: null,
};

const listeners = new Set<() => void>();
const get = (): State => value;
const subscribe = (listener: () => void): (() => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export function patch(part: Partial<State>): void {
  value = { ...value, ...part };
  for (const listener of listeners) listener();
}

export const store = { get, use: <T = State>(select: (state: State) => T = (state) => state as unknown as T): T => useSyncExternalStore(subscribe, () => select(value)) };

export const selectRun = (runId: string): void => patch({ runId, seed: null, catalog: [] });
export const selectEnv = (envId: string): void => patch({ envId, seed: null });
export const selectSeed = (seed: number | null): void => patch({ seed });
export const selectPolicy = (policy: Policy): void => patch({ policy });
export const stepJump = (s: State): number => isTextStream(s.envId) ? 1 : 20;
export const SPEEDS = [1, 4, 16, 64, 256, 1024];
export const cycleSpeed = (): void => patch({ speed: SPEEDS[(SPEEDS.indexOf(value.speed) + 1) % SPEEDS.length] ?? 1 });
export const setStage = (stage: Partial<StageMeta>): void => {
  const prev = value.stage;
  const status = stage.status ?? prev.status;
  const note = stage.note !== undefined ? stage.note : prev.note;
  const totalSteps = stage.totalSteps ?? prev.totalSteps;
  if (status === prev.status && note === prev.note && totalSteps === prev.totalSteps) return;
  patch({ stage: { status, note, totalSteps } });
};
export const fail = (error: unknown): void => patch({ error: error instanceof Error ? error.message : String(error) });
const seriesRevs = new Map<string, number>();
export const seriesRevision = (runId: string, envId: string): number => seriesRevs.get(`${runId}:${envId}`) ?? 0;
export const addRecording = (recording: Recording): void => {
  seriesRevs.set(recording.id, (seriesRevs.get(recording.id) ?? 0) + 1);
  patch({ recordings: { ...value.recordings, [recording.id]: recording } });
};
export const setEnvSeries = (runId: string, envId: string, series: Float32Array): void => {
  const rec = value.recordings[runId];
  if (!rec) return;
  const key = `${runId}:${envId}`;
  seriesRevs.set(key, (seriesRevs.get(key) ?? 0) + 1);
  patch({ recordings: { ...value.recordings, [runId]: { ...rec, envSeries: { ...rec.envSeries, [envId]: series } } } });
};
