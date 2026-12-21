import type { EnvDescriptor } from './envs';
import { unpackSummary, type Recording, type RunIndexEntry } from './layout';

async function api(path: string): Promise<Response> {
  const response = await fetch(`/api${path}`);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}: ${(await response.text()).slice(0, 200)}`);
  return response;
}

export async function fetchRuns(): Promise<RunIndexEntry[]> {
  return (await api('/runs')).json();
}

export async function fetchSummary(id: string): Promise<Recording> {
  return unpackSummary(id, await (await api(`/runs/${encodeURIComponent(id)}/summary`)).arrayBuffer());
}

export async function fetchEnvSeries(id: string, envId: string): Promise<Float32Array> {
  return new Float32Array(await (await api(`/runs/${encodeURIComponent(id)}/env/${encodeURIComponent(envId)}`)).arrayBuffer());
}

export async function fetchCatalog(runId: string): Promise<EnvDescriptor[]> {
  return (await api(`/catalog?run=${encodeURIComponent(runId)}`)).json();
}
