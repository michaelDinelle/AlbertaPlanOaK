import type { Policy } from './layout';

export const TEXT_HISTORY = 512;
export const TEXT_CHUNK = 2048;

export interface TextRequest {
  cursor?: number;
  count: number;
  history: number;
}

export interface TextFrame {
  policy: Policy;
  transitionsPerByte: number;
  sourceFeedback: number;
  generatedFeedback: number;
  recording: string;
  textDigest: string;
  rewardHash: string;
  seed: number;
  steps: number;
  origin: number;
  cursor: number;
  generatedOffset: number;
  source: number[];
  generated: number[];
  sourceHistory: number[];
  generatedHistory: number[];
  sourceProbabilities: number[];
  generatedProbabilities: number[];
  losses: number[];
  totalLossBits: number;
  probabilities: number[];
  generationComplete: boolean;
  generatedNext: number[] | null;
  greedy: number;
  actual: number | null;
  actualProbability: number | null;
  realized: number[] | null;
  bitOne: number[] | null;
  lossBits: number | null;
  nextRule: number | null;
  rule: { start: number; end: number; distance: number } | null;
}

const byte = (v: number) => Number.isInteger(v) && v >= 0 && v < 256;
const probability = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;
const positiveMass = (v: number) => probability(v) && v > 0;
const bits = (v: number) => Number.isFinite(v) && v >= 0;
const close = (a: number, b: number) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 256 * Number.EPSILON * Math.max(Math.abs(a), Math.abs(b));
const vector = (xs: number[], count: number, valid: (v: number) => boolean) =>
  Array.isArray(xs) && xs.length === count && xs.every(valid);
const distribution = (p: number[]) => vector(p, 256, probability) && close(p.reduce((a, b) => a + b), 1);
const tail = (a: number[], n: number) => a.slice(Math.max(0, a.length - n));
const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);

function follows(prior: number[], delta: number[], current: number[]) {
  const shared = Math.min(prior.length + delta.length, current.length);
  return same(tail(current, shared), tail(prior.concat(delta), shared));
}

export const textComplete = (f: TextFrame) => f.cursor === f.steps && f.generationComplete;
export const textProgress = (f: TextFrame) => Math.max(f.cursor - f.origin, f.generatedOffset);

function verifyTextFeedback(f: TextFrame, transitionsPerByte: number) {
  if (!Number.isSafeInteger(transitionsPerByte) || transitionsPerByte <= 0 || f.transitionsPerByte !== transitionsPerByte ||
      !Number.isSafeInteger(f.cursor) || f.cursor < 0 || f.cursor > f.steps || !Number.isSafeInteger(f.generatedOffset) || f.generatedOffset < 0 ||
      !Number.isSafeInteger(f.sourceFeedback) || f.sourceFeedback !== f.cursor * transitionsPerByte ||
      !Number.isSafeInteger(f.generatedFeedback) || f.generatedFeedback !== f.generatedOffset * transitionsPerByte) {
    throw new Error('Text feedback counts disagree with the recorded byte positions');
  }
}

export function verifyText(f: TextFrame, request: TextRequest, previous?: TextFrame) {
  verifyTextFeedback(f, previous?.transitionsPerByte ?? f.transitionsPerByte);
  const { cursor, count, history } = request;
  const prior = cursor === undefined ? previous : undefined;
  const origin = prior?.origin ?? cursor;
  const at = prior?.cursor ?? cursor;
  if (origin === undefined || at === undefined) throw new Error('Missing Text origin');
  const read = Math.min(count, f.steps - at);
  const produced = f.generated.length;
  if (typeof f.generationComplete !== 'boolean' || f.generationComplete !== (f.generatedNext === null) ||
      produced > count || (!f.generationComplete && produced !== count) ||
      (prior?.generationComplete && (produced !== 0 || !f.generationComplete))) {
    throw new Error('Inconsistent Text generation state');
  }
  const written = (prior?.generatedOffset ?? 0) + produced;
  if (f.origin !== origin || f.cursor !== at + read || f.generatedOffset !== written ||
      !vector(f.source, read, byte) || !vector(f.generated, produced, byte) ||
      !vector(f.sourceHistory, Math.min(history, f.cursor), byte) || !vector(f.generatedHistory, Math.min(history, written), byte) ||
      !vector(f.sourceProbabilities, read, positiveMass) || !vector(f.generatedProbabilities, produced, positiveMass) ||
      !vector(f.losses, read, bits) || !bits(f.totalLossBits) || (!f.cursor && f.totalLossBits !== 0)) {
    throw new Error('Text history or playhead mismatch');
  }
  if (!distribution(f.probabilities) || (f.generatedNext !== null && !distribution(f.generatedNext)) ||
      !byte(f.greedy) || f.greedy !== f.probabilities.indexOf(Math.max(...f.probabilities))) {
    throw new Error('Invalid next-byte forecast');
  }
  if (!prior) {
    if (f.generatedNext !== null && !same(f.probabilities, f.generatedNext)) throw new Error('Forecasts disagree at the shared prefix');
  } else {
    if ((!read && f.totalLossBits !== prior.totalLossBits) ||
        !follows(prior.sourceHistory, f.source, f.sourceHistory) ||
        !follows(prior.generatedHistory, f.generated, f.generatedHistory) ||
        (read && (f.source[0] !== prior.actual || f.sourceProbabilities[0] !== prior.actualProbability || f.losses[0] !== prior.lossBits)) ||
        (produced && f.generatedProbabilities[0] !== prior.generatedNext?.[f.generated[0]!]) ||
        f.losses.some((loss, i) => !close(loss, -Math.log2(f.sourceProbabilities[i]!)))) {
      throw new Error('Text replay disagrees with its pre-reveal forecast');
    }
  }
  if (f.cursor === f.steps) {
    if (f.actual !== null || f.actualProbability !== null || f.lossBits !== null || f.realized !== null || f.bitOne !== null) throw new Error('Unexpected score after the source ended');
  } else if (f.actual === null || !byte(f.actual) || f.actualProbability !== f.probabilities[f.actual] || !positiveMass(f.actualProbability) ||
      f.realized === null || !vector(f.realized, f.transitionsPerByte, positiveMass) ||
      f.bitOne === null || !vector(f.bitOne, Math.log2(f.probabilities.length), probability) ||
      !close(f.realized.reduce((mass, p) => mass * p, 1), f.actualProbability) ||
      f.lossBits === null || !bits(f.lossBits) || !close(f.lossBits, -Math.log2(f.actualProbability))) {
    throw new Error('Source byte surprise disagrees with the forecast');
  }
  const r = f.rule;
  if ((f.nextRule !== null && (!Number.isSafeInteger(f.nextRule) || f.nextRule <= f.cursor || f.nextRule >= f.steps)) ||
      (r !== null && !(Number.isSafeInteger(r.start) && r.start >= 0 && r.end > r.start && r.end <= f.cursor &&
        Number.isSafeInteger(r.end) && r.distance === f.cursor - r.end))) {
    throw new Error('Invalid Text rule reference');
  }
}

export function alternatives(probabilities: number[]) {
  return probabilities.map((probability, byte) => ({ byte, probability }))
    .sort((a, b) => b.probability - a.probability || a.byte - b.byte);
}

export function percent(p: number): string {
  if (p === 0 || p === 1) return String(p * 100) + '%';
  if (p < 0.0001) return (p * 100).toExponential(2) + '%';
  if (p > 0.9995) return '>99.95%';
  return (p * 100).toFixed(p < 0.01 ? 2 : 1) + '%';
}
