import { useSyncExternalStore, type RefObject } from 'react';
import { byteLabel, escapedByte, hex } from '../data/bytes';
import type { Policy } from '../data/layout';
import { alternatives, type TextFrame } from '../data/textInference';
import { formatCount } from '../format';
import { patch, store } from '../store';
import { frameListeners, type Stage } from '../theater/stage';
import { POLICY_NAMES } from './charts';

function subscribe(listener: () => void) {
  frameListeners.add(listener);
  return () => { frameListeners.delete(listener); };
}

const byteCount = (n: number) => formatCount(n) + (n === 1 ? ' byte' : ' bytes');

function Bytes({ label, bytes, end }: { label: string; bytes: number[]; end: number }) {
  return <details>
    <summary>{label} · {byteCount(bytes.length)}</summary>
    <pre>{'Offset ' + formatCount(end - bytes.length) + '\n' + bytes.map(escapedByte).join('') + '\n\n' + bytes.map(hex).join(' ')}</pre>
  </details>;
}

function Inspection({ f, stage }: { f: TextFrame; stage: RefObject<Stage | null> }) {
  const result = f.actual === null ? 'Source ended' : `Next source byte  ${byteLabel(f.actual)}  0x${hex(f.actual)}\nP(true byte)  ${f.actualProbability}\nSurprise      ${f.lossBits} bits`;
  return (
    <div className="text-inspection overflow-y-auto rounded-md bg-black/20 px-2 py-1.5">
      <pre>{`${POLICY_NAMES[f.policy]} · seed ${f.seed}\nScored ${byteCount(f.cursor)} · ${f.totalLossBits} bits\n${result}\nSelf-fed from ${formatCount(f.origin)} · +${byteCount(f.generatedOffset)}${f.generationComplete ? ' · ended' : ''}`}</pre>
      {f.rule && <button className="my-1 block text-left text-accent hover:underline" onClick={() => {
        patch({ playing: false });
        stage.current?.seekStep(f.rule!.end);
      }}>Read rule at [{f.rule.start}, {f.rule.end}) · {formatCount(f.rule.distance)} bytes earlier</button>}
      <details>
        <summary>Next byte · top source predictions</summary>
        <pre>{alternatives(f.probabilities).slice(0, 5).map(({ byte, probability }) =>
          `${hex(byte)}  ${byteLabel(byte).padEnd(4)}  ${probability}`
        ).join('\n')}</pre>
      </details>
      <details>
        <summary>Next byte · all 256 probabilities</summary>
        <pre>{f.probabilities.map((p, i) =>
          `${hex(i)}  ${byteLabel(i).padEnd(4)}  Source    ${p}\n          Self-fed  ${f.generatedNext?.[i] ?? '—'}`
        ).join('\n')}</pre>
      </details>
      <Bytes label="Source" bytes={f.sourceHistory} end={f.cursor} />
      <Bytes label={`Self-fed from ${formatCount(f.origin)}`} bytes={f.generatedHistory} end={f.generatedOffset} />
      {!!f.source.length && <details>
        <summary>Scored bytes · last advance</summary>
        <pre>{f.source.map((b, i) => `${f.cursor - f.source.length + i}  ${hex(b)}  ${byteLabel(b)}\nP  ${f.sourceProbabilities[i]}\n   ${f.losses[i]} bits`).join('\n')}</pre>
      </details>}
      {!!f.generated.length && <details>
        <summary>Self-fed bytes · last advance</summary>
        <pre>{f.generated.map((b, i) => `+${f.generatedOffset - f.generated.length + i}  ${hex(b)}  ${byteLabel(b)}  ${f.generatedProbabilities[i]}`).join('\n')}</pre>
      </details>}
      <details>
        <summary>Recording</summary>
        <pre>{`${f.recording}\nText ${f.textDigest}\nReward ${f.rewardHash}`}</pre>
      </details>
    </div>
  );
}

export function TextDetails({ stage, runId, policy, seed }: {
  stage: RefObject<Stage | null>; runId: string; policy: Policy; seed: number;
}) {
  const show = store.use(s => s.debug);
  const current = useSyncExternalStore(subscribe, () => show ? stage.current?.textFrame() : undefined);
  const valid = current && current.recording === runId && current.policy === policy && current.seed === seed;
  return (
    <div className="mx-3 shrink-0 text-2xs text-ink-dim">
      <button type="button" aria-expanded={show} className="flex h-6 w-full items-center justify-between hover:text-accent" onClick={() => patch({ debug: !show })}>
        <span>Inspect bytes and probabilities</span><span>{show ? '−' : '+'}</span>
      </button>
      {show && (valid ? <Inspection f={current} stage={stage} /> : <div className="text-inspection">Loading stream…</div>)}
    </div>
  );
}
