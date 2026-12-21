import { useEffect, useRef, useState, type MouseEvent, type ReactNode, type RefObject } from 'react';
import { POLICIES, type Policy } from '../data/layout';
import { isTextStream } from '../data/envs';
import { formatClock, formatCount, formatStep } from '../format';
import { cycleSpeed, patch, selectPolicy, stepJump, store } from '../store';
import type { Tick } from '../theater/recording';
import { frameListeners, progressListeners, type Frame, type Progress, type Stage } from '../theater/stage';
import { POLICY_NAMES } from './charts';

function BarButton({ on, disabled, title, onClick, children }: { on?: boolean; disabled?: boolean; title: string; onClick: (event: MouseEvent<HTMLButtonElement>) => void; children: ReactNode }) {
  return (
    <button
      type="button"
      disabled={disabled}
      aria-label={title}
      title={title}
      onClick={onClick}
      className={`flex h-7 min-w-7 items-center justify-center rounded-md px-1.5 font-mono text-xs active:bg-white/15 ${disabled === true ? 'text-ink-faint' : on === true ? 'bg-accent/20 text-accent' : 'text-ink hover:bg-white/10'}`}
    >
      {children}
    </button>
  );
}

const POLICY_ON = { oak: 'bg-oak/25 ring-oak/50', ppo: 'bg-ppo/25 ring-ppo/50', random: 'bg-random/25 ring-random/50', oracle: 'bg-oracle/25 ring-oracle/50' } as const;

export function TextActions({ stage }: { stage: RefObject<Stage | null> }) {
  const rule = useRef<HTMLButtonElement>(null);
  const write = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const refresh = () => {
      const f = stage.current?.textFrame();
      if (rule.current) rule.current.disabled = f?.nextRule == null;
      if (write.current) write.current.disabled = !f || (f.generationComplete && f.origin === f.cursor);
    };
    refresh();
    frameListeners.add(refresh);
    return () => { frameListeners.delete(refresh); };
  }, [stage]);
  const jump = () => {
    const step = stage.current?.nextEvent('cue');
    if (step === undefined) return;
    patch({ playing: false });
    stage.current?.seekStep(step);
  };
  return (
    <div className="text-actions glass flex h-9 shrink-0 items-center rounded-lg px-1 text-xs text-ink">
      <button type="button" ref={rule} onClick={jump} className="h-7 rounded px-2 hover:bg-white/10 disabled:text-ink-faint/60" title="Pause at the next answer linked to a prior rule">Next rule</button>
      <span className="h-4 w-px bg-white/15" />
      <button type="button" ref={write} onClick={() => stage.current?.writeFromHere()} className="h-7 rounded px-2 text-accent hover:bg-white/10 disabled:text-ink-faint/60" title="Start writing from the exact source prefix shown, then play">Write<span> from here</span></button>
    </div>
  );
}

export function PolicySwitch({ available, onHoverPolicy }: { available: Partial<Record<Policy, boolean>>; onHoverPolicy?: (policy: Policy) => void }) {
  const policy = store.use(s => s.policy);
  return (
    <div className="glass flex h-12 items-center gap-1 rounded-lg px-2">
      <span className="px-1.5 text-2xs uppercase tracking-label">policy</span>
      {POLICIES.map((p) => {
        const absent = !available[p];
        return (
          <button
            key={p}
            type="button"
            aria-disabled={absent}
            aria-pressed={policy === p}
            title={absent ? `No recorded ${POLICY_NAMES[p]} baseline for this environment` : `Watch the ${POLICY_NAMES[p]} fleet (p cycles)`}
            onPointerEnter={absent || !onHoverPolicy ? undefined : () => onHoverPolicy(p)}
            onClick={absent ? undefined : () => selectPolicy(p)}
            className={`flex h-8 items-center rounded-md px-3 text-xs font-medium ${absent ? 'cursor-default text-ink-faint' : policy === p ? `text-ink ring-1 ring-inset ${POLICY_ON[p]}` : 'text-ink-dim hover:bg-white/10 hover:text-ink'}`}
          >
            {POLICY_NAMES[p]}
          </button>
        );
      })}
    </div>
  );
}

export function PlaybackBar({ stage, live }: { stage: RefObject<Stage | null>; live: boolean }) {
  const playing = store.use((s) => s.playing);
  const speed = store.use((s) => s.speed);
  const debug = store.use((s) => s.debug);
  const meta = store.use((s) => s.stage);
  const [ticks, setTicks] = useState<Tick[]>([]);
  const scrubbing = useRef(false);
  const releaseCleanup = useRef<(() => void) | null>(null);
  const lastReadoutAt = useRef(0);
  const lastMode = useRef('');
  const availRef = useRef<HTMLDivElement | null>(null);
  const fillRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const readoutRef = useRef<HTMLDivElement | null>(null);
  const totalRef = useRef(meta.totalSteps);
  const statusRef = useRef(meta.status);
  totalRef.current = meta.totalSteps;
  statusRef.current = meta.status;

  useEffect(() => {
    if (readoutRef.current === null) return;
    if (meta.status === 'loading') {
      readoutRef.current.textContent = 'Loading scene and replay…';
      lastMode.current = 'loading';
    } else if (meta.status === 'error') {
      readoutRef.current.textContent = 'error';
      lastMode.current = 'error';
    } else if (meta.status === 'buffering' && !isTextStream(store.get().envId)) {
      readoutRef.current.textContent = 'Buffering replay…';
      lastMode.current = 'buffering';
    }
  }, [meta.status]);

  useEffect(() => {
    const listen = (frame: Frame): void => {
      const step = Math.max(0, frame.step);
      const ratio = totalRef.current > 0 ? Math.min(1, step / totalRef.current) : 0;
      if (fillRef.current !== null) fillRef.current.style.transform = `translateY(-50%) scaleX(${ratio.toFixed(5)})`;
      if (!scrubbing.current && inputRef.current !== null) inputRef.current.value = String(frame.requestedStep);
      if (readoutRef.current === null) return;
      const status = statusRef.current;
      if (status === 'loading') {
        if (lastMode.current !== 'loading') {
          readoutRef.current.textContent = 'Loading scene and replay…';
          lastMode.current = 'loading';
        }
        return;
      }
      if (status === 'error') {
        if (lastMode.current !== 'error') {
          readoutRef.current.textContent = 'error';
          lastMode.current = 'error';
        }
        return;
      }
      const mode = status === 'buffering' || frame.requestedStep > frame.loadedSteps ? 'stream' : 'ready';
      const now = performance.now();
      if (!scrubbing.current && mode === lastMode.current && now - lastReadoutAt.current < 100) return;
      lastReadoutAt.current = now;
      lastMode.current = mode;
      if (isTextStream(store.get().envId)) {
        readoutRef.current.textContent = `${formatCount(step)} / ${formatStep(totalRef.current)} B`;
      } else if (mode === 'stream') {
        readoutRef.current.textContent = `streaming ${formatStep(frame.loadedSteps)} / ${formatStep(frame.requestedStep)} of ${formatStep(totalRef.current)}`;
      } else {
        readoutRef.current.textContent = `step ${frame.step < 0 ? 'start' : formatCount(frame.step)} of ${formatStep(totalRef.current)} · ${formatClock(frame.simTime)}`;
      }
    };
    const onProgress = (next: Progress): void => {
      if (availRef.current !== null) {
        const ratio = totalRef.current > 0 ? Math.min(1, Math.max(0, next.frameCount - 1) / totalRef.current) : 0;
        availRef.current.style.transform = `translateY(-50%) scaleX(${ratio.toFixed(5)})`;
      }
      setTicks((prev) => (prev === next.ticks ? prev : next.ticks));
    };
    frameListeners.add(listen);
    progressListeners.add(onProgress);
    const input = inputRef.current;
    const onNativeChange = () => {
      releaseCleanup.current?.();
      releaseCleanup.current = null;
      scrubbing.current = false;
      if (inputRef.current !== null) {
        stage.current?.seekStep(Number(inputRef.current.value), false);
      }
    };
    input?.addEventListener('change', onNativeChange);
    return () => {
      input?.removeEventListener('change', onNativeChange);
      releaseCleanup.current?.();
      releaseCleanup.current = null;
      frameListeners.delete(listen);
      progressListeners.delete(onProgress);
    };
  }, []);

  const endScrub = (): void => {
    releaseCleanup.current?.();
    releaseCleanup.current = null;
    if (!scrubbing.current) return;
    scrubbing.current = false;
    if (inputRef.current !== null) {
      stage.current?.seekStep(Number(inputRef.current.value), false);
    }
  };

  const beginScrub = (): void => {
    scrubbing.current = true;
    releaseCleanup.current?.();
    const finish = () => endScrub();
    window.addEventListener('pointerup', finish, true);
    window.addEventListener('pointercancel', finish, true);
    window.addEventListener('mouseup', finish, true);
    window.addEventListener('blur', finish);
    releaseCleanup.current = () => {
      window.removeEventListener('pointerup', finish, true);
      window.removeEventListener('pointercancel', finish, true);
      window.removeEventListener('mouseup', finish, true);
      window.removeEventListener('blur', finish);
    };
  };

  const idle = meta.status === 'empty' || meta.status === 'error';
  const jump = store.use(stepJump);
  const stride = jump === 1 ? '1 byte' : `${formatStep(jump)} steps`;
  const busiest = ticks.reduce((max, tick) => Math.max(max, tick.count), 1);
  const step = (delta: number): void => {
    patch({ playing: false });
    stage.current?.stepBy(delta);
  };

  return (
    <div className={`glass flex h-12 w-[760px] max-w-full items-center gap-1 rounded-lg px-2 ${idle ? 'opacity-80' : ''}`}>
      <BarButton title={playing ? 'Pause (space)' : 'Play (space)'} disabled={idle} onClick={() => patch({ playing: !playing })}>{playing ? '❚❚' : '▶'}</BarButton>
      <BarButton title={`Back ${stride} (← · shift for ×10)`} disabled={idle} onClick={event => step(-jump * (event.shiftKey ? 10 : 1))}>‹</BarButton>
      <BarButton title={`Ahead ${stride} (→ · shift for ×10)`} disabled={idle} onClick={event => step(jump * (event.shiftKey ? 10 : 1))}>›</BarButton>
      <div className="relative mx-2 h-7 min-w-32 flex-1 rounded-md hover:bg-white/5 has-[:focus-visible]:ring-1 has-[:focus-visible]:ring-accent" title="Drag anywhere in the run">
        <div className="absolute inset-x-0 top-1/2 h-[3px] -translate-y-1/2 rounded-full bg-white/15" />
        <div ref={availRef} className="absolute inset-x-0 top-1/2 h-[5px] origin-left rounded-full bg-good/30" style={{ transform: 'translateY(-50%) scaleX(0)', willChange: 'transform' }} />
        <div ref={fillRef} className="absolute inset-x-0 top-1/2 h-[3px] origin-left rounded-full bg-accent" style={{ transform: 'translateY(-50%) scaleX(0)', willChange: 'transform' }} />
        <div className="pointer-events-none absolute inset-0">
          {jump !== 1 && ticks.map((tick, i) => {
            const density = Math.sqrt(tick.count / busiest);
            const height = 6 + 8 * density;
            return (
              <span
                key={i}
                title={tick.label}
                className="absolute top-1/2 w-px -translate-x-1/2 bg-seed"
                style={{ left: `${(tick.position * 100).toFixed(3)}%`, opacity: (0.22 + 0.62 * density).toFixed(3), height: `${height.toFixed(1)}px`, marginTop: `${(-height / 2).toFixed(1)}px` }}
              />
            );
          })}
        </div>
        <input
          ref={inputRef}
          type="range"
          min="0"
          max={String(Math.max(1, meta.totalSteps))}
          step="1"
          defaultValue="0"
          disabled={idle}
          aria-label="Drag anywhere in the run"
          className="absolute inset-0 w-full cursor-pointer appearance-none bg-transparent"
          onPointerDown={beginScrub}
          onPointerUp={endScrub}
          onPointerCancel={endScrub}
          onInput={(event) => stage.current?.seekStep(Number(event.currentTarget.value), scrubbing.current)}
        />
      </div>
      <div ref={readoutRef} className="w-[35ch] shrink-0 overflow-hidden text-ellipsis whitespace-nowrap text-right font-mono text-2xs tabular-nums text-ink">{meta.status === 'loading' ? 'Loading scene and replay…' : meta.status === 'error' ? 'error' : ''}</div>
      <div className="mx-0.5 h-5 w-px bg-white/10" />
      <BarButton title={`Playing at ${speed}× the world's own pace — click for the next speed (x)`} onClick={cycleSpeed}>
        <span className="inline-block w-9 text-center tabular-nums">×{speed}</span>
      </BarButton>
      <div className="mx-0.5 h-5 w-px bg-white/10" />
      <BarButton on={debug} title={jump === 1 ? 'Inspect both streams (g)' : 'Show what the world is really doing (g)'} onClick={() => patch({ debug: !debug, ...(jump === 1 && !debug ? { panelOpen: true, panel: 'reward' } : {}) })}>◎</BarButton>
      {live && <span className="mx-1 size-1.5 motion-safe:animate-pulse rounded-full bg-good" title="Being recorded right now" />}
    </div>
  );
}
