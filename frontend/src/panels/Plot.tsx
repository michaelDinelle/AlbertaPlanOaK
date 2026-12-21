import { useEffect, useRef, type PointerEvent } from 'react';
import { formatStep } from '../format';
import { frameListeners, type Frame } from '../theater/stage';
import { PLOT_INSET, drawPlot, valueAt, type PlotSpec } from './plotter';

const NO_MARKS = { playhead: null, cursor: null } as const;

export function Plot({ label, height, spec, yLabel, xLabel = 'steps', playhead = false, seek }: {
  label: string;
  height: number;
  spec: PlotSpec;
  yLabel: string;
  xLabel?: string;
  playhead?: boolean;
  seek?: (step: number, dragging?: boolean) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);
  const cursorRef = useRef<HTMLDivElement | null>(null);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const stepRef = useRef<HTMLDivElement | null>(null);
  const valueRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const specRef = useRef(spec);
  specRef.current = spec;
  const widthRef = useRef(0);
  const marks = useRef({ playhead: null as number | null, cursor: null as number | null });
  const lastDragStep = useRef<number | null>(null);
  const draggingPlot = useRef(false);
  const raf = useRef(0);

  const updateOverlays = (): void => {
    const width = widthRef.current || canvasRef.current?.clientWidth || 0;
    if (width <= 0) return;
    const xMax = Math.max(1, specRef.current.xMax);
    const span = Math.max(1, width - PLOT_INSET.left - PLOT_INSET.right);
    const phEl = playheadRef.current;
    if (phEl !== null) {
      const ph = marks.current.playhead;
      if (ph !== null && ph <= xMax) {
        const x = PLOT_INSET.left + (ph / xMax) * span;
        phEl.hidden = false;
        phEl.style.transform = `translateX(${x.toFixed(1)}px)`;
      } else {
        phEl.hidden = true;
      }
    }
    const curEl = cursorRef.current;
    const card = cardRef.current;
    const cursor = marks.current.cursor;
    if (curEl !== null) {
      if (cursor !== null && cursor <= xMax) {
        const x = PLOT_INSET.left + (cursor / xMax) * span;
        curEl.hidden = false;
        curEl.style.transform = `translateX(${x.toFixed(1)}px)`;
      } else {
        curEl.hidden = true;
      }
    }
    if (card === null) return;
    if (cursor === null) {
      card.hidden = true;
      return;
    }
    const current = specRef.current;
    if (stepRef.current !== null) stepRef.current.textContent = formatStep(cursor);
    current.lines.forEach((line, i) => {
      const el = valueRefs.current[i];
      if (el === null || el === undefined) return;
      const v = valueAt(line, cursor);
      el.textContent = v === null ? '—' : current.yFormat(v);
    });
    const x = PLOT_INSET.left + (cursor / xMax) * span;
    card.hidden = false;
    const cardWidth = card.offsetWidth;
    card.style.left = `${Math.max(0, Math.min(width - cardWidth, x + 12 + cardWidth <= width ? x + 12 : x - 12 - cardWidth)).toFixed(1)}px`;
  };

  const draw = (): void => {
    raf.current = 0;
    const canvas = canvasRef.current;
    if (canvas === null) return;
    widthRef.current = canvas.clientWidth;
    drawPlot(canvas, specRef.current, NO_MARKS);
    updateOverlays();
  };
  const schedule = (): void => {
    if (raf.current === 0) raf.current = requestAnimationFrame(draw);
  };

  useEffect(() => {
    const canvas = canvasRef.current!;
    const observer = new ResizeObserver(schedule);
    observer.observe(canvas);
    const listen = (frame: Frame): void => {
      marks.current.playhead = playhead ? Math.max(0, frame.step) : null;
      if (playhead) updateOverlays();
    };
    frameListeners.add(listen);
    schedule();
    return () => {
      observer.disconnect();
      frameListeners.delete(listen);
      cancelAnimationFrame(raf.current);
      raf.current = 0;
      if (draggingPlot.current) {
        draggingPlot.current = false;
        const step = lastDragStep.current;
        lastDragStep.current = null;
        if (seek !== undefined && step !== null) seek(step, false);
      }
    };
  }, [playhead]);

  useEffect(schedule, [spec]);

  const stepAt = (event: PointerEvent<HTMLElement>): number | null => {
    const rect = event.currentTarget.getBoundingClientRect();
    const f = (event.clientX - rect.left - PLOT_INSET.left) / Math.max(1, rect.width - PLOT_INSET.left - PLOT_INSET.right);
    if (f < 0 || f > 1) return null;
    return Math.round(f * specRef.current.xMax);
  };

  return (
    <div
      role="img"
      aria-label={label}
      className={`relative shrink-0 ${seek === undefined ? '' : 'cursor-ew-resize touch-none select-none rounded-md hover:bg-white/5'}`}
      onPointerDown={(event) => {
        if (seek === undefined || event.button !== 0 || !event.isPrimary) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        const step = stepAt(event);
        if (step !== null) {
          draggingPlot.current = true;
          lastDragStep.current = step;
          seek(step, true);
        }
      }}
      onPointerMove={(event) => {
        const step = stepAt(event);
        marks.current.cursor = step;
        if (seek !== undefined && draggingPlot.current) {
          if (event.buttons === 0) {
            draggingPlot.current = false;
            const finalStep = step ?? lastDragStep.current;
            lastDragStep.current = null;
            if (finalStep !== null) seek(finalStep, false);
          } else if (step !== null) {
            lastDragStep.current = step;
            seek(step, true);
          }
        }
        updateOverlays();
      }}
      onPointerUp={(event) => {
        if (event.currentTarget.hasPointerCapture(event.pointerId)) {
          event.currentTarget.releasePointerCapture(event.pointerId);
        }
        if (draggingPlot.current) {
          draggingPlot.current = false;
          const step = stepAt(event) ?? lastDragStep.current;
          lastDragStep.current = null;
          if (seek !== undefined && step !== null) seek(step, false);
        }
      }}
      onPointerCancel={(event) => {
        if (event.currentTarget.hasPointerCapture(event.pointerId)) {
          event.currentTarget.releasePointerCapture(event.pointerId);
        }
        if (draggingPlot.current) {
          draggingPlot.current = false;
          const step = stepAt(event) ?? lastDragStep.current;
          lastDragStep.current = null;
          if (seek !== undefined && step !== null) seek(step, false);
        }
      }}
      onLostPointerCapture={(event) => {
        if (draggingPlot.current) {
          draggingPlot.current = false;
          const step = stepAt(event) ?? lastDragStep.current;
          lastDragStep.current = null;
          if (seek !== undefined && step !== null) seek(step, false);
        }
      }}
      onPointerLeave={() => {
        marks.current.cursor = null;
        updateOverlays();
      }}
    >
      <span className="pointer-events-none absolute left-0.5 top-0 font-mono text-2xs text-ink-dim">{yLabel}</span>
      <div className="relative" style={{ height }}>
        <canvas ref={canvasRef} className="block h-full w-full" />
        <div
          ref={playheadRef}
          hidden
          className="pointer-events-none absolute left-0 w-px bg-seed/70"
          style={{ top: PLOT_INSET.top, bottom: PLOT_INSET.bottom, willChange: 'transform' }}
        />
        <div
          ref={cursorRef}
          hidden
          className="pointer-events-none absolute left-0 w-px border-l border-dashed border-ink-faint/60"
          style={{ top: PLOT_INSET.top, bottom: PLOT_INSET.bottom, willChange: 'transform' }}
        />
      </div>
      <div ref={cardRef} hidden className="glass pointer-events-none absolute top-6 whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs text-ink">
        <div ref={stepRef} className="font-mono tabular-nums text-ink-dim" />
        {spec.lines.map((line, i) => (
          <div key={line.label} className="mt-0.5 flex items-center gap-1.5">
            <span className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: line.tone }} />
            <span ref={(el) => { valueRefs.current[i] = el; }} className="font-mono tabular-nums" />
            <span className="text-ink-dim">{line.label}</span>
          </div>
        ))}
      </div>
      <div className="pr-1 text-right font-mono text-2xs text-ink-dim">{xLabel}</div>
    </div>
  );
}
