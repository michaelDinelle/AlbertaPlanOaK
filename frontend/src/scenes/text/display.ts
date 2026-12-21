import * as THREE from 'three/webgpu';
import { byteLabel, readable } from '../../data/bytes';
import { percent, type TextFrame } from '../../data/textInference';
import { POLICY_NAMES } from '../../panels/charts';
import { formatCount } from '../../format';
import { formatBytePerplexity } from '@sim/envs/text';

const W = 1920, H = 900, PAD = 78;
const IVORY = '#fff4e0', PINK = '#ff518d', BLUE = '#93d5f0', LABEL = '#adbbd2';
const MONO = 'ui-monospace, "SF Mono", Menlo, monospace';

function wrap(context: string, columns: number) {
  const lines: string[] = [];
  for (let line of context.split('\n')) {
    while (line.length > columns) {
      const space = line.lastIndexOf(' ', columns - 1);
      let cut = space < 0 ? columns : space + 1;
      if (/[\uD800-\uDBFF]/.test(line[cut - 1]!)) cut--;
      lines.push(line.slice(0, cut));
      line = line.slice(cut);
    }
    lines.push(line);
  }
  return lines;
}

export function makeDisplay() {
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d', { alpha: false })!;
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  texture.name = 'textStream';
  const background = ctx.createLinearGradient(0, 0, W * 0.28, H);
  background.addColorStop(0, '#192337');
  background.addColorStop(0.53, '#101724');
  background.addColorStop(1, '#141e31');

  function font(size: number, weight = 500) {
    ctx.font = weight + ' ' + size + 'px ' + MONO;
  }

  function columns(size: number) {
    font(size);
    return Math.floor((W - 2 * PAD - 18) / ctx.measureText('M').width);
  }

  function print(text: string, x: number, y: number, size: number, color: string, align: CanvasTextAlign = 'left', weight = 500, maxWidth = W - 2 * PAD) {
    font(size, weight);
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(text, x, y, maxWidth);
  }

  function line(x: number, y: number, w: number, h: number, color: string) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }

  function heading(title: string, step: number, compact: boolean) {
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, W, H);
    line(PAD, 50, 42, 6, BLUE);
    line(PAD, 62, 30, 6, BLUE);
    line(PAD, 74, 19, 6, BLUE);
    ctx.letterSpacing = '3px';
    print(title, PAD + 65, 78, compact ? 48 : 35, LABEL, 'left', 650);
    ctx.letterSpacing = '1px';
    print(formatCount(step) + ' BYTES SEEN', W - PAD, 78, compact ? 48 : 35, LABEL, 'right');
    ctx.letterSpacing = '0px';
  }

  function source(f: TextFrame, compact: boolean) {
    const { text, last } = readable(Uint8Array.from(f.sourceHistory));
    const active = last === ' ' ? '␣' : last === '\n' ? '↵' : last;
    const size = compact ? 82 : 64, spacing = compact ? 98 : 76;
    const width = columns(size), baseline = 306;
    const count = (compact ? 2 : 3) - Number(!!f.rule);
    const before = text.slice(0, text.length - last.length);
    const rows = wrap(before + active, width).slice(-count);
    if (active && !rows.at(-1)?.endsWith(active)) rows.splice(0, rows.length, ...wrap(before, width).concat(active).slice(-count));
    if (f.rule) {
      const offset = f.cursor - f.sourceHistory.length;
      const distance = formatCount(f.rule.distance) + ' B earlier';
      const earlier = f.rule.start >= offset
        ? readable(Uint8Array.from(f.sourceHistory.slice(f.rule.start - offset, f.rule.end - offset))).text.trimEnd()
        : 'Rule at byte ' + formatCount(f.rule.start);
      print('↳ ' + distance, PAD, compact ? 183 : 154, compact ? 51 : 42, BLUE, 'left', 500, 525);
      print(earlier, 650, compact ? 183 : 154, compact ? 51 : 42, LABEL, 'left', 500, W - PAD - 650);
    }
    let x = PAD;
    rows.forEach((row, i) => {
      const distance = rows.length - i - 1;
      const copy = distance ? row : row.slice(0, row.length - active.length);
      print(copy, PAD, baseline - distance * spacing, size, distance > 1 ? '#c6cbda' : IVORY);
      if (!distance) x += ctx.measureText(copy).width;
    });
    ctx.save();
    ctx.shadowColor = '#ff427e66';
    ctx.shadowBlur = 12;
    print(active, x, baseline, size, PINK, 'left', 700);
    line(x + ctx.measureText(active).width + 5, baseline - size + 10, compact ? 10 : 7, size + 1, PINK);
    ctx.restore();
    if (!f.cursor) print('Beginning of stream', PAD + 48, baseline, size, LABEL);
  }

  function forecast(f: TextFrame, compact: boolean) {
    const size = compact ? 62 : 50, label = compact ? 52 : 42, glyph = compact ? 78 : 64;
    const y = 427;
    print('TOP BYTE', PAD, y, label, LABEL, 'left', 650, 248);
    print(byteLabel(f.greedy), 356, y, glyph, PINK, 'left', 650, 158);
    print(percent(f.probabilities[f.greedy]!), 755, y, size, IVORY, 'right', 500, 220);
    line(790, 371, 2, 70, '#405169');
    print('TRUE', 828, y, label, LABEL, 'left', 650, 141);
    print(f.actual === null ? 'END' : byteLabel(f.actual), 991, y, glyph, IVORY, 'left', 650, 158);
    print(f.actualProbability === null ? '—' : percent(f.actualProbability), 1395, y, size, IVORY, 'right', 500, 222);
    line(1430, 371, 2, 70, '#405169');
    print('SURPRISE', 1646, 393, compact ? 48 : 37, LABEL, 'center', 650);
    print(f.lossBits === null ? '—' : f.lossBits.toFixed(3) + ' bits', 1646, 449, size, IVORY, 'center', 500, 383);
  }

  function writing(f: TextFrame, compact: boolean) {
    const label = compact ? 52 : 40;
    const by = POLICY_NAMES[f.policy] + (f.generationComplete ? ' · WRITING ENDED' : ' · SELF-FED');
    const start = 'FROM ' + formatCount(f.origin) + '   +' + formatCount(f.generatedOffset);
    print(by, PAD, 541, label, BLUE, 'left', 650, 817);
    print(start, W - PAD, 541, label, LABEL, 'right', 500, 884);
    if (!f.generatedOffset) {
      print(f.generationComplete ? 'End of writing' : 'Press play to start writing', PAD, 684, compact ? 72 : 59, LABEL);
      return;
    }
    const size = compact ? 81 : 67;
    const text = readable(Uint8Array.from(f.generatedHistory)).text.replaceAll('\n', '↵').replace(/ $/, '␣');
    const rows = wrap(text, columns(size)).slice(-2);
    rows.forEach((row, i) => {
      print(row, PAD, 729 - (rows.length - 1 - i) * (compact ? 92 : 83), size, i === rows.length - 1 ? BLUE : '#9bbdd3');
    });
  }

  function score(f: TextFrame, compact: boolean) {
    const loss = f.cursor ? f.totalLossBits / f.cursor : null;
    const size = compact ? 62 : 50, label = compact ? 52 : 42;
    print(compact ? 'LOSS' : 'ONLINE LOSS', PAD, 847, label, LABEL, 'left', 650);
    print(loss === null ? '—' : loss.toFixed(3), 680, 847, size, IVORY, 'right', 650, 274);
    print('bits/byte', 706, 847, label, LABEL);
    print(loss === null ? '—' : formatBytePerplexity(loss), 1410, 847, size, IVORY, 'right', 650, 373);
    print('perplexity', W - PAD, 847, label, LABEL, 'right');
  }

  return {
    texture,
    clear() {
      ctx.fillStyle = background;
      ctx.fillRect(0, 0, W, H);
      texture.needsUpdate = true;
    },
    draw(frame: TextFrame | undefined, cursor: number, compact: boolean) {
      heading(!frame ? 'SEEKING' : frame.rule ? 'SOURCE  /  RULE' : frame.generatedOffset ? 'SOURCE' : 'PROMPT', cursor, compact);
      if (frame) {
        source(frame, compact);
        line(PAD, 344, W - 2 * PAD, 2, '#354660');
        forecast(frame, compact);
        line(PAD, 470, W - 2 * PAD, 2, '#526780');
        writing(frame, compact);
        line(PAD, 773, W - 2 * PAD, 2, '#354660');
        score(frame, compact);
      }
      texture.needsUpdate = true;
    },
    dispose() { texture.dispose(); },
  };
}
