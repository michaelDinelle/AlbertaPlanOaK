import type { OrbitRigOptions } from '@kit/rigs';
import { StageScene, type Stage } from '@kit/stage';
import type { FrameUpdate, SceneContext, SceneFactory, ScenePost, SceneSize } from '@kit/types';
import type { WorldCore } from '@kit/world';
import type { TextFrame } from '../../data/textInference';
import { buildBoard, CENTER, HEIGHT, WIDTH, type Board } from './board';
import { buildWorld, FAR } from './world';

const HOME = 12;

class TextScene extends StageScene<WorldCore> {
  readonly post: ScenePost = { bloom: 0.065, fog: { from: ['night', 'fog'] } };
  readonly controlHz = 12;
  protected readonly stageName = 'text';
  private board!: Board;
  private current?: TextFrame;
  private cursor = -1;
  private redraw = true;
  private observer?: ResizeObserver;
  private fit = 1;
  private compact = false;
  private extent!: SceneSize;

  protected buildWorld(ctx: SceneContext) { return buildWorld(ctx, this.scene); }
  protected buildActors() {
    this.board = buildBoard();
    this.scene.add(this.board.group);
  }
  protected rigOptions(): OrbitRigOptions {
    return {
      target: [0, CENTER, 0], distance: HOME, azimuth: 0.075, polar: 1.495, near: 0.5, far: FAR,
      limits: { minPolar: 1.23, maxPolar: 1.57, minAzimuth: -0.49, maxAzimuth: 0.49, minDistance: HOME * 0.91, maxDistance: HOME * 1.5 },
      zoomSpeed: 0.00075,
    };
  }
  protected overlayOptions() { return {}; }

  protected start(ctx: SceneContext) {
    this.resize(ctx.size);
    if (ctx.canvas.classList.contains('theater-canvas')) {
      this.observer = new ResizeObserver(() => this.resize(this.extent));
      for (const id of ['side-panel', 'theater-controls']) {
        const element = document.getElementById(id);
        if (element) this.observer.observe(element);
      }
    }
  }

  override resize(size: SceneSize) {
    this.extent = size;
    super.resize(size);
    if (!this.rig || !size.width || !size.height) return;
    const { width, height } = size;
    const live = this.ctx?.canvas.classList.contains('theater-canvas');
    const panel = live ? document.getElementById('side-panel')?.getBoundingClientRect() : null;
    const controls = live ? document.getElementById('theater-controls')?.getBoundingClientRect() : null;
    const drawer = panel?.width && panel.left < width * 0.25;
    const right = panel?.width && !drawer ? panel.left : width;
    const bottom = drawer ? panel.top : controls?.top ?? height;
    const top = live ? 55 : 0;
    const span = Math.max(1, bottom - top);
    const scale = Math.min(right * (right < 650 ? 0.87 : 0.81) / WIDTH, span * (live ? 0.74 : 0.62) / HEIGHT);
    const compact = WIDTH * scale < 560;
    if (compact !== this.compact) this.redraw = true;
    this.compact = compact;
    this.fit = height / (2 * HOME * scale * Math.tan(this.camera.fov * Math.PI / 360));
    this.camera.near = 0.5 * this.fit;
    this.camera.setViewOffset(width, height, (width - right) / 2, height / 2 - top - span * 0.52, width, height);
  }

  clearReplay() {
    this.current = undefined;
    this.redraw = true;
    this.board.clear();
  }

  protected tick(frame: FrameUpdate, { world, rig, time }: Stage<WorldCore>) {
    rig.update(frame.dtReal);
    this.camera.position.sub(rig.target).multiplyScalar(this.fit).add(rig.target);
    world.setTime(time);
    if (!this.redraw && this.current === frame.text && this.cursor === frame.position) return;
    this.current = frame.text;
    this.cursor = frame.position;
    this.redraw = false;
    this.board.draw(this.current, this.cursor, this.compact);
  }

  protected drop() {
    this.observer?.disconnect();
    this.board?.dispose();
  }
}

export default (() => new TextScene()) satisfies SceneFactory;
