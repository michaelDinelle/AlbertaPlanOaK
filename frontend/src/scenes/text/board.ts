import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { float, texture } from 'three/tsl';
import { makeWorld, type WorldCore } from '@kit/world';
import { makeDisplay } from './display';

export const CENTER = 3.06;
export const WIDTH = 10.16;
export const HEIGHT = 5.06;

function bezel(width: number, height: number, depth: number, radius: number, bevel: number) {
  const s = new THREE.Shape(), x = width / 2 - radius, y = height / 2 - radius, r = radius - bevel;
  s.absarc(x, y, r, 0, Math.PI / 2);
  s.absarc(-x, y, r, Math.PI / 2, Math.PI);
  s.absarc(-x, -y, r, Math.PI, 1.5 * Math.PI);
  s.absarc(x, -y, r, 1.5 * Math.PI, 2 * Math.PI);
  s.closePath();
  return new THREE.ExtrudeGeometry(s, { depth: depth - 2 * bevel, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 4, curveSegments: 8 }).translate(0, 0, bevel - depth);
}

export function buildBoard() {
  const board = makeWorld('byteReader');
  const face = board.add(new THREE.Group());
  face.position.y = CENTER;
  face.rotation.x = -0.042;
  const metal = (color: number, roughness = 0.35, metalness = 0.6) =>
    board.own(new THREE.MeshStandardMaterial({ color, roughness, metalness }));
  const graphite = metal(0x455065), glass = metal(0x202a3c, 0.48, 0.25), rim = metal(0xacbbce, 0.36, 0.65);
  const rubber = metal(0x151c2c, 0.78, 0.04);
  const part = (group: THREE.Group, geometry: THREE.BufferGeometry, material: THREE.Material, x: number, y: number, z: number) => {
    const mesh = new THREE.Mesh(board.own(geometry), material);
    group.add(mesh);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  };
  const box = (group: THREE.Group, material: THREE.Material, x: number, y: number, z: number, w: number, h: number, d: number, r = 0.02) =>
    part(group, new RoundedBoxGeometry(w, h, d, 2, r), material, x, y, z);
  part(face, bezel(WIDTH, HEIGHT, 0.52, 0.25, 0.09), graphite, 0, 0, -0.095);
  part(face, bezel(10.11, 5.01, 0.10, 0.22, 0.024), rim, 0, 0, -0.038);
  part(face, bezel(10.065, 4.965, 0.09, 0.2, 0.024), glass, 0, 0, 0);
  part(face, bezel(9.69, 4.59, 0.046, 0.075, 0.012), rubber, 0, 0, 0.007);
  const display = board.own(makeDisplay());
  const screen = board.own(new THREE.MeshBasicNodeMaterial({ fog: false }));
  screen.colorNode = texture(display.texture).bias(float(-0.55)).rgb.mul(1.55);
  const panel = part(face, new THREE.PlaneGeometry(9.6, 4.5), screen, 0, 0, 0.011);
  panel.castShadow = panel.receiveShadow = false;

  box(board.group, graphite, 0, 0.025, -0.17, 10.6, 0.26, 2.04, 0.085);
  box(board.group, rim, 0, 0.137, -0.17, 10.49, 0.038, 1.91);
  box(board.group, glass, 0, 0.178, -0.17, 10.44, 0.075, 1.86);
  for (const side of [-1, 1]) {
    box(board.group, rubber, side * 3.88, 0.255, -0.1, 1.42, 0.1, 1.16, 0.035);
    box(board.group, graphite, side * 3.88, 0.465, -0.1, 1.32, 0.45, 1.06, 0.06);
    box(board.group, glass, side * 3.88, 0.4, 0.43, 1.2, 0.16, 0.044);
    for (const vertical of [-1, 1]) {
      const x = side * 4.891, y = vertical * 2.345;
      part(face, new THREE.CylinderGeometry(0.048, 0.056, 0.014, 20).rotateX(Math.PI / 2), rim, x, y, 0.004);
      part(face, new THREE.CylinderGeometry(0.027, 0.027, 0.012, 6).rotateX(Math.PI / 2), rubber, x, y, 0.007);
    }
  }
  return board.seal<Board>({ draw: display.draw, clear: display.clear });
}

export interface Board extends WorldCore {
  draw: ReturnType<typeof makeDisplay>['draw'];
  clear: ReturnType<typeof makeDisplay>['clear'];
}
