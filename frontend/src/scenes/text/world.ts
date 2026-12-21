import * as THREE from 'three/webgpu';
import { buildAurora } from '@kit/aurora';
import { makeHeightField } from '@kit/heightfield';
import { makeLandscape } from '@kit/landscape';
import { makeMountains } from '@kit/mountains';
import { streamFor } from '@kit/rng';
import type { SceneContext } from '@kit/types';
import { coniferTreeGeometry, plantInstances, rockGeometry } from '@kit/vegetation';
import type { WorldBuilder, WorldCore } from '@kit/world';

export const FAR = 5400;

function treeline(world: WorldBuilder, heightAt: (x: number, z: number) => number) {
  const random = streamFor(0, 'winterRidge');
  const stands = 38, perStand = 18;
  const pines = plantInstances(world, 'spruce', coniferTreeGeometry(), new THREE.MeshStandardMaterial({ color: 0xffffff, flatShading: true, roughness: 1 }), stands * perStand);
  const shade = new THREE.Color(0x465a79), haze = new THREE.Color(0x8192b2), tint = new THREE.Color();
  for (let i = 0; i < stands; i++) {
    const depth = random(), z = -32 - 86 * depth, x = (i % 2 ? 1 : -1) * (0.21 + 1.25 * random()) * (14 - z);
    for (let j = 0; j < perStand; j++) {
      const px = x + (random() - 0.5) * 15, pz = z + (random() - 0.5) * 9;
      const h = (0.58 + 2.7 * random() ** 2) * (1 + 0.8 * depth);
      pines.transform.position.set(px, heightAt(px, pz) - 0.18, pz);
      pines.transform.rotation.y = random() * Math.PI;
      pines.transform.scale.set(h * 0.72, h, h * 0.72);
      pines.write(i * perStand + j, tint.copy(shade).lerp(haze, depth * 0.85 + 0.14 * random()));
    }
  }
  pines.commit(stands * perStand);
  const count = 48;
  const stones = plantInstances(world, 'granite', rockGeometry(3, 1), new THREE.MeshStandardMaterial({ color: 0x586782, vertexColors: true, flatShading: true, roughness: 1 }), count);
  for (let i = 0; i < count; i++) {
    const x = (i % 2 ? 1 : -1) * (5.9 + random() * 7), z = random() * 10 - 8;
    const r = 0.24 + 2.4 * random() ** 2;
    stones.transform.position.set(x, heightAt(x, z) - 0.08 * r, z);
    stones.transform.rotation.y = random() * Math.PI;
    stones.transform.scale.set(r * 1.5, r * 0.65, r);
    stones.write(i);
  }
  stones.commit(count);
}

export async function buildWorld(ctx: SceneContext, scene: THREE.Scene): Promise<WorldCore> {
  const night = ctx.tokens.palettes.night;
  const land = makeLandscape(scene, 'winterRidge', night, 'night', {
    sky: {
      sunDir: [-0.49, 0.117, -0.86], moon: true, sunSize: 0.014, sunColor: 0xe2ecff, sunHdr: 1.35, sunGlow: 0.02,
      topSpread: 0.32, stars: { intensity: 2.8, density: 180, threshold: 0.97, size: 0.095, twinkle: 0.1, color: 0xdcecff },
    },
    light: { sunDir: [-0.52, 0.63, -0.58], pointCount: 0 },
  });
  const { world, sky, rig, fog } = land;
  sky.fit(FAR);
  sky.setColors(0x101831, 0x666d99, 0x424e69);
  world.time(world.own(buildAurora(sky, 0xd392d3, 2.6))).setGain(0.68);
  fog.density = 0.00037;
  fog.color.set(0x646c95);
  rig.sun.color.set(0xc9dfff);
  rig.sun.intensity = 1.75;
  rig.sun.shadow.normalBias = 0.03;
  rig.hemi.color.set(0xc5d8f4);
  rig.hemi.groundColor.set(0x70678b);
  rig.hemi.intensity = 1.42;
  rig.setShadowFocus({ x: 0, y: 1.5, z: 0 }, 10);
  const field = makeHeightField({
    court: { halfX: 5.5, halfZ: 1.4, rise: 0.055 },
    octaves: [
      { wavelength: 38, amplitude: 2.5, seed: 165 },
      { wavelength: 11, amplitude: 0.55, seed: 32 },
      { wavelength: 3.6, amplitude: 0.09, seed: 11 },
    ],
  });
  land.surface({
    name: 'snowfield', follow: false, height: field.height, radius: 4096, segments: 224,
    colorA: 0x687997, colorB: 0xb7c6de, roughness: 1,
    detail: s => s.color.mul(s.noise(s.p.xz.mul(3.5)).mul(0.055).add(0.945)),
  });
  treeline(world, field.heightAt);
  const peaks = await makeMountains(world, { ...night, groundA: 0x344464, hemiSky: 0xa8c7e8, skyHorizon: 0x92a1cd });
  peaks.scale.set(1.55, 0.78, 1);
  return world.seal<WorldCore>({});
}
