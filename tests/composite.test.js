import { describe, it, expect } from 'vitest';
import { buildRig } from '../src/tryon/rig.js';
import { mannequinLandmarks, MANNEQUIN } from '../src/tryon/mannequin.js';
import { pixelsPerMetre } from '../src/tryon/bagPose.js';
import { bodyOutline, blurStreak, blurSamples, SHUTTER_S } from '../src/tryon/bagComposite.js';

const frame = { width: MANNEQUIN.width, height: MANNEQUIN.height };
const rig = buildRig(mannequinLandmarks(), frame);
const ppm = pixelsPerMetre(rig);

// Ray casting point-in-polygon.
const inside = (poly, p) => {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) c = !c;
  }
  return c;
};

describe('bodyOutline (where the bag may cast its shadow)', () => {
  const poly = bodyOutline(rig, ppm);
  it('covers the torso, the hip sides and the top of the legs', () => {
    expect(inside(poly, { x: rig.sMid.x, y: rig.sMid.y + 5 })).toBe(true); // chest
    expect(inside(poly, { x: 320, y: 400 })).toBe(true); // belly
    expect(inside(poly, { x: rig.L.h.x - 0.05 * ppm, y: rig.L.h.y })).toBe(true); // side of the hip
    expect(inside(poly, { x: 320, y: rig.hMid.y + 0.25 * ppm })).toBe(true); // thighs
  });
  it('does not reach the wall beside the body', () => {
    expect(inside(poly, { x: rig.L.h.x - 0.2 * ppm, y: rig.L.h.y })).toBe(false);
    expect(inside(poly, { x: rig.R.h.x + 0.2 * ppm, y: rig.R.h.y })).toBe(false);
    expect(inside(poly, { x: 320, y: rig.hMid.y + 0.5 * ppm })).toBe(false);
  });
});

describe('blurStreak (motion blur length)', () => {
  it('standing still or slow: no blur', () => {
    expect(blurStreak({ x: 100, y: 100 }, { x: 100, y: 100 }, 1 / 30, 50)).toBeNull();
    expect(blurStreak({ x: 100, y: 100 }, { x: 101, y: 100 }, 1 / 30, 50)).toBeNull(); // 30 px/s -> 0.5 px
  });
  it('fast move: streak = speed x shutter, along the motion', () => {
    const s = blurStreak({ x: 100, y: 100 }, { x: 130, y: 100 }, 1 / 30, 50); // 900 px/s
    expect(s.dx).toBeCloseTo(900 * SHUTTER_S, 5);
    expect(s.dy).toBeCloseTo(0, 5);
  });
  it('capped, and nothing after a pause or a cut', () => {
    const s = blurStreak({ x: 0, y: 0 }, { x: 0, y: 300 }, 1 / 30, 20);
    expect(Math.hypot(s.dx, s.dy)).toBeCloseTo(20, 5);
    expect(blurStreak({ x: 0, y: 0 }, { x: 0, y: 300 }, 0.5, 20)).toBeNull(); // stale previous sample
    expect(blurStreak(null, { x: 0, y: 0 }, 1 / 30, 20)).toBeNull();
  });
});

describe('blurSamples', () => {
  it('copies at most ~1.5 px apart, so a long streak is smooth (regression: 5 copies over 22 px showed ghosts)', () => {
    for (const len of [2, 6, 12, 22]) expect(len / (blurSamples(len) - 1)).toBeLessThanOrEqual(1.5);
    expect(blurSamples(100)).toBe(16); // capped for phones; the streak is capped too
  });
});
