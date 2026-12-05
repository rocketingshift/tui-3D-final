import { describe, it, expect } from 'vitest';
import { buildRig, OneEuro } from '../src/tryon/rig.js';

function pose({ rs, ls, rh, lh, v = 0.99 }) {
  const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, visibility: 0 }));
  lm[12] = { ...rs, visibility: v };
  lm[11] = { ...ls, visibility: v };
  if (rh) lm[24] = { ...rh, visibility: v };
  if (lh) lm[23] = { ...lh, visibility: v };
  return lm;
}

const frame = { width: 1000, height: 1000 };

describe('buildRig', () => {
  it('needs both shoulders', () => {
    expect(buildRig(pose({ rs: { x: 0.4, y: 0.3 }, ls: { x: 0.6, y: 0.3 }, v: 0.1 }), frame)).toBeNull();
  });
  it('estimates the hips when they are out of view', () => {
    const rig = buildRig(pose({ rs: { x: 0.4, y: 0.3 }, ls: { x: 0.6, y: 0.3 } }), frame);
    expect(rig.hipsEstimated).toBe(true);
    expect(rig.hMid.y).toBeCloseTo(300 + 200 * 1.55, 5);
    expect(rig.hMid.x).toBeCloseTo(500, 5);
  });
  it('uses real hips when visible', () => {
    const rig = buildRig(pose({ rs: { x: 0.4, y: 0.3 }, ls: { x: 0.6, y: 0.3 }, rh: { x: 0.44, y: 0.7 }, lh: { x: 0.56, y: 0.7 } }), frame);
    expect(rig.hipsEstimated).toBe(false);
    expect(rig.L.h.x).toBeCloseTo(440, 5);
  });
});

describe('OneEuro', () => {
  it('smooths jitter when still and follows quickly when moving', () => {
    const f = new OneEuro();
    let t = 0;
    let out = 0;
    // jitter of ±3px around 100 at 30 fps
    const still = [];
    for (let i = 0; i < 60; i++) {
      t += 1 / 30;
      out = f.filter(100 + (i % 2 ? 3 : -3), t);
      if (i > 20) still.push(out);
    }
    const spread = Math.max(...still) - Math.min(...still);
    expect(spread).toBeLessThan(3); // raw spread is 6
    // fast move to 400
    for (let i = 0; i < 6; i++) {
      t += 1 / 30;
      out = f.filter(400, t);
    }
    expect(out).toBeGreaterThan(330);
  });
});
