import { describe, it, expect } from 'vitest';
import { matteRoi, capsulePrior, colorPosterior, guidedFilter, armMatte, temporalBlend, shiftPrev, armMotion, refineCapsules, matteGrid, matteScaleFor, sharpAlpha, MATTE_BUDGET, adaptBudget } from '../src/tryon/armMatte.js';

const SKIN = [220, 170, 140];
const BLACK = [22, 22, 26];

/** w x h RGBA image: background colour, with a vertical stripe [x0, x1) of another colour. */
function stripeImage(w, h, x0, x1, bg, fg) {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const c = x >= x0 && x < x1 ? fg : bg;
      const o = (y * w + x) * 4;
      d[o] = c[0];
      d[o + 1] = c[1];
      d[o + 2] = c[2];
      d[o + 3] = 255;
    }
  return d;
}

/** Mean distance (px) of the 0.5 crossing on each row from the expected edges. */
function edgeError(alpha, w, h, edges) {
  let sum = 0, n = 0;
  for (let y = 10; y < h - 10; y++) {
    const row = (x) => alpha[y * w + x];
    for (const e of edges) {
      // find the crossing nearest to e
      let best = Infinity;
      for (let x = 1; x < w; x++) {
        const a = row(x - 1) - 0.5, b = row(x) - 0.5;
        if ((a < 0) !== (b < 0)) {
          const xc = x - 1 + a / (a - b) + 0.5; // pixel centres at x + 0.5
          best = Math.min(best, Math.abs(xc - e));
        }
      }
      sum += best;
      n++;
    }
  }
  return sum / n;
}

const W = 200, H = 200;
const ones = (n) => new Float32Array(n).fill(1);

describe('armMatte', () => {
  it('snaps a misplaced capsule to the real arm edge', () => {
    // Real arm: x 85..115 (30 px). Tracked capsule: centred 8 px off, at x = 108.
    const rgba = stripeImage(W, H, 85, 115, BLACK, SKIN);
    const roi = { x: 0, y: 0, w: W, h: H };
    const capsules = [{ a: { x: 108, y: -20 }, b: { x: 108, y: 220 }, w: 36 }];
    const alpha = armMatte({ rgba, roi, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    expect(edgeError(alpha, W, H, [85, 115])).toBeLessThanOrEqual(1.5);
  });

  it('removes background outside the person', () => {
    const rgba = stripeImage(W, H, 85, 115, BLACK, SKIN);
    const person = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < 100; x++) person[y * W + x] = 1; // right half is background
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules: [{ a: { x: 100, y: -20 }, b: { x: 100, y: 220 }, w: 36 }], personAlpha: person, prev: null, motionPx: 0, ppm: 400 });
    for (let y = 20; y < 180; y++) for (let x = 106; x < 200; x++) expect(alpha[y * W + x]).toBeLessThan(0.05);
  });

  it('a blurry person mask at the arm outline does not shrink the arm', () => {
    // Regression (sample video t=10.3): MediaPipe's 256 px mask, scaled up,
    // ramps over ~16 px at the body outline; multiplying by it twice moved the
    // edge 3-6 px inside the arm.
    const rgba = stripeImage(W, H, 85, 115, BLACK, SKIN);
    const person = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) person[y * W + x] = Math.min(1, Math.max(0, (115 + 8 - (x + 0.5)) / 16));
    const capsules = [{ a: { x: 100, y: -20 }, b: { x: 100, y: 220 }, w: 36 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: person, prev: null, motionPx: 0, ppm: 400 });
    expect(edgeError(alpha, W, H, [85, 115])).toBeLessThanOrEqual(1.5);
  });

  it('jeans touching the hand are not pasted, even inside the hand capsule core', () => {
    // Regression (sample video t=10.3): the generous hand capsule's core
    // covered the jeans beside the fingers, so jeans were learned as "arm"
    // and pasted onto the bag. Arm colours come from the upper/fore arm core;
    // the band around every capsule counts as surround.
    const WALL = [200, 200, 205];
    const rgba = stripeImage(W, H, 85, 115, WALL, SKIN);
    for (let y = 120; y < H; y++) for (let x = 115; x < 135; x++) rgba.set([...BLACK, 255], (y * W + x) * 4);
    const capsules = [
      { part: 'fore', a: { x: 100, y: -20 }, b: { x: 100, y: 120 }, w: 36 },
      { part: 'hand', a: { x: 100, y: 120 }, b: { x: 112, y: 220 }, w: 48 },
    ];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    for (let y = 140; y < 190; y++) for (let x = 119; x < 135; x++) expect(alpha[y * W + x]).toBeLessThan(0.5);
    for (let y = 140; y < 190; y++) for (let x = 90; x < 110; x++) expect(alpha[y * W + x]).toBeGreaterThan(0.5);
  });

  it('bare skin beside the arm (midriff) is not pasted across the capsule band', () => {
    // Regression (sample video t=20): arm and bare belly have the same colour;
    // colour "confidently" said arm over the whole band, pasting belly onto the
    // bag. Colour and position combine (Bayes): far from the capsule a pixel
    // needs strongly arm-like colour.
    const WALL = [200, 200, 205];
    const rgba = stripeImage(W, H, 85, 200, WALL, SKIN); // arm 85..115, belly 115..200
    for (let y = 0; y < H; y++) for (let x = 0; x < 40; x++) rgba.set([...BLACK, 255], (y * W + x) * 4); // black top / jeans in the surround
    // Capsule of anatomical width (36 px for a 30 px arm). A generous one
    // (the old 11 cm forearm) puts the belly in the core: see arms.test.js.
    const capsules = [{ part: 'fore', a: { x: 100, y: -20 }, b: { x: 100, y: 220 }, w: 36 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    for (let y = 20; y < 180; y++) for (let x = 125; x < 200; x++) expect(alpha[y * W + x]).toBeLessThan(0.5);
    // the arm's outer edge (against the wall) still follows the colour
    expect(edgeError(alpha, W, H, [85])).toBeLessThanOrEqual(1.5);
  });

  it('a thin finger where the coarse person mask reads only ~0.5 stays opaque', () => {
    // Regression (sample video t=33.3): fingers over the bag were half
    // transparent; the 256 px person mask is ~0.5 on a finger and was
    // multiplied in twice. It only removes clear background now.
    const rgba = stripeImage(W, H, 96, 106, BLACK, SKIN); // a 10 px finger on jeans
    const person = new Float32Array(W * H).fill(0.5);
    const capsules = [{ part: 'hand', a: { x: 101, y: -20 }, b: { x: 101, y: 220 }, w: 16 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: person, prev: null, motionPx: 0, ppm: 400 });
    for (let y = 20; y < 180; y++) expect(alpha[y * W + 101]).toBeGreaterThan(0.9);
  });

  it('a forearm across the torso: the capsule snaps to the clear edge, the skin-on-skin edge follows by width', () => {
    // Regression (sample video t=16.3/35/36.3, crossed arms): the joints sat
    // ~1.5 cm off; the arm's top edge (skin on black top) is clear, its bottom
    // edge (skin on belly) is not; colour gave up and the misplaced capsule
    // decided both edges.
    const rgba = stripeImage(W, H, 85, 200, BLACK, SKIN); // arm 85..115, then belly 115..200 (same skin)
    const capsules = [{ part: 'fore', a: { x: 108, y: -20 }, b: { x: 108, y: 220 }, w: 30 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    expect(edgeError(alpha, W, H, [85])).toBeLessThanOrEqual(1.5);
    // the invisible edge sits within 3 px of the true one (width 30 px known)
    expect(edgeError(alpha, W, H, [115])).toBeLessThanOrEqual(3);
  });

  it('refineCapsules: moves a capsule across onto the image edge, at most 3 cm', () => {
    const w = 200, h = 100, n = w * h;
    const g = new Float32Array(n);
    for (let i = 0; i < n; i++) g[i] = i % w >= 85 && i % w < 115 ? 0.8 : 0.1;
    const [c] = refineCapsules(g, { x: 0, y: 0, w, h }, [{ part: 'fore', a: { x: 108, y: 0 }, b: { x: 108, y: 100 }, w: 30 }], 400);
    expect(c.a.x).toBeCloseTo(100, 0);
    expect(c.b.x).toBeCloseTo(100, 0);
    // nothing to find: stays put
    const [d] = refineCapsules(new Float32Array(n).fill(0.5), { x: 0, y: 0, w, h }, [{ part: 'fore', a: { x: 108, y: 0 }, b: { x: 108, y: 100 }, w: 30 }], 400);
    expect(d.a.x).toBe(108);
  });

  it('crossed arms (surround mostly skin): the dark top beside the arm is still cut away', () => {
    // Regression (sample video t=35): with crossed arms the surround is mostly
    // skin, the colour model was switched off as a whole ("alike"), and the
    // capsule band pasted the black top over the crossbody strap (it looked
    // faded). Colour still decides the colours that are clearly not arm.
    const rgba = stripeImage(W, H, 0, 200, BLACK, SKIN);
    for (let y = 0; y < H; y++) for (let x = 60; x < 85; x++) rgba.set([...BLACK, 255], (y * W + x) * 4); // the top, left of the arm
    const capsules = [{ part: 'fore', a: { x: 100, y: -20 }, b: { x: 100, y: 220 }, w: 30 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    // even a faint paste (alpha 0.1-0.4) is visible as a faded strap
    for (let y = 20; y < 180; y++) for (let x = 62; x < 83; x++) expect(alpha[y * W + x]).toBeLessThan(0.05);
  });

  it('same-colour sleeve: falls back to the capsule', () => {
    const rgba = stripeImage(W, H, 85, 115, SKIN, SKIN);
    const capsules = [{ a: { x: 100, y: -20 }, b: { x: 100, y: 220 }, w: 36 }];
    const alpha = armMatte({ rgba, roi: { x: 0, y: 0, w: W, h: H }, capsules, personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    // inside the capsule core (0.55 x half width = 9.9 px)
    for (let y = 20; y < 180; y++) for (let x = 91; x <= 109; x++) expect(alpha[y * W + x]).toBeGreaterThanOrEqual(0.5);
    // and nothing far outside it is pasted
    for (let y = 20; y < 180; y++) expect(alpha[y * W + 150]).toBeLessThan(0.05);
  });

  it('roi of a bag and capsules is clipped to the frame', () => {
    const frame = { width: 640, height: 480 };
    const roi = matteRoi({ x: 500, y: 300, w: 200, h: 300 }, [{ a: { x: 600, y: 350 }, b: { x: 700, y: 500 }, w: 40 }], frame, 10);
    expect(roi.x).toBeGreaterThanOrEqual(0);
    expect(roi.y).toBeGreaterThanOrEqual(0);
    expect(roi.x + roi.w).toBeLessThanOrEqual(640);
    expect(roi.y + roi.h).toBeLessThanOrEqual(480);
    expect(matteRoi({ x: 0, y: 0, w: 50, h: 50 }, [{ a: { x: 400, y: 400 }, b: { x: 420, y: 420 }, w: 10 }], frame, 5)).toBeNull();
  });

  it('mirrored capsules and bag give the mirrored roi', () => {
    const frame = { width: 640, height: 480 };
    const bag = { x: 100, y: 200, w: 120, h: 150 };
    const caps = [{ a: { x: 130, y: 150 }, b: { x: 170, y: 300 }, w: 30 }];
    const r = matteRoi(bag, caps, frame, 8);
    const fx = (p) => ({ x: 640 - p.x, y: p.y });
    const m = matteRoi({ ...bag, x: 640 - bag.x - bag.w }, caps.map((c) => ({ ...c, a: fx(c.a), b: fx(c.b) })), frame, 8);
    expect(m).toEqual({ ...r, x: 640 - r.x - r.w });
  });
});

describe('matte parts', () => {
  it('capsule prior: 1 in the core, 0 beyond the outer edge', () => {
    const p = capsulePrior({ x: 0, y: 0, w: 100, h: 10 }, [{ a: { x: 50, y: -5 }, b: { x: 50, y: 15 }, w: 40 }]);
    expect(p[5 * 100 + 50]).toBe(1);
    expect(p[5 * 100 + 50 + 9]).toBe(1); // 0.55 * 20 = 11
    expect(p[5 * 100 + 50 + 31]).toBe(0); // 1.5 * 20 = 30
  });

  it('colour posterior: arm colour high, surround low, overlapping colours fall back to the prior', () => {
    const w = 100, h = 10;
    const rgba = stripeImage(w, h, 40, 60, BLACK, SKIN);
    const prior = capsulePrior({ x: 0, y: 0, w, h }, [{ a: { x: 50, y: -5 }, b: { x: 50, y: 15 }, w: 24 }]);
    const post = colorPosterior(rgba, { x: 0, y: 0, w, h }, prior);
    expect(post[5 * w + 45]).toBeGreaterThan(0.9);
    expect(post[5 * w + 80]).toBeLessThan(0.1);
    const same = colorPosterior(stripeImage(w, h, 40, 60, SKIN, SKIN), { x: 0, y: 0, w, h }, prior);
    expect(same).toBe(prior);
  });

  it('guided filter of a constant is that constant', () => {
    const n = 50 * 40;
    const g = new Float32Array(n).map((_, i) => (i % 7) / 7);
    const q = guidedFilter(g, new Float32Array(n).fill(0.3), 50, 40, 3, 1e-3);
    for (const v of q) expect(v).toBeCloseTo(0.3, 4);
  });

  it('guided filter cost does not grow with the radius (box sums, O(pixels))', () => {
    // Absolute time depends on machine load; the property that matters is that
    // a wide radius costs the same as a narrow one.
    const w = 800, h = 800, n = w * h;
    const g = new Float32Array(n).map((_, i) => (i % 13) / 13);
    const p = new Float32Array(n).map((_, i) => (i % 5) / 5);
    const time = (r) => {
      let best = Infinity;
      for (let k = 0; k < 5; k++) {
        const t0 = performance.now();
        guidedFilter(g, p, w, h, r, 1e-3);
        best = Math.min(best, performance.now() - t0);
      }
      return best;
    };
    const t2 = time(2), t32 = time(32);
    expect(t32).toBeLessThan(t2 * 2);
  });

  it('fast guided filter (coefficients at half size) keeps the full-size edge', () => {
    // He & Sun, "Fast Guided Filter": a and b are smooth, so they can be
    // computed at 1/2 size; the output still uses the full-size guide.
    const w = 120, h = 60, n = w * h;
    const g = new Float32Array(n), p = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = i % w;
      g[i] = x < 61 ? 0.1 : 0.85; // real edge at x = 61
      p[i] = Math.min(1, Math.max(0, (70 - x) / 20)); // rough guess, soft and off by 9 px
    }
    const full = guidedFilter(g, p, w, h, 6, 1e-3);
    const fast = guidedFilter(g, p, w, h, 6, 1e-3, 2);
    let worst = 0;
    for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(full[i] - fast[i]));
    expect(worst).toBeLessThan(0.08);
    // the 0.5 crossing stays at the guide's edge
    const row = 30 * w;
    expect(fast[row + 59]).toBeGreaterThan(0.5);
    expect(fast[row + 62]).toBeLessThan(0.5);
  });

  it('fast guided filter costs well under the full one', () => {
    const w = 800, h = 800, n = w * h;
    const g = new Float32Array(n).map((_, i) => (i % 13) / 13);
    const p = new Float32Array(n).map((_, i) => (i % 5) / 5);
    // best of 5 runs each: robust to a busy machine
    const time = (s) => {
      let best = Infinity;
      for (let k = 0; k < 5; k++) {
        const t0 = performance.now();
        guidedFilter(g, p, w, h, 8, 1e-3, s);
        best = Math.min(best, performance.now() - t0);
      }
      return best;
    };
    expect(time(2)).toBeLessThan(time(1) * 0.75);
  });

  it('temporal blend: steady when still, follows a fast move at once', () => {
    const prev = new Float32Array([0, 0, 1, 1]);
    const cur = new Float32Array([1, 1, 0, 0]);
    const fast = temporalBlend(prev, cur, 100, 400);
    fast.forEach((v, i) => expect(v).toBeCloseTo(cur[i], 2));
    // still: a small wobble moves only part of the way
    const still = temporalBlend(new Float32Array([0.5]), new Float32Array([0.56]), 0, 400);
    expect(still[0]).toBeLessThan(0.53);
    expect(still[0]).toBeGreaterThan(0.5);
    expect(temporalBlend(null, cur, 0, 400)).toBe(cur);
  });

  it('temporal blend: a big change (hand arriving, fingers opening) is taken at once, only small wobble is smoothed', () => {
    // Regression (sample video t=33.3): a still hand over the bag stayed
    // half transparent (alpha ~0.4) because 85% of the old matte was kept.
    const out = temporalBlend(new Float32Array([0, 0.5, 1]), new Float32Array([1, 0.55, 0]), 0, 400);
    expect(out[0]).toBeGreaterThan(0.95);
    expect(out[2]).toBeLessThan(0.05);
    expect(out[1]).toBeLessThan(0.52); // small wobble still smoothed
  });

  it('temporal blend: where the previous matte did not cover (NaN), the new value is used', () => {
    const out = temporalBlend(new Float32Array([NaN, 0]), new Float32Array([1, 0.03]), 0, 400);
    expect(out[0]).toBe(1);
    expect(out[1]).toBeCloseTo(0.0045, 4);
  });

  it('shiftPrev moves the previous matte into the new roi, NaN where it has no data', () => {
    const prev = { roi: { x: 10, y: 10, w: 2, h: 2 }, alpha: new Float32Array([0.1, 0.2, 0.3, 0.4]) };
    const out = shiftPrev(prev, { x: 11, y: 10, w: 2, h: 2 });
    expect(out[0]).toBeCloseTo(0.2, 6);
    expect(Number.isNaN(out[1])).toBe(true);
    expect(out[2]).toBeCloseTo(0.4, 6);
    expect(shiftPrev(null, { x: 0, y: 0, w: 1, h: 1 })).toBeNull();
  });

  it('shiftPrev follows the arm: the previous matte moved by the arm motion', () => {
    const prev = { roi: { x: 0, y: 0, w: 4, h: 1 }, alpha: new Float32Array([0, 1, 0, 0]) };
    const out = shiftPrev(prev, { x: 0, y: 0, w: 4, h: 1 }, 2, 0);
    expect(Array.from(out.slice(2))).toEqual([0, 1]);
    expect(Number.isNaN(out[0])).toBe(true);
  });

  it('armMotion: shared shift of the capsule ends, and what is left over (turning)', () => {
    const a = [{ a: { x: 0, y: 0 }, b: { x: 0, y: 100 } }];
    const moved = [{ a: { x: 5, y: 2 }, b: { x: 5, y: 102 } }];
    expect(armMotion(a, moved)).toEqual({ dx: 5, dy: 2, residual: 0 });
    const turned = [{ a: { x: 0, y: 0 }, b: { x: 20, y: 100 } }];
    const m = armMotion(a, turned);
    expect(m.dx).toBe(10);
    expect(m.residual).toBeCloseTo(10, 6);
    expect(armMotion(null, a)).toBeNull();
  });
});

describe('matte over time', () => {
  it('an arm sliding 4 px a frame leaves no ghost (motion-compensated blend)', () => {
    // Regression (sample video t=10.3): blending with the previous matte in
    // frame coordinates left a smeared copy of the arm 3-10 px behind it.
    const roi = { x: 0, y: 0, w: W, h: H };
    let prev = null, prevCaps = null;
    let alpha;
    for (let f = 0; f < 6; f++) {
      const x0 = 70 + 4 * f;
      const rgba = stripeImage(W, H, x0, x0 + 30, BLACK, SKIN);
      const caps = [{ a: { x: x0 + 15, y: -20 }, b: { x: x0 + 15, y: 220 }, w: 36 }];
      const m = armMotion(prevCaps, caps);
      alpha = armMatte({ rgba, roi, capsules: caps, personAlpha: ones(W * H), prev: prev && shiftPrev(prev, roi, m.dx, m.dy), motionPx: m ? m.residual : 0, ppm: 400 });
      prev = { roi, alpha };
      prevCaps = caps;
    }
    expect(edgeError(alpha, W, H, [90, 120])).toBeLessThanOrEqual(1.5);
  });
});

describe('matteGrid', () => {
  it('matte at half size: integer grid covering the roi, capsules and scale halved', () => {
    // Cost: reading the ROI back from the GPU (5 ms) and the matte JS (6 ms)
    // scale with pixels; the laptop budget is 4 ms. The camera pixels are still
    // pasted at full size, only the alpha is computed at half size.
    const g = matteGrid({ x: 101, y: 51, w: 99, h: 40 }, [{ part: 'fore', a: { x: 110, y: 60 }, b: { x: 150, y: 80 }, w: 30 }], 400, 0.5, { width: 640, height: 480 });
    expect(g.small).toEqual({ x: 50, y: 25, w: 50, h: 21 });
    expect(g.full).toEqual({ x: 100, y: 50, w: 100, h: 42 }); // covers the roi, on the grid
    expect(g.caps[0]).toEqual({ part: 'fore', a: { x: 55, y: 30 }, b: { x: 75, y: 40 }, w: 15 });
    expect(g.ppm).toBe(200);
  });

  it('stays inside the frame', () => {
    const g = matteRoiEdge();
    expect(g.full.x + g.full.w).toBeLessThanOrEqual(639);
  });
});

function matteRoiEdge() {
  return matteGrid({ x: 600, y: 0, w: 39, h: 10 }, [], 400, 0.5, { width: 639, height: 480 });
}


describe('scratch buffers', () => {
  it('a matte does not depend on the mattes computed before it (bigger ROI in between)', () => {
    // Intermediate buffers are reused between frames and arms (phones: no
    // MBs of garbage per frame); stale contents must never leak in.
    const one = () => armMatte({ rgba: stripeImage(W, H, 85, 115, BLACK, SKIN), roi: { x: 0, y: 0, w: W, h: H }, capsules: [{ a: { x: 104, y: -20 }, b: { x: 104, y: 220 }, w: 36 }], personAlpha: ones(W * H), prev: null, motionPx: 0, ppm: 400 });
    const a = one();
    const BW = 260, BH = 230;
    const big = armMatte({ rgba: stripeImage(BW, BH, 40, 200, SKIN, BLACK), roi: { x: 0, y: 0, w: BW, h: BH }, capsules: [{ a: { x: 120, y: -20 }, b: { x: 120, y: 250 }, w: 120 }], personAlpha: ones(BW * BH), prev: null, motionPx: 0, ppm: 900 });
    const b = one();
    expect(Array.from(b)).toEqual(Array.from(a));
    expect(a).not.toBe(b); // results are the caller's own (kept as the previous matte)
    expect(big.length).toBe(BW * BH);
  });
});

describe('matte cost on phones', () => {
  it('the matte grid has at most MATTE_BUDGET pixels, whatever the ROI size', () => {
    // Regression (user's iPhone test, person close to the camera): the matte ran
    // on every ROI pixel (720x1280 camera, ROI ~100k px per arm) and the app
    // dropped to 7 fps. Cost must not grow with how close the person stands.
    for (const roi of [{ w: 120, h: 100 }, { w: 300, h: 420 }, { w: 640, h: 900 }]) {
      const s = matteScaleFor(roi);
      expect(s).toBeGreaterThan(0);
      expect(s).toBeLessThanOrEqual(1);
      expect(Math.ceil(roi.w * s) * Math.ceil(roi.h * s)).toBeLessThanOrEqual(MATTE_BUDGET * 1.05);
    }
    expect(matteScaleFor({ w: 120, h: 100 })).toBe(1); // small ROIs keep full resolution
    expect(matteScaleFor({ w: 300, h: 420 }, 0.5)).toBeLessThanOrEqual(0.5); // a cap (?matte=half) still applies
  });

});

describe('adaptBudget (the matte gets coarser only when the matte itself is slow)', () => {
  // Was driven by total frame time with a 22 fps target. On the user's iPhone
  // (2026-12-01 20:36 clip) pose detection alone takes 35-40 ms (14-16 fps), so
  // the budget sat at its 6000 px floor for good: a coarse, jagged arm outline,
  // while the matte cost ~3 ms and shrinking it bought no fps. Now it follows
  // the matte's own cost (GPU read + JS, ms per camera frame).
  it("the user's phone: slow detection, cheap matte -> full resolution", () => {
    let b = Infinity;
    for (let i = 0; i < 100; i++) b = adaptBudget(b, 3, 100000);
    expect(b).toBe(Infinity);
    b = 6000;
    for (let i = 0; i < 100; i++) b = adaptBudget(b, 3, 100000);
    expect(b).toBe(Infinity);
  });

  it('an expensive matte shrinks within a second or two, never under MATTE_BUDGET', () => {
    let b = Infinity;
    const seen = [];
    for (let i = 0; i < 12; i++) seen.push((b = adaptBudget(b, 25, 100000)));
    expect(seen[0]).toBeLessThan(100000);
    for (let i = 0; i < 50; i++) b = adaptBudget(b, 25, 100000);
    expect(b).toBe(MATTE_BUDGET);
  });

  it('holds between the thresholds (no hunting)', () => {
    expect(adaptBudget(40000, 8, 100000)).toBe(40000);
  });
});

describe('sharpAlpha (the arm outline shown at full resolution, ~1 px wide)', () => {
  // User (iPhone, 2026-12-01): "the arm drawn over the bag is blurry, its outline
  // is blurry". The matte is computed on a grid (coarser on a slow phone:
  // adaptBudget) and was scaled up by the GPU (bilinear): a ramp of several
  // grid cells became 5-20 screen pixels. sharpAlpha upsamples to the frame
  // grid and turns the 0.5 contour into a 1 px anti-aliased edge.
  const disk = (w, h, cx, cy, r, ramp) => {
    const a = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const d = r - Math.hypot(x + 0.5 - cx, y + 0.5 - cy); // >0 inside
        a[y * w + x] = Math.min(1, Math.max(0, 0.5 + d / ramp));
      }
    return a;
  };
  const stats = ({ a, box }) => {
    let ramp = 0, edge = 0, inside = 0;
    const at = (x, y) => a[y * box.w + x] / 255;
    for (let y = 0; y < box.h - 1; y++)
      for (let x = 0; x < box.w - 1; x++) {
        const v = at(x, y);
        if (v > 0.05 && v < 0.95) ramp++;
        if (v >= 0.5) inside++;
        if ((v >= 0.5) !== (at(x + 1, y) >= 0.5) || (v >= 0.5) !== (at(x, y + 1) >= 0.5)) edge++;
      }
    return { width: ramp / edge, inside };
  };
  for (const [label, s, rampCells] of [['coarse grid (slow phone)', 0.25, 3], ['half grid', 0.5, 4], ['full grid, soft guided-filter ramp', 1, 6]]) {
    it(`${label}: edge <= 1.5 px, same 0.5 contour`, () => {
      // a 60 px (frame) radius disk centred at (200, 150) in the frame
      const small = { x: Math.floor(120 * s), y: Math.floor(70 * s), w: Math.ceil(160 * s), h: Math.ceil(160 * s) };
      const alpha = disk(small.w, small.h, 200 * s - small.x, 150 * s - small.y, 60 * s, rampCells);
      const out = sharpAlpha(alpha, small, s, { width: 640, height: 480 });
      const st = stats(out);
      expect(st.width).toBeLessThanOrEqual(1.5);
      expect(Math.abs(st.inside / (Math.PI * 60 * 60) - 1)).toBeLessThan(0.04);
      // the box covers the grid's area in frame pixels
      expect(out.box.x).toBeLessThanOrEqual(120);
      expect(out.box.x + out.box.w).toBeGreaterThanOrEqual(280);
    });
  }
  it('no see-through arm: flat confident values become fully opaque / fully clear', () => {
    const small = { x: 0, y: 0, w: 8, h: 8 };
    const hi = sharpAlpha(new Float32Array(64).fill(0.8), small, 0.5, { width: 640, height: 480 });
    const lo = sharpAlpha(new Float32Array(64).fill(0.2), small, 0.5, { width: 640, height: 480 });
    expect(Math.min(...hi.a)).toBe(255);
    expect(Math.max(...lo.a)).toBe(0);
  });
  it('clipped to the frame', () => {
    const out = sharpAlpha(new Float32Array(20 * 10).fill(1), { x: 150, y: 0, w: 20, h: 10 }, 0.25, { width: 640, height: 480 });
    expect(out.box.x + out.box.w).toBeLessThanOrEqual(640);
    expect(out.a.length).toBe(out.box.w * out.box.h);
  });
});

describe('sharpAlpha contour smoothing (user: "nét chưa mượt": a wavy arm outline)', () => {
  // With a 1 px edge every few-pixel wiggle of the matte's contour shows (iPhone
  // clip 20:55: the forearm's lower edge over the bag was wavy). smoothPx blurs
  // the grid matte a little before the edge is made: short wiggles go, shapes
  // wider than ~10 px (a finger) stay.
  const frame = { width: 640, height: 480 };
  const bumpy = (w, h, cx, cy, r, amp, n) => {
    const a = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const dx = x + 0.5 - cx, dy = y + 0.5 - cy;
        const d = r + amp * Math.sin(n * Math.atan2(dy, dx)) - Math.hypot(dx, dy);
        a[y * w + x] = Math.min(1, Math.max(0, 0.5 + d / 2));
      }
    return a;
  };
  // spread of the 0.5 contour's distance from the centre
  const roughness = ({ a, box }, cx, cy) => {
    const rs = [];
    for (let y = 1; y < box.h - 1; y++)
      for (let x = 1; x < box.w - 1; x++) {
        const v = a[y * box.w + x] >= 128;
        if (v !== a[y * box.w + x + 1] >= 128 || v !== a[(y + 1) * box.w + x] >= 128) rs.push(Math.hypot(box.x + x + 0.5 - cx, box.y + y + 0.5 - cy));
      }
    const m = rs.reduce((p, q) => p + q, 0) / rs.length;
    return Math.sqrt(rs.reduce((p, q) => p + (q - m) ** 2, 0) / rs.length);
  };
  const small = { x: 120, y: 70, w: 160, h: 160 };
  it('short wiggles (8 px) shrink by half or more', () => {
    const alpha = bumpy(160, 160, 80, 80, 60, 2.5, 47); // ~8 px between bumps, +-2.5 px
    const raw = roughness(sharpAlpha(alpha, small, 1, frame), 200, 150);
    const smooth = roughness(sharpAlpha(alpha, small, 1, frame, 2), 200, 150);
    expect(smooth).toBeLessThan(raw * 0.5);
  });
  it('a finger-wide strip (10 px) keeps its width within 1.5 px', () => {
    const a = new Float32Array(160 * 160);
    for (let y = 0; y < 160; y++) for (let x = 0; x < 160; x++) a[y * 160 + x] = x >= 75 && x < 85 ? 1 : 0;
    const out = sharpAlpha(a, small, 1, frame, 2);
    let n = 0;
    const y = 80;
    for (let x = 0; x < out.box.w; x++) n += out.a[y * out.box.w + x] / 255;
    expect(Math.abs(n - 10)).toBeLessThan(1.5);
  });
});

describe('armMatte with a body-part arm mask (BodyPix)', () => {
  // User (iPhone clip 21:18, t=5-7 s, turned ~30°): the arm joints sat beside
  // the arm, the capsule's core was on the background, the matte learned the
  // background's colour as "arm": it pasted the pink curtain onto the bag and
  // left the real arm under it. A part mask says where the arm is from the
  // image itself; the colour model then learns from it, not from the joints.
  const PINK = [235, 160, 180];
  const arm = (x0, x1) => {
    const a = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = x0; x < x1; x++) a[y * W + x] = 1;
    return a;
  };
  const roi = { x: 0, y: 0, w: W, h: H };
  const capsules = [{ part: 'fore', a: { x: 126, y: -20 }, b: { x: 126, y: 220 }, w: 36 }]; // core on the background
  const rgba = stripeImage(W, H, 85, 115, PINK, SKIN);

  it('without it the background is pasted (the bug)', () => {
    const alpha = armMatte({ rgba, roi, capsules, personAlpha: ones(W * H), ppm: 150 });
    expect(edgeError(alpha, W, H, [115])).toBeGreaterThan(4);
  });

  it('with it the edge is the real arm edge', () => {
    const alpha = armMatte({ rgba, roi, capsules, personAlpha: ones(W * H), ppm: 150, parts: arm(85, 115) });
    expect(edgeError(alpha, W, H, [115])).toBeLessThanOrEqual(1.5);
    // nothing of the background beyond the arm
    let pasted = 0;
    for (let y = 0; y < H; y++) for (let x = 118; x < W; x++) pasted += alpha[y * W + x] > 0.5 ? 1 : 0;
    expect(pasted).toBe(0);
  });

  it('a part mask a few px off (it comes a frame late) is pulled to the image edge', () => {
    const alpha = armMatte({ rgba, roi, capsules, personAlpha: ones(W * H), ppm: 150, parts: arm(90, 121) });
    expect(edgeError(alpha, W, H, [115])).toBeLessThanOrEqual(2);
  });
});
