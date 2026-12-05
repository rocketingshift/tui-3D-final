// Arm matte: an alpha for one arm, inside the bag's region, whose edge follows
// the real arm in the camera image.
//
// MediaPipe's person mask is ~256 px and covers the whole person, so it cannot
// tell an arm from the torso behind it, and its edge is blurry when scaled up.
// Here, per arm and only around the bag:
//   1. capsule prior: where the tracked joints say the arm is (rough, the joints
//      are off by a few cm);
//   2. colour model: arm colours (sampled in the capsule's core) against the
//      surround (sampled just outside it). Where the colours are clearly told
//      apart they decide; where not (a sleeve the same colour as the top), the
//      capsule decides;
//   3. person mask, to drop background;
//   4. guided filter with the camera image as guide: the edge snaps to the
//      real edge in the picture (He et al., "Guided Image Filtering");
//   5. temporal smoothing: steady when still, follows fast moves at once
//      (like Wanna's SmoothSegmentationStep).
// Everything works on the ROI only (bag ∩ arm), on plain typed arrays.

const BINS = 16; // per colour channel
const SHIFT = 4; // 256 / 16
const SAME_COLOUR_BC = 0.97; // arm and surround histograms (nearly) the same: colour cannot help at all. Ambiguous colours are handled per pixel (CONFIDENT); a lower cut (0.8) switched colour off for crossed arms (surround mostly skin) and pasted the dark top.
const GF_SUB = 2; // guided filter coefficients at 1/2 size (Fast Guided Filter)
const CONFIDENT = 0.25; // posterior this far from 0.5 counts as decided by colour

const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
// The person mask (~256 px, scaled up) only removes clear background: on a
// thin finger it reads ~0.5, and multiplying by it made fingers half transparent.
const personGate = (m) => clamp01((m - 0.05) / 0.25);

/**
 * Region to matte: bag box ∩ the arms' capsules, grown by `pad` px, clipped to the frame.
 * @param bagBox  {x, y, w, h} in frame pixels
 * @param capsules [{a, b, w}] in frame pixels (w = full width)
 * @returns {x, y, w, h} (integers) or null when they do not meet
 */
export function matteRoi(bagBox, capsules, frame, pad = 0) {
  if (!bagBox || !capsules?.length) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const c of capsules) {
    const r = c.w / 2;
    x0 = Math.min(x0, c.a.x - r, c.b.x - r);
    y0 = Math.min(y0, c.a.y - r, c.b.y - r);
    x1 = Math.max(x1, c.a.x + r, c.b.x + r);
    y1 = Math.max(y1, c.a.y + r, c.b.y + r);
  }
  x0 = Math.max(x0, bagBox.x);
  y0 = Math.max(y0, bagBox.y);
  x1 = Math.min(x1, bagBox.x + bagBox.w);
  y1 = Math.min(y1, bagBox.y + bagBox.h);
  if (!(x1 > x0 && y1 > y0)) return null;
  x0 = Math.max(0, Math.floor(x0 - pad));
  y0 = Math.max(0, Math.floor(y0 - pad));
  x1 = Math.min(frame.width, Math.ceil(x1 + pad));
  y1 = Math.min(frame.height, Math.ceil(y1 + pad));
  if (!(x1 > x0 && y1 > y0)) return null;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/**
 * Where the joints say the arm is: 1 within core x half width of a capsule's
 * centre line, 0 beyond outer x half width, smooth in between.
 */
export function capsulePrior(roi, capsules, { core = 0.55, outer = 1.5 } = {}) {
  const out = new Float32Array(roi.w * roi.h);
  for (const c of capsules) {
    const hw = c.w / 2;
    const rIn = core * hw, rOut = outer * hw;
    // Only the capsule's bounding box can be touched.
    const bx0 = Math.max(0, Math.floor(Math.min(c.a.x, c.b.x) - rOut - roi.x));
    const by0 = Math.max(0, Math.floor(Math.min(c.a.y, c.b.y) - rOut - roi.y));
    const bx1 = Math.min(roi.w, Math.ceil(Math.max(c.a.x, c.b.x) + rOut - roi.x));
    const by1 = Math.min(roi.h, Math.ceil(Math.max(c.a.y, c.b.y) + rOut - roi.y));
    const ax = c.a.x, ay = c.a.y, dx = c.b.x - ax, dy = c.b.y - ay;
    const l2 = dx * dx + dy * dy || 1e-9;
    const in2 = rIn * rIn, out2 = rOut * rOut;
    for (let y = by0; y < by1; y++) {
      const py = roi.y + y + 0.5 - ay;
      for (let x = bx0; x < bx1; x++) {
        const i = y * roi.w + x;
        if (out[i] === 1) continue;
        const px = roi.x + x + 0.5 - ax;
        let t = (px * dx + py * dy) / l2;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const ex = px - t * dx, ey = py - t * dy;
        const d2 = ex * ex + ey * ey;
        if (d2 >= out2) continue;
        let v = 1;
        if (d2 > in2) {
          const k = (rOut - Math.sqrt(d2)) / (rOut - rIn);
          v = k * k * (3 - 2 * k);
        }
        if (v > out[i]) out[i] = v;
      }
    }
  }
  return out;
}

/**
 * Probability that each pixel has the arm's colour rather than the
 * surround's. Arm samples: fgPrior > 0.9; surround samples: prior < 0.9,
 * weighted by 1 - prior (the band around the capsules counts too).
 * Returns `prior` itself when the two look alike (or too few samples).
 * @param rgba  RGBA bytes of the ROI (roi.w * roi.h * 4)
 */
export function colorPosterior(rgba, roi, prior, fgPrior = prior) {
  const n = roi.w * roi.h;
  const nb = BINS * BINS * BINS;
  const hf = scratch('hf', nb, Float32Array, true), hb = scratch('hb', nb, Float32Array, true);
  const bin = scratch('bin', n, Uint16Array);
  let nf = 0, nbg = 0;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const k = ((rgba[o] >> SHIFT) * BINS + (rgba[o + 1] >> SHIFT)) * BINS + (rgba[o + 2] >> SHIFT);
    bin[i] = k;
    if (fgPrior[i] > 0.9) {
      hf[k]++;
      nf++;
    } else if (prior[i] < 0.9) {
      // surround: outside every capsule, and the band around them (weighted)
      const wgt = 1 - prior[i];
      hb[k] += wgt;
      nbg += wgt;
    }
  }
  if (nf < 20 || nbg < 20) return prior;
  let bc = 0;
  for (let k = 0; k < nb; k++) if (hf[k] && hb[k]) bc += Math.sqrt((hf[k] / nf) * (hb[k] / nbg));
  if (bc > SAME_COLOUR_BC) return prior;
  const ef = 0.1 / nb, eb = 0.1 / nb; // a little probability for unseen colours
  const post = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const pf = hf[bin[i]] / nf + ef;
    const pb = hb[bin[i]] / nbg + eb;
    post[i] = pf / (pf + pb);
  }
  return post;
}

// Scratch buffers that only grow, reused between frames and arms: a phone
// would otherwise collect MBs of short-lived typed arrays per frame. Only
// intermediates live here; every array a function returns is the caller's own.
const SCRATCH = {};
function scratch(name, n, T = Float32Array, zero = false) {
  let buf = SCRATCH[name];
  if (!buf || buf.length < n || !(buf instanceof T)) buf = SCRATCH[name] = new T(Math.max(n, buf && buf instanceof T ? Math.ceil(buf.length * 1.25) : 0));
  const v = buf.subarray(0, n);
  if (zero) v.fill(0);
  return v;
}

/** Box mean with radius r (window clipped at the borders), O(w*h). */
function boxMean(src, w, h, r, tmp, out) {
  // horizontal running sums
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let s = 0;
    for (let x = 0; x < Math.min(r, w); x++) s += src[row + x];
    for (let x = 0; x < w; x++) {
      if (x + r < w) s += src[row + x + r];
      if (x - r - 1 >= 0) s -= src[row + x - r - 1];
      const cnt = (x + r < w ? x + r : w - 1) - (x - r > 0 ? x - r : 0) + 1;
      tmp[row + x] = s / cnt;
    }
  }
  // vertical running sums, row by row (cache friendly): one running sum per column
  const col = scratch('col', w, Float64Array, true);
  for (let y = 0; y < Math.min(r, h); y++) for (let x = 0, o = y * w; x < w; x++) col[x] += tmp[o + x];
  for (let y = 0; y < h; y++) {
    if (y + r < h) for (let x = 0, o = (y + r) * w; x < w; x++) col[x] += tmp[o + x];
    if (y - r - 1 >= 0) for (let x = 0, o = (y - r - 1) * w; x < w; x++) col[x] -= tmp[o + x];
    const inv = 1 / (Math.min(h - 1, y + r) - Math.max(0, y - r) + 1);
    for (let x = 0, o = y * w; x < w; x++) out[o + x] = col[x] * inv;
  }
  return out;
}

/** Mean of each s x s block (edge blocks may be partial). */
function downsample(src, w, h, s, name) {
  const ws = Math.ceil(w / s), hs = Math.ceil(h / s);
  const out = scratch(name, ws * hs);
  for (let Y = 0; Y < hs; Y++) {
    const ya = Y * s, yb = Math.min(h, ya + s);
    for (let X = 0; X < ws; X++) {
      const xa = X * s, xb = Math.min(w, xa + s);
      let sum = 0;
      for (let y = ya; y < yb; y++) for (let x = xa, o = y * w; x < xb; x++) sum += src[o + x];
      out[Y * ws + X] = sum / ((yb - ya) * (xb - xa));
    }
  }
  return out;
}

/** Bilinear lookup tables from full-size pixels to a 1/s grid of size n. */
function bilinearTable(full, n, s, name) {
  const i0 = scratch(name + '0', full, Int32Array), i1 = scratch(name + '1', full, Int32Array), t = scratch(name + 't', full);
  for (let x = 0; x < full; x++) {
    let f = (x + 0.5) / s - 0.5;
    f = f < 0 ? 0 : f > n - 1 ? n - 1 : f;
    i0[x] = f | 0;
    i1[x] = Math.min(n - 1, i0[x] + 1);
    t[x] = f - i0[x];
  }
  return { i0, i1, t };
}

/** Guided filter coefficients (mean a, mean b) at the given size. */
function gfCoefficients(guide, p, w, h, r, eps) {
  const n = w * h;
  const tmp = scratch('gfTmp', n);
  const ii = scratch('gfII', n), ip = scratch('gfIP', n);
  for (let i = 0; i < n; i++) {
    ii[i] = guide[i] * guide[i];
    ip[i] = guide[i] * p[i];
  }
  const mI = boxMean(guide, w, h, r, tmp, scratch('gfMI', n));
  const mP = boxMean(p, w, h, r, tmp, scratch('gfMP', n));
  const mII = boxMean(ii, w, h, r, tmp, ii);
  const mIP = boxMean(ip, w, h, r, tmp, ip);
  const a = mII; // reuse buffers
  const b = mIP;
  for (let i = 0; i < n; i++) {
    const varI = mII[i] - mI[i] * mI[i];
    const cov = mIP[i] - mI[i] * mP[i];
    const ai = cov / (varI + eps);
    a[i] = ai;
    b[i] = mP[i] - ai * mI[i];
  }
  return { mA: boxMean(a, w, h, r, tmp, mI), mB: boxMean(b, w, h, r, tmp, mP) };
}

/**
 * Guided filter (grey guide): smooths p while keeping the guide's edges.
 * @param guide Float32Array 0..1, p Float32Array, r radius px, eps regulariser
 * @param s     subsampling for the coefficients (Fast Guided Filter, He & Sun
 *              2015): a and b are smooth, so they are computed at 1/s size; the
 *              output still uses the full-size guide, so edges stay sharp.
 */
export function guidedFilter(guide, p, w, h, r, eps, s = 1) {
  const n = w * h;
  const q = new Float32Array(n);
  if (s <= 1) {
    const { mA, mB } = gfCoefficients(guide, p, w, h, r, eps);
    for (let i = 0; i < n; i++) q[i] = mA[i] * guide[i] + mB[i];
    return q;
  }
  const ws = Math.ceil(w / s), hs = Math.ceil(h / s);
  const { mA, mB } = gfCoefficients(downsample(guide, w, h, s, 'dsGuide'), downsample(p, w, h, s, 'dsP'), ws, hs, Math.max(1, Math.round(r / s)), eps);
  // q = A * guide + B, with A and B bilinearly upsampled on the fly
  const X = bilinearTable(w, ws, s, 'blX'), Y = bilinearTable(h, hs, s, 'blY');
  for (let y = 0; y < h; y++) {
    const r0 = Y.i0[y] * ws, r1 = Y.i1[y] * ws, ty = Y.t[y];
    for (let x = 0; x < w; x++) {
      const a0 = X.i0[x], a1 = X.i1[x], tx = X.t[x];
      const A0 = mA[r0 + a0] + (mA[r0 + a1] - mA[r0 + a0]) * tx;
      const A1 = mA[r1 + a0] + (mA[r1 + a1] - mA[r1 + a0]) * tx;
      const B0 = mB[r0 + a0] + (mB[r0 + a1] - mB[r0 + a0]) * tx;
      const B1 = mB[r1 + a0] + (mB[r1 + a1] - mB[r1 + a0]) * tx;
      const i = y * w + x;
      q[i] = (A0 + (A1 - A0) * ty) * guide[i] + B0 + (B1 - B0) * ty;
    }
  }
  return q;
}

/**
 * Blend with the previous matte, against flicker only: k = 0.15 when still,
 * 1 when moving fast (2 cm per frame or more), and per pixel a change of 0.3
 * or more is taken at once (a hand arriving, fingers opening: a sticky blend
 * left a still hand half transparent).
 */
export function temporalBlend(prev, cur, motionPx, ppm) {
  if (!prev || prev.length !== cur.length) return cur;
  const k = Math.min(1, Math.max(0.15, (motionPx / (0.02 * ppm)) * 0.7));
  const out = new Float32Array(cur.length);
  for (let i = 0; i < cur.length; i++) {
    const pv = prev[i];
    if (pv !== pv) {
      out[i] = cur[i]; // NaN: no previous value here
      continue;
    }
    const d = cur[i] - pv;
    const ki = Math.max(k, Math.min(1, Math.abs(d) / 0.3));
    out[i] = pv + d * ki;
  }
  return out;
}

/**
 * The previous matte ({roi, alpha}) moved into a new ROI and shifted by the
 * arm's motion (dx, dy px): the same arm pixels line up. NaN where the
 * previous matte has no data. Null without a previous matte.
 */
export function shiftPrev(prev, roi, dx = 0, dy = 0) {
  if (!prev) return null;
  const out = new Float32Array(roi.w * roi.h).fill(NaN);
  const p = prev.roi;
  const sx = Math.round(dx), sy = Math.round(dy);
  // new pixel (X, Y) <- old pixel (X - sx, Y - sy)
  const x0 = Math.max(roi.x, p.x + sx), x1 = Math.min(roi.x + roi.w, p.x + p.w + sx);
  const y0 = Math.max(roi.y, p.y + sy), y1 = Math.min(roi.y + roi.h, p.y + p.h + sy);
  for (let y = y0; y < y1; y++)
    for (let x = x0; x < x1; x++) out[(y - roi.y) * roi.w + (x - roi.x)] = prev.alpha[(y - sy - p.y) * p.w + (x - sx - p.x)];
  return out;
}

/**
 * How an arm moved between frames, from its capsules' end points: the shared
 * shift (dx, dy) and the largest end-point motion left after it (residual, px:
 * turning or bending, which a shift cannot follow). Null when not comparable.
 */
export function armMotion(prevCaps, caps) {
  if (!prevCaps || !caps || prevCaps.length !== caps.length || !caps.length) return null;
  const d = [];
  for (let k = 0; k < caps.length; k++)
    for (const e of ['a', 'b']) d.push([caps[k][e].x - prevCaps[k][e].x, caps[k][e].y - prevCaps[k][e].y]);
  const dx = d.reduce((s, v) => s + v[0], 0) / d.length;
  const dy = d.reduce((s, v) => s + v[1], 0) / d.length;
  const residual = Math.max(...d.map(([x, y]) => Math.hypot(x - dx, y - dy)));
  return { dx, dy, residual };
}

const REFINE_M = 0.03; // how far (m) a limb capsule may move across to meet the image edges
const REFINE_SAMPLES = 24;

/** Bilinear grey value at ROI pixel coordinates (x, y), or NaN outside. */
function sampleAt(g, w, h, x, y) {
  const fx = x - 0.5, fy = y - 0.5;
  if (fx < 0 || fy < 0 || fx > w - 1 || fy > h - 1) return NaN;
  const x0 = fx | 0, y0 = fy | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const top = g[y0 * w + x0] + (g[y0 * w + x1] - g[y0 * w + x0]) * tx;
  const bot = g[y1 * w + x0] + (g[y1 * w + x1] - g[y1 * w + x0]) * tx;
  return top + (bot - top) * ty;
}

/**
 * Move each upper-arm / forearm capsule sideways (up to REFINE_M) so its two
 * outlines sit on image edges (grey-level steps across the limb). The limb's
 * width is known, so one clear edge (skin on a dark top) also places the
 * other, invisible one (skin on bare skin). Hands are left alone (fingers).
 * A capsule with no clearly better place stays where the joints put it.
 * @param guide grey image of the ROI (0..1); capsules in frame pixels
 */
export function refineCapsules(guide, roi, capsules, ppm) {
  const R = Math.max(1, Math.round(REFINE_M * ppm));
  return capsules.map((c) => {
    if (c.part !== 'upper' && c.part !== 'fore') return c;
    const dx = c.b.x - c.a.x, dy = c.b.y - c.a.y;
    const len = Math.hypot(dx, dy);
    if (len < 4) return c;
    const nx = -dy / len, ny = dx / len;
    const half = c.w / 2;
    const ax = c.a.x - roi.x, ay = c.a.y - roi.y;
    // edge strength across the limb at offset d (px) along the normal
    const score = (d) => {
      let sum = 0, cnt = 0;
      for (let k = 0; k < REFINE_SAMPLES; k++) {
        const t = 0.1 + (0.8 * k) / (REFINE_SAMPLES - 1);
        const px = ax + dx * t, py = ay + dy * t;
        for (const side of [-1, 1]) {
          const ex = px + nx * (d + side * half), ey = py + ny * (d + side * half);
          const g1 = sampleAt(guide, roi.w, roi.h, ex + nx * 0.75, ey + ny * 0.75);
          const g0 = sampleAt(guide, roi.w, roi.h, ex - nx * 0.75, ey - ny * 0.75);
          if (g1 === g1 && g0 === g0) {
            sum += Math.abs(g1 - g0);
            cnt++;
          }
        }
      }
      return cnt ? sum / cnt : 0;
    };
    const s0 = score(0);
    let best = 0, bestS = s0;
    for (let d = -R; d <= R; d++) {
      if (!d) continue;
      // prefer the tracked place: a far move must be clearly better
      const sd = score(d) * (1 - (0.25 * Math.abs(d)) / R);
      if (sd > bestS) {
        bestS = sd;
        best = d;
      }
    }
    if (!best || bestS < 0.04 || bestS < s0 * 1.15) return c;
    // sub-pixel: parabola through the scores around the best step
    const sm = score(best - 1), sc = score(best), sp = score(best + 1);
    const den = sm - 2 * sc + sp;
    const off = den < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (sm - sp)) / den)) : 0;
    const m = best + off;
    return { ...c, a: { x: c.a.x + nx * m, y: c.a.y + ny * m }, b: { x: c.b.x + nx * m, y: c.b.y + ny * m } };
  });
}

/**
 * Most pixels a matte is computed on (per arm). The cost is per pixel; a person
 * close to a phone made ROIs of ~100k px and the app ran at 7 fps. Above the
 * budget the matte is computed on a coarser grid and scaled up by the GPU.
 */
export const MATTE_BUDGET = 24000;

/** Grid scale for a ROI: 1 when it fits the budget, else smaller; never above `cap`. */
export function matteScaleFor(roi, cap = 1, budget = MATTE_BUDGET) {
  let s = Math.min(cap, Math.sqrt(budget / Math.max(1, roi.w * roi.h)));
  // ceil() of the scaled sides can overshoot the budget a little: shrink until it fits
  while (s > 0.05 && Math.ceil(roi.w * s) * Math.ceil(roi.h * s) > budget) s *= 0.98;
  return Math.min(1, s);
}

/**
 * Matte pixel budget that follows the matte's own cost, not the frame rate.
 * It used to follow the frame time (22 fps target): on the user's iPhone pose
 * detection alone takes 35-40 ms, so the budget sat at a 6000 px floor and the
 * arm outline came out coarse and jagged, while the matte cost ~3 ms and a
 * smaller one bought no fps. Now: a matte over ~12 ms per camera frame shrinks
 * it (x0.75, floor MATTE_BUDGET); under ~6 ms it grows (x1.25) back to unlimited
 * (full resolution) once past the ROI size; in between it holds.
 * @param budget  current budget (px), Infinity = full resolution
 * @param matteMs matte cost per camera frame (GPU read + JS, ms), smoothed
 * @param roiPx   current ROI size (px)
 */
export function adaptBudget(budget, matteMs, roiPx = Infinity) {
  const SLOW = 12, FAST = 6;
  if (matteMs > SLOW) return Math.max(MATTE_BUDGET, Math.min(budget, roiPx) * 0.75);
  if (matteMs < FAST && budget !== Infinity) {
    const b = budget * 1.25;
    return b >= roiPx ? Infinity : b;
  }
  return budget;
}

/**
 * The alpha that is shown, at full frame resolution, with a ~1 px edge.
 * The matte is computed on a grid (scale s; coarser on a slow phone) and its
 * ramp is several grid cells wide (guided filter). Scaled up by the GPU that
 * ramp became 5-20 screen pixels: the arm over the bag looked blurred and
 * see-through (user, iPhone). Here the grid alpha is interpolated at each frame
 * pixel and turned into a signed distance to its 0.5 contour (value / slope),
 * so the contour stays where the matte puts it and the edge is one pixel of
 * anti-aliasing. Opaque inside, clear outside.
 * @param alpha  Float32Array matte on the grid (small.w x small.h)
 * @param small  the grid box {x, y, w, h} in grid pixels (matteGrid().small)
 * @param s      grid scale (grid px per frame px)
 * @returns {box: {x, y, w, h} in frame pixels, a: Uint8ClampedArray box.w x box.h}
 */
export function sharpAlpha(alpha, small, s, frame, smoothPx = 0) {
  const sw = small.w, sh = small.h;
  if (smoothPx > 0 && sw > 2 && sh > 2) alpha = binomialBlur(alpha, sw, sh, smoothPx * s);
  const x0 = Math.max(0, Math.floor(small.x / s)), y0 = Math.max(0, Math.floor(small.y / s));
  const x1 = Math.min(frame.width, Math.ceil((small.x + sw) / s)), y1 = Math.min(frame.height, Math.ceil((small.y + sh) / s));
  const box = { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
  const a = new Uint8ClampedArray(box.w * box.h);
  if (!box.w || !box.h || !sw || !sh) return { box, a };
  // frame pixel centre -> grid coordinate (grid pixel centres at integers)
  const table = (n, start, off, size) => {
    const i0 = new Int32Array(n), i1 = new Int32Array(n), t = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const u = Math.min(size - 1, Math.max(0, (start + k + 0.5) * s - off - 0.5));
      i0[k] = Math.floor(u);
      i1[k] = Math.min(size - 1, i0[k] + 1);
      t[k] = u - i0[k];
    }
    return { i0, i1, t };
  };
  const X = table(box.w, x0, small.x, sw), Y = table(box.h, y0, small.y, sh);
  // Runs of frame columns that share a grid cell (the table is monotonic).
  const runs = [];
  for (let x = 0; x < box.w; x++) {
    if (!runs.length || X.i0[x] !== runs[runs.length - 1].c0) runs.push({ c0: X.i0[x], c1: X.i1[x], x0: x, x1: x + 1 });
    else runs[runs.length - 1].x1 = x + 1;
  }
  for (let y = 0; y < box.h; y++) {
    const r0 = Y.i0[y] * sw, r1 = Y.i1[y] * sw, ty = Y.t[y];
    const row = y * box.w;
    for (const run of runs) {
      const c0 = run.c0, c1 = run.c1;
      const p00 = alpha[r0 + c0], p01 = alpha[r0 + c1], p10 = alpha[r1 + c0], p11 = alpha[r1 + c1];
      // Most cells are far inside or outside the arm. The interpolated value
      // stays within the corners and the slope below this bound, so the
      // 1 px edge ramp cannot reach the cell: fill it (~3x less work, the
      // same bytes as computing every pixel).
      const lo = Math.min(p00, p01, p10, p11), hi = Math.max(p00, p01, p10, p11);
      const gMax = Math.max(s * Math.hypot(Math.max(Math.abs(p01 - p00), Math.abs(p11 - p10)), Math.max(Math.abs(p10 - p00), Math.abs(p11 - p01))), 1e-4);
      if ((lo - 0.5) / gMax >= 0.5) {
        a.fill(255, row + run.x0, row + run.x1);
        continue;
      }
      if ((0.5 - hi) / gMax >= 0.5) continue; // already 0
      for (let x = run.x0; x < run.x1; x++) {
        const tx = X.t[x];
        const top = p00 + (p01 - p00) * tx, bot = p10 + (p11 - p10) * tx;
        const v = top + (bot - top) * ty;
        // slope of the interpolated alpha, per frame pixel
        const gu = c1 > c0 ? (p01 - p00) * (1 - ty) + (p11 - p10) * ty : 0;
        const gv = r1 > r0 ? bot - top : 0;
        const g = s * Math.hypot(gu, gv);
        const d = (v - 0.5) / Math.max(g, 1e-4); // frame pixels to the 0.5 contour, >0 inside
        a[row + x] = (0.5 + d) * 255; // clamped: 1 px anti-aliased edge
      }
    }
  }
  return { box, a };
}

/**
 * Gaussian-like blur of a grid (sigma in grid px) by repeated [1 2 1]/4 passes
 * (each adds variance 1/2). Smooths the matte's contour before sharpAlpha.
 */
function binomialBlur(src, w, h, sigma) {
  const passes = Math.round(2 * sigma * sigma);
  if (passes < 1) return src;
  let a = Float32Array.from(src);
  let b = new Float32Array(a.length);
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {
      const r = y * w;
      for (let x = 0; x < w; x++) b[r + x] = (a[r + Math.max(0, x - 1)] + 2 * a[r + x] + a[r + Math.min(w - 1, x + 1)]) / 4;
    }
    for (let y = 0; y < h; y++) {
      const u = Math.max(0, y - 1) * w, r = y * w, d = Math.min(h - 1, y + 1) * w;
      for (let x = 0; x < w; x++) a[r + x] = (b[u + x] + 2 * b[r + x] + b[d + x]) / 4;
    }
  }
  return a;
}

/**
 * The grid the matte is computed on, at scale s (e.g. 0.5): `small` is the
 * integer ROI at that scale covering `roi`; `full` is the same area in frame
 * pixels (clipped to the frame); capsules and ppm are scaled to match.
 */
export function matteGrid(roi, capsules, ppm, s, frame) {
  const x0 = Math.floor(roi.x * s), y0 = Math.floor(roi.y * s);
  const x1 = Math.ceil((roi.x + roi.w) * s), y1 = Math.ceil((roi.y + roi.h) * s);
  const small = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  const fx = x0 / s, fy = y0 / s;
  const full = { x: fx, y: fy, w: Math.min(frame.width, x1 / s) - fx, h: Math.min(frame.height, y1 / s) - fy };
  const sc = (p) => ({ x: p.x * s, y: p.y * s });
  return { small, full, caps: capsules.map((c) => ({ ...c, a: sc(c.a), b: sc(c.b), w: c.w * s })), ppm: ppm * s };
}

/**
 * Arm prior from a body-part arm mask (BodyPix arm parts, 0/1, ROI-sized):
 * box-blurred over ~2.5 cm so a mask a frame late or a few px off still
 * overlaps the arm (the colour model and the guided filter then find the
 * edge in this frame's pixels), and kept inside the arm capsules' reach (1.5x
 * their width) so the other arm or a hand far away is not taken.
 * Measured on the 16 reference frames: edge 7.5 -> 4.5 px, pasted 0.86 -> 0.46 %.
 */
export function partsPrior(parts, roi, capsules, ppm) {
  const { w, h } = roi;
  const rad = Math.max(1, Math.round(0.025 * ppm));
  const tmp = new Float32Array(w * h), blur = new Float32Array(w * h);
  const n = 2 * rad + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let x = -rad; x <= rad; x++) acc += parts[row + Math.min(w - 1, Math.max(0, x))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc / n;
      acc += parts[row + Math.min(w - 1, x + rad + 1)] - parts[row + Math.max(0, x - rad)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -rad; y <= rad; y++) acc += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
    for (let y = 0; y < h; y++) {
      blur[y * w + x] = acc / n;
      acc += tmp[Math.min(h - 1, y + rad + 1) * w + x] - tmp[Math.max(0, y - rad) * w + x];
    }
  }
  const reach = capsulePrior(roi, capsules);
  const out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = reach[i] > 0 ? clamp01((blur[i] - 0.15) / 0.7) : 0;
  return out;
}

/**
 * Matte for one arm inside the ROI.
 * @param rgba        RGBA bytes of the ROI (camera image)
 * @param roi         {x, y, w, h} in frame pixels
 * @param capsules    this arm's capsules [{a, b, w}] in frame pixels
 * @param personAlpha Float32Array (roi-sized) person probability 0..1
 * @param prev        previous matte for this arm (same ROI size) or null
 * @param motionPx    how far the arm moved since the previous frame (px)
 * @param ppm         pixels per metre at body depth
 * @returns Float32Array alpha 0..1 (roi-sized)
 */
export function armMatte({ rgba, roi, capsules: tracked, personAlpha, prev = null, motionPx = 0, ppm, parts = null }) {
  const n = roi.w * roi.h;
  const guide = scratch('guide', n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    guide[i] = (0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]) / 255;
  }
  // The joints are off by 1-3 cm: line the limb capsules up with the image edges first.
  const capsules = refineCapsules(guide, roi, tracked, ppm);
  let prior, fgPrior;
  if (parts) {
    // Body-part arm mask (BodyPix): where the arm is, from the image itself.
    prior = fgPrior = partsPrior(parts, roi, capsules, ppm);
  } else {
    prior = capsulePrior(roi, capsules);
    // Arm colours from the upper arm and forearm only: the hand capsule is wide
    // (the hand turns) and its core often covers clothes beside the fingers.
    const limbs = capsules.filter((c) => c.part !== 'hand' && c.part !== 'grip');
    fgPrior = limbs.length && limbs.length < capsules.length ? capsulePrior(roi, limbs) : prior;
  }
  const post = colorPosterior(rgba, roi, prior, fgPrior); // returns prior itself when colour cannot decide
  const byColour = post !== prior;
  const p = scratch('p', n);
  for (let i = 0; i < n; i++) {
    let v = 0;
    if (prior[i] > 0) {
      v = prior[i];
      if (byColour && Math.abs(post[i] - 0.5) > CONFIDENT) v = post[i] > 0.5 ? 1 : 0;
    }
    p[i] = v * personGate(personAlpha[i]);
  }
  const r = Math.max(2, Math.round(0.012 * ppm));
  const q = guidedFilter(guide, p, roi.w, roi.h, r, 1e-3, GF_SUB);
  for (let i = 0; i < n; i++) q[i] = clamp01(q[i]) * personGate(personAlpha[i]);
  return temporalBlend(prev, q, motionPx, ppm);
}
