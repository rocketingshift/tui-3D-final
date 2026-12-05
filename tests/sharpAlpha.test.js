import { describe, it, expect } from 'vitest';
import { sharpAlpha } from '../src/tryon/armMatte.js';

// The per-pixel version before the cell skip (2026-12-03), smoothPx = 0.
function sharpAlphaRef(alpha, small, s, frame, smoothPx = 0) {
  const sw = small.w, sh = small.h;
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
  for (let y = 0; y < box.h; y++) {
    const r0 = Y.i0[y] * sw, r1 = Y.i1[y] * sw, ty = Y.t[y];
    for (let x = 0; x < box.w; x++) {
      const c0 = X.i0[x], c1 = X.i1[x], tx = X.t[x];
      const p00 = alpha[r0 + c0], p01 = alpha[r0 + c1], p10 = alpha[r1 + c0], p11 = alpha[r1 + c1];
      const top = p00 + (p01 - p00) * tx, bot = p10 + (p11 - p10) * tx;
      const v = top + (bot - top) * ty;
      // slope of the interpolated alpha, per frame pixel
      const gu = c1 > c0 ? (p01 - p00) * (1 - ty) + (p11 - p10) * ty : 0;
      const gv = r1 > r0 ? bot - top : 0;
      const g = s * Math.hypot(gu, gv);
      const d = (v - 0.5) / Math.max(g, 1e-4); // frame pixels to the 0.5 contour, >0 inside
      a[y * box.w + x] = (0.5 + d) * 255; // clamped: 1 px anti-aliased edge
    }
  }
  return { box, a };
}

function grid(w, h, seed) {
  // An arm-like blob: soft disc + capsule, plus a little noise; values 0..1.
  let r = seed;
  const rnd = () => ((r = (r * 1103515245 + 12345) % 2147483648) / 2147483648);
  const a = new Float32Array(w * h);
  const cx = w * (0.3 + 0.4 * rnd()), cy = h * (0.3 + 0.4 * rnd()), rad = Math.min(w, h) * (0.2 + 0.2 * rnd());
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const d = Math.hypot(x - cx, y - cy) - rad;
      const cap = Math.abs(y - (h * 0.2 + x * 0.3)) - 3;
      const v = 1 / (1 + Math.exp(Math.min(d, cap) * (0.5 + rnd())));
      a[y * w + x] = Math.min(1, Math.max(0, v + (rnd() - 0.5) * 0.05));
    }
  return a;
}

describe('sharpAlpha: cells far from the 0.5 contour are filled, not computed', () => {
  it('gives exactly the per-pixel result', () => {
    const frame = { width: 1280, height: 720 };
    for (const [s, w, h, ox, oy, seed] of [[0.5, 60, 40, 100, 50, 1], [0.25, 33, 51, 3, 0, 2], [1, 40, 30, 0, 0, 3], [0.37, 47, 29, 11.3, 7.7, 4], [0.5, 50, 30, 620, 345, 5]]) {
      const alpha = grid(w, h, seed);
      const small = { x: ox, y: oy, w, h };
      const a = sharpAlpha(alpha, small, s, frame);
      const b = sharpAlphaRef(alpha, small, s, frame);
      expect(a.box).toEqual(b.box);
      let diff = 0;
      for (let k = 0; k < a.a.length; k++) if (a.a[k] !== b.a[k]) diff++;
      expect(diff).toBe(0);
    }
  });

  it('flat grids: all solid, all clear, and a plateau at exactly 0.5', () => {
    const frame = { width: 200, height: 200 };
    for (const v of [1, 0, 0.5, 0.52, 0.48]) {
      const alpha = new Float32Array(20 * 20).fill(v);
      const small = { x: 2, y: 2, w: 20, h: 20 };
      expect([...sharpAlpha(alpha, small, 0.5, frame).a]).toEqual([...sharpAlphaRef(alpha, small, 0.5, frame).a]);
    }
  });
});
