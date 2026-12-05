// Draws the rendered bag layer onto the try-on canvas with shadows.
//
// A bag resting against someone casts a shadow on them: a soft one (light
// from above-left, the same direction as the bag's key light) and a tight
// contact shadow right at its edges. Both are kept to the body's outline
// (built from the pose rig), so nothing is cast on the wall behind the
// person, which is a giveaway that the bag is pasted on.

import { torsoEdgeX } from './bagPose.js';

const THIGH_M = 0.35; // outline continues this far below the hips
const MARGIN_M = 0.05; // a little wider than the torso edge (arms at the sides, clothes)

/** Body outline (torso + top of the legs) in rig (video) pixels, as a polygon. */
export function bodyOutline(rig, ppm) {
  const cx = rig.sMid.x;
  const sides = [rig.L, rig.R].map((side) => ({ side, sign: side.s.x < cx ? -1 : 1 }));
  const top = Math.min(rig.L.s.y, rig.R.s.y) - 0.04 * ppm;
  const hip = Math.max(rig.L.h.y, rig.R.h.y);
  const bottom = hip + THIGH_M * ppm;
  const ys = [top, (top + hip) / 2, hip, bottom];
  const edge = ({ side, sign }, y) =>
    torsoEdgeX(side, sign, ppm, Math.min(y, hip)) + sign * MARGIN_M * ppm;
  const [a, b] = sides;
  return [...ys.map((y) => ({ x: edge(a, y), y })), ...[...ys].reverse().map((y) => ({ x: edge(b, y), y }))];
}

/** Shadow sizes for a frame of this width (also used for the arm-occlusion footprint). */
export function shadowStyle(width) {
  return {
    soft: { blur: Math.max(8, width / 60), dx: width / 260, dy: width / 140, alpha: 0.3 },
    contact: { blur: Math.max(2, width / 500), dx: width / 900, dy: width / 600, alpha: 0.35 },
  };
}

/**
 * Where the bag's pixels can be on its layer (display px, whole pixels,
 * clipped to the frame), or null if unknown: its 3D box on screen, padded for
 * anti-aliasing and the upscale, grown by the motion-blur streak. Drawing only
 * this box instead of the whole frame is ~10x fewer pixels for each shadow,
 * blur copy and upscale (fill rate: a laptop with a weak GPU did 13-17 frames
 * a second, 2026-12-03).
 */
export function bagDrawBox(screenBox, streak, frame, pad = 4) {
  if (!screenBox) return null;
  const gx = Math.abs(streak?.dx || 0) / 2 + pad, gy = Math.abs(streak?.dy || 0) / 2 + pad;
  const x0 = Math.max(0, Math.floor(screenBox.x - gx)), y0 = Math.max(0, Math.floor(screenBox.y - gy));
  const x1 = Math.min(frame.width, Math.ceil(screenBox.x + screenBox.w + gx)), y1 = Math.min(frame.height, Math.ceil(screenBox.y + screenBox.h + gy));
  return x1 > x0 && y1 > y0 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : { x: 0, y: 0, w: 0, h: 0 };
}

/**
 * Draw `layer` (same size as the canvas) with shadows cast on the body only.
 * box: the layer's pixels are all inside it (bagDrawBox), or null for the whole layer.
 * @returns the soft shadow style (for the arm-occlusion footprint)
 */
export function drawBagLayer(ctx, layer, { rig, ppm, mirror, box = null }) {
  const W = ctx.canvas.width;
  const st = shadowStyle(W);
  const b = box || { x: 0, y: 0, w: layer.width, h: layer.height };
  if (!(b.w > 0 && b.h > 0)) return st.soft;
  if (rig && ppm > 0) {
    const outline = bodyOutline(rig, ppm).map((p) => (mirror ? { x: W - p.x, y: p.y } : p));
    ctx.save();
    ctx.beginPath();
    outline.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.clip();
    // Shadow only: draw the layer off-canvas and push its shadow back into place.
    const off = W * 2;
    for (const s of [st.soft, st.contact]) {
      ctx.shadowColor = `rgba(0,0,0,${s.alpha})`;
      ctx.shadowBlur = s.blur;
      ctx.shadowOffsetX = s.dx + off;
      ctx.shadowOffsetY = s.dy;
      ctx.drawImage(layer, b.x, b.y, b.w, b.h, b.x - off, b.y, b.w, b.h);
    }
    ctx.restore();
  }
  ctx.drawImage(layer, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
  return st.soft;
}

// ---------- motion blur ----------
// A camera blurs whatever moves during its exposure; a perfectly sharp bag on
// a blurred body is a giveaway that it is pasted on. The bag layer is averaged
// over a few copies shifted along its own motion.

export const SHUTTER_S = 1 / 60; // typical webcam / phone exposure indoors
const BLUR_MIN_PX = 2; // below this the streak is invisible: stay sharp
const BLUR_STEP_PX = 1.5; // copies closer than this blend into a smooth streak (wider steps show as ghosts)
const BLUR_MAX_SAMPLES = 16;

/** How many shifted copies a streak this long needs to look continuous. */
export function blurSamples(streakPx) {
  return Math.min(BLUR_MAX_SAMPLES, Math.max(3, Math.ceil(streakPx / BLUR_STEP_PX) + 1));
}

/**
 * Blur streak (px, centred on the bag) for an anchor that moved from `prev`
 * to `cur` in `dt` seconds, capped at `maxPx`. Null when there is nothing to
 * blur (too slow, or no usable previous sample, e.g. after a pause).
 */
export function blurStreak(prev, cur, dt, maxPx) {
  if (!prev || !cur || !(dt > 0) || dt > 0.25) return null;
  let dx = ((cur.x - prev.x) / dt) * SHUTTER_S;
  let dy = ((cur.y - prev.y) / dt) * SHUTTER_S;
  const l = Math.hypot(dx, dy);
  if (l < BLUR_MIN_PX) return null;
  if (l > maxPx) {
    dx *= maxPx / l;
    dy *= maxPx / l;
  }
  return { dx, dy };
}

export class MotionBlur {
  constructor() {
    this.canvas = null;
    this.reset();
  }

  reset() {
    this.prev = null;
    this.prevT = null;
    this.streak = null;
  }

  /**
   * @param layer  the rendered bag layer
   * @param anchor bag anchor this frame (px, as drawn)
   * @param t      time of the camera frame (s)
   * @param newSample true when the anchor comes from a new detection; between
   *   detections the last streak is kept (otherwise the blur flickers on and off)
   * @param maxPx  longest streak allowed
   * @returns the layer to draw (the input itself when sharp)
   */
  /** box: the unblurred layer's pixels are all inside it (display px), or null for the whole layer. */
  apply(layer, anchor, t, newSample, maxPx, box = null) {
    if (newSample) {
      this.streak = blurStreak(this.prev, anchor, t - this.prevT, maxPx);
      this.prev = { x: anchor.x, y: anchor.y };
      this.prevT = t;
    }
    const s = this.streak;
    if (!s) return layer;
    const c = (this.canvas ||= document.createElement('canvas'));
    if (c.width !== layer.width || c.height !== layer.height) {
      c.width = layer.width;
      c.height = layer.height;
    }
    const g = c.getContext('2d');
    g.clearRect(0, 0, c.width, c.height);
    g.globalCompositeOperation = 'lighter'; // sum of premultiplied copies...
    const n = blurSamples(Math.hypot(s.dx, s.dy));
    g.globalAlpha = 1 / n; // ...each weighted 1/N = their average
    const b = box || { x: 0, y: 0, w: layer.width, h: layer.height };
    for (let i = 0; i < n; i++) {
      const f = i / (n - 1) - 0.5;
      if (b.w > 0 && b.h > 0) g.drawImage(layer, b.x, b.y, b.w, b.h, b.x + s.dx * f, b.y + s.dy * f, b.w, b.h);
    }
    g.globalCompositeOperation = 'source-over';
    g.globalAlpha = 1;
    return c;
  }
}
