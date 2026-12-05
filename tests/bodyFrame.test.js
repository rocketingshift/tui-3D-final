import { describe, it, expect } from 'vitest';
import { buildBodyFrame, YawTracker } from '../src/tryon/bodyFrame.js';

// Synthetic body in MediaPipe world coordinates (metres, origin between the
// hips, x = image right when facing the camera, y down, z away from camera).
// Facing the camera, the person's right side (even indices) is at -x.
const BODY = {
  0: [0, -0.7, -0.08], 7: [0.07, -0.68, 0], 8: [-0.07, -0.68, 0],
  11: [0.17, -0.48, 0], 12: [-0.17, -0.48, 0],
  13: [0.2, -0.2, 0.02], 14: [-0.2, -0.2, 0.02],
  15: [0.21, 0.05, -0.02], 16: [-0.21, 0.05, -0.02],
  23: [0.1, 0, 0], 24: [-0.1, 0, 0],
  25: [0.1, 0.45, 0], 26: [-0.1, 0.45, 0], 27: [0.1, 0.85, 0.05], 28: [-0.1, 0.85, 0.05],
};
const FRAME = { width: 1280, height: 720 };
const S = 500; // px per metre
const C = { x: 640, y: 450 };
const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const wrapDeg = (d) => ((((d + 180) % 360) + 360) % 360) - 180;

/** Rotate about the vertical by theta (+ = person's left side turns toward the camera). */
function rotate([x, y, z], th) {
  return [x * Math.cos(th) + z * Math.sin(th), y, -x * Math.sin(th) + z * Math.cos(th)];
}

function body(thDeg, { vis = {}, imageShift = {} } = {}) {
  const th = rad(thDeg);
  const world = [];
  const image = [];
  for (let i = 0; i < 33; i++) {
    const p = BODY[i] ? rotate(BODY[i], th) : [0, 0, 0];
    world.push({ x: p[0], y: p[1], z: p[2], visibility: vis[i] ?? (BODY[i] ? 0.99 : 0) });
    const sh = imageShift[i] || [0, 0];
    image.push({ x: (C.x + S * p[0] + sh[0]) / FRAME.width, y: (C.y + S * p[1] + sh[1]) / FRAME.height, z: 0, visibility: vis[i] ?? (BODY[i] ? 0.99 : 0) });
  }
  return { world, image };
}

describe('buildBodyFrame', () => {
  it('yaw matches the rotation all the way round', () => {
    for (let th = -170; th <= 180; th += 10) {
      const { world, image } = body(th);
      const b = buildBodyFrame(world, image, FRAME);
      expect(Math.abs(wrapDeg(deg(b.yaw) - th))).toBeLessThan(1);
    }
  });

  it('facing the camera: fwd points toward the camera', () => {
    const { world, image } = body(0);
    const b = buildBodyFrame(world, image, FRAME);
    expect(b.fwd[2]).toBeLessThan(-0.9);
    expect(b.across[0]).toBeGreaterThan(0.9); // toward the person's left = image right
    expect(b.up[1]).toBeLessThan(-0.9); // MediaPipe y is down
  });

  it('offsetPx is the camera linear part (metres -> pixels)', () => {
    const { world, image } = body(0);
    const b = buildBodyFrame(world, image, FRAME);
    const o = b.offsetPx([0.1, 0, 0]);
    expect(o.x).toBeCloseTo(50, 0);
    expect(Math.abs(o.y)).toBeLessThan(0.5);
    const d = b.offsetPx([0, 0.1, 0]);
    expect(d.y).toBeCloseTo(50, 0);
  });

  it('depth grows away from the camera', () => {
    const { world, image } = body(90); // left side toward the camera
    const b = buildBodyFrame(world, image, FRAME);
    expect(b.depth(b.world(11))).toBeLessThan(b.depth(b.world(12)));
  });

  it('fit ignores legs and hidden points', () => {
    const legs = { 25: [300, 0], 26: [300, 0], 27: [300, 0], 28: [300, 0] };
    const vis = { 25: 0.1, 26: 0.1, 27: 0.1, 28: 0.1 };
    const { world, image } = body(20, { vis, imageShift: legs });
    const b = buildBodyFrame(world, image, FRAME);
    expect(b.fitErrPx).toBeLessThan(2);
  });

  it('profile yaw: far shoulder hidden, still about 90°', () => {
    const { world, image } = body(90, { vis: { 12: 0.2, 14: 0.2, 16: 0.2, 24: 0.2 } });
    const b = buildBodyFrame(world, image, FRAME);
    expect(b).not.toBeNull();
    expect(Math.abs(deg(b.yaw) - 90)).toBeLessThan(3);
  });

  it('returns null without world or image landmarks', () => {
    const { world, image } = body(0);
    expect(buildBodyFrame(null, image, FRAME)).toBeNull();
    expect(buildBodyFrame(world, undefined, FRAME)).toBeNull();
    expect(buildBodyFrame([], image, FRAME)).toBeNull();
  });
});

describe('YawTracker', () => {
  it('unwraps through ±180° without a jump', () => {
    const y = new YawTracker();
    const out = [170, 179, -179, -170].map((d, i) => y.update(rad(d), i / 30));
    for (let i = 1; i < out.length; i++) {
      expect(out[i]).toBeGreaterThan(out[i - 1]);
      expect(deg(out[i] - out[i - 1])).toBeLessThan(15);
    }
  });

  it('a sudden flip of the pose model is followed at a human turning rate, not in one step', () => {
    // Regression (sample video, phone setup, t=6.9-7.0): the lite pose model
    // flipped the body yaw -115° -> -34° -> +116° in two frames (~1400°/s);
    // the bag turned 150° between frames.
    const y = new YawTracker();
    const seq = [...Array(10).fill(-115), -34, ...Array(20).fill(116)];
    const out = seq.map((d, i) => deg(y.update(rad(d), i / 12)));
    for (let i = 1; i < out.length; i++) expect(Math.abs(out[i] - out[i - 1])).toBeLessThanOrEqual(600 / 12 + 1e-6);
    // and it gets there (same direction mod 360)
    const end = ((out[out.length - 1] % 360) + 540) % 360 - 180;
    expect(end).toBeCloseTo(116, -1);
  });

  it('a real fast spin (400°/s) is not held back', () => {
    const y = new YawTracker();
    let v = 0;
    for (let i = 0; i <= 30; i++) v = deg(y.update(rad(-400 * (i / 30)), i / 30));
    expect(v).toBeLessThan(-370);
  });

  it('settles on a steady yaw', () => {
    const y = new YawTracker();
    let v = 0;
    for (let i = 0; i < 60; i++) v = y.update(rad(40), i / 30);
    expect(deg(v)).toBeCloseTo(40, 0);
  });
});
