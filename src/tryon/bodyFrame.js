// Body frame: where the torso faces, from MediaPipe's world landmarks.
//
// MediaPipe gives two sets of landmarks: image landmarks (pixels) and world
// landmarks (metres, origin between the hips, axes aligned with the camera:
// x = image right, y down, z away from the camera). From the world set we get
// the torso's orientation in 3D (it keeps the person's right and left even
// with their back to the camera), and by fitting world -> image we get a
// camera: how a metric offset on the body looks in pixels.
//
// Measured on the sample video: the yaw is continuous through a full turn;
// arm depth is reliable only for clear cases (see layerOrder.js).

import { OneEuro } from './rig.js';

// Joints used to fit the camera: head, ears, shoulders, arms, hips. Legs are
// left out (often outside the picture in a close-up).
const FIT_JOINTS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24];
const FIT_MIN_VIS = 0.3;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => mul(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

/** Solve the 4x4 system M x = b (Gaussian elimination with pivoting). */
function solve4(M, b) {
  const A = M.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < 4; i++) {
    let p = i;
    for (let k = i + 1; k < 4; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;
    [A[i], A[p]] = [A[p], A[i]];
    if (Math.abs(A[i][i]) < 1e-12) return null;
    for (let k = i + 1; k < 4; k++) {
      const f = A[k][i] / A[i][i];
      for (let j = i; j < 5; j++) A[k][j] -= f * A[i][j];
    }
  }
  const x = [0, 0, 0, 0];
  for (let i = 3; i >= 0; i--) {
    let s = A[i][4];
    for (let j = i + 1; j < 4; j++) s -= A[i][j] * x[j];
    x[i] = s / A[i][i];
  }
  return x;
}

/**
 * Affine camera [X Y Z 1] -> (u, v) in pixels, weighted least squares over
 * the visible upper-body joints. Returns { P: [rowU, rowV], err } or null.
 */
function fitCamera(world, image, frame) {
  const used = FIT_JOINTS.filter((i) => world[i] && image[i] && (image[i].visibility ?? 1) >= FIT_MIN_VIS);
  if (used.length < 5) return null;
  const P = [];
  for (const comp of ['x', 'y']) {
    const M = [0, 1, 2, 3].map(() => [0, 0, 0, 0]);
    const b = [0, 0, 0, 0];
    const scale = comp === 'x' ? frame.width : frame.height;
    for (const i of used) {
      const w = Math.max(0.05, image[i].visibility ?? 1);
      const r = [world[i].x, world[i].y, world[i].z, 1];
      const y = image[i][comp] * scale;
      for (let p = 0; p < 4; p++) {
        b[p] += w * r[p] * y;
        for (let q = 0; q < 4; q++) M[p][q] += w * r[p] * r[q];
      }
    }
    // A touch of regularisation: a body seen exactly flat has no z spread.
    for (let p = 0; p < 3; p++) M[p][p] += 1e-6;
    const row = solve4(M, b);
    if (!row) return null;
    P.push(row);
  }
  let err = 0;
  for (const i of used) {
    const r = [world[i].x, world[i].y, world[i].z, 1];
    const u = P[0].reduce((s, c, k) => s + c * r[k], 0);
    const v = P[1].reduce((s, c, k) => s + c * r[k], 0);
    err += Math.hypot(u - image[i].x * frame.width, v - image[i].y * frame.height);
  }
  return { P, err: err / used.length };
}

/**
 * @param world  MediaPipe world landmarks (33), metres
 * @param image  MediaPipe image landmarks (33), normalised
 * @param frame  { width, height } of the image
 * @returns BodyFrame or null when landmarks are missing or the camera cannot be fitted
 */
export function buildBodyFrame(world, image, frame) {
  if (!world?.length || !image?.length) return null;
  const J = (i) => (world[i] ? [world[i].x, world[i].y, world[i].z] : null);
  const sR = J(12), sL = J(11), hR = J(24), hL = J(23);
  if (!sR || !sL || !hR || !hL) return null;
  // Axes from all four torso joints, even hidden ones: MediaPipe's estimate of
  // a hidden shoulder still points the right way (needed in profile).
  const mid = (a, b) => mul(add(a, b), 0.5);
  const up = norm(sub(mid(sR, sL), mid(hR, hL)));
  let across = sub(mid(sL, hL), mid(sR, hR)); // toward the person's left
  across = norm(sub(across, mul(up, dot(across, up))));
  const fwd = norm(cross(across, up)); // out of the chest
  // 0 = facing the camera (fwd = -z); + = person's left side toward the camera.
  const yaw = Math.atan2(-fwd[0], -fwd[2]);
  const cam = fitCamera(world, image, frame);
  if (!cam) return null;
  const [U, V] = cam.P;
  return {
    up,
    across,
    fwd,
    yaw,
    A: [U.slice(0, 3), V.slice(0, 3)],
    fitErrPx: cam.err,
    offsetPx: (o) => ({ x: U[0] * o[0] + U[1] * o[1] + U[2] * o[2], y: V[0] * o[0] + V[1] * o[1] + V[2] * o[2] }),
    project: (p) => ({ x: U[0] * p[0] + U[1] * p[1] + U[2] * p[2] + U[3], y: V[0] * p[0] + V[1] * p[1] + V[2] * p[2] + V[3] }),
    depth: (p) => p[2],
    world: (i) => J(i),
  };
}

/**
 * Smooths the body yaw and unwraps it, so a turn through ±180° stays
 * continuous (the output may go past ±π).
 */
export class YawTracker {
  /**
   * @param maxRate  fastest believable turn (rad/s). A person spins at up to
   *                 ~400°/s; the lite pose model sometimes flips the torso by
   *                 100-150° in one frame, which is followed at this rate instead.
   */
  constructor({ minCutoff = 0.8, beta = 0.5, maxRate = (600 * Math.PI) / 180 } = {}) {
    this.opts = { minCutoff, beta };
    this.maxRate = maxRate;
    this.reset();
  }
  reset() {
    this.f = new OneEuro(this.opts);
    this.last = null;
    this.lastT = null;
    this.out = null;
  }
  update(yaw, t) {
    let y = yaw;
    if (this.last != null) {
      while (y - this.last > Math.PI) y -= 2 * Math.PI;
      while (y - this.last < -Math.PI) y += 2 * Math.PI;
      const step = this.maxRate * (this.lastT != null && t > this.lastT ? t - this.lastT : 1 / 30);
      y = this.last + Math.max(-step, Math.min(step, y - this.last));
    }
    const dt = this.lastT != null && t > this.lastT ? t - this.lastT : 1 / 30;
    this.last = y;
    this.lastT = t;
    let out = this.f.filter(y, t);
    // the filter catches up after lagging; keep its output within the rate too
    if (this.out != null) out = this.out + Math.max(-this.maxRate * dt, Math.min(this.maxRate * dt, out - this.out));
    this.out = out;
    return out;
  }
}
