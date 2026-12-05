// Hand carry: the bag is fixed rigidly in the fist (no gravity), so it turns
// with the hand any way the user turns it. The pose model's three hand points
// are too coarse for that; the MediaPipe Hand Landmarker gives 21 joints with
// metric 3D positions. It runs on a square crop around the carrying hand
// (found by the pose model): in a full-body frame the hand is too small for
// its palm detector.


const BASE = import.meta.env?.BASE_URL || './';
const abs = (p) => new URL(p, document.baseURI).href;
const MODEL_SOURCES = () => [
  abs(`${BASE}models/hand_landmarker.task`),
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
];
const TILT_FOLLOW = 0.5; // share of the knuckle line's tilt the bag takes
const TILT_MAX = (25 * Math.PI) / 180;
const CROP_PX = 256; // the crop handed to the model
// Crop side in metres at body depth (a hand is ~19 cm long). 0.32 lost the
// hand when it reached toward the camera (closer, so bigger than the body
// scale says): user clip 2026-12-03, hand found 34 % -> 50 % of frames at 0.64.
const CROP_M = 0.64;
// At most this often (ms): it costs a palm search on the whole frame (live
// 26-30 -> 18-24 fps when run on every miss); once it finds the hand the crop follows it.
const FULL_EVERY_MS = 200;
const FULL_NEAR_M = 0.25; // full-frame fallback: a hand this near the pose's hand point (m)

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const norm = (a) => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-9 ? scale(a, 1 / l) : null;
};

// The hanging bag turns about the vertical with the knuckle line, all the
// way (user 2026-12-04: "tự do hơn ... theo độ xoay của cổ tay"; before: at
// most 30°, then 35 % of it on top of the torso's turn). The line's turn comes
// from the knuckles' depth, the hand model's noisiest reading (a still fist
// read 10° -> 70° -> 30° frame to frame, user clip 2026-12-03 14:51): the
// carry tracker takes the median of the last 3 readings (HandCarryTracker).

/** The knuckle line's turn about the vertical (MediaPipe axes), radians, as a line: in (-90°, 90°]; 0: facing the camera. */
export function hangYaw(knuckles) {
  if (Math.hypot(knuckles[0], knuckles[2]) < 1e-6) return 0;
  let h = Math.atan2(knuckles[2], knuckles[0]);
  if (h > Math.PI / 2) h -= Math.PI;
  else if (h <= -Math.PI / 2) h += Math.PI;
  return h;
}

/**
 * The hanging bag's orientation: turned `heading` about the vertical, tilted
 * `tilt` in the picture's plane, its front toward the camera (a try-on shows
 * the bag; front and back read alike off the hand anyway). Three.js axes.
 */
export function hangQuat(heading, tilt) {
  let x = norm([Math.cos(heading) * Math.cos(tilt), Math.sin(tilt), Math.sin(heading) * Math.cos(tilt)]);
  const y = norm(sub([0, -1, 0], scale(x, -x[1])));
  let z = cross(x, y);
  if (z[2] > 0) {
    x = scale(x, -1);
    z = scale(z, -1);
  }
  const t = (v) => [v[0], -v[1], -v[2]];
  return quatFromBasis(t(x), t(y), t(z));
}

/** Where the fist closes on the handle: the knuckles and the first finger joints. */
const GRIP_JOINTS = [5, 6, 9, 10, 13, 14, 17, 18];

/**
 * The hand's orientation and grip from its 21 joints.
 * - qHand: the hand itself (x along the knuckle line, y knuckles -> wrist).
 * - qHang: how a bag gripped by its handle hangs from this hand at rest: the
 *   bag hangs plumb below the fist, tilting partly with the knuckle line,
 *   turned about the vertical with it (hangYaw; heading, tilt: its parts).
 * The bag is grabbed in qHang and then follows qHand rigidly (HandCarryTracker),
 * so it turns exactly with the hand, any way (user: "không trọng lực").
 *
 * @param image  21 points in video pixels {x, y}
 * @param world  21 points in metres {x right, y down, z away from the camera}
 * @param side   'right' | 'left': the person's hand (camera image not mirrored); unused now
 * @returns { grip: {x, y}, qHand, qHang } with quaternions [x, y, z, w] in
 *   three.js axes (x right, y up, z toward the camera), or null
 */
export function handFrame(image, world, side) {
  if (!image?.length) return null;
  // The picture's landmarks with their relative depth (pixels), not the metric
  // world landmarks: on the user's clip those squashed the hand (knuckle span /
  // palm length 0.38 median, a real hand ~0.8; image+depth 0.84), so the bag
  // read as turned side-on and jumped by 30-150° between frames.
  const hasZ = image[5].z != null && image[17].z != null;
  const W = hasZ ? (i) => [image[i].x, image[i].y, image[i].z] : (i) => [world[i].x, world[i].y, world[i].z];
  if (!hasZ && !world?.length) return null;
  // Knuckle line averaged over three pairs (a single pair jittered several degrees).
  const knuckles = norm([sub(W(5), W(17)), sub(W(5), W(13)), sub(W(9), W(17))].reduce((acc, v) => [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]], [0, 0, 0]));
  const toWrist = norm(sub(W(0), W(9)));
  // The palm's normal: only to reject a collapsed hand (the bag's front no longer depends on it).
  const n = norm(cross(sub(W(5), W(0)), sub(W(17), W(0))));
  if (!knuckles || !toWrist || !n) return null;
  // MediaPipe axes (y down, z away) -> three.js (y up, z toward the camera): flip y and z.
  const t = (v) => [v[0], -v[1], -v[2]];

  const hy = norm(sub(toWrist, scale(knuckles, dot(toWrist, knuckles))));
  if (!hy) return null;
  const qHand = quatFromBasis(t(knuckles), t(hy), t(cross(knuckles, hy)));

  // Hanging: the bag turns (about the vertical) with the knuckle line, and
  // tilts with it only partly: it hangs from a handle loop below the fist.
  // (Fully along the knuckle line, a thumb-up fist ran the handle diagonally
  // through the hand with the bag hanging off to one side: laptop clip 04:35.)
  const flatLen = Math.hypot(knuckles[0], knuckles[2]);
  const tilt = Math.atan2(knuckles[1], flatLen); // > 0: knuckle line runs down (y down)
  const tiltBag = Math.sign(tilt) * Math.min(Math.abs(tilt) * TILT_FOLLOW, TILT_MAX);
  // How well the knuckle line's turn is defined: a line close to vertical
  // leaves it open which way the hand faces (its yaw swung 40-120° per frame).
  const flat = Math.hypot(knuckles[0], knuckles[2]);
  const confidence = Math.min(1, Math.max(0.05, (flat - 0.35) / 0.4));
  const heading = hangYaw(knuckles);
  const qHang = hangQuat(heading, tiltBag);

  let gx = 0;
  let gy = 0;
  for (const i of GRIP_JOINTS) {
    gx += image[i].x;
    gy += image[i].y;
  }
  // The wrist (on the forearm's axis: turning the fist hardly moves it) and the palm's length, px: how fast the hand moves.
  const wrist = { x: image[0].x, y: image[0].y };
  const palm = Math.hypot(image[9].x - image[0].x, image[9].y - image[0].y);
  return { grip: { x: gx / GRIP_JOINTS.length, y: gy / GRIP_JOINTS.length }, qHand, qHang, heading, tilt: tiltBag, confidence, wrist, palm };
}

export const quatMul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const quatConj = (q) => [-q[0], -q[1], -q[2], q[3]];

/** Quaternion [x, y, z, w] of the rotation whose columns are the given unit axes. */
export function quatFromBasis(x, y, z) {
  const [m00, m10, m20] = x;
  const [m01, m11, m21] = y;
  const [m02, m12, m22] = z;
  const tr = m00 + m11 + m22;
  let q;
  if (tr > 0) {
    const s = 0.5 / Math.sqrt(tr + 1);
    q = [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s];
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    q = [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s];
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    q = [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    q = [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
  }
  const l = Math.hypot(...q);
  return q.map((c) => c / l);
}

/** The same orientation seen in a mirrored (selfie) picture. */
export const mirrorQuat = ([x, y, z, w]) => [x, -y, -z, w];

/** Rotate vector v by unit quaternion q. */
export function rotate(q, v) {
  const [x, y, z, w] = q;
  const u = [x, y, z];
  const t = scale(cross(u, v), 2);
  return [v[0] + w * t[0] + (u[1] * t[2] - u[2] * t[1]), v[1] + w * t[1] + (u[2] * t[0] - u[0] * t[2]), v[2] + w * t[2] + (u[0] * t[1] - u[1] * t[0])];
}

/**
 * Smooths an orientation: slerp toward each new sample, faster the faster it
 * turns (the One-Euro idea on the angle), so a still hand holds still and a
 * quick turn is followed without lag.
 */
export class QuatFilter {
  /** maxRate: rad/s the output may turn at most (Infinity: no limit). */
  constructor({ minCutoff = 1, beta = 0.6, maxRate = Infinity } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.maxRate = maxRate;
    this.reset();
  }
  reset() {
    this.q = null;
    this.t = null;
    this.speed = 0;
  }
  /** @param confidence 0..1: a less certain sample moves the output less */
  update(q, t, confidence = 1) {
    if (!this.q || this.t == null || !(t > this.t)) {
      this.q = q.slice();
      this.t = t;
      return this.q;
    }
    const dt = t - this.t;
    this.t = t;
    let d = dot4(this.q, q);
    const target = d < 0 ? q.map((c) => -c) : q;
    d = Math.min(1, Math.abs(d));
    const angle = 2 * Math.acos(d);
    const a = 1 - Math.exp(-dt * 2 * Math.PI); // speed estimate low-pass at 1 Hz
    this.speed += (angle / dt - this.speed) * a * confidence;
    const cutoff = this.minCutoff + this.beta * this.speed;
    let alpha = confidence / (1 + 1 / (2 * Math.PI * cutoff * dt));
    if (angle * alpha > this.maxRate * dt) alpha = (this.maxRate * dt) / angle;
    this.q = slerp(this.q, target, alpha);
    return this.q;
  }
}

const dot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
export function slerp(a, b, t) {
  let d = dot4(a, b);
  const bb = d < 0 ? b.map((c) => -c) : b;
  d = Math.abs(d);
  if (d > 0.9995) {
    const q = a.map((c, i) => c + (bb[i] - c) * t);
    const l = Math.hypot(...q);
    return q.map((c) => c / l);
  }
  const th = Math.acos(d);
  const s = Math.sin(th);
  const ka = Math.sin((1 - t) * th) / s;
  const kb = Math.sin(t * th) / s;
  return a.map((c, i) => c * ka + bb[i] * kb);
}

/** Finger and palm capsules (video pixels) of a tracked hand, for the arm cut-out over the handle. */
export function handCapsules(image, ppm) {
  const chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [0, 17, 18, 19, 20], [5, 9, 13, 17]];
  const caps = [];
  for (const c of chains) {
    for (let i = 0; i + 1 < c.length; i++) caps.push({ part: 'grip', a: image[c[i]], b: image[c[i + 1]], w: 0.022 * ppm });
  }
  // palm
  caps.push({ part: 'grip', a: image[0], b: image[9], w: 0.06 * ppm });
  return caps;
}

/** The hand model's URL: the local copy if the server has it, else Google's. */
export async function handModelUrl() {
  const [local, cdn] = MODEL_SOURCES();
  try {
    const res = await fetch(local, { method: 'HEAD' });
    if (res.ok && !(res.headers.get('content-type') || '').includes('text/html')) return local;
  } catch {
    /* CDN */
  }
  return cdn;
}

export const HAND_OPTIONS = {
  runningMode: 'VIDEO',
  // One hand: with two, the palm detector ran on every frame looking for
  // the second one (26-31 ms per frame on the user's laptop).
  numHands: 1,
  // 0.3, not the default 0.5: a fist toward the camera scores low and the
  // model dropped it (with the crop above: 50 % -> found on more frames, user clip).
  minHandDetectionConfidence: 0.3,
  minHandPresenceConfidence: 0.3,
  minTrackingConfidence: 0.3,
};
// The fallback on the whole frame when the crop misses: both hands, to pick the carrying one.
export const HAND_FULL_OPTIONS = { ...HAND_OPTIONS, numHands: 2 };

const landmarkerPromises = {};
export function loadHandLandmarker(options = HAND_OPTIONS) {
  const key = `${options.numHands}/${options.runningMode}`;
  return (landmarkerPromises[key] ||= (async () => {
    const { HandLandmarker } = await import('@mediapipe/tasks-vision');
    const { visionFileset } = await import('./pose.js'); // loads document-dependent paths
    const fileset = await visionFileset();
    const modelUrl = await handModelUrl();
    const make = (delegate) => HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: modelUrl, delegate }, ...options });
    try {
      return await make('GPU');
    } catch {
      return make('CPU');
    }
  })().catch((err) => {
    delete landmarkerPromises[key];
    throw err;
  }));
}

/**
 * Runs the hand model on a crop around the carrying hand.
 * detect() returns { image, world } for the hand nearest the crop centre, or null.
 */
export class HandTracker {
  constructor() {
    this.model = null;
    this.state = 'off';
    this.lastMs = 0;
    this.crop = null;
    this.ms = null; // last detection time (debug panel)
    this.box = null;
    this.lastCentre = null;
    this.lastFoundMs = -1e9;
    this.lastOk = false; // the last crop found the hand
    this.lastFullMs = -1e9;
    this.cropM = CROP_M;
    this.cropPx = CROP_PX;
  }
  load() {
    if (this.state !== 'off') return;
    this.state = 'loading';
    Promise.all([loadHandLandmarker(), loadHandLandmarker(HAND_FULL_OPTIONS)]).then(([m, full]) => {
      this.model = m;
      this.fullModel = full;
      this.state = 'ready';
    }, () => {
      this.state = 'failed';
    });
  }
  /**
   * Where to crop for this frame: { x0, y0, s } in source pixels, or null.
   * A steady crop: the model's landmarks shift with the crop, and the pose
   * model's hand point jitters by several pixels. Follow the last hand found;
   * move the crop only when the hand drifts off its middle, and resize only
   * past 15 %.
   */
  plan(size, centre, ppm, tMs) {
    if (!(ppm > 0)) return null;
    const want = Math.max(96, Math.min(Math.max(size.width, size.height), this.cropM * ppm));
    const c = this.box;
    const s = c && Math.abs(Math.log(want / c.s)) < 0.15 ? c.s : want;
    // Its own last hand only while it keeps finding it: after a miss the
    // pose model's hand (the old spot held the crop 300 ms: 4-frame losses).
    const target = this.lastOk && this.lastCentre && tMs - this.lastFoundMs < 300 ? this.lastCentre : centre || this.lastCentre;
    if (!target) return null;
    let cx = target.x;
    let cy = target.y;
    if (c && c.s === s && Math.hypot(target.x - c.cx, target.y - c.cy) < 0.12 * s) {
      cx = c.cx;
      cy = c.cy;
    }
    this.box = { cx, cy, s };
    return { x0: cx - s / 2, y0: cy - s / 2, s, px: this.cropPx };
  }

  /** The model's result on the crop `box` -> { image, world } in source pixels, or null. */
  read(res, box, tMs) {
    const { x0, y0, s } = box;
    let best = null;
    (res.landmarks || []).forEach((lm, k) => {
      const d = Math.hypot(lm[9].x - 0.5, lm[9].y - 0.5);
      if (!best || d < best.d) best = { d, k };
    });
    this.lastOk = !!best && best.d <= 0.35;
    if (!this.lastOk) return null;
    return this.accept(res.landmarks[best.k], res.worldLandmarks[best.k], x0, y0, s, s, tMs);
  }

  /**
   * The fallback: the hand model on the whole frame (landmarks 0..1 of `size`),
   * when the crop missed. The hand nearest the pose's hand point `centre`, if
   * within FULL_NEAR_M; the next crop is then centred on it.
   */
  /** May the whole-frame fallback run now? */
  fullDue(tMs) {
    return tMs - this.lastFullMs >= FULL_EVERY_MS;
  }

  readFull(res, size, centre, ppm, tMs) {
    this.lastFullMs = tMs;
    if (!centre || !(ppm > 0)) return null;
    let best = null;
    (res.landmarks || []).forEach((lm, k) => {
      const d = Math.hypot(lm[9].x * size.width - centre.x, lm[9].y * size.height - centre.y);
      if (!best || d < best.d) best = { d, k };
    });
    if (!best || best.d > FULL_NEAR_M * ppm) return null;
    this.lastOk = true;
    this.box = null; // re-centre the crop on it
    return this.accept(res.landmarks[best.k], res.worldLandmarks[best.k], 0, 0, size.width, size.height, tMs);
  }

  accept(lm, world, x0, y0, sx, sy, tMs) {
    let mx = 0;
    let my = 0;
    for (const p of lm) {
      mx += p.x;
      my += p.y;
    }
    this.lastCentre = { x: x0 + (mx / lm.length) * sx, y: y0 + (my / lm.length) * sy };
    this.lastFoundMs = tMs;
    return {
      image: lm.map((p) => ({ x: x0 + p.x * sx, y: y0 + p.y * sy, z: p.z * sx })), // z: depth from the wrist, pixels
      world,
    };
  }

  /**
   * Crop, run the model here (main thread) and read the result.
   * @param source  video frame (video element or canvas), full resolution
   * @param size    { width, height } of source
   * @param centre  {x, y} in source pixels: the hand (pose knuckles or wrist)
   * @param ppm     pixels per metre at body depth (source pixels)
   */
  detect(source, size, centre, ppm, tMs) {
    if (!this.model) return null;
    const box = this.plan(size, centre, ppm, tMs);
    if (!box) return null;
    if (!this.crop) {
      this.crop = document.createElement('canvas');
      this.crop.width = this.crop.height = this.cropPx;
    }
    const g = this.crop.getContext('2d');
    g.fillStyle = '#000';
    g.fillRect(0, 0, this.cropPx, this.cropPx);
    g.drawImage(source, box.x0, box.y0, box.s, box.s, 0, 0, this.cropPx, this.cropPx);
    const t = Math.max(this.lastMs + 1, Math.round(tMs));
    this.lastMs = t;
    const t0 = performance.now();
    const res = this.model.detectForVideo(this.crop, t);
    let out = this.read(res, box, tMs);
    if (!out && this.fullModel && this.fullDue(tMs)) out = this.readFull(this.fullModel.detectForVideo(source, t), size, centre, ppm, tMs);
    this.ms = performance.now() - t0;
    return out;
  }
}
