import { OneEuro } from './rig.js';
import { YawTracker } from './bodyFrame.js';
import { QuatFilter, quatMul, quatConj, rotate, hangQuat } from './handTracking.js';

const HAND_BELOW_WRIST = 0.07;
const HOLD_SECONDS = 0.4;
const ROTATION_HOLD_SECONDS = 0.12;
// The hand model misses a few frames (a fist toward the camera, fast moves):
// for this long the bag keeps the hand's turn, and sits where the pose model's
// grip is plus the last offset between it and the real fist (user clip
// 2026-12-03: on a miss the bag slid off the fist and tilted the pose's way).
const HAND_MISS_HOLD_SECONDS = 1;
const OFFSET_FADE_SECONDS = 0.5; // then the offset fades
const MAX_TURN_RATE = 2 * Math.PI; // rad/s
// The hanging bag's turn (qHang): the knuckle line's (HandCarryTracker.hangHeading),
// then this filter: the checkpoint's 180°/s at most, 0.8 Hz. Measured on the
// user's hand data (clips 14:51, 18:04, wrist clip 2026-12-04) by running
// this tracker on the recorded landmarks: at most 6°/frame (was 12°), path
// 50-88°/s (was 64-86°/s); 13° behind a 120°/s turn, there 0.1 s later.
const HANG_FILTER = { minCutoff: 0.8, beta: 0.2, maxRate: Math.PI };
// The turn is the knuckle line's as the hand model reads it. A line: +89°
// and -89° are one (side-on), so the reading is taken as the line nearest
// the current turn, at camera rate (the hand turns well under 90° a frame),
// and the bag follows it on past side-on; about 90° away, the way it was
// turning. Live test 2026-12-04 ("không đúng chiều quay"): each time the
// reading passed ±90° the pinky's knuckle crossed the index's in the picture
// (the hand went on; 16 of 17 such crossings on the recorded clips too), but
// the bag turned 20° the hand's way, then 80° back the other way round.
// Tried and dropped the same day: a ±60° limit with "change side only
// through the middle"; picking the mirror reading nearer the bag's turn;
// filtering the shortest way round with ties to the last clear reading
// (that last one is the turn-back above).
const TIE = (15 * Math.PI) / 180;
// A moving hand's turn reading is unreliable (motion blur): on the user's
// live tests it changed 16°/s (median) with the wrist still, 50-100°/s with
// it moving 0.5-8 palm lengths/s and 166°/s beyond (p90 120 -> 750°/s), and
// the bag spun while the hand only moved ("kết hợp nhiều chuyển động",
// 2026-12-04). The turn's confidence is scaled by 1 / (1 + (v / WRIST_V0)²),
// v the wrist's speed in palm lengths per second (smoothed over WRIST_TAU):
// a hand moving fast keeps its turn, which catches up when it slows.
const WRIST_V0 = 1.5;
const WRIST_TAU = 0.1;
const GRAB_SAMPLES = 3; // hand-model samples before the bag's hold on the hand is fixed
const ROLL_FOLLOW = 0.7; // share of the hand's tilt the bag follows
const ROLL_MAX_DEG = 30;
const radians = (deg) => (deg * Math.PI) / 180;
// The grip's filter. One Euro (minCutoff Hz, beta per m/s of hand speed).
// glide: when the grip jumps (the hand found again after a miss, a read from
// the other model input), the bag slides there over ~glideTau instead of
// teleporting (user clip 2026-12-03 14:51: jumps of 30-165 px in one frame,
// "giật giật như động đất"). A jump: the grip moves more than
// max(jumpM, jumpSpeed * dt) in one sample. (Not every change between seen
// and missed: on a hand seen every other frame that restarted the slide each
// frame and the bag stood still.)
// poseBeta: beta while the bag follows the pose model's hand (bagHand.js
// 'pose'), whose points shake more than the hand model's.
// lead: share of the filter's lag put back from the hand's filtered speed
// (a low-pass trails a moving hand by speed / (2π cutoff)), at most leadMaxM;
// only while the hand model sees the hand (on a miss the speed is stale),
// and for the speed over leadMinV m/s (at rest the speed is noise: half the
// lag put back doubled the bag's shake on a still hand, 1.0 -> 2.4 px).
export const GRIP_TUNE = { minCutoff: 0.7, beta: 8, dCutoff: 1, glideTau: 0.045, jumpM: 0.05, jumpSpeed: 2.5, poseBeta: 2, lead: 0.5, leadMaxM: 0.03, leadMinV: 0.15 };
const clamp = (x, limit) => Math.min(limit, Math.max(-limit, x));

/** In image coordinates, from the wrist toward the middle of the fingers. */
export function handGrip(joints, ppm) {
  const wrist = joints?.w;
  if (!wrist?.ok) return null;
  const knuckles = joints.k;
  const fingersVisible = knuckles?.ok;
  if (!fingersVisible && !joints.e?.ok) return null;
  const dx = fingersVisible ? knuckles.x - wrist.x : wrist.x - joints.e.x;
  const dy = fingersVisible ? knuckles.y - wrist.y : wrist.y - joints.e.y;
  const length = Math.hypot(dx, dy);
  if (!Number.isFinite(length) || (!fingersVisible && length === 0)) return null;
  // Keep the grip inside the projected hand as it turns toward the camera.
  const reach = (HAND_BELOW_WRIST * ppm) / length;
  const offset = fingersVisible ? Math.min(0.9, reach) : reach;
  return { x: wrist.x + dx * offset, y: wrist.y + dy * offset };
}

const valid = (p) => p && (p.visibility ?? 1) >= 0.5 && Number.isFinite(p.x) && Number.isFinite(p.y);
const sub = (a, b) => a.map((c, i) => c - b[i]);

/** Hand's lateral axis guides the bag's yaw, with a small tilt in the image plane. */
export function handRotation(landmarks, world, frame, ppm, side, torsoYaw) {
  const indices = side === 'left' ? [15, 19, 17] : [16, 18, 20];
  const image = indices.map((i) => landmarks?.[i]);
  if (!image.every(valid)) return null;
  const metric = indices.map((i) => world?.[i]);
  const points = metric.every((p) => valid(p) && Number.isFinite(p.z))
    ? metric.map(({ x, y, z }) => [x, y, z])
    : image.map(({ x, y, z = 0 }) => [x * frame.width / ppm, y * frame.height / ppm, z * frame.width / ppm]);
  const [wrist, a, b] = points;
  const along = sub(a.map((c, i) => (c + b[i]) / 2), wrist);
  const length = Math.hypot(...along);
  if (!(length >= 0.025)) return null;
  const lateral = sub(b, a);
  const parallel = lateral.reduce((sum, c, i) => sum + c * along[i], 0) / (length * length);
  const [x, y, z] = lateral.map((c, i) => c - along[i] * parallel);
  const horizontal = Math.hypot(x, z);
  // Reject coincident fingers or an axis too vertical to resolve its yaw.
  if (!(horizontal >= 0.015)) return null;
  const yaw = Math.atan2(z, x);
  const delta = Math.atan2(Math.sin(yaw - torsoYaw), Math.cos(yaw - torsoYaw));
  // Tilt: the knuckle line as seen in the picture (reliable, unlike the depth
  // of these points). The handle lies along it, so the bag tilts with the hand
  // (user: "xoay tay không thấy gì" at the old 0.25x / 8° from the 3D axis).
  // Faded out when the line is foreshortened (hand edge-on): its 2D angle is noise.
  let dx = (image[2].x - image[1].x) * frame.width;
  let dy = (image[2].y - image[1].y) * frame.height;
  if (dx < 0) [dx, dy] = [-dx, -dy]; // a line, not a direction
  const seen = Math.hypot(dx, dy);
  const full = Math.hypot(...lateral) * ppm;
  const r = full > 0 ? seen / full : 0;
  const fade = Math.min(1, Math.max(0, (r - 0.35) / 0.35));
  return {
    yaw: torsoYaw + clamp(delta, radians(110)),
    roll: clamp(-Math.atan2(dy, dx) * ROLL_FOLLOW, radians(ROLL_MAX_DEG)) * fade,
  };
}

/** QuatFilter's smoothing for one angle (radians): One-Euro-like, at most maxRate rad/s. */
export class AngleFilter {
  constructor({ minCutoff = 1, beta = 0.6, maxRate = Infinity } = {}) {
    Object.assign(this, { minCutoff, beta, maxRate });
    this.reset();
  }
  reset() {
    this.x = null;
    this.t = null;
    this.speed = 0;
  }
  update(x, t, confidence = 1) {
    if (this.x == null || this.t == null || !(t > this.t)) {
      this.x = x;
      this.t = t;
      return x;
    }
    const dt = t - this.t;
    this.t = t;
    const d = x - this.x;
    this.speed += (Math.abs(d) / dt - this.speed) * (1 - Math.exp(-dt * 2 * Math.PI)) * confidence;
    const cutoff = this.minCutoff + this.beta * this.speed;
    let step = (d * confidence) / (1 + 1 / (2 * Math.PI * cutoff * dt));
    const cap = this.maxRate * dt;
    if (Math.abs(step) > cap) step = Math.sign(step) * cap;
    this.x += step;
    return this.x;
  }
}

/** q or q turned 180° about the bag's vertical axis, whichever is nearer ref (else whichever faces the camera). */
export function nearestFace(q, ref) {
  const flipped = quatMul(q, [0, 1, 0, 0]);
  if (ref) {
    const d = (a) => Math.abs(a[0] * ref[0] + a[1] * ref[1] + a[2] * ref[2] + a[3] * ref[3]);
    return d(flipped) > d(q) ? flipped : q;
  }
  return rotate(q, [0, 0, 1])[2] >= 0 ? q : flipped;
}

/** Filters raw grip samples once per camera frame and holds through short occlusions. */
export class HandCarryTracker {
  constructor() {
    this.tune = GRIP_TUNE; // shared: dev tools tune it through any tracker
    this.reset();
  }

  reset(side = null) {
    this.side = side;
    this.pose = null;
    this.sampleTime = null;
    this.seenAt = null;
    this.rotationSeenAt = null;
    this.gripOffset = null; // fist minus the pose model's grip (m), last time both were seen
    this.gripOffsetAt = null;
    // In metres (x / ppm), so it behaves the same at any distance and camera
    // size. Tuned on the iPhone hand-carry clip of 2026-12-03 (15 fps): error
    // to the centred hand path in fast moves 40 -> 16 mm median, the same
    // jitter at rest (0.9 mm) as the old pixel filter (1 Hz, beta 0.005 px).
    const gripFilter = { minCutoff: GRIP_TUNE.minCutoff, beta: GRIP_TUNE.beta, dCutoff: GRIP_TUNE.dCutoff };
    this.glide = null; // { x, y, t }: px to slide off, from time t (GRIP_TUNE.glideTau)
    this.lastRaw = null;
    this.leadGain = 0;
    this.x = new OneEuro(gripFilter);
    this.y = new OneEuro(gripFilter);
    this.yaw = new YawTracker({ minCutoff: 2.5, beta: 1, maxRate: radians(300) });
    this.roll = new OneEuro({ minCutoff: 2.5, beta: 1 });
    // Rigid grip (hand model): the bag's offset from the hand, taken once the
    // hand has been seen for GRAB_SAMPLES samples, then kept until it is lost.
    // At most 360°/s, like a real bag's inertia: the hand model's turn
    // jumped 60° between frames when the wrist twisted (laptop clip
    // 2026-12-03: 44 steps over 30° in 29 s, the bag spun half a turn).
    this.qHand = new QuatFilter({ maxRate: MAX_TURN_RATE });
    // The hanging bag: turns with the knuckle line (handTracking.js hangYaw),
    // the median of the last 3 readings (one wild reading is dropped), then
    // filtered (HANG_FILTER).
    this.qHang = new QuatFilter(HANG_FILTER);
    this.hangTurn = new AngleFilter(HANG_FILTER); // follows the unwrapped turn (hangHeading)
    this.hangTilt = new AngleFilter(HANG_FILTER);
    this.headings = [];
    this.heading = null;
    this.turning = 0;
    this.wrist = null; // { x, y, t, v }: the wrist's last position and smoothed speed (palm lengths / s)
    this.grabSamples = 0;
    this.offset = null;
    this.handSeenAt = null;
  }

  /** rigid: the whole bag turns with the hand (no gravity); else only the handle does and the bag hangs below it. */
  set rigid(v) {
    this._rigid = !!v;
  }
  get rigid() {
    return !!this._rigid;
  }

  update(pose, side, t, sampleTime) {
    if (this.side !== side) this.reset(side);
    if (sampleTime === this.sampleTime) return this.visibleAt(t);
    if (this.seenAt != null && sampleTime - this.seenAt >= HOLD_SECONDS) this.reset(side);
    this.sampleTime = sampleTime;
    if (!pose) {
      if (this.pose) this.filterRotation(this.pose, sampleTime);
      return this.visibleAt(t);
    }
    this.seenAt = sampleTime;

    if (pose.handRotation) this.rotationSeenAt = sampleTime;
    const holdRotation = !pose.handRotation && this.rotationSeenAt != null &&
      sampleTime - this.rotationSeenAt <= ROTATION_HOLD_SECONDS;
    // Filtered in pixels with the speed term in metres (beta per pixel = beta / ppm):
    // the same response at any distance, and a step in the body scale (a fresh
    // pose) no longer reads as the hand jumping (filtering metres did: a still
    // hand moved 16 px when the scale changed 3 %).
    const k = pose.ppmBody || pose.ppm;
    let raw = pose.pivot;
    if (pose.hand && pose.poseGrip) {
      this.gripOffset = { x: (pose.pivot.x - pose.poseGrip.x) / k, y: (pose.pivot.y - pose.poseGrip.y) / k };
      this.gripOffsetAt = sampleTime;
    } else if (!pose.hand && pose.poseGrip && this.gripOffset) {
      const age = sampleTime - this.gripOffsetAt;
      const f = age <= HAND_MISS_HOLD_SECONDS ? 1 : Math.exp(-(age - HAND_MISS_HOLD_SECONDS) / OFFSET_FADE_SECONDS);
      raw = { x: pose.poseGrip.x + this.gripOffset.x * k * f, y: pose.poseGrip.y + this.gripOffset.y * k * f };
    }
    const G = this.tune;
    this.x.beta = this.y.beta = (pose.handState === 'pose' ? G.poseBeta : G.beta) / k;
    this.x.minCutoff = this.y.minCutoff = G.minCutoff;
    const dtS = this.lastRaw ? Math.max(1e-3, sampleTime - this.lastRaw.t) : 0;
    const jumped = this.lastRaw && this.pose &&
      Math.hypot(raw.x - this.lastRaw.x, raw.y - this.lastRaw.y) > Math.max(G.jumpM, G.jumpSpeed * dtS) * k;
    if (jumped) {
      // Start the filter afresh at the new grip and slide the bag over from where it is shown.
      const shown = this.pose.pivot;
      this.x.reset();
      this.y.reset();
      this.glide = { x: shown.x - raw.x, y: shown.y - raw.y, t: sampleTime };
    }
    this.lastRaw = { x: raw.x, y: raw.y, t: sampleTime };
    // Critically damped: the slide starts at rest and eases in and out
    // (an exponential set off at full speed: 70 px in the first frame).
    let g = { x: 0, y: 0 };
    if (this.glide) {
      const u = (sampleTime - this.glide.t) / G.glideTau;
      const f = (1 + u) * Math.exp(-u);
      if (Math.hypot(this.glide.x, this.glide.y) * f < 0.5) this.glide = null;
      else g = { x: this.glide.x * f, y: this.glide.y * f };
    }
    const pivot = { x: this.x.filter(raw.x, sampleTime) + g.x, y: this.y.filter(raw.y, sampleTime) + g.y };
    const live = pose.hand && (pose.handState == null || pose.handState === 'seen' || pose.handState === 'predicted');
    this.leadGain += ((live ? 1 : 0) - this.leadGain) * 0.5;
    if (G.lead > 0 && this.leadGain > 0.01) {
      const behind = (f) => {
        const v = f.dx.y ?? 0;
        return v / (2 * Math.PI * (f.minCutoff + f.beta * Math.abs(v)));
      };
      // Not for a hand at rest: its speed estimate is the landmarks' noise.
      const v = Math.hypot(this.x.dx.y ?? 0, this.y.dx.y ?? 0);
      const moving = v > 0 ? Math.max(0, v - G.leadMinV * k) / v : 0;
      let lx = behind(this.x) * moving;
      let ly = behind(this.y) * moving;
      const l = Math.hypot(lx, ly);
      const cap = (G.leadMaxM * k) / Math.max(l, 1e-9);
      if (cap < 1) [lx, ly] = [lx * cap, ly * cap];
      pivot.x += lx * G.lead * this.leadGain;
      pivot.y += ly * G.lead * this.leadGain;
    }
    const angles = this.filterRotation(holdRotation ? this.pose : pose, sampleTime);
    const { yaw, roll } = holdRotation ? this.pose : angles;
    let quat = null;
    if (pose.hand) {
      const qh = this.qHand.update(pose.hand.qHand, sampleTime);
      // A tote looks alike from the front and the back, and with the palm down
      // the back of the hand points neither way: the bag flipped 180° between
      // frames and spun. Keep the side nearest the current one (at first the
      // front toward the camera).
      let qg;
      if (pose.hand.heading != null) {
        // The turn is filtered as an angle, then shown front toward the camera
        // (hangQuat): past side-on the bag showed its plain back (wrist clip
        // 2026-12-04); this way it swaps faces only when edge-on, where both
        // look alike (a sliver).
        const conf = (pose.hand.confidence ?? 1) * this.stillness(pose.hand, sampleTime);
        const h = this.hangTurn.update(this.hangHeading({ heading: pose.hand.heading, confidence: conf }), sampleTime, conf);
        qg = hangQuat(h, this.hangTilt.update(pose.hand.tilt ?? 0, sampleTime));
        this.qHang.q = qg;
      } else qg = this.qHang.update(nearestFace(pose.hand.qHang, this.qHang.q), sampleTime, pose.hand.confidence ?? 1);
      if (this.rigid) {
        if (!this.offset && ++this.grabSamples >= GRAB_SAMPLES) this.offset = quatMul(quatConj(qh), qg);
        quat = this.offset ? quatMul(qh, this.offset) : qg;
      } else quat = qg; // handle locked to the knuckle line, the bag below it
    } else if (this.pose?.quat && sampleTime - this.handSeenAt < HAND_MISS_HOLD_SECONDS) {
      quat = this.pose.quat; // hand model missed a frame: hold the orientation
    } else {
      this.offset = null;
      this.grabSamples = 0;
      this.qHand.reset();
      this.qHang.reset();
      this.hangTurn.reset();
      this.turning = 0;
      this.wrist = null;
      this.hangTilt.reset();
      this.headings = [];
      this.heading = null;
    }
    if (pose.hand) this.handSeenAt = sampleTime;
    this.pose = {
      ...pose, pivot, yaw, roll, yawSmoothed: true, quat,
      bagTop: { x: pivot.x, y: pivot.y + pose.handleHeight * pose.ppm },
    };
    return this.visibleAt(t);
  }

  /** 1 for a hand at rest, toward 0 as its wrist moves faster (WRIST_V0). */
  stillness({ wrist, palm }, t) {
    if (!wrist || !(palm > 0)) return 1;
    const w = this.wrist;
    if (!w || !(t > w.t)) {
      if (!w) this.wrist = { x: wrist.x, y: wrist.y, t, v: 0 };
      return 1 / (1 + ((this.wrist.v / WRIST_V0) ** 2));
    }
    const dt = t - w.t;
    const v = Math.hypot(wrist.x - w.x, wrist.y - w.y) / dt / palm;
    this.wrist = { x: wrist.x, y: wrist.y, t, v: w.v + (v - w.v) * (1 - Math.exp(-dt / WRIST_TAU)) };
    return 1 / (1 + ((this.wrist.v / WRIST_V0) ** 2));
  }

  /**
   * The knuckle line's turn for the bag, unwrapped (it may pass ±90°: the
   * bag past side-on): the reading as the line nearest the current turn,
   * then the median of the last 3 (one wild reading dropped). A reading of
   * confidence < 0.3 (a near-vertical knuckle line, a fast-moving hand) says
   * nothing about the turn: the last one is kept.
   */
  hangHeading({ heading, confidence = 1 }) {
    if (this.heading != null && confidence < 0.3) return this.heading;
    const near = (c, u) => c + Math.PI * Math.round((u - c) / Math.PI);
    const U = this.heading;
    let pick = heading;
    if (U != null) {
      // The reading as the line nearest the current turn: at camera rate the
      // hand turns well under 90° a frame, so this follows it on past side-on.
      let d = heading - U;
      d -= Math.PI * Math.round(d / Math.PI);
      // About 90° away both ways are alike: on the way it was going.
      if (Math.abs(d) > Math.PI / 2 - TIE && this.turning && Math.sign(d) !== Math.sign(this.turning)) d += Math.sign(this.turning) * Math.PI;
      pick = U + d;
    }
    this.headings.push(pick);
    if (this.headings.length > 3) this.headings.shift();
    const sorted = this.headings.map((x) => near(x, pick)).sort((x, y) => x - y);
    const next = sorted[Math.floor(sorted.length / 2)];
    if (U != null && Math.abs(next - U) > 1e-3) this.turning = next - U;
    this.heading = next;
    return this.heading;
  }

  filterRotation({ yaw, roll }, t) {
    return { yaw: this.yaw.update(yaw, t), roll: this.roll.filter(roll, t) };
  }

  visibleAt(t) {
    return this.pose && t - this.seenAt < HOLD_SECONDS ? this.pose : null;
  }
}
