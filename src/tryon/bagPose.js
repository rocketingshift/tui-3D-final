// Where a bag hangs on the body, from the pose rig.
//
// Pure maths, no rendering: given the body rig (pixel coordinates, see
// buildRig in rig.js) and a carry style, return the point the bag hangs from
// (the pivot), how far below it the bag's top sits, the scale in pixels per
// metre, the bag's yaw, and where each end of the strap goes.
//
// Image coordinates: x right, y down. rig.L is the image-left side, which is
// the person's right side when they face the camera.

import { handGrip, handRotation } from './handCarry.js';
import { handFrame, handCapsules } from './handTracking.js';

export const CARRY_STYLES = ['shoulder', 'crossbody', 'hand'];

// Average adult body sizes in metres, used to turn pixels into real-world
// size so the bag is drawn true to scale:
//  - distance between the two shoulder joints
//  - torso length, shoulder line to hip line
export const SHOULDER_SPAN_M = 0.34;
export const TORSO_M = 0.48;

/**
 * Pixels per metre at body depth. Both measures can only get shorter when the
 * body turns or leans (foreshortening), never longer, so the larger one is the
 * better estimate: shoulders for a person facing the camera, torso for a
 * person turned sideways (where the shoulders overlap in the image).
 */
export function pixelsPerMetre(rig) {
  const fromShoulders = rig.shoulderPx / SHOULDER_SPAN_M;
  if (rig.hipsEstimated) return fromShoulders; // hips were guessed from the shoulders
  const torsoPx = Math.hypot(rig.hMid.x - rig.sMid.x, rig.hMid.y - rig.sMid.y);
  return Math.max(fromShoulders, torsoPx / TORSO_M);
}

/**
 * Body scale over time (live video).
 *
 * Why: in the user's clip the hips sat at the bottom edge of the picture; their
 * visibility hovered at the cutoff and buildRig guessed them from the shoulders
 * in 36 % of frames. Each switch changed the scale's source, and turned 50° the
 * shoulder span is foreshortened: 987 -> 494 -> 1126 px/m in 0.2 s (the bag
 * halved and popped back).
 *
 * How: with real hips, follow pixelsPerMetre and learn the ratio of it to the
 * shoulder-only estimate (its minimum: the view nearest the front; a turn only
 * raises it). With guessed hips, hold the last scale: shoulder estimate x ratio
 * is a lower bound (a turn shrinks the span, never grows it), so stepping
 * closer still grows the bag at once; the held value drifts to that bound over
 * `tau` seconds, so stepping back shrinks it too.
 */
const MAX_SHRINK_PER_S = 0.35; // log scale per second

export class ScaleTracker {
  constructor({ tau = 6 } = {}) {
    this.tau = tau;
    this.reset();
  }

  reset() {
    this.ppm = null;
    this.ratio = null;
    this.t = null;
  }

  update(rig, t) {
    const prev = this.ppm;
    const v = this.follow(rig, t);
    // Shrink no faster than stepping back (~30 %/s): turning side-on, the pose
    // collapsed for a second (laptop clip 2026-12-03: 700 -> 260 px/m, the bag
    // shrank to a third). Growing (stepping closer) stays immediate.
    const dt = this.dtLast;
    if (prev != null && dt > 0 && dt <= 1 && v < prev) this.ppm = Math.max(v, prev * Math.exp(-MAX_SHRINK_PER_S * dt));
    return this.ppm;
  }

  follow(rig, t) {
    const raw = pixelsPerMetre(rig);
    const fromShoulders = rig.shoulderPx / SHOULDER_SPAN_M;
    const dt = this.t == null ? Infinity : t - this.t;
    const fresh = !(dt > 0) || dt > 1; // first frame, or tracking was lost
    this.t = t;
    this.dtLast = dt;
    const a = 1 - Math.exp(-dt / this.tau);
    if (!rig.hipsEstimated) {
      const r = raw / fromShoulders;
      this.ratio = fresh || this.ratio == null ? r : Math.min(r, this.ratio + a * (r - this.ratio));
      return (this.ppm = raw);
    }
    if (fresh || this.ppm == null) {
      this.ratio = null;
      return (this.ppm = raw);
    }
    const lower = fromShoulders * (this.ratio ?? 1);
    return (this.ppm = Math.max(lower, this.ppm + a * (lower - this.ppm)));
  }
}

// Distances in metres, tuned for a small shoulder bag (~25 x 18 cm).
export const TUNE = {
  strapOnShoulder: 0.035, // strap rests on top of the shoulder, above the joint
  strapInward: 0.04, // ...and a little toward the neck
  strapBackOut: 0.025, // shoulder carry: back half of the strap goes behind the shoulder's outer edge
  strapBackUp: 0.02,
  shoulderDrop: 0.3, // shoulder carry: top of shoulder -> top of bag
  bagHalfHeight: 0.09, // used to find the torso edge at the bag's middle
  // Torso side edge, relative to the joints: under the arm it is inside the
  // shoulder joint; at the hips it is outside the hip joint.
  armpitIn: 0.03,
  hipOut: 0.07,
  shoulderBagOut: 0.01, // bag centre at the torso edge: its inner half rests on the hip, the outer half hangs beside it
  crossbodyAboveHip: 0.13, // crossbody: bag top sits above the hip joint
  crossbodyIn: 0.03, // ...pulled slightly toward the body centre
  outwardYaw: (10 * Math.PI) / 180, // crossbody: bag front turns a little away from the body
  maxBodyYaw: (50 * Math.PI) / 180,
  // Shoulder carry and the hand fallback turn outward from the chest.
  carryYaw: (45 * Math.PI) / 180,
  // Shoulder bag at rest: bottom pushed outward by the hip, in the body's plane.
  restTilt: (8 * Math.PI) / 180,
};

const add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y });
const lerp = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const handJoints = (rig, side) => rig?.[side] || (side === 'left' ? rig?.R : rig?.L);

/**
 * x of the torso's outer edge at height y on one side, from the joints:
 * a straight line from under the armpit to the side of the hips.
 */
export function torsoEdgeX(side, outwardSign, ppm, y) {
  const top = { x: side.s.x - outwardSign * TUNE.armpitIn * ppm, y: side.s.y };
  const bot = { x: side.h.x + outwardSign * TUNE.hipOut * ppm, y: side.h.y };
  const t = clamp((y - top.y) / ((bot.y - top.y) || 1), 0, 1.3);
  return top.x + (bot.x - top.x) * t;
}

/** Hand carry: is the carrying hand (on the person's `side`) outside the picture? */
export function handOutOfView(rig, frame, margin = 0.01, side = 'right') {
  const w = handJoints(rig, side)?.w;
  if (!w) return false;
  const m = margin * frame.width;
  return w.x < m || w.x > frame.width - m || w.y < m || w.y > frame.height - m;
}

/**
 * Body yaw (turn left/right) from MediaPipe's per-landmark depth.
 * 0 = facing the camera. Positive = the image-right shoulder is further away.
 * Returns 0 when depth is missing.
 */
export function bodyYaw(landmarks, frame) {
  const a = landmarks?.[12];
  const b = landmarks?.[11];
  if (!a || !b || a.z == null || b.z == null) return 0;
  // MediaPipe z uses roughly the same scale as x (normalised by image width).
  const left = a.x <= b.x ? a : b;
  const right = left === a ? b : a;
  const dx = (right.x - left.x) * frame.width;
  const dz = (right.z - left.z) * frame.width;
  if (Math.abs(dx) < 1e-6) return 0;
  return clamp(Math.atan2(dz, dx), -TUNE.maxBodyYaw, TUNE.maxBodyYaw);
}

/**
 * @param rig       result of buildRig (pixel coordinates), or null
 * @param landmarks the (smoothed) landmarks the rig came from, for depth
 * @param carry     'shoulder' | 'crossbody' | 'hand'
 * @param frame     { width, height } of the image
 * @param opts.scale  extra bag size factor (slider), default 1
 * @param opts.handleHeight  for a bag with a top handle: handle top above the
 *                    bag's origin, in metres. Hand carry then holds the handle.
 * @param opts.side   'right' | 'left': the person's side the bag is carried on
 *                    (shoulder / hip / hand). Fixed to the body: it does not
 *                    change when the person turns their back to the camera.
 * @param opts.ppm    body scale in px/m (ScaleTracker, live video); default pixelsPerMetre(rig)
 * @param opts.body   body frame from buildBodyFrame (bodyFrame.js), or null.
 *                    With it the bag turns with the torso and gets a depth.
 * @param opts.handRig  rig from the raw image landmarks for the hand filter
 * @param opts.worldLandmarks  3D landmarks for the hand's orientation
 * @returns pose in image pixels, or null if the body is not usable
 */
export function bagPose(rig, landmarks, carry, frame, {
  scale = 1, handleHeight = 0, handMargin = 0.01, side = 'right', body = null, ppm: ppmIn = null,
  handRig = rig, worldLandmarks = null, hand = null, handOnly = false,
} = {}) {
  // Hand carry with the hand model (bagHand.js): the hand alone places, turns
  // and sizes the bag, with or without the body in view.
  const byHand = carry === 'hand' && !!hand;
  if (!rig && !byHand) return null;
  const ppm = byHand && hand.ppm > 0 ? hand.ppm : ppmIn ?? pixelsPerMetre(rig);
  if (!(ppm > 30)) return null; // body too small (or no usable size)
  const m = (metres) => metres * ppm;
  const centreX = rig ? rig.sMid.x : null;
  // "Outward" for the image-left side is -x. Soft, not a sign: in profile the
  // shoulders (and hips) overlap and a sign flipped with a few px of noise,
  // sliding the bag ~10 cm across the hip. Full outward once the side is
  // 5 cm out from the middle (frontal: shoulder + hip ~27 cm).
  const outward = (side) => {
    const d = side.s.x - centreX + (rig.hMid && side.h ? side.h.x - rig.hMid.x : 0);
    return clamp(d / (0.05 * ppm), -1, 1);
  };

  side = side === 'left' ? 'left' : 'right';
  // Rigs built before person sides existed (tests, mannequin) fall back to image sides.
  const near = rig && ((side === 'left' ? rig.left : rig.right) || (side === 'left' ? rig.R : rig.L));
  const far = rig && ((side === 'left' ? rig.right : rig.left) || (side === 'left' ? rig.L : rig.R));
  // three.js yaw: + turns the bag's front toward image-right. The body frame's
  // yaw is + when the chest turns toward image-left, hence the minus.
  // Outward turn (bag front a little away from the body) is a turn in the
  // body's own frame: toward the person's right for a bag on the right.
  const sideSign = side === 'right' ? -1 : 1;
  // The bag turns rigidly with the torso, its front turned outward: a little
  // for a crossbody bag on the front of the hip, `carryYaw` (45°) for a
  // shoulder or hand bag hanging at the side. (It used to be turned to face the
  // camera whenever its side did: yaw -1..-10° in every pose of the user's
  // clip, a flat picture that never turned. Rigid at 10° it went edge-on, a
  // sliver, in profile.)
  const yawFor = (outwardRad) => {
    const torso = body ? -body.yaw : bodyYaw(landmarks, frame); // three.js sense
    return torso + sideSign * outwardRad;
  };
  // Where the bag sits on the body in metres (world landmarks), for depth.
  const anchorOn = (offsets) => {
    if (!body) return null;
    const h = body.world(side === 'right' ? 24 : 23);
    if (!h) return null;
    const out = side === 'right' ? -1 : 1; // the person's left is +across
    const p = [...h];
    for (const [axis, k] of offsets) {
      const a = axis === 'across' ? body.across.map((c) => c * out) : body[axis];
      for (let i = 0; i < 3; i++) p[i] += a[i] * k;
    }
    return p;
  };
  // yawSmoothed: the body frame's yaw is already smoothed (YawTracker); smoothing
  // it again made the bag lag the torso by up to 70° in a turn.
  const depthInfo = (a3) => ({ side, yawSmoothed: !!body, anchor3d: a3, bagDepth: a3 && body ? body.depth(a3) : null });
  const onShoulder = (side) =>
    add(add(side.s, { x: 0, y: -m(TUNE.strapOnShoulder) }), { x: -outward(side) * m(TUNE.strapInward), y: 0 });

  const style = CARRY_STYLES.includes(carry) ? carry : 'shoulder';

  if (style === 'shoulder') {
    const top = onShoulder(near);
    // The bag rests against the side of the torso (not at a fixed distance from
    // the shoulder), so it stays on the body whatever the arm is doing.
    const bagTopY = top.y + m(TUNE.shoulderDrop);
    const edge = torsoEdgeX(near, outward(near), ppm, bagTopY + m(TUNE.bagHalfHeight));
    const bagTop = { x: edge + outward(near) * m(TUNE.shoulderBagOut), y: bagTopY };
    // At rest the bag does not hang plumb: it hangs from the strap on top of
    // the shoulder and rests on the hip, which is further out, so its bottom is
    // pushed outward. A fixed tilt in the body's own (frontal) plane, seen at
    // the body's turn: full facing the camera, 0 in profile, mirrored with the
    // back turned. (From the 2D strap angle it jumped -3..-15° with the stance
    // and flipped inward mid-turn.) Without a body frame: outward() fades to 0
    // in profile and flips with the back turned too.
    const roll = body
      ? sideSign * Math.atan(Math.tan(TUNE.restTilt) * Math.cos(body.yaw))
      : outward(near) * TUNE.restTilt;
    return {
      carry: style,
      ppm: ppm * scale,
      ppmBody: ppm,
      pivot: top,
      bagTop,
      roll,
      yaw: yawFor(TUNE.carryYaw),
      ...depthInfo(anchorOn([['across', 0.08], ['up', 0.08]])),
      swing: 0.4, // resting against the hip: some sway, not free swinging
      // The strap lies across the top of the shoulder: the front half ends on
      // its inner side, the back half tucks behind its outer edge. (Both ends
      // at one point drew a sharp tent shape on the shoulder.)
      strap: { inner: [top], outer: [{ x: near.s.x + outward(near) * m(TUNE.strapBackOut), y: near.s.y - m(TUNE.strapBackUp) }] },
      centreX,
    };
  }

  if (style === 'crossbody') {
    const hipY = near.h.y - m(TUNE.crossbodyAboveHip);
    const bagTop = { x: lerp(near.h, rig.hMid, 0.15).x - outward(near) * m(TUNE.crossbodyIn), y: hipY };
    const farTop = onShoulder(far);
    // Strap crosses the chest to the far shoulder; the other end runs up the
    // near side and disappears behind the back.
    const behind = lerp(near.s, near.h, 0.5);
    return {
      carry: style,
      ppm: ppm * scale,
      ppmBody: ppm,
      pivot: bagTop, // sways about its own top, not the far shoulder
      bagTop,
      roll: 0, // the strap pulls it toward the far shoulder; no hip under it
      yaw: yawFor(TUNE.outwardYaw * 0.4),
      ...depthInfo(anchorOn([['fwd', 0.1], ['up', 0.08]])),
      swing: 0.25, // resting against the body: little sway
      // Taut strap: straight from the bag's anchor to the far shoulder (the
      // renderer adds a slight sag). A mid point here bent it into an S.
      strap: { inner: [farTop], outer: [behind] },
      centreX,
    };
  }

  // The visible wrist and fingers determine the grip, even when the elbow is bent.
  // With the hand model's 21 joints (handTracking.js) the grip is the fist
  // and the bag turns rigidly with the hand; else the pose model's hand points.
  const hf = hand ? handFrame(hand.image, hand.world, side) : null;
  // handOnly: the hand model is running and has not got the hand: no bag (the
  // pose model's hand may be the other one: it swaps sides when turned).
  if (!hf && (handOnly || !rig || handOutOfView(handRig, frame, handMargin, side))) return null;
  const poseGrip = rig ? handGrip(handJoints(handRig, side), ppm) : null; // the pose model's guess
  const pivot = hf?.grip ?? poseGrip;
  if (!pivot) return null;
  const rotation = rig ? handRotation(landmarks, worldLandmarks, frame, ppm, side, yawFor(0)) : null;
  // Models without a handle are held directly at the top of the bag body.
  const drop = handleHeight * ppm * scale;
  return {
    carry: style,
    hold: 'hand',
    handleHeight,
    handRotation: !!rotation,
    hand: hf,
    handCaps: hf ? handCapsules(hand.image, ppm) : null,
    ppm: ppm * scale,
    ppmBody: ppm,
    pivot,
    poseGrip,
    bagTop: { x: pivot.x, y: pivot.y + drop },
    roll: rotation?.roll ?? 0,
    yaw: rotation?.yaw ?? yawFor(TUNE.carryYaw),
    ...depthInfo(body?.world(side === 'right' ? 16 : 15) ?? null),
    swing: 0,
    strap: null,
    centreX: centreX ?? pivot.x,
    handState: hand?.state ?? null,
  };
}

/**
 * Second smoothing stage on the bag itself (the landmarks are already
 * smoothed): steadies position, size and turn so the bag does not shimmer,
 * while still following quick moves (One Euro filter).
 */
const JUMP_M = 0.5; // pivot moved more than this in one frame
const JUMP_SCALE = Math.log(1.15); // or body size changed by more than 15%

export class PoseSmoother {
  /**
   * @param opts.prefiltered  the poses come from landmarks that are already
   *   smoothed (LandmarkSmoother): then the bag's position is not smoothed
   *   again — a second stage doubled the lag (~70 -> ~135 ms at a slow sway).
   *   Size, offset from the pivot and the 2D-fallback yaw are still smoothed.
   */
  constructor(OneEuro, { prefiltered = false } = {}) {
    this.OneEuro = OneEuro;
    this.prefiltered = prefiltered;
    this.reset();
  }
  reset() {
    this.f = null;
    this.lastT = null;
    this.carry = null;
    this.side = null;
    this.last = null;
    this.jumped = false;
  }
  smooth(pose, t) {
    if (!pose || t == null) return pose;
    // A jump (video cut, person re-entering the frame, tracking glitch): snap
    // to the new pose instead of gliding across the image.
    const jumped =
      this.last &&
      (Math.hypot(pose.pivot.x - this.last.pivot.x, pose.pivot.y - this.last.pivot.y) / pose.ppmBody > JUMP_M ||
        Math.abs(Math.log(pose.ppmBody / this.last.ppmBody)) > JUMP_SCALE);
    this.last = pose;
    this.jumped = !!jumped;
    if (this.f == null || jumped || this.carry !== pose.carry || this.side !== pose.side || t - this.lastT > 0.5) {
      const E = this.OneEuro;
      this.f = {
        px: new E({ minCutoff: 1.0, beta: 0.02 }),
        py: new E({ minCutoff: 1.0, beta: 0.02 }),
        ox: new E({ minCutoff: 0.6, beta: 0.01 }), // bag offset from the pivot
        oy: new E({ minCutoff: 0.6, beta: 0.01 }),
        ppm: new E({ minCutoff: 0.3, beta: 0 }), // size changes slowly
        yaw: new E({ minCutoff: 0.5, beta: 0 }),
      };
      this.carry = pose.carry;
      this.side = pose.side;
    }
    this.lastT = t;
    const f = this.f;
    const fp = { x: f.px.filter(pose.pivot.x, t), y: f.py.filter(pose.pivot.y, t) };
    const pivot = this.prefiltered ? { ...pose.pivot } : fp;
    const off = { x: f.ox.filter(pose.bagTop.x - pose.pivot.x, t), y: f.oy.filter(pose.bagTop.y - pose.pivot.y, t) };
    const k = f.ppm.filter(pose.ppm, t) / pose.ppm;
    return {
      ...pose,
      pivot,
      bagTop: add(pivot, off),
      ppm: pose.ppm * k,
      ppmBody: pose.ppmBody * k,
      yaw: pose.yawSmoothed ? (f.yaw.filter(pose.yaw, t), pose.yaw) : f.yaw.filter(pose.yaw, t),
    };
  }
}

/** Flip a pose horizontally (for a mirrored, selfie-style display). */
export function mirrorPose(pose, width) {
  if (!pose) return pose;
  const fx = (p) => ({ x: width - p.x, y: p.y });
  return {
    ...pose,
    pivot: fx(pose.pivot),
    bagTop: fx(pose.bagTop),
    yaw: -pose.yaw,
    roll: -(pose.roll || 0),
    centreX: width - pose.centreX,
    strap: pose.strap && { inner: pose.strap.inner.map(fx), outer: pose.strap.outer.map(fx) },
  };
}

/**
 * Bag sway: a damped pendulum hanging from the pivot, pushed by the pivot's
 * sideways acceleration. Call step() once per frame; angle is in radians,
 * positive = bag swings toward +x (image right).
 */
export class Pendulum {
  constructor({ length = 0.3, damping = 7, maxAngle = 0.3 } = {}) {
    this.length = length;
    this.damping = damping;
    this.maxAngle = maxAngle;
    this.reset();
  }
  reset() {
    this.angle = 0;
    this.vel = 0;
    this.prev = null; // {x, t}
    this.prevV = 0;
  }
  /** @param x pivot x in metres, t in seconds */
  step(x, t) {
    if (this.prev == null || t - this.prev.t > 0.25 || t <= this.prev.t) {
      this.prev = { x, t };
      this.prevV = 0;
      return this.angle;
    }
    const dt = t - this.prev.t;
    const v = (x - this.prev.x) / dt;
    const a = clamp((v - this.prevV) / dt, -40, 40); // pivot acceleration, m/s^2
    this.prev = { x, t };
    this.prevV = v;
    const g = 9.81;
    const n = Math.max(1, Math.ceil(dt / 0.008));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      // A pivot accelerating to +x leaves the bag behind, so it swings to -x.
      const acc = -(g / this.length) * Math.sin(this.angle) - this.damping * this.vel - (a / this.length) * Math.cos(this.angle);
      this.vel += acc * h;
      this.angle = clamp(this.angle + this.vel * h, -this.maxAngle, this.maxAngle);
    }
    return this.angle;
  }
}

/**
 * Share (0..1) of the bag body's height that is inside the picture. A phone
 * held at arm's length shows head and chest only: the bag then hangs below
 * the frame and the shopper needs to be told to step back.
 * @param bodyDropM height of the bag body below its top (metres)
 */
export function bagInView(pose, bodyDropM, frame) {
  if (!pose) return 0;
  const top = pose.bagTop.y;
  const bottom = top + bodyDropM * pose.ppm; // pose.ppm includes the bag size slider
  const h = bottom - top;
  if (!(h > 0)) return 1;
  const vis = Math.min(bottom, frame.height) - Math.max(top, 0);
  return Math.max(0, Math.min(1, vis / h));
}
