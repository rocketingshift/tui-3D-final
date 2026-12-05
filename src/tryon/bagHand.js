// Hand carry, hand first: the carrying hand is tracked as an object of its own.
//
// Why (user's laptop screen recording 2026-12-03 08:45): the bag followed the
// pose model's idea of the carrying hand.
// - Side-on with the arm toward the camera, the head left the picture and the
//   pose model lost the body for seconds (its detector needs the face). The
//   hand model was then not run at all, so the bag vanished although the fist
//   was big and clear in the picture.
// - The crop for the hand model was sized from the body scale, which
//   collapses side-on; the hand near the camera did not fit in it.
// - After a turn the pose model swapped left and right (body yaw -120° while
//   facing the camera), and after a hand crossing the bag stayed on the
//   other hand (16-28 s: turned with the left side to the camera, the near
//   hand was the LEFT one and the bag went onto it).
// - The bag's size came from the body (shoulders / torso), which shrinks
//   side-on: a third of its size in profile.
//
// How (detect-and-track, as trackers for hands and faces do):
// - identity by the hand model's left/right label (HAND_LABEL), and by
//   continuity: a constant-velocity prediction of where the hand is now and
//   a gate around it; a detection outside the gate, or labelled the other
//   side, is not this hand;
// - found again anywhere by its label; among several, at the pose model's
//   hand (body front-on) or where it was lost a moment ago;
// - misses: the bag follows the pose model's hand for that side plus the
//   fist's offset from it (learnt while both are seen), or with no body it
//   stays where the hand was lost, for holdMs; then it is hidden. It no
//   longer runs on along the hand's last motion: on the user's clip of
//   2026-12-03 14:51 that overshot by up to 120 px and the bag jumped back
//   when the hand was found again (the renderer glides that jump now);
// - the crop for the hand model is placed and sized from the hand itself
//   while it is followed, so the body is not needed then;
// - the bag's scale comes from the hand's own size (palm in 3D), calibrated
//   against the body while the body is seen front-on: steady side-on, and
//   bigger as the hand comes toward the camera, as a real bag would be.

// MediaPipe's left/right label for the person's hand in an unmirrored camera
// frame: the person's own hand. User's clip: front-on, both hands seen, 9 in
// 10 agree with their places; side-on (16-23 s, face and chest toward
// image-left, so the left side toward the camera) the near hand read 'Left'
// 0.99, which it was. (An earlier reading of that clip took it for the right
// hand and the label for flipped: the bag followed the wrong hand.)
export const HAND_LABEL = { right: 'Right', left: 'Left' };

const GRIP_JOINTS = [5, 6, 9, 10, 13, 14, 17, 18];
const PALM_PAIRS = [[0, 5], [0, 9], [0, 17], [5, 17]];
// Mean length of PALM_PAIRS in metres for an adult hand (calibrated against the
// body while it is seen front-on: calibrate()).
export const PALM_M = 0.08;

export const TRACK = {
  gate: 1.6, // palm lengths around the predicted grip a detection must fall in
  gateGrowMs: 40, // ...plus one palm length per this many ms without the hand
  gateMax: 5,
  acquirePoseM: 0.3, // found: within this (m) of the pose model's hand for the bag's side
  regainM: 0.25, // or within this (m) of where it was lost...
  regainGrowM: 0.25, // ...growing by this per second (m/s)...
  regainMaxM: 0.6,
  regainMs: 5000, // ...for this long
  coastMs: 400, // 'coast' (then 'hold'): debug only
  holdMs: 1000, // with nothing to follow, the bag stays where the hand was lost this long (user: "sao lại biến mất")
  poseNearM: 0.15, // while seen: a pose model hand point this near the fist gives the fist's offset from it
  // While missed: the pose hand point must be this near where the bag was
  // last placed to be followed, growing with the time since (the hand moved
  // on: e2e, 46 misses had it 0.2-0.6 m away and the bag stood still instead).
  poseFollowM: 0.2,
  poseFollowGrowM: 2, // m/s
  poseFollowMaxM: 0.6,
  // ...and no hand labelled the other side within this many palms of where the
  // bag would be: side-on both pose hands sit on the near (other) hand while
  // the carrying one is hidden (user clip 08:45, 16-23 s: following them put
  // the bag on the left hand 68 frames). The bag is held instead; if that
  // hand stays where the bag is held for otherHandMs, it is hidden. (One
  // or two frames: often this very hand, labelled wrong; dropping on those
  // lost the hand 87 times in that clip. 4 frames: the bag blinked out for
  // 0.1-0.5 s with both hands near each other, user live test 2026-12-04:
  // "bị mất 1 lúc rồi hiện lại"; 5 of 7 short hides on the e2e clips.)
  otherHandPalms: 2,
  otherHandMs: 500,
  velTauMs: 100, // the predicted motion fades out with this time constant (a lost hand rarely keeps going)
  vMax: 2.5, // m/s: a hand carrying a bag; a faster 'move' is a bad read (user clip 51.3 s overshot onto the chest)
  sizeJump: 0.45, // |log(size ratio)| above this: not the same hand (or a bad read)
  cropPalms: 6, // crop side, in palm lengths
  cropMinFrac: 0.2, // ...at least this share of the frame's shorter side...
  cropBodyM: 0.4, // ...and this (m) at the body's scale when it is in view: a hand first seen in part
  // (peeking out from behind the body, user clip 19.9 s) read small, its crop then cut the whole hand
  // off and it read small again (17 px for a 50 px palm)
  poseCropM: 0.64, // first search around the pose model's hand: crop side (m)
  fullEveryMs: 200, // whole-frame search at most this often while a hand is followed (crop missed)...
  // ...and this often once it has been missed for missedFullMs: a hand swung
  // out of the crop was searched for once in 200 ms (user clip 2026-12-03
  // 18:04: 234 frames with the hand out of the crop and no search).
  fullEveryMissedMs: 66,
  missedFullMs: 60,
  // Missed this long: a hand labelled the bag's side this surely anywhere in
  // the picture is taken (relocate(); the renderer slides the bag there). The gate only
  // grows to gateMax: a hand swung further during a miss was turned away
  // while the bag waited (same clip: 45 such whole-frame finds).
  relocateMs: 100,
  labelRelocate: 0.85,
  // Which hand it is: MediaPipe's handedness label (P(bag's side) = c.mine),
  // right front-on and side-on in the user's clip (16-28 s: the hand near the
  // camera was the left one, labelled so, and the bag went onto it).
  labelFind: 0.7, // found: labelled the bag's side at least this surely
  labelReject: 0.4, // followed: never a hand labelled the other side more surely than 0.6 (0.77 was taken: user clip 59.0 s)
  labelCost: 2, // two hands in reach: palm lengths one wrong label costs
  labelDrop: 0.5, // followed hand's label average under this (after 5 frames): the other hand
  findSize: 1.8, // found: palm not this many times smaller than the hand lately (e2e on the user's clip: a 13 px 'hand' vs 45;
  // bigger is fine: a hand coming toward the camera grows fast, arm forward 28-41 s)...
  findSizeMs: 10000, // ...seen within this long
  findPalmM: [0.5, 2], // ...and, body front-on, palm / body scale within these times the palm size
};

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
/**
 * The crop and the whole frame read one hand: their labels averaged into both
 * (user clip 16.3 s: the left hand read 'Right' 0.65 in the crop and 'Left'
 * 1.0 on the whole frame; the crop's label alone put the bag on it).
 */
function agreeLabels(cands) {
  for (const a of cands) {
    if (a.src !== 'crop') continue;
    for (const b of cands) {
      if (b.src !== 'full' || Math.hypot(a.grip.x - b.grip.x, a.grip.y - b.grip.y) > 0.6 * Math.min(a.len, b.len)) continue;
      a.mine = b.mine = (a.mine + b.mine) / 2;
    }
  }
}
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** Palm size in pixels from image landmarks with depth (z in pixels): the same however the hand turns. */
export function palmPx(image) {
  let s = 0;
  for (const [a, b] of PALM_PAIRS) s += Math.hypot(image[a].x - image[b].x, image[a].y - image[b].y, (image[a].z ?? 0) - (image[b].z ?? 0));
  return s / PALM_PAIRS.length;
}

/**
 * How closed the hand is, from image landmarks with depth: fingertip-to-wrist
 * over knuckle-to-wrist, averaged over the four fingers (3D, so the same
 * however the hand turns). A fist ~1, an open hand ~1.8.
 */
export function curlOf(image) {
  const d = (a, b) => Math.hypot(image[a].x - image[b].x, image[a].y - image[b].y, (image[a].z ?? 0) - (image[b].z ?? 0));
  let s = 0;
  for (const [tip, mcp] of [[8, 5], [12, 9], [16, 13], [20, 17]]) s += d(tip, 0) / Math.max(1e-6, d(mcp, 0));
  return s / 4;
}

export function gripOf(image) {
  let x = 0;
  let y = 0;
  for (const i of GRIP_JOINTS) {
    x += image[i].x;
    y += image[i].y;
  }
  return { x: x / GRIP_JOINTS.length, y: y / GRIP_JOINTS.length };
}

/**
 * What the pose model says about the hands, for finding the carrying hand.
 * @param armRig  buildRig of this frame's raw landmarks
 * @param ppm     body scale (px/m) or null
 * @param fresh   the pose is from this frame (or recent)
 */
export function poseHint(armRig, side, ppm, fresh, { frontal = false, hipsOk = false } = {}) {
  const at = (j) => (j?.w ? (j.k?.ok ? j.k : j.w) : null);
  const mine = at(armRig?.[side]);
  if (!mine) return null;
  const other = at(armRig?.[side === 'left' ? 'right' : 'left']);
  const j = armRig[side];
  const o = armRig[side === 'left' ? 'right' : 'left'];
  return {
    hand: { x: mine.x, y: mine.y }, ok: !!j.w.ok,
    other: other ? { x: other.x, y: other.y } : null, otherOk: !!o?.w?.ok,
    ppm: ppm > 0 ? ppm : null, fresh: !!fresh, frontal, hipsOk, hipY: armRig.hMid?.y ?? null,
  };
}

/**
 * Can the pose model's left and right be trusted? Body front-on (yaw from
 * bodyFrame.js, unwrapped) AND its right shoulder on the image-left of its
 * left one by most of a shoulder width, as for a person facing the camera.
 * (User clip 49-50 s: wrapped yaw -12° but the sides swapped, the right wrist
 * on the left hand; side-on and from behind the order says nothing.)
 */
export function frontalBody(body, rig, ppm, maxDeg = 35) {
  if (!body || !Number.isFinite(body.yaw) || !rig?.right?.s || !rig?.left?.s || !(ppm > 0)) return false;
  if (Math.abs(Math.atan2(Math.sin(body.yaw), Math.cos(body.yaw))) >= (maxDeg * Math.PI) / 180) return false;
  return rig.left.s.x - rig.right.s.x > 0.6 * 0.34 * ppm; // SHOULDER_SPAN_M
}

/** Does the crop result hold a hand where the track expects one (crop units)? The worker asks before searching the whole frame. */
/**
 * A HandLandmarker result as plain data (it crosses from the worker), with
 * each hand's left/right label: { landmarks, worldLandmarks, handedness:
 * [{ label, score }] } (BagHandTracker.update takes this).
 */
export function handResult(r) {
  if (!r) return null;
  const plain = (list) => list.map((p) => ({ x: p.x, y: p.y, z: p.z }));
  return {
    landmarks: (r.landmarks || []).map(plain),
    worldLandmarks: (r.worldLandmarks || []).map(plain),
    handedness: (r.handedness || r.handednesses || []).map((c) => (c?.[0] ? { label: c[0].categoryName, score: c[0].score } : null)),
  };
}

/**
 * What the hand model is asked to do on this frame, from a plan(): the crop,
 * and the whole frame 'always' (nothing to crop around), 'ifMissed' (only if
 * the crop has no hand where expected) or not at all.
 */
export function wholeFrameNeeded(plan, cropRes) {
  if (!plan?.full) return false;
  return plan.full === 'always' || !cropHasExpected(cropRes, plan.expect);
}

export function cropHasExpected(res, expect) {
  if (!res?.landmarks?.length || !expect) return false;
  return res.landmarks.some((lm, k) => {
    // A hand surely labelled the other side is not the one looked for (user
    // clip 08:45, 48 s: the crop sat on the left hand where the right one was
    // lost, and the whole frame was never searched for the right one).
    const h = res.handedness?.[k];
    if (expect.label && h?.label && h.label !== expect.label && h.score > 0.6) return false;
    let x = 0;
    let y = 0;
    for (const i of GRIP_JOINTS) {
      x += lm[i].x;
      y += lm[i].y;
    }
    return Math.hypot(x / GRIP_JOINTS.length - expect.x, y / GRIP_JOINTS.length - expect.y) <= expect.r;
  });
}

export class BagHandTracker {
  constructor({ side = 'right', ...tune } = {}) {
    this.tune = { ...TRACK, ...tune };
    this.palmM = PALM_M;
    this.reset(side);
  }

  reset(side = this.side) {
    this.side = side;
    this.track = null;
    this.box = null;
    this.lastFullMs = -1e9;
    this.lost = null; // where and when the followed hand was lost: { p, ppm, tMs }
    this.lenRef = null; // the followed hand's palm (px) lately: { len, tMs }, kept after it is lost
    this.last = null; // debug: what happened on the last update
    this.reloc = null; // a hand to relocate to, seen once: { grip, tMs }
    this.pendingPose = null; // updateEarly() took a hand; its frame's pose to come: { c, tMs }
  }

  /** May the whole-frame search run now? (always when nothing is tracked) */
  fullDue(tMs) {
    const T = this.tune;
    if (!this.track) return true;
    const every = tMs - this.track.seenMs >= T.missedFullMs ? T.fullEveryMissedMs : T.fullEveryMs;
    return tMs - this.lastFullMs >= every;
  }

  /** Predicted grip at tMs: the last one moved by the velocity, which fades out. */
  predict(tMs) {
    const tr = this.track;
    const dt = Math.max(0, tMs - tr.tMs) / 1000;
    const tau = this.tune.velTauMs / 1000;
    const k = tau * (1 - Math.exp(-dt / tau));
    return { x: tr.p.x + tr.v.x * k, y: tr.p.y + tr.v.y * k };
  }

  gate(tMs) {
    const tr = this.track;
    const missed = Math.max(0, tMs - tr.seenMs);
    return Math.min(this.tune.gateMax, this.tune.gate + missed / this.tune.gateGrowMs) * tr.len;
  }

  /**
   * Where to run the hand model on this frame.
   * @returns { crop: {x0, y0, s, px} | null, expect: {x, y, r} in crop units | null, full: whether the
   *   whole frame should be searched instead (no track and no pose hint) }
   */
  plan(frame, hint, tMs) {
    const short = Math.min(frame.width, frame.height);
    const long = Math.max(frame.width, frame.height);
    const T = this.tune;
    let centre;
    let want;
    let r;
    if (this.track) {
      centre = this.predict(tMs);
      const body = hint?.fresh && hint.ppm ? T.cropBodyM * hint.ppm : 0;
      want = clamp(Math.max(this.track.len * T.cropPalms, body), T.cropMinFrac * short, long);
      r = this.gate(tMs);
    } else if (this.lost && tMs - this.lost.tMs <= T.regainMs) {
      // Lost a moment ago (behind the body, a miss): look where it was.
      centre = this.lost.p;
      want = clamp(this.lost.len * T.cropPalms * 1.3, T.cropMinFrac * short, long);
      r = 0.4 * want;
    } else if (hint?.fresh && hint.ppm) {
      centre = hint.hand;
      want = clamp(T.poseCropM * hint.ppm, T.cropMinFrac * short, long);
      r = 0.35 * want;
    } else {
      this.box = null;
      return { crop: null, expect: null, full: 'always', why: 'search' };
    }
    // A steady crop: the model's landmarks shift with the crop. Move it only
    // when the hand drifts off its middle; resize only past 15 %.
    const b = this.box;
    const s = b && Math.abs(Math.log(want / b.s)) < 0.15 ? b.s : want;
    let cx = centre.x;
    let cy = centre.y;
    if (b && b.s === s && Math.hypot(cx - b.cx, cy - b.cy) < 0.08 * s) {
      cx = b.cx;
      cy = b.cy;
    }
    this.box = { cx, cy, s };
    const box = { x0: cx - s / 2, y0: cy - s / 2, s, px: 256 };
    return {
      crop: box,
      expect: { x: (centre.x - box.x0) / s, y: (centre.y - box.y0) / s, r: Math.min(0.45, r / s), label: HAND_LABEL[this.side] },
      full: this.fullDue(tMs) ? 'ifMissed' : false, // the whole frame too if the crop misses (not every frame)
      why: this.track ? 'track' : this.lost && tMs - this.lost.tMs <= T.regainMs ? 'regain' : 'pose',
    };
  }

  /** One hand-model result as a candidate, in frame pixels. */
  candidate(lm, world, handed, x0, y0, sx, sy, src) {
    const image = lm.map((p) => ({ x: x0 + p.x * sx, y: y0 + p.y * sy, z: (p.z ?? 0) * sx }));
    const want = HAND_LABEL[this.side];
    // Probability that this is the carrying side's hand, from the label alone.
    const mine = handed?.label ? (handed.label === want ? handed.score : 1 - handed.score) : 0.5;
    return { image, world, grip: gripOf(image), len: palmPx(image), curl: curlOf(image), mine, src };
  }

  /**
   * @param det   { crop, box, full, size }: the hand model's results on the
   *   crop (box from plan) and on the whole frame (size), each
   *   { landmarks, worldLandmarks, handedness: [{label, score}] } or null
   * @param hint  poseHint(...) or null
   *   skipped: the hand model was not run on this frame (slow device): the
   *   bag moves on with the hand's motion
   * @returns { image, world, state: 'seen'|'predicted'|'pose'|'coast'|'hold', ppm, len, mine } or null
   */
  update({ crop = null, box = null, full = null, size = null, skipped = false }, hint, tMs) {
    if (skipped) return this.coast(tMs, hint, true);
    if (full) this.lastFullMs = tMs;
    const cands = this.candidates({ crop, box, full, size });
    this.rejected = null;
    this.pendingPose = null;
    let pick = this.track ? this.follow(cands, tMs) : this.find(cands, hint, tMs);
    if (!pick && this.track && tMs - this.track.seenMs >= this.tune.relocateMs) pick = this.relocate(cands, hint, tMs);
    if (pick) {
      const out = this.accept(pick, hint, tMs);
      // Labelled the other side lately, more than not: the other hand after all.
      if (this.track.hits >= 5 && this.track.mine < this.tune.labelDrop) {
        this.drop(tMs, false);
        this.last = { state: 'wrong hand', why: 'label' };
        return null;
      }
      return out;
    }
    return this.coast(tMs, hint, false, cands);
  }

  candidates({ crop = null, box = null, full = null, size = null }) {
    const cands = [];
    crop?.landmarks?.forEach((lm, k) => cands.push(this.candidate(lm, crop.worldLandmarks?.[k], crop.handedness?.[k], box.x0, box.y0, box.s, box.s, 'crop')));
    full?.landmarks?.forEach((lm, k) => cands.push(this.candidate(lm, full.worldLandmarks?.[k], full.handedness?.[k], 0, 0, size.width, size.height, 'full')));
    agreeLabels(cands);
    return cands;
  }

  /**
   * The hand's result before the pose of the same frame (the worker sends it
   * first): taken only if it continues the followed hand (follow). Then the
   * pose of this frame comes to attachPose(). Anything else (no track, a
   * miss, a relocation) waits for the pose and goes through update() as usual:
   * those use the pose, and a pose one frame old put the fist's offset from
   * the pose hand off by the hand's motion in a frame (6-7 cm at 2 m/s).
   * @returns update()'s result, or undefined: nothing changed, call update() with the pose.
   */
  updateEarly(det, tMs) {
    if (!this.track || det.skipped) return undefined;
    const cands = this.candidates(det);
    this.rejected = null;
    const pick = this.follow(cands, tMs);
    if (!pick) return undefined;
    if (det.full) this.lastFullMs = tMs;
    const out = this.accept(pick, null, tMs);
    if (this.track.hits >= 5 && this.track.mine < this.tune.labelDrop) {
      this.drop(tMs, false);
      this.last = { state: 'wrong hand' };
      this.pendingPose = null;
      return null;
    }
    this.pendingPose = { c: pick, tMs };
    return out;
  }

  /** The pose of the frame updateEarly() took the hand from (tMs: that frame's). */
  attachPose(hint, tMs) {
    const pend = this.pendingPose;
    this.pendingPose = null;
    if (!pend || pend.tMs !== tMs || !this.track) return;
    this.fitPose(pend.c, hint);
  }

  /** The pose model's hand point (either side: its sides swap) nearest `at`, within maxM, or null. */
  posePoint(hint, at, maxM) {
    if (!hint?.fresh || !at) return null;
    const ppm = this.ppm();
    let best = null;
    let bd = maxM * ppm;
    for (const [p, ok] of [[hint.hand, hint.ok], [hint.other, hint.otherOk]]) {
      if (!p || !ok) continue;
      const d = dist(p, at);
      if (d <= bd) {
        bd = d;
        best = p;
      }
    }
    return best;
  }

  /** The detection that continues the followed hand: inside the gate around the prediction. */
  follow(cands, tMs) {
    const tr = this.track;
    const p = this.predict(tMs);
    const gate = this.gate(tMs);
    const late = tMs - tr.seenMs > 250;
    let pick = null;
    let best = Infinity;
    const T = this.tune;
    const why = (this.rejected = []);
    for (const c of cands) {
      // Labelled the other hand: not this one, however near (hands crossing in
      // a turn, user clip 23.3 s: the left hand came out where the right one was).
      if (c.mine < T.labelReject) {
        why.push('label');
        continue;
      }
      const d = dist(c.grip, p);
      if (d > gate) {
        why.push(`gate ${Math.round(d)}>${Math.round(gate)}`);
        continue;
      }
      // Much smaller: another (farther) hand or a bad read. Bigger is let in
      // further: more of this hand in view now, or it came toward the camera.
      const lr = Math.log(c.len / tr.len);
      const lim = late ? 0.7 : T.sizeJump;
      if (lr < -lim || lr > 2 * lim) {
        why.push(`size ${Math.round(c.len)}/${Math.round(tr.len)}`);
        continue;
      }
      // Two hands in the gate: the nearer one, and the one labelled the bag's side.
      const cost = d / tr.len + T.labelCost * (1 - c.mine);
      if (cost < best) {
        best = cost;
        pick = c;
      }
    }
    return pick;
  }

  /**
   * Find the hand (nothing followed): a hand labelled the bag's side, surely.
   * Of several, the one at the pose model's hand (while its sides can be
   * trusted: frontalBody) or where the followed hand was lost a moment ago.
   */
  find(cands, hint, tMs, minLabel = this.tune.labelFind) {
    const T = this.tune;
    const lost = this.lost && tMs - this.lost.tMs <= T.regainMs ? this.lost : null;
    let pick = null;
    let best = Infinity;
    const ref = this.lenRef && tMs - this.lenRef.tMs <= T.findSizeMs ? this.lenRef.len : null;
    for (const c of cands) {
      if (c.mine < minLabel) continue;
      // About the size of a hand here: of this hand lately, and of the body.
      if (ref && c.len < ref / T.findSize) continue;
      if (hint?.fresh && hint.frontal && hint.ppm) {
        const k = c.len / hint.ppm / this.palmM;
        if (k < T.findPalmM[0] || k > T.findPalmM[1]) continue;
      }
      let d = 1 - c.mine;
      if (hint?.fresh && hint.frontal && hint.ok && hint.ppm && dist(c.grip, hint.hand) / hint.ppm <= T.acquirePoseM) d -= 1;
      if (lost) {
        const r = Math.min(T.regainMaxM, T.regainM + (T.regainGrowM * (tMs - lost.tMs)) / 1000);
        if (dist(c.grip, lost.p) / lost.ppm <= r) d -= 1;
      }
      if (d < best) {
        best = d;
        pick = c;
      }
    }
    return pick;
  }

  /**
   * Missed for relocateMs: a hand surely labelled the bag's side elsewhere.
   * Taken at once where the pose model's hand for this side is (body
   * front-on), else once seen there twice in a row: one whole-frame read
   * called the left hand 'Right' 0.95 (user clip 08:45, 46.9 s) and the bag
   * went onto it.
   */
  relocate(cands, hint, tMs) {
    const T = this.tune;
    const c = this.find(cands, hint, tMs, T.labelRelocate);
    if (!c) return null;
    const poseAgrees = hint?.fresh && hint.frontal && hint.ok && hint.ppm && dist(c.grip, hint.hand) / hint.ppm <= T.acquirePoseM;
    const prev = this.reloc;
    const again = prev && tMs - prev.tMs <= 250 && dist(c.grip, prev.grip) <= 2 * c.len;
    this.reloc = { grip: c.grip, tMs };
    if (!poseAgrees && !again) return null;
    this.reloc = null;
    this.drop(tMs, false); // a fresh track there: the old motion says nothing about it
    return c;
  }

  drop(tMs, keepLost = true) {
    const tr = this.track;
    this.lost = keepLost && tr ? { p: this.predict(tMs), ppm: this.ppm(), len: tr.len, tMs } : null;
    this.track = null;
    this.box = null;
  }

  accept(c, hint, tMs) {
    const tr = this.track;
    if (!tr) {
      this.track = { p: { ...c.grip }, v: { x: 0, y: 0 }, tMs, seenMs: tMs, len: c.len, image: c.image, world: c.world, grip: c.grip, mine: c.mine, hits: 1,
        poseOff: null, heldMs: tMs, missed: false };
      this.lost = null;
    } else {
      const pred = this.predict(tMs);
      const dt = Math.max(1, tMs - tr.tMs) / 1000;
      // Alpha-beta filter: position mostly from the measurement, velocity from the residual.
      const rx = c.grip.x - pred.x;
      const ry = c.grip.y - pred.y;
      const gap = tMs - tr.seenMs > 100; // after a gap the old velocity means little
      tr.v = gap ? { x: (c.grip.x - tr.p.x) / dt, y: (c.grip.y - tr.p.y) / dt } : { x: tr.v.x + (0.5 * rx) / dt, y: tr.v.y + (0.5 * ry) / dt };
      const vmax = this.tune.vMax * (this.ppm() || 1000);
      const vl = Math.hypot(tr.v.x, tr.v.y);
      if (vl > vmax) tr.v = { x: (tr.v.x * vmax) / vl, y: (tr.v.y * vmax) / vl };
      tr.p = { x: pred.x + 0.9 * rx, y: pred.y + 0.9 * ry };
      tr.tMs = tMs;
      tr.seenMs = tMs;
      // Size: a single odd smaller read counts little; a bigger one is
      // taken up faster (more of the hand in view).
      const lr = Math.log(c.len / tr.len);
      const a = lr < -0.25 ? 0.05 : lr > 0.25 ? 0.3 : 0.2;
      tr.len = Math.exp(Math.log(tr.len) + a * Math.log(c.len / tr.len));
      this.lenRef = { len: tr.len, tMs };
      tr.image = c.image;
      tr.world = c.world;
      tr.grip = c.grip;
      tr.mine += 0.2 * (c.mine - tr.mine);
      tr.hits++;
      tr.missed = false;
    }
    const t = this.track;
    t.heldMs = tMs;
    t.shift = null; // shown where seen
    t.otherSince = null; // since when a hand labelled the other side is where the bag is held
    this.fitPose(c, hint);
    this.last = { state: 'seen', src: c.src, mine: +c.mine.toFixed(2) };
    return { image: c.image, world: c.world, state: 'seen', ppm: this.ppm(), len: this.track.len, mine: this.track.mine };
  }

  /** What the pose of the frame `c` was seen in tells: the fist's offset from its hand point, the palm size. */
  fitPose(c, hint) {
    // The fist's offset from the pose model's hand point, for following that point through misses.
    const pp = this.posePoint(hint, c.grip, this.tune.poseNearM);
    const t = this.track;
    if (pp) {
      const off = { x: c.grip.x - pp.x, y: c.grip.y - pp.y };
      t.poseOff = t.poseOff ? { x: t.poseOff.x + 0.3 * (off.x - t.poseOff.x), y: t.poseOff.y + 0.3 * (off.y - t.poseOff.y) } : off;
    }
    this.calibrate(hint, c);
  }

  /**
   * No detection of the followed hand on this frame.
   * predicted: the model was not run (skipped frame): move on with the hand's motion.
   * Else: follow the pose model's hand plus the fist's offset; or stay put for holdMs.
   */
  coast(tMs, hint, predicted = false, cands = []) {
    const tr = this.track;
    if (!tr) {
      this.last = { state: 'lost' };
      return null;
    }
    const T = this.tune;
    let at;
    let state;
    let why;
    if (predicted && !tr.missed) {
      at = this.predict(tMs);
      state = 'predicted';
    } else {
      tr.missed = !predicted || tr.missed;
      const shown = { x: tr.grip.x + (tr.shift?.x || 0), y: tr.grip.y + (tr.shift?.y || 0) };
      // A hand the model labels the other side there: not this hand's place.
      const other = (p) => cands.some((c) => c.mine < T.labelReject && dist(c.grip, p) < T.otherHandPalms * tr.len);
      const reach = Math.min(T.poseFollowMaxM, T.poseFollowM + (T.poseFollowGrowM * Math.max(0, tMs - tr.heldMs)) / 1000);
      const pp = tr.poseOff && this.posePoint(hint, shown, reach);
      const viaPose = pp && { x: pp.x + tr.poseOff.x, y: pp.y + tr.poseOff.y };
      if (viaPose && !other(viaPose)) {
        at = viaPose;
        // The search follows it too (crop and gate around it).
        tr.p = { ...at };
        tr.v = { x: 0, y: 0 };
        tr.tMs = tMs;
        tr.heldMs = tMs;
        state = 'pose';
      } else if (tMs - tr.heldMs > T.holdMs || ((tr.otherSince = other(shown) ? (tr.otherSince ?? tMs) : null) != null && tMs - tr.otherSince >= T.otherHandMs)) {
        const why = tMs - tr.heldMs > T.holdMs ? 'held too long' : 'other hand at the bag';
        this.drop(tMs);
        this.last = { state: 'lost', why };
        return null;
      } else {
        at = shown;
        state = tMs - tr.seenMs <= T.coastMs ? 'coast' : 'hold';
        // debug: why not the pose model's hand
        const near = hint?.fresh && [hint.hand, hint.other].filter(Boolean).map((p) => dist(p, shown) / this.ppm());
        why = !hint ? 'no pose' : !hint.fresh ? 'pose old' : !tr.poseOff ? 'no offset' : viaPose ? 'other hand there' : `far ${near.length ? Math.min(...near).toFixed(2) : '-'} m`;
      }
    }
    const dx = at.x - tr.grip.x;
    const dy = at.y - tr.grip.y;
    tr.shift = predicted && state === 'predicted' ? null : { x: dx, y: dy };
    this.last = { state, ms: Math.round(tMs - tr.seenMs), why };
    return { image: tr.image.map((q) => ({ ...q, x: q.x + dx, y: q.y + dy })), world: tr.world, state, ppm: this.ppm(), len: tr.len, mine: tr.mine };
  }

  /**
   * The user's palm size in metres, learnt from the body scale while the body
   * is seen front-on with its hips and the hand hangs beside it (at the
   * body's depth). Bounded to ±30 % of an average hand.
   */
  calibrate(hint, c) {
    if (!hint?.fresh || !hint.frontal || !hint.hipsOk || !hint.ppm || hint.hipY == null) return;
    if (c.grip.y < hint.hipY - 0.1 * hint.ppm) return; // a raised hand is nearer the camera than the body
    const m = clamp(this.track.len / hint.ppm, PALM_M * 0.7, PALM_M * 1.3);
    this.palmM += 0.03 * (m - this.palmM);
  }

  /** Pixels per metre at the hand. */
  ppm() {
    return this.track ? this.track.len / this.palmM : null;
  }

  debug() {
    const tr = this.track;
    return { ...this.last, rej: this.rejected?.length ? this.rejected : undefined, len: tr ? Math.round(tr.len) : null, palmCm: +(this.palmM * 100).toFixed(1), mine: tr ? +tr.mine.toFixed(2) : null };
  }
}
