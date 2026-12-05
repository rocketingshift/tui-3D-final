// Body rig and landmark smoothing for the handbag try-on.
//
// MediaPipe Pose indices: 11/12 shoulders, 13/14 elbows, 15/16 wrists,
// 23/24 hips (odd = person's left). In an unmirrored frame the person's right
// side (even indices) is on the image-left.

const v = {
  add: (a, b) => ({ x: a.x + b.x, y: a.y + b.y }),
  sub: (a, b) => ({ x: a.x - b.x, y: a.y - b.y }),
  mul: (a, k) => ({ x: a.x * k, y: a.y * k }),
  len: (a) => Math.hypot(a.x, a.y),
  norm: (a) => {
    const l = Math.hypot(a.x, a.y) || 1;
    return { x: a.x / l, y: a.y / l };
  },
  mid: (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }),
  // perpendicular pointing "down" for a left-to-right vector in image coords
  perpDown: (a) => ({ x: -a.y, y: a.x }),
};

const visOf = (p) => (p ? p.visibility ?? 1 : 0);

/**
 * Rig options for the bag: the far shoulder may be hidden
 * (profile), and low-visibility hips keep MediaPipe's own position (see
 * modelHips in buildRig).
 */
export const BAG_RIG = Object.freeze({ shoulderVisibility: 0.2, profile: true, modelHips: true });

/** Turn visible body landmarks into a rig in pixel coordinates. */
export function buildRig(landmarks, frame, { minVisibility = 0.5, shoulderVisibility = minVisibility, profile = false, modelHips = false } = {}) {
  if (!landmarks || landmarks.length < 25) return null;
  const px = (i) => {
    const p = landmarks[i];
    return p ? { x: p.x * frame.width, y: p.y * frame.height, ok: visOf(p) >= minVisibility, vis: visOf(p) } : { x: 0, y: 0, ok: false, vis: 0 };
  };
  // Image-left side = person's right (even indices).
  // k: knuckles, the middle of the pinky and index knuckles (pose joints 17-20).
  const knuckles = (a, b) => {
    const p = px(a), q = px(b);
    return { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2, ok: p.ok && q.ok };
  };
  let L = { s: px(12), e: px(14), w: px(16), h: px(24), k: knuckles(18, 20) };
  let R = { s: px(11), e: px(13), w: px(15), h: px(23), k: knuckles(17, 19) };
  // In profile the far shoulder is hidden; its estimated position is still
  // usable for the bag when the lower shoulder visibility threshold is set.
  const shoulderOk = (i) => visOf(landmarks[i]) >= shoulderVisibility;
  if (!shoulderOk(11) || !shoulderOk(12)) return null;
  // Person-side references (same objects): bags stay on the side the shopper chose.
  const right = L;
  const left = R;
  if (L.s.x > R.s.x) [L, R] = [R, L]; // facing away: keep image-left on the left

  const shoulderVec = v.sub(R.s, L.s);
  const shoulderPx = v.len(shoulderVec);
  let across;
  if (shoulderPx >= 8) across = v.norm(shoulderVec);
  else if (profile && L.h.ok && R.h.ok) {
    // Exact profile: shoulders overlap in the image. Take "across" as
    // perpendicular to the torso line instead when profile tracking is enabled.
    const torso = v.sub(v.mid(L.h, R.h), v.mid(L.s, R.s));
    if (v.len(torso) < 8) return null;
    const d = v.norm(torso);
    across = { x: d.y, y: -d.x };
    if (across.x < 0) across = { x: -across.x, y: -across.y };
  } else return null;
  const down = v.perpDown(across);
  const sMid = v.mid(L.s, R.s);

  // Hips: use them when visible, otherwise estimate from typical proportions.
  // modelHips: below the visibility cutoff, keep MediaPipe's own hips
  // (still flagged hipsEstimated: the scale is held, the status asks to step
  // back). The guess hangs them perpendicular to the shoulder line at 1.55 x
  // the span, both wrong when turned or seen from below: 280 px off in the
  // user's clip, the bag floated off the body. At visibility switches
  // MediaPipe's hips moved 1-2 cm, the guess 7-29 cm.
  let hipsEstimated = false;
  if (!(L.h.ok && R.h.ok) && modelHips && landmarks[23] && landmarks[24]) hipsEstimated = true;
  else if (!(L.h.ok && R.h.ok)) {
    hipsEstimated = true;
    const hMid = v.add(sMid, v.mul(down, shoulderPx * 1.55));
    L.h = { ...v.sub(hMid, v.mul(across, shoulderPx * 0.4)), ok: false };
    R.h = { ...v.add(hMid, v.mul(across, shoulderPx * 0.4)), ok: false };
  }

  return { L, R, right, left, shoulderPx, across, down, sMid, hMid: v.mid(L.h, R.h), hipsEstimated };
}

// One Euro filter (Casiez et al., CHI 2012): little smoothing when you move
// fast (low lag), strong smoothing when you hold still (low jitter).

class LowPass {
  constructor() {
    this.y = null;
  }
  filter(x, alpha) {
    this.y = this.y === null ? x : alpha * x + (1 - alpha) * this.y;
    return this.y;
  }
}

export class OneEuro {
  constructor({ minCutoff = 1.4, beta = 0.012, dCutoff = 1.0 } = {}) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.x = new LowPass();
    this.dx = new LowPass();
    this.lastT = null;
    this.lastX = null;
  }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(value, tSeconds) {
    if (this.lastT === null) {
      this.lastT = tSeconds;
      this.lastX = value;
      this.dx.filter(0, 1);
      return this.x.filter(value, 1);
    }
    const dt = Math.max(1e-3, tSeconds - this.lastT);
    this.lastT = tSeconds;
    const d = (value - this.lastX) / dt;
    this.lastX = value;
    const ed = this.dx.filter(d, OneEuro.alpha(this.dCutoff, dt));
    const cutoff = this.minCutoff + this.beta * Math.abs(ed);
    return this.x.filter(value, OneEuro.alpha(cutoff, dt));
  }
  reset() {
    this.x = new LowPass();
    this.dx = new LowPass();
    this.lastT = null;
  }
}

const TRACKED = [11, 12, 13, 14, 15, 16, 23, 24];

/** Smooths the landmarks the rig uses, in pixel units. */
export class LandmarkSmoother {
  constructor(opts) {
    this.opts = opts;
    this.filters = new Map();
  }
  smooth(landmarks, frame, tSeconds) {
    // A jump between frames (video cut, someone else stepping in, a tracking
    // glitch) restarts the filters, so the body does not glide across the image.
    // Size = shoulder span or torso height, whichever is larger: turning
    // side-on collapses the span (125 -> 7 px in the user's clip) but not the
    // torso's height, so a turn is not a cut. (By span alone the filters
    // restarted on nearly every frame side-on: raw, unsmoothed joints.)
    const a = landmarks[11];
    const b = landmarks[12];
    if (a && b) {
      const px = (p) => ({ x: p.x * frame.width, y: p.y * frame.height });
      const A = px(a);
      const B = px(b);
      const mid = { x: (A.x + B.x) / 2, y: (A.y + B.y) / 2 };
      const hl = landmarks[23], hr = landmarks[24];
      const hipMid = hl && hr ? { x: ((hl.x + hr.x) / 2) * frame.width, y: ((hl.y + hr.y) / 2) * frame.height } : null;
      const span = Math.max(Math.hypot(A.x - B.x, A.y - B.y), hipMid ? Math.hypot(hipMid.x - mid.x, hipMid.y - mid.y) : 0);
      const prev = this.prevShoulders;
      if (prev && span > 1 && prev.span > 1) {
        const moved = Math.hypot(mid.x - prev.mid.x, mid.y - prev.mid.y) / Math.max(span, prev.span);
        // 0.8 x size in one frame: ~40 cm, far beyond walking (~10 cm/frame at 15 fps)
        if (moved > 0.8 || Math.abs(Math.log(span / prev.span)) > 0.25) this.filters.clear();
      }
      this.prevShoulders = { span, mid };
    }
    const out = landmarks.slice();
    for (const i of TRACKED) {
      const p = landmarks[i];
      if (!p) continue;
      let f = this.filters.get(i);
      if (!f) {
        f = { x: new OneEuro(this.opts), y: new OneEuro(this.opts) };
        this.filters.set(i, f);
      }
      out[i] = {
        ...p,
        x: f.x.filter(p.x * frame.width, tSeconds) / frame.width,
        y: f.y.filter(p.y * frame.height, tSeconds) / frame.height,
      };
    }
    return out;
  }
  reset() {
    this.filters.clear();
    this.prevShoulders = null;
  }
}
