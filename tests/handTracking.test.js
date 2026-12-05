import { describe, it, expect } from 'vitest';
import { handFrame, rotate, mirrorQuat, QuatFilter, quatMul } from '../src/tryon/handTracking.js';
import { HandCarryTracker } from '../src/tryon/handCarry.js';

// A right hand, arm hanging in front of the body: fingers down, back of the
// hand toward the camera. MediaPipe world axes: x right, y down, z away (metres).
const HANG = { 0: [0, -0.1, 0], 5: [0.03, 0.08, 0], 9: [0.01, 0.08, 0], 13: [-0.01, 0.08, 0], 17: [-0.03, 0.08, 0] };
const deg = (r) => (r * 180) / Math.PI;

function hand(points, side = 'right') {
  const world = Array.from({ length: 21 }, (_, i) => {
    const p = points[i] || points[9];
    return { x: p[0], y: p[1], z: p[2] };
  });
  const image = world.map((p) => ({ x: 300 + p.x * 1000, y: 400 + p.y * 1000, z: p.z * 1000 }));
  return { image, world, frame: handFrame(image, world, side) };
}
const turnY = (pts, a) => Object.fromEntries(Object.entries(pts).map(([k, [x, y, z]]) => [k, [x * Math.cos(a) + z * Math.sin(a), y, -x * Math.sin(a) + z * Math.cos(a)]]));
const turnZ = (pts, a) => Object.fromEntries(Object.entries(pts).map(([k, [x, y, z]]) => [k, [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a), z]]));

describe('handFrame', () => {
  it('a hanging hand, back to the camera: the bag hangs upright with its front to the camera', () => {
    const { frame } = hand(HANG);
    const up = rotate(frame.qHang, [0, 1, 0]);
    const front = rotate(frame.qHang, [0, 0, 1]);
    expect(up[1]).toBeGreaterThan(0.99);
    expect(front[2]).toBeGreaterThan(0.99);
  });

  it('hangs below the fist, tilting with the hand only partly (laptop clip 04:35: thumb-up fist)', () => {
    const tiltOf = (q) => deg(Math.atan2(-rotate(q, [0, 1, 0])[0], rotate(q, [0, 1, 0])[1]));
    expect(Math.abs(tiltOf(hand(turnZ(HANG, (20 * Math.PI) / 180)).frame.qHang))).toBeCloseTo(10, 0);
    expect(Math.abs(tiltOf(hand(turnZ(HANG, (60 * Math.PI) / 180)).frame.qHang))).toBeCloseTo(25, 0);
    // Thumb up: knuckle line vertical. The bag still hangs (at most 25° off).
    expect(Math.abs(tiltOf(hand(turnZ(HANG, Math.PI / 2)).frame.qHang))).toBeLessThanOrEqual(25.001);
  });

  it('the grip is in the fist, between the knuckles and the first finger joints', () => {
    const { frame, image } = hand(HANG);
    expect(frame.grip.y).toBeGreaterThan(image[0].y);
    expect(Math.abs(frame.grip.y - image[9].y)).toBeLessThan(15);
  });

  it('a left hand in the same pose also shows the bag front', () => {
    const left = Object.fromEntries(Object.entries(HANG).map(([k, [x, y, z]]) => [k, [-x, y, z]]));
    const { frame } = hand(left, 'left');
    expect(rotate(frame.qHang, [0, 0, 1])[2]).toBeGreaterThan(0.99);
  });

  it('mirrored view: the same orientation reflected in x', () => {
    const { frame } = hand(turnY(HANG, 0.5));
    const f = rotate(frame.qHang, [0, 0, 1]);
    const m = rotate(mirrorQuat(frame.qHang), [0, 0, 1]);
    expect(m[0]).toBeCloseTo(-f[0], 6);
    expect(m[1]).toBeCloseTo(f[1], 6);
    expect(m[2]).toBeCloseTo(f[2], 6);
  });
});

describe('rigid grip (user: "không trọng lực, thích xoay kiểu gì thì xoay")', () => {
  const feed = (tracker, pts, t0, n = 30) => {
    let out;
    for (let i = 0; i < n; i++) {
      const t = t0 + i / 30;
      const h = hand(pts);
      out = tracker.update({ pivot: h.frame.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: h.frame }, 'right', t, t);
    }
    return out;
  };

  it('turns with the hand about every axis once grabbed', () => {
    const tr = new HandCarryTracker();
    tr.rigid = true;
    let pose = feed(tr, HANG, 0);
    expect(rotate(pose.quat, [0, 0, 1])[2]).toBeGreaterThan(0.99);
    // Twist the hand 90° about the vertical (forearm) axis: the bag turns side-on.
    pose = feed(tr, turnY(HANG, Math.PI / 2), 1);
    expect(Math.abs(rotate(pose.quat, [0, 0, 1])[0])).toBeGreaterThan(0.97);
    // Tilt the hand 60° in the picture plane: the bag tilts 60° (no gravity).
    pose = feed(tr, turnZ(HANG, Math.PI / 3), 2);
    const up = rotate(pose.quat, [0, 1, 0]);
    expect(deg(Math.atan2(-up[0], up[1]))).toBeCloseTo(-60, 0);
  });

  it('grabs at the hanging pose: a hand held palm-down still hangs the bag below it at first', () => {
    // Hand turned forward 90° (fingers toward the camera, palm down): the bag
    // still starts upright, then follows the hand from there.
    const fwd = Object.fromEntries(Object.entries(HANG).map(([k, [x, y, z]]) => [k, [x, -z, y]]));
    const tr = new HandCarryTracker();
    const pose = feed(tr, fwd, 0);
    expect(rotate(pose.quat, [0, 1, 0])[1]).toBeGreaterThan(0.95);
  });

  it('pitching the hand forward: the default grip keeps the bag hanging, ?grip=rigid turns it with the hand', () => {
    const fwd = Object.fromEntries(Object.entries(HANG).map(([k, [x, y, z]]) => [k, [x, -z, y]]));
    const hang = new HandCarryTracker();
    feed(hang, HANG, 0);
    expect(rotate(feed(hang, fwd, 1).quat, [0, 1, 0])[1]).toBeGreaterThan(0.95);
    const rigid = new HandCarryTracker();
    rigid.rigid = true;
    feed(rigid, HANG, 0);
    expect(Math.abs(rotate(feed(rigid, fwd, 1).quat, [0, 1, 0])[1])).toBeLessThan(0.2);
  });

  it('palm down, the back of the hand reads either way: the bag never flips 180° (user: "giật giật")', () => {
    const tr = new HandCarryTracker();
    const h = hand(HANG);
    const flipped = { ...h.frame, qHang: quatMul(h.frame.qHang, [0, 1, 0, 0]) };
    let last = null;
    for (let i = 0; i < 30; i++) {
      const f = i % 2 ? flipped : h.frame;
      const pose = tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: f }, 'right', i / 30, i / 30);
      if (last) expect(Math.abs(pose.quat.reduce((s, c, k) => s + c * last[k], 0))).toBeGreaterThan(0.999);
      last = pose.quat;
    }
  });

  it('a knuckle line near vertical: low confidence (its facing is undefined there)', () => {
    expect(hand(turnZ(HANG, (80 * Math.PI) / 180)).frame.confidence).toBeLessThan(0.1);
    expect(hand(HANG).frame.confidence).toBe(1);
  });

  it('reads the turn from the picture with depth, not the squashed metric landmarks', () => {
    // User clip 2026-12-03: world landmarks gave a knuckle span 0.38 x palm length (real ~0.8).
    const a = (20 * Math.PI) / 180;
    const h = hand(turnY(HANG, a));
    const squashed = h.world.map((p) => ({ x: p.x * 0.3, y: p.y, z: p.z * 0.3 }));
    const f = handFrame(h.image, squashed, 'right');
    expect(Math.abs(rotate(f.qHang, [0, 0, 1])[0])).toBeCloseTo(Math.sin(a), 2);
  });

  it('a still hand holds still; a turn is followed within 0.2 s', () => {
    const f = new QuatFilter();
    const q0 = hand(HANG).frame.qHang;
    const q1 = hand(turnY(HANG, 1)).frame.qHang;
    for (let i = 0; i < 10; i++) f.update(q0, i / 30);
    let q;
    for (let i = 10; i < 16; i++) q = f.update(q1, i / 30);
    const d = Math.abs(q[0] * q1[0] + q[1] * q1[1] + q[2] * q1[2] + q[3] * q1[3]);
    expect(deg(2 * Math.acos(Math.min(1, d)))).toBeLessThan(10);
  });
});

import { HandTracker } from '../src/tryon/handTracking.js';

describe('HandTracker crop', () => {
  const size = { width: 720, height: 1280 };
  const hit = (cx, cy) => ({ landmarks: [Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }))], worldLandmarks: [[]] });
  it('follows its own last hand while it keeps finding it (steady crop)', () => {
    const tr = new HandTracker();
    let box = tr.plan(size, { x: 300, y: 600 }, 1000, 0);
    tr.read(hit(0.5, 0.5), box, 0);
    box = tr.plan(size, { x: 330, y: 640 }, 1000, 33); // pose hand point jitters: crop stays
    expect([box.x0 + box.s / 2, box.y0 + box.s / 2]).toEqual([300, 600]);
  });
  it('after a miss, goes straight to the pose model\'s hand (was: stuck 300 ms on the old spot, 4-frame losses)', () => {
    const tr = new HandTracker();
    let box = tr.plan(size, { x: 300, y: 600 }, 1000, 0);
    tr.read(hit(0.5, 0.5), box, 0);
    box = tr.plan(size, { x: 300, y: 600 }, 1000, 33);
    tr.read({ landmarks: [], worldLandmarks: [] }, box, 33); // lost
    box = tr.plan(size, { x: 450, y: 800 }, 1000, 66);
    expect([box.x0 + box.s / 2, box.y0 + box.s / 2]).toEqual([450, 800]);
  });
});

describe('grip filter and the body scale', () => {
  it('a still hand stays put when the body scale (ppm) steps, e.g. a fresh pose every 0.5 s (hand-first)', () => {
    const tr = new HandCarryTracker();
    const h = hand(HANG);
    let out;
    for (let i = 0; i < 40; i++) {
      const ppm = i < 20 ? 1000 : 1030; // pose update: scale +3 %
      const t = i / 30;
      out = tr.update({ pivot: { x: 500, y: 600 }, ppm, ppmBody: ppm, handleHeight: 0.09, yaw: 0, roll: 0, hand: { ...h.frame, grip: { x: 500, y: 600 } } }, 'right', t, t);
      if (i >= 20) expect(Math.hypot(out.pivot.x - 500, out.pivot.y - 600)).toBeLessThan(0.5);
    }
  });
});

describe('hand model misses a few frames (user clip 2026-12-03: "hỗn loạn")', () => {
  const h = hand(HANG);
  const seen = (tr, i) => tr.update({ pivot: { x: 500, y: 600 }, poseGrip: { x: 530, y: 650 }, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0.5, roll: 0.4, hand: { ...h.frame, grip: { x: 500, y: 600 } } }, 'right', i / 30, i / 30);
  // lost: only the pose model's grip (off by 3 cm / 5 cm from the real fist) and its rough turn
  const lost = (tr, i) => tr.update({ pivot: { x: 530, y: 650 }, poseGrip: { x: 530, y: 650 }, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0.5, roll: 0.4, hand: null }, 'right', i / 30, i / 30);
  it('the bag stays on the fist (was: slid to the pose model\'s grip, 58 px off)', () => {
    const tr = new HandCarryTracker();
    for (let i = 0; i < 20; i++) seen(tr, i);
    for (let i = 20; i < 35; i++) {
      const out = lost(tr, i);
      expect(Math.hypot(out.pivot.x - 500, out.pivot.y - 600)).toBeLessThan(6);
    }
  });
  it('keeps the hand\'s turn for a second (was: switched to the pose model\'s turn after 0.4 s)', () => {
    const tr = new HandCarryTracker();
    let q0;
    for (let i = 0; i < 20; i++) q0 = seen(tr, i).quat;
    for (let i = 20; i < 47; i++) {
      const q = lost(tr, i).quat;
      expect(q).toBeTruthy();
      expect(Math.abs(q.reduce((s, c, k) => s + c * q0[k], 0))).toBeGreaterThan(0.999);
    }
  });
});

describe('whole-frame fallback (crop missed)', () => {
  const size = { width: 1280, height: 720 };
  const handAt = (x, y) => Array.from({ length: 21 }, () => ({ x, y, z: 0 }));
  it('takes the hand nearest the pose\'s hand point, not the other hand, and re-centres the crop on it', () => {
    const tr = new HandTracker();
    const res = { landmarks: [handAt(0.2, 0.5), handAt(0.62, 0.55)], worldLandmarks: [[], []] };
    const out = tr.readFull(res, size, { x: 780, y: 400 }, 800, 0);
    expect(out.image[0].x).toBeCloseTo(0.62 * 1280);
    const box = tr.plan(size, { x: 780, y: 400 }, 800, 33);
    expect(box.x0 + box.s / 2).toBeCloseTo(0.62 * 1280);
  });
  it('no hand near the pose\'s hand point: nothing (a hand 0.4 m away is the other one)', () => {
    const tr = new HandTracker();
    const res = { landmarks: [handAt(0.2, 0.5)], worldLandmarks: [[]] };
    expect(tr.readFull(res, size, { x: 780, y: 400 }, 800, 0)).toBeNull();
  });
  it('runs at most every 200 ms (live: 26-30 -> 18-24 fps when it ran on every miss)', () => {
    const tr = new HandTracker();
    expect(tr.fullDue(0)).toBe(true);
    tr.readFull({ landmarks: [] }, size, { x: 1, y: 1 }, 800, 0);
    expect(tr.fullDue(100)).toBe(false);
    expect(tr.fullDue(200)).toBe(true);
  });
});

describe('the bag turns like a real hanging bag (laptop clip 2026-12-03: "góc tay", "giật khựng")', () => {
  it('a 90° jump of the hand turns the bag at most 360°/s (was: 60° in one frame, 44 steps over 30° in 29 s)', () => {
    const f = new QuatFilter({ maxRate: 2 * Math.PI });
    const q0 = hand(HANG).frame.qHang;
    const q1 = quatMul([0, Math.SQRT1_2, 0, Math.SQRT1_2], q0);
    for (let i = 0; i < 10; i++) f.update(q0, i / 30);
    let prev = f.q.slice();
    const ang = (a, b) => deg(2 * Math.acos(Math.min(1, Math.abs(a.reduce((s, c, k) => s + c * b[k], 0)))));
    for (let i = 10; i < 30; i++) {
      const q = f.update(q1, i / 30).slice();
      expect(ang(prev, q)).toBeLessThanOrEqual(12.01);
      prev = q;
    }
    expect(ang(prev, q1)).toBeLessThan(5); // and gets there (0.33 s for 90°)
  });
  it('hand carry: the hanging bag never turns faster than 360°/s, even when the hand twists back and forth', () => {
    const tr = new HandCarryTracker();
    let prev = null;
    for (let i = 0; i < 45; i++) {
      const h = hand(Math.floor(i / 4) % 2 ? turnY(HANG, 0.5) : turnY(HANG, -0.5));
      const q = tr.update({ pivot: h.frame.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: h.frame }, 'right', i / 15, i / 15).quat;
      if (prev) expect(deg(2 * Math.acos(Math.min(1, Math.abs(q.reduce((s, c, k) => s + c * prev[k], 0)))))).toBeLessThanOrEqual(24.01);
      prev = q;
    }
  });
});

describe('the hanging bag turns with the wrist, all the way (user 2026-12-04: "tự do hơn, theo độ xoay cổ tay")', () => {
  const yawOf = (q) => deg(Math.atan2(rotate(q, [0, 0, 1])[0], rotate(q, [0, 0, 1])[2]));
  const rad = (d) => (d * Math.PI) / 180;
  const carry = (tr, turnDeg, t) => {
    const f = hand(turnY(HANG, rad(turnDeg))).frame;
    return yawOf(tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: f }, 'right', t, t).quat);
  };

  it('a 55° turn of the fist turns the bag 55° (was at most 30°), within 0.4 s (180°/s at most)', () => {
    expect(Math.abs(yawOf(hand(turnY(HANG, rad(55))).frame.qHang))).toBeCloseTo(55, 0);
    const tr = new HandCarryTracker();
    for (let i = 0; i < 10; i++) carry(tr, 0, i / 30);
    let y;
    for (let i = 10; i < 22; i++) y = carry(tr, 55, i / 30);
    expect(Math.abs(Math.abs(y) - 55)).toBeLessThan(6);
  });

  it('one wild reading of a still fist (10° -> 70° -> 10°) barely moves the bag', () => {
    const tr = new HandCarryTracker();
    const ys = [];
    for (let i = 0; i < 30; i++) ys.push(carry(tr, i === 15 || i === 22 ? 70 : 10, i / 30));
    const after = ys.slice(10).map(Math.abs);
    expect(Math.max(...after) - Math.min(...after)).toBeLessThan(3);
  });

  // The tracker's turn (tr.heading, the knuckle line's heading: minus the fist's turn here).
  const headingOf = (tr, turnDeg, t) => {
    carry(tr, turnDeg, t);
    return deg(tr.heading);
  };

  // The shown turn as a line (the bag shows its front: h and h ± 180° look alike), degrees in (-90, 90].
  const shownLine = (tr) => { const x = deg(tr.hangTurn.x); return x - 180 * Math.round(x / 180); };

  // Live test 2026-12-04 ("không đúng chiều quay"), readings at camera rate.
  // In both the pinky's knuckle crossed the index's in the picture (2D, a
  // reliable sign) as the reading passed ±90°: the hand went on past side-on,
  // it did not come back. The bag went 20° the hand's way, then 80° back the
  // other way round (shortest way to the folded reading).
  // [ms, reading in degrees], the tracker's own readings (hand.heading).
  const LIVE_TURNS = [
    { readings: [[0, 7], [27, 6], [43, 5], [77, 5], [96, 5], [111, -1], [143, -1], [161, -17], [197, -50], [210, -55], [244, -83], [264, 85], [279, 84], [310, 75], [327, 66], [344, 60], [377, 59], [395, 57], [410, 59], [444, 57], [460, 53], [478, 51], [510, 53], [533, 54], [544, 56], [577, 53], [595, 58], [610, 49], [644, 51], [661, 52], [677, 53], [710, 59], [727, 60], [745, 58], [777, 59], [801, 61], [812, 65], [844, 65], [861, 61], [878, 56]], way: -1 },
    { readings: [[0, 64], [20, 60], [40, 63], [67, 63], [84, 66], [101, 62], [134, 65], [150, 68], [183, 72], [201, 74], [223, 80], [250, 86], [268, -84], [304, -85], [324, -61], [335, -35], [367, -29], [387, -16], [418, -8], [434, 0], [467, 0], [486, 4], [517, 7], [547, 6], [561, 6], [584, 6], [622, 6], [634, 7], [667, 6], [684, 7], [718, 6], [734, 5], [767, 6], [784, 6], [818, 6], [834, 6], [851, 6], [884, 6], [920, 7], [935, 6], [967, 6], [1000, 6], [1022, 8], [1035, 6], [1074, 7], [1088, 7], [1117, 6], [1134, 6], [1167, 6], [1185, 7], [1219, 7], [1234, 7]], way: 1 },
  ];

  it("turning on past side-on, the bag goes on the hand's way, it does not turn back (live test 2026-12-04)", () => {
    const f = hand(turnY(HANG, 0)).frame;
    for (const { readings, way } of LIVE_TURNS) {
      const tr = new HandCarryTracker();
      const xs = [];
      readings.forEach(([ms, a]) => {
        const t = ms / 1000;
        tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: { ...f, heading: rad(a), confidence: 1 } }, 'right', t, t);
        xs.push(deg(tr.hangTurn.x));
      });
      const end = readings.at(-1)[1];
      const off = (x) => Math.abs(x - end - 180 * Math.round((x - end) / 180));
      const arrived = xs.findIndex((x) => off(x) < 10);
      expect(arrived).toBeGreaterThan(0);
      // on the way there, nothing the other way round
      const wrongWay = xs.slice(1, arrived + 1).reduce((acc, x, i) => acc + Math.max(0, -(x - xs[i]) * way), 0);
      expect(wrongWay).toBeLessThan(3);
      expect(off(xs.at(-1))).toBeLessThan(12); // and stays where the hand is
    }
  });

  it('a hand moving fast keeps its turn: noisy readings do not spin the bag (live 2026-12-04: "kết hợp nhiều chuyển động")', () => {
    const f = hand(turnY(HANG, 0)).frame;
    const run = (speedPalms) => {
      const tr = new HandCarryTracker();
      const ys = [];
      for (let i = 0; i < 60; i++) {
        const t = i / 30;
        // the fist at 20°, read ±45° off it on alternate frames while the hand moves (motion blur), 50 px palm
        const a = i < 15 ? 20 : 20 + (i % 2 ? 45 : -45) * Math.sin(i);
        const wrist = { x: 300 + speedPalms * 50 * t * (i % 20 < 10 ? 1 : -1), y: 300 };
        tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: { ...f, heading: rad(a), confidence: 1, wrist, palm: 50 } }, 'right', t, t);
        if (i >= 15) ys.push(deg(tr.hangTurn.x));
      }
      return Math.max(...ys) - Math.min(...ys);
    };
    expect(run(6)).toBeLessThan(8); // swinging along at 6 palm lengths/s: the bag hardly turns
  });

  it('a hand at rest still follows its turn at once', () => {
    const f = hand(turnY(HANG, 0)).frame;
    const tr = new HandCarryTracker();
    for (let i = 0; i < 30; i++) {
      const t = i / 30;
      tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: { ...f, heading: rad(i < 10 ? 0 : 50), confidence: 1, wrist: { x: 300, y: 300 }, palm: 50 } }, 'right', t, t);
    }
    expect(deg(tr.hangTurn.x)).toBeGreaterThan(45);
  });

  it("the reading's sign is trusted (on the user's data a clear turn flipped sign between frames in 0-3 % of pairs)", () => {
    const tr = new HandCarryTracker();
    for (let i = 0; i < 20; i++) headingOf(tr, 30, i / 30);
    for (let i = 20; i < 40; i++) headingOf(tr, -30, i / 30);
    expect(Math.abs(Math.abs(shownLine(tr)) - 30)).toBeLessThan(2);
  });

  it('a real turn from one side to the other, through the middle, is followed frame by frame', () => {
    const tr = new HandCarryTracker();
    let prev = null;
    for (let i = 0; i <= 40; i++) {
      const a = 40 - (80 * Math.min(i, 30)) / 30; // 40° -> -40° in 1 s, then held
      const h = headingOf(tr, a, i / 30);
      if (prev != null) expect(Math.abs(h - prev)).toBeLessThan(4);
      prev = h;
    }
    expect(prev).toBeCloseTo(40, 3);
  });

  it('a first reading on the wrong side is corrected within 0.6 s', () => {
    const tr = new HandCarryTracker();
    headingOf(tr, -40, 0); // the depth's sign wrong at first
    let h;
    for (let i = 1; i <= 18; i++) h = headingOf(tr, 40, i / 30);
    expect(h).toBeCloseTo(-40, 3);
  });

  it('a real turn past side-on (40° -> 90° -> 140°, read +40..+89 then -89..-40) goes on smoothly, no jump back (the ±60° limit jumped 120°)', () => {
    const tr = new HandCarryTracker();
    const hs = [];
    for (let i = 0; i <= 60; i++) hs.push(headingOf(tr, 40 + (100 * Math.min(i, 40)) / 40, i / 30));
    const steps = hs.slice(1).map((h, i) => Math.abs(h - hs[i]));
    expect(Math.max(...steps)).toBeLessThan(6);
    expect(Math.abs(Math.abs(hs.at(-1)) - 140)).toBeLessThan(1); // unwrapped: 140° (the line's -40°)
  });

  it('turned past side-on, the bag never shows its back (its plain back showed: wrist clip 2026-12-04)', () => {
    const tr = new HandCarryTracker();
    for (let i = 0; i <= 60; i++) {
      const f = hand(turnY(HANG, rad(40 + (100 * Math.min(i, 40)) / 40))).frame;
      const q = tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: f }, 'right', i / 30, i / 30).quat;
      expect(rotate(q, [0, 0, 1])[2]).toBeGreaterThan(-0.05); // the front's normal toward the camera (three.js +z)
    }
  });

  it('side-on, the reading flipping +85° / -85° frame to frame: the bag stays side-on', () => {
    const tr = new HandCarryTracker();
    const hs = [];
    for (let i = 0; i < 40; i++) hs.push(headingOf(tr, i % 2 ? 85 : 95, i / 30));
    expect(Math.max(...hs) - Math.min(...hs)).toBeLessThan(11);
  });

  it('a still fist whose depth reads 10° / 70° / side-on frame to frame: the bag stays put', () => {
    // The clip's raw turn of one still fist, frame by frame (deg), with side-on flips.
    const seq = [10, 70, 32, 26, 41, 88, -88, 20, 90, 15, 75, -80];
    const tr = new HandCarryTracker();
    const yaws = [];
    for (let i = 0; i < 60; i++) {
      const f = hand(turnY(HANG, (seq[i % seq.length] * Math.PI) / 180)).frame;
      const pose = tr.update({ pivot: f.grip, ppm: 1000, ppmBody: 1000, handleHeight: 0.09, yaw: 0, roll: 0, hand: f }, 'right', i / 30, i / 30);
      if (i >= 12) yaws.push(yawOf(pose.quat));
    }
    // Freer now (the whole turn): this reading is noise from 10° to 90°; the
    // median and the filter keep the bag from jumping frame to frame.
    const steps = yaws.slice(1).map((y, i) => Math.abs(y - yaws[i]));
    expect(Math.max(...steps)).toBeLessThan(15);
  });
});
