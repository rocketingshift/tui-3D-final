import { describe, it, expect } from 'vitest';
import { buildRig } from '../src/tryon/rig.js';
import { mannequinLandmarks, MANNEQUIN } from '../src/tryon/mannequin.js';
import { bagPose, mirrorPose, bodyYaw, Pendulum, PoseSmoother, pixelsPerMetre, torsoEdgeX, handOutOfView, bagInView, SHOULDER_SPAN_M, TORSO_M } from '../src/tryon/bagPose.js';
import { OneEuro, LandmarkSmoother, BAG_RIG } from '../src/tryon/rig.js';
import { BagRenderer } from '../src/tryon/bagRenderer.js';

const frame = { width: MANNEQUIN.width, height: MANNEQUIN.height };
const lm = mannequinLandmarks();
const rig = buildRig(lm, frame);
// Mannequin (image px): right shoulder (12) 250,262 · left shoulder (11) 390,262
// right elbow 210,392 · right wrist 195,512 · right hip 268,500.

describe('bagPose', () => {
  it('returns null without a usable body', () => {
    expect(bagPose(null, lm, 'shoulder', frame)).toBeNull();
  });

  it('sizes the bag from body size (true to scale)', () => {
    const p = bagPose(rig, lm, 'shoulder', frame);
    // Mannequin: shoulders 140 px apart, shoulder line to hip line 238 px.
    expect(p.ppm).toBeCloseTo(Math.max(140 / SHOULDER_SPAN_M, 238 / TORSO_M), 5);
    expect(bagPose(rig, lm, 'shoulder', frame, { scale: 1.2 }).ppm).toBeCloseTo(p.ppm * 1.2, 5);
  });

  it('keeps the bag size when the person turns sideways', () => {
    // Turned ~70°: shoulders (and hips) almost overlap in the image, the torso length does not change.
    const squeeze = (i, k) => ({ ...lm[i], x: 0.5 + (lm[i].x - 0.5) * k });
    const side = lm.map((p, i) => ([11, 12, 13, 14, 15, 16, 23, 24].includes(i) ? squeeze(i, 0.34) : p));
    const sideRig = buildRig(side, frame);
    expect(sideRig.shoulderPx).toBeLessThan(50);
    expect(pixelsPerMetre(sideRig)).toBeCloseTo(pixelsPerMetre(rig), 0);
  });

  it('uses the shoulders alone when the hips are only estimated', () => {
    const noHips = lm.map((p, i) => (i === 23 || i === 24 ? { ...p, visibility: 0.1 } : p));
    const r = buildRig(noHips, frame);
    expect(r.hipsEstimated).toBe(true);
    expect(pixelsPerMetre(r)).toBeCloseTo(140 / SHOULDER_SPAN_M, 5);
  });

  it('shoulder carry: strap on the near shoulder, bag hanging at the side of the body', () => {
    const p = bagPose(rig, lm, 'shoulder', frame);
    expect(p.carry).toBe('shoulder');
    expect(p.pivot.y).toBeLessThan(262); // strap rests on top of the shoulder joint
    expect(Math.abs(p.pivot.x - 250)).toBeLessThan(30);
    expect(p.bagTop.y).toBeGreaterThan(262 + 60); // well below the shoulder
    expect(p.bagTop.x).toBeLessThan(320 - 40); // on the near (image-left) side, not the middle
    expect(p.bagTop.x - 0.125 * p.ppm).toBeLessThan(250); // its outer half sticks out past the body
    expect(p.yaw).toBeLessThan(0); // front turned outward, toward image-left
    // the two strap halves end apart across the shoulder, not in one sharp point
    const gap = Math.abs(p.strap.inner[0].x - p.strap.outer[0].x);
    expect(gap).toBeGreaterThan(0.04 * p.ppmBody);
    expect(p.strap.outer[0].x).toBeLessThan(p.strap.inner[0].x); // back half on the outer side
  });

  it('crossbody: bag at the near hip, strap over the far shoulder', () => {
    const p = bagPose(rig, lm, 'crossbody', frame);
    expect(p.carry).toBe('crossbody');
    expect(p.bagTop.y).toBeLessThan(500); // above the hip joint
    expect(p.bagTop.y).toBeGreaterThan(400);
    expect(p.bagTop.x).toBeLessThan(320); // near (image-left) side
    // taut: straight from the bag's anchor to the shoulder, no mid point that bends it into an S
    expect(p.strap.inner).toHaveLength(1);
    const farShoulder = p.strap.inner[p.strap.inner.length - 1];
    expect(Math.abs(farShoulder.x - 390)).toBeLessThan(30);
    expect(farShoulder.y).toBeLessThan(262);
  });

  it('shoulder carry: bag rests against the side of the body, not out in the air', () => {
    const p = bagPose(rig, lm, 'shoulder', frame);
    const ppm = pixelsPerMetre(rig);
    const mid = p.bagTop.y + 0.09 * ppm;
    const edge = torsoEdgeX(rig.L, -1, ppm, mid);
    // centre within 4 cm of the torso edge (bag is 25 cm wide, so it overlaps the hip)
    expect(Math.abs(p.bagTop.x - edge)).toBeLessThan(0.04 * ppm);
    // independent of where the arm is: raising the elbow/wrist does not move the bag
    const armUp = lm.map((q, i) => (i === 14 || i === 16 ? { ...q, x: q.x - 0.15 } : q));
    const p2 = bagPose(buildRig(armUp, frame), armUp, 'shoulder', frame);
    expect(p2.bagTop.x).toBeCloseTo(p.bagTop.x, 6);
  });

  it('torso edge runs from inside the shoulder to outside the hip', () => {
    const ppm = pixelsPerMetre(rig);
    expect(torsoEdgeX(rig.L, -1, ppm, rig.L.s.y)).toBeGreaterThan(rig.L.s.x); // image-left side: inside = +x
    expect(torsoEdgeX(rig.L, -1, ppm, rig.L.h.y)).toBeLessThan(rig.L.h.x);
  });

  it('hand: uses the forearm direction when finger landmarks are unavailable', () => {
    const p = bagPose(rig, lm, 'hand', frame, { handleHeight: 0.09 });
    expect(p.carry).toBe('hand');
    expect(p.pivot.y).toBeGreaterThan(512); // grip is below the wrist joint
    expect(Math.abs(p.pivot.x - 195)).toBeLessThan(20);
    expect(p.bagTop.y).toBeGreaterThan(p.pivot.y);
  });

  it('hand: no bag while the hand is outside the picture (no jumping to a guessed wrist or the shoulder)', () => {
    // Regression: in a portrait close-up the wrist left the frame, MediaPipe's
    // guess jumped by hundreds of px per frame and the bag followed it.
    const out = lm.map((p, i) => (i === 16 ? { ...p, y: 1.15 } : p)); // wrist below the bottom edge
    expect(handOutOfView(buildRig(out, frame), frame)).toBe(true);
    expect(bagPose(buildRig(out, frame), out, 'hand', frame)).toBeNull();
    expect(handOutOfView(rig, frame)).toBe(false);
    // hysteresis margin: a wrist 2% from the edge is out with the wider margin only
    const near = lm.map((p, i) => (i === 16 ? { ...p, y: 0.98 } : p));
    expect(handOutOfView(buildRig(near, frame), frame)).toBe(false);
    expect(handOutOfView(buildRig(near, frame), frame, 0.04)).toBe(true);
  });

  it('hand: has no fresh pose when the wrist is not visible', () => {
    const hidden = lm.map((p, i) => (i === 16 ? { ...p, visibility: 0.1 } : p));
    const p = bagPose(buildRig(hidden, frame), hidden, 'hand', frame);
    expect(p).toBeNull();
  });

  it('unknown carry style defaults to shoulder', () => {
    expect(bagPose(rig, lm, 'backpack', frame).carry).toBe('shoulder');
  });
});

describe('mirrorPose', () => {
  it('flips x, keeps y, and turns the yaw the other way', () => {
    const p = bagPose(rig, lm, 'crossbody', frame);
    const m = mirrorPose(p, frame.width);
    expect(m.bagTop).toEqual({ x: frame.width - p.bagTop.x, y: p.bagTop.y });
    expect(m.pivot.x).toBeCloseTo(frame.width - p.pivot.x, 6);
    expect(m.yaw).toBeCloseTo(-p.yaw, 6);
    expect(m.strap.inner[0].x).toBeCloseTo(frame.width - p.strap.inner[0].x, 6);
    expect(m.centreX).toBeCloseTo(frame.width - p.centreX, 6);
  });
});

describe('bodyYaw', () => {
  it('is 0 facing the camera and without depth', () => {
    expect(bodyYaw(lm, frame)).toBe(0);
    const flat = lm.map((p) => ({ ...p, z: 0 }));
    expect(bodyYaw(flat, frame)).toBeCloseTo(0, 6);
  });

  it('is positive when the image-right shoulder is further away, and capped', () => {
    const turned = lm.map((p, i) => (i === 11 ? { ...p, z: 0.1 } : i === 12 ? { ...p, z: -0.1 } : p));
    expect(bodyYaw(turned, frame)).toBeGreaterThan(0);
    const extreme = lm.map((p, i) => (i === 11 ? { ...p, z: 5 } : i === 12 ? { ...p, z: -5 } : p));
    expect(bodyYaw(extreme, frame)).toBeLessThanOrEqual((50 * Math.PI) / 180 + 1e-9);
  });
});

describe('Pendulum', () => {
  it('stays still when the pivot does not move', () => {
    const p = new Pendulum();
    for (let i = 0; i < 60; i++) p.step(0, i / 30);
    expect(p.angle).toBeCloseTo(0, 9);
  });

  it('lags behind a sudden move, then settles back', () => {
    const p = new Pendulum();
    let t = 0;
    for (let i = 0; i < 5; i++) p.step(0, (t += 1 / 30));
    // Pivot jumps to the right at 1 m/s for a few frames.
    let x = 0;
    for (let i = 0; i < 4; i++) p.step((x += 1 / 30), (t += 1 / 30));
    expect(p.angle).toBeLessThan(0); // bag left behind, toward -x
    for (let i = 0; i < 120; i++) p.step(x, (t += 1 / 30));
    expect(Math.abs(p.angle)).toBeLessThan(0.01);
  });

  it('never exceeds its max angle', () => {
    const p = new Pendulum({ maxAngle: 0.5 });
    let t = 0;
    for (let i = 0; i < 30; i++) p.step(i % 2 ? 2 : -2, (t += 1 / 30));
    expect(Math.abs(p.angle)).toBeLessThanOrEqual(0.5);
  });
});

describe('PoseSmoother', () => {
  it('steadies a jittering pose but follows a real move', () => {
    const sm = new PoseSmoother(OneEuro);
    const p0 = bagPose(rig, lm, 'shoulder', frame);
    const shift = (p, dx) => ({ ...p, pivot: { x: p.pivot.x + dx, y: p.pivot.y }, bagTop: { x: p.bagTop.x + dx, y: p.bagTop.y } });
    let t = 0;
    let maxDev = 0;
    for (let i = 0; i < 60; i++) {
      const out = sm.smooth(shift(p0, i % 2 ? 4 : -4), (t += 1 / 30)); // +-4 px jitter
      if (i > 10) maxDev = Math.max(maxDev, Math.abs(out.bagTop.x - p0.bagTop.x));
    }
    expect(maxDev).toBeLessThan(2.5);
    let out;
    for (let i = 0; i < 30; i++) out = sm.smooth(shift(p0, 100), (t += 1 / 30)); // moved 100 px
    expect(Math.abs(out.bagTop.x - (p0.bagTop.x + 100))).toBeLessThan(5);
  });

  it('restarts when the carry style changes', () => {
    const sm = new PoseSmoother(OneEuro);
    sm.smooth(bagPose(rig, lm, 'shoulder', frame), 0);
    const c = bagPose(rig, lm, 'crossbody', frame);
    expect(sm.smooth(c, 1 / 30).bagTop).toEqual(c.bagTop);
  });

  it('snaps instead of gliding when the body jumps (video cut / re-entering)', () => {
    // Regression: at a cut in the test video the bag slid across the frame.
    const sm = new PoseSmoother(OneEuro);
    const p0 = bagPose(rig, lm, 'shoulder', frame);
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(p0, (t += 1 / 30));
    const far = { ...p0, pivot: { x: p0.pivot.x + 300, y: p0.pivot.y }, bagTop: { x: p0.bagTop.x + 300, y: p0.bagTop.y } };
    const out = sm.smooth(far, (t += 1 / 30));
    expect(sm.jumped).toBe(true);
    expect(out.bagTop.x).toBeCloseTo(far.bagTop.x, 6);
  });
});

describe('LandmarkSmoother jumps', () => {
  it('restarts on a cut instead of gliding the body across the image', () => {
    const sm = new LandmarkSmoother();
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(lm, frame, (t += 1 / 30));
    const moved = lm.map((p) => ({ ...p, x: p.x + 0.45 })); // whole body jumps 290 px (~2 shoulder widths)
    const out = sm.smooth(moved, frame, (t += 1 / 30));
    expect(out[12].x).toBeCloseTo(moved[12].x, 6);
  });

  // User's raw clip (2026-12-01): turning side-on, the shoulder span shrank
  // 125 -> 7 px and the old "span changed > 25 %" rule restarted the filters on
  // nearly every frame (20 restarts in 2 s), so the bag got the raw, unsmoothed
  // joints exactly where it shook most (190-380 mm second difference, yaw 70-120°).
  it('turning side-on (shoulder span collapsing) keeps smoothing', () => {
    const sm = new LandmarkSmoother();
    const cx = (lm[11].x + lm[12].x) / 2;
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(lm, frame, (t += 1 / 15));
    let inJerk = 0, outJerk = 0;
    const hist = [];
    for (let i = 1; i <= 30; i++) {
      const k = Math.cos((Math.PI / 2) * 0.92 * Math.min(1, i / 8)); // turn in 0.5 s, then stand side-on (span ~12 %)
      const noise = (i % 2 ? 1 : -1) * (6 / frame.width); // ±6 px on one shoulder (points shake independently)
      const turned = lm.map((p, j) => ([11, 12, 23, 24].includes(j) ? { ...p, x: cx + (p.x - cx) * k + (j === 12 ? noise : 0) } : p));
      const out = sm.smooth(turned, frame, (t += 1 / 15));
      if (i > 10) hist.push([turned[12].x * frame.width, out[12].x * frame.width]);
    }
    for (let i = 1; i < hist.length - 1; i++) {
      inJerk += Math.abs(hist[i][0] - (hist[i - 1][0] + hist[i + 1][0]) / 2);
      outJerk += Math.abs(hist[i][1] - (hist[i - 1][1] + hist[i + 1][1]) / 2);
    }
    expect(outJerk).toBeLessThan(inJerk * 0.6);
  });

  it('still restarts when the body suddenly changes size (someone else, a cut)', () => {
    const sm = new LandmarkSmoother();
    const c = { x: (lm[11].x + lm[24].x) / 2, y: (lm[11].y + lm[24].y) / 2 };
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(lm, frame, (t += 1 / 30));
    const big = lm.map((p) => ({ ...p, x: c.x + (p.x - c.x) * 1.5, y: c.y + (p.y - c.y) * 1.5 }));
    const out = sm.smooth(big, frame, (t += 1 / 30));
    expect(out[12].x).toBeCloseTo(big[12].x, 6);
    expect(out[24].y).toBeCloseTo(big[24].y, 6);
  });

  it('still smooths normal movement', () => {
    const sm = new LandmarkSmoother();
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(lm, frame, (t += 1 / 30));
    const step = lm.map((p) => ({ ...p, x: p.x + 0.01 })); // 6 px
    const out = sm.smooth(step, frame, (t += 1 / 30));
    expect(out[12].x).toBeLessThan(step[12].x);
  });
});

describe('profile view', () => {
  it('keeps a rig for the bag when the far shoulder is hidden', () => {
    // Regression: turning sideways in the test video made the bag vanish for a
    // couple of frames and pop back.
    const prof = lm.map((p, i) => (i === 11 ? { ...p, visibility: 0.3 } : p));
    expect(buildRig(prof, frame)).toBeNull(); // garments still need both shoulders
    const r = buildRig(prof, frame, { shoulderVisibility: 0.2 });
    expect(r).not.toBeNull();
    expect(bagPose(r, prof, 'shoulder', frame)).not.toBeNull();
  });
});

describe('exact profile', () => {
  it('still places the bag when the shoulders overlap in the image', () => {
    // Regression: 2 frames of the test video (shoulders 4-7 px apart) had no bag.
    const squeeze = (i, k) => ({ ...lm[i], x: 0.5 + (lm[i].x - 0.5) * k });
    const prof = lm.map((p, i) => ([11, 12, 23, 24].includes(i) ? squeeze(i, 0.02) : p));
    expect(buildRig(prof, frame)).toBeNull(); // garments: no
    const r = buildRig(prof, frame, { profile: true });
    expect(r).not.toBeNull();
    expect(r.down.y).toBeGreaterThan(0.99);
    const p = bagPose(r, prof, 'shoulder', frame);
    expect(p).not.toBeNull();
    expect(p.ppm).toBeCloseTo(pixelsPerMetre(rig), 0); // size from the torso length
  });
});

describe('bagInView', () => {
  const f = { width: 480, height: 640 };
  const pose = (y) => ({ bagTop: { x: 200, y }, ppm: 400, ppmBody: 300 }); // body 0.25 m = 100 px at the bag's scale
  it('whole bag in the picture', () => expect(bagInView(pose(300), 0.25, f)).toBe(1));
  it('selfie framing: bag hangs below the picture', () => {
    // Regression: phone at arm's length showed no bag and no explanation.
    expect(bagInView(pose(600), 0.25, f)).toBeCloseTo(0.4, 5);
    expect(bagInView(pose(700), 0.25, f)).toBe(0);
  });
  it('no pose: nothing in view', () => expect(bagInView(null, 0.25, f)).toBe(0));
});

describe('bag side follows the person, not the picture', () => {
  const W = frame.width;
  // Back to the camera: mirror every landmark about the centre, so the
  // person's right shoulder (12) is now on image-right.
  const back = lm.map((p) => ({ ...p, x: 1 - p.x }));
  const backRig = buildRig(back, frame);
  const deg = (r) => (r * 180) / Math.PI;
  const px = (l, i) => ({ x: l[i].x * W, y: l[i].y * frame.height });
  // A body frame stub: the shape buildBodyFrame returns (bodyFrame.js).
  const bodyAt = (yawDeg) => ({
    yaw: (yawDeg * Math.PI) / 180,
    across: [1, 0, 0],
    up: [0, -1, 0],
    fwd: [0, 0, -1],
    offsetPx: (o) => ({ x: o[0] * 400, y: o[1] * 400 }),
    depth: (p) => p[2],
    world: (i) => ({ 11: [0.17, -0.48, 0], 12: [-0.17, -0.48, 0], 13: [0.2, -0.2, 0], 14: [-0.2, -0.2, 0], 15: [0.21, 0.05, 0], 16: [-0.21, 0.05, 0], 23: [0.1, 0, 0], 24: [-0.1, 0, 0] })[i] || null,
  });

  it('back to camera: the bag stays on the person\'s right', () => {
    const p = bagPose(backRig, back, 'shoulder', frame, { side: 'right' });
    expect(p.side).toBe('right');
    expect(p.bagTop.x).toBeGreaterThan(W / 2);
    expect(Math.abs(p.pivot.x - px(back, 12).x)).toBeLessThan(30);
  });

  it('crossbody, back to camera, either side: strap over the OTHER shoulder', () => {
    // Regression (final review): with the back turned, rig.left === rig.L and
    // side left put the strap over the bag's own shoulder.
    for (const side of ['left', 'right']) {
      const p = bagPose(backRig, back, 'crossbody', frame, { side });
      const end = p.strap.inner[p.strap.inner.length - 1];
      const own = px(back, side === 'right' ? 12 : 11), other = px(back, side === 'right' ? 11 : 12);
      expect(Math.hypot(end.x - other.x, end.y - other.y)).toBeLessThan(Math.hypot(end.x - own.x, end.y - own.y));
    }
  });

  it('held profile: shoulder noise of a few px does not slide the bag across the hip', () => {
    // Regression (final review): "outward" was the sign of near shoulder x -
    // middle x; in profile that sign flips with 2-3 px of noise and the bag
    // jumped 57 px (11 cm) back and forth.
    const prof = (k) => lm.map((p, i) => ([11, 12, 13, 14, 15, 16, 23, 24].includes(i) ? { ...p, x: 0.5 + (p.x - 0.5) * k, visibility: i === 11 ? 0.25 : p.visibility } : p));
    for (const carry of ['shoulder', 'crossbody']) {
      const at = (k) => {
        const l = prof(k);
        const r = buildRig(l, frame, { shoulderVisibility: 0.2, profile: true });
        return bagPose(r, l, carry, frame, { side: 'right' });
      };
      const a = at(0.03), b = at(-0.03);
      expect(Math.abs(a.bagTop.x - b.bagTop.x)).toBeLessThan(0.03 * a.ppmBody);
    }
  });

  it('side left puts the bag on the left joints', () => {
    const p = bagPose(rig, lm, 'shoulder', frame, { side: 'left' });
    expect(p.bagTop.x).toBeGreaterThan(W / 2);
    expect(Math.abs(p.pivot.x - 390)).toBeLessThan(30);
  });

  it('crossbody side right: bag at the right hip, strap over the left shoulder', () => {
    const p = bagPose(rig, lm, 'crossbody', frame, { side: 'right' });
    expect(Math.abs(p.bagTop.x - 268)).toBeLessThan(Math.abs(p.bagTop.x - 372));
    expect(p.strap.inner[0].x).toBeGreaterThan(W / 2);
  });

  it('hand side left uses the left wrist', () => {
    const p = bagPose(rig, lm, 'hand', frame, { side: 'left' });
    expect(Math.abs(p.pivot.x - 445)).toBeLessThan(40);
  });

  it('yaw follows the body frame when the bag side turns away, front turned outward', () => {
    // body yaw +60° = chest turned toward image-left = the person's right side turns away.
    // three.js yaw is the other way round.
    const r = bagPose(rig, lm, 'shoulder', frame, { side: 'right', body: bodyAt(60) });
    expect(deg(r.yaw)).toBeCloseTo(-60 - 45, 1);
    const l = bagPose(rig, lm, 'shoulder', frame, { side: 'left', body: bodyAt(-60) });
    expect(deg(l.yaw)).toBeCloseTo(60 + 45, 1);
  });

  it('shoulder bag and hand fallback turn with the torso, 45° outward', () => {
    // User laptop clip 2026-12-01 22:46 ("xoay chả giống thật"): the bag yaw
    // stayed -1..-10° while the body turned 0..-58°, a flat face-on picture in
    // every pose (sideFaceYaw kept it facing the camera). In the Perfect Corp
    // demo the bag shows its face AND its side gusset facing the camera (~45°)
    // and turns with the body. Earlier (iPhone clip 13:58), 10° outward turned it
    // edge-on (a sliver) in profile; at 45° it is face-on with the bag side
    // turned 45° toward the camera and 45° the other way in full profile.
    for (const carry of ['shoulder', 'hand']) {
      for (const turn of [0, 11, 30, 45, 60, 90, 100]) {
        const r = bagPose(rig, lm, carry, frame, { side: 'right', body: bodyAt(-turn) });
        expect(deg(r.yaw), `${carry} right, turned ${turn}°`).toBeCloseTo(turn - 45, 1);
        const l = bagPose(rig, lm, carry, frame, { side: 'left', body: bodyAt(turn) });
        expect(deg(l.yaw), `${carry} left, turned ${turn}°`).toBeCloseTo(45 - turn, 1);
      }
      // facing the camera: clearly turned (gusset visible), not flat
      expect(Math.abs(deg(bagPose(rig, lm, carry, frame, { side: 'right', body: bodyAt(0) }).yaw))).toBeGreaterThan(35);
    }
  });

  it('bag yaw has no jumps through a full turn (either side, either way round)', () => {
    const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;
    for (const carry of ['shoulder', 'hand', 'crossbody']) {
      for (const side of ['right', 'left']) {
        let prev = null;
        for (let a = -360; a <= 360; a += 1) {
          const y = deg(bagPose(rig, lm, carry, frame, { side, body: bodyAt(a) }).yaw);
          if (prev != null) expect(Math.abs(wrap(y - prev)), `${carry} ${side} at ${a}°`).toBeLessThan(3);
          prev = y;
        }
      }
    }
  });

  it('crossbody bag sits on the front of the hip: it turns with the torso', () => {
    const r = bagPose(rig, lm, 'crossbody', frame, { side: 'right', body: bodyAt(-90) });
    expect(deg(r.yaw)).toBeCloseTo(90 - 4, 1);
  });

  it('with a body frame, the bag depth comes from its anchor on the body', () => {
    const p = bagPose(rig, lm, 'shoulder', frame, { side: 'right', body: bodyAt(0) });
    expect(p.anchor3d[0]).toBeLessThan(-0.1); // beside the right hip
    expect(p.bagDepth).toBeCloseTo(p.anchor3d[2], 9);
  });

  it('no body frame falls back to the 2D yaw', () => {
    // Right side turned away (left shoulder 11 nearer): turns with the torso.
    const away = lm.map((p, i) => (i === 11 ? { ...p, z: -0.1 } : i === 12 ? { ...p, z: 0.1 } : p));
    const p = bagPose(buildRig(away, frame), away, 'shoulder', frame, { side: 'right', body: null });
    expect(bodyYaw(away, frame)).toBeLessThan(-0.5);
    expect(p.yaw).toBeCloseTo(bodyYaw(away, frame) - (45 * Math.PI) / 180, 6);
    expect(p.bagDepth).toBeNull();
    // Right side turned toward the camera: the same rigid 45° outward turn.
    const toward = lm.map((p, i) => (i === 11 ? { ...p, z: 0.1 } : i === 12 ? { ...p, z: -0.1 } : p));
    const q = bagPose(buildRig(toward, frame), toward, 'shoulder', frame, { side: 'right', body: null });
    expect(bodyYaw(toward, frame)).toBeGreaterThan(0.5);
    expect(q.yaw).toBeCloseTo(bodyYaw(toward, frame) - (45 * Math.PI) / 180, 6);
  });

  it('PoseSmoother restarts on a side change (no gliding across the body)', () => {
    const sm = new PoseSmoother(OneEuro);
    let t = 0;
    for (let i = 0; i < 10; i++) sm.smooth(bagPose(rig, lm, 'shoulder', frame, { side: 'right' }), (t += 1 / 30));
    const l = bagPose(rig, lm, 'shoulder', frame, { side: 'left' });
    expect(sm.smooth(l, (t += 1 / 30)).bagTop).toEqual(l.bagTop);
  });

  it('mirrorPose keeps the side', () => {
    expect(mirrorPose(bagPose(rig, lm, 'shoulder', frame, { side: 'left' }), W).side).toBe('left');
  });
});

describe('PoseSmoother and the body frame yaw', () => {
  it('does not smooth a yaw that the body frame already smoothed (no lag in a fast turn)', () => {
    // Regression: on the sample video the bag lagged the torso by up to 70° in a turn,
    // because the yaw was smoothed twice (YawTracker, then PoseSmoother).
    const sm = new PoseSmoother(OneEuro);
    const base = bagPose(rig, lm, 'shoulder', frame);
    let t = 0;
    let out;
    for (let i = 0; i < 20; i++) {
      const yaw = -(i * 8 * Math.PI) / 180; // turning 240°/s at 30 fps
      out = sm.smooth({ ...base, yaw, yawSmoothed: true }, (t += 1 / 30));
      expect(out.yaw).toBeCloseTo(yaw, 9);
    }
  });

  it('still smooths the 2D fallback yaw', () => {
    const sm = new PoseSmoother(OneEuro);
    const base = bagPose(rig, lm, 'shoulder', frame);
    sm.smooth({ ...base, yaw: 0 }, 0);
    expect(Math.abs(sm.smooth({ ...base, yaw: 0.5 }, 1 / 30).yaw)).toBeLessThan(0.4);
  });

  it('bagPose marks a body-frame yaw as already smoothed', () => {
    const body = { yaw: 0.3, across: [1, 0, 0], up: [0, -1, 0], fwd: [0, 0, -1], offsetPx: () => ({ x: 0, y: 0 }), depth: (p) => p[2], world: () => [0, 0, 0] };
    expect(bagPose(rig, lm, 'shoulder', frame, { body }).yawSmoothed).toBe(true);
    expect(bagPose(rig, lm, 'shoulder', frame).yawSmoothed).toBe(false);
  });
});

describe('bag lag behind the body (user: "chậm" / delay)', () => {
  // The app smooths the landmarks (LandmarkSmoother), then BagRenderer smoothed
  // the bag position again: two stages of the same lag, ~130 ms at a slow sway.
  const swayLag = (makeSmoother) => {
    const ls = new LandmarkSmoother();
    const ps = makeSmoother();
    const fps = 30, v = 100; // px/s peak speed of a slow sway
    const A = v / (2 * Math.PI * 0.8);
    let worst = 0;
    for (let i = 0; i < fps * 6; i++) {
      const t = i / fps;
      const dx = t < 1.5 ? 0 : A * Math.sin(2 * Math.PI * 0.8 * (t - 1.5));
      const l = lm.map((p) => ({ ...p, x: p.x + dx / frame.width }));
      const truth = bagPose(buildRig(l, frame), l, 'shoulder', frame);
      const s = ls.smooth(l, frame, t);
      const raw = bagPose(buildRig(s, frame), s, 'shoulder', frame);
      const out = ps ? ps.smooth(raw, t) : raw;
      if (t > 2.5) worst = Math.max(worst, Math.abs(out.bagTop.x - truth.bagTop.x));
    }
    return (worst / v) * 1000; // ms
  };

  it('the bag smoother in the app adds no lag on top of the landmark smoother', () => {
    const landmarksOnly = swayLag(() => null);
    const app = swayLag(() => new BagRenderer().smoother);
    expect(app).toBeLessThan(landmarksOnly * 1.1);
  });
});

describe('bag rest tilt (user: standing straight, the bag hung dead straight)', () => {
  const deg = (r) => (r * 180) / Math.PI;
  // A shoulder bag hangs from the strap on top of the shoulder and rests on the
  // hip, which is further out than the strap point: the bag lines up with its
  // strap, bottom pushed outward. Roll is in image coordinates: + = bottom to +x.
  it('shoulder carry facing the camera: bottom tilted outward a few degrees', () => {
    const r = bagPose(rig, lm, 'shoulder', frame, { side: 'right' }); // image-left side: outward = -x
    expect(deg(r.roll)).toBeLessThan(-4);
    expect(deg(r.roll)).toBeGreaterThan(-15);
    const l = bagPose(rig, lm, 'shoulder', frame, { side: 'left' });
    expect(deg(l.roll)).toBeGreaterThan(4);
    expect(deg(l.roll)).toBeLessThan(15);
  });

  it('with a body frame: full tilt facing the camera, none side-on, mirrored with the back turned', () => {
    const body = (yawDeg) => ({ yaw: (yawDeg * Math.PI) / 180, across: [1, 0, 0], up: [0, -1, 0], fwd: [0, 0, -1], depth: (p) => p[2], world: () => [0, 0, 0] });
    const roll = (side, yaw) => deg(bagPose(rig, lm, 'shoulder', frame, { side, body: body(yaw) }).roll);
    expect(roll('right', 0)).toBeCloseTo(-8, 1); // image-left side: bottom to -x
    expect(roll('left', 0)).toBeCloseTo(8, 1);
    expect(Math.abs(roll('right', 90))).toBeLessThan(0.01);
    expect(Math.abs(roll('right', -90))).toBeLessThan(0.01);
    expect(roll('right', 180)).toBeCloseTo(8, 1); // back turned: the right side is on image-right
    for (let a = -360; a < 360; a++) expect(Math.abs(roll('right', a + 1) - roll('right', a))).toBeLessThan(0.3); // no jumps
  });

  it('held profile: no sideways tilt (shoulder and hip line up), and no flip with noise', () => {
    const prof = (k) => lm.map((p, i) => ([11, 12, 13, 14, 15, 16, 23, 24].includes(i) ? { ...p, x: 0.5 + (p.x - 0.5) * k, visibility: i === 11 ? 0.25 : p.visibility } : p));
    for (const k of [0.03, -0.03]) {
      const l = prof(k);
      const p = bagPose(buildRig(l, frame, { shoulderVisibility: 0.2, profile: true }), l, 'shoulder', frame, { side: 'right' });
      expect(Math.abs(deg(p.roll))).toBeLessThan(3);
    }
  });

  it('hand and crossbody keep hanging straight (gravity / strap pull, no hip under the bag)', () => {
    expect(bagPose(rig, lm, 'hand', frame, { side: 'right' }).roll).toBe(0);
    expect(bagPose(rig, lm, 'crossbody', frame, { side: 'right' }).roll).toBe(0);
  });

  it('mirrorPose turns the tilt the other way', () => {
    const p = bagPose(rig, lm, 'shoulder', frame, { side: 'right' });
    expect(mirrorPose(p, frame.width).roll).toBeCloseTo(-p.roll, 9);
  });
});

describe('body scale while the hips flicker (user clip 2026-12-01)', () => {
  // The user's hips were at the bottom edge of the picture: visibility hovered
  // at the 0.5 cutoff and the hips were guessed from the shoulders in 36 % of
  // frames. Each switch changed the scale's source; turned 50° the shoulder
  // span is foreshortened, so the scale fell 987 -> 494 px/m and jumped back to
  // 1126 (the bag halved and popped, and PoseSmoother took it for a cut).
  const turned = (k, hipVis) => {
    const cx = (lm[11].x + lm[12].x) / 2;
    return lm.map((p, i) => {
      if (i === 11 || i === 12) return { ...p, x: cx + (p.x - cx) * k };
      if (i === 23 || i === 24) return { ...p, x: cx + (p.x - cx) * k, visibility: hipVis };
      return p;
    });
  };
  const run = (br, frames, t0) => {
    const out = [];
    let t = t0;
    for (const l of frames) out.push(br.measurePose({ rig: buildRig(l, frame), landmarks: l, carry: 'shoulder', frame, t: (t += 1 / 15) }).ppmBody);
    return { out, t };
  };

  it('guessed hips in a turn keep the last measured scale', () => {
    const br = new BagRenderer();
    const r0 = run(br, Array(20).fill(turned(1, 0.9)), 0);
    const P = r0.out.at(-1);
    const r1 = run(br, [...Array(10).fill(turned(0.55, 0.3)), ...Array(5).fill(turned(0.55, 0.9))], r0.t);
    for (const v of r1.out) expect(Math.abs(Math.log(v / P))).toBeLessThan(Math.log(1.08));
  });

  it('stepping closer while the hips are guessed still grows the bag at once', () => {
    const br = new BagRenderer();
    const r0 = run(br, Array(20).fill(turned(1, 0.9)), 0);
    const P = r0.out.at(-1);
    const c = { x: (lm[11].x + lm[24].x) / 2, y: (lm[11].y + lm[24].y) / 2 };
    const closer = lm.map((p, i) => ({ ...p, x: c.x + (p.x - c.x) * 1.3, y: c.y + (p.y - c.y) * 1.3, visibility: i === 23 || i === 24 ? 0.3 : p.visibility }));
    const r1 = run(br, [closer], r0.t);
    expect(r1.out[0]).toBeGreaterThan(P * 1.25);
  });

  it('hips never seen: the shoulder estimate is used as before', () => {
    const br = new BagRenderer();
    const l = turned(1, 0.3);
    const { out } = run(br, Array(5).fill(l), 0);
    expect(out.at(-1)).toBeCloseTo(pixelsPerMetre(buildRig(l, frame)), 6);
  });

  it('a still image (t = null) is measured as before', () => {
    const br = new BagRenderer();
    const l = turned(0.55, 0.3);
    const p = br.measurePose({ rig: buildRig(l, frame), landmarks: l, carry: 'shoulder', frame, t: null });
    expect(p.ppmBody).toBeCloseTo(pixelsPerMetre(buildRig(l, frame)), 6);
  });
});

describe('bag position while the hips are low-visibility (user laptop clip 2026-12-01 22:46)', () => {
  // Close to the camera, turned ~50°, shoulder line tilted 20° (low camera):
  // hip visibility fell below 0.5 and buildRig replaced MediaPipe's hips with a
  // guess hung perpendicular to the shoulder line at 1.55 x the (foreshortened)
  // span: 280 px off (hip (418,531) vs MediaPipe (529,814)); the bag jumped
  // ~15 cm sideways and floated off the body. At the switches MediaPipe's own
  // low-visibility hips moved 1-2 cm, the guess 7-29 cm (both user clips).
  const pose = (hipVis) => {
    const cx = (lm[11].x + lm[12].x) / 2;
    return lm.map((p, i) => {
      if (i === 11) return { ...p, x: cx + (p.x - cx) * 0.55, y: p.y + 0.06 }; // far shoulder lower: tilted line
      if (i === 12) return { ...p, x: cx + (p.x - cx) * 0.55 };
      if (i === 23 || i === 24) return { ...p, x: cx + (p.x - cx) * 0.55, visibility: hipVis };
      return p;
    });
  };
  const bagAt = (hipVis) => {
    const l = pose(hipVis);
    const r = buildRig(l, frame, BAG_RIG);
    return { p: bagPose(r, l, 'shoulder', frame, { side: 'right' }), r };
  };

  it('a hip visibility drop does not move the bag (app path: BagRenderer.measurePose over time)', () => {
    const br = new BagRenderer();
    let t = 0;
    const live = (hipVis) => {
      const l = pose(hipVis);
      const r = buildRig(l, frame, BAG_RIG);
      return { p: br.measurePose({ rig: r, landmarks: l, carry: 'shoulder', frame, side: 'right', t: (t += 1 / 15) }), r };
    };
    for (let i = 0; i < 15; i++) live(0.9);
    const seen = live(0.9), low = live(0.3);
    expect(low.r.hipsEstimated).toBe(true); // still flagged: the scale is held (ScaleTracker), the status asks to step back
    expect(Math.abs(low.p.bagTop.x - seen.p.bagTop.x) / seen.p.ppmBody).toBeLessThan(0.02);
    expect(low.r.right.h.x).toBeCloseTo(seen.r.right.h.x, 6); // MediaPipe's hip, not a guess
  });

  it('missing hip landmarks are still guessed from the shoulders', () => {
    const l = pose(0.9).map((p, i) => (i === 23 || i === 24 ? undefined : p));
    const r = buildRig(l, frame, BAG_RIG);
    expect(r.hipsEstimated).toBe(true);
    expect(r.right.h.y).toBeGreaterThan(r.right.s.y);
  });
});

import { ScaleTracker } from '../src/tryon/bagPose.js';

describe('ScaleTracker: a bad pose frame does not shrink the bag', () => {
  // A rig whose body scale is `ppm` (shoulder span and torso agree).
  const rigAt = (ppm, hipsEstimated = false) => ({
    shoulderPx: ppm * SHOULDER_SPAN_M, hipsEstimated,
    sMid: { x: 0, y: 0 }, hMid: { x: 0, y: ppm * TORSO_M },
  });
  it('turning side-on, the pose collapses for a second: the scale falls no faster than stepping back (laptop clip 2026-12-03: 700 -> 260 px/m, the bag shrank to a third)', () => {
    const st = new ScaleTracker();
    for (let i = 0; i < 30; i++) st.update(rigAt(700), i / 15);
    let out;
    for (let i = 30; i < 45; i++) out = st.update(rigAt(260), i / 15);
    expect(out).toBeGreaterThan(700 * 0.7);
  });
  it('stepping back still shrinks it, and stepping closer grows it at once', () => {
    const st = new ScaleTracker();
    for (let i = 0; i < 30; i++) st.update(rigAt(700), i / 15);
    let out;
    for (let i = 30; i < 90; i++) out = st.update(rigAt(500), i / 15); // 4 s later
    expect(out).toBeCloseTo(500, 0);
    expect(st.update(rigAt(900), 90 / 15)).toBeCloseTo(900, 0);
  });
});
