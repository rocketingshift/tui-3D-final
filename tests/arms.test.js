import { describe, it, expect } from 'vitest';
import { buildRig } from '../src/tryon/rig.js';
import { mannequinLandmarks, MANNEQUIN } from '../src/tryon/mannequin.js';
import { armSegments, occluders, ArmOccluder, clipRegion, strapCutouts, needsMask } from '../src/tryon/armOcclusion.js';
import { pixelsPerMetre, bagPose } from '../src/tryon/bagPose.js';

const frame = { width: MANNEQUIN.width, height: MANNEQUIN.height };
const base = mannequinLandmarks().map((p) => ({ ...p, z: 0 }));
const rig = buildRig(base, frame);
const ppm = pixelsPerMetre(rig);
// metres -> MediaPipe z units (normalised by image width)
const zOf = (m) => (m * ppm) / frame.width;
const withZ = (lm, changes) => lm.map((p, i) => (i in changes ? { ...p, z: changes[i] } : p));
// Move landmarks to image pixels.
const at = (lm, changes) => lm.map((p, i) => (i in changes ? { ...p, x: changes[i][0] / frame.width, y: changes[i][1] / frame.height } : p));
// Person's right forearm across the belly: elbow at the side, wrist past the middle.
const rightArmAcross = (lm) => at(lm, { 14: [250, 420], 16: [340, 430] });

describe('armSegments', () => {
  it('covers upper arm, forearm and hand, starting below the shoulder top', () => {
    const segs = armSegments(rig.L, ppm);
    expect(segs).toHaveLength(3);
    // starts 30% down the upper arm so the strap on the shoulder stays visible
    expect(segs[0].a.y).toBeGreaterThan(rig.L.s.y);
    expect(segs[0].b).toEqual(rig.L.e);
    expect(segs[1].a).toEqual(rig.L.e);
    expect(segs[1].b).toEqual(rig.L.w);
    // hand extends past the wrist, continuing the forearm
    expect(segs[2].b.y).toBeGreaterThan(rig.L.w.y);
    // widths scale with body size, anatomical (not generous): a wide capsule's
    // core reached bare skin beside the arm (sample video t=20: belly pasted)
    expect(segs[0].w).toBeCloseTo(0.095 * ppm, 6);
    expect(segs[1].w).toBeCloseTo(0.075 * ppm, 6);
    expect(segs[2].w).toBeCloseTo(0.09 * ppm, 6);
  });

  it('hand follows the knuckles (pose joints 18/20), not the forearm line', () => {
    // Regression (sample video t=10.3): a hand bent at the wrist was cut
    // along the forearm line: the fingers were missed and jeans below the
    // wrist were pasted onto the bag.
    const w = { x: base[16].x * frame.width, y: base[16].y * frame.height };
    const k = [w.x + 0.07 * ppm, w.y + 0.02 * ppm]; // knuckles off to the side
    const lm = at(base, { 18: k, 20: k }).map((p, i) => (i === 18 || i === 20 ? { ...p, visibility: 0.9 } : p));
    const r = buildRig(lm, frame);
    const hand = armSegments(r.right, ppm).find((sg) => sg.part === 'hand');
    const dir = { x: hand.b.x - hand.a.x, y: hand.b.y - hand.a.y };
    expect(Math.atan2(dir.y, dir.x)).toBeCloseTo(Math.atan2(0.02, 0.07), 1);
    // reaches past the knuckles to the fingertips
    expect(Math.hypot(dir.x, dir.y)).toBeGreaterThanOrEqual(Math.hypot(0.07, 0.02) * ppm + 0.08 * ppm - 1e-6);
  });

  it('keeps the forearm of an arm running out of the picture (wrist visibility 0.3-0.5)', () => {
    // Regression (sample video, phone crop, t=32.7): the arm hung at the
    // frame edge, wrist just outside (visibility < 0.5); the visible part of
    // the forearm over the bag was not cut out.
    const edge = base.map((p, i) => (i === 16 ? { ...p, visibility: 0.4 } : p));
    expect(armSegments(buildRig(edge, frame).L, ppm).map((s) => s.part)).toEqual(['upper', 'fore', 'hand']);
  });

  it('hand reaches the fingertips: 17 cm from the wrist, 8 cm past the knuckles', () => {
    // Regression (sample video t=1.0): fingertips resting on the other arm,
    // over the crossbody strap, were outside the 12 cm hand capsule.
    const hand = armSegments(rig.L, ppm).find((sg) => sg.part === 'hand');
    expect(Math.hypot(hand.b.x - hand.a.x, hand.b.y - hand.a.y)).toBeCloseTo(0.17 * ppm, 3);
  });

  it('drops the forearm and hand when the wrist is not visible', () => {
    const hidden = base.map((p, i) => (i === 16 ? { ...p, visibility: 0.1 } : p));
    expect(armSegments(buildRig(hidden, frame).L, ppm)).toHaveLength(1);
  });

  it('returns nothing without a visible elbow', () => {
    const hidden = base.map((p, i) => (i === 14 ? { ...p, visibility: 0.1 } : p));
    expect(armSegments(buildRig(hidden, frame).L, ppm)).toEqual([]);
  });
});

// LayerOrder results (layerOrder.js): everything in front, or one part behind.
const allFront = { parts: ['right', 'left'].flatMap((side) => ['upper', 'fore', 'hand'].map((part) => ({ side, part, front: true }))), bagBehindBody: false };
const withBehind = (side, part) => ({ ...allFront, parts: allFront.parts.map((p) => (p.side === side && p.part === part ? { ...p, front: false } : p)) });

describe('occluders', () => {
  const parts = (segs) => segs.map((s) => s.part).sort();
  const of = (segs, side) => parts(segs.filter((s) => s.side === side));

  it('shoulder carry, relaxed arms: the hanging arm is drawn in front of the bag', () => {
    // Shopper's rule: nobody carries a bag with the arm behind it. (The old
    // rule left the hanging arm behind the bag because the person mask was too
    // coarse; the arm matte now trims the edge.)
    const o = occluders(rig, base, 'shoulder', frame, ppm, null, allFront, 'right');
    expect(of(o.body, 'right')).toEqual(['fore', 'hand', 'upper']);
    expect(o.strap).toEqual([]);
    expect(o.wholePerson).toBe(false);
  });

  it('anatomical arm width, the same over the torso (the matte decides the edge)', () => {
    const lm = rightArmAcross(base);
    const o = occluders(buildRig(lm, frame), lm, 'crossbody', frame, ppm, null, allFront, 'right');
    expect(Math.max(...o.body.filter((s) => s.part === 'fore').map((s) => s.w))).toBeCloseTo(0.075 * ppm, 6);
  });

  it('an arm part behind the bag is not drawn over it', () => {
    const o = occluders(rig, base, 'shoulder', frame, ppm, null, withBehind('right', 'hand'), 'right');
    expect(of(o.body, 'right')).toEqual(['fore', 'upper']);
  });

  it('the bag behind the body: the whole person covers it', () => {
    expect(occluders(rig, base, 'shoulder', frame, ppm, null, { ...allFront, bagBehindBody: true }, 'right').wholePerson).toBe(true);
  });

  it('crossbody: the strap on the chest goes under the forearms and hands only', () => {
    const o = occluders(rig, base, 'crossbody', frame, ppm, null, allFront, 'right');
    // Regression: crossed arms hid the whole strap when the upper arms counted too.
    expect(parts(o.strap)).toEqual(['fore', 'fore', 'hand', 'hand']);
  });

  it('hand carry held in the hand: only the gripping fingers cover the handle top', () => {
    const o = occluders(rig, base, 'hand', frame, ppm, 'hand', allFront, 'right');
    expect(o.strap).toEqual([]);
    // The holding arm is above the hanging bag: it never covers the bag body.
    expect(of(o.body, 'right')).toEqual([]);
    expect(parts(o.body.filter((s) => !s.side))).toEqual(['grip']);
    // Regression: the whole hand (12 cm wide, 12 cm long) used to hide the
    // handle completely, so the bag seemed to float.
    const g = o.body.find((s) => s.part === 'grip');
    const p = bagPose(rig, base, 'hand', frame, { handleHeight: 0.09 });
    expect(g.b.y + g.w / 2).toBeLessThan(p.pivot.y + 0.035 * ppm);
    expect(g.w).toBeLessThan(0.07 * ppm);
  });

  it('locates the grip from the fingers even if the elbow is hidden', () => {
    const points = at(base, { 18: [226, 511], 20: [226, 525] });
    points[14].visibility = 0;
    points[18].visibility = points[20].visibility = 1;
    const bent = buildRig(points, frame);
    const pose = bagPose(bent, points, 'hand', frame);
    const o = occluders(bent, points, 'hand', frame, ppm, pose.hold, allFront, 'right');
    expect(o.body.find((s) => s.part === 'grip').b).toEqual(pose.pivot);
  });

  it('hand carry: the other arm covers the bag only when clearly seen', () => {
    // iPhone clip 2026-12-03: the left arm hidden behind the bag read 0.5-0.75
    // and its matte pasted a band of shirt over the bag.
    const guessed = base.map((p) => ({ ...p }));
    guessed[13].visibility = 0.76;
    guessed[15].visibility = 0.59;
    const o = occluders(buildRig(guessed, frame), guessed, 'hand', frame, ppm, 'hand', allFront, 'right');
    expect(of(o.body, 'left')).toEqual([]);
    // Seen and clearly in front of the bag hand (15 cm nearer the camera): over the bag.
    const inFront = withZ(base, { 13: zOf(-0.15), 15: zOf(-0.15) });
    const seen = occluders(rig, inFront, 'hand', frame, ppm, 'hand', allFront, 'right');
    expect(of(seen.body, 'left')).toEqual(['fore', 'hand', 'upper']);
  });

  it('hand carry: the other arm, seen but behind the bag hand, does not cover the bag', () => {
    // Laptop clip 2026-12-03 t=25: turning, the bag swung in front of the left
    // arm (left wrist 15 cm farther than the right in the pose's depth); the
    // left arm's matte cut a strip of shirt through the bag.
    const behind = withZ(base, { 13: zOf(-0.03), 15: zOf(-0.15), 14: zOf(-0.15), 16: zOf(-0.3) });
    const o = occluders(rig, behind, 'hand', frame, ppm, 'hand', allFront, 'right');
    expect(of(o.body, 'left')).toEqual([]);
    // the same depth as the bag hand: beside it, not in front either
    const level = occluders(rig, base, 'hand', frame, ppm, 'hand', allFront, 'right');
    expect(of(level.body, 'left')).toEqual([]);
  });

  it('side left: the left arm is the near arm', () => {
    const o = occluders(rig, withZ(base, { 14: zOf(-0.15), 16: zOf(-0.15) }), 'hand', frame, ppm, 'hand', allFront, 'left');
    expect(of(o.body, 'left')).toEqual([]);
    expect(of(o.body, 'right')).toEqual(['fore', 'hand', 'upper']);
  });
});

describe('clipRegion', () => {
  it('lets a part paint only as far as its matte prior reaches (1.5 x half width)', () => {
    // Regression (sample video t=34, crossbody): the strap region was 3x the
    // forearm width, so the upper arm's matte (same side) was pasted over the
    // strap, which runs over the upper arm.
    const segs = [{ part: 'fore', side: 'left', a: { x: 0, y: 0 }, b: { x: 0, y: 10 }, w: 40 }];
    expect(clipRegion(segs)[0].w).toBeCloseTo(40 * 1.5, 6);
    expect(clipRegion(segs)[0].a).toEqual(segs[0].a);
  });
});

describe('strapCutouts', () => {
  it('the upper arm (shoulder end) is cut out of the crossbody strap region', () => {
    // Regression (sample video t=35): the strap runs over the shoulder, on top
    // of the upper arm; the same-side matte pasted the black top under the
    // upper-arm capsule onto the strap, which looked faded.
    const segs = [
      { part: 'upper', side: 'left', a: { x: 0, y: 0 }, b: { x: 0, y: 100 }, w: 40 },
      { part: 'fore', side: 'left', a: { x: 0, y: 100 }, b: { x: 80, y: 100 }, w: 30 },
    ];
    const cut = strapCutouts(segs);
    expect(cut).toHaveLength(1);
    expect(cut[0].a).toEqual({ x: 0, y: 0 });
    // Its round end stays clear of the forearm (sample video t=1.0: the left
    // forearm crossing the strap just below the elbow was cut away):
    // elbow 100 - cut radius 20 - forearm half width 15.
    expect(cut[0].w).toBeCloseTo(40, 6);
    expect(cut[0].b.y + cut[0].w / 2).toBeLessThanOrEqual(100 - 15 + 1e-6);
    // an upper arm too short to cut anything safely: nothing
    expect(strapCutouts([{ ...segs[0], b: { x: 0, y: 30 } }, segs[1]])).toEqual([]);
  });
});

describe('needsMask', () => {
  // Regression (final review): with every arm part in front by default, the
  // person mask (a GPU readback, several ms on a phone) was read on nearly
  // every frame, also with the arms nowhere near the bag.
  const pose = bagPose(rig, base, 'shoulder', frame, { side: 'right' });
  const segs = clipRegion(occluders(rig, base, 'shoulder', frame, ppm, pose.hold, null, 'right').body);
  const right = Math.max(...segs.flatMap((sg) => [sg.a.x + sg.w / 2, sg.b.x + sg.w / 2]));

  it('no bag box known yet: read the mask', () => {
    expect(needsMask(rig, base, pose, frame)).toBe(true);
  });

  it('arms well away from the last bag box: no mask', () => {
    const far = { x: right + 0.15 * ppm, y: 0, w: 40, h: frame.height };
    expect(needsMask(rig, base, pose, frame, null, far)).toBe(false);
  });

  it('within 10 cm of the bag box (the bag may have moved): read the mask', () => {
    const near = { x: right + 0.08 * ppm, y: 0, w: 40, h: frame.height };
    expect(needsMask(rig, base, pose, frame, null, near)).toBe(true);
  });
});

describe('ArmOccluder.segments (arm capsules from this camera frame)', () => {
  // User (iPhone clip 2026-12-01 20:55): "the mask lags when I move fast": a
  // fast-moving forearm vanished behind the bag. The capsules came from the
  // smoothed joints (behind the arm in the picture) and an arm faster than
  // 1.5 m/s was dropped on purpose. The matte cuts pixels of THIS camera frame,
  // so its capsules come from this frame's raw joints, at any speed.
  const lm = base;
  const raw = rig;
  const moved = (rig, dx) => ({ ...rig, right: { ...rig.right, e: { ...rig.right.e, x: rig.right.e.x + dx / 2 }, w: { ...rig.right.w, x: rig.right.w.x + dx } } });
  const args = (rig, armRig, t) => ({ rig, armRig, landmarks: lm, carry: 'crossbody', frame, ppm, hold: null, layer: allFront, side: 'right', t });
  const end = (segs, part) => segs.body.find((s) => s.side === 'right' && s.part === part);

  it('capsules follow the raw joints, not the smoothed (lagging) ones', () => {
    const o = new ArmOccluder();
    const now = moved(raw, 0.15 * ppm); // the arm is 15 cm further in this frame
    const segs = o.segments(args(raw, now, 0)); // smoothed rig still at the old place
    expect(end(segs, 'fore').b.x).toBeCloseTo(now.right.w.x, 3);
  });

  it('a fast arm (3 m/s) is still drawn over the bag', () => {
    const o = new ArmOccluder();
    for (let i = 0; i < 5; i++) o.segments(args(raw, { ...raw }, i / 30)); // 5 frames, arm still
    const fast = moved(raw, (3 * ppm) / 30);
    const segs = o.segments(args(raw, fast, 5 / 30));
    expect(end(segs, 'fore')).toBeTruthy();
    expect(end(segs, 'hand')).toBeTruthy();
  });

  it('without raw joints it uses the smoothed rig', () => {
    const segs = new ArmOccluder().segments(args(raw, null, 0));
    expect(end(segs, 'fore').b.x).toBeCloseTo(raw.right.w.x, 3);
  });
});
