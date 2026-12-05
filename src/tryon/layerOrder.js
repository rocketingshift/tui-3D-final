// Which arm parts are in front of the bag, from 3D depth.
//
// Rule (decided with the shopper's eye in mind: "nobody wears a bag with the
// arm behind it"): every arm part is IN FRONT of the bag by default. A part is
// behind only when it is clearly farther from the camera than the bag: more
// than 30 cm. On the sample video MediaPipe's arm depth was biased ~10 cm
// forward with ±10 cm noise, so anything closer than that is not trusted.
// Hysteresis (behind at 30 cm, back in front under 22 cm) stops flicker.
//
// Depth is compared along the camera axis, not "behind the back": with the
// back to the camera the arm nearest the camera is in front, and side-on with
// the bag on the near side the far arm is hidden by the bag.

const SIDES = {
  right: { s: 12, e: 14, w: 16 },
  left: { s: 11, e: 13, w: 15 },
};
const PARTS = ['upper', 'fore', 'hand'];
const HAND_REACH_M = 0.08; // middle of the hand, past the wrist
// The bag is behind the body when its anchor is farther than the hip on its
// own side by more than BEHIND_ON (and stays behind until under BEHIND_OFF).
// The near hip, not the hips' middle: the bag's depth is measured from that
// hip, so their noise cancels; the middle went "behind" at a 27° turn.
// On at: shoulder/hand carry ~45-50° turned away, crossbody ~110°.
const BEHIND_ON = 0.06;
const BEHIND_OFF = 0.03;
// Also behind once the bag's side is turned away from the camera by 45° (back in
// front under 35°): on the user's iPhone the depth rule had not fired at 53° and
// the bag was drawn over the body as an edge-on sliver. Behind = the person
// mask covers it, so a bag sticking out past the body stays visible there.
const AWAY_ON = Math.sin((45 * Math.PI) / 180);
const AWAY_OFF = Math.sin((35 * Math.PI) / 180);

const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

export class LayerOrder {
  constructor({ behindM = 0.3, frontM = 0.22 } = {}) {
    this.behindM = behindM;
    this.frontM = frontM;
    this.reset();
  }

  reset() {
    this.state = {}; // 'right.fore' -> front (bool)
    this.behindBody = false;
  }

  /** Midpoint of each arm part in world metres, or null if a joint is missing. */
  partPoint(body, side, part) {
    const j = SIDES[side];
    const s = body.world(j.s), e = body.world(j.e), w = body.world(j.w);
    if (part === 'upper') return s && e ? mid(s, e) : null;
    if (part === 'fore') return e && w ? mid(e, w) : null;
    if (!e || !w) return null;
    const d = [w[0] - e[0], w[1] - e[1], w[2] - e[2]];
    const l = Math.hypot(d[0], d[1], d[2]) || 1;
    return [w[0] + (d[0] / l) * HAND_REACH_M, w[1] + (d[1] / l) * HAND_REACH_M, w[2] + (d[2] / l) * HAND_REACH_M];
  }

  /**
   * @param body  body frame (bodyFrame.js) or null
   * @param pose  bag pose (bagPose.js): uses side and bagDepth
   * @returns { parts: [{ side, part, front }], bagBehindBody }
   */
  update(body, pose) {
    const parts = [];
    const usable = body && pose && pose.bagDepth != null;
    for (const side of ['right', 'left']) {
      for (const part of PARTS) {
        const key = `${side}.${part}`;
        let front = true;
        if (usable) {
          const p = this.partPoint(body, side, part);
          if (p) {
            const behindBy = body.depth(p) - pose.bagDepth;
            const was = this.state[key] ?? true;
            front = was ? behindBy <= this.behindM : behindBy < this.frontM;
          }
        }
        this.state[key] = front;
        parts.push({ side, part, front });
      }
    }
    let bagBehindBody = false;
    if (usable) {
      const was = this.behindBody;
      const hip = body.world(pose.side === 'left' ? 23 : 24);
      // Hand carry: the bag hangs from a hand seen in the picture, and the
      // wrist's depth is the least reliable one (read 6+ cm behind the hip with
      // the hand held in front of the belly: the person was pasted over the bag
      // and only its outline showed, iPhone clip 2026-12-03). Turn only.
      if (hip && pose.carry !== 'hand') {
        const by = pose.bagDepth - body.depth(hip);
        bagBehindBody = was ? by >= BEHIND_OFF : by > BEHIND_ON;
      }
      if (Number.isFinite(body.yaw)) {
        // body.yaw > 0 turns the person's right side away (same sense as bagPose)
        const away = Math.sin((pose.side === 'left' ? -1 : 1) * body.yaw);
        bagBehindBody ||= was ? away >= AWAY_OFF : away >= AWAY_ON;
      }
    }
    this.behindBody = bagBehindBody;
    return { parts, bagBehindBody };
  }
}
