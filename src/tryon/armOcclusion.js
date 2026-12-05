// Arms in front of the bag (occlusion).
//
// The bag is drawn on top of the video, so by default it covers the arm it
// hangs beside. To fix that we cut the arm back out of the video and draw it
// over the bag:
//
//   arm pixels = video  x  person mask (MediaPipe)  x
//                ( arm parts in front of the bag   x  bag footprint
//                + arm parts in front of the strap x  strap footprint )
//
// The footprints keep the effect to where the bag and strap actually are, so
// garments and everything else are left alone. The bag body and the strap have
// separate rules: a strap lying on the chest is always under the arms, while
// the bag itself is only covered by an arm that is in front of the body.
//
// Which arm parts are in front comes from LayerOrder (layerOrder.js, 3D depth,
// in front by default). The capsules here only mark roughly where each arm is;
// the edge itself comes from the arm matte.

import { maskToAlpha } from './maskAlpha.js';
import { handGrip } from './handCarry.js';
import { partsOnGrid } from './armParts.js';
import { armMatte, matteRoi, shiftPrev, guidedFilter, armMotion, matteGrid, matteScaleFor, sharpAlpha } from './armMatte.js';

// Arm thickness in metres, anatomical (slim adult). The matte's prior reaches
// 1.5x this, so the edge can grow to a wider arm or sleeve where the colours
// differ. Not generous on purpose: a wide capsule's core reached bare skin
// beside the arm (sample video t=20) and pasted the belly onto the bag.
const UPPER_W = 0.095;
const FORE_W = 0.075;
const HAND_W = 0.09;
// How far (x full width) a part may paint: the matte prior's outer edge (armMatte.js capsulePrior outer = 1.5).
const REGION = 1.5;
const WRIST_VIS_LOW = 0.3; // with a visible elbow
const HAND_LEN = 0.17; // wrist -> fingertips (adult hand ~18 cm; 12 cm missed fingertips resting on the other arm)
const FINGER_PAST = 0.08; // knuckles -> fingertips
const GRIP_W = 0.06;
// The arm outline shown is smoothed over ~2 frame px (sharpAlpha): the matte's
// contour wiggled by a few px where skin and shirt are alike (iPhone clip 20:55).
const EDGE_SMOOTH_PX = 2;
const UPPER_START = 0.3; // start the upper arm below the shoulder, so the strap on top stays visible

const lerp = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

/**
 * Capsules (thick rounded line segments) covering one arm, in image pixels.
 * @param side  rig.L or rig.R
 * @param ppm   pixels per metre at body depth
 */
export function armSegments(side, ppm) {
  if (!side?.s || !side.e?.ok) return [];
  const segs = [{ part: 'upper', a: lerp(side.s, side.e, UPPER_START), b: side.e, w: UPPER_W * ppm }];
  // A wrist just outside the picture reads 0.3-0.5 visibility; its forearm still crosses the bag.
  if (side.w?.ok || side.w?.vis >= WRIST_VIS_LOW) {
    segs.push({ part: 'fore', a: side.e, b: side.w, w: FORE_W * ppm });
    // Hand direction: toward the knuckles when tracked (the hand bends at the
    // wrist), else along the forearm. It reaches FINGER_PAST past the knuckles.
    const kn = side.k?.ok && Math.hypot(side.k.x - side.w.x, side.k.y - side.w.y) > 0.02 * ppm ? side.k : null;
    const from = kn ? side.w : side.e;
    const to = kn || side.w;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const l = Math.hypot(dx, dy) || 1;
    const len = kn ? Math.max(HAND_LEN * ppm, l + FINGER_PAST * ppm) : HAND_LEN * ppm;
    const tip = { x: side.w.x + (dx / l) * len, y: side.w.y + (dy / l) * len };
    segs.push({ part: 'hand', a: side.w, b: tip, w: HAND_W * ppm });
  }
  return segs;
}

/**
 * The arm capsules to draw over the bag body and over the strap.
 * - Bag body: every arm part LayerOrder puts in front (by default all of them).
 * - Hand carry held in the hand: of that arm only the gripping fingers cover
 *   the handle (not the bag body below it); the rest of the handle shows
 *   below the hand (else the bag seems to float).
 * - Crossbody strap: under the forearms and hands only (it runs inside the
 *   upper arms, over the shoulder). Shoulder strap: nothing covers it.
 * - Bag behind the body (turned away): the whole person covers it.
 *
 * @param layer  LayerOrder.update result, or null (= every part in front)
 * @param side   'right' | 'left': the person's side the bag is on
 * @returns { body, strap, wholePerson }; segments carry side ('right'|'left') and part
 */
export function occluders(rig, landmarks, carry, frame, ppm, hold = null, layer = null, side = 'right', handCaps = null) {
  const isFront = (sd, part) => !layer || layer.parts.find((p) => p.side === sd && p.part === part)?.front !== false;
  const sideJoints = (sd) => rig[sd] || (sd === 'right' ? rig.L : rig.R);
  const arm = (sd) => armSegments(sideJoints(sd), ppm).map((sg) => ({ ...sg, side: sd }));
  const near = side === 'left' ? 'left' : 'right';
  const body = [];
  const strap = [];
  for (const sd of ['right', 'left']) {
    for (const sg of arm(sd)) {
      if (!isFront(sd, sg.part)) continue;
      // Bag in this hand: it hangs below the hand, so this arm is above it and
      // never in front of the bag body (its matte punched shirt-coloured holes
      // in the bag, iPhone clip 2026-12-03). Only the fingers cover the handle.
      if (sd === near && carry === 'hand' && hold === 'hand') continue;
      // Hand carry, the other arm: over a bag held in front of the body only
      // when clearly seen. Hidden behind the bag/body, MediaPipe still guesses
      // it (visibility 0.5-0.75) and its matte pasted a band of shirt over the
      // bag; a hand really in front reads 0.96+ (iPhone clip 2026-12-03).
      // ...and only when nearer the camera than the bag hand: the bag hangs at
      // that hand's depth. Seen but behind it, its matte cut a strip of shirt
      // through the bag (laptop clip 2026-12-03 t=25, turning).
      if (sd !== near && carry === 'hand' && !(farArmSeen(sideJoints(sd), sg.part) && farArmInFront(landmarks, sd, sg.part, frame, ppm))) continue;
      body.push(sg);
      if (carry === 'crossbody' && sg.part !== 'upper') strap.push(sg);
    }
  }
  if (carry === 'hand' && hold === 'hand') {
    // Hand model tracked: its fingers and palm; else a grip capsule from the pose's hand points.
    if (handCaps?.length) body.push(...handCaps);
    else {
      const g = gripSegment(sideJoints(near), ppm);
      if (g) body.push(g);
    }
  }
  return { body, strap, wholePerson: !!layer?.bagBehindBody };
}

const FAR_ARM_VIS = 0.8;
const FAR_ARM_FRONT_M = 0.05; // nearer the camera than the bag hand by this much (pose depth)
const POSE_IDX = { right: { e: 14, w: 16 }, left: { e: 13, w: 15 } };
function farArmInFront(landmarks, sd, part, frame, ppm) {
  const other = sd === 'right' ? 'left' : 'right';
  const z = (i) => landmarks?.[i]?.z;
  const far = part === 'upper' ? z(POSE_IDX[sd].e) : z(POSE_IDX[sd].w);
  const bagHand = z(POSE_IDX[other].w);
  if (far == null || bagHand == null) return true; // no depth: as before
  return ((bagHand - far) * frame.width) / ppm >= FAR_ARM_FRONT_M;
}
function farArmSeen(j, part) {
  const vis = (p) => p?.vis ?? (p?.ok ? 1 : 0);
  return part === 'upper' ? vis(j?.e) >= FAR_ARM_VIS : vis(j?.w) >= FAR_ARM_VIS && vis(j?.e) >= FAR_ARM_VIS;
}

/**
 * Clear the half of the canvas past a line: the bag body side of the bag's
 * top edge (clip = { x, y } on the edge, { dx, dy } toward the bag body, video
 * coordinates). The fingers around the handle never cover the bag body.
 */
function clearBeyond(g, clip, mirror, frame) {
  const x = mirror ? frame.width - clip.x : clip.x;
  const dx = mirror ? -clip.dx : clip.dx;
  const { y, dy } = clip;
  const R = 4 * (frame.width + frame.height);
  const px = -dy, py = dx; // along the edge
  g.save();
  g.globalCompositeOperation = 'destination-out';
  g.beginPath();
  g.moveTo(x + px * R, y + py * R);
  g.lineTo(x - px * R, y - py * R);
  g.lineTo(x - px * R + dx * R, y - py * R + dy * R);
  g.lineTo(x + px * R + dx * R, y + py * R + dy * R);
  g.closePath();
  g.fill();
  g.restore();
}

/** Integer box clipped to the frame. */
function clipBox(b, frame) {
  const x0 = Math.max(0, Math.floor(b.x)), y0 = Math.max(0, Math.floor(b.y));
  const x1 = Math.min(frame.width, Math.ceil(b.x + b.w)), y1 = Math.min(frame.height, Math.ceil(b.y + b.h));
  return { x: x0, y: y0, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0) };
}

/** Where each part may paint over the bag: its capsule out to the matte prior's edge. */
export function clipRegion(segs) {
  return segs.map((sg) => ({ ...sg, w: sg.w * REGION }));
}

/**
 * Parts of the strap region to cut away: the shoulder end of each upper arm,
 * stopping clear of the forearm at the elbow. A crossbody strap runs over the shoulder
 * on top of the upper arm; only forearms and hands cross over it. The arm's
 * matte is one per side, so without this the upper arm's matte (and whatever
 * it wrongly took in, e.g. a dark top) was pasted on the strap.
 */
export function strapCutouts(segs) {
  const out = [];
  for (const up of segs.filter((sg) => sg.part === 'upper')) {
    const fore = segs.find((sg) => sg.part === 'fore' && sg.side === up.side);
    const dx = up.b.x - up.a.x, dy = up.b.y - up.a.y;
    const len = Math.hypot(dx, dy);
    // stop so the round end (radius w/2) stays clear of the forearm leaving the elbow
    const keep = len - up.w / 2 - (fore ? fore.w / 2 : 0);
    if (!(len > 0) || keep <= 0) continue;
    out.push({ ...up, b: { x: up.a.x + (dx / len) * keep, y: up.a.y + (dy / len) * keep } });
  }
  return out;
}

/**
 * Whether this frame needs the person mask at all. Reading it back from the
 * GPU costs several ms on a phone.
 */
export function needsMask(rig, landmarks, pose, frame, layer = null, bagBox = null) {
  if (!rig || !pose) return false;
  const o = occluders(rig, landmarks, pose.carry, frame, pose.ppmBody, pose.hold, layer, pose.side, pose.handCaps);
  if (o.wholePerson) return true;
  const segs = clipRegion([...o.body, ...o.strap]);
  if (!segs.length) return false;
  if (!bagBox) return true; // where the bag is drawn is not known yet
  // Only when an arm's paint region comes near the last frame's bag box
  // (grown by 10 cm: the bag and the arm may have moved since).
  const g = 0.1 * pose.ppmBody;
  const x0 = bagBox.x - g, y0 = bagBox.y - g, x1 = bagBox.x + bagBox.w + g, y1 = bagBox.y + bagBox.h + g;
  return segs.some((sg) => {
    const r = sg.w / 2;
    return Math.max(sg.a.x, sg.b.x) + r > x0 && Math.min(sg.a.x, sg.b.x) - r < x1 && Math.max(sg.a.y, sg.b.y) + r > y0 && Math.min(sg.a.y, sg.b.y) - r < y1;
  });
}

/** The gripping hand: wrist to the grip point (see bagPose hand carry). */
export function gripSegment(side, ppm) {
  const grip = handGrip(side, ppm);
  return grip && { part: 'grip', a: side.w, b: grip, w: GRIP_W * ppm };
}

export class ArmOccluder {
  constructor() {
    this.matteScale = 1; // 0.5: faster, edge ~1 px coarser (?matte=half)
    this.budget = Infinity; // matte pixels per arm; shrinks on a slow device (adaptBudget)
    this.maskCanvas = null; // person mask as alpha, at reduced resolution
    this.layer = null;
    this.hasMask = false;
    this.partsLatest = null; // ArmParts.latest when ?arms=parts
  }

  clear() {
    this.hasMask = false;
  }

  /** Copy a MediaPipe MPMask (person probability) into our own small canvas. */
  setMaskFromMP(mpMask) {
    const w = mpMask.width;
    const h = mpMask.height;
    if (!w || !h) return;
    this.setMaskAlpha(maskToAlpha(mpMask.getAsFloat32Array(), w, h));
  }

  /** The person mask as alpha ({ w, h, alpha }, from maskToAlpha: here or in the vision worker). */
  setMaskAlpha({ w, h, alpha }) {
    const c = this.ensureMask(w, h);
    const g = c.getContext('2d');
    const img = g.createImageData(w, h);
    const px = img.data;
    for (let i = 0, o = 0; i < alpha.length; i++, o += 4) {
      px[o] = px[o + 1] = px[o + 2] = 255;
      px[o + 3] = alpha[i];
    }
    g.putImageData(img, 0, 0);
    this.hasMask = true;
  }

  /** Use an image whose alpha is the person (the drawn mannequin). */
  setMaskFromImage(img, width, height) {
    const c = this.ensureMask(width, height);
    const g = c.getContext('2d');
    g.clearRect(0, 0, width, height);
    g.drawImage(img, 0, 0, width, height);
    this.hasMask = true;
  }

  ensureMask(w, h) {
    if (!this.maskCanvas) this.maskCanvas = document.createElement('canvas');
    if (this.maskCanvas.width !== w || this.maskCanvas.height !== h) {
      this.maskCanvas.width = w;
      this.maskCanvas.height = h;
    }
    return this.maskCanvas;
  }

  /**
   * Build the arm layer in display coordinates (same as the bag layer).
   * Returns a canvas to draw over the bag, or null when nothing covers it.
   *
   * Each arm in front gets its own matte (armMatte.js) inside the bag's
   * region: its edge follows the real arm in the camera image. The matte is
   * then clipped to the bag footprint (and, for the crossbody strap, to the
   * strap). A bag behind the body is covered by the whole person instead.
   *
   * @param source     the image drawn as the background (video, photo, mannequin), in video coordinates
   * @param layer      LayerOrder.update result (which arm parts are in front), or null
   * @param side       'right' | 'left': the person's side the bag is on
   * @param bagBox     the bag's box on screen if known (display coordinates), else found from bagLayer
   * @param shadow     {blur, dx, dy} of the drop shadow drawn under the bag, so
   *                   the arm also covers the shadow the bag casts on it
   */
  render({ source, rig, armRig = null, landmarks, carry, hold = null, side = 'right', layer = null, frame, ppm, mirror, bagLayer, strapLayer = null, shadow = null, gripClip = null, handCaps = null, bagBox = null }) {
    if (!rig || !bagLayer || !(ppm > 0)) return null;
    const t0 = performance.now();
    this.perfParts = { read: 0, js: 0 };
    if (rig !== this.matteRig) this.lastRoiPx = 0; // largest ROI of this camera frame
    this.matteRig = rig;
    const segs = this.segments({ rig, armRig, landmarks, carry, frame, ppm, hold, layer, side, handCaps });
    // The bag's box first (from the bag alone), grown by the shadow's reach;
    // everything below works inside it only (fill rate on phones).
    // bagBox: known from the 3D model (display coordinates); else read from the layer's alpha.
    const onScreen = (b) => b.x < frame.width && b.y < frame.height && b.x + b.w > 0 && b.y + b.h > 0;
    const bag = bagBox ? (onScreen(bagBox) ? clipBox(bagBox, frame) : null) : this.alphaBox(bagLayer, frame);
    this.lastBagBox = null;
    if (!bag) return null;
    const grow = 8 + (shadow ? 2 * shadow.blur + Math.max(Math.abs(shadow.dx), Math.abs(shadow.dy)) : 0);
    const dbox = clipBox({ x: bag.x - grow, y: bag.y - grow, w: bag.w + 2 * grow, h: bag.h + 2 * grow }, frame); // display coordinates
    const foot = this.footprint(bagLayer, shadow, dbox);
    let box = { ...dbox };
    const vbox = mirror ? { ...dbox, x: frame.width - dbox.x - dbox.w } : dbox; // same area, video coordinates
    const part = (ctx, img, b = dbox) => ctx.drawImage(img, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
    if (mirror) box = { ...box, x: frame.width - box.x - box.w }; // into video coordinates
    // Kept also without a mask: needsMask uses it to decide whether the next frame needs one.
    this.lastBagBox = box;
    if (!this.hasMask) {
      this.perfMatte = null;
      return null;
    }

    // Per arm (or the whole person): 1) arm pixels = matte x camera image, in
    // video coordinates; 2) where THIS arm may paint, in display coordinates;
    // 3) their product goes onto the layer. Per arm, so one arm's rules never
    // let the other arm's matte through (crossed arms over a crossbody strap).
    this.mattes ||= {};
    const near = side === 'left' ? 'left' : 'right';
    const pad = 0.03 * ppm;
    const L = this.canvas('layer', frame);
    const g = L.getContext('2d');
    g.clearRect(0, 0, L.width, L.height);
    let any = false;
    const jobs = [];
    if (segs.wholePerson) {
      // Bag behind the body: the person covers it. Edge from the person mask, snapped to the image.
      const caps = [{ a: { x: box.x + box.w / 2, y: box.y }, b: { x: box.x + box.w / 2, y: box.y + box.h }, w: box.w * 2 }];
      jobs.push({ key: 'person', roi: matteRoi(box, caps, frame, pad), caps: null });
    } else {
      for (const sd of ['right', 'left']) {
        const mine = (sg) => sg.side === sd || (!sg.side && sd === near);
        const body = segs.body.filter(mine);
        const strap = segs.strap.filter(mine);
        const caps = [...body, ...strap];
        const roi = caps.length ? matteRoi(box, caps, frame, pad) : null;
        if (!roi) {
          this.mattes[sd] = null;
          continue;
        }
        jobs.push({ key: sd, roi, caps, body, strap });
      }
    }
    for (const job of jobs) {
      const A = this.canvas('armPix', frame);
      const ag = A.getContext('2d');
      ag.clearRect(0, 0, A.width, A.height);
      if (!this.paintMatte(ag, source, frame, job.roi, job.caps, ppm, job.key)) continue;
      const region = this.canvas('region', frame);
      const rg = region.getContext('2d');
      rg.clearRect(0, 0, region.width, region.height);
      if (job.key === 'person') {
        part(rg, foot);
        // Crossbody, back to the camera: the strap runs over the back (shoulder
        // to hip, the same line in the picture), so the person does not cover it.
        if (carry === 'crossbody' && strapLayer) {
          rg.globalCompositeOperation = 'destination-out';
          part(rg, strapLayer);
          rg.globalCompositeOperation = 'source-over';
        }
      } else {
        // Bag body: this arm's reach (the matte decides the edge inside it) x footprint.
        this.capsules(rg, clipRegion(job.body), mirror);
        // Hand carry: the gripping fingers stop at the top of the bag body.
        if (gripClip && carry === 'hand' && job.key === near) clearBeyond(rg, gripClip, mirror, frame);
        rg.globalCompositeOperation = 'destination-in';
        part(rg, foot);
        // Crossbody: the strap has its own rule (below), not the bag body's.
        if (carry === 'crossbody' && strapLayer) {
          rg.globalCompositeOperation = 'destination-out';
          part(rg, strapLayer);
        }
        rg.globalCompositeOperation = 'source-over';
        if (job.strap.length && strapLayer) {
          // Strap: this arm's forearm/hand reach, minus its own upper arm's shoulder end.
          const T = this.canvas('strapRegion', frame);
          const tg = T.getContext('2d');
          tg.clearRect(0, 0, T.width, T.height);
          this.capsules(tg, clipRegion(job.strap), mirror);
          tg.globalCompositeOperation = 'destination-out';
          this.capsules(tg, strapCutouts(job.body), mirror);
          tg.globalCompositeOperation = 'destination-in';
          part(tg, strapLayer);
          tg.globalCompositeOperation = 'source-over';
          part(rg, T);
        }
      }
      // this arm's pixels x its region -> layer
      const P = this.canvas('armPart', frame);
      const pg = P.getContext('2d');
      pg.clearRect(0, 0, P.width, P.height);
      pg.save();
      if (mirror) {
        pg.translate(P.width, 0);
        pg.scale(-1, 1);
      }
      part(pg, A, vbox);
      pg.restore();
      pg.globalCompositeOperation = 'destination-in';
      part(pg, region);
      pg.globalCompositeOperation = 'source-over';
      part(g, P);
      any = true;
    }
    this.perfMatte = performance.now() - t0;
    if (!any) return null;
    return L;
  }

  /**
   * Matte one arm (or the whole person) in `roi` and paint camera pixels with
   * that alpha into `g` (video coordinates). Keeps the matte for the next frame.
   */
  paintMatte(g, source, frame, roi, caps, ppm, key) {
    if (!roi) return false;
    // Same pose as last time (the screen redraws faster than the camera): the
    // alpha is still right; only the camera pixels are taken again. Computing
    // it again would also blend it with itself in time.
    const cached = (this.alphaCache ||= {})[key];
    if (cached && cached.rig === this.matteRig) {
      this.pasteAlpha(g, source, cached);
      return true;
    }
    const tr = performance.now();
    // The alpha is computed on a grid at matteScale (1 = full size; 0.5 halves
    // the GPU readback and JS cost, at ~1 px edge accuracy); the camera pixels
    // are pasted at full size and the alpha is scaled up by the GPU (bilinear).
    // Coarser grid for big ROIs (person close to the camera): bounded cost.
    this.lastRoiPx = Math.max(this.lastRoiPx || 0, roi.w * roi.h);
    const scale = matteScaleFor(roi, this.matteScale || 1, this.budget ?? Infinity);
    const G = matteGrid(roi, caps || [], ppm, scale, frame);
    const sr = G.small;
    const dw = G.full.w * scale, dh = G.full.h * scale;
    // One GPU readback: camera pixels on top, person mask below.
    const R = this.roiCanvas('read', sr.w, sr.h * 2);
    const rg = R.getContext('2d', { willReadFrequently: true });
    rg.clearRect(0, 0, sr.w, sr.h * 2);
    rg.drawImage(source, G.full.x, G.full.y, G.full.w, G.full.h, 0, 0, dw, dh);
    const mc = this.maskCanvas; // the mask canvas is smaller than the frame
    const kx = mc.width / frame.width, ky = mc.height / frame.height;
    rg.drawImage(mc, G.full.x * kx, G.full.y * ky, G.full.w * kx, G.full.h * ky, 0, sr.h, dw, dh);
    const both = rg.getImageData(0, 0, sr.w, sr.h * 2);
    const n = sr.w * sr.h;
    const img = new ImageData(new Uint8ClampedArray(both.data.buffer, 0, n * 4), sr.w, sr.h);
    const m = new Uint8ClampedArray(both.data.buffer, n * 4, n * 4);
    const tj = performance.now();
    this.perfParts.read += tj - tr;
    const person = new Float32Array(n);
    for (let i = 0; i < n; i++) person[i] = m[i * 4 + 3] / 255;
    let alpha;
    const prev = this.mattes[key];
    if (key === 'person') {
      const guide = new Float32Array(n);
      const d = img.data;
      for (let i = 0; i < n; i++) guide[i] = (0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]) / 255;
      alpha = guidedFilter(guide, person, sr.w, sr.h, Math.max(2, Math.round(0.012 * G.ppm)), 1e-3);
    } else {
      // Line the previous matte up with the arm before blending (else a moving arm leaves a ghost).
      const mo = armMotion(prev?.caps, G.caps);
      const shifted = mo ? shiftPrev(prev, sr, mo.dx, mo.dy) : null;
      // ?arms=parts: the latest BodyPix arm mask is the prior (armParts.js)
      const parts = partsOnGrid(this.partsLatest, sr, scale, frame);
      alpha = armMatte({ rgba: img.data, roi: sr, capsules: G.caps, personAlpha: person, prev: shifted, motionPx: mo ? mo.residual : 0, ppm: G.ppm, parts });
      if (this.captureDebug) (this.debug ||= {})[key] = { roi: sr, rgba: new Uint8ClampedArray(img.data), person, caps: G.caps, prev: shifted, alpha };
    }
    this.mattes[key] = { roi: sr, alpha, caps: caps ? G.caps.map((c) => ({ a: { ...c.a }, b: { ...c.b } })) : null };
    // The alpha shown: at frame resolution with a 1 px edge (sharpAlpha), drawn
    // 1:1. Scaling the grid alpha up on the GPU blurred the arm's outline.
    const sharp = sharpAlpha(alpha, sr, scale, frame, EDGE_SMOOTH_PX);
    const fb = sharp.box;
    if (!fb.w || !fb.h) return false;
    const imgs = (this.alphaImgs ||= {});
    let out = imgs[key];
    if (!out || out.width !== fb.w || out.height !== fb.h) out = imgs[key] = new ImageData(fb.w, fb.h);
    const d = out.data;
    for (let i = 0, m = fb.w * fb.h; i < m; i++) {
      d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = 255;
      d[i * 4 + 3] = sharp.a[i];
    }
    this.perfParts.js += performance.now() - tj;
    // the alpha goes into this arm's own canvas (kept for repeated draws)
    const K = this.roiCanvas(`alpha.${key}`, fb.w, fb.h);
    K.getContext('2d').putImageData(out, 0, 0);
    const entry = { canvas: K, full: fb, dw: fb.w, dh: fb.h, rig: this.matteRig };
    this.alphaCache[key] = entry;
    this.pasteAlpha(g, source, entry);
    return true;
  }

  /** Camera pixels x the alpha, both at frame resolution, 1:1 (no scaling). */
  pasteAlpha(g, source, { canvas, full, dw, dh }) {
    g.drawImage(source, full.x, full.y, full.w, full.h, full.x, full.y, full.w, full.h);
    g.globalCompositeOperation = 'destination-in';
    g.drawImage(canvas, 0, 0, dw, dh, full.x, full.y, full.w, full.h);
    g.globalCompositeOperation = 'source-over';
  }

  /** A reusable canvas per name that only grows (resizing reallocates it); callers use its top-left w x h. */
  roiCanvas(name, w, h) {
    const all = (this.roiCs ||= {});
    const c = (all[name] ||= document.createElement('canvas'));
    if (c.width < w || c.height < h) {
      c.width = Math.max(c.width, w);
      c.height = Math.max(c.height, h);
    }
    return c;
  }

  /** Bounding box of a layer's alpha (display coordinates), read at 1/8 size. */
  alphaBox(layer, frame) {
    const q = 8;
    if (!this.boxC) this.boxC = document.createElement('canvas');
    const c = this.boxC;
    const w = Math.ceil(frame.width / q), h = Math.ceil(frame.height / q);
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    const g = c.getContext('2d', { willReadFrequently: true });
    g.clearRect(0, 0, w, h);
    g.drawImage(layer, 0, 0, w, h);
    const d = g.getImageData(0, 0, w, h).data;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (d[(y * w + x) * 4 + 3] > 8) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    if (x1 < 0) return null;
    return { x: x0 * q, y: y0 * q, w: (x1 - x0 + 1) * q, h: (y1 - y0 + 1) * q };
  }

  /**
   * The arm capsules for this camera frame. From the raw joints of this frame
   * (armRig) when given: the matte cuts this frame's pixels, and the smoothed
   * joints trail a moving arm (user's iPhone: a fast forearm vanished behind
   * the bag). An arm used to be dropped above 1.5 m/s for the same lag; with
   * this frame's joints it is drawn at any speed.
   */
  segments({ rig, armRig = null, landmarks, carry, frame, ppm, hold = null, layer = null, side = 'right', handCaps = null }) {
    return occluders(armRig || rig, landmarks, carry, frame, ppm, hold, layer, side, handCaps);
  }

  canvas(name, frame) {
    if (!this[name]) this[name] = document.createElement('canvas');
    const c = this[name];
    if (c.width !== frame.width || c.height !== frame.height) {
      c.width = frame.width;
      c.height = frame.height;
    }
    return c;
  }

  /** Draw capsules (in video space) in white. */
  capsules(g, segs, mirror) {
    g.save();
    if (mirror) {
      g.translate(g.canvas.width, 0);
      g.scale(-1, 1);
    }
    g.strokeStyle = '#fff';
    g.lineCap = 'round';
    for (const s of segs) {
      g.lineWidth = s.w;
      g.beginPath();
      g.moveTo(s.a.x, s.a.y);
      g.lineTo(s.b.x, s.b.y);
      g.stroke();
    }
    g.restore();
  }

  /** Bag alpha grown by its drop shadow (drawn a few times to make it solid). */
  footprint(bagLayer, shadow, b = { x: 0, y: 0, w: bagLayer.width, h: bagLayer.height }) {
    if (!shadow) return bagLayer;
    if (!this.foot) this.foot = document.createElement('canvas');
    const F = this.foot;
    if (F.width !== bagLayer.width || F.height !== bagLayer.height) {
      F.width = bagLayer.width;
      F.height = bagLayer.height;
    }
    const g = F.getContext('2d');
    g.clearRect(0, 0, F.width, F.height);
    g.save();
    g.shadowColor = '#000';
    g.shadowBlur = shadow.blur;
    g.shadowOffsetX = shadow.dx;
    g.shadowOffsetY = shadow.dy;
    // only the box: the bag's pixels are all inside it, and the shadow reaches no further
    for (let i = 0; i < 3; i++) g.drawImage(bagLayer, b.x, b.y, b.w, b.h, b.x, b.y, b.w, b.h);
    g.restore();
    return F;
  }
}
