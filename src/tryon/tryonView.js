// Handbag try-on with a live camera, uploaded photo, or mannequin preview.

import { esc, $, CAMERA_ICON, toast } from '../ui.js';
import { buildRig, LandmarkSmoother, BAG_RIG } from './rig.js';
import { loadPoseLandmarker, detectOnImage } from './pose.js';
import { VisionWorker } from './visionWorker.js';
import { mannequinImage, mannequinLandmarks, mannequinMaskImage, MANNEQUIN } from './mannequin.js';
import { ArmOccluder, needsMask } from './armOcclusion.js';
import { adaptBudget } from './armMatte.js';
import { ArmParts } from './armParts.js';
import { drawBagLayer, MotionBlur, bagDrawBox } from './bagComposite.js';
import { BagRenderer, BAGS, getBag, measureLight, measureLightSide } from './bagRenderer.js';
import { CARRY_STYLES, handOutOfView, bagInView, pixelsPerMetre } from './bagPose.js';
import { HandTracker } from './handTracking.js';
import { BagHandTracker, poseHint, frontalBody, handResult, wholeFrameNeeded } from './bagHand.js';
import { buildBodyFrame, YawTracker } from './bodyFrame.js';
import { LayerOrder } from './layerOrder.js';
import { PosePacer } from './pacing.js';

const CARRY_LABELS = { shoulder: 'Shoulder', crossbody: 'Crossbody', hand: 'In hand' };
const SIDE_LABELS = { left: 'Left', right: 'Right' };

const LOST_AFTER_MS = 700;
const HAND_BUDGET_MS = 45; // pose + hand model per frame before the hand model runs every 2nd frame
const DETECT_MAX_SIDE = 640; // px, longest side of the image the pose model gets (see loop)

export function cameraErrorMessage(err) {
  const name = err?.name || '';
  if (!window.isSecureContext) return 'The camera only works on a secure (https) page or on localhost.';
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera access was blocked. Allow it from the camera icon in your address bar, or use a photo or the mannequin instead.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found on this device. Try a photo or the mannequin instead.';
  if (name === 'NotReadableError') return 'Your camera is being used by another app. Close it and try again.';
  return 'Could not start the camera. Try a photo or the mannequin instead.';
}

export default function tryonView({ query }) {
  const S = {
    source: 'none', // 'camera' | 'photo' | 'mannequin' | 'none'
    mirror: true,
    facing: 'user',
    stream: null,
    raf: 0,
    landmarker: null,
    poseFailed: false,
    rig: null, // body rig from the latest tracked frame
    lastLandmarks: null,
    worldLandmarks: null,
    lastSeen: 0,
    vFails: 0, // vision worker errors in a row (visionWorker.js)
    smoother: new LandmarkSmoother(),
    photo: null,
    staticLandmarks: null,
    lastVideoTime: -1,
    snapshots: [],
    destroyed: false,
    bagId: getBag(query.get('bag'))?.id ?? (query.get('bag') === 'none' ? null : BAGS[0].id),
    carry: CARRY_STYLES.includes(query.get('carry')) ? query.get('carry') : 'shoulder',
    // The bag stays on the person's chosen side as they turn.
    side: query.get('side') === 'left' ? 'left' : 'right',
    body: null, // body frame (3D torso orientation) from the latest tracked frame
    yawTracker: new YawTracker(),
    layerOrder: new LayerOrder(), // which arm parts are in front of the bag (3D depth)
    layer: null,
    bagScale: 1,
    // ?grip=rigid: hand carry with the whole bag fixed in the fist (no gravity); default: the handle follows the hand, the bag hangs.
    bags: new BagRenderer(),
    perf: {},
    hands: new HandTracker(), // the hand models on this thread (detectHere)
    pacer: new PosePacer(), // hand carry, fast camera: the pose on every 2nd frame when needed
    bagHand: new BagHandTracker({ side: query.get('side') === 'left' ? 'left' : 'right' }), // hand carry: the carrying hand, followed by itself
    handPoints: null,
    handSeenAt: -1e9, // when the last hand result was applied (the bag's sample clock without a body)
    arms: Object.assign(new ArmOccluder(), { matteScale: query.get('matte') === 'half' ? 0.5 : 1 }), // ?matte=half: faster, edge ~1 px coarser
    // ?arms=parts: BodyPix arm segmentation as the matte's prior (armParts.js)
    // ?arms=parts (MobileNet) or ?arms=parts-resnet (heavy: crashed Safari on the user's iPhone)
    // ?arms=skin: MediaPipe skin/clothes segmenter, same frame (no lag)
    parts: query.get('arms') === 'skin' ? new ArmParts({ model: 'skin' }) : query.get('arms')?.startsWith('parts') ? new ArmParts({ model: query.get('arms') === 'parts-resnet' ? 'resnet' : 'mobile', resolution: ['full', 'medium', 'low'].includes(query.get('parts')) ? query.get('parts') : 'full' }) : null,
    blur: new MotionBlur(),
    occlusion: query.get('occlusion') !== '0', // arms drawn back over the bag
  };
  S.bags.handTracker.rigid = query.get('grip') === 'rigid';
  S.bags.boxOnly = query.get('fulldraw') !== '1'; // ?fulldraw=1: draw the bag layers over the whole frame (comparisons)

  const bagHTML = () => `
    <div class="chips" role="group" aria-label="Bag">
      <button class="chip ${S.bagId ? '' : 'on'}" data-bag="none" aria-pressed="${!S.bagId}">No bag</button>
      ${BAGS.map((b) => `<button class="chip bag-chip ${S.bagId === b.id ? 'on' : ''}" data-bag="${b.id}" aria-pressed="${S.bagId === b.id}">${b.thumb ? `<img src="${esc(b.thumb)}" alt="" width="30" height="30" loading="lazy"/>` : ''}${esc(b.name)}</button>`).join('')}
    </div>
    <p class="label">How to wear it</p>
    <div class="seg" role="group" aria-label="Carry style">
      ${CARRY_STYLES.map((c) => `<button class="seg-btn ${S.carry === c ? 'on' : ''}" data-carry="${c}" aria-pressed="${S.carry === c}">${CARRY_LABELS[c]}</button>`).join('')}
    </div>
    <p class="label">Which side</p>
    <div class="seg" role="group" aria-label="Side the bag is carried on">
      ${['left', 'right'].map((d) => `<button class="seg-btn ${S.side === d ? 'on' : ''}" data-side="${d}" aria-pressed="${S.side === d}">${SIDE_LABELS[d]}</button>`).join('')}
    </div>
    <label class="slider">Bag size <input type="range" min="0.7" max="1.4" step="0.01" value="${S.bagScale}" data-role="bagscale"/><output data-role="bagscale-out">${Math.round(S.bagScale * 100)}%</output></label>
    <label class="row gap"><input type="checkbox" data-role="occlusion" ${S.occlusion ? 'checked' : ''}/> Arms in front of the bag</label>
    ${(() => {
      const c = getBag(S.bagId)?.credit;
      return c ? `<p class="hint credit">3D model: <a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.text)}</a></p>` : '';
    })()}`;

  return {
    html: `
    <div class="tryon">
      <div class="stage-col">
        <div class="stage" data-role="stage">
          <canvas data-role="canvas" aria-label="Try-on preview"></canvas>
          <video data-role="video" playsinline muted hidden></video>
          <div class="stage-intro" data-role="intro">
            <h1>Handbag try-on</h1>
            <p>Stand about 1.5–2 m from your camera with your head, shoulders and hips in view. The bag hangs from your shoulder, across your body or from your hand, and moves with you. On a phone, prop it up and step back: held at arm's length it can't see your hips, where the bag hangs.</p>
            <div class="row gap wrap center">
              <button class="btn lg" data-role="start-camera">${CAMERA_ICON}<span>Start camera</span></button>
              <label class="btn lg ghost file-btn">Use a photo<input type="file" accept="image/*" data-role="file" hidden/></label>
              <button class="btn lg ghost" data-role="mannequin">Try on a mannequin</button>
            </div>
            <p class="muted small">🔒 Video is processed on your device only. Nothing is uploaded or recorded.</p>
          </div>
          <div class="pill" data-role="status" hidden></div>
          <div class="stage-error" data-role="error" hidden></div>
          <pre class="stage-debug" data-role="debug" hidden></pre>
        </div>
        <div class="stage-bar" data-role="bar" hidden>
          <button class="btn small ghost" data-role="mirror" aria-pressed="true">Mirror</button>
          <button class="btn small ghost" data-role="flip" hidden>Switch camera</button>
          <label class="btn small ghost file-btn">Photo<input type="file" accept="image/*" data-role="file2" hidden/></label>
          <button class="btn small ghost" data-role="mannequin2">Mannequin</button>
          <button class="btn small" data-role="snap">${CAMERA_ICON}<span>Snapshot</span></button>
          <button class="btn small ghost" data-role="stop">Stop</button>
        </div>
      </div>

      <aside class="tp-panel">
        <section data-role="bag-panel">
          <h2>Bag</h2>
          ${bagHTML()}
        </section>
        <section data-role="snaps-wrap" hidden>
          <h2>Your snapshots</h2>
          <div class="snaps" data-role="snaps"></div>
        </section>
      </aside>
    </div>`,

    mount(root) {
      const canvas = $('[data-role="canvas"]', root);
      const ctx = canvas.getContext('2d');
      const video = $('[data-role="video"]', root);
      const statusEl = $('[data-role="status"]', root);
      const errorEl = $('[data-role="error"]', root);
      const intro = $('[data-role="intro"]', root);
      const bar = $('[data-role="bar"]', root);
      canvas.width = MANNEQUIN.width;
      canvas.height = MANNEQUIN.height;

      const setStatus = (msg, kind = '') => {
        statusEl.hidden = !msg;
        statusEl.textContent = msg || '';
        statusEl.className = `pill ${kind}`;
      };
      const setError = (msg) => {
        errorEl.hidden = !msg;
        errorEl.textContent = msg || '';
      };

      const syncURL = () => {
        const hashQuery = new URLSearchParams(location.hash.split('?')[1]);
        const q = new URLSearchParams({
          bag: S.bagId || 'none',
          carry: S.carry,
          side: S.side,
          occlusion: S.occlusion ? '1' : '0',
        });
        for (const key of ['debug', 'arms', 'parts', 'matte', 'source']) {
          if (hashQuery.has(key)) q.set(key, hashQuery.get(key));
        }
        history.replaceState(null, '', `#/try-on?${q}`);
      };

      const frame = () => ({ width: canvas.width, height: canvas.height });
      // ---------- drawing ----------
      function drawFrame(background, rig, landmarks = null, t = null) {
        S.perf.bagDrawn = false;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const mirrorNow = S.mirror && S.source === 'camera';
        ctx.save();
        if (mirrorNow) {
          ctx.translate(canvas.width, 0);
          ctx.scale(-1, 1);
        }
        if (background) ctx.drawImage(background, 0, 0, canvas.width, canvas.height);
        ctx.restore();
        // Hand carry: the bag follows the hand, with or without the body in view.
        const byHand = t != null && S.carry === 'hand' && !!S.handPoints;
        if (S.bagId && (rig || byHand)) drawBag(rig, landmarks, mirrorNow, t, background);
        else S.bagSince = null; // fade in again when the body is found
        if (debugEl && rig) drawRigDebug(rig, mirrorNow);
      }

      // ?debug=1: tracked joints (green = person's right, blue = left) and the bag anchor (red).
      function drawRigDebug(rig, mirror) {
        ctx.save();
        if (mirror) {
          ctx.translate(canvas.width, 0);
          ctx.scale(-1, 1);
        }
        const dot = (p, c) => {
          ctx.fillStyle = c;
          ctx.beginPath();
          ctx.arc(p.x, p.y, Math.max(4, canvas.width / 200), 0, Math.PI * 2);
          ctx.fill();
        };
        for (const [side, c] of [[rig.L, '#22c55e'], [rig.R, '#3b82f6']]) for (const k of ['s', 'e', 'w', 'h']) if (side[k]) dot(side[k], c);
        const pose = S.bags.lastPose;
        if (pose) {
          dot(pose.pivot, '#ef4444');
          dot(pose.bagTop, '#f59e0b');
        }
        ctx.restore();
      }

      // The bag is drawn after the mirror transform is undone: its pose is
      // mirrored instead, so logos and text on the bag never read backwards.
      function drawBag(rig, landmarks, mirror, t, background) {
        if (S.bags.bag?.id !== S.bagId) {
          if (!S.bags.failed) loadBag();
          return;
        }
        if (background) {
          const l = sceneLight(background, rig, landmarks, t);
          if (l) S.bags.matchLighting(l.colour, l.side, mirror, t == null);
        }
        const strapLayer = S.occlusion && !!background && S.carry === 'crossbody';
        // rig null: hand carry with the body out of view; its last joints are stale.
        const live = t != null && !!rig;
        const hand = t != null && S.carry === 'hand';
        const raw = S.bags.render({
          rig, landmarks, carry: S.carry, side: S.side, body: live ? S.body : null, frame: frame(), mirror, t,
          scale: S.bagScale, strapLayer, handRig: live ? S.armRig : rig, worldLandmarks: live ? S.worldLandmarks : null,
          // A new sample with each body or hand result (the hand goes on without the body).
          sampleTime: t != null ? (hand ? Math.max(S.lastSeen, S.handSeenAt) : S.lastSeen) / 1000 : null,
          handPoints: hand ? S.handPoints : null, handOnly: hand && handModelReady(),
        });
        S.perf.bagDrawn = !!raw && !S.bags.contextLost;
        if (!raw) {
          S.bagSince = null;
          S.blur.reset();
          return;
        }
        const pose = S.bags.lastPose;
        S.layer = S.layerOrder.update(live ? S.body : null, pose);
        // Motion blur like the camera's, live only. A snap (cut, re-entry) is not motion.
        let layer = raw;
        if (t != null) {
          if (S.bags.smoother.jumped || S.bagSince == null) S.blur.reset();
          const sample = rig || S.handPoints;
          const newSample = sample !== S.blurRig;
          S.blurRig = sample;
          const anchor = mirror ? { x: canvas.width - pose.pivot.x, y: pose.pivot.y } : pose.pivot;
          layer = S.blur.apply(raw, anchor, t, newSample, 0.05 * pose.ppmBody, (S.bags.boxOnly ? bagDrawBox(S.bags.screenBox, null, frame()) : null));
        }
        // Hand carry: the bag's box, so its shadow and cut-out work there only (null: whole frame).
        const box = S.bags.boxOnly ? bagDrawBox(S.bags.screenBox, t != null ? S.blur.streak : null, frame()) : null;
        // Fade in when the bag (re)appears instead of popping up.
        if (t != null && S.bagSince == null) S.bagSince = t;
        const fade = t != null ? Math.min(1, (t - S.bagSince) / 0.25) : 1;
        S.perf.fade = fade;
        S.perf.streak = S.blur.streak ? Math.hypot(S.blur.streak.dx, S.blur.streak.dy) : 0;
        ctx.save();
        ctx.globalAlpha = fade;
        const shadow = drawBagLayer(ctx, layer, { rig, ppm: pose.ppmBody, mirror, box });
        ctx.restore();
        if (S.occlusion && background) {
          const arm = S.arms.render({
            source: background, rig, armRig: t != null ? S.armRig : null, landmarks, carry: pose.carry, hold: pose.hold, side: pose.side, layer: S.layer, frame: frame(),
            ppm: pose.ppmBody, mirror, bagLayer: layer, strapLayer: S.bags.strapLayer, shadow,
            gripClip: pose.carry === 'hand' ? { x: pose.bagTop.x, y: pose.bagTop.y, dx: pose.down?.x ?? 0, dy: pose.down?.y ?? 1 } : null, handCaps: pose.handCaps,
            bagBox: box,
          });
          S.perf.matte = S.arms.perfMatte;
          // A matte that is slow by itself gets a coarser grid (adaptBudget); a slow
          // frame for other reasons (pose detection) does not.
          const cost = (S.arms.perfParts?.read || 0) + (S.arms.perfParts?.js || 0);
          if (cost > 0 && t != null) {
            S.matteMs = S.matteMs == null ? cost : S.matteMs + 0.25 * (cost - S.matteMs);
            S.arms.budget = adaptBudget(S.arms.budget, S.matteMs, S.arms.lastRoiPx || Infinity);
          }
          if (arm) ctx.drawImage(arm, 0, 0);
        }
      }

      let lastLight = { t: -1, value: null };
      function sceneLight(background, rig, landmarks, t) {
        // Measured 4x a second; in between the last measurement is kept (side: null = no new reading).
        if (t != null && lastLight.value && (t - lastLight.t < 0.25 || !rig)) return { colour: lastLight.value.colour, side: null };
        if (!rig) return null; // no body yet: nothing to measure the light on
        lastLight = { t: t ?? 0, value: { colour: measureLight(background, rig, canvas.width), side: measureLightSide(background, landmarks, frame()) } };
        return lastLight.value;
      }

      let bagLoading = null;
      function loadBag() {
        if (!S.bagId || bagLoading === S.bagId) return;
        bagLoading = S.bagId;
        S.bags.load(S.bagId).then((ok) => {
          bagLoading = null;
          if (S.destroyed) return;
          if (!ok) toast('The 3D bag could not be loaded on this device.');
          if (S.source === 'photo' || S.source === 'mannequin') drawStatic();
        });
      }

      function drawStatic() {
        const bg = S.source === 'photo' ? S.photo : S.mannequinImg;
        if (!bg) return;
        const rig = S.staticLandmarks && buildRig(S.staticLandmarks, frame(), S.bagId ? BAG_RIG : {});
        drawFrame(bg, rig, S.staticLandmarks, null);
        if (S.source === 'photo' && S.poseFailed) setStatus('Body tracking could not load.', 'warn');
        else if (!S.staticLandmarks) setStatus('No body found in this photo.', 'warn');
        else if (!rig) setStatus('Shoulders not clearly visible.', 'warn');
        else setStatus(`${S.source === 'mannequin' ? 'Mannequin' : 'Photo'} · auto fit${rig.hipsEstimated ? ' (hips estimated)' : ''}`, 'ok');
      }

      const warned = new Set();
      const warnOnce = (key, msg, err) => {
        if (warned.has(key)) return;
        warned.add(key);
        console.warn(msg, err);
      };

      function loop() {
        if (S.destroyed || S.source !== 'camera') return;
        S.raf = requestAnimationFrame(loop);
        if (video.readyState < 2) return;
        if (S.vision) {
          if (!S.vInFlight && video.currentTime !== S.lastVideoTime) sendToWorker();
        } else if (S.landmarker && video.currentTime !== S.lastVideoTime) detectHere();
        // Draw only a new frame (the camera gives ~30 a second, the screen asks
        // for 60: redrawing the same frame redid the arm cut-out and the 3D bag
        // for nothing), plus now and then for the status line while loading.
        const nowD = performance.now();
        if (S.dirty || !tracker() || nowD - (S.drawnAt || 0) > 250) {
          S.dirty = false;
          S.drawnAt = nowD;
          drawStatusAndFrame();
        }
      }

      // Copy the current camera frame into `c` (detection runs on, and the
      // page draws, exactly this frame, so the bag lines up with the body even
      // when detection takes a while: the <video> keeps moving meanwhile).
      function grabFrame(c) {
        S.lastVideoTime = video.currentTime;
        const nowF = performance.now();
        // Time between camera frames (smoothed), for the debug panel.
        if (S.lastFrameAt != null) {
          const dt = Math.min(500, nowF - S.lastFrameAt);
          S.frameMs = S.frameMs == null ? dt : S.frameMs + 0.25 * (dt - S.frameMs);
        }
        S.lastFrameAt = nowF;
        if (c.width !== video.videoWidth || c.height !== video.videoHeight) {
          c.width = video.videoWidth;
          c.height = video.videoHeight;
        }
        c.getContext('2d').drawImage(video, 0, 0);
        return nowF;
      }

      // Detect on a copy at most 640 px tall: the pose model runs at 256 px
      // anyway (landmarks measured identical to the full frame: 1.2 px median,
      // the same as re-running the full frame), and the person mask comes
      // out at the input size, so a quarter of the pixels to read back
      // (iPhone: mask 15 ms per frame at 720x1280). The mask is used at ~320 px.
      const detectSize = (c) => {
        const k = Math.min(1, DETECT_MAX_SIDE / Math.max(c.width, c.height));
        return { k, w: Math.round(c.width * k), h: Math.round(c.height * k) };
      };

      // Hand carry, slow device (pose + hand model over HAND_BUDGET_MS): the
      // hand model runs every 2nd frame; in between the bag follows the
      // tracker's prediction (bagHandStep with no detections).
      function skipHandThisFrame() {
        S.handTick = (S.handTick || 0) + 1;
        const slow = (S.perf.detect || 0) + (S.perf.hand || 0) > HAND_BUDGET_MS;
        return !!(S.handPoints && slow && S.handTick % 2);
      }
      const handModelReady = () => (S.vision ? S.vision.handState : S.hands.state) === 'ready';
      // Hand carry: the carrying hand is followed by itself (bagHand.js); the
      // body's pose, when there is one, helps find it and sets the palm size.
      function bagHandHint(fresh) {
        if (!S.armRig || !S.rig) return null;
        const ppm = pixelsPerMetre(S.rig);
        return poseHint(S.armRig, S.side, ppm, fresh, { frontal: frontalBody(S.body, S.rig, ppm), hipsOk: !S.rig.hipsEstimated });
      }
      function bagHandPlan(now) {
        if (S.bagHand.side !== S.side) S.bagHand.reset(S.side);
        return S.bagHand.plan(frame(), bagHandHint(performance.now() - S.lastSeen < LOST_AFTER_MS), now);
      }
      /** res: { crop, box, full } hand results for this frame (none: a predicted frame); hint: this frame's body, or null. */
      function bagHandStep(res, hint, now) {
        if (!(S.bagId && S.carry === 'hand')) return;
        if (S.bagHand.side !== S.side) S.bagHand.reset(S.side);
        S.handPoints = S.bagHand.update({ ...res, size: frame() }, hint, now);
        S.handSeenAt = performance.now();
        if (debugEl) {
          const im = S.handPoints?.state === 'seen' ? S.handPoints.image : null;
          const d = (a, b) => Math.hypot(im[a].x - im[b].x, im[a].y - im[b].y);
          perfLog({ k: 'b', st: S.bagHand.last?.state, why: S.bagHand.last?.why, at: now, ...(im ? { span: d(5, 17), palm: d(0, 9), zk: Math.atan2(im[5].z - im[17].z, im[5].x - im[17].x), lm: im.map((p) => [+p.x.toFixed(1), +p.y.toFixed(1), +(p.z ?? 0).toFixed(1)]), side: S.side,
            arm: S.worldLandmarks ? (S.side === 'right' ? [14, 16] : [13, 15]).map((i) => [S.worldLandmarks[i].x, S.worldLandmarks[i].y, S.worldLandmarks[i].z]) : null,
            hw: S.handPoints.world ? [0, 5, 9, 13, 17].map((i) => [S.handPoints.world[i].x, S.handPoints.world[i].y, S.handPoints.world[i].z]) : null } : {}) });
        }
        S.dirty = true;
      }

      /**
       * One pose result for the frame taken at `now` (both paths).
       * handStep(): called when this frame has a body, in hand carry (the hand itself: bagHandStep).
       * maskStep(): copies the person mask; returns false if there is none.
       */
      function applyDetection(lm, worldLm, now, handStep, maskStep, det, snap) {
        S.perf.detected = (S.perf.detected || 0) + 1;
        S.dirty = true;
        if (lm) {
          if (now - S.lastSeen > LOST_AFTER_MS) {
            S.smoother.reset(); // re-entering the frame: don't glide in
            S.yawTracker.reset();
          }
          const smooth = S.smoother.smooth(lm, frame(), now / 1000);
          const rig = buildRig(smooth, frame(), S.bagId ? BAG_RIG : {});
          if (rig) {
            S.rig = rig;
            // This frame's raw joints, for the arm cut-out (the smoothed ones trail a moving arm).
            S.armRig = buildRig(lm, frame(), S.bagId ? BAG_RIG : {});
            S.lastLandmarks = smooth;
            // Torso orientation in 3D: which way the body faces, through a full turn.
            S.worldLandmarks = worldLm;
            const body = buildBodyFrame(S.worldLandmarks, smooth, frame());
            const rawYaw = body?.yaw;
            if (body) body.yaw = S.yawTracker.update(body.yaw, now / 1000);
            S.body = body;
            if (debugEl) perfLog({ k: 'y', raw: rawYaw, yaw: body?.yaw });
            // Hand carry: the hand model on a crop around the carrying hand (handTracking.js).
            if (S.bagId && S.carry === 'hand') handStep();
            else S.handPoints = null;
            S.lastSeen = performance.now(); // when the result arrived (detection can be slow)
          }
        }
        // The arm mask is optional: if it fails, keep tracking without it.
        if (lm && S.bagId && S.occlusion && needsMask(S.armRig || S.rig, S.lastLandmarks, S.bags.lastPose, frame(), S.layer, S.arms.lastBagBox)) {
          const t0 = performance.now();
          try {
            if (maskStep()) {
              S.perf.mask = performance.now() - t0;
              S.perf.maskState = 'ok';
            } else {
              S.arms.clear();
              S.perf.maskState = 'none this frame';
            }
          } catch (err) {
            S.arms.clear();
            S.perf.maskState = `error: ${err?.message || err}`;
            warnOnce('mask', 'Person mask unavailable; arms will not cover the bag.', err);
          }
        } else if (lm) {
          S.arms.clear(); // never reuse an old mask when an arm comes over later
          S.perf.maskState = 'skipped (nothing covers the bag)';
          S.perf.mask = null;
        }
        // ?arms=parts: BodyPix on this frame, beside the loop (the matte uses the latest mask).
        if (S.parts && S.occlusion) {
          if (S.parts.state === 'off') S.parts.load();
          if (lm && S.parts.model === 'skin') S.parts.segmentSkin(det, snap.width, snap.height, now);
          else if (lm) S.parts.run(snap, snap.width, snap.height);
          S.arms.partsLatest = S.parts.latest;
        }
      }

      // Fallback: the models on this thread (no module worker / OffscreenCanvas WebGL).
      function detectHere() {
        const snap = (S.snap ||= document.createElement('canvas'));
        grabFrame(snap);
        S.snapReady = true;
        S.perf.shown = (S.perf.shown || 0) + 1;
        const { k, w: dw, h: dh } = detectSize(snap);
        let det = snap;
        if (k < 1) {
          det = S.det ||= document.createElement('canvas');
          if (det.width !== dw || det.height !== dh) {
            det.width = dw;
            det.height = dh;
          }
          det.getContext('2d').drawImage(snap, 0, 0, dw, dh);
        }
        let res;
        try {
          const now = performance.now();
          res = S.landmarker.detectForVideo(det, now);
          S.perf.detect = performance.now() - now;
          let hint = null;
          const handStep = () => (hint = bagHandHint(true));
          const mask = res.segmentationMasks?.[0];
          applyDetection(res.landmarks?.[0], res.worldLandmarks?.[0], now, handStep, () => mask && (S.arms.setMaskFromMP(mask), true), det, snap);
          if (S.bagId && S.carry === 'hand') {
            S.hands.load();
            if (S.hands.model && S.hands.fullModel) {
              if (skipHandThisFrame()) bagHandStep({ skipped: true }, hint, now);
              else {
                const t1 = performance.now();
                bagHandStep(detectHandHere(snap, det, bagHandPlan(now), now), hint, now);
                S.perf.hand = performance.now() - t1;
              }
            }
          }
        } catch (err) {
          warnOnce('frame', 'Pose tracking failed on a frame.', err); // a dropped frame is fine
        } finally {
          res?.close?.(); // masks are owned by the task until released
        }
      }

      // The hand models on this thread, as the worker runs them (vision.worker.js).
      function detectHandHere(snap, det, plan, now) {
        const H = S.hands;
        let crop = null;
        if (plan.crop) {
          const { x0, y0, s, px } = plan.crop;
          const c = (S.handCrop ||= document.createElement('canvas'));
          if (c.width !== px) c.width = c.height = px;
          const g = c.getContext('2d');
          g.fillStyle = '#000';
          g.fillRect(0, 0, px, px);
          g.drawImage(snap, x0, y0, s, s, 0, 0, px, px);
          H.lastMs = Math.max(H.lastMs + 1, Math.round(now));
          crop = handResult(H.model.detectForVideo(c, H.lastMs));
        }
        let full = null;
        if (wholeFrameNeeded(plan, crop)) {
          H.lastFullMs = Math.max(H.lastFullMs + 1, Math.round(now));
          full = handResult(H.fullModel.detectForVideo(det, H.lastFullMs));
        }
        return { crop, box: plan.crop, full };
      }

      // Worker path: send this camera frame (plus, in hand carry, the crop
      // around the hand, planned from the last result) and keep drawing the
      // previous one. The worker runs while this thread draws.
      function sendToWorker() {
        const pend = (S.snapNext ||= document.createElement('canvas'));
        const now = grabFrame(pend);
        const { w: dw, h: dh } = detectSize(pend);
        const wantMask = !!(S.bagId && S.occlusion && S.lastLandmarks
          && needsMask(S.armRig || S.rig, S.lastLandmarks, S.bags.lastPose, frame(), S.layer, S.arms.lastBagBox));
        // Hand carry: where the tracker wants the hand model to look, planned
        // from the last result (a body is not needed).
        let plan = null;
        let handSkipped = false;
        if (S.bagId && S.carry === 'hand') {
          S.vision.loadHand();
          if (S.vision.handState === 'ready') {
            handSkipped = skipHandThisFrame();
            if (!handSkipped) plan = bagHandPlan(now);
          }
        }
        const box = plan?.crop ?? null;
        // A fast camera: the pose on every 2nd frame if a frame with it costs more than the camera's interval (pacing.js).
        const following = !!plan && S.bagHand.last?.state === 'seen';
        const skipPose = query.get('pace') !== '0' && S.pacer.skip({ cameraMs: 1000 / (S.camSettings?.frameRate || 0), handPlanned: following });
        if (skipPose) S.perf.skipCount = (S.perf.skipCount || 0) + 1;
        S.vInFlight = true;
        let shown = false;
        // The frame just analysed goes on screen together with its result.
        const show = () => {
          if (shown) return;
          shown = true;
          [S.snap, S.snapNext] = [pend, S.snap || null];
          S.snapReady = true;
          S.perf.shown = (S.perf.shown || 0) + 1; // new camera frames on screen (debug "fps")
        };
        // The hand comes back before the pose of the same frame: the bag moves with it now.
        // Taken only if it continues the followed hand (BagHandTracker.updateEarly);
        // otherwise it waits for this frame's pose, as before.
        let handDone = false;
        const onHand = (h) => {
          if (S.destroyed || S.source !== 'camera') return;
          if (!(S.bagId && S.carry === 'hand')) return;
          if (S.bagHand.side !== S.side) S.bagHand.reset(S.side);
          const out = S.bagHand.updateEarly({ crop: h.hand, box: plan.crop, full: h.handFull, size: frame() }, now);
          if (out === undefined) return;
          handDone = true;
          show();
          S.handPoints = out;
          S.handSeenAt = performance.now();
          S.dirty = true;
          S.perf.handTrip = performance.now() - now;
          if (h.ms.hand != null) S.perf.hand = h.ms.hand;
          if (debugEl) perfLog({ k: 'h', trip: S.perf.handTrip });
          if (debugEl) perfLog({ k: 'b', st: S.bagHand.last?.state, at: now, early: true });
        };
        const opts = (w, h) => ({ resizeWidth: w, resizeHeight: h, resizeQuality: 'medium' });
        Promise.all([
          createImageBitmap(pend, opts(dw, dh)),
          box ? createImageBitmap(pend, box.x0, box.y0, box.s, box.s, opts(box.px, box.px)) : null,
        ])
          .then(([fb, cb]) => S.vision.detect(fb, cb, now, wantMask, plan?.full ?? false, plan?.expect ?? null, skipPose, plan && query.get('early') === '1' ? onHand : null))
          .then((r) => {
            if (S.destroyed || S.source !== 'camera') return;
            show();
            S.vFails = 0;
            applyWorkerResult(r, now, plan, handSkipped, pend, handDone);
          })
          .catch((err) => {
            warnOnce('frame', 'Pose tracking failed on a frame.', err); // a dropped frame is fine
            // A worker that keeps failing (lost GPU context...): models back on this thread.
            if (++S.vFails >= 5 && S.vision) {
              console.warn('Vision worker keeps failing, models back on the main thread', err);
              S.vision.close();
              S.vision = null;
              ensureLandmarker();
            }
          })
          .finally(() => {
            S.vInFlight = false;
            // Start on the next camera frame straight away, not at the next repaint.
            if (S.vision && !S.destroyed && S.source === 'camera' && video.currentTime !== S.lastVideoTime) sendToWorker();
          });
      }

      /** handDone: the hand of this frame was applied already (onHand in sendToWorker). */
      function applyWorkerResult(r, now, plan, handSkipped, snap, handDone) {
        S.perf.trip = performance.now() - now; // camera frame grabbed → its result back
        S.perf.full = r.ms.full ?? null;
        if (r.ms.hand != null) S.perf.hand = r.ms.hand;
        if (debugEl) perfLog({ k: 'r', trip: S.perf.trip, ...r.ms });
        if (r.poseSkipped) {
          S.dirty = true;
          // No pose on this frame: the last one is a frame old, not this frame's (fresh: false).
          if (plan) bagHandStep({ crop: r.hand, box: plan.crop, full: r.handFull }, S.lastHint ? { ...S.lastHint, fresh: false } : null, now);
          return;
        }
        S.pacer.measured(S.perf.trip);
        S.perf.detect = r.ms.pose;
        let hint = null;
        const handStep = () => (hint = bagHandHint(true));
        applyDetection(r.landmarks, r.worldLandmarks, now, handStep, () => r.mask && (S.arms.setMaskAlpha(r.mask), true), snap, snap);
        S.lastHint = hint;
        if (handDone) S.bagHand.attachPose(hint, now); // the hand went first (updateEarly)
        else if (plan) bagHandStep({ crop: r.hand, box: plan.crop, full: r.handFull }, hint, now);
        else if (handSkipped) bagHandStep({ skipped: true }, hint, now); // predicted
      }

      function drawStatusAndFrame() {
        const fresh = S.rig && performance.now() - S.lastSeen < LOST_AFTER_MS;
        const handCarry = S.bagId && S.carry === 'hand';
        if (S.poseFailed) setStatus('Body tracking could not load. Stop and try again.', 'warn');
        else if (!tracker()) setStatus('Loading body tracking…', '');
        else if (!fresh && handCarry && S.handPoints) setStatus('Hand carry · following your hand', 'ok');
        else if (!fresh) setStatus('Step back so your head and shoulders are in view', 'warn');
        else if (S.bagId && S.bags.failed) setStatus('Tracking · the 3D bag could not load on this device', 'warn');
        else if (S.bagId && S.bags.contextLost) setStatus('Tracking · the 3D view was paused by the browser, waiting for it…', 'warn');
        else if (S.bagId && S.bags.bag?.id !== S.bagId) setStatus('Tracking · loading the bag…', '');
        else if (handCarry && (handModelReady() ? !S.handPoints : S.bags.handHidden || handOutOfView(S.rig, frame(), 0.01, S.side))) setStatus(`Hand carry · keep your ${S.side} hand in view to see the bag`, 'warn');
        else if (S.bagId && S.bags.lastPose && bagInView(S.bags.lastPose, S.bags.bodyDrop, frame()) < 0.6)
          setStatus('The bag hangs below the picture · step back or prop the phone up so your hips are in view', 'warn');
        else setStatus(S.rig.hipsEstimated ? 'Tracking · step back so your hips are in view for a better fit' : `Tracking body${tracker().modelName === 'full' ? ' · high accuracy' : ''}`, 'ok');
        const t0 = performance.now();
        drawFrame(S.snapReady ? S.snap : video, fresh ? S.rig : null, S.lastLandmarks, t0 / 1000);
        S.perf.draw = performance.now() - t0;
        if (debugEl) perfLog({ k: 'd', draw: S.perf.draw });
        if (debugEl) updateDebug(fresh);
      }

      // ?debug=1 shows timings on screen, for checking a phone remotely.
      const debugEl = query.get('debug') === '1' ? $('[data-role="debug"]', root) : null;
      // ?debug=1: the last 5000 timings, for measuring (window.__perfLog).
      // Dev server (or ?debug=1&watch=1): a picture of the stage + the hand tracker's state, 10 a second, to the dev server (vite.config.js debugWatch).
      // ?watch=1 only: on, it cost the tracking (swing clip, 3 runs each: hand
      // seen 57 % of frames with it, 65 % without; +3 ms a frame at p90), even
      // with the picture encoded off the main thread.
      if ((import.meta.env.DEV || debugEl) && query.get('watch') === '1') {
        const small = document.createElement('canvas');
        let i = 0;
        const run = Date.now().toString(36); // picture names never repeat across reloads
        // every tracker reading (camera rate), sent with the next picture
        let readings = [];
        const tr0 = S.bags?.handTracker;
        if (tr0 && !tr0.__watched) {
          tr0.__watched = true;
          const hangHeading = tr0.hangHeading.bind(tr0);
          tr0.hangHeading = (r) => {
            const shownBefore = tr0.hangTurn?.x;
            const out = hangHeading(r);
            const im = S.handPoints?.image;
            readings.push({ t: Math.round(performance.now()), raw: r.heading, conf: r.confidence, picked: out, shownBefore, lastClear: tr0.lastClear,
              k: im ? [5, 17].map((j) => [Math.round(im[j].x), Math.round(im[j].y), Math.round(im[j].z ?? 0)]) : null });
            if (readings.length > 300) readings.shift();
            return out;
          };
        }
        const deg = (r) => (r == null ? null : Math.round((r * 1800) / Math.PI) / 10);
        const timer = setInterval(() => {
          if (!root.isConnected) return clearInterval(timer);
          if (!canvas.width || !video.videoWidth) return; // no camera: nothing to see
          // left: the camera as shown (mirrored like the stage), no bag; right: the stage with the bag
          const w = 480;
          const h = Math.round((w * canvas.height) / canvas.width);
          small.width = 2 * w;
          small.height = h;
          const g = small.getContext('2d');
          if (video.videoWidth) {
            g.save();
            if (S.mirror) {
              g.translate(w, 0);
              g.scale(-1, 1);
            }
            g.drawImage(video, 0, 0, w, h);
            g.restore();
          }
          g.drawImage(canvas, w, 0, w, h);
          const tr = S.bags?.handTracker;
          const hp = S.handPoints;
          const state = {
            i: i++, t: Math.round(performance.now()), side: S.side, mirror: S.mirror, carry: S.carry, hand: hp?.state ?? null, label: hp?.label ?? null,
            raw: deg(tr?.pose?.hand?.heading), picked: deg(tr?.heading), shown: deg(tr?.hangTurn?.x), tilt: deg(tr?.hangTilt?.x), conf: tr?.pose?.hand?.confidence ?? null,
            lm: hp?.image ? hp.image.map((p) => [Math.round(p.x), Math.round(p.y), Math.round(p.z ?? 0)]) : null,
            camW: canvas.width, camH: canvas.height,
            // where the bag hangs (filtered) and the hand's grip (this reading), px
            pivot: tr?.pose?.pivot ? [Math.round(tr.pose.pivot.x), Math.round(tr.pose.pivot.y)] : null,
            grip: tr?.pose?.hand?.grip ? [Math.round(tr.pose.hand.grip.x), Math.round(tr.pose.hand.grip.y)] : null,
          };
          const batch = readings;
          readings = [];
          // The picture encoded off the main thread (toBlob; toDataURL here cost the
          // tracking ~2 ms a frame and some hands found), sent on its own.
          const frameName = `${run}-${String(state.i).padStart(5, '0')}.jpg`;
          small.toBlob((b) => b && fetch(`/__watch/frame?name=${frameName}`, { method: 'POST', body: b }).catch(() => {}), 'image/jpeg', 0.7);
          fetch('/__watch', { method: 'POST', body: JSON.stringify({ ...state, frame: frameName, readings: batch }) }).catch(() => {});
        }, 100);
      }

      function perfLog(e) {
        const log = (window.__perfLog ||= []);
        log.push({ t: performance.now(), ...e });
        if (log.length > 5000) log.splice(0, log.length - 5000);
      }
      function updateDebug(fresh) {
        const now = performance.now();
        S.perf.frames = (S.perf.frames || 0) + 1;
        if (now - (S.perf.since || 0) < 500) return;
        // fps: new camera frames on screen; draws: also the redraws of one frame (hand, then its pose)
        const fps = ((S.perf.shown || 0) * 1000) / (now - (S.perf.since || now - 1000));
        const draws = (S.perf.frames * 1000) / (now - (S.perf.since || now - 1000));
        S.perf.shown = 0;
        const dps = ((S.perf.detected || 0) * 1000) / (now - (S.perf.since || now - 1000));
        S.perf.frames = 0;
        S.perf.detected = 0;
        S.perf.poseSkips = S.perf.skipCount || 0; // in the last ~0.5 s
        S.perf.skipCount = 0;
        S.perf.since = now;
        const lmk = tracker();
        const handState = S.vision ? S.vision.handState : S.hands.state;
        debugEl.hidden = false;
        debugEl.textContent = [
          `fps ${fps.toFixed(0)} · draws ${draws.toFixed(0)}/s · tracked ${dps.toFixed(0)}/s · ${canvas.width}x${canvas.height}${S.source === 'camera' && S.camSettings ? ` · cam ${S.camSettings.width}x${S.camSettings.height}@${S.camSettings.frameRate != null ? Math.round(S.camSettings.frameRate) : '?'}` : ''}`,
          `draw ${S.perf.draw?.toFixed(0) ?? '-'} ms${S.vision ? ` · round trip ${S.perf.handTrip != null ? `hand ${S.perf.handTrip.toFixed(0)} / ` : ''}${S.perf.trip?.toFixed(0) ?? '-'} ms` : ''}${S.perf.poseSkips ? ` · pose skipped ${S.perf.poseSkips}` : ''}${S.perf.full != null ? ` · hand full frame ${S.perf.full.toFixed(0)} ms` : ''} · camera every ${S.frameMs?.toFixed(0) ?? '-'} ms`,
          ...(S.parts ? [`arms parts ${S.parts.state}${S.parts.ms != null ? ` · ${S.parts.ms.toFixed(0)} ms · ${S.parts.memMB?.toFixed(0)} MB` : ''}${S.parts.error ? ` · ${S.parts.error}` : ''}`] : []),
          `pose ${lmk ? `${lmk.modelName}/${lmk.delegate}${S.vision ? '/worker' : ''}` : 'loading'} · detect ${S.perf.detect?.toFixed(0) ?? '-'} ms${S.carry === 'hand' ? ` · hand ${handState === 'ready' ? `${S.perf.hand?.toFixed(0) ?? '-'} ms ${S.handPoints ? 'ok' : 'lost'}` : handState}` : ''} · body ${fresh ? 'yes' : 'no'}`,
          `mask ${S.occlusion ? S.perf.maskState || 'none yet' : 'off'}${S.perf.mask != null ? ` · ${S.perf.mask.toFixed(0)} ms` : ''} · matte ${S.perf.matte != null ? `${S.perf.matte.toFixed(1)} ms (read ${S.arms.perfParts?.read.toFixed(1)} · js ${S.arms.perfParts?.js.toFixed(1)})` : '-'} · budget ${Number.isFinite(S.arms.budget) ? `${(S.arms.budget / 1000).toFixed(0)}k` : 'full'}`,
          `fade ${(S.perf.fade ?? 1).toFixed(2)} · blur ${(S.perf.streak ?? 0).toFixed(1)} px · hold ${S.bags.lastPose?.hold || '-'}`,
          `bag ${!S.bagId ? 'none' : S.bags.failed ? 'FAILED' : S.bags.bag?.id === S.bagId ? 'ready' : 'loading'} · drawn ${S.perf.bagDrawn ? 'yes' : 'no'} · ${S.carry}${S.bags.contextLost ? ' · 3D CONTEXT LOST' : ''}`,
          ...(S.vision?.gpu ? [`gpu ${S.vision.gpu.replace(/^ANGLE \(|\)$/g, '').slice(0, 60)}`] : []),
          `side ${S.side} · yaw ${S.body ? Math.round((S.body.yaw * 180) / Math.PI) + '°' : '-'} · fit ${S.body ? S.body.fitErrPx.toFixed(0) + ' px' : '-'}`,
          ...(S.carry === 'hand' ? [(({ state, src, mine, len, palmCm }) => `hand track ${state || '-'}${src ? `/${src}` : ''} · ${S.side} label ${mine ?? '-'} · palm ${len ?? '-'} px = ${palmCm} cm`)(S.bagHand.debug())] : []),
        ].join('\n');
      }

      // ---------- sources ----------
      // The camera's models: in a worker when the browser can (visionWorker.js),
      // else on this thread. ?worker=0 forces this thread (for comparing).
      const tracker = () => S.vision || S.landmarker;
      function ensureTracker() {
        if (tracker()) return Promise.resolve(tracker());
        S.trackerLoading ||= (query.get('worker') === '0' ? Promise.reject(new Error('?worker=0')) : new VisionWorker().init())
          .then((v) => {
            if (S.destroyed) return v.close();
            S.vision = v;
            return v;
          })
          .catch((err) => {
            if (query.get('worker') !== '0') console.warn('Vision worker unavailable, models on the main thread', err);
            return ensureLandmarker();
          })
          .finally(() => {
            S.trackerLoading = null;
          });
        return S.trackerLoading;
      }

      async function ensureLandmarker() {
        S.poseFailed = false;
        if (S.landmarker) return S.landmarker;
        try {
          S.landmarker = await loadPoseLandmarker(setStatus);
          return S.landmarker;
        } catch (err) {
          console.warn('Pose model failed to load', err);
          S.poseFailed = true;
          return null;
        }
      }

      function stopCamera() {
        cancelAnimationFrame(S.raf);
        S.stream?.getTracks().forEach((t) => t.stop());
        S.stream = null;
        video.srcObject = null;
        S.snapReady = false;
        S.bags.handTracker.reset();
      }

      function showStage() {
        intro.hidden = true;
        bar.hidden = false;
        setError('');
      }

      async function startCamera() {
        setError('');
        if (!navigator.mediaDevices?.getUserMedia) {
          setError(cameraErrorMessage({ name: 'NotFoundError' }));
          return;
        }
        stopCamera();
        try {
          // 1280x720; ?cam=1080 asks for 1920x1080 (the default for a day,
          // 2026-12-04: the user found the hand followed worse live; no gain
          // for the models, and a real camera's 1080p MJPEG costs decoding).
          // ?fps=60|120: ask for that frame rate
          // (a shorter exposure, less motion blur on a swinging hand). Ideals
          // only: the camera gives its nearest mode (debug panel: "cam").
          const big = query.get('cam') === '1080';
          const fps = Number(query.get('fps'));
          S.stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: S.facing,
              width: { ideal: big ? 1920 : 1280 },
              height: { ideal: big ? 1080 : 720 },
              ...(fps > 0 ? { frameRate: { ideal: fps } } : {}),
            },
            audio: false,
          });
          S.camSettings = S.stream.getVideoTracks()[0]?.getSettings?.() || null;
          S.pacer.reset();
        } catch (err) {
          setError(cameraErrorMessage(err));
          return;
        }
        if (S.destroyed) return stopCamera();
        video.srcObject = S.stream;
        await video.play().catch(() => {});
        await new Promise((r) => (video.videoWidth ? r() : video.addEventListener('loadedmetadata', r, { once: true })));
        canvas.width = video.videoWidth || 1280;
        canvas.height = video.videoHeight || 720;
        S.source = 'camera';
        S.arms.clear();
        S.rig = null;
        S.armRig = null;
        S.lastLandmarks = null;
        S.smoother.reset();
        showStage();
        const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
        $('[data-role="flip"]', root).hidden = devices.filter((d) => d.kind === 'videoinput').length < 2;
        loop();
        ensureTracker();
      }

      async function usePhoto(file) {
        if (!file || !file.type.startsWith('image/')) return;
        stopCamera();
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.src = url;
        await img.decode().catch(() => {});
        URL.revokeObjectURL(url);
        // Fit the photo into at most 1280px on the long edge.
        const k = Math.min(1, 1280 / Math.max(img.naturalWidth, img.naturalHeight));
        canvas.width = Math.round(img.naturalWidth * k);
        canvas.height = Math.round(img.naturalHeight * k);
        S.photo = img;
        S.source = 'photo';
        S.arms.clear();
        S.staticLandmarks = null;
        showStage();
        drawStatic();
        setStatus('Finding your shoulders…');
        const lmk = await ensureLandmarker();
        if (S.source !== 'photo' || S.photo !== img) return;
        if (lmk) {
          try {
            S.staticLandmarks = await detectOnImage(lmk, img, (mask) => S.arms.setMaskFromMP(mask));
          } catch {
            S.staticLandmarks = null;
          }
        }
        if (S.source === 'photo' && S.photo === img) drawStatic();
      }

      async function useMannequin() {
        stopCamera();
        S.mannequinImg = await mannequinImage();
        S.arms.setMaskFromImage(await mannequinMaskImage(), MANNEQUIN.width, MANNEQUIN.height);
        canvas.width = MANNEQUIN.width;
        canvas.height = MANNEQUIN.height;
        S.source = 'mannequin';
        S.staticLandmarks = mannequinLandmarks();
        showStage();
        drawStatic();
      }

      // ---------- snapshots ----------
      function snapshot() {
        if (S.source === 'none') return;
        canvas.toBlob((blob) => {
          if (!blob) return;
          const url = URL.createObjectURL(blob);
          S.snapshots.unshift({ url, name: getBag(S.bagId)?.name ?? 'No bag' });
          if (S.snapshots.length > 6) URL.revokeObjectURL(S.snapshots.pop().url);
          $('[data-role="snaps-wrap"]', root).hidden = false;
          $('[data-role="snaps"]', root).innerHTML = S.snapshots
            .map((s, i) => `<figure><img src="${s.url}" alt="Snapshot: ${esc(s.name)}"/><figcaption>${esc(s.name)}</figcaption><a class="link small" href="${s.url}" download="handbag-tryon-${i + 1}.png">Download</a></figure>`)
            .join('');
          const stage = $('[data-role="stage"]', root);
          stage.classList.remove('flash');
          void stage.offsetWidth;
          stage.classList.add('flash');
        }, 'image/png');
      }

      // ---------- controls ----------
      root.addEventListener('input', (e) => {
        const r = e.target.dataset.role;
        if (r === 'bagscale') {
          S.bagScale = Number(e.target.value);
          $('[data-role="bagscale-out"]', root).textContent = `${Math.round(S.bagScale * 100)}%`;
          if (S.source === 'photo' || S.source === 'mannequin') drawStatic();
        }
      });

      root.addEventListener('change', (e) => {
        const r = e.target.dataset.role;
        if (r === 'occlusion') {
          S.occlusion = e.target.checked;
          syncURL();
          if (S.source === 'photo' || S.source === 'mannequin') drawStatic();
        }
        if (r === 'file' || r === 'file2') {
          usePhoto(e.target.files?.[0]);
          e.target.value = '';
        }
      });

      root.addEventListener('click', (e) => {
        const t = e.target.closest('button');
        if (!t) return;
        const r = t.dataset.role;
        if (r === 'start-camera') startCamera();
        if (r === 'mannequin' || r === 'mannequin2') useMannequin();
        if (r === 'snap') snapshot();
        if (r === 'stop') {
          stopCamera();
          S.source = 'none';
          intro.hidden = false;
          bar.hidden = true;
          setStatus('');
          ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
        if (r === 'mirror') {
          S.mirror = !S.mirror;
          t.setAttribute('aria-pressed', S.mirror);
          t.classList.toggle('on', S.mirror);
        }
        if (r === 'flip') {
          S.facing = S.facing === 'user' ? 'environment' : 'user';
          S.mirror = S.facing === 'user';
          startCamera();
        }
        if (t.dataset.bag || t.dataset.carry || t.dataset.side) {
          if (t.dataset.bag) S.bagId = t.dataset.bag === 'none' ? null : t.dataset.bag;
          if (t.dataset.carry) S.carry = t.dataset.carry;
          if (t.dataset.side) S.side = t.dataset.side === 'left' ? 'left' : 'right';
          S.bags.pendulum.reset();
          $('[data-role="bag-panel"]', root).innerHTML = `<h2>Bag</h2>${bagHTML()}`;
          syncURL();
          loadBag();
          if (S.source === 'photo' || S.source === 'mannequin') drawStatic();
        }
      });

      loadBag();
      // Fetch body tracking in the background while the user reads the page,
      // so the camera starts tracking straight away. Failures are handled (and
      // reported) when the camera actually starts.
      setTimeout(() => {
        if (!S.destroyed) ensureTracker().catch(() => {});
      }, 300);

      // Start straight away with the mannequin if requested (handy for demos).
      if (query.get('source') === 'mannequin') useMannequin();

      return {
        destroy() {
          S.destroyed = true;
          stopCamera();
          S.bags.dispose();
          S.vision?.close();
          S.snapshots.forEach((s) => URL.revokeObjectURL(s.url));
        },
      };
    },
  };
}
