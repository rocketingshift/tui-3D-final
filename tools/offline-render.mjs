// Dev tool (not shipped). Needs: the dev server running (npx vite), Chrome at /usr/bin/google-chrome,
// and playwright-core (npm i --no-save playwright-core).
// Usage: node tools/offline-render.mjs <video.mp4> <outDir> [carry] [startSec] [secs] [fps] [occlusion 1|0]
// Env: PARTS=skin|mobile|resnet[:medium|full] (BodyPix arm prior), PHONE=1 (lite model; for portrait, pre-crop the video 9:16 with ffmpeg crop=608:1080), MIRROR=1, DOTS=1 (draw joints), SPIKES=1 (jitter spikes), BAG=<id>,
//      SIDE=left|right (default right), TRYON_URL (default https://localhost:5173/).
// Writes <outDir>/track.json: per frame side, pivot, bag top, hips, body/bag yaw.
// Frames land in <outDir>/fNNNN.jpg; join them with ffmpeg -framerate <fps> -i fNNNN.jpg.
// Offline render: step through a video frame by frame and run the app's real
// try-on code with simulated time, so results match a fast device.
import { chromium } from 'playwright-core';
import fs from 'node:fs';
const [video, outDir, carry = 'shoulder', start = '0', secs = '8', fps = '12', occ = '1'] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
// GPU=1 (run under prime-run): the real GPU instead of SwiftShader (BodyPix is too slow on the CPU).
const browser = await chromium.launch({ executablePath: '/usr/bin/google-chrome', args: [...(process.env.GPU ? ['--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=gl'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']), '--ignore-certificate-errors', '--autoplay-policy=no-user-gesture-required'] });
const page = await browser.newPage({ ignoreHTTPSErrors: true, viewport: process.env.PHONE ? { width: 390, height: 800 } : { width: 1000, height: 700 } });
const errs = [];
page.on('pageerror', (e) => errs.push(e.message));
await page.route('**/__test.mp4', (r) => r.fulfill({ path: video, contentType: 'video/mp4' }));
// No hot reload: editing a source file during a long render must not reload the page.
await page.route(/\/@vite\/client/, (r) => r.fulfill({ contentType: 'application/javascript', body: 'export const createHotContext=()=>({accept(){},dispose(){},prune(){},invalidate(){},on(){},off(){},send(){},data:{}});export const updateStyle=()=>{};export const removeStyle=()=>{};export const injectQuery=(u)=>u;' }));
await page.goto(process.env.TRYON_URL || 'https://localhost:5173/#/', { waitUntil: 'networkidle' });
await page.exposeFunction('saveFrame', (i, url) => fs.writeFileSync(`${outDir}/f${String(i).padStart(4, '0')}.jpg`, Buffer.from(url.split(',')[1], 'base64')));
if (process.env.DOTS) await page.evaluate(() => { window.__DOTS = 1; });
if (process.env.RIGID) await page.evaluate(() => { window.__RIGID = 1; });
// MATTE=1: per frame, matte_<t>.png = R: arm layer alpha over the bag, G: bag footprint alpha, B: strap-only layer alpha (for tools/edge-metric.mjs).
await page.exposeFunction('saveMatte', (t, url) => fs.writeFileSync(`${outDir}/matte_${t}.png`, Buffer.from(url.split(',')[1], 'base64')));
if (process.env.MATTE) await page.evaluate(() => { window.__MATTE = 1; });
if (process.env.MATTEDBG) await page.evaluate(() => { window.__MATTEDBG = 1; });
if (process.env.MATTESCALE) await page.evaluate((v) => { window.__MATTESCALE = +v; }, process.env.MATTESCALE);
// BUDGET=<px>: fixed matte pixel budget per arm, as a slow phone ends up with (adaptBudget floor 6000).
if (process.env.PARTS) await page.evaluate((v) => { window.__PARTS = v; }, process.env.PARTS);
if (process.env.BUDGET) await page.evaluate((v) => { window.__BUDGET = +v; }, process.env.BUDGET);
if (process.env.RS || process.env.GRAIN) await page.evaluate(([rs, g]) => { if (rs) window.__RS = +rs; if (g !== undefined && g !== null) window.__GRAIN = +g; }, [process.env.RS, process.env.GRAIN ?? null]);
if (process.env.CROPM || process.env.CROPPX) await page.evaluate(([m, px]) => { if (m) window.__CROPM = +m; if (px) window.__CROPPX = +px; }, [process.env.CROPM, process.env.CROPPX]);
if (process.env.FULLDRAW) await page.evaluate(() => { window.__FULLDRAW = 1; });
if (process.env.NS) await page.evaluate((v) => { window.__NS = +v; }, process.env.NS);
if (process.env.CHEEK) await page.evaluate(() => { window.__CHEEK = 1; });
if (process.env.NOBLUR) await page.evaluate(() => { window.__NOBLUR = 1; });
if (process.env.LAYER) await page.evaluate(() => { window.__LAYER = 1; });
if (process.env.TEXMODE) await page.evaluate((v) => { window.__TEXMODE = v; }, process.env.TEXMODE);
const stats = await page.evaluate(async ({ carry, side, start, secs, fps, occ, bagId, light, mirror }) => {
  const { loadPoseLandmarker } = await import('/src/tryon/pose.js');
  const { buildRig, LandmarkSmoother, BAG_RIG } = await import('/src/tryon/rig.js');
  const { buildBodyFrame, YawTracker } = await import('/src/tryon/bodyFrame.js');
  const { LayerOrder } = await import('/src/tryon/layerOrder.js');
  const layerOrder = new LayerOrder();
  const yawTracker = new YawTracker();
  const track2 = (window.__track2 = []);
  const { BagRenderer, measureLight, measureLightSide } = await import('/src/tryon/bagRenderer.js');
  const { ArmOccluder } = await import('/src/tryon/armOcclusion.js');
  const { handGrip, handRotation } = await import('/src/tryon/handCarry.js');
  const { HandTracker } = await import('/src/tryon/handTracking.js');
  const { pixelsPerMetre } = await import('/src/tryon/bagPose.js');
  const hands = new HandTracker();
  if (window.__CROPM) hands.cropM = window.__CROPM;
  if (window.__CROPPX) hands.cropPx = window.__CROPPX;
  if (carry === 'hand' && !window.__NOHANDS) { hands.load(); while (hands.state === 'loading') await new Promise((r) => setTimeout(r, 50)); }
  const { drawBagLayer, MotionBlur, bagDrawBox } = await import('/src/tryon/bagComposite.js'); const drawBox = (st) => (window.__FULLDRAW ? null : bagDrawBox(bags.screenBox, st, frame)); const blur = new MotionBlur(); let lastSince = null;
  const lmk = await loadPoseLandmarker();
  const bags = new BagRenderer();
  if (window.__RIGID) bags.handTracker.rigid = true;
  bags.boxOnly = !window.__FULLDRAW;
  if (window.__RS) bags.renderScale = window.__RS; if (window.__GRAIN !== undefined) bags.grain = window.__GRAIN;
  if (light) Object.assign(bags.light, light);
  if (!(await bags.load(bagId))) throw new Error('bag failed to load');
  if (window.__TEXMODE) bags.model.traverse((o) => { if (!o.material) return; for (const m of [].concat(o.material)) for (const k of window.__TEXMODE === 'all' ? ['map', 'normalMap', 'roughnessMap', 'metalnessMap'] : ['map']) if (m[k]) { m[k].minFilter = 1006; m[k].generateMipmaps = false; m[k].needsUpdate = true; } });
  if (window.__NS !== undefined) bags.model.traverse((o) => { if (!o.material) return; for (const m of [].concat(o.material)) if (m.normalMap) m.normalScale.set(window.__NS, window.__NS); });
  const arms = new ArmOccluder();
  if (window.__MATTEDBG) arms.captureDebug = true;
  if (window.__MATTESCALE) arms.matteScale = window.__MATTESCALE;
  if (window.__BUDGET) arms.budget = window.__BUDGET;
  // PARTS=medium|full|low: BodyPix arm prior (?arms=parts), run on every frame (no lag)
  let parts = null;
  if (window.__PARTS) { const { ArmParts } = await import('/src/tryon/armParts.js'); const [pm, pr] = window.__PARTS.split(':'); parts = new ArmParts({ model: pm, resolution: pr || 'medium' }); await parts.load(); if (parts.state !== 'ready') throw new Error('BodyPix: ' + parts.error); }
  const smoother = new LandmarkSmoother();
  const v = document.createElement('video');
  // A blob URL supports seeking (the routed URL has no range requests).
  const blob = await (await fetch('/__test.mp4')).blob();
  v.muted = true; v.src = URL.createObjectURL(blob); v.preload = 'auto';
  await new Promise((r) => v.addEventListener('loadeddata', r, { once: true }));
  const W = v.videoWidth, H = v.videoHeight, frame = { width: W, height: H };
  const c = document.createElement('canvas'); c.width = W; c.height = H; const ctx = c.getContext('2d');
  const n = Math.round(secs * fps);
  let tracked = 0, drawn = 0;
  for (let i = 0; i < n; i++) {
    const t = start + i / fps;
    v.currentTime = t;
    await new Promise((r) => v.addEventListener('seeked', r, { once: true }));
    const res = lmk.detectForVideo(v, Math.round(1000 + t * 1000));
    const lm = res.landmarks?.[0];
    const worldLandmarks = res.worldLandmarks?.[0];
    let rig = null, smooth = null, body = null;
    if (lm) {
      smooth = smoother.smooth(lm, frame, t);
      rig = buildRig(smooth, frame, BAG_RIG);
      window.__armRig = buildRig(lm, frame, BAG_RIG); // this frame's raw joints (arm cut-out)
      body = buildBodyFrame(worldLandmarks, smooth, frame);
      if (body) body.yaw = yawTracker.update(body.yaw, t);
      if (res.segmentationMasks?.[0] && occ) arms.setMaskFromMP(res.segmentationMasks[0]);
      if (!rig) (window.__miss = window.__miss || []).push([i, 'norig', +lm[11].visibility.toFixed(2), +lm[12].visibility.toFixed(2), Math.round(Math.hypot((lm[11].x - lm[12].x) * W, (lm[11].y - lm[12].y) * H))]);
    } else (window.__miss = window.__miss || []).push([i, 'nopose']);
    res.close();
    if (mirror) { ctx.save(); ctx.translate(W, 0); ctx.scale(-1, 1); ctx.drawImage(v, 0, 0, W, H); ctx.restore(); } else ctx.drawImage(v, 0, 0, W, H);
    if (rig) {
      tracked++;
      bags.matchLighting(measureLight(v, rig, W), window.__NOSIDE ? null : measureLightSide(v, smooth, frame), mirror); (window.__side = window.__side || []).push(+bags.lightSide.toFixed(2));
      let handPoints = null;
      if (carry === 'hand' && hands.model) {
        const j = window.__armRig?.[side];
        const centre = j?.k?.ok ? j.k : j?.w;
        handPoints = hands.detect(v, frame, centre, pixelsPerMetre(rig), 1000 + t * 1000);
        if (window.__DOTS && handPoints) (window.__handDots = handPoints.image);
      }
      const layer = bags.render({ rig, landmarks: smooth, carry, side, body, frame, mirror, t, scale: 1,
        handRig: window.__armRig, worldLandmarks, handPoints });
      const pose = bags.lastPose;
      if (pose) {
        const P = (k, points = smooth) => ({ x: points[k].x * W, y: points[k].y * H });
        const xy = ({ x, y }) => ({ x, y });
        // lastPose is in video coordinates, before mirroring.
        track2.push({
          i, t: +t.toFixed(2), side, bagTop: pose.bagTop, pivot: pose.pivot, hasStrap: !!bags.strapLayer,
          hipR: P(24), hipL: P(23), ppm: pose.ppmBody,
          bodyYawDeg: body ? (body.yaw * 180) / Math.PI : null,
          bagYawDeg: (pose.yaw * 180) / Math.PI,
          rollDeg: ((pose.roll || 0) * 180) / Math.PI,
          outwardDeg: (side === 'right' ? -10 : 10) * (pose.carry === 'shoulder' ? 1 : pose.carry === 'crossbody' ? 0.4 : 0.6),
          fitErrPx: body ? body.fitErrPx : null, carry: pose.carry,
          sR: P(12), sL: P(11), wRraw: P(16, lm), wLraw: P(15, lm), sRraw: P(12, lm), sLraw: P(11, lm),
          swayDeg: bags.pendulum ? bags.pendulum.angle * 57.3 * (pose.swing ?? 1) : null,
          vis23: +(lm[23].visibility ?? -1).toFixed(2), vis24: +(lm[24].visibility ?? -1).toFixed(2), hipsEst: !!rig.hipsEstimated,
          rigHR: xy(rig.right.h), rigHL: xy(rig.left.h), rigSL: xy(rig.left.s), across: rig.across,
          rawGrip: carry === 'hand' ? handGrip(window.__armRig?.[side], pose.ppmBody) : null, handRot: !!pose.handRotation, handOk: !!handPoints, quat: pose.quat, handImg: handPoints?.image.map((q) => [+q.x.toFixed(1), +q.y.toFixed(1), +(q.z ?? 0).toFixed(1)]), handWorld: handPoints?.world.map((q) => [+q.x.toFixed(4), +q.y.toFixed(4), +q.z.toFixed(4)]), rawPivot: pose.hand?.grip, vis: [13, 15, 17, 19, 14, 16].map((k) => +(lm[k].visibility ?? -1).toFixed(2)),
          rawHandYawDeg: carry === 'hand' ? ((handRotation(lm, worldLandmarks, frame, pose.ppmBody, side, 0)?.yaw ?? NaN) * 180) / Math.PI : null,
        });
      }
      if (window.__LAYER && layer) { const lc = document.createElement('canvas'); lc.width = layer.width; lc.height = layer.height; const lg = lc.getContext('2d'); lg.fillStyle = '#7f7f7f'; lg.fillRect(0, 0, lc.width, lc.height); lg.drawImage(layer, 0, 0); await window.saveFrame(9000 + i, lc.toDataURL('image/png')); }
      if (pose) { (window.__ang = window.__ang || []).push(+(bags.pendulum.angle * 57.3 * pose.swing).toFixed(1)); (window.__track = window.__track || []).push([i, pose.bagTop.x, pose.bagTop.y, pose.ppmBody, pose.pivot.x, pose.pivot.y, pose.carry, pose.hold || '', +rig.L.w.ok, +rig.L.e.ok, +(smooth[16].visibility ?? -1).toFixed(2), +(smooth[15].visibility ?? -1).toFixed(2), +(smooth[14].visibility ?? -1).toFixed(2)]); }
      if (pose) {
        const zm = (i) => (smooth[i].z * W) / pose.ppmBody;
        const hip = (zm(23) + zm(24)) / 2;
        const fwd = (e, w) => +(hip - Math.min(zm(e), zm(w))).toFixed(2);
        (window.__fwd = window.__fwd || []).push([fwd(14, 16), fwd(13, 15)]);
      }
      if (layer) {
        drawn++;
        let L = layer;
        if (!window.__NOBLUR) {
          if (bags.smoother.jumped || lastSince !== i - 1) blur.reset();
          lastSince = i;
          const anchor = mirror ? { x: W - pose.pivot.x, y: pose.pivot.y } : pose.pivot;
          L = blur.apply(layer, anchor, t, true, 0.05 * pose.ppmBody, drawBox(null));
          if (blur.streak) (window.__blur = window.__blur || []).push([i, +Math.hypot(blur.streak.dx, blur.streak.dy).toFixed(1), Math.round(anchor.x), Math.round(anchor.y)]);
        }
        const box = drawBox(window.__NOBLUR ? null : blur.streak);
        const shadow = drawBagLayer(ctx, L, { rig, ppm: pose.ppmBody, mirror, box });
        if (occ) {
          const layer = layerOrder.update(body, pose);
          if (track2.length) {
            // Which arms overlap the bag (for tools/check-layers.mjs): sample the bag's alpha along each arm.
            const q = 8, ac = (window.__ac ||= document.createElement('canvas'));
            ac.width = Math.ceil(W / q); ac.height = Math.ceil(H / q);
            const ag = ac.getContext('2d'); ag.clearRect(0, 0, ac.width, ac.height); ag.drawImage(L, 0, 0, ac.width, ac.height);
            const a = ag.getImageData(0, 0, ac.width, ac.height).data;
            const overlap = {};
            for (const sd of ['right', 'left']) {
              const j = rig[sd]; let hit = false;
              const pts = [[j.s, j.e], [j.e, j.w]].filter(([p0, p1]) => p0 && p1);
              for (const [p0, p1] of pts) for (let k = 0; k <= 10; k++) {
                let x = p0.x + (p1.x - p0.x) * k / 10, y = p0.y + (p1.y - p0.y) * k / 10;
                if (mirror) x = W - x;
                const xi = Math.floor(x / q), yi = Math.floor(y / q);
                if (xi >= 0 && yi >= 0 && xi < ac.width && yi < ac.height && a[(yi * ac.width + xi) * 4 + 3] > 128) hit = true;
              }
              overlap[sd] = hit;
            }
            Object.assign(track2[track2.length - 1], { layer, overlap });
          }
          if (parts) { if (parts.model === 'skin') parts.segmentSkin(v, W, H, Math.round(1000 + t * 1000)); else await parts.segment(v, W, H); arms.partsLatest = parts.latest; }
          const arm = arms.render({ source: v, rig, armRig: window.__armRig, landmarks: smooth, carry: pose.carry, hold: pose.hold, side: pose.side, layer, frame, ppm: pose.ppmBody, mirror, bagLayer: L, strapLayer: bags.strapLayer, shadow, bagBox: box, live: true, t, gripClip: pose.carry === 'hand' ? { x: pose.bagTop.x, y: pose.bagTop.y, dx: pose.down?.x ?? 0, dy: pose.down?.y ?? 1 } : null, handCaps: pose.handCaps });
          if (arm) ctx.drawImage(arm, 0, 0);
          (window.__perfMatte ||= []).push(arms.perfMatte ?? 0);
          if (window.__MATTE && window.__MATTEDBG && arms.debug) {
            const M = await import('/src/tryon/armMatte.js');
            for (const [key, d] of Object.entries(arms.debug)) {
              const { roi } = d; const n = roi.w * roi.h;
              const prior = M.capsulePrior(roi, d.caps), post = M.colorPosterior(d.rgba, roi, prior);
              const panels = [null, prior, post === prior ? new Float32Array(n).fill(0.5) : post, d.person, d.prev || new Float32Array(n).fill(0.5), d.alpha];
              const dc = document.createElement('canvas'); dc.width = roi.w * panels.length; dc.height = roi.h;
              const dg = dc.getContext('2d'); const im = dg.createImageData(dc.width, roi.h);
              for (let y = 0; y < roi.h; y++) for (let x = 0; x < roi.w; x++) for (let k = 0; k < panels.length; k++) {
                const o = (y * dc.width + k * roi.w + x) * 4, i = y * roi.w + x;
                if (!panels[k]) { im.data[o] = d.rgba[i * 4]; im.data[o + 1] = d.rgba[i * 4 + 1]; im.data[o + 2] = d.rgba[i * 4 + 2]; }
                else { const v = panels[k][i] === panels[k][i] ? panels[k][i] * 255 : 128; im.data[o] = im.data[o + 1] = im.data[o + 2] = v; if (k === panels.length - 1 && v > 127) im.data[o] = 255; }
                im.data[o + 3] = 255;
              }
              dg.putImageData(im, 0, 0);
              await window.saveMatte(`dbg_${key}_${t.toFixed(2)}`, dc.toDataURL('image/png'));
              await window.saveMatte(`dbg_${key}_${t.toFixed(2)}_info`, 'data:,' + btoa(JSON.stringify({ roi, caps: d.caps.map((c) => ({ part: c.part, side: c.side, a: [Math.round(c.a.x), Math.round(c.a.y)], b: [Math.round(c.b.x), Math.round(c.b.y)], w: Math.round(c.w) })), fast: arms.armState })));
            }
            arms.debug = {};
          }
          if (window.__MATTE) {
            const mc = document.createElement('canvas'); mc.width = W; mc.height = H;
            const mg = mc.getContext('2d', { willReadFrequently: true });
            const A = new Uint8ClampedArray(W * H), F = new Uint8ClampedArray(W * H);
            if (arm) { mg.drawImage(arm, 0, 0); const d = mg.getImageData(0, 0, W, H).data; for (let k = 0; k < W * H; k++) A[k] = d[k * 4 + 3]; }
            mg.clearRect(0, 0, W, H); mg.drawImage(L, 0, 0); const fd = mg.getImageData(0, 0, W, H).data; for (let k = 0; k < W * H; k++) F[k] = fd[k * 4 + 3];
            const B = new Uint8ClampedArray(W * H); if (bags.strapLayer) { mg.clearRect(0, 0, W, H); mg.drawImage(bags.strapLayer, 0, 0); const sd = mg.getImageData(0, 0, W, H).data; for (let k = 0; k < W * H; k++) B[k] = sd[k * 4 + 3]; }
            const out = mg.createImageData(W, H);
            for (let k = 0; k < W * H; k++) { out.data[k * 4] = A[k]; out.data[k * 4 + 1] = F[k]; out.data[k * 4 + 2] = B[k]; out.data[k * 4 + 3] = 255; }
            mg.putImageData(out, 0, 0);
            await window.saveMatte(t.toFixed(2), mc.toDataURL('image/png'));
          }
        }
      }
    }
    if (window.__DOTS && smooth) {
      const dot = (x, y, col) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 3, 0, 7); ctx.fill(); };
      for (const k of [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]) dot(smooth[k].x * W, smooth[k].y * H, k % 2 ? '#0f0' : '#00f');
      const ps = bags.lastPose;
      const ang = (sd) => Math.round(Math.atan2(Math.abs(sd.w.x - sd.e.x), sd.w.y - sd.e.y) * 57.3);
      (window.__dbg = window.__dbg || []).push([i, ps?.hold, 'L', ang(rig.L), 'R', ang(rig.R), ps && Math.round(ps.pivot.x), ps && Math.round(ps.pivot.y)]);
      if (ps) { dot(ps.pivot.x, ps.pivot.y, '#f00'); dot(ps.bagTop.x, ps.bagTop.y, '#f0f'); }
      if (window.__handDots) { for (const q of window.__handDots) dot(mirror ? W - q.x : q.x, q.y, '#0ff'); window.__handDots = null; }
    }
    if (window.__CHEEK && smooth) {
      const P = (k) => ({ x: smooth[k].x * W, y: smooth[k].y * H });
      const eyeD = Math.hypot(P(3).x - P(6).x, P(3).y - P(6).y);
      const patch = (a, b) => { const x = (P(a).x + P(b).x) / 2, y = (P(a).y + P(b).y) / 2, r = Math.max(2, eyeD * 0.15);
        const cc = document.createElement('canvas'); cc.width = cc.height = 4; const g2 = cc.getContext('2d'); g2.drawImage(v, x - r, y - r, 2 * r, 2 * r, 0, 0, 4, 4);
        const d = g2.getImageData(0, 0, 4, 4).data; let l = 0; for (let q = 0; q < d.length; q += 4) l += 0.2126 * d[q] + 0.7152 * d[q + 1] + 0.0722 * d[q + 2]; return l / 16; };
      const imgLeft = P(3).x < P(6).x ? patch(3, 9) : patch(6, 10), imgRight = P(3).x < P(6).x ? patch(6, 10) : patch(3, 9);
      (window.__cheek = window.__cheek || []).push(+Math.log(imgLeft / imgRight).toFixed(2));
    }
    window.__times = (window.__times || []).concat(+v.currentTime.toFixed(2));
    await window.saveFrame(i, c.toDataURL('image/jpeg', 0.85));
  }
  return { track2: window.__track2, n, tracked, drawn, W, H, times: window.__times.filter((_, k) => k % 24 === 0), track: window.__track || [], miss: window.__miss || [], ang: window.__ang || [], dbg: window.__dbg || [], blur: window.__blur || [], cheek: window.__cheek || [], side: (window.__side || []).filter((_, k) => k % 8 === 0) };
}, { carry, side: process.env.SIDE === 'left' ? 'left' : 'right', start: +start, secs: +secs, fps: +fps, occ: occ === '1', bagId: process.env.BAG || 'atom-tote', light: process.env.LIGHT ? JSON.parse(process.env.LIGHT) : null, mirror: !!process.env.MIRROR });
// Jitter: distance of each bag position from the mean of its neighbours (consecutive frames only), in mm.
const tr = stats.track;
const jit = [];
const pivotJit = [];
for (let k = 1; k < tr.length - 1; k++) {
  if (tr[k - 1][0] !== tr[k][0] - 1 || tr[k + 1][0] !== tr[k][0] + 1) continue;
  const dx = tr[k][1] - (tr[k - 1][1] + tr[k + 1][1]) / 2;
  const dy = tr[k][2] - (tr[k - 1][2] + tr[k + 1][2]) / 2;
  jit.push((Math.hypot(dx, dy) / tr[k][3]) * 1000);
  const px = tr[k][4] - (tr[k - 1][4] + tr[k + 1][4]) / 2;
  const py = tr[k][5] - (tr[k - 1][5] + tr[k + 1][5]) / 2;
  pivotJit.push((Math.hypot(px, py) / tr[k][3]) * 1000);
  if (process.env.VIS) console.log('vis', tr[k][0], JSON.stringify(tr[k].slice(8)));
  if (process.env.SPIKES && jit[jit.length - 1] > 15) console.log('spike', JSON.stringify(tr[k - 1].slice(6)), JSON.stringify(tr[k]), JSON.stringify(tr[k + 1].slice(6)), jit[jit.length - 1].toFixed(0));
}
jit.sort((a, b) => a - b);
pivotJit.sort((a, b) => a - b);
const q = (values, f) => values[Math.floor(f * (values.length - 1))]?.toFixed(1);
delete stats.track;
fs.writeFileSync(`${outDir}/track.json`, JSON.stringify(stats.track2));
delete stats.track2;
console.log(JSON.stringify(stats),
  `jitter_mm median=${q(jit, 0.5)} p90=${q(jit, 0.9)} max=${q(jit, 1)}`,
  `pivot_jitter_mm median=${q(pivotJit, 0.5)} p90=${q(pivotJit, 0.9)}`, 'errors', JSON.stringify(errs));
await browser.close();
