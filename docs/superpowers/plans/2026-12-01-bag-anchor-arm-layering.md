# Bag anchor + arm layering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Anchor the bag to a fixed, user-chosen side of the body that turns with the torso, and layer arms over the bag with a per-arm matte whose edge matches the real arm.

**Architecture:** A body frame built from MediaPipe `worldLandmarks` (metres) plus a fitted affine camera supplies the torso yaw, metric offsets in pixels, and camera depth. `bagPose` picks joints by person side (not image side) and uses that frame. A depth-based `LayerOrder` decides per arm part whether it is in front of the bag (default front). `armMatte` builds a per-arm alpha inside the bag's region: capsule prior × colour model × person mask, then a guided filter on the camera image and temporal smoothing. All of it is pure JS on typed arrays, so vitest can test it.

**Tech Stack:** JS (ES modules), three.js 0.187, @mediapipe/tasks-vision 1.2.x, vitest, playwright-core + Chrome for offline renders; Python 3 + SAM 2 (transformers) in a scratch venv for reference masks only.

**Spec:** `docs/superpowers/specs/2026-12-01-bag-anchor-arm-layering-design.md` (Vietnamese). Read it first. Section numbers below refer to it.

## Global Constraints

- Web app must keep running on iPhone XS Safari: target ≥ 27 fps on `?debug=1`. If the edge criterion needs it, accept down to 22 fps, never ~15 (spec §4.5–4.6, §7.5).
- Keep `@mediapipe/tasks-vision` + three.js. Add a new runtime dependency only if it runs on iPhone XS.
- Side choice: `'right' | 'left'`, default `'right'`. Side = person's side (MediaPipe 12/14/16/24 = right, 11/13/15/23 = left). Never derive it from image position. Mirror only flips the display.
- Arms are IN FRONT of the bag by default. An arm part is behind only when its camera depth is farther than the bag by more than 0.30 m, with hysteresis (spec §6.2).
- Long sleeves that fail the edge test: the arm still stays in front. Report numbers; this does not block shipping (spec §4.7).
- Criteria 3 and 4 count only when measured with the phone setup: `PHONE=1` (lite model, portrait 9:16 crop), the same segmentation cadence as the phone.
- `npm test` and `npx vite build` must pass after every task. Rewrite tests that encode replaced rules to the new rules; don't just delete them.
- No git commits. The user has not asked for any; all work stays uncommitted. Every "commit" step in this plan is replaced by "run `npm test`".
- Dev server: `npx vite` (HTTPS, `.certs/`) at https://localhost:5173. Sample video: `~/Downloads/Model posing _ Natural simple modeling poses _ Fashion model test shoot _ How to & visual tutorial_1080p.mp4` (42 s, 1920×1080, 25 fps).

## Review Focus

1. Mirrored (selfie) display: the bag must stay on the person's chosen side. Mirroring only flips the picture, and the matte ROI must be flipped with it. Tests: Task 3 (`mirrorPose keeps side`) and Task 6 (`mirror flips ROI`).
2. No world landmarks: still photo (`detectOnImage`), mannequin, or `res.worldLandmarks` empty. Fall back to the 2D path without crashing. Test: Task 3 (`no body frame falls back to 2D yaw`).
3. Profile view with the far shoulder hidden: yaw near ±90°, and the bag still on the chosen side. Test: Task 2 (`profile yaw`).
4. Arm partly outside the picture, or wrist not visible: no capsule for the missing part, and the ROI is clipped to the frame. Test: Task 5 (`roi clipped to frame`).
5. User toggles the side while the camera runs: the bag snaps to the new side, it does not glide across the body. Test: Task 3 (`PoseSmoother restarts on side change`).

---

### Task 1: Reference arm masks and layer labels (fixed BEFORE any algorithm work)

**Files:**
- Create: `tools/export-frames.mjs`: dumps chosen frames and MediaPipe landmarks to a folder (reuses the offline-render page setup).
- Create: `tools/make-arm-refs.py`: SAM 2 masks from keypoint prompts.
- Create: `tests/fixtures/arm-ref/refs.json`, `tests/fixtures/arm-ref/<tSec>.png` (R channel = person's right arm, G = left arm, 0/255, full 1920×1080).
- Create: `tests/fixtures/layer-labels.json`.

**Interfaces:**
- Produces: `refs.json` = `[{ t: number, side: 'right'|'left', carry: 'shoulder'|'crossbody'|'hand', note: string }]`, at least 12 entries. In each one an arm overlaps where that carry/side puts the bag.
- Produces: `layer-labels.json` = `[{ t, carry, side, right: 'front'|'behind'|'none', left: 'front'|'behind'|'none' }]`, at least 30 entries. They must cover crossed arms (0–1 s, 16–18 s, 33.7–36.3 s), hand on belly (9.3 s), hands on hips (10–10.7 s), arms hanging (19–20 s, 32–33 s), hand to hair (1.3–2.3 s), and turning/back to camera (6.3–8.0 s). `none` = the arm does not overlap the bag.

- [ ] **Step 1:** Write `tools/export-frames.mjs <video> <outDir> <t1,t2,...>`. It saves `f_<t>.png` (full-res) and `lm_<t>.json` (image + world landmarks, full pose model). Run it for the candidate times above.
- [ ] **Step 2:** Create a scratch venv: `uv venv $SCRATCH/sam --python 3.12 && uv pip install -p $SCRATCH/sam torch transformers pillow numpy`. Write `make-arm-refs.py`, which uses `facebook/sam2.1-hiera-large` (transformers `Sam2Model`) with:
  - positive points: 5 evenly spaced points along shoulder→elbow→wrist→hand tip of that arm;
  - negative points: torso centre, the other arm's elbow/wrist, and the hip mid.

  Output the per-side PNG.
- [ ] **Step 3:** Overlay each mask on its frame (red/green 40% alpha) and inspect every one by eye. Where a mask leaks onto the torso or misses the hand, add points (a per-frame override dict in the script) and regenerate. Record anything you could not fix in `note`. Copy the accepted PNGs and `refs.json` into `tests/fixtures/arm-ref/`. Keep each PNG < 100 KB (8-bit, 2 channels used).
- [ ] **Step 4:** Write `layer-labels.json` by looking at the frames, using real-world ordering per spec §6.2 (hanging arm = front).
- [ ] **Step 5:** `npm test`. Expected: still 109/109 (fixtures only). From here on, do not edit these fixtures.

### Task 2: Body frame from world landmarks

**Files:**
- Create: `src/tryon/bodyFrame.js`
- Test: `tests/bodyFrame.test.js`

**Interfaces:**
- Produces: `buildBodyFrame(world, image, frame) -> BodyFrame | null`. `world` and `image` are MediaPipe landmark arrays (33); returns null if either is missing, or if shoulders/hips have visibility < 0.3.
- `BodyFrame` = `{ up, across, fwd: [x,y,z] unit vectors in world space (across = toward person's LEFT; fwd points out of the chest, toward the camera when facing it), yaw: radians (0 = facing camera, +π/2 = person's left side toward camera, wraps at ±π), A: [[ax,ay,az],[bx,by,bz]] (linear px-per-metre part of the camera), offsetPx(v3) -> {x,y}, depth(p3) -> metres (larger = farther from camera), world(i) -> [x,y,z], fitErrPx: number }`.
- Produces: `class YawTracker { constructor({ minCutoff=0.8, beta=0.5 }), update(yaw, t) -> continuous smoothed yaw (unwrapped, may exceed ±π), reset() }`.

- [ ] **Step 1: Write failing tests**. Build a synthetic body: world joints of a 0.34 m-wide, 0.48 m-tall torso with arms, rotate it about the vertical by θ, and project it orthographically at 600 px/m into a 1280×720 frame. The tests:
  - `yaw matches the rotation`: for θ in [-170°…180°, step 10°], `|wrap(yaw-θ)| < 1°`.
  - `facing camera: fwd points toward camera` → `fwd[2] < -0.9` at θ=0 (MediaPipe z: smaller = closer).
  - `offsetPx is the camera's linear part`: `offsetPx([0.1,0,0])` ≈ projection difference within 0.5 px.
  - `fit ignores legs and hidden points`: legs (25–32) displaced by 300 px with visibility 0.1, and `fitErrPx < 2`.
  - `profile yaw`: θ=90° with the far shoulder at visibility 0.2 → `|yaw-90°| < 3°`.
  - `YawTracker unwraps through ±180`: feed 170°, 179°, -179°, -170°. The output is monotonic increasing and every step < 15°.
- [ ] **Step 2:** `npx vitest run tests/bodyFrame.test.js` → FAIL (module missing).
- [ ] **Step 3:** Implement. Camera fit = weighted least squares `[X Y Z 1] → (u,v)` over joints [0, 7, 8, 11–16, 23, 24], weights = max(0.05, visibility), joints with visibility < 0.3 excluded. (Algorithm and sign conventions: the spike `spike.mjs` in the spec §5.1. Its `fwd` sign was inverted; fix it here.) `depth(p) = p[2]` (MediaPipe world z is camera-aligned). YawTracker = unwrap against the previous output, then `OneEuro` from `rig.js`.
- [ ] **Step 4:** Run → PASS. `npm test` all green.

### Task 3: Bag pose by person side, using the body frame

**Files:**
- Modify: `src/tryon/rig.js` (`buildRig` returns `right`/`left` person-side references as well)
- Modify: `src/tryon/bagPose.js` (`bagPose`, `PoseSmoother`, `mirrorPose`)
- Test: `tests/bag.test.js`

**Interfaces:**
- Consumes: `BodyFrame` (Task 2).
- Produces: `buildRig(...)` result gains `right`, `left` (the same objects as `L`/`R`, chosen by landmark index).
- Produces: `bagPose(rig, landmarks, carry, frame, { scale, handleHeight, handMargin, side = 'right', body = null })`. The returned pose gains `side`, `anchor3d: [x,y,z]` (world metres, bag centre), and `bagDepth: number` (= `body.depth(anchor3d)`, or null without a body).
  - `near` = `rig[side]`, `far` = the other side.
  - `outward(near)` keeps working in image space.
  - Yaw:
    - with a body: `yaw = body.yaw + outwardYawSign * TUNE.outwardYaw * k` (k as today: 1 shoulder, 0.4 crossbody, 0.6 hand), where the sign turns the front away from the body on the near side;
    - without a body: today's `bodyYaw(landmarks, frame)` path, unchanged.
  - Crossbody: bag at the hip on `side`, strap end over the shoulder of the other side.
- Produces: `PoseSmoother.smooth` restarts when `pose.side` changes (like a carry change). `mirrorPose` keeps `side`.

- [ ] **Step 1: Write failing tests**:
  - `back to camera: bag stays on the person's right`: mannequin landmarks with x mirrored about the centre (person's right now on image-right), side 'right' → `bagTop.x > centreX`.
  - `side left puts the bag on the left joints` (facing camera → image-right).
  - `crossbody side right: bag at right hip, strap over left shoulder`.
  - `hand side left uses the left wrist`.
  - `yaw follows the body frame`: body frame from Task 2's synthetic body at θ=60° → `pose.yaw ≈ θ ± outward` (within 1°).
  - `no body frame falls back to 2D yaw` (existing `bodyYaw` result).
  - `PoseSmoother restarts on side change`: the smoothed pivot jumps fully to the new side in one frame.
  - `mirrorPose keeps side`.
  - All existing `bagPose` tests pass unchanged (default side 'right' on a camera-facing mannequin = old image-left behaviour).
- [ ] **Step 2:** Run → new tests FAIL.
- [ ] **Step 3:** Implement. In `buildRig`, record `right = L0, left = R0` before the facing-away swap.
- [ ] **Step 4:** Run → PASS. `npm test` green.

### Task 4: Wire the body frame and side choice through the app and offline tool; verify criteria 1–2

**Files:**
- Modify: `src/tryon/bagRenderer.js` (`render({... side, body })` passes them to `bagPose`; pendulum/smoother unchanged)
- Modify: `src/tryon/tryonView.js`:
  - keep `res.worldLandmarks?.[0]`;
  - build `S.body = buildBodyFrame(world, lm, frame())` with yaw from `S.yawTracker`;
  - new `S.side` (default 'right');
  - Bag panel: segmented control "Bên đeo: Trái | Phải", next to the carry style buttons, same styling;
  - `?debug=1` adds the line `side · yaw° · fit px`.
- Modify: `tools/offline-render.mjs`:
  - env `SIDE=left|right`;
  - writes `track.json` per frame: `{ i, t, side, bagTop, hipR, hipL, bodyYawDeg, bagYawDeg, fitErrPx }`.
- Create: `tools/check-anchor.mjs <track.json>`: prints PASS/FAIL for criteria 1 and 2.

**Interfaces:**
- Consumes: `buildBodyFrame`, `YawTracker` (Task 2); `bagPose` options `side`, `body` (Task 3).
- Produces: `BagRenderer.render(opts)` accepts `side`, `body`. `S.body` is available to the occlusion code (Task 6).

- [ ] **Step 1:** Write `check-anchor.mjs`:
  - **Criterion 1:** for frames where `|hipR.x-hipL.x| ≥ 0.05·ppm`, the bag is nearer the chosen-side hip than the other hip in 100% of them.
  - **Criterion 2:** `|wrap(bagYaw - bodyYaw - outwardDeg)| ≤ 15°` in every frame, and no consecutive `|ΔbagYaw| > 30°`.
- [ ] **Step 2:** Implement the wiring.
- [ ] **Step 3:** Run offline renders (dev server up), all 4 runs at 12 fps:
  - `SIDE=right` landscape;
  - `SIDE=left` landscape;
  - `PHONE=1 SIDE=right`;
  - `MIRROR=1 SIDE=right`, on the 0–42 s range.

  Run `check-anchor.mjs` on each. Expected: PASS ×4. Open the contact sheets for the turning range 5–9 s and confirm by eye that the bag stays on the chosen side.
- [ ] **Step 4:** `npm test` and `npx vite build` green.

### Task 5: Depth-based layer order (replaces the 2D "over the torso" rules)

**Files:**
- Create: `src/tryon/layerOrder.js`
- Modify: `src/tryon/armOcclusion.js`:
  - `occluders()` uses `LayerOrder`;
  - remove `armsInFront`, `steadyArms`, `slowArms`;
  - keep the grip / forearm-carry / shoulder-strap exceptions;
  - capsules are no longer narrowed over the torso; the matte (Task 6) decides the edge.
- Test: `tests/layerOrder.test.js`; rewrite the replaced cases in `tests/arms.test.js`.

**Interfaces:**
- Consumes: `BodyFrame` (Task 2), `pose.bagDepth`, `pose.side` (Task 3).
- Produces: `class LayerOrder { constructor({ behindM = 0.30, frontM = 0.22 }), update(body, pose) -> { parts: Array<{ side: 'right'|'left', part: 'upper'|'fore'|'hand', front: boolean }>, bagBehindBody: boolean }, reset() }`.
  - A part's depth = depth of its midpoint (hand = wrist + 0.08 m along the forearm).
  - A part becomes behind when `depth - bagDepth > behindM`, and returns to front when `< frontM`.
  - `bagBehindBody` = `pose.bagDepth > body.depth(near hip) + 0.05` and `|yaw| > 60°` on the bag's side.
- Produces: `occluders(rig, landmarks, carry, frame, ppm, hold, layer)` returns `{ body: segs[], strap: segs[], wholePerson: boolean }`. `segs` carry `side`, `part`, and a width at the full arm width (`UPPER_W/FORE_W/HAND_W`).

- [ ] **Step 1: Write failing tests**:
  - `hanging arm is in front even with depth bias`: wrist 0.15 m nearer or 0.15 m farther than the bag → front.
  - `crossed arms in front`.
  - `hand behind the back is behind`: wrist 0.35 m farther → behind.
  - `no flicker`: depth alternating 0.27/0.31 m for 20 frames → at most 1 change.
  - `back to camera: the arm nearer the camera is in front`.
  - `side-on, bag on the near side: far arm 0.4 m farther is behind`.
  - `bag behind body when turned away` → `wholePerson: true`.
  - The grip/forearm/strap exception tests in `arms.test.js` still pass.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Without a body frame, every arm part overlapping the bag is front (decision 3).
- [ ] **Step 4:** Add `tools/check-layers.mjs <track.json> tests/fixtures/layer-labels.json`. It needs the offline-render track to also log `parts` per frame. Run it with `PHONE=1` on the labelled times. Expected: ≥ 95% correct, and 0 flips within any run of labelled frames that share a label. Tune `behindM`/`frontM` only if this fails, and record the final values.
- [ ] **Step 5:** `npm test` green.

### Task 6: Per-arm matte

**Files:**
- Create: `src/tryon/armMatte.js`
- Test: `tests/armMatte.test.js`

**Interfaces:**
- Produces:
  - `matteRoi(bagBox, capsules, frame) -> {x,y,w,h} | null`: bag bbox ∩ union of the capsule bboxes, padded by 0.03·ppm, clipped to the frame.
  - `capsulePrior(roi, capsules, { core = 0.55, outer = 1.5 }) -> Float32Array`: 1 inside `core·w/2` of a segment, 0 beyond `outer·w/2`, smoothstep between.
  - `colorPosterior(rgba, stride, roi, prior) -> Float32Array`: 16³-bin RGB histograms; foreground samples where prior > 0.9, background samples where prior == 0 inside the ROI; Laplace-smoothed ratio. Where foreground and background histograms overlap (Bhattacharyya > 0.8), return the prior unchanged (same-colour sleeve: decision 7).
  - `guidedFilter(guide: Float32Array (gray 0..1), p: Float32Array, w, h, r, eps) -> Float32Array`: box filters via running sums, O(w·h).
  - `armMatte({ rgba, stride, roi, capsules, personAlpha: Float32Array (roi-sized, 0..1), prev: Float32Array|null, motionPx, ppm }) -> Float32Array`: `p = prior × colour × personAlpha`, then `guidedFilter(r = max(2, round(0.012·ppm)), eps = 1e-3)`, then `temporalBlend`.
  - `temporalBlend(prev, cur, motionPx) -> Float32Array`: `alpha = clamp(motionPx / (0.02·ppm) · 0.7, 0.15, 1)`. That is Wanna's `segmentationSmoothMultiplier`, scaled to our units.

- [ ] **Step 1: Write failing tests** with synthetic 200×200 images:
  - `snaps a misplaced capsule to the real arm edge`: skin-coloured 30 px stripe over a black area, capsule centred 8 px off. After `armMatte` (no prev), the mean distance of the 0.5-iso line from the true stripe edge is ≤ 1.5 px.
  - `background outside the person is removed`: personAlpha 0 on the right half → alpha < 0.05 there.
  - `same-colour sleeve falls back to the capsule`: stripe and surround the same colour → alpha ≥ 0.5 everywhere inside `core·w/2`.
  - `static input converges, a fast move follows at once`: prev = shifted matte, `motionPx` large → result equals cur within 0.05.
  - `roi clipped to frame`: a capsule partly outside the frame → ROI inside the frame. A null wrist (no fore/hand capsule) → only the upper capsule is used.
  - `mirror flips ROI`: `matteRoi` on mirrored capsules = mirrored ROI.
  - `guidedFilter of a constant is the constant`, and it runs in O(n) (2000×2000 under 400 ms in node).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS. `npm test` green.

### Task 7: Integrate the matte; verify criterion 4 and timing

**Files:**
- Modify: `src/tryon/armOcclusion.js`, `ArmOccluder.render`:
  - for each front part from `LayerOrder`, compute `matteRoi`;
  - read the ROI pixels from `source` (drawImage the ROI into a reusable canvas, then `getImageData`);
  - personAlpha = the person mask sampled into the ROI;
  - run `armMatte` per side (keep `prev` per side), and paint `alpha × source` into the arm layer, clipped to bag/strap footprint as today;
  - `wholePerson` → the person mask (also matted with `guidedFilter` on the ROI) covers the bag.
- Modify: `src/tryon/tryonView.js`:
  - `needsMask` keeps gating;
  - `S.perf.matte` (ms) is shown in `?debug=1`.
- Create: `tools/edge-metric.mjs <renderDir> tests/fixtures/arm-ref`. The offline render with `MATTE=1` writes each arm alpha (inside the bag footprint) as `matte_<t>.png`. The metric reports, per frame and overall:
  - mean / p95 boundary distance (px at 1080p) between our 0.5-iso edge and the reference edge, inside the bag footprint;
  - pasted %: pixels where our alpha > 0.5 and ref = 0, divided by bag footprint area.

**Interfaces:**
- Consumes: `LayerOrder` (Task 5), `armMatte`, `matteRoi` (Task 6), `S.body` (Task 4).

- [ ] **Step 1:** Implement the integration and the metric tool.
- [ ] **Step 2:** Run `PHONE=1 MATTE=1 node tools/offline-render.mjs <video> <out> <carry> …` at every `refs.json` time (with its carry/side), then run `edge-metric.mjs`. Pass = mean ≤ 2 px, p95 ≤ 4 px, pasted ≤ 0.5%.
  - If it fails: tune only `core/outer`, the guided filter `r/eps`, and the histogram bins.
  - If it still fails on bare arms: try adding MediaPipe `selfie_multiclass_256x256` body-skin as an extra factor in `p` (behind a flag), and measure its cost.
  - Report the result either way.
- [ ] **Step 3:** Timing on the laptop GPU. Use the old fake-webcam script (`pw/live2-gpu.mjs` from the previous session scratchpad, run via `prime-run`); copy and adapt it. Record median and p95 for frame ms and `matte` ms, with an arm over the bag, before and after. Budget (Claude's call): matte ≤ 4 ms median on the laptop at phone resolution. Over that, reduce ROI resolution (matte at 0.5× ROI, then bilinear upsample) and re-measure the edge.
- [ ] **Step 4:** `npm test`, `npx vite build` green.

### Task 8: Hand-over: comparison video, long-sleeve check, docs

**Files:**
- Modify: `docs/handbag-tryon.md` (replace the "Arm occlusion rules" section with the new rules + side choice + matte; keep the "learned" notes that still hold).
- Output (not in repo): `../test-renders/bag-tryon-v17-*.mp4`, `../test-renders/compare-v16-vs-v17.mp4`.

- [ ] **Step 1:** Render v17 on the same scenes and carries as `bag-tryon-v16-tote.mp4`: landscape, and phone portrait with `PHONE=1`. Make a side-by-side comparison video (v16 left, v17 right).
- [ ] **Step 2:** Long sleeves: find one freely licensed stock clip (e.g. Pexels) of a person in long sleeves the same colour as the top, arms crossed / hand on the belly, and store it in `~/Downloads`. Render with `PHONE=1`, inspect the arm edges by eye, and write the observed quality into the hand-over. There is no reference mask for this clip, so no numeric pass/fail (decision 7).
- [ ] **Step 3:** Update `docs/handbag-tryon.md` and the sticky note `active.md` (results, numbers, what the user should test on the iPhone with `?debug=1`).
- [ ] **Step 4:** Final: `npm test` + `npx vite build` green. Report criteria 1–7 with their numbers.
