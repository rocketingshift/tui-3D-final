# Handbag try-on

A 3D handbag follows the shopper's body in the camera view. MediaPipe Pose
gives the body landmarks, and three.js renders the bag.

- Carry styles: on the shoulder, crossbody, or in the hand. In hand carry the
  top handle stays in the selected hand as the elbow bends. The grip sits past
  the wrist toward the index and pinky, with the forearm direction as a fallback.
  If the wrist leaves the frame or the grip cannot be tracked, the bag holds
  its last pose for 400 ms and then hides. Tracking stops 1% from the edge
  and resumes 2.5% inside.
- Size is true to scale. Pixels per metre come from the shoulder span (34 cm)
  or the torso length (48 cm), whichever is larger.

## Code

| File | What it does |
| --- | --- |
| `src/tryon/bagPose.js` | Where the bag hangs. This file only does maths: carry styles, torso edge, scale, body turn, the bag's own smoothing (`PoseSmoother`) and sway (`Pendulum`). |
| `src/tryon/handCarry.js` | Hand grip and rotation from MediaPipe landmarks, filtering and short holds through tracking loss. |
| `src/tryon/bagRenderer.js` | Bag catalogue (`BAGS`), model loading and rendering. It matches the brightness and tint to the camera image, and the light's side to the face. Both cheeks are the same skin, so the brighter one faces the light (`measureLightSide`, smoothed over a few seconds; the default is used when no face is visible). It also adds a faint grain. The bag is rendered at 0.7× resolution so it is as soft as the camera. |
| `src/tryon/bagComposite.js` | Draws the bag with a soft shadow and a contact shadow. Shadows are clipped to the body outline, so none falls on the wall. Also adds motion blur (`MotionBlur`): when the bag moves fast, it is blurred along its motion, like the camera blurs the body (1/60 s exposure, at most 5 cm). |
| `src/tryon/armOcclusion.js` | Draws arms back in front of the bag (see the rules below). |
| `src/tryon/armMatte.js` | The arm edge: capsules snapped to the image, colour model, guided filter, blend over time. |
| `src/tryon/layerOrder.js` | Which arm parts are in front of the bag, and whether the bag is behind the body. |
| `src/tryon/bodyFrame.js` | Body turn (yaw) from the 3D landmarks, rate-limited. |
| `src/tryon/tryonView.js` | The try-on page: Bag panel, live camera loop and status messages. |
| `src/tryon/visionWorker.js`, `vision.worker.js` | The pose and hand models in a Web Worker (see "On a phone"). `maskAlpha.js` turns the person mask into the small alpha both threads use. |
| `tools/prepare_bag_glb.py` | Turns a downloaded model into a web-ready one. |

### Which side, and what is in front

- **The bag stays on one side of the body**, the one the shopper picks in the
  Bag panel ("Which side", default right; `?side=left`), also with the back to
  the camera or side-on. Crossbody: bag at that hip, strap over the other
  shoulder. Hand carry: that hand. The body's turn (yaw) is followed at most
  600°/s (`YawTracker` in `bodyFrame.js`): the lite pose model sometimes flips
  the torso 150° in one frame.
- **Front or behind comes from 3D depth** (`layerOrder.js`), with hysteresis.
  An arm part goes behind the bag when it is more than 30 cm farther away, and
  comes back in front under 22 cm. The bag goes behind the body when it is more
  than 6 cm farther than the hip on its own side (back under 3 cm): from about
  50° of turn for a shoulder or hand bag, about 150° for crossbody. With the bag
  behind, the whole person covers it, except a crossbody strap, which then runs
  over the back.
- **The shoulder bag turns rigidly with the torso, 45° outward** (`carryYaw`).
  From the front its face and side gusset both show (as in the Perfect
  Corp demo); it is face-on with the bag side turned 45° toward the camera and
  45° the other way in a full profile. History: rigid at 10° it went edge-on, a
  sliver, in profile; then it was turned to face the camera whenever its side
  did (`sideFaceYaw`), which kept it at -1…-10° in every pose of the user's
  laptop clip, a flat picture that never turned ("xoay chả giống thật").
  Crossbody turns with the torso, 4° outward. Hand carry (pose model's hand
  points) follows the hand's
  yaw (world landmarks when available) and tilts with the knuckle line as seen
  in the picture (70 %, at most 30°; faded out when the hand is edge-on). With
  the hand model the hanging bag **turns about the vertical with the knuckle
  line, all the way** (user 2026-12-04: "tự do hơn ... theo độ xoay của cổ
  tay"; `hangYaw`, `hangQuat`). The line's turn comes from the knuckles'
  depth, which jumped 10° -> 70° -> 30° frame to frame on a still fist (user
  clip 2026-12-03 14:51), so `HandCarryTracker.hangHeading` takes the median
  of the last 3 readings (one wild reading dropped, one frame of delay), and
  holds when the knuckle line is near vertical. **A moving hand keeps its turn**: the reading's confidence is scaled by
  1 / (1 + (v / 1.5)²), v the wrist's speed in palm lengths per second (the
  wrist: turning the fist hardly moves it). On the live tests the reading
  changed 16°/s with the wrist still and 50-166°/s (p90 to 750°/s) with it
  moving: the bag spun while the hand only moved. Walking clip: the bag's
  turn 110 -> 30°/s; wrist-turning clip 116 -> 110°/s (still follows).
  **Which way it turns**: the
  reading is a line (+89° and -89° are one, side-on), taken as the line
  nearest the current turn at camera rate, so the bag follows the hand on
  past side-on (about 90° away: the way it was turning). Live test
  2026-12-04 ("không đúng chiều quay"): each time the reading passed ±90° the
  pinky's knuckle crossed the index's in the picture (the hand went on; 16
  of 17 crossings on the recorded clips too), but the bag turned 20° the
  hand's way and then 80° back the other way round. Filter 0.8 Hz, beta
  0.2, at most 180°/s; front always shown (past side-on it showed its plain
  back). Live tests are captured by the dev server with `?watch=1` (off by
  default: it cost the tracking ~8 % of hands found) (`vite.config.js`
  debugWatch: `.watch/frames` = camera without bag | stage, 10/s, and
  `.watch/state.jsonl` = state and all 21 hand points at 10/s, plus every
  tracker reading at camera rate with the index and pinky knuckles). Tried and
  dropped the same day: a ±60° limit plus "change side only through the
  middle" (a real turn past side-on became a 95-120° jump on the wrist clip);
  picking, of a reading and its mirror, the one nearer the bag's turn (it
  overrode right readings and wound round); a palm two-pose solve picked by
  the thumb (agreed with the model's sign 96-99 %: no gain); filtering the
  shortest way round with ties to the last clear reading (the turn-back
  above);
  the forearm's ±90° pronation/supination from neutral (the user's idea: the
  hand model's depth fit it in only 18-53 % of frames; the pose model's
  forearm was ~90° off the hand's axis). When the
  finger landmarks drop out, the bag holds its orientation briefly before
  easing back to the torso-relative angle.
- **Hand carry follows the carrying hand by itself** (`bagHand.js`,
  `BagHandTracker`), with or without the body in view. Which hand it is comes
  from the hand model's left/right label (right front-on and side-on in the
  user's clips) plus a constant-velocity prediction and a gate around it: a
  hand labelled the other side is never taken. On a miss the bag follows the
  pose model's hand plus the fist's offset from it (not onto a hand labelled
  the other side; that pose hand within 0.2 m of where the bag was last
  placed, growing 2 m/s up to 0.6 m: the hand moved on), or with no body
  stays where the hand was for 1 s; then it is hidden. A hand labelled the
  other side where the bag is held hides it after 0.5 s (was 4 frames: the
  bag blinked out with both hands near each other, live test 2026-12-04
  "mất 1 lúc rồi hiện lại"). It does not run on along the last motion (that
  overshot and jumped back; checked again 2026-12-05 on 3 clips: no better
  where the hand is found again, a swinging hand turns round). When the grip jumps (hand found again), the bag slides there
  (critically damped, 45 ms) instead of teleporting; the grip filter is One
  Euro 0.7 Hz, beta 8 per m/s, with half its lag put back from the hand's
  speed while the hand is seen and moving faster than 0.15 m/s. User clip
  2026-12-03 14:51: jumps p99 79 -> 31 px, on re-finding p90 56 -> 24 px.
  The crop is placed and
  sized from the hand (at least 40 cm at the body's scale); the whole frame
  is searched when the crop misses or nothing is followed: every 200 ms while
  the hand is seen, every 66 ms once it is missed (a hand labelled the other
  side in the crop does not count as the hand). Missed for 100 ms, a hand
  labelled the carrying side at 0.85+ anywhere is taken, when seen there
  twice in a row or where the pose model's hand is (body front-on): the gate
  turned away a hand swung far during a miss and the bag waited. User clip
  2026-12-03 18:04 (full body, arm swinging): right hand in view but not
  followed 344 -> 106 of 693 frames; bag behind the hand (p90) 58 -> 9 cm
  at slow speed. The bag's size
  comes from the palm in 3D, calibrated against the body while it is seen
  front-on. The pose model's left/right is only a hint (it swaps sides after
  turns). `?debug=1` shows a "hand track" line: state, the label for the
  carrying side, palm px and cm. User clip 2026-12-03 08:45: bag on the left
  hand 165 -> 72 frames of 2040, right hand in view without a bag 220 -> 20.
- **Hand carry uses the MediaPipe Hand Landmarker** (`handTracking.js`,
  model in `public/models/hand_landmarker.task`) on a square crop around the
  carrying hand; in a full-body frame the hand is too small for its palm
  detector. The grip is the fist
  (knuckles + first finger joints). Default: the handle lies along the
  knuckle line (follows every twist and tilt of the hand) and the bag hangs
  below it. `?grip=rigid`: the whole bag is fixed in the fist with the hand's
  full 3D turn, grabbed hanging (user asked for "không trọng lực"; on the
  2026-12-03 clip it pointed up/sideways whenever the wrist bent). Without a
  hand-model result the pose model's hand points are used as before.
  `?debug=1` shows the hand model's time per frame.
  Camera: 1280x720 (`?cam=1080` asks for 1920x1080; it was the default on
  computers for a day: the user found the hand followed worse live, and a
  real camera's 1080p MJPEG costs decoding), at the browser's default rate;
  `?fps=60` (or 120) asks
  for a frame rate (ideals: the camera gives its nearest mode; `?debug=1`
  shows it as `cam WxH@fps`). A higher rate means a shorter exposure, so less
  blur on a swinging hand (the hand model loses a blurred hand, user clip
  18:04). 1080p adds little to the models (pose input 640 px, hand crop
  256 px); with a fake camera on the laptop it cost nothing measurable (30
  frames a second, same model times as 720p). The user's laptop webcam (HTI-UC320) gives
  30 fps at every size, whatever is asked; the laptop screen is 60 Hz.
  The hand's turn comes from the picture landmarks with their relative depth,
  not the metric world landmarks (those squashed the hand: knuckle span 0.38 x
  palm length vs ~0.8 real). The bag keeps the face nearest its current one
  (palm down, front/back is undefined) and moves less when the knuckle line is
  near vertical. iPhone clip: rotation jitter 6.5/56° -> 1.2/9.7° (p50/p90).
  The bag hangs below the fist and takes half the knuckle line's tilt (at
  most 25°): fully along it, a thumb-up fist ran the handle diagonally
  through the hand with the bag off to one side. The hand model tracks one
  hand (two ran its palm detector every frame: 26-31 ms on the user's
  laptop); when pose + hand model take over 45 ms it runs every 2nd frame,
  the tracker's prediction in between.
- **Low-visibility hips keep MediaPipe's position** (`BAG_RIG.modelHips`). Below
  the 0.5 cutoff, buildRig used to guess the hips perpendicular to the shoulder
  line at 1.55 × the span; turned or seen from below both are wrong (280 px off
  in the user's clip, the bag floated ~15 cm off the body). At the switches
  MediaPipe's own hips moved 1–2 cm, the guess 7–29 cm. They stay flagged
  `hipsEstimated`, so ScaleTracker still holds the scale (MediaPipe's
  low-visibility hips give a jumpier scale: p90 4–5 %/frame vs 1.7 %). Laptop
  clip close and turned: bag-vs-shoulder change per frame max 12.7 → 1.0 cm;
  iPhone clip 6.8 → 2.9 cm, jitter p90 21 → 15 mm.
- **A shoulder bag hangs tilted 8°, bottom outward** (`restTilt`): it hangs from
  the strap on the shoulder and rests on the hip, which pushes its bottom out.
  The tilt is in the body's own plane and seen at the body's turn: full facing
  the camera, 0 side-on, mirrored with the back turned (a tilt from the 2D strap
  angle jumped −3…−15° with the stance and flipped inward mid-turn). Sway adds
  to it. Hand and crossbody bags hang down with gravity.
- **No double smoothing.** Hand carry filters the grip directly from raw hand
  landmarks. The body landmarks are smoothed once (`LandmarkSmoother`);
  `BagRenderer` does not smooth the bag's position or a body-frame yaw again
  (each second stage doubled the lag: position ~70 → ~135 ms at a slow sway).
- **A turn is not a cut.** `LandmarkSmoother` restarts its filters on a jump
  measured against the larger of the shoulder span and the torso height (the
  span collapses side-on: 125 → 7 px in the user's clip, and by span alone the
  filters restarted on nearly every frame, so the bag got raw joints). Restart
  on a move over 0.8 × that size in one frame (~40 cm) or a size change over
  25 %.
- **Steady body scale (`ScaleTracker`, live video).** When hip visibility
  hovers at the 0.5 cutoff (hips at the picture's bottom edge), `buildRig`
  guesses the hips from the shoulders in some frames. The scale switched source
  with them, and turned 50° the span is foreshortened: 987 → 494 → 1126 px/m in
  0.2 s, so the bag halved and popped back. With guessed hips the tracker now
  holds the last measured scale. Its lower bound is the shoulder estimate × the
  learned ratio (minimum over real-hip frames), so stepping closer still grows
  the bag at once. It drifts to that bound over 6 s. Result on the user's raw
  clip (15 fps): bag jitter p90 20.6 → 12.0 mm and 26.0 → 20.5 mm, p98
  64 → 43 and 63 → 41 mm, size jumps > 5 % 11 → 4. The sample video is unchanged
  where nothing was wrong. A torso stabilizer that discounted an arm pulling the
  shoulder point was tried and did not help (arm-fast jitter 2.8 → 2.8 mm,
  user clip slightly worse), so it is not used.
- **In profile** the bag's outward offset fades smoothly to zero (it was a
  sign that flipped with a few pixels of noise and slid the bag across the hip).
- **An arm hanging beside the bag is in front of it.** Nobody carries a bag
  with the arm behind it.
- **Crossbody strap:** only forearms and hands are painted over the strap. The
  shoulder end of each upper arm is cut out of the strap region, stopping
  before the elbow so a forearm crossing there still shows.
- **Hand carry:** of the holding arm only the gripping fingers cover the bag,
  and only above the bag body (the bag hangs below that arm; its matte punched
  shirt-coloured holes in the bag). The other arm covers the bag only when seen
  clearly (wrist and elbow visibility >= 0.8; hidden behind the bag it reads
  0.5-0.75). The wrist's depth never puts the bag behind the body (only the turn).
- **Offline renders on the laptop GPU** (`GPU=1`, NVIDIA via ANGLE GL) sometimes
  drop whole meshes of the bag (it looks see-through). SwiftShader renders the
  same poses correctly; check bag-shape bugs without `GPU=1`.
- **Fast arms** (wrist faster than 1.5 m/s) are not cut: the tracked wrist lags
  behind the blurred arm.

### The arm edge (matte)

The arm's outline over the bag is the part people look at most closely. Per
arm, inside a box around the bag (`armMatte.js`):

1. Capsules for upper arm (9.5 cm), forearm (7.5 cm) and hand (9 cm, 17 cm
   long, towards the knuckles), slid up to 3 cm sideways onto image edges
   (`refineCapsules`): the lite model's joints are often 1–2 cm off.
2. A colour model (16³ histograms) of arm against surroundings decides each
   pixel it is sure about; the capsule decides the rest. Colour is switched
   off only when arm and surroundings are nearly the same colour.
3. The person mask is a soft gate (it is blurry: fingers read about 0.5).
4. A fast guided filter snaps the edge to the image, then a motion-compensated
   blend over time keeps it steady without leaving a ghost behind a moving arm.

Each arm is painted only inside its own region (1.5× the capsule width), so one
arm's rules never let the other arm's matte through.

Measured on the sample video (16 hand-checked frames, phone setup), against
reference masks: edge off by 7.4 px on average (goal 2 px), 0.86% of the bag
wrongly covered (goal 0.5%). Good where an arm crosses the bag against
clothes (1–3 px); worst where skin lies on skin (forearm over the other arm,
hand on a bare belly). A body-skin model (`selfie_multiclass`) was tried
offline: it removed as many correct arm pixels as wrong ones, so it is not
used.

The person mask (a GPU readback) is read only when an arm comes within 10 cm
of the last frame's bag box, and the matte is computed once per camera frame
(the screen may redraw faster; the camera pixels are still fresh).

Cost on the laptop GPU: 13–15 ms per frame for the matte (30–32 fps).
The matte grid shrinks only when the matte itself is slow: over ~12 ms per
camera frame (GPU read + JS) its pixel budget drops (to 24k px per arm at the
least), under ~6 ms it grows back to full resolution (`adaptBudget`). It used
to follow the frame rate (22 fps target); on the iPhone pose detection alone
takes 35–40 ms, so the matte sat at 6k px and the arm outline was coarse and
jagged while costing ~3 ms. `?debug=1` shows it as `budget`.
The arm shown is built at full frame resolution by `sharpAlpha`: the grid
matte is interpolated per frame pixel and turned into a signed distance to
its 0.5 contour, so the outline is one pixel of anti-aliasing and the arm is
opaque inside (scaled up by the GPU, the matte's ramp became 5–20 screen
pixels: a blurred, see-through arm). On the 16 reference frames: ramp
7.3 → 0.8 px, see-through share of the arm 15% → 2%, edge position unchanged.
The contour is smoothed over ~2 px first (`EDGE_SMOOTH_PX`): with a 1 px edge
the matte's few-pixel wiggles (skin and shirt alike) showed as a wavy outline.
The arm capsules come from the raw joints of the same camera frame
(`armRig`), not the smoothed ones: the matte cuts this frame's pixels, and
the smoothed joints trail a moving arm (a fast forearm vanished behind the
bag). The old rule that dropped an arm above 1.5 m/s is gone for the same reason.

**`?arms=parts` (opt-in): BodyPix arm prior** (`armParts.js`). The matte learns
the arm's colours from the capsule around the joints; with the joints beside
the arm (turned ~30°, arm at the body's edge) it learned the background and
pasted it onto the bag (iPhone clip 21:18). With `?arms=parts` a BodyPix
ResNet50 (~45 MB, from the tfjs model CDN) segments the arms, beside the camera
loop (latest mask, never waiting); its mask, box-blurred over 2.5 cm and kept
inside the capsules' reach, is the matte's prior (`partsPrior`). On the 16
reference frames (laptop GPU): edge mean 8.4 → 7.0 px (`?parts=full` 6.6),
pasted 1.07 → 0.38 % (worst frame 6.1 → 1.2 %). Laptop GPU: BodyPix ~130 ms
per run, the app 30 → 20 fps. `?debug=1` shows `arms parts <state> · <ms> · <MB>`.
ResNet50 (~96 MB of tensors on the GPU) crashed Safari on the user's iPhone, so
`?arms=parts` now uses MobileNetV1 0.75 at full internal resolution (5 MB of
tensors): edge 7.5 px, pasted 0.36 %, missed 2.2 % (ResNet at medium: 7.0 /
0.38 / 2.2; MobileNet at medium missed more arm: 8.9 px). Laptop: 70–95 ms per
run, 36 → 28 fps. ResNet stays reachable as `?arms=parts-resnet`.
User on the laptop: `?arms=parts` lags when moving (the mask is a few frames
old) and the whole app stutters (BodyPix and MediaPipe share the GPU).
`?arms=skin` tries MediaPipe's selfie_multiclass segmenter (16 MB) on the same
frame instead (no lag): laptop 20 ms per frame (40 → 20 fps); 16 refs: edge
7.3 px, pasted 1.02 % (the sample's bare midriff counts as skin).
`?matte=half` caps
the grid at half resolution.

## On a phone

- **The phone must see the hips.** A phone held at arm's length shows head and
  chest only, and the bag hangs below the picture. In a test with that framing,
  hand carry showed the bag in 2 of 24 frames and crossbody showed only the
  strap. When less than 60% of the bag body is in the picture (`bagInView`),
  the status line asks the shopper to step back or prop the phone up.
- **Lost 3D context.** Under memory pressure the browser can drop the WebGL
  context. The bag then renders empty until three.js restores the context. The
  status line and `?debug=1` (`3D CONTEXT LOST`) say so.
- **The pose model gets a copy at most 640 px tall** (`DETECT_MAX_SIDE`): the
  model runs at 256 px, landmarks are the same as on the full frame (1.2 px
  median, the same as re-running the full frame), and the person mask comes out
  at the input size, so a quarter of the pixels to read back. The bag and the
  arm matte still use the full camera frame.
- **The models run in a Web Worker** (`visionWorker.js`; MediaPipe's own advice:
  `detectForVideo` blocks its thread until the GPU is done). On the main thread
  that wait was ~60 % of all main-thread time in hand carry (laptop profile,
  2026-12-03), so drawing and detection took turns. Now the worker analyses
  frame N+1 while the page draws frame N, and the page shows each frame with
  its own result. Laptop, hand carry: 26-36 -> 33-42 frames tracked a second
  (the camera's rate); with the CPU slowed 4x (DevTools; workers are not
  slowed) 9-11 -> 14-27. Needs module workers and WebGL2 in OffscreenCanvas
  (Chrome, Safari 17+); otherwise, after 5 worker errors in a row, or with
  `?worker=0`, the models run on the main thread as before. Two models in one
  module worker: MediaPipe clears `self.ModuleFactory` after each task and its
  re-import is cached, so the worker puts it back (`create`).
- **Hand first, then the pose** (hand carry, `vision.worker.js`): the worker
  posts the hand of a frame as soon as it has it and runs the pose after. The
  page takes it at once only if it continues the followed hand
  (`BagHandTracker.updateEarly`; the pose of that frame then goes to
  `attachPose`), and draws. Anything else (a miss, finding, relocating) waits
  for the frame's pose, as before: the first version used the previous
  frame's pose for those and for the fist's offset from the pose hand, which
  put the bag off the hand where a swing turns (test: 35 px). Camera frame to
  the bag moving: 20 -> 8 ms (p50, when followed; laptop, 2026-12-04).
  OFF by default (`?early=1` on): live the user found it slower and jerkier
  than the checkpoint (the bag moved 8 ms after some frames and 20 ms after
  others, and each frame was drawn twice).
- **A fast camera** (`pacing.js`, PosePacer): when a frame with the pose costs
  more than 0.9 x the camera's frame interval, the pose runs on every 2nd
  frame (never two skipped in a row; the hand on every frame). Fake 60 fps
  camera on the laptop: 44 -> 53 new frames a second shown. `?pace=0` turns
  it off. Only for a camera at 40 fps or more and while the hand is followed:
  at 30 fps the slow frames are the whole-frame searches after a miss, when
  the pose is needed most.
- **Tried and dropped: the hand models in a second worker** beside the pose.
  Both slowed down (pose 12 -> 17 ms, hand crop 5 -> 11 ms) and frames fell
  from 44 to 29-33 a second: WebGL from several workers ends in one GPU
  process queue. The hand model on the CPU (to run beside the GPU pose):
  crop 31 ms, whole frame 68 ms, far slower.
- `?debug=1`: `fps` counts new camera frames on screen, `draws` also the
  redraws; `round trip hand A / B ms` is frame to hand result / to pose
  result; `window.__perfLog` keeps the last 5000 timings and tracker states.
  The tracker's state shares measured live with a fake camera (y4m) vary run
  to run by ±8 % of frames: too noisy to compare settings (720p vs 1080p
  looked 0.3 % vs 10 % lost once, then the same in 3 repeats).
- **Discrete GPU.** The models' WebGL2 context (worker) and the bag's three.js
  renderer ask for `powerPreference: 'high-performance'`, so a laptop with two
  GPUs may run them on the discrete one. Only a hint: macOS follows it; Chrome
  on Windows may not (then: Windows Settings > Display > Graphics > Chrome >
  High performance, or `chrome://flags/#force-high-performance-gpu`); on Linux
  start the browser with `prime-run`. `?debug=1` shows the models' GPU (`gpu …`).
- **The page draws only new camera frames** (plus every 250 ms for the status
  line): redrawing the same frame at the screen's 60 Hz redid the arm cut-out
  and the 3D bag for nothing.
- **Hand carry reads nothing back to find the bag**: its screen box comes from
  the model's 3D box (`BagRenderer.screenBox`). Reading the rendered bag waited
  on the GPU (~6 ms a frame once the models shared it from the worker). With a
  strap the box is still read from the rendered layer (straps change shape).
- **Hand carry draws the bag's layers in its box only** (`bagDrawBox`: the 3D
  box on screen, padded, grown by half the blur streak): the upscale of the 3D
  render, the motion-blur copies (up to 16), both shadows and the grain. They
  were whole-frame draws. A second laptop (weak GPU, 2026-12-03) tracked 13-17
  frames a second with the pose model at 33-66 ms and the matte waiting 21-31 ms
  on the GPU: GPU-bound, and fill rate is what a weak GPU lacks. SwiftShader as a
  weak-GPU stand-in: those draws 101-211 -> 34 ms a frame; no change on the
  Quadro. `?fulldraw=1` (page) / `FULLDRAW=1` (offline) draws whole frames, for
  comparisons. Measured on the same laptop GPU: the hand model on the CPU costs
  29 ms vs 6 ms on the GPU, so it stays on the GPU.
- `sharpAlpha` fills grid cells far from the arm edge instead of computing each
  pixel (same bytes, `tests/sharpAlpha.test.js`): 3.6 -> 2.2 ms a call.
- Lite vs full pose model on the laptop GPU: 9 vs 12 ms with the mask, 8 vs 8.5
  without; most of a call is the fixed GPU round trip, not the model.
- Phones load the "lite" pose model (screen ≤ 700 px or ≤ 4 CPU cores). The pose
  model starts downloading when the page opens, not when the camera starts.

## Adding or replacing a bag model

1. Get a glTF/GLB model of the bag. Sketchfab "Download 3D model" → glTF works.
   Check the licence: CC BY needs a credit, which the panel shows.
2. Measure the model in its own units. In Blender (Z up, front = −Y), find:
   - the top of the bag body and the body's half width;
   - where the strap should attach (the corners of the top edge);
   - the top of the carry handle, if there is one;
   - which meshes or loose parts are the model's own long strap. The app draws
     its own strap, which follows the body, so the model's strap must go.
   - tiny details that only flicker at phone size, such as zip teeth. On a phone
     the bag is only 60–130 px wide. Remove them with `detail_piece`.
   Add an entry to `MODELS` in `tools/prepare_bag_glb.py`.
3. Build it:

   ```sh
   blender -b --factory-startup --python tools/prepare_bag_glb.py -- \
       ~/Downloads/model.glb public/bags/my-bag.glb --model my-bag --width 0.30 --drop-strap
   ```

   `--width` is the real width of the bag body in metres. The script prints the
   final size. Check two things:
   - Baked ambient occlusion: if the removed strap's shadow is baked into the
     body's ambient occlusion texture, list that material in `no_ao_materials`.
   - File size: keep the file under about 3 MB for phones. Textures are shrunk
     to 1024 px and saved as WebP.
4. Add the bag to `BAGS` in `src/tryon/bagRenderer.js`: `id`, `name`, `model`,
   `strapColor`, `strapWidth` (metres), `credit` when the licence needs one, and
   optionally `thumb`. `thumb` is a picture for the bag picker: a square PNG,
   ideally transparent. The two bundled ones are renders of the 3D models at
   192 px.

## Checking a change

- `npm test`: unit tests for placement, occlusion rules and shadows.
- `?debug=1` on the try-on page shows fps, detection time, mask state, whether
  the bag was drawn, the tracked joints, and the matte time (`matte X ms`). Use it to check on a phone.
- Test on a recorded video, frame by frame. A headless browser in real time
  only manages 1–2 detections a second, so it cannot show the real behaviour.
  Step through the video with the app's own modules at a fixed frame rate
  instead. Check three things: landscape and portrait (phones use the lite pose
  model), mirrored (selfie) view, and cuts or turns in the video.
  `tools/offline-render.mjs` does this; its header explains the arguments.
  Also try a head-and-chest crop: that is how a phone held at arm's length
  frames the shopper.
- Arm edge: `MATTE=1` makes `offline-render.mjs` save the arm alpha per frame;
  `tools/edge-metric.mjs` scores it against the reference masks in
  `tests/fixtures/arm-ref` (crop offset `--offx 656` for the portrait crop).
  `tools/check-layers.mjs` checks which arm parts were drawn in front.
  Run renders on an idle machine: under heavy load the pose results of a
  render differ from run to run (seen as a different body turn on the same
  video), so compare runs made under the same conditions.
