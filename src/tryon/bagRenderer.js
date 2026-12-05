// Renders a 3D bag (glTF) hanging on the body, into its own WebGL canvas.
//
// The try-on page draws that canvas over the video. The bag is posed with
// bagPose() and swings with a small pendulum; the strap is a flat leather
// ribbon rebuilt every frame for shoulder and crossbody carry.
//
// Three.js is loaded lazily, only when a bag is first shown.

import { bagPose, mirrorPose, Pendulum, PoseSmoother, ScaleTracker, handOutOfView } from './bagPose.js';
import { HandCarryTracker } from './handCarry.js';
import { rotate, mirrorQuat } from './handTracking.js';
import { OneEuro } from './rig.js';
import { bagDrawBox } from './bagComposite.js';

export const BAGS = [
  {
    id: 'atom-tote',
    name: 'Structured tote',
    model: 'bags/atom-tote.glb', // built with tools/prepare_bag_glb.py
    thumb: 'bags/atom-tote-thumb.png', // rendered from the model (picker)
    strapColor: 0xe6d6bf, // cream leather, as the bag body
    strapWidth: 0.025,
    credit: {
      text: '"ATOM Shopping Handbag" by Muntasir-Tusher, CC BY 4.0',
      url: 'https://sketchfab.com/3d-models/atom-shopping-handbag-4bedaea868b84e33a8b6b7ddecfbb51d',
    },
  },
  {
    id: 'refolks-tote',
    name: 'Refolks tote',
    model: 'bags/refolks-tote.glb', // tools/prepare_bag_glb.py --model refolks --width 0.4216
    thumb: 'bags/refolks-tote-thumb.png',
    strapColor: 0x50271c, // espresso leather of its handles
    strapWidth: 0.025,
  },
  {
    id: 'refolks-ct',
    name: 'Refolks CT tote',
    model: 'bags/refolks-ct.glb', // tools/prepare_bag_glb.py --model refolks-ct --width 0.3854
    thumb: 'bags/refolks-ct-thumb.png',
    strapColor: 0x462d26, // its espresso grained leather
    strapWidth: 0.02, // fits its side D rings (2.6 cm)
  },
  {
    id: 'horsebit-1955',
    name: 'Horsebit 1955 (simple test model)', // box with the product photo; to be replaced by a real 3D model
    model: 'bags/horsebit-1955.glb',
    thumb: 'bags/horsebit-1955-thumb.png',
    strapColor: 0x5b2f18,
    strapWidth: 0.02, // metres
  },
];

export const getBag = (id) => BAGS.find((b) => b.id === id) || null;

const STRAP_SAMPLES = 24;
const STRAP_ROUND = 0.55; // sideways tilt of the strap's edge normals (0 = flat)

let probe = null;
/**
 * Average colour (0..1) of the light around the person, so the bag can be lit
 * like the room. Samples a box wider than the torso (clothes alone would bias
 * it) at 8x8 px.
 * @param source  video / image / canvas being shown
 * @param rig     body rig in frame pixels
 * @param frameWidth  width of the frame the rig is measured in
 */
export function measureLight(source, rig, frameWidth) {
  if (!probe) probe = document.createElement('canvas');
  probe.width = probe.height = 8;
  const g = probe.getContext('2d', { willReadFrequently: true });
  const xs = [rig.L.s.x, rig.R.s.x, rig.L.h.x, rig.R.h.x];
  const x0 = Math.min(...xs);
  const w = Math.max(8, Math.max(...xs) - x0);
  const y0 = Math.min(rig.sMid.y, rig.hMid.y);
  const h = Math.max(8, Math.abs(rig.hMid.y - rig.sMid.y));
  // The rig is in frame pixels; the source may be larger (a scaled-down photo).
  const k = (source.videoWidth || source.naturalWidth || source.width || frameWidth) / frameWidth;
  g.clearRect(0, 0, 8, 8);
  g.drawImage(source, (x0 - w * 0.5) * k, (y0 - h * 0.3) * k, w * 2 * k, h * 1.6 * k, 0, 0, 8, 8);
  const d = g.getImageData(0, 0, 8, 8).data;
  let r = 0, gg = 0, b = 0, n = 0;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] < 128) continue; // outside the source image
    r += d[i];
    gg += d[i + 1];
    b += d[i + 2];
    n++;
  }
  return n ? { r: r / n / 255, g: gg / n / 255, b: b / n / 255 } : null;
}

// Face points (MediaPipe Pose): outer eye corners and mouth corners.
const FACE = { eyeA: 3, eyeB: 6, mouthA: 9, mouthB: 10 };
let cheekProbe = null;

/**
 * Which side the light comes from, read off the two cheeks: they are the same
 * skin, so a brightness difference between them is the light. Returns
 * log(brightness of the image-left cheek / image-right cheek), positive when
 * the light comes from the image's left; null when the face is not clearly
 * visible (turned away, too small, out of the picture).
 * @param landmarks normalised (0..1) pose landmarks
 */
export function measureLightSide(source, landmarks, frame) {
  if (!landmarks) return null;
  const P = (k) => landmarks[k] && { x: landmarks[k].x * frame.width, y: landmarks[k].y * frame.height, v: landmarks[k].visibility ?? 1 };
  const pts = [FACE.eyeA, FACE.eyeB, FACE.mouthA, FACE.mouthB].map(P);
  if (pts.some((p) => !p || p.v < 0.8)) return null;
  const [ea, eb, ma, mb] = pts;
  const eyeD = Math.hypot(ea.x - eb.x, ea.y - eb.y);
  if (eyeD < 16) return null; // face too small to sample
  const k = (source.videoWidth || source.naturalWidth || source.width || frame.width) / frame.width;
  if (!cheekProbe) cheekProbe = document.createElement('canvas');
  cheekProbe.width = cheekProbe.height = 4;
  const g = cheekProbe.getContext('2d', { willReadFrequently: true });
  const r = eyeD * 0.15;
  const cheek = (e, m) => {
    const x = (e.x + m.x) / 2;
    const y = (e.y + m.y) / 2;
    g.clearRect(0, 0, 4, 4);
    g.drawImage(source, (x - r) * k, (y - r) * k, 2 * r * k, 2 * r * k, 0, 0, 4, 4);
    const d = g.getImageData(0, 0, 4, 4).data;
    let l = 0;
    for (let i = 0; i < d.length; i += 4) l += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    return l / 16 + 1;
  };
  const a = cheek(ea, ma);
  const b = cheek(eb, mb);
  return ea.x < eb.x ? Math.log(a / b) : Math.log(b / a);
}

/**
 * Sideways position of the key light (-1 = from the image's left) for a
 * measured cheek ratio. ~0.3 (a third brighter on the left) gives the default
 * studio-like light from the upper left. `mirror`: the picture is shown
 * mirrored, so the light comes from the other side of what is drawn.
 */
export function keyLightX(side, mirror = false) {
  const x = Math.max(-1, Math.min(1, -side * 2.7));
  return mirror ? -x : x;
}

export class BagRenderer {
  constructor() {
    this.three = null;
    this.bag = null; // catalogue entry currently loaded
    this.model = null;
    this.anchors = [];
    this.loading = null;
    this.failed = false;
    this.pendulum = new Pendulum();
    this.smoother = new PoseSmoother(OneEuro, { prefiltered: true }); // callers pass LandmarkSmoother output
    this.scaleTracker = new ScaleTracker();
    this.handTracker = new HandCarryTracker();
    this.strapLayer = null; // 2D canvas with only the strap, for arm occlusion
    // Lighting: room reflections (env), one soft key light from above-front,
    // and the exposure range used when matching the camera's brightness.
    this.renderScale = 0.7;
    this.boxOnly = true; // draw only the bag's box when known (bagDrawBox); false: whole frame (comparisons)
    this.grain = 0.02; // strength of the camera-like grain (0 = off); 0.05 looked sandy
    this.light = { env: 0.35, key: 2.2, exposure: 1, exposureMax: 1.0, keyDir: [-0.8, 1, 0.6] };
    this.lightSide = 0.3; // smoothed cheek ratio (see measureLightSide); 0.3 = keyDir's default side
    this.cache = new Map();
  }

  /** Load three.js (once) and the bag model. Resolves when ready to render. */
  load(bagId) {
    const bag = getBag(bagId);
    if (!bag) return Promise.resolve(false);
    if (this.bag?.id === bag.id && this.model) return Promise.resolve(true);
    if (this.loading?.id === bag.id) return this.loading.promise;
    const promise = (async () => {
      try {
        if (!this.three) await this.initThree();
        let gltf = this.cache.get(bag.id);
        if (!gltf) {
          const url = new URL(bag.model, document.baseURI).href;
          gltf = await this.three.loader.loadAsync(url);
          this.cache.set(bag.id, gltf);
        }
        this.three.key.position.set(...this.light.keyDir);
        if (this.model) this.three.scene.remove(this.model);
        this.model = gltf.scene;
        this.three.scene.add(this.model);
        this.anchors = ['StrapAnchor_L', 'StrapAnchor_R'].map((n) => this.model.getObjectByName(n)).filter(Boolean);
        // Bags with a top handle are held by it in hand carry (no strap drawn).
        this.handleHeight = this.model.getObjectByName('HandleTop')?.position.y ?? 0;
        // How far the bag body hangs below its origin (metres), for "is the bag in the picture?".
        // (Measured untransformed: a cached model keeps the last frame's pose.)
        const m = this.model;
        const saved = [m.position.clone(), m.quaternion.clone(), m.scale.clone()];
        m.position.set(0, 0, 0);
        m.quaternion.identity();
        m.scale.setScalar(1);
        m.updateMatrixWorld(true);
        const box = new this.three.THREE.Box3().setFromObject(m);
        [m.position, m.quaternion, m.scale].forEach((v, i) => v.copy(saved[i]));
        m.updateMatrixWorld(true);
        this.bodyDrop = Number.isFinite(box.min.y) && box.min.y < 0 ? -box.min.y : 0.25;
        this.three.strapMat.color.set(bag.strapColor);
        this.bag = bag;
        this.pendulum.reset();
        this.smoother.reset();
        this.handTracker.reset();
        this.failed = false;
        return true;
      } catch (err) {
        console.warn('Bag model failed to load', err);
        this.failed = true;
        return false;
      } finally {
        this.loading = null;
      }
    })();
    this.loading = { id: bag.id, promise };
    return promise;
  }

  async initThree() {
    const THREE = await import('three');
    const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
    const { RoomEnvironment } = await import('three/addons/environments/RoomEnvironment.js');

    const canvas = document.createElement('canvas');
    // No preserveDrawingBuffer (slow on phone GPUs): every frame is copied out
    // right after rendering, in the same task, while the buffer is still valid.
    // high-performance: on a laptop with two GPUs, ask for the discrete one (a hint the browser may ignore).
    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.NeutralToneMapping; // keeps product colours close to the photo
    renderer.outputColorSpace = THREE.SRGBColorSpace;

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.9;
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(0.4, 1, 1); // from above and in front, like room lighting
    scene.add(key);

    // Orthographic camera in image pixels: x right, y up (= -image y).
    const camera = new THREE.OrthographicCamera(0, 1, 0, -1, 1, 20000);
    camera.position.set(0, 0, 10000);

    const strapMat = new THREE.MeshStandardMaterial({ color: 0x5b2f18, roughness: 0.6, metalness: 0, side: THREE.DoubleSide });
    const straps = [0, 1].map(() => {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(STRAP_SAMPLES * 2 * 3), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(STRAP_SAMPLES * 2 * 3), 3));
      const idx = [];
      for (let i = 0; i < STRAP_SAMPLES - 1; i++) {
        const a = i * 2;
        idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
      geo.setIndex(idx);
      const mesh = new THREE.Mesh(geo, strapMat);
      mesh.frustumCulled = false;
      scene.add(mesh);
      return mesh;
    });

    this.three = { THREE, renderer, scene, camera, key, loader: new GLTFLoader(), strapMat, straps, size: { w: 0, h: 0 } };
  }

  /**
   * Light the bag like the scene: overall brightness follows the measured
   * average colour of the area around the body (gently, within limits), and
   * the light takes a little of its tint.
   * @param c  { r, g, b } in 0..1, or null to reset
   */
  /**
   * @param c     average scene colour (measureLight)
   * @param side  cheek ratio (measureLightSide) or null: keep the last estimate
   * @param mirror the picture is shown mirrored
   */
  matchLighting(c, side = null, mirror = false, instant = false) {
    if (!this.three) return;
    const { renderer, key, scene } = this.three;
    // Light direction changes slowly (a window, a lamp): heavy smoothing, and
    // a single odd reading (hair over a cheek) is clamped. A still photo
    // (instant) takes its reading straight away.
    if (side != null && Number.isFinite(side)) {
      const s = Math.max(-0.6, Math.min(0.6, side));
      this.lightSide = instant ? s : this.lightSide + (s - this.lightSide) * 0.15;
    }
    key.position.set(keyLightX(this.lightSide, mirror), this.light.keyDir[1], this.light.keyDir[2]);
    if (!c) {
      renderer.toneMappingExposure = 1;
      key.color.setRGB(1, 1, 1);
      return;
    }
    const L = this.light;
    const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    // A typical indoor frame averages ~0.45; darker rooms dim the bag, but never
    // fully, and a bright studio backdrop does not wash it out.
    const target = Math.min(L.exposureMax, Math.max(0.55, Math.pow(lum / 0.45, 0.6))) * L.exposure;
    renderer.toneMappingExposure += (target - renderer.toneMappingExposure) * 0.3;
    const m = Math.max(c.r, c.g, c.b, 1e-3);
    const mix = 0.35; // keep most of the product's true colour
    key.color.setRGB(1 - mix + (mix * c.r) / m, 1 - mix + (mix * c.g) / m, 1 - mix + (mix * c.b) / m);
    key.intensity = L.key;
    scene.environmentIntensity = L.env;
  }

  /**
   * Draw the bag for one frame. Returns the WebGL canvas (same size as the
   * frame) or null if there is nothing to draw yet.
   *
   * @param t  time in seconds for a live video (enables sway), or null for a still image
   */
  /** True when the browser dropped the 3D context (phones do under memory pressure); three.js restores it when it can. */
  get contextLost() {
    return !!this.three?.renderer.getContext().isContextLost?.();
  }

  /** The bag's pose for this frame, before smoothing and sway. */
  measurePose({ rig, landmarks, carry, frame, scale = 1, handMargin = 0.01, side = 'right', body = null,
    handRig = rig, worldLandmarks = null, handPoints = null, handOnly = false, t = null }) {
    if (!rig && !(carry === 'hand' && handPoints)) return null;
    // Live video: a steady body scale while the hips flicker in and out (ScaleTracker).
    const ppm = t != null && rig ? this.scaleTracker.update(rig, t) : undefined;
    return bagPose(rig, landmarks, carry, frame, { scale, handleHeight: this.handleHeight, handMargin, side, body, ppm,
      handRig, worldLandmarks, hand: handPoints, handOnly });
  }

  render({ rig, landmarks, carry, side = 'right', body = null, frame, mirror = false, t = null, scale = 1,
    strapLayer = true, handRig = rig, worldLandmarks = null, handPoints = null, handOnly = false, sampleTime = t }) {
    if (!this.model || !this.three) return null;
    this.strapLayer = null;
    this.screenBox = null;
    const hand = carry === 'hand';
    if ((!hand || t == null) && this.handTracker.side != null) this.handTracker.reset();
    // Hand carry near the frame edge: hide the bag at 1% from the edge, but
    // show it again only once the hand is 2.5% inside (no flicker at the edge).
    const handMargin = t != null && this.handTracker.side === side && this.handHidden ? 0.025 : 0.01;
    this.handHidden = hand && !handPoints && !!handRig && handOutOfView(handRig, frame, handMargin, side);
    let pose = this.measurePose({ rig, landmarks, carry, frame, scale, handMargin, side, body, t, handRig, worldLandmarks, handPoints, handOnly });
    // handOnly: the hand tracker (bagHand.js) already bridges misses and lets
    // go when the hand is gone or turns out to be the other one: no second
    // hold here (the bag stayed 0.4 s longer over the wrong hand).
    if (hand && t != null) pose = handOnly && !pose ? (this.handTracker.reset(), null) : this.handTracker.update(pose, side, t, sampleTime);
    if (!pose) {
      this.lastPose = null;
      return null;
    }
    const { THREE, renderer, scene, camera, straps, size } = this.three;

    // Live video: steady the bag itself (position, size, turn), then let it sway.
    let angle = 0;
    if (t != null) {
      pose = this.smoother.smooth(pose, t);
      if (this.smoother.jumped) this.pendulum.reset();
      if (!hand) angle = this.pendulum.step(pose.pivot.x / pose.ppmBody, t) * pose.swing;
    } else {
      this.smoother.reset();
      this.pendulum.reset();
      this.scaleTracker.reset();
    }
    // Hand model: the bag is fixed in the fist with the hand's full 3D turn.
    // The handle top stays in the fist; the bag's top-centre origin follows.
    if (hand && pose.quat) {
      const up = rotate(pose.quat, [0, 1, 0]); // three.js axes (y up)
      const h = pose.handleHeight * pose.ppm;
      const bagTop = { x: pose.pivot.x - up[0] * h, y: pose.pivot.y + up[1] * h };
      const dl = Math.hypot(up[0], up[1]);
      // Bag body direction in the picture, for the finger cut-out (armOcclusion gripClip).
      const down = dl > 1e-6 ? { x: -up[0] / dl, y: up[1] / dl } : { x: 0, y: 1 };
      pose = { ...pose, bagTop, down };
      this.lastPose = pose;
      if (mirror) pose = { ...mirrorPose(pose, frame.width), quat: mirrorQuat(pose.quat) };
    } else {
      // Rotate about the pivot so the handle stays in the palm during wrist tilt.
      const o = hand ? { x: 0, y: pose.handleHeight * pose.ppm }
        : { x: pose.bagTop.x - pose.pivot.x, y: pose.bagTop.y - pose.pivot.y };
      const tilt = hand ? pose.roll : angle;
      const c = Math.cos(tilt);
      const s = Math.sin(tilt);
      const tilted = { ...pose, quat: null, bagTop: { x: pose.pivot.x + o.x * c + o.y * s, y: pose.pivot.y - o.x * s + o.y * c } };
      this.lastPose = hand ? tilted : pose;
      pose = tilted;
      if (mirror) {
        pose = mirrorPose(pose, frame.width);
        angle = -angle;
      }
    }

    // The bag is rendered a little below the frame's resolution and scaled up:
    // a camera image is never pin-sharp, and a crisper bag looks pasted on.
    // (Also fewer pixels to shade on a phone.)
    const rs = this.renderScale;
    if (size.w !== frame.width || size.h !== frame.height || size.rs !== rs) {
      renderer.setSize(Math.round(frame.width * rs), Math.round(frame.height * rs), false);
      size.rs = rs;
      camera.left = 0;
      camera.right = frame.width;
      camera.top = 0;
      camera.bottom = -frame.height;
      camera.updateProjectionMatrix();
      size.w = frame.width;
      size.h = frame.height;
    }

    // Place the bag: origin is its top centre; units are metres -> pixels.
    const m = this.model;
    m.position.set(pose.bagTop.x, -pose.bagTop.y, 0);
    m.scale.setScalar(pose.ppm);
    if (pose.quat) m.quaternion.set(...pose.quat); // hand model: rigid in the fist
    else m.rotation.set(0, pose.yaw, angle + (pose.roll || 0), 'ZYX'); // sway + rest tilt, in the image plane
    m.updateMatrixWorld(true);
    // Hand carry (no strap): the bag's screen box from its 3D box, so the arm
    // cut-out need not read the rendered bag back from the GPU to find it
    // (that read waited on the GPU: ~6 ms a frame once the models ran in a worker).
    const Box3 = this.three.THREE?.Box3;
    if (hand && Box3) {
      const b = (this.box3 ||= new Box3()).setFromObject(m);
      this.screenBox = { x: b.min.x, y: -b.max.y, w: b.max.x - b.min.x, h: b.max.y - b.min.y };
    } else this.screenBox = null;

    // Straps: the anchor nearer the body centre takes the "inner" route.
    const hasStrap = !hand && !!pose.strap && this.anchors.length === 2;
    if (hasStrap) {
      const ends = this.anchors.map((a) => a.getWorldPosition(new THREE.Vector3()));
      const centre = pose.centreX;
      const [inner, outer] = Math.abs(ends[0].x - centre) < Math.abs(ends[1].x - centre) ? [ends[0], ends[1]] : [ends[1], ends[0]];
      const width = (this.bag.strapWidth || 0.02) * pose.ppm;
      this.updateStrap(straps[0], inner, pose.strap.inner, width);
      this.updateStrap(straps[1], outer, pose.strap.outer, width);
    }
    straps.forEach((st) => (st.visible = hasStrap));

    // Strap on its own first (arm occlusion treats it differently from the
    // bag body), then the whole bag.
    // (skipped when nothing can cover the strap: saves a render pass)
    if (hasStrap && strapLayer) {
      m.visible = false;
      renderer.render(scene, camera);
      if (!this.strapCanvas) this.strapCanvas = document.createElement('canvas');
      const sc = this.strapCanvas;
      if (sc.width !== frame.width || sc.height !== frame.height) {
        sc.width = frame.width;
        sc.height = frame.height;
      }
      const g = sc.getContext('2d');
      g.clearRect(0, 0, sc.width, sc.height);
      g.drawImage(renderer.domElement, 0, 0, sc.width, sc.height);
      this.strapLayer = sc;
      m.visible = true;
    }
    renderer.render(scene, camera);
    if (rs === 1) return renderer.domElement;
    if (!this.outCanvas) this.outCanvas = document.createElement('canvas');
    const oc = this.outCanvas;
    if (oc.width !== frame.width || oc.height !== frame.height) {
      oc.width = frame.width;
      oc.height = frame.height;
    }
    const og = oc.getContext('2d');
    og.clearRect(0, 0, oc.width, oc.height);
    og.imageSmoothingQuality = 'high';
    // Hand carry: only the bag's box (bagDrawBox), the rest is empty.
    const b = (this.boxOnly && bagDrawBox(this.screenBox, null, frame)) || { x: 0, y: 0, w: oc.width, h: oc.height };
    if (b.w > 0 && b.h > 0) {
      const k = renderer.domElement.width / oc.width;
      og.drawImage(renderer.domElement, b.x * k, b.y * k, b.w * k, b.h * k, b.x, b.y, b.w, b.h);
      if (this.grain > 0) this.addGrain(og, oc, frame, b);
    }
    return oc;
  }

  /** Faint, moving camera-like grain on the bag only (a spotless bag looks rendered). */
  addGrain(g, c, frame, box = { x: 0, y: 0, w: c.width, h: c.height }) {
    if (!this.grainTile) {
      const tile = document.createElement('canvas');
      tile.width = tile.height = 128;
      const tg = tile.getContext('2d');
      const img = tg.createImageData(128, 128);
      for (let i = 0; i < img.data.length; i += 4) {
        const v = Math.random() * 255;
        img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
        img.data[i + 3] = 255;
      }
      tg.putImageData(img, 0, 0);
      this.grainTile = tile;
    }
    // Grain size follows the frame (≈1 px at 720p), position changes every frame.
    const k = Math.max(1, frame.width / 1280);
    g.save();
    g.beginPath();
    g.rect(box.x, box.y, box.w, box.h); // only where the bag can be
    g.clip();
    g.globalCompositeOperation = 'source-atop';
    g.globalAlpha = this.grain;
    g.translate(-Math.random() * 128 * k, -Math.random() * 128 * k);
    g.scale(k, k);
    g.fillStyle = g.createPattern(this.grainTile, 'repeat');
    g.fillRect(0, 0, c.width / k + 128, c.height / k + 128);
    g.restore();
  }

  /** Rebuild a strap ribbon from the bag anchor through image-space points. */
  updateStrap(mesh, start, pts, width) {
    const { THREE } = this.three;
    const path = [start.clone(), ...pts.map((p) => new THREE.Vector3(p.x, -p.y, start.z))];
    if (path.length === 2) {
      // A taut strap with a touch of sag in the middle.
      const mid = path[0].clone().lerp(path[1], 0.5);
      mid.y -= path[0].distanceTo(path[1]) * 0.02;
      path.splice(1, 0, mid);
    }
    const curve = new THREE.CatmullRomCurve3(path);
    const pos = mesh.geometry.attributes.position;
    const nor = mesh.geometry.attributes.normal;
    for (let i = 0; i < STRAP_SAMPLES; i++) {
      const u = i / (STRAP_SAMPLES - 1);
      const p = curve.getPoint(u);
      const tan = curve.getTangent(u);
      // Ribbon lies flat toward the camera: offset sideways in the image plane.
      let nx = -tan.y;
      let ny = tan.x;
      const l = Math.hypot(nx, ny) || 1;
      nx /= l;
      ny /= l;
      pos.setXYZ(i * 2, p.x + nx * (width / 2), p.y + ny * (width / 2), p.z + 1);
      pos.setXYZ(i * 2 + 1, p.x - nx * (width / 2), p.y - ny * (width / 2), p.z + 1);
      // Normals tilt toward each edge, so the light rolls across the strap
      // like a slightly rounded leather band instead of a flat ribbon.
      const k = STRAP_ROUND;
      const nz = Math.sqrt(1 - k * k);
      nor.setXYZ(i * 2, nx * k, ny * k, nz);
      nor.setXYZ(i * 2 + 1, -nx * k, -ny * k, nz);
    }
    pos.needsUpdate = true;
    nor.needsUpdate = true;
  }

  dispose() {
    this.three?.renderer.dispose();
    this.three = null;
    this.model = null;
  }
}
