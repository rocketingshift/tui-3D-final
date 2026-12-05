# Handbag try-on

Try on 3D handbags with your webcam. MediaPipe Pose tracks your body in the browser, and three.js renders the bag as you move. The bag can hang from either shoulder, cross your body, or be carried by hand. The app matches the camera lighting, adds sway and shadows, and draws arms in front of the bag where they overlap. Camera frames and photos are processed on your device.

## Run locally

```sh
npm ci
npm run dev
npm test
npx vite build
```

Open the URL Vite prints. The app opens directly at the root, and `#/try-on` also works. Select **Start camera** and step back until your shoulders and hips are in view. You can switch cameras when more than one is available, mirror the preview, or download a PNG snapshot. Use a photo or the mannequin to preview a bag without a webcam.

Camera access requires HTTPS or localhost. For phone testing over Wi-Fi, place `key.pem` and `cert.pem` in `.certs/` and use the HTTPS network URL Vite prints. The build includes the MediaPipe WASM runtime in `dist/`. You can supply the pose models in `public/models/` under the names `pose_landmarker_full.task` and `pose_landmarker_lite.task`. The loader falls back to public CDNs for missing runtime or model files.

## URL options

Pass options in the page query or after `#/try-on?`. For example, `/?debug=1&arms=skin#/try-on`.

| Option | Effect |
| --- | --- |
| `debug=1` | Show live tracking and rendering diagnostics. |
| `arms=parts` or `arms=parts-resnet` | Use BodyPix arm segmentation. `parts=full`, `medium`, or `low` sets its internal resolution. |
| `arms=skin` | Use MediaPipe skin segmentation. |
| `matte=half` | Cap the arm matte grid at half resolution. |
| `bag=atom-tote`, `horsebit-1955`, or `none` | Select the bag model or hide the bag. |
| `carry=shoulder`, `crossbody`, or `hand` | Select the carry style. |
| `side=left` or `right` | Choose the side of the body that carries the bag. |
| `occlusion=0` | Turn off arm occlusion. |
| `source=mannequin` | Open the mannequin preview. |

See the implementation notes for bag placement, arm layering, recorded-video checks, and adding a GLB model. [Handbag try-on notes](docs/handbag-tryon.md)

## Credits and license

The app started from Kazi Rezwan Rashid’s MIT-licensed clothing-store demo. [Original repository](https://github.com/kazirezwan/clothing-site-virtual-try-on) · [MIT license](LICENSE)

The **Structured tote** is adapted from **ATOM Shopping Handbag** by Muntasir-Tusher. [Original model](https://sketchfab.com/3d-models/atom-shopping-handbag-4bedaea868b84e33a8b6b7ddecfbb51d) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
