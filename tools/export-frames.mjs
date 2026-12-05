// Dev tool (not shipped). Dumps chosen video frames (full resolution PNG) and the
// MediaPipe pose landmarks (image + world) for each, for building reference masks.
// Needs the dev server (npx vite) and playwright-core, like offline-render.mjs.
// Usage: node tools/export-frames.mjs <video.mp4> <outDir> <t1,t2,...>
// Writes <outDir>/f_<t>.png and <outDir>/lm_<t>.json ({ t, width, height, image: [...33], world: [...33] }).
import { chromium } from 'playwright-core';
import fs from 'node:fs';
const [video, outDir, times] = process.argv.slice(2);
if (!video || !outDir || !times) {
  console.error('usage: node tools/export-frames.mjs <video.mp4> <outDir> <t1,t2,...>');
  process.exit(2);
}
fs.mkdirSync(outDir, { recursive: true });
const ts = times.split(',').map(Number);
const browser = await chromium.launch({ executablePath: '/usr/bin/google-chrome', args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-certificate-errors'] });
const page = await browser.newPage({ ignoreHTTPSErrors: true });
page.on('pageerror', (e) => console.error('pageerror', e.message));
await page.route('**/__test.mp4', (r) => r.fulfill({ path: video, contentType: 'video/mp4' }));
await page.goto('https://localhost:5173/#/', { waitUntil: 'networkidle' });
await page.exposeFunction('saveFile', (name, data, b64) => fs.writeFileSync(`${outDir}/${name}`, b64 ? Buffer.from(data.split(',')[1], 'base64') : data));
await page.evaluate(async (ts) => {
  const { loadPoseLandmarker } = await import('/src/tryon/pose.js');
  const lmk = await loadPoseLandmarker();
  const v = document.createElement('video');
  const blob = await (await fetch('/__test.mp4')).blob();
  v.muted = true;
  v.src = URL.createObjectURL(blob);
  await new Promise((r) => v.addEventListener('loadeddata', r, { once: true }));
  const W = v.videoWidth, H = v.videoHeight;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const g = c.getContext('2d');
  // Run the tracker on a short lead-in before each time, so it is in tracking mode like the app.
  for (const t of ts) {
    for (const dt of [-0.4, -0.3, -0.2, -0.1, 0]) {
      v.currentTime = Math.max(0, t + dt);
      await new Promise((r) => v.addEventListener('seeked', r, { once: true }));
      const res = lmk.detectForVideo(v, Math.round(1000 + (t + dt) * 1000 + t * 100000));
      if (dt === 0) {
        g.drawImage(v, 0, 0, W, H);
        const tag = String(+t.toFixed(2)); // 10.3 -> "10.3", 10.26 -> "10.26"
        await window.saveFile(`f_${tag}.png`, c.toDataURL('image/png'), true);
        await window.saveFile(`lm_${tag}.json`, JSON.stringify({ t, width: W, height: H, image: res.landmarks?.[0] || null, world: res.worldLandmarks?.[0] || null }), false);
      }
      res.close();
    }
  }
}, ts);
await browser.close();
