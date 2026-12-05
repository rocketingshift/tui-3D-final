import { defineConfig } from 'vite';
import { readFileSync, cpSync, existsSync, mkdirSync, writeFileSync, appendFileSync } from 'node:fs';
import { resolve } from 'node:path';

const tasksPkg = JSON.parse(
  readFileSync(resolve(__dirname, 'node_modules/@mediapipe/tasks-vision/package.json'), 'utf8'),
);

// Copy the MediaPipe WASM runtime into the build so the try-on does not
// depend on a third-party CDN in production.
function copyMediapipeWasm() {
  return {
    name: 'copy-mediapipe-wasm',
    apply: 'build',
    closeBundle() {
      const src = resolve(__dirname, 'node_modules/@mediapipe/tasks-vision/wasm');
      const dest = resolve(__dirname, 'dist/mediapipe/wasm');
      if (!existsSync(src)) return;
      mkdirSync(dest, { recursive: true });
      cpSync(src, dest, { recursive: true });
    },
  };
}

// Dev only, ?debug=1&watch=1: the page posts a picture of the stage and the
// hand tracker's state a few times a second; written to .watch/ so a live
// test can be followed from the dev machine (frames/<run>-<n>.jpg, state.jsonl).
function debugWatch() {
  return {
    name: 'debug-watch',
    apply: 'serve',
    configureServer(server) {
      const dir = resolve(__dirname, '.watch');
      const body = (req, done) => {
        const chunks = [];
        req.on('data', (c) => chunks.push(c));
        req.on('end', () => done(Buffer.concat(chunks)));
      };
      // the pictures: raw JPEG, named by the page
      server.middlewares.use('/__watch/frame', (req, res) => {
        if (req.method !== 'POST') return res.end();
        const name = new URL(req.url, 'http://x').searchParams.get('name') || '';
        body(req, (buf) => {
          if (/^[a-z0-9]+-\d+\.jpg$/.test(name)) {
            mkdirSync(resolve(dir, 'frames'), { recursive: true });
            writeFileSync(resolve(dir, 'frames', name), buf);
          }
          res.end('ok');
        });
      });
      // the state, one JSON line each
      server.middlewares.use('/__watch', (req, res) => {
        if (req.method !== 'POST') return res.end();
        body(req, (buf) => {
          try {
            mkdirSync(dir, { recursive: true });
            appendFileSync(resolve(dir, 'state.jsonl'), JSON.stringify(JSON.parse(buf.toString('utf8'))) + '\n');
          } catch (e) {
            server.config.logger.warn(`watch: ${e.message}`);
          }
          res.end('ok');
        });
      });
    },
  };
}

// Optional HTTPS for testing on a phone over Wi-Fi (the camera needs a
// secure page). Put a self-signed key.pem / cert.pem in .certs/ to enable.
const certDir = resolve(__dirname, '.certs');
const https = existsSync(resolve(certDir, 'key.pem'))
  ? { key: readFileSync(resolve(certDir, 'key.pem')), cert: readFileSync(resolve(certDir, 'cert.pem')) }
  : undefined;

export default defineConfig({
  base: './',
  server: { host: true, https },
  define: {
    __TASKS_VERSION__: JSON.stringify(tasksPkg.version),
  },
  plugins: [copyMediapipeWasm(), debugWatch()],
  build: {
    target: 'es2020',
    chunkSizeWarningLimit: 1200,
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.js'],
  },
});
