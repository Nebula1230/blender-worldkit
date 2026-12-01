// Reel text layer: OUT/overlay/o_####.png (transparent, one per timeline frame) from the spec's "overlay" section.
//   node overlay.mjs [--spec reel.json] [--at 2,8,15] [--range 0:300] [--jobs 4] [--out DIR] [--missing]
// Spec: --spec, else $REEL_SPEC ($REEL_OUT overrides its out_dir). Needs OUT/timeline.json (reelcut.py timeline); OUT/voice_lines.json for caption
// timing (else slot lengths); OUT/tracks/<seg>.json for ring components.
// Install once: cd post/overlay && npm install   (puppeteer-core + @fontsource/inter; Chrome is not downloaded)
// Chrome: $CHROME_PATH, $PUPPETEER_EXECUTABLE_PATH, spec tools.chrome, else google-chrome / chromium on the system.
// Fonts: theme.fonts [{family, weight, src | fontsource}], default Inter 400/600/800 from @fontsource/inter;
//        $REEL_FONTS is searched for fontsource-style files too.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

const KIT = path.dirname(new URL(import.meta.url).pathname);
const argv = process.argv.slice(2);
const opt = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
const specPath = path.resolve(opt('--spec', process.env.REEL_SPEC || '') || die('no spec: --spec reel.json or $REEL_SPEC'));
function die(m) { console.error('overlay: ' + m); process.exit(1); }

let puppeteer;
try { puppeteer = (await import('puppeteer-core')).default; }
catch (e) { die(`puppeteer-core not installed: cd ${KIT} && npm install`); }

const SPEC = JSON.parse(fs.readFileSync(specPath));
const SDIR = path.dirname(specPath);
const rel = (p) => (path.isAbsolute(p) ? p : path.resolve(SDIR, p.replace(/^~(?=\/)/, os.homedir())));
const OUT = process.env.REEL_OUT ? path.resolve(process.env.REEL_OUT) : rel(SPEC.out_dir || 'out_reel');
const OVL = SPEC.overlay || die('spec has no "overlay" section');
const TLP = path.join(OUT, 'timeline.json');
if (!fs.existsSync(TLP)) die(`${TLP} missing: run reelcut.py timeline first`);
const TL = JSON.parse(fs.readFileSync(TLP));
const VL = path.join(OUT, 'voice_lines.json');
const size = SPEC.size || [1080, 1920];
const outDir = path.resolve(opt('--out', path.join(OUT, 'overlay')));
fs.mkdirSync(outDir, { recursive: true });

// ---------------------------------------------------------------- frames to render
let frames;
if (argv.includes('--at')) frames = opt('--at').split(',').map((t) => Math.round(Number(t) * TL.fps));
else if (argv.includes('--range')) { const [a, b] = opt('--range').split(':').map(Number); frames = [...Array(b - a).keys()].map((k) => k + a); }
else frames = TL.frames.map((_, i) => i);
const fname = (f) => path.join(outDir, `o_${String(f + 1).padStart(4, '0')}.png`);
if (argv.includes('--missing')) frames = frames.filter((f) => !fs.existsSync(fname(f)));

// ---------------------------------------------------------------- fonts
const theme = OVL.theme || {};
const fontDirs = [process.env.REEL_FONTS, path.join(KIT, 'node_modules', '@fontsource')].filter(Boolean);
function fontsource(pkg, weight, style = 'normal') {
  const n = `${pkg}-latin-${weight}-${style}.woff2`;
  for (const d of fontDirs) for (const c of [path.join(d, pkg, 'files', n), path.join(d, n)]) if (fs.existsSync(c)) return c;
  die(`font ${n} not found (npm install @fontsource/${pkg} in ${KIT}, or put it in $REEL_FONTS)`);
}
const fontSpecs = theme.fonts || [400, 600, 800].map((w) => ({ family: 'Inter', weight: w, fontsource: 'inter' }));
const fonts = fontSpecs.map((f, i) => ({ ...f, file: f.src ? rel(f.src) : fontsource(f.fontsource, f.weight, f.style), url: `/font/${i}` }));

// ---------------------------------------------------------------- data for the page
const images = {};
for (const c of OVL.components || []) if (c.src) {
  const p = rel(c.src), ext = path.extname(p).toLowerCase();
  const mime = { '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp' }[ext];
  if (!mime) die(`inset image type ${ext} not supported (svg, png, jpg, webp)`);
  images[c.src] = `data:${mime};base64,${fs.readFileSync(p).toString('base64')}`;
}
const tracks = {};
for (const c of OVL.components || []) if (c.type === 'ring') for (const seg of Object.keys(c.windows || {})) {
  const p = path.join(OUT, 'tracks', `${seg}.json`);
  if (fs.existsSync(p)) tracks[seg] = JSON.parse(fs.readFileSync(p)); else console.warn(`overlay: no ${p} (ring hidden in ${seg})`);
}
const cfg = {
  size, theme, components: OVL.components || [], images, tracks, timeline: TL,
  voice_lines: fs.existsSync(VL) ? JSON.parse(fs.readFileSync(VL)) : null,
  fonts: fonts.map(({ family, weight, style, url }) => ({ family, weight, style, url })),
};
if (!cfg.voice_lines) console.warn('overlay: no voice_lines.json: captions timed on the voice slots');

// ---------------------------------------------------------------- chrome
function chrome() {
  const c = [process.env.CHROME_PATH, process.env.PUPPETEER_EXECUTABLE_PATH, SPEC.tools && SPEC.tools.chrome && rel(SPEC.tools.chrome),
    '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/snap/bin/chromium',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].filter(Boolean);
  for (const p of c) if (fs.existsSync(p)) return p;
  for (const n of ['google-chrome', 'chromium', 'chromium-browser']) {
    try { return execFileSync('which', [n]).toString().trim(); } catch (e) { /* next */ }
  }
  die('Chrome/Chromium not found: set $CHROME_PATH');
}

// ---------------------------------------------------------------- serve the page + fonts, screenshot each frame
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  let p = null, type = null;
  if (u === '/favicon.ico') { res.writeHead(204).end(); return; }
  if (u === '/' || u === '/overlay.html') { p = path.join(KIT, 'overlay.html'); type = 'text/html'; }
  else if (u.startsWith('/font/')) { const f = fonts[Number(u.slice(6))]; if (f) { p = f.file; type = 'font/' + path.extname(p).slice(1); } }
  if (!p || !fs.existsSync(p)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'Content-Type': type }); fs.createReadStream(p).pipe(res);
}).listen(0, '127.0.0.1');
await new Promise((r) => server.once('listening', r));
// one browser per job: headless Chrome stalls screenshots of background tabs, so pages never share a browser
const t0 = Date.now();
const jobs = Math.max(1, Math.min(Number(opt('--jobs', 1)), frames.length || 1));
const chunks = [...Array(jobs).keys()].map((j) => frames.filter((_, k) => k % jobs === j));
const exe = chrome();
let done = 0;
try {
  await Promise.all(chunks.map(async (part) => {
    const browser = await puppeteer.launch({ executablePath: exe, headless: true });
    try {
      const page = await browser.newPage();
      page.on('pageerror', (e) => console.error('PAGE ERROR:', e.message));
      page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.error('PAGE:', m.text()); });
      await page.setViewport({ width: size[0], height: size[1], deviceScaleFactor: 1 });
      await page.goto(`http://127.0.0.1:${server.address().port}/overlay.html`, { waitUntil: 'networkidle0' });
      await page.evaluate((c) => window.setup(c), cfg);
      for (const f of part) {
        await page.evaluate((i) => window.renderFrame(i), f);
        await page.screenshot({ path: fname(f), omitBackground: true });
        if (++done % 300 === 0) console.log(`overlay: ${done}/${frames.length} (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
      }
    } finally { await browser.close(); }
  }));
} finally { server.close(); }
console.log(`overlay: ${frames.length} frame(s) -> ${outDir} (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
