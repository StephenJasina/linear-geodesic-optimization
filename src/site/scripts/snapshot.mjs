#!/usr/bin/env node
// Take screenshots of the viewer in headless Chromium, to check changes to the
// site without opening a browser.
//
// Loads each animation file into its own tab (by simulating a drop, as a user
// would), applies the given control settings, and saves one PNG per tab and
// slider position. Console messages and page errors are written to log.txt.
// Exits with status 1 if the page threw an error or failed to read a file.
//
// Usage (from src/site):
//   node scripts/snapshot.mjs [options] <animation.json>...
//
// Options:
//   --out DIR        output directory (default ../../outputs/site_snapshots/<timestamp>)
//   --frames LIST    comma-separated slider positions as fractions of its range
//                    (default 0); "all" for every keyframe of the first file
//   --set ID=VALUE   set a GUI control by element ID before the screenshots,
//                    e.g. --set show-geodesics=true --set range-magnetize=0.5
//                    (checkboxes take true/false). Repeatable; applied to every tab.
//   --size WxH       viewport size (default 1600x1000)
//   --hide-gui       hide the GUI (as the H key does)
//   --eval JS        run JavaScript in the page after the settings are applied
//   --wait MS        extra wait before each screenshot (default 0; use it with
//                    show-map=true so map tiles can load)
//   --url URL        use an already running dev server instead of starting one
//   --chromium PATH  browser executable (default $CHROMIUM_PATH or /usr/bin/chromium)
//   --headed         show the browser window (needs a display)

import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const siteDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const { values: opts, positionals: files } = parseArgs({
	allowPositionals: true,
	options: {
		out: { type: 'string' },
		frames: { type: 'string', default: '0' },
		set: { type: 'string', multiple: true, default: [] },
		size: { type: 'string', default: '1600x1000' },
		'hide-gui': { type: 'boolean', default: false },
		eval: { type: 'string' },
		wait: { type: 'string', default: '0' },
		url: { type: 'string' },
		chromium: { type: 'string', default: process.env.CHROMIUM_PATH || '/usr/bin/chromium' },
		headed: { type: 'boolean', default: false },
		help: { type: 'boolean', short: 'h', default: false },
	},
});

if (opts.help) {
	const source = fs.readFileSync(fileURLToPath(import.meta.url), 'utf8');
	console.log(source.split('\n').slice(1).filter(l => l.startsWith('//')).map(l => l.slice(3)).join('\n'));
	process.exit(0);
}

const [width, height] = opts.size.split('x').map(Number);
const settings = opts.set.map(s => {
	const i = s.indexOf('=');
	if (i < 0) throw new Error(`--set expects ID=VALUE, got "${s}"`);
	return [s.slice(0, i), s.slice(i + 1)];
});
for (const file of files) {
	if (!fs.existsSync(file)) throw new Error(`No such file: ${file}`);
}

const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const outDir = path.resolve(opts.out ?? path.join(siteDir, '..', '..', 'outputs', 'site_snapshots', stamp));
fs.mkdirSync(outDir, { recursive: true });

const log = [];
let failed = false;
function record(kind, text) {
	log.push(`[${kind}] ${text}`);
	if (kind === 'pageerror' || (kind === 'error' && /Failed to read JSON/.test(text))) {
		failed = true;
	}
}

let server = null;
let url = opts.url;
if (!url) {
	server = await createServer({
		root: siteDir,
		logLevel: 'warn',
		server: { port: 5199, strictPort: false, open: false },
	});
	await server.listen();
	url = server.resolvedUrls.local[0];
}

const browser = await chromium.launch({
	executablePath: opts.chromium,
	headless: !opts.headed,
	// Software WebGL (SwiftShader), since there is no GPU
	args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});

try {
	const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
	page.on('console', msg => record(msg.type(), msg.text()));
	page.on('pageerror', err => record('pageerror', err.stack || String(err)));

	// Serve the animation files to the page under a fake path, so large files
	// don't have to go through page.evaluate
	await page.route('**/__snapshot__/*', route => {
		const index = Number(route.request().url().split('/').pop());
		route.fulfill({ path: path.resolve(files[index]), contentType: 'application/json' });
	});

	// The page's Google Fonts stylesheet can hold up the load event offline,
	// so only wait for the DOM and the first tab
	await page.goto(url, { waitUntil: 'domcontentloaded' });
	await page.waitForSelector('#button-tab-0');

	const webgl = await page.evaluate(() => {
		const gl = document.querySelector('canvas')?.getContext('webgl2');
		if (!gl) return null;
		const ext = gl.getExtension('WEBGL_debug_renderer_info');
		return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
	});
	record('info', `WebGL renderer: ${webgl}`);

	async function nextFrames(n = 3) {
		await page.evaluate(n => new Promise(resolve => {
			const step = () => (--n <= 0 ? resolve() : requestAnimationFrame(step));
			requestAnimationFrame(step);
		}), n);
	}

	// Drop each file into its own tab
	for (let i = 0; i < files.length; ++i) {
		if (i > 0) {
			// Not page.click, which would leave the mouse hovering over the
			// new tab's button
			await page.evaluate(() => document.getElementById('button-add-tab').click());
		}
		await page.evaluate(async ({ src, name }) => {
			const blob = await (await fetch(src)).blob();
			const file = new File([blob], name, { type: 'application/json' });
			// The viewer reads the file with file.text(). Share one promise with
			// it, so that awaiting the promise here runs after the viewer's
			// handler (which was attached first).
			const text = File.prototype.text.call(file);
			file.text = () => text;
			const transfer = new DataTransfer();
			transfer.items.add(file);
			document.body.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer, bubbles: true, cancelable: true }));
			await text.catch(() => {});
			await new Promise(resolve => setTimeout(resolve, 0));
		}, { src: `/__snapshot__/${i}`, name: path.basename(files[i]) });
		await nextFrames();
	}

	async function applySettings() {
		const missing = await page.evaluate(settings => {
			const missing = [];
			for (const [id, value] of settings) {
				const element = document.getElementById(id);
				if (!element) { missing.push(id); continue; }
				if (element.type === 'checkbox') {
					element.checked = value === 'true' || value === '1';
					element.dispatchEvent(new Event('change'));
				} else {
					element.value = value;
					element.dispatchEvent(new Event(element.tagName === 'SELECT' ? 'change' : 'input'));
				}
			}
			return missing;
		}, settings);
		for (const id of missing) record('warning', `--set: no element with ID "${id}"`);
	}

	const tabCount = files.length || 1;
	const shots = [];
	for (let tab = 0; tab < tabCount; ++tab) {
		await page.evaluate(tab => document.getElementById(`button-tab-${tab}`).dispatchEvent(new Event('click')), tab);
		await applySettings();
		if (opts['hide-gui']) {
			await page.evaluate(() => {
				for (const id of ['div-gui', 'button-help']) document.getElementById(id).style.display = 'none';
			});
		}
		if (opts.eval) {
			await page.evaluate(opts.eval);
		}

		let fractions;
		if (opts.frames === 'all') {
			const n = await page.evaluate(() => {
				const m = document.getElementById('span-time').innerText.match(/Keyframe \d+\/(\d+)/);
				return m ? Number(m[1]) : 1;
			});
			fractions = Array.from({ length: n }, (_, k) => (n > 1 ? k / (n - 1) : 0));
		} else {
			fractions = opts.frames.split(',').map(Number);
		}

		for (const fraction of fractions) {
			const label = await page.evaluate(fraction => {
				const range = document.getElementById('range-animation');
				const min = parseFloat(range.min);
				const max = parseFloat(range.max);
				range.value = min + fraction * (max - min);
				range.dispatchEvent(new Event('input'));
				return document.getElementById('span-time').innerText;
			}, fraction);
			await nextFrames();
			if (Number(opts.wait) > 0) {
				await page.waitForTimeout(Number(opts.wait));
				await nextFrames();
			}
			const name = `tab${tab + 1}_frame${fraction.toFixed(3)}.png`;
			await page.screenshot({ path: path.join(outDir, name) });
			shots.push({ file: path.join(outDir, name), tab: tab + 1, fraction, label });
		}
	}

	fs.writeFileSync(path.join(outDir, 'log.txt'), log.join('\n') + '\n');
	console.log(JSON.stringify({ outDir, webgl, failed, shots, log }, null, 2));
} finally {
	await browser.close();
	if (server) await server.close();
}

process.exit(failed ? 1 : 0);
