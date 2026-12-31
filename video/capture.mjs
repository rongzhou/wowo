// Render wowo.html frame by frame in headless Chrome and pipe the frames to ffmpeg.
//   node capture.mjs video out.mp4 [fps]      -> the whole video
//   node capture.mjs stills dir t1,t2,...      -> PNG stills at the given seconds
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, mkdtempSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const [mode, out, arg] = process.argv.slice(2);
const page = process.env.PAGE || "wowo.html";
const W = 1920, H = 1080, PORT = 9300 + Math.floor(Math.random() * 500);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const prof = mkdtempSync(join(process.env.TMPDIR || "/tmp", "chrome-"));
const chrome = spawn("nice", ["-n", "19", "google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
  "--no-first-run", "--mute-audio", `--remote-debugging-port=${PORT}`, `--user-data-dir=${prof}`,
  `--window-size=${W},${H}`, "about:blank"], { stdio: "ignore" });

let targets;
for (let i = 0; i < 100; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); if (targets.length) break; } catch {}
  await sleep(100);
}
const ws = new WebSocket(targets.find(t => t.type === "page").webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r));
let id = 0; const wait = new Map(); const events = [];
ws.addEventListener("message", m => {
  const d = JSON.parse(m.data);
  if (d.id && wait.has(d.id)) { wait.get(d.id)(d); wait.delete(d.id); } else if (d.method) events.push(d.method);
});
const send = (method, params = {}) => new Promise((res, rej) => {
  const i = ++id; wait.set(i, d => d.error ? rej(new Error(method + ": " + d.error.message)) : res(d.result));
  ws.send(JSON.stringify({ id: i, method, params }));
});
const evaluate = async expr => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "file://" + join(here, page) });
for (let i = 0; i < 100 && !events.includes("Page.loadEventFired"); i++) await sleep(50);
const duration = await evaluate("document.fonts.ready.then(() => { warm(); return DURATION; })");

const shot = async t => {
  await evaluate(`render(${t})`);
  const r = await send("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: W, height: H, scale: 1 } });
  return Buffer.from(r.data, "base64");
};

if (mode === "stills") {
  mkdirSync(out, { recursive: true });
  for (const t of arg.split(",").map(Number)) writeFileSync(join(out, `t${t.toFixed(2)}.png`), await shot(t));
} else {
  const fps = Number(arg || 30), n = Math.round(duration * fps);
  const ff = spawn("nice", ["-n", "19", "ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps),
    "-c:v", "png", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", out], { stdio: ["pipe", "inherit", "inherit"] });
  const t0 = Date.now();
  for (let f = 0; f < n; f++) {
    const buf = await shot(f / fps);
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once("drain", r));
    if (f % 300 === 0) console.log(`frame ${f}/${n}  ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
  ff.stdin.end();
  await new Promise(r => ff.on("close", r));
  console.log(`done: ${n} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
ws.close(); chrome.kill();
