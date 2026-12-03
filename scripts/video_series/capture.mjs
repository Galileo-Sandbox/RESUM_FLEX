// Headless Chromium capture over the DevTools protocol (Node >= 22 has a global WebSocket).
// The page must define window.renderAt(t) -> Promise; it sets the timeline to time t (seconds).
//
// usage: node capture.mjs <html> <outdir> still <t> <name.png>
//        node capture.mjs <html> <outdir> frames <t0> <t1> <fps>     -> f0000.png ...
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { homedir } from "node:os";
import { resolve, join } from "node:path";
import { projectDir } from "./storage.mjs";

const CHROME = process.env.CHROME ||
  `${homedir()}/.cache/ms-playwright/chromium-1140/chrome-linux/chrome`;
const [html, outdir, mode, ...rest] = process.argv.slice(2);
mkdirSync(outdir, { recursive: true });
// Chromium profiles are throwaway caches: keep them under cache_root, never in HOME or the proof dir.
const profile = mkdtempSync(join(projectDir("cache_root"), "chrome-profile-"));
const ch = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--hide-scrollbars", "--force-color-profile=srgb", "--font-render-hinting=none",
  "--allow-file-access-from-files", "--window-size=1920,1080", "about:blank"],
  { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((res, rej) => {
  let buf = "";
  ch.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\S+)/); if (m) res(m[1]); });
  ch.on("exit", (c) => rej(new Error("chrome exited " + c + "\n" + buf)));
});
const port = new URL(wsUrl).port;
const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const pending = new Map();
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { const [res, rej] = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result); }
});
const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, [res, rej]); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expression) => {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
const loaded = new Promise((r) => ws.addEventListener("message", (ev) => { if (JSON.parse(ev.data).method === "Page.loadEventFired") r(); }));
await send("Page.navigate", { url: pathToFileURL(resolve(html)).href });
await loaded;
await evaluate("document.fonts.ready.then(() => document.fonts.size)");
const missing = await evaluate("[...document.fonts].filter(f => f.status !== 'loaded').map(f => f.family + ' ' + f.weight + ' ' + f.status)");
if (missing.length) console.error("font faces not loaded:", missing);

await evaluate("window.renderAt(0)"); await new Promise((r) => setTimeout(r, 400));
const shot = async (t, file) => {
  await evaluate(`window.renderAt(${t})`);
  const { data } = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
  writeFileSync(file, Buffer.from(data, "base64"));
};
if (mode === "still") {
  await shot(Number(rest[0]), join(outdir, rest[1]));
  console.log("wrote", join(outdir, rest[1]));
} else if (mode === "plan") {
  // plan file: JSON [[t, "name.png"], ...]; frames that already exist are skipped (cache).
  const { readFileSync, existsSync } = await import("node:fs");
  const plan = JSON.parse(readFileSync(rest[0], "utf8")); let n = 0;
  for (const [t, name] of plan) {
    const file = join(outdir, name);
    if (existsSync(file)) continue;
    await shot(t, file); n++;
  }
  console.log("captured", n, "of", plan.length);
} else {
  const [t0, t1, fps] = rest.map(Number); let n = 0;
  for (let f = Math.round(t0 * fps); f < Math.round(t1 * fps); f++, n++) {
    await shot(f / fps, join(outdir, `f${String(n).padStart(4, "0")}.png`));
  }
  console.log("frames", n);
}
ws.close(); ch.kill("SIGKILL");
rmSync(profile, { recursive: true, force: true });
process.exit(0);
