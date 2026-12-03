// Browser playback check of the four final episode MP4s. Local only: the MP4s are served from
// media_root by a localhost HTTP server (byte ranges, no re-encoding); no external service.
//
// For each episode and browser: a plain HTML5 <video> (muted, no <track> element) must reach
// loadedmetadata and canplay, play() must resolve and currentTime advance, a seek to a chosen
// plot/diagram frame must complete, and no MediaError may occur. A screenshot of the player is
// saved after the seek. Browsers:
//   * firefox  - the installed Firefox, driven over WebDriver BiDi (the playback check that counts);
//   * chromium - the Playwright Chromium used for frame capture, over the DevTools protocol. It is an
//                open-source build; when it lacks H.264/AAC this is recorded, not counted as a pass.
//
// Outputs: proofs_root/series-final/browser/ (screenshots) and the portable receipt
// docs/media/series/browser-playback.json (no machine paths).
//
// usage: node scripts/video_series/player_check.mjs
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { projectDir } from "./storage.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const SERIES = join(resolve(HERE, "..", ".."), "docs", "media", "series");
const CHROME = process.env.CHROME || `${homedir()}/.cache/ms-playwright/chromium-1140/chrome-linux/chrome`;
const FIREFOX = process.env.FIREFOX || "firefox";
// seek targets: a plot or diagram with a burned-in caption on screen (from the inspected frames)
const SOURCE_SEEK = { 1: 322.0, 2: 373.6, 3: 152.0, 4: 119.4 };
const PLAY_S = 3.0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha256 = (f) => new Promise((res, rej) => {
  const h = createHash("sha256");
  createReadStream(f).on("data", (d) => h.update(d)).on("end", () => res(h.digest("hex"))).on("error", rej);
});

const out = projectDir("proofs_root", "series-final/browser");
const media = projectDir("media_root", "series");
// Keep the local test routes stable while reading the actual delivery name from its receipt.
const renderReceipt = (n) => JSON.parse(readFileSync(join(SERIES, `episode-${n}.render.json`), "utf8"));
const mediaPath = (rec) => join(media, basename(rec.file));

// ---------------------------------------------------------------- localhost server (byte ranges)
const page = (n) => `<!doctype html><meta charset="utf-8"><title>Episode ${n}</title>
<style>html,body{margin:0;background:#111}video{display:block;width:1920px;height:1080px}</style>
<video src="/episode-${n}.mp4" muted playsinline preload="auto"></video>\n`;
const server = createServer((req, res) => {
  const m = req.url.match(/^\/(player-e([1-4])\.html|episode-([1-4])\.mp4)$/);
  if (!m) { res.writeHead(404); return res.end(); }
  if (m[2]) { res.writeHead(200, { "Content-Type": "text/html" }); return res.end(page(m[2])); }
  const f = mediaPath(renderReceipt(m[3]));
  const size = statSync(f).size;
  const r = (req.headers.range || "").match(/bytes=(\d*)-(\d*)/);
  if (!r) {
    res.writeHead(200, { "Content-Type": "video/mp4", "Content-Length": size, "Accept-Ranges": "bytes" });
    return createReadStream(f).pipe(res);
  }
  const start = r[1] ? +r[1] : size - +r[2];
  const end = r[1] && r[2] ? Math.min(+r[2], size - 1) : size - 1;
  res.writeHead(206, { "Content-Type": "video/mp4", "Content-Length": end - start + 1, "Accept-Ranges": "bytes",
    "Content-Range": `bytes ${start}-${end}/${size}` });
  createReadStream(f, { start, end }).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;

// ---------------------------------------------------------------- in-page probes (return JSON text)
const waitEvent = (ev, timeout) => `new Promise((res) => {
  const v = document.querySelector("video");
  const t = setTimeout(() => res({ ok: false, timeout: true }), ${timeout});
  v.addEventListener("${ev}", () => { clearTimeout(t); res({ ok: true }); }, { once: true });
  v.addEventListener("error", () => { clearTimeout(t); res({ ok: false, error: v.error && v.error.code }); }, { once: true });
})`;
const J = (body) => `(async () => JSON.stringify(await (async () => { ${body} })()))()`;
const STATE = J(`const v = document.querySelector("video");
  const q = v.getVideoPlaybackQuality ? v.getVideoPlaybackQuality() : {};
  return { currentTime: v.currentTime, duration: v.duration, paused: v.paused, readyState: v.readyState,
    videoWidth: v.videoWidth, videoHeight: v.videoHeight,
    error: v.error ? { code: v.error.code, message: v.error.message } : null,
    textTracks: v.textTracks.length, totalVideoFrames: q.totalVideoFrames ?? null,
    droppedVideoFrames: q.droppedVideoFrames ?? null,
    hasAudio: v.mozHasAudio ?? (v.webkitAudioDecodedByteCount !== undefined ? v.webkitAudioDecodedByteCount > 0 : null),
    audioDecodedBytes: v.webkitAudioDecodedByteCount ?? null, videoDecodedBytes: v.webkitVideoDecodedByteCount ?? null,
    mozDecodedFrames: v.mozDecodedFrames ?? null, mozPresentedFrames: v.mozPresentedFrames ?? null };`);

async function checkEpisode(engine, n, rec, hash) {
  const seek = SOURCE_SEEK[n] / (rec.tempo ?? 1);
  if (!(seek >= 0 && seek < rec.length_s)) throw new Error(`Episode ${n}: seek is outside the receipt duration`);
  await engine.navigate(`${base}/player-e${n}.html`);
  const r = { episode: n };
  r.canPlayType_h264_aac = JSON.parse(await engine.evaluate(J(
    `return document.querySelector("video").canPlayType('video/mp4; codecs="avc1.640028, mp4a.40.2"');`)));
  r.loadedmetadata = JSON.parse(await engine.evaluate(J(`const v = document.querySelector("video");
    return v.readyState >= 1 ? { ok: true } : await ${waitEvent("loadedmetadata", 20000)};`))).ok;
  r.canplay = JSON.parse(await engine.evaluate(J(`const v = document.querySelector("video");
    return v.readyState >= 3 ? { ok: true } : await ${waitEvent("canplay", 20000)};`))).ok;
  r.after_load = JSON.parse(await engine.evaluate(STATE));
  r.play_promise = JSON.parse(await engine.evaluate(J(
    `return await document.querySelector("video").play().then(() => "resolved", (e) => "rejected: " + e.name);`)));
  await sleep(PLAY_S * 1000);
  r.after_play = JSON.parse(await engine.evaluate(STATE));
  r.playback_advanced_s = +(r.after_play.currentTime - r.after_load.currentTime).toFixed(3);
  await engine.evaluate(J(`document.querySelector("video").pause(); return 0;`));
  r.seek_target_s = seek;
  r.seeked = JSON.parse(await engine.evaluate(J(`const p = ${waitEvent("seeked", 20000)};
    document.querySelector("video").currentTime = ${seek}; return await p;`))).ok;
  await sleep(800);                                   // let the compositor present the seeked frame
  r.after_seek = JSON.parse(await engine.evaluate(STATE));
  writeFileSync(join(out, `e${n}-${engine.name}.png`), Buffer.from(await engine.screenshot(), "base64"));
  r.screenshot = `proofs_root/series-final/browser/e${n}-${engine.name}.png`;
  const a = r.after_play, s = r.after_seek;
  r.pass = hash === rec.sha256 && r.loadedmetadata && r.canplay && r.play_promise === "resolved" &&
    r.playback_advanced_s > 1.0 && r.seeked && Math.abs(s.currentTime - seek) < 0.1 &&
    Math.abs(r.after_load.duration - rec.length_s) < 0.1 && !a.error && !s.error &&
    s.videoWidth === 1920 && s.videoHeight === 1080 && s.textTracks === 0 && a.hasAudio === true &&
    (a.totalVideoFrames ?? 0) > 0;
  console.log(engine.name, JSON.stringify({ episode: n, pass: r.pass, duration: r.after_load.duration,
    advanced: r.playback_advanced_s, seek: s.currentTime, error: s.error, frames: a.totalVideoFrames,
    hasAudio: a.hasAudio }));
  return r;
}

// ---------------------------------------------------------------- engines
function waitStderr(proc, re) {
  return new Promise((res, rej) => {
    let buf = "";
    proc.stderr.on("data", (d) => { buf += d; const m = buf.match(re); if (m) res(m[1]); });
    proc.on("exit", (c) => rej(new Error("browser exited " + c + "\n" + buf.slice(-2000))));
  });
}
function rpc(ws) {
  let id = 0; const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const [res, rej] = pending.get(m.id); pending.delete(m.id);
      m.error ? rej(new Error(JSON.stringify(m.error) + (m.message ? " " + m.message : ""))) : res(m.result);
    }
  });
  return (method, params = {}) => new Promise((res, rej) => {
    const i = ++id; pending.set(i, [res, rej]); ws.send(JSON.stringify({ id: i, method, params }));
  });
}

async function chromium() {
  const profile = mkdtempSync(join(projectDir("cache_root"), "chrome-profile-"));
  const proc = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "--window-size=1920,1080", "about:blank"],
    { stdio: ["ignore", "ignore", "pipe"] });
  const port = new URL(await waitStderr(proc, /DevTools listening on (ws:\S+)/)).port;
  const version = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).Browser;
  const tgt = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page");
  const ws = new WebSocket(tgt.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  const send = rpc(ws);
  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  return { name: "chromium", version,
    navigate: async (url) => {
      const loaded = new Promise((r) => ws.addEventListener("message", function f(ev) {
        if (JSON.parse(ev.data).method === "Page.loadEventFired") { ws.removeEventListener("message", f); r(); }
      }));
      await send("Page.navigate", { url }); await loaded;
    },
    evaluate: async (expression) => {
      const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
      return r.result.value;
    },
    screenshot: async () => (await send("Page.captureScreenshot", { format: "png" })).data,
    close: async () => {
      proc.kill(); await sleep(1500); rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
    },
  };
}

async function firefox() {
  // a snap-confined Firefox can write only below ~/snap/firefox (its /tmp is private): a throwaway,
  // few-MB profile there, removed afterwards; other installs use the system temp directory
  const snapDir = join(homedir(), "snap", "firefox", "common");
  const profile = mkdtempSync(join(existsSync(snapDir) ? snapDir : tmpdir(), "resum-ff-profile-"));
  writeFileSync(join(profile, "user.js"), [
    'user_pref("media.autoplay.default", 0);', 'user_pref("browser.shell.checkDefaultBrowser", false);',
    'user_pref("datareporting.policy.dataSubmissionEnabled", false);', 'user_pref("app.update.enabled", false);',
    'user_pref("toolkit.telemetry.enabled", false);', 'user_pref("network.proxy.type", 0);'].join("\n") + "\n");
  const proc = spawn(FIREFOX, ["--headless", "--remote-debugging-port=0", "--no-remote", "--profile", profile,
    "--width", "1920", "--height", "1080", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const wsBase = await waitStderr(proc, /WebDriver BiDi listening on (ws:\S+)/);
  const ws = new WebSocket(`${wsBase}/session`);
  await new Promise((r, j) => { ws.addEventListener("open", r); ws.addEventListener("error", j); });
  const send = rpc(ws);
  const session = await send("session.new", { capabilities: {} });
  const version = `Firefox/${session.capabilities.browserVersion}`;
  const ctx = (await send("browsingContext.getTree", {})).contexts[0].context;
  await send("browsingContext.setViewport", { context: ctx, viewport: { width: 1920, height: 1080 } });
  return { name: "firefox", version,
    navigate: (url) => send("browsingContext.navigate", { context: ctx, url, wait: "complete" }),
    evaluate: async (expression) => {
      const r = await send("script.evaluate", { expression, target: { context: ctx }, awaitPromise: true });
      if (r.type !== "success") throw new Error(JSON.stringify(r.exceptionDetails));
      return r.result.value;
    },
    screenshot: async () => (await send("browsingContext.captureScreenshot", { context: ctx })).data,
    close: async () => {
      try { await send("session.end", {}); } catch { /* browser may already be closing */ }
      proc.kill(); await sleep(1500); rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
    },
  };
}

// ---------------------------------------------------------------- run
const files = [];
for (const n of [1, 2, 3, 4]) {
  const rec = renderReceipt(n);
  const hash = await sha256(mediaPath(rec));
  files.push({ n, rec, hash });
}
const browsers = {};
for (const make of [firefox, chromium]) {
  let engine;
  try {
    engine = await make();
    const eps = [];
    for (const { n, rec, hash } of files) eps.push(await checkEpisode(engine, n, rec, hash));
    browsers[engine.name] = { version: engine.version, all_pass: eps.every((e) => e.pass), episodes: eps };
  } catch (e) {
    browsers[make.name] = { error: String(e.message || e).slice(0, 500) };
    console.log(make.name, "error", String(e.message || e).slice(0, 300));
  } finally {
    if (engine) await engine.close();
  }
}
server.close();
const receipt = {
  check: "HTML5 <video> playback of the four final MP4s, served from media_root over localhost",
  files: files.map(({ n, rec, hash }) => ({ episode: n, file: rec.file, sha256: hash,
    sha256_matches_render_receipt: hash === rec.sha256, receipt_length_s: rec.length_s })),
  method: {
    muted: true, sidecar_subtitle_tracks: 0, play_seconds: PLAY_S, seek_targets_s: Object.fromEntries(files.map(({ n, rec }) => [n, SOURCE_SEEK[n] / (rec.tempo ?? 1)])),
    source_seek_targets_s: SOURCE_SEEK,
    pass_requires: ["sha256 equals the render receipt", "loadedmetadata", "canplay", "play() resolves",
      "currentTime advances by more than 1 s", "seek reaches the target within 0.1 s",
      "duration within 0.1 s of the receipt", "no MediaError", "1920x1080", "no text tracks",
      "an audio track is present", "decoded video frames > 0"],
    counted_browser: "firefox",
    not_established: ["no listening judgement (playback was muted)", "no speech-recognition caption alignment",
      "not a real-time playback of the full series (full-file decoding was checked separately)",
      "headless engines only; other players and devices were not tested here"],
  },
  producer: "Claude Opus 5.5 (claude-opus-5-5), session 96fce23f-1de9-44f5-ade9-c40cfeb1428a",
  player_check_source_sha256: createHash("sha256").update(readFileSync(fileURLToPath(import.meta.url))).digest("hex"),
  browsers,
  all_pass: files.every((f) => f.hash === f.rec.sha256) && browsers.firefox?.all_pass === true,
};
writeFileSync(join(SERIES, "browser-playback.json"), JSON.stringify(receipt, null, 1) + "\n");
console.log("all_pass", receipt.all_pass);
process.exit(receipt.all_pass ? 0 : 1);
