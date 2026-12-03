"""Silent ~10 s motion proof composed from the approved scenes (cover.svg, capabilities.svg).

Timeline (global seconds):
  0.0-2.9  cover builds: title, events, CNP curve wipe, MFGP band wipe, IVR beam drop, next query
  2.9-3.4  cover lifts and fades out completely; 3.45-3.95 capability map rises in (no overlap)
  3.45-5.1  capability map builds (host, fan-out, five independent skill groups)
  5.1-6.9  camera zooms into READ SAVED RESULTS; the other groups dim (focus, not more text)
  6.9-10   camera returns to scale 1 over the S1 example band (80 px side margins); everything except propose-study-trial dims;
           inputs -> skill -> saved proposal file -> "saved, not executed" reveal in order
Subtitle-safe: at every camera key the focused content stays above y = 930.
Writes src/motion.html; render with render_all.py.
"""  # noqa: E501

import sys
from pathlib import Path

here = Path(__file__).resolve().parent

sys.path.insert(0, str(here))
from style import page  # noqa: E402

cover = (here / "cover.svg").read_text()
caps = (here / "capabilities.svg").read_text()

# camera keys for the capability scene: (time, scale, focus-x, focus-y)
# READ group centre: x = 80 + 332.8 * 1.5 + 14 = 593, y ~ 470 (header + three pills)
SCRIPT = r"""
const A = document.getElementById('cover'), B = document.getElementById('caps');
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const ease2 = p => p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;   // easeInOutCubic
const KEYS = [[0, 1, 960, 540], [5.1, 1, 960, 540], [5.9, 1.72, 600, 470], [6.9, 1.72, 600, 470],
              [7.7, 1.0, 960, 620], [10.5, 1.0, 960, 620]]   // scale 1: example band keeps its 80 px side margins;
function camera(t) {
  for (let i = 0; i < KEYS.length - 1; i++) {
    const [t0, s0, x0, y0] = KEYS[i], [t1, s1, x1, y1] = KEYS[i + 1];
    if (t <= t1) { const e = ease2(clamp((t - t0) / (t1 - t0), 0, 1));
      return [s0 + (s1 - s0) * e, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e]; }
  }
  return KEYS[KEYS.length - 1].slice(1);
}
// capability-scene local time: fast build, hold while the camera reads one group, then the example
function capsLocal(t) {
  if (t < 5.1) return (t - 3.45) * 1.82;   // starts only after the cover has fully faded out
  if (t < 6.9) return 3.0;
  return 3.0 + (t - 6.9) * 0.9;
}
window.renderAt = t => {
  // cover: its own timeline, played 1.3x so it completes by ~2.7 s
  animate(A, t * 1.3, true);
  const out = clamp((t - 2.9) / 0.5, 0, 1), eo = ease2(out);   // cover gone by 3.4 s
  A.style.opacity = 1 - eo;
  A.style.transform = `translate(0px, ${-40 * eo}px) scale(${1 + 0.03 * eo})`;
  // capabilities
  const inn = clamp((t - 3.45) / 0.5, 0, 1);  // no overlap with the outgoing title
  B.style.opacity = ease2(inn);
  animate(B, Math.max(0, capsLocal(t)), true);
  const [s, cx, cy] = camera(t);
  B.style.transformOrigin = '0 0';
  B.style.transform = `translate(${960 - cx * s}px, ${540 - cy * s + 30 * (1 - ease2(inn))}px) scale(${s})`;
  // focus on the read-only group: dim the other four groups while the camera is there
  const f = clamp((t - 5.2) / 0.5, 0, 1) * (1 - clamp((t - 6.8) / 0.5, 0, 1));
  for (const k of [0, 2, 3, 4]) {
    const el = B.querySelector('#col' + k);
    el.style.opacity = (parseFloat(el.style.opacity || 1)) * (1 - 0.72 * ease2(f));
  }
  return frame();
};
"""  # noqa: E501
html = page(
    f'<div class="scene" id="caps">{caps}</div><div class="scene" id="cover">{cover}</div>',
    SCRIPT,
    "RESUM_FLEX motion proof",
)
(here / "motion.html").write_text(html)
print("wrote", here / "motion.html")
