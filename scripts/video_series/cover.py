"""RESUM_FLEX episode-1 cover: editable source.

Writes src/cover.html (inline SVG, 1920x1080, fonts loaded from local Ubuntu files).
Render:  node src/capture.mjs src/cover.html out still 0 cover.png

Visual idea: one shared design axis (theta). Simulated events (bottom) condense into a CNP
event probability (middle), which feeds an MFGP rate with uncertainty (top). IVR drops a beam
where the band is widest, back down to the events row: the next simulation. The curves are
schematic (shape inspired by the S1 known-probability bump), not measured values.
"""

import math
import random
import sys
from pathlib import Path

W, H = 1920, 1080
SAFE_BOTTOM = 150  # reserved for subtitles in the final films; no content below H - 150

# palette
PAPER, INK, MUTED, FAINT = "#f6f4ef", "#1f2240", "#6a6c82", "#c9c8d3"
TEAL, TEAL_L = "#2f8f8a", "#cfe8e4"
VIOLET, VIOLET_L = "#4f4690", "#dcd8f0"
CORAL, CORAL_L = "#e0694f", "#f8d5c8"
SKY = "#dbe8f1"

FONT_DIR = "/usr/share/fonts/truetype/ubuntu"
FACES = [
    ("RF", 400, "Ubuntu-R.ttf"),
    ("RF", 500, "Ubuntu-M.ttf"),
    ("RF", 700, "Ubuntu-B.ttf"),
][:3]


def measure(s, size, weight=400):
    from PIL import ImageFont

    f = {400: "Ubuntu-R.ttf", 500: "Ubuntu-M.ttf", 700: "Ubuntu-B.ttf"}[weight]
    return ImageFont.truetype(f"{FONT_DIR}/{f}", size).getlength(s)


out = []
add = out.append


def text(x, y, s, size, weight=400, fill=INK, anchor="start", ls=0, extra=""):
    add(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="RF" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{ls}" {extra}>{s}</text>'
    )


# ------------------------------------------------------------------ background
add(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')
for cx, cy, rx, ry, c, o in [
    (1380, 360, 560, 300, VIOLET_L, 0.55),
    (1420, 760, 600, 260, TEAL_L, 0.6),
    (250, 820, 420, 260, CORAL_L, 0.45),
    (420, 240, 520, 220, SKY, 0.6),
]:
    add(
        f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{c}" opacity="{o}" filter="url(#blur)"/>'  # noqa: E501
    )
# faint dot grid behind the figure only
add(
    '<g opacity="0.55">'
    + "".join(
        f'<circle cx="{x}" cy="{y}" r="1.6" fill="{FAINT}"/>'
        for x in range(960, 1881, 40)
        for y in range(80, 921, 40)
    )
    + "</g>"
)

# ------------------------------------------------------------------ left: title block
LX = 104
add('<g data-a="0.1 0.5 left">')
text(LX, 150, "RESUM_FLEX", 36, 700, VIOLET, ls=7)
add(f'<rect x="{LX}" y="174" width="72" height="6" rx="3" fill="{CORAL}"/>')
add("</g>")
TS = 80
while max(measure("Surrogate Modelling", TS, 700), measure("and Optimization", TS, 700)) > 830:
    TS -= 1
add('<g data-a="0.25 0.6 rise">')
text(LX, 282, "Surrogate Modelling", TS, 700, INK)
text(LX, 282 + TS * 1.12, "and Optimization", TS, 700, INK)
add("</g>")
# subtitle: the method chain, each term in its role colour
add('<g data-a="0.75 0.5 rise">')
SUBY, SUBS = 282 + TS * 1.12 + 86, 40
x = LX
for i, (s_, c) in enumerate([("CNP", TEAL), ("MFGP", VIOLET), ("Active Learning", CORAL)]):
    text(x, SUBY, s_, SUBS, 700, c)
    x += measure(s_, SUBS, 700) + 18
    if i < 2:  # drawn arrow (font-independent): reads as "CNP → MFGP → Active Learning"
        ay = SUBY - SUBS * 0.34
        add(
            f'<path d="M{x},{ay:.1f} H{x + 34} M{x + 22},{ay - 11:.1f} L{x + 35},{ay:.1f} L{x + 22},{ay + 11:.1f}" '  # noqa: E501
            f'fill="none" stroke="{MUTED}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
        )
        x += 34 + 22

add("</g>")
# four-stage legend, matching the figure's numbered markers
stages = [
    ("1", "Simulations supply labelled events", TEAL),
    ("2", "CNP: event-probability surrogate", TEAL),
    ("3", "MFGP: rate surrogate + uncertainty", VIOLET),
    ("4", "IVR: choose the next simulation", CORAL),
]
for i, (n, s_, c) in enumerate(stages):
    y = SUBY + 100 + i * 64
    add(f'<g data-a="{1.0 + i * 0.45} 0.45 left">')
    add(f'<circle cx="{LX + 21}" cy="{y - 10}" r="21" fill="{c}"/>')
    text(LX + 21, y - 1, n, 24, 700, "#fff", "middle")
    text(LX + 60, y, s_, 31, 500, INK)
    add("</g>")

add('<g data-a="2.0 0.5 fade">')
# series position: episode 1 of 4
SY = 902
eps = ["S1 example", "LAr optical map", "Read the evidence", "Work with the agent"]
x = LX
for i, e in enumerate(eps):
    w = measure(e, 21, 500) + 34
    if i == 0:
        add(f'<rect x="{x}" y="{SY - 30}" width="{w}" height="44" rx="22" fill="{INK}"/>')
        text(x + w / 2, SY - 1, e, 21, 500, "#fff", "middle")
    else:
        add(
            f'<rect x="{x}" y="{SY - 30}" width="{w}" height="44" rx="22" fill="none" stroke="{FAINT}" stroke-width="2"/>'  # noqa: E501
        )
        text(x + w / 2, SY - 1, e, 21, 500, MUTED, "middle")
    x += w + 12
text(LX, SY - 52, "EPISODE 1 OF 4", 19, 700, MUTED, ls=3)

add("</g>")
# ------------------------------------------------------------------ right: the scientific figure
X0, X1 = 1110, 1830  # theta in [-1, 1]


def tx(t):
    return X0 + (t + 1) / 2 * (X1 - X0)


THETA_STAR = -0.5

# layer baselines (y of zero) and heights
EV_Y = 860  # events rug centre
P_BASE, P_H = 712, 200  # CNP probability
R_BASE, R_H = 462, 300  # MFGP rate


def curve_pts(f, base, h, n=160):
    return [(tx(-1 + 2 * k / n), base - h * f(-1 + 2 * k / n)) for k in range(n + 1)]


def path(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def p(t):
    return math.exp(-((t - 0.2) ** 2) / (2 * 0.33**2))


def rate(t):
    return 0.08 + 0.86 * math.exp(-((t - 0.22) ** 2) / (2 * 0.38**2))


OBS = [(-0.9, "lo"), (-0.1, "hi"), (0.25, "lo"), (0.55, "hi"), (0.92, "lo")]


def sd(t):  # smooth: small near observations, large in gaps
    g = 1.0
    for o, _ in OBS:
        g *= 1 - math.exp(-((t - o) ** 2) / 0.05)
    return 0.03 + 0.24 * g


add('<g data-a="0.3 0.5 fade">')
# baselines
for yb in (P_BASE, R_BASE):
    add(
        f'<line x1="{X0 - 10}" y1="{yb}" x2="{X1 + 10}" y2="{yb}" stroke="{INK}" stroke-opacity="0.25" stroke-width="2"/>'  # noqa: E501
    )

add("</g>")
# --- IVR beam (drawn under the curves)
add('<g data-a="2.45 0.6 drop">')
bx = tx(THETA_STAR)
add(
    f'<rect x="{bx - 26}" y="{R_BASE - R_H - 40}" width="52" height="{EV_Y + 28 - (R_BASE - R_H - 40)}" rx="26" '  # noqa: E501
    f'fill="url(#beam)"/>'  # noqa: E501
)
add(
    f'<line x1="{bx}" y1="{R_BASE - R_H - 18}" x2="{bx}" y2="{EV_Y - 40}" stroke="{CORAL}" stroke-width="3" '  # noqa: E501
    f'stroke-dasharray="2 9" stroke-linecap="round"/>'  # noqa: E501
)

add("</g>")
# --- layer 3: MFGP rate with uncertainty band
add('<g data-a="1.7 0.9 wipe">')
up = curve_pts(lambda t: rate(t) + sd(t), R_BASE, R_H)
lo = curve_pts(lambda t: max(rate(t) - sd(t), 0), R_BASE, R_H)
add(
    f'<path d="{path(up)} L{" L".join(f"{x:.1f},{y:.1f}" for x, y in reversed(lo))} Z" fill="{VIOLET}" fill-opacity="0.16"/>'  # noqa: E501
)
add(f'<path d="{path(up)}" fill="none" stroke="{VIOLET}" stroke-opacity="0.35" stroke-width="2"/>')
add(f'<path d="{path(lo)}" fill="none" stroke="{VIOLET}" stroke-opacity="0.35" stroke-width="2"/>')
add(
    f'<path d="{path(curve_pts(rate, R_BASE, R_H))}" fill="none" stroke="{VIOLET}" stroke-width="5" stroke-linecap="round"/>'  # noqa: E501
)
for o, fid in OBS:  # multi-fidelity observations: filled = high fidelity, ring = low fidelity
    y = R_BASE - R_H * (rate(o) + (0.03 if fid == "lo" else -0.01))
    if fid == "hi":
        add(
            f'<circle cx="{tx(o):.1f}" cy="{y:.1f}" r="9" fill="{VIOLET}" stroke="#fff" stroke-width="3"/>'  # noqa: E501
        )
    else:
        add(
            f'<circle cx="{tx(o):.1f}" cy="{y:.1f}" r="8" fill="#fff" stroke="{VIOLET}" stroke-width="3.5"/>'  # noqa: E501
        )
add("</g>")
# uncertainty bracket at the chosen design
add('<g data-a="2.75 0.4 pop">')
yu, yl = (
    R_BASE - R_H * (rate(THETA_STAR) + sd(THETA_STAR)),
    R_BASE - R_H * max(rate(THETA_STAR) - sd(THETA_STAR), 0.012),
)
add(
    f'<path d="M{bx - 12},{yu:.1f} H{bx + 12} M{bx},{yu:.1f} V{yl:.1f} M{bx - 12},{yl:.1f} H{bx + 12}" '  # noqa: E501
    f'stroke="{CORAL}" stroke-width="4" stroke-linecap="round" fill="none"/>'  # noqa: E501
)

add("</g>")
# --- layer 2: CNP probability
add('<g data-a="1.05 0.8 wipe">')
pc = curve_pts(p, P_BASE, P_H)
add(f'<path d="{path(pc)} L{tx(1):.1f},{P_BASE} L{tx(-1):.1f},{P_BASE} Z" fill="url(#pfill)"/>')
add(f'<path d="{path(pc)}" fill="none" stroke="{TEAL}" stroke-width="5" stroke-linecap="round"/>')

add("</g>")
# --- layer 1: simulated events (rug). filled = event detected, small ring = not detected
add('<g data-a="0.35 0.6 fade">')
rng = random.Random(7)
for _k in range(115):
    t = rng.uniform(-0.98, 0.98)
    if abs(t - THETA_STAR) < 0.07:
        continue
    hit = rng.random() < 0.08 + 0.75 * p(t)
    jx = rng.uniform(-2, 2)
    if hit:
        add(
            f'<circle cx="{tx(t) + jx:.1f}" cy="{EV_Y - 16 + rng.uniform(-5, 5):.1f}" r="5.5" fill="{TEAL}"/>'  # noqa: E501
        )
    else:
        add(
            f'<circle cx="{tx(t) + jx:.1f}" cy="{EV_Y + 16 + rng.uniform(-5, 5):.1f}" r="4.2" fill="none" '  # noqa: E501
            f'stroke="{INK}" stroke-opacity="0.25" stroke-width="1.6"/>'  # noqa: E501
        )
add("</g>")
# next simulation: new events at theta*
add('<g data-a="2.95 0.4 pop">')
add(f'<circle cx="{bx}" cy="{EV_Y}" r="30" fill="{CORAL}" fill-opacity="0.16"/>')
add(f'<circle cx="{bx}" cy="{EV_Y}" r="17" fill="{CORAL}" stroke="#fff" stroke-width="4"/>')
add(
    f'<path d="M{bx - 6},{EV_Y} H{bx + 6} M{bx},{EV_Y - 6} V{EV_Y + 6}" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/>'  # noqa: E501
)

add("</g>")
# IVR marker at the top of the beam
add('<g data-a="2.4 0.4 pop">')
my = R_BASE - R_H - 40
add(f'<circle cx="{bx}" cy="{my}" r="24" fill="{CORAL}" filter="url(#shadow)"/>')
text(bx, my + 8, "4", 22, 700, "#fff", "middle")

add("</g>")
# --- upward flow on the left gutter: events -> probability -> rate
add('<g data-a="0.9 0.9 fade">')
GX = 1022
M1, M2, M3 = EV_Y, P_BASE - 70, R_BASE - 15
for y0, y1, c in [(M1 - 30, M2 + 30, TEAL), (M2 - 30, M3 + 30, VIOLET)]:
    add(
        f'<line x1="{GX}" y1="{y0}" x2="{GX}" y2="{y1 + 16}" stroke="{c}" stroke-width="4" stroke-linecap="round" stroke-opacity="0.55"/>'  # noqa: E501
    )
    add(
        f'<path d="M{GX - 10},{y1 + 18} L{GX},{y1} L{GX + 10},{y1 + 18}" fill="none" stroke="{c}" stroke-width="4" '  # noqa: E501
        f'stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.55"/>'  # noqa: E501
    )

add("</g>")


# numbered layer markers + short labels (placed in clear space to the right of the beam)
def marker(x, y, n, c):
    add(f'<circle cx="{x}" cy="{y}" r="18" fill="{c}"/>')
    text(x, y + 8, n, 21, 700, "#fff", "middle")


add('<g data-a="0.6 0.6 fade">')
marker(GX, EV_Y, "1", TEAL)
marker(GX, M2, "2", TEAL)
marker(GX, M3, "3", VIOLET)

add("</g>")


def chip(x, y, s, c, right=None):
    w = measure(s, 24, 500) + 32
    if right is not None:
        x = right - w
    add(
        f'<rect x="{x}" y="{y - 30}" width="{w}" height="44" rx="22" fill="#fff" fill-opacity="0.92" stroke="{c}" stroke-opacity="0.5" stroke-width="2"/>'  # noqa: E501
    )
    text(x + 16, y, s, 24, 500, c)


add('<g data-a="1.7 0.4 pop">')
chip(0, P_BASE - 168, "event probability", TEAL, right=X1 + 60)
add("</g>")
add('<g data-a="2.4 0.4 pop">')
chip(0, R_BASE - R_H * 0.97 + 30, "rate ± uncertainty", VIOLET, right=X1 + 60)
add("</g>")
add('<g data-a="2.85 0.4 pop">')
chip(bx + 40, my + 8, "largest expected uncertainty reduction", CORAL)
add("</g>")
add('<g data-a="3.05 0.4 pop">')
chip(bx + 44, EV_Y + 54, "next simulation", CORAL)
add("</g>")

# axis caption
add('<g data-a="0.5 0.5 fade">')
text(X1, EV_Y + 62, "design θ  (schematic)", 21, 400, MUTED, "end")

add("</g>")
# ------------------------------------------------------------------ assemble

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import page  # noqa: E402  (shared animation runtime + page writer)

DEFS = f"""<defs>
<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="70"/></filter>
<filter id="shadow" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="{INK}" flood-opacity="0.2"/></filter>
<linearGradient id="beam" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{CORAL}" stop-opacity="0.22"/><stop offset="1" stop-color="{CORAL}" stop-opacity="0.06"/></linearGradient>
<linearGradient id="pfill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{TEAL}" stop-opacity="0.32"/><stop offset="1" stop-color="{TEAL}" stop-opacity="0.04"/></linearGradient>
</defs>"""  # noqa: E501
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
{DEFS}
{chr(10).join(out)}
</svg>"""
here = Path(__file__).resolve().parent / "build"
here.mkdir(exist_ok=True)
(here / "cover.svg").write_text(svg)
(here / "cover.html").write_text(
    page(
        f'<div class="scene" id="s">{svg}</div>',
        "window.renderAt = t => { animate(document.getElementById('s'), t, false); return frame(); };",  # noqa: E501
    )
)
print("wrote", here / "cover.html")
