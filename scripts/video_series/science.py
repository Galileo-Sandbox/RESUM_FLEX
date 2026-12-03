#!/usr/bin/env python3
"""Science scenes in the approved RESUM_FLEX style (Episode 1 CNP, Episode 1 MFGP->IVR, Episode 2 count).

Data grounding (no new training, no invented model output):
  * S1 truth: data/pseudo_generator.py S1 (theta_peak 0.2, phi_peak -0.2, sigma 0.4, t_max 0.4).
  * CNP estimate map = truth + saved grid_residual from docs/evidence/phase04a/s1-result.json
    (asserted to reproduce the recorded grid error 0.010492767600452532).
  * Known rate curve = truth averaged over 400 evenly spaced phi (as minimal_example.ipynb); it is
    the analytic truth, NOT the fitted GP mean, and is labelled so.
  * IVR picks and predictive-variance trace: ivr_trace in the same saved result.
  * Context events in the CNP scene and the 2/0/1 hit-record photons are labelled illustrations.
  * LAr cohort totals: docs/lar-target-audit.md and the accepted Episode-2 narration.

usage: python scripts/video_series/science.py   (writes scene HTML/SVG next to this file's build dir)
"""  # noqa: E501

import base64
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from style import (  # noqa: E402  # noqa: E402
    AMBER,
    AMBER_L,
    CORAL,
    CORAL_L,
    FAINT,
    INK,
    MUTED,
    SKY,
    TEAL,
    TEAL_L,
    VIOLET,
    VIOLET_L,
    Canvas,
    measure,
    page,
)

BUILD = HERE / "build"
BUILD.mkdir(exist_ok=True)
S1 = json.loads((REPO / "docs/evidence/phase04a/s1-result.json").read_text())
TH = np.array(S1["grid_axes"]["theta"])
PH = np.array(S1["grid_axes"]["phi"])
RES = np.array(S1["grid_residual"])  # [theta, phi], prediction - truth


def truth(t, p):
    return 0.4 * np.exp(-((t - 0.2) ** 2) / (2 * 0.4**2)) * np.exp(-((p + 0.2) ** 2) / (2 * 0.4**2))


T, P = np.meshgrid(TH, PH, indexing="ij")
PRED = truth(T, P) + RES
assert abs(np.abs(RES).mean() - S1["grid_mae"]) < 1e-15
PHI400 = np.linspace(-1, 1, 400)


def rate(t):
    return float(np.mean(truth(t, PHI400)))


TRACE = S1["ivr_trace"]


def png_uri(rgb):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colormap(values, vmin, vmax, name="viridis"):
    import matplotlib

    cm = matplotlib.colormaps[name]
    return (cm(np.clip((values - vmin) / (vmax - vmin), 0, 1))[..., :3] * 255).astype(np.uint8)


def title(c, eyebrow, text, t0=0.0):
    with c.anim(t0, 0.5, "left"):
        c.text(80, 104, eyebrow, 24, 700, VIOLET, ls=5)
        c.text(80, 176, text, 56, 700, INK)


def colorbar(c, x, y, h, vmin, vmax, ticks, label, name="viridis"):
    grad = colormap(np.linspace(vmax, vmin, 256)[:, None].repeat(8, 1), vmin, vmax, name)
    c.add(
        f'<image href="{png_uri(grad)}" x="{x}" y="{y}" width="18" height="{h}" preserveAspectRatio="none"/>'  # noqa: E501
    )
    c.add(
        f'<rect x="{x}" y="{y}" width="18" height="{h}" fill="none" stroke="{INK}" stroke-opacity="0.5" stroke-width="1.2"/>'  # noqa: E501
    )
    for v, lab in ticks:
        ty = y + (vmax - v) / (vmax - vmin) * h
        c.add(
            f'<line x1="{x + 18}" y1="{ty:.1f}" x2="{x + 25}" y2="{ty:.1f}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
        )
        c.text(x + 31, ty + 7, lab, 20, 400, INK)
    c.text(x, y - 16, label, 19, 500, MUTED)


# ============================================================================ scene 1: CNP
def scene_cnp():
    c = Canvas()
    c.background(
        [
            (450, 520, 520, 300, TEAL_L, 0.5),
            (1400, 520, 520, 330, VIOLET_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    title(
        c,
        "EPISODE 1 · CONDITIONAL NEURAL PROCESS",
        "From one trial's events to event probabilities",
    )

    # --- context: one simulation trial at theta = 0.2 (illustrative draw from the known probability)  # noqa: E501
    CX0, CX1, CY = 110, 590, 392
    with c.anim(0.4, 0.5, "fade"):
        c.text(CX0, 262, "One simulation trial  ·  θ = 0.2", 26, 700, INK)
        c.text(CX0, 294, "context events: condition φ and outcome", 21, 400, MUTED)
        c.add(
            f'<line x1="{CX0}" y1="{CY + 70}" x2="{CX1}" y2="{CY + 70}" stroke="{INK}" stroke-opacity="0.35" stroke-width="2"/>'  # noqa: E501
        )
        for v, lab in [(-1, "−1"), (0, "0"), (1, "1")]:
            x = CX0 + (v + 1) / 2 * (CX1 - CX0)
            c.add(
                f'<line x1="{x}" y1="{CY + 70}" x2="{x}" y2="{CY + 77}" stroke="{INK}" stroke-opacity="0.5" stroke-width="1.5"/>'  # noqa: E501
            )
            c.text(x, CY + 102, lab, 20, 400, INK, "middle")
        c.text(CX1 + 12, CY + 102, "φ", 22, 700, MUTED)
        c.text(CX0 - 14, CY - 22, "1", 20, 700, TEAL, "end")
        c.text(CX0 - 14, CY + 36, "0", 20, 700, MUTED, "end")
    rng = random.Random(20261202)
    with c.anim(0.7, 0.8, "wipe"):
        for _ in range(64):
            p = rng.uniform(-1, 1)
            x = CX0 + (p + 1) / 2 * (CX1 - CX0)
            if rng.random() < float(truth(0.2, p)):
                c.add(
                    f'<circle cx="{x:.1f}" cy="{CY - 28 + rng.uniform(-4, 4):.1f}" r="6.5" fill="{TEAL}"/>'  # noqa: E501
                )
            else:
                c.add(
                    f'<circle cx="{x:.1f}" cy="{CY + 30 + rng.uniform(-4, 4):.1f}" r="5" fill="none" stroke="{INK}" stroke-opacity="0.35" stroke-width="1.8"/>'  # noqa: E501
                )
    with c.anim(0.9, 0.4, "fade"):
        c.text(CX0, CY + 140, "illustrative draw from the known S1 probability", 18, 400, MUTED)

    # --- encoder -> average -> trial summary -> decoder(+ target phi) -> probability
    SY = 640
    nodes = [(170, "encode", "each event", TEAL), (420, "average", "trial summary", VIOLET)]
    with c.anim(1.4, 0.5, "draw"):
        c.arrow(
            f"M{(CX0 + CX1) / 2},{CY + 160} L{(CX0 + CX1) / 2},{SY - 50}", TEAL, 3.5, opacity=0.7
        )
    for k, (x, a, b, col) in enumerate(nodes):
        with c.anim(1.6 + 0.3 * k, 0.4, "pop"):
            c.add(
                f'<rect x="{x}" y="{SY - 40}" width="200" height="80" rx="20" fill="#fff" stroke="{col}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
            )
            c.text(x + 100, SY - 4, a, 25, 700, col, "middle")
            c.text(x + 100, SY + 26, b, 19, 400, MUTED, "middle")
    with c.anim(1.75, 0.3, "draw"):
        c.arrow(f"M{372},{SY} L{414},{SY}", VIOLET, 3.5, opacity=0.7)
    DX = 420
    with c.anim(2.2, 0.4, "draw"):
        c.arrow(f"M{DX + 100},{SY + 42} L{DX + 100},{SY + 118}", VIOLET, 3.5, opacity=0.7)
    with c.anim(2.4, 0.4, "pop"):
        c.add(
            f'<rect x="{DX - 60}" y="{SY + 124}" width="320" height="80" rx="20" fill="{VIOLET}" filter="url(#shadow)"/>'  # noqa: E501
        )
        c.text(DX + 100, SY + 160, "decode", 25, 700, "#fff", "middle")
        c.text(DX + 100, SY + 190, "summary + target event's φ", 19, 400, "#e6e3f5", "middle")
        c.pill(110, SY + 164, "target φ", 22, INK, "#fff", stroke=FAINT, weight=500, h=44)
        c.arrow(
            f"M{110 + measure('target φ', 22, 500) + 44},{SY + 164} L{DX - 66},{SY + 164}",
            INK,
            3,
            opacity=0.5,
        )

    # --- right: CNP estimate over the evaluation grid (truth + saved residual)
    MX, MY, MS = 1120, 262, 520
    img = colormap(PRED[:, ::-1].T, 0.0, 0.4)  # rows = phi descending, cols = theta ascending
    with c.anim(2.8, 0.4, "draw"):
        c.arrow(
            f"M{DX + 266},{SY + 164} C{880},{SY + 164} {940},{MY + MS * 0.68} {MX - 60},{MY + MS * 0.68}",  # noqa: E501
            VIOLET,
            3.5,
            opacity=0.7,
        )
    with c.anim(3.0, 0.9, "wipe"):
        c.text(MX, MY - 22, "CNP estimate of event probability", 26, 700, INK)
        c.add(
            f'<image href="{png_uri(img)}" x="{MX}" y="{MY}" width="{MS}" height="{MS}" preserveAspectRatio="none" style="image-rendering:auto"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{MX}" y="{MY}" width="{MS}" height="{MS}" fill="none" stroke="{INK}" stroke-opacity="0.6" stroke-width="1.5"/>'  # noqa: E501
        )
        for v, lab in [(-1, "−1"), (0, "0"), (1, "1")]:
            x = MX + (v + 1) / 2 * MS
            y = MY + (1 - (v + 1) / 2) * MS
            c.add(
                f'<line x1="{x}" y1="{MY + MS}" x2="{x}" y2="{MY + MS + 7}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.text(x, MY + MS + 32, lab, 20, 400, INK, "middle")
            c.add(
                f'<line x1="{MX - 7}" y1="{y}" x2="{MX}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.text(MX - 12, y + 7, lab, 20, 400, INK, "end")
        c.text(MX + MS / 2, MY + MS + 62, "design setting θ", 21, 500, MUTED, "middle")
        c.text(MX - 12, MY - 22, "φ", 24, 700, MUTED, "end")
        x02 = MX + (0.2 + 1) / 2 * MS
        c.add(
            f'<line x1="{x02}" y1="{MY}" x2="{x02}" y2="{MY + MS}" stroke="#fff" stroke-opacity="0.85" stroke-width="2" stroke-dasharray="6 7"/>'  # noqa: E501
        )
        c.text(x02 + 8, MY + 28, "θ = 0.2 trial", 18, 700, "#ffffff")
        colorbar(
            c,
            MX + MS + 28,
            MY,
            MS,
            0.0,
            0.4,
            [(0.4, "0.4"), (0.3, "0.3"), (0.2, "0.2"), (0.1, "0.1"), (0.0, "0")],
            "",
        )
        c.text(MX + MS + 28, MY - 22, "probability", 19, 500, MUTED)
    with c.anim(3.9, 0.4, "pop"):
        c.pill(
            MX,
            MY + MS + 110,
            f"grid error {S1['grid_mae']:.4f}",
            23,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=46,
        )
        c.text(
            MX + measure(f"grid error {S1['grid_mae']:.4f}", 23, 700) + 52,
            MY + MS + 118,
            "= mean |estimate − known probability|",
            21,
            400,
            MUTED,
        )
    c.check()
    return c


# ============================================================================ scene 2: MFGP -> IVR
def scene_mfgp():
    c = Canvas()
    c.background(
        [
            (420, 540, 480, 330, VIOLET_L, 0.45),
            (1350, 480, 600, 330, CORAL_L, 0.35),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    title(c, "EPISODE 1 · MFGP → ACTIVE LEARNING", "Three levels of evidence, one rate curve")
    levels = [
        ("fewer events", "CNP average", "80 settings × 64 events", 80, TEAL),
        ("more events", "CNP average", "8 settings × 128 events", 8, TEAL),
        ("observed", "target-event fraction", "same 8 settings", 8, AMBER),
    ]
    LX, LY = 100, 300
    for k, (tag, name, detail, n, col) in enumerate(levels):
        y = LY + k * 142
        with c.anim(0.4 + 0.3 * k, 0.45, "left"):
            c.add(
                f'<rect x="{LX}" y="{y - 8}" width="520" height="116" rx="20" fill="#fff" fill-opacity="0.85" stroke="{FAINT}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.pill(LX + 20, y + 26, tag, 18, "#fff", col, weight=700, h=32, op=1)
            c.text(LX + 20 + measure(tag, 18, 700) + 50, y + 33, name, 24, 700, INK)
            c.text(LX + 20, y + 84, detail, 21, 400, MUTED)
            r = 2.6 if n == 80 else 6
            xs = [LX + 300 + i * (200 / (n - 1)) for i in range(n)] if n > 1 else []
            for x in xs:
                c.add(
                    f'<circle cx="{x:.1f}" cy="{y + 78}" r="{r}" fill="{col}" fill-opacity="{0.55 if n == 80 else 0.9}"/>'  # noqa: E501
                )
    with c.anim(1.3, 0.4, "fade"):
        c.text(
            LX,
            LY + 3 * 142 + 14,
            "three summaries from one simulator · dot spacing schematic",
            18,
            400,
            MUTED,
        )
    GX, GY = 700, LY + 142 + 50
    with c.anim(1.4, 0.5, "draw"):
        for k in range(3):
            y = LY + k * 142 + 50
            c.add(
                f'<path d="M{LX + 524},{y} C{GX - 40},{y} {GX - 60},{GY} {GX - 8},{GY}" fill="none" stroke="{VIOLET}" stroke-opacity="0.5" stroke-width="3"/>'  # noqa: E501
            )
    with c.anim(1.7, 0.4, "pop"):
        c.add(
            f'<rect x="{GX}" y="{GY - 52}" width="150" height="104" rx="24" fill="{VIOLET}" filter="url(#shadow)"/>'  # noqa: E501
        )
        c.text(GX + 75, GY - 6, "MFGP", 30, 700, "#fff", "middle")
        c.text(GX + 75, GY + 26, "rate + uncertainty", 17, 400, "#e6e3f5", "middle")

    # --- rate panel: analytic known rate; saved IVR picks
    PX0, PX1, PY0, PY1 = 980, 1800, 270, 640
    rmax = 0.2

    def tx(t):
        return PX0 + (t + 1) / 2 * (PX1 - PX0)

    def ty(r):
        return PY1 - r / rmax * (PY1 - PY0)

    with c.anim(1.9, 0.4, "draw"):
        c.arrow(f"M{GX + 154},{GY} L{PX0 - 30},{GY}", VIOLET, 3.5, opacity=0.6)
    with c.anim(2.0, 0.5, "fade"):
        c.add(
            f'<line x1="{PX0}" y1="{PY1}" x2="{PX1}" y2="{PY1}" stroke="{INK}" stroke-opacity="0.45" stroke-width="2"/>'  # noqa: E501
        )
        c.add(
            f'<line x1="{PX0}" y1="{PY0}" x2="{PX0}" y2="{PY1}" stroke="{INK}" stroke-opacity="0.45" stroke-width="2"/>'  # noqa: E501
        )
        for v, lab in [(-1, "−1"), (-0.5, "−0.5"), (0, "0"), (0.5, "0.5"), (1, "1")]:
            c.text(tx(v), PY1 + 30, lab, 20, 400, INK, "middle")
        c.text(PX1, PY1 + 62, "design setting θ", 21, 500, MUTED, "end")
        for r_, lab in [(0, "0"), (0.1, "0.1"), (0.2, "0.2")]:
            c.text(PX0 - 24, ty(r_) + 7, lab, 20, 400, INK, "end")
        c.text(PX0, PY0 - 24, "rate", 21, 500, MUTED)
    pts = " L".join(f"{tx(t):.1f},{ty(rate(t)):.1f}" for t in np.linspace(-1, 1, 161))
    with c.anim(2.3, 0.9, "wipe"):
        c.add(
            f'<path d="M{pts}" fill="none" stroke="{INK}" stroke-width="4" stroke-dasharray="10 8" stroke-linecap="round"/>'  # noqa: E501
        )
        kw = measure("known rate (analytic truth)", 20, 500) + 36
        c.pill(
            PX1 - kw,
            ty(0.0) - 30,
            "known rate (analytic truth)",
            20,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=40,
        )
    for k, step in enumerate(TRACE):
        t = step["theta"][0]
        with c.anim(3.3 + 0.35 * k, 0.4, "drop"):
            c.add(
                f'<line x1="{tx(t):.1f}" y1="{PY0 + 30}" x2="{tx(t):.1f}" y2="{PY1}" stroke="{CORAL}" stroke-width="3" stroke-dasharray="2 8" stroke-linecap="round"/>'  # noqa: E501
            )
            c.add(
                f'<circle cx="{tx(t):.1f}" cy="{PY1}" r="13" fill="{CORAL}" stroke="#fff" stroke-width="3"/>'  # noqa: E501
            )
            c.circle_num(tx(t), PY0 + 14, str(k + 1), CORAL, r=18, size=20)
            lab = f"θ = {t:.2f}".replace("-", "−")
            c.text(tx(t) + 26, PY0 + 22, lab, 20, 700, CORAL)
    with c.anim(3.3, 0.4, "fade"):
        c.text(PX1, PY0 - 24, "next simulations chosen by IVR (saved run)", 20, 700, CORAL, "end")

    # --- saved predictive-variance trace
    BX, BY, BH = 980, 790, 92
    vals = [TRACE[0]["before"]] + [s["after"] for s in TRACE]
    with c.anim(4.5, 0.5, "rise"):
        c.text(BX, BY - 38, "saved predictive-variance trace", 22, 700, INK)
        c.text(
            BX + 352,
            BY - 38,
            "(includes observation noise; not the selection criterion)",
            18,
            400,
            MUTED,
        )
        for k, v in enumerate(vals):
            x = BX + k * 170
            h = v / vals[0] * BH
            c.add(
                f'<rect x="{x}" y="{BY + 10 + BH - h:.1f}" width="96" height="{h:.1f}" rx="8" fill="{VIOLET}" fill-opacity="{0.35 + 0.15 * k}"/>'  # noqa: E501
            )
            c.text(x + 48, BY + 10 + BH - h - 10, f"{v:.5f}", 18, 500, INK, "middle")
            c.text(
                x + 48,
                BY + BH + 34,
                "start" if k == 0 else f"after pick {k}",
                18,
                400,
                MUTED,
                "middle",
            )
        drop = 1 - vals[-1] / vals[0]
        c.pill(
            BX + 4 * 170 + 10,
            BY + 30,
            f"−{drop * 100:.0f}%",
            26,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=50,
        )
        c.text(BX + 4 * 170 + 10, BY + 92, "less uncertainty,", 20, 500, VIOLET)
        c.text(BX + 4 * 170 + 10, BY + 118, "not proven accuracy", 20, 500, VIOLET)
    c.check()
    return c


# ============================================================================ scene 3: LAr count
def scene_count():
    c = Canvas()
    c.background(
        [
            (500, 520, 560, 320, AMBER_L, 0.5),
            (1400, 540, 560, 300, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    title(c, "EPISODE 2 · WHAT THE PILOT COUNTS", "Hit records are not detected photons")
    with c.anim(0.3, 0.4, "fade"):
        c.pill(
            80,
            236,
            "illustration, not a measured voxel",
            19,
            AMBER,
            "#fff",
            stroke=AMBER,
            weight=700,
            h=38,
            padx=24,
        )
    COLS = [(380, "optical-hit records"), (900, "detection label"), (1180, "")]
    with c.anim(0.5, 0.4, "fade"):
        c.text(COLS[0][0], 320, COLS[0][1], 22, 700, MUTED, "middle")
        c.text(COLS[1][0], 320, COLS[1][1], 22, 700, MUTED, "middle")
    rows = [2, 0, 1]
    for k, n in enumerate(rows):
        y = 400 + k * 120
        with c.anim(0.7 + 0.25 * k, 0.4, "left"):
            c.add(f'<circle cx="130" cy="{y}" r="26" fill="{AMBER}"/>')
            c.add(
                f'<path d="M{114},{y + 2} q4,-10 8,0 t8,0 t8,0 M{136},{y - 5} L{142},{y + 2} L{135},{y + 8}" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
            )
            c.text(172, y + 8, f"photon {k + 1}", 24, 500, INK)
            for r in range(max(n, 0)):
                x = COLS[0][0] - (n - 1) * 34 + r * 68
                c.add(
                    f'<rect x="{x - 26}" y="{y - 24}" width="52" height="48" rx="10" fill="#fff" stroke="{AMBER}" stroke-width="2.5"/>'  # noqa: E501
                )
                c.add(
                    f'<path d="M{x - 10},{y - 8} H{x + 10} M{x - 10},{y} H{x + 10} M{x - 10},{y + 8} H{x + 4}" stroke="{AMBER}" stroke-width="2.5" stroke-linecap="round"/>'  # noqa: E501
                )
            if n == 0:
                c.text(COLS[0][0], y + 8, "none", 22, 400, MUTED, "middle")
            c.text(COLS[0][0] + 130, y + 8, f"{n} record{'s' if n != 1 else ''}", 20, 400, MUTED)
        with c.anim(1.6 + 0.25 * k, 0.4, "draw"):
            c.arrow(f"M{COLS[0][0] + 240},{y} L{COLS[1][0] - 60},{y}", INK, 3, opacity=0.4)
        with c.anim(1.8 + 0.25 * k, 0.4, "pop"):
            lab = 1 if n > 0 else 0
            col = TEAL if lab else FAINT
            c.add(
                f'<rect x="{COLS[1][0] - 44}" y="{y - 32}" width="88" height="64" rx="16" fill="{col if lab else "#fff"}" stroke="{col}" stroke-width="3"/>'  # noqa: E501
            )
            c.text(COLS[1][0], y + 13, str(lab), 34, 700, "#fff" if lab else MUTED, "middle")
    with c.anim(2.7, 0.4, "fade"):
        c.add(
            f'<path d="M{COLS[1][0] + 70},{372} C{COLS[1][0] + 110},{372} {COLS[1][0] + 110},{628} {COLS[1][0] + 70},{628}" fill="none" stroke="{INK}" stroke-opacity="0.4" stroke-width="3"/>'  # noqa: E501
        )
    with c.anim(2.9, 0.5, "pop"):
        SX, SY = 1180, 400
        c.add(
            f'<rect x="{SX}" y="{SY - 60}" width="560" height="240" rx="26" fill="#fff" stroke="{TEAL}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(SX + 40, SY + 4, "k = 2 detected photons", 32, 700, TEAL)
        c.text(SX + 40, SY + 54, "N = 3 simulated photons", 28, 500, INK)
        c.text(SX + 40, SY + 112, "observed fraction  k / N = 2/3", 26, 500, INK)
        c.text(SX + 40, SY + 150, "3 hit records, but 2 detected photons", 20, 400, MUTED)
    with c.anim(3.6, 0.5, "rise"):
        y = 800
        c.add(
            f'<rect x="80" y="{y - 52}" width="1760" height="132" rx="24" fill="{TEAL_L}" fill-opacity="0.5" stroke="{TEAL}" stroke-opacity="0.5" stroke-width="2"/>'  # noqa: E501
        )
        c.text(112, y - 14, "SAME RULE IN THE REAL DEVELOPMENT PILOT", 17, 700, TEAL, ls=2)
        x = 112
        for big, small in [
            ("96,000 photons → 123 detected", "64 training voxels"),
            (
                "160,000 photons → 191 detected",
                "32 high-fidelity check voxels · ≈1.19 per thousand",
            ),
        ]:
            c.text(x, y + 30, big, 28, 700, INK)
            c.text(x, y + 62, small, 20, 400, MUTED)
            x += 860
    c.check()
    return c


SCENES = {"science-cnp": scene_cnp, "science-mfgp": scene_mfgp, "science-count": scene_count}

if __name__ == "__main__":
    for stem, fn in SCENES.items():
        svg = fn().svg()
        (BUILD / f"{stem}.html").write_text(
            page(
                f'<div class="scene" id="s">{svg}</div>',
                "window.renderAt = t => { animate(document.getElementById('s'), t, false); return frame(); };",  # noqa: E501
            )
        )
        print("wrote", (BUILD / f"{stem}.html").relative_to(REPO))
