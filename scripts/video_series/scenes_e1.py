"""Episode 1 scenes: Surrogate Modelling and Optimization (S1 example).

Each builder receives `bt`, the scene-local start time of every narration beat, so visuals
reveal with the words. Data sources are documented in plots.py; illustrative elements are
labelled on screen.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from plots import gp_panel, map_image, png_uri, red_markers, s1, s1_rate, s1_truth
from style import (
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
)

HERE = Path(__file__).resolve().parent


def header(c, eyebrow, title, t0=0.0):
    with c.anim(t0, 0.5, "left"):
        c.text(80, 104, eyebrow, 24, 700, VIOLET, ls=5)
        c.text(80, 176, title, 54, 700, INK)


def axes_box(c, x, y, w, h, xt, yt, xlabel, ylabel, ylabel_top=True):
    """Frame + ticks for a plot area. xt/yt: [(pixel offset, label)]."""
    c.add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{INK}" stroke-opacity="0.55" stroke-width="1.5"/>'  # noqa: E501
    )
    for px, lab in xt:
        c.add(
            f'<line x1="{x + px:.1f}" y1="{y + h}" x2="{x + px:.1f}" y2="{y + h + 7}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
        )
        c.text(x + px, y + h + 31, lab, 20, 400, INK, "middle")
    for py, lab in yt:
        c.add(
            f'<line x1="{x - 7}" y1="{y + py:.1f}" x2="{x}" y2="{y + py:.1f}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
        )
        c.text(x - 12, y + py + 7, lab, 20, 400, INK, "end")
    if xlabel:
        c.text(x + w, y + h + 62, xlabel, 21, 500, MUTED, "end")
    if ylabel:
        c.text(x, y - 16, ylabel, 21, 500, MUTED)


def colorbar(c, x, y, h, vmin, vmax, ticks, cmap):
    grad = np.linspace(vmax, vmin, 256)[:, None].repeat(8, 1)
    from plots import colormap

    c.add(
        f'<image href="{png_uri(colormap(grad, vmin, vmax, cmap))}" x="{x}" y="{y}" width="18" height="{h}" preserveAspectRatio="none"/>'  # noqa: E501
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


def legend(c, x, y, items, size=21, gap=34):
    """Horizontal legend: items (kind, colour, label); kind in line|dash|band|dot|cross|star."""
    for kind, col, lab in items:
        if kind == "line":
            c.add(
                f'<line x1="{x}" y1="{y - 7}" x2="{x + 34}" y2="{y - 7}" stroke="{col}" stroke-width="4" stroke-linecap="round"/>'  # noqa: E501
            )
        elif kind == "dash":
            c.add(
                f'<line x1="{x}" y1="{y - 7}" x2="{x + 34}" y2="{y - 7}" stroke="{col}" stroke-width="3.5" stroke-dasharray="7 5"/>'  # noqa: E501
            )
        elif kind == "band":
            c.add(
                f'<rect x="{x}" y="{y - 18}" width="34" height="22" rx="4" fill="{col}" fill-opacity="0.45"/>'  # noqa: E501
            )
        elif kind == "dot":
            c.add(f'<circle cx="{x + 17}" cy="{y - 7}" r="7" fill="{col}"/>')
        elif kind == "cross":
            c.add(
                f'<path d="M{x + 10},{y - 14} l14,14 M{x + 24},{y - 14} l-14,14" stroke="{col}" stroke-width="3.5" stroke-linecap="round"/>'  # noqa: E501
            )
        elif kind == "star":
            c.add(
                f'<path d="M{x + 17},{y - 19} l4,9 10,1 -8,6 3,10 -9,-6 -9,6 3,-10 -8,-6 10,-1 z" fill="{col}"/>'  # noqa: E501
            )
        x += 44 + c.text(x + 44, y, lab, size, 500, INK) + gap
    return x


# ----------------------------------------------------------------------------- cover
def e1_cover(bt, length):
    svg = (HERE / "build" / "cover.svg").read_text()  # approved cover (cover.py), own reveal timing
    return svg


# ----------------------------------------------------------------------------- events and rates
def e1_events(bt, length):
    _d = s1()
    c = Canvas()
    c.background(
        [
            (420, 560, 520, 320, TEAL_L, 0.5),
            (1400, 520, 560, 300, VIOLET_L, 0.45),
            (300, 160, 420, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 1 · A KNOWN PROBLEM", "Events, event probability and rate", bt[0])
    MX, MY, MS = 170, 290, 470
    th = np.linspace(-1, 1, 121)
    T, P = np.meshgrid(th, th, indexing="ij")
    with c.anim(bt[1], 0.5, "fade"):
        axes_box(
            c,
            MX,
            MY,
            MS,
            MS,
            [(0, "−1"), (MS / 2, "0"), (MS, "1")],
            [(0, "1"), (MS / 2, "0"), (MS, "−1")],
            "design setting θ  (one per trial)",
            None,
        )
        c.text(MX - 12, MY - 16, "event condition φ", 21, 500, MUTED)
    with c.anim(bt[2], 0.9, "wipe"):
        c.add(
            f'<image href="{png_uri(map_image(s1_truth(T, P), 0, 0.4, "viridis"))}" x="{MX}" y="{MY}" width="{MS}" height="{MS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        colorbar(c, MX + MS + 24, MY, MS, 0, 0.4, [(0.4, "0.4"), (0.2, "0.2"), (0, "0")], "viridis")
    px, py = MX + (0.2 + 1) / 2 * MS, MY + (1 - (-0.2 + 1) / 2) * MS
    with c.anim(bt[2] + 1.6, 0.4, "pop"):
        c.add(f'<circle cx="{px}" cy="{py}" r="10" fill="none" stroke="#fff" stroke-width="3"/>')
        c.pill(
            MX + 24,
            py + 78,
            "peak 0.4 at θ 0.2, φ −0.2",
            20,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=40,
        )
    # coin flips: events of one trial at theta = 0.2 (illustrative draw)
    rng = random.Random(7)
    with c.anim(bt[3], 0.6, "fade"):
        cx = MX + MS + 140
        c.text(cx, MY + 8, "one trial's events", 21, 700, INK)
        c.text(cx, MY + 36, "illustrative draw", 18, 400, MUTED)
        for k in range(14):
            p = rng.uniform(-1, 1)
            y = MY + 70 + k * 25
            hit = rng.random() < float(s1_truth(0.2, p))
            c.add(
                f'<circle cx="{cx + 12}" cy="{y}" r="7" fill="{TEAL if hit else "#fff"}" stroke="{TEAL if hit else MUTED}" stroke-width="2"/>'  # noqa: E501
            )
            c.text(
                cx + 30, y + 7, "1" if hit else "0", 20, 700, TEAL if hit else MUTED, check=False
            )
    with c.anim(bt[4], 0.4, "pop"):
        c.pill(
            MX,
            MY + MS + 100,
            "event probability depends on θ and φ",
            22,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=46,
        )
    # rate panel
    RX, RY, RW, RH = 1110, 330, 690, 380
    rmax = 0.2
    with c.anim(bt[5], 0.5, "fade"):
        axes_box(
            c,
            RX,
            RY,
            RW,
            RH,
            [(0, "−1"), (RW / 2, "0"), (RW, "1")],
            [(RH, "0"), (RH / 2, "0.1"), (0, "0.2")],
            "design setting θ",
            "rate",
        )
        c.arrow(
            f"M{MX + MS + 290},{RY + RH * 0.78} L{RX - 70},{RY + RH * 0.78}", VIOLET, 4, opacity=0.6
        )
        c.text(
            (MX + MS + 290 + RX - 70) / 2,
            RY + RH * 0.78 - 18,
            "average over φ",
            21,
            700,
            VIOLET,
            "middle",
        )
    pts = " L".join(
        f"{RX + (t + 1) / 2 * RW:.1f},{RY + RH - s1_rate(t) / rmax * RH:.1f}"
        for t in np.linspace(-1, 1, 161)
    )
    with c.anim(bt[5] + 0.6, 1.0, "wipe"):
        c.add(
            f'<path d="M{pts}" fill="none" stroke="{VIOLET}" stroke-width="5" stroke-linecap="round"/>'  # noqa: E501
        )
    with c.anim(bt[6], 0.4, "pop"):
        c.pill(
            RX,
            RY + RH + 100,
            "rate: what a design decision needs",
            22,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=46,
        )
    return c


# ----------------------------------------------------------------------------- CNP
def e1_cnp(bt, length):
    d = s1()
    c = Canvas()
    c.background(
        [
            (450, 520, 520, 300, TEAL_L, 0.5),
            (1400, 520, 520, 330, VIOLET_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(
        c,
        "EPISODE 1 · CONDITIONAL NEURAL PROCESS (CNP)",
        "From one trial's events to event probabilities",
        bt[0],
    )
    CX0, CX1, CY = 110, 590, 380
    with c.anim(bt[1], 0.5, "fade"):
        c.text(CX0, 262, "context: one trial's labelled events, θ = 0.2", 25, 700, INK)
        c.add(
            f'<line x1="{CX0}" y1="{CY + 64}" x2="{CX1}" y2="{CY + 64}" stroke="{INK}" stroke-opacity="0.35" stroke-width="2"/>'  # noqa: E501
        )
        for v, lab in [(-1, "−1"), (0, "0"), (1, "1")]:
            x = CX0 + (v + 1) / 2 * (CX1 - CX0)
            c.text(x, CY + 96, lab, 20, 400, INK, "middle")
        c.text(CX1 + 14, CY + 96, "φ", 22, 700, MUTED)
        c.text(CX0 - 14, CY - 24, "1", 20, 700, TEAL, "end")
        c.text(CX0 - 14, CY + 34, "0", 20, 700, MUTED, "end")
        c.text(CX0, CY + 128, "illustrative draw from the known probability", 18, 400, MUTED)
    rng = random.Random(20261202)
    with c.anim(bt[1] + 0.4, 0.8, "wipe"):
        for _ in range(64):
            p = rng.uniform(-1, 1)
            x = CX0 + (p + 1) / 2 * (CX1 - CX0)
            if rng.random() < float(s1_truth(0.2, p)):
                c.add(
                    f'<circle cx="{x:.1f}" cy="{CY - 30 + rng.uniform(-4, 4):.1f}" r="6.5" fill="{TEAL}"/>'  # noqa: E501
                )
            else:
                c.add(
                    f'<circle cx="{x:.1f}" cy="{CY + 28 + rng.uniform(-4, 4):.1f}" r="5" fill="none" stroke="{INK}" stroke-opacity="0.35" stroke-width="1.8"/>'  # noqa: E501
                )
    with c.anim(bt[6], 0.4, "pop"):
        c.pill(
            CX0 + measure("context: one trial's labelled events, θ = 0.2", 25, 700) * 1.06 + 30,
            254,
            "outcomes are inputs here",
            18,
            "#fff",
            TEAL,
            weight=700,
            h=32,
            op=1,
        )
    SY = 640
    with c.anim(bt[2], 0.4, "draw"):
        c.arrow(
            f"M{(CX0 + CX1) / 2},{CY + 146} L{(CX0 + CX1) / 2},{SY - 48}", TEAL, 3.5, opacity=0.7
        )
    for k, (x, a, b, col) in enumerate(
        [(170, "encode", "each event", TEAL), (420, "average", "trial summary", VIOLET)]
    ):
        with c.anim(bt[2] + 0.5 + 1.2 * k, 0.4, "pop"):
            c.add(
                f'<rect x="{x}" y="{SY - 40}" width="200" height="80" rx="20" fill="#fff" stroke="{col}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
            )
            c.text(x + 100, SY - 4, a, 25, 700, col, "middle")
            c.text(x + 100, SY + 26, b, 19, 400, MUTED, "middle")
    with c.anim(bt[2] + 1.4, 0.3, "draw"):
        c.arrow(f"M{372},{SY} L{414},{SY}", VIOLET, 3.5, opacity=0.7)
    DX = 420
    with c.anim(bt[3], 0.4, "draw"):
        c.arrow(f"M{DX + 100},{SY + 42} L{DX + 100},{SY + 118}", VIOLET, 3.5, opacity=0.7)
    with c.anim(bt[3] + 0.3, 0.4, "pop"):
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
    with c.anim(bt[4], 0.4, "pop"):
        c.pill(
            110,
            SY + 260,
            "trained on 0/1 outcomes · 500 steps",
            21,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=42,
        )

    # map: first the theta = 0.2 column this trial predicts, then every trial's theta
    MX, MY, MS = 1150, 262, 500
    est = map_image(d["estimate"], 0, 0.4, "viridis")
    x02 = MX + (0.2 + 1) / 2 * MS
    col = int(round((0.2 + 1) / 2 * (len(d["theta"]) - 1)))
    with c.anim(bt[3] + 1.0, 0.5, "fade"):
        axes_box(
            c,
            MX,
            MY,
            MS,
            MS,
            [(0, "−1"), (MS / 2, "0"), (MS, "1")],
            [(0, "1"), (MS / 2, "0"), (MS, "−1")],
            "design setting θ",
            None,
        )
        c.text(MX - 12, MY - 16, "φ", 24, 700, MUTED, "end")
        c.text(MX, MY - 16, "CNP estimate of event probability", 24, 700, INK)
        c.arrow(f"M{DX + 266},{SY + 164} L{MX - 90},{SY + 164}", VIOLET, 3.5, opacity=0.7)
        c.text(DX + 290, SY + 150, "probabilities along θ = 0.2", 20, 700, VIOLET)
    with c.anim(bt[3] + 1.6, 0.6, "fade"):
        c.add(
            f'<image href="{png_uri(est[:, col - 1 : col + 2])}" x="{x02 - 6}" y="{MY}" width="12" height="{MS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
    with c.anim(bt[3] + 3.2, 1.2, "fade"):
        c.add(
            f'<image href="{png_uri(est)}" x="{MX}" y="{MY}" width="{MS}" height="{MS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        c.add(
            f'<line x1="{x02}" y1="{MY}" x2="{x02}" y2="{MY + MS}" stroke="#fff" stroke-opacity="0.85" stroke-width="2" stroke-dasharray="6 7"/>'  # noqa: E501
        )
        colorbar(c, MX + MS + 26, MY, MS, 0, 0.4, [(0.4, "0.4"), (0.2, "0.2"), (0, "0")], "viridis")
    with c.anim(bt[3] + 3.6, 0.4, "pop"):
        c.pill(
            x02 + 14,
            MY + 36,
            "repeat for each trial's θ",
            19,
            INK,
            "#fff",
            stroke=FAINT,
            weight=700,
            h=36,
        )
    # check against the known truth: grid error, then the residual map
    with c.anim(bt[8], 0.4, "pop"):
        c.pill(
            MX,
            MY + MS + 104,
            f"grid error {d['grid_mae']:.4f}",
            23,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=46,
        )
        c.text(
            MX + measure(f"grid error {d['grid_mae']:.4f}", 23, 700) + 76,
            MY + MS + 112,
            "mean |estimate − known|",
            21,
            400,
            MUTED,
        )
    with c.anim(bt[9], 0.8, "fade"):
        c.add(
            f'<rect x="{MX - 2}" y="{MY - 50}" width="{MS + 140}" height="{MS + 66}" fill="#f6f4ef"/>'  # noqa: E501
        )
        c.text(MX, MY - 16, "residual = estimate − known", 24, 700, INK)
        c.add(
            f'<image href="{png_uri(map_image(d["residual"], -0.04, 0.04, "RdBu_r"))}" x="{MX}" y="{MY}" width="{MS}" height="{MS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{MX}" y="{MY}" width="{MS}" height="{MS}" fill="none" stroke="{INK}" stroke-opacity="0.55" stroke-width="1.5"/>'  # noqa: E501
        )
        colorbar(
            c,
            MX + MS + 26,
            MY,
            MS,
            -0.04,
            0.04,
            [(0.04, "+0.04"), (0, "0"), (-0.04, "−0.04")],
            "RdBu_r",
        )
    return c


# ----------------------------------------------------------------------------- MFGP
def gp_plot(c, name, x, y, w, t_img, t_ticks):
    g = gp_panel(name)
    sw, sh = g["size"]
    s = w / sw
    h = sh * s
    with c.anim(t_ticks, 0.4, "fade"):
        axes_box(
            c,
            x,
            y,
            w,
            h,
            [
                (px * s, lab)
                for lab, px in [
                    ("−1", g["x"][-1]),
                    ("−0.5", g["x"][-0.5]),
                    ("0", g["x"][0]),
                    ("0.5", g["x"][0.5]),
                    ("1", g["x"][1]),
                ]
            ],
            [(g["y"][v] * s, lab) for v, lab in [(0.0, "0"), (0.1, "0.1"), (0.2, "0.2")]],
            "design setting θ",
            "rate",
        )
    with c.anim(t_img, 1.0, "wipe"):
        c.add(
            f'<image href="{png_uri(g["image"])}" x="{x}" y="{y}" width="{w}" height="{h:.1f}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h:.1f}" fill="none" stroke="{INK}" stroke-opacity="0.55" stroke-width="1.5"/>'  # noqa: E501
        )
    return s, h


def e1_mfgp(bt, length):
    c = Canvas()
    c.background(
        [
            (420, 540, 480, 330, VIOLET_L, 0.45),
            (1350, 480, 600, 330, SKY, 0.55),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(
        c,
        "EPISODE 1 · MULTI-FIDELITY GAUSSIAN PROCESS (MFGP)",
        "Three levels of evidence, one rate curve",
        bt[0],
    )
    levels = [
        ("fewer events", "CNP average", "80 settings × 64 events", TEAL, 2),
        ("more events", "CNP average", "8 settings × 128 events", TEAL, 3),
        ("observed", "target-event fraction", "same 8 settings", CORAL, 4),
    ]
    LX, LY = 80, 290
    for k, (tag, name, detail, col, b) in enumerate(levels):
        y = LY + k * 136
        with c.anim(bt[b], 0.45, "left"):
            c.add(
                f'<rect x="{LX}" y="{y - 8}" width="500" height="110" rx="20" fill="#fff" fill-opacity="0.88" stroke="{FAINT}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.pill(LX + 20, y + 24, tag, 18, "#fff", col, weight=700, h=32, op=1)
            c.text(LX + 20 + measure(tag, 18, 700) + 52, y + 31, name, 24, 700, INK)
            c.text(LX + 20, y + 80, detail, 21, 400, MUTED)
    with c.anim(bt[5], 0.4, "fade"):
        c.text(LX, LY + 3 * 136 + 10, "three summaries from one simulator", 20, 500, MUTED)
    GX, GY = 640, LY + 136 + 46
    with c.anim(bt[5] + 0.3, 0.6, "draw"):
        for k in range(3):
            y = LY + k * 136 + 47
            c.add(
                f'<path d="M{LX + 504},{y} C{GX - 40},{y} {GX - 50},{GY} {GX - 8},{GY}" fill="none" stroke="{VIOLET}" stroke-opacity="0.5" stroke-width="3"/>'  # noqa: E501
            )
    with c.anim(bt[0] + 0.6, 0.4, "pop"):
        c.add(
            f'<rect x="{GX}" y="{GY - 50}" width="150" height="100" rx="24" fill="{VIOLET}" filter="url(#shadow)"/>'  # noqa: E501
        )
        c.text(GX + 75, GY - 6, "MFGP", 30, 700, "#fff", "middle")
        c.text(GX + 75, GY + 24, "rate + band", 18, 400, "#e6e3f5", "middle")
    with c.anim(bt[5] + 0.8, 0.4, "draw"):
        c.arrow(f"M{GX + 154},{GY} L{908},{GY}", VIOLET, 3.5, opacity=0.6)
    PX, PY, PW = 980, 300, 840
    s, h = gp_plot(c, "initial", PX, PY, PW, bt[5] + 1.0, bt[5] + 0.8)
    with c.anim(bt[6], 0.5, "fade"):
        legend(
            c,
            PX,
            PY + h + 104,
            [
                ("dash", INK, "known rate"),
                ("line", "#1f77b4", "MFGP mean"),
                ("band", "#1f77b4", "band ±1σ"),
                ("cross", "#ff0000", "raw fractions"),
            ],
            size=20,
            gap=22,
        )
    with c.anim(bt[7], 0.4, "pop"):
        c.pill(
            PX,
            PY - 66,
            "band = new noisy high-fidelity fractions, incl. observation noise",
            20,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=40,
        )
    return c


# ----------------------------------------------------------------------------- IVR / active learning  # noqa: E501
def e1_ivr(bt, length):
    d = s1()
    c = Canvas()
    c.background(
        [
            (500, 560, 560, 330, CORAL_L, 0.4),
            (1450, 460, 520, 300, VIOLET_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 1 · ACTIVE LEARNING WITH IVR", "Choosing the next simulation", bt[0])
    # loop diagram (right column)
    LX, LY = 1220, 300
    steps = [
        ("IVR: pick θ", "largest expected reduction", CORAL, 3),
        ("simulate 128 events", "at that θ", TEAL, 4),
        ("add + refit GP", "network not retrained", VIOLET, 4),
    ]
    for k, (a, b, col, beat) in enumerate(steps):
        y = LY + k * 118
        with c.anim(bt[beat] + 0.6 * (k == 2), 0.4, "pop"):
            c.add(
                f'<rect x="{LX}" y="{y}" width="420" height="88" rx="22" fill="#fff" stroke="{col}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
            )
            c.text(LX + 26, y + 38, a, 25, 700, col)
            c.text(LX + 26, y + 70, b, 20, 400, MUTED)
        if k:
            with c.anim(bt[beat] + 0.3, 0.3, "draw"):
                c.arrow(f"M{LX + 210},{y - 28} L{LX + 210},{y - 4}", INK, 3, opacity=0.45)
    with c.anim(bt[4] + 1.2, 0.6, "draw"):
        c.arrow(
            f"M{LX + 420},{LY + 2 * 118 + 44} C{LX + 520},{LY + 2 * 118 + 44} {LX + 520},{LY + 44} {LX + 426},{LY + 44}",  # noqa: E501
            CORAL,
            3.5,
            opacity=0.7,
        )
        c.text(LX + 500, LY + 160, "×3", 24, 700, CORAL)
    with c.anim(bt[1], 0.4, "pop"):
        c.pill(
            80,
            236,
            "active learning: the model chooses what to simulate next",
            21,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=42,
        )
    # actual GP after three IVR steps (saved notebook figure)
    PX, PY, PW = 130, 320, 760
    s, h = gp_plot(c, "after", PX, PY, PW, bt[5], bt[5] - 0.2)
    for k, (mx, my) in enumerate(red_markers("after")):
        order = [1, 3, 2][k]  # left to right: picks 1 (θ=-1), 3 (θ=-0.65), 2 (θ=0.29)
        theta = {1: "−1.00", 2: "0.29", 3: "−0.65"}[order]
        with c.anim(bt[5] + 1.0 + 0.6 * (order - 1), 0.4, "pop"):
            x, y = PX + mx * s, PY + my * s
            c.add(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="20" fill="none" stroke="{CORAL}" stroke-width="3"/>'  # noqa: E501
            )
            dy = -104 if order == 1 else -44  # stagger: picks 1 and 3 are close together
            c.add(
                f'<line x1="{x:.1f}" y1="{y - 22:.1f}" x2="{x:.1f}" y2="{y + dy + 16:.1f}" stroke="{CORAL}" stroke-width="2"/>'  # noqa: E501
            ) if order == 1 else None
            c.circle_num(x + (0 if order == 1 else 34), y + dy, str(order), CORAL, r=17, size=19)
            c.text(x + (24 if order == 1 else 58), y + dy + 7, f"θ = {theta}", 20, 700, CORAL)
    with c.anim(bt[5] + 0.4, 0.5, "fade"):
        legend(
            c,
            PX,
            PY + h + 104,
            [
                ("dash", INK, "known rate"),
                ("line", "#1f77b4", "MFGP mean after 3 picks"),
                ("dot", "#808080", "initial fractions"),
                ("star", "#ff0000", "new simulations"),
            ],
            size=20,
            gap=20,
        )
    with c.anim(bt[6], 0.4, "pop"):
        c.pill(
            PX + 110,
            PY - 24,
            "pick 1 at the boundary: chosen for expected reduction",
            19,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=38,
        )
    # saved predictive-variance trace
    tr = d["ivr_trace"]
    vals = [tr[0]["before"]] + [st["after"] for st in tr]
    BX, BY, BH = 1220, 690, 96
    with c.anim(bt[7], 0.5, "rise"):
        c.text(BX, BY - 40, "saved integrated predictive variance", 22, 700, INK)
        c.text(BX, BY - 14, "over θ; includes observation noise; not the criterion", 18, 400, MUTED)
        for k, v in enumerate(vals):
            x = BX + k * 108
            hh = v / vals[0] * BH
            c.add(
                f'<rect x="{x}" y="{BY + 22 + BH - hh:.1f}" width="72" height="{hh:.1f}" rx="8" fill="{VIOLET}" fill-opacity="{0.35 + 0.15 * k}"/>'  # noqa: E501
            )
            c.text(x + 36, BY + 22 + BH - hh - 10, f"{v:.4f}", 18, 500, INK, "middle")
            c.text(
                x + 36, BY + BH + 52, "start" if k == 0 else f"pick {k}", 18, 400, MUTED, "middle"
            )
    with c.anim(bt[8], 0.4, "pop"):
        c.pill(
            BX + 4 * 108 - 10,
            BY + 54,
            f"−{(1 - vals[-1] / vals[0]) * 100:.0f}%",
            24,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=46,
        )
    with c.anim(bt[9], 0.5, "fade"):
        c.add('<rect x="0" y="0" width="1920" height="1080" fill="#f6f4ef" fill-opacity="0.97"/>')
        c.text(960, 470, "Next: Episode 2", 30, 700, VIOLET, "middle", ls=4, check=False)
        c.text(960, 552, "The liquid-argon optical map", 60, 700, INK, "middle", check=False)
        c.text(
            960,
            612,
            "a real pilot: data, event model and validation · no GP or active learning yet",
            24,
            400,
            MUTED,
            "middle",
            check=False,
        )
    return c


BUILDERS = {
    "e1-cover": e1_cover,
    "e1-events": e1_events,
    "e1-cnp": e1_cnp,
    "e1-mfgp": e1_mfgp,
    "e1-ivr": e1_ivr,
}
