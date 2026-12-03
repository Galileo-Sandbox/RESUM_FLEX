"""Episode 3 scenes: read the saved S1 baseline, change the training sampling seed only, compare.

Data: the recorded demonstration's saved study-result.json files (outputs/video-demo/baseline and
/trial): grid_residual [theta, phi] = estimate - known probability and grid_mae. Both residual
maps use ONE shared colour scale (±0.055), so colours compare directly. Known probability: the
analytic S1 truth; estimate = truth + saved residual. No new training.
"""

from __future__ import annotations

import numpy as np
from covers import cover
from plots import demo_result, map_image, png_uri, s1, s1_truth
from scenes_e1 import axes_box, colorbar, header
from scenes_e2 import card, lock_icon
from style import (
    AMBER,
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

RLIM = 0.055  # shared residual colour scale (both runs within ±0.055)


def grid():
    th = s1()["theta"]
    T, P = np.meshgrid(th, s1()["phi"], indexing="ij")
    return th, s1_truth(T, P)


def map_panel(c, x, y, s, field, vmin, vmax, cmap, title, ticks=True, yticks=True):
    c.add(
        f'<image href="{png_uri(map_image(field, vmin, vmax, cmap))}" x="{x}" y="{y}" width="{s}" height="{s}" preserveAspectRatio="none"/>'  # noqa: E501
    )
    axes_box(
        c,
        x,
        y,
        s,
        s,
        [(0, "−1"), (s / 2, "0"), (s, "1")] if ticks else [],
        [(0, "1"), (s / 2, "0"), (s, "−1")] if yticks else [],
        None,
        None,
    )
    c.text(x, y - 18, title, 23, 700, INK)


def to_px(x, y, s, theta, phi):
    return x + (theta + 1) / 2 * s, y + (1 - (phi + 1) / 2) * s


# ----------------------------------------------------------------------------- cover
def e3_cover(bt, length):
    b, t = demo_result("baseline")["residual"], demo_result("trial")["residual"]

    def right(c):
        X, Y, S = 1050, 260, 340
        for k, (r, lab, mae) in enumerate([(b, "seed 0", "0.0105"), (t, "seed 1", "0.0138")]):
            with c.anim(0.8 + 0.6 * k, 0.6, "pop"):
                x = X + k * 420
                c.add(
                    f'<image href="{png_uri(map_image(r, -RLIM, RLIM, "RdBu_r"))}" x="{x}" y="{Y}" width="{S}" height="{S}" preserveAspectRatio="none"/>'  # noqa: E501
                )
                c.add(
                    f'<rect x="{x}" y="{Y}" width="{S}" height="{S}" fill="none" stroke="{INK}" stroke-opacity="0.5" stroke-width="1.5"/>'  # noqa: E501
                )
                c.text(x, Y - 18, f"training sampling {lab}", 22, 700, INK)
                c.pill(
                    x,
                    Y + S + 40,
                    f"grid error {mae}",
                    21,
                    CORAL if k else TEAL,
                    "#fff",
                    stroke=CORAL if k else TEAL,
                    weight=700,
                    h=42,
                )
        with c.anim(2.2, 0.5, "draw"):
            c.arrow(f"M{X + S + 10},{Y + S / 2} L{X + 410},{Y + S / 2}", INK, 3.5, opacity=0.5)
        with c.anim(2.5, 0.4, "fade"):
            c.text(
                X,
                Y + S + 130,
                "residual maps, shared colour scale · blue: estimate too low",
                19,
                400,
                MUTED,
            )

    return cover(
        3,
        ["Read the Results,", "Decide What to Try Next"],
        [("inspect", TEAL), ("one change", CORAL), ("compare", VIOLET)],
        [
            ("What the saved baseline shows", TEAL),
            ("One question, one change", CORAL),
            ("A follow-up run, a fair comparison", VIOLET),
            ("What it means, and what it doesn't", INK),
        ],
        right,
        bt,
    )


# ----------------------------------------------------------------------------- baseline
def e3_baseline(bt, length):
    th, truth = grid()
    base = demo_result("baseline")
    c = Canvas()
    c.background(
        [
            (500, 520, 640, 320, TEAL_L, 0.4),
            (1450, 520, 560, 320, SKY, 0.55),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 3 · THE SAVED BASELINE", "Truth, estimate and their difference", bt[0])
    Y, S = 300, 400
    panels = [
        (100, truth, 0, 0.4, "viridis", "known probability"),
        (560, truth + base["residual"], 0, 0.4, "viridis", "network's estimate"),
    ]
    for k, (x, f, lo, hi, cm, title) in enumerate(panels):
        with c.anim(bt[1] + 2.0 * k, 0.6, "fade"):
            map_panel(c, x, Y, S, f, lo, hi, cm, title, yticks=(k == 0))
    with c.anim(bt[1] + 2.0, 0.6, "fade"):
        colorbar(c, 980, Y, S, 0, 0.4, [(0.4, "0.4"), (0.2, "0.2"), (0, "0")], "viridis")
    RX = 1160
    with c.anim(bt[1] + 4.2, 0.6, "fade"):
        map_panel(
            c,
            RX,
            Y,
            S,
            base["residual"],
            -RLIM,
            RLIM,
            "RdBu_r",
            "residual = estimate − known",
            yticks=False,
        )
        colorbar(
            c,
            RX + S + 22,
            Y,
            S,
            -RLIM,
            RLIM,
            [(0.05, "+0.05"), (0, "0"), (-0.05, "−0.05")],
            "RdBu_r",
        )
    with c.anim(bt[0] + 0.3, 0.4, "fade"):
        c.text(
            100,
            Y + S + 66,
            "design setting θ (x) · event condition φ (y) · saved baseline run",
            20,
            400,
            MUTED,
        )
    with c.anim(bt[2], 0.4, "pop"):
        c.pill(
            RX,
            Y + S + 104,
            f"grid error {base['grid_mae']:.4f}",
            23,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=46,
        )
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(
            RX + 260,
            Y + S + 104,
            "blue: estimate too low",
            21,
            "#2166ac",
            "#fff",
            stroke="#2166ac",
            weight=700,
            h=46,
        )
    r = base["residual"]
    i, j = np.unravel_index(r.argmin(), r.shape)
    with c.anim(bt[4], 0.5, "pop"):
        x, y = to_px(RX, Y, S, s1()["theta"][i], s1()["phi"][j])
        c.add(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="46" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="6 5"/>'  # noqa: E501
        )
        c.pill(
            RX + 8,
            Y + 26,
            "strongest underestimates: θ ≈ −0.3",
            18,
            INK,
            "#fff",
            stroke=FAINT,
            weight=700,
            h=34,
        )
    with c.anim(bt[4] + 3.0, 0.5, "pop"):
        x, y = to_px(RX, Y, S, 0.68, -0.35)
        c.add(
            f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="62" ry="52" fill="none" stroke="{CORAL}" stroke-width="3" stroke-dasharray="6 5"/>'  # noqa: E501
        )
        c.pill(
            RX + S - 260,
            Y + S - 40,
            "slightly high: large θ, φ < 0",
            18,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=34,
        )
    return c


# ----------------------------------------------------------------------------- one change
def e3_one_change(bt, length):
    base, trial = demo_result("baseline"), demo_result("trial")
    c = Canvas()
    c.background(
        [
            (500, 520, 640, 320, CORAL_L, 0.35),
            (1450, 520, 560, 320, VIOLET_L, 0.4),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(
        c, "EPISODE 3 · ONE QUESTION, ONE CHANGE", "Model property, or which events it saw?", bt[0]
    )
    seeds = [
        ("initialization", "initialization"),
        ("training sampling", "training_sampling"),
        ("evaluation grid", "grid_context"),
        ("GP data sampling", "gp_data"),
        ("next-point selection", "ivr"),
    ]
    for k, (name, key) in enumerate(seeds):
        changed = key == "training_sampling"
        x, y = 80 + (k % 3) * 600, 300 + (k // 3) * 150
        with c.anim(bt[1] if changed else bt[2] + 0.4 * k, 0.5, "pop"):
            col = CORAL if changed else MUTED
            c.add(
                f'<rect x="{x}" y="{y}" width="560" height="116" rx="22" fill="#fff" stroke="{col}" '  # noqa: E501
                f'stroke-width="{3 if changed else 2}" filter="url(#soft)"/>'  # noqa: E501
            )
            c.text(x + 26, y + 44, f"{name} seed", 25, 700, INK)
            b0, t0 = base["rng"][key], trial["rng"][key]
            if changed:
                c.text(x + 26, y + 90, f"{b0}  →  {t0}", 30, 700, CORAL)
                c.text(x + 180, y + 88, "the one change", 20, 500, CORAL)
            else:
                c.text(x + 26, y + 88, f"{b0}  (fixed)", 24, 500, MUTED)
                lock_icon(c, x + 520, y + 50)
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(
            1280,
            486,
            "fitted GP and chosen points may still change",
            20,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=44,
        )
    with c.anim(bt[4], 0.6, "rise"):
        X, Y = 80, 640
        c.add(
            f'<rect x="{X}" y="{Y}" width="1100" height="210" rx="24" fill="{AMBER}" fill-opacity="0.12" stroke="{AMBER}" stroke-width="2.5"/>'  # noqa: E501
        )
        c.text(X + 30, Y + 52, "proposal file", 28, 700, INK)
        c.text(
            X + 30, Y + 98, f"baseline fingerprint  {base['sha256'][:12]}…", 22, 400, INK, mono=True
        )
        c.text(X + 30, Y + 136, "training.seed  0 → 1", 22, 400, INK, mono=True)
        c.text(X + 30, Y + 174, "reason: the residual pattern above", 22, 400, INK, mono=True)
    with c.anim(bt[4] + 2.5, 0.4, "pop"):
        c.pill(
            1230,
            745,
            "saved · runs nothing by itself",
            24,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=52,
        )
    return c


# ----------------------------------------------------------------------------- follow-up run + compatibility check  # noqa: E501
def e3_trial(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 520, 640, 320, VIOLET_L, 0.4),
            (1450, 520, 560, 320, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 3 · A FAIR COMPARISON", "Same grid, same source, one declared change", bt[0])
    lanes = [
        ("baseline", "saved run, untouched", TEAL, 330, "saved grid result"),
        (
            "follow-up run",
            "fresh folder · training sampling seed 1",
            CORAL,
            560,
            "train → same grid",
        ),
    ]
    for k, (a, s, col, y, step) in enumerate(lanes):
        with c.anim(bt[0] + 0.5 + 0.8 * k, 0.5, "left"):
            card(c, 80, y - 60, 520, 120, a, s, col=col, size=27)
            c.arrow(f"M610,{y} L700,{y}", col, 3.5, opacity=0.6)
            card(c, 710, y - 46, 330, 92, step, None, col=col, size=23)
            c.add(
                f'<path d="M1046,{y} C1130,{y} 1130,445 1200,445" fill="none" stroke="{col}" stroke-opacity="0.6" stroke-width="3.5"/>'  # noqa: E501
            )
    checks = [
        "same evaluation grid",
        "same configuration except the declared seed",
        "same recorded source",
    ]
    with c.anim(bt[1], 0.5, "pop"):
        c.add(
            f'<rect x="1210" y="300" width="610" height="300" rx="26" fill="#fff" stroke="{VIOLET}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(1240, 350, "compatibility check", 26, 700, VIOLET)
    for k, s in enumerate(checks):
        with c.anim(bt[1] + 0.8 + 0.6 * k, 0.4, "left"):
            y = 410 + k * 56
            c.add(
                f'<circle cx="1256" cy="{y - 8}" r="15" fill="{TEAL}"/><path d="M1249,{y - 8} l5,5 l9,-10" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
            )
            c.text(1284, y, s, 22, 500, INK)
    with c.anim(bt[1] + 3.0, 0.4, "pop"):
        c.pill(1240, 640, "compatible: true", 26, TEAL, "#fff", stroke=TEAL, weight=700, h=52)
    return c


# ----------------------------------------------------------------------------- outcome
def e3_outcome(bt, length):
    base, trial = demo_result("baseline"), demo_result("trial")
    c = Canvas()
    c.background(
        [
            (600, 520, 700, 320, CORAL_L, 0.3),
            (1500, 520, 520, 320, VIOLET_L, 0.4),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 3 · WHAT CHANGED", "One seed repeat: higher grid error", bt[0])
    Y, S = 300, 410
    for k, (x, d, lab, col) in enumerate(
        [(100, base, "baseline · seed 0", TEAL), (580, trial, "follow-up run · seed 1", CORAL)]
    ):
        with c.anim(bt[0] + 0.4 + 0.8 * k, 0.6, "fade"):
            map_panel(c, x, Y, S, d["residual"], -RLIM, RLIM, "RdBu_r", lab, yticks=(k == 0))
            c.pill(
                x,
                Y + S + 84,
                f"grid error {d['grid_mae']:.4f}",
                23,
                col,
                "#fff",
                stroke=col,
                weight=700,
                h=46,
            )
    with c.anim(bt[0] + 1.2, 0.5, "fade"):
        colorbar(
            c, 1012, Y, S, -RLIM, RLIM, [(0.05, "+0.05"), (0, "0"), (-0.05, "−0.05")], "RdBu_r"
        )
        c.text(1012, Y - 18, "shared scale", 19, 500, MUTED)
    _r = trial["residual"]
    _th = s1()["theta"]
    with c.anim(bt[1], 0.5, "pop"):
        for th0, ph0 in [
            (-0.3, -0.1),
            (0.2, -0.2),
        ]:  # two underestimate regions (near the peak: 0.2, -0.2)
            x, y = to_px(580, Y, S, th0, ph0)
            c.add(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="44" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="6 5"/>'  # noqa: E501
            )
        x, y = to_px(580, Y, S, 0.2, -0.2)
        c.pill(x + 30, y + 54, "near the peak", 18, INK, "#fff", stroke=FAINT, weight=700, h=34)
    d = trial["grid_mae"] - base["grid_mae"]
    with c.anim(bt[2], 0.5, "pop"):
        c.pill(
            100,
            Y + S + 150,
            f"Δ = +{d:.4f}: higher error with seed 1",
            23,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=46,
        )
    notes = [
        (3, "one seed pair: can't establish which is reliably better", INK),
        (4, "tests sensitivity to training sampling, not architecture", VIOLET),
        (5, "typical seed-to-seed variation: more seeds, declared in advance", MUTED),
        (6, "synthetic known-truth grid · not a detector test", AMBER),
    ]
    for k, (b, s, col) in enumerate(notes):
        with c.anim(bt[b], 0.4, "left"):
            y = 300 + k * 118
            c.add(
                f'<rect x="1160" y="{y}" width="680" height="96" rx="20" fill="#fff" stroke="{col if col != MUTED else FAINT}" stroke-width="2"/>'  # noqa: E501
            )
            words, line, lines = s.split(), "", []
            for w in words:
                if measure((line + " " + w).strip(), 22, 700) * 1.06 > 620:
                    lines.append(line)
                    line = w
                else:
                    line = (line + " " + w).strip()
            lines.append(line)
            for q, ln in enumerate(lines[:2]):
                c.text(
                    1186,
                    y + (56 if len(lines) == 1 else 42 + q * 32),
                    ln,
                    22,
                    700,
                    col if col != MUTED else INK,
                )
    with c.anim(bt[7], 0.5, "fade"):
        c.add('<rect x="0" y="0" width="1920" height="1080" fill="#f6f4ef" fill-opacity="0.97"/>')
        c.text(960, 470, "Next: Episode 4", 30, 700, VIOLET, "middle", ls=4, check=False)
        c.text(960, 552, "Work with the research agent", 56, 700, INK, "middle", check=False)
    return c


BUILDERS = {
    "e3-cover": e3_cover,
    "e3-baseline": e3_baseline,
    "e3-one-change": e3_one_change,
    "e3-trial": e3_trial,
    "e3-outcome": e3_outcome,
}
