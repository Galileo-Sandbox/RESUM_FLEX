"""Episode 2 scenes: the liquid-argon optical map (fixed real-data development pilot).

Numbers come from the accepted narration and its sources (docs/lar-real-pilot.md,
docs/lar-target-audit.md); the result plot is the saved docs/media/framework-assets/lar-real-pilot.png
(made from rate_validation_hf_best_predictive.npz; see its provenance JSON), cropped per panel
without changing its data. Schematic and illustrative elements are labelled on screen.
"""  # noqa: E501

from __future__ import annotations

from pathlib import Path

from covers import cover
from plots import png_uri
from scenes_e1 import header
from style import (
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
)

REPO = Path(__file__).resolve().parents[2]
PILOT_PLOT = REPO / "docs/media/framework-assets/lar-real-pilot.png"


def card(c, x, y, w, h, title, sub=None, col=INK, fill="#fff", size=25):
    c.add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="20" fill="{fill}" stroke="{col}" stroke-opacity="0.7" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
    )
    c.text(x + 24, y + (38 if sub else h / 2 + 9), title, size, 700, col)
    if sub:
        c.text(x + 24, y + 70, sub, 20, 400, MUTED)


def photon_icon(c, x, y, r=24, col=AMBER):
    c.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>')
    c.add(
        f'<path d="M{x - 14},{y + 2} q4,-10 8,0 t8,0 t8,0 M{x + 8},{y - 5} L{x + 14},{y + 2} L{x + 7},{y + 8}" fill="none" '  # noqa: E501
        f'stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
    )


def check_icon(c, x, y, col=TEAL):
    c.add(
        f'<circle cx="{x}" cy="{y}" r="18" fill="{col}"/><path d="M{x - 8},{y} l6,6 l11,-12" fill="none" stroke="#fff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
    )


def lock_icon(c, x, y, col=MUTED):
    c.add(
        f'<rect x="{x - 14}" y="{y - 4}" width="28" height="22" rx="4" fill="{col}"/>'
        f'<path d="M{x - 9},{y - 4} v-6 a9,9 0 0 1 18,0 v6" fill="none" stroke="{col}" stroke-width="3.5"/>'  # noqa: E501
    )


# ----------------------------------------------------------------------------- cover
def e2_cover(bt, length):
    def right(c):
        # schematic argon volume with sensors, one voxel and its photons
        X0, Y0, X1, Y1 = 1020, 170, 1820, 830
        with c.anim(0.6, 0.6, "fade"):
            c.add(
                f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" rx="30" fill="{SKY}" fill-opacity="0.55" stroke="{VIOLET}" stroke-opacity="0.35" stroke-width="2"/>'  # noqa: E501
            )
            for k in range(6):
                c.add(
                    f'<rect x="{X0 + 60 + k * 120}" y="{Y0 - 10}" width="80" height="20" rx="8" fill="{TEAL}" fill-opacity="0.8"/>'  # noqa: E501
                )
                c.add(
                    f'<rect x="{X0 + 60 + k * 120}" y="{Y1 - 10}" width="80" height="20" rx="8" fill="{TEAL}" fill-opacity="0.8"/>'  # noqa: E501
                )
            for i in range(8):
                for j in range(6):
                    c.add(
                        f'<rect x="{X0 + 80 + i * 82}" y="{Y0 + 80 + j * 82}" width="74" height="74" rx="6" fill="none" stroke="{VIOLET}" stroke-opacity="0.12"/>'  # noqa: E501
                    )
            # below the volume: inside it, the photon rays to the bottom sensors cross the label
            c.text(
                X1, Y1 + 48, "argon volume · sensors · voxels (schematic)", 18, 400, MUTED, "end"
            )
        vx, vy = X0 + 80 + 3 * 82 + 37, Y0 + 80 + 3 * 82 + 37
        with c.anim(1.2, 0.4, "pop"):
            c.add(
                f'<rect x="{vx - 37}" y="{vy - 37}" width="74" height="74" rx="6" fill="{AMBER}" fill-opacity="0.25" stroke="{AMBER}" stroke-width="3"/>'  # noqa: E501
            )
        rays = [
            (-200, -340, True),
            (230, -330, True),
            (330, 120, False),
            (-300, 150, False),
            (120, 340, True),
            (-60, 300, False),
        ]
        for k, (dx, dy, hit) in enumerate(rays):
            with c.anim(1.5 + 0.2 * k, 0.5, "draw"):
                ex, ey = vx + dx, vy + dy
                if hit:
                    ey = Y0 + 4 if dy < 0 else Y1 - 4
                    ex = vx + dx * (ey - vy) / dy
                c.add(
                    f'<path d="M{vx},{vy} L{ex:.0f},{ey:.0f}" stroke="{TEAL if hit else MUTED}" stroke-opacity="{0.9 if hit else 0.45}" stroke-width="3" stroke-dasharray="{"" if hit else "6 7"}" fill="none"/>'  # noqa: E501
                )
        with c.anim(2.9, 0.4, "pop"):
            c.pill(
                vx + 60,
                vy - 22,
                "k = 3 detected of N = 6",
                22,
                TEAL,
                "#fff",
                stroke=TEAL,
                weight=700,
                h=44,
            )

    return cover(
        2,
        ["The Liquid-Argon", "Optical Map"],
        [("photons", AMBER), ("labels", TEAL), ("a checked pilot", VIOLET)],
        [
            ("What the pilot counts", AMBER),
            ("A small network and its rate", TEAL),
            ("Real data, kept-apart checks", VIOLET),
            ("Result and its uncertainty", CORAL),
        ],
        right,
        bt,
    )


# ----------------------------------------------------------------------------- question
def e2_question(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 540, 560, 320, SKY, 0.55),
            (1450, 520, 520, 300, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · THE QUESTION", "What is the chance any sensor sees a photon?", bt[0])
    X0, Y0, X1, Y1 = 100, 260, 980, 860
    with c.anim(bt[0] + 0.4, 0.6, "fade"):
        c.add(
            f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" rx="30" fill="{SKY}" fill-opacity="0.5" stroke="{VIOLET}" stroke-opacity="0.3" stroke-width="2"/>'  # noqa: E501
        )
        for k in range(7):
            c.add(
                f'<rect x="{X0 + 50 + k * 118}" y="{Y0 - 10}" width="80" height="20" rx="8" fill="{TEAL}" fill-opacity="0.8"/>'  # noqa: E501
            )
        c.text(X0 + 24, Y1 - 24, "liquid argon (schematic) · teal: sensors", 18, 400, MUTED)
    vx, vy = 470, 600
    with c.anim(bt[1], 0.4, "pop"):
        c.add(
            f'<rect x="{vx - 50}" y="{vy - 50}" width="100" height="100" rx="8" fill="{AMBER}" fill-opacity="0.2" stroke="{AMBER}" stroke-width="3"/>'  # noqa: E501
        )
        c.text(vx, vy + 84, "one voxel", 20, 700, AMBER, "middle")
    # (end x offset, end y, detected?, label): misses fade out inside the volume in distinct directions  # noqa: E501
    rays = [
        (-150, Y0 + 6, True, "1"),
        (90, Y0 + 6, True, "1"),
        (360, vy - 150, False, "0"),
        (-340, vy + 40, False, "0"),
        (220, vy + 220, False, "0"),
    ]
    for k, (dx, ey, hit, lab) in enumerate(rays):
        ex = vx + dx
        with c.anim(bt[1] + 0.8 + 0.25 * k, 0.5, "draw"):
            c.add(
                f'<path d="M{vx},{vy} L{ex:.0f},{ey:.0f}" stroke="{TEAL if hit else MUTED}" stroke-opacity="{0.9 if hit else 0.5}" stroke-width="3.5" stroke-dasharray="{"" if hit else "7 7"}" fill="none"/>'  # noqa: E501
            )
        with c.anim(bt[2] + 0.3 * k, 0.4, "pop"):
            lx, ly = vx + 0.6 * dx, vy + 0.6 * (ey - vy)
            c.add(
                f'<circle cx="{lx:.0f}" cy="{ly:.0f}" r="17" fill="{TEAL if hit else "#fff"}" stroke="{TEAL if hit else MUTED}" stroke-width="2.5"/>'  # noqa: E501
            )
            c.text(lx, ly + 7, lab, 20, 700, "#fff" if hit else MUTED, "middle", check=False)
    with c.anim(bt[2], 0.4, "fade"):
        c.text(1060, 300, "each emitted photon = one event", 26, 700, INK)
        c.text(1060, 340, "outcome 1: any sensor detected it · 0: none did", 22, 400, MUTED)
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(
            1060,
            410,
            "several hit records → still counts once",
            22,
            AMBER,
            "#fff",
            stroke=AMBER,
            weight=700,
            h=46,
        )
    with c.anim(bt[4], 0.5, "rise"):
        c.add(
            f'<rect x="1060" y="500" width="700" height="190" rx="26" fill="#fff" stroke="{TEAL}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(1100, 560, "observed voxel rate", 24, 700, MUTED)
        c.text(1100, 640, "k / N", 64, 700, TEAL)
        c.text(1300, 620, "k detected photons", 24, 500, INK)
        c.text(1300, 656, "N simulated photons", 24, 500, INK)
    with c.anim(bt[5], 0.4, "pop"):
        c.pill(
            1060,
            760,
            "few detections → Monte Carlo noise",
            22,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=46,
        )
    return c


# ----------------------------------------------------------------------------- count (records vs detected photons)  # noqa: E501
def e2_count(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 520, 560, 320, AMBER_L, 0.5),
            (1400, 540, 560, 300, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · WHAT THE PILOT COUNTS", "Hit records are not detected photons", bt[0])
    with c.anim(bt[0] + 0.3, 0.4, "fade"):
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
        c.text(380, 320, "optical-hit records", 22, 700, MUTED, "middle")
        c.text(900, 320, "detection label", 22, 700, MUTED, "middle")
    for k, n in enumerate([2, 0, 1]):
        y = 400 + k * 118
        with c.anim(bt[1] + 0.35 * k, 0.4, "left"):
            photon_icon(c, 130, y, 26)
            c.text(172, y + 8, f"photon {k + 1}", 24, 500, INK)
            for r in range(n):
                x = 380 - (n - 1) * 34 + r * 68
                c.add(
                    f'<rect x="{x - 26}" y="{y - 24}" width="52" height="48" rx="10" fill="#fff" stroke="{AMBER}" stroke-width="2.5"/>'  # noqa: E501
                )
                c.add(
                    f'<path d="M{x - 10},{y - 8} H{x + 10} M{x - 10},{y} H{x + 10} M{x - 10},{y + 8} H{x + 4}" stroke="{AMBER}" stroke-width="2.5" stroke-linecap="round"/>'  # noqa: E501
                )
            if n == 0:
                c.text(380, y + 8, "none", 22, 400, MUTED, "middle")
            c.text(510, y + 8, f"{n} record{'s' if n != 1 else ''}", 20, 400, MUTED)
        with c.anim(bt[2] + 0.3 * k, 0.4, "draw"):
            c.arrow(f"M{640},{y} L{840},{y}", INK, 3, opacity=0.4)
        with c.anim(bt[2] + 0.3 * k + 0.3, 0.4, "pop"):
            lab = 1 if n else 0
            col = TEAL if lab else FAINT
            c.add(
                f'<rect x="856" y="{y - 32}" width="88" height="64" rx="16" fill="{col if lab else "#fff"}" stroke="{col}" stroke-width="3"/>'  # noqa: E501
            )
            c.text(900, y + 13, str(lab), 34, 700, "#fff" if lab else MUTED, "middle")
    with c.anim(bt[3], 0.5, "pop"):
        c.add(
            f'<rect x="1040" y="340" width="560" height="240" rx="26" fill="#fff" stroke="{TEAL}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(1080, 404, "k = 2 detected photons", 32, 700, TEAL)
        c.text(1080, 454, "N = 3 simulated photons", 28, 500, INK)
        c.text(1080, 512, "observed fraction  k / N = 2/3", 26, 500, INK)
        c.text(1080, 550, "3 hit records, but 2 detected photons", 20, 400, MUTED)
    notes = [
        (4, "label = any optical-hit record", TEAL),
        (5, "no photoelectron or electronics model added", INK),
        (6, "detector effects: set by the upstream campaign", INK),
        (7, "repeated-photon k / R tool: separate, not used", MUTED),
    ]
    for k, (b, s, col) in enumerate(notes):
        with c.anim(bt[b], 0.4, "left"):
            c.pill(
                80 + (k % 2) * 900,
                790 + (k // 2) * 62,
                s,
                22,
                col,
                "#fff",
                stroke=col if col != INK else FAINT,
                weight=500,
                h=46,
            )
    return c


# ----------------------------------------------------------------------------- model
def e2_model(bt, length):
    c = Canvas()
    c.background(
        [
            (420, 520, 520, 320, AMBER_L, 0.45),
            (1400, 520, 560, 320, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · THE MODEL", "From photon features to a voxel rate", bt[0])
    ins = ["voxel centre", "start offset from centre", "momentum components"]
    for k, s in enumerate(ins):
        with c.anim(bt[0] + 1.0 + 0.5 * k, 0.4, "left"):
            card(c, 80, 290 + k * 110, 380, 84, s, col=AMBER, size=24)
    NX, NY = 560, 300
    with c.anim(bt[1], 0.5, "pop"):
        c.add(
            f'<rect x="{NX}" y="{NY}" width="300" height="290" rx="26" fill="{VIOLET}" filter="url(#shadow)"/>'  # noqa: E501
        )
        for i, n in enumerate([3, 5, 5, 1]):
            for j in range(n):
                cx, cy = NX + 50 + i * 66, NY + 145 + (j - (n - 1) / 2) * 42
                c.add(f'<circle cx="{cx}" cy="{cy}" r="11" fill="#fff" fill-opacity="0.9"/>')
        c.text(NX + 150, NY + 330, "MLP", 28, 700, VIOLET, "middle")
        c.text(NX + 150, NY + 362, "no labelled examples at prediction", 18, 400, MUTED, "middle")
        for k in range(3):
            c.add(
                f'<path d="M464,{332 + k * 110} C510,{332 + k * 110} 520,{NY + 145} {NX - 6},{NY + 145}" fill="none" stroke="{AMBER}" stroke-opacity="0.6" stroke-width="3"/>'  # noqa: E501
            )
    with c.anim(bt[1] + 2.0, 0.4, "draw"):
        c.arrow(f"M{NX + 304},{NY + 145} L{NX + 390},{NY + 145}", VIOLET, 3.5, opacity=0.6)
    with c.anim(bt[1] + 2.3, 0.4, "pop"):
        card(c, NX + 400, NY + 95, 330, 100, "p(detected)", "for this photon", col=TEAL)
    with c.anim(bt[2], 0.4, "draw"):
        c.arrow(f"M{NX + 565},{NY + 200} L{NX + 565},{NY + 290}", TEAL, 3.5, opacity=0.6)
    with c.anim(bt[2] + 0.3, 0.4, "pop"):
        card(
            c,
            NX + 400,
            NY + 296,
            330,
            100,
            "average over photons",
            "→ voxel's predicted rate",
            col=TEAL,
        )
    with c.anim(bt[3], 0.4, "draw"):
        c.arrow(f"M{NX + 734},{NY + 346} L{NX + 820},{NY + 346}", INK, 3.5, opacity=0.5)
    with c.anim(bt[3] + 0.3, 0.5, "pop"):
        card(
            c,
            NX + 830,
            NY + 266,
            450,
            160,
            "compare with counts",
            "binomial model at the averaged",
            col=CORAL,
        )
        c.text(NX + 854, NY + 370, "probability (an approximation)", 20, 400, MUTED)
    with c.anim(bt[4], 0.4, "pop"):
        c.pill(
            80,
            760,
            "input scaling fitted on training voxels only",
            22,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=46,
        )
    return c


# ----------------------------------------------------------------------------- data split
def e2_data(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 520, 600, 320, VIOLET_L, 0.4),
            (1450, 560, 520, 300, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · REAL DATA", "A fixed, small development set", bt[0])
    with c.anim(bt[0] + 0.6, 0.4, "pop"):
        c.pill(
            80,
            236,
            "request (translated): “assign an agent to test performance on the real data”",
            20,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=42,
        )
    with c.anim(bt[1], 0.5, "left"):
        card(
            c,
            80,
            300,
            470,
            120,
            "reconstruct the split",
            "declared algorithm + seed, from manifests",
            col=VIOLET,
        )
        c.text(80, 452, "original split receipt unavailable → reconstruction", 18, 400, MUTED)
    with c.anim(bt[2], 0.5, "left"):
        c.add(
            f'<rect x="80" y="500" width="470" height="120" rx="20" fill="#eceaf2" stroke="{MUTED}" stroke-opacity="0.6" stroke-width="2" stroke-dasharray="7 6"/>'  # noqa: E501
        )
        lock_icon(c, 118, 556)
        c.text(150, 548, "test positions excluded", 25, 700, INK)
        c.text(150, 582, "files never downloaded", 20, 400, MUTED)
    with c.anim(bt[3], 0.4, "draw"):
        c.arrow("M560,360 C640,360 640,470 700,470", VIOLET, 3.5, opacity=0.6)
    tiles = [
        (4, "64 training voxels", "1,500 photons each · 96,000 photons · 123 detected", TEAL),
        (5, "16 checkpoint voxels", "choose which training step to keep", VIOLET),
        (6, "8 input-only voxels", "predicted without labels, to show output", AMBER),
        (7, "32 high-fidelity voxels", "5,000 photons each · held-out development check", CORAL),
    ]
    for k, (b, a, s, col) in enumerate(tiles):
        with c.anim(bt[b], 0.5, "pop"):
            card(c, 710, 270 + k * 152, 1110, 124, a, s, col=col, size=28)
    return c


# ----------------------------------------------------------------------------- three checks + donor scoring  # noqa: E501
def e2_checks(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 500, 600, 320, VIOLET_L, 0.4),
            (1450, 560, 520, 300, CORAL_L, 0.35),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · CHECKS", "Three different checks, kept apart", bt[0])
    lanes = [
        (1, "checkpoint selection", "16 voxels, every 100 of 1,000 steps", VIOLET, False),
        (2, "development score", "32 high-fidelity voxels", CORAL, False),
        (3, "final test", "not opened", MUTED, True),
    ]
    for k, (b, a, s, col, locked) in enumerate(lanes):
        with c.anim(bt[b], 0.5, "left"):
            x = 80 + k * 600
            c.add(
                f'<rect x="{x}" y="260" width="560" height="130" rx="22" fill="{"#eceaf2" if locked else "#fff"}" stroke="{col}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
            )
            c.circle_num(x + 40, 325, str(k + 1), col, r=20, size=21)
            c.text(x + 76, 314, a, 26, 700, col if not locked else INK)
            c.text(x + 76, 350, s, 20, 400, MUTED)
            if locked:
                lock_icon(c, x + 510, 322)
    with c.anim(bt[4], 0.4, "pop"):
        c.pill(
            80,
            450,
            "at prediction: photon features only · labels used afterwards, for scoring",
            22,
            INK,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=46,
        )
    with c.anim(bt[5], 0.4, "pop"):
        c.pill(
            80,
            516,
            "8 input-only voxels: predicted from their own photons",
            22,
            AMBER,
            "#fff",
            stroke=AMBER,
            weight=500,
            h=46,
        )
    # donor scoring
    with c.anim(bt[6], 0.5, "fade"):
        c.text(
            80,
            612,
            "DONOR SCORING FOR THE 32 SCORED VOXELS (application protocol)",
            18,
            700,
            CORAL,
            ls=2,
        )
    with c.anim(bt[7], 0.5, "left"):
        card(c, 80, 640, 460, 120, "target voxel", "keeps its own centre", col=CORAL)
        card(
            c,
            980,
            640,
            460,
            120,
            "another scored voxel",
            "lends photon offsets + momenta",
            col=VIOLET,
        )
        c.arrow("M970,700 L552,700", VIOLET, 3.5, opacity=0.6)
    with c.anim(bt[8], 0.4, "pop"):
        c.pill(
            80,
            830,
            "assumes photons are sampled the same way in every voxel",
            22,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=46,
        )
    return c


# ----------------------------------------------------------------------------- result (actual saved plot)  # noqa: E501
def e2_result(bt, length):
    from PIL import Image

    img = Image.open(PILOT_PLOT).convert("RGB")
    left, right = img.crop((0, 0, 1165, 690)), img.crop((1165, 0, 2353, 690))
    c = Canvas()
    c.background(
        [
            (600, 560, 640, 320, VIOLET_L, 0.35),
            (1550, 520, 420, 300, TEAL_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · RESULT", "Does the network beat a constant rate?", bt[0])
    PX, PY, PW = 70, 238, 1130
    PH = PW * 690 / 1165
    with c.anim(bt[0] + 0.3, 0.8, "wipe"):
        c.add(
            f'<rect x="{PX - 10}" y="{PY - 6}" width="{PW + 20}" height="{PH + 12}" rx="14" fill="#fff"/>'  # noqa: E501
        )
        c.add(f'<image href="{png_uri(left)}" x="{PX}" y="{PY}" width="{PW}" height="{PH:.0f}"/>')
    with c.anim(bt[4], 0.8, "fade"):
        c.add(
            f'<rect x="{PX - 10}" y="{PY - 6}" width="{PW + 20}" height="{PH + 12}" rx="14" fill="#fff"/>'  # noqa: E501
        )
        c.add(
            f'<image href="{png_uri(right)}" x="{PX}" y="{PY + (PH - PW * 690 / 1188) / 2:.0f}" width="{PW}" height="{PW * 690 / 1188:.0f}"/>'  # noqa: E501
        )
    RX = 1250
    items = [
        (0, "teal: observed per voxel", "≈1.19 detected per 1,000 on average", TEAL),
        (1, "purple: model, 95.45% interval", "grey dashed: one constant rate", VIOLET),
        (2, "mean error per voxel (per 1,000)", "network 0.70 · constant 0.51", CORAL),
        (
            3,
            "count log-probability: constant better",
            "its score omits its own fit uncertainty",
            INK,
        ),
        (4, "points scatter", "correlation ≈ 0", VIOLET),
        (5, "≈6 detected photons per voxel", "finite Monte Carlo statistics", MUTED),
        (6, "network ≈26% too high", "on average", CORAL),
    ]
    for k, (b, a, s, col) in enumerate(items):
        with c.anim(bt[b], 0.4, "left"):
            y = 238 + k * 96
            c.add(
                f'<rect x="{RX}" y="{y}" width="590" height="84" rx="18" fill="#fff" stroke="{col}" stroke-opacity="0.6" stroke-width="2"/>'  # noqa: E501
            )
            c.text(RX + 22, y + 36, a, 22, 700, col if col != MUTED else INK)
            c.text(RX + 22, y + 66, s, 19, 400, MUTED)
    # when the scatter replaces the interval panel, its key replaces the interval/constant key
    with c.anim(bt[4], 0.6, "fade"):
        c.add(f'<rect x="{RX - 4}" y="232" width="600" height="190" fill="#f6f4ef"/>')
        for k, (a, s, col) in enumerate(
            [
                (
                    "scatter: one teal dot per voxel",
                    "observed (x) vs predicted (y), per 1,000",
                    TEAL,
                ),
                ("dashed diagonal = perfect prediction", "no intervals on this panel", INK),
            ]
        ):
            y = 238 + k * 96
            c.add(
                f'<rect x="{RX}" y="{y}" width="590" height="84" rx="18" fill="#fff" stroke="{col}" stroke-opacity="0.6" stroke-width="2"/>'  # noqa: E501
            )
            c.text(RX + 22, y + 36, a, 22, 700, col, check=False)
            c.text(RX + 22, y + 66, s, 19, 400, MUTED, check=False)
    return c


# ----------------------------------------------------------------------------- uncertainty
def e2_uncertainty(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 520, 600, 320, VIOLET_L, 0.45),
            (1450, 560, 520, 300, CORAL_L, 0.35),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · UNCERTAINTY", "What the intervals cover, and what they don't", bt[0])
    # network: fixed grey layers + uncertain last layer
    with c.anim(bt[0] + 0.3, 0.5, "fade"):
        for i in range(3):
            c.add(
                f'<rect x="{90 + i * 90}" y="300" width="60" height="260" rx="14" fill="{FAINT}"/>'
            )
        c.text(90, 600, "earlier layers: fixed", 21, 500, MUTED)
    with c.anim(bt[1], 0.5, "pop"):
        c.add(f'<rect x="370" y="300" width="60" height="260" rx="14" fill="{VIOLET}"/>')
        c.text(350, 600, "last layer: Gaussian", 21, 700, VIOLET)
        c.text(350, 628, "approximation", 21, 700, VIOLET)
        import math

        pts = " L".join(
            f"{460 + i * 3:.0f},{430 - 90 * math.exp(-(((i - 30) / 11) ** 2)):.0f}"
            for i in range(61)
        )
        c.add(f'<path d="M{pts}" fill="none" stroke="{VIOLET}" stroke-width="4"/>')
    with c.anim(bt[2], 0.4, "draw"):
        c.arrow("M660,430 L740,430", VIOLET, 3.5, opacity=0.6)
    with c.anim(bt[2] + 0.3, 0.5, "pop"):
        card(c, 750, 370, 330, 120, "spread of rates", "sampled weights", col=VIOLET)
    with c.anim(bt[3], 0.4, "draw"):
        c.arrow("M1084,430 L1160,430", CORAL, 3.5, opacity=0.6)
    with c.anim(bt[3] + 0.3, 0.5, "pop"):
        card(c, 1170, 370, 330, 120, "spread of counts", "binomial approximation", col=CORAL)
    with c.anim(bt[4], 0.4, "draw"):
        c.arrow("M1504,430 L1580,430", INK, 3.5, opacity=0.5)
    with c.anim(bt[4] + 0.3, 0.5, "pop"):
        card(c, 1590, 370, 250, 120, "interval", "95.45% nominal", col=INK)
    with c.anim(bt[5], 0.5, "rise"):
        c.text(90, 720, "covered 27 of 32 voxels", 34, 700, INK)
        c.text(90, 760, "nominal 95.45% → about 30 expected", 22, 400, MUTED)
        for k in range(32):
            c.add(
                f'<rect x="{560 + k * 38}" y="690" width="30" height="46" rx="7" fill="{TEAL if k < 27 else "#fff"}" '  # noqa: E501
                f'stroke="{TEAL if k < 27 else CORAL}" stroke-width="2.5"/>'  # noqa: E501
            )
        c.text(560, 770, "count only; order not meaningful", 17, 400, MUTED)
    with c.anim(bt[6], 0.5, "fade"):
        c.text(
            90,
            838,
            "Not included: earlier-layer uncertainty · finite donor sample · full model mismatch · prior sensitivity",  # noqa: E501
            21,
            500,
            CORAL,
        )
    with c.anim(bt[7], 0.4, "pop"):
        c.pill(
            1300,
            250,
            "conditional intervals, not a full error budget",
            21,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=44,
        )
    return c


# ----------------------------------------------------------------------------- close
def e2_close(bt, length):
    c = Canvas()
    c.background(
        [
            (500, 520, 600, 320, TEAL_L, 0.45),
            (1450, 560, 520, 300, VIOLET_L, 0.4),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 2 · BEFORE TRUSTING IT", "What the agent checked", bt[0])
    checks = [
        ("recounted all 112 labeled files", "from the raw records"),
        ("recomputed the likelihood", "independently"),
        ("reran training and scoring", "every array matched exactly, same machine"),
    ]
    for k, (a, s) in enumerate(checks):
        with c.anim(bt[1] + 2.0 * k, 0.4, "left"):
            y = 290 + k * 112
            check_icon(c, 110, y + 30)
            c.text(150, y + 30, a, 27, 700, INK)
            c.text(150, y + 64, s, 21, 400, MUTED)
    with c.anim(bt[2], 0.5, "pop"):
        card(
            c,
            1000,
            290,
            820,
            120,
            "next idea: residuals against position",
            "form one hypothesis",
            col=VIOLET,
        )
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(
            1000,
            450,
            "the real pilot is a fixed run: no proposal loop yet",
            21,
            MUTED,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=44,
        )
    with c.anim(bt[4], 0.5, "rise"):
        c.add(
            f'<rect x="80" y="640" width="1760" height="170" rx="24" fill="{AMBER_L}" fill-opacity="0.6" stroke="{AMBER}" stroke-width="2"/>'  # noqa: E501
        )
        c.text(112, 700, "This checks our fixed development pilot.", 30, 700, INK)
    with c.anim(bt[5], 0.4, "fade"):
        c.text(
            112,
            748,
            "Ann's completed benchmark outputs were unavailable, and our pilot settings also differ:",  # noqa: E501
            22,
            500,
            INK,
        )
        c.text(112, 778, "this is not a reproduction of her full benchmark.", 22, 500, INK)
    with c.anim(bt[6], 0.5, "fade"):
        c.add('<rect x="0" y="0" width="1920" height="1080" fill="#f6f4ef" fill-opacity="0.97"/>')
        c.text(960, 470, "Next: Episode 3", 30, 700, VIOLET, "middle", ls=4, check=False)
        c.text(
            960,
            552,
            "Read the results, decide what to try next",
            56,
            700,
            INK,
            "middle",
            check=False,
        )
    return c


BUILDERS = {
    "e2-cover": e2_cover,
    "e2-question": e2_question,
    "e2-count": e2_count,
    "e2-model": e2_model,
    "e2-data": e2_data,
    "e2-checks": e2_checks,
    "e2-result": e2_result,
    "e2-uncertainty": e2_uncertainty,
    "e2-close": e2_close,
}
