"""Sample 3: actual user/agent interaction (turn 1 of the recorded demonstration), as a designed
replay. Facts: docs/evidence/video-series/demo/narration-input.json (passed with --demo):
Claude Code CLI, claude-opus-5-5, source b1a38e3; turn 01 prompt (edited excerpt), invoked
skill run-study, successful command `pixi run demo` (output-dir flag/path omitted on screen),
saved executed notebook + study-result.json; plot = the actual baseline-reconstruction.png.

Three visually distinct lanes, time flowing left to right:
  You (coral)      short request excerpt + the scope limits the human set
  Agent (violet)   skill -> configuration -> the project's own command
  Saved (amber)    files written by that command, and the real plot from them
A turn strip shows where this sits among the four recorded turns, including what each authorised.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    VIOLET,
    VIOLET_L,
    Canvas,
    measure,
    write_scene,
)

ap = argparse.ArgumentParser()
ap.add_argument(
    "--demo",
    default=str(
        Path(__file__).resolve().parents[2] / "docs/evidence/video-series/demo/narration-input.json"
    ),
)
args = ap.parse_args()
demo = json.loads(Path(args.demo).read_text())
ident, turn1 = demo["identity"], demo["turns"][0]
assert turn1["invoked_skills"] == ["run-study"] and turn1["successful_commands"][0].startswith(
    "pixi run demo"
)
assert "minimal example" in turn1["exact_demonstration_user_prompt"]
MAE = demo["comparison"]["grid_mae_left"]  # baseline grid MAE recorded in study-result.json
PLOT = (
    Path(__file__).resolve().parents[2]
    / "docs/evidence/video-series/demo/baseline-reconstruction.png"
)

c = Canvas()
c.background(
    [
        (1450, 760, 640, 240, AMBER_L, 0.55),
        (900, 520, 760, 160, VIOLET_L, 0.5),
        (420, 330, 520, 170, CORAL_L, 0.45),
        (300, 140, 420, 140, SKY, 0.6),
    ]
)

# ---------------------------------------------------------------- header
with c.anim(0.0, 0.5, "left"):
    c.text(80, 104, "RESUM_FLEX · EPISODE 4", 24, 700, VIOLET, ls=5)
    c.text(80, 178, "Ask for a run, get saved results", 58, 700, INK)
with c.anim(0.2, 0.5, "fade"):
    BADGE = "EDITED REPLAY OF A RECORDED SESSION"
    bw = measure(BADGE, 19, 700) + 4 * len(BADGE) + 38 + 22
    bx = 1840 - bw
    c.add(
        f'<rect x="{bx}" y="74" width="{bw}" height="44" rx="10" fill="{AMBER_L}" stroke="{AMBER}" stroke-width="2"/>'  # noqa: E501
    )
    c.add(f'<circle cx="{bx + 22}" cy="96" r="6" fill="{AMBER}"/>')
    c.text(bx + 38, 103, BADGE, 19, 700, AMBER, ls=4)
    meta = f"{ident['host']} · {ident['model']} · source {ident['source_revision']}"
    c.text(1840, 150, meta, 20, 400, MUTED, "end")

# turn strip: the four recorded turns and what each authorised
TURNS = [
    ("1", "run the example"),
    ("2", "inspect only"),
    ("3", "propose, don't run"),
    ("4", "run + compare, one request"),
]
with c.anim(0.35, 0.5, "fade"):
    x, y = 80, 240
    for i, (n, s) in enumerate(TURNS):
        on = i == 0
        c.add(
            f'<circle cx="{x + 16}" cy="{y - 8}" r="16" fill="{INK if on else "none"}" stroke="{INK if on else FAINT}" stroke-width="2"/>'  # noqa: E501
        )
        c.text(x + 16, y - 1, n, 19, 700, "#fff" if on else MUTED, "middle", check=False)
        w = c.text(x + 42, y, s, 22, 700 if on else 400, INK if on else MUTED)
        x += 42 + w + 18
        if i < 3:
            c.add(
                f'<line x1="{x}" y1="{y - 8}" x2="{x + 16}" y2="{y - 8}" stroke="{FAINT}" stroke-width="2.5" stroke-linecap="round"/>'  # noqa: E501
            )
            x += 34

# ---------------------------------------------------------------- lanes
LANES = [("You", CORAL, 352), ("Agent", VIOLET, 528), ("Saved", AMBER, 764)]
LX = 80


def avatar(kind, x, y, col):
    c.add(f'<circle cx="{x}" cy="{y}" r="32" fill="{col}" filter="url(#shadow)"/>')
    if kind == "You":
        c.add(
            f'<circle cx="{x}" cy="{y - 8}" r="8.5" fill="#fff"/><path d="M{x - 15},{y + 18} C{x - 15},{y + 3} {x + 15},{y + 3} {x + 15},{y + 18} Z" fill="#fff"/>'  # noqa: E501
        )
    elif kind == "Agent":
        c.add(
            f'<path d="M{x - 13},{y - 9} L{x - 3},{y} L{x - 13},{y + 9} M{x + 2},{y + 10} H{x + 15}" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
        )
    else:
        c.add(
            f'<path d="M{x - 11},{y - 15} H{x + 5} L{x + 12},{y - 8} V{y + 15} H{x - 11} Z" fill="none" stroke="#fff" stroke-width="3.5" stroke-linejoin="round"/>'  # noqa: E501
        )


for i, (name, col, y) in enumerate(LANES):
    with c.anim(0.5 + i * 0.12, 0.4, "pop"):
        avatar(name, LX + 32, y, col)
        c.text(LX + 32, y + 64, name, 21, 700, col, "middle")

# --- You: the request (short excerpt) + scope limits
RX, RY = 200, 290
with c.anim(0.7, 0.5, "rise"):
    c.text(RX + 24, RY - 8, "PROMPT · EDITED EXCERPT", 16, 700, CORAL, ls=2)
    rw = 820
    c.add(
        f'<rect x="{RX}" y="{RY + 6}" width="{rw}" height="112" rx="22" fill="#fff" stroke="{CORAL}" stroke-opacity="0.55" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
    )
    c.add(f'<rect x="{RX}" y="{RY + 6}" width="8" height="112" rx="4" fill="{CORAL}"/>')
    c.text(RX + 34, RY + 52, "“Run the complete general minimal example,", 29, 500, INK)
    c.text(RX + 34, RY + 94, "default configuration, fresh output directory.”", 29, 500, INK)
with c.anim(1.1, 0.4, "left"):
    sx = RX + rw + 30
    c.text(sx, RY + 22, "and it set limits", 19, 500, MUTED)
    c.pill(sx, RY + 58, "no source-code changes", 21, CORAL, "#fff", stroke=CORAL, weight=500, h=40)
    c.pill(sx, RY + 106, "no additional runs", 21, CORAL, "#fff", stroke=CORAL, weight=500, h=40)

# --- Agent: skill -> configuration -> command
AY = 528
STEPS = [("skill", "run-study", True), ("configuration", "S1 preset · default", False)]
x = 300
with c.anim(1.45, 0.4, "draw"):
    c.arrow(f"M{x + 120},{RY + 126} L{x + 120},{AY - 31}", CORAL, 3.5, opacity=0.8)
for k, (cap, val, mono) in enumerate(STEPS):
    with c.anim(1.7 + k * 0.35, 0.4, "pop"):
        c.text(x + 6, AY - 40, cap, 19, 500, MUTED)
        w = c.pill(
            x,
            AY,
            val,
            25,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=400 if mono else 500,
            mono=mono,
            h=54,
        )
    nx = x + w + 70
    with c.anim(1.9 + k * 0.35, 0.3, "draw"):
        c.arrow(f"M{x + w + 12},{AY} L{nx - 12},{AY}", VIOLET, 3.5, opacity=0.7)
    x = nx
TX = x
with c.anim(2.4, 0.3, "fade"):
    c.text(TX + 6, AY - 40, "the project's own command", 19, 500, MUTED)
    tw = measure("$ pixi run demo", 30, 400, True) + 56
    c.add(
        f'<rect x="{TX}" y="{AY - 32}" width="{tw}" height="64" rx="14" fill="{INK}" filter="url(#shadow)"/>'  # noqa: E501
    )
with c.anim(2.55, 0.6, "wipe"):
    c.text(TX + 28, AY + 10, "$", 30, 700, "#8fd3c9", mono=True)
    c.text(
        TX + 28 + measure("$ ", 30, 400, True),
        AY + 10,
        "pixi run demo",
        30,
        400,
        "#ffffff",
        mono=True,
    )
with c.anim(3.2, 0.4, "pop"):
    ox = TX + tw + 26
    c.add(
        f'<circle cx="{ox + 14}" cy="{AY}" r="14" fill="{TEAL}"/><path d="M{ox + 7},{AY} L{ox + 12},{AY + 5} L{ox + 21},{AY - 5}" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
    )
    c.text(ox + 38, AY + 8, "completed", 22, 700, TEAL)

# --- Saved: files + the real plot
SY0 = 626
with c.anim(3.4, 0.4, "draw"):
    c.arrow(f"M{TX + 120},{AY + 38} L{TX + 120},{SY0 - 12}", AMBER, 3.5, opacity=0.85)


def filerow(x, y, name, note=None):
    c.add(
        f'<path d="M{x},{y - 18} H{x + 18} L{x + 26},{y - 10} V{y + 18} H{x} Z" fill="#fff" stroke="{AMBER}" stroke-width="2.5" stroke-linejoin="round"/>'  # noqa: E501
    )
    w = c.text(x + 40, y + 8, name, 23, 400, INK, mono=True)
    if note:
        c.pill(x + 40 + w + 14, y, note, 21, AMBER, "#fff", stroke=AMBER, weight=700, h=38)


with c.anim(3.6, 0.45, "left"):
    filerow(204, SY0 + 46, "minimal_example.executed.ipynb")
    filerow(204, SY0 + 112, "study-result.json", f"grid MAE {MAE:.4f}")
    c.text(204, SY0 + 186, "the answer names what CNP, MFGP and IVR", 21, 400, MUTED)
    c.text(204, SY0 + 216, "produced and points to these plots", 21, 400, MUTED)
# Selected view of the actual saved plot: panels 2 and 3 (CNP estimate, estimate minus truth).
# The heatmap and colour-bar pixels are cropped unchanged from baseline-reconstruction.png; only
# the axes, ticks and colour-bar values are re-set in large vector type, at positions calibrated
# to the original matplotlib axes (measured spines/ticks below, in source-PNG pixels).
from PIL import Image  # noqa: E402

SRC = Image.open(PLOT).convert("RGB")
AX_Y = (32, 317)  # inside the spines, rows 31 and 317
PANELS = [  # (crop x-range, colour-bar x-range, title, ticks [(value, label)], value->source y)
    (
        (396, 671),
        (712, 726),
        "CNP estimate",
        [(0.3, "0.3"), (0.2, "0.2"), (0.1, "0.1")],
        lambda v: 282 - (v - 0.05) / 0.05 * 36.0,
    ),  # ticks 0.35..0.05 at y 66..282
    (
        (814, 1089),
        (1115, 1128),
        "Estimate − truth",
        [(0.03, "+0.03"), (0.0, "0"), (-0.03, "−0.03")],
        lambda v: 174 - v / 0.01 * 36.67,
    ),  # ticks 0.03..-0.03 at y 64..284
]
ASSETS = Path(__file__).resolve().parent / "build"
ASSETS.mkdir(exist_ok=True)
for i, ((x0, x1), (c0, c1), *_) in enumerate(PANELS):
    SRC.crop((x0, AX_Y[0], x1, AX_Y[1])).save(ASSETS / f"view-panel{i}.png")
    SRC.crop((c0, AX_Y[0], c1, AX_Y[1])).save(ASSETS / f"view-cbar{i}.png")

CARD = (940, 606, 1840, 926)
HS = 222  # heatmap height on screen
HW = round(HS * 275 / 285)  # keep the source axes aspect
HY = 662


def sy(ys):
    return HY + (ys - AX_Y[0]) / (AX_Y[1] - AX_Y[0]) * HS


with c.anim(3.9, 0.5, "rise"):
    c.add(
        f'<rect x="{CARD[0]}" y="{CARD[1]}" width="{CARD[2] - CARD[0]}" height="{CARD[3] - CARD[1]}" rx="20" fill="#fff" '  # noqa: E501
        f'stroke="{AMBER}" stroke-opacity="0.5" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
    )
x = CARD[0] + 70
for i, (_, _, title, cticks, vy) in enumerate(PANELS):
    with c.anim(4.1 + 0.3 * i, 0.6, "wipe"):
        c.text(x, HY - 16, title, 23, 700, INK)
        c.add(
            f'<image href="file://{ASSETS / f"view-panel{i}.png"}" x="{x}" y="{HY}" width="{HW}" height="{HS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{x}" y="{HY}" width="{HW}" height="{HS}" fill="none" stroke="{INK}" stroke-opacity="0.6" stroke-width="1.5"/>'  # noqa: E501
        )
        for v, lab in [(-1, "−1"), (0, "0"), (1, "1")]:  # design θ (x) and event condition φ (y)
            tx_ = x + (v + 1) / 2 * HW
            c.add(
                f'<line x1="{tx_}" y1="{HY + HS}" x2="{tx_}" y2="{HY + HS + 7}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.text(tx_, HY + HS + 30, lab, 20, 400, INK, "middle")
            if i == 0:
                ty = HY + (1 - (v + 1) / 2) * HS
                c.add(
                    f'<line x1="{x - 7}" y1="{ty}" x2="{x}" y2="{ty}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
                )
                c.text(x - 12, ty + 7, lab, 20, 400, INK, "end")
        if i == 0:
            c.text(x - 12, HY - 16, "φ", 22, 700, MUTED, "end")
        c.text(x + HW + 16, HY + HS + 30, "θ", 22, 700, MUTED)
        cx = x + HW + 16
        c.add(
            f'<image href="file://{ASSETS / f"view-cbar{i}.png"}" x="{cx}" y="{HY}" width="16" height="{HS}" preserveAspectRatio="none"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{cx}" y="{HY}" width="16" height="{HS}" fill="none" stroke="{INK}" stroke-opacity="0.6" stroke-width="1.2"/>'  # noqa: E501
        )
        for v, lab in cticks:
            ty = sy(vy(v))
            c.add(
                f'<line x1="{cx + 16}" y1="{ty}" x2="{cx + 22}" y2="{ty}" stroke="{INK}" stroke-width="1.5"/>'  # noqa: E501
            )
            c.text(cx + 27, ty + 7, lab, 20, 400, INK)
    x = cx + 27 + 80 + 46
with c.anim(4.6, 0.4, "fade"):
    c.text(204, SY0 + 262, "plot: 2 of its 3 saved panels, enlarged; pixels", 19, 400, MUTED)
    c.text(204, SY0 + 288, "unchanged, axis labels re-set for legibility", 19, 400, MUTED)

c.check()
write_scene("interaction", c.svg())
