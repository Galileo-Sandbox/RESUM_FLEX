"""Sample 2: capability map, "What you can ask the agent to do".

Facts: docs/study-capabilities.md and docs/contracts/study-capabilities.json in the merged
RESUM_FLEX checkout (path passed with --contracts; default the video worktree copy). Support
dots are derived from the JSON `integrations[].skills` lists, not typed by hand.

Hierarchy: You -> host (top right) -> fan out to five loose groups of independent skills
(no arrows between skills: they are entry points, not a pipeline). Each skill carries three
support dots (S1 / synthetic LAr / real LAr pilot). Bottom band: one real S1 example,
saved run + seed 1 + reason -> propose-study-trial -> proposal file. Full fields stay in docs.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: E402  # noqa: E402
    AMBER,
    AMBER_L,
    BLUE,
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
    write_scene,
)

ap = argparse.ArgumentParser()
ap.add_argument(
    "--contracts",
    default=str(Path(__file__).resolve().parents[2] / "docs/contracts/study-capabilities.json"),
)
args = ap.parse_args()
spec = json.loads(Path(args.contracts).read_text())
APPS = [
    ("s1", "S1 example", TEAL),
    ("lar-synthetic", "Synthetic LAr research", BLUE),
    ("lar-real", "Real LAr pilot", AMBER),
]
support = {
    a: set(next(i for i in spec["integrations"] if i["id"] == a)["skills"]) for a, _, _ in APPS
}
ALL = {s["id"] for s in spec["skills"]}

GROUPS = [
    ("RUN & EXPORT", ["run-study", "export-study"]),
    ("READ SAVED RESULTS", ["inspect-study-run", "diagnose-study", "compare-study-runs"]),
    ("TRY ONE CHANGE", ["propose-study-trial", "execute-study-trial", "recover-study-run"]),
    ("CHOOSE & FINALIZE", ["select-study-model", "finalize-study"]),
    ("APPLICATION-SPECIFIC", ["prepare-lar-study", "train-lar-study", "run-lar-real-pilot"]),
]
assert sorted(sum((g for _, g in GROUPS), [])) == sorted(ALL), (
    "groups must cover the 13 documented skills"
)
FOCUS = "propose-study-trial"

c = Canvas()
c.background(
    [
        (1500, 200, 520, 200, VIOLET_L, 0.5),
        (900, 480, 760, 260, TEAL_L, 0.45),
        (300, 820, 420, 200, CORAL_L, 0.4),
        (1500, 820, 520, 180, SKY, 0.6),
    ]
)

# ---------------------------------------------------------------- title
with c.anim(0.0, 0.5, "left"):
    c.add('<g data-a="3.3 0.5 dim">')
    c.text(100, 104, "RESUM_FLEX · EPISODE 4", 24, 700, VIOLET, ls=5)
    c.text(100, 180, "What you can ask the agent to do", 58, 700, INK)
    c.end()
with c.anim(0.3, 0.5, "rise"):
    c.add('<g data-a="3.3 0.5 dim">')
    c.text(100, 236, "Independent skills: start at any one whose inputs exist", 30, 400, MUTED)
    c.end()

# ---------------------------------------------------------------- you -> host
TY = 140
HOST_TX = 1840 - max(measure("Host agent", 28, 700), measure("Claude Code or Codex", 21))
HX = HOST_TX - 58
YOU_TX = (
    HX - 56 - 80 - 24 - max(measure("You", 28, 700), measure("question · scope · approval", 21))
)
YX = YOU_TX - 58
with c.anim(0.5, 0.4, "pop"):
    c.add('<g data-a="3.3 0.5 dim">')
    c.add(f'<circle cx="{YX}" cy="{TY}" r="42" fill="{CORAL}" filter="url(#shadow)"/>')
    c.add(
        f'<circle cx="{YX}" cy="{TY - 11}" r="11" fill="#fff"/>'
        f'<path d="M{YX - 20},{TY + 24} C{YX - 20},{TY + 4} {YX + 20},{TY + 4} {YX + 20},{TY + 24} Z" fill="#fff"/>'  # noqa: E501
    )
    c.text(YX + 58, TY - 4, "You", 28, 700, INK)
    c.text(YX + 58, TY + 26, "question · scope · approval", 21, 400, MUTED)
    c.end()
with c.anim(0.8, 0.3, "draw"):
    c.add('<g data-a="3.3 0.5 dim">')
    c.arrow(f"M{HX - 56 - 80},{TY} L{HX - 56},{TY}", INK, 4, opacity=0.6)
    c.end()
with c.anim(0.9, 0.4, "pop"):
    c.add('<g data-a="3.3 0.5 dim">')
    c.add(
        f'<rect x="{HX - 42}" y="{TY - 42}" width="84" height="84" rx="20" fill="{VIOLET}" filter="url(#shadow)"/>'  # noqa: E501
    )
    c.add(
        f'<path d="M{HX - 18},{TY - 12} L{HX - 4},{TY} L{HX - 18},{TY + 12} M{HX + 2},{TY + 14} H{HX + 20}" '  # noqa: E501
        f'fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
    )
    c.text(HX + 58, TY - 4, "Host agent", 28, 700, INK)
    c.text(HX + 58, TY + 26, "Claude Code or Codex", 21, 400, MUTED)
    c.end()

# ---------------------------------------------------------------- skill groups
GX0, GG, GY, GH = 80, 14, 352, 268
GW = (1760 - 4 * GG) / 5
cols = [GX0 + i * (GW + GG) for i in range(5)]
# fan-out: host picks whichever skill a request needs (one curve per group, none between skills)
with c.anim(1.2, 0.9, "draw"):
    c.add('<g data-a="3.3 0.5 dim">')
    for x0 in cols:
        cx = x0 + GW / 2
        c.add(
            f'<path d="M{HX},{TY + 46} C{HX},{TY + 150} {cx},{GY - 110} {cx},{GY - 8}" fill="none" '
            f'stroke="{VIOLET}" stroke-opacity="0.45" stroke-width="3" stroke-linecap="round"/>'
        )
        c.add(f'<circle cx="{cx}" cy="{GY - 8}" r="5" fill="{VIOLET}" fill-opacity="0.6"/>')
    c.end()


def dots(xr, y, skill):
    for k, (a, _, col) in enumerate(APPS):
        x = xr - 14 - (2 - k) * 19
        if skill in support[a]:
            c.add(f'<circle cx="{x}" cy="{y}" r="7" fill="{col}"/>')
        else:
            c.add(
                f'<circle cx="{x}" cy="{y}" r="6" fill="none" stroke="{FAINT}" stroke-width="2.2"/>'
            )


for i, (head, skills) in enumerate(GROUPS):
    x0 = cols[i]
    c.g(1.5 + i * 0.16, 0.5, "rise", f'id="col{i}"')
    c.add('<g data-a="3.3 0.5 dim">')
    read_only = head.startswith("READ")
    c.add(
        f'<rect x="{x0}" y="{GY}" width="{GW}" height="{GH}" rx="24" fill="{TEAL_L if read_only else "#fff"}" '  # noqa: E501
        f'fill-opacity="{0.55 if read_only else 0.6}" stroke="{TEAL if read_only else FAINT}" stroke-opacity="0.6" stroke-width="2"/>'  # noqa: E501
    )
    c.text(x0 + 22, GY + 40, head, 17, 700, TEAL if read_only else MUTED, ls=2)
    if read_only:  # eye glyph = read-only
        ex, ey = x0 + GW - 40, GY + 34
        c.add(
            f'<path d="M{ex - 16},{ey} C{ex - 8},{ey - 11} {ex + 8},{ey - 11} {ex + 16},{ey} C{ex + 8},{ey + 11} {ex - 8},{ey + 11} {ex - 16},{ey} Z" '  # noqa: E501
            f'fill="none" stroke="{TEAL}" stroke-width="2.5" stroke-linejoin="round"/><circle cx="{ex}" cy="{ey}" r="4.5" fill="{TEAL}"/>'  # noqa: E501
        )
    c.end()
    for j, s in enumerate(skills):
        y = GY + 92 + j * 60
        if s != FOCUS:
            c.add('<g data-a="3.3 0.5 dim">')
        foc = s == FOCUS
        c.add(
            f'<rect x="{x0 + 14}" y="{y - 25}" width="{GW - 28}" height="50" rx="25" fill="#fff" '
            f'stroke="{CORAL if foc else FAINT}" stroke-width="{3 if foc else 1.5}"/>'
        )
        lw = c.text(x0 + 30, y + 7, s, 21, 400, INK, mono=True)
        assert x0 + 30 + lw + 8 < x0 + GW - 14 - 14 - 2 * 19 - 7, (
            f"label {s} runs into its support dots"
        )
        dots(x0 + GW - 14, y, s)
        if s != FOCUS:
            c.end()
    c.end()

# legend: application support
LY = 670
with c.anim(2.5, 0.5, "fade"):
    c.add('<g data-a="3.3 0.5 dim">')
    x = 100
    x += c.text(x, LY + 8, "Supported in", 22, 700, INK) + 22
    for _a, name, col in APPS:
        c.add(f'<circle cx="{x + 8}" cy="{LY}" r="8" fill="{col}"/>')
        x += 24 + c.text(x + 24, LY + 8, name, 22, 500, INK) + 30
    c.add(f'<circle cx="{x + 8}" cy="{LY}" r="7" fill="none" stroke="{FAINT}" stroke-width="2.2"/>')
    x += 24 + c.text(x + 24, LY + 8, "not supported", 22, 400, MUTED) + 30
    c.text(1840, LY + 8, "real LAr: fixed pilot + reading its saved results", 20, 400, MUTED, "end")
    c.end()

# ---------------------------------------------------------------- one example, up close
BY0, BY1 = 712, 912
with c.anim(3.4, 0.5, "fade"):
    c.add(
        f'<rect x="80" y="{BY0}" width="1760" height="{BY1 - BY0}" rx="28" fill="#fff" fill-opacity="0.85" '  # noqa: E501
        f'stroke="{CORAL}" stroke-opacity="0.35" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
    )
    c.text(132, BY0 + 44, "ONE REAL EXAMPLE · S1", 17, 700, CORAL, ls=2)
    c.text(132, BY0 + 88, "inputs", 19, 500, MUTED)

FY = BY0 + 138
with c.anim(3.6, 0.5, "left"):
    x = 132
    for s in ["saved S1 run", "seed 1", "reason"]:
        x += c.pill(x, FY, s, 23, INK, "#fff", stroke=FAINT, weight=500) + 12
IN_END = x
with c.anim(4.0, 0.3, "draw"):
    c.arrow(f"M{IN_END + 8},{FY} L{IN_END + 70},{FY}", CORAL, 4)
SX = IN_END + 86
with c.anim(4.2, 0.4, "pop"):
    c.text(SX, BY0 + 88, "skill", 19, 500, MUTED)
    sw = c.pill(SX, FY, FOCUS, 25, INK, "#fff", stroke=CORAL, weight=400, mono=True, h=52)
    c.add(
        f'<rect x="{SX - 1}" y="{FY - 27}" width="{sw + 2}" height="54" rx="27" fill="none" stroke="{CORAL}" stroke-width="3"/>'  # noqa: E501
    )
with c.anim(4.5, 0.3, "draw"):
    c.arrow(f"M{SX + sw + 12},{FY} L{SX + sw + 74},{FY}", CORAL, 4)
CX0 = SX + sw + 90
with c.anim(4.7, 0.5, "rise"):
    c.text(CX0, BY0 + 88, "saved file", 19, 500, MUTED)

    def M(t):
        return measure(t, 21, 400, True)

    row = M("baseline hash") + 34 + M("training.seed 0") + 8 + 22 + 8 + M("1")
    cw, cy0, ch = 50 + 22 + row + 30, BY0 + 106, 82
    c.add(
        f'<rect x="{CX0}" y="{cy0 - 4}" width="{cw}" height="{ch + 8}" rx="16" fill="{AMBER_L}" fill-opacity="0.55" stroke="{AMBER}" stroke-opacity="0.7" stroke-width="2"/>'  # noqa: E501
    )
    fx, fy = CX0 + 22, cy0 + 14
    c.add(
        f'<path d="M{fx},{fy} H{fx + 22} L{fx + 32},{fy + 10} V{fy + 46} H{fx} Z M{fx + 22},{fy} V{fy + 10} H{fx + 32}" '  # noqa: E501
        f'fill="#fff" stroke="{AMBER}" stroke-width="2.5" stroke-linejoin="round"/>'  # noqa: E501
    )
    c.text(fx + 50, cy0 + 34, "proposal file", 24, 700, INK)
    x = fx + 50
    x += c.text(x, cy0 + 68, "baseline hash", 21, 400, INK, mono=True) + 12
    c.add(f'<circle cx="{x + 5}" cy="{cy0 + 61}" r="3" fill="{MUTED}"/>')
    x += 22
    x += c.text(x, cy0 + 68, "training.seed 0", 21, 400, INK, mono=True) + 8
    c.add(
        f'<path d="M{x},{cy0 + 61} H{x + 22} M{x + 15},{cy0 + 55} L{x + 22},{cy0 + 61} L{x + 15},{cy0 + 67}" '  # noqa: E501
        f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
    )
    c.text(x + 30, cy0 + 68, "1", 21, 700, CORAL, mono=True)
with c.anim(5.2, 0.35, "pop"):
    sw_ = measure("not executed", 22, 700) * 1.06 + 36
    c.pill(
        min(CX0 + cw + 30, 1806 - sw_),
        FY,
        "not executed",
        22,
        CORAL,
        "#fff",
        stroke=CORAL,
        weight=700,
        h=44,
    )
with c.anim(3.4, 0.5, "fade"):
    c.text(1806, BY0 + 44, "full input/output fields live in docs/contracts", 19, 400, MUTED, "end")

c.check()
write_scene("capabilities", c.svg())
