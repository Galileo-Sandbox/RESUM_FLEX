"""Episode 4 scenes: work with the research agent (recorded Claude Code session, edited replay).

Facts: docs/evidence/video-series/demo/narration-input.json (turns 01-04: exact prompts, invoked
skills, successful commands) and results.json. Turn 04 invoked execute-study-trial and then ran
the compare COMMAND; no compare-study-runs skill call occurred, so none is shown. The accepted
capability map (capabilities.py) and interaction scene (interaction.py) are reused as built.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from covers import cover
from plots import demo_result
from scenes_e1 import header
from scenes_e2 import check_icon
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
    measure,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEMO = json.loads((REPO / "docs/evidence/video-series/demo/narration-input.json").read_text())
TURNS = {t["id"]: t for t in DEMO["turns"]}
assert TURNS["02"]["invoked_skills"] == ["diagnose-study"]
assert TURNS["03"]["invoked_skills"] == ["propose-study-trial"]
assert (
    TURNS["04"]["invoked_skills"] == ["execute-study-trial"]
    and len(TURNS["04"]["successful_commands"]) == 2
)
STRIP = [
    ("1", "run the example"),
    ("2", "inspect only"),
    ("3", "propose, don't run"),
    ("4", "run + compare, one request"),
]


def built_svg(stem):
    """An accepted scene as built by its own source (interaction.py / capabilities.py)."""
    import subprocess
    import sys

    p = HERE / "build" / f"{stem}.svg"
    if not p.is_file():
        subprocess.run([sys.executable, str(HERE / f"{stem}.py")], check=True)
    return p.read_text()


def retime(svg, factor, offset=0.0):
    """Stretch an accepted scene's reveal times so they follow the narration (durations unchanged)."""  # noqa: E501
    return re.sub(
        r'data-a="([\d.]+) ([\d.]+) (\w+)"',
        lambda m: f'data-a="{float(m.group(1)) * factor + offset:.3f} {m.group(2)} {m.group(3)}"',
        svg,
    )


def strip(c, active, t0):
    with c.anim(t0, 0.5, "fade"):
        x, y = 80, 240
        for i, (n, s) in enumerate(STRIP):
            on = i + 1 == active
            c.add(
                f'<circle cx="{x + 16}" cy="{y - 8}" r="16" fill="{INK if on else "none"}" stroke="{INK if on else FAINT}" stroke-width="2"/>'  # noqa: E501
            )
            c.text(x + 16, y - 1, n, 19, 700, "#fff" if on else MUTED, "middle", check=False)
            w = c.text(x + 42, y, s, 22, 700 if on else 400, INK if on else MUTED)
            x += 42 + w + 26
            if i < 3:
                c.add(
                    f'<line x1="{x - 16}" y1="{y - 8}" x2="{x - 4}" y2="{y - 8}" stroke="{FAINT}" stroke-width="2.5"/>'  # noqa: E501
                )
                x += 8


def badge(c):
    bw = measure("EDITED REPLAY OF A RECORDED SESSION", 19, 700) + 4 * 35 + 60
    c.add(
        f'<rect x="{1840 - bw}" y="74" width="{bw}" height="44" rx="10" fill="{AMBER_L}" stroke="{AMBER}" stroke-width="2"/>'  # noqa: E501
    )
    c.add(f'<circle cx="{1840 - bw + 22}" cy="96" r="6" fill="{AMBER}"/>')
    c.text(1840 - bw + 38, 103, "EDITED REPLAY OF A RECORDED SESSION", 19, 700, AMBER, ls=4)


def avatar(c, kind, x, y, col):
    c.add(f'<circle cx="{x}" cy="{y}" r="30" fill="{col}" filter="url(#shadow)"/>')
    if kind == "You":
        c.add(
            f'<circle cx="{x}" cy="{y - 8}" r="8" fill="#fff"/><path d="M{x - 14},{y + 17} C{x - 14},{y + 3} {x + 14},{y + 3} {x + 14},{y + 17} Z" fill="#fff"/>'  # noqa: E501
        )
    elif kind == "Agent":
        c.add(
            f'<path d="M{x - 12},{y - 9} L{x - 3},{y} L{x - 12},{y + 9} M{x + 2},{y + 10} H{x + 14}" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
        )
    else:
        c.add(
            f'<path d="M{x - 10},{y - 14} H{x + 5} L{x + 11},{y - 8} V{y + 14} H{x - 10} Z" fill="none" stroke="#fff" stroke-width="3.5" stroke-linejoin="round"/>'  # noqa: E501
        )
    c.text(x, y + 60, kind, 20, 700, col, "middle")


def turn_scene(bt, n, title, prompt, limits, steps, saved, saved_beat):
    """You (prompt excerpt + limits) -> Agent (skill / commands) -> Saved (result)."""
    c = Canvas()
    c.background(
        [
            (1450, 760, 640, 240, AMBER_L, 0.5),
            (900, 520, 760, 160, VIOLET_L, 0.45),
            (420, 330, 520, 170, CORAL_L, 0.4),
        ]
    )
    with c.anim(0.0, 0.5, "left"):
        c.text(80, 104, f"EPISODE 4 · TURN {n}", 24, 700, VIOLET, ls=5)
        c.text(80, 176, title, 54, 700, INK)
    with c.anim(0.2, 0.4, "fade"):
        badge(c)
    strip(c, n, 0.3)
    for k, (kind, col, y) in enumerate(
        [("You", CORAL, 360), ("Agent", VIOLET, 560), ("Saved", AMBER, 770)]
    ):
        with c.anim(0.4 + 0.1 * k, 0.4, "pop"):
            avatar(c, kind, 112, y, col)
    RX, RY = 200, 296
    with c.anim(bt[0], 0.5, "rise"):
        c.text(RX + 24, RY - 8, "PROMPT · EDITED EXCERPT", 16, 700, CORAL, ls=2)
        c.add(
            f'<rect x="{RX}" y="{RY + 6}" width="1040" height="{40 + 42 * len(prompt)}" rx="22" fill="#fff" stroke="{CORAL}" stroke-opacity="0.55" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
        )
        c.add(
            f'<rect x="{RX}" y="{RY + 6}" width="8" height="{40 + 42 * len(prompt)}" rx="4" fill="{CORAL}"/>'  # noqa: E501
        )
        for k, ln in enumerate(prompt):
            c.text(RX + 34, RY + 52 + k * 42, ln, 27, 500, INK)
    with c.anim(bt[0] + 1.2, 0.4, "left"):
        for k, s in enumerate(limits):
            c.pill(1280, RY + 30 + k * 52, s, 20, CORAL, "#fff", stroke=CORAL, weight=500, h=40)
    x, AY = 230, 560
    prev = None
    for k, (cap, val, kind, beat) in enumerate(steps):
        with c.anim(bt[beat] + 0.5 * k, 0.4, "pop"):
            c.text(x + 4, AY - 42, cap, 19, 500, MUTED)
            if kind == "cmd":
                w = measure(val, 25, 400, True) + 56
                c.add(
                    f'<rect x="{x}" y="{AY - 30}" width="{w}" height="60" rx="14" fill="{INK}" filter="url(#shadow)"/>'  # noqa: E501
                )
                c.text(x + 28, AY + 9, val, 25, 400, "#fff", mono=True)
            else:
                w = c.pill(
                    x, AY, val, 25, VIOLET, "#fff", stroke=VIOLET, weight=400, mono=True, h=56
                )
        if prev is not None:
            with c.anim(bt[beat] + 0.5 * k - 0.2, 0.3, "draw"):
                c.arrow(f"M{prev + 10},{AY} L{x - 12},{AY}", VIOLET, 3.5, opacity=0.6)
        prev = x + w
        x += w + 70
    with c.anim(bt[saved_beat], 0.5, "rise"):
        saved(c)
    return c


# ----------------------------------------------------------------------------- cover
def e4_cover(bt, length):
    def right(c):
        nodes = [
            (1150, 330, "You", CORAL, "physics question · scope", -82),
            (1600, 330, "Agent", VIOLET, "supported skills · commands", -82),
            (1375, 640, "Saved", AMBER, "files you can open", 94),
        ]
        for k, (x, y, kind, col, lab, ly) in enumerate(nodes):
            with c.anim(0.8 + 0.4 * k, 0.4, "pop"):
                c.add(f'<circle cx="{x}" cy="{y}" r="58" fill="{col}" filter="url(#shadow)"/>')
                if kind == "You":
                    c.add(
                        f'<circle cx="{x}" cy="{y - 14}" r="15" fill="#fff"/><path d="M{x - 26},{y + 32} C{x - 26},{y + 6} {x + 26},{y + 6} {x + 26},{y + 32} Z" fill="#fff"/>'  # noqa: E501
                    )
                elif kind == "Agent":
                    c.add(
                        f'<path d="M{x - 22},{y - 16} L{x - 5},{y} L{x - 22},{y + 16} M{x + 4},{y + 18} H{x + 26}" fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
                    )
                else:
                    c.add(
                        f'<path d="M{x - 18},{y - 26} H{x + 9} L{x + 20},{y - 15} V{y + 26} H{x - 18} Z" fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round"/>'  # noqa: E501
                    )
                c.text(x, y + ly, lab, 21, 500, MUTED, "middle")
        with c.anim(2.2, 0.6, "draw"):
            c.arrow("M1216,330 L1534,330", INK, 4, opacity=0.5)
            c.arrow("M1570,384 L1424,580", INK, 4, opacity=0.5)
            c.arrow("M1330,582 L1180,398", INK, 4, opacity=0.5, dash="8 8")
        with c.anim(2.8, 0.4, "fade"):
            c.text(1375, 316, "request", 20, 700, INK, "middle")
            c.text(1590, 500, "evidence", 20, 700, INK, "middle")
            c.text(1140, 500, "you decide next", 20, 700, INK, "middle")

    return cover(
        4,
        ["Work with the", "Research Agent"],
        [("request", CORAL), ("skill", VIOLET), ("saved files", AMBER)],
        [
            ("A recorded session, turn by turn", CORAL),
            ("Inspect, propose, then run + compare", VIOLET),
            ("What you can ask for", TEAL),
            ("Who decides what", INK),
        ],
        right,
        bt,
    )


# ----------------------------------------------------------------------------- turn 1: the accepted interaction scene  # noqa: E501
def remap(svg, anchors):
    """Piecewise-linear map of an accepted scene's reveal times onto narration beats."""
    import numpy as np

    xs, ys = zip(*anchors, strict=False)
    return re.sub(
        r'data-a="([\d.]+) ([\d.]+) (\w+)"',
        lambda m: (
            f'data-a="{float(np.interp(float(m.group(1)), xs, ys)):.3f} {m.group(2)} {m.group(3)}"'
        ),
        svg,
    )


def e4_ask(bt, length):
    # interaction.py reveal times: prompt 0.7-1.1, agent steps 1.45-2.4, command 2.4-3.2, saved 3.4-4.6  # noqa: E501
    svg = built_svg("interaction")
    return remap(
        svg,
        [
            (0.0, 0.2),
            (1.1, bt[1]),
            (1.45, bt[2]),
            (2.4, bt[3]),
            (3.35, bt[3] + 3.0),
            (3.4, bt[4]),
            (4.6, bt[4] + 1.5),
        ],
    )


# ----------------------------------------------------------------------------- turn 2: inspect only
def e4_inspect(bt, length):
    base = demo_result("baseline")
    from plots import s1

    tr = s1()["ivr_trace"]
    vals = [tr[0]["before"]] + [s["after"] for s in tr]

    def saved(c):
        X, Y = 230, 700
        c.add(
            f'<rect x="{X}" y="{Y}" width="1610" height="150" rx="22" fill="#fff" stroke="{AMBER}" stroke-opacity="0.6" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(X + 28, Y + 48, "an explanation, from the saved result", 24, 700, INK)
        c.pill(
            X + 28,
            Y + 102,
            f"grid error {base['grid_mae']:.4f}",
            22,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=44,
        )
        c.text(X + 330, Y + 84, "saved integrated predictive variance", 21, 700, VIOLET)
        for k, v in enumerate(vals):
            h = v / vals[0] * 36
            c.add(
                f'<rect x="{X + 330 + k * 60}" y="{Y + 138 - h:.0f}" width="42" height="{h:.0f}" rx="6" fill="{VIOLET}" fill-opacity="{0.35 + 0.15 * k}"/>'  # noqa: E501
            )
        c.text(X + 590, Y + 130, f"{vals[0]:.4f} → {vals[-1]:.4f}", 21, 500, INK)
        c.pill(
            X + 880,
            Y + 102,
            "fell · does not establish better accuracy",
            20,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=42,
        )
        c.pill(
            X + 1360, Y + 46, "nothing launched", 20, TEAL, "#fff", stroke=TEAL, weight=700, h=40
        )

    return turn_scene(
        bt,
        2,
        "Inspect only",
        [
            "“Inspect that saved run only … Do not train, acquire new",
            "points, install packages, or fill in missing measurements.”",
        ],
        ["no training", "no new points", "no installs"],
        [
            ("skill", "diagnose-study", "skill", 1),
            ("read-only command", "s1_studies.py diagnose", "cmd", 1),
        ],
        saved,
        2,
    )


# ----------------------------------------------------------------------------- turn 3: propose, don't run  # noqa: E501
def e4_propose(bt, length):
    base = demo_result("baseline")

    def saved(c):
        X, Y = 230, 680
        c.add(
            f'<rect x="{X}" y="{Y}" width="1100" height="190" rx="22" fill="{AMBER}" fill-opacity="0.12" stroke="{AMBER}" stroke-width="2.5"/>'  # noqa: E501
        )
        c.text(X + 28, Y + 46, "proposal file", 26, 700, INK)
        c.text(
            X + 28, Y + 92, f"baseline fingerprint  {base['sha256'][:12]}…", 21, 400, INK, mono=True
        )
        c.text(X + 28, Y + 128, "training.seed  0 → 1", 21, 400, INK, mono=True)
        c.text(
            X + 28,
            Y + 164,
            "rationale: structured, mostly negative grid residual",
            21,
            400,
            INK,
            mono=True,
        )

    c = turn_scene(
        bt,
        3,
        "Propose, but don't run",
        [
            "“Propose one CNP training sampling-seed repeat … Save the",
            "proposal … but do not execute it.”",
        ],
        ["save, don't run", "grid + IVR evidence only"],
        [
            ("skill", "propose-study-trial", "skill", 1),
            ("writer command", "s1_studies.py propose", "cmd", 1),
        ],
        saved,
        2,
    )
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(1380, 770, "not executed", 26, CORAL, "#fff", stroke=CORAL, weight=700, h=54)
    return c


# ----------------------------------------------------------------------------- turn 4: one request, two steps  # noqa: E501
def e4_authorize(bt, length):
    base, trial = demo_result("baseline"), demo_result("trial")

    def saved(c):
        X, Y = 230, 700
        c.add(
            f'<rect x="{X}" y="{Y}" width="1610" height="150" rx="22" fill="#fff" stroke="{AMBER}" stroke-opacity="0.6" stroke-width="2" filter="url(#soft)"/>'  # noqa: E501
        )
        c.text(
            X + 28,
            Y + 48,
            "new folder: follow-up run  ·  comparison of the saved pair",
            24,
            700,
            INK,
        )
        c.pill(
            X + 28,
            Y + 102,
            f"grid error {base['grid_mae']:.4f} → {trial['grid_mae']:.4f}",
            22,
            CORAL,
            "#fff",
            stroke=CORAL,
            weight=700,
            h=44,
        )
        c.pill(
            X + 430, Y + 102, "compatible: true", 22, TEAL, "#fff", stroke=TEAL, weight=700, h=44
        )
        c.pill(
            X + 690,
            Y + 102,
            "winner: null",
            22,
            INK,
            "#fff",
            stroke=FAINT,
            weight=700,
            h=44,
            mono=True,
        )
        c.text(X + 900, Y + 110, "no claim either setting is reliably better", 21, 500, MUTED)

    return turn_scene(
        bt,
        4,
        "One request, two steps",
        [
            "“Run the saved proposal … then compare it with the baseline …",
            "without asking me to approve each internal stage.”",
        ],
        ["covers run and compare", "no extra experiments"],
        [
            ("skill", "execute-study-trial", "skill", 1),
            ("run command", "pixi run demo --proposal", "cmd", 1),
            ("then the compare command (no separate skill)", "s1_studies.py compare", "cmd", 1),
        ],
        saved,
        2,
    )


# ----------------------------------------------------------------------------- accepted capability map, progressive focus  # noqa: E501
def e4_capabilities(bt, length):
    svg = built_svg("capabilities")
    # capabilities.py reveal times: header/host 0-1.3, fan 1.2-2.1, groups 1.5-2.6, legend 2.5-3.0,
    # focus dims 3.3, example band 3.4-5.55. All groups are in place before the camera zooms (beat 2);  # noqa: E501
    # the dims and the S1 example band follow beat 4 and unfold until beat 5.
    svg = remap(
        svg,
        [
            (0.0, 0.2),
            (2.6, bt[1]),
            (3.0, bt[1] + 1.2),
            (3.3, bt[4] - 0.4),
            (3.4, bt[4]),
            (5.6, max(bt[5], bt[4] + 3.0)),
        ],
    )
    c = Canvas()
    with c.anim(bt[1], 0.4, "pop"):
        c.pill(
            1000,
            238,
            "independent: start at any one whose inputs exist",
            20,
            VIOLET,
            "#fff",
            stroke=VIOLET,
            weight=700,
            h=40,
        )
    c.g(bt[4] - 0.5, 0.4, "out")  # leaves before the example band arrives
    with c.anim(bt[3], 0.4, "pop"):
        c.pill(
            80,
            812,
            "S1: one run command holds the whole CNP → GP → IVR example",
            22,
            TEAL,
            "#fff",
            stroke=TEAL,
            weight=700,
            h=46,
        )
    c.end()
    support = [
        (7, "S1", "follow-ups change the training sampling seed", TEAL),
        (
            8,
            "synthetic LAr",
            "documented MLP or field model (sine/cosine coordinate features) + bounded settings",
            BLUE_(),
        ),
        (9, "real LAr", "runs its fixed pilot, or reads saved results", AMBER),
    ]
    with c.anim(bt[6], 0.5, "fade"):
        c.add('<rect x="72" y="704" width="1776" height="216" rx="26" fill="#f6f4ef"/>')
        c.add(
            f'<rect x="80" y="712" width="1760" height="200" rx="26" fill="#fff" stroke="{INK}" stroke-opacity="0.25" stroke-width="2"/>'  # noqa: E501
        )
        c.text(112, 752, "WHAT EACH APPLICATION SUPPORTS", 17, 700, MUTED, ls=2)
    for k, (b, a, s, col) in enumerate(support):
        with c.anim(bt[b], 0.4, "left"):
            y = 796 + k * 42
            c.add(f'<circle cx="122" cy="{y - 8}" r="9" fill="{col}"/>')
            c.text(146, y, a, 23, 700, col)
            c.text(146 + measure(a, 23, 700) + 18, y, s, 22, 400, INK)
    with c.anim(bt[10], 0.4, "pop"):
        c.pill(
            1430,
            752,
            "full field lists: docs/contracts",
            18,
            MUTED,
            "#fff",
            stroke=FAINT,
            weight=500,
            h=36,
        )
    overlay = "\n".join(c.out)
    # readable focus (as in the accepted 10-second proof): magnify the read-only and try-one-change
    # groups while inspection vs execution is explained, return to the full map for S1's single run
    # command, then ease down to the example band and the support box; captions stay fixed.
    cam = [
        [0.0, 1.0, 960, 540],
        [bt[2], 1.0, 960, 540],
        [bt[2] + 1.2, 1.62, 782, 470],
        [bt[3] - 0.6, 1.62, 782, 470],
        [bt[3] + 0.6, 1.0, 960, 540],
        [bt[4], 1.0, 960, 540],
        [bt[4] + 1.0, 1.08, 960, 740],
        [bt[10], 1.08, 960, 740],
        [bt[10] + 1.0, 1.0, 960, 540],
    ]
    return svg.replace("</svg>", overlay + "\n</svg>"), cam


def BLUE_():
    from style import BLUE

    return BLUE


# ----------------------------------------------------------------------------- who decides what
def e4_roles(bt, length):
    c = Canvas()
    c.background(
        [
            (450, 540, 560, 320, CORAL_L, 0.4),
            (1450, 540, 560, 320, VIOLET_L, 0.45),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 4 · RESPONSIBILITIES", "Who decides what", bt[0])
    cols = [
        (
            80,
            "You decide",
            CORAL,
            1,
            [
                "the physics question and target",
                "the data split and exposure",
                "the resources and scope",
                "what counts as a fair evaluation",
            ],
        ),
        (
            980,
            "The agent does",
            VIOLET,
            2,
            [
                "finds the supported command",
                "runs it within your scope",
                "checks the evidence, reports gaps",
                "proposes one change, with a reason",
            ],
        ),
    ]
    for x, head, col, b, rows in cols:
        with c.anim(bt[b], 0.4, "fade"):
            c.add(
                f'<rect x="{x}" y="260" width="860" height="440" rx="28" fill="#fff" stroke="{col}" stroke-width="2.5" filter="url(#soft)"/>'  # noqa: E501
            )
            c.text(x + 36, 322, head, 32, 700, col)
        for k, r in enumerate(rows):
            with c.anim(bt[b] + 0.9 + 0.9 * k, 0.4, "left"):
                y = 400 + k * 76
                c.add(f'<circle cx="{x + 50}" cy="{y - 8}" r="8" fill="{col}"/>')
                c.text(x + 74, y, r, 27, 500, INK)
    with c.anim(bt[3], 0.5, "rise"):
        c.add(
            f'<rect x="80" y="740" width="1760" height="120" rx="24" fill="{AMBER_L}" fill-opacity="0.6" stroke="{AMBER}" stroke-width="2"/>'  # noqa: E501
        )
        c.text(
            112,
            792,
            "Whether a change is scientifically worth it is still your call.",
            28,
            700,
            INK,
        )
        c.text(
            112, 834, "A command that succeeds is not proof that the model is right.", 23, 500, INK
        )
    return c


# ----------------------------------------------------------------------------- try it yourself
def e4_start(bt, length):
    c = Canvas()
    c.background(
        [
            (450, 540, 560, 320, TEAL_L, 0.45),
            (1450, 540, 560, 320, VIOLET_L, 0.4),
            (300, 160, 400, 140, SKY, 0.6),
        ]
    )
    header(c, "EPISODE 4 · GET STARTED", "Try it yourself", bt[0])
    steps = [
        (0, "open the project in Codex or Claude Code", None, VIOLET),
        (1, "run the S1 example", "pixi run demo", TEAL),
        (1, "then the synthetic liquid-argon examples", "no data access needed", BLUE_()),
        (2, "on the synthetic study: propose, run, compare", None, CORAL),
        (
            3,
            "with NERSC access: the same real pilot",
            "development files only · a new folder per run",
            AMBER,
        ),
    ]
    for k, (b, a, s, col) in enumerate(steps):
        with c.anim(bt[b] + (0.8 if k == 2 else 0.3), 0.4, "left"):
            y = 270 + k * 112
            c.add(
                f'<rect x="80" y="{y}" width="1240" height="92" rx="20" fill="#fff" stroke="{col}" stroke-opacity="0.7" stroke-width="2.5"/>'  # noqa: E501
            )
            c.circle_num(126, y + 46, str(k + 1), col, r=20, size=21)
            c.text(166, y + (40 if s else 56), a, 27, 700, INK)
            if s:
                if s.startswith("pixi"):
                    c.text(166, y + 76, s, 22, 400, MUTED, mono=True)
                else:
                    c.text(166, y + 76, s, 20, 400, MUTED)
    with c.anim(bt[4], 0.5, "rise"):
        c.add(
            f'<rect x="1380" y="270" width="460" height="540" rx="26" fill="{VIOLET}" fill-opacity="0.08" stroke="{VIOLET}" stroke-width="2"/>'  # noqa: E501
        )
        for k, s in enumerate(
            ["ask for the step you need", "check the counts and plots", "decide what to try next"]
        ):
            y = 360 + k * 150
            check_icon(c, 1430, y - 8, VIOLET)
            c.text(1466, y, s, 25, 700, INK)
    return c


BUILDERS = {
    "e4-cover": e4_cover,
    "e4-ask": e4_ask,
    "e4-inspect": e4_inspect,
    "e4-propose": e4_propose,
    "e4-authorize": e4_authorize,
    "e4-capabilities": e4_capabilities,
    "e4-roles": e4_roles,
    "e4-start": e4_start,
}
