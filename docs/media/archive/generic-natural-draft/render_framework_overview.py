"""Render the RESUM_FLEX framework overview video from its authored storyboard.

Maintainer tool. Script, storyboard and layout were authored for this video by
Claude Opus 5.5 (claude-opus-5-5), including the natural-voice revision and
request/action/result scenes (author session recorded in ``REVISION``). Every number on screen is copied from a saved artifact named in the
``evidence`` lists below; every plot is a saved figure or is redrawn from its saved predictions (see
docs/media/framework-assets/PROVENANCE.md). The phase 03b original is preserved in
docs/media/archive/phase03b/.

Narration is an AI-generated voice (OpenAI ``gpt-4o-mini-tts``, voice ``sage``) read from
an offline cache: a JSON manifest that maps each beat's exact narration text, with the
model, voice and instructions it was synthesized with, to a local audio file. This script
never synthesizes speech or calls a network API; a missing or mismatched clip stops the
render. Clips are decoded unchanged (no tempo change, no trimming) and their measured
lengths drive slide timing, captions, transcript and storyboard times.

Requires Pillow; a full render also needs FFmpeg/FFprobe (PATH or ``FRAMEWORK_FFMPEG_DIR``).
``--stills-only`` needs neither audio nor FFmpeg. Writes only ``docs/media/framework-overview*``.

    FRAMEWORK_FFMPEG_DIR=/path/to/ffmpeg/bin PYTHON_WITH_PILLOW scripts/render_framework_overview.py \
        --audio-cache /path/to/narration-manifest.json
"""

# Narration phrases remain intact for editorial review.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
ASSETS = MEDIA / "framework-assets"
STEM = "framework-overview"
W, H, FPS = 1920, 1080, 24
AUTHOR = "Claude Opus 5.5 (claude-opus-5-5)"
REVISION = "release-video revision: Claude Opus 5.5 (claude-opus-5-5), session 664798d2-3aab-4b9a-9e63-7300e1ea89a5"

# Voice the cached clips must have been synthesized with (SIDERIUS intro, v3 instructions).
VOICE = {
    "model": "gpt-4o-mini-tts-2025-03-20",
    "voice": "sage",
    "instructions": "Warm, confident, conversational narrator for a product explainer aimed at "
    "scientists. Speak at a brisk, lively pace, noticeably quicker than a typical documentary "
    "narrator, with natural short pauses at commas and full stops. Clear articulation; "
    "friendly, never salesy.",
}
VOICE_LABEL = f"AI-generated voice (OpenAI {VOICE['model']}, voice {VOICE['voice']})"
SAMPLE_RATE = 24000  # decode rate for cached clips; resampling only, never a tempo change

CREAM = (247, 242, 232)
PAPER = (255, 251, 244)
PURPLE = (76, 46, 131)
PURPLE_D = (50, 30, 88)
LAV = (233, 225, 246)
TEAL = (20, 124, 124)
TEAL_L = (210, 236, 232)
INK = (38, 33, 50)
MUTED = (112, 104, 122)
GREY = (168, 163, 174)
GREY_L = (230, 227, 232)

FONT_DIRS = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/noto")]
FONT_FILES = {
    "regular": ["DejaVuSans.ttf", "NotoSans-Regular.ttf"],
    "bold": ["DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf"],
    "mono": ["DejaVuSansMono.ttf", "NotoSansMono-Regular.ttf"],
}
_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _FONT_CACHE:
        for name in FONT_FILES[kind]:
            for directory in FONT_DIRS:
                if (directory / name).exists():
                    _FONT_CACHE[key] = ImageFont.truetype(str(directory / name), size)
                    break
            if key in _FONT_CACHE:
                break
        else:
            raise RuntimeError(f"No {kind} font found in {FONT_DIRS}")
    return _FONT_CACHE[key]


def wrap(text: str, fnt: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        words, line = para.split(" "), ""
        for word in words:
            trial = f"{line} {word}".strip()
            if fnt.getlength(trial) <= width:
                line = trial
            else:
                if not line:
                    raise ValueError(f"Word too wide for {width}px: {word!r}")
                lines.append(line)
                line = word
        lines.append(line)
    return lines


# --------------------------------------------------------------------------- items
@dataclass
class Item:
    step: int = 0
    until: int = 99

    def visible(self, beat: int) -> bool:
        return self.step <= beat <= self.until


@dataclass
class Text(Item):
    x: int = 0
    y: int = 0
    w: int = 800
    text: str = ""
    size: int = 34
    color: tuple = INK
    kind: str = "regular"
    max_h: int = 400
    align: str = "left"

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        f = font(self.kind, self.size)
        lines = wrap(self.text, f, self.w)
        lh = int(self.size * 1.32)
        if lh * len(lines) > self.max_h:
            raise ValueError(f"Text overflows {self.max_h}px: {self.text[:50]!r}")
        for i, line in enumerate(lines):
            x = self.x if self.align == "left" else self.x + (self.w - f.getlength(line)) / 2
            d.text((x, self.y + i * lh), line, font=f, fill=self.color)


@dataclass
class Bullets(Item):
    x: int = 0
    y: int = 0
    w: int = 800
    rows: list = field(default_factory=list)  # (step, text)
    size: int = 32
    gap: int = 18
    color: tuple = INK
    dot: tuple = TEAL
    max_h: int = 700

    def visible(self, beat: int) -> bool:
        return super().visible(beat) and any(s <= beat for s, _ in self.rows)

    def draw_beat(self, d: ImageDraw.ImageDraw, beat: int) -> None:
        f = font("regular", self.size)
        lh = int(self.size * 1.3)
        y = self.y
        for s, text in self.rows:
            lines = wrap(text, f, self.w - 44)
            if s <= beat:
                cy = y + lh // 2
                d.ellipse((self.x + 4, cy - 7, self.x + 18, cy + 7), fill=self.dot)
                for i, line in enumerate(lines):
                    d.text((self.x + 44, y + i * lh), line, font=f, fill=self.color)
            y += lh * len(lines) + self.gap
        if y - self.y > self.max_h:
            raise ValueError(f"Bullets overflow {self.max_h}px")


@dataclass
class Picture(Item):
    x: int = 0
    y: int = 0
    w: int = 800
    h: int = 500
    path: str = ""
    source: str = ""
    note: str = "Saved artifact"
    placeholder: bool = False  # draw a labeled box while the asset is not yet placed

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        if self.placeholder and not (ROOT / self.path).exists():
            box = (self.x, self.y, self.x + self.w, self.y + self.h - 40)
            d.rounded_rectangle(box, 16, fill=GREY_L)
            dashed_rect(d, box, PURPLE)
            Text(
                x=self.x + 30,
                y=self.y + 30,
                w=self.w - 60,
                size=26,
                color=PURPLE,
                text=f"PENDING ASSET: {self.path}",
            ).draw(d, img)
            return
        pic = Image.open(ROOT / self.path).convert("RGB")
        scale = min((self.w - 24) / pic.width, (self.h - 60) / pic.height)
        size = (int(pic.width * scale), int(pic.height * scale))
        pic = pic.resize(size, Image.LANCZOS)
        cw, ch = size[0] + 24, size[1] + 24
        cx = self.x + (self.w - cw) // 2
        d.rounded_rectangle(
            (cx + 6, self.y + 8, cx + cw + 6, self.y + ch + 8), 16, fill=(226, 218, 206)
        )
        d.rounded_rectangle(
            (cx, self.y, cx + cw, self.y + ch), 16, fill=(255, 255, 255), outline=GREY_L, width=2
        )
        img.paste(pic, (cx + 12, self.y + 12))
        f = font("regular", 20)
        label = f"{self.note}: {self.source}" if self.note else self.source
        d.text((cx, self.y + ch + 14), label, font=f, fill=MUTED)


@dataclass
class Command(Item):
    x: int = 0
    y: int = 0
    w: int = 1000
    text: str = ""
    size: int = 30

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        f = font("mono", self.size)
        lines = wrap(self.text, f, self.w - 110)
        lh = int(self.size * 1.4)
        h = lh * len(lines) + 34
        d.rounded_rectangle((self.x, self.y, self.x + self.w, self.y + h), 18, fill=PURPLE_D)
        d.text((self.x + 28, self.y + 17), "$", font=f, fill=(120, 214, 200))
        for i, line in enumerate(lines):
            d.text((self.x + 70, self.y + 17 + i * lh), line, font=f, fill=CREAM)


@dataclass
class Stat(Item):
    x: int = 0
    y: int = 0
    w: int = 500
    h: int = 150
    value: str = ""
    label: str = ""
    accent: tuple = TEAL
    vsize: int = 46

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        d.rounded_rectangle(
            (self.x, self.y, self.x + self.w, self.y + self.h),
            16,
            fill=PAPER,
            outline=GREY_L,
            width=2,
        )
        d.rounded_rectangle((self.x, self.y, self.x + 12, self.y + self.h), 6, fill=self.accent)
        d.text((self.x + 34, self.y + 14), self.value, font=font("bold", self.vsize), fill=PURPLE)
        Text(
            x=self.x + 34,
            y=self.y + 24 + int(self.vsize * 1.25),
            w=self.w - 60,
            text=self.label,
            size=24,
            color=INK,
            max_h=self.h - int(self.vsize * 1.25) - 30,
        ).draw(d, img)


@dataclass
class Node(Item):
    x: int = 0
    y: int = 0
    w: int = 300
    h: int = 100
    text: str = ""
    fill: tuple = PAPER
    fg: tuple = INK
    outline: tuple = PURPLE
    dashed: bool = False
    size: int = 30
    title: str = ""

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        box = (self.x, self.y, self.x + self.w, self.y + self.h)
        d.rounded_rectangle(
            box, 18, fill=self.fill, outline=None if self.dashed else self.outline, width=3
        )
        if self.dashed:
            dashed_rect(d, box, self.outline)
        f = font("bold" if self.title == "" else "regular", self.size)
        top = self.y
        if self.title:
            tf = font("bold", self.size + 2)
            d.text((self.x + 26, self.y + 18), self.title, font=tf, fill=self.fg)
            top = self.y + int((self.size + 2) * 1.5) + 10
            Bullets(
                x=self.x + 22,
                y=top,
                w=self.w - 44,
                rows=[(0, t) for t in self.text.split("\n")],
                size=self.size - 4,
                color=self.fg,
                dot=self.outline,
                gap=10,
                max_h=self.h - (top - self.y),
            ).draw_beat(d, 0)
            return
        lines = wrap(self.text, f, self.w - 30)
        lh = int(self.size * 1.25)
        y0 = top + (self.h - lh * len(lines)) / 2
        for i, line in enumerate(lines):
            d.text(
                (self.x + (self.w - f.getlength(line)) / 2, y0 + i * lh), line, font=f, fill=self.fg
            )


@dataclass
class Arrow(Item):
    pts: list = field(default_factory=list)
    dashed: bool = False
    color: tuple = PURPLE
    width: int = 4

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        for (x1, y1), (x2, y2) in zip(self.pts, self.pts[1:], strict=False):
            if self.dashed:
                dashed_line(d, (x1, y1), (x2, y2), self.color, self.width)
            else:
                d.line((x1, y1, x2, y2), fill=self.color, width=self.width)
        (x1, y1), (x2, y2) = self.pts[-2], self.pts[-1]
        dx, dy = x2 - x1, y2 - y1
        n = max((dx * dx + dy * dy) ** 0.5, 1)
        ux, uy = dx / n, dy / n
        a, b = (
            (x2 - 18 * ux + 10 * uy, y2 - 18 * uy - 10 * ux),
            (x2 - 18 * ux - 10 * uy, y2 - 18 * uy + 10 * ux),
        )
        d.polygon([(x2, y2), a, b], fill=self.color)


@dataclass
class Bars(Item):
    x: int = 0
    y: int = 0
    w: int = 1200
    rows: list = field(default_factory=list)  # (label, value, color)
    vmax: float = 1.0
    fmt: str = "{:.4f}"

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        lf, vf = font("regular", 30), font("bold", 32)
        for i, (label, value, color) in enumerate(self.rows):
            y = self.y + i * 96
            d.text((self.x, y + 10), label, font=lf, fill=INK)
            bx = self.x + 420
            length = int((self.w - 600) * value / self.vmax)
            d.rounded_rectangle((bx, y, bx + length, y + 62), 10, fill=color)
            d.text((bx + length + 20, y + 12), self.fmt.format(value), font=vf, fill=PURPLE)


@dataclass
class Table(Item):
    x: int = 0
    y: int = 0
    widths: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    size: int = 26
    row_h: int = 50
    header: bool = True

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        total = sum(self.widths)
        d.rounded_rectangle(
            (self.x, self.y, self.x + total, self.y + self.row_h * len(self.rows) + 10),
            14,
            fill=PAPER,
            outline=GREY_L,
            width=2,
        )
        for r, row in enumerate(self.rows):
            y = self.y + 8 + r * self.row_h
            head = self.header and r == 0
            if head:
                d.rectangle((self.x + 2, y - 6, self.x + total - 2, y + self.row_h - 8), fill=LAV)
            x = self.x + 18
            for c, (cell, width) in enumerate(zip(row, self.widths, strict=True)):
                f = font("bold" if head or c == len(row) - 1 else "regular", self.size)
                if f.getlength(cell) > width - 20:
                    raise ValueError(f"Table cell too wide: {cell!r}")
                last = c == len(row) - 1 and not head
                d.text((x, y + 4), cell, font=f, fill=PURPLE if last else INK)
                x += width


def dashed_line(d, p1, p2, color, width, dash=16, gap=11):
    (x1, y1), (x2, y2) = p1, p2
    n = max(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5, 1)
    t = 0.0
    while t < n:
        e = min(t + dash, n)
        d.line(
            (
                x1 + (x2 - x1) * t / n,
                y1 + (y2 - y1) * t / n,
                x1 + (x2 - x1) * e / n,
                y1 + (y2 - y1) * e / n,
            ),
            fill=color,
            width=width,
        )
        t += dash + gap


def dashed_rect(d, box, color):
    x1, y1, x2, y2 = box
    for a, b in (
        ((x1 + 14, y1), (x2 - 14, y1)),
        ((x2, y1 + 14), (x2, y2 - 14)),
        ((x2 - 14, y2), (x1 + 14, y2)),
        ((x1, y2 - 14), (x1, y1 + 14)),
    ):
        dashed_line(d, a, b, color, 3)


# ------------------------------------------------------------------------ storyboard
@dataclass
class Beat:
    caption: str
    say: str | None = None  # pronunciation override for narration only


@dataclass
class Scene:
    sid: str
    chapter: str
    title: str
    beats: list
    items: list
    evidence: list
    commands: list = field(default_factory=list)


S1B = "outputs/s1/delivery-baseline/study-result.json"
S1T = "outputs/s1/delivery-trial/study-result.json"
LB = "outputs/lar-training/phase04c-baseline"
LT = "outputs/lar-training/phase04c-field"
EV4 = "docs/evidence/phase04c"
EV3 = "docs/evidence/phase03b"
FR = f"{EV3}/development-delivery/final-report.json"


def chips(y, labels, x0=120, w=300, h=96, gap=95, size=28, **kw):
    out, arrows = [], []
    for i, label in enumerate(labels):
        x = x0 + i * (w + gap)
        out.append(Node(x=x, y=y, w=w, h=h, text=label, size=size, **kw))
        if i:
            arrows.append(
                Arrow(step=kw.get("step", 0), pts=[(x - gap + 8, y + h // 2), (x - 10, y + h // 2)])
            )
    return out + arrows


PILOT = "docs/media/framework-assets/lar-real-pilot.png"  # saved predictions, displayed per 1000
PILOT_EV = "docs/evidence/real-pilot"


def prompt(label, text, y=195, h=140, step=0, size=28, fill=PAPER, outline=TEAL, until=99):
    """A labeled request box: example prompts and actual requests are named as such."""
    return [
        Node(step=step, until=until, x=120, y=y, w=1680, h=h, text="", fill=fill, outline=outline),
        Text(
            step=step,
            until=until,
            x=150,
            y=y + 14,
            w=1620,
            size=22,
            color=TEAL,
            kind="bold",
            text=label,
        ),
        Text(
            step=step,
            until=until,
            x=150,
            y=y + 48,
            w=1620,
            size=size,
            color=INK,
            max_h=h - 56,
            text=text,
        ),
    ]


def link(a, b, step=None, color=PURPLE, until=99):
    """Arrow from box a to box b, tip on b's edge (left-to-right or top-to-bottom)."""
    step = b.step if step is None else step
    if b.x >= a.x + a.w:  # b to the right of a
        p1, p2 = (a.x + a.w + 3, a.y + a.h // 2), (b.x - 3, b.y + b.h // 2)
    elif b.y >= a.y + a.h:  # b below a
        p1, p2 = (a.x + a.w // 2, a.y + a.h + 3), (b.x + b.w // 2, b.y - 3)
    else:  # b above a
        p1, p2 = (a.x + a.w // 2, a.y - 3), (b.x + b.w // 2, b.y + b.h + 3)
    return Arrow(step=step, until=until, pts=[p1, p2], color=color)


def under(box, text, step=None, size=24, color=MUTED, until=99):
    """A short centered caption under a box."""
    return Text(
        step=box.step if step is None else step,
        until=until,
        x=box.x - 20,
        y=box.y + box.h + 14,
        w=box.w + 40,
        size=size,
        color=color,
        align="center",
        max_h=70,
        text=text,
    )


def box(x, y, w, text, step=0, h=110, size=30, fill=PAPER, outline=PURPLE, **kw):
    return Node(
        step=step, x=x, y=y, w=w, h=h, text=text, size=size, fill=fill, outline=outline, **kw
    )


# Intro
I_HAVE = box(160, 470, 420, "Simulations\nyou already have", step=1, h=130, fill=LAV)
I_MODEL = box(750, 470, 420, "A model learns\nfrom them", step=1, h=130, fill=TEAL_L, outline=TEAL)
I_NEXT = box(1340, 470, 420, "Expected rates +\nwhere to simulate next", step=2, h=130, fill=LAV)
I_ASK = box(160, 740, 330, "You ask", step=3, fill=TEAL_L, outline=TEAL)
I_RUN = box(600, 740, 330, "The agent runs it", step=4)
I_SAVE = box(1040, 740, 330, "Results saved", step=4)
I_DECIDE = box(1480, 740, 280, "You decide", step=4, fill=TEAL_L, outline=TEAL)

# Small example
M_ASK = box(120, 420, 360, "You ask", h=130, fill=TEAL_L, outline=TEAL, until=1)
M_RUN = box(620, 420, 420, "The agent runs\nthe demo", step=1, h=130, until=1)
M_SAVE = box(1180, 420, 420, "Plots + numbers\nin a new folder", step=1, h=130, until=1)
M_Q = box(120, 420, 360, "You ask what\nit found", step=5, h=130, fill=TEAL_L, outline=TEAL)
M_READ = box(620, 420, 420, "The agent reads\nthe saved files", step=5, h=130)
M_ANS = box(1180, 420, 420, "An answer, with\nwhere it came from", step=5, h=130)

# Detector example: four stages
D = [
    box(120, 360, 330, "You ask", fill=TEAL_L, outline=TEAL, until=2),
    box(570, 360, 330, "Prepare\nthe data", step=1, until=2),
    box(1020, 360, 330, "Train on cheap\nsimulations", step=1, until=2),
    box(1470, 360, 330, "Check on precise\nsimulations", step=2, until=2),
]

# Second model: two parallel paths
C_SRC = box(120, 380, 300, "Same data,\nsame settings", step=1, h=300, fill=LAV, until=4)
C_A = box(530, 380, 330, "First model", step=1, until=4)
C_AT = box(1200, 380, 300, "Train + check", step=3, until=4)
C_B = box(530, 570, 330, "New model", step=1, fill=TEAL_L, outline=TEAL, until=4)
C_GATE = box(930, 570, 200, "Run it", step=2, fill=TEAL_L, outline=TEAL, size=28, until=4)
C_BT = box(1200, 570, 300, "Train + check", step=3, until=4)

# Real data: four connected stages
R = [
    box(120, 470, 330, "You ask", fill=LAV, until=4),
    box(570, 470, 330, "Prepare\nthe data", step=1, until=4),
    box(1020, 470, 330, "Train and\npredict", step=3, until=4),
    box(1470, 470, 330, "Check the\nresults", step=4, fill=TEAL_L, outline=TEAL, until=4),
]

# Decisions
N_RES = box(120, 460, 300, "Results saved", size=30)
N_DEC = box(520, 445, 280, "You decide", h=140, size=34, fill=TEAL_L, outline=TEAL)
N_MORE = box(960, 250, 380, "Try another idea", step=1)
N_STOP = box(960, 460, 380, "Stop here", step=1)
N_PICK = box(960, 690, 260, "Pick a model", step=2, size=28)
N_TEST = box(1300, 690, 230, "Test once", step=2, size=28)
N_EXP = box(1610, 690, 190, "Share a\nreport", step=4, size=28)
N_REC = box(
    120, 690, 300, "Recover a\nsynthetic run", step=3, fill=GREY_L, outline=PURPLE, dashed=True
)

# Get started
G = [
    box(120, 380, 360, "Open the project", fill=TEAL_L, outline=TEAL),
    box(560, 380, 360, "Small example", step=1),
    box(1000, 380, 360, "Detector example", step=1),
    box(1440, 380, 360, "Real data", step=2, fill=GREY_L, dashed=True),
]


SCENES = [
    Scene(
        "01-intro",
        "Overview",
        "",
        [
            Beat(
                "This is RESUM_FLEX. It helps you plan expensive physics simulations.",
                "This is RESUM FLEX. It helps you plan expensive physics simulations.",
            ),
            Beat(
                "Some events are rare. Simulating enough of them takes a long time. "
                "So a model learns from the simulations you already have."
            ),
            Beat("It tells you what rates to expect, and where to simulate next."),
            Beat(
                "You don't have to write the pipeline yourself. You ask your coding agent, in Codex or Claude Code."
            ),
            Beat(
                "Here's how the work splits. You ask, and you decide. "
                "The agent runs each step, and saves what it did."
            ),
        ],
        [
            Text(
                x=160,
                y=210,
                w=1600,
                text="RESUM_FLEX",
                size=118,
                color=PURPLE,
                kind="bold",
                max_h=200,
            ),
            Text(
                x=164,
                y=360,
                w=1600,
                size=44,
                color=INK,
                max_h=80,
                text="Plan expensive simulations by asking your coding agent",
            ),
            I_HAVE,
            I_MODEL,
            I_NEXT,
            link(I_HAVE, I_MODEL),
            link(I_MODEL, I_NEXT),
            I_ASK,
            I_RUN,
            I_SAVE,
            I_DECIDE,
            link(I_ASK, I_RUN, color=TEAL),
            link(I_RUN, I_SAVE),
            link(I_SAVE, I_DECIDE),
            Text(
                step=3,
                x=160,
                y=890,
                w=1600,
                size=24,
                color=MUTED,
                text="Codex or Claude Code · both use the same skills from the project folder",
            ),
        ],
        ["CLAUDE.md (pipeline)", "docs/general-minimal-example.md (hosts and shared skills)"],
    ),
    Scene(
        "02-small-example",
        "First example · no detector needed",
        "Start with a small example",
        [
            Beat("How do you start? With a small example that needs no detector at all."),
            Beat(
                "You ask your agent to run it. It runs the demo, and saves everything in a new folder."
            ),
            Beat(
                "Here's how to read the first plot. The model learned how likely an event is, "
                "across a grid where the true answer is known."
            ),
            Beat("Its average error is 0.0105. That's about one percentage point."),
            Beat(
                "The last plot shows where three extra simulations went. "
                "The first one went to the left edge of the range."
            ),
            Beat(
                "Later, you can ask what the run found. The agent reads the saved files, and runs nothing new."
            ),
        ],
        [
            *prompt(
                "EXAMPLE PROMPT",
                "“Run the general minimal example and explain what it found.”",
                y=215,
                h=110,
                until=1,
            ),
            M_ASK,
            M_RUN,
            M_SAVE,
            link(M_ASK, M_RUN, color=TEAL, until=1),
            link(M_RUN, M_SAVE, until=1),
            under(M_RUN, "pixi run demo", until=1),
            Picture(
                step=2,
                until=3,
                x=120,
                y=200,
                w=1680,
                h=600,
                path="docs/images/s1-reconstruction.png",
                source="docs/images/s1-reconstruction.png",
                note="Saved plot",
            ),
            Stat(
                step=3,
                until=3,
                x=620,
                y=800,
                w=680,
                h=120,
                vsize=40,
                value="0.0105",
                label="average error against the known answer",
            ),
            Picture(
                step=4,
                until=4,
                x=120,
                y=200,
                w=1680,
                h=640,
                path="docs/images/s1-ivr.png",
                source="docs/images/s1-ivr.png",
                note="Saved plot",
            ),
            M_Q,
            M_READ,
            M_ANS,
            link(M_Q, M_READ, color=TEAL),
            link(M_READ, M_ANS),
            under(M_READ, "Nothing new runs", step=5, color=TEAL),
        ],
        [
            f"{S1B}: grid_mae 0.0105, first_acquisition θ = −1.0, ivr_trace",
            "docs/general-minimal-example.md (inspect-study-run skill); example prompt shortened",
        ],
        ["pixi run demo"],
    ),
    Scene(
        "03-detector",
        "Second example · synthetic detector data",
        "Train a model on simulated detector data",
        [
            Beat(
                "Next, a detector example. It uses synthetic liquid-argon data, so anyone can run it.",
                "Next, a detector example. It uses synthetic liquid argon data, so anyone can run it.",
            ),
            Beat(
                "You ask for a first model. The agent prepares the data, and trains on cheap simulations."
            ),
            Beat("Then it checks the model on more precise simulations it never saw."),
            Beat(
                "Here's how to read the result. On the left, each dot is one region of the detector. "
                "A perfect prediction sits at zero."
            ),
            Beat("Every dot sits above zero. The model predicts too high, everywhere."),
            Beat(
                "On the right, the crosses are what was observed. "
                "None of them falls inside the model's predicted range."
            ),
        ],
        [
            *prompt(
                "EXAMPLE PROMPT",
                "“Run the synthetic detector baseline and show me how well it does.”",
                y=200,
                h=110,
                until=2,
            ),
            *D,
            *[
                link(a, b, color=TEAL if i == 0 else PURPLE, until=2)
                for i, (a, b) in enumerate(zip(D, D[1:], strict=False))
            ],
            under(D[1], "synthetic inputs", until=2),
            under(D[2], "cheap simulations only", until=2),
            under(D[3], "24 regions it never saw", until=2),
            Picture(
                step=3,
                x=120,
                y=200,
                w=1680,
                h=650,
                path="docs/media/framework-assets/lar-04c-mlp-diagnostics.png",
                source=f"{LB}/diagnostics.png",
                note="Saved plot",
            ),
            Text(
                step=5,
                x=120,
                y=880,
                w=1680,
                size=26,
                color=PURPLE,
                kind="bold",
                align="center",
                text="Average error 0.311 · 0 of 24 regions inside the 95% range",
            ),
        ],
        [
            f"{LB}/training-report.json: diagnostics.regions, verification.mae 0.311, 0/24 inside 95%",
            f"{EV4}/baseline.json",
            "docs/lar-complete-example.md (section 1)",
        ],
        [
            "pixi run lar-research --framework-source integrated --output-dir outputs/lar-training/phase04c-baseline"
        ],
    ),
    Scene(
        "04-second-model",
        "Second example · one change",
        "Try a different model",
        [
            Beat("What would you change? You can ask the agent to suggest one next step."),
            Beat(
                "It suggests another model and saves what will change. "
                "The data and training settings stay the same."
            ),
            Beat(
                "Here you asked for a suggestion only. You can read it, then ask for the new run."
            ),
            Beat("The new model is checked on the same data as the first one."),
            Beat("The new model's average error is a little lower: 0.290, instead of 0.311."),
            Beat("But look at its plot. Every region is still predicted too high."),
            Beat("So neither model wins yet. That's worth knowing before you spend more time."),
        ],
        [
            *prompt(
                "EXAMPLE PROMPT",
                "“Look at the saved results and suggest one next step. Don't run it yet.”",
                y=200,
                h=110,
                until=0,
            ),
            C_SRC,
            C_A,
            C_B,
            C_GATE,
            C_AT,
            C_BT,
            Arrow(step=1, until=4, pts=[(423, 455), (527, 435)]),
            Arrow(step=1, until=4, pts=[(423, 605), (527, 625)], color=TEAL),
            link(C_B, C_GATE, color=TEAL, until=4),
            link(C_GATE, C_BT, color=TEAL, until=4),
            link(C_A, C_AT, until=4),
            Stat(
                step=4,
                until=4,
                x=1560,
                y=375,
                w=240,
                h=120,
                vsize=40,
                value="0.311",
                label="avg. error",
            ),
            Stat(
                step=4,
                until=4,
                x=1560,
                y=565,
                w=240,
                h=120,
                vsize=40,
                value="0.290",
                accent=PURPLE,
                label="avg. error",
            ),
            Arrow(step=4, until=4, pts=[(1503, 435), (1557, 435)]),
            Arrow(step=4, until=4, pts=[(1503, 625), (1557, 625)], color=TEAL),
            Text(
                step=1,
                until=4,
                x=530,
                y=760,
                w=1270,
                size=24,
                color=MUTED,
                align="center",
                text="Average probability error (0–1 scale)",
            ),
            Picture(
                step=5,
                x=120,
                y=200,
                w=1680,
                h=650,
                path="docs/media/framework-assets/lar-04c-field-diagnostics.png",
                source=f"{LT}/diagnostics.png",
                note="Saved plot",
            ),
            Text(
                step=6,
                x=120,
                y=880,
                w=1680,
                size=26,
                color=PURPLE,
                kind="bold",
                align="center",
                text="No winner yet · both predict too high · one run each",
            ),
        ],
        [
            f"{EV4}/proposal.json: config_diff.model (MLP/BLL → Fourier-θ field/BLL), evidence, rationale",
            f"{LT}/training-report.json: verification.mae 0.290, diagnostics.regions",
            f"{EV4}/comparison.json: winner null",
            "docs/lar-complete-example.md (section 2)",
        ],
        [
            "python3 examples/lar_synthetic/trials.py BASELINE --model field --field "
            "diagnostics.residual_y_correlation --rationale '…' --output PROPOSAL",
            "pixi run lar-train --proposal PROPOSAL --output-dir NEW_RUN",
            "python3 examples/lar_synthetic/studies.py compare BASELINE NEW_RUN",
        ],
    ),
    Scene(
        "05-real-data",
        "Real data",
        "Try it on real data",
        [
            Beat("Now, real data. This was the actual request, translated from Chinese."),
            Beat(
                "The agent follows the project's saved data settings and keeps the test data out."
            ),
            Beat("It downloaded only a small, fixed set of development files."),
            Beat(
                "It trained on sixty-four regions of cheap simulations, and made eight predictions."
            ),
            Beat(
                "Then it checked thirty-two regions of more precise simulations. "
                "It also ran everything again, and got the same numbers."
            ),
            Beat(
                "Here's how to read the plot. The larger dots are what was observed. "
                "The vertical bars show the model's predicted ranges. The dashed line is the training average."
            ),
            Beat(
                "On average, about 1.19 photons were detected per 1,000 simulated.",
                "On average, about 1.19 photons were detected per one thousand simulated.",
            ),
            Beat(
                "The model's average error was 0.70 per 1,000. Just using the training average gave "
                "0.51. So the simple average did better.",
                "The model's average error was 0.70 per one thousand. Just using the training average "
                "gave 0.51. So the simple average did better.",
            ),
            Beat(
                "27 of the 32 observed rates fell inside the model's ranges. That is about 84%, below the 95% target.",
                "27 of the 32 observed rates fell inside the model's ranges. That is about 84 percent, below the 95 percent target.",
            ),
            Beat(
                "So this small model didn't beat the simple average. That's useful to learn early."
            ),
        ],
        [
            *prompt(
                "ACTUAL USER REQUEST · translated from Chinese",
                "“Assign an agent to test performance on the real data.”",
                y=230,
                h=120,
                size=36,
                fill=LAV,
                outline=PURPLE,
                until=4,
            ),
            *R,
            *[link(a, b, until=4) for a, b in zip(R, R[1:], strict=False)],
            under(R[1], "Test data kept out\nSmall fixed subset", step=1, until=4),
            under(R[2], "64 training positions\n8 predictions", until=4),
            under(R[3], "32 validation positions\nSame setup, same results", until=4),
            Picture(
                step=5,
                x=120,
                y=195,
                w=1680,
                h=600,
                path=PILOT,
                source="",
                note="",
            ),
            Stat(
                step=6,
                x=120,
                y=775,
                w=540,
                h=140,
                vsize=36,
                value="1.19 per 1,000",
                label="observed detection rate",
            ),
            Stat(
                step=7,
                x=690,
                y=775,
                w=540,
                h=140,
                vsize=36,
                value="0.70 vs 0.51",
                accent=PURPLE,
                label="Model / training average\nError per 1,000 (lower is better)",
            ),
            Stat(
                step=8,
                x=1260,
                y=775,
                w=540,
                h=140,
                vsize=36,
                value="27 of 32",
                label="inside 95.45% predicted ranges",
            ),
            Text(
                step=9,
                x=1070,
                y=680,
                w=600,
                size=20,
                color=MUTED,
                align="center",
                max_h=70,
                text="Development check only; no final test.\n"
                "Original study settings differ; results unavailable.",
            ),
        ],
        [
            f"{PILOT_EV}/verification.json: hf_voxels 32, mae, constant_mae, constant_training_rate, "
            "raw_files_recounted, reserved_outcomes_read 0",
            f"{PILOT_EV}/acceptance.json: cohort (64 LF train, 8 LF unlabeled, 32 HF validation), "
            "original_split_seed, subset_seed",
            f"{PILOT_EV}/replay-verification.json; {PILOT} (saved predictions rendered per 1000; see plot provenance)",
            "docs/lar-real-pilot.md (coverage: 27/32 observed HF rates in nominal 95.45% predictive intervals)",
        ],
        ["pixi run lar-real-pilot"],
    ),
    Scene(
        "06-decide",
        "Your decisions",
        "Check the results and choose what to do next",
        [
            Beat(
                "After each step, you decide what happens next. Every run keeps its settings and results."
            ),
            Beat("You can try another idea, or stop here."),
            Beat(
                "In the synthetic example, you can also pick a model and test it once. "
                "The test data is kept aside until you ask. The real-data check has no test step."
            ),
            Beat(
                "If a synthetic run stops partway, the agent can recover it. "
                "Finished training is kept. Training cut off midway is not resumed."
            ),
            Beat("And you can share a readable report of what you found."),
        ],
        [
            N_RES,
            Text(
                x=120,
                y=365,
                w=300,
                size=22,
                color=MUTED,
                max_h=70,
                align="center",
                text="Real data: fixed check only",
            ),
            N_DEC,
            link(N_RES, N_DEC),
            N_MORE,
            N_STOP,
            Arrow(step=1, pts=[(803, 480), (957, 310)], color=TEAL),
            Arrow(step=1, pts=[(803, 515), (957, 515)], color=TEAL),
            N_PICK,
            N_TEST,
            Arrow(step=2, pts=[(803, 550), (957, 735)], color=TEAL),
            link(N_PICK, N_TEST),
            Text(
                step=2,
                x=960,
                y=640,
                w=840,
                size=24,
                color=PURPLE,
                kind="bold",
                text="Synthetic example only",
            ),
            N_REC,
            link(N_REC, N_RES, step=3, color=GREY),
            N_EXP,
            link(N_TEST, N_EXP),
        ],
        [
            ".agents/skills/*/SKILL.md",
            "docs/lar-complete-example.md (sections 3–4): recovery, selection, finalization, export",
            "docs/study-recovery.md (no partial optimizer resume), docs/study-finalization.md",
        ],
        [
            "pixi run lar-train --resume RUN",
            "pixi run lar-select RUN --reason '…'",
            "pixi run lar-finalize RUN",
            "pixi run study-export lar RUN --output-dir DELIVERY",
        ],
    ),
    Scene(
        "07-start",
        "Get started",
        "Open the project and try it",
        [
            Beat("Ready to try it? Open the project in Codex or Claude Code."),
            Beat("Start with the small example. Then try the synthetic detector example."),
            Beat("If you have access to the real data, you can run the real-data check too."),
            Beat("Ask for the step you need. Read the plots. Decide what to try next."),
        ],
        [
            *G,
            *[link(a, b) for a, b in zip(G, G[1:], strict=False)],
            under(G[0], "Codex or Claude Code"),
            under(G[1], "pixi run demo"),
            under(G[2], "pixi run lar-research\n--framework-source integrated"),
            under(G[3], "needs data access\npixi run lar-real-pilot"),
            Text(
                step=3,
                x=120,
                y=650,
                w=1680,
                size=46,
                color=PURPLE,
                kind="bold",
                align="center",
                text="Read the plots. Decide what comes next.",
            ),
            Text(
                step=3,
                x=120,
                y=790,
                w=1680,
                size=22,
                color=MUTED,
                max_h=100,
                align="center",
                text="Video by Claude Opus 5.5 · AI-generated narration",
            ),
        ],
        [
            "docs/general-minimal-example.md",
            "docs/lar-complete-example.md",
            "docs/lar-real-pilot.md",
            "docs/media/framework-overview.md",
        ],
    ),
]


# --------------------------------------------------------------------------- render
# Scenes whose lowest element sits near the caption band get one-line cues (limit 60 chars).
SHORT_CUES = {"02-small-example", "03-detector", "04-second-model", "05-real-data", "07-start"}


def render_still(scene: Scene, beat: int, index: int) -> Image.Image:
    img = Image.new("RGB", (W, H), CREAM)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 14), fill=PURPLE)
    d.rectangle((0, 14, int(W * (index + 1) / len(SCENES)), 22), fill=TEAL)
    if scene.title:
        d.text((120, 70), scene.chapter.upper(), font=font("bold", 28), fill=TEAL)
        d.text((120, 112), scene.title, font=font("bold", 58), fill=PURPLE)
    for item in scene.items:
        if not item.visible(beat):
            continue
        if isinstance(item, Bullets):
            item.draw_beat(d, beat)
        else:
            item.draw(d, img)
    f = font("regular", 22)
    d.text((120, H - 52), "RESUM_FLEX · framework overview", font=f, fill=MUTED)
    tag = f"{index + 1:02d} / {len(SCENES):02d}"
    d.text((W - 120 - f.getlength(tag), H - 52), tag, font=f, fill=MUTED)
    return img


class AudioCache:
    """Offline narration clips from a JSON manifest; never synthesizes.

    Manifest: ``{"model", "voice", "instructions", "clips": [{"text", "file"}, ...]}``, with
    ``file`` relative to the manifest. Voice metadata must equal ``VOICE`` and each beat's
    narration must match a clip's ``text`` exactly.
    """

    def __init__(self, manifest: Path) -> None:
        if not manifest.is_file():
            raise SystemExit(f"Audio cache manifest not found: {manifest}")
        data = json.loads(manifest.read_text())
        meta = {k: data.get(k) for k in VOICE}
        if meta != VOICE:
            diff = sorted(k for k in VOICE if meta[k] != VOICE[k])
            raise SystemExit(f"Audio cache {manifest}: voice metadata mismatch in {diff}")
        self.manifest = manifest
        self.clips: dict[str, Path] = {}
        for clip in data.get("clips", []):
            if clip["text"] in self.clips:
                raise SystemExit(f"Audio cache {manifest}: duplicate text {clip['text'][:60]!r}")
            path = manifest.parent / clip["file"]
            if path.is_file() and clip.get("sha256") and sha256(path) != clip["sha256"]:
                raise SystemExit(f"Audio cache clip checksum mismatch: {path.name}")
            self.clips[clip["text"]] = path

    def missing(self, texts: list[str]) -> list[str]:
        """Texts with no manifest entry or no audio file."""
        return [t for t in texts if t not in self.clips or not self.clips[t].is_file()]

    def pcm(self, text: str) -> bytes:
        """Decode a clip to 16-bit mono PCM at ``SAMPLE_RATE`` without changing its timing."""
        return subprocess.run(
            [tool("ffmpeg"), "-v", "error", "-i", str(self.clips[text])]
            + ["-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
            check=True,
            capture_output=True,
        ).stdout


def stamp(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def caption_chunks(
    text: str, start: float, end: float, limit: int = 96
) -> list[tuple[float, float, str]]:
    """Split one narrated sentence into balanced cues timed by character share."""
    n = -(-len(text) // limit)
    target = len(text) / n
    parts, current = [], ""
    for word in text.split(" "):
        trial = f"{current} {word}".strip()
        if current and len(parts) < n - 1 and len(trial) > target and len(current) >= target * 0.6:
            parts.append(current)
            current = word
        else:
            current = trial
    parts.append(current)
    total = sum(len(p) for p in parts)
    out, t = [], start
    for p in parts:
        dt = (end - start) * len(p) / total
        out.append((t, t + dt, p))
        t += dt
    return out


def tool(name: str) -> str:
    directory = os.environ.get("FRAMEWORK_FFMPEG_DIR")
    path = str(Path(directory) / name) if directory else shutil.which(name)
    if not path or not Path(path).exists():
        raise RuntimeError(f"{name} not found; set FRAMEWORK_FFMPEG_DIR")
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--audio-cache",
        type=Path,
        help="JSON manifest of cached narration clips (required unless --stills-only)",
    )
    parser.add_argument(
        "--stills-only",
        action="store_true",
        help="write one still per beat to a temporary folder and stop; needs no audio or FFmpeg",
    )
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="framework-video-"))
    if args.stills_only:
        for si, scene in enumerate(SCENES):
            for bi in range(len(scene.beats)):
                render_still(scene, bi, si).save(work / f"preview_{si:02d}_{bi:02d}.png")
        print(f"stills: {work}")
        return
    if args.audio_cache is None:
        raise SystemExit("--audio-cache is required for a full render")
    absent = [
        i.path
        for s in SCENES
        for i in s.items
        if isinstance(i, Picture) and not (ROOT / i.path).exists()
    ]
    if absent:
        raise SystemExit(f"Picture assets not placed yet: {absent}")
    cache = AudioCache(args.audio_cache)
    missing = cache.missing([b.say or b.caption for s in SCENES for b in s.beats])
    if missing:
        listing = "\n".join(f"  {t}" for t in missing)
        raise SystemExit(
            f"{len(missing)} narration clips missing from {cache.manifest}:\n{listing}"
        )

    lead, gap, tail, blend_scene, blend_beat = 0.5, 0.38, 0.6, 14, 7
    sr = SAMPLE_RATE
    audio, timeline, cues, frame_list = bytearray(), [], [], []
    clock, prev = 0.0, None
    for si, scene in enumerate(SCENES):
        scene_start = clock
        beats_out = []
        for bi, beat in enumerate(scene.beats):
            still = render_still(scene, bi, si)
            still_path = work / f"s{si:02d}b{bi:02d}.jpg"
            still.save(still_path, quality=94, subsampling=0)
            pcm = cache.pcm(beat.say or beat.caption)
            pre = lead if bi == 0 else 0.0
            post = gap + (tail if bi == len(scene.beats) - 1 else 0.0)
            speech_dur = len(pcm) / 2 / sr
            audio += b"\0\0" * int(round(pre * sr)) + pcm + b"\0\0" * int(round(post * sr))
            start = clock + pre
            end = start + speech_dur
            seg_end = len(audio) / 2 / sr
            cues += caption_chunks(
                beat.caption, start, end, limit=60 if scene.sid in SHORT_CUES else 96
            )
            beats_out.append(
                {
                    "caption": beat.caption,
                    "narration": beat.say or beat.caption,
                    "audio": str(cache.clips[beat.say or beat.caption]),
                    "start": round(start, 3),
                    "end": round(end, 3),
                }
            )
            n_blend = blend_scene if bi == 0 else blend_beat
            if prev is not None:
                for k in range(1, n_blend + 1):
                    fp = work / f"s{si:02d}b{bi:02d}x{k:02d}.jpg"
                    Image.blend(prev, still, k / (n_blend + 1)).save(fp, quality=92)
                    frame_list.append((fp, 1 / FPS))
                frame_list.append((still_path, seg_end - clock - n_blend / FPS))
            else:
                frame_list.append((still_path, seg_end - clock))
            clock, prev = seg_end, still
        timeline.append(
            {
                "id": scene.sid,
                "chapter": scene.chapter,
                "title": scene.title,
                "start": round(scene_start, 3),
                "end": round(clock, 3),
                "beats": beats_out,
                "commands": scene.commands,
                "evidence": scene.evidence,
                "visuals": [
                    {
                        "type": type(i).__name__,
                        "step": i.step,
                        **({"asset": i.path, "source": i.source} if isinstance(i, Picture) else {}),
                    }
                    for i in scene.items
                ],
            }
        )
    total = clock
    print(f"narrated timeline: {total:.2f}s  work: {work}")

    wav = work / "narration.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(audio))
    # Frame-exact sequence: each entry covers [round(t0*FPS), round(t1*FPS)) of the narration
    # clock, so slide changes cannot drift from the measured audio segments.
    seq = work / "seq"
    seq.mkdir()
    t, index = 0.0, 0
    for path, dur in frame_list:
        t += dur
        stop = round(t * FPS)
        while index < stop:
            (seq / f"f{index:06d}.jpg").symlink_to(path)
            index += 1
    mp4 = MEDIA / f"{STEM}.mp4"
    subprocess.run(
        [
            tool("ffmpeg"),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(seq / "f%06d.jpg"),
            "-i",
            str(wav),
            "-vf",
            "scale=in_range=pc:out_range=tv,format=yuv420p",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-r",
            str(FPS),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-tune",
            "stillimage",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-t",
            f"{total:.3f}",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )

    vtt = ["WEBVTT", ""]
    for i, (a, b, text) in enumerate(cues, 1):
        closing = a >= timeline[-1]["start"]
        settings = " line:82%" if closing else ""
        caption = f"<c.closing>{text}</c>" if closing else text
        vtt += [str(i), f"{stamp(a)} --> {stamp(b)}{settings}", caption, ""]
    (MEDIA / f"{STEM}.vtt").write_text("\n".join(vtt))

    md = [
        "# RESUM_FLEX framework overview — transcript",
        "",
        f"Authored by {AUTHOR}; {REVISION}. Narration: {VOICE_LABEL}, from cached clips. "
        f"Times are measured narration clip times in `{STEM}.mp4`.",
        "",
    ]
    for scene in timeline:
        md += [
            f"## {scene['start']:.1f}s — {scene['chapter']}"
            + (f": {scene['title']}" if scene["title"] else ""),
            "",
        ]
        md += [f"- [{b['start']:.1f}–{b['end']:.1f}s] {b['caption']}" for b in scene["beats"]]
        md.append("")
    (MEDIA / f"{STEM}-transcript.md").write_text("\n".join(md))

    probe = json.loads(
        subprocess.run(
            [
                tool("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,pix_fmt,width,height,sample_rate",
                "-of",
                "json",
                str(mp4),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    board = {
        "title": "RESUM_FLEX framework overview",
        "author": AUTHOR,
        "renderer": "scripts/render_framework_overview.py",
        "narration": {
            **VOICE,
            "disclosure": VOICE_LABEL,
            "audio_cache": str(cache.manifest),
            "audio_cache_sha256": sha256(cache.manifest),
            "timing": "measured cached clip lengths; no tempo change or trimming",
        },
        "resolution": [W, H],
        "fps": FPS,
        "duration": round(total, 3),
        "probe": probe,
        "mp4_sha256": sha256(mp4),
        "revision": REVISION,
        "archives": ["docs/media/archive/phase03b", "docs/media/archive/phase04c"],
        "regenerate": "FRAMEWORK_FFMPEG_DIR=<ffmpeg bin> <python with Pillow> "
        "scripts/render_framework_overview.py --audio-cache <manifest.json>",
        "scenes": timeline,
    }
    (MEDIA / f"{STEM}-storyboard.json").write_text(
        json.dumps(board, indent=2, ensure_ascii=False) + "\n"
    )
    sb = [
        "# RESUM_FLEX framework overview — storyboard",
        "",
        f"Authored by {AUTHOR}; {REVISION}. Generated from `SCENES` in `scripts/render_framework_overview.py`; edit there.",
        f"Duration {total:.1f}s, {W}x{H} @ {FPS} fps. Narration: {VOICE_LABEL}.",
        "",
        "| Scene | Time (s) | Visuals | Commands shown/documented | Evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in timeline:
        vis = ", ".join(sorted({v["type"] for v in s["visuals"]}))
        assets = "; ".join(f"`{v['source']}`" for v in s["visuals"] if "source" in v)
        sb.append(
            f"| {s['id']} {s['chapter']} | {s['start']:.1f}–{s['end']:.1f} | {vis}"
            + (f"; {assets}" if assets else "")
            + " | "
            + "<br>".join(f"`{c}`" for c in s["commands"])
            + " | "
            + "<br>".join(s["evidence"])
            + " |"
        )
    (MEDIA / f"{STEM}-storyboard.md").write_text("\n".join(sb) + "\n")
    print(json.dumps(probe))


if __name__ == "__main__":
    main()
