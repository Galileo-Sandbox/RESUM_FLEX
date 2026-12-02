"""Render the RESUM_FLEX framework overview video from its authored storyboard.

Maintainer tool. Script, storyboard and layout were authored for this video by
Claude Opus 5.5 (claude-opus-5-5), including the natural-voice revision and
request/action/result scenes (author session recorded in ``REVISION``). Every number on screen is copied from a saved artifact named in the
``evidence`` lists below; every plot is a saved figure or is redrawn from its saved predictions (see
docs/media/framework-assets/PROVENANCE.md). The phase 03b original is preserved in
docs/media/archive/phase03b/.

Narration is an AI-generated voice (OpenAI ``gpt-4o-mini-tts``, voice ``sage``) read from
an offline cache: a JSON manifest that maps each scene's exact narration text, with the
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
import math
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


@dataclass
class Glyphs(Item):
    """Simple physics/ML illustration primitives (schematics, never measured geometry).

    ops: ("dot", x, y, r, fill) · ("ring", x, y, r, color, width) · ("line", x1, y1, x2, y2,
    color, width) · ("rect", x1, y1, x2, y2, fill, outline) · ("arc", x1, y1, x2, y2, start,
    end, color, width) · ("label", x, y, text, size, color, bold)
    """

    ops: list = field(default_factory=list)

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
        for kind, *a in self.ops:
            if kind == "dot":
                x, y, r, fill = a
                d.ellipse((x - r, y - r, x + r, y + r), fill=fill)
            elif kind == "ring":
                x, y, r, color, width = a
                d.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)
            elif kind == "line":
                x1, y1, x2, y2, color, width = a
                d.line((x1, y1, x2, y2), fill=color, width=width)
            elif kind == "rect":
                x1, y1, x2, y2, fill, outline = a
                d.rectangle((x1, y1, x2, y2), fill=fill, outline=outline, width=2)
            elif kind == "arc":
                x1, y1, x2, y2, start, end, color, width = a
                d.arc((x1, y1, x2, y2), start, end, fill=color, width=width)
            elif kind == "label":
                x, y, text, size, color, bold = a
                d.text((x, y), text, font=font("bold" if bold else "regular", size), fill=color)


def grid_ops(x, y, cols, rows, cell, hot):
    """Schematic voxel grid; ``hot`` = (col, row) is highlighted."""
    ops = [("rect", x, y, x + cols * cell, y + rows * cell, PAPER, GREY)]
    for c in range(1, cols):
        ops.append(("line", x + c * cell, y, x + c * cell, y + rows * cell, GREY_L, 2))
    for r in range(1, rows):
        ops.append(("line", x, y + r * cell, x + cols * cell, y + r * cell, GREY_L, 2))
    hc, hr = hot
    ops.append(
        (
            "rect",
            x + hc * cell,
            y + hr * cell,
            x + (hc + 1) * cell,
            y + (hr + 1) * cell,
            LAV,
            PURPLE,
        )
    )
    return ops


def network_ops(x, y, w, h, layers, last=GREY, rest=GREY_L, node=PURPLE_D):
    """Fully connected network glyph: columns of neurons; the final connections drawn in ``last``."""
    cols = [
        [(x + i * w / (len(layers) - 1), y + h * (j + 1) / (n + 1)) for j in range(n)]
        for i, n in enumerate(layers)
    ]
    ops = []
    for i, (a, b) in enumerate(zip(cols, cols[1:], strict=False)):
        color = last if i == len(cols) - 2 else rest
        ops += [("line", *p, *q, color, 2 if color == rest else 3) for p in a for q in b]
    ops += [("dot", px, py, 11, node) for col in cols for px, py in col]
    return ops


def hist_ops(x, y, w, h, values, color, mark=None, mark_color=TEAL):
    """Bar histogram glyph on a baseline; ``mark`` highlights one bar index."""
    peak, bw = max(values), w / len(values)
    ops = [("line", x, y + h, x + w, y + h, INK, 2)]
    for i, v in enumerate(values):
        top = y + h - h * v / peak
        fill = mark_color if i == mark else color
        ops.append(("rect", x + i * bw + 3, top, x + (i + 1) * bw - 3, y + h, fill, fill))
    return ops


def binomial(n, p, kmax):
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(kmax)]


def gaussian(n, width):
    return [math.exp(-0.5 * ((i - (n - 1) / 2) / width) ** 2) for i in range(n)]


def photon(x, y, dx, dy, color=GREY, step=0, until=99, width=3):
    """One emitted photon: emission point and direction arrow (schematic)."""
    return [
        Glyphs(step=step, until=until, ops=[("dot", x, y, 8, color)]),
        Arrow(step=step, until=until, pts=[(x, y), (x + dx, y + dy)], color=color, width=width),
    ]


def lock_ops(x, y, color=MUTED):
    return [
        ("arc", x + 8, y, x + 40, y + 36, 180, 360, color, 5),
        ("rect", x, y + 18, x + 48, y + 56, GREY_L, color),
    ]


def eq(step, y, text, defs, until=99, x=120, w=1680, size=40):
    """One equation line plus a definitions line (symbols defined in plain words)."""
    return [
        Text(
            step=step,
            until=until,
            x=x,
            y=y,
            w=w,
            size=size,
            color=PURPLE,
            kind="bold",
            align="center",
            max_h=70,
            text=text,
        ),
        Text(
            step=step,
            until=until,
            x=x,
            y=y + 62,
            w=w,
            size=24,
            color=MUTED,
            align="center",
            max_h=70,
            text=defs,
        ),
    ]


def scene_narration(scene: Scene) -> str:
    """The exact text synthesized as one clip per scene (beats joined by spaces)."""
    return " ".join(b.say or b.caption for b in scene.beats)


# Scene 2 network position and inputs
IN_C = box(120, 250, 330, "voxel centre c", h=80, size=28, fill=LAV)
IN_X = box(120, 350, 330, "offset Δx", h=80, size=28, fill=LAV)
IN_P = box(120, 450, 330, "momentum p", h=80, size=28, fill=LAV)
NET_X, NET_Y, NET_W, NET_H = 560, 240, 330, 300
OUT_P = box(
    1000, 340, 300, "detection\nprobability", step=1, h=100, size=28, fill=TEAL_L, outline=TEAL
)
AVG = box(1420, 340, 380, "average over the\nvoxel's photons", step=2, h=100, size=28)

# Scene 3 warm-up flow
W_ASK = box(120, 380, 400, "You ask", step=1, until=1, fill=TEAL_L, outline=TEAL)
W_RUN = box(660, 380, 420, "pixi run demo", step=1, until=1)
W_NB = box(1220, 380, 400, "saved notebook", step=1, until=1)
W_TOY = box(
    120,
    330,
    820,
    "Toy: network → Gaussian process\n→ three new simulations",
    step=4,
    h=150,
    size=30,
    fill=TEAL_L,
    outline=TEAL,
)
W_LAR = box(
    980,
    330,
    820,
    "LAr pilot: network + Bayesian last\nlayer · no Gaussian process",
    step=4,
    h=150,
    size=30,
    fill=GREY_L,
    dashed=True,
)

# Scene 4 split flow
SP_M = box(120, 345, 330, "Application\nmanifests", step=1, h=120, size=28)
SP_S = box(560, 345, 430, "Reconstruct declared\nsplit (seed 42)", step=1, h=120, size=28, fill=LAV)
SP_T = box(
    1110,
    330,
    690,
    "Reserved test positions\nexcluded · not downloaded",
    step=2,
    h=100,
    size=28,
    fill=GREY_L,
    dashed=True,
)
SP_D = box(
    1110,
    450,
    690,
    "Fixed small development set\nselection seed 20261202",
    step=3,
    h=100,
    size=28,
    fill=TEAL_L,
    outline=TEAL,
)
COHORT = [  # (step, label, photons, colour, value text)
    (4, "Training · 64 × 1,500", 96000, TEAL, "96,000 photons · 123 detected"),
    (5, "Checkpoint choice · 16 × 1,500", 24000, PURPLE, "24,000 photons"),
    (6, "Input-only prediction · 8 × 1,500", 12000, GREY, "12,000 photons"),
    (7, "High-fidelity check · 32 × 5,000", 160000, PURPLE_D, "160,000 photons"),
]

# Scene 5 lanes and donor protocol
L1 = box(120, 220, 520, "Checkpoint choice", step=1, until=4, h=90, fill=LAV)
L2 = box(700, 220, 520, "Development score", step=2, until=4, h=90, fill=TEAL_L, outline=TEAL)
L3 = box(1280, 220, 520, "Final test", step=3, until=4, h=90, fill=GREY_L, dashed=True)
L2B = box(
    700,
    350,
    520,
    "32 high-fidelity voxels\nobserved k/N vs prediction",
    step=2,
    until=4,
    h=130,
    size=28,
)
OWN_A = box(120, 230, 360, "8 input-only\nvoxels", step=5, h=110, size=28, fill=LAV)
OWN_B = box(560, 230, 420, "own photon inputs\n→ prediction", step=5, h=110, size=28)
DON_A = box(120, 410, 360, "32 scored\nvoxels", step=6, h=110, size=28, fill=TEAL_L, outline=TEAL)
DON_B = box(560, 410, 420, "declared donor-\nscoring protocol", step=6, h=110, size=28)
DX, DY, DS = 1110, 380, 200  # donor voxel square; target square at DX + 360


def donor_ops():
    ops = [
        ("rect", DX, DY, DX + DS, DY + DS, PAPER, GREY),
        ("rect", DX + 360, DY, DX + 360 + DS, DY + DS, LAV, PURPLE),
    ]
    ops += [
        ("dot", DX + DS // 2, DY + DS // 2, 6, GREY),
        ("dot", DX + 360 + DS // 2, DY + DS // 2, 9, PURPLE),
    ]
    for ox, oy in [(-50, -40), (40, -60), (55, 45), (-35, 55)]:
        ops.append(("dot", DX + DS // 2 + ox, DY + DS // 2 + oy, 7, TEAL))
        ops.append(("dot", DX + 360 + DS // 2 + ox, DY + DS // 2 + oy, 7, TEAL))
    ops.append(("label", DX + 10, DY + DS + 12, "donor voxel", 24, MUTED, False))
    ops.append(("label", DX + 370, DY + DS + 12, "target keeps centre c", 24, PURPLE, True))
    return ops


# Scene 8 checks and synthetic follow-up
K = [
    box(120, 300, 360, "Recount 112\nraw files", step=1, until=3, h=120, size=28),
    box(560, 300, 360, "Recompute likelihood\nindependently", step=1, until=3, h=120, size=28),
    box(1000, 300, 360, "Rerun training\n+ scoring", step=1, until=3, h=120, size=28),
    box(
        1440,
        300,
        360,
        "Arrays identical\n(same machine)",
        step=1,
        until=3,
        h=120,
        size=28,
        fill=TEAL_L,
        outline=TEAL,
    ),
]
NEXT = box(
    120,
    520,
    820,
    "Next: residuals vs position\n→ one hypothesis",
    step=2,
    until=3,
    h=120,
    size=28,
    dashed=True,
)
REALFIX = box(
    980,
    520,
    820,
    "Real pilot: a fixed run,\nno tuning loop",
    step=3,
    until=3,
    h=120,
    size=28,
    fill=GREY_L,
)
SA = box(120, 400, 330, "MLP baseline", step=4, h=100, size=28, fill=LAV)
SA_T = box(1160, 400, 300, "train + check", step=4, h=100, size=28)
SB = box(
    120, 580, 330, "Fourier-position\nfield", step=5, h=100, size=28, fill=TEAL_L, outline=TEAL
)
SB_P = box(520, 580, 300, "saved proposal\n+ rationale", step=5, h=100, size=28)
SB_E = box(880, 580, 220, "run trial,\nnew folder", step=6, h=100, size=28)
SB_T = box(1160, 580, 300, "train + check", step=7, h=100, size=28)

# Scene 9 start
G9 = [
    box(120, 360, 380, "General toy", step=1),
    box(540, 360, 380, "Synthetic LAr", step=1),
    box(960, 360, 380, "Synthetic\nfollow-ups", step=2),
    box(1380, 360, 420, "Real LAr pilot", step=3, fill=GREY_L, dashed=True),
]


SCENES = [
    Scene(
        "01-question",
        "The question",
        "What are we trying to predict?",
        [
            Beat(
                "RESUM_FLEX helps build models from expensive simulations. Here we use it for a liquid-argon optical map.",
                "RESUM FLEX helps build models from expensive simulations. Here we use it for a liquid-argon optical map.",
            ),
            Beat(
                "The question is simple. A photon starts somewhere in the argon. What's the chance any sensor sees it?"
            ),
            Beat(
                "In the simulation, each emitted photon is one event. Its outcome is one if at least one channel detected it, and zero if none did."
            ),
            Beat("A photon can leave several hit records. It still counts once."),
            Beat("For one voxel, the observed rate is just k detected photons out of N simulated."),
            Beat("That number carries Monte Carlo uncertainty. With few detections, it's noisy."),
        ],
        [
            Glyphs(
                ops=[("rect", 120 + i * 120, 205, 200 + i * 120, 222, TEAL, TEAL) for i in range(6)]
            ),
            Glyphs(ops=grid_ops(120, 240, 6, 4, 110, (2, 1))),
            Text(
                x=120,
                y=700,
                w=700,
                size=22,
                color=MUTED,
                text="Schematic voxels and sensors, not the detector geometry",
            ),
            *photon(395, 405, 100, 70, step=1),
            *photon(375, 385, -110, 40, step=1),
            *photon(410, 380, 60, 110, step=1),
            *photon(385, 395, 25, -170, color=TEAL, step=1, width=4),
            Glyphs(step=1, ops=[("label", 446, 188, "✓", 30, TEAL, True)]),
            box(
                900,
                240,
                420,
                "1 · detected in\nany channel",
                step=2,
                h=100,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
            box(1380, 240, 420, "0 · no channel\ndetected it", step=2, h=100, size=28, fill=GREY_L),
            *[box(900 + i * 110, 400, 90, "hit", step=3, h=70, size=24) for i in range(3)],
            Arrow(step=3, pts=[(1233, 435), (1297, 435)]),
            box(
                1300,
                390,
                500,
                "one photon → counts once",
                step=3,
                h=90,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
            *eq(
                4,
                540,
                "observed fraction = k / N",
                "k: detected photons · N: simulated photons in the voxel",
                x=900,
                w=900,
            ),
            Glyphs(
                step=5,
                ops=[
                    ("label", 900, 700, "few detections", 24, MUTED, False),
                    ("line", 1150, 715, 1750, 715, PURPLE, 5),
                    ("dot", 1450, 715, 9, PURPLE),
                    ("label", 900, 780, "many detections", 24, MUTED, False),
                    ("line", 1370, 795, 1530, 795, PURPLE, 5),
                    ("dot", 1450, 795, 9, PURPLE),
                ],
            ),
        ],
        [
            "docs/lar-synthetic-training.md (photons, features and donor scoring)",
            "docs/lar-real-pilot.md",
        ],
    ),
    Scene(
        "02-model",
        "The model",
        "How the model turns photons into a rate",
        [
            Beat(
                "Here's how the model works. Each photon goes in with three things: the voxel centre, where the photon starts relative to that centre, and its momentum components."
            ),
            Beat(
                "A small neural network, a multilayer perceptron, maps those inputs to one number: the probability that this photon is detected. It learns from zeros and ones. Detected or not."
            ),
            Beat(
                "Average that probability over a voxel's photons, and you get the voxel's predicted rate."
            ),
            Beat(
                "Then compare it with counts. The scorer compares the observed count with a binomial count model at that averaged rate."
            ),
            Beat(
                "Input scaling is fitted on the training voxels only. Validation and test photons do not contribute to that scaling."
            ),
        ],
        [
            IN_C,
            IN_X,
            IN_P,
            Glyphs(step=1, ops=network_ops(NET_X, NET_Y, NET_W, NET_H, [3, 5, 5, 1])),
            *[
                Arrow(step=1, pts=[(453, b.y + 40), (NET_X - 16, b.y + 40)])
                for b in (IN_C, IN_X, IN_P)
            ],
            Text(
                step=1,
                x=NET_X - 40,
                y=NET_Y + NET_H + 10,
                w=NET_W + 80,
                size=24,
                color=MUTED,
                align="center",
                text="multilayer perceptron",
            ),
            Arrow(step=1, pts=[(NET_X + NET_W + 16, 390), (OUT_P.x - 3, 390)]),
            OUT_P,
            under(OUT_P, "trained on 0 / 1 labels"),
            AVG,
            link(OUT_P, AVG),
            under(AVG, "predicted voxel rate"),
            *eq(
                2,
                620,
                "p̄ = (1/N) Σᵢ f(c, Δxᵢ, pᵢ)",
                "p̄: predicted voxel rate · f: network output · c: voxel centre · Δxᵢ: offset · pᵢ: momentum · N: photons",
                x=120,
                w=1000,
            ),
            Glyphs(
                step=3, ops=hist_ops(1250, 600, 550, 190, binomial(5000, 0.0012, 15), LAV, mark=4)
            ),
            Text(
                step=3,
                x=1230,
                y=805,
                w=590,
                size=22,
                color=MUTED,
                align="center",
                text="Illustration: count model · teal: example observed k",
            ),
            Text(
                step=4,
                x=110,
                y=548,
                w=350,
                size=22,
                color=TEAL,
                kind="bold",
                align="center",
                text="scaling fitted on training voxels only",
            ),
        ],
        [
            "docs/evidence/video-natural/domain-input-facts.json (offset view: centre + offset + Cartesian momentum; scaling fitted on training)",
            "docs/lar-real-pilot.md (training settings)",
            "docs/lar-synthetic-training.md (synthetic absolute view)",
        ],
    ),
    Scene(
        "03-toy",
        "General toy · no detector",
        "A quick warm-up without a detector",
        [
            Beat(
                "First, a warm-up that needs no detector. It's an analytical toy where the true probability is known."
            ),
            Beat(
                "You ask your coding agent, Codex or Claude Code, to run it. It runs one command and saves a notebook."
            ),
            Beat(
                "The network recovers the known probability, with an average error of about 0.01."
            ),
            Beat(
                "In this toy, a Gaussian process then turns those estimates into a rate with uncertainty, and picks where three new simulations would reduce that uncertainty most. The first lands at the edge of the range."
            ),
            Beat(
                "Keep that in mind. The Gaussian process runs here, in the toy. It doesn't run in the LAr pilot that follows.",
                "Keep that in mind. The Gaussian process runs here, in the toy. It doesn't run in the liquid-argon pilot that follows.",
            ),
        ],
        [
            box(
                460,
                360,
                1000,
                "Analytical toy · true probability known",
                until=0,
                h=120,
                size=34,
                fill=LAV,
            ),
            *prompt(
                "EXAMPLE PROMPT",
                "“Run the general minimal example and explain the result.”",
                y=200,
                h=110,
                step=1,
                until=1,
            ),
            W_ASK,
            W_RUN,
            W_NB,
            link(W_ASK, W_RUN, color=TEAL, until=1),
            link(W_RUN, W_NB, until=1),
            Picture(
                step=2,
                until=2,
                x=120,
                y=190,
                w=1680,
                h=640,
                path="docs/images/s1-reconstruction.png",
                source="docs/images/s1-reconstruction.png (grid_mae 0.0105)",
                note="Saved plot",
            ),
            Picture(
                step=3,
                until=3,
                x=120,
                y=190,
                w=1680,
                h=640,
                path="docs/images/s1-ivr.png",
                source="docs/images/s1-ivr.png (first pick θ = −1)",
                note="Saved plot",
            ),
            W_TOY,
            W_LAR,
        ],
        [
            f"{S1B}: grid_mae 0.0105, first_acquisition, ivr_trace",
            "docs/general-minimal-example.md (example prompt simplified)",
        ],
        ["pixi run demo"],
    ),
    Scene(
        "04-split",
        "Real LAr pilot · data",
        "Real LAr data: training and validation",
        [
            Beat(
                "Now the real data. This is the actual request, translated into English: assign an agent to test performance on the real data."
            ),
            Beat(
                "The first job is the split. The agent reconstructs the declared split from the application's manifests, using the declared algorithm and seed. The original saved split receipt isn't available, so this is a reconstruction."
            ),
            Beat(
                "Positions assigned to the test set are excluded. Their files are never downloaded."
            ),
            Beat("From what's left, it picked a fixed, small development set."),
            Beat(
                "Sixty-four voxels for training, at fifteen hundred photons each. Ninety-six thousand photons, and a hundred twenty-three were detected."
            ),
            Beat("Sixteen more voxels decide which training checkpoint to keep."),
            Beat("Eight voxels get predictions without labels, just to show the model's output."),
            Beat(
                "And thirty-two high-fidelity voxels, with five thousand photons each in this cohort, form a held-out development check, separate from checkpoint selection."
            ),
        ],
        [
            *prompt(
                "ACTUAL USER REQUEST · English translation",
                "“Assign an agent to test performance on the real data.”",
                y=195,
                h=110,
                size=32,
                fill=LAV,
                outline=PURPLE,
            ),
            SP_M,
            SP_S,
            link(SP_M, SP_S),
            SP_T,
            SP_D,
            Arrow(step=2, pts=[(993, 380), (1107, 380)], color=GREY),
            Arrow(step=3, pts=[(993, 430), (1107, 500)], color=TEAL),
            Text(
                step=4,
                x=120,
                y=578,
                w=1680,
                size=22,
                color=MUTED,
                text="Bars drawn to scale by simulated photons",
            ),
            *[
                item
                for i, (step, label, n, colour, value) in enumerate(COHORT)
                for item in (
                    Text(step=step, x=120, y=620 + i * 62, w=520, size=26, color=INK, text=label),
                    Glyphs(
                        step=step,
                        ops=[
                            (
                                "rect",
                                660,
                                618 + i * 62,
                                660 + 900 * n / 160000,
                                656 + i * 62,
                                colour,
                                colour,
                            )
                        ],
                    ),
                    Text(
                        step=step,
                        x=680 + 900 * n / 160000,
                        y=622 + i * 62,
                        w=420,
                        size=24,
                        color=MUTED,
                        text=value,
                    ),
                )
            ],
        ],
        [
            "docs/lar-real-pilot.md (what happens to the data)",
            f"{PILOT_EV}/acceptance.json: cohort, original_split_seed 42, subset_seed 20261202",
            f"{PILOT_EV}/verification.json: reserved_outcomes_read 0",
            "docs/evidence/video-natural/domain-input-facts.json: cohort photons per voxel",
        ],
        ["pixi run lar-real-pilot"],
    ),
    Scene(
        "05-checks",
        "Real LAr pilot · checks",
        "Three different checks, kept apart",
        [
            Beat("There are three different checks here, and it's worth keeping them apart."),
            Beat(
                "Training runs its full thousand steps. Every hundred steps, the sixteen checkpoint voxels are scored, and the best stored step is kept. That's model selection, not an independent test."
            ),
            Beat("The thirty-two high-fidelity voxels provide the development score."),
            Beat("The final test isn't opened at all."),
            Beat(
                "At prediction time, detection labels are never inputs. The trained model sees only photon features; the validation labels are used afterwards, for scoring."
            ),
            Beat("The eight input-only voxels are simply predicted from their own photons."),
            Beat(
                "The thirty-two scored voxels follow the application’s declared donor-scoring protocol. We follow that protocol here; we are not claiming it is superior to using own-photon inputs."
            ),
            Beat(
                "Each target keeps its own voxel centre, but borrows the photon offsets and momenta from another scored voxel."
            ),
            Beat(
                "That reuse only makes sense if photons are sampled the same way in every voxel. It's an assumption, and we state it."
            ),
        ],
        [
            L1,
            L2,
            L3,
            Glyphs(
                step=1,
                until=4,
                ops=[("line", 140, 400, 620, 400, INK, 3)]
                + [("line", 140 + i * 48, 388, 140 + i * 48, 412, PURPLE, 3) for i in range(11)]
                + [("ring", 140 + 10 * 48, 400, 16, TEAL, 4)],
            ),
            Text(
                step=1,
                until=4,
                x=120,
                y=430,
                w=520,
                size=24,
                color=MUTED,
                align="center",
                text="checks every 100 of 1,000 steps\n16 low-fidelity voxels · best stored step kept",
            ),
            L2B,
            Glyphs(step=3, until=4, ops=lock_ops(1516, 360)),
            Text(
                step=3,
                until=4,
                x=1280,
                y=440,
                w=520,
                size=24,
                color=MUTED,
                align="center",
                text="not opened in this pilot",
            ),
            box(
                120,
                600,
                1680,
                "At prediction time, labels are never inputs · used afterwards, for scoring",
                step=4,
                until=4,
                h=90,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
            OWN_A,
            OWN_B,
            link(OWN_A, OWN_B),
            DON_A,
            DON_B,
            link(DON_A, DON_B),
            Glyphs(step=7, ops=donor_ops()),
            Arrow(step=7, pts=[(DX + DS + 5, DY + DS // 2), (DX + 357, DY + DS // 2)], color=TEAL),
            *eq(
                7,
                630,
                "target input = (c_target, Δx_donor, p_donor)",
                "c: voxel centre · Δx: photon offset from its centre · p: photon momentum",
                size=36,
            ),
            box(
                120,
                770,
                1680,
                "Assumes photons are sampled the same way in every voxel",
                step=8,
                h=80,
                size=28,
                fill=PAPER,
                outline=TEAL,
                dashed=True,
            ),
        ],
        [
            "docs/lar-real-pilot.md: checkpoint every 100 of 1,000 steps, LF Bernoulli log loss; donor seed 0, no self donor (protocol setting, not a claim of independence)",
            "docs/evidence/video-natural/domain-input-facts.json: donor_transfer (offset view: target centre + donor offsets and momenta)",
            "pinned provider.py transfer_events: absolute-view shift is a capability not used on the real offset tensors",
        ],
    ),
    Scene(
        "06-result",
        "Real LAr pilot · result",
        "Reading the result",
        [
            Beat(
                "Here's the plot. Teal points are what the simulation observed in each validation voxel. On average, about 1.19 photons were detected per thousand."
            ),
            Beat(
                "Purple bars show the model's 95-percent predictive range for an observed fraction, with a dot at its predictive mean. The grey dashed line is the simplest possible model: one constant rate, taken from the training data."
            ),
            Beat(
                "The question is whether the network beats that line. It doesn't. The average error per voxel is 0.70 per thousand for the network, and 0.51 for the constant."
            ),
            Beat(
                "The negative log probability of the observed counts is also lower for the constant. Lower is better, but its score leaves out uncertainty in the fitted constant rate."
            ),
            Beat(
                "On the right, a good model would put points along the diagonal. These scatter. The correlation is close to zero."
            ),
            Beat(
                "Keep the statistics in mind. There are only about six detected photons per voxel on average, so finite Monte Carlo statistics matter when you read each point."
            ),
            Beat("The network also predicted about twenty-six percent too high on average."),
        ],
        [
            Picture(
                x=120,
                y=185,
                w=1680,
                h=560,
                path=PILOT,
                source="",
                note="",
            ),
            Stat(
                step=0,
                x=120,
                y=740,
                w=320,
                h=135,
                vsize=34,
                value="1.19 / 1,000",
                label="observed mean, 191 / 160,000",
            ),
            Stat(
                step=2,
                x=460,
                y=740,
                w=320,
                h=135,
                vsize=34,
                value="0.70 vs 0.51",
                accent=PURPLE,
                label="error per 1,000\nmodel vs constant",
            ),
            Stat(
                step=3,
                x=800,
                y=740,
                w=320,
                h=135,
                vsize=34,
                value="constant",
                accent=PURPLE,
                label="lower −log P(observed counts)",
            ),
            Stat(
                step=5,
                x=1140,
                y=740,
                w=320,
                h=135,
                vsize=34,
                value="≈ 6",
                label="detections per voxel (191 / 32)",
            ),
            Stat(
                step=6,
                x=1480,
                y=740,
                w=320,
                h=135,
                vsize=34,
                value="+26%",
                accent=PURPLE,
                label="mean prediction too high",
            ),
        ],
        [
            f"{PILOT_EV}/verification.json: mae, constant_mae, predictive_nll, constant_count_nll, hf_hits 191, hf_photons 160000",
            "docs/lar-real-pilot.md: mean predicted 0.150% vs 0.119% observed, correlation 0.031",
            f"{PILOT} (per-1,000 display; provenance in docs/media/framework-assets/PROVENANCE.md)",
        ],
    ),
    Scene(
        "07-uncertainty",
        "Real LAr pilot · uncertainty",
        "What the uncertainty does, and doesn't, cover",
        [
            Beat("The network's uncertainty comes from a Bayesian last layer."),
            Beat(
                "Only the final layer is treated as uncertain; the earlier layers stay fixed. A Gaussian approximation is centred on the trained final weights. Its width reflects how sharply the training photon labels constrain those weights, plus a fixed prior strength."
            ),
            Beat("Sampling these weights gives a spread of possible rates."),
            Beat("Each possible rate then predicts a spread of counts, from binomial noise."),
            Beat("Together, those make the plotted predictive intervals."),
            Beat(
                "They cover 27 of the 32 observed voxels. At ninety-five percent you'd expect about thirty."
            ),
            Beat(
                "They leave out uncertainty in the earlier layers and the finite donor sample. They do not provide a full account of model mismatch, or sensitivity to the fixed prior."
            ),
            Beat("So read them as conditional intervals, not a full error budget."),
        ],
        [
            Glyphs(ops=network_ops(150, 240, 360, 260, [3, 5, 5, 1], last=PURPLE)),
            Text(
                step=1,
                x=100,
                y=510,
                w=230,
                size=22,
                color=MUTED,
                align="center",
                text="earlier layers:\nfixed",
            ),
            Text(
                step=1,
                x=340,
                y=510,
                w=260,
                size=22,
                color=PURPLE,
                kind="bold",
                align="center",
                text="last layer: Gaussian\naround trained weights",
            ),
            Arrow(step=2, pts=[(560, 370), (640, 370)]),
            Glyphs(step=2, ops=hist_ops(660, 280, 420, 170, gaussian(13, 2.0), LAV)),
            Text(
                step=2,
                x=640,
                y=470,
                w=460,
                size=24,
                color=MUTED,
                align="center",
                text="Illustration: spread of rates\n1,024 last-layer weight draws",
            ),
            Arrow(step=3, pts=[(1110, 370), (1190, 370)]),
            Glyphs(step=3, ops=hist_ops(1210, 280, 590, 170, binomial(5000, 0.0012, 16), TEAL_L)),
            Text(
                step=3,
                x=1190,
                y=470,
                w=630,
                size=24,
                color=MUTED,
                align="center",
                text="Illustration: detected count k\nN = 5,000 photons (binomial)",
            ),
            Glyphs(
                step=4,
                ops=[
                    ("line", 660, 550, 1800, 550, PURPLE, 4),
                    ("line", 660, 537, 660, 563, PURPLE, 4),
                    ("line", 1800, 537, 1800, 563, PURPLE, 4),
                ],
            ),
            Text(
                step=4,
                x=660,
                y=565,
                w=1140,
                size=24,
                color=PURPLE,
                kind="bold",
                align="center",
                text="together: the plotted predictive interval",
            ),
            *eq(
                4,
                620,
                "P(k) = mean over draws of Binomial(k | N, p_draw)",
                "the scorer's count model · k: detected count · N: photons · p_draw: rate from one weight draw",
                size=34,
            ),
            Stat(
                step=5,
                x=120,
                y=740,
                w=560,
                h=125,
                vsize=40,
                value="27 / 32 inside",
                label="nominal 95.45% · expected ≈ 30.5",
            ),
            box(
                720,
                740,
                1080,
                "Not included: earlier-layer uncertainty\nfinite donor sample · full model mismatch",
                step=6,
                h=85,
                size=25,
                fill=GREY_L,
                dashed=True,
            ),
            Text(
                step=1,
                x=720,
                y=840,
                w=1080,
                size=23,
                color=MUTED,
                align="center",
                text="Prior strength fixed at 1; sensitivity not tested",
            ),
        ],
        [
            "core/last_layer.py, core/surrogates/last_layer.py (Laplace Gaussian over the final linear layer; draws)",
            "docs/lar-real-pilot.md: prior precision 1.0, 1,024 draws, seed 0; 95.45% predictive intervals include binomial noise; coverage 27/32",
            "docs/lar-synthetic-training.md (mixture count NLL)",
        ],
    ),
    Scene(
        "08-next",
        "Checks and next steps",
        "What the agent checks, and what you'd try next",
        [
            Beat("Before trusting any of this, the agent checks it."),
            Beat(
                "It recounted all hundred and twelve labeled files from the raw records. It recomputed the likelihood independently. Then it reran training and scoring from scratch, and every array matched exactly, on the same machine."
            ),
            Beat(
                "What would you try next? Look at the residuals against position, and form one hypothesis."
            ),
            Beat("The real pilot doesn't do that loop yet. It's a fixed run."),
            Beat("But you can see the loop on synthetic data."),
            Beat(
                "There, you ask the agent to propose one change, saved with its rationale. Here it's a network that sees smooth sine and cosine features of the voxel centre."
            ),
            Beat(
                "You can ask for the proposal alone, or authorize the agent to run the next trial too."
            ),
            Beat("The trial runs in a new folder, and is checked on the same validation voxels."),
            Beat(
                "The average error moved from 0.311 to 0.290. Both still over-predicted everywhere. So there's no winner."
            ),
            Beat("And that doesn't say anything about the real data."),
        ],
        [
            Text(
                until=3,
                x=120,
                y=210,
                w=1680,
                size=26,
                color=TEAL,
                kind="bold",
                text="Real LAr pilot · checks recorded in the run",
            ),
            *K,
            *[link(a, b, until=3) for a, b in zip(K, K[1:], strict=False)],
            NEXT,
            REALFIX,
            Text(
                step=4,
                x=120,
                y=200,
                w=1680,
                size=26,
                color=PURPLE,
                kind="bold",
                text="Synthetic research fixture · 24 validation voxels · not real data",
            ),
            *prompt(
                "EXAMPLE PROMPT",
                "“Compare the residuals against voxel position and propose one model change with its rationale. Don't run it yet.”",
                y=245,
                h=120,
                step=5,
                size=26,
            ),
            SA,
            SA_T,
            link(SA, SA_T),
            SB,
            SB_P,
            SB_E,
            SB_T,
            link(SB, SB_P, color=TEAL),
            link(SB_P, SB_E, color=TEAL),
            link(SB_E, SB_T, color=TEAL),
            Text(
                step=7,
                x=1160,
                y=520,
                w=300,
                size=22,
                color=MUTED,
                align="center",
                text="same 24 validation voxels",
            ),
            Stat(
                step=8,
                x=1520,
                y=395,
                w=280,
                h=125,
                vsize=40,
                value="0.311",
                label="probability error",
            ),
            Stat(
                step=8,
                x=1520,
                y=575,
                w=280,
                h=125,
                vsize=40,
                value="0.290",
                accent=PURPLE,
                label="probability error",
            ),
            Arrow(step=8, pts=[(1463, 450), (1517, 450)]),
            Arrow(step=8, pts=[(1463, 630), (1517, 630)], color=TEAL),
            box(
                120,
                740,
                900,
                "No winner · both over-predict everywhere",
                step=8,
                h=80,
                size=28,
                fill=PAPER,
                outline=PURPLE,
            ),
            Text(
                step=9,
                x=1060,
                y=762,
                w=740,
                size=28,
                color=TEAL,
                kind="bold",
                text="Says nothing about the real data",
            ),
        ],
        [
            f"{PILOT_EV}/verification.json: raw_files_recounted 112; {PILOT_EV}/replay-verification.json (same-environment exact replay)",
            "docs/lar-real-pilot.md (independent lgamma recomputation)",
            f"{EV4}/proposal.json, {EV4}/comparison.json (winner null); research preset, 24 HF voxels at 512 photons",
            "docs/lar-study-comparison.md",
        ],
        [
            "python3 examples/lar_synthetic/trials.py BASELINE --model field --field diagnostics.residual_y_correlation --rationale '…' --output PROPOSAL",
            "pixi run lar-train --proposal PROPOSAL --output-dir NEW_RUN",
            "python3 examples/lar_synthetic/studies.py compare BASELINE NEW_RUN",
        ],
    ),
    Scene(
        "09-start",
        "Get started",
        "Try it yourself",
        [
            Beat("To start, open the project in Codex or Claude Code."),
            Beat(
                "Run the toy example first. Then the synthetic liquid-argon examples. They need no data access."
            ),
            Beat("On the synthetic study you can propose a change, run it, and compare."),
            Beat(
                "If you have NERSC access to the real simulation, you can run the same real pilot yourself. It downloads only the development files, and every run goes into a new folder."
            ),
            Beat(
                "Ask for the step you need, or a complete supported workflow. Check the counts and plots. Then decide what to try next."
            ),
        ],
        [
            box(
                560,
                200,
                800,
                "Open the project in Codex or Claude Code",
                h=90,
                size=30,
                fill=TEAL_L,
                outline=TEAL,
            ),
            *G9,
            *[link(a, b) for a, b in zip(G9, G9[1:], strict=False)],
            under(G9[0], "pixi run demo\ndocs/general-minimal-example.md", size=22),
            under(
                G9[1], "pixi run lar-train · lar-research\ndocs/lar-complete-example.md", size=22
            ),
            under(G9[2], "propose → run → compare\ndocs/lar-study-comparison.md", size=22),
            under(G9[3], "NERSC data access required\npixi run lar-real-pilot", size=22),
            Text(
                step=4,
                x=120,
                y=640,
                w=1680,
                size=44,
                color=PURPLE,
                kind="bold",
                align="center",
                text="Check the counts. Read the plots. Decide what to try next.",
            ),
            Text(
                step=4,
                x=120,
                y=750,
                w=1680,
                size=22,
                color=MUTED,
                max_h=100,
                align="center",
                text="Video by Claude Opus 5.5 · AI-generated narration",
            ),
        ],
        [
            "docs/general-minimal-example.md, docs/lar-synthetic-training.md, docs/lar-complete-example.md",
            "docs/lar-study-comparison.md, docs/lar-real-pilot.md",
            "skills: run-study, train-lar-study, propose-study-trial, execute-study-trial, compare-study-runs, run-lar-real-pilot",
        ],
        [
            "pixi run demo",
            "pixi run lar-train",
            "pixi run lar-research --framework-source integrated",
            "pixi run lar-real-pilot",
        ],
    ),
]

# --------------------------------------------------------------------------- render
# Scenes whose lowest element sits near the caption band get one-line cues (limit 60 chars).
# Five introductory scenes authored by Claude Opus 5.5, session
# 664798d2-3aab-4b9a-9e63-7300e1ea89a5; see video-readable evidence.
_LAR_SCENES = [scene for scene in SCENES if scene.sid != "03-toy"]

TRUTH = "docs/media/framework-assets/s1-truth-and-rate.png"
RECON = "docs/images/s1-reconstruction.png"
INIT_GP = "docs/images/s1-initial-gp.png"
IVR_PLOT = "docs/images/s1-ivr.png"
S1_RESULT = "docs/evidence/phase04a/s1-result.json"


# ------------------------------------------------------------------ cover + agenda (one clip)
CV_EV = box(
    180, 600, 440, "simulated events\n(outcome 0 or 1)", step=1, until=1, h=120, size=30, fill=LAV
)
CV_RT = box(
    740,
    600,
    440,
    "rates with\nuncertainty",
    step=1,
    until=1,
    h=120,
    size=30,
    fill=TEAL_L,
    outline=TEAL,
)
CV_NX = box(1300, 600, 440, "the next run", step=1, until=1, h=120, size=30)


def agenda_card(step, y, number, title, labels, dashed_last=False):
    """One chapter card: number + short title on the left, a connected mini-flow on the right."""
    n = len(labels)
    gap = 80
    w = (1780 - 540 - gap * (n - 1)) // n
    nodes = [
        box(
            540 + i * (w + gap),
            y + 40,
            w,
            label,
            step=step,
            h=90,
            size=28,
            fill=GREY_L if (dashed_last and i == n - 1) else PAPER,
            dashed=dashed_last and i == n - 1,
        )
        for i, label in enumerate(labels)
    ]
    return [
        Node(
            step=step,
            x=120,
            y=y,
            w=1680,
            h=170,
            text="",
            fill=LAV if number != 2 else TEAL_L,
            outline=PURPLE if number != 2 else TEAL,
        ),
        Text(
            step=step, x=150, y=y + 22, w=60, size=56, color=PURPLE, kind="bold", text=str(number)
        ),
        Text(
            step=step,
            x=220,
            y=y + 38,
            w=290,
            size=28,
            color=INK,
            kind="bold",
            max_h=100,
            text=title,
        ),
        *nodes,
        *[link(a, b) for a, b in zip(nodes, nodes[1:], strict=False)],
    ]


# ------------------------------------------------------------------ S1 CNP diagram
CTX = box(120, 240, 380, "context events\n(θ, φ, X)", step=1, until=6, h=110, fill=LAV)
ENC = box(580, 240, 280, "encoder", step=2, until=6, h=110)
POOL = box(940, 240, 280, "mean pool", step=2, until=6, h=110)
SUM = box(1300, 240, 500, "trial summary", step=2, until=6, h=110, fill=TEAL_L, outline=TEAL)
TGT = box(120, 440, 380, "target event φ", step=3, until=6, h=110, fill=LAV)
DEC = box(
    1300,
    440,
    500,
    "decoder →\nprobability p(θ, φ)",
    step=3,
    until=6,
    h=110,
    fill=TEAL_L,
    outline=TEAL,
)
# Theta reaches the decoder only through the trial summary (all events in a trial share θ).

# ------------------------------------------------------------------ S1 MFGP diagram
LANES = [
    box(
        120,
        230,
        900,
        "80 cheap settings · 32 context + 32 targets\nnetwork mean",
        step=2,
        until=5,
        h=120,
        size=28,
        fill=LAV,
    ),
    box(
        120,
        370,
        900,
        "8 richer settings · 64 context + 64 targets\nnetwork mean",
        step=3,
        until=5,
        h=120,
        size=28,
        fill=LAV,
    ),
    box(
        120,
        510,
        900,
        "same 8 settings · raw fraction m / 64\nm: target events that succeeded",
        step=4,
        until=5,
        h=120,
        size=28,
        fill=TEAL_L,
        outline=TEAL,
    ),
]
GP = box(
    1300,
    310,
    500,
    "MFGP\nmulti-fidelity\nGaussian process",
    step=0,
    until=5,
    h=240,
    size=32,
    fill=PAPER,
)

# ------------------------------------------------------------------ S1 IVR loop
LOOP = [
    box(
        120,
        330,
        300,
        "expected integrated\nlatent variance\nreduction",
        step=1,
        until=2,
        h=140,
        size=26,
        fill=LAV,
    ),
    box(465, 330, 300, "pick the\nbest θ", step=1, until=2, h=140, size=26),
    box(810, 330, 300, "simulate 128\nevents (64 + 64)", step=2, until=2, h=140, size=26),
    box(1155, 330, 300, "add network mean\n+ raw fraction", step=2, until=2, h=140, size=26),
    box(1500, 330, 300, "refit MFGP", step=2, until=2, h=140, size=26, fill=TEAL_L, outline=TEAL),
]
BR_TOY = [
    box(120, 270, 360, "simulated events", step=6, h=100, size=28),
    box(560, 270, 360, "CNP", step=6, h=100, size=28, fill=LAV),
    box(1000, 270, 360, "MFGP", step=6, h=100, size=28, fill=LAV),
    box(1440, 270, 360, "IVR → next θ", step=6, h=100, size=28, fill=TEAL_L, outline=TEAL),
]
BR_LAR = [
    box(120, 530, 360, "photon data", step=6, h=100, size=28),
    box(560, 530, 360, "event model", step=6, h=100, size=28, fill=LAV),
    box(1000, 530, 360, "validation", step=6, h=100, size=28, fill=TEAL_L, outline=TEAL),
    box(
        1440, 530, 360, "MFGP / IVR:\nnot run yet", step=6, h=100, size=28, fill=GREY_L, dashed=True
    ),
]


NEW_SCENES = [
    Scene(
        "00-cover",
        "Overview",
        "",
        [
            Beat(
                "This is RESUM_FLEX: from simulation events to the next run.",
                "This is RESUM FLEX: from simulation events to the next run.",
            ),
            Beat(
                "Rare outcomes need many expensive simulations. RESUM_FLEX learns from the outcomes you have already simulated. It estimates rates with uncertainty, and suggests where to simulate next.",
                "Rare outcomes need many expensive simulations. RESUM FLEX learns from the outcomes you have already simulated. It estimates rates with uncertainty, and suggests where to simulate next.",
            ),
            Beat("We'll go in three parts."),
            Beat("First, the toolkit pipeline, on a small problem where the answer is known."),
            Beat("Second, a real liquid-argon pilot, step by step."),
            Beat(
                "Third, how you drive each step through your coding agent, and check what it saved."
            ),
        ],
        [
            # Cover: visible from the first frame, until the agenda starts.
            Text(
                until=1,
                x=120,
                y=250,
                w=1680,
                size=132,
                color=PURPLE,
                kind="bold",
                align="center",
                max_h=190,
                text="RESUM_FLEX",
            ),
            Text(
                until=1,
                x=120,
                y=440,
                w=1680,
                size=54,
                color=INK,
                align="center",
                max_h=80,
                text="From simulation events to the next run",
            ),
            CV_EV,
            CV_RT,
            CV_NX,
            link(CV_EV, CV_RT, until=1),
            link(CV_RT, CV_NX, until=1),
            # Agenda: three chapter cards, one per sentence.
            Text(
                step=2,
                x=120,
                y=150,
                w=1680,
                size=52,
                color=PURPLE,
                kind="bold",
                max_h=70,
                text="Three parts",
            ),
            *agenda_card(
                3,
                250,
                1,
                "Toolkit pipeline\n(known answer)",
                ["events", "CNP", "MFGP", "IVR / next θ"],
            ),
            *agenda_card(4, 460, 2, "Real liquid-argon pilot", ["photons", "model", "validation"]),
            *agenda_card(5, 670, 3, "Agent operations", ["you ask", "agent runs", "read results"]),
        ],
        [
            "notebooks/minimal_example.ipynb (pipeline order)",
            "existing LAr and agent scenes (reused unchanged)",
        ],
    ),
    Scene(
        "s1-question",
        "Toolkit pipeline · S1 toy",
        "A known problem: events and rates",
        [
            Beat("Start with a toy where the truth is known."),
            Beat(
                "Each simulation trial has a design setting, theta. Each event inside it has its own condition, phi. Both run from minus one to one."
            ),
            Beat(
                "The chance that an event succeeds is a smooth bump. It peaks at forty percent, near theta 0.2 and phi minus 0.2."
            ),
            Beat("Each event's outcome is a coin flip with that probability: one or zero."),
            Beat("Two quantities matter here. The event probability depends on theta and phi."),
            Beat(
                "The rate of a design averages over uniformly sampled event conditions, so it depends on theta alone."
            ),
            Beat("That rate is what a design decision needs."),
        ],
        [
            box(
                460,
                330,
                1000,
                "Toy simulator · the answer is known",
                until=0,
                h=140,
                size=36,
                fill=LAV,
            ),
            box(
                120,
                260,
                820,
                "θ · design setting\none per simulation trial",
                step=1,
                until=1,
                h=150,
                size=32,
                fill=LAV,
            ),
            box(
                980,
                260,
                820,
                "φ · event condition\none per event",
                step=1,
                until=1,
                h=150,
                size=32,
                fill=TEAL_L,
                outline=TEAL,
            ),
            Text(
                step=1,
                until=1,
                x=120,
                y=470,
                w=1680,
                size=34,
                color=PURPLE,
                kind="bold",
                align="center",
                text="both range from −1 to 1",
            ),
            Picture(step=2, x=120, y=185, w=1680, h=540, path=TRUTH, source="", note=""),
            box(120, 735, 540, "X = 1 with probability\np(θ, φ), else 0", step=3, h=120, size=28),
            box(
                690,
                735,
                540,
                "event probability\np(θ, φ): left panel",
                step=4,
                h=120,
                size=28,
                fill=LAV,
            ),
            box(
                1260,
                735,
                540,
                "rate r(θ): average of p\nover uniform φ (right)",
                step=5,
                until=5,
                h=120,
                size=28,
                fill=LAV,
            ),
            box(
                1260,
                735,
                540,
                "r(θ): what a design\ndecision needs",
                step=6,
                h=120,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
        ],
        [
            f"{TRUTH}: redrawn from data/pseudo_generator.py for_scenario('S1') analytical truth, no model run (provenance alongside the asset)",
            "data/pseudo_generator.py: S1 θ, φ ∈ [−1, 1]; Gaussian bump, peak (0.2, −0.2), maximum 0.4; X ~ Bernoulli(p)",
            "notebooks/minimal_example.ipynb: event surface vs uniform-φ rate",
        ],
    ),
    Scene(
        "s1-cnp",
        "Toolkit pipeline · S1 toy",
        "Learning event probabilities: the CNP",
        [
            Beat("The first model is a conditional neural process, or C N P."),
            Beat(
                "For one trial, it sees a context set: some events with their theta, phi and outcome."
            ),
            Beat("It encodes each one, and averages them into a summary of that trial."),
            Beat(
                "Then, for a new target event, it combines that summary with the event's phi and predicts its probability. Theta enters through the context summary; every event in a trial shares that theta."
            ),
            Beat(
                "Training runs five hundred steps, sixteen trials at a time, a hundred and twenty-eight events each, with thirty-two to ninety-six of them as context."
            ),
            Beat(
                "It learns from the zero and one outcomes. Training does not use the true probability."
            ),
            Beat(
                "Note one difference from the real liquid-argon network later. Here, context outcomes are inputs."
            ),
            Beat(
                "Because the truth is known, we can check the result. Across the grid, the average error is about 0.0105."
            ),
        ],
        [
            box(
                460,
                330,
                1000,
                "CNP · conditional neural process",
                until=0,
                h=140,
                size=38,
                fill=LAV,
            ),
            CTX,
            ENC,
            POOL,
            SUM,
            link(CTX, ENC),
            link(ENC, POOL),
            link(POOL, SUM),
            TGT,
            DEC,
            link(TGT, DEC),
            link(SUM, DEC, step=3),
            Text(
                step=3, until=6, x=1570, y=375, w=230, size=24, color=TEAL, text="θ from the trial"
            ),
            box(
                120,
                610,
                1680,
                "500 steps · 16 trials per batch · 128 events per trial · 32–96 as context",
                step=4,
                until=6,
                h=90,
                size=28,
            ),
            box(
                120,
                735,
                820,
                "trained on 0 / 1 outcomes\ntrue probability not used",
                step=5,
                until=6,
                h=120,
                size=28,
            ),
            box(
                980,
                735,
                820,
                "here, context outcomes are inputs\nreal LAr network: no context",
                step=6,
                until=6,
                h=120,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
            Picture(step=7, x=120, y=185, w=1680, h=600, path=RECON, source="", note=""),
            Stat(
                step=7,
                x=560,
                y=745,
                w=800,
                h=120,
                vsize=40,
                value="0.0105",
                label="grid average error vs known probability",
            ),
        ],
        [
            "core/surrogate_cnp.py: context encoding, mean pooling over events, target decoding",
            "core/training.py, notebooks/config_minimal.yaml: n_steps 500, batch_size 16, n_events_per_trial 128, n_context 32–96; objective named theory-truth but trained on binary target labels",
            f"{RECON}: known probability, CNP estimate (predict_beta = sigmoid(mu_logit)), residual",
            f"{S1_RESULT}: grid_mae 0.010492767600452532 (this readout only; the MFGP aggregates with resum_binary_moments)",
        ],
        ["pixi run demo"],
    ),
    Scene(
        "s1-mfgp",
        "Toolkit pipeline · S1 toy",
        "Three levels, one rate curve: MFGP",
        [
            Beat(
                "Next, a multi-fidelity Gaussian process, or M F G P, turns those predictions into a rate curve, with uncertainty."
            ),
            Beat("It gets three levels of evidence."),
            Beat(
                "First, the network's averaged prediction at eighty cheap settings of theta, using sixty-four events each, half of them as context."
            ),
            Beat(
                "Second, its averaged prediction at eight richer settings, with a hundred and twenty-eight events each."
            ),
            Beat(
                "Third, the raw fraction of target events that succeeded, at those same eight settings."
            ),
            Beat(
                "These are three views of one simulator, not three different simulators. The Gaussian process learns how the levels relate, and interpolates the mean rate across theta."
            ),
            Beat(
                "In the plot, you see the known rate, the model's mean and its band, and the raw fractions."
            ),
            Beat(
                "The one-sigma band describes new noisy high-fidelity fractions, including fitted observation noise. It is not just uncertainty in the mean rate. The network's own uncertainty is not passed in."
            ),
        ],
        [
            GP,
            Text(
                step=1,
                until=5,
                x=120,
                y=185,
                w=900,
                size=28,
                color=TEAL,
                kind="bold",
                text="three levels of evidence",
            ),
            *LANES,
            Arrow(step=2, until=5, pts=[(1023, 290), (1297, 360)]),
            Arrow(step=3, until=5, pts=[(1023, 430), (1297, 430)]),
            Arrow(step=4, until=5, pts=[(1023, 570), (1297, 500)], color=TEAL),
            box(
                120,
                680,
                1680,
                "three views of one simulator · learns how levels relate · mean rate across θ",
                step=5,
                until=5,
                h=100,
                size=28,
                fill=PAPER,
                outline=TEAL,
            ),
            Picture(step=6, x=120, y=185, w=1100, h=600, path=INIT_GP, source="", note=""),
            box(1260, 200, 540, "known rate", step=6, h=90, size=28),
            box(1260, 310, 540, "MFGP mean + band", step=6, h=90, size=28, fill=LAV),
            box(
                1260,
                420,
                540,
                "raw fractions\n(8 settings)",
                step=6,
                h=100,
                size=28,
                fill=TEAL_L,
                outline=TEAL,
            ),
            box(
                1260,
                560,
                540,
                "±1σ band: new noisy\nfractions, incl. fitted noise\nnetwork uncertainty\nnot passed in",
                step=7,
                h=180,
                size=26,
                fill=GREY_L,
                dashed=True,
            ),
        ],
        [
            "core/mfgp_pipeline.py: 80 LF × 64 events (32 context / 32 target); 8 HF × 128 (64 / 64); levels = LF CNP mean at 80 θ, HF CNP mean at 8 θ, raw m/64 at the same 8 θ; X, Y arrays passed, not CNP uncertainty",
            "core/surrogate_mfgp.py: multi-fidelity Gaussian process",
            f"{INIT_GP}: known rate, initial MFGP mean and band, HF fractions (optional: θ ≈ 0.0101 mean 0.1826, variance 0.00144)",
        ],
    ),
    Scene(
        "s1-ivr",
        "Toolkit pipeline · S1 toy",
        "Choosing the next simulation: IVR",
        [
            Beat("Where should the next simulation go?"),
            Beat(
                "For each candidate theta, integrated variance reduction asks one question. If we simulated here, how much would the uncertainty across all of theta shrink? It picks the largest expected reduction."
            ),
            Beat(
                "Then it simulates a hundred and twenty-eight new events there. It adds the network's prediction and the raw fraction, refits the Gaussian process, and repeats. The network itself is not retrained."
            ),
            Beat("Three picks: theta minus one, then 0.29, then minus 0.65."),
            Beat(
                "The first pick lies at the boundary. It was chosen for its expected uncertainty reduction, not because the true curve was known to be wrong."
            ),
            Beat(
                "The saved predictive integrated variance fell from 0.0029 to 0.0022, about twenty-four percent. That's less uncertainty, not a proven gain in accuracy."
            ),
            Beat(
                "The toolkit is general, and liquid argon is one application. In the real pilot that follows, only the data, event-model and validation parts run. There's no Gaussian process or active learning there yet."
            ),
        ],
        [
            box(
                410,
                330,
                1100,
                "IVR · integrated variance reduction",
                until=0,
                h=140,
                size=38,
                fill=LAV,
            ),
            *LOOP,
            *[link(a, b, until=2) for a, b in zip(LOOP, LOOP[1:], strict=False)],
            Arrow(
                step=2, until=2, pts=[(1650, 473), (1650, 560), (270, 560), (270, 473)], color=TEAL
            ),
            Text(
                step=2,
                until=2,
                x=820,
                y=575,
                w=280,
                size=30,
                color=TEAL,
                kind="bold",
                align="center",
                text="× 3",
            ),
            box(
                560,
                660,
                800,
                "CNP weights fixed · MFGP refitted",
                step=2,
                until=2,
                h=90,
                size=28,
                fill=GREY_L,
            ),
            Picture(
                step=3, until=5, x=120, y=185, w=1680, h=560, path=IVR_PLOT, source="", note=""
            ),
            Stat(
                step=3,
                until=5,
                x=120,
                y=745,
                w=620,
                h=120,
                vsize=40,
                value="θ = −1, 0.29, −0.65",
                label="three picks, in order",
            ),
            box(
                780,
                745,
                1020,
                "first pick at the boundary:\nexpected uncertainty reduction, not a known error",
                step=4,
                until=4,
                h=120,
                size=28,
            ),
            Stat(
                step=5,
                until=5,
                x=780,
                y=745,
                w=1020,
                h=120,
                vsize=40,
                value="0.00289 → 0.00220",
                accent=PURPLE,
                label="integrated predictive variance −23.9% · latent acquisition",
            ),
            Text(
                step=6,
                x=120,
                y=215,
                w=1680,
                size=28,
                color=PURPLE,
                kind="bold",
                text="Toolkit pipeline (this toy)",
            ),
            *BR_TOY,
            *[link(a, b) for a, b in zip(BR_TOY, BR_TOY[1:], strict=False)],
            Text(
                step=6,
                x=120,
                y=475,
                w=1680,
                size=28,
                color=TEAL,
                kind="bold",
                text="Real liquid-argon pilot (next)",
            ),
            *BR_LAR,
            *[link(a, b) for a, b in zip(BR_LAR[:3], BR_LAR[1:3], strict=False)],
            box(
                120,
                735,
                1680,
                "The toolkit is general · liquid argon is one application",
                step=6,
                h=100,
                size=30,
                fill=PAPER,
                outline=TEAL,
            ),
        ],
        [
            "core/optimizer.py: candidate criterion = expected integrated latent variance reduction; loop: select θ → 128 events (64 context / 64 target) → append HF CNP mean + raw fraction → refit, ×3, CNP weights fixed",
            f"{IVR_PLOT}: final GP, three picks, uncertainty before/after",
            "picks −1, 0.291139, −0.645570; saved predictive integrated variance 0.00288925777 → 0.00219927960 (≈ 23.9%, includes fitted observation noise and refitted parameters; not an accuracy gain)",
            "real LAr pilot: data, event model, validation only; no MFGP/IVR (docs/lar-real-pilot.md)",
        ],
    ),
]


SCENES = NEW_SCENES + _LAR_SCENES

SHORT_CUES = {scene.sid for scene in SCENES}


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
    tag = f"{index + 1:02d} / {len(SCENES):02d}"
    d.text((W - 120 - f.getlength(tag), 70), tag, font=f, fill=MUTED)
    return img


CAPTION_BAND = (90, 902, 1830, 1034)
CAPTION_SIZE = 40


def caption_layout(text: str) -> tuple[list[str], float]:
    """At most two readable lines, in the reserved band below all scientific content."""
    lines = wrap(text, font("regular", CAPTION_SIZE), 1680)
    if len(lines) > 2:
        raise ValueError(f"Burned-in caption exceeds two lines: {text!r}")
    height = len(lines) * 50
    top = CAPTION_BAND[1] + (CAPTION_BAND[3] - CAPTION_BAND[1] - height) / 2
    return lines, top


def burn_caption(img: Image.Image, text: str) -> Image.Image:
    """Paint English captions into actual pixels, independent of player/sidecar support."""
    result = img.copy()
    if not text:
        return result
    lines, top = caption_layout(text)
    d = ImageDraw.Draw(result)
    d.rounded_rectangle(CAPTION_BAND, radius=18, fill=PURPLE_D)
    f = font("regular", CAPTION_SIZE)
    for line_number, line in enumerate(lines):
        d.text(
            ((W - f.getlength(line)) / 2, top + line_number * 50),
            line,
            font=f,
            fill=(255, 255, 255),
        )
    return result


class AudioCache:
    """Offline narration clips from a JSON manifest; never synthesizes.

    Manifest: ``{"model", "voice", "instructions", "clips": [{"text", "file"}, ...]}``, with
    ``file`` relative to the manifest. Voice metadata must equal ``VOICE`` and each scene's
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
    missing = cache.missing([scene_narration(s) for s in SCENES])
    if missing:
        listing = "\n".join(f"  {t}" for t in missing)
        raise SystemExit(
            f"{len(missing)} narration clips missing from {cache.manifest}:\n{listing}"
        )

    lead, tail, blend_scene, blend_beat = 0.5, 0.8, 14, 7
    sr = SAMPLE_RATE
    audio, timeline, cues, frame_list = bytearray(), [], [], []
    clock, prev = 0.0, None
    for si, scene in enumerate(SCENES):
        scene_start = clock
        beats_out = []
        narration = scene_narration(scene)
        scene_pcm = cache.pcm(narration)
        scene_samples = len(scene_pcm) // 2
        weights = [len(b.say or b.caption) for b in scene.beats]
        cumulative = 0
        boundaries = [0]
        for weight in weights:
            cumulative += weight
            boundaries.append(round(scene_samples * cumulative / sum(weights)))
        for bi, beat in enumerate(scene.beats):
            still = render_still(scene, bi, si)
            still_path = work / f"s{si:02d}b{bi:02d}.jpg"
            still.save(still_path, quality=94, subsampling=0)
            pcm = scene_pcm[2 * boundaries[bi] : 2 * boundaries[bi + 1]]
            pre = lead if bi == 0 else 0.0
            post = tail if bi == len(scene.beats) - 1 else 0.0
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
                    "audio": str(cache.clips[narration]),
                    "audio_offset_start": round(boundaries[bi] / sr, 3),
                    "audio_offset_end": round(boundaries[bi + 1] / sr, 3),
                    "timing": "estimated within measured scene clip, proportional to narration characters",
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
                "narration": narration,
                "audio": str(cache.clips[narration]),
                "speech_duration": round(scene_samples / sr, 3),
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
    captioned = work / "captioned"
    captioned.mkdir()
    for _, _, text in cues:
        caption_layout(text)  # Fail on overflow before the encoder starts.
    t, index, cue_index = 0.0, 0, 0
    painted: dict[tuple[Path, int], Path] = {}
    for path, dur in frame_list:
        t += dur
        stop = round(t * FPS)
        while index < stop:
            moment = (index + 0.5) / FPS
            while cue_index < len(cues) and moment >= cues[cue_index][1]:
                cue_index += 1
            active = cue_index if cue_index < len(cues) and cues[cue_index][0] <= moment else -1
            output = path
            if active >= 0:
                key = (path, active)
                if key not in painted:
                    output = captioned / f"caption_{len(painted):05d}.jpg"
                    with Image.open(path) as source:
                        burn_caption(source.convert("RGB"), cues[active][2]).save(
                            output, quality=95, subsampling=0
                        )
                    painted[key] = output
                output = painted[key]
            (seq / f"f{index:06d}.jpg").symlink_to(output)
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
        f"Scene lengths are measured; within-scene beat/caption times are estimated from text length in `{STEM}.mp4`.",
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
            "timing": "measured scene clips; character-proportional beat/caption timing inside scenes; no tempo change or trimming",
        },
        "resolution": [W, H],
        "fps": FPS,
        "captions": {
            "burned_into_video": True,
            "language": "English",
            "font_size": CAPTION_SIZE,
            "band": list(CAPTION_BAND),
            "max_lines": 2,
            "sidecar_default": False,
        },
        "duration": round(total, 3),
        "probe": probe,
        "mp4_sha256": sha256(mp4),
        "revision": REVISION,
        "archives": [
            "docs/media/archive/phase03b",
            "docs/media/archive/phase04c",
            "docs/media/archive/generic-natural-draft",
            "docs/media/archive/domain-draft",
        ],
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
