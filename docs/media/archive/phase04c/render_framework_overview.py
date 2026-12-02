"""Render the RESUM_FLEX framework overview video from its authored storyboard.

Maintainer tool. Script, storyboard and layout were authored for this video by
Claude Opus 5.5 (claude-opus-5-5); the phase 04c revision (integrated-source LAr
baseline, MLP/BLL -> Fourier-theta field/BLL model choice, historical labels on the
phase 03b selection/finalization/export example) was authored by Claude Opus 5.5 in a
separate session. Every number on screen is copied from a saved artifact named in the
``evidence`` lists below; every plot is a shipped copy of a saved run figure (see
docs/media/framework-assets/PROVENANCE.md). The phase 03b original is preserved in
docs/media/archive/phase03b/.

Requires Pillow, FFmpeg/FFprobe (PATH or ``FRAMEWORK_FFMPEG_DIR``) and the local
libespeak-ng shared library. Writes only ``docs/media/framework-overview*``.

    FRAMEWORK_FFMPEG_DIR=/path/to/ffmpeg/bin PYTHON_WITH_PILLOW scripts/render_framework_overview.py
"""

# Narration phrases remain intact for editorial review.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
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
REVISION = "phase 04c revision: Claude Opus 5.5 (claude-opus-5-5), separate session"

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
        return any(s <= beat for s, _ in self.rows)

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

    def draw(self, d: ImageDraw.ImageDraw, img: Image.Image) -> None:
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
        label = f"{self.note}: {self.source}"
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


SCENES = [
    Scene(
        "01-title",
        "Overview",
        "",
        [
            Beat(
                "This is a short tour of RESUM_FLEX, a modular framework for rare-event design in physics simulations.",
                "This is a short tour of RESUM FLEX, a modular framework for rare event design in physics simulations.",
            ),
            Beat(
                "A conditional neural process denoises binary event outcomes, a multi-fidelity Gaussian process fuses "
                "cheap and expensive evidence, and integrated variance reduction suggests the next design."
            ),
            Beat(
                "Every number and plot comes from saved runs: current phase 04c runs, and clearly labeled "
                "historical examples.",
                "Every number and plot comes from saved runs: current phase zero four C runs, and clearly "
                "labeled historical examples.",
            ),
        ],
        [
            Text(
                x=160,
                y=250,
                w=1600,
                text="RESUM_FLEX",
                size=118,
                color=PURPLE,
                kind="bold",
                max_h=200,
            ),
            Text(
                x=164,
                y=410,
                w=1600,
                text="A framework overview: rare-event design, one explicit step at a time",
                size=44,
                color=INK,
                max_h=140,
            ),
            *[
                Node(
                    step=1,
                    x=160 + i * 590,
                    y=580,
                    w=420,
                    h=150,
                    text=t,
                    size=32,
                    fill=LAV if i != 1 else TEAL_L,
                    outline=PURPLE if i != 1 else TEAL,
                )
                for i, t in enumerate(
                    [
                        "CNP\ndenoise binary events",
                        "MFGP\nfuse LF + HF evidence",
                        "IVR\nchoose the next design",
                    ]
                )
            ],
            Arrow(step=1, pts=[(590, 655), (740, 655)]),
            Arrow(step=1, pts=[(1180, 655), (1330, 655)]),
            Text(
                step=2,
                x=164,
                y=820,
                w=1600,
                size=34,
                color=TEAL,
                kind="bold",
                text="Saved outputs only: phase 04c runs plus labeled historical 03b examples. "
                "Synthetic data. No detector qualification.",
            ),
        ],
        ["CLAUDE.md (pipeline)", "docs/media/framework-assets/PROVENANCE.md"],
    ),
    Scene(
        "02-architecture",
        "Architecture",
        "A small core, application adapters at the edge",
        [
            Beat(
                "The core owns the schemas, the universal encoder, the CNP, the Gaussian process and the optimizer."
            ),
            Beat(
                "Applications connect through adapters and presets, and keep their own science, formats and defaults."
            ),
            Beat(
                "The core never imports optical code, so the LAr example is a concrete integration, "
                "not a universal plugin API.",
                "The core never imports optical code, so the lar example is a "
                "concrete integration, not a universal plugin A P I.",
            ),
            Beat("Codex and Claude Code both read the same checkout skills."),
        ],
        [
            Node(
                x=120,
                y=250,
                w=760,
                h=600,
                title="Framework core",
                text="Schemas: StandardBatch, masks\nUniversal encoder with null embeddings\nCNP: event-level "
                "denoising\nMFGP: Emukit / GPy co-kriging\nIVR active-learning optimizer",
                size=32,
                fill=LAV,
                outline=PURPLE,
                fg=INK,
            ),
            Node(
                step=1,
                x=1060,
                y=250,
                w=740,
                h=360,
                title="Application adapters",
                text="Preset: public command + result location\nApplication owns science, input formats, "
                "defaults and provider",
                size=32,
                fill=TEAL_L,
                outline=TEAL,
                fg=INK,
            ),
            Arrow(step=1, pts=[(1050, 440), (892, 440)], color=TEAL),
            Arrow(step=2, pts=[(970, 240), (970, 860)], dashed=True, color=GREY, width=3),
            Text(
                step=2,
                x=600,
                y=870,
                w=740,
                size=26,
                color=MUTED,
                align="left",
                text="Boundary: core and schemas import no optical modules",
            ),
            Node(
                step=3,
                x=1060,
                y=650,
                w=740,
                h=80,
                text="Shared checkout skills",
                size=30,
                fill=PAPER,
                outline=TEAL,
            ),
            Node(
                step=3,
                x=1060,
                y=760,
                w=740,
                h=80,
                text="Codex  ·  Claude Code",
                size=30,
                fill=PAPER,
                outline=PURPLE,
            ),
            Arrow(step=3, pts=[(1430, 758), (1430, 734)]),
            Arrow(step=3, pts=[(1430, 648), (1430, 616)]),
        ],
        ["docs/study-plugins.md", "CLAUDE.md (module layout, decoupling rules)"],
    ),
    Scene(
        "03-operations",
        "Independent operations",
        "Every operation is explicit",
        [
            Beat(
                "Each operation is independent, and is only performed when you explicitly ask for it."
            ),
            Beat(
                "Inspection, diagnosis and comparison read saved evidence, and never launch missing runs."
            ),
            Beat(
                "A proposal is saved data, not a job; executing it writes a fresh output and preserves the baseline."
            ),
            Beat(
                "Dashed arrows are optional: you can stop after any run, and recovery is only for interruptions."
            ),
        ],
        [
            *[
                Node(
                    x=120 + i * 345,
                    y=270,
                    w=270,
                    h=100,
                    text=t,
                    size=29,
                    fill=TEAL_L if ro else LAV,
                    outline=TEAL if ro else PURPLE,
                )
                for i, (t, ro) in enumerate(
                    [
                        ("Run", 0),
                        ("Inspect · Diagnose", 1),
                        ("Propose", 0),
                        ("Execute trial", 0),
                        ("Compare", 1),
                    ]
                )
            ],
            Node(
                x=120,
                y=520,
                w=270,
                h=100,
                text="Recover",
                size=29,
                fill=PAPER,
                outline=PURPLE,
                dashed=True,
            ),
            *[
                Node(
                    x=120 + i * 345, y=520, w=270, h=100, text=t, size=29, fill=LAV, outline=PURPLE
                )
                for i, t in [(2, "Select"), (3, "Finalize once"), (4, "Export")]
            ],
            Arrow(pts=[(1084, 320), (1148, 320)]),
            Arrow(pts=[(1084, 570), (1148, 570)]),
            Arrow(pts=[(1429, 570), (1493, 570)]),
            Arrow(step=3, pts=[(390, 320), (455, 320)], dashed=True),
            Arrow(step=3, pts=[(735, 320), (800, 320)], dashed=True),
            Arrow(step=3, pts=[(1429, 320), (1493, 320)], dashed=True),
            Arrow(step=3, pts=[(1635, 374), (1635, 445), (945, 445), (945, 512)], dashed=True),
            Arrow(step=3, pts=[(255, 518), (255, 378)], dashed=True),
            Text(
                step=1,
                x=120,
                y=690,
                w=1680,
                size=32,
                color=TEAL,
                kind="bold",
                max_h=60,
                text="Read-only: inspect, diagnose, compare. They never launch missing runs.",
            ),
            Text(
                step=2,
                x=120,
                y=760,
                w=1680,
                size=32,
                color=INK,
                max_h=100,
                text="A proposal is data, not a job. Execution writes a fresh folder; the baseline is preserved.",
            ),
            Arrow(step=3, pts=[(120, 905), (250, 905)]),
            Text(step=3, x=270, y=885, w=380, size=28, color=INK, text="required order"),
            Arrow(step=3, pts=[(620, 905), (750, 905)], dashed=True),
            Text(step=3, x=770, y=885, w=900, size=28, color=INK, text="optional transition"),
        ],
        [".agents/skills/*/SKILL.md", "docs/lar-complete-example.md"],
    ),
    Scene(
        "04-general-demo",
        "General minimal example",
        "S1: where should the simulator run next?",
        [
            Beat(
                "The general minimal example needs no LAr application. From the checkout, run pixi run demo.",
                "The general minimal example needs no lar application. From the checkout, run pixie run demo.",
            ),
            Beat(
                "The CNP reconstructs event probability on the S1 analytical grid; the saved baseline recorded "
                "a mean absolute error of 0.0105.",
                "The C N P reconstructs event probability on the S1 analytical grid; the saved baseline recorded "
                "a mean absolute error of 0.0105.",
            ),
            Beat(
                "Before active learning, the GP predicted 0.183 at θ ≈ 0.0101, with predictive variance 0.0014.",
                "Before active learning, the G P predicted 0.183 at theta near 0.0101, with predictive variance "
                "0.0014.",
            ),
            Beat(
                "IVR then spent three extra simulations, first at θ = −1, and integrated variance fell from "
                "0.0029 to 0.0022.",
                "I V R then spent three extra simulations, first at theta equals minus one, and integrated "
                "variance fell from 0.0029 to 0.0022.",
            ),
        ],
        [
            Command(x=120, y=250, w=640, text="pixi run demo"),
            Text(
                x=120,
                y=350,
                w=640,
                size=28,
                color=MUTED,
                max_h=80,
                text="Saved run shown: outputs/s1/delivery-baseline",
            ),
            Stat(
                step=1,
                x=120,
                y=440,
                w=640,
                h=150,
                value="0.0105",
                label="CNP grid MAE vs analytical p",
            ),
            Stat(
                step=2,
                x=120,
                y=615,
                w=640,
                h=150,
                value="0.183  (var 0.0014)",
                label="GP mean at θ ≈ 0.0101, before IVR",
                vsize=40,
            ),
            Stat(
                step=3,
                x=120,
                y=790,
                w=640,
                h=150,
                value="θ = −1.0 first",
                vsize=40,
                label="Integrated variance 0.0029 → 0.0022 in 3 picks",
            ),
            Picture(
                step=0,
                until=1,
                x=820,
                y=300,
                w=980,
                h=420,
                path="docs/images/s1-reconstruction.png",
                source="docs/images/s1-reconstruction.png",
            ),
            Picture(
                step=2,
                until=2,
                x=820,
                y=250,
                w=980,
                h=640,
                path="docs/images/s1-initial-gp.png",
                source="docs/images/s1-initial-gp.png",
            ),
            Picture(
                step=3,
                x=820,
                y=300,
                w=980,
                h=430,
                path="docs/images/s1-ivr.png",
                source="docs/images/s1-ivr.png",
            ),
        ],
        [
            f"{S1B}: grid_mae, initial_posterior, first_acquisition, ivr_trace",
            "docs/general-minimal-example.md",
        ],
        ["pixi run demo"],
    ),
    Scene(
        "05-general-trial",
        "General explicit trial",
        "One saved proposal: a seed sensitivity check",
        [
            Beat(
                "A saved proposal changed only the CNP training sampling seed, from zero to one.",
                "A saved proposal changed only the C N P training sampling seed, from zero to one.",
            ),
            Beat("The repeat recorded a grid error of 0.0138, against 0.0105 for the baseline."),
            Beat(
                "That is a sensitivity signal, not a ranking; the analytical grid guided this trial."
            ),
        ],
        [
            Command(
                x=120,
                y=250,
                w=1680,
                text="pixi run demo --proposal outputs/proposals/s1-seed1.json "
                "--output-dir outputs/s1/trial",
            ),
            Text(
                x=120,
                y=360,
                w=1680,
                size=30,
                color=INK,
                max_h=90,
                text="Config diff: training.seed 0 → 1. Initialization, grid, GP-data and IVR seeds fixed.",
            ),
            Bars(
                step=1,
                x=120,
                y=480,
                w=1680,
                vmax=0.015,
                rows=[
                    ("Baseline, seed 0", 0.010492767600452532, PURPLE),
                    ("Trial, seed 1", 0.013768344527559045, TEAL),
                ],
            ),
            Text(
                step=1,
                x=120,
                y=680,
                w=1680,
                size=26,
                color=MUTED,
                text="grid_mae from outputs/s1/delivery-baseline and outputs/s1/delivery-trial",
            ),
            Node(
                step=2,
                x=120,
                y=760,
                w=1680,
                h=150,
                size=32,
                fill=PAPER,
                outline=TEAL,
                text="Sensitivity, not a ranking. One repeat cannot establish robustness; "
                "the analytical grid guided this trial.",
            ),
        ],
        [
            f"{S1B}: grid_mae",
            f"{S1T}: grid_mae, proposal",
            "outputs/proposals/s1-delivery.json: config_diff",
        ],
        ["pixi run demo --proposal outputs/proposals/s1-seed1.json --output-dir outputs/s1/trial"],
    ),
    Scene(
        "06-lar-preparation",
        "LAr application · preparation",
        "Synthetic optical inputs with fixed roles",
        [
            Beat(
                "The LAr example is a synthetic optical study built from pinned framework and application sources.",
                "The lar example is a synthetic optical study built from pinned framework and application sources.",
            ),
            Beat(
                "Preparation follows repeated photon records to one binary outcome per photon, and assigns roles."
            ),
            Beat(
                "Only development roles reach the provider; reserved test files and manifests are held back."
            ),
        ],
        [
            Command(x=120, y=250, w=700, text="pixi run lar-demo"),
            Bullets(
                x=120,
                y=380,
                w=700,
                size=32,
                rows=[
                    (0, "Synthetic LH5 inputs from pinned framework and application commits"),
                    (1, "Repeated photon records → one binary outcome per photon"),
                    (1, "Roles assigned before any training"),
                    (2, "The provider sees development roles only"),
                    (2, "Reserved test files and manifests stay held back"),
                ],
            ),
            Picture(
                x=880,
                y=260,
                w=920,
                h=560,
                path="docs/images/lar-roles.png",
                source="docs/images/lar-roles.png",
            ),
        ],
        ["docs/lar-synthetic-preparation.md", "docs/images/lar-roles.png"],
        ["pixi run lar-demo"],
    ),
    Scene(
        "07-lar-baseline",
        "LAr application · phase 04c baseline (current)",
        "Baseline: MLP with a Bayesian last layer",
        [
            Beat(
                "On the integrated source, the research baseline trains a small MLP with a Bayesian last "
                "layer on LF events only, predicts eight unlabeled positions, and scores twenty-four HF "
                "validation voxels.",
                "On the integrated source, the research baseline trains a small M L P with a Bayesian last "
                "layer on L F events only, predicts eight unlabeled positions, and scores twenty-four H F "
                "validation voxels.",
            ),
            Beat(
                "Sixteen are dense negative-x voxels and eight are sparse positive-x voxels, each with 512 photons.",
                "Sixteen are dense negative x voxels and eight are sparse positive x voxels, each with 512 photons.",
            ),
            Beat(
                "It over-predicted every voxel: mean absolute error 0.311, none inside its 95% interval, "
                "and residuals tracked voxel y with correlation −0.973.",
                "It over predicted every voxel: mean absolute error 0.311, none inside its 95 percent "
                "interval, and residuals tracked voxel y with correlation minus 0.973.",
            ),
        ],
        [
            Command(
                x=120,
                y=240,
                w=1680,
                size=24,
                text="pixi run lar-research --framework-source integrated --output-dir "
                "outputs/lar-training/phase04c-baseline",
            ),
            Picture(
                x=120,
                y=350,
                w=1100,
                h=470,
                path="docs/media/framework-assets/lar-04c-mlp-diagnostics.png",
                source=f"{LB}/diagnostics.png",
            ),
            Stat(
                step=0,
                x=1250,
                y=345,
                w=550,
                h=128,
                vsize=40,
                value="8 + 24",
                label="unlabeled predictions + HF validation",
            ),
            Stat(
                step=1,
                x=1250,
                y=478,
                w=550,
                h=128,
                vsize=40,
                value="16 + 8",
                label="dense −x + sparse +x · 512 photons",
            ),
            Stat(
                step=2,
                x=1250,
                y=611,
                w=550,
                h=128,
                vsize=40,
                value="MAE 0.311",
                accent=PURPLE,
                label="bias +0.309 dense / +0.315 sparse",
            ),
            Stat(
                step=2,
                x=1250,
                y=744,
                w=550,
                h=128,
                value="0 / 24 · r −0.973",
                vsize=34,
                accent=PURPLE,
                label="inside 95% · residual vs voxel y",
            ),
            Text(
                x=120,
                y=830,
                w=1100,
                size=24,
                color=MUTED,
                max_h=130,
                text="Current run: outputs/lar-training/phase04c-baseline · MLP [16, 16], 30 steps, "
                "lr 0.001, seed 0, BLL 1024 draws · clean framework 4d8eef3 · application 31ee07f",
            ),
        ],
        [
            f"{LB}/training-report.json: resolved_training, diagnostics.regions, "
            "diagnostics.residual_y_correlation, verification.mae, identity.sources",
            f"{EV4}/baseline.json",
            f"{EV4}/independent-oracle.json: baseline.scores",
            "docs/lar-study-comparison.md",
        ],
        [
            "pixi run lar-research --framework-source integrated --output-dir "
            "outputs/lar-training/phase04c-baseline"
        ],
    ),
    Scene(
        "08-lar-model-choice",
        "LAr application · phase 04c model choice (current)",
        "One model switch, fixed protocol, no winner",
        [
            Beat(
                "From that saved evidence, the host chose the other supported model: a neural field with "
                "the same Bayesian last layer, to test whether the position-aligned residuals change."
            ),
            Beat(
                "It adds sine and cosine features of voxel position, four frequencies up to two cycles per "
                "unit, and keeps raw position and every photon input; photon positions are not encoded."
            ),
            Beat(
                "Hyperparameters were kept, so only the model changes. The proposal saves the full "
                "before-and-after model, evidence and rationale; no config is edited."
            ),
            Beat(
                "On explicit request it ran in a fresh folder, with the same preparation, LF training and "
                "selection, HF voxels and donors. Mean absolute error was 0.311 for the MLP and 0.290 for the field.",
                "On explicit request it ran in a fresh folder, with the same preparation, L F training and "
                "selection, H F voxels and donors. Mean absolute error was 0.311 for the M L P and 0.290 for the field.",
            ),
            Beat(
                "Both still over-predicted every voxel and covered none; the y trend stayed, at −0.973 and "
                "−0.964. Mixed NLL was unstable in all voxels, so that conclusion is withheld.",
                "Both still over predicted every voxel and covered none; the y trend stayed, at minus 0.973 and "
                "minus 0.964. Mixed N L L was unstable in all voxels, so that conclusion is withheld.",
            ),
            Beat(
                "The comparison declares no winner: one seed each, a fixture that guided the proposal, and "
                "both stopped at their last step, possibly undertrained."
            ),
        ],
        [
            *chips(
                235,
                ["Diagnose", "Propose", "Execute trial", "Compare"],
                w=330,
                h=80,
                gap=120,
                size=28,
                fill=LAV,
                outline=PURPLE,
            ),
            Text(
                x=570,
                y=325,
                w=420,
                size=24,
                color=TEAL,
                kind="bold",
                text="trials.py --model field",
            ),
            Node(
                until=2,
                x=120,
                y=380,
                w=800,
                h=270,
                title="Before: MLP / BLL",
                size=28,
                fill=LAV,
                outline=PURPLE,
                text="hidden [16, 16] · dropout 0\nBLL prior 1.0 · 1024 draws · seed 0\n"
                "Inputs: raw θ + all photon inputs",
            ),
            Arrow(step=1, until=2, pts=[(930, 515), (1000, 515)], color=TEAL),
            Node(
                step=1,
                until=2,
                x=1010,
                y=380,
                w=790,
                h=270,
                title="After: Fourier-θ field / BLL",
                size=28,
                fill=TEAL_L,
                outline=TEAL,
                text="Same widths, dropout and BLL\nsin/cos of θ: 4 frequencies, max 2\n"
                "Raw θ and all photon inputs kept",
            ),
            Text(
                step=2,
                until=2,
                x=120,
                y=690,
                w=1680,
                size=28,
                color=TEAL,
                kind="bold",
                max_h=90,
                text="Kept: 30 steps · lr 0.001 · seed 0 · widths, dropout, BLL. Proposal = canonical "
                "before/after model + evidence + rationale. No user config edits.",
            ),
            Command(
                step=2,
                until=2,
                x=120,
                y=800,
                w=1680,
                size=22,
                text="python3 examples/lar_synthetic/trials.py BASELINE --model field --field "
                "diagnostics.residual_y_correlation --rationale '…' --output PROPOSAL",
            ),
            Command(
                step=3,
                x=120,
                y=380,
                w=1050,
                size=22,
                text="pixi run lar-train --proposal PROPOSAL --output-dir NEW_RUN",
            ),
            Picture(
                step=3,
                x=120,
                y=470,
                w=1050,
                h=360,
                path="docs/media/framework-assets/lar-04c-field-diagnostics.png",
                source=f"{LT}/diagnostics.png",
            ),
            Table(
                step=3,
                x=1220,
                y=380,
                widths=[270, 150, 160],
                size=25,
                rows=[
                    ("HF validation", "MLP", "field"),
                    ("MAE", "0.311", "0.290"),
                    ("bias, dense 16", "+0.309", "+0.294"),
                    ("bias, sparse 8", "+0.315", "+0.281"),
                ],
            ),
            Table(
                step=4,
                x=1220,
                y=600,
                widths=[270, 150, 160],
                size=25,
                header=False,
                rows=[
                    ("inside 95%", "0 / 24", "0 / 24"),
                    ("residual–y r", "−0.973", "−0.964"),
                    ("unstable NLL", "24 / 24", "24 / 24"),
                    ("best step", "30 (last)", "30 (last)"),
                ],
            ),
            Node(
                step=5,
                x=120,
                y=850,
                w=1680,
                h=64,
                size=26,
                fill=PAPER,
                outline=TEAL,
                text="winner: null · one seed · validation-guided fixture · exploratory, not proof of superiority",
            ),
        ],
        [
            "outputs/proposals/phase04c-model.json: config_diff.model, evidence, rationale",
            f"{EV4}/proposal.json, {EV4}/host-result.md",
            f"{LT}/training-report.json: resolved_training, diagnostics.regions, residual_y_correlation, best_step",
            f"{EV4}/comparison.json: difference_right_minus_left, unstable_nll_voxels, winner null",
            f"{EV4}/independent-oracle.json: field.scores",
            "docs/framework-integration.md#supported-study-choices (other families not offered)",
        ],
        [
            "python3 examples/lar_synthetic/trials.py outputs/lar-training/phase04c-baseline --model field "
            "--field diagnostics.residual_y_correlation --rationale '…' --output outputs/proposals/phase04c-model.json",
            "pixi run lar-train --proposal outputs/proposals/phase04c-model.json --output-dir "
            "outputs/lar-training/phase04c-field",
            "python3 examples/lar_synthetic/studies.py compare outputs/lar-training/phase04c-baseline "
            "outputs/lar-training/phase04c-field",
        ],
    ),
    Scene(
        "09-recovery",
        "LAr application · recovery",
        "Stage recovery is not optimizer resume",
        [
            Beat(
                "If a run is interrupted, pixi run lar-train with --resume performs stage recovery.",
                "If a run is interrupted, pixie run lar train with resume performs stage recovery.",
            ),
            Beat(
                "It verifies saved receipts, skips completed training, and retries later stages, keeping at "
                "most three archived retries per stage."
            ),
            Beat(
                "It is not optimizer resume: no optimizer or random state is saved, so ambiguous interrupted "
                "training fails explicitly."
            ),
        ],
        [
            Command(x=120, y=250, w=900, text="pixi run lar-train --resume RUN"),
            Node(
                step=1,
                x=120,
                y=390,
                w=820,
                h=520,
                title="Supported: stage recovery",
                size=31,
                fill=TEAL_L,
                outline=TEAL,
                text="Verifies saved stage receipts\nSkips completed training\nRetries prediction, validation "
                "or reporting\nPartial output archived; at most 3 retries per stage",
            ),
            Node(
                step=2,
                x=980,
                y=390,
                w=820,
                h=520,
                title="Not supported",
                size=31,
                fill=GREY_L,
                outline=PURPLE,
                text="Partial optimizer or RNG resume\nA warm start presented as resume\nAmbiguous interrupted "
                "training: explicit failure\nRetrying an interrupted or failed test attempt",
            ),
        ],
        ["docs/study-recovery.md", ".agents/skills/recover-study-run/SKILL.md"],
        ["pixi run lar-train --resume outputs/lar-training/trial"],
    ),
    Scene(
        "10-select-finalize",
        "LAr application · select and test once",
        "Freeze first, then open the test once",
        [
            Beat(
                "Neither phase 04c model has been selected or finalized; their test outcomes remain reserved.",
                "Neither phase zero four C model has been selected or finalized; their test outcomes remain "
                "reserved.",
            ),
            Beat(
                "A separate archived phase 03b example, a 300-step MLP run, shows the protocol: selection "
                "froze step 270 from development evidence alone.",
                "A separate archived phase zero three B example, a 300 step M L P run, shows the protocol: "
                "selection froze step 270 from development evidence alone.",
            ),
            Beat(
                "Its finalization scored three 512-photon negative-x voxels, excluded three 128-photon "
                "positive-x voxels, and left evt_test unused.",
                "Its finalization scored three 512 photon negative x voxels, excluded three 128 photon "
                "positive x voxels, and left the event test split unused.",
            ),
            Beat(
                "All three fell inside conditional 95% intervals, with mean absolute error 0.033. That is "
                "not a field-model result, and it makes no sparse-region claim.",
                "All three fell inside conditional 95 percent intervals, with mean absolute error 0.033. "
                "That is not a field model result, and it makes no sparse region claim.",
            ),
        ],
        [
            Node(
                until=0,
                x=990,
                y=240,
                w=810,
                h=300,
                size=30,
                fill=TEAL_L,
                outline=TEAL,
                text="Phase 04c (current): nothing selected or finalized. Test outcomes reserved; "
                "finalization needs an explicit request.",
            ),
            Command(x=120, y=240, w=820, size=27, text="pixi run lar-select RUN --reason '…'"),
            Text(
                step=1,
                x=120,
                y=330,
                w=820,
                size=26,
                color=PURPLE,
                kind="bold",
                text="HISTORICAL 03b example · step 270 · not 04c",
            ),
            Command(x=120, y=395, w=820, size=27, text="pixi run lar-finalize RUN"),
            Text(
                x=120,
                y=485,
                w=820,
                size=26,
                color=MUTED,
                text="Explicit request · one attempt · predeclared HF cohort",
            ),
            *[
                Node(
                    step=2,
                    x=120 + i * 150,
                    y=545,
                    w=130,
                    h=110,
                    text="512\n−x",
                    size=27,
                    fill=TEAL_L,
                    outline=TEAL,
                )
                for i in range(3)
            ],
            Text(
                step=2,
                x=580,
                y=565,
                w=360,
                size=28,
                color=TEAL,
                kind="bold",
                text="scored · dense negative-x",
            ),
            *[
                Node(
                    step=2,
                    x=120 + i * 150,
                    y=680,
                    w=130,
                    h=110,
                    text="128\n+x",
                    size=27,
                    fill=GREY_L,
                    outline=GREY,
                    fg=MUTED,
                    dashed=True,
                )
                for i in range(3)
            ],
            Text(
                step=2,
                x=580,
                y=700,
                w=360,
                size=28,
                color=MUTED,
                kind="bold",
                text="excluded · unmeasured",
            ),
            Node(
                step=2,
                x=120,
                y=815,
                w=430,
                h=80,
                text="evt_test · unused",
                size=27,
                fill=PAPER,
                outline=GREY,
                fg=MUTED,
                dashed=True,
            ),
            Picture(
                step=3,
                x=990,
                y=240,
                w=810,
                h=380,
                path="docs/media/framework-assets/lar-map-and-test.png",
                source="phase 03b outputs/lar-delivery/map-and-test.png",
                note="Historical artifact",
            ),
            Table(
                step=3,
                x=1010,
                y=640,
                widths=[150, 170, 180, 270],
                size=25,
                row_h=46,
                rows=[
                    ("voxel", "observed", "predicted", "95% interval"),
                    ("0", "102/512", "0.227", "0.178 – 0.283"),
                    ("1", "149/512", "0.244", "0.180 – 0.309"),
                    ("2", "123/512", "0.265", "0.213 – 0.322"),
                ],
            ),
            Text(
                step=3,
                x=1010,
                y=850,
                w=790,
                size=26,
                color=PURPLE,
                kind="bold",
                text="3 / 3 inside · MAE 0.033 · no sparse-region claim",
            ),
        ],
        [
            f"{EV4}/final-preflight.json: selected false, finalized false, reserved outcomes not opened",
            f"{FR} (historical 03b): selection.best_step, verification.mae",
            f"{EV3}/development-delivery/test-predictions.csv (historical 03b)",
            "docs/study-finalization.md",
        ],
        ["pixi run lar-select RUN --reason 'DEVELOPMENT RATIONALE'", "pixi run lar-finalize RUN"],
    ),
    Scene(
        "11-export-caveats",
        "LAr application · export and limits",
        "A readable delivery with explicit limits",
        [
            Beat(
                "In that archived 03b example, export wrote an HTML report, an eight-position map, and "
                "verified provenance.",
                "In that archived zero three B example, export wrote an H T M L report, an eight position "
                "map, and verified provenance.",
            ),
            Beat(
                "Both studies use synthetic LF support models: not detector qualification, and not a fair "
                "comparison to rate models trained on LF2 plus HF.",
                "Both studies use synthetic L F support models: not detector qualification, and not a fair "
                "comparison to rate models trained on L F 2 plus H F.",
            ),
            Beat(
                "Intervals are conditional; they exclude donor Monte Carlo error, training variability and "
                "misspecification, and mixed NLL depends on posterior draws.",
                "Intervals are conditional; they exclude donor Monte Carlo error, training variability and "
                "misspecification, and mixed N L L depends on posterior draws.",
            ),
            Beat(
                "Test results never steer this study. Any test-informed idea needs a newly documented study "
                "with independent confirmation data."
            ),
        ],
        [
            Command(
                x=120,
                y=240,
                w=1680,
                text="pixi run study-export lar RUN --output-dir outputs/lar-delivery",
            ),
            Text(
                x=1240,
                y=455,
                w=560,
                size=22,
                color=PURPLE,
                kind="bold",
                text="Shown: HISTORICAL 03b delivery, not 04c",
            ),
            *chips(
                355,
                ["report.html", "map.csv · 8 positions", "final-report.json"],
                w=500,
                h=80,
                gap=90,
                size=28,
                fill=PAPER,
                outline=TEAL,
            ),
            Node(
                step=1,
                x=120,
                y=490,
                w=540,
                h=430,
                title="Scope",
                size=29,
                fill=LAV,
                outline=PURPLE,
                text="Synthetic LF support models\nNot detector qualification\nNot a fair comparison to LF2 + HF "
                "rate models",
            ),
            Node(
                step=2,
                x=690,
                y=490,
                w=540,
                h=430,
                title="Uncertainty",
                size=29,
                fill=LAV,
                outline=PURPLE,
                text="Conditional last-layer + binomial\nExcludes donor Monte Carlo error\nExcludes training "
                "variability and misspecification",
            ),
            Node(
                step=3,
                x=1260,
                y=490,
                w=540,
                h=430,
                title="No test feedback",
                size=29,
                fill=TEAL_L,
                outline=TEAL,
                text="Test never guides this study\nNew idea: document a new study\nUse independent "
                "confirmation data",
            ),
        ],
        [
            f"{FR} (historical 03b): scope, uncertainty",
            f"{EV3}/development-delivery/map.csv, report.html (historical 03b)",
            f"{LB}/training-report.json: diagnostics.interpretation, donor_monte_carlo_error",
        ],
        ["pixi run study-export lar outputs/lar-training/trial --output-dir outputs/lar-delivery"],
    ),
    Scene(
        "12-close",
        "Recap",
        "Explicit steps, traceable claims",
        [
            Beat(
                "Run, inspect, propose, execute, recover, select, finalize once, and export: each step explicit, "
                "each claim traceable to saved evidence."
            ),
            Beat(
                "Start with the general minimal example, then follow the complete LAr guide on the integrated source.",
                "Start with the general minimal example, then follow the complete lar guide on the integrated source.",
            ),
        ],
        [
            *[
                Node(
                    x=120 + i * 212,
                    y=300,
                    w=190,
                    h=90,
                    text=t,
                    size=25,
                    fill=LAV if i % 2 else TEAL_L,
                    outline=PURPLE if i % 2 else TEAL,
                )
                for i, t in enumerate(
                    [
                        "Run",
                        "Inspect",
                        "Propose",
                        "Execute",
                        "Recover",
                        "Select",
                        "Finalize\nonce",
                        "Export",
                    ]
                )
            ],
            Text(
                x=120,
                y=460,
                w=1680,
                size=44,
                color=PURPLE,
                kind="bold",
                text="Each step explicit. Each claim traceable to saved evidence.",
            ),
            Bullets(
                x=120,
                y=540,
                w=1680,
                size=32,
                rows=[
                    (1, "docs/general-minimal-example.md  ·  pixi run demo"),
                    (
                        1,
                        "docs/lar-complete-example.md  ·  lar-research --framework-source integrated",
                    ),
                    (1, "docs/framework-integration.md  ·  supported model choices"),
                    (1, "docs/media/framework-overview.md  ·  how this video is regenerated"),
                ],
            ),
            Text(
                step=1,
                x=120,
                y=800,
                w=1680,
                size=24,
                color=MUTED,
                max_h=90,
                text=f"Script, storyboard and renderer authored by {AUTHOR}; {REVISION}. Narration: local "
                "libespeak-ng. Synthetic data; 03b original archived in docs/media/archive/phase03b.",
            ),
        ],
        ["docs/general-minimal-example.md", "docs/lar-complete-example.md"],
    ),
]


# --------------------------------------------------------------------------- render
# Scenes whose lowest element sits near the caption band get one-line cues (limit 60 chars).
SHORT_CUES = {"08-lar-model-choice", "12-close"}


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


class Speech:
    """Synchronous libespeak-ng synthesis into 16-bit mono PCM."""

    def __init__(self, rate: int) -> None:
        name = ctypes.util.find_library("espeak-ng") or "libespeak-ng.so.1"
        self.lib = ctypes.CDLL(name)
        self.sample_rate = self.lib.espeak_Initialize(1, 0, None, 0)  # AUDIO_OUTPUT_RETRIEVAL
        if self.sample_rate <= 0:
            raise RuntimeError("libespeak-ng failed to initialize")
        self._chunks: list[bytes] = []
        proto = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p
        )

        def collect(samples, count, _events):
            if samples and count > 0:
                self._chunks.append(ctypes.string_at(samples, count * 2))
            return 0

        self._callback = proto(collect)
        self.lib.espeak_SetSynthCallback(self._callback)
        self.lib.espeak_SetVoiceByName(b"en-us")
        self.lib.espeak_SetParameter(1, rate, 0)  # espeakRATE
        self.lib.espeak_SetParameter(3, 46, 0)  # espeakPITCH
        self.lib.espeak_SetParameter(4, 40, 0)  # espeakRANGE

    def say(self, text: str) -> bytes:
        self._chunks = []
        data = text.encode("utf-8")
        self.lib.espeak_Synth(
            data, len(data) + 1, 0, 1, 0, 1, None, None
        )  # POS_CHARACTER, CHARS_UTF8
        self.lib.espeak_Synchronize()
        pcm = b"".join(self._chunks)
        return trim_silence(pcm)


def trim_silence(pcm: bytes, threshold: int = 120) -> bytes:
    import array

    samples = array.array("h", pcm)
    start, end = 0, len(samples)
    while start < end and abs(samples[start]) < threshold:
        start += 1
    while end > start and abs(samples[end - 1]) < threshold:
        end -= 1
    return samples[max(0, start - 200) : min(len(samples), end + 800)].tobytes()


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
    parser.add_argument("--rate", type=int, default=225, help="espeak words-per-minute")
    parser.add_argument(
        "--stills-only", action="store_true", help="write one still per beat and stop"
    )
    args = parser.parse_args()

    lead, gap, tail, blend_scene, blend_beat = 0.5, 0.38, 0.6, 14, 7
    work = Path(tempfile.mkdtemp(prefix="framework-video-"))
    speech = Speech(args.rate)
    sr = speech.sample_rate
    audio, timeline, cues, frame_list = bytearray(), [], [], []
    clock, prev = 0.0, None
    for si, scene in enumerate(SCENES):
        scene_start = clock
        beats_out = []
        for bi, beat in enumerate(scene.beats):
            still = render_still(scene, bi, si)
            still_path = work / f"s{si:02d}b{bi:02d}.jpg"
            still.save(still_path, quality=94, subsampling=0)
            pcm = speech.say(beat.say or beat.caption)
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
            if args.stills_only:
                still.save(work / f"preview_{si:02d}_{bi:02d}.png")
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
    if args.stills_only:
        return
    if not 180 <= total <= 300:
        raise SystemExit(f"Total {total:.1f}s outside 180-300s; adjust --rate")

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
        f"Authored by {AUTHOR}; {REVISION}. Times are actual narration segment times in `{STEM}.mp4`.",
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
        "narration": "local libespeak-ng, en-us",
        "rate_wpm": args.rate,
        "resolution": [W, H],
        "fps": FPS,
        "duration": round(total, 3),
        "probe": probe,
        "mp4_sha256": sha256(mp4),
        "revision": REVISION,
        "archive": "docs/media/archive/phase03b",
        "regenerate": "FRAMEWORK_FFMPEG_DIR=<ffmpeg bin> <python with Pillow> "
        "scripts/render_framework_overview.py",
        "scenes": timeline,
    }
    (MEDIA / f"{STEM}-storyboard.json").write_text(
        json.dumps(board, indent=2, ensure_ascii=False) + "\n"
    )
    sb = [
        "# RESUM_FLEX framework overview — storyboard",
        "",
        f"Authored by {AUTHOR}; {REVISION}. Generated from `SCENES` in `scripts/render_framework_overview.py`; edit there.",
        f"Duration {total:.1f}s, {W}x{H} @ {FPS} fps.",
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
