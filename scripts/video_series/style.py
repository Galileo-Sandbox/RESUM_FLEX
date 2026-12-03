"""Shared RESUM_FLEX visual style: palette, fonts, text measurement, small drawing helpers,
the animation runtime and the HTML page writer. Used by capabilities.py, interaction.py and
motion.py (cover.py keeps its own approved drawing code and imports only RUNTIME/page here).

Animation: wrap any group with Canvas.g(t0, dur, kind) ... Canvas.end(). Kinds:
  fade, rise, left, drop, pop  - opacity (+ small move/scale) eased in from t0 over dur
  wipe                          - reveal left-to-right (curves along an axis)
  draw                          - stroke-draw every path/line in the group
  dim                           - in motion only: fade the group to 25% (focus on something else)
  out                           - fade a transient group away (exit)
Stills are rendered at t = 99, where every animation has finished and dims are ignored.
"""

from contextlib import contextmanager
from pathlib import Path

W, H = 1920, 1080
SAFE_Y = H - 150  # subtitle-safe line: no content below this in final films

PAPER, INK, MUTED, FAINT = "#f6f4ef", "#1f2240", "#6a6c82", "#c9c8d3"
TEAL, TEAL_L = "#2f8f8a", "#cfe8e4"
VIOLET, VIOLET_L = "#4f4690", "#dcd8f0"
CORAL, CORAL_L = "#e0694f", "#f8d5c8"
SKY = "#dbe8f1"
BLUE, BLUE_L = "#3c78b0", "#d3e3f2"  # synthetic LAr
AMBER, AMBER_L = "#b9862a", "#f3e3c2"  # real LAr pilot / recorded-demo badge

FONT_DIR = "/usr/share/fonts/truetype/ubuntu"
FACES = [
    ("RF", 400, "Ubuntu-R.ttf"),
    ("RF", 500, "Ubuntu-M.ttf"),
    ("RF", 700, "Ubuntu-B.ttf"),
    ("RFMono", 400, "UbuntuMono-R.ttf"),
    ("RFMono", 700, "UbuntuMono-B.ttf"),
]
_FONTS = {}


def measure(s, size, weight=400, mono=False):
    from PIL import ImageFont

    f = (
        {400: "UbuntuMono-R.ttf", 700: "UbuntuMono-B.ttf"}
        if mono
        else {400: "Ubuntu-R.ttf", 500: "Ubuntu-M.ttf", 700: "Ubuntu-B.ttf"}
    )[weight]
    key = (f, size)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(f"{FONT_DIR}/{f}", size)
    return _FONTS[key].getlength(s)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Canvas:
    def __init__(self):
        self.out = []
        self.boxes = []  # text boxes for a simple overlap check

    def add(self, s):
        self.out.append(s)

    def g(self, t0, dur, kind, extra=""):
        self.add(f'<g data-a="{t0} {dur} {kind}" {extra}>')

    def end(self):
        self.add("</g>")

    @contextmanager
    def anim(self, t0, dur, kind):
        self.g(t0, dur, kind)
        yield
        self.end()

    def text(
        self, x, y, s, size, weight=400, fill=INK, anchor="start", ls=0, mono=False, check=True
    ):
        w = measure(
            s, size, weight if not mono else (700 if weight >= 700 else 400), mono
        ) + ls * len(s)
        x0 = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
        if check:
            self.boxes.append((x0, y - 0.75 * size, x0 + w, y + 0.22 * size, s))
        fam = "RFMono" if mono else "RF"
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '  # noqa: E501
            f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{ls}">{esc(s)}</text>'  # noqa: E501
        )
        return w

    def pill(
        self,
        x,
        y,
        s,
        size,
        fg,
        bg="#fff",
        stroke=None,
        weight=500,
        padx=18,
        h=None,
        mono=False,
        op=0.95,
    ):
        """Rounded label; (x, y) is the left/vertical-centre point. Returns width."""
        h = h or round(size * 1.85)
        w = measure(s, size, weight if not mono else 400, mono) * 1.06 + 2 * padx
        st = f'stroke="{stroke}" stroke-width="2"' if stroke else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h}" rx="{h / 2}" fill="{bg}" fill-opacity="{op}" {st}/>'  # noqa: E501
        )
        self.text(x + padx, y + size * 0.36, s, size, weight, fg, mono=mono)
        return w

    def circle_num(self, x, y, n, c, r=21, size=24):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
        self.text(x, y + size * 0.36, n, size, 700, "#fff", "middle", check=False)

    def arrow(self, d, color, w=4, head=13, opacity=1.0, dash=None):
        """Path d (absolute, ends with 'L x,y' or 'H'/'V' segments not supported) + head at end."""
        import re

        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", d)]
        (px, py), (tx_, ty) = (nums[-4], nums[-3]), (nums[-2], nums[-1])
        import math

        L = math.hypot(tx_ - px, ty - py) or 1
        ux, uy = (tx_ - px) / L, (ty - py) / L
        bx, by = tx_ - ux * head, ty - uy * head
        da = f'stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linecap="round" '
            f'stroke-linejoin="round" stroke-opacity="{opacity}" {da}/>'
        )
        self.add(
            f'<path data-nodraw="1" d="M{bx - uy * head * 0.75:.1f},{by + ux * head * 0.75:.1f} L{tx_:.1f},{ty:.1f} '  # noqa: E501
            f'L{bx + uy * head * 0.75:.1f},{by - ux * head * 0.75:.1f}" fill="none" stroke="{color}" '  # noqa: E501
            f'stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="{opacity}"/>'  # noqa: E501
        )

    def background(self, blobs, dots=None):
        self.add(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')
        for cx, cy, rx, ry, c, o in blobs:
            self.add(
                f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{c}" opacity="{o}" filter="url(#blur)"/>'  # noqa: E501
            )
        if dots:
            x0, x1, y0, y1 = dots
            self.add(
                '<g opacity="0.55">'
                + "".join(
                    f'<circle cx="{x}" cy="{y}" r="1.6" fill="{FAINT}"/>'
                    for x in range(x0, x1 + 1, 40)
                    for y in range(y0, y1 + 1, 40)
                )
                + "</g>"
            )

    def check(self, gap=3):
        bad = []
        b = self.boxes
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                p, q = b[i], b[j]
                if (
                    p[0] < q[2] + gap
                    and q[0] < p[2] + gap
                    and p[1] < q[3] + gap
                    and q[1] < p[3] + gap
                ):
                    bad.append(f"text overlap: {p[4]!r} x {q[4]!r}")
        for p in b:
            if p[3] > SAFE_Y + 2:
                bad.append(f"below subtitle-safe line: {p[4]!r} (bottom {p[3]:.0f})")
            if p[0] < 40 or p[2] > W - 40:
                bad.append(f"too close to frame edge: {p[4]!r}")
        for m in bad:
            print("CHECK", m)
        print(f"check: {len(bad)} problem(s)")

    def svg(self, extra_defs=""):
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>{DEFS}{extra_defs}</defs>
{chr(10).join(self.out)}
</svg>"""  # noqa: E501


DEFS = f"""
<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="70"/></filter>
<filter id="shadow" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="{INK}" flood-opacity="0.2"/></filter>
<filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="6" stdDeviation="12" flood-color="{INK}" flood-opacity="0.10"/></filter>
"""  # noqa: E501

RUNTIME = r"""
const ease = p => 1 - Math.pow(1 - p, 3);
function animate(root, t, motion) {
  for (const el of root.querySelectorAll('[data-a]')) {
    const [t0, d, kind] = el.dataset.a.split(' ');
    const p = Math.min(1, Math.max(0, (t - +t0) / +d)), e = ease(p);
    el.style.transformBox = 'fill-box'; el.style.transformOrigin = 'center';
    if (kind === 'dim') { el.style.opacity = motion ? 1 - 0.75 * e : ''; continue; }
    if (kind === 'draw') {
      for (const s of el.querySelectorAll('path,line')) {
        if (s.dataset.nodraw) { s.style.opacity = p >= 0.98 ? 1 : 0; continue; }
        const L = s.getTotalLength(); s.style.strokeDasharray = `${L} ${L}`; s.style.strokeDashoffset = L * (1 - e);
        if (p >= 1) { s.style.strokeDasharray = ''; s.style.strokeDashoffset = ''; }
      }
      el.style.opacity = p > 0 ? 1 : 0; continue;
    }
    if (kind === 'out') { el.style.opacity = 1 - e; continue; }      // exit: fade a transient label away
    if (kind === 'wipe') { el.style.opacity = p > 0 ? 1 : 0; el.style.clipPath = p >= 1 ? '' : `inset(-40px ${(1 - e) * 100}% -40px -40px)`; continue; }
    el.style.opacity = e;
    const tr = { rise: `translate(0px, ${(1 - e) * 26}px)`, left: `translate(${(1 - e) * -36}px, 0px)`,
                 drop: `translate(0px, ${(1 - e) * -30}px)`, pop: `scale(${0.82 + 0.18 * e})` }[kind];
    el.style.transform = p >= 1 || !tr ? '' : tr;
  }
}
const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))));
"""  # noqa: E501


def faces_css():
    return "\n".join(
        f'@font-face{{font-family:{f};font-weight:{w};src:url("file://{FONT_DIR}/{fn}")}}'
        for f, w, fn in FACES
    )


def page(body, script, title="RESUM_FLEX"):
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>{faces_css()}
html,body{{margin:0;background:{PAPER};overflow:hidden}} svg{{display:block}}
.scene{{position:absolute;left:0;top:0;width:{W}px;height:{H}px}}</style></head>
<body>{body}<script>{RUNTIME}
{script}</script></body></html>"""  # noqa: E501


def write_scene(stem, svg):
    """Standalone still page: renderAt(t) runs the scene timeline (stills use t = 99)."""
    here = Path(__file__).resolve().parent / "build"
    here.mkdir(exist_ok=True)
    (here / f"{stem}.svg").write_text(svg)
    (here / f"{stem}.html").write_text(
        page(
            f'<div class="scene" id="s">{svg}</div>',
            "window.renderAt = t => { animate(document.getElementById('s'), t, false); return frame(); };",  # noqa: E501
        )
    )
    print("wrote", here / f"{stem}.html")
