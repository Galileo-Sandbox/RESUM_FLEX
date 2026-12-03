"""Standalone covers for Episodes 2-4 in the approved Episode-1 cover language: brand line,
concrete title, coloured method line, a contents list that names the chapters, the series strip,
and one visual idea on the right (passed in as a drawing callback)."""

from __future__ import annotations

from style import CORAL, CORAL_L, FAINT, INK, MUTED, SKY, TEAL_L, VIOLET, VIOLET_L, Canvas, measure

EPISODES = ["S1 example", "LAr optical map", "Read the evidence", "Work with the agent"]


def cover(n, title_lines, method, contents, right, bt):
    c = Canvas()
    c.background(
        [
            (1380, 360, 560, 300, VIOLET_L, 0.5),
            (1420, 760, 600, 260, TEAL_L, 0.55),
            (250, 820, 420, 260, CORAL_L, 0.45),
            (420, 240, 520, 220, SKY, 0.6),
        ]
    )
    LX = 104
    with c.anim(0.1, 0.5, "left"):
        c.text(LX, 150, "RESUM_FLEX", 36, 700, VIOLET, ls=7)
        c.add(f'<rect x="{LX}" y="174" width="72" height="6" rx="3" fill="{CORAL}"/>')
    TS = 76
    while max(measure(t, TS, 700) for t in title_lines) > 820:
        TS -= 1
    with c.anim(0.3, 0.6, "rise"):
        for k, t in enumerate(title_lines):
            c.text(LX, 276 + k * TS * 1.12, t, TS, 700, INK)
    y = 276 + (len(title_lines) - 1) * TS * 1.12 + 82
    with c.anim(0.8, 0.5, "rise"):
        x = LX
        for k, (s, col) in enumerate(method):
            x += c.text(x, y, s, 36, 700, col) + 16
            if k < len(method) - 1:
                ay = y - 12
                c.add(
                    f'<path d="M{x},{ay} H{x + 30} M{x + 19},{ay - 10} L{x + 31},{ay} L{x + 19},{ay + 10}" fill="none" '  # noqa: E501
                    f'stroke="{MUTED}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'  # noqa: E501
                )
                x += 48
    with c.anim(1.0, 0.4, "fade"):
        c.text(LX, y + 78, "IN THIS EPISODE", 19, 700, MUTED, ls=3)
    for k, (s, col) in enumerate(contents):
        yy = y + 132 + k * 58
        with c.anim(1.2 + 0.3 * k, 0.4, "left"):
            c.circle_num(LX + 19, yy - 9, str(k + 1), col, r=19, size=21)
            c.text(LX + 54, yy, s, 29, 500, INK)
    SY = 902
    with c.anim(1.4 + 0.3 * len(contents), 0.5, "fade"):
        c.text(LX, SY - 52, f"EPISODE {n} OF 4", 19, 700, MUTED, ls=3)
        x = LX
        for i, e in enumerate(EPISODES):
            w = measure(e, 21, 500) * 1.05 + 34
            on = i == n - 1
            c.add(
                f'<rect x="{x}" y="{SY - 30}" width="{w}" height="44" rx="22" fill="{INK if on else "none"}" '  # noqa: E501
                f'stroke="{INK if on else FAINT}" stroke-width="2"/>'  # noqa: E501
            )
            c.text(x + w / 2, SY - 1, e, 21, 500, "#fff" if on else MUTED, "middle")
            x += w + 12
    right(c)
    return c
