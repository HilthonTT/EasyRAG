# ruff: noqa: E501  (SVG markup templates)
"""Generate assets/logo.svg and the README banners.

An index of chunk cubes, with the retrieved chunk lifted out in orange.

Run: uv run python scripts/make_logo.py
"""

import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "assets"
K = 0.8660254

THEMES = {
    "light": dict(
        bg="#F8F2E7",
        ink="#201C19",
        top="#FFFBF3",
        left="#E7DCC8",
        right="#CDBEA5",
        dots="#E3D8C5",
        muted="#74675B",
        chip="#FFFBF3",
    ),
    "dark": dict(
        bg="#171411",
        ink="#F3EBDD",
        top="#3A332B",
        left="#2A2520",
        right="#211D19",
        dots="#2C2620",
        muted="#A8998A",
        chip="#211D19",
    ),
}
ORANGE = dict(top="#E07A3C", left="#BB5015", right="#8E3A0C")


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def pts(p):
    return " ".join(f"{f(x)},{f(y)}" for x, y in p)


def cube(cx, cy, s, faces, ink, sw):
    """Isometric cube; (cx, cy) is the centre vertex where the three faces meet."""
    h = s * K
    top = [(cx, cy - s), (cx + h, cy - s / 2), (cx, cy), (cx - h, cy - s / 2)]
    left = [(cx - h, cy - s / 2), (cx, cy), (cx, cy + s), (cx - h, cy + s / 2)]
    right = [(cx, cy), (cx + h, cy - s / 2), (cx + h, cy + s / 2), (cx, cy + s)]
    hexa = [
        (cx, cy - s),
        (cx + h, cy - s / 2),
        (cx + h, cy + s / 2),
        (cx, cy + s),
        (cx - h, cy + s / 2),
        (cx - h, cy - s / 2),
    ]
    o = [
        f'<polygon points="{pts(top)}" fill="{faces["top"]}"/>',
        f'<polygon points="{pts(left)}" fill="{faces["left"]}"/>',
        f'<polygon points="{pts(right)}" fill="{faces["right"]}"/>',
        f'<path d="M{f(cx)},{f(cy)} L{f(cx)},{f(cy + s)} M{f(cx)},{f(cy)} L{f(cx - h)},{f(cy - s / 2)} '
        f'M{f(cx)},{f(cy)} L{f(cx + h)},{f(cy - s / 2)}" stroke="{ink}" stroke-width="{f(sw * 0.75)}" '
        f'stroke-linecap="round" fill="none"/>',
        f'<polygon points="{pts(hexa)}" fill="none" stroke="{ink}" stroke-width="{f(sw)}" stroke-linejoin="round"/>',
    ]
    return "\n    ".join(o)


def mark(ox, oy, s, t, sw):
    """The index: a pyramid of three cubes; the retrieved chunk lifts out, top right, in orange."""
    plain = dict(top=t["top"], left=t["left"], right=t["right"])
    h = s * K
    parts = [
        cube(ox, oy - s, s, plain, t["ink"], sw),  # back
        cube(ox - h, oy - s / 2 + s * 0.5, s, plain, t["ink"], sw),  # front left
        cube(ox + h, oy - s / 2 + s * 0.5, s, plain, t["ink"], sw),  # front right
    ]
    # retrieved chunk, lifted up and to the right
    rx, ry = ox + 2.4 * h, oy - 2.3 * s
    lift = []
    for dx in (-0.45 * h, 0, 0.45 * h):
        x = rx + dx
        y0 = ry + s * 1.14 + (abs(dx) / h) * s * 0.2
        lift.append(
            f'<line x1="{f(x)}" y1="{f(y0)}" x2="{f(x)}" y2="{f(y0 + s * 0.26)}" '
            f'stroke="{ORANGE["left"]}" stroke-width="{f(sw * 0.8)}" stroke-linecap="round"/>'
        )
    parts += lift
    parts.append(cube(rx, ry, s, ORANGE, t["ink"], sw))
    return "\n    ".join(parts)


def logo():
    t = THEMES["light"]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" width="256" height="256" role="img" aria-label="EasyRAG logo">
  <title>EasyRAG</title>
  <!-- Generated: an index of chunk cubes; the retrieved chunk lifts out in orange. -->
  <rect x="9" y="9" width="282" height="282" rx="54" fill="{t["bg"]}" stroke="{t["ink"]}" stroke-width="12"/>
  <g>
    {mark(119, 205, 46, t, 9)}
  </g>
</svg>
'''


def banner(name):
    t = THEMES[name]
    W, H = 1500, 500
    dots = []
    for gy in range(0, 15):
        for gx in range(0, 44):
            x, y = 560 + gx * 21.9, 70 + gy * 21.9
            if x < 1460 and y < 420:
                dots.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="1.8"/>')
    stages = ["load", "split", "embed", "store", "retrieve", "generate"]
    chips, x = [], 560
    mono = "ui-monospace,'SFMono-Regular','Cascadia Code',Consolas,'DejaVu Sans Mono',monospace"
    for i, st in enumerate(stages):
        w = 22 + len(st) * 14.5
        hot = st == "retrieve"
        fill = ORANGE["left"] if hot else t["chip"]
        col = "#FFFBF3" if hot else t["ink"]
        chips.append(
            f'<rect x="{f(x)}" y="352" width="{f(w)}" height="44" rx="10" fill="{fill}" '
            f'stroke="{t["ink"]}" stroke-width="3.5"/>'
        )
        chips.append(
            f'<text x="{f(x + w / 2)}" y="381" text-anchor="middle" font-family="{mono}" '
            f'font-size="20" font-weight="700" fill="{col}" textLength="{f(len(st) * 12)}">{st}</text>'
        )
        x += w
        if i < len(stages) - 1:
            chips.append(
                f'<path d="M{f(x + 7)},374 h16 m-6,-6 l6,6 l-6,6" stroke="{t["ink"]}" '
                f'stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )
            x += 30
    sans = "'Inter','Segoe UI','Helvetica Neue',Helvetica,Arial,sans-serif"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="EasyRAG: modular retrieval-augmented generation">
  <title>EasyRAG banner</title>
  <!-- Generated ({name}). Text uses textLength so the layout holds whatever font the viewer has. -->
  <rect width="{W}" height="{H}" fill="{t["bg"]}"/>
  <g fill="{t["dots"]}">{"".join(dots)}</g>
  <rect x="14" y="14" width="{W - 28}" height="{H - 28}" rx="28" fill="none" stroke="{t["ink"]}" stroke-width="10"/>
  <g>
    {mark(262, 340, 70, t, 11)}
  </g>
  <text x="556" y="230" font-family="{sans}" font-size="150" font-weight="800" fill="{t["ink"]}" textLength="345" lengthAdjust="spacingAndGlyphs">Easy</text>
  <rect x="918" y="104" width="352" height="150" rx="18" fill="{ORANGE["left"]}" stroke="{t["ink"]}" stroke-width="8"/>
  <text x="943" y="230" font-family="{sans}" font-size="150" font-weight="800" fill="#FFFBF3" textLength="302" lengthAdjust="spacingAndGlyphs">RAG</text>
  <text x="560" y="310" font-family="{sans}" font-size="33" font-weight="600" fill="{t["muted"]}" textLength="700" lengthAdjust="spacingAndGlyphs">Modular retrieval-augmented generation in Python</text>
  {"".join(chips)}
</svg>
'''


(OUT / "logo.svg").write_text(logo(), encoding="utf-8")
(OUT / "banner-light.svg").write_text(banner("light"), encoding="utf-8")
(OUT / "banner-dark.svg").write_text(banner("dark"), encoding="utf-8")
print("ok")
