# ruff: noqa: E501  (SVG markup templates)
"""Generate the logo and the README banners in assets/, as SVG and PNG.

The mark is a stack of three documents, the corpus, with a magnifying glass cut out of the front page.
Colors and style follow Rubigo (github.com/HilthonTT/rubigo): dark slate, white and cool greys, in
solid flat shapes.

Run: uv run python scripts/make_logo.py
The PNGs are screenshots taken by headless Chrome, Chromium or Edge; set CHROME to its path if it
isn't found. Without a browser only the SVGs are written.
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "assets"

THEMES = {
    # sheets: front, middle, back
    "light": dict(
        bg="#FFFFFF", ink="#14171C", muted="#5B6472", sheets=("#14171C", "#4A5361", "#8A93A1")
    ),
    "dark": dict(
        bg="#14171C", ink="#FFFFFF", muted="#A3ABB8", sheets=("#FFFFFF", "#DCE0E7", "#B4BCC8")
    ),
}


def f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def rounded(p, d):
    """Path of the polygon p with its corners rounded, starting d before each vertex."""
    parts = []
    for i, (x, y) in enumerate(p):
        ends = []
        for qx, qy in (p[i - 1], p[(i + 1) % len(p)]):
            k = d / math.hypot(qx - x, qy - y)
            ends.append(f"{f(x + (qx - x) * k)},{f(y + (qy - y) * k)}")
        parts.append(f"{'L' if i else 'M'}{ends[0]} Q{f(x)},{f(y)} {ends[1]}")
    return " ".join(parts) + " Z"


def mark(cx, cy, r, t):
    """The stack of documents, 2r high and centered on (cx, cy), with the magnifying glass cut out."""
    step, fold = 0.2 * r, 0.42 * r  # offset between sheets, size of the folded corner
    w, h = 1.3 * r, 1.6 * r
    x, y = cx - (w + 2 * step) / 2, cy + r - h  # top left of the front sheet
    front, middle, back = t["sheets"]

    def outline(i):  # of the i-th sheet from the front
        left, top = x + i * step, y - i * step
        right, bottom = left + w, top + h
        corners = [
            (left, top),
            (right - fold, top),
            (right, top + fold),
            (right, bottom),
            (left, bottom),
        ]
        return rounded(corners, 0.12 * r)

    def sheet(i, fill):  # edged in the background color, to part it from the sheet behind
        return (
            f'<path d="{outline(i)}" fill="{fill}" stroke="{t["bg"]}" '
            f'stroke-width="{f(0.14 * r)}" paint-order="stroke"/>'
        )

    # The folded corner: a square with a rounded inner corner, clipped to the sheet.
    fx, fy, c = x + w - fold, y + fold, 0.08 * r
    flap = (
        f"M{f(fx)},{f(y)} V{f(fy - c)} Q{f(fx)},{f(fy)} {f(fx + c)},{f(fy)} H{f(x + w)} V{f(y)} Z"
    )
    lx, ly, lens = x + 0.56 * r, y + 0.77 * r, 0.32 * r
    d = math.sqrt(0.5) * r
    handle = f"M{f(lx + 0.42 * d)},{f(ly + 0.42 * d)} L{f(lx + 0.72 * d)},{f(ly + 0.72 * d)}"
    return f"""<clipPath id="page"><path d="{outline(0)}"/></clipPath>
  {sheet(2, back)}
  {sheet(1, middle)}
  {sheet(0, front)}
  <path d="{flap}" fill="{back}" clip-path="url(#page)"/>
  <circle cx="{f(lx)}" cy="{f(ly)}" r="{f(lens)}" fill="none" stroke="{t["bg"]}" stroke-width="{f(0.13 * r)}"/>
  <path d="{handle}" stroke="{t["bg"]}" stroke-width="{f(0.17 * r)}" stroke-linecap="round"/>"""


def wordmark(x, y, t):
    """The name in lowercase, drawn with strokes so it needs no font. (x, y) is the left end of the x-height's
    middle line; returns the markup and its right end."""
    r, w = 39.5, 17  # bowl radius and stroke width
    up, down = y - 48, y + 48
    x += w / 2
    paths = []

    def bowl(x):
        return f"M{f(x)},{f(y)} a{r},{r} 0 1 1 {2 * r:g},0 a{r},{r} 0 1 1 {-2 * r:g},0"

    def tail(x):  # the stem and hook that g and y share
        return f"M{f(x)},{f(up)} V{f(down)} a{r},34.56 0 0 1 -73,18.31"

    for letter in "easyrag":
        right = x + 2 * r
        if letter == "e":
            a = math.radians(48)
            ex, ey = x + r + r * math.cos(a), y + r * math.sin(a)
            paths.append(f"M{f(x)},{f(y)} H{f(right)} A{r},{r} 0 1 0 {f(ex)},{f(ey)}")
            x = right + 31
        elif letter == "a":
            paths.append(f"{bowl(x)} M{f(right)},{f(up)} V{f(down)}")
            x = right + 34
        elif letter == "s":
            q = r / 2
            paths.append(
                f"M{f(x + 52)},{f(y - r)} H{f(x + q)} a{q},{q} 0 0 0 0,{r} h14 "
                f"a{q},{q} 0 0 1 0,{r} H{f(x - 4)}"
            )
            x += 53.5 + 33
        elif letter == "y":
            paths.append(f"M{f(x)},{f(up)} V{f(y)} a{r},{r} 0 0 0 {2 * r:g},0 {tail(right)}")
            x = right + 38
        elif letter == "r":
            paths.append(
                f"M{f(x)},{f(up)} V{f(down)} M{f(x)},{f(y - 3.16)} a36.34,36.34 0 0 1 36.34,-36.34 h5"
            )
            x += 41.5 + 20
        elif letter == "g":
            paths.append(f"{bowl(x)} {tail(right)}")
            x = right
    svg = f'<path d="{" ".join(paths)}" fill="none" stroke="{t["ink"]}" stroke-width="{w}"/>'
    return svg, x + w / 2


def logo():
    t = THEMES["dark"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" role="img" aria-label="EasyRAG logo">
  <title>EasyRAG</title>
  <!-- Generated by scripts/make_logo.py -->
  <rect width="256" height="256" rx="56" fill="{t["bg"]}"/>
  {mark(128, 128, 98, t)}
</svg>
"""


def banner(name):
    t = THEMES[name]
    left = 424
    word, right = wordmark(left, 137, t)
    sans = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 360" width="1280" height="360" role="img" aria-label="EasyRAG: modular retrieval-augmented generation in Python">
  <title>EasyRAG</title>
  <!-- Generated by scripts/make_logo.py. textLength holds the layout whatever font the viewer has. -->
  <rect width="1280" height="360" rx="24" fill="{t["bg"]}"/>
  {mark(258, 180, 116, t)}
  {word}
  <text x="{f(left)}" y="280" textLength="{f(right - left)}" font-family="{sans}" font-size="31" font-weight="500" fill="{t["muted"]}">modular retrieval-augmented generation in Python</text>
</svg>
"""


def find_browser():
    names = ["google-chrome", "chromium", "chromium-browser", "chrome", "msedge"]
    paths = [
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    found = [os.environ.get("CHROME"), *map(shutil.which, names)]
    return next((p for p in [*found, *paths] if p and Path(p).exists()), None)


def write_png(browser, svg, width, height):
    """Screenshot svg at twice width x height, keeping what it leaves transparent."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            f'<body style="margin:0;overflow:hidden"><img src="{svg.resolve().as_uri()}" '
            f'width="{width}" height="{height}" style="display:block">',
            encoding="utf-8",
        )
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--hide-scrollbars",
                "--allow-file-access-from-files",
                "--default-background-color=00000000",
                "--force-device-scale-factor=2",
                f"--user-data-dir={Path(tmp) / 'profile'}",
                f"--window-size={width},{height}",
                f"--screenshot={svg.with_suffix('.png').resolve()}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )


browser = find_browser()
for name, svg, size in (
    ("logo", logo(), (512, 512)),
    ("banner-light", banner("light"), (1280, 360)),
    ("banner-dark", banner("dark"), (1280, 360)),
):
    path = OUT / f"{name}.svg"
    path.write_text(svg, encoding="utf-8")
    if browser:
        write_png(browser, path, *size)
print("ok" if browser else "wrote the SVGs only: no Chrome, Chromium or Edge found for the PNGs")
