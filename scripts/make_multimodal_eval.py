"""Draw the figures of the multimodal evaluation set (examples/eval-multimodal/).

Each figure holds facts that appear nowhere in the documents' text, so a question about it can
only be answered by a model that looks at the image (`multimodal.describe` while indexing, or
`multimodal.answer_images` while answering). The same facts are written to `figures.json`,
which `tests/unit/test_eval_set.py` checks the image questions against. The figures go to
`figures/`, outside `docs/`, so they are indexed only as images linked from their documents.

    uv run --with pillow python scripts/make_multimodal_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "examples" / "eval-multimodal"
FIGURES = ROOT / "figures"

WHITE, INK, GREY = (255, 255, 255), (33, 37, 41), (160, 166, 173)
BAR, ACCENT = (52, 101, 164), (204, 87, 41)

# The facts each figure shows: written into figures.json for the tests.
QUARTERLY_ORDERS = {"Q1": 142, "Q2": 188, "Q3": 231, "Q4": 175}
CONNECTOR_PINS = {
    1: "GND",
    2: "12 V",
    3: "RS-485 A",
    4: "RS-485 B",
    5: "USB D+",
    6: "USB D-",
}
BATTERY_CHARGE = [96, 91, 85, 80, 74, 69, 63, 58, 51, 44, 38, 47, 62, 79]  # % per day, 1..14
PIPELINE_STAGES = ["Ingest", "Despike", "Calibrate", "Flag", "Publish"]
RETURNS_BY_REGION = {"Europe": 46, "Americas": 31, "Asia-Pacific": 23}


def _font(size: int) -> Any:
    for name in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: int) -> None:
    draw.text(xy, text, fill=INK, font=_font(size), anchor="mm")


def _bar_chart(
    path: Path, title: str, labels: list[str], values: list[int], unit: str = ""
) -> None:
    width, height, left, bottom, top = 900, 520, 90, 450, 90
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    _centered(draw, (width / 2, 40), title, 28)
    peak = max(values) * 1.15
    slot = (width - left - 40) / len(values)
    draw.line([(left, top - 20), (left, bottom), (width - 30, bottom)], fill=GREY, width=2)
    lowest = values.index(min(values))
    for i, (label, value) in enumerate(zip(labels, values, strict=True)):
        x0 = left + i * slot + slot * 0.18
        x1 = left + (i + 1) * slot - slot * 0.18
        y = bottom - (bottom - top) * value / peak
        draw.rectangle([x0, y, x1, bottom], fill=ACCENT if i == lowest else BAR)
        _centered(draw, ((x0 + x1) / 2, y - 16), f"{value}{unit}", 20 if slot > 80 else 15)
        _centered(draw, ((x0 + x1) / 2, bottom + 24), label, 20 if slot > 80 else 15)
    image.save(path, optimize=True)


def quarterly_orders() -> None:
    _bar_chart(
        FIGURES / "quarterly-orders.png",
        "Instrument orders per quarter, 2025",
        list(QUARTERLY_ORDERS),
        list(QUARTERLY_ORDERS.values()),
    )


def battery_charge() -> None:
    _bar_chart(
        FIGURES / "nimbus-battery.png",
        "Battery state of charge (%), days 1-14",
        [f"D{d}" for d in range(1, len(BATTERY_CHARGE) + 1)],
        BATTERY_CHARGE,
    )


def connector_pins() -> None:
    width, height = 900, 560
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    _centered(draw, (width / 2, 40), "Connector, face view", 28)
    cx, cy, radius = 300, 300, 170
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=INK, width=4)
    positions = [(-80, -80), (80, -80), (-110, 20), (110, 20), (-50, 110), (50, 110)]
    for (pin, signal), (dx, dy) in zip(CONNECTOR_PINS.items(), positions, strict=True):
        x, y = cx + dx, cy + dy
        draw.ellipse([x - 26, y - 26, x + 26, y + 26], fill=BAR)
        draw.text((x, y), str(pin), fill=WHITE, font=_font(26), anchor="mm")
        draw.text((560, 140 + (pin - 1) * 55), f"{pin}  {signal}", fill=INK, font=_font(26))
    image.save(FIGURES / "skua-connector.png", optimize=True)


def processing_pipeline() -> None:
    width, height = 1000, 260
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    box_width, gap, y0, y1 = 150, 45, 100, 180
    x = (width - len(PIPELINE_STAGES) * box_width - (len(PIPELINE_STAGES) - 1) * gap) / 2
    for i, stage in enumerate(PIPELINE_STAGES):
        draw.rounded_rectangle([x, y0, x + box_width, y1], radius=14, outline=BAR, width=4)
        _centered(draw, (x + box_width / 2, (y0 + y1) / 2), stage, 24)
        if i < len(PIPELINE_STAGES) - 1:
            ax, ay = x + box_width + 6, (y0 + y1) / 2
            draw.line([(ax, ay), (ax + gap - 14, ay)], fill=INK, width=4)
            tip = ax + gap - 2
            draw.polygon([(tip - 10, ay - 9), (tip - 10, ay + 9), (tip, ay)], fill=INK)
        x += box_width + gap
    image.save(FIGURES / "processing-pipeline.png", optimize=True)


def returns_by_region() -> None:
    width, height = 900, 520
    image = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    colours = [BAR, ACCENT, (90, 160, 90)]
    box, start = [120, 110, 480, 470], -90.0
    for share, colour in zip(RETURNS_BY_REGION.values(), colours, strict=True):
        end = start + 360 * share / 100
        draw.pieslice(box, start, end, fill=colour, outline=WHITE, width=3)
        start = end
    for i, ((region, share), colour) in enumerate(
        zip(RETURNS_BY_REGION.items(), colours, strict=True)
    ):
        y = 200 + i * 60
        draw.rectangle([540, y, 570, y + 30], fill=colour)
        draw.text((585, y + 15), f"{region}  {share}%", fill=INK, font=_font(26), anchor="lm")
    image.save(FIGURES / "returns-by-region.png", optimize=True)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    quarterly_orders()
    connector_pins()
    battery_charge()
    processing_pipeline()
    returns_by_region()
    facts = {
        "figures/quarterly-orders.png": {
            "orders": QUARTERLY_ORDERS,
            "text": [f"{q} {n}" for q, n in QUARTERLY_ORDERS.items()],
        },
        "figures/skua-connector.png": {
            "pins": {str(k): v for k, v in CONNECTOR_PINS.items()},
            "text": [f"pin {k} {v}" for k, v in CONNECTOR_PINS.items()] + ["pins 3 and 4"],
        },
        "figures/nimbus-battery.png": {
            "charge_percent": BATTERY_CHARGE,
            "text": [f"day {d} {c}%" for d, c in enumerate(BATTERY_CHARGE, start=1)],
        },
        "figures/processing-pipeline.png": {
            "stages": PIPELINE_STAGES,
            "text": [" then ".join(PIPELINE_STAGES)],
        },
        "figures/returns-by-region.png": {
            "share_percent": RETURNS_BY_REGION,
            "text": [f"{r} {s}%" for r, s in RETURNS_BY_REGION.items()],
        },
    }
    (ROOT / "figures.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(facts)} figures to {FIGURES}")


if __name__ == "__main__":
    main()
