import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from classify_impact import R, MOON

folder = Path(sys.argv[1])
out = Path(sys.argv[2])
S = 2
W, H = 1800, 1140
im = Image.new("RGB", (W * S, H * S), "#ffffff")
draw = ImageDraw.Draw(im)
ink = "#132d41"
muted = "#476172"
grid = "#dbe5e8"
blue = "#006391"
rust = "#ae5316"
palette = {
    "planet": "#7f95a6",
    "return": "#9070b6",
    "disk": "#008378",
    "escape": "#d34b1c",
}
fonts = Path(os.getenv("T5_FONTS", "/usr/share/fonts/TTF"))


def text(x, y, msg, size=22, color=ink, bold=False, anchor="lm"):
    font = ImageFont.truetype(
        str(fonts / ("DejaVuSans" + ("-Bold" if bold else "") + ".ttf")), size * S
    )
    draw.text((x * S, y * S), str(msg), anchor=anchor, font=font, fill=color)


def line(x0, y0, x1, y1, color=grid, w=1):
    draw.line((x0 * S, y0 * S, x1 * S, y1 * S), color, w * S)


def dot(x, y, r, c):
    draw.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=c)


def dec(z, n=2):
    return f"{z:.{n}f}".replace(".", ",")


def rows(f):
    with open(f) as stream:
        return list(csv.DictReader(stream))


series = [rows(folder / name / "masses.csv") for name in ("low", "high")]
summary = json.loads((folder / "high" / "summary.json").read_text())
text(62, 64, "Столкновение Земли и Тейи", 47, bold=True)
text(64, 126, "Орбитальная классификация по отношению к главному остатку", 26, muted)
text(1735, 64, "T5    /    45°    /    0,1 M⊕", 26, muted, True, "rm")
text(1735, 126, "Время от номинального контакта", 24, muted, False, "rm")
line(62, 168, 1736, 168, ink, 2)


def projection(key, x0, title):
    data = rows(folder / "high" / (key + "-particles.csv"))
    row = summary["snapshots"][key]
    y0 = 295
    size = 470
    rad = 6
    scale = size / (2 * rad)
    text(x0, 229, title, 28, ink, True)
    for i in range(-4, 5, 2):
        p = size / 2 + scale * i
        line(x0 + p, y0, x0 + p, y0 + size)
        line(x0, y0 + p, x0 + size, y0 + p)
        text(x0 + p, y0 + size + 26, i, 18, muted, anchor="mm")
        text(x0 - 11, y0 + p, -i, 18, muted, anchor="rm")
    for i in [0, size]:
        line(x0 + i, y0, x0 + i, y0 + size, "#a4b7c1")
        line(x0, y0 + i, x0 + size, y0 + i, "#a4b7c1")
    text(x0 - 8, y0 - 19, "y / R⊕", 17, muted, anchor="lm")
    text(x0 + size, y0 + size + 54, "x / R⊕", 17, muted, anchor="rm")
    outside = 0
    for p in sorted(data, key=lambda p: list(palette).index(p["class"])):
        u = (float(p["x_m"]) - row["main_x_m"]) / R
        v = (float(p["y_m"]) - row["main_y_m"]) / R
        if max(abs(u), abs(v)) > rad:
            outside += 1
            continue
        x = x0 + size / 2 + u * scale
        y = y0 + size / 2 - v * scale
        c = p["class"]
        dot(
            x,
            y,
            {"planet": 0.72, "return": 1.5, "disk": 2.45, "escape": 3.1}[c],
            palette[c],
        )
    cx = x0 + size / 2
    cy = y0 + size / 2
    draw.ellipse(
        tuple(z * S for z in (cx - scale, cy - scale, cx + scale, cy + scale)),
        outline=ink,
        width=S,
    )
    text(
        x0,
        y0 + size + 95,
        f"За границами поля  {outside} из {len(data):,}".replace(",", " "),
        20,
        muted,
    )
    for j, (k, label) in enumerate([("disk", "Диск"), ("escape", "Выброс")]):
        y = y0 + size + 143 + 46 * j
        dot(x0 + 6, y, 6, palette[k])
        text(x0 + 24, y, label, 23, ink)
        text(x0 + size - 170, y, f"N = {row[k+'_n']}", 23, muted, anchor="rm")
        text(
            x0 + size,
            y,
            dec(row[k + "_kg"] / MOON, 3) + " M☾",
            24,
            palette[k],
            True,
            "rm",
        )


projection("contact-3h", 90, "Через 3 часа")
projection("contact-12h", 635, "Через 12 часов")


def plot(field, y0, label):
    x0, width, height = 1220, 507, 233
    text(x0 - 46, y0 - 57, label, 26, ink, True)
    maximum = max(float(r[field]) / MOON for rows_ in series for r in rows_)
    step = (1.0 if maximum > 2 else 0.2) if maximum > 0.6 else 0.15
    maximum = step * math.ceil(maximum / step)
    for i in range(round(maximum / step) + 1):
        y = y0 + height * (1 - i * step / maximum)
        line(x0, y, x0 + width, y)
        text(x0 - 12, y, dec(i * step, 0 if step == 1 else 2), 18, muted, anchor="rm")
    for i in range(0, 13, 2):
        x = x0 + width * i / 12
        line(x, y0, x, y0 + height)
        text(x, y0 + height + 25, str(i), 18, muted, anchor="mm")
    for j, rows_ in enumerate(series):
        xs = np.array([float(r["after_contact_s"]) / 3600 for r in rows_])
        ys = np.array([float(r[field]) / MOON for r in rows_])
        bounded = (xs <= 12) & (xs >= 0)
        path = [
            ((x0 + width * u / 12) * S, (y0 + height * (1 - v / maximum)) * S)
            for u, v in zip(xs[bounded], ys[bounded])
        ]
        c = [rust, blue][j]
        draw.line(path, c, width=S * (2 if j == 0 else 3), joint="curve")
        px, py = path[-1]
        dot(px / S, py / S, 4, c)
    text(x0 + width, y0 + height + 55, "t, ч", 18, muted, anchor="rm")


plot("disk_kg", 295, "Масса диска, M☾")
plot("escape_kg", 694, "Масса выброса, M☾")
for j, (label, c) in enumerate([("11 000", rust), ("22 000", blue)]):
    x = 1240 + 230 * j
    line(x, 1011, x + 38, 1011, c, 4)
    text(x + 51, 1011, label, 22, ink)
for j, (key, label) in enumerate(
    [
        ("planet", "Внутри R⊕"),
        ("return", "Возврат"),
        ("disk", "Диск"),
        ("escape", "Выброс"),
    ]
):
    x = 91 + 242 * j
    dot(x, 1011, 7, palette[key])
    text(x + 20, 1011, label, 22)
line(62, 1052, 1736, 1052)
text(
    64,
    1094,
    "Проекция на плоскость орбиты, 22 000 частиц. Массы учитывают всё вещество, включая частицы за границами поля.",
    21,
    muted,
)
im.resize((W, H), Image.Resampling.LANCZOS).save(out)
