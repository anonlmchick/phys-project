import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
with (root / "invariants.csv").open() as stream:
    rows = list(csv.DictReader(stream))
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1300 960" width="1300" height="960" font-family="Segoe UI,DejaVu Sans,sans-serif"><rect width="1300" height="960" fill="#f7f9fc"/>'
]


def text(x, y, val, size=18, col="#172842", bold=400, anchor="start"):
    out.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{bold}">{val}</text>'
    )


def line(x1, y1, x2, y2, c="#d6e0ea", width=1, dash="none"):
    out.append(
        f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{c}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


def x(t):
    return 112 + 1110 * t / 10800


text(60, 57, "Земля и Тейя   /   Баланс системы", 36, bold=700)
text(
    61,
    95,
    "22 000 частиц   ·   3 часа от старта   ·   91 состояние   ·   шаг наблюдений 120 с",
    20,
    "#516379",
)
ct = x(3367.7652)
text(ct, 135, "Касание ≈ 56 мин", 16, "#94601f", 600, "middle")
charts = [
    (
        "signed_dE_over_absE0",
        100.0,
        0.012,
        "Дрейф полной энергии",
        "ΔE / |E₀|, %",
        "#136d9e",
        "+0,01159%",
    ),
    (
        "dP_over_punit",
        1e17,
        3.0,
        "Изменение импульса",
        "|Δp| / √(2MK₀), ×10⁻¹⁷",
        "#008273",
        "2,75 × 10⁻¹⁷",
    ),
    (
        "dL_over_normL0",
        1e16,
        1.8,
        "Изменение момента импульса",
        "|ΔL| / |L₀|, ×10⁻¹⁶",
        "#7150ac",
        "1,58 × 10⁻¹⁶",
    ),
]
for j, (key, fac, bound, name, units, colour, maximum) in enumerate(charts):
    y0 = 198 + 235 * j
    text(60, y0 - 30, name, 22, bold=700)
    text(640, y0 - 30, units, 17, "#516379")
    text(1222, y0 - 30, "Максимум  " + maximum, 18, colour, 600, "end")
    for i in range(7):
        xx = x(i * 1800)
        line(xx, y0, xx, y0 + 145)
        if j == 2:
            text(xx, y0 + 175, str(i * 30), 16, "#516379", 400, "middle")
    for part in (0, 0.5, 1):
        yy = y0 + 145 * (1 - part)
        line(112, yy, 1222, yy)
        text(
            96,
            yy + 6,
            format(part * bound, ".4g").replace(".", ","),
            16,
            "#516379",
            400,
            "end",
        )
    line(ct, y0, ct, y0 + 145, "#be822f", 1.8, "5,4")
    pts = [(x(float(row["t_s"])), y0 + 145 * (1 - float(row[key]) * fac / bound)) for row in rows]
    points = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts)
    out.append(
        f'<polygon points="112,{y0+145} {points} 1222,{y0+145}" fill="{colour}" opacity=".08"/>'
    )
    out.append(
        f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="3" stroke-linejoin="round"/>'
    )
    px, py = min(pts, key=lambda a: a[1])
    out.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="5" fill="{colour}"/>')
text(670, 877, "Модельное время, мин", 18, "#334965", 600, "middle")
text(
    60,
    926,
    "Шкалы различаются. Начальный импульс близок к нулю, поэтому использован масштаб √(2MK₀).",
    17,
    "#516379",
)
out.append("</svg>")
(root / "balance.svg").write_text("".join(out), encoding="utf8")
