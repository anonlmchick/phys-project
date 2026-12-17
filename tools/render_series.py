import sys, math, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from pathlib import Path
from impact_frames import frames

out = Path(sys.argv[1])
W, H = 1920, 1080


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


small, mono, title, large, label = [
    font(s, b) for s, b in [(23, 0), (25, 1), (40, 1), (51, 1), (26, 0)]
]
bg = (6, 13, 26)
blue = (62, 195, 255)
orange = (255, 146, 64)
white = (230, 241, 248)
gray = (155, 181, 201)


def smooth(t):
    t = max(0, min(t, 1))
    return t * t * (3 - 2 * t)


def clock(t):
    t = int(round(t))
    return f"{t//3600:02}:{t//60%60:02}:{t%60:02}"


def project(t, x, a, h):
    incoming = smooth(t / 3580)
    release = smooth((t - 3700) / 4600)
    cx = (1 - incoming) * 10e6 - 15e6 * smooth((t - 4500) / 6800)
    cy = (1 - release) * incoming * 1e6 - 3.5e6 * smooth((t - 6100) / 4600)
    span = (1 - incoming) * 48e6 + incoming * 42e6 + smooth((t - 4500) / 6800) * 35e6
    scale = W / span
    px = (x[:, 0] - cx) * scale + W / 2
    py = H / 2 + 3 - (x[:, 1] - cy) * scale

    w0, h0 = W // 2, H // 2
    px = px / 2
    py = py / 2
    ix = np.floor(px).astype(int)
    iy = np.floor(py).astype(int)
    layer = []
    sigma = np.minimum(36.0, np.maximum(1.4, h * scale * 0.19))
    index = np.clip(np.rint(np.log2(sigma / 3)), 0, 3).astype(int)
    for body in (0, 1):
        grid = np.zeros((h0, w0), np.float32)
        for j in range(4):
            sel = (
                (a["body"] == body)
                & (index == j)
                & (ix >= 0)
                & (ix < w0 - 1)
                & (iy >= 0)
                & (iy < h0 - 1)
            )
            if not sel.any():
                continue
            xs = ix[sel]
            ys = iy[sel]
            wx = px[sel] - xs
            wy = py[sel] - ys
            weight = (a["mass"][sel] / 3.0e20) * ((W / 42.0e6) / scale) ** 2
            v = np.zeros_like(grid)
            for di, sw in ((0, 1 - wx), (1, wx)):
                for dj, tw in ((0, 1 - wy), (1, wy)):
                    np.add.at(v, (ys + dj, xs + di), weight * sw * tw)
            grid += gaussian_filter(v, 3 * (2**j), mode="constant", truncate=3.0)
        layer.append(grid)
    mass = layer[0] + layer[1]
    glow = gaussian_filter(mass, 15, mode="constant")
    ratio = layer[1] / np.maximum(mass, 1e-15)
    tone = 1 - np.exp(-4.8 * mass**0.62)
    blend = ratio[:, :, None]
    color = np.array(blue, np.float32) * (1 - blend) + np.array(orange, np.float32) * blend
    col = (
        np.array(bg)
        + tone[:, :, None] * color * 0.94
        + np.minimum(1, 1.9 * glow)[:, :, None] * np.array([12, 19, 26])
        + np.minimum(1, mass * 5)[:, :, None] * np.array([80, 40, 30])
    )
    im = Image.fromarray(np.uint8(np.clip(col, 0, 255))).resize((W, H), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)

    def txt(p, st, ft=small, fill=gray, anchor="lt"):
        draw.text(p, st, font=ft, fill=fill, anchor=anchor, stroke_width=1, stroke_fill=bg)

    txt((65, 54), "Земля и Тейя", title, white)
    txt((66, 113), "Плоскость орбиты   /   22 000 частиц   /   SPH", small)
    txt((1852, 48), clock(t), large, white, "rt")
    txt((1850, 116), "от начала сближения", small, gray, "rt")
    for xx, name, c in [(70, "Земля", blue), (244, "Тейя", orange)]:
        draw.ellipse([xx, 891, xx + 20, 911], fill=c)
        txt((xx + 34, 887), name, mono, white)
    txt((70, 931), "Цвет по происхождению вещества")
    size = 5000000 * scale
    draw.line((1850 - size, 925, 1850, 925), fill=white, width=3)
    for x0 in [1850 - size, 1850]:
        draw.line((x0, 918, x0, 932), fill=white, width=3)
    txt((1850 - size / 2, 885), "5 000 км", small, white, "mt")

    def pos(s):
        return 70 + (W - 140) * s / 10800

    draw.line((70, 985, 1850, 985), fill=(53, 77, 102), width=5)
    draw.line((70, 985, pos(t), 985), fill=blue, width=5)
    for ts in [0, 3600, 7200, 10800]:
        p = pos(ts)
        draw.line((p, 977, p, 993), fill=gray, width=2)
        txt(
            (p, 1004),
            f"{ts//3600} ч",
            small,
            gray,
            "lt" if not ts else "rt" if ts == 10800 else "mt",
        )
    p = pos(t)
    draw.ellipse((p - 7, 978, p + 7, 992), fill=white)
    return im


def draw_index(index):
    i = min(index // 6, len(records) - 2)
    _, t, a = records[i + 1]
    b = records[i][2]
    s = (index - 6 * i) / 6
    u = 1 - s
    x = (
        u * u * (1 + 2 * s) * b["x"]
        + s * s * (1 + 2 * u) * a["x"]
        + 120 * s * u * (u * b["v"] - s * a["v"])
    )
    ts = index * 20
    im = project(ts, x, b, u * b["h"] + s * a["h"])
    if ts in [0, 3360, 3720, 4200, 4800, 6000, 7200, 9000, 10800]:
        im.save(out / f"snapshot-{ts}.png")
    return im.tobytes()


def make():
    import multiprocessing as mp

    global records
    records = list(frames(out))
    if len(records) != 91 or any(t != i * 120 for i, (_, t, _) in enumerate(records)):
        raise ValueError("Expected 91 uniformly timed states")

    with mp.get_context("fork").Pool(4) as pool:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "Earth-Theia-3h.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            for first in range(0, 541, 12):
                for data in pool.imap(draw_index, range(first, min(541, first + 12))):
                    proc.stdin.write(data)
                if first % 60 == 0:
                    print(first, flush=True)
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("encoding failed")


if __name__ == "__main__":
    make()
