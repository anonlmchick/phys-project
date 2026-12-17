import argparse
from PIL import Image, ImageDraw, ImageFont
from texture import EARTH_PNG
import os
import tempfile
from pathlib import Path

import csv
import io
import json
import math
import random
import subprocess


def archive_samples(cli, run):
    proc = subprocess.run(
        [cli, "inspect", run, "--json"], check=True, capture_output=True, text=True
    )
    manifest = json.loads(proc.stdout)
    frames = manifest["frames"]

    result = []
    n = len(frames)
    if n == 0:
        raise ValueError("empty archive")

    count = min(60, n)
    if count == 1:
        indices = [0]
    else:
        indices = [round(i * (n - 1) / (count - 1)) for i in range(count)]
        seen = set()
        uniq = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                uniq.append(idx)
        indices = uniq

    for index in indices:
        rp = subprocess.run(
            [cli, "replay", run, "--frame", str(index), "--attributes"],
            check=True,
            capture_output=True,
            text=True,
        )
        text = rp.stdout

        reader = csv.DictReader(io.StringIO(text))
        points = []
        for row in reader:
            active = row.get("active")
            if not isinstance(active, str) or active.strip().lower() != "true":
                continue
            try:
                x = float(row["x_m"])
                y = float(row["y_m"])
                z = float(row["z_m"])
                mass = float(row["mass_kg"])
                t = float(row["time_s"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("invalid numeric field in replay output")
            if not (
                math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(z)
                and math.isfinite(mass)
                and math.isfinite(t)
            ):
                raise ValueError("non-finite value in replay output")
            body = int(row["body"])
            points.append((x, y, z, body, mass))

        if not points:
            raise ValueError("no active samples in frame")

        result.append((index, t, points))

    return manifest, result


def build_draw(manifest, samples, width, height, style, planet):
    FONT = ImageFont.truetype("DejaVuSans.ttf", 26)
    SMALL = ImageFont.truetype("DejaVuSans.ttf", 19)
    TINY = ImageFont.truetype("DejaVuSans.ttf", 15)
    rng = random.Random(manifest.get("run_id", "seed") if isinstance(manifest, dict) else "seed")
    stars = [
        (rng.uniform(0, width), rng.uniform(0, height), rng.uniform(0.3, 1.2)) for _ in range(220)
    ]
    contact_time = manifest.get("contact_time") if isinstance(manifest, dict) else None
    run_id = manifest.get("run_id", "run") if isinstance(manifest, dict) else "run"
    body_names = ["Earth", planet.title()]
    cache = {}
    earth_texture = Image.open(io.BytesIO(EARTH_PNG)).convert("RGB")

    def body_color(b):
        if b == 0:
            return (90, 150, 240)
        if b == 1:
            return (240, 160, 70)
        return (200, 200, 200)

    def render_sphere(b, R, lit):
        key = (b, int(R))
        if key in cache:
            return cache[key]
        R = max(2, int(R))
        S = 2 * R + 2
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        px = img.load()
        cx = cy = S / 2.0
        if b == 0:
            base = (60, 110, 200)
            cloud = (235, 240, 245)
        else:
            base = (150, 90, 70)
            cloud = (200, 170, 150)
        for y in range(S):
            for x in range(S):
                dx = (x - cx) / R
                dy = (y - cy) / R
                d2 = dx * dx + dy * dy
                if d2 > 1:
                    continue
                nz = math.sqrt(max(0, 1 - d2))
                n = (dx, dy, nz)
                l = (lit[0], lit[1], lit[2])
                ln = math.sqrt(l[0] ** 2 + l[1] ** 2 + l[2] ** 2) or 1
                l = (l[0] / ln, l[1] / ln, l[2] / ln)
                lam = max(0, n[0] * l[0] + n[1] * l[1] + n[2] * l[2])
                term = min(1.0, lam * 1.6)

                tx = math.sin(8 * dx + 3 * dy + b) * math.cos(6 * dy - 2 * dx)
                if b == 0:
                    tex = (base[0] + tx * 15, base[1] + tx * 25, base[2] + tx * 10)
                    if abs(math.sin(5 * dy + tx)) > 0.85:
                        tex = cloud
                else:
                    normal_x, normal_y, normal_z = dx, dy, nz
                    _m1 = math.sin(7.1 * normal_x + 3.3 * normal_y + 1.7 * nz) * math.cos(
                        5.2 * normal_y - 2.1 * nz + 0.9 * normal_x
                    )
                    _m2 = math.sin(11.3 * nz + 4.7 * normal_x) * math.cos(9.2 * normal_y + 1.1)
                    _m3 = math.sin(3.7 * normal_x - 8.3 * normal_y + 6.1 * nz) * math.sin(
                        6.5 * normal_y + 2.9
                    )
                    _mot = _m1 * 0.5 + _m2 * 0.35 + _m3 * 0.25
                    _cr = 0.0
                    for _cx, _cy, _cz, _r in (
                        (-0.4, 0.3, 0.86, 0.32),
                        (0.5, -0.2, 0.84, 0.26),
                        (0.1, 0.6, 0.79, 0.22),
                    ):
                        _dd = (normal_x - _cx) ** 2 + (normal_y - _cy) ** 2 + (normal_z - _cz) ** 2
                        _cr += 1.0 if _dd < _r * _r else 0.0
                    _shade = _mot - 0.35 * _cr
                    _pname = planet.lower() if isinstance(planet, str) else ""
                    if "mars" in _pname:
                        _br, _bg, _bb = 168, 92, 62
                    elif "venus" in _pname:
                        _br, _bg, _bb = 214, 196, 148
                    else:
                        _br, _bg, _bb = 148, 148, 156
                    tex = (
                        max(0, min(255, int(_br + 28 * _shade))),
                        max(0, min(255, int(_bg + 24 * _shade))),
                        max(0, min(255, int(_bb + 22 * _shade))),
                    )
                if b == 0:
                    lon = math.atan2(dx, nz) + math.radians(20)
                    lat = math.asin(-dy)
                    tw, th = earth_texture.size
                    tx = int(((lon / (2 * math.pi) + 0.5) % 1) * tw)
                    ty = int(min(max((0.5 - lat / math.pi) * th, 0), th - 1))
                    tex = earth_texture.getpixel((tx, ty))
                shade = 0.05 + 0.95 * term
                r = int(tex[0] * shade)
                g = int(tex[1] * shade)
                bl = int(tex[2] * shade)

                if lam < 0.05:
                    r, g, bl = r // 4, g // 4, bl // 4
                px[x, y] = (min(255, r), min(255, g), min(255, bl), 255)
        cache[key] = img
        return img

    xs_min = ys_min = float("inf")
    xs_max = ys_max = float("-inf")
    all_pts = []
    for sample in samples:
        idx, t, pts = sample
        for p in pts:
            x, y, z, body, mass = p
            if x < xs_min:
                xs_min = x
            if x > xs_max:
                xs_max = x
            if y < ys_min:
                ys_min = y
            if y > ys_max:
                ys_max = y
            all_pts.append((x, y))
    xmid = 0.5 * (xs_min + xs_max)
    ymid = 0.5 * (ys_min + ys_max)
    mid = (xmid, ymid, 0)
    scene_half = 0.0
    for x, y in all_pts:
        dh = math.hypot(x - mid[0], y - mid[1])
        if dh > scene_half:
            scene_half = dh
    denom = min(width, height) / 2 - 65
    m_per_px = scene_half * 1.06 / denom if denom > 0 else 1.0
    if not (m_per_px > 0):
        m_per_px = 1.0

    def draw(sample):
        idx, t, pts = sample
        img = Image.new("RGB", (width, height), (6, 8, 14))
        d = ImageDraw.Draw(img)
        for sx, sy, sb in stars:
            v = int(40 + 60 * sb)
            d.point((sx, sy), fill=(v, v, v))
        groups = {}
        for p in pts:
            groups.setdefault(p[3], []).append(p)
        centers = {}
        radii = {}
        for b, gp in groups.items():
            if not gp:
                continue
            tm = sum(g[4] for g in gp) or 1
            cx = sum(g[0] * g[4] for g in gp) / tm
            cy = sum(g[1] * g[4] for g in gp) / tm
            cz = sum(g[2] * g[4] for g in gp) / tm
            centers[b] = (cx, cy, cz)
            xs = [g[0] for g in gp]
            ys = [g[1] for g in gp]
            zs = [g[2] for g in gp]
            ext = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) / 2.0
            radii[b] = max(500.0, ext)
        if not centers:
            d.text((20, 20), "no data", fill=(255, 255, 255), font=FONT)
            return img
        roll = 0.26 + (idx / max(samples[-1][0], 1)) * 0.16
        cosr, sinr = math.cos(roll), math.sin(roll)
        cx_px, cy_px = width / 2, height / 2

        def proj(p):
            x, y, z = p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]
            xr = x * cosr - y * sinr
            yr = x * sinr + y * cosr
            depth = z
            return (cx_px + xr / m_per_px, cy_px - yr / m_per_px, depth)

        items = []
        for b, gp in groups.items():
            px, py, pz = proj(centers[b])
            items.append((pz, "spheres", b, (px, py)))

        for p in pts:
            xr, yr, pz = proj(p)
            items.append((pz, "pt", (p[0], p[1], p[2], p[3]), (xr, yr)))
        items.sort(key=lambda it: it[0])
        overlap = False
        if 0 in centers and 1 in centers:
            d3 = math.dist(centers[0], centers[1])
            overlap = d3 < (radii.get(0, 0) + radii.get(1, 0))
        contact_reached = contact_time is not None and t >= contact_time
        use_spheres = style == "surface" and (not overlap) and (not contact_reached)

        for it in items if not use_spheres else ():
            if it[1] != "pt":
                continue
            _, _, pd, (xr, yr) = it
            col = body_color(pd[3])
            r = max(0.8, width / 1140)
            d.ellipse((xr - r, yr - r, xr + r, yr + r), fill=col)
        if use_spheres:
            for it in items:
                if it[1] != "spheres":
                    continue
                _, _, b, (px, py) = it
                R = radii.get(b, 500.0) / m_per_px
                if width / 2 - 40 < R:
                    R = min(R, min(width, height) / 2 - 40)

                ang = math.atan2(centers[b][1] - mid[1], centers[b][0] - mid[0])
                lit = (math.cos(ang) * 0.7 + 0.3, math.sin(ang) * 0.7 + 0.3, 0.6)
                sph = render_sphere(b, R, lit)
                R2 = sph.width / 2
                img.paste(sph, (int(px - R2), int(py - R2)), sph if sph.mode == "RGBA" else None)

        target_px = width * 0.13
        _raw_km = target_px * m_per_px / 1000.0
        mag = 10 ** math.floor(math.log10(_raw_km)) if _raw_km > 0 else 1.0
        _n = _raw_km / mag
        scale_km = (1 if _n < 1.5 else 2 if _n < 3.5 else 5) * mag
        bar_px = scale_km * 1000.0 / m_per_px
        bx, by = 40, height - 60
        d.rectangle([bx, by, bx + bar_px, by + 4], fill=(230, 230, 230))
        d.text((bx, by - 18), f"{scale_km:g} km", fill=(230, 230, 230), font=SMALL)
        d.text((20, 20), f"run: {run_id}", fill=(220, 220, 220), font=FONT)
        d.text(
            (20, 46),
            f"index {idx}  t = {t:.3f} s   archived time • sampled playback",
            fill=(200, 200, 200),
            font=SMALL,
        )
        if contact_time is not None:
            d.text(
                (20, 68), f"contact_time = {contact_time:.3f} s", fill=(200, 200, 200), font=SMALL
            )
        else:
            d.text((20, 68), "contact_time unavailable (null)", fill=(200, 160, 160), font=SMALL)
        if 0 in centers and 1 in centers:
            dd = math.dist(centers[0], centers[1])
            rs = radii.get(0, 0) + radii.get(1, 0)
            if contact_reached or dd < rs:
                d.text(
                    (20, 90),
                    "Nominal contact reached (centre separation criterion)",
                    fill=(255, 120, 120),
                    font=SMALL,
                )
            else:
                d.text(
                    (20, 90),
                    "before geometric contact (center distance > summed radii)",
                    fill=(180, 220, 180),
                    font=SMALL,
                )
        if style == "surface" and not use_spheres:
            d.text(
                (20, 112),
                "surface depiction disabled — particle view (past contact)",
                fill=(220, 200, 120),
                font=SMALL,
            )
        elif use_spheres:
            d.text(
                (20, 112),
                "Illustrated surfaces · Earth texture: NASA/GSFC SVS",
                fill=(220, 200, 120),
                font=SMALL,
            )

        lx, ly = width - 220, 20
        d.rectangle([lx, ly, lx + 200, ly + 70], outline=(80, 80, 80), fill=(15, 18, 26))
        d.ellipse([lx + 10, ly + 10, lx + 22, ly + 22], fill=body_color(0))
        d.text(
            (lx + 30, ly + 8),
            body_names[0] if len(body_names) > 0 else "body 0",
            fill=(230, 230, 230),
            font=SMALL,
        )
        d.ellipse([lx + 10, ly + 34, lx + 22, ly + 46], fill=body_color(1))
        d.text(
            (lx + 30, ly + 32),
            body_names[1] if len(body_names) > 1 else "body 1",
            fill=(230, 230, 230),
            font=SMALL,
        )
        d.text((lx + 10, ly + 54), "point = mass sample", fill=(160, 160, 160), font=TINY)
        return img

    return draw


def encode_video(samples, draw, output, width, height, fps, run_id):
    if not samples:
        raise ValueError("no samples")
    hold = max(1, min(60, math.ceil(5 * fps / len(samples))))
    if hold < fps // 3:
        hold = min(60, max(1, fps // 3))
    codec = "h264_nvenc"
    out_dir = os.path.dirname(os.path.abspath(output)) or "."
    tmpdir = tempfile.TemporaryDirectory(dir=out_dir)
    tmp_out = os.path.join(tmpdir.name, "render.mp4")
    try:

        def render(codec_name):
            errf = tempfile.NamedTemporaryFile(
                mode="w+", suffix=".log", dir=tmpdir.name, delete=False
            )
            errf.close()
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                codec_name,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-metadata",
                f"title={run_id}",
                tmp_out,
            ]
            with open(errf.name, "w") as err:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
                try:
                    for s in samples:
                        img = draw(s)
                        if img.size != (width, height) or img.mode != "RGB":
                            raise ValueError("bad image")
                        raw = img.tobytes()
                        for _ in range(hold):
                            proc.stdin.write(raw)
                    proc.stdin.close()
                except Exception:
                    proc.kill()
                    proc.wait()
                    raise
                rc = proc.wait()
            if rc != 0:
                with open(errf.name) as f:
                    raise RuntimeError(f"{codec_name} failed: {f.read()[-2000:]}")
            if not os.path.exists(tmp_out) or os.path.getsize(tmp_out) == 0:
                raise RuntimeError(f"{codec_name} produced no output")

        try:
            render("h264_nvenc")
        except Exception:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
            render("libx264")
            codec = "libx264"
        os.replace(tmp_out, output)
        return codec
    finally:
        tmpdir.cleanup()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planetary", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--style", choices=["scientific", "surface"], default="scientific")
    parser.add_argument("--planet", default="theia")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if args.width < 320 or args.width > 3840 or args.width % 2 != 0:
        parser.error("--width must be even and in 320..3840")
    if args.height < 320 or args.height > 3840 or args.height % 2 != 0:
        parser.error("--height must be even and in 320..3840")
    if args.fps < 10 or args.fps > 60:
        parser.error("--fps must be in 10..60")

    manifest, samples = archive_samples(args.planetary, args.run)
    draw = build_draw(manifest, samples, args.width, args.height, args.style, args.planet)

    parent = os.path.dirname(os.path.abspath(args.output))
    if parent:
        os.makedirs(parent, exist_ok=True)

    codec = encode_video(
        samples, draw, args.output, args.width, args.height, args.fps, manifest["run_id"]
    )

    span = samples[-1][1] - samples[0][1]
    frame_count = len(samples)
    print(codec)
    print(args.run)
    print(span)
    print(frame_count)


if __name__ == "__main__":
    main()
