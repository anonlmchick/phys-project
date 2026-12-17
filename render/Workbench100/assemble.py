from timeline import SHOTS, timeline, COUNT, FPS, TC
from pathlib import Path
import csv, subprocess, sys, time, os
import numpy as np
from cameras import pose


def stamp(k):
    cs = max(0, int((k - 0.13) * 100 / FPS))
    return f"0:{cs//6000:02d}:{cs//100%60:02d}.{cs%100:02d}"


def clock(t):
    q = round(abs(t - TC))
    return ("T−" if t < TC else "T+") + f"{q//3600:02d}:{q//60%60:02d}:{q%60:02d}"


ass = ["""[Script Info]
ScriptType: v4.00+
PlayResX: 960
PlayResY: 540
ScaledBorderAndShadow: yes
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Plan,DejaVu Sans,21,&H00F8F5EE,&H00FFFFFF,&HA0090703,&HD0000000,-1,0,0,0,100,100,0,0,1,0.5,0,4,0,0,0,1
Style: Time,DejaVu Sans Mono,21,&H00FAF7F4,&H00FFFFFF,&HA0090703,&HD0000000,0,0,0,0,100,100,0,0,1,0.5,0,6,0,0,0,1
Style: Ink,DejaVu Sans,18,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]


def event(layer, a, b, style, text):
    ass.append(f"Dialogue: {layer},{stamp(a)},{stamp(b)},{style},,0,0,0,,{text}")


def rect(x, y, w, h, col, alpha="00"):
    return (
        r"{\pos("
        + str(x)
        + ","
        + str(y)
        + r")\1c&H"
        + col
        + r"&\1a&H"
        + alpha
        + r"&\p1}m 0 0 l "
        + f"{w} 0 {w} {h} 0 {h}"
    )


for n in range(24):
    event(
        0,
        0,
        COUNT,
        "Ink",
        rect(0, 468 + n * 3, 960, 3, "100A05", f"{round(255-178*(n/23)**1.1):02X}"),
    )
event(1, 0, COUNT, "Ink", rect(0, 537, 960, 3, "473D36", "3C"))
meta = [";FFMETADATA1", "title=Земля и Тейя • Workbench"]
for j, (a, b, *_, name) in enumerate(SHOTS, 1):
    event(2, a * 24, b * 24, "Plan", r"{\pos(22,511)\1c&H62B2FF&}" + f"{j:02d}")
    event(2, a * 24, b * 24, "Plan", r"{\pos(61,511)}" + name)
    meta += [
        "[CHAPTER]",
        "TIMEBASE=1/24",
        f"START={a*FPS}",
        f"END={b*FPS}",
        f"title={j:02d}   {name}",
    ]
    if a:
        event(4, 0, COUNT, "Ink", rect(round(a * 9.6), 537, 2, 3, "110902"))
for a, b, labels in [
    (0, 6, [("Земля", "FFCF6C"), ("Тейя", "4799FF")]),
    (44, 54, [("Земля", "FFCF6C"), ("Тейя", "4799FF"), ("Ядра", "91ECFF")]),
]:
    for j, (text, col) in enumerate(labels):
        event(1, a * 24, b * 24, "Ink", rect(20 + j * 90, 23, 10, 10, col))
        event(2, a * 24, b * 24, "Plan", r"{\fs17\pos(" + str(36 + j * 90) + ",28)}" + text)
with open("cameras.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "frame edit_seconds shot model_s since_contact_s eye_x eye_y eye_z right_x right_y right_z up_x up_y up_z back_x back_y back_z lens_mm".split()
    )
    for k in range(COUNT):
        j, u, t = timeline(k)
        c, r, angle = pose(k)
        w.writerow([k, k / FPS, j, t, t - TC, *c, *r.ravel(), 36 / angle])
        event(3, k, k + 1, "Time", r"{\pos(938,511)}" + clock(t))
        bar = round(960 * (k + 1) / COUNT)
        if bar:
            event(2, k, k + 1, "Ink", rect(0, 537, bar, 3, "55A9FD"))
Path("review.ass").write_text("\n".join(ass) + "\n", encoding="utf-8")
Path("chapters.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
if "--test" in sys.argv:
    for k in (80, 411, 655, 939, 1132, 2399):
        if Path(f"png/{k:04d}.png").exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    f"png/{k:04d}.png",
                    "-vf",
                    f"setpts=PTS+{k}/24/TB,ass=review.ass",
                    "-frames:v",
                    "1",
                    f"proj/c{k}.png",
                ],
                check=True,
            )
    sys.exit()
for k in range(COUNT):
    if not Path(f"png/{k:04d}.png").is_file():
        raise RuntimeError("Missing frame " + str(k))
graph = "[0:v]split[a][b];[a]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[c];[b]ass=review.ass,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[d]"
base = [
    "ffmpeg",
    "-loglevel",
    "warning",
    "-stats",
    "-y",
    "-framerate",
    "24",
    "-i",
    "png/%04d.png",
    "-f",
    "ffmetadata",
    "-i",
    "chapters.txt",
    "-filter_complex",
    graph,
]
for gpu in (True, False):
    codec = (
        [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "16",
            "-b:v",
            "0",
        ]
        if gpu
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]
    )
    cmd = base[:]
    for channel, tag in [("c", "clean"), ("d", "review")]:
        cmd += [
            "-map",
            f"[{channel}]",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            *codec,
            "-g",
            "48",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            f"Theia-{tag}.mp4",
        ]
    if subprocess.call(cmd) == 0:
        break
else:
    raise RuntimeError("Encoding failed")
print("Encoded", COUNT, "frames", codec[1], flush=True)
