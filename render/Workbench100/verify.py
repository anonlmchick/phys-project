from timeline import *
from pathlib import Path
import numpy as np, subprocess, json

for video in ("Theia-clean.mp4", "Theia-review.mp4"):
    meta = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", video]
        )
    )
    x = meta["streams"][0]
    print(
        video,
        x["codec_name"],
        x["width"],
        x["height"],
        x["avg_frame_rate"],
        x["duration"],
        x["nb_frames"],
        len(meta["chapters"]),
    )
    assert [
        x["width"],
        x["height"],
        x["avg_frame_rate"],
        int(x["nb_frames"]),
        float(x["duration"]),
        len(meta["chapters"]),
    ] == [960, 540, "24/1", 2400, 100, 10]
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            video,
            "-vf",
            "scale=128:72:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    a = np.frombuffer(raw, dtype=np.uint8).reshape(2400, 72, 128)
    delta = np.abs(np.diff(a.astype(np.int16), axis=0)).mean(axis=(1, 2))
    for j, (s, e, *_) in enumerate(SHOTS):
        y = delta[s * 24 : e * 24 - 1]
        print(
            "%02d | frame %04d | motion %.3f..%.3f | peak %.3f"
            % (j + 1, np.argmax(y) + s * 24, y.min(), y.mean(), y.max())
        )
    print("minimum contrast", a.std(axis=(1, 2)).min())
    assert a.std(axis=(1, 2)).min() > 3
    assert len(raw) == 128 * 72 * COUNT
