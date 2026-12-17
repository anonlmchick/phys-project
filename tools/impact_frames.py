import hashlib
import json
import struct
import numpy as np
from pathlib import Path


def frames(path, *, verify=False, indices=None):
    path = Path(path) / "archive"
    meta = json.loads((path / "manifest.json").read_text())
    dtype = np.dtype(
        dict(
            names=[
                "id",
                "body",
                "material",
                "layer",
                "mass",
                "x",
                "v",
                "u",
                "rho",
                "h",
                "active",
            ],
            formats=[
                "<u8",
                "<u4",
                "<u4",
                "<u4",
                "<f8",
                ("<f8", 3),
                ("<f8", 3),
                "<f8",
                "<f8",
                "<f8",
                "u1",
            ],
            offsets=[0, 8, 12, 16, 20, 28, 52, 76, 84, 92, 160],
            itemsize=161,
        )
    )
    for index, entry in enumerate(meta["frames"]):
        if indices is not None and index not in indices:
            continue
        buf = (path / entry["name"]).read_bytes()
        if verify and (
            len(buf) != int(entry["size"]) or hashlib.sha256(buf).hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Archive checksum mismatch: {entry['name']}")
        step, t, n, flags = struct.unpack_from("<QdIB", buf, 10)
        if verify and (len(buf) != 31 + n * dtype.itemsize or not n):
            raise ValueError(f"Unexpected particle frame layout: {entry['name']}")
        data = np.frombuffer(buf, dtype=dtype, count=n, offset=31)
        yield step, t, data
