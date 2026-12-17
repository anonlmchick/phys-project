from pathlib import Path
import argparse, json, hashlib, struct, time
import numpy as np

R = 6371000.0
Tc = 3367.76519827661
end = Tc + 43200
N = 22000
root = Path(__file__).resolve().parent
dtype = np.dtype(
    dict(
        names=["id", "body", "material", "layer", "mass", "x", "v", "u", "rho", "h", "active"],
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


def extract(path):
    tic = time.perf_counter()
    meta = json.loads((path / "manifest.json").read_text())
    assert (
        meta["complete"]
        and meta["model_version"].startswith("spin-v1-85865d1")
        and len(meta["frames"]) == 391
    )

    m = np.lib.format.open_memmap(
        "raw.npy", mode="w+", dtype="float32", shape=(len(meta["frames"]), N, 8)
    )
    for j, entry in enumerate(meta["frames"]):
        buf = (path / entry["name"]).read_bytes()
        step, t, n, _ = struct.unpack_from("<QdIB", buf, 10)
        if not (n == N and t == j * 120 and hashlib.sha256(buf).hexdigest() == entry["sha256"]):
            raise ValueError((j, t, n))
        a = np.frombuffer(buf, dtype=dtype, offset=31, count=n)
        if not j:
            a0 = a.copy()
            np.savez(
                "constants.npz",
                theia=a["body"].astype("f4"),
                fe=(a["material"] == 1).astype("f4"),
                mass=(a["mass"] / R**3).astype("f4"),
                ids=a["id"],
                layer=a["layer"],
            )
        if not np.array_equal(a["id"], a0["id"]) or not a["active"].all():
            raise ValueError("Particle order changed")
        m[j, :, :3] = a["x"] / R
        m[j, :, 3:6] = a["v"] / R
        m[j, :, 6] = (a["u"] - a0["u"]) / 1e6
        m[j, :, 7] = a["rho"]
    m.flush()
    print("Frames", len(m), "verified and converted in", time.perf_counter() - tic, "s")


class State:
    def __init__(self):
        self.m = np.load(root / "raw.npy", mmap_mode="r")
        c = np.load(root / "constants.npz")
        for name, v in c.items():
            setattr(self, name, v)

    def at(self, t):
        j = int(t // 120)
        f = t / 120 - j
        p = self.m[j]
        q = self.m[j + 1]
        if f < 1e-9:
            return p.copy()
        a = p + f * (q - p)

        a[:, :3] = (
            p[:, :3]
            + (q[:, :3] - p[:, :3]) * (f * f * (3 - 2 * f))
            + 120 * f * (1 - f) * ((1 - f) * p[:, 3:6] - f * q[:, 3:6])
        )
        return a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", nargs="?", type=Path, default=Path("../../impact-long/archive"))
    extract(ap.parse_args().archive)
