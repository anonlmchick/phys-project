import argparse
import numpy as np
from particles import data, load_archive, orbital_classes, HERE, CONTACT, TIMES, R
import surface

ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)


def build(s, detail):
    a = data(s)
    ref = load_archive(0)
    assert np.array_equal(a["id"], ref["id"])
    np.seterr(divide="warn", invalid="warn")

    thermal = a.copy()
    thermal["u"] = np.maximum(a["u"] - ref["u"], 0)
    mesh = surface.build(thermal, s, detail)
    mask = mesh.pop("covered")
    print(
        s,
        len(mesh["faces"]),
        mask.sum(),
        "dU",
        np.round(np.percentile(mesh["u"] * 1e-6, [1, 25, 50, 80, 90, 95, 99, 100]), 2),
        flush=True,
    )
    np.savez(ASSETS / f"body{s}.npz", **mesh)
    classes = orbital_classes(a) if s == 4 else np.full(len(a), "system")
    np.savez(
        ASSETS / f"sph{s}.npz",
        xyz=a["x"] / R,
        vel=a["v"] / R,
        du=thermal["u"] * 1e-6,
        rho=a["rho"],
        mass=a["mass"],
        mat=a["material"],
        body=a["body"],
        cover=mask,
        ids=a["id"],
        disk=classes == "disk",
        escape=classes == "escape",
        t=TIMES[s - 1],
        contact=CONTACT,
    )
    make_shards(a, mask, s, detail)


def make_shards(a, mask, s, detail):
    if s == 1 or not (HERE / "shards.py").exists():
        return
    import shards

    if s == 4:
        disk = orbital_classes(a) == "disk"
        distance = np.linalg.norm(a["x"] / R - [0.122, 0.064, -0.001], axis=1)
        sizes = np.where(disk, 0.78, np.clip(0.115 + 0.12 * (distance - 1), 0.14, 0.45))
    else:
        sizes = np.full(len(a), 0.83 if s == 2 else 0.75)
    rocks = shards.build(a, mask, s, detail, apparent_radius=sizes)
    print(s, "rock faces", len(rocks["faces"]), flush=True)
    np.savez(ASSETS / f"rocks{s}.npz", **rocks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shots", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--detail", type=float, default=0.86)
    ap.add_argument("--rocks", action="store_true")
    args = ap.parse_args()
    for s in args.shots:
        if args.rocks:
            make_shards(data(s), np.load(ASSETS / f"sph{s}.npz")["cover"], s, args.detail)
        else:
            build(s, args.detail)
