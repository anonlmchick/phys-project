import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from classify_impact import CLASSES, G, MOON, R, orbit, write_csv
from check_t5 import read


def track(directory):
    final = read(directory / "contact-12h-particles.csv")
    prev = {int(p["id"]): p["class"] for p in read(directory / "contact-3h-particles.csv")}
    if len(final) != len(prev) or set(prev) != {int(p["id"]) for p in final}:
        raise ValueError("Particle id mismatch")
    counts = defaultdict(int)
    mass = defaultdict(float)
    for p in final:
        key = (prev[int(p["id"])], p["class"])
        counts[key] += 1
        mass[key] += float(p["kg"])
    write_csv(
        directory / "transfers.csv",
        (
            {"at_3h": i, "at_12h": j, "n": counts[i, j], "kg": mass[i, j]}
            for i in CLASSES
            for j in CLASSES
        ),
    )
    groups = read(directory / "contact-12h-groups.csv")
    main = groups[0]

    def rel(row, fields):
        return np.array([float(row[k]) - float(main[k]) for k in fields.split()])[None, :]

    parts = defaultdict(float)

    def catalog():
        for row in groups[1:]:
            x = rel(row, "x_m y_m z_m")
            v = rel(row, "vx_ms vy_ms vz_ms")
            kind, r, eps, q, h = orbit(x, v, float(main["kg"]))
            a = -G * float(main["kg"]) / (2 * eps[0]) if eps[0] < 0 else None
            if int(row["n"]) > 1:
                yield dict(
                    group=int(row["group"]),
                    n=int(row["n"]),
                    kg=float(row["kg"]),
                    moon=float(row["kg"]) / MOON,
                    iron_fraction=float(row["iron_kg"]) / float(row["kg"]),
                    theia_fraction=float(row["theia_kg"]) / float(row["kg"]),
                    com_class=CLASSES[kind[0]],
                    radius_earth=r[0] / R,
                    pericenter_earth=q[0] / R,
                    semimajor_earth=a / R if a is not None else None,
                    disk_kg=float(row["disk_kg"]),
                    escape_kg=float(row["escape_kg"]),
                )

    clumps = list(catalog())
    if clumps:
        write_csv(directory / "clumps.csv", clumps)
    for row in groups:
        part = (
            "main"
            if int(row["group"]) == 0
            else (
                "isolated"
                if int(row["n"]) == 1
                else "largest_secondary" if int(row["group"]) == 1 else "other_groups"
            )
        )
        parts[part] += float(row["disk_kg"])
    total = sum(parts.values())
    write_csv(
        directory / "disk-structure.csv",
        (
            dict(component=k, kg=v, moon=v / MOON, fraction=v / total if total else None)
            for k, v in parts.items()
        ),
    )
    print(
        directory,
        "FoF components",
        len(groups),
        "secondary groups with >=2 particles",
        len(clumps),
        "disk inclusions",
        dict(parts),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    track(ap.parse_args().directory)
