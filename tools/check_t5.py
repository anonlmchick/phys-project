import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from classify_impact import CLASSES, NOMINAL, LIMIT, MOON, write_csv


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def spread(x, y):
    if not all(math.isfinite(z) and z >= 0 for z in (x, y)):
        raise ValueError("Nonphysical mass")

    return 2 * abs(x - y) / (x + y) if x + y > 0 else None


def compare(key, coarse, fine):
    result = {"snapshot": key, "low_t_s": coarse["t_s"], "high_t_s": fine["t_s"]}
    passed = True
    for group in ("disk", "escape"):
        field = group + "_kg"
        x, y = float(coarse[field]), float(fine[field])
        diff = spread(x, y)
        result.update(
            {
                group + "_low_kg": x,
                group + "_high_kg": y,
                group + "_low_moon": x / MOON,
                group + "_high_moon": y / MOON,
                group + "_spread": diff,
                group + "_relative_to_low": abs(x - y) / x if x else None,
                group + "_relative_to_high": abs(x - y) / y if y else None,
            }
        )
        passed &= diff is not None and diff < LIMIT
    result["within_limits"] = passed
    return result


def validate_pair(a, b):
    if a["solver"] != b["solver"] or a["model"] == b["model"]:
        raise ValueError("Expected two distinct discretizations of one solver")
    for k in ("earth_kg", "theia_kg", "relative_position_m", "relative_velocity_ms"):
        if not np.allclose(a["initial"][k], b["initial"][k], rtol=1.0e-10, atol=1.0e-5):
            raise ValueError(f"Initial orbit or mass mismatch: {k}")
    j0, j1 = (np.array(x["initial"]["L"]) for x in (a, b))
    if np.linalg.norm(j1 - j0) > 0.01 * np.linalg.norm(j0):
        raise ValueError("Inconsistent initial spin")
    for expected, r in zip((11000, 22000), (a, b)):
        row = r["snapshots"]["contact-12h"]
        if row["n"] != expected or abs(row["after_contact_s"] - NOMINAL) > 1e-6:
            raise ValueError("Particle count or post-contact phase mismatch")
        if r["last_s"] < NOMINAL + r["contact_s"] or r["frames"] != r["last_s"] / 120 + 1:
            raise ValueError("Incomplete time coverage")
        if not math.isclose(sum(row[c + "_kg"] for c in CLASSES), row["kg"], rel_tol=1.0e-13):
            raise ValueError("Mass loss")
        if any(
            not math.isclose(
                r["crosscheck"]["contact-12h"]["mass"][c],
                row[c + "_kg"],
                rel_tol=1.0e-12,
            )
            for c in CLASSES
        ):
            raise ValueError("Radial barrier cross-check failed")


def last_hour(rows):
    times = np.array([float(r["after_contact_s"]) for r in rows])
    if not (
        times[0] < NOMINAL - 3600 and times[-1] >= NOMINAL and np.allclose(np.diff(times), 120)
    ):
        raise ValueError("Unexpected sampling times")
    grid = np.r_[NOMINAL - 3600, times[(times > NOMINAL - 3600) & (times < NOMINAL)], NOMINAL]
    result = dict(t_s="mean")
    for field in ("disk_kg", "escape_kg"):
        mass = np.interp(grid, times, [float(r[field]) for r in rows])
        result[field] = float(np.dot(np.diff(grid), (mass[1:] + mass[:-1]) * 0.5) / 3600)
    return result


def check(folder):
    dirs = [folder / k for k in ("low", "high")]
    a, b = [json.loads((d / "summary.json").read_text()) for d in dirs]
    validate_pair(a, b)
    pairs = [
        compare(key, a["snapshots"][key], b["snapshots"][key])
        for key in ("start-3h", "contact-3h", "contact-12h", "stored-12h")
    ]
    low, high = [read(d / "masses.csv") for d in dirs]
    pairs.append(compare("mean-last-hour", last_hour(low), last_hour(high)))
    write_csv(folder / "comparison.csv", pairs)
    for x, y in zip(low, high):
        if x["t_s"] != y["t_s"]:
            raise ValueError("Only pair same stored times")
    write_csv(folder / "evolution.csv", (compare("frame", x, y) for x, y in zip(low, high)))
    sensitivity = []
    for x, y in zip(*(read(d / "contact-12h-sensitivity.csv") for d in dirs), strict=True):
        if (x["b"], x["radius_ratio"]) != (y["b"], y["radius_ratio"]):
            raise ValueError("Sensitivity parameter mismatch")
        sensitivity.append(
            dict(b=x["b"], radius_ratio=x["radius_ratio"], **compare("contact-12h", x, y))
        )
    write_csv(folder / "sensitivity.csv", sensitivity)
    primary = next(r for r in pairs if r["snapshot"] == "contact-12h")
    result = dict(
        test="T5",
        phase_s=NOMINAL,
        limit_exclusive=LIMIT,
        definition="2*abs(m1-m2)/(m1+m2), positive sum required",
        passed=primary["within_limits"],
        measurements=primary,
    )
    (folder / "T5.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Analysis directory with low/ and high/")
    result = check(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
