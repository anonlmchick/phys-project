import csv, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from impact_frames import frames

R = 6371000.0
CONTACT = 3367.76519827661
TIMES = (3000.0, 3720.0, 4320.0, CONTACT + 43200)


def load_archive(t):
    run = ROOT / ("impact" if t <= 10800 else "impact-long")
    index, remainder = divmod(t, 120)
    selected = {int(index)}
    if remainder:
        selected.add(int(index) + 1)
    states = list(frames(run, verify=True, indices=selected))
    if len(states) != len(selected) or any(
        ts != j * 120 or len(a) != 22000 for j, (_, ts, a) in zip(sorted(selected), states)
    ):
        raise ValueError("Unexpected archive layout")
    a = states[0][2].copy()
    if remainder:
        b = states[1][2]
        if not np.array_equal(a["id"], b["id"]):
            raise ValueError("Particle order changed")
        for field in ("x", "v", "rho", "u", "h"):
            a[field] += (b[field] - a[field]) * remainder / 120
    if not a["active"].all() or not np.isclose(a["mass"].sum(), 6.56942e24):
        raise ValueError("Invalid particle count or mass")
    return a


def data(s):
    return load_archive(TIMES[s - 1])


def orbital_classes(a):
    with (ROOT / "impact-long/results/contact-12h-particles.csv").open(encoding="utf-8") as stream:
        classmap = {int(row["id"]): row["class"] for row in csv.DictReader(stream)}
    return np.array([classmap[int(i)] for i in a["id"]])


if __name__ == "__main__":
    init = load_archive(0)
    for i in range(1, 5):
        a = data(i)
        print("SHOT", i)
        u = (a["u"] - init["u"]) / 1e6
        for j in range(2):
            k = a["body"] == j
            com = np.average(a["x"][k] / R, axis=0, weights=a["mass"][k])
            outer = k & (a["rho"] < 3350)
            print(j, "com", np.round(com, 3), "outer", outer.sum(), "du, u, rho range")
            for y in [u, a["u"] / 1e6, a["rho"]]:
                if outer.any():
                    print(np.round(np.percentile(y[outer], [5, 25, 50, 75, 95, 99, 100]), 2))
