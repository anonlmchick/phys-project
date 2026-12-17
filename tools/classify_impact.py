import csv
import json
import math
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from impact_frames import frames

G = 6.674e-11
R = 6371000.0
R_CONTACT = R + 3390000.0
MOON = 7.342e22
CLASSES = ("planet", "return", "disk", "escape")
NOMINAL = 43200.0
LIMIT = 0.25


def fof(a, scale=1.0):

    x = a["x"]
    link = scale * a["h"].mean()
    i, j = cKDTree(x).query_pairs(link, output_type="ndarray").T
    mask = ((x[i] - x[j]) ** 2).sum(axis=1) < link**2
    graph = coo_matrix(
        (np.ones(mask.sum(), dtype=np.int8), (i[mask], j[mask])), shape=(len(a), len(a))
    )
    n, label = connected_components(graph, directed=False)
    order = np.argsort(-np.bincount(label, weights=a["mass"]), kind="stable")
    return np.argsort(order)[label], link


def center(a, mask):
    m = a["mass"][mask]
    return m.sum(), *(np.average(a[k][mask], axis=0, weights=m) for k in ("x", "v"))


def orbit(dx, dv, mass, radius=R):
    mu = G * mass
    r = np.linalg.norm(dx, axis=1)
    h = np.cross(dx, dv)
    h2 = np.sum(h * h, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = 0.5 * np.sum(dv * dv, axis=1) - mu / r
        e = np.sqrt(np.maximum(0, 1 + 2 * eps * h2 / mu**2))
        peri = np.where(r > 0, h2 / (mu * (1 + e)), 0.0)
    kind = np.select([r <= radius, eps >= 0, peri > radius], [0, 3, 2], default=1)
    return kind, r, eps, peri, h[:, 2]


def classify(a, scale=1.0):
    labels, link = fof(a, scale)
    mass, x0, v0 = center(a, labels == 0)
    kind, r, eps, peri, hz = orbit(a["x"] - x0, a["v"] - v0, mass)
    return labels, link, mass, x0, v0, kind, r, eps, peri, hz


def totals(a, mask):
    m = a["mass"][mask]
    iron = a["material"][mask] == 1
    theia = a["body"][mask] == 1
    return dict(
        n=len(m),
        kg=float(m.sum()),
        iron_kg=float(m[iron].sum()),
        theia_kg=float(m[theia].sum()),
    )


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def export(out, tag, t, a, info):
    labels, link, mass, x0, v0, kind, r, eps, peri, hz = info
    with open(out / f"{tag}-particles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "id body layer material kg group class r_m eps_jkg pericenter_m hz_m2s x_m y_m z_m vx_ms vy_ms vz_ms h_m rho_kgm3 u_jkg".split()
        )
        for j, p in enumerate(a):
            w.writerow(
                [
                    p["id"],
                    p["body"],
                    p["layer"],
                    p["material"],
                    p["mass"],
                    labels[j],
                    CLASSES[kind[j]],
                    r[j],
                    eps[j],
                    peri[j],
                    hz[j],
                    *p["x"],
                    *p["v"],
                    p["h"],
                    p["rho"],
                    p["u"],
                ]
            )

    def groups():

        for i in range(int(labels.max()) + 1):
            mask = labels == i
            m, x, v = center(a, mask)
            row = dict(
                group=i,
                t_s=t,
                **totals(a, mask),
                x_m=x[0],
                y_m=x[1],
                z_m=x[2],
                vx_ms=v[0],
                vy_ms=v[1],
                vz_ms=v[2],
            )
            if i:
                en = 0.5 * np.dot(v - v0, v - v0) - G * mass / np.linalg.norm(x - x0)
                row.update(eps_jkg=en, relative_to_main="bound" if en < 0 else "unbound")
            else:
                row.update(eps_jkg="", relative_to_main="main")
            for j, name in enumerate(CLASSES):
                row[name + "_kg"] = float(a["mass"][mask & (kind == j)].sum())
            yield row

    write_csv(out / f"{tag}-groups.csv", groups())


def measure(t, tc, a, info, radius=R):
    labels, link, mass, x0, v0, kind, r, eps, peri, hz = info
    if radius != R:
        kind = orbit(a["x"] - x0, a["v"] - v0, mass, radius)[0]
    m = a["mass"]
    row = dict(
        t_s=float(t),
        after_contact_s=float(t - tc),
        n=len(a),
        kg=float(m.sum()),
        link_m=float(link),
        groups=int(labels.max() + 1),
        main_fof_kg=float(mass),
        main_x_m=float(x0[0]),
        main_y_m=float(x0[1]),
        main_z_m=float(x0[2]),
        main_vx_ms=float(v0[0]),
        main_vy_ms=float(v0[1]),
        main_vz_ms=float(v0[2]),
    )
    for i, c in enumerate(CLASSES):
        row.update({c + "_" + field: value for field, value in totals(a, kind == i).items()})
    row["disk_retrograde_kg"] = float(m[(kind == 2) & (hz < 0)].sum())
    row["escape_inbound_kg"] = float(
        m[(kind == 3) & (np.sum((a["v"] - v0) * (a["x"] - x0), axis=1) < 0)].sum()
    )
    if not math.isclose(sum(row[c + "_kg"] for c in CLASSES), row["kg"], rel_tol=1e-13):
        raise ValueError("Mass partition failed")
    return row


def validate(a, initial):
    if not (
        a["active"].all()
        and (a["h"] > 0).all()
        and (a["mass"] > 0).all()
        and (a["rho"] > 0).all()
        and (a["u"] >= 0).all()
        and all(np.isfinite(a[f]).all() for f in ("mass", "x", "v", "h", "rho", "u"))
    ):
        raise ValueError("Inactive or invalid particle")
    if initial is None:
        if (
            len(np.unique(a["id"])) != len(a)
            or (a["body"] > 1).any()
            or np.count_nonzero(a["body"] == 1) * 11 != len(a)
        ):
            raise ValueError("Invalid tags or counts")
        for b, m in enumerate([5.9722e24, 5.9722e23]):
            if not math.isclose(a["mass"][a["body"] == b].sum(), m, rel_tol=1.0e-10):
                raise ValueError("Unexpected body mass")
    elif not all(
        np.array_equal(a[f], initial[f]) for f in ("id", "body", "material", "layer", "mass")
    ):
        raise ValueError("Particle identities or masses changed")


def between(left, right, f):

    a = left.copy()
    for field in ("x", "v", "h", "rho", "u"):
        a[field] += f * (right[field] - left[field])
    return a


def check_barrier(a, labels, kind, radius=6371000.0):

    a = {k: np.asarray(v, dtype=np.longdouble) for k, v in ((f, a[f]) for f in ("x", "v", "mass"))}
    labels = np.asarray(labels)
    kind = np.asarray(kind)
    ld = np.longdouble

    mask0 = labels == 0
    m = a["mass"][mask0]
    M = m.sum()
    x0 = (a["x"][mask0] * m[:, None]).sum(0) / M
    v0 = (a["v"][mask0] * m[:, None]).sum(0) / M
    mu = G * M

    dx = a["x"] - x0
    dv = a["v"] - v0
    r2 = (dx * dx).sum(1)
    r = np.sqrt(r2)
    v2 = (dv * dv).sum(1)
    rdv = (dx * dv).sum(1)
    h2 = r2 * v2 - rdv * rdv
    with np.errstate(divide="ignore", invalid="ignore"):
        eps = 0.5 * v2 - mu / r
        Erad = eps + mu / radius - h2 / (2 * radius * radius)

    outside = r > ld(radius)
    cls = np.full(len(labels), 0, dtype=np.int8)
    cls[outside & (eps < 0) & (Erad < 0)] = 2
    cls[outside & (eps < 0) & (Erad >= 0)] = 1
    cls[outside & (eps >= 0)] = 3

    if not np.array_equal(cls, kind):
        bad = np.flatnonzero(cls != kind)
        raise AssertionError(
            f"class mismatch n={bad.size} first={bad[:10].tolist()} "
            f"new={cls[bad[:10]].tolist()} old={kind[bad[:10]].tolist()}"
        )
    if not mask0.any():
        raise AssertionError("empty largest component")

    counts = [int((kind == c).sum()) for c in range(4)]
    sums = [float(a["mass"][kind == c].sum()) for c in range(4)]
    return {
        "counts": dict(zip(CLASSES, counts)),
        "mass": dict(zip(CLASSES, sums)),
        "M_disk": sums[2],
        "M_escape": sums[3],
    }


def sensitivity(t, tc, a, base):
    for b, factor in ((1, 1), (0.9, 1), (1.1, 1), (1, 0.9), (1, 1.1)):
        data = base if b == 1 else classify(a, b)
        row = measure(t, tc, a, data, factor * R)
        yield dict(b=b, radius_ratio=factor, **row)


def analyze(root, out):
    meta = json.loads((root / "archive/manifest.json").read_text())
    if not (
        meta["complete"]
        and meta["units"] == "SI"
        and meta["precision"] == "FP64"
        and meta["producer"] == "planetary_impact_series"
        and meta["first_time"] == 0
        and meta["coordinate_frame"] == "barycentric-cartesian-SI"
        and meta["solver_version"].startswith("series-v2-pair-v2-")
    ):
        raise ValueError("Expected a complete FP64 impact_series archive in SI")
    out.mkdir(parents=True, exist_ok=True)
    history, snapshots, checks = [], {}, {}
    tc = previous = initial = None

    def snapshot(tag, t, a, info):
        snapshots[tag] = measure(t, tc, a, info)
        checks[tag] = check_barrier(a, info[0], info[5])
        export(out, tag, t, a, info)
        write_csv(out / f"{tag}-sensitivity.csv", sensitivity(t, tc, a, info))

    for j, (step, t, a) in enumerate(frames(root, verify=True)):
        if t != j * 120 or (j and step <= prev_step):
            raise ValueError("Missing or out-of-order frame")
        validate(a, initial)
        if not j:
            initial = a
            m1, x1, v1 = center(a, a["body"] == 0)
            m2, x2, v2 = center(a, a["body"] == 1)
            angular = np.sum(np.cross(a["x"], a["v"]) * a["mass"][:, None], axis=0)
            init = dict(
                earth_kg=float(m1),
                theia_kg=float(m2),
                relative_position_m=(x2 - x1).tolist(),
                relative_velocity_ms=(v2 - v1).tolist(),
                L=angular.tolist(),
            )
        if tc is None:
            separation = np.linalg.norm(center(a, a["body"] == 0)[1] - center(a, a["body"] == 1)[1])
            if not j and separation <= R_CONTACT:
                raise ValueError("Expected pre-contact initial condition")
            if separation <= R_CONTACT:
                tc = float(t - 120 + 120 * (last_sep - R_CONTACT) / (last_sep - separation))
                if t != meta["contact_time"]:
                    raise ValueError("Inconsistent contact timestamp")
            last_sep = separation
        if tc is not None:
            info = classify(a)
            history.append(measure(t, tc, a, info))
            if t == 10800:
                snapshot("start-3h", t, a, info)
            if t == meta["contact_time"] + NOMINAL:
                snapshot("stored-12h", t, a, info)
            for offset, tag in ((10800, "contact-3h"), (NOMINAL, "contact-12h")):
                target = tc + offset
                if t - 120 < target <= t:
                    z = between(previous, a, (target - (t - 120)) / 120)
                    snapshot(tag, target, z, classify(z))
        previous, prev_step = a, step
    if not history or t != meta["last_time"]:
        raise ValueError("Missing collision or final frame")
    write_csv(out / "masses.csv", history)
    write_csv(
        out / "snapshots.csv",
        (dict(snapshot=tag, **row) for tag, row in snapshots.items()),
    )
    result = dict(
        run=meta["run_id"],
        solver=meta["solver_version"],
        model=meta["model_version"],
        physics_key=meta["physics_key"],
        initial=init,
        contact_s=tc,
        stored_contact_s=meta["contact_time"],
        frames=j + 1,
        last_s=t,
        snapshots=snapshots,
        crosscheck=checks,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(args.run, args.out)
    print(f"{result['run']}: {result['frames']} frames, contact {result['contact_s']:.3f} s")
    for key, row in result["snapshots"].items():
        print(key, *(f"{c} = {row[c+'_kg']:.6g} kg" for c in CLASSES))
