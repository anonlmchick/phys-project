import argparse, csv, json
import numpy as np
from pathlib import Path

from impact_frames import frames

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("audit", type=Path)
parser.add_argument("--earth", type=int, default=20000, choices=(10000, 20000))
parser.add_argument("--seconds", type=int, default=10800)
args = parser.parse_args()
if args.seconds < 3600 or args.seconds % 120:
    parser.error("Expected at least 3600 seconds in steps of 120")
root = args.root
n = args.earth + args.earth // 10


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


raw = read(root / "balance.csv")
audit = read(args.audit)
meta = json.loads((root / "archive/manifest.json").read_text())
if not meta["complete"] or meta["last_time"] != args.seconds or meta["first_time"] != 0:
    raise ValueError("Incomplete archive")
if len(raw) != args.seconds // 120 + 1 or len(audit) != len(raw) or len(meta["frames"]) != len(raw):
    raise ValueError("Incomplete or mismatched time series")
ld = np.longdouble


def norm(a):
    return np.sqrt(np.sum(a * a, axis=-1, dtype=ld))


def values(b, fields):
    return np.array([b[l] for l in fields.split()], dtype=ld)


ref = values(raw[0], "K U W pair")
enorm = abs(sum(ref))
kscale = sum(abs(ref))
punit = np.sqrt(2 * ld(raw[0]["m"]) * ref[0])
p0 = values(raw[0], "px py pz")
l0 = values(raw[0], "lx ly lz")
Lunit = norm(l0)
t3L = punit * ld(raw[0]["maxR"])
tol = np.array([0.02, 1.0e-4, 1.0e-3])
errors = []
ind = []
agreement = []
shape = []
rows = []
for j, (step, t, a) in enumerate(frames(root)):
    b = raw[j]
    c = audit[j]
    if not (
        t == 120 * j == float(c["time_s"]) == float(b["t"])
        and step == int(c["step"]) == int(b["step"])
    ):
        raise ValueError("Time mismatch")
    if not (
        len(a) == n
        and a["active"].all()
        and (a["mass"] > 0).all()
        and np.isfinite(a["x"]).all()
        and np.isfinite(a["v"]).all()
        and np.isfinite(a["rho"]).all()
        and (a["u"] >= 0).all()
    ):
        raise ValueError("Invalid particle")
    if j == 0:
        ids = a["id"].copy()
        m = a["mass"].astype(ld)
        origin = a["body"].copy()
        if len(np.unique(ids)) != n or np.count_nonzero(origin == 1) != args.earth // 10:
            raise ValueError("Bad identities")
    elif not (
        np.array_equal(m, a["mass"])
        and np.array_equal(ids, a["id"])
        and np.array_equal(origin, a["body"])
    ):
        raise ValueError("Particle identities or masses changed")
    x = a["x"].astype(ld)
    v = a["v"].astype(ld)
    p = v * m[:, None]
    P = p.sum(0)
    L = np.cross(x, p).sum(0)
    E = values(c, "kinetic_j internal_j gravitational_j pair_potential_j")
    if j == 0:
        p0 = P.copy()
        l0 = L.copy()
        Lunit = norm(l0)
        ref = E.copy()
        enorm = abs(sum(ref))
    if not np.isfinite(E).all():
        raise ValueError("invalid energy")
    dE = (sum(E) - sum(ref)) / enorm
    dp = norm(P - p0)
    dl = norm(L - l0)

    K = np.sum(p * v, dtype=ld) / 2
    U = np.sum(m * a["u"], dtype=ld)
    cross = [
        abs(K - E[0]) / kscale,
        abs(U - E[1]) / kscale,
        norm(P - values(c, "px_kg_m_s py_kg_m_s pz_kg_m_s")) / punit,
        norm(L - values(c, "lx_kg_m2_s ly_kg_m2_s lz_kg_m2_s")) / Lunit,
        abs(E[2] - ld(b["W"])) / kscale,
        abs(E[3] - ld(b["pair"])) / kscale,
    ]
    agreement.append(cross)
    errs = values(
        c,
        "delta_energy_relative delta_momentum_relative delta_angular_momentum_relative",
    )
    if not np.isfinite(errs).all():
        raise ValueError("invalid errors")
    errors.append(errs)
    ind.append([abs(dE), dp / punit, dl / Lunit])
    R = norm(x)
    rbar = np.sum(x * m[:, None], 0) / sum(m)

    shape.append([float(norm(rbar)), float(R.max()), float(m[R > 2 * 6371000].sum() / m.sum())])
    rows.append(
        [
            step,
            t,
            *E,
            sum(E),
            *P,
            *L,
            dE,
            dp,
            dp / punit,
            dl,
            dl / Lunit,
            *errs,
            *shape[-1],
        ]
    )
with open(root / "invariants.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(
        "step t_s K_J U_J W_J pair_J E_J Px Py Pz Lx Ly Lz signed_dE_over_absE0 norm_dP dP_over_punit norm_dL dL_over_normL0 T3_E T3_P T3_L cm_m max_radius_m mass_fraction_outside_2R".split()
    )
    out.writerows(rows)


def maxes(data):
    arr = np.asarray(data, dtype=ld)
    return [(float(arr[i, k]), int(i) * 120) for k, i in enumerate(np.argmax(arr, axis=0))]


lo = next(i for i, b in enumerate(raw) if float(b["separation"]) <= 9761000)
a, b = raw[lo - 1 : lo + 1]
alpha = (float(a["separation"]) - 9761000) / (float(a["separation"]) - float(b["separation"]))
ct = float(a["t"]) + 120 * alpha
speed = float(a["vrel"]) * (1 - alpha) + float(b["vrel"]) * alpha
print("contact bracket", a["t"], b["t"], "linear time [s]", ct, "speed [m/s]", speed)
print("mass", np.sum(m), "initial p", p0, "L", l0)
print("project E, p, L scales", kscale, punit, t3L)
print("additional |E0|, |L0| scales", enorm, Lunit)
print("T3 maxima with times", maxes(errors))
print("alternate maxima with times", maxes(ind))
print("alternate at end", ind[-1])
print("cross-check K,U,P,L,W,pair (normalized)", maxes(agreement))
print("max CM drift (m)", maxes(shape)[0])
print("first", rows[0])
print("last", rows[-1])
print("diagnostics last", raw[-1])
print("T3 pass E,p,L", np.max(errors, axis=0) <= tol)
if np.max(errors, axis=0).shape != (3,) or np.any(np.max(errors, axis=0) > tol):
    raise ValueError("T3 threshold exceeded")
if np.max(agreement) > 1e-9:
    raise ValueError("discrepant independent results")
