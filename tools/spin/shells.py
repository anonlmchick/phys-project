import argparse
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import solve
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--count", type=int, choices=(10000, 20000), required=True)
parser.add_argument(
    "--trace", action="store_true", help="save the intermediate nonlinear iterations"
)
parser.add_argument(
    "--raw",
    action="store_true",
    help="export the unbalanced shell layout for diagnostics only",
)
args = parser.parse_args()
base = args.output
k, seed, n = (40, 7, 250) if args.count == 20000 else (25, 42, 200)
large = n == 250
tag = "earth-" + str(args.count) + ("-raw" if args.raw else "")
rough = False
spread = False
R = 6371000.0
M = 5.9722e24
G = 6.674e-11
spin = 7.292115e-5
D = M / R**3
U = G * M**2 / R**4
omega2 = spin**2 * R**3 / (G * M)
lib = ct.CDLL(str((base / "var.so").resolve()))
ptr = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
lib.calc_shift.argtypes = [ct.c_double, ct.c_int, ct.c_int, ct.c_double, ptr, ptr, ptr]
lib.prem_data.argtypes = [ct.c_int, ptr, ptr]


def prem(r):
    z = np.empty((len(r), 3))
    lib.prem_data(len(r), np.ascontiguousarray(r * R), z)
    return z / np.array([D, U, M])


B = np.array([0, 1221500, 3480000, 5701000, 5961000, 6346600, 6368000, 6371000]) / R
tab = np.unique(
    np.r_[
        np.linspace(0, 1, 6372),
        B[1:-1],
        B[1:-1] - 1e-10,
        np.array([5771000, 5971000, 6151000, 6356000]) / R,
    ]
)
table = prem(tab)
fm = prem(B)[:, 2]
quota = np.diff(fm) / fm[-1]
quota[5] = np.diff(fm)[5]
quota[2] += 1 - sum(quota)


def figure():

    x = tab[1:]
    rho = table[1:, 0]
    m = table[1:, 2]
    ratio = 4 * np.pi * x**3 * rho / (3 * m)
    y = np.zeros_like(x)
    for i, h in enumerate(np.diff(np.log(x))):
        rhs = lambda a, b: 6 - 6 * a * (b + 1) - b * (b - 1)
        half = y[i] + 0.5 * h * rhs(ratio[i], y[i])
        y[i + 1] = y[i] + h * rhs(0.5 * (ratio[i] + ratio[i + 1]), half)
    ln = cumulative_trapezoid(y, np.log(x), initial=0)
    f = 2.5 * omega2 / (2 + y[-1]) * np.exp(ln - ln[-1])
    return x, f


grid, flat = figure()


def generate(temporary=False):

    rng = np.random.default_rng(seed)
    counts = np.maximum(1, np.rint(quota * n).astype(int))
    counts[2] += n - counts.sum()
    rows = []
    for layer, num in enumerate(counts):
        rin, rout = B[layer : layer + 2]
        spacing = (4 * np.pi * (rout**3 - rin**3) / (3 * num * 2 * k)) ** (1 / 3)
        ns = min(num, max(1, round((rout - rin) / spacing)))
        rb = np.linspace(rin, rout, ns + 1)
        alloc = np.diff(prem(rb)[:, 2])
        alloc = alloc / sum(alloc) * (num - ns)
        per = 1 + np.floor(alloc).astype(int)
        per[np.argsort(-(alloc % 1))[: num - per.sum()]] += 1
        before = 0
        for j, half in enumerate(per):
            mu = fm[layer] + (before + half / 2) / num * (fm[layer + 1] - fm[layer])
            s = np.interp(mu, table[:, 2], tab)
            before += half
            f = np.interp(s, grid, flat)
            A = s / (1 - f) ** (1 / 3)
            C = A * (1 - f)
            u = np.linspace(0, 1, 2001)
            area = cumulative_trapezoid(np.sqrt(C * C + (A * A - C * C) * u * u), u, initial=0)
            z = np.interp((np.arange(half) + 0.5) / half, area / area[-1], u)
            phase = rng.uniform(0, 2 * np.pi / k)

            if temporary and layer == 5:
                z[0] = 0.822
            if temporary and layer == 6:
                z[0] = 0.25
            for row, t in enumerate(z):
                rad = np.hypot(A * np.sqrt(1 - t * t), C * t)
                lat = np.arcsin(C * t / rad)
                phi = (
                    phase
                    + (row % 2) * np.pi / k
                    + (rng.uniform(-0.23, 0.23) * np.pi / k if large else 0)
                )
                rows.append([layer, rad, lat, phi])
    return np.array(rows)


shell = generate()
L = shell[:, 0].astype(int)
lo = B[L].copy()
hi = B[L + 1].copy()
lo[L == 4] = 5972000 / R
lo[L == 5] = 6356100 / R
w = hi - lo
H = np.eye(7)[L].T
m0 = quota[L] / np.bincount(L)[L] / (2 * k)
r0 = np.clip(shell[:, 1], lo + 0.02 * w, hi - 0.02 * w)
eta0 = np.where(L < 2, 1.67, 1.2)
A = np.array([128, 128, 131, 131, 131, 26.7, 20])[L] * 1e9 / U
C = np.array([105, 105, 49, 49, 49, 26.7, 10])[L] * 1e9 / U
ref = np.array([7860, 7860, 3500, 3500, 3500, 2700, 1000])[L] / D


def physical(x):
    r, a, f, l, d, p, e = x.reshape(n, 7).T
    rad = np.clip(r, lo + 0.0001 * w, hi - 0.0001 * w)
    den = np.interp(rad, tab, table[:, 0])
    for boundary in ((5771000.0, 6151000.0) if large else ()):
        edges = np.array([boundary - 3000, boundary + 3000]) / R
        sel = (rad > edges[0]) & (rad < edges[1])
        den[sel] = np.interp(rad[sel], edges, np.interp(edges, tab, table[:, 0]))
    pr = np.interp(rad, tab, table[:, 1])
    if large and not rough:
        delta = r - rad

        u = 1e-7
        sl = (np.interp(rad + u, tab, table[:, 0]) - np.interp(rad - u, tab, table[:, 0])) / (
            2 * u * den
        )
        sp = (np.interp(rad + u, tab, table[:, 1]) - np.interp(rad - u, tab, table[:, 1])) / (
            2 * u * pr
        )
        den *= np.exp(0.2 * np.tanh(sl * delta / 0.2))
        pr *= np.exp(1.5 * np.tanh(sp * delta / 1.5))
    m = m0 * np.exp(l)
    rho = den * np.exp(d)
    P = pr * np.exp(p)
    h = eta0 * np.exp(e) * (m / rho) ** (1 / 3)
    X = np.column_stack(
        [
            r * np.cos(a) * np.cos(f),
            r * np.cos(a) * np.sin(f),
            r * np.sin(a),
            m,
            h,
            P / rho**2,
            h,
        ]
    )
    return X, rho, P


x0 = np.column_stack([r0, shell[:, 2:4], np.zeros((n, 4))]).ravel()


def evaluate(x, reg):
    X, rho, P = physical(x)
    m = X[:, 3]
    y = np.empty((n, 4))
    J = np.empty((n, 4, n, 7))
    lib.calc_shift(1, n, k, omega2, X, y, J)

    def deriv(j):
        u = x.copy()
        u[j::7] += 1e-8
        Z, b, c = physical(u)
        return np.column_stack((Z - X, b - rho, c - P)) * 1e8

    der = np.stack([deriv(j) for j in range(7)], axis=2)
    J = (J.reshape(-1, n, 7).transpose(1, 0, 2) @ der[:, :7]).transpose(1, 0, 2).reshape(n, 4, n, 7)
    idx = np.arange(n)
    J[idx, 3, idx, :] -= (y[:, 3] / rho)[:, None] * der[:, 7]
    y[:, 3] -= rho
    sc = np.ones((n, 4))
    sc[:, 3] = 4 / rho
    out = [(y * sc).ravel()]
    jac = [(J * sc[:, :, None, None]).reshape(n * 4, -1)]

    def diag(j, res, g):
        z = np.zeros((n, 7 * n))
        z[idx, 7 * idx + j] = g
        jac.append(z)
        out.append(res)

    rl = H * (m * 2 * k) / quota[:, None]
    z = np.zeros((7, 7 * n))
    z[:, 3::7] = rl
    jac.append(z * 2)
    out.append((rl.sum(1) - 1) * 2)
    r, a, f, l, d, p, e = x.reshape(n, 7).T
    if spread:

        from scipy.spatial import cKDTree

        tr = np.array(
            [
                [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, s]]
                for j in range(-3, 4)
                for s in [1, -1]
                for t in [(2 * j + (s < 0)) * np.pi / k]
            ]
        )
        rr = (X[None, :, :3] @ tr.transpose(0, 2, 1)).reshape(-1, 3)
        pairs = cKDTree(X[:, :3]).sparse_distance_matrix(
            cKDTree(rr), 0.20 * X[:, 4].max(), output_type="coo_matrix"
        )
        i, ix = pairs.row, pairs.col
        b = ix % n
        gap = 0.08 * (X[i, 4] + X[b, 4])
        active = (i != ix) & (pairs.data < gap) & (i <= b)
        i, ix, b, dist, gap = (
            i[active],
            ix[active],
            b[active],
            pairs.data[active],
            gap[active],
        )
        normal = (X[i, :3] - rr[ix]) / np.maximum(dist, 1e-15)[:, None]
        count = len(i)
        ii = np.arange(count)
        z = np.zeros((count, n, 7))
        z[ii, i] = np.einsum("ni,nij->nj", normal, der[i, :3]) - 0.08 * der[i, 4]
        z[ii, b] -= np.einsum("ni,nij,njk->nk", normal, tr[ix // n], der[b, :3]) + 0.08 * der[b, 4]
        out.append((dist - gap) * 0.8)
        jac.append(z.reshape(count, n * 7) * 0.8)
    mu = rho / ref - 1
    cold = (A * mu + C * mu * mu - P + 0.0001) / A
    z = np.zeros((n, n, 7))
    z[idx, idx] = (((A + 2 * C * mu) / ref)[:, None] * der[:, 7] - der[:, 8]) / A[:, None]
    jac.append(z.reshape(n, -1) * (cold > 0)[:, None] * 10)
    out.append(np.maximum(cold, 0) * 10)
    eta_min, eta_max = (
        (0.95, 2.0) if not large else ((0.82, 2.3) if rough or spread else (0.79, 2.5))
    )
    for j, v, low, high, wt in [
        (0, r, lo + 0.01 * w, hi - 0.01 * w, 0.3 / w),
        (1, a, -1.55, 1.55, 2),
        (3, l, -1.35, 1.35, 1),
        (4, d, -0.045, 0.045, 2),
        (5, p, -0.045, 0.045, 2),
        (6, e, np.log(eta_min / eta0), np.log(eta_max / eta0), 2),
    ]:
        diag(j, (v - np.clip(v, low, high)) * wt, ((v < low) | (v > high)) * wt)
    for j, g in enumerate(
        [3.0, 2.0, 1.0, 2.0, 10.0, 10.0, 1.0] if spread else [4.0, 2.0, 1.0, 1.0, 6.0, 6.0, 1.0]
    ):
        diag(j, (x[j::7] - anchor[j::7]) * reg * g, reg * g)
    return np.concatenate(out), np.vstack(jac)


anchor = x0


def save_stage(label, x):
    print(label, flush=True)
    if args.trace:
        np.savetxt(base / (tag + "-" + label + ".dat"), x.reshape(n, 7))


def compress(z, j):

    nz = np.count_nonzero(j, axis=1)
    rows = np.flatnonzero(nz == 1)
    rr, cc = np.nonzero(j[rows])
    u = j[rows, cc]
    keep = nz > 1
    return (
        j[keep],
        z[keep],
        np.bincount(cc, u * u, minlength=j.shape[1]),
        np.bincount(cc, u * z[rows], minlength=j.shape[1]),
    )


def solve_damped(A, b, d, g, lam):
    v = 1 / (d + lam * np.tile([50.0, 25.0, 15.0, 1.0, 1.0, 1.0, 0.3], n))
    t = v * g
    B = A * v
    C = B @ A.T
    C.flat[:: len(C) + 1] += 1
    return -B.T @ solve(C, b - A @ t, assume_a="pos", check_finite=False) - t


def balance(x, schedule):
    for reg, its in schedule:
        lam = 0.2
        z, j = evaluate(x, reg)
        for it in range(its):
            args = compress(z, j)
            while True:
                step = solve_damped(*args, lam)
                if np.max(abs(step)) < 1.5:
                    Z, J = evaluate(x + step, reg)
                    if Z @ Z < z @ z:
                        break
                lam *= 5
                if lam > 1e13:
                    break
            if lam > 1e13:
                break
            x += step
            z, j = Z, J
            lam = max(lam * 0.55, 1e-11)
            if z @ z < 1e-19:
                break
        print("regularization", reg, "loss", z @ z, flush=True)
    return x


def prepare():
    global rough, spread, anchor
    rough = large
    x = balance(x0.copy(), [(0.15, 45), (0.03, 80), (0.005, 120), (0.0001, 150), (0, 180)])
    save_stage("initial", x)
    if large:
        rough = False
        spread = True
        warm = generate(temporary=True)
        anchor = x0.copy()
        anchor[::7] = np.clip(warm[:, 1], lo + 0.02 * w, hi - 0.02 * w)
        anchor[1::7] = warm[:, 2]
        x = balance(x, [(0.015, 35), (0.002, 41)])
        save_stage("separate", x)
        spread = False
        anchor = x0
        x = balance(x, [(0.004, 90), (0.0001, 140), (0, 1)])
        save_stage("balanced", x)
    return x


def project(x, stage):

    density_only = stage == 1
    fix_mass = stage == 6
    total = 125 if stage == 0 else 115 if stage < 4 else 175
    free_steps = [0, 72, 72, 72, 38, 85 if large else 45, 44][stage]
    threshold = [0, 0, 0.038, 0.038, 0.038, 0.030 if large else 0.038, 0.036][stage]
    spacing = (
        (0.015 if large else 0.01)
        if stage == 4
        else (0.02 if large else 0.014) if stage == 5 else 0.017
    )
    for it in range(total):
        z, j = evaluate(x, 0)
        X, rho, P = physical(x)
        r, a, f, l, d, p, e = x.reshape(n, 7).T
        top = 4 * n + 7
        rhs = z[:top].copy()
        J = j[:top].copy()

        mu = rho / ref - 1
        cold = (A * mu + C * mu**2 - P) / A
        active = (cold > -0.00015) if stage == 0 else (cold > -0.00008) & ((d < 0) | (it >= 72))
        if active.any():
            Dj = np.zeros((n, 7 * n))
            ids = np.arange(n)
            for cc in (0, 4, 5):
                v = x.copy()
                v[cc::7] += 1e-8
                _, b, c = physical(v)
                Dj[ids, 7 * ids + cc] = ((A + 2 * C * mu) / ref * (b - rho) - (c - P)) * 1e8 / A
            J = np.vstack([J, Dj[active]])
            rhs = np.r_[rhs, (cold + 0.00022)[active]]
        costs = (
            [0.7, 0.12, 0.12, 0.24]
            if stage < 3
            else [0.32, 0.13, 0.12, 0.4] if stage < 5 else [0.16, 0.11, 0.12, 0.24]
        )
        wgt = np.tile([0.05, 0.07, 0.09, *costs], n)
        near = np.minimum(r - lo, hi - r) < 0.0007
        wgt[::7][near] = 0
        desire = np.zeros_like(x)
        if it < free_steps:
            desire = (x0 - x) * (0.001 if density_only else 0.003 if stage < 5 else 0.009)
            desire[::7][near] = 0
            if stage > 1:
                rate, cap = [
                    (0.035, 0.005),
                    (0.08, 0.012),
                    (0.03, 0.003),
                    (0.10, 0.01),
                    (0.10, 0.01),
                ][stage - 2]
                desire[3::7] = -np.clip(l * rate, -cap, cap)
            rate, cap = [
                (0.018 if large else 0.09, 0.003),
                (0.035, 0.003),
                (0.08, 0.004),
                (0.08, 0.004),
                (0.07, 0.003),
                (0.07, 0.003),
            ][stage - 1]
            desire[4::7] = -np.clip(d * rate, -cap, cap)
        if stage != 0 or it < 82:
            cap = 0.002 if stage else 0.0008
            desire[5::7] = np.clip(-p, -cap, cap)
            wgt[5::7] = 0
        if stage and it < (85 if stage < 5 else free_steps):
            mask5 = L == 5
            wgt[4::7][mask5] = 0
            desire[4::7][mask5] = -np.clip(d[mask5], -0.003, 0.003)
        if stage >= 2:
            for layer in range(7 if not large and stage == 5 else 5):
                wt = H[layer] * X[:, 3] * rho * np.exp(-d)
                dd = np.exp(d) - 1
                mean = wt @ abs(dd) / wt.sum()
                if mean > threshold:
                    row = np.zeros((n, 7))
                    row[:, 3] = wt * (abs(dd) - mean)
                    row[:, 4] = wt * np.exp(d) * np.sign(dd)
                    J = np.vstack((J, row.ravel() / wt.sum()))
                    rhs = np.r_[rhs, mean - threshold]
        if stage >= 4:

            from scipy.spatial import cKDTree

            tr = np.array(
                [
                    [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, s]]
                    for jj in range(k)
                    for s in [1, -1]
                    for t in [(2 * jj + (s < 0)) * np.pi / k]
                ]
            )
            rr = (X[None, :, :3] @ tr.transpose(0, 2, 1)).reshape(-1, 3)
            pairs = cKDTree(X[:, :3]).sparse_distance_matrix(
                cKDTree(rr), 0.1 * X[:, 4].max(), output_type="coo_matrix"
            )
            i, ix = pairs.row, pairs.col
            other = ix % n
            gap = 0.5 * spacing * (X[i, 4] + X[other, 4])
            active = (i < other) & (pairs.data < gap)
            i, ix, other, dist, gap = (
                i[active],
                ix[active],
                other[active],
                pairs.data[active],
                gap[active],
            )
            if len(i):
                normal = (X[i, :3] - rr[ix]) / np.maximum(dist, 1e-15)[:, None]
                nn = np.arange(len(i))
                zz = np.zeros((len(i), n, 7))
                for c in range(3):
                    v = x.copy()
                    v[c::7] += 1e-8
                    pos = (physical(v)[0][:, :3] - X[:, :3]) * 1e8
                    zz[nn, i, c] = np.sum(normal * pos[i], axis=1)
                    zz[nn, other, c] = -np.einsum("ni,nij,nj->n", normal, tr[ix // n], pos[other])
                J = np.vstack((J, zz.reshape(len(i), -1)))
                rhs = np.r_[rhs, np.maximum(-0.0002, dist - gap * 1.03)]
        if stage >= 3:
            I = 2 * k * X[:, 3] * (r * np.cos(a)) ** 2
            Mj = np.zeros((n, 7))
            Mj[:, 0] = 2 * I / r
            Mj[:, 1] = -2 * np.tan(a) * I
            Mj[:, 3] = I
            J = np.vstack((J, Mj.ravel()))
            rhs = np.r_[rhs, (I.sum() - 0.3307)]
        warm = 82 if stage == 0 else 85 if stage < 5 else 106
        if (
            it >= warm
            and (not fix_mass or abs(l).max() < 1e-12)
            and max(abs(rhs)) < 8e-13
            and max(abs(desire)) < 1e-12
        ):
            break
        if fix_mass:

            wgt[3::7] = 0
            desire[3::7] = -np.clip(l, -0.003, 0.003)
            J = J[np.r_[0 : 4 * n, 4 * n + 7 : len(J)]]
            rhs = rhs[np.r_[0 : 4 * n, 4 * n + 7 : len(rhs)]]
        AJ = J * wgt
        b = rhs + J @ desire
        mat = AJ @ AJ.T
        mat.flat[:: len(mat) + 1] += 1e-8 if stage >= 4 and it < 100 else 1e-12
        step = desire - wgt * (AJ.T @ solve(mat, b, assume_a="pos"))
        x += step * min(1, 0.06 / max(1e-12, max(abs(step))))
        x[::7] = np.clip(x[::7], lo + 0.0005 * w, hi - 0.0005 * w)
    save_stage("pass" + str(stage), x)
    return x


def finish(x):
    for stage in range(7 if large else 6):
        x = project(x, stage)
    return x


def output(x, raw=False):
    X, rho, P = physical(x)
    z, _ = evaluate(x, 0)
    if not raw:
        if (
            not np.isfinite(x).all()
            or np.max(np.abs(z[: 4 * n + 7])) > 1e-10
            or np.any(x[::7] < lo)
            or np.any(x[::7] >= hi)
        ):
            raise ValueError("unconverged initial conditions")
        if np.any(x[5::7]) or (large and np.any(x[3::7])):
            raise ValueError("unreleased auxiliary pressure or mass parameters")
    eta = eta0 * np.exp(x[6::7])

    orbits = np.column_stack((x.reshape(n, 7)[:, :6], np.zeros(n), L, eta))
    np.savetxt(base / (tag + ".orbits"), orbits, header="stagger-equator\nspheroidal-shells")
    from scipy.spatial import cKDTree

    rr = np.vstack(
        [
            X[:, :3] @ np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, s]])
            for j in range(k)
            for s in (1, -1)
            for t in [(2 * j + (s < 0)) * np.pi / k]
        ]
    )
    minimum = cKDTree(rr).query(X[:, :3], k=2)[0][:, 1].min() * R
    if not raw and minimum < 1:
        raise ValueError("coincident particles")

    import json

    shift = np.linalg.norm(X[:, :3] - physical(x0)[0][:, :3], axis=1)
    stats = {
        "particle_count": 2 * k * n,
        "surface_flattening": float(flat[-1]),
        "minimum_separation_m": float(minimum),
        "moment": float(2 * k * sum(X[:, 3] * (X[:, 0] ** 2 + X[:, 1] ** 2))),
        "eta_limits": [float(eta.min()), float(eta.max())],
    }
    for label, data in [
        ("shift_km", shift * R / 1000),
        ("shift_over_h", shift / X[:, 4]),
        ("relative_mass_change", abs(np.expm1(x[3::7]))),
        ("relative_density_change", abs(np.expm1(x[4::7]))),
        ("relative_pressure_change", abs(np.expm1(x[5::7]))),
        ("relative_eta_change", abs(eta / eta0 - 1)),
    ]:
        stats[label] = dict(
            zip(["median", "p95", "max"], np.percentile(data, [50, 95, 100]).tolist())
        )
    (base / (tag + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    lib.invert_eos.argtypes = [ct.c_int, ct.c_double, ct.c_double]
    lib.invert_eos.restype = ct.c_double
    with (base / (tag + ".txt")).open("w") as file:
        print(n * k * 2, spin, "eta", file=file)
        for i, (xx, yy, zz, m, h, S, soft) in enumerate(X):
            u = lib.invert_eos(int(L[i]), rho[i] * D, P[i] * U)
            if u <= 0:
                raise ValueError((i, L[i], rho[i] * D, P[i] * U))
            for j in range(k):
                for sign in [-1, 1]:
                    phi = (2 * j + (sign < 0)) * np.pi / k
                    xx1 = R * (xx * np.cos(phi) - yy * np.sin(phi))
                    yy1 = R * (xx * np.sin(phi) + yy * np.cos(phi))
                    print(
                        L[i],
                        xx1,
                        yy1,
                        sign * R * zz,
                        m * M,
                        soft * R,
                        u,
                        eta[i],
                        file=file,
                    )


if args.raw:
    x = x0.copy()
    X, rho, P = physical(x)

    ceiling = ref * (1 + 2 * 0.999 * P / (A + np.sqrt(A * A + 4 * C * 0.999 * P)))
    x[4::7] = np.minimum(0, np.log(ceiling / rho))
    print("surface_flattening", flat[-1], flush=True)

    output(x, True)
else:
    output(finish(prepare()))
