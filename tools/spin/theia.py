import argparse
import numpy as np, ctypes as ct
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.linalg import solve, lstsq
import time

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path, help="Directory containing var.so")
parser.add_argument("--count", type=int, choices=(1000, 2000), default=2000)
parser.add_argument(
    "--reference",
    type=Path,
    help="Regularize each layer against the inertia of a fine Theia seed",
)
parser.add_argument(
    "--radial",
    action="store_true",
    help="Also match equal mass quantiles in each layer",
)
parser.add_argument(
    "--layer-support",
    action="store_true",
    help="Initialize eta per layer from the reference kernel support volumes",
)
args = parser.parse_args()
if args.layer_support and not args.radial:
    parser.error("--layer-support requires --radial")
if args.radial and not args.reference:
    parser.error("--radial requires --reference")
base = args.output

k, seed, n = args.count // 100, (2 if args.count == 1000 else 7), 50
if args.radial:

    seed = 4
if args.layer_support:

    seed = 5
tag = f"theia-{args.count}" + (
    "-support"
    if args.layer_support
    else "-radial" if args.radial else "-matched" if args.reference else ""
)
R = 3390000.0
M = 5.9722e23
G = 6.674e-11
spin = 0.0
D = M / R**3
U = G * M**2 / R**4
omega2 = spin**2 * R**3 / (G * M)
lib = ct.CDLL(str((base / "var.so").resolve()))
ptr = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
lib.calc_shift.argtypes = [ct.c_double, ct.c_int, ct.c_int, ct.c_double, ptr, ptr, ptr]


def theia(r):
    core = r < rc
    den = np.where(core, dc, dm)
    a = np.maximum(rc, r)
    pressure = (4 * np.pi / 3) * dm * (dm * (1 - a * a) / 2 + (dc - dm) * rc**3 * (1 / a - 1))
    pressure += (2 * np.pi / 3) * dc**2 * np.maximum(0, rc**2 - r * r)
    return den, pressure


quota = np.array([0.3, 0.7])
rc = (0.3 / (0.3 + 2.3 * 0.7)) ** (1 / 3)
dm = 0.7 / (4 * np.pi / 3 * (1 - rc**3))
dc = 2.3 * dm
B = np.array([0.0, rc, 1.0])


def generate():
    counts = np.rint(quota * n).astype(int)
    counts[1] = n - counts[0]
    rng = np.random.default_rng(seed)
    rows = []
    for layer, num in enumerate(counts):
        rin, rout = B[layer : layer + 2]
        spacing = (4 * np.pi * (rout**3 - rin**3) / (3 * num * 2 * k)) ** (1 / 3)
        ns = min(num, max(1, round((rout - rin) / spacing)))
        alloc = np.diff(np.linspace(rin, rout, ns + 1) ** 3) / (rout**3 - rin**3) * (num - ns)
        per = 1 + np.floor(alloc).astype(int)
        per[np.argsort(-(alloc % 1))[: num - per.sum()]] += 1
        before = 0
        for half in per:
            radius = np.cbrt(rin**3 + (rout**3 - rin**3) * (before + half / 2) / num)
            before += half
            phase = rng.uniform(0, 2 * np.pi / k)
            for row in range(half):
                rows.append(
                    [
                        layer,
                        radius,
                        np.arcsin((row + 0.5) / half),
                        phase + (row % 2) * np.pi / k,
                    ]
                )
    return np.array(rows)


shell = generate()
L = shell[:, 0].astype(int)
lo = B[L].copy()
hi = B[L + 1].copy()
w = hi - lo
m0 = quota[L] / np.bincount(L)[L] / (2 * k)
r0 = shell[:, 1]
eta0 = np.full(n, 1.35)

if args.reference:
    if args.count != 1000:
        raise ValueError("A 2000-particle reference is used for the coarser body")
    ref = np.loadtxt(args.reference, skiprows=1)
    if ref.shape != (2000, 8) or not np.allclose(ref[:, 4], M / 2000, rtol=1.0e-13, atol=0):
        raise ValueError("Expected equal-mass 2000-particle Theia")
    if (
        np.count_nonzero(ref[:, 0] == 7) != 600
        or np.count_nonzero(ref[:, 0] == 8) != 1400
        or not np.isfinite(ref).all()
    ):
        raise ValueError("Unexpected Theia layers")

    target = []
    for layer in (7, 8):
        xyz = ref[ref[:, 0] == layer, 1:4] / R
        target.extend([(xyz[:, :2] ** 2).sum(axis=1).mean(), (xyz[:, 2] ** 2).mean()])
    target = np.array(target)
    if args.layer_support:

        for layer in (0, 1):
            eta0[L == layer] = np.cbrt(np.mean(ref[ref[:, 0] == 7 + layer, 7] ** 3))
    dmin = 2 ** (1 / 3) * cKDTree(ref[:, 1:4] / R).query(ref[:, 1:4] / R, k=2)[0][:, 1].min()
    if dmin <= 0 or (target <= 0).any():
        raise ValueError("Degenerate reference")


def physical(x):
    r, a, f, l, d, p, e = x.reshape(n, 7).T
    den, pr = theia(np.clip(r, lo + 0.0001 * w, hi - 0.0001 * w))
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

    if args.reference:

        r, a, f = x.reshape(n, 7).T[:3]
        constraints = []
        jacobian = []
        for layer in (0, 1):
            keep = L == layer
            for direction in range(2):
                proj = np.cos(a) ** 2 if direction == 0 else np.sin(a) ** 2
                tilt = (-1 if direction == 0 else 1) * np.sin(2 * a)
                row = np.zeros((n, 7))
                row[keep, 0] = (2 * r * proj)[keep] / keep.sum()
                row[keep, 1] = (r * r * tilt)[keep] / keep.sum()
                jacobian.append(row.ravel())
                constraints.append((r * r * proj)[keep].mean())
        out.append((np.array(constraints) - target) / target * reg * np.sqrt(n))
        jac.append(np.stack(jacobian) / target[:, None] * reg * np.sqrt(n))

        c, s = np.cos(a), np.sin(a)
        for sign in (1, -1):
            phase = f[:, None] - f[None, :] + (np.pi / k if sign == -1 else 0.0)
            phase = (phase + np.pi / k) % (2 * np.pi / k) - np.pi / k
            if sign == 1:
                np.fill_diagonal(phase, 2 * np.pi / k)
            dot = sign * s[:, None] * s[None, :] + c[:, None] * c[None, :] * np.cos(phase)
            dist2 = r[:, None] ** 2 + r[None, :] ** 2 - 2 * r[:, None] * r[None, :] * dot
            ii, jj = np.nonzero(np.triu(dist2 < dmin**2))
            if len(ii):
                dd = np.sqrt(np.maximum(dist2[ii, jj], 1.0e-25))
                row = np.zeros((len(ii), n, 7))
                ij = np.arange(len(ii))
                factor = r[ii] * r[jj] / dd
                for left, right, sgn in ((ii, jj, 1), (jj, ii, -1)):
                    row[ij, left, 0] += (r[left] - r[right] * dot[ii, jj]) / dd
                    row[ij, left, 1] += factor * (
                        s[left] * c[right] * np.cos(phase[ii, jj]) - sign * c[left] * s[right]
                    )
                    row[ij, left, 2] += sgn * factor * c[left] * c[right] * np.sin(phase[ii, jj])
                out.append((dd - dmin) / dmin)
                jac.append(row.reshape(len(ii), -1) / dmin)

    if args.radial:
        for layer in (0, 1):
            order = np.flatnonzero(L == layer)
            order = order[np.argsort(r[order], kind="stable")]
            ref_r = np.sort(np.linalg.norm(ref[ref[:, 0] == layer + 7, 1:4] / R, axis=1))
            target_r = ref_r.reshape(len(order), -1).mean(axis=1)
            mat = np.zeros((len(order), 7 * n))
            mat[np.arange(len(order)), 7 * order] = reg / w[order]
            out.append((r[order] - target_r) * reg / w[order])
            jac.append(mat)

    def diag(j, res, g):
        z = np.zeros((n, 7 * n))
        z[idx, 7 * idx + j] = g
        jac.append(z)
        out.append(res)

    r, a, f, l, d, p, e = x.reshape(n, 7).T
    for j, v, low, high, wt in [
        (0, r, lo + 0.01 * w, hi - 0.01 * w, 0.3 / w),
        (1, a, -1.55, 1.55, 2),
        (3, l, -1.35, 1.35, 1),
        (4, d, -0.041, 0.041, 2),
        (5, p, -0.041, 0.041, 2),
        (6, e, np.log(0.87 / eta0), np.log(2.1 / eta0), 2),
    ]:
        diag(j, (v - np.clip(v, low, high)) * wt, ((v < low) | (v > high)) * wt)
    for j, g in enumerate([4.0, 2.0, 1.0, 1.0, 6.0, 6.0, 1.0]):
        diag(j, (x[j::7] - x0[j::7]) * reg * g, reg * g)
    return np.concatenate(out), np.vstack(jac)


x = x0.copy()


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
    v[3::7] = v[5::7] = 0
    t = v * g
    B = A * v
    C = B @ A.T
    C.flat[:: len(C) + 1] += 1
    return -B.T @ solve(C, b - A @ t, assume_a="pos", check_finite=False) - t


start = time.time()
for reg, its in [(0.1, 40), (0.015, 60), (0.001, 70), (0.00005, 80), (0, 150)]:
    lam = 0.2
    z, j = evaluate(x, reg)
    for it in range(its):
        system = compress(z, j)
        while True:
            step = solve_damped(*system, lam)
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
        if it % 10 == 0:
            print(
                round(time.time() - start, 1),
                reg,
                it,
                z @ z,
                lam,
                abs(z[: 4 * n]).max(),
                flush=True,
            )

        if z @ z < 1e-19:
            break

    print("end", z @ z, flush=True)

nc = 4 * n
for it in range(8):
    z, j = evaluate(x, 0.0)
    z = z[:nc]
    j = j[:nc]
    if max(abs(z)) < 5e-13:
        break
    free = np.tile([0.1, 0.12, 0.12, 0, 0.12, 0, 0.35], n)
    x -= free * lstsq(j * free, z, cond=1e-10, lapack_driver="gelsy")[0]
X, rho, P = physical(x)
z = evaluate(x, 0.0)[0][:nc]
print("max residual", np.max(abs(z)))
r, a, f, l, d, p, e = x.reshape(n, 7).T
if not np.isfinite(x).all() or np.any(r <= lo) or np.any(r >= hi) or max(abs(z)) > 1e-10:
    raise ValueError("unconverged")
lib.invert_eos.argtypes = [ct.c_int, ct.c_double, ct.c_double]
lib.invert_eos.restype = ct.c_double
eta = eta0 * np.exp(e)
if np.any(l != 0) or np.any(p != 0):
    raise ValueError("changed analytic mass or pressure")
rows = []
for i, (xx, yy, zz, m, h, S, soft) in enumerate(X):
    u = lib.invert_eos(2 * int(L[i]), rho[i] * D, P[i] * U)
    if u <= 0:
        raise ValueError((i, rho[i] * D, P[i] * U))
    for j in range(k):
        for sign in (-1, 1):
            phi = (2 * j + (sign < 0)) * np.pi / k
            rows.append(
                [
                    7 + L[i],
                    R * (xx * np.cos(phi) - yy * np.sin(phi)),
                    R * (xx * np.sin(phi) + yy * np.cos(phi)),
                    sign * R * zz,
                    m * M,
                    soft * R,
                    u,
                    eta[i],
                ]
            )
rows = np.asarray(rows)
dist = cKDTree(rows[:, 1:4]).query(rows[:, 1:4], k=2)[0][:, 1]
print(
    "dist",
    np.percentile(dist, [0, 5, 50]),
    "layers",
    np.bincount(L),
    "density",
    np.bincount(L, weights=np.abs(np.expm1(d))) / np.bincount(L),
    "eta",
    np.percentile(eta, [0, 50, 100]),
    "maxdr",
    max(abs(r - r0)),
)
if args.reference:
    if dist.min() < dmin * R * (1.0 - 1.0e-7) or np.max(abs(np.expm1(d))) > 0.05:
        raise ValueError("Inadequate separation or density for the coarser Theia")
    err = (
        np.array(
            [
                v
                for l in (0, 1)
                for v in (
                    (r[L == l] ** 2 * np.cos(a[L == l]) ** 2).mean(),
                    (r[L == l] ** 2 * np.sin(a[L == l]) ** 2).mean(),
                )
            ]
        )
        / target
        - 1
    )
    print("relative layer moment RMS", np.sqrt(np.mean(err**2)))
np.savetxt(
    base / (tag + ".txt"),
    rows,
    fmt=["%d"] + ["%.17g"] * 7,
    header=f"{len(rows)} 0 eta",
    comments="",
)
