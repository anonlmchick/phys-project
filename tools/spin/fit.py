import numpy as np, ctypes as ct, sys

from pathlib import Path

base = Path(sys.argv[1])
lib = ct.CDLL(str((base / "var.so").resolve()))
ptr = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
lib.calc_shift.argtypes = [ct.c_double, ct.c_int, ct.c_int, ct.c_double, ptr, ptr, ptr]
lib.prem_data.argtypes = [ct.c_int, ptr, ptr]
R = 6371000.0
M = 5.9722e24
G = 6.674e-11
spin = 7.292115e-5
D = M / R**3
U = G * M * M / R**4
omega2 = spin**2 * R**3 / (G * M)


def prem(r):
    z = np.empty((len(r), 3))
    lib.prem_data(len(r), np.ascontiguousarray(r * R), z)
    return z / np.array([D, U, M])


B = np.array([0, 1221500, 3480000, 5701000, 5961000, 6346600, 6368000, 6371000]) / R
tab = np.unique(
    np.r_[
        np.linspace(0.0, 1.0, 6372),
        B[1:-1],
        B[1:-1] - 1e-10,
        5971000 / R,
        6151000 / R,
        5771000 / R,
        6356000 / R,
    ]
)
table = prem(tab)
fm = prem(B)[:, 2]
fm /= fm[-1]
dm = np.diff(fm)

quota = dm.copy()
quota[5] = np.diff(prem(B)[:, 2])[5]
quota[2] += 1 - quota.sum()

k = int(sys.argv[2])
seed = int(sys.argv[3])
n = int(sys.argv[4])
tag = sys.argv[5]
num = np.maximum(1, np.rint(dm * n).astype(int))
num[2] += n - sum(num)
L = np.repeat(np.arange(7), num)

saved = None
explicit_layers = False
resolution = None
phase = 0.0
shells = False
if len(sys.argv) > 6 and sys.argv[6] != "--refit":
    with open(sys.argv[6]) as fp:
        phase = float(fp.readline().strip() == "# stagger-equator")
        shells = fp.readline().strip() == "# spheroidal-shells"
    if shells and "--refit" in sys.argv:
        raise ValueError("use shells.py to recompute the constrained shell model")
    saved = np.loadtxt(sys.argv[6], ndmin=2)
    if saved.shape == (n, 9):
        resolution = saved[:, 8].copy()
        if not np.all(np.isfinite(resolution) & (resolution > 0)):
            raise ValueError("invalid SPH resolution")
        saved = saved[:, :8]
    if saved.shape == (n, 8):
        L = saved[:, 7].astype(int)
        if np.any((L < 0) | (L > 6) | (L != saved[:, 7])):
            raise ValueError("bad orbit layer")
        num = np.bincount(L, minlength=7)
        if np.any(num == 0):
            raise ValueError("missing Earth layer")
        saved = saved[:, :7]
        explicit_layers = True
lo = B[L]
hi = B[L + 1]
lo[L == 4] = 5972000 / R
lo[L == 5] = 6356100 / R
if not shells:
    hi[L == 3] = (5960000 if explicit_layers else 5770500) / R
w = hi - lo
H = np.eye(7)[L].T
m0 = dm[L] / num[L] / (2 * k)
if shells:

    U = G * M**2 / R**4
    table = prem(tab)
    shell_mass = prem(B)[:, 2]
    quota = np.diff(shell_mass) / shell_mass[-1]
    quota[5] = np.diff(shell_mass)[5]
    quota[2] += 1 - sum(quota)
    m0 = quota[L] / num[L] / (2 * k)
r0 = np.interp(
    np.concatenate([fm[j] + (np.arange(c) + 0.5) * dm[j] / c for j, c in enumerate(num)]),
    table[:, 2] / table[-1, 2],
    tab,
)
rng = np.random.default_rng(seed)
a0 = np.arcsin(rng.uniform(0.03, 0.97, n))
ph0 = rng.uniform(0, 2 * np.pi / k, n)
A = np.array([128, 128, 131, 131, 131, 26.7, 20])[L] * 1e9 / U
C = np.array([105, 105, 49, 49, 49, 26.7, 10])[L] * 1e9 / U
ref = np.array([7860, 7860, 3500, 3500, 3500, 2700, 1000])[L] / D


def physical(x):
    r, a, f, l, d, p, soft = x.reshape(-1, 7).T
    rad = np.clip(r, lo + 0.0001 * w, hi - 0.0001 * w)
    den = np.interp(rad, tab, table[:, 0])
    if shells and n == 250:
        for boundary in (5771000.0, 6151000.0):
            edges = np.array([boundary - 3000, boundary + 3000]) / R
            sel = (rad > edges[0]) & (rad < edges[1])
            den[sel] = np.interp(rad[sel], edges, np.interp(edges, tab, table[:, 0]))
    elif explicit_layers and not shells:

        zone = (L == 4) & (rad > 6149000 / R) & (rad < 6153000 / R)
        edges = np.array([6149000, 6153000]) / R
        den[zone] = np.interp(rad[zone], edges, np.interp(edges, tab, table[:, 0]))
    pr = np.interp(rad, tab, table[:, 1])
    m = m0 * np.exp(l)
    rho = den * np.exp(d)
    P = pr * np.exp(p)
    h = (1.2 if resolution is None else resolution) * (m / rho) ** (1 / 3)
    X = np.column_stack(
        [
            r * np.cos(a) * np.cos(f),
            r * np.cos(a) * np.sin(f),
            r * np.sin(a),
            m,
            h,
            P / rho**2,
            h * np.exp(soft),
        ]
    )
    return X, rho, P


anchors = {}


def evaluate(x, stiff, reg):
    r, a, f, l, d, p, soft = x.reshape(-1, 7).T
    X, rho, P = physical(x)
    m = X[:, 3]
    y = np.empty((n, 4))
    J = np.empty((n, 4, n, 7))
    lib.calc_shift(phase, n, k, omega2, X, y, J)
    E = 1e-7

    def deriv(j):
        u = x.copy()
        u[j::7] += E
        T, b, c = physical(u)
        return np.column_stack((T - X, b - rho, c - P)) / E

    der = np.stack([deriv(j) for j in range(7)], axis=2)
    J = (J.reshape(-1, n, 7).transpose(1, 0, 2) @ der[:, :7]).transpose(1, 0, 2).reshape(n, 4, n, 7)
    idx = np.arange(n)
    J[idx, 3, idx, :] -= der[:, 7]
    y[:, 3] -= rho
    J[idx, 3, idx, :] -= (y[:, 3] / rho)[:, None] * der[:, 7]
    scale = np.ones((n, 4)) * stiff
    scale[:, 3] *= 4 / rho

    out = [(y * scale).ravel()]
    jac = [(J * scale[:, :, None, None]).reshape(-1, n * 7)]

    def diagonal(j, v, t):
        out.append(np.broadcast_to(v, (n,)))
        z = np.zeros((n, n * 7))
        z[idx, idx * 7 + j] = t
        jac.append(z)

    def aggregate(H, m, wt):
        z = np.zeros((len(H), n * 7))
        z[:, 3::7] = H * m * wt
        jac.append(z)
        out.append((H @ m - 1) * wt)

    weights = H / dm[:, None] * m * 2 * k
    dev = weights.sum(1) - 1
    delta = np.array([0.15, 0.075, 0.075, 0.16, 0.18, 0.23, 0.23])
    out.append(0.4 * (dev - np.clip(dev, -delta, delta)))
    z = np.zeros((7, n, 7))
    z[:, :, 3] = 0.4 * weights * (abs(dev) > delta)[:, None]
    jac.append(z.reshape(7, -1))
    I = 2 * k * m * (r * np.cos(a)) ** 2
    z = np.zeros((n, 7))
    z[:, 0] = 2 * I / r
    z[:, 1] = -2 * np.tan(a) * I
    z[:, 3] = I
    out.append(np.array([(I.sum() - np.clip(I.sum(), 0.32, 0.342)) * 3]))
    jac.append(3 * z.reshape(1, -1) * (not 0.32 <= I.sum() <= 0.342))
    aggregate(np.ones((1, n)), m * 2 * k, 15 * stiff)
    for slot, val, Q in [(4, d, rho), (5, p, P)]:
        q = Q * np.exp(-val)
        wt = H * m * q
        err = np.exp(val) - 1
        norm = np.sqrt(err**2 + 1e-7)
        den = wt.sum(axis=1)
        mean = wt @ norm / den
        mask = mean > 0.046
        z = np.zeros((7, n, 7))
        z[:, :, slot] = wt * (err * np.exp(val) / norm)
        z[:, :, 3] = wt * (norm - mean[:, None])
        z[:, :, 0] = z[:, :, 3] * (der[:, slot + 3, 0] / Q)
        jac.append(z.reshape(7, -1) * (mask * 10 / den)[:, None])
        out.append(10 * np.maximum(mean - 0.046, 0))
    if resolution is not None:

        independent = np.array([0, 1, 3, 4, 5, 6])
        aggregate(H[independent] / quota[independent, None], m * 2 * k, 15 * stiff)

    for layer in (1, 2):
        ids = np.flatnonzero(L == layer)
        dist = np.minimum(r - lo, hi - r) - 2.02 * X[:, 4]
        if layer not in anchors:
            anchors[layer] = ids[np.argmax(dist[ids])]
        b = anchors[layer]
        for sign in [1, -1]:
            margin = (r[b] - lo[b] if sign == 1 else hi[b] - r[b]) - 2.04 * X[b, 4]
            z = np.zeros((n, 7))
            z[b, :] = -2.04 * der[b, 4]
            z[b, 0] += sign
            out.append(np.array([min(0, margin) * 0.5]))
            jac.append((z * (margin < 0) * 0.5).reshape(1, -1))
        for slot in (4, 5):
            z = np.zeros((n, 7))
            z[b, slot] = 1
            value = x[b * 7 + slot]
            out.append(np.array([value - np.clip(value, -0.037, 0.037)]))
            jac.append((z * (abs(value) > 0.037)).reshape(1, -1))

    from scipy.spatial import cKDTree

    images = []
    trans = []
    for turn in [0, 1, -1]:
        for sign in [1, -1]:
            theta = (2 * turn + (phase if sign < 0 else 0)) * np.pi / k
            mat = np.array(
                [
                    [np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0],
                    [0, 0, sign],
                ]
            )
            images.append(X[:, :3] @ mat.T)
            trans.append(mat)
    rr = np.vstack(images)
    pairs = cKDTree(X[:, :3]).sparse_distance_matrix(cKDTree(rr), 0.4, output_type="coo_matrix")
    i, ix = pairs.row, pairs.col
    b = ix % n
    gap = 0.12 * (X[i, 4] + X[b, 4]) * 0.5
    active = (i != ix) & (pairs.data < gap)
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
    z[ii, i] = np.einsum("ni,nij->nj", normal, der[i, :3]) - 0.06 * der[i, 4]
    z[ii, b] -= (
        np.einsum("ni,nij,njk->nk", normal, np.array(trans)[ix // n], der[b, :3]) + 0.06 * der[b, 4]
    )
    out.append((dist - gap) * 0.2)
    jac.append(z.reshape(count, n * 7) * 0.2)
    mu = rho / ref - 1
    cold = (A * mu + C * mu**2 - P + 0.0001) / A
    z = np.zeros((n, n, 7))
    z[idx, idx] = (((A + 2 * C * mu) / ref)[:, None] * der[:, 7] - der[:, 8]) / A[:, None]
    jac.append(z.reshape(n, -1) * (cold > 0)[:, None] * 15 * stiff)
    out.append(np.maximum(cold, 0) * 15 * stiff)
    for j, t, b, h, wt in [
        (6, soft, -0.68, 0.68, 0.5),
        (0, r, lo + 0.015 * w, hi - 0.015 * w, 0.2 / w),
        (1, a, 0.005, 1.56, 1),
        (3, l, -3.2, 1.8, 1),
        (4, d, -0.28, 0.28, 1),
        (5, p, -0.28, 0.28, 1),
    ]:
        diagonal(
            j,
            (t - np.clip(t, b, h)) * wt * 6 * stiff,
            ((t < b) | (t > h)) * wt * 6 * stiff,
        )
    diagonal(6, soft * reg, reg)
    diagonal(0, (r - r0) * reg * 0.2, reg * 0.2)
    diagonal(3, l * reg * 0.03, reg * 0.03)
    diagonal(4, d * reg, reg)
    diagonal(5, p * reg, reg)
    return np.concatenate(out), np.vstack(jac)


def report(x):
    X, rho, P = physical(x)
    y = np.empty((n, 4))
    J = np.empty((n, 4, n, 7))
    lib.calc_shift(phase, n, k, omega2, X, y, J)
    print(
        "max force residual",
        abs(y[:, :3]).max(),
        "max density residual",
        abs(y[:, 3] / rho - 1).max(),
        "mass",
        2 * k * sum(X[:, 3]),
        flush=True,
    )


x = np.column_stack([np.clip(r0, lo + 0.02 * w, hi - 0.02 * w), a0, ph0, np.zeros((n, 4))]).ravel()
if len(sys.argv) > 6 and sys.argv[6] != "--refit":
    x = saved.ravel()
    if x.shape != (7 * n,):
        raise ValueError("incompatible orbit vector")

if "--refit" in sys.argv:
    from scipy.linalg import solve

    Y = np.eye(n * 7)
    for reg, its in [(0, 250), (0, 500), (0, 600)]:
        lam = 0.1
        z, j = evaluate(x, 1, reg)
        for it in range(its):
            H0 = j.T @ j
            grad = j.T @ z
            while True:
                step = solve(H0 + lam * Y, -grad, assume_a="pos", check_finite=False)
                if np.max(abs(step)) < 1:
                    Z, J = evaluate(x + step, 1, reg)
                    if Z @ Z < z @ z:
                        break
                lam *= 5
                if lam > 1e15:
                    break
            if lam > 1e15:
                break
            x += step
            z, j = Z, J
            lam = max(lam * 0.60, 1.0e-10)
            if z @ z < 1e-22:
                break
            if it % 50 == 0:
                print(reg, it, z @ z, lam, flush=True)
        print(reg, it, z @ z, lam)
        report(x)
        rows = x.reshape(-1, 7)
        np.savetxt(
            base / (tag + ".orbits"),
            (
                np.column_stack((rows, L, resolution))
                if resolution is not None
                else (np.column_stack((rows, L)) if explicit_layers else rows)
            ),
            header="stagger-equator" if phase else "",
        )

from scipy.linalg import lstsq

for _ in range(5):
    z, j = evaluate(x, 1, 0)
    take = np.r_[0 : 4 * n, 4 * n + 8]
    if resolution is not None:

        take = np.r_[take, 4 * n + 23 : 4 * n + 29]
    if explicit_layers and max(abs(z[take])) < (1e-11 if resolution is not None else 5e-13):
        break
    x += lstsq(j[take], -z[take], cond=1e-9, lapack_driver="gelsy")[0]
report(x)
check, _ = evaluate(x, 1, 0)
if max(abs(check[: 4 * n])) > 1e-10 or abs(check[4 * n + 8]) > 1e-10:
    raise ValueError("unconverged equilibrium, do not export")
X, rho, P = physical(x)
lib.invert_eos.argtypes = [ct.c_int, ct.c_double, ct.c_double]
lib.invert_eos.restype = ct.c_double
with (base / (tag + ".txt")).open("w") as file:
    if resolution is None:
        print(n * k * 2, spin, file=file)
    else:
        reference = np.diff(prem(B)[:, 2])[5]
        if abs(2 * k * X[L == 5, 3].sum() / reference - 1) > 0.005:
            raise ValueError("crust mass differs from PREM by more than 0.5%")
        print(n * k * 2, spin, "eta", file=file)
    for i, (xx, yy, zz, m, h, S, soft) in enumerate(X):
        u = lib.invert_eos(int(L[i]), rho[i] * D, P[i] * U)
        if u <= 0:
            raise ValueError((i, L[i], rho[i] * D, P[i] * U))
        for j in range(k):
            for sign in [-1, 1]:
                f = (2 * j + (phase if sign < 0 else 0)) * np.pi / k
                a = R * (xx * np.cos(f) - yy * np.sin(f))
                b = R * (xx * np.sin(f) + yy * np.cos(f))
                print(
                    L[i],
                    a,
                    b,
                    sign * R * zz,
                    m * M,
                    soft * R,
                    u,
                    *([] if resolution is None else [resolution[i]]),
                    file=file
                )
