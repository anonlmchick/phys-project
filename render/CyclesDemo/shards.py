from functools import lru_cache

import numpy as np

_RE = 6_371_000.0
_RHO0 = np.array([0, 7860, 3500, 2700, 1000, 917, 2700])
_WIDTH = (4.7, 2.8, 4.8, 9.5)
_MAX_FACES = 1_500_000
_FACE_COUNTS = 20 * 4 ** np.arange(5)


def _random(ids, n):

    x = ids.astype(np.uint64)[:, None] + np.uint64(0x9E3779B97F4A7C15) * np.arange(
        1, n + 1, dtype=np.uint64
    )
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((x ^ (x >> 31)) >> 11).astype(float) * 2.0**-53


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _basis(axis, roll):

    x = _unit(axis)
    x[~x.any(axis=1)] = [1, 0, 0]
    up = np.where((abs(x[:, 2:]) < 0.95), [0, 0, 1], [0, 1, 0])
    y = _unit(np.cross(up, x))
    y = y * np.cos(roll[:, None]) + np.cross(x, y) * np.sin(roll[:, None])
    return np.stack((x, y, np.cross(x, y)), axis=1)


@lru_cache(None)
def _ico(level):

    if level == 0:
        phi = (1 + np.sqrt(5)) / 2
        v = np.array(
            [
                (-1, phi, 0),
                (1, phi, 0),
                (-1, -phi, 0),
                (1, -phi, 0),
                (0, -1, phi),
                (0, 1, phi),
                (0, -1, -phi),
                (0, 1, -phi),
                (phi, 0, -1),
                (phi, 0, 1),
                (-phi, 0, -1),
                (-phi, 0, 1),
            ]
        )
        f = np.array(
            [
                (0, 11, 5),
                (0, 5, 1),
                (0, 1, 7),
                (0, 7, 10),
                (0, 10, 11),
                (1, 5, 9),
                (5, 11, 4),
                (11, 10, 2),
                (10, 7, 6),
                (7, 1, 8),
                (3, 9, 4),
                (3, 4, 2),
                (3, 2, 6),
                (3, 6, 8),
                (3, 8, 9),
                (4, 9, 5),
                (2, 4, 11),
                (6, 2, 10),
                (8, 6, 7),
                (9, 8, 1),
            ],
            dtype=np.int32,
        )
        return _unit(v), f
    v, f = _ico(level - 1)
    edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, idx = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    a, b, c = f.T
    d, e, g = (idx.reshape(-1, 3) + len(v)).T
    sub = np.vstack(
        (np.array([a, d, g]).T, np.array([b, e, d]).T, np.array([c, g, e]).T, np.array([d, e, g]).T)
    )
    return np.vstack((v, _unit(v[edges].sum(axis=1)))), sub.astype(np.int32)


def _families(a, shot):

    n = len(a)
    keys = a["id"].astype(np.uint64) << 8
    rnd = _random(keys, 3)
    rho0 = _RHO0[a["material"]]
    volume = a["mass"] / np.maximum(a["rho"], rho0) / _RE**3
    radius = np.cbrt(volume * 3 / (4 * np.pi))
    dilute = np.clip(1 - a["rho"] / rho0, 0, 1)

    heat = np.clip(a["u"] / np.where(a["material"] == 1, 3e6, 7e6), 0, 1)
    count = (5 + 10 * rnd[:, 0] + 7 * dilute + 6 * heat).astype(int)
    count = np.minimum(count, _MAX_FACES // (20 * n))
    parent = np.repeat(np.arange(n), count)
    start = np.cumsum(count) - count
    rank = np.arange(len(parent)) - start[parent]
    child = _random(keys[parent] + rank.astype(np.uint64) + 1, 6)

    slope = 1.1 + 1.25 * rnd[:, 1] - 0.55 * heat
    weight = np.exp(1.7 * child[:, 0] - 3.3 * (rank / count[parent]) ** 2)
    weight *= (rank + 1.0) ** -slope[parent]
    weight /= np.add.reduceat(weight, start)[parent]
    r = radius[parent] * np.cbrt(weight)
    melt = np.clip(heat[parent] + 0.85 * (child[:, 1] - 0.5), 0, 1)

    reach = np.clip(a["h"] / _RE * 0.82, 2.2 * radius, (0.12, 0.20, 0.32, 0.55)[shot - 1])
    flow = _basis(a["v"], (rnd[:, 2] - 0.5) * (0.46 if shot == 4 else 2 * np.pi))
    pos = np.zeros((len(parent), 3))

    for j in range(1, count.max()):
        p = np.flatnonzero(count > j)
        i = start[p] + j
        k = start[p, None] + np.arange(j)
        q = _random(keys[p] + np.uint64(128 + j), 24).reshape(len(p), 8, 3)
        u = 2 * q[..., 0] - 1
        v = np.sqrt(1 - u * u)
        angle = q[..., 1] * (2 * np.pi)
        direction = np.stack((u, 0.77 * v * np.cos(angle), 0.60 * v * np.sin(angle)), axis=2)
        distance = (0.23 + 0.85 * q[..., 2] ** 0.7) * reach[p, None]
        candidate = direction * distance[..., None]
        diff = candidate[:, :, None, :] - pos[k][:, None, :, :]
        gap = np.linalg.norm(diff, axis=-1) - 1.20 * (r[k] + r[i, None])[:, None, :]
        choice = np.minimum(gap.min(axis=-1), 0).argmax(axis=1)
        pos[i] = candidate[np.arange(len(p)), choice]
    pos -= np.add.reduceat(pos * weight[:, None], start, axis=0)[parent]
    centers = a["x"][parent] / _RE + np.einsum("ni,nij->nj", pos, flow[parent])
    axis = _unit(child[:, 2:5] - 0.5) + 0.8 * melt[:, None] * flow[parent, 0]
    rotation = _basis(axis, 2 * np.pi * child[:, 5])
    return parent, centers, r, melt, rotation, keys[parent] + rank.astype(np.uint64) + 64


def _levels(r, shot, detail):

    threshold = np.sqrt(_FACE_COUNTS[1:] / 8) * (_WIDTH[shot - 1] / 4300)
    child, level = np.nonzero(r[:, None] * detail > threshold)
    cost = np.diff(_FACE_COUNTS)[level]
    budget = _MAX_FACES - len(r) * _FACE_COUNTS[0]
    if cost.sum() > budget:
        priority = r[child] / threshold[level]
        order = np.argsort(-priority, kind="stable")
        fits = np.cumsum(cost[order]) <= budget
        child = child[order[fits]]
    return np.bincount(child, minlength=len(r))


def _shape(v, faces, ids, melt, radii):

    q = _random(ids, 12)[:, :, None]
    x, y, z = v.T
    liquid = melt[:, None]
    phase = 2 * np.pi * q[:, 0]
    broad = np.sin(x * 3.2 + phase + 1.4 * y) * np.cos(3.6 * z + 5 * q[:, 1])
    ridge = np.sin(7 * y + 4 * z + 2.8 * broad + phase) * np.cos(6 * x - phase)
    grain = np.sin(17 * (x + 0.4 * z) + 3 * ridge) * np.cos(15 * y + phase)
    lobes = 1 + 0.22 * broad + (0.13 - 0.07 * liquid) * ridge

    planes = np.maximum.reduce(
        [
            (x + 0.38 * y) / (0.54 + 0.57 * q[:, 2]),
            (-x + 0.42 * z) / (0.56 + 0.58 * q[:, 3]),
            (y - 0.33 * z) / (0.55 + 0.52 * q[:, 4]),
            (-y - 0.34 * x) / (0.58 + 0.53 * q[:, 5]),
            (z - 0.29 * x) / (0.62 + 0.47 * q[:, 6]),
            (-z + 0.47 * y) / (0.52 + 0.58 * q[:, 7]),
            (0.50 * x - 0.73 * y + 0.52 * z) / (0.50 + 0.64 * q[:, 8]),
        ]
    )
    rock = np.minimum(lobes, 1 / planes)
    radial = rock + liquid**2 * (lobes - rock) + (0.052 - 0.038 * liquid) * grain
    stretch = np.stack(
        (
            1.03 + 0.72 * q[:, 9] ** 2,
            0.76 + 0.30 * q[:, 10],
            0.46 + 0.43 * q[:, 11] + 0.17 * liquid,
        ),
        axis=2,
    )
    xyz = radial[..., None] * v * stretch

    a, b, c = (xyz[:, f] for f in faces.T)
    six = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
    total = six.sum(axis=1)
    centroid = np.einsum("ij,ijk->ik", six, a + b + c) / (4 * total[:, None])
    scale = radii * np.cbrt(8 * np.pi / total)
    return (xyz - centroid[:, None, :]) * scale[:, None, None]


def build(a, covered, shot, detail=1.0, apparent_radius=None):

    if shot not in (1, 2, 3, 4) or not np.isfinite(detail) or detail < 0:
        raise ValueError("Expected shot 1..4 and nonnegative finite detail")
    covered = np.asarray(covered, dtype=bool)
    if covered.shape != (len(a),):
        raise ValueError("Expected one coverage flag per particle")
    take = (~covered) & (a["active"] != 0)
    a = a[take]
    if not len(a):
        return dict(
            verts=np.empty((0, 3), np.float32),
            faces=np.empty((0, 3), np.int32),
            **{k: np.empty(0, np.float32) for k in ("u", "rho", "theia", "iron")},
        )
    parent, centers, r, melt, rotation, keys = _families(a, shot)

    if apparent_radius is not None:
        r *= np.asarray(apparent_radius)[take][parent]
    levels = _levels(r, shot, detail)
    nf = int(_FACE_COUNTS[levels].sum())
    nv = nf // 2 + 2 * len(r)
    verts = np.empty((nv, 3), np.float32)
    faces = np.empty((nf, 3), np.int32)
    source = np.empty(nv, np.int32)
    vi = fi = 0
    for level in np.unique(levels):
        ix = np.flatnonzero(levels == level)
        v, f = _ico(int(level))
        batch = max(1, 65536 // len(f))
        for start in range(0, len(ix), batch):
            i = ix[start : start + batch]
            xyz = _shape(v, f, keys[i], melt[i], r[i]) @ rotation[i] + centers[i, None]
            end = vi + len(i) * len(v)
            verts[vi:end] = xyz.reshape(-1, 3)
            source[vi:end] = np.repeat(parent[i], len(v))
            offsets = np.arange(vi, end, len(v), dtype=np.int32)
            triangles = (f + offsets[:, None, None]).reshape(-1, 3)
            faces[fi : fi + len(triangles)] = triangles
            fi += len(triangles)
            vi = end
    return dict(
        verts=verts,
        faces=faces,
        u=a["u"][source].astype(np.float32),
        rho=a["rho"][source].astype(np.float32),
        theia=(a["body"][source] == 1).astype(np.float32),
        iron=(a["material"][source] == 1).astype(np.float32),
    )
