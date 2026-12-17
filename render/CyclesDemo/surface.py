import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

R = 6371000.0


def _groups(x):

    i, j = cKDTree(x).query_pairs(0.135, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(len(x), len(x)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    for label in np.argsort(-sizes):
        if sizes[label] < 6:
            break
        yield np.flatnonzero(labels == label)


def _splat(points, shape):

    base = np.floor(points).astype(np.int32)
    frac = points - base
    offset = np.indices((2, 2, 2)).reshape(3, 8).T
    w = np.where(offset[:, None], frac, 1 - frac).prod(axis=2)
    ix = np.ravel_multi_index((base + offset[:, None]).transpose(2, 0, 1), shape)

    def field(values, sigma):
        grid = np.zeros(shape, dtype=np.float32)
        np.add.at(grid.ravel(), ix, w * values)
        ndi.gaussian_filter(grid, sigma, mode="constant", output=grid)
        return grid

    return field


def _double(values):

    for axis in range(3):
        a = values.swapaxes(0, axis)
        b = np.empty((2 * len(a) - 1, *a.shape[1:]), dtype=np.float32)
        b[::2] = a
        b[3:-2:2] = ((a[1:-2] + a[2:-1]) * 9 - (a[:-3] + a[3:])) * (1 / 16)
        b[1] = (a[0] + a[1]) * 0.5
        b[-2] = (a[-2] + a[-1]) * 0.5
        values = b.swapaxes(0, axis)
    return np.ascontiguousarray(values)


def _relax(v, f):

    i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
    A = coo_matrix((np.ones(len(i), dtype=np.float32), (i, j)), shape=(len(v), len(v))).tocsr()
    inv = (1 / np.maximum(1, np.diff(A.indptr))).astype(np.float32)[:, None]
    for _ in range(3):
        v += 0.55 * (inv * (A @ v) - v)

    _, labels = connected_components(A, directed=False)
    keep = np.bincount(labels)[labels] >= 64
    if keep.all():
        return v, f
    remap = keep.cumsum(dtype=np.int32) - 1
    return v[keep], remap[f[keep[f[:, 0]]]]


def _surface(a, x, shot, spacing):
    if len(a) < 500:

        if np.median(a["rho"]) < 700:
            return
        sigma, level = (0.049, 930.0) if len(a) >= 40 else (0.042, 990.0)
    elif shot == 1:

        sigma, level = (0.135, 1760.0) if len(a) > 5000 else (0.10, 1310.0)
    elif shot == 4:
        sigma, level = 0.098, 1180.0
    else:
        sigma, level = 0.065, 1030.0

    dx = 2 * spacing
    start = x.min(0) - 2.6 * sigma - 2 * dx
    points = (x - start) / dx
    shape = np.ceil(points.max(0) + 2.6 * sigma / dx + 3).astype(int)
    field = _splat(points, shape)
    density = a["mass"] / (dx * R) ** 3
    g = field(density, sigma / dx)
    if g.max() < level:
        return

    inside = ndi.binary_fill_holes(g >= level)
    labels, n = ndi.label(inside)
    if n > 1:
        keep = np.bincount(labels.ravel()) * dx**3 >= 0.0009
        keep[0] = False
        inside = keep[labels]
        if not inside.any():
            return
        g[~ndi.binary_dilation(inside, iterations=2)] = 0

    g[inside & (g < level)] = 1.2 * level

    covered = ndi.map_coordinates(g, points.T, order=1) >= level * 0.83
    v, f, _, _ = marching_cubes(
        _double(g), level, gradient_direction="ascent", allow_degenerate=False
    )
    v *= 0.5
    v, f = _relax(v, f)
    if not len(v):
        return

    width = 0.052 if len(a) >= 500 else 0.044

    def sample(values):
        return ndi.map_coordinates(field(density * values, width / dx), v.T, order=1)

    weights = np.maximum(sample(1.0), np.finfo(np.float32).tiny)
    attrs = [sample(q) / weights for q in (a["u"], a["rho"], a["body"] == 1, a["material"] == 1)]
    v[:] = start + dx * v
    return v, f, *attrs, covered


def build(a, shot, detail=1.0):

    if shot not in (1, 2, 3, 4) or not np.isfinite(detail) or detail <= 0:
        raise ValueError("Expected a shot in 1..4 and positive, finite detail.")
    active = np.flatnonzero(a["active"])
    x = a["x"][active] / R
    covered = np.zeros(len(a), dtype=bool)
    detail = min(1.0, max(0.4, detail))
    parts = []
    offset = 0
    for k in _groups(x):
        spacing = (0.0095 if len(k) >= 500 else 0.0055) / detail
        part = _surface(a[active[k]], x[k], shot, spacing)
        if part is None:
            continue
        v, f, *attrs, mask = part
        covered[active[k]] = mask
        parts.append((v, f + offset, *attrs))
        offset += len(v)

    out = dict(covered=covered)
    for i, name in enumerate(("verts", "faces", "u", "rho", "theia", "iron")):
        dtype = np.int32 if i == 1 else np.float32
        values = (
            np.concatenate([p[i] for p in parts]) if parts else np.empty((0, 3) if i < 2 else 0)
        )
        out[name] = np.ascontiguousarray(values, dtype=dtype)
    return out
