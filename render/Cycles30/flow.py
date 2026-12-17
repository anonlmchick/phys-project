import ctypes as ct, sys, os, time, math
from pathlib import Path
import numpy as np
from lens_early import pose_early
from lens_late import pose_late
from timeline import timeline

P = ct.c_void_p
root = Path(__file__).resolve().parent
lib = ct.CDLL(str(root / "nets.so"))
lib.nets.argtypes = [P, P, ct.c_int, ct.c_float, ct.c_int, P, P, P, P]
lib.nets.restype = ct.c_int
track = np.load(root.parent / "Workbench100" / "track.npy")
source = np.load(root.parent / "Workbench100" / "raw.npy", mmap_mode="r")
info = np.load(root.parent / "Workbench100" / "constants.npz")
N = len(info["mass"])
pc = np.column_stack(
    (
        info["mass"],
        info["theia"],
        info["fe"],
        info["layer"],
        np.random.default_rng(119).uniform(-1.0, 1.0, N),
    )
).astype("f4")
random = np.random.default_rng(6547).random((N, 10), dtype="f4")


def pose(frame):
    shot, u, t = timeline(frame)
    j = int(t // 120)
    v = t / 120 - j
    p, q = track[:, j], track[:, j + 1]
    da = (q - track[:, max(0, j - 1)]) / (1 + (j > 0))
    db = (track[:, j + 2] - p) * 0.5
    e, h, c = p + (q - p) * (v * v * (3 - 2 * v)) + v * (1 - v) * ((1 - v) * da - v * db)
    f = pose_early if shot < 6 else pose_late
    eye, rot, angle = f(shot, u, t, e, h, c)
    return shot, u, t, e, h, c, eye, rot, float(angle)


def arrays(t, cut):
    j = int(t // 120)
    f = t / 120 - j
    p = source[j]
    q = source[j + 1]
    a = p + f * (q - p)
    a[:, :3] = (
        p[:, :3]
        + (q[:, :3] - p[:, :3]) * (f * f * (3 - 2 * f))
        + 120 * f * (1 - f) * ((1 - f) * p[:, 3:6] - f * q[:, 3:6])
    )
    v = np.empty((230000, 10), "f4")
    faces = np.empty((460000, 3), "i4")
    nf = ct.c_int()
    cover = np.empty(len(a), "f4")
    nv = lib.nets(
        a.ctypes.data,
        pc.ctypes.data,
        N,
        t,
        cut,
        v.ctypes.data,
        faces.ctypes.data,
        ct.byref(nf),
        cover.ctypes.data,
    )
    if nv < 1 or nf.value == 0:
        raise RuntimeError("mesh capacity")
    return v[:nv], faces[: nf.value], a, cover


def sat(x):
    return np.clip(x, 0.0, 1.0)


def ease(x):
    a = sat(x)
    return a * a * (3.0 - 2.0 * a)


def normalized(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def texcoords(v, earth, theia, clump, t):

    x = v[:, :3].copy()
    b = ease(v[:, 3])
    tide = ease((t - 3050) / 2100)
    m = 1.0 - tide
    E = np.asarray(earth, dtype="f4")
    delta = (theia - earth).astype("f4")
    x -= E
    if m:
        x -= delta[None] * m * b[:, None]
    phi = -0.00007292115 * t - 0.00019 * np.maximum(t - 4200, 0.0)
    a = phi * (1 - m * b)
    s = np.sin(a)
    c = np.cos(a)
    x[:, 0], x[:, 1] = x[:, 0] * c - x[:, 1] * s, x[:, 1] * c + x[:, 0] * s
    if t > 8000:
        local = v[:, :3] - clump
        w = ease((0.62 - np.linalg.norm(local, axis=1)) / 0.23) * ease((t - 8000) / 3000)
        x += ((local * 1.28 + [2.0, 1.0, 4.0]) - x) * w[:, None]
    return x


def ejecta(a, cover, t, cut, eye, rot, angle):
    p = a[:, :3]
    speed = a[:, 3:6]
    delta = p - eye
    axes = delta @ rot.T
    depth = -axes[:, 2]
    active = (
        (cover < 1.045)
        & (depth > 0.22)
        & (depth < 43)
        & (abs(axes[:, 0]) < angle * 0.55 * depth + 0.7)
        & (abs(axes[:, 1]) < angle * 0.32 * depth + 0.7)
    )
    if cut:
        active &= p[:, 2] < -0.005
    ids = np.flatnonzero(active)
    if not len(ids):
        return None
    x = p[ids]
    rnd = random[ids]
    wt = pc[ids]
    dv = speed[ids]
    opacity = ease((1.045 - cover[ids]) / 0.42) * ease((depth[ids] - 0.22) / 0.56)
    rad = np.cbrt(wt[:, 0] * 0.238732 / (3420 + wt[:, 2] * 4350))
    late = ease((t - 5610) / 5200)
    sep = np.linalg.norm(x, axis=1)
    opaque = (1.0 - late) * 0.81 + late * (0.13 + 0.43 * ease((sep - 1.26) / 2.1))
    rad = rad * opacity * opaque
    fwd = normalized(dv)
    side = normalized(np.cross(fwd, rnd[:, 2:5] - 0.5))
    elev = np.cross(fwd, side)
    siblings = 6
    seed = ids[:, None] * np.uint64(41) + np.arange(siblings, dtype="uint64")[None, :]

    def wave(k):
        z = (seed + np.uint64(k) * 4159 + 5849).astype("uint32")
        z = (z ^ (z >> 16)) * np.uint32(0x45D9F3B)
        z = (z ^ (z >> 16)) * np.uint32(0x45D9F3B)
        return (z ^ (z >> 16)).astype("f4") * 2.32830644e-10

    dist = 0.085 + 0.16 * late
    offset = (
        fwd[:, None] * (wave(1)[:, :, None] - 0.5) * 2.3
        + side[:, None] * (wave(2)[:, :, None] - 0.5)
        + elev[:, None] * (wave(3)[:, :, None] - 0.5)
    ) * dist
    offset[:, 0, :] = 0
    centers = (x[:, None] + offset).reshape(-1, 3)
    radii = (
        rad[:, None] * (0.67 + wave(4) * 0.46) * np.array([0.86, 0.47, 0.34, 0.28, 0.2, 0.16])
    ).reshape(-1)
    ang = wave(5) * 6.28318 + t * (0.00045 + 0.0016 * wave(6))
    cs = np.cos(ang)[:, :, None]
    sn = np.sin(ang)[:, :, None]
    b = (side[:, None] * cs + elev[:, None] * sn).reshape(-1, 3)
    c = (elev[:, None] * cs - side[:, None] * sn).reshape(-1, 3)
    d = np.repeat(fwd, siblings, axis=0)
    mat = np.stack([d, b, c], axis=1)

    g = (1 + 5**0.5) / 2
    base = np.asarray(
        [
            [-1, g, 0],
            [1, g, 0],
            [-1, -g, 0],
            [1, -g, 0],
            [0, -1, g],
            [0, 1, g],
            [0, -1, -g],
            [0, 1, -g],
            [g, 0, -1],
            [g, 0, 1],
            [-g, 0, -1],
            [-g, 0, 1],
        ],
        dtype="f4",
    )
    tri = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype="i4",
    )
    shape = (base * np.asarray([0.72, 0.48, 0.428])) @ mat
    shape *= np.stack([0.66 + 0.62 * wave(12 + k).ravel() for k in range(12)], axis=1)[:, :, None]
    vv = (centers[:, None] + shape * radii[:, None, None]).reshape(-1, 3)
    ff = (tri[None] + np.arange(len(centers))[:, None, None] * 12).reshape(-1, 3)
    par = np.repeat(ids, 12 * siblings)
    return vv, ff, par, ids, opacity, fwd, side, elev
