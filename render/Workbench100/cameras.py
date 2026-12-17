import numpy as np
import math
from timeline import timeline, COUNT
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tracks():
    from archive import State, end
    from scipy.ndimage import gaussian_filter1d

    state = State()
    sat = np.linalg.norm(state.at(end)[:, :3] - [2.895, -4.698, -0.072], axis=1) < 0.39
    assert sat.sum() == 134
    positions = state.m[:, :, :3]
    curves = []
    for keep in [state.theia == 0, state.theia == 1, sat]:

        mean = (
            np.einsum("j,ijk->ik", state.mass[keep].astype(float), positions[:, keep, :])
            / state.mass[keep].sum()
        )
        curves.append(mean)
    curves[2] = gaussian_filter1d(curves[2], 1.9, axis=0, mode="nearest")
    np.save(HERE / "track.npy", np.array(curves))


if __name__ == "__main__":
    tracks()
M = np.load(HERE / "track.npy")


def mix(a, b, v):
    return a + v * (b - a)


def basis(az, el, roll):
    a, b, c = np.radians([az, el, roll])
    z = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    side = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(z, side)
    return np.array([side * np.cos(c) - up * np.sin(c), side * np.sin(c) + up * np.cos(c), z])


def pose(k):
    shot, u, t = timeline(k)
    j = int(t // 120)
    e, h, c = mix(M[:, j], M[:, j + 1], t / 120 - j)
    phi = np.degrees(np.arctan2((c - e)[1], (c - e)[0]))
    v = 0.62 * u + 0.38 * u * u * (3 - 2 * u)

    def key(a, b):
        return mix(a, b, v)

    def view(focus, az, el, roll, dist, width, px=0, py=0):
        rot = basis(az, el, roll)
        target = focus + px * rot[0] + py * rot[1]
        return target + rot[2] * dist, rot, width * 1.0 / dist

    if shot == 1:
        return view(
            e,
            key(-166, -123),
            key(7, 14),
            key(-15, 1),
            key(3.95, 6.0),
            key(3.95, 5.19),
            key(0.46, 0.92),
            key(0.03, 0.015),
        )
    if shot == 2:
        return view(
            mix(e, h, 0.405), key(-86, -53), key(42, 72), key(10, 16), key(10, 7.8), key(7.17, 4.96)
        )
    if shot == 3:
        r = h - e
        normal = r / np.linalg.norm(r)
        tangent = np.cross(normal, [0, 0, 1])
        angle = key(-0.28, 0.26)
        z = tangent * math.cos(angle) + np.array([0, 0, math.sin(angle)])
        x = np.cross(normal, z)
        y = np.cross(z, x)
        roll = key(-0.38, 0.14)
        X = x * math.cos(roll) - y * math.sin(roll)
        Y = x * math.sin(roll) + y * math.cos(roll)
        dist = key(3.7, 2.85)
        return (
            e + normal * (0.505 * np.linalg.norm(r) + 0.29) + X * key(-0.23, 0.27) + z * dist,
            np.array([X, Y, z]),
            key(3.26, 2.8) / dist,
        )
    if shot == 4:
        r = h - e
        tgt = e + r / np.linalg.norm(r) * key(0.55, 0.60)
        return view(
            tgt,
            key(114, 178),
            key(38, 23),
            key(199, 210),
            key(5.7, 5.0),
            3.74 - 0.52 * math.sin(v * math.pi) + 1.24 * v**3,
            0.025,
            0.084 * v * v,
        )
    if shot == 5:
        return view(
            np.array([key(0.56, -0.46), key(0.23, 0.31), 0.0]),
            key(-92, -71),
            key(87, 78),
            key(-8, 13),
            9,
            5.18 + 1.37 * v * v,
        )
    if shot == 6:
        return view(
            np.array([key(0.41, -0.95), 0.23, 0]),
            key(-107, -68),
            key(64, 82),
            key(-17, 17),
            8.2,
            key(4.88, 5.92),
        )
    if shot == 7:
        return view(
            mix(e, c, 0.421),
            key(-90, -51),
            key(55, 21),
            key(12, 21),
            key(9.6, 11.8),
            key(5.7, 8.4),
            0,
            0.04,
        )
    if shot == 8:
        return view(
            c,
            phi + key(29, 16),
            key(4, 8),
            key(-10, 6),
            key(3.75, 2.05),
            key(3.7, 1.84),
            key(0.61, 0.25),
            key(0.085, 0.337),
        )
    if shot == 9:
        return view(
            mix(e, c, 0.365),
            key(-46, 30),
            key(77, 49),
            key(-17, 9),
            key(15.3, 17.1),
            key(10.55, 10.84) + 1.1 * math.sin(v * math.pi),
        )
    if shot == 10:
        return view(
            e,
            phi + key(26, 18),
            key(-12, -8),
            key(4, 13),
            key(13.0, 11.5),
            key(9.0, 5.48),
            key(-1.46, -0.82),
            key(0.16, 0.045),
        )
