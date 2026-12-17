import math

import numpy as np


def _screen(x, y):

    return np.array([x - 0.5, (0.5 - y) * 9 / 16])


def _place(point, screen, axes, depth, width):
    eye = point + depth * axes[2] - width * (screen @ axes[:2])
    return eye, axes, width / depth


def _orbit(earth, screen, az, el, roll, depth, width):
    a, b, r = np.radians([az, el, roll])
    z = np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
    x = np.array([-math.sin(a), math.cos(a), 0.0])
    y = np.cross(z, x)
    axes = np.array([math.cos(r) * x - math.sin(r) * y, math.sin(r) * x + math.cos(r) * y, z])
    return _place(earth, screen, axes, depth, width)


def _follow(earth, clump, earth_screen, clump_screen, bank, depth, width):

    radius = np.linalg.norm(clump - earth)
    radial = (clump - earth) / radius
    tangent = np.cross([0.0, 0.0, 1.0], radial)
    tangent /= np.linalg.norm(tangent)
    angle = math.radians(bank)
    lateral = math.cos(angle) * tangent + math.sin(angle) * np.cross(radial, tangent)

    a = width * (earth_screen - clump_screen)
    b = width / depth * earth_screen
    A, B, C = 1.0 + b @ b, a @ b, a @ a - radius**2
    s = (math.sqrt(B * B - A * C) - B) / A
    chord = a + b * s
    length = np.linalg.norm(chord)
    cs, sn = chord / length
    z = (s * radial + length * lateral) / radius
    x = (s * lateral - length * radial) / radius
    y = np.cross(z, x)
    axes = np.array([cs * x - sn * y, sn * x + cs * y, z])
    return _place(clump, clump_screen, axes, depth, width)


def pose_late(shot, u, t, e, h, c):

    ease = u * u * (3 - 2 * u)
    v = 0.52 * u + 0.48 * ease if shot != 10 else u + u * u * (1 - u)

    def key(start, end):
        return start + v * (end - start)

    if shot == 6:

        arc = math.sin(math.pi * v)
        return _orbit(
            e,
            _screen(key(0.345, 0.708), key(0.53, 0.51) + 0.032 * arc),
            key(-101, -76),
            key(49, 57) + 24 * arc,
            key(-14, 29),
            key(7.8, 8.8),
            4.9 + 1.2 * v * v + 0.11 * arc,
        )
    if shot == 7:

        return _orbit(
            e,
            _screen(key(0.708, 0.766), key(0.51, 0.414)),
            key(-76, -51),
            key(42, 21),
            key(26, 19),
            key(9.5, 12.0),
            key(6.28, 8.53),
        )
    if shot == 8:

        return _follow(
            e,
            c,
            _screen(key(0.765, 0.72), key(0.415, 0.45)),
            _screen(key(0.285, 0.3), key(0.57, 0.505)),
            key(32, -10),
            key(4.8, 1.98),
            key(4.25, 1.68),
        )
    if shot == 9:

        return _orbit(
            e,
            _screen(key(0.746, 0.733), key(0.55, 0.51)),
            key(-46, 10),
            key(73, 41),
            key(-5, -4),
            key(15.0, 17.0),
            key(12.48, 11.47) + 0.87 * math.sin(math.pi * v),
        )
    if shot == 10:

        return _follow(
            e,
            c,
            _screen(key(0.733, 0.646671), key(0.51, 0.515158)),
            _screen(key(0.152, 0.173987), key(0.424, 0.371289)),
            key(-13, -22.79046),
            key(7.5, 6.293798),
            key(4.38, 2.999132),
        )
    raise ValueError(f"Unknown late shot {shot}")
