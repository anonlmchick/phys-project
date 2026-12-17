import numpy as np


def _unit(vec):
    return vec / np.linalg.norm(vec)


def _frame(x, z, roll):

    y = np.cross(z, x)
    a = np.radians(roll)
    sn, cs = np.sin(a), np.cos(a)
    return np.array([cs * x - sn * y, sn * x + cs * y, z])


def _orbit(azimuth, elevation, roll):
    az, el = np.radians([azimuth, elevation])
    x = np.array([-np.sin(az), np.cos(az), 0.0])
    z = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    return _frame(x, z, roll)


def _pass(axis, sweep, tilt, roll):

    a, b = np.radians([sweep, tilt])
    side = _unit(np.cross(axis, [0.0, 0.0, 1.0]))
    normal = np.cross(side, axis)
    lateral = side * np.cos(a) + normal * np.sin(a)
    z = lateral * np.cos(b) + axis * np.sin(b)
    x = axis * np.cos(b) - lateral * np.sin(b)
    return _frame(x, z, roll)


def _view(rot, target, dist, width, dx=0.0, dy=0.0):
    eye = target + dist * rot[2] + dx * rot[0] + dy * rot[1]
    return eye, rot, width / dist


def pose_early(shot, u, t, e, h, c):

    v = u + 0.36 * u * (1 - u) * (2 * u - 1)
    arch = np.sin(np.pi * v)

    if shot == 1:

        rot = _orbit(-168 + 50 * v, 6 + 7 * v, -13 + 13 * v)
        return _view(rot, e, 4.2 + 1.7 * v, 4.51 + 1.01 * v, 0.45 + 0.57 * v, 0.02 + 0.046 * arch)

    axis = _unit(h - e)
    if shot == 2:

        rot = _pass(axis, 19 + 79 * v, 6 + 29 * v, 2 + 15 * v)
        return _view(
            rot, e + (0.42 + 0.047 * v) * (h - e), 8.8 - 3.2 * v, 6.72 - 2.12 * v, dy=-0.105 * v
        )

    if shot == 3:

        rot = _pass(axis, 100 + 74 * v, -28 + 18 * v, 44 + 13 * v)
        return _view(rot, h, 4.35 - 1.17 * v, 3.63 - 0.42 * v, -0.61 + 0.31 * v, -0.31 + 0.185 * v)

    if shot == 4:

        phase = np.clip((v - 0.32) / 0.68, 0.0, 1.0)
        pull = phase**3 * (10 + phase * (6 * phase - 15))
        rot = _pass(axis, 170 - 88 * v * v, -8 + 46 * v, 17 + 11 * arch - 29 * pull)
        return _view(
            rot,
            e + (0.81 - 0.055 * pull) * axis,
            4.76 - 0.38 * arch + 2.06 * pull,
            3.36 - 0.28 * arch + 2.49 * pull,
            dy=0.04 + 0.05 * arch,
        )

    if shot == 5:

        rot = _orbit(-57 - 72 * v, 72 + 15 * arch + 3 * v, 12 - 39 * v)
        target = np.array([0.62 - 1.27 * v, 0.08 + 0.09 * arch + 0.29 * v**3, 0.0])
        return _view(rot, target, 9.4 - 1.55 * arch, 5.48 - 0.24 * arch + 1.23 * v * v)

    raise ValueError(f"Expected shot 1–5, got {shot}")
