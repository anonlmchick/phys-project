from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from classify_impact import G, R, MOON, orbit, classify, check_barrier, measure, fof
from check_t5 import compare, spread, last_hour


class ImpactDiagnostics(unittest.TestCase):
    def test_orbits(self):
        mass = 5.9722e24
        v = np.sqrt(G * mass / (2 * R))
        x = np.zeros((7, 3))
        x[:, 0] = [0, R, 2 * R, 2 * R, 2 * R, 2 * R, 2 * R]
        speed = np.array(
            [
                [0, 0, 0],
                [0, 2 * v, 0],
                [0, v, 0],
                [0, -v, 0],
                [0, 0.5 * v, 0],
                [1.6 * v, 0, 0],
                [0, 1.5 * v, 0],
            ]
        )
        k, r, e, p, h = orbit(x, speed, mass)
        np.testing.assert_array_equal(k, [0, 0, 2, 2, 1, 3, 3])
        np.testing.assert_allclose(p[2:4], [2 * R, 2 * R], rtol=1e-7)
        self.assertLess(h[3], 0)
        self.assertAlmostEqual(p[4] / (2 * R), 1 / 7)
        self.assertEqual(p[5], 0)
        self.assertGreater(e[5], 0)

    def test_fof_strict_edges_and_mass_ranking(self):
        a = np.zeros(5, dtype=[("x", "f8", 3), ("mass", "f8"), ("h", "f8")])
        a["h"] = 1.0
        a["mass"] = [1, 1, 1, 4, 1]
        a["x"][:, 0] = [0, 0.5, 1.0, 2.0, 5.0]
        labels, link = fof(a)
        self.assertEqual(link, 1.0)
        np.testing.assert_array_equal(labels, [1, 1, 1, 0, 2])

    def test_partition_in_moving_frame(self):
        a = np.zeros(
            6,
            dtype=[
                ("x", "f8", 3),
                ("v", "f8", 3),
                ("mass", "f8"),
                ("h", "f8"),
                ("material", "i4"),
                ("body", "i4"),
            ],
        )
        a["mass"] = [3e24, 3e24, 2e20, 3e20, 5e20, 8e20]
        a["x"][:, 0] = R * np.array([-0.01, 0.01, 2, 2.5, 3, 3.5])
        a["v"][:, 1] = [0, 0, np.sqrt(G * 6e24 / (2 * R)), 0, 17000, 200]
        a["v"][5, 0] = -13000
        a["body"][2:4] = 1
        a["material"][2] = 1
        a["h"] = R * 0.1
        for dx, dv in [(0, 0), (8e6, 8e4)]:
            a["x"] += dx
            a["v"] += dv
            info = classify(a)
            np.testing.assert_array_equal(info[5], [0, 0, 2, 1, 3, 3])
            check_barrier(a, info[0], info[5])
            row = measure(0.0, 0.0, a, info)
            self.assertEqual(row["disk_theia_kg"], 2e20)
            self.assertEqual(row["disk_iron_kg"], 2e20)
            self.assertEqual(row["escape_inbound_kg"], 8e20)
            self.assertEqual(row["return_kg"], 3e20)
            self.assertEqual(row["escape_n"], 2)

    def test_threshold(self):
        def row(d, e):
            return dict(t_s=0, disk_kg=d, escape_kg=e)

        def passes(a, b):
            return compare("test", a, b)["within_limits"]

        self.assertTrue(passes(row(8, 8), row(9, 7)))
        self.assertFalse(passes(row(9, 3), row(7, 3)))
        self.assertFalse(passes(row(9, 3), row(9, 4)))
        self.assertFalse(passes(row(4, 0), row(4, 0)))
        self.assertIsNone(spread(0, 0))
        with self.assertRaises(ValueError):
            spread(-1, 3)

    def test_window(self):
        rows = [
            dict(after_contact_s=t, disk_kg=t, escape_kg=MOON) for t in range(39410, 43350, 120)
        ]
        m = last_hour(rows)
        self.assertAlmostEqual(m["disk_kg"], 41400.0)
        self.assertAlmostEqual(m["escape_kg"] / MOON, 1.0)


if __name__ == "__main__":
    unittest.main()
