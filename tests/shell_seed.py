import math
import sys
from pathlib import Path


def check(root, n, repeat):
    table = root / f"earth-{n}.txt"
    orbit = table.with_suffix(".orbits")
    lines = orbit.read_text().splitlines()
    if lines[:2] != ["# stagger-equator", "# spheroidal-shells"]:
        raise ValueError("unexpected orbit convention")
    rows = [list(map(float, line.split())) for line in lines[2:]]
    if len(rows) * repeat != n:
        raise ValueError("incomplete orbit set")
    masses = {}
    with table.open() as stream:
        count, spin, marker = stream.readline().split()
        if int(count) != n or float(spin) != 7.292115e-5 or marker != "eta":
            raise ValueError("invalid rotating seed header")
        for row in rows:
            r, lat, phi, log_mass, log_rho, log_p, log_soft, layer, eta = row
            if log_p != 0 or log_soft != 0 or (n == 20000 and log_mass != 0):
                raise ValueError("unexpected fitted pressure, softening or mass")
            for _ in range(repeat):
                group, x, y, z, mass, h, u, actual = map(float, stream.readline().split())
                if not (group == layer and eta == actual and min(eta, mass, h, u) > 0):
                    raise ValueError("inconsistent particle")
                if not math.isclose(math.hypot(x, y, z), r * 6371000.0, rel_tol=1e-12):
                    raise ValueError("radius mismatch")
                if n == 20000 and mass != masses.setdefault(group, mass):
                    raise ValueError("unequal masses within a 20k layer")
        if stream.read().strip():
            raise ValueError("extra particles")


if __name__ == "__main__":
    check(Path(sys.argv[1]), 10000, 50)
    check(Path(sys.argv[1]), 20000, 80)
