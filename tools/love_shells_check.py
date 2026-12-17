#!/usr/bin/env python3

import math
import sys

R = 6371000.0
G = 6.674e-11
PREM = [
    (1221500.0, 13.0885, 0.0, -8.8381, 0.0),
    (3480000.0, 12.5815, -1.2638, -3.6426, -5.5281),
    (5701000.0, 7.9565, -6.4761, 5.5283, -3.0807),
    (5771000.0, 5.3197, -1.4836, 0.0, 0.0),
    (5971000.0, 11.2494, -8.0298, 0.0, 0.0),
    (6151000.0, 7.1089, -3.8045, 0.0, 0.0),
    (6346600.0, 2.6910, 0.6924, 0.0, 0.0),
    (6356000.0, 2.900, 0.0, 0.0, 0.0),
    (6368000.0, 2.600, 0.0, 0.0, 0.0),
    (6371000.0, 1.020, 0.0, 0.0, 0.0),
]


def poly_mass_moment(a, x1, x2, p):

    return 1000.0 * sum(
        a[k] * (x2 ** (k + p + 1) - x1 ** (k + p + 1)) / (k + p + 1) for k in range(4)
    )


def shells(n_per_unit):

    out = []
    x_lo = 0.0
    for r_hi, *a in PREM:
        x_hi = r_hi / R
        m = max(1, int(math.ceil((x_hi - x_lo) * n_per_unit)))
        for i in range(m):
            x1 = x_lo + (x_hi - x_lo) * i / m
            x2 = x_hi if i == m - 1 else x_lo + (x_hi - x_lo) * (i + 1) / m
            rho = 3.0 * poly_mass_moment(a, x1, x2, 2) / (x2**3 - x1**3)
            out.append((x2, rho))
        x_lo = x_hi
    return out


def love(sh, tol=1e-15, max_iter=2000):

    n = len(sh)
    r = [s[0] * R for s in sh]
    rho = [s[1] for s in sh]
    drho = [rho[i] - (rho[i + 1] if i + 1 < n else 0.0) for i in range(n)]
    m_enc, m, r_prev = [], 0.0, 0.0
    for i in range(n):
        m += rho[i] * 4.0 / 3.0 * math.pi * (r[i] ** 3 - r_prev**3)
        r_prev = r[i]
        m_enc.append(m)
    g = [G * m_enc[i] / r[i] ** 2 for i in range(n)]
    f = 4.0 * math.pi * G / 5.0
    c = 1.0
    eps = [c * r[i] / g[i] for i in range(n)]
    for it in range(max_iter):
        q = [f * drho[k] * r[k] * eps[k] for k in range(n)]
        inner = [0.0] * n
        acc = 0.0
        for j in range(n):
            inner[j] = acc
            acc += q[j] * r[j] ** 4
        outer = [0.0] * n
        acc = 0.0
        for j in range(n - 1, -1, -1):
            acc += q[j] / r[j]
            outer[j] = acc
        new = [
            (c * r[j] ** 2 + r[j] ** 2 * outer[j] + inner[j] / r[j] ** 3) / (g[j] * r[j])
            for j in range(n)
        ]
        delta = max(abs(new[j] - eps[j]) / abs(new[j]) for j in range(n))
        eps = new
        if delta < tol:
            break
    v_ind = sum(f * drho[k] * r[k] * eps[k] * r[k] ** 4 for k in range(n)) / R**3
    k2 = v_ind / (c * R**2)
    h2 = g[-1] * R * eps[-1] / (c * R**2)
    c_mom, r_prev = 0.0, 0.0
    for i in range(n):
        c_mom += (8.0 * math.pi / 15.0) * rho[i] * (r[i] ** 5 - r_prev**5)
        r_prev = r[i]
    return k2, h2, m_enc[-1], c_mom / (m_enc[-1] * R**2), n, it + 1


def main():

    k2h, h2h, *_ = love([((i + 1) / 100.0, 5500.0) for i in range(100)])
    print(f"homogeneous_100_shells k2={k2h:.12f} h2={h2h:.12f}")
    ok = abs(k2h - 1.5) < 1e-9 and abs(h2h - 2.5) < 1e-9
    rows = []
    for n in (500, 1000, 2000, 4000, 8000):
        k2, h2, mass, moi, ns, its = love(shells(n))
        rows.append((n, k2, h2))
        print(
            f"N_per_unit={n:5d} shells={ns:5d} k2={k2:.10f} h2={h2:.10f} mass={mass:.6e} moi={moi:.6f} iterations={its}"
        )
    (_, ka, ha), (_, kb, hb) = rows[-2], rows[-1]
    k_ext = kb + (kb - ka) / 3.0
    h_ext = hb + (hb - ha) / 3.0
    _, k0, _ = rows[-3]
    order = math.log2(abs(ka - k0) / abs(kb - ka))
    print(f"observed_order={order:.3f} k2_richardson={k_ext:.10f} h2_richardson={h_ext:.10f}")
    ok = ok and abs(h_ext - 1.0 - k_ext) < 1e-6
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
