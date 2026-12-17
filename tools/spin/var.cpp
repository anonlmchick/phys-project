#include "planetary/prem.hpp"
#include <algorithm>
#include <cmath>
extern "C" void prem_data(int n, double *radii, double *out) {
  for (int i = 0; i < n; i++) {
    auto s = planetary::prem::sample(radii[i]);
    out[3 * i] = s.density;
    out[3 * i + 1] = s.pressure;
    out[3 * i + 2] = s.enclosed_mass;
  }
}
struct K {
  double w, a, b, c, d;
};
inline K kernel(double r, double h) {
  double q = r / h;
  if (q >= 2)
    return {};
  double t = 2 - q, u = 1 / h, norm = u * u * u / M_PI;
  double f = q < 1 ? 1 - q * q * (1.5 - .75 * q) : .25 * t * t * t;
  double g = q < 1 ? 3 - 2.25 * q : .75 * t * t / q;
  double dg = q < 1 ? -2.25 : .75 * (1 - 4 / (q * q));
  return {norm * f, norm * u * u * g, r > 0 ? norm * u * u * u * dg / r : 0,
          -norm * u * u * u * (5 * g + q * dg), norm * u * (q * q * g - 3 * f)};
}
extern "C" void calc_shift(double shift, int n, int k, double omega2, const double *X, double *Y,
                           double *J) {
  const int L = n * 7;
  std::fill(Y, Y + 4 * n, 0.);
  std::fill(J, J + 4 * n * L, 0.);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    for (int a = 0; a < k; a++)
      for (int sign : {-1, 1}) {
        double theta = (2 * a + (sign < 0 ? shift : 0)) * M_PI / k;
        double c = cos(theta), s = sin(theta);
        double T[3][3] = {{c, -s, 0}, {s, c, 0}, {0, 0, double(sign)}};
        {
          auto p = X + 7 * i;
          auto y = Y + 4 * i;
          for (int j = 0; j < n; j++) {
            auto q = X + 7 * j;
            double v[3] = {p[0] - c * q[0] + s * q[1], p[1] - s * q[0] - c * q[1],
                           p[2] - sign * q[2]};
            double r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2], r = sqrt(r2);
            K I = kernel(r, p[4]), H = kernel(r, q[4]);
            double eps = .25 * (p[6] + q[6]), u = 1 / (r2 + eps * eps), g = u * sqrt(u);
            double A = .5 * (p[5] + q[5]), D = I.a + H.a, m = q[3], F = A * D - g,
                   B = A * (I.b + H.b) + 3 * u * g;
            for (int l = 0; l < 4; l++) {
              auto di = J + (4 * i + l) * L + 7 * i;
              auto dj = J + (4 * i + l) * L + 7 * j;
              double dx[3];
              if (l == 3) {
                y[l] += m * I.w;
                dj[3] += I.w;
                di[4] += m * I.d;
                for (int b = 0; b < 3; b++)
                  dx[b] = -m * I.a * v[b];
              } else {
                y[l] += m * v[l] * F;
                dj[3] += v[l] * F;
                di[4] += m * v[l] * A * I.c;
                dj[4] += m * v[l] * A * H.c;
                di[6] += m * v[l] * .75 * eps * u * g;
                dj[6] += m * v[l] * .75 * eps * u * g;
                di[5] += .5 * m * v[l] * D;
                dj[5] += .5 * m * v[l] * D;
                for (int b = 0; b < 3; b++)
                  dx[b] = m * (B * v[l] * v[b] + (l == b ? F : 0));
              }
              for (int b = 0; b < 3; b++) {
                di[b] += dx[b];
                dj[b] -= dx[0] * T[0][b] + dx[1] * T[1][b] + dx[2] * T[2][b];
              }
            }
          }
        }
      }
  }
  for (int i = 0; i < n; i++)
    for (int l = 0; l < 2; l++) {
      Y[4 * i + l] += X[7 * i + l] * omega2;
      J[(4 * i + l) * L + 7 * i + l] += omega2;
    }
}

#include "planetary/materials.hpp"
extern "C" double invert_eos(int layer, double rho, double pressure) {
  auto mat = planetary::baseline_materials[layer < 2 ? 0 : layer < 5 ? 1 : layer == 5 ? 2 : 3].eos;
  double a = 0, b = 1e9;
  for (int i = 0; i < 100; i++) {
    double u = .5 * (a + b);
    if (planetary::eos::evaluate(mat, rho, u).pressure > pressure)
      b = u;
    else
      a = u;
  }
  auto st = planetary::eos::evaluate(mat, rho, b);
  return st.flags == 0 && fabs(st.pressure - pressure) < 1e-9 * pressure ? b : -1.;
}

extern "C" void calc(int n, int k, double omega2, const double *X, double *Y, double *J) {
  calc_shift(0, n, k, omega2, X, Y, J);
}
