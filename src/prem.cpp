#include "planetary/prem.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace planetary::prem {

namespace {

struct Poly {
  double r_hi;
  double a0, a1, a2, a3;
};

constexpr Poly polys[] = {{1221500.0, 13.0885, 0.0, -8.8381, 0.0},
                          {3480000.0, 12.5815, -1.2638, -3.6426, -5.5281},
                          {5701000.0, 7.9565, -6.4761, 5.5283, -3.0807},
                          {5771000.0, 5.3197, -1.4836, 0.0, 0.0},
                          {5971000.0, 11.2494, -8.0298, 0.0, 0.0},
                          {6151000.0, 7.1089, -3.8045, 0.0, 0.0},
                          {6346600.0, 2.6910, 0.6924, 0.0, 0.0},
                          {6356000.0, 2.900, 0.0, 0.0, 0.0},
                          {6368000.0, 2.600, 0.0, 0.0, 0.0},
                          {6371000.0, 1.020, 0.0, 0.0, 0.0}};

constexpr std::size_t n_polys = sizeof(polys) / sizeof(polys[0]);
constexpr double R = radius_m;

double density_at(double r) {
  for (const auto &p : polys) {
    if (r < p.r_hi) {
      double x = r / R;
      return 1000.0 * (p.a0 + x * (p.a1 + x * (p.a2 + x * p.a3)));
    }
  }
  return 1020.0;
}

Layer layer_at(double r) {
  if (r < 1221500.0)
    return Layer::inner_core;
  if (r < 3480000.0)
    return Layer::outer_core;
  if (r < 5701000.0)
    return Layer::lower_mantle;
  if (r < 5961000.0)
    return Layer::transition;
  if (r < 6346600.0)
    return Layer::upper_mantle;
  if (r < 6368000.0)
    return Layer::crust;
  return Layer::ocean;
}

double mass_enclosed(double r) {
  double M = 0.0;
  double r_prev = 0.0;
  for (const auto &p : polys) {
    double r_hi = std::min(r, p.r_hi);
    if (r_hi <= r_prev)
      break;
    double x1 = r_prev / R;
    double x2 = r_hi / R;
    double integral = 0.0;
    double a[4] = {p.a0, p.a1, p.a2, p.a3};
    for (int k = 0; k < 4; ++k) {
      integral += a[k] * (std::pow(x2, k + 3) - std::pow(x1, k + 3)) / (k + 3);
    }
    M += 4.0 * std::numbers::pi * std::pow(R, 3) * 1000.0 * integral;
    r_prev = p.r_hi;
    if (r <= p.r_hi)
      break;
  }
  return M;
}

double axial_moment_integral(double r) {
  double I = 0.0;
  double r_prev = 0.0;
  for (const auto &p : polys) {
    double r_hi = std::min(r, p.r_hi);
    if (r_hi <= r_prev)
      break;
    double x1 = r_prev / R;
    double x2 = r_hi / R;
    double integral = 0.0;
    double a[4] = {p.a0, p.a1, p.a2, p.a3};
    for (int k = 0; k < 4; ++k) {
      integral += a[k] * (std::pow(x2, k + 5) - std::pow(x1, k + 5)) / (k + 5);
    }
    I += (8.0 * std::numbers::pi / 3.0) * std::pow(R, 5) * 1000.0 * integral;
    r_prev = p.r_hi;
    if (r <= p.r_hi)
      break;
  }
  return I;
}

constexpr double gl_nodes[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267,
                                0.9602898564975363};

constexpr double gl_weights[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745,
                                  0.1012285362903763};

double pressure_at(double r) {
  double P = 0.0;
  double r_prev = R;
  for (int idx = n_polys - 1; idx >= 0; --idx) {
    double r_lo = (idx == 0) ? 0.0 : polys[idx - 1].r_hi;
    double r_hi = polys[idx].r_hi;
    if (r_hi <= r)
      break;
    double a = std::max(r, r_lo);
    double b = r_prev;
    if (a >= b) {
      r_prev = r_lo;
      continue;
    }
    double mid = 0.5 * (a + b);
    double half = 0.5 * (b - a);
    double integral = 0.0;
    for (int k = 0; k < 4; ++k) {
      for (int sign = 0; sign < 2; ++sign) {
        double x = (sign == 0) ? -gl_nodes[k] : gl_nodes[k];
        double s = mid + half * x;
        double rho_s = density_at(s);
        double M_s = mass_enclosed(s);
        if (s > 0.0 && std::isfinite(M_s) && std::isfinite(rho_s)) {
          integral += gl_weights[k] * G * M_s * rho_s / (s * s);
        }
      }
    }
    P += half * integral;
    r_prev = r_lo;
  }
  return P;
}

}

Sample sample(double radius_m) {
  if (!std::isfinite(radius_m) || radius_m < 0.0 || radius_m > R) {
    throw std::out_of_range("radius_m out of range");
  }
  double r = radius_m;
  double rho = density_at(r);
  double M = mass_enclosed(r);
  double P = pressure_at(r);
  Layer L = layer_at(r);
  return {r, rho, P, M, L};
}

std::vector<Sample> table(double spacing_m) {
  if (!std::isfinite(spacing_m) || spacing_m <= 0.0) {
    throw std::invalid_argument("spacing_m must be positive finite");
  }
  double num_intervals = R / spacing_m;
  if (num_intervals > 999980.0) {
    throw std::invalid_argument("too many points");
  }
  std::vector<double> radii;
  int n = static_cast<int>(std::floor(num_intervals));
  for (int i = 0; i <= n; ++i) {
    radii.push_back(i * spacing_m);
  }
  for (const auto &p : polys)
    radii.push_back(p.r_hi);
  radii.push_back(5961000.0);
  radii.push_back(R);
  std::sort(radii.begin(), radii.end());
  radii.erase(std::unique(radii.begin(), radii.end()), radii.end());
  std::vector<Sample> result;
  result.reserve(radii.size());
  for (double r : radii) {
    double rho = density_at(r);
    double M = mass_enclosed(r);
    double P = pressure_at(r);
    result.push_back({r, rho, P, M, layer_at(r)});
  }
  return result;
}

double axial_moment() { return axial_moment_integral(R); }

}
