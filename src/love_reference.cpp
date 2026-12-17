#include "planetary/love_reference.hpp"
#include <cmath>
#include <algorithm>

namespace planetary::love {

namespace {

constexpr double PI = 3.14159265358979323846;

double poly_moment(const double a[4], int n, double lo, double hi) {
  double s = 0.0;
  for (int k = 0; k < 4; ++k) {
    int p = n + k + 1;
    s += a[k] * (std::pow(hi, p) - std::pow(lo, p)) / p;
  }
  return s;
}

double rho_gcc(const Segment &s, double x) {
  return s.a[0] + x * (s.a[1] + x * (s.a[2] + x * s.a[3]));
}

double mass_normalized(const std::vector<Segment> &segs, size_t idx, double x_lo, double x_hi) {
  double sum = 0.0;
  for (size_t i = 0; i < idx; ++i) {
    double lo = (i == 0) ? 0.0 : segs[i - 1].x_hi;
    sum += poly_moment(segs[i].a, 2, lo, segs[i].x_hi);
  }
  sum += poly_moment(segs[idx].a, 2, x_lo, x_hi);
  return 4.0 * PI * 1000.0 * sum;
}

}

std::vector<Segment> prem_segments() {

  struct Row {
    double r_hi;
    double a0, a1, a2, a3;
  };
  static const Row rows[] = {
      {1221500, 13.0885, 0.0, -8.8381, 0.0},
      {3480000, 12.5815, -1.2638, -3.6426, -5.5281},
      {5701000, 7.9565, -6.4761, 5.5283, -3.0807},
      {5771000, 5.3197, -1.4836, 0.0, 0.0},
      {5971000, 11.2494, -8.0298, 0.0, 0.0},
      {6151000, 7.1089, -3.8045, 0.0, 0.0},
      {6346600, 2.6910, 0.6924, 0.0, 0.0},
      {6356000, 2.900, 0.0, 0.0, 0.0},
      {6368000, 2.600, 0.0, 0.0, 0.0},
      {6371000, 1.020, 0.0, 0.0, 0.0},
  };
  std::vector<Segment> out;
  for (auto &r : rows) {
    Segment s{r.r_hi / 6371000.0, {r.a0, r.a1, r.a2, r.a3}};
    out.push_back(s);
  }
  return out;
}

Result fluid_love(const std::vector<Segment> &segs, double radius_m, int steps_per_segment) {
  if (segs.empty())
    throw std::invalid_argument("empty segments");
  for (size_t i = 1; i < segs.size(); ++i) {
    if (!(segs[i].x_hi > segs[i - 1].x_hi))
      throw std::invalid_argument("non-increasing x_hi");
  }
  if (std::abs(segs.back().x_hi - 1.0) > 1e-12)
    throw std::invalid_argument("last x_hi != 1");
  if (steps_per_segment < 1)
    throw std::invalid_argument("steps<1");
  if (segs[0].a[1] != 0.0)
    throw std::invalid_argument("a1 != 0 in first segment");

  for (size_t i = 0; i < segs.size(); ++i) {
    double hi = segs[i].x_hi;
    if (!(rho_gcc(segs[i], hi) > 0.0))
      throw std::invalid_argument("nonpositive density at endpoint");
    if (i == 0) {
      if (!(rho_gcc(segs[i], 0.0) > 0.0))
        throw std::invalid_argument("nonpositive density at center");
    }
  }

  double x_first = segs[0].x_hi;
  double x0 = 1e-4 * x_first;
  double a0 = segs[0].a[0], a2 = segs[0].a[2];
  double c = -(12.0 / 35.0) * (a2 / a0);
  double eta = c * x0 * x0;

  auto rhs = [&](size_t idx, double x, double e) -> double {
    double lo = (idx == 0) ? 0.0 : segs[idx - 1].x_hi;
    double J = mass_normalized(segs, idx, lo, x) / (4.0 * PI * 1000.0);
    double ratio = rho_gcc(segs[idx], x) * x * x * x / (3.0 * J);
    return (6.0 + e - e * e - 6.0 * ratio * (e + 1.0)) / x;
  };

  size_t idx = 0;
  double x = x0;
  while (idx < segs.size()) {
    double lo = (idx == 0) ? 0.0 : segs[idx - 1].x_hi;
    double hi = segs[idx].x_hi;
    if (x < x0 && idx == 0)
      x = x0;
    if (x >= hi) {
      ++idx;
      continue;
    }
    double xstart = (idx == 0 && x < lo + 1e-300) ? x0 : x;
    if (xstart < lo)
      xstart = lo;
    int N = steps_per_segment;
    double h = (hi - xstart) / N;
    double xx = xstart;
    for (int s = 0; s < N; ++s) {
      double k1 = rhs(idx, xx, eta);
      double k2 = rhs(idx, xx + 0.5 * h, eta + 0.5 * h * k1);
      double k3 = rhs(idx, xx + 0.5 * h, eta + 0.5 * h * k2);
      double k4 = rhs(idx, xx + h, eta + h * k3);
      eta += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
      xx += h;
    }
    x = xx;
    ++idx;
  }

  double eta_R = eta;
  double k2 = (3.0 - eta_R) / (2.0 + eta_R);
  double h2 = 1.0 + k2;

  double sumM = 0.0;
  for (size_t i = 0; i < segs.size(); ++i) {
    double lo = (i == 0) ? 0.0 : segs[i - 1].x_hi;
    sumM += poly_moment(segs[i].a, 2, lo, segs[i].x_hi);
  }
  double mass_kg = 4.0 * PI * radius_m * radius_m * radius_m * 1000.0 * sumM;

  double sumC = 0.0;
  for (size_t i = 0; i < segs.size(); ++i) {
    double lo = (i == 0) ? 0.0 : segs[i - 1].x_hi;
    sumC += poly_moment(segs[i].a, 4, lo, segs[i].x_hi);
  }
  double C = (8.0 * PI / 3.0) * 1000.0 * std::pow(radius_m, 5.0) * sumC;
  double moi_factor = C / (mass_kg * radius_m * radius_m);

  return Result{eta_R, k2, h2, mass_kg, moi_factor, steps_per_segment};
}

double darwin_radau_k2(double moi_factor) {

  double s = 2.5 * (1.0 - 1.5 * moi_factor);
  double eta = s * s - 1.0;
  return (3.0 - eta) / (2.0 + eta);
}

}
