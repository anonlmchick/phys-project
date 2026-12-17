#include <planetary/eos_fit.hpp>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace planetary {
namespace eos {

namespace {
static TillotsonFit fit_fixed_rho0(std::span<const FitSample> samples, Tillotson material,
                                   double rho0, double stability_density) {
  const long double S = 1e11L;
  struct Row {
    long double x, y, z, w;
  };
  std::vector<Row> rows;
  rows.reserve(samples.size());
  long double xx = 0, yy = 0, xy = 0, xz = 0, yz = 0, sw = 0;
  for (const auto &s : samples) {
    Tillotson m0 = material;
    m0.rho0 = rho0;
    m0.A = 0;
    m0.B = 0;
    long double p0 = planetary::eos::evaluate_raw(m0, s.density, s.u).P;
    m0.A = S;
    long double pA = planetary::eos::evaluate_raw(m0, s.density, s.u).P;
    m0.A = 0;
    m0.B = S;
    long double pB = planetary::eos::evaluate_raw(m0, s.density, s.u).P;
    if (!std::isfinite(p0) || !std::isfinite(pA) || !std::isfinite(pB) ||
        !std::isfinite(s.pressure) || !std::isfinite(s.weight))
      throw std::runtime_error("nonfinite");
    long double x = (pA - p0) / S, y = (pB - p0) / S, z = (s.pressure - p0) / S, w = s.weight;
    rows.push_back({x, y, z, w});
    xx += w * x * x;
    yy += w * y * y;
    xy += w * x * y;
    xz += w * x * z;
    yz += w * y * z;
    sw += w;
  }

  bool constrained = (stability_density > 0.0);
  long double mu_s = 0.0L;
  if (constrained) {
    mu_s = static_cast<long double>(stability_density) / static_cast<long double>(rho0) - 1.0L;
  }

  auto feasible = [&](long double a, long double b) -> bool {
    if (a < 0 || b < 0)
      return false;
    if (!constrained)
      return true;
    long double v = a + 2.0L * b * mu_s;
    long double tol = 1e-12L * (std::abs(a) + std::abs(b));
    return v >= -tol;
  };

  std::vector<std::pair<long double, long double>> cand;
  cand.reserve(6);

  cand.push_back({0, 0});

  long double det = xx * yy - xy * xy;
  if (det > 1e-24L * xx * yy) {
    long double a = (xz * yy - yz * xy) / det, b = (yz * xx - xz * xy) / det;
    if (a >= 0 && b >= 0)
      cand.push_back({a, b});
  }

  if (xx > 0)
    cand.push_back({std::max(0.0L, xz / xx), 0});

  if (yy > 0)
    cand.push_back({0, std::max(0.0L, yz / yy)});

  if (constrained) {
    long double c = -2.0L * mu_s;

    long double stt = 0, stz = 0;
    for (const auto &r : rows) {
      long double t = c * r.x + r.y;
      stt += r.w * t * t;
      stz += r.w * t * r.z;
    }
    if (stt > 0) {
      long double b = std::max(0.0L, stz / stt);
      long double a = c * b;
      cand.push_back({a, b});
    }
  }

  long double bestSSE = std::numeric_limits<long double>::infinity(), bestMax = 0, bestA = 0,
              bestB = 0;
  bool found = false;
  for (auto [a, b] : cand) {
    if (!feasible(a, b))
      continue;
    long double sse = 0, maxAbs = 0;
    for (const auto &r : rows) {
      long double rp = r.z - a * r.x - b * r.y;
      sse += r.w * rp * rp;
      maxAbs = std::max(maxAbs, std::abs(rp));
    }
    if (!found || sse < bestSSE - 1e-30L * std::max(1.0L, sse)) {
      bestSSE = sse;
      bestMax = maxAbs;
      bestA = a;
      bestB = b;
      found = true;
    }
  }
  if (!found) {

    bestA = 0;
    bestB = 0;
    long double sse = 0, maxAbs = 0;
    for (const auto &r : rows) {
      long double rp = r.z;
      sse += r.w * rp * rp;
      maxAbs = std::max(maxAbs, std::abs(rp));
    }
    bestSSE = sse;
    bestMax = maxAbs;
  }

  TillotsonFit fit;
  fit.material = material;
  fit.material.rho0 = rho0;
  fit.material.A = static_cast<double>(bestA * S);
  fit.material.B = static_cast<double>(bestB * S);
  fit.weighted_rms_pressure_error = static_cast<double>(std::sqrt(bestSSE / sw) * S);
  fit.max_pressure_error = static_cast<double>(bestMax * S);
  fit.samples = samples.size();
  long double mslope = constrained ? (bestA + 2.0L * bestB * mu_s) : bestA;
  fit.min_cold_slope = static_cast<double>(mslope * S);
  if (!std::isfinite(fit.material.A) || !std::isfinite(fit.material.B) ||
      !std::isfinite(fit.weighted_rms_pressure_error) || !std::isfinite(fit.max_pressure_error) ||
      !std::isfinite(fit.min_cold_slope))
    throw std::runtime_error("nonfinite");
  return fit;
}
}

TillotsonFit fit_tillotson(std::span<const FitSample> samples, const Tillotson &baseline,
                           FitOptions options) {

  if (samples.empty()) {
    throw std::invalid_argument("fit_tillotson: samples must not be empty");
  }
  for (const auto &s : samples) {
    if (!std::isfinite(s.density) || s.density <= 0.0) {
      throw std::invalid_argument("fit_tillotson: sample density must be finite and positive");
    }
    if (!std::isfinite(s.u) || s.u < 0.0) {
      throw std::invalid_argument("fit_tillotson: sample u must be finite and non-negative");
    }
    if (!std::isfinite(s.pressure) || s.pressure < 0.0) {
      throw std::invalid_argument("fit_tillotson: sample pressure must be finite and non-negative");
    }
    if (!std::isfinite(s.weight) || s.weight <= 0.0) {
      throw std::invalid_argument("fit_tillotson: sample weight must be finite and positive");
    }
  }

  if (!valid_params(baseline)) {
    throw std::invalid_argument("fit_tillotson: invalid baseline Tillotson parameters");
  }

  if (!std::isfinite(options.rho0_min) || !std::isfinite(options.rho0_max) ||
      options.rho0_min <= 0.0 || options.rho0_max <= 0.0) {
    throw std::invalid_argument("fit_tillotson: rho0_min and rho0_max must be finite and positive");
  }
  if (options.rho0_min > options.rho0_max) {
    throw std::invalid_argument("fit_tillotson: rho0_min must be <= rho0_max");
  }
  if (options.grid_points < 2 || options.grid_points > 4097) {
    throw std::invalid_argument("fit_tillotson: grid_points must be in [2, 4097]");
  }
  if (options.refinements < 0 || options.refinements > 8) {
    throw std::invalid_argument("fit_tillotson: refinements must be in [0, 8]");
  }
  if (!std::isfinite(options.stability_density) || options.stability_density < 0.0) {
    throw std::invalid_argument("fit_tillotson: stability_density must be finite and non-negative");
  }

  const double sd = options.stability_density;

  if (options.rho0_min == options.rho0_max) {
    return fit_fixed_rho0(samples, baseline, options.rho0_min, sd);
  }

  auto evaluate_grid = [&](double low, double high, int points,
                           const TillotsonFit *current_best) -> TillotsonFit {
    TillotsonFit best;
    bool has_best = (current_best != nullptr);

    if (has_best) {
      best = *current_best;
    }

    const double step = (high - low) / (points - 1);
    for (int i = 0; i < points; ++i) {
      double rho0 = low + i * step;
      if (i == 0)
        rho0 = low;
      if (i == points - 1)
        rho0 = high;

      TillotsonFit candidate = fit_fixed_rho0(samples, baseline, rho0, sd);

      if (!has_best || candidate.weighted_rms_pressure_error < best.weighted_rms_pressure_error) {
        best = candidate;
        has_best = true;
      }
    }

    return best;
  };

  TillotsonFit global_best =
      evaluate_grid(options.rho0_min, options.rho0_max, options.grid_points, nullptr);

  double low = options.rho0_min;
  double high = options.rho0_max;
  double best_rho0 = global_best.material.rho0;

  for (int refine = 0; refine < options.refinements; ++refine) {
    const double step = (high - low) / (options.grid_points - 1);
    if (!(step > 0.0) || !std::isfinite(step))
      break;

    int best_idx = static_cast<int>(std::round((best_rho0 - low) / step));
    best_idx = std::clamp(best_idx, 0, options.grid_points - 1);

    int left_idx = std::max(0, best_idx - 1);
    int right_idx = std::min(options.grid_points - 1, best_idx + 1);

    double new_low = low + left_idx * step;
    double new_high = low + right_idx * step;

    new_low = std::clamp(new_low, low, high);
    new_high = std::clamp(new_high, low, high);

    TillotsonFit refined_best = evaluate_grid(new_low, new_high, options.grid_points, &global_best);

    if (refined_best.weighted_rms_pressure_error < global_best.weighted_rms_pressure_error) {
      global_best = refined_best;
    }

    low = new_low;
    high = new_high;
    best_rho0 = global_best.material.rho0;
  }

  return global_best;
}

}
}
