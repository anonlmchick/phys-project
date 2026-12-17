#include "planetary/theia.hpp"
#include "planetary/impact_orbit.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <vector>

using namespace planetary::impact;

namespace {
constexpr double M = 5.9722e23;
constexpr double R = 3390000.0;
constexpr double f = 0.30;
constexpr double q = 2.3;

bool is_nan(double x) { return std::isnan(x); }

bool is_finite(double x) { return std::isfinite(x); }

struct TestResult {
  std::string name;
  bool passed;
  std::string message;
};

std::vector<TestResult> &test_results() {
  static std::vector<TestResult> results;
  return results;
}

void check(bool condition, const std::string &test_name, const std::string &message = "") {
  test_results().push_back({test_name, condition, message});
  if (!condition) {
    std::cerr << "FAILED: " << test_name;
    if (!message.empty())
      std::cerr << " - " << message;
    std::cerr << "\n";
  }
}

bool nearly_equal(double a, double b, double rel_tol = 1e-12, double abs_tol = 0.0) {
  if (is_nan(a) || is_nan(b))
    return false;
  if (!is_finite(a) || !is_finite(b))
    return false;
  return std::abs(a - b) <= std::max(rel_tol * std::max(std::abs(a), std::abs(b)), abs_tol);
}
}

void test_enclosed_mass() {
  TheiaProfile profile(M, R, f, q);

  TheiaSample sample_R = profile.sample(R);
  check(!is_nan(sample_R.enclosed_mass), "Enclosed mass at R is not NaN");
  check(is_finite(sample_R.enclosed_mass), "Enclosed mass at R is finite");

  if (is_finite(sample_R.enclosed_mass)) {
    check(nearly_equal(sample_R.enclosed_mass, M, 1e-10), "Enclosed mass at R equals M",
          "Got " + std::to_string(sample_R.enclosed_mass) + ", expected " + std::to_string(M));
  }

  double rc = profile.core_radius();
  TheiaSample sample_rc = profile.sample(rc);
  check(!is_nan(sample_rc.enclosed_mass), "Enclosed mass at rc is not NaN");
  check(is_finite(sample_rc.enclosed_mass), "Enclosed mass at rc is finite");

  if (is_finite(sample_rc.enclosed_mass)) {
    check(nearly_equal(sample_rc.enclosed_mass, f * M, 1e-10), "Enclosed mass at rc equals f*M",
          "Got " + std::to_string(sample_rc.enclosed_mass) + ", expected " + std::to_string(f * M));
  }

  TheiaSample sample_0 = profile.sample(0.0);
  check(!is_nan(sample_0.enclosed_mass), "Enclosed mass at r=0 is not NaN");
  check(is_finite(sample_0.enclosed_mass), "Enclosed mass at r=0 is finite");

  if (is_finite(sample_0.enclosed_mass)) {
    check(nearly_equal(sample_0.enclosed_mass, 0.0, 1e-15, 1e-10), "Enclosed mass at r=0 equals 0",
          "Got " + std::to_string(sample_0.enclosed_mass));
  }
}

void test_pressure_profile() {
  TheiaProfile profile(M, R, f, q);
  double rc = profile.core_radius();

  TheiaSample surface = profile.sample(R);
  check(!is_nan(surface.pressure), "Surface pressure is not NaN");
  check(is_finite(surface.pressure), "Surface pressure is finite");

  if (is_finite(surface.pressure)) {
    check(surface.pressure == 0.0, "Surface pressure is exactly zero",
          "Got " + std::to_string(surface.pressure));
  }

  double R_minus = std::nextafter(R, 0.0);
  TheiaSample near_surface = profile.sample(R_minus);
  check(!is_nan(near_surface.pressure), "Near-surface pressure is not NaN");
  check(is_finite(near_surface.pressure), "Near-surface pressure is finite");

  if (is_finite(near_surface.pressure)) {
    check(near_surface.pressure > 0.0, "Pressure just below surface is positive",
          "Got " + std::to_string(near_surface.pressure));
  }

  TheiaSample center = profile.sample(0.0);
  check(!is_nan(center.pressure), "Center pressure is not NaN");
  check(is_finite(center.pressure), "Center pressure is finite");

  if (is_finite(center.pressure)) {
    check(center.pressure > 0.0, "Center pressure is positive",
          "Got " + std::to_string(center.pressure));
  }

  double rc_minus = std::nextafter(rc, 0.0);
  double rc_plus = rc;
  TheiaSample core_side = profile.sample(rc_minus);
  TheiaSample mantle_side = profile.sample(rc_plus);

  check(!is_nan(core_side.pressure) && !is_nan(mantle_side.pressure),
        "Pressure at core boundary is not NaN");
  check(is_finite(core_side.pressure) && is_finite(mantle_side.pressure),
        "Pressure at core boundary is finite");

  if (is_finite(core_side.pressure) && is_finite(mantle_side.pressure)) {

    double p_diff = std::abs(core_side.pressure - mantle_side.pressure);
    double p_scale = std::max(std::abs(core_side.pressure), std::abs(mantle_side.pressure));
    double rel_diff = p_scale > 0 ? p_diff / p_scale : p_diff;

    check(rel_diff < 1e-10, "Pressure is continuous at core boundary",
          "Relative difference: " + std::to_string(rel_diff));
  }
}

void test_density_ratio() {
  TheiaProfile profile(M, R, f, q);
  double rc = profile.core_radius();

  TheiaSample core_sample = profile.sample(0.5 * rc);
  TheiaSample mantle_sample = profile.sample(0.5 * (rc + R));

  check(!is_nan(core_sample.density) && !is_nan(mantle_sample.density), "Densities are not NaN");
  check(is_finite(core_sample.density) && is_finite(mantle_sample.density), "Densities are finite");

  if (is_finite(core_sample.density) && is_finite(mantle_sample.density) &&
      mantle_sample.density > 0.0) {
    double ratio = core_sample.density / mantle_sample.density;
    check(nearly_equal(ratio, q, 1e-10), "Core/mantle density ratio equals q",
          "Got " + std::to_string(ratio) + ", expected " + std::to_string(q));
  }
}

void test_hydrostatic_equilibrium() {
  TheiaProfile profile(M, R, f, q);
  double rc = profile.core_radius();

  std::vector<std::pair<std::string, double>> test_points = {{"0.55*rc", 0.55 * rc},
                                                             {"(rc+R)/2", (rc + R) / 2.0}};

  const double delta = 1.0;
  const double rel_tol = 1e-7;

  for (const auto &[name, r] : test_points) {

    TheiaSample sample_r = profile.sample(r);

    if (is_nan(sample_r.density) || is_nan(sample_r.enclosed_mass) ||
        !is_finite(sample_r.density) || !is_finite(sample_r.enclosed_mass)) {
      check(false, "Hydrostatic equilibrium at " + name + ": sample is NaN or non-finite");
      continue;
    }

    TheiaSample p_minus = profile.sample(r - delta);
    TheiaSample p_plus = profile.sample(r + delta);

    if (is_nan(p_minus.pressure) || is_nan(p_plus.pressure) || !is_finite(p_minus.pressure) ||
        !is_finite(p_plus.pressure)) {
      check(false, "Hydrostatic equilibrium at " + name + ": pressure is NaN or non-finite");
      continue;
    }

    double dP_dr_numerical = (p_plus.pressure - p_minus.pressure) / (2.0 * delta);

    double dP_dr_analytical = -G * sample_r.enclosed_mass * sample_r.density / (r * r);

    if (is_nan(dP_dr_numerical) || is_nan(dP_dr_analytical) || !is_finite(dP_dr_numerical) ||
        !is_finite(dP_dr_analytical)) {
      check(false, "Hydrostatic equilibrium at " + name + ": gradient is NaN or non-finite");
      continue;
    }

    double abs_diff = std::abs(dP_dr_numerical - dP_dr_analytical);
    double scale = std::max(std::abs(dP_dr_numerical), std::abs(dP_dr_analytical));
    double rel_diff = scale > 0 ? abs_diff / scale : abs_diff;

    check(rel_diff < rel_tol, "Hydrostatic equilibrium at " + name,
          "Numerical: " + std::to_string(dP_dr_numerical) + ", Analytical: " +
              std::to_string(dP_dr_analytical) + ", Rel diff: " + std::to_string(rel_diff));
  }
}

void test_analytical_sphere_pressure() {

  TheiaProfile uniform_sphere(M, R, 0.5, 1.0);

  double analytical_P0 = 3.0 * G * M * M / (8.0 * M_PI * R * R * R * R);

  TheiaSample center = uniform_sphere.sample(0.0);

  check(!is_nan(center.pressure), "Uniform sphere center pressure is not NaN");
  check(is_finite(center.pressure), "Uniform sphere center pressure is finite");

  if (is_finite(center.pressure)) {
    check(nearly_equal(center.pressure, analytical_P0, 1e-12),
          "Uniform sphere center pressure matches analytical solution",
          "Got " + std::to_string(center.pressure) + ", expected " + std::to_string(analytical_P0));
  }
}

void test_invalid_inputs() {

  try {
    TheiaProfile invalid(-M, R, f, q);
    check(false, "Negative mass throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "Negative mass throws exception");
  } catch (...) {
    check(false, "Negative mass throws correct exception type");
  }

  try {
    TheiaProfile invalid(M, -R, f, q);
    check(false, "Negative radius throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "Negative radius throws exception");
  } catch (...) {
    check(false, "Negative radius throws correct exception type");
  }

  try {
    TheiaProfile invalid(std::numeric_limits<double>::quiet_NaN(), R, f, q);
    check(false, "NaN mass throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "NaN mass throws exception");
  } catch (...) {
    check(false, "NaN mass throws correct exception type");
  }

  try {
    TheiaProfile invalid(M, std::numeric_limits<double>::infinity(), f, q);
    check(false, "Infinite radius throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "Infinite radius throws exception");
  } catch (...) {
    check(false, "Infinite radius throws correct exception type");
  }

  try {
    TheiaProfile invalid(M, R, 0.0, q);
    check(false, "Core fraction 0 throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "Core fraction 0 throws exception");
  } catch (...) {
    check(false, "Core fraction 0 throws correct exception type");
  }

  try {
    TheiaProfile invalid(M, R, 1.0, q);
    check(false, "Core fraction 1 throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "Core fraction 1 throws exception");
  } catch (...) {
    check(false, "Core fraction 1 throws correct exception type");
  }

  try {
    TheiaProfile invalid(M, R, f, 0.5);
    check(false, "q < 1 throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "q < 1 throws exception");
  } catch (...) {
    check(false, "q < 1 throws correct exception type");
  }

  try {
    TheiaProfile valid(M, R, f, q);
    valid.sample(-1.0);
    check(false, "Negative sample radius throws exception");
  } catch (const std::out_of_range &) {
    check(true, "Negative sample radius throws exception");
  } catch (...) {
    check(false, "Negative sample radius throws correct exception type");
  }

  try {
    TheiaProfile valid(M, R, f, q);
    valid.sample(R + 1.0);
    check(false, "Sample radius beyond R throws exception");
  } catch (const std::out_of_range &) {
    check(true, "Sample radius beyond R throws exception");
  } catch (...) {
    check(false, "Sample radius beyond R throws correct exception type");
  }

  try {
    TheiaProfile valid(M, R, f, q);
    valid.sample(std::numeric_limits<double>::quiet_NaN());
    check(false, "NaN sample radius throws exception");
  } catch (const std::invalid_argument &) {
    check(true, "NaN sample radius throws exception");
  } catch (...) {
    check(false, "NaN sample radius throws correct exception type");
  }
}

int main() {
  test_enclosed_mass();
  test_pressure_profile();
  test_density_ratio();
  test_hydrostatic_equilibrium();
  test_analytical_sphere_pressure();
  test_invalid_inputs();

  int passed = 0;
  int failed = 0;

  std::cout << "\n=== Test Results ===\n";
  for (const auto &result : test_results()) {
    if (result.passed) {
      passed++;
      std::cout << "PASS: " << result.name << "\n";
    } else {
      failed++;
      std::cout << "FAIL: " << result.name;
      if (!result.message.empty())
        std::cout << " - " << result.message;
      std::cout << "\n";
    }
  }

  std::cout << "\n=== Summary ===\n";
  std::cout << "Total tests: " << (passed + failed) << "\n";
  std::cout << "Passed: " << passed << "\n";
  std::cout << "Failed: " << failed << "\n";

  return failed == 0 ? 0 : 1;
}
