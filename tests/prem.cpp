#include "planetary/prem.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <iomanip>

using namespace planetary::prem;

namespace {
constexpr double PI = 3.14159265358979323846;

void check_relative(double measured, double expected, double tolerance, const std::string &name) {
  double rel_error;
  if (expected == 0.0) {

    rel_error = std::abs(measured);
  } else {
    rel_error = std::abs(measured - expected) / std::abs(expected);
  }
  if (!(rel_error <= tolerance)) {
    throw std::runtime_error(name + ": error " + std::to_string(rel_error) + " exceeds tolerance " +
                             std::to_string(tolerance) + " (measured=" + std::to_string(measured) +
                             ", expected=" + std::to_string(expected) + ")");
  }
}

void check_absolute(double measured, double expected, double tolerance, const std::string &name) {
  double abs_error = std::abs(measured - expected);
  if (!(abs_error <= tolerance)) {
    throw std::runtime_error(name + ": absolute error " + std::to_string(abs_error) +
                             " exceeds tolerance " + std::to_string(tolerance) +
                             " (measured=" + std::to_string(measured) +
                             ", expected=" + std::to_string(expected) + ")");
  }
}
}

int main() {
  bool all_passed = true;

  Sample center = sample(0.0);
  check_relative(center.density, 13088.5, 1e-3, "center density");
  check_absolute(center.enclosed_mass, 0.0, 1e-10, "center enclosed mass");
  check_relative(center.pressure, 364.0e9, 2e-3, "center pressure (0.2%)");

  Sample surface = sample(radius_m);
  check_relative(surface.enclosed_mass, 5.972e24, 1e-3, "total mass (0.1%)");
  check_absolute(surface.pressure, 0.0, 1e-5, "surface pressure");
  check_relative(surface.density, 1020.0, 1e-3, "ocean density");

  double C = axial_moment();
  double MR2 = surface.enclosed_mass * radius_m * radius_m;
  double normalized_C = C / MR2;
  check_absolute(normalized_C, 0.3307, 0.001, "C/(MR²)");

  Sample r6350 = sample(6350000.0);
  check_relative(r6350.density, 2900.0, 1e-3, "density at 6350 km");

  Sample r6360 = sample(6360000.0);
  check_relative(r6360.density, 2600.0, 1e-3, "density at 6360 km");

  Sample r6368 = sample(6368000.0);
  check_relative(r6368.density, 1020.0, 1e-3, "density at 6368 km");

  double boundary_r = 5961000.0;
  double delta = 0.5;

  Sample r5961_inside = sample(boundary_r - delta);
  Sample r5961_boundary = sample(boundary_r);
  Sample r5961_outside = sample(boundary_r + delta);

  if (r5961_inside.layer != Layer::transition) {
    throw std::runtime_error("5961km - 0.5m should be in transition layer");
  }
  if (r5961_outside.layer != Layer::upper_mantle) {
    throw std::runtime_error("5961km + 0.5m should be in upper_mantle layer");
  }
  if (r5961_boundary.layer != Layer::transition && r5961_boundary.layer != Layer::upper_mantle) {
    throw std::runtime_error("5961km boundary should be transition or upper_mantle");
  }

  double density_jump =
      std::abs(r5961_outside.density - r5961_inside.density) / std::abs(r5961_inside.density);
  check_absolute(density_jump, 0.0, 1e-6, "density jump at 5961km boundary");

  double test_radii[] = {1000000.0, 3000000.0, 5000000.0, 5500000.0, 5800000.0, 6100000.0,
                         6200000.0, 6300000.0, 6340000.0, 6355000.0, 6365000.0, 6370000.0};
  double dr = 10.0;

  for (double r : test_radii) {
    Sample s_plus = sample(r + dr);
    Sample s_minus = sample(r - dr);
    Sample s_center = sample(r);

    double dPdr_numeric = (s_plus.pressure - s_minus.pressure) / (2.0 * dr);
    double dPdr_analytic = -G * s_center.enclosed_mass * s_center.density / (r * r);
    check_relative(dPdr_numeric, dPdr_analytic, 1e-5, "dP/dr at r=" + std::to_string(r));

    double dMdr_numeric = (s_plus.enclosed_mass - s_minus.enclosed_mass) / (2.0 * dr);
    double dMdr_analytic = 4.0 * PI * r * r * s_center.density;
    check_relative(dMdr_numeric, dMdr_analytic, 1e-5, "dM/dr at r=" + std::to_string(r));
  }

  auto table_data = table(1000.0);

  bool monotonic_r = true, monotonic_P = true, monotonic_M = true;
  for (size_t i = 1; i < table_data.size(); ++i) {
    if (table_data[i].radius <= table_data[i - 1].radius)
      monotonic_r = false;
    if (table_data[i].pressure >= table_data[i - 1].pressure)
      monotonic_P = false;
    if (table_data[i].enclosed_mass <= table_data[i - 1].enclosed_mass)
      monotonic_M = false;
  }

  if (!monotonic_r || !monotonic_P || !monotonic_M) {
    throw std::runtime_error("table properties not monotonic");
  }

  double required_radii[] = {0.0,       1221500.0, 5961000.0, 5971000.0,
                             6346600.0, 6356000.0, 6368000.0, radius_m};
  for (double required_r : required_radii) {
    bool found = false;
    for (const auto &s : table_data) {
      if (std::abs(s.radius - required_r) < 1.0) {
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("radius " + std::to_string(required_r) + " not found in table");
    }
  }

  double center_P = sample(0.0).pressure;
  for (const auto &s : table_data) {
    Sample direct = sample(s.radius);
    check_absolute(s.pressure, direct.pressure, center_P * 1e-7,
                   "table/sample pressure consistency at r=" + std::to_string(s.radius));
    check_relative(s.enclosed_mass, direct.enclosed_mass, 1e-7,
                   "table/sample mass consistency at r=" + std::to_string(s.radius));
  }

  bool nan_thrown = false;
  try {
    sample(std::nan(""));
  } catch (const std::exception &) {
    nan_thrown = true;
  }
  if (!nan_thrown) {
    throw std::runtime_error("NaN input should throw exception");
  }

  bool negative_step_thrown = false;
  try {
    table(-1000.0);
  } catch (const std::exception &) {
    negative_step_thrown = true;
  }
  if (!negative_step_thrown) {
    throw std::runtime_error("negative step should throw exception");
  }

  std::cout << std::scientific << std::setprecision(10);
  std::cout << "=== PREM Test Results ===\n";
  std::cout << "Center density: " << center.density << " kg/m³\n";
  std::cout << "Center pressure: " << center.pressure / 1e9 << " GPa\n";
  std::cout << "Total mass: " << surface.enclosed_mass << " kg\n";
  std::cout << "Moment of inertia factor C/(MR²): " << normalized_C << "\n";
  std::cout << "Axial moment C: " << C << " kg·m²\n";
  std::cout << "Table entries: " << table_data.size() << "\n";

  if (all_passed) {
    std::cout << "\nAll tests PASSED ✓\n";
    return 0;
  } else {
    std::cout << "\nSome tests FAILED ✗\n";
    return 1;
  }
}
