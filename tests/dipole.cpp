#include "planetary/dipole.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace planetary::magnetism;

int main() {

  auto ref = earth_core_reference();
  auto d = evaluate(ref);

  std::cout << "=== Magnetism Tests ===" << std::endl;
  std::cout << std::scientific << std::setprecision(15);
  std::cout << "Magnetic Reynolds number: " << d.magnetic_reynolds << std::endl;
  std::cout << "Magnetic moment: " << d.moment << std::endl;
  std::cout << "Active: " << (d.active ? "true" : "false") << std::endl;

  if (std::abs(d.magnetic_reynolds - 1419.057401627) > 1e-8) {
    std::cout << "FAIL: Magnetic Reynolds number mismatch" << std::endl;
    return 1;
  }

  if (!d.active) {
    std::cout << "FAIL: Dipole should be active" << std::endl;
    return 1;
  }

  double expected_moment = 7.8e22;
  double moment_rel_error = std::abs(d.moment - expected_moment) / expected_moment;
  if (moment_rel_error > 0.01) {
    std::cout << "FAIL: Magnetic moment mismatch" << std::endl;
    return 1;
  }

  double R_earth = 6371000.0;
  double B_equator = field_strength(d.moment, R_earth, 0.0);
  double expected_B_equator = 30.162809237e-6;
  std::cout << "Field at equator: " << B_equator << " T" << std::endl;

  if (std::abs(B_equator - expected_B_equator) > 1e-6 * expected_B_equator) {
    std::cout << "FAIL: Equatorial field strength mismatch" << std::endl;
    return 1;
  }

  double B_pole = field_strength(d.moment, R_earth, M_PI / 2.0);
  double expected_B_pole = 2.0 * expected_B_equator;
  std::cout << "Field at pole: " << B_pole << " T" << std::endl;

  if (std::abs(B_pole - expected_B_pole) > 1e-6 * expected_B_pole) {
    std::cout << "FAIL: Polar field strength should be twice equatorial" << std::endl;
    return 1;
  }

  CoreInputs below_threshold = ref;
  below_threshold.flow_speed *= (40.0 / d.magnetic_reynolds) * 0.99;
  auto d_below = evaluate(below_threshold);
  std::cout << "\nBelow threshold - Active: " << (d_below.active ? "true" : "false") << std::endl;

  if (d_below.active) {
    std::cout << "FAIL: Should be inactive below threshold" << std::endl;
    return 1;
  }

  if (d_below.moment != 0.0) {
    std::cout << "FAIL: Moment should be zero below threshold" << std::endl;
    return 1;
  }

  CoreInputs above_threshold = ref;
  above_threshold.flow_speed *= (40.0 / d.magnetic_reynolds) * 1.01;
  auto d_above = evaluate(above_threshold);
  std::cout << "Above threshold - Active: " << (d_above.active ? "true" : "false") << std::endl;

  if (!d_above.active) {
    std::cout << "FAIL: Should be active above threshold" << std::endl;
    return 1;
  }

  if (d_above.moment == 0.0) {
    std::cout << "FAIL: Moment should be nonzero above threshold" << std::endl;
    return 1;
  }

  CoreInputs high_density = ref;
  high_density.density *= 4.0;
  auto d_high = evaluate(high_density);
  double moment_ratio = d_high.moment / d.moment;
  std::cout << "\nMoment ratio (density x4): " << moment_ratio << std::endl;

  if (std::abs(moment_ratio - 2.0) > 1e-10) {
    std::cout << "FAIL: Moment should double with 4x density" << std::endl;
    return 1;
  }

  std::cout << "\nAll magnetism tests passed!" << std::endl;
  return 0;
}
