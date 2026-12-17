#include "planetary/impact_orbit.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
#include <iostream>

using namespace planetary::impact;

bool check(bool condition, const char *message) {
  if (!condition) {
    std::cout << "FAILED: " << message << std::endl;
    return false;
  }
  return true;
}

int main() {
  bool all_ok = true;

  const double default_contact_speed = 9478.16918920434;
  const double default_vx = -4995.433781052855;
  const double default_vy = 2234.025902306597;
  const double default_H = 65418980497.24407;

  OrbitState default_state = default_earth_theia();

  all_ok &= check(std::abs(default_state.contact_speed - default_contact_speed) < 1e-8,
                  "Default contact speed");
  all_ok &= check(std::abs(default_state.rel_vel[0] - default_vx) < 1e-8, "Default vx");
  all_ok &= check(std::abs(default_state.rel_vel[1] - default_vy) < 1e-8, "Default vy");
  all_ok &= check(std::abs(default_state.specific_angular_momentum - default_H) < 1e-3,
                  "Default specific angular momentum");

  double mass1 = 5.972e24;
  double mass2 = 7.348e22;
  double radius1 = 6.371e6;
  double radius2 = 1.737e6;
  double r0_test = 1e8;
  double angle_test = 30.0;
  double v_inf_test = 1200.0;

  OrbitState hyper_state =
      calculate_orbit(mass1, mass2, radius1, radius2, r0_test, angle_test, v_inf_test);

  double norm2_rel_vel = hyper_state.rel_vel[0] * hyper_state.rel_vel[0] +
                         hyper_state.rel_vel[1] * hyper_state.rel_vel[1] +
                         hyper_state.rel_vel[2] * hyper_state.rel_vel[2];
  double energy_check = 0.5 * norm2_rel_vel - hyper_state.mu / r0_test;
  all_ok &= check(std::abs(energy_check - 720000.0) < 1e-6, "Energy equation for hyperbolic orbit");

  all_ok &= check(
      std::abs(hyper_state.specific_angular_momentum - r0_test * hyper_state.rel_vel[1]) < 1e-3,
      "H = r0*vy");

  double pos_sum_x =
      (hyper_state.mass1 * hyper_state.pos1[0] + hyper_state.mass2 * hyper_state.pos2[0]) /
      (hyper_state.total_mass * r0_test);
  double pos_sum_y =
      (hyper_state.mass1 * hyper_state.pos1[1] + hyper_state.mass2 * hyper_state.pos2[1]) /
      (hyper_state.total_mass * r0_test);
  double pos_sum_z =
      (hyper_state.mass1 * hyper_state.pos1[2] + hyper_state.mass2 * hyper_state.pos2[2]) /
      (hyper_state.total_mass * r0_test);

  all_ok &= check(std::abs(pos_sum_x) < 1e-14, "Barycentric position x");
  all_ok &= check(std::abs(pos_sum_y) < 1e-14, "Barycentric position y");
  all_ok &= check(std::abs(pos_sum_z) < 1e-14, "Barycentric position z");

  double speed_magnitude = std::sqrt(hyper_state.rel_vel[0] * hyper_state.rel_vel[0] +
                                     hyper_state.rel_vel[1] * hyper_state.rel_vel[1] +
                                     hyper_state.rel_vel[2] * hyper_state.rel_vel[2]);
  double mom_sum_x =
      (hyper_state.mass1 * hyper_state.vel1[0] + hyper_state.mass2 * hyper_state.vel2[0]) /
      (hyper_state.total_mass * speed_magnitude);
  double mom_sum_y =
      (hyper_state.mass1 * hyper_state.vel1[1] + hyper_state.mass2 * hyper_state.vel2[1]) /
      (hyper_state.total_mass * speed_magnitude);
  double mom_sum_z =
      (hyper_state.mass1 * hyper_state.vel1[2] + hyper_state.mass2 * hyper_state.vel2[2]) /
      (hyper_state.total_mass * speed_magnitude);

  all_ok &= check(std::abs(mom_sum_x) < 1e-14, "Barycentric momentum x");
  all_ok &= check(std::abs(mom_sum_y) < 1e-14, "Barycentric momentum y");
  all_ok &= check(std::abs(mom_sum_z) < 1e-14, "Barycentric momentum z");

  OrbitState radial_state =
      calculate_orbit(mass1, mass2, radius1, radius2, r0_test, 0.0, v_inf_test);
  all_ok &= check(std::abs(radial_state.rel_vel[1]) < 1e-8, "Radial case vy = 0");
  all_ok &= check(radial_state.rel_vel[0] < 0, "Radial case vx < 0");

  bool throws;

  throws = false;
  try {
    calculate_orbit(mass1, mass2, -radius1, radius2, r0_test, angle_test, v_inf_test);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "Negative radius should throw invalid_argument");

  throws = false;
  try {
    calculate_orbit(mass1, mass2, radius1, radius2, r0_test, -10.0, v_inf_test);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "Negative angle should throw invalid_argument");

  throws = false;
  try {
    calculate_orbit(mass1, mass2, radius1, radius2, r0_test, 100.0, v_inf_test);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "Angle > 90 should throw invalid_argument");

  double radius_sum = radius1 + radius2;
  throws = false;
  try {
    calculate_orbit(mass1, mass2, radius1, radius2, radius_sum * 0.5, angle_test, v_inf_test);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "Separation <= radius sum should throw invalid_argument");

  throws = false;
  try {
    calculate_orbit(mass1, mass2, radius1, radius2, r0_test, angle_test, -100.0);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "Negative v_inf should throw invalid_argument");

  throws = false;
  try {
    calculate_orbit(std::nan(""), mass2, radius1, radius2, r0_test, angle_test, v_inf_test);
  } catch (const std::invalid_argument &) {
    throws = true;
  }
  all_ok &= check(throws, "NaN mass should throw invalid_argument");

  double max_double = std::numeric_limits<double>::max();
  throws = false;
  try {
    calculate_orbit(max_double, max_double, radius1, radius2, r0_test, angle_test, v_inf_test);
  } catch (const std::runtime_error &) {
    throws = true;
  }
  all_ok &= check(throws, "Max double masses should throw runtime_error");

  throws = false;
  try {
    calculate_orbit(mass1, mass2, 1e155, 1e155, 1e156, angle_test, 1e154);
  } catch (const std::runtime_error &) {
    throws = true;
  }
  all_ok &= check(throws, "Large radii should throw runtime_error");

  if (all_ok) {
    std::cout << "All tests passed!" << std::endl;
    return 0;
  } else {
    std::cout << "Some tests failed!" << std::endl;
    return 1;
  }
}
