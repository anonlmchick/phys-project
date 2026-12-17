#include "planetary/dipole.hpp"
#include "planetary/prem.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace planetary::magnetism {

namespace {
constexpr double MU0 = 4.0 * std::numbers::pi * 1e-7;
}

CoreInputs earth_core_reference() {
  constexpr double r_c = 3480000.0;
  constexpr double r_ic = 1221500.0;
  constexpr double volume = (4.0 / 3.0) * std::numbers::pi * (r_c * r_c * r_c - r_ic * r_ic * r_ic);
  const double mass = prem::sample(r_c).enclosed_mass - prem::sample(r_ic).enclosed_mass;
  const double density = mass / volume;
  return {r_c, r_ic, density, 7.2921159e-5, 1e6, 5e-4};
}

Dipole evaluate(const CoreInputs &input) {
  const double r_c = input.outer_radius;
  const double r_ic = input.inner_radius;
  const double density = input.density;
  const double spin = input.spin;
  const double sigma = input.conductivity;
  const double flow = input.flow_speed;

  if (!std::isfinite(r_c) || !std::isfinite(r_ic) || !std::isfinite(density) ||
      !std::isfinite(spin) || !std::isfinite(sigma) || !std::isfinite(flow)) {
    throw std::invalid_argument("All inputs must be finite");
  }
  if (r_c <= 0.0 || density <= 0.0 || sigma <= 0.0) {
    throw std::invalid_argument("Radii, density, and conductivity must be positive");
  }
  if (spin < 0.0 || flow < 0.0) {
    throw std::invalid_argument("Spin and flow speed must be non-negative");
  }
  if (r_ic < 0.0 || r_ic >= r_c) {
    throw std::invalid_argument("Inner radius must be non-negative and less than outer radius");
  }

  const double delta_r = r_c - r_ic;
  const double Rm = MU0 * sigma * flow * delta_r;
  if (!std::isfinite(Rm)) {
    throw std::overflow_error("Magnetic Reynolds number overflow");
  }
  const bool active = (Rm > 40.0) && (spin > 0.0);

  double moment = 0.0;
  if (active) {
    static const CoreInputs ref = earth_core_reference();
    const double scale = std::pow(r_c / ref.outer_radius, 3.0);
    const double property_ratio =
        (density * spin / sigma) / (ref.density * ref.spin / ref.conductivity);
    moment = 7.8e22 * scale * std::sqrt(property_ratio);
    if (!std::isfinite(moment)) {
      throw std::overflow_error("Moment overflow");
    }
  }

  return {Rm, moment, active};
}

double field_strength(double moment, double radius, double latitude_rad) {
  if (!std::isfinite(moment) || !std::isfinite(radius) || !std::isfinite(latitude_rad)) {
    throw std::invalid_argument("All inputs must be finite");
  }
  if (radius <= 0.0) {
    throw std::invalid_argument("Radius must be positive");
  }
  if (std::abs(latitude_rad) > std::numbers::pi / 2.0) {
    throw std::invalid_argument("Latitude must be between -π/2 and π/2");
  }
  if (moment < 0.0) {
    throw std::invalid_argument("Moment must be non-negative");
  }

  const double sin_lat = std::sin(latitude_rad);
  const double field = (MU0 / (4.0 * std::numbers::pi)) * (moment / (radius * radius * radius)) *
                       std::sqrt(1.0 + 3.0 * sin_lat * sin_lat);
  if (!std::isfinite(field)) {
    throw std::overflow_error("Field strength overflow");
  }
  return field;
}

}
