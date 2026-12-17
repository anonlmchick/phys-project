#include "planetary/impact_orbit.hpp"

namespace planetary {
namespace impact {

OrbitState calculate_orbit(double mass1, double mass2, double radius1, double radius2, double r0,
                           double angle_deg, double v_inf, double spin1, double spin2) {

  if (!std::isfinite(mass1) || !std::isfinite(mass2) || !std::isfinite(radius1) ||
      !std::isfinite(radius2) || !std::isfinite(r0) || !std::isfinite(angle_deg) ||
      !std::isfinite(v_inf) || !std::isfinite(spin1) || !std::isfinite(spin2)) {
    throw std::invalid_argument("All input fields must be finite");
  }

  if (mass1 <= 0 || mass2 <= 0)
    throw std::invalid_argument("Masses must be positive");
  if (radius1 <= 0 || radius2 <= 0)
    throw std::invalid_argument("Radii must be positive");
  if (r0 <= radius1 + radius2)
    throw std::invalid_argument("r0 must exceed sum of radii");
  if (angle_deg < 0 || angle_deg >= 90)
    throw std::invalid_argument("Angle must be in [0,90)");
  if (v_inf < 0)
    throw std::invalid_argument("v_inf must be non-negative");

  const double total = mass1 + mass2;
  const double R = radius1 + radius2;
  const double mu = G * total;
  const double v0_squared = v_inf * v_inf + 2 * mu / r0;
  const double vc_squared = v_inf * v_inf + 2 * mu / R;

  if (!std::isfinite(total) || total <= 0)
    throw std::runtime_error("Invalid total mass");
  if (!std::isfinite(R) || R <= 0)
    throw std::runtime_error("Invalid contact distance");
  if (!std::isfinite(mu) || mu <= 0)
    throw std::runtime_error("Invalid gravitational parameter");
  if (!std::isfinite(v0_squared) || v0_squared <= 0)
    throw std::runtime_error("Invalid initial velocity squared");
  if (!std::isfinite(vc_squared) || vc_squared <= 0)
    throw std::runtime_error("Invalid contact velocity squared");

  const double vc = std::sqrt(vc_squared);
  const double b = std::sin(angle_deg * std::numbers::pi / 180.0);
  const double H = R * (vc * b);
  const double vy = H / r0;
  const double vr_squared = v0_squared - vy * vy;

  if (!std::isfinite(H))
    throw std::runtime_error("Invalid angular momentum");
  if (!std::isfinite(vr_squared) || vr_squared <= 0)
    throw std::runtime_error("Invalid radial velocity squared");

  const double vx = -std::sqrt(vr_squared);

  OrbitState state{};
  state.mass1 = mass1;
  state.mass2 = mass2;
  state.radius1 = radius1;
  state.radius2 = radius2;
  state.r0 = r0;
  state.angle_deg = angle_deg;
  state.v_inf = v_inf;
  state.spin1 = spin1;
  state.spin2 = spin2;
  state.total_mass = total;
  state.mu = mu;
  state.R_contact = R;
  state.contact_speed = vc;
  state.specific_angular_momentum = H;
  state.contact_impact_parameter = b;

  state.rel_pos[0] = r0;
  state.rel_pos[1] = 0.0;
  state.rel_pos[2] = 0.0;

  state.rel_vel[0] = vx;
  state.rel_vel[1] = vy;
  state.rel_vel[2] = 0.0;

  const double factor1 = -mass2 / total;
  const double factor2 = mass1 / total;

  for (int i = 0; i < 3; ++i) {
    state.pos1[i] = factor1 * state.rel_pos[i];
    state.pos2[i] = factor2 * state.rel_pos[i];
    state.vel1[i] = factor1 * state.rel_vel[i];
    state.vel2[i] = factor2 * state.rel_vel[i];
  }

  return state;
}

OrbitState default_earth_theia() {
  constexpr double earth_mass = 5.9722e24;
  return calculate_orbit(earth_mass, 0.1 * earth_mass, 6371000.0, 3390000.0,
                         3.0 * (6371000.0 + 3390000.0), 45.0, 0.0, 0.0, 0.0);
}

}
}
