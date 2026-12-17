#include "planetary/theia.hpp"
#include "planetary/impact_orbit.hpp"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace planetary {
namespace impact {

namespace {
constexpr double four_pi_over_3 = 4.0 * std::numbers::pi_v<double> / 3.0;
constexpr double four_pi_G_over_3 = 4.0 * std::numbers::pi_v<double> * planetary::impact::G / 3.0;
}

TheiaProfile::TheiaProfile(double mass, double radius, double core_mass_fraction,
                           double density_ratio)
    : M_(mass), R_(radius), f_(core_mass_fraction), q_(density_ratio) {
  if (!std::isfinite(M_) || !std::isfinite(R_) || !std::isfinite(f_) || !std::isfinite(q_)) {
    throw std::invalid_argument("All inputs must be finite");
  }
  if (M_ <= 0.0 || R_ <= 0.0) {
    throw std::invalid_argument("Mass and radius must be positive");
  }
  if (f_ <= 0.0 || f_ >= 1.0) {
    throw std::invalid_argument("Core mass fraction must be in (0, 1)");
  }
  if (q_ < 1.0) {
    throw std::invalid_argument("Density ratio must be >= 1");
  }

  const double w = f_ / (q_ * (1.0 - f_) + f_);
  r_c_ = R_ * std::cbrt(w);
  if (!std::isfinite(r_c_)) {
    throw std::overflow_error("Core radius is not representable");
  }
  if (!(0.0 < r_c_ && r_c_ < R_)) {
    throw std::overflow_error("Core radius is not representable");
  }

  const double mean_density = M_ / (four_pi_over_3 * R_ * R_ * R_);
  rho_m_ = mean_density / (1.0 + (q_ - 1.0) * w);
  rho_c_ = q_ * rho_m_;
  if (!std::isfinite(rho_m_) || !std::isfinite(rho_c_)) {
    throw std::overflow_error("Densities are not representable");
  }
  if (!(rho_m_ > 0.0 && rho_c_ > 0.0)) {
    throw std::overflow_error("Densities are not representable");
  }

  p_c_ = mantle_pressure(r_c_);
  if (!std::isfinite(p_c_)) {
    throw std::overflow_error("Central pressure is not representable");
  }
  if (!(p_c_ >= 0.0)) {
    throw std::overflow_error("Central pressure is not representable");
  }

  const double center_pressure = sample(0.0).pressure;
  if (!std::isfinite(center_pressure) || !(center_pressure > 0.0)) {
    throw std::overflow_error("Center pressure is not representable");
  }

  const double surface_mass = sample(R_).enclosed_mass;
  if (!std::isfinite(surface_mass) || !(surface_mass > 0.0)) {
    throw std::overflow_error("Surface mass is not representable");
  }
}

double TheiaProfile::mantle_pressure(double r) const {
  return four_pi_G_over_3 * rho_m_ *
         (rho_m_ * (R_ * R_ - r * r) / 2.0 +
          (rho_c_ - rho_m_) * r_c_ * r_c_ * r_c_ * (1.0 / r - 1.0 / R_));
}

TheiaSample TheiaProfile::sample(double r) const {
  if (!std::isfinite(r)) {
    throw std::invalid_argument("Radius must be finite");
  }
  if (r < 0.0 || r > R_) {
    throw std::out_of_range("Radius out of range");
  }

  TheiaSample s;
  s.core = (r < r_c_);

  if (s.core) {
    s.density = rho_c_;
    s.enclosed_mass = four_pi_over_3 * rho_c_ * r * r * r;
    s.pressure = p_c_ + 2.0 * std::numbers::pi_v<double> * planetary::impact::G * rho_c_ * rho_c_ /
                            3.0 * (r_c_ * r_c_ - r * r);
  } else {
    s.density = rho_m_;
    s.enclosed_mass =
        four_pi_over_3 * (rho_m_ * r * r * r + (rho_c_ - rho_m_) * r_c_ * r_c_ * r_c_);
    s.pressure = mantle_pressure(r);
  }

  return s;
}

}
}
