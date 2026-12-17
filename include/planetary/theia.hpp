#pragma once

#include <stdexcept>

namespace planetary {
namespace impact {

struct TheiaSample {
  double density;
  double pressure;
  double enclosed_mass;
  bool core;
};

class TheiaProfile {
public:
  TheiaProfile(double mass, double radius, double core_mass_fraction = 0.30,
               double density_ratio = 2.3);

  TheiaSample sample(double r) const;
  double core_radius() const noexcept { return r_c_; }
  double radius() const noexcept { return R_; }
  double mass() const noexcept { return M_; }

private:
  double mantle_pressure(double r) const;
  double M_;
  double R_;
  double f_;
  double q_;
  double r_c_;
  double rho_m_;
  double rho_c_;
  double p_c_;
};

}
}
