#pragma once

namespace planetary::magnetism {

struct CoreInputs {
  double outer_radius;
  double inner_radius;
  double density;
  double spin;
  double conductivity;
  double flow_speed;
};

struct Dipole {
  double magnetic_reynolds;
  double moment;
  bool active;
};

CoreInputs earth_core_reference();
Dipole evaluate(const CoreInputs &);
double field_strength(double moment, double radius, double latitude_rad);

}
