#pragma once

#include <cmath>
#include <stdexcept>
#include <numbers>

namespace planetary {
namespace impact {

constexpr double G = 6.674e-11;

struct OrbitState {

  double mass1;
  double mass2;
  double radius1;
  double radius2;
  double r0;
  double angle_deg;
  double v_inf;
  double spin1;
  double spin2;

  double total_mass;
  double mu;
  double R_contact;
  double contact_speed;
  double specific_angular_momentum;
  double contact_impact_parameter;

  double rel_pos[3];
  double rel_vel[3];

  double pos1[3];
  double pos2[3];
  double vel1[3];
  double vel2[3];
};

OrbitState calculate_orbit(double mass1, double mass2, double radius1, double radius2, double r0,
                           double angle_deg, double v_inf = 0.0, double spin1 = 0.0,
                           double spin2 = 0.0);

OrbitState default_earth_theia();

}
}
