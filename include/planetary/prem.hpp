#pragma once
#include <vector>
#include <cstddef>

namespace planetary::prem {

constexpr double radius_m = 6371000.0;
constexpr double G = 6.674e-11;

enum class Layer { inner_core, outer_core, lower_mantle, transition, upper_mantle, crust, ocean };

struct Sample {
  double radius;
  double density;
  double pressure;
  double enclosed_mass;
  Layer layer;
};

Sample sample(double radius_m);
std::vector<Sample> table(double spacing_m = 1000.0);
double axial_moment();

}
