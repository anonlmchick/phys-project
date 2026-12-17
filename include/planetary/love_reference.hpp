#pragma once
#include <vector>
#include <stdexcept>

namespace planetary::love {

struct Segment {
  double x_hi;
  double a[4];
};

struct Result {
  double eta_surface;
  double k2;
  double h2;
  double mass_kg;
  double moi_factor;
  int steps_per_segment;
};

std::vector<Segment> prem_segments();
Result fluid_love(const std::vector<Segment> &segs, double radius_m, int steps_per_segment);
double darwin_radau_k2(double moi_factor);

}
