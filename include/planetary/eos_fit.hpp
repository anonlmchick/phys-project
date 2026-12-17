#pragma once

#include <planetary/eos.hpp>
#include <span>
#include <cstddef>

namespace planetary::eos {

struct FitSample {
  double density;
  double u;
  double pressure;
  double weight = 1.0;
};

struct FitOptions {
  double rho0_min;
  double rho0_max;
  int grid_points = 129;
  int refinements = 3;

  double stability_density = 0.0;
};

struct TillotsonFit {
  Tillotson material;
  double weighted_rms_pressure_error;
  double max_pressure_error;
  std::size_t samples;

  double min_cold_slope;
};

TillotsonFit fit_tillotson(std::span<const FitSample> samples, const Tillotson &baseline,
                           FitOptions options);

}
