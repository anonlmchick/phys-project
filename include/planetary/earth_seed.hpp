#pragma once
#include <cstdint>
#include <vector>
#include "planetary/prem.hpp"

namespace planetary {

struct EarthSeedRecord {
  std::uint64_t id;
  prem::Layer layer;
  double mass;
  double x, y, z;
  double rho;
  double pressure;
  double h;
};

std::vector<EarthSeedRecord> generate_earth_seed(std::size_t n, std::uint64_t seed,
                                                 double target_mass, double eta = 1.2,
                                                 bool stagger_shells = false);

}
