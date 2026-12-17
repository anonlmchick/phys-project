#ifndef PLANETARY_IMPACT_SEED_HPP
#define PLANETARY_IMPACT_SEED_HPP

#include "planetary/impact_orbit.hpp"
#include "planetary/materials.hpp"

#include <cstdint>
#include <cstddef>
#include <array>
#include <vector>
#include <string>

namespace planetary {
namespace impact {

struct ImpactParticleSeed {
  std::uint64_t id;
  std::uint32_t body;
  std::uint32_t layer;
  MaterialId material;
  double mass;
  std::array<double, 3> position;
  std::array<double, 3> velocity;
  double density_reference;
  double pressure_reference;
  double temperature;
  double internal_energy;
  double h;
  double eta_override = 0.0;
};

struct ImpactSeed {
  OrbitState orbit;
  std::size_t earth_count;
  std::vector<ImpactParticleSeed> particles;
};

void load_theia(ImpactSeed &seed, const std::string &text);
void load_rotating_earth(ImpactSeed &seed, const std::string &text);

ImpactSeed generate_impact_seed(std::size_t count, std::uint64_t seed,
                                const OrbitState &orbit = default_earth_theia(), double eta = 1.2,
                                bool stagger_shells = false);

}
}

#endif
