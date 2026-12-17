#pragma once

#include <cstdint>
#include "planetary/sph_kernel.hpp"
#include "planetary/eos.hpp"
#include "planetary/density.hpp"
#include "planetary/sph_pair.hpp"

namespace planetary {
namespace sph {

struct HydroInput {
  Vec3 v;
  double u;
  planetary::eos::Tillotson material;
  Vec3 equilibrium_acceleration{};
  double reference_pressure = -1.0;
};

struct HydroRate {
  Vec3 acceleration;
  double du;
  std::uint32_t flags;
  double max_approaching_mu_abs;
};

struct PairLink;
struct HydroScratch {
  HydroParticle *primitive;
  std::uint32_t *flags;
  const int *offsets = nullptr;
  const PairLink *links = nullptr;
  unsigned long long *pair_peaks = nullptr;
};

void launch_hydro(const DensityInput *particles, const HydroInput *inputs, DensityResult *density,
                  HydroScratch scratch, HydroRate *rates, int count, DensityOptions options,
                  double alpha, double beta, cudaStream_t stream = nullptr);

}
}
