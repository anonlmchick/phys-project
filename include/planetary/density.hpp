#pragma once

#include <cstdint>
#include "planetary/sph_kernel.hpp"

namespace planetary {
namespace sph {

struct DensityInput {
  Vec3 x;
  double mass;
  double initial_h;
  double rho_scale = 1.0;
  double eta_override = 0.0;
};

struct DensityResult {
  double rho;
  double h;
  double residual;
  std::uint32_t neighbors;
  std::uint32_t iterations;
  std::uint32_t flags;
};

inline constexpr int support_stride = 1281;
struct DensityOptions {

  double eta;
  double h_min;
  double h_max;
  double relative_tolerance;
  int max_iterations;
  bool fixed_h = false;

  DensityInput *support_origin = nullptr;
  int *refresh = nullptr;
  int *support = nullptr;
};

enum DensityFlags : std::uint32_t {
  DENSITY_INVALID_INPUT = 1,
  DENSITY_MISSING_LOWER = 2,
  DENSITY_MISSING_UPPER = 4,
  DENSITY_ITERATION_LIMIT = 8
};

void launch_density(const DensityInput *particles, DensityResult *output, int count,
                    DensityOptions options, cudaStream_t stream = nullptr);

}
}
