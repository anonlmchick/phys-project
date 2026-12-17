#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "planetary/hydro.hpp"

namespace planetary {
namespace sph {

struct RelaxationOptions {
  Vec3 center;
  Vec3 center_velocity;
  Vec3 angular_velocity;
  double damping_rate;
  double dt;
};

struct RelaxationMeasurement {
  double residual_before;
  double residual_after;
  double removed_corotating_energy;
  double removed_inertial_energy;
};

void launch_relaxation_damping(const DensityInput *position, const HydroInput *input,
                               HydroInput *candidate, RelaxationMeasurement *measurements,
                               std::uint32_t *status, int count, RelaxationOptions options,
                               cudaStream_t stream = nullptr);

}
}
