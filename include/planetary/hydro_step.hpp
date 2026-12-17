#pragma once

#include <cstdint>
#include "planetary/hydro.hpp"
#include "planetary/density.hpp"
#include "planetary/gravity.hpp"
#include "planetary/gravity_tree.hpp"

namespace planetary {
namespace sph {

struct GravityStepScratch {
  GravityBody *bodies{};
  GravityField *fields{};
  const double *smoothing_lengths{};
  GravityTree *tree = nullptr;
  GravityTreeOptions tree_options{};
};

struct HydroStepBuffers {
  DensityInput *position;
  HydroInput *input;
  DensityResult *density;
  HydroScratch scratch;
  HydroRate *rates;
  std::uint32_t *status;
  GravityStepScratch gravity{};
  HydroRate *kdk_scratch{};
};

void launch_prepare_hydro_step(const DensityInput *base_position, const HydroInput *base_input,
                               HydroStepBuffers buffers, int count, DensityOptions options,
                               double alpha, double beta, cudaStream_t stream = nullptr);

void launch_hydro_kdk_prepared(const DensityInput *base_position, const HydroInput *base_input,
                               HydroStepBuffers buffers, int count, DensityOptions options,
                               double alpha, double beta, double dt, cudaStream_t stream = nullptr);

void launch_hydro_step(const DensityInput *base_position, const HydroInput *base_input,
                       HydroStepBuffers buffers, int count, DensityOptions options, double alpha,
                       double beta, double dt, cudaStream_t stream = nullptr);

void launch_hydro_kdk(const DensityInput *base_position, const HydroInput *base_input,
                      HydroStepBuffers buffers, int count, DensityOptions options, double alpha,
                      double beta, double dt, cudaStream_t stream = nullptr);

}
}
