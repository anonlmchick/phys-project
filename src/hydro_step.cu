#include "planetary/hydro_step.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace planetary {
namespace sph {

static __global__ void pack_step_gravity(const DensityInput *position,
                                         const double *smoothing_lengths, GravityBody *bodies,
                                         std::uint32_t *status, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  const DensityInput &input = position[i];
  double h = smoothing_lengths[i];

  bool valid = std::isfinite(input.x.x) && std::isfinite(input.x.y) && std::isfinite(input.x.z) &&
               std::isfinite(input.mass) && std::isfinite(h) && input.mass > 0 && h > 0;

  if (valid) {
    bodies[i] = {input.x.x, input.x.y, input.x.z, input.mass, h};
  } else {
    bodies[i] = {0, 0, 0, 0, 1};
    atomicOr(status, 1u);
  }
}

static void evaluate_step_gravity(const DensityInput *position, GravityStepScratch gravity,
                                  std::uint32_t *status, int count, int grid, int block,
                                  cudaStream_t stream) {
  if (gravity.fields == nullptr)
    return;

  pack_step_gravity<<<grid, block, 0, stream>>>(position, gravity.smoothing_lengths, gravity.bodies,
                                                status, count);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }

  if (gravity.tree) {
    gravity.tree->launch(gravity.bodies, gravity.fields, gravity.tree_options, stream);
  } else {
    launch_gravity(gravity.bodies, gravity.fields, count, stream);
  }
}

static __device__ bool is_valid_hydro_state(const DensityInput &pos, const HydroInput &input) {
  return std::isfinite(pos.x.x) && std::isfinite(pos.x.y) && std::isfinite(pos.x.z) &&
         std::isfinite(input.v.x) && std::isfinite(input.v.y) && std::isfinite(input.v.z) &&
         std::isfinite(input.u) && input.u >= 0.0;
}

__global__ void hydro_step_kernel(const DensityInput *base_pos, const HydroInput *base_input,
                                  DensityInput *pos, HydroInput *input, const HydroRate *rates,
                                  const DensityResult *density, double dt, double half_dt,
                                  int count, HydroScratch scratch, std::uint32_t *status,
                                  bool midpoint, const GravityField *gravity_field) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  DensityInput base_particle = base_pos[i];
  HydroInput base_hydro = base_input[i];
  double base_h = density[i].h;

  Vec3 drift_v;
  if (midpoint) {
    drift_v = base_input[i].v;
  } else {
    drift_v = input[i].v;
  }

  pos[i] = base_particle;
  pos[i].x.x += (midpoint ? half_dt : dt) * drift_v.x;
  pos[i].x.y += (midpoint ? half_dt : dt) * drift_v.y;
  pos[i].x.z += (midpoint ? half_dt : dt) * drift_v.z;
  pos[i].initial_h = base_h;

  input[i] = base_hydro;
  input[i].v.x += (midpoint ? half_dt : dt) * rates[i].acceleration.x;
  input[i].v.y += (midpoint ? half_dt : dt) * rates[i].acceleration.y;
  input[i].v.z += (midpoint ? half_dt : dt) * rates[i].acceleration.z;

  if (gravity_field != nullptr) {
    input[i].v.x += (midpoint ? half_dt : dt) * gravity_field[i].ax;
    input[i].v.y += (midpoint ? half_dt : dt) * gravity_field[i].ay;
    input[i].v.z += (midpoint ? half_dt : dt) * gravity_field[i].az;
  }

  input[i].u += (midpoint ? half_dt : dt) * rates[i].du;

  std::uint32_t flags = rates[i].flags;
  if (scratch.flags)
    flags |= scratch.flags[i];

  bool invalid = !is_valid_hydro_state(pos[i], input[i]);

  if (invalid || (flags & ~4u) != 0) {
    if (invalid)
      flags |= 1;
    pos[i] = base_particle;
    input[i] = base_hydro;
  }

  if (flags) {
    atomicOr(status, flags);
  }
}

__global__ void kdk_first_stage_kernel(const DensityInput *base_pos, const HydroInput *base_input,
                                       DensityInput *pos, HydroInput *input, const HydroRate *rates,
                                       const DensityResult *density, double dt, int count,
                                       HydroScratch scratch, std::uint32_t *status,
                                       const GravityField *gravity_field, HydroRate *kdk_scratch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  DensityInput base_particle = base_pos[i];
  HydroInput base_hydro = base_input[i];
  double base_h = density[i].h;

  Vec3 total_accel = rates[i].acceleration;
  if (gravity_field != nullptr) {
    total_accel.x += gravity_field[i].ax;
    total_accel.y += gravity_field[i].ay;
    total_accel.z += gravity_field[i].az;
  }

  kdk_scratch[i].acceleration = total_accel;
  kdk_scratch[i].du = rates[i].du;
  kdk_scratch[i].flags = rates[i].flags;

  pos[i] = base_particle;
  pos[i].x.x += dt * (base_hydro.v.x + 0.5 * dt * total_accel.x);
  pos[i].x.y += dt * (base_hydro.v.y + 0.5 * dt * total_accel.y);
  pos[i].x.z += dt * (base_hydro.v.z + 0.5 * dt * total_accel.z);
  pos[i].initial_h = base_h;

  input[i] = base_hydro;
  input[i].v.x += dt * total_accel.x;
  input[i].v.y += dt * total_accel.y;
  input[i].v.z += dt * total_accel.z;
  input[i].u += dt * rates[i].du;

  std::uint32_t flags = rates[i].flags;
  if (scratch.flags)
    flags |= scratch.flags[i];

  bool invalid = !is_valid_hydro_state(pos[i], input[i]);

  if (invalid || (flags & ~4u) != 0) {
    if (invalid)
      flags |= 1;
    pos[i] = base_particle;
    input[i] = base_hydro;
  }

  if (flags) {
    atomicOr(status, flags);
  }
}

__global__ void kdk_final_stage_kernel(const DensityInput *base_pos, const HydroInput *base_input,
                                       DensityInput *pos, HydroInput *input, const HydroRate *rates,
                                       const DensityResult *density, double dt, int count,
                                       HydroScratch scratch, std::uint32_t *status,
                                       const GravityField *gravity_field,
                                       const HydroRate *kdk_scratch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  DensityInput base_particle = base_pos[i];
  HydroInput base_hydro = base_input[i];
  double base_h = density[i].h;

  Vec3 total_accel = rates[i].acceleration;
  if (gravity_field != nullptr) {
    total_accel.x += gravity_field[i].ax;
    total_accel.y += gravity_field[i].ay;
    total_accel.z += gravity_field[i].az;
  }

  pos[i].initial_h = base_h;

  input[i] = base_hydro;
  input[i].v.x += 0.5 * dt * (kdk_scratch[i].acceleration.x + total_accel.x);
  input[i].v.y += 0.5 * dt * (kdk_scratch[i].acceleration.y + total_accel.y);
  input[i].v.z += 0.5 * dt * (kdk_scratch[i].acceleration.z + total_accel.z);

  input[i].u += 0.5 * dt * (kdk_scratch[i].du + rates[i].du);

  std::uint32_t flags = rates[i].flags;
  if (scratch.flags)
    flags |= scratch.flags[i];
  if (kdk_scratch[i].flags)
    flags |= kdk_scratch[i].flags;

  bool invalid = !is_valid_hydro_state(pos[i], input[i]);

  if (invalid || (flags & ~4u) != 0) {
    if (invalid)
      flags |= 1;
    pos[i] = base_particle;
    input[i] = base_hydro;
  }

  if (flags) {
    atomicOr(status, flags);
  }
}

static void validate_hydro_step_inputs(const DensityInput *base_position,
                                       const HydroInput *base_input, HydroStepBuffers buffers,
                                       int count, double alpha, double beta, double dt) {
  if (count < 0 || count > (1 << 20))
    throw std::invalid_argument("count out of range");
  if (count == 0)
    return;
  if (!base_position || !base_input || !buffers.position || !buffers.input || !buffers.density ||
      !buffers.rates || !buffers.status || !buffers.scratch.flags || !buffers.scratch.primitive) {
    throw std::invalid_argument("null pointers not allowed");
  }
  if (base_position == buffers.position || base_input == buffers.input) {
    throw std::invalid_argument("base and output arrays must not alias");
  }
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive");
  }
  if (!std::isfinite(alpha) || !std::isfinite(beta)) {
    throw std::invalid_argument("alpha and beta must be finite");
  }
  if (alpha < 0.0 || beta < 0.0) {
    throw std::invalid_argument("alpha and beta must be non-negative");
  }

  if (buffers.gravity.fields != nullptr) {
    if (!buffers.gravity.bodies || !buffers.gravity.smoothing_lengths) {
      throw std::invalid_argument("gravity buffers must be all present or all null");
    }
  } else {
    if (buffers.gravity.bodies || buffers.gravity.smoothing_lengths) {
      throw std::invalid_argument("gravity buffers must be all present or all null");
    }
  }
}

void launch_prepare_hydro_step(const DensityInput *base_position, const HydroInput *base_input,
                               HydroStepBuffers buffers, int count, DensityOptions options,
                               double alpha, double beta, cudaStream_t stream) {

  validate_hydro_step_inputs(base_position, base_input, buffers, count, alpha, beta, 1.0);
  if (count == 0)
    return;

  int block = 256;
  int grid = (count + block - 1) / block;

  cudaError_t err = cudaMemsetAsync(buffers.status, 0, sizeof(std::uint32_t), stream);
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));

  launch_hydro(base_position, base_input, buffers.density, buffers.scratch, buffers.rates, count,
               options, alpha, beta, stream);

  evaluate_step_gravity(base_position, buffers.gravity, buffers.status, count, grid, block, stream);
}

void launch_hydro_kdk_prepared(const DensityInput *base_position, const HydroInput *base_input,
                               HydroStepBuffers buffers, int count, DensityOptions options,
                               double alpha, double beta, double dt, cudaStream_t stream) {
  validate_hydro_step_inputs(base_position, base_input, buffers, count, alpha, beta, dt);
  if (count == 0)
    return;

  if (buffers.kdk_scratch == buffers.rates) {
    throw std::invalid_argument("kdk_scratch must not alias rates");
  }

  if (!buffers.kdk_scratch) {
    throw std::invalid_argument("kdk_scratch must be provided for KDK integrator");
  }

  int block = 256;
  int grid = (count + block - 1) / block;

  kdk_first_stage_kernel<<<grid, block, 0, stream>>>(
      base_position, base_input, buffers.position, buffers.input, buffers.rates, buffers.density,
      dt, count, buffers.scratch, buffers.status, buffers.gravity.fields, buffers.kdk_scratch);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));

  launch_hydro(buffers.position, buffers.input, buffers.density, buffers.scratch, buffers.rates,
               count, options, alpha, beta, stream);

  evaluate_step_gravity(buffers.position, buffers.gravity, buffers.status, count, grid, block,
                        stream);

  kdk_final_stage_kernel<<<grid, block, 0, stream>>>(
      base_position, base_input, buffers.position, buffers.input, buffers.rates, buffers.density,
      dt, count, buffers.scratch, buffers.status, buffers.gravity.fields, buffers.kdk_scratch);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

void launch_hydro_step(const DensityInput *base_position, const HydroInput *base_input,
                       HydroStepBuffers buffers, int count, DensityOptions options, double alpha,
                       double beta, double dt, cudaStream_t stream) {
  validate_hydro_step_inputs(base_position, base_input, buffers, count, alpha, beta, dt);
  if (count == 0)
    return;

  double half_dt = dt * 0.5;
  int block = 256;
  int grid = (count + block - 1) / block;

  cudaError_t err = cudaMemsetAsync(buffers.status, 0, sizeof(std::uint32_t), stream);
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));

  launch_hydro(base_position, base_input, buffers.density, buffers.scratch, buffers.rates, count,
               options, alpha, beta, stream);

  evaluate_step_gravity(base_position, buffers.gravity, buffers.status, count, grid, block, stream);

  hydro_step_kernel<<<grid, block, 0, stream>>>(
      base_position, base_input, buffers.position, buffers.input, buffers.rates, buffers.density,
      dt, half_dt, count, buffers.scratch, buffers.status, true, buffers.gravity.fields);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));

  launch_hydro(buffers.position, buffers.input, buffers.density, buffers.scratch, buffers.rates,
               count, options, alpha, beta, stream);

  evaluate_step_gravity(buffers.position, buffers.gravity, buffers.status, count, grid, block,
                        stream);

  hydro_step_kernel<<<grid, block, 0, stream>>>(
      base_position, base_input, buffers.position, buffers.input, buffers.rates, buffers.density,
      dt, half_dt, count, buffers.scratch, buffers.status, false, buffers.gravity.fields);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

void launch_hydro_kdk(const DensityInput *base_position, const HydroInput *base_input,
                      HydroStepBuffers buffers, int count, DensityOptions options, double alpha,
                      double beta, double dt, cudaStream_t stream) {
  validate_hydro_step_inputs(base_position, base_input, buffers, count, alpha, beta, dt);
  if (count == 0)
    return;

  if (buffers.kdk_scratch == buffers.rates) {
    throw std::invalid_argument("kdk_scratch must not alias rates");
  }

  if (!buffers.kdk_scratch) {
    throw std::invalid_argument("kdk_scratch must be provided for KDK integrator");
  }

  validate_hydro_step_inputs(base_position, base_input, buffers, count, alpha, beta, dt);
  launch_prepare_hydro_step(base_position, base_input, buffers, count, options, alpha, beta,
                            stream);
  launch_hydro_kdk_prepared(base_position, base_input, buffers, count, options, alpha, beta, dt,
                            stream);
}

}
}
