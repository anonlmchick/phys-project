#include "planetary/timestep.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <climits>

namespace planetary {
namespace sph {
namespace {

__device__ TimestepResult particle_timestep(const HydroInput *inputs,
                                            const HydroParticle *primitives, const HydroRate *rates,
                                            const GravityField *gravity, int index, double alpha,
                                            double beta, TimestepOptions options) {
  const double u = inputs[index].u;
  const double h = primitives[index].h;
  const double c = primitives[index].sound_speed;
  const double mu = rates[index].max_approaching_mu_abs;
  const double du = rates[index].du;
  const std::uint32_t flags = rates[index].flags;
  const double ax = rates[index].acceleration.x + (gravity ? gravity[index].ax : 0.0);
  const double ay = rates[index].acceleration.y + (gravity ? gravity[index].ay : 0.0);
  const double az = rates[index].acceleration.z + (gravity ? gravity[index].az : 0.0);
  const double signal = c + 1.2 * (alpha * c + beta * mu);
  const double norm = ::hypot(::hypot(ax, ay), az);

  if ((flags & ~4u) != 0u || u < 0.0 || h <= 0.0 || c < 0.0 || mu < 0.0 || !std::isfinite(u) ||
      !std::isfinite(h) || !std::isfinite(c) || !std::isfinite(mu) || !std::isfinite(du) ||
      !std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az) || !std::isfinite(signal) ||
      !std::isfinite(norm)) {
    TimestepResult invalid_result{0.0, index, TimestepLimit::invalid, flags | 1u};
    return invalid_result;
  }

  const double dt_cfl = (signal > 0.0) ? options.cfl * h / signal : CUDART_INF;
  const double dt_acc = (norm > 0.0) ? options.acceleration_factor * sqrt(h / norm) : CUDART_INF;
  const double dt_heat =
      (du > 0.0) ? options.heating_factor * fmax(u, options.u_floor) / du : CUDART_INF;

  if (!(dt_cfl > 0.0) || !(dt_acc > 0.0) || !(dt_heat > 0.0)) {
    TimestepResult invalid_result{0.0, index, TimestepLimit::invalid, flags | 1u};
    return invalid_result;
  }

  TimestepResult best{dt_cfl, index, TimestepLimit::cfl, flags};
  if (dt_acc < best.dt) {
    best.dt = dt_acc;
    best.limit = TimestepLimit::acceleration;
  }
  if (dt_heat < best.dt) {
    best.dt = dt_heat;
    best.limit = TimestepLimit::heating;
  }
  if (du > 0.0 && u < options.u_floor)
    best.flags |= 16u;

  return best;
}

__device__ TimestepResult merge(TimestepResult a, TimestepResult b) {
  TimestepResult result;

  if (a.dt < b.dt) {
    result.dt = a.dt;
    result.particle = a.particle;
    result.limit = a.limit;
  } else if (b.dt < a.dt) {
    result.dt = b.dt;
    result.particle = b.particle;
    result.limit = b.limit;
  } else {

    if (a.particle < b.particle) {
      result.dt = a.dt;
      result.particle = a.particle;
      result.limit = a.limit;
    } else {
      result.dt = b.dt;
      result.particle = b.particle;
      result.limit = b.limit;
    }
  }

  result.flags = a.flags | b.flags;
  return result;
}

__global__ void compute_particle_timesteps(const HydroInput *inputs,
                                           const HydroParticle *primitives, const HydroRate *rates,
                                           const GravityField *gravity, int count, double alpha,
                                           double beta, TimestepOptions options,
                                           TimestepResult *scratch) {
  __shared__ TimestepResult shared[timestep_block_size];

  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + tid;

  TimestepResult neutral;
  neutral.dt = CUDART_INF;
  neutral.particle = INT_MAX;
  neutral.limit = TimestepLimit::maximum;
  neutral.flags = 0u;

  TimestepResult local = neutral;
  if (idx < count) {
    local = particle_timestep(inputs, primitives, rates, gravity, idx, alpha, beta, options);
  }

  shared[tid] = local;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] = merge(shared[tid], shared[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    scratch[blockIdx.x] = shared[0];
  }
}

__global__ void reduce_timesteps(TimestepResult *scratch, int scratch_count, TimestepResult *output,
                                 double maximum_dt, double minimum_dt) {
  __shared__ TimestepResult shared[timestep_block_size];

  int tid = threadIdx.x;

  TimestepResult neutral;
  neutral.dt = CUDART_INF;
  neutral.particle = INT_MAX;
  neutral.limit = TimestepLimit::maximum;
  neutral.flags = 0u;

  TimestepResult local = neutral;

  for (int i = tid; i < scratch_count; i += blockDim.x) {
    local = merge(local, scratch[i]);
  }

  shared[tid] = local;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared[tid] = merge(shared[tid], shared[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    TimestepResult result = shared[0];

    if (result.dt > maximum_dt) {
      result.dt = maximum_dt;
      result.particle = -1;
      result.limit = TimestepLimit::maximum;
    }

    if (result.limit != TimestepLimit::invalid && result.dt < minimum_dt) {
      result.flags |= timestep_minimum_flag;
    }

    output[0] = result;
  }
}

}

void launch_timestep(const HydroInput *inputs, const HydroParticle *primitives,
                     const HydroRate *rates, const GravityField *gravity, int count, double alpha,
                     double beta, TimestepOptions options, TimestepResult *scratch,
                     int scratch_count, TimestepResult *output, cudaStream_t stream) {

  if (count < 1 || count > (1 << 20)) {
    throw std::invalid_argument("count must be in range [1, 1<<20]");
  }

  if (!inputs || !primitives || !rates) {
    throw std::invalid_argument("inputs, primitives, and rates must not be null");
  }

  if (!scratch || !output) {
    throw std::invalid_argument("scratch and output must not be null");
  }

  if (scratch == output) {
    throw std::invalid_argument("scratch and output must not be the same pointer");
  }

  if (scratch_count < 1) {
    throw std::invalid_argument("scratch_count must be positive");
  }

  if (!std::isfinite(alpha) || alpha < 0.0) {
    throw std::invalid_argument("alpha must be finite and non-negative");
  }

  if (!std::isfinite(beta) || beta < 0.0) {
    throw std::invalid_argument("beta must be finite and non-negative");
  }

  if (!std::isfinite(options.cfl) || options.cfl <= 0.0) {
    throw std::invalid_argument("cfl must be finite and positive");
  }

  if (!std::isfinite(options.acceleration_factor) || options.acceleration_factor <= 0.0) {
    throw std::invalid_argument("acceleration_factor must be finite and positive");
  }

  if (!std::isfinite(options.heating_factor) || options.heating_factor <= 0.0) {
    throw std::invalid_argument("heating_factor must be finite and positive");
  }

  if (!std::isfinite(options.u_floor) || options.u_floor <= 0.0) {
    throw std::invalid_argument("u_floor must be finite and positive");
  }

  if (!std::isfinite(options.maximum_dt) || options.maximum_dt <= 0.0) {
    throw std::invalid_argument("maximum_dt must be finite and positive");
  }

  if (!std::isfinite(options.minimum_dt) || options.minimum_dt < 0.0 ||
      options.minimum_dt > options.maximum_dt) {
    throw std::invalid_argument("minimum_dt must be finite, non-negative, and <= maximum_dt");
  }

  int num_blocks = (count + timestep_block_size - 1) / timestep_block_size;

  if (num_blocks > scratch_count) {
    throw std::invalid_argument("scratch_count is too small for the given count");
  }

  compute_particle_timesteps<<<num_blocks, timestep_block_size, 0, stream>>>(
      inputs, primitives, rates, gravity, count, alpha, beta, options, scratch);

  cudaError_t err1 = cudaGetLastError();
  if (err1 != cudaSuccess) {
    throw std::runtime_error("CUDA error in compute_particle_timesteps: " +
                             std::string(cudaGetErrorString(err1)));
  }

  reduce_timesteps<<<1, timestep_block_size, 0, stream>>>(scratch, num_blocks, output,
                                                          options.maximum_dt, options.minimum_dt);

  cudaError_t err2 = cudaGetLastError();
  if (err2 != cudaSuccess) {
    throw std::runtime_error("CUDA error in reduce_timesteps: " +
                             std::string(cudaGetErrorString(err2)));
  }
}

}
}
