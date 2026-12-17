#include "planetary/orbit.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace planetary {
namespace {

constexpr int kMaxBodies = 1 << 20;

__global__ void kdk_half_kick_kernel(GravityBody *__restrict__ bodies,
                                     Velocity *__restrict__ velocity,
                                     const GravityField *__restrict__ field, int count,
                                     double half_dt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  const double dt_half = half_dt;
  velocity[i].x += field[i].ax * dt_half;
  velocity[i].y += field[i].ay * dt_half;
  velocity[i].z += field[i].az * dt_half;
}

__global__ void kdk_drift_kernel(GravityBody *__restrict__ bodies,
                                 const Velocity *__restrict__ velocity, int count, double dt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  bodies[i].x += velocity[i].x * dt;
  bodies[i].y += velocity[i].y * dt;
  bodies[i].z += velocity[i].z * dt;
}

}

void launch_kdk_step(GravityBody *bodies, Velocity *velocity, GravityField *field, int count,
                     double dt, cudaStream_t stream) {

  if (count < 0 || count > kMaxBodies) {
    throw std::runtime_error("launch_kdk_step: invalid count");
  }
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::runtime_error("launch_kdk_step: invalid dt");
  }
  if (count == 0) {

    return;
  }
  if (bodies == nullptr || velocity == nullptr || field == nullptr) {
    throw std::runtime_error("launch_kdk_step: null device pointer");
  }

  constexpr int threads = 256;
  const int blocks = (count + threads - 1) / threads;

  cudaError_t err = cudaGetLastError();
  (void)err;

  kdk_half_kick_kernel<<<blocks, threads, 0, stream>>>(bodies, velocity, field, count, 0.5 * dt);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("launch_kdk_step: kick (1/2) launch failed: " +
                             std::string(cudaGetErrorString(err)));
  }

  kdk_drift_kernel<<<blocks, threads, 0, stream>>>(bodies, velocity, count, dt);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("launch_kdk_step: drift launch failed: " +
                             std::string(cudaGetErrorString(err)));
  }

  launch_gravity(bodies, field, count, stream);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("launch_kdk_step: regravity launch failed: " +
                             std::string(cudaGetErrorString(err)));
  }

  kdk_half_kick_kernel<<<blocks, threads, 0, stream>>>(bodies, velocity, field, count, 0.5 * dt);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("launch_kdk_step: kick (2/2) launch failed: " +
                             std::string(cudaGetErrorString(err)));
  }
}

}
