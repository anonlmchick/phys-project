#include "planetary/gravity.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <string>

namespace planetary {

namespace {
constexpr int tile_size = 128;

__global__ void gravity_kernel(const GravityBody *__restrict__ bodies,
                               GravityField *__restrict__ fields, std::size_t count) {
  __shared__ GravityBody tile[tile_size];

  const double G = gravitational_constant;
  const std::size_t i = blockIdx.x * tile_size + threadIdx.x;

  double xi = 0.0, yi = 0.0, zi = 0.0, hi = 0.0;
  const bool active = (i < count);

  if (active) {
    const GravityBody b = bodies[i];
    xi = b.x;
    yi = b.y;
    zi = b.z;
    hi = b.h;
  }

  double ax = 0.0, ay = 0.0, az = 0.0, phi = 0.0;

  for (std::size_t base = 0; base < count; base += tile_size) {
    const std::size_t j = base + threadIdx.x;

    if (j < count) {
      tile[threadIdx.x] = bodies[j];
    }

    __syncthreads();

    const std::size_t limit = (base + tile_size < count) ? tile_size : (count - base);

    if (active) {
      for (std::size_t k = 0; k < limit; ++k) {
        const std::size_t global_j = base + k;
        if (global_j == i)
          continue;

        const GravityBody bj = tile[k];

        const double dx = xi - bj.x;
        const double dy = yi - bj.y;
        const double dz = zi - bj.z;
        const double eps = 0.25 * (hi + bj.h);
        const double r2 = dx * dx + dy * dy + dz * dz + eps * eps;
        const double inv = 1.0 / sqrt(r2);
        const double inv3 = inv * inv * inv;

        ax -= G * bj.mass * dx * inv3;
        ay -= G * bj.mass * dy * inv3;
        az -= G * bj.mass * dz * inv3;
        phi -= G * bj.mass * inv;
      }
    }

    __syncthreads();
  }

  if (active) {
    GravityField f;
    f.ax = ax;
    f.ay = ay;
    f.az = az;
    f.phi = phi;
    fields[i] = f;
  }
}
}

void launch_gravity(const GravityBody *bodies, GravityField *fields, int count,
                    cudaStream_t stream) {
  if (count == 0)
    return;

  if (count < 0 || !bodies || !fields) {
    throw std::invalid_argument("launch_gravity: invalid argument");
  }

  const std::size_t n = static_cast<std::size_t>(count);
  const std::size_t quotient = n / tile_size;
  const std::size_t remainder = n % tile_size;
  const std::size_t grid = quotient + (remainder != 0 ? 1 : 0);

  gravity_kernel<<<grid, tile_size, 0, stream>>>(bodies, fields, n);

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launch_gravity: ") + cudaGetErrorName(err));
  }
}

cudaDeviceProp cuda_device() {
  cudaDeviceProp prop{};
  int device = 0;

  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice: ") + cudaGetErrorName(err));
  }

  err = cudaGetDeviceProperties(&prop, device);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDeviceProperties: ") + cudaGetErrorName(err));
  }

  return prop;
}

}
