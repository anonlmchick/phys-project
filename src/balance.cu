#include "planetary/balance.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace planetary {
namespace sph {

namespace {

__device__ __forceinline__ bool is_finite(double v) { return isfinite(v); }

__device__ __forceinline__ bool is_finite3(const Vec3 &v) {
  return is_finite(v.x) && is_finite(v.y) && is_finite(v.z);
}

__device__ __forceinline__ void merge(BalanceResult &a, const BalanceResult &b) {
  a.mass += b.mass;
  a.momentum[0] += b.momentum[0];
  a.momentum[1] += b.momentum[1];
  a.momentum[2] += b.momentum[2];
  a.angular_momentum[0] += b.angular_momentum[0];
  a.angular_momentum[1] += b.angular_momentum[1];
  a.angular_momentum[2] += b.angular_momentum[2];
  a.kinetic += b.kinetic;
  a.internal += b.internal;
  a.gravitational += b.gravitational;
  a.invalid_count += b.invalid_count;
}

__device__ __forceinline__ void block_reduce(BalanceResult *shared, BalanceResult &local_sum) {
  const int tid = threadIdx.x;

  shared[tid] = local_sum;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      merge(shared[tid], shared[tid + s]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    local_sum = shared[0];
  }
}

__global__ void balance_kernel(const DensityInput *positions, const HydroInput *inputs,
                               const GravityField *gravity, int count, BalanceResult *block_sums) {
  __shared__ BalanceResult shared[balance_block_size];

  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int idx = bid * blockDim.x + tid;

  BalanceResult local{};

  if (idx < count) {
    const DensityInput &d = positions[idx];
    const HydroInput &h = inputs[idx];

    double m = d.mass;
    Vec3 x = d.x;
    Vec3 v = h.v;
    double u = h.u;
    double phi = (gravity != nullptr) ? gravity[idx].phi : 0.0;

    bool valid = is_finite(m) && m > 0.0 && is_finite3(x) && is_finite3(v) && is_finite(u) &&
                 u >= 0.0 && is_finite(phi);

    if (valid) {
      double px = m * v.x;
      double py = m * v.y;
      double pz = m * v.z;

      double Lx = m * (x.y * v.z - x.z * v.y);
      double Ly = m * (x.z * v.x - x.x * v.z);
      double Lz = m * (x.x * v.y - x.y * v.x);

      double v2 = v.x * v.x + v.y * v.y + v.z * v.z;
      double K = 0.5 * m * v2;
      double U = m * u;
      double W = 0.5 * m * phi;

      valid = is_finite(px) && is_finite(py) && is_finite(pz) && is_finite(Lx) && is_finite(Ly) &&
              is_finite(Lz) && is_finite(K) && is_finite(U) && is_finite(W);

      if (valid) {
        local.mass = m;
        local.momentum[0] = px;
        local.momentum[1] = py;
        local.momentum[2] = pz;
        local.angular_momentum[0] = Lx;
        local.angular_momentum[1] = Ly;
        local.angular_momentum[2] = Lz;
        local.kinetic = K;
        local.internal = U;
        local.gravitational = W;
      } else {
        local.invalid_count = 1;
      }
    } else {
      local.invalid_count = 1;
    }
  }

  block_reduce(shared, local);

  if (tid == 0) {
    block_sums[bid] = local;
  }
}

__global__ void final_reduce_kernel(const BalanceResult *block_sums, int num_blocks,
                                    BalanceResult *result) {
  __shared__ BalanceResult shared[balance_block_size];

  const int tid = threadIdx.x;
  BalanceResult local{};

  for (int i = tid; i < num_blocks; i += blockDim.x) {
    merge(local, block_sums[i]);
  }

  block_reduce(shared, local);

  if (tid == 0) {

    bool finite = is_finite(local.mass) && is_finite(local.momentum[0]) &&
                  is_finite(local.momentum[1]) && is_finite(local.momentum[2]) &&
                  is_finite(local.angular_momentum[0]) && is_finite(local.angular_momentum[1]) &&
                  is_finite(local.angular_momentum[2]) && is_finite(local.kinetic) &&
                  is_finite(local.internal) && is_finite(local.gravitational);

    if (!finite && local.invalid_count == 0) {
      local.invalid_count = 1;
    }

    *result = local;
  }
}

}

void launch_balance(const DensityInput *positions, const HydroInput *inputs,
                    const GravityField *gravity, int count, BalanceResult *scratch,
                    int scratch_count, BalanceResult *result, cudaStream_t stream) {
  if (count <= 0 || count > (1 << 20)) {
    throw std::invalid_argument("count must be positive and <= 1<<20");
  }
  if (positions == nullptr || inputs == nullptr || scratch == nullptr || result == nullptr) {
    throw std::invalid_argument("null pointer argument");
  }
  if (scratch == result) {
    throw std::invalid_argument("scratch and result must differ");
  }

  const int num_blocks = (count + balance_block_size - 1) / balance_block_size;
  if (scratch_count < num_blocks) {
    throw std::invalid_argument("scratch_count must be at least ceil(count/balance_block_size)");
  }

  cudaError_t err;

  balance_kernel<<<num_blocks, balance_block_size, 0, stream>>>(positions, inputs, gravity, count,
                                                                scratch);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("balance kernel launch failed");
  }

  final_reduce_kernel<<<1, balance_block_size, 0, stream>>>(scratch, num_blocks, result);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error("final reduce kernel launch failed");
  }
}

}
}
