#include "planetary/fof.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace planetary {
namespace sph {

__global__ void fof_init_kernel(int *parent, int n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < static_cast<unsigned>(n)) {
    parent[i] = static_cast<int>(i);
  }
}

__global__ void fof_build_kernel(const Vec3 *positions, int *parent, int n, double length) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(n))
    return;
  const Vec3 pi = positions[i];
  for (int j = static_cast<int>(i) + 1; j < n; ++j) {
    const Vec3 pj = positions[j];
    double dx = pi.x - pj.x;
    double dy = pi.y - pj.y;
    double dz = pi.z - pj.z;
    double sx = dx / length;
    double sy = dy / length;
    double sz = dz / length;
    double d2 = sx * sx + sy * sy + sz * sz;
    if (d2 < 1.0) {
      int a = static_cast<int>(i);
      int b = j;
      while (true) {
        int pa = atomicAdd(parent + a, 0);
        while (pa != a) {
          a = pa;
          pa = atomicAdd(parent + a, 0);
        }
        int pb = atomicAdd(parent + b, 0);
        while (pb != b) {
          b = pb;
          pb = atomicAdd(parent + b, 0);
        }
        if (a == b)
          break;
        int hi = a < b ? b : a;
        int lo = a < b ? a : b;
        if (atomicCAS(parent + hi, hi, lo) == hi) {
          break;
        }
      }
    }
  }
}

__global__ void fof_flatten_kernel(int *parent, int n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(n))
    return;
  int root = static_cast<int>(i);
  int p = atomicAdd(parent + root, 0);
  while (p != root) {
    root = p;
    p = atomicAdd(parent + root, 0);
  }
  atomicExch(parent + static_cast<int>(i), root);
}

void launch_fof(const Vec3 *positions, int *labels, int count, double length, cudaStream_t stream) {
  if (count < 0) {
    throw std::invalid_argument("launch_fof: count must be non-negative");
  }
  if (!(length > 0.0) || !std::isfinite(length)) {
    throw std::invalid_argument("launch_fof: length must be finite and positive");
  }
  if (count > 0 && (positions == nullptr || labels == nullptr)) {
    throw std::invalid_argument("launch_fof: positions and labels must be non-null when count > 0");
  }
  if (count == 0)
    return;

  int block = 256;
  int grid = count / block + (count % block != 0);

  fof_init_kernel<<<grid, block, 0, stream>>>(labels, count);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launch_fof init kernel failed: ") +
                             cudaGetErrorString(err));
  }

  fof_build_kernel<<<grid, block, 0, stream>>>(positions, labels, count, length);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launch_fof build kernel failed: ") +
                             cudaGetErrorString(err));
  }

  fof_flatten_kernel<<<grid, block, 0, stream>>>(labels, count);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launch_fof flatten kernel failed: ") +
                             cudaGetErrorString(err));
  }
}

}
}
