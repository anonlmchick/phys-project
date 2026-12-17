#include "planetary/balance.hpp"
#include <cuda_runtime.h>
#include <limits>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace planetary::sph;

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err = call;                                                                        \
    if (err != cudaSuccess) {                                                                      \
      printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));            \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

int main() {
  const int count = 257 * 256 + 11;
  const int scratch_count = (count + 255) / 256;

  DensityInput *positions;
  HydroInput *inputs;
  planetary::GravityField *gravity;
  BalanceResult *result;
  BalanceResult *scratch;

  CUDA_CHECK(cudaMallocManaged(&positions, count * sizeof(DensityInput)));
  CUDA_CHECK(cudaMallocManaged(&inputs, count * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&gravity, count * sizeof(planetary::GravityField)));
  CUDA_CHECK(cudaMallocManaged(&result, sizeof(BalanceResult)));
  CUDA_CHECK(cudaMallocManaged(&scratch, scratch_count * sizeof(BalanceResult)));

  for (int i = 0; i < count; i++) {
    positions[i].x = {3, -1, 2};
    positions[i].mass = 2;
    positions[i].initial_h = 0;
    inputs[i].v = {1, 2, -1};
    inputs[i].u = 4;
    gravity[i].ax = 0;
    gravity[i].ay = 0;
    gravity[i].az = 0;
    gravity[i].phi = -6;
  }

  launch_balance(positions, inputs, gravity, count, scratch, scratch_count, result);
  CUDA_CHECK(cudaDeviceSynchronize());

  if (result->mass != 2.0 * count || result->momentum[0] != 2.0 * count ||
      result->momentum[1] != 4.0 * count || result->momentum[2] != -2.0 * count ||
      result->angular_momentum[0] != -6.0 * count || result->angular_momentum[1] != 10.0 * count ||
      result->angular_momentum[2] != 14.0 * count || result->kinetic != 6.0 * count ||
      result->internal != 8.0 * count || result->gravitational != -6.0 * count ||
      result->invalid_count != 0) {
    printf("FAIL: initial balance mismatch\n");
    return 1;
  }

  BalanceResult first = *result;
  launch_balance(positions, inputs, gravity, count, scratch, scratch_count, result);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (result->mass != first.mass || result->kinetic != first.kinetic ||
      result->internal != first.internal || result->gravitational != first.gravitational ||
      result->invalid_count != first.invalid_count) {
    printf("FAIL: repeated call mismatch\n");
    return 1;
  }

  launch_balance(positions, inputs, nullptr, count, scratch, scratch_count, result);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (result->gravitational != 0.0) {
    printf("FAIL: nullptr gravity not zero\n");
    return 1;
  }

  inputs[count - 1].u = std::numeric_limits<double>::quiet_NaN();
  launch_balance(positions, inputs, gravity, count, scratch, scratch_count, result);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (result->invalid_count != 1) {
    printf("FAIL: invalid_count not 1 for NaN\n");
    return 1;
  }

  for (int i = 0; i < count; i++) {
    inputs[i].v = {0, 0, 0};
    inputs[i].u = 0;
    positions[i].mass = 1e308;
  }
  launch_balance(positions, inputs, nullptr, count, scratch, scratch_count, result);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (result->invalid_count == 0) {
    printf("FAIL: overflow not detected\n");
    return 1;
  }

  CUDA_CHECK(cudaFree(positions));
  CUDA_CHECK(cudaFree(inputs));
  CUDA_CHECK(cudaFree(gravity));
  CUDA_CHECK(cudaFree(result));
  CUDA_CHECK(cudaFree(scratch));

  printf("PASS\n");
  return 0;
}
