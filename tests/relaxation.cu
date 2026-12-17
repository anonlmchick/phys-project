#include "planetary/relaxation.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

using namespace planetary::sph;

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err = (call);                                                                      \
    if (err != cudaSuccess) {                                                                      \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

int main() {
  constexpr int count = 2;
  constexpr double tol = 1e-12;

  DensityInput *density = nullptr;
  HydroInput *vel_in = nullptr;
  HydroInput *candidate = nullptr;
  RelaxationMeasurement *measurements = nullptr;
  std::uint32_t *status = nullptr;

  CUDA_CHECK(cudaMallocManaged(&density, count * sizeof(DensityInput)));
  CUDA_CHECK(cudaMallocManaged(&vel_in, count * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&candidate, count * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&measurements, count * sizeof(RelaxationMeasurement)));
  CUDA_CHECK(cudaMallocManaged(&status, sizeof(std::uint32_t)));

  density[0] = {Vec3{3, 4, 0}, 2.0, 1.0};
  density[1] = {Vec3{3, 4, 0}, 2.0, 1.0};
  vel_in[0] = HydroInput{Vec3{3, 2, 0}, 1.0, {}};
  vel_in[1] = HydroInput{Vec3{-5, 6, 0}, 1.0, {}};
  candidate[0] = vel_in[0];
  candidate[1] = vel_in[1];

  RelaxationOptions options;
  options.center = Vec3{1, 1, 0};
  options.center_velocity = Vec3{1, 2, 0};
  options.angular_velocity = Vec3{0, 0, 2};
  options.damping_rate = std::log(2.0);
  options.dt = 1.0;

  launch_relaxation_damping(density, vel_in, candidate, measurements, status, count, options);
  CUDA_CHECK(cudaDeviceSynchronize());

  Vec3 expected_v0{-1, 4, 0};
  Vec3 diff = candidate[0].v;
  diff.x -= expected_v0.x;
  diff.y -= expected_v0.y;
  diff.z -= expected_v0.z;
  if (std::isnan(diff.norm2()) || diff.norm2() >= tol * tol)
    return 1;
  diff = candidate[1].v;
  diff.x -= vel_in[1].v.x;
  diff.y -= vel_in[1].v.y;
  diff.z -= vel_in[1].v.z;
  if (std::isnan(diff.norm2()) || diff.norm2() >= tol * tol)
    return 1;
  if (std::abs(measurements[0].residual_before - std::sqrt(80.0)) >= tol)
    return 1;
  if (std::abs(measurements[0].residual_after - std::sqrt(20.0)) >= tol)
    return 1;
  if (std::abs(measurements[0].removed_corotating_energy - 60.0) >= tol)
    return 1;
  if (std::abs(measurements[0].removed_inertial_energy + 4.0) >= tol)
    return 1;
  if (measurements[1].residual_before != 0.0 || measurements[1].residual_after != 0.0 ||
      measurements[1].removed_corotating_energy != 0.0 ||
      measurements[1].removed_inertial_energy != 0.0)
    return 1;

  if (density[0].x.x != 3.0 || density[0].x.y != 4.0 || density[0].x.z != 0.0 ||
      density[0].mass != 2.0)
    return 1;
  if (vel_in[0].v.x != 3.0 || vel_in[0].v.y != 2.0 || vel_in[0].v.z != 0.0 || vel_in[0].u != 1.0)
    return 1;

  if (status[0] != 0)
    return 1;

  density[0].mass = -1.0;
  candidate[0] = vel_in[0];
  status[0] = 0;
  launch_relaxation_damping(density, vel_in, candidate, measurements, status, count, options);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (!(status[0] & 1u))
    return 1;
  diff = candidate[0].v;
  diff.x -= vel_in[0].v.x;
  diff.y -= vel_in[0].v.y;
  diff.z -= vel_in[0].v.z;
  if (std::isnan(diff.norm2()) || diff.norm2() != 0.0)
    return 1;

  CUDA_CHECK(cudaFree(density));
  CUDA_CHECK(cudaFree(vel_in));
  CUDA_CHECK(cudaFree(candidate));
  CUDA_CHECK(cudaFree(measurements));
  CUDA_CHECK(cudaFree(status));

  return 0;
}
