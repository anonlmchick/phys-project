#include "planetary/relaxation.hpp"
#include "planetary/hydro.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace planetary {
namespace sph {

static __global__ void relaxation_kernel(const DensityInput *position, const HydroInput *input,
                                         HydroInput *candidate, RelaxationMeasurement *measurements,
                                         std::uint32_t *status, int count,
                                         RelaxationOptions options, double retention) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  const DensityInput &pos = position[i];
  const HydroInput &in = input[i];
  HydroInput &cand = candidate[i];
  RelaxationMeasurement &m = measurements[i];

  bool valid = std::isfinite(pos.x.x) && std::isfinite(pos.x.y) && std::isfinite(pos.x.z) &&
               std::isfinite(pos.mass) && pos.mass > 0.0 && std::isfinite(in.v.x) &&
               std::isfinite(in.v.y) && std::isfinite(in.v.z) && std::isfinite(in.u);

  if (!valid) {
    cand = in;
    m.residual_before = 0.0;
    m.residual_after = 0.0;
    m.removed_corotating_energy = 0.0;
    m.removed_inertial_energy = 0.0;
    atomicOr(status, 1u);
    return;
  }

  Vec3 r = {pos.x.x - options.center.x, pos.x.y - options.center.y, pos.x.z - options.center.z};

  Vec3 omega_cross_r = {options.angular_velocity.y * r.z - options.angular_velocity.z * r.y,
                        options.angular_velocity.z * r.x - options.angular_velocity.x * r.z,
                        options.angular_velocity.x * r.y - options.angular_velocity.y * r.x};

  Vec3 v_target = {options.center_velocity.x + omega_cross_r.x,
                   options.center_velocity.y + omega_cross_r.y,
                   options.center_velocity.z + omega_cross_r.z};

  Vec3 dv_before = {in.v.x - v_target.x, in.v.y - v_target.y, in.v.z - v_target.z};
  double res_before = ::hypot(::hypot(dv_before.x, dv_before.y), dv_before.z);

  Vec3 v_after;
  if (retention == 1.0) {
    v_after = in.v;
  } else {
    v_after.x = v_target.x + retention * (in.v.x - v_target.x);
    v_after.y = v_target.y + retention * (in.v.y - v_target.y);
    v_after.z = v_target.z + retention * (in.v.z - v_target.z);
  }

  Vec3 dv_after = {v_after.x - v_target.x, v_after.y - v_target.y, v_after.z - v_target.z};
  double res_after = ::hypot(::hypot(dv_after.x, dv_after.y), dv_after.z);

  double v_before_sq =
      dv_before.x * dv_before.x + dv_before.y * dv_before.y + dv_before.z * dv_before.z;
  double removed_corot = 0.5 * pos.mass * v_before_sq * (1.0 - retention * retention);

  double v_sum_x = in.v.x + v_after.x;
  double v_sum_y = in.v.y + v_after.y;
  double v_sum_z = in.v.z + v_after.z;
  double v_diff_x = in.v.x - v_after.x;
  double v_diff_y = in.v.y - v_after.y;
  double v_diff_z = in.v.z - v_after.z;
  double removed_inert =
      0.5 * pos.mass * (v_diff_x * v_sum_x + v_diff_y * v_sum_y + v_diff_z * v_sum_z);

  if (!std::isfinite(res_before) || !std::isfinite(res_after) || !std::isfinite(removed_corot) ||
      !std::isfinite(removed_inert) || !std::isfinite(v_after.x) || !std::isfinite(v_after.y) ||
      !std::isfinite(v_after.z)) {
    cand = in;
    m.residual_before = 0.0;
    m.residual_after = 0.0;
    m.removed_corotating_energy = 0.0;
    m.removed_inertial_energy = 0.0;
    atomicOr(status, 1u);
    return;
  }

  cand = in;
  cand.v = v_after;
  m.residual_before = res_before;
  m.residual_after = res_after;
  m.removed_corotating_energy = removed_corot;
  m.removed_inertial_energy = removed_inert;
}

void launch_relaxation_damping(const DensityInput *position, const HydroInput *input,
                               HydroInput *candidate, RelaxationMeasurement *measurements,
                               std::uint32_t *status, int count, RelaxationOptions options,
                               cudaStream_t stream) {
  if (count < 0 || count > (1 << 20)) {
    throw std::invalid_argument("count must be in range [0, 1<<20]");
  }
  if (count == 0) {
    return;
  }
  if (!position || !input || !candidate || !measurements || !status) {
    throw std::invalid_argument("null buffer pointer");
  }
  if (position == reinterpret_cast<const DensityInput *>(candidate)) {
    throw std::invalid_argument("position and candidate must not alias");
  }
  if (input == candidate) {
    throw std::invalid_argument("input and candidate must not alias");
  }

  auto finite_vec3 = [](const Vec3 &v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
  };
  if (!finite_vec3(options.center) || !finite_vec3(options.center_velocity) ||
      !finite_vec3(options.angular_velocity)) {
    throw std::invalid_argument("center/center_velocity/angular_velocity must be finite");
  }
  if (!std::isfinite(options.damping_rate) || options.damping_rate < 0.0) {
    throw std::invalid_argument("damping_rate must be finite and non-negative");
  }
  if (!std::isfinite(options.dt) || options.dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive");
  }

  const double retention = std::exp(-options.damping_rate * options.dt);

  cudaError_t err = cudaMemsetAsync(status, 0, sizeof(std::uint32_t), stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err));
  }

  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;

  relaxation_kernel<<<blocks, threads, 0, stream>>>(position, input, candidate, measurements,
                                                    status, count, options, retention);

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("relaxation_kernel launch failed: ") +
                             cudaGetErrorString(err));
  }
}

}
}
