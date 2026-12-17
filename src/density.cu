#include "planetary/density.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace planetary {
namespace sph {

namespace {

__host__ bool validate_options(const DensityOptions &opts) {
  return std::isfinite(opts.eta) && opts.eta > 0.0 &&
         std::isfinite(opts.eta * opts.eta * opts.eta) && opts.eta * opts.eta * opts.eta > 0.0 &&
         std::isfinite(opts.h_min) && opts.h_min > 0.0 && std::isfinite(opts.h_max) &&
         opts.h_max > opts.h_min && std::isfinite(opts.relative_tolerance) &&
         opts.relative_tolerance > 0.0 && opts.max_iterations > 0;
}

__device__ bool is_valid_particle(const DensityInput &particle) {
  return std::isfinite(particle.mass) && particle.mass > 0.0 && std::isfinite(particle.x.x) &&
         std::isfinite(particle.x.y) && std::isfinite(particle.x.z);
}

__device__ bool is_valid_result(double rho, double h, double residual) {
  return std::isfinite(rho) && rho > 0.0 && std::isfinite(h) && h > 0.0 && std::isfinite(residual);
}

__device__ double compute_density(const DensityInput *particles, int count, int i, double h,
                                  std::uint32_t &neighbors, bool &valid) {
  double rho = 0.0;
  neighbors = 0;
  valid = true;

  for (int j = 0; j < count; ++j) {

    if (!is_valid_particle(particles[j])) {
      valid = false;
      return 0.0;
    }

    Vec3 r;
    r.x = particles[i].x.x - particles[j].x.x;
    r.y = particles[i].x.y - particles[j].x.y;
    r.z = particles[i].x.z - particles[j].x.z;

    double r2 = r.x * r.x + r.y * r.y + r.z * r.z;
    double r_dist = sqrt(r2);

    if (j != i && r_dist < 2.0 * h) {
      neighbors++;
    }

    KernelSample sample = cubic_spline(r, h);

    if (!std::isfinite(sample.value)) {
      valid = false;
      return 0.0;
    }

    rho += particles[j].mass * sample.value;
  }

  return rho;
}

__device__ double compute_residual(double h, double rho, double mass, double eta) {
  double eta3 = eta * eta * eta;
  double h3rho = h * h * h * rho / mass;
  return fabs(h3rho - eta3) / eta3;
}

__device__ bool is_huge(double value) { return !std::isfinite(value) || std::abs(value) > 1e100; }

__global__ void check_skin(const DensityInput *p, const DensityInput *origin, int count,
                           int *refresh) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const double h = origin[i].initial_h;
  const double skin = 0.06 * h;
  if (!is_valid_particle(p[i]) || !is_valid_particle(origin[i]) || !(h > 0. && isfinite(h)) ||
      !(p[i].initial_h > 0. && p[i].initial_h <= 1.05 * h) ||
      (p[i].x - origin[i].x).norm2() > skin * skin)
    atomicExch(refresh, 1);
}

__global__ void build_support(const DensityInput *p, int count, int *table, DensityInput *origin,
                              const int *refresh) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || (refresh && !*refresh))
    return;
  if (origin)
    origin[i] = p[i];
  int *row = table + 1 + support_stride * i;
  int used = 0;
  for (int j = 0; j < count; ++j) {
    const double h = p[j].initial_h;
    if (!is_valid_particle(p[j]) || !(h > 0.0) || !isfinite(h)) {
      row[0] = -1;
      return;
    }
    double radius = 2.5 * fmax(h, p[i].initial_h);
    if ((p[i].x - p[j].x).norm2() <= radius * radius) {
      if (++used >= support_stride) {
        row[0] = -1;
        return;
      }
      row[used] = j;
    }
  }
  row[0] = used;
}

__global__ void verify_support(const DensityInput *p, const DensityResult *d, int count,
                               int *table) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && !(d[i].h <= 1.12 * p[i].initial_h))
    atomicExch(table, 1);
}

__global__ void density_kernel(const DensityInput *__restrict__ particles,
                               DensityResult *__restrict__ output, int count,
                               DensityOptions options) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  DensityResult result;
  result.flags = 0;
  result.iterations = 0;
  result.neighbors = 0;
  result.rho = 0.0;
  result.h = options.h_min;
  result.residual = 0.0;

  if (!is_valid_particle(particles[i])) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  double h_low = options.h_min;
  double h_high = options.h_max;
  double h_initial = particles[i].initial_h;

  if (particles[i].eta_override != 0.0)
    options.eta = particles[i].eta_override;
  double eta3 = options.eta * options.eta * options.eta;
  if (!(eta3 > 0.0) || !isfinite(eta3)) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  if (options.fixed_h) {

    bool valid = false;
    if (h_initial >= h_low && h_initial <= h_high) {
      result.h = h_initial;
      result.rho = compute_density(particles, count, i, h_initial, result.neighbors, valid) *
                   particles[i].rho_scale;
    }
    if (!valid || !is_valid_result(result.rho, result.h, 0.0))
      result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  if (options.relative_tolerance <= 1e-8 && h_initial > h_low && h_initial < h_high) {
    double h = h_initial, left = h_low, right = h_high;
    for (int it = 0; it < 6 && it < options.max_iterations; ++it) {
      double sum = 0.0, slope = 0.0;
      std::uint32_t nb = 0;
      bool valid = true;
      const int *row = options.support ? options.support + 1 + support_stride * i : nullptr;
      const bool local = row && row[0] >= 0 && h <= 1.12 * h_initial;
      const int end = local ? row[0] : count;
      for (int entry = 0; entry < end; ++entry) {
        const int j = local ? row[entry + 1] : entry;
        if (!is_valid_particle(particles[j])) {
          valid = false;
          break;
        }
        const double q = (particles[i].x - particles[j].x).norm() / h;
        if (q >= 2.0)
          continue;
        if (i != j)
          ++nb;
        sum += particles[j].mass * cubic_spline_value(q);
        slope -= particles[j].mass * q * cubic_spline_derivative(q);
      }
      if (!valid || !std::isfinite(sum))
        break;
      const double target = M_PI * eta3 * particles[i].mass;
      const double delta = sum - target;
      const double residual = fabs(delta) / target;
      if (residual <= options.relative_tolerance) {
        result.rho = sum / (M_PI * h * h * h);
        result.h = h;
        result.neighbors = nb;
        result.iterations = it + 1;
        result.residual = residual;
        if (!is_valid_result(result.rho, h, residual))
          result.flags = DENSITY_INVALID_INPUT;
        output[i] = result;
        return;
      }
      if (!(slope > 0.0))
        break;
      if (delta < 0)
        left = h;
      else
        right = h;
      h -= h * (delta / slope);
      if (!(h > left && h < right))
        break;
    }
  }

  if (std::isfinite(h_initial) && h_initial > h_low && h_initial < h_high) {

    std::uint32_t nb_initial;
    bool valid_initial;
    double rho_initial = compute_density(particles, count, i, h_initial, nb_initial, valid_initial);

    if (!valid_initial || !is_valid_result(rho_initial, h_initial, 0.0)) {
      result.flags = DENSITY_INVALID_INPUT;
      output[i] = result;
      return;
    }

    double h3rho = h_initial * h_initial * h_initial * rho_initial / particles[i].mass;
    if (is_huge(h3rho)) {
      result.flags = DENSITY_INVALID_INPUT;
      output[i] = result;
      return;
    }

    double residual_initial =
        compute_residual(h_initial, rho_initial, particles[i].mass, options.eta);

    if (h3rho > eta3) {
      h_high = h_initial;
    } else if (h3rho < eta3) {
      h_low = h_initial;
    } else {

      result.rho = rho_initial;
      result.h = h_initial;
      result.residual = residual_initial;
      result.neighbors = nb_initial;
      result.iterations = 0;
      output[i] = result;
      return;
    }
  }

  std::uint32_t nb_low;
  bool valid_low;
  double rho_low = compute_density(particles, count, i, h_low, nb_low, valid_low);

  if (!valid_low || !is_valid_result(rho_low, h_low, 0.0)) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  double h3rho_low = h_low * h_low * h_low * rho_low / particles[i].mass;
  if (is_huge(h3rho_low)) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  double residual_low = compute_residual(h_low, rho_low, particles[i].mass, options.eta);

  std::uint32_t nb_high;
  bool valid_high;
  double rho_high = compute_density(particles, count, i, h_high, nb_high, valid_high);

  if (!valid_high || !is_valid_result(rho_high, h_high, 0.0)) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  double h3rho_high = h_high * h_high * h_high * rho_high / particles[i].mass;
  if (is_huge(h3rho_high)) {
    result.flags = DENSITY_INVALID_INPUT;
    output[i] = result;
    return;
  }

  double residual_high = compute_residual(h_high, rho_high, particles[i].mass, options.eta);

  if (h3rho_low > eta3) {
    result.rho = rho_low;
    result.h = h_low;
    result.residual = residual_low;
    result.neighbors = nb_low;
    result.flags = DENSITY_MISSING_LOWER;
    output[i] = result;
    return;
  }

  if (h3rho_high < eta3) {
    result.rho = rho_high;
    result.h = h_high;
    result.residual = residual_high;
    result.neighbors = nb_high;
    result.flags = DENSITY_MISSING_UPPER;
    output[i] = result;
    return;
  }

  double h_mid = h_low + (h_high - h_low) / 2.0;
  double rho_mid = 0.0;
  double residual_mid = 0.0;
  std::uint32_t nb_mid = 0;
  bool valid_mid = true;

  int iter = 0;
  for (; iter < options.max_iterations; ++iter) {
    h_mid = h_low + (h_high - h_low) / 2.0;

    rho_mid = compute_density(particles, count, i, h_mid, nb_mid, valid_mid);

    if (!valid_mid || !is_valid_result(rho_mid, h_mid, 0.0)) {
      result.flags = DENSITY_INVALID_INPUT;
      output[i] = result;
      return;
    }

    double h3rho_mid = h_mid * h_mid * h_mid * rho_mid / particles[i].mass;
    if (is_huge(h3rho_mid)) {
      result.flags = DENSITY_INVALID_INPUT;
      output[i] = result;
      return;
    }

    residual_mid = compute_residual(h_mid, rho_mid, particles[i].mass, options.eta);

    if (!std::isfinite(residual_mid)) {
      result.flags = DENSITY_INVALID_INPUT;
      output[i] = result;
      return;
    }

    if (residual_mid <= options.relative_tolerance) {
      break;
    }

    if (h3rho_mid > eta3) {
      h_high = h_mid;
    } else {
      h_low = h_mid;
    }
  }

  result.rho = rho_mid;
  result.h = h_mid;
  result.residual = residual_mid;
  result.neighbors = nb_mid;
  result.iterations = iter;

  if (iter >= options.max_iterations) {
    result.flags = DENSITY_ITERATION_LIMIT;
  }

  output[i] = result;
}

}

void launch_density(const DensityInput *particles, DensityResult *output, int count,
                    DensityOptions options, cudaStream_t stream) {

  if (count < 0 || !validate_options(options) ||
      (count > 0 && (particles == nullptr || output == nullptr))) {
    throw std::invalid_argument("launch_density: invalid arguments");
  }

  if (count == 0) {
    return;
  }

  const int block_size = 256;
  const int grid_size = count / block_size + (count % block_size != 0);

  if (options.support) {
    if (cudaMemsetAsync(options.support, 0, sizeof(int), stream) != cudaSuccess)
      throw std::runtime_error("cannot reset support workspace");
    if (options.support_origin && options.refresh) {
      if (cudaMemsetAsync(options.refresh, 0, sizeof(int), stream) != cudaSuccess)
        throw std::runtime_error("cannot reset neighbour flag");
      check_skin<<<grid_size, block_size, 0, stream>>>(particles, options.support_origin, count,
                                                       options.refresh);
    } else {
      options.refresh = nullptr;
    }
    build_support<<<grid_size, block_size, 0, stream>>>(particles, count, options.support,
                                                        options.support_origin, options.refresh);
  }
  density_kernel<<<grid_size, block_size, 0, stream>>>(particles, output, count, options);

  if (options.support)
    verify_support<<<grid_size, block_size, 0, stream>>>(particles, output, count, options.support);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("launch_density: CUDA error: ") + cudaGetErrorString(err));
  }
}

}
}
