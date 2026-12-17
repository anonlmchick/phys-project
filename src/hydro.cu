#include <stdexcept>
#include "planetary/hydro.hpp"
#include "planetary/pair_graph.hpp"
#include "planetary/density.hpp"
#include "planetary/sph_pair.hpp"

namespace planetary {
namespace sph {

namespace {

constexpr int kMaxCount = 1 << 20;

__global__ void prepare_kernel(const DensityInput *particles, const HydroInput *inputs,
                               const DensityResult *density, HydroScratch scratch, const int *table,
                               int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  const DensityResult &d = density[i];
  const HydroInput &in = inputs[i];
  HydroParticle &p = scratch.primitive[i];
  std::uint32_t &flag = scratch.flags[i];

  p.x = particles[i].x;
  p.v = in.v;
  p.mass = particles[i].mass;
  p.rho = d.rho;
  p.h = d.h;

  bool invalid = false;
  if ((d.flags != 0) || !(d.rho > 0.0) || !std::isfinite(d.rho) || !(d.h > 0.0) ||
      !std::isfinite(d.h) || !std::isfinite(in.v.x) || !std::isfinite(in.v.y) ||
      !std::isfinite(in.v.z) || !std::isfinite(in.u)) {
    invalid = true;
  }

  if (invalid) {
    p.pressure = std::nan("");
    p.sound_speed = std::nan("");
    p.div_v = std::nan("");
    p.curl_v_norm = std::nan("");
    flag = 1;
    return;
  }

  Vec3 grad_v[3] = {Vec3(0, 0, 0), Vec3(0, 0, 0), Vec3(0, 0, 0)};
  double rho_i = p.rho;

  const int *row = table && !*table ? table + 1 + i * support_stride : nullptr;
  const bool local = row && row[0] >= 0;
  const int end = local ? row[0] : count;
  for (int entry = 0; entry < end; ++entry) {
    const int j = local ? row[entry + 1] : entry;
    if (i == j)
      continue;
    const DensityResult &dj = density[j];
    if (dj.flags != 0 || !(dj.rho > 0.0) || !std::isfinite(dj.rho) || !(dj.h > 0.0) ||
        !std::isfinite(dj.h)) {
      continue;
    }

    Vec3 rij = p.x - particles[j].x;
    Vec3 vij = inputs[j].v - in.v;

    if (!in_pair_support(rij.norm2(), p.h, dj.h))
      continue;

    Vec3 grad_w = cubic_spline(rij, p.h).gradient;
    double mj_over_rho = particles[j].mass / rho_i;

    grad_v[0] = grad_v[0] + grad_w * (mj_over_rho * vij.x);
    grad_v[1] = grad_v[1] + grad_w * (mj_over_rho * vij.y);
    grad_v[2] = grad_v[2] + grad_w * (mj_over_rho * vij.z);
  }

  p.div_v = grad_v[0].x + grad_v[1].y + grad_v[2].z;
  double curl_x = grad_v[2].y - grad_v[1].z;
  double curl_y = grad_v[0].z - grad_v[2].x;
  double curl_z = grad_v[1].x - grad_v[0].y;
  p.curl_v_norm = std::sqrt(curl_x * curl_x + curl_y * curl_y + curl_z * curl_z);

  if (!std::isfinite(p.div_v) || !std::isfinite(p.curl_v_norm)) {
    p.pressure = std::nan("");
    p.sound_speed = std::nan("");
    flag = 8;
    return;
  }

  planetary::eos::State eos_state = planetary::eos::evaluate(in.material, p.rho, in.u);

  if (eos_state.flags & 0x1) {
    p.pressure = std::nan("");
    p.sound_speed = std::nan("");
    flag = 2;
    return;
  }

  if (eos_state.flags & 0x4) {
    p.pressure = std::nan("");
    p.sound_speed = std::nan("");
    flag = 2;
    return;
  }

  p.pressure = eos_state.pressure;
  p.sound_speed = std::sqrt(eos_state.sound_speed_sq);

  flag = 0;
  if (eos_state.flags & 0x2) {
    flag = 4;
  }
}

__global__ void pair_kernel(const DensityInput *pos, HydroRate *rate, int count, const int *offsets,
                            const PairLink *edges, unsigned long long *peaks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Vec3 acceleration{};
  double potential = 0., strain = 0.;
  for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
    const PairLink edge = edges[p];
    const Vec3 dx = pos[edge.index].x - pos[i].x;
    const double r = sqrt(dx.norm2());
    if (r > 0.)
      acceleration = acceleration + dx * (link_acceleration(r, edge) / r);
    if (peaks) {
      potential += 0.5 * link_potential(r, edge);
      strain = fmax(strain, fabs((r - edge.length) / edge.length));
    }
  }
  rate[i].acceleration = rate[i].acceleration + acceleration;
  if (peaks) {
    atomicMax(peaks, static_cast<unsigned long long>(__double_as_longlong(acceleration.norm())));
    atomicMax(peaks + 1, static_cast<unsigned long long>(__double_as_longlong(potential)));
    atomicMax(peaks + 2, static_cast<unsigned long long>(__double_as_longlong(strain)));
  }
}

__global__ void gather_kernel(const HydroParticle *primitive, const DensityInput *particles,
                              const std::uint32_t *flags, const HydroInput *inputs,
                              HydroRate *rates, const int *table, int count, double alpha,
                              double beta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;

  if (flags[i] & 11) {
    rates[i].acceleration = Vec3(0, 0, 0);
    rates[i].du = 0.0;
    rates[i].flags = flags[i];
    rates[i].max_approaching_mu_abs = 0.0;
    return;
  }

  const HydroParticle &pi = primitive[i];

  if (!(pi.rho > 0.0) || !std::isfinite(pi.rho) || !(pi.h > 0.0) || !std::isfinite(pi.h) ||
      !std::isfinite(pi.pressure) || !std::isfinite(pi.sound_speed) || !std::isfinite(pi.div_v) ||
      !std::isfinite(pi.curl_v_norm)) {
    rates[i].acceleration = Vec3(0, 0, 0);
    rates[i].du = 0.0;
    rates[i].flags = 8;
    rates[i].max_approaching_mu_abs = 0.0;
    return;
  }

  Vec3 acc(0, 0, 0);
  double du = 0.0;
  double max_approaching_mu_abs = 0.0;

  const int *row = table && !*table ? table + 1 + i * support_stride : nullptr;
  const bool local = row && row[0] >= 0;
  const int end = local ? row[0] : count;
  for (int entry = 0; entry < end; ++entry) {
    const int j = local ? row[entry + 1] : entry;
    if (i == j)
      continue;

    if (flags[j] & 11) {
      continue;
    }

    const HydroParticle &pj = primitive[j];

    if (!(pj.rho > 0.0) || !std::isfinite(pj.rho) || !(pj.h > 0.0) || !std::isfinite(pj.h) ||
        !std::isfinite(pj.pressure) || !std::isfinite(pj.sound_speed) || !std::isfinite(pj.div_v) ||
        !std::isfinite(pj.curl_v_norm)) {
      continue;
    }

    Vec3 rij = pj.x - pi.x;
    if (!in_pair_support(rij.norm2(), pi.h, pj.h))
      continue;

    HydroPair pair;
    if (inputs[i].reference_pressure >= 0 && inputs[j].reference_pressure >= 0) {

      HydroParticle vi = pi, vj = pj;
      vi.pressure = vj.pressure = 0.0;
      pair = pressure_viscosity_pair(vi, vj, alpha, beta);
      const Vec3 dx = pi.x - pj.x;
      const Vec3 gi =
          cubic_spline(dx, pi.h).gradient * (particles[i].rho_scale / (pi.rho * pi.rho));
      const Vec3 gj =
          cubic_spline(dx, pj.h).gradient * (particles[j].rho_scale / (pj.rho * pj.rho));
      const double dPi = pi.pressure - inputs[i].reference_pressure;
      const double dPj = pj.pressure - inputs[j].reference_pressure;
      pair.acceleration_i = pair.acceleration_i - (gi * dPi + gj * dPj) * pj.mass;
      pair.du_i += pj.mass * pi.pressure * gi.dot(pi.v - pj.v);
    } else {
      pair = pressure_viscosity_pair(pi, pj, alpha, beta);
    }

    if (!std::isfinite(pair.acceleration_i.x) || !std::isfinite(pair.acceleration_i.y) ||
        !std::isfinite(pair.acceleration_i.z) || !std::isfinite(pair.du_i) ||
        !std::isfinite(pair.approaching_mu_abs)) {
      rates[i].acceleration = Vec3(0, 0, 0);
      rates[i].du = 0.0;
      rates[i].flags = 8;
      rates[i].max_approaching_mu_abs = 0.0;
      return;
    }

    acc = acc + pair.acceleration_i;
    du += pair.du_i;
    if (pair.approaching_mu_abs > max_approaching_mu_abs) {
      max_approaching_mu_abs = pair.approaching_mu_abs;
    }
  }

  acc = acc - inputs[i].equilibrium_acceleration;
  rates[i].acceleration = acc;
  rates[i].du = du;
  rates[i].max_approaching_mu_abs = max_approaching_mu_abs;

  if (!std::isfinite(acc.x) || !std::isfinite(acc.y) || !std::isfinite(acc.z) ||
      !std::isfinite(du) || !std::isfinite(max_approaching_mu_abs)) {
    rates[i].acceleration = Vec3(0, 0, 0);
    rates[i].du = 0.0;
    rates[i].flags = 8;
    rates[i].max_approaching_mu_abs = 0.0;
  } else {
    rates[i].flags = flags[i];
  }
}

}

void launch_hydro(const DensityInput *particles, const HydroInput *inputs, DensityResult *density,
                  HydroScratch scratch, HydroRate *rates, int count, DensityOptions options,
                  double alpha, double beta, cudaStream_t stream) {
  if (count < 0 || count > kMaxCount) {
    throw std::invalid_argument("Invalid particle count");
  }

  if (count == 0) {
    return;
  }

  if (!particles || !inputs || !density || !scratch.primitive || !scratch.flags || !rates) {
    throw std::invalid_argument("Null pointer argument");
  }

  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha < 0.0 || beta < 0.0) {
    throw std::invalid_argument("Invalid viscosity parameters");
  }

  const int threads = 256;
  const int blocks = (count + threads - 1) / threads;

  launch_density(particles, density, count, options, stream);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }

  prepare_kernel<<<blocks, threads, 0, stream>>>(particles, inputs, density, scratch,
                                                 options.support, count);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }

  gather_kernel<<<blocks, threads, 0, stream>>>(scratch.primitive, particles, scratch.flags, inputs,
                                                rates, options.support, count, alpha, beta);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
  if (scratch.offsets) {
    pair_kernel<<<blocks, threads, 0, stream>>>(particles, rates, count, scratch.offsets,
                                                scratch.links, scratch.pair_peaks);
    const auto launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(launch_error));
  }
}

}
}
