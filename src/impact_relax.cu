#include <algorithm>
#include <optional>
#include <set>
#include "planetary/eos_fit.hpp"
#include <fstream>
#include <iomanip>
#include "planetary/prem.hpp"
#include "planetary/theia.hpp"
#include <locale>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include "planetary/hydro_simulation.hpp"
#include "planetary/materials.hpp"
#include "planetary/relaxation.hpp"
#include "planetary/impact_orbit.hpp"
#include "planetary/impact_seed.hpp"

namespace {

using planetary::find_material;
using planetary::MaterialId;
using planetary::impact::default_earth_theia;
using planetary::impact::generate_impact_seed;
using planetary::impact::ImpactParticleSeed;
using planetary::impact::ImpactSeed;
using planetary::impact::OrbitState;
using planetary::sph::DensityOptions;

using planetary::sph::DensityInput;
using planetary::sph::HydroInput;
using planetary::sph::HydroSimulation;
using planetary::sph::HydroSimulationOptions;
using planetary::sph::HydroSnapshot;
using planetary::sph::RelaxationOptions;
using planetary::sph::StepOutcome;
using planetary::sph::Vec3;

constexpr std::uint64_t kSeed = 42;

[[noreturn]] void fail(const std::string &msg) {
  std::fprintf(stderr, "error: %s\n", msg.c_str());
  std::exit(2);
}

double parse_positive_finite(const char *s, const char *name) {
  errno = 0;
  char *end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v) || !(v > 0.0)) {
    fail(std::string("invalid ") + name + " (must be strict positive finite number)");
  }
  return v;
}

double parse_finite(const char *s, const char *name) {
  errno = 0;
  char *end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
    fail(std::string("invalid ") + name + " (must be finite number)");
  }
  return v;
}

double parse_nonnegative_finite(const char *s, const char *name) {
  const double v = parse_finite(s, name);
  if (!(v >= 0.0)) {
    fail(std::string("invalid ") + name + " (must be nonnegative finite number)");
  }
  return v;
}

std::uint64_t parse_positive_uint64(const char *s, const char *name) {
  errno = 0;
  char *end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || s[0] == '-' || v == 0ULL) {
    fail(std::string("invalid ") + name + " (must be strict positive integer)");
  }
  return static_cast<std::uint64_t>(v);
}

template <class T> struct Buf {
  T *p = nullptr;
  size_t n = 0;
  explicit Buf(size_t c = 0) : n(c) {
    if (n) {
      auto st = cudaMalloc(&p, n * sizeof(T));
      if (st != cudaSuccess)
        throw std::runtime_error("cudaMalloc");
    }
  }
  ~Buf() {
    if (p)
      cudaFree(p);
  }
  Buf(const Buf &) = delete;
  Buf &operator=(const Buf &) = delete;
  T *data() { return p; }
  const T *data() const { return p; }
};
inline void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
#include "earth_balance.cuh"

__global__ void measure_kernel(const Vec3 *__restrict__ orig, const Vec3 *__restrict__ pos,
                               const HydroInput *__restrict__ in, int count, double spin,
                               unsigned long long *__restrict__ res,
                               unsigned long long *__restrict__ bad) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Vec3 d{pos[i].x - orig[i].x, pos[i].y - orig[i].y, pos[i].z - orig[i].z};
  double dn = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
  Vec3 w{0, 0, spin};
  Vec3 c{w.y * pos[i].z - w.z * pos[i].y, w.z * pos[i].x - w.x * pos[i].z,
         w.x * pos[i].y - w.y * pos[i].x};
  Vec3 v{in[i].v.x - c.x, in[i].v.y - c.y, in[i].v.z - c.z};
  double vn = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (!isfinite(dn) || !isfinite(vn)) {
    atomicOr(bad, 1ull);
    return;
  }
  unsigned long long a = (unsigned long long)__double_as_longlong(vn);
  unsigned long long b = (unsigned long long)__double_as_longlong(dn);
  if (a >> 63 || b >> 63) {
    atomicOr(bad, 1ull);
    return;
  }
  atomicMax(&res[0], a);
  atomicMax(&res[1], b);
}

class Measure {
  std::vector<Vec3> orig_;
  Buf<Vec3> orig_d_, pos_d_;
  Buf<HydroInput> in_d_;
  Buf<unsigned long long> res_d_, bad_d_;
  static constexpr int T = 256;

public:
  explicit Measure(const std::vector<DensityInput> &original)
      : orig_d_(original.size()), pos_d_(original.size()), in_d_(original.size()), res_d_(2),
        bad_d_(1) {
    orig_.reserve(original.size());
    for (auto &d : original)
      orig_.push_back(d.x);
    if (!orig_.empty())
      ck(cudaMemcpy(orig_d_.data(), orig_.data(), orig_.size() * sizeof(Vec3),
                    cudaMemcpyHostToDevice));
  }
  std::array<double, 2> sample(const HydroSnapshot &state, double spin) {
    size_t n = std::min(state.position.size(), state.input.size());
    if (n != orig_.size())
      throw std::runtime_error("size mismatch");
    if (n == 0)
      return {0.0, 0.0};
    std::vector<Vec3> ps(n);
    std::vector<HydroInput> is(n);
    for (size_t i = 0; i < n; ++i) {
      ps[i] = state.position[i].x;
      is[i] = state.input[i];
    }
    ck(cudaMemcpy(pos_d_.data(), ps.data(), n * sizeof(Vec3), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(in_d_.data(), is.data(), n * sizeof(HydroInput), cudaMemcpyHostToDevice));
    unsigned long long zero[3] = {0, 0, 0};
    ck(cudaMemcpy(res_d_.data(), zero, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(bad_d_.data(), zero + 2, sizeof(unsigned long long), cudaMemcpyHostToDevice));
    int blocks = (int)((n + T - 1) / T);
    measure_kernel<<<blocks, T>>>(orig_d_.data(), pos_d_.data(), in_d_.data(), (int)n, spin,
                                  res_d_.data(), bad_d_.data());
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    unsigned long long host[3];
    ck(cudaMemcpy(host, res_d_.data(), 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(host + 2, bad_d_.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (host[2])
      throw std::runtime_error("nonfinite measurement");
    return {std::bit_cast<double>(host[0]), std::bit_cast<double>(host[1])};
  }
};

std::array<std::optional<planetary::eos::Tillotson>, 7>
fit_earth_layers(const std::vector<const ImpactParticleSeed *> &selected, bool core_only,
                 double stable_fraction) {
  std::array<std::optional<planetary::eos::Tillotson>, 7> out{};
  std::array<std::vector<planetary::eos::FitSample>, 7> samples;
  std::array<std::set<std::pair<double, double>>, 7> refs;
  std::array<std::optional<MaterialId>, 7> mat;

  for (const auto *seed : selected) {
    if (!seed || seed->layer > 6)
      throw std::invalid_argument("invalid Earth layer");
    const size_t layer = static_cast<size_t>(seed->layer);
    if (mat[layer] && *mat[layer] != seed->material)
      throw std::invalid_argument("mixed Earth layer materials");
    mat[layer] = seed->material;
    samples[layer].push_back(planetary::eos::FitSample{
        seed->density_reference, seed->internal_energy, seed->pressure_reference, seed->mass});
    refs[layer].emplace(seed->density_reference, seed->pressure_reference);
  }

  for (size_t i = 0; i < 7; ++i) {
    if (i >= 2 && core_only)
      continue;
    if (refs[i].size() < 3) {
      std::fprintf(stderr, "earth layer %zu: skipped (only %zu distinct refs)\n", i,
                   refs[i].size());
      continue;
    }
    const auto &baseline = find_material(*mat[i])->eos;
    double rho_lo = std::numeric_limits<double>::max();
    for (const auto &s : samples[i])
      rho_lo = std::min(rho_lo, s.density);

    const double rho_s = stable_fraction > 0.0 ? stable_fraction * rho_lo : 0.0;
    const planetary::eos::FitOptions opts{0.75 * baseline.rho0, 1.15 * baseline.rho0, 129, 3,
                                          rho_s};
    auto fit = planetary::eos::fit_tillotson(samples[i], baseline, opts);
    if (!std::isfinite(fit.weighted_rms_pressure_error)) {
      throw std::runtime_error("non-finite PREM fit residual");
    }
    std::fprintf(stderr,
                 "earth layer %zu: rho0=%.17g A=%.17g B=%.17g rms=%.17g Pa stability_density=%.17g "
                 "min_cold_slope=%.17g\n",
                 i, fit.material.rho0, fit.material.A, fit.material.B,
                 fit.weighted_rms_pressure_error, rho_s, fit.min_cold_slope);
    out[i] = fit.material;
  }
  return out;
}

struct ProfileReference {
  double rho, pressure, distance_to_boundary;
  int layer;
};

struct ProfileRow {
  unsigned count, invalid;
  unsigned pressure_floor_count;
  unsigned invalid_acoustic_count;
  double mass, rho, pressure, rho_ref, pressure_ref;
  double rho_abs_error, pressure_abs_error;
};

__device__ __forceinline__ bool profile_particle_valid(const planetary::sph::DensityResult &d,
                                                       const HydroInput &h, double *out_rho,
                                                       double *out_pressure,
                                                       std::uint32_t &eos_flags) {
  if (d.flags != 0)
    return false;
  if (!isfinite(d.h) || d.h <= 0.0)
    return false;
  if (!isfinite(d.rho) || d.rho <= 0.0)
    return false;
  const auto eos = planetary::eos::evaluate(h.material, d.rho, h.u);
  eos_flags = eos.flags;
  if (!isfinite(eos.pressure) || eos.pressure < 0.0)
    return false;
  if (eos.flags & 1u)
    return false;
  *out_rho = d.rho;
  *out_pressure = eos.pressure;
  return true;
}

__device__ void accumulate_profile_flags(ProfileRow *row, std::uint32_t eos_flags) {
  if (eos_flags & 0x2u)
    atomicAdd(&row->pressure_floor_count, 1u);
  if (eos_flags & (0x4u | 0x8u))
    atomicAdd(&row->invalid_acoustic_count, 1u);
}

__global__ void reduce_profile(const DensityInput *__restrict__ positions,
                               const HydroInput *__restrict__ inputs,
                               const planetary::sph::DensityResult *__restrict__ density,
                               const ProfileReference *__restrict__ ref,
                               ProfileRow *__restrict__ rows, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  const planetary::sph::DensityResult &d = density[i];
  const HydroInput &h = inputs[i];

  int layer = ref[i].layer;
  if (layer < 0 || layer > 6)
    return;

  double rho_v = 0.0;
  double p_v = 0.0;
  std::uint32_t eos_flags = 0;
  const bool valid = profile_particle_valid(d, h, &rho_v, &p_v, eos_flags);

  const double m = positions[i].mass;
  const double rho_ref = ref[i].rho;
  const double p_ref = ref[i].pressure;

  {
    ProfileRow *r = &rows[layer];
    atomicAdd(&r->count, 1u);
    atomicAdd(&r->mass, m);
    accumulate_profile_flags(r, eos_flags);
    if (valid) {
      atomicAdd(&r->rho, m * rho_v);
      atomicAdd(&r->pressure, m * p_v);
      atomicAdd(&r->rho_ref, m * rho_ref);
      atomicAdd(&r->pressure_ref, m * p_ref);
      atomicAdd(&r->rho_abs_error, m * fabs(rho_v - rho_ref));
      atomicAdd(&r->pressure_abs_error, m * fabs(p_v - p_ref));
    } else {
      atomicAdd(&r->invalid, 1u);
    }
  }

  if (isfinite(d.h) && d.h > 0.0 && ref[i].distance_to_boundary > 2.0 * d.h) {
    ProfileRow *r = &rows[layer + 7];
    atomicAdd(&r->count, 1u);
    atomicAdd(&r->mass, m);
    accumulate_profile_flags(r, eos_flags);
    if (valid) {
      atomicAdd(&r->rho, m * rho_v);
      atomicAdd(&r->pressure, m * p_v);
      atomicAdd(&r->rho_ref, m * rho_ref);
      atomicAdd(&r->pressure_ref, m * p_ref);
      atomicAdd(&r->rho_abs_error, m * fabs(rho_v - rho_ref));
      atomicAdd(&r->pressure_abs_error, m * fabs(p_v - p_ref));
    } else {
      atomicAdd(&r->invalid, 1u);
    }
  }
}

void write_body_profile(std::ostream &out, const HydroSnapshot &snap, DensityOptions options,
                        const planetary::impact::TheiaProfile *theia) {
  const int n = static_cast<int>(snap.position.size());
  out << std::setprecision(17);

  size_t outside_count = 0;
  double outside_mass = 0.0;
  Buf<DensityInput> dpos(static_cast<size_t>(n));
  Buf<HydroInput> din(static_cast<size_t>(n));
  Buf<planetary::sph::DensityResult> ddensity(static_cast<size_t>(n));
  Buf<ProfileReference> dref(static_cast<size_t>(n));
  ck(cudaMemcpy(dpos.data(), snap.position.data(), sizeof(DensityInput) * n,
                cudaMemcpyHostToDevice));
  ck(cudaMemcpy(din.data(), snap.input.data(), sizeof(HydroInput) * n, cudaMemcpyHostToDevice));

  std::vector<ProfileReference> h_ref(n);
  const double kBoundaries[7] = {0.0,       1221500.0, 3480000.0, 5701000.0,
                                 5961000.0, 6346600.0, 6368000.0};
  const double kSurface = theia ? theia->radius() : planetary::prem::radius_m;
  for (int i = 0; i < n; ++i) {
    const auto &p = snap.position[i];
    double r = std::hypot(p.x.x, p.x.y, p.x.z);
    if (r > kSurface) {
      ++outside_count;
      outside_mass += p.mass;
      h_ref[i].rho = 0.0;
      h_ref[i].pressure = 0.0;
      h_ref[i].distance_to_boundary = 0.0;
      h_ref[i].layer = -1;
      continue;
    }
    if (theia) {
      const auto s = theia->sample(r);
      h_ref[i].rho = s.density;
      h_ref[i].pressure = s.pressure;
      h_ref[i].layer = s.core ? 0 : 1;
      h_ref[i].distance_to_boundary = std::min(std::abs(r - theia->core_radius()), kSurface - r);
      continue;
    }
    auto s = planetary::prem::sample(r);
    h_ref[i].rho = s.density;
    h_ref[i].pressure = s.pressure;
    h_ref[i].layer = static_cast<int>(s.layer);
    double dmin = std::numeric_limits<double>::max();
    for (int k = 0; k < 7; ++k) {
      if (kBoundaries[k] == 0.0)
        continue;
      dmin = std::min(dmin, std::fabs(r - kBoundaries[k]));
    }
    dmin = std::min(dmin, std::fabs(r - kSurface));
    h_ref[i].distance_to_boundary = dmin;
  }
  ck(cudaMemcpy(dref.data(), h_ref.data(), sizeof(ProfileReference) * n, cudaMemcpyHostToDevice));

  planetary::sph::launch_density(dpos.data(), ddensity.data(), n, options);

  const int kBuckets = 14;
  Buf<ProfileRow> drows(kBuckets);
  ck(cudaMemset(drows.data(), 0, sizeof(ProfileRow) * kBuckets));
  reduce_profile<<<(n + 255) / 256, 256>>>(dpos.data(), din.data(), ddensity.data(), dref.data(),
                                           drows.data(), n);
  ck(cudaGetLastError());

  std::vector<ProfileRow> h_rows(kBuckets);
  ck(cudaMemcpy(h_rows.data(), drows.data(), sizeof(ProfileRow) * kBuckets,
                cudaMemcpyDeviceToHost));

  auto call_row = [&](int layer, const char *selection, const ProfileRow &row) {
    out << snap.step << ',' << snap.time << ',' << layer << ',' << selection << ',' << row.count
        << ',' << row.invalid << ',' << row.pressure_floor_count << ','
        << row.invalid_acoustic_count << ',' << row.mass << ',';
    if (row.invalid > 0 || row.count == 0) {
      out << "NA,NA,NA,NA,NA,NA,NA,NA\n";
      return;
    }
    double rho_m = row.rho / row.mass;
    double rho_r = row.rho_ref / row.mass;
    double p_m = row.pressure / row.mass;
    double p_r = row.pressure_ref / row.mass;
    double rel_rho = (rho_r != 0.0) ? (rho_m - rho_r) / rho_r : 0.0;
    double rel_p = (p_r != 0.0) ? (p_m - p_r) / p_r : 0.0;
    out << rho_m << ',' << rho_r << ',';
    if (rho_r != 0.0)
      out << rel_rho;
    else
      out << "NA";
    out << ',' << p_m << ',' << p_r << ',';
    if (p_r != 0.0)
      out << rel_p;
    else
      out << "NA";
    out << ',';
    if (row.rho_ref != 0.0)
      out << row.rho_abs_error / row.rho_ref;
    else
      out << "NA";
    out << ',';
    if (row.pressure_ref != 0.0)
      out << row.pressure_abs_error / row.pressure_ref;
    else
      out << "NA";
    out << '\n';
  };

  for (int k = 0; k < (theia ? 2 : 7); ++k)
    call_row(k, "all", h_rows[k]);
  for (int k = 0; k < (theia ? 2 : 7); ++k)
    call_row(k, "interior_2h", h_rows[7 + k]);
  out << snap.step << ',' << snap.time << ",-1,outside," << outside_count << ",0,NA,NA,"
      << outside_mass << ",NA,NA,NA,NA,NA,NA,NA,NA\n";
}

void run_relaxation(std::vector<DensityInput> const &positions,
                    std::vector<HydroInput> const &inputs, std::vector<double> const &softening,
                    HydroSimulationOptions const &options, std::uint64_t steps, double spin,
                    double vesc, double damping_rate, std::ostream *profile,
                    std::uint64_t profile_every, const planetary::impact::TheiaProfile *theia) {
  HydroSimulation sim(positions, inputs, softening, options);
  Measure measure(positions);
  if (profile) {
    write_body_profile(*profile, sim.snapshot(), options.density, theia);
    profile->flush();
    if (!*profile) {
      throw std::runtime_error("failed to write profile output");
    }
  }
  std::array<double, 2> m = measure.sample(sim.snapshot(), spin);
  printf("step,time_s,dt_s,max_spin_relative_speed_m_s,max_speed_over_vesc,max_initial_"
         "displacement_m,stage_flags,timestep_flags,retries,rejected_stage_flags\n");
  printf("%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%u,%u,%u,%u\n", (unsigned long long)0, 0.0, 0.0, m[0],
         m[0] / vesc, m[1], (unsigned)0, (unsigned)0, (unsigned)0, (unsigned)0);
  if (std::fflush(stdout) != 0) {
    throw std::runtime_error("failed to flush relaxation CSV");
  }
  for (std::uint64_t i = 0; i < steps; ++i) {
    StepOutcome out = sim.advance();
    if (!out.accepted) {
      const auto diag = sim.candidate_diagnostic();
      const auto acc = sim.snapshot();
      std::size_t shown = 0, total = 0;
      std::fprintf(stderr, "rejection diagnostic: "
                           "idx,r_accepted_m,r_candidate_m,u_accepted,u_candidate,rho,h,neighbors,"
                           "density_flags,hydro_flags,material_rho0\n");
      for (std::size_t k = 0; k < diag.size(); ++k) {
        const auto &d = diag[k];
        if (d.density.flags == 0 && (d.hydro_flags & ~4u) == 0 && std::isfinite(d.input.u) &&
            d.input.u >= 0.0)
          continue;
        ++total;
        if (shown++ >= 40)
          continue;
        const auto &a = acc.position[k].x;
        const auto &c = d.position.x;
        std::fprintf(stderr,
                     "rejection diagnostic: %zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%u,%u,%u,%.6g\n", k,
                     std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z),
                     std::sqrt(c.x * c.x + c.y * c.y + c.z * c.z), acc.input[k].u, d.input.u,
                     d.density.rho, d.density.h, d.density.neighbors, d.density.flags,
                     d.hydro_flags, d.input.material.rho0);
      }
      std::fprintf(stderr, "rejection diagnostic: flagged particles=%zu\n", total);
      {
        std::vector<std::size_t> idx(acc.input.size());
        for (std::size_t k = 0; k < idx.size(); ++k)
          idx[k] = k;
        std::partial_sort(
            idx.begin(), idx.begin() + std::min<std::size_t>(20, idx.size()), idx.end(),
            [&](std::size_t a, std::size_t b) { return acc.input[a].u < acc.input[b].u; });
        std::fprintf(stderr, "lowest-u accepted: idx,r_m,u,vr_m_s,material_rho0\n");
        for (std::size_t q = 0; q < std::min<std::size_t>(20, idx.size()); ++q) {
          const auto k = idx[q];
          const auto &x = acc.position[k].x;
          const auto &v = acc.input[k].v;
          const double r = std::sqrt(x.x * x.x + x.y * x.y + x.z * x.z);
          std::fprintf(stderr, "lowest-u accepted: %zu,%.6g,%.6g,%.6g,%.6g\n", k, r, acc.input[k].u,
                       (x.x * v.x + x.y * v.y + x.z * v.z) / r, acc.input[k].material.rho0);
        }
      }
      throw std::runtime_error("step rejected: stage_flags=" + std::to_string(out.stage_flags) +
                               " timestep_flags=" + std::to_string(out.timestep.flags));
    }
    if (damping_rate > 0.0) {
      bool damped = sim.damp_relaxation_velocity(
          RelaxationOptions{Vec3{}, Vec3{}, Vec3{0., 0., spin}, damping_rate, out.timestep.dt});
      if (!damped) {
        throw std::runtime_error("damping failed: stage_flags=" + std::to_string(out.stage_flags) +
                                 " timestep_flags=" + std::to_string(out.timestep.flags));
      }
    }
    if (profile && profile_every > 0 && (i + 1) < steps && ((i + 1) % profile_every) == 0) {
      write_body_profile(*profile, sim.snapshot(), options.density, theia);
      profile->flush();
      if (!*profile) {
        throw std::runtime_error("failed to write profile output");
      }
    }
    std::array<double, 2> mm = measure.sample(sim.snapshot(), spin);
    printf("%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%u,%u,%u,%u\n", (unsigned long long)out.step,
           out.time, out.timestep.dt, mm[0], mm[0] / vesc, mm[1], (unsigned)out.stage_flags,
           (unsigned)out.timestep.flags, out.retries, out.rejected_stage_flags);
    if (std::fflush(stdout) != 0) {
      throw std::runtime_error("failed to flush relaxation CSV");
    }
  }
  if (profile) {
    write_body_profile(*profile, sim.snapshot(), options.density, theia);
    profile->flush();
    if (!*profile)
      throw std::runtime_error("failed to write profile output");
  }
  if (options.pair_omega > 0.) {
    auto pk = sim.pair_peaks();
    std::fprintf(stderr,
                 "pair_omega=%.12g max_acceleration_m_s2=%.12g max_potential_J_kg=%.12g "
                 "max_link_strain=%.12g\n",
                 options.pair_omega, pk.acceleration, pk.potential, pk.strain);
  }
}

}

int main(int argc, char **argv) {
  try {

    if (argc < 6 || argc > 16) {
      std::fprintf(
          stderr,
          "usage: %s <even-total-N> <earth|theia> <steps> <max-dt-s> "
          "<damping-time-s> [--vacuum-acoustic-floor] [--stagger-shells] [--merge-thin-layers] "
          "[--profile=PATH] [--profile-every=N] [--fit-prem|--fit-prem-core] "
          "[--stable-fit=FRACTION] [--bulk-acoustic-floor=FRACTION] [--well-balanced] [--pulse=V] "
          "[--earth-spin=RAD_S] [--earth-file=PATH] [--theia-file=PATH] [--pair-omega=RAD_S] "
          "[--radial-probe=M_S]\n",
          argv[0]);
      return 2;
    }

    const std::uint64_t total_n = parse_positive_uint64(argv[1], "even-total-N");
    if ((total_n % 2ULL) != 0ULL) {
      fail("even-total-N must be even");
    }
    if (total_n > static_cast<std::uint64_t>((1ULL << 20))) {
      fail("even-total-N exceeds 2^20");
    }

    const std::string body_arg = argv[2];
    if (body_arg != "earth" && body_arg != "theia") {
      fail("body selector must be 'earth' or 'theia'");
    }
    const std::uint32_t target_body_index = (body_arg == "earth") ? 0u : 1u;

    const std::uint64_t steps = parse_positive_uint64(argv[3], "steps");
    const double max_dt_s = parse_positive_finite(argv[4], "max-dt-s");
    const double damping_time_s = parse_nonnegative_finite(argv[5], "damping-time-s");

    bool vacuum_acoustic_floor = false;
    bool stagger_shells = false;
    bool merge_thin_layers = false;
    std::string profile_path;
    bool fit_prem = false;
    bool fit_prem_core = false;
    double stable_fraction = 0.0;
    double bulk_floor_fraction = 0.0;
    bool well_balanced = false;
    bool pulse_given = false;
    double pulse = 0.0;
    bool profile_every_given = false;
    std::uint64_t profile_every = 0;
    double pair_omega = 0.;
    std::string earth_file, theia_file;
    double probe = 0.;
    bool earth_spin_given = false;
    double earth_spin = 0.0;
    for (int i = 6; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg.starts_with("--theia-file=")) {
        if (!theia_file.empty() || arg.size() == 13)
          fail("invalid --theia-file");
        theia_file = arg.substr(13);
      } else if (arg.starts_with("--radial-probe=")) {
        if (probe)
          fail("duplicate probe");
        probe = parse_finite(arg.c_str() + 15, "radial-probe");
      } else if (arg.starts_with("--pair-omega=")) {
        if (pair_omega)
          fail("duplicate pair frequency");
        pair_omega = parse_positive_finite(arg.c_str() + 13, "pair-omega");
      } else if (arg == "--vacuum-acoustic-floor") {
        if (vacuum_acoustic_floor)
          fail("duplicate flag: --vacuum-acoustic-floor");
        vacuum_acoustic_floor = true;
      } else if (arg.starts_with("--bulk-acoustic-floor=")) {
        if (bulk_floor_fraction > 0.0)
          fail("duplicate flag: --bulk-acoustic-floor");
        bulk_floor_fraction =
            parse_positive_finite(arg.c_str() + std::string("--bulk-acoustic-floor=").size(),
                                  "bulk-acoustic-floor fraction");
        if (bulk_floor_fraction > 1.0)
          fail("--bulk-acoustic-floor fraction must be in (0,1]");
      } else if (arg == "--merge-thin-layers") {
        if (merge_thin_layers)
          fail("duplicate flag: --merge-thin-layers");
        merge_thin_layers = true;
      } else if (arg == "--stagger-shells") {
        if (stagger_shells)
          fail("duplicate flag: --stagger-shells");
        stagger_shells = true;
      } else if (arg.starts_with("--profile=")) {
        std::string suffix = arg.substr(std::string("--profile=").size());
        if (suffix.empty() || !profile_path.empty()) {
          fail("--profile requires a non-empty path and may be given at most once");
        }
        profile_path = suffix;
      } else if (arg.starts_with("--stable-fit=")) {
        if (stable_fraction > 0.0)
          fail("duplicate flag: --stable-fit");
        stable_fraction = parse_positive_finite(arg.c_str() + std::string("--stable-fit=").size(),
                                                "stable-fit fraction");
        if (stable_fraction >= 1.0)
          fail("--stable-fit fraction must be in (0,1)");
      } else if (arg == "--fit-prem" || arg == "--fit-prem-core") {
        if (fit_prem)
          fail("duplicate or combined --fit-prem/--fit-prem-core");
        fit_prem = true;
        fit_prem_core = (arg == "--fit-prem-core");
      } else if (arg == "--well-balanced") {
        if (well_balanced)
          fail("duplicate flag: --well-balanced");
        well_balanced = true;
      } else if (arg.starts_with("--pulse=")) {
        if (pulse_given)
          fail("duplicate flag: --pulse");
        pulse = parse_finite(arg.c_str() + std::string("--pulse=").size(), "pulse");
        pulse_given = true;
      } else if (arg.starts_with("--profile-every=")) {
        if (profile_every_given)
          fail("duplicate flag: --profile-every");
        profile_every = parse_positive_uint64(arg.c_str() + std::string("--profile-every=").size(),
                                              "profile-every");
        profile_every_given = true;
      } else if (arg.starts_with("--earth-file=")) {
        if (!earth_file.empty() || arg.size() == 13)
          fail("invalid --earth-file");
        earth_file = arg.substr(13);
      } else if (arg.starts_with("--earth-spin=")) {
        if (earth_spin_given)
          fail("duplicate flag: --earth-spin");
        earth_spin = parse_finite(arg.c_str() + std::string("--earth-spin=").size(), "earth-spin");
        earth_spin_given = true;
      } else {
        fail("unknown argument: " + arg);
      }
    }

    if (well_balanced && (fit_prem || merge_thin_layers || vacuum_acoustic_floor ||
                          bulk_floor_fraction > 0.0 || stable_fraction > 0.0))
      fail("--well-balanced requires the baseline materials and no acoustic floors");
    if (pulse_given && !well_balanced)
      fail("--pulse requires --well-balanced");
    if (profile_every_given && profile_path.empty())
      fail("--profile-every requires --profile");
    if (well_balanced && target_body_index != 0u)
      fail("--well-balanced requires Earth target");
    if (earth_spin_given && well_balanced)
      fail("--earth-spin cannot be combined with --well-balanced");
    if (earth_spin_given && body_arg == "theia")
      fail("--earth-spin cannot be combined with theia target");

    OrbitState earth_orbit = default_earth_theia();
    if (earth_spin_given) {
      earth_orbit.spin1 = earth_spin;
    }
    ImpactSeed seed = generate_impact_seed(static_cast<std::size_t>(total_n), kSeed, earth_orbit,
                                           1.2, stagger_shells);

    if (!theia_file.empty()) {
      if (!target_body_index || !earth_file.empty() || vacuum_acoustic_floor || stagger_shells ||
          merge_thin_layers || bulk_floor_fraction > 0)
        fail("--theia-file needs isolated Theia and unmodified materials");
      std::ifstream file(theia_file);
      if (!file)
        fail("cannot read Theia seed");
      load_theia(seed, std::string(std::istreambuf_iterator<char>(file), {}));
    }
    if (!earth_file.empty()) {
      if (!earth_spin_given || well_balanced || fit_prem || merge_thin_layers ||
          vacuum_acoustic_floor || bulk_floor_fraction > 0 || stagger_shells)
        fail("--earth-file requires --earth-spin and unmodified materials and forces");
      std::ifstream file(earth_file);
      if (!file)
        fail("cannot read rotating Earth");
      load_rotating_earth(seed, std::string(std::istreambuf_iterator<char>(file), {}));
    }
    if (seed.particles.size() != static_cast<std::size_t>(total_n)) {
      fail("seed particle count mismatch");
    }

    std::vector<const ImpactParticleSeed *> selected;
    selected.reserve(seed.particles.size());
    for (const auto &p : seed.particles) {
      if (p.body == target_body_index) {
        selected.push_back(&p);
      }
    }
    if (selected.empty()) {
      fail("no particles found for requested body");
    }
    const std::size_t n_sel = selected.size();
    if (n_sel > static_cast<std::size_t>((1ULL << 20))) {
      fail("selected particle count exceeds int range");
    }

    if (bulk_floor_fraction > 0.0 && vacuum_acoustic_floor)
      fail("--bulk-acoustic-floor and --vacuum-acoustic-floor are exclusive");
    if (stable_fraction > 0.0 && !fit_prem)
      fail("--stable-fit requires --fit-prem or --fit-prem-core");
    decltype(fit_earth_layers(selected, fit_prem_core, 0.0)) fitted{};
    if (fit_prem) {
      if (target_body_index != 0)
        fail("PREM fitting requires Earth target");
      fitted = fit_earth_layers(selected, fit_prem_core, stable_fraction);
    }

    const OrbitState &orbit = seed.orbit;
    const double body_px = (target_body_index == 0u) ? orbit.pos1[0] : orbit.pos2[0];
    const double body_py = (target_body_index == 0u) ? orbit.pos1[1] : orbit.pos2[1];
    const double body_pz = (target_body_index == 0u) ? orbit.pos1[2] : orbit.pos2[2];
    const double body_vx = (target_body_index == 0u) ? orbit.vel1[0] : orbit.vel2[0];
    const double body_vy = (target_body_index == 0u) ? orbit.vel1[1] : orbit.vel2[1];
    const double body_vz = (target_body_index == 0u) ? orbit.vel1[2] : orbit.vel2[2];
    double spin_z = (target_body_index == 0u) ? orbit.spin1 : orbit.spin2;

    std::vector<DensityInput> positions;
    std::vector<HydroInput> inputs;
    std::vector<double> softening;
    positions.reserve(n_sel);
    inputs.reserve(n_sel);
    softening.reserve(n_sel);

    double min_h = std::numeric_limits<double>::max();
    double max_h = 0.0;

    for (std::size_t k = 0; k < n_sel; ++k) {
      const ImpactParticleSeed &particle = *selected[k];

      DensityInput pos;
      const double lx = particle.position[0] - body_px;
      const double ly = particle.position[1] - body_py;
      const double lz = particle.position[2] - body_pz;
      pos.x = Vec3{lx, ly, lz};
      pos.mass = particle.mass;
      pos.initial_h = particle.h;
      pos.eta_override = particle.eta_override;
      positions.push_back(pos);

      HydroInput input;
      input.v = Vec3{particle.velocity[0] - body_vx, particle.velocity[1] - body_vy,
                     particle.velocity[2] - body_vz};
      input.u = particle.internal_energy;

      const auto *material = find_material(particle.material);
      if (!material) {
        fail("invalid material id in seed");
      }
      input.material = material->eos;
      if (fit_prem && fitted.at(particle.layer)) {
        input.material = *fitted.at(particle.layer);
      }

      if (merge_thin_layers && target_body_index == 0u &&
          (particle.layer == 5u || particle.layer == 6u)) {
        input.material = find_material(MaterialId::olivine)->eos;
        if (fit_prem && fitted.at(4))
          input.material = *fitted.at(4);
      }
      if (vacuum_acoustic_floor) {
        input.material.vacuum_sound_speed = 1.0;
      }

      if (bulk_floor_fraction > 0.0) {
        input.material.vacuum_sound_speed =
            bulk_floor_fraction * std::sqrt(input.material.A / input.material.rho0);
      }

      if (probe) {
        const double radius = target_body_index ? orbit.radius2 : orbit.radius1;
        const double r = pos.x.norm();
        input.v = input.v + pos.x * (4 * probe * (1 - r / radius) / radius);
      }
      inputs.push_back(input);
      softening.push_back(particle.h);

      min_h = std::min(min_h, particle.h);
      max_h = std::max(max_h, particle.h);
    }

    HydroSimulationOptions options;
    options.density.eta = 1.2;
    options.density.h_min = 0.01 * min_h;
    options.density.h_max = 8.0 * max_h;
    options.density.relative_tolerance = earth_file.empty() && theia_file.empty() ? 1e-3 : 1e-13;
    options.density.max_iterations = 60;
    options.timestep.maximum_dt = max_dt_s;
    options.timestep.minimum_dt = 1e-9;
    options.maximum_step_retries = 8;
    if (pair_omega && (well_balanced || damping_time_s > 0))
      fail("pair regularization requires free integration");
    options.pair_omega = pair_omega;

    if (well_balanced) {
      spin_z = 0.0;
      options.density.fixed_h = true;
      balance_earth(positions, inputs, softening, options.density, pulse);
    }

    double v_esc = std::sqrt(2.0 * planetary::impact::G *
                             (target_body_index == 0u ? orbit.mass1 : orbit.mass2) /
                             (target_body_index == 0u ? orbit.radius1 : orbit.radius2));
    std::ofstream profile_file;
    if (!profile_path.empty()) {
      profile_file.open(profile_path);
      if (!profile_file) {
        fail("failed to open profile output file: " + profile_path);
      }
      profile_file.imbue(std::locale::classic());
      profile_file << "step,time_s,layer,selection,count,invalid,pressure_floor_count,invalid_"
                      "acoustic_count,mass_kg,rho_mean,rho_prem_mean,relative_rho,p_mean,p_prem_"
                      "mean,relative_p,rho_l1,p_l1\n";
    }
    const double damping_rate = damping_time_s > 0.0 ? 1.0 / damping_time_s : 0.0;
    planetary::impact::TheiaProfile theia(orbit.mass2, orbit.radius2);
    run_relaxation(positions, inputs, softening, options, steps, spin_z, v_esc, damping_rate,
                   profile_path.empty() ? nullptr : &profile_file, profile_every,
                   target_body_index ? &theia : nullptr);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "planetary_impact_relax: exception: %s\n", e.what());
    return 1;
  }
}
