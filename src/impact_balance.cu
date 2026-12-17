#include <planetary/archive.hpp>
#include <planetary/manifest.hpp>
#include <planetary/gravity.hpp>
#include <planetary/hydro.hpp>
#include <planetary/balance.hpp>
#include <planetary/pair_graph.hpp>
#include <bit>
#include <charconv>
#include <string_view>
#include <planetary/run_view.hpp>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arch = planetary::archive;
namespace sph = planetary::sph;
using planetary::GravityBody;
using planetary::GravityField;
using planetary::sph::Vec3;

namespace {

template <class T> struct DevBuf {
  T *ptr = nullptr;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) {
    if (n == 0)
      return;
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T));
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(e));
  }
  ~DevBuf() {
    if (ptr)
      cudaFree(ptr);
  }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
  DevBuf(DevBuf &&o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  DevBuf &operator=(DevBuf &&o) noexcept {
    if (this != &o) {
      if (ptr)
        cudaFree(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  T *get() const { return ptr; }
};

void cuda_ok(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline double norm3(double a, double b, double c) { return std::sqrt(a * a + b * b + c * c); }

inline bool finite3(double a, double b, double c) {
  return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
}

void validate_input_particle(const arch::Particle &p, std::size_t i) {
  if (!p.active)
    throw std::runtime_error("inactive particle at index " + std::to_string(i));
  if (!(p.h > 0.0) || !std::isfinite(p.h))
    throw std::runtime_error("h not positive finite at index " + std::to_string(i));
  if (!std::isfinite(p.mass))
    throw std::runtime_error("mass non-finite at index " + std::to_string(i));
  if (!finite3(p.x[0], p.x[1], p.x[2]))
    throw std::runtime_error("position non-finite at index " + std::to_string(i));
  if (!finite3(p.v[0], p.v[1], p.v[2]))
    throw std::runtime_error("velocity non-finite at index " + std::to_string(i));
  if (!std::isfinite(p.u))
    throw std::runtime_error("internal energy non-finite at index " + std::to_string(i));
}

void emit_num(std::string &out, double v) {
  if (!std::isfinite(v))
    throw std::runtime_error("non-finite value reached CSV serialization");
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  out.append(buf);
}

void emit_ld(std::string &out, long double v) {
  if (!std::isfinite(v))
    throw std::runtime_error("non-finite long double reached CSV serialization");
  char buf[128];
  std::snprintf(buf, sizeof buf, "%.21Le", v);
  out.append(buf);
}

sph::BalanceResult compute_balance_gpu(int n, int scratch_count, const std::vector<Vec3> &x,
                                       const std::vector<double> &mass,
                                       const std::vector<double> &h_soft,
                                       const std::vector<Vec3> &v, const std::vector<double> &u) {
  std::vector<GravityBody> bodies(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i)
    bodies[static_cast<std::size_t>(i)] = {
        x[static_cast<std::size_t>(i)].x, x[static_cast<std::size_t>(i)].y,
        x[static_cast<std::size_t>(i)].z, mass[static_cast<std::size_t>(i)],
        h_soft[static_cast<std::size_t>(i)]};

  std::vector<sph::DensityInput> din(static_cast<std::size_t>(n));
  std::vector<sph::HydroInput> hin(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    auto idx = static_cast<std::size_t>(i);
    din[idx] = sph::DensityInput{};
    din[idx].x = x[idx];
    din[idx].mass = mass[idx];
    hin[idx] = sph::HydroInput{};
    hin[idx].v = v[idx];
    hin[idx].u = u[idx];
  }

  DevBuf<GravityBody> d_bodies(static_cast<std::size_t>(n));
  DevBuf<GravityField> d_fields(static_cast<std::size_t>(n));
  DevBuf<sph::DensityInput> d_din(static_cast<std::size_t>(n));
  DevBuf<sph::HydroInput> d_hin(static_cast<std::size_t>(n));
  DevBuf<sph::BalanceResult> d_scratch(static_cast<std::size_t>(scratch_count));
  DevBuf<sph::BalanceResult> d_result(1);

  cuda_ok(cudaMemcpy(d_bodies.get(), bodies.data(),
                     static_cast<std::size_t>(n) * sizeof(GravityBody), cudaMemcpyHostToDevice),
          "memcpy bodies");
  cuda_ok(cudaMemcpy(d_din.get(), din.data(),
                     static_cast<std::size_t>(n) * sizeof(sph::DensityInput),
                     cudaMemcpyHostToDevice),
          "memcpy din");
  cuda_ok(cudaMemcpy(d_hin.get(), hin.data(), static_cast<std::size_t>(n) * sizeof(sph::HydroInput),
                     cudaMemcpyHostToDevice),
          "memcpy hin");

  planetary::launch_gravity(d_bodies.get(), d_fields.get(), n, nullptr);
  cuda_ok(cudaDeviceSynchronize(), "gravity sync");

  sph::launch_balance(d_din.get(), d_hin.get(), d_fields.get(), n, d_scratch.get(), scratch_count,
                      d_result.get(), nullptr);
  cuda_ok(cudaDeviceSynchronize(), "balance sync");

  sph::BalanceResult r{};
  cuda_ok(cudaMemcpy(&r, d_result.get(), sizeof(sph::BalanceResult), cudaMemcpyDeviceToHost),
          "memcpy balance result");
  return r;
}

void ensure_finite_balance(const sph::BalanceResult &b, const char *where) {
  if (!std::isfinite(b.mass) || !finite3(b.momentum[0], b.momentum[1], b.momentum[2]) ||
      !finite3(b.angular_momentum[0], b.angular_momentum[1], b.angular_momentum[2]) ||
      !std::isfinite(b.kinetic) || !std::isfinite(b.internal) || !std::isfinite(b.gravitational))
    throw std::runtime_error(std::string("non-finite balance output at ") + where);
  if (b.invalid_count != 0)
    throw std::runtime_error(std::string("invalid_count nonzero at ") + where);
}

}

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      std::fprintf(stderr, "usage: %s RUN\n", argv[0]);
      return 2;
    }
    std::filesystem::path run = argv[1];

    cuda_ok(cudaFree(nullptr), "cuda init");

    arch::Manifest man = arch::verify_run(run);
    if (man.model_version != "experimental-unrelaxed-v1" &&
        man.model_version != "experimental-staggered-shells-v2" &&
        !man.model_version.starts_with("spin-v1-")) {
      throw std::runtime_error("unexpected model_version: " + man.model_version);
    }

    const std::string_view prefix = man.solver_version.starts_with("series-v2-")
                                        ? "series-v2-pair-v2-"
                                        : "direct-sph-kdk-v1-pair-v2-";
    double omega = 0.;
    if (man.solver_version.starts_with(prefix)) {
      std::uint64_t word = 0;
      const auto end = man.solver_version.data() + man.solver_version.size();
      auto parsed = std::from_chars(man.solver_version.data() + prefix.size(), end, word);
      omega = std::bit_cast<double>(word);
      if (parsed.ec != std::errc{} || parsed.ptr != end || !(omega > 0. && omega <= 1.))
        throw std::runtime_error("invalid archived pair frequency");
    } else if (man.solver_version != "direct-sph-kdk-v1" &&
               man.solver_version != "tree-sph-kdk-theta05-quad-v1")
      throw std::runtime_error("unexpected solver_version: " + man.solver_version);
    if (man.frames.empty())
      throw std::runtime_error("manifest has no frames");

    arch::Frame f0 = arch::load_verified_frame(run, man.frames.front());
    if (f0.step != 0)
      throw std::runtime_error("first frame step must be zero");

    const std::size_t n = f0.particles.size();
    if (n < 1 || n > (std::size_t{1} << 20))
      throw std::runtime_error("particle count must be in [1, 1<<20]");
    for (std::size_t i = 0; i < n; ++i)
      validate_input_particle(f0.particles[i], i);

    std::vector<std::uint64_t> ids0(n);
    std::vector<double> mass0(n);
    std::vector<double> h0(n);
    std::vector<Vec3> x0(n);
    std::vector<Vec3> v0(n);
    std::vector<double> u0(n);

    double max_absx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto &p = f0.particles[i];
      ids0[i] = p.id;
      mass0[i] = p.mass;
      h0[i] = p.h;
      x0[i] = {p.x[0], p.x[1], p.x[2]};
      v0[i] = {p.v[0], p.v[1], p.v[2]};
      u0[i] = p.u;
      double mag = norm3(p.x[0], p.x[1], p.x[2]);
      if (mag > max_absx)
        max_absx = mag;
    }

    sph::PairGraph graph;
    if (omega > 0.) {
      std::vector<sph::DensityInput> ref(n);
      int split = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const auto id = f0.particles[i].body;
        if (id == 0 && i == static_cast<std::size_t>(split))
          ++split;
        else if (id != 1)
          throw std::runtime_error("unexpected body layout");
        ref[i] = {x0[i], mass0[i], h0[i]};
      }
      if (split == 0 || split == static_cast<int>(n))
        throw std::runtime_error("missing body");
      graph = sph::make_pair_graph(ref, split, omega);
    }

    const int n_int = static_cast<int>(n);
    int scratch_count = (n_int + sph::balance_block_size - 1) / sph::balance_block_size;
    if (scratch_count < 1)
      scratch_count = 1;

    sph::BalanceResult b0 = compute_balance_gpu(n_int, scratch_count, x0, mass0, h0, v0, u0);
    ensure_finite_balance(b0, "frame 0");

    const double M0 = b0.mass;
    const double K0 = b0.kinetic;
    const double U0 = b0.internal;
    const double W0 = b0.gravitational;

    const long double E_ref_ld = std::fabs(static_cast<long double>(K0)) +
                                 std::fabs(static_cast<long double>(U0)) +
                                 std::fabs(static_cast<long double>(W0));
    if (!(E_ref_ld > 0.0L) || !std::isfinite(E_ref_ld))
      throw std::runtime_error("E_ref not positive finite");

    const double p_ref = std::sqrt(2.0 * M0 * K0);
    if (!(p_ref > 0.0) || !std::isfinite(p_ref))
      throw std::runtime_error("p_ref not positive finite");

    const double L_ref = p_ref * max_absx;
    if (!(L_ref > 0.0) || !std::isfinite(L_ref))
      throw std::runtime_error("L_ref not positive finite");

    const double p0v[3] = {b0.momentum[0], b0.momentum[1], b0.momentum[2]};
    const double L0v[3] = {b0.angular_momentum[0], b0.angular_momentum[1], b0.angular_momentum[2]};

    std::string out;
    out.reserve(256 + 200 * man.frames.size());
    out.append("step,time_s,mass_kg,px_kg_m_s,py_kg_m_s,pz_kg_m_s,"
               "lx_kg_m2_s,ly_kg_m2_s,lz_kg_m2_s,"
               "kinetic_j,internal_j,gravitational_j,total_j,"
               "delta_energy_relative,delta_momentum_relative,delta_angular_momentum_relative");
    if (omega > 0.)
      out.append(",pair_potential_j");
    out.push_back('\n');

    auto emit_row = [&](std::uint64_t step, double time, const sph::BalanceResult &b,
                        long double dE_ld, long double link_energy) {
      out.append(std::to_string(static_cast<unsigned long long>(step)));
      out.push_back(',');
      emit_num(out, time);
      out.push_back(',');
      emit_num(out, b.mass);
      out.push_back(',');
      emit_num(out, b.momentum[0]);
      out.push_back(',');
      emit_num(out, b.momentum[1]);
      out.push_back(',');
      emit_num(out, b.momentum[2]);
      out.push_back(',');
      emit_num(out, b.angular_momentum[0]);
      out.push_back(',');
      emit_num(out, b.angular_momentum[1]);
      out.push_back(',');
      emit_num(out, b.angular_momentum[2]);
      out.push_back(',');
      emit_num(out, b.kinetic);
      out.push_back(',');
      emit_num(out, b.internal);
      out.push_back(',');
      emit_num(out, b.gravitational);
      out.push_back(',');

      long double total_ld = static_cast<long double>(b.kinetic) +
                             static_cast<long double>(b.internal) +
                             static_cast<long double>(b.gravitational) + link_energy;
      emit_num(out, static_cast<double>(total_ld));
      out.push_back(',');

      long double der = std::fabs(dE_ld) / E_ref_ld;
      emit_ld(out, der);
      out.push_back(',');

      double dp[3] = {b.momentum[0] - p0v[0], b.momentum[1] - p0v[1], b.momentum[2] - p0v[2]};
      emit_num(out, norm3(dp[0], dp[1], dp[2]) / p_ref);
      out.push_back(',');

      double dL[3] = {b.angular_momentum[0] - L0v[0], b.angular_momentum[1] - L0v[1],
                      b.angular_momentum[2] - L0v[2]};
      emit_num(out, norm3(dL[0], dL[1], dL[2]) / L_ref);
      if (omega > 0.) {
        out.push_back(',');
        emit_ld(out, link_energy);
      }
      out.push_back('\n');
    };

    for (std::size_t fi = 0; fi < man.frames.size(); ++fi) {
      arch::Frame f = (fi == 0) ? std::move(f0) : arch::load_verified_frame(run, man.frames[fi]);

      if (f.particles.size() != n)
        throw std::runtime_error("frame " + std::to_string(fi) + ": count mismatch");
      for (std::size_t i = 0; i < n; ++i) {
        const auto &p = f.particles[i];
        validate_input_particle(p, i);
        if (p.id != ids0[i])
          throw std::runtime_error("frame " + std::to_string(fi) + ": id/order mismatch at idx " +
                                   std::to_string(i));
        if (p.mass != mass0[i])
          throw std::runtime_error("frame " + std::to_string(fi) + ": mass mutation at idx " +
                                   std::to_string(i));
      }

      if (fi == 0) {
        emit_row(f.step, f.time, b0, 0.0L, 0.0L);
        continue;
      }

      std::vector<Vec3> x(n), v(n);
      std::vector<double> m(n), u(n);
      for (std::size_t i = 0; i < n; ++i) {
        const auto &p = f.particles[i];
        x[i] = {p.x[0], p.x[1], p.x[2]};
        v[i] = {p.v[0], p.v[1], p.v[2]};
        m[i] = p.mass;
        u[i] = p.u;
      }

      sph::BalanceResult b = compute_balance_gpu(n_int, scratch_count, x, m, h0, v, u);
      ensure_finite_balance(b, ("frame " + std::to_string(fi)).c_str());

      const long double dK = static_cast<long double>(b.kinetic) - static_cast<long double>(K0);
      const long double dU = static_cast<long double>(b.internal) - static_cast<long double>(U0);
      const long double dW =
          static_cast<long double>(b.gravitational) - static_cast<long double>(W0);
      long double link_energy = 0.;
      if (omega > 0.) {
        for (std::size_t i = 0; i < n; ++i) {
          for (int q = graph.offsets[i]; q < graph.offsets[i + 1]; ++q) {
            const auto &link = graph.edges[q];
            if (static_cast<std::size_t>(link.index) <= i)
              continue;
            link_energy += mass0[i] * sph::link_potential((x[i] - x[link.index]).norm(), link);
          }
        }
      }
      const long double dE = dK + dU + dW + link_energy;

      emit_row(f.step, f.time, b, dE, link_energy);
    }

    if (std::fwrite(out.data(), 1, out.size(), stdout) != out.size())
      throw std::runtime_error("stdout write failed");
    if (std::fflush(stdout) != 0)
      throw std::runtime_error("stdout flush failed");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "planetary_impact_balance: %s\n", e.what());
    return 1;
  }
}
