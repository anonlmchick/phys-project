#include "planetary/materials.hpp"
#include "planetary/run_view.hpp"

#include <cuda_runtime.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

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

struct MatterInput {
  double mass, rho, u, cv;
  int layer;
  planetary::eos::Tillotson eos;
};

struct MatterRow {
  unsigned count, pressure_floor_count, invalid_sound_count;
  unsigned high_pressure_count, invalid_eos_count;
  double mass, pressure_floor_mass;
  unsigned long long max_pressure_bits, max_temp_bits;
};

__global__ void measure_matter_kernel(const MatterInput *__restrict__ in,
                                      MatterRow *__restrict__ rows, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const auto &p = in[i];
  auto &row = rows[p.layer];
  const auto state = planetary::eos::evaluate(p.eos, p.rho, p.u);
  double P = state.pressure;
  double T = p.u / p.cv;
  unsigned flags = state.flags;
  atomicAdd(&row.mass, p.mass);
  atomicAdd(&row.count, 1u);
  if ((flags & 1u) || !isfinite(P) || !isfinite(T) || P < 0.0 || T < 0.0) {
    atomicAdd(&row.invalid_eos_count, 1u);
    return;
  }
  if (flags & 2u) {
    atomicAdd(&row.pressure_floor_count, 1u);
    atomicAdd(&row.pressure_floor_mass, p.mass);
  }
  if (flags & 4u)
    atomicAdd(&row.invalid_sound_count, 1u);
  if (P > 1e12)
    atomicAdd(&row.high_pressure_count, 1u);
  unsigned long long Pb = __double_as_longlong(fabs(P));
  unsigned long long Tb = __double_as_longlong(fabs(T));
  atomicMax(&row.max_pressure_bits, Pb);
  atomicMax(&row.max_temp_bits, Tb);
}

std::array<MatterRow, 9> measure_matter(const std::vector<MatterInput> &inputs) {
  std::array<MatterRow, 9> host{};
  if (inputs.empty() || inputs.size() > (1u << 20))
    return host;

  DevBuf<MatterInput> d_in(inputs.size());
  DevBuf<MatterRow> d_rows(9);
  cuda_ok(cudaMemcpy(d_in.get(), inputs.data(), inputs.size() * sizeof(MatterInput),
                     cudaMemcpyHostToDevice),
          "matter: copy input");
  cuda_ok(cudaMemset(d_rows.get(), 0, 9 * sizeof(MatterRow)), "matter: memset rows");

  unsigned n = (unsigned)inputs.size();
  unsigned threads = 256;
  unsigned blocks = (n + threads - 1) / threads;
  measure_matter_kernel<<<blocks, threads>>>(d_in.get(), d_rows.get(), n);
  cuda_ok(cudaGetLastError(), "matter: kernel launch");
  cuda_ok(cudaDeviceSynchronize(), "matter: kernel sync");

  cuda_ok(cudaMemcpy(host.data(), d_rows.get(), 9 * sizeof(MatterRow), cudaMemcpyDeviceToHost),
          "matter: copy rows");
  return host;
}

int run_matter(std::filesystem::path const &dir) {
  namespace pa = planetary::archive;
  auto manifest = pa::verify_run(dir);
  if (manifest.model_version != "experimental-unrelaxed-v1" &&
      manifest.model_version != "experimental-staggered-shells-v2") {
    throw std::runtime_error("unsupported model: " + manifest.model_version);
  }
  static constexpr double kCv[9] = {449, 449, 1000, 1000, 1000, 790, 4184, 449, 1000};
  std::printf("step,time_s,layer,count,mass_kg,max_pressure_pa,max_t_proxy_k,"
              "pressure_floor_count,pressure_floor_mass_fraction,"
              "invalid_baseline_sound_count,above_1tpa_count,invalid_eos_count\n");
  for (const auto &record : manifest.frames) {
    auto frame = pa::load_verified_frame(dir, record);
    std::vector<MatterInput> inputs;
    for (const auto &p : frame.particles) {
      if (!p.active)
        continue;
      if (!(std::isfinite(p.rho) && p.rho > 0.0) || !(std::isfinite(p.mass) && p.mass > 0.0) ||
          !(std::isfinite(p.u) && p.u >= 0.0) || p.layer > 8)
        throw std::runtime_error("invalid active particle state");
      auto material = planetary::find_material(static_cast<planetary::MaterialId>(p.material));
      if (!material)
        throw std::runtime_error("unknown material");
      inputs.push_back(
          {p.mass, p.rho, p.u, kCv[p.layer], static_cast<int>(p.layer), material->eos});
    }
    auto rows = measure_matter(inputs);
    for (size_t layer = 0; layer < rows.size(); ++layer) {
      const auto &r = rows[layer];
      if (r.count == 0)
        continue;
      char pb[64], tb[64];
      if (r.invalid_eos_count == r.count) {
        std::snprintf(pb, 64, "unavailable");
        std::snprintf(tb, 64, "unavailable");
      } else {
        std::snprintf(pb, 64, "%.17g", std::bit_cast<double>(r.max_pressure_bits));
        std::snprintf(tb, 64, "%.17g", std::bit_cast<double>(r.max_temp_bits));
      }
      double frac = r.mass > 0.0 ? r.pressure_floor_mass / r.mass : 0.0;
      std::printf("%llu,%.17g,%zu,%u,%.17g,%s,%s,%u,%.17g,%u,%u,%u\n",
                  static_cast<unsigned long long>(frame.step), frame.time, layer, r.count, r.mass,
                  pb, tb, r.pressure_floor_count, frac, r.invalid_sound_count,
                  r.high_pressure_count, r.invalid_eos_count);
    }
  }
  return 0;
}

}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <run-dir>\n", argv[0]);
    return 2;
  }
  try {
    return run_matter(argv[1]);
  } catch (std::exception const &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
