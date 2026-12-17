#include "planetary/impact_seed.hpp"
#include "planetary/hydro_simulation.hpp"
#include "planetary/materials.hpp"
#include "planetary/gravity.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace planetary;
using namespace planetary::impact;
using namespace planetary::sph;

namespace {

std::size_t parse_count(const char *arg) {
  std::string_view sv(arg);
  std::size_t count = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), count);
  if (ec != std::errc() || ptr != sv.data() + sv.size() || count == 0 || count % 2 != 0) {
    throw std::runtime_error("Invalid particle count: must be positive even integer");
  }
  return count;
}

}

struct PreflightOptions {
  bool diagnose = false;
  bool vacuum_acoustic_floor = false;
};

template <typename T> struct ManagedArray {
  T *ptr = nullptr;
  ManagedArray(std::size_t n) { check_cuda(cudaMallocManaged(&ptr, n * sizeof(T))); }
  ManagedArray(const ManagedArray &) = delete;
  ManagedArray &operator=(const ManagedArray &) = delete;
  ~ManagedArray() {
    if (ptr)
      cudaFree(ptr);
  }
  T *get() { return ptr; }
  const T *get() const { return ptr; }

  static void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(err));
    }
  }
};

int diagnose_initial(const ImpactSeed &seed, const std::vector<DensityInput> &positions,
                     const std::vector<HydroInput> &inputs, DensityOptions options,
                     bool count_acoustic_floor) {
  const int n = static_cast<int>(positions.size());
  if (n <= 0)
    return 0;

  ManagedArray<DensityInput> pos(n);
  ManagedArray<HydroInput> in(n);
  ManagedArray<DensityResult> density(n);
  ManagedArray<HydroParticle> primitive(n);
  ManagedArray<std::uint32_t> flags(n);
  ManagedArray<HydroRate> rates(n);

  std::copy(positions.begin(), positions.end(), pos.get());
  std::copy(inputs.begin(), inputs.end(), in.get());

  launch_hydro(pos.get(), in.get(), density.get(), HydroScratch{primitive.get(), flags.get()},
               rates.get(), n, options, 1.0, 2.0);
  ManagedArray<DensityInput>::check_cuda(cudaDeviceSynchronize());

  std::array<int, 9> layer_total{};
  std::array<int, 9> bad_density{};
  std::array<int, 9> eos_fatal{};
  std::array<int, 9> floor_hit{};
  std::array<int, 9> bad_rate{};
  std::array<int, 9> acoustic_floor_hit{};
  int first_fatal = -1;

  for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
    const auto &particle = seed.particles[i];
    const int layer = particle.layer;
    if (layer < 0 || layer >= 9)
      continue;
    ++layer_total[layer];
    const std::uint32_t rf = rates.get()[i].flags;
    if (rf & 1u)
      ++bad_density[layer];
    if (rf & 2)
      ++eos_fatal[layer];
    if (rf & 4)
      ++floor_hit[layer];
    if (rf & 8)
      ++bad_rate[layer];
    if (count_acoustic_floor && (rf & 4)) {
      const auto &mat = inputs[i].material;
      const double rho = density.get()[i].rho;
      if (rho > 0.0) {
        const double u = inputs[i].u;
        const auto evaluated = planetary::eos::evaluate(mat, rho, u);
        if (evaluated.flags & 0x8)
          ++acoustic_floor_hit[layer];
      }
    }
    if (first_fatal < 0 && (rf & ~4u) != 0) {
      first_fatal = static_cast<int>(i);
    }
  }

  for (int l = 0; l < 9; ++l) {
    if (layer_total[l] == 0)
      continue;
    std::cout << "Layer " << l << ": total=" << layer_total[l] << " bad_density=" << bad_density[l]
              << " eos_fatal=" << eos_fatal[l] << " floor=" << floor_hit[l]
              << " bad_rate=" << bad_rate[l] << "\n";
    if (count_acoustic_floor) {
      std::cout << "Layer " << l << ": acoustic_floor=" << acoustic_floor_hit[l] << "\n";
    }
  }

  if (first_fatal >= 0) {
    const std::size_t i = static_cast<std::size_t>(first_fatal);
    const auto &particle = seed.particles[i];
    const auto &mat = inputs[i].material;
    const double rho = density.get()[i].rho;
    const double u = inputs[i].u;
    const auto raw = planetary::eos::evaluate_raw(mat, rho, u);
    const double cs2 = raw.dPdrho + raw.P / (rho * rho) * raw.dPdu;
    std::cerr << "First fatal: id=" << particle.id << " body=" << particle.body
              << " layer=" << particle.layer << " rho=" << rho
              << " rho_ref=" << particle.density_reference << " h=" << density.get()[i].h
              << " u=" << u << " P_raw=" << raw.P << " cs2_raw=" << cs2
              << " flags=" << rates.get()[i].flags << " density_flags=" << density.get()[i].flags
              << "\n";
  }

  return first_fatal >= 0 ? 3 : 0;
}

int main(int argc, char **argv) {
  try {
    PreflightOptions preflight_opts;
    if (argc < 2 || argc > 4) {
      std::cerr << "Usage: planetary_impact_preflight <particle_count> [--diagnose] "
                   "[--vacuum-acoustic-floor]\n";
      return 1;
    }

    for (int i = 2; i < argc; ++i) {
      std::string_view arg(argv[i]);
      if (arg == "--diagnose" && !preflight_opts.diagnose) {
        preflight_opts.diagnose = true;
      } else if (arg == "--vacuum-acoustic-floor" && !preflight_opts.vacuum_acoustic_floor) {
        preflight_opts.vacuum_acoustic_floor = true;
      } else {
        std::cerr << "Usage: planetary_impact_preflight <particle_count> [--diagnose] "
                     "[--vacuum-acoustic-floor]\n";
        return 1;
      }
    }

    std::size_t count = parse_count(argv[1]);
    constexpr std::uint64_t seed = 42;

    ImpactSeed impact_seed = generate_impact_seed(count, seed);

    std::vector<DensityInput> positions;
    std::vector<HydroInput> inputs;
    std::vector<double> softening;
    positions.reserve(count);
    inputs.reserve(count);
    softening.reserve(count);

    double min_h = std::numeric_limits<double>::max();
    double max_h = 0.0;

    for (const auto &particle : impact_seed.particles) {
      DensityInput pos;
      pos.x = Vec3{particle.position[0], particle.position[1], particle.position[2]};
      pos.mass = particle.mass;
      pos.initial_h = particle.h;
      positions.push_back(pos);

      HydroInput input;
      input.v = Vec3{particle.velocity[0], particle.velocity[1], particle.velocity[2]};
      input.u = particle.internal_energy;

      const auto *material = find_material(particle.material);
      if (!material) {
        throw std::runtime_error("Invalid material ID in particle seed");
      }
      input.material = material->eos;
      if (preflight_opts.vacuum_acoustic_floor) {
        input.material.vacuum_sound_speed = 1.0;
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
    options.density.relative_tolerance = 1e-3;
    options.density.max_iterations = 60;
    options.timestep.maximum_dt = 0.01;
    options.timestep.minimum_dt = 1e-9;

    std::cout << std::setprecision(17);
    std::cout << "vacuum_sound_speed_m_s=" << (preflight_opts.vacuum_acoustic_floor ? "1" : "0")
              << "\n";

    if (preflight_opts.diagnose) {
      std::cout << "GPU: " << cuda_device().name << "\n";
      std::cout << "n=" << count << "\n";
      return diagnose_initial(impact_seed, positions, inputs, options.density,
                              preflight_opts.vacuum_acoustic_floor);
    }

    std::size_t free_before = 0, total_before = 0;
    if (cudaMemGetInfo(&free_before, &total_before) != cudaSuccess) {
      throw std::runtime_error("Failed to query CUDA memory before allocation");
    }

    HydroSimulation simulation(positions, inputs, softening, options, 0.0, 0);

    std::size_t free_after = 0, total_after = 0;
    if (cudaMemGetInfo(&free_after, &total_after) != cudaSuccess) {
      throw std::runtime_error("Failed to query CUDA memory after allocation");
    }

    std::int64_t vram_delta =
        static_cast<std::int64_t>(free_before) - static_cast<std::int64_t>(free_after);

    cudaDeviceProp prop = cuda_device();
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "VRAM delta (approx): " << (vram_delta / 1024.0 / 1024.0) << " MB\n";
    std::cout << "VRAM delta (bytes): " << vram_delta << "\n";

    auto start_advance = std::chrono::steady_clock::now();
    StepOutcome outcome = simulation.advance();
    auto end_advance = std::chrono::steady_clock::now();

    double wall_ms = std::chrono::duration<double, std::milli>(end_advance - start_advance).count();

    std::cout << std::setprecision(17);
    std::cout << "n=" << count << "\n";
    std::cout << "seed=" << seed << "\n";
    std::cout << "time_wall_ms=" << wall_ms << "\n";
    std::cout << "stage_flags=" << outcome.stage_flags << "\n";
    std::cout << "timestep_flags=" << outcome.timestep.flags << "\n";
    std::cout << "dt=" << outcome.timestep.dt << "\n";
    std::cout << "timestep_limit: reason=";

    switch (outcome.timestep.limit) {
    case TimestepLimit::cfl:
      std::cout << "cfl";
      break;
    case TimestepLimit::acceleration:
      std::cout << "acceleration";
      break;
    case TimestepLimit::heating:
      std::cout << "heating";
      break;
    case TimestepLimit::maximum:
      std::cout << "maximum";
      break;
    case TimestepLimit::invalid:
      std::cout << "invalid";
      break;
    }

    if (outcome.timestep.particle >= 0 &&
        static_cast<std::size_t>(outcome.timestep.particle) < impact_seed.particles.size()) {
      const auto &p = impact_seed.particles[outcome.timestep.particle];
      std::cout << ", particle=" << outcome.timestep.particle;
      std::cout << ", seed_id=" << p.id;
      std::cout << ", layer=" << p.layer;
      std::cout << ", body=" << p.body;
      std::cout << ", h0=" << p.h;
      std::cout << ", rho0=" << p.density_reference;
    } else {
      std::cout << ", particle=invalid";
    }
    std::cout << "\n";

    std::cout << "accepted=" << (outcome.accepted ? "true" : "false") << "\n";
    std::cout << "step=" << outcome.step << "\n";
    std::cout << "time=" << outcome.time << "\n";

    if (!outcome.accepted) {
      return 3;
    }

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
