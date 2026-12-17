#pragma once
#include <cstdint>
#include "planetary/hydro.hpp"
#include "planetary/gravity.hpp"

namespace planetary {
namespace sph {

enum class TimestepLimit { cfl, acceleration, heating, maximum, invalid };

constexpr uint32_t timestep_energy_floor_flag = 16u;
constexpr uint32_t timestep_minimum_flag = 32u;
constexpr int timestep_block_size = 256;

struct TimestepOptions {
  double cfl = 0.3;
  double acceleration_factor = 0.25;
  double heating_factor = 0.1;
  double u_floor = 1.0;
  double maximum_dt = 1.0;
  double minimum_dt = 0.0;
};

struct TimestepResult {
  double dt;
  int particle;
  TimestepLimit limit;
  std::uint32_t flags;
};

void launch_timestep(const HydroInput *inputs, const HydroParticle *primitives,
                     const HydroRate *rates, const GravityField *gravity, int count, double alpha,
                     double beta, TimestepOptions options, TimestepResult *scratch,
                     int scratch_count, TimestepResult *output, cudaStream_t stream = nullptr);

}
}
