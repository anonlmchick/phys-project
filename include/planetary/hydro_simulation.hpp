#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "planetary/relaxation.hpp"
#include "planetary/hydro_step.hpp"
#include "planetary/timestep.hpp"

namespace planetary::sph {

struct HydroSimulationOptions {
  DensityOptions density;
  TimestepOptions timestep;
  double alpha = 1.0;
  double beta = 2.0;
  std::optional<GravityTreeOptions> gravity_tree;
  std::uint32_t maximum_step_retries = 0;
  double pair_omega = 0.;
  int body_split = 0;
  std::span<const DensityInput> pair_reference{};
};

struct StepOutcome {
  bool accepted;
  TimestepResult timestep;
  std::uint32_t stage_flags;
  std::uint64_t step;
  double time;
  std::uint32_t retries = 0;
  std::uint32_t rejected_stage_flags = 0;
};

struct CandidateDiagnostic {
  DensityInput position;
  HydroInput input;
  DensityResult density;
  std::uint32_t hydro_flags;
};

struct HydroSnapshot {
  std::vector<DensityInput> position;
  std::vector<HydroInput> input;
  std::uint64_t step;
  double time;
};

class HydroSimulation {
public:
  HydroSimulation(std::span<const DensityInput> position, std::span<const HydroInput> input,
                  std::span<const double> softening, HydroSimulationOptions options,
                  double initial_time = 0.0, std::uint64_t initial_step = 0);

  ~HydroSimulation();

  HydroSimulation(const HydroSimulation &) = delete;
  HydroSimulation &operator=(const HydroSimulation &) = delete;

  StepOutcome advance();

  bool damp_relaxation_velocity(RelaxationOptions options);

  HydroSnapshot snapshot() const;

  struct PairPeaks {
    double acceleration, potential, strain;
  };
  PairPeaks pair_peaks() const;

  std::vector<CandidateDiagnostic> candidate_diagnostic() const;

private:
  class Impl;
  std::unique_ptr<Impl> p_;
};

}
