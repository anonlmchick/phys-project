#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <array>
#include <vector>
#include <stdexcept>
#include "planetary/hydro_simulation.hpp"
#include "planetary/timestep.hpp"

using namespace planetary::sph;

namespace {

void expect_true(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

bool is_nan(double x) { return std::isnan(x); }

}

int main() {
  try {

    std::array<DensityInput, 2> pos_init = {
        {{Vec3{0.0, 0.0, 0.0}, 1.0, 0.5}, {Vec3{1.0, 0.0, 0.0}, 1.0, 0.5}}};

    planetary::eos::Tillotson mat{1.0, 1.0, 0.5, 0.4, 0.3, 0.1, 0.1, 0.3, 0.2, 0.1, -0.5};
    std::array<HydroInput, 2> input_init = {
        {{Vec3{0.1, 0.0, 0.0}, 0.4, mat}, {Vec3{-0.1, 0.0, 0.0}, 0.4, mat}}};

    std::array<double, 2> softening = {0.1, 0.1};

    HydroSimulationOptions opts;
    opts.density = DensityOptions{0.75, 0.2, 10.0, 1e-8, 60};
    opts.timestep.maximum_dt = 0.001;
    opts.timestep.minimum_dt = 1e-6;
    opts.timestep.cfl = 0.3;

    {
      HydroSimulation damped(pos_init, input_init, softening, opts);
      bool ok = damped.damp_relaxation_velocity(
          RelaxationOptions{Vec3{0, 0, 0}, Vec3{0, 0, 0}, Vec3{0, 0, 0}, std::log(2.0), 1.0});
      expect_true(ok, "damp_relaxation_velocity should return true");

      auto result = damped.snapshot();
      expect_true(result.time == 0.0, "time should be zero");
      expect_true(result.step == 0, "step should be zero");

      for (size_t i = 0; i < 2; ++i) {
        expect_true(result.position[i].x.x == pos_init[i].x.x, "position x should match");
        expect_true(result.position[i].x.y == pos_init[i].x.y, "position y should match");
        expect_true(result.position[i].x.z == pos_init[i].x.z, "position z should match");

        expect_true(result.input[i].u == input_init[i].u, "u should match");
        expect_true(std::abs(result.input[i].v.x - 0.5 * input_init[i].v.x) < 1e-15,
                    "v.x should be halved");
        expect_true(std::abs(result.input[i].v.y - 0.5 * input_init[i].v.y) < 1e-15,
                    "v.y should be halved");
        expect_true(std::abs(result.input[i].v.z - 0.5 * input_init[i].v.z) < 1e-15,
                    "v.z should be halved");
      }
    }

    HydroSimulation sim(pos_init, input_init, softening, opts, 0.0, 0);

    StepOutcome outcome1 = sim.advance();
    expect_true(outcome1.accepted, "Step 1 not accepted");
    expect_true(outcome1.timestep.dt > 0.0, "Step 1 dt not positive");

    StepOutcome outcome2 = sim.advance();
    expect_true(outcome2.accepted, "Step 2 not accepted");
    expect_true(outcome2.timestep.dt > 0.0, "Step 2 dt not positive");
    expect_true(outcome2.time > outcome1.time, "Time did not advance");

    HydroSnapshot snap = sim.snapshot();
    expect_true(!is_nan(snap.position[0].x.x), "NaN in saved position x.x");
    expect_true(!is_nan(snap.input[0].v.x), "NaN in saved velocity v.x");
    expect_true(!is_nan(snap.input[0].u), "NaN in saved internal energy u");

    HydroSimulation resumed(snap.position, snap.input, softening, opts, snap.time, snap.step);

    resumed.advance();
    sim.advance();
    resumed.advance();
    sim.advance();

    HydroSnapshot snap_resumed = resumed.snapshot();
    HydroSnapshot snap_orig = sim.snapshot();

    expect_true(snap_resumed.step == snap_orig.step, "Step mismatch after resume");
    expect_true(snap_resumed.time == snap_orig.time, "Time mismatch after resume");
    expect_true(snap_resumed.position[0].x.x == snap_orig.position[0].x.x, "Position x.x mismatch");
    expect_true(snap_resumed.input[0].v.x == snap_orig.input[0].v.x, "Velocity v.x mismatch");
    expect_true(snap_resumed.input[0].u == snap_orig.input[0].u, "Internal energy u mismatch");
    expect_true(snap_resumed.position[0].initial_h == snap_orig.position[0].initial_h,
                "initial_h mismatch");

    std::array<DensityInput, 2> pos_rej = {
        {{Vec3{0.0, 0.0, 0.0}, 1.0, 0.5}, {Vec3{1.0, 0.0, 0.0}, 1.0, 0.5}}};
    std::array<HydroInput, 2> input_rej = {
        {{Vec3{0.5, 0.0, 0.0}, 0.4, mat}, {Vec3{-0.5, 0.0, 0.0}, 0.4, mat}}};

    HydroSimulationOptions opts_rej;
    opts_rej.density = DensityOptions{0.75, 0.2, 10.0, 1e-8, 60};
    opts_rej.timestep.minimum_dt = 0.05;
    opts_rej.timestep.maximum_dt = 0.1;
    opts_rej.timestep.cfl = 1e-3;

    HydroSimulation sim_rej(pos_rej, input_rej, softening, opts_rej, 0.0, 0);
    StepOutcome outcome_rej = sim_rej.advance();
    expect_true(!outcome_rej.accepted, "Rejection step accepted");
    expect_true(outcome_rej.timestep.flags & timestep_minimum_flag,
                "Missing minimum timestep flag");
    expect_true(outcome_rej.time == 0.0, "Time changed on rejection");
    expect_true(outcome_rej.step == 0, "Step changed on rejection");

    std::array<DensityInput, 2> pos_neg = {
        {{Vec3{0.0, 0.0, 0.0}, 1.0, 0.5}, {Vec3{1.0, 0.0, 0.0}, 1.0, 0.5}}};
    std::array<HydroInput, 2> input_neg = {
        {{Vec3{0.0, 0.0, 0.0}, -0.1, mat}, {Vec3{0.0, 0.0, 0.0}, 0.4, mat}}};

    HydroSimulation sim_neg(pos_neg, input_neg, {}, opts);
    StepOutcome bad = sim_neg.advance();
    expect_true(!bad.accepted && (bad.timestep.flags & 2u),
                "Negative u should reject with EOS flag");
    HydroSnapshot neg_snap = sim_neg.snapshot();
    expect_true(bad.step == 0, "bad.step == 0");
    expect_true(bad.time == 0.0, "bad.time == 0.0");
    expect_true(neg_snap.input[0].u == -0.1, "neg_snap.input[0].u == -0.1");
    expect_true(neg_snap.position[0].x.x == pos_neg[0].x.x,
                "neg_snap.position[0].x.x == pos_neg[0].x.x");

    printf("All GPU hydro simulation tests passed\n");
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "Test failure: %s\n", e.what());
    return 1;
  }
}
