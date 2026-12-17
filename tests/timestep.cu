#include "planetary/hydro.hpp"
#include "planetary/timestep.hpp"
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

}

int main() {
  constexpr int count = 66001;
  constexpr int block_size = planetary::sph::timestep_block_size;
  constexpr int scratch_count = (count + block_size - 1) / block_size;

  planetary::sph::HydroInput *inputs;
  planetary::sph::HydroParticle *primitives;
  planetary::sph::HydroRate *rates;
  planetary::GravityField *gravity;
  planetary::sph::TimestepResult *scratch;
  planetary::sph::TimestepResult *output;

  check_cuda(cudaMallocManaged(&inputs, sizeof(planetary::sph::HydroInput) * count),
             "alloc inputs");
  check_cuda(cudaMallocManaged(&primitives, sizeof(planetary::sph::HydroParticle) * count),
             "alloc primitives");
  check_cuda(cudaMallocManaged(&rates, sizeof(planetary::sph::HydroRate) * count), "alloc rates");
  check_cuda(cudaMallocManaged(&gravity, sizeof(planetary::GravityField) * count), "alloc gravity");
  check_cuda(cudaMallocManaged(&scratch, sizeof(planetary::sph::TimestepResult) * scratch_count),
             "alloc scratch");
  check_cuda(cudaMallocManaged(&output, sizeof(planetary::sph::TimestepResult)), "alloc output");

  for (int i = 0; i < count; ++i) {
    inputs[i].u = 2.0;
    primitives[i].h = 2.0;
    primitives[i].sound_speed = 0.0;
    rates[i].acceleration = {0.0, 0.0, 0.0};
    rates[i].du = 0.0;
    rates[i].flags = 0u;
    rates[i].max_approaching_mu_abs = 0.0;
    gravity[i] = {0.0, 0.0, 0.0};
  }

  planetary::sph::TimestepOptions options;
  options.cfl = 0.3;
  options.acceleration_factor = 0.25;
  options.heating_factor = 0.1;
  options.u_floor = 1.0;
  options.maximum_dt = 10.0;
  options.minimum_dt = 0.02;

  constexpr double alpha = 1.0;
  constexpr double beta = 2.0;

  {
    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case1");

    if (output->dt != 10.0) {
      throw std::runtime_error("Expected maximum dt=10, got " + std::to_string(output->dt));
    }
    if (output->particle != -1) {
      throw std::runtime_error("Expected particle=-1 for maximum, got " +
                               std::to_string(output->particle));
    }
    if (output->limit != planetary::sph::TimestepLimit::maximum) {
      throw std::runtime_error("Expected maximum limit");
    }
    if (output->flags != 0u) {
      throw std::runtime_error("Expected zero flags, got " + std::to_string(output->flags));
    }
  }

  {
    primitives[3].sound_speed = 4.0;
    rates[3].max_approaching_mu_abs = 1.0;
    primitives[count - 1].sound_speed = 4.0;
    rates[count - 1].max_approaching_mu_abs = 1.0;

    const double expected_dt = 0.6 / (4.0 + 1.2 * (4.0 + 2.0));

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case2");

    if (std::isnan(output->dt)) {
      throw std::runtime_error("NaN dt in CFL test");
    }
    if (std::abs(output->dt - expected_dt) > 1e-12) {
      throw std::runtime_error("Expected CFL dt=" + std::to_string(expected_dt) + ", got " +
                               std::to_string(output->dt));
    }
    if (output->particle != 3) {
      throw std::runtime_error("Expected particle=3 for CFL, got " +
                               std::to_string(output->particle));
    }
    if (output->limit != planetary::sph::TimestepLimit::cfl) {
      throw std::runtime_error("Expected cfl limit");
    }

    primitives[3].sound_speed = 0.0;
    rates[3].max_approaching_mu_abs = 0.0;
    primitives[count - 1].sound_speed = 0.0;
    rates[count - 1].max_approaching_mu_abs = 0.0;
  }

  {
    inputs[count - 1].u = 0.0;
    rates[count - 1].du = 10.0;

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case3");

    if (std::isnan(output->dt)) {
      throw std::runtime_error("NaN dt in heating test");
    }
    if (std::abs(output->dt - 0.01) > 1e-12) {
      throw std::runtime_error("Expected heating dt=0.01, got " + std::to_string(output->dt));
    }
    if (output->particle != count - 1) {
      throw std::runtime_error("Expected particle=" + std::to_string(count - 1) +
                               " for heating, got " + std::to_string(output->particle));
    }
    if (output->limit != planetary::sph::TimestepLimit::heating) {
      throw std::runtime_error("Expected heating limit");
    }
    if ((output->flags & planetary::sph::timestep_energy_floor_flag) == 0u) {
      throw std::runtime_error("Expected energy floor flag, got flags=" +
                               std::to_string(output->flags));
    }
    if ((output->flags & planetary::sph::timestep_minimum_flag) == 0u) {
      throw std::runtime_error("Expected minimum dt flag, got flags=" +
                               std::to_string(output->flags));
    }

    inputs[count - 1].u = 2.0;
    rates[count - 1].du = 0.0;
  }

  {
    gravity[count - 1].ax = 5000.0;
    primitives[count - 1].h = 2.0;

    const double expected_dt = 0.005;

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case5");

    if (std::isnan(output->dt)) {
      throw std::runtime_error("NaN dt in acceleration test");
    }
    if (std::abs(output->dt - expected_dt) > 1e-12) {
      throw std::runtime_error("Expected acceleration dt=" + std::to_string(expected_dt) +
                               ", got " + std::to_string(output->dt));
    }
    if (output->particle != count - 1) {
      throw std::runtime_error("Expected particle=" + std::to_string(count - 1) +
                               " for acceleration, got " + std::to_string(output->particle));
    }
    if (output->limit != planetary::sph::TimestepLimit::acceleration) {
      throw std::runtime_error("Expected acceleration limit");
    }

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case5 repeat");

    if (std::abs(output->dt - expected_dt) > 1e-12) {
      throw std::runtime_error("Repeated acceleration test failed");
    }

    gravity[count - 1].ax = 0.0;
    primitives[count - 1].h = 2.0;
  }

  {

    rates[count - 5].acceleration.x = std::nan("");

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case6");

    if (output->dt != 0.0) {
      throw std::runtime_error("Expected dt=0 for invalid, got " + std::to_string(output->dt));
    }
    if (output->limit != planetary::sph::TimestepLimit::invalid) {
      throw std::runtime_error("Expected invalid limit");
    }

    rates[count - 5].acceleration.x = 0.0;

    rates[10].flags = 2u;

    planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta, options,
                                    scratch, scratch_count, output);

    check_cuda(cudaDeviceSynchronize(), "sync case6 flags");

    if (output->dt != 0.0) {
      throw std::runtime_error("Expected dt=0 for invalid flags, got " +
                               std::to_string(output->dt));
    }
    if (output->particle != 10) {
      throw std::runtime_error("Expected particle=10 for invalid flags, got " +
                               std::to_string(output->particle));
    }
    if (output->limit != planetary::sph::TimestepLimit::invalid) {
      throw std::runtime_error("Expected invalid limit for flags");
    }
    if ((output->flags & 2u) == 0u) {
      throw std::runtime_error("Expected flag 2 to be OR'd into result, got flags=" +
                               std::to_string(output->flags));
    }

    rates[10].flags = 0u;
  }

  {
    bool caught = false;
    planetary::sph::TimestepOptions bad_options = options;
    bad_options.cfl = -1.0;

    try {
      planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta,
                                      bad_options, scratch, scratch_count, output);
      check_cuda(cudaDeviceSynchronize(), "sync case7");
    } catch (const std::invalid_argument &) {
      caught = true;
    }

    if (!caught) {
      throw std::runtime_error("Expected exception for invalid cfl option");
    }
  }

  {
    bool caught = false;

    try {
      planetary::sph::launch_timestep(inputs, primitives, rates, gravity, count, alpha, beta,
                                      options, scratch, scratch_count - 1, output);
      check_cuda(cudaDeviceSynchronize(), "sync case8");
    } catch (const std::invalid_argument &) {
      caught = true;
    }

    if (!caught) {
      throw std::runtime_error("Expected exception for insufficient scratch");
    }
  }

  check_cuda(cudaFree(inputs), "free inputs");
  check_cuda(cudaFree(primitives), "free primitives");
  check_cuda(cudaFree(rates), "free rates");
  check_cuda(cudaFree(gravity), "free gravity");
  check_cuda(cudaFree(scratch), "free scratch");
  check_cuda(cudaFree(output), "free output");

  return 0;
}
