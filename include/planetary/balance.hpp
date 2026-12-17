#pragma once

#include <cstdint>
#include <planetary/hydro.hpp>
#include <planetary/gravity.hpp>

namespace planetary {
namespace sph {

constexpr int balance_block_size = 256;

struct BalanceResult {
  double mass;
  double momentum[3];
  double angular_momentum[3];
  double kinetic;
  double internal;
  double gravitational;
  std::uint32_t invalid_count;
};

void launch_balance(const DensityInput *positions, const HydroInput *inputs,
                    const GravityField *gravity, int count, BalanceResult *scratch,
                    int scratch_count, BalanceResult *result, cudaStream_t stream = nullptr);

}
}
