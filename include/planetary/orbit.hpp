#pragma once

#include "planetary/gravity.hpp"
#include <cuda_runtime.h>

namespace planetary {

struct Velocity {
  double x, y, z;
};

void launch_kdk_step(GravityBody *bodies, Velocity *velocity, GravityField *field, int count,
                     double dt, cudaStream_t stream = nullptr);

}
