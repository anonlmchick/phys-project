#pragma once
#include <cuda_runtime_api.h>
#include "planetary/sph_kernel.hpp"

namespace planetary::sph {

void launch_fof(const Vec3 *positions, int *labels, int count, double length,
                cudaStream_t stream = nullptr);
}
