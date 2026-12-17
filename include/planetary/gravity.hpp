#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace planetary {

struct GravityBody {
  double x, y, z, mass, h;
};
struct GravityField {
  double ax, ay, az, phi;
};

inline constexpr double gravitational_constant = 6.674e-11;

void launch_gravity(const GravityBody *bodies, GravityField *fields, int count,
                    cudaStream_t stream = nullptr);

cudaDeviceProp cuda_device();

}
