#pragma once
#include "planetary/sph_kernel.hpp"

namespace planetary {
namespace sph {

struct HydroParticle {
  Vec3 x, v;
  double mass, rho, h, pressure, sound_speed, div_v, curl_v_norm;
};

struct HydroPair {
  Vec3 acceleration_i, acceleration_j;
  double du_i, du_j;
  double approaching_mu_abs;
};

__host__ __device__ inline double balsara_factor(const HydroParticle &p) {
  double denom = std::abs(p.div_v) + p.curl_v_norm + 1e-4 * p.sound_speed / p.h;
  if (denom == 0.0)
    return 0.0;
  return std::abs(p.div_v) / denom;
}

__host__ __device__ inline HydroPair
pressure_viscosity_pair(const HydroParticle &i, const HydroParticle &j, double alpha, double beta) {
  Vec3 rij = i.x - j.x;
  Vec3 vij = i.v - j.v;
  double r2 = rij.norm2();
  double r = std::sqrt(r2);
  double hbar = 0.5 * (i.h + j.h);
  double rho_bar = 0.5 * (i.rho + j.rho);
  double c_bar = 0.5 * (i.sound_speed + j.sound_speed);

  double Pi = 0.0;
  double vdotr = vij.dot(rij);
  double approaching_mu_abs = 0.0;
  if (vdotr < 0.0) {
    double mu = hbar * vdotr / (r2 + 0.01 * hbar * hbar);
    approaching_mu_abs = -mu;
    double f_i = balsara_factor(i);
    double f_j = balsara_factor(j);
    double f_mean = 0.5 * (f_i + f_j);
    Pi = (-alpha * c_bar * mu + beta * mu * mu) / rho_bar * f_mean;
  }

  double A = i.pressure / (i.rho * i.rho) + j.pressure / (j.rho * j.rho) + Pi;
  if (A == 0.0 || r == 0.0)
    return {Vec3{0, 0, 0}, Vec3{0, 0, 0}, 0.0, 0.0, approaching_mu_abs};

  Vec3 grad = symmetric_gradient(rij, i.h, j.h);
  if (grad.norm2() == 0.0)
    return {Vec3{0, 0, 0}, Vec3{0, 0, 0}, 0.0, 0.0, approaching_mu_abs};

  HydroPair result;
  result.acceleration_i = grad * (-j.mass * A);
  result.acceleration_j = grad * (i.mass * A);
  double vg = vij.dot(grad);
  result.du_i = 0.5 * j.mass * A * vg;
  result.du_j = 0.5 * i.mass * A * vg;
  result.approaching_mu_abs = approaching_mu_abs;
  return result;
}

}
}
