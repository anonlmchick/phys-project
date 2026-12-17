#include "planetary/sph_pair.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace planetary::sph;

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err = call;                                                                        \
    if (err != cudaSuccess) {                                                                      \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));      \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

__global__ void pair_kernel(const HydroParticle *i, const HydroParticle *j, double alpha,
                            double beta, HydroPair *out) {
  *out = pressure_viscosity_pair(*i, *j, alpha, beta);
}

__global__ void energy_balance_kernel(const HydroParticle *i, const HydroParticle *j, double alpha,
                                      double beta, double *transfer) {
  HydroPair p = pressure_viscosity_pair(*i, *j, alpha, beta);
  transfer[0] = i->mass * i->v.dot(p.acceleration_i) + j->mass * j->v.dot(p.acceleration_j) +
                i->mass * p.du_i + j->mass * p.du_j;
}

bool approx(double a, double b, double tol = 1e-10) {
  return std::abs(a - b) <= tol * std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

int main() {

  {
    HydroParticle i = {{0.2, 0.3, 0}, {0.1, 0, 0}, 1.0, 1.0, 1.0, 2.0, 1.0, 0.5, 0.2};
    HydroParticle j = {{1.2, 0.3, 0}, {-0.1, 0, 0}, 1.5, 0.8, 0.9, 1.5, 1.0, 0.4, 0.1};
    HydroPair p = pressure_viscosity_pair(i, j, 0.0, 0.0);

    double fx = i.mass * p.acceleration_i.x + j.mass * p.acceleration_j.x;
    double fy = i.mass * p.acceleration_i.y + j.mass * p.acceleration_j.y;
    double fz = i.mass * p.acceleration_i.z + j.mass * p.acceleration_j.z;
    if (!approx(fx, 0.0) || !approx(fy, 0.0) || !approx(fz, 0.0)) {
      fprintf(stderr, "FAIL: test1 net force\n");
      return 1;
    }
    if (!(fabs(p.acceleration_i.x) > 0.0)) {
      fprintf(stderr, "FAIL: test1 acceleration_i.x is zero\n");
      return 1;
    }

    double torque = i.mass * (i.x.x * p.acceleration_i.y - i.x.y * p.acceleration_i.x) +
                    j.mass * (j.x.x * p.acceleration_j.y - j.x.y * p.acceleration_j.x);
    if (!approx(torque, 0.0)) {
      fprintf(stderr, "FAIL: test1 torque\n");
      return 1;
    }
  }

  {
    HydroParticle i = {{0, 0, 0}, {0.2, 0, 0}, 1.0, 1.0, 1.0, 0.0, 1.0, -0.3, 0.05};
    HydroParticle j = {{0.5, 0, 0}, {-0.2, 0, 0}, 1.0, 1.0, 1.0, 0.0, 1.0, -0.3, 0.05};
    HydroPair p = pressure_viscosity_pair(i, j, 1.0, 2.0);
    if (!(p.du_i + p.du_j > 0.0)) {
      fprintf(stderr, "FAIL: test2 approach heating\n");
      return 1;
    }
  }

  {
    HydroParticle i = {{0, 0, 0}, {-0.2, 0, 0}, 1.0, 1.0, 1.0, 0.0, 1.0, 0.3, 0.05};
    HydroParticle j = {{0.5, 0, 0}, {0.2, 0, 0}, 1.0, 1.0, 1.0, 0.0, 1.0, 0.3, 0.05};
    HydroPair p = pressure_viscosity_pair(i, j, 1.0, 2.0);
    if (!approx(p.du_i, 0.0) || !approx(p.du_j, 0.0)) {
      fprintf(stderr, "FAIL: test3 separation heating\n");
      return 1;
    }
  }

  {
    HydroParticle i = {{0, 0, 0}, {0.3, 0.5, 0}, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0};
    HydroParticle j = {{0.5, 0, 0}, {-0.3, -0.5, 0}, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0};
    HydroPair p = pressure_viscosity_pair(i, j, 1.0, 2.0);

    double A = i.pressure / (i.rho * i.rho) + j.pressure / (j.rho * j.rho);
    Vec3 rij = i.x - j.x;
    Vec3 grad = symmetric_gradient(rij, i.h, j.h);
    double expected_du = 0.5 * j.mass * A * ((i.v - j.v).dot(grad));
    if (!approx(p.du_i, expected_du) ||
        !approx(p.du_j, 0.5 * i.mass * A * ((i.v - j.v).dot(grad)))) {
      fprintf(stderr, "FAIL: test4 Balsara shear\n");
      return 1;
    }
  }

  {
    HydroParticle i = {{0, 0, 0}, {0, 0, 0}, 1.0, 1.0, 0.5, 1.0, 1.0, 0.1, 0.1};
    HydroParticle j = {{1.5, 0, 0}, {0, 0, 0}, 2.0, 0.5, 1.5, 0.8, 1.2, 0.05, 0.05};
    HydroPair p = pressure_viscosity_pair(i, j, 0.0, 0.0);

    if (p.acceleration_i.norm2() == 0.0 || p.acceleration_j.norm2() == 0.0) {
      fprintf(stderr, "FAIL: test5 unequal h\n");
      return 1;
    }
  }

  {
    HydroParticle i = {{0, 0, 0}, {0.3, -0.1, 0.2}, 1.2, 1.0, 0.8, 2.0, 1.0, -0.2, 0.3};
    HydroParticle j = {{0.7, 0.2, 0.1}, {-0.2, 0.4, -0.1}, 0.9, 1.1, 1.0, 1.5, 1.0, 0.15, 0.25};
    HydroPair p = pressure_viscosity_pair(i, j, 0.5, 1.5);
    double transfer = i.mass * i.v.dot(p.acceleration_i) + j.mass * j.v.dot(p.acceleration_j) +
                      i.mass * p.du_i + j.mass * p.du_j;
    double max_term = std::max({std::abs(i.mass * i.v.dot(p.acceleration_i)),
                                std::abs(j.mass * j.v.dot(p.acceleration_j)),
                                std::abs(i.mass * p.du_i), std::abs(j.mass * p.du_j)});
    bool nan_transfer = std::isnan(transfer);
    if (nan_transfer || !(std::abs(transfer) <= 1e-12 * max_term) || !(max_term > 0.0)) {
      fprintf(stderr, "FAIL: test6 energy balance, transfer=%e, max=%e\n", transfer, max_term);
      return 1;
    }
  }

  HydroParticle h_i, h_j;
  HydroPair h_out;
  double h_transfer;
  HydroParticle *d_i;
  HydroParticle *d_j;
  HydroPair *d_out;
  double *d_transfer;
  CUDA_CHECK(cudaMalloc(&d_i, sizeof(HydroParticle)));
  CUDA_CHECK(cudaMalloc(&d_j, sizeof(HydroParticle)));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(HydroPair)));
  CUDA_CHECK(cudaMalloc(&d_transfer, sizeof(double)));

  h_i = {{0.1, 0.2, 0.3}, {0.5, -0.2, 0.1}, 1.0, 1.0, 0.9, 2.5, 1.0, -0.4, 0.15};
  h_j = {{1.2, -0.3, 0.5}, {-0.4, 0.3, -0.2}, 0.8, 1.2, 1.1, 1.8, 1.0, -0.25, 0.2};
  CUDA_CHECK(cudaMemcpy(d_i, &h_i, sizeof(HydroParticle), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_j, &h_j, sizeof(HydroParticle), cudaMemcpyHostToDevice));
  pair_kernel<<<1, 1>>>(d_i, d_j, 0.0, 0.0, d_out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(HydroPair), cudaMemcpyDeviceToHost));
  HydroPair cpu_out = pressure_viscosity_pair(h_i, h_j, 0.0, 0.0);
  if (!approx(h_out.acceleration_i.x, cpu_out.acceleration_i.x) ||
      !approx(h_out.acceleration_j.y, cpu_out.acceleration_j.y) ||
      !approx(h_out.du_i, cpu_out.du_i)) {
    fprintf(stderr, "FAIL: GPU test1 mismatch\n");
    return 1;
  }

  energy_balance_kernel<<<1, 1>>>(d_i, d_j, 0.3, 1.2, d_transfer);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(&h_transfer, d_transfer, sizeof(double), cudaMemcpyDeviceToHost));
  cpu_out = pressure_viscosity_pair(h_i, h_j, 0.3, 1.2);
  double cpu_transfer = h_i.mass * h_i.v.dot(cpu_out.acceleration_i) +
                        h_j.mass * h_j.v.dot(cpu_out.acceleration_j) + h_i.mass * cpu_out.du_i +
                        h_j.mass * cpu_out.du_j;
  if (!approx(h_transfer, cpu_transfer, 1e-8) || !approx(h_transfer, 0.0, 1e-8)) {
    fprintf(stderr, "FAIL: GPU test2 energy, gpu=%e cpu=%e\n", h_transfer, cpu_transfer);
    return 1;
  }

  CUDA_CHECK(cudaFree(d_i));
  CUDA_CHECK(cudaFree(d_j));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_transfer));

  printf("All sph_pair tests passed\n");
  return 0;
}
