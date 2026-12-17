#include "planetary/hydro.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>

using namespace planetary::sph;

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    cudaError_t err = call;                                                                        \
    if (err != cudaSuccess) {                                                                      \
      printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));            \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

int main() {
  const int N = 2;
  const double alpha = 1.0;
  const double beta = 2.0;

  DensityInput *din = nullptr;
  HydroInput *hin = nullptr;
  DensityResult *dout = nullptr;
  HydroParticle *primitive = nullptr;
  uint32_t *flags = nullptr;
  HydroRate *rates = nullptr;

  CUDA_CHECK(cudaMallocManaged(&din, N * sizeof(DensityInput)));
  CUDA_CHECK(cudaMallocManaged(&hin, N * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&dout, N * sizeof(DensityResult)));
  CUDA_CHECK(cudaMallocManaged(&primitive, N * sizeof(HydroParticle)));
  CUDA_CHECK(cudaMallocManaged(&flags, N * sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocManaged(&rates, N * sizeof(HydroRate)));

  din[0] = DensityInput{Vec3{0, 0, 0}, 1.0f, 1.0f};
  din[1] = DensityInput{Vec3{1, 0, 0}, 1.0f, 1.0f};

  planetary::eos::Tillotson material{1.0f, 1.0f, 0.5f, 0.4f, 0.3f, 0.1f,
                                     0.1f, 0.3f, 0.2f, 0.1f, -0.5f};

  hin[0] = HydroInput{Vec3{0.1f, 0, 0}, 0.4, material};
  hin[1] = HydroInput{Vec3{-0.1f, 0, 0}, 0.4, material};

  DensityOptions options{0.75f, 0.2f, 10.0f, 1e-8f, 60};

  CUDA_CHECK(cudaDeviceSynchronize());

  launch_hydro(din, hin, dout, HydroScratch{primitive, flags}, rates, N, options, alpha, beta);
  CUDA_CHECK(cudaDeviceSynchronize());

  bool failed = false;

  for (int i = 0; i < N; i++) {
    if (flags[i] != 0) {
      printf("FAIL: flags[%d] = %u, expected 0\n", i, flags[i]);
      failed = true;
    }
    if (rates[i].flags != 0) {
      printf("FAIL: rates[%d].flags = %u, expected 0\n", i, rates[i].flags);
      failed = true;
    }
  }

  for (int i = 0; i < N; i++) {
    if (dout[i].flags != 0) {
      printf("FAIL: dout[%d].flags = %u, expected 0\n", i, dout[i].flags);
      failed = true;
    }
  }

  for (int i = 0; i < N; i++) {
    if (primitive[i].div_v >= 0.0f) {
      printf("FAIL: primitive[%d].div_v = %f, expected < 0\n", i, primitive[i].div_v);
      failed = true;
    }
  }

  for (int i = 0; i < N; i++) {
    if (primitive[i].pressure <= 0.0f) {
      printf("FAIL: primitive[%d].pressure = %f, expected > 0\n", i, primitive[i].pressure);
      failed = true;
    }
    if (rates[i].du <= 0.0) {
      printf("FAIL: rates[%d].du = %f, expected > 0\n", i, rates[i].du);
      failed = true;
    }
  }

  if (rates[0].acceleration.x >= 0.0f) {
    printf("FAIL: rates[0].acceleration.x = %f, expected < 0\n", rates[0].acceleration.x);
    failed = true;
  }
  if (rates[1].acceleration.x <= 0.0f) {
    printf("FAIL: rates[1].acceleration.x = %f, expected > 0\n", rates[1].acceleration.x);
    failed = true;
  }

  Vec3 sum_acc = rates[0].acceleration + rates[1].acceleration;
  if (std::fabs(sum_acc.x) > 1e-6f || std::fabs(sum_acc.y) > 1e-6f ||
      std::fabs(sum_acc.z) > 1e-6f) {
    printf("FAIL: summed accelerations not zero: (%f, %f, %f)\n", sum_acc.x, sum_acc.y, sum_acc.z);
    failed = true;
  }

  double sum_energy = rates[0].du + rates[1].du + hin[0].v.dot(rates[0].acceleration) +
                      hin[1].v.dot(rates[1].acceleration);
  if (std::fabs(sum_energy) > 1e-6) {
    printf("FAIL: summed work + heating not zero: %f\n", sum_energy);
    failed = true;
  }

  Vec3 r01 = primitive[0].x - primitive[1].x;
  Vec3 v01 = primitive[0].v - primitive[1].v;
  double r2 = r01.norm2();
  double hbar = 0.5 * (primitive[0].h + primitive[1].h);
  double vdotr = v01.dot(r01);

  if (vdotr < 0.0) {
    double expected_mu_abs = -hbar * vdotr / (r2 + 0.01 * hbar * hbar);
    for (int i = 0; i < N; i++) {
      if (std::fabs(rates[i].max_approaching_mu_abs - expected_mu_abs) > 1e-6) {
        printf("FAIL: rates[%d].max_approaching_mu_abs = %f, expected %f\n", i,
               rates[i].max_approaching_mu_abs, expected_mu_abs);
        failed = true;
      }
    }
  } else {
    for (int i = 0; i < N; i++) {
      if (rates[i].max_approaching_mu_abs != 0.0) {
        printf("FAIL: rates[%d].max_approaching_mu_abs = %f, expected 0 (not approaching)\n", i,
               rates[i].max_approaching_mu_abs);
        failed = true;
      }
    }
  }

  hin[0] = HydroInput{Vec3{-0.1f, 0, 0}, 0.4, material};
  hin[1] = HydroInput{Vec3{0.1f, 0, 0}, 0.4, material};

  flags[0] = 0;
  flags[1] = 0;
  rates[0].flags = 0;
  rates[1].flags = 0;
  rates[0].max_approaching_mu_abs = -1.0;
  rates[1].max_approaching_mu_abs = -1.0;

  CUDA_CHECK(cudaDeviceSynchronize());

  launch_hydro(din, hin, dout, HydroScratch{primitive, flags}, rates, N, options, alpha, beta);
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int i = 0; i < N; i++) {
    if (rates[i].max_approaching_mu_abs != 0.0) {
      printf("FAIL: receding rates[%d].max_approaching_mu_abs = %f, expected 0\n", i,
             rates[i].max_approaching_mu_abs);
      failed = true;
    }
  }

  hin[0].u = -1.0;

  flags[0] = 0;
  flags[1] = 0;
  rates[0].flags = 0;
  rates[1].flags = 0;

  CUDA_CHECK(cudaDeviceSynchronize());

  launch_hydro(din, hin, dout, HydroScratch{primitive, flags}, rates, N, options, alpha, beta);
  CUDA_CHECK(cudaDeviceSynchronize());

  if (flags[0] != 2) {
    printf("FAIL: expected fatal EOS flag on particle 0, got %u\n", flags[0]);
    failed = true;
  }

  CUDA_CHECK(cudaFree(din));
  CUDA_CHECK(cudaFree(hin));
  CUDA_CHECK(cudaFree(dout));
  CUDA_CHECK(cudaFree(primitive));
  CUDA_CHECK(cudaFree(flags));
  CUDA_CHECK(cudaFree(rates));

  if (failed) {
    printf("Some checks FAILED\n");
    return 1;
  }

  printf("All checks passed\n");
  return 0;
}
