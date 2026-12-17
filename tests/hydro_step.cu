#include "planetary/hydro_step.hpp"
#include "planetary/hydro.hpp"
#include "planetary/density.hpp"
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
  const double alpha = 1.0, beta = 2.0, dt = 0.001;

  DensityInput *base_pos = nullptr;
  HydroInput *base_input = nullptr;
  DensityInput *cand_pos = nullptr;
  HydroInput *cand_input = nullptr;
  DensityResult *dout = nullptr;
  HydroParticle *primitive = nullptr;
  uint32_t *flags = nullptr;
  HydroRate *rates = nullptr;
  uint32_t *status = nullptr;

  CUDA_CHECK(cudaMallocManaged(&base_pos, N * sizeof(DensityInput)));
  CUDA_CHECK(cudaMallocManaged(&base_input, N * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&cand_pos, N * sizeof(DensityInput)));
  CUDA_CHECK(cudaMallocManaged(&cand_input, N * sizeof(HydroInput)));
  CUDA_CHECK(cudaMallocManaged(&dout, N * sizeof(DensityResult)));
  CUDA_CHECK(cudaMallocManaged(&primitive, N * sizeof(HydroParticle)));
  CUDA_CHECK(cudaMallocManaged(&flags, N * sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocManaged(&rates, N * sizeof(HydroRate)));
  CUDA_CHECK(cudaMallocManaged(&status, sizeof(uint32_t)));

  base_pos[0] = DensityInput{Vec3{0, 0, 0}, 1.0, 1.0};
  base_pos[1] = DensityInput{Vec3{1, 0, 0}, 1.0, 1.0};
  planetary::eos::Tillotson material{1.0, 1.0, 0.5, 0.4, 0.3, 0.1, 0.1, 0.3, 0.2, 0.1, -0.5};
  base_input[0] = HydroInput{Vec3{0.1, 0, 0}, 0.4, material};
  base_input[1] = HydroInput{Vec3{-0.1, 0, 0}, 0.4, material};
  cand_pos[0] = base_pos[0];
  cand_pos[1] = base_pos[1];
  cand_input[0] = base_input[0];
  cand_input[1] = base_input[1];

  double orig_u0 = cand_input[0].u, orig_vx0 = cand_input[0].v.x;
  DensityOptions options{0.75, 0.2, 10.0, 1e-8, 60};
  *status = 0xffffffff;

  CUDA_CHECK(cudaDeviceSynchronize());
  launch_hydro(base_pos, base_input, dout, HydroScratch{primitive, flags}, rates, N, options, alpha,
               beta);
  CUDA_CHECK(cudaDeviceSynchronize());
  double expected_x0 =
      base_pos[0].x.x + dt * (base_input[0].v.x + 0.5 * dt * rates[0].acceleration.x);

  launch_hydro_step(
      base_pos, base_input,
      HydroStepBuffers{cand_pos, cand_input, dout, HydroScratch{primitive, flags}, rates, status},
      N, options, alpha, beta, dt);
  CUDA_CHECK(cudaDeviceSynchronize());

  if (*status != 0 || cand_pos[0].x.x <= 0 || cand_input[0].v.x >= orig_vx0 ||
      cand_input[0].u <= orig_u0)
    return 1;
  if (std::isnan(cand_input[0].u))
    return 1;
  if (std::fabs(cand_pos[0].x.x - expected_x0) > 1e-14)
    return 1;
  double ke_pe =
      0.5 * (cand_input[0].v.norm2() + cand_input[1].v.norm2()) + cand_input[0].u + cand_input[1].u;
  if (std::fabs(ke_pe - 0.81) > 1e-8)
    return 1;

  for (int i = 0; i < N; i++) {
    if (base_pos[i].x.x != (i == 0 ? 0.0 : 1.0) || base_pos[i].x.y != 0 || base_pos[i].x.z != 0 ||
        base_input[i].v.x != (i == 0 ? 0.1 : -0.1) || base_input[i].v.y != 0 ||
        base_input[i].v.z != 0 || base_input[i].u != 0.4)
      return 1;
  }

  {
    const double saved_vx = cand_input[0].v.x;

    planetary::GravityBody *bodies = nullptr;
    planetary::GravityField *fields = nullptr;
    double *lengths = nullptr;

    CUDA_CHECK(cudaMallocManaged(&bodies, N * sizeof(planetary::GravityBody)));
    CUDA_CHECK(cudaMallocManaged(&fields, N * sizeof(planetary::GravityField)));
    CUDA_CHECK(cudaMallocManaged(&lengths, N * sizeof(double)));

    for (int i = 0; i < N; ++i) {
      lengths[i] = 0.1;
    }

    launch_hydro_step(base_pos, base_input,
                      HydroStepBuffers{cand_pos, cand_input, dout, HydroScratch{primitive, flags},
                                       rates, status, GravityStepScratch{bodies, fields, lengths}},
                      N, options, alpha, beta, dt);
    CUDA_CHECK(cudaDeviceSynchronize());

    const double dx = 1 - 0.1 * dt;
    const double expected = 6.674e-11 * dx / std::pow(dx * dx + 0.05 * 0.05, 1.5);

    if (!(*status == 0) ||
        !(cand_input[0].v.x - saved_vx > 4e-14 && cand_input[0].v.x - saved_vx < 9e-14) ||
        !(std::fabs(fields[0].ax - expected) < 1e-19) ||
        !(std::fabs(fields[1].ax + expected) < 1e-19)) {
      std::printf("Gravity test failed: status=%d, dvx=%.17e, fields[0].ax=%.17e, "
                  "fields[1].ax=%.17e, expected=%.17e\n",
                  *status, cand_input[0].v.x - saved_vx, fields[0].ax, fields[1].ax, expected);
      CUDA_CHECK(cudaFree(bodies));
      CUDA_CHECK(cudaFree(fields));
      CUDA_CHECK(cudaFree(lengths));
      return 1;
    }

    lengths[0] = 0;
    launch_hydro_step(base_pos, base_input,
                      HydroStepBuffers{cand_pos, cand_input, dout, HydroScratch{primitive, flags},
                                       rates, status, GravityStepScratch{bodies, fields, lengths}},
                      N, options, alpha, beta, dt);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (!(*status & 1u)) {
      std::printf("Gravity test failed: status bit not set for zero length\n");
      CUDA_CHECK(cudaFree(bodies));
      CUDA_CHECK(cudaFree(fields));
      CUDA_CHECK(cudaFree(lengths));
      return 1;
    }

    bool threw = false;
    try {
      launch_hydro_step(base_pos, base_input,
                        HydroStepBuffers{cand_pos, cand_input, dout, HydroScratch{primitive, flags},
                                         rates, status,
                                         GravityStepScratch{bodies, nullptr, lengths}},
                        N, options, alpha, beta, dt);
    } catch (const std::invalid_argument &) {
      threw = true;
    }

    if (!threw) {
      std::printf("Gravity test failed: null fields did not throw invalid_argument\n");
      CUDA_CHECK(cudaFree(bodies));
      CUDA_CHECK(cudaFree(fields));
      CUDA_CHECK(cudaFree(lengths));
      return 1;
    }

    CUDA_CHECK(cudaFree(bodies));
    CUDA_CHECK(cudaFree(fields));
    CUDA_CHECK(cudaFree(lengths));
  }

  {
    HydroRate *saved_rates = nullptr;
    CUDA_CHECK(cudaMallocManaged(&saved_rates, N * sizeof(HydroRate)));

    launch_hydro(base_pos, base_input, dout, HydroScratch{primitive, flags}, rates, N, options,
                 alpha, beta);
    CUDA_CHECK(cudaDeviceSynchronize());

    HydroRate initial_rates[N];
    for (int i = 0; i < N; i++) {
      initial_rates[i] = rates[i];
    }

    DensityInput orig_pos[N];
    HydroInput orig_input[N];
    for (int i = 0; i < N; i++) {
      orig_pos[i] = base_pos[i];
      orig_input[i] = base_input[i];
    }

    bool threw_invalid_argument = false;
    try {
      launch_hydro_kdk(
          base_pos, base_input,
          HydroStepBuffers{
              cand_pos, cand_input, dout, HydroScratch{primitive, flags}, rates, status, {}, rates},
          N, options, alpha, beta, dt);
    } catch (const std::invalid_argument &) {
      threw_invalid_argument = true;
    }
    if (!threw_invalid_argument) {
      printf("FAIL: kdk_scratch == rates did not throw invalid_argument\n");
      return 1;
    }

    *status = 0xffffffff;
    launch_hydro_kdk(base_pos, base_input,
                     HydroStepBuffers{cand_pos,
                                      cand_input,
                                      dout,
                                      HydroScratch{primitive, flags},
                                      rates,
                                      status,
                                      {},
                                      saved_rates},
                     N, options, alpha, beta, dt);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (*status != 0) {
      printf("FAIL: KDK status not accepted, got 0x%08x\n", *status);
      return 1;
    }

    if (std::isnan(cand_input[0].u) || std::isnan(cand_input[1].u) ||
        cand_input[0].u <= orig_input[0].u || cand_input[1].u <= orig_input[1].u) {
      printf("FAIL: KDK did not produce positive heating\n");
      return 1;
    }

    for (int i = 0; i < N; i++) {
      if (std::isnan(base_pos[i].x.x) || std::isnan(base_input[i].u) ||
          std::fabs(base_pos[i].x.x - orig_pos[i].x.x) > 1e-15 ||
          std::fabs(base_pos[i].x.y - orig_pos[i].x.y) > 1e-15 ||
          std::fabs(base_pos[i].x.z - orig_pos[i].x.z) > 1e-15 ||
          std::fabs(base_input[i].v.x - orig_input[i].v.x) > 1e-15 ||
          std::fabs(base_input[i].v.y - orig_input[i].v.y) > 1e-15 ||
          std::fabs(base_input[i].v.z - orig_input[i].v.z) > 1e-15 ||
          std::fabs(base_input[i].u - orig_input[i].u) > 1e-15) {
        printf("FAIL: KDK altered base state for particle %d\n", i);
        return 1;
      }
    }

    double kdk_expected_x0 =
        orig_pos[0].x.x + dt * orig_input[0].v.x + 0.5 * dt * dt * initial_rates[0].acceleration.x;
    if (std::isnan(cand_pos[0].x.x) || std::fabs(cand_pos[0].x.x - kdk_expected_x0) > 2e-13) {
      printf("FAIL: KDK x0 = %.17g, expected %.17g\n", cand_pos[0].x.x, kdk_expected_x0);
      return 1;
    }

    double kdk_expected_vx0 =
        orig_input[0].v.x + 0.5 * dt * (initial_rates[0].acceleration.x + rates[0].acceleration.x);
    if (std::isnan(cand_input[0].v.x) || std::fabs(cand_input[0].v.x - kdk_expected_vx0) > 2e-13) {
      printf("FAIL: KDK v0 = %.17g, expected %.17g\n", cand_input[0].v.x, kdk_expected_vx0);
      return 1;
    }

    double kdk_expected_u0 = orig_input[0].u + 0.5 * dt * (initial_rates[0].du + rates[0].du);
    if (std::isnan(cand_input[0].u) || std::fabs(cand_input[0].u - kdk_expected_u0) > 2e-13) {
      printf("FAIL: KDK u0 = %.17g, expected %.17g\n", cand_input[0].u, kdk_expected_u0);
      return 1;
    }

    CUDA_CHECK(cudaFree(saved_rates));
  }

  base_input[0].u = -1.0;
  *status = 0xffffffff;
  CUDA_CHECK(cudaDeviceSynchronize());
  launch_hydro_step(
      base_pos, base_input,
      HydroStepBuffers{cand_pos, cand_input, dout, HydroScratch{primitive, flags}, rates, status},
      N, options, alpha, beta, dt);
  CUDA_CHECK(cudaDeviceSynchronize());
  if ((*status & 2u) == 0)
    return 1;
  if (base_input[0].u != -1.0)
    return 1;

  CUDA_CHECK(cudaFree(base_pos));
  CUDA_CHECK(cudaFree(base_input));
  CUDA_CHECK(cudaFree(cand_pos));
  CUDA_CHECK(cudaFree(cand_input));
  CUDA_CHECK(cudaFree(dout));
  CUDA_CHECK(cudaFree(primitive));
  CUDA_CHECK(cudaFree(flags));
  CUDA_CHECK(cudaFree(rates));
  CUDA_CHECK(cudaFree(status));
  printf("All checks passed\n");
  return 0;
}
