#include "planetary/sph_kernel.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

namespace planetary::sph {

struct GpuResults {
  double W0, W1, W2;
  double gx0, gx1, gx2;
  double gx_r07;
  double sym_gx_15;
  double sym_gx_15_swapped;
  bool pair_15;
  bool pair_09;
};

__global__ void kernel_compute(GpuResults *out) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;

  Vec3 r0{0.0, 0.0, 0.0};
  KernelSample s0 = cubic_spline(r0, 1.0);
  out->W0 = s0.value;
  out->gx0 = s0.gradient.x;

  Vec3 r1{1.0, 0.0, 0.0};
  KernelSample s1 = cubic_spline(r1, 1.0);
  out->W1 = s1.value;
  out->gx1 = s1.gradient.x;

  Vec3 r2{2.0, 0.0, 0.0};
  KernelSample s2 = cubic_spline(r2, 1.0);
  out->W2 = s2.value;
  out->gx2 = s2.gradient.x;

  Vec3 r07{0.7, 0.0, 0.0};
  KernelSample s07 = cubic_spline(r07, 1.0);
  out->gx_r07 = s07.gradient.x;

  double r15 = 1.5;
  double hi = 0.5, hj = 1.0;
  out->pair_15 = in_pair_support(r15 * r15, hi, hj);
  Vec3 rv{1.5, 0.0, 0.0};
  out->sym_gx_15 = symmetric_gradient(rv, hi, hj).x;

  Vec3 rv_swapped{-1.5, 0.0, 0.0};
  out->sym_gx_15_swapped = symmetric_gradient(rv_swapped, hj, hi).x;

  out->pair_09 = in_pair_support(0.9 * 0.9, hi, hj);
}

}

int main() {
  using namespace planetary::sph;
  const double pi = std::numbers::pi_v<double>;

  GpuResults h_res, *d_res = nullptr;
  if (cudaMalloc(&d_res, sizeof(GpuResults)) != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed\n");
    return 1;
  }

  kernel_compute<<<1, 1>>>(d_res);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "kernel launch failed: %s\n", cudaGetErrorString(err));
    cudaFree(d_res);
    return 1;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "cudaDeviceSynchronize failed\n");
    cudaFree(d_res);
    return 1;
  }

  if (cudaMemcpy(&h_res, d_res, sizeof(GpuResults), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::fprintf(stderr, "cudaMemcpy failed\n");
    cudaFree(d_res);
    return 1;
  }
  cudaFree(d_res);

  int fails = 0;

  if (std::fabs(h_res.W0 - 1.0 / pi) > 1e-12 || std::fabs(h_res.gx0) > 1e-12) {
    std::fprintf(stderr, "FAIL: W0=%.15f (expect %.15f), gx0=%.15f (expect 0)\n", h_res.W0,
                 1.0 / pi, h_res.gx0);
    fails++;
  }

  if (std::fabs(h_res.W1 - 0.25 / pi) > 1e-12 || std::fabs(h_res.gx1 + 0.75 / pi) > 1e-12) {
    std::fprintf(stderr, "FAIL: W1=%.15f (expect %.15f), gx1=%.15f (expect %.15f)\n", h_res.W1,
                 0.25 / pi, h_res.gx1, -0.75 / pi);
    fails++;
  }

  if (std::fabs(h_res.W2) > 1e-12 || std::fabs(h_res.gx2) > 1e-12) {
    std::fprintf(stderr, "FAIL: W2=%.15f (expect 0), gx2=%.15f (expect 0)\n", h_res.W2, h_res.gx2);
    fails++;
  }

  const double eps = 1e-6;
  Vec3 rp{0.7 + eps, 0.0, 0.0};
  Vec3 rm{0.7 - eps, 0.0, 0.0};
  double fd = (cubic_spline(rp, 1.0).value - cubic_spline(rm, 1.0).value) / (2 * eps);
  if (std::fabs(fd - h_res.gx_r07) > 1e-5) {
    std::fprintf(stderr, "FAIL: finite diff gx(0.7)=%.15f, analytic=%.15f\n", fd, h_res.gx_r07);
    fails++;
  }

  if (!h_res.pair_15) {
    std::fprintf(stderr, "FAIL: in_pair_support(2.25, 0.5, 1.0) should be true\n");
    fails++;
  }

  Vec3 rv15{1.5, 0.0, 0.0};
  double full_grad = cubic_spline(rv15, 1.0).gradient.x;
  double expected_sym = 0.5 * full_grad;
  if (std::fabs(h_res.sym_gx_15 - expected_sym) > 1e-12) {
    std::fprintf(stderr, "FAIL: sym_gx(1.5,0.5,1.0)=%.15f, expect %.15f\n", h_res.sym_gx_15,
                 expected_sym);
    fails++;
  }

  if (std::fabs(h_res.sym_gx_15_swapped + h_res.sym_gx_15) > 1e-12) {
    std::fprintf(stderr, "FAIL: swapped sym_gx=%.15f, expect %.15f\n", h_res.sym_gx_15_swapped,
                 -h_res.sym_gx_15);
    fails++;
  }

  {
    const double eps = 1e-7;
    const double h = 1.0;
    Vec3 r_below{1.0 - eps, 0.0, 0.0};
    Vec3 r_above{1.0 + eps, 0.0, 0.0};
    double W_below = cubic_spline(r_below, h).value;
    double W_above = cubic_spline(r_above, h).value;
    double gx_below = cubic_spline(r_below, h).gradient.x;
    double gx_above = cubic_spline(r_above, h).gradient.x;
    if (std::fabs(W_below - W_above) > 1e-6 || std::fabs(gx_below - gx_above) > 1e-6) {
      std::fprintf(
          stderr,
          "FAIL: continuity at q=1: W below=%.15f above=%.15f, gx below=%.15f above=%.15f\n",
          W_below, W_above, gx_below, gx_above);
      fails++;
    }
  }

  {
    const double eps = 1e-7;
    const double h = 1.0;
    Vec3 r_below{2.0 - eps, 0.0, 0.0};
    Vec3 r_above{2.0 + eps, 0.0, 0.0};
    double W_below = cubic_spline(r_below, h).value;
    double W_above = cubic_spline(r_above, h).value;
    double gx_below = cubic_spline(r_below, h).gradient.x;
    double gx_above = cubic_spline(r_above, h).gradient.x;
    if (std::fabs(W_below - W_above) > 1e-6 || std::fabs(gx_below - gx_above) > 1e-6) {
      std::fprintf(
          stderr,
          "FAIL: continuity at q=2: W below=%.15f above=%.15f, gx below=%.15f above=%.15f\n",
          W_below, W_above, gx_below, gx_above);
      fails++;
    }
  }

  const int N = 4096;
  const double dr = 2.0 / N;
  double integral = 0.0;
  for (int i = 0; i < N; ++i) {
    double r = (i + 0.5) * dr;
    Vec3 rv{r, 0.0, 0.0};
    double W = cubic_spline(rv, 1.0).value;
    integral += 4.0 * pi * r * r * W * dr;
  }
  if (std::fabs(integral - 1.0) > 1e-3) {
    std::fprintf(stderr, "FAIL: CPU integral = %.10f (expect ~1.0)\n", integral);
    fails++;
  }

  if (fails == 0) {
    std::printf("All GPU SPH kernel tests passed.\n");
    std::printf("  W0=%.12f, gx0=%.2e\n", h_res.W0, h_res.gx0);
    std::printf("  W1=%.12f, gx1=%.12f\n", h_res.W1, h_res.gx1);
    std::printf("  W2=%.2e\n", h_res.W2);
    std::printf("  gx(0.7)=%.12f, finite diff=%.12f\n", h_res.gx_r07, fd);
    std::printf("  pair(1.5,0.5,1.0)=%d, sym_gx=%.12f, swapped=%.12f\n", h_res.pair_15,
                h_res.sym_gx_15, h_res.sym_gx_15_swapped);
    std::printf("  CPU integral=%.10f\n", integral);
    return 0;
  } else {
    std::fprintf(stderr, "%d test(s) failed.\n", fails);
    return 1;
  }
}
