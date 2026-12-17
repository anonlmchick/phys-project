#include <planetary/gravity.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <limits>
#include <vector>

#define CUDA_CHECK(expr)                                                                           \
  do {                                                                                             \
    cudaError_t err = (expr);                                                                      \
    if (err != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                        \
                   cudaGetErrorString(err));                                                       \
      std::exit(EXIT_FAILURE);                                                                     \
    }                                                                                              \
  } while (0)

using namespace planetary;

namespace {

constexpr double G = gravitational_constant;

void check_close(double actual, double expected, double scale, double rel_tol, double abs_tol,
                 const char *name, double &max_err) {
  double err = std::abs(actual - expected);
  max_err = std::max(max_err, err / scale);
  if (err > rel_tol * scale + abs_tol) {
    std::fprintf(stderr,
                 "Mismatch in %s: actual=%.17g expected=%.17g "
                 "err=%.17g (rel_tol*scale+abs_tol=%.17g)\n",
                 name, actual, expected, err, rel_tol * scale + abs_tol);
    std::exit(EXIT_FAILURE);
  }
}

__global__ void fill_bodies_kernel(GravityBody *bodies, int count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    double t = idx / static_cast<double>(count);
    bodies[idx] = {1.0e6 * std::sin(t * 37.7), 1.0e6 * std::cos(t * 23.3),
                   1.0e6 * std::sin(t * 13.1), 1.0e24 * (1.0 + 0.5 * t),
                   1.0e5 * (1.0 + 0.1 * std::cos(t))};
  }
}

void test_single_body_no_self_interaction() {
  GravityBody h_body[1];
  GravityField h_field[1];
  GravityBody *d_body;
  GravityField *d_field;
  CUDA_CHECK(cudaMalloc(&d_body, sizeof(GravityBody)));
  CUDA_CHECK(cudaMalloc(&d_field, sizeof(GravityField)));

  h_body[0] = {1.0e6, 2.0e6, 3.0e6, 1.0e24, 1.0e5};
  CUDA_CHECK(cudaMemcpy(d_body, h_body, sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body, d_field, 1, nullptr);
  CUDA_CHECK(cudaMemcpy(h_field, d_field, sizeof(GravityField), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  double max_err = 0.0;
  check_close(h_field[0].ax, 0.0, 1.0, 1e-12, 1e-30, "single ax", max_err);
  check_close(h_field[0].ay, 0.0, 1.0, 1e-12, 1e-30, "single ay", max_err);
  check_close(h_field[0].az, 0.0, 1.0, 1e-12, 1e-30, "single az", max_err);
  check_close(h_field[0].phi, 0.0, 1.0, 1e-12, 1e-30, "single phi", max_err);

  CUDA_CHECK(cudaFree(d_body));
  CUDA_CHECK(cudaFree(d_field));
}

void test_pair_force_and_torque_balance() {
  GravityBody h_body[2];
  GravityField h_field[2];
  GravityBody *d_body;
  GravityField *d_field;
  CUDA_CHECK(cudaMalloc(&d_body, 2 * sizeof(GravityBody)));
  CUDA_CHECK(cudaMalloc(&d_field, 2 * sizeof(GravityField)));

  h_body[0] = {0.0, 0.0, 0.0, 2.0e24, 2.0e5};
  h_body[1] = {3.0e6, 4.0e6, 0.0, 3.0e24, 5.0e5};
  CUDA_CHECK(cudaMemcpy(d_body, h_body, 2 * sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body, d_field, 2, nullptr);
  CUDA_CHECK(cudaMemcpy(h_field, d_field, 2 * sizeof(GravityField), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  double fx = 0, fy = 0, fz = 0;
  for (int i = 0; i < 2; ++i) {
    fx += h_body[i].mass * h_field[i].ax;
    fy += h_body[i].mass * h_field[i].ay;
    fz += h_body[i].mass * h_field[i].az;
  }
  double scale_force = G * 1.0e24 * 1.0e24 / (5.0e6 * 5.0e6);
  double max_err = 0.0;
  check_close(fx, 0.0, scale_force, 1e-10, 1e-50, "pair fx sum", max_err);
  check_close(fy, 0.0, scale_force, 1e-10, 1e-50, "pair fy sum", max_err);
  check_close(fz, 0.0, scale_force, 1e-10, 1e-50, "pair fz sum", max_err);

  double tx = 0, ty = 0, tz = 0;
  for (int i = 0; i < 2; ++i) {
    double Fxi = h_body[i].mass * h_field[i].ax;
    double Fyi = h_body[i].mass * h_field[i].ay;
    double Fzi = h_body[i].mass * h_field[i].az;
    tx += h_body[i].y * Fzi - h_body[i].z * Fyi;
    ty += h_body[i].z * Fxi - h_body[i].x * Fzi;
    tz += h_body[i].x * Fyi - h_body[i].y * Fxi;
  }
  double scale_torque = scale_force * 5.0e6;
  check_close(tx, 0.0, scale_torque, 1e-10, 1e-40, "pair tx", max_err);
  check_close(ty, 0.0, scale_torque, 1e-10, 1e-40, "pair ty", max_err);
  check_close(tz, 0.0, scale_torque, 1e-10, 1e-40, "pair tz", max_err);

  if (h_field[0].ax <= 0 || h_field[0].ay <= 0) {
    std::fprintf(stderr, "Acceleration sign wrong for pair test\n");
    std::exit(EXIT_FAILURE);
  }

  if (h_field[1].ax >= 0 || h_field[1].ay >= 0) {
    std::fprintf(stderr, "Acceleration sign wrong for pair test\n");
    std::exit(EXIT_FAILURE);
  }

  CUDA_CHECK(cudaFree(d_body));
  CUDA_CHECK(cudaFree(d_field));
}

void test_finite_difference_gradient_matches_acceleration() {
  GravityBody base[2];
  GravityField field_base[2], field_plus[2], field_minus[2];
  GravityBody *d_body;
  GravityField *d_field;
  CUDA_CHECK(cudaMalloc(&d_body, 2 * sizeof(GravityBody)));
  CUDA_CHECK(cudaMalloc(&d_field, 2 * sizeof(GravityField)));

  base[0] = {0.0, 0.0, 0.0, 2.0e24, 1.0e5};
  base[1] = {3.0e6, 4.0e6, 0.0, 3.0e24, 1.0e5};

  double delta = 50.0;
  double eps = 1e-8;

  CUDA_CHECK(cudaMemcpy(d_body, base, 2 * sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body, d_field, 2, nullptr);
  CUDA_CHECK(cudaMemcpy(field_base, d_field, 2 * sizeof(GravityField), cudaMemcpyDeviceToHost));

  GravityBody plus = {base[0].x + delta, base[0].y, base[0].z, base[0].mass, base[0].h};
  GravityBody minus = {base[0].x - delta, base[0].y, base[0].z, base[0].mass, base[0].h};
  GravityBody temp_body[2];
  temp_body[1] = base[1];

  temp_body[0] = plus;
  CUDA_CHECK(cudaMemcpy(d_body, temp_body, 2 * sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body, d_field, 2, nullptr);
  CUDA_CHECK(cudaMemcpy(field_plus, d_field, 2 * sizeof(GravityField), cudaMemcpyDeviceToHost));

  temp_body[0] = minus;
  CUDA_CHECK(cudaMemcpy(d_body, temp_body, 2 * sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body, d_field, 2, nullptr);
  CUDA_CHECK(cudaMemcpy(field_minus, d_field, 2 * sizeof(GravityField), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  double num_grad = -(field_plus[0].phi - field_minus[0].phi) / (2.0 * delta);
  double max_err = 0.0;

  double accel_scale = G * 3.0e24 / (25.0e12 + 1.0e10);
  check_close(field_base[0].ax, num_grad, accel_scale, 1e-6, 1e-12, "ax vs finite diff", max_err);

  CUDA_CHECK(cudaFree(d_body));
  CUDA_CHECK(cudaFree(d_field));
}

void test_random_n133_vs_cpu_oracle() {
  constexpr int N = 133;
  std::vector<GravityBody> h_body(N);
  GravityBody *d_body;
  GravityField *d_field;
  std::vector<GravityField> h_field(N);
  CUDA_CHECK(cudaMalloc(&d_body, N * sizeof(GravityBody)));
  CUDA_CHECK(cudaMalloc(&d_field, N * sizeof(GravityField)));

  fill_bodies_kernel<<<(N + 255) / 256, 256>>>(d_body, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_body.data(), d_body, N * sizeof(GravityBody), cudaMemcpyDeviceToHost));

  launch_gravity(d_body, d_field, N, nullptr);
  CUDA_CHECK(cudaMemcpy(h_field.data(), d_field, N * sizeof(GravityField), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<long double> oracle_ax(N, 0.0L), oracle_ay(N, 0.0L), oracle_az(N, 0.0L),
      oracle_phi(N, 0.0L);
  for (int i = 0; i < N; ++i) {
    long double phi_sum = 0.0L;
    long double ax_sum = 0.0L, ay_sum = 0.0L, az_sum = 0.0L;
    for (int j = 0; j < N; ++j) {
      if (i == j)
        continue;
      long double dx = (long double)h_body[i].x - h_body[j].x;
      long double dy = (long double)h_body[i].y - h_body[j].y;
      long double dz = (long double)h_body[i].z - h_body[j].z;
      long double r2 = dx * dx + dy * dy + dz * dz;
      long double eps = 0.25L * (h_body[i].h + h_body[j].h);
      long double s2 = r2 + eps * eps;
      long double inv_s = 1.0L / sqrtl(s2);
      long double inv_s3 = inv_s * inv_s * inv_s;
      long double mj = (long double)h_body[j].mass;
      phi_sum -= (long double)G * mj * inv_s;
      ax_sum -= (long double)G * mj * dx * inv_s3;
      ay_sum -= (long double)G * mj * dy * inv_s3;
      az_sum -= (long double)G * mj * dz * inv_s3;
    }
    oracle_ax[i] = ax_sum;
    oracle_ay[i] = ay_sum;
    oracle_az[i] = az_sum;
    oracle_phi[i] = phi_sum;
  }

  double max_err_force = 0.0, max_err_phi = 0.0;
  for (int i = 0; i < N; ++i) {
    double scale_force = G * 2.0e24 / (1.0e6 * 1.0e6);
    check_close(h_field[i].ax, (double)oracle_ax[i], scale_force, 1e-8, 1e-16, "oracle ax",
                max_err_force);
    check_close(h_field[i].ay, (double)oracle_ay[i], scale_force, 1e-8, 1e-16, "oracle ay",
                max_err_force);
    check_close(h_field[i].az, (double)oracle_az[i], scale_force, 1e-8, 1e-16, "oracle az",
                max_err_force);
    double scale_phi = G * 2.0e24 / 1.0e6;
    check_close(h_field[i].phi, (double)oracle_phi[i], scale_phi, 1e-8, 1e-8, "oracle phi",
                max_err_phi);
  }

  std::printf("Random N=133 max relative error: force=%.6g, phi=%.6g\n", max_err_force,
              max_err_phi);
  CUDA_CHECK(cudaFree(d_body));
  CUDA_CHECK(cudaFree(d_field));
}

}

int main() {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "CUDA not available: %s\n", cudaGetErrorString(err));
    return EXIT_FAILURE;
  }

  cudaDeviceProp prop = cuda_device();
  std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  test_single_body_no_self_interaction();
  std::printf("Single body test passed\n");
  test_pair_force_and_torque_balance();
  std::printf("Pair force/torque test passed\n");
  test_finite_difference_gradient_matches_acceleration();
  std::printf("Finite difference gradient test passed\n");
  test_random_n133_vs_cpu_oracle();
  std::printf("Random N=133 vs CPU oracle test passed\n");
  std::printf("All tests passed\n");
  return EXIT_SUCCESS;
}
