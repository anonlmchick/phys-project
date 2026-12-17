#include <cuda_runtime.h>
#include <cmath>
#include "planetary/eos.hpp"

using namespace planetary::eos;

__host__ __device__ bool run_tests() {

  Tillotson m = {1.0, 1.0, 0.5, 0.4, 0.3, 0.1, 0.1, 0.3, 0.2, 0.1, -0.5};

  {
    double rho = 0.8, u = 0.4;
    double eta = rho;
    double mu = rho - 1.0;
    double z = 1.0 / rho - 1.0;
    double om = 1.0 + u / (0.1 * rho * rho);
    double cold = (1.0 + 0.5 / om) * rho * u + 0.2 * mu + 0.1 * mu * mu;
    double hot = rho * u + (0.5 * rho * u / om + 0.2 * mu * exp(-0.3 * z)) * exp(-0.4 * z * z);
    double expected = hot;

    State s = evaluate(m, rho, u);
    if (fabs(s.pressure - expected) > 1e-10)
      return false;
  }

  {
    double rho = 0.8, u = 0.2;
    double eta = rho;
    double mu = rho - 1.0;
    double z = 1.0 / rho - 1.0;
    double om = 1.0 + u / (0.1 * rho * rho);
    double cold = (1.0 + 0.5 / om) * rho * u + 0.2 * mu + 0.1 * mu * mu;
    double hot = rho * u + (0.5 * rho * u / om + 0.2 * mu * exp(-0.3 * z)) * exp(-0.4 * z * z);
    double expected = 0.5 * cold + 0.5 * hot;

    State s = evaluate(m, rho, u);
    if (fabs(s.pressure - expected) > 1e-10)
      return false;
  }

  {
    double rho = 0.8, u = 0.4;
    double h = 1e-6;
    RawDerivatives rd = evaluate_raw(m, rho, u);

    RawDerivatives rd_rho_p = evaluate_raw(m, rho + h, u);
    RawDerivatives rd_rho_m = evaluate_raw(m, rho - h, u);
    double dPdrho_fd = (rd_rho_p.P - rd_rho_m.P) / (2.0 * h);

    RawDerivatives rd_u_p = evaluate_raw(m, rho, u + h);
    RawDerivatives rd_u_m = evaluate_raw(m, rho, u - h);
    double dPdu_fd = (rd_u_p.P - rd_u_m.P) / (2.0 * h);

    if (fabs(rd.dPdrho - dPdrho_fd) > 1e-6)
      return false;
    if (fabs(rd.dPdu - dPdu_fd) > 1e-6)
      return false;
  }

  {
    double rho = 0.8, u = 0.2;
    double h = 1e-6;
    RawDerivatives rd = evaluate_raw(m, rho, u);

    RawDerivatives rd_rho_p = evaluate_raw(m, rho + h, u);
    RawDerivatives rd_rho_m = evaluate_raw(m, rho - h, u);
    double dPdrho_fd = (rd_rho_p.P - rd_rho_m.P) / (2.0 * h);

    RawDerivatives rd_u_p = evaluate_raw(m, rho, u + h);
    RawDerivatives rd_u_m = evaluate_raw(m, rho, u - h);
    double dPdu_fd = (rd_u_p.P - rd_u_m.P) / (2.0 * h);

    if (fabs(rd.dPdrho - dPdrho_fd) > 1e-6)
      return false;
    if (fabs(rd.dPdu - dPdu_fd) > 1e-6)
      return false;
  }

  {
    Tillotson m_t = m;
    m_t.A = 1.0;
    m_t.B = 0.0;
    State s = evaluate(m_t, 0.1, 0.01);
    if (fabs(s.pressure + 0.5) > 1e-10)
      return false;
    if ((s.flags & 2) == 0)
      return false;
  }

  {
    State s = evaluate(m, -1.0, 0.4);
    if ((s.flags & 1) == 0)
      return false;
  }

  {
    double w = shear_fraction(0.75, 1.0);
    if (fabs(w - 0.5) > 1e-10)
      return false;
  }

  {
    SimonGlatzel sg = {1.0, 2.0, 3.0, 0.5};
    double p1 = melt_energy(sg, -1.0);
    double p2 = melt_energy(sg, 0.0);
    double p3 = melt_energy(sg, 2.0);
    if (fabs(p1 - 0.5) > 1e-10)
      return false;
    if (fabs(p2 - 0.5) > 1e-10)
      return false;
    if (fabs(p3 - 0.5 * cbrt(2.0)) > 1e-10)
      return false;
  }

  return true;
}

__global__ void test_kernel(bool *result) { *result = run_tests(); }

int main() {
  bool h_result = run_tests();
  if (!h_result)
    return 1;

  bool *d_result;
  cudaError_t err = cudaMalloc(&d_result, sizeof(bool));
  if (err != cudaSuccess)
    return 1;

  test_kernel<<<1, 1>>>(d_result);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return 1;
  }

  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return 1;
  }

  bool h_d_result;
  err = cudaMemcpy(&h_d_result, d_result, sizeof(bool), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    cudaFree(d_result);
    return 1;
  }

  cudaFree(d_result);

  return h_d_result ? 0 : 1;
}
