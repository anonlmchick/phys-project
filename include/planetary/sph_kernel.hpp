#pragma once

#include <cuda_runtime.h>
#include <cmath>

namespace planetary {
namespace sph {

struct Vec3 {
  double x, y, z;

  __host__ __device__ Vec3() : x(0.0), y(0.0), z(0.0) {}
  __host__ __device__ Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

  __host__ __device__ Vec3 operator+(const Vec3 &other) const {
    return Vec3(x + other.x, y + other.y, z + other.z);
  }

  __host__ __device__ Vec3 operator-(const Vec3 &other) const {
    return Vec3(x - other.x, y - other.y, z - other.z);
  }

  __host__ __device__ Vec3 operator*(double scalar) const {
    return Vec3(x * scalar, y * scalar, z * scalar);
  }

  __host__ __device__ double dot(const Vec3 &other) const {
    return x * other.x + y * other.y + z * other.z;
  }

  __host__ __device__ double norm2() const { return x * x + y * y + z * z; }

  __host__ __device__ double norm() const { return std::sqrt(norm2()); }
};

struct KernelSample {
  double value;
  Vec3 gradient;

  __host__ __device__ KernelSample() : value(0.0), gradient() {}
  __host__ __device__ KernelSample(double v, const Vec3 &g) : value(v), gradient(g) {}
};

__host__ __device__ inline double cubic_spline_value(double q) {

  if (q < 1.0) {
    double q2 = q * q;
    double q3 = q2 * q;
    return 1.0 - 1.5 * q2 + 0.75 * q3;
  } else if (q < 2.0) {
    double t = 2.0 - q;
    return 0.25 * t * t * t;
  } else {
    return 0.0;
  }
}

__host__ __device__ inline double cubic_spline_derivative(double q) {

  if (q < 1.0) {
    return -3.0 * q + 2.25 * q * q;
  } else if (q < 2.0) {
    double t = 2.0 - q;
    return -0.75 * t * t;
  } else {
    return 0.0;
  }
}

__host__ __device__ inline KernelSample cubic_spline(const Vec3 &rij, double h) {

  double r = rij.norm();
  if (h <= 0.0 || !std::isfinite(r) || !std::isfinite(h)) {
    return KernelSample(0.0, Vec3(0.0, 0.0, 0.0));
  }

  if (r == 0.0) {

    double value = 1.0 / (M_PI * h * h * h);
    return KernelSample(value, Vec3(0.0, 0.0, 0.0));
  }

  double q = r / h;
  if (q >= 2.0) {
    return KernelSample(0.0, Vec3(0.0, 0.0, 0.0));
  }

  double value = cubic_spline_value(q) / (M_PI * h * h * h);

  double deriv_q = cubic_spline_derivative(q);
  double dW_dr = deriv_q / (M_PI * h * h * h * h);
  Vec3 gradient = rij * (dW_dr / r);

  return KernelSample(value, gradient);
}

__host__ __device__ inline bool in_pair_support(double r2, double hi, double hj) {
  if (!std::isfinite(r2) || !std::isfinite(hi) || !std::isfinite(hj)) {
    return false;
  }
  if (hi <= 0.0 || hj <= 0.0 || r2 < 0.0) {
    return false;
  }

  double h_max = (hi > hj) ? hi : hj;
  double support = 2.0 * h_max;
  return r2 < support * support;
}

__host__ __device__ inline Vec3 symmetric_gradient(const Vec3 &rij, double hi, double hj) {

  if (!in_pair_support(rij.norm2(), hi, hj)) {
    return Vec3(0.0, 0.0, 0.0);
  }

  double r = rij.norm();
  if (r == 0.0) {
    return Vec3(0.0, 0.0, 0.0);
  }

  double q_i = r / hi;
  double q_j = r / hj;

  Vec3 grad_i(0.0, 0.0, 0.0);
  Vec3 grad_j(0.0, 0.0, 0.0);

  if (q_i < 2.0) {
    double deriv_q_i = cubic_spline_derivative(q_i);
    double dW_dr_i = deriv_q_i / (M_PI * hi * hi * hi * hi);
    grad_i = rij * (dW_dr_i / r);
  }

  if (q_j < 2.0) {
    double deriv_q_j = cubic_spline_derivative(q_j);
    double dW_dr_j = deriv_q_j / (M_PI * hj * hj * hj * hj);
    grad_j = rij * (dW_dr_j / r);
  }

  return (grad_i + grad_j) * 0.5;
}

}
}
