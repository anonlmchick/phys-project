#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <vector>
#include <limits>

#include "planetary/density.hpp"

namespace planetary {
namespace sph {

template <typename T> class DeviceVector {
  T *d_ptr;
  size_t n;

public:
  DeviceVector(size_t count) : n(count) {
    if (cudaMalloc(&d_ptr, n * sizeof(T)) != cudaSuccess)
      throw std::runtime_error("cudaMalloc failed");
  }
  ~DeviceVector() {
    if (d_ptr)
      cudaFree(d_ptr);
  }
  T *get() { return d_ptr; }
  size_t size() const { return n; }
  void copy_to_device(const std::vector<T> &h) {
    if (cudaMemcpy(d_ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
      throw std::runtime_error("cudaMemcpy H2D failed");
  }
  void copy_from_device(std::vector<T> &h) {
    if (cudaMemcpy(h.data(), d_ptr, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("cudaMemcpy D2H failed");
  }
};

static double shape_kernel(double q) {

  if (q < 1.0)
    return 1.0 - 1.5 * q * q + 0.75 * q * q * q;
  if (q < 2.0) {
    double t = 2.0 - q;
    return 0.25 * t * t * t;
  }
  return 0.0;
}

static int test_density_support() {
  constexpr int n = 1536;
  static_assert(n >= support_stride);
  DeviceVector<DensityInput> p(n);
  DeviceVector<DensityResult> out(n);
  DeviceVector<int> support(1 + n * support_stride);
  std::vector<DensityInput> input(n);
  std::vector<DensityResult> all(n), local(n);
  for (double h : {1.4, 0.5, 15.0}) {
    for (int i = 0; i < n; ++i)
      input[i] = {{double(i % 8), double((i / 8) % 8), double(i / 64)}, 1., h};
    for (int i = 0; i < n; i += 2)
      input[i].eta_override = 1.67;
    p.copy_to_device(input);
    DensityOptions opts{1.2, 0.01, 20., 1e-13, 60};
    launch_density(p.get(), out.get(), n, opts);
    out.copy_from_device(all);
    opts.support = support.get();
    launch_density(p.get(), out.get(), n, opts);
    out.copy_from_device(local);
    for (int i = 0; i < n; ++i) {
      const auto &a = all[i];
      const auto &b = local[i];
      const double eta = i % 2 ? opts.eta : 1.67;
      if (std::abs(a.rho * a.h * a.h * a.h - eta * eta * eta) > 1.e-11 || a.flags || b.flags ||
          a.rho != b.rho || a.h != b.h || a.neighbors != b.neighbors ||
          a.iterations != b.iterations) {
        printf("candidate mismatch at i=%d h=%g\n", i, h);
        return 1;
      }
    }
  }
  return 0;
}

static int test_support_skin() {
  constexpr int n = 512;
  DeviceVector<DensityInput> p(n), origin(n);
  DeviceVector<DensityResult> out(n);
  DeviceVector<int> support(1 + n * support_stride), refresh(1);
  std::vector<DensityInput> input(n);
  std::vector<DensityResult> reference(n), candidate(n);
  std::vector<int> flag(1);
  if (cudaMemset(origin.get(), 0, n * sizeof(DensityInput)) != cudaSuccess)
    return 1;
  for (int pass = 0; pass < 5; ++pass) {
    for (int i = 0; i < n; ++i) {
      double offset = (pass == 1 ? .02 : pass == 2 ? .15 : 0.) * double(i % 3 - 1);
      input[i] = {{double(i % 8) + offset, double((i / 8) % 8), double(i / 64)},
                  1.,
                  (pass == 3 && i == 0) ? 1.8 : 1.4};
    }
    p.copy_to_device(input);
    DensityOptions opts{1.2, .01, 20., 1e-13, 60};
    launch_density(p.get(), out.get(), n, opts);
    out.copy_from_device(reference);
    opts.support = support.get();
    opts.support_origin = origin.get();
    opts.refresh = refresh.get();
    launch_density(p.get(), out.get(), n, opts);
    out.copy_from_device(candidate);
    refresh.copy_from_device(flag);
    if (flag[0] != int(pass == 0 || pass == 2 || pass == 3))
      return 1;
    for (int i = 0; i < n; ++i) {
      const auto &a = reference[i], &b = candidate[i];
      if (a.flags || b.flags || a.rho != b.rho || a.h != b.h || a.neighbors != b.neighbors)
        return 1;
    }
  }
  return 0;
}

static int test_equal_masses() {
  const int N = 2;
  std::vector<DensityInput> h_in(N);
  std::vector<DensityResult> h_out(N);

  h_in[0] = {{0.0, 0.0, 0.0}, 1.0, 1.0};
  h_in[1] = {{1.0, 0.0, 0.0}, 1.0, 1.0};

  DensityOptions opts;
  opts.eta = 0.75;
  opts.h_min = 0.2;
  opts.h_max = 10.0;
  opts.relative_tolerance = 1e-8;
  opts.max_iterations = 60;

  DeviceVector<DensityInput> d_in(N);
  DeviceVector<DensityResult> d_out(N);
  d_in.copy_to_device(h_in);

  launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
  cudaDeviceSynchronize();

  d_out.copy_from_device(h_out);

  const double pi = 3.14159265358979323846;
  for (int i = 0; i < N; ++i) {
    double h = h_out[i].h;
    double rho = h_out[i].rho;
    double r = 1.0;

    double self_rho = 1.0 / (pi * h * h * h);

    double q = r / h;
    double other_rho = 1.0 * shape_kernel(q) / (pi * h * h * h);
    double expected_rho = self_rho + other_rho;

    double rel_err = std::abs(rho - expected_rho) / std::abs(expected_rho);
    if (rel_err > 1e-6) {
      printf("FAIL equal masses: rel_err=%.3e\n", rel_err);
      return 1;
    }

    double eta3 = std::pow(opts.eta, 3);
    double actual_eta3 = h * h * h * rho / 1.0;
    if (std::abs(actual_eta3 - eta3) / eta3 > 1e-6) {
      printf("FAIL eta constraint: %.6e vs %.6e\n", actual_eta3, eta3);
      return 1;
    }

    if (rho <= 0 || h < opts.h_min || h > opts.h_max) {
      printf("FAIL bounds: rho=%g h=%g\n", rho, h);
      return 1;
    }
    if (h_out[i].neighbors != 1 || h_out[i].flags != 0 || h_out[i].iterations == 0) {
      printf("FAIL result fields: neighbors=%u flags=%u iter=%u\n", h_out[i].neighbors,
             h_out[i].flags, h_out[i].iterations);
      return 1;
    }
    printf("Particle %d: h=%.6f rho=%.6f residual=%.3e neighbors=%u iter=%u flags=%u\n", i, h, rho,
           h_out[i].residual, h_out[i].neighbors, h_out[i].iterations, h_out[i].flags);
  }
  return 0;
}

static int test_isolated_mass() {
  const int N = 1;
  std::vector<DensityInput> h_in(N);
  std::vector<DensityResult> h_out(N);
  h_in[0] = {{0.0, 0.0, 0.0}, 1.0, 1.0};

  {
    DensityOptions opts;
    opts.eta = 0.75;
    opts.h_min = 0.2;
    opts.h_max = 10.0;
    opts.relative_tolerance = 1e-8;
    opts.max_iterations = 60;

    DeviceVector<DensityInput> d_in(N);
    DeviceVector<DensityResult> d_out(N);
    d_in.copy_to_device(h_in);

    launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
    cudaDeviceSynchronize();
    d_out.copy_from_device(h_out);

    if (h_out[0].flags != 4 || h_out[0].h != opts.h_max || h_out[0].neighbors != 0) {
      printf("FAIL isolated upper: flags=%u h=%g neighbors=%u\n", h_out[0].flags, h_out[0].h,
             h_out[0].neighbors);
      return 1;
    }
    printf("Isolated upper: flags=%u h=%g neighbors=%u\n", h_out[0].flags, h_out[0].h,
           h_out[0].neighbors);
  }

  {
    DensityOptions opts;
    opts.eta = 0.6;
    opts.h_min = 0.2;
    opts.h_max = 10.0;
    opts.relative_tolerance = 1e-8;
    opts.max_iterations = 60;

    DeviceVector<DensityInput> d_in(N);
    DeviceVector<DensityResult> d_out(N);
    d_in.copy_to_device(h_in);

    launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
    cudaDeviceSynchronize();
    d_out.copy_from_device(h_out);

    if (h_out[0].flags != 2) {
      printf("FAIL isolated lower: flags=%u\n", h_out[0].flags);
      return 1;
    }
    printf("Isolated lower: flags=%u h=%g\n", h_out[0].flags, h_out[0].h);
  }
  return 0;
}

static int test_unequal_masses() {
  const int N = 2;
  std::vector<DensityInput> h_in(N);
  std::vector<DensityResult> h_out(N);
  h_in[0] = {{0.0, 0.0, 0.0}, 1.0, 1.0};
  h_in[1] = {{1.0, 0.0, 0.0}, 2.0, 1.0};

  DensityOptions opts;
  opts.eta = 0.72;
  opts.h_min = 0.2;
  opts.h_max = 10.0;
  opts.relative_tolerance = 1e-8;
  opts.max_iterations = 60;

  DeviceVector<DensityInput> d_in(N);
  DeviceVector<DensityResult> d_out(N);
  d_in.copy_to_device(h_in);

  launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
  cudaDeviceSynchronize();
  d_out.copy_from_device(h_out);

  const double pi = 3.14159265358979323846;

  {
    double h = h_out[0].h;
    double rho = h_out[0].rho;
    double self_rho = 1.0 / (pi * h * h * h);
    double q = 1.0 / h;
    double other_rho = 2.0 * shape_kernel(q) / (pi * h * h * h);
    double expected = self_rho + other_rho;
    double rel_err = std::abs(rho - expected) / expected;
    if (rel_err > 1e-6 || h_out[0].flags != 0) {
      printf("FAIL unequal: rel_err=%.3e flags=%u\n", rel_err, h_out[0].flags);
      return 1;
    }
    printf("Unequal p0: h=%.6f rho=%.6f expected=%.6f\n", h, rho, expected);
  }
  return 0;
}

static int test_nan_source() {
  const int N = 1;
  std::vector<DensityInput> h_in(N);
  std::vector<DensityResult> h_out(N);
  h_in[0] = {{0.0, 0.0, 0.0}, std::numeric_limits<double>::quiet_NaN(), 1.0};

  DensityOptions opts;
  opts.eta = 0.75;
  opts.h_min = 0.2;
  opts.h_max = 10.0;
  opts.relative_tolerance = 1e-8;
  opts.max_iterations = 60;

  DeviceVector<DensityInput> d_in(N);
  DeviceVector<DensityResult> d_out(N);
  d_in.copy_to_device(h_in);

  launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
  cudaDeviceSynchronize();
  d_out.copy_from_device(h_out);

  if (h_out[0].flags != 1) {
    printf("FAIL NaN source: flags=%u\n", h_out[0].flags);
    return 1;
  }
  printf("NaN source: flags=%u\n", h_out[0].flags);
  return 0;
}

static int test_invalid_eta() {
  DensityOptions opts;
  opts.eta = 0.0;
  opts.h_min = 0.2;
  opts.h_max = 10.0;
  opts.relative_tolerance = 1e-8;
  opts.max_iterations = 60;

  bool caught = false;
  try {
    launch_density(nullptr, nullptr, 0, opts, nullptr);
    cudaDeviceSynchronize();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  if (!caught) {
    printf("FAIL: eta=0 with N=0 did not throw\n");
    return 1;
  }

  const int N = 1;
  std::vector<DensityInput> h_in(N);
  h_in[0] = {{0.0, 0.0, 0.0}, 1.0, 1.0};
  DeviceVector<DensityInput> d_in(N);
  DeviceVector<DensityResult> d_out(N);
  d_in.copy_to_device(h_in);

  caught = false;
  try {
    launch_density(d_in.get(), d_out.get(), N, opts, nullptr);
    cudaDeviceSynchronize();
  } catch (const std::invalid_argument &) {
    caught = true;
  }
  if (!caught) {
    printf("FAIL: eta=0 with N>0 did not throw\n");
    return 1;
  }
  printf("Invalid eta: throws as expected\n");
  return 0;
}

}
}

int main() {
  int failures = planetary::sph::test_density_support();
  failures += planetary::sph::test_support_skin();
  failures += planetary::sph::test_equal_masses();
  failures += planetary::sph::test_isolated_mass();
  failures += planetary::sph::test_unequal_masses();
  failures += planetary::sph::test_nan_source();
  failures += planetary::sph::test_invalid_eta();

  if (failures == 0) {
    printf("All density tests passed\n");
    return 0;
  }
  printf("Density tests FAILED: %d categories\n", failures);
  return 1;
}
