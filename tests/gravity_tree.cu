#include <planetary/gravity_tree.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

using planetary::GravityBody;
using planetary::GravityField;
using planetary::GravityTree;
using planetary::GravityTreeOptions;

#define CUDA_CHECK(expr)                                                                           \
  do {                                                                                             \
    cudaError_t _e = (expr);                                                                       \
    if (_e != cudaSuccess) {                                                                       \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,           \
                   __LINE__);                                                                      \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

struct Buffer {
  GravityBody *bodies = nullptr;
  GravityField *fields = nullptr;
  int n = 0;
  explicit Buffer(int count) : n(count) {
    CUDA_CHECK(cudaMallocManaged(&bodies, sizeof(GravityBody) * n));
    CUDA_CHECK(cudaMallocManaged(&fields, sizeof(GravityField) * n));
    CUDA_CHECK(cudaMemset(fields, 0, sizeof(GravityField) * n));
  }
  ~Buffer() {
    if (bodies)
      cudaFree(bodies);
    if (fields)
      cudaFree(fields);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

bool finite_field(const GravityField &f) {
  return std::isfinite(f.ax) && std::isfinite(f.ay) && std::isfinite(f.az) && std::isfinite(f.phi);
}

double rel_err(double ref, double val, double floor) {
  double d = std::fabs(ref);
  if (d < floor)
    d = floor;
  return std::fabs(val - ref) / d;
}

struct Stats {
  double rms = 0, p50 = 0, p95 = 0, p99 = 0, max = 0;
};

Stats stats_from_sorted(std::vector<double> v) {
  Stats s;
  if (v.empty())
    return s;
  std::sort(v.begin(), v.end());
  double sq = 0;
  for (double x : v)
    sq += x * x;
  s.rms = std::sqrt(sq / v.size());
  auto pick = [&](double q) {
    size_t i = static_cast<size_t>(q * (v.size() - 1) + 0.5);
    return v[i];
  };
  s.p50 = pick(0.50);
  s.p95 = pick(0.95);
  s.p99 = pick(0.99);
  s.max = v.back();
  return s;
}

void run_direct(const GravityBody *b, GravityField *f, int n, cudaStream_t s) {
  planetary::launch_gravity(b, f, n, s);
}

Stats force_error_stats(const GravityBody *b, const GravityField *fd, const GravityField *ft, int n,
                        double *pot_l2) {

  double sqmag = 0;
  for (int i = 0; i < n; ++i) {
    double m = fd[i].ax * fd[i].ax + fd[i].ay * fd[i].ay + fd[i].az * fd[i].az;
    sqmag += m;
  }
  double rms_ref = std::sqrt(sqmag / n);
  double floor = 1e-12 * rms_ref;

  std::vector<double> errs;
  errs.reserve(n);
  double sq_pot = 0, sq_pot_ref = 0;
  for (int i = 0; i < n; ++i) {
    double dx = ft[i].ax - fd[i].ax;
    double dy = ft[i].ay - fd[i].ay;
    double dz = ft[i].az - fd[i].az;
    double num = std::sqrt(dx * dx + dy * dy + dz * dz);
    double den = std::sqrt(fd[i].ax * fd[i].ax + fd[i].ay * fd[i].ay + fd[i].az * fd[i].az);
    if (den < floor)
      den = floor;
    errs.push_back(num / den);
    sq_pot += (ft[i].phi - fd[i].phi) * (ft[i].phi - fd[i].phi);
    sq_pot_ref += fd[i].phi * fd[i].phi;
  }
  if (pot_l2) {
    *pot_l2 = sq_pot_ref > 0 ? std::sqrt(sq_pot / sq_pot_ref) : std::sqrt(sq_pot);
  }
  return stats_from_sorted(std::move(errs));
}

void fill_random(Buffer &buf, int seed, bool clumps) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::uniform_real_distribution<double> M(0.5, 2.0);
  std::uniform_real_distribution<double> H(0.001, 0.01);
  for (int i = 0; i < buf.n; ++i) {
    double x, y, z;
    if (clumps) {

      double cx = (i % 2 == 0) ? -5.0 : 5.0;
      double cy = (i % 2 == 0) ? -3.0 : 4.0;
      double cz = (i % 2 == 0) ? 2.0 : -2.0;
      x = cx + (U(rng) - 0.5);
      y = cy + (U(rng) - 0.5);
      z = cz + (U(rng) - 0.5);
    } else {
      x = U(rng) * 2.0 - 1.0;
      y = U(rng) * 2.0 - 1.0;
      z = U(rng) * 2.0 - 1.0;
    }
    buf.bodies[i] = GravityBody{x, y, z, M(rng), H(rng)};
  }
}

int test_singleton() {
  Buffer b(1);
  b.bodies[0] = GravityBody{0, 0, 0, 1.0, 0.01};
  GravityField *ft = b.fields;
  GravityTree tree(1);
  GravityTreeOptions opt;
  opt.theta = 0.5;
  opt.quadrupole = true;
  tree.launch(b.bodies, ft, opt, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (ft[0].ax != 0.0 || ft[0].ay != 0.0 || ft[0].az != 0.0) {
    std::fprintf(stderr, "singleton: accel not zero\n");
    return 1;
  }
  if (!finite_field(ft[0])) {
    std::fprintf(stderr, "singleton: non-finite\n");
    return 1;
  }
  return 0;
}

int test_two_bodies() {
  Buffer b(2);
  b.bodies[0] = GravityBody{0, 0, 0, 1.0, 0.01};
  b.bodies[1] = GravityBody{1, 0, 0, 1.0, 0.01};
  Buffer fd(2);
  GravityTree tree(2);
  GravityTreeOptions opt;
  opt.theta = 0.0;
  opt.quadrupole = true;
  tree.launch(b.bodies, b.fields, opt, nullptr);
  run_direct(b.bodies, fd.fields, 2, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < 2; ++i) {
    double mag_d = std::sqrt(fd.fields[i].ax * fd.fields[i].ax + fd.fields[i].ay * fd.fields[i].ay +
                             fd.fields[i].az * fd.fields[i].az);
    double floor = 1e-14 * mag_d;
    if (rel_err(fd.fields[i].ax, b.fields[i].ax, floor) > 1e-14 ||
        rel_err(fd.fields[i].ay, b.fields[i].ay, floor) > 1e-14 ||
        rel_err(fd.fields[i].az, b.fields[i].az, floor) > 1e-14) {
      std::fprintf(stderr, "two_bodies: mismatch at %d\n", i);
      return 1;
    }
    if (!finite_field(b.fields[i]))
      return 1;
  }
  return 0;
}

int test_randomized_theta0() {
  const int N = 1025;
  Buffer b(N);
  fill_random(b, 12345, true);
  Buffer fd(N);
  GravityTree tree(N);
  GravityTreeOptions opt;
  opt.theta = 0.0;
  opt.quadrupole = true;
  tree.launch(b.bodies, b.fields, opt, nullptr);
  run_direct(b.bodies, fd.fields, N, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < N; ++i) {
    if (!finite_field(b.fields[i])) {
      std::fprintf(stderr, "randomized theta0: non-finite at %d\n", i);
      return 1;
    }
    double mag = std::sqrt(fd.fields[i].ax * fd.fields[i].ax + fd.fields[i].ay * fd.fields[i].ay +
                           fd.fields[i].az * fd.fields[i].az);
    double floor = 1e-12 * mag;
    if (b.fields[i].ax != fd.fields[i].ax || b.fields[i].ay != fd.fields[i].ay ||
        b.fields[i].az != fd.fields[i].az) {

      if (rel_err(fd.fields[i].ax, b.fields[i].ax, floor) > 1e-14 ||
          rel_err(fd.fields[i].ay, b.fields[i].ay, floor) > 1e-14 ||
          rel_err(fd.fields[i].az, b.fields[i].az, floor) > 1e-14) {
        std::fprintf(stderr, "randomized theta0: mismatch at %d (rel=%.3e)\n", i,
                     rel_err(fd.fields[i].ax, b.fields[i].ax, floor));
        return 1;
      }
    }
  }
  return 0;
}

int test_randomized_theta05() {
  const int N = 1025;
  Buffer b(N);
  fill_random(b, 67890, true);
  Buffer fd(N);
  GravityTree tree(N);
  GravityTreeOptions opt;
  opt.theta = 0.5;
  opt.quadrupole = true;
  tree.launch(b.bodies, b.fields, opt, nullptr);
  run_direct(b.bodies, fd.fields, N, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < N; ++i)
    if (!finite_field(b.fields[i])) {
      std::fprintf(stderr, "randomized theta05: non-finite at %d\n", i);
      return 1;
    }
  double pot_l2 = 0;
  Stats s = force_error_stats(b.bodies, fd.fields, b.fields, N, &pot_l2);
  if (s.rms > 2e-3) {
    std::fprintf(stderr, "theta=0.5 force rms %.3e > 2e-3\n", s.rms);
    return 1;
  }
  if (pot_l2 > 2e-3) {
    std::fprintf(stderr, "theta=0.5 potential L2 %.3e > 2e-3\n", pot_l2);
    return 1;
  }
  return 0;
}

int run_benchmark(int N) {
  Buffer b(N);
  fill_random(b, 424242, true);
  Buffer fd(N), fm(N), fq(N);

  GravityTree TN(N);
  GravityTreeOptions opt_m;
  opt_m.theta = 0.5;
  opt_m.quadrupole = false;
  GravityTreeOptions opt_q;
  opt_q.theta = 0.5;
  opt_q.quadrupole = true;

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  for (int w = 0; w < 3; ++w) {
    run_direct(b.bodies, fd.fields, N, stream);
    TN.launch(b.bodies, fm.fields, opt_m, stream);
    TN.launch(b.bodies, fq.fields, opt_q, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  auto timeit = [&](auto &&fn) {
    cudaEvent_t a, e;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(a, stream));
    fn();
    CUDA_CHECK(cudaEventRecord(e, stream));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, e));
    cudaEventDestroy(a);
    cudaEventDestroy(e);
    return static_cast<double>(ms);
  };

  double t_direct = timeit([&] { run_direct(b.bodies, fd.fields, N, stream); });
  double t_mono = timeit([&] { TN.launch(b.bodies, fm.fields, opt_m, stream); });
  double t_quad = timeit([&] { TN.launch(b.bodies, fq.fields, opt_q, stream); });

  CUDA_CHECK(cudaStreamSynchronize(stream));

  double pot_m = 0, pot_q = 0;
  Stats sm = force_error_stats(b.bodies, fd.fields, fm.fields, N, &pot_m);
  Stats sq = force_error_stats(b.bodies, fd.fields, fq.fields, N, &pot_q);

  std::printf("Precision: FP64\n");
  std::printf("N: %d\n", N);
  std::printf("theta: 0.5\n");
  std::printf("Direct time:   %.2f ms\n", t_direct);
  std::printf("Monopole time: %.2f ms\n", t_mono);
  std::printf("Quadrupole time: %.2f ms\n", t_quad);
  auto print_stats = [](const char *tag, const Stats &s, double pot) {
    std::printf("%s rel force L2: rms=%.3e p50=%.3e p95=%.3e p99=%.3e max=%.3e potL2=%.3e\n", tag,
                s.rms, s.p50, s.p95, s.p99, s.max, pot);
  };
  print_stats("Monopole", sm, pot_m);
  print_stats("Quadrupole", sq, pot_q);

  cudaStreamDestroy(stream);
  return 0;
}

}

int main(int argc, char **argv) {
  if (argc >= 2) {
    int N = std::atoi(argv[1]);
    if (N > 0 && N <= 100000)
      return run_benchmark(N);
    std::fprintf(stderr, "usage: %s [1..100000]\n", argv[0]);
    return 2;
  }
  if (test_singleton())
    return 1;
  if (test_two_bodies())
    return 1;
  if (test_randomized_theta0())
    return 1;
  if (test_randomized_theta05())
    return 1;
  std::printf("gravity.tree: all tests passed\n");
  return 0;
}
