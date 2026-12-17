#include "planetary/fof.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using planetary::sph::launch_fof;
using planetary::sph::Vec3;

namespace {
void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Buf {
  void *ptr = nullptr;
  size_t bytes = 0;
  explicit Buf(size_t n) : bytes(n) { check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc"); }
  ~Buf() {
    if (ptr)
      cudaFree(ptr);
  }
  Buf(const Buf &) = delete;
  Buf &operator=(const Buf &) = delete;
  template <typename T> T *as() { return static_cast<T *>(ptr); }
};

std::vector<int> cpu_fof(const std::vector<Vec3> &p, double L) {
  const int n = static_cast<int>(p.size());
  std::vector<int> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  auto uni = [&](int a, int b) {
    a = find(a);
    b = find(b);
    if (a != b)
      parent[std::max(a, b)] = std::min(a, b);
  };
  const double L2 = L * L;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      double dx = p[i].x - p[j].x, dy = p[i].y - p[j].y, dz = p[i].z - p[j].z;
      if (dx * dx + dy * dy + dz * dz < L2)
        uni(i, j);
    }
  std::vector<int> out(n);
  for (int i = 0; i < n; ++i)
    out[i] = find(i);
  return out;
}

std::vector<int> run_gpu(const std::vector<Vec3> &pos, double L) {
  const int n = static_cast<int>(pos.size());
  std::vector<int> labels(n, -1);
  if (n == 0) {
    launch_fof(nullptr, nullptr, 0, L);
    return labels;
  }
  Buf dpos(pos.size() * sizeof(Vec3));
  Buf dlab(pos.size() * sizeof(int));
  check_cuda(cudaMemcpy(dpos.ptr, pos.data(), dpos.bytes, cudaMemcpyHostToDevice), "memcpy H2D");
  launch_fof(dpos.as<Vec3>(), dlab.as<int>(), n, L);
  check_cuda(cudaDeviceSynchronize(), "sync");
  check_cuda(cudaMemcpy(labels.data(), dlab.ptr, dlab.bytes, cudaMemcpyDeviceToHost), "memcpy D2H");
  return labels;
}

bool labels_equal(const std::vector<int> &a, const std::vector<int> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i])
      return false;
  return true;
}

bool same_partition(const std::vector<int> &a, const std::vector<int> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    for (size_t j = 0; j < a.size(); ++j)
      if ((a[i] == a[j]) != (b[i] == b[j]))
        return false;
  return true;
}

bool verify(const std::vector<Vec3> &pos, const std::vector<int> &got, double L) {
  auto ref = cpu_fof(pos, L);
  if (!same_partition(got, ref)) {
    std::fprintf(stderr, "partition mismatch\n");
    return false;
  }
  const int n = static_cast<int>(pos.size());
  for (int i = 0; i < n; ++i) {
    if (got[i] < 0 || got[i] >= n) {
      std::fprintf(stderr, "label out of range\n");
      return false;
    }
    if (ref[i] != got[i]) {
    }
  }
  for (int i = 0; i < n; ++i) {
    int mn = i;
    for (int j = 0; j < n; ++j)
      if (ref[j] == ref[i])
        mn = std::min(mn, j);
    if (got[i] != mn) {
      std::fprintf(stderr, "label not min index: got %d want %d\n", got[i], mn);
      return false;
    }
  }
  return true;
}

#define REQUIRE(x)                                                                                 \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                            \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)
}

int main() {

  {
    std::vector<Vec3> chain = {{0, 0, 0},   {0.5, 0, 0}, {1.0, 0, 0}, {1.5, 0, 0},
                               {2.0, 0, 0}, {10, 0, 0},  {10.5, 0, 0}};
    std::vector<int> perm(chain.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(12345);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<Vec3> pos(chain.size());
    for (size_t i = 0; i < perm.size(); ++i)
      pos[i] = chain[perm[i]];
    auto got = run_gpu(pos, 1.0);
    REQUIRE(verify(pos, got, 1.0));
    for (std::size_t i = 0; i < got.size(); ++i)
      for (std::size_t j = 0; j < got.size(); ++j)
        REQUIRE((got[i] == got[j]) == ((perm[i] < 5) == (perm[j] < 5)));
  }

  {
    std::vector<Vec3> pos = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
    auto got = run_gpu(pos, 1.0);
    REQUIRE(verify(pos, got, 1.0));
    REQUIRE(got[0] != got[1]);
    REQUIRE(got[1] != got[2]);
    REQUIRE(got[0] != got[2]);

    std::vector<Vec3> pos2 = {{0, 0, 0}, {0.5, 0.5, 0.5}};
    auto g2 = run_gpu(pos2, 1.0);
    REQUIRE(verify(pos2, g2, 1.0));
    REQUIRE(g2[0] == g2[1]);
  }

  {
    std::vector<Vec3> pos = {{1, 2, 3}, {1, 2, 3}, {1, 2, 3}, {50, 50, 50}};
    auto got = run_gpu(pos, 0.5);
    REQUIRE(verify(pos, got, 0.5));
    REQUIRE(got[0] == 0 && got[1] == 0 && got[2] == 0);
    REQUIRE(got[3] == 3);
  }

  {
    std::vector<Vec3> pos = {{7, 7, 7}};
    auto got = run_gpu(pos, 1.0);
    REQUIRE(verify(pos, got, 1.0));
    REQUIRE(got[0] == 0);
  }

  {
    std::vector<Vec3> pos;
    std::mt19937 rng(999);
    std::uniform_real_distribution<double> u(-5.0, 5.0);
    for (int i = 0; i < 100; ++i)
      pos.push_back({u(rng), u(rng), u(rng)});
    auto a = run_gpu(pos, 1.5);
    auto b = run_gpu(pos, 1.5);
    REQUIRE(verify(pos, a, 1.5));
    REQUIRE(labels_equal(a, b));
  }

  {
    launch_fof(nullptr, nullptr, 0, 1.0);
    check_cuda(cudaDeviceSynchronize(), "sync empty");
  }
  std::printf("fof tests passed\n");
  return 0;
}
