#include "planetary/gravity_tree.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace planetary {
namespace {

template <class T> struct DevBuf {
  T *ptr = nullptr;
  DevBuf() = default;
  explicit DevBuf(std::size_t n) {
    if (n == 0)
      return;
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T));
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(e));
  }
  ~DevBuf() {
    if (ptr)
      cudaFree(ptr);
  }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
  DevBuf(DevBuf &&o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  DevBuf &operator=(DevBuf &&o) noexcept {
    if (this != &o) {
      if (ptr)
        cudaFree(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  T *get() const { return ptr; }
};

void cuda_ok(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct TreeNode {
  double mass, x, y, z, h, hmin, hmax, radius;
  double xx, xy, xz, yy, yz, zz;
};

__device__ inline void zeroNode(TreeNode &t) {
  t.mass = t.x = t.y = t.z = t.h = 0.0;
  t.hmin = 1e300;
  t.hmax = -1e300;
  t.radius = 0.0;
  t.xx = t.xy = t.xz = t.yy = t.yz = t.zz = 0.0;
}

__global__ void make_tree_leaves(const GravityBody *bodies, const int *order, TreeNode *nodes,
                                 int n, int leaf_count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= leaf_count)
    return;
  TreeNode &t = nodes[leaf_count + i];
  if (i >= n) {
    zeroNode(t);
    return;
  }
  const GravityBody &b = bodies[order[i]];
  t.mass = b.mass;
  t.x = b.x;
  t.y = b.y;
  t.z = b.z;
  t.h = b.h;
  t.hmin = t.hmax = b.h;
  t.radius = 0.0;
  t.xx = t.xy = t.xz = t.yy = t.yz = t.zz = 0.0;
}

__global__ void combine_tree_level(TreeNode *nodes, int level_begin) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= level_begin)
    return;
  int node = level_begin + i;
  TreeNode &c = nodes[node];
  const TreeNode &a = nodes[2 * node];
  const TreeNode &b = nodes[2 * node + 1];
  if (a.mass == 0) {
    c = b;
    return;
  }
  if (b.mass == 0) {
    c = a;
    return;
  }
  double ma = a.mass, mb = b.mass, m = ma + mb;
  if (m == 0.0) {
    zeroNode(c);
    return;
  }
  double wb = mb / m;
  c.mass = m;
  c.x = a.x + (b.x - a.x) * wb;
  c.y = a.y + (b.y - a.y) * wb;
  c.z = a.z + (b.z - a.z) * wb;
  c.h = (a.h * ma + b.h * mb) / m;
  c.hmin = a.hmin < b.hmin ? a.hmin : b.hmin;
  c.hmax = a.hmax > b.hmax ? a.hmax : b.hmax;
  double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  double k = ma * (mb / m);
  c.xx = a.xx + b.xx + k * dx * dx;
  c.xy = a.xy + b.xy + k * dx * dy;
  c.xz = a.xz + b.xz + k * dx * dz;
  c.yy = a.yy + b.yy + k * dy * dy;
  c.yz = a.yz + b.yz + k * dy * dz;
  c.zz = a.zz + b.zz + k * dz * dz;
  double da = (a.x - c.x) * (a.x - c.x) + (a.y - c.y) * (a.y - c.y) + (a.z - c.z) * (a.z - c.z);
  double db = (b.x - c.x) * (b.x - c.x) + (b.y - c.y) * (b.y - c.y) + (b.z - c.z) * (b.z - c.z);
  double ra = a.radius + sqrt(da);
  double rb = b.radius + sqrt(db);
  c.radius = ra > rb ? ra : rb;
}

struct TreeBounds {
  double minx, miny, minz, maxx, maxy, maxz;
};

__global__ void tree_bounds(const GravityBody *bodies, int n, TreeBounds *out) {
  __shared__ double smin[6][256];
  int tid = threadIdx.x, gtid = blockIdx.x * blockDim.x + tid;
  double lx0 = 1e300, ly0 = 1e300, lz0 = 1e300;
  double lx1 = -1e300, ly1 = -1e300, lz1 = -1e300;
  for (int i = gtid; i < n; i += blockDim.x) {
    double x = bodies[i].x, y = bodies[i].y, z = bodies[i].z;
    lx0 = fmin(lx0, x);
    ly0 = fmin(ly0, y);
    lz0 = fmin(lz0, z);
    lx1 = fmax(lx1, x);
    ly1 = fmax(ly1, y);
    lz1 = fmax(lz1, z);
  }
  smin[0][tid] = lx0;
  smin[1][tid] = ly0;
  smin[2][tid] = lz0;
  smin[3][tid] = -lx1;
  smin[4][tid] = -ly1;
  smin[5][tid] = -lz1;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      for (int k = 0; k < 6; ++k)
        smin[k][tid] = fmin(smin[k][tid], smin[k][tid + s]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    out[0].minx = fmin(smin[0][0], bodies[0].x);
    out[0].miny = fmin(smin[1][0], bodies[0].y);
    out[0].minz = fmin(smin[2][0], bodies[0].z);
    out[0].maxx = fmax(-smin[3][0], bodies[0].x);
    out[0].maxy = fmax(-smin[4][0], bodies[0].y);
    out[0].maxz = fmax(-smin[5][0], bodies[0].z);
  }
}

__global__ void tree_keys(const GravityBody *bodies, const TreeBounds *bounds, std::uint64_t *keys,
                          int *order, int n) {
  int tid = threadIdx.x, gtid = blockIdx.x * blockDim.x + tid;
  if (gtid >= n)
    return;
  TreeBounds b = bounds[0];
  double ext = b.maxx - b.minx;
  double ey = b.maxy - b.miny, ez = b.maxz - b.minz;
  if (ey > ext)
    ext = ey;
  if (ez > ext)
    ext = ez;
  const double S = 2097151.0;
  double inv = (ext > 0.0) ? (S / ext) : 0.0;
  double fx = (b.maxx - b.minx > 0.0) ? (bodies[gtid].x - b.minx) * inv : 0.0;
  double fy = (b.maxy - b.miny > 0.0) ? (bodies[gtid].y - b.miny) * inv : 0.0;
  double fz = (b.maxz - b.minz > 0.0) ? (bodies[gtid].z - b.minz) * inv : 0.0;
  fx = fmin(fmax(fx, 0.0), S);
  fy = fmin(fmax(fy, 0.0), S);
  fz = fmin(fmax(fz, 0.0), S);
  unsigned int ix = (unsigned int)fx, iy = (unsigned int)fy, iz = (unsigned int)fz;
  if (ix > 2097151u)
    ix = 2097151u;
  if (iy > 2097151u)
    iy = 2097151u;
  if (iz > 2097151u)
    iz = 2097151u;
  std::uint64_t k = 0;
  for (int bit = 0; bit < 21; ++bit) {
    std::uint64_t kx = (std::uint64_t)((ix >> bit) & 1u);
    std::uint64_t ky = (std::uint64_t)((iy >> bit) & 1u);
    std::uint64_t kz = (std::uint64_t)((iz >> bit) & 1u);
    k |= kx << (3 * bit);
    k |= ky << (3 * bit + 1);
    k |= kz << (3 * bit + 2);
  }
  keys[gtid] = k;
  order[gtid] = gtid;
}

__global__ void traverse_tree(const GravityBody *b, const int *order, const TreeNode *nodes,
                              GravityField *out, int n, int leaf_count, double theta,
                              bool quadrupole) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int target = order[i];
  const GravityBody t = b[target];
  double ax = 0.0, ay = 0.0, az = 0.0, phi = 0.0;
  struct {
    int node, lo, hi;
  } stack[32];
  int sp = 0;
  stack[sp++] = {1, 0, leaf_count};
  while (sp > 0) {
    int node = stack[--sp].node, lo = stack[sp].lo, hi = stack[sp].hi;
    const TreeNode &nd = nodes[node];
    if (nd.mass == 0.0)
      continue;
    const bool leaf = hi - lo == 1;
    if (leaf && i == lo)
      continue;
    const bool contains_target = i >= lo && i < hi;
    double dx = t.x - nd.x, dy = t.y - nd.y, dz = t.z - nd.z;
    double r2 = dx * dx + dy * dy + dz * dz;
    double r = sqrt(r2);
    double eps = 0.25 * (t.h + nd.h);
    bool accept = false;
    if (!leaf && !contains_target) {
      if (2.0 * nd.radius < theta * r && 0.25 * (nd.hmax - nd.hmin) < 0.25 * theta * r)
        accept = true;
    }
    if (accept) {
      double w = 1.0 / sqrt(r2 + eps * eps);
      double w3 = w * w * w, w5 = w3 * w * w, w7 = w5 * w * w;
      double mw = nd.mass * w;
      phi -= gravitational_constant * mw;
      double g = -gravitational_constant * mw * w * w;
      ax += g * dx;
      ay += g * dy;
      az += g * dz;
      if (quadrupole && hi - lo > 1) {
        double sxx = nd.xx, sxy = nd.xy, sxz = nd.xz, syy = nd.yy, syz = nd.yz, szz = nd.zz;
        double tr = sxx + syy + szz;
        double dsx = sxx * dx + sxy * dy + sxz * dz;
        double dsy = sxy * dx + syy * dy + syz * dz;
        double dsz = sxz * dx + syz * dy + szz * dz;
        double dSd = dx * dsx + dy * dsy + dz * dsz;
        phi -= gravitational_constant * (1.5 * dSd * w5 - 0.5 * tr * w3);
        double gc = gravitational_constant;
        ax += gc * (3.0 * dsx * w5 - 7.5 * dSd * dx * w7 + 1.5 * tr * dx * w5);
        ay += gc * (3.0 * dsy * w5 - 7.5 * dSd * dy * w7 + 1.5 * tr * dy * w5);
        az += gc * (3.0 * dsz * w5 - 7.5 * dSd * dz * w7 + 1.5 * tr * dz * w5);
      }
    } else {
      if (leaf) {
        double w = 1.0 / sqrt(r2 + eps * eps);
        double mw = nd.mass * w;
        phi -= gravitational_constant * mw;
        double g = -gravitational_constant * mw * w * w;
        ax += g * dx;
        ay += g * dy;
        az += g * dz;
      } else {
        int mid = (lo + hi) >> 1;
        stack[sp++] = {node * 2 + 1, mid, hi};
        stack[sp++] = {node * 2, lo, mid};
      }
    }
  }
  out[target].phi = phi;
  out[target].ax = ax;
  out[target].ay = ay;
  out[target].az = az;
}

void run_tree(int n, int leaf_count, TreeNode *nodes, TreeBounds *bounds, std::uint64_t *keys,
              std::uint64_t *sorted_keys, int *indexes, int *sorted_indexes, void *scratch,
              std::size_t scratch_size, const GravityBody *bodies, GravityField *fields,
              GravityTreeOptions options, cudaStream_t stream) {
  if (!bodies || !fields || !(options.theta >= 0.0 && options.theta <= 1.0))
    throw std::invalid_argument("invalid argument");
  if (options.theta == 0.0) {
    launch_gravity(bodies, fields, n, stream);
    return;
  }
  int blocks = (n + 255) / 256;
  tree_bounds<<<1, 256, 0, stream>>>(bodies, n, bounds);
  cuda_ok(cudaGetLastError(), "tree_bounds");
  tree_keys<<<blocks, 256, 0, stream>>>(bodies, bounds, keys, indexes, n);
  cuda_ok(cudaGetLastError(), "tree_keys");
  cuda_ok(cub::DeviceRadixSort::SortPairs(scratch, scratch_size, keys, sorted_keys, indexes,
                                          sorted_indexes, n, 0, 63, stream),
          "radix sort");
  make_tree_leaves<<<(leaf_count + 255) / 256, 256, 0, stream>>>(bodies, sorted_indexes, nodes, n,
                                                                 leaf_count);
  cuda_ok(cudaGetLastError(), "make_tree_leaves");
  for (int level = leaf_count / 2; level != 0; level /= 2) {
    combine_tree_level<<<(level + 255) / 256, 256, 0, stream>>>(nodes, level);
    cuda_ok(cudaGetLastError(), "combine_tree_level");
  }
  traverse_tree<<<blocks, 256, 0, stream>>>(bodies, sorted_indexes, nodes, fields, n, leaf_count,
                                            options.theta, options.quadrupole);
  cuda_ok(cudaGetLastError(), "traverse_tree");
}

}

struct GravityTree::Impl {
  const int n;
  const int leaf_count;
  DevBuf<TreeNode> nodes;
  DevBuf<TreeBounds> bounds;
  DevBuf<std::uint64_t> keys;
  DevBuf<std::uint64_t> sorted_keys;
  DevBuf<int> indexes;
  DevBuf<int> sorted_indexes;
  size_t scratch_size = 0;
  std::unique_ptr<DevBuf<std::byte>> scratch;

  explicit Impl(int count)
      : n(count), leaf_count(static_cast<int>(std::bit_ceil(static_cast<unsigned>(count)))),
        nodes(static_cast<size_t>(2) * static_cast<size_t>(leaf_count)), bounds(1),
        keys(static_cast<size_t>(count)), sorted_keys(static_cast<size_t>(count)),
        indexes(static_cast<size_t>(count)), sorted_indexes(static_cast<size_t>(count)) {
    cuda_ok(cub::DeviceRadixSort::SortPairs(nullptr, scratch_size, keys.get(), sorted_keys.get(),
                                            indexes.get(), sorted_indexes.get(), n, 0, 63),
            "sort sizing");
    scratch = std::make_unique<DevBuf<std::byte>>(scratch_size);
  }
};

GravityTree::GravityTree(int count) {
  if (count < 1 || count > (1 << 20)) {
    throw std::invalid_argument("GravityTree: count must be in [1, 2^20]");
  }
  impl_ = std::make_unique<Impl>(count);
}

GravityTree::~GravityTree() = default;

void GravityTree::launch(const GravityBody *bodies, GravityField *fields,
                         GravityTreeOptions options, cudaStream_t stream) {
  run_tree(impl_->n, impl_->leaf_count, impl_->nodes.get(), impl_->bounds.get(), impl_->keys.get(),
           impl_->sorted_keys.get(), impl_->indexes.get(), impl_->sorted_indexes.get(),
           impl_->scratch->get(), impl_->scratch_size, bodies, fields, options, stream);
}

}
