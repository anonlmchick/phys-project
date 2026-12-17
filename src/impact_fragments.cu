#include "planetary/fof.hpp"
#include "planetary/run_view.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
using planetary::archive::Particle;
using planetary::sph::Vec3;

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

struct Fragment {
  unsigned count;
  double mass, iron, theia;
  Vec3 mx, mv;
};

struct FragmentInput {
  double mass;
  Vec3 v;
  unsigned material, body;
};

__global__ void accumulate_fragments_kernel(const std::size_t n, const Vec3 *__restrict__ positions,
                                            const FragmentInput *__restrict__ inputs,
                                            const int *__restrict__ labels,
                                            Fragment *__restrict__ out) {
  std::size_t i = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x;
  if (i >= n)
    return;

  int lbl = labels[i];

  const Vec3 p = positions[i];
  const FragmentInput in = inputs[i];

  atomicAdd(&out[lbl].count, 1u);
  atomicAdd(&out[lbl].mass, in.mass);
  if (in.material == 1u)
    atomicAdd(&out[lbl].iron, in.mass);
  if (in.body == 1u)
    atomicAdd(&out[lbl].theia, in.mass);

  atomicAdd(&out[lbl].mx.x, in.mass * p.x);
  atomicAdd(&out[lbl].mx.y, in.mass * p.y);
  atomicAdd(&out[lbl].mx.z, in.mass * p.z);

  atomicAdd(&out[lbl].mv.x, in.mass * in.v.x);
  atomicAdd(&out[lbl].mv.y, in.mass * in.v.y);
  atomicAdd(&out[lbl].mv.z, in.mass * in.v.z);
}
std::vector<Fragment> aggregate_fragments(const std::vector<Vec3> &positions,
                                          const std::vector<FragmentInput> &inputs,
                                          double link_length) {
  std::size_t n = positions.size();
  if (n == 0 || n > (std::size_t{1} << 20) || inputs.size() != n)
    return {};
  DevBuf<Vec3> d_pos(n);
  DevBuf<FragmentInput> d_in(n);
  DevBuf<int> d_labels(n);
  DevBuf<Fragment> d_out(n);
  std::vector<Fragment> out(n);
  cuda_ok(cudaMemcpy(d_pos.get(), positions.data(), n * sizeof(Vec3), cudaMemcpyHostToDevice),
          "pos H2D");
  cuda_ok(cudaMemcpy(d_in.get(), inputs.data(), n * sizeof(FragmentInput), cudaMemcpyHostToDevice),
          "in H2D");
  cuda_ok(cudaMemset(d_out.get(), 0, n * sizeof(Fragment)), "out zero");
  planetary::sph::launch_fof(d_pos.get(), d_labels.get(), static_cast<int>(n), link_length);
  const int block = 256;
  const unsigned grid = static_cast<unsigned>((n + block - 1) / block);
  accumulate_fragments_kernel<<<grid, block>>>(n, d_pos.get(), d_in.get(), d_labels.get(),
                                               d_out.get());
  cuda_ok(cudaGetLastError(), "accumulate launch");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  cuda_ok(cudaMemcpy(out.data(), d_out.get(), n * sizeof(Fragment), cudaMemcpyDeviceToHost),
          "out D2H");
  return out;
}

namespace pa = planetary::archive;

[[noreturn]] void die(std::string const &m) {
  std::cerr << "error: " << m << "\n";
  std::exit(1);
}

double parse_double(char const *s, char const *what) {
  double v = 0;
  auto r = std::from_chars(s, s + std::strlen(s), v);
  if (r.ec != std::errc() || *r.ptr != '\0' || !std::isfinite(v))
    die(std::string("invalid ") + what + ": " + s);
  return v;
}
}

int main(int argc, char **argv) try {
  if (argc < 3 || argc > 4)
    die("usage: planetary_impact_fragments RUN FRAME_INDEX [LINK_SCALE]");
  std::string path = argv[1];
  unsigned long long fi = 0;
  {
    auto r = std::from_chars(argv[2], argv[2] + std::strlen(argv[2]), fi);
    if (r.ec != std::errc() || *r.ptr != '\0')
      die(std::string("invalid frame index: ") + argv[2]);
  }
  double link_scale = 1.0;
  if (argc == 4)
    link_scale = parse_double(argv[3], "link scale");
  if (!(link_scale > 0))
    die("link scale must be positive");

  pa::Manifest m = pa::verify_run(path);
  if (fi >= m.frames.size())
    die("frame index out of range");
  pa::Frame f = pa::load_verified_frame(path, m.frames[fi]);

  if (m.model_version != "experimental-unrelaxed-v1" &&
      m.model_version != "experimental-staggered-shells-v2")
    die("unsupported model_version: " + m.model_version);

  std::vector<Particle const *> active;
  active.reserve(f.particles.size());
  double hsum = 0;
  for (auto const &p : f.particles) {
    if (!p.active)
      continue;
    if (!std::isfinite(p.mass) || !(p.mass > 0))
      die("invalid active mass");
    if (!std::isfinite(p.h) || !(p.h > 0))
      die("invalid active h");
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(p.x[k]) || !std::isfinite(p.v[k]))
        die("non-finite active kinematics");
    }
    if (p.body != 0 && p.body != 1)
      die("unexpected active body index");
    hsum += p.h;
    active.push_back(&p);
  }
  if (active.empty())
    die("no active particles");
  if (active.size() > (1u << 20))
    die("too many active particles");
  double link_length = link_scale * (hsum / static_cast<double>(active.size()));
  if (!std::isfinite(link_length) || !(link_length > 0))
    die("invalid link length");

  std::vector<Vec3> xs;
  std::vector<FragmentInput> in;
  xs.reserve(active.size());
  in.reserve(active.size());
  for (size_t i = 0; i < active.size(); ++i) {
    auto const &p = *active[i];
    xs.push_back(Vec3{p.x[0], p.x[1], p.x[2]});
    in.push_back(FragmentInput{p.mass, Vec3{p.v[0], p.v[1], p.v[2]}, p.material, p.body});
  }
  std::vector<Fragment> frags = aggregate_fragments(xs, in, link_length);

  std::vector<size_t> roots;
  double total_mass = 0.0, sum_inputs = 0.0;
  for (size_t i = 0; i < frags.size(); ++i) {
    if (frags[i].count == 0)
      continue;
    roots.push_back(i);
    const Fragment &f = frags[i];
    if (!std::isfinite(f.mass) || !(f.mass > 0.0))
      die("bad fragment mass");
    if (!std::isfinite(f.iron) || !std::isfinite(f.theia))
      die("bad fraction");
    if (!std::isfinite(f.mx.x) || !std::isfinite(f.mx.y) || !std::isfinite(f.mx.z) ||
        !std::isfinite(f.mv.x) || !std::isfinite(f.mv.y) || !std::isfinite(f.mv.z))
      die("bad moment");
    total_mass += f.mass;
  }
  for (const auto &x : in)
    sum_inputs += x.mass;
  if (std::abs(total_mass - sum_inputs) >
      1e-10 * std::max(std::abs(total_mass), std::abs(sum_inputs)))
    die("mass mismatch");
  std::stable_sort(roots.begin(), roots.end(),
                   [&](size_t a, size_t b) { return frags[a].mass > frags[b].mass; });
  std::cout.imbue(std::locale::classic());
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  std::cout << "step,time_s,link_length_m,root_particle_id,count,mass_kg,"
               "iron_mass_fraction,theia_mass_fraction,com_x_m,com_y_m,com_z_m,"
               "vx_m_s,vy_m_s,vz_m_s\n";
  for (size_t idx : roots) {
    const Fragment &g = frags[idx];
    double m = g.mass;
    std::cout << f.step << ',' << f.time << ',' << link_length << ',' << active[idx]->id << ','
              << g.count << ',' << m << ',' << (g.iron / m) << ',' << (g.theia / m) << ','
              << (g.mx.x / m) << ',' << (g.mx.y / m) << ',' << (g.mx.z / m) << ',' << (g.mv.x / m)
              << ',' << (g.mv.y / m) << ',' << (g.mv.z / m) << '\n';
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "planetary_impact_fragments: %s\n", e.what());
  return 1;
}
