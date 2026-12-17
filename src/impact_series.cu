#include <algorithm>
#include <bit>
#include <chrono>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <planetary/artifact_io.hpp>
#include <planetary/gravity.hpp>
#include <planetary/impact_seed.hpp>
#include <planetary/materials.hpp>
#include <planetary/pair_graph.hpp>
#include <planetary/run_writer.hpp>
#include <planetary/sph_pair.hpp>
#include <stdexcept>
#include <string>
#include <vector>
using namespace planetary;
using namespace planetary::sph;
using namespace planetary::impact;
namespace ar = planetary::archive;
using V = Vec3;
using U = unsigned long long;
constexpr int width = 2048;
constexpr int B = 128;
constexpr double omega = .08;
constexpr double G0 = 6.674e-11;
constexpr double H = 8.;
constexpr double cadence = 120.;
constexpr double htol = 1e-10;
void ck(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> T *alloc(size_t n) {
  T *r;
  ck(cudaMallocManaged(&r, n * sizeof(T)));
  return r;
}
struct Control {
  U dt;
  int rebuild, fail;
  U floors, acoustic, limited, evals, full, overflows;
  double removedWork;
};
struct State {
  int n;
  double4 *x, *v, *vh, *start;
  double *h, *eta, *eps, *rho, *c, *P, *div, *loss, *gain, *factor;
  float4 *xyz;
  V *grav, *pair;
  double *potential, *bond;
  int *list, *offset;
  PairLink *links;
  eos::Tillotson *mat;
  Control *s;
};
__host__ __device__ V xyz(double4 p) { return {p.x, p.y, p.z}; }
__host__ __device__ double4 pack(V a, double b) { return make_double4(a.x, a.y, a.z, b); }
__device__ double reduceSum(double v) {
#pragma unroll
  for (int j = 16; j; j >>= 1)
    v += __shfl_down_sync(0xffffffff, v, j);
  return __shfl_sync(0xffffffff, v, 0);
}
__device__ V sumv(V a) { return {reduceSum(a.x), reduceSum(a.y), reduceSum(a.z)}; }
__device__ double maxW(double v) {
#pragma unroll
  for (int j = 16; j; j >>= 1)
    v = fmax(v, __shfl_down_sync(0xffffffff, v, j));
  return __shfl_sync(0xffffffff, v, 0);
}
__device__ void error(State d, int e) { atomicOr(&d.s->fail, e); }
__global__ void gravity(State d) {

  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  auto pi = d.x[i];
  double ei = d.eps[i];
  double ax = 0, ay = 0, az = 0, phi = 0;
  for (int j = l; j < d.n; j += 32) {
    auto pj = d.x[j];
    double dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
    double ep = .25 * (ei + d.eps[j]);
    double r2 = dx * dx + dy * dy + dz * dz + ep * ep;
    double r = rsqrt(r2);
    r *= 1.5 - .5 * r2 * r * r;
    double p = (i == j ? 0. : pj.w) * r, f = p * r * r;
    ax += f * dx;
    ay += f * dy;
    az += f * dz;
    phi -= p;
  }
  V a = sumv({ax, ay, az});
  phi = reduceSum(phi);
  if (!l) {
    d.grav[i] = a * G0;
    d.potential[i] = G0 * phi;
  }
}
__global__ void gkick(State d, double delta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < d.n) {
    auto v = d.v[i];
    d.v[i] = pack(xyz(v) + d.grav[i] * delta, v.w);
  }
}
__global__ void moved(State d) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.n)
    return;
  double4 p = d.x[i];
  double h = d.h[i];
  if (!(isfinite(p.x + p.y + p.z + h) && h > 0))
    error(d, 1);
  d.xyz[i] = make_float4(p.x, p.y, p.z, h);
  double4 q = d.start[i];
  if (!(q.w > 0.) || h > 1.07 * q.w || (xyz(p) - xyz(q)).norm2() > .0081 * q.w * q.w)
    atomicExch(&d.s->rebuild, 1);
}
__global__ void candidates(State d) {
  if (!d.s->rebuild)
    return;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  float4 pi = d.xyz[i];
  int count = 0;
  int *row = d.list + i * width;

  float guard = 2.e-6f * (fabsf(pi.x) + fabsf(pi.y) + fabsf(pi.z));
  for (int k = 0; k < d.n; k += 32) {
    int j = k + l;
    float4 pj = d.xyz[j < d.n ? j : 0];
    float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
    float rr = 2.60f * fmaxf(pi.w, pj.w) + guard;
    unsigned bits = __ballot_sync(0xffffffff, j < d.n && dx * dx + dy * dy + dz * dz < rr * rr);
    int off = count + 1 + __popc(bits & ((1u << l) - 1u));
    if ((bits & (1u << l)) && off < width)
      row[off] = j;
    count += __popc(bits);
    if (count >= width)
      break;
  }
  if (!l) {
    row[0] = count >= width ? -1 : count;
    d.start[i] = pack(xyz(d.x[i]), d.h[i]);
    if (count >= width)
      atomicAdd(&d.s->overflows, 1ULL);
  }
}
__global__ void clearRebuild(State d) { d.s->rebuild = 0; }
__global__ void density(State d) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  double4 pi = d.x[i];
  double h0 = d.h[i], h = h0;
  const double target = M_PI * d.eta[i] * d.eta[i] * d.eta[i] * pi.w;
  double lo = 0, hi = 1.e20;
  int *row = d.list + i * width;
  for (int iter = 0; iter < 80; iter++) {
    bool local = (h <= 1.12 * h0 && row[0] >= 0);
    int count = local ? row[0] : d.n;
    double val = 0, slope = 0;
    for (int k = l; k < count; k += 32) {
      int j = local ? row[1 + k] : k;
      auto pj = d.x[j];
      V dx = xyz(pi) - xyz(pj);
      double r2 = dx.norm2();
      if (r2 < 4 * h * h) {
        double q = sqrt(r2) / h;
        val += pj.w * cubic_spline_value(q);
        slope -= pj.w * q * cubic_spline_derivative(q);
      }
    }
    val = reduceSum(val);
    slope = reduceSum(slope);
    double diff = val - target;
    if (fabs(diff) < htol * target) {
      if (!l) {
        d.h[i] = h;
        d.rho[i] = val / (M_PI * h * h * h);
        if (h > 1.12 * h0) {
          atomicExch(&d.s->rebuild, 1);
          atomicAdd(&d.s->full, 1ULL);
        }
      }
      return;
    }
    if (diff < 0)
      lo = h;
    else
      hi = h;
    double next = slope > 0 ? h * (1. - diff / slope) : 0.;
    if (!(next > lo && next < hi))
      next = hi >= 1.e19 ? 2 * h : .5 * (hi + lo);
    h = fmin(2 * h, fmax(.5 * h, next));
  }
  if (!l)
    error(d, 2);
}
__global__ void primitive(State d) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.n)
    return;
  auto m = d.mat[i];
  double rho = d.rho[i], u = d.v[i].w;
  auto e = eos::evaluate(m, rho, u);
  if (e.flags & 1u || !(u >= 0.) || !isfinite(u + rho + e.pressure))
    error(d, 4);
  if (e.flags & 2u)
    atomicAdd(&d.s->floors, 1ULL);

  if (e.flags & 4u || !(e.sound_speed_sq > 0.)) {
    e.sound_speed_sq = m.A / m.rho0;
    atomicAdd(&d.s->acoustic, 1ULL);
  }
  d.P[i] = e.pressure;
  d.c[i] = sqrt(e.sound_speed_sq);
}
__global__ void bonds(State d) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  V a{};
  double phi = 0;
  V p = xyz(d.x[i]);
  for (int k = d.offset[i] + l; k < d.offset[i + 1]; k += 32) {
    PairLink edge = d.links[k];
    V dx = xyz(d.x[edge.index]) - p;
    double r = sqrt(dx.norm2());
    if (r > 0)
      a = a + dx * (link_acceleration(r, edge) / r);
    phi += .5 * link_potential(r, edge);
  }
  a = sumv(a);
  phi = reduceSum(phi);
  if (!l) {
    d.pair[i] = a;
    d.bond[i] = phi;
  }
}
__global__ void gradients(State d) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  const int *row = d.list + i * width;
  int count = row[0] < 0 ? d.n : row[0];
  V x = xyz(d.x[i]), v = xyz(d.v[i]), curl{};
  double div = 0, h = d.h[i], rho = d.rho[i];
  for (int k = l; k < count; k += 32) {
    int j = row[0] < 0 ? k : row[1 + k];
    V dx = x - xyz(d.x[j]);
    if (j == i || dx.norm2() >= 4 * h * h)
      continue;
    V g = cubic_spline(dx, h).gradient * (d.x[j].w / rho), dv = xyz(d.v[j]) - v;
    div += g.dot(dv);
    curl = curl + V{g.y * dv.z - g.z * dv.y, g.z * dv.x - g.x * dv.z, g.x * dv.y - g.y * dv.x};
  }
  div = reduceSum(div);
  curl = sumv(curl);
  if (!l)
    d.div[i] = fabs(div) / (fabs(div) + curl.norm() + 1.e-4 * d.c[i] / h);
}
struct Partial {
  V a;
  double du;
};
struct Flux {
  V a;
  double du;
  double mu;
};
__device__ Flux flux(State d, int i, int j, V dx, double r2, double hi, double hj) {
  V dv = xyz(d.v[i]) - xyz(d.v[j]);
  double vdot = dx.dot(dv);
  double pi = 0, mu = 0, ri = d.rho[i], rj = d.rho[j];
  if (vdot < 0) {
    double h = .5 * (hi + hj);
    mu = -h * vdot / (r2 + .01 * h * h);
    pi = (.5 * (d.c[i] + d.c[j]) + 2. * mu) * mu * (d.div[i] + d.div[j]) / (ri + rj);
  }
  double pressure = d.P[i] / (ri * ri) + d.P[j] / (rj * rj) + pi;
  double r = sqrt(r2);
  double hi2 = hi * hi, hj2 = hj * hj;
  double grad = .5 *
                (cubic_spline_derivative(r / hi) / (hi2 * hi2) +
                 cubic_spline_derivative(r / hj) / (hj2 * hj2)) /
                (M_PI * r);
  double a = -d.x[j].w * pressure * grad;
  return {dx * a, -.5 * a * vdot, mu};
}
__global__ void rates(State d, Partial *f, bool second, double step) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  const int *row = d.list + i * width;
  int count = row[0] < 0 ? d.n : row[0];
  V x = xyz(d.x[i]), a{};
  double hi = d.h[i], gain = 0, loss = 0, mu = 0;
  for (int k = l; k < count; k += 32) {
    int j = row[0] < 0 ? k : row[1 + k];
    V dx = x - xyz(d.x[j]);
    double r2 = dx.norm2(), hj = d.h[j];
    if (i == j || r2 == 0. || r2 >= 4 * fmax(hi, hj) * fmax(hi, hj))
      continue;
    Flux p = flux(d, i, j, dx, r2, hi, hj);
    a = a + p.a;
    if (p.du < 0)
      loss -= p.du;
    else
      gain += p.du;
    mu = fmax(mu, p.mu);
  }
  a = sumv(a);
  gain = reduceSum(gain);
  loss = reduceSum(loss);
  mu = maxW(mu);
  if (!l) {
    a = a + d.pair[i];
    f[i] = {a, gain - loss};
    d.loss[i] = loss;
    d.gain[i] = gain;
    if (!isfinite(gain + loss + a.norm2() + mu))
      error(d, 8);
    if (!second) {
      double dt = .30 * hi / (2.2 * d.c[i] + 2.4 * mu);
      double g = (a + d.grav[i]).norm();
      if (g > 0.)
        dt = fmin(dt, .25 * sqrt(hi / g));
      if (gain > loss)
        dt = fmin(dt, .1 * fmax(5.e6, d.v[i].w) / (gain - loss));
      if (!(dt > 0.))
        error(d, 16);
      atomicMin(&d.s->dt, static_cast<U>(__double_as_longlong(dt)));
    }
  }
}
__global__ void limit(State d, Partial *f, double dt, bool second) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.n)
    return;
  double span = second ? .5 * dt : dt;
  double budget = second ? d.vh[i].w : d.v[i].w;
  double loss = d.loss[i], gain = d.gain[i];
  double frac = 1.;
  if (loss > 0. && span * (loss - gain) > .999 * budget) {
    frac = fmin(1., .999 * (budget / span + gain) / loss);
    atomicAdd(&d.s->limited, 1ULL);
  }
  d.factor[i] = frac;
}

__global__ void restrictFlux(State d, Partial *f, double dt, bool second) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (i >= d.n)
    return;
  const int *row = d.list + i * width;
  int count = row[0] < 0 ? d.n : row[0];
  V x = xyz(d.x[i]), a{};
  double hi = d.h[i], work = 0, spent = 0;
  for (int k = l; k < count; k += 32) {
    int j = row[0] < 0 ? k : row[1 + k];
    double w = fmin(d.factor[i], d.factor[j]);
    if (i == j || (w == 1. && d.factor[i] == 1.))
      continue;
    V dx = x - xyz(d.x[j]);
    double r2 = dx.norm2(), hj = d.h[j];
    if (r2 == 0. || r2 >= 4 * fmax(hi, hj) * fmax(hi, hj))
      continue;
    Flux p = flux(d, i, j, dx, r2, hi, hj);
    if (p.du < 0) {
      a = a + p.a * (w - 1.);
      work += p.du * (w - 1.);
      spent -= p.du * w;
    }
  }
  a = sumv(a);
  work = reduceSum(work);
  spent = reduceSum(spent);
  if (!l) {
    f[i].a = f[i].a + a;
    f[i].du = d.factor[i] < 1. ? d.gain[i] - spent : f[i].du + work;
    if (work > 0.)
      atomicAdd(&d.s->removedWork, .5 * dt * d.x[i].w * work);
  }
}
__global__ void advance(State d, const Partial *f, double dt, bool second) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.n)
    return;
  auto v = second ? d.vh[i] : d.v[i];
  V vel = xyz(v) + f[i].a * (.5 * dt);
  double u = v.w + .5 * dt * f[i].du;
  if (!second) {
    d.x[i] = pack(xyz(d.x[i]) + vel * dt, d.x[i].w);
    d.vh[i] = pack(vel, u);
    vel = vel + f[i].a * (.5 * dt);
    u += .5 * dt * f[i].du;
  }
  if (u < 0 || !isfinite(u + vel.norm2())) {
    if (atomicOr(&d.s->fail, 32) == 0)
      printf("invalid kick i=%d second=%d u=%.17g budget=%.17g du=%.17g "
             "gain=%.17g loss=%.17g factor=%.17g dt=%.17g\n",
             i, (int)second, u, v.w, f[i].du, d.gain[i], d.loss[i], d.factor[i], dt);
  }
  d.v[i] = pack(vel, u);
}
struct Host {
  State d{};
  Partial *f;
  int blocks, warps;
  explicit Host(const ImpactSeed &seed) {
    int n = d.n = seed.particles.size();
    blocks = (n + B - 1) / B;
    warps = (n * 32 + B - 1) / B;
    d.s = alloc<Control>(1);
    *d.s = {};
    d.x = alloc<double4>(n);
    d.v = alloc<double4>(n);
    d.vh = alloc<double4>(n);
    d.start = alloc<double4>(n);
    d.h = alloc<double>(n);
    d.eta = alloc<double>(n);
    d.eps = alloc<double>(n);
    d.rho = alloc<double>(n);
    d.c = alloc<double>(n);
    d.P = alloc<double>(n);
    d.div = alloc<double>(n);
    d.loss = alloc<double>(n);
    d.gain = alloc<double>(n);
    d.factor = alloc<double>(n);
    d.xyz = alloc<float4>(n);
    d.grav = alloc<V>(n);
    d.pair = alloc<V>(n);
    d.potential = alloc<double>(n);
    d.bond = alloc<double>(n);
    d.list = alloc<int>(n * width);
    d.mat = alloc<eos::Tillotson>(n);
    f = alloc<Partial>(n);
    std::vector<DensityInput> ref(n);
    for (int i = 0; i < n; i++) {
      auto &p = seed.particles[i];
      d.x[i] = make_double4(p.position[0], p.position[1], p.position[2], p.mass);
      d.v[i] = make_double4(p.velocity[0], p.velocity[1], p.velocity[2], p.internal_energy);
      d.start[i] = {};
      d.h[i] = d.eps[i] = p.h;
      d.eta[i] = p.eta_override;
      if (d.eta[i] <= .683)
        throw std::runtime_error("invalid eta");
      d.mat[i] = find_material(p.material)->eos;
      ref[i] = {xyz(d.x[i]), p.mass, p.h};
    }
    auto graph = make_pair_graph(ref, seed.earth_count, omega);
    d.offset = alloc<int>(graph.offsets.size());
    d.links = alloc<PairLink>(graph.edges.size());
    std::copy(graph.offsets.begin(), graph.offsets.end(), d.offset);
    std::copy(graph.edges.begin(), graph.edges.end(), d.links);
  }
  void check() {
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    if (d.s->fail)
      throw std::runtime_error("stage error " + std::to_string(d.s->fail));
  }
  void position() {
    moved<<<blocks, B>>>(d);
    candidates<<<warps, B>>>(d);
    clearRebuild<<<1, 1>>>(d);
    density<<<warps, B>>>(d);
    moved<<<blocks, B>>>(d);
    candidates<<<warps, B>>>(d);
    clearRebuild<<<1, 1>>>(d);
    bonds<<<warps, B>>>(d);
  }
  void kick(double &dt, bool second) {
    primitive<<<blocks, B>>>(d);
    gradients<<<warps, B>>>(d);
    rates<<<warps, B>>>(d, f, second, dt);
    if (!second) {
      check();
      dt = std::min(dt, std::bit_cast<double>(d.s->dt));
      if (!(dt > 1e-8))
        throw std::runtime_error("timestep collapse");
    }
    limit<<<blocks, B>>>(d, f, dt, second);
    restrictFlux<<<warps, B>>>(d, f, dt, second);
    advance<<<blocks, B>>>(d, f, dt, second);
  }
};
void record(Host &s, const ImpactSeed &seed, ar::RunWriter &writer, double t, U iter,
            std::ofstream &csv, std::optional<double> &hit, double dt) {
  s.check();
  auto d = s.d;
  ar::Frame frame{};
  frame.step = iter;
  frame.time = t;
  long double m = 0, k = 0, u = 0, w = 0, q = 0, P[3]{}, L[3]{}, com[2][3]{}, vel[2][3]{},
              mass[2]{};
  double maxR = 0, maxVel = 0, umax = 0, hmax = 0, hmin = 1e90;
  for (int i = 0; i < d.n; i++) {
    auto p = d.x[i], v = d.v[i];
    auto &a = seed.particles[i];
    long double mi = p.w;
    int b = a.body;
    m += mi;
    mass[b] += mi;
    k += .5L * mi * xyz(v).norm2();
    u += mi * v.w;
    w += .5L * mi * d.potential[i];
    q += mi * d.bond[i];
    ar::Particle r{};
    r.id = a.id;
    r.body = b;
    r.layer = a.layer;
    r.material = static_cast<unsigned>(a.material);
    r.x = {p.x, p.y, p.z};
    r.v = {v.x, v.y, v.z};
    r.u = v.w;
    r.mass = p.w;
    r.rho = d.rho[i];
    r.h = iter ? d.h[i] : a.h;
    r.active = true;
    maxR = std::max(maxR, xyz(p).norm());
    maxVel = std::max(maxVel, xyz(v).norm());
    hmax = std::max(hmax, d.h[i]);
    hmin = std::min(hmin, d.h[i]);
    umax = std::max(umax, v.w);
    for (int l = 0; l < 3; l++) {
      int a1 = (l + 1) % 3, a2 = (l + 2) % 3;
      P[l] += mi * r.v[l];
      L[l] += mi * ((long double)r.x[a1] * r.v[a2] - (long double)r.x[a2] * r.v[a1]);
      com[b][l] += mi * r.x[l];
      vel[b][l] += mi * r.v[l];
    }
    frame.particles.push_back(r);
  }
  long double rr = 0, vv = 0;
  for (int l = 0; l < 3; l++) {
    long double dx = com[0][l] / mass[0] - com[1][l] / mass[1],
                dv = vel[0][l] / mass[0] - vel[1][l] / mass[1];
    rr += dx * dx;
    vv += dv * dv;
  }
  if (!hit && sqrtl(rr) <= seed.orbit.R_contact)
    hit = t;
  auto &z = *d.s;
  csv << std::setprecision(21) << iter << ',' << t << ',' << m << ',' << P[0] << ',' << P[1] << ','
      << P[2] << ',' << L[0] << ',' << L[1] << ',' << L[2] << ',' << k << ',' << u << ',' << w
      << ',' << q << ',' << (k + u + w + q) << ',' << sqrtl(rr) << ',' << sqrtl(vv) << ',' << maxR
      << ',' << maxVel << ',' << umax << ',' << hmin << ',' << hmax << ',' << z.floors << ','
      << z.acoustic << ',' << z.limited << ',' << z.removedWork << ',' << z.full << ','
      << z.overflows << std::endl;
  if (!csv)
    throw std::runtime_error("CSV write failed");
  ar::Checkpoint checkpoint{iter, t, dt, frame.particles, {}};
  writer.append(frame, iter ? &checkpoint : nullptr);
}

struct SeriesOptions {
  std::filesystem::path output;
  int earth_count;
  double duration;
  std::string theia_file;
};

SeriesOptions parse_options(int argc, char **argv) {
  if (argc < 2 || argc > 5)
    throw std::runtime_error("usage: planetary_impact_series NEW_DIRECTORY "
                             "[10000|20000] [end_seconds] [theia_file]");
  const std::string count = argc >= 3 ? argv[2] : "20000";
  if (count != "10000" && count != "20000")
    throw std::runtime_error("invalid Earth count");
  const int n = std::stoi(count);
  std::size_t used = 0;
  const double duration = argc >= 4 ? std::stod(argv[3], &used) : 10800.;
  if (!(duration > 0 && duration < H * std::numeric_limits<int>::max() &&
        fmod(duration, cadence) == 0) ||
      (argc >= 4 && used != std::string(argv[3]).size()))
    throw std::runtime_error("duration must be a positive multiple of 120 s within the step range");
  const std::string theia_file =
      argc == 5 ? argv[4] : "prem/rotating/theia-" + std::to_string(n / 10) + ".txt";
  return {argv[1], n, duration, theia_file};
}

int main(int argc, char **argv) try {
  const auto [out, n, duration, theia_file] = parse_options(argc, argv);
  constexpr std::size_t seed_limit = 1 << 27;
  const auto earth_file = "prem/rotating/earth-" + std::to_string(n) + ".txt";
  const auto earth = ar::read_bytes(earth_file, seed_limit);
  const auto theia = ar::read_bytes(theia_file, seed_limit);
  auto orbit = default_earth_theia();
  orbit.spin1 = 7.292115e-5;
  auto seed = generate_impact_seed(n + n / 10, 42, orbit, 1.2, false);
  load_rotating_earth(seed, std::string(earth.begin(), earth.end()));
  load_theia(seed, std::string(theia.begin(), theia.end()));
  if (!std::filesystem::create_directory(out))
    throw std::runtime_error("use an unused directory");

  auto start = std::chrono::steady_clock::now();
  Host sim(seed);
  auto d = sim.d;
  ar::Manifest m{};
  m.run_id = out.filename().string();
  m.model_version = "spin-v1-" + ar::sha256(earth) + "-theia-v1-" + ar::sha256(theia);
  m.solver_version = "series-v2-pair-v2-" + std::to_string(std::bit_cast<U>(omega));
  m.physics_key = ar::physics_key(std::vector<std::pair<std::string, std::string>>{
      {"model", m.model_version},
      {"solver", m.solver_version},
      {"orbit", "r3-45-parabolic-earth-spin7292115e-11"}});
  m.device = cuda_device().name;
  m.coordinate_frame = "barycentric-cartesian-SI";
  m.precision = "FP64";
  m.producer = "planetary_impact_series";
  m.fields = {"x", "v", "rho", "h", "u"};
  ar::RunWriter writer(out / "archive", m);
  std::ofstream csv(out / "balance.csv");
  csv.exceptions(std::ios::badbit | std::ios::failbit);
  csv << "step,t,m,px,py,pz,lx,ly,lz,K,U,W,pair,E,separation,vrel,maxR,maxV,"
         "maxU,hmin,hmax,floors,acoustic,limited,restricted_work,expanded,"
         "overflow\n";
  std::optional<double> contact;
  sim.position();
  gravity<<<sim.warps, B>>>(d);
  record(sim, seed, writer, 0, 0, csv, contact, 0);
  U step = 0;
  double t = 0, dt = 0;
  for (int outer = 1; t < duration; outer++) {
    double end = std::min(outer * H, duration);
    double delta = end - t;
    gkick<<<sim.blocks, B>>>(d, .5 * delta);
    while (t < end - 1.e-8) {
      d.s->dt = std::bit_cast<U>(end - t);
      dt = end - t;
      sim.kick(dt, false);
      sim.position();
      sim.kick(dt, true);
      sim.check();
      t += dt;
      ++step;
    }
    t = end;
    gravity<<<sim.warps, B>>>(d);
    gkick<<<sim.blocks, B>>>(d, .5 * delta);
    sim.check();
    if (fmod(t, cadence) == 0 || t == duration)
      record(sim, seed, writer, t, step, csv, contact, dt);
    if (outer % 3 == 0 || outer == 1)
      std::cout << step << " t=" << t << " dt=" << dt << " wall="
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                << " floors=" << d.s->floors << " acoustic=" << d.s->acoustic
                << " limited=" << d.s->limited << " suppressed_J=" << d.s->removedWork
                << " full=" << d.s->full << " overflow=" << d.s->overflows << std::endl;
  }
  csv.close();
  writer.finish(contact);
  return 0;
} catch (const std::exception &ex) {
  std::cerr << ex.what() << std::endl;
  return 1;
}
