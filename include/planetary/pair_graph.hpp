#pragma once
#include "planetary/density.hpp"
#include <algorithm>
#include <cmath>
#include <span>
#include <vector>
#include <stdexcept>

namespace planetary::sph {

inline constexpr double strain_limit = 1.e-7;
struct PairLink {
  int index;
  double length, stiffness;
};
__host__ __device__ inline double link_acceleration(double r, PairLink link) {
  double dr = r - link.length;
  double t = dr / (strain_limit * link.length);
  if (fabs(t) >= 1.)
    return 0.;
  const double s = 1. - t * t;
  return link.stiffness * dr * s * s;
}
__host__ __device__ inline double link_potential(double r, PairLink link) {
  const double limit = strain_limit * link.length;
  double t = (r - link.length) / limit;
  const double s = fmin(t * t, 1.);
  return link.stiffness * limit * limit * s * (3. - 3. * s + s * s) / 6.;
}
struct PairGraph {
  std::vector<int> offsets;
  std::vector<PairLink> edges;
};

inline PairGraph make_pair_graph(std::span<const DensityInput> ref, int split, double omega) {
  const int n = static_cast<int>(ref.size());
  if (!(omega > 0) || !std::isfinite(omega) || split < 0 || split > n)
    throw std::invalid_argument("invalid pair settings");
  std::vector<int> order(n);
  double hmax = 0;
  for (int i = 0; i < n; ++i) {
    order[i] = i;
    if (!(ref[i].mass > 0 && ref[i].initial_h > 0) ||
        !std::isfinite(ref[i].mass + ref[i].initial_h + ref[i].x.norm2()))
      throw std::invalid_argument("invalid pair reference");
    hmax = std::max(hmax, ref[i].initial_h);
  }
  std::sort(order.begin(), order.end(), [&](int i, int j) {
    return ref[i].x.x == ref[j].x.x ? i < j : ref[i].x.x < ref[j].x.x;
  });
  PairGraph graph;
  graph.offsets.resize(n + 1);
  for (int i = 0; i < n; ++i) {
    const auto &a = ref[i];
    const auto begin = std::lower_bound(order.begin(), order.end(), a.x.x - 2. * hmax,
                                        [&](int j, double left) { return ref[j].x.x < left; });
    for (auto it = begin; it != order.end(); ++it) {
      const int j = *it;
      const auto &b = ref[j];
      if (b.x.x > a.x.x + 2. * hmax)
        break;
      if (i == j || (i < split) != (j < split))
        continue;
      const double r2 = (a.x - b.x).norm2();
      if (!in_pair_support(r2, a.initial_h, b.initial_h))
        continue;
      if (!(r2 > 0.))
        throw std::invalid_argument("coincident pair reference");
      graph.edges.push_back({j, sqrt(r2), 0.});
    }
    graph.offsets[i + 1] = static_cast<int>(graph.edges.size());
  }
  auto degree = [&](int i) { return graph.offsets[i + 1] - graph.offsets[i]; };
  for (int i = 0; i < n; ++i) {
    for (int p = graph.offsets[i]; p < graph.offsets[i + 1]; ++p) {
      auto &edge = graph.edges[p];
      int j = edge.index;
      edge.stiffness = (2. * omega * omega / std::max(degree(i), degree(j))) *
                       (ref[j].mass / (ref[i].mass + ref[j].mass));
    }
  }
  return graph;
}
}
