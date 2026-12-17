#include "planetary/pair_graph.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
using namespace planetary::sph;
static void require(bool ok) {
  if (!ok)
    throw std::runtime_error("pair potential test failed");
}
int main() {

  std::array<DensityInput, 4> ref{{{{0., 0., 0.}, 1., 1.},
                                   {{1., 0., 0.}, 3., 1.},
                                   {{0., 0., 0.}, 1., 1.},
                                   {{1., 0., 0.}, 1., 1.}}};
  const auto g = make_pair_graph(ref, 2, .08);
  require(g.edges.size() == 4 && g.edges[0].index == 1 && g.edges[1].index == 0);
  const auto a = g.edges[0], b = g.edges[1];
  require(link_acceleration(1., a) == 0. && link_potential(1., a) == 0.);
  for (double f : {-.7, -.25, .25, .7}) {
    double r = 1. + strain_limit * f;
    const double acc = link_acceleration(r, a);
    require(acc * f > 0. &&
            std::abs(acc * ref[0].mass - link_acceleration(r, b) * ref[1].mass) < 1.e-20);
    const double eps = strain_limit * 1.e-4;
    const double dU = (link_potential(r + eps, a) - link_potential(r - eps, a)) / (2 * eps);
    require(std::abs(dU - acc) < 1.e-4 * std::abs(acc));
  }
  require(link_acceleration(1. + 2 * strain_limit, a) == 0.);
  require(link_acceleration(1. - 2 * strain_limit, a) == 0.);
  require(link_potential(2., a) == link_potential(4., a));
  return 0;
}
