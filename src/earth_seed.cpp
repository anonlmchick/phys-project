#include "planetary/earth_seed.hpp"
#include "planetary/prem.hpp"
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace planetary {

std::vector<EarthSeedRecord> generate_earth_seed(std::size_t n, std::uint64_t seed,
                                                 double target_mass, double eta,
                                                 bool stagger_shells) {

  if (n % 2 != 0 || n < 28 || n > (1 << 20)) {
    throw std::invalid_argument("n must be even and 28 <= n <= 1<<20");
  }
  if (!std::isfinite(target_mass) || target_mass <= 0.0) {
    throw std::invalid_argument("target_mass must be finite and positive");
  }
  if (!std::isfinite(eta) || eta <= 0.0) {
    throw std::invalid_argument("eta must be finite and positive");
  }

  const std::array<double, 8> boundary = {0.0,       1221500.0, 3480000.0, 5701000.0,
                                          5961000.0, 6346600.0, 6368000.0, prem::radius_m};

  std::array<double, 8> cumulative;
  for (std::size_t i = 0; i < 8; ++i) {
    prem::Sample s = prem::sample(boundary[i]);
    cumulative[i] = s.enclosed_mass;
  }

  std::array<double, 7> layer_mass;
  for (std::size_t i = 0; i < 7; ++i) {
    layer_mass[i] = cumulative[i + 1] - cumulative[i];
  }

  const std::size_t n_pairs = n / 2;
  const std::size_t n_layers = 7;

  std::array<std::size_t, 7> pairs_per_layer;

  std::size_t remaining_pairs = n_pairs - n_layers;

  std::array<double, 7> fractions;
  for (std::size_t i = 0; i < n_layers; ++i) {
    fractions[i] = static_cast<double>(remaining_pairs) * layer_mass[i] / cumulative.back();
  }

  std::array<std::size_t, 7> extra_pairs;
  std::size_t allocated_extra = 0;
  for (std::size_t i = 0; i < n_layers; ++i) {
    extra_pairs[i] = static_cast<std::size_t>(std::floor(fractions[i]));
    allocated_extra += extra_pairs[i];
  }

  std::size_t unallocated = remaining_pairs - allocated_extra;
  std::array<std::size_t, 7> remainder_order;
  for (std::size_t i = 0; i < n_layers; ++i) {
    remainder_order[i] = i;
  }
  std::stable_sort(remainder_order.begin(), remainder_order.end(),
                   [&fractions](std::size_t a, std::size_t b) {
                     return (fractions[a] - std::floor(fractions[a])) >
                            (fractions[b] - std::floor(fractions[b]));
                   });

  for (std::size_t i = 0; i < unallocated; ++i) {
    extra_pairs[remainder_order[i]]++;
  }

  for (std::size_t i = 0; i < n_layers; ++i) {
    pairs_per_layer[i] = 1 + extra_pairs[i];
  }

  auto splitmix64 = [&seed]() -> std::uint64_t {
    seed += 0x9e3779b97f4a7c15;
    std::uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
  };

  std::vector<EarthSeedRecord> records;
  records.reserve(n);

  for (std::size_t layer = 0; layer < n_layers; ++layer) {
    std::size_t k = pairs_per_layer[layer];
    if (k == 0)
      continue;

    std::size_t S = std::max<std::size_t>(1, static_cast<std::size_t>(std::cbrt(k)));
    std::size_t base_shell_count = k / S;
    std::size_t remainder_shells = k % S;

    double phase = 2.0 * std::numbers::pi * (splitmix64() / static_cast<double>(UINT64_MAX));

    std::size_t pairs_before = 0;

    for (std::size_t shell = 0; shell < S; ++shell) {

      std::size_t pairs_this = base_shell_count + (shell < remainder_shells ? 1 : 0);
      if (pairs_this == 0)
        continue;

      double f = (pairs_before + 0.5 * pairs_this) / static_cast<double>(k);

      double target_enclosed = cumulative[layer] + f * layer_mass[layer];

      double r_lo = boundary[layer];
      double r_hi = boundary[layer + 1];
      double r_mid;

      for (int iter = 0; iter < 40; ++iter) {
        r_mid = 0.5 * (r_lo + r_hi);
        double enclosed = prem::sample(r_mid).enclosed_mass;
        if (enclosed < target_enclosed) {
          r_lo = r_mid;
        } else {
          r_hi = r_mid;
        }
      }

      double radius = 0.5 * (r_lo + r_hi);

      prem::Sample shell_sample = prem::sample(radius);

      double mass_one = target_mass * (layer_mass[layer] / cumulative.back()) / (2.0 * k);

      double h = eta * std::cbrt(mass_one / shell_sample.density);
      if (!std::isfinite(h) || h <= 0.0) {
        throw std::runtime_error("Invalid smoothing length");
      }

      const double shell_phase =
          stagger_shells ? 2.0 * std::numbers::pi * (double(splitmix64()) / double(UINT64_MAX))
                         : phase;

      for (std::size_t j = 0; j < pairs_this; ++j) {
        double z = (j + 0.5) / static_cast<double>(pairs_this);
        double phi = shell_phase + std::numbers::pi * (3.0 - std::sqrt(5.0)) * j;
        double sin_theta = std::sqrt(1.0 - z * z);
        double x = radius * sin_theta * std::cos(phi);
        double y = radius * sin_theta * std::sin(phi);
        double z_coord = radius * z;

        EarthSeedRecord rec1;
        rec1.id = records.size() + 1;
        rec1.layer = shell_sample.layer;
        rec1.mass = mass_one;
        rec1.x = x;
        rec1.y = y;
        rec1.z = z_coord;
        rec1.rho = shell_sample.density;
        rec1.pressure = shell_sample.pressure;
        rec1.h = h;
        records.push_back(rec1);

        EarthSeedRecord rec2;
        rec2.id = records.size() + 1;
        rec2.layer = shell_sample.layer;
        rec2.mass = mass_one;
        rec2.x = -x;
        rec2.y = -y;
        rec2.z = -z_coord;
        rec2.rho = shell_sample.density;
        rec2.pressure = shell_sample.pressure;
        rec2.h = h;
        records.push_back(rec2);
      }

      pairs_before += pairs_this;
    }
  }

  return records;
}

}
