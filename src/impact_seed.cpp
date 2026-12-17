#include "planetary/impact_seed.hpp"
#include "planetary/earth_seed.hpp"
#include "planetary/theia.hpp"
#include "planetary/prem.hpp"

#include <array>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <numbers>

namespace planetary {
namespace impact {

namespace {

static void append_particle(ImpactSeed &result, std::uint32_t body, std::uint32_t layer,
                            MaterialId material, std::array<double, 3> local, double mass,
                            double rho, double pressure, double temperature, double cv, double h) {
  const double *center = body == 0 ? result.orbit.pos1 : result.orbit.pos2;
  const double *speed = body == 0 ? result.orbit.vel1 : result.orbit.vel2;
  const double spin = body == 0 ? result.orbit.spin1 : result.orbit.spin2;

  std::array<double, 3> position{center[0] + local[0], center[1] + local[1], center[2] + local[2]};

  std::array<double, 3> velocity{speed[0] - spin * local[1], speed[1] + spin * local[0], speed[2]};

  double u = cv * temperature;

  if (!std::isfinite(position[0]) || !std::isfinite(position[1]) || !std::isfinite(position[2]) ||
      !std::isfinite(velocity[0]) || !std::isfinite(velocity[1]) || !std::isfinite(velocity[2]) ||
      !std::isfinite(u) || !std::isfinite(mass) || !std::isfinite(h) || !std::isfinite(rho) ||
      rho <= 0.0) {
    throw std::overflow_error("Non-finite or invalid particle values");
  }

  result.particles.push_back(
      ImpactParticleSeed{static_cast<std::uint64_t>(result.particles.size() + 1), body, layer,
                         material, mass, position, velocity, rho, pressure, temperature, u, h});
}

static void append_earth(ImpactSeed &result, std::uint64_t seed, double eta, bool stagger_shells) {
  auto records = planetary::generate_earth_seed(result.earth_count, seed, result.orbit.mass1, eta,
                                                stagger_shells);
  constexpr double boundaries[8] = {0.0,       1221500.0, 3480000.0, 5701000.0,
                                    5961000.0, 6346600.0, 6368000.0, 6371000.0};
  constexpr double lower_temp[7] = {5500.0, 5100.0, 2900.0, 1880.0, 1750.0, 900.0, 300.0};
  constexpr double upper_temp[7] = {5150.0, 3900.0, 1900.0, 1800.0, 1000.0, 300.0, 300.0};
  constexpr double cv[7] = {449.0, 449.0, 1000.0, 1000.0, 1000.0, 790.0, 4184.0};
  constexpr MaterialId material[7] = {MaterialId::iron,    MaterialId::iron,    MaterialId::olivine,
                                      MaterialId::olivine, MaterialId::olivine, MaterialId::basalt,
                                      MaterialId::water};

  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto &record = records[i];
    std::size_t layer = static_cast<std::size_t>(record.layer);
    double r = std::hypot(record.x, record.y, record.z);
    double r0 = boundaries[layer];
    double r1 = boundaries[layer + 1];
    double frac = std::clamp((r - r0) / (r1 - r0), 0.0, 1.0);
    double temperature = std::lerp(lower_temp[layer], upper_temp[layer], frac);
    append_particle(result, 0u, static_cast<std::uint32_t>(layer), material[layer],
                    {record.x, record.y, record.z}, record.mass, record.rho, record.pressure,
                    temperature, cv[layer], record.h);
  }
}

static void append_theia(ImpactSeed &result, std::size_t theia_count, std::uint64_t seed,
                         double eta) {
  const auto &orbit = result.orbit;
  const std::size_t Npairs = std::max<std::size_t>(4, theia_count) / 2;
  const std::size_t corepairs = std::clamp<std::size_t>(std::lround(0.3 * Npairs), 1, Npairs - 1);
  const double R = orbit.radius2;
  const TheiaProfile prof(orbit.mass2, R);
  const double rc = prof.core_radius();

  for (int layer = 0; layer < 2; ++layer) {
    const bool core = (layer == 0);
    const std::size_t k = core ? corepairs : (Npairs - corepairs);
    const double frac = core ? 0.3 : 0.7;
    const double mpp = orbit.mass2 * frac / (2.0 * k);
    const double r_lo = core ? 0.0 : rc;
    const double r_hi = core ? rc : R;
    const std::size_t nshells =
        std::max<std::size_t>(1, std::floor(std::cbrt(static_cast<double>(k))));
    const std::size_t base = k / nshells;
    const std::size_t rem = k % nshells;
    std::size_t before = 0;

    for (std::size_t s = 0; s < nshells; ++s) {
      const std::size_t c = base + (s < rem ? 1 : 0);
      const double fracpos = (before + 0.5 * c) / static_cast<double>(k);
      const double radius = std::cbrt(std::lerp(r_lo * r_lo * r_lo, r_hi * r_hi * r_hi, fracpos));
      const auto sample = prof.sample(radius);
      const double mass = mpp;
      const double h = eta * std::cbrt(mass / sample.density);
      const double T = 2000.0 + 1000.0 * (1.0 - radius / R);
      const double cv = core ? 449.0 : 1000.0;
      const std::uint64_t mix =
          seed ^ (s * 0x9E3779B97F4A7C15ULL) ^ (layer * 0xD1B54A32D192ED03ULL);
      std::uint64_t st = mix;
      st += 0x9E3779B97F4A7C15ULL;
      st = (st ^ (st >> 30)) * 0xBF58476D1CE4E5B9ULL;
      st = (st ^ (st >> 27)) * 0x94D049BB133111EBULL;
      st ^= (st >> 31);
      const double phase = (st & 0xFFFFFF) / 16777216.0 * 2.0 * std::numbers::pi;
      for (std::size_t j = 0; j < c; ++j) {
        const double z = (j + 0.5) / c;
        const double phi = phase + 2.39996322972865332 * j;
        const double sxy = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double x = radius * sxy * std::cos(phi);
        const double y = radius * sxy * std::sin(phi);
        const double zr = radius * z;
        append_particle(result, 1u, core ? 7u : 8u, core ? MaterialId::iron : MaterialId::olivine,
                        {x, y, zr}, mass, sample.density, sample.pressure, T, cv, h);
        append_particle(result, 1u, core ? 7u : 8u, core ? MaterialId::iron : MaterialId::olivine,
                        {-x, -y, -zr}, mass, sample.density, sample.pressure, T, cv, h);
      }
      before += c;
    }
  }
}

}

ImpactSeed generate_impact_seed(std::size_t count, std::uint64_t seed, const OrbitState &orbit,
                                double eta, bool stagger_shells) {
  if (count % 2 != 0 || count < 32 || count > (1 << 20)) {
    throw std::invalid_argument("count must be even and in [32, 1<<20]");
  }

  if (!std::isfinite(eta) || eta <= 0.0) {
    throw std::invalid_argument("eta must be positive and finite");
  }

  if (orbit.radius1 != prem::radius_m) {
    throw std::invalid_argument("orbit.radius1 must equal prem::radius_m");
  }

  ImpactSeed result;
  result.orbit = calculate_orbit(orbit.mass1, orbit.mass2, orbit.radius1, orbit.radius2, orbit.r0,
                                 orbit.angle_deg, orbit.v_inf, orbit.spin1, orbit.spin2);

  double total_mass = orbit.mass1 + orbit.mass2;
  std::size_t pairs =
      static_cast<std::size_t>(std::round((count / 2.0) * (orbit.mass1 / total_mass)));
  pairs = std::clamp(pairs, std::size_t{14}, count / 2 - 2);

  result.earth_count = 2 * pairs;
  result.particles.reserve(count);

  append_earth(result, seed, eta, stagger_shells);
  append_theia(result, count - result.earth_count, seed ^ 0x9e3779b97f4a7c15ULL, eta);

  return result;
}

}
}
