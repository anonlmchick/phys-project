#include "planetary/impact_seed.hpp"
#include "planetary/theia.hpp"
#include "planetary/impact_orbit.hpp"
#include "planetary/materials.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <fstream>
#include "planetary/prem.hpp"
#include <stdexcept>
#include <string>
#include <vector>
#include <array>

using namespace planetary::impact;
using planetary::MaterialId;

namespace {

constexpr long double EPS = 1e-13L;

void check_true(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void check_close(long double a, long double b, long double tol, const std::string &msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error(msg + " expected " + std::to_string((double)b) + " got " +
                             std::to_string((double)a));
  }
}

void test_count(std::size_t count) {
  const OrbitState orbit = default_earth_theia();
  const auto seed = generate_impact_seed(count, 12345ULL, orbit, 1.2);

  check_true(seed.particles.size() == count, "particle count mismatch");
  check_true(seed.earth_count <= count, "earth_count invalid");

  long double total_mass = 0.0L;
  std::array<long double, 3> mass_pos{0, 0, 0};
  std::array<long double, 3> mass_vel{0, 0, 0};

  const TheiaProfile theia(orbit.mass2, orbit.radius2, 0.30, 2.3);
  const double r_core = theia.core_radius();
  const double r_theia = theia.radius();

  for (std::size_t i = 0; i < seed.particles.size(); ++i) {
    const auto &p = seed.particles[i];
    check_true(p.id == i + 1, "particle id not contiguous");
    check_true(p.body == 0 || p.body == 1, "invalid body");
    check_true(p.mass > 0.0, "mass not positive");
    check_true(std::isfinite(p.h) && p.h > 0.0, "h not positive finite");
    check_true(std::isfinite(p.temperature) && p.temperature > 0.0, "temperature invalid");
    check_true(std::isfinite(p.density_reference) && p.density_reference > 0.0, "density invalid");
    check_true(std::isfinite(p.pressure_reference) && p.pressure_reference >= 0.0,
               "pressure invalid");
    check_true(std::isfinite(p.internal_energy), "internal energy not finite");
    for (int j = 0; j < 3; ++j) {
      check_true(std::isfinite(p.position[j]), "position not finite");
      check_true(std::isfinite(p.velocity[j]), "velocity not finite");
    }

    total_mass += p.mass;
    for (int j = 0; j < 3; ++j) {
      mass_pos[j] += p.mass * p.position[j];
      mass_vel[j] += p.mass * p.velocity[j];
    }

    if (p.body == 1) {

      double local_x = p.position[0] - orbit.pos2[0];
      double local_y = p.position[1] - orbit.pos2[1];
      double local_z = p.position[2] - orbit.pos2[2];
      double r_local = std::hypot(local_x, local_y, local_z);
      check_true(r_local > 0.0 && r_local < r_theia, "Theia radius out of range");

      const double expected_core = (r_local < r_core);
      const int layer = static_cast<int>(p.layer);
      check_true((layer == 7) == expected_core, "Theia core layer misclassified");
      check_true((layer == 8) != expected_core, "Theia mantle layer misclassified");

      const TheiaSample sample = theia.sample(r_local);
      check_close((long double)p.density_reference, (long double)sample.density,
                  EPS * std::max(1.0L, (long double)std::abs(sample.density)),
                  "Theia density mismatch");
      check_true(std::abs(local_x) > 1e-9 * r_theia || std::abs(local_y) > 1e-9 * r_theia,
                 "Theia x,y too close to axis");
    } else {

      check_true(p.layer >= 0 && p.layer <= 6, "Earth layer out of range");
      double r_earth = std::hypot(p.position[0] - orbit.pos1[0], p.position[1] - orbit.pos1[1],
                                  p.position[2] - orbit.pos1[2]);
      check_true(r_earth > 0.0 && r_earth < orbit.radius1, "Earth radius out of range");
      static constexpr std::array<planetary::MaterialId, 7> expected_materials = {
          planetary::MaterialId::iron,    planetary::MaterialId::iron,
          planetary::MaterialId::olivine, planetary::MaterialId::olivine,
          planetary::MaterialId::olivine, planetary::MaterialId::basalt,
          planetary::MaterialId::water};

      check_true(p.layer >= 0 && p.layer < 7, "Earth layer index out of range");
      check_true(p.material == expected_materials[p.layer], "Earth material mismatch for layer");
      check_true(planetary::find_material(p.material) != nullptr,
                 "Earth material not found in registry");
    }
  }

  const long double Mtot = orbit.total_mass;
  for (int j = 0; j < 3; ++j) {
    check_close(mass_pos[j] / Mtot,
                (long double)((orbit.mass1 * orbit.pos1[j] + orbit.mass2 * orbit.pos2[j]) / Mtot),
                1e-13L * std::abs(orbit.pos1[j]) + 1e-13L * std::abs(orbit.pos2[j]) + 1e-12L,
                "barycentric position mismatch");
    check_close(mass_vel[j] / Mtot,
                (long double)((orbit.mass1 * orbit.vel1[j] + orbit.mass2 * orbit.vel2[j]) / Mtot),
                1e-13L * std::abs(orbit.vel1[j]) + 1e-13L * std::abs(orbit.vel2[j]) + 1e-12L,
                "barycentric velocity mismatch");
  }
  check_close(total_mass, (long double)Mtot, 1e-13L * Mtot, "total mass mismatch");

  double theia_core_mass = 0.0, theia_total_mass = 0.0;
  for (const auto &p : seed.particles) {
    if (p.body == 1) {
      theia_total_mass += p.mass;
      if (p.layer == 7)
        theia_core_mass += p.mass;
    }
  }
  check_close((long double)(theia_core_mass / theia_total_mass), 0.30L, 1e-13L,
              "Theia core mass fraction mismatch");

  OrbitState spun = calculate_orbit(orbit.mass1, orbit.mass2, orbit.radius1, orbit.radius2,
                                    orbit.r0, orbit.angle_deg, orbit.v_inf, 1e-4, 2e-4);
  const auto spun_seed = generate_impact_seed(count, 98765ULL, spun, 1.2);
  for (const auto &p : spun_seed.particles) {
    if (p.body == 0) {
      double lx = p.position[0] - spun.pos1[0];
      double ly = p.position[1] - spun.pos1[1];
      double lz = p.position[2] - spun.pos1[2];
      double expected_vx = spun.vel1[0] - spun.spin1 * ly;
      double expected_vy = spun.vel1[1] + spun.spin1 * lx;
      double expected_vz = spun.vel1[2];
      check_close((long double)p.velocity[0], (long double)expected_vx, 2e-12L, "spin vel x earth");
      check_close((long double)p.velocity[1], (long double)expected_vy, 2e-12L, "spin vel y earth");
      check_close((long double)p.velocity[2], (long double)expected_vz, 1e-12L, "spin vel z earth");
    } else {
      double lx = p.position[0] - spun.pos2[0];
      double ly = p.position[1] - spun.pos2[1];
      double lz = p.position[2] - spun.pos2[2];
      double expected_vx = spun.vel2[0] - spun.spin2 * ly;
      double expected_vy = spun.vel2[1] + spun.spin2 * lx;
      double expected_vz = spun.vel2[2];
      check_close((long double)p.velocity[0], (long double)expected_vx, 2e-12L, "spin vel x theia");
      check_close((long double)p.velocity[1], (long double)expected_vy, 2e-12L, "spin vel y theia");
      check_close((long double)p.velocity[2], (long double)expected_vz, 1e-12L, "spin vel z theia");
    }
  }
}

void test_seed_resolution() {
  auto orbit = default_earth_theia();
  orbit.spin1 = 7.292115e-5;
  auto seed = generate_impact_seed(32, 42, orbit);
  std::ostringstream table;
  table << std::setprecision(17) << seed.earth_count << " " << orbit.spin1 << " eta\n";
  for (const auto &p : seed.particles) {
    if (p.body)
      continue;
    table << p.layer;
    for (int i = 0; i < 3; ++i)
      table << " " << p.position[i] - orbit.pos1[i];
    table << " " << p.mass << " " << p.h << " " << p.internal_energy << " "
          << (p.layer < 2 ? 1.67 : 1.2) << "\n";
  }
  load_rotating_earth(seed, table.str());
  for (const auto &p : seed.particles)
    check_true(p.eta_override == (p.body        ? 0.0
                                  : p.layer < 2 ? 1.67
                                                : 1.2),
               "SPH resolution coefficient changed");
  auto invalid = table.str();
  invalid.replace(invalid.find_last_of(' ') + 1, std::string::npos, "-1");
  try {
    load_rotating_earth(seed, invalid);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("negative eta accepted");
}

void test_crust(const std::string &path, std::size_t earth_count) {
  namespace prem = planetary::prem;
  auto orbit = default_earth_theia();
  orbit.spin1 = 7.292115e-5;
  auto seed = generate_impact_seed(earth_count * 11 / 10, 42, orbit);
  std::ifstream file(path);
  check_true(file.good(), "missing rotating Earth table");
  load_rotating_earth(seed, std::string(std::istreambuf_iterator<char>(file), {}));
  long double mass = 0;
  std::size_t count = 0;
  for (const auto &p : seed.particles) {
    if (p.body != 0) {
      check_true(p.eta_override == 0, "unexpected Theia resolution override");
      continue;
    }
    ++count;
    if (p.layer == static_cast<unsigned>(prem::Layer::crust))
      mass += p.mass;
  }
  check_true(count == earth_count, "unexpected Earth particle count");
  const auto reference =
      prem::sample(6368000.).enclosed_mass - prem::sample(6346600.).enclosed_mass;
  check_close(mass / reference, 1.0L, 5.e-3L, "PREM crust mass mismatch");
}

void test_invalid() {

  bool threw = false;
  try {
    generate_impact_seed(33, 1ULL);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check_true(threw, "odd count not rejected");

  OrbitState bad = default_earth_theia();
  bad.radius1 *= 1.5;
  threw = false;
  try {
    generate_impact_seed(32, 2ULL, bad, 1.2);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check_true(threw, "earth radius mismatch not rejected");
}

}

int main(int argc, char **argv) {
  try {
    if (argc == 3) {
      test_crust(argv[1], std::stoul(argv[2]));
      return 0;
    }
    test_count(32);
    test_count(10000);
    test_count(20000);
    test_seed_resolution();
    test_invalid();
    std::cout << "impact_seed tests passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "impact_seed test FAILED: " << e.what() << "\n";
    return 1;
  }
}
