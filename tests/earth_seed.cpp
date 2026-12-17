#include "planetary/earth_seed.hpp"
#include <cmath>
#include <limits>
#include <array>
#include <stdexcept>
#include <iostream>
#include <iomanip>

namespace {

long double compute_total_axial_moment(const std::vector<planetary::EarthSeedRecord> &records) {
  long double moment = 0.0L;
  for (const auto &r : records) {
    moment += static_cast<long double>(r.mass) *
              (static_cast<long double>(r.x) * r.x + static_cast<long double>(r.y) * r.y);
  }
  return moment;
}

}

int main() {
  const double boundary_radii[] = {0.0,       1221500.0, 3480000.0, 5701000.0,
                                   5961000.0, 6346600.0, 6368000.0, planetary::prem::radius_m};

  std::vector<double> boundary_masses;
  for (double r : boundary_radii) {
    boundary_masses.push_back(planetary::prem::sample(r).enclosed_mass);
  }

  const double total_enclosed_mass = boundary_masses.back();
  const double reference_axial_moment = planetary::prem::axial_moment();
  const double reference_normalized =
      reference_axial_moment /
      (total_enclosed_mass * planetary::prem::radius_m * planetary::prem::radius_m);

  const std::size_t test_Ns[] = {10000, 20000};
  const std::uint64_t test_seed = 42;

  for (std::size_t N : test_Ns) {
    auto records = planetary::generate_earth_seed(N, test_seed, total_enclosed_mass, 1.2);

    if (records.size() != N) {
      std::cerr << "Error: records.size() = " << records.size() << " does not match N = " << N
                << std::endl;
      return 1;
    }

    for (size_t i = 0; i < N; ++i) {
      const auto &rec = records[i];

      if (rec.id != i + 1) {
        std::cerr << "Error: record " << i << " has id " << rec.id << ", expected " << (i + 1)
                  << std::endl;
        return 1;
      }
    }

    for (size_t i = 0; i + 1 < N; i += 2) {
      const auto &r1 = records[i];
      const auto &r2 = records[i + 1];

      if (r1.id + 1 != r2.id) {
        std::cerr << "Error: IDs " << r1.id << " and " << r2.id << " are not consecutive for pair "
                  << i / 2 << std::endl;
        return 1;
      }

      if (r1.layer != r2.layer) {
        std::cerr << "Error: layers differ for records " << r1.id << " and " << r2.id << std::endl;
        return 1;
      }

      if (!(std::isfinite(r1.mass) && r1.mass > 0.0)) {
        std::cerr << "Error: mass for record " << r1.id << " is not positive finite" << std::endl;
        return 1;
      }

      if (r1.mass != r2.mass) {
        std::cerr << "Error: masses differ for records " << r1.id << " and " << r2.id << std::endl;
        return 1;
      }

      const double antipodal_tolerance = 1e-12;
      if (std::abs(r1.x + r2.x) > antipodal_tolerance ||
          std::abs(r1.y + r2.y) > antipodal_tolerance ||
          std::abs(r1.z + r2.z) > antipodal_tolerance) {
        std::cerr << "Error: records " << r1.id << " and " << r2.id << " are not antipodal"
                  << std::endl;
        return 1;
      }

      if (!(std::isfinite(r1.rho) && r1.rho > 0.0)) {
        std::cerr << "Error: rho for record " << r1.id << " is not positive finite" << std::endl;
        return 1;
      }

      if (!(std::isfinite(r1.pressure) && r1.pressure > 0.0)) {
        std::cerr << "Error: pressure for record " << r1.id << " is not positive finite"
                  << std::endl;
        return 1;
      }

      if (!(std::isfinite(r1.h) && r1.h > 0.0)) {
        std::cerr << "Error: h for record " << r1.id << " is not positive finite" << std::endl;
        return 1;
      }

      const double expected_h = 1.2 * std::cbrt(r1.mass / r1.rho);
      const double h_ratio = r1.h / expected_h;
      if (std::abs(h_ratio - 1.0) > 1e-13) {
        std::cerr << "Error: h for record " << r1.id << " = " << r1.h << " deviates from expected "
                  << expected_h << " by ratio " << h_ratio << std::endl;
        return 1;
      }
    }

    long double total_mass = 0.0L;
    std::array<long double, 7> layer_masses{};
    std::array<long long, 7> layer_counts{};

    for (const auto &r : records) {
      total_mass += static_cast<long double>(r.mass);
      auto layer_idx = static_cast<int>(r.layer);
      layer_masses[layer_idx] += static_cast<long double>(r.mass);
      layer_counts[layer_idx]++;

      if (std::isnan(r.x) || std::isnan(r.y) || std::isnan(r.z) || std::isnan(r.rho) ||
          std::isnan(r.pressure) || std::isnan(r.h)) {
        std::cerr << "FAIL: NaN value detected\n";
        return 1;
      }
    }

    long double axial_moment = compute_total_axial_moment(records);
    long double normalized_moment =
        axial_moment / (total_mass * planetary::prem::radius_m * planetary::prem::radius_m);
    double moment_rel_error =
        std::abs(static_cast<double>(normalized_moment) - reference_normalized) /
        reference_normalized;

    double max_layer_rel_error = 0.0;
    for (int i = 0; i < 7; ++i) {
      double expected = boundary_masses[i + 1] - boundary_masses[i];
      double rel_error = std::abs(static_cast<double>(layer_masses[i]) - expected) / expected;
      max_layer_rel_error = std::max(max_layer_rel_error, rel_error);
    }

    std::cout << "N=" << std::setw(6) << N << "  moment_rel_err=" << std::setw(10)
              << std::setprecision(6) << moment_rel_error << "  max_layer_rel_err=" << std::setw(10)
              << std::setprecision(6) << max_layer_rel_error << "\n";

    if (moment_rel_error > 0.005) {
      std::cerr << "FAIL: moment relative error exceeds 0.005\n";
      return 1;
    }

    for (int i = 0; i < 7; ++i) {
      if (layer_counts[i] <= 0) {
        std::cerr << "FAIL: layer " << i << " has no records\n";
        return 1;
      }
    }

    long double total_mass_rel_error =
        std::abs(total_mass - total_enclosed_mass) / total_enclosed_mass;
    if (total_mass_rel_error > 2e-13L) {
      std::cerr << "FAIL: total mass relative error " << total_mass_rel_error << " exceeds 2e-13\n";
      return 1;
    }
  }

  auto records1 = planetary::generate_earth_seed(1000, 42, total_enclosed_mass, 1.2);
  auto records2 = planetary::generate_earth_seed(1000, 42, total_enclosed_mass, 1.2);

  for (std::size_t i = 0; i < records1.size(); ++i) {
    if (records1[i].x != records2[i].x || records1[i].y != records2[i].y ||
        records1[i].z != records2[i].z || records1[i].mass != records2[i].mass) {
      std::cerr << "FAIL: same seed produces different results\n";
      return 1;
    }
  }

  auto records43 = planetary::generate_earth_seed(1000, 43, total_enclosed_mass, 1.2);

  bool z_mass_match = true;
  for (size_t i = 0; i < 1000; ++i) {
    if (records1[i].z != records43[i].z) {
      z_mass_match = false;
      break;
    }
    if (records1[i].mass != records43[i].mass) {
      z_mass_match = false;
      break;
    }
  }
  if (!z_mass_match) {
    std::cerr << "Error: seed43 generation does not preserve z and mass invariants" << std::endl;
    return 1;
  }

  bool xy_differs = false;
  for (size_t i = 0; i < 1000; ++i) {
    if (records1[i].x != records43[i].x || records1[i].y != records43[i].y) {
      xy_differs = true;
      break;
    }
  }
  if (!xy_differs) {
    std::cerr << "Error: seed43 generation does not differ in x or y" << std::endl;
    return 1;
  }

  auto invalid_input_throws = [](size_t n, uint64_t seed, double mass, double eta) {
    try {
      planetary::generate_earth_seed(n, seed, mass, eta);
      return false;
    } catch (const std::invalid_argument &) {
      return true;
    } catch (...) {
      return false;
    }
  };

  if (!invalid_input_throws(999, 42, 1.0, 1.0)) {
    std::cerr << "Error: odd n did not throw invalid_argument" << std::endl;
    return 1;
  }

  if (!invalid_input_throws(100, 42, std::nan(""), 1.0)) {
    std::cerr << "Error: NaN mass did not throw invalid_argument" << std::endl;
    return 1;
  }

  if (!invalid_input_throws(100, 42, 1.0, 0.0)) {
    std::cerr << "Error: eta=0.0 did not throw invalid_argument" << std::endl;
    return 1;
  }

  if (!invalid_input_throws(0, 42, 1.0, 1.0)) {
    std::cerr << "Error: n=0 did not throw invalid_argument" << std::endl;
    return 1;
  }
  std::cout << "All tests passed\n";
  return 0;
}
