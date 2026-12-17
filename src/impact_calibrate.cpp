#include "planetary/impact_seed.hpp"
#include "planetary/materials.hpp"
#include "planetary/eos.hpp"
#include "planetary/eos_fit.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

struct LayerStats {
  int layer;
  planetary::MaterialId material;
  double total_mass;
  std::vector<planetary::eos::FitSample> samples;
  planetary::eos::Tillotson baseline;

  double baseline_weighted_rms = 0.0;
  double baseline_max_abs = 0.0;
  double pressure_min = 0.0;
  double pressure_max = 0.0;
  std::size_t baseline_acoustic_failures = 0;
  std::set<std::pair<double, double>> distinct_points;
  bool sufficient = false;
  std::string status = "fit_computed";
};

}

int main() {
  try {

    auto seed = planetary::impact::generate_impact_seed(20000, 42);

    std::map<int, LayerStats> layer_map;

    for (const auto &particle : seed.particles) {
      auto &stats = layer_map[particle.layer];
      stats.layer = particle.layer;
      stats.material = particle.material;

      if (stats.samples.empty()) {
        const auto *mat = planetary::find_material(particle.material);
        if (!mat) {
          std::cerr << "Error: Unknown material for layer " << particle.layer << std::endl;
          return 1;
        }
        stats.baseline = mat->eos;
      }

      planetary::eos::FitSample sample;
      sample.density = particle.density_reference;
      sample.u = particle.internal_energy;
      sample.pressure = particle.pressure_reference;
      sample.weight = particle.mass;

      stats.samples.push_back(sample);
      stats.total_mass += particle.mass;

      double binned_density = std::round(particle.density_reference * 1e4) / 1e4;
      double binned_u = std::round(particle.internal_energy);
      stats.distinct_points.insert({binned_density, binned_u});

      if (stats.samples.size() == 1) {
        stats.pressure_min = stats.pressure_max = particle.pressure_reference;
      } else {
        stats.pressure_min = std::min(stats.pressure_min, particle.pressure_reference);
        stats.pressure_max = std::max(stats.pressure_max, particle.pressure_reference);
      }

      auto baseline_eval = planetary::eos::evaluate(stats.baseline, particle.density_reference,
                                                    particle.internal_energy);
      if (baseline_eval.flags & 0x1u) {

        stats.baseline_acoustic_failures++;
      } else if (baseline_eval.flags & 0x4u) {
        stats.baseline_acoustic_failures++;
      }
    }

    for (auto &[layer, stats] : layer_map) {
      if (stats.total_mass > 0.0) {
        for (auto &sample : stats.samples) {
          sample.weight /= stats.total_mass;
        }
      }
    }

    std::cout << "layer,material,samples,distinct_points,status,"
              << "baseline_rho0,baseline_A,baseline_B,baseline_u0,baseline_u_iv,baseline_u_cv,"
              << "fitted_rho0,fitted_A,fitted_B,fitted_u0,fitted_u_iv,fitted_u_cv,"
              << "rho0_min_bound,rho0_max_bound,"
              << "baseline_weighted_rms_pa,baseline_max_abs_pa,"
              << "fitted_weighted_rms_pa,fitted_max_abs_pa,"
              << "pressure_min_pa,pressure_max_pa,baseline_acoustic_failures\n";

    for (auto &[layer, stats] : layer_map) {

      stats.sufficient = stats.distinct_points.size() >= 3;

      for (const auto &sample : stats.samples) {

        double baseline_pressure =
            planetary::eos::evaluate_raw(stats.baseline, sample.density, sample.u).P;
        double diff = baseline_pressure - sample.pressure;
        stats.baseline_weighted_rms += sample.weight * diff * diff;
        stats.baseline_max_abs = std::max(stats.baseline_max_abs, std::abs(diff));
      }
      stats.baseline_weighted_rms = std::sqrt(stats.baseline_weighted_rms);

      planetary::eos::TillotsonFit fit_result;

      if (stats.sufficient) {

        planetary::eos::FitOptions options;
        options.rho0_min = 0.75 * stats.baseline.rho0;
        options.rho0_max = 1.15 * stats.baseline.rho0;
        options.grid_points = 129;
        options.refinements = 3;

        fit_result = planetary::eos::fit_tillotson(stats.samples, stats.baseline, options);
      } else {
        stats.status = "insufficient_reference_samples";

        fit_result.material = stats.baseline;
        fit_result.weighted_rms_pressure_error = stats.baseline_weighted_rms;
        fit_result.max_pressure_error = stats.baseline_max_abs;
        fit_result.samples = stats.samples.size();
      }

      std::cout << std::scientific << std::setprecision(16);
      std::cout << stats.layer << "," << static_cast<int>(stats.material) << ","
                << stats.samples.size() << "," << stats.distinct_points.size() << ","
                << stats.status << "," << stats.baseline.rho0 << "," << stats.baseline.A << ","
                << stats.baseline.B << "," << stats.baseline.u0 << "," << stats.baseline.u_iv << ","
                << stats.baseline.u_cv << "," << fit_result.material.rho0 << ","
                << fit_result.material.A << "," << fit_result.material.B << ","
                << fit_result.material.u0 << "," << fit_result.material.u_iv << ","
                << fit_result.material.u_cv << "," << 0.75 * stats.baseline.rho0 << ","
                << 1.15 * stats.baseline.rho0 << "," << stats.baseline_weighted_rms << ","
                << stats.baseline_max_abs << "," << fit_result.weighted_rms_pressure_error << ","
                << fit_result.max_pressure_error << "," << stats.pressure_min << ","
                << stats.pressure_max << "," << stats.baseline_acoustic_failures << "\n";
    }

    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}
