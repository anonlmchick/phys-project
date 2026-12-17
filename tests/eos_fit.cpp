#include <planetary/eos_fit.hpp>
#include <planetary/materials.hpp>
#include <vector>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace planetary::eos;

int main() {
  try {

    Tillotson baseline = planetary::find_material(planetary::MaterialId::basalt)->eos;

    const double truth_rho0 = 2900.0;
    const double truth_A = 4e10;
    const double truth_B = 1.1e11;

    Tillotson truth = baseline;
    truth.rho0 = truth_rho0;
    truth.A = truth_A;
    truth.B = truth_B;

    std::vector<FitSample> samples;
    double densities[] = {3000, 3200, 3400, 3600, 3800, 4000, 4200, 4400,
                          4600, 4800, 5000, 5200, 5400, 5600, 5800};
    double energies[] = {2e5, 3e5, 4e5, 5e5, 6e5, 7e5, 8e5};

    for (double rho : densities) {
      for (double u : energies) {
        FitSample sample;
        sample.density = rho;
        sample.u = u;

        sample.pressure = evaluate_raw(truth, rho, u).P;
        sample.weight = 1.0;
        samples.push_back(sample);
      }
    }

    FitOptions options;
    options.rho0_min = 2500.0;
    options.rho0_max = 3300.0;
    options.grid_points = 81;
    options.refinements = 3;

    TillotsonFit result = fit_tillotson(samples, baseline, options);

    const double rel_tol = 1e-6;

    if (std::abs(result.material.rho0 - truth_rho0) / truth_rho0 > rel_tol) {
      throw std::runtime_error("rho0 does not match truth within tolerance");
    }

    if (std::abs(result.material.A - truth_A) / truth_A > rel_tol) {
      throw std::runtime_error("A does not match truth within tolerance");
    }

    if (std::abs(result.material.B - truth_B) / truth_B > rel_tol) {
      throw std::runtime_error("B does not match truth within tolerance");
    }

    if (result.weighted_rms_pressure_error > 0.1) {
      throw std::runtime_error("RMS pressure error too large");
    }

    if (result.max_pressure_error > 0.1) {
      throw std::runtime_error("Max pressure error too large");
    }

    std::cout << "Fitted parameters (free rho0):\n";
    std::cout << "  rho0 = " << result.material.rho0 << " kg/m^3\n";
    std::cout << "  A    = " << result.material.A << " Pa\n";
    std::cout << "  B    = " << result.material.B << " Pa\n";
    std::cout << "  Weighted RMS error = " << result.weighted_rms_pressure_error << " Pa\n";
    std::cout << "  Max error = " << result.max_pressure_error << " Pa\n";
    std::cout << "  Samples = " << result.samples << "\n\n";

    Tillotson baseline_fixed = baseline;
    baseline_fixed.rho0 = truth_rho0;

    TillotsonFit result_fixed = fit_tillotson(samples, baseline_fixed, options);

    if (std::abs(result_fixed.material.rho0 - truth_rho0) / truth_rho0 > rel_tol) {
      throw std::runtime_error("Fixed rho0 does not match truth");
    }

    std::cout << "Fitted parameters (fixed rho0 = " << truth_rho0 << "):\n";
    std::cout << "  A    = " << result_fixed.material.A << " Pa\n";
    std::cout << "  B    = " << result_fixed.material.B << " Pa\n";
    std::cout << "  Weighted RMS error = " << result_fixed.weighted_rms_pressure_error << " Pa\n";
    std::cout << "  Max error = " << result_fixed.max_pressure_error << " Pa\n";

    try {
      std::vector<FitSample> empty_samples;
      auto invalid_result = fit_tillotson(empty_samples, baseline, options);
      throw std::runtime_error("Should have thrown for empty samples");
    } catch (const std::invalid_argument &e) {
    }

    try {
      std::vector<FitSample> negative_samples;
      FitSample neg;
      neg.density = -1000.0;
      neg.u = 1e5;
      neg.pressure = 1e9;
      neg.weight = 1.0;
      negative_samples.push_back(neg);
      auto invalid_result = fit_tillotson(negative_samples, baseline, options);
      throw std::runtime_error("Should have thrown for negative density");
    } catch (const std::invalid_argument &e) {
    }

    try {
      std::vector<FitSample> zero_weight_samples;
      FitSample zw;
      zw.density = 3000.0;
      zw.u = 1e5;
      zw.pressure = 1e9;
      zw.weight = 0.0;
      zero_weight_samples.push_back(zw);
      auto invalid_result = fit_tillotson(zero_weight_samples, baseline, options);
      throw std::runtime_error("Should have thrown for zero weight");
    } catch (const std::invalid_argument &e) {
    }

    try {
      FitOptions invalid_options;
      invalid_options.rho0_min = 3000.0;
      invalid_options.rho0_max = 2000.0;
      invalid_options.grid_points = 81;
      invalid_options.refinements = 3;
      auto invalid_result = fit_tillotson(samples, baseline, invalid_options);
      throw std::runtime_error("Should have thrown for invalid options");
    } catch (const std::invalid_argument &e) {
    }

    std::cout << "\nAll tests passed successfully!\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "Test failed: " << e.what() << std::endl;
    return 1;
  }
}
