#include <planetary/eos_fit.hpp>
#include <planetary/materials.hpp>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace planetary::eos;
static int failures = 0;
#define CHECK(c, m)                                                                                \
  do {                                                                                             \
    if (!(c)) {                                                                                    \
      std::printf("FAIL: %s\n", m);                                                                \
      ++failures;                                                                                  \
    }                                                                                              \
  } while (0)

int main() {
  const Tillotson basalt = planetary::find_material(planetary::MaterialId::basalt)->eos;
  const Tillotson olivine = planetary::find_material(planetary::MaterialId::olivine)->eos;

  {
    Tillotson truth = basalt;
    truth.rho0 = 2900;
    truth.A = 4e10;
    truth.B = 1.1e11;
    std::vector<FitSample> s;
    for (double rho = 3000; rho <= 5800; rho += 200)
      for (double u = 2e5; u <= 8e5; u += 1e5)
        s.push_back({rho, u, evaluate_raw(truth, rho, u).P, 1.0});
    FitOptions o{2700, 3100, 129, 3, 2500.0};
    auto f = fit_tillotson(s, basalt, o);
    double ra = std::fabs(f.material.A / truth.A - 1), rb = std::fabs(f.material.B / truth.B - 1);
    std::printf("test1 rho0=%.6f A=%.9e B=%.9e relA=%.2e relB=%.2e slope=%.3e\n", f.material.rho0,
                f.material.A, f.material.B, ra, rb, f.min_cold_slope);
    CHECK(ra < 1e-6 && rb < 1e-6 && std::fabs(f.material.rho0 - 2900) < 1e-3,
          "test1 truth recovery");
    CHECK(f.min_cold_slope >= 0, "test1 slope");
  }

  {
    const double u = 1.9e6, rs = 0.85 * 3574.0;
    std::vector<FitSample> s;
    for (int i = 0; i <= 20; ++i) {
      double rho = 3600 + 20.0 * i, x = rho / 3574.0 - 1;
      Tillotson th = olivine;
      th.rho0 = 3574;
      th.A = 0;
      th.B = 0;
      s.push_back({rho, u, 6e11 * x * x + evaluate_raw(th, rho, u).P, 1.0});
    }
    FitOptions o0{3400, 3700, 129, 3, 0.0};
    auto f0 = fit_tillotson(s, olivine, o0);
    double slope0 = f0.material.A + 2 * f0.material.B * (rs / f0.material.rho0 - 1);
    auto e0 = evaluate(f0.material, rs, 0.0);
    std::printf("test2 unconstrained rho0=%.3f A=%.4e B=%.4e slope@rs=%.4e flags@rs,u=0=0x%x\n",
                f0.material.rho0, f0.material.A, f0.material.B, slope0, e0.flags);
    CHECK(slope0 < 0, "test2 unconstrained fit expected to violate slope");
    FitOptions o{3400, 3700, 129, 3, rs};
    auto f = fit_tillotson(s, olivine, o);
    double slope = f.material.A + 2 * f.material.B * (rs / f.material.rho0 - 1);
    std::printf(
        "test2 constrained rho0=%.3f A=%.4e B=%.4e slope@rs=%.4e min_cold_slope=%.4e rms=%.4e\n",
        f.material.rho0, f.material.A, f.material.B, slope, f.min_cold_slope,
        f.weighted_rms_pressure_error);
    CHECK(slope >= -1e-12 * (f.material.A + f.material.B) * 1e11, "test2 slope constraint");
    CHECK(f.min_cold_slope >= -1e-3 * f.material.B, "test2 min_cold_slope");
    CHECK(valid_params(f.material), "test2 valid params");

    int checked = 0, tensile = 0;
    for (double uu : {1e5, 1e6, 1.9e6, 4e6})
      for (double rho = rs; rho <= 4100; rho += 5) {
        auto raw = evaluate_raw(f.material, rho, uu);
        if (raw.P < 0) {
          ++tensile;
          continue;
        }
        ++checked;
        auto e = evaluate(f.material, rho, uu);
        if (e.flags & 0x4u) {
          std::printf("test2 c^2<=0 at rho=%.1f u=%.3g P=%.3e\n", rho, uu, raw.P);
          CHECK(false, "test2 c^2");
          break;
        }
        auto e0 = evaluate(f0.material, rho, uu);
        (void)e0;
      }
    int bad0 = 0;
    for (double uu : {1e5, 1e6, 1.9e6, 4e6})
      for (double rho = rs; rho <= 4100; rho += 5)
        if (evaluate_raw(f0.material, rho, uu).P >= 0 &&
            (evaluate(f0.material, rho, uu).flags & 0x4u))
          ++bad0;
    std::printf("test2 c^2 check: %d non-tensile states ok, %d tensile skipped; unconstrained fit "
                "has %d non-tensile states with c^2<=0\n",
                checked, tensile, bad0);
    CHECK(bad0 > 0, "test2 unconstrained expected to have imaginary sound speed");
  }

  {
    std::vector<FitSample> s{{3000, 1e6, 1e9, 1}};
    for (double bad : {std::nan(""), -1.0, (double)INFINITY}) {
      bool threw = false;
      try {
        fit_tillotson(s, basalt, FitOptions{2800, 3000, 129, 3, bad});
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw, "test3 invalid stability_density");
    }
  }
  if (failures)
    std::printf("%d failure(s)\n", failures);
  else
    std::printf("all passed\n");
  return failures ? 1 : 0;
}
