#include "planetary/love_reference.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <stdexcept>

using namespace planetary::love;

static int failures = 0;
static void check(bool ok, const char *msg) {
  if (!ok) {
    std::printf("FAIL: %s\n", msg);
    ++failures;
  }
}

int main() {
  std::printf("=== homogeneous ===\n");
  {
    std::vector<Segment> s = {{1.0, {5.5, 0.0, 0.0, 0.0}}};
    auto r = fluid_love(s, 1.0e6, 200);
    std::printf("k2=%.12f h2=%.12f moi=%.12f\n", r.k2, r.h2, r.moi_factor);
    check(std::abs(r.k2 - 1.5) < 1e-12, "homog k2");
    check(std::abs(r.h2 - 2.5) < 1e-12, "homog h2");
    check(std::abs(r.moi_factor - 0.4) < 1e-12, "homog moi");
  }

  std::printf("=== two-layer convergence ===\n");
  {
    std::vector<Segment> s = {
        {0.5, {10.0, 0.0, 0.0, 0.0}},
        {1.0, {4.0, 0.0, 0.0, 0.0}},
    };
    auto r1 = fluid_love(s, 1.0e6, 20000);
    auto r2 = fluid_love(s, 1.0e6, 40000);
    std::printf("k2(20000)=%.12f k2(40000)=%.12f diff=%.3e\n", r1.k2, r2.k2,
                std::abs(r1.k2 - r2.k2));
    check(std::abs(r1.k2 - r2.k2) < 1e-10, "two-layer convergence");
    check(r2.k2 > 0.0 && r2.k2 < 1.5, "two-layer k2 range");

    check(std::abs(r2.k2 - 1.0944058903182) < 1e-10, "two-layer vs shell method");
  }

  std::printf("=== PREM ===\n");
  {
    auto segs = prem_segments();
    std::vector<int> steps = {50, 100, 200, 400, 800, 1600};
    std::vector<double> k2s;
    Result last;
    for (int n : steps) {
      auto r = fluid_love(segs, 6371000.0, n);
      k2s.push_back(r.k2);
      last = r;
      std::printf("steps=%5d k2=%.12f eta=%.9f mass=%.6e moi=%.9f\n", n, r.k2, r.eta_surface,
                  r.mass_kg, r.moi_factor);
    }
    check(std::abs(last.mass_kg - 5.972e24) / 5.972e24 < 1e-3, "PREM mass");
    check(std::abs(last.moi_factor - 0.3308) < 1e-3, "PREM moi");
    check(std::abs(k2s[4] - k2s[5]) < 1e-10, "PREM convergence 800/1600");

    double e1 = std::abs(k2s[2] - k2s[3]);
    double e2 = std::abs(k2s[3] - k2s[4]);
    double order = std::log2(e1 / e2);
    std::printf("observed order (200/400/800) = %.3f\n", order);
    check(order >= 3.5, "PREM RK4 order");
    check(k2s[5] >= 0.92 && k2s[5] <= 0.95, "PREM k2 range");
    double kdr = darwin_radau_k2(last.moi_factor);
    std::printf("darwin_radau_k2(moi=%.9f) = %.12f  |diff|=%.3e\n", last.moi_factor, kdr,
                std::abs(last.k2 - kdr));
    check(std::abs(last.k2 - kdr) < 1e-3, "PREM vs darwin-radau");

    check(std::abs(last.k2 - 0.9330999967) < 1e-8, "PREM vs shell method");
    check(std::abs(last.h2 - (1.0 + last.k2)) < 1e-14, "h2 == 1+k2");
  }

  std::printf("=== invalid inputs ===\n");
  {
    bool threw = false;
    try {
      fluid_love({}, 1.0e6, 10);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "empty segs throws");
    threw = false;
    try {
      fluid_love({{0.5, {5.0, 0, 0, 0}}, {0.4, {5.0, 0, 0, 0}}}, 1.0e6, 10);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "non-increasing throws");
    threw = false;
    try {
      fluid_love({{0.7, {5.0, 0, 0, 0}}}, 1.0e6, 10);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "last != 1 throws");
    threw = false;
    try {
      fluid_love({{1.0, {5.0, 0, 0, 0}}}, 1.0e6, 0);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "steps<1 throws");
    threw = false;
    try {
      fluid_love({{1.0, {5.0, 0, 0, 0}}}, 1.0e6, -1);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "steps<0 throws");
    threw = false;
    try {
      fluid_love({{1.0, {0.0, 0, 0, 0}}}, 1.0e6, 10);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "zero density at endpoint throws");
    threw = false;
    try {
      fluid_love({{1.0, {5.0, 1.0, 0, 0}}}, 1.0e6, 10);
    } catch (std::invalid_argument &) {
      threw = true;
    }
    check(threw, "a1!=0 first segment throws");
  }

  if (failures == 0)
    std::printf("\nALL TESTS PASSED\n");
  else
    std::printf("\n%d FAILURES\n", failures);
  return failures ? 1 : 0;
}
