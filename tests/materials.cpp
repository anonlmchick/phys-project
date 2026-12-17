#include "planetary/materials.hpp"
#include <cmath>
#include <iostream>
#include <cstdint>
#include <algorithm>

using namespace planetary;

namespace {
bool check_close(double a, double b, double rel_tol = 1e-12) {
  if (std::isnan(a) || std::isnan(b))
    return false;
  if (std::isinf(a) || std::isinf(b))
    return a == b;
  double scale = std::max({1.0, std::abs(a), std::abs(b)});
  return std::abs(a - b) <= rel_tol * scale;
}

int fail(const char *msg) {
  std::cerr << msg << std::endl;
  return 1;
}
}

int main() {
  const auto &mats = baseline_materials;
  if (mats.empty())
    return fail("no baseline materials");
  if (baseline_material_table_version.empty())
    return fail("baseline material table version empty");

  for (const auto &rec : mats) {
    if (!eos::valid_params(rec.eos))
      return fail("invalid Tillotson params");

    eos::State s0 = eos::evaluate(rec.eos, rec.eos.rho0, 0.0);
    if (!check_close(s0.pressure, 0.0))
      return fail("P != 0 at rho0,u=0");
    if (!check_close(s0.sound_speed_sq, rec.eos.A / rec.eos.rho0))
      return fail("c^2 != A/rho0 at rho0,u=0");

    double r = 1.2 * rec.eos.rho0;
    eos::State s1 = eos::evaluate(rec.eos, r, 0.0);
    double expected_p = 0.2 * rec.eos.A + 0.04 * rec.eos.B;
    if (!check_close(s1.pressure, expected_p))
      return fail("P mismatch at 1.2*rho0,u=0");
  }

  for (int id = 1; id <= 6; ++id) {
    auto mid = static_cast<MaterialId>(id);
    const MaterialRecord *p = find_material(mid);
    if (!p)
      return fail("find_material returned null for valid ID");
    bool found = false;
    for (const auto &rec : mats) {
      if (&rec == p) {
        found = true;
        break;
      }
    }
    if (!found)
      return fail("find_material pointer not in baseline_materials");
  }

  const MaterialRecord *ice = find_material(MaterialId::ice);
  if (!ice)
    return fail("ice not found");
  const auto &e = ice->eos;
  if (!eos::valid_params(e))
    return fail("ice invalid params");
  if (std::abs(e.alpha - 5.0) > 1e-12 || std::abs(e.beta - 10.0) > 1e-12)
    return fail("ice alpha/beta mismatch");

  double rho = 0.8 * e.rho0;
  double u = 1.2 * e.u_cv;
  double eta = rho / e.rho0;
  double z = 1.0 / eta - 1.0;
  double mu = eta - 1.0;
  double w = 1.0 + u / (e.u0 * eta * eta);
  double term1 = e.a * rho * u;
  double term2 = (e.b * rho * u / w + e.A * mu * std::exp(-10.0 * z)) * std::exp(-5.0 * z * z);
  double expected_p = term1 + term2;

  eos::State s_hot = eos::evaluate(e, rho, u);
  if (!check_close(s_hot.pressure, expected_p))
    return fail("ice hot branch pressure mismatch");

  if (find_material(static_cast<MaterialId>(0)) != nullptr)
    return fail("unknown ID 0 should return nullptr");

  const auto &tillotson = planetary::find_material(planetary::MaterialId::basalt)->eos;
  auto material = tillotson;
  auto state = planetary::eos::evaluate(material, 1517.23, 594235.0);
  if (state.flags != 6u || state.pressure != 0.0)
    return fail("default state mismatch");
  material.vacuum_sound_speed = 1.0;
  state = planetary::eos::evaluate(material, 1517.23, 594235.0);
  if (state.flags != 10u || state.pressure != 0.0 || state.sound_speed_sq != 1.0)
    return fail("vacuum sound speed mismatch");
  material.p_min = -1e8;
  state = planetary::eos::evaluate(material, 1517.23, 594235.0);
  if (state.flags != 6u)
    return fail("p_min reset mismatch");

  return 0;
}
