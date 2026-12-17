#include "planetary/impact_seed.hpp"
#include "planetary/prem.hpp"
#include "planetary/theia.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace planetary {
namespace impact {

namespace {

constexpr MaterialId kMaterial[7] = {MaterialId::iron,    MaterialId::iron,    MaterialId::olivine,
                                     MaterialId::olivine, MaterialId::olivine, MaterialId::basalt,
                                     MaterialId::water};

static std::vector<std::string> tokenize(const std::string &text) {
  std::istringstream is(text);
  std::vector<std::string> tokens;
  std::string tok;
  while (is >> tok)
    tokens.push_back(tok);
  return tokens;
}

static double parse_double(const std::string &tok, const char *what) {
  try {
    std::size_t idx = 0;
    double v = std::stod(tok, &idx);
    if (idx != tok.size())
      throw std::invalid_argument("trailing");
    if (!std::isfinite(v))
      throw std::invalid_argument("non-finite");
    return v;
  } catch (...) {
    throw std::invalid_argument(std::string("invalid double for ") + what + ": " + tok);
  }
}

static std::size_t parse_size(const std::string &tok, const char *what) {
  try {
    std::size_t idx = 0;
    unsigned long long v = std::stoull(tok, &idx);
    if (idx != tok.size())
      throw std::invalid_argument("trailing");
    return static_cast<std::size_t>(v);
  } catch (...) {
    throw std::invalid_argument(std::string("invalid integer for ") + what + ": " + tok);
  }
}

static double cv_from_layer(std::size_t layer) {
  static constexpr double kCv[7] = {449.0, 449.0, 1000.0, 1000.0, 1000.0, 790.0, 4184.0};
  return kCv[layer];
}

static MaterialId material_from_layer(std::size_t layer) { return kMaterial[layer]; }

}

static void load_body(ImpactSeed &seed, const std::string &text, bool theia) {
  const auto &orbit = seed.orbit;
  const double spin = theia ? orbit.spin2 : orbit.spin1;
  const double *origin = theia ? orbit.pos2 : orbit.pos1;
  const double *velocity0 = theia ? orbit.vel2 : orbit.vel1;
  const double mass = theia ? orbit.mass2 : orbit.mass1;
  const double radius = theia ? orbit.radius2 : orbit.radius1;
  const std::size_t expected = theia ? seed.particles.size() - seed.earth_count : seed.earth_count;
  const TheiaProfile profile(orbit.mass2, orbit.radius2);

  const auto tokens = tokenize(text);
  if (tokens.size() < 3) {
    throw std::invalid_argument("rotating seed table truncated: need header");
  }

  std::size_t pos = 0;
  const std::size_t new_count = parse_size(tokens[pos++], "count");
  const double omega = parse_double(tokens[pos++], "omega");

  if (!std::isfinite(omega) || (!theia && omega == 0.0)) {
    throw std::invalid_argument("invalid spin for body");
  }
  if (std::abs(omega - spin) > 1e-12 * std::max(1.0, std::abs(spin))) {
    throw std::invalid_argument("omega does not match body spin");
  }
  if (new_count == 0 || new_count % 2 != 0) {
    throw std::invalid_argument("body count must be positive and even");
  }
  if (new_count != expected) {
    throw std::invalid_argument("body count mismatch");
  }

  const bool has_eta = tokens[pos] == "eta";
  if (has_eta)
    ++pos;
  const std::size_t row_tokens = has_eta ? 8 : 7;
  if (tokens.size() != pos + new_count * row_tokens) {
    throw std::invalid_argument("rotating seed table has wrong number of tokens");
  }

  struct Row {
    std::size_t layer;
    double x, y, z;
    double mass, h, u, eta;
  };
  std::vector<Row> rows(new_count);

  double mass_sum = 0.0;
  std::array<double, 3> com{0.0, 0.0, 0.0};
  std::array<double, 3> mom{0.0, 0.0, 0.0};

  for (std::size_t i = 0; i < new_count; ++i) {
    Row &row = rows[i];
    row.layer = parse_size(tokens[pos++], "layer");
    row.x = parse_double(tokens[pos++], "x");
    row.y = parse_double(tokens[pos++], "y");
    row.z = parse_double(tokens[pos++], "z");
    row.mass = parse_double(tokens[pos++], "mass");
    row.h = parse_double(tokens[pos++], "h");
    row.u = parse_double(tokens[pos++], "u");
    row.eta = has_eta ? parse_double(tokens[pos++], "eta") : 0.0;
    if (has_eta && !(row.eta > 0.0))
      throw std::invalid_argument("eta must be positive");

    if (theia ? (row.layer != 7 && row.layer != 8) : (row.layer >= 7)) {
      throw std::invalid_argument("layer out of range");
    }
    if (!(row.mass > 0.0)) {
      throw std::invalid_argument("mass must be positive");
    }
    if (!(row.h > 0.0)) {
      throw std::invalid_argument("h must be positive");
    }
    if (!(row.u > 0.0)) {
      throw std::invalid_argument("u must be positive");
    }

    const double r = std::sqrt(row.x * row.x + row.y * row.y + row.z * row.z);
    if (!std::isfinite(r) || r < 0.0) {
      throw std::invalid_argument("position non-finite");
    }

    if (r > radius)
      throw std::invalid_argument("particle outside body");
    const std::size_t layer = theia ? (profile.sample(r).core ? 7u : 8u)
                                    : static_cast<std::size_t>(prem::sample(r).layer);
    if (row.layer != layer)
      throw std::invalid_argument("seed layer does not match radius");

    mass_sum += row.mass;
    com[0] += row.mass * row.x;
    com[1] += row.mass * row.y;
    com[2] += row.mass * row.z;

    const double vx = -omega * row.y;
    const double vy = omega * row.x;
    mom[0] += row.mass * vx;
    mom[1] += row.mass * vy;
    mom[2] += row.mass * 0.0;
  }

  if (!(mass_sum > 0.0) || !std::isfinite(mass_sum)) {
    throw std::invalid_argument("body mass sum invalid");
  }
  if (std::abs(mass_sum - mass) > 1e-9 * mass) {
    throw std::invalid_argument("body mass in table does not match orbit mass "
                                "(relative tolerance 1e-9)");
  }

  const double inv = 1.0 / mass_sum;
  com[0] *= inv;
  com[1] *= inv;
  com[2] *= inv;
  const double com_norm = std::sqrt(com[0] * com[0] + com[1] * com[1] + com[2] * com[2]);
  if (com_norm > 1e-6 * radius) {
    throw std::invalid_argument("COM not nearly zero");
  }

  mom[0] *= inv;
  mom[1] *= inv;
  mom[2] *= inv;

  std::vector<std::size_t> body_indices;
  body_indices.reserve(new_count);
  for (std::size_t i = 0; i < seed.particles.size(); ++i) {
    if (seed.particles[i].body == static_cast<unsigned>(theia))
      body_indices.push_back(i);
  }
  if (body_indices.size() != new_count) {
    throw std::invalid_argument("number of existing particles does not match table");
  }

  for (std::size_t k = 0; k < new_count; ++k) {
    const Row &row = rows[k];
    const std::size_t pidx = body_indices[k];
    ImpactParticleSeed &p = seed.particles[pidx];

    const double r = std::sqrt(row.x * row.x + row.y * row.y + row.z * row.z);
    const auto layer = row.layer;
    const double cv = theia ? (layer == 7 ? 449.0 : 1000.0) : cv_from_layer(layer);
    const double temperature = row.u / cv;
    if (!std::isfinite(temperature) || !(temperature > 0.0)) {
      throw std::invalid_argument("computed temperature invalid");
    }

    std::array<double, 3> local = {row.x, row.y, row.z};

    std::array<double, 3> velocity = {velocity0[0] - omega * local[1] - mom[0],
                                      velocity0[1] + omega * local[0] - mom[1], velocity0[2]};
    p.layer = static_cast<std::uint32_t>(layer);
    p.material =
        theia ? (layer == 7 ? MaterialId::iron : MaterialId::olivine) : material_from_layer(layer);
    p.mass = row.mass;
    p.position = {origin[0] + local[0], origin[1] + local[1], origin[2] + local[2]};
    p.velocity = velocity;
    if (theia) {
      auto sample = profile.sample(r);
      p.density_reference = sample.density;
      p.pressure_reference = sample.pressure;
    } else {
      auto sample = prem::sample(r);
      p.density_reference = sample.density;
      p.pressure_reference = sample.pressure;
    }
    p.temperature = temperature;
    p.internal_energy = row.u;
    p.h = row.h;
    p.eta_override = row.eta;
  }
}

void load_rotating_earth(ImpactSeed &seed, const std::string &text) {
  load_body(seed, text, false);
}
void load_theia(ImpactSeed &seed, const std::string &text) { load_body(seed, text, true); }
}
}
