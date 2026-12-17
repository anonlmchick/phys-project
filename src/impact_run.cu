#include <charconv>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include "planetary/manifest.hpp"
#include "planetary/artifact_io.hpp"
#include "planetary/archive.hpp"
#include "planetary/impact_seed.hpp"
#include "planetary/hydro_simulation.hpp"
#include "planetary/materials.hpp"
#include "planetary/gravity.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <bit>
#include <cmath>
#include <chrono>
#include <iomanip>

using namespace planetary;
using namespace planetary::impact;
using namespace planetary::sph;
#include "planetary/run_view.hpp"
#include "planetary/run_writer.hpp"
#include <memory>
#include <cmath>
#include <unistd.h>
namespace {

namespace fs = std::filesystem;
namespace pa = planetary::archive;

struct CustomImpactConfig {
  double earth_mass_kg = 0.0;
  double impactor_mass_kg = 0.0;
  double impactor_radius_m = 0.0;
  double separation_factor = 0.0;
  double angle_deg = 0.0;
  double v_inf_mps = 0.0;
  double earth_spin_rad_s = 0.0;
  double impactor_spin_rad_s = 0.0;
  double max_dt_s = 0.0;

  std::string canonical_doubles() const {
    char buf[9][32];
    auto fmt = [](char (&out)[32], double v) {
      auto [p, ec] = std::to_chars(out, out + sizeof(out), v);
      if (ec != std::errc()) {
        throw std::runtime_error("failed to serialize custom impact double");
      }
      *p = '\0';
    };
    fmt(buf[0], earth_mass_kg);
    fmt(buf[1], impactor_mass_kg);
    fmt(buf[2], impactor_radius_m);
    fmt(buf[3], separation_factor);
    fmt(buf[4], angle_deg);
    fmt(buf[5], v_inf_mps);
    fmt(buf[6], earth_spin_rad_s);
    fmt(buf[7], impactor_spin_rad_s);
    fmt(buf[8], max_dt_s);
    std::string s;
    for (int i = 0; i < 9; ++i) {
      if (i)
        s.push_back(',');
      s.append(buf[i]);
    }
    return s;
  }
};

struct Args {
  std::uint64_t count = 0;
  std::uint64_t steps = 0;
  fs::path archive_root;
  bool vacuum_acoustic_floor = false;
  bool gravity_tree = false;
  bool stagger_shells = false;
  std::vector<std::uint8_t> earth_table, theia_table;
  double pair_omega = 0.;

  std::optional<CustomImpactConfig> custom_impact;
};

std::uint64_t parse_u64_strict(std::string_view text, const char *what) {
  if (text.empty()) {
    throw std::runtime_error(std::string("empty ") + what);
  }
  std::uint64_t value = 0;
  auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
  if (ec != std::errc() || ptr != text.data() + text.size()) {
    throw std::runtime_error(std::string("invalid decimal ") + what + ": " + std::string(text));
  }
  return value;
}

CustomImpactConfig parse_custom_impact(std::string_view payload) {
  static constexpr double kEarthRadiusM = 6371000.0;
  std::vector<double> vals;
  vals.reserve(9);
  const char *begin = payload.data();
  const char *end = payload.data() + payload.size();
  const char *cur = begin;
  while (cur <= end) {
    const char *comma = cur;
    while (comma < end && *comma != ',')
      ++comma;
    std::string_view tok(cur, static_cast<size_t>(comma - cur));
    if (tok.empty()) {
      throw std::runtime_error("--impact: empty field in comma-separated list");
    }
    double v = 0.0;
    auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), v);
    if (ec != std::errc() || ptr != tok.data() + tok.size() || !std::isfinite(v)) {
      throw std::runtime_error("--impact: invalid or non-finite double");
    }
    vals.push_back(v);
    if (comma == end)
      break;
    cur = comma + 1;
  }
  if (vals.size() != 9) {
    throw std::runtime_error("--impact: expected exactly nine comma-separated doubles");
  }

  CustomImpactConfig c;
  c.earth_mass_kg = vals[0];
  c.impactor_mass_kg = vals[1];
  c.impactor_radius_m = vals[2];
  c.separation_factor = vals[3];
  c.angle_deg = vals[4];
  c.v_inf_mps = vals[5];
  c.earth_spin_rad_s = vals[6];
  c.impactor_spin_rad_s = vals[7];
  c.max_dt_s = vals[8];

  if (c.earth_mass_kg < 1e20 || c.earth_mass_kg > 1e28) {
    throw std::runtime_error("--impact: earth mass out of range [1e20,1e28] kg");
  }
  if (c.impactor_mass_kg < 1e10 || c.impactor_mass_kg > 1e28) {
    throw std::runtime_error("--impact: impactor mass out of range [1e10,1e28] kg");
  }
  if (c.impactor_radius_m < 1e1 || c.impactor_radius_m > 1e9) {
    throw std::runtime_error("--impact: impactor radius out of range [1e1,1e9] m");
  }
  if (!(c.separation_factor > 1.0) || c.separation_factor > 1e4) {
    throw std::runtime_error("--impact: separation factor must be in (1, 1e4]");
  }
  const double r_earth = kEarthRadiusM;
  if (!(c.impactor_mass_kg > 0.0)) {
    throw std::runtime_error("--impact: impactor mass must be positive");
  }
  (void)r_earth;
  if (c.angle_deg < 0.0 || c.angle_deg > 89.0) {
    throw std::runtime_error("--impact: angle_deg must be in [0, 89]");
  }
  if (c.v_inf_mps < 0.0) {
    throw std::runtime_error("--impact: v_inf_mps must be >= 0");
  }
  if (c.max_dt_s < 1e-6 || c.max_dt_s > 10.0) {
    throw std::runtime_error("--impact: max_dt_s must be in [1e-6, 10]");
  }
  return c;
}

Args parse_args(int argc, char **argv) {
  if (argc < 4 || argc > 11) {
    throw std::runtime_error(
        "usage: planetary_impact_run <even-count> <steps> <archive-root> [--vacuum-acoustic-floor] "
        "[--gravity-tree] [--stagger-shells] [--impact=CSV] [--earth-file=PATH] "
        "[--theia-file=PATH] [--pair-omega=RAD_S]");
  }
  Args args;
  args.count = parse_u64_strict(argv[1], "even-count");
  if (args.count == 0 || (args.count % 2) != 0) {
    throw std::runtime_error("even-count must be a positive even integer");
  }
  args.steps = parse_u64_strict(argv[2], "steps");
  if (args.steps == 0) {
    throw std::runtime_error("steps must be a positive integer");
  }
  args.archive_root = fs::path(argv[3]);
  for (int i = 4; i < argc; ++i) {
    std::string fl = argv[i];
    if (fl.starts_with("--pair-omega=")) {
      const char *end = fl.data() + fl.size();
      if (args.pair_omega > 0.)
        throw std::runtime_error("duplicate --pair-omega");
      auto parsed = std::from_chars(fl.data() + 13, end, args.pair_omega);
      if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(args.pair_omega) ||
          !(args.pair_omega > 0.))
        throw std::runtime_error("invalid pair frequency");
    } else if (fl.starts_with("--theia-file=")) {
      if (!args.theia_table.empty())
        throw std::runtime_error("duplicate --theia-file");
      args.theia_table = pa::read_bytes(fl.substr(13), 128u << 20);
      if (args.theia_table.empty())
        throw std::runtime_error("empty Theia table");
    } else if (fl.starts_with("--earth-file=")) {
      if (!args.earth_table.empty())
        throw std::runtime_error("duplicate --earth-file");
      args.earth_table = pa::read_bytes(fl.substr(13), 128u << 20);
      if (args.earth_table.empty())
        throw std::runtime_error("empty Earth table");
    } else if (fl == "--vacuum-acoustic-floor") {
      if (args.vacuum_acoustic_floor)
        throw std::runtime_error("duplicate flag: " + fl);
      args.vacuum_acoustic_floor = true;
    } else if (fl == "--gravity-tree") {
      if (args.gravity_tree)
        throw std::runtime_error("duplicate flag: " + fl);
      args.gravity_tree = true;
    } else if (fl == "--stagger-shells") {
      if (args.stagger_shells)
        throw std::runtime_error("--stagger-shells specified more than once");
      args.stagger_shells = true;
    } else if (fl.rfind("--impact=", 0) == 0) {
      if (args.custom_impact.has_value()) {
        throw std::runtime_error("--impact specified more than once");
      }
      std::string_view payload(fl.data() + 9, fl.size() - 9);
      args.custom_impact = parse_custom_impact(payload);
    } else
      throw std::runtime_error("unknown flag: " + fl);
  }
  if (!args.earth_table.empty() &&
      (!args.custom_impact || args.stagger_shells || args.gravity_tree))
    throw std::runtime_error(
        "--earth-file requires --impact and direct gravity without --stagger-shells");
  if (!args.theia_table.empty() && (args.earth_table.empty() || args.vacuum_acoustic_floor))
    throw std::runtime_error("prepared Theia needs a prepared Earth and no acoustic floor");
  if (args.pair_omega > 0. && (args.theia_table.empty() || args.pair_omega > 1.0))
    throw std::runtime_error("pair term requires both prepared bodies and frequency <= 1/s");
  return args;
}

std::string make_physics_key(std::uint64_t count, std::uint64_t seed, std::string_view model,
                             std::string_view solver, std::string_view table_version,
                             bool vacuum_acoustic_floor,
                             const std::optional<CustomImpactConfig> &custom_impact) {
  std::vector<std::pair<std::string, std::string>> kv;
  kv.emplace_back("count", std::to_string(count));
  kv.emplace_back("seed", std::to_string(seed));
  kv.emplace_back("model", std::string(model));
  kv.emplace_back("solver", std::string(solver));
  kv.emplace_back("table-version", std::string(table_version));
  kv.emplace_back("acoustic-mode", vacuum_acoustic_floor ? "floor-1" : "off");

  if (custom_impact.has_value()) {
    kv.emplace_back("impact-mode", "custom-v1");
    kv.emplace_back("impact-doubles", custom_impact->canonical_doubles());
  }
  return pa::physics_key(kv);
}
struct ResumeCandidate {
  fs::path directory;
  pa::Manifest manifest;
  pa::Checkpoint checkpoint;
};

struct ReuseDecision {
  bool reuse = false;
  std::optional<fs::path> run_directory;
  std::optional<ResumeCandidate> resume;
};

ReuseDecision scan_for_reuse(const fs::path &root, std::string_view key,
                             std::uint64_t requested_step) {
  ReuseDecision decision;
  std::error_code ec;
  if (!fs::exists(root, ec) || ec)
    return decision;

  std::vector<fs::path> children;
  for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
       !ec && it != end; it.increment(ec)) {
    const fs::path &p = it->path();
    std::error_code sec;
    if (fs::is_symlink(p, sec) || sec)
      continue;
    std::error_code tec;
    if (!fs::is_directory(p, tec) || tec)
      continue;
    children.push_back(p);
  }
  std::sort(children.begin(), children.end());

  std::optional<ResumeCandidate> best_resume;
  for (const fs::path &child : children) {
    try {
      fs::path manifest_path = child / "manifest.json";
      std::error_code mec;
      if (!fs::exists(manifest_path, mec) || mec)
        continue;

      auto bytes = pa::read_bytes(manifest_path, 8 * 1024 * 1024);
      pa::Manifest m = pa::decode_manifest(bytes);

      if (!(m.physics_key == key && m.first_time == 0))
        continue;

      m = pa::verify_run(child);

      if (!(m.physics_key == key && m.first_time == 0))
        continue;
      if (m.frames.empty())
        continue;

      auto latest_record = m.frames.back();
      auto latest_frame = pa::load_verified_frame(child, latest_record);

      if (m.complete && latest_frame.step >= requested_step) {
        decision.reuse = true;
        decision.run_directory = child;
        decision.resume.reset();
        return decision;
      }

      if (m.checkpoint) {
        pa::Checkpoint cp = pa::load_verified_checkpoint(child, *m.checkpoint);
        if (cp.step > 0 && cp.step < requested_step && cp.step == latest_frame.step &&
            cp.time == latest_frame.time) {
          if (!best_resume || cp.step > best_resume->checkpoint.step) {
            best_resume = ResumeCandidate{child, std::move(m), std::move(cp)};
          }
        }
      }
    } catch (const std::runtime_error &e) {
      std::cerr << "scan_for_reuse: runtime_error at " << child << ": " << e.what() << '\n';
    } catch (const std::invalid_argument &e) {
      std::cerr << "scan_for_reuse: invalid_argument at " << child << ": " << e.what() << '\n';
    }
  }

  if (best_resume) {
    decision.resume = std::move(best_resume);
  }
  return decision;
}
pa::Manifest make_manifest(std::string name, std::string key, std::string model,
                           std::string solver) {
  pa::Manifest m{};
  m.run_id = name;
  m.physics_key = key;
  m.producer = "planetary_impact_run";
  m.model_version = model;
  m.solver_version = solver;
  m.device = planetary::cuda_device().name;
  m.coordinate_frame = "barycentric-cartesian-SI";
  m.precision = "FP64";
  m.first_time = 0.0;
  m.last_time = 0.0;
  m.complete = false;
  m.fields = {"x", "v", "rho", "h", "u"};
  return m;
}
double nominal_contact_gap(const planetary::archive::Frame &frame,
                           const planetary::impact::OrbitState &orbit) {
  long double m0 = 0.0L, m1 = 0.0L;
  long double c0x = 0.0L, c0y = 0.0L, c0z = 0.0L;
  long double c1x = 0.0L, c1y = 0.0L, c1z = 0.0L;

  for (const auto &p : frame.particles) {
    if (!p.active)
      continue;
    const long double m = static_cast<long double>(p.mass);
    const long double x = static_cast<long double>(p.x[0]);
    const long double y = static_cast<long double>(p.x[1]);
    const long double z = static_cast<long double>(p.x[2]);
    if (p.body == 0) {
      m0 += m;
      c0x += m * x;
      c0y += m * y;
      c0z += m * z;
    } else if (p.body == 1) {
      m1 += m;
      c1x += m * x;
      c1y += m * y;
      c1z += m * z;
    }
  }

  if (m0 <= 0.0L || m1 <= 0.0L) {
    throw std::runtime_error("nominal contact requires both bodies");
  }

  c0x /= m0;
  c0y /= m0;
  c0z /= m0;
  c1x /= m1;
  c1y /= m1;
  c1z /= m1;

  const long double dx = c1x - c0x;
  const long double dy = c1y - c0y;
  const long double dz = c1z - c0z;
  const double dist = static_cast<double>(std::sqrt(dx * dx + dy * dy + dz * dz));

  return dist - orbit.R_contact;
}

void archive_steps(const Args &args, const ImpactSeed &seed, HydroSimulation &sim,
                   const DensityOptions &options, pa::RunWriter &writer, std::uint64_t initial_step,
                   std::optional<double> archived_contact) {

  std::size_t capacity = seed.particles.size();
  DensityInput *deviceIn = nullptr;
  DensityResult *deviceOut = nullptr;
  if (capacity > 0) {
    cudaError_t err = cudaMallocManaged(&deviceIn, capacity * sizeof(DensityInput));
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMallocManaged(DensityInput) failed: ") +
                               cudaGetErrorString(err));
    }
    err = cudaMallocManaged(&deviceOut, capacity * sizeof(DensityResult));
    if (err != cudaSuccess) {
      cudaFree(deviceIn);
      throw std::runtime_error(std::string("cudaMallocManaged(DensityResult) failed: ") +
                               cudaGetErrorString(err));
    }
  }
  auto free_in =
      std::unique_ptr<DensityInput, void (*)(DensityInput *)>(deviceIn, [](DensityInput *p) {
        if (p)
          cudaFree(p);
      });
  auto free_out =
      std::unique_ptr<DensityResult, void (*)(DensityResult *)>(deviceOut, [](DensityResult *p) {
        if (p)
          cudaFree(p);
      });
  (void)free_in;
  (void)free_out;
  auto capture_frame = [&](const HydroSnapshot &snap) -> pa::Frame {
    if (snap.position.size() != capacity || snap.input.size() != capacity) {
      throw std::runtime_error("HydroSnapshot size mismatch with capacity");
    }

    std::copy(snap.position.begin(), snap.position.end(), deviceIn);
    launch_density(deviceIn, deviceOut, static_cast<int>(capacity), options);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(err));
    }

    pa::Frame frame{};
    frame.step = snap.step;
    frame.time = snap.time;
    frame.particles.reserve(capacity);

    for (std::size_t i = 0; i < capacity; ++i) {
      if (deviceOut[i].flags != 0)
        throw std::runtime_error("archive_steps: density kernel reported failure flags");
      if (!std::isfinite(deviceOut[i].rho) || deviceOut[i].rho <= 0.0)
        throw std::runtime_error("archive_steps: non-finite measured rho");

      auto &pos = snap.position[i];
      auto &hyd = snap.input[i];
      auto &sed = seed.particles[i];

      pa::Particle p{};
      p.id = sed.id;
      p.body = sed.body;
      p.layer = sed.layer;
      p.material = static_cast<uint32_t>(sed.material);
      p.mass = pos.mass;
      p.x = {pos.x.x, pos.x.y, pos.x.z};
      p.v = {hyd.v.x, hyd.v.y, hyd.v.z};
      p.u = hyd.u;
      p.rho = deviceOut[i].rho;
      p.h = pos.initial_h;
      p.active = true;
      frame.particles.push_back(p);
    }

    return frame;
  };
  std::optional<double> contact = archived_contact;
  const auto record_contact = [&](const pa::Frame &frame) {
    if (!args.custom_impact)
      return;
    if (contact.has_value())
      return;
    if (nominal_contact_gap(frame, seed.orbit) <= 0.0) {
      contact = frame.time;
    }
  };
  if (initial_step == 0) {
    auto frame = capture_frame(sim.snapshot());
    record_contact(frame);
    writer.append(frame);
  }
  for (uint64_t i = initial_step; i < args.steps; ++i) {
    StepOutcome outcome = sim.advance();
    if (!outcome.accepted) {
      throw std::runtime_error("step rejected at step " + std::to_string(outcome.step) +
                               " (stage_flags=" + std::to_string(outcome.stage_flags) +
                               ", dt_flags=" + std::to_string(outcome.timestep.flags) + ")");
    }
    pa::Frame frame = capture_frame(sim.snapshot());
    record_contact(frame);
    pa::Checkpoint checkpoint{frame.step, frame.time, outcome.timestep.dt, frame.particles, {}};
    writer.append(frame, &checkpoint);
  }
  writer.finish(contact);
}
void restore_checkpoint(const ResumeCandidate &resume, const ImpactSeed &seed,
                        std::vector<DensityInput> &positions, std::vector<HydroInput> &inputs,
                        pa::RunWriter &writer) {
  const auto &ckpt = resume.checkpoint;
  const auto &parts = ckpt.particles;
  if (parts.size() != seed.particles.size())
    throw std::runtime_error("checkpoint particle count mismatch");
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto &p = parts[i];
    const auto &sp = seed.particles[i];
    if (p.id != sp.id || p.body != sp.body ||
        p.material != static_cast<std::uint32_t>(sp.material) || p.layer != sp.layer)
      throw std::runtime_error("checkpoint particle metadata mismatch");
    if (p.mass != sp.mass)
      throw std::runtime_error("checkpoint particle mass mismatch");
    positions[i].x = {p.x[0], p.x[1], p.x[2]};
    positions[i].initial_h = p.h;
    inputs[i].v = {p.v[0], p.v[1], p.v[2]};
    inputs[i].u = p.u;
  }
  for (const auto &record : resume.manifest.frames) {
    auto frame = pa::load_verified_frame(resume.directory, record);
    if (frame.step == ckpt.step && frame.time == ckpt.time) {
      writer.append(frame, &resume.checkpoint);
      return;
    }
    writer.append(frame);
  }
  throw std::runtime_error("no matching verified frame for checkpoint");
}

int run_new(const Args &args, pa::RunWriter &writer, const std::optional<ResumeCandidate> &resume) {
  const auto count = args.count;

  std::optional<OrbitState> custom_orbit;
  if (args.custom_impact.has_value()) {
    const CustomImpactConfig &ci = *args.custom_impact;
    constexpr double kEarthRadiusM = 6371000.0;
    const double r_sep = ci.separation_factor * (kEarthRadiusM + ci.impactor_radius_m);
    custom_orbit = calculate_orbit(ci.earth_mass_kg, ci.impactor_mass_kg, kEarthRadiusM,
                                   ci.impactor_radius_m, r_sep, ci.angle_deg, ci.v_inf_mps,
                                   ci.earth_spin_rad_s, ci.impactor_spin_rad_s);
  }
  ImpactSeed impact_seed =
      args.custom_impact.has_value()
          ? generate_impact_seed(count, 42, *custom_orbit, 1.2, args.stagger_shells)
          : generate_impact_seed(count, 42, default_earth_theia(), 1.2, args.stagger_shells);

  if (!args.earth_table.empty())
    load_rotating_earth(impact_seed, std::string(args.earth_table.begin(), args.earth_table.end()));
  if (!args.theia_table.empty())
    load_theia(impact_seed, std::string(args.theia_table.begin(), args.theia_table.end()));

  std::vector<DensityInput> positions;
  std::vector<HydroInput> inputs;
  std::vector<double> softening;
  positions.reserve(count);
  inputs.reserve(count);
  softening.reserve(count);

  double min_h = std::numeric_limits<double>::max();
  double max_h = 0.0;

  for (const auto &particle : impact_seed.particles) {
    DensityInput pos;
    pos.x = Vec3{particle.position[0], particle.position[1], particle.position[2]};
    pos.mass = particle.mass;
    pos.initial_h = particle.h;
    pos.eta_override = particle.eta_override;
    positions.push_back(pos);

    HydroInput input;
    input.v = Vec3{particle.velocity[0], particle.velocity[1], particle.velocity[2]};
    input.u = particle.internal_energy;

    const auto *material = find_material(particle.material);
    if (!material) {
      throw std::runtime_error("Invalid material ID in particle seed");
    }
    input.material = material->eos;
    if (args.vacuum_acoustic_floor && (args.earth_table.empty() || particle.body != 0u)) {
      input.material.vacuum_sound_speed = 1.0;
    }

    inputs.push_back(input);
    softening.push_back(particle.h);

    min_h = std::min(min_h, particle.h);
    max_h = std::max(max_h, particle.h);
  }

  HydroSimulationOptions options;
  options.density.eta = 1.2;
  options.density.h_min = 0.01 * min_h;
  options.density.h_max = 8.0 * max_h;
  options.density.relative_tolerance = args.earth_table.empty() ? 1e-3 : 1e-13;
  options.density.max_iterations = 60;
  options.timestep.maximum_dt = 0.01;
  options.timestep.minimum_dt = 1e-9;
  if (args.custom_impact.has_value()) {
    options.timestep.maximum_dt = args.custom_impact->max_dt_s;
  }
  if (args.gravity_tree)
    options.gravity_tree = GravityTreeOptions{};

  std::vector<DensityInput> reference;
  if (args.pair_omega > 0.) {
    options.pair_omega = args.pair_omega;
    options.body_split = static_cast<int>(impact_seed.earth_count);
    reference = positions;
    options.pair_reference = reference;
  }
  double initial_time = 0.0;
  std::uint64_t initial_step = 0;
  if (resume.has_value()) {
    restore_checkpoint(*resume, impact_seed, positions, inputs, writer);
    initial_time = resume->checkpoint.time;
    initial_step = resume->checkpoint.step;
  }

  HydroSimulation simulation(positions, inputs, softening, options, initial_time, initial_step);
  std::optional<double> archived_contact;
  if (args.custom_impact && resume.has_value()) {
    for (const auto &record : resume->manifest.frames) {
      const pa::Frame frame = pa::load_verified_frame(resume->directory, record);
      if (nominal_contact_gap(frame, impact_seed.orbit) <= 0.0) {
        archived_contact = frame.time;
        break;
      }
    }
  }
  archive_steps(args, impact_seed, simulation, options.density, writer, initial_step,
                archived_contact);
  return 0;
}
}
int main(int argc, char **argv) {
  try {
    Args args = parse_args(argc, argv);
    std::string model = !args.earth_table.empty() ? "spin-v1-" + pa::sha256(args.earth_table)
                        : args.stagger_shells     ? "experimental-staggered-shells-v2"
                                                  : "experimental-unrelaxed-v1";
    std::string solver = args.gravity_tree ? "tree-sph-kdk-theta05-quad-v1" : "direct-sph-kdk-v1";
    if (!args.theia_table.empty())
      model += "-theia-v1-" + pa::sha256(args.theia_table);
    if (args.pair_omega > 0.)
      solver += "-pair-v2-" + std::to_string(std::bit_cast<std::uint64_t>(args.pair_omega));
    std::string key =
        make_physics_key(args.count, 42, model, solver, planetary::baseline_material_table_version,
                         args.vacuum_acoustic_floor, args.custom_impact);
    ReuseDecision decision = scan_for_reuse(args.archive_root, key, args.steps);
    if (decision.reuse) {
      std::cout << "reused_run=" << decision.run_directory->string() << "\n";
      return 0;
    }
    std::filesystem::create_directories(args.archive_root);
    auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    std::string name = "run_" + std::to_string(tick) + "_" + std::to_string(::getpid());
    pa::RunWriter writer(args.archive_root / name, make_manifest(name, key, model, solver));
    std::cout << "run_directory=" << (args.archive_root / name).string() << "\n";
    std::cout.flush();
    if (decision.resume) {
      std::cout << "resumed_from=" << decision.resume->directory.string() << "\n";
    }
    return run_new(args, writer, decision.resume);
  } catch (const std::exception &error) {
    std::cerr << "planetary_impact_run: " << error.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "planetary_impact_run: unknown failure\n";
    return 1;
  }
}
