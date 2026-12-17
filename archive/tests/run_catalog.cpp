#include "planetary/run_catalog.hpp"
#include "planetary/run_writer.hpp"
#include "planetary/archive.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace pa = planetary::archive;
namespace fs = std::filesystem;

namespace {

struct TempDir {
  fs::path path;
  TempDir() {
    char tmpl[] = "/tmp/archive_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir)
      throw std::runtime_error("mkdtemp failed");
    path = dir;
  }
  ~TempDir() { fs::remove_all(path); }
};

pa::Particle make_particle() {
  pa::Particle p{};
  p.id = 1;
  p.mass = 1;
  p.rho = 1000;
  p.h = 0.1;
  p.u = 1;
  p.active = true;
  return p;
}

pa::Frame make_frame(std::uint64_t step, double time, bool with_pressure = true) {
  pa::Frame f;
  f.step = step;
  f.time = time;
  f.particles.push_back(make_particle());
  f.temperature.push_back(0.0);
  if (with_pressure)
    f.pressure.push_back(1.0);
  return f;
}

pa::Checkpoint make_checkpoint(std::uint64_t step, double time) {
  pa::Checkpoint c;
  c.step = step;
  c.time = time;
  c.dt = 0.1;
  c.particles.push_back(make_particle());
  c.defects.resize(1);
  return c;
}

pa::Manifest make_manifest(const std::string &run_id, double first, double last,
                           bool with_pressure = true) {
  pa::Manifest m;
  m.run_id = run_id;
  m.physics_key = std::string(64, 'a');
  m.producer = "test";
  m.model_version = "1";
  m.solver_version = "1";
  m.device = "cpu";
  m.coordinate_frame = "test";
  m.precision = "double";
  m.first_time = first;
  m.last_time = last;
  m.complete = false;
  m.fields =
      with_pressure ? std::vector<std::string>{"x", "pressure"} : std::vector<std::string>{"x"};
  return m;
}

void write_run(const fs::path &dir, pa::Manifest &manifest,
               const std::vector<std::pair<std::uint64_t, double>> &frames,
               std::optional<std::pair<std::uint64_t, double>> checkpoint = std::nullopt,
               bool with_pressure = true) {
  pa::RunWriter writer(dir, manifest);

  for (const auto &[step, time] : frames) {
    auto frame = make_frame(step, time, with_pressure);
    if (checkpoint && step == checkpoint->first) {
      auto cp = make_checkpoint(step, time);
      writer.append(frame, &cp);
    } else {
      writer.append(frame);
    }
  }

  double contact_time = frames.empty() ? 0.0 : frames.back().second;
  writer.finish(contact_time);

  manifest = writer.manifest();
}

}

int main() {
  TempDir tmp;
  auto root = tmp.path;

  {
    auto result = pa::find_compatible_run(root / "nonexistent", std::string(64, 'a'), 0, 8,
                                          std::vector<std::string>{"x", "pressure"});
    if (result.selected)
      return 1;
    if (!result.warnings.empty())
      return 2;
  }

  {
    auto dirA = root / "A";
    auto manifestA = make_manifest("A", 0, 4);
    write_run(dirA, manifestA, {{0, 0.0}, {1, 1.0}, {4, 4.0}}, {{1, 1.0}});
  }

  {
    auto dirB = root / "B";
    auto manifestB = make_manifest("B", 0, 3);
    write_run(dirB, manifestB, {{0, 0.0}, {2, 2.0}, {3, 3.0}}, {{2, 2.0}});
  }

  {
    auto result = pa::find_compatible_run(root, std::string(64, 'a'), 0, 8,
                                          std::vector<std::string>{"x", "pressure"});
    if (!result.selected)
      return 3;
    if (result.selected->manifest.run_id != "B")
      return 4;
    if (!result.selected->checkpoint_time || *result.selected->checkpoint_time != 2.0)
      return 5;
  }

  {
    auto dirC = root / "C";
    auto manifestC = make_manifest("C", 0, 10);
    write_run(dirC, manifestC, {{0, 0.0}, {10, 10.0}});
  }

  {
    auto result = pa::find_compatible_run(root, std::string(64, 'a'), 0, 8,
                                          std::vector<std::string>{"x", "pressure"});
    if (!result.selected)
      return 6;
    if (result.selected->match != pa::Match::reuse)
      return 7;
    if (result.selected->manifest.run_id != "C")
      return 8;
  }

  {
    auto dirD = root / "D";
    auto manifestD = make_manifest("D", 0, 20);
    write_run(dirD, manifestD, {{0, 0.0}, {20, 20.0}});

    if (!manifestD.frames.empty()) {
      auto frame_file = dirD / manifestD.frames.back().name;
      std::ofstream out(frame_file, std::ios::app);
      out << "corruption";
    }
  }

  {
    auto result = pa::find_compatible_run(root, std::string(64, 'a'), 0, 8,
                                          std::vector<std::string>{"x", "pressure"});
    if (!result.selected)
      return 9;
    if (result.selected->manifest.run_id != "C")
      return 10;
    if (result.warnings.empty())
      return 11;
  }

  {
    auto result = pa::find_compatible_run(root, std::string(64, 'b'), 0, 8,
                                          std::vector<std::string>{"x", "pressure"});
    if (result.selected)
      return 12;
  }

  {
    auto result = pa::find_compatible_run(root, std::string(64, 'a'), 0, 8,
                                          std::vector<std::string>{"x", "temperature"});
    if (result.selected)
      return 13;
  }

  {
    auto dirE = root / "E";
    auto manifestE = make_manifest("E", 0, 1);
    pa::RunWriter writerE(dirE, manifestE);

    try {
      auto frame1 = make_frame(0, 0.0);
      writerE.append(frame1);
      auto frame2 = make_frame(0, 1.0);
      writerE.append(frame2);
      return 14;
    } catch (...) {
    }

    if (writerE.manifest().complete || writerE.manifest().frames.empty())
      return 15;
  }

  {
    auto dirF = root / "F";
    auto manifestF = make_manifest("F", 0, 1);
    write_run(dirF, manifestF, {{0, 0.0}});

    auto file_size_before = fs::file_size(dirF / "manifest.json");

    try {
      pa::RunWriter writerF2(dirF, make_manifest("F", 0, 1));
      auto frame = make_frame(1, 1.0);
      writerF2.append(frame);
      return 16;
    } catch (...) {
    }

    auto file_size_after = fs::file_size(dirF / "manifest.json");
    if (file_size_before != file_size_after)
      return 17;
  }

  {
    auto dirG = root / "G";
    auto manifestG = make_manifest("G", 0, 1);
    pa::RunWriter writerG(dirG, manifestG);
    writerG.append(make_frame(0, 0.0));
    writerG.append(make_frame(1, 1.0));
    writerG.finish(0.5);

    if (!writerG.manifest().contact_time || *writerG.manifest().contact_time != 0.5)
      return 18;
  }

  return 0;
}
