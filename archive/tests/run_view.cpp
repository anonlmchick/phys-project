#include "planetary/archive.hpp"
#include "planetary/artifact_io.hpp"
#include "planetary/manifest.hpp"
#include "planetary/run_view.hpp"
#include <filesystem>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace planetary::archive;
namespace fs = std::filesystem;

namespace {

class TempDir {
public:
  TempDir() {
    char tmpl[] = "/tmp/archive_run_view_XXXXXX";
    char *result = mkdtemp(tmpl);
    if (!result)
      throw std::runtime_error("mkdtemp failed");
    dir_ = result;
  }
  ~TempDir() {
    if (!dir_.empty() && fs::exists(dir_)) {
      fs::remove_all(dir_);
    }
  }
  const fs::path &path() const { return dir_; }
  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;

private:
  fs::path dir_;
};

Particle make_particle() {
  Particle p;
  p.id = 1;
  p.body = 0;
  p.material = 0;
  p.layer = 0;
  p.mass = 1.0;
  p.x = {0.0, 0.0, 0.0};
  p.v = {0.0, 0.0, 0.0};
  p.u = 1.0;
  p.rho = 1000.0;
  p.h = 0.1;
  p.stress = {0, 0, 0, 0, 0, 0};
  p.damage = 0.0;
  p.strength_state = 0;
  p.active = true;
  return p;
}

Manifest make_manifest(const FileRecord &frame1, const FileRecord &frame2,
                       const FileRecord &checkpoint) {
  Manifest m;
  m.run_id = "test_run";
  m.physics_key = std::string(64, 'a');
  m.producer = "test_producer";
  m.model_version = "1.0";
  m.solver_version = "1.0";
  m.device = "cpu";
  m.coordinate_frame = "test_frame";
  m.precision = "double";
  m.first_time = 0.0;
  m.last_time = 1.0;
  m.complete = false;
  m.fields = {"x", "pressure"};
  m.frames = {frame1, frame2};
  m.checkpoint = checkpoint;
  return m;
}

bool test_verify_run_passes() {
  TempDir tmp;

  Frame frame1;
  frame1.step = 0;
  frame1.time = 0.0;
  frame1.particles = {make_particle()};
  frame1.pressure = {101325.0};

  Frame frame2;
  frame2.step = 1;
  frame2.time = 1.0;
  frame2.particles = {make_particle()};
  frame2.pressure = {101325.0};

  Checkpoint checkpoint;
  checkpoint.step = 1;
  checkpoint.time = 1.0;
  checkpoint.dt = 0.1;
  checkpoint.particles = {make_particle()};

  auto frame1_bytes = encode(frame1);
  auto frame2_bytes = encode(frame2);
  auto checkpoint_bytes = encode(checkpoint);

  FileRecord frame1_record{"frame_000000.bin", sha256(frame1_bytes), frame1_bytes.size()};
  FileRecord frame2_record{"frame_000001.bin", sha256(frame2_bytes), frame2_bytes.size()};
  FileRecord checkpoint_record{"checkpoint.bin", sha256(checkpoint_bytes), checkpoint_bytes.size()};

  publish_bytes(tmp.path() / frame1_record.name, frame1_bytes);
  publish_bytes(tmp.path() / frame2_record.name, frame2_bytes);
  publish_bytes(tmp.path() / checkpoint_record.name, checkpoint_bytes);

  auto manifest = make_manifest(frame1_record, frame2_record, checkpoint_record);
  auto manifest_bytes = encode_manifest(manifest);
  publish_bytes(tmp.path() / "manifest.json", manifest_bytes);

  try {
    verify_run(tmp.path());
  } catch (const std::exception &e) {
    std::cerr << "FAIL: verify_run should pass but threw: " << e.what() << std::endl;
    return false;
  }

  try {
    auto loaded_frame = load_verified_frame(tmp.path(), frame1_record);
    auto encoded_loaded = encode(loaded_frame);
    if (encoded_loaded != frame1_bytes) {
      std::cerr << "FAIL: loaded frame bytes don't match" << std::endl;
      return false;
    }
  } catch (const std::exception &e) {
    std::cerr << "FAIL: load_verified_frame should pass but threw: " << e.what() << std::endl;
    return false;
  }

  return true;
}

bool test_corrupt_hash() {
  TempDir tmp;

  Frame frame;
  frame.step = 0;
  frame.time = 0.0;
  frame.particles = {make_particle()};
  frame.pressure = {101325.0};

  auto frame_bytes = encode(frame);
  FileRecord frame_record{"frame_000000.bin", sha256(frame_bytes), frame_bytes.size()};

  publish_bytes(tmp.path() / frame_record.name, frame_bytes);

  Manifest manifest;
  manifest.run_id = "test_run";
  manifest.physics_key = std::string(64, 'a');
  manifest.producer = "test_producer";
  manifest.model_version = "1.0";
  manifest.solver_version = "1.0";
  manifest.device = "cpu";
  manifest.coordinate_frame = "test_frame";
  manifest.precision = "double";
  manifest.first_time = 0.0;
  manifest.last_time = 0.0;
  manifest.complete = true;
  manifest.fields = {"x", "pressure"};
  manifest.frames = {frame_record};

  auto manifest_bytes = encode_manifest(manifest);
  publish_bytes(tmp.path() / "manifest.json", manifest_bytes);

  auto corrupt_path = tmp.path() / frame_record.name;
  auto corrupted = frame_bytes;
  corrupted[0] ^= 0xFF;
  publish_bytes(corrupt_path, corrupted);

  try {
    verify_run(tmp.path());
    std::cerr << "FAIL: verify_run should fail on corrupt hash" << std::endl;
    return false;
  } catch (const std::runtime_error &) {
    return true;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception type: " << e.what() << std::endl;
    return false;
  }
}

bool test_reject_traversal() {
  TempDir tmp;

  FileRecord evil_record{"../file.bin", std::string(64, '0'), 0};

  try {
    load_verified_frame(tmp.path(), evil_record);
    std::cerr << "FAIL: should reject path traversal" << std::endl;
    return false;
  } catch (const std::runtime_error &) {
    return true;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception type: " << e.what() << std::endl;
    return false;
  }
}

bool test_wrong_manifest_times() {
  TempDir tmp;

  Frame frame;
  frame.step = 0;
  frame.time = 0.5;
  frame.particles = {make_particle()};
  frame.pressure = {101325.0};

  auto frame_bytes = encode(frame);
  FileRecord frame_record{"frame_000000.bin", sha256(frame_bytes), frame_bytes.size()};

  publish_bytes(tmp.path() / frame_record.name, frame_bytes);

  Manifest manifest;
  manifest.run_id = "test_run";
  manifest.physics_key = std::string(64, 'a');
  manifest.producer = "test_producer";
  manifest.model_version = "1.0";
  manifest.solver_version = "1.0";
  manifest.device = "cpu";
  manifest.coordinate_frame = "test_frame";
  manifest.precision = "double";
  manifest.first_time = 0.0;
  manifest.last_time = 0.0;
  manifest.complete = true;
  manifest.fields = {"x", "pressure"};
  manifest.frames = {frame_record};

  auto manifest_bytes = encode_manifest(manifest);
  publish_bytes(tmp.path() / "manifest.json", manifest_bytes);

  try {
    verify_run(tmp.path());
    std::cerr << "FAIL: should fail on time mismatch" << std::endl;
    return false;
  } catch (const std::runtime_error &) {
    return true;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception type: " << e.what() << std::endl;
    return false;
  }
}

bool test_missing_temperature_array() {
  TempDir tmp;

  Frame frame;
  frame.step = 0;
  frame.time = 0.0;
  frame.particles = {make_particle()};
  frame.temperature.clear();

  auto frame_bytes = encode(frame);
  FileRecord frame_record{"frame_000000.bin", sha256(frame_bytes), frame_bytes.size()};

  publish_bytes(tmp.path() / frame_record.name, frame_bytes);

  Manifest manifest;
  manifest.run_id = "test_run";
  manifest.physics_key = std::string(64, 'a');
  manifest.producer = "test_producer";
  manifest.model_version = "1.0";
  manifest.solver_version = "1.0";
  manifest.device = "cpu";
  manifest.coordinate_frame = "test_frame";
  manifest.precision = "double";
  manifest.first_time = 0.0;
  manifest.last_time = 0.0;
  manifest.complete = true;
  manifest.fields = {"temperature"};
  manifest.frames = {frame_record};

  auto manifest_bytes = encode_manifest(manifest);
  publish_bytes(tmp.path() / "manifest.json", manifest_bytes);

  try {
    verify_run(tmp.path());
    std::cerr << "FAIL: should fail on missing temperature" << std::endl;
    return false;
  } catch (const std::runtime_error &) {
    return true;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception type: " << e.what() << std::endl;
    return false;
  }
}

bool test_checkpoint_time_mismatch() {
  TempDir tmp;

  Frame frame;
  frame.step = 0;
  frame.time = 0.0;
  frame.particles = {make_particle()};
  frame.pressure = {101325.0};

  Checkpoint checkpoint;
  checkpoint.step = 2;
  checkpoint.time = 0.5;
  checkpoint.dt = 0.1;
  checkpoint.particles = {make_particle()};

  auto frame_bytes = encode(frame);
  auto checkpoint_bytes = encode(checkpoint);

  FileRecord frame_record{"frame_000000.bin", sha256(frame_bytes), frame_bytes.size()};
  FileRecord checkpoint_record{"checkpoint.bin", sha256(checkpoint_bytes), checkpoint_bytes.size()};

  publish_bytes(tmp.path() / frame_record.name, frame_bytes);
  publish_bytes(tmp.path() / checkpoint_record.name, checkpoint_bytes);

  Manifest manifest = make_manifest(frame_record, frame_record, checkpoint_record);
  manifest.frames = {frame_record};
  manifest.last_time = 0.0;

  auto manifest_bytes = encode_manifest(manifest);
  publish_bytes(tmp.path() / "manifest.json", manifest_bytes);

  try {
    verify_run(tmp.path());
    std::cerr << "FAIL: should fail on checkpoint mismatch" << std::endl;
    return false;
  } catch (const std::runtime_error &) {
    return true;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: unexpected exception type: " << e.what() << std::endl;
    return false;
  }
}

}

int main() {
  bool success = true;

  if (!test_verify_run_passes())
    success = false;
  if (!test_corrupt_hash())
    success = false;
  if (!test_reject_traversal())
    success = false;
  if (!test_wrong_manifest_times())
    success = false;
  if (!test_missing_temperature_array())
    success = false;
  if (!test_checkpoint_time_mismatch())
    success = false;

  return success ? 0 : 1;
}
