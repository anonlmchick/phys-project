#include "planetary/manifest.hpp"
#include "planetary/archive.hpp"
#include "planetary/artifact_io.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace planetary::archive {
namespace {

std::filesystem::path run_dir(const std::filesystem::path &path) {
  if (!std::filesystem::is_directory(path)) {
    throw std::runtime_error("run path is not a directory: " + path.string());
  }
  return path;
}

bool valid_name(const std::string &name) {
  if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos) {
    return false;
  }
  for (char c : name) {
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
          c == '_' || c == '-')) {
      return false;
    }
  }
  return true;
}

std::vector<std::uint8_t> checked_bytes(const std::filesystem::path &dir, const FileRecord &rec,
                                        const char *what) {
  if (!valid_name(rec.name)) {
    throw std::runtime_error(std::string("invalid ") + what + " name: " + rec.name);
  }
  if (rec.size > 512 * 1024 * 1024) {
    throw std::runtime_error(std::string(what) + " too large: " + rec.name);
  }
  if (rec.sha256.size() != 64) {
    throw std::runtime_error(std::string("invalid ") + what + " sha256 length");
  }
  for (char c : rec.sha256) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
      throw std::runtime_error(std::string("invalid ") + what + " sha256 hex");
    }
  }
  auto data = read_bytes(dir / rec.name, rec.size);
  if (data.size() != rec.size) {
    throw std::runtime_error(std::string(what) + " size mismatch: " + rec.name);
  }
  auto digest = sha256(data);
  if (digest != rec.sha256) {
    throw std::runtime_error(std::string(what) + " sha256 mismatch: " + rec.name);
  }
  return data;
}

}
Manifest verify_run(const std::filesystem::path &path) {
  auto manifest_bytes = read_bytes(path / "manifest.json", 8 * 1024 * 1024);
  Manifest manifest = decode_manifest(manifest_bytes);

  std::optional<Checkpoint> checkpoint;
  if (manifest.checkpoint.has_value()) {
    auto checkpoint_bytes = checked_bytes(path, manifest.checkpoint.value(), "checkpoint");
    checkpoint = decode_checkpoint(checkpoint_bytes);
  }

  bool has_temperature = false;
  bool has_pressure = false;
  for (const auto &field : manifest.fields) {
    if (field == "temperature")
      has_temperature = true;
    if (field == "pressure")
      has_pressure = true;
  }

  bool first_frame = true;
  std::uint64_t previous_step = 0;
  double previous_time = 0.0;
  bool checkpoint_matched = false;

  for (const auto &record : manifest.frames) {
    auto frame_bytes = checked_bytes(path, record, "frame");
    Frame frame = decode_frame(frame_bytes);

    if (has_temperature && frame.temperature.empty()) {
      throw std::runtime_error("temperature field required but frame has empty temperature vector");
    }
    if (has_pressure && frame.pressure.empty()) {
      throw std::runtime_error("pressure field required but frame has empty pressure vector");
    }

    if (first_frame) {
      if (frame.time != manifest.first_time) {
        throw std::runtime_error("first frame time does not match manifest first_time");
      }
      if (checkpoint.has_value() && !checkpoint_matched) {
        if (checkpoint->step == frame.step && checkpoint->time == frame.time) {
          checkpoint_matched = true;
        }
      }
      first_frame = false;
    } else {
      if (frame.step <= previous_step) {
        throw std::runtime_error("frame steps are not strictly monotonic");
      }
      if (frame.time <= previous_time) {
        throw std::runtime_error("frame times are not strictly monotonic");
      }
      if (checkpoint.has_value() && !checkpoint_matched) {
        if (checkpoint->step == frame.step && checkpoint->time == frame.time) {
          checkpoint_matched = true;
        }
      }
    }

    if (manifest.frames.back().name == record.name) {
      if (frame.time != manifest.last_time) {
        throw std::runtime_error("last frame time does not match manifest last_time");
      }
    }

    previous_step = frame.step;
    previous_time = frame.time;
  }

  if (checkpoint.has_value() && !checkpoint_matched) {
    throw std::runtime_error("checkpoint step and time do not match any frame");
  }

  return manifest;
}
Frame load_verified_frame(const std::filesystem::path &path, const FileRecord &record) {
  auto dir = run_dir(path);
  auto data = checked_bytes(dir, record, "frame");
  try {
    return decode_frame(data);
  } catch (const std::exception &e) {
    throw std::runtime_error("decode frame " + record.name + ": " + e.what());
  }
}

Checkpoint load_verified_checkpoint(const std::filesystem::path &directory,
                                    const FileRecord &record) {
  auto dir = run_dir(directory);
  auto data = checked_bytes(dir, record, "checkpoint");
  try {
    return decode_checkpoint(data);
  } catch (const std::exception &e) {
    throw std::runtime_error("decode checkpoint " + record.name + ": " + e.what());
  }
}

}
