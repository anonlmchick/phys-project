#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace planetary::archive {

struct FileRecord {
  std::string name;
  std::string sha256;
  std::uint64_t size;
};

struct Manifest {
  std::string run_id, physics_key, producer, model_version, solver_version, device;
  std::string coordinate_frame;
  std::string precision;
  double first_time, last_time;
  std::optional<double> contact_time;
  bool complete;
  std::vector<std::string> fields;
  std::vector<FileRecord> frames;
  std::optional<FileRecord> checkpoint;
};

std::vector<std::uint8_t> encode_manifest(const Manifest &);
Manifest decode_manifest(std::span<const std::uint8_t>);

enum class Match { reuse, resume, incompatible };

Match match_manifest(const Manifest &, std::string_view physics_key, double first_time,
                     double last_time, std::span<const std::string> fields);

}
