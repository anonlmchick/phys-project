#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "planetary/archive.hpp"
#include "planetary/manifest.hpp"

namespace planetary::archive {

class RunWriter {
public:
  RunWriter(std::filesystem::path directory, Manifest metadata);
  ~RunWriter() = default;

  RunWriter(const RunWriter &) = delete;
  RunWriter &operator=(const RunWriter &) = delete;
  RunWriter(RunWriter &&) = delete;
  RunWriter &operator=(RunWriter &&) = delete;

  void append(const Frame &frame, const Checkpoint *checkpoint = nullptr);
  void finish(std::optional<double> contact_time = std::nullopt);

  const Manifest &manifest() const noexcept { return manifest_; }

private:
  std::filesystem::path directory_;
  Manifest manifest_;
  std::optional<std::uint64_t> last_step_;
};

}
