#pragma once

#include "planetary/manifest.hpp"
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace planetary::archive {

struct RunSelection {
  Match match;
  std::filesystem::path directory;
  Manifest manifest;
  std::optional<double> checkpoint_time;
};

struct RunSearch {
  std::optional<RunSelection> selected;
  std::vector<std::string> warnings;
};

RunSearch find_compatible_run(const std::filesystem::path &root, std::string_view key, double first,
                              double last, std::span<const std::string> fields);

}
