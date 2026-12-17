#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace planetary::archive {

std::vector<std::uint8_t> read_bytes(const std::filesystem::path &path, std::size_t max_size);

void publish_bytes(const std::filesystem::path &path, std::span<const std::uint8_t> data);

std::string sha256(std::span<const std::uint8_t> data);

std::string physics_key(std::span<const std::pair<std::string, std::string>> fields);

}
