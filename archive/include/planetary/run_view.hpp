#pragma once

#include "planetary/manifest.hpp"
#include "planetary/archive.hpp"
#include <filesystem>
#include <stdexcept>
#include <string>

namespace planetary::archive {

Manifest verify_run(const std::filesystem::path &directory);

Frame load_verified_frame(const std::filesystem::path &directory, const FileRecord &record);

Checkpoint load_verified_checkpoint(const std::filesystem::path &directory,
                                    const FileRecord &record);

}
