#include "planetary/run_catalog.hpp"
#include "planetary/run_view.hpp"
#include <set>
#include <cmath>
#include "planetary/artifact_io.hpp"

namespace planetary::archive {

RunSearch find_compatible_run(const std::filesystem::path &root, std::string_view key, double first,
                              double last, std::span<const std::string> fields) {
  if (!std::isfinite(first) || !std::isfinite(last) || first < 0 || last < 0 || first > last)
    throw std::invalid_argument("invalid time range");
  if (!std::filesystem::exists(root))
    return {};

  RunSearch result;
  std::optional<RunSelection> best_reuse, best_resume;
  std::set<std::filesystem::path> candidates;

  for (const auto &entry : std::filesystem::directory_iterator(root)) {
    if (entry.is_directory() && std::filesystem::exists(entry.path() / "manifest.json"))
      candidates.insert(entry.path());
  }

  for (const auto &dir : candidates) {
    try {

      auto manifest_bytes = read_bytes(dir / "manifest.json", 8 * 1024 * 1024);
      auto candidate = decode_manifest(manifest_bytes);

      auto initial_match = match_manifest(candidate, key, first, last, fields);
      if (initial_match == Match::incompatible) {
        continue;
      }
      auto manifest = verify_run(dir);
      auto match = match_manifest(manifest, key, first, last, fields);
      if (match == Match::incompatible)
        continue;

      if (match == Match::resume && manifest.checkpoint) {
        auto cp = load_verified_checkpoint(dir, *manifest.checkpoint);
        if (cp.time >= first && cp.time < last &&
            (!best_resume || cp.time > best_resume->checkpoint_time)) {
          best_resume = RunSelection{match, dir, std::move(manifest), cp.time};
        }
      } else if (match == Match::reuse &&
                 (!best_reuse || manifest.last_time > best_reuse->manifest.last_time)) {
        best_reuse = RunSelection{match, dir, std::move(manifest), std::nullopt};
      }
    } catch (const std::filesystem::filesystem_error &e) {
      result.warnings.push_back(dir.string() + ": " + e.what());
    } catch (const std::runtime_error &e) {
      result.warnings.push_back(dir.string() + ": " + e.what());
    } catch (const std::invalid_argument &e) {
      result.warnings.push_back(dir.string() + ": " + e.what());
    }
  }

  if (best_reuse)
    result.selected = std::move(best_reuse);
  else if (best_resume)
    result.selected = std::move(best_resume);
  return result;
}

}
