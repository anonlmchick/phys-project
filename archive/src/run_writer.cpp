#include "planetary/run_writer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "planetary/artifact_io.hpp"

namespace planetary::archive {

namespace {
std::string frame_filename(std::uint64_t step) { return "frame_" + std::to_string(step) + ".bin"; }

std::string checkpoint_filename(std::uint64_t step) {
  return "checkpoint_" + std::to_string(step) + ".bin";
}

void validate_manifest_metadata(const Manifest &meta) {
  if (meta.frames.size() != 0 || meta.checkpoint.has_value() || meta.complete) {
    throw std::invalid_argument("metadata must have empty frames, null checkpoint, complete=false");
  }
}

void validate_frame(const Frame &frame, const std::vector<std::string> &fields) {
  if (frame.particles.empty()) {
    throw std::invalid_argument("frame must contain at least one particle");
  }

  if (std::find(fields.begin(), fields.end(), "temperature") != fields.end()) {
    if (frame.temperature.size() != frame.particles.size()) {
      throw std::invalid_argument("temperature must match particle count");
    }
  }

  if (std::find(fields.begin(), fields.end(), "pressure") != fields.end()) {
    if (frame.pressure.size() != frame.particles.size()) {
      throw std::invalid_argument("pressure must match particle count");
    }
  }
}

void validate_checkpoint(const Checkpoint &cp, const Frame &frame) {
  if (cp.step != frame.step || cp.time != frame.time) {
    throw std::invalid_argument("checkpoint step/time must match frame");
  }
  if (cp.particles.size() != frame.particles.size()) {
    throw std::invalid_argument("checkpoint particles must match frame particles");
  }
  if (!std::isfinite(cp.time)) {
    throw std::invalid_argument("checkpoint time must be finite");
  }
}
}

RunWriter::RunWriter(std::filesystem::path directory, Manifest metadata)
    : directory_(std::move(directory)), manifest_(std::move(metadata)), last_step_(std::nullopt) {
  validate_manifest_metadata(manifest_);

  if (!std::filesystem::create_directory(directory_)) {
    throw std::invalid_argument("run directory must not exist");
  }
}

void RunWriter::append(const Frame &frame, const Checkpoint *checkpoint) {
  if (manifest_.complete) {
    throw std::runtime_error("cannot append after finish");
  }

  validate_frame(frame, manifest_.fields);

  if (!std::isfinite(frame.time) || frame.time < 0.0) {
    throw std::invalid_argument("frame time must be finite and nonnegative");
  }

  if (last_step_.has_value() && frame.step <= *last_step_) {
    throw std::invalid_argument("frame step must be strictly increasing");
  }

  if (last_step_.has_value() && frame.time <= manifest_.last_time) {
    throw std::invalid_argument("frame time must be strictly increasing");
  }

  if (checkpoint) {
    validate_checkpoint(*checkpoint, frame);
  }

  Manifest proposed = manifest_;
  proposed.first_time = last_step_.has_value() ? proposed.first_time : frame.time;
  proposed.last_time = frame.time;
  proposed.complete = false;

  auto frame_bytes = encode(frame);

  FileRecord frame_record;
  frame_record.name = frame_filename(frame.step);
  frame_record.sha256 = sha256(frame_bytes);
  frame_record.size = frame_bytes.size();
  proposed.frames.push_back(frame_record);

  std::vector<std::uint8_t> ck_bytes;
  if (checkpoint) {
    ck_bytes = encode(*checkpoint);

    FileRecord cp_record;
    cp_record.name = checkpoint_filename(checkpoint->step);
    cp_record.sha256 = sha256(ck_bytes);
    cp_record.size = ck_bytes.size();
    proposed.checkpoint = cp_record;
  }

  auto encoded_manifest = encode_manifest(proposed);

  publish_bytes(directory_ / frame_record.name, frame_bytes);
  if (checkpoint) {
    publish_bytes(directory_ / proposed.checkpoint->name, ck_bytes);
  }

  publish_bytes(directory_ / "manifest.json", encoded_manifest);

  manifest_ = std::move(proposed);
  last_step_ = frame.step;
}

void RunWriter::finish(std::optional<double> contact_time) {
  if (manifest_.complete) {
    throw std::runtime_error("already finished");
  }
  if (!last_step_.has_value()) {
    throw std::runtime_error("cannot finish without at least one frame");
  }

  if (contact_time.has_value()) {
    if (!std::isfinite(*contact_time)) {
      throw std::invalid_argument("contact_time must be finite");
    }
    if (*contact_time < manifest_.first_time || *contact_time > manifest_.last_time) {
      throw std::invalid_argument("contact_time must be within [first_time, last_time]");
    }
  }

  Manifest proposed = manifest_;
  proposed.contact_time = contact_time;
  proposed.complete = true;

  auto encoded_manifest = encode_manifest(proposed);
  publish_bytes(directory_ / "manifest.json", encoded_manifest);

  manifest_ = std::move(proposed);
}

}
