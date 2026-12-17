#include <planetary/manifest.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace planetary::archive {

namespace {

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename F> void rejects(F &&f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  } catch (...) {
    throw std::runtime_error("expected invalid_argument, got other exception");
  }
  throw std::runtime_error("expected invalid_argument, no exception thrown");
}

std::string make_sha64(int index) {
  std::string sha(64, '0');
  for (int i = 0; i < 8 && i < 64; ++i) {
    sha[63 - i] = static_cast<char>('0' + ((index >> (i * 4)) & 0xF));
  }
  return sha;
}

Manifest make_valid_manifest() {
  Manifest m;
  m.run_id = "run-001";
  m.physics_key = "physics-v2";
  m.producer = "test-producer";
  m.model_version = "1.2.3";
  m.solver_version = "4.5.6";
  m.device = "cpu";
  m.coordinate_frame = "world";
  m.precision = "double";
  m.first_time = 2.0;
  m.last_time = std::nextafter(10.0, 11.0);
  m.contact_time = 1.0;
  m.complete = true;
  m.fields = {"position", "velocity"};

  FileRecord fr1;
  fr1.name = "frame.bin";
  fr1.sha256 = make_sha64(1);
  fr1.size = UINT64_MAX;
  m.frames.push_back(fr1);

  FileRecord fr2;
  fr2.name = "frame_002.bin";
  fr2.sha256 = make_sha64(2);
  fr2.size = 1024;
  m.frames.push_back(fr2);

  FileRecord ckpt;
  ckpt.name = "ckpt.bin";
  ckpt.sha256 = make_sha64(3);
  ckpt.size = 2048;
  m.checkpoint = ckpt;

  m.run_id = "run-001";
  m.physics_key = std::string(64, 'a');

  return m;
}

std::string replace_substr_exact(std::string json, const std::string &target,
                                 const std::string &replacement) {
  size_t pos = json.find(target);
  require(pos != std::string::npos, "target substring not found: " + target);
  json.replace(pos, target.length(), replacement);
  return json;
}

void test_round_trip() {
  Manifest original = make_valid_manifest();
  std::vector<uint8_t> encoded = encode_manifest(original);
  require(!encoded.empty(), "encoded manifest is empty");

  Manifest decoded = decode_manifest(encoded);

  require(decoded.run_id == original.run_id, "run_id mismatch");
  require(decoded.physics_key == original.physics_key, "physics_key mismatch");
  require(decoded.producer == original.producer, "producer mismatch");
  require(decoded.model_version == original.model_version, "model_version mismatch");
  require(decoded.solver_version == original.solver_version, "solver_version mismatch");
  require(decoded.device == original.device, "device mismatch");
  require(decoded.coordinate_frame == original.coordinate_frame, "coordinate_frame mismatch");
  require(decoded.precision == original.precision, "precision mismatch");
  require(decoded.first_time == original.first_time, "first_time mismatch");
  require(decoded.last_time == original.last_time, "last_time mismatch");
  require(decoded.contact_time.has_value() && *decoded.contact_time == *original.contact_time,
          "contact_time mismatch");
  require(decoded.complete == original.complete, "complete mismatch");
  require(decoded.fields == original.fields, "fields mismatch");
  require(decoded.frames.size() == original.frames.size(), "frames count mismatch");

  for (size_t i = 0; i < original.frames.size(); ++i) {
    require(decoded.frames[i].name == original.frames[i].name, "frame name mismatch");
    require(decoded.frames[i].sha256 == original.frames[i].sha256, "frame sha mismatch");
    require(decoded.frames[i].size == original.frames[i].size, "frame size mismatch");
  }

  require(decoded.checkpoint.has_value(), "checkpoint missing");
  require(decoded.checkpoint->name == original.checkpoint->name, "checkpoint name mismatch");
  require(decoded.checkpoint->sha256 == original.checkpoint->sha256, "checkpoint sha mismatch");
  require(decoded.checkpoint->size == original.checkpoint->size, "checkpoint size mismatch");
}

void test_matching() {
  Manifest manifest = make_valid_manifest();

  Match result = match_manifest(manifest, manifest.physics_key, 3.0, 9.0, manifest.fields);
  require(result == Match::reuse, "expected reuse match");

  result = match_manifest(manifest, manifest.physics_key, 1.0, 9.0, manifest.fields);
  require(result == Match::incompatible, "expected incompatible match (time before first)");

  result = match_manifest(manifest, "different-key", 3.0, 9.0, manifest.fields);
  require(result == Match::incompatible, "expected incompatible match (different key)");

  std::vector<std::string> different_fields = {"temperature"};
  result = match_manifest(manifest, manifest.physics_key, 3.0, 9.0, different_fields);
  require(result == Match::incompatible, "expected incompatible match (different fields)");

  result = match_manifest(manifest, manifest.physics_key, 10.5, 11.0, manifest.fields);
  require(result == Match::incompatible, "expected incompatible match (time beyond last)");
}

void test_size_encoding_as_string() {
  Manifest m = make_valid_manifest();
  std::vector<uint8_t> encoded = encode_manifest(m);
  std::string json(encoded.begin(), encoded.end());

  require(json.find("\"size\":\"18446744073709551615\"") != std::string::npos,
          "UINT64_MAX not encoded as string");

  require(json.find("\"size\":18446744073709551615") == std::string::npos,
          "UINT64_MAX encoded as number instead of string");
}

void test_decode_rejects_mutations() {
  Manifest m = make_valid_manifest();
  std::vector<uint8_t> encoded = encode_manifest(m);
  std::string json(encoded.begin(), encoded.end());

  std::string mutated = replace_substr_exact(json, "\"schema\":1", "\"schema\":2");
  rejects([&]() { decode_manifest(std::vector<uint8_t>(mutated.begin(), mutated.end())); });

  std::string trailing = json + 'x';
  rejects([&]() { decode_manifest(std::vector<uint8_t>(trailing.begin(), trailing.end())); });

  std::string with_nul = json + '\0';
  rejects([&]() { decode_manifest(std::vector<uint8_t>(with_nul.begin(), with_nul.end())); });

  if (json.size() > 10) {
    std::string truncated = json.substr(0, json.size() - 10);
    rejects([&]() { decode_manifest(std::vector<uint8_t>(truncated.begin(), truncated.end())); });
  }

  std::string overflow = replace_substr_exact(json, "18446744073709551615", "18446744073709551616");
  rejects([&]() { decode_manifest(std::vector<uint8_t>(overflow.begin(), overflow.end())); });

  std::string invalid_size = replace_substr_exact(json, "18446744073709551615", "not_a_number");
  rejects(
      [&]() { decode_manifest(std::vector<uint8_t>(invalid_size.begin(), invalid_size.end())); });
}

void test_encode_rejects_invalid() {

  Manifest m1 = make_valid_manifest();
  m1.run_id.clear();
  rejects([&]() { encode_manifest(m1); });

  Manifest m2 = make_valid_manifest();
  m2.fields.clear();
  rejects([&]() { encode_manifest(m2); });

  Manifest m3 = make_valid_manifest();
  m3.first_time = 10.0;
  m3.last_time = 2.0;
  rejects([&]() { encode_manifest(m3); });

  Manifest m4 = make_valid_manifest();
  m4.first_time = -1.0;
  rejects([&]() { encode_manifest(m4); });

  Manifest m5 = make_valid_manifest();
  m5.frames[1].name = m5.frames[0].name;
  rejects([&]() { encode_manifest(m5); });

  Manifest m6 = make_valid_manifest();
  m6.frames[0].name.clear();
  rejects([&]() { encode_manifest(m6); });

  Manifest m7 = make_valid_manifest();
  m7.frames[0].sha256 = "short";
  rejects([&]() { encode_manifest(m7); });

  Manifest m8 = make_valid_manifest();
  m8.frames[0].sha256 = std::string(64, 'g');
  rejects([&]() { encode_manifest(m8); });

  Manifest m9 = make_valid_manifest();
  m9.checkpoint->name = m9.frames[0].name;
  rejects([&]() { encode_manifest(m9); });
}

}

}

int main() {
  using namespace planetary::archive;

  try {
    test_round_trip();
    test_matching();
    test_size_encoding_as_string();
    test_decode_rejects_mutations();
    test_encode_rejects_invalid();

    std::cout << "PASS" << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 1;
  }
}
