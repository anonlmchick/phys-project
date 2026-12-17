#include "planetary/manifest.hpp"

#include <json-c/json.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>

namespace planetary::archive {

namespace {

constexpr std::size_t kMaxInputSize = 8 * 1024 * 1024;

[[noreturn]] void throw_invalid(const char *msg) { throw std::invalid_argument(msg); }

void validate_name(std::string_view name) {
  if (name.empty() || name == "." || name == "..")
    throw_invalid("bad artifact name");
  for (char c : name) {
    bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
              c == '_' || c == '.' || c == '-';
    if (!ok)
      throw_invalid("bad artifact name char");
  }
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos)
    throw_invalid("bad artifact name slash");
}

void validate_sha256(std::string_view sha) {
  if (sha.size() != 64)
    throw_invalid("sha256 must be 64 hex");
  for (char c : sha) {
    bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok)
      throw_invalid("sha256 must be lowercase hex");
  }
}

void validate_required_string(std::string_view s, const char *field) {
  if (s.empty()) {
    std::string msg = std::string(field) + " must be non-empty";
    throw_invalid(msg.c_str());
  }
}

void validate_required_string_no_nul(std::string_view s, const char *field) {
  validate_required_string(s, field);
  if (s.find('\0') != std::string_view::npos) {
    std::string msg = std::string(field) + " contains NUL byte";
    throw_invalid(msg.c_str());
  }
}

void validate_times(const Manifest &m) {
  if (!std::isfinite(m.first_time) || !std::isfinite(m.last_time))
    throw_invalid("times must be finite");
  if (m.first_time < 0 || m.last_time < 0)
    throw_invalid("times must be non-negative");
  if (m.first_time > m.last_time)
    throw_invalid("first_time must be <= last_time");
  if (m.contact_time && (!std::isfinite(*m.contact_time) || *m.contact_time < 0))
    throw_invalid("contact_time invalid");
  if (m.contact_time && *m.contact_time > m.last_time)
    throw_invalid("contact_time must be <= last_time");
}

void validate_manifest(const Manifest &m) {
  validate_required_string_no_nul(m.run_id, "run_id");
  validate_required_string_no_nul(m.physics_key, "physics_key");
  validate_required_string_no_nul(m.producer, "producer");
  validate_required_string_no_nul(m.model_version, "model_version");
  validate_required_string_no_nul(m.solver_version, "solver_version");
  validate_required_string_no_nul(m.device, "device");
  validate_required_string_no_nul(m.coordinate_frame, "coordinate_frame");
  validate_required_string_no_nul(m.precision, "precision");
  validate_sha256(m.physics_key);
  validate_times(m);

  if (m.fields.empty())
    throw_invalid("fields must be non-empty");
  std::set<std::string> seen_fields;
  for (const auto &f : m.fields) {
    validate_required_string_no_nul(f, "field");
    if (!seen_fields.insert(f).second)
      throw_invalid("duplicate field");
  }

  if (m.frames.empty())
    throw_invalid("frames must be non-empty");
  std::set<std::string> seen_names;
  for (const auto &fr : m.frames) {
    validate_name(fr.name);
    validate_sha256(fr.sha256);
    if (!seen_names.insert(fr.name).second)
      throw_invalid("duplicate frame name");
  }

  if (m.checkpoint) {
    validate_name(m.checkpoint->name);
    validate_sha256(m.checkpoint->sha256);
    if (seen_names.count(m.checkpoint->name) > 0)
      throw_invalid("checkpoint name duplicates frame name");
  }
}

json_object *json_from_manifest(const Manifest &m) {
  json_object *root = json_object_new_object();
  json_object_object_add(root, "schema", json_object_new_int(1));
  json_object_object_add(root, "units", json_object_new_string("SI"));
  json_object_object_add(root, "run_id", json_object_new_string(m.run_id.c_str()));
  json_object_object_add(root, "physics_key", json_object_new_string(m.physics_key.c_str()));
  json_object_object_add(root, "producer", json_object_new_string(m.producer.c_str()));
  json_object_object_add(root, "model_version", json_object_new_string(m.model_version.c_str()));
  json_object_object_add(root, "solver_version", json_object_new_string(m.solver_version.c_str()));
  json_object_object_add(root, "device", json_object_new_string(m.device.c_str()));
  json_object_object_add(root, "coordinate_frame",
                         json_object_new_string(m.coordinate_frame.c_str()));
  json_object_object_add(root, "precision", json_object_new_string(m.precision.c_str()));
  json_object_object_add(root, "first_time", json_object_new_double(m.first_time));
  json_object_object_add(root, "last_time", json_object_new_double(m.last_time));
  if (m.contact_time)
    json_object_object_add(root, "contact_time", json_object_new_double(*m.contact_time));
  else
    json_object_object_add(root, "contact_time", nullptr);
  json_object_object_add(root, "complete", json_object_new_boolean(m.complete));

  json_object *fields = json_object_new_array();
  for (const auto &f : m.fields)
    json_object_array_add(fields, json_object_new_string(f.c_str()));
  json_object_object_add(root, "fields", fields);

  json_object *frames = json_object_new_array();
  for (const auto &fr : m.frames) {
    json_object *jfr = json_object_new_object();
    json_object_object_add(jfr, "name", json_object_new_string(fr.name.c_str()));
    json_object_object_add(jfr, "sha256", json_object_new_string(fr.sha256.c_str()));
    std::string size_str = std::to_string(fr.size);
    json_object_object_add(jfr, "size", json_object_new_string(size_str.c_str()));
    json_object_array_add(frames, jfr);
  }
  json_object_object_add(root, "frames", frames);

  if (m.checkpoint) {
    json_object *jcp = json_object_new_object();
    json_object_object_add(jcp, "name", json_object_new_string(m.checkpoint->name.c_str()));
    json_object_object_add(jcp, "sha256", json_object_new_string(m.checkpoint->sha256.c_str()));
    std::string size_str = std::to_string(m.checkpoint->size);
    json_object_object_add(jcp, "size", json_object_new_string(size_str.c_str()));
    json_object_object_add(root, "checkpoint", jcp);
  } else {
    json_object_object_add(root, "checkpoint", nullptr);
  }

  return root;
}

std::string get_string_ex(json_object *root, const char *key) {
  json_object *obj;
  if (!json_object_object_get_ex(root, key, &obj) || json_object_get_type(obj) != json_type_string)
    throw_invalid("bad string field");
  const char *s = json_object_get_string(obj);
  int len = json_object_get_string_len(obj);
  if (len < 0 || static_cast<std::size_t>(len) != std::strlen(s))
    throw_invalid("string contains NUL byte");
  std::string result(s, static_cast<std::size_t>(len));
  return result;
}

double get_double_ex(json_object *root, const char *key) {
  json_object *obj;
  if (!json_object_object_get_ex(root, key, &obj) || json_object_get_type(obj) != json_type_double)
    throw_invalid("bad double field");
  double d = json_object_get_double(obj);
  if (!std::isfinite(d))
    throw_invalid("non-finite double");
  return d;
}

bool get_bool_ex(json_object *root, const char *key) {
  json_object *obj;
  if (!json_object_object_get_ex(root, key, &obj) || json_object_get_type(obj) != json_type_boolean)
    throw_invalid("bad bool field");
  return json_object_get_boolean(obj);
}

std::uint64_t parse_size_string(json_object *obj) {
  if (json_object_get_type(obj) != json_type_string)
    throw_invalid("bad size field, must be string");
  const char *s = json_object_get_string(obj);
  int len = json_object_get_string_len(obj);
  if (len < 0 || static_cast<std::size_t>(len) != std::strlen(s))
    throw_invalid("size string contains NUL byte");
  if (len == 0)
    throw_invalid("size string is empty");

  std::string_view sv(s, static_cast<std::size_t>(len));

  if (sv.size() > 1 && sv[0] == '0')
    throw_invalid("size has leading zeros");

  std::uint64_t value = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), value, 10);
  if (ec != std::errc() || ptr != sv.data() + sv.size())
    throw_invalid("bad size: overflow or invalid characters");
  return value;
}

Manifest manifest_from_json(json_object *root) {
  Manifest m;
  json_object *obj;

  if (!json_object_object_get_ex(root, "schema", &obj) ||
      json_object_get_type(obj) != json_type_int || json_object_get_int(obj) != 1)
    throw_invalid("schema must be 1");
  if (!json_object_object_get_ex(root, "units", &obj) ||
      json_object_get_type(obj) != json_type_string ||
      std::strcmp(json_object_get_string(obj), "SI") != 0)
    throw_invalid("units must be \"SI\"");

  m.run_id = get_string_ex(root, "run_id");
  m.physics_key = get_string_ex(root, "physics_key");
  m.producer = get_string_ex(root, "producer");
  m.model_version = get_string_ex(root, "model_version");
  m.solver_version = get_string_ex(root, "solver_version");
  m.device = get_string_ex(root, "device");
  m.coordinate_frame = get_string_ex(root, "coordinate_frame");
  m.precision = get_string_ex(root, "precision");
  m.first_time = get_double_ex(root, "first_time");
  m.last_time = get_double_ex(root, "last_time");
  m.complete = get_bool_ex(root, "complete");

  if (!json_object_object_get_ex(root, "contact_time", &obj))
    throw_invalid("missing contact_time");
  if (json_object_get_type(obj) == json_type_null) {
    m.contact_time = std::nullopt;
  } else if (json_object_get_type(obj) == json_type_double) {
    double d = json_object_get_double(obj);
    if (!std::isfinite(d))
      throw_invalid("non-finite contact_time");
    m.contact_time = d;
  } else {
    throw_invalid("bad contact_time");
  }

  if (!json_object_object_get_ex(root, "fields", &obj) ||
      json_object_get_type(obj) != json_type_array)
    throw_invalid("fields must be array");
  int flen = json_object_array_length(obj);
  if (flen == 0)
    throw_invalid("fields empty");
  for (int i = 0; i < flen; ++i) {
    json_object *e = json_object_array_get_idx(obj, i);
    if (json_object_get_type(e) != json_type_string)
      throw_invalid("bad field entry");
    const char *s = json_object_get_string(e);
    int len = json_object_get_string_len(e);
    if (len < 0 || static_cast<std::size_t>(len) != std::strlen(s))
      throw_invalid("field contains NUL byte");
    m.fields.emplace_back(s, static_cast<std::size_t>(len));
  }

  if (!json_object_object_get_ex(root, "frames", &obj) ||
      json_object_get_type(obj) != json_type_array)
    throw_invalid("frames must be array");
  int frlen = json_object_array_length(obj);
  if (frlen == 0)
    throw_invalid("frames empty");
  for (int i = 0; i < frlen; ++i) {
    json_object *e = json_object_array_get_idx(obj, i);
    if (json_object_get_type(e) != json_type_object)
      throw_invalid("bad frame entry");
    FileRecord fr;
    json_object *o;
    if (!json_object_object_get_ex(e, "name", &o) || json_object_get_type(o) != json_type_string)
      throw_invalid("bad frame name");
    const char *name_s = json_object_get_string(o);
    int name_len = json_object_get_string_len(o);
    if (name_len < 0 || static_cast<std::size_t>(name_len) != std::strlen(name_s))
      throw_invalid("frame name contains NUL byte");
    fr.name.assign(name_s, static_cast<std::size_t>(name_len));

    if (!json_object_object_get_ex(e, "sha256", &o) || json_object_get_type(o) != json_type_string)
      throw_invalid("bad frame sha256");
    const char *sha_s = json_object_get_string(o);
    int sha_len = json_object_get_string_len(o);
    if (sha_len < 0 || static_cast<std::size_t>(sha_len) != std::strlen(sha_s))
      throw_invalid("frame sha256 contains NUL byte");
    fr.sha256.assign(sha_s, static_cast<std::size_t>(sha_len));

    if (!json_object_object_get_ex(e, "size", &o))
      throw_invalid("bad frame size");
    fr.size = parse_size_string(o);
    m.frames.push_back(std::move(fr));
  }

  if (!json_object_object_get_ex(root, "checkpoint", &obj))
    throw_invalid("missing checkpoint");
  if (json_object_get_type(obj) == json_type_null) {
    m.checkpoint = std::nullopt;
  } else if (json_object_get_type(obj) == json_type_object) {
    FileRecord cp;
    json_object *o;
    if (!json_object_object_get_ex(obj, "name", &o) || json_object_get_type(o) != json_type_string)
      throw_invalid("bad checkpoint name");
    const char *name_s = json_object_get_string(o);
    int name_len = json_object_get_string_len(o);
    if (name_len < 0 || static_cast<std::size_t>(name_len) != std::strlen(name_s))
      throw_invalid("checkpoint name contains NUL byte");
    cp.name.assign(name_s, static_cast<std::size_t>(name_len));

    if (!json_object_object_get_ex(obj, "sha256", &o) ||
        json_object_get_type(o) != json_type_string)
      throw_invalid("bad checkpoint sha256");
    const char *sha_s = json_object_get_string(o);
    int sha_len = json_object_get_string_len(o);
    if (sha_len < 0 || static_cast<std::size_t>(sha_len) != std::strlen(sha_s))
      throw_invalid("checkpoint sha256 contains NUL byte");
    cp.sha256.assign(sha_s, static_cast<std::size_t>(sha_len));

    if (!json_object_object_get_ex(obj, "size", &o))
      throw_invalid("bad checkpoint size");
    cp.size = parse_size_string(o);
    m.checkpoint = std::move(cp);
  } else {
    throw_invalid("bad checkpoint");
  }

  validate_manifest(m);
  return m;
}

bool is_whitespace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

}

std::vector<std::uint8_t> encode_manifest(const Manifest &m) {
  validate_manifest(m);
  json_object *root = json_from_manifest(m);
  const char *str = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
  std::vector<std::uint8_t> out(str, str + std::strlen(str));
  json_object_put(root);
  if (out.size() > kMaxInputSize) {
    throw_invalid("manifest too large when encoded");
  }
  return out;
}

Manifest decode_manifest(std::span<const std::uint8_t> data) {
  if (data.size() > kMaxInputSize)
    throw_invalid("manifest too large");
  if (data.empty())
    throw_invalid("empty manifest");

  for (auto byte : data) {
    if (byte == 0)
      throw_invalid("NUL byte in input");
  }

  std::vector<char> buf(data.begin(), data.end());
  buf.push_back('\0');

  json_tokener *tok_raw = json_tokener_new();
  if (!tok_raw)
    throw std::runtime_error("json_tokener_new allocation failure");
  json_tokener_set_flags(tok_raw, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  std::unique_ptr<json_tokener, decltype(&json_tokener_free)> tok(tok_raw, json_tokener_free);

  json_object *root_raw =
      json_tokener_parse_ex(tok.get(), buf.data(), static_cast<int>(buf.size()));
  json_tokener_error err = json_tokener_get_error(tok.get());

  if (err != json_tokener_success || !root_raw) {
    throw_invalid("JSON parse error");
  }

  std::unique_ptr<json_object, decltype(&json_object_put)> root(root_raw, json_object_put);

  std::size_t parse_end = json_tokener_get_parse_end(tok.get());
  if (parse_end > data.size()) {
    throw_invalid("invalid parse end");
  }

  for (std::size_t i = parse_end; i < data.size(); ++i) {
    if (!is_whitespace(static_cast<char>(data[i]))) {
      throw_invalid("trailing garbage after JSON");
    }
  }

  return manifest_from_json(root.get());
}

Match match_manifest(const Manifest &m, std::string_view physics_key, double first_time,
                     double last_time, std::span<const std::string> fields) {
  if (!std::isfinite(first_time) || !std::isfinite(last_time))
    throw std::invalid_argument("requested times must be finite");
  if (first_time < 0 || last_time < 0)
    throw std::invalid_argument("requested times must be non-negative");
  if (first_time > last_time)
    throw std::invalid_argument("requested first_time > last_time");

  if (m.physics_key != physics_key)
    return Match::incompatible;

  for (const auto &rf : fields) {
    bool found = false;
    for (const auto &mf : m.fields) {
      if (mf == rf) {
        found = true;
        break;
      }
    }
    if (!found)
      return Match::incompatible;
  }

  if (m.first_time <= first_time && m.last_time >= last_time)
    return Match::reuse;
  if (m.first_time <= first_time && first_time <= m.last_time && m.last_time < last_time &&
      m.checkpoint)
    return Match::resume;
  return Match::incompatible;
}

}
