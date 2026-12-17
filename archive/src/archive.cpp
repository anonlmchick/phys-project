#include "planetary/archive.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace planetary::archive {
namespace {

constexpr char FRAME_MAGIC[] = "PLNTFRME";
constexpr char CKPT_MAGIC[] = "PLNTCKPT";
constexpr std::uint32_t PARTICLE_SIZE = 161;
constexpr std::uint32_t DEFECT_SIZE = 17;

template <typename T> void append_le(std::vector<std::uint8_t> &out, T value) {
  if constexpr (std::endian::native == std::endian::big) {
    auto *bytes = reinterpret_cast<std::uint8_t *>(&value);
    for (std::size_t i = 0; i < sizeof(T) / 2; ++i)
      std::swap(bytes[i], bytes[sizeof(T) - 1 - i]);
  }
  const auto *bytes = reinterpret_cast<const std::uint8_t *>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T> T read_le(const std::uint8_t *p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  if constexpr (std::endian::native == std::endian::big) {
    auto *bytes = reinterpret_cast<std::uint8_t *>(&value);
    for (std::size_t i = 0; i < sizeof(T) / 2; ++i)
      std::swap(bytes[i], bytes[sizeof(T) - 1 - i]);
  }
  return value;
}

bool validate_scalar(double v) { return std::isfinite(v); }

bool validate_particle(const Particle &p) {
  return validate_scalar(p.mass) && p.mass > 0.0 && validate_scalar(p.u) &&
         validate_scalar(p.rho) && p.rho > 0.0 && validate_scalar(p.h) && p.h > 0.0 &&
         validate_scalar(p.damage) && p.damage >= 0.0 && p.damage <= 1.0 &&
         std::all_of(p.x.begin(), p.x.end(), validate_scalar) &&
         std::all_of(p.v.begin(), p.v.end(), validate_scalar) &&
         std::all_of(p.stress.begin(), p.stress.end(), validate_scalar);
}

void validate_unique_ids(const std::vector<Particle> &particles, const char *context) {
  std::unordered_set<std::uint64_t> ids;
  ids.reserve(particles.size());
  for (const auto &p : particles) {
    if (!ids.insert(p.id).second)
      throw std::runtime_error(std::string(context) + ": duplicate particle ID");
  }
}

void append_particle(std::vector<std::uint8_t> &out, const Particle &p) {
  append_le(out, p.id);
  append_le(out, p.body);
  append_le(out, p.material);
  append_le(out, p.layer);
  append_le(out, p.mass);
  for (double d : p.x)
    append_le(out, d);
  for (double d : p.v)
    append_le(out, d);
  append_le(out, p.u);
  append_le(out, p.rho);
  append_le(out, p.h);
  for (double d : p.stress)
    append_le(out, d);
  append_le(out, p.damage);
  append_le(out, p.strength_state);
  append_le(out, static_cast<std::uint8_t>(p.active ? 1 : 0));
}

void append_defect(std::vector<std::uint8_t> &out, const Defect &d) {
  append_le(out, d.threshold);
  append_le(out, d.radius);
  append_le(out, static_cast<std::uint8_t>(d.active ? 1 : 0));
}

Particle read_particle(const std::uint8_t *p) {
  Particle particle;
  particle.id = read_le<std::uint64_t>(p);
  particle.body = read_le<std::uint32_t>(p + 8);
  particle.material = read_le<std::uint32_t>(p + 12);
  particle.layer = read_le<std::uint32_t>(p + 16);
  particle.mass = std::bit_cast<double>(read_le<std::uint64_t>(p + 20));
  for (int i = 0; i < 3; ++i)
    particle.x[i] = std::bit_cast<double>(read_le<std::uint64_t>(p + 28 + i * 8));
  for (int i = 0; i < 3; ++i)
    particle.v[i] = std::bit_cast<double>(read_le<std::uint64_t>(p + 52 + i * 8));
  particle.u = std::bit_cast<double>(read_le<std::uint64_t>(p + 76));
  particle.rho = std::bit_cast<double>(read_le<std::uint64_t>(p + 84));
  particle.h = std::bit_cast<double>(read_le<std::uint64_t>(p + 92));
  for (int i = 0; i < 6; ++i)
    particle.stress[i] = std::bit_cast<double>(read_le<std::uint64_t>(p + 100 + i * 8));
  particle.damage = std::bit_cast<double>(read_le<std::uint64_t>(p + 148));
  particle.strength_state = read_le<std::uint32_t>(p + 156);
  std::uint8_t active_byte = p[160];
  if (active_byte > 1)
    throw std::runtime_error("Decode: invalid bool value");
  particle.active = (active_byte == 1);
  return particle;
}

Defect read_defect(const std::uint8_t *p) {
  Defect d;
  d.threshold = std::bit_cast<double>(read_le<std::uint64_t>(p));
  d.radius = std::bit_cast<double>(read_le<std::uint64_t>(p + 8));
  std::uint8_t active_byte = p[16];
  if (active_byte > 1)
    throw std::runtime_error("Decode: invalid bool value");
  d.active = (active_byte == 1);
  return d;
}

bool check_magic(const std::uint8_t *data, const char *magic) {
  return std::memcmp(data, magic, 8) == 0;
}

}

std::vector<std::uint8_t> encode(const Frame &frame) {
  if (!validate_scalar(frame.time) || frame.time < 0.0)
    throw std::runtime_error("Frame encode: invalid time");
  if (frame.particles.empty() || frame.particles.size() > 1048576)
    throw std::runtime_error("Frame encode: invalid particle count");
  validate_unique_ids(frame.particles, "Frame encode");

  std::uint8_t bits = 0;
  if (!frame.temperature.empty())
    bits |= 1;
  if (!frame.pressure.empty())
    bits |= 2;
  if ((!frame.temperature.empty() && frame.temperature.size() != frame.particles.size()) ||
      (!frame.pressure.empty() && frame.pressure.size() != frame.particles.size()))
    throw std::runtime_error("Frame encode: T/P size mismatch");

  for (const auto &p : frame.particles)
    if (!validate_particle(p))
      throw std::runtime_error("Frame encode: invalid particle value");

  if (bits & 1)
    for (double t : frame.temperature)
      if (!validate_scalar(t) || t < 0.0)
        throw std::runtime_error("Frame encode: invalid temperature");
  if (bits & 2)
    for (double pr : frame.pressure)
      if (!validate_scalar(pr))
        throw std::runtime_error("Frame encode: invalid pressure");

  std::size_t total = 31 + static_cast<std::size_t>(frame.particles.size()) * PARTICLE_SIZE;
  if (bits & 1)
    total += static_cast<std::size_t>(frame.particles.size()) * 8;
  if (bits & 2)
    total += static_cast<std::size_t>(frame.particles.size()) * 8;

  std::vector<std::uint8_t> out;
  out.reserve(total);
  out.insert(out.end(), FRAME_MAGIC, FRAME_MAGIC + 8);
  append_le(out, static_cast<std::uint16_t>(1));
  append_le(out, frame.step);
  append_le(out, frame.time);
  append_le(out, static_cast<std::uint32_t>(frame.particles.size()));
  out.push_back(bits);

  for (const auto &p : frame.particles)
    append_particle(out, p);

  if (bits & 1)
    for (double t : frame.temperature)
      append_le(out, t);
  if (bits & 2)
    for (double pr : frame.pressure)
      append_le(out, pr);

  return out;
}

std::vector<std::uint8_t> encode(const Checkpoint &checkpoint) {
  if (!validate_scalar(checkpoint.time) || checkpoint.time < 0.0)
    throw std::runtime_error("Checkpoint encode: invalid time");
  if (!validate_scalar(checkpoint.dt) || checkpoint.dt <= 0.0)
    throw std::runtime_error("Checkpoint encode: invalid dt");
  if (checkpoint.particles.empty() || checkpoint.particles.size() > 1048576)
    throw std::runtime_error("Checkpoint encode: invalid particle count");
  validate_unique_ids(checkpoint.particles, "Checkpoint encode");

  std::uint8_t bits = 0;
  if (!checkpoint.defects.empty()) {
    bits |= 1;
    if (checkpoint.defects.size() != checkpoint.particles.size())
      throw std::runtime_error("Checkpoint encode: defects size mismatch");
  }

  for (const auto &p : checkpoint.particles)
    if (!validate_particle(p))
      throw std::runtime_error("Checkpoint encode: invalid particle value");

  if (bits & 1) {
    for (const auto &arr : checkpoint.defects)
      for (const auto &d : arr) {
        if (!validate_scalar(d.threshold) || d.threshold < 0.0 || !validate_scalar(d.radius) ||
            d.radius < 0.0)
          throw std::runtime_error("Checkpoint encode: invalid defect value");
      }
  }

  std::size_t total = 39 + static_cast<std::size_t>(checkpoint.particles.size()) * PARTICLE_SIZE;
  if (bits & 1)
    total += static_cast<std::size_t>(checkpoint.particles.size()) * 6 * DEFECT_SIZE;

  std::vector<std::uint8_t> out;
  out.reserve(total);
  out.insert(out.end(), CKPT_MAGIC, CKPT_MAGIC + 8);
  append_le(out, static_cast<std::uint16_t>(1));
  append_le(out, checkpoint.step);
  append_le(out, checkpoint.time);
  append_le(out, checkpoint.dt);
  append_le(out, static_cast<std::uint32_t>(checkpoint.particles.size()));
  out.push_back(bits);

  for (const auto &p : checkpoint.particles)
    append_particle(out, p);

  if (bits & 1) {
    for (const auto &arr : checkpoint.defects)
      for (const auto &d : arr)
        append_defect(out, d);
  }

  return out;
}

Frame decode_frame(std::span<const std::uint8_t> data) {
  if (data.size() < 31)
    throw std::runtime_error("Decode frame: too short");
  if (!check_magic(data.data(), FRAME_MAGIC))
    throw std::runtime_error("Decode frame: bad magic");
  if (read_le<std::uint16_t>(data.data() + 8) != 1)
    throw std::runtime_error("Decode frame: bad version");

  std::uint64_t step = read_le<std::uint64_t>(data.data() + 10);
  double time = std::bit_cast<double>(read_le<std::uint64_t>(data.data() + 18));
  std::uint32_t n = read_le<std::uint32_t>(data.data() + 26);
  std::uint8_t bits = data[30];

  if (bits & ~0x03)
    throw std::runtime_error("Decode frame: unknown bits");
  if (n < 1 || n > 1048576)
    throw std::runtime_error("Decode frame: invalid N");

  std::size_t expected = 31 + static_cast<std::size_t>(n) * PARTICLE_SIZE;
  if (bits & 1)
    expected += static_cast<std::size_t>(n) * 8;
  if (bits & 2)
    expected += static_cast<std::size_t>(n) * 8;
  if (data.size() != expected)
    throw std::runtime_error("Decode frame: exact length mismatch");

  if (!validate_scalar(time) || time < 0.0)
    throw std::runtime_error("Decode frame: invalid time");

  Frame frame;
  frame.step = step;
  frame.time = time;
  frame.particles.reserve(n);

  const std::uint8_t *ptr = data.data() + 31;
  for (std::uint32_t i = 0; i < n; ++i) {
    Particle p = read_particle(ptr);
    if (!validate_particle(p))
      throw std::runtime_error("Decode frame: invalid particle");
    frame.particles.push_back(std::move(p));
    ptr += PARTICLE_SIZE;
  }
  validate_unique_ids(frame.particles, "Decode frame");

  if (bits & 1) {
    frame.temperature.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      double t = std::bit_cast<double>(read_le<std::uint64_t>(ptr));
      if (!validate_scalar(t) || t < 0.0)
        throw std::runtime_error("Decode frame: invalid temperature");
      frame.temperature.push_back(t);
      ptr += 8;
    }
  }
  if (bits & 2) {
    frame.pressure.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      double pr = std::bit_cast<double>(read_le<std::uint64_t>(ptr));
      if (!validate_scalar(pr))
        throw std::runtime_error("Decode frame: invalid pressure");
      frame.pressure.push_back(pr);
      ptr += 8;
    }
  }

  return frame;
}

Checkpoint decode_checkpoint(std::span<const std::uint8_t> data) {
  if (data.size() < 39)
    throw std::runtime_error("Decode checkpoint: too short");
  if (!check_magic(data.data(), CKPT_MAGIC))
    throw std::runtime_error("Decode checkpoint: bad magic");
  if (read_le<std::uint16_t>(data.data() + 8) != 1)
    throw std::runtime_error("Decode checkpoint: bad version");

  std::uint64_t step = read_le<std::uint64_t>(data.data() + 10);
  double time = std::bit_cast<double>(read_le<std::uint64_t>(data.data() + 18));
  double dt = std::bit_cast<double>(read_le<std::uint64_t>(data.data() + 26));
  std::uint32_t n = read_le<std::uint32_t>(data.data() + 34);
  std::uint8_t bits = data[38];

  if (bits & ~0x01)
    throw std::runtime_error("Decode checkpoint: unknown bits");
  if (n < 1 || n > 1048576)
    throw std::runtime_error("Decode checkpoint: invalid N");

  std::size_t expected = 39 + static_cast<std::size_t>(n) * PARTICLE_SIZE;
  if (bits & 1)
    expected += static_cast<std::size_t>(n) * 6 * DEFECT_SIZE;
  if (data.size() != expected)
    throw std::runtime_error("Decode checkpoint: exact length mismatch");

  if (!validate_scalar(time) || time < 0.0)
    throw std::runtime_error("Decode checkpoint: invalid time");
  if (!validate_scalar(dt) || dt <= 0.0)
    throw std::runtime_error("Decode checkpoint: invalid dt");

  Checkpoint checkpoint;
  checkpoint.step = step;
  checkpoint.time = time;
  checkpoint.dt = dt;
  checkpoint.particles.reserve(n);

  const std::uint8_t *ptr = data.data() + 39;
  for (std::uint32_t i = 0; i < n; ++i) {
    Particle p = read_particle(ptr);
    if (!validate_particle(p))
      throw std::runtime_error("Decode checkpoint: invalid particle");
    checkpoint.particles.push_back(std::move(p));
    ptr += PARTICLE_SIZE;
  }
  validate_unique_ids(checkpoint.particles, "Decode checkpoint");

  if (bits & 1) {
    checkpoint.defects.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
      std::array<Defect, 6> arr;
      for (int j = 0; j < 6; ++j) {
        Defect d = read_defect(ptr);
        if (!validate_scalar(d.threshold) || d.threshold < 0.0 || !validate_scalar(d.radius) ||
            d.radius < 0.0)
          throw std::runtime_error("Decode checkpoint: invalid defect value");
        arr[j] = d;
        ptr += DEFECT_SIZE;
      }
      checkpoint.defects.push_back(std::move(arr));
    }
  }

  return checkpoint;
}

}
