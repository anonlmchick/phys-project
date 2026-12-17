#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace planetary::archive {

struct Particle {
  std::uint64_t id;
  std::uint32_t body, material, layer;
  double mass;
  std::array<double, 3> x, v;
  double u, rho, h;
  std::array<double, 6> stress;
  double damage;
  std::uint32_t strength_state;
  bool active;
};

struct Defect {
  double threshold, radius;
  bool active;
};

struct Frame {
  std::uint64_t step;
  double time;
  std::vector<Particle> particles;
  std::vector<double> temperature, pressure;
};

struct Checkpoint {
  std::uint64_t step;
  double time, dt;
  std::vector<Particle> particles;
  std::vector<std::array<Defect, 6>> defects;
};

std::vector<std::uint8_t> encode(const Frame &frame);
std::vector<std::uint8_t> encode(const Checkpoint &checkpoint);
Frame decode_frame(std::span<const std::uint8_t> data);
Checkpoint decode_checkpoint(std::span<const std::uint8_t> data);

}
