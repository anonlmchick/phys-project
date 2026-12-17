#include "planetary/archive.hpp"
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <span>
#include <limits>
#include <cmath>

using namespace planetary::archive;
using ByteVec = std::vector<uint8_t>;

static void expect_failure(std::function<void()> f) {
  try {
    f();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("expected failure did not occur");
}

int main() {

  Frame fr;
  fr.step = 42;
  fr.time = 1.5;
  Particle p1;
  p1.id = 0x123456789ABCDEF0ULL;
  p1.body = 1;
  p1.material = 2;
  p1.layer = 3;
  p1.mass = 2.0;
  p1.x = {0.0, -1.0, 3.14};
  p1.v = {0.5, 1.0, -2.0};
  p1.u = -5.0;
  p1.rho = 1.0;
  p1.h = 0.5;
  p1.stress = {1, 2, 3, 4, 5, 6};
  p1.damage = 0.5;
  p1.strength_state = 7;
  p1.active = true;
  Particle p2 = p1;
  p2.id = 0xFEDCBA9876543210ULL;
  p2.u = 100.0;
  p2.v[0] = -0.25;
  fr.particles = {p1, p2};
  fr.temperature = {273.15, 300.0};
  fr.pressure = {101325.0, -500.0};
  auto fr_bytes = encode(fr);
  auto fr_dec = decode_frame(fr_bytes);
  if (fr_dec.step != fr.step || fr_dec.time != fr.time || fr_dec.particles.size() != 2 ||
      fr_dec.temperature.size() != 2 || fr_dec.pressure.size() != 2 ||
      fr_dec.particles[0].id != p1.id || fr_dec.particles[1].id != p2.id ||
      fr_dec.particles[0].u != p1.u || fr_dec.particles[1].v[0] != p2.v[0])
    throw std::runtime_error("frame round-trip mismatch");

  auto fr_reencoded = encode(fr_dec);
  if (fr_bytes.size() != fr_reencoded.size() ||
      std::memcmp(fr_bytes.data(), fr_reencoded.data(), fr_bytes.size()) != 0)
    throw std::runtime_error("frame re-encode mismatch");

  Frame fr_adj = fr;
  fr_adj.particles[0].u = std::nextafter(p1.u, std::numeric_limits<double>::infinity());
  fr_adj.particles[1].v[0] = std::nextafter(p2.v[0], -std::numeric_limits<double>::infinity());
  auto fr_adj_bytes = encode(fr_adj);
  auto fr_adj_dec = decode_frame(fr_adj_bytes);
  auto fr_adj_reencoded = encode(fr_adj_dec);
  if (fr_adj_bytes.size() != fr_adj_reencoded.size() ||
      std::memcmp(fr_adj_bytes.data(), fr_adj_reencoded.data(), fr_adj_bytes.size()) != 0)
    throw std::runtime_error("frame adjacent values re-encode mismatch");

  Checkpoint ck;
  ck.step = 99;
  ck.time = 2.25;
  ck.dt = 0.05;
  ck.particles = {p1, p2};
  Defect d1;
  d1.threshold = 0.1;
  d1.radius = 0.2;
  d1.active = true;
  Defect d2;
  d2.threshold = 0.3;
  d2.radius = 5.0;
  d2.active = false;
  ck.defects = {{{d1, d2, d1, d2, d1, d2}, {d2, d1, d2, d1, d2, d1}}};
  auto ck_bytes = encode(ck);
  auto ck_dec = decode_checkpoint(ck_bytes);
  if (ck_dec.step != ck.step || ck_dec.time != ck.time || ck_dec.dt != ck.dt ||
      ck_dec.particles.size() != 2 || ck_dec.defects.size() != 2 ||
      ck_dec.defects[0][1].active != false || ck_dec.defects[1][0].threshold != d2.threshold)
    throw std::runtime_error("checkpoint round-trip mismatch");

  auto ck_reencoded = encode(ck_dec);
  if (ck_bytes.size() != ck_reencoded.size() ||
      std::memcmp(ck_bytes.data(), ck_reencoded.data(), ck_bytes.size()) != 0)
    throw std::runtime_error("checkpoint re-encode mismatch");

  Checkpoint ck_adj = ck;
  ck_adj.particles[0].u = std::nextafter(p1.u, std::numeric_limits<double>::infinity());
  ck_adj.particles[1].v[0] = std::nextafter(p2.v[0], -std::numeric_limits<double>::infinity());
  ck_adj.defects[0][0].threshold =
      std::nextafter(d1.threshold, std::numeric_limits<double>::infinity());
  ck_adj.defects[1][1].threshold =
      std::nextafter(d2.threshold, -std::numeric_limits<double>::infinity());
  auto ck_adj_bytes = encode(ck_adj);
  auto ck_adj_dec = decode_checkpoint(ck_adj_bytes);
  auto ck_adj_reencoded = encode(ck_adj_dec);
  if (ck_adj_bytes.size() != ck_adj_reencoded.size() ||
      std::memcmp(ck_adj_bytes.data(), ck_adj_reencoded.data(), ck_adj_bytes.size()) != 0)
    throw std::runtime_error("checkpoint adjacent values re-encode mismatch");

  Checkpoint ck_diff = ck;
  ck_diff.defects[0][2].threshold = 0.7;
  ck_diff.defects[1][4].radius = 1.5;
  ck_diff.defects[0][5].active = true;
  auto ck_diff_bytes = encode(ck_diff);
  auto ck_diff_dec = decode_checkpoint(ck_diff_bytes);
  auto ck_diff_reencoded = encode(ck_diff_dec);
  if (ck_diff_bytes.size() != ck_diff_reencoded.size() ||
      std::memcmp(ck_diff_bytes.data(), ck_diff_reencoded.data(), ck_diff_bytes.size()) != 0)
    throw std::runtime_error("checkpoint different defects re-encode mismatch");

  Checkpoint ck_neg = ck;
  ck_neg.defects[0][1].threshold = -1.0;
  expect_failure([&] { (void)encode(ck_neg); });

  Frame empty_fr;
  empty_fr.step = 1;
  empty_fr.time = 0.0;
  expect_failure([&] { (void)encode(empty_fr); });

  expect_failure([&] {
    auto b = fr_bytes;
    b[8] = 0xFF;
    (void)decode_frame(b);
  });
  expect_failure([&] {
    auto b = ck_bytes;
    b[8] = 0xFF;
    (void)decode_checkpoint(b);
  });

  expect_failure([&] {
    auto b = fr_bytes;
    b[30] |= 0x80;
    (void)decode_frame(b);
  });
  expect_failure([&] {
    auto b = ck_bytes;
    b[38] |= 0x80;
    (void)decode_checkpoint(b);
  });

  for (size_t trunc = 0; trunc <= 30; ++trunc)
    expect_failure(
        [&, trunc] { (void)decode_frame(ByteVec(fr_bytes.begin(), fr_bytes.begin() + trunc)); });
  for (size_t trunc = 0; trunc <= 38; ++trunc)
    expect_failure([&, trunc] {
      (void)decode_checkpoint(ByteVec(ck_bytes.begin(), ck_bytes.begin() + trunc));
    });

  expect_failure(
      [&] { (void)decode_frame(ByteVec(fr_bytes.begin(), fr_bytes.begin() + 31 + 161)); });
  expect_failure(
      [&] { (void)decode_checkpoint(ByteVec(ck_bytes.begin(), ck_bytes.begin() + 39 + 161)); });

  expect_failure([&] {
    auto b = fr_bytes;
    b.push_back(0);
    (void)decode_frame(b);
  });
  expect_failure([&] {
    auto b = ck_bytes;
    b.push_back(0);
    (void)decode_checkpoint(b);
  });

  expect_failure([&] {
    auto b = fr_bytes;
    b[26] = 99;
    (void)decode_frame(b);
  });
  expect_failure([&] {
    auto b = ck_bytes;
    b[34] = 99;
    (void)decode_checkpoint(b);
  });

  expect_failure([&] {
    auto b = fr_bytes;
    size_t first_particle = 31, second_particle = first_particle + 161;
    for (int i = 0; i < 8; ++i)
      b[second_particle + i] = b[first_particle + i];
    (void)decode_frame(b);
  });
  expect_failure([&] {
    auto b = ck_bytes;
    size_t first_particle = 39, second_particle = first_particle + 161;
    for (int i = 0; i < 8; ++i)
      b[second_particle + i] = b[first_particle + i];
    (void)decode_checkpoint(b);
  });

  expect_failure([&] { (void)decode_checkpoint(fr_bytes); });
  expect_failure([&] { (void)decode_frame(ck_bytes); });

  Frame fr_edge;
  fr_edge.step = UINT64_MAX;
  fr_edge.time = std::numeric_limits<double>::max();
  Particle pe;
  pe.id = 0;
  pe.body = UINT32_MAX;
  pe.material = 0;
  pe.layer = UINT32_MAX;
  pe.mass = std::numeric_limits<double>::min();
  pe.x = {0, 0, 0};
  pe.v = {0, 0, 0};
  pe.u = std::numeric_limits<double>::max();
  pe.rho = std::numeric_limits<double>::min();
  pe.h = std::numeric_limits<double>::min();
  pe.stress = {0, 0, 0, 0, 0, 0};
  pe.damage = 1.0;
  pe.strength_state = 0;
  pe.active = false;
  fr_edge.particles = {pe, pe};
  fr_edge.particles[1].id = 1;
  fr_edge.temperature = {0.0, std::numeric_limits<double>::max()};
  fr_edge.pressure = {0.0, -std::numeric_limits<double>::max()};
  (void)encode(fr_edge);

  return 0;
}
