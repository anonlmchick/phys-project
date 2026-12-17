#include <cuda_runtime.h>
#include "planetary/gravity.hpp"
#include "planetary/orbit.hpp"
#include "planetary/archive.hpp"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <span>
#include <iostream>

using namespace planetary;
using namespace planetary::archive;

namespace {

struct OrbitResult {
  std::vector<GravityBody> bodies;
  std::vector<Velocity> velocities;
  std::vector<GravityField> fields;
  std::vector<uint8_t> checkpoint_data;
};

OrbitResult run_orbit(int steps, double dt) {
  constexpr int N = 2;
  const double m1 = 3.0e24, m2 = 1.0e24;
  const double r0 = 1.0e7;
  const double h1 = 1.0e5, h2 = 1.0e5;
  const double eps = 5.0e4;
  const double omega =
      std::sqrt(gravitational_constant * (m1 + m2) / std::pow(r0 * r0 + eps * eps, 1.5));
  const double M = m1 + m2;
  const double v_rel = omega * r0;

  const double r1 = (m2 / M) * r0;
  const double r2 = (m1 / M) * r0;
  const double v1 = (m2 / M) * v_rel;
  const double v2 = (m1 / M) * v_rel;

  std::vector<GravityBody> h_bodies(N);
  std::vector<Velocity> h_vel(N);
  h_bodies[0] = {r1, 0.0, 0.0, m1, h1};
  h_bodies[1] = {-r2, 0.0, 0.0, m2, h2};
  h_vel[0] = {0.0, v1, 0.0};
  h_vel[1] = {0.0, -v2, 0.0};

  cudaStream_t stream = nullptr;
  GravityBody *d_bodies;
  Velocity *d_vel;
  GravityField *d_field;

  cudaError_t err = cudaMalloc(&d_bodies, N * sizeof(GravityBody));
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMalloc bodies failed");
  err = cudaMalloc(&d_vel, N * sizeof(Velocity));
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMalloc velocity failed");
  err = cudaMalloc(&d_field, N * sizeof(GravityField));
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMalloc field failed");

  err = cudaMemcpy(d_bodies, h_bodies.data(), N * sizeof(GravityBody), cudaMemcpyHostToDevice);
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMemcpy bodies failed");
  err = cudaMemcpy(d_vel, h_vel.data(), N * sizeof(Velocity), cudaMemcpyHostToDevice);
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMemcpy velocity failed");

  launch_gravity(d_bodies, d_field, N, stream);

  for (int i = 0; i < steps; ++i) {
    launch_kdk_step(d_bodies, d_vel, d_field, N, dt, stream);
  }

  cudaStreamSynchronize(stream);

  OrbitResult result;
  result.bodies.resize(N);
  result.velocities.resize(N);
  result.fields.resize(N);

  err = cudaMemcpy(result.bodies.data(), d_bodies, N * sizeof(GravityBody), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMemcpy bodies back failed");
  err = cudaMemcpy(result.velocities.data(), d_vel, N * sizeof(Velocity), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMemcpy velocity back failed");
  err = cudaMemcpy(result.fields.data(), d_field, N * sizeof(GravityField), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess)
    throw std::runtime_error("cudaMemcpy field back failed");

  cudaFree(d_bodies);
  cudaFree(d_vel);
  cudaFree(d_field);

  Checkpoint cp;
  cp.step = steps;
  cp.time = steps * dt;
  cp.dt = dt;
  cp.particles.resize(N);
  for (int i = 0; i < N; ++i) {
    Particle &p = cp.particles[i];
    p.id = i;
    p.body = 0;
    p.material = 0;
    p.layer = 0;
    p.mass = result.bodies[i].mass;
    p.x = {result.bodies[i].x, result.bodies[i].y, result.bodies[i].z};
    p.v = {result.velocities[i].x, result.velocities[i].y, result.velocities[i].z};
    p.u = 0.0;
    p.rho = 1.0;
    p.h = result.bodies[i].h;
    p.stress = {0, 0, 0, 0, 0, 0};
    p.damage = 0.0;
    p.strength_state = 0;
    p.active = true;
  }
  result.checkpoint_data = encode(cp);

  return result;
}

std::pair<double, double> compute_errors(const OrbitResult &result, int steps, double dt) {
  const double m1 = 3.0e24, m2 = 1.0e24;
  const double r0 = 1.0e7;
  const double h1 = 1.0e5, h2 = 1.0e5;
  const double eps = 5.0e4;
  const double omega =
      std::sqrt(gravitational_constant * (m1 + m2) / std::pow(r0 * r0 + eps * eps, 1.5));
  const double T = 2.0 * std::numbers::pi / omega;
  const double theta = omega * (steps * dt);

  double r1 = (m2 / (m1 + m2)) * r0;
  double r2 = (m1 / (m1 + m2)) * r0;
  double cos_t = std::cos(theta), sin_t = std::sin(theta);

  double exp_x1 = r1 * cos_t, exp_y1 = r1 * sin_t;
  double exp_x2 = -r2 * cos_t, exp_y2 = -r2 * sin_t;

  double dx1 = result.bodies[0].x - exp_x1;
  double dy1 = result.bodies[0].y - exp_y1;
  double dx2 = result.bodies[1].x - exp_x2;
  double dy2 = result.bodies[1].y - exp_y2;

  double pos_err = std::sqrt(dx1 * dx1 + dy1 * dy1 + dx2 * dx2 + dy2 * dy2);
  double normalized_err = pos_err / (r1 + r2);

  double K = 0.5 * m1 *
                 (result.velocities[0].x * result.velocities[0].x +
                  result.velocities[0].y * result.velocities[0].y) +
             0.5 * m2 *
                 (result.velocities[1].x * result.velocities[1].x +
                  result.velocities[1].y * result.velocities[1].y);
  double U = 0.5 * (m1 * result.fields[0].phi + m2 * result.fields[1].phi);
  double E = K + U;

  return {normalized_err, E};
}

}

int main() {
  try {
    const double m1 = 3.0e24, m2 = 1.0e24;
    const double r0 = 1.0e7;
    const double eps = 5.0e4;
    const double v_rel = std::sqrt(gravitational_constant * (m1 + m2) * r0 * r0 /
                                   std::pow(r0 * r0 + eps * eps, 1.5));
    const double E0 = 0.5 * m1 * m2 / (m1 + m2) * v_rel * v_rel -
                      gravitational_constant * m1 * m2 / std::sqrt(r0 * r0 + eps * eps);
    const double T =
        2.0 * std::numbers::pi /
        std::sqrt(gravitational_constant * 4.0e24 / std::pow(1.0e7 * 1.0e7 + eps * eps, 1.5));
    const double dt1 = T / 128.0;
    const double dt2 = T / 256.0;

    auto result1 = run_orbit(128, dt1);
    auto result2 = run_orbit(256, dt2);

    auto [err1, E1] = compute_errors(result1, 128, dt1);
    auto [err2, E2] = compute_errors(result2, 256, dt2);

    double px = m1 * result1.velocities[0].x + m2 * result1.velocities[1].x;
    double py = m1 * result1.velocities[0].y + m2 * result1.velocities[1].y;
    double P = std::sqrt(px * px + py * py);
    double Lz = m1 * (result1.bodies[0].x * result1.velocities[0].y -
                      result1.bodies[0].y * result1.velocities[0].x) +
                m2 * (result1.bodies[1].x * result1.velocities[1].y -
                      result1.bodies[1].y * result1.velocities[1].x);
    double L0 = m1 * m2 / (m1 + m2) * r0 * v_rel;

    double rel_E_error = std::abs(E1 - E0) / std::abs(E0);
    double rel_P_error = P / ((m1 + m2) * v_rel);
    double rel_L_error = std::abs(Lz - L0) / ((m1 + m2) * r0 * v_rel);

    std::cout << "128 steps: pos_err/sep=" << err1 << ", E=" << E1 << "\n";
    std::cout << "256 steps: pos_err/sep=" << err2 << ", E=" << E2 << "\n";
    std::cout << "Relative energy error: " << rel_E_error << "\n";
    std::cout << "Relative momentum error: " << rel_P_error << "\n";
    std::cout << "Relative angular momentum error: " << rel_L_error << "\n";

    if (rel_E_error > 1e-4 || rel_P_error > 1e-12 || rel_L_error > 1e-12) {
      std::cerr << "Conservation test failed for 128 steps\n";
      return 1;
    }

    px = m1 * result2.velocities[0].x + m2 * result2.velocities[1].x;
    py = m1 * result2.velocities[0].y + m2 * result2.velocities[1].y;
    P = std::sqrt(px * px + py * py);
    Lz = m1 * (result2.bodies[0].x * result2.velocities[0].y -
               result2.bodies[0].y * result2.velocities[0].x) +
         m2 * (result2.bodies[1].x * result2.velocities[1].y -
               result2.bodies[1].y * result2.velocities[1].x);

    rel_E_error = std::abs(E2 - E0) / std::abs(E0);
    rel_P_error = P / ((m1 + m2) * v_rel);
    rel_L_error = std::abs(Lz - L0) / ((m1 + m2) * r0 * v_rel);

    std::cout << "Relative energy error (256 steps): " << rel_E_error << "\n";
    std::cout << "Relative momentum error (256 steps): " << rel_P_error << "\n";
    std::cout << "Relative angular momentum error (256 steps): " << rel_L_error << "\n";

    if (rel_E_error > 1e-4 || rel_P_error > 1e-12 || rel_L_error > 1e-12) {
      std::cerr << "Conservation test failed for 256 steps\n";
      return 1;
    }

    if (err2 > err1 * 0.3) {
      std::cerr << "Error ratio not as expected: " << err2 << " vs " << err1 << "\n";
      return 1;
    }

    auto part1 = run_orbit(128, dt2);

    auto cp = decode_checkpoint(part1.checkpoint_data);

    constexpr int N = 2;
    std::vector<GravityBody> bodies(N);
    std::vector<Velocity> vel(N);
    for (int i = 0; i < N; ++i) {
      bodies[i].x = cp.particles[i].x[0];
      bodies[i].y = cp.particles[i].x[1];
      bodies[i].z = cp.particles[i].x[2];
      bodies[i].mass = cp.particles[i].mass;
      bodies[i].h = cp.particles[i].h;
      vel[i].x = cp.particles[i].v[0];
      vel[i].y = cp.particles[i].v[1];
      vel[i].z = cp.particles[i].v[2];
    }

    GravityBody *d_bodies;
    Velocity *d_vel;
    GravityField *d_field;

    cudaError_t err = cudaMalloc(&d_bodies, N * sizeof(GravityBody));
    if (err != cudaSuccess)
      throw std::runtime_error("cudaMalloc bodies failed");
    err = cudaMalloc(&d_vel, N * sizeof(Velocity));
    if (err != cudaSuccess)
      throw std::runtime_error("cudaMalloc velocity failed");
    err = cudaMalloc(&d_field, N * sizeof(GravityField));
    if (err != cudaSuccess)
      throw std::runtime_error("cudaMalloc field failed");

    cudaMemcpy(d_bodies, bodies.data(), N * sizeof(GravityBody), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vel, vel.data(), N * sizeof(Velocity), cudaMemcpyHostToDevice);

    launch_gravity(d_bodies, d_field, N, nullptr);
    for (int i = 0; i < 128; ++i) {
      launch_kdk_step(d_bodies, d_vel, d_field, N, dt2, nullptr);
    }
    cudaStreamSynchronize(nullptr);

    OrbitResult split_result;
    split_result.bodies.resize(N);
    split_result.velocities.resize(N);
    split_result.fields.resize(N);
    cudaMemcpy(split_result.bodies.data(), d_bodies, N * sizeof(GravityBody),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(split_result.velocities.data(), d_vel, N * sizeof(Velocity), cudaMemcpyDeviceToHost);
    cudaMemcpy(split_result.fields.data(), d_field, N * sizeof(GravityField),
               cudaMemcpyDeviceToHost);

    cudaFree(d_bodies);
    cudaFree(d_vel);
    cudaFree(d_field);

    Checkpoint final_cp;
    final_cp.step = 256;
    final_cp.time = 256 * dt2;
    final_cp.dt = dt2;
    final_cp.particles.resize(N);
    for (int i = 0; i < N; ++i) {
      Particle &p = final_cp.particles[i];
      p.id = i;
      p.body = 0;
      p.material = 0;
      p.layer = 0;
      p.mass = split_result.bodies[i].mass;
      p.x = {split_result.bodies[i].x, split_result.bodies[i].y, split_result.bodies[i].z};
      p.v = {split_result.velocities[i].x, split_result.velocities[i].y,
             split_result.velocities[i].z};
      p.u = 0.0;
      p.rho = 1.0;
      p.h = split_result.bodies[i].h;
      p.stress = {0, 0, 0, 0, 0, 0};
      p.damage = 0.0;
      p.strength_state = 0;
      p.active = true;
    }
    auto split_data = encode(final_cp);

    if (split_data != result2.checkpoint_data) {
      std::cerr << "Checkpoint mismatch between continuous and split runs\n";
      return 1;
    }

    std::cout << "Checkpoint test passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Exception: " << e.what() << "\n";
    return 1;
  }
}
