#include "planetary/hydro_simulation.hpp"
#include "planetary/pair_graph.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace planetary::sph {

namespace {

void check_cuda(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

class StreamHandle {
public:
  StreamHandle() {
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
  }
  ~StreamHandle() {
    if (stream_)
      cudaStreamDestroy(stream_);
  }

  StreamHandle(const StreamHandle &) = delete;
  StreamHandle &operator=(const StreamHandle &) = delete;

  cudaStream_t get() const { return stream_; }

private:
  cudaStream_t stream_ = nullptr;
};

template <typename T> class DeviceBuffer {
public:
  DeviceBuffer() = default;

  ~DeviceBuffer() {
    if (ptr_)
      cudaFree(ptr_);
  }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  void allocate(std::size_t count) {
    if (ptr_)
      throw std::runtime_error("DeviceBuffer already allocated");
    if (count > 0) {
      check_cuda(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc");
    }
  }

  T *get() { return ptr_; }
  const T *get() const { return ptr_; }

  void swap(DeviceBuffer &other) noexcept { std::swap(ptr_, other.ptr_); }

private:
  T *ptr_ = nullptr;
};

}

class HydroSimulation::Impl {
public:
  Impl(std::span<const DensityInput> position, std::span<const HydroInput> input,
       std::span<const double> softening, HydroSimulationOptions options, double initial_time,
       std::uint64_t initial_step)
      : options_(options), time_(initial_time), step_(initial_step) {

    if (position.size() != input.size()) {
      throw std::invalid_argument("position and input spans must have equal size");
    }

    if (position.empty() || position.size() > (1u << 20)) {
      throw std::invalid_argument("particle count must be in (0, 1<<20]");
    }

    if (!std::isfinite(initial_time) || initial_time < 0.0) {
      throw std::invalid_argument("initial_time must be finite and non-negative");
    }

    if (!softening.empty() && softening.size() != position.size()) {
      throw std::invalid_argument("softening must be empty or match particle count");
    }

    n_ = static_cast<int>(position.size());
    if (options_.gravity_tree) {
      if (softening.empty()) {
        throw std::invalid_argument("gravity_tree requires positive softening");
      }
      gravity_tree_ = std::make_unique<GravityTree>(n_);
    }

    if (options.pair_omega != 0.) {
      if (initial_step && options.pair_reference.empty())
        throw std::invalid_argument("restart needs original pair reference");
      auto ref = options.pair_reference.empty() ? position : options.pair_reference;
      if (ref.size() != position.size())
        throw std::invalid_argument("wrong pair reference size");
      for (int i = 0; i < n_; ++i)
        if (ref[i].mass != position[i].mass)
          throw std::invalid_argument("pair reference mass mismatch");
      auto graph = make_pair_graph(ref, options.body_split, options.pair_omega);
      peaks_.allocate(3);
      check_cuda(cudaMemset(peaks_.get(), 0, 3 * sizeof(double)), "pair diagnostics");
      offsets_.allocate(graph.offsets.size());
      links_.allocate(graph.edges.size());
      check_cuda(cudaMemcpy(offsets_.get(), graph.offsets.data(),
                            graph.offsets.size() * sizeof(int), cudaMemcpyHostToDevice),
                 "offsets");
      if (!graph.edges.empty())
        check_cuda(cudaMemcpy(links_.get(), graph.edges.data(),
                              graph.edges.size() * sizeof(PairLink), cudaMemcpyHostToDevice),
                   "links");
      options_.pair_reference = {};

      options_.timestep.maximum_dt =
          std::min(options_.timestep.maximum_dt, 0.65 / options.pair_omega);
    }
    pos_accepted_.allocate(n_);
    pos_candidate_.allocate(n_);
    input_accepted_.allocate(n_);
    input_candidate_.allocate(n_);
    density_.allocate(n_);
    if (options_.density.relative_tolerance <= 1e-8 && n_ >= 1024 && n_ <= 32768) {
      support_.allocate(1 + n_ * support_stride);
      options_.density.support = support_.get();
      origin_.allocate(n_);
      refresh_.allocate(1);
      check_cuda(cudaMemsetAsync(origin_.get(), 0, n_ * sizeof(DensityInput), stream_.get()),
                 "init support");
      options_.density.support_origin = origin_.get();
      options_.density.refresh = refresh_.get();
    }
    primitive_.allocate(n_);
    flags_.allocate(n_);
    status_.allocate(1);
    rates_.allocate(n_);
    rates_saved_.allocate(n_);
    if (!softening.empty()) {
      grav_bodies_.allocate(n_);
      grav_fields_.allocate(n_);
      grav_smoothing_.allocate(n_);
    }
    timestep_scratch_.allocate((n_ + timestep_block_size - 1) / timestep_block_size);
    timestep_result_.allocate(1);

    check_cuda(cudaMemcpyAsync(pos_accepted_.get(), position.data(), n_ * sizeof(DensityInput),
                               cudaMemcpyHostToDevice, stream_.get()),
               "cudaMemcpyAsync pos_accepted");
    check_cuda(cudaMemcpyAsync(input_accepted_.get(), input.data(), n_ * sizeof(HydroInput),
                               cudaMemcpyHostToDevice, stream_.get()),
               "cudaMemcpyAsync input_accepted");
    if (!softening.empty()) {
      check_cuda(cudaMemcpyAsync(grav_smoothing_.get(), softening.data(), n_ * sizeof(double),
                                 cudaMemcpyHostToDevice, stream_.get()),
                 "cudaMemcpyAsync grav_smoothing");
    }
    check_cuda(cudaStreamSynchronize(stream_.get()), "cudaStreamSynchronize");
  }

  HydroSimulation::PairPeaks pair_peaks() const {
    double data[3]{};
    if (peaks_.get())
      check_cuda(cudaMemcpy(data, peaks_.get(), sizeof(data), cudaMemcpyDeviceToHost),
                 "pair peaks");
    return {data[0], data[1], data[2]};
  }
  StepOutcome advance() {
    HydroStepBuffers buffers = {
        pos_candidate_.get(),
        input_candidate_.get(),
        density_.get(),
        {primitive_.get(), flags_.get(), offsets_.get(), links_.get(), peaks_.get()},
        rates_.get(),
        status_.get(),
        {grav_bodies_.get(), grav_fields_.get(), grav_smoothing_.get(), gravity_tree_.get(),
         options_.gravity_tree.value_or(GravityTreeOptions{})},
        rates_saved_.get()};

    auto start = buffers;
    if (accepted_gravity_)
      start.gravity = {};
    accepted_gravity_ = false;
    launch_prepare_hydro_step(pos_accepted_.get(), input_accepted_.get(), start, n_,
                              options_.density, options_.alpha, options_.beta, stream_.get());

    launch_timestep(input_accepted_.get(), primitive_.get(), rates_.get(), grav_fields_.get(), n_,
                    options_.alpha, options_.beta, options_.timestep, timestep_scratch_.get(),
                    (n_ + timestep_block_size - 1) / timestep_block_size, timestep_result_.get(),
                    stream_.get());

    TimestepResult result;
    check_cuda(cudaMemcpyAsync(&result, timestep_result_.get(), sizeof(TimestepResult),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "copy timestep result");

    std::uint32_t status;
    check_cuda(cudaMemcpyAsync(&status, status_.get(), sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "copy status");
    check_cuda(cudaStreamSynchronize(stream_.get()), "sync");

    if (!(result.dt > 0.0) || !std::isfinite(result.dt) || (result.flags & ~(4u | 16u)) ||
        result.limit == TimestepLimit::invalid || (status & ~4u)) {
      return {false, result, status, step_, time_};
    }

    double next_time = time_ + result.dt;
    if (!std::isfinite(next_time) || next_time <= time_ ||
        step_ == std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("advance: timestep overflow");
    }

    const std::uint32_t max_retries =
        options_.maximum_step_retries > 16u ? 16u : options_.maximum_step_retries;

    std::uint32_t retries = 0;
    std::uint32_t rejected_flags = 0;

    auto restore_initial_rates = [&]() {
      launch_prepare_hydro_step(pos_accepted_.get(), input_accepted_.get(), buffers, n_,
                                options_.density, options_.alpha, options_.beta, stream_.get());
    };
    auto launch_candidate = [&]() {
      launch_hydro_kdk_prepared(pos_accepted_.get(), input_accepted_.get(), buffers, n_,
                                options_.density, options_.alpha, options_.beta, result.dt,
                                stream_.get());

      check_cuda(cudaMemcpyAsync(&status, status_.get(), sizeof(std::uint32_t),
                                 cudaMemcpyDeviceToHost, stream_.get()),
                 "copy status 2");
      check_cuda(cudaStreamSynchronize(stream_.get()), "sync 2");
    };
    launch_candidate();
    while ((status & ~4u) != 0) {
      rejected_flags |= status;
      double half = result.dt / 2.0;
      if (retries >= max_retries || half < options_.timestep.minimum_dt ||
          !(time_ + half > time_)) {
        return StepOutcome{false, result, status, step_, time_, retries, rejected_flags};
      }
      ++retries;
      result.dt = half;
      next_time = time_ + result.dt;
      restore_initial_rates();
      launch_candidate();
    }

    pos_accepted_.swap(pos_candidate_);
    accepted_gravity_ = grav_fields_.get() && !gravity_tree_;
    input_accepted_.swap(input_candidate_);

    ++step_;
    time_ = next_time;

    return {true, result, status, step_, time_, retries, rejected_flags};
  }

  HydroSnapshot snapshot() const {
    HydroSnapshot snap;
    snap.position.resize(n_);
    snap.input.resize(n_);
    snap.step = step_;
    snap.time = time_;

    check_cuda(cudaMemcpyAsync(snap.position.data(), pos_accepted_.get(), n_ * sizeof(DensityInput),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "cudaMemcpyAsync snapshot position");
    check_cuda(cudaMemcpyAsync(snap.input.data(), input_accepted_.get(), n_ * sizeof(HydroInput),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "cudaMemcpyAsync snapshot input");
    check_cuda(cudaStreamSynchronize(stream_.get()), "cudaStreamSynchronize snapshot");

    return snap;
  }

  std::vector<CandidateDiagnostic> candidate_diagnostic() const {
    std::vector<DensityInput> pos(n_);
    std::vector<HydroInput> in(n_);
    std::vector<DensityResult> den(n_);
    std::vector<std::uint32_t> fl(n_);
    check_cuda(cudaMemcpyAsync(pos.data(), pos_candidate_.get(), n_ * sizeof(DensityInput),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "diag pos");
    check_cuda(cudaMemcpyAsync(in.data(), input_candidate_.get(), n_ * sizeof(HydroInput),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "diag input");
    check_cuda(cudaMemcpyAsync(den.data(), density_.get(), n_ * sizeof(DensityResult),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "diag density");
    check_cuda(cudaMemcpyAsync(fl.data(), flags_.get(), n_ * sizeof(std::uint32_t),
                               cudaMemcpyDeviceToHost, stream_.get()),
               "diag flags");
    check_cuda(cudaStreamSynchronize(stream_.get()), "diag sync");
    std::vector<CandidateDiagnostic> out(n_);
    for (int i = 0; i < n_; ++i)
      out[i] = CandidateDiagnostic{pos[i], in[i], den[i], fl[i]};
    return out;
  }

  bool damp_relaxation_velocity(RelaxationOptions options) {
    if (relaxation_measurement_.get() == nullptr) {
      relaxation_measurement_.allocate(n_);
    }

    launch_relaxation_damping(pos_accepted_.get(), input_accepted_.get(), input_candidate_.get(),
                              relaxation_measurement_.get(), status_.get(), n_, options,
                              stream_.get());

    uint32_t status;
    check_cuda(cudaMemcpyAsync(&status, status_.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                               stream_.get()),
               "copy relaxation status");
    check_cuda(cudaStreamSynchronize(stream_.get()), "sync relaxation");

    if (status != 0) {
      return false;
    }

    input_accepted_.swap(input_candidate_);
    return true;
  }

private:
  int n_;
  double time_;
  std::uint64_t step_;
  bool accepted_gravity_ = false;
  HydroSimulationOptions options_;
  StreamHandle stream_;

  DeviceBuffer<DensityInput> pos_accepted_, pos_candidate_;
  DeviceBuffer<HydroInput> input_accepted_, input_candidate_;
  DeviceBuffer<unsigned long long> peaks_;
  DeviceBuffer<int> offsets_;
  DeviceBuffer<PairLink> links_;
  DeviceBuffer<int> support_, refresh_;
  DeviceBuffer<DensityInput> origin_;
  DeviceBuffer<DensityResult> density_;
  DeviceBuffer<HydroParticle> primitive_;
  DeviceBuffer<uint32_t> flags_, status_;
  DeviceBuffer<HydroRate> rates_, rates_saved_;
  DeviceBuffer<RelaxationMeasurement> relaxation_measurement_;
  std::unique_ptr<GravityTree> gravity_tree_;
  DeviceBuffer<GravityBody> grav_bodies_;
  DeviceBuffer<GravityField> grav_fields_;
  DeviceBuffer<double> grav_smoothing_;
  DeviceBuffer<TimestepResult> timestep_scratch_, timestep_result_;
};

HydroSimulation::HydroSimulation(std::span<const DensityInput> position,
                                 std::span<const HydroInput> input,
                                 std::span<const double> softening, HydroSimulationOptions options,
                                 double initial_time, std::uint64_t initial_step)
    : p_(std::make_unique<Impl>(position, input, softening, options, initial_time, initial_step)) {}

HydroSimulation::~HydroSimulation() = default;
HydroSimulation::PairPeaks HydroSimulation::pair_peaks() const { return p_->pair_peaks(); }

StepOutcome HydroSimulation::advance() { return p_->advance(); }

bool HydroSimulation::damp_relaxation_velocity(RelaxationOptions options) {
  return p_->damp_relaxation_velocity(options);
}

HydroSnapshot HydroSimulation::snapshot() const { return p_->snapshot(); }

std::vector<CandidateDiagnostic> HydroSimulation::candidate_diagnostic() const {
  return p_->candidate_diagnostic();
}

}
