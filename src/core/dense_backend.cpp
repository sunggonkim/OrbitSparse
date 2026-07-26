#include "sparseq/dense_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace sparseq {

namespace {

constexpr std::uint32_t kMaximumSupportedQubits = 62;
constexpr std::string_view kBackendName = "cpu_reference";

template <typename Complex>
std::size_t CheckedAmplitudeCount(std::uint32_t num_qubits) {
  if (num_qubits > kMaximumSupportedQubits) {
    throw std::invalid_argument(
        "DenseBackend requires num_qubits to be less than 63");
  }

  const std::uint64_t count64 = std::uint64_t{1} << num_qubits;
  if (count64 > std::numeric_limits<std::size_t>::max()) {
    throw std::length_error("dense state amplitude count overflows size_t");
  }

  const std::size_t count = static_cast<std::size_t>(count64);
  const std::vector<Complex> empty_state;
  if (count > empty_state.max_size() ||
      count > std::numeric_limits<std::size_t>::max() / sizeof(Complex) ||
      count64 > std::numeric_limits<std::uint64_t>::max() / sizeof(Complex)) {
    throw std::length_error("dense state byte size is not representable");
  }
  return count;
}

template <typename Complex>
std::uint64_t StateBytes(const std::vector<Complex>& state) noexcept {
  return static_cast<std::uint64_t>(state.size()) * sizeof(Complex);
}

template <typename Complex>
std::uint64_t CountExactNonzero(const std::vector<Complex>& state) noexcept {
  std::uint64_t count = 0;
  for (const Complex& amplitude : state) {
    if (amplitude.real() != 0 || amplitude.imag() != 0) {
      ++count;
    }
  }
  return count;
}

template <typename Complex>
void ApplyDenseMatrix(std::vector<Complex>& state, const Gate& gate) {
  using Scalar = typename Complex::value_type;

  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  std::uint64_t target_mask = 0;
  std::array<std::uint64_t, 4> offsets{};
  for (std::size_t basis = 0; basis < dimension; ++basis) {
    std::uint64_t offset = 0;
    for (std::size_t target_index = 0;
         target_index < gate.targets.size(); ++target_index) {
      const std::uint64_t target_bit =
          std::uint64_t{1} << gate.targets[target_index];
      target_mask |= target_bit;
      if ((basis & (std::size_t{1} << target_index)) != 0U) {
        offset |= target_bit;
      }
    }
    offsets[basis] = offset;
  }

  std::uint64_t control_mask = 0;
  std::uint64_t control_values = 0;
  for (const Control& control : gate.controls) {
    const std::uint64_t bit = std::uint64_t{1} << control.qubit;
    control_mask |= bit;
    if (control.value) {
      control_values |= bit;
    }
  }

  std::array<Complex, 16> matrix{};
  for (std::size_t index = 0; index < gate.matrix.size(); ++index) {
    matrix[index] = Complex{
        static_cast<Scalar>(gate.matrix[index].real()),
        static_cast<Scalar>(gate.matrix[index].imag())};
  }

  std::array<Complex, 4> input{};
  std::array<Complex, 4> output{};
  const std::uint64_t state_size = static_cast<std::uint64_t>(state.size());
  for (std::uint64_t base = 0; base < state_size; ++base) {
    if ((base & target_mask) != 0U ||
        (base & control_mask) != control_values) {
      continue;
    }

    for (std::size_t column = 0; column < dimension; ++column) {
      input[column] = state[static_cast<std::size_t>(base | offsets[column])];
    }
    for (std::size_t row = 0; row < dimension; ++row) {
      Complex sum{};
      for (std::size_t column = 0; column < dimension; ++column) {
        sum += matrix[row * dimension + column] * input[column];
      }
      output[row] = sum;
    }
    for (std::size_t row = 0; row < dimension; ++row) {
      state[static_cast<std::size_t>(base | offsets[row])] = output[row];
    }
  }
}

template <typename Complex>
std::vector<std::complex<double>> ExportDenseState(
    const std::vector<Complex>& state) {
  std::vector<std::complex<double>> result;
  result.reserve(state.size());
  for (const Complex& amplitude : state) {
    result.emplace_back(static_cast<double>(amplitude.real()),
                        static_cast<double>(amplitude.imag()));
  }
  return result;
}

template <typename Complex>
std::vector<std::uint64_t> SampleDenseState(const std::vector<Complex>& state,
                                            std::size_t count,
                                            std::uint64_t seed) {
  if (count == 0U) {
    return {};
  }

  const std::vector<std::uint64_t> empty_samples;
  if (count > empty_samples.max_size()) {
    throw std::length_error("sample count exceeds vector capacity");
  }

  double maximum_component = 0.0;
  for (const Complex& amplitude : state) {
    const double real = static_cast<double>(amplitude.real());
    const double imag = static_cast<double>(amplitude.imag());
    if (!std::isfinite(real) || !std::isfinite(imag)) {
      throw std::domain_error("cannot sample a state containing NaN or Inf");
    }
    maximum_component =
        std::max({maximum_component, std::abs(real), std::abs(imag)});
  }
  if (maximum_component == 0.0) {
    throw std::domain_error("cannot sample a zero-norm state");
  }

  std::vector<double> cumulative(state.size());
  double total_weight = 0.0;
  double compensation = 0.0;
  for (std::size_t index = 0; index < state.size(); ++index) {
    const double scaled_real =
        static_cast<double>(state[index].real()) / maximum_component;
    const double scaled_imag =
        static_cast<double>(state[index].imag()) / maximum_component;
    const double weight =
        scaled_real * scaled_real + scaled_imag * scaled_imag;
    const double corrected = weight - compensation;
    const double next_total = total_weight + corrected;
    compensation = (next_total - total_weight) - corrected;
    total_weight = next_total;
    cumulative[index] = total_weight;
  }
  if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
    throw std::domain_error("state norm is not sampleable");
  }

  std::vector<std::uint64_t> samples(count);
  std::mt19937_64 generator(seed);
  for (std::uint64_t& sample : samples) {
    const double unit = std::generate_canonical<double, 64>(generator);
    const double draw = unit * total_weight;
    auto selected = std::upper_bound(cumulative.begin(), cumulative.end(), draw);
    if (selected == cumulative.end()) {
      selected = std::prev(cumulative.end());
    }
    sample = static_cast<std::uint64_t>(
        std::distance(cumulative.begin(), selected));
  }
  return samples;
}

[[noreturn]] void ThrowAllocationFailure(std::string_view operation) {
  throw std::runtime_error(std::string("DenseBackend ") +
                           std::string(operation) + " allocation failed");
}

}  // namespace

DenseBackend::DenseBackend(BackendConfig config)
    : config_(config), state_(State32{}) {
  switch (config_.precision) {
    case Precision::kFp32:
      state_.emplace<State32>();
      break;
    case Precision::kFp64:
      state_.emplace<State64>();
      break;
    default:
      throw std::invalid_argument("DenseBackend received an invalid precision");
  }
  stats_.backend_name = kBackendName;
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kNotApplicable;
  stats_.gate_traces.reserve(config_.gate_trace_reserve);
}

DenseBackend::DenseBackend(DenseBackend&& other) noexcept
    : config_(other.config_),
      state_(std::move(other.state_)),
      num_qubits_(other.num_qubits_),
      initialized_(other.initialized_),
      stats_(std::move(other.stats_)) {
  other.num_qubits_ = 0U;
  other.initialized_ = false;
}

DenseBackend& DenseBackend::operator=(DenseBackend&& other) noexcept {
  if (this != &other) {
    config_ = other.config_;
    state_ = std::move(other.state_);
    num_qubits_ = other.num_qubits_;
    initialized_ = other.initialized_;
    stats_ = std::move(other.stats_);
    other.num_qubits_ = 0U;
    other.initialized_ = false;
  }
  return *this;
}

std::string_view DenseBackend::name() const noexcept { return kBackendName; }

Precision DenseBackend::precision() const noexcept { return config_.precision; }

std::uint32_t DenseBackend::num_qubits() const noexcept {
  return initialized_ ? num_qubits_ : 0U;
}

void DenseBackend::Initialize(std::uint32_t num_qubits) {
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }
  try {
    switch (config_.precision) {
      case Precision::kFp32: {
        const std::size_t count =
            CheckedAmplitudeCount<std::complex<float>>(num_qubits);
        State32 next_state(count, std::complex<float>{});
        next_state.front() = std::complex<float>{1.0F, 0.0F};
        state_ = std::move(next_state);
        break;
      }
      case Precision::kFp64: {
        const std::size_t count =
            CheckedAmplitudeCount<std::complex<double>>(num_qubits);
        State64 next_state(count, std::complex<double>{});
        next_state.front() = std::complex<double>{1.0, 0.0};
        state_ = std::move(next_state);
        break;
      }
      default:
        throw std::invalid_argument("DenseBackend has an invalid precision");
    }
  } catch (const std::bad_alloc&) {
    ThrowAllocationFailure("state");
  }

  num_qubits_ = num_qubits;
  initialized_ = true;
  ResetStats();
}

void DenseBackend::ImportState(
    std::span<const std::complex<double>> state) {
  RequireInitialized();
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }
  if (state.size() != static_cast<std::size_t>(StateSize())) {
    throw std::invalid_argument(
        "imported state size must equal 2^num_qubits amplitudes");
  }

  std::visit(
      [&state](auto& destination) {
        using Complex = typename std::decay_t<decltype(destination)>::value_type;
        using Scalar = typename Complex::value_type;
        for (std::size_t index = 0; index < destination.size(); ++index) {
          destination[index] =
              Complex{static_cast<Scalar>(state[index].real()),
                      static_cast<Scalar>(state[index].imag())};
        }
      },
      state_);
  ResetStats();
}

void DenseBackend::ApplyGate(const Gate& gate) {
  RequireInitialized();
  gate.Validate(num_qubits_);
  if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("DenseBackend gate counter overflow");
  }

  GateTrace trace;
  trace.gate_index = stats_.gate_traces.size();
  trace.gate_name = gate.name;
  const std::size_t fixed_bits = gate.targets.size() + gate.controls.size();
  trace.candidate_orbits = StateSize() >> gate.targets.size();
  trace.eligible_orbits = StateSize() >> fixed_bits;
  trace.skipped_zero_orbits = 0;
  const std::uint32_t effective_block_bits =
      std::min(config_.block_bits, num_qubits_);
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (num_qubits_ - effective_block_bits);
  // Dense storage materializes every logical block. Keep this representation
  // density consistent with the CUDA dense backend and sparseq-run's global
  // active/zero block-ratio trace.
  trace.input_active_blocks = logical_blocks;
  trace.active_blocks = logical_blocks;
  trace.allocated_bytes = AllocatedBytes();
  PrepareGateTraceAppend(stats_);

  const auto begin = std::chrono::steady_clock::now();
  std::visit(
      [&gate](auto& state) { ApplyDenseMatrix(state, gate); }, state_);
  const auto end = std::chrono::steady_clock::now();

  if (config_.trace_nonzero_amplitudes) {
    trace.nonzero_amplitudes = std::visit(
        [](const auto& state) { return CountExactNonzero(state); }, state_);
  }
  trace.elapsed_ns =
      std::chrono::duration<double, std::nano>(end - begin).count();
  stats_.total_elapsed_ns += trace.elapsed_ns;
  ++stats_.gates_applied;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, trace.allocated_bytes);
  stats_.gate_traces.push_back(std::move(trace));
}

std::complex<double> DenseBackend::Amplitude(std::uint64_t index) const {
  RequireInitialized();
  if (index >= StateSize()) {
    throw std::out_of_range("amplitude index is outside the state vector");
  }
  return std::visit(
      [index](const auto& state) {
        const auto& amplitude = state[static_cast<std::size_t>(index)];
        return std::complex<double>{static_cast<double>(amplitude.real()),
                                    static_cast<double>(amplitude.imag())};
      },
      state_);
}

std::vector<std::complex<double>> DenseBackend::ExportState() const {
  RequireInitialized();
  if (StateSize() > config_.max_export_amplitudes) {
    throw std::length_error(
        "state exceeds BackendConfig::max_export_amplitudes");
  }
  try {
    return std::visit(
        [](const auto& state) { return ExportDenseState(state); }, state_);
  } catch (const std::bad_alloc&) {
    ThrowAllocationFailure("export");
  }
}

std::vector<std::uint64_t> DenseBackend::Sample(std::size_t count,
                                                std::uint64_t seed) const {
  RequireInitialized();
  try {
    return std::visit(
        [count, seed](const auto& state) {
          return SampleDenseState(state, count, seed);
        },
        state_);
  } catch (const std::bad_alloc&) {
    ThrowAllocationFailure("sampling");
  }
}

const BackendStats& DenseBackend::stats() const noexcept { return stats_; }

void DenseBackend::RequireInitialized() const {
  if (!initialized_) {
    throw std::logic_error("DenseBackend must be initialized first");
  }
}

void DenseBackend::ResetStats() {
  stats_.backend_name = kBackendName;
  stats_.gates_applied = 0U;
  stats_.representation_conversions = 0U;
  stats_.peak_allocated_bytes = AllocatedBytes();
  stats_.finalization_actions = 0U;
  stats_.finalization_metadata_bytes_read = 0U;
  stats_.finalization_metadata_bytes_written = 0U;
  stats_.total_elapsed_ns = 0.0;
  stats_.finalization_elapsed_ns = 0.0;
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kNotApplicable;
  stats_.structural_zero_decisions = 0U;
  stats_.structural_false_zero_events = 0U;
  stats_.gate_traces.clear();
}

std::uint64_t DenseBackend::StateSize() const noexcept {
  return std::visit(
      [](const auto& state) {
        return static_cast<std::uint64_t>(state.size());
      },
      state_);
}

std::uint64_t DenseBackend::AllocatedBytes() const noexcept {
  return std::visit(
      [](const auto& state) { return StateBytes(state); }, state_);
}

}  // namespace sparseq
