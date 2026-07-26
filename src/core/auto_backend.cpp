#include "sparseq/auto_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_VERSION
#define SPARSEQ_VERSION "unknown"
#endif

namespace sparseq {
namespace {

[[nodiscard]] std::uint64_t SaturatingAdd(std::uint64_t left,
                                          std::uint64_t right) noexcept {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left + right;
}

void ValidateOptionalString(const std::optional<std::string>& expected,
                            std::string_view actual,
                            std::string_view field_name) {
  if (!expected.has_value() || expected->empty()) {
    return;
  }
  if (*expected != actual) {
    throw std::invalid_argument("CPU auto calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
  }
}

void ValidateOptionalPolicy(const std::optional<bool>& expected, bool actual,
                            std::string_view field_name) {
  if (expected.has_value() && *expected != actual) {
    throw std::invalid_argument("CPU auto calibration " +
                                std::string(field_name) +
                                " does not match the backend policy");
  }
}

void ValidateOptionalPolicy(const std::optional<std::size_t>& expected,
                            std::size_t actual,
                            std::string_view field_name) {
  if (expected.has_value() && *expected != actual) {
    throw std::invalid_argument("CPU auto calibration " +
                                std::string(field_name) +
                                " does not match the backend policy");
  }
}

[[nodiscard]] std::string RuntimeHostname() {
  std::array<char, 256U> hostname{};
  if (gethostname(hostname.data(), hostname.size()) != 0) {
    return "unknown";
  }
  hostname.back() = '\0';
  return hostname.data();
}

[[nodiscard]] std::string RuntimePowerProfile() {
  const char* const configured = std::getenv("SPARSEQ_POWER_PROFILE");
  return configured == nullptr ? "unknown" : std::string(configured);
}

[[nodiscard]] std::string_view RuntimeBuildType() noexcept {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

[[nodiscard]] std::string RuntimeBuildFlags() {
#ifdef NDEBUG
  constexpr std::string_view flags =
      "NDEBUG;CXX20;-O3;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror";
#else
  constexpr std::string_view flags =
      "assertions;CXX20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror";
#endif
  return std::string(flags) + ";fingerprint=" +
         SPARSEQ_CORE_BUILD_FINGERPRINT;
}

}  // namespace

AutoBackend::AutoBackend(BackendConfig config,
                         AutoCalibrationModel calibration)
    : config_(std::move(config)), calibration_(std::move(calibration)) {
  ValidateCalibration();
  stats_.backend_name = "auto";
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.gate_traces.reserve(config_.gate_trace_reserve);
}

AutoBackend::~AutoBackend() = default;
AutoBackend::AutoBackend(AutoBackend&& other) noexcept
    : config_(other.config_),
      calibration_(std::move(other.calibration_)),
      num_qubits_(other.num_qubits_),
      consecutive_dense_wins_(other.consecutive_dense_wins_),
      initialized_(other.initialized_),
      conversion_disabled_(other.conversion_disabled_),
      conversion_disable_events_(other.conversion_disable_events_),
      stats_(std::move(other.stats_)),
      sparse_(std::move(other.sparse_)),
      dense_(std::move(other.dense_)) {
  other.num_qubits_ = 0U;
  other.consecutive_dense_wins_ = 0U;
  other.initialized_ = false;
  other.conversion_disabled_ = false;
  other.conversion_disable_events_ = 0U;
}

AutoBackend& AutoBackend::operator=(AutoBackend&& other) noexcept {
  if (this != &other) {
    config_ = other.config_;
    calibration_ = std::move(other.calibration_);
    num_qubits_ = other.num_qubits_;
    consecutive_dense_wins_ = other.consecutive_dense_wins_;
    initialized_ = other.initialized_;
    conversion_disabled_ = other.conversion_disabled_;
    conversion_disable_events_ = other.conversion_disable_events_;
    stats_ = std::move(other.stats_);
    sparse_ = std::move(other.sparse_);
    dense_ = std::move(other.dense_);
    other.num_qubits_ = 0U;
    other.consecutive_dense_wins_ = 0U;
    other.initialized_ = false;
    other.conversion_disabled_ = false;
    other.conversion_disable_events_ = 0U;
  }
  return *this;
}

std::string_view AutoBackend::name() const noexcept { return "auto"; }

Precision AutoBackend::precision() const noexcept { return config_.precision; }

std::uint32_t AutoBackend::num_qubits() const noexcept { return num_qubits_; }

void AutoBackend::Initialize(std::uint32_t num_qubits) {
  ValidateDomainForInitialization(num_qubits);
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }
  auto sparse = std::make_unique<BlockSparseBackend>(config_);
  sparse->Initialize(num_qubits);

  sparse_ = std::move(sparse);
  dense_.reset();
  num_qubits_ = num_qubits;
  consecutive_dense_wins_ = 0;
  conversion_disabled_ = false;
  conversion_disable_events_ = 0U;
  stats_.backend_name = "auto";
  stats_.gates_applied = 0U;
  stats_.representation_conversions = 0U;
  stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
  stats_.finalization_actions = 0U;
  stats_.finalization_metadata_bytes_read = 0U;
  stats_.finalization_metadata_bytes_written = 0U;
  stats_.total_elapsed_ns = 0.0;
  stats_.finalization_elapsed_ns = 0.0;
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.structural_zero_decisions = 0U;
  stats_.structural_false_zero_events = 0U;
  stats_.gate_traces.clear();
  initialized_ = true;
}

void AutoBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ImportState");
  }
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }
  auto sparse = std::make_unique<BlockSparseBackend>(config_);
  sparse->Initialize(num_qubits_);
  sparse->ImportState(state);

  sparse_ = std::move(sparse);
  dense_.reset();
  consecutive_dense_wins_ = 0;
  conversion_disabled_ = false;
  conversion_disable_events_ = 0U;
  stats_.backend_name = "auto";
  stats_.gates_applied = 0U;
  stats_.representation_conversions = 0U;
  stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
  stats_.finalization_actions = 0U;
  stats_.finalization_metadata_bytes_read = 0U;
  stats_.finalization_metadata_bytes_written = 0U;
  stats_.total_elapsed_ns = 0.0;
  stats_.finalization_elapsed_ns = 0.0;
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.structural_zero_decisions = 0U;
  stats_.structural_false_zero_events = 0U;
  stats_.gate_traces.clear();
}

void AutoBackend::ApplyGate(const Gate& gate) {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ApplyGate");
  }
  if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("auto backend gate counter overflow");
  }
  const std::uint64_t structural_counter_capacity =
      sparse_ == nullptr ? 0U : sparse_->logical_block_count();
  if (stats_.structural_zero_decisions >
          std::numeric_limits<std::uint64_t>::max() -
              structural_counter_capacity ||
      stats_.structural_false_zero_events >
          std::numeric_limits<std::uint64_t>::max() -
              structural_counter_capacity) {
    throw std::overflow_error("auto structural-zero counter overflow");
  }
  PrepareGateTraceAppend(stats_);

  if (dense_ != nullptr) {
    dense_->ApplyGate(gate);
    RecordLatestGate(dense_->stats());
    return;
  }

  sparse_->ApplyGate(gate);
  RecordLatestGate(sparse_->stats());

  if (!GateMatchesCalibrationDomain(gate)) {
    consecutive_dense_wins_ = 0U;
    return;
  }
  if (conversion_disabled_) {
    return;
  }

  const auto active_blocks =
      static_cast<double>(sparse_->active_block_count());
  const auto logical_blocks =
      static_cast<double>(sparse_->logical_block_count());
  const double active_ratio =
      logical_blocks == 0.0 ? 0.0 : active_blocks / logical_blocks;
  const CalibrationPoint prediction = Predict(active_ratio);
  if (prediction.sparse_gate_ns >= prediction.dense_gate_ns) {
    if (consecutive_dense_wins_ < 3U) {
      ++consecutive_dense_wins_;
    }
  } else {
    consecutive_dense_wins_ = 0;
  }

  if (consecutive_dense_wins_ >= 3U) {
    try {
      ConvertToDense();
    } catch (const std::exception&) {
      // The sparse gate has already committed, while ConvertToDense retains
      // sparse_ until the replacement is complete. Treat conversion failure
      // as a policy miss so callers never retry and apply the gate twice.
      conversion_disabled_ = true;
      conversion_disable_events_ = 1U;
      consecutive_dense_wins_ = 0U;
    }
  }
}

std::complex<double> AutoBackend::Amplitude(std::uint64_t index) const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before Amplitude");
  }
  return active_backend().Amplitude(index);
}

std::vector<std::complex<double>> AutoBackend::ExportState() const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ExportState");
  }
  return active_backend().ExportState();
}

std::vector<std::uint64_t> AutoBackend::Sample(std::size_t count,
                                               std::uint64_t seed) const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before Sample");
  }
  return active_backend().Sample(count, seed);
}

const BackendStats& AutoBackend::stats() const noexcept { return stats_; }

bool AutoBackend::using_dense_backend() const noexcept {
  return dense_ != nullptr;
}

bool AutoBackend::conversion_disabled() const noexcept {
  return conversion_disabled_;
}

std::string_view AutoBackend::conversion_disabled_reason() const noexcept {
  return conversion_disabled_
             ? std::string_view{"conversion attempt failed; sparse state retained"}
             : std::string_view{};
}

std::uint64_t AutoBackend::conversion_disable_events() const noexcept {
  return conversion_disable_events_;
}

Backend& AutoBackend::active_backend() {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error("auto backend has no active representation");
}

const Backend& AutoBackend::active_backend() const {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error("auto backend has no active representation");
}

void AutoBackend::ValidateCalibration() const {
  if (calibration_.points.empty()) {
    throw std::invalid_argument("auto backend requires calibration points");
  }

  double previous_ratio = -1.0;
  for (const CalibrationPoint& point : calibration_.points) {
    if (!std::isfinite(point.active_block_ratio) ||
        point.active_block_ratio < 0.0 || point.active_block_ratio > 1.0) {
      throw std::invalid_argument(
          "calibration active-block ratios must be finite values in [0, 1]");
    }
    if (point.active_block_ratio <= previous_ratio) {
      throw std::invalid_argument(
          "calibration active-block ratios must be strictly increasing");
    }
    if (!std::isfinite(point.sparse_gate_ns) ||
        !std::isfinite(point.dense_gate_ns) || point.sparse_gate_ns < 0.0 ||
        point.dense_gate_ns < 0.0) {
      throw std::invalid_argument(
          "calibration latencies must be finite and non-negative");
    }
    previous_ratio = point.active_block_ratio;
  }
}

void AutoBackend::ValidateDomainForInitialization(
    std::uint32_t num_qubits) const {
  if (!calibration_.domain.has_value()) {
    return;
  }

  const AutoCalibrationDomain& domain = *calibration_.domain;
  const std::uint32_t effective_block_bits =
      std::min(config_.block_bits, num_qubits);
  if (domain.precision != config_.precision) {
    throw std::invalid_argument(
        "auto calibration precision does not match backend precision");
  }
  if (domain.num_qubits != num_qubits) {
    throw std::invalid_argument(
        "auto calibration qubit count does not match the state");
  }
  if (domain.block_bits != effective_block_bits) {
    throw std::invalid_argument(
        "auto calibration block_bits does not match the effective block size");
  }
  if (domain.gate_name.empty()) {
    throw std::invalid_argument(
        "auto calibration gate_name must not be empty");
  }
  if (domain.target >= num_qubits) {
    throw std::invalid_argument(
        "auto calibration target is outside the state");
  }
  if (domain.gate_arity == 0U || domain.gate_arity > 2U ||
      domain.gate_arity > num_qubits) {
    throw std::invalid_argument(
        "auto calibration gate_arity must be one or two");
  }
  if (domain.target_signature.empty() ||
      domain.control_signature.empty() || domain.algebra_class.empty() ||
      domain.gate_semantic_digest.empty()) {
    throw std::invalid_argument(
        "auto calibration requires a complete schema-v2 gate semantic "
        "identity");
  }
  if (domain.control_count > num_qubits - domain.gate_arity) {
    throw std::invalid_argument(
        "auto calibration control_count exceeds the state geometry");
  }
  if (domain.sparse_backend != "block_sparse" ||
      domain.dense_backend != "cpu_reference") {
    throw std::invalid_argument(
        "auto calibration backend pair does not match CPU auto");
  }
  if (domain.gate_trace_preallocated.value_or(false) &&
      config_.gate_trace_reserve == 0U) {
    throw std::invalid_argument(
        "CPU auto calibration requires preallocated gate traces");
  }
  ValidateOptionalPolicy(domain.certified_support_fast_path,
                         config_.enable_certified_support_fast_path,
                         "certified_support_fast_path");
  ValidateOptionalPolicy(domain.internal_all_active_direct_commit,
                         config_.enable_internal_all_active_direct_commit,
                         "internal_all_active_direct_commit");
  ValidateOptionalPolicy(domain.external_all_active_direct_commit,
                         config_.enable_external_all_active_direct_commit,
                         "external_all_active_direct_commit");
  ValidateOptionalPolicy(
      domain.external_diagonal_support_fast_path,
      config_.enable_external_diagonal_support_fast_path,
      "external_diagonal_support_fast_path");
  ValidateOptionalPolicy(domain.trace_orbit_activity,
                         config_.trace_orbit_activity,
                         "trace_orbit_activity");
  ValidateOptionalPolicy(domain.deferred_monomial_epoch,
                         config_.enable_deferred_monomial_epoch,
                         "deferred_monomial_epoch");
  ValidateOptionalPolicy(domain.affine_phase_compiler,
                         config_.enable_affine_phase_compiler,
                         "affine_phase_compiler");
  ValidateOptionalPolicy(domain.block_phase_frame,
                         config_.enable_block_phase_frame,
                         "block_phase_frame");
  ValidateOptionalPolicy(domain.active_id_orbit_planner,
                         config_.enable_active_id_orbit_planner,
                         "active_id_orbit_planner");
  ValidateOptionalPolicy(
      domain.sorted_inverse_publication_fast_path,
      config_.enable_sorted_inverse_publication_fast_path,
      "sorted_inverse_publication_fast_path");
  ValidateOptionalPolicy(domain.zero_estimator_shadow,
                         config_.enable_zero_estimator_shadow,
                         "zero_estimator_shadow");
  ValidateOptionalPolicy(domain.max_deferred_monomial_actions,
                         config_.max_deferred_monomial_actions,
                         "max_deferred_monomial_actions");
  ValidateOptionalString(domain.hostname, RuntimeHostname(), "hostname");
  ValidateOptionalString(domain.power_profile, RuntimePowerProfile(),
                         "power_profile");
  ValidateOptionalString(
      domain.timing_scope,
      "one Backend::ApplyGate call; state import excluded", "timing_scope");
  ValidateOptionalString(domain.git_sha, SPARSEQ_GIT_SHA, "git_sha");
  ValidateOptionalString(domain.version, SPARSEQ_VERSION, "version");
  ValidateOptionalString(domain.compiler, __VERSION__, "compiler");
  ValidateOptionalString(domain.build_type, RuntimeBuildType(), "build_type");
  ValidateOptionalString(domain.build_flags, RuntimeBuildFlags(),
                         "build_flags");
}

bool AutoBackend::GateMatchesCalibrationDomain(
    const Gate& gate) const {
  if (!calibration_.domain.has_value()) {
    return true;
  }
  const AutoCalibrationDomain& domain = *calibration_.domain;
  return gate.name == domain.gate_name &&
         gate.targets.size() == domain.gate_arity &&
         !gate.targets.empty() && gate.targets.front() == domain.target &&
         GateTargetSignature(gate) == domain.target_signature &&
         gate.controls.size() == domain.control_count &&
         GateControlSignature(gate) == domain.control_signature &&
         GateAlgebraClass(gate) == domain.algebra_class &&
         GateSemanticDigest(gate) == domain.gate_semantic_digest;
}

CalibrationPoint AutoBackend::Predict(double active_block_ratio) const {
  const double ratio = std::clamp(active_block_ratio, 0.0, 1.0);
  const auto& points = calibration_.points;
  if (points.size() == 1 || ratio <= points.front().active_block_ratio) {
    return {ratio, points.front().sparse_gate_ns, points.front().dense_gate_ns};
  }
  if (ratio >= points.back().active_block_ratio) {
    return {ratio, points.back().sparse_gate_ns, points.back().dense_gate_ns};
  }

  const auto upper = std::upper_bound(
      points.begin(), points.end(), ratio,
      [](double value, const CalibrationPoint& point) {
        return value < point.active_block_ratio;
      });
  const auto lower = upper - 1;
  const double width = upper->active_block_ratio - lower->active_block_ratio;
  const double position = (ratio - lower->active_block_ratio) / width;
  return {ratio,
          lower->sparse_gate_ns +
              position * (upper->sparse_gate_ns - lower->sparse_gate_ns),
          lower->dense_gate_ns +
              position * (upper->dense_gate_ns - lower->dense_gate_ns)};
}

void AutoBackend::RecordLatestGate(const BackendStats& child_stats) {
  if (child_stats.gate_traces.empty()) {
    throw std::logic_error("backend did not emit a gate trace");
  }
  GateTrace trace = child_stats.gate_traces.back();
  trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
  ++stats_.gates_applied;
  stats_.structural_zero_decisions += trace.structural_zero_decisions;
  stats_.structural_false_zero_events +=
      trace.structural_false_zero_events;
  stats_.total_elapsed_ns += trace.elapsed_ns;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, child_stats.peak_allocated_bytes);
  stats_.gate_traces.push_back(std::move(trace));
}

void AutoBackend::ConvertToDense() {
  const auto start = std::chrono::steady_clock::now();
  const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
  if (state_size >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("dense conversion size does not fit in size_t");
  }
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size));
  for (std::uint64_t index = 0; index < state_size; ++index) {
    state[static_cast<std::size_t>(index)] = sparse_->Amplitude(index);
  }

  auto dense = std::make_unique<DenseBackend>(config_);
  dense->Initialize(num_qubits_);
  dense->ImportState(state);

  const std::uint64_t sparse_live_bytes =
      sparse_->stats().gate_traces.empty()
          ? sparse_->stats().peak_allocated_bytes
          : sparse_->stats().gate_traces.back().allocated_bytes;
  const std::uint64_t temporary_bytes =
      state_size > std::numeric_limits<std::uint64_t>::max() /
                       sizeof(std::complex<double>)
          ? std::numeric_limits<std::uint64_t>::max()
          : state_size * sizeof(std::complex<double>);
  const std::uint64_t conversion_peak = SaturatingAdd(
      SaturatingAdd(sparse_live_bytes, temporary_bytes),
      dense->stats().peak_allocated_bytes);

  dense_ = std::move(dense);
  sparse_.reset();
  const auto end = std::chrono::steady_clock::now();

  stats_.total_elapsed_ns +=
      std::chrono::duration<double, std::nano>(end - start).count();
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, conversion_peak);
  stats_.representation_conversions = 1;
  consecutive_dense_wins_ = 0;
}

}  // namespace sparseq
