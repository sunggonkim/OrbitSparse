#include "sparseq/cuda_auto_backend.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/cuda_backend.hpp"

#ifndef SPARSEQ_CUDA_ARCHITECTURES
#define SPARSEQ_CUDA_ARCHITECTURES "unknown"
#endif

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_VERSION
#define SPARSEQ_VERSION "unknown"
#endif

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unknown"
#endif

namespace sparseq {
namespace {

constexpr std::string_view kCalibrationTimingScope =
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize";
constexpr std::string_view kNoFinitenessPrecondition = "none";
constexpr std::string_view kKnownFinitePrecondition =
    "known_finite_certificate";
constexpr std::string_view kRuntimeScanIncludedPrecondition =
    "runtime_scan_included";

[[nodiscard]] bool MatchesFinitenessPrecondition(
    const std::optional<std::string>& calibrated_precondition,
    bool requires_finite, bool finite_state_certificate) noexcept {
  if (!calibrated_precondition.has_value()) {
    return false;
  }
  if (!requires_finite) {
    return *calibrated_precondition == kNoFinitenessPrecondition;
  }
  if (*calibrated_precondition == kRuntimeScanIncludedPrecondition) {
    return true;
  }
  return *calibrated_precondition == kKnownFinitePrecondition &&
         finite_state_certificate;
}

void ValidateOptionalString(const std::optional<std::string>& expected,
                            std::string_view actual,
                            std::string_view field_name) {
  if (!expected.has_value() || expected->empty()) {
    return;
  }
  if (*expected != actual) {
    throw std::invalid_argument("CUDA auto calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
  }
}

void ValidateOptionalPolicy(const std::optional<bool>& expected, bool actual,
                            std::string_view field_name) {
  if (expected.has_value() && *expected != actual) {
    throw std::invalid_argument("CUDA auto calibration " +
                                std::string(field_name) +
                                " does not match the backend policy");
  }
}

void ValidateOptionalPolicy(const std::optional<std::size_t>& expected,
                            std::size_t actual,
                            std::string_view field_name) {
  if (expected.has_value() && *expected != actual) {
    throw std::invalid_argument("CUDA auto calibration " +
                                std::string(field_name) +
                                " does not match the backend policy");
  }
}

void ValidateOptionalVersion(
    const std::optional<std::uint32_t>& expected, int actual,
    std::string_view field_name) {
  if (!expected.has_value() || *expected == 0U) {
    return;
  }
  if (actual < 0 || *expected != static_cast<std::uint32_t>(actual)) {
    throw std::invalid_argument("CUDA auto calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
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

[[nodiscard]] std::string RuntimeBuildType() {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

[[nodiscard]] std::string RuntimeBuildFlags() {
#ifdef NDEBUG
  return "NDEBUG;CXX20;CUDA20;-O3;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#else
  return "assertions;CXX20;CUDA20;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#endif
}

[[nodiscard]] cudaDeviceProp CurrentDeviceProperties() {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice failed: ") +
                             cudaGetErrorString(status));
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("cudaGetDeviceProperties failed: ") +
        cudaGetErrorString(status));
  }
  return properties;
}

[[nodiscard]] int RuntimeCudaVersion() {
  int version = 0;
  const cudaError_t status = cudaRuntimeGetVersion(&version);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaRuntimeGetVersion failed: ") +
                             cudaGetErrorString(status));
  }
  return version;
}

[[nodiscard]] int DriverCudaVersion() {
  int version = 0;
  const cudaError_t status = cudaDriverGetVersion(&version);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaDriverGetVersion failed: ") +
                             cudaGetErrorString(status));
  }
  return version;
}

[[nodiscard]] std::uint64_t SaturatingAdd(std::uint64_t left,
                                          std::uint64_t right) noexcept {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left + right;
}

[[nodiscard]] std::uint64_t SaturatingMultiply(std::uint64_t left,
                                               std::uint64_t right) noexcept {
  if (right != 0U &&
      left > std::numeric_limits<std::uint64_t>::max() / right) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

}  // namespace

CudaAutoBackend::CudaAutoBackend(BackendConfig config,
                                 AutoCalibrationModel calibration)
    : config_(std::move(config)), calibration_(std::move(calibration)) {
  ValidateCalibration();
  stats_.backend_name = "auto_cuda";
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.gate_traces.reserve(config_.gate_trace_reserve);
}

CudaAutoBackend::~CudaAutoBackend() = default;
CudaAutoBackend::CudaAutoBackend(CudaAutoBackend&& other) noexcept
    : config_(other.config_),
      calibration_(std::move(other.calibration_)),
      num_qubits_(other.num_qubits_),
      consecutive_dense_wins_(other.consecutive_dense_wins_),
      initialized_(other.initialized_),
      stats_(std::move(other.stats_)),
      sparse_(std::move(other.sparse_)),
      dense_(std::move(other.dense_)),
      conversion_disabled_due_to_export_cap_(
          other.conversion_disabled_due_to_export_cap_),
      conversion_disabled_due_to_failure_(
          other.conversion_disabled_due_to_failure_),
      conversion_disable_events_(other.conversion_disable_events_),
      conversion_elapsed_ns_(other.conversion_elapsed_ns_),
      conversion_host_staging_bytes_(other.conversion_host_staging_bytes_),
      conversion_transfer_bytes_(other.conversion_transfer_bytes_) {
  other.num_qubits_ = 0U;
  other.consecutive_dense_wins_ = 0U;
  other.initialized_ = false;
  other.conversion_disabled_due_to_export_cap_ = false;
  other.conversion_disabled_due_to_failure_ = false;
  other.conversion_disable_events_ = 0U;
  other.conversion_elapsed_ns_ = 0.0;
  other.conversion_host_staging_bytes_ = 0U;
  other.conversion_transfer_bytes_ = 0U;
}

CudaAutoBackend& CudaAutoBackend::operator=(
    CudaAutoBackend&& other) noexcept {
  if (this != &other) {
    config_ = other.config_;
    calibration_ = std::move(other.calibration_);
    num_qubits_ = other.num_qubits_;
    consecutive_dense_wins_ = other.consecutive_dense_wins_;
    initialized_ = other.initialized_;
    stats_ = std::move(other.stats_);
    sparse_ = std::move(other.sparse_);
    dense_ = std::move(other.dense_);
    conversion_disabled_due_to_export_cap_ =
        other.conversion_disabled_due_to_export_cap_;
    conversion_disabled_due_to_failure_ =
        other.conversion_disabled_due_to_failure_;
    conversion_disable_events_ = other.conversion_disable_events_;
    conversion_elapsed_ns_ = other.conversion_elapsed_ns_;
    conversion_host_staging_bytes_ = other.conversion_host_staging_bytes_;
    conversion_transfer_bytes_ = other.conversion_transfer_bytes_;
    other.num_qubits_ = 0U;
    other.consecutive_dense_wins_ = 0U;
    other.initialized_ = false;
    other.conversion_disabled_due_to_export_cap_ = false;
    other.conversion_disabled_due_to_failure_ = false;
    other.conversion_disable_events_ = 0U;
    other.conversion_elapsed_ns_ = 0.0;
    other.conversion_host_staging_bytes_ = 0U;
    other.conversion_transfer_bytes_ = 0U;
  }
  return *this;
}

std::string_view CudaAutoBackend::name() const noexcept {
  return "auto_cuda";
}

Precision CudaAutoBackend::precision() const noexcept {
  return config_.precision;
}

std::uint32_t CudaAutoBackend::num_qubits() const noexcept {
  return num_qubits_;
}

void CudaAutoBackend::Initialize(std::uint32_t num_qubits) {
  ValidateDomainForInitialization(num_qubits);
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }
  auto sparse = std::make_unique<CudaBackend>(config_, true);
  sparse->Initialize(num_qubits);

  sparse_ = std::move(sparse);
  dense_.reset();
  num_qubits_ = num_qubits;
  initialized_ = true;
  ResetRunStats();
  stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
}

void CudaAutoBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ImportState");
  }
  if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }

  auto sparse = std::make_unique<CudaBackend>(config_, true);
  sparse->Initialize(num_qubits_);
  sparse->ImportState(state);

  sparse_ = std::move(sparse);
  dense_.reset();
  ResetRunStats();
  stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
}

void CudaAutoBackend::ApplyGate(const Gate& gate) {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ApplyGate");
  }
  if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("CUDA auto backend gate counter overflow");
  }
  const std::uint32_t counter_block_bits =
      std::min(config_.block_bits, num_qubits_);
  const std::uint64_t structural_counter_capacity =
      std::uint64_t{1} << (num_qubits_ - counter_block_bits);
  if (stats_.structural_zero_decisions >
          std::numeric_limits<std::uint64_t>::max() -
              structural_counter_capacity ||
      stats_.structural_false_zero_events >
          std::numeric_limits<std::uint64_t>::max() -
              structural_counter_capacity) {
    throw std::overflow_error(
        "CUDA auto structural-zero counter overflow");
  }
  PrepareGateTraceAppend(stats_);

  if (dense_ != nullptr) {
    dense_->ApplyGate(gate);
    RecordLatestGate(dense_->stats());
    return;
  }

  const bool finite_state_certificate =
      sparse_->has_finite_state_certificate();
  sparse_->ApplyGate(gate);
  RecordLatestGate(sparse_->stats());

  // A curve measured for a different semantic gate identity says nothing about
  // this operation. The mismatch also breaks consecutiveness: future matching
  // gates must establish a fresh three-gate dense-win streak.
  if (!GateMatchesCalibrationDomain(gate,
                                    finite_state_certificate)) {
    consecutive_dense_wins_ = 0U;
    return;
  }

  // Once a required full-state export is known to be unavailable, remain in
  // sparse mode for the rest of this run. In particular, do not repeatedly
  // attempt conversion after subsequent committed gates.
  if (conversion_disabled_due_to_export_cap_ ||
      conversion_disabled_due_to_failure_) {
    return;
  }

  const std::uint32_t effective_block_bits =
      std::min(config_.block_bits, num_qubits_);
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (num_qubits_ - effective_block_bits);
  const std::uint64_t active_blocks =
      sparse_->stats().gate_traces.back().active_blocks;
  if (active_blocks > logical_blocks) {
    throw std::logic_error(
        "sparse CUDA backend reported more active than logical blocks");
  }
  const double active_ratio = static_cast<double>(active_blocks) /
                              static_cast<double>(logical_blocks);
  const CalibrationPoint prediction = Predict(active_ratio);
  if (prediction.sparse_gate_ns > prediction.dense_gate_ns) {
    if (consecutive_dense_wins_ < 3U) {
      ++consecutive_dense_wins_;
    }
  } else {
    consecutive_dense_wins_ = 0U;
  }

  if (consecutive_dense_wins_ >= 3U) {
    const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
    if (state_size > config_.max_export_amplitudes) {
      conversion_disabled_due_to_export_cap_ = true;
      conversion_disable_events_ = 1U;
      consecutive_dense_wins_ = 0U;
    } else {
      try {
        ConvertToDense();
      } catch (const std::exception&) {
        // The trigger gate is already committed. ConvertToDense keeps sparse_
        // alive until the dense import succeeds, so retain that valid source
        // and turn a failed optimization into a permanent policy disable.
        conversion_disabled_due_to_failure_ = true;
        conversion_disable_events_ = 1U;
        consecutive_dense_wins_ = 0U;
      }
    }
  }
}

void CudaAutoBackend::Finalize() {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before Finalize");
  }
  Backend& child = active_backend();
  const BackendStats& before = child.stats();
  const std::uint64_t actions_before = before.finalization_actions;
  const std::uint64_t read_before =
      before.finalization_metadata_bytes_read;
  const std::uint64_t written_before =
      before.finalization_metadata_bytes_written;
  const std::uint64_t inverse_radix_before =
      before.sparse_inverse_radix_sort_builds;
  const std::uint64_t inverse_sorted_before =
      before.sparse_inverse_sorted_validation_builds;
  const double elapsed_before = before.finalization_elapsed_ns;
  const double total_before = before.total_elapsed_ns;

  child.Finalize();
  const BackendStats& after = child.stats();
  if (after.finalization_actions < actions_before ||
      after.finalization_metadata_bytes_read < read_before ||
      after.finalization_metadata_bytes_written < written_before ||
      after.sparse_inverse_radix_sort_builds < inverse_radix_before ||
      after.sparse_inverse_sorted_validation_builds <
          inverse_sorted_before ||
      after.finalization_elapsed_ns < elapsed_before ||
      after.total_elapsed_ns < total_before) {
    throw std::logic_error("CUDA child finalization counters regressed");
  }
  stats_.finalization_actions = SaturatingAdd(
      stats_.finalization_actions,
      after.finalization_actions - actions_before);
  stats_.finalization_metadata_bytes_read = SaturatingAdd(
      stats_.finalization_metadata_bytes_read,
      after.finalization_metadata_bytes_read - read_before);
  stats_.finalization_metadata_bytes_written = SaturatingAdd(
      stats_.finalization_metadata_bytes_written,
      after.finalization_metadata_bytes_written - written_before);
  stats_.sparse_inverse_radix_sort_builds = SaturatingAdd(
      stats_.sparse_inverse_radix_sort_builds,
      after.sparse_inverse_radix_sort_builds - inverse_radix_before);
  stats_.sparse_inverse_sorted_validation_builds = SaturatingAdd(
      stats_.sparse_inverse_sorted_validation_builds,
      after.sparse_inverse_sorted_validation_builds -
          inverse_sorted_before);
  const double finalization_delta =
      after.finalization_elapsed_ns - elapsed_before;
  stats_.finalization_elapsed_ns += finalization_delta;
  stats_.total_elapsed_ns += after.total_elapsed_ns - total_before;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, after.peak_allocated_bytes);
}

std::complex<double> CudaAutoBackend::Amplitude(std::uint64_t index) const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before Amplitude");
  }
  return active_backend().Amplitude(index);
}

std::vector<std::complex<double>> CudaAutoBackend::ExportState() const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before ExportState");
  }
  return active_backend().ExportState();
}

std::vector<std::uint64_t> CudaAutoBackend::Sample(std::size_t count,
                                                   std::uint64_t seed) const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before Sample");
  }
  return active_backend().Sample(count, seed);
}

const BackendStats& CudaAutoBackend::stats() const noexcept { return stats_; }

bool CudaAutoBackend::using_dense_backend() const noexcept {
  return dense_ != nullptr;
}

bool CudaAutoBackend::conversion_disabled_due_to_export_cap() const noexcept {
  return conversion_disabled_due_to_export_cap_;
}

bool CudaAutoBackend::conversion_disabled_due_to_failure() const noexcept {
  return conversion_disabled_due_to_failure_;
}

std::string_view CudaAutoBackend::conversion_disabled_reason() const noexcept {
  if (conversion_disabled_due_to_export_cap_) {
    return "state exceeds max_export_amplitudes";
  }
  if (conversion_disabled_due_to_failure_) {
    return "conversion attempt failed; sparse state retained";
  }
  return {};
}

std::uint64_t CudaAutoBackend::conversion_disable_events() const noexcept {
  return conversion_disable_events_;
}

double CudaAutoBackend::conversion_elapsed_ns() const noexcept {
  return conversion_elapsed_ns_;
}

std::uint64_t CudaAutoBackend::conversion_host_staging_bytes() const noexcept {
  return conversion_host_staging_bytes_;
}

std::uint64_t CudaAutoBackend::conversion_transfer_bytes() const noexcept {
  return conversion_transfer_bytes_;
}

Backend& CudaAutoBackend::active_backend() {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error("CUDA auto backend has no active representation");
}

const Backend& CudaAutoBackend::active_backend() const {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error("CUDA auto backend has no active representation");
}

void CudaAutoBackend::ValidateCalibration() const {
  if (calibration_.points.empty()) {
    throw std::invalid_argument(
        "CUDA auto backend requires calibration points");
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

void CudaAutoBackend::ValidateDomainForInitialization(
    std::uint32_t num_qubits) const {
  if (!calibration_.domain.has_value()) {
    return;
  }

  const AutoCalibrationDomain& domain = *calibration_.domain;
  const std::uint32_t effective_block_bits =
      std::min(config_.block_bits, num_qubits);
  if (domain.precision != config_.precision) {
    throw std::invalid_argument(
        "CUDA auto calibration precision does not match backend precision");
  }
  if (domain.num_qubits != num_qubits) {
    throw std::invalid_argument(
        "CUDA auto calibration qubit count does not match the state");
  }
  if (domain.block_bits != effective_block_bits) {
    throw std::invalid_argument(
        "CUDA auto calibration block_bits does not match the effective block size");
  }
  if (domain.gate_name.empty()) {
    throw std::invalid_argument(
        "CUDA auto calibration gate_name must not be empty");
  }
  if (domain.target >= num_qubits) {
    throw std::invalid_argument(
        "CUDA auto calibration target is outside the state");
  }
  if (domain.gate_arity == 0U || domain.gate_arity > 2U ||
      domain.gate_arity > num_qubits) {
    throw std::invalid_argument(
        "CUDA auto calibration gate_arity must be one or two");
  }
  if (domain.target_signature.empty() ||
      domain.control_signature.empty() || domain.algebra_class.empty() ||
      domain.gate_semantic_digest.empty()) {
    throw std::invalid_argument(
        "CUDA auto calibration requires a complete schema-v2 gate semantic "
        "identity");
  }
  if (domain.control_count > num_qubits - domain.gate_arity) {
    throw std::invalid_argument(
        "CUDA auto calibration control_count exceeds the state geometry");
  }
  if (domain.sparse_backend != "block_sparse_cuda" ||
      domain.dense_backend != "dense_cuda") {
    throw std::invalid_argument(
        "CUDA auto calibration backend pair does not match CUDA auto");
  }
  if (domain.gate_trace_preallocated.value_or(false) &&
      config_.gate_trace_reserve == 0U) {
    throw std::invalid_argument(
        "CUDA auto calibration requires preallocated gate traces");
  }
  if (!domain.external_diagonal_support_fast_path.has_value()) {
    throw std::invalid_argument(
        "CUDA auto calibration must explicitly bind "
        "external_diagonal_support_fast_path");
  }
  if (!domain.finiteness_precondition.has_value() ||
      (*domain.finiteness_precondition != kNoFinitenessPrecondition &&
       *domain.finiteness_precondition !=
           kKnownFinitePrecondition &&
       *domain.finiteness_precondition !=
           kRuntimeScanIncludedPrecondition)) {
    throw std::invalid_argument(
        "CUDA auto calibration requires a valid "
        "finiteness_precondition");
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
  ValidateOptionalPolicy(domain.gate_scratch_reuse,
                         config_.enable_gate_scratch_reuse,
                         "gate_scratch_reuse");
  ValidateOptionalPolicy(domain.zero_estimator_shadow,
                         config_.enable_zero_estimator_shadow,
                         "zero_estimator_shadow");
  ValidateOptionalPolicy(domain.max_deferred_monomial_actions,
                         config_.max_deferred_monomial_actions,
                         "max_deferred_monomial_actions");

  const bool needs_device =
      (domain.device_name.has_value() && !domain.device_name->empty()) ||
      (domain.compute_capability.has_value() &&
       !domain.compute_capability->empty());
  if (needs_device) {
    const cudaDeviceProp properties = CurrentDeviceProperties();
    ValidateOptionalString(domain.device_name, properties.name, "device_name");
    const std::string compute_capability =
        std::to_string(properties.major) + "." +
        std::to_string(properties.minor);
    ValidateOptionalString(domain.compute_capability, compute_capability,
                           "compute_capability");
  }

  if (domain.hostname.has_value() && !domain.hostname->empty()) {
    ValidateOptionalString(domain.hostname, RuntimeHostname(), "hostname");
  }
  ValidateOptionalString(domain.compiled_cuda_architectures,
                         SPARSEQ_CUDA_ARCHITECTURES,
                         "compiled_cuda_architectures");
  if (domain.cuda_runtime_version.has_value() &&
      *domain.cuda_runtime_version != 0U) {
    ValidateOptionalVersion(domain.cuda_runtime_version, RuntimeCudaVersion(),
                            "cuda_runtime_version");
  }
  if (domain.cuda_driver_version.has_value() &&
      *domain.cuda_driver_version != 0U) {
    ValidateOptionalVersion(domain.cuda_driver_version, DriverCudaVersion(),
                            "cuda_driver_version");
  }
  if (domain.power_profile.has_value() && !domain.power_profile->empty()) {
    ValidateOptionalString(domain.power_profile, RuntimePowerProfile(),
                           "power_profile");
  }
  ValidateOptionalString(domain.timing_scope, kCalibrationTimingScope,
                         "timing_scope");
  ValidateOptionalString(domain.git_sha, SPARSEQ_GIT_SHA, "git_sha");
  ValidateOptionalString(domain.version, SPARSEQ_VERSION, "version");
  ValidateOptionalString(domain.compiler, __VERSION__, "compiler");
  if (domain.build_type.has_value() && !domain.build_type->empty()) {
    ValidateOptionalString(domain.build_type, RuntimeBuildType(),
                           "build_type");
  }
  if (domain.build_flags.has_value() && !domain.build_flags->empty()) {
    ValidateOptionalString(domain.build_flags, RuntimeBuildFlags(),
                           "build_flags");
  }
}

bool CudaAutoBackend::GateMatchesCalibrationDomain(
    const Gate& gate, bool finite_state_certificate) const {
  if (!calibration_.domain.has_value()) {
    return true;
  }
  const AutoCalibrationDomain& domain = *calibration_.domain;
  const bool requires_finite =
      GateRequiresFiniteCertificateForExternalDiagonal(
          gate, config_, std::min(config_.block_bits, num_qubits_));
  return gate.name == domain.gate_name &&
         gate.targets.size() == domain.gate_arity &&
         !gate.targets.empty() && gate.targets.front() == domain.target &&
         GateTargetSignature(gate) == domain.target_signature &&
         gate.controls.size() == domain.control_count &&
         GateControlSignature(gate) == domain.control_signature &&
         GateAlgebraClass(gate) == domain.algebra_class &&
         GateSemanticDigest(gate) == domain.gate_semantic_digest &&
         MatchesFinitenessPrecondition(
             domain.finiteness_precondition, requires_finite,
             finite_state_certificate);
}

CalibrationPoint CudaAutoBackend::Predict(double active_block_ratio) const {
  const double ratio = std::clamp(active_block_ratio, 0.0, 1.0);
  const auto& points = calibration_.points;
  if (points.size() == 1U || ratio <= points.front().active_block_ratio) {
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

void CudaAutoBackend::RecordLatestGate(const BackendStats& child_stats) {
  if (child_stats.gate_traces.empty()) {
    throw std::logic_error("CUDA backend did not emit a gate trace");
  }
  GateTrace trace = child_stats.gate_traces.back();
  trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
  ++stats_.gates_applied;
  stats_.structural_zero_decisions += trace.structural_zero_decisions;
  stats_.structural_false_zero_events +=
      trace.structural_false_zero_events;
  stats_.sparse_inverse_radix_sort_builds = SaturatingAdd(
      stats_.sparse_inverse_radix_sort_builds,
      trace.sparse_inverse_radix_sort_builds);
  stats_.sparse_inverse_sorted_validation_builds = SaturatingAdd(
      stats_.sparse_inverse_sorted_validation_builds,
      trace.sparse_inverse_sorted_validation_builds);
  stats_.external_all_active_direct_commits = SaturatingAdd(
      stats_.external_all_active_direct_commits,
      trace.external_all_active_direct_commits);
  stats_.external_diagonal_support_fast_path_commits = SaturatingAdd(
      stats_.external_diagonal_support_fast_path_commits,
      trace.external_diagonal_support_fast_path_commits);
  stats_.total_elapsed_ns += trace.elapsed_ns;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, child_stats.peak_allocated_bytes);
  stats_.gate_traces.push_back(std::move(trace));
}

void CudaAutoBackend::ConvertToDense() {
  if (dense_ != nullptr || sparse_ == nullptr ||
      sparse_->stats().gate_traces.empty()) {
    throw std::logic_error("invalid CUDA sparse-to-dense transition");
  }

  const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
  if (state_size > config_.max_export_amplitudes) {
    throw std::logic_error(
        "CUDA auto conversion called without export-cap preflight");
  }
  const auto start = std::chrono::steady_clock::now();
  const std::uint32_t effective_block_bits =
      std::min(config_.block_bits, num_qubits_);
  const std::uint64_t block_size =
      std::uint64_t{1} << effective_block_bits;
  const std::uint64_t active_blocks =
      sparse_->stats().gate_traces.back().active_blocks;
  const std::uint64_t scalar_complex_bytes =
      config_.precision == Precision::kFp32
          ? 2U * static_cast<std::uint64_t>(sizeof(float))
          : 2U * static_cast<std::uint64_t>(sizeof(double));
  const std::uint64_t exported_payload_bytes = SaturatingMultiply(
      SaturatingMultiply(active_blocks, block_size), scalar_complex_bytes);
  const std::uint64_t exported_index_bytes = SaturatingMultiply(
      active_blocks, static_cast<std::uint64_t>(sizeof(std::uint64_t)));
  const std::uint64_t exported_phase_bytes = SaturatingMultiply(
      active_blocks, static_cast<std::uint64_t>(sizeof(std::uint32_t)));
  const std::uint64_t dense_payload_bytes =
      SaturatingMultiply(state_size, scalar_complex_bytes);
  const std::uint64_t host_state_bytes = SaturatingMultiply(
      state_size, static_cast<std::uint64_t>(sizeof(std::complex<double>)));

  // The only available cross-representation path is explicitly host staged.
  // Keep the source alive until the new dense allocation and import succeed so
  // an exception never destroys the valid sparse representation.
  std::unique_ptr<CudaBackend> dense;
  std::uint64_t dense_peak_bytes = 0U;
  {
    const std::vector<std::complex<double>> state = sparse_->ExportState();
    dense = std::make_unique<CudaBackend>(config_, false);
    dense->Initialize(num_qubits_);
    dense->ImportState(state);
    dense_peak_bytes = dense->stats().peak_allocated_bytes;
  }

  const std::uint64_t sparse_live_bytes =
      sparse_->stats().gate_traces.back().allocated_bytes;
  // During dense ImportState, the exported complex<double> vector and an
  // internal precision-specific conversion vector coexist with both device
  // representations. Count all of them conservatively.
  const std::uint64_t conversion_peak = SaturatingAdd(
      SaturatingAdd(sparse_live_bytes, dense_peak_bytes),
      SaturatingAdd(host_state_bytes, dense_payload_bytes));

  dense_ = std::move(dense);
  sparse_.reset();
  const auto end = std::chrono::steady_clock::now();

  conversion_elapsed_ns_ =
      std::chrono::duration<double, std::nano>(end - start).count();
  conversion_host_staging_bytes_ = host_state_bytes;
  conversion_transfer_bytes_ = SaturatingAdd(
      SaturatingAdd(
          SaturatingAdd(exported_payload_bytes, exported_index_bytes),
          exported_phase_bytes),
      dense_payload_bytes);
  stats_.total_elapsed_ns += conversion_elapsed_ns_;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, conversion_peak);
  stats_.representation_conversions = 1U;
  consecutive_dense_wins_ = 0U;
}

void CudaAutoBackend::ResetRunStats() {
  consecutive_dense_wins_ = 0U;
  stats_.backend_name = "auto_cuda";
  stats_.gates_applied = 0U;
  stats_.representation_conversions = 0U;
  stats_.peak_allocated_bytes = 0U;
  stats_.finalization_actions = 0U;
  stats_.finalization_metadata_bytes_read = 0U;
  stats_.finalization_metadata_bytes_written = 0U;
  stats_.total_elapsed_ns = 0.0;
  stats_.finalization_elapsed_ns = 0.0;
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.structural_zero_decisions = 0U;
  stats_.structural_false_zero_events = 0U;
  stats_.sparse_inverse_radix_sort_builds = 0U;
  stats_.sparse_inverse_sorted_validation_builds = 0U;
  stats_.external_all_active_direct_commits = 0U;
  stats_.external_diagonal_support_fast_path_commits = 0U;
  stats_.gate_traces.clear();
  conversion_disabled_due_to_export_cap_ = false;
  conversion_disabled_due_to_failure_ = false;
  conversion_disable_events_ = 0U;
  conversion_elapsed_ns_ = 0.0;
  conversion_host_staging_bytes_ = 0U;
  conversion_transfer_bytes_ = 0U;
}

}  // namespace sparseq
