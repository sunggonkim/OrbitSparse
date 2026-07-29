#include "sparseq/cuda_custatevec_auto_backend.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/cuda_backend.hpp"
#include "sparseq/custatevec_backend.hpp"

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

#ifndef SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT
#define SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT "unknown"
#endif

namespace sparseq {
namespace {

constexpr std::string_view kBackendName = "auto_cuda_cuquantum";
constexpr std::string_view kCalibrationTimingScope =
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize";
constexpr std::string_view kNoFinitenessPrecondition = "none";
constexpr std::string_view kKnownFinitePrecondition =
    "known_finite_certificate";
constexpr std::string_view kRuntimeScanIncludedPrecondition =
    "runtime_scan_included";
std::atomic<bool> g_fail_post_import_for_testing{false};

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
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT
         ";cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
#else
  return "assertions;CXX20;CUDA20;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT
         ";cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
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

[[nodiscard]] std::uint32_t RuntimeCudaVersion() {
  int version = 0;
  const cudaError_t status = cudaRuntimeGetVersion(&version);
  if (status != cudaSuccess || version < 0) {
    throw std::runtime_error(std::string("cudaRuntimeGetVersion failed: ") +
                             cudaGetErrorString(status));
  }
  return static_cast<std::uint32_t>(version);
}

[[nodiscard]] std::uint32_t DriverCudaVersion() {
  int version = 0;
  const cudaError_t status = cudaDriverGetVersion(&version);
  if (status != cudaSuccess || version < 0) {
    throw std::runtime_error(std::string("cudaDriverGetVersion failed: ") +
                             cudaGetErrorString(status));
  }
  return static_cast<std::uint32_t>(version);
}

template <typename Value>
[[nodiscard]] const Value& RequireOptional(
    const std::optional<Value>& value, std::string_view field_name) {
  if (!value.has_value()) {
    throw std::invalid_argument(
        "CUDA/cuStateVec auto calibration requires provenance field " +
        std::string(field_name));
  }
  return *value;
}

[[nodiscard]] const std::string& RequireNonemptyOptional(
    const std::optional<std::string>& value, std::string_view field_name) {
  const std::string& result = RequireOptional(value, field_name);
  if (result.empty()) {
    throw std::invalid_argument(
        "CUDA/cuStateVec auto calibration requires non-empty provenance field " +
        std::string(field_name));
  }
  return result;
}

void ValidateExpected(std::string_view expected, std::string_view actual,
                      std::string_view field_name) {
  if (expected != actual) {
    throw std::invalid_argument("CUDA/cuStateVec auto calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
  }
}

template <typename Value>
void ValidateExpected(const Value& expected, const Value& actual,
                      std::string_view field_name) {
  if (expected != actual) {
    throw std::invalid_argument("CUDA/cuStateVec auto calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
  }
}

struct ConversionGeometry {
  std::uint64_t exported_payload_bytes{};
  std::uint64_t exported_index_bytes{};
  std::uint64_t exported_phase_bytes{};
  std::uint64_t dense_payload_bytes{};
  std::uint64_t host_state_bytes{};
};

}  // namespace

class CudaCuStateVecAutoBackend::Impl {
 public:
  Impl(BackendConfig config, AutoCalibrationModel calibration)
      : config_(std::move(config)), calibration_(std::move(calibration)) {
    ValidateCalibration();
    ResetStats();
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
  }

  [[nodiscard]] std::string_view name() const noexcept {
    return kBackendName;
  }

  [[nodiscard]] Precision precision() const noexcept {
    return config_.precision;
  }

  [[nodiscard]] std::uint32_t num_qubits() const noexcept {
    return initialized_ ? num_qubits_ : 0U;
  }

  void Initialize(std::uint32_t num_qubits) {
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
    ResetStats();
    stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
  }

  void ImportState(std::span<const std::complex<double>> state) {
    RequireInitialized("ImportState");
    if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
      stats_.gate_traces.reserve(config_.gate_trace_reserve);
    }
    auto sparse = std::make_unique<CudaBackend>(config_, true);
    sparse->Initialize(num_qubits_);
    sparse->ImportState(state);

    sparse_ = std::move(sparse);
    dense_.reset();
    ResetStats();
    stats_.peak_allocated_bytes = sparse_->stats().peak_allocated_bytes;
  }

  void ApplyGate(const Gate& gate) {
    RequireInitialized("ApplyGate");
    if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA/cuStateVec auto backend gate counter overflow");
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
          "CUDA/cuStateVec auto structural-zero counter overflow");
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

    if (!GateMatchesCalibrationDomain(
            gate, finite_state_certificate)) {
      consecutive_dense_wins_ = 0U;
      return;
    }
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

    if (consecutive_dense_wins_ < 3U) {
      return;
    }
    const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
    if (state_size > config_.max_export_amplitudes) {
      conversion_disabled_due_to_export_cap_ = true;
      conversion_disable_events_ = 1U;
      consecutive_dense_wins_ = 0U;
      return;
    }

    ++conversion_attempts_;
    try {
      ConvertToDense();
    } catch (const std::exception&) {
      ++conversion_failures_;
      conversion_disabled_due_to_failure_ = true;
      conversion_disable_events_ = 1U;
      consecutive_dense_wins_ = 0U;
    }
  }

  void Finalize() {
    RequireInitialized("Finalize");
    Backend& child = ActiveBackend();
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
      throw std::logic_error(
          "CUDA/cuStateVec child finalization counters regressed");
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
    stats_.finalization_elapsed_ns +=
        after.finalization_elapsed_ns - elapsed_before;
    stats_.total_elapsed_ns += after.total_elapsed_ns - total_before;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, after.peak_allocated_bytes);
  }

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const {
    RequireInitialized("Amplitude");
    return ActiveBackend().Amplitude(index);
  }

  [[nodiscard]] std::vector<std::complex<double>> ExportState() const {
    RequireInitialized("ExportState");
    return ActiveBackend().ExportState();
  }

  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const {
    RequireInitialized("Sample");
    return ActiveBackend().Sample(count, seed);
  }

  [[nodiscard]] const BackendStats& stats() const noexcept {
    return stats_;
  }

  [[nodiscard]] bool using_dense_backend() const noexcept {
    return dense_ != nullptr;
  }

  [[nodiscard]] bool disabled_export_cap() const noexcept {
    return conversion_disabled_due_to_export_cap_;
  }

  [[nodiscard]] bool disabled_failure() const noexcept {
    return conversion_disabled_due_to_failure_;
  }

  [[nodiscard]] std::string_view disabled_reason() const noexcept {
    if (conversion_disabled_due_to_export_cap_) {
      return "state exceeds max_export_amplitudes";
    }
    if (conversion_disabled_due_to_failure_) {
      return "conversion attempt failed; exact sparse state retained";
    }
    return {};
  }

  [[nodiscard]] std::uint64_t disable_events() const noexcept {
    return conversion_disable_events_;
  }

  [[nodiscard]] std::uint64_t conversion_attempts() const noexcept {
    return conversion_attempts_;
  }

  [[nodiscard]] std::uint64_t conversion_failures() const noexcept {
    return conversion_failures_;
  }

  [[nodiscard]] double conversion_elapsed_ns() const noexcept {
    return conversion_elapsed_ns_;
  }

  [[nodiscard]] std::uint64_t host_staging_bytes() const noexcept {
    return conversion_host_staging_bytes_;
  }

  [[nodiscard]] std::uint64_t transfer_bytes() const noexcept {
    return conversion_transfer_bytes_;
  }

 private:
  void RequireInitialized(std::string_view operation) const {
    if (!initialized_ ||
        (sparse_ == nullptr && dense_ == nullptr)) {
      throw std::logic_error(std::string(operation) +
                             " requires an initialized "
                             "CUDA/cuStateVec auto backend");
    }
  }

  [[nodiscard]] Backend& ActiveBackend() {
    return dense_ == nullptr ? static_cast<Backend&>(*sparse_)
                             : static_cast<Backend&>(*dense_);
  }

  [[nodiscard]] const Backend& ActiveBackend() const {
    return dense_ == nullptr ? static_cast<const Backend&>(*sparse_)
                             : static_cast<const Backend&>(*dense_);
  }

  void ValidateCalibration() const {
    if (calibration_.points.empty()) {
      throw std::invalid_argument(
          "CUDA/cuStateVec auto backend requires calibration points");
    }
    if (!calibration_.domain.has_value()) {
      throw std::invalid_argument(
          "CUDA/cuStateVec auto backend requires a complete calibration "
          "domain");
    }
    double previous_ratio = -1.0;
    for (const CalibrationPoint& point : calibration_.points) {
      if (!std::isfinite(point.active_block_ratio) ||
          point.active_block_ratio < 0.0 ||
          point.active_block_ratio > 1.0) {
        throw std::invalid_argument(
            "calibration active-block ratios must be finite values in [0, 1]");
      }
      if (point.active_block_ratio <= previous_ratio) {
        throw std::invalid_argument(
            "calibration active-block ratios must be strictly increasing");
      }
      if (!std::isfinite(point.sparse_gate_ns) ||
          !std::isfinite(point.dense_gate_ns) ||
          point.sparse_gate_ns < 0.0 || point.dense_gate_ns < 0.0) {
        throw std::invalid_argument(
            "calibration latencies must be finite and non-negative");
      }
      previous_ratio = point.active_block_ratio;
    }
  }

  void ValidateDomainForInitialization(std::uint32_t num_qubits) const {
    const AutoCalibrationDomain& domain = *calibration_.domain;
    if (std::string_view(SPARSEQ_CUDA_ARCHITECTURES) == "unknown" ||
        std::string_view(SPARSEQ_GIT_SHA) == "unknown" ||
        std::string_view(SPARSEQ_VERSION) == "unknown" ||
        std::string_view(SPARSEQ_CUDA_BUILD_FINGERPRINT) == "unknown" ||
        std::string_view(SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT) ==
            "unknown") {
      throw std::invalid_argument(
          "CUDA/cuStateVec auto backend requires a provenance-enabled build");
    }
    const std::uint32_t effective_block_bits =
        std::min(config_.block_bits, num_qubits);
    if (domain.precision != config_.precision) {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration precision mismatch");
    }
    if (domain.num_qubits != num_qubits ||
        domain.block_bits != effective_block_bits) {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration state geometry mismatch");
    }
    if (domain.gate_name.empty() || domain.gate_arity == 0U ||
        domain.gate_arity > 2U || domain.gate_arity > num_qubits ||
        domain.target >= num_qubits ||
        domain.control_count > num_qubits - domain.gate_arity ||
        domain.target_signature.empty() ||
        domain.control_signature.empty() || domain.algebra_class.empty() ||
        domain.gate_semantic_digest.empty()) {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration requires complete gate semantics");
    }
    if (domain.sparse_backend != "block_sparse_cuda" ||
        domain.dense_backend != "dense_cuquantum") {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration backend pair mismatch");
    }

    ValidateExpected(
        RequireOptional(domain.gate_trace_preallocated,
                        "gate_trace_preallocated"),
        config_.gate_trace_reserve != 0U, "gate_trace_preallocated");
    ValidateExpected(
        RequireOptional(domain.certified_support_fast_path,
                        "certified_support_fast_path"),
        config_.enable_certified_support_fast_path,
        "certified_support_fast_path");
    ValidateExpected(
        RequireOptional(domain.internal_all_active_direct_commit,
                        "internal_all_active_direct_commit"),
        config_.enable_internal_all_active_direct_commit,
        "internal_all_active_direct_commit");
    ValidateExpected(
        RequireOptional(domain.external_all_active_direct_commit,
                        "external_all_active_direct_commit"),
        config_.enable_external_all_active_direct_commit,
        "external_all_active_direct_commit");
    ValidateExpected(
        RequireOptional(
            domain.external_diagonal_support_fast_path,
            "external_diagonal_support_fast_path"),
        config_.enable_external_diagonal_support_fast_path,
        "external_diagonal_support_fast_path");
    const std::string finiteness_precondition =
        RequireNonemptyOptional(domain.finiteness_precondition,
                                "finiteness_precondition");
    if (finiteness_precondition != kNoFinitenessPrecondition &&
        finiteness_precondition != kKnownFinitePrecondition &&
        finiteness_precondition != kRuntimeScanIncludedPrecondition) {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration has an unsupported "
          "finiteness_precondition");
    }
    ValidateExpected(
        RequireOptional(domain.trace_orbit_activity,
                        "trace_orbit_activity"),
        config_.trace_orbit_activity, "trace_orbit_activity");
    ValidateExpected(
        RequireOptional(domain.deferred_monomial_epoch,
                        "deferred_monomial_epoch"),
        config_.enable_deferred_monomial_epoch, "deferred_monomial_epoch");
    ValidateExpected(
        RequireOptional(domain.affine_phase_compiler,
                        "affine_phase_compiler"),
        config_.enable_affine_phase_compiler, "affine_phase_compiler");
    ValidateExpected(
        RequireOptional(domain.block_phase_frame, "block_phase_frame"),
        config_.enable_block_phase_frame, "block_phase_frame");
    ValidateExpected(
        RequireOptional(domain.active_id_orbit_planner,
                        "active_id_orbit_planner"),
        config_.enable_active_id_orbit_planner, "active_id_orbit_planner");
    ValidateExpected(
        RequireOptional(
            domain.sorted_inverse_publication_fast_path,
            "sorted_inverse_publication_fast_path"),
        config_.enable_sorted_inverse_publication_fast_path,
        "sorted_inverse_publication_fast_path");
    ValidateExpected(
        RequireOptional(domain.gate_scratch_reuse, "gate_scratch_reuse"),
        config_.enable_gate_scratch_reuse, "gate_scratch_reuse");
    ValidateExpected(
        RequireOptional(domain.zero_estimator_shadow,
                        "zero_estimator_shadow"),
        config_.enable_zero_estimator_shadow, "zero_estimator_shadow");
    ValidateExpected(
        RequireOptional(domain.max_deferred_monomial_actions,
                        "max_deferred_monomial_actions"),
        config_.max_deferred_monomial_actions,
        "max_deferred_monomial_actions");

    const cudaDeviceProp properties = CurrentDeviceProperties();
    ValidateExpected(
        RequireNonemptyOptional(domain.device_name, "device_name"),
        properties.name, "device_name");
    ValidateExpected(
        RequireNonemptyOptional(domain.hostname, "hostname"),
        RuntimeHostname(), "hostname");
    const std::string compute_capability =
        std::to_string(properties.major) + "." +
        std::to_string(properties.minor);
    ValidateExpected(
        RequireNonemptyOptional(domain.compute_capability,
                                "compute_capability"),
        compute_capability, "compute_capability");
    ValidateExpected(
        RequireNonemptyOptional(domain.compiled_cuda_architectures,
                                "compiled_cuda_architectures"),
        SPARSEQ_CUDA_ARCHITECTURES, "compiled_cuda_architectures");
    const std::uint32_t runtime_version =
        RequireOptional(domain.cuda_runtime_version,
                        "cuda_runtime_version");
    const std::uint32_t driver_version =
        RequireOptional(domain.cuda_driver_version,
                        "cuda_driver_version");
    if (runtime_version == 0U || driver_version == 0U) {
      throw std::invalid_argument(
          "CUDA/cuStateVec calibration CUDA versions must be nonzero");
    }
    ValidateExpected(runtime_version, RuntimeCudaVersion(),
                     "cuda_runtime_version");
    ValidateExpected(driver_version, DriverCudaVersion(),
                     "cuda_driver_version");
    const std::string runtime_power_profile = RuntimePowerProfile();
    if (runtime_power_profile == "unknown") {
      throw std::invalid_argument(
          "CUDA/cuStateVec auto backend requires SPARSEQ_POWER_PROFILE");
    }
    ValidateExpected(
        RequireNonemptyOptional(domain.power_profile, "power_profile"),
        runtime_power_profile, "power_profile");
    ValidateExpected(
        RequireNonemptyOptional(domain.timing_scope, "timing_scope"),
        kCalibrationTimingScope, "timing_scope");
    ValidateExpected(RequireNonemptyOptional(domain.git_sha, "git_sha"),
                     SPARSEQ_GIT_SHA, "git_sha");
    ValidateExpected(RequireNonemptyOptional(domain.version, "version"),
                     SPARSEQ_VERSION, "version");
    ValidateExpected(RequireNonemptyOptional(domain.compiler, "compiler"),
                     __VERSION__, "compiler");
    ValidateExpected(
        RequireNonemptyOptional(domain.build_type, "build_type"),
        RuntimeBuildType(), "build_type");
    ValidateExpected(
        RequireNonemptyOptional(domain.build_flags, "build_flags"),
        RuntimeBuildFlags(), "build_flags");
  }

  [[nodiscard]] bool GateMatchesCalibrationDomain(
      const Gate& gate, bool finite_state_certificate) const {
    const AutoCalibrationDomain& domain = *calibration_.domain;
    const bool requires_finite =
        GateRequiresFiniteCertificateForExternalDiagonal(
            gate, config_, std::min(config_.block_bits, num_qubits_));
    return gate.name == domain.gate_name &&
           gate.targets.size() == domain.gate_arity &&
           !gate.targets.empty() &&
           gate.targets.front() == domain.target &&
           GateTargetSignature(gate) == domain.target_signature &&
           gate.controls.size() == domain.control_count &&
           GateControlSignature(gate) == domain.control_signature &&
           GateAlgebraClass(gate) == domain.algebra_class &&
           GateSemanticDigest(gate) == domain.gate_semantic_digest &&
           MatchesFinitenessPrecondition(
               domain.finiteness_precondition, requires_finite,
               finite_state_certificate);
  }

  [[nodiscard]] CalibrationPoint Predict(double active_block_ratio) const {
    const double ratio = std::clamp(active_block_ratio, 0.0, 1.0);
    const auto& points = calibration_.points;
    if (points.size() == 1U ||
        ratio <= points.front().active_block_ratio) {
      return {ratio, points.front().sparse_gate_ns,
              points.front().dense_gate_ns};
    }
    if (ratio >= points.back().active_block_ratio) {
      return {ratio, points.back().sparse_gate_ns,
              points.back().dense_gate_ns};
    }
    const auto upper = std::upper_bound(
        points.begin(), points.end(), ratio,
        [](double value, const CalibrationPoint& point) {
          return value < point.active_block_ratio;
        });
    const auto lower = upper - 1;
    const double width =
        upper->active_block_ratio - lower->active_block_ratio;
    const double position =
        (ratio - lower->active_block_ratio) / width;
    return {
        ratio,
        lower->sparse_gate_ns +
            position *
                (upper->sparse_gate_ns - lower->sparse_gate_ns),
        lower->dense_gate_ns +
            position *
                (upper->dense_gate_ns - lower->dense_gate_ns),
    };
  }

  void RecordLatestGate(const BackendStats& child_stats) {
    if (child_stats.gate_traces.empty()) {
      throw std::logic_error(
          "CUDA/cuStateVec child did not emit a gate trace");
    }
    GateTrace trace = child_stats.gate_traces.back();
    trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
    ++stats_.gates_applied;
    stats_.structural_zero_decisions =
        SaturatingAdd(stats_.structural_zero_decisions,
                      trace.structural_zero_decisions);
    stats_.structural_false_zero_events =
        SaturatingAdd(stats_.structural_false_zero_events,
                      trace.structural_false_zero_events);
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
        std::max(stats_.peak_allocated_bytes,
                 child_stats.peak_allocated_bytes);
    stats_.gate_traces.push_back(std::move(trace));
  }

  [[nodiscard]] ConversionGeometry ComputeConversionGeometry() const {
    const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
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
    ConversionGeometry geometry;
    geometry.exported_payload_bytes = SaturatingMultiply(
        SaturatingMultiply(active_blocks, block_size),
        scalar_complex_bytes);
    geometry.exported_index_bytes = SaturatingMultiply(
        active_blocks,
        static_cast<std::uint64_t>(sizeof(std::uint64_t)));
    geometry.exported_phase_bytes = SaturatingMultiply(
        active_blocks,
        static_cast<std::uint64_t>(sizeof(std::uint32_t)));
    geometry.dense_payload_bytes =
        SaturatingMultiply(state_size, scalar_complex_bytes);
    geometry.host_state_bytes = SaturatingMultiply(
        state_size,
        static_cast<std::uint64_t>(sizeof(std::complex<double>)));
    return geometry;
  }

  void ConvertToDense() {
    if (dense_ != nullptr || sparse_ == nullptr ||
        sparse_->stats().gate_traces.empty()) {
      throw std::logic_error(
          "invalid CUDA-to-cuStateVec representation transition");
    }
    const ConversionGeometry geometry = ComputeConversionGeometry();
    const auto start = std::chrono::steady_clock::now();
    std::uint64_t attempted_transfer = 0U;
    std::uint64_t attempted_peak = stats_.peak_allocated_bytes;
    try {
      const std::vector<std::complex<double>> state =
          sparse_->ExportState();
      conversion_host_staging_bytes_ =
          std::max(conversion_host_staging_bytes_,
                   geometry.host_state_bytes);
      attempted_transfer = SaturatingAdd(
          SaturatingAdd(geometry.exported_payload_bytes,
                        geometry.exported_index_bytes),
          geometry.exported_phase_bytes);
      const std::uint64_t sparse_live_bytes =
          sparse_->stats().gate_traces.back().allocated_bytes;
      attempted_peak = SaturatingAdd(sparse_live_bytes,
                                     geometry.host_state_bytes);

      auto dense = std::make_unique<CuStateVecBackend>(config_);
      dense->Initialize(num_qubits_);
      dense->ImportState(state);
      attempted_transfer =
          SaturatingAdd(attempted_transfer, geometry.dense_payload_bytes);
      attempted_peak = std::max(
          attempted_peak,
          SaturatingAdd(
              SaturatingAdd(sparse_live_bytes,
                            dense->stats().peak_allocated_bytes),
              SaturatingAdd(geometry.host_state_bytes,
                            geometry.dense_payload_bytes)));

      if (g_fail_post_import_for_testing.exchange(
              false, std::memory_order_relaxed)) {
        throw std::runtime_error(
            "injected post-import conversion failure");
      }

      dense_ = std::move(dense);
      sparse_.reset();
      stats_.representation_conversions = 1U;
      consecutive_dense_wins_ = 0U;
    } catch (...) {
      const auto end = std::chrono::steady_clock::now();
      const double elapsed =
          std::chrono::duration<double, std::nano>(end - start).count();
      conversion_elapsed_ns_ += elapsed;
      conversion_transfer_bytes_ = SaturatingAdd(
          conversion_transfer_bytes_, attempted_transfer);
      stats_.total_elapsed_ns += elapsed;
      stats_.peak_allocated_bytes =
          std::max(stats_.peak_allocated_bytes, attempted_peak);
      throw;
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double, std::nano>(end - start).count();
    conversion_elapsed_ns_ += elapsed;
    conversion_transfer_bytes_ = SaturatingAdd(
        conversion_transfer_bytes_, attempted_transfer);
    stats_.total_elapsed_ns += elapsed;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, attempted_peak);
  }

  void ResetStats() {
    consecutive_dense_wins_ = 0U;
    stats_.backend_name = std::string(kBackendName);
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
    conversion_attempts_ = 0U;
    conversion_failures_ = 0U;
    conversion_elapsed_ns_ = 0.0;
    conversion_host_staging_bytes_ = 0U;
    conversion_transfer_bytes_ = 0U;
  }

  BackendConfig config_;
  AutoCalibrationModel calibration_;
  std::uint32_t num_qubits_{0U};
  std::uint32_t consecutive_dense_wins_{0U};
  bool initialized_{false};
  BackendStats stats_;
  std::unique_ptr<CudaBackend> sparse_;
  std::unique_ptr<CuStateVecBackend> dense_;
  bool conversion_disabled_due_to_export_cap_{false};
  bool conversion_disabled_due_to_failure_{false};
  std::uint64_t conversion_disable_events_{0U};
  std::uint64_t conversion_attempts_{0U};
  std::uint64_t conversion_failures_{0U};
  double conversion_elapsed_ns_{0.0};
  std::uint64_t conversion_host_staging_bytes_{0U};
  std::uint64_t conversion_transfer_bytes_{0U};
};

CudaCuStateVecAutoBackend::CudaCuStateVecAutoBackend(
    BackendConfig config, AutoCalibrationModel calibration)
    : impl_(std::make_unique<Impl>(std::move(config),
                                   std::move(calibration))) {}

CudaCuStateVecAutoBackend::~CudaCuStateVecAutoBackend() = default;

CudaCuStateVecAutoBackend::CudaCuStateVecAutoBackend(
    CudaCuStateVecAutoBackend&&) noexcept = default;

CudaCuStateVecAutoBackend& CudaCuStateVecAutoBackend::operator=(
    CudaCuStateVecAutoBackend&&) noexcept = default;

void CudaCuStateVecAutoBackend::
    SetPostImportConversionFailureForTesting(bool enabled) noexcept {
  g_fail_post_import_for_testing.store(enabled, std::memory_order_relaxed);
}

std::string_view CudaCuStateVecAutoBackend::name() const noexcept {
  return impl_ == nullptr ? kBackendName : impl_->name();
}

Precision CudaCuStateVecAutoBackend::precision() const noexcept {
  return impl_ == nullptr ? Precision::kFp64 : impl_->precision();
}

std::uint32_t CudaCuStateVecAutoBackend::num_qubits() const noexcept {
  return impl_ == nullptr ? 0U : impl_->num_qubits();
}

void CudaCuStateVecAutoBackend::Initialize(std::uint32_t num_qubits) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  impl_->Initialize(num_qubits);
}

void CudaCuStateVecAutoBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  impl_->ImportState(state);
}

void CudaCuStateVecAutoBackend::ApplyGate(const Gate& gate) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  impl_->ApplyGate(gate);
}

void CudaCuStateVecAutoBackend::Finalize() {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  impl_->Finalize();
}

std::complex<double> CudaCuStateVecAutoBackend::Amplitude(
    std::uint64_t index) const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  return impl_->Amplitude(index);
}

std::vector<std::complex<double>>
CudaCuStateVecAutoBackend::ExportState() const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  return impl_->ExportState();
}

std::vector<std::uint64_t> CudaCuStateVecAutoBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from CUDA/cuStateVec auto backend");
  }
  return impl_->Sample(count, seed);
}

const BackendStats& CudaCuStateVecAutoBackend::stats() const noexcept {
  if (impl_ != nullptr) {
    return impl_->stats();
  }
  static const BackendStats moved_from_stats = [] {
    BackendStats result;
    result.backend_name = std::string(kBackendName);
    result.structural_zero_authority =
        StructuralZeroAuthority::kExactCandidatePayloadWitness;
    return result;
  }();
  return moved_from_stats;
}

bool CudaCuStateVecAutoBackend::using_dense_backend() const noexcept {
  return impl_ != nullptr && impl_->using_dense_backend();
}

bool CudaCuStateVecAutoBackend::
    conversion_disabled_due_to_export_cap() const noexcept {
  return impl_ != nullptr && impl_->disabled_export_cap();
}

bool CudaCuStateVecAutoBackend::
    conversion_disabled_due_to_failure() const noexcept {
  return impl_ != nullptr && impl_->disabled_failure();
}

std::string_view
CudaCuStateVecAutoBackend::conversion_disabled_reason() const noexcept {
  return impl_ == nullptr ? std::string_view{} : impl_->disabled_reason();
}

std::uint64_t
CudaCuStateVecAutoBackend::conversion_disable_events() const noexcept {
  return impl_ == nullptr ? 0U : impl_->disable_events();
}

std::uint64_t
CudaCuStateVecAutoBackend::conversion_attempts() const noexcept {
  return impl_ == nullptr ? 0U : impl_->conversion_attempts();
}

std::uint64_t
CudaCuStateVecAutoBackend::conversion_failures() const noexcept {
  return impl_ == nullptr ? 0U : impl_->conversion_failures();
}

double CudaCuStateVecAutoBackend::conversion_elapsed_ns() const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->conversion_elapsed_ns();
}

std::uint64_t
CudaCuStateVecAutoBackend::conversion_host_staging_bytes() const noexcept {
  return impl_ == nullptr ? 0U : impl_->host_staging_bytes();
}

std::uint64_t
CudaCuStateVecAutoBackend::conversion_transfer_bytes() const noexcept {
  return impl_ == nullptr ? 0U : impl_->transfer_bytes();
}

}  // namespace sparseq
