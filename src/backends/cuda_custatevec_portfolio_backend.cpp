#include "sparseq/cuda_custatevec_portfolio_backend.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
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
#include <system_error>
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

constexpr std::string_view kBackendName =
    "auto_cuda_cuquantum_portfolio";
constexpr std::string_view kCalibrationTimingScope =
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize";
constexpr std::string_view kNoFinitenessPrecondition = "none";
constexpr std::string_view kKnownFinitePrecondition =
    "known_finite_certificate";
constexpr std::string_view kRuntimeScanIncludedPrecondition =
    "runtime_scan_included";
constexpr std::uint32_t kRequiredDenseWinStreak = 3U;
constexpr std::string_view kCostClassPrefix =
    "sparseq-cost-class-v1:";
std::atomic<bool> g_fail_post_import_for_testing{false};

[[nodiscard]] bool IsSupportedAlgebraClass(
    std::string_view algebra_class) noexcept {
  return algebra_class == "signed_monomial" ||
         algebra_class == "general_diagonal" ||
         algebra_class == "general_monomial" ||
         algebra_class == "mixing";
}

[[nodiscard]] std::uint32_t ParseCanonicalQubit(
    std::string_view token, std::uint32_t num_qubits,
    std::string_view field_name) {
  if (token.empty()) {
    throw std::invalid_argument(
        "portfolio " + std::string(field_name) +
        " contains an empty qubit");
  }
  std::uint32_t qubit = 0U;
  const auto [end, error] =
      std::from_chars(token.data(), token.data() + token.size(), qubit);
  if (error != std::errc{} || end != token.data() + token.size() ||
      qubit >= num_qubits ||
      (token.size() > 1U && token.front() == '0')) {
    throw std::invalid_argument(
        "portfolio " + std::string(field_name) +
        " is not a canonical in-range qubit sequence");
  }
  return qubit;
}

[[nodiscard]] std::vector<std::uint32_t> ParseTargetQubits(
    const AutoCalibrationDomain& domain) {
  if (domain.gate_arity == 0U || domain.gate_arity > 2U) {
    throw std::invalid_argument(
        "portfolio cost class requires gate arity one or two");
  }
  std::vector<std::uint32_t> targets;
  std::size_t begin = 0U;
  while (begin <= domain.target_signature.size()) {
    const std::size_t separator =
        domain.target_signature.find(',', begin);
    const std::size_t end =
        separator == std::string::npos
            ? domain.target_signature.size()
            : separator;
    const std::uint32_t target = ParseCanonicalQubit(
        std::string_view(domain.target_signature).substr(
            begin, end - begin),
        domain.num_qubits, "target_signature");
    if (std::find(targets.begin(), targets.end(), target) !=
        targets.end()) {
      throw std::invalid_argument(
          "portfolio target_signature contains a duplicate target");
    }
    targets.push_back(target);
    if (separator == std::string::npos) {
      break;
    }
    begin = separator + 1U;
  }
  if (targets.size() != domain.gate_arity || targets.empty() ||
      targets.front() != domain.target) {
    throw std::invalid_argument(
        "portfolio target_signature does not match arity/target");
  }
  return targets;
}

[[nodiscard]] std::vector<std::uint32_t> ParseControlQubits(
    const AutoCalibrationDomain& domain,
    const std::vector<std::uint32_t>& targets) {
  if (domain.control_count == 0U) {
    if (domain.control_signature != "none") {
      throw std::invalid_argument(
          "portfolio zero-control domain requires signature none");
    }
    return {};
  }
  std::vector<std::uint32_t> controls;
  std::size_t begin = 0U;
  while (begin <= domain.control_signature.size()) {
    const std::size_t separator =
        domain.control_signature.find(',', begin);
    const std::size_t end =
        separator == std::string::npos
            ? domain.control_signature.size()
            : separator;
    const std::string_view entry =
        std::string_view(domain.control_signature).substr(
            begin, end - begin);
    const std::size_t equals = entry.find('=');
    if (equals == std::string_view::npos ||
        equals + 2U != entry.size() ||
        (entry.back() != '0' && entry.back() != '1')) {
      throw std::invalid_argument(
          "portfolio control_signature is not canonical");
    }
    const std::uint32_t control = ParseCanonicalQubit(
        entry.substr(0U, equals), domain.num_qubits,
        "control_signature");
    if (std::find(controls.begin(), controls.end(), control) !=
            controls.end() ||
        std::find(targets.begin(), targets.end(), control) !=
            targets.end()) {
      throw std::invalid_argument(
          "portfolio control_signature contains a duplicate or "
          "target-overlapping control");
    }
    controls.push_back(control);
    if (separator == std::string::npos) {
      break;
    }
    begin = separator + 1U;
  }
  if (controls.size() != domain.control_count) {
    throw std::invalid_argument(
        "portfolio control_signature does not match control_count");
  }
  return controls;
}

template <typename QubitRange>
[[nodiscard]] std::string LocalityPattern(
    const QubitRange& qubits, std::uint32_t block_bits) {
  std::string pattern;
  pattern.reserve(qubits.size());
  for (const auto& qubit : qubits) {
    pattern.push_back(qubit < block_bits ? 'I' : 'E');
  }
  return pattern;
}

[[nodiscard]] std::string MakeCostClassKey(
    std::uint32_t block_bits, std::string_view algebra_class,
    std::size_t arity, std::string_view target_pattern,
    std::size_t control_count, std::string_view control_pattern) {
  if (!IsSupportedAlgebraClass(algebra_class)) {
    throw std::invalid_argument(
        "portfolio cost class has unsupported algebra_class");
  }
  return std::string(kCostClassPrefix) +
         "b=" + std::to_string(block_bits) +
         "|a=" + std::string(algebra_class) +
         "|r=" + std::to_string(arity) +
         "|t=" + std::string(target_pattern) +
         "|c=" + std::to_string(control_count) +
         "|u=" +
         (control_pattern.empty() ? "none"
                                  : std::string(control_pattern));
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

void AddPrediction(double value, double& accumulator) noexcept {
  const double maximum = std::numeric_limits<double>::max();
  if (!std::isfinite(value) || value < 0.0 ||
      accumulator > maximum - value) {
    accumulator = maximum;
    return;
  }
  accumulator += value;
}

[[nodiscard]] bool TryAddPrediction(double value,
                                    double& accumulator) noexcept {
  const double maximum = std::numeric_limits<double>::max();
  if (!std::isfinite(value) || value < 0.0 ||
      accumulator > maximum - value) {
    return false;
  }
  accumulator += value;
  return true;
}

[[nodiscard]] double ElapsedNs(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end) noexcept {
  return std::chrono::duration<double, std::nano>(end - start).count();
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
        "CUDA/cuStateVec portfolio calibration requires provenance field " +
        std::string(field_name));
  }
  return *value;
}

[[nodiscard]] const std::string& RequireNonemptyOptional(
    const std::optional<std::string>& value, std::string_view field_name) {
  const std::string& result = RequireOptional(value, field_name);
  if (result.empty()) {
    throw std::invalid_argument(
        "CUDA/cuStateVec portfolio calibration requires non-empty "
        "provenance field " +
        std::string(field_name));
  }
  return result;
}

template <typename Value>
void ValidateExpected(const Value& expected, const Value& actual,
                      std::string_view field_name) {
  if (expected != actual) {
    throw std::invalid_argument("CUDA/cuStateVec portfolio calibration " +
                                std::string(field_name) +
                                " does not match the runtime");
  }
}

void ValidateCurvePoints(const AutoCalibrationModel& model) {
  if (model.points.empty()) {
    throw std::invalid_argument(
        "CUDA/cuStateVec portfolio curve requires calibration points");
  }
  double previous_ratio = -1.0;
  for (const CalibrationPoint& point : model.points) {
    if (!std::isfinite(point.active_block_ratio) ||
        point.active_block_ratio < 0.0 ||
        point.active_block_ratio > 1.0) {
      throw std::invalid_argument(
          "portfolio active-block ratios must be finite values in [0, 1]");
    }
    if (point.active_block_ratio <= previous_ratio) {
      throw std::invalid_argument(
          "portfolio active-block ratios must be strictly increasing");
    }
    if (!std::isfinite(point.sparse_gate_ns) ||
        !std::isfinite(point.dense_gate_ns) ||
        point.sparse_gate_ns < 0.0 || point.dense_gate_ns < 0.0) {
      throw std::invalid_argument(
          "portfolio gate latencies must be finite and non-negative");
    }
    previous_ratio = point.active_block_ratio;
  }
}

void ValidateCompleteCommonDomain(const AutoCalibrationDomain& domain) {
  if (domain.precision != Precision::kFp32 &&
      domain.precision != Precision::kFp64) {
    throw std::invalid_argument(
        "portfolio calibration precision is invalid");
  }
  if (domain.num_qubits == 0U || domain.num_qubits >= 63U ||
      domain.block_bits > domain.num_qubits) {
    throw std::invalid_argument(
        "portfolio calibration state geometry is invalid");
  }
  if (domain.sparse_backend != "block_sparse_cuda" ||
      domain.dense_backend != "dense_cuquantum") {
    throw std::invalid_argument(
        "portfolio calibration backend pair must be "
        "block_sparse_cuda->dense_cuquantum");
  }

  static_cast<void>(
      RequireNonemptyOptional(domain.device_name, "device_name"));
  static_cast<void>(
      RequireNonemptyOptional(domain.hostname, "hostname"));
  static_cast<void>(RequireNonemptyOptional(
      domain.compute_capability, "compute_capability"));
  static_cast<void>(RequireNonemptyOptional(
      domain.compiled_cuda_architectures,
      "compiled_cuda_architectures"));
  const std::uint32_t runtime_version =
      RequireOptional(domain.cuda_runtime_version,
                      "cuda_runtime_version");
  const std::uint32_t driver_version =
      RequireOptional(domain.cuda_driver_version,
                      "cuda_driver_version");
  if (runtime_version == 0U || driver_version == 0U) {
    throw std::invalid_argument(
        "portfolio calibration CUDA versions must be nonzero");
  }
  static_cast<void>(
      RequireNonemptyOptional(domain.power_profile, "power_profile"));
  static_cast<void>(
      RequireNonemptyOptional(domain.timing_scope, "timing_scope"));
  static_cast<void>(RequireNonemptyOptional(domain.git_sha, "git_sha"));
  static_cast<void>(RequireNonemptyOptional(domain.version, "version"));
  static_cast<void>(RequireNonemptyOptional(domain.compiler, "compiler"));
  static_cast<void>(
      RequireNonemptyOptional(domain.build_type, "build_type"));
  static_cast<void>(
      RequireNonemptyOptional(domain.build_flags, "build_flags"));
  static_cast<void>(RequireOptional(domain.gate_trace_preallocated,
                                    "gate_trace_preallocated"));
  static_cast<void>(RequireOptional(domain.certified_support_fast_path,
                                    "certified_support_fast_path"));
  static_cast<void>(RequireOptional(
      domain.internal_all_active_direct_commit,
      "internal_all_active_direct_commit"));
  static_cast<void>(RequireOptional(
      domain.external_all_active_direct_commit,
      "external_all_active_direct_commit"));
  static_cast<void>(RequireOptional(
      domain.external_diagonal_support_fast_path,
      "external_diagonal_support_fast_path"));
  static_cast<void>(RequireOptional(domain.trace_orbit_activity,
                                    "trace_orbit_activity"));
  static_cast<void>(RequireOptional(domain.deferred_monomial_epoch,
                                    "deferred_monomial_epoch"));
  static_cast<void>(RequireOptional(domain.affine_phase_compiler,
                                    "affine_phase_compiler"));
  static_cast<void>(RequireOptional(domain.block_phase_frame,
                                    "block_phase_frame"));
  static_cast<void>(RequireOptional(domain.active_id_orbit_planner,
                                    "active_id_orbit_planner"));
  static_cast<void>(RequireOptional(
      domain.sorted_inverse_publication_fast_path,
      "sorted_inverse_publication_fast_path"));
  static_cast<void>(RequireOptional(domain.gate_scratch_reuse,
                                    "gate_scratch_reuse"));
  static_cast<void>(RequireOptional(domain.zero_estimator_shadow,
                                    "zero_estimator_shadow"));
  static_cast<void>(RequireOptional(
      domain.max_deferred_monomial_actions,
      "max_deferred_monomial_actions"));
}

void ValidateCompleteGateDomain(const AutoCalibrationDomain& domain) {
  ValidateCompleteCommonDomain(domain);
  if (domain.gate_name.empty() || domain.gate_arity == 0U ||
      domain.gate_arity > 2U ||
      domain.gate_arity > domain.num_qubits ||
      domain.target >= domain.num_qubits ||
      domain.control_count >
          domain.num_qubits - domain.gate_arity ||
      domain.target_signature.empty() ||
      domain.control_signature.empty() ||
      domain.algebra_class.empty() ||
      domain.gate_semantic_digest.empty()) {
    throw std::invalid_argument(
        "portfolio curve requires complete gate semantics");
  }
  const std::string finiteness_precondition =
      RequireNonemptyOptional(domain.finiteness_precondition,
                              "finiteness_precondition");
  if (finiteness_precondition != kNoFinitenessPrecondition &&
      finiteness_precondition != kKnownFinitePrecondition &&
      finiteness_precondition != kRuntimeScanIncludedPrecondition) {
    throw std::invalid_argument(
        "portfolio curve has an unsupported finiteness_precondition");
  }
}

void ValidateSameCommonDomain(const AutoCalibrationDomain& reference,
                              const AutoCalibrationDomain& candidate) {
  const auto require_same = [](bool same, std::string_view field) {
    if (!same) {
      throw std::invalid_argument(
          "portfolio curves have different geometry/policy/provenance field " +
          std::string(field));
    }
  };
  require_same(reference.precision == candidate.precision, "precision");
  require_same(reference.num_qubits == candidate.num_qubits,
               "num_qubits");
  require_same(reference.block_bits == candidate.block_bits,
               "block_bits");
  require_same(reference.sparse_backend == candidate.sparse_backend,
               "sparse_backend");
  require_same(reference.dense_backend == candidate.dense_backend,
               "dense_backend");
  require_same(reference.device_name == candidate.device_name,
               "device_name");
  require_same(reference.hostname == candidate.hostname, "hostname");
  require_same(reference.compute_capability ==
                   candidate.compute_capability,
               "compute_capability");
  require_same(reference.compiled_cuda_architectures ==
                   candidate.compiled_cuda_architectures,
               "compiled_cuda_architectures");
  require_same(reference.cuda_runtime_version ==
                   candidate.cuda_runtime_version,
               "cuda_runtime_version");
  require_same(reference.cuda_driver_version ==
                   candidate.cuda_driver_version,
               "cuda_driver_version");
  require_same(reference.power_profile == candidate.power_profile,
               "power_profile");
  require_same(reference.timing_scope == candidate.timing_scope,
               "timing_scope");
  require_same(reference.git_sha == candidate.git_sha, "git_sha");
  require_same(reference.version == candidate.version, "version");
  require_same(reference.compiler == candidate.compiler, "compiler");
  require_same(reference.build_type == candidate.build_type,
               "build_type");
  require_same(reference.build_flags == candidate.build_flags,
               "build_flags");
  require_same(reference.gate_trace_preallocated ==
                   candidate.gate_trace_preallocated,
               "gate_trace_preallocated");
  require_same(reference.certified_support_fast_path ==
                   candidate.certified_support_fast_path,
               "certified_support_fast_path");
  require_same(reference.internal_all_active_direct_commit ==
                   candidate.internal_all_active_direct_commit,
               "internal_all_active_direct_commit");
  require_same(reference.external_all_active_direct_commit ==
                   candidate.external_all_active_direct_commit,
               "external_all_active_direct_commit");
  require_same(
      reference.external_diagonal_support_fast_path ==
          candidate.external_diagonal_support_fast_path,
      "external_diagonal_support_fast_path");
  require_same(reference.trace_orbit_activity ==
                   candidate.trace_orbit_activity,
               "trace_orbit_activity");
  require_same(reference.deferred_monomial_epoch ==
                   candidate.deferred_monomial_epoch,
               "deferred_monomial_epoch");
  require_same(reference.affine_phase_compiler ==
                   candidate.affine_phase_compiler,
               "affine_phase_compiler");
  require_same(reference.block_phase_frame ==
                   candidate.block_phase_frame,
               "block_phase_frame");
  require_same(reference.active_id_orbit_planner ==
                   candidate.active_id_orbit_planner,
               "active_id_orbit_planner");
  require_same(
      reference.sorted_inverse_publication_fast_path ==
          candidate.sorted_inverse_publication_fast_path,
      "sorted_inverse_publication_fast_path");
  require_same(reference.gate_scratch_reuse ==
                   candidate.gate_scratch_reuse,
               "gate_scratch_reuse");
  require_same(reference.zero_estimator_shadow ==
                   candidate.zero_estimator_shadow,
               "zero_estimator_shadow");
  require_same(reference.max_deferred_monomial_actions ==
                   candidate.max_deferred_monomial_actions,
               "max_deferred_monomial_actions");
}

void ValidateRuntimeDomain(const AutoCalibrationDomain& domain,
                           const BackendConfig& config,
                           std::uint32_t num_qubits) {
  if (std::string_view(SPARSEQ_CUDA_ARCHITECTURES) == "unknown" ||
      std::string_view(SPARSEQ_GIT_SHA) == "unknown" ||
      std::string_view(SPARSEQ_VERSION) == "unknown" ||
      std::string_view(SPARSEQ_CUDA_BUILD_FINGERPRINT) == "unknown" ||
      std::string_view(SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT) ==
          "unknown") {
    throw std::invalid_argument(
        "CUDA/cuStateVec portfolio requires a provenance-enabled build");
  }
  const std::uint32_t effective_block_bits =
      std::min(config.block_bits, num_qubits);
  ValidateExpected(domain.precision, config.precision, "precision");
  ValidateExpected(domain.num_qubits, num_qubits, "num_qubits");
  ValidateExpected(domain.block_bits, effective_block_bits,
                   "block_bits");
  ValidateExpected(domain.sparse_backend,
                   std::string("block_sparse_cuda"),
                   "sparse_backend");
  ValidateExpected(domain.dense_backend,
                   std::string("dense_cuquantum"),
                   "dense_backend");

  ValidateExpected(
      RequireOptional(domain.gate_trace_preallocated,
                      "gate_trace_preallocated"),
      config.gate_trace_reserve != 0U, "gate_trace_preallocated");
  ValidateExpected(
      RequireOptional(domain.certified_support_fast_path,
                      "certified_support_fast_path"),
      config.enable_certified_support_fast_path,
      "certified_support_fast_path");
  ValidateExpected(
      RequireOptional(domain.internal_all_active_direct_commit,
                      "internal_all_active_direct_commit"),
      config.enable_internal_all_active_direct_commit,
      "internal_all_active_direct_commit");
  ValidateExpected(
      RequireOptional(domain.external_all_active_direct_commit,
                      "external_all_active_direct_commit"),
      config.enable_external_all_active_direct_commit,
      "external_all_active_direct_commit");
  ValidateExpected(
      RequireOptional(
          domain.external_diagonal_support_fast_path,
          "external_diagonal_support_fast_path"),
      config.enable_external_diagonal_support_fast_path,
      "external_diagonal_support_fast_path");
  ValidateExpected(
      RequireOptional(domain.trace_orbit_activity,
                      "trace_orbit_activity"),
      config.trace_orbit_activity, "trace_orbit_activity");
  ValidateExpected(
      RequireOptional(domain.deferred_monomial_epoch,
                      "deferred_monomial_epoch"),
      config.enable_deferred_monomial_epoch,
      "deferred_monomial_epoch");
  ValidateExpected(
      RequireOptional(domain.affine_phase_compiler,
                      "affine_phase_compiler"),
      config.enable_affine_phase_compiler, "affine_phase_compiler");
  ValidateExpected(
      RequireOptional(domain.block_phase_frame, "block_phase_frame"),
      config.enable_block_phase_frame, "block_phase_frame");
  ValidateExpected(
      RequireOptional(domain.active_id_orbit_planner,
                      "active_id_orbit_planner"),
      config.enable_active_id_orbit_planner,
      "active_id_orbit_planner");
  ValidateExpected(
      RequireOptional(
          domain.sorted_inverse_publication_fast_path,
          "sorted_inverse_publication_fast_path"),
      config.enable_sorted_inverse_publication_fast_path,
      "sorted_inverse_publication_fast_path");
  ValidateExpected(
      RequireOptional(domain.gate_scratch_reuse, "gate_scratch_reuse"),
      config.enable_gate_scratch_reuse, "gate_scratch_reuse");
  ValidateExpected(
      RequireOptional(domain.zero_estimator_shadow,
                      "zero_estimator_shadow"),
      config.enable_zero_estimator_shadow, "zero_estimator_shadow");
  ValidateExpected(
      RequireOptional(domain.max_deferred_monomial_actions,
                      "max_deferred_monomial_actions"),
      config.max_deferred_monomial_actions,
      "max_deferred_monomial_actions");

  const cudaDeviceProp properties = CurrentDeviceProperties();
  ValidateExpected(
      RequireNonemptyOptional(domain.device_name, "device_name"),
      std::string(properties.name), "device_name");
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
      std::string(SPARSEQ_CUDA_ARCHITECTURES),
      "compiled_cuda_architectures");
  ValidateExpected(
      RequireOptional(domain.cuda_runtime_version,
                      "cuda_runtime_version"),
      RuntimeCudaVersion(), "cuda_runtime_version");
  ValidateExpected(
      RequireOptional(domain.cuda_driver_version,
                      "cuda_driver_version"),
      DriverCudaVersion(), "cuda_driver_version");
  const std::string power_profile = RuntimePowerProfile();
  if (power_profile == "unknown") {
    throw std::invalid_argument(
        "CUDA/cuStateVec portfolio requires SPARSEQ_POWER_PROFILE");
  }
  ValidateExpected(
      RequireNonemptyOptional(domain.power_profile, "power_profile"),
      power_profile, "power_profile");
  ValidateExpected(
      RequireNonemptyOptional(domain.timing_scope, "timing_scope"),
      std::string(kCalibrationTimingScope), "timing_scope");
  ValidateExpected(
      RequireNonemptyOptional(domain.git_sha, "git_sha"),
      std::string(SPARSEQ_GIT_SHA), "git_sha");
  ValidateExpected(
      RequireNonemptyOptional(domain.version, "version"),
      std::string(SPARSEQ_VERSION), "version");
  ValidateExpected(
      RequireNonemptyOptional(domain.compiler, "compiler"),
      std::string(__VERSION__), "compiler");
  ValidateExpected(
      RequireNonemptyOptional(domain.build_type, "build_type"),
      RuntimeBuildType(), "build_type");
  ValidateExpected(
      RequireNonemptyOptional(domain.build_flags, "build_flags"),
      RuntimeBuildFlags(), "build_flags");
}

[[nodiscard]] bool GateMatchesFinitenessDomain(
    const Gate& gate, const AutoCalibrationDomain& domain,
    const BackendConfig& config,
    std::uint32_t effective_block_bits,
    bool finite_state_certificate) {
  const bool requires_finite =
      GateRequiresFiniteCertificateForExternalDiagonal(
          gate, config, effective_block_bits);
  const bool matches_finiteness =
      domain.finiteness_precondition.has_value() &&
      ((!requires_finite &&
        *domain.finiteness_precondition == kNoFinitenessPrecondition) ||
       (requires_finite &&
        (*domain.finiteness_precondition ==
             kRuntimeScanIncludedPrecondition ||
         (*domain.finiteness_precondition == kKnownFinitePrecondition &&
          finite_state_certificate))));
  return matches_finiteness;
}

[[nodiscard]] std::optional<CalibrationPoint> PredictInDomain(
    const AutoCalibrationModel& model, double active_block_ratio) noexcept {
  const auto& points = model.points;
  if (!std::isfinite(active_block_ratio) || points.empty() ||
      active_block_ratio < points.front().active_block_ratio ||
      active_block_ratio > points.back().active_block_ratio) {
    return std::nullopt;
  }
  if (points.size() == 1U ||
      active_block_ratio == points.front().active_block_ratio) {
    return CalibrationPoint{active_block_ratio,
                            points.front().sparse_gate_ns,
                            points.front().dense_gate_ns};
  }
  if (active_block_ratio == points.back().active_block_ratio) {
    return CalibrationPoint{active_block_ratio,
                            points.back().sparse_gate_ns,
                            points.back().dense_gate_ns};
  }
  const auto upper = std::upper_bound(
      points.begin(), points.end(), active_block_ratio,
      [](double value, const CalibrationPoint& point) {
        return value < point.active_block_ratio;
      });
  if (upper == points.begin() || upper == points.end()) {
    return std::nullopt;
  }
  const auto lower = upper - 1;
  const double width =
      upper->active_block_ratio - lower->active_block_ratio;
  const double position =
      (active_block_ratio - lower->active_block_ratio) / width;
  return CalibrationPoint{
      active_block_ratio,
      lower->sparse_gate_ns +
          position *
              (upper->sparse_gate_ns - lower->sparse_gate_ns),
      lower->dense_gate_ns +
          position *
              (upper->dense_gate_ns - lower->dense_gate_ns),
  };
}

void PrepareDecisionAppend(PortfolioSelectorTelemetry& telemetry) {
  if (telemetry.decisions.size() < telemetry.decisions.capacity()) {
    return;
  }
  const std::size_t current = telemetry.decisions.capacity();
  const std::size_t maximum =
      std::numeric_limits<std::size_t>::max();
  const std::size_t next =
      current == 0U
          ? 1U
          : (current > maximum / 2U ? maximum : current * 2U);
  if (next == current) {
    throw std::length_error(
        "portfolio decision telemetry capacity exhausted");
  }
  telemetry.decisions.reserve(next);
}

// The destination's gate_name is allocated before the child mutates state.
// All remaining GateTrace fields are scalar and can be copied without
// introducing an allocation failure after a committed child gate.
void CopyTraceScalars(const GateTrace& source,
                      GateTrace& destination) noexcept {
  destination.gate_index = source.gate_index;
  destination.candidate_orbits = source.candidate_orbits;
  destination.candidate_blocks = source.candidate_blocks;
  destination.eligible_orbits = source.eligible_orbits;
  destination.skipped_zero_orbits = source.skipped_zero_orbits;
  destination.input_active_blocks = source.input_active_blocks;
  destination.active_blocks = source.active_blocks;
  destination.nonzero_amplitudes = source.nonzero_amplitudes;
  destination.allocated_bytes = source.allocated_bytes;
  destination.elapsed_ns = source.elapsed_ns;
  destination.support_proof = source.support_proof;
  destination.data_motion = source.data_motion;
  destination.orbit_activity_traced = source.orbit_activity_traced;
  destination.payload_stationary = source.payload_stationary;
  destination.payload_traffic_exact = source.payload_traffic_exact;
  destination.directory_materialized = source.directory_materialized;
  destination.phase_frame_materialized = source.phase_frame_materialized;
  destination.finiteness_certificate_scanned =
      source.finiteness_certificate_scanned;
  destination.metadata_program_flushed =
      source.metadata_program_flushed;
  destination.payload_bytes_read = source.payload_bytes_read;
  destination.payload_bytes_written = source.payload_bytes_written;
  destination.metadata_bytes_read = source.metadata_bytes_read;
  destination.metadata_bytes_written = source.metadata_bytes_written;
  destination.metadata_epoch_depth = source.metadata_epoch_depth;
  destination.metadata_program_actions_pending =
      source.metadata_program_actions_pending;
  destination.metadata_program_actions_flushed =
      source.metadata_program_actions_flushed;
  destination.estimator_authority = source.estimator_authority;
  destination.zero_estimator_prediction_valid =
      source.zero_estimator_prediction_valid;
  destination.zero_estimator_observation_valid =
      source.zero_estimator_observation_valid;
  destination.predicted_candidate_zero_block_ratio =
      source.predicted_candidate_zero_block_ratio;
  destination.observed_candidate_zero_block_ratio =
      source.observed_candidate_zero_block_ratio;
  destination.estimator_model_maturity =
      source.estimator_model_maturity;
  destination.zero_estimator_elapsed_ns =
      source.zero_estimator_elapsed_ns;
  destination.zero_estimator_observations =
      source.zero_estimator_observations;
  destination.structural_zero_authority =
      source.structural_zero_authority;
  destination.structural_zero_decisions =
      source.structural_zero_decisions;
  destination.structural_false_zero_events =
      source.structural_false_zero_events;
  destination.sparse_inverse_radix_sort_builds =
      source.sparse_inverse_radix_sort_builds;
  destination.sparse_inverse_sorted_validation_builds =
      source.sparse_inverse_sorted_validation_builds;
  destination.external_all_active_direct_commits =
      source.external_all_active_direct_commits;
  destination.external_diagonal_support_fast_path_commits =
      source.external_diagonal_support_fast_path_commits;
}

struct ConversionGeometry {
  std::uint64_t exported_payload_bytes{};
  std::uint64_t exported_index_bytes{};
  std::uint64_t exported_phase_bytes{};
  std::uint64_t dense_payload_bytes{};
  std::uint64_t host_state_bytes{};
};

struct HorizonPrediction {
  bool valid{};
  std::uint64_t remaining_gates{};
  std::uint64_t covered_gates{};
  double fixed_sparse_ns{};
  double fixed_vendor_gate_ns{};
};

}  // namespace

std::string PortfolioCostClassKey(
    const Gate& gate, std::uint32_t effective_block_bits) {
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    throw std::invalid_argument(
        "portfolio cost class requires gate arity one or two");
  }
  for (std::size_t index = 0U; index < gate.targets.size(); ++index) {
    const auto current =
        gate.targets.begin() +
        static_cast<std::ptrdiff_t>(index);
    if (std::find(
            gate.targets.begin(), current,
            gate.targets[index]) != current) {
      throw std::invalid_argument(
          "portfolio cost class gate contains a duplicate target");
    }
  }
  std::vector<std::uint32_t> controls;
  controls.reserve(gate.controls.size());
  for (const Control& control : gate.controls) {
    if (std::find(controls.begin(), controls.end(), control.qubit) !=
            controls.end() ||
        std::find(
            gate.targets.begin(), gate.targets.end(), control.qubit) !=
            gate.targets.end()) {
      throw std::invalid_argument(
          "portfolio cost class gate contains a duplicate or "
          "target-overlapping control");
    }
    controls.push_back(control.qubit);
  }
  return MakeCostClassKey(
      effective_block_bits, GateAlgebraClass(gate),
      gate.targets.size(),
      LocalityPattern(gate.targets, effective_block_bits),
      gate.controls.size(),
      LocalityPattern(controls, effective_block_bits));
}

std::string PortfolioCostClassKey(
    const AutoCalibrationDomain& domain) {
  if (domain.block_bits > domain.num_qubits) {
    throw std::invalid_argument(
        "portfolio cost class has invalid block geometry");
  }
  const std::vector<std::uint32_t> targets =
      ParseTargetQubits(domain);
  const std::vector<std::uint32_t> controls =
      ParseControlQubits(domain, targets);
  return MakeCostClassKey(
      domain.block_bits, domain.algebra_class, targets.size(),
      LocalityPattern(targets, domain.block_bits), controls.size(),
      LocalityPattern(controls, domain.block_bits));
}

double PortfolioSelectorTelemetry::decision_domain_coverage() const noexcept {
  if (sparse_decision_gates == 0U) {
    return 0.0;
  }
  std::uint64_t covered = matched_signature_gates;
  covered = covered > schedule_ood_gates
                ? covered - schedule_ood_gates
                : 0U;
  covered = covered > density_ood_gates
                ? covered - density_ood_gates
                : 0U;
  return static_cast<double>(covered) /
         static_cast<double>(sparse_decision_gates);
}

const char* ToString(PortfolioBackendChoice choice) noexcept {
  switch (choice) {
    case PortfolioBackendChoice::kSparse:
      return "block_sparse_cuda";
    case PortfolioBackendChoice::kVendorDense:
      return "dense_cuquantum";
  }
  return "unknown";
}

const char* ToString(PortfolioDecisionReason reason) noexcept {
  switch (reason) {
    case PortfolioDecisionReason::kDenseResident:
      return "dense_resident";
    case PortfolioDecisionReason::kSignatureOutOfDomain:
      return "signature_ood";
    case PortfolioDecisionReason::kScheduleOutOfDomain:
      return "schedule_ood";
    case PortfolioDecisionReason::kDensityOutOfDomain:
      return "density_ood";
    case PortfolioDecisionReason::kSparsePredictedWinner:
      return "sparse_predicted_winner";
    case PortfolioDecisionReason::kBuildingDenseWinStreak:
      return "building_dense_win_streak";
    case PortfolioDecisionReason::kHorizonOutOfDomain:
      return "horizon_ood";
    case PortfolioDecisionReason::kConversionNotAmortized:
      return "conversion_not_amortized";
    case PortfolioDecisionReason::kConversionDisabled:
      return "conversion_disabled";
    case PortfolioDecisionReason::kConverted:
      return "converted";
    case PortfolioDecisionReason::kConversionFailed:
      return "conversion_failed";
  }
  return "unknown";
}

class CudaCuStateVecPortfolioBackend::Impl {
 public:
  Impl(BackendConfig config,
       CudaCuStateVecPortfolioCalibration calibration)
      : config_(std::move(config)),
        calibration_(std::move(calibration)) {
    ValidatePortfolio();
    const std::size_t reserve =
        std::max(config_.gate_trace_reserve,
                 calibration_.planned_gate_semantic_digests.size());
    stats_.gate_traces.reserve(reserve);
    selector_.decisions.reserve(reserve);
    ResetStats();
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
    EnsureReserved();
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
    EnsureReserved();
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
    ValidateCounterCapacity();
    PrepareGateTraceAppend(stats_);
    PrepareDecisionAppend(selector_);

    GateTrace prepared_trace;
    prepared_trace.gate_name = gate.name;
    PortfolioDecisionTelemetry decision;
    const auto digest_start = std::chrono::steady_clock::now();
    decision.gate_semantic_digest = GateSemanticDigest(gate);
    const std::uint32_t effective_block_bits =
        std::min(config_.block_bits, num_qubits_);
    decision.cost_class_key =
        PortfolioCostClassKey(gate, effective_block_bits);
    const auto curve =
        calibration_.curves.find(decision.cost_class_key);
    const AutoCalibrationModel* matched_model = nullptr;
    const bool finite_state_certificate =
        sparse_ != nullptr &&
        sparse_->has_finite_state_certificate();
    if (curve != calibration_.curves.end() &&
        GateMatchesFinitenessDomain(
            gate, *curve->second.domain, config_,
            effective_block_bits, finite_state_certificate)) {
      matched_model = &curve->second;
    }
    const std::size_t gate_index =
        static_cast<std::size_t>(stats_.gates_applied);
    const auto& plan = calibration_.planned_gate_semantic_digests;
    decision.schedule_matched =
        gate_index < plan.size() &&
        gate_index <
            calibration_.planned_gate_cost_class_keys.size() &&
        plan[gate_index] == decision.gate_semantic_digest &&
        calibration_.planned_gate_cost_class_keys[gate_index] ==
            decision.cost_class_key;
    const auto digest_end = std::chrono::steady_clock::now();
    decision.gate_index = gate_index;
    decision.calibrated_conversion_ns =
        calibration_.conversion.elapsed_ns;
    const double digest_elapsed =
        ElapsedNs(digest_start, digest_end);

    if (dense_ != nullptr) {
      dense_->ApplyGate(gate);
      RecordLatestGate(dense_->stats(), std::move(prepared_trace));
      decision.online_choice =
          PortfolioBackendChoice::kVendorDense;
      decision.reason = PortfolioDecisionReason::kDenseResident;
      decision.selector_elapsed_ns = digest_elapsed;
      AddPrediction(digest_elapsed, selector_.selector_elapsed_ns);
      selector_.decisions.push_back(std::move(decision));
      return;
    }

    sparse_->ApplyGate(gate);
    RecordLatestGate(sparse_->stats(), std::move(prepared_trace));
    ++selector_.sparse_decision_gates;

    const auto selector_start = std::chrono::steady_clock::now();
    EvaluateSparseDecision(matched_model, decision);
    const auto selector_end = std::chrono::steady_clock::now();
    decision.selector_elapsed_ns =
        digest_elapsed + ElapsedNs(selector_start, selector_end);
    AddPrediction(decision.selector_elapsed_ns,
                  selector_.selector_elapsed_ns);

    const bool should_convert = decision.conversion_triggered;
    if (should_convert) {
      ++conversion_attempts_;
      try {
        ConvertToDense();
        decision.online_choice =
            PortfolioBackendChoice::kVendorDense;
        decision.reason = PortfolioDecisionReason::kConverted;
        decision.predicted_online_counterfactual_ns =
            decision.predicted_remaining_fixed_vendor_ns;
      } catch (...) {
        ++conversion_failures_;
        conversion_disabled_due_to_failure_ = true;
        conversion_disable_events_ = 1U;
        consecutive_dense_wins_ = 0U;
        decision.online_choice = PortfolioBackendChoice::kSparse;
        decision.reason =
            PortfolioDecisionReason::kConversionFailed;
        decision.predicted_online_counterfactual_ns =
            decision.predicted_remaining_fixed_sparse_ns;
      }
      decision.predicted_regret_input_ns =
          std::max(
              0.0,
              decision.predicted_online_counterfactual_ns -
                  decision.predicted_remaining_offline_oracle_ns);
    }
    selector_.decisions.push_back(std::move(decision));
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
          "CUDA/cuStateVec portfolio child finalization counters regressed");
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

  [[nodiscard]] const PortfolioSelectorTelemetry& selector() const noexcept {
    return selector_;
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
      throw std::logic_error(
          std::string(operation) +
          " requires an initialized CUDA/cuStateVec portfolio backend");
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

  void EnsureReserved() {
    const std::size_t reserve =
        std::max(config_.gate_trace_reserve,
                 calibration_.planned_gate_semantic_digests.size());
    if (stats_.gate_traces.capacity() < reserve) {
      stats_.gate_traces.reserve(reserve);
    }
    if (selector_.decisions.capacity() < reserve) {
      selector_.decisions.reserve(reserve);
    }
  }

  void ValidateCounterCapacity() const {
    if (stats_.gates_applied ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA/cuStateVec portfolio gate counter overflow");
    }
    const std::uint32_t effective_block_bits =
        std::min(config_.block_bits, num_qubits_);
    const std::uint64_t structural_capacity =
        std::uint64_t{1} << (num_qubits_ - effective_block_bits);
    if (stats_.structural_zero_decisions >
            std::numeric_limits<std::uint64_t>::max() -
                structural_capacity ||
        stats_.structural_false_zero_events >
            std::numeric_limits<std::uint64_t>::max() -
                structural_capacity) {
      throw std::overflow_error(
          "CUDA/cuStateVec portfolio structural-zero counter overflow");
    }
  }

  void ValidatePortfolio() const {
    if (calibration_.curves.empty()) {
      throw std::invalid_argument(
          "CUDA/cuStateVec portfolio requires at least one curve");
    }
    if (calibration_.planned_gate_semantic_digests.empty()) {
      throw std::invalid_argument(
          "CUDA/cuStateVec portfolio requires a finite planned gate horizon");
    }
    if (calibration_.planned_gate_cost_class_keys.size() !=
        calibration_.planned_gate_semantic_digests.size()) {
      throw std::invalid_argument(
          "portfolio planned semantic and cost-class horizons must have "
          "equal length");
    }
    if (!std::isfinite(calibration_.conversion.elapsed_ns) ||
        calibration_.conversion.elapsed_ns <= 0.0) {
      throw std::invalid_argument(
          "portfolio host-staged conversion latency must be finite and "
          "positive");
    }
    if (calibration_.conversion.artifact_digest.empty()) {
      throw std::invalid_argument(
          "portfolio conversion calibration requires an artifact digest");
    }
    for (std::size_t index = 0U;
         index < calibration_.planned_gate_semantic_digests.size();
         ++index) {
      const std::string& digest =
          calibration_.planned_gate_semantic_digests[index];
      const std::string& cost_class_key =
          calibration_.planned_gate_cost_class_keys[index];
      if (digest.empty()) {
        throw std::invalid_argument(
            "portfolio planned gate digests must be non-empty");
      }
      if (cost_class_key.empty()) {
        throw std::invalid_argument(
            "portfolio planned gate cost-class keys must be non-empty");
      }
      if (!calibration_.curves.contains(cost_class_key)) {
        throw std::invalid_argument(
            "portfolio planned horizon contains an uncovered cost class");
      }
    }

    const AutoCalibrationDomain* common = nullptr;
    for (const auto& [cost_class_key, model] : calibration_.curves) {
      if (cost_class_key.empty() || !model.domain.has_value()) {
        throw std::invalid_argument(
            "portfolio curves require a cost-class key and complete domain");
      }
      ValidateCurvePoints(model);
      ValidateCompleteGateDomain(*model.domain);
      if (cost_class_key != PortfolioCostClassKey(*model.domain)) {
        throw std::invalid_argument(
            "portfolio curve key does not match its cost class");
      }
      if (common == nullptr) {
        common = &*model.domain;
      } else {
        ValidateSameCommonDomain(*common, *model.domain);
      }
    }
    if (common == nullptr) {
      throw std::logic_error("portfolio common domain was not established");
    }
    ValidateCompleteCommonDomain(calibration_.conversion.domain);
    ValidateSameCommonDomain(*common, calibration_.conversion.domain);
  }

  void ValidateDomainForInitialization(std::uint32_t num_qubits) const {
    const AutoCalibrationDomain& common =
        *calibration_.curves.begin()->second.domain;
    ValidateRuntimeDomain(common, config_, num_qubits);
  }

  [[nodiscard]] HorizonPrediction EvaluateHorizon(
      std::size_t gate_index, double active_block_ratio) const noexcept {
    HorizonPrediction result;
    const auto& plan = calibration_.planned_gate_cost_class_keys;
    if (gate_index >= plan.size()) {
      return result;
    }
    const std::size_t remaining = plan.size() - gate_index - 1U;
    result.remaining_gates =
        remaining > std::numeric_limits<std::uint64_t>::max()
            ? std::numeric_limits<std::uint64_t>::max()
            : static_cast<std::uint64_t>(remaining);
    for (std::size_t index = gate_index + 1U;
         index < plan.size(); ++index) {
      const auto curve = calibration_.curves.find(plan[index]);
      if (curve == calibration_.curves.end()) {
        return result;
      }
      const std::optional<CalibrationPoint> prediction =
          PredictInDomain(curve->second, active_block_ratio);
      if (!prediction.has_value() ||
          !TryAddPrediction(prediction->sparse_gate_ns,
                            result.fixed_sparse_ns) ||
          !TryAddPrediction(prediction->dense_gate_ns,
                            result.fixed_vendor_gate_ns)) {
        return result;
      }
      ++result.covered_gates;
    }
    result.valid = result.covered_gates == result.remaining_gates;
    return result;
  }

  void FillHorizonTelemetry(
      const HorizonPrediction& horizon,
      PortfolioDecisionTelemetry& decision) const noexcept {
    decision.remaining_gates = horizon.remaining_gates;
    decision.horizon_covered_gates = horizon.covered_gates;
    decision.horizon_in_domain = horizon.valid;
    decision.predicted_remaining_fixed_sparse_ns =
        horizon.fixed_sparse_ns;
    decision.predicted_remaining_fixed_vendor_ns =
        horizon.fixed_vendor_gate_ns;
    if (!TryAddPrediction(calibration_.conversion.elapsed_ns,
                          decision.predicted_remaining_fixed_vendor_ns)) {
      decision.horizon_in_domain = false;
    }
    decision.predicted_remaining_offline_oracle_ns =
        std::min(decision.predicted_remaining_fixed_sparse_ns,
                 decision.predicted_remaining_fixed_vendor_ns);
    decision.offline_oracle_prefers_vendor =
        decision.horizon_in_domain &&
        decision.predicted_remaining_fixed_vendor_ns <
            decision.predicted_remaining_fixed_sparse_ns;
  }

  void EvaluateSparseDecision(
      const AutoCalibrationModel* matched_model,
      PortfolioDecisionTelemetry& decision) {
    decision.online_choice = PortfolioBackendChoice::kSparse;
    const std::size_t gate_index = decision.gate_index;
    if (matched_model == nullptr) {
      ++selector_.signature_ood_gates;
      consecutive_dense_wins_ = 0U;
      decision.reason =
          PortfolioDecisionReason::kSignatureOutOfDomain;
      return;
    }
    decision.curve_matched = true;
    ++selector_.matched_signature_gates;

    if (!decision.schedule_matched) {
      ++selector_.schedule_ood_gates;
      consecutive_dense_wins_ = 0U;
      decision.reason =
          PortfolioDecisionReason::kScheduleOutOfDomain;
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
    decision.active_block_ratio_valid = true;
    decision.active_block_ratio =
        static_cast<double>(active_blocks) /
        static_cast<double>(logical_blocks);
    const std::optional<CalibrationPoint> prediction =
        PredictInDomain(*matched_model, decision.active_block_ratio);
    if (!prediction.has_value()) {
      ++selector_.density_ood_gates;
      consecutive_dense_wins_ = 0U;
      decision.reason =
          PortfolioDecisionReason::kDensityOutOfDomain;
      return;
    }
    decision.density_in_domain = true;
    decision.predicted_sparse_gate_ns = prediction->sparse_gate_ns;
    decision.predicted_vendor_gate_ns = prediction->dense_gate_ns;
    decision.predicted_offline_oracle_gate_ns =
        std::min(prediction->sparse_gate_ns,
                 prediction->dense_gate_ns);
    AddPrediction(prediction->sparse_gate_ns,
                  selector_.predicted_fixed_sparse_prefix_ns);
    AddPrediction(prediction->dense_gate_ns,
                  selector_.predicted_fixed_vendor_prefix_ns);
    AddPrediction(decision.predicted_offline_oracle_gate_ns,
                  selector_.predicted_offline_oracle_prefix_ns);
    // The current gate has already executed in sparse representation even if
    // this boundary publishes a conversion for the remaining suffix.
    AddPrediction(prediction->sparse_gate_ns,
                  selector_.predicted_online_prefix_ns);

    const HorizonPrediction horizon =
        EvaluateHorizon(gate_index, decision.active_block_ratio);
    FillHorizonTelemetry(horizon, decision);
    decision.predicted_online_counterfactual_ns =
        decision.predicted_remaining_fixed_sparse_ns;
    decision.predicted_regret_input_ns =
        std::max(
            0.0,
            decision.predicted_online_counterfactual_ns -
                decision.predicted_remaining_offline_oracle_ns);

    decision.predicted_dense_win =
        prediction->sparse_gate_ns > prediction->dense_gate_ns;
    if (!decision.predicted_dense_win) {
      consecutive_dense_wins_ = 0U;
      decision.reason =
          PortfolioDecisionReason::kSparsePredictedWinner;
      return;
    }
    ++selector_.predicted_dense_win_gates;
    if (consecutive_dense_wins_ < kRequiredDenseWinStreak) {
      ++consecutive_dense_wins_;
    }
    decision.consecutive_dense_wins = consecutive_dense_wins_;
    if (consecutive_dense_wins_ < kRequiredDenseWinStreak) {
      decision.reason =
          PortfolioDecisionReason::kBuildingDenseWinStreak;
      return;
    }

    ++selector_.break_even_evaluations;
    if (conversion_disabled_due_to_export_cap_ ||
        conversion_disabled_due_to_failure_) {
      decision.reason =
          PortfolioDecisionReason::kConversionDisabled;
      return;
    }
    if (!decision.horizon_in_domain) {
      ++selector_.horizon_ood_evaluations;
      consecutive_dense_wins_ = 0U;
      decision.consecutive_dense_wins = 0U;
      decision.reason =
          PortfolioDecisionReason::kHorizonOutOfDomain;
      return;
    }
    if (!decision.offline_oracle_prefers_vendor) {
      ++selector_.nonamortized_conversion_decisions;
      decision.reason =
          PortfolioDecisionReason::kConversionNotAmortized;
      return;
    }

    ++selector_.amortized_conversion_decisions;
    const std::uint64_t state_size = std::uint64_t{1} << num_qubits_;
    if (state_size > config_.max_export_amplitudes) {
      conversion_disabled_due_to_export_cap_ = true;
      conversion_disable_events_ = 1U;
      consecutive_dense_wins_ = 0U;
      decision.consecutive_dense_wins = 0U;
      decision.reason =
          PortfolioDecisionReason::kConversionDisabled;
      return;
    }
    decision.conversion_triggered = true;
    decision.predicted_online_counterfactual_ns =
        decision.predicted_remaining_fixed_vendor_ns;
    decision.predicted_regret_input_ns =
        std::max(
            0.0,
            decision.predicted_online_counterfactual_ns -
                decision.predicted_remaining_offline_oracle_ns);
  }

  void RecordLatestGate(const BackendStats& child_stats,
                        GateTrace prepared_trace) {
    if (child_stats.gate_traces.empty()) {
      throw std::logic_error(
          "CUDA/cuStateVec portfolio child did not emit a gate trace");
    }
    const GateTrace& child_trace = child_stats.gate_traces.back();
    CopyTraceScalars(child_trace, prepared_trace);
    prepared_trace.gate_index =
        static_cast<std::size_t>(stats_.gates_applied);
    ++stats_.gates_applied;
    stats_.structural_zero_decisions = SaturatingAdd(
        stats_.structural_zero_decisions,
        prepared_trace.structural_zero_decisions);
    stats_.structural_false_zero_events = SaturatingAdd(
        stats_.structural_false_zero_events,
        prepared_trace.structural_false_zero_events);
    stats_.sparse_inverse_radix_sort_builds = SaturatingAdd(
        stats_.sparse_inverse_radix_sort_builds,
        prepared_trace.sparse_inverse_radix_sort_builds);
    stats_.sparse_inverse_sorted_validation_builds = SaturatingAdd(
        stats_.sparse_inverse_sorted_validation_builds,
        prepared_trace.sparse_inverse_sorted_validation_builds);
    stats_.external_all_active_direct_commits = SaturatingAdd(
        stats_.external_all_active_direct_commits,
        prepared_trace.external_all_active_direct_commits);
    stats_.external_diagonal_support_fast_path_commits = SaturatingAdd(
        stats_.external_diagonal_support_fast_path_commits,
        prepared_trace.external_diagonal_support_fast_path_commits);
    stats_.total_elapsed_ns += prepared_trace.elapsed_ns;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes,
                 child_stats.peak_allocated_bytes);
    stats_.gate_traces.push_back(std::move(prepared_trace));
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
          "invalid CUDA-to-cuStateVec portfolio transition");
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
      attempted_peak =
          SaturatingAdd(sparse_live_bytes, geometry.host_state_bytes);

      auto dense = std::make_unique<CuStateVecBackend>(config_);
      dense->Initialize(num_qubits_);
      dense->ImportState(state);
      attempted_transfer =
          SaturatingAdd(attempted_transfer,
                        geometry.dense_payload_bytes);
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
            "injected portfolio post-import conversion failure");
      }

      dense_ = std::move(dense);
      sparse_.reset();
      stats_.representation_conversions = 1U;
      consecutive_dense_wins_ = 0U;
    } catch (...) {
      const auto end = std::chrono::steady_clock::now();
      const double elapsed = ElapsedNs(start, end);
      conversion_elapsed_ns_ += elapsed;
      conversion_transfer_bytes_ = SaturatingAdd(
          conversion_transfer_bytes_, attempted_transfer);
      stats_.total_elapsed_ns += elapsed;
      stats_.peak_allocated_bytes =
          std::max(stats_.peak_allocated_bytes, attempted_peak);
      throw;
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed = ElapsedNs(start, end);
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

    selector_.sparse_decision_gates = 0U;
    selector_.matched_signature_gates = 0U;
    selector_.signature_ood_gates = 0U;
    selector_.schedule_ood_gates = 0U;
    selector_.density_ood_gates = 0U;
    selector_.horizon_ood_evaluations = 0U;
    selector_.predicted_dense_win_gates = 0U;
    selector_.break_even_evaluations = 0U;
    selector_.amortized_conversion_decisions = 0U;
    selector_.nonamortized_conversion_decisions = 0U;
    selector_.predicted_fixed_sparse_prefix_ns = 0.0;
    selector_.predicted_fixed_vendor_prefix_ns = 0.0;
    selector_.predicted_offline_oracle_prefix_ns = 0.0;
    selector_.predicted_online_prefix_ns = 0.0;
    selector_.selector_elapsed_ns = 0.0;
    selector_.decisions.clear();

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
  CudaCuStateVecPortfolioCalibration calibration_;
  std::uint32_t num_qubits_{0U};
  std::uint32_t consecutive_dense_wins_{0U};
  bool initialized_{false};
  BackendStats stats_;
  PortfolioSelectorTelemetry selector_;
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

CudaCuStateVecPortfolioBackend::CudaCuStateVecPortfolioBackend(
    BackendConfig config,
    CudaCuStateVecPortfolioCalibration calibration)
    : impl_(std::make_unique<Impl>(std::move(config),
                                   std::move(calibration))) {}

CudaCuStateVecPortfolioBackend::~CudaCuStateVecPortfolioBackend() = default;

CudaCuStateVecPortfolioBackend::CudaCuStateVecPortfolioBackend(
    CudaCuStateVecPortfolioBackend&&) noexcept = default;

CudaCuStateVecPortfolioBackend&
CudaCuStateVecPortfolioBackend::operator=(
    CudaCuStateVecPortfolioBackend&&) noexcept = default;

void CudaCuStateVecPortfolioBackend::
    SetPostImportConversionFailureForTesting(bool enabled) noexcept {
  g_fail_post_import_for_testing.store(enabled, std::memory_order_relaxed);
}

std::string_view CudaCuStateVecPortfolioBackend::name() const noexcept {
  return impl_ == nullptr ? kBackendName : impl_->name();
}

Precision CudaCuStateVecPortfolioBackend::precision() const noexcept {
  return impl_ == nullptr ? Precision::kFp64 : impl_->precision();
}

std::uint32_t CudaCuStateVecPortfolioBackend::num_qubits() const noexcept {
  return impl_ == nullptr ? 0U : impl_->num_qubits();
}

void CudaCuStateVecPortfolioBackend::Initialize(
    std::uint32_t num_qubits) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  impl_->Initialize(num_qubits);
}

void CudaCuStateVecPortfolioBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  impl_->ImportState(state);
}

void CudaCuStateVecPortfolioBackend::ApplyGate(const Gate& gate) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  impl_->ApplyGate(gate);
}

void CudaCuStateVecPortfolioBackend::Finalize() {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  impl_->Finalize();
}

std::complex<double> CudaCuStateVecPortfolioBackend::Amplitude(
    std::uint64_t index) const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  return impl_->Amplitude(index);
}

std::vector<std::complex<double>>
CudaCuStateVecPortfolioBackend::ExportState() const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  return impl_->ExportState();
}

std::vector<std::uint64_t>
CudaCuStateVecPortfolioBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA/cuStateVec portfolio backend");
  }
  return impl_->Sample(count, seed);
}

const BackendStats& CudaCuStateVecPortfolioBackend::stats() const noexcept {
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

bool CudaCuStateVecPortfolioBackend::using_dense_backend() const noexcept {
  return impl_ != nullptr && impl_->using_dense_backend();
}

bool CudaCuStateVecPortfolioBackend::
    conversion_disabled_due_to_export_cap() const noexcept {
  return impl_ != nullptr && impl_->disabled_export_cap();
}

bool CudaCuStateVecPortfolioBackend::
    conversion_disabled_due_to_failure() const noexcept {
  return impl_ != nullptr && impl_->disabled_failure();
}

std::string_view
CudaCuStateVecPortfolioBackend::conversion_disabled_reason()
    const noexcept {
  return impl_ == nullptr ? std::string_view{} : impl_->disabled_reason();
}

std::uint64_t
CudaCuStateVecPortfolioBackend::conversion_disable_events()
    const noexcept {
  return impl_ == nullptr ? 0U : impl_->disable_events();
}

std::uint64_t
CudaCuStateVecPortfolioBackend::conversion_attempts() const noexcept {
  return impl_ == nullptr ? 0U : impl_->conversion_attempts();
}

std::uint64_t
CudaCuStateVecPortfolioBackend::conversion_failures() const noexcept {
  return impl_ == nullptr ? 0U : impl_->conversion_failures();
}

double CudaCuStateVecPortfolioBackend::conversion_elapsed_ns()
    const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->conversion_elapsed_ns();
}

std::uint64_t
CudaCuStateVecPortfolioBackend::conversion_host_staging_bytes()
    const noexcept {
  return impl_ == nullptr ? 0U : impl_->host_staging_bytes();
}

std::uint64_t
CudaCuStateVecPortfolioBackend::conversion_transfer_bytes()
    const noexcept {
  return impl_ == nullptr ? 0U : impl_->transfer_bytes();
}

const PortfolioSelectorTelemetry&
CudaCuStateVecPortfolioBackend::selector_telemetry() const noexcept {
  if (impl_ != nullptr) {
    return impl_->selector();
  }
  static const PortfolioSelectorTelemetry moved_from_telemetry{};
  return moved_from_telemetry;
}

}  // namespace sparseq
