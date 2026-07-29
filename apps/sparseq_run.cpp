#include "sparseq/auto_backend.hpp"
#include "sparseq/accuracy.hpp"
#include "sparseq/backend.hpp"
#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/budgeted_block_sparse_backend.hpp"
#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/gate_scheduler.hpp"
#include "sparseq/layout_planner.hpp"
#include "sparseq/types.hpp"
#include "sparseq/workloads.hpp"

#ifdef SPARSEQ_HAS_CUDA
#include <cuda_runtime_api.h>

#include "sparseq/cuda_auto_backend.hpp"
#include "sparseq/cuda_backend.hpp"
#include "sparseq/cuda_budgeted_block_sparse_backend.hpp"
#endif

#ifdef SPARSEQ_HAS_CUQUANTUM
#include "sparseq/cuda_custatevec_auto_backend.hpp"
#include "sparseq/cuda_custatevec_portfolio_backend.hpp"
#include "sparseq/custatevec_backend.hpp"
#endif

#include <json-c/json.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <numeric>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unavailable"
#endif

#ifndef SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT
#define SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT "unavailable"
#endif

namespace {

constexpr std::string_view kPlanMajorityController{
    "pre_run_registered_gate_mix_v1"};

struct AutoPlanDecision {
  std::uint64_t gate_count{};
  std::uint64_t signed_monomial_gate_count{};
  bool selected_sparse{};
};

struct Options {
  std::filesystem::path circuit_path;
  std::filesystem::path calibration_path;
  std::filesystem::path platform_path;
  std::filesystem::path output_path{"-"};
  std::string builtin{"ghz"};
  std::string backend{"block_sparse"};
  std::string verification_backend{"cpu_reference"};
  sparseq::Precision precision{sparseq::Precision::kFp64};
  std::uint32_t qubits{12};
  std::uint32_t depth{8};
  std::uint32_t active_qubits{6};
  std::uint32_t epochs{4};
  std::uint32_t block_bits{8};
  std::size_t gate_trace_reserve{0U};
  std::size_t max_deferred_actions{1024U};
  std::uint64_t seed{41};
  bool verify_each_gate{true};
  bool verify_final_state{false};
  bool trace_nonzero_amplitudes{false};
  bool trace_orbit_activity{true};
  bool certified_support{true};
  bool internal_all_active_direct_commit{true};
  bool external_all_active_direct_commit{true};
  bool external_diagonal_support_fast_path{true};
  bool gate_scratch_reuse{true};
  bool deferred_monomial_epoch{true};
  bool affine_phase_compiler{false};
  bool block_phase_frame{true};
  bool active_id_orbit_planner{false};
  bool sorted_inverse_publication_fast_path{true};
  bool zero_estimator_shadow{false};
  bool final_state_evidence{false};
  bool per_gate_state_digest_trace{false};
  bool approximation_selection_witness{false};
  bool plan_only{false};
  std::string numerical_contract{"strict"};
  sparseq::GateScheduleMode gate_schedule{
      sparseq::GateScheduleMode::kIdentity};
  std::string wire_layout{"identity"};
  std::string requested_wire_layout{"identity"};
  std::optional<AutoPlanDecision> auto_plan_decision;
  std::string auto_plan_schedule_semantic_digest;
  double auto_plan_selector_elapsed_ns{};
  sparseq::AccuracyContractId accuracy_contract{
      sparseq::AccuracyContractId::kExact};
  sparseq::BudgetedBlockPolicyKind approximation_policy{
      sparseq::BudgetedBlockPolicyKind::kRetainedMass};
  double minimum_retained_mass{1.0};
  double block_l2_threshold{0.0};
  std::size_t approximation_interval{1U};
  bool budgeted_signed_monomial_fast_path{true};
  bool budgeted_support_only_fast_path{true};
  std::string budgeted_projection_mode{"legacy_fixed_retain"};
  std::string approximation_publication{"commit"};
  std::uint64_t minimum_avoided_block_gate_uses{};
  bool accuracy_contract_explicit{false};
  bool approximation_policy_explicit{false};
  bool minimum_retained_mass_explicit{false};
  bool block_l2_threshold_explicit{false};
  bool approximation_interval_explicit{false};
  bool budgeted_signed_monomial_fast_path_explicit{false};
  bool budgeted_support_only_fast_path_explicit{false};
  bool budgeted_projection_mode_explicit{false};
  bool approximation_publication_explicit{false};
  bool approximation_selection_witness_explicit{false};
  bool minimum_avoided_block_gate_uses_explicit{false};
  // Filled only after proof-valid scheduling and wire layout. Portfolio
  // calibration is bound to this exact finite execution horizon.
  std::vector<std::string> planned_gate_semantic_digests;
#ifdef SPARSEQ_HAS_CUQUANTUM
  std::vector<std::string> planned_gate_cost_class_keys;
#endif
  std::vector<sparseq::ProjectionOpportunityHint>
      planned_projection_opportunities;
};

struct Accuracy {
  double relative_l2{};
  double norm_drift{};
  double fidelity{1.0};
};

struct FinalStateObservableAccuracy {
  double computational_basis_probability_total_variation_distance{};
  double max_single_qubit_z_expectation_error{};
  double hamming_weight_expectation_error{};
};

struct ReferenceMassTierEvidence {
  sparseq::AccuracyContractId contract_id{
      sparseq::AccuracyContractId::kExact};
  std::uint64_t target_numerator{};
  std::uint64_t target_denominator{};
  std::uint64_t retained_blocks{};
  double retained_block_ratio{};
  struct MassBoundaryCertificate {
    long double retained_mass{};
    long double previous_retained_mass{};
    long double retained_threshold_lhs{};
    long double previous_threshold_lhs{};
    long double threshold_rhs{};
  };
  std::optional<MassBoundaryCertificate> mass_boundary_certificate;
};

struct ReferenceMassGateEvidence {
  std::uint64_t gate_index{};
  long double reference_norm2{};
  std::string sorted_nonzero_block_payload_digest;
  std::uint64_t exact_nonzero_blocks{};
  double exact_nonzero_block_ratio{};
  std::array<ReferenceMassTierEvidence, 5U> tiers{};
};

struct ReferenceMassTierSummary {
  sparseq::AccuracyContractId contract_id{
      sparseq::AccuracyContractId::kExact};
  std::uint64_t target_numerator{};
  std::uint64_t target_denominator{};
  std::uint64_t retained_blocks_auc_block_gate_steps{};
  double retained_block_ratio_auc_gate_steps{};
  double mean_retained_blocks{};
  double mean_retained_block_ratio{};
  std::uint64_t minimum_retained_blocks{};
  std::uint64_t maximum_retained_blocks{};
};

struct ReferenceBlockMassConcentrationEvidence {
  std::uint32_t block_bits{};
  std::uint64_t block_amplitudes{};
  std::uint64_t logical_blocks{};
  double elapsed_ns{};
  std::vector<ReferenceMassGateEvidence> gates;
  std::array<ReferenceMassTierSummary, 5U> summaries{};
};

struct NumericalBudget {
  double relative_l2_tolerance{};
  double norm_drift_tolerance{};
  double fidelity_tolerance{};
};

[[nodiscard]] NumericalBudget MakeNumericalBudget(
    const Options& options, std::size_t gate_count) {
  const double base = options.precision == sparseq::Precision::kFp32
                          ? 1.0e-5
                          : 1.0e-12;
  if (options.numerical_contract == "strict") {
    return {base, base, base};
  }
  if (options.numerical_contract != "accumulated-v1") {
    throw std::invalid_argument(
        "--numerical-contract must be strict or accumulated-v1");
  }
  // This is a registered acceptance envelope, not a claim of bitwise
  // reproducibility. Four is a conservative bound on the rounded complex
  // arithmetic stages of the supported 1--2 target matrix kernels. Relative
  // L2 remains strict; only absolute norm drift receives a length-aware bound.
  const double epsilon = options.precision == sparseq::Precision::kFp32
                             ? std::numeric_limits<float>::epsilon()
                             : std::numeric_limits<double>::epsilon();
  const double operations = 4.0 * static_cast<double>(gate_count);
  const double gamma = operations * epsilon / (1.0 - operations * epsilon);
  if (!std::isfinite(gamma) || gamma < 0.0) {
    throw std::length_error("numerical contract gate count is not representable");
  }
  return {base, std::max(base, gamma), base};
}

[[nodiscard]] std::string AccuracyFailureMessage(
    std::string_view phase, const Accuracy& accuracy, double tolerance) {
  return std::string(phase) + " validation failed: relative_l2=" +
         std::to_string(accuracy.relative_l2) + ", norm_drift=" +
         std::to_string(accuracy.norm_drift) + ", fidelity=" +
         std::to_string(accuracy.fidelity) + ", tolerance=" +
         std::to_string(tolerance);
}

[[nodiscard]] bool UsesApproximateContract(const Options& options) noexcept {
  return options.accuracy_contract !=
         sparseq::AccuracyContractId::kExact;
}

[[nodiscard]] bool IsBudgetedBackend(
    std::string_view backend) noexcept {
  return backend == "block_sparse_budgeted" ||
         backend == "block_sparse_budgeted_cuda";
}

[[nodiscard]] AutoPlanDecision MakeAutoPlanDecision(
    const sparseq::Circuit& scheduled_circuit,
    const Options& options) {
  if (scheduled_circuit.gates.empty() ||
      scheduled_circuit.gates.size() >
          std::numeric_limits<std::uint64_t>::max()) {
    throw std::invalid_argument(
        "pre-run automatic backend selection requires a non-empty, "
        "representable gate horizon");
  }
  AutoPlanDecision decision;
  decision.gate_count =
      static_cast<std::uint64_t>(scheduled_circuit.gates.size());
  for (const sparseq::Gate& gate : scheduled_circuit.gates) {
    if (sparseq::GateAlgebraClass(gate) == "signed_monomial") {
      ++decision.signed_monomial_gate_count;
    }
  }
  const std::uint64_t other_gate_count =
      decision.gate_count - decision.signed_monomial_gate_count;
  // This registered-workload rule is deliberately coarse and fail-closed.
  // It uses gate algebra only; it does not claim that every counted gate will
  // take the external-target deferred fast path after layout. Ties and
  // unsupported sparse execution policies select the dense backend.
  decision.selected_sparse =
      options.deferred_monomial_epoch &&
      options.affine_phase_compiler &&
      decision.signed_monomial_gate_count > other_gate_count;
  return decision;
}

[[nodiscard]] std::string_view AutoPlanSelectedBackend(
    const AutoPlanDecision& decision) noexcept {
  return decision.selected_sparse ? "block_sparse_cuda"
                                  : "dense_cuquantum";
}

[[nodiscard]] std::string_view AutoPlanSelectedWireLayout(
    const AutoPlanDecision& decision) noexcept {
  return decision.selected_sparse ? "planned" : "identity";
}

void ValidateMeasuredAccuracy(std::string_view phase,
                              Accuracy& accuracy,
                              const Options& options,
                              const NumericalBudget& numerical_budget) {
  if (!std::isfinite(accuracy.relative_l2) ||
      !std::isfinite(accuracy.norm_drift)) {
    throw std::runtime_error(AccuracyFailureMessage(
        phase, accuracy, numerical_budget.norm_drift_tolerance));
  }
  try {
    accuracy.fidelity =
        sparseq::NormalizeMeasuredSquaredFidelity(accuracy.fidelity);
  } catch (const std::domain_error& error) {
    throw std::runtime_error(
        std::string(phase) + " validation failed: " + error.what() +
        ", measured_squared_fidelity=" +
        std::to_string(accuracy.fidelity));
  }
  if (accuracy.norm_drift > numerical_budget.norm_drift_tolerance) {
    throw std::runtime_error(AccuracyFailureMessage(
        phase, accuracy, numerical_budget.norm_drift_tolerance));
  }
  if (!UsesApproximateContract(options)) {
    const double tolerance = numerical_budget.relative_l2_tolerance;
    if (accuracy.relative_l2 > tolerance ||
        accuracy.fidelity < 1.0 - (10.0 * tolerance)) {
      throw std::runtime_error(AccuracyFailureMessage(
          phase, accuracy, numerical_budget.norm_drift_tolerance));
    }
    return;
  }

  const sparseq::AccuracyContract contract =
      sparseq::MakeAccuracyContract(options.accuracy_contract);
  constexpr double kFidelityComparisonSlack = 2.0e-12;
  if (accuracy.fidelity + kFidelityComparisonSlack <
      contract.target_fidelity_squared) {
    throw std::runtime_error(
        std::string(phase) +
        " validation failed for accuracy contract " +
        sparseq::ToString(options.accuracy_contract) +
        ": achieved_squared_fidelity=" +
        std::to_string(accuracy.fidelity) +
        ", required_squared_fidelity=" +
        std::to_string(contract.target_fidelity_squared) +
        ", norm_drift=" + std::to_string(accuracy.norm_drift));
  }
}

struct PlatformInfo {
  std::string name{"unspecified"};
  std::string digest{"none"};
};

struct FinalStateEvidence {
  std::string final_state_digest;
  std::string final_state_semantic_digest;
  std::string exact_support_digest;
  std::uint64_t exact_support_amplitudes{};
  bool finite{};
  double export_elapsed_ns{};
  double digest_elapsed_ns{};
  double layout_restore_elapsed_ns{};
  std::uint64_t state_amplitudes{};
};

struct PerGateStateDigestEvidence {
  std::uint64_t gate_index{};
  FinalStateEvidence state;
  double evidence_elapsed_ns{};
};

class JsonOwner {
 public:
  explicit JsonOwner(json_object* object) : object_(object) {
    if (object_ == nullptr) {
      throw std::bad_alloc();
    }
  }
  ~JsonOwner() { json_object_put(object_); }
  JsonOwner(const JsonOwner&) = delete;
  JsonOwner& operator=(const JsonOwner&) = delete;
  [[nodiscard]] json_object* get() const noexcept { return object_; }

 private:
  json_object* object_;
};

class Sha256 {
 public:
  void UpdateByte(std::uint8_t value) {
    buffer_[buffer_size_] = value;
    ++buffer_size_;
    ++total_bytes_;
    if (buffer_size_ == buffer_.size()) {
      Transform(buffer_);
      buffer_size_ = 0U;
    }
  }

  void UpdateString(std::string_view value) {
    for (const char character : value) {
      UpdateByte(static_cast<std::uint8_t>(
          static_cast<unsigned char>(character)));
    }
  }

  void UpdateUint64(std::uint64_t value) {
    for (std::uint32_t byte = 0U; byte < 8U; ++byte) {
      UpdateByte(static_cast<std::uint8_t>(value & 0xffU));
      value >>= 8U;
    }
  }

  [[nodiscard]] std::string Finalize() {
    if (total_bytes_ >
        (std::numeric_limits<std::uint64_t>::max() / 8U)) {
      throw std::length_error("SHA-256 input length is not representable");
    }
    const std::uint64_t total_bits = total_bytes_ * 8U;
    UpdateByte(0x80U);
    while (buffer_size_ != 56U) {
      UpdateByte(0U);
    }
    for (std::int32_t byte = 7; byte >= 0; --byte) {
      const auto shift = static_cast<std::uint32_t>(byte) * 8U;
      UpdateByte(
          static_cast<std::uint8_t>((total_bits >> shift) & 0xffU));
    }
    if (buffer_size_ != 0U) {
      throw std::logic_error("SHA-256 finalization left a partial block");
    }
    constexpr char kHex[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(state_.size() * 8U);
    for (const std::uint32_t word : state_) {
      for (std::int32_t nibble = 7; nibble >= 0; --nibble) {
        const auto shift = static_cast<std::uint32_t>(nibble) * 4U;
        encoded.push_back(kHex[(word >> shift) & 0x0fU]);
      }
    }
    return encoded;
  }

 private:
  static constexpr std::array<std::uint32_t, 64> kRoundConstants{
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
      0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
      0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
      0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
      0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
      0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
      0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
      0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
      0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
      0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
      0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
      0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
      0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
      0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
      0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
      0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

  static std::uint32_t RotateRight(std::uint32_t value,
                                   std::uint32_t shift) {
    return (value >> shift) | (value << (32U - shift));
  }

  void Transform(const std::array<std::uint8_t, 64>& block) {
    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t index = 0U; index < 16U; ++index) {
      const std::size_t offset = index * 4U;
      schedule[index] =
          (static_cast<std::uint32_t>(block[offset]) << 24U) |
          (static_cast<std::uint32_t>(block[offset + 1U]) << 16U) |
          (static_cast<std::uint32_t>(block[offset + 2U]) << 8U) |
          static_cast<std::uint32_t>(block[offset + 3U]);
    }
    for (std::size_t index = 16U; index < schedule.size(); ++index) {
      const std::uint32_t x = schedule[index - 15U];
      const std::uint32_t y = schedule[index - 2U];
      const std::uint32_t small0 =
          RotateRight(x, 7U) ^ RotateRight(x, 18U) ^ (x >> 3U);
      const std::uint32_t small1 =
          RotateRight(y, 17U) ^ RotateRight(y, 19U) ^ (y >> 10U);
      schedule[index] =
          schedule[index - 16U] + small0 + schedule[index - 7U] + small1;
    }

    std::uint32_t a = state_[0U];
    std::uint32_t b = state_[1U];
    std::uint32_t c = state_[2U];
    std::uint32_t d = state_[3U];
    std::uint32_t e = state_[4U];
    std::uint32_t f = state_[5U];
    std::uint32_t g = state_[6U];
    std::uint32_t h = state_[7U];
    for (std::size_t index = 0U; index < schedule.size(); ++index) {
      const std::uint32_t big1 =
          RotateRight(e, 6U) ^ RotateRight(e, 11U) ^ RotateRight(e, 25U);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 =
          h + big1 + choose + kRoundConstants[index] + schedule[index];
      const std::uint32_t big0 =
          RotateRight(a, 2U) ^ RotateRight(a, 13U) ^ RotateRight(a, 22U);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = big0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0U] += a;
    state_[1U] += b;
    state_[2U] += c;
    state_[3U] += d;
    state_[4U] += e;
    state_[5U] += f;
    state_[6U] += g;
    state_[7U] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffer_size_{};
  std::uint64_t total_bytes_{};
};

[[nodiscard]] std::uint64_t ParseUnsigned(std::string_view value,
                                          std::string_view option) {
  std::uint64_t parsed = 0;
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (error != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(option) + " expects an integer");
  }
  return parsed;
}

[[nodiscard]] std::uint32_t ParseUint32(std::string_view value,
                                        std::string_view option) {
  const std::uint64_t parsed = ParseUnsigned(value, option);
  if (parsed > std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds uint32 range");
  }
  return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::size_t ParseSize(std::string_view value,
                                    std::string_view option) {
  const std::uint64_t parsed = ParseUnsigned(value, option);
  if (parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds size_t range");
  }
  return static_cast<std::size_t>(parsed);
}

[[nodiscard]] double ParseFiniteDouble(std::string_view value,
                                       std::string_view option) {
  double parsed = 0.0;
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (error != std::errc{} || end != value.data() + value.size() ||
      !std::isfinite(parsed)) {
    throw std::invalid_argument(std::string(option) +
                                " expects a finite number");
  }
  return parsed;
}

[[nodiscard]] const char* ApproximationPolicyName(
    sparseq::BudgetedBlockPolicyKind policy) noexcept {
  switch (policy) {
    case sparseq::BudgetedBlockPolicyKind::kRetainedMass:
      return "retained-mass";
    case sparseq::BudgetedBlockPolicyKind::kBlockL2Threshold:
      return "block-l2";
  }
  return "unknown";
}

[[nodiscard]] const char* ApproximationPublicationModeName(
    const Options& options) noexcept {
  return options.approximation_publication == "shadow-no-delete"
             ? "shadow_no_delete"
             : "commit";
}

[[nodiscard]] bool UsesPublicationExecutionPolicyV2(
    const Options& options) noexcept {
  return options.backend == "block_sparse_budgeted_cuda";
}

#ifdef SPARSEQ_HAS_CUDA
[[nodiscard]] sparseq::CudaBudgetedProjectionMode
CudaBudgetedProjectionModeFromOptions(const Options& options) {
  if (options.budgeted_projection_mode ==
      "legacy_fixed_retain") {
    return sparseq::CudaBudgetedProjectionMode::
        kLegacyFixedRetain;
  }
  if (options.budgeted_projection_mode == "fixed_scoped") {
    return sparseq::CudaBudgetedProjectionMode::kFixedScoped;
  }
  if (options.budgeted_projection_mode ==
      "mass_epoch_scoped") {
    return sparseq::CudaBudgetedProjectionMode::
        kMassEpochScoped;
  }
  throw std::invalid_argument(
      "unknown CUDA budgeted projection mode");
}

[[nodiscard]] sparseq::CudaBudgetedPublicationMode
CudaBudgetedPublicationModeFromOptions(const Options& options) {
  if (options.approximation_publication == "commit") {
    return sparseq::CudaBudgetedPublicationMode::kCommit;
  }
  if (options.approximation_publication == "shadow-no-delete") {
    return sparseq::CudaBudgetedPublicationMode::kShadowNoDelete;
  }
  throw std::invalid_argument(
      "unknown CUDA budgeted approximation publication mode");
}
#endif

void ValidateApproximationOptions(const Options& options) {
  if (IsBudgetedBackend(options.verification_backend)) {
    throw std::invalid_argument(
        "a budgeted sparse backend cannot be used as a verification backend");
  }
  if (options.budgeted_signed_monomial_fast_path_explicit &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "--budgeted-signed-monomial-fast-path and "
        "--no-budgeted-signed-monomial-fast-path require "
        "--backend block_sparse_budgeted_cuda");
  }
  if (options.budgeted_support_only_fast_path_explicit &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "--budgeted-support-only-fast-path and "
        "--no-budgeted-support-only-fast-path require "
        "--backend block_sparse_budgeted_cuda");
  }
  if ((options.budgeted_projection_mode_explicit ||
       options.minimum_avoided_block_gate_uses_explicit) &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "CUDA projection controller options require "
        "--backend block_sparse_budgeted_cuda");
  }
  const bool valid_approximation_publication =
      options.approximation_publication == "commit" ||
      options.approximation_publication == "shadow-no-delete";
  if (!valid_approximation_publication) {
    throw std::invalid_argument(
        "--approximation-publication must be commit or "
        "shadow-no-delete");
  }
  if (options.approximation_publication_explicit &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "--approximation-publication requires "
        "--backend block_sparse_budgeted_cuda");
  }
  if (options.approximation_publication == "shadow-no-delete" &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "shadow-no-delete approximation publication requires "
        "--backend block_sparse_budgeted_cuda");
  }
  if (options.approximation_selection_witness_explicit &&
      options.backend != "block_sparse_budgeted_cuda") {
    throw std::invalid_argument(
        "--approximation-selection-witness and "
        "--no-approximation-selection-witness require "
        "--backend block_sparse_budgeted_cuda");
  }
  if (options.per_gate_state_digest_trace &&
      !options.verify_each_gate) {
    throw std::invalid_argument(
        "--per-gate-state-digest-trace requires "
        "--verify-each-gate");
  }
  const bool valid_projection_mode =
      options.budgeted_projection_mode ==
          "legacy_fixed_retain" ||
      options.budgeted_projection_mode == "fixed_scoped" ||
      options.budgeted_projection_mode ==
          "mass_epoch_scoped";
  if (!valid_projection_mode) {
    throw std::invalid_argument(
        "--budgeted-projection-mode must be "
        "legacy_fixed_retain, fixed_scoped, or "
        "mass_epoch_scoped");
  }
  if (options.budgeted_projection_mode !=
          "mass_epoch_scoped" &&
      options.minimum_avoided_block_gate_uses != 0U) {
    throw std::invalid_argument(
        "--minimum-avoided-block-gate-uses requires "
        "--budgeted-projection-mode mass_epoch_scoped");
  }

  // `exact` is the common contract of every backend and may be made
  // explicit by a sealed experiment.  Only a relaxed contract or a
  // projection-policy knob requires a budgeted backend.
  const bool requested_relaxed_accuracy_contract =
      options.accuracy_contract_explicit && UsesApproximateContract(options);
  const bool requested_budgeted_policy_option =
      options.approximation_policy_explicit ||
      options.minimum_retained_mass_explicit ||
      options.block_l2_threshold_explicit ||
      options.approximation_interval_explicit;
  if (!IsBudgetedBackend(options.backend)) {
    if (requested_relaxed_accuracy_contract ||
        requested_budgeted_policy_option) {
      throw std::invalid_argument(
          "accuracy-contract and approximation-policy options require "
          "--backend block_sparse_budgeted or "
          "block_sparse_budgeted_cuda");
    }
    return;
  }

  static_cast<void>(
      sparseq::MakeAccuracyContract(options.accuracy_contract));
  if (UsesApproximateContract(options) &&
      options.precision == sparseq::Precision::kFp32) {
    throw std::invalid_argument(
        "approximate accuracy contracts require fp64; fp32 quantization "
        "is not represented in the accuracy ledger");
  }
  if (options.approximation_interval == 0U) {
    throw std::invalid_argument(
        "--approximation-interval must be positive");
  }
  if (options.minimum_retained_mass < 0.0 ||
      options.minimum_retained_mass > 1.0) {
    throw std::invalid_argument(
        "--minimum-retained-mass must be in [0, 1]");
  }
  if (options.block_l2_threshold < 0.0) {
    throw std::invalid_argument(
        "--block-l2-threshold must be nonnegative");
  }

  if (options.approximation_policy ==
          sparseq::BudgetedBlockPolicyKind::kRetainedMass &&
      options.block_l2_threshold_explicit) {
    throw std::invalid_argument(
        "--block-l2-threshold requires "
        "--approximation-policy block-l2");
  }
  if (options.approximation_policy ==
          sparseq::BudgetedBlockPolicyKind::kBlockL2Threshold &&
      options.minimum_retained_mass_explicit) {
    throw std::invalid_argument(
        "--minimum-retained-mass requires "
        "--approximation-policy retained-mass");
  }
  if (options.backend == "block_sparse_budgeted_cuda" &&
      options.approximation_policy !=
          sparseq::BudgetedBlockPolicyKind::kRetainedMass) {
    throw std::invalid_argument(
        "block_sparse_budgeted_cuda currently supports only the "
        "retained-mass approximation policy");
  }
}

[[nodiscard]] int JsonArrayCapacity(std::size_t size) {
  constexpr auto kMaximumCapacity =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (size > kMaximumCapacity) {
    throw std::length_error("JSON array exceeds json-c capacity");
  }
  return static_cast<int>(size);
}

[[nodiscard]] json_object* RequireJsonField(json_object* object,
                                            const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    throw std::invalid_argument(std::string("missing JSON field: ") + field);
  }
  return value;
}

[[nodiscard]] std::string RequireJsonString(json_object* object,
                                            const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_string)) {
    throw std::invalid_argument(std::string("JSON field must be a string: ") +
                                field);
  }
  const char* text = json_object_get_string(value);
  if (text == nullptr || *text == '\0') {
    throw std::invalid_argument(std::string("JSON string must be non-empty: ") +
                                field);
  }
  return text;
}

[[nodiscard]] std::uint32_t RequireJsonUint32(json_object* object,
                                              const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be an integer: ") +
                                field);
  }
  const std::int64_t parsed = json_object_get_int64(value);
  if (parsed < 0 ||
      static_cast<std::uint64_t>(parsed) >
          std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string("JSON uint32 field is out of range: ") +
                            field);
  }
  return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::optional<bool> OptionalJsonBool(json_object* object,
                                                   const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    return std::nullopt;
  }
  if (!json_object_is_type(value, json_type_boolean)) {
    throw std::invalid_argument(std::string("JSON field must be a boolean: ") +
                                field);
  }
  return json_object_get_boolean(value) != 0;
}

[[nodiscard]] std::optional<std::size_t> OptionalJsonPositiveSize(
    json_object* object, const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    return std::nullopt;
  }
  if (!json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be an integer: ") +
                                field);
  }
  const std::int64_t parsed = json_object_get_int64(value);
  if (parsed <= 0 ||
      static_cast<std::uint64_t>(parsed) >
          std::numeric_limits<std::size_t>::max()) {
    throw std::out_of_range(
        std::string("JSON positive size field is out of range: ") + field);
  }
  return static_cast<std::size_t>(parsed);
}

[[nodiscard]] double RequireJsonNumber(json_object* object,
                                       const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_double) &&
      !json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be numeric: ") +
                                field);
  }
  return json_object_get_double(value);
}

[[nodiscard]] std::string DigestFile(const std::filesystem::path& path,
                                     std::string_view description) {
  std::ifstream source(path, std::ios::binary);
  if (!source) {
    throw std::runtime_error("cannot read " + std::string(description));
  }
  std::uint64_t hash = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::array<char, 4096> buffer{};
  while (source) {
    source.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize count = source.gcount();
    for (std::streamsize index = 0; index < count; ++index) {
      hash ^= static_cast<unsigned char>(
          buffer[static_cast<std::size_t>(index)]);
      hash *= kFnvPrime;
    }
  }
  if (!source.eof()) {
    throw std::runtime_error("failed while hashing " +
                             std::string(description));
  }
  std::ostringstream digest;
  digest << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16)
         << hash;
  return digest.str();
}

void HashDomain(Sha256& digest, std::string_view domain) {
  digest.UpdateUint64(domain.size());
  digest.UpdateString(domain);
}

void HashDoubleBits(Sha256& digest, double value, bool canonical_zero) {
  std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  if (canonical_zero && value == 0.0) {
    bits = 0U;
  }
  digest.UpdateUint64(bits);
}

[[nodiscard]] std::uint8_t HexNibble(char value) {
  if (value >= '0' && value <= '9') {
    return static_cast<std::uint8_t>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<std::uint8_t>(value - 'a' + 10);
  }
  throw std::logic_error("SHA-256 encoder emitted a non-hexadecimal digit");
}

[[nodiscard]] sparseq::PolicyDigest BuildPolicyDigest(
    const Options& options) {
  const sparseq::AccuracyContract contract =
      sparseq::MakeAccuracyContract(options.accuracy_contract);
  Sha256 hash;
  HashDomain(
      hash,
      "sparseq-budgeted-block-policy-v4-publication-v1-trace-v2");
  HashDomain(hash, "contract-id");
  HashDomain(hash, sparseq::ToString(contract.id));
  HashDomain(hash, "accuracy-receipt-schema-version");
  hash.UpdateUint64(sparseq::kAccuracyReceiptSchemaVersion);
  HashDomain(hash, "accuracy-composition-rule");
  HashDomain(hash, sparseq::kAccuracyCompositionRule);
  HashDomain(hash, "contract-target-squared-fidelity-numerator");
  hash.UpdateUint64(contract.target_fidelity_squared_numerator);
  HashDomain(hash, "contract-target-squared-fidelity-denominator");
  hash.UpdateUint64(contract.target_fidelity_squared_denominator);
  HashDomain(hash, "contract-trace-distance-budget-binary64-bits");
  HashDoubleBits(hash, contract.trace_distance_budget, true);
  HashDomain(hash, "accuracy-contract-rounding-policy");
  HashDomain(hash, sparseq::kAccuracyRoundingPolicy);
  HashDomain(hash, "policy-kind");
  HashDomain(hash, ApproximationPolicyName(options.approximation_policy));
  HashDomain(hash, "minimum-retained-mass");
  HashDoubleBits(hash, options.minimum_retained_mass, true);
  HashDomain(hash, "block-l2-threshold");
  HashDoubleBits(hash, options.block_l2_threshold, true);
  HashDomain(hash, "approximation-interval");
  hash.UpdateUint64(options.approximation_interval);
  HashDomain(hash, "approximation-publication");
  HashDomain(hash, ApproximationPublicationModeName(options));
  if (options.backend != "block_sparse_budgeted_cuda") {
    HashDomain(hash, "gate-scratch-reuse");
    hash.UpdateUint64(options.gate_scratch_reuse ? 1U : 0U);
  }
  HashDomain(hash, "budgeted-signed-monomial-fast-path");
  hash.UpdateUint64(
      options.budgeted_signed_monomial_fast_path ? 1U : 0U);
  if (options.backend == "block_sparse_budgeted_cuda") {
    HashDomain(hash, "budgeted-support-only-fast-path");
    hash.UpdateUint64(
        options.budgeted_support_only_fast_path ? 1U : 0U);
    HashDomain(hash, "budgeted-projection-mode");
    HashDomain(hash, options.budgeted_projection_mode);
    HashDomain(hash, "minimum-avoided-block-gate-uses");
    hash.UpdateUint64(
        options.minimum_avoided_block_gate_uses);
    HashDomain(hash, "projection-opportunity-count");
    hash.UpdateUint64(
        static_cast<std::uint64_t>(
            options.planned_projection_opportunities.size()));
    for (const sparseq::ProjectionOpportunityHint& opportunity :
         options.planned_projection_opportunities) {
      hash.UpdateUint64(
          static_cast<std::uint64_t>(opportunity.gate_index));
      hash.UpdateUint64(
          static_cast<std::uint64_t>(
              opportunity.epoch_end_gate_exclusive));
      hash.UpdateUint64(
          opportunity.future_payload_gates_lower_bound);
      HashDomain(hash, opportunity.gate_semantic_digest);
    }
  }
  HashDomain(hash, "precision");
  HashDomain(hash, sparseq::ToString(options.precision));
  HashDomain(hash, "block-bits");
  hash.UpdateUint64(options.block_bits);
  HashDomain(hash, "wire-layout");
  HashDomain(hash, options.wire_layout);
  if (options.backend == "auto_cuda_cuquantum_plan") {
    if (!options.auto_plan_decision.has_value() ||
        options.auto_plan_schedule_semantic_digest.empty()) {
      throw std::logic_error(
          "pre-run automatic policy identity is incomplete");
    }
    const AutoPlanDecision& decision =
        *options.auto_plan_decision;
    HashDomain(hash, "auto-plan-policy");
    HashDomain(hash, kPlanMajorityController);
    HashDomain(hash, "auto-plan-requested-wire-layout");
    HashDomain(hash, options.requested_wire_layout);
    HashDomain(hash, "auto-plan-gate-count");
    hash.UpdateUint64(decision.gate_count);
    HashDomain(hash, "auto-plan-signed-monomial-gate-count");
    hash.UpdateUint64(decision.signed_monomial_gate_count);
    HashDomain(hash, "auto-plan-selected-backend");
    HashDomain(hash, AutoPlanSelectedBackend(decision));
    HashDomain(hash, "auto-plan-scheduled-semantic-digest");
    HashDomain(
        hash, options.auto_plan_schedule_semantic_digest);
  }
  HashDomain(hash, "numerical-contract");
  HashDomain(hash, options.numerical_contract);

  const std::string encoded = hash.Finalize();
  if (encoded.size() != 64U) {
    throw std::logic_error("SHA-256 policy digest has an invalid length");
  }
  sparseq::PolicyDigest digest{};
  for (std::size_t index = 0U; index < digest.size(); ++index) {
    const std::uint8_t high = HexNibble(encoded[2U * index]);
    const std::uint8_t low = HexNibble(encoded[2U * index + 1U]);
    digest[index] =
        static_cast<std::uint8_t>((high << 4U) | low);
  }
  if (std::all_of(digest.begin(), digest.end(),
                  [](std::uint8_t value) { return value == 0U; })) {
    throw std::logic_error("policy digest unexpectedly equals all zero");
  }
  return digest;
}

[[nodiscard]] std::string ExecutionPolicyDigest(
    const Options& options) {
  Sha256 hash;
  HashDomain(
      hash,
      "sparseq-state-evolution-policy-v3-observer-separated-v1");
  HashDomain(hash, "backend");
  HashDomain(hash, options.backend);
  HashDomain(hash, "precision");
  HashDomain(hash, sparseq::ToString(options.precision));
  HashDomain(hash, "block-bits");
  hash.UpdateUint64(options.block_bits);
  HashDomain(hash, "certified-support-fast-path");
  hash.UpdateUint64(options.certified_support ? 1U : 0U);
  HashDomain(hash, "internal-all-active-direct-commit");
  hash.UpdateUint64(
      options.internal_all_active_direct_commit ? 1U : 0U);
  HashDomain(hash, "external-all-active-direct-commit");
  hash.UpdateUint64(
      options.external_all_active_direct_commit ? 1U : 0U);
  HashDomain(hash, "external-diagonal-support-fast-path");
  hash.UpdateUint64(
      options.external_diagonal_support_fast_path ? 1U : 0U);
  HashDomain(hash, "gate-scratch-reuse");
  hash.UpdateUint64(options.gate_scratch_reuse ? 1U : 0U);
  HashDomain(hash, "deferred-monomial-epoch");
  hash.UpdateUint64(options.deferred_monomial_epoch ? 1U : 0U);
  HashDomain(hash, "affine-phase-compiler");
  hash.UpdateUint64(options.affine_phase_compiler ? 1U : 0U);
  HashDomain(hash, "block-phase-frame");
  hash.UpdateUint64(options.block_phase_frame ? 1U : 0U);
  HashDomain(hash, "active-id-orbit-planner");
  hash.UpdateUint64(options.active_id_orbit_planner ? 1U : 0U);
  HashDomain(hash, "sorted-inverse-publication-fast-path");
  hash.UpdateUint64(
      options.sorted_inverse_publication_fast_path ? 1U : 0U);
  HashDomain(hash, "max-deferred-monomial-actions");
  hash.UpdateUint64(options.max_deferred_actions);
  HashDomain(hash, "gate-schedule");
  HashDomain(hash, sparseq::ToString(options.gate_schedule));
  HashDomain(hash, "wire-layout");
  HashDomain(hash, options.wire_layout);
  if (options.backend == "auto_cuda_cuquantum_plan") {
    if (!options.auto_plan_decision.has_value() ||
        options.auto_plan_schedule_semantic_digest.empty()) {
      throw std::logic_error(
          "pre-run automatic execution policy identity is incomplete");
    }
    const AutoPlanDecision& decision =
        *options.auto_plan_decision;
    HashDomain(hash, "auto-plan-policy");
    HashDomain(hash, kPlanMajorityController);
    HashDomain(hash, "auto-plan-requested-wire-layout");
    HashDomain(hash, options.requested_wire_layout);
    HashDomain(hash, "auto-plan-gate-count");
    hash.UpdateUint64(decision.gate_count);
    HashDomain(hash, "auto-plan-signed-monomial-gate-count");
    hash.UpdateUint64(decision.signed_monomial_gate_count);
    HashDomain(hash, "auto-plan-selected-backend");
    HashDomain(hash, AutoPlanSelectedBackend(decision));
    HashDomain(hash, "auto-plan-scheduled-semantic-digest");
    HashDomain(
        hash, options.auto_plan_schedule_semantic_digest);
  }
  HashDomain(hash, "numerical-contract");
  HashDomain(hash, options.numerical_contract);
  HashDomain(hash, "accuracy-contract");
  HashDomain(
      hash,
      sparseq::ToString(
          sparseq::MakeAccuracyContract(
              options.accuracy_contract)
              .id));
  HashDomain(hash, "approximation-policy");
  HashDomain(
      hash, ApproximationPolicyName(options.approximation_policy));
  HashDomain(hash, "minimum-retained-mass");
  HashDoubleBits(hash, options.minimum_retained_mass, true);
  HashDomain(hash, "block-l2-threshold");
  HashDoubleBits(hash, options.block_l2_threshold, true);
  HashDomain(hash, "approximation-interval");
  hash.UpdateUint64(options.approximation_interval);
  if (UsesPublicationExecutionPolicyV2(options)) {
    HashDomain(hash, "approximation-publication");
    HashDomain(hash, ApproximationPublicationModeName(options));
  }
  HashDomain(hash, "budgeted-signed-monomial-fast-path");
  hash.UpdateUint64(
      options.budgeted_signed_monomial_fast_path ? 1U : 0U);
  HashDomain(hash, "budgeted-support-only-fast-path");
  hash.UpdateUint64(
      options.budgeted_support_only_fast_path ? 1U : 0U);
  HashDomain(hash, "budgeted-projection-mode");
  HashDomain(hash, options.budgeted_projection_mode);
  HashDomain(hash, "minimum-avoided-block-gate-uses");
  hash.UpdateUint64(options.minimum_avoided_block_gate_uses);
  HashDomain(hash, "projection-opportunity-count");
  hash.UpdateUint64(
      static_cast<std::uint64_t>(
          options.planned_projection_opportunities.size()));
  for (const sparseq::ProjectionOpportunityHint& opportunity :
       options.planned_projection_opportunities) {
    hash.UpdateUint64(
        static_cast<std::uint64_t>(opportunity.gate_index));
    hash.UpdateUint64(
        static_cast<std::uint64_t>(
            opportunity.epoch_end_gate_exclusive));
    hash.UpdateUint64(
        opportunity.future_payload_gates_lower_bound);
    HashDomain(hash, opportunity.gate_semantic_digest);
  }
  return "sha256:" + hash.Finalize();
}

[[nodiscard]] std::string ObserverEvidencePolicyDigest(
    const Options& options) {
  Sha256 hash;
  HashDomain(
      hash,
      "sparseq-observer-evidence-policy-v1");
  HashDomain(hash, "verify-each-gate");
  hash.UpdateUint64(options.verify_each_gate ? 1U : 0U);
  HashDomain(hash, "verify-final-state");
  hash.UpdateUint64(options.verify_final_state ? 1U : 0U);
  HashDomain(hash, "requested-verification-backend");
  HashDomain(hash, options.verification_backend);
  HashDomain(hash, "effective-verification-backend");
  HashDomain(
      hash,
      options.verify_each_gate
          ? std::string_view{"cpu_reference"}
          : (options.verify_final_state
                 ? std::string_view{options.verification_backend}
                 : std::string_view{"none"}));
  HashDomain(hash, "final-state-evidence");
  hash.UpdateUint64(options.final_state_evidence ? 1U : 0U);
  HashDomain(hash, "per-gate-state-digest-trace");
  hash.UpdateUint64(
      options.per_gate_state_digest_trace ? 1U : 0U);
  HashDomain(hash, "approximation-selection-witness");
  hash.UpdateUint64(
      options.approximation_selection_witness ? 1U : 0U);
  HashDomain(hash, "trace-nonzero-amplitudes");
  hash.UpdateUint64(
      options.trace_nonzero_amplitudes ? 1U : 0U);
  HashDomain(hash, "trace-orbit-activity");
  hash.UpdateUint64(options.trace_orbit_activity ? 1U : 0U);
  HashDomain(hash, "zero-estimator-shadow");
  hash.UpdateUint64(
      options.zero_estimator_shadow ? 1U : 0U);
  HashDomain(hash, "reference-block-mass-concentration");
  hash.UpdateUint64(
      options.verify_each_gate &&
              options.backend != "cpu_reference"
          ? 1U
          : 0U);
  return "sha256:" + hash.Finalize();
}

[[nodiscard]] std::string PolicyDigestString(
    const sparseq::PolicyDigest& digest,
    std::string_view algorithm) {
  if (algorithm.empty() ||
      algorithm.find(':') != std::string_view::npos) {
    throw std::invalid_argument(
        "policy digest algorithm must be a nonempty token");
  }
  constexpr char kHex[] = "0123456789abcdef";
  std::string encoded{algorithm};
  encoded.push_back(':');
  encoded.reserve(
      algorithm.size() + 1U + (2U * digest.size()));
  for (const std::uint8_t value : digest) {
    encoded.push_back(kHex[value >> 4U]);
    encoded.push_back(kHex[value & 0x0fU]);
  }
  return encoded;
}

[[nodiscard]] std::string_view EffectivePolicyDigestAlgorithm(
    const Options& options) noexcept {
  static_cast<void>(options);
#ifdef SPARSEQ_HAS_CUDA
  if (options.backend == "block_sparse_budgeted_cuda") {
    // The CUDA backend deliberately uses four domain-separated FNV-1a
    // lanes as a deterministic policy fingerprint.  It is not SHA-256 and
    // must never be serialized under that algorithm name.
    return "fnv1a64x4-v1";
  }
#endif
  return "sha256";
}

[[nodiscard]] sparseq::PolicyDigest EffectivePolicyDigest(
    const Options& options) {
#ifdef SPARSEQ_HAS_CUDA
  if (options.backend == "block_sparse_budgeted_cuda") {
    sparseq::CudaBudgetedBlockSparseConfig config;
    config.backend.precision = options.precision;
    config.backend.block_bits = options.block_bits;
    config.backend.enable_gate_scratch_reuse =
        options.gate_scratch_reuse;
    config.accuracy_contract = options.accuracy_contract;
    config.approximation_interval =
        options.approximation_interval;
    config.minimum_retained_mass_fraction =
        options.minimum_retained_mass;
    config.enable_signed_monomial_fast_path =
        options.budgeted_signed_monomial_fast_path;
    config.enable_support_only_fast_path =
        options.budgeted_support_only_fast_path;
    config.projection_mode =
        CudaBudgetedProjectionModeFromOptions(options);
    config.publication_mode =
        CudaBudgetedPublicationModeFromOptions(options);
    config.projection_opportunities =
        options.planned_projection_opportunities;
    config.minimum_avoided_block_gate_uses =
        options.minimum_avoided_block_gate_uses;
    return sparseq::MakeCudaBudgetedPolicyDigest(config);
  }
#endif
  return BuildPolicyDigest(options);
}

[[nodiscard]] std::string CircuitSemanticDigest(
    const sparseq::Circuit& circuit) {
  Sha256 digest;
  HashDomain(digest, "sparseq-circuit-semantics-v1");
  digest.UpdateUint64(circuit.num_qubits);
  digest.UpdateUint64(circuit.gates.size());
  for (const sparseq::Gate& gate : circuit.gates) {
    digest.UpdateUint64(gate.targets.size());
    for (const std::uint32_t target : gate.targets) {
      digest.UpdateUint64(target);
    }
    digest.UpdateUint64(gate.controls.size());
    for (const sparseq::Control& control : gate.controls) {
      digest.UpdateUint64(control.qubit);
      digest.UpdateUint64(control.value ? 1U : 0U);
    }
    digest.UpdateUint64(gate.matrix.size());
    for (const std::complex<double> value : gate.matrix) {
      HashDoubleBits(digest, value.real(), false);
      HashDoubleBits(digest, value.imag(), false);
    }
  }
  return "sha256:" + digest.Finalize();
}

[[nodiscard]] bool IsIdentityWireLayout(
    std::span<const std::uint32_t> logical_to_physical) noexcept {
  for (std::size_t logical = 0U; logical < logical_to_physical.size();
       ++logical) {
    if (logical_to_physical[logical] != logical) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::string WireLayoutDigest(
    std::span<const std::uint32_t> logical_to_physical) {
  Sha256 digest;
  HashDomain(digest, "sparseq-wire-layout-v1");
  digest.UpdateUint64(logical_to_physical.size());
  for (const std::uint32_t physical : logical_to_physical) {
    digest.UpdateUint64(physical);
  }
  return "sha256:" + digest.Finalize();
}

[[nodiscard]] sparseq::GateSchedulePlan IdentityGateSchedule(
    const sparseq::Circuit& circuit) {
  std::vector<std::size_t> identity(circuit.gates.size());
  std::iota(identity.begin(), identity.end(), 0U);
  return {
      circuit,
      identity,
      identity,
      {},
      {},
      0.0,
      0.0,
      0.0,
      0.0,
      1U,
      0U,
      0U,
      false,
      false,
  };
}

[[nodiscard]] std::uint64_t GateLocalityKey(
    const sparseq::Gate& gate, std::uint32_t block_bits) noexcept {
  constexpr std::uint64_t kOffset = UINT64_C(1469598103934665603);
  constexpr std::uint64_t kPrime = UINT64_C(1099511628211);
  std::uint64_t key = kOffset;
  const auto append = [&key](std::uint64_t value) {
    key ^= value;
    key *= kPrime;
  };
  append(gate.targets.size());
  for (const std::uint32_t target : gate.targets) {
    append(UINT64_C(0x100) + target);
    append(target < block_bits ? 0U : 1U);
  }
  append(gate.controls.size());
  for (const sparseq::Control& control : gate.controls) {
    append(UINT64_C(0x200) + control.qubit);
    append(control.qubit < block_bits ? 0U : 1U);
    append(control.value ? 1U : 0U);
  }
  return key;
}

[[nodiscard]] sparseq::GateSchedulePlan PlanRequestedGateSchedule(
    const sparseq::Circuit& circuit, const Options& options) {
  if (options.gate_schedule ==
      sparseq::GateScheduleMode::kIdentity) {
    return IdentityGateSchedule(circuit);
  }
  sparseq::GateScheduleNetCost cost;
  cost.gates.resize(circuit.gates.size());
  for (std::size_t index = 0U; index < circuit.gates.size(); ++index) {
    cost.gates[index].payload_locality_key =
        GateLocalityKey(circuit.gates[index], options.block_bits);
  }
  sparseq::GateSchedulerOptions scheduler_options;
  scheduler_options.mode = options.gate_schedule;
  return sparseq::PlanGateSchedule(
      circuit, cost, scheduler_options);
}

[[nodiscard]] bool GateScheduleIsIdentity(
    const sparseq::GateSchedulePlan& plan) noexcept {
  for (std::size_t index = 0U;
       index < plan.scheduled_to_original.size(); ++index) {
    if (plan.scheduled_to_original[index] != index) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::vector<std::complex<double>> CanonicalExportState(
    const sparseq::Backend& backend,
    std::span<const std::uint32_t> logical_to_physical) {
  std::vector<std::complex<double>> state = backend.ExportState();
  if (IsIdentityWireLayout(logical_to_physical)) {
    return state;
  }
  return sparseq::PermuteStatePhysicalToLogical(
      state, logical_to_physical);
}

[[nodiscard]] FinalStateEvidence DigestCanonicalStateEvidence(
    std::span<const std::complex<double>> state) {
  const auto digest_start = std::chrono::steady_clock::now();
  Sha256 raw_digest;
  HashDomain(raw_digest, "sparseq-final-state-ieee754-v1");
  raw_digest.UpdateUint64(state.size());
  Sha256 semantic_digest;
  HashDomain(semantic_digest, "sparseq-final-state-signed-zero-v1");
  semantic_digest.UpdateUint64(state.size());
  Sha256 support_digest;
  HashDomain(support_digest, "sparseq-exact-support-index-v1");
  support_digest.UpdateUint64(state.size());

  std::uint64_t support_count = 0U;
  bool finite = true;
  for (std::size_t index = 0U; index < state.size(); ++index) {
    const std::complex<double> amplitude = state[index];
    HashDoubleBits(raw_digest, amplitude.real(), false);
    HashDoubleBits(raw_digest, amplitude.imag(), false);
    HashDoubleBits(semantic_digest, amplitude.real(), true);
    HashDoubleBits(semantic_digest, amplitude.imag(), true);
    finite = finite && std::isfinite(amplitude.real()) &&
             std::isfinite(amplitude.imag());
    if (amplitude.real() != 0.0 || amplitude.imag() != 0.0) {
      support_digest.UpdateUint64(index);
      ++support_count;
    }
  }
  support_digest.UpdateUint64(support_count);
  FinalStateEvidence evidence;
  evidence.final_state_digest = "sha256:" + raw_digest.Finalize();
  evidence.final_state_semantic_digest =
      "sha256:" + semantic_digest.Finalize();
  evidence.exact_support_digest =
      "sha256:" + support_digest.Finalize();
  evidence.exact_support_amplitudes = support_count;
  evidence.finite = finite;
  evidence.digest_elapsed_ns =
      std::chrono::duration<double, std::nano>(
          std::chrono::steady_clock::now() - digest_start)
          .count();
  evidence.state_amplitudes =
      static_cast<std::uint64_t>(state.size());
  return evidence;
}

[[nodiscard]] FinalStateEvidence CollectFinalStateEvidence(
    const sparseq::Backend& backend,
    std::span<const std::uint32_t> logical_to_physical) {
  const auto export_start = std::chrono::steady_clock::now();
  std::vector<std::complex<double>> state = backend.ExportState();
  const auto export_end = std::chrono::steady_clock::now();
  const auto restore_start = export_end;
  if (!IsIdentityWireLayout(logical_to_physical)) {
    state = sparseq::PermuteStatePhysicalToLogical(
        state, logical_to_physical);
  }
  const auto restore_end = std::chrono::steady_clock::now();
  FinalStateEvidence evidence =
      DigestCanonicalStateEvidence(state);
  evidence.export_elapsed_ns =
      std::chrono::duration<double, std::nano>(
          export_end - export_start)
          .count();
  evidence.layout_restore_elapsed_ns =
      std::chrono::duration<double, std::nano>(
          restore_end - restore_start)
          .count();
  return evidence;
}

[[nodiscard]] Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    const auto require_value = [&]() -> std::string {
      if (index + 1 >= argc) {
        throw std::invalid_argument(argument + " requires a value");
      }
      return argv[++index];
    };
    if (argument == "--circuit") {
      options.circuit_path = require_value();
    } else if (argument == "--builtin") {
      options.builtin = require_value();
    } else if (argument == "--backend") {
      options.backend = require_value();
    } else if (argument == "--precision") {
      options.precision = sparseq::ParsePrecision(require_value());
    } else if (argument == "--qubits") {
      options.qubits = ParseUint32(require_value(), argument);
    } else if (argument == "--depth") {
      options.depth = ParseUint32(require_value(), argument);
    } else if (argument == "--active-qubits") {
      options.active_qubits = ParseUint32(require_value(), argument);
    } else if (argument == "--epochs") {
      options.epochs = ParseUint32(require_value(), argument);
    } else if (argument == "--block-bits") {
      options.block_bits = ParseUint32(require_value(), argument);
    } else if (argument == "--max-deferred-actions") {
      options.max_deferred_actions = ParseSize(require_value(), argument);
      if (options.max_deferred_actions == 0U) {
        throw std::invalid_argument(
            "--max-deferred-actions must be positive");
      }
    } else if (argument == "--seed") {
      options.seed = ParseUnsigned(require_value(), argument);
    } else if (argument == "--calibration") {
      options.calibration_path = require_value();
    } else if (argument == "--platform") {
      options.platform_path = require_value();
    } else if (argument == "--output") {
      options.output_path = require_value();
    } else if (argument == "--plan-only") {
      options.plan_only = true;
    } else if (argument == "--verify-each-gate") {
      options.verify_each_gate = true;
    } else if (argument == "--no-verify-each-gate") {
      options.verify_each_gate = false;
    } else if (argument == "--verify-final-state") {
      options.verify_final_state = true;
    } else if (argument == "--no-verify-final-state") {
      options.verify_final_state = false;
    } else if (argument == "--verification-backend") {
      options.verification_backend = require_value();
    } else if (argument == "--trace-nonzero-amplitudes") {
      options.trace_nonzero_amplitudes = true;
    } else if (argument == "--no-trace-nonzero-amplitudes") {
      options.trace_nonzero_amplitudes = false;
    } else if (argument == "--trace-orbit-activity") {
      options.trace_orbit_activity = true;
    } else if (argument == "--no-trace-orbit-activity") {
      options.trace_orbit_activity = false;
    } else if (argument == "--certified-support") {
      options.certified_support = true;
    } else if (argument == "--no-certified-support") {
      options.certified_support = false;
    } else if (argument == "--internal-all-active-direct-commit") {
      options.internal_all_active_direct_commit = true;
    } else if (argument == "--no-internal-all-active-direct-commit") {
      options.internal_all_active_direct_commit = false;
    } else if (argument == "--external-all-active-direct-commit") {
      options.external_all_active_direct_commit = true;
    } else if (argument == "--no-external-all-active-direct-commit") {
      options.external_all_active_direct_commit = false;
    } else if (argument == "--external-diagonal-support-fast-path") {
      options.external_diagonal_support_fast_path = true;
    } else if (argument ==
               "--no-external-diagonal-support-fast-path") {
      options.external_diagonal_support_fast_path = false;
    } else if (argument == "--gate-scratch-reuse") {
      options.gate_scratch_reuse = true;
    } else if (argument == "--no-gate-scratch-reuse") {
      options.gate_scratch_reuse = false;
    } else if (argument == "--deferred-monomial-epoch") {
      options.deferred_monomial_epoch = true;
    } else if (argument == "--no-deferred-monomial-epoch") {
      options.deferred_monomial_epoch = false;
    } else if (argument == "--affine-phase-compiler") {
      options.affine_phase_compiler = true;
    } else if (argument == "--no-affine-phase-compiler") {
      options.affine_phase_compiler = false;
    } else if (argument == "--block-phase-frame") {
      options.block_phase_frame = true;
    } else if (argument == "--no-block-phase-frame") {
      options.block_phase_frame = false;
    } else if (argument == "--active-id-orbit-planner") {
      options.active_id_orbit_planner = true;
    } else if (argument == "--no-active-id-orbit-planner") {
      options.active_id_orbit_planner = false;
    } else if (
        argument == "--sorted-inverse-publication-fast-path") {
      options.sorted_inverse_publication_fast_path = true;
    } else if (
        argument == "--no-sorted-inverse-publication-fast-path") {
      options.sorted_inverse_publication_fast_path = false;
    } else if (argument == "--zero-estimator-shadow") {
      options.zero_estimator_shadow = true;
    } else if (argument == "--no-zero-estimator-shadow") {
      options.zero_estimator_shadow = false;
    } else if (argument == "--final-state-evidence") {
      options.final_state_evidence = true;
    } else if (argument == "--no-final-state-evidence") {
      options.final_state_evidence = false;
    } else if (argument == "--per-gate-state-digest-trace") {
      options.per_gate_state_digest_trace = true;
    } else if (argument == "--no-per-gate-state-digest-trace") {
      options.per_gate_state_digest_trace = false;
    } else if (argument == "--numerical-contract") {
      options.numerical_contract = require_value();
    } else if (argument == "--accuracy-contract") {
      options.accuracy_contract =
          sparseq::ParseAccuracyContract(require_value()).id;
      options.accuracy_contract_explicit = true;
    } else if (argument == "--approximation-policy") {
      const std::string value = require_value();
      if (value == "retained-mass") {
        options.approximation_policy =
            sparseq::BudgetedBlockPolicyKind::kRetainedMass;
      } else if (value == "block-l2") {
        options.approximation_policy =
            sparseq::BudgetedBlockPolicyKind::kBlockL2Threshold;
      } else {
        throw std::invalid_argument(
            "--approximation-policy must be retained-mass or block-l2");
      }
      options.approximation_policy_explicit = true;
    } else if (argument == "--minimum-retained-mass") {
      options.minimum_retained_mass =
          ParseFiniteDouble(require_value(), argument);
      options.minimum_retained_mass_explicit = true;
    } else if (argument == "--block-l2-threshold") {
      options.block_l2_threshold =
          ParseFiniteDouble(require_value(), argument);
      options.block_l2_threshold_explicit = true;
    } else if (argument == "--approximation-interval") {
      options.approximation_interval =
          ParseSize(require_value(), argument);
      options.approximation_interval_explicit = true;
    } else if (argument == "--budgeted-projection-mode") {
      options.budgeted_projection_mode = require_value();
      options.budgeted_projection_mode_explicit = true;
    } else if (argument == "--approximation-publication") {
      options.approximation_publication = require_value();
      options.approximation_publication_explicit = true;
    } else if (argument == "--approximation-selection-witness") {
      options.approximation_selection_witness = true;
      options.approximation_selection_witness_explicit = true;
    } else if (
        argument == "--no-approximation-selection-witness") {
      options.approximation_selection_witness = false;
      options.approximation_selection_witness_explicit = true;
    } else if (
        argument == "--minimum-avoided-block-gate-uses") {
      options.minimum_avoided_block_gate_uses =
          ParseUnsigned(require_value(), argument);
      options.minimum_avoided_block_gate_uses_explicit = true;
    } else if (
        argument == "--budgeted-signed-monomial-fast-path") {
      options.budgeted_signed_monomial_fast_path = true;
      options.budgeted_signed_monomial_fast_path_explicit = true;
    } else if (
        argument == "--no-budgeted-signed-monomial-fast-path") {
      options.budgeted_signed_monomial_fast_path = false;
      options.budgeted_signed_monomial_fast_path_explicit = true;
    } else if (
        argument == "--budgeted-support-only-fast-path") {
      options.budgeted_support_only_fast_path = true;
      options.budgeted_support_only_fast_path_explicit = true;
    } else if (
        argument == "--no-budgeted-support-only-fast-path") {
      options.budgeted_support_only_fast_path = false;
      options.budgeted_support_only_fast_path_explicit = true;
    } else if (argument == "--gate-schedule") {
      const std::string value = require_value();
      if (value == "identity") {
        options.gate_schedule =
            sparseq::GateScheduleMode::kIdentity;
      } else if (value == "greedy-locality") {
        options.gate_schedule =
            sparseq::GateScheduleMode::kGreedyPayloadLocality;
      } else {
        throw std::invalid_argument(
            "--gate-schedule must be identity or greedy-locality");
      }
    } else if (argument == "--wire-layout") {
      options.wire_layout = require_value();
      options.requested_wire_layout = options.wire_layout;
      if (options.wire_layout != "identity" &&
          options.wire_layout != "planned" &&
          options.wire_layout != "automatic") {
        throw std::invalid_argument(
            "--wire-layout must be identity, planned, or automatic");
      }
    } else if (argument == "--help" || argument == "-h") {
      std::cout
          << "usage: sparseq-run [--circuit FILE | --builtin NAME] "
             "[--qubits N] [--depth N] [--active-qubits N] [--epochs N] "
             "[--backend cpu_reference|block_sparse|auto|dense_cuda|"
             "block_sparse_budgeted|block_sparse_budgeted_cuda|"
             "block_sparse_cuda|auto_cuda|"
             "auto_cuda_cuquantum|auto_cuda_cuquantum_portfolio|"
             "auto_cuda_cuquantum_plan|dense_cuquantum] "
             "[--precision fp32|fp64] "
             "[--block-bits N] "
             "[--max-deferred-actions N] "
             "[--platform FILE] [--calibration FILE] [--verify-each-gate] "
             "[--verify-final-state] "
             "[--verification-backend cpu_reference|dense_cuda|"
             "dense_cuquantum] "
             "[--trace-nonzero-amplitudes] "
             "[--trace-orbit-activity] [--certified-support] "
             "[--internal-all-active-direct-commit|--no-internal-all-active-direct-commit] "
             "[--external-all-active-direct-commit|--no-external-all-active-direct-commit] "
             "[--external-diagonal-support-fast-path|"
             "--no-external-diagonal-support-fast-path] "
             "[--gate-scratch-reuse|--no-gate-scratch-reuse] "
             "[--deferred-monomial-epoch] "
             "[--affine-phase-compiler] "
             "[--block-phase-frame|--no-block-phase-frame] "
             "[--active-id-orbit-planner|--no-active-id-orbit-planner] "
             "[--sorted-inverse-publication-fast-path|"
             "--no-sorted-inverse-publication-fast-path] "
             "[--zero-estimator-shadow|--no-zero-estimator-shadow] "
             "[--final-state-evidence|--no-final-state-evidence] "
             "[--per-gate-state-digest-trace|"
             "--no-per-gate-state-digest-trace] "
             "[--numerical-contract strict|accumulated-v1] "
             "[--accuracy-contract exact|f9999|f99|f95|f90] "
             "[--approximation-policy retained-mass|block-l2] "
             "[--minimum-retained-mass F] "
             "[--block-l2-threshold F] "
             "[--approximation-interval N] "
             "[--budgeted-projection-mode "
             "legacy_fixed_retain|fixed_scoped|mass_epoch_scoped] "
             "[--approximation-publication commit|shadow-no-delete] "
             "[--approximation-selection-witness|"
             "--no-approximation-selection-witness] "
             "[--minimum-avoided-block-gate-uses N] "
             "[--budgeted-signed-monomial-fast-path|"
             "--no-budgeted-signed-monomial-fast-path] "
             "[--budgeted-support-only-fast-path|"
             "--no-budgeted-support-only-fast-path] "
             "[--gate-schedule identity|greedy-locality] "
             "[--wire-layout identity|planned|automatic] "
             "[--plan-only] "
             "[--output FILE|-]\n"
             "builtins: ghz, qft, qaoa-ring, fixed-hamming, reversible, affine-reversible, "
             "hadamard-prefix, phase-heavy, controlled-mixing, "
             "block-monomial-epoch, monomial-mixing-hybrid, "
             "monomial-local-mixing-hybrid, random\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + argument);
    }
  }
  if (options.backend == "auto_cuda_cuquantum_plan") {
    if (options.wire_layout != "automatic") {
      throw std::invalid_argument(
          "auto_cuda_cuquantum_plan requires --wire-layout automatic");
    }
    if (!options.calibration_path.empty()) {
      throw std::invalid_argument(
          "auto_cuda_cuquantum_plan is calibration-free");
    }
  } else if (options.wire_layout == "automatic") {
    throw std::invalid_argument(
        "--wire-layout automatic is reserved for "
        "auto_cuda_cuquantum_plan");
  }
  ValidateApproximationOptions(options);
  return options;
}

[[nodiscard]] PlatformInfo LoadPlatform(
    const std::filesystem::path& requested_path) {
  if (requested_path.empty()) {
    return {};
  }
  std::filesystem::path path = requested_path;
  if (!std::filesystem::is_regular_file(path)) {
    path = std::filesystem::path("configs/platforms") /
           (requested_path.string() + ".json");
  }
  if (!std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument("platform profile does not exist");
  }

  json_object* parsed = json_object_from_file(path.c_str());
  if (parsed == nullptr) {
    throw std::invalid_argument("cannot parse platform profile");
  }
  JsonOwner root(parsed);
  json_object* platform = nullptr;
  if (!json_object_is_type(root.get(), json_type_object) ||
      !json_object_object_get_ex(root.get(), "platform", &platform) ||
      !json_object_is_type(platform, json_type_string)) {
    throw std::invalid_argument(
        "platform profile requires a string platform field");
  }

  return {json_object_get_string(platform),
          DigestFile(path, "platform profile")};
}

[[nodiscard]] sparseq::Circuit SelectCircuit(const Options& options) {
  if (!options.circuit_path.empty()) {
    return sparseq::LoadCircuitJson(options.circuit_path);
  }
  if (options.builtin == "ghz") {
    return sparseq::MakeGhzCircuit(options.qubits);
  }
  if (options.builtin == "qft") {
    return sparseq::MakeQftCircuit(options.qubits);
  }
  if (options.builtin == "qft-seeded") {
    return sparseq::MakeSeededQftCircuit(
        options.qubits, options.seed);
  }
  if (options.builtin == "qaoa-ring") {
    return sparseq::MakeQaoaRingCircuit(options.qubits, options.depth,
                                         options.seed);
  }
  if (options.builtin == "fixed-hamming") {
    return sparseq::MakeFixedHammingWeightCircuit(options.qubits,
                                                   options.depth, options.seed);
  }
  if (options.builtin == "reversible") {
    return sparseq::MakeReversibleCircuit(options.qubits, options.depth,
                                          options.seed);
  }
  if (options.builtin == "affine-reversible") {
    return sparseq::MakeAffineReversibleCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.builtin == "hadamard-prefix") {
    return sparseq::MakeHadamardPrefixCircuit(options.qubits,
                                              options.active_qubits);
  }
  if (options.builtin == "phase-heavy") {
    return sparseq::MakePhaseHeavyCircuit(
        options.qubits, options.depth, options.active_qubits, options.seed);
  }
  if (options.builtin == "heavy-tail-monomial") {
    return sparseq::MakeHeavyTailMonomialCircuit(
        options.qubits, options.depth, options.active_qubits, options.seed);
  }
  if (options.builtin == "controlled-mixing") {
    return sparseq::MakeControlledMixingCircuit(
        options.qubits, options.depth, options.active_qubits, options.seed);
  }
  if (options.builtin == "block-monomial-epoch") {
    return sparseq::MakeBlockMonomialEpochCircuit(
        options.qubits, options.block_bits, options.depth, options.seed);
  }
  if (options.builtin == "monomial-mixing-hybrid") {
    return sparseq::MakeMonomialMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth, options.epochs,
        options.seed);
  }
  if (options.builtin == "monomial-local-mixing-hybrid") {
    return sparseq::MakeMonomialLocalMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth, options.epochs,
        options.active_qubits, options.seed);
  }
  if (options.builtin == "random") {
    return sparseq::MakeRandomCircuit(options.qubits, options.depth,
                                      options.seed);
  }
  throw std::invalid_argument("unknown builtin circuit: " + options.builtin);
}

[[nodiscard]] sparseq::AutoCalibrationDomain ParseCalibrationDomain(
    json_object* domain, const std::string& sparse_backend,
    const std::string& dense_backend) {
  if (!json_object_is_type(domain, json_type_object)) {
    throw std::invalid_argument("calibration domain must be an object");
  }
  sparseq::AutoCalibrationDomain calibration_domain;
  calibration_domain.precision =
      sparseq::ParsePrecision(RequireJsonString(domain, "precision"));
  calibration_domain.num_qubits = RequireJsonUint32(domain, "qubits");
  calibration_domain.block_bits = RequireJsonUint32(domain, "block_bits");
  calibration_domain.gate_name = RequireJsonString(domain, "gate");
  calibration_domain.target = RequireJsonUint32(domain, "target");
  calibration_domain.sparse_backend = sparse_backend;
  calibration_domain.dense_backend = dense_backend;
  calibration_domain.gate_arity = RequireJsonUint32(domain, "arity");
  calibration_domain.target_signature =
      RequireJsonString(domain, "target_signature");
  calibration_domain.control_count =
      RequireJsonUint32(domain, "control_count");
  calibration_domain.control_signature =
      RequireJsonString(domain, "control_signature");
  calibration_domain.algebra_class =
      RequireJsonString(domain, "algebra_class");
  calibration_domain.gate_semantic_digest =
      RequireJsonString(domain, "gate_semantic_digest");
  calibration_domain.hostname = RequireJsonString(domain, "hostname");
  calibration_domain.power_profile =
      RequireJsonString(domain, "power_profile");
  calibration_domain.timing_scope =
      RequireJsonString(domain, "timing_scope");
  calibration_domain.git_sha = RequireJsonString(domain, "git_sha");
  calibration_domain.version = RequireJsonString(domain, "version");
  calibration_domain.build_flags =
      RequireJsonString(domain, "build_flags");
  const std::uint32_t measured_trace_reserve =
      RequireJsonUint32(domain, "gate_trace_reserve");
  if (measured_trace_reserve == 0U) {
    throw std::invalid_argument(
        "calibration gate_trace_reserve must be positive");
  }
  calibration_domain.gate_trace_preallocated = true;
  calibration_domain.certified_support_fast_path =
      OptionalJsonBool(domain, "certified_support_fast_path");
  calibration_domain.internal_all_active_direct_commit =
      OptionalJsonBool(domain, "internal_all_active_direct_commit");
  calibration_domain.external_all_active_direct_commit =
      OptionalJsonBool(domain, "external_all_active_direct_commit");
  calibration_domain.external_diagonal_support_fast_path =
      OptionalJsonBool(
          domain, "external_diagonal_support_fast_path");
  if (sparse_backend == "block_sparse_cuda" &&
      !calibration_domain.external_diagonal_support_fast_path.has_value()) {
    throw std::invalid_argument(
        "schema-v3 CUDA calibration requires "
        "external_diagonal_support_fast_path");
  }
  calibration_domain.trace_orbit_activity =
      OptionalJsonBool(domain, "trace_orbit_activity");
  calibration_domain.deferred_monomial_epoch =
      OptionalJsonBool(domain, "deferred_monomial_epoch");
  calibration_domain.affine_phase_compiler =
      OptionalJsonBool(domain, "affine_phase_compiler");
  calibration_domain.block_phase_frame =
      OptionalJsonBool(domain, "block_phase_frame");
  calibration_domain.active_id_orbit_planner =
      OptionalJsonBool(domain, "active_id_orbit_planner");
  calibration_domain.sorted_inverse_publication_fast_path =
      OptionalJsonBool(
          domain, "sorted_inverse_publication_fast_path");
  calibration_domain.gate_scratch_reuse =
      OptionalJsonBool(domain, "gate_scratch_reuse");
  calibration_domain.zero_estimator_shadow =
      OptionalJsonBool(domain, "zero_estimator_shadow");
  calibration_domain.max_deferred_monomial_actions =
      OptionalJsonPositiveSize(domain, "max_deferred_monomial_actions");

  if (sparse_backend == "block_sparse_cuda" &&
      (dense_backend == "dense_cuda" ||
       dense_backend == "dense_cuquantum")) {
    calibration_domain.finiteness_precondition =
        RequireJsonString(domain, "finiteness_precondition");
    calibration_domain.device_name = RequireJsonString(domain, "device");
    calibration_domain.compute_capability =
        RequireJsonString(domain, "compute_capability");
    calibration_domain.compiled_cuda_architectures =
        RequireJsonString(domain, "compiled_cuda_architectures");
    calibration_domain.cuda_runtime_version =
        RequireJsonUint32(domain, "cuda_runtime_version");
    calibration_domain.cuda_driver_version =
        RequireJsonUint32(domain, "cuda_driver_version");
    calibration_domain.compiler = RequireJsonString(domain, "compiler");
    calibration_domain.build_type = RequireJsonString(domain, "build_type");
  } else if (sparse_backend == "block_sparse" &&
             dense_backend == "cpu_reference") {
    calibration_domain.compiler = RequireJsonString(domain, "compiler");
    calibration_domain.build_type = RequireJsonString(domain, "build_type");
  } else {
    throw std::invalid_argument(
        "calibration artifact contains an unsupported backend pair");
  }
  return calibration_domain;
}

[[nodiscard]] sparseq::AutoCalibrationModel ParseCalibrationObject(
    json_object* root) {
  if (!json_object_is_type(root, json_type_object)) {
    throw std::invalid_argument("calibration root must be an object");
  }
  const std::uint32_t calibration_schema_version =
      RequireJsonUint32(root, "schema_version");
  if (calibration_schema_version != 3U) {
    throw std::invalid_argument(
        calibration_schema_version <= 2U
            ? "legacy calibration schema_version is not executable; "
              "regenerate a schema-v3 exact-policy-bound calibration"
            : "unsupported calibration schema_version");
  }
  if (RequireJsonString(root, "kind") !=
      "sparseq.auto-calibration") {
    throw std::invalid_argument("unsupported calibration artifact kind");
  }

  const std::string sparse_backend =
      RequireJsonString(root, "sparse_backend");
  const std::string dense_backend =
      RequireJsonString(root, "dense_backend");
  json_object* domain = RequireJsonField(root, "domain");

  json_object* points = nullptr;
  if (!json_object_object_get_ex(root, "points", &points) ||
      !json_object_is_type(points, json_type_array)) {
    throw std::invalid_argument("calibration file requires a points array");
  }
  sparseq::AutoCalibrationModel model;
  model.domain = ParseCalibrationDomain(
      domain, sparse_backend, dense_backend);
  const auto size = json_object_array_length(points);
  if (size == 0U) {
    throw std::invalid_argument("calibration points array must not be empty");
  }
  model.points.reserve(size);
  for (std::size_t index = 0; index < size; ++index) {
    json_object* point = json_object_array_get_idx(points, index);
    if (!json_object_is_type(point, json_type_object)) {
      throw std::invalid_argument("calibration point must be an object");
    }
    model.points.push_back(
        {RequireJsonNumber(point, "active_block_ratio"),
         RequireJsonNumber(point, "sparse_gate_ns"),
         RequireJsonNumber(point, "dense_gate_ns")});
  }
  return model;
}

[[nodiscard]] sparseq::AutoCalibrationModel LoadCalibration(
    const std::filesystem::path& path) {
  if (path.empty()) {
    throw std::invalid_argument("auto backend requires --calibration FILE");
  }
  json_object* parsed = json_object_from_file(path.c_str());
  if (parsed == nullptr) {
    throw std::invalid_argument("cannot parse calibration file: " +
                                path.string());
  }
  JsonOwner root(parsed);
  return ParseCalibrationObject(root.get());
}

#ifdef SPARSEQ_HAS_CUQUANTUM
[[nodiscard]] sparseq::CudaCuStateVecPortfolioCalibration
LoadPortfolioCalibration(
    const std::filesystem::path& path,
    std::span<const std::string> planned_gate_semantic_digests,
    std::span<const std::string> planned_gate_cost_class_keys) {
  if (path.empty()) {
    throw std::invalid_argument(
        "portfolio backend requires --calibration FILE");
  }
  json_object* parsed = json_object_from_file(path.c_str());
  if (parsed == nullptr) {
    throw std::invalid_argument(
        "cannot parse portfolio calibration file: " + path.string());
  }
  JsonOwner root(parsed);
  if (!json_object_is_type(root.get(), json_type_object)) {
    throw std::invalid_argument(
        "portfolio calibration root must be an object");
  }
  const std::uint32_t schema_version =
      RequireJsonUint32(root.get(), "schema_version");
  if ((schema_version != 1U && schema_version != 2U) ||
      RequireJsonString(root.get(), "kind") !=
          "sparseq.auto-calibration-portfolio") {
    throw std::invalid_argument(
        "unsupported portfolio calibration schema or kind");
  }
  const std::string sparse_backend =
      RequireJsonString(root.get(), "sparse_backend");
  const std::string dense_backend =
      RequireJsonString(root.get(), "dense_backend");
  if (sparse_backend != "block_sparse_cuda" ||
      dense_backend != "dense_cuquantum") {
    throw std::invalid_argument(
        "portfolio requires block_sparse_cuda to dense_cuquantum");
  }

  json_object* curves = RequireJsonField(root.get(), "curves");
  if (!json_object_is_type(curves, json_type_array) ||
      json_object_array_length(curves) == 0U) {
    throw std::invalid_argument(
        "portfolio calibration requires a non-empty curves array");
  }
  sparseq::CudaCuStateVecPortfolioCalibration portfolio;
  std::map<std::string, std::string, std::less<>>
      legacy_digest_to_cost_class;
  const std::size_t curve_count =
      json_object_array_length(curves);
  for (std::size_t index = 0U; index < curve_count; ++index) {
    json_object* curve_object =
        json_object_array_get_idx(curves, index);
    sparseq::AutoCalibrationModel curve =
        ParseCalibrationObject(curve_object);
    if (!curve.domain.has_value() ||
        curve.domain->sparse_backend != sparse_backend ||
        curve.domain->dense_backend != dense_backend) {
      throw std::invalid_argument(
          "portfolio curve uses a different backend pair");
    }
    const std::string digest =
        curve.domain->gate_semantic_digest;
    const std::string derived_cost_class =
        sparseq::PortfolioCostClassKey(*curve.domain);
    const std::string cost_class =
        schema_version == 2U
            ? RequireJsonString(curve_object, "cost_class_key")
            : derived_cost_class;
    if (cost_class != derived_cost_class) {
      throw std::invalid_argument(
          "portfolio curve cost_class_key does not match its domain");
    }
    const auto [iterator, inserted] =
        portfolio.curves.emplace(cost_class, std::move(curve));
    static_cast<void>(iterator);
    if (!inserted) {
      throw std::invalid_argument(
          schema_version == 1U
              ? "legacy portfolio collapses multiple exact curves into one "
                "cost class; regenerate schema_version 2"
              : "portfolio calibration contains a duplicate cost class");
    }
    if (schema_version == 1U) {
      legacy_digest_to_cost_class.emplace(digest, cost_class);
    }
  }

  json_object* conversion =
      RequireJsonField(root.get(), "conversion");
  if (!json_object_is_type(conversion, json_type_object)) {
    throw std::invalid_argument(
        "portfolio conversion calibration must be an object");
  }
  portfolio.conversion.elapsed_ns =
      RequireJsonNumber(conversion, "elapsed_ns");
  portfolio.conversion.artifact_digest =
      RequireJsonString(conversion, "artifact_digest");
  portfolio.conversion.domain = ParseCalibrationDomain(
      RequireJsonField(conversion, "domain"),
      sparse_backend, dense_backend);

  json_object* planned = RequireJsonField(
      root.get(), "planned_gate_semantic_digests");
  if (!json_object_is_type(planned, json_type_array)) {
    throw std::invalid_argument(
        "portfolio planned gate digests must be an array");
  }
  const std::size_t planned_count =
      json_object_array_length(planned);
  if (planned_count != planned_gate_semantic_digests.size()) {
    throw std::invalid_argument(
        "portfolio planned horizon length differs from execution circuit");
  }
  if (planned_gate_cost_class_keys.size() != planned_count) {
    throw std::invalid_argument(
        "runtime semantic and cost-class horizons differ in length");
  }
  portfolio.planned_gate_semantic_digests.reserve(planned_count);
  portfolio.planned_gate_cost_class_keys.reserve(planned_count);
  json_object* planned_cost_classes = nullptr;
  if (schema_version == 2U) {
    planned_cost_classes = RequireJsonField(
        root.get(), "planned_gate_cost_class_keys");
    if (!json_object_is_type(planned_cost_classes, json_type_array) ||
        json_object_array_length(planned_cost_classes) != planned_count) {
      throw std::invalid_argument(
          "portfolio planned cost-class horizon must match digest horizon");
    }
  }
  for (std::size_t index = 0U; index < planned_count; ++index) {
    json_object* value = json_object_array_get_idx(planned, index);
    if (!json_object_is_type(value, json_type_string)) {
      throw std::invalid_argument(
          "portfolio planned gate digest must be a string");
    }
    const std::string digest = json_object_get_string(value);
    if (digest != planned_gate_semantic_digests[index]) {
      throw std::invalid_argument(
          "portfolio planned horizon differs from final scheduled/layout "
          "gate sequence");
    }
    portfolio.planned_gate_semantic_digests.push_back(digest);
    std::string cost_class;
    if (schema_version == 2U) {
      json_object* cost_value =
          json_object_array_get_idx(planned_cost_classes, index);
      if (!json_object_is_type(cost_value, json_type_string)) {
        throw std::invalid_argument(
            "portfolio planned cost-class key must be a string");
      }
      cost_class = json_object_get_string(cost_value);
    } else {
      const auto legacy =
          legacy_digest_to_cost_class.find(digest);
      if (legacy == legacy_digest_to_cost_class.end()) {
        throw std::invalid_argument(
            "legacy portfolio cannot map a planned exact digest to a cost "
            "class; regenerate schema_version 2");
      }
      cost_class = legacy->second;
    }
    if (cost_class != planned_gate_cost_class_keys[index]) {
      throw std::invalid_argument(
          "portfolio planned cost-class horizon differs from final "
          "scheduled/layout gate sequence");
    }
    if (!portfolio.curves.contains(cost_class)) {
      throw std::invalid_argument(
          "portfolio planned horizon contains an uncovered cost class");
    }
    portfolio.planned_gate_cost_class_keys.push_back(
        std::move(cost_class));
  }
  return portfolio;
}
#endif

[[nodiscard]] std::unique_ptr<sparseq::Backend> MakeBackend(
    const Options& options) {
  sparseq::BackendConfig config;
  config.precision = options.precision;
  config.block_bits = options.block_bits;
  config.gate_trace_reserve = options.gate_trace_reserve;
  config.trace_nonzero_amplitudes = options.trace_nonzero_amplitudes;
  config.trace_orbit_activity = options.trace_orbit_activity;
  config.enable_certified_support_fast_path = options.certified_support;
  config.enable_internal_all_active_direct_commit =
      options.internal_all_active_direct_commit;
  config.enable_external_all_active_direct_commit =
      options.external_all_active_direct_commit;
  config.enable_external_diagonal_support_fast_path =
      options.external_diagonal_support_fast_path;
  config.enable_gate_scratch_reuse =
      options.gate_scratch_reuse;
  config.enable_deferred_monomial_epoch =
      options.deferred_monomial_epoch;
  config.enable_affine_phase_compiler =
      options.affine_phase_compiler;
  config.enable_block_phase_frame = options.block_phase_frame;
  config.enable_active_id_orbit_planner =
      options.active_id_orbit_planner;
  config.enable_sorted_inverse_publication_fast_path =
      options.sorted_inverse_publication_fast_path;
  config.enable_zero_estimator_shadow =
      options.zero_estimator_shadow;
  config.max_deferred_monomial_actions =
      options.max_deferred_actions;
  if (options.backend == "cpu_reference") {
    return std::make_unique<sparseq::DenseBackend>(config);
  }
  if (options.backend == "block_sparse") {
    return std::make_unique<sparseq::BlockSparseBackend>(config);
  }
  if (options.backend == "block_sparse_budgeted") {
    sparseq::BudgetedBlockSparseConfig budgeted_config;
    budgeted_config.backend = config;
    budgeted_config.accuracy_contract = options.accuracy_contract;
    budgeted_config.policy_kind = options.approximation_policy;
    budgeted_config.retained_mass.minimum_retained_mass_fraction =
        options.minimum_retained_mass;
    budgeted_config.block_l2_threshold.maximum_block_l2_norm =
        static_cast<long double>(options.block_l2_threshold);
    budgeted_config.approximation_interval =
        options.approximation_interval;
    budgeted_config.policy_digest = BuildPolicyDigest(options);
    return std::make_unique<sparseq::BudgetedBlockSparseBackend>(
        std::move(budgeted_config));
  }
  if (options.backend == "auto") {
    return std::make_unique<sparseq::AutoBackend>(
        config, LoadCalibration(options.calibration_path));
  }
#ifdef SPARSEQ_HAS_CUDA
  if (options.backend == "block_sparse_budgeted_cuda") {
    sparseq::CudaBudgetedBlockSparseConfig budgeted_config;
    budgeted_config.backend = config;
    budgeted_config.accuracy_contract =
        options.accuracy_contract;
    budgeted_config.approximation_interval =
        options.approximation_interval;
    budgeted_config.minimum_retained_mass_fraction =
        options.minimum_retained_mass;
    budgeted_config.enable_signed_monomial_fast_path =
        options.budgeted_signed_monomial_fast_path;
    budgeted_config.enable_support_only_fast_path =
        options.budgeted_support_only_fast_path;
    budgeted_config.projection_mode =
        CudaBudgetedProjectionModeFromOptions(options);
    budgeted_config.publication_mode =
        CudaBudgetedPublicationModeFromOptions(options);
    budgeted_config.enable_approximation_selection_witness =
        options.approximation_selection_witness;
    budgeted_config.projection_opportunities =
        options.planned_projection_opportunities;
    budgeted_config.minimum_avoided_block_gate_uses =
        options.minimum_avoided_block_gate_uses;
    budgeted_config.policy_digest =
        EffectivePolicyDigest(options);
    return std::make_unique<
        sparseq::CudaBudgetedBlockSparseBackend>(
        std::move(budgeted_config));
  }
  if (options.backend == "dense_cuda") {
    return std::make_unique<sparseq::CudaBackend>(config, false);
  }
  if (options.backend == "block_sparse_cuda") {
    return std::make_unique<sparseq::CudaBackend>(config, true);
  }
  if (options.backend == "auto_cuda") {
    return std::make_unique<sparseq::CudaAutoBackend>(
        config, LoadCalibration(options.calibration_path));
  }
#endif
#ifdef SPARSEQ_HAS_CUQUANTUM
  if (options.backend == "auto_cuda_cuquantum_plan") {
    if (!options.auto_plan_decision.has_value()) {
      throw std::logic_error(
          "pre-run automatic backend decision is missing");
    }
    if (options.auto_plan_decision->selected_sparse) {
      return std::make_unique<sparseq::CudaBackend>(config, true);
    }
    return std::make_unique<sparseq::CuStateVecBackend>(config);
  }
  if (options.backend == "auto_cuda_cuquantum_portfolio") {
    return std::make_unique<
        sparseq::CudaCuStateVecPortfolioBackend>(
        config, LoadPortfolioCalibration(
                    options.calibration_path,
                    options.planned_gate_semantic_digests,
                    options.planned_gate_cost_class_keys));
  }
  if (options.backend == "auto_cuda_cuquantum") {
    return std::make_unique<sparseq::CudaCuStateVecAutoBackend>(
        config, LoadCalibration(options.calibration_path));
  }
  if (options.backend == "dense_cuquantum") {
    return std::make_unique<sparseq::CuStateVecBackend>(config);
  }
#else
  if (options.backend == "dense_cuquantum" ||
      options.backend == "auto_cuda_cuquantum" ||
      options.backend == "auto_cuda_cuquantum_portfolio" ||
      options.backend == "auto_cuda_cuquantum_plan") {
    throw std::invalid_argument(
        "cuQuantum backends are unavailable in this build; use dense_cuda");
  }
#endif
  throw std::invalid_argument("unknown or unavailable backend: " +
                              options.backend);
}

[[nodiscard]] std::unique_ptr<sparseq::Backend> MakeVerificationBackend(
    const Options& options) {
  if (options.verification_backend != "cpu_reference"
#ifdef SPARSEQ_HAS_CUDA
      && options.verification_backend != "dense_cuda"
#endif
#ifdef SPARSEQ_HAS_CUQUANTUM
      && options.verification_backend != "dense_cuquantum"
#endif
  ) {
    throw std::invalid_argument(
        "verification backend must be cpu_reference"
#ifdef SPARSEQ_HAS_CUDA
        " or dense_cuda"
#endif
#ifdef SPARSEQ_HAS_CUQUANTUM
        " or dense_cuquantum"
#endif
    );
  }
  Options verification_options = options;
  verification_options.backend = options.verification_backend;
  verification_options.calibration_path.clear();
  verification_options.verify_each_gate = false;
  verification_options.verify_final_state = false;
  verification_options.final_state_evidence = false;
  return MakeBackend(verification_options);
}

[[nodiscard]] Accuracy CompareStates(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& reference) {
  if (actual.size() != reference.size()) {
    throw std::logic_error("state comparison size mismatch");
  }
  long double diff_norm = 0.0L;
  long double actual_norm = 0.0L;
  long double reference_norm = 0.0L;
  std::complex<long double> inner{};
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const std::complex<long double> lhs(actual[index].real(),
                                        actual[index].imag());
    const std::complex<long double> rhs(reference[index].real(),
                                        reference[index].imag());
    diff_norm += std::norm(lhs - rhs);
    actual_norm += std::norm(lhs);
    reference_norm += std::norm(rhs);
    inner += std::conj(rhs) * lhs;
  }
  const long double denominator =
      std::max(std::sqrt(reference_norm),
               std::numeric_limits<long double>::min());
  Accuracy accuracy;
  accuracy.relative_l2 =
      static_cast<double>(std::sqrt(diff_norm) / denominator);
  accuracy.norm_drift = static_cast<double>(std::abs(actual_norm - 1.0L));
  if (actual_norm > 0.0L && reference_norm > 0.0L) {
    accuracy.fidelity = static_cast<double>(
        std::norm(inner) / (actual_norm * reference_norm));
  } else {
    accuracy.fidelity = 0.0;
  }
  return accuracy;
}

[[nodiscard]] FinalStateObservableAccuracy CompareFinalStateObservables(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& reference,
    std::uint32_t num_qubits) {
  if (actual.size() != reference.size()) {
    throw std::logic_error("observable comparison size mismatch");
  }
  if (num_qubits >= 63U ||
      actual.size() !=
          static_cast<std::size_t>(std::uint64_t{1} << num_qubits)) {
    throw std::logic_error(
        "observable comparison state geometry mismatch");
  }
  long double actual_norm = 0.0L;
  long double reference_norm = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    actual_norm += std::norm(
        std::complex<long double>{actual[index].real(),
                                  actual[index].imag()});
    reference_norm += std::norm(
        std::complex<long double>{reference[index].real(),
                                  reference[index].imag()});
  }
  if (!(actual_norm > 0.0L) || !(reference_norm > 0.0L) ||
      !std::isfinite(actual_norm) || !std::isfinite(reference_norm)) {
    throw std::runtime_error(
        "observable comparison requires finite nonzero state norms");
  }

  long double probability_l1 = 0.0L;
  std::vector<long double> one_probability_delta(num_qubits, 0.0L);
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    const long double actual_probability =
        std::norm(std::complex<long double>{actual[index].real(),
                                            actual[index].imag()}) /
        actual_norm;
    const long double reference_probability =
        std::norm(std::complex<long double>{reference[index].real(),
                                            reference[index].imag()}) /
        reference_norm;
    const long double delta =
        actual_probability - reference_probability;
    probability_l1 += std::abs(delta);
    std::uint64_t set_bits = static_cast<std::uint64_t>(index);
    while (set_bits != 0U) {
      const auto qubit =
          static_cast<std::uint32_t>(std::countr_zero(set_bits));
      one_probability_delta[qubit] += delta;
      set_bits &= set_bits - 1U;
    }
  }

  long double max_z_error = 0.0L;
  long double hamming_weight_delta = 0.0L;
  for (const long double delta : one_probability_delta) {
    // <Z_q> = 1 - 2 Pr[q=1], while expected Hamming weight is the
    // sum of the one-bit marginals.
    max_z_error = std::max(max_z_error, 2.0L * std::abs(delta));
    hamming_weight_delta += delta;
  }
  return {
      static_cast<double>(0.5L * probability_l1),
      static_cast<double>(max_z_error),
      static_cast<double>(std::abs(hamming_weight_delta)),
  };
}

[[nodiscard]] constexpr std::array<sparseq::AccuracyContractId, 5U>
ReferenceMassContracts() noexcept {
  return {
      sparseq::AccuracyContractId::kExact,
      sparseq::AccuracyContractId::kF9999,
      sparseq::AccuracyContractId::kF99,
      sparseq::AccuracyContractId::kF95,
      sparseq::AccuracyContractId::kF90,
  };
}

[[nodiscard]] std::string LongDoubleDecimal(long double value) {
  if (!std::isfinite(value)) {
    throw std::runtime_error(
        "reference mass witness cannot serialize a nonfinite value");
  }
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::scientific
         << std::setprecision(
                std::numeric_limits<long double>::max_digits10)
         << value;
  if (!stream) {
    throw std::runtime_error(
        "reference mass witness decimal serialization failed");
  }
  return stream.str();
}

[[nodiscard]] ReferenceBlockMassConcentrationEvidence
MakeReferenceBlockMassConcentrationEvidence(
    std::uint32_t num_qubits, std::uint32_t block_bits,
    std::size_t gate_count) {
  if (block_bits > num_qubits || num_qubits >= 63U) {
    throw std::logic_error(
        "reference mass concentration received invalid block geometry");
  }
  ReferenceBlockMassConcentrationEvidence evidence;
  evidence.block_bits = block_bits;
  evidence.block_amplitudes = std::uint64_t{1} << block_bits;
  evidence.logical_blocks =
      std::uint64_t{1} << (num_qubits - block_bits);
  evidence.gates.reserve(gate_count);
  const auto contracts = ReferenceMassContracts();
  for (std::size_t index = 0U; index < contracts.size(); ++index) {
    const sparseq::AccuracyContract contract =
        sparseq::MakeAccuracyContract(contracts[index]);
    evidence.summaries[index].contract_id = contract.id;
    evidence.summaries[index].target_numerator =
        contract.target_fidelity_squared_numerator;
    evidence.summaries[index].target_denominator =
        contract.target_fidelity_squared_denominator;
    evidence.summaries[index].minimum_retained_blocks =
        std::numeric_limits<std::uint64_t>::max();
  }
  return evidence;
}

void AppendReferenceBlockMassConcentration(
    ReferenceBlockMassConcentrationEvidence& evidence,
    std::uint64_t gate_index,
    std::span<const std::complex<double>> physical_reference_state) {
  const std::uint64_t expected_amplitudes =
      evidence.block_amplitudes * evidence.logical_blocks;
  if (physical_reference_state.size() != expected_amplitudes) {
    throw std::logic_error(
        "reference mass concentration state geometry mismatch");
  }

  struct BlockMass {
    long double norm2{};
    std::uint64_t logical_block_id{};
  };
  std::vector<BlockMass> nonzero_masses;
  nonzero_masses.reserve(
      static_cast<std::size_t>(evidence.logical_blocks));
  long double reference_norm2 = 0.0L;
  for (std::uint64_t block_id = 0U;
       block_id < evidence.logical_blocks; ++block_id) {
    const std::uint64_t begin = block_id * evidence.block_amplitudes;
    long double block_norm2 = 0.0L;
    bool exact_nonzero = false;
    for (std::uint64_t offset = 0U;
         offset < evidence.block_amplitudes; ++offset) {
      const std::complex<double> amplitude =
          physical_reference_state[
              static_cast<std::size_t>(begin + offset)];
      if (!std::isfinite(amplitude.real()) ||
          !std::isfinite(amplitude.imag())) {
        throw std::runtime_error(
            "reference mass concentration rejects NaN/Inf");
      }
      exact_nonzero =
          exact_nonzero || amplitude.real() != 0.0 ||
          amplitude.imag() != 0.0;
      const long double real =
          static_cast<long double>(amplitude.real());
      const long double imaginary =
          static_cast<long double>(amplitude.imag());
      block_norm2 += real * real + imaginary * imaginary;
    }
    if (!std::isfinite(block_norm2) || block_norm2 < 0.0L) {
      throw std::runtime_error(
          "reference block mass is not finite and nonnegative");
    }
    reference_norm2 += block_norm2;
    if (exact_nonzero) {
      // A nonzero IEEE-754 component whose square is unrepresentable in the
      // accumulator is a fail-closed condition. It must never silently become
      // an exact-zero block in this descriptive oracle.
      if (!(block_norm2 > 0.0L)) {
        throw std::runtime_error(
            "nonzero reference block has unrepresentable mass");
      }
      nonzero_masses.push_back({block_norm2, block_id});
    }
  }
  if (!std::isfinite(reference_norm2) || !(reference_norm2 > 0.0L)) {
    throw std::runtime_error(
        "reference mass concentration requires a finite nonzero state");
  }
  std::sort(
      nonzero_masses.begin(), nonzero_masses.end(),
      [](const BlockMass& left, const BlockMass& right) noexcept {
        if (left.norm2 != right.norm2) {
          return left.norm2 > right.norm2;
        }
        return left.logical_block_id < right.logical_block_id;
      });

  ReferenceMassGateEvidence gate;
  gate.gate_index = gate_index;
  gate.reference_norm2 = reference_norm2;
  Sha256 payload_digest;
  HashDomain(
      payload_digest,
      "sparseq-reference-mass-sorted-nonzero-block-payload-v1");
  payload_digest.UpdateUint64(evidence.block_amplitudes);
  payload_digest.UpdateUint64(evidence.logical_blocks);
  payload_digest.UpdateUint64(
      static_cast<std::uint64_t>(nonzero_masses.size()));
  for (const BlockMass& block : nonzero_masses) {
    payload_digest.UpdateUint64(block.logical_block_id);
    const std::uint64_t begin =
        block.logical_block_id * evidence.block_amplitudes;
    for (std::uint64_t offset = 0U;
         offset < evidence.block_amplitudes; ++offset) {
      const std::complex<double> amplitude =
          physical_reference_state[
              static_cast<std::size_t>(begin + offset)];
      HashDoubleBits(payload_digest, amplitude.real(), true);
      HashDoubleBits(payload_digest, amplitude.imag(), true);
    }
  }
  gate.sorted_nonzero_block_payload_digest =
      "sha256:" + payload_digest.Finalize();
  gate.exact_nonzero_blocks =
      static_cast<std::uint64_t>(nonzero_masses.size());
  gate.exact_nonzero_block_ratio =
      static_cast<double>(
          static_cast<long double>(gate.exact_nonzero_blocks) /
          static_cast<long double>(evidence.logical_blocks));

  std::vector<long double> prefix_mass;
  prefix_mass.reserve(nonzero_masses.size() + 1U);
  prefix_mass.push_back(0.0L);
  for (const BlockMass& block : nonzero_masses) {
    const long double next = prefix_mass.back() + block.norm2;
    if (!std::isfinite(next) || next < prefix_mass.back()) {
      throw std::runtime_error(
          "reference mass prefix is not finite and monotone");
    }
    prefix_mass.push_back(next);
  }

  const auto contracts = ReferenceMassContracts();
  std::array<std::uint64_t, 5U> retained_blocks{};
  std::array<
      std::optional<
          ReferenceMassTierEvidence::MassBoundaryCertificate>,
      5U>
      boundary_certificates{};
  retained_blocks[0] = gate.exact_nonzero_blocks;
  for (std::size_t tier_index = 1U;
       tier_index < contracts.size(); ++tier_index) {
    const sparseq::AccuracyContract contract =
        sparseq::MakeAccuracyContract(contracts[tier_index]);
    const long double threshold_rhs =
        reference_norm2 *
        static_cast<long double>(
            contract.target_fidelity_squared_numerator);
    const long double denominator =
        static_cast<long double>(
            contract.target_fidelity_squared_denominator);
    for (std::size_t retained = 1U;
         retained < prefix_mass.size(); ++retained) {
      if (prefix_mass[retained] * denominator >=
          threshold_rhs) {
        retained_blocks[tier_index] =
            static_cast<std::uint64_t>(retained);
        break;
      }
    }
    if (retained_blocks[tier_index] == 0U ||
        retained_blocks[tier_index] > gate.exact_nonzero_blocks) {
      throw std::logic_error(
          "reference mass concentration could not satisfy a tier");
    }
    const std::size_t retained =
        static_cast<std::size_t>(retained_blocks[tier_index]);
    ReferenceMassTierEvidence::MassBoundaryCertificate
        certificate;
    certificate.retained_mass = prefix_mass[retained];
    certificate.previous_retained_mass =
        prefix_mass[retained - 1U];
    certificate.retained_threshold_lhs =
        certificate.retained_mass * denominator;
    certificate.previous_threshold_lhs =
        certificate.previous_retained_mass * denominator;
    certificate.threshold_rhs = threshold_rhs;
    if (!std::isfinite(certificate.retained_threshold_lhs) ||
        !std::isfinite(certificate.previous_threshold_lhs) ||
        !std::isfinite(certificate.threshold_rhs) ||
        certificate.retained_mass <
            certificate.previous_retained_mass ||
        certificate.retained_threshold_lhs <
            certificate.threshold_rhs ||
        certificate.previous_threshold_lhs >=
            certificate.threshold_rhs) {
      throw std::logic_error(
          "reference mass boundary certificate is invalid");
    }
    boundary_certificates[tier_index] = certificate;
  }

  for (std::size_t tier_index = 0U;
       tier_index < contracts.size(); ++tier_index) {
    const sparseq::AccuracyContract contract =
        sparseq::MakeAccuracyContract(contracts[tier_index]);
    ReferenceMassTierEvidence tier;
    tier.contract_id = contract.id;
    tier.target_numerator =
        contract.target_fidelity_squared_numerator;
    tier.target_denominator =
        contract.target_fidelity_squared_denominator;
    tier.retained_blocks = retained_blocks[tier_index];
    tier.retained_block_ratio =
        static_cast<double>(
            static_cast<long double>(tier.retained_blocks) /
            static_cast<long double>(evidence.logical_blocks));
    tier.mass_boundary_certificate =
        boundary_certificates[tier_index];
    gate.tiers[tier_index] = tier;

    ReferenceMassTierSummary& summary =
        evidence.summaries[tier_index];
    if (summary.retained_blocks_auc_block_gate_steps >
        std::numeric_limits<std::uint64_t>::max() -
            tier.retained_blocks) {
      throw std::overflow_error(
          "reference mass concentration block-gate AUC overflow");
    }
    summary.retained_blocks_auc_block_gate_steps +=
        tier.retained_blocks;
    summary.retained_block_ratio_auc_gate_steps +=
        tier.retained_block_ratio;
    summary.minimum_retained_blocks =
        std::min(summary.minimum_retained_blocks,
                 tier.retained_blocks);
    summary.maximum_retained_blocks =
        std::max(summary.maximum_retained_blocks,
                 tier.retained_blocks);
  }
  evidence.gates.push_back(std::move(gate));
}

void FinalizeReferenceBlockMassConcentration(
    ReferenceBlockMassConcentrationEvidence& evidence) {
  if (evidence.gates.empty()) {
    for (ReferenceMassTierSummary& summary : evidence.summaries) {
      summary.minimum_retained_blocks = 0U;
    }
    return;
  }
  const double gate_count =
      static_cast<double>(evidence.gates.size());
  for (ReferenceMassTierSummary& summary : evidence.summaries) {
    summary.mean_retained_blocks =
        static_cast<double>(
            summary.retained_blocks_auc_block_gate_steps) /
        gate_count;
    summary.mean_retained_block_ratio =
        summary.retained_block_ratio_auc_gate_steps /
        gate_count;
  }
}

[[nodiscard]] json_object* ReferenceMassTierJson(
    const ReferenceMassTierEvidence& tier) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "contract_id",
      json_object_new_string(sparseq::ToString(tier.contract_id)));
  json_object_object_add(
      object, "target_squared_fidelity_numerator",
      json_object_new_uint64(tier.target_numerator));
  json_object_object_add(
      object, "target_squared_fidelity_denominator",
      json_object_new_uint64(tier.target_denominator));
  json_object_object_add(
      object, "k_f", json_object_new_uint64(tier.retained_blocks));
  json_object_object_add(
      object, "rho_f",
      json_object_new_double(tier.retained_block_ratio));
  if (tier.mass_boundary_certificate.has_value()) {
    const ReferenceMassTierEvidence::MassBoundaryCertificate&
        certificate = *tier.mass_boundary_certificate;
    json_object* witness = json_object_new_object();
    json_object_object_add(
        witness, "numeric_format",
        json_object_new_string(
            "scientific_decimal_long_double_max_digits10"));
    const std::string retained_mass =
        LongDoubleDecimal(certificate.retained_mass);
    const std::string previous_retained_mass =
        LongDoubleDecimal(certificate.previous_retained_mass);
    const std::string retained_threshold_lhs =
        LongDoubleDecimal(certificate.retained_threshold_lhs);
    const std::string previous_threshold_lhs =
        LongDoubleDecimal(certificate.previous_threshold_lhs);
    const std::string threshold_rhs =
        LongDoubleDecimal(certificate.threshold_rhs);
    json_object_object_add(
        witness, "retained_mass_decimal",
        json_object_new_string(retained_mass.c_str()));
    json_object_object_add(
        witness, "previous_retained_mass_decimal",
        json_object_new_string(previous_retained_mass.c_str()));
    json_object_object_add(
        witness, "retained_threshold_lhs_decimal",
        json_object_new_string(retained_threshold_lhs.c_str()));
    json_object_object_add(
        witness, "previous_threshold_lhs_decimal",
        json_object_new_string(previous_threshold_lhs.c_str()));
    json_object_object_add(
        witness, "threshold_rhs_decimal",
        json_object_new_string(threshold_rhs.c_str()));
    json_object_object_add(
        object, "mass_boundary_certificate", witness);
  } else {
    json_object_object_add(
        object, "mass_boundary_certificate", nullptr);
  }
  return object;
}

[[nodiscard]] json_object* ReferenceBlockMassConcentrationJson(
    const ReferenceBlockMassConcentrationEvidence& evidence) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "schema_version", json_object_new_uint64(1U));
  json_object_object_add(
      object, "scope",
      json_object_new_string(
          "timer_external_post_gate_cpu_dense_reference_physical_block_"
          "mass_concentration"));
  json_object_object_add(
      object, "role",
      json_object_new_string(
          "one_step_exact_reference_descriptive_oracle_headroom_only"));
  json_object_object_add(
      object, "deletion_authority",
      json_object_new_string("none"));
  json_object_object_add(
      object, "realized_performance",
      json_object_new_boolean(false));
  json_object_object_add(
      object, "block_coordinate_system",
      json_object_new_string(
          "post_layout_physical_state_index_high_bits"));
  json_object_object_add(
      object, "mass_definition",
      json_object_new_string(
          "sum_of_binary64_complex_component_squares_in_long_double"));
  json_object_object_add(
      object, "rho_definition",
      json_object_new_string(
          "minimum_retained_blocks_divided_by_all_logical_blocks"));
  json_object_object_add(
      object, "ranking_and_tie_break",
      json_object_new_string(
          "descending_block_mass_then_ascending_logical_block_id"));
  json_object_object_add(
      object, "exact_zero_definition",
      json_object_new_string(
          "both_components_compare_equal_to_zero_signed_zero_is_zero"));
  json_object_object_add(
      object, "nonfinite_policy",
      json_object_new_string("fail_closed"));
  json_object_object_add(
      object, "auc_definition",
      json_object_new_string(
          "right_endpoint_rectangle_over_unit_post_gate_intervals"));
  json_object_object_add(
      object, "mass_boundary_certificate_semantics",
      json_object_new_string(
          "approximate_tiers_store_long_double_decimal_boundary_products_"
          "retained_lhs_ge_rhs_previous_lhs_lt_rhs"));
  json_object_object_add(
      object, "sorted_payload_digest_semantics",
      json_object_new_string(
          "sha256_over_domain_geometry_and_mass_sorted_nonzero_block_ids_"
          "with_canonical_zero_binary64_payload_bits"));
  json_object_object_add(
      object, "long_double_max_digits10",
      json_object_new_uint64(
          std::numeric_limits<long double>::max_digits10));
  json_object_object_add(
      object, "block_bits",
      json_object_new_uint64(evidence.block_bits));
  json_object_object_add(
      object, "block_amplitudes",
      json_object_new_uint64(evidence.block_amplitudes));
  json_object_object_add(
      object, "logical_blocks",
      json_object_new_uint64(evidence.logical_blocks));
  json_object_object_add(
      object, "gate_count",
      json_object_new_uint64(evidence.gates.size()));
  json_object_object_add(
      object, "evidence_elapsed_ns",
      json_object_new_double(evidence.elapsed_ns));

  json_object* gates = json_object_new_array_ext(
      JsonArrayCapacity(evidence.gates.size()));
  for (const ReferenceMassGateEvidence& gate : evidence.gates) {
    json_object* gate_object = json_object_new_object();
    const double reference_norm2 =
        static_cast<double>(gate.reference_norm2);
    if (!std::isfinite(reference_norm2) ||
        !(reference_norm2 > 0.0)) {
      json_object_put(gate_object);
      json_object_put(gates);
      json_object_put(object);
      throw std::runtime_error(
          "reference norm2 is not representable in JSON binary64");
    }
    json_object_object_add(
        gate_object, "gate_index",
        json_object_new_uint64(gate.gate_index));
    json_object_object_add(
        gate_object, "reference_norm2",
        json_object_new_double(reference_norm2));
    const std::string reference_norm2_decimal =
        LongDoubleDecimal(gate.reference_norm2);
    json_object_object_add(
        gate_object, "reference_norm2_decimal",
        json_object_new_string(reference_norm2_decimal.c_str()));
    json_object_object_add(
        gate_object, "sorted_nonzero_block_payload_digest",
        json_object_new_string(
            gate.sorted_nonzero_block_payload_digest.c_str()));
    json_object_object_add(
        gate_object, "exact_nonzero_blocks",
        json_object_new_uint64(gate.exact_nonzero_blocks));
    json_object_object_add(
        gate_object, "exact_nonzero_block_ratio",
        json_object_new_double(gate.exact_nonzero_block_ratio));
    json_object* tiers = json_object_new_array_ext(
        JsonArrayCapacity(gate.tiers.size()));
    for (const ReferenceMassTierEvidence& tier : gate.tiers) {
      json_object_array_add(tiers, ReferenceMassTierJson(tier));
    }
    json_object_object_add(gate_object, "tiers", tiers);
    json_object_array_add(gates, gate_object);
  }
  json_object_object_add(object, "gates", gates);

  json_object* summaries = json_object_new_array_ext(
      JsonArrayCapacity(evidence.summaries.size()));
  for (const ReferenceMassTierSummary& summary : evidence.summaries) {
    json_object* summary_object = json_object_new_object();
    json_object_object_add(
        summary_object, "contract_id",
        json_object_new_string(
            sparseq::ToString(summary.contract_id)));
    json_object_object_add(
        summary_object, "target_squared_fidelity_numerator",
        json_object_new_uint64(summary.target_numerator));
    json_object_object_add(
        summary_object, "target_squared_fidelity_denominator",
        json_object_new_uint64(summary.target_denominator));
    json_object_object_add(
        summary_object, "gate_lifetime_k_f_auc_block_gate_steps",
        json_object_new_uint64(
            summary.retained_blocks_auc_block_gate_steps));
    json_object_object_add(
        summary_object, "gate_lifetime_rho_f_auc_gate_steps",
        json_object_new_double(
            summary.retained_block_ratio_auc_gate_steps));
    json_object_object_add(
        summary_object, "mean_k_f",
        json_object_new_double(summary.mean_retained_blocks));
    json_object_object_add(
        summary_object, "mean_rho_f",
        json_object_new_double(summary.mean_retained_block_ratio));
    json_object_object_add(
        summary_object, "minimum_k_f",
        json_object_new_uint64(summary.minimum_retained_blocks));
    json_object_object_add(
        summary_object, "maximum_k_f",
        json_object_new_uint64(summary.maximum_retained_blocks));
    json_object_array_add(summaries, summary_object);
  }
  json_object_object_add(object, "tier_gate_lifetime_summaries", summaries);
  return object;
}

[[nodiscard]] json_object* TraceJson(const sparseq::GateTrace& trace,
                                     std::uint64_t logical_blocks,
                                     const sparseq::Gate& gate) {
  if (logical_blocks == 0U || trace.active_blocks > logical_blocks) {
    throw std::logic_error(
        "gate trace active-block count is inconsistent with state geometry");
  }
  const double active_block_ratio =
      static_cast<double>(trace.active_blocks) /
      static_cast<double>(logical_blocks);
  json_object* object = json_object_new_object();
  json_object_object_add(object, "gate_index",
                         json_object_new_uint64(trace.gate_index));
  json_object_object_add(object, "gate_name",
                         json_object_new_string(trace.gate_name.c_str()));
  const std::string semantic_digest =
      sparseq::GateSemanticDigest(gate);
  const std::string target_signature =
      sparseq::GateTargetSignature(gate);
  const std::string control_signature =
      sparseq::GateControlSignature(gate);
  const std::string algebra_class(
      sparseq::GateAlgebraClass(gate));
  json_object_object_add(
      object, "gate_semantic_digest",
      json_object_new_string(semantic_digest.c_str()));
  json_object_object_add(
      object, "target_signature",
      json_object_new_string(target_signature.c_str()));
  json_object_object_add(
      object, "control_signature",
      json_object_new_string(control_signature.c_str()));
  json_object_object_add(
      object, "algebra_class",
      json_object_new_string(algebra_class.c_str()));
  json_object_object_add(object, "candidate_orbits",
                         json_object_new_uint64(trace.candidate_orbits));
  json_object_object_add(object, "candidate_blocks",
                         json_object_new_uint64(trace.candidate_blocks));
  json_object_object_add(object, "eligible_orbits",
                         json_object_new_uint64(trace.eligible_orbits));
  json_object_object_add(object, "skipped_zero_orbits",
                         json_object_new_uint64(trace.skipped_zero_orbits));
  json_object_object_add(
      object, "input_active_blocks",
      json_object_new_uint64(trace.input_active_blocks));
  json_object_object_add(object, "support_proof",
                         json_object_new_string(
                             sparseq::ToString(trace.support_proof)));
  json_object_object_add(
      object, "orbit_activity_traced",
      json_object_new_boolean(trace.orbit_activity_traced));
  json_object_object_add(
      object, "data_motion",
      json_object_new_string(sparseq::ToString(trace.data_motion)));
  json_object_object_add(object, "payload_stationary",
                         json_object_new_boolean(trace.payload_stationary));
  json_object_object_add(
      object, "payload_traffic_exact",
      json_object_new_boolean(trace.payload_traffic_exact));
  json_object_object_add(
      object, "directory_materialized",
      json_object_new_boolean(trace.directory_materialized));
  json_object_object_add(
      object, "phase_frame_materialized",
      json_object_new_boolean(trace.phase_frame_materialized));
  json_object_object_add(
      object, "finiteness_certificate_scanned",
      json_object_new_boolean(trace.finiteness_certificate_scanned));
  json_object_object_add(
      object, "metadata_program_flushed",
      json_object_new_boolean(trace.metadata_program_flushed));
  json_object_object_add(object, "payload_bytes_read",
                         json_object_new_uint64(trace.payload_bytes_read));
  json_object_object_add(object, "payload_bytes_written",
                         json_object_new_uint64(trace.payload_bytes_written));
  json_object_object_add(object, "metadata_bytes_read",
                         json_object_new_uint64(trace.metadata_bytes_read));
  json_object_object_add(
      object, "metadata_bytes_written",
      json_object_new_uint64(trace.metadata_bytes_written));
  json_object_object_add(
      object, "metadata_epoch_depth",
      json_object_new_uint64(trace.metadata_epoch_depth));
  json_object_object_add(
      object, "metadata_program_actions_pending",
      json_object_new_uint64(trace.metadata_program_actions_pending));
  json_object_object_add(
      object, "metadata_program_actions_flushed",
      json_object_new_uint64(trace.metadata_program_actions_flushed));
  json_object_object_add(
      object, "estimator_authority",
      json_object_new_string(
          sparseq::ToString(trace.estimator_authority)));
  json_object_object_add(
      object, "zero_estimator_prediction_valid",
      json_object_new_boolean(trace.zero_estimator_prediction_valid));
  json_object_object_add(
      object, "zero_estimator_observation_valid",
      json_object_new_boolean(trace.zero_estimator_observation_valid));
  json_object_object_add(
      object, "predicted_candidate_zero_block_ratio",
      trace.zero_estimator_prediction_valid
          ? json_object_new_double(
                trace.predicted_candidate_zero_block_ratio)
          : nullptr);
  json_object_object_add(
      object, "observed_candidate_zero_block_ratio",
      trace.zero_estimator_observation_valid
          ? json_object_new_double(
                trace.observed_candidate_zero_block_ratio)
          : nullptr);
  json_object_object_add(
      object, "estimator_model_maturity",
      trace.zero_estimator_prediction_valid
          ? json_object_new_double(trace.estimator_model_maturity)
          : nullptr);
  json_object_object_add(
      object, "zero_estimator_elapsed_ns",
      json_object_new_double(trace.zero_estimator_elapsed_ns));
  json_object_object_add(
      object, "zero_estimator_observations",
      json_object_new_uint64(trace.zero_estimator_observations));
  json_object_object_add(
      object, "structural_zero_authority",
      json_object_new_string(
          sparseq::ToString(trace.structural_zero_authority)));
  json_object_object_add(
      object, "structural_zero_decisions",
      json_object_new_uint64(trace.structural_zero_decisions));
  json_object_object_add(
      object, "structural_false_zero_events",
      json_object_new_uint64(trace.structural_false_zero_events));
  json_object_object_add(
      object, "sparse_inverse_radix_sort_builds",
      json_object_new_uint64(
          trace.sparse_inverse_radix_sort_builds));
  json_object_object_add(
      object, "sparse_inverse_sorted_validation_builds",
      json_object_new_uint64(
          trace.sparse_inverse_sorted_validation_builds));
  json_object_object_add(
      object, "external_all_active_direct_commits",
      json_object_new_uint64(
          trace.external_all_active_direct_commits));
  json_object_object_add(
      object, "external_diagonal_support_fast_path_commits",
      json_object_new_uint64(
          trace.external_diagonal_support_fast_path_commits));
  json_object_object_add(object, "active_blocks",
                         json_object_new_uint64(trace.active_blocks));
  json_object_object_add(object, "active_block_ratio",
                         json_object_new_double(active_block_ratio));
  json_object_object_add(object, "zero_block_ratio",
                         json_object_new_double(1.0 - active_block_ratio));
  json_object_object_add(
      object, "block_ratio_scope",
      json_object_new_string("all_logical_blocks_in_representation"));
  json_object_object_add(object, "nonzero_amplitudes",
                         json_object_new_uint64(trace.nonzero_amplitudes));
  json_object_object_add(object, "allocated_bytes",
                         json_object_new_uint64(trace.allocated_bytes));
  json_object_object_add(object, "elapsed_ns",
                         json_object_new_double(trace.elapsed_ns));
  return object;
}

[[nodiscard]] json_object* LayoutCostJson(
    const sparseq::LayoutCostBreakdown& cost) {
  json_object* object = json_object_new_object();
  json_object_object_add(object, "total_gates",
                         json_object_new_uint64(cost.total_gates));
  json_object_object_add(
      object, "signed_monomial_gates",
      json_object_new_uint64(cost.signed_monomial_gates));
  json_object_object_add(object, "generic_gates",
                         json_object_new_uint64(cost.generic_gates));
  json_object_object_add(
      object, "internal_target_gates",
      json_object_new_uint64(cost.internal_target_gates));
  json_object_object_add(
      object, "external_target_gates",
      json_object_new_uint64(cost.external_target_gates));
  json_object_object_add(object, "mixed_target_gates",
                         json_object_new_uint64(cost.mixed_target_gates));
  json_object_object_add(
      object, "metadata_only_eligible_gates",
      json_object_new_uint64(cost.metadata_only_eligible_gates));
  json_object_object_add(
      object, "cross_boundary_operand_gates",
      json_object_new_uint64(cost.cross_boundary_operand_gates));
  json_object_object_add(
      object, "weighted_cost_units",
      json_object_new_uint64(cost.weighted_cost_units));
  return object;
}

[[nodiscard]] json_object* ApproximationReceiptJson(
    const sparseq::ApproximationReceipt& receipt,
    std::string_view policy_digest_algorithm) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "schema_version",
      json_object_new_int64(receipt.schema_version));
  json_object_object_add(
      object, "receipt_id",
      json_object_new_uint64(receipt.receipt_id));
  json_object_object_add(
      object, "gate_index",
      json_object_new_uint64(receipt.gate_index));
  json_object_object_add(
      object, "operation_index",
      json_object_new_uint64(receipt.operation_index));
  json_object_object_add(
      object, "pre_semantic_generation",
      json_object_new_uint64(receipt.pre_semantic_generation));
  json_object_object_add(
      object, "post_semantic_generation",
      json_object_new_uint64(receipt.post_semantic_generation));
  json_object_object_add(
      object, "contract_id",
      json_object_new_string(sparseq::ToString(receipt.contract_id)));
  json_object_object_add(
      object, "method",
      json_object_new_string(sparseq::ToString(receipt.method)));
  json_object_object_add(
      object, "candidate_pre_norm2_lower",
      json_object_new_double(
          receipt.debit.candidate_pre_norm2_lower));
  json_object_object_add(
      object, "removed_norm2_upper",
      json_object_new_double(receipt.debit.removed_norm2_upper));
  json_object_object_add(
      object, "removed_mass_fraction_upper",
      json_object_new_double(
          receipt.debit.removed_mass_fraction_upper));
  json_object_object_add(
      object, "local_overlap_abs_lower",
      json_object_new_double(receipt.debit.local_overlap_abs_lower));
  json_object_object_add(
      object, "local_fidelity_squared_lower",
      json_object_new_double(
          receipt.debit.local_fidelity_squared_lower));
  json_object_object_add(
      object, "trace_distance_debit_upper",
      json_object_new_double(
          receipt.debit.trace_distance_debit_upper));
  json_object_object_add(
      object, "cumulative_debit_before",
      json_object_new_double(receipt.cumulative_debit_before));
  json_object_object_add(
      object, "cumulative_debit_after",
      json_object_new_double(receipt.cumulative_debit_after));
  const std::string digest =
      PolicyDigestString(
          receipt.policy_digest, policy_digest_algorithm);
  json_object_object_add(
      object, "policy_digest",
      json_object_new_string(digest.c_str()));
  json_object_object_add(
      object, "policy_digest_algorithm",
      json_object_new_string(
          std::string(policy_digest_algorithm).c_str()));
  return object;
}

#ifdef SPARSEQ_HAS_CUDA
[[nodiscard]] json_object* ApproximationSelectionWitnessJson(
    const sparseq::ApproximationSelectionWitness& witness,
    std::string_view policy_digest_algorithm) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "schema_version",
      json_object_new_uint64(witness.schema_version));
  json_object_object_add(
      object, "receipt_id",
      json_object_new_uint64(witness.receipt_id));
  json_object_object_add(
      object, "gate_index",
      json_object_new_uint64(witness.gate_index));
  json_object_object_add(
      object, "operation_index",
      json_object_new_uint64(witness.operation_index));
  json_object_object_add(
      object, "pre_semantic_generation",
      json_object_new_uint64(
          witness.pre_semantic_generation));
  const std::string policy_digest = PolicyDigestString(
      witness.policy_digest, policy_digest_algorithm);
  json_object_object_add(
      object, "policy_digest",
      json_object_new_string(policy_digest.c_str()));
  json_object_object_add(
      object, "policy_digest_algorithm",
      json_object_new_string(
          std::string(policy_digest_algorithm).c_str()));
  json_object_object_add(
      object, "approximately_deleted_logical_block_count",
      json_object_new_uint64(
          witness.approximately_deleted_logical_block_count));
  const std::string selection_digest = PolicyDigestString(
      witness.selection_digest, "sha256");
  json_object_object_add(
      object, "selection_digest",
      json_object_new_string(selection_digest.c_str()));
  json_object_object_add(
      object, "selection_digest_algorithm",
      json_object_new_string("sha256"));
  json_object_object_add(
      object, "selection_digest_scope",
      json_object_new_string(
          "domain_length_and_domain_then_count_then_strictly_increasing_"
          "logical_block_ids_all_uint64_little_endian"));
  const std::string binding_digest = PolicyDigestString(
      witness.receipt_selection_binding_digest, "sha256");
  json_object_object_add(
      object, "receipt_selection_binding_digest",
      json_object_new_string(binding_digest.c_str()));
  json_object_object_add(
      object, "receipt_selection_binding_digest_algorithm",
      json_object_new_string("sha256"));
  json_object_object_add(
      object, "receipt_selection_binding_semantics",
      json_object_new_string(
          "receipt_coordinates_and_policy_digest_plus_selected_logical_"
          "block_count_and_digest_not_full_receipt_numeric_fields"));
  json_object_object_add(
      object, "receipt_selection_binding_digest_scope",
      json_object_new_string(
          "domain_length_and_domain_then_receipt_id_gate_index_operation_"
          "index_pre_semantic_generation_policy_digest_approximately_"
          "deleted_count_and_selection_digest"));
  return object;
}
#endif

[[nodiscard]] json_object* ApproximationCountersJson(
    const sparseq::BudgetedApproximationCounters& counters) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "policy_attempts",
      json_object_new_uint64(counters.policy_attempts));
  json_object_object_add(
      object, "approximation_commits",
      json_object_new_uint64(counters.approximation_commits));
  json_object_object_add(
      object, "exact_commits",
      json_object_new_uint64(counters.exact_commits));
  json_object_object_add(
      object, "interval_exact_commits",
      json_object_new_uint64(counters.interval_exact_commits));
  json_object_object_add(
      object, "exact_contract_commits",
      json_object_new_uint64(counters.exact_contract_commits));
  json_object_object_add(
      object, "no_prune_exact_commits",
      json_object_new_uint64(counters.no_prune_exact_commits));
  json_object_object_add(
      object, "exact_contract_fallbacks",
      json_object_new_uint64(counters.exact_contract_fallbacks));
  json_object_object_add(
      object, "policy_fallbacks",
      json_object_new_uint64(counters.policy_fallbacks));
  json_object_object_add(
      object, "budget_fallbacks",
      json_object_new_uint64(counters.budget_fallbacks));
  json_object_object_add(
      object, "nonfinite_fallbacks",
      json_object_new_uint64(counters.nonfinite_fallbacks));
  json_object_object_add(
      object, "arithmetic_overflow_fallbacks",
      json_object_new_uint64(
          counters.arithmetic_overflow_fallbacks));
  json_object_object_add(
      object, "zero_norm_fallbacks",
      json_object_new_uint64(counters.zero_norm_fallbacks));
  json_object_object_add(
      object, "approximately_deleted_blocks",
      json_object_new_uint64(counters.approximately_deleted_blocks));
  json_object_object_add(
      object, "candidate_rebuilds",
      json_object_new_uint64(counters.candidate_rebuilds));
  json_object_object_add(
      object, "poisoned_failures",
      json_object_new_uint64(counters.poisoned_failures));
  return object;
}

#ifdef SPARSEQ_HAS_CUDA
[[nodiscard]] json_object* CudaBudgetedPruningCountersJson(
    const sparseq::CudaBudgetedPruningCounters& counters) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "mass_measurements",
      json_object_new_uint64(counters.mass_measurements));
  json_object_object_add(
      object, "support_only_scans",
      json_object_new_uint64(counters.support_only_scans));
  json_object_object_add(
      object, "support_only_candidate_blocks",
      json_object_new_uint64(counters.support_only_candidate_blocks));
  json_object_object_add(
      object, "structural_zero_witnessed_decisions",
      json_object_new_uint64(
          counters.structural_zero_witnessed_decisions));
  json_object_object_add(
      object, "structural_false_zero_vetoes",
      json_object_new_uint64(
          counters.structural_false_zero_vetoes));
  json_object_object_add(
      object, "structural_zero_witness_payload_bytes_read",
      json_object_new_uint64(
          counters.structural_zero_witness_payload_bytes_read));
  json_object_object_add(
      object, "projection_points",
      json_object_new_uint64(counters.projection_points));
  json_object_object_add(
      object, "device_radix_sorts",
      json_object_new_uint64(counters.device_radix_sorts));
  json_object_object_add(
      object, "approximation_commits",
      json_object_new_uint64(counters.approximation_commits));
  json_object_object_add(
      object, "shadow_projection_attempts",
      json_object_new_uint64(counters.shadow_projection_attempts));
  json_object_object_add(
      object, "shadow_admissions",
      json_object_new_uint64(counters.shadow_admissions));
  json_object_object_add(
      object, "shadow_publication_vetoes",
      json_object_new_uint64(counters.shadow_publication_vetoes));
  json_object_object_add(
      object, "shadow_proposed_approximately_deleted_blocks",
      json_object_new_uint64(
          counters.shadow_proposed_approximately_deleted_blocks));
  json_object_object_add(
      object, "shadow_no_delete_exact_commits",
      json_object_new_uint64(
          counters.shadow_no_delete_exact_commits));
  json_object_object_add(
      object, "shadow_restore_passes",
      json_object_new_uint64(counters.shadow_restore_passes));
  json_object_object_add(
      object, "shadow_restore_device_kernel_launches",
      json_object_new_uint64(
          counters.shadow_restore_device_kernel_launches));
  json_object_object_add(
      object, "shadow_restore_host_scalar_bytes",
      json_object_new_uint64(
          counters.shadow_restore_host_scalar_bytes));
  json_object_object_add(
      object, "shadow_restore_elapsed_ns",
      json_object_new_double(counters.shadow_restore_elapsed_ns));
  json_object_object_add(
      object, "selection_witness_captures",
      json_object_new_uint64(
          counters.selection_witness_captures));
  json_object_object_add(
      object, "selection_witness_device_to_host_bytes",
      json_object_new_uint64(
          counters.selection_witness_device_to_host_bytes));
  json_object_object_add(
      object, "selection_witness_elapsed_ns",
      json_object_new_double(
          counters.selection_witness_elapsed_ns));
  json_object_object_add(
      object, "exact_commits",
      json_object_new_uint64(counters.exact_commits));
  json_object_object_add(
      object, "interval_exact_commits",
      json_object_new_uint64(counters.interval_exact_commits));
  json_object_object_add(
      object, "exact_contract_commits",
      json_object_new_uint64(counters.exact_contract_commits));
  json_object_object_add(
      object, "no_prune_exact_commits",
      json_object_new_uint64(counters.no_prune_exact_commits));
  json_object_object_add(
      object, "budget_fallbacks",
      json_object_new_uint64(counters.budget_fallbacks));
  json_object_object_add(
      object, "nonfinite_fallbacks",
      json_object_new_uint64(counters.nonfinite_fallbacks));
  json_object_object_add(
      object, "arithmetic_fallbacks",
      json_object_new_uint64(counters.arithmetic_fallbacks));
  json_object_object_add(
      object, "exact_zero_blocks_deleted",
      json_object_new_uint64(
          counters.exact_zero_blocks_deleted));
  json_object_object_add(
      object, "approximately_deleted_blocks",
      json_object_new_uint64(
          counters.approximately_deleted_blocks));
  json_object_object_add(
      object, "device_compactions",
      json_object_new_uint64(counters.device_compactions));
  json_object_object_add(
      object, "device_renormalizations",
      json_object_new_uint64(
          counters.device_renormalizations));
  json_object_object_add(
      object, "signed_monomial_fast_path_gates",
      json_object_new_uint64(
          counters.signed_monomial_fast_path_gates));
  json_object_object_add(
      object, "signed_monomial_single_support_gates",
      json_object_new_uint64(
          counters.signed_monomial_single_support_gates));
  json_object_object_add(
      object, "signed_monomial_block_mapping_gates",
      json_object_new_uint64(
          counters.signed_monomial_block_mapping_gates));
  json_object_object_add(
      object, "signed_monomial_id_radix_sorts",
      json_object_new_uint64(
          counters.signed_monomial_id_radix_sorts));
  json_object_object_add(
      object, "pruning_bypassed_gates",
      json_object_new_uint64(
          counters.pruning_bypassed_gates));
  json_object_object_add(
      object, "host_scalar_bytes",
      json_object_new_uint64(counters.host_scalar_bytes));
  json_object_object_add(
      object, "pruning_payload_bytes_read",
      json_object_new_uint64(
          counters.pruning_payload_bytes_read));
  json_object_object_add(
      object, "pruning_payload_bytes_written",
      json_object_new_uint64(
          counters.pruning_payload_bytes_written));
  json_object_object_add(
      object, "mass_epoch_opportunities",
      json_object_new_uint64(
          counters.mass_epoch_opportunities));
  json_object_object_add(
      object, "mass_epoch_schedule_ood_fallbacks",
      json_object_new_uint64(
          counters.mass_epoch_schedule_ood_fallbacks));
  json_object_object_add(
      object, "roi_preflight_vetoes",
      json_object_new_uint64(counters.roi_preflight_vetoes));
  json_object_object_add(
      object, "roi_evaluations",
      json_object_new_uint64(counters.roi_evaluations));
  json_object_object_add(
      object, "roi_admissions",
      json_object_new_uint64(counters.roi_admissions));
  json_object_object_add(
      object, "roi_vetoes",
      json_object_new_uint64(counters.roi_vetoes));
  json_object_object_add(
      object, "roi_proposed_approximately_deleted_blocks",
      json_object_new_uint64(
          counters.roi_proposed_approximately_deleted_blocks));
  json_object_object_add(
      object, "roi_predicted_avoided_block_gate_uses",
      json_object_new_uint64(
          counters.roi_predicted_avoided_block_gate_uses));
  json_object_object_add(
      object, "projection_workspace_retirements",
      json_object_new_uint64(
          counters.projection_workspace_retirements));
  json_object_object_add(
      object, "logical_publication_spare_bytes_retired",
      json_object_new_uint64(
          counters.logical_publication_spare_bytes_retired));
  json_object_object_add(
      object, "projection_workspace_peak_bytes",
      json_object_new_uint64(
          counters.projection_workspace_peak_bytes));
  json_object_object_add(
      object, "total_pruning_elapsed_ns",
      json_object_new_double(
          counters.total_pruning_elapsed_ns));
  return object;
}
#endif

#ifdef SPARSEQ_HAS_CUQUANTUM
[[nodiscard]] json_object* PortfolioDecisionJson(
    const sparseq::PortfolioDecisionTelemetry& decision) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "gate_index",
      json_object_new_uint64(decision.gate_index));
  json_object_object_add(
      object, "gate_semantic_digest",
      json_object_new_string(
          decision.gate_semantic_digest.c_str()));
  json_object_object_add(
      object, "cost_class_key",
      json_object_new_string(decision.cost_class_key.c_str()));
  json_object_object_add(
      object, "online_choice",
      json_object_new_string(
          sparseq::ToString(decision.online_choice)));
  json_object_object_add(
      object, "reason",
      json_object_new_string(
          sparseq::ToString(decision.reason)));
  json_object_object_add(
      object, "curve_matched",
      json_object_new_boolean(decision.curve_matched));
  json_object_object_add(
      object, "schedule_matched",
      json_object_new_boolean(decision.schedule_matched));
  json_object_object_add(
      object, "active_block_ratio_valid",
      json_object_new_boolean(
          decision.active_block_ratio_valid));
  json_object_object_add(
      object, "density_in_domain",
      json_object_new_boolean(decision.density_in_domain));
  json_object_object_add(
      object, "predicted_dense_win",
      json_object_new_boolean(decision.predicted_dense_win));
  json_object_object_add(
      object, "horizon_in_domain",
      json_object_new_boolean(decision.horizon_in_domain));
  json_object_object_add(
      object, "offline_oracle_prefers_vendor",
      json_object_new_boolean(
          decision.offline_oracle_prefers_vendor));
  json_object_object_add(
      object, "conversion_triggered",
      json_object_new_boolean(decision.conversion_triggered));
  json_object_object_add(
      object, "active_block_ratio",
      json_object_new_double(decision.active_block_ratio));
  json_object_object_add(
      object, "predicted_sparse_gate_ns",
      json_object_new_double(
          decision.predicted_sparse_gate_ns));
  json_object_object_add(
      object, "predicted_vendor_gate_ns",
      json_object_new_double(
          decision.predicted_vendor_gate_ns));
  json_object_object_add(
      object, "predicted_offline_oracle_gate_ns",
      json_object_new_double(
          decision.predicted_offline_oracle_gate_ns));
  json_object_object_add(
      object, "consecutive_dense_wins",
      json_object_new_int64(
          decision.consecutive_dense_wins));
  json_object_object_add(
      object, "remaining_gates",
      json_object_new_uint64(decision.remaining_gates));
  json_object_object_add(
      object, "horizon_covered_gates",
      json_object_new_uint64(
          decision.horizon_covered_gates));
  json_object_object_add(
      object, "predicted_remaining_fixed_sparse_ns",
      json_object_new_double(
          decision.predicted_remaining_fixed_sparse_ns));
  json_object_object_add(
      object, "predicted_remaining_fixed_vendor_ns",
      json_object_new_double(
          decision.predicted_remaining_fixed_vendor_ns));
  json_object_object_add(
      object, "predicted_remaining_offline_oracle_ns",
      json_object_new_double(
          decision.predicted_remaining_offline_oracle_ns));
  json_object_object_add(
      object, "predicted_online_counterfactual_ns",
      json_object_new_double(
          decision.predicted_online_counterfactual_ns));
  json_object_object_add(
      object, "predicted_regret_input_ns",
      json_object_new_double(
          decision.predicted_regret_input_ns));
  json_object_object_add(
      object, "calibrated_conversion_ns",
      json_object_new_double(
          decision.calibrated_conversion_ns));
  json_object_object_add(
      object, "selector_elapsed_ns",
      json_object_new_double(decision.selector_elapsed_ns));
  return object;
}

[[nodiscard]] json_object* PortfolioSelectorJson(
    const sparseq::PortfolioSelectorTelemetry& telemetry) {
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "sparse_decision_gates",
      json_object_new_uint64(
          telemetry.sparse_decision_gates));
  json_object_object_add(
      object, "matched_signature_gates",
      json_object_new_uint64(
          telemetry.matched_signature_gates));
  json_object_object_add(
      object, "signature_ood_gates",
      json_object_new_uint64(telemetry.signature_ood_gates));
  json_object_object_add(
      object, "schedule_ood_gates",
      json_object_new_uint64(telemetry.schedule_ood_gates));
  json_object_object_add(
      object, "density_ood_gates",
      json_object_new_uint64(telemetry.density_ood_gates));
  json_object_object_add(
      object, "horizon_ood_evaluations",
      json_object_new_uint64(
          telemetry.horizon_ood_evaluations));
  json_object_object_add(
      object, "predicted_dense_win_gates",
      json_object_new_uint64(
          telemetry.predicted_dense_win_gates));
  json_object_object_add(
      object, "break_even_evaluations",
      json_object_new_uint64(
          telemetry.break_even_evaluations));
  json_object_object_add(
      object, "amortized_conversion_decisions",
      json_object_new_uint64(
          telemetry.amortized_conversion_decisions));
  json_object_object_add(
      object, "nonamortized_conversion_decisions",
      json_object_new_uint64(
          telemetry.nonamortized_conversion_decisions));
  json_object_object_add(
      object, "predicted_fixed_sparse_prefix_ns",
      json_object_new_double(
          telemetry.predicted_fixed_sparse_prefix_ns));
  json_object_object_add(
      object, "predicted_fixed_vendor_prefix_ns",
      json_object_new_double(
          telemetry.predicted_fixed_vendor_prefix_ns));
  json_object_object_add(
      object, "predicted_offline_oracle_prefix_ns",
      json_object_new_double(
          telemetry.predicted_offline_oracle_prefix_ns));
  json_object_object_add(
      object, "predicted_online_prefix_ns",
      json_object_new_double(
          telemetry.predicted_online_prefix_ns));
  json_object_object_add(
      object, "selector_elapsed_ns",
      json_object_new_double(telemetry.selector_elapsed_ns));
  json_object_object_add(
      object, "decision_domain_coverage",
      json_object_new_double(
          telemetry.decision_domain_coverage()));
  json_object* decisions = json_object_new_array_ext(
      JsonArrayCapacity(telemetry.decisions.size()));
  for (const sparseq::PortfolioDecisionTelemetry& decision :
       telemetry.decisions) {
    json_object_array_add(
        decisions, PortfolioDecisionJson(decision));
  }
  json_object_object_add(object, "decisions", decisions);
  return object;
}
#endif

[[nodiscard]] json_object* AutoPlanTelemetryJson(const Options& options) {
  if (!options.auto_plan_decision.has_value()) {
    throw std::logic_error(
        "pre-run automatic selector telemetry is unavailable");
  }
  const AutoPlanDecision& decision = *options.auto_plan_decision;
  const bool expected_sparse =
      options.deferred_monomial_epoch &&
      options.affine_phase_compiler &&
      decision.signed_monomial_gate_count > decision.gate_count / 2U;
  if (decision.gate_count == 0U ||
      decision.signed_monomial_gate_count > decision.gate_count ||
      decision.selected_sparse != expected_sparse ||
      options.wire_layout != AutoPlanSelectedWireLayout(decision) ||
      options.requested_wire_layout != "automatic" ||
      options.auto_plan_schedule_semantic_digest.size() != 71U ||
      !options.auto_plan_schedule_semantic_digest.starts_with("sha256:") ||
      !std::isfinite(options.auto_plan_selector_elapsed_ns) ||
      options.auto_plan_selector_elapsed_ns < 0.0) {
    throw std::logic_error(
        "pre-run automatic selector decision changed after planning");
  }
  const double fraction =
      static_cast<double>(decision.signed_monomial_gate_count) /
      static_cast<double>(decision.gate_count);
  json_object* object = json_object_new_object();
  json_object_object_add(
      object, "schema_version", json_object_new_uint64(1U));
  json_object_object_add(
      object, "policy",
      json_object_new_string(kPlanMajorityController.data()));
  json_object_object_add(
      object, "decision_scope",
      json_object_new_string(
          "scheduled_logical_circuit_before_wire_layout"));
  json_object_object_add(
      object, "selected_backend",
      json_object_new_string(
          AutoPlanSelectedBackend(decision).data()));
  json_object_object_add(
      object, "selected_wire_layout",
      json_object_new_string(
          AutoPlanSelectedWireLayout(decision).data()));
  json_object_object_add(
      object, "requested_wire_layout",
      json_object_new_string(options.requested_wire_layout.c_str()));
  json_object_object_add(
      object, "decision_reason",
      json_object_new_string(
          decision.selected_sparse
              ? "strict_majority_with_sparse_batching_enabled"
              : "dense_fail_closed"));
  json_object_object_add(
      object, "gate_count",
      json_object_new_uint64(decision.gate_count));
  json_object_object_add(
      object, "signed_monomial_gate_count",
      json_object_new_uint64(
          decision.signed_monomial_gate_count));
  json_object_object_add(
      object, "signed_monomial_gate_fraction",
      json_object_new_double(fraction));
  json_object_object_add(
      object, "sparse_threshold_numerator",
      json_object_new_uint64(1U));
  json_object_object_add(
      object, "sparse_threshold_denominator",
      json_object_new_uint64(2U));
  json_object_object_add(
      object, "threshold_comparison",
      json_object_new_string("strictly_greater"));
  json_object_object_add(
      object, "tie_break",
      json_object_new_string("dense_cuquantum"));
  json_object_object_add(
      object, "deferred_monomial_epoch_required",
      json_object_new_boolean(true));
  json_object_object_add(
      object, "affine_phase_compiler_required",
      json_object_new_boolean(true));
  json_object_object_add(
      object, "deferred_monomial_epoch_enabled",
      json_object_new_boolean(options.deferred_monomial_epoch));
  json_object_object_add(
      object, "affine_phase_compiler_enabled",
      json_object_new_boolean(options.affine_phase_compiler));
  json_object_object_add(
      object, "runtime_gate_selector_evaluations",
      json_object_new_uint64(0U));
  json_object_object_add(
      object, "scheduled_logical_circuit_semantic_digest",
      json_object_new_string(
          options.auto_plan_schedule_semantic_digest.c_str()));
  if (!options.plan_only) {
    json_object_object_add(
        object, "selector_elapsed_ns",
        json_object_new_double(
            options.auto_plan_selector_elapsed_ns));
  }
  return object;
}

void WriteResult(const Options& options,
                 const sparseq::Circuit& logical_circuit,
                 const sparseq::GateSchedulePlan& schedule_plan,
                 const sparseq::Circuit& execution_circuit,
                 const sparseq::WireLayoutPlan& layout_plan,
                 double layout_preprocessing_elapsed_ns,
                 const sparseq::Backend& backend,
                 const std::optional<double>& elapsed_ns,
                 const std::optional<Accuracy>& accuracy,
                 const std::optional<double>& achieved_final_fidelity,
                 const std::optional<FinalStateObservableAccuracy>&
                     final_state_observable_accuracy,
                 const std::optional<FinalStateEvidence>& final_state_evidence,
                 std::span<const PerGateStateDigestEvidence>
                     per_gate_state_digest_trace,
                 const std::optional<
                     ReferenceBlockMassConcentrationEvidence>&
                     reference_mass_concentration,
                 const std::string& accuracy_scope,
                 const NumericalBudget& numerical_budget,
                 const PlatformInfo& platform,
                 const std::string& status,
                 const std::optional<std::string>& termination_reason,
                 const std::optional<std::string>&
                     failure_backend_fence_status) {
  if ((status == "PASS") != !termination_reason.has_value() ||
      (status == "PASS") != !failure_backend_fence_status.has_value()) {
    throw std::logic_error(
        "result status, termination reason, and failure fence evidence "
        "are inconsistent");
  }
  if ((status == "PASS" && !elapsed_ns.has_value()) ||
      (elapsed_ns.has_value() &&
       (!std::isfinite(*elapsed_ns) || *elapsed_ns < 0.0))) {
    throw std::logic_error(
        "result timing availability or value is inconsistent");
  }
  if ((accuracy.has_value() &&
       (!std::isfinite(accuracy->fidelity) ||
        accuracy->fidelity < 0.0 || accuracy->fidelity > 1.0)) ||
      (achieved_final_fidelity.has_value() &&
       (!std::isfinite(*achieved_final_fidelity) ||
        *achieved_final_fidelity < 0.0 ||
        *achieved_final_fidelity > 1.0))) {
    throw std::logic_error(
        "validated measured squared fidelity is outside [0, 1]");
  }
  if ((!options.per_gate_state_digest_trace &&
       !per_gate_state_digest_trace.empty()) ||
      (status == "PASS" &&
       options.per_gate_state_digest_trace &&
       per_gate_state_digest_trace.size() !=
           execution_circuit.gates.size())) {
    throw std::logic_error(
        "per-gate state digest trace request and evidence cardinality "
        "are inconsistent");
  }
  for (std::size_t index = 0U;
       index < per_gate_state_digest_trace.size(); ++index) {
    if (per_gate_state_digest_trace[index].gate_index != index) {
      throw std::logic_error(
          "per-gate state digest trace is not a contiguous gate prefix");
    }
  }
  if (failure_backend_fence_status.has_value() &&
      *failure_backend_fence_status !=
          "not_required_before_backend_gate_attempt" &&
      *failure_backend_fence_status !=
          "completed_before_failure_elapsed_measurement" &&
      *failure_backend_fence_status !=
          "already_completed_before_failure_elapsed_measurement") {
    throw std::logic_error(
        "failure evidence requires a completed or unnecessary backend "
        "fence");
  }
  constexpr std::string_view kPerGateAccuracyScope{
      "per_gate_cpu_dense_differential"};
  constexpr std::string_view kScheduledPerGateAndOriginalFinalAccuracyScope{
      "per_gate_scheduled_cpu_dense_and_original_order_final_differential"};
  const bool scheduled_per_gate_and_original_final =
      accuracy_scope == kScheduledPerGateAndOriginalFinalAccuracyScope;
  const bool verified_each_gate =
      accuracy_scope == kPerGateAccuracyScope ||
      scheduled_per_gate_and_original_final;
  const bool verified_final_state =
      accuracy_scope.rfind("final_state_", 0U) == 0U ||
      accuracy_scope == kPerGateAccuracyScope ||
      scheduled_per_gate_and_original_final;
  const char* timing_scope =
      "backend gate application loop plus explicit backend finalization; "
      "final validation excluded";
  if (scheduled_per_gate_and_original_final) {
    timing_scope =
        "scheduled backend and CPU-dense gate application loops plus "
        "scheduled CPU-dense per-gate differential verification, "
        "original-order CPU-dense gate application loop, and explicit "
        "finalization; exact-reference block-mass concentration is paused "
        "out of this interval; scheduled and original-order final-state "
        "exports and comparisons, distribution, and observable metrics are "
        "performed after and excluded from this timer";
  } else if (accuracy_scope == kPerGateAccuracyScope) {
    timing_scope =
        "backend gate application plus CPU per-gate differential "
        "verification and explicit backend finalization; exact-reference "
        "block-mass concentration is paused out of this interval; "
        "final-state exports, comparison, distribution, and observable "
        "metrics are performed after and excluded from this timer";
  } else if (accuracy_scope.rfind("final_state_", 0U) == 0U) {
    timing_scope =
        "backend and verification-backend gate application loops plus "
        "explicit finalization; final exports, digest, and comparison "
        "excluded; distribution and observable metrics are also performed "
        "after and excluded";
  }
  if (status != "PASS") {
    timing_scope =
        "not_comparable_failure_record_primary_timing_unavailable";
  }
  JsonOwner root(json_object_new_object());
  json_object_object_add(root.get(), "schema_version", json_object_new_int(1));
  json_object_object_add(root.get(), "record_type",
                         json_object_new_string("run"));
  json_object_object_add(root.get(), "benchmark",
                         json_object_new_string(
                             options.circuit_path.empty()
                                 ? options.builtin.c_str()
                                 : "file"));
  const std::string backend_name =
      IsBudgetedBackend(options.backend) ||
              options.backend == "auto_cuda_cuquantum_plan"
          ? options.backend
          : std::string(backend.name());
  json_object_object_add(root.get(), "backend",
                         json_object_new_string(backend_name.c_str()));
  json_object_object_add(root.get(), "precision",
                         json_object_new_string(sparseq::ToString(
                             backend.precision())));
  json_object_object_add(root.get(), "qubits",
                         json_object_new_int64(logical_circuit.num_qubits));
  json_object_object_add(root.get(), "block_bits",
                         json_object_new_int64(options.block_bits));
  json_object_object_add(root.get(), "wire_layout",
                         json_object_new_string(options.wire_layout.c_str()));
  json_object_object_add(
      root.get(), "requested_wire_layout",
      json_object_new_string(
          options.requested_wire_layout.c_str()));
  json_object_object_add(
      root.get(), "wire_layout_digest",
      json_object_new_string(
          WireLayoutDigest(layout_plan.logical_to_physical).c_str()));
  json_object* wire_map = json_object_new_array_ext(
      JsonArrayCapacity(layout_plan.logical_to_physical.size()));
  for (const std::uint32_t physical :
       layout_plan.logical_to_physical) {
    json_object_array_add(wire_map, json_object_new_int64(physical));
  }
  json_object_object_add(
      root.get(), "wire_layout_logical_to_physical", wire_map);
  json_object_object_add(
      root.get(), "wire_layout_original_cost",
      LayoutCostJson(layout_plan.original_cost));
  json_object_object_add(
      root.get(), "wire_layout_planned_cost",
      LayoutCostJson(layout_plan.planned_cost));
  json_object_object_add(
      root.get(), "wire_layout_accepted_local_search_swaps",
      json_object_new_uint64(layout_plan.accepted_local_search_swaps));
  json_object_object_add(
      root.get(), "wire_layout_evaluated_layouts",
      json_object_new_uint64(layout_plan.evaluated_layouts));
  json_object_object_add(
      root.get(), "wire_layout_preprocessing_elapsed_ns",
      json_object_new_double(layout_preprocessing_elapsed_ns));
  json_object_object_add(
      root.get(), "gate_schedule",
      json_object_new_string(
          sparseq::ToString(options.gate_schedule)));
  json_object_object_add(
      root.get(), "gate_schedule_cost_model",
      json_object_new_string(
          options.gate_schedule ==
                  sparseq::GateScheduleMode::kIdentity
              ? "not_applicable"
              : "proof_gated_locality_only_zero_latency_cost"));
  json_object_object_add(
      root.get(), "gate_schedule_preprocessing_elapsed_ns",
      json_object_new_double(schedule_plan.preprocessing_elapsed_ns));
  json_object_object_add(
      root.get(), "gate_schedule_original_predicted_execution_ns",
      json_object_new_double(
          schedule_plan.original_predicted_execution_ns));
  json_object_object_add(
      root.get(), "gate_schedule_scheduled_predicted_execution_ns",
      json_object_new_double(
          schedule_plan.scheduled_predicted_execution_ns));
  json_object_object_add(
      root.get(), "gate_schedule_amortized_predicted_net_savings_ns",
      json_object_new_double(
          schedule_plan.amortized_predicted_net_savings_ns));
  json_object_object_add(
      root.get(), "gate_schedule_recommended_by_net_cost",
      json_object_new_boolean(
          schedule_plan.recommended_by_net_cost));
  json_object_object_add(
      root.get(), "gate_schedule_dependency_count",
      json_object_new_uint64(schedule_plan.dependencies.size()));
  json_object_object_add(
      root.get(), "gate_schedule_reordered_pair_proof_count",
      json_object_new_uint64(
          schedule_plan.reordered_pair_proofs.size()));
  json_object_object_add(
      root.get(), "gate_schedule_search_states_evaluated",
      json_object_new_uint64(
          schedule_plan.search_states_evaluated));
  json_object_object_add(
      root.get(), "gate_schedule_exact_action_assignments_checked",
      json_object_new_uint64(
          schedule_plan.exact_action_assignments_checked));
  json_object_object_add(
      root.get(), "gate_schedule_action_proofs_skipped_by_budget",
      json_object_new_uint64(
          schedule_plan.action_proofs_skipped_by_budget));
  json_object_object_add(
      root.get(), "gate_schedule_search_truncated",
      json_object_new_boolean(schedule_plan.search_truncated));
  json_object* scheduled_to_original = json_object_new_array_ext(
      JsonArrayCapacity(
          schedule_plan.scheduled_to_original.size()));
  for (const std::size_t original :
       schedule_plan.scheduled_to_original) {
    json_object_array_add(
        scheduled_to_original, json_object_new_uint64(original));
  }
  json_object_object_add(
      root.get(), "gate_schedule_scheduled_to_original",
      scheduled_to_original);
  json_object* schedule_proofs = json_object_new_array_ext(
      JsonArrayCapacity(
          schedule_plan.reordered_pair_proofs.size()));
  for (const sparseq::GateCommutationProof& proof :
       schedule_plan.reordered_pair_proofs) {
    json_object* proof_json = json_object_new_object();
    json_object_object_add(
        proof_json, "first_original_index",
        json_object_new_uint64(proof.first_original_index));
    json_object_object_add(
        proof_json, "second_original_index",
        json_object_new_uint64(proof.second_original_index));
    json_object_object_add(
        proof_json, "kind",
        json_object_new_string(sparseq::ToString(proof.kind)));
    json_object_object_add(
        proof_json, "basis_assignments_checked",
        json_object_new_uint64(
            proof.basis_assignments_checked));
    json_object_object_add(
        proof_json, "first_gate_digest",
        json_object_new_string(proof.first_gate_digest.c_str()));
    json_object_object_add(
        proof_json, "second_gate_digest",
        json_object_new_string(proof.second_gate_digest.c_str()));
    json_object* resources = json_object_new_array_ext(
        JsonArrayCapacity(proof.resource_union.size()));
    for (const std::uint32_t resource : proof.resource_union) {
      json_object_array_add(
          resources, json_object_new_uint64(resource));
    }
    json_object_object_add(
        proof_json, "resource_union", resources);
    json_object_array_add(schedule_proofs, proof_json);
  }
  json_object_object_add(
      root.get(), "gate_schedule_reordered_pair_proofs",
      schedule_proofs);
  json_object_object_add(
      root.get(), "scheduled_logical_circuit_digest",
      json_object_new_string(
          sparseq::CircuitDigest(
              schedule_plan.scheduled_circuit)
              .c_str()));
  json_object_object_add(
      root.get(), "scheduled_logical_circuit_semantic_digest",
      json_object_new_string(
          CircuitSemanticDigest(
              schedule_plan.scheduled_circuit)
              .c_str()));
  json_object_object_add(root.get(), "requested_depth",
                         json_object_new_int64(options.depth));
  json_object_object_add(root.get(), "requested_active_qubits",
                         json_object_new_int64(options.active_qubits));
  json_object_object_add(root.get(), "requested_epochs",
                         json_object_new_int64(options.epochs));
  json_object_object_add(
      root.get(), "gate_trace_reserve",
      json_object_new_uint64(options.gate_trace_reserve));
  json_object_object_add(
      root.get(), "trace_orbit_activity",
      json_object_new_boolean(options.trace_orbit_activity));
  json_object_object_add(
      root.get(), "certified_support_fast_path",
      json_object_new_boolean(options.certified_support));
  json_object_object_add(
      root.get(), "internal_all_active_direct_commit",
      json_object_new_boolean(options.internal_all_active_direct_commit));
  json_object_object_add(
      root.get(), "external_all_active_direct_commit",
      json_object_new_boolean(options.external_all_active_direct_commit));
  json_object_object_add(
      root.get(), "external_diagonal_support_fast_path",
      json_object_new_boolean(
          options.external_diagonal_support_fast_path));
  const std::string execution_policy_digest =
      ExecutionPolicyDigest(options);
  json_object_object_add(
      root.get(), "execution_policy_digest",
      json_object_new_string(execution_policy_digest.c_str()));
  json_object_object_add(
      root.get(), "execution_policy_digest_algorithm",
      json_object_new_string("sha256"));
  json_object_object_add(
      root.get(), "execution_policy_digest_scope",
      json_object_new_string(
          "complete_cli_state_evolution_policy_v3_"
          "observer_choices_excluded"));
  const std::string observer_evidence_policy_digest =
      ObserverEvidencePolicyDigest(options);
  json_object_object_add(
      root.get(), "observer_evidence_policy_digest",
      json_object_new_string(
          observer_evidence_policy_digest.c_str()));
  json_object_object_add(
      root.get(), "observer_evidence_policy_digest_algorithm",
      json_object_new_string("sha256"));
  json_object_object_add(
      root.get(), "observer_evidence_policy_digest_scope",
      json_object_new_string(
          "complete_cli_observer_evidence_policy_v1_"
          "sync_export_trace_choices"));
  json_object_object_add(
      root.get(), "gate_scratch_reuse",
      json_object_new_boolean(options.gate_scratch_reuse));
  json_object_object_add(
      root.get(), "deferred_monomial_epoch",
      json_object_new_boolean(options.deferred_monomial_epoch));
  json_object_object_add(
      root.get(), "affine_phase_compiler",
      json_object_new_boolean(options.affine_phase_compiler));
  json_object_object_add(
      root.get(), "block_phase_frame",
      json_object_new_boolean(options.block_phase_frame));
  json_object_object_add(
      root.get(), "active_id_orbit_planner",
      json_object_new_boolean(options.active_id_orbit_planner));
  json_object_object_add(
      root.get(), "sorted_inverse_publication_fast_path",
      json_object_new_boolean(
          options.sorted_inverse_publication_fast_path));
  json_object_object_add(
      root.get(), "zero_estimator_shadow",
      json_object_new_boolean(options.zero_estimator_shadow));
  json_object_object_add(
      root.get(), "max_deferred_monomial_actions",
      json_object_new_uint64(options.max_deferred_actions));
  json_object_object_add(root.get(), "seed",
                         json_object_new_uint64(logical_circuit.seed));
  json_object_object_add(root.get(), "circuit_digest",
                         json_object_new_string(
                             sparseq::CircuitDigest(logical_circuit).c_str()));
  const std::string circuit_semantic_digest =
      CircuitSemanticDigest(logical_circuit);
  json_object_object_add(
      root.get(), "circuit_semantic_digest",
      json_object_new_string(circuit_semantic_digest.c_str()));
  json_object_object_add(
      root.get(), "execution_circuit_digest",
      json_object_new_string(
          sparseq::CircuitDigest(execution_circuit).c_str()));
  const std::string execution_circuit_semantic_digest =
      CircuitSemanticDigest(execution_circuit);
  json_object_object_add(
      root.get(), "execution_circuit_semantic_digest",
      json_object_new_string(
          execution_circuit_semantic_digest.c_str()));
  json_object_object_add(root.get(), "git_sha",
                         json_object_new_string(SPARSEQ_GIT_SHA));
  json_object_object_add(root.get(), "version",
                         json_object_new_string(SPARSEQ_VERSION));
  const char* const power_profile = std::getenv("SPARSEQ_POWER_PROFILE");
  json_object_object_add(
      root.get(), "power_profile",
      json_object_new_string(
          power_profile == nullptr || std::string_view(power_profile).empty()
              ? "unknown"
              : power_profile));
  std::array<char, 256> hostname_buffer{};
  std::string hostname;
  if (gethostname(hostname_buffer.data(), hostname_buffer.size() - 1U) == 0) {
    hostname = hostname_buffer.data();
  } else {
    hostname = "unknown";
  }
  json_object_object_add(root.get(), "hostname",
                         json_object_new_string(hostname.c_str()));
  json_object_object_add(root.get(), "platform",
                         json_object_new_string(platform.name.c_str()));
  json_object_object_add(root.get(), "platform_digest",
                         json_object_new_string(platform.digest.c_str()));
  if (options.calibration_path.empty()) {
    json_object_object_add(root.get(), "calibration_digest", nullptr);
  } else {
    const std::string calibration_digest =
        DigestFile(options.calibration_path, "calibration artifact");
    json_object_object_add(
        root.get(), "calibration_digest",
        json_object_new_string(calibration_digest.c_str()));
  }
  json_object_object_add(root.get(), "timing_scope",
                         json_object_new_string(timing_scope));
  const std::string build_flags =
      "C++20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror;"
      "core_fingerprint=" SPARSEQ_CORE_BUILD_FINGERPRINT ";"
      "cuda_fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT ";"
      "cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
  json_object_object_add(root.get(), "build_flags",
                         json_object_new_string(build_flags.c_str()));
#ifdef SPARSEQ_HAS_CUDA
  json_object_object_add(root.get(), "compiled_cuda_architectures",
                         json_object_new_string(
                             SPARSEQ_CUDA_ARCHITECTURES));
  int cuda_runtime_version = 0;
  int cuda_driver_version = 0;
  const cudaError_t runtime_status =
      cudaRuntimeGetVersion(&cuda_runtime_version);
  const cudaError_t driver_status = cudaDriverGetVersion(&cuda_driver_version);
  json_object_object_add(
      root.get(), "cuda_runtime_version",
      json_object_new_int(runtime_status == cudaSuccess ? cuda_runtime_version
                                                        : 0));
  json_object_object_add(
      root.get(), "cuda_driver_version",
      json_object_new_int(driver_status == cudaSuccess ? cuda_driver_version
                                                       : 0));
  int device = 0;
  cudaDeviceProp device_properties{};
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&device_properties, device) == cudaSuccess) {
    json_object_object_add(root.get(), "gpu_name",
                           json_object_new_string(device_properties.name));
    json_object_object_add(root.get(), "gpu_compute_capability",
                           json_object_new_string(
                               (std::to_string(device_properties.major) + "." +
                                std::to_string(device_properties.minor))
                                   .c_str()));
    json_object_object_add(
        root.get(), "gpu_global_memory_bytes",
        json_object_new_uint64(
            static_cast<std::uint64_t>(device_properties.totalGlobalMem)));
  }
#endif
  const bool primary_timing_comparable = status == "PASS";
  json_object_object_add(
      root.get(), "primary_timing_comparable",
      json_object_new_boolean(primary_timing_comparable));
  json_object_object_add(
      root.get(), "elapsed_ns",
      primary_timing_comparable
          ? json_object_new_double(*elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "elapsed_ns_including_layout_preprocessing",
      primary_timing_comparable
          ? json_object_new_double(
                *elapsed_ns + layout_preprocessing_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "transformation_preprocessing_elapsed_ns",
      primary_timing_comparable
          ? json_object_new_double(
                schedule_plan.preprocessing_elapsed_ns +
                layout_preprocessing_elapsed_ns +
                options.auto_plan_selector_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "elapsed_ns_including_transformation_preprocessing",
      primary_timing_comparable
          ? json_object_new_double(
                *elapsed_ns + layout_preprocessing_elapsed_ns +
                schedule_plan.preprocessing_elapsed_ns +
                options.auto_plan_selector_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "failure_wall_elapsed_ns",
      !primary_timing_comparable && elapsed_ns.has_value()
          ? json_object_new_double(*elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "failure_wall_elapsed_scope",
      primary_timing_comparable
          ? nullptr
          : json_object_new_string(
                elapsed_ns.has_value()
                    ? "execution_start through exception and successful "
                      "backend fence; may include partial observer/reference "
                      "work"
                    : "not_measured_execution_not_started"));
  json_object_object_add(root.get(), "accuracy_scope",
                         json_object_new_string(accuracy_scope.c_str()));
  json_object_object_add(root.get(), "numerical_contract",
                         json_object_new_string(
                             options.numerical_contract.c_str()));
  json_object_object_add(root.get(), "relative_l2_tolerance",
                         json_object_new_double(
                             numerical_budget.relative_l2_tolerance));
  json_object_object_add(root.get(), "norm_drift_tolerance",
                         json_object_new_double(
                             numerical_budget.norm_drift_tolerance));
  const sparseq::AccuracyContract accuracy_contract =
      sparseq::MakeAccuracyContract(options.accuracy_contract);
  json_object_object_add(
      root.get(), "accuracy_contract_id",
      json_object_new_string(
          sparseq::ToString(accuracy_contract.id)));
  json_object_object_add(
      root.get(), "accuracy_receipt_schema_version",
      json_object_new_uint64(
          sparseq::kAccuracyReceiptSchemaVersion));
  json_object_object_add(
      root.get(), "accuracy_composition_rule",
      json_object_new_string(
          sparseq::kAccuracyCompositionRule.data()));
  json_object_object_add(
      root.get(), "accuracy_contract_target_squared_fidelity",
      json_object_new_double(
          accuracy_contract.target_fidelity_squared));
  json_object_object_add(
      root.get(),
      "accuracy_contract_target_squared_fidelity_numerator",
      json_object_new_uint64(
          accuracy_contract.target_fidelity_squared_numerator));
  json_object_object_add(
      root.get(),
      "accuracy_contract_target_squared_fidelity_denominator",
      json_object_new_uint64(
          accuracy_contract.target_fidelity_squared_denominator));
  json_object_object_add(
      root.get(), "accuracy_contract_trace_distance_budget",
      json_object_new_double(
          accuracy_contract.trace_distance_budget));
  json_object_object_add(
      root.get(), "accuracy_contract_rounding_policy",
      json_object_new_string(
          sparseq::kAccuracyRoundingPolicy.data()));
  json_object_object_add(
      root.get(), "accuracy_contract_deliberate_deletion_allowed",
      json_object_new_boolean(
          accuracy_contract.deliberate_deletion_allowed));
  json_object_object_add(
      root.get(), "achieved_final_fidelity",
      achieved_final_fidelity.has_value()
          ? json_object_new_double(*achieved_final_fidelity)
          : nullptr);
  json_object_object_add(
      root.get(), "achieved_final_fidelity_squared",
      achieved_final_fidelity.has_value()
          ? json_object_new_double(*achieved_final_fidelity)
          : nullptr);
  json_object_object_add(
      root.get(), "achieved_final_fidelity_semantics",
      json_object_new_string(
          "final_normalized_squared_state_overlap"));
  json_object_object_add(
      root.get(), "fidelity_semantics",
      json_object_new_string(
          "minimum_normalized_squared_state_overlap_across_validated_"
          "gate_prefixes_and_final_comparisons"));
  json_object_object_add(
      root.get(), "fidelity_definition",
      json_object_new_string("normalized_squared_state_overlap"));
  json_object_object_add(
      root.get(), "measured_squared_fidelity_physical_minimum",
      json_object_new_double(0.0));
  json_object_object_add(
      root.get(), "measured_squared_fidelity_physical_maximum",
      json_object_new_double(1.0));
  json_object_object_add(
      root.get(), "measured_squared_fidelity_roundoff_policy",
      json_object_new_string(
          sparseq::kMeasuredSquaredFidelityRoundoffPolicy.data()));
  json_object_object_add(
      root.get(), "measured_squared_fidelity_roundoff_absolute_slack",
      json_object_new_double(
          sparseq::kMeasuredSquaredFidelityBoundarySlack));
  json_object_object_add(root.get(), "accuracy_validated",
                         json_object_new_boolean(accuracy.has_value()));
  if (accuracy.has_value()) {
    json_object_object_add(root.get(), "relative_l2",
                           json_object_new_double(accuracy->relative_l2));
    json_object_object_add(root.get(), "norm_drift",
                           json_object_new_double(accuracy->norm_drift));
    json_object_object_add(root.get(), "fidelity",
                           json_object_new_double(accuracy->fidelity));
  } else {
    json_object_object_add(root.get(), "relative_l2", nullptr);
    json_object_object_add(root.get(), "norm_drift", nullptr);
    json_object_object_add(root.get(), "fidelity", nullptr);
  }
  json_object_object_add(
      root.get(), "final_state_observables_validated",
      json_object_new_boolean(final_state_observable_accuracy.has_value()));
  json_object_object_add(
      root.get(), "final_state_observable_comparison_scope",
      json_object_new_string(
          final_state_observable_accuracy.has_value()
              ? "post_timer_normalized_computational_basis_probabilities"
              : "not_computed"));
  json_object_object_add(
      root.get(),
      "computational_basis_probability_total_variation_distance",
      final_state_observable_accuracy.has_value()
          ? json_object_new_double(
                final_state_observable_accuracy
                    ->computational_basis_probability_total_variation_distance)
          : nullptr);
  json_object_object_add(
      root.get(), "max_single_qubit_z_expectation_error",
      final_state_observable_accuracy.has_value()
          ? json_object_new_double(
                final_state_observable_accuracy
                    ->max_single_qubit_z_expectation_error)
          : nullptr);
  json_object_object_add(
      root.get(), "hamming_weight_expectation_error",
      final_state_observable_accuracy.has_value()
          ? json_object_new_double(
                final_state_observable_accuracy
                    ->hamming_weight_expectation_error)
          : nullptr);
  json_object_object_add(root.get(), "status",
                         json_object_new_string(status.c_str()));
  json_object_object_add(
      root.get(), "termination_reason",
      termination_reason.has_value()
          ? json_object_new_string(termination_reason->c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "failure_backend_fence_status",
      failure_backend_fence_status.has_value()
          ? json_object_new_string(
                failure_backend_fence_status->c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "failure_elapsed_includes_backend_fence",
      failure_backend_fence_status.has_value()
          ? json_object_new_boolean(
                *failure_backend_fence_status ==
                    "completed_before_failure_elapsed_measurement" ||
                *failure_backend_fence_status ==
                    "already_completed_before_failure_elapsed_measurement")
          : nullptr);
  json_object_object_add(root.get(), "verified_each_gate",
                         json_object_new_boolean(verified_each_gate));
  json_object_object_add(
      root.get(), "verified_gate_count",
      json_object_new_uint64(
          verified_each_gate ? execution_circuit.gates.size() : 0U));
  if (reference_mass_concentration.has_value()) {
    json_object_object_add(
        root.get(), "reference_block_mass_concentration_trace",
        ReferenceBlockMassConcentrationJson(
            *reference_mass_concentration));
  }
  json_object_object_add(
      root.get(), "verified_final_state",
      json_object_new_boolean(verified_final_state));
  json_object_object_add(
      root.get(), "final_state_verification_requested",
      json_object_new_boolean(options.verify_final_state));
  json_object_object_add(
      root.get(), "verification_backend",
      (options.verify_each_gate || options.verify_final_state)
          ? json_object_new_string(
                (options.verify_each_gate ? "cpu_reference"
                                         : options.verification_backend)
                    .c_str())
          : nullptr);
  const char* verification_mode = "none";
  if (scheduled_per_gate_and_original_final) {
    verification_mode =
        "per_gate_scheduled_cpu_dense_and_original_order_final_differential";
  } else if (accuracy_scope == kPerGateAccuracyScope) {
    verification_mode =
        "per_gate_cpu_dense_and_final_state_differential";
  } else if (accuracy_scope.rfind("final_state_", 0U) == 0U) {
    verification_mode = "final_state_differential";
  }
  json_object_object_add(
      root.get(), "verification_mode",
      json_object_new_string(verification_mode));
  json_object_object_add(root.get(), "verification_requested",
                         json_object_new_boolean(options.verify_each_gate ||
                                                 options.verify_final_state));
  json_object_object_add(
      root.get(), "final_state_evidence_requested",
      json_object_new_boolean(options.final_state_evidence));
  json_object_object_add(
      root.get(), "final_state_evidence_scope",
      json_object_new_string(
          final_state_evidence.has_value()
              ? "post_timer_backend_export_and_host_digest"
              : (options.final_state_evidence ? "requested_but_unavailable"
                                              : "not_requested")));
  json_object_object_add(
      root.get(), "final_state_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->final_state_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over domain-separated amplitude count and ordered "
                "IEEE-754 binary64 real/imaginary bit patterns")
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_semantic_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->final_state_semantic_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_semantic_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over final-state bits with +0 and -0 canonicalized; "
                "no numerical tolerance")
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->exact_support_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over ordered basis indices whose real or imaginary "
                "component compares unequal to exact zero; signed zero is "
                "zero and NaN/Inf is active")
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_amplitudes",
      final_state_evidence.has_value()
          ? json_object_new_uint64(
                final_state_evidence->exact_support_amplitudes)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_finite",
      final_state_evidence.has_value()
          ? json_object_new_boolean(final_state_evidence->finite)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_amplitudes",
      final_state_evidence.has_value()
          ? json_object_new_uint64(final_state_evidence->state_amplitudes)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_export_elapsed_ns",
      final_state_evidence.has_value()
          ? json_object_new_double(final_state_evidence->export_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_digest_elapsed_ns",
      final_state_evidence.has_value()
          ? json_object_new_double(final_state_evidence->digest_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_layout_restore_elapsed_ns",
      final_state_evidence.has_value()
          ? json_object_new_double(
                final_state_evidence->layout_restore_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "per_gate_state_digest_trace_requested",
      json_object_new_boolean(
          options.per_gate_state_digest_trace));
  json_object_object_add(
      root.get(), "per_gate_state_digest_trace_scope",
      json_object_new_string(
          options.per_gate_state_digest_trace
              ? "correctness_only_post_gate_canonical_logical_state_"
                "digest_outside_primary_backend_timing_claim"
              : "not_requested"));
  json_object_object_add(
      root.get(), "per_gate_state_digest_trace_count",
      json_object_new_uint64(
          per_gate_state_digest_trace.size()));
  json_object* per_gate_digests = json_object_new_array_ext(
      JsonArrayCapacity(per_gate_state_digest_trace.size()));
  double per_gate_digest_trace_elapsed_ns = 0.0;
  for (const PerGateStateDigestEvidence& item :
       per_gate_state_digest_trace) {
    if (!std::isfinite(item.evidence_elapsed_ns) ||
        item.evidence_elapsed_ns < 0.0 ||
        !std::isfinite(item.state.digest_elapsed_ns) ||
        item.state.digest_elapsed_ns < 0.0) {
      throw std::logic_error(
          "per-gate state digest trace has invalid timing evidence");
    }
    per_gate_digest_trace_elapsed_ns +=
        item.evidence_elapsed_ns;
    json_object* object = json_object_new_object();
    json_object_object_add(
        object, "gate_index",
        json_object_new_uint64(item.gate_index));
    json_object_object_add(
        object, "final_state_digest",
        json_object_new_string(
            item.state.final_state_digest.c_str()));
    json_object_object_add(
        object, "final_state_semantic_digest",
        json_object_new_string(
            item.state.final_state_semantic_digest.c_str()));
    json_object_object_add(
        object, "exact_support_digest",
        json_object_new_string(
            item.state.exact_support_digest.c_str()));
    json_object_object_add(
        object, "exact_support_amplitudes",
        json_object_new_uint64(
            item.state.exact_support_amplitudes));
    json_object_object_add(
        object, "final_state_finite",
        json_object_new_boolean(item.state.finite));
    json_object_object_add(
        object, "state_amplitudes",
        json_object_new_uint64(
            item.state.state_amplitudes));
    json_object_object_add(
        object, "digest_elapsed_ns",
        json_object_new_double(
            item.state.digest_elapsed_ns));
    json_object_object_add(
        object, "evidence_elapsed_ns",
        json_object_new_double(item.evidence_elapsed_ns));
    json_object_array_add(per_gate_digests, object);
  }
  json_object_object_add(
      root.get(), "per_gate_state_digest_trace",
      per_gate_digests);
  json_object_object_add(
      root.get(), "per_gate_state_digest_trace_elapsed_ns",
      json_object_new_double(
          per_gate_digest_trace_elapsed_ns));
  json_object_object_add(
      root.get(),
      "per_gate_state_digest_trace_excluded_from_primary_timing",
      json_object_new_boolean(true));
  const auto& stats = backend.stats();
  const auto* cpu_budgeted =
      dynamic_cast<const sparseq::BudgetedBlockSparseBackend*>(
          &backend);
#ifdef SPARSEQ_HAS_CUDA
  const auto* cuda_budgeted =
      dynamic_cast<
          const sparseq::CudaBudgetedBlockSparseBackend*>(
          &backend);
  const sparseq::AccuracyLedger* approximation_shadow_ledger =
      cuda_budgeted != nullptr
          ? cuda_budgeted->shadow_ledger()
          : nullptr;
#endif
  const sparseq::AccuracyLedger* approximation_ledger =
      cpu_budgeted != nullptr ? &cpu_budgeted->ledger() : nullptr;
  const char* approximation_backend_role =
      cpu_budgeted != nullptr
          ? "export_based_cpu_correctness_oracle_not_performance_backend"
          : nullptr;
#ifdef SPARSEQ_HAS_CUDA
  if (cuda_budgeted != nullptr) {
    approximation_ledger = &cuda_budgeted->ledger();
    approximation_backend_role =
        "gpu_resident_retained_mass_performance_backend";
    const bool shadow_requested =
        options.approximation_publication == "shadow-no-delete";
    if (shadow_requested !=
        (approximation_shadow_ledger != nullptr)) {
      throw std::logic_error(
          "CUDA budgeted shadow ledger differs from CLI publication mode");
    }
    if (cuda_budgeted
            ->approximation_selection_witness_enabled() !=
            options.approximation_selection_witness ||
        !cuda_budgeted
             ->approximation_selection_witnesses_valid()) {
      throw std::logic_error(
          "CUDA approximation selection witness request, receipt "
          "cardinality, identity, or binding digest is invalid");
    }
  }
#endif
  json_object_object_add(
      root.get(), "approximation_selection_witness_requested",
      json_object_new_boolean(
          options.approximation_selection_witness));
  json_object_object_add(
      root.get(), "approximation_selection_witness_scope",
      json_object_new_string(
          options.approximation_selection_witness
              ? "correctness_only_pre_restoration_candidate_logical_ids_"
                "and_approximate_keep_flags_device_to_host_sha256_"
                "outside_timed_runs"
              : "not_requested"));
  if (approximation_ledger != nullptr) {
    if (approximation_ledger->contract().id !=
        options.accuracy_contract) {
      throw std::logic_error(
          "budgeted backend ledger contract differs from CLI policy");
    }
    const sparseq::PolicyDigest expected_digest =
        EffectivePolicyDigest(options);
    for (const sparseq::ApproximationReceipt& receipt :
         approximation_ledger->receipts()) {
      if (receipt.policy_digest != expected_digest) {
        throw std::logic_error(
            "approximation receipt is not bound to the CLI policy");
      }
    }
#ifdef SPARSEQ_HAS_CUDA
    if (approximation_shadow_ledger != nullptr) {
      if (approximation_shadow_ledger->contract().id !=
          options.accuracy_contract) {
        throw std::logic_error(
            "shadow ledger contract differs from CLI policy");
      }
      for (const sparseq::ApproximationReceipt& receipt :
           approximation_shadow_ledger->receipts()) {
        if (receipt.policy_digest != expected_digest) {
          throw std::logic_error(
              "shadow approximation receipt is not bound to the CLI policy");
        }
      }
      const sparseq::CudaBudgetedPruningCounters& counters =
          cuda_budgeted->pruning_counters();
      const std::uint64_t shadow_receipt_count =
          static_cast<std::uint64_t>(
              approximation_shadow_ledger->receipts().size());
      const bool valid_shadow_restore_timing =
          std::isfinite(counters.shadow_restore_elapsed_ns) &&
          counters.shadow_restore_elapsed_ns >= 0.0;
      const bool valid_shadow_restore_kernel_count =
          counters.shadow_restore_passes <=
                  std::numeric_limits<std::uint64_t>::max() / 2U &&
          counters.shadow_restore_device_kernel_launches ==
              counters.shadow_restore_passes * 2U;
      if (approximation_ledger->cumulative_debit() != 0.0 ||
          !approximation_ledger->receipts().empty() ||
          approximation_shadow_ledger->semantic_generation() !=
              approximation_ledger->semantic_generation() ||
          counters.approximation_commits != 0U ||
          counters.approximately_deleted_blocks != 0U ||
          counters.device_renormalizations != 0U ||
          counters.shadow_admissions != shadow_receipt_count ||
          counters.shadow_publication_vetoes !=
              counters.shadow_admissions ||
          counters.shadow_restore_passes !=
              counters.shadow_publication_vetoes ||
          !valid_shadow_restore_kernel_count ||
          (counters.shadow_restore_passes == 0U) !=
              (counters.shadow_restore_host_scalar_bytes == 0U) ||
          !valid_shadow_restore_timing) {
        throw std::logic_error(
            "shadow-no-delete mode violated the exact realized trajectory "
            "or shadow-ledger/restoration synchronization");
      }
    }
#endif
    const char* deletion_authority =
        options.accuracy_contract ==
                sparseq::AccuracyContractId::kExact
            ? "none_exact_contract"
            : (options.approximation_publication ==
                       "shadow-no-delete"
                   ? "none_shadow_counterfactual_only"
                   : "accuracy_ledger_commit");
    json_object_object_add(
        root.get(), "approximation_policy_name",
        json_object_new_string(
            ApproximationPolicyName(options.approximation_policy)));
    json_object_object_add(
        root.get(), "approximation_publication_mode",
        json_object_new_string(
            cpu_budgeted != nullptr
                ? "commit"
                : ApproximationPublicationModeName(options)));
    json_object_object_add(
        root.get(), "approximation_deletion_authority",
        json_object_new_string(deletion_authority));
    json_object_object_add(
        root.get(), "shadow_trajectory_role",
#ifdef SPARSEQ_HAS_CUDA
        approximation_shadow_ledger != nullptr
              ? json_object_new_string(
                  "exact_state_counterfactual_decision_trace_plus_shadow_"
                  "restoration_charged_proxy_not_pure_controller_and_not_"
                  "realized_approximate_trajectory")
            : nullptr
#else
        nullptr
#endif
    );
    json_object_object_add(
        root.get(), "approximation_backend_role",
        json_object_new_string(approximation_backend_role));
    json_object* policy_config = json_object_new_object();
    json_object_object_add(
        policy_config, "accuracy_receipt_schema_version",
        json_object_new_uint64(
            sparseq::kAccuracyReceiptSchemaVersion));
    json_object_object_add(
        policy_config, "accuracy_composition_rule",
        json_object_new_string(
            sparseq::kAccuracyCompositionRule.data()));
    json_object_object_add(
        policy_config,
        "accuracy_contract_target_squared_fidelity_numerator",
        json_object_new_uint64(
            accuracy_contract
                .target_fidelity_squared_numerator));
    json_object_object_add(
        policy_config,
        "accuracy_contract_target_squared_fidelity_denominator",
        json_object_new_uint64(
            accuracy_contract
                .target_fidelity_squared_denominator));
    json_object_object_add(
        policy_config, "accuracy_contract_rounding_policy",
        json_object_new_string(
            sparseq::kAccuracyRoundingPolicy.data()));
    json_object_object_add(
        policy_config, "minimum_retained_mass",
        json_object_new_double(options.minimum_retained_mass));
    json_object_object_add(
        policy_config, "block_l2_threshold",
        json_object_new_double(options.block_l2_threshold));
    json_object_object_add(
        policy_config, "approximation_interval",
        json_object_new_uint64(options.approximation_interval));
    json_object_object_add(
        policy_config, "approximation_publication_mode",
        json_object_new_string(
            cpu_budgeted != nullptr
                ? "commit"
                : ApproximationPublicationModeName(options)));
    json_object_object_add(
        policy_config, "gate_scratch_reuse",
        json_object_new_boolean(options.gate_scratch_reuse));
    json_object_object_add(
        policy_config, "budgeted_signed_monomial_fast_path",
        json_object_new_boolean(
            options.budgeted_signed_monomial_fast_path));
#ifdef SPARSEQ_HAS_CUDA
    if (cuda_budgeted != nullptr) {
      json_object_object_add(
          policy_config, "budgeted_support_only_fast_path",
          json_object_new_boolean(
              options.budgeted_support_only_fast_path));
      json_object_object_add(
          policy_config, "budgeted_projection_mode",
          json_object_new_string(
              options.budgeted_projection_mode.c_str()));
      json_object_object_add(
          policy_config, "gate_scratch_reuse_effective",
          json_object_new_boolean(false));
      json_object_object_add(
          policy_config,
          "minimum_avoided_block_gate_uses",
          json_object_new_uint64(
              options.minimum_avoided_block_gate_uses));
      json_object* opportunities = json_object_new_array_ext(
          JsonArrayCapacity(
              options.planned_projection_opportunities.size()));
      for (const sparseq::ProjectionOpportunityHint& opportunity :
           options.planned_projection_opportunities) {
        json_object* item = json_object_new_object();
        json_object_object_add(
            item, "gate_index",
            json_object_new_uint64(opportunity.gate_index));
        json_object_object_add(
            item, "epoch_end_gate_exclusive",
            json_object_new_uint64(
                opportunity.epoch_end_gate_exclusive));
        json_object_object_add(
            item, "future_payload_gates_lower_bound",
            json_object_new_uint64(
                opportunity
                    .future_payload_gates_lower_bound));
        json_object_object_add(
            item, "gate_semantic_digest",
            json_object_new_string(
                opportunity.gate_semantic_digest.c_str()));
        json_object_array_add(opportunities, item);
      }
      json_object_object_add(
          policy_config, "projection_opportunities",
          opportunities);
    }
#endif
    json_object_object_add(
        policy_config, "block_bits",
        json_object_new_int64(options.block_bits));
    json_object_object_add(
        policy_config, "precision",
        json_object_new_string(sparseq::ToString(options.precision)));
    json_object_object_add(
        policy_config, "wire_layout",
        json_object_new_string(options.wire_layout.c_str()));
    json_object_object_add(
        policy_config, "numerical_contract",
        json_object_new_string(options.numerical_contract.c_str()));
    json_object_object_add(
        root.get(), "approximation_policy_config", policy_config);
    const std::string_view policy_digest_algorithm =
        EffectivePolicyDigestAlgorithm(options);
    const std::string policy_digest =
        PolicyDigestString(
            expected_digest, policy_digest_algorithm);
    json_object_object_add(
        root.get(), "approximation_policy_digest",
        json_object_new_string(policy_digest.c_str()));
    json_object_object_add(
        root.get(), "approximation_policy_digest_algorithm",
        json_object_new_string(
            std::string(policy_digest_algorithm).c_str()));
    const std::string experiment_policy_digest =
        PolicyDigestString(BuildPolicyDigest(options), "sha256");
    json_object_object_add(
        root.get(), "approximation_experiment_policy_digest",
        json_object_new_string(
            experiment_policy_digest.c_str()));
    json_object_object_add(
        root.get(),
        "approximation_experiment_policy_digest_algorithm",
        json_object_new_string("sha256"));
    json_object_object_add(
        root.get(), "approximation_policy_digest_scope",
        json_object_new_string(
            cpu_budgeted != nullptr
                ? "complete_cli_policy_publication_mode_trace_v3_"
                  "rational_budget_outward_rounding"
                : (UsesPublicationExecutionPolicyV2(options)
                       ? "cuda_backend_contract_trigger_retained_mass_"
                         "precision_geometry_signed_monomial_support_only_"
                         "projection_mode_publication_mode_ordered_epoch_"
                         "plan_roi_threshold_trace_v2_rational_budget_"
                         "outward_rounding"
                       : "cuda_backend_contract_trigger_retained_mass_"
                         "precision_geometry_signed_monomial_support_only_"
                         "projection_mode_ordered_epoch_plan_roi_threshold_"
                         "trace_v2_rational_budget_outward_rounding")));
    json_object_object_add(
        root.get(), "approximation_cumulative_debit",
        json_object_new_double(
            approximation_ledger->cumulative_debit()));
    json_object_object_add(
        root.get(), "approximation_semantic_generation",
        json_object_new_uint64(
            approximation_ledger->semantic_generation()));
    json_object_object_add(
        root.get(), "approximation_shadow_cumulative_debit",
#ifdef SPARSEQ_HAS_CUDA
        approximation_shadow_ledger != nullptr
            ? json_object_new_double(
                  approximation_shadow_ledger->cumulative_debit())
            : nullptr
#else
        nullptr
#endif
    );
    json_object_object_add(
        root.get(), "approximation_shadow_receipt_count",
#ifdef SPARSEQ_HAS_CUDA
        approximation_shadow_ledger != nullptr
            ? json_object_new_uint64(
                  approximation_shadow_ledger->receipts().size())
            : nullptr
#else
        nullptr
#endif
    );
    json_object_object_add(
        root.get(), "approximation_shadow_semantic_generation",
#ifdef SPARSEQ_HAS_CUDA
        approximation_shadow_ledger != nullptr
            ? json_object_new_uint64(
                  approximation_shadow_ledger->semantic_generation())
            : nullptr
#else
        nullptr
#endif
    );
    json_object_object_add(
        root.get(), "approximation_shadow_receipts",
#ifdef SPARSEQ_HAS_CUDA
        approximation_shadow_ledger != nullptr
            ? [&]() {
                json_object* shadow_receipts =
                    json_object_new_array_ext(
                        JsonArrayCapacity(
                            approximation_shadow_ledger
                                ->receipts()
                                .size()));
                for (const sparseq::ApproximationReceipt& receipt :
                     approximation_shadow_ledger->receipts()) {
                  json_object_array_add(
                      shadow_receipts,
                      ApproximationReceiptJson(
                          receipt, policy_digest_algorithm));
                }
                return shadow_receipts;
              }()
            : nullptr
#else
        nullptr
#endif
    );
    json_object* receipts = json_object_new_array_ext(
        JsonArrayCapacity(approximation_ledger->receipts().size()));
    for (const sparseq::ApproximationReceipt& receipt :
         approximation_ledger->receipts()) {
      json_object_array_add(
          receipts,
          ApproximationReceiptJson(
              receipt, policy_digest_algorithm));
    }
    json_object_object_add(
        root.get(), "approximation_receipt_count",
        json_object_new_uint64(
            approximation_ledger->receipts().size()));
    json_object_object_add(
        root.get(), "approximation_receipts", receipts);
#ifdef SPARSEQ_HAS_CUDA
    if (cuda_budgeted != nullptr) {
      const auto& actual_selection_witnesses =
          cuda_budgeted->approximation_selection_witnesses();
      const auto& shadow_selection_witnesses =
          cuda_budgeted
              ->approximation_shadow_selection_witnesses();
      json_object* actual_witnesses =
          json_object_new_array_ext(
              JsonArrayCapacity(
                  actual_selection_witnesses.size()));
      for (const sparseq::ApproximationSelectionWitness& witness :
           actual_selection_witnesses) {
        json_object_array_add(
            actual_witnesses,
            ApproximationSelectionWitnessJson(
                witness, policy_digest_algorithm));
      }
      json_object* shadow_witnesses =
          json_object_new_array_ext(
              JsonArrayCapacity(
                  shadow_selection_witnesses.size()));
      for (const sparseq::ApproximationSelectionWitness& witness :
           shadow_selection_witnesses) {
        json_object_array_add(
            shadow_witnesses,
            ApproximationSelectionWitnessJson(
                witness, policy_digest_algorithm));
      }
      json_object_object_add(
          root.get(), "approximation_selection_witness_count",
          json_object_new_uint64(
              actual_selection_witnesses.size()));
      json_object_object_add(
          root.get(), "approximation_selection_witnesses",
          actual_witnesses);
      json_object_object_add(
          root.get(),
          "approximation_shadow_selection_witness_count",
          json_object_new_uint64(
              shadow_selection_witnesses.size()));
      json_object_object_add(
          root.get(),
          "approximation_shadow_selection_witnesses",
          shadow_witnesses);
    } else {
      json_object_object_add(
          root.get(), "approximation_selection_witness_count",
          nullptr);
      json_object_object_add(
          root.get(), "approximation_selection_witnesses",
          nullptr);
      json_object_object_add(
          root.get(),
          "approximation_shadow_selection_witness_count",
          nullptr);
      json_object_object_add(
          root.get(),
          "approximation_shadow_selection_witnesses",
          nullptr);
    }
#else
    json_object_object_add(
        root.get(), "approximation_selection_witness_count",
        nullptr);
    json_object_object_add(
        root.get(), "approximation_selection_witnesses",
        nullptr);
    json_object_object_add(
        root.get(),
        "approximation_shadow_selection_witness_count",
        nullptr);
    json_object_object_add(
        root.get(),
        "approximation_shadow_selection_witnesses",
        nullptr);
#endif
    if (cpu_budgeted != nullptr) {
      json_object_object_add(
          root.get(), "approximation_counters",
          ApproximationCountersJson(
              cpu_budgeted->approximation_counters()));
      json_object_object_add(
          root.get(), "approximation_backend_poisoned",
          json_object_new_boolean(cpu_budgeted->poisoned()));
    } else {
      json_object_object_add(
          root.get(), "approximation_counters", nullptr);
      json_object_object_add(
          root.get(), "approximation_backend_poisoned", nullptr);
    }
#ifdef SPARSEQ_HAS_CUDA
    json_object_object_add(
        root.get(), "cuda_budgeted_pruning_counters",
        cuda_budgeted != nullptr
            ? CudaBudgetedPruningCountersJson(
                  cuda_budgeted->pruning_counters())
            : nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_active_blocks",
        cuda_budgeted != nullptr
            ? json_object_new_uint64(
                  cuda_budgeted->active_block_count())
            : nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_logical_blocks",
        cuda_budgeted != nullptr
            ? json_object_new_uint64(
                  cuda_budgeted->logical_block_count())
            : nullptr);
#else
    json_object_object_add(
        root.get(), "cuda_budgeted_pruning_counters", nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_active_blocks", nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_logical_blocks", nullptr);
#endif
    if (cpu_budgeted != nullptr &&
        cpu_budgeted->last_plan().has_value()) {
      const sparseq::ApproximationTransactionPlan& plan =
          *cpu_budgeted->last_plan();
      json_object_object_add(
          root.get(), "approximation_last_plan_status",
          json_object_new_string(sparseq::ToString(plan.status)));
      json_object_object_add(
          root.get(), "approximation_last_plan_deleted_blocks",
          json_object_new_uint64(
              plan.deleted_logical_block_ids.size()));
      json_object_object_add(
          root.get(),
          "approximation_last_plan_approximately_deleted_blocks",
          json_object_new_uint64(
              plan.approximately_deleted_logical_block_ids.size()));
      json_object_object_add(
          root.get(), "approximation_last_plan_removed_mass_fraction_upper",
          json_object_new_double(plan.removed_mass_fraction_upper));
    } else {
      json_object_object_add(
          root.get(), "approximation_last_plan_status", nullptr);
      json_object_object_add(
          root.get(), "approximation_last_plan_deleted_blocks", nullptr);
      json_object_object_add(
          root.get(),
          "approximation_last_plan_approximately_deleted_blocks", nullptr);
      json_object_object_add(
          root.get(), "approximation_last_plan_removed_mass_fraction_upper",
          nullptr);
    }
  } else {
    json_object_object_add(
        root.get(), "approximation_policy_name", nullptr);
    json_object_object_add(
        root.get(), "approximation_publication_mode", nullptr);
    json_object_object_add(
        root.get(), "approximation_deletion_authority", nullptr);
    json_object_object_add(
        root.get(), "shadow_trajectory_role", nullptr);
    json_object_object_add(
        root.get(), "approximation_backend_role", nullptr);
    json_object_object_add(
        root.get(), "approximation_policy_config", nullptr);
    json_object_object_add(
        root.get(), "approximation_policy_digest", nullptr);
    json_object_object_add(
        root.get(), "approximation_policy_digest_algorithm", nullptr);
    json_object_object_add(
        root.get(), "approximation_experiment_policy_digest", nullptr);
    json_object_object_add(
        root.get(),
        "approximation_experiment_policy_digest_algorithm", nullptr);
    json_object_object_add(
        root.get(), "approximation_policy_digest_scope", nullptr);
    json_object_object_add(
        root.get(), "approximation_cumulative_debit", nullptr);
    json_object_object_add(
        root.get(), "approximation_semantic_generation", nullptr);
    json_object_object_add(
        root.get(), "approximation_shadow_cumulative_debit", nullptr);
    json_object_object_add(
        root.get(), "approximation_shadow_receipt_count", nullptr);
    json_object_object_add(
        root.get(), "approximation_shadow_semantic_generation", nullptr);
    json_object_object_add(
        root.get(), "approximation_shadow_receipts", nullptr);
    json_object_object_add(
        root.get(), "approximation_receipt_count", nullptr);
    json_object_object_add(
        root.get(), "approximation_receipts", nullptr);
    json_object_object_add(
        root.get(), "approximation_selection_witness_count",
        nullptr);
    json_object_object_add(
        root.get(), "approximation_selection_witnesses",
        nullptr);
    json_object_object_add(
        root.get(),
        "approximation_shadow_selection_witness_count",
        nullptr);
    json_object_object_add(
        root.get(),
        "approximation_shadow_selection_witnesses",
        nullptr);
    json_object_object_add(
        root.get(), "approximation_counters", nullptr);
    json_object_object_add(
        root.get(), "approximation_backend_poisoned", nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_pruning_counters", nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_active_blocks", nullptr);
    json_object_object_add(
        root.get(), "cuda_budgeted_logical_blocks", nullptr);
    json_object_object_add(
        root.get(), "approximation_last_plan_status", nullptr);
    json_object_object_add(
        root.get(), "approximation_last_plan_deleted_blocks", nullptr);
    json_object_object_add(
        root.get(),
        "approximation_last_plan_approximately_deleted_blocks", nullptr);
    json_object_object_add(
        root.get(), "approximation_last_plan_removed_mass_fraction_upper",
        nullptr);
  }
  if (stats.structural_false_zero_events >
      stats.structural_zero_decisions) {
    throw std::logic_error(
        "backend structural false-zero count exceeds zero decisions");
  }
  std::uint64_t traced_zero_decisions = 0U;
  std::uint64_t traced_false_zero_events = 0U;
  for (const sparseq::GateTrace& trace : stats.gate_traces) {
    if (trace.structural_false_zero_events >
        trace.structural_zero_decisions) {
      throw std::logic_error(
          "gate structural false-zero count exceeds zero decisions");
    }
    if (traced_zero_decisions >
            std::numeric_limits<std::uint64_t>::max() -
                trace.structural_zero_decisions ||
        traced_false_zero_events >
            std::numeric_limits<std::uint64_t>::max() -
                trace.structural_false_zero_events) {
      throw std::overflow_error(
          "gate structural-zero evidence sum overflow");
    }
    traced_zero_decisions += trace.structural_zero_decisions;
    traced_false_zero_events += trace.structural_false_zero_events;
  }
  if (traced_zero_decisions != stats.structural_zero_decisions ||
      traced_false_zero_events !=
          stats.structural_false_zero_events) {
    throw std::logic_error(
        "backend structural-zero totals do not match gate traces");
  }
  json_object_object_add(
      root.get(), "structural_zero_authority",
      json_object_new_string(
          sparseq::ToString(stats.structural_zero_authority)));
  json_object_object_add(
      root.get(), "structural_zero_decisions",
      json_object_new_uint64(stats.structural_zero_decisions));
  json_object_object_add(
      root.get(), "structural_false_zero_events",
      json_object_new_uint64(stats.structural_false_zero_events));
  json_object_object_add(
      root.get(), "structural_false_zero_measurement",
      json_object_new_string(
          stats.structural_zero_authority ==
                  sparseq::StructuralZeroAuthority::
                      kExactCandidatePayloadWitness
              ? "backend_internal_prepublication_exact_candidate_payload_witness"
              : "not_applicable_no_structural_zero_deletion"));
  json_object_object_add(
      root.get(), "trace_nonzero_amplitudes",
      json_object_new_boolean(options.trace_nonzero_amplitudes));
  std::uint64_t zero_estimator_predictions = 0U;
  std::uint64_t zero_estimator_observations = 0U;
  double zero_estimator_elapsed_ns = 0.0;
  double zero_estimator_absolute_error = 0.0;
  double zero_estimator_squared_error = 0.0;
  for (const sparseq::GateTrace& trace : stats.gate_traces) {
    zero_estimator_elapsed_ns += trace.zero_estimator_elapsed_ns;
    if (trace.zero_estimator_prediction_valid) {
      ++zero_estimator_predictions;
    }
    if (trace.zero_estimator_observation_valid) {
      ++zero_estimator_observations;
      const double error =
          trace.predicted_candidate_zero_block_ratio -
          trace.observed_candidate_zero_block_ratio;
      zero_estimator_absolute_error += std::abs(error);
      zero_estimator_squared_error += error * error;
    }
  }
  json_object_object_add(
      root.get(), "zero_estimator_evaluation_scope",
      json_object_new_string(
          zero_estimator_predictions != 0U
              ? "online_prequential_prediction_before_exact_observation"
              : (options.zero_estimator_shadow
                     ? "enabled_but_no_supported_predictions"
                     : "disabled")));
  json_object_object_add(
      root.get(), "zero_estimator_predictions",
      json_object_new_uint64(zero_estimator_predictions));
  json_object_object_add(
      root.get(), "zero_estimator_observations",
      json_object_new_uint64(zero_estimator_observations));
  json_object_object_add(
      root.get(), "zero_estimator_total_elapsed_ns",
      json_object_new_double(zero_estimator_elapsed_ns));
  json_object_object_add(
      root.get(), "zero_estimator_prequential_mae",
      zero_estimator_observations == 0U
          ? nullptr
          : json_object_new_double(
                zero_estimator_absolute_error /
                static_cast<double>(zero_estimator_observations)));
  json_object_object_add(
      root.get(), "zero_estimator_prequential_rmse",
      zero_estimator_observations == 0U
          ? nullptr
          : json_object_new_double(std::sqrt(
                zero_estimator_squared_error /
                static_cast<double>(zero_estimator_observations))));
  json_object_object_add(root.get(), "gates_applied",
                         json_object_new_uint64(stats.gates_applied));
  json_object_object_add(
      root.get(), "backend_timed_region_scope",
      json_object_new_string(
          "backend_gate_or_cuda_event_regions_exclude_zero_estimator_host_shadow"));
  json_object_object_add(root.get(), "backend_timed_region_ns",
                         json_object_new_double(stats.total_elapsed_ns));
  json_object_object_add(
      root.get(), "finalization_elapsed_ns",
      json_object_new_double(stats.finalization_elapsed_ns));
  json_object_object_add(
      root.get(), "finalization_actions",
      json_object_new_uint64(stats.finalization_actions));
  json_object_object_add(
      root.get(), "finalization_metadata_bytes_read",
      json_object_new_uint64(
          stats.finalization_metadata_bytes_read));
  json_object_object_add(
      root.get(), "finalization_metadata_bytes_written",
      json_object_new_uint64(
          stats.finalization_metadata_bytes_written));
  json_object_object_add(root.get(), "peak_allocated_bytes",
                         json_object_new_uint64(stats.peak_allocated_bytes));
  json_object_object_add(root.get(), "representation_conversions",
                         json_object_new_uint64(
                             stats.representation_conversions));
  json_object_object_add(
      root.get(), "sparse_inverse_radix_sort_builds",
      json_object_new_uint64(
          stats.sparse_inverse_radix_sort_builds));
  json_object_object_add(
      root.get(), "sparse_inverse_sorted_validation_builds",
      json_object_new_uint64(
          stats.sparse_inverse_sorted_validation_builds));
  json_object_object_add(
      root.get(), "external_all_active_direct_commits",
      json_object_new_uint64(
          stats.external_all_active_direct_commits));
  json_object_object_add(
      root.get(), "external_diagonal_support_fast_path_commits",
      json_object_new_uint64(
          stats.external_diagonal_support_fast_path_commits));
  if (const auto* automatic =
          dynamic_cast<const sparseq::AutoBackend*>(&backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "conversion_disabled",
        json_object_new_boolean(automatic->conversion_disabled()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(conversion_disable_reason.c_str()));
  }
#ifdef SPARSEQ_HAS_CUDA
  if (const auto* automatic =
          dynamic_cast<const sparseq::CudaAutoBackend*>(&backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "conversion_elapsed_ns",
        json_object_new_double(automatic->conversion_elapsed_ns()));
    json_object_object_add(
        root.get(), "conversion_host_staging_bytes",
        json_object_new_uint64(
            automatic->conversion_host_staging_bytes()));
    json_object_object_add(
        root.get(), "conversion_transfer_bytes",
        json_object_new_uint64(automatic->conversion_transfer_bytes()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_export_cap",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_export_cap()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_failure",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_failure()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(conversion_disable_reason.c_str()));
  }
#endif
#ifdef SPARSEQ_HAS_CUQUANTUM
  if (const auto* automatic =
          dynamic_cast<const sparseq::CudaCuStateVecAutoBackend*>(
              &backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "auto_using_dense_backend",
        json_object_new_boolean(automatic->using_dense_backend()));
    json_object_object_add(
        root.get(), "auto_dense_backend",
        json_object_new_string("dense_cuquantum"));
    json_object_object_add(
        root.get(), "conversion_attempts",
        json_object_new_uint64(automatic->conversion_attempts()));
    json_object_object_add(
        root.get(), "conversion_failures",
        json_object_new_uint64(automatic->conversion_failures()));
    json_object_object_add(
        root.get(), "conversion_elapsed_ns",
        json_object_new_double(automatic->conversion_elapsed_ns()));
    json_object_object_add(
        root.get(), "conversion_host_staging_bytes",
        json_object_new_uint64(
            automatic->conversion_host_staging_bytes()));
    json_object_object_add(
        root.get(), "conversion_transfer_bytes",
        json_object_new_uint64(automatic->conversion_transfer_bytes()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_export_cap",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_export_cap()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_failure",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_failure()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(conversion_disable_reason.c_str()));
  }
  if (const auto* automatic =
          dynamic_cast<
              const sparseq::CudaCuStateVecPortfolioBackend*>(
              &backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "auto_using_dense_backend",
        json_object_new_boolean(automatic->using_dense_backend()));
    json_object_object_add(
        root.get(), "auto_dense_backend",
        json_object_new_string("dense_cuquantum"));
    json_object_object_add(
        root.get(), "auto_controller_kind",
        json_object_new_string(
            "multi_signature_remaining_horizon_portfolio"));
    json_object_object_add(
        root.get(), "conversion_attempts",
        json_object_new_uint64(automatic->conversion_attempts()));
    json_object_object_add(
        root.get(), "conversion_failures",
        json_object_new_uint64(automatic->conversion_failures()));
    json_object_object_add(
        root.get(), "conversion_elapsed_ns",
        json_object_new_double(automatic->conversion_elapsed_ns()));
    json_object_object_add(
        root.get(), "conversion_host_staging_bytes",
        json_object_new_uint64(
            automatic->conversion_host_staging_bytes()));
    json_object_object_add(
        root.get(), "conversion_transfer_bytes",
        json_object_new_uint64(
            automatic->conversion_transfer_bytes()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_export_cap",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_export_cap()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_failure",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_failure()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(
            automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(
                  conversion_disable_reason.c_str()));
    json_object_object_add(
        root.get(), "portfolio_selector_telemetry",
        PortfolioSelectorJson(automatic->selector_telemetry()));
  }
  if (options.backend == "auto_cuda_cuquantum_plan") {
    if (!options.auto_plan_decision.has_value()) {
      throw std::logic_error(
          "pre-run automatic result lacks its sealed decision");
    }
    const AutoPlanDecision& decision =
        *options.auto_plan_decision;
    json_object_object_add(
        root.get(), "auto_using_dense_backend",
        json_object_new_boolean(!decision.selected_sparse));
    json_object_object_add(
        root.get(), "auto_dense_backend",
        json_object_new_string("dense_cuquantum"));
    json_object_object_add(
        root.get(), "auto_controller_kind",
        json_object_new_string(kPlanMajorityController.data()));
    json_object_object_add(
        root.get(), "conversion_attempts",
        json_object_new_uint64(0U));
    json_object_object_add(
        root.get(), "conversion_failures",
        json_object_new_uint64(0U));
    json_object_object_add(
        root.get(), "conversion_elapsed_ns",
        json_object_new_double(0.0));
    json_object_object_add(
        root.get(), "conversion_host_staging_bytes",
        json_object_new_uint64(0U));
    json_object_object_add(
        root.get(), "conversion_transfer_bytes",
        json_object_new_uint64(0U));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_export_cap",
        json_object_new_boolean(false));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_failure",
        json_object_new_boolean(false));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(0U));
    json_object_object_add(
        root.get(), "conversion_disabled_reason", nullptr);
    json_object_object_add(
        root.get(), "auto_plan_selector_telemetry",
        AutoPlanTelemetryJson(options));
  }
#endif
  json_object* traces = json_object_new_array_ext(
      JsonArrayCapacity(stats.gate_traces.size()));
  const std::uint32_t effective_block_bits =
      std::min(options.block_bits, logical_circuit.num_qubits);
  const std::uint64_t logical_blocks =
      std::uint64_t{1}
      << (logical_circuit.num_qubits - effective_block_bits);
  for (const auto& trace : stats.gate_traces) {
    if (trace.gate_index >= execution_circuit.gates.size()) {
      throw std::logic_error(
          "gate trace index exceeds the execution circuit");
    }
    json_object_array_add(
        traces, TraceJson(
                    trace, logical_blocks,
                    execution_circuit.gates[trace.gate_index]));
  }
  json_object_object_add(root.get(), "gate_traces", traces);
  json_object_object_add(root.get(), "storage_read_bytes",
                         json_object_new_uint64(0));
  json_object_object_add(root.get(), "storage_write_bytes",
                         json_object_new_uint64(0));
  json_object_object_add(root.get(), "mpi_bytes",
                         json_object_new_uint64(0));
#ifdef SPARSEQ_HAS_CUQUANTUM
  const std::string cuquantum_version =
      std::string("cuStateVec ") +
      sparseq::CuStateVecBackend::LibraryVersion().ToString();
  json_object_object_add(
      root.get(), "cuquantum_version",
      json_object_new_string(cuquantum_version.c_str()));
#else
  json_object_object_add(root.get(), "cuquantum_version", nullptr);
#endif
  json_object_object_add(root.get(), "mpi_version", nullptr);

  const char* encoded =
      json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PLAIN);
  if (options.output_path == "-") {
    std::cout << encoded << '\n';
    return;
  }
  const auto parent = options.output_path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream output(options.output_path, std::ios::app);
  if (!output) {
    throw std::runtime_error("cannot open result file: " +
                             options.output_path.string());
  }
  output << encoded << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("cannot write result file: " +
                             options.output_path.string());
  }
}

void WritePlan(const Options& options,
               const sparseq::Circuit& logical_circuit,
               const sparseq::GateSchedulePlan& schedule_plan,
               const sparseq::Circuit& execution_circuit,
               const sparseq::WireLayoutPlan& layout_plan,
               const PlatformInfo& platform) {
  if (!options.plan_only || options.gate_trace_reserve == 0U ||
      options.gate_trace_reserve != execution_circuit.gates.size() ||
      options.planned_gate_semantic_digests.size() !=
          execution_circuit.gates.size()) {
    throw std::logic_error("plan-only horizon is incomplete");
  }
  JsonOwner root(json_object_new_object());
  json_object_object_add(root.get(), "schema_version", json_object_new_int(1));
  json_object_object_add(root.get(), "record_type",
                         json_object_new_string("plan"));
  json_object_object_add(root.get(), "status",
                         json_object_new_string("PASS"));
  json_object_object_add(root.get(), "backend_constructed",
                         json_object_new_boolean(false));
  json_object_object_add(root.get(), "backend_initialized",
                         json_object_new_boolean(false));
  json_object_object_add(root.get(), "gates_executed",
                         json_object_new_uint64(0U));
  json_object_object_add(root.get(), "state_observations",
                         json_object_new_uint64(0U));
  json_object_object_add(root.get(), "calibration_digest", nullptr);
  json_object_object_add(
      root.get(), "benchmark",
      json_object_new_string(options.circuit_path.empty()
                                 ? options.builtin.c_str()
                                 : "file"));
  json_object_object_add(root.get(), "backend",
                         json_object_new_string(options.backend.c_str()));
  if (options.backend == "auto_cuda_cuquantum_plan") {
    json_object_object_add(
        root.get(), "auto_controller_kind",
        json_object_new_string(kPlanMajorityController.data()));
    json_object_object_add(
        root.get(), "auto_plan_selector_telemetry",
        AutoPlanTelemetryJson(options));
  }
  json_object_object_add(
      root.get(), "precision",
      json_object_new_string(sparseq::ToString(options.precision)));
  json_object_object_add(root.get(), "qubits",
                         json_object_new_int64(logical_circuit.num_qubits));
  json_object_object_add(root.get(), "block_bits",
                         json_object_new_int64(options.block_bits));
  json_object_object_add(root.get(), "wire_layout",
                         json_object_new_string(options.wire_layout.c_str()));
  json_object_object_add(
      root.get(), "requested_wire_layout",
      json_object_new_string(
          options.requested_wire_layout.c_str()));
  json_object_object_add(
      root.get(), "wire_layout_digest",
      json_object_new_string(
          WireLayoutDigest(layout_plan.logical_to_physical).c_str()));
  json_object_object_add(
      root.get(), "gate_schedule",
      json_object_new_string(sparseq::ToString(options.gate_schedule)));
  json_object_object_add(
      root.get(), "scheduled_logical_circuit_digest",
      json_object_new_string(
          sparseq::CircuitDigest(schedule_plan.scheduled_circuit).c_str()));
  json_object_object_add(
      root.get(), "scheduled_logical_circuit_semantic_digest",
      json_object_new_string(
          CircuitSemanticDigest(
              schedule_plan.scheduled_circuit)
              .c_str()));
  json_object_object_add(
      root.get(), "execution_circuit_digest",
      json_object_new_string(
          sparseq::CircuitDigest(execution_circuit).c_str()));
  json_object_object_add(
      root.get(), "execution_circuit_semantic_digest",
      json_object_new_string(
          CircuitSemanticDigest(execution_circuit).c_str()));
  json_object_object_add(
      root.get(), "gate_trace_reserve",
      json_object_new_uint64(options.gate_trace_reserve));
  json_object_object_add(root.get(), "seed",
                         json_object_new_uint64(logical_circuit.seed));
  json_object_object_add(root.get(), "requested_depth",
                         json_object_new_uint64(options.depth));
  json_object_object_add(root.get(), "requested_active_qubits",
                         json_object_new_uint64(options.active_qubits));
  json_object_object_add(root.get(), "requested_epochs",
                         json_object_new_uint64(options.epochs));
  json_object_object_add(
      root.get(), "trace_orbit_activity",
      json_object_new_boolean(options.trace_orbit_activity));
  json_object_object_add(
      root.get(), "certified_support_fast_path",
      json_object_new_boolean(options.certified_support));
  json_object_object_add(
      root.get(), "internal_all_active_direct_commit",
      json_object_new_boolean(options.internal_all_active_direct_commit));
  json_object_object_add(
      root.get(), "external_all_active_direct_commit",
      json_object_new_boolean(options.external_all_active_direct_commit));
  json_object_object_add(
      root.get(), "external_diagonal_support_fast_path",
      json_object_new_boolean(
          options.external_diagonal_support_fast_path));
  json_object_object_add(
      root.get(), "gate_scratch_reuse",
      json_object_new_boolean(options.gate_scratch_reuse));
  json_object_object_add(
      root.get(), "deferred_monomial_epoch",
      json_object_new_boolean(options.deferred_monomial_epoch));
  json_object_object_add(
      root.get(), "affine_phase_compiler",
      json_object_new_boolean(options.affine_phase_compiler));
  json_object_object_add(
      root.get(), "block_phase_frame",
      json_object_new_boolean(options.block_phase_frame));
  json_object_object_add(
      root.get(), "active_id_orbit_planner",
      json_object_new_boolean(options.active_id_orbit_planner));
  json_object_object_add(
      root.get(), "sorted_inverse_publication_fast_path",
      json_object_new_boolean(
          options.sorted_inverse_publication_fast_path));
  json_object_object_add(
      root.get(), "zero_estimator_shadow",
      json_object_new_boolean(options.zero_estimator_shadow));
  json_object_object_add(
      root.get(), "max_deferred_monomial_actions",
      json_object_new_uint64(options.max_deferred_actions));
  json_object_object_add(root.get(), "git_sha",
                         json_object_new_string(SPARSEQ_GIT_SHA));
  json_object_object_add(root.get(), "version",
                         json_object_new_string(SPARSEQ_VERSION));
#ifdef NDEBUG
  json_object_object_add(root.get(), "build_type",
                         json_object_new_string("release"));
#else
  json_object_object_add(root.get(), "build_type",
                         json_object_new_string("debug"));
#endif
  json_object_object_add(root.get(), "compiler",
                         json_object_new_string(__VERSION__));
  const char* const power_profile = std::getenv("SPARSEQ_POWER_PROFILE");
  if (power_profile == nullptr || std::string_view(power_profile).empty() ||
      std::string_view(power_profile) == "unknown") {
    throw std::invalid_argument(
        "--plan-only requires a non-unknown SPARSEQ_POWER_PROFILE");
  }
  json_object_object_add(root.get(), "power_profile",
                         json_object_new_string(power_profile));
  std::array<char, 256U> hostname_buffer{};
  std::string hostname{"unknown"};
  if (gethostname(hostname_buffer.data(), hostname_buffer.size() - 1U) == 0) {
    hostname = hostname_buffer.data();
  }
  json_object_object_add(root.get(), "hostname",
                         json_object_new_string(hostname.c_str()));
  json_object_object_add(root.get(), "platform",
                         json_object_new_string(platform.name.c_str()));
  json_object_object_add(root.get(), "platform_digest",
                         json_object_new_string(platform.digest.c_str()));
  const std::string build_flags =
      "C++20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror;"
      "core_fingerprint=" SPARSEQ_CORE_BUILD_FINGERPRINT ";"
      "cuda_fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT ";"
      "cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
  json_object_object_add(root.get(), "build_flags",
                         json_object_new_string(build_flags.c_str()));
#ifdef SPARSEQ_HAS_CUDA
  json_object_object_add(
      root.get(), "compiled_cuda_architectures",
      json_object_new_string(SPARSEQ_CUDA_ARCHITECTURES));
  int cuda_runtime_version = 0;
  int cuda_driver_version = 0;
  const cudaError_t runtime_status =
      cudaRuntimeGetVersion(&cuda_runtime_version);
  const cudaError_t driver_status = cudaDriverGetVersion(&cuda_driver_version);
  if (runtime_status != cudaSuccess || driver_status != cudaSuccess) {
    throw std::runtime_error(
        "plan-only CUDA runtime/driver identity query failed");
  }
  json_object_object_add(
      root.get(), "cuda_runtime_version",
      json_object_new_int(cuda_runtime_version));
  json_object_object_add(
      root.get(), "cuda_driver_version",
      json_object_new_int(cuda_driver_version));
  int device = 0;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
    throw std::runtime_error("plan-only CUDA device identity query failed");
  }
  json_object_object_add(root.get(), "gpu_name",
                         json_object_new_string(properties.name));
  json_object_object_add(
      root.get(), "gpu_compute_capability",
      json_object_new_string(
          (std::to_string(properties.major) + "." +
           std::to_string(properties.minor))
              .c_str()));
#else
  throw std::invalid_argument(
      "--plan-only requires a CUDA-enabled build");
#endif
  json_object* planned = json_object_new_array_ext(
      JsonArrayCapacity(options.planned_gate_semantic_digests.size()));
  json_object* planned_gates = json_object_new_array_ext(
      JsonArrayCapacity(execution_circuit.gates.size()));
#ifdef SPARSEQ_HAS_CUQUANTUM
  if (options.planned_gate_cost_class_keys.size() !=
      execution_circuit.gates.size()) {
    throw std::logic_error("plan-only cost-class horizon is incomplete");
  }
  json_object* planned_cost_classes = json_object_new_array_ext(
      JsonArrayCapacity(options.planned_gate_cost_class_keys.size()));
#endif
  for (std::size_t index = 0U; index < execution_circuit.gates.size();
       ++index) {
    const sparseq::Gate& gate = execution_circuit.gates[index];
    const std::string digest = sparseq::GateSemanticDigest(gate);
    if (digest != options.planned_gate_semantic_digests[index]) {
      throw std::logic_error("plan-only gate digest horizon changed");
    }
    json_object_array_add(planned, json_object_new_string(digest.c_str()));
    json_object* planned_gate = json_object_new_object();
    json_object_object_add(planned_gate, "gate_index",
                           json_object_new_uint64(index));
    json_object_object_add(planned_gate, "gate_semantic_digest",
                           json_object_new_string(digest.c_str()));
    const std::string targets = sparseq::GateTargetSignature(gate);
    const std::string controls = sparseq::GateControlSignature(gate);
    const std::string algebra(sparseq::GateAlgebraClass(gate));
    json_object_object_add(planned_gate, "target_signature",
                           json_object_new_string(targets.c_str()));
    json_object_object_add(planned_gate, "control_signature",
                           json_object_new_string(controls.c_str()));
    json_object_object_add(planned_gate, "algebra_class",
                           json_object_new_string(algebra.c_str()));
    json_object_array_add(planned_gates, planned_gate);
#ifdef SPARSEQ_HAS_CUQUANTUM
    const std::string cost_class = sparseq::PortfolioCostClassKey(
        gate, std::min(options.block_bits, execution_circuit.num_qubits));
    if (cost_class != options.planned_gate_cost_class_keys[index]) {
      throw std::logic_error("plan-only cost-class horizon changed");
    }
    json_object_array_add(planned_cost_classes,
                          json_object_new_string(cost_class.c_str()));
#endif
  }
  json_object_object_add(root.get(), "planned_gate_semantic_digests",
                         planned);
  json_object_object_add(root.get(), "planned_gates", planned_gates);
#ifdef SPARSEQ_HAS_CUQUANTUM
  json_object_object_add(root.get(), "planned_gate_cost_class_keys",
                         planned_cost_classes);
#endif

  const char* encoded =
      json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PLAIN);
  if (options.output_path == "-") {
    std::cout << encoded << '\n';
    return;
  }
  const auto parent = options.output_path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream output(options.output_path, std::ios::app);
  if (!output) {
    throw std::runtime_error("cannot open plan file: " +
                             options.output_path.string());
  }
  output << encoded << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("cannot write plan file: " +
                             options.output_path.string());
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::optional<Options> options;
  std::optional<PlatformInfo> platform;
  std::optional<sparseq::Circuit> circuit;
  std::optional<sparseq::GateSchedulePlan> schedule_plan;
  std::optional<sparseq::Circuit> execution_circuit;
  std::optional<sparseq::WireLayoutPlan> layout_plan;
  std::unique_ptr<sparseq::Backend> backend;
  std::optional<std::chrono::steady_clock::time_point> execution_start;
  bool backend_initialization_attempted = false;
  bool backend_initialization_completed = false;
  bool backend_gate_attempted = false;
  bool backend_gate_attempt_requires_finalization = false;
  double layout_preprocessing_elapsed_ns = 0.0;
  std::vector<PerGateStateDigestEvidence>
      per_gate_state_digest_trace;
  NumericalBudget numerical_budget{};
  try {
    options = ParseArguments(argc, argv);
    platform = LoadPlatform(options->platform_path);
    circuit = SelectCircuit(*options);
    options->block_bits =
        std::min(options->block_bits, circuit->num_qubits);
    schedule_plan =
        PlanRequestedGateSchedule(*circuit, *options);
    if (options->backend == "auto_cuda_cuquantum_plan") {
      const auto selector_start =
          std::chrono::steady_clock::now();
      options->auto_plan_decision =
          MakeAutoPlanDecision(
              schedule_plan->scheduled_circuit, *options);
      options->wire_layout = std::string(
          AutoPlanSelectedWireLayout(*options->auto_plan_decision));
      options->auto_plan_selector_elapsed_ns =
          std::chrono::duration<double, std::nano>(
              std::chrono::steady_clock::now() - selector_start)
              .count();
      // The semantic digest seals experimental provenance but is not needed
      // to choose a backend. Keep evidence hashing outside the mandatory
      // selector time charged to the automatic path.
      options->auto_plan_schedule_semantic_digest =
          CircuitSemanticDigest(schedule_plan->scheduled_circuit);
    }
    const auto layout_start = std::chrono::steady_clock::now();
    if (options->wire_layout == "planned") {
      layout_plan =
          sparseq::PlanWireLayout(
              schedule_plan->scheduled_circuit,
              options->block_bits);
    } else {
      std::vector<std::uint32_t> identity(circuit->num_qubits);
      std::iota(identity.begin(), identity.end(), 0U);
      const sparseq::LayoutCostBreakdown identity_cost =
          sparseq::PredictLayoutCost(
              schedule_plan->scheduled_circuit,
              identity, options->block_bits);
      layout_plan = sparseq::WireLayoutPlan{
          circuit->num_qubits,
          options->block_bits,
          std::move(identity),
          identity_cost,
          identity_cost,
          0U,
          1U,
      };
    }
    execution_circuit = sparseq::ApplyWireLayout(
        schedule_plan->scheduled_circuit,
        layout_plan->logical_to_physical);
    options->planned_gate_semantic_digests.clear();
    options->planned_gate_semantic_digests.reserve(
        execution_circuit->gates.size());
#ifdef SPARSEQ_HAS_CUQUANTUM
    options->planned_gate_cost_class_keys.clear();
    options->planned_gate_cost_class_keys.reserve(
        execution_circuit->gates.size());
#endif
    for (const sparseq::Gate& gate : execution_circuit->gates) {
      options->planned_gate_semantic_digests.push_back(
          sparseq::GateSemanticDigest(gate));
#ifdef SPARSEQ_HAS_CUQUANTUM
      options->planned_gate_cost_class_keys.push_back(
          sparseq::PortfolioCostClassKey(
              gate, std::min(options->block_bits,
                             execution_circuit->num_qubits)));
#endif
    }
    options->planned_projection_opportunities.clear();
    if (options->backend == "block_sparse_budgeted_cuda" &&
        options->budgeted_projection_mode ==
            "mass_epoch_scoped") {
      options->planned_projection_opportunities =
          sparseq::PlanMassEpochProjectionOpportunities(
              *execution_circuit, options->block_bits);
    }
    layout_preprocessing_elapsed_ns =
        std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - layout_start)
            .count();
    // Reserve the complete trace before initialization so allocations cannot
    // contaminate Backend::ApplyGate timing or invalidate calibrated policy.
    options->gate_trace_reserve = circuit->gates.size();
    if (options->plan_only) {
      if (!options->calibration_path.empty()) {
        throw std::invalid_argument(
            "--plan-only cannot consume a calibration artifact");
      }
      if (options->verify_each_gate || options->verify_final_state ||
          options->final_state_evidence ||
          options->per_gate_state_digest_trace) {
        throw std::invalid_argument(
            "--plan-only requires all state observers and verification "
            "to be disabled");
      }
      WritePlan(*options, *circuit, *schedule_plan, *execution_circuit,
                *layout_plan, *platform);
      return 0;
    }
    numerical_budget = MakeNumericalBudget(*options, circuit->gates.size());
    backend = MakeBackend(*options);
    // Initialize may grow to contain asynchronous device work. If it throws,
    // no generic Backend contract can prove that stats/export are safe, so
    // the failure path suppresses machine-readable backend evidence.
    backend_initialization_attempted = true;
    backend->Initialize(circuit->num_qubits);
    backend_initialization_completed = true;
    if (options->per_gate_state_digest_trace) {
      per_gate_state_digest_trace.reserve(
          circuit->gates.size());
    }

    sparseq::BackendConfig reference_config;
    reference_config.precision = options->precision;
    reference_config.max_export_amplitudes = std::uint64_t{1} << 24;
    reference_config.gate_trace_reserve = options->gate_trace_reserve;
    reference_config.trace_nonzero_amplitudes =
        options->trace_nonzero_amplitudes;
    std::unique_ptr<sparseq::Backend> reference;
    std::unique_ptr<sparseq::Backend> original_order_reference;
    if (options->verify_each_gate && backend->name() != "cpu_reference") {
      if (circuit->num_qubits > 24) {
        throw std::invalid_argument(
            "per-gate verification is limited to 24 qubits; pass "
            "--no-verify-each-gate for larger runs");
      }
      reference = std::make_unique<sparseq::DenseBackend>(reference_config);
      reference->Initialize(circuit->num_qubits);
      if (!GateScheduleIsIdentity(*schedule_plan)) {
        original_order_reference =
            std::make_unique<sparseq::DenseBackend>(
                reference_config);
        original_order_reference->Initialize(
            circuit->num_qubits);
      }
    } else if (options->verify_each_gate &&
               !GateScheduleIsIdentity(*schedule_plan)) {
      original_order_reference =
          std::make_unique<sparseq::DenseBackend>(
              reference_config);
      original_order_reference->Initialize(
          circuit->num_qubits);
    } else if (options->verify_final_state) {
      reference = MakeVerificationBackend(*options);
      reference->Initialize(circuit->num_qubits);
    }

    Accuracy worst_accuracy;
    std::optional<Accuracy> measured_accuracy;
    std::optional<double> achieved_final_fidelity;
    std::optional<FinalStateObservableAccuracy>
        final_state_observable_accuracy;
    std::optional<ReferenceBlockMassConcentrationEvidence>
        reference_mass_concentration;
    if (options->verify_each_gate && reference) {
      reference_mass_concentration =
          MakeReferenceBlockMassConcentrationEvidence(
              circuit->num_qubits, options->block_bits,
              circuit->gates.size());
    }
    std::optional<std::vector<std::complex<double>>>
        last_per_gate_reference_state;
    double reference_mass_concentration_elapsed_ns = 0.0;
    double per_gate_state_digest_trace_elapsed_ns = 0.0;
    std::string accuracy_scope = "not_computed";
    execution_start = std::chrono::steady_clock::now();
    for (std::size_t gate_index = 0U;
         gate_index < circuit->gates.size(); ++gate_index) {
      // Set this before entering ApplyGate: a throwing asynchronous backend
      // may already have enqueued device work.  It remains set across later
      // observer failures because successful ApplyGate does not itself imply
      // host-visible completion.
      backend_gate_attempted = true;
      backend_gate_attempt_requires_finalization = true;
      backend->ApplyGate(execution_circuit->gates[gate_index]);
      std::optional<std::vector<std::complex<double>>>
          canonical_backend_state;
      if (reference) {
        reference->ApplyGate(
            options->verify_each_gate
                ? schedule_plan->scheduled_circuit
                      .gates[gate_index]
                : circuit->gates[gate_index]);
        if (options->verify_each_gate) {
          std::vector<std::complex<double>> reference_state =
              reference->ExportState();
          canonical_backend_state =
              CanonicalExportState(
                  *backend, layout_plan->logical_to_physical);
          Accuracy current =
              CompareStates(
                  *canonical_backend_state, reference_state);
          ValidateMeasuredAccuracy(
              "per-gate differential", current, *options,
              numerical_budget);
          worst_accuracy.relative_l2 =
              std::max(worst_accuracy.relative_l2, current.relative_l2);
          worst_accuracy.norm_drift =
              std::max(worst_accuracy.norm_drift, current.norm_drift);
          worst_accuracy.fidelity =
              std::min(worst_accuracy.fidelity, current.fidelity);
          if (!reference_mass_concentration.has_value()) {
            throw std::logic_error(
                "per-gate reference mass concentration was not initialized");
          }
          const auto concentration_start =
              std::chrono::steady_clock::now();
          if (IsIdentityWireLayout(
                  layout_plan->logical_to_physical)) {
            AppendReferenceBlockMassConcentration(
                *reference_mass_concentration, gate_index,
                reference_state);
          } else {
            const std::vector<std::complex<double>> physical_state =
                sparseq::PermuteStateLogicalToPhysical(
                    reference_state,
                    layout_plan->logical_to_physical);
            AppendReferenceBlockMassConcentration(
                *reference_mass_concentration, gate_index,
                physical_state);
          }
          reference_mass_concentration_elapsed_ns +=
              std::chrono::duration<double, std::nano>(
                  std::chrono::steady_clock::now() -
                  concentration_start)
                  .count();
          if (gate_index + 1U == circuit->gates.size()) {
            last_per_gate_reference_state =
                std::move(reference_state);
          }
        }
      }
      if (original_order_reference) {
        original_order_reference->ApplyGate(
            circuit->gates[gate_index]);
      }
      if (options->per_gate_state_digest_trace) {
        const auto evidence_start =
            std::chrono::steady_clock::now();
        if (!canonical_backend_state.has_value()) {
          canonical_backend_state =
              CanonicalExportState(
                  *backend,
                  layout_plan->logical_to_physical);
        }
        PerGateStateDigestEvidence evidence;
        evidence.gate_index =
            static_cast<std::uint64_t>(gate_index);
        evidence.state = DigestCanonicalStateEvidence(
            *canonical_backend_state);
        evidence.evidence_elapsed_ns =
            std::chrono::duration<double, std::nano>(
                std::chrono::steady_clock::now() -
                evidence_start)
                .count();
        per_gate_state_digest_trace_elapsed_ns +=
            evidence.evidence_elapsed_ns;
        per_gate_state_digest_trace.push_back(
            std::move(evidence));
      }
    }
    // A successful run may not leave logical gate work hidden in a host-side
    // queue. Include the backend's explicit materialization boundary in the
    // reported charged gate-path interval.
    backend->Finalize();
    backend_gate_attempt_requires_finalization = false;
    if (reference) {
      reference->Finalize();
    }
    if (original_order_reference) {
      original_order_reference->Finalize();
    }
    if (backend->stats().structural_false_zero_events != 0U) {
      throw std::runtime_error(
          "backend-internal exact payload witness caught a structural "
          "false-zero decision");
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ns_before_mass_exclusion =
        std::chrono::duration<double, std::nano>(
            end - *execution_start)
            .count();
    const double elapsed_ns = std::max(
        0.0, elapsed_ns_before_mass_exclusion -
                 reference_mass_concentration_elapsed_ns -
                 per_gate_state_digest_trace_elapsed_ns);
    if (reference_mass_concentration.has_value()) {
      const auto concentration_finalize_start =
          std::chrono::steady_clock::now();
      FinalizeReferenceBlockMassConcentration(
          *reference_mass_concentration);
      reference_mass_concentration_elapsed_ns +=
          std::chrono::duration<double, std::nano>(
              std::chrono::steady_clock::now() -
              concentration_finalize_start)
              .count();
      reference_mass_concentration->elapsed_ns =
          reference_mass_concentration_elapsed_ns;
    }
    if (options->verify_each_gate && reference) {
      const std::vector<std::complex<double>> canonical_state =
          CanonicalExportState(
              *backend, layout_plan->logical_to_physical);
      if (!last_per_gate_reference_state.has_value()) {
        last_per_gate_reference_state = reference->ExportState();
      }
      const std::vector<std::complex<double>>&
          scheduled_reference_state =
              *last_per_gate_reference_state;
      Accuracy final_accuracy =
          CompareStates(canonical_state, scheduled_reference_state);
      ValidateMeasuredAccuracy(
          "final-state differential", final_accuracy, *options,
          numerical_budget);
      worst_accuracy.relative_l2 =
          std::max(worst_accuracy.relative_l2,
                   final_accuracy.relative_l2);
      worst_accuracy.norm_drift =
          std::max(worst_accuracy.norm_drift,
                   final_accuracy.norm_drift);
      worst_accuracy.fidelity =
          std::min(worst_accuracy.fidelity,
                   final_accuracy.fidelity);
      achieved_final_fidelity = final_accuracy.fidelity;
      if (original_order_reference) {
        const std::vector<std::complex<double>>
            original_order_reference_state =
                original_order_reference->ExportState();
        Accuracy semantic_accuracy =
            CompareStates(canonical_state,
                          original_order_reference_state);
        ValidateMeasuredAccuracy(
            "gate-schedule original-order final differential",
            semantic_accuracy, *options, numerical_budget);
        worst_accuracy.relative_l2 =
            std::max(worst_accuracy.relative_l2,
                     semantic_accuracy.relative_l2);
        worst_accuracy.norm_drift =
            std::max(worst_accuracy.norm_drift,
                     semantic_accuracy.norm_drift);
        worst_accuracy.fidelity =
            std::min(worst_accuracy.fidelity,
                     semantic_accuracy.fidelity);
        achieved_final_fidelity =
            semantic_accuracy.fidelity;
        final_state_observable_accuracy =
            CompareFinalStateObservables(
                canonical_state, original_order_reference_state,
                circuit->num_qubits);
      } else {
        final_state_observable_accuracy =
            CompareFinalStateObservables(
                canonical_state, scheduled_reference_state,
                circuit->num_qubits);
      }
      measured_accuracy = worst_accuracy;
      accuracy_scope =
          original_order_reference
              ? "per_gate_scheduled_cpu_dense_and_original_order_final_differential"
              : "per_gate_cpu_dense_differential";
    } else if (options->verify_final_state && reference) {
      const std::vector<std::complex<double>> canonical_state =
          CanonicalExportState(
              *backend, layout_plan->logical_to_physical);
      const std::vector<std::complex<double>> reference_state =
          reference->ExportState();
      Accuracy current =
          CompareStates(canonical_state, reference_state);
      ValidateMeasuredAccuracy(
          "final-state differential", current, *options,
          numerical_budget);
      measured_accuracy = current;
      achieved_final_fidelity = current.fidelity;
      final_state_observable_accuracy =
          CompareFinalStateObservables(
              canonical_state, reference_state, circuit->num_qubits);
      accuracy_scope =
          "final_state_" + options->verification_backend + "_differential";
    } else if (options->verify_each_gate &&
               original_order_reference) {
      Accuracy current =
          CompareStates(
              CanonicalExportState(
                  *backend, layout_plan->logical_to_physical),
              original_order_reference->ExportState());
      ValidateMeasuredAccuracy(
          "gate-schedule original-order final differential",
          current, *options, numerical_budget);
      measured_accuracy = current;
      achieved_final_fidelity = current.fidelity;
      accuracy_scope =
          "scheduled_cpu_backend_original_order_final_differential";
    } else if (options->verify_each_gate) {
      const auto state = CanonicalExportState(
          *backend, layout_plan->logical_to_physical);
      measured_accuracy = CompareStates(state, state);
      accuracy_scope = "final_norm_only";
      ValidateMeasuredAccuracy(
          "final-state normalization", *measured_accuracy, *options,
          numerical_budget);
      achieved_final_fidelity = measured_accuracy->fidelity;
    }
    std::optional<FinalStateEvidence> final_state_evidence;
    if (options->final_state_evidence) {
      final_state_evidence = CollectFinalStateEvidence(
          *backend, layout_plan->logical_to_physical);
    }
    WriteResult(*options, *circuit, *schedule_plan,
                *execution_circuit, *layout_plan,
                layout_preprocessing_elapsed_ns, *backend,
                std::optional<double>{elapsed_ns},
                measured_accuracy, achieved_final_fidelity,
                final_state_observable_accuracy, final_state_evidence,
                per_gate_state_digest_trace,
                reference_mass_concentration,
                accuracy_scope, numerical_budget, *platform, "PASS",
                std::nullopt, std::nullopt);
  } catch (const std::exception& error) {
    std::cerr << "sparseq-run: " << error.what() << '\n';
    bool backend_is_safe_for_failure_evidence = true;
    std::string failure_backend_fence_status =
        backend_gate_attempted
            ? "already_completed_before_failure_elapsed_measurement"
            : "not_required_before_backend_gate_attempt";
    if (backend != nullptr && backend_initialization_attempted &&
        !backend_initialization_completed) {
      backend_is_safe_for_failure_evidence = false;
      std::cerr
          << "sparseq-run: backend initialization did not complete; "
             "suppressing potentially unfenced machine-readable backend "
             "evidence\n";
    }
    if (backend != nullptr &&
        backend_gate_attempt_requires_finalization &&
        backend_is_safe_for_failure_evidence) {
      try {
        // Fence before reading stats or stopping the failure timer.  If this
        // fails, the backend may still own in-flight work; preserve the
        // original exception and deliberately emit no potentially unsafe
        // machine-readable record.
        backend->Finalize();
        backend_gate_attempt_requires_finalization = false;
        failure_backend_fence_status =
            "completed_before_failure_elapsed_measurement";
      } catch (const std::exception& fence_error) {
        backend_is_safe_for_failure_evidence = false;
        std::cerr
            << "sparseq-run: could not fence failed execution; "
               "preserving original exception and suppressing unsafe "
               "failure evidence: "
            << fence_error.what() << '\n';
      } catch (...) {
        backend_is_safe_for_failure_evidence = false;
        std::cerr
            << "sparseq-run: could not fence failed execution; "
               "preserving original exception and suppressing unsafe "
               "failure evidence: non-standard exception\n";
      }
    }
    if (options.has_value() && platform.has_value() && circuit.has_value() &&
        schedule_plan.has_value() && execution_circuit.has_value() &&
        layout_plan.has_value() &&
        backend != nullptr && backend_is_safe_for_failure_evidence) {
      const std::optional<double> elapsed_ns =
          execution_start.has_value()
              ? std::optional<double>(
                    std::chrono::duration<double, std::nano>(
                        std::chrono::steady_clock::now() -
                        *execution_start)
                        .count())
              : std::nullopt;
      try {
        WriteResult(*options, *circuit, *schedule_plan,
                    *execution_circuit, *layout_plan,
                    layout_preprocessing_elapsed_ns, *backend, elapsed_ns,
                    std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, per_gate_state_digest_trace,
                    std::nullopt,
                    "failed_before_accuracy_validation",
                    numerical_budget, *platform, "FAIL",
                    std::string{"exception"},
                    failure_backend_fence_status);
      } catch (const std::exception& write_error) {
        std::cerr << "sparseq-run: could not record failure: "
                  << write_error.what() << '\n';
      }
    }
    return 1;
  }
  return 0;
}
