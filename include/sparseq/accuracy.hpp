#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sparseq {

inline constexpr std::uint32_t kAccuracyReceiptSchemaVersion = 2U;
inline constexpr std::string_view kAccuracyCompositionRule =
    "pure_state_trace_distance_sum_v2";
inline constexpr std::string_view kAccuracyRoundingPolicy =
    "rational_target_budget_down_projection_interval_outward_v2";
inline constexpr double kMeasuredSquaredFidelityBoundarySlack = 2.0e-12;
inline constexpr std::string_view
    kMeasuredSquaredFidelityRoundoffPolicy =
        "finite_absolute_boundary_slack_then_endpoint_normalization_v1";

// Validates the physical [0, 1] range of a measured normalized squared state
// overlap. A finite value may cross either endpoint only by the registered
// absolute roundoff slack, in which case it is normalized to that endpoint.
// Non-finite values and larger excursions fail closed.
[[nodiscard]] double NormalizeMeasuredSquaredFidelity(double value);

enum class AccuracyContractId {
  kExact,
  kF9999,
  kF99,
  kF95,
  kF90,
};

struct AccuracyContract {
  AccuracyContractId id{AccuracyContractId::kExact};
  double target_fidelity_squared{1.0};
  std::uint64_t target_fidelity_squared_numerator{1U};
  std::uint64_t target_fidelity_squared_denominator{1U};
  double trace_distance_budget{0.0};
  bool deliberate_deletion_allowed{false};
};

[[nodiscard]] AccuracyContract MakeAccuracyContract(AccuracyContractId id);
[[nodiscard]] AccuracyContract ParseAccuracyContract(std::string_view value);
[[nodiscard]] const char* ToString(AccuracyContractId id) noexcept;

enum class ApproximationMethod {
  kBlockNorm,
  kBlockRetainedMass,
  kAmplitudeRetainedMass,
  kBasisAdaptiveRetainedMass,
  kLossyCodec,
};

[[nodiscard]] const char* ToString(ApproximationMethod method) noexcept;

using PolicyDigest = std::array<std::uint8_t, 32>;

struct ProjectionDebit {
  // The candidate norm is a lower bound and removed norm is an upper bound.
  // This interval orientation makes every derived deletion cost conservative.
  double candidate_pre_norm2_lower{};
  double removed_norm2_upper{};
  double removed_mass_fraction_upper{};
  double local_overlap_abs_lower{};
  double local_fidelity_squared_lower{};
  double trace_distance_debit_upper{};
};

// Computes an outward-rounded upper bound for a projection followed by
// renormalization. The caller must supply a finite positive pre-projection
// norm lower bound and a finite, strictly positive removed norm upper bound
// smaller than the pre-norm lower bound.
[[nodiscard]] ProjectionDebit ComputeProjectionDebit(
    double candidate_pre_norm2_lower, double removed_norm2_upper);

struct ApproximationProposal {
  std::uint64_t receipt_id{};
  std::uint64_t gate_index{};
  std::uint64_t operation_index{};
  std::uint64_t pre_semantic_generation{};
  AccuracyContractId contract_id{AccuracyContractId::kExact};
  ApproximationMethod method{ApproximationMethod::kBlockNorm};
  double candidate_pre_norm2_lower{};
  double removed_norm2_upper{};
  PolicyDigest policy_digest{};
};

enum class AdmissionDecision {
  kAdmit,
  kExactFallback,
};

struct ApproximationReceipt {
  std::uint32_t schema_version{kAccuracyReceiptSchemaVersion};
  std::uint64_t receipt_id{};
  std::uint64_t gate_index{};
  std::uint64_t operation_index{};
  std::uint64_t pre_semantic_generation{};
  std::uint64_t post_semantic_generation{};
  AccuracyContractId contract_id{AccuracyContractId::kExact};
  ApproximationMethod method{ApproximationMethod::kBlockNorm};
  ProjectionDebit debit{};
  double cumulative_debit_before{};
  double cumulative_debit_after{};
  PolicyDigest policy_digest{};
};

struct ProjectionAdmission {
  AdmissionDecision decision{AdmissionDecision::kExactFallback};
  std::optional<ApproximationReceipt> receipt;
};

// AccuracyLedger separates a logical-state generation from sparse-index
// generations. PrepareProjection performs all validation and allocation that
// may fail. CommitPrepared is allocation-free and noexcept, allowing a backend
// to publish its state buffers and receipt as one final commit sequence.
class AccuracyLedger final {
 public:
  explicit AccuracyLedger(AccuracyContract contract);

  [[nodiscard]] const AccuracyContract& contract() const noexcept;
  [[nodiscard]] std::uint64_t semantic_generation() const noexcept;
  [[nodiscard]] double cumulative_debit() const noexcept;
  [[nodiscard]] const std::vector<ApproximationReceipt>& receipts() const
      noexcept;
  [[nodiscard]] bool has_prepared_receipt() const noexcept;

  [[nodiscard]] ProjectionAdmission PrepareProjection(
      const ApproximationProposal& proposal);

  // Returns false if the caller presents a stale or different receipt.
  // A successful call advances semantic_generation exactly once.
  [[nodiscard]] bool CommitPrepared(
      const ApproximationReceipt& receipt) noexcept;

  void CancelPrepared() noexcept;

  // Commits a gate that did not deliberately delete state.
  // Throws if expected_generation is stale or an approximation is pending.
  void CommitExact(std::uint64_t expected_generation);

 private:
  [[nodiscard]] bool HasReceiptId(std::uint64_t receipt_id) const noexcept;

  AccuracyContract contract_;
  std::uint64_t semantic_generation_{};
  double cumulative_debit_{};
  std::vector<ApproximationReceipt> receipts_;
  std::optional<ApproximationReceipt> prepared_;
};

}  // namespace sparseq
