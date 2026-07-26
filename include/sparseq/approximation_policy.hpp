#pragma once

#include "sparseq/accuracy.hpp"
#include "sparseq/types.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sparseq {

// Per-block squared-mass evolution under one exact gate. A preserve/permute
// classification is a semantic proof, not a numerical prediction: it may
// suppress redundant retained-mass measurements but can never authorize a
// deletion.
enum class BlockMassEvolution : std::uint8_t {
  kPreserveIds,
  kPermuteIds,
  kUnknown,
};

[[nodiscard]] const char* ToString(BlockMassEvolution evolution) noexcept;

// One retained-mass opportunity immediately after a gate whose output block
// masses cannot be proven equal to a permutation of its input masses.
// `epoch_end_gate_exclusive` is the next such gate (or circuit end). The
// payload-work lower bound excludes signed monomials because a metadata fast
// path can make their avoided payload cost zero.
struct ProjectionOpportunityHint {
  std::size_t gate_index{};
  std::size_t epoch_end_gate_exclusive{};
  std::uint64_t future_payload_gates_lower_bound{};
  std::string gate_semantic_digest;
};

// Classifies a validated 1--2 target unitary in the fixed computational-basis
// block geometry. All-internal targets and diagonal matrices preserve block
// IDs. A monomial whose external output bits are independent of internal
// coordinates permutes whole blocks. Every ambiguous case fails closed to
// kUnknown.
[[nodiscard]] BlockMassEvolution ClassifyBlockMassEvolution(
    const Gate& gate, std::uint32_t block_bits) noexcept;

// Splits a validated execution circuit into maximal block-mass-stable epochs.
// There is at most one opportunity per epoch, at the mass-changing boundary
// that precedes it. Returned gate digests bind the plan to the final scheduled
// and wire-laid-out circuit.
[[nodiscard]] std::vector<ProjectionOpportunityHint>
PlanMassEpochProjectionOpportunities(const Circuit& circuit,
                                     std::uint32_t block_bits);

// Metadata that binds a pruning decision to one logical-state generation.
// The caller supplies a digest of the complete policy configuration.
struct ApproximationPlanContext {
  std::uint64_t receipt_id{};
  std::uint64_t gate_index{};
  std::uint64_t operation_index{};
  std::uint64_t expected_semantic_generation{};
  PolicyDigest policy_digest{};
};

struct BlockL2ThresholdPolicy {
  // A nonzero block is eligible when its measured L2 norm is no greater than
  // this value. The accuracy contract can reduce the eligible prefix further.
  long double maximum_block_l2_norm{};
};

struct RetainedMassPolicy {
  // The planner retains at least this fraction of the measured squared norm,
  // in addition to satisfying the ledger's cumulative distance budget.
  double minimum_retained_mass_fraction{1.0};
};

struct BlockMassMeasurement {
  std::uint64_t logical_block_id{};
  std::size_t input_block_index{};
  long double norm2{};
  bool exact_zero{true};
};

enum class ApproximationPlanStatus {
  kNoOp,
  kExactZeroDeletion,
  kApproximationPrepared,
  kExactContractFallback,
  kPolicyFallback,
  kBudgetFallback,
  kNonFiniteFallback,
  kArithmeticOverflowFallback,
  kZeroNormFallback,
};

[[nodiscard]] const char* ToString(ApproximationPlanStatus status) noexcept;

// This is an immutable transaction plan: constructing it never changes the
// payload. When receipt is present, AccuracyLedger already holds that same
// receipt in its prepared state. The caller must publish the listed deletion
// atomically with CommitPrepared, or call CancelPrepared on rollback.
struct ApproximationTransactionPlan {
  ApproximationPlanStatus status{ApproximationPlanStatus::kNoOp};
  ApproximationMethod method{ApproximationMethod::kBlockNorm};
  std::uint64_t semantic_generation{};
  std::size_t block_size{};

  // Canonical order is increasing measured norm, then logical block ID.
  std::vector<BlockMassMeasurement> measured_blocks;
  std::vector<std::uint64_t> deleted_logical_block_ids;
  std::vector<std::uint64_t> approximately_deleted_logical_block_ids;
  std::vector<std::uint64_t> kept_logical_block_ids;

  long double candidate_pre_norm2{};
  long double removed_norm2{};
  long double retained_norm2{};
  double removed_mass_fraction_upper{};
  std::size_t eligible_nonzero_block_count{};
  std::optional<ApproximationReceipt> receipt;
};

struct AmplitudeMassMeasurement {
  std::uint64_t basis_index{};
  std::size_t input_amplitude_index{};
  long double norm2{};
  bool exact_zero{true};
};

// Transaction plan for a projection in the fixed computational basis. The
// input must describe a complete sparse state: omitted basis indices are
// assumed to be exact zero. Canonical order is increasing measured norm, then
// basis index. This type is intentionally separate from the block plan so a
// backend cannot accidentally interpret amplitude coordinates as block IDs.
struct AmplitudeApproximationTransactionPlan {
  ApproximationPlanStatus status{ApproximationPlanStatus::kNoOp};
  ApproximationMethod method{
      ApproximationMethod::kAmplitudeRetainedMass};
  std::uint64_t semantic_generation{};

  std::vector<AmplitudeMassMeasurement> measured_amplitudes;
  std::vector<std::uint64_t> deleted_basis_indices;
  std::vector<std::uint64_t> approximately_deleted_basis_indices;
  std::vector<std::uint64_t> kept_basis_indices;

  long double candidate_pre_norm2{};
  long double removed_norm2{};
  long double retained_norm2{};
  double removed_mass_fraction_upper{};
  std::size_t eligible_nonzero_amplitude_count{};
  std::optional<ApproximationReceipt> receipt;
};

// The payload is block-major and must contain
// logical_block_ids.size() * block_size amplitudes. Logical IDs must be
// unique. Exact zeros are removable without a receipt; every nonzero deletion
// requires an admitted receipt.
[[nodiscard]] ApproximationTransactionPlan PlanBlockL2Threshold(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, const BlockL2ThresholdPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger);

[[nodiscard]] ApproximationTransactionPlan PlanRetainedMass(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, const RetainedMassPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger);

// Selects the lowest-mass global amplitudes while retaining at least the
// policy fraction and satisfying the ledger's cumulative trace-distance
// budget. A nonzero deletion always prepares an
// kAmplitudeRetainedMass receipt. The function only plans a projection; it
// neither mutates nor renormalizes the caller's payload. It is a correctness
// oracle and does not imply storage or kernel savings until a backend provides
// an intra-block sparse payload representation.
[[nodiscard]] AmplitudeApproximationTransactionPlan
PlanAmplitudeRetainedMass(
    std::span<const std::uint64_t> basis_indices,
    std::span<const std::complex<double>> amplitudes,
    const RetainedMassPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger);

}  // namespace sparseq
