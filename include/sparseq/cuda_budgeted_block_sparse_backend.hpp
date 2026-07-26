#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "sparseq/accuracy.hpp"
#include "sparseq/approximation_policy.hpp"
#include "sparseq/backend.hpp"

namespace sparseq {

enum class CudaBudgetedProjectionMode : std::uint8_t {
  kLegacyFixedRetain,
  kFixedScoped,
  kMassEpochScoped,
};

[[nodiscard]] const char* ToString(
    CudaBudgetedProjectionMode mode) noexcept;

// Controls whether an admitted approximation is published or evaluated as an
// exact-state counterfactual while the exact (structural-zero-only) state is
// published. Shadow mode is an instrumentation contract: it executes the same
// mass/sort/selection/ROI/admission path and advances a separate decision
// ledger, but it cannot deliberately delete or renormalize payload. After the
// first admitted deletion, later observations remain on the exact trajectory
// and therefore do not reproduce commit mode's post-deletion decisions.
enum class CudaBudgetedPublicationMode : std::uint8_t {
  kCommit,
  kShadowNoDelete,
};

[[nodiscard]] const char* ToString(
    CudaBudgetedPublicationMode mode) noexcept;

inline constexpr std::uint32_t
    kApproximationSelectionWitnessSchemaVersion = 1U;
inline constexpr std::string_view
    kApproximationSelectionDigestDomain =
        "sparseq-cuda-approximation-selection-logical-block-ids-v1";
inline constexpr std::string_view
    kApproximationSelectionBindingDigestDomain =
        "sparseq-cuda-approximation-selection-receipt-coordinate-"
        "binding-v1";

// Correctness-only evidence that binds an admitted AccuracyReceipt to the
// exact logical block IDs selected for deliberate deletion. This is kept
// parallel to AccuracyReceipt so the stable receipt schema remains unchanged.
//
// selection_digest is SHA-256 over its domain, the deletion count, and the
// strictly increasing logical block IDs. receipt_selection_binding_digest is
// SHA-256 over its domain, the receipt-coordinate fields below, the serialized
// deletion count, and selection_digest. Receipt numeric bounds remain in the
// parallel AccuracyReceipt and are compared separately by evidence processors.
// The selected IDs themselves are deliberately not retained after hashing.
struct ApproximationSelectionWitness {
  std::uint32_t schema_version{
      kApproximationSelectionWitnessSchemaVersion};
  std::uint64_t receipt_id{};
  std::uint64_t gate_index{};
  std::uint64_t operation_index{};
  std::uint64_t pre_semantic_generation{};
  PolicyDigest policy_digest{};
  std::uint64_t approximately_deleted_logical_block_count{};
  PolicyDigest selection_digest{};
  PolicyDigest receipt_selection_binding_digest{};
};

// Configuration for the GPU-resident fidelity-budgeted block-sparse backend.
//
// Approximate contracts currently require FP64. This is intentional: the
// AccuracyLedger accounts for projection error, not FP32 quantization error.
// The exact contract supports both FP32 and FP64.
struct CudaBudgetedBlockSparseConfig {
  BackendConfig backend{};
  AccuracyContractId accuracy_contract{AccuracyContractId::kExact};
  // Deliberate projection is considered after this many exact gate
  // publications. Exact structural-zero compaction still runs after every
  // gate, independently of this interval.
  std::size_t approximation_interval{1U};
  // In addition to the cumulative AccuracyLedger budget, every admitted
  // projection retains at least this fraction of the measured squared norm.
  double minimum_retained_mass_fraction{0.0};
  // Binds every receipt to the complete policy configuration. Approximate
  // contracts reject an all-zero digest.
  PolicyDigest policy_digest{};
  // Exact signed-unit monomial gates may bypass post-gate mass
  // classification between deliberate-projection points. Disabling this is
  // an ablation control; it does not change numerical semantics.
  bool enable_signed_monomial_fast_path{true};
  // When a deliberate projection cannot occur, classify exact support
  // directly instead of computing block masses. The legacy mass scan remains
  // available as an explicit microbenchmark ablation.
  bool enable_support_only_fast_path{true};
  // Canonical controller/workspace mode. Legacy preserves the v3 fixed
  // interval and high-water scratch behavior. Scoped modes release
  // projection-only arrays and oversized publication spares after commit.
  CudaBudgetedProjectionMode projection_mode{
      CudaBudgetedProjectionMode::kLegacyFixedRetain};
  // kShadowNoDelete measures exact-trajectory approximation-decision work
  // plus the exact-selection restoration needed to veto publication. It is a
  // charged controller-plus-restoration proxy, not a pure-controller timer or
  // a mathematical upper bound on another execution. The primary ledger and
  // state remain exact; shadow_ledger() exposes the counterfactual controller
  // budget.
  CudaBudgetedPublicationMode publication_mode{
      CudaBudgetedPublicationMode::kCommit};
  // Correctness-only receipt-to-selection evidence. Enabling this copies
  // candidate logical IDs and pre-publication keep flags to the host and
  // hashes them, so performance runs must leave it disabled.
  bool enable_approximation_selection_witness{false};
  // Ordered, execution-circuit-bound opportunities used only by
  // kMassEpochScoped. A gate digest mismatch disables all later deliberate
  // projection while preserving exact execution.
  std::vector<ProjectionOpportunityHint> projection_opportunities;
  // Static, deterministic ROI threshold. After actual retained-mass
  // selection proposes D approximate block deletions, publication is admitted
  // only when D * future_payload_gates_lower_bound is strictly greater than
  // this value. It is a cost veto, never deletion authority.
  std::uint64_t minimum_avoided_block_gate_uses{};
};

// Canonically binds the approximation method, contract, interval, retained
// mass floor, precision, block geometry, and exact-path ablations.
// Approximate configurations must carry exactly this digest; arbitrary
// nonzero digests fail closed.
[[nodiscard]] PolicyDigest MakeCudaBudgetedPolicyDigest(
    const CudaBudgetedBlockSparseConfig& config);

struct CudaBudgetedPruningCounters {
  std::uint64_t mass_measurements{};
  std::uint64_t support_only_scans{};
  std::uint64_t support_only_candidate_blocks{};
  // One witnessed decision is counted per classifier-proposed structural
  // zero whose candidate payload is scanned independently.
  std::uint64_t structural_zero_witnessed_decisions{};
  std::uint64_t structural_false_zero_vetoes{};
  std::uint64_t structural_zero_witness_payload_bytes_read{};
  std::uint64_t projection_points{};
  std::uint64_t device_radix_sorts{};
  std::uint64_t approximation_commits{};
  std::uint64_t exact_commits{};
  std::uint64_t interval_exact_commits{};
  std::uint64_t exact_contract_commits{};
  std::uint64_t no_prune_exact_commits{};
  std::uint64_t budget_fallbacks{};
  std::uint64_t nonfinite_fallbacks{};
  std::uint64_t arithmetic_fallbacks{};
  std::uint64_t exact_zero_blocks_deleted{};
  std::uint64_t approximately_deleted_blocks{};
  std::uint64_t device_compactions{};
  std::uint64_t device_renormalizations{};
  std::uint64_t signed_monomial_fast_path_gates{};
  std::uint64_t signed_monomial_single_support_gates{};
  std::uint64_t signed_monomial_block_mapping_gates{};
  std::uint64_t signed_monomial_id_radix_sorts{};
  std::uint64_t pruning_bypassed_gates{};
  std::uint64_t host_scalar_bytes{};
  std::uint64_t pruning_payload_bytes_read{};
  std::uint64_t pruning_payload_bytes_written{};
  std::uint64_t mass_epoch_opportunities{};
  std::uint64_t mass_epoch_schedule_ood_fallbacks{};
  std::uint64_t roi_preflight_vetoes{};
  std::uint64_t roi_evaluations{};
  std::uint64_t roi_admissions{};
  std::uint64_t roi_vetoes{};
  std::uint64_t roi_proposed_approximately_deleted_blocks{};
  std::uint64_t roi_predicted_avoided_block_gate_uses{};
  // Shadow-mode decision telemetry. Proposed blocks are counted before ROI
  // and ledger admission. An admission and its publication veto are counted
  // only after the counterfactual receipt commits successfully.
  std::uint64_t shadow_projection_attempts{};
  std::uint64_t shadow_admissions{};
  std::uint64_t shadow_publication_vetoes{};
  std::uint64_t shadow_proposed_approximately_deleted_blocks{};
  std::uint64_t shadow_no_delete_exact_commits{};
  // A shadow admission first selects an approximate prefix, then restores
  // exact-zero-only keep flags before publication. These counters isolate
  // that restoration tax, so shadow timing is a charged
  // controller-plus-restoration proxy rather than a pure decision-only
  // measurement. The kernel count excludes the preceding device memset.
  std::uint64_t shadow_restore_passes{};
  std::uint64_t shadow_restore_device_kernel_launches{};
  std::uint64_t shadow_restore_host_scalar_bytes{};
  double shadow_restore_elapsed_ns{};
  std::uint64_t selection_witness_captures{};
  std::uint64_t selection_witness_device_to_host_bytes{};
  double selection_witness_elapsed_ns{};
  std::uint64_t projection_workspace_retirements{};
  std::uint64_t logical_publication_spare_bytes_retired{};
  std::uint64_t projection_workspace_peak_bytes{};
  double total_pruning_elapsed_ns{};
};

// A transactionally published, packed-block CUDA simulator with
// fidelity-budgeted projection.
//
// The timed ApplyGate path never exports the state vector to host. Candidate
// gates execute from packed device payloads, per-block scaled sum-of-squares
// measurements execute on device, CUB performs a stable device radix sort,
// and compaction plus renormalization execute on device. Only bounded scalar
// summaries cross to the host so AccuracyLedger can prepare and commit an
// immutable receipt.
//
// Logical block IDs remain sorted after every publication. This makes the
// stable mass sort deterministic: equal-mass ties retain increasing logical
// block ID order. Directed-rounding lower/upper mass intervals conservatively
// account for subnormal contributions. NaN, infinity, overflow, or an invalid
// interval disables deliberate deletion while preserving exact-zero
// compaction.
class CudaBudgetedBlockSparseBackend final : public Backend {
 public:
  explicit CudaBudgetedBlockSparseBackend(
      CudaBudgetedBlockSparseConfig config = {});
  ~CudaBudgetedBlockSparseBackend() override;

  CudaBudgetedBlockSparseBackend(
      const CudaBudgetedBlockSparseBackend&) = delete;
  CudaBudgetedBlockSparseBackend& operator=(
      const CudaBudgetedBlockSparseBackend&) = delete;
  CudaBudgetedBlockSparseBackend(
      CudaBudgetedBlockSparseBackend&&) noexcept;
  CudaBudgetedBlockSparseBackend& operator=(
      CudaBudgetedBlockSparseBackend&&) noexcept;

  // Test-only one-shot allocation failure injection. Zero fails the next
  // nonempty device allocation, a positive value fails after that many
  // successful allocations, and -1 disables injection.
  static void SetAllocationFailureCountdownForTesting(
      std::int64_t allocations_before_failure);

  // Test-only classifier fault injection. The next generic exact
  // classification proposes zero for one active candidate. The independent
  // second-pass payload witness must veto the deletion and count the event.
  static void SetStructuralZeroMisclassificationForTesting(bool enabled);

  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] Precision precision() const noexcept override;
  [[nodiscard]] std::uint32_t num_qubits() const noexcept override;

  void Initialize(std::uint32_t num_qubits) override;
  void ImportState(std::span<const std::complex<double>> state) override;
  void ApplyGate(const Gate& gate) override;
  void Finalize() override;

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const override;
  [[nodiscard]] std::vector<std::complex<double>> ExportState() const override;
  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const override;
  [[nodiscard]] const BackendStats& stats() const noexcept override;

  [[nodiscard]] const AccuracyLedger& ledger() const noexcept;
  // Non-null only in kShadowNoDelete mode. Its receipts and cumulative debit
  // form an exact-state counterfactual controller trace; only a shared-prefix
  // opportunity is directly comparable with commit mode. ledger() remains
  // the authority for the actually published exact state.
  [[nodiscard]] const AccuracyLedger* shadow_ledger() const noexcept;
  // Witness vectors are empty unless correctness-only capture was explicitly
  // enabled. In commit mode, every authoritative receipt has one actual
  // witness and the shadow vector is empty. In shadow-no-delete mode, the
  // actual vectors remain empty and every shadow receipt has one shadow
  // witness.
  [[nodiscard]] const std::vector<ApproximationSelectionWitness>&
  approximation_selection_witnesses() const noexcept;
  [[nodiscard]] const std::vector<ApproximationSelectionWitness>&
  approximation_shadow_selection_witnesses() const noexcept;
  [[nodiscard]] bool approximation_selection_witness_enabled()
      const noexcept;
  [[nodiscard]] bool approximation_selection_witnesses_valid()
      const noexcept;
  [[nodiscard]] const CudaBudgetedPruningCounters& pruning_counters()
      const noexcept;
  [[nodiscard]] std::uint64_t active_block_count() const noexcept;
  [[nodiscard]] std::uint64_t logical_block_count() const noexcept;
  [[nodiscard]] std::uint64_t block_size() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
