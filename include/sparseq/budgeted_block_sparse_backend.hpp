#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "sparseq/accuracy.hpp"
#include "sparseq/approximation_policy.hpp"
#include "sparseq/backend.hpp"
#include "sparseq/block_sparse_backend.hpp"

namespace sparseq {

// Selects the correctness policy used by the export-based CPU approximation
// oracle. This wrapper is deliberately not a performance backend: it exports
// the exact state and reconstructs a complete BlockSparseBackend before every
// admitted projection.
enum class BudgetedBlockPolicyKind {
  kRetainedMass,
  kBlockL2Threshold,
};

struct BudgetedBlockSparseConfig {
  BackendConfig backend{};
  AccuracyContractId accuracy_contract{AccuracyContractId::kExact};
  BudgetedBlockPolicyKind policy_kind{
      BudgetedBlockPolicyKind::kRetainedMass};
  RetainedMassPolicy retained_mass{0.0};
  BlockL2ThresholdPolicy block_l2_threshold{0.0L};
  // A value of one considers a projection after every gate. Gates between
  // projection points are exact and still advance the semantic generation.
  std::size_t approximation_interval{1U};
  // Must bind the complete approximation-policy configuration. Approximate
  // contracts reject an all-zero digest so receipts cannot be unbound.
  PolicyDigest policy_digest{};
};

struct BudgetedApproximationCounters {
  std::uint64_t policy_attempts{};
  std::uint64_t approximation_commits{};
  std::uint64_t exact_commits{};
  std::uint64_t interval_exact_commits{};
  std::uint64_t exact_contract_commits{};
  std::uint64_t no_prune_exact_commits{};
  std::uint64_t exact_contract_fallbacks{};
  std::uint64_t policy_fallbacks{};
  std::uint64_t budget_fallbacks{};
  std::uint64_t nonfinite_fallbacks{};
  std::uint64_t arithmetic_overflow_fallbacks{};
  std::uint64_t zero_norm_fallbacks{};
  std::uint64_t approximately_deleted_blocks{};
  std::uint64_t candidate_rebuilds{};
  std::uint64_t poisoned_failures{};
};

// Correctness-first host oracle for fidelity-budgeted block deletion.
//
// ApplyGate first publishes the exact unitary result in BlockSparseBackend.
// At a configured projection point it then:
//   1. exports and measures the actual block payload;
//   2. prepares an immutable AccuracyLedger receipt;
//   3. constructs and validates a complete renormalized candidate backend;
//   4. commits the receipt and performs a noexcept backend move.
//
// An exception after step 1 may leave an exact gate published without a
// matching semantic-generation commit. The wrapper therefore enters a
// fail-closed poisoned state. Initialize is the only recovery operation.
class BudgetedBlockSparseBackend final : public Backend {
 public:
  explicit BudgetedBlockSparseBackend(
      BudgetedBlockSparseConfig config = {});

  BudgetedBlockSparseBackend(const BudgetedBlockSparseBackend&) = delete;
  BudgetedBlockSparseBackend& operator=(
      const BudgetedBlockSparseBackend&) = delete;
  BudgetedBlockSparseBackend(BudgetedBlockSparseBackend&&) noexcept = default;
  BudgetedBlockSparseBackend& operator=(
      BudgetedBlockSparseBackend&&) noexcept = default;

  // Test-only failure injection at the first post-exact publication boundary.
  // This verifies that partial wrapper transactions become observably
  // poisoned. The setting is process-global and one-shot.
  static void SetPostExactFailureForTesting(bool enabled) noexcept;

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
  [[nodiscard]] const std::optional<ApproximationTransactionPlan>& last_plan()
      const noexcept;
  [[nodiscard]] const BudgetedApproximationCounters&
  approximation_counters() const noexcept;
  [[nodiscard]] bool poisoned() const noexcept;
  [[nodiscard]] std::uint64_t active_block_count() const noexcept;
  [[nodiscard]] std::uint64_t logical_block_count() const noexcept;
  [[nodiscard]] std::uint64_t block_size() const noexcept;

 private:
  struct PackedBlockPayload {
    std::vector<std::uint64_t> logical_block_ids;
    std::vector<std::complex<double>> amplitudes;
  };

  void RequireUsable(std::string_view operation) const;
  [[nodiscard]] PackedBlockPayload PackActiveBlocks(
      std::span<const std::complex<double>> state) const;
  [[nodiscard]] ApproximationTransactionPlan PlanProjection(
      const PackedBlockPayload& payload, std::uint64_t gate_index,
      std::uint64_t operation_index);
  [[nodiscard]] std::vector<std::complex<double>> BuildProjectedState(
      std::span<const std::complex<double>> exact_state,
      const ApproximationTransactionPlan& plan) const;
  void PublishGateStats(GateTrace trace, double elapsed_ns,
                        std::uint64_t current_peak_bytes,
                        bool representation_conversion) noexcept;
  void AccountPlan(const ApproximationTransactionPlan& plan) noexcept;
  void MarkPoisoned() noexcept;

  BudgetedBlockSparseConfig config_;
  BlockSparseBackend backend_;
  AccuracyLedger ledger_;
  BackendStats stats_;
  BudgetedApproximationCounters approximation_counters_;
  std::optional<ApproximationTransactionPlan> last_plan_;
  std::uint64_t next_receipt_id_{1U};
  std::uint64_t next_operation_index_{};
  bool initialized_{false};
  bool poisoned_{false};
};

}  // namespace sparseq
