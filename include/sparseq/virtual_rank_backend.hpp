#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sparseq/backend.hpp"

namespace sparseq::orbitscale {

enum class VirtualFaultKind : std::uint8_t {
  kNone = 0,
  kDelayRoute,
  kDelayAcknowledgement,
  kDuplicateRoute,
  kDuplicateExecution,
  kDuplicateAcknowledgement,
  kReorderExecuteBeforePrepare,
  kDropRoute,
  kDropAcknowledgement,
  kStaleGeneration,
  kStaleOwnerEpoch,
  kStaleFencingToken,
  kWrongPayloadVersion,
  kChecksumCorruption,
  kWrongBlockId,
  kTargetAllocationFailure,
  kMigrationTransferFailure,
  kMigrationDuringTransaction,
  kIncompleteDirectory,
  kSupportDirectoryDigestMismatch,
  kPartialEpochPrepare,
  kFalseZeroProposal,
};

[[nodiscard]] std::string_view ToString(VirtualFaultKind kind) noexcept;

struct VirtualFault {
  VirtualFaultKind kind{VirtualFaultKind::kNone};
  // Zero-based logical gate index. The fault is consumed only by this gate.
  std::uint64_t gate_index{};
  // Zero means the first matching orbit/message in deterministic order.
  std::uint64_t matching_occurrence{};
};

struct VirtualRankBackendConfig {
  BackendConfig backend;
  std::uint32_t virtual_ranks{2U};
  std::uint32_t maximum_attempts{3U};
  std::uint64_t state_uuid_high{0x4f72626974536361ULL};
  std::uint64_t state_uuid_low{0x6c652d7631000001ULL};
  std::vector<VirtualFault> fault_script;
};

enum class GateAttemptOutcome : std::uint8_t {
  kCommitted = 0,
  kRetryableAbort,
};

struct VirtualOwnershipEntry {
  std::uint64_t logical_block_id{};
  std::uint32_t owner_rank{};
  std::uint64_t semantic_generation{};
  std::uint64_t owner_epoch{};
  std::uint64_t writer_fencing_token{};
  std::uint64_t payload_version{};
  std::uint64_t payload_checksum{};
};

struct VirtualRankStoreEntry {
  std::uint32_t rank{};
  VirtualOwnershipEntry ownership;
  bool authoritative{};
  bool resident{};
};

struct VirtualOrbitTrace {
  std::uint64_t canonical_orbit_id{};
  std::uint64_t transaction_id{};
  std::uint32_t canonical_owner_rank{};
  std::vector<std::uint64_t> block_member_ids;
  std::uint64_t block_members{};
  std::uint64_t present_input_members{};
  std::uint64_t routed_input_members{};
  std::uint64_t routed_input_bytes{};
  std::uint64_t attempted_deliveries{};
  std::uint64_t accepted_deliveries{};
  std::uint64_t kernel_invocations{};
  std::uint64_t prepared_results{};
  std::uint64_t committed_executions{};
  std::uint64_t rejected_messages{};
  std::uint64_t local_kernel_time_ns{};
};

struct VirtualEpochTrace {
  std::uint64_t gate_index{};
  std::string gate_name;
  std::string gate_semantic_digest;
  GateSemanticClass semantic_class{
      GateSemanticClass::kGenericFallback};
  // Logical-block bits touched by gate targets above block_bits. This is
  // derived from the gate alone, before execution, and therefore remains
  // independent of realized input/output support.
  std::uint64_t external_target_mask{};
  std::uint64_t input_generation{};
  std::uint64_t output_generation{};
  std::uint64_t attempts{};
  std::uint64_t aborted_attempts{};
  std::uint64_t input_active_blocks{};
  std::uint64_t output_active_blocks{};
  std::uint64_t routed_state_bytes{};
  std::uint64_t message_count{};
  std::uint64_t migration_count{};
  std::uint64_t migration_bytes{};
  std::uint64_t structural_zero_proposals{};
  std::uint64_t false_zero_vetoes{};
  std::uint64_t fault_detections{};
  std::vector<std::uint64_t> input_support;
  std::vector<std::uint64_t> output_support;
  std::vector<VirtualFaultKind> injected_faults;
  std::vector<VirtualOrbitTrace> orbits;
};

struct VirtualProtocolCounters {
  // Positive detection counters.
  std::uint64_t delayed_messages{};
  std::uint64_t deduplicated_routes{};
  std::uint64_t deduplicated_execution_requests{};
  std::uint64_t deduplicated_acknowledgements{};
  std::uint64_t rejected_phase_messages{};
  std::uint64_t rejected_stale_messages{};
  std::uint64_t rejected_wrong_version_messages{};
  std::uint64_t rejected_checksum_messages{};
  std::uint64_t rejected_wrong_block_messages{};
  std::uint64_t rejected_incomplete_directory_lookups{};
  std::uint64_t rejected_support_directory_mismatches{};
  std::uint64_t retryable_aborts{};
  std::uint64_t false_zero_vetoes{};
  std::uint64_t migration_retries{};

  // Semantic violation counters. Every successful Phase-2 cell requires zero.
  std::uint64_t false_zero_violations{};
  std::uint64_t duplicate_kernel_invocations{};
  std::uint64_t double_execution_violations{};
  std::uint64_t accepted_stale_messages{};
  std::uint64_t accepted_wrong_version_messages{};
  std::uint64_t lost_updates{};
  std::uint64_t authoritative_owner_conflicts{};
  std::uint64_t present_without_owner{};
  std::uint64_t unfenced_stale_writes{};
  std::uint64_t partial_epoch_publications{};
  std::uint64_t support_directory_digest_mismatches{};
  std::uint64_t absent_payload_objects{};
  std::uint64_t absent_directory_entries{};
};

class VirtualRankBackend final : public Backend {
 public:
  struct Impl;

  explicit VirtualRankBackend(VirtualRankBackendConfig config = {});
  ~VirtualRankBackend() override;

  VirtualRankBackend(const VirtualRankBackend&) = delete;
  VirtualRankBackend& operator=(const VirtualRankBackend&) = delete;
  VirtualRankBackend(VirtualRankBackend&&) noexcept;
  VirtualRankBackend& operator=(VirtualRankBackend&&) noexcept;

  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] Precision precision() const noexcept override;
  [[nodiscard]] std::uint32_t num_qubits() const noexcept override;

  void Initialize(std::uint32_t num_qubits) override;
  void ImportState(std::span<const std::complex<double>> state) override;
  void ApplyGate(const Gate& gate) override;

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const override;
  [[nodiscard]] std::vector<std::complex<double>> ExportState() const override;
  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const override;
  [[nodiscard]] const BackendStats& stats() const noexcept override;

  // Executes one isolated attempt. A retryable abort leaves the committed
  // generation, support, directory, stores, and BackendStats unchanged.
  [[nodiscard]] GateAttemptOutcome TryApplyGate(const Gate& gate);

  [[nodiscard]] std::uint64_t committed_generation() const noexcept;
  [[nodiscard]] std::vector<std::uint64_t> support_snapshot() const;
  [[nodiscard]] std::vector<VirtualOwnershipEntry> directory_snapshot() const;
  [[nodiscard]] std::vector<VirtualRankStoreEntry> rank_store_snapshot() const;
  [[nodiscard]] std::string committed_semantic_digest() const;
  [[nodiscard]] bool ValidateCommittedView() const noexcept;

  [[nodiscard]] const VirtualProtocolCounters& protocol_counters()
      const noexcept;
  [[nodiscard]] const std::vector<VirtualEpochTrace>& epoch_traces()
      const noexcept;

 private:
  VirtualRankBackendConfig config_;
  std::uint32_t num_qubits_{0U};
  std::uint32_t effective_block_bits_{0U};
  std::uint64_t block_size_{1U};
  bool initialized_{false};
  BackendStats stats_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq::orbitscale
