#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sparseq::orbitscale {

using RankId = std::uint32_t;
using LogicalBlockId = std::uint64_t;
using SemanticGeneration = std::uint64_t;

inline constexpr LogicalBlockId kAnyLogicalBlock =
    static_cast<LogicalBlockId>(~LogicalBlockId{0});

struct StateUuid {
  std::uint64_t high{};
  std::uint64_t low{};

  friend bool operator==(const StateUuid&, const StateUuid&) = default;
};

struct BlockKey {
  StateUuid state_uuid;
  SemanticGeneration semantic_generation{};
  LogicalBlockId logical_block_id{};

  friend bool operator==(const BlockKey&, const BlockKey&) = default;
};

// A complete immutable semantic-support certificate. Construction sorts the
// active IDs and rejects duplicates, an empty certificate digest, and the
// reserved wildcard block ID. Only this object—not a directory/cache miss—
// may certify exact absence.
class SupportSnapshot final {
 public:
  SupportSnapshot(StateUuid state_uuid,
                  SemanticGeneration semantic_generation,
                  std::vector<LogicalBlockId> exact_active_ids,
                  std::string certificate_digest);

  [[nodiscard]] StateUuid state_uuid() const noexcept;
  [[nodiscard]] SemanticGeneration semantic_generation() const noexcept;
  [[nodiscard]] std::span<const LogicalBlockId> exact_active_ids()
      const noexcept;
  [[nodiscard]] std::string_view certificate_digest() const noexcept;
  [[nodiscard]] std::string_view digest() const noexcept;
  [[nodiscard]] bool Contains(LogicalBlockId logical_block_id) const noexcept;

  friend bool operator==(const SupportSnapshot&,
                         const SupportSnapshot&) = default;

 private:
  StateUuid state_uuid_{};
  SemanticGeneration semantic_generation_{};
  std::vector<LogicalBlockId> exact_active_ids_;
  std::string certificate_digest_;
  std::string digest_;
};

struct PayloadDescriptor {
  // Handles and checksums are opaque to the ownership layer. The composing
  // executor owns the referenced payload and its checksum algorithm.
  std::uint64_t handle{};
  std::uint64_t version{};
  std::uint64_t checksum{};

  friend bool operator==(const PayloadDescriptor&,
                         const PayloadDescriptor&) = default;
};

struct OwnershipEntry {
  BlockKey key;
  RankId owner_rank{};
  std::uint64_t owner_epoch{};
  std::uint64_t writer_fencing_token{};
  std::uint64_t routing_epoch{};
  PayloadDescriptor payload;
  bool authoritative{true};

  friend bool operator==(const OwnershipEntry&,
                         const OwnershipEntry&) = default;
};

// One immutable directory image for one semantic generation. There is exactly
// one entry for every support member and no entry for a certified-absent
// block. Entries are canonicalized by logical block ID.
class OwnershipDirectorySnapshot final {
 public:
  OwnershipDirectorySnapshot(StateUuid state_uuid,
                             SemanticGeneration semantic_generation,
                             RankId rank_count,
                             std::vector<OwnershipEntry> entries);

  [[nodiscard]] StateUuid state_uuid() const noexcept;
  [[nodiscard]] SemanticGeneration semantic_generation() const noexcept;
  [[nodiscard]] RankId rank_count() const noexcept;
  [[nodiscard]] std::span<const OwnershipEntry> entries() const noexcept;
  [[nodiscard]] const OwnershipEntry* Find(
      LogicalBlockId logical_block_id) const noexcept;
  [[nodiscard]] std::string_view digest() const noexcept;

  void ValidateAgainst(const SupportSnapshot& support) const;

  friend bool operator==(const OwnershipDirectorySnapshot&,
                         const OwnershipDirectorySnapshot&) = default;

 private:
  StateUuid state_uuid_{};
  SemanticGeneration semantic_generation_{};
  RankId rank_count_{};
  std::vector<OwnershipEntry> entries_;
  std::string digest_;
};

struct ResidentObject {
  OwnershipEntry ownership;

  friend bool operator==(const ResidentObject&,
                         const ResidentObject&) = default;
};

// Immutable metadata-only rank-local object stores. Route buffers and
// migration targets are transaction overlays and are intentionally absent
// from this committed view.
class RankStoreSnapshot final {
 public:
  RankStoreSnapshot(SemanticGeneration semantic_generation,
                    RankId rank_count,
                    std::vector<ResidentObject> authoritative_objects);

  [[nodiscard]] SemanticGeneration semantic_generation() const noexcept;
  [[nodiscard]] RankId rank_count() const noexcept;
  [[nodiscard]] std::span<const ResidentObject> Objects(
      RankId rank) const;
  [[nodiscard]] std::size_t AuthoritativeObjectCount(
      RankId rank) const;
  [[nodiscard]] std::size_t total_authoritative_objects() const noexcept;

  void ValidateAgainst(const OwnershipDirectorySnapshot& directory) const;

  friend bool operator==(const RankStoreSnapshot&,
                         const RankStoreSnapshot&) = default;

 private:
  SemanticGeneration semantic_generation_{};
  std::vector<std::vector<ResidentObject>> objects_by_rank_;
  std::size_t total_authoritative_objects_{};
};

struct InitialBlockPlacement {
  LogicalBlockId logical_block_id{};
  RankId owner_rank{};
  std::uint64_t payload_handle{};
  std::uint64_t payload_checksum{};
};

struct TransactionId {
  std::array<std::uint64_t, 2U> words{};

  [[nodiscard]] std::string ToHex() const;
  friend bool operator==(const TransactionId&,
                         const TransactionId&) = default;
};

[[nodiscard]] TransactionId MakeTransactionId(
    StateUuid state_uuid, SemanticGeneration input_generation,
    std::uint64_t gate_epoch, std::string_view gate_epoch_digest,
    std::uint64_t canonical_orbit_id, std::uint64_t attempt);

struct OrbitPlan {
  std::uint64_t canonical_orbit_id{};
  RankId execution_rank{};
  // Complete logical block orbit, including snapshot-certified absent
  // members. Its size is 2^(external target count), not 2^(all targets).
  std::vector<LogicalBlockId> block_members;
};

struct OwnershipEpochPlan {
  SemanticGeneration input_generation{};
  SemanticGeneration candidate_output_generation{};
  std::uint64_t gate_epoch{};
  std::string gate_epoch_digest;
  std::uint64_t attempt{};
  std::vector<OrbitPlan> orbits;
};

struct OrbitExecutionRequest {
  TransactionId transaction_id;
  SemanticGeneration input_generation{};
  SemanticGeneration candidate_output_generation{};
  std::uint64_t gate_epoch{};
  std::uint64_t canonical_orbit_id{};
  std::uint64_t attempt{};
  RankId execution_rank{};
  std::vector<LogicalBlockId> block_members;
  std::vector<OwnershipEntry> present_inputs;
  std::vector<LogicalBlockId> certified_absent_inputs;
};

struct OutputBlockDecision {
  LogicalBlockId logical_block_id{};
  bool present{};
  // Required for an absent output. This is an assertion supplied by the
  // independent exact payload witness; the protocol never infers it.
  bool exact_zero_witnessed{};
  RankId desired_owner{};
  std::uint64_t payload_handle{};
  std::uint64_t payload_checksum{};
};

struct OrbitExecutionResult {
  bool success{true};
  std::vector<OutputBlockDecision> outputs;
  std::string diagnostic;
};

using OrbitExecutor =
    std::function<OrbitExecutionResult(const OrbitExecutionRequest&)>;

enum class ProtocolMessageKind : std::uint8_t {
  kRoute,
  kExecute,
  kAcknowledge,
};

enum class FaultKind : std::uint8_t {
  kDelay,
  kDuplicate,
  kReorder,
  kDrop,
  kStaleGeneration,
  kStalePayloadVersion,
  kChecksumCorruption,
  kMigrateDuringTransaction,
};

struct FaultRule {
  FaultKind fault{FaultKind::kDelay};
  ProtocolMessageKind target{ProtocolMessageKind::kRoute};
  // One-based occurrence among messages of target kind.
  std::uint64_t occurrence{1U};
  // Wildcard by default. Migration requires either a present block ID or the
  // wildcard, in which case the lowest present member of the target message
  // is chosen deterministically.
  LogicalBlockId logical_block_id{kAnyLogicalBlock};
  // Used only for migration. If absent or equal to the current owner, the next
  // rank modulo rank_count is selected.
  std::optional<RankId> migration_destination;
};

struct FaultScript {
  // Included in evidence and deterministic identity; rules themselves are
  // explicit and do not depend on host scheduling or random_device.
  std::uint64_t seed{};
  std::vector<FaultRule> rules;
};

enum class TransactionPhase : std::uint8_t {
  kPrepared,
  kRouted,
  kExecuted,
  kAcknowledged,
};

struct TransactionSnapshot {
  TransactionId transaction_id;
  std::uint64_t canonical_orbit_id{};
  TransactionPhase phase{TransactionPhase::kPrepared};
  std::uint64_t route_receipts{};
  std::uint64_t required_route_receipts{};
  std::uint64_t kernel_invocations{};
  bool output_prepared{};
};

struct ProtocolStats {
  std::uint64_t attempted_deliveries{};
  std::uint64_t accepted_deliveries{};
  std::uint64_t duplicate_deliveries{};
  std::uint64_t delayed_deliveries{};
  std::uint64_t reordered_deliveries{};
  std::uint64_t dropped_deliveries{};
  std::uint64_t fault_scripts_driven{};
  std::uint64_t fault_rules_applied{};
  std::uint64_t last_fault_script_seed{};

  std::uint64_t route_requests_accepted{};
  std::uint64_t execute_requests_accepted{};
  std::uint64_t acknowledgements_accepted{};
  std::uint64_t prepared_executions{};
  std::uint64_t committed_executions{};
  std::uint64_t kernel_invocations{};
  std::uint64_t duplicate_kernel_invocations{};

  std::uint64_t stale_generation_rejections{};
  std::uint64_t stale_owner_epoch_rejections{};
  std::uint64_t stale_fencing_token_rejections{};
  std::uint64_t stale_payload_version_rejections{};
  std::uint64_t checksum_rejections{};
  std::uint64_t block_id_rejections{};
  std::uint64_t phase_rejections{};
  std::uint64_t stale_transaction_rejections{};
  std::uint64_t executor_failures{};
  std::uint64_t unwitnessed_zero_rejections{};
  std::uint64_t commit_not_ready_rejections{};

  std::uint64_t epochs_prepared{};
  std::uint64_t epochs_committed{};
  std::uint64_t epochs_aborted{};
  std::uint64_t retry_attempts{};
  std::uint64_t migrations_committed{};

  // Semantic violation counters. Correct operation keeps all of these zero,
  // including under injected message faults.
  std::uint64_t accepted_stale_messages{};
  std::uint64_t double_execution_violations{};
  std::uint64_t lost_updates{};
  std::uint64_t authoritative_owner_conflicts{};
  std::uint64_t partial_epoch_publications{};
  std::uint64_t missing_committed_orbits{};
  std::uint64_t false_zero_violations{};
};

enum class DriveStatus : std::uint8_t {
  kReadyToCommit,
  kWaitingForMessages,
  kExecutorRejected,
  kNoPreparedEpoch,
};

struct PrepareResult {
  bool prepared{};
  std::vector<TransactionId> transaction_ids;
  std::string diagnostic;
};

struct DriveResult {
  DriveStatus status{DriveStatus::kNoPreparedEpoch};
  std::size_t delayed_packets{};
  std::string diagnostic;
};

// Deterministic, single-process protocol emulator. It is intentionally not
// thread-safe: deterministic tests drive one totally ordered logical network.
// Each returned snapshot is a value and remains immutable if the runtime later
// commits or migrates.
class CertifiedOwnershipRuntime final {
 public:
  CertifiedOwnershipRuntime(
      RankId rank_count, SupportSnapshot initial_support,
      std::vector<InitialBlockPlacement> initial_placements);
  ~CertifiedOwnershipRuntime();

  CertifiedOwnershipRuntime(const CertifiedOwnershipRuntime&) = delete;
  CertifiedOwnershipRuntime& operator=(const CertifiedOwnershipRuntime&) =
      delete;
  CertifiedOwnershipRuntime(CertifiedOwnershipRuntime&&) noexcept;
  CertifiedOwnershipRuntime& operator=(
      CertifiedOwnershipRuntime&&) noexcept;

  [[nodiscard]] RankId rank_count() const noexcept;
  [[nodiscard]] SemanticGeneration committed_generation() const noexcept;
  [[nodiscard]] SupportSnapshot committed_support() const;
  [[nodiscard]] OwnershipDirectorySnapshot committed_directory() const;
  [[nodiscard]] RankStoreSnapshot committed_rank_stores() const;
  [[nodiscard]] ProtocolStats stats() const noexcept;
  [[nodiscard]] std::vector<TransactionSnapshot> pending_transactions()
      const;
  [[nodiscard]] std::size_t delayed_packet_count() const noexcept;
  [[nodiscard]] bool has_prepared_epoch() const noexcept;

  [[nodiscard]] PrepareResult PrepareEpoch(
      const OwnershipEpochPlan& plan);
  [[nodiscard]] DriveResult DrivePreparedEpoch(
      const FaultScript& faults, const OrbitExecutor& executor);
  [[nodiscard]] DriveResult ReleaseDelayedPackets(
      const OrbitExecutor& executor);
  [[nodiscard]] bool CommitPreparedEpoch();
  void AbortPreparedEpoch() noexcept;
  void DiscardDelayedPackets() noexcept;

  // Atomic metadata-only migration of a committed present block. The semantic
  // generation and payload version do not change; owner epoch, fencing token,
  // and routing epoch increase. A pending epoch remains based on its frozen
  // directory and will reject the resulting stale messages/commit.
  [[nodiscard]] bool MigrateCommittedOwner(
      LogicalBlockId logical_block_id, RankId destination_rank);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::string_view ToString(
    ProtocolMessageKind kind) noexcept;
[[nodiscard]] std::string_view ToString(FaultKind kind) noexcept;
[[nodiscard]] std::string_view ToString(DriveStatus status) noexcept;

}  // namespace sparseq::orbitscale
