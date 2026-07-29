#include "sparseq/certified_ownership.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace os = sparseq::orbitscale;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " + error.what() + ")");
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

constexpr os::StateUuid kState{0x0123456789abcdefULL,
                               0xfedcba9876543210ULL};

os::CertifiedOwnershipRuntime MakeRuntime(os::RankId rank_count) {
  os::SupportSnapshot support(kState, 0U, {1U, 0U},
                              "fixture-support-v1");
  std::vector<os::InitialBlockPlacement> placements{
      {1U, 1U, 101U, 1001U},
      {0U, 0U, 100U, 1000U},
  };
  return {rank_count, std::move(support), std::move(placements)};
}

os::OwnershipEpochPlan MakePlan(os::RankId rank_count,
                                std::uint64_t attempt = 0U) {
  os::OwnershipEpochPlan plan;
  plan.input_generation = 0U;
  plan.candidate_output_generation = 1U;
  plan.gate_epoch = 17U;
  plan.gate_epoch_digest = "gate-epoch-fixture-v1";
  plan.attempt = attempt;
  // This is a four-member block orbit (two external targets), independent of
  // the four-element amplitude tile used by a two-target gate.
  plan.orbits.push_back(
      {7U, static_cast<os::RankId>(rank_count - 1U), {3U, 1U, 2U, 0U}});
  return plan;
}

os::OrbitExecutionResult SuccessfulResult(
    const os::OrbitExecutionRequest& request) {
  return {
      true,
      {
          {2U, true, false, request.execution_rank,
           202U + request.attempt, 2002U + request.attempt},
          {0U, true, false, request.execution_rank,
           200U + request.attempt, 2000U + request.attempt},
          {3U, false, true, 0U, 0U, 0U},
          {1U, false, true, 0U, 0U, 0U},
      },
      {},
  };
}

void CheckSafetyCounters(const os::ProtocolStats& stats,
                         const std::string& context) {
  Check(stats.accepted_stale_messages == 0U,
        context + ": no stale message is accepted");
  Check(stats.double_execution_violations == 0U &&
            stats.duplicate_kernel_invocations == 0U,
        context + ": no transaction invokes its kernel twice");
  Check(stats.lost_updates == 0U,
        context + ": no committed update is lost");
  Check(stats.authoritative_owner_conflicts == 0U,
        context + ": no committed owner conflict");
  Check(stats.partial_epoch_publications == 0U,
        context + ": no partial epoch publication");
  Check(stats.missing_committed_orbits == 0U,
        context + ": no committed epoch omits an orbit");
  Check(stats.false_zero_violations == 0U,
        context + ": protocol never publishes an unwitnessed zero");
}

void CheckCommittedCoherence(
    const os::CertifiedOwnershipRuntime& runtime,
    os::RankId expected_owner, std::uint64_t expected_block_zero_version,
    const std::string& context) {
  const os::SupportSnapshot support = runtime.committed_support();
  const os::OwnershipDirectorySnapshot directory =
      runtime.committed_directory();
  const os::RankStoreSnapshot stores = runtime.committed_rank_stores();
  directory.ValidateAgainst(support);
  stores.ValidateAgainst(directory);

  Check(runtime.committed_generation() == 1U &&
            support.semantic_generation() == 1U &&
            directory.semantic_generation() == 1U &&
            stores.semantic_generation() == 1U,
        context + ": support, directory, and stores publish one generation");
  Check(support.exact_active_ids().size() == 2U &&
            support.Contains(0U) && support.Contains(2U) &&
            !support.Contains(1U) && !support.Contains(3U),
        context + ": witnessed support is exact");
  Check(directory.entries().size() == 2U &&
            stores.total_authoritative_objects() == 2U,
        context + ": every present block has one resident owner");

  const os::OwnershipEntry* block_zero = directory.Find(0U);
  const os::OwnershipEntry* block_two = directory.Find(2U);
  Check(block_zero != nullptr && block_two != nullptr,
        context + ": both present blocks have directory entries");
  if (block_zero != nullptr && block_two != nullptr) {
    Check(block_zero->owner_rank == expected_owner &&
              block_two->owner_rank == expected_owner,
          context + ": requested output placement is installed");
    Check(block_zero->payload.version == expected_block_zero_version &&
              block_two->payload.version == 1U,
          context + ": payload versions increase without ABA");
    Check(block_zero->key.semantic_generation == 1U &&
              block_two->key.semantic_generation == 1U,
          context + ": entries are keyed by candidate generation");
    Check(block_zero->authoritative && block_two->authoritative,
          context + ": committed store has write authority");
  }

  std::size_t counted_objects = 0U;
  for (os::RankId rank = 0U; rank < runtime.rank_count(); ++rank) {
    counted_objects += stores.AuthoritativeObjectCount(rank);
  }
  Check(counted_objects == stores.total_authoritative_objects(),
        context + ": rank-local counts equal the global directory");
  CheckSafetyCounters(runtime.stats(), context);
}

void TestImmutableViewsAndIds() {
  os::SupportSnapshot support(kState, 9U, {7U, 2U, 5U},
                              "certificate-A");
  Check(support.exact_active_ids()[0U] == 2U &&
            support.exact_active_ids()[1U] == 5U &&
            support.exact_active_ids()[2U] == 7U,
        "support snapshot canonicalizes active IDs");
  Check(support.Contains(5U) && !support.Contains(6U),
        "support membership distinguishes absence from lookup failure");

  const os::TransactionId first = os::MakeTransactionId(
      kState, 9U, 13U, "epoch-A", 27U, 0U);
  const os::TransactionId repeat = os::MakeTransactionId(
      kState, 9U, 13U, "epoch-A", 27U, 0U);
  const os::TransactionId retry = os::MakeTransactionId(
      kState, 9U, 13U, "epoch-A", 27U, 1U);
  Check(first == repeat && first != retry,
        "transaction IDs are deterministic and bind retry attempt");
  Check(first.ToHex().size() == std::string_view{"tx-v1-"}.size() + 32U,
        "transaction ID has a stable 128-bit evidence encoding");

  CheckThrows<std::invalid_argument>(
      [] {
        static_cast<void>(
            os::SupportSnapshot(kState, 0U, {1U, 1U}, "duplicate"));
      },
      "support snapshot rejects duplicate IDs");
  CheckThrows<std::invalid_argument>(
      [] {
        static_cast<void>(os::SupportSnapshot(
            kState, 0U, {os::kAnyLogicalBlock}, "wildcard"));
      },
      "support snapshot rejects its reserved wildcard");
  CheckThrows<std::invalid_argument>(
      [] {
        static_cast<void>(
            os::SupportSnapshot(kState, 0U, {}, ""));
      },
      "support snapshot requires a semantic certificate");
  CheckThrows<std::invalid_argument>(
      [] {
        os::SupportSnapshot initial(kState, 0U, {}, "empty");
        os::CertifiedOwnershipRuntime invalid(3U, std::move(initial), {});
        static_cast<void>(invalid);
      },
      "virtual worlds fail closed outside 2/4/8 ranks");
}

void TestNoFaultCommit(os::RankId rank_count) {
  os::CertifiedOwnershipRuntime runtime = MakeRuntime(rank_count);
  const os::SupportSnapshot frozen_support = runtime.committed_support();
  const os::OwnershipDirectorySnapshot frozen_directory =
      runtime.committed_directory();
  const os::RankStoreSnapshot frozen_stores =
      runtime.committed_rank_stores();
  const os::OwnershipEntry* initial_zero = frozen_directory.Find(0U);
  Check(initial_zero != nullptr && initial_zero->payload.version == 1U &&
            initial_zero->owner_epoch == 1U &&
            initial_zero->writer_fencing_token == 1U,
        "bootstrap versions start at one");

  const os::OwnershipEpochPlan plan = MakePlan(rank_count);
  const os::PrepareResult prepared = runtime.PrepareEpoch(plan);
  Check(prepared.prepared && prepared.transaction_ids.size() == 1U &&
            runtime.has_prepared_epoch(),
        "epoch prepare creates one deterministic complete-orbit transaction");
  Check(frozen_support == runtime.committed_support() &&
            frozen_directory == runtime.committed_directory() &&
            frozen_stores == runtime.committed_rank_stores(),
        "prepare leaves the complete committed view immutable");

  std::uint64_t callback_count = 0U;
  const os::DriveResult driven = runtime.DrivePreparedEpoch(
      {}, [&callback_count](const os::OrbitExecutionRequest& request) {
        ++callback_count;
        Check(request.block_members ==
                  std::vector<os::LogicalBlockId>({0U, 1U, 2U, 3U}),
              "executor receives the complete canonical block orbit");
        Check(request.present_inputs.size() == 2U &&
                  request.certified_absent_inputs ==
                      std::vector<os::LogicalBlockId>({2U, 3U}),
              "executor distinguishes present operands from certified zeros");
        return SuccessfulResult(request);
      });
  Check(driven.status == os::DriveStatus::kReadyToCommit &&
            callback_count == 1U,
        "no-fault drive prepares one execution exactly once");
  Check(runtime.committed_generation() == 0U,
        "prepared outputs are invisible before the commit point");
  Check(runtime.CommitPreparedEpoch(),
        "fully acknowledged epoch commits");
  Check(!runtime.has_prepared_epoch(),
        "commit retires the transaction overlay");

  const os::RankId expected_owner =
      static_cast<os::RankId>(rank_count - 1U);
  CheckCommittedCoherence(runtime, expected_owner, 2U,
                          "no-fault rank " + std::to_string(rank_count));
  const os::ProtocolStats stats = runtime.stats();
  Check(stats.kernel_invocations == 1U &&
            stats.prepared_executions == 1U &&
            stats.committed_executions == 1U &&
            stats.epochs_prepared == 1U &&
            stats.epochs_committed == 1U,
        "trace separates kernel, prepare, and committed execution counts");
}

void TestDirectMigration() {
  os::CertifiedOwnershipRuntime runtime = MakeRuntime(4U);
  const os::OwnershipDirectorySnapshot before =
      runtime.committed_directory();
  const os::OwnershipEntry* old_entry = before.Find(0U);
  Check(old_entry != nullptr, "migration fixture has block zero");
  if (old_entry == nullptr) {
    return;
  }

  Check(runtime.MigrateCommittedOwner(0U, 3U),
        "committed owner migration succeeds");
  const os::OwnershipDirectorySnapshot after =
      runtime.committed_directory();
  const os::OwnershipEntry* new_entry = after.Find(0U);
  Check(new_entry != nullptr && new_entry->owner_rank == 3U &&
            new_entry->owner_epoch == old_entry->owner_epoch + 1U &&
            new_entry->writer_fencing_token ==
                old_entry->writer_fencing_token + 1U &&
            new_entry->routing_epoch == old_entry->routing_epoch + 1U &&
            new_entry->payload.version == old_entry->payload.version,
        "migration fences the old writer without rewriting payload");
  Check(runtime.committed_generation() == 0U,
        "metadata-only migration does not advance semantic generation");
  runtime.committed_rank_stores().ValidateAgainst(after);
  Check(runtime.MigrateCommittedOwner(0U, 0U),
        "owner may return to a prior rank under a fresh fence");
  const os::OwnershipDirectorySnapshot returned_directory =
      runtime.committed_directory();
  const os::OwnershipEntry* returned =
      returned_directory.Find(0U);
  Check(returned != nullptr && returned->owner_rank == 0U &&
            returned->owner_epoch == new_entry->owner_epoch + 1U &&
            returned->writer_fencing_token ==
                new_entry->writer_fencing_token + 1U,
        "owner ABA never reuses an epoch or fencing token");
  Check(!runtime.MigrateCommittedOwner(0U, 0U) &&
            !runtime.MigrateCommittedOwner(99U, 1U) &&
            !runtime.MigrateCommittedOwner(0U, 4U),
        "invalid or no-op migrations fail without mutation");
  CheckSafetyCounters(runtime.stats(), "direct migration");
}

void CheckFaultEvidence(const os::ProtocolStats& stats,
                        os::FaultKind fault,
                        const std::string& context) {
  switch (fault) {
    case os::FaultKind::kDelay:
      Check(stats.delayed_deliveries >= 1U,
            context + ": delayed packet is counted");
      Check(stats.stale_generation_rejections >= 1U,
            context + ": delayed old-attempt packet is fenced post-commit");
      break;
    case os::FaultKind::kDuplicate:
      Check(stats.duplicate_deliveries >= 1U,
            context + ": duplicate packet is idempotently recognized");
      break;
    case os::FaultKind::kReorder:
      Check(stats.reordered_deliveries >= 1U &&
                stats.phase_rejections >= 1U,
            context + ": illegal message reordering is phase-rejected");
      break;
    case os::FaultKind::kDrop:
      Check(stats.dropped_deliveries >= 1U,
            context + ": dropped packet is observable");
      break;
    case os::FaultKind::kStaleGeneration:
      Check(stats.stale_generation_rejections >= 1U,
            context + ": stale generation is rejected");
      break;
    case os::FaultKind::kStalePayloadVersion:
      Check(stats.stale_payload_version_rejections >= 1U,
            context + ": stale payload version is rejected");
      break;
    case os::FaultKind::kChecksumCorruption:
      Check(stats.checksum_rejections >= 1U,
            context + ": checksum corruption is rejected");
      break;
    case os::FaultKind::kMigrateDuringTransaction:
      Check(stats.migrations_committed >= 1U &&
                stats.stale_owner_epoch_rejections >= 1U,
            context + ": concurrent migration fences the frozen route");
      break;
  }
}

void TestEveryMessageKindIsIdempotent() {
  constexpr std::array<os::ProtocolMessageKind, 3U> message_kinds{
      os::ProtocolMessageKind::kRoute,
      os::ProtocolMessageKind::kExecute,
      os::ProtocolMessageKind::kAcknowledge,
  };
  for (const os::ProtocolMessageKind kind : message_kinds) {
    os::CertifiedOwnershipRuntime runtime = MakeRuntime(2U);
    Check(runtime.PrepareEpoch(MakePlan(2U)).prepared,
          "idempotency fixture prepares");
    os::FaultRule duplicate;
    duplicate.fault = os::FaultKind::kDuplicate;
    duplicate.target = kind;
    duplicate.logical_block_id = 0U;
    std::uint64_t callback_count = 0U;
    const os::DriveResult driven = runtime.DrivePreparedEpoch(
        {91U + static_cast<std::uint64_t>(kind), {duplicate}},
        [&callback_count](const os::OrbitExecutionRequest& request) {
          ++callback_count;
          return SuccessfulResult(request);
        });
    Check(driven.status == os::DriveStatus::kReadyToCommit &&
              runtime.CommitPreparedEpoch() &&
              callback_count == 1U,
          std::string("duplicate ") +
              std::string(os::ToString(kind)) +
              " is replayed without a second kernel");
    const os::ProtocolStats stats = runtime.stats();
    Check(stats.duplicate_deliveries == 1U &&
              stats.kernel_invocations == 1U &&
              stats.duplicate_kernel_invocations == 0U,
          std::string("idempotency ledger covers ") +
              std::string(os::ToString(kind)));
    CheckSafetyCounters(
        stats, std::string("duplicate ") +
                   std::string(os::ToString(kind)));
  }
}

void TestFaultAndRetry(os::RankId rank_count, os::FaultKind fault) {
  os::CertifiedOwnershipRuntime runtime = MakeRuntime(rank_count);
  os::OwnershipEpochPlan plan = MakePlan(rank_count);
  const os::PrepareResult initial_prepare = runtime.PrepareEpoch(plan);
  Check(initial_prepare.prepared,
        "fault fixture prepares its first attempt");

  std::uint64_t callback_count = 0U;
  const os::OrbitExecutor executor =
      [&callback_count](const os::OrbitExecutionRequest& request) {
        ++callback_count;
        return SuccessfulResult(request);
      };
  os::FaultRule rule;
  rule.fault = fault;
  rule.target = fault == os::FaultKind::kDelay
                    ? os::ProtocolMessageKind::kAcknowledge
                    : os::ProtocolMessageKind::kExecute;
  rule.occurrence = 1U;
  rule.logical_block_id = 0U;
  if (fault == os::FaultKind::kMigrateDuringTransaction) {
    rule.migration_destination = static_cast<os::RankId>(
        rank_count == 2U ? 1U : 2U);
  }
  const os::FaultScript script{
      0x5eed0000ULL + rank_count +
          static_cast<std::uint64_t>(fault),
      {rule},
  };
  const os::DriveResult first_drive =
      runtime.DrivePreparedEpoch(script, executor);

  if (fault == os::FaultKind::kDuplicate) {
    Check(first_drive.status == os::DriveStatus::kReadyToCommit &&
              callback_count == 1U,
          "duplicate execute returns its stored result without reinvocation");
    Check(runtime.CommitPreparedEpoch(),
          "duplicate delivery does not prevent a valid commit");
    CheckCommittedCoherence(
        runtime, static_cast<os::RankId>(rank_count - 1U), 2U,
        "duplicate rank " + std::to_string(rank_count));
    CheckFaultEvidence(runtime.stats(), fault,
                       "duplicate rank " + std::to_string(rank_count));
    return;
  }

  Check(first_drive.status == os::DriveStatus::kWaitingForMessages,
        "faulted attempt cannot become commit-ready");
  Check(runtime.committed_generation() == 0U &&
            !runtime.CommitPreparedEpoch(),
        "faulted attempt cannot partially publish a generation");
  runtime.AbortPreparedEpoch();
  Check(!runtime.has_prepared_epoch() &&
            runtime.committed_generation() == 0U,
        "abort discards only the candidate overlay");

  plan.attempt = 1U;
  const os::PrepareResult retry_prepare = runtime.PrepareEpoch(plan);
  Check(retry_prepare.prepared &&
            retry_prepare.transaction_ids.size() == 1U &&
            retry_prepare.transaction_ids !=
                initial_prepare.transaction_ids,
        "retry uses a distinct deterministic attempt ID");
  const os::DriveResult retry_drive =
      runtime.DrivePreparedEpoch({}, executor);
  Check(retry_drive.status == os::DriveStatus::kReadyToCommit &&
            runtime.CommitPreparedEpoch(),
        "fault-free retry atomically commits");

  if (fault == os::FaultKind::kDelay) {
    Check(runtime.delayed_packet_count() == 1U,
          "aborted delayed acknowledgement remains available for audit");
    const os::DriveResult released =
        runtime.ReleaseDelayedPackets(executor);
    Check(released.status == os::DriveStatus::kNoPreparedEpoch &&
              runtime.delayed_packet_count() == 0U,
          "post-commit delayed packet is released only as stale evidence");
  }

  CheckCommittedCoherence(
      runtime, static_cast<os::RankId>(rank_count - 1U),
      fault == os::FaultKind::kMigrateDuringTransaction ? 2U : 2U,
      std::string(os::ToString(fault)) + " rank " +
          std::to_string(rank_count));
  const os::ProtocolStats stats = runtime.stats();
  Check(stats.epochs_aborted == 1U && stats.retry_attempts == 1U &&
            stats.epochs_committed == 1U,
        "fault trace records abort, retry, and one committed epoch");
  CheckFaultEvidence(
      stats, fault,
      std::string(os::ToString(fault)) + " rank " +
          std::to_string(rank_count));
}

void TestAllFaultsAtRequiredRanks() {
  constexpr std::array<os::RankId, 3U> rank_counts{2U, 4U, 8U};
  constexpr std::array<os::FaultKind, 8U> faults{
      os::FaultKind::kDelay,
      os::FaultKind::kDuplicate,
      os::FaultKind::kReorder,
      os::FaultKind::kDrop,
      os::FaultKind::kStaleGeneration,
      os::FaultKind::kStalePayloadVersion,
      os::FaultKind::kChecksumCorruption,
      os::FaultKind::kMigrateDuringTransaction,
  };
  for (const os::RankId rank_count : rank_counts) {
    for (const os::FaultKind fault : faults) {
      TestFaultAndRetry(rank_count, fault);
    }
  }
}

void TestExecutorFailureIsFailClosed() {
  {
    os::CertifiedOwnershipRuntime runtime = MakeRuntime(2U);
    Check(runtime.PrepareEpoch(MakePlan(2U)).prepared,
          "missing-output fixture prepares");
    const os::DriveResult result = runtime.DrivePreparedEpoch(
        {}, [](const os::OrbitExecutionRequest& request) {
          os::OrbitExecutionResult execution =
              SuccessfulResult(request);
          execution.outputs.pop_back();
          return execution;
        });
    Check(result.status == os::DriveStatus::kExecutorRejected &&
              !runtime.CommitPreparedEpoch() &&
              runtime.committed_generation() == 0U &&
              runtime.stats().block_id_rejections == 1U,
          "missing block decision is rejected without publication");
  }
  {
    os::CertifiedOwnershipRuntime runtime = MakeRuntime(2U);
    Check(runtime.PrepareEpoch(MakePlan(2U)).prepared,
          "duplicate-output fixture prepares");
    const os::DriveResult result = runtime.DrivePreparedEpoch(
        {}, [](const os::OrbitExecutionRequest& request) {
          os::OrbitExecutionResult execution =
              SuccessfulResult(request);
          execution.outputs.back().logical_block_id =
              execution.outputs.front().logical_block_id;
          return execution;
        });
    Check(result.status == os::DriveStatus::kExecutorRejected &&
              runtime.committed_generation() == 0U &&
              runtime.stats().block_id_rejections == 1U,
          "duplicate output decision is rejected");
  }
  {
    os::CertifiedOwnershipRuntime runtime = MakeRuntime(2U);
    Check(runtime.PrepareEpoch(MakePlan(2U)).prepared,
          "unwitnessed-zero fixture prepares");
    const os::DriveResult result = runtime.DrivePreparedEpoch(
        {}, [](const os::OrbitExecutionRequest& request) {
          os::OrbitExecutionResult execution =
              SuccessfulResult(request);
          execution.outputs.back().exact_zero_witnessed = false;
          return execution;
        });
    Check(result.status == os::DriveStatus::kExecutorRejected &&
              runtime.committed_generation() == 0U &&
              runtime.stats().unwitnessed_zero_rejections == 1U &&
              runtime.stats().false_zero_violations == 0U,
          "unwitnessed absence is vetoed before publication");
  }
  {
    os::CertifiedOwnershipRuntime runtime = MakeRuntime(2U);
    Check(runtime.PrepareEpoch(MakePlan(2U)).prepared,
          "throwing-executor fixture prepares");
    os::FaultRule duplicate_execute;
    duplicate_execute.fault = os::FaultKind::kDuplicate;
    duplicate_execute.target = os::ProtocolMessageKind::kExecute;
    duplicate_execute.logical_block_id = 0U;
    const os::DriveResult result = runtime.DrivePreparedEpoch(
        {77U, {duplicate_execute}},
        [](const os::OrbitExecutionRequest&) -> os::OrbitExecutionResult {
          throw std::runtime_error("injected executor failure");
        });
    Check(result.status == os::DriveStatus::kExecutorRejected &&
              runtime.committed_generation() == 0U &&
              runtime.stats().executor_failures == 1U &&
              runtime.stats().kernel_invocations == 1U &&
              runtime.stats().duplicate_kernel_invocations == 0U,
          "executor exception is cached and duplicate delivery cannot "
          "reinvoke it");
  }
}

void TestPrepareValidationAndFrozenCommit() {
  os::CertifiedOwnershipRuntime runtime = MakeRuntime(4U);
  os::OwnershipEpochPlan incomplete = MakePlan(4U);
  incomplete.orbits[0U].block_members = {0U, 2U, 3U};
  Check(!runtime.PrepareEpoch(incomplete).prepared,
        "prepare rejects an orbit union that omits present input");

  os::OwnershipEpochPlan overlap = MakePlan(4U);
  overlap.orbits.push_back({8U, 0U, {3U, 4U}});
  Check(!runtime.PrepareEpoch(overlap).prepared,
        "prepare rejects overlapping complete block orbits");

  const os::OwnershipEpochPlan valid = MakePlan(4U);
  Check(runtime.PrepareEpoch(valid).prepared,
        "commit-fencing fixture prepares");
  const os::DriveResult driven = runtime.DrivePreparedEpoch(
      {}, SuccessfulResult);
  Check(driven.status == os::DriveStatus::kReadyToCommit,
        "commit-fencing fixture reaches prepared state");
  Check(runtime.MigrateCommittedOwner(0U, 2U),
        "committed directory can migrate before epoch publication");
  Check(!runtime.CommitPreparedEpoch() &&
            runtime.committed_generation() == 0U,
        "directory revision fences a candidate prepared from an old owner");
  runtime.AbortPreparedEpoch();
  runtime.committed_rank_stores().ValidateAgainst(
      runtime.committed_directory());
  CheckSafetyCounters(runtime.stats(), "frozen commit validation");
}

}  // namespace

int main() {
  try {
    TestImmutableViewsAndIds();
    for (const os::RankId rank_count :
         std::array<os::RankId, 3U>{2U, 4U, 8U}) {
      TestNoFaultCommit(rank_count);
    }
    TestDirectMigration();
    TestEveryMessageKindIsIdempotent();
    TestAllFaultsAtRequiredRanks();
    TestExecutorFailureIsFailClosed();
    TestPrepareValidationAndFrozenCommit();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    return 1;
  } catch (...) {
    std::cerr << "FAIL: unexpected non-standard exception\n";
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " certified-ownership checks failed\n";
    return 1;
  }
  std::cout << "certified ownership protocol tests passed\n";
  return 0;
}
