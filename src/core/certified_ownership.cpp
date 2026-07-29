#include "sparseq/certified_ownership.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparseq::orbitscale {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kSecondHashSeed = 0x9e3779b97f4a7c15ULL;

class StableHasher {
 public:
  explicit StableHasher(std::uint64_t seed = kFnvOffsetBasis) noexcept
      : value_(seed) {}

  void Bytes(const void* data, std::size_t size) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < size; ++index) {
      value_ ^= bytes[index];
      value_ *= kFnvPrime;
    }
  }

  void Uint64(std::uint64_t value) noexcept {
    std::array<unsigned char, 8U> bytes{};
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
      bytes[index] =
          static_cast<unsigned char>(value & std::uint64_t{0xffU});
      value >>= 8U;
    }
    Bytes(bytes.data(), bytes.size());
  }

  void String(std::string_view value) {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
      if (value.size() >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max())) {
        throw std::overflow_error(
            "string is too long for stable ownership digest");
      }
    }
    Uint64(static_cast<std::uint64_t>(value.size()));
    Bytes(value.data(), value.size());
  }

  [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

 private:
  std::uint64_t value_;
};

[[nodiscard]] std::string FormatDigest(std::string_view prefix,
                                       std::uint64_t value) {
  std::ostringstream stream;
  stream << prefix << std::hex << std::setfill('0') << std::setw(16)
         << value;
  return stream.str();
}

void HashStateUuid(StableHasher& hasher, StateUuid state_uuid) noexcept {
  hasher.Uint64(state_uuid.high);
  hasher.Uint64(state_uuid.low);
}

void HashBlockKey(StableHasher& hasher, const BlockKey& key) noexcept {
  HashStateUuid(hasher, key.state_uuid);
  hasher.Uint64(key.semantic_generation);
  hasher.Uint64(key.logical_block_id);
}

void HashOwnershipEntry(StableHasher& hasher,
                        const OwnershipEntry& entry) noexcept {
  HashBlockKey(hasher, entry.key);
  hasher.Uint64(entry.owner_rank);
  hasher.Uint64(entry.owner_epoch);
  hasher.Uint64(entry.writer_fencing_token);
  hasher.Uint64(entry.routing_epoch);
  hasher.Uint64(entry.payload.handle);
  hasher.Uint64(entry.payload.version);
  hasher.Uint64(entry.payload.checksum);
  hasher.Uint64(entry.authoritative ? 1U : 0U);
}

void ValidateRankCount(RankId rank_count) {
  if (rank_count != 2U && rank_count != 4U && rank_count != 8U) {
    throw std::invalid_argument(
        "certified ownership requires exactly 2, 4, or 8 virtual ranks");
  }
}

[[nodiscard]] std::uint64_t CheckedIncrement(std::uint64_t value,
                                             std::string_view field) {
  if (value == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return value + 1U;
}

[[nodiscard]] bool EntryLess(const OwnershipEntry& left,
                             const OwnershipEntry& right) noexcept {
  return left.key.logical_block_id < right.key.logical_block_id;
}

[[nodiscard]] bool ResidentLess(const ResidentObject& left,
                                const ResidentObject& right) noexcept {
  return left.ownership.key.logical_block_id <
         right.ownership.key.logical_block_id;
}

struct Packet {
  ProtocolMessageKind kind{ProtocolMessageKind::kRoute};
  StateUuid state_uuid;
  SemanticGeneration input_generation{};
  SemanticGeneration candidate_output_generation{};
  std::uint64_t gate_epoch{};
  std::uint64_t canonical_orbit_id{};
  std::uint64_t attempt{};
  TransactionId transaction_id;
  RankId source_rank{};
  RankId destination_rank{};
  LogicalBlockId route_block_id{kAnyLogicalBlock};
  std::vector<OwnershipEntry> input_versions;
};

struct PendingTransaction {
  OrbitPlan plan;
  TransactionId transaction_id;
  TransactionPhase phase{TransactionPhase::kPrepared};
  std::vector<OwnershipEntry> present_inputs;
  std::vector<LogicalBlockId> certified_absent_inputs;
  std::vector<LogicalBlockId> required_routes;
  std::set<LogicalBlockId> route_receipts;
  std::uint64_t kernel_invocations{};
  std::optional<OrbitExecutionResult> result;
  bool acknowledged{};
};

struct CommittedView {
  SupportSnapshot support;
  OwnershipDirectorySnapshot directory;
  RankStoreSnapshot stores;
};

struct PendingEpoch {
  OwnershipEpochPlan plan;
  std::string base_support_digest;
  std::string base_directory_digest;
  std::vector<PendingTransaction> transactions;
  std::vector<Packet> outbound_packets;
  std::shared_ptr<const CommittedView> candidate;
  std::map<LogicalBlockId, std::uint64_t> candidate_owner_watermarks;
  std::map<LogicalBlockId, std::uint64_t> candidate_fencing_watermarks;
  std::map<LogicalBlockId, std::uint64_t> candidate_payload_watermarks;
  std::uint64_t candidate_routing_epoch{};
  bool executor_rejected{};
  std::string diagnostic;
};

[[nodiscard]] bool PacketContainsBlock(
    const Packet& packet, LogicalBlockId logical_block_id) noexcept {
  if (logical_block_id == kAnyLogicalBlock) {
    return true;
  }
  if (packet.route_block_id == logical_block_id) {
    return true;
  }
  return std::any_of(
      packet.input_versions.begin(), packet.input_versions.end(),
      [logical_block_id](const OwnershipEntry& entry) {
        return entry.key.logical_block_id == logical_block_id;
      });
}

[[nodiscard]] OwnershipEntry* SelectInputVersion(
    Packet& packet, LogicalBlockId logical_block_id) noexcept {
  if (logical_block_id != kAnyLogicalBlock) {
    const auto found = std::find_if(
        packet.input_versions.begin(), packet.input_versions.end(),
        [logical_block_id](const OwnershipEntry& entry) {
          return entry.key.logical_block_id == logical_block_id;
        });
    return found == packet.input_versions.end() ? nullptr : &*found;
  }
  if (packet.input_versions.empty()) {
    return nullptr;
  }
  return &packet.input_versions.front();
}

[[nodiscard]] PendingTransaction* FindTransaction(
    PendingEpoch& pending,
    const TransactionId& transaction_id) noexcept {
  const auto found = std::find_if(
      pending.transactions.begin(), pending.transactions.end(),
      [&transaction_id](const PendingTransaction& transaction) {
        return transaction.transaction_id == transaction_id;
      });
  return found == pending.transactions.end() ? nullptr : &*found;
}

[[nodiscard]] bool AllAcknowledged(const PendingEpoch& pending) noexcept {
  return std::all_of(
      pending.transactions.begin(), pending.transactions.end(),
      [](const PendingTransaction& transaction) {
        return transaction.acknowledged;
      });
}

[[nodiscard]] std::string BuildWitnessBundleDigest(
    const PendingEpoch& pending) {
  StableHasher hasher;
  hasher.String("orbitscale-output-witness-bundle-v1");
  hasher.Uint64(pending.plan.input_generation);
  hasher.Uint64(pending.plan.candidate_output_generation);
  hasher.Uint64(pending.plan.gate_epoch);
  hasher.String(pending.plan.gate_epoch_digest);
  hasher.Uint64(pending.plan.attempt);
  hasher.Uint64(static_cast<std::uint64_t>(
      pending.transactions.size()));
  for (const PendingTransaction& transaction : pending.transactions) {
    hasher.Uint64(transaction.plan.canonical_orbit_id);
    if (!transaction.result.has_value()) {
      throw std::logic_error(
          "cannot digest an unexecuted ownership transaction");
    }
    std::vector<OutputBlockDecision> outputs =
        transaction.result->outputs;
    std::sort(
        outputs.begin(), outputs.end(),
        [](const OutputBlockDecision& left,
           const OutputBlockDecision& right) {
          return left.logical_block_id < right.logical_block_id;
        });
    hasher.Uint64(static_cast<std::uint64_t>(outputs.size()));
    for (const OutputBlockDecision& output : outputs) {
      hasher.Uint64(output.logical_block_id);
      hasher.Uint64(output.present ? 1U : 0U);
      hasher.Uint64(output.exact_zero_witnessed ? 1U : 0U);
      hasher.Uint64(output.desired_owner);
      hasher.Uint64(output.payload_handle);
      hasher.Uint64(output.payload_checksum);
    }
  }
  return FormatDigest("fnv1a64-orbitscale-witness-v1:",
                      hasher.value());
}

}  // namespace

SupportSnapshot::SupportSnapshot(
    StateUuid state_uuid, SemanticGeneration semantic_generation,
    std::vector<LogicalBlockId> exact_active_ids,
    std::string certificate_digest)
    : state_uuid_(state_uuid),
      semantic_generation_(semantic_generation),
      exact_active_ids_(std::move(exact_active_ids)),
      certificate_digest_(std::move(certificate_digest)) {
  if (certificate_digest_.empty()) {
    throw std::invalid_argument(
        "support snapshot certificate digest cannot be empty");
  }
  std::sort(exact_active_ids_.begin(), exact_active_ids_.end());
  if (std::find(exact_active_ids_.begin(), exact_active_ids_.end(),
                kAnyLogicalBlock) != exact_active_ids_.end()) {
    throw std::invalid_argument(
        "support snapshot contains the reserved wildcard block ID");
  }
  if (std::adjacent_find(exact_active_ids_.begin(),
                         exact_active_ids_.end()) !=
      exact_active_ids_.end()) {
    throw std::invalid_argument(
        "support snapshot contains duplicate logical block IDs");
  }

  StableHasher hasher;
  hasher.String("orbitscale-support-snapshot-v1");
  HashStateUuid(hasher, state_uuid_);
  hasher.Uint64(semantic_generation_);
  hasher.String(certificate_digest_);
  hasher.Uint64(
      static_cast<std::uint64_t>(exact_active_ids_.size()));
  for (const LogicalBlockId block_id : exact_active_ids_) {
    hasher.Uint64(block_id);
  }
  digest_ = FormatDigest("fnv1a64-orbitscale-support-v1:",
                         hasher.value());
}

StateUuid SupportSnapshot::state_uuid() const noexcept {
  return state_uuid_;
}

SemanticGeneration SupportSnapshot::semantic_generation() const noexcept {
  return semantic_generation_;
}

std::span<const LogicalBlockId> SupportSnapshot::exact_active_ids()
    const noexcept {
  return exact_active_ids_;
}

std::string_view SupportSnapshot::certificate_digest() const noexcept {
  return certificate_digest_;
}

std::string_view SupportSnapshot::digest() const noexcept {
  return digest_;
}

bool SupportSnapshot::Contains(
    LogicalBlockId logical_block_id) const noexcept {
  return std::binary_search(exact_active_ids_.begin(),
                            exact_active_ids_.end(),
                            logical_block_id);
}

OwnershipDirectorySnapshot::OwnershipDirectorySnapshot(
    StateUuid state_uuid, SemanticGeneration semantic_generation,
    RankId rank_count, std::vector<OwnershipEntry> entries)
    : state_uuid_(state_uuid),
      semantic_generation_(semantic_generation),
      rank_count_(rank_count),
      entries_(std::move(entries)) {
  ValidateRankCount(rank_count_);
  std::sort(entries_.begin(), entries_.end(), EntryLess);
  for (std::size_t index = 0U; index < entries_.size(); ++index) {
    const OwnershipEntry& entry = entries_[index];
    if (entry.key.state_uuid != state_uuid_ ||
        entry.key.semantic_generation != semantic_generation_) {
      throw std::invalid_argument(
          "ownership entry key does not match its directory image");
    }
    if (entry.key.logical_block_id == kAnyLogicalBlock) {
      throw std::invalid_argument(
          "ownership directory contains the wildcard block ID");
    }
    if (entry.owner_rank >= rank_count_) {
      throw std::out_of_range(
          "ownership entry owner rank is outside the virtual world");
    }
    if (!entry.authoritative) {
      throw std::invalid_argument(
          "committed ownership entries must be authoritative");
    }
    if (entry.owner_epoch == 0U ||
        entry.writer_fencing_token == 0U ||
        entry.routing_epoch == 0U || entry.payload.version == 0U) {
      throw std::invalid_argument(
          "committed ownership versions must be positive");
    }
    if (index != 0U &&
        entries_[index - 1U].key.logical_block_id ==
            entry.key.logical_block_id) {
      throw std::invalid_argument(
          "ownership directory has multiple authoritative entries "
          "for one logical block");
    }
  }

  StableHasher hasher;
  hasher.String("orbitscale-ownership-directory-v1");
  HashStateUuid(hasher, state_uuid_);
  hasher.Uint64(semantic_generation_);
  hasher.Uint64(rank_count_);
  hasher.Uint64(static_cast<std::uint64_t>(entries_.size()));
  for (const OwnershipEntry& entry : entries_) {
    HashOwnershipEntry(hasher, entry);
  }
  digest_ = FormatDigest("fnv1a64-orbitscale-directory-v1:",
                         hasher.value());
}

StateUuid OwnershipDirectorySnapshot::state_uuid() const noexcept {
  return state_uuid_;
}

SemanticGeneration
OwnershipDirectorySnapshot::semantic_generation() const noexcept {
  return semantic_generation_;
}

RankId OwnershipDirectorySnapshot::rank_count() const noexcept {
  return rank_count_;
}

std::span<const OwnershipEntry>
OwnershipDirectorySnapshot::entries() const noexcept {
  return entries_;
}

const OwnershipEntry* OwnershipDirectorySnapshot::Find(
    LogicalBlockId logical_block_id) const noexcept {
  const auto found = std::lower_bound(
      entries_.begin(), entries_.end(), logical_block_id,
      [](const OwnershipEntry& entry, LogicalBlockId block_id) {
        return entry.key.logical_block_id < block_id;
      });
  if (found == entries_.end() ||
      found->key.logical_block_id != logical_block_id) {
    return nullptr;
  }
  return &*found;
}

std::string_view OwnershipDirectorySnapshot::digest() const noexcept {
  return digest_;
}

void OwnershipDirectorySnapshot::ValidateAgainst(
    const SupportSnapshot& support) const {
  if (support.state_uuid() != state_uuid_ ||
      support.semantic_generation() != semantic_generation_) {
    throw std::invalid_argument(
        "support and ownership directory identify different states");
  }
  if (support.exact_active_ids().size() != entries_.size()) {
    throw std::invalid_argument(
        "support and ownership directory cardinalities differ");
  }
  for (std::size_t index = 0U; index < entries_.size(); ++index) {
    if (support.exact_active_ids()[index] !=
        entries_[index].key.logical_block_id) {
      throw std::invalid_argument(
          "support and ownership directory block IDs differ");
    }
  }
}

RankStoreSnapshot::RankStoreSnapshot(
    SemanticGeneration semantic_generation, RankId rank_count,
    std::vector<ResidentObject> authoritative_objects)
    : semantic_generation_(semantic_generation),
      objects_by_rank_(rank_count),
      total_authoritative_objects_(authoritative_objects.size()) {
  ValidateRankCount(rank_count);
  for (ResidentObject& object : authoritative_objects) {
    if (object.ownership.owner_rank >= rank_count) {
      throw std::out_of_range(
          "resident object rank is outside the virtual world");
    }
    if (!object.ownership.authoritative) {
      throw std::invalid_argument(
          "committed rank stores accept only authoritative objects");
    }
    if (object.ownership.key.semantic_generation !=
        semantic_generation_) {
      throw std::invalid_argument(
          "resident object generation differs from store generation");
    }
    objects_by_rank_[object.ownership.owner_rank].push_back(
        std::move(object));
  }
  for (std::vector<ResidentObject>& objects : objects_by_rank_) {
    std::sort(objects.begin(), objects.end(), ResidentLess);
    const auto duplicate = std::adjacent_find(
        objects.begin(), objects.end(),
        [](const ResidentObject& left, const ResidentObject& right) {
          return left.ownership.key.logical_block_id ==
                 right.ownership.key.logical_block_id;
        });
    if (duplicate != objects.end()) {
      throw std::invalid_argument(
          "rank store contains a duplicate authoritative block");
    }
  }
}

SemanticGeneration RankStoreSnapshot::semantic_generation()
    const noexcept {
  return semantic_generation_;
}

RankId RankStoreSnapshot::rank_count() const noexcept {
  return static_cast<RankId>(objects_by_rank_.size());
}

std::span<const ResidentObject> RankStoreSnapshot::Objects(
    RankId rank) const {
  if (rank >= objects_by_rank_.size()) {
    throw std::out_of_range("rank-store lookup is outside the virtual world");
  }
  return objects_by_rank_[rank];
}

std::size_t RankStoreSnapshot::AuthoritativeObjectCount(
    RankId rank) const {
  return Objects(rank).size();
}

std::size_t
RankStoreSnapshot::total_authoritative_objects() const noexcept {
  return total_authoritative_objects_;
}

void RankStoreSnapshot::ValidateAgainst(
    const OwnershipDirectorySnapshot& directory) const {
  if (semantic_generation_ != directory.semantic_generation() ||
      rank_count() != directory.rank_count()) {
    throw std::invalid_argument(
        "rank stores and ownership directory identify different views");
  }
  if (total_authoritative_objects_ != directory.entries().size()) {
    throw std::invalid_argument(
        "rank stores and ownership directory cardinalities differ");
  }
  for (const OwnershipEntry& entry : directory.entries()) {
    const std::span<const ResidentObject> rank_objects =
        Objects(entry.owner_rank);
    const auto found = std::lower_bound(
        rank_objects.begin(), rank_objects.end(),
        entry.key.logical_block_id,
        [](const ResidentObject& object, LogicalBlockId block_id) {
          return object.ownership.key.logical_block_id < block_id;
        });
    if (found == rank_objects.end() ||
        found->ownership != entry) {
      throw std::invalid_argument(
          "rank stores do not exactly match the ownership directory");
    }
  }
}

std::string TransactionId::ToHex() const {
  std::ostringstream stream;
  stream << "tx-v1-" << std::hex << std::setfill('0')
         << std::setw(16) << words[0U] << std::setw(16)
         << words[1U];
  return stream.str();
}

TransactionId MakeTransactionId(
    StateUuid state_uuid, SemanticGeneration input_generation,
    std::uint64_t gate_epoch, std::string_view gate_epoch_digest,
    std::uint64_t canonical_orbit_id, std::uint64_t attempt) {
  if (gate_epoch_digest.empty()) {
    throw std::invalid_argument(
        "transaction ID requires a gate-epoch digest");
  }
  StableHasher first;
  first.String("orbitscale-transaction-id-v1-primary");
  HashStateUuid(first, state_uuid);
  first.Uint64(input_generation);
  first.Uint64(gate_epoch);
  first.String(gate_epoch_digest);
  first.Uint64(canonical_orbit_id);
  first.Uint64(attempt);

  StableHasher second(kFnvOffsetBasis ^ kSecondHashSeed);
  second.String("orbitscale-transaction-id-v1-secondary");
  HashStateUuid(second, state_uuid);
  second.Uint64(input_generation);
  second.Uint64(gate_epoch);
  second.String(gate_epoch_digest);
  second.Uint64(canonical_orbit_id);
  second.Uint64(attempt);
  return {{first.value(), second.value()}};
}

class CertifiedOwnershipRuntime::Impl {
 public:
  Impl(RankId configured_rank_count, SupportSnapshot initial_support,
       std::vector<InitialBlockPlacement> initial_placements)
      : rank_count(configured_rank_count) {
    ValidateRankCount(rank_count);
    std::sort(
        initial_placements.begin(), initial_placements.end(),
        [](const InitialBlockPlacement& left,
           const InitialBlockPlacement& right) {
          return left.logical_block_id < right.logical_block_id;
        });
    if (initial_placements.size() !=
        initial_support.exact_active_ids().size()) {
      throw std::invalid_argument(
          "initial placement count differs from support cardinality");
    }

    std::vector<OwnershipEntry> entries;
    entries.reserve(initial_placements.size());
    for (std::size_t index = 0U; index < initial_placements.size();
         ++index) {
      const InitialBlockPlacement& placement =
          initial_placements[index];
      if (placement.logical_block_id !=
          initial_support.exact_active_ids()[index]) {
        throw std::invalid_argument(
            "initial placements do not exactly cover support");
      }
      if (placement.owner_rank >= rank_count) {
        throw std::out_of_range(
            "initial owner rank is outside the virtual world");
      }
      if (index != 0U &&
          initial_placements[index - 1U].logical_block_id ==
              placement.logical_block_id) {
        throw std::invalid_argument(
            "initial placement has duplicate logical block IDs");
      }

      OwnershipEntry entry;
      entry.key = {
          initial_support.state_uuid(),
          initial_support.semantic_generation(),
          placement.logical_block_id,
      };
      entry.owner_rank = placement.owner_rank;
      entry.owner_epoch = 1U;
      entry.writer_fencing_token = 1U;
      entry.routing_epoch = routing_epoch;
      entry.payload = {
          placement.payload_handle,
          1U,
          placement.payload_checksum,
      };
      entries.push_back(entry);
      owner_watermarks.emplace(placement.logical_block_id, 1U);
      fencing_watermarks.emplace(placement.logical_block_id, 1U);
      payload_watermarks.emplace(placement.logical_block_id, 1U);
    }

    OwnershipDirectorySnapshot directory(
        initial_support.state_uuid(),
        initial_support.semantic_generation(), rank_count, entries);
    directory.ValidateAgainst(initial_support);
    std::vector<ResidentObject> objects;
    objects.reserve(entries.size());
    for (const OwnershipEntry& entry : entries) {
      objects.push_back({entry});
    }
    RankStoreSnapshot stores(initial_support.semantic_generation(),
                             rank_count, std::move(objects));
    stores.ValidateAgainst(directory);
    committed = std::make_shared<const CommittedView>(
        CommittedView{std::move(initial_support),
                      std::move(directory), std::move(stores)});
  }

  [[nodiscard]] PendingTransaction* FindPendingTransaction(
      const TransactionId& transaction_id) noexcept {
    if (!pending.has_value()) {
      return nullptr;
    }
    return FindTransaction(*pending, transaction_id);
  }

  [[nodiscard]] bool ValidatePacketVersions(const Packet& packet) {
    for (const OwnershipEntry& expected : packet.input_versions) {
      const OwnershipEntry* current =
          committed->directory.Find(expected.key.logical_block_id);
      if (current == nullptr) {
        ++protocol_stats.block_id_rejections;
        return false;
      }
      if (expected.key.state_uuid != committed->support.state_uuid() ||
          expected.key.semantic_generation !=
              committed->support.semantic_generation()) {
        ++protocol_stats.stale_generation_rejections;
        return false;
      }
      if (expected.owner_rank != current->owner_rank ||
          expected.owner_epoch != current->owner_epoch) {
        ++protocol_stats.stale_owner_epoch_rejections;
        return false;
      }
      if (expected.writer_fencing_token !=
          current->writer_fencing_token) {
        ++protocol_stats.stale_fencing_token_rejections;
        return false;
      }
      if (expected.payload.version != current->payload.version) {
        ++protocol_stats.stale_payload_version_rejections;
        return false;
      }
      if (expected.payload.checksum != current->payload.checksum) {
        ++protocol_stats.checksum_rejections;
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool ValidateExecutionResult(
      const PendingTransaction& transaction,
      const OrbitExecutionResult& result,
      std::string& diagnostic) {
    if (!result.success) {
      ++protocol_stats.executor_failures;
      diagnostic = result.diagnostic.empty()
                       ? "orbit executor rejected the request"
                       : result.diagnostic;
      return false;
    }
    if (result.outputs.size() !=
        transaction.plan.block_members.size()) {
      ++protocol_stats.block_id_rejections;
      diagnostic =
          "orbit executor did not classify every planned block member";
      return false;
    }

    std::vector<LogicalBlockId> expected =
        transaction.plan.block_members;
    std::vector<LogicalBlockId> actual;
    actual.reserve(result.outputs.size());
    for (const OutputBlockDecision& output : result.outputs) {
      if (output.logical_block_id == kAnyLogicalBlock) {
        ++protocol_stats.block_id_rejections;
        diagnostic =
            "orbit executor returned the reserved wildcard block ID";
        return false;
      }
      if (output.present) {
        if (output.desired_owner >= rank_count) {
          ++protocol_stats.block_id_rejections;
          diagnostic =
              "orbit executor requested an owner outside the virtual world";
          return false;
        }
      } else if (!output.exact_zero_witnessed) {
        ++protocol_stats.unwitnessed_zero_rejections;
        diagnostic =
            "orbit executor omitted a block without an exact-zero witness";
        return false;
      }
      actual.push_back(output.logical_block_id);
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    if (actual != expected ||
        std::adjacent_find(actual.begin(), actual.end()) != actual.end()) {
      ++protocol_stats.block_id_rejections;
      diagnostic =
          "orbit executor output IDs differ from the complete block orbit";
      return false;
    }
    return true;
  }

  [[nodiscard]] bool ValidatePacketEnvelope(
      const Packet& packet, PendingTransaction*& transaction) {
    if (packet.input_generation != committed->support.semantic_generation() ||
        packet.state_uuid != committed->support.state_uuid()) {
      ++protocol_stats.stale_generation_rejections;
      return false;
    }
    if (!pending.has_value()) {
      ++protocol_stats.stale_transaction_rejections;
      return false;
    }
    if (packet.input_generation != pending->plan.input_generation ||
        packet.candidate_output_generation !=
            pending->plan.candidate_output_generation ||
        packet.gate_epoch != pending->plan.gate_epoch ||
        packet.attempt != pending->plan.attempt) {
      ++protocol_stats.stale_transaction_rejections;
      return false;
    }
    transaction = FindPendingTransaction(packet.transaction_id);
    if (transaction == nullptr ||
        packet.canonical_orbit_id !=
            transaction->plan.canonical_orbit_id) {
      ++protocol_stats.stale_transaction_rejections;
      return false;
    }
    if (packet.destination_rank >= rank_count ||
        packet.source_rank >= rank_count) {
      ++protocol_stats.block_id_rejections;
      return false;
    }
    return ValidatePacketVersions(packet);
  }

  void DeliverPacket(const Packet& packet,
                     const OrbitExecutor& executor) {
    PendingTransaction* transaction = nullptr;
    if (!ValidatePacketEnvelope(packet, transaction)) {
      return;
    }
    if (transaction == nullptr) {
      ++protocol_stats.lost_updates;
      return;
    }

    switch (packet.kind) {
      case ProtocolMessageKind::kRoute: {
        if (packet.route_block_id == kAnyLogicalBlock ||
            !std::binary_search(transaction->required_routes.begin(),
                                transaction->required_routes.end(),
                                packet.route_block_id)) {
          ++protocol_stats.block_id_rejections;
          return;
        }
        if (transaction->route_receipts.contains(
                packet.route_block_id)) {
          ++protocol_stats.duplicate_deliveries;
          return;
        }
        transaction->route_receipts.insert(packet.route_block_id);
        if (transaction->route_receipts.size() ==
            transaction->required_routes.size()) {
          transaction->phase = TransactionPhase::kRouted;
        }
        ++protocol_stats.accepted_deliveries;
        ++protocol_stats.route_requests_accepted;
        return;
      }
      case ProtocolMessageKind::kExecute: {
        if (transaction->kernel_invocations != 0U) {
          ++protocol_stats.duplicate_deliveries;
          return;
        }
        if (transaction->route_receipts.size() !=
            transaction->required_routes.size()) {
          ++protocol_stats.phase_rejections;
          return;
        }
        if (!executor) {
          ++protocol_stats.executor_failures;
          pending->executor_rejected = true;
          pending->diagnostic = "orbit executor callback is empty";
          return;
        }

        OrbitExecutionRequest request;
        request.transaction_id = transaction->transaction_id;
        request.input_generation = pending->plan.input_generation;
        request.candidate_output_generation =
            pending->plan.candidate_output_generation;
        request.gate_epoch = pending->plan.gate_epoch;
        request.canonical_orbit_id =
            transaction->plan.canonical_orbit_id;
        request.attempt = pending->plan.attempt;
        request.execution_rank = transaction->plan.execution_rank;
        request.block_members = transaction->plan.block_members;
        request.present_inputs = transaction->present_inputs;
        request.certified_absent_inputs =
            transaction->certified_absent_inputs;

        ++transaction->kernel_invocations;
        ++protocol_stats.kernel_invocations;
        OrbitExecutionResult result;
        try {
          result = executor(request);
        } catch (const std::exception& error) {
          ++protocol_stats.executor_failures;
          pending->executor_rejected = true;
          pending->diagnostic =
              std::string("orbit executor threw: ") + error.what();
          return;
        } catch (...) {
          ++protocol_stats.executor_failures;
          pending->executor_rejected = true;
          pending->diagnostic =
              "orbit executor threw a non-standard exception";
          return;
        }

        std::string diagnostic;
        if (!ValidateExecutionResult(*transaction, result,
                                     diagnostic)) {
          pending->executor_rejected = true;
          pending->diagnostic = std::move(diagnostic);
          return;
        }
        transaction->result = std::move(result);
        transaction->phase = TransactionPhase::kExecuted;
        ++protocol_stats.accepted_deliveries;
        ++protocol_stats.execute_requests_accepted;
        ++protocol_stats.prepared_executions;
        return;
      }
      case ProtocolMessageKind::kAcknowledge: {
        if (transaction->acknowledged) {
          ++protocol_stats.duplicate_deliveries;
          return;
        }
        if (!transaction->result.has_value() ||
            transaction->phase != TransactionPhase::kExecuted) {
          ++protocol_stats.phase_rejections;
          return;
        }
        transaction->acknowledged = true;
        transaction->phase = TransactionPhase::kAcknowledged;
        ++protocol_stats.accepted_deliveries;
        ++protocol_stats.acknowledgements_accepted;
        return;
      }
    }
    ++protocol_stats.phase_rejections;
  }

  [[nodiscard]] bool BuildCandidate(std::string& diagnostic) {
    if (!pending.has_value() || !AllAcknowledged(*pending)) {
      diagnostic = "not every orbit transaction is acknowledged";
      return false;
    }
    if (pending->base_support_digest != committed->support.digest() ||
        pending->base_directory_digest !=
            committed->directory.digest()) {
      diagnostic =
          "committed support or directory changed after epoch prepare";
      return false;
    }

    try {
      std::vector<OutputBlockDecision> outputs;
      for (const PendingTransaction& transaction :
           pending->transactions) {
        if (!transaction.result.has_value()) {
          diagnostic =
              "acknowledged transaction has no prepared output";
          return false;
        }
        outputs.insert(outputs.end(),
                       transaction.result->outputs.begin(),
                       transaction.result->outputs.end());
      }
      std::sort(outputs.begin(), outputs.end(),
                [](const OutputBlockDecision& left,
                   const OutputBlockDecision& right) {
                  return left.logical_block_id <
                         right.logical_block_id;
                });
      if (std::adjacent_find(
              outputs.begin(), outputs.end(),
              [](const OutputBlockDecision& left,
                 const OutputBlockDecision& right) {
                return left.logical_block_id ==
                       right.logical_block_id;
              }) != outputs.end()) {
        diagnostic =
            "two orbit transactions prepared the same output block";
        return false;
      }

      std::vector<LogicalBlockId> next_support_ids;
      for (const OutputBlockDecision& output : outputs) {
        if (output.present) {
          next_support_ids.push_back(output.logical_block_id);
        }
      }
      SupportSnapshot next_support(
          committed->support.state_uuid(),
          pending->plan.candidate_output_generation,
          std::move(next_support_ids),
          BuildWitnessBundleDigest(*pending));

      pending->candidate_owner_watermarks = owner_watermarks;
      pending->candidate_fencing_watermarks = fencing_watermarks;
      pending->candidate_payload_watermarks = payload_watermarks;
      pending->candidate_routing_epoch =
          CheckedIncrement(routing_epoch, "routing epoch");

      std::vector<OwnershipEntry> next_entries;
      next_entries.reserve(next_support.exact_active_ids().size());
      for (const OutputBlockDecision& output : outputs) {
        if (!output.present) {
          continue;
        }
        std::uint64_t& owner_epoch =
            pending->candidate_owner_watermarks[
                output.logical_block_id];
        std::uint64_t& fencing_token =
            pending->candidate_fencing_watermarks[
                output.logical_block_id];
        std::uint64_t& payload_version =
            pending->candidate_payload_watermarks[
                output.logical_block_id];
        owner_epoch =
            CheckedIncrement(owner_epoch, "owner epoch");
        fencing_token =
            CheckedIncrement(fencing_token, "writer fencing token");
        payload_version =
            CheckedIncrement(payload_version, "payload version");

        OwnershipEntry entry;
        entry.key = {
            next_support.state_uuid(),
            next_support.semantic_generation(),
            output.logical_block_id,
        };
        entry.owner_rank = output.desired_owner;
        entry.owner_epoch = owner_epoch;
        entry.writer_fencing_token = fencing_token;
        entry.routing_epoch = pending->candidate_routing_epoch;
        entry.payload = {
            output.payload_handle,
            payload_version,
            output.payload_checksum,
        };
        next_entries.push_back(entry);
      }

      OwnershipDirectorySnapshot next_directory(
          next_support.state_uuid(),
          next_support.semantic_generation(), rank_count,
          next_entries);
      next_directory.ValidateAgainst(next_support);
      std::vector<ResidentObject> next_objects;
      next_objects.reserve(next_entries.size());
      for (const OwnershipEntry& entry : next_entries) {
        next_objects.push_back({entry});
      }
      RankStoreSnapshot next_stores(
          next_support.semantic_generation(), rank_count,
          std::move(next_objects));
      next_stores.ValidateAgainst(next_directory);
      pending->candidate =
          std::make_shared<const CommittedView>(CommittedView{
              std::move(next_support), std::move(next_directory),
              std::move(next_stores)});
      return true;
    } catch (const std::exception& error) {
      diagnostic =
          std::string("candidate ownership construction failed: ") +
          error.what();
      return false;
    }
  }

  RankId rank_count{};
  std::shared_ptr<const CommittedView> committed;
  std::map<LogicalBlockId, std::uint64_t> owner_watermarks;
  std::map<LogicalBlockId, std::uint64_t> fencing_watermarks;
  std::map<LogicalBlockId, std::uint64_t> payload_watermarks;
  std::uint64_t routing_epoch{1U};
  std::optional<PendingEpoch> pending;
  std::vector<Packet> delayed_packets;
  ProtocolStats protocol_stats;
};

CertifiedOwnershipRuntime::CertifiedOwnershipRuntime(
    RankId rank_count, SupportSnapshot initial_support,
    std::vector<InitialBlockPlacement> initial_placements)
    : impl_(std::make_unique<Impl>(
          rank_count, std::move(initial_support),
          std::move(initial_placements))) {}

CertifiedOwnershipRuntime::~CertifiedOwnershipRuntime() = default;

CertifiedOwnershipRuntime::CertifiedOwnershipRuntime(
    CertifiedOwnershipRuntime&&) noexcept = default;

CertifiedOwnershipRuntime& CertifiedOwnershipRuntime::operator=(
    CertifiedOwnershipRuntime&&) noexcept = default;

RankId CertifiedOwnershipRuntime::rank_count() const noexcept {
  return impl_->rank_count;
}

SemanticGeneration
CertifiedOwnershipRuntime::committed_generation() const noexcept {
  return impl_->committed->support.semantic_generation();
}

SupportSnapshot CertifiedOwnershipRuntime::committed_support() const {
  return impl_->committed->support;
}

OwnershipDirectorySnapshot
CertifiedOwnershipRuntime::committed_directory() const {
  return impl_->committed->directory;
}

RankStoreSnapshot
CertifiedOwnershipRuntime::committed_rank_stores() const {
  return impl_->committed->stores;
}

ProtocolStats CertifiedOwnershipRuntime::stats() const noexcept {
  return impl_->protocol_stats;
}

std::vector<TransactionSnapshot>
CertifiedOwnershipRuntime::pending_transactions() const {
  std::vector<TransactionSnapshot> snapshots;
  if (!impl_->pending.has_value()) {
    return snapshots;
  }
  snapshots.reserve(impl_->pending->transactions.size());
  for (const PendingTransaction& transaction :
       impl_->pending->transactions) {
    snapshots.push_back({
        transaction.transaction_id,
        transaction.plan.canonical_orbit_id,
        transaction.phase,
        static_cast<std::uint64_t>(
            transaction.route_receipts.size()),
        static_cast<std::uint64_t>(
            transaction.required_routes.size()),
        transaction.kernel_invocations,
        transaction.result.has_value(),
    });
  }
  return snapshots;
}

std::size_t CertifiedOwnershipRuntime::delayed_packet_count()
    const noexcept {
  return impl_->delayed_packets.size();
}

bool CertifiedOwnershipRuntime::has_prepared_epoch() const noexcept {
  return impl_->pending.has_value();
}

PrepareResult CertifiedOwnershipRuntime::PrepareEpoch(
    const OwnershipEpochPlan& plan) {
  PrepareResult result;
  if (impl_->pending.has_value()) {
    result.diagnostic = "an ownership epoch is already prepared";
    return result;
  }
  if (plan.input_generation != committed_generation()) {
    result.diagnostic =
        "epoch input generation is not the committed generation";
    return result;
  }
  if (plan.input_generation ==
          std::numeric_limits<SemanticGeneration>::max() ||
      plan.candidate_output_generation !=
          plan.input_generation + 1U) {
    result.diagnostic =
        "candidate output generation must be input generation plus one";
    return result;
  }
  if (plan.gate_epoch_digest.empty()) {
    result.diagnostic = "gate epoch digest cannot be empty";
    return result;
  }
  if (plan.orbits.empty() &&
      !impl_->committed->support.exact_active_ids().empty()) {
    result.diagnostic =
        "a nonempty support snapshot requires at least one orbit";
    return result;
  }

  PendingEpoch candidate;
  candidate.plan = plan;
  candidate.base_support_digest =
      std::string(impl_->committed->support.digest());
  candidate.base_directory_digest =
      std::string(impl_->committed->directory.digest());

  std::vector<OrbitPlan> sorted_orbits = plan.orbits;
  std::sort(
      sorted_orbits.begin(), sorted_orbits.end(),
      [](const OrbitPlan& left, const OrbitPlan& right) {
        return left.canonical_orbit_id < right.canonical_orbit_id;
      });
  std::set<LogicalBlockId> all_members;
  std::set<std::uint64_t> orbit_ids;
  try {
    for (OrbitPlan& orbit : sorted_orbits) {
      if (orbit.execution_rank >= impl_->rank_count) {
        throw std::out_of_range(
            "orbit execution rank is outside the virtual world");
      }
      if (orbit.block_members.empty()) {
        throw std::invalid_argument(
            "ownership orbit cannot have zero block members");
      }
      if (!orbit_ids.insert(orbit.canonical_orbit_id).second) {
        throw std::invalid_argument(
            "ownership epoch has duplicate canonical orbit IDs");
      }
      std::sort(orbit.block_members.begin(),
                orbit.block_members.end());
      if (orbit.block_members.back() == kAnyLogicalBlock ||
          std::adjacent_find(orbit.block_members.begin(),
                             orbit.block_members.end()) !=
              orbit.block_members.end()) {
        throw std::invalid_argument(
            "ownership orbit has duplicate or reserved block IDs");
      }
      for (const LogicalBlockId block_id : orbit.block_members) {
        if (!all_members.insert(block_id).second) {
          throw std::invalid_argument(
              "ownership epoch block orbits overlap");
        }
      }

      PendingTransaction transaction;
      transaction.plan = orbit;
      transaction.transaction_id = MakeTransactionId(
          impl_->committed->support.state_uuid(),
          plan.input_generation, plan.gate_epoch,
          plan.gate_epoch_digest, orbit.canonical_orbit_id,
          plan.attempt);
      for (const LogicalBlockId block_id : orbit.block_members) {
        if (impl_->committed->support.Contains(block_id)) {
          const OwnershipEntry* entry =
              impl_->committed->directory.Find(block_id);
          if (entry == nullptr) {
            throw std::logic_error(
                "present support member has no ownership entry");
          }
          transaction.present_inputs.push_back(*entry);
          if (entry->owner_rank != orbit.execution_rank) {
            transaction.required_routes.push_back(block_id);
          }
        } else {
          transaction.certified_absent_inputs.push_back(block_id);
        }
      }
      if (transaction.present_inputs.empty()) {
        throw std::invalid_argument(
            "all-zero block orbits must be skipped before ownership prepare");
      }
      std::sort(transaction.required_routes.begin(),
                transaction.required_routes.end());
      if (transaction.required_routes.empty()) {
        transaction.phase = TransactionPhase::kRouted;
      }
      result.transaction_ids.push_back(transaction.transaction_id);
      candidate.transactions.push_back(std::move(transaction));
    }

    for (const LogicalBlockId active_id :
         impl_->committed->support.exact_active_ids()) {
      if (!all_members.contains(active_id)) {
        throw std::invalid_argument(
            "ownership epoch omits a present input block");
      }
    }

    // Route all remote operands first, then execute every complete orbit, then
    // acknowledge. This deterministic order is intentionally perturbed only
    // by an explicit fault script.
    for (const PendingTransaction& transaction :
         candidate.transactions) {
      for (const LogicalBlockId block_id :
           transaction.required_routes) {
        const OwnershipEntry* entry =
            impl_->committed->directory.Find(block_id);
        if (entry == nullptr) {
          throw std::logic_error(
              "route plan lost a present ownership entry");
        }
        Packet packet;
        packet.kind = ProtocolMessageKind::kRoute;
        packet.state_uuid =
            impl_->committed->support.state_uuid();
        packet.input_generation = plan.input_generation;
        packet.candidate_output_generation =
            plan.candidate_output_generation;
        packet.gate_epoch = plan.gate_epoch;
        packet.canonical_orbit_id =
            transaction.plan.canonical_orbit_id;
        packet.attempt = plan.attempt;
        packet.transaction_id = transaction.transaction_id;
        packet.source_rank = entry->owner_rank;
        packet.destination_rank =
            transaction.plan.execution_rank;
        packet.route_block_id = block_id;
        packet.input_versions.push_back(*entry);
        candidate.outbound_packets.push_back(std::move(packet));
      }
    }
    for (const PendingTransaction& transaction :
         candidate.transactions) {
      Packet packet;
      packet.kind = ProtocolMessageKind::kExecute;
      packet.state_uuid = impl_->committed->support.state_uuid();
      packet.input_generation = plan.input_generation;
      packet.candidate_output_generation =
          plan.candidate_output_generation;
      packet.gate_epoch = plan.gate_epoch;
      packet.canonical_orbit_id =
          transaction.plan.canonical_orbit_id;
      packet.attempt = plan.attempt;
      packet.transaction_id = transaction.transaction_id;
      packet.source_rank = transaction.plan.execution_rank;
      packet.destination_rank = transaction.plan.execution_rank;
      packet.input_versions = transaction.present_inputs;
      candidate.outbound_packets.push_back(std::move(packet));
    }
    for (const PendingTransaction& transaction :
         candidate.transactions) {
      Packet packet;
      packet.kind = ProtocolMessageKind::kAcknowledge;
      packet.state_uuid = impl_->committed->support.state_uuid();
      packet.input_generation = plan.input_generation;
      packet.candidate_output_generation =
          plan.candidate_output_generation;
      packet.gate_epoch = plan.gate_epoch;
      packet.canonical_orbit_id =
          transaction.plan.canonical_orbit_id;
      packet.attempt = plan.attempt;
      packet.transaction_id = transaction.transaction_id;
      packet.source_rank = transaction.plan.execution_rank;
      packet.destination_rank = transaction.plan.execution_rank;
      packet.input_versions = transaction.present_inputs;
      candidate.outbound_packets.push_back(std::move(packet));
    }
  } catch (const std::exception& error) {
    result.transaction_ids.clear();
    result.diagnostic = error.what();
    return result;
  }

  impl_->pending = std::move(candidate);
  ++impl_->protocol_stats.epochs_prepared;
  if (plan.attempt != 0U) {
    ++impl_->protocol_stats.retry_attempts;
  }
  result.prepared = true;
  return result;
}

DriveResult CertifiedOwnershipRuntime::DrivePreparedEpoch(
    const FaultScript& faults, const OrbitExecutor& executor) {
  DriveResult result;
  if (!impl_->pending.has_value()) {
    result.status = DriveStatus::kNoPreparedEpoch;
    result.diagnostic = "no ownership epoch is prepared";
    result.delayed_packets = impl_->delayed_packets.size();
    return result;
  }

  for (const FaultRule& rule : faults.rules) {
    if (rule.occurrence == 0U) {
      result.status = DriveStatus::kExecutorRejected;
      result.diagnostic =
          "fault-rule occurrence must use one-based indexing";
      result.delayed_packets = impl_->delayed_packets.size();
      return result;
    }
    if (rule.migration_destination.has_value() &&
        *rule.migration_destination >= impl_->rank_count) {
      result.status = DriveStatus::kExecutorRejected;
      result.diagnostic =
          "fault migration destination is outside the virtual world";
      result.delayed_packets = impl_->delayed_packets.size();
      return result;
    }
  }

  std::vector<Packet> outbound =
      std::move(impl_->pending->outbound_packets);
  impl_->pending->outbound_packets.clear();
  ++impl_->protocol_stats.fault_scripts_driven;
  impl_->protocol_stats.last_fault_script_seed = faults.seed;
  std::vector<std::uint64_t> occurrences(faults.rules.size(), 0U);
  std::vector<Packet> reorder_hold;

  const auto deliver_batch =
      [this, &executor](std::vector<Packet> packets) {
        for (const Packet& packet : packets) {
          impl_->DeliverPacket(packet, executor);
        }
      };

  for (Packet& original : outbound) {
    Packet packet = std::move(original);
    bool duplicate = false;
    bool delay = false;
    bool drop = false;
    bool reorder = false;

    for (std::size_t rule_index = 0U;
         rule_index < faults.rules.size(); ++rule_index) {
      const FaultRule& rule = faults.rules[rule_index];
      if (rule.target != packet.kind ||
          !PacketContainsBlock(packet, rule.logical_block_id)) {
        continue;
      }
      ++occurrences[rule_index];
      if (occurrences[rule_index] != rule.occurrence) {
        continue;
      }
      ++impl_->protocol_stats.fault_rules_applied;
      switch (rule.fault) {
        case FaultKind::kDelay:
          delay = true;
          break;
        case FaultKind::kDuplicate:
          duplicate = true;
          break;
        case FaultKind::kReorder:
          reorder = true;
          ++impl_->protocol_stats.reordered_deliveries;
          break;
        case FaultKind::kDrop:
          drop = true;
          break;
        case FaultKind::kStaleGeneration:
          packet.input_generation =
              packet.input_generation == 0U
                  ? 1U
                  : packet.input_generation - 1U;
          break;
        case FaultKind::kStalePayloadVersion: {
          OwnershipEntry* selected =
              SelectInputVersion(packet, rule.logical_block_id);
          if (selected != nullptr) {
            selected->payload.version =
                selected->payload.version == 0U
                    ? 1U
                    : selected->payload.version - 1U;
          }
          break;
        }
        case FaultKind::kChecksumCorruption: {
          OwnershipEntry* selected =
              SelectInputVersion(packet, rule.logical_block_id);
          if (selected != nullptr) {
            selected->payload.checksum ^= std::uint64_t{1};
          }
          break;
        }
        case FaultKind::kMigrateDuringTransaction: {
          OwnershipEntry* selected =
              SelectInputVersion(packet, rule.logical_block_id);
          if (selected == nullptr) {
            ++impl_->protocol_stats.block_id_rejections;
            break;
          }
          RankId destination =
              rule.migration_destination.value_or(
                  static_cast<RankId>(
                      (selected->owner_rank + 1U) %
                      impl_->rank_count));
          if (destination == selected->owner_rank) {
            destination = static_cast<RankId>(
                (destination + 1U) % impl_->rank_count);
          }
          static_cast<void>(MigrateCommittedOwner(
              selected->key.logical_block_id, destination));
          break;
        }
      }
    }

    const std::uint64_t copies = duplicate ? 2U : 1U;
    impl_->protocol_stats.attempted_deliveries += copies;
    if (drop) {
      impl_->protocol_stats.dropped_deliveries += copies;
      continue;
    }

    std::vector<Packet> packets;
    packets.reserve(static_cast<std::size_t>(copies));
    packets.push_back(packet);
    if (duplicate) {
      packets.push_back(packet);
    }
    if (delay) {
      impl_->protocol_stats.delayed_deliveries += copies;
      impl_->delayed_packets.insert(
          impl_->delayed_packets.end(),
          std::make_move_iterator(packets.begin()),
          std::make_move_iterator(packets.end()));
      continue;
    }
    if (reorder) {
      reorder_hold.insert(
          reorder_hold.end(),
          std::make_move_iterator(packets.begin()),
          std::make_move_iterator(packets.end()));
      continue;
    }

    deliver_batch(std::move(packets));
    if (!reorder_hold.empty()) {
      deliver_batch(std::move(reorder_hold));
      reorder_hold.clear();
    }
  }
  if (!reorder_hold.empty()) {
    deliver_batch(std::move(reorder_hold));
  }

  if (impl_->pending->executor_rejected) {
    result.status = DriveStatus::kExecutorRejected;
    result.diagnostic = impl_->pending->diagnostic;
  } else if (AllAcknowledged(*impl_->pending)) {
    std::string diagnostic;
    if (impl_->BuildCandidate(diagnostic)) {
      result.status = DriveStatus::kReadyToCommit;
    } else {
      result.status = DriveStatus::kWaitingForMessages;
      result.diagnostic = std::move(diagnostic);
    }
  } else {
    result.status = DriveStatus::kWaitingForMessages;
    result.diagnostic =
        "one or more orbit transactions are not acknowledged";
  }
  result.delayed_packets = impl_->delayed_packets.size();
  return result;
}

DriveResult CertifiedOwnershipRuntime::ReleaseDelayedPackets(
    const OrbitExecutor& executor) {
  DriveResult result;
  std::vector<Packet> delayed = std::move(impl_->delayed_packets);
  impl_->delayed_packets.clear();
  for (const Packet& packet : delayed) {
    impl_->DeliverPacket(packet, executor);
  }

  if (!impl_->pending.has_value()) {
    result.status = DriveStatus::kNoPreparedEpoch;
    result.diagnostic =
        "delayed packets were stale relative to the committed view";
  } else if (impl_->pending->executor_rejected) {
    result.status = DriveStatus::kExecutorRejected;
    result.diagnostic = impl_->pending->diagnostic;
  } else if (AllAcknowledged(*impl_->pending)) {
    std::string diagnostic;
    if (impl_->BuildCandidate(diagnostic)) {
      result.status = DriveStatus::kReadyToCommit;
    } else {
      result.status = DriveStatus::kWaitingForMessages;
      result.diagnostic = std::move(diagnostic);
    }
  } else {
    result.status = DriveStatus::kWaitingForMessages;
    result.diagnostic =
        "released packets did not acknowledge every orbit";
  }
  result.delayed_packets = impl_->delayed_packets.size();
  return result;
}

bool CertifiedOwnershipRuntime::CommitPreparedEpoch() {
  if (!impl_->pending.has_value() ||
      !AllAcknowledged(*impl_->pending) ||
      impl_->pending->candidate == nullptr) {
    ++impl_->protocol_stats.commit_not_ready_rejections;
    return false;
  }
  if (impl_->pending->base_support_digest !=
          impl_->committed->support.digest() ||
      impl_->pending->base_directory_digest !=
          impl_->committed->directory.digest()) {
    ++impl_->protocol_stats.commit_not_ready_rejections;
    return false;
  }

  try {
    impl_->pending->candidate->directory.ValidateAgainst(
        impl_->pending->candidate->support);
    impl_->pending->candidate->stores.ValidateAgainst(
        impl_->pending->candidate->directory);
  } catch (const std::exception&) {
    ++impl_->protocol_stats.commit_not_ready_rejections;
    return false;
  }

  const std::uint64_t committed_orbits =
      static_cast<std::uint64_t>(
          impl_->pending->transactions.size());
  impl_->committed.swap(impl_->pending->candidate);
  impl_->owner_watermarks.swap(
      impl_->pending->candidate_owner_watermarks);
  impl_->fencing_watermarks.swap(
      impl_->pending->candidate_fencing_watermarks);
  impl_->payload_watermarks.swap(
      impl_->pending->candidate_payload_watermarks);
  impl_->routing_epoch =
      impl_->pending->candidate_routing_epoch;
  impl_->protocol_stats.committed_executions += committed_orbits;
  ++impl_->protocol_stats.epochs_committed;
  impl_->pending.reset();
  return true;
}

void CertifiedOwnershipRuntime::AbortPreparedEpoch() noexcept {
  if (impl_->pending.has_value()) {
    impl_->pending.reset();
    ++impl_->protocol_stats.epochs_aborted;
  }
}

void CertifiedOwnershipRuntime::DiscardDelayedPackets() noexcept {
  impl_->delayed_packets.clear();
}

bool CertifiedOwnershipRuntime::MigrateCommittedOwner(
    LogicalBlockId logical_block_id, RankId destination_rank) {
  if (destination_rank >= impl_->rank_count) {
    return false;
  }
  const OwnershipEntry* current =
      impl_->committed->directory.Find(logical_block_id);
  if (current == nullptr || current->owner_rank == destination_rank) {
    return false;
  }

  try {
    std::vector<OwnershipEntry> entries(
        impl_->committed->directory.entries().begin(),
        impl_->committed->directory.entries().end());
    auto found = std::find_if(
        entries.begin(), entries.end(),
        [logical_block_id](const OwnershipEntry& entry) {
          return entry.key.logical_block_id == logical_block_id;
        });
    if (found == entries.end()) {
      return false;
    }

    std::map<LogicalBlockId, std::uint64_t> next_owner =
        impl_->owner_watermarks;
    std::map<LogicalBlockId, std::uint64_t> next_fencing =
        impl_->fencing_watermarks;
    std::uint64_t& owner_epoch = next_owner[logical_block_id];
    std::uint64_t& fencing_token = next_fencing[logical_block_id];
    owner_epoch = CheckedIncrement(owner_epoch, "owner epoch");
    fencing_token =
        CheckedIncrement(fencing_token, "writer fencing token");
    const std::uint64_t next_routing =
        CheckedIncrement(impl_->routing_epoch, "routing epoch");

    found->owner_rank = destination_rank;
    found->owner_epoch = owner_epoch;
    found->writer_fencing_token = fencing_token;
    found->routing_epoch = next_routing;

    OwnershipDirectorySnapshot directory(
        impl_->committed->support.state_uuid(),
        impl_->committed->support.semantic_generation(),
        impl_->rank_count, entries);
    directory.ValidateAgainst(impl_->committed->support);
    std::vector<ResidentObject> objects;
    objects.reserve(entries.size());
    for (const OwnershipEntry& entry : entries) {
      objects.push_back({entry});
    }
    RankStoreSnapshot stores(committed_generation(),
                             impl_->rank_count, std::move(objects));
    stores.ValidateAgainst(directory);
    auto next_view = std::make_shared<const CommittedView>(
        CommittedView{impl_->committed->support, std::move(directory),
                      std::move(stores)});

    impl_->committed.swap(next_view);
    impl_->owner_watermarks.swap(next_owner);
    impl_->fencing_watermarks.swap(next_fencing);
    impl_->routing_epoch = next_routing;
    ++impl_->protocol_stats.migrations_committed;
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

std::string_view ToString(ProtocolMessageKind kind) noexcept {
  switch (kind) {
    case ProtocolMessageKind::kRoute:
      return "route";
    case ProtocolMessageKind::kExecute:
      return "execute";
    case ProtocolMessageKind::kAcknowledge:
      return "acknowledge";
  }
  return "unknown";
}

std::string_view ToString(FaultKind kind) noexcept {
  switch (kind) {
    case FaultKind::kDelay:
      return "delay";
    case FaultKind::kDuplicate:
      return "duplicate";
    case FaultKind::kReorder:
      return "reorder";
    case FaultKind::kDrop:
      return "drop";
    case FaultKind::kStaleGeneration:
      return "stale_generation";
    case FaultKind::kStalePayloadVersion:
      return "stale_payload_version";
    case FaultKind::kChecksumCorruption:
      return "checksum_corruption";
    case FaultKind::kMigrateDuringTransaction:
      return "migration_during_transaction";
  }
  return "unknown";
}

std::string_view ToString(DriveStatus status) noexcept {
  switch (status) {
    case DriveStatus::kReadyToCommit:
      return "ready_to_commit";
    case DriveStatus::kWaitingForMessages:
      return "waiting_for_messages";
    case DriveStatus::kExecutorRejected:
      return "executor_rejected";
    case DriveStatus::kNoPreparedEpoch:
      return "no_prepared_epoch";
  }
  return "unknown";
}

}  // namespace sparseq::orbitscale
