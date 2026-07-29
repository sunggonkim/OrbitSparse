#include "sparseq/orbit_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparseq {

namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

using OwnershipMap = std::map<std::uint64_t, std::uint32_t>;

class StableHasher {
 public:
  void AddBytes(const void* data, std::size_t size) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < size; ++index) {
      hash_ ^= bytes[index];
      hash_ *= kFnvPrime;
    }
  }

  void AddUint64(std::uint64_t value) noexcept {
    std::array<unsigned char, 8U> little_endian{};
    for (std::size_t index = 0U; index < little_endian.size(); ++index) {
      little_endian[index] =
          static_cast<unsigned char>(value & std::uint64_t{0xffU});
      value >>= 8U;
    }
    AddBytes(little_endian.data(), little_endian.size());
  }

  void AddBool(bool value) noexcept {
    AddUint64(value ? 1U : 0U);
  }

  void AddString(std::string_view value, std::string_view field) {
    AddSize(value.size(), field);
    AddBytes(value.data(), value.size());
  }

  void AddSize(std::size_t value, std::string_view field) {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
      if (value >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max())) {
        throw std::overflow_error(std::string(field) +
                                  " exceeds stable encoding");
      }
    }
    AddUint64(static_cast<std::uint64_t>(value));
  }

  [[nodiscard]] std::string Finish(std::string_view prefix) const {
    std::ostringstream stream;
    stream << prefix << std::hex << std::setfill('0') << std::setw(16)
           << hash_;
    return stream.str();
  }

  [[nodiscard]] std::uint64_t value() const noexcept {
    return hash_;
  }

 private:
  std::uint64_t hash_{kFnvOffsetBasis};
};

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t left,
                                       std::uint64_t right,
                                       std::string_view field) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(
    std::uint64_t left, std::uint64_t right, std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t SizeToUint64(std::size_t value,
                                         std::string_view field) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(std::string(field) + " overflow");
    }
  }
  return static_cast<std::uint64_t>(value);
}

[[nodiscard]] std::uint64_t SemanticClassCode(
    GateSemanticClass semantic_class) {
  switch (semantic_class) {
    case GateSemanticClass::kDiagonal:
      return 0U;
    case GateSemanticClass::kMonomial:
      return 1U;
    case GateSemanticClass::kMixing:
      return 2U;
    case GateSemanticClass::kGenericFallback:
      return 3U;
  }
  throw std::invalid_argument("invalid gate semantic class");
}

[[nodiscard]] std::uint64_t PolicyModeCode(OrbitPolicyMode mode) {
  switch (mode) {
    case OrbitPolicyMode::kDenseStaticRangePartition:
      return 0U;
    case OrbitPolicyMode::kStaticSparseOwner:
      return 1U;
    case OrbitPolicyMode::kFullReplicaSparse:
      return 2U;
    case OrbitPolicyMode::kTopologyBlindActiveRouting:
      return 3U;
    case OrbitPolicyMode::kCertifiedOrbitOwnership:
      return 4U;
    case OrbitPolicyMode::kSparseToDenseFallback:
      return 5U;
  }
  throw std::invalid_argument("invalid orbit policy mode");
}

[[nodiscard]] std::uint64_t TopologyKindCode(
    OrbitPolicyTopologyKind topology) {
  switch (topology) {
    case OrbitPolicyTopologyKind::kUniform:
      return 0U;
    case OrbitPolicyTopologyKind::kRing:
      return 1U;
    case OrbitPolicyTopologyKind::kTwoGroupHierarchy:
      return 2U;
  }
  throw std::invalid_argument("invalid orbit policy topology");
}

[[nodiscard]] std::uint64_t FallbackReasonCode(
    OrbitFallbackDecisionReason reason) {
  switch (reason) {
    case OrbitFallbackDecisionReason::kNotApplicable:
      return 0U;
    case OrbitFallbackDecisionReason::kDensityGuardBlocked:
      return 1U;
    case OrbitFallbackDecisionReason::kSparseCostNotHigher:
      return 2U;
    case OrbitFallbackDecisionReason::kDenseSavingsBelowMinimum:
      return 3U;
    case OrbitFallbackDecisionReason::kDenseCostLower:
      return 4U;
    case OrbitFallbackDecisionReason::
        kOneWayDenseAlreadyCommitted:
      return 5U;
    case OrbitFallbackDecisionReason::
        kSparseRepresentationNotSmaller:
      return 6U;
  }
  throw std::invalid_argument("invalid fallback decision reason");
}

void HashUint64Vector(StableHasher& hasher,
                      const std::vector<std::uint64_t>& values,
                      std::string_view field) {
  hasher.AddSize(values.size(), field);
  for (const std::uint64_t value : values) {
    hasher.AddUint64(value);
  }
}

void HashUint32Vector(StableHasher& hasher,
                      const std::vector<std::uint32_t>& values,
                      std::string_view field) {
  hasher.AddSize(values.size(), field);
  for (const std::uint32_t value : values) {
    hasher.AddUint64(value);
  }
}

void HashOrbitGeometry(StableHasher& hasher,
                       const LogicalBlockOrbitTrace& orbit,
                       bool include_kernel_time) {
  hasher.AddUint64(orbit.orbit_id);
  HashUint64Vector(hasher, orbit.logical_block_ids,
                   "logical orbit member count");
  if (include_kernel_time) {
    hasher.AddUint64(orbit.local_kernel_time_ns);
  }
}

[[nodiscard]] std::string SupportDigest(
    const std::vector<std::uint64_t>& support) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-support-v1";
  hasher.AddString(kDomain, "support digest domain");
  HashUint64Vector(hasher, support, "support size");
  return hasher.Finish("fnv1a64-orbit-support-v1:");
}

[[nodiscard]] std::string ComputeTraceDigest(
    const SealedOrbitSemanticTrace& trace) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-sealed-orbit-semantic-trace-v1";
  hasher.AddString(kDomain, "semantic trace digest domain");
  hasher.AddUint64(trace.logical_block_count);
  hasher.AddUint64(trace.block_bytes);
  hasher.AddUint64(trace.rank_count);
  hasher.AddSize(trace.epochs.size(), "semantic epoch count");
  for (const OrbitSemanticEpochTrace& epoch : trace.epochs) {
    hasher.AddUint64(epoch.epoch_index);
    hasher.AddUint64(SemanticClassCode(epoch.semantic_class));
    hasher.AddString(epoch.gate_semantic_digest,
                     "gate semantic digest length");
    hasher.AddUint64(epoch.external_target_mask);
    HashUint64Vector(hasher, epoch.input_support,
                     "input support size");
    HashUint64Vector(hasher, epoch.output_support,
                     "output support size");
    hasher.AddSize(epoch.orbits.size(), "logical orbit count");
    for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
      HashOrbitGeometry(hasher, orbit, true);
    }
  }
  return hasher.Finish("fnv1a64-orbit-semantic-trace-v1:");
}

void ValidateSortedSupport(const std::vector<std::uint64_t>& support,
                           std::uint64_t logical_block_count,
                           std::string_view field) {
  if (!std::is_sorted(support.begin(), support.end())) {
    throw std::invalid_argument(std::string(field) +
                                " must be sorted");
  }
  if (std::adjacent_find(support.begin(), support.end()) !=
      support.end()) {
    throw std::invalid_argument(std::string(field) +
                                " contains duplicate blocks");
  }
  if (!support.empty() && support.back() >= logical_block_count) {
    throw std::invalid_argument(std::string(field) +
                                " contains an out-of-range block");
  }
}

[[nodiscard]] std::uint64_t CompleteOrbitMemberCount(
    std::uint64_t external_target_mask) {
  const unsigned target_count = std::popcount(external_target_mask);
  if (target_count >=
      std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error(
        "external-target orbit cardinality overflow");
  }
  return std::uint64_t{1} << target_count;
}

void ValidateEpochOrbitGeometry(
    const OrbitSemanticEpochTrace& epoch,
    std::uint64_t logical_block_count) {
  if (epoch.external_target_mask >= logical_block_count &&
      epoch.external_target_mask != 0U) {
    throw std::invalid_argument(
        "semantic epoch external target mask is out of range");
  }
  const std::uint64_t expected_member_count =
      CompleteOrbitMemberCount(epoch.external_target_mask);
  if (expected_member_count >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::invalid_argument(
        "semantic orbit cardinality exceeds addressable memory");
  }

  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    if (orbit.logical_block_ids.size() !=
        static_cast<std::size_t>(expected_member_count)) {
      throw std::invalid_argument(
          "semantic orbit cardinality disagrees with gate-derived mask");
    }
    const std::uint64_t orbit_base =
        orbit.logical_block_ids.front() &
        ~epoch.external_target_mask;
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if ((block & ~epoch.external_target_mask) != orbit_base) {
        throw std::invalid_argument(
            "semantic orbit members disagree with gate-derived mask");
      }
    }
    std::uint64_t subset = epoch.external_target_mask;
    while (true) {
      const std::uint64_t member = orbit_base | subset;
      if (member >= logical_block_count ||
          !std::binary_search(orbit.logical_block_ids.begin(),
                              orbit.logical_block_ids.end(),
                              member)) {
        throw std::invalid_argument(
            "semantic orbit is incomplete for gate-derived mask");
      }
      if (subset == 0U) {
        break;
      }
      subset = (subset - 1U) & epoch.external_target_mask;
    }
  }
}

void ValidateTraceContent(const SealedOrbitSemanticTrace& trace) {
  if (trace.logical_block_count == 0U) {
    throw std::invalid_argument(
        "semantic trace logical_block_count must be positive");
  }
  if (trace.block_bytes == 0U) {
    throw std::invalid_argument(
        "semantic trace block_bytes must be positive");
  }
  if (trace.rank_count == 0U ||
      trace.rank_count > kMaximumOrbitPolicyRanks) {
    throw std::invalid_argument(
        "semantic trace rank_count is outside the supported range");
  }
  if (trace.epochs.empty()) {
    throw std::invalid_argument(
        "semantic trace must contain at least one epoch");
  }

  for (std::size_t epoch_position = 0U;
       epoch_position < trace.epochs.size(); ++epoch_position) {
    const OrbitSemanticEpochTrace& epoch =
        trace.epochs[epoch_position];
    if (epoch.epoch_index != SizeToUint64(
                                 epoch_position,
                                 "semantic epoch index")) {
      throw std::invalid_argument(
          "semantic epoch indices must be contiguous from zero");
    }
    static_cast<void>(SemanticClassCode(epoch.semantic_class));
    if (epoch.gate_semantic_digest.empty()) {
      throw std::invalid_argument(
          "semantic epoch gate digest must be nonempty");
    }
    ValidateSortedSupport(epoch.input_support,
                          trace.logical_block_count,
                          "semantic epoch input support");
    ValidateSortedSupport(epoch.output_support,
                          trace.logical_block_count,
                          "semantic epoch output support");
    if (epoch.orbits.empty()) {
      throw std::invalid_argument(
          "semantic epoch must contain complete orbit geometry");
    }
    ValidateEpochOrbitGeometry(epoch, trace.logical_block_count);

    std::vector<std::uint64_t> orbit_universe;
    std::uint64_t previous_orbit_id = 0U;
    bool have_previous_orbit = false;
    for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
      if (have_previous_orbit &&
          orbit.orbit_id <= previous_orbit_id) {
        throw std::invalid_argument(
            "semantic orbit identifiers must be strictly increasing");
      }
      previous_orbit_id = orbit.orbit_id;
      have_previous_orbit = true;
      if (orbit.logical_block_ids.empty()) {
        throw std::invalid_argument(
            "semantic orbit must contain at least one block");
      }
      ValidateSortedSupport(orbit.logical_block_ids,
                            trace.logical_block_count,
                            "semantic orbit members");
      orbit_universe.insert(orbit_universe.end(),
                            orbit.logical_block_ids.begin(),
                            orbit.logical_block_ids.end());
    }
    std::sort(orbit_universe.begin(), orbit_universe.end());
    if (std::adjacent_find(orbit_universe.begin(),
                           orbit_universe.end()) !=
        orbit_universe.end()) {
      throw std::invalid_argument(
          "logical blocks must occur in exactly one orbit per epoch");
    }
    for (const std::uint64_t block : epoch.input_support) {
      if (!std::binary_search(orbit_universe.begin(),
                              orbit_universe.end(), block)) {
        throw std::invalid_argument(
            "input support block is absent from epoch orbit geometry");
      }
    }
    for (const std::uint64_t block : epoch.output_support) {
      if (!std::binary_search(orbit_universe.begin(),
                              orbit_universe.end(), block)) {
        throw std::invalid_argument(
            "output support block is absent from epoch orbit geometry");
      }
    }
    if (epoch_position != 0U &&
        trace.epochs[epoch_position - 1U].output_support !=
            epoch.input_support) {
      throw std::invalid_argument(
          "semantic support is discontinuous between epochs");
    }
  }
}

void ValidateOptions(const OrbitPolicyOptions& options) {
  static_cast<void>(TopologyKindCode(options.topology_kind));
  if (options.fallback_density_denominator == 0U ||
      options.fallback_density_numerator >
          options.fallback_density_denominator) {
    throw std::invalid_argument(
        "fallback density must be a fraction in [0, 1]");
  }
}

[[nodiscard]] std::string ComputePolicyDigest(
    OrbitPolicyMode mode, const OrbitPolicyOptions& options) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-configuration-v2";
  hasher.AddString(kDomain, "policy digest domain");
  hasher.AddUint64(PolicyModeCode(mode));
  hasher.AddSize(options.certified_lookahead_epochs,
                 "certified lookahead bound");
  hasher.AddUint64(TopologyKindCode(options.topology_kind));
  hasher.AddUint64(options.uniform_remote_distance_cost);
  hasher.AddUint64(options.ring_hop_distance_cost);
  hasher.AddUint64(
      options.hierarchy_intra_group_distance_cost);
  hasher.AddUint64(
      options.hierarchy_inter_group_distance_cost);
  hasher.AddBool(options.fallback_density_guard_enabled);
  hasher.AddUint64(options.fallback_density_numerator);
  hasher.AddUint64(options.fallback_density_denominator);
  hasher.AddUint64(options.fallback_routed_byte_weight);
  hasher.AddUint64(options.fallback_message_weight);
  hasher.AddUint64(options.fallback_migration_byte_weight);
  hasher.AddUint64(options.fallback_rank_imbalance_weight);
  hasher.AddUint64(options.fallback_metadata_byte_weight);
  hasher.AddUint64(options.fallback_conversion_byte_weight);
  hasher.AddUint64(options.fallback_minimum_savings);
  hasher.AddUint64(options.metadata_bytes_per_block);
  hasher.AddUint64(options.metadata_bytes_per_orbit);
  hasher.AddUint64(options.controller_base_time_ns);
  hasher.AddUint64(options.controller_time_per_orbit_ns);
  hasher.AddUint64(
      options.controller_time_per_lookahead_orbit_ns);
  return hasher.Finish("fnv1a64-orbit-policy-v2:");
}

[[nodiscard]] bool Contains(
    const std::vector<std::uint64_t>& sorted_values,
    std::uint64_t value) {
  return std::binary_search(sorted_values.begin(),
                            sorted_values.end(), value);
}

[[nodiscard]] std::uint32_t SparseStaticOwner(
    std::uint64_t block, std::uint32_t rank_count) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-static-sparse-logical-block-owner-v1";
  hasher.AddString(kDomain, "static sparse mapping domain");
  hasher.AddUint64(block);
  return static_cast<std::uint32_t>(
      hasher.value() % static_cast<std::uint64_t>(rank_count));
}

[[nodiscard]] std::uint32_t DenseRangeOwner(
    std::uint64_t block, std::uint64_t logical_block_count,
    std::uint32_t rank_count) {
  const std::uint64_t ranks = rank_count;
  const std::uint64_t base = logical_block_count / ranks;
  const std::uint64_t extra = logical_block_count % ranks;
  if (extra == 0U) {
    if (base == 0U) {
      throw std::logic_error("invalid dense range partition");
    }
    return static_cast<std::uint32_t>(block / base);
  }
  const std::uint64_t large_partition_size = base + 1U;
  // This product is mathematically at most logical_block_count.
  const std::uint64_t large_region =
      large_partition_size * extra;
  if (block < large_region) {
    return static_cast<std::uint32_t>(
        block / large_partition_size);
  }
  if (base == 0U) {
    throw std::logic_error("invalid dense range partition");
  }
  return static_cast<std::uint32_t>(
      extra + ((block - large_region) / base));
}

[[nodiscard]] std::uint32_t TopologyBlindOwner(
    std::string_view gate_digest, std::uint64_t orbit_id,
    std::uint32_t rank_count) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-topology-blind-orbit-owner-v1";
  hasher.AddString(kDomain, "topology-blind owner domain");
  hasher.AddString(gate_digest, "topology-blind gate digest");
  hasher.AddUint64(orbit_id);
  return static_cast<std::uint32_t>(
      hasher.value() % static_cast<std::uint64_t>(rank_count));
}

[[nodiscard]] OwnershipMap InitialOwnership(
    const std::vector<std::uint64_t>& support,
    std::uint32_t rank_count) {
  OwnershipMap ownership;
  for (const std::uint64_t block : support) {
    ownership.emplace(block, SparseStaticOwner(block, rank_count));
  }
  return ownership;
}

[[nodiscard]] std::string OwnershipDigest(
    const OwnershipMap& ownership, bool dense) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-ownership-v1";
  hasher.AddString(kDomain, "ownership digest domain");
  hasher.AddBool(dense);
  hasher.AddSize(ownership.size(), "ownership entry count");
  for (const auto& [block, rank] : ownership) {
    hasher.AddUint64(block);
    hasher.AddUint64(rank);
  }
  return hasher.Finish("fnv1a64-orbit-ownership-v1:");
}

[[nodiscard]] std::uint32_t OwnerOf(
    const OwnershipMap& ownership, std::uint64_t block,
    std::uint32_t rank_count) {
  const auto found = ownership.find(block);
  if (found != ownership.end()) {
    return found->second;
  }
  return SparseStaticOwner(block, rank_count);
}

[[nodiscard]] std::uint64_t TopologyDistanceCost(
    std::uint32_t source, std::uint32_t destination,
    std::uint32_t rank_count,
    const OrbitPolicyOptions& options) {
  if (source >= rank_count || destination >= rank_count) {
    throw std::logic_error(
        "topology distance received an out-of-range rank");
  }
  if (source == destination) {
    return 0U;
  }
  switch (options.topology_kind) {
    case OrbitPolicyTopologyKind::kUniform:
      return options.uniform_remote_distance_cost;
    case OrbitPolicyTopologyKind::kRing: {
      const std::uint64_t source64 = source;
      const std::uint64_t destination64 = destination;
      const std::uint64_t direct =
          source64 > destination64
              ? source64 - destination64
              : destination64 - source64;
      const std::uint64_t wrap =
          static_cast<std::uint64_t>(rank_count) - direct;
      return CheckedMultiply(
          std::min(direct, wrap),
          options.ring_hop_distance_cost,
          "ring topology distance cost");
    }
    case OrbitPolicyTopologyKind::kTwoGroupHierarchy: {
      const std::uint32_t group_boundary =
          (rank_count / 2U) + (rank_count % 2U);
      const bool source_first_group = source < group_boundary;
      const bool destination_first_group =
          destination < group_boundary;
      return source_first_group == destination_first_group
                 ? options.hierarchy_intra_group_distance_cost
                 : options.hierarchy_inter_group_distance_cost;
    }
  }
  throw std::invalid_argument("invalid orbit policy topology");
}

// Compare n1/d1 and n2/d2 exactly without cross multiplication. Continued
// fraction inversion reverses ordering at each iteration.
[[nodiscard]] int CompareFractions(std::uint64_t n1,
                                   std::uint64_t d1,
                                   std::uint64_t n2,
                                   std::uint64_t d2) {
  bool reversed = false;
  while (true) {
    const std::uint64_t q1 = n1 / d1;
    const std::uint64_t q2 = n2 / d2;
    if (q1 != q2) {
      const int direct = q1 < q2 ? -1 : 1;
      return reversed ? -direct : direct;
    }
    const std::uint64_t r1 = n1 % d1;
    const std::uint64_t r2 = n2 % d2;
    if (r1 == 0U || r2 == 0U) {
      if (r1 == r2) {
        return 0;
      }
      const int direct = r1 == 0U ? -1 : 1;
      return reversed ? -direct : direct;
    }
    n1 = d1;
    d1 = r1;
    n2 = d2;
    d2 = r2;
    reversed = !reversed;
  }
}

[[nodiscard]] bool FallbackThresholdReached(
    std::size_t active_blocks, std::uint64_t logical_block_count,
    const OrbitPolicyOptions& options) {
  return CompareFractions(
             SizeToUint64(active_blocks,
                          "fallback active block count"),
             logical_block_count,
             options.fallback_density_numerator,
             options.fallback_density_denominator) >= 0;
}

void AddTo(std::uint64_t& destination, std::uint64_t value,
           std::string_view field) {
  destination = CheckedAdd(destination, value, field);
}

void ChargeBlocks(std::uint64_t& byte_counter,
                  std::uint64_t& message_counter,
                  std::uint64_t block_count,
                  std::uint64_t block_bytes,
                  std::string_view byte_field,
                  std::string_view message_field) {
  AddTo(byte_counter,
        CheckedMultiply(block_count, block_bytes, byte_field),
        byte_field);
  AddTo(message_counter, block_count, message_field);
}

struct DenseStaticExchange {
  std::uint64_t routed_bytes{};
  std::uint64_t messages{};
};

[[nodiscard]] bool ExternalMaskCrossesDenseRange(
    std::uint64_t external_target_mask,
    std::uint64_t logical_block_count,
    std::uint32_t rank_count) {
  if (external_target_mask == 0U || rank_count <= 1U) {
    return false;
  }
  const std::uint64_t ranks = rank_count;
  const std::uint64_t base = logical_block_count / ranks;
  const std::uint64_t extra = logical_block_count % ranks;
  std::uint64_t boundary = 0U;
  for (std::uint32_t rank = 0U; rank + 1U < rank_count; ++rank) {
    const std::uint64_t shard_size =
        base + (static_cast<std::uint64_t>(rank) < extra ? 1U : 0U);
    boundary = CheckedAdd(boundary, shard_size,
                          "dense range boundary");
    for (unsigned bit = 0U;
         bit < std::numeric_limits<std::uint64_t>::digits; ++bit) {
      const std::uint64_t bit_mask = std::uint64_t{1} << bit;
      if ((external_target_mask & bit_mask) == 0U) {
        continue;
      }
      if (bit ==
          std::numeric_limits<std::uint64_t>::digits - 1U) {
        return true;
      }
      const std::uint64_t cycle = bit_mask << 1U;
      if ((boundary % cycle) != 0U) {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] DenseStaticExchange ComputeDenseStaticExchange(
    const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch) {
  // A diagonal gate never exchanges amplitudes even when it names external
  // qubits. Every other class is conservatively charged from the gate-derived
  // block-orbit mask alone; sparse support and active-orbit materialization
  // cannot shrink this denominator.
  if (epoch.semantic_class == GateSemanticClass::kDiagonal ||
      !ExternalMaskCrossesDenseRange(
          epoch.external_target_mask, trace.logical_block_count,
          trace.rank_count)) {
    return {};
  }

  DenseStaticExchange exchange;
  // A range-crossing dense gate is modeled as one aggregate pair exchange:
  // every logical block payload is sent exactly once across the collection
  // of rank pairs. This is a conservative full-universe denominator, not a
  // sum over the sparse trace's materialized active orbits. Each non-empty
  // contiguous rank range emits one coalesced message.
  exchange.routed_bytes = CheckedMultiply(
      trace.logical_block_count, trace.block_bytes,
      "dense-static full-state exchange bytes");
  exchange.messages = trace.rank_count;
  return exchange;
}

void FinalizeCost(OrbitPolicyCost& cost) {
  cost.communication_bytes = CheckedAdd(
      CheckedAdd(
          CheckedAdd(cost.routed_bytes, cost.migration_bytes,
                     "communication byte identity"),
          cost.replica_bytes, "communication byte identity"),
      cost.sparse_to_dense_conversion_bytes,
      "communication byte identity");
  cost.total_charged_bytes =
      CheckedAdd(cost.communication_bytes, cost.metadata_bytes,
                 "total charged byte identity");
  cost.total_charged_time_ns = CheckedAdd(
      CheckedAdd(cost.local_kernel_time_ns,
                 cost.controller_time_ns,
                 "total charged time identity"),
      cost.rank_imbalance_time_ns,
      "total charged time identity");
}

void ValidateCostIdentity(const OrbitPolicyCost& cost) {
  OrbitPolicyCost canonical = cost;
  canonical.communication_bytes = 0U;
  canonical.total_charged_bytes = 0U;
  canonical.total_charged_time_ns = 0U;
  FinalizeCost(canonical);
  if (canonical.communication_bytes != cost.communication_bytes ||
      canonical.total_charged_bytes != cost.total_charged_bytes ||
      canonical.total_charged_time_ns !=
          cost.total_charged_time_ns) {
    throw std::invalid_argument(
        "orbit policy cost violates an accounting identity");
  }
}

void AddCost(OrbitPolicyCost& total,
             const OrbitPolicyCost& epoch) {
  AddTo(total.routed_bytes, epoch.routed_bytes,
        "aggregate routed bytes");
  AddTo(total.messages, epoch.messages, "aggregate messages");
  AddTo(total.migration_bytes, epoch.migration_bytes,
        "aggregate migration bytes");
  AddTo(total.migration_count, epoch.migration_count,
        "aggregate migration count");
  AddTo(total.replica_bytes, epoch.replica_bytes,
        "aggregate replica bytes");
  AddTo(total.dense_static_equivalent_bytes,
        epoch.dense_static_equivalent_bytes,
        "aggregate dense-static equivalent bytes");
  AddTo(total.rank_imbalance_time_ns,
        epoch.rank_imbalance_time_ns,
        "aggregate rank imbalance time");
  AddTo(total.metadata_bytes, epoch.metadata_bytes,
        "aggregate metadata bytes");
  AddTo(total.controller_time_ns, epoch.controller_time_ns,
        "aggregate controller time");
  AddTo(total.local_kernel_time_ns, epoch.local_kernel_time_ns,
        "aggregate local kernel time");
  AddTo(total.sparse_to_dense_conversion_bytes,
        epoch.sparse_to_dense_conversion_bytes,
        "aggregate conversion bytes");
  total.sparse_to_dense_simultaneous_peak_bytes = std::max(
      total.sparse_to_dense_simultaneous_peak_bytes,
      epoch.sparse_to_dense_simultaneous_peak_bytes);
}

[[nodiscard]] std::size_t LookaheadEpochCount(
    const SealedOrbitSemanticTrace& trace, std::size_t epoch_position,
    std::size_t lookahead_bound) noexcept {
  const std::size_t remaining =
      trace.epochs.size() - epoch_position - 1U;
  return std::min(remaining, lookahead_bound);
}

[[nodiscard]] std::size_t StructuralOrbitCount(
    const std::vector<std::uint64_t>& support,
    std::uint64_t external_target_mask) {
  std::set<std::uint64_t> bases;
  for (const std::uint64_t block : support) {
    bases.insert(block & ~external_target_mask);
  }
  return bases.size();
}

[[nodiscard]] std::vector<LogicalBlockOrbitTrace>
BuildStructuralOrbits(
    const std::vector<std::uint64_t>& support,
    std::uint64_t external_target_mask,
    std::uint64_t logical_block_count) {
  std::set<std::uint64_t> bases;
  for (const std::uint64_t block : support) {
    bases.insert(block & ~external_target_mask);
  }

  const std::uint64_t members_per_orbit =
      CompleteOrbitMemberCount(external_target_mask);
  if (members_per_orbit >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "structural orbit exceeds addressable memory");
  }
  std::vector<LogicalBlockOrbitTrace> orbits;
  orbits.reserve(bases.size());
  for (const std::uint64_t base : bases) {
    LogicalBlockOrbitTrace orbit;
    orbit.orbit_id = base;
    orbit.logical_block_ids.reserve(
        static_cast<std::size_t>(members_per_orbit));
    std::uint64_t subset = external_target_mask;
    while (true) {
      const std::uint64_t member = base | subset;
      if (member >= logical_block_count) {
        throw std::invalid_argument(
            "gate-derived structural orbit exceeds logical block space");
      }
      orbit.logical_block_ids.push_back(member);
      if (subset == 0U) {
        break;
      }
      subset = (subset - 1U) & external_target_mask;
    }
    std::sort(orbit.logical_block_ids.begin(),
              orbit.logical_block_ids.end());
    orbits.push_back(std::move(orbit));
  }
  return orbits;
}

[[nodiscard]] std::vector<std::uint64_t>
StructuralOutputSupport(
    const std::vector<std::uint64_t>& input_support,
    GateSemanticClass semantic_class,
    std::uint64_t external_target_mask,
    std::uint64_t logical_block_count) {
  if (semantic_class == GateSemanticClass::kDiagonal ||
      semantic_class == GateSemanticClass::kMonomial ||
      external_target_mask == 0U) {
    // A monomial gate preserves support cardinality. Its exact permutation is
    // not recoverable from the orbit mask alone, so the predictor carries
    // current logical identities forward as a deterministic, support-blind
    // proxy rather than inflating the support to a mixing closure.
    return input_support;
  }
  const std::vector<LogicalBlockOrbitTrace> orbits =
      BuildStructuralOrbits(input_support, external_target_mask,
                            logical_block_count);
  std::vector<std::uint64_t> output;
  const std::uint64_t member_count = CheckedMultiply(
      SizeToUint64(orbits.size(), "structural orbit count"),
      CompleteOrbitMemberCount(external_target_mask),
      "structural support closure cardinality");
  if (member_count >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "structural support closure exceeds addressable memory");
  }
  output.reserve(static_cast<std::size_t>(member_count));
  for (const LogicalBlockOrbitTrace& orbit : orbits) {
    output.insert(output.end(), orbit.logical_block_ids.begin(),
                  orbit.logical_block_ids.end());
  }
  std::sort(output.begin(), output.end());
  return output;
}

[[nodiscard]] std::size_t CountLookaheadOrbits(
    const SealedOrbitSemanticTrace& trace, std::size_t epoch_position,
    std::size_t lookahead_epochs) {
  const OrbitSemanticEpochTrace& current =
      trace.epochs[epoch_position];
  std::vector<std::uint64_t> predicted_support =
      StructuralOutputSupport(
          current.input_support, current.semantic_class,
          current.external_target_mask, trace.logical_block_count);
  std::size_t count = 0U;
  for (std::size_t offset = 1U; offset <= lookahead_epochs;
       ++offset) {
    const OrbitSemanticEpochTrace& future =
        trace.epochs[epoch_position + offset];
    const std::size_t future_count = StructuralOrbitCount(
        predicted_support, future.external_target_mask);
    if (future_count >
        std::numeric_limits<std::size_t>::max() - count) {
      throw std::overflow_error("lookahead orbit count overflow");
    }
    count += future_count;
    predicted_support = StructuralOutputSupport(
        predicted_support, future.semantic_class,
        future.external_target_mask, trace.logical_block_count);
  }
  return count;
}

[[nodiscard]] std::vector<std::uint32_t> ChooseCertifiedOwners(
    const SealedOrbitSemanticTrace& trace, std::size_t epoch_position,
    const OwnershipMap& ownership,
    const OrbitPolicyOptions& options,
    std::vector<std::uint64_t>& rank_loads,
    std::vector<std::uint64_t>& selected_topology_costs) {
  const OrbitSemanticEpochTrace& epoch =
      trace.epochs[epoch_position];
  const std::size_t lookahead_epochs = LookaheadEpochCount(
      trace, epoch_position, options.certified_lookahead_epochs);
  std::vector<std::uint32_t> selected;
  selected.reserve(epoch.orbits.size());
  selected_topology_costs.clear();
  selected_topology_costs.reserve(epoch.orbits.size());

  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    std::vector<std::uint64_t> topology_cost(trace.rank_count, 0U);
    std::vector<std::uint64_t> resident_score(trace.rank_count, 0U);
    std::vector<std::uint64_t> future_score(trace.rank_count, 0U);
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if (!Contains(epoch.input_support, block)) {
        continue;
      }
      const std::uint32_t rank =
          OwnerOf(ownership, block, trace.rank_count);
      AddTo(resident_score[rank], 1U,
            "certified resident score");
      for (std::uint32_t candidate = 0U;
           candidate < trace.rank_count; ++candidate) {
        AddTo(topology_cost[candidate],
              TopologyDistanceCost(rank, candidate,
                                   trace.rank_count, options),
              "certified topology score");
      }
    }

    // Future affinity is computed only from currently committed blocks and
    // gate-derived masks. Future active-orbit lists and realized support are
    // execution results and are deliberately inaccessible here.
    for (std::size_t offset = 1U; offset <= lookahead_epochs;
         ++offset) {
      const OrbitSemanticEpochTrace& future =
          trace.epochs[epoch_position + offset];
      if (future.semantic_class == GateSemanticClass::kDiagonal ||
          future.external_target_mask == 0U) {
        continue;
      }
      for (const std::uint64_t block : orbit.logical_block_ids) {
        if (!Contains(epoch.input_support, block)) {
          continue;
        }
        const std::uint64_t future_base =
            block & ~future.external_target_mask;
        for (const std::uint64_t peer : epoch.input_support) {
          if ((peer & ~future.external_target_mask) != future_base) {
            continue;
          }
          const std::uint32_t rank =
              OwnerOf(ownership, peer, trace.rank_count);
          AddTo(future_score[rank], 1U,
                "certified future-geometry score");
        }
      }
    }

    std::uint32_t best = 0U;
    for (std::uint32_t rank = 1U; rank < trace.rank_count;
         ++rank) {
      if (topology_cost[rank] < topology_cost[best] ||
          (topology_cost[rank] == topology_cost[best] &&
           resident_score[rank] > resident_score[best]) ||
          (topology_cost[rank] == topology_cost[best] &&
           resident_score[rank] == resident_score[best] &&
           future_score[rank] > future_score[best]) ||
          (topology_cost[rank] == topology_cost[best] &&
           resident_score[rank] == resident_score[best] &&
           future_score[rank] == future_score[best] &&
           rank_loads[rank] < rank_loads[best])) {
        best = rank;
      }
    }
    selected.push_back(best);
    selected_topology_costs.push_back(topology_cost[best]);
    AddTo(rank_loads[best],
          SizeToUint64(orbit.logical_block_ids.size(),
                       "certified orbit work units"),
          "certified rank geometry load");
  }
  return selected;
}

[[nodiscard]] std::vector<std::uint32_t>
ChooseStructuralCertifiedOwners(
    const std::vector<LogicalBlockOrbitTrace>& orbits,
    const std::vector<std::uint64_t>& input_support,
    const OwnershipMap& ownership, std::uint32_t rank_count,
    const OrbitPolicyOptions& options) {
  std::vector<std::uint64_t> rank_loads(rank_count, 0U);
  std::vector<std::uint32_t> selected;
  selected.reserve(orbits.size());
  for (const LogicalBlockOrbitTrace& orbit : orbits) {
    std::vector<std::uint64_t> topology_cost(rank_count, 0U);
    std::vector<std::uint64_t> resident_score(rank_count, 0U);
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if (!Contains(input_support, block)) {
        continue;
      }
      const std::uint32_t owner =
          OwnerOf(ownership, block, rank_count);
      AddTo(resident_score[owner], 1U,
            "structural predictor resident score");
      for (std::uint32_t candidate = 0U; candidate < rank_count;
           ++candidate) {
        AddTo(topology_cost[candidate],
              TopologyDistanceCost(owner, candidate, rank_count,
                                   options),
              "structural predictor topology score");
      }
    }
    std::uint32_t best = 0U;
    for (std::uint32_t rank = 1U; rank < rank_count; ++rank) {
      if (topology_cost[rank] < topology_cost[best] ||
          (topology_cost[rank] == topology_cost[best] &&
           resident_score[rank] > resident_score[best]) ||
          (topology_cost[rank] == topology_cost[best] &&
           resident_score[rank] == resident_score[best] &&
           rank_loads[rank] < rank_loads[best])) {
        best = rank;
      }
    }
    selected.push_back(best);
    AddTo(rank_loads[best],
          SizeToUint64(orbit.logical_block_ids.size(),
                       "structural predictor orbit work"),
          "structural predictor rank load");
  }
  return selected;
}

[[nodiscard]] std::vector<std::uint32_t> ChooseSimpleOwners(
    const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch, OrbitPolicyMode mode,
    std::vector<std::uint64_t>& rank_loads) {
  std::vector<std::uint32_t> selected;
  selected.reserve(epoch.orbits.size());
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    std::uint32_t owner = 0U;
    switch (mode) {
      case OrbitPolicyMode::kDenseStaticRangePartition:
        owner = DenseRangeOwner(orbit.logical_block_ids.front(),
                                trace.logical_block_count,
                                trace.rank_count);
        break;
      case OrbitPolicyMode::kStaticSparseOwner:
        owner = SparseStaticOwner(orbit.logical_block_ids.front(),
                                  trace.rank_count);
        break;
      case OrbitPolicyMode::kFullReplicaSparse:
      case OrbitPolicyMode::kTopologyBlindActiveRouting:
        owner = TopologyBlindOwner(epoch.gate_semantic_digest,
                                   orbit.orbit_id,
                                   trace.rank_count);
        break;
      case OrbitPolicyMode::kCertifiedOrbitOwnership:
      case OrbitPolicyMode::kSparseToDenseFallback:
        throw std::logic_error(
            "certified policy requires the bounded controller");
    }
    selected.push_back(owner);
    AddTo(rank_loads[owner], orbit.local_kernel_time_ns,
          "rank kernel load");
  }
  return selected;
}

void ChargeController(
    OrbitPolicyCost& cost, const OrbitPolicyOptions& options,
    std::size_t orbit_count, std::size_t lookahead_orbit_count) {
  cost.controller_time_ns = options.controller_base_time_ns;
  AddTo(cost.controller_time_ns,
        CheckedMultiply(
            SizeToUint64(orbit_count, "controller orbit count"),
            options.controller_time_per_orbit_ns,
            "controller current-orbit time"),
        "controller time");
  AddTo(cost.controller_time_ns,
        CheckedMultiply(
            SizeToUint64(lookahead_orbit_count,
                         "controller lookahead orbit count"),
            options.controller_time_per_lookahead_orbit_ns,
            "controller lookahead time"),
        "controller time");
}

void ChargeMetadata(OrbitPolicyCost& cost,
                    const OrbitSemanticEpochTrace& epoch,
                    OrbitPolicyMode effective_mode,
                    std::uint32_t rank_count,
                    const OrbitPolicyOptions& options) {
  std::uint64_t block_entries = 0U;
  std::uint64_t orbit_entries = 0U;
  if (effective_mode !=
      OrbitPolicyMode::kDenseStaticRangePartition) {
    block_entries = CheckedAdd(
        SizeToUint64(epoch.input_support.size(),
                     "metadata input support size"),
        SizeToUint64(epoch.output_support.size(),
                     "metadata output support size"),
        "metadata block entry count");
    if (effective_mode == OrbitPolicyMode::kFullReplicaSparse) {
      block_entries = CheckedMultiply(
          block_entries, rank_count,
          "full-replica metadata entry count");
    }
    orbit_entries =
        SizeToUint64(epoch.orbits.size(), "metadata orbit count");
  }
  const std::uint64_t block_metadata = CheckedMultiply(
      block_entries, options.metadata_bytes_per_block,
      "block metadata bytes");
  const std::uint64_t orbit_metadata = CheckedMultiply(
      orbit_entries,
      options.metadata_bytes_per_orbit, "orbit metadata bytes");
  cost.metadata_bytes = CheckedAdd(
      block_metadata, orbit_metadata, "metadata bytes");
}

void ChargeDenseStatic(
    OrbitPolicyCost& cost,
    const DenseStaticExchange& exchange) {
  cost.routed_bytes = exchange.routed_bytes;
  cost.messages = exchange.messages;
}

void ChargeStaticSparse(
    OrbitPolicyCost& cost, const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint32_t>& orbit_owners,
    OwnershipMap& next_ownership) {
  if (epoch.semantic_class == GateSemanticClass::kDiagonal) {
    for (const std::uint64_t block : epoch.output_support) {
      next_ownership.emplace(
          block, SparseStaticOwner(block, trace.rank_count));
    }
    return;
  }
  for (std::size_t index = 0U; index < epoch.orbits.size();
       ++index) {
    const LogicalBlockOrbitTrace& orbit = epoch.orbits[index];
    const std::uint32_t executor = orbit_owners[index];
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if (Contains(epoch.input_support, block) &&
          SparseStaticOwner(block, trace.rank_count) != executor) {
        ChargeBlocks(cost.routed_bytes, cost.messages, 1U,
                     trace.block_bytes, "static sparse routed bytes",
                     "static sparse messages");
      }
      if (Contains(epoch.output_support, block)) {
        const std::uint32_t owner =
            SparseStaticOwner(block, trace.rank_count);
        next_ownership.emplace(block, owner);
        if (owner != executor) {
          ChargeBlocks(cost.routed_bytes, cost.messages, 1U,
                       trace.block_bytes,
                       "static sparse routed bytes",
                       "static sparse messages");
        }
      }
    }
  }
}

void ChargeTopologyBlind(
    OrbitPolicyCost& cost, const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint32_t>& orbit_owners,
    const OwnershipMap& ownership, OwnershipMap& next_ownership) {
  if (epoch.semantic_class == GateSemanticClass::kDiagonal) {
    for (const std::uint64_t block : epoch.output_support) {
      next_ownership.emplace(
          block, OwnerOf(ownership, block, trace.rank_count));
    }
    return;
  }
  for (std::size_t index = 0U; index < epoch.orbits.size();
       ++index) {
    const LogicalBlockOrbitTrace& orbit = epoch.orbits[index];
    const std::uint32_t executor = orbit_owners[index];
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if (Contains(epoch.input_support, block) &&
          OwnerOf(ownership, block, trace.rank_count) != executor) {
        ChargeBlocks(cost.routed_bytes, cost.messages, 1U,
                     trace.block_bytes,
                     "topology-blind routed bytes",
                     "topology-blind messages");
      }
      if (Contains(epoch.output_support, block)) {
        const std::uint32_t owner =
            OwnerOf(ownership, block, trace.rank_count);
        next_ownership.emplace(block, owner);
        if (owner != executor) {
          ChargeBlocks(cost.routed_bytes, cost.messages, 1U,
                       trace.block_bytes,
                       "topology-blind routed bytes",
                       "topology-blind messages");
        }
      }
    }
  }
}

void ChargeCertified(
    OrbitPolicyCost& cost, const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint32_t>& orbit_owners,
    const OwnershipMap& ownership, OwnershipMap& next_ownership) {
  if (epoch.semantic_class == GateSemanticClass::kDiagonal) {
    for (const std::uint64_t block : epoch.output_support) {
      next_ownership.emplace(
          block, OwnerOf(ownership, block, trace.rank_count));
    }
    return;
  }
  for (std::size_t index = 0U; index < epoch.orbits.size();
       ++index) {
    const LogicalBlockOrbitTrace& orbit = epoch.orbits[index];
    const std::uint32_t executor = orbit_owners[index];
    for (const std::uint64_t block : orbit.logical_block_ids) {
      if (Contains(epoch.input_support, block) &&
          OwnerOf(ownership, block, trace.rank_count) != executor) {
        ChargeBlocks(cost.migration_bytes, cost.messages, 1U,
                     trace.block_bytes,
                     "certified migration bytes",
                     "certified migration messages");
        AddTo(cost.migration_count, 1U,
              "certified migration count");
      }
      if (Contains(epoch.output_support, block)) {
        next_ownership.emplace(block, executor);
      }
    }
  }
}

void ChargeReplica(
    OrbitPolicyCost& cost, const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch, bool first_epoch,
    OwnershipMap& next_ownership) {
  const std::uint64_t peers =
      static_cast<std::uint64_t>(trace.rank_count - 1U);
  std::uint64_t replicated_blocks =
      CheckedMultiply(
          SizeToUint64(epoch.output_support.size(),
                       "replica output support size"),
          peers, "replica output copy count");
  if (first_epoch) {
    replicated_blocks = CheckedAdd(
        replicated_blocks,
        CheckedMultiply(
            SizeToUint64(epoch.input_support.size(),
                         "replica initial support size"),
            peers, "replica initial copy count"),
        "replica copy count");
  }
  ChargeBlocks(cost.replica_bytes, cost.messages,
               replicated_blocks, trace.block_bytes,
               "replica payload bytes", "replica messages");
  for (const std::uint64_t block : epoch.output_support) {
    next_ownership.emplace(
        block, SparseStaticOwner(block, trace.rank_count));
  }
}

void ChargeConversion(OrbitPolicyCost& cost,
                      const SealedOrbitSemanticTrace& trace,
                      const OrbitSemanticEpochTrace& epoch) {
  const std::uint64_t sparse_bytes = CheckedMultiply(
      SizeToUint64(epoch.input_support.size(),
                   "conversion active block count"),
      trace.block_bytes, "conversion sparse bytes");
  const std::uint64_t dense_bytes = CheckedMultiply(
      trace.logical_block_count, trace.block_bytes,
      "conversion dense bytes");
  cost.sparse_to_dense_conversion_bytes = CheckedAdd(
      sparse_bytes, dense_bytes, "conversion traffic bytes");
  cost.sparse_to_dense_simultaneous_peak_bytes = CheckedAdd(
      sparse_bytes, dense_bytes, "conversion simultaneous peak");
}

[[nodiscard]] std::uint64_t RankImbalanceUnits(
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint32_t>& orbit_owners,
    std::uint32_t rank_count) {
  if (orbit_owners.size() != epoch.orbits.size()) {
    throw std::logic_error(
        "rank-imbalance owner/orbit cardinality mismatch");
  }
  std::vector<std::uint64_t> loads(rank_count, 0U);
  for (std::size_t index = 0U; index < epoch.orbits.size();
       ++index) {
    const std::uint32_t owner = orbit_owners[index];
    if (owner >= rank_count) {
      throw std::logic_error(
          "rank-imbalance owner is out of range");
    }
    AddTo(loads[owner],
          SizeToUint64(
              epoch.orbits[index].logical_block_ids.size(),
              "rank-imbalance orbit work units"),
          "rank-imbalance geometry load");
  }
  const auto [minimum, maximum] =
      std::minmax_element(loads.begin(), loads.end());
  return *maximum - *minimum;
}

[[nodiscard]] std::vector<std::uint64_t> RankTimeLoads(
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint32_t>& orbit_owners,
    std::uint32_t rank_count) {
  if (orbit_owners.size() != epoch.orbits.size()) {
    throw std::logic_error(
        "rank-time owner/orbit cardinality mismatch");
  }
  std::vector<std::uint64_t> loads(rank_count, 0U);
  for (std::size_t index = 0U; index < epoch.orbits.size();
       ++index) {
    const std::uint32_t owner = orbit_owners[index];
    if (owner >= rank_count) {
      throw std::logic_error("rank-time owner is out of range");
    }
    AddTo(loads[owner], epoch.orbits[index].local_kernel_time_ns,
          "rank kernel time");
  }
  return loads;
}

void FinalizePredictedCost(
    OrbitPolicyPredictedCost& cost,
    const OrbitPolicyOptions& options) {
  cost.routed_cost = CheckedMultiply(
      cost.routed_bytes, options.fallback_routed_byte_weight,
      "predicted routed-byte cost");
  cost.message_cost = CheckedMultiply(
      cost.messages, options.fallback_message_weight,
      "predicted message cost");
  cost.migration_cost = CheckedMultiply(
      cost.migration_bytes,
      options.fallback_migration_byte_weight,
      "predicted migration-byte cost");
  cost.rank_imbalance_cost = CheckedMultiply(
      cost.rank_imbalance_units,
      options.fallback_rank_imbalance_weight,
      "predicted rank-imbalance cost");
  cost.metadata_cost = CheckedMultiply(
      cost.metadata_bytes, options.fallback_metadata_byte_weight,
      "predicted metadata cost");
  cost.conversion_cost = CheckedMultiply(
      cost.conversion_bytes,
      options.fallback_conversion_byte_weight,
      "predicted conversion cost");
  cost.total_cost = CheckedAdd(
      CheckedAdd(
          CheckedAdd(cost.routed_cost, cost.message_cost,
                     "predicted total cost"),
          cost.migration_cost, "predicted total cost"),
      CheckedAdd(
          CheckedAdd(cost.rank_imbalance_cost,
                     cost.metadata_cost,
                     "predicted total cost"),
          cost.conversion_cost, "predicted total cost"),
      "predicted total cost");
}

[[nodiscard]] OrbitPolicyPredictedCost PredictSparseSuffixCost(
    const SealedOrbitSemanticTrace& trace,
    std::size_t epoch_position, std::size_t future_epochs,
    const OwnershipMap& committed_ownership,
    const std::vector<std::uint32_t>& current_orbit_owners,
    const OrbitPolicyOptions& options) {
  OrbitPolicyPredictedCost cost;
  const OrbitSemanticEpochTrace& current =
      trace.epochs[epoch_position];
  if (current_orbit_owners.size() != current.orbits.size()) {
    throw std::logic_error(
        "sparse prediction owner/orbit cardinality mismatch");
  }

  std::map<std::uint64_t, std::uint32_t> current_owner_by_base;
  for (std::size_t index = 0U; index < current.orbits.size();
       ++index) {
    const std::uint64_t base =
        current.orbits[index].logical_block_ids.front() &
        ~current.external_target_mask;
    const auto [iterator, inserted] =
        current_owner_by_base.emplace(base,
                                      current_orbit_owners[index]);
    static_cast<void>(iterator);
    if (!inserted) {
      throw std::logic_error(
          "current semantic trace contains duplicate orbit bases");
    }
  }

  std::vector<std::uint64_t> predicted_support =
      current.input_support;
  OwnershipMap predicted_ownership = committed_ownership;
  const std::size_t epoch_count = future_epochs + 1U;
  for (std::size_t offset = 0U; offset < epoch_count; ++offset) {
    const OrbitSemanticEpochTrace& visible =
        trace.epochs[epoch_position + offset];
    std::vector<LogicalBlockOrbitTrace> structural_orbits =
        BuildStructuralOrbits(predicted_support,
                              visible.external_target_mask,
                              trace.logical_block_count);
    std::vector<std::uint32_t> orbit_owners;
    if (offset == 0U) {
      orbit_owners.reserve(structural_orbits.size());
      for (const LogicalBlockOrbitTrace& orbit :
           structural_orbits) {
        const auto found =
            current_owner_by_base.find(orbit.orbit_id);
        if (found == current_owner_by_base.end()) {
          throw std::logic_error(
              "current support lacks a certified orbit owner");
        }
        orbit_owners.push_back(found->second);
      }
    } else {
      orbit_owners = ChooseStructuralCertifiedOwners(
          structural_orbits, predicted_support,
          predicted_ownership, trace.rank_count, options);
    }

    OrbitSemanticEpochTrace structural_epoch;
    structural_epoch.semantic_class = visible.semantic_class;
    structural_epoch.external_target_mask =
        visible.external_target_mask;
    structural_epoch.input_support = predicted_support;
    structural_epoch.orbits = structural_orbits;
    AddTo(cost.rank_imbalance_units,
          RankImbalanceUnits(structural_epoch, orbit_owners,
                             trace.rank_count),
          "predicted sparse suffix rank imbalance");

    const std::vector<std::uint64_t> predicted_output =
        StructuralOutputSupport(
            predicted_support, visible.semantic_class,
            visible.external_target_mask,
            trace.logical_block_count);
    const std::uint64_t block_entries = CheckedAdd(
        SizeToUint64(predicted_support.size(),
                     "predicted sparse suffix input support"),
        SizeToUint64(predicted_output.size(),
                     "predicted sparse suffix output support"),
        "predicted sparse suffix block entries");
    const std::uint64_t block_metadata = CheckedMultiply(
        block_entries,
        options.metadata_bytes_per_block,
        "predicted sparse suffix block metadata");
    const std::uint64_t orbit_metadata = CheckedMultiply(
        SizeToUint64(structural_orbits.size(),
                     "predicted sparse suffix orbit count"),
        options.metadata_bytes_per_orbit,
        "predicted sparse suffix orbit metadata");
    AddTo(cost.metadata_bytes,
          CheckedAdd(block_metadata, orbit_metadata,
                     "predicted sparse suffix metadata"),
          "predicted sparse suffix metadata");

    OwnershipMap next_ownership;
    if (visible.semantic_class == GateSemanticClass::kDiagonal) {
      for (const std::uint64_t block : predicted_output) {
        next_ownership.emplace(
            block, OwnerOf(predicted_ownership, block,
                           trace.rank_count));
      }
    } else {
      for (std::size_t index = 0U;
           index < structural_orbits.size(); ++index) {
        const std::uint32_t executor = orbit_owners[index];
        for (const std::uint64_t block :
             structural_orbits[index].logical_block_ids) {
          if (Contains(predicted_support, block) &&
              OwnerOf(predicted_ownership, block,
                      trace.rank_count) != executor) {
            AddTo(cost.migration_bytes, trace.block_bytes,
                  "predicted sparse suffix migration bytes");
            AddTo(cost.messages, 1U,
                  "predicted sparse suffix messages");
          }
          if (Contains(predicted_output, block)) {
            next_ownership.emplace(block, executor);
          }
        }
      }
    }
    predicted_support = predicted_output;
    predicted_ownership = std::move(next_ownership);
  }
  FinalizePredictedCost(cost, options);
  return cost;
}

[[nodiscard]] std::uint64_t DenseRankImbalanceUnits(
    const SealedOrbitSemanticTrace& trace) noexcept {
  return trace.logical_block_count %
                     static_cast<std::uint64_t>(trace.rank_count) ==
                 0U
             ? 0U
             : 1U;
}

[[nodiscard]] OrbitPolicyPredictedCost PredictDenseSuffixCost(
    const SealedOrbitSemanticTrace& trace,
    std::size_t epoch_position, std::size_t future_epochs,
    const OrbitPolicyOptions& options) {
  OrbitPolicyPredictedCost cost;
  const std::uint64_t dense_bytes = CheckedMultiply(
      trace.logical_block_count, trace.block_bytes,
      "predicted dense state bytes");
  const std::size_t epoch_count = future_epochs + 1U;
  for (std::size_t offset = 0U; offset < epoch_count; ++offset) {
    const OrbitSemanticEpochTrace& visible =
        trace.epochs[epoch_position + offset];
    const DenseStaticExchange exchange =
        ComputeDenseStaticExchange(trace, visible);
    AddTo(cost.routed_bytes, exchange.routed_bytes,
          "predicted dense suffix routed bytes");
    AddTo(cost.messages, exchange.messages,
          "predicted dense suffix messages");
    // Static dense execution has neither sparse block-directory entries nor
    // active-orbit metadata. No v1 coefficient represents a separate dense
    // scheduler term, so the manifest-bound metadata component is zero.
    AddTo(cost.rank_imbalance_units,
          DenseRankImbalanceUnits(trace),
          "predicted dense suffix rank imbalance");
  }
  const std::uint64_t sparse_bytes = CheckedMultiply(
      SizeToUint64(trace.epochs[epoch_position].input_support.size(),
                   "predicted conversion active blocks"),
      trace.block_bytes, "predicted conversion sparse bytes");
  cost.conversion_bytes = CheckedAdd(
      sparse_bytes, dense_bytes,
      "predicted full conversion bytes");
  FinalizePredictedCost(cost, options);
  return cost;
}

void SetCurrentRepresentationFootprints(
    OrbitPolicyEpochDecision& decision,
    const SealedOrbitSemanticTrace& trace,
    const OrbitSemanticEpochTrace& epoch,
    const OrbitPolicyOptions& options) {
  const std::uint64_t active_blocks = SizeToUint64(
      epoch.input_support.size(),
      "fallback current active block count");
  const std::uint64_t active_payload_bytes = CheckedMultiply(
      active_blocks, trace.block_bytes,
      "fallback current sparse payload bytes");
  const std::uint64_t active_metadata_bytes = CheckedMultiply(
      active_blocks, options.metadata_bytes_per_block,
      "fallback current sparse block metadata bytes");
  const std::uint64_t orbit_metadata_bytes = CheckedMultiply(
      SizeToUint64(epoch.orbits.size(),
                   "fallback current live orbit count"),
      options.metadata_bytes_per_orbit,
      "fallback current sparse orbit metadata bytes");
  decision.fallback_sparse_representation_bytes = CheckedAdd(
      CheckedAdd(active_payload_bytes, active_metadata_bytes,
                 "fallback current sparse representation bytes"),
      orbit_metadata_bytes,
      "fallback current sparse representation bytes");
  decision.fallback_dense_representation_bytes = CheckedMultiply(
      trace.logical_block_count, trace.block_bytes,
      "fallback dense representation bytes");
}

void SetKernelAccounting(
    OrbitPolicyCost& cost,
    const OrbitSemanticEpochTrace& epoch,
    const std::vector<std::uint64_t>& rank_loads) {
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    AddTo(cost.local_kernel_time_ns, orbit.local_kernel_time_ns,
          "local kernel time");
  }
  const auto [minimum, maximum] =
      std::minmax_element(rank_loads.begin(), rank_loads.end());
  cost.rank_imbalance_time_ns = *maximum - *minimum;
}

void HashCost(StableHasher& hasher, const OrbitPolicyCost& cost) {
  hasher.AddUint64(cost.routed_bytes);
  hasher.AddUint64(cost.messages);
  hasher.AddUint64(cost.migration_bytes);
  hasher.AddUint64(cost.migration_count);
  hasher.AddUint64(cost.replica_bytes);
  hasher.AddUint64(cost.dense_static_equivalent_bytes);
  hasher.AddUint64(cost.rank_imbalance_time_ns);
  hasher.AddUint64(cost.metadata_bytes);
  hasher.AddUint64(cost.controller_time_ns);
  hasher.AddUint64(cost.local_kernel_time_ns);
  hasher.AddUint64(cost.sparse_to_dense_conversion_bytes);
  hasher.AddUint64(
      cost.sparse_to_dense_simultaneous_peak_bytes);
  hasher.AddUint64(cost.communication_bytes);
  hasher.AddUint64(cost.total_charged_bytes);
  hasher.AddUint64(cost.total_charged_time_ns);
}

void HashPredictedCost(StableHasher& hasher,
                       const OrbitPolicyPredictedCost& cost) {
  hasher.AddUint64(cost.routed_bytes);
  hasher.AddUint64(cost.messages);
  hasher.AddUint64(cost.migration_bytes);
  hasher.AddUint64(cost.rank_imbalance_units);
  hasher.AddUint64(cost.metadata_bytes);
  hasher.AddUint64(cost.conversion_bytes);
  hasher.AddUint64(cost.routed_cost);
  hasher.AddUint64(cost.message_cost);
  hasher.AddUint64(cost.migration_cost);
  hasher.AddUint64(cost.rank_imbalance_cost);
  hasher.AddUint64(cost.metadata_cost);
  hasher.AddUint64(cost.conversion_cost);
  hasher.AddUint64(cost.total_cost);
}

[[nodiscard]] std::string ComputeDecisionDigest(
    const SealedOrbitSemanticTrace& trace, std::size_t epoch_position,
    const OrbitPolicyEpochDecision& decision,
    std::string_view policy_digest) {
  const OrbitSemanticEpochTrace& epoch =
      trace.epochs[epoch_position];
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-visible-decision-v2";
  hasher.AddString(kDomain, "decision digest domain");
  hasher.AddString(policy_digest, "policy digest length");
  hasher.AddUint64(decision.epoch_index);
  hasher.AddUint64(PolicyModeCode(decision.mode));
  hasher.AddUint64(SemanticClassCode(decision.semantic_class));
  hasher.AddString(decision.gate_semantic_digest,
                   "current gate digest length");
  hasher.AddUint64(epoch.external_target_mask);
  hasher.AddString(decision.input_support_digest,
                   "visible input support digest length");
  hasher.AddString(decision.ownership_digest_before,
                   "visible ownership digest length");
  hasher.AddBool(decision.dense_before);
  hasher.AddBool(decision.dense_after);
  hasher.AddBool(decision.converted_to_dense);
  hasher.AddBool(decision.fallback_density_guard_passed);
  hasher.AddUint64(FallbackReasonCode(decision.fallback_reason));
  hasher.AddUint64(
      decision.fallback_sparse_representation_bytes);
  hasher.AddUint64(decision.fallback_dense_representation_bytes);
  HashUint32Vector(
      hasher, decision.fallback_sparse_candidate_owner_ranks,
      "fallback sparse candidate owner count");
  hasher.AddSize(decision.fallback_sparse_epochs_considered,
                 "fallback sparse epoch count");
  hasher.AddSize(decision.fallback_dense_epochs_considered,
                 "fallback dense epoch count");
  HashPredictedCost(hasher,
                    decision.predicted_sparse_current_cost);
  HashPredictedCost(hasher,
                    decision.predicted_dense_suffix_cost);
  hasher.AddUint64(decision.predicted_fallback_savings);
  hasher.AddSize(epoch.orbits.size(), "current orbit count");
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    // Measured kernel time is an execution result, not a legal controller
    // input. The full record digest binds it through actual accounting.
    HashOrbitGeometry(hasher, orbit, false);
  }
  hasher.AddSize(decision.lookahead_epochs_inspected,
                 "lookahead epoch count");
  hasher.AddSize(decision.lookahead_orbits_inspected,
                 "predicted lookahead orbit count");
  for (std::size_t offset = 1U;
       offset <= decision.lookahead_epochs_inspected; ++offset) {
    const OrbitSemanticEpochTrace& future =
        trace.epochs[epoch_position + offset];
    hasher.AddUint64(SemanticClassCode(future.semantic_class));
    hasher.AddString(future.gate_semantic_digest,
                     "future gate digest length");
    hasher.AddUint64(future.external_target_mask);
  }
  HashUint32Vector(hasher, decision.orbit_owner_ranks,
                   "selected owner count");
  hasher.AddUint64(TopologyKindCode(decision.topology_kind));
  HashUint64Vector(hasher,
                   decision.orbit_owner_topology_costs,
                   "selected owner topology cost count");
  hasher.AddUint64(
      decision.selected_topology_distance_cost);
  return hasher.Finish("fnv1a64-orbit-decision-v2:");
}

[[nodiscard]] std::string ComputeRecordDigest(
    const OrbitPolicyEpochDecision& decision) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-record-v2";
  hasher.AddString(kDomain, "record digest domain");
  hasher.AddString(decision.decision_digest,
                   "decision digest length");
  hasher.AddString(decision.output_support_digest,
                   "output support digest length");
  HashCost(hasher, decision.cost);
  return hasher.Finish("fnv1a64-orbit-policy-record-v2:");
}

[[nodiscard]] std::string ComputeReplayDigest(
    const OrbitPolicyReplayResult& replay) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbit-policy-replay-v2";
  hasher.AddString(kDomain, "replay digest domain");
  hasher.AddUint64(PolicyModeCode(replay.mode));
  hasher.AddString(replay.semantic_trace_digest,
                   "semantic trace digest length");
  hasher.AddString(replay.policy_digest,
                   "replay policy digest length");
  hasher.AddSize(replay.epochs.size(), "replay epoch count");
  for (const OrbitPolicyEpochDecision& epoch : replay.epochs) {
    hasher.AddString(epoch.record_digest,
                     "epoch record digest length");
  }
  HashUint64Vector(hasher, replay.final_support,
                   "final support size");
  HashCost(hasher, replay.total_cost);
  return hasher.Finish("fnv1a64-orbit-policy-replay-v2:");
}

}  // namespace

const char* ToString(OrbitPolicyMode mode) noexcept {
  switch (mode) {
    case OrbitPolicyMode::kDenseStaticRangePartition:
      return "dense_static_range_partition";
    case OrbitPolicyMode::kStaticSparseOwner:
      return "static_sparse_owner";
    case OrbitPolicyMode::kFullReplicaSparse:
      return "full_replica_sparse";
    case OrbitPolicyMode::kTopologyBlindActiveRouting:
      return "topology_blind_active_routing";
    case OrbitPolicyMode::kCertifiedOrbitOwnership:
      return "certified_orbit_ownership";
    case OrbitPolicyMode::kSparseToDenseFallback:
      return "sparse_to_dense_fallback";
  }
  return "unknown";
}

const char* ToString(OrbitPolicyTopologyKind topology) noexcept {
  switch (topology) {
    case OrbitPolicyTopologyKind::kUniform:
      return "uniform";
    case OrbitPolicyTopologyKind::kRing:
      return "ring";
    case OrbitPolicyTopologyKind::kTwoGroupHierarchy:
      return "two_group_hierarchy";
  }
  return "unknown";
}

const char* ToString(OrbitFallbackDecisionReason reason) noexcept {
  switch (reason) {
    case OrbitFallbackDecisionReason::kNotApplicable:
      return "not_applicable";
    case OrbitFallbackDecisionReason::kDensityGuardBlocked:
      return "density_guard_blocked";
    case OrbitFallbackDecisionReason::kSparseCostNotHigher:
      return "sparse_cost_not_higher";
    case OrbitFallbackDecisionReason::kDenseSavingsBelowMinimum:
      return "dense_savings_below_minimum";
    case OrbitFallbackDecisionReason::kDenseCostLower:
      return "dense_cost_lower";
    case OrbitFallbackDecisionReason::
        kOneWayDenseAlreadyCommitted:
      return "one_way_dense_already_committed";
    case OrbitFallbackDecisionReason::
        kSparseRepresentationNotSmaller:
      return "sparse_representation_not_smaller";
  }
  return "unknown";
}

SealedOrbitSemanticTrace SealOrbitSemanticTrace(
    SealedOrbitSemanticTrace trace) {
  trace.digest.clear();
  ValidateTraceContent(trace);
  trace.digest = ComputeTraceDigest(trace);
  return trace;
}

void ValidateSealedOrbitSemanticTrace(
    const SealedOrbitSemanticTrace& trace) {
  ValidateTraceContent(trace);
  if (trace.digest.empty() ||
      trace.digest != ComputeTraceDigest(trace)) {
    throw std::invalid_argument(
        "semantic trace seal is missing or stale");
  }
}

OrbitPolicyReplayResult ReplayOrbitPolicy(
    const SealedOrbitSemanticTrace& trace, OrbitPolicyMode mode,
    OrbitPolicyOptions options) {
  ValidateSealedOrbitSemanticTrace(trace);
  ValidateOptions(options);
  static_cast<void>(PolicyModeCode(mode));

  OrbitPolicyReplayResult result;
  result.mode = mode;
  result.semantic_trace_digest = trace.digest;
  result.policy_digest = ComputePolicyDigest(mode, options);
  result.epochs.reserve(trace.epochs.size());

  OwnershipMap ownership =
      InitialOwnership(trace.epochs.front().input_support,
                       trace.rank_count);
  bool dense =
      mode == OrbitPolicyMode::kDenseStaticRangePartition;

  for (std::size_t epoch_position = 0U;
       epoch_position < trace.epochs.size(); ++epoch_position) {
    const OrbitSemanticEpochTrace& epoch =
        trace.epochs[epoch_position];
    OrbitPolicyEpochDecision decision;
    decision.epoch_index = epoch.epoch_index;
    decision.mode = mode;
    decision.semantic_class = epoch.semantic_class;
    decision.gate_semantic_digest = epoch.gate_semantic_digest;
    decision.input_support_digest =
        SupportDigest(epoch.input_support);
    decision.output_support_digest =
        SupportDigest(epoch.output_support);
    decision.topology_kind = options.topology_kind;
    decision.dense_before = dense;
    decision.ownership_digest_before =
        OwnershipDigest(ownership, dense);

    const bool needs_certified_plan =
        !dense &&
        (mode == OrbitPolicyMode::kCertifiedOrbitOwnership ||
         mode == OrbitPolicyMode::kSparseToDenseFallback);
    if (needs_certified_plan) {
      decision.lookahead_epochs_inspected = LookaheadEpochCount(
          trace, epoch_position,
          options.certified_lookahead_epochs);
      decision.lookahead_orbits_inspected =
          CountLookaheadOrbits(
              trace, epoch_position,
              decision.lookahead_epochs_inspected);
    }

    std::vector<std::uint32_t> prospective_sparse_owners;
    std::vector<std::uint64_t> prospective_topology_costs;
    if (needs_certified_plan) {
      std::vector<std::uint64_t> rank_geometry_loads(
          trace.rank_count, 0U);
      prospective_sparse_owners = ChooseCertifiedOwners(
          trace, epoch_position, ownership, options,
          rank_geometry_loads, prospective_topology_costs);
    }

    if (mode == OrbitPolicyMode::kSparseToDenseFallback) {
      if (dense) {
        decision.fallback_reason =
            OrbitFallbackDecisionReason::
                kOneWayDenseAlreadyCommitted;
        decision.fallback_density_guard_passed = true;
      } else {
        decision.fallback_sparse_candidate_owner_ranks =
            prospective_sparse_owners;
        decision.fallback_sparse_epochs_considered =
            decision.lookahead_epochs_inspected + 1U;
        decision.fallback_dense_epochs_considered =
            decision.lookahead_epochs_inspected + 1U;
        decision.predicted_sparse_current_cost =
            PredictSparseSuffixCost(
                trace, epoch_position,
                decision.lookahead_epochs_inspected, ownership,
                prospective_sparse_owners, options);
        decision.predicted_dense_suffix_cost =
            PredictDenseSuffixCost(
                trace, epoch_position,
                decision.lookahead_epochs_inspected, options);
        SetCurrentRepresentationFootprints(
            decision, trace, epoch, options);
        if (decision.predicted_sparse_current_cost.total_cost >
            decision.predicted_dense_suffix_cost.total_cost) {
          decision.predicted_fallback_savings =
              decision.predicted_sparse_current_cost.total_cost -
              decision.predicted_dense_suffix_cost.total_cost;
        }
        decision.fallback_density_guard_passed =
            !options.fallback_density_guard_enabled ||
            FallbackThresholdReached(
                epoch.input_support.size(),
                trace.logical_block_count, options);
        if (!decision.fallback_density_guard_passed) {
          decision.fallback_reason =
              OrbitFallbackDecisionReason::kDensityGuardBlocked;
        } else {
          if (decision.fallback_sparse_representation_bytes >=
              decision.fallback_dense_representation_bytes) {
            dense = true;
            decision.converted_to_dense = true;
            decision.fallback_reason =
                OrbitFallbackDecisionReason::
                    kSparseRepresentationNotSmaller;
            ChargeConversion(decision.cost, trace, epoch);
          } else if (decision.predicted_fallback_savings != 0U) {
            if (decision.predicted_fallback_savings >=
                options.fallback_minimum_savings) {
              dense = true;
              decision.converted_to_dense = true;
              decision.fallback_reason =
                  OrbitFallbackDecisionReason::kDenseCostLower;
              ChargeConversion(decision.cost, trace, epoch);
            } else {
              decision.fallback_reason =
                  OrbitFallbackDecisionReason::
                      kDenseSavingsBelowMinimum;
            }
          } else {
            decision.fallback_reason =
                OrbitFallbackDecisionReason::kSparseCostNotHigher;
          }
        }
      }
    }
    decision.dense_after = dense;

    std::vector<std::uint64_t> rank_loads(trace.rank_count, 0U);
    OrbitPolicyMode effective_mode = mode;
    if (dense) {
      effective_mode =
          OrbitPolicyMode::kDenseStaticRangePartition;
      decision.orbit_owner_ranks = ChooseSimpleOwners(
          trace, epoch, effective_mode, rank_loads);
    } else if (needs_certified_plan) {
      decision.orbit_owner_ranks =
          std::move(prospective_sparse_owners);
      decision.orbit_owner_topology_costs =
          std::move(prospective_topology_costs);
      for (const std::uint64_t topology_cost :
           decision.orbit_owner_topology_costs) {
        AddTo(decision.selected_topology_distance_cost,
              topology_cost,
              "selected topology distance cost");
      }
      rank_loads = RankTimeLoads(
          epoch, decision.orbit_owner_ranks, trace.rank_count);
    } else {
      decision.orbit_owner_ranks = ChooseSimpleOwners(
          trace, epoch, mode, rank_loads);
    }

    const DenseStaticExchange dense_static_exchange =
        ComputeDenseStaticExchange(trace, epoch);
    decision.cost.dense_static_equivalent_bytes =
        dense_static_exchange.routed_bytes;
    SetKernelAccounting(decision.cost, epoch, rank_loads);
    ChargeController(decision.cost, options, epoch.orbits.size(),
                     decision.lookahead_orbits_inspected);
    ChargeMetadata(decision.cost, epoch, effective_mode,
                   trace.rank_count, options);

    OwnershipMap next_ownership;
    if (dense) {
      ChargeDenseStatic(decision.cost, dense_static_exchange);
    } else {
      switch (mode) {
        case OrbitPolicyMode::kDenseStaticRangePartition:
          throw std::logic_error(
              "dense static policy entered sparse execution");
        case OrbitPolicyMode::kStaticSparseOwner:
          ChargeStaticSparse(decision.cost, trace, epoch,
                             decision.orbit_owner_ranks,
                             next_ownership);
          break;
        case OrbitPolicyMode::kFullReplicaSparse:
          ChargeReplica(decision.cost, trace, epoch,
                        epoch_position == 0U, next_ownership);
          break;
        case OrbitPolicyMode::kTopologyBlindActiveRouting:
          ChargeTopologyBlind(
              decision.cost, trace, epoch,
              decision.orbit_owner_ranks, ownership,
              next_ownership);
          break;
        case OrbitPolicyMode::kCertifiedOrbitOwnership:
        case OrbitPolicyMode::kSparseToDenseFallback:
          ChargeCertified(decision.cost, trace, epoch,
                          decision.orbit_owner_ranks, ownership,
                          next_ownership);
          break;
      }
    }
    FinalizeCost(decision.cost);
    ValidateCostIdentity(decision.cost);
    decision.decision_digest = ComputeDecisionDigest(
        trace, epoch_position, decision, result.policy_digest);
    decision.record_digest = ComputeRecordDigest(decision);
    AddCost(result.total_cost, decision.cost);
    result.epochs.push_back(std::move(decision));

    if (dense) {
      ownership.clear();
    } else {
      ownership = std::move(next_ownership);
    }
  }

  FinalizeCost(result.total_cost);
  ValidateCostIdentity(result.total_cost);
  result.final_support = trace.epochs.back().output_support;
  result.replay_digest = ComputeReplayDigest(result);
  return result;
}

void ValidateOrbitPolicyReplay(
    const SealedOrbitSemanticTrace& trace,
    const OrbitPolicyReplayResult& replay,
    OrbitPolicyOptions options) {
  ValidateCostIdentity(replay.total_cost);
  for (const OrbitPolicyEpochDecision& epoch : replay.epochs) {
    ValidateCostIdentity(epoch.cost);
  }
  const OrbitPolicyReplayResult expected =
      ReplayOrbitPolicy(trace, replay.mode, options);
  if (replay != expected) {
    throw std::invalid_argument(
        "orbit policy replay does not match deterministic replay");
  }
}

}  // namespace sparseq
