#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq {

// Placement policies replay over the same immutable semantic trace. None of
// these modes may change a support set, block orbit, gate, or kernel result.
enum class OrbitPolicyMode : std::uint8_t {
  kDenseStaticRangePartition,
  kStaticSparseOwner,
  kFullReplicaSparse,
  kTopologyBlindActiveRouting,
  kCertifiedOrbitOwnership,
  kSparseToDenseFallback,
};

// Deterministic virtual communication geometry used by Certified Orbit
// Ownership. Uniform charges one fixed cost for every remote rank. Ring
// charges the shortest wraparound hop count. Two-group hierarchy splits the
// ordered ranks into contiguous halves and distinguishes intra- from
// inter-group transfers.
enum class OrbitPolicyTopologyKind : std::uint8_t {
  kUniform,
  kRing,
  kTwoGroupHierarchy,
};

enum class OrbitFallbackDecisionReason : std::uint8_t {
  kNotApplicable,
  kDensityGuardBlocked,
  kSparseCostNotHigher,
  kDenseSavingsBelowMinimum,
  kDenseCostLower,
  kOneWayDenseAlreadyCommitted,
  kSparseRepresentationNotSmaller,
};

// The replay implementation allocates one load counter per virtual rank.
// Bounding the rank count makes malformed trace input fail deterministically
// before an attacker-controlled allocation.
inline constexpr std::uint32_t kMaximumOrbitPolicyRanks = 65536U;

// A complete logical block orbit for one sealed semantic epoch. The members
// are logical identities, never physical slots or rank-local handles. The
// measured local kernel time belongs to the exact orbit computation and is
// therefore shared by every placement-policy replay.
struct LogicalBlockOrbitTrace {
  std::uint64_t orbit_id{};
  std::vector<std::uint64_t> logical_block_ids;
  std::uint64_t local_kernel_time_ns{};

  friend bool operator==(const LogicalBlockOrbitTrace&,
                         const LogicalBlockOrbitTrace&) = default;
};

// One committed semantic transition. input_support and output_support are
// exact, sorted logical block sets. Orbits are complete for the transition:
// every input or output support member occurs in exactly one orbit, while an
// orbit may also contain exact-zero candidate members.
struct OrbitSemanticEpochTrace {
  std::uint64_t epoch_index{};
  GateSemanticClass semantic_class{
      GateSemanticClass::kGenericFallback};
  std::string gate_semantic_digest;
  // Support-independent complete-block-orbit geometry derived from the
  // gate targets and block decomposition. Bit i denotes logical-block bit i.
  std::uint64_t external_target_mask{};
  std::vector<std::uint64_t> input_support;
  std::vector<std::uint64_t> output_support;
  std::vector<LogicalBlockOrbitTrace> orbits;

  friend bool operator==(const OrbitSemanticEpochTrace&,
                         const OrbitSemanticEpochTrace&) = default;
};

// A policy-independent trace envelope. digest binds all geometry, support,
// semantic, timing, and machine-shape fields using a versioned stable
// encoding. Construct it with SealOrbitSemanticTrace; replay rejects an empty
// or stale seal.
struct SealedOrbitSemanticTrace {
  std::uint64_t logical_block_count{};
  std::uint64_t block_bytes{};
  std::uint32_t rank_count{};
  std::vector<OrbitSemanticEpochTrace> epochs;
  std::string digest;

  friend bool operator==(const SealedOrbitSemanticTrace&,
                         const SealedOrbitSemanticTrace&) = default;
};

// Integer-only controller parameters keep replay stable across platforms.
// The optional fallback density guard is evaluated against current committed
// input support. Passing the guard does not authorize conversion: the
// manifest-bound six-term cost comparison below must independently select the
// dense candidate. Sparse-to-dense conversion is one-way.
struct OrbitPolicyOptions {
  std::size_t certified_lookahead_epochs{2U};
  OrbitPolicyTopologyKind topology_kind{
      OrbitPolicyTopologyKind::kUniform};
  std::uint64_t uniform_remote_distance_cost{1U};
  std::uint64_t ring_hop_distance_cost{1U};
  std::uint64_t hierarchy_intra_group_distance_cost{1U};
  std::uint64_t hierarchy_inter_group_distance_cost{4U};
  bool fallback_density_guard_enabled{true};
  std::uint64_t fallback_density_numerator{1U};
  std::uint64_t fallback_density_denominator{2U};
  // Weights for the preregistered controller objective:
  //   alpha * routed_bytes + beta * messages
  //   + gamma * migration_bytes + delta * rank_imbalance_units
  //   + epsilon * metadata_bytes + zeta * conversion_bytes.
  std::uint64_t fallback_routed_byte_weight{1U};
  std::uint64_t fallback_message_weight{1U};
  std::uint64_t fallback_migration_byte_weight{1U};
  std::uint64_t fallback_rank_imbalance_weight{1U};
  std::uint64_t fallback_metadata_byte_weight{1U};
  std::uint64_t fallback_conversion_byte_weight{1U};
  std::uint64_t fallback_minimum_savings{1U};
  std::uint64_t metadata_bytes_per_block{32U};
  std::uint64_t metadata_bytes_per_orbit{32U};
  std::uint64_t controller_base_time_ns{1U};
  std::uint64_t controller_time_per_orbit_ns{1U};
  std::uint64_t controller_time_per_lookahead_orbit_ns{1U};

  friend bool operator==(const OrbitPolicyOptions&,
                         const OrbitPolicyOptions&) = default;
};

// All byte and time terms are integral and overflow checked. Accounting uses:
//   communication_bytes =
//       routed_bytes + migration_bytes + replica_bytes + conversion_bytes
//   total_charged_bytes = communication_bytes + metadata_bytes
//   total_charged_time_ns =
//       local_kernel_time_ns + controller_time_ns + rank_imbalance_time_ns
// simultaneous_peak_bytes is a peak (max across epochs), not an additive
// traffic term. dense_static_equivalent_bytes is a conservative aggregate
// pair-exchange comparator over the full logical dense state. It charges zero
// when every observed complete gate orbit is local to one contiguous dense
// rank range. Once the sealed gate geometry crosses a range boundary, it
// charges exactly one full logical-state payload, independent of how many
// active sparse orbits were materialized. It is deliberately not folded into
// sparse policy traffic.
struct OrbitPolicyCost {
  // routed_bytes and migration_bytes are disjoint classifications.
  // routed_bytes is route-only payload whose authority does not change;
  // migration_bytes is authority-changing state transfer. Thus total active
  // orbit state traffic is routed_bytes + migration_bytes without counting
  // any payload twice.
  std::uint64_t routed_bytes{};
  std::uint64_t messages{};
  std::uint64_t migration_bytes{};
  std::uint64_t migration_count{};
  std::uint64_t replica_bytes{};
  std::uint64_t dense_static_equivalent_bytes{};
  std::uint64_t rank_imbalance_time_ns{};
  std::uint64_t metadata_bytes{};
  std::uint64_t controller_time_ns{};
  std::uint64_t local_kernel_time_ns{};
  std::uint64_t sparse_to_dense_conversion_bytes{};
  std::uint64_t sparse_to_dense_simultaneous_peak_bytes{};
  std::uint64_t communication_bytes{};
  std::uint64_t total_charged_bytes{};
  std::uint64_t total_charged_time_ns{};

  friend bool operator==(const OrbitPolicyCost&,
                         const OrbitPolicyCost&) = default;
};

// Raw deterministic inputs and their manifest-weighted cost components for
// one rejected or selected fallback action. Rank imbalance is measured in
// complete logical orbit-member work units, avoiding any dependence on future
// measured timing. total_cost is the checked sum of the six weighted fields.
struct OrbitPolicyPredictedCost {
  std::uint64_t routed_bytes{};
  std::uint64_t messages{};
  std::uint64_t migration_bytes{};
  std::uint64_t rank_imbalance_units{};
  std::uint64_t metadata_bytes{};
  std::uint64_t conversion_bytes{};
  std::uint64_t routed_cost{};
  std::uint64_t message_cost{};
  std::uint64_t migration_cost{};
  std::uint64_t rank_imbalance_cost{};
  std::uint64_t metadata_cost{};
  std::uint64_t conversion_cost{};
  std::uint64_t total_cost{};

  friend bool operator==(const OrbitPolicyPredictedCost&,
                         const OrbitPolicyPredictedCost&) = default;
};

struct OrbitPolicyEpochDecision {
  std::uint64_t epoch_index{};
  OrbitPolicyMode mode{
      OrbitPolicyMode::kDenseStaticRangePartition};
  GateSemanticClass semantic_class{
      GateSemanticClass::kGenericFallback};
  std::string gate_semantic_digest;
  std::string input_support_digest;
  std::string output_support_digest;
  std::string ownership_digest_before;
  // Execution owner in the exact order of the sealed epoch's orbit vector.
  std::vector<std::uint32_t> orbit_owner_ranks;
  OrbitPolicyTopologyKind topology_kind{
      OrbitPolicyTopologyKind::kUniform};
  // For certified-sparse decisions, the sum of current committed input-member
  // distance costs to the selected execution owner, in orbit order. Other
  // modes leave this vector empty. This score is minimized before resident
  // affinity, bounded future geometry, rank load, and rank ID.
  std::vector<std::uint64_t> orbit_owner_topology_costs;
  std::uint64_t selected_topology_distance_cost{};
  std::size_t lookahead_epochs_inspected{};
  std::size_t lookahead_orbits_inspected{};
  bool dense_before{false};
  bool dense_after{false};
  bool converted_to_dense{false};
  bool fallback_density_guard_passed{false};
  OrbitFallbackDecisionReason fallback_reason{
      OrbitFallbackDecisionReason::kNotApplicable};
  // Current-only representation footprints used by the v3 fallback guard.
  // The sparse footprint includes active payload, per-active-block metadata,
  // and current live-orbit metadata. The dense footprint is the complete
  // logical dense payload. Both are independent of future realized support.
  std::uint64_t fallback_sparse_representation_bytes{};
  std::uint64_t fallback_dense_representation_bytes{};
  // Candidate owner ranks used to price the rejected/selected sparse action.
  // Populated only by kSparseToDenseFallback while it is still sparse.
  std::vector<std::uint32_t> fallback_sparse_candidate_owner_ranks;
  // The two predictors cover the identical interval: the current epoch plus
  // bounded future gate-derived geometry. The sparse predictor starts from
  // current committed support and applies a conservative structural support
  // closure; neither predictor reads future realized support or active-orbit
  // lists. The legacy predicted_sparse_current_cost field name is retained
  // for schema compatibility, but its value is the complete sparse suffix.
  std::size_t fallback_sparse_epochs_considered{};
  std::size_t fallback_dense_epochs_considered{};
  OrbitPolicyPredictedCost predicted_sparse_current_cost;
  OrbitPolicyPredictedCost predicted_dense_suffix_cost;
  std::uint64_t predicted_fallback_savings{};
  OrbitPolicyCost cost;
  // decision_digest binds only information legally visible to the controller
  // plus its selected owners. It intentionally excludes current output
  // support and future realized support. record_digest additionally binds the
  // complete post-execution accounting and exact semantic transition.
  std::string decision_digest;
  std::string record_digest;

  friend bool operator==(const OrbitPolicyEpochDecision&,
                         const OrbitPolicyEpochDecision&) = default;
};

struct OrbitPolicyReplayResult {
  OrbitPolicyMode mode{
      OrbitPolicyMode::kDenseStaticRangePartition};
  std::string semantic_trace_digest;
  std::string policy_digest;
  std::vector<OrbitPolicyEpochDecision> epochs;
  std::vector<std::uint64_t> final_support;
  OrbitPolicyCost total_cost;
  std::string replay_digest;

  friend bool operator==(const OrbitPolicyReplayResult&,
                         const OrbitPolicyReplayResult&) = default;
};

[[nodiscard]] const char* ToString(OrbitPolicyMode mode) noexcept;
[[nodiscard]] const char* ToString(
    OrbitPolicyTopologyKind topology) noexcept;
[[nodiscard]] const char* ToString(
    OrbitFallbackDecisionReason reason) noexcept;

// Canonicalize the seal after validating all content invariants. Existing
// digest contents are ignored, allowing callers to assemble a plain struct
// and seal it in one operation.
[[nodiscard]] SealedOrbitSemanticTrace SealOrbitSemanticTrace(
    SealedOrbitSemanticTrace trace);

// Validate structural invariants, inter-epoch support continuity, and the
// canonical digest. Throws invalid_argument for malformed content.
void ValidateSealedOrbitSemanticTrace(
    const SealedOrbitSemanticTrace& trace);

// Replay one of the six placement policies over an identical sealed semantic
// trace. Any arithmetic overflow throws overflow_error; no partial result is
// returned.
[[nodiscard]] OrbitPolicyReplayResult ReplayOrbitPolicy(
    const SealedOrbitSemanticTrace& trace, OrbitPolicyMode mode,
    OrbitPolicyOptions options = {});

// Recheck accounting identities, semantic noninterference fields, policy
// digests, and replay digest against a fresh deterministic replay.
void ValidateOrbitPolicyReplay(
    const SealedOrbitSemanticTrace& trace,
    const OrbitPolicyReplayResult& replay,
    OrbitPolicyOptions options = {});

}  // namespace sparseq
