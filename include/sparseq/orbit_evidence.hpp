#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sparseq/orbit_policy.hpp"
#include "sparseq/virtual_rank_backend.hpp"

namespace sparseq::orbitscale {

inline constexpr std::uint32_t kOrbitEvidenceSchemaVersion = 2U;
inline constexpr std::string_view kOrbitEvidenceSchemaName =
    "sparseq.orbitscale.policy_epoch.v2";

// Geometry is explicit evidence rather than inferred from payload addresses.
// logical_block_count and block_bytes are the denominators used by every
// policy replay. num_qubits/block_bits/precision bind those values to the
// simulator configuration and are checked for exact consistency.
struct OrbitEvidenceGeometry {
  std::uint64_t logical_block_count{};
  std::uint64_t block_bytes{};
  std::uint32_t rank_count{};
  std::uint32_t num_qubits{};
  std::uint32_t block_bits{};
  Precision precision{Precision::kFp64};

  friend bool operator==(const OrbitEvidenceGeometry&,
                         const OrbitEvidenceGeometry&) = default;
};

// Campaign identity fields are deliberately opaque strings. Their producers
// choose the underlying hash algorithm; the evidence digest binds the exact
// bytes supplied here.
struct OrbitEvidenceProvenance {
  std::string run_id;
  std::string source_digest;
  std::string build_digest;
  std::string binary_digest;
  std::string config_digest;
  std::string circuit_digest;
  std::string workload_name;
  std::uint64_t seed{};
  std::string topology_digest;
  std::string controller_version;
  std::string coefficient_digest;
  // Examples: "local_virtual_rank_orbit_kernel_steady_clock_only" for
  // measured campaign rows, or "excluded_deterministic_zero" for
  // explicitly test-only traces.
  std::string timing_scope;

  friend bool operator==(const OrbitEvidenceProvenance&,
                         const OrbitEvidenceProvenance&) = default;
};

// Numerical checks are supplied by the caller because the policy layer never
// materializes amplitudes. A policy-evidence bundle is accepted only when the
// reference comparison passed and support agrees exactly.
struct OrbitEvidenceExactness {
  std::string reference_backend;
  std::string tolerance;
  double relative_l2{};
  double max_absolute_error{};
  double squared_fidelity{1.0};
  std::uint64_t support_mismatch_count{};
  bool exactness_pass{true};

  friend bool operator==(const OrbitEvidenceExactness&,
                         const OrbitEvidenceExactness&) = default;
};

// One policy/semantic-epoch row. Ratio fields use exact integer numerators and
// denominators; serializers additionally emit a finite decimal rendering.
struct OrbitEvidenceRow {
  std::uint64_t epoch_index{};
  std::uint64_t input_generation{};
  std::uint64_t output_generation{};
  GateSemanticClass semantic_class{
      GateSemanticClass::kGenericFallback};
  std::string gate_name;
  std::string gate_semantic_digest;
  std::uint64_t external_target_mask{};

  std::uint64_t input_active_blocks{};
  std::uint64_t output_active_blocks{};
  std::uint64_t support_created_blocks{};
  std::uint64_t support_deleted_blocks{};
  std::uint64_t support_churn_blocks{};
  std::uint64_t support_union_blocks{};

  std::uint64_t complete_orbit_count{};
  std::uint64_t complete_orbit_members{};
  std::uint64_t maximum_complete_orbit_size{};
  std::vector<std::uint64_t> complete_orbit_sizes;
  std::uint64_t nonempty_input_members{};
  std::uint64_t nonempty_output_members{};
  std::uint64_t cross_owner_orbits{};
  std::uint64_t cross_owner_input_members{};

  std::uint64_t observed_routed_state_bytes{};
  std::uint64_t observed_message_count{};
  std::uint64_t observed_migration_count{};
  std::uint64_t observed_migration_bytes{};
  std::uint64_t structural_zero_proposals{};
  std::uint64_t epoch_false_zero_vetoes{};

  OrbitPolicyMode policy{
      OrbitPolicyMode::kDenseStaticRangePartition};
  std::string controller_decision;
  std::string controller_reason;
  std::vector<std::uint32_t> orbit_owner_ranks;
  OrbitPolicyTopologyKind topology_kind{
      OrbitPolicyTopologyKind::kUniform};
  std::vector<std::uint64_t> orbit_owner_topology_costs;
  std::uint64_t selected_topology_distance_cost{};
  std::size_t lookahead_epochs_inspected{};
  std::size_t lookahead_orbits_inspected{};
  bool dense_before{};
  bool dense_after{};
  bool converted_to_dense{};
  bool fallback_density_guard_passed{};
  OrbitFallbackDecisionReason fallback_reason{
      OrbitFallbackDecisionReason::kNotApplicable};
  std::uint64_t fallback_sparse_representation_bytes{};
  std::uint64_t fallback_dense_representation_bytes{};
  std::vector<std::uint32_t>
      fallback_sparse_candidate_owner_ranks;
  std::size_t fallback_sparse_epochs_considered{};
  std::size_t fallback_dense_epochs_considered{};
  OrbitPolicyPredictedCost predicted_sparse_current_cost;
  OrbitPolicyPredictedCost predicted_dense_suffix_cost;
  std::uint64_t predicted_fallback_savings{};
  std::optional<std::uint64_t> fallback_epoch;
  std::optional<std::uint64_t> fallback_generation;
  OrbitPolicyCost policy_cost;

  std::string input_support_digest;
  std::string output_support_digest;
  std::string ownership_digest_before;
  std::string policy_digest;
  std::string decision_digest;
  std::string record_digest;
  std::string replay_digest;

  friend bool operator==(const OrbitEvidenceRow&,
                         const OrbitEvidenceRow&) = default;
};

struct OrbitEvidenceBundle {
  std::uint32_t schema_version{kOrbitEvidenceSchemaVersion};
  std::string schema_digest;
  std::string evidence_digest;
  OrbitEvidenceGeometry geometry;
  OrbitEvidenceProvenance provenance;
  OrbitEvidenceExactness exactness;
  VirtualProtocolCounters protocol_counters;
  OrbitPolicyOptions policy_options;
  SealedOrbitSemanticTrace semantic_trace;
  std::vector<OrbitPolicyReplayResult> policy_replays;
  // Epoch-major, then the enum order in OrbitPolicyMode. There are exactly
  // six rows for every semantic epoch.
  std::vector<OrbitEvidenceRow> rows;
};

// Convert clean committed virtual-rank epochs to one policy-independent sealed
// semantic trace, replay all six policies, and flatten the results. Faulted or
// retry-contaminated records, discontinuous generations/support, incomplete
// logical orbits, failed exactness, or any semantic violation fail closed.
[[nodiscard]] OrbitEvidenceBundle BuildOrbitEvidence(
    std::span<const VirtualEpochTrace> committed_epochs,
    OrbitEvidenceGeometry geometry,
    OrbitEvidenceProvenance provenance,
    const VirtualProtocolCounters& protocol_counters,
    OrbitPolicyOptions policy_options,
    OrbitEvidenceExactness exactness);

// Revalidate seals, replay/accounting identities, row cardinality/order,
// digests, exact ratios, and all fail-closed policy-evidence invariants.
void ValidateOrbitEvidence(const OrbitEvidenceBundle& evidence);

// Serialization is pure and deterministic. JSONL contains one RFC 8259 object
// per row; CSV contains one RFC 4180 header followed by the same rows.
[[nodiscard]] std::string SerializeOrbitEvidenceJsonl(
    const OrbitEvidenceBundle& evidence);
[[nodiscard]] std::string SerializeOrbitEvidenceCsv(
    const OrbitEvidenceBundle& evidence);

}  // namespace sparseq::orbitscale
