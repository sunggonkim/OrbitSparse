#include "sparseq/orbit_evidence.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using sparseq::GateSemanticClass;
using sparseq::OrbitFallbackDecisionReason;
using sparseq::OrbitPolicyMode;
using sparseq::OrbitPolicyOptions;
using sparseq::OrbitPolicyPredictedCost;
using sparseq::OrbitPolicyTopologyKind;
using sparseq::Precision;
using sparseq::orbitscale::OrbitEvidenceBundle;
using sparseq::orbitscale::OrbitEvidenceExactness;
using sparseq::orbitscale::OrbitEvidenceGeometry;
using sparseq::orbitscale::OrbitEvidenceProvenance;
using sparseq::orbitscale::VirtualEpochTrace;
using sparseq::orbitscale::VirtualFaultKind;
using sparseq::orbitscale::VirtualOrbitTrace;
using sparseq::orbitscale::VirtualProtocolCounters;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable,
                 const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " +
                     error.what() + ")");
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

VirtualOrbitTrace Orbit(
    std::uint64_t id, std::uint32_t owner,
    std::vector<std::uint64_t> members,
    std::uint64_t present_input,
    std::uint64_t routed_input,
    std::uint64_t block_bytes,
    std::uint64_t kernel_ns = 0U) {
  VirtualOrbitTrace orbit;
  orbit.canonical_orbit_id = id;
  orbit.transaction_id = id + 1000U;
  orbit.canonical_owner_rank = owner;
  orbit.block_member_ids = std::move(members);
  orbit.block_members =
      static_cast<std::uint64_t>(orbit.block_member_ids.size());
  orbit.present_input_members = present_input;
  orbit.routed_input_members = routed_input;
  orbit.routed_input_bytes = routed_input * block_bytes;
  orbit.attempted_deliveries = routed_input + 1U;
  orbit.accepted_deliveries = routed_input;
  orbit.kernel_invocations = 1U;
  orbit.prepared_results = 1U;
  orbit.committed_executions = 1U;
  orbit.local_kernel_time_ns = kernel_ns;
  return orbit;
}

VirtualEpochTrace Epoch(
    std::uint64_t index, std::uint64_t input_generation,
    std::string name, std::string digest,
    GateSemanticClass semantic_class,
    std::vector<std::uint64_t> input,
    std::vector<std::uint64_t> output,
    std::vector<VirtualOrbitTrace> orbits,
    std::uint64_t migrations,
    std::uint64_t block_bytes) {
  VirtualEpochTrace epoch;
  epoch.gate_index = index;
  epoch.gate_name = std::move(name);
  epoch.gate_semantic_digest = std::move(digest);
  epoch.semantic_class = semantic_class;
  for (const VirtualOrbitTrace& orbit : orbits) {
    const std::uint64_t base = orbit.block_member_ids.front();
    for (const std::uint64_t member : orbit.block_member_ids) {
      epoch.external_target_mask |= base ^ member;
    }
  }
  epoch.input_generation = input_generation;
  epoch.output_generation = input_generation + 1U;
  epoch.attempts = 1U;
  epoch.input_support = std::move(input);
  epoch.output_support = std::move(output);
  epoch.input_active_blocks =
      static_cast<std::uint64_t>(epoch.input_support.size());
  epoch.output_active_blocks =
      static_cast<std::uint64_t>(epoch.output_support.size());
  epoch.orbits = std::move(orbits);
  epoch.migration_count = migrations;
  epoch.migration_bytes = migrations * block_bytes;
  for (const VirtualOrbitTrace& orbit : epoch.orbits) {
    epoch.routed_state_bytes += orbit.routed_input_bytes;
    epoch.message_count += orbit.routed_input_members + 2U;
  }
  return epoch;
}

constexpr std::uint64_t kBlockBytes = 128U;

std::vector<VirtualEpochTrace> MainTrace() {
  return {
      Epoch(
          0U, 10U, "H,\"external\"\n", "gate:h-external",
          GateSemanticClass::kMixing, {0U, 3U},
          {0U, 1U, 2U, 3U},
          {
              Orbit(0U, 0U, {0U, 1U}, 1U, 0U, kBlockBytes),
              Orbit(2U, 2U, {2U, 3U}, 1U, 1U, kBlockBytes),
          },
          1U, kBlockBytes),
      Epoch(
          1U, 11U, "SWAP", "gate:cross-block-swap",
          GateSemanticClass::kMonomial,
          {0U, 1U, 2U, 3U}, {4U, 5U, 6U, 7U},
          {
              Orbit(0U, 0U, {0U, 2U, 4U, 6U}, 2U, 1U,
                    kBlockBytes),
              Orbit(1U, 1U, {1U, 3U, 5U, 7U}, 2U, 1U,
                    kBlockBytes),
          },
          2U, kBlockBytes),
      Epoch(
          2U, 12U, "RZ", "gate:rz",
          GateSemanticClass::kDiagonal,
          {4U, 5U, 6U, 7U}, {4U, 6U},
          {
              Orbit(4U, 0U, {4U, 5U}, 2U, 0U, kBlockBytes),
              Orbit(6U, 2U, {6U, 7U}, 2U, 1U, kBlockBytes),
          },
          0U, kBlockBytes),
  };
}

OrbitEvidenceGeometry Geometry() {
  OrbitEvidenceGeometry geometry;
  geometry.logical_block_count = 16U;
  geometry.block_bytes = kBlockBytes;
  geometry.rank_count = 4U;
  geometry.num_qubits = 7U;
  geometry.block_bits = 3U;
  geometry.precision = Precision::kFp64;
  return geometry;
}

OrbitEvidenceProvenance Provenance() {
  OrbitEvidenceProvenance provenance;
  provenance.run_id = "run,\"alpha\"\n";
  provenance.source_digest = "git:test";
  provenance.build_digest = "build:test";
  provenance.binary_digest = "binary:test";
  provenance.config_digest = "config:test";
  provenance.circuit_digest = "circuit:test";
  provenance.workload_name = "unit-policy-evidence";
  provenance.seed = 41U;
  provenance.topology_digest = "topology:ring-v1";
  provenance.controller_version = "controller:v1";
  provenance.coefficient_digest = "coefficients:v1";
  provenance.timing_scope = "excluded_deterministic_zero";
  return provenance;
}

OrbitEvidenceExactness Exactness() {
  OrbitEvidenceExactness exactness;
  exactness.reference_backend = "DenseBackend";
  exactness.tolerance = "relative_l2<=1e-12";
  exactness.relative_l2 = 0.0;
  exactness.max_absolute_error = 0.0;
  exactness.squared_fidelity = 1.0;
  exactness.exactness_pass = true;
  return exactness;
}

OrbitPolicyOptions Options() {
  OrbitPolicyOptions options;
  options.certified_lookahead_epochs = 2U;
  options.topology_kind = OrbitPolicyTopologyKind::kRing;
  options.uniform_remote_distance_cost = 2U;
  options.ring_hop_distance_cost = 3U;
  options.hierarchy_intra_group_distance_cost = 5U;
  options.hierarchy_inter_group_distance_cost = 11U;
  options.fallback_density_guard_enabled = true;
  options.fallback_density_numerator = 1U;
  options.fallback_density_denominator = 4U;
  options.fallback_routed_byte_weight = 2U;
  options.fallback_message_weight = 3U;
  options.fallback_migration_byte_weight = 100U;
  options.fallback_rank_imbalance_weight = 5U;
  options.fallback_metadata_byte_weight = 1U;
  options.fallback_conversion_byte_weight = 1U;
  options.fallback_minimum_savings = 7U;
  options.metadata_bytes_per_block = 32U;
  options.metadata_bytes_per_orbit = 16U;
  return options;
}

OrbitEvidenceBundle BuildWithOptions(OrbitPolicyOptions options) {
  const std::vector<VirtualEpochTrace> trace = MainTrace();
  return sparseq::orbitscale::BuildOrbitEvidence(
      trace, Geometry(), Provenance(), VirtualProtocolCounters{},
      options, Exactness());
}

OrbitEvidenceBundle BuildMain() {
  return BuildWithOptions(Options());
}

void CheckPredictedCostIdentity(
    const OrbitPolicyPredictedCost& cost,
    const OrbitPolicyOptions& options,
    const std::string& context) {
  Check(
      cost.routed_cost ==
              cost.routed_bytes *
                  options.fallback_routed_byte_weight &&
          cost.message_cost ==
              cost.messages * options.fallback_message_weight &&
          cost.migration_cost ==
              cost.migration_bytes *
                  options.fallback_migration_byte_weight &&
          cost.rank_imbalance_cost ==
              cost.rank_imbalance_units *
                  options.fallback_rank_imbalance_weight &&
          cost.metadata_cost ==
              cost.metadata_bytes *
                  options.fallback_metadata_byte_weight &&
          cost.conversion_cost ==
              cost.conversion_bytes *
                  options.fallback_conversion_byte_weight &&
          cost.total_cost ==
              cost.routed_cost + cost.message_cost +
                  cost.migration_cost +
                  cost.rank_imbalance_cost +
                  cost.metadata_cost +
                  cost.conversion_cost,
      context + " preserves raw, weighted, and total identities");
}

template <typename Mutator>
void CheckEvidenceTamper(Mutator&& mutate,
                         const std::string& message) {
  OrbitEvidenceBundle evidence = BuildMain();
  std::forward<Mutator>(mutate)(evidence);
  CheckThrows<std::invalid_argument>(
      [&evidence]() {
        sparseq::orbitscale::ValidateOrbitEvidence(evidence);
      },
      message);
}

std::size_t CountLines(std::string_view text) {
  return static_cast<std::size_t>(
      std::count(text.begin(), text.end(), '\n'));
}

std::vector<std::vector<std::string>> ParseCsv(
    std::string_view text) {
  std::vector<std::vector<std::string>> records;
  std::vector<std::string> record;
  std::string field;
  bool quoted = false;
  for (std::size_t index = 0U; index < text.size(); ++index) {
    const char character = text[index];
    if (quoted) {
      if (character == '"' && index + 1U < text.size() &&
          text[index + 1U] == '"') {
        field.push_back('"');
        ++index;
      } else if (character == '"') {
        quoted = false;
      } else {
        field.push_back(character);
      }
      continue;
    }
    if (character == '"' && field.empty()) {
      quoted = true;
    } else if (character == ',') {
      record.push_back(std::move(field));
      field.clear();
    } else if (character == '\r' &&
               index + 1U < text.size() &&
               text[index + 1U] == '\n') {
      record.push_back(std::move(field));
      field.clear();
      records.push_back(std::move(record));
      record.clear();
      ++index;
    } else {
      field.push_back(character);
    }
  }
  Check(!quoted && field.empty() && record.empty(),
        "CSV parser consumes complete RFC 4180 records");
  return records;
}

void TestAllSixPoliciesAndExactAccounting() {
  const OrbitEvidenceBundle evidence = BuildMain();
  sparseq::orbitscale::ValidateOrbitEvidence(evidence);
  Check(evidence.semantic_trace.epochs.size() == 3U &&
            evidence.policy_replays.size() == 6U &&
            evidence.rows.size() == 18U,
        "adapter emits all six policy rows per epoch");
  Check(evidence.schema_digest.starts_with(
            "fnv1a64-orbit-evidence-schema-v2:") &&
            evidence.evidence_digest.starts_with(
                "fnv1a64-orbit-evidence-v2:"),
        "schema and evidence have versioned digests");

  constexpr std::array<OrbitPolicyMode, 6U> kModes{
      OrbitPolicyMode::kDenseStaticRangePartition,
      OrbitPolicyMode::kStaticSparseOwner,
      OrbitPolicyMode::kFullReplicaSparse,
      OrbitPolicyMode::kTopologyBlindActiveRouting,
      OrbitPolicyMode::kCertifiedOrbitOwnership,
      OrbitPolicyMode::kSparseToDenseFallback,
  };
  for (std::size_t epoch = 0U; epoch < 3U; ++epoch) {
    for (std::size_t policy = 0U; policy < kModes.size();
         ++policy) {
      const auto& row = evidence.rows[epoch * 6U + policy];
      Check(row.epoch_index == epoch &&
                row.policy == kModes[policy] &&
                row.topology_kind ==
                    OrbitPolicyTopologyKind::kRing,
            "row ordering is epoch-major then policy enum order");
      std::uint64_t topology_cost_sum = 0U;
      for (const std::uint64_t topology_cost :
           row.orbit_owner_topology_costs) {
        topology_cost_sum += topology_cost;
      }
      Check(row.selected_topology_distance_cost ==
                topology_cost_sum &&
                (row.orbit_owner_topology_costs.empty() ||
                 row.orbit_owner_topology_costs.size() ==
                     row.orbit_owner_ranks.size()),
            "topology scores retain orbit order and exact aggregate");
      const auto& cost = row.policy_cost;
      Check(cost.communication_bytes ==
                    cost.routed_bytes + cost.migration_bytes +
                        cost.replica_bytes +
                        cost.sparse_to_dense_conversion_bytes &&
                cost.total_charged_bytes ==
                    cost.communication_bytes +
                        cost.metadata_bytes &&
                cost.total_charged_time_ns ==
                    cost.local_kernel_time_ns +
                        cost.controller_time_ns +
                        cost.rank_imbalance_time_ns,
            "every row preserves exact cost identities");
      const std::uint64_t expected_dense_exchange =
          epoch == 1U ? 16U * kBlockBytes : 0U;
      Check(cost.dense_static_equivalent_bytes ==
                expected_dense_exchange,
            "every row carries the gate-local dense exchange "
            "comparator");
    }
  }

  const auto& first = evidence.rows.front();
  Check(first.input_active_blocks == 2U &&
            first.external_target_mask == 1U &&
            first.output_active_blocks == 4U &&
            first.support_created_blocks == 2U &&
            first.support_deleted_blocks == 0U &&
            first.support_churn_blocks == 2U &&
            first.support_union_blocks == 4U &&
            first.complete_orbit_count == 2U &&
            first.complete_orbit_members == 4U &&
            first.nonempty_input_members == 2U &&
            first.nonempty_output_members == 4U &&
            first.cross_owner_orbits == 1U &&
            first.cross_owner_input_members == 1U &&
            first.observed_routed_state_bytes == kBlockBytes &&
            first.observed_message_count == 5U &&
            first.observed_migration_count == 1U &&
            first.observed_migration_bytes == kBlockBytes,
        "support, complete-orbit, cross-owner, and traffic accounting "
        "is exact");

  for (std::size_t epoch = 0U; epoch < 3U; ++epoch) {
    const auto& fallback = evidence.rows[epoch * 6U + 5U];
    Check(fallback.fallback_epoch == 1U &&
              fallback.fallback_generation == 11U,
          "fallback point is repeated as an auditable replay fact");
  }
  Check(!evidence.rows[5U].converted_to_dense &&
            evidence.rows[11U].converted_to_dense &&
            evidence.rows[17U].dense_before,
        "fallback conversion and one-way dense suffix are explicit");
  const auto& guarded = evidence.rows[5U];
  const auto& converted = evidence.rows[11U];
  const auto& dense_suffix = evidence.rows[17U];
  Check(!guarded.fallback_density_guard_passed &&
            guarded.fallback_reason ==
                OrbitFallbackDecisionReason::kDensityGuardBlocked &&
            guarded.controller_reason == "density_guard_blocked" &&
            guarded.fallback_sparse_representation_bytes == 352U &&
            guarded.fallback_dense_representation_bytes == 2048U &&
            !guarded.fallback_sparse_candidate_owner_ranks.empty() &&
            guarded.fallback_sparse_epochs_considered == 3U &&
            guarded.fallback_dense_epochs_considered == 3U,
        "typed density guard rejection remains distinct from "
        "cost authorization");
  Check(converted.fallback_density_guard_passed &&
            converted.fallback_reason ==
                OrbitFallbackDecisionReason::kDenseCostLower &&
            converted.controller_reason == "dense_cost_lower" &&
            converted.fallback_sparse_representation_bytes == 672U &&
            converted.fallback_dense_representation_bytes == 2048U &&
            !converted.fallback_sparse_candidate_owner_ranks.empty() &&
            converted.fallback_sparse_epochs_considered == 2U &&
            converted.fallback_dense_epochs_considered == 2U &&
            converted.predicted_sparse_current_cost.total_cost >
                converted.predicted_dense_suffix_cost.total_cost &&
            converted.predicted_fallback_savings ==
                converted.predicted_sparse_current_cost.total_cost -
                    converted.predicted_dense_suffix_cost.total_cost,
        "typed cost comparison records the selected dense action");
  Check(dense_suffix.fallback_density_guard_passed &&
            dense_suffix.fallback_reason ==
                OrbitFallbackDecisionReason::
                    kOneWayDenseAlreadyCommitted &&
            dense_suffix.controller_reason ==
                "one_way_dense_already_committed" &&
            dense_suffix.fallback_sparse_representation_bytes == 0U &&
            dense_suffix.fallback_dense_representation_bytes == 0U &&
            dense_suffix.fallback_sparse_candidate_owner_ranks.empty() &&
            dense_suffix.fallback_sparse_epochs_considered == 0U &&
            dense_suffix.fallback_dense_epochs_considered == 0U &&
            dense_suffix.predicted_sparse_current_cost ==
                OrbitPolicyPredictedCost{} &&
            dense_suffix.predicted_dense_suffix_cost ==
                OrbitPolicyPredictedCost{} &&
            dense_suffix.predicted_fallback_savings == 0U,
        "one-way dense suffix has an explicit typed terminal reason");
  CheckPredictedCostIdentity(
      converted.predicted_sparse_current_cost,
      evidence.policy_options, "predicted sparse action");
  CheckPredictedCostIdentity(
      converted.predicted_dense_suffix_cost,
      evidence.policy_options, "predicted dense suffix");
  Check(evidence.policy_options.topology_kind ==
                OrbitPolicyTopologyKind::kRing &&
            evidence.policy_options.uniform_remote_distance_cost == 2U &&
            evidence.policy_options.ring_hop_distance_cost == 3U &&
            evidence.policy_options
                    .hierarchy_intra_group_distance_cost == 5U &&
            evidence.policy_options
                    .hierarchy_inter_group_distance_cost == 11U &&
            evidence.policy_options.fallback_density_guard_enabled &&
            evidence.policy_options.fallback_density_numerator == 1U &&
            evidence.policy_options.fallback_density_denominator == 4U &&
            evidence.policy_options.fallback_routed_byte_weight == 2U &&
            evidence.policy_options.fallback_message_weight == 3U &&
            evidence.policy_options.fallback_migration_byte_weight ==
                100U &&
            evidence.policy_options.fallback_rank_imbalance_weight == 5U &&
            evidence.policy_options.fallback_metadata_byte_weight == 1U &&
            evidence.policy_options.fallback_conversion_byte_weight == 1U &&
            evidence.policy_options.fallback_minimum_savings == 7U &&
            !evidence.rows[4U].orbit_owner_topology_costs.empty(),
        "resolved topology and fallback coefficients remain auditable "
        "evidence");
}

void TestDeterministicRfcSerialization() {
  const OrbitEvidenceBundle evidence = BuildMain();
  const std::string jsonl =
      sparseq::orbitscale::SerializeOrbitEvidenceJsonl(evidence);
  const std::string repeated_jsonl =
      sparseq::orbitscale::SerializeOrbitEvidenceJsonl(evidence);
  const std::string csv =
      sparseq::orbitscale::SerializeOrbitEvidenceCsv(evidence);
  const std::string repeated_csv =
      sparseq::orbitscale::SerializeOrbitEvidenceCsv(evidence);

  Check(jsonl == repeated_jsonl && csv == repeated_csv,
        "serialization is deterministic for one sealed bundle");
  Check(CountLines(jsonl) == 18U &&
            jsonl.find("\"schema_version\":2") !=
                std::string::npos &&
            jsonl.find("\"schema_name\":"
                       "\"sparseq.orbitscale.policy_epoch.v2\"") !=
                std::string::npos &&
            jsonl.find("\"timing_scope\":"
                       "\"excluded_deterministic_zero\"") !=
                std::string::npos &&
            jsonl.find("\"run_id\":\"run,\\\"alpha\\\"\\n\"") !=
                std::string::npos &&
            jsonl.find("\"fallback_epoch\":null") !=
                std::string::npos &&
            jsonl.find("\"fallback_epoch\":1") !=
                std::string::npos &&
            jsonl.find("\"external_target_mask\":1") !=
                std::string::npos &&
            jsonl.find("\"topology_kind\":\"ring\"") !=
                std::string::npos &&
            jsonl.find("\"ring_hop_distance_cost\":3") !=
                std::string::npos &&
            jsonl.find("\"fallback_migration_byte_weight\":100") !=
                std::string::npos &&
            jsonl.find("\"orbit_owner_topology_costs\":[") !=
                std::string::npos &&
            jsonl.find("\"selected_topology_distance_cost\":") !=
                std::string::npos &&
            jsonl.find("\"fallback_reason\":\"dense_cost_lower\"") !=
                std::string::npos &&
            jsonl.find(
                "\"fallback_sparse_representation_bytes\":") !=
                std::string::npos &&
            jsonl.find("\"fallback_dense_representation_bytes\":") !=
                std::string::npos &&
            jsonl.find("\"fallback_density_guard_passed\":true") !=
                std::string::npos &&
            jsonl.find(
                "\"fallback_sparse_candidate_owner_ranks\":[") !=
                std::string::npos &&
            jsonl.find(
                "\"fallback_sparse_epochs_considered\":") !=
                std::string::npos &&
            jsonl.find(
                "\"predicted_sparse_current_cost_total_cost\":") !=
                std::string::npos &&
            jsonl.find(
                "\"predicted_dense_suffix_cost_total_cost\":") !=
                std::string::npos &&
            jsonl.find("\"predicted_fallback_savings\":") !=
                std::string::npos,
        "JSONL has one escaped RFC-valid object per row");
  Check(jsonl.find(":nan") == std::string::npos &&
            jsonl.find(":NaN") == std::string::npos &&
            jsonl.find(":inf") == std::string::npos &&
            jsonl.find(":Infinity") == std::string::npos,
        "JSONL never emits NaN or infinity tokens");

  const std::vector<std::vector<std::string>> records =
      ParseCsv(csv);
  Check(records.size() == 19U && !records.empty(),
        "CSV has one header and eighteen policy rows");
  if (!records.empty()) {
    const std::size_t width = records.front().size();
    Check(width > 100U,
          "CSV exposes the complete audit schema");
    for (const auto& record : records) {
      Check(record.size() == width,
            "CSV header and every row have identical width");
    }
    Check(std::find(records.front().begin(),
                    records.front().end(), "timing_scope") !=
              records.front().end(),
          "CSV includes timing provenance");
    Check(std::find(records.front().begin(),
                    records.front().end(), "topology_kind") !=
                  records.front().end() &&
              std::find(
                  records.front().begin(), records.front().end(),
                  "orbit_owner_topology_costs") !=
                  records.front().end() &&
              std::find(
                  records.front().begin(), records.front().end(),
                  "selected_topology_distance_cost") !=
                  records.front().end(),
          "CSV exposes resolved topology decisions and scores");
    constexpr std::array<std::string_view, 34U>
        kFallbackColumns{
            "fallback_density_guard_passed",
            "fallback_reason",
            "fallback_sparse_representation_bytes",
            "fallback_dense_representation_bytes",
            "fallback_sparse_candidate_owner_ranks",
            "fallback_sparse_epochs_considered",
            "fallback_dense_epochs_considered",
            "predicted_sparse_current_cost_routed_bytes",
            "predicted_sparse_current_cost_messages",
            "predicted_sparse_current_cost_migration_bytes",
            "predicted_sparse_current_cost_rank_imbalance_units",
            "predicted_sparse_current_cost_metadata_bytes",
            "predicted_sparse_current_cost_conversion_bytes",
            "predicted_sparse_current_cost_routed_cost",
            "predicted_sparse_current_cost_message_cost",
            "predicted_sparse_current_cost_migration_cost",
            "predicted_sparse_current_cost_rank_imbalance_cost",
            "predicted_sparse_current_cost_metadata_cost",
            "predicted_sparse_current_cost_conversion_cost",
            "predicted_sparse_current_cost_total_cost",
            "predicted_dense_suffix_cost_routed_bytes",
            "predicted_dense_suffix_cost_messages",
            "predicted_dense_suffix_cost_migration_bytes",
            "predicted_dense_suffix_cost_rank_imbalance_units",
            "predicted_dense_suffix_cost_metadata_bytes",
            "predicted_dense_suffix_cost_conversion_bytes",
            "predicted_dense_suffix_cost_routed_cost",
            "predicted_dense_suffix_cost_message_cost",
            "predicted_dense_suffix_cost_migration_cost",
            "predicted_dense_suffix_cost_rank_imbalance_cost",
            "predicted_dense_suffix_cost_metadata_cost",
            "predicted_dense_suffix_cost_conversion_cost",
            "predicted_dense_suffix_cost_total_cost",
            "predicted_fallback_savings",
        };
    for (const std::string_view column : kFallbackColumns) {
      Check(std::find(records.front().begin(),
                      records.front().end(), column) !=
                records.front().end(),
            std::string("CSV exposes typed fallback column ") +
                std::string(column));
    }
    constexpr std::array<std::string_view, 15U>
        kCoefficientColumns{
            "fallback_density_guard_enabled",
            "fallback_density_numerator",
            "fallback_density_denominator",
            "fallback_routed_byte_weight",
            "fallback_message_weight",
            "fallback_migration_byte_weight",
            "fallback_rank_imbalance_weight",
            "fallback_metadata_byte_weight",
            "fallback_conversion_byte_weight",
            "fallback_minimum_savings",
            "metadata_bytes_per_block",
            "metadata_bytes_per_orbit",
            "controller_base_time_ns",
            "controller_time_per_orbit_ns",
            "controller_time_per_lookahead_orbit_ns",
        };
    for (const std::string_view column : kCoefficientColumns) {
      Check(std::find(records.front().begin(),
                      records.front().end(), column) !=
                records.front().end(),
            std::string("CSV exposes policy coefficient ") +
                std::string(column));
    }
  }
}

void TestRepresentationFootprintEvidenceAndLabelIndependence() {
  OrbitPolicyOptions options = Options();
  options.fallback_migration_byte_weight = 0U;
  options.fallback_metadata_byte_weight = 0U;
  options.metadata_bytes_per_block = 400U;

  const OrbitEvidenceBundle evidence = BuildWithOptions(options);
  const auto& converted = evidence.rows[11U];
  const auto& suffix = evidence.rows[17U];
  Check(converted.converted_to_dense &&
            converted.fallback_reason ==
                OrbitFallbackDecisionReason::
                    kSparseRepresentationNotSmaller &&
            converted.controller_reason ==
                "sparse_representation_not_smaller" &&
            converted.fallback_sparse_representation_bytes == 2144U &&
            converted.fallback_dense_representation_bytes == 2048U &&
            converted.predicted_sparse_current_cost.total_cost <
                converted.predicted_dense_suffix_cost.total_cost,
        "evidence records current-only footprint fallback independent "
        "of the six-term suffix delta");
  Check(suffix.dense_before && suffix.dense_after &&
            !suffix.converted_to_dense &&
            suffix.fallback_reason ==
                OrbitFallbackDecisionReason::
                    kOneWayDenseAlreadyCommitted,
        "footprint-selected evidence retains a one-way dense suffix");

  const std::string jsonl =
      sparseq::orbitscale::SerializeOrbitEvidenceJsonl(evidence);
  Check(jsonl.find(
            "\"fallback_reason\":"
            "\"sparse_representation_not_smaller\"") !=
                std::string::npos &&
            jsonl.find(
                "\"fallback_sparse_representation_bytes\":2144") !=
                std::string::npos &&
            jsonl.find(
                "\"fallback_dense_representation_bytes\":2048") !=
                std::string::npos,
        "JSONL serializes the typed footprint reason and both byte "
        "footprints");

  OrbitEvidenceProvenance relabeled = Provenance();
  relabeled.workload_name = "same-trace-different-workload-label";
  const std::vector<VirtualEpochTrace> trace = MainTrace();
  const OrbitEvidenceBundle relabeled_evidence =
      sparseq::orbitscale::BuildOrbitEvidence(
          trace, Geometry(), std::move(relabeled),
          VirtualProtocolCounters{}, options, Exactness());
  Check(evidence.policy_replays ==
                relabeled_evidence.policy_replays &&
            evidence.rows == relabeled_evidence.rows &&
            evidence.evidence_digest !=
                relabeled_evidence.evidence_digest,
        "workload labels bind provenance but cannot influence current "
        "controller decisions");
}

void TestPolicyOptionsBindEvidenceDigests() {
  const OrbitEvidenceBundle baseline = BuildMain();
  const auto check_changed =
      [&baseline](const OrbitPolicyOptions& options,
                  std::string_view field) {
        const OrbitEvidenceBundle changed =
            BuildWithOptions(options);
        Check(changed.evidence_digest !=
                  baseline.evidence_digest &&
                  changed.policy_replays.front().policy_digest !=
                      baseline.policy_replays.front().policy_digest,
              std::string(field) +
                  " binds evidence and policy configuration digests");
      };

  OrbitPolicyOptions topology_kind = Options();
  topology_kind.topology_kind =
      OrbitPolicyTopologyKind::kUniform;
  check_changed(topology_kind, "topology kind");

  OrbitPolicyOptions uniform_cost = Options();
  ++uniform_cost.uniform_remote_distance_cost;
  check_changed(uniform_cost, "uniform remote distance cost");

  OrbitPolicyOptions ring_cost = Options();
  ++ring_cost.ring_hop_distance_cost;
  check_changed(ring_cost, "ring hop distance cost");

  OrbitPolicyOptions intra_cost = Options();
  ++intra_cost.hierarchy_intra_group_distance_cost;
  check_changed(intra_cost, "hierarchy intra-group distance cost");

  OrbitPolicyOptions inter_cost = Options();
  ++inter_cost.hierarchy_inter_group_distance_cost;
  check_changed(inter_cost, "hierarchy inter-group distance cost");

  OrbitPolicyOptions density_guard = Options();
  density_guard.fallback_density_guard_enabled = false;
  check_changed(density_guard, "fallback density guard");

  OrbitPolicyOptions density_numerator = Options();
  ++density_numerator.fallback_density_numerator;
  check_changed(density_numerator, "fallback density numerator");

  OrbitPolicyOptions density_denominator = Options();
  ++density_denominator.fallback_density_denominator;
  check_changed(density_denominator, "fallback density denominator");

  OrbitPolicyOptions routed_weight = Options();
  ++routed_weight.fallback_routed_byte_weight;
  check_changed(routed_weight, "fallback routed-byte weight");

  OrbitPolicyOptions message_weight = Options();
  ++message_weight.fallback_message_weight;
  check_changed(message_weight, "fallback message weight");

  OrbitPolicyOptions migration_weight = Options();
  ++migration_weight.fallback_migration_byte_weight;
  check_changed(migration_weight, "fallback migration-byte weight");

  OrbitPolicyOptions imbalance_weight = Options();
  ++imbalance_weight.fallback_rank_imbalance_weight;
  check_changed(imbalance_weight, "fallback rank-imbalance weight");

  OrbitPolicyOptions metadata_weight = Options();
  ++metadata_weight.fallback_metadata_byte_weight;
  check_changed(metadata_weight, "fallback metadata-byte weight");

  OrbitPolicyOptions conversion_weight = Options();
  ++conversion_weight.fallback_conversion_byte_weight;
  check_changed(conversion_weight, "fallback conversion-byte weight");

  OrbitPolicyOptions minimum_savings = Options();
  ++minimum_savings.fallback_minimum_savings;
  check_changed(minimum_savings, "fallback minimum savings");
}

void TestMeasuredTimingScope() {
  std::vector<VirtualEpochTrace> trace = MainTrace();
  trace.front().orbits.front().local_kernel_time_ns = 17U;
  OrbitEvidenceProvenance provenance = Provenance();
  provenance.timing_scope =
      "local_virtual_rank_orbit_kernel_steady_clock_only";
  const OrbitEvidenceBundle measured =
      sparseq::orbitscale::BuildOrbitEvidence(
          trace, Geometry(), provenance, VirtualProtocolCounters{},
          Options(), Exactness());
  Check(measured.rows.front().policy_cost.local_kernel_time_ns ==
            17U,
        "measured timing survives semantic sealing and all policy rows");
}

void TestMalformedTraceRejection() {
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace.front().injected_faults.push_back(
        VirtualFaultKind::kDuplicateExecution);
    trace.front().fault_detections = 1U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "fault-contaminated committed trace is rejected");
  }
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace[1U].input_support = {0U, 1U, 2U};
    trace[1U].input_active_blocks = 3U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "support continuity mismatch is rejected");
  }
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace.front().external_target_mask = 3U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "gate-derived mask inconsistent with committed orbit geometry "
        "is rejected");
  }
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace.front().orbits.front().block_members = 1U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "incomplete orbit size is rejected");
  }
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace.front().orbits.pop_back();
    trace.front().routed_state_bytes = 0U;
    trace.front().message_count = 2U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "support member omitted from orbit universe is rejected");
  }
  {
    std::vector<VirtualEpochTrace> trace = MainTrace();
    trace.front().orbits.back().routed_input_bytes = 0U;
    trace.front().routed_state_bytes = 0U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "incorrect routed byte accounting is rejected");
  }
  {
    VirtualProtocolCounters counters;
    counters.double_execution_violations = 1U;
    const std::vector<VirtualEpochTrace> trace = MainTrace();
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(), counters,
                  Options(), Exactness()));
        },
        "semantic violation counters are rejected");
  }
  {
    OrbitEvidenceExactness exactness = Exactness();
    exactness.relative_l2 =
        std::numeric_limits<double>::quiet_NaN();
    const std::vector<VirtualEpochTrace> trace = MainTrace();
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), Provenance(),
                  VirtualProtocolCounters{}, Options(),
                  exactness));
        },
        "NaN exactness metric is rejected before JSON generation");
  }
  {
    OrbitEvidenceProvenance provenance = Provenance();
    provenance.timing_scope =
        "local_virtual_rank_orbit_kernel_steady_clock_only";
    const std::vector<VirtualEpochTrace> trace = MainTrace();
    CheckThrows<std::invalid_argument>(
        [&]() {
          static_cast<void>(
              sparseq::orbitscale::BuildOrbitEvidence(
                  trace, Geometry(), provenance,
                  VirtualProtocolCounters{}, Options(),
                  Exactness()));
        },
        "all-zero timings require explicit excluded test scope");
  }
}

void TestTamperDetection() {
  {
    OrbitEvidenceBundle evidence = BuildMain();
    evidence.rows.front().policy_cost.routed_bytes += 1U;
    CheckThrows<std::invalid_argument>(
        [&]() {
          sparseq::orbitscale::ValidateOrbitEvidence(evidence);
        },
        "row accounting/digest tampering is rejected");
  }
  {
    OrbitEvidenceBundle evidence = BuildMain();
    ++evidence.rows.front().external_target_mask;
    CheckThrows<std::invalid_argument>(
        [&]() {
          sparseq::orbitscale::ValidateOrbitEvidence(evidence);
        },
        "row gate-derived mask tampering is rejected");
  }
  {
    OrbitEvidenceBundle evidence = BuildMain();
    ++evidence.rows[4U].selected_topology_distance_cost;
    CheckThrows<std::invalid_argument>(
        [&]() {
          sparseq::orbitscale::ValidateOrbitEvidence(evidence);
        },
        "row topology-score tampering is rejected");
  }
  {
    OrbitEvidenceBundle evidence = BuildMain();
    ++evidence.policy_options.ring_hop_distance_cost;
    CheckThrows<std::invalid_argument>(
        [&]() {
          sparseq::orbitscale::ValidateOrbitEvidence(evidence);
        },
        "topology coefficient tampering is rejected");
  }

  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        evidence.rows[11U].fallback_density_guard_passed =
            !evidence.rows[11U].fallback_density_guard_passed;
      },
      "fallback guard-result tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        evidence.rows[11U].fallback_reason =
            OrbitFallbackDecisionReason::kNotApplicable;
      },
      "fallback reason tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U]
              .fallback_sparse_representation_bytes;
      },
      "current sparse representation tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U].fallback_dense_representation_bytes;
      },
      "dense representation tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U]
              .fallback_sparse_candidate_owner_ranks.front();
      },
      "fallback sparse candidate-owner tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U].fallback_sparse_epochs_considered;
      },
      "fallback sparse-epoch-count tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U].fallback_dense_epochs_considered;
      },
      "fallback dense-epoch-count tampering is rejected");
  CheckEvidenceTamper(
      [](OrbitEvidenceBundle& evidence) {
        ++evidence.rows[11U].predicted_fallback_savings;
      },
      "predicted fallback-savings tampering is rejected");

  using PredictedMember =
      std::uint64_t OrbitPolicyPredictedCost::*;
  constexpr std::array<PredictedMember, 13U> kPredictedMembers{
      &OrbitPolicyPredictedCost::routed_bytes,
      &OrbitPolicyPredictedCost::messages,
      &OrbitPolicyPredictedCost::migration_bytes,
      &OrbitPolicyPredictedCost::rank_imbalance_units,
      &OrbitPolicyPredictedCost::metadata_bytes,
      &OrbitPolicyPredictedCost::conversion_bytes,
      &OrbitPolicyPredictedCost::routed_cost,
      &OrbitPolicyPredictedCost::message_cost,
      &OrbitPolicyPredictedCost::migration_cost,
      &OrbitPolicyPredictedCost::rank_imbalance_cost,
      &OrbitPolicyPredictedCost::metadata_cost,
      &OrbitPolicyPredictedCost::conversion_cost,
      &OrbitPolicyPredictedCost::total_cost,
  };
  constexpr std::array<std::string_view, 13U>
      kPredictedMemberNames{
          "routed_bytes",
          "messages",
          "migration_bytes",
          "rank_imbalance_units",
          "metadata_bytes",
          "conversion_bytes",
          "routed_cost",
          "message_cost",
          "migration_cost",
          "rank_imbalance_cost",
          "metadata_cost",
          "conversion_cost",
          "total_cost",
      };
  for (std::size_t cost_kind = 0U; cost_kind < 2U;
       ++cost_kind) {
    for (std::size_t component = 0U;
         component < kPredictedMembers.size(); ++component) {
      CheckEvidenceTamper(
          [cost_kind, component,
           member = kPredictedMembers[component]](
              OrbitEvidenceBundle& evidence) {
            OrbitPolicyPredictedCost& cost =
                cost_kind == 0U
                    ? evidence.rows[11U]
                          .predicted_sparse_current_cost
                    : evidence.rows[11U]
                          .predicted_dense_suffix_cost;
            ++(cost.*member);
          },
          std::string(cost_kind == 0U
                          ? "sparse predicted "
                          : "dense predicted ") +
              std::string(kPredictedMemberNames[component]) +
              " tampering is rejected");
    }
  }
}

}  // namespace

int main() {
  TestAllSixPoliciesAndExactAccounting();
  TestDeterministicRfcSerialization();
  TestRepresentationFootprintEvidenceAndLabelIndependence();
  TestPolicyOptionsBindEvidenceDigests();
  TestMeasuredTimingScope();
  TestMalformedTraceRejection();
  TestTamperDetection();
  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "orbit evidence tests passed\n";
  return 0;
}
