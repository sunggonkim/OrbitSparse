#include "sparseq/orbit_evidence.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace sparseq::orbitscale {

namespace {

[[nodiscard]] std::uint64_t SizeToUint64(
    std::size_t value, std::string_view field);
[[nodiscard]] const std::vector<std::string_view>&
SchemaColumns();

[[nodiscard]] std::string JsonString(
    std::string_view value) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string result;
  result.reserve(value.size() + 2U);
  result.push_back('"');
  for (const unsigned char byte : value) {
    switch (byte) {
      case '"':
        result.append("\\\"");
        break;
      case '\\':
        result.append("\\\\");
        break;
      case '\b':
        result.append("\\b");
        break;
      case '\f':
        result.append("\\f");
        break;
      case '\n':
        result.append("\\n");
        break;
      case '\r':
        result.append("\\r");
        break;
      case '\t':
        result.append("\\t");
        break;
      default:
        // Escaping non-ASCII bytes as U+00xx makes output valid UTF-8 JSON
        // even when a provenance label contains arbitrary input bytes.
        if (byte < 0x20U || byte >= 0x80U) {
          result.append("\\u00");
          result.push_back(kHex[(byte >> 4U) & 0x0fU]);
          result.push_back(kHex[byte & 0x0fU]);
        } else {
          result.push_back(static_cast<char>(byte));
        }
        break;
    }
  }
  result.push_back('"');
  return result;
}

[[nodiscard]] std::string CsvString(
    std::string_view value) {
  const bool needs_quotes =
      value.find_first_of(",\"\r\n") != std::string_view::npos;
  if (!needs_quotes) {
    return std::string(value);
  }
  std::string result;
  result.reserve(value.size() + 2U);
  result.push_back('"');
  for (const char character : value) {
    result.push_back(character);
    if (character == '"') {
      result.push_back('"');
    }
  }
  result.push_back('"');
  return result;
}

template <typename Integer>
[[nodiscard]] std::string IntegerString(Integer value) {
  static_assert(std::is_integral_v<Integer>);
  return std::to_string(value);
}

[[nodiscard]] std::string DoubleString(double value) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(
        "JSON/CSV evidence cannot serialize NaN or infinity");
  }
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::setprecision(
                std::numeric_limits<double>::max_digits10)
         << value;
  return stream.str();
}

[[nodiscard]] std::string RatioString(
    std::uint64_t numerator, std::uint64_t denominator) {
  if (denominator == 0U) {
    throw std::invalid_argument(
        "evidence ratio denominator must be positive");
  }
  const long double ratio =
      static_cast<long double>(numerator) /
      static_cast<long double>(denominator);
  if (!std::isfinite(ratio)) {
    throw std::invalid_argument(
        "evidence ratio is not finite");
  }
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream << std::setprecision(
                std::numeric_limits<long double>::max_digits10)
         << ratio;
  return stream.str();
}

template <typename Integer>
[[nodiscard]] std::pair<std::string, std::string>
IntegerArrayStrings(const std::vector<Integer>& values) {
  static_assert(std::is_integral_v<Integer>);
  std::string json = "[";
  std::string csv;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    if (index != 0U) {
      json.push_back(',');
      csv.push_back(';');
    }
    const std::string value = IntegerString(values[index]);
    json.append(value);
    csv.append(value);
  }
  json.push_back(']');
  return {std::move(json), std::move(csv)};
}

struct SerializedField {
  std::string_view name;
  std::string json_value;
  std::string csv_value;
};

class FieldBuilder {
 public:
  void String(std::string_view name, std::string_view value) {
    Add(name, JsonString(value), std::string(value));
  }

  void Uint64(std::string_view name, std::uint64_t value) {
    const std::string encoded = IntegerString(value);
    Add(name, encoded, encoded);
  }

  void Size(std::string_view name, std::size_t value) {
    Uint64(name, SizeToUint64(value, name));
  }

  void Bool(std::string_view name, bool value) {
    const std::string encoded = value ? "true" : "false";
    Add(name, encoded, encoded);
  }

  void Double(std::string_view name, double value) {
    const std::string encoded = DoubleString(value);
    Add(name, encoded, encoded);
  }

  void Ratio(std::string_view name, std::uint64_t numerator,
             std::uint64_t denominator) {
    const std::string encoded =
        RatioString(numerator, denominator);
    Add(name, encoded, encoded);
  }

  void OptionalUint64(
      std::string_view name,
      const std::optional<std::uint64_t>& value) {
    if (!value.has_value()) {
      Add(name, "null", "");
      return;
    }
    Uint64(name, *value);
  }

  template <typename Integer>
  void IntegerArray(std::string_view name,
                    const std::vector<Integer>& values) {
    auto [json, csv] = IntegerArrayStrings(values);
    Add(name, std::move(json), std::move(csv));
  }

  [[nodiscard]] std::vector<SerializedField> Finish() && {
    if (fields_.size() != SchemaColumns().size()) {
      throw std::logic_error(
          "serialized field count disagrees with evidence schema");
    }
    return std::move(fields_);
  }

 private:
  void Add(std::string_view name, std::string json_value,
           std::string csv_value) {
    const auto& columns = SchemaColumns();
    if (fields_.size() >= columns.size() ||
        columns[fields_.size()] != name) {
      throw std::logic_error(
          "serialized field order disagrees with evidence schema");
    }
    fields_.push_back(
        {name, std::move(json_value), std::move(csv_value)});
  }

  std::vector<SerializedField> fields_;
};

[[nodiscard]] std::vector<SerializedField> SerializeFields(
    const OrbitEvidenceBundle& evidence,
    const OrbitEvidenceRow& row) {
  FieldBuilder fields;
  fields.Uint64("schema_version", evidence.schema_version);
  fields.String("schema_name", kOrbitEvidenceSchemaName);
  fields.String("schema_digest", evidence.schema_digest);
  fields.String("evidence_digest", evidence.evidence_digest);
  fields.String("run_id", evidence.provenance.run_id);
  fields.String("source_digest",
                evidence.provenance.source_digest);
  fields.String("build_digest",
                evidence.provenance.build_digest);
  fields.String("binary_digest",
                evidence.provenance.binary_digest);
  fields.String("config_digest",
                evidence.provenance.config_digest);
  fields.String("circuit_digest",
                evidence.provenance.circuit_digest);
  fields.String("workload_name",
                evidence.provenance.workload_name);
  fields.Uint64("seed", evidence.provenance.seed);
  fields.String("precision",
                ToString(evidence.geometry.precision));
  fields.Uint64("num_qubits",
                evidence.geometry.num_qubits);
  fields.Uint64("block_bits", evidence.geometry.block_bits);
  fields.Uint64("logical_block_count",
                evidence.geometry.logical_block_count);
  fields.Uint64("block_bytes",
                evidence.geometry.block_bytes);
  fields.Uint64("virtual_rank_count",
                evidence.geometry.rank_count);
  fields.String("topology_digest",
                evidence.provenance.topology_digest);
  fields.String("topology_kind",
                ToString(row.topology_kind));
  fields.Uint64(
      "uniform_remote_distance_cost",
      evidence.policy_options.uniform_remote_distance_cost);
  fields.Uint64(
      "ring_hop_distance_cost",
      evidence.policy_options.ring_hop_distance_cost);
  fields.Uint64(
      "hierarchy_intra_group_distance_cost",
      evidence.policy_options.hierarchy_intra_group_distance_cost);
  fields.Uint64(
      "hierarchy_inter_group_distance_cost",
      evidence.policy_options.hierarchy_inter_group_distance_cost);
  fields.Bool(
      "fallback_density_guard_enabled",
      evidence.policy_options.fallback_density_guard_enabled);
  fields.Uint64(
      "fallback_density_numerator",
      evidence.policy_options.fallback_density_numerator);
  fields.Uint64(
      "fallback_density_denominator",
      evidence.policy_options.fallback_density_denominator);
  fields.Uint64(
      "fallback_routed_byte_weight",
      evidence.policy_options.fallback_routed_byte_weight);
  fields.Uint64(
      "fallback_message_weight",
      evidence.policy_options.fallback_message_weight);
  fields.Uint64(
      "fallback_migration_byte_weight",
      evidence.policy_options.fallback_migration_byte_weight);
  fields.Uint64(
      "fallback_rank_imbalance_weight",
      evidence.policy_options.fallback_rank_imbalance_weight);
  fields.Uint64(
      "fallback_metadata_byte_weight",
      evidence.policy_options.fallback_metadata_byte_weight);
  fields.Uint64(
      "fallback_conversion_byte_weight",
      evidence.policy_options.fallback_conversion_byte_weight);
  fields.Uint64(
      "fallback_minimum_savings",
      evidence.policy_options.fallback_minimum_savings);
  fields.Uint64(
      "metadata_bytes_per_block",
      evidence.policy_options.metadata_bytes_per_block);
  fields.Uint64(
      "metadata_bytes_per_orbit",
      evidence.policy_options.metadata_bytes_per_orbit);
  fields.Uint64(
      "controller_base_time_ns",
      evidence.policy_options.controller_base_time_ns);
  fields.Uint64(
      "controller_time_per_orbit_ns",
      evidence.policy_options.controller_time_per_orbit_ns);
  fields.Uint64(
      "controller_time_per_lookahead_orbit_ns",
      evidence.policy_options
          .controller_time_per_lookahead_orbit_ns);
  fields.String("controller_version",
                evidence.provenance.controller_version);
  fields.Size("controller_horizon",
              evidence.policy_options.certified_lookahead_epochs);
  fields.String("coefficient_digest",
                evidence.provenance.coefficient_digest);
  fields.String("timing_scope",
                evidence.provenance.timing_scope);
  fields.String("semantic_trace_digest",
                evidence.semantic_trace.digest);
  fields.String("policy_digest", row.policy_digest);
  fields.String("replay_digest", row.replay_digest);
  fields.Uint64("epoch_index", row.epoch_index);
  fields.Uint64("input_generation", row.input_generation);
  fields.Uint64("output_generation", row.output_generation);
  fields.String("gate_name", row.gate_name);
  fields.String("gate_semantic_class",
                ToString(row.semantic_class));
  fields.String("gate_semantic_digest",
                row.gate_semantic_digest);
  fields.Uint64("external_target_mask",
                row.external_target_mask);
  fields.Uint64("input_active_blocks",
                row.input_active_blocks);
  fields.Uint64("output_active_blocks",
                row.output_active_blocks);
  fields.Uint64("input_active_density_numerator",
                row.input_active_blocks);
  fields.Uint64("input_active_density_denominator",
                evidence.geometry.logical_block_count);
  fields.Ratio("input_active_density",
               row.input_active_blocks,
               evidence.geometry.logical_block_count);
  fields.Uint64("output_active_density_numerator",
                row.output_active_blocks);
  fields.Uint64("output_active_density_denominator",
                evidence.geometry.logical_block_count);
  fields.Ratio("output_active_density",
               row.output_active_blocks,
               evidence.geometry.logical_block_count);
  fields.Uint64("support_created_blocks",
                row.support_created_blocks);
  fields.Uint64("support_deleted_blocks",
                row.support_deleted_blocks);
  fields.Uint64("support_churn_blocks",
                row.support_churn_blocks);
  fields.Uint64("support_union_blocks",
                row.support_union_blocks);
  fields.Uint64("support_churn_ratio_numerator",
                row.support_churn_blocks);
  fields.Uint64("support_churn_ratio_denominator",
                row.support_union_blocks);
  fields.Ratio("support_churn_ratio",
               row.support_churn_blocks,
               row.support_union_blocks);
  fields.Uint64("complete_orbit_count",
                row.complete_orbit_count);
  fields.Uint64("complete_orbit_members",
                row.complete_orbit_members);
  fields.Uint64("maximum_complete_orbit_size",
                row.maximum_complete_orbit_size);
  fields.IntegerArray("complete_orbit_sizes",
                      row.complete_orbit_sizes);
  fields.Uint64("nonempty_input_members",
                row.nonempty_input_members);
  fields.Uint64("nonempty_input_ratio_numerator",
                row.nonempty_input_members);
  fields.Uint64("nonempty_input_ratio_denominator",
                row.complete_orbit_members);
  fields.Ratio("nonempty_input_ratio",
               row.nonempty_input_members,
               row.complete_orbit_members);
  fields.Uint64("nonempty_output_members",
                row.nonempty_output_members);
  fields.Uint64("nonempty_output_ratio_numerator",
                row.nonempty_output_members);
  fields.Uint64("nonempty_output_ratio_denominator",
                row.complete_orbit_members);
  fields.Ratio("nonempty_output_ratio",
               row.nonempty_output_members,
               row.complete_orbit_members);
  fields.Uint64("cross_owner_orbits",
                row.cross_owner_orbits);
  fields.Uint64("cross_owner_orbit_ratio_numerator",
                row.cross_owner_orbits);
  fields.Uint64("cross_owner_orbit_ratio_denominator",
                row.complete_orbit_count);
  fields.Ratio("cross_owner_orbit_ratio",
               row.cross_owner_orbits,
               row.complete_orbit_count);
  fields.Uint64("cross_owner_input_members",
                row.cross_owner_input_members);
  fields.Uint64("cross_owner_member_ratio_numerator",
                row.cross_owner_input_members);
  fields.Uint64("cross_owner_member_ratio_denominator",
                row.nonempty_input_members);
  fields.Ratio("cross_owner_member_ratio",
               row.cross_owner_input_members,
               row.nonempty_input_members);
  fields.Uint64("observed_routed_state_bytes",
                row.observed_routed_state_bytes);
  fields.Uint64("observed_message_count",
                row.observed_message_count);
  fields.Uint64("observed_migration_count",
                row.observed_migration_count);
  fields.Uint64("observed_migration_bytes",
                row.observed_migration_bytes);
  fields.Uint64("structural_zero_proposals",
                row.structural_zero_proposals);
  fields.Uint64("epoch_false_zero_vetoes",
                row.epoch_false_zero_vetoes);
  fields.String("policy", ToString(row.policy));
  fields.String("controller_decision",
                row.controller_decision);
  fields.String("controller_reason", row.controller_reason);
  fields.IntegerArray("orbit_owner_ranks",
                      row.orbit_owner_ranks);
  fields.IntegerArray("orbit_owner_topology_costs",
                      row.orbit_owner_topology_costs);
  fields.Uint64("selected_topology_distance_cost",
                row.selected_topology_distance_cost);
  fields.Size("lookahead_epochs_inspected",
              row.lookahead_epochs_inspected);
  fields.Size("lookahead_orbits_inspected",
              row.lookahead_orbits_inspected);
  fields.Bool("dense_before", row.dense_before);
  fields.Bool("dense_after", row.dense_after);
  fields.Bool("converted_to_dense",
              row.converted_to_dense);
  fields.Bool("fallback_density_guard_passed",
              row.fallback_density_guard_passed);
  fields.String("fallback_reason",
                ToString(row.fallback_reason));
  fields.Uint64("fallback_sparse_representation_bytes",
                row.fallback_sparse_representation_bytes);
  fields.Uint64("fallback_dense_representation_bytes",
                row.fallback_dense_representation_bytes);
  fields.IntegerArray(
      "fallback_sparse_candidate_owner_ranks",
      row.fallback_sparse_candidate_owner_ranks);
  fields.Size("fallback_sparse_epochs_considered",
              row.fallback_sparse_epochs_considered);
  fields.Size("fallback_dense_epochs_considered",
              row.fallback_dense_epochs_considered);
  fields.Uint64(
      "predicted_sparse_current_cost_routed_bytes",
      row.predicted_sparse_current_cost.routed_bytes);
  fields.Uint64(
      "predicted_sparse_current_cost_messages",
      row.predicted_sparse_current_cost.messages);
  fields.Uint64(
      "predicted_sparse_current_cost_migration_bytes",
      row.predicted_sparse_current_cost.migration_bytes);
  fields.Uint64(
      "predicted_sparse_current_cost_rank_imbalance_units",
      row.predicted_sparse_current_cost.rank_imbalance_units);
  fields.Uint64(
      "predicted_sparse_current_cost_metadata_bytes",
      row.predicted_sparse_current_cost.metadata_bytes);
  fields.Uint64(
      "predicted_sparse_current_cost_conversion_bytes",
      row.predicted_sparse_current_cost.conversion_bytes);
  fields.Uint64(
      "predicted_sparse_current_cost_routed_cost",
      row.predicted_sparse_current_cost.routed_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_message_cost",
      row.predicted_sparse_current_cost.message_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_migration_cost",
      row.predicted_sparse_current_cost.migration_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_rank_imbalance_cost",
      row.predicted_sparse_current_cost.rank_imbalance_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_metadata_cost",
      row.predicted_sparse_current_cost.metadata_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_conversion_cost",
      row.predicted_sparse_current_cost.conversion_cost);
  fields.Uint64(
      "predicted_sparse_current_cost_total_cost",
      row.predicted_sparse_current_cost.total_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_routed_bytes",
      row.predicted_dense_suffix_cost.routed_bytes);
  fields.Uint64(
      "predicted_dense_suffix_cost_messages",
      row.predicted_dense_suffix_cost.messages);
  fields.Uint64(
      "predicted_dense_suffix_cost_migration_bytes",
      row.predicted_dense_suffix_cost.migration_bytes);
  fields.Uint64(
      "predicted_dense_suffix_cost_rank_imbalance_units",
      row.predicted_dense_suffix_cost.rank_imbalance_units);
  fields.Uint64(
      "predicted_dense_suffix_cost_metadata_bytes",
      row.predicted_dense_suffix_cost.metadata_bytes);
  fields.Uint64(
      "predicted_dense_suffix_cost_conversion_bytes",
      row.predicted_dense_suffix_cost.conversion_bytes);
  fields.Uint64(
      "predicted_dense_suffix_cost_routed_cost",
      row.predicted_dense_suffix_cost.routed_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_message_cost",
      row.predicted_dense_suffix_cost.message_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_migration_cost",
      row.predicted_dense_suffix_cost.migration_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_rank_imbalance_cost",
      row.predicted_dense_suffix_cost.rank_imbalance_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_metadata_cost",
      row.predicted_dense_suffix_cost.metadata_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_conversion_cost",
      row.predicted_dense_suffix_cost.conversion_cost);
  fields.Uint64(
      "predicted_dense_suffix_cost_total_cost",
      row.predicted_dense_suffix_cost.total_cost);
  fields.Uint64("predicted_fallback_savings",
                row.predicted_fallback_savings);
  fields.OptionalUint64("fallback_epoch",
                        row.fallback_epoch);
  fields.OptionalUint64("fallback_generation",
                        row.fallback_generation);
  fields.Uint64("policy_routed_bytes",
                row.policy_cost.routed_bytes);
  fields.Uint64("policy_replica_bytes",
                row.policy_cost.replica_bytes);
  fields.Uint64("dense_static_equivalent_bytes",
                row.policy_cost.dense_static_equivalent_bytes);
  fields.Uint64("policy_message_count",
                row.policy_cost.messages);
  fields.Uint64("policy_migration_count",
                row.policy_cost.migration_count);
  fields.Uint64("policy_migration_bytes",
                row.policy_cost.migration_bytes);
  fields.Uint64("metadata_bytes",
                row.policy_cost.metadata_bytes);
  fields.Uint64("rank_imbalance_time_ns",
                row.policy_cost.rank_imbalance_time_ns);
  fields.Uint64("local_kernel_time_ns",
                row.policy_cost.local_kernel_time_ns);
  fields.Uint64("controller_time_ns",
                row.policy_cost.controller_time_ns);
  fields.Uint64(
      "sparse_to_dense_conversion_bytes",
      row.policy_cost.sparse_to_dense_conversion_bytes);
  fields.Uint64(
      "sparse_to_dense_simultaneous_peak_bytes",
      row.policy_cost.sparse_to_dense_simultaneous_peak_bytes);
  fields.Uint64("communication_bytes",
                row.policy_cost.communication_bytes);
  fields.Uint64("total_charged_bytes",
                row.policy_cost.total_charged_bytes);
  fields.Uint64("total_charged_time_ns",
                row.policy_cost.total_charged_time_ns);
  fields.String("input_support_digest",
                row.input_support_digest);
  fields.String("output_support_digest",
                row.output_support_digest);
  fields.String("ownership_digest_before",
                row.ownership_digest_before);
  fields.String("decision_digest", row.decision_digest);
  fields.String("record_digest", row.record_digest);
  fields.String("reference_backend",
                evidence.exactness.reference_backend);
  fields.String("tolerance", evidence.exactness.tolerance);
  fields.Double("relative_l2",
                evidence.exactness.relative_l2);
  fields.Double("max_absolute_error",
                evidence.exactness.max_absolute_error);
  fields.Double("squared_fidelity",
                evidence.exactness.squared_fidelity);
  fields.Uint64("support_mismatch_count",
                evidence.exactness.support_mismatch_count);
  fields.Bool("exactness_pass",
              evidence.exactness.exactness_pass);

  const VirtualProtocolCounters& counters =
      evidence.protocol_counters;
  fields.Uint64("delayed_messages",
                counters.delayed_messages);
  fields.Uint64("deduplicated_routes",
                counters.deduplicated_routes);
  fields.Uint64("deduplicated_execution_requests",
                counters.deduplicated_execution_requests);
  fields.Uint64("deduplicated_acknowledgements",
                counters.deduplicated_acknowledgements);
  fields.Uint64("rejected_phase_messages",
                counters.rejected_phase_messages);
  fields.Uint64("rejected_stale_messages",
                counters.rejected_stale_messages);
  fields.Uint64("rejected_wrong_version_messages",
                counters.rejected_wrong_version_messages);
  fields.Uint64("rejected_checksum_messages",
                counters.rejected_checksum_messages);
  fields.Uint64("rejected_wrong_block_messages",
                counters.rejected_wrong_block_messages);
  fields.Uint64(
      "rejected_incomplete_directory_lookups",
      counters.rejected_incomplete_directory_lookups);
  fields.Uint64(
      "rejected_support_directory_mismatches",
      counters.rejected_support_directory_mismatches);
  fields.Uint64("retryable_aborts",
                counters.retryable_aborts);
  fields.Uint64("protocol_false_zero_vetoes",
                counters.false_zero_vetoes);
  fields.Uint64("migration_retries",
                counters.migration_retries);
  fields.Uint64("false_zero_violations",
                counters.false_zero_violations);
  fields.Uint64("duplicate_kernel_invocations",
                counters.duplicate_kernel_invocations);
  fields.Uint64("double_execution_violations",
                counters.double_execution_violations);
  fields.Uint64("accepted_stale_messages",
                counters.accepted_stale_messages);
  fields.Uint64("accepted_wrong_version_messages",
                counters.accepted_wrong_version_messages);
  fields.Uint64("lost_updates", counters.lost_updates);
  fields.Uint64("authoritative_owner_conflicts",
                counters.authoritative_owner_conflicts);
  fields.Uint64("present_without_owner",
                counters.present_without_owner);
  fields.Uint64("unfenced_stale_writes",
                counters.unfenced_stale_writes);
  fields.Uint64("partial_epoch_publications",
                counters.partial_epoch_publications);
  fields.Uint64(
      "support_directory_digest_mismatches",
      counters.support_directory_digest_mismatches);
  fields.Uint64("absent_payload_objects",
                counters.absent_payload_objects);
  fields.Uint64("absent_directory_entries",
                counters.absent_directory_entries);
  return std::move(fields).Finish();
}

}  // namespace

std::string SerializeOrbitEvidenceJsonl(
    const OrbitEvidenceBundle& evidence) {
  ValidateOrbitEvidence(evidence);
  std::string result;
  for (const OrbitEvidenceRow& row : evidence.rows) {
    const std::vector<SerializedField> fields =
        SerializeFields(evidence, row);
    result.push_back('{');
    for (std::size_t index = 0U; index < fields.size();
         ++index) {
      if (index != 0U) {
        result.push_back(',');
      }
      result.append(JsonString(fields[index].name));
      result.push_back(':');
      result.append(fields[index].json_value);
    }
    result.append("}\n");
  }
  return result;
}

std::string SerializeOrbitEvidenceCsv(
    const OrbitEvidenceBundle& evidence) {
  ValidateOrbitEvidence(evidence);
  std::string result;
  const auto& columns = SchemaColumns();
  for (std::size_t index = 0U; index < columns.size(); ++index) {
    if (index != 0U) {
      result.push_back(',');
    }
    result.append(CsvString(columns[index]));
  }
  result.append("\r\n");

  for (const OrbitEvidenceRow& row : evidence.rows) {
    const std::vector<SerializedField> fields =
        SerializeFields(evidence, row);
    for (std::size_t index = 0U; index < fields.size();
         ++index) {
      if (index != 0U) {
        result.push_back(',');
      }
      result.append(CsvString(fields[index].csv_value));
    }
    result.append("\r\n");
  }
  return result;
}

namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

constexpr std::array<OrbitPolicyMode, 6U> kAllPolicyModes{
    OrbitPolicyMode::kDenseStaticRangePartition,
    OrbitPolicyMode::kStaticSparseOwner,
    OrbitPolicyMode::kFullReplicaSparse,
    OrbitPolicyMode::kTopologyBlindActiveRouting,
    OrbitPolicyMode::kCertifiedOrbitOwnership,
    OrbitPolicyMode::kSparseToDenseFallback,
};

class StableHasher {
 public:
  void AddByte(unsigned char value) noexcept {
    hash_ ^= value;
    hash_ *= kFnvPrime;
  }

  void AddUint64(std::uint64_t value) noexcept {
    for (std::size_t index = 0U; index < 8U; ++index) {
      AddByte(static_cast<unsigned char>(value & 0xffU));
      value >>= 8U;
    }
  }

  void AddBool(bool value) noexcept {
    AddUint64(value ? 1U : 0U);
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

  void AddString(std::string_view value, std::string_view field) {
    AddSize(value.size(), field);
    for (const unsigned char byte : value) {
      AddByte(byte);
    }
  }

  void AddDouble(double value) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          "non-finite value cannot enter evidence digest");
    }
    AddUint64(std::bit_cast<std::uint64_t>(value));
  }

  [[nodiscard]] std::string Finish(std::string_view prefix) const {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << prefix << std::hex << std::setfill('0')
           << std::setw(16) << hash_;
    return stream.str();
  }

 private:
  std::uint64_t hash_{kFnvOffsetBasis};
};

[[nodiscard]] std::uint64_t CheckedAdd(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t SizeToUint64(
    std::size_t value, std::string_view field) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(std::string(field) + " overflow");
    }
  }
  return static_cast<std::uint64_t>(value);
}

[[nodiscard]] std::uint64_t PowerOfTwo(
    std::uint32_t exponent, std::string_view field) {
  if (exponent >= 64U) {
    throw std::invalid_argument(std::string(field) +
                                " exceeds uint64 geometry");
  }
  return std::uint64_t{1U} << exponent;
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

[[nodiscard]] std::uint64_t PolicyModeCode(
    OrbitPolicyMode mode) {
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
  throw std::invalid_argument(
      "invalid fallback decision reason");
}

[[nodiscard]] std::uint64_t PrecisionCode(
    Precision precision) {
  switch (precision) {
    case Precision::kFp32:
      return 0U;
    case Precision::kFp64:
      return 1U;
  }
  throw std::invalid_argument("invalid evidence precision");
}

void ValidateGeometry(const OrbitEvidenceGeometry& geometry) {
  if (geometry.logical_block_count == 0U ||
      geometry.block_bytes == 0U) {
    throw std::invalid_argument(
        "evidence geometry counts must be positive");
  }
  if (geometry.rank_count == 0U ||
      geometry.rank_count > kMaximumOrbitPolicyRanks) {
    throw std::invalid_argument(
        "evidence rank count is outside the supported range");
  }
  if (geometry.num_qubits == 0U ||
      geometry.block_bits > geometry.num_qubits) {
    throw std::invalid_argument(
        "evidence qubit/block geometry is invalid");
  }
  const std::uint64_t expected_blocks = PowerOfTwo(
      geometry.num_qubits - geometry.block_bits,
      "logical block count");
  if (geometry.logical_block_count != expected_blocks) {
    throw std::invalid_argument(
        "logical_block_count disagrees with qubit geometry");
  }
  const std::uint64_t scalar_bytes =
      PrecisionCode(geometry.precision) == 0U ? 8U : 16U;
  const std::uint64_t expected_block_bytes = CheckedMultiply(
      PowerOfTwo(geometry.block_bits, "block size"),
      scalar_bytes, "native block bytes");
  if (geometry.block_bytes != expected_block_bytes) {
    throw std::invalid_argument(
        "block_bytes disagrees with precision/block geometry");
  }
}

void RequireNonempty(std::string_view value,
                     std::string_view field) {
  if (value.empty()) {
    throw std::invalid_argument(std::string(field) +
                                " must be nonempty");
  }
}

void ValidateProvenance(
    const OrbitEvidenceProvenance& provenance) {
  RequireNonempty(provenance.run_id, "run_id");
  RequireNonempty(provenance.source_digest, "source_digest");
  RequireNonempty(provenance.build_digest, "build_digest");
  RequireNonempty(provenance.binary_digest, "binary_digest");
  RequireNonempty(provenance.config_digest, "config_digest");
  RequireNonempty(provenance.circuit_digest, "circuit_digest");
  RequireNonempty(provenance.workload_name, "workload_name");
  RequireNonempty(provenance.topology_digest, "topology_digest");
  RequireNonempty(provenance.controller_version,
                  "controller_version");
  RequireNonempty(provenance.coefficient_digest,
                  "coefficient_digest");
  RequireNonempty(provenance.timing_scope, "timing_scope");
}

void ValidateExactness(
    const OrbitEvidenceExactness& exactness) {
  RequireNonempty(exactness.reference_backend,
                  "reference_backend");
  RequireNonempty(exactness.tolerance, "exactness tolerance");
  if (!std::isfinite(exactness.relative_l2) ||
      !std::isfinite(exactness.max_absolute_error) ||
      !std::isfinite(exactness.squared_fidelity) ||
      exactness.relative_l2 < 0.0 ||
      exactness.max_absolute_error < 0.0 ||
      exactness.squared_fidelity < 0.0) {
    throw std::invalid_argument(
        "exactness metrics must be finite and nonnegative");
  }
  if (!exactness.exactness_pass ||
      exactness.support_mismatch_count != 0U) {
    throw std::invalid_argument(
        "failed exactness cannot be used as policy evidence");
  }
}

[[nodiscard]] bool HasFaultDetection(
    const VirtualProtocolCounters& counters) noexcept {
  return counters.delayed_messages != 0U ||
         counters.deduplicated_routes != 0U ||
         counters.deduplicated_execution_requests != 0U ||
         counters.deduplicated_acknowledgements != 0U ||
         counters.rejected_phase_messages != 0U ||
         counters.rejected_stale_messages != 0U ||
         counters.rejected_wrong_version_messages != 0U ||
         counters.rejected_checksum_messages != 0U ||
         counters.rejected_wrong_block_messages != 0U ||
         counters.rejected_incomplete_directory_lookups != 0U ||
         counters.rejected_support_directory_mismatches != 0U ||
         counters.retryable_aborts != 0U ||
         counters.migration_retries != 0U;
}

[[nodiscard]] bool HasSemanticViolation(
    const VirtualProtocolCounters& counters) noexcept {
  return counters.false_zero_violations != 0U ||
         counters.duplicate_kernel_invocations != 0U ||
         counters.double_execution_violations != 0U ||
         counters.accepted_stale_messages != 0U ||
         counters.accepted_wrong_version_messages != 0U ||
         counters.lost_updates != 0U ||
         counters.authoritative_owner_conflicts != 0U ||
         counters.present_without_owner != 0U ||
         counters.unfenced_stale_writes != 0U ||
         counters.partial_epoch_publications != 0U ||
         counters.support_directory_digest_mismatches != 0U ||
         counters.absent_payload_objects != 0U ||
         counters.absent_directory_entries != 0U;
}

void ValidateProtocolCounters(
    const VirtualProtocolCounters& counters) {
  if (HasFaultDetection(counters)) {
    throw std::invalid_argument(
        "fault-injection telemetry cannot enter clean policy evidence");
  }
  if (HasSemanticViolation(counters)) {
    throw std::invalid_argument(
        "semantic violations cannot enter policy evidence");
  }
}

void ValidateSortedUniqueSupport(
    const std::vector<std::uint64_t>& support,
    std::uint64_t logical_block_count,
    std::string_view field) {
  if (!std::is_sorted(support.begin(), support.end()) ||
      std::adjacent_find(support.begin(), support.end()) !=
          support.end()) {
    throw std::invalid_argument(std::string(field) +
                                " must be sorted and unique");
  }
  if (!support.empty() &&
      support.back() >= logical_block_count) {
    throw std::invalid_argument(std::string(field) +
                                " contains an out-of-range block");
  }
}

[[nodiscard]] std::uint64_t IntersectionCount(
    const std::vector<std::uint64_t>& left,
    const std::vector<std::uint64_t>& right) {
  std::uint64_t count = 0U;
  auto left_it = left.begin();
  auto right_it = right.begin();
  while (left_it != left.end() && right_it != right.end()) {
    if (*left_it < *right_it) {
      ++left_it;
    } else if (*right_it < *left_it) {
      ++right_it;
    } else {
      count = CheckedAdd(count, 1U, "support intersection");
      ++left_it;
      ++right_it;
    }
  }
  return count;
}

struct ConvertedTrace {
  SealedOrbitSemanticTrace semantic_trace;
  std::vector<OrbitEvidenceRow> common_rows;
};

[[nodiscard]] ConvertedTrace ConvertCommittedEpochs(
    std::span<const VirtualEpochTrace> committed_epochs,
    const OrbitEvidenceGeometry& geometry,
    const VirtualProtocolCounters& protocol_counters) {
  if (committed_epochs.empty()) {
    throw std::invalid_argument(
        "policy evidence requires at least one committed epoch");
  }

  ConvertedTrace converted;
  converted.semantic_trace.logical_block_count =
      geometry.logical_block_count;
  converted.semantic_trace.block_bytes = geometry.block_bytes;
  converted.semantic_trace.rank_count = geometry.rank_count;
  converted.semantic_trace.epochs.reserve(committed_epochs.size());
  converted.common_rows.reserve(committed_epochs.size());

  std::uint64_t accumulated_false_zero_vetoes = 0U;
  for (std::size_t position = 0U;
       position < committed_epochs.size(); ++position) {
    const VirtualEpochTrace& source = committed_epochs[position];
    const std::uint64_t expected_index =
        SizeToUint64(position, "committed epoch index");
    if (source.gate_index != expected_index) {
      throw std::invalid_argument(
          "committed gate indices must be contiguous from zero");
    }
    RequireNonempty(source.gate_name, "committed gate name");
    RequireNonempty(source.gate_semantic_digest,
                    "committed gate semantic digest");
    static_cast<void>(SemanticClassCode(source.semantic_class));
    if (source.input_generation ==
            std::numeric_limits<std::uint64_t>::max() ||
        source.output_generation != source.input_generation + 1U) {
      throw std::invalid_argument(
          "committed generation transition is not exactly one");
    }
    if (position != 0U) {
      const VirtualEpochTrace& previous =
          committed_epochs[position - 1U];
      if (previous.output_generation != source.input_generation ||
          previous.output_support != source.input_support) {
        throw std::invalid_argument(
            "committed epoch generation/support is discontinuous");
      }
    }
    if (source.attempts != 1U ||
        source.aborted_attempts != 0U ||
        source.fault_detections != 0U ||
        !source.injected_faults.empty()) {
      throw std::invalid_argument(
          "retry- or fault-contaminated epoch is not policy evidence");
    }

    ValidateSortedUniqueSupport(
        source.input_support, geometry.logical_block_count,
        "committed input support");
    ValidateSortedUniqueSupport(
        source.output_support, geometry.logical_block_count,
        "committed output support");
    if (source.input_support.empty() ||
        source.output_support.empty()) {
      throw std::invalid_argument(
          "committed quantum support must be nonempty");
    }
    if (source.input_active_blocks !=
            SizeToUint64(source.input_support.size(),
                         "input active blocks") ||
        source.output_active_blocks !=
            SizeToUint64(source.output_support.size(),
                         "output active blocks")) {
      throw std::invalid_argument(
          "active-block counts disagree with support snapshots");
    }
    if (source.orbits.empty()) {
      throw std::invalid_argument(
          "committed epoch has no complete orbit geometry");
    }

    OrbitSemanticEpochTrace semantic_epoch;
    semantic_epoch.epoch_index = expected_index;
    semantic_epoch.semantic_class = source.semantic_class;
    semantic_epoch.gate_semantic_digest =
        source.gate_semantic_digest;
    semantic_epoch.external_target_mask =
        source.external_target_mask;
    semantic_epoch.input_support = source.input_support;
    semantic_epoch.output_support = source.output_support;
    semantic_epoch.orbits.reserve(source.orbits.size());

    OrbitEvidenceRow common;
    common.epoch_index = expected_index;
    common.input_generation = source.input_generation;
    common.output_generation = source.output_generation;
    common.semantic_class = source.semantic_class;
    common.gate_name = source.gate_name;
    common.gate_semantic_digest =
        source.gate_semantic_digest;
    common.external_target_mask =
        source.external_target_mask;
    common.input_active_blocks = source.input_active_blocks;
    common.output_active_blocks = source.output_active_blocks;
    common.complete_orbit_count =
        SizeToUint64(source.orbits.size(), "complete orbit count");
    common.observed_routed_state_bytes =
        source.routed_state_bytes;
    common.observed_message_count = source.message_count;
    common.observed_migration_count = source.migration_count;
    common.observed_migration_bytes = source.migration_bytes;
    common.structural_zero_proposals =
        source.structural_zero_proposals;
    common.epoch_false_zero_vetoes =
        source.false_zero_vetoes;

    std::vector<std::uint64_t> orbit_universe;
    std::uint64_t previous_orbit_id = 0U;
    bool have_previous_orbit = false;
    std::uint64_t expected_routed_bytes = 0U;
    std::uint64_t expected_messages = 0U;

    for (const VirtualOrbitTrace& orbit : source.orbits) {
      if (have_previous_orbit &&
          orbit.canonical_orbit_id <= previous_orbit_id) {
        throw std::invalid_argument(
            "committed orbit identifiers must be strictly increasing");
      }
      previous_orbit_id = orbit.canonical_orbit_id;
      have_previous_orbit = true;
      if (orbit.block_member_ids.empty() ||
          orbit.block_members !=
              SizeToUint64(orbit.block_member_ids.size(),
                           "complete orbit size") ||
          (orbit.block_members != 1U &&
           orbit.block_members != 2U &&
           orbit.block_members != 4U)) {
        throw std::invalid_argument(
            "committed orbit is not a complete one/two-target orbit");
      }
      ValidateSortedUniqueSupport(
          orbit.block_member_ids, geometry.logical_block_count,
          "complete orbit members");
      if (orbit.canonical_orbit_id !=
              orbit.block_member_ids.front() ||
          orbit.canonical_owner_rank >= geometry.rank_count) {
        throw std::invalid_argument(
            "committed orbit identity/owner is invalid");
      }

      const std::uint64_t present_input = IntersectionCount(
          orbit.block_member_ids, source.input_support);
      const std::uint64_t present_output = IntersectionCount(
          orbit.block_member_ids, source.output_support);
      if (present_input == 0U ||
          orbit.present_input_members != present_input ||
          orbit.routed_input_members > present_input) {
        throw std::invalid_argument(
            "committed orbit presence accounting is inconsistent");
      }
      const std::uint64_t routed_bytes = CheckedMultiply(
          orbit.routed_input_members, geometry.block_bytes,
          "orbit routed input bytes");
      if (orbit.routed_input_bytes != routed_bytes ||
          orbit.attempted_deliveries !=
              CheckedAdd(orbit.routed_input_members, 1U,
                         "orbit attempted deliveries") ||
          orbit.accepted_deliveries !=
              orbit.routed_input_members ||
          orbit.kernel_invocations != 1U ||
          orbit.prepared_results != 1U ||
          orbit.committed_executions != 1U ||
          orbit.rejected_messages != 0U) {
        throw std::invalid_argument(
            "committed orbit protocol accounting is inconsistent");
      }

      expected_routed_bytes = CheckedAdd(
          expected_routed_bytes, orbit.routed_input_bytes,
          "epoch routed input bytes");
      expected_messages = CheckedAdd(
          expected_messages,
          CheckedAdd(orbit.routed_input_members, 2U,
                     "orbit message count"),
          "epoch message count");
      common.complete_orbit_members = CheckedAdd(
          common.complete_orbit_members, orbit.block_members,
          "complete orbit members");
      common.maximum_complete_orbit_size =
          std::max(common.maximum_complete_orbit_size,
                   orbit.block_members);
      common.complete_orbit_sizes.push_back(
          orbit.block_members);
      common.nonempty_input_members = CheckedAdd(
          common.nonempty_input_members, present_input,
          "nonempty input orbit members");
      common.nonempty_output_members = CheckedAdd(
          common.nonempty_output_members, present_output,
          "nonempty output orbit members");
      common.cross_owner_input_members = CheckedAdd(
          common.cross_owner_input_members,
          orbit.routed_input_members,
          "cross-owner input members");
      if (orbit.routed_input_members != 0U) {
        common.cross_owner_orbits = CheckedAdd(
            common.cross_owner_orbits, 1U,
            "cross-owner orbit count");
      }

      LogicalBlockOrbitTrace logical_orbit;
      logical_orbit.orbit_id = orbit.canonical_orbit_id;
      logical_orbit.logical_block_ids =
          orbit.block_member_ids;
      logical_orbit.local_kernel_time_ns =
          orbit.local_kernel_time_ns;
      semantic_epoch.orbits.push_back(
          std::move(logical_orbit));
      orbit_universe.insert(
          orbit_universe.end(), orbit.block_member_ids.begin(),
          orbit.block_member_ids.end());
    }

    if (source.routed_state_bytes != expected_routed_bytes ||
        source.message_count != expected_messages ||
        source.migration_bytes !=
            CheckedMultiply(source.migration_count,
                            geometry.block_bytes,
                            "epoch migration bytes")) {
      throw std::invalid_argument(
          "committed epoch traffic accounting is inconsistent");
    }
    if (source.structural_zero_proposals <
        source.false_zero_vetoes) {
      throw std::invalid_argument(
          "false-zero vetoes exceed structural-zero proposals");
    }

    std::sort(orbit_universe.begin(), orbit_universe.end());
    if (std::adjacent_find(orbit_universe.begin(),
                           orbit_universe.end()) !=
        orbit_universe.end()) {
      throw std::invalid_argument(
          "logical block occurs in multiple committed orbits");
    }
    for (const std::uint64_t block : source.input_support) {
      if (!std::binary_search(orbit_universe.begin(),
                              orbit_universe.end(), block)) {
        throw std::invalid_argument(
            "input support is absent from complete orbit geometry");
      }
    }
    for (const std::uint64_t block : source.output_support) {
      if (!std::binary_search(orbit_universe.begin(),
                              orbit_universe.end(), block)) {
        throw std::invalid_argument(
            "output support is absent from complete orbit geometry");
      }
    }

    const std::uint64_t retained = IntersectionCount(
        source.input_support, source.output_support);
    common.support_created_blocks =
        source.output_active_blocks - retained;
    common.support_deleted_blocks =
        source.input_active_blocks - retained;
    common.support_churn_blocks = CheckedAdd(
        common.support_created_blocks,
        common.support_deleted_blocks, "support churn");
    common.support_union_blocks = CheckedAdd(
        retained, CheckedAdd(common.support_created_blocks,
                             common.support_deleted_blocks,
                             "support union additions"),
        "support union");

    accumulated_false_zero_vetoes = CheckedAdd(
        accumulated_false_zero_vetoes,
        source.false_zero_vetoes,
        "aggregate false-zero vetoes");
    converted.semantic_trace.epochs.push_back(
        std::move(semantic_epoch));
    converted.common_rows.push_back(std::move(common));
  }

  if (accumulated_false_zero_vetoes !=
      protocol_counters.false_zero_vetoes) {
    throw std::invalid_argument(
        "epoch and protocol false-zero veto counts disagree");
  }
  converted.semantic_trace = SealOrbitSemanticTrace(
      std::move(converted.semantic_trace));
  return converted;
}

[[nodiscard]] std::string ControllerDecision(
    OrbitPolicyMode mode,
    const OrbitPolicyEpochDecision& decision) {
  switch (mode) {
    case OrbitPolicyMode::kDenseStaticRangePartition:
      return "execute_dense_static_range";
    case OrbitPolicyMode::kStaticSparseOwner:
      return "route_to_static_sparse_owner";
    case OrbitPolicyMode::kFullReplicaSparse:
      return "replicate_complete_active_support";
    case OrbitPolicyMode::kTopologyBlindActiveRouting:
      return "route_to_topology_blind_owner";
    case OrbitPolicyMode::kCertifiedOrbitOwnership:
      return decision.cost.migration_count == 0U
                 ? "keep_or_colocate_without_migration"
                 : "migrate_and_colocate_complete_orbits";
    case OrbitPolicyMode::kSparseToDenseFallback:
      if (decision.converted_to_dense) {
        return "convert_sparse_to_dense";
      }
      return decision.dense_before ? "continue_dense_suffix"
                                   : "continue_sparse";
  }
  throw std::invalid_argument("invalid orbit policy mode");
}

[[nodiscard]] std::string ControllerReason(
    OrbitPolicyMode mode,
    const OrbitPolicyEpochDecision& decision) {
  switch (mode) {
    case OrbitPolicyMode::kDenseStaticRangePartition:
      return "fixed_dense_range_baseline";
    case OrbitPolicyMode::kStaticSparseOwner:
      return "stable_fnv1a64_logical_block_mapping";
    case OrbitPolicyMode::kFullReplicaSparse:
      return "full_active_support_replica_baseline";
    case OrbitPolicyMode::kTopologyBlindActiveRouting:
      return "gate_digest_orbit_hash_without_lookahead";
    case OrbitPolicyMode::kCertifiedOrbitOwnership:
      return decision.cost.migration_count == 0U
                 ? "bounded_lookahead_selected_resident_or_balanced_owner"
                 : "bounded_lookahead_selected_lower_charged_colocation";
    case OrbitPolicyMode::kSparseToDenseFallback:
      return ToString(decision.fallback_reason);
  }
  throw std::invalid_argument("invalid orbit policy mode");
}

[[nodiscard]] std::optional<std::size_t> FallbackPosition(
    const OrbitPolicyReplayResult& replay) {
  for (std::size_t position = 0U;
       position < replay.epochs.size(); ++position) {
    if (replay.epochs[position].converted_to_dense) {
      return position;
    }
  }
  return std::nullopt;
}

void HashUint64Vector(
    StableHasher& hasher,
    const std::vector<std::uint64_t>& values,
    std::string_view field) {
  hasher.AddSize(values.size(), field);
  for (const std::uint64_t value : values) {
    hasher.AddUint64(value);
  }
}

void HashUint32Vector(
    StableHasher& hasher,
    const std::vector<std::uint32_t>& values,
    std::string_view field) {
  hasher.AddSize(values.size(), field);
  for (const std::uint32_t value : values) {
    hasher.AddUint64(value);
  }
}

void HashOptionalUint64(
    StableHasher& hasher,
    const std::optional<std::uint64_t>& value) {
  hasher.AddBool(value.has_value());
  if (value.has_value()) {
    hasher.AddUint64(*value);
  }
}

void HashCost(StableHasher& hasher,
              const OrbitPolicyCost& cost) {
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

void HashPredictedCost(
    StableHasher& hasher,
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

void HashProtocolCounters(
    StableHasher& hasher,
    const VirtualProtocolCounters& counters) {
  hasher.AddUint64(counters.delayed_messages);
  hasher.AddUint64(counters.deduplicated_routes);
  hasher.AddUint64(
      counters.deduplicated_execution_requests);
  hasher.AddUint64(
      counters.deduplicated_acknowledgements);
  hasher.AddUint64(counters.rejected_phase_messages);
  hasher.AddUint64(counters.rejected_stale_messages);
  hasher.AddUint64(
      counters.rejected_wrong_version_messages);
  hasher.AddUint64(counters.rejected_checksum_messages);
  hasher.AddUint64(counters.rejected_wrong_block_messages);
  hasher.AddUint64(
      counters.rejected_incomplete_directory_lookups);
  hasher.AddUint64(
      counters.rejected_support_directory_mismatches);
  hasher.AddUint64(counters.retryable_aborts);
  hasher.AddUint64(counters.false_zero_vetoes);
  hasher.AddUint64(counters.migration_retries);
  hasher.AddUint64(counters.false_zero_violations);
  hasher.AddUint64(
      counters.duplicate_kernel_invocations);
  hasher.AddUint64(
      counters.double_execution_violations);
  hasher.AddUint64(counters.accepted_stale_messages);
  hasher.AddUint64(
      counters.accepted_wrong_version_messages);
  hasher.AddUint64(counters.lost_updates);
  hasher.AddUint64(
      counters.authoritative_owner_conflicts);
  hasher.AddUint64(counters.present_without_owner);
  hasher.AddUint64(counters.unfenced_stale_writes);
  hasher.AddUint64(
      counters.partial_epoch_publications);
  hasher.AddUint64(
      counters.support_directory_digest_mismatches);
  hasher.AddUint64(counters.absent_payload_objects);
  hasher.AddUint64(counters.absent_directory_entries);
}

void HashPolicyOptions(
    StableHasher& hasher,
    const OrbitPolicyOptions& options) {
  hasher.AddSize(options.certified_lookahead_epochs,
                 "evidence lookahead epochs");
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
}

[[nodiscard]] const std::vector<std::string_view>&
SchemaColumns() {
  static const std::vector<std::string_view> columns{
      "schema_version",
      "schema_name",
      "schema_digest",
      "evidence_digest",
      "run_id",
      "source_digest",
      "build_digest",
      "binary_digest",
      "config_digest",
      "circuit_digest",
      "workload_name",
      "seed",
      "precision",
      "num_qubits",
      "block_bits",
      "logical_block_count",
      "block_bytes",
      "virtual_rank_count",
      "topology_digest",
      "topology_kind",
      "uniform_remote_distance_cost",
      "ring_hop_distance_cost",
      "hierarchy_intra_group_distance_cost",
      "hierarchy_inter_group_distance_cost",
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
      "controller_version",
      "controller_horizon",
      "coefficient_digest",
      "timing_scope",
      "semantic_trace_digest",
      "policy_digest",
      "replay_digest",
      "epoch_index",
      "input_generation",
      "output_generation",
      "gate_name",
      "gate_semantic_class",
      "gate_semantic_digest",
      "external_target_mask",
      "input_active_blocks",
      "output_active_blocks",
      "input_active_density_numerator",
      "input_active_density_denominator",
      "input_active_density",
      "output_active_density_numerator",
      "output_active_density_denominator",
      "output_active_density",
      "support_created_blocks",
      "support_deleted_blocks",
      "support_churn_blocks",
      "support_union_blocks",
      "support_churn_ratio_numerator",
      "support_churn_ratio_denominator",
      "support_churn_ratio",
      "complete_orbit_count",
      "complete_orbit_members",
      "maximum_complete_orbit_size",
      "complete_orbit_sizes",
      "nonempty_input_members",
      "nonempty_input_ratio_numerator",
      "nonempty_input_ratio_denominator",
      "nonempty_input_ratio",
      "nonempty_output_members",
      "nonempty_output_ratio_numerator",
      "nonempty_output_ratio_denominator",
      "nonempty_output_ratio",
      "cross_owner_orbits",
      "cross_owner_orbit_ratio_numerator",
      "cross_owner_orbit_ratio_denominator",
      "cross_owner_orbit_ratio",
      "cross_owner_input_members",
      "cross_owner_member_ratio_numerator",
      "cross_owner_member_ratio_denominator",
      "cross_owner_member_ratio",
      "observed_routed_state_bytes",
      "observed_message_count",
      "observed_migration_count",
      "observed_migration_bytes",
      "structural_zero_proposals",
      "epoch_false_zero_vetoes",
      "policy",
      "controller_decision",
      "controller_reason",
      "orbit_owner_ranks",
      "orbit_owner_topology_costs",
      "selected_topology_distance_cost",
      "lookahead_epochs_inspected",
      "lookahead_orbits_inspected",
      "dense_before",
      "dense_after",
      "converted_to_dense",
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
      "fallback_epoch",
      "fallback_generation",
      "policy_routed_bytes",
      "policy_replica_bytes",
      "dense_static_equivalent_bytes",
      "policy_message_count",
      "policy_migration_count",
      "policy_migration_bytes",
      "metadata_bytes",
      "rank_imbalance_time_ns",
      "local_kernel_time_ns",
      "controller_time_ns",
      "sparse_to_dense_conversion_bytes",
      "sparse_to_dense_simultaneous_peak_bytes",
      "communication_bytes",
      "total_charged_bytes",
      "total_charged_time_ns",
      "input_support_digest",
      "output_support_digest",
      "ownership_digest_before",
      "decision_digest",
      "record_digest",
      "reference_backend",
      "tolerance",
      "relative_l2",
      "max_absolute_error",
      "squared_fidelity",
      "support_mismatch_count",
      "exactness_pass",
      "delayed_messages",
      "deduplicated_routes",
      "deduplicated_execution_requests",
      "deduplicated_acknowledgements",
      "rejected_phase_messages",
      "rejected_stale_messages",
      "rejected_wrong_version_messages",
      "rejected_checksum_messages",
      "rejected_wrong_block_messages",
      "rejected_incomplete_directory_lookups",
      "rejected_support_directory_mismatches",
      "retryable_aborts",
      "protocol_false_zero_vetoes",
      "migration_retries",
      "false_zero_violations",
      "duplicate_kernel_invocations",
      "double_execution_violations",
      "accepted_stale_messages",
      "accepted_wrong_version_messages",
      "lost_updates",
      "authoritative_owner_conflicts",
      "present_without_owner",
      "unfenced_stale_writes",
      "partial_epoch_publications",
      "support_directory_digest_mismatches",
      "absent_payload_objects",
      "absent_directory_entries",
  };
  return columns;
}

[[nodiscard]] std::string ComputeSchemaDigest() {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbitscale-evidence-schema-v2";
  hasher.AddString(kDomain, "evidence schema domain");
  hasher.AddUint64(kOrbitEvidenceSchemaVersion);
  hasher.AddString(kOrbitEvidenceSchemaName,
                   "evidence schema name");
  const auto& columns = SchemaColumns();
  hasher.AddSize(columns.size(), "evidence schema columns");
  for (const std::string_view column : columns) {
    hasher.AddString(column, "evidence schema column");
  }
  return hasher.Finish("fnv1a64-orbit-evidence-schema-v2:");
}

void HashRow(StableHasher& hasher,
             const OrbitEvidenceRow& row) {
  hasher.AddUint64(row.epoch_index);
  hasher.AddUint64(row.input_generation);
  hasher.AddUint64(row.output_generation);
  hasher.AddUint64(SemanticClassCode(row.semantic_class));
  hasher.AddString(row.gate_name, "evidence gate name");
  hasher.AddString(row.gate_semantic_digest,
                   "evidence gate digest");
  hasher.AddUint64(row.external_target_mask);
  hasher.AddUint64(row.input_active_blocks);
  hasher.AddUint64(row.output_active_blocks);
  hasher.AddUint64(row.support_created_blocks);
  hasher.AddUint64(row.support_deleted_blocks);
  hasher.AddUint64(row.support_churn_blocks);
  hasher.AddUint64(row.support_union_blocks);
  hasher.AddUint64(row.complete_orbit_count);
  hasher.AddUint64(row.complete_orbit_members);
  hasher.AddUint64(row.maximum_complete_orbit_size);
  HashUint64Vector(hasher, row.complete_orbit_sizes,
                   "evidence orbit sizes");
  hasher.AddUint64(row.nonempty_input_members);
  hasher.AddUint64(row.nonempty_output_members);
  hasher.AddUint64(row.cross_owner_orbits);
  hasher.AddUint64(row.cross_owner_input_members);
  hasher.AddUint64(row.observed_routed_state_bytes);
  hasher.AddUint64(row.observed_message_count);
  hasher.AddUint64(row.observed_migration_count);
  hasher.AddUint64(row.observed_migration_bytes);
  hasher.AddUint64(row.structural_zero_proposals);
  hasher.AddUint64(row.epoch_false_zero_vetoes);
  hasher.AddUint64(PolicyModeCode(row.policy));
  hasher.AddString(row.controller_decision,
                   "controller decision");
  hasher.AddString(row.controller_reason,
                   "controller reason");
  HashUint32Vector(hasher, row.orbit_owner_ranks,
                   "evidence orbit owners");
  hasher.AddUint64(TopologyKindCode(row.topology_kind));
  HashUint64Vector(hasher, row.orbit_owner_topology_costs,
                   "evidence selected topology costs");
  hasher.AddUint64(row.selected_topology_distance_cost);
  hasher.AddSize(row.lookahead_epochs_inspected,
                 "evidence lookahead epochs inspected");
  hasher.AddSize(row.lookahead_orbits_inspected,
                 "evidence lookahead orbits inspected");
  hasher.AddBool(row.dense_before);
  hasher.AddBool(row.dense_after);
  hasher.AddBool(row.converted_to_dense);
  hasher.AddBool(row.fallback_density_guard_passed);
  hasher.AddUint64(FallbackReasonCode(row.fallback_reason));
  hasher.AddUint64(row.fallback_sparse_representation_bytes);
  hasher.AddUint64(row.fallback_dense_representation_bytes);
  HashUint32Vector(
      hasher, row.fallback_sparse_candidate_owner_ranks,
      "evidence fallback sparse candidate owners");
  hasher.AddSize(
      row.fallback_sparse_epochs_considered,
      "evidence fallback sparse epochs considered");
  hasher.AddSize(
      row.fallback_dense_epochs_considered,
      "evidence fallback dense epochs considered");
  HashPredictedCost(
      hasher, row.predicted_sparse_current_cost);
  HashPredictedCost(
      hasher, row.predicted_dense_suffix_cost);
  hasher.AddUint64(row.predicted_fallback_savings);
  HashOptionalUint64(hasher, row.fallback_epoch);
  HashOptionalUint64(hasher, row.fallback_generation);
  HashCost(hasher, row.policy_cost);
  hasher.AddString(row.input_support_digest,
                   "input support digest");
  hasher.AddString(row.output_support_digest,
                   "output support digest");
  hasher.AddString(row.ownership_digest_before,
                   "ownership digest");
  hasher.AddString(row.policy_digest, "row policy digest");
  hasher.AddString(row.decision_digest, "decision digest");
  hasher.AddString(row.record_digest, "record digest");
  hasher.AddString(row.replay_digest, "replay digest");
}

[[nodiscard]] std::string ComputeEvidenceDigest(
    const OrbitEvidenceBundle& evidence) {
  StableHasher hasher;
  constexpr std::string_view kDomain =
      "sparseq-orbitscale-policy-evidence-v2";
  hasher.AddString(kDomain, "evidence digest domain");
  hasher.AddUint64(evidence.schema_version);
  hasher.AddString(evidence.schema_digest,
                   "evidence schema digest");
  hasher.AddUint64(evidence.geometry.logical_block_count);
  hasher.AddUint64(evidence.geometry.block_bytes);
  hasher.AddUint64(evidence.geometry.rank_count);
  hasher.AddUint64(evidence.geometry.num_qubits);
  hasher.AddUint64(evidence.geometry.block_bits);
  hasher.AddUint64(PrecisionCode(evidence.geometry.precision));
  hasher.AddString(evidence.provenance.run_id, "run_id");
  hasher.AddString(evidence.provenance.source_digest,
                   "source_digest");
  hasher.AddString(evidence.provenance.build_digest,
                   "build_digest");
  hasher.AddString(evidence.provenance.binary_digest,
                   "binary_digest");
  hasher.AddString(evidence.provenance.config_digest,
                   "config_digest");
  hasher.AddString(evidence.provenance.circuit_digest,
                   "circuit_digest");
  hasher.AddString(evidence.provenance.workload_name,
                   "workload_name");
  hasher.AddUint64(evidence.provenance.seed);
  hasher.AddString(evidence.provenance.topology_digest,
                   "topology_digest");
  hasher.AddString(evidence.provenance.controller_version,
                   "controller_version");
  hasher.AddString(evidence.provenance.coefficient_digest,
                   "coefficient_digest");
  hasher.AddString(evidence.provenance.timing_scope,
                   "timing_scope");
  hasher.AddString(evidence.exactness.reference_backend,
                   "reference_backend");
  hasher.AddString(evidence.exactness.tolerance,
                   "exactness tolerance");
  hasher.AddDouble(evidence.exactness.relative_l2);
  hasher.AddDouble(evidence.exactness.max_absolute_error);
  hasher.AddDouble(evidence.exactness.squared_fidelity);
  hasher.AddUint64(
      evidence.exactness.support_mismatch_count);
  hasher.AddBool(evidence.exactness.exactness_pass);
  HashProtocolCounters(hasher, evidence.protocol_counters);
  HashPolicyOptions(hasher, evidence.policy_options);
  hasher.AddString(evidence.semantic_trace.digest,
                   "semantic trace digest");
  hasher.AddSize(evidence.policy_replays.size(),
                 "policy replay count");
  for (const OrbitPolicyReplayResult& replay :
       evidence.policy_replays) {
    hasher.AddUint64(PolicyModeCode(replay.mode));
    hasher.AddString(replay.policy_digest,
                     "policy configuration digest");
    hasher.AddString(replay.replay_digest,
                     "policy replay digest");
  }
  hasher.AddSize(evidence.rows.size(), "evidence row count");
  for (const OrbitEvidenceRow& row : evidence.rows) {
    HashRow(hasher, row);
  }
  return hasher.Finish("fnv1a64-orbit-evidence-v2:");
}

void ValidateTimingScope(
    const OrbitEvidenceBundle& evidence) {
  bool any_nonzero = false;
  for (const OrbitSemanticEpochTrace& epoch :
       evidence.semantic_trace.epochs) {
    for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
      any_nonzero =
          any_nonzero || orbit.local_kernel_time_ns != 0U;
    }
  }
  constexpr std::string_view kExcludedZeroTiming =
      "excluded_deterministic_zero";
  if (evidence.provenance.timing_scope ==
      kExcludedZeroTiming) {
    if (any_nonzero) {
      throw std::invalid_argument(
          "excluded deterministic timing scope contains measured time");
    }
  } else if (!any_nonzero) {
    throw std::invalid_argument(
        "all-zero kernel timing requires excluded_deterministic_zero");
  }
}

void ValidateCostIdentity(const OrbitPolicyCost& cost) {
  const std::uint64_t expected_communication = CheckedAdd(
      CheckedAdd(
          CheckedAdd(cost.routed_bytes, cost.migration_bytes,
                     "communication bytes"),
          cost.replica_bytes, "communication bytes"),
      cost.sparse_to_dense_conversion_bytes,
      "communication bytes");
  const std::uint64_t expected_charged_bytes = CheckedAdd(
      expected_communication, cost.metadata_bytes,
      "total charged bytes");
  const std::uint64_t expected_charged_time = CheckedAdd(
      CheckedAdd(cost.local_kernel_time_ns,
                 cost.controller_time_ns,
                 "total charged time"),
      cost.rank_imbalance_time_ns,
      "total charged time");
  if (cost.communication_bytes != expected_communication ||
      cost.total_charged_bytes != expected_charged_bytes ||
      cost.total_charged_time_ns != expected_charged_time) {
    throw std::invalid_argument(
        "evidence row violates a policy accounting identity");
  }
}

[[nodiscard]] std::uint64_t OrbitMemberCount(
    const OrbitSemanticEpochTrace& epoch) {
  std::uint64_t count = 0U;
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    count = CheckedAdd(
        count,
        SizeToUint64(orbit.logical_block_ids.size(),
                     "semantic orbit size"),
        "semantic orbit member count");
  }
  return count;
}

[[nodiscard]] std::uint64_t MaximumOrbitSize(
    const OrbitSemanticEpochTrace& epoch) {
  std::uint64_t maximum = 0U;
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    maximum = std::max(
        maximum,
        SizeToUint64(orbit.logical_block_ids.size(),
                     "semantic orbit size"));
  }
  return maximum;
}

[[nodiscard]] std::vector<std::uint64_t> OrbitSizes(
    const OrbitSemanticEpochTrace& epoch) {
  std::vector<std::uint64_t> sizes;
  sizes.reserve(epoch.orbits.size());
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    sizes.push_back(SizeToUint64(
        orbit.logical_block_ids.size(), "semantic orbit size"));
  }
  return sizes;
}

[[nodiscard]] std::uint64_t SemanticPresentMembers(
    const OrbitSemanticEpochTrace& epoch, bool output) {
  const std::vector<std::uint64_t>& support =
      output ? epoch.output_support : epoch.input_support;
  std::uint64_t count = 0U;
  for (const LogicalBlockOrbitTrace& orbit : epoch.orbits) {
    count = CheckedAdd(
        count,
        IntersectionCount(orbit.logical_block_ids, support),
        "semantic present orbit members");
  }
  return count;
}

[[nodiscard]] std::array<std::uint64_t, 4U>
SupportChurn(const OrbitSemanticEpochTrace& epoch) {
  const std::uint64_t input = SizeToUint64(
      epoch.input_support.size(), "semantic input support");
  const std::uint64_t output = SizeToUint64(
      epoch.output_support.size(), "semantic output support");
  const std::uint64_t retained = IntersectionCount(
      epoch.input_support, epoch.output_support);
  const std::uint64_t created = output - retained;
  const std::uint64_t deleted = input - retained;
  const std::uint64_t churn =
      CheckedAdd(created, deleted, "semantic support churn");
  const std::uint64_t union_count = CheckedAdd(
      retained, churn, "semantic support union");
  return {created, deleted, churn, union_count};
}

}  // namespace

OrbitEvidenceBundle BuildOrbitEvidence(
    std::span<const VirtualEpochTrace> committed_epochs,
    OrbitEvidenceGeometry geometry,
    OrbitEvidenceProvenance provenance,
    const VirtualProtocolCounters& protocol_counters,
    OrbitPolicyOptions policy_options,
    OrbitEvidenceExactness exactness) {
  ValidateGeometry(geometry);
  ValidateProvenance(provenance);
  ValidateExactness(exactness);
  ValidateProtocolCounters(protocol_counters);

  ConvertedTrace converted = ConvertCommittedEpochs(
      committed_epochs, geometry, protocol_counters);

  OrbitEvidenceBundle evidence;
  evidence.schema_version = kOrbitEvidenceSchemaVersion;
  evidence.schema_digest = ComputeSchemaDigest();
  evidence.geometry = geometry;
  evidence.provenance = std::move(provenance);
  evidence.exactness = std::move(exactness);
  evidence.protocol_counters = protocol_counters;
  evidence.policy_options = policy_options;
  evidence.semantic_trace =
      std::move(converted.semantic_trace);
  evidence.policy_replays.reserve(kAllPolicyModes.size());

  for (const OrbitPolicyMode mode : kAllPolicyModes) {
    OrbitPolicyReplayResult replay = ReplayOrbitPolicy(
        evidence.semantic_trace, mode, policy_options);
    ValidateOrbitPolicyReplay(
        evidence.semantic_trace, replay, policy_options);
    evidence.policy_replays.push_back(std::move(replay));
  }

  const std::uint64_t epoch_count = SizeToUint64(
      committed_epochs.size(), "evidence epoch count");
  const std::uint64_t row_count = CheckedMultiply(
      epoch_count, SizeToUint64(kAllPolicyModes.size(),
                               "policy mode count"),
      "evidence row count");
  if (row_count >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "evidence row count exceeds addressable memory");
  }
  evidence.rows.reserve(static_cast<std::size_t>(row_count));

  for (std::size_t epoch_position = 0U;
       epoch_position < committed_epochs.size();
       ++epoch_position) {
    for (std::size_t policy_position = 0U;
         policy_position < evidence.policy_replays.size();
         ++policy_position) {
      const OrbitPolicyReplayResult& replay =
          evidence.policy_replays[policy_position];
      const OrbitPolicyEpochDecision& decision =
          replay.epochs[epoch_position];
      OrbitEvidenceRow row =
          converted.common_rows[epoch_position];
      row.policy = replay.mode;
      row.controller_decision =
          ControllerDecision(replay.mode, decision);
      row.controller_reason =
          ControllerReason(replay.mode, decision);
      row.orbit_owner_ranks =
          decision.orbit_owner_ranks;
      row.topology_kind = decision.topology_kind;
      row.orbit_owner_topology_costs =
          decision.orbit_owner_topology_costs;
      row.selected_topology_distance_cost =
          decision.selected_topology_distance_cost;
      row.lookahead_epochs_inspected =
          decision.lookahead_epochs_inspected;
      row.lookahead_orbits_inspected =
          decision.lookahead_orbits_inspected;
      row.dense_before = decision.dense_before;
      row.dense_after = decision.dense_after;
      row.converted_to_dense =
          decision.converted_to_dense;
      row.fallback_density_guard_passed =
          decision.fallback_density_guard_passed;
      row.fallback_reason = decision.fallback_reason;
      row.fallback_sparse_representation_bytes =
          decision.fallback_sparse_representation_bytes;
      row.fallback_dense_representation_bytes =
          decision.fallback_dense_representation_bytes;
      row.fallback_sparse_candidate_owner_ranks =
          decision.fallback_sparse_candidate_owner_ranks;
      row.fallback_sparse_epochs_considered =
          decision.fallback_sparse_epochs_considered;
      row.fallback_dense_epochs_considered =
          decision.fallback_dense_epochs_considered;
      row.predicted_sparse_current_cost =
          decision.predicted_sparse_current_cost;
      row.predicted_dense_suffix_cost =
          decision.predicted_dense_suffix_cost;
      row.predicted_fallback_savings =
          decision.predicted_fallback_savings;
      const std::optional<std::size_t> fallback =
          FallbackPosition(replay);
      if (fallback.has_value()) {
        row.fallback_epoch = SizeToUint64(
            *fallback, "fallback epoch");
        row.fallback_generation =
            converted.common_rows[*fallback].input_generation;
      }
      row.policy_cost = decision.cost;
      row.input_support_digest =
          decision.input_support_digest;
      row.output_support_digest =
          decision.output_support_digest;
      row.ownership_digest_before =
          decision.ownership_digest_before;
      row.policy_digest = replay.policy_digest;
      row.decision_digest = decision.decision_digest;
      row.record_digest = decision.record_digest;
      row.replay_digest = replay.replay_digest;
      evidence.rows.push_back(std::move(row));
    }
  }

  evidence.evidence_digest = ComputeEvidenceDigest(evidence);
  ValidateOrbitEvidence(evidence);
  return evidence;
}

void ValidateOrbitEvidence(
    const OrbitEvidenceBundle& evidence) {
  if (evidence.schema_version !=
          kOrbitEvidenceSchemaVersion ||
      evidence.schema_digest != ComputeSchemaDigest()) {
    throw std::invalid_argument(
        "orbit evidence schema version/digest is invalid");
  }
  ValidateGeometry(evidence.geometry);
  ValidateProvenance(evidence.provenance);
  ValidateExactness(evidence.exactness);
  ValidateProtocolCounters(evidence.protocol_counters);
  ValidateSealedOrbitSemanticTrace(
      evidence.semantic_trace);
  if (evidence.semantic_trace.logical_block_count !=
          evidence.geometry.logical_block_count ||
      evidence.semantic_trace.block_bytes !=
          evidence.geometry.block_bytes ||
      evidence.semantic_trace.rank_count !=
          evidence.geometry.rank_count) {
    throw std::invalid_argument(
        "sealed semantic trace disagrees with evidence geometry");
  }
  ValidateTimingScope(evidence);

  if (evidence.policy_replays.size() !=
      kAllPolicyModes.size()) {
    throw std::invalid_argument(
        "evidence must contain all six policy replays");
  }
  for (std::size_t policy_position = 0U;
       policy_position < kAllPolicyModes.size();
       ++policy_position) {
    const OrbitPolicyReplayResult& replay =
        evidence.policy_replays[policy_position];
    if (replay.mode != kAllPolicyModes[policy_position] ||
        replay.semantic_trace_digest !=
            evidence.semantic_trace.digest) {
      throw std::invalid_argument(
          "policy replay order/semantic binding is invalid");
    }
    ValidateOrbitPolicyReplay(
        evidence.semantic_trace, replay,
        evidence.policy_options);
  }

  const std::uint64_t expected_rows = CheckedMultiply(
      SizeToUint64(evidence.semantic_trace.epochs.size(),
                   "semantic epoch count"),
      SizeToUint64(kAllPolicyModes.size(),
                   "policy mode count"),
      "evidence row count");
  if (expected_rows !=
      SizeToUint64(evidence.rows.size(),
                   "actual evidence row count")) {
    throw std::invalid_argument(
        "evidence does not contain six rows per epoch");
  }

  std::uint64_t false_zero_veto_sum = 0U;
  for (std::size_t epoch_position = 0U;
       epoch_position < evidence.semantic_trace.epochs.size();
       ++epoch_position) {
    const OrbitSemanticEpochTrace& semantic =
        evidence.semantic_trace.epochs[epoch_position];
    const auto churn = SupportChurn(semantic);
    const std::uint64_t complete_members =
        OrbitMemberCount(semantic);
    const std::uint64_t input_members =
        SemanticPresentMembers(semantic, false);
    const std::uint64_t output_members =
        SemanticPresentMembers(semantic, true);
    const std::vector<std::uint64_t> orbit_sizes =
        OrbitSizes(semantic);
    const std::size_t first_row_position =
        epoch_position * kAllPolicyModes.size();
    const OrbitEvidenceRow& first =
        evidence.rows[first_row_position];
    false_zero_veto_sum = CheckedAdd(
        false_zero_veto_sum,
        first.epoch_false_zero_vetoes,
        "validated false-zero veto count");

    if (epoch_position != 0U) {
      const OrbitEvidenceRow& previous =
          evidence.rows[(epoch_position - 1U) *
                        kAllPolicyModes.size()];
      if (previous.output_generation !=
          first.input_generation) {
        throw std::invalid_argument(
            "evidence row generation is discontinuous");
      }
    }

    for (std::size_t policy_position = 0U;
         policy_position < kAllPolicyModes.size();
         ++policy_position) {
      const std::size_t row_position =
          first_row_position + policy_position;
      const OrbitEvidenceRow& row =
          evidence.rows[row_position];
      const OrbitPolicyReplayResult& replay =
          evidence.policy_replays[policy_position];
      const OrbitPolicyEpochDecision& decision =
          replay.epochs[epoch_position];
      const std::optional<std::size_t> fallback =
          FallbackPosition(replay);
      std::optional<std::uint64_t> fallback_epoch;
      std::optional<std::uint64_t> fallback_generation;
      if (fallback.has_value()) {
        fallback_epoch = SizeToUint64(
            *fallback, "validated fallback epoch");
        fallback_generation =
            evidence.rows[*fallback *
                          kAllPolicyModes.size()]
                .input_generation;
      }

      if (row.epoch_index != semantic.epoch_index ||
          row.semantic_class != semantic.semantic_class ||
          row.gate_semantic_digest !=
              semantic.gate_semantic_digest ||
          row.external_target_mask !=
              semantic.external_target_mask ||
          row.gate_name.empty() ||
          row.input_generation ==
              std::numeric_limits<std::uint64_t>::max() ||
          row.output_generation != row.input_generation + 1U ||
          row.input_active_blocks !=
              SizeToUint64(semantic.input_support.size(),
                           "semantic input active blocks") ||
          row.output_active_blocks !=
              SizeToUint64(semantic.output_support.size(),
                           "semantic output active blocks") ||
          row.support_created_blocks != churn[0U] ||
          row.support_deleted_blocks != churn[1U] ||
          row.support_churn_blocks != churn[2U] ||
          row.support_union_blocks != churn[3U] ||
          row.complete_orbit_count !=
              SizeToUint64(semantic.orbits.size(),
                           "semantic orbit count") ||
          row.complete_orbit_members != complete_members ||
          row.maximum_complete_orbit_size !=
              MaximumOrbitSize(semantic) ||
          row.complete_orbit_sizes != orbit_sizes ||
          row.nonempty_input_members != input_members ||
          row.nonempty_output_members != output_members) {
        throw std::invalid_argument(
            "evidence row semantic/support/orbit fields are invalid");
      }

      if (policy_position != 0U) {
        if (row.input_generation != first.input_generation ||
            row.output_generation != first.output_generation ||
            row.gate_name != first.gate_name ||
            row.cross_owner_orbits !=
                first.cross_owner_orbits ||
            row.cross_owner_input_members !=
                first.cross_owner_input_members ||
            row.observed_routed_state_bytes !=
                first.observed_routed_state_bytes ||
            row.observed_message_count !=
                first.observed_message_count ||
            row.observed_migration_count !=
                first.observed_migration_count ||
            row.observed_migration_bytes !=
                first.observed_migration_bytes ||
            row.structural_zero_proposals !=
                first.structural_zero_proposals ||
            row.epoch_false_zero_vetoes !=
                first.epoch_false_zero_vetoes) {
          throw std::invalid_argument(
              "policy rows disagree on observed semantic epoch fields");
        }
      }

      if (row.cross_owner_input_members >
              row.nonempty_input_members ||
          row.cross_owner_orbits >
              row.complete_orbit_count ||
          row.observed_routed_state_bytes != CheckedMultiply(
              row.cross_owner_input_members,
              evidence.geometry.block_bytes,
              "observed routed bytes") ||
          row.observed_message_count != CheckedAdd(
              row.cross_owner_input_members,
              CheckedMultiply(row.complete_orbit_count, 2U,
                              "observed protocol messages"),
              "observed protocol messages") ||
          row.observed_migration_bytes != CheckedMultiply(
              row.observed_migration_count,
              evidence.geometry.block_bytes,
              "observed migration bytes") ||
          row.structural_zero_proposals <
              row.epoch_false_zero_vetoes) {
        throw std::invalid_argument(
            "evidence observed transaction accounting is invalid");
      }

      if (row.policy != replay.mode ||
          row.controller_decision !=
              ControllerDecision(replay.mode, decision) ||
          row.controller_reason !=
              ControllerReason(replay.mode, decision) ||
          row.orbit_owner_ranks !=
              decision.orbit_owner_ranks ||
          row.topology_kind != decision.topology_kind ||
          row.orbit_owner_topology_costs !=
              decision.orbit_owner_topology_costs ||
          row.selected_topology_distance_cost !=
              decision.selected_topology_distance_cost ||
          row.lookahead_epochs_inspected !=
              decision.lookahead_epochs_inspected ||
          row.lookahead_orbits_inspected !=
              decision.lookahead_orbits_inspected ||
          row.dense_before != decision.dense_before ||
          row.dense_after != decision.dense_after ||
          row.converted_to_dense !=
              decision.converted_to_dense ||
          row.fallback_density_guard_passed !=
              decision.fallback_density_guard_passed ||
          row.fallback_reason != decision.fallback_reason ||
          row.fallback_sparse_representation_bytes !=
              decision.fallback_sparse_representation_bytes ||
          row.fallback_dense_representation_bytes !=
              decision.fallback_dense_representation_bytes ||
          row.fallback_sparse_candidate_owner_ranks !=
              decision.fallback_sparse_candidate_owner_ranks ||
          row.fallback_sparse_epochs_considered !=
              decision.fallback_sparse_epochs_considered ||
          row.fallback_dense_epochs_considered !=
              decision.fallback_dense_epochs_considered ||
          row.predicted_sparse_current_cost !=
              decision.predicted_sparse_current_cost ||
          row.predicted_dense_suffix_cost !=
              decision.predicted_dense_suffix_cost ||
          row.predicted_fallback_savings !=
              decision.predicted_fallback_savings ||
          row.fallback_epoch != fallback_epoch ||
          row.fallback_generation != fallback_generation ||
          row.policy_cost != decision.cost ||
          row.input_support_digest !=
              decision.input_support_digest ||
          row.output_support_digest !=
              decision.output_support_digest ||
          row.ownership_digest_before !=
              decision.ownership_digest_before ||
          row.policy_digest != replay.policy_digest ||
          row.decision_digest !=
              decision.decision_digest ||
          row.record_digest != decision.record_digest ||
          row.replay_digest != replay.replay_digest) {
        throw std::invalid_argument(
            "evidence row disagrees with policy replay decision");
      }
      ValidateCostIdentity(row.policy_cost);
    }
  }

  if (false_zero_veto_sum !=
      evidence.protocol_counters.false_zero_vetoes) {
    throw std::invalid_argument(
        "evidence row/protocol false-zero veto counts disagree");
  }
  if (evidence.evidence_digest !=
      ComputeEvidenceDigest(evidence)) {
    throw std::invalid_argument(
        "orbit evidence digest is absent or stale");
  }
}

}  // namespace sparseq::orbitscale
