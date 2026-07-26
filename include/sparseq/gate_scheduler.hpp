#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq {

// Gate scheduling is an exact circuit transformation. Density estimates and
// cost models select among already-proved topological orders; they never
// authorize a dependency removal or a structural-zero decision.
enum class GateScheduleMode : std::uint8_t {
  kIdentity,
  kGreedyPayloadLocality,
  kDensityLookahead,
  kOfflineBeam,
  kOfflineOracle,
};

enum class GateCommutationProofKind : std::uint8_t {
  // The complete target/control resource sets are disjoint.
  kDisjointResources,
  // Both controlled operations are diagonal in the computational basis.
  kGlobalDiagonal,
  // The two global monomial actions were exhaustively compared on every
  // assignment of their union of target/control wires.
  kExactMonomialAction,
};

struct GateCommutationProof {
  std::size_t first_original_index{};
  std::size_t second_original_index{};
  GateCommutationProofKind kind{
      GateCommutationProofKind::kDisjointResources};
  std::vector<std::uint32_t> resource_union;
  std::uint64_t basis_assignments_checked{};
  std::string first_gate_digest;
  std::string second_gate_digest;

  friend bool operator==(const GateCommutationProof&,
                         const GateCommutationProof&) = default;
};

struct GateScheduleDependency {
  std::size_t before_original_index{};
  std::size_t after_original_index{};

  friend bool operator==(const GateScheduleDependency&,
                         const GateScheduleDependency&) = default;
};

// Caller-calibrated, cost-only description of one original gate. The density
// update is clamped to [0, 1] after
//   next = current * predicted_density_scale + predicted_density_bias.
// It is intentionally incapable of changing circuit semantics.
struct GateScheduleCost {
  std::uint64_t payload_locality_key{};
  double fixed_gate_ns{};
  double full_density_payload_ns{};
  double predicted_density_scale{1.0};
  double predicted_density_bias{};
};

struct GateScheduleNetCost {
  // Empty means a zero-cost, single-locality model for every gate.
  std::vector<GateScheduleCost> gates;
  double initial_predicted_density{1.0};
  double payload_locality_switch_ns{};
  double additional_preprocessing_ns{};
  double schedule_installation_ns{};
  double state_restoration_ns{};
  double minimum_net_savings_ns{};
  // Preprocessing is amortized over this many executions of the schedule.
  std::uint64_t expected_repetitions{1U};
};

struct GateSchedulerOptions {
  GateScheduleMode mode{GateScheduleMode::kIdentity};
  // Exact monomial proofs enumerate at most 2^max_exact_action_wires basis
  // assignments. Values above 20 are rejected to keep the proof bounded.
  std::uint32_t max_exact_action_wires{12U};
  // A circuit-wide proof-work budget. Exhausting it fails closed: the
  // corresponding pair receives a dependency edge.
  std::uint64_t max_total_action_assignments{1U << 22U};
  std::size_t beam_width{64U};
  std::size_t max_search_states{1U << 20U};
  std::size_t max_oracle_gates{12U};
};

struct GateSchedulePlan {
  Circuit scheduled_circuit;
  // scheduled_to_original[position] identifies the source gate.
  std::vector<std::size_t> scheduled_to_original;
  // original_to_scheduled[source gate] identifies its scheduled position.
  std::vector<std::size_t> original_to_scheduled;
  // Every noncommuting original-order pair appears as a dependency.
  std::vector<GateScheduleDependency> dependencies;
  // Exactly one proof record is returned for every inverted original pair.
  std::vector<GateCommutationProof> reordered_pair_proofs;
  double original_predicted_execution_ns{};
  double scheduled_predicted_execution_ns{};
  double preprocessing_elapsed_ns{};
  double amortized_predicted_net_savings_ns{};
  std::size_t search_states_evaluated{};
  std::uint64_t exact_action_assignments_checked{};
  std::size_t action_proofs_skipped_by_budget{};
  bool search_truncated{false};
  // A caller can reject a correct but unprofitable schedule using this bit.
  bool recommended_by_net_cost{false};
};

[[nodiscard]] const char* ToString(GateScheduleMode mode) noexcept;
[[nodiscard]] const char* ToString(
    GateCommutationProofKind kind) noexcept;

// Return a formal commutation proof when one of the conservative rules is
// sufficient. A missing result means "not proved", never "does not commute".
[[nodiscard]] std::optional<GateCommutationProof> ProveGateCommutation(
    const Gate& first, const Gate& second, std::uint32_t num_qubits,
    std::uint32_t max_exact_action_wires = 12U);

// Evaluate one complete original-index order under the cost-only model.
[[nodiscard]] double EvaluateGateScheduleExecutionCost(
    std::span<const std::size_t> scheduled_to_original,
    const GateScheduleNetCost& cost, std::size_t gate_count);

// Construct the conservative dependency DAG, select a deterministic
// topological order, and emit a proof for every reordered pair.
[[nodiscard]] GateSchedulePlan PlanGateSchedule(
    const Circuit& circuit, const GateScheduleNetCost& cost = {},
    GateSchedulerOptions options = {});

}  // namespace sparseq
