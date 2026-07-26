#include "sparseq/gate_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sparseq {

namespace {

constexpr std::uint32_t kMaximumProofWires = 20U;

struct MonomialColumnAction {
  std::size_t output_row{};
  std::complex<double> coefficient{};
};

struct BasisAction {
  std::uint64_t basis{};
  std::complex<double> coefficient{1.0, 0.0};
};

struct ProofAttempt {
  std::optional<GateCommutationProof> proof;
  std::uint64_t assignments_checked{};
  bool skipped_by_budget{false};
};

struct DependencyDag {
  std::vector<std::vector<std::size_t>> successors;
  std::vector<std::size_t> indegrees;
};

struct SearchState {
  std::vector<std::size_t> order;
  std::vector<std::size_t> indegrees;
  std::vector<std::uint8_t> scheduled;
  double density{1.0};
  double prefix_cost{};
  std::uint64_t last_locality{};
  bool has_last{false};
};

[[nodiscard]] std::vector<std::uint32_t> GateResources(const Gate& gate) {
  std::vector<std::uint32_t> result = gate.targets;
  result.reserve(gate.targets.size() + gate.controls.size());
  for (const Control& control : gate.controls) {
    result.push_back(control.qubit);
  }
  std::sort(result.begin(), result.end());
  return result;
}

[[nodiscard]] std::vector<std::uint32_t> ResourceUnion(
    const Gate& first, const Gate& second) {
  const std::vector<std::uint32_t> first_resources = GateResources(first);
  const std::vector<std::uint32_t> second_resources = GateResources(second);
  std::vector<std::uint32_t> result;
  result.reserve(first_resources.size() + second_resources.size());
  std::set_union(first_resources.begin(), first_resources.end(),
                 second_resources.begin(), second_resources.end(),
                 std::back_inserter(result));
  return result;
}

[[nodiscard]] bool ResourcesAreDisjoint(const Gate& first,
                                        const Gate& second) {
  const std::vector<std::uint32_t> first_resources = GateResources(first);
  const std::vector<std::uint32_t> second_resources = GateResources(second);
  return !std::ranges::any_of(
      first_resources, [&second_resources](std::uint32_t resource) {
        return std::binary_search(second_resources.begin(),
                                  second_resources.end(), resource);
      });
}

[[nodiscard]] bool IsDiagonal(const Gate& gate) noexcept {
  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  if (gate.matrix.size() != dimension * dimension) {
    return false;
  }
  for (std::size_t row = 0U; row < dimension; ++row) {
    for (std::size_t column = 0U; column < dimension; ++column) {
      if (row != column &&
          gate.matrix[row * dimension + column] !=
              std::complex<double>{0.0, 0.0}) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] std::optional<std::vector<MonomialColumnAction>>
ExtractMonomialAction(const Gate& gate) {
  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  if (gate.matrix.size() != dimension * dimension) {
    return std::nullopt;
  }

  std::vector<MonomialColumnAction> action(dimension);
  std::vector<std::uint8_t> occupied_rows(dimension, 0U);
  for (std::size_t column = 0U; column < dimension; ++column) {
    std::size_t nonzero_count = 0U;
    for (std::size_t row = 0U; row < dimension; ++row) {
      const std::complex<double> coefficient =
          gate.matrix[row * dimension + column];
      if (coefficient == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      ++nonzero_count;
      action[column] = {row, coefficient};
    }
    if (nonzero_count != 1U ||
        occupied_rows[action[column].output_row] != 0U) {
      return std::nullopt;
    }
    occupied_rows[action[column].output_row] = 1U;
  }
  return action;
}

[[nodiscard]] BasisAction ApplyMonomialBasisAction(
    const Gate& gate, std::span<const MonomialColumnAction> action,
    std::uint64_t basis) noexcept {
  for (const Control& control : gate.controls) {
    const bool bit =
        (basis & (std::uint64_t{1} << control.qubit)) != 0U;
    if (bit != control.value) {
      return {basis, {1.0, 0.0}};
    }
  }

  std::size_t input_column = 0U;
  for (std::size_t target_index = 0U;
       target_index < gate.targets.size(); ++target_index) {
    if ((basis &
         (std::uint64_t{1} << gate.targets[target_index])) != 0U) {
      input_column |= std::size_t{1} << target_index;
    }
  }

  std::uint64_t output_basis = basis;
  for (std::size_t target_index = 0U;
       target_index < gate.targets.size(); ++target_index) {
    const std::uint64_t target_bit =
        std::uint64_t{1} << gate.targets[target_index];
    if ((action[input_column].output_row &
         (std::size_t{1} << target_index)) != 0U) {
      output_basis |= target_bit;
    } else {
      output_basis &= ~target_bit;
    }
  }
  return {output_basis, action[input_column].coefficient};
}

[[nodiscard]] GateCommutationProof MakeProof(
    std::size_t first_index, std::size_t second_index,
    GateCommutationProofKind kind, const Gate& first, const Gate& second,
    std::vector<std::uint32_t> resources,
    std::uint64_t assignments_checked) {
  return {
      first_index,
      second_index,
      kind,
      std::move(resources),
      assignments_checked,
      GateSemanticDigest(first),
      GateSemanticDigest(second),
  };
}

[[nodiscard]] ProofAttempt TryProveGateCommutation(
    const Gate& first, const Gate& second, std::size_t first_index,
    std::size_t second_index, std::uint32_t max_exact_action_wires,
    std::uint64_t remaining_assignment_budget) {
  std::vector<std::uint32_t> resources = ResourceUnion(first, second);
  if (ResourcesAreDisjoint(first, second)) {
    return {MakeProof(first_index, second_index,
                      GateCommutationProofKind::kDisjointResources, first,
                      second, std::move(resources), 0U),
            0U, false};
  }
  if (IsDiagonal(first) && IsDiagonal(second)) {
    return {MakeProof(first_index, second_index,
                      GateCommutationProofKind::kGlobalDiagonal, first,
                      second, std::move(resources), 0U),
            0U, false};
  }

  const auto first_action = ExtractMonomialAction(first);
  const auto second_action = ExtractMonomialAction(second);
  if (!first_action.has_value() || !second_action.has_value() ||
      resources.size() > max_exact_action_wires) {
    return {};
  }

  const std::uint64_t assignment_count =
      std::uint64_t{1} << static_cast<std::uint32_t>(resources.size());
  if (assignment_count > remaining_assignment_budget) {
    return {std::nullopt, 0U, true};
  }

  for (std::uint64_t assignment = 0U; assignment < assignment_count;
       ++assignment) {
    std::uint64_t basis = 0U;
    for (std::size_t resource_index = 0U;
         resource_index < resources.size(); ++resource_index) {
      if ((assignment & (std::uint64_t{1} << resource_index)) != 0U) {
        basis |= std::uint64_t{1} << resources[resource_index];
      }
    }

    const BasisAction first_then = ApplyMonomialBasisAction(
        first, *first_action, basis);
    const BasisAction first_then_second = ApplyMonomialBasisAction(
        second, *second_action, first_then.basis);
    const BasisAction second_then = ApplyMonomialBasisAction(
        second, *second_action, basis);
    const BasisAction second_then_first = ApplyMonomialBasisAction(
        first, *first_action, second_then.basis);

    const std::complex<double> first_order_coefficient =
        first_then_second.coefficient * first_then.coefficient;
    const std::complex<double> second_order_coefficient =
        second_then_first.coefficient * second_then.coefficient;
    if (first_then_second.basis != second_then_first.basis ||
        first_order_coefficient != second_order_coefficient) {
      return {std::nullopt, assignment + 1U, false};
    }
  }

  return {MakeProof(first_index, second_index,
                    GateCommutationProofKind::kExactMonomialAction, first,
                    second, std::move(resources), assignment_count),
          assignment_count, false};
}

void ValidateOptions(const GateSchedulerOptions& options) {
  if (options.max_exact_action_wires > kMaximumProofWires) {
    throw std::invalid_argument(
        "max_exact_action_wires must be at most 20");
  }
  if (options.beam_width == 0U) {
    throw std::invalid_argument("beam_width must be positive");
  }
  if (options.max_search_states == 0U) {
    throw std::invalid_argument("max_search_states must be positive");
  }
  if (options.max_oracle_gates > kMaximumProofWires) {
    throw std::invalid_argument("max_oracle_gates must be at most 20");
  }
  switch (options.mode) {
    case GateScheduleMode::kIdentity:
    case GateScheduleMode::kGreedyPayloadLocality:
    case GateScheduleMode::kDensityLookahead:
    case GateScheduleMode::kOfflineBeam:
    case GateScheduleMode::kOfflineOracle:
      return;
  }
  throw std::invalid_argument("invalid gate scheduling mode");
}

void ValidateFiniteNonnegative(double value, const char* field) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(std::string(field) +
                                " must be finite and nonnegative");
  }
}

[[nodiscard]] std::vector<GateScheduleCost> ExpandAndValidateCost(
    const GateScheduleNetCost& cost, std::size_t gate_count) {
  if (!cost.gates.empty() && cost.gates.size() != gate_count) {
    throw std::invalid_argument(
        "gate schedule cost count must match the circuit gate count");
  }
  if (!std::isfinite(cost.initial_predicted_density) ||
      cost.initial_predicted_density < 0.0 ||
      cost.initial_predicted_density > 1.0) {
    throw std::invalid_argument(
        "initial_predicted_density must be finite and in [0, 1]");
  }
  ValidateFiniteNonnegative(cost.payload_locality_switch_ns,
                            "payload_locality_switch_ns");
  ValidateFiniteNonnegative(cost.additional_preprocessing_ns,
                            "additional_preprocessing_ns");
  ValidateFiniteNonnegative(cost.schedule_installation_ns,
                            "schedule_installation_ns");
  ValidateFiniteNonnegative(cost.state_restoration_ns,
                            "state_restoration_ns");
  ValidateFiniteNonnegative(cost.minimum_net_savings_ns,
                            "minimum_net_savings_ns");
  if (cost.expected_repetitions == 0U) {
    throw std::invalid_argument("expected_repetitions must be positive");
  }

  std::vector<GateScheduleCost> expanded =
      cost.gates.empty() ? std::vector<GateScheduleCost>(gate_count)
                         : cost.gates;
  for (const GateScheduleCost& gate : expanded) {
    ValidateFiniteNonnegative(gate.fixed_gate_ns, "fixed_gate_ns");
    ValidateFiniteNonnegative(gate.full_density_payload_ns,
                              "full_density_payload_ns");
    ValidateFiniteNonnegative(gate.predicted_density_scale,
                              "predicted_density_scale");
    ValidateFiniteNonnegative(gate.predicted_density_bias,
                              "predicted_density_bias");
  }
  return expanded;
}

[[nodiscard]] double CheckedAddCost(double left, double right) {
  const double result = left + right;
  if (!std::isfinite(result)) {
    throw std::overflow_error("gate schedule predicted cost overflowed");
  }
  return result;
}

[[nodiscard]] double NextDensity(double density,
                                 const GateScheduleCost& gate) noexcept {
  const long double next =
      static_cast<long double>(density) *
          static_cast<long double>(gate.predicted_density_scale) +
      static_cast<long double>(gate.predicted_density_bias);
  if (next <= 0.0L) {
    return 0.0;
  }
  if (next >= 1.0L) {
    return 1.0;
  }
  return static_cast<double>(next);
}

[[nodiscard]] double IncrementalCost(
    const GateScheduleCost& gate, double density, bool has_last,
    std::uint64_t last_locality, double locality_switch_cost) {
  double result =
      CheckedAddCost(gate.fixed_gate_ns,
                     gate.full_density_payload_ns * density);
  if (has_last && last_locality != gate.payload_locality_key) {
    result = CheckedAddCost(result, locality_switch_cost);
  }
  return result;
}

[[nodiscard]] std::vector<std::size_t> ReadyNodes(
    const SearchState& state) {
  std::vector<std::size_t> result;
  for (std::size_t index = 0U; index < state.indegrees.size(); ++index) {
    if (state.scheduled[index] == 0U && state.indegrees[index] == 0U) {
      result.push_back(index);
    }
  }
  return result;
}

[[nodiscard]] SearchState AppendGate(
    const SearchState& state, std::size_t gate_index,
    const DependencyDag& dag, std::span<const GateScheduleCost> costs,
    double locality_switch_cost) {
  SearchState next = state;
  next.order.push_back(gate_index);
  next.scheduled[gate_index] = 1U;
  for (const std::size_t successor : dag.successors[gate_index]) {
    if (next.indegrees[successor] == 0U) {
      throw std::logic_error("gate scheduling indegree underflow");
    }
    --next.indegrees[successor];
  }
  next.prefix_cost =
      CheckedAddCost(next.prefix_cost,
                     IncrementalCost(costs[gate_index], state.density,
                                     state.has_last, state.last_locality,
                                     locality_switch_cost));
  next.density = NextDensity(state.density, costs[gate_index]);
  next.last_locality = costs[gate_index].payload_locality_key;
  next.has_last = true;
  return next;
}

[[nodiscard]] SearchState InitialSearchState(
    const DependencyDag& dag, double initial_density) {
  return {
      {},
      dag.indegrees,
      std::vector<std::uint8_t>(dag.indegrees.size(), 0U),
      initial_density,
      0.0,
      0U,
      false,
  };
}

[[nodiscard]] std::size_t ChooseGreedyCandidate(
    const SearchState& state, std::span<const std::size_t> ready,
    const DependencyDag& dag, std::span<const GateScheduleCost> costs,
    double locality_switch_cost, bool density_lookahead,
    std::size_t& states_evaluated) {
  if (ready.empty()) {
    throw std::logic_error("gate dependency graph contains a cycle");
  }

  std::size_t selected = ready.front();
  std::tuple<int, double, std::size_t> best_score{
      std::numeric_limits<int>::max(),
      std::numeric_limits<double>::infinity(), selected};
  for (const std::size_t candidate : ready) {
    ++states_evaluated;
    const SearchState after =
        AppendGate(state, candidate, dag, costs, locality_switch_cost);
    double score = after.prefix_cost - state.prefix_cost;
    if (density_lookahead) {
      const std::vector<std::size_t> next_ready = ReadyNodes(after);
      if (!next_ready.empty()) {
        double next_best = std::numeric_limits<double>::infinity();
        for (const std::size_t next_candidate : next_ready) {
          ++states_evaluated;
          next_best =
              std::min(next_best,
                       IncrementalCost(costs[next_candidate], after.density,
                                       true, after.last_locality,
                                       locality_switch_cost));
        }
        score = CheckedAddCost(score, next_best);
      }
    }
    const int locality_miss =
        !density_lookahead && state.has_last &&
                costs[candidate].payload_locality_key != state.last_locality
            ? 1
            : 0;
    const std::tuple<int, double, std::size_t> candidate_score{
        locality_miss, score, candidate};
    if (candidate_score < best_score) {
      best_score = candidate_score;
      selected = candidate;
    }
  }
  return selected;
}

[[nodiscard]] SearchState GreedyComplete(
    SearchState state, const DependencyDag& dag,
    std::span<const GateScheduleCost> costs, double locality_switch_cost,
    bool density_lookahead, std::size_t& states_evaluated) {
  while (state.order.size() < state.indegrees.size()) {
    const std::vector<std::size_t> ready = ReadyNodes(state);
    const std::size_t selected =
        ChooseGreedyCandidate(state, ready, dag, costs,
                              locality_switch_cost, density_lookahead,
                              states_evaluated);
    state =
        AppendGate(state, selected, dag, costs, locality_switch_cost);
  }
  return state;
}

[[nodiscard]] bool BetterCompleteState(const SearchState& left,
                                       const SearchState& right) {
  if (left.prefix_cost != right.prefix_cost) {
    return left.prefix_cost < right.prefix_cost;
  }
  return left.order < right.order;
}

[[nodiscard]] SearchState RunBeamSearch(
    const DependencyDag& dag, std::span<const GateScheduleCost> costs,
    const GateScheduleNetCost& cost, const GateSchedulerOptions& options,
    std::size_t& states_evaluated, bool& truncated) {
  std::vector<SearchState> beam{
      InitialSearchState(dag, cost.initial_predicted_density)};
  for (std::size_t depth = 0U; depth < costs.size(); ++depth) {
    std::vector<SearchState> next_beam;
    bool limit_reached = false;
    for (const SearchState& state : beam) {
      for (const std::size_t candidate : ReadyNodes(state)) {
        if (states_evaluated >= options.max_search_states) {
          limit_reached = true;
          break;
        }
        next_beam.push_back(
            AppendGate(state, candidate, dag, costs,
                       cost.payload_locality_switch_ns));
        ++states_evaluated;
      }
      if (limit_reached) {
        break;
      }
    }
    if (next_beam.empty()) {
      if (!limit_reached) {
        throw std::logic_error("gate dependency graph contains a cycle");
      }
      next_beam = beam;
    }
    std::sort(next_beam.begin(), next_beam.end(), BetterCompleteState);
    if (next_beam.size() > options.beam_width) {
      next_beam.resize(options.beam_width);
    }
    beam = std::move(next_beam);
    if (limit_reached) {
      truncated = true;
      break;
    }
  }

  std::optional<SearchState> best;
  for (SearchState state : beam) {
    if (state.order.size() != costs.size()) {
      std::size_t completion_states = 0U;
      state = GreedyComplete(
          std::move(state), dag, costs, cost.payload_locality_switch_ns,
          true, completion_states);
    }
    if (!best.has_value() || BetterCompleteState(state, *best)) {
      best = std::move(state);
    }
  }
  if (!best.has_value()) {
    throw std::logic_error("beam scheduler produced no complete order");
  }
  return std::move(*best);
}

void OracleDepthFirstSearch(
    const SearchState& state, const DependencyDag& dag,
    std::span<const GateScheduleCost> costs,
    double locality_switch_cost, std::size_t max_search_states,
    std::size_t& states_evaluated, std::optional<SearchState>& best) {
  if (states_evaluated >= max_search_states) {
    throw std::runtime_error(
        "offline oracle exceeded max_search_states before completion");
  }
  ++states_evaluated;

  if (best.has_value() && state.prefix_cost > best->prefix_cost) {
    return;
  }
  if (state.order.size() == costs.size()) {
    if (!best.has_value() || BetterCompleteState(state, *best)) {
      best = state;
    }
    return;
  }

  const std::vector<std::size_t> ready = ReadyNodes(state);
  if (ready.empty()) {
    throw std::logic_error("gate dependency graph contains a cycle");
  }
  for (const std::size_t candidate : ready) {
    OracleDepthFirstSearch(
        AppendGate(state, candidate, dag, costs, locality_switch_cost),
        dag, costs, locality_switch_cost, max_search_states,
        states_evaluated, best);
  }
}

[[nodiscard]] std::vector<std::size_t> SelectSchedule(
    const DependencyDag& dag, std::span<const GateScheduleCost> costs,
    const GateScheduleNetCost& cost, const GateSchedulerOptions& options,
    std::size_t& states_evaluated, bool& search_truncated) {
  std::vector<std::size_t> identity(costs.size());
  for (std::size_t index = 0U; index < identity.size(); ++index) {
    identity[index] = index;
  }

  switch (options.mode) {
    case GateScheduleMode::kIdentity:
      states_evaluated = 1U;
      return identity;
    case GateScheduleMode::kGreedyPayloadLocality:
      return GreedyComplete(
                 InitialSearchState(dag, cost.initial_predicted_density),
                 dag, costs, cost.payload_locality_switch_ns, false,
                 states_evaluated)
          .order;
    case GateScheduleMode::kDensityLookahead:
      return GreedyComplete(
                 InitialSearchState(dag, cost.initial_predicted_density),
                 dag, costs, cost.payload_locality_switch_ns, true,
                 states_evaluated)
          .order;
    case GateScheduleMode::kOfflineBeam:
      return RunBeamSearch(dag, costs, cost, options, states_evaluated,
                           search_truncated)
          .order;
    case GateScheduleMode::kOfflineOracle: {
      if (costs.size() > options.max_oracle_gates) {
        throw std::invalid_argument(
            "offline oracle circuit exceeds max_oracle_gates");
      }
      std::optional<SearchState> best;
      OracleDepthFirstSearch(
          InitialSearchState(dag, cost.initial_predicted_density), dag,
          costs, cost.payload_locality_switch_ns, options.max_search_states,
          states_evaluated, best);
      if (!best.has_value()) {
        throw std::logic_error("offline oracle produced no complete order");
      }
      return std::move(best->order);
    }
  }
  throw std::logic_error("unreachable gate scheduling mode");
}

[[nodiscard]] bool IsIdentityOrder(
    std::span<const std::size_t> order) noexcept {
  for (std::size_t index = 0U; index < order.size(); ++index) {
    if (order[index] != index) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] double EvaluateExpandedOrder(
    std::span<const std::size_t> scheduled_to_original,
    std::span<const GateScheduleCost> costs,
    const GateScheduleNetCost& cost, bool validate_permutation) {
  if (scheduled_to_original.size() != costs.size()) {
    throw std::invalid_argument(
        "scheduled order length must match gate_count");
  }
  std::vector<std::uint8_t> seen;
  if (validate_permutation) {
    seen.assign(costs.size(), 0U);
  }
  double density = cost.initial_predicted_density;
  double result = 0.0;
  bool has_last = false;
  std::uint64_t last_locality = 0U;
  for (const std::size_t gate_index : scheduled_to_original) {
    if (gate_index >= costs.size() ||
        (validate_permutation && seen[gate_index] != 0U)) {
      throw std::invalid_argument(
          "scheduled order must be a permutation of original gates");
    }
    if (validate_permutation) {
      seen[gate_index] = 1U;
    }
    result =
        CheckedAddCost(result,
                       IncrementalCost(costs[gate_index], density, has_last,
                                       last_locality,
                                       cost.payload_locality_switch_ns));
    density = NextDensity(density, costs[gate_index]);
    last_locality = costs[gate_index].payload_locality_key;
    has_last = true;
  }
  return result;
}

}  // namespace

const char* ToString(GateScheduleMode mode) noexcept {
  switch (mode) {
    case GateScheduleMode::kIdentity:
      return "identity";
    case GateScheduleMode::kGreedyPayloadLocality:
      return "greedy_payload_locality";
    case GateScheduleMode::kDensityLookahead:
      return "density_lookahead";
    case GateScheduleMode::kOfflineBeam:
      return "offline_beam";
    case GateScheduleMode::kOfflineOracle:
      return "offline_oracle";
  }
  return "unknown";
}

const char* ToString(GateCommutationProofKind kind) noexcept {
  switch (kind) {
    case GateCommutationProofKind::kDisjointResources:
      return "disjoint_resources";
    case GateCommutationProofKind::kGlobalDiagonal:
      return "global_diagonal";
    case GateCommutationProofKind::kExactMonomialAction:
      return "exact_monomial_action";
  }
  return "unknown";
}

std::optional<GateCommutationProof> ProveGateCommutation(
    const Gate& first, const Gate& second, std::uint32_t num_qubits,
    std::uint32_t max_exact_action_wires) {
  if (max_exact_action_wires > kMaximumProofWires) {
    throw std::invalid_argument(
        "max_exact_action_wires must be at most 20");
  }
  first.Validate(num_qubits);
  second.Validate(num_qubits);
  return TryProveGateCommutation(
             first, second, 0U, 1U, max_exact_action_wires,
             std::numeric_limits<std::uint64_t>::max())
      .proof;
}

double EvaluateGateScheduleExecutionCost(
    std::span<const std::size_t> scheduled_to_original,
    const GateScheduleNetCost& cost, std::size_t gate_count) {
  const std::vector<GateScheduleCost> costs =
      ExpandAndValidateCost(cost, gate_count);
  return EvaluateExpandedOrder(scheduled_to_original, costs, cost, true);
}

GateSchedulePlan PlanGateSchedule(const Circuit& circuit,
                                  const GateScheduleNetCost& cost,
                                  GateSchedulerOptions options) {
  const auto start = std::chrono::steady_clock::now();
  circuit.Validate();
  ValidateOptions(options);
  const std::vector<GateScheduleCost> costs =
      ExpandAndValidateCost(cost, circuit.gates.size());

  DependencyDag dag{
      std::vector<std::vector<std::size_t>>(circuit.gates.size()),
      std::vector<std::size_t>(circuit.gates.size(), 0U),
  };
  std::vector<GateScheduleDependency> dependencies;
  std::uint64_t assignments_checked = 0U;
  std::size_t skipped_by_budget = 0U;

  for (std::size_t first = 0U; first < circuit.gates.size(); ++first) {
    for (std::size_t second = first + 1U; second < circuit.gates.size();
         ++second) {
      const std::uint64_t remaining_budget =
          options.max_total_action_assignments - assignments_checked;
      ProofAttempt attempt = TryProveGateCommutation(
          circuit.gates[first], circuit.gates[second], first, second,
          options.max_exact_action_wires, remaining_budget);
      assignments_checked += attempt.assignments_checked;
      if (attempt.skipped_by_budget) {
        ++skipped_by_budget;
      }
      if (!attempt.proof.has_value()) {
        dag.successors[first].push_back(second);
        ++dag.indegrees[second];
        dependencies.push_back({first, second});
      }
    }
  }

  std::size_t states_evaluated = 0U;
  bool search_truncated = false;
  std::vector<std::size_t> scheduled_to_original =
      SelectSchedule(dag, costs, cost, options, states_evaluated,
                     search_truncated);
  std::vector<std::size_t> original_to_scheduled(circuit.gates.size(), 0U);
  for (std::size_t scheduled = 0U;
       scheduled < scheduled_to_original.size(); ++scheduled) {
    original_to_scheduled[scheduled_to_original[scheduled]] = scheduled;
  }

  std::vector<GateCommutationProof> reordered_pair_proofs;
  for (std::size_t first = 0U; first < circuit.gates.size(); ++first) {
    for (std::size_t second = first + 1U; second < circuit.gates.size();
         ++second) {
      if (original_to_scheduled[first] < original_to_scheduled[second]) {
        continue;
      }
      ProofAttempt reproved = TryProveGateCommutation(
          circuit.gates[first], circuit.gates[second], first, second,
          options.max_exact_action_wires,
          std::numeric_limits<std::uint64_t>::max());
      if (!reproved.proof.has_value()) {
        throw std::logic_error(
            "scheduler reordered a pair without a commutation proof");
      }
      reordered_pair_proofs.push_back(std::move(*reproved.proof));
    }
  }

  Circuit scheduled_circuit{circuit.num_qubits, circuit.seed, {}};
  scheduled_circuit.gates.reserve(circuit.gates.size());
  for (const std::size_t original : scheduled_to_original) {
    scheduled_circuit.gates.push_back(circuit.gates[original]);
  }
  scheduled_circuit.Validate();

  std::vector<std::size_t> identity(circuit.gates.size());
  for (std::size_t index = 0U; index < identity.size(); ++index) {
    identity[index] = index;
  }
  const double original_execution =
      EvaluateExpandedOrder(identity, costs, cost, false);
  const double scheduled_execution =
      EvaluateExpandedOrder(scheduled_to_original, costs, cost, false);
  const double preprocessing_elapsed =
      std::chrono::duration<double, std::nano>(
          std::chrono::steady_clock::now() - start)
          .count();
  const double amortized_preprocessing =
      CheckedAddCost(preprocessing_elapsed,
                     cost.additional_preprocessing_ns) /
      static_cast<double>(cost.expected_repetitions);
  double scheduled_net_cost =
      CheckedAddCost(scheduled_execution, amortized_preprocessing);
  scheduled_net_cost =
      CheckedAddCost(scheduled_net_cost, cost.schedule_installation_ns);
  scheduled_net_cost =
      CheckedAddCost(scheduled_net_cost, cost.state_restoration_ns);
  const double net_savings = original_execution - scheduled_net_cost;
  const bool recommended =
      !IsIdentityOrder(scheduled_to_original) &&
      net_savings >= cost.minimum_net_savings_ns;

  return {
      std::move(scheduled_circuit),
      std::move(scheduled_to_original),
      std::move(original_to_scheduled),
      std::move(dependencies),
      std::move(reordered_pair_proofs),
      original_execution,
      scheduled_execution,
      preprocessing_elapsed,
      net_savings,
      states_evaluated,
      assignments_checked,
      skipped_by_budget,
      search_truncated,
      recommended,
  };
}

}  // namespace sparseq
