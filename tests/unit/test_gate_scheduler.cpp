#include "sparseq/dense_backend.hpp"
#include "sparseq/gate_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::Circuit;
using sparseq::Control;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::GateCommutationProofKind;
using sparseq::GateScheduleCost;
using sparseq::GateScheduleMode;
using sparseq::GateScheduleNetCost;
using sparseq::GateSchedulePlan;
using sparseq::GateSchedulerOptions;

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

Gate MakeGate(std::string name, std::vector<std::uint32_t> targets,
              std::vector<std::complex<double>> matrix,
              std::vector<Control> controls = {}) {
  return {
      std::move(name),
      std::move(targets),
      std::move(controls),
      std::move(matrix),
  };
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("x", {target},
                  {{0.0, 0.0}, {1.0, 0.0},
                   {1.0, 0.0}, {0.0, 0.0}},
                  std::move(controls));
}

Gate H(std::uint32_t target) {
  const double scale = 1.0 / std::sqrt(2.0);
  return MakeGate("h", {target},
                  {{scale, 0.0}, {scale, 0.0},
                   {scale, 0.0}, {-scale, 0.0}});
}

Gate Phase(std::uint32_t target, double radians,
           std::vector<Control> controls = {}) {
  return MakeGate(
      "phase", {target},
      {{1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, std::polar(1.0, radians)},
      std::move(controls));
}

Gate Swap(std::uint32_t first, std::uint32_t second,
          std::vector<Control> controls = {}) {
  return MakeGate(
      "swap", {first, second},
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}},
      std::move(controls));
}

Gate Rbs(std::uint32_t first, std::uint32_t second, double radians) {
  const double cosine = std::cos(radians);
  const double sine = std::sin(radians);
  return MakeGate(
      "rbs", {first, second},
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {cosine, 0.0}, {-sine, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {sine, 0.0}, {cosine, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}});
}

Gate TwoTargetDiagonal(std::uint32_t first, std::uint32_t second,
                       double radians) {
  const std::complex<double> phase = std::polar(1.0, radians);
  return MakeGate(
      "two_target_diagonal", {first, second},
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, phase, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, std::conj(phase), {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0}});
}

Gate GeneralMonomial(std::uint32_t target, double first_phase,
                     double second_phase) {
  return MakeGate(
      "general_monomial", {target},
      {{0.0, 0.0}, std::polar(1.0, first_phase),
       std::polar(1.0, second_phase), {0.0, 0.0}});
}

void ApplyCircuit(DenseBackend& backend, const Circuit& circuit) {
  for (const Gate& gate : circuit.gates) {
    backend.ApplyGate(gate);
  }
}

std::vector<std::complex<double>> RandomState(
    std::uint32_t num_qubits, std::mt19937_64& random) {
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<std::complex<double>> result(
      std::size_t{1} << num_qubits);
  double norm_squared = 0.0;
  for (std::complex<double>& amplitude : result) {
    amplitude = {distribution(random), distribution(random)};
    norm_squared += std::norm(amplitude);
  }
  const double inverse_norm = 1.0 / std::sqrt(norm_squared);
  for (std::complex<double>& amplitude : result) {
    amplitude *= inverse_norm;
  }
  return result;
}

double RelativeL2(std::span<const std::complex<double>> left,
                  std::span<const std::complex<double>> right) {
  double difference = 0.0;
  double reference = 0.0;
  for (std::size_t index = 0U; index < left.size(); ++index) {
    difference += std::norm(left[index] - right[index]);
    reference += std::norm(left[index]);
  }
  return std::sqrt(difference / reference);
}

void CheckDenseEquivalent(const Circuit& original, const Circuit& scheduled,
                          std::span<const std::complex<double>> initial,
                          const std::string& context) {
  DenseBackend reference;
  DenseBackend transformed;
  reference.Initialize(original.num_qubits);
  transformed.Initialize(original.num_qubits);
  reference.ImportState(initial);
  transformed.ImportState(initial);
  ApplyCircuit(reference, original);
  ApplyCircuit(transformed, scheduled);
  Check(RelativeL2(reference.ExportState(), transformed.ExportState()) <=
            2.0e-12,
        context + " is full-state equivalent");
}

void CheckProofCompleteness(const GateSchedulePlan& plan,
                            const Circuit& original,
                            std::uint32_t max_proof_wires,
                            const std::string& context) {
  std::size_t inversion_count = 0U;
  for (std::size_t first = 0U; first < original.gates.size(); ++first) {
    for (std::size_t second = first + 1U;
         second < original.gates.size(); ++second) {
      if (plan.original_to_scheduled[first] >
          plan.original_to_scheduled[second]) {
        ++inversion_count;
        const auto found = std::find_if(
            plan.reordered_pair_proofs.begin(),
            plan.reordered_pair_proofs.end(),
            [first, second](const auto& proof) {
              return proof.first_original_index == first &&
                     proof.second_original_index == second;
            });
        Check(found != plan.reordered_pair_proofs.end(),
              context + " has a proof for every inversion");
        const auto reproved = sparseq::ProveGateCommutation(
            original.gates[first], original.gates[second],
            original.num_qubits, max_proof_wires);
        Check(reproved.has_value(),
              context + " inversion independently re-proves");
        if (found != plan.reordered_pair_proofs.end() &&
            reproved.has_value()) {
          Check(found->kind == reproved->kind &&
                    found->first_gate_digest ==
                        sparseq::GateSemanticDigest(
                            original.gates[first]) &&
                    found->second_gate_digest ==
                        sparseq::GateSemanticDigest(
                            original.gates[second]),
                context + " proof kind and digests bind the source gates");
        }
      }
    }
  }
  Check(inversion_count == plan.reordered_pair_proofs.size(),
        context + " emits exactly one proof per inversion");

  for (const auto& dependency : plan.dependencies) {
    Check(plan.original_to_scheduled[dependency.before_original_index] <
              plan.original_to_scheduled[
                  dependency.after_original_index],
          context + " preserves every unproved dependency");
  }
}

void TestCommutationRules() {
  {
    const auto proof =
        sparseq::ProveGateCommutation(H(0U), X(2U, {{1U, false}}), 3U);
    Check(proof.has_value() &&
              proof->kind ==
                  GateCommutationProofKind::kDisjointResources &&
              proof->basis_assignments_checked == 0U,
          "disjoint target/control resource sets commute");
  }
  {
    const auto proof = sparseq::ProveGateCommutation(
        Phase(0U, 0.31, {{2U, false}}),
        TwoTargetDiagonal(0U, 1U, -0.47), 3U);
    Check(proof.has_value() &&
              proof->kind == GateCommutationProofKind::kGlobalDiagonal &&
              proof->resource_union ==
                  std::vector<std::uint32_t>({0U, 1U, 2U}),
          "shared controlled diagonal gates receive a global diagonal proof");
  }
  {
    const auto proof = sparseq::ProveGateCommutation(
        X(1U, {{0U, true}}), X(2U, {{0U, true}}), 3U);
    Check(proof.has_value() &&
              proof->kind ==
                  GateCommutationProofKind::kExactMonomialAction &&
              proof->basis_assignments_checked == 8U,
          "commuting controlled monomial actions are exhaustively proved");
  }
  {
    const Gate monomial = GeneralMonomial(0U, 0.29, -0.61);
    const auto proof =
        sparseq::ProveGateCommutation(monomial, monomial, 1U);
    Check(proof.has_value() &&
              proof->kind ==
                  GateCommutationProofKind::kExactMonomialAction,
          "general complex monomial matrices use exact action proof");
  }
  Check(!sparseq::ProveGateCommutation(
             X(1U, {{0U, true}}), X(0U, {{1U, true}}), 2U)
             .has_value(),
        "cross-controlled permutations that do not commute stay ordered");
  Check(!sparseq::ProveGateCommutation(X(0U), Phase(0U, 0.73), 1U)
             .has_value(),
        "phase-sensitive monomial actions are not falsely commuted");
  Check(!sparseq::ProveGateCommutation(H(0U), X(0U), 1U).has_value(),
        "shared generic gates stay ordered without a proof");
  Check(!sparseq::ProveGateCommutation(
             X(1U, {{0U, true}}), X(2U, {{0U, true}}), 3U, 2U)
             .has_value(),
        "monomial proof wire limit fails closed");
}

Circuit LocalityCircuit() {
  return {3U, 17U, {H(0U), H(1U), H(2U)}};
}

GateScheduleNetCost LocalityCost() {
  GateScheduleNetCost cost;
  cost.gates = {
      GateScheduleCost{7U, 0.0, 10.0, 1.0, 0.0},
      GateScheduleCost{9U, 0.0, 10.0, 1.0, 0.0},
      GateScheduleCost{7U, 0.0, 10.0, 1.0, 0.0},
  };
  cost.payload_locality_switch_ns = 1.0e6;
  cost.expected_repetitions = 1'000'000'000U;
  return cost;
}

void TestIdentityGreedyAndNetCost() {
  const Circuit circuit = LocalityCircuit();
  GateSchedulerOptions identity_options;
  identity_options.mode = GateScheduleMode::kIdentity;
  const auto identity =
      sparseq::PlanGateSchedule(circuit, LocalityCost(), identity_options);
  Check(identity.scheduled_to_original ==
            std::vector<std::size_t>({0U, 1U, 2U}) &&
            identity.reordered_pair_proofs.empty() &&
            !identity.recommended_by_net_cost,
        "identity mode preserves the source order and emits no proof");

  GateSchedulerOptions greedy_options;
  greedy_options.mode = GateScheduleMode::kGreedyPayloadLocality;
  const auto greedy =
      sparseq::PlanGateSchedule(circuit, LocalityCost(), greedy_options);
  const auto greedy_repeat =
      sparseq::PlanGateSchedule(circuit, LocalityCost(), greedy_options);
  Check(greedy.scheduled_to_original ==
            std::vector<std::size_t>({0U, 2U, 1U}),
        "greedy scheduler groups equal payload-locality keys");
  Check(greedy.scheduled_to_original ==
            greedy_repeat.scheduled_to_original &&
            greedy.original_to_scheduled ==
                greedy_repeat.original_to_scheduled &&
            greedy.reordered_pair_proofs ==
                greedy_repeat.reordered_pair_proofs,
        "scheduler tie-breaking and proof emission are deterministic");
  Check(greedy.scheduled_predicted_execution_ns <
            greedy.original_predicted_execution_ns &&
            greedy.amortized_predicted_net_savings_ns > 0.0 &&
            greedy.recommended_by_net_cost,
        "net model recommends an amortized profitable schedule");
  CheckProofCompleteness(greedy, circuit, 12U, "greedy schedule");

  GateScheduleNetCost losing_cost = LocalityCost();
  losing_cost.expected_repetitions = 1U;
  losing_cost.additional_preprocessing_ns = 1.0e12;
  const auto losing =
      sparseq::PlanGateSchedule(circuit, losing_cost, greedy_options);
  Check(!losing.recommended_by_net_cost &&
            losing.amortized_predicted_net_savings_ns < 0.0,
        "caller can reject a correct schedule that loses after preprocessing");
}

void TestDensityBeamAndOracleModes() {
  Circuit circuit{3U, 99U, {H(0U), H(1U), H(2U)}};
  GateScheduleNetCost cost;
  cost.gates = {
      GateScheduleCost{0U, 0.0, 1000.0, 1.0, 0.0},
      GateScheduleCost{1U, 1.0, 0.0, 0.1, 0.0},
      GateScheduleCost{0U, 0.0, 100.0, 1.0, 0.0},
  };
  cost.expected_repetitions = 1'000'000'000U;

  std::mt19937_64 random(0x51ceda7aULL);
  const auto initial = RandomState(circuit.num_qubits, random);
  for (const GateScheduleMode mode :
       {GateScheduleMode::kDensityLookahead,
        GateScheduleMode::kOfflineBeam,
        GateScheduleMode::kOfflineOracle}) {
    GateSchedulerOptions options;
    options.mode = mode;
    options.beam_width = 8U;
    options.max_search_states = 10000U;
    options.max_oracle_gates = 6U;
    const auto plan = sparseq::PlanGateSchedule(circuit, cost, options);
    Check(plan.scheduled_to_original.front() == 1U,
          std::string(sparseq::ToString(mode)) +
              " brings the cost-only density reducer forward");
    CheckProofCompleteness(plan, circuit, 12U,
                           sparseq::ToString(mode));
    CheckDenseEquivalent(circuit, plan.scheduled_circuit, initial,
                         sparseq::ToString(mode));
  }

  GateSchedulerOptions truncated_options;
  truncated_options.mode = GateScheduleMode::kOfflineBeam;
  truncated_options.beam_width = 2U;
  truncated_options.max_search_states = 1U;
  const auto truncated =
      sparseq::PlanGateSchedule(circuit, cost, truncated_options);
  Check(truncated.search_truncated &&
            truncated.scheduled_to_original.size() ==
                circuit.gates.size() &&
            truncated.search_states_evaluated <=
                truncated_options.max_search_states,
        "bounded beam reports truncation and returns a complete safe order");
  CheckProofCompleteness(truncated, circuit, 12U,
                         "truncated beam schedule");

  GateSchedulerOptions rejected_oracle;
  rejected_oracle.mode = GateScheduleMode::kOfflineOracle;
  rejected_oracle.max_oracle_gates = 2U;
  CheckThrows<std::invalid_argument>(
      [&circuit, &cost, rejected_oracle] {
        static_cast<void>(
            sparseq::PlanGateSchedule(circuit, cost, rejected_oracle));
      },
      "oracle refuses circuits above its explicit gate bound");

  GateSchedulerOptions exhausted_oracle;
  exhausted_oracle.mode = GateScheduleMode::kOfflineOracle;
  exhausted_oracle.max_oracle_gates = 6U;
  exhausted_oracle.max_search_states = 1U;
  CheckThrows<std::runtime_error>(
      [&circuit, &cost, exhausted_oracle] {
        static_cast<void>(
            sparseq::PlanGateSchedule(circuit, cost, exhausted_oracle));
      },
      "oracle fails closed when its explicit search-state budget is exhausted");
}

void TestDependenciesControlsAndBudget() {
  Circuit circuit{
      4U,
      7U,
      {
          X(1U, {{0U, true}}),
          X(0U, {{1U, true}}),
          Swap(2U, 3U, {{0U, false}}),
          Phase(1U, 0.23, {{3U, true}}),
          Rbs(0U, 2U, 0.41),
      },
  };
  GateScheduleNetCost cost;
  cost.gates.resize(circuit.gates.size());
  for (std::size_t index = 0U; index < cost.gates.size(); ++index) {
    cost.gates[index].fixed_gate_ns =
        static_cast<double>(cost.gates.size() - index);
    cost.gates[index].payload_locality_key =
        static_cast<std::uint64_t>(index % 2U);
  }
  GateSchedulerOptions options;
  options.mode = GateScheduleMode::kOfflineBeam;
  options.beam_width = 16U;
  const auto plan = sparseq::PlanGateSchedule(circuit, cost, options);
  Check(plan.original_to_scheduled[0U] <
            plan.original_to_scheduled[1U],
        "adversarial cross-control dependency remains ordered");
  CheckProofCompleteness(plan, circuit, 12U,
                         "controlled/two-target schedule");

  Circuit identical{1U, 3U, {X(0U), X(0U)}};
  GateScheduleNetCost reverse_cost;
  reverse_cost.gates = {
      GateScheduleCost{0U, 10.0, 0.0, 1.0, 0.0},
      GateScheduleCost{0U, 0.0, 0.0, 1.0, 0.0},
  };
  GateSchedulerOptions no_proof_budget;
  no_proof_budget.mode = GateScheduleMode::kDensityLookahead;
  no_proof_budget.max_total_action_assignments = 0U;
  const auto fixed =
      sparseq::PlanGateSchedule(identical, reverse_cost, no_proof_budget);
  Check(fixed.scheduled_to_original ==
            std::vector<std::size_t>({0U, 1U}) &&
            fixed.action_proofs_skipped_by_budget == 1U &&
            fixed.exact_action_assignments_checked == 0U,
        "exhausted monomial proof budget creates a dependency edge");
}

Circuit RandomCircuit(std::uint32_t num_qubits,
                      std::mt19937_64& random) {
  Circuit circuit;
  circuit.num_qubits = num_qubits;
  circuit.seed = random();
  const std::size_t depth =
      num_qubits <= 2U ? 14U : 22U;
  for (std::size_t index = 0U; index < depth; ++index) {
    const std::uint32_t first =
        static_cast<std::uint32_t>(random() % num_qubits);
    const std::uint32_t kinds =
        num_qubits == 1U ? 3U : (num_qubits == 2U ? 7U : 8U);
    const std::uint32_t kind =
        static_cast<std::uint32_t>(random() % kinds);
    if (kind == 0U) {
      circuit.gates.push_back(H(first));
    } else if (kind == 1U) {
      circuit.gates.push_back(X(first));
    } else if (kind == 2U) {
      circuit.gates.push_back(
          Phase(first, static_cast<double>(random() % 200U) / 113.0));
    } else {
      std::uint32_t second =
          static_cast<std::uint32_t>(random() % (num_qubits - 1U));
      if (second >= first) {
        ++second;
      }
      if (kind == 3U) {
        circuit.gates.push_back(Swap(first, second));
      } else if (kind == 4U) {
        circuit.gates.push_back(Rbs(
            first, second,
            0.03 + static_cast<double>(random() % 100U) / 211.0));
      } else if (kind == 5U) {
        circuit.gates.push_back(
            X(second, {{first, (random() & 1U) != 0U}}));
      } else if (kind == 6U) {
        circuit.gates.push_back(TwoTargetDiagonal(
            first, second,
            static_cast<double>(random() % 100U) / 97.0));
      } else {
        std::uint32_t third =
            static_cast<std::uint32_t>(random() % num_qubits);
        while (third == first || third == second) {
          third =
              static_cast<std::uint32_t>(random() % num_qubits);
        }
        circuit.gates.push_back(
            X(second, {{first, true}, {third, false}}));
      }
    }
  }
  circuit.Validate();
  return circuit;
}

void TestRandomizedDenseDifferential() {
  std::mt19937_64 random(0x9f812cb45ULL);
  for (std::uint32_t num_qubits = 1U; num_qubits <= 10U;
       ++num_qubits) {
    const Circuit circuit = RandomCircuit(num_qubits, random);
    GateScheduleNetCost cost;
    cost.gates.resize(circuit.gates.size());
    for (GateScheduleCost& gate : cost.gates) {
      gate.payload_locality_key = random() % 4U;
      gate.fixed_gate_ns =
          static_cast<double>(random() % 100U);
      gate.full_density_payload_ns =
          static_cast<double>(random() % 1000U);
      gate.predicted_density_scale =
          0.4 + static_cast<double>(random() % 120U) / 100.0;
      gate.predicted_density_bias =
          static_cast<double>(random() % 20U) / 100.0;
    }
    cost.payload_locality_switch_ns = 200.0;
    cost.expected_repetitions = 1'000'000'000U;

    GateSchedulerOptions options;
    if (num_qubits % 3U == 0U) {
      options.mode = GateScheduleMode::kOfflineBeam;
      options.beam_width = 12U;
      options.max_search_states = 5000U;
    } else if (num_qubits % 3U == 1U) {
      options.mode = GateScheduleMode::kGreedyPayloadLocality;
    } else {
      options.mode = GateScheduleMode::kDensityLookahead;
    }
    options.max_exact_action_wires = 10U;
    options.max_total_action_assignments = 1U << 24U;

    const auto plan = sparseq::PlanGateSchedule(circuit, cost, options);
    CheckProofCompleteness(
        plan, circuit, options.max_exact_action_wires,
        "random q=" + std::to_string(num_qubits));
    const auto state = RandomState(num_qubits, random);
    CheckDenseEquivalent(
        circuit, plan.scheduled_circuit, state,
        "random q=" + std::to_string(num_qubits));
  }
}

void TestValidationAndCostContract() {
  Circuit nonfinite{1U, 0U, {X(0U)}};
  nonfinite.gates[0U].matrix[0U] = {
      std::numeric_limits<double>::quiet_NaN(), 0.0};
  CheckThrows<std::invalid_argument>(
      [&nonfinite] {
        static_cast<void>(sparseq::PlanGateSchedule(nonfinite));
      },
      "nonfinite gate matrix is rejected before DAG construction");

  const Circuit circuit = LocalityCircuit();
  GateScheduleNetCost bad_cost = LocalityCost();
  bad_cost.gates[0U].predicted_density_scale =
      std::numeric_limits<double>::infinity();
  CheckThrows<std::invalid_argument>(
      [&circuit, &bad_cost] {
        static_cast<void>(
            sparseq::PlanGateSchedule(circuit, bad_cost));
      },
      "nonfinite cost-only density input is rejected");

  GateSchedulerOptions bad_options;
  bad_options.max_exact_action_wires = 21U;
  CheckThrows<std::invalid_argument>(
      [&circuit, bad_options] {
        static_cast<void>(
            sparseq::PlanGateSchedule(circuit, {}, bad_options));
      },
      "unbounded exact-action proof width is rejected");

  CheckThrows<std::invalid_argument>(
      [] {
        const std::vector<std::size_t> duplicate{0U, 0U};
        static_cast<void>(
            sparseq::EvaluateGateScheduleExecutionCost(
                duplicate, {}, duplicate.size()));
      },
      "cost evaluator requires a complete permutation");
}

}  // namespace

int main() {
  TestCommutationRules();
  TestIdentityGreedyAndNetCost();
  TestDensityBeamAndOracleModes();
  TestDependenciesControlsAndBudget();
  TestRandomizedDenseDifferential();
  TestValidationAndCostContract();

  if (failures != 0) {
    std::cerr << failures << " gate scheduler test(s) failed\n";
    return 1;
  }
  std::cout << "gate scheduler tests passed\n";
  return 0;
}
