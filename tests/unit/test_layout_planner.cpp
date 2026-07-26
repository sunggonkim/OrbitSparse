#include "sparseq/dense_backend.hpp"
#include "sparseq/layout_planner.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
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
  const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
  return MakeGate("h", {target},
                  {{inverse_sqrt_two, 0.0}, {inverse_sqrt_two, 0.0},
                   {inverse_sqrt_two, 0.0}, {-inverse_sqrt_two, 0.0}});
}

Gate Phase(std::uint32_t target) {
  return MakeGate("s", {target},
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {0.0, 1.0}});
}

Gate Swap(std::uint32_t first, std::uint32_t second) {
  return MakeGate(
      "swap", {first, second},
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}});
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

bool IsBijection(std::span<const std::uint32_t> mapping) {
  std::vector<std::uint32_t> sorted(mapping.begin(), mapping.end());
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t index = 0U; index < sorted.size(); ++index) {
    if (sorted[index] != index) {
      return false;
    }
  }
  return true;
}

void Apply(DenseBackend& backend, const Circuit& circuit) {
  for (const Gate& gate : circuit.gates) {
    backend.ApplyGate(gate);
  }
}

void TestIdentityAndBijection() {
  Circuit empty{6U, 17U, {}};
  const auto plan = sparseq::PlanWireLayout(empty, 3U);
  const std::vector<std::uint32_t> identity{0U, 1U, 2U, 3U, 4U, 5U};
  Check(plan.logical_to_physical == identity,
        "identity wins a zero-cost layout tie");
  Check(IsBijection(plan.logical_to_physical),
        "planner always returns a bijection");
  Check(plan.original_cost.weighted_cost_units == 0U &&
            plan.planned_cost == plan.original_cost,
        "empty circuit has a zero original and planned cost");

  CheckThrows<std::invalid_argument>(
      [&empty] { static_cast<void>(sparseq::PlanWireLayout(empty, 7U)); },
      "block_bits above circuit width is rejected");
  CheckThrows<std::invalid_argument>(
      [&empty] {
        const std::vector<std::uint32_t> invalid{
            0U, 0U, 2U, 3U, 4U, 5U};
        static_cast<void>(sparseq::ApplyWireLayout(empty, invalid));
      },
      "non-bijective wire maps are rejected");

  std::vector<std::uint32_t> too_wide(63U);
  std::iota(too_wide.begin(), too_wide.end(), 0U);
  const std::vector<std::complex<double>> singleton{{1.0, 0.0}};
  CheckThrows<std::invalid_argument>(
      [&singleton, &too_wide] {
        static_cast<void>(
            sparseq::PermuteStateLogicalToPhysical(singleton, too_wide));
      },
      "state permutation rejects a shift width of 63");
}

Circuit ConstructPlannerCircuit() {
  Circuit circuit;
  circuit.num_qubits = 4U;
  circuit.seed = 99U;
  for (std::size_t repetition = 0U; repetition < 8U; ++repetition) {
    circuit.gates.push_back(Rbs(0U, 2U, 0.31));
  }
  circuit.gates.push_back(X(1U));
  circuit.gates.push_back(X(3U));
  return circuit;
}

void TestDeterminismAndPredictedReduction() {
  const Circuit circuit = ConstructPlannerCircuit();
  const auto first = sparseq::PlanWireLayout(circuit, 2U);
  const auto second = sparseq::PlanWireLayout(circuit, 2U);
  Check(first.logical_to_physical == second.logical_to_physical &&
            first.original_cost == second.original_cost &&
            first.planned_cost == second.planned_cost &&
            first.evaluated_layouts == second.evaluated_layouts,
        "static layout planning is deterministic");
  Check(first.planned_cost.weighted_cost_units <
            first.original_cost.weighted_cost_units,
        "planner reduces the predicted cost of the constructed circuit");
  Check(first.planned_cost.mixed_target_gates <
            first.original_cost.mixed_target_gates,
        "planner reduces predicted mixed-target gates");
  Check(first.logical_to_physical[0U] < 2U &&
            first.logical_to_physical[2U] < 2U,
        "frequent generic two-target operands are co-located internally");
  Check(first.logical_to_physical[1U] >= 2U &&
            first.logical_to_physical[3U] >= 2U,
        "signed monomial-only wires move to metadata-friendly external bits");

  const std::vector<std::uint32_t> identity{0U, 1U, 2U, 3U};
  const auto mixed =
      sparseq::ClassifyGateLayout(circuit.gates.front(), identity, 2U);
  Check(mixed.gate_class == sparseq::LayoutGateClass::kGeneric &&
            mixed.target_locality ==
                sparseq::LayoutTargetLocality::kMixed &&
            !mixed.metadata_only_eligible,
        "generic mixed-target gate classification is explicit");

  const Gate controlled_x = X(3U, {{2U, true}});
  const auto metadata =
      sparseq::ClassifyGateLayout(controlled_x, identity, 2U);
  Check(metadata.gate_class ==
            sparseq::LayoutGateClass::kSignedMonomial &&
            metadata.target_locality ==
                sparseq::LayoutTargetLocality::kExternal &&
            metadata.metadata_only_eligible,
        "external CX is classified as metadata-only eligible");
  const Gate blocked_x = X(3U, {{0U, true}});
  const auto blocked =
      sparseq::ClassifyGateLayout(blocked_x, identity, 2U);
  Check(!blocked.metadata_only_eligible &&
            blocked.operands_cross_boundary &&
            blocked.weighted_cost_units > metadata.weighted_cost_units,
        "internal control prevents external CX metadata eligibility");
  const auto mixed_swap =
      sparseq::ClassifyGateLayout(Swap(0U, 3U), identity, 2U);
  Check(mixed_swap.gate_class ==
            sparseq::LayoutGateClass::kSignedMonomial &&
            mixed_swap.target_locality ==
                sparseq::LayoutTargetLocality::kMixed &&
            !mixed_swap.metadata_only_eligible,
        "cross-boundary SWAP is signed monomial but not metadata-only");
}

void TestWireRewritePreservesGateRepresentation() {
  Circuit circuit;
  circuit.num_qubits = 4U;
  circuit.seed = 42U;
  circuit.gates = {Rbs(0U, 3U, 0.27), X(2U, {{1U, false}})};
  const std::vector<std::uint32_t> mapping{3U, 0U, 2U, 1U};
  const Circuit rewritten = sparseq::ApplyWireLayout(circuit, mapping);
  Check(rewritten.seed == circuit.seed &&
            rewritten.gates[0U].targets ==
                std::vector<std::uint32_t>({3U, 1U}) &&
            rewritten.gates[1U].targets ==
                std::vector<std::uint32_t>({2U}) &&
            rewritten.gates[1U].controls[0U].qubit == 0U,
        "wire rewrite maps identifiers without reordering targets");
  Check(rewritten.gates[0U].name == circuit.gates[0U].name &&
            rewritten.gates[0U].matrix == circuit.gates[0U].matrix &&
            rewritten.gates[1U].controls[0U].value ==
                circuit.gates[1U].controls[0U].value,
        "wire rewrite preserves names, matrices, and control values");
}

void TestStateRoundTrip() {
  const std::vector<std::uint32_t> mapping{2U, 4U, 1U, 3U, 0U};
  std::vector<std::complex<double>> state(32U);
  for (std::size_t index = 0U; index < state.size(); ++index) {
    state[index] = {
        static_cast<double>(index) / 17.0 - 0.75,
        0.5 - static_cast<double>(index) / 29.0,
    };
  }
  const auto physical =
      sparseq::PermuteStateLogicalToPhysical(state, mapping);
  const auto restored =
      sparseq::PermuteStatePhysicalToLogical(physical, mapping);
  Check(restored == state,
        "arbitrary complex state round-trips through a wire permutation");
  CheckThrows<std::invalid_argument>(
      [&mapping] {
        const std::vector<std::complex<double>> wrong_size(31U);
        static_cast<void>(
            sparseq::PermuteStateLogicalToPhysical(wrong_size, mapping));
      },
      "state permutation validates the exact amplitude count");
}

Circuit RandomCircuit(std::uint32_t num_qubits, std::mt19937_64& random) {
  Circuit circuit;
  circuit.num_qubits = num_qubits;
  circuit.seed = random();
  constexpr std::size_t kDepth = 18U;
  for (std::size_t depth = 0U; depth < kDepth; ++depth) {
    const std::uint32_t first =
        static_cast<std::uint32_t>(random() % num_qubits);
    const std::uint32_t kind =
        static_cast<std::uint32_t>(random() % (num_qubits > 1U ? 6U : 3U));
    if (kind == 0U) {
      circuit.gates.push_back(H(first));
    } else if (kind == 1U) {
      circuit.gates.push_back(X(first));
    } else if (kind == 2U) {
      circuit.gates.push_back(Phase(first));
    } else {
      std::uint32_t second =
          static_cast<std::uint32_t>(random() % (num_qubits - 1U));
      if (second >= first) {
        ++second;
      }
      if (kind == 3U) {
        circuit.gates.push_back(Swap(first, second));
      } else if (kind == 4U) {
        circuit.gates.push_back(
            Rbs(first, second,
                0.05 + static_cast<double>(random() % 1000U) / 2000.0));
      } else {
        circuit.gates.push_back(X(second, {{first, true}}));
      }
    }
  }
  circuit.Validate();
  return circuit;
}

std::vector<std::complex<double>> RandomState(std::uint32_t num_qubits,
                                              std::mt19937_64& random) {
  const std::size_t count = std::size_t{1} << num_qubits;
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<std::complex<double>> state(count);
  double norm_squared = 0.0;
  for (std::complex<double>& amplitude : state) {
    amplitude = {distribution(random), distribution(random)};
    norm_squared += std::norm(amplitude);
  }
  const double inverse_norm = 1.0 / std::sqrt(norm_squared);
  for (std::complex<double>& amplitude : state) {
    amplitude *= inverse_norm;
  }
  return state;
}

void TestRandomizedDenseSemanticEquivalence() {
  std::mt19937_64 random(0x5a17c0deULL);
  for (std::uint32_t num_qubits = 1U; num_qubits <= 8U; ++num_qubits) {
    for (std::size_t trial = 0U; trial < 4U; ++trial) {
      const Circuit circuit = RandomCircuit(num_qubits, random);
      const std::vector<std::complex<double>> logical_input =
          RandomState(num_qubits, random);
      std::vector<std::uint32_t> mapping(num_qubits);
      std::iota(mapping.begin(), mapping.end(), 0U);
      std::shuffle(mapping.begin(), mapping.end(), random);

      DenseBackend logical;
      logical.Initialize(num_qubits);
      logical.ImportState(logical_input);
      Apply(logical, circuit);

      const Circuit physical_circuit =
          sparseq::ApplyWireLayout(circuit, mapping);
      const auto physical_input =
          sparseq::PermuteStateLogicalToPhysical(logical_input, mapping);
      DenseBackend physical;
      physical.Initialize(num_qubits);
      physical.ImportState(physical_input);
      Apply(physical, physical_circuit);
      const auto restored = sparseq::PermuteStatePhysicalToLogical(
          physical.ExportState(), mapping);
      const auto expected = logical.ExportState();

      Check(restored.size() == expected.size(),
            "restored dense state retains its dimension");
      double maximum_error = 0.0;
      for (std::size_t index = 0U; index < expected.size(); ++index) {
        maximum_error =
            std::max(maximum_error, std::abs(restored[index] - expected[index]));
      }
      Check(maximum_error <= 2.0e-12,
            "rewritten randomized q<=8 circuit is densely equivalent");
    }
  }
}

}  // namespace

int main() {
  TestIdentityAndBijection();
  TestDeterminismAndPredictedReduction();
  TestWireRewritePreservesGateRepresentation();
  TestStateRoundTrip();
  TestRandomizedDenseSemanticEquivalence();
  if (failures != 0) {
    std::cerr << failures << " layout planner test(s) failed\n";
    return 1;
  }
  std::cout << "layout planner tests passed\n";
  return 0;
}
