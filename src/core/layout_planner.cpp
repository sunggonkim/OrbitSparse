#include "sparseq/layout_planner.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

constexpr std::uint32_t kMaximumSupportedQubits = 62U;
constexpr std::size_t kMaximumLocalSearchPasses = 1024U;

// These dimensionless weights encode the current block-sparse execution-path
// hierarchy.  They intentionally use integers so planner decisions are stable
// across hosts and compiler floating-point modes.
constexpr std::uint64_t kMetadataOnlySignedMonomialCost = 1U;
constexpr std::uint64_t kInternalPayloadCost = 8U;
constexpr std::uint64_t kInternalExternalControlPenalty = 4U;
constexpr std::uint64_t kCrossBoundarySignedMonomialCost = 64U;
constexpr std::uint64_t kMixedGenericCost = 64U;
constexpr std::uint64_t kExternalGenericCost = 96U;

void ValidateQubitCount(std::size_t num_qubits) {
  if (num_qubits > kMaximumSupportedQubits) {
    throw std::invalid_argument(
        "wire layout requires fewer than 63 qubits");
  }
}

void ValidateBlockBits(std::uint32_t num_qubits,
                       std::uint32_t block_bits) {
  if (block_bits > num_qubits) {
    throw std::invalid_argument(
        "wire-layout block_bits must not exceed circuit qubits");
  }
}

void ValidateWireMap(
    std::span<const std::uint32_t> logical_to_physical,
    std::size_t expected_qubits) {
  ValidateQubitCount(expected_qubits);
  if (logical_to_physical.size() != expected_qubits) {
    throw std::invalid_argument(
        "wire layout size must equal the number of circuit qubits");
  }
  std::vector<bool> occupied(expected_qubits, false);
  for (const std::uint32_t physical : logical_to_physical) {
    if (physical >= expected_qubits) {
      throw std::out_of_range(
          "wire layout contains an out-of-range physical qubit");
    }
    if (occupied[physical]) {
      throw std::invalid_argument("wire layout must be bijective");
    }
    occupied[physical] = true;
  }
}

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t left,
                                       std::uint64_t right) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error("wire-layout cost counter overflow");
  }
  return left + right;
}

void CheckedIncrement(std::uint64_t& value) {
  value = CheckedAdd(value, 1U);
}

[[nodiscard]] bool IsSignedMonomial(const Gate& gate) noexcept {
  return GateAlgebraClass(gate) == std::string_view{"signed_monomial"};
}

[[nodiscard]] GateLayoutCost ClassifyGateWithInternalPartition(
    const Gate& gate, std::span<const std::uint8_t> internal) {
  std::size_t internal_target_count = 0U;
  bool has_internal_operand = false;
  bool has_external_operand = false;
  for (const std::uint32_t target : gate.targets) {
    if (internal[target]) {
      ++internal_target_count;
      has_internal_operand = true;
    } else {
      has_external_operand = true;
    }
  }

  bool all_controls_external = true;
  bool has_external_control = false;
  for (const Control& control : gate.controls) {
    if (internal[control.qubit]) {
      all_controls_external = false;
      has_internal_operand = true;
    } else {
      has_external_control = true;
      has_external_operand = true;
    }
  }

  LayoutTargetLocality locality = LayoutTargetLocality::kMixed;
  if (internal_target_count == gate.targets.size()) {
    locality = LayoutTargetLocality::kInternal;
  } else if (internal_target_count == 0U) {
    locality = LayoutTargetLocality::kExternal;
  }

  const bool signed_monomial = IsSignedMonomial(gate);
  const bool metadata_only_eligible =
      signed_monomial && locality == LayoutTargetLocality::kExternal &&
      all_controls_external;

  std::uint64_t cost = 0U;
  if (metadata_only_eligible) {
    cost = kMetadataOnlySignedMonomialCost;
  } else if (locality == LayoutTargetLocality::kInternal) {
    cost = kInternalPayloadCost;
    if (has_external_control) {
      cost = CheckedAdd(cost, kInternalExternalControlPenalty);
    }
  } else if (signed_monomial) {
    // Mixed SWAP targets and an external X/CX with an internal control both
    // leave the exact block-monomial metadata path and touch payload.
    cost = kCrossBoundarySignedMonomialCost;
  } else if (locality == LayoutTargetLocality::kMixed) {
    cost = kMixedGenericCost;
  } else {
    cost = kExternalGenericCost;
  }

  return {
      signed_monomial ? LayoutGateClass::kSignedMonomial
                      : LayoutGateClass::kGeneric,
      locality,
      metadata_only_eligible,
      has_internal_operand && has_external_operand,
      cost,
  };
}

[[nodiscard]] LayoutCostBreakdown PredictPartitionCost(
    const Circuit& circuit, std::span<const std::uint8_t> internal) {
  if (internal.size() != circuit.num_qubits) {
    throw std::logic_error("internal wire partition has the wrong size");
  }

  LayoutCostBreakdown result;
  for (const Gate& gate : circuit.gates) {
    const GateLayoutCost classification =
        ClassifyGateWithInternalPartition(gate, internal);
    CheckedIncrement(result.total_gates);
    if (classification.gate_class == LayoutGateClass::kSignedMonomial) {
      CheckedIncrement(result.signed_monomial_gates);
    } else {
      CheckedIncrement(result.generic_gates);
    }
    switch (classification.target_locality) {
      case LayoutTargetLocality::kInternal:
        CheckedIncrement(result.internal_target_gates);
        break;
      case LayoutTargetLocality::kExternal:
        CheckedIncrement(result.external_target_gates);
        break;
      case LayoutTargetLocality::kMixed:
        CheckedIncrement(result.mixed_target_gates);
        break;
    }
    if (classification.metadata_only_eligible) {
      CheckedIncrement(result.metadata_only_eligible_gates);
    }
    if (classification.operands_cross_boundary) {
      CheckedIncrement(result.cross_boundary_operand_gates);
    }
    result.weighted_cost_units =
        CheckedAdd(result.weighted_cost_units,
                   classification.weighted_cost_units);
  }
  return result;
}

[[nodiscard]] std::vector<std::uint32_t> MakeCanonicalWireMap(
    std::span<const std::uint8_t> internal, std::uint32_t block_bits) {
  const std::size_t internal_count = static_cast<std::size_t>(
      std::count(internal.begin(), internal.end(), std::uint8_t{1U}));
  if (internal_count != block_bits) {
    throw std::logic_error(
        "wire partition does not contain exactly block_bits internal wires");
  }

  std::vector<std::uint32_t> mapping(internal.size(), 0U);
  std::uint32_t next_internal = 0U;
  std::uint32_t next_external = block_bits;
  for (std::size_t logical = 0U; logical < internal.size(); ++logical) {
    if (internal[logical]) {
      mapping[logical] = next_internal;
      ++next_internal;
    } else {
      mapping[logical] = next_external;
      ++next_external;
    }
  }
  return mapping;
}

[[nodiscard]] std::vector<std::uint8_t> IdentityPartition(
    std::uint32_t num_qubits, std::uint32_t block_bits) {
  std::vector<std::uint8_t> internal(num_qubits, 0U);
  for (std::uint32_t logical = 0U; logical < block_bits; ++logical) {
    internal[logical] = 1U;
  }
  return internal;
}

[[nodiscard]] std::vector<std::uint8_t> GreedyPartition(
    const Circuit& circuit, std::uint32_t block_bits,
    std::size_t& evaluations) {
  std::vector<std::uint8_t> selected(circuit.num_qubits, 0U);
  for (std::uint32_t slot = 0U; slot < block_bits; ++slot) {
    std::uint32_t best_logical = circuit.num_qubits;
    std::uint64_t best_cost = std::numeric_limits<std::uint64_t>::max();
    for (std::uint32_t logical = 0U; logical < circuit.num_qubits; ++logical) {
      if (selected[logical]) {
        continue;
      }
      selected[logical] = 1U;
      const std::uint64_t candidate_cost =
          PredictPartitionCost(circuit, selected).weighted_cost_units;
      ++evaluations;
      selected[logical] = 0U;
      if (candidate_cost < best_cost ||
          (candidate_cost == best_cost && logical < best_logical)) {
        best_cost = candidate_cost;
        best_logical = logical;
      }
    }
    if (best_logical == circuit.num_qubits) {
      throw std::logic_error("greedy wire-layout selection made no progress");
    }
    selected[best_logical] = 1U;
  }
  return selected;
}

struct SearchResult {
  std::vector<std::uint8_t> internal;
  LayoutCostBreakdown cost;
  std::size_t accepted_swaps{};
};

[[nodiscard]] SearchResult ImproveBySwaps(
    const Circuit& circuit, std::vector<std::uint8_t> initial,
    std::size_t max_passes, std::size_t& evaluations) {
  const LayoutCostBreakdown initial_cost =
      PredictPartitionCost(circuit, initial);
  SearchResult result{
      std::move(initial),
      initial_cost,
      0U,
  };
  ++evaluations;

  for (std::size_t pass = 0U; pass < max_passes; ++pass) {
    std::uint64_t best_cost = result.cost.weighted_cost_units;
    std::uint32_t best_remove = circuit.num_qubits;
    std::uint32_t best_add = circuit.num_qubits;
    LayoutCostBreakdown best_breakdown = result.cost;

    for (std::uint32_t remove = 0U; remove < circuit.num_qubits; ++remove) {
      if (!result.internal[remove]) {
        continue;
      }
      for (std::uint32_t add = 0U; add < circuit.num_qubits; ++add) {
        if (result.internal[add]) {
          continue;
        }
        result.internal[remove] = 0U;
        result.internal[add] = 1U;
        const LayoutCostBreakdown candidate =
            PredictPartitionCost(circuit, result.internal);
        ++evaluations;
        result.internal[add] = 0U;
        result.internal[remove] = 1U;

        const std::pair<std::uint32_t, std::uint32_t> candidate_pair{
            remove, add};
        const std::pair<std::uint32_t, std::uint32_t> best_pair{
            best_remove, best_add};
        if (candidate.weighted_cost_units < best_cost ||
            (candidate.weighted_cost_units == best_cost &&
             candidate.weighted_cost_units <
                 result.cost.weighted_cost_units &&
             candidate_pair < best_pair)) {
          best_cost = candidate.weighted_cost_units;
          best_remove = remove;
          best_add = add;
          best_breakdown = candidate;
        }
      }
    }

    if (best_remove == circuit.num_qubits) {
      break;
    }
    result.internal[best_remove] = 0U;
    result.internal[best_add] = 1U;
    result.cost = best_breakdown;
    ++result.accepted_swaps;
  }
  return result;
}

[[nodiscard]] bool LexicographicallyLessPartition(
    std::span<const std::uint8_t> left,
    std::span<const std::uint8_t> right,
    std::uint32_t block_bits) {
  return MakeCanonicalWireMap(left, block_bits) <
         MakeCanonicalWireMap(right, block_bits);
}

[[nodiscard]] std::size_t CheckedAmplitudeCount(std::size_t num_qubits) {
  ValidateQubitCount(num_qubits);
  const std::uint64_t count64 =
      std::uint64_t{1} << static_cast<std::uint32_t>(num_qubits);
  if (count64 > std::numeric_limits<std::size_t>::max()) {
    throw std::length_error(
        "wire-layout state amplitude count overflows size_t");
  }
  const std::size_t count = static_cast<std::size_t>(count64);
  const std::vector<std::complex<double>> empty;
  if (count > empty.max_size()) {
    throw std::length_error(
        "wire-layout state exceeds complex vector capacity");
  }
  return count;
}

[[nodiscard]] std::uint64_t LogicalIndexToPhysical(
    std::uint64_t logical_index,
    std::span<const std::uint32_t> logical_to_physical) noexcept {
  std::uint64_t physical_index = 0U;
  for (std::size_t logical = 0U; logical < logical_to_physical.size();
       ++logical) {
    if ((logical_index &
         (std::uint64_t{1} << static_cast<std::uint32_t>(logical))) != 0U) {
      physical_index |= std::uint64_t{1} << logical_to_physical[logical];
    }
  }
  return physical_index;
}

}  // namespace

GateLayoutCost ClassifyGateLayout(
    const Gate& gate,
    std::span<const std::uint32_t> logical_to_physical,
    std::uint32_t block_bits) {
  ValidateQubitCount(logical_to_physical.size());
  if (logical_to_physical.size() >
      std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("wire layout qubit count is not representable");
  }
  const auto num_qubits =
      static_cast<std::uint32_t>(logical_to_physical.size());
  ValidateBlockBits(num_qubits, block_bits);
  ValidateWireMap(logical_to_physical, num_qubits);
  gate.Validate(num_qubits);

  std::vector<std::uint8_t> internal(num_qubits, 0U);
  for (std::uint32_t logical = 0U; logical < num_qubits; ++logical) {
    internal[logical] =
        logical_to_physical[logical] < block_bits ? 1U : 0U;
  }
  return ClassifyGateWithInternalPartition(gate, internal);
}

LayoutCostBreakdown PredictLayoutCost(
    const Circuit& circuit,
    std::span<const std::uint32_t> logical_to_physical,
    std::uint32_t block_bits) {
  circuit.Validate();
  ValidateBlockBits(circuit.num_qubits, block_bits);
  ValidateWireMap(logical_to_physical, circuit.num_qubits);

  std::vector<std::uint8_t> internal(circuit.num_qubits, 0U);
  for (std::uint32_t logical = 0U; logical < circuit.num_qubits; ++logical) {
    internal[logical] =
        logical_to_physical[logical] < block_bits ? 1U : 0U;
  }
  return PredictPartitionCost(circuit, internal);
}

WireLayoutPlan PlanWireLayout(const Circuit& circuit,
                              std::uint32_t block_bits,
                              LayoutPlannerOptions options) {
  circuit.Validate();
  ValidateBlockBits(circuit.num_qubits, block_bits);
  if (options.max_local_search_passes > kMaximumLocalSearchPasses) {
    throw std::invalid_argument(
        "wire-layout local-search bound exceeds the audited maximum");
  }

  std::vector<std::uint32_t> identity(circuit.num_qubits, 0U);
  std::iota(identity.begin(), identity.end(), 0U);
  const LayoutCostBreakdown original =
      PredictLayoutCost(circuit, identity, block_bits);

  std::size_t evaluations = 1U;
  const SearchResult identity_search =
      ImproveBySwaps(circuit,
                     IdentityPartition(circuit.num_qubits, block_bits),
                     options.max_local_search_passes, evaluations);
  const SearchResult greedy_search =
      ImproveBySwaps(circuit,
                     GreedyPartition(circuit, block_bits, evaluations),
                     options.max_local_search_passes, evaluations);

  const SearchResult* selected = &identity_search;
  if (greedy_search.cost.weighted_cost_units <
          identity_search.cost.weighted_cost_units ||
      (greedy_search.cost.weighted_cost_units ==
           identity_search.cost.weighted_cost_units &&
       LexicographicallyLessPartition(greedy_search.internal,
                                      identity_search.internal,
                                      block_bits))) {
    selected = &greedy_search;
  }

  std::vector<std::uint32_t> planned =
      MakeCanonicalWireMap(selected->internal, block_bits);
  LayoutCostBreakdown planned_cost = selected->cost;
  std::size_t accepted_swaps = selected->accepted_swaps;
  // This final guard is both a quality guarantee and a deterministic fallback
  // for future cost-model changes.
  if (planned_cost.weighted_cost_units >= original.weighted_cost_units) {
    planned = identity;
    planned_cost = original;
    accepted_swaps = 0U;
  }

  return {
      circuit.num_qubits,
      block_bits,
      std::move(planned),
      original,
      planned_cost,
      accepted_swaps,
      evaluations,
  };
}

Circuit ApplyWireLayout(
    const Circuit& circuit,
    std::span<const std::uint32_t> logical_to_physical) {
  circuit.Validate();
  ValidateWireMap(logical_to_physical, circuit.num_qubits);

  Circuit rewritten = circuit;
  for (Gate& gate : rewritten.gates) {
    for (std::uint32_t& target : gate.targets) {
      target = logical_to_physical[target];
    }
    for (Control& control : gate.controls) {
      control.qubit = logical_to_physical[control.qubit];
    }
  }
  rewritten.Validate();
  return rewritten;
}

std::vector<std::complex<double>> PermuteStateLogicalToPhysical(
    std::span<const std::complex<double>> logical_state,
    std::span<const std::uint32_t> logical_to_physical) {
  ValidateWireMap(logical_to_physical, logical_to_physical.size());
  const std::size_t amplitude_count =
      CheckedAmplitudeCount(logical_to_physical.size());
  if (logical_state.size() != amplitude_count) {
    throw std::invalid_argument(
        "logical state size must equal 2^layout_qubits");
  }

  std::vector<std::complex<double>> physical_state(amplitude_count);
  for (std::size_t logical_index = 0U; logical_index < amplitude_count;
       ++logical_index) {
    const std::uint64_t physical_index = LogicalIndexToPhysical(
        static_cast<std::uint64_t>(logical_index), logical_to_physical);
    physical_state[static_cast<std::size_t>(physical_index)] =
        logical_state[logical_index];
  }
  return physical_state;
}

std::vector<std::complex<double>> PermuteStatePhysicalToLogical(
    std::span<const std::complex<double>> physical_state,
    std::span<const std::uint32_t> logical_to_physical) {
  ValidateWireMap(logical_to_physical, logical_to_physical.size());
  const std::size_t amplitude_count =
      CheckedAmplitudeCount(logical_to_physical.size());
  if (physical_state.size() != amplitude_count) {
    throw std::invalid_argument(
        "physical state size must equal 2^layout_qubits");
  }

  std::vector<std::complex<double>> logical_state(amplitude_count);
  for (std::size_t logical_index = 0U; logical_index < amplitude_count;
       ++logical_index) {
    const std::uint64_t physical_index = LogicalIndexToPhysical(
        static_cast<std::uint64_t>(logical_index), logical_to_physical);
    logical_state[logical_index] =
        physical_state[static_cast<std::size_t>(physical_index)];
  }
  return logical_state;
}

}  // namespace sparseq
