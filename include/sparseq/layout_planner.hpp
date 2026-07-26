#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq {

// Static wire layout is an exact coordinate transformation.  Predictions below
// are integer scheduling surrogates only: they can choose a representation but
// never authorize support deletion or any other approximation.
enum class LayoutGateClass : std::uint8_t {
  kSignedMonomial,
  kGeneric,
};

enum class LayoutTargetLocality : std::uint8_t {
  kInternal,
  kExternal,
  kMixed,
};

struct GateLayoutCost {
  LayoutGateClass gate_class{LayoutGateClass::kGeneric};
  LayoutTargetLocality target_locality{LayoutTargetLocality::kInternal};
  bool metadata_only_eligible{false};
  // True when the targets and controls, considered together, occupy both the
  // block-internal and block-external coordinate spaces.
  bool operands_cross_boundary{false};
  std::uint64_t weighted_cost_units{};

  friend bool operator==(const GateLayoutCost&,
                         const GateLayoutCost&) = default;
};

struct LayoutCostBreakdown {
  std::uint64_t total_gates{};
  std::uint64_t signed_monomial_gates{};
  std::uint64_t generic_gates{};
  std::uint64_t internal_target_gates{};
  std::uint64_t external_target_gates{};
  std::uint64_t mixed_target_gates{};
  std::uint64_t metadata_only_eligible_gates{};
  std::uint64_t cross_boundary_operand_gates{};
  std::uint64_t weighted_cost_units{};

  friend bool operator==(const LayoutCostBreakdown&,
                         const LayoutCostBreakdown&) = default;
};

struct LayoutPlannerOptions {
  // Each pass accepts at most one best-improving internal/external wire swap.
  // The implementation rejects unbounded values so planning work remains
  // auditable even when configuration comes from an untrusted experiment file.
  std::size_t max_local_search_passes{16U};
};

struct WireLayoutPlan {
  std::uint32_t num_qubits{};
  std::uint32_t block_bits{};
  // logical_to_physical[logical_qubit] is the physical state-index bit used by
  // the rewritten circuit.  This vector is always a complete bijection.
  std::vector<std::uint32_t> logical_to_physical;
  LayoutCostBreakdown original_cost;
  LayoutCostBreakdown planned_cost;
  std::size_t accepted_local_search_swaps{};
  std::size_t evaluated_layouts{};
};

// Classify one validated gate under a complete logical-to-physical wire map.
// The integer weights describe relative implementation paths, not predicted
// nanoseconds; platform calibration may replace them in a future online layer.
[[nodiscard]] GateLayoutCost ClassifyGateLayout(
    const Gate& gate, std::span<const std::uint32_t> logical_to_physical,
    std::uint32_t block_bits);

[[nodiscard]] LayoutCostBreakdown PredictLayoutCost(
    const Circuit& circuit,
    std::span<const std::uint32_t> logical_to_physical,
    std::uint32_t block_bits);

// Build a deterministic static layout using a greedy partition seed followed
// by bounded best-improvement wire swaps.  An identity-seeded search is also
// evaluated, and identity wins every tie, so planned_cost never exceeds the
// original identity-layout cost.
[[nodiscard]] WireLayoutPlan PlanWireLayout(
    const Circuit& circuit, std::uint32_t block_bits,
    LayoutPlannerOptions options = {});

// Rewrite only target/control qubit identifiers.  Target ordering and the
// row-major gate matrices are preserved byte-for-byte.
[[nodiscard]] Circuit ApplyWireLayout(
    const Circuit& circuit,
    std::span<const std::uint32_t> logical_to_physical);

// Permute a fully materialized state into the coordinate system consumed by an
// ApplyWireLayout-rewritten circuit, and restore it afterward.  These helpers
// deliberately reject q >= 63 and all size/mapping mismatches before shifting
// or allocating.
[[nodiscard]] std::vector<std::complex<double>>
PermuteStateLogicalToPhysical(
    std::span<const std::complex<double>> logical_state,
    std::span<const std::uint32_t> logical_to_physical);

[[nodiscard]] std::vector<std::complex<double>>
PermuteStatePhysicalToLogical(
    std::span<const std::complex<double>> physical_state,
    std::span<const std::uint32_t> logical_to_physical);

}  // namespace sparseq
