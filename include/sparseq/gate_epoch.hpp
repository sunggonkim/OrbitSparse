#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq {

inline constexpr std::size_t kDefaultMaxFusedGatesPerEpoch = 1024U;

struct GateEpochBuilderOptions {
  // Only adjacent diagonal gates or adjacent monomial gates may share an
  // epoch. A zero bound is invalid; mixing and fallback epochs are singleton
  // regardless of this value.
  std::size_t max_fused_gates{kDefaultMaxFusedGatesPerEpoch};
};

struct GateEpoch {
  GateSemanticClass semantic_class{
      GateSemanticClass::kGenericFallback};
  // Half-open source-circuit range. Epoch construction never reorders gates.
  std::size_t begin_gate_index{};
  std::size_t end_gate_index{};
  // One canonical digest per source gate, in execution order.
  std::vector<std::string> gate_semantic_digests;
  // Domain-separated digest binding the class, range, and ordered gates.
  std::string digest;

  friend bool operator==(const GateEpoch&, const GateEpoch&) = default;
};

struct GateEpochPlan {
  std::size_t source_gate_count{};
  std::size_t max_fused_gates{kDefaultMaxFusedGatesPerEpoch};
  std::string source_circuit_digest;
  std::vector<GateEpoch> epochs;
  // Domain-separated digest binding the source circuit, fusion bound, and
  // complete ordered epoch sequence.
  std::string digest;

  friend bool operator==(const GateEpochPlan&,
                         const GateEpochPlan&) = default;
};

// Build maximal same-class epochs without commuting or otherwise reordering
// gates. Diagonal and monomial epochs stop at max_fused_gates; mixing and
// generic-fallback gates always establish singleton materialization
// boundaries. Invalid circuits and a zero bound are rejected before a plan is
// returned.
[[nodiscard]] GateEpochPlan BuildGateEpochPlan(
    const Circuit& circuit, GateEpochBuilderOptions options = {});

// Validate a serialized or otherwise externally supplied plan against its
// source circuit. This checks complete contiguous coverage, canonical maximal
// boundaries, the configured bound, every ordered gate digest, and both
// digest layers. Malformed ranges are rejected before subtraction, preventing
// size_t wraparound.
void ValidateGateEpochPlan(const Circuit& circuit,
                           const GateEpochPlan& plan);

}  // namespace sparseq
