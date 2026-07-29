#pragma once

#include <complex>
#include <cstdint>
#include <map>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq::orbitscale {

// A logical block contains a dense, canonical little-endian amplitude tile.
// Only exactly nonzero blocks may appear in a committed map.
using LogicalBlockPayload = std::vector<std::complex<double>>;
using LogicalBlockMap = std::map<std::uint64_t, LogicalBlockPayload>;

struct ExactOrbitExecutorConfig {
  std::uint32_t num_qubits{};
  std::uint32_t block_bits{};
  Precision precision{Precision::kFp64};

  // Test-only corruption of the first nonzero classifier result. The
  // independent complete payload witness must veto the proposal.
  bool inject_false_zero_proposal{false};
};

struct ExactOrbitExecutionCounters {
  // Block-orbit cardinality is 2^external_target_count. Amplitude-orbit
  // cardinality is 2^gate.targets.size(). Keeping both avoids treating an
  // internal target as a distinct logical block.
  std::uint64_t active_block_orbits{};
  std::uint64_t block_orbit_members_per_orbit{};
  std::uint64_t complete_block_members_considered{};
  std::uint64_t present_input_blocks{};
  std::uint64_t present_input_members_loaded{};

  std::uint64_t eligible_amplitude_orbits{};
  std::uint64_t executed_nonzero_amplitude_orbits{};
  std::uint64_t skipped_all_zero_amplitude_orbits{};

  std::uint64_t candidate_output_blocks{};
  std::uint64_t published_output_blocks{};
  std::uint64_t structural_zero_proposals{};
  std::uint64_t injected_false_zero_proposals{};
  std::uint64_t false_zero_vetoes{};
  std::uint64_t false_zero_violations{};
};

struct ExactOrbitExecutionResult {
  LogicalBlockMap output_blocks;
  std::vector<std::uint64_t> output_support;
  ExactOrbitExecutionCounters counters;
};

// Executes a validated one- or two-target gate from an immutable complete
// support/payload snapshot. The input map is never mutated. Missing members of
// an active block orbit are supplied as certified exact zero; block omission
// in the result occurs only after an independent component-wise payload scan.
[[nodiscard]] ExactOrbitExecutionResult ExecuteCompleteActiveOrbits(
    const LogicalBlockMap& committed_blocks, const Gate& gate,
    const ExactOrbitExecutorConfig& config);

}  // namespace sparseq::orbitscale
