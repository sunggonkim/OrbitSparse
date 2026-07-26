#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "sparseq/layout_planner.hpp"
#include "sparseq/types.hpp"

namespace sparseq {

// A byte count remains useful after uint64_t overflow: value saturates at
// UINT64_MAX while exact=false explicitly says that the numerical byte count
// is unavailable.  A saturated estimate never satisfies a finite memory cap.
struct SaturatingByteEstimate {
  std::uint64_t value{};
  bool exact{true};

  friend bool operator==(const SaturatingByteEstimate&,
                         const SaturatingByteEstimate&) = default;
};

enum class SupportEnvelopeRule : std::uint8_t {
  kSignedMonomialPreserve,
  kGeneralMonomialPreserve,
  kDiagonalPreserve,
  kUnsupportedMixingWiden,
};

struct SupportEnvelopeStep {
  std::size_t gate_index{};
  SupportEnvelopeRule rule{SupportEnvelopeRule::kUnsupportedMixingWiden};
  std::uint64_t input_support_upper{};
  std::uint64_t output_support_upper{};
  std::uint32_t widening_factor{1U};
  bool capped_at_state_dimension{false};

  friend bool operator==(const SupportEnvelopeStep&,
                         const SupportEnvelopeStep&) = default;
};

// This is a mathematically conservative cardinality envelope, propagated from
// |0...0>.  It is deliberately marked kCostOnly: it may size buffers and rank
// geometry candidates, but it never proves that an amplitude or block is zero.
struct StaticSupportEnvelope {
  std::uint64_t state_dimension{};
  std::uint64_t initial_support_upper{1U};
  std::uint64_t final_support_upper{1U};
  std::uint64_t maximum_support_upper{1U};
  std::uint64_t support_preserving_gates{};
  std::uint64_t widening_gates{};
  EstimatorAuthority authority{EstimatorAuthority::kCostOnly};
  std::vector<SupportEnvelopeStep> steps;

  friend bool operator==(const StaticSupportEnvelope&,
                         const StaticSupportEnvelope&) = default;
};

struct PrecisionGeometryMemoryEstimate {
  Precision precision{Precision::kFp32};
  SaturatingByteEstimate payload_bytes_upper;
  SaturatingByteEstimate metadata_bytes_upper;
  SaturatingByteEstimate persistent_bytes_upper;
  SaturatingByteEstimate peak_bytes_upper;

  friend bool operator==(const PrecisionGeometryMemoryEstimate&,
                         const PrecisionGeometryMemoryEstimate&) = default;
};

// All coefficients are supplied by a platform calibration artifact.  The
// planner contains no fallback timing constants and rejects missing, malformed,
// non-finite, or negative calibration values.  Storage fields make the memory
// model equally explicit instead of depending on host ABI sizeof results.
struct BlockGeometryCalibration {
  static constexpr std::uint32_t kSchemaVersion = 1U;

  std::uint32_t schema_version{kSchemaVersion};
  std::string calibration_id;

  std::uint64_t fp32_payload_bytes_per_amplitude{};
  std::uint64_t fp64_payload_bytes_per_amplitude{};
  std::uint64_t directory_bytes_per_logical_block{};
  std::uint64_t metadata_bytes_per_active_block{};
  std::uint32_t peak_payload_copies{};
  std::uint32_t peak_metadata_copies{};
  std::uint64_t fixed_peak_bytes{};

  double preprocess_fixed_ns{};
  double preprocess_ns_per_gate{};
  double preprocess_ns_per_layout_evaluation{};
  double prepare_ns_per_payload_amplitude{};
  double geometry_setup_ns_per_logical_block{};
  double geometry_setup_ns_per_active_block{};

  double metadata_only_gate_ns{};
  double payload_gate_launch_ns{};
  double internal_gate_ns_per_payload_amplitude{};
  double mixed_gate_ns_per_payload_amplitude{};
  double external_gate_ns_per_active_block{};
  double cross_boundary_gate_ns{};
  double directory_entry_ns_per_payload_gate{};
  double active_block_ns_per_gate{};

  double restore_fixed_ns{};
  double restore_ns_per_payload_amplitude{};
};

struct CalibratedGeometryTimeEstimate {
  // false means at least one modeled term exceeded the finite double range.
  // Numerical fields are zero in that case and the candidate is not selectable.
  bool available{false};
  double preprocessing_ns{};
  double execution_ns{};
  double restore_ns{};
  double net_ns{};

  friend bool operator==(const CalibratedGeometryTimeEstimate&,
                         const CalibratedGeometryTimeEstimate&) = default;
};

struct BlockGeometryPlannerOptions {
  Precision selection_precision{Precision::kFp32};
  std::optional<std::uint64_t> peak_memory_cap_bytes;
  LayoutPlannerOptions layout_options;

  // Empty means every b in [0,q].  A non-empty audit set must itself contain
  // both endpoints 0 and q; it is sorted and deduplicated before evaluation.
  std::vector<std::uint32_t> candidate_block_bits;
};

struct BlockGeometryCandidate {
  std::uint32_t block_bits{};
  WireLayoutPlan wire_layout;
  std::uint64_t block_size_amplitudes{};
  std::uint64_t logical_blocks{};
  std::uint64_t active_blocks_upper{};
  std::uint64_t allocated_payload_amplitudes_upper{};

  std::uint64_t metadata_only_gate_count{};
  std::uint64_t mixed_target_gate_count{};
  std::uint64_t internal_target_gate_count{};
  std::uint64_t external_payload_gate_count{};

  PrecisionGeometryMemoryEstimate fp32_memory;
  PrecisionGeometryMemoryEstimate fp64_memory;
  CalibratedGeometryTimeEstimate predicted_time;
  EstimatorAuthority prediction_authority{EstimatorAuthority::kCostOnly};
  bool feasible_under_memory_cap{false};
};

enum class BlockGeometryPlanStatus : std::uint8_t {
  kSelected,
  kNoFeasibleCandidate,
};

struct BlockGeometryPlan {
  std::string calibration_id;
  Precision selection_precision{Precision::kFp32};
  std::optional<std::uint64_t> peak_memory_cap_bytes;
  StaticSupportEnvelope support_envelope;
  std::vector<BlockGeometryCandidate> candidates;
  std::optional<std::size_t> selected_candidate_index;
  BlockGeometryPlanStatus status{
      BlockGeometryPlanStatus::kNoFeasibleCandidate};

  [[nodiscard]] const BlockGeometryCandidate* selected() const noexcept;
};

[[nodiscard]] const char* ToString(SupportEnvelopeRule rule) noexcept;

[[nodiscard]] bool IsValidBlockGeometryCalibration(
    const BlockGeometryCalibration& calibration) noexcept;

[[nodiscard]] StaticSupportEnvelope
PropagateStaticSupportUpperEnvelope(const Circuit& circuit);

// Throws invalid_argument before planning when calibration is absent or
// invalid.  A valid calibration can still yield kNoFeasibleCandidate when all
// predictions overflow or the caller's peak-memory cap excludes every b.
[[nodiscard]] BlockGeometryPlan PlanBlockGeometry(
    const Circuit& circuit,
    const std::optional<BlockGeometryCalibration>& calibration,
    BlockGeometryPlannerOptions options = {});

}  // namespace sparseq
