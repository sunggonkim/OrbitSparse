#include "sparseq/block_geometry_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  if (exponent >= 63U) {
    throw std::invalid_argument(
        "block-geometry exponent must be less than 63");
  }
  return std::uint64_t{1U} << exponent;
}

[[nodiscard]] SaturatingByteEstimate SaturatingMultiply(
    std::uint64_t left, std::uint64_t right) noexcept {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    return {std::numeric_limits<std::uint64_t>::max(), false};
  }
  return {left * right, true};
}

[[nodiscard]] SaturatingByteEstimate SaturatingMultiply(
    SaturatingByteEstimate input, std::uint64_t multiplier) noexcept {
  if (!input.exact) {
    return {std::numeric_limits<std::uint64_t>::max(), false};
  }
  return SaturatingMultiply(input.value, multiplier);
}

[[nodiscard]] SaturatingByteEstimate SaturatingAdd(
    SaturatingByteEstimate left,
    SaturatingByteEstimate right) noexcept {
  if (!left.exact || !right.exact ||
      right.value >
          std::numeric_limits<std::uint64_t>::max() - left.value) {
    return {std::numeric_limits<std::uint64_t>::max(), false};
  }
  return {left.value + right.value, true};
}

[[nodiscard]] PrecisionGeometryMemoryEstimate EstimateMemory(
    Precision precision, std::uint64_t payload_bytes_per_amplitude,
    std::uint64_t allocated_payload_amplitudes_upper,
    std::uint64_t logical_blocks, std::uint64_t active_blocks_upper,
    const BlockGeometryCalibration& calibration) noexcept {
  const SaturatingByteEstimate payload = SaturatingMultiply(
      allocated_payload_amplitudes_upper,
      payload_bytes_per_amplitude);
  const SaturatingByteEstimate directory = SaturatingMultiply(
      logical_blocks, calibration.directory_bytes_per_logical_block);
  const SaturatingByteEstimate active_metadata = SaturatingMultiply(
      active_blocks_upper, calibration.metadata_bytes_per_active_block);
  const SaturatingByteEstimate metadata =
      SaturatingAdd(directory, active_metadata);
  const SaturatingByteEstimate persistent =
      SaturatingAdd(payload, metadata);

  SaturatingByteEstimate peak = SaturatingAdd(
      SaturatingMultiply(
          payload,
          static_cast<std::uint64_t>(
              calibration.peak_payload_copies)),
      SaturatingMultiply(
          metadata,
          static_cast<std::uint64_t>(
              calibration.peak_metadata_copies)));
  peak = SaturatingAdd(
      peak, {calibration.fixed_peak_bytes, true});

  return {
      precision,
      payload,
      metadata,
      persistent,
      peak,
  };
}

class NonnegativeTimeAccumulator {
 public:
  void Add(double coefficient, long double first = 1.0L,
           long double second = 1.0L) noexcept {
    if (!available_) {
      return;
    }
    const long double term =
        static_cast<long double>(coefficient) * first * second;
    if (!std::isfinite(term) || term < 0.0L ||
        term > std::numeric_limits<long double>::max() - value_) {
      available_ = false;
      value_ = 0.0L;
      return;
    }
    value_ += term;
  }

  [[nodiscard]] bool available() const noexcept {
    return available_ && std::isfinite(value_) &&
           value_ <=
               static_cast<long double>(
                   std::numeric_limits<double>::max());
  }

  [[nodiscard]] long double value() const noexcept {
    return value_;
  }

 private:
  long double value_{};
  bool available_{true};
};

[[nodiscard]] CalibratedGeometryTimeEstimate EstimateTime(
    const BlockGeometryCandidate& candidate,
    const BlockGeometryCalibration& calibration) noexcept {
  const LayoutCostBreakdown& counts =
      candidate.wire_layout.planned_cost;
  if (counts.external_target_gates <
          candidate.metadata_only_gate_count ||
      counts.total_gates <
          candidate.metadata_only_gate_count) {
    return {};
  }

  const std::uint64_t payload_gate_count =
      counts.total_gates - candidate.metadata_only_gate_count;
  const long double gate_count =
      static_cast<long double>(counts.total_gates);
  const long double layout_evaluations = static_cast<long double>(
      candidate.wire_layout.evaluated_layouts);
  const long double payload_amplitudes = static_cast<long double>(
      candidate.allocated_payload_amplitudes_upper);
  const long double active_blocks =
      static_cast<long double>(candidate.active_blocks_upper);
  const long double logical_blocks =
      static_cast<long double>(candidate.logical_blocks);

  NonnegativeTimeAccumulator preprocessing;
  preprocessing.Add(calibration.preprocess_fixed_ns);
  preprocessing.Add(calibration.preprocess_ns_per_gate, gate_count);
  preprocessing.Add(
      calibration.preprocess_ns_per_layout_evaluation,
      layout_evaluations);
  preprocessing.Add(
      calibration.prepare_ns_per_payload_amplitude,
      payload_amplitudes);
  preprocessing.Add(
      calibration.geometry_setup_ns_per_logical_block,
      logical_blocks);
  preprocessing.Add(
      calibration.geometry_setup_ns_per_active_block,
      active_blocks);

  NonnegativeTimeAccumulator execution;
  execution.Add(
      calibration.metadata_only_gate_ns,
      static_cast<long double>(
          candidate.metadata_only_gate_count));
  execution.Add(
      calibration.payload_gate_launch_ns,
      static_cast<long double>(payload_gate_count));
  execution.Add(
      calibration.internal_gate_ns_per_payload_amplitude,
      static_cast<long double>(
          candidate.internal_target_gate_count),
      payload_amplitudes);
  execution.Add(
      calibration.mixed_gate_ns_per_payload_amplitude,
      static_cast<long double>(
          candidate.mixed_target_gate_count),
      payload_amplitudes);
  execution.Add(
      calibration.external_gate_ns_per_active_block,
      static_cast<long double>(
          candidate.external_payload_gate_count),
      active_blocks);
  execution.Add(
      calibration.cross_boundary_gate_ns,
      static_cast<long double>(
          counts.cross_boundary_operand_gates));
  execution.Add(
      calibration.directory_entry_ns_per_payload_gate,
      static_cast<long double>(payload_gate_count),
      logical_blocks);
  execution.Add(
      calibration.active_block_ns_per_gate,
      gate_count, active_blocks);

  NonnegativeTimeAccumulator restore;
  restore.Add(calibration.restore_fixed_ns);
  restore.Add(
      calibration.restore_ns_per_payload_amplitude,
      payload_amplitudes);

  if (!preprocessing.available() || !execution.available() ||
      !restore.available()) {
    return {};
  }

  const long double net =
      preprocessing.value() + execution.value() + restore.value();
  if (!std::isfinite(net) ||
      net >
          static_cast<long double>(
              std::numeric_limits<double>::max())) {
    return {};
  }

  return {
      true,
      static_cast<double>(preprocessing.value()),
      static_cast<double>(execution.value()),
      static_cast<double>(restore.value()),
      static_cast<double>(net),
  };
}

[[nodiscard]] const PrecisionGeometryMemoryEstimate&
SelectedPrecisionMemory(const BlockGeometryCandidate& candidate,
                        Precision precision) {
  switch (precision) {
    case Precision::kFp32:
      return candidate.fp32_memory;
    case Precision::kFp64:
      return candidate.fp64_memory;
  }
  throw std::invalid_argument(
      "block-geometry selection precision is invalid");
}

[[nodiscard]] std::vector<std::uint32_t> NormalizeCandidates(
    std::uint32_t num_qubits,
    std::vector<std::uint32_t> requested) {
  if (requested.empty()) {
    requested.reserve(
        static_cast<std::size_t>(num_qubits) + 1U);
    for (std::uint32_t block_bits = 0U;
         block_bits <= num_qubits; ++block_bits) {
      requested.push_back(block_bits);
    }
    return requested;
  }

  for (const std::uint32_t block_bits : requested) {
    if (block_bits > num_qubits) {
      throw std::invalid_argument(
          "candidate block_bits exceeds circuit qubits");
    }
  }
  std::sort(requested.begin(), requested.end());
  requested.erase(
      std::unique(requested.begin(), requested.end()),
      requested.end());
  if (requested.front() != 0U ||
      requested.back() != num_qubits) {
    throw std::invalid_argument(
        "candidate block_bits must include both 0 and q");
  }
  return requested;
}

[[nodiscard]] bool PeakMemoryLess(
    const SaturatingByteEstimate& left,
    const SaturatingByteEstimate& right) noexcept {
  if (left.exact != right.exact) {
    return left.exact;
  }
  return left.value < right.value;
}

[[nodiscard]] bool CandidateIsBetter(
    const BlockGeometryCandidate& candidate,
    const BlockGeometryCandidate& incumbent,
    Precision selection_precision) {
  if (candidate.predicted_time.net_ns !=
      incumbent.predicted_time.net_ns) {
    return candidate.predicted_time.net_ns <
           incumbent.predicted_time.net_ns;
  }

  const SaturatingByteEstimate& candidate_peak =
      SelectedPrecisionMemory(candidate, selection_precision)
          .peak_bytes_upper;
  const SaturatingByteEstimate& incumbent_peak =
      SelectedPrecisionMemory(incumbent, selection_precision)
          .peak_bytes_upper;
  if (candidate_peak != incumbent_peak) {
    return PeakMemoryLess(candidate_peak, incumbent_peak);
  }
  return candidate.block_bits < incumbent.block_bits;
}

[[nodiscard]] std::uint64_t CheckedGateCounterIncrement(
    std::uint64_t value) {
  if (value == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error(
        "support-envelope gate counter overflow");
  }
  return value + 1U;
}

}  // namespace

const BlockGeometryCandidate* BlockGeometryPlan::selected() const noexcept {
  if (!selected_candidate_index.has_value() ||
      *selected_candidate_index >= candidates.size()) {
    return nullptr;
  }
  return &candidates[*selected_candidate_index];
}

const char* ToString(SupportEnvelopeRule rule) noexcept {
  switch (rule) {
    case SupportEnvelopeRule::kSignedMonomialPreserve:
      return "signed_monomial_preserve";
    case SupportEnvelopeRule::kGeneralMonomialPreserve:
      return "general_monomial_preserve";
    case SupportEnvelopeRule::kDiagonalPreserve:
      return "diagonal_preserve";
    case SupportEnvelopeRule::kUnsupportedMixingWiden:
      return "unsupported_mixing_widen";
  }
  return "unknown";
}

bool IsValidBlockGeometryCalibration(
    const BlockGeometryCalibration& calibration) noexcept {
  if (calibration.schema_version !=
          BlockGeometryCalibration::kSchemaVersion ||
      calibration.calibration_id.empty() ||
      calibration.calibration_id.find('\0') != std::string::npos ||
      calibration.fp32_payload_bytes_per_amplitude == 0U ||
      calibration.fp64_payload_bytes_per_amplitude == 0U ||
      calibration.directory_bytes_per_logical_block == 0U ||
      calibration.metadata_bytes_per_active_block == 0U ||
      calibration.peak_payload_copies == 0U ||
      calibration.peak_metadata_copies == 0U) {
    return false;
  }

  const std::array<double, 16U> time_values{
      calibration.preprocess_fixed_ns,
      calibration.preprocess_ns_per_gate,
      calibration.preprocess_ns_per_layout_evaluation,
      calibration.prepare_ns_per_payload_amplitude,
      calibration.geometry_setup_ns_per_logical_block,
      calibration.geometry_setup_ns_per_active_block,
      calibration.metadata_only_gate_ns,
      calibration.payload_gate_launch_ns,
      calibration.internal_gate_ns_per_payload_amplitude,
      calibration.mixed_gate_ns_per_payload_amplitude,
      calibration.external_gate_ns_per_active_block,
      calibration.cross_boundary_gate_ns,
      calibration.directory_entry_ns_per_payload_gate,
      calibration.active_block_ns_per_gate,
      calibration.restore_fixed_ns,
      calibration.restore_ns_per_payload_amplitude,
  };
  return std::all_of(
      time_values.begin(), time_values.end(),
      [](double value) {
        return std::isfinite(value) && value >= 0.0;
      });
}

StaticSupportEnvelope PropagateStaticSupportUpperEnvelope(
    const Circuit& circuit) {
  circuit.Validate();
  StaticSupportEnvelope report;
  report.state_dimension = PowerOfTwo(circuit.num_qubits);
  report.steps.reserve(circuit.gates.size());

  std::uint64_t support = 1U;
  for (std::size_t gate_index = 0U;
       gate_index < circuit.gates.size(); ++gate_index) {
    const Gate& gate = circuit.gates[gate_index];
    const std::string_view algebra = GateAlgebraClass(gate);

    SupportEnvelopeRule rule =
        SupportEnvelopeRule::kUnsupportedMixingWiden;
    std::uint32_t factor = 1U;
    bool capped = false;
    std::uint64_t next_support = support;

    if (algebra == std::string_view{"signed_monomial"}) {
      rule = SupportEnvelopeRule::kSignedMonomialPreserve;
      report.support_preserving_gates =
          CheckedGateCounterIncrement(
              report.support_preserving_gates);
    } else if (algebra ==
               std::string_view{"general_monomial"}) {
      rule = SupportEnvelopeRule::kGeneralMonomialPreserve;
      report.support_preserving_gates =
          CheckedGateCounterIncrement(
              report.support_preserving_gates);
    } else if (algebra ==
               std::string_view{"general_diagonal"}) {
      rule = SupportEnvelopeRule::kDiagonalPreserve;
      report.support_preserving_gates =
          CheckedGateCounterIncrement(
              report.support_preserving_gates);
    } else {
      factor =
          std::uint32_t{1U}
          << static_cast<std::uint32_t>(gate.targets.size());
      if (support >= report.state_dimension / factor) {
        next_support = report.state_dimension;
        capped = true;
      } else {
        next_support = support * factor;
      }
      report.widening_gates =
          CheckedGateCounterIncrement(report.widening_gates);
    }

    report.steps.push_back({
        gate_index,
        rule,
        support,
        next_support,
        factor,
        capped,
    });
    support = next_support;
    report.maximum_support_upper =
        std::max(report.maximum_support_upper, support);
  }
  report.final_support_upper = support;
  return report;
}

BlockGeometryPlan PlanBlockGeometry(
    const Circuit& circuit,
    const std::optional<BlockGeometryCalibration>& calibration,
    BlockGeometryPlannerOptions options) {
  circuit.Validate();
  if (!calibration.has_value()) {
    throw std::invalid_argument(
        "block-geometry calibration is required");
  }
  if (!IsValidBlockGeometryCalibration(*calibration)) {
    throw std::invalid_argument(
        "block-geometry calibration is invalid");
  }

  switch (options.selection_precision) {
    case Precision::kFp32:
    case Precision::kFp64:
      break;
    default:
      throw std::invalid_argument(
          "block-geometry selection precision is invalid");
  }

  BlockGeometryPlan result;
  result.calibration_id = calibration->calibration_id;
  result.selection_precision = options.selection_precision;
  result.peak_memory_cap_bytes =
      options.peak_memory_cap_bytes;
  result.support_envelope =
      PropagateStaticSupportUpperEnvelope(circuit);

  std::vector<std::uint32_t> candidate_bits =
      NormalizeCandidates(
          circuit.num_qubits,
          std::move(options.candidate_block_bits));
  result.candidates.reserve(candidate_bits.size());

  for (const std::uint32_t block_bits : candidate_bits) {
    BlockGeometryCandidate candidate;
    candidate.block_bits = block_bits;
    candidate.wire_layout = PlanWireLayout(
        circuit, block_bits, options.layout_options);
    if (candidate.wire_layout.planned_cost.weighted_cost_units >
        candidate.wire_layout.original_cost.weighted_cost_units) {
      throw std::logic_error(
          "wire-layout planner returned a cost regression");
    }
    candidate.block_size_amplitudes =
        PowerOfTwo(block_bits);
    candidate.logical_blocks =
        PowerOfTwo(circuit.num_qubits - block_bits);
    candidate.active_blocks_upper = std::min(
        result.support_envelope.maximum_support_upper,
        candidate.logical_blocks);

    const SaturatingByteEstimate allocated_amplitudes =
        SaturatingMultiply(candidate.active_blocks_upper,
                           candidate.block_size_amplitudes);
    if (!allocated_amplitudes.exact) {
      throw std::logic_error(
          "payload amplitude geometry exceeded 2^q");
    }
    candidate.allocated_payload_amplitudes_upper =
        allocated_amplitudes.value;

    const LayoutCostBreakdown& counts =
        candidate.wire_layout.planned_cost;
    candidate.metadata_only_gate_count =
        counts.metadata_only_eligible_gates;
    candidate.mixed_target_gate_count =
        counts.mixed_target_gates;
    candidate.internal_target_gate_count =
        counts.internal_target_gates;
    if (counts.external_target_gates <
        counts.metadata_only_eligible_gates) {
      throw std::logic_error(
          "wire-layout metadata-only count is inconsistent");
    }
    candidate.external_payload_gate_count =
        counts.external_target_gates -
        counts.metadata_only_eligible_gates;

    candidate.fp32_memory = EstimateMemory(
        Precision::kFp32,
        calibration->fp32_payload_bytes_per_amplitude,
        candidate.allocated_payload_amplitudes_upper,
        candidate.logical_blocks,
        candidate.active_blocks_upper, *calibration);
    candidate.fp64_memory = EstimateMemory(
        Precision::kFp64,
        calibration->fp64_payload_bytes_per_amplitude,
        candidate.allocated_payload_amplitudes_upper,
        candidate.logical_blocks,
        candidate.active_blocks_upper, *calibration);
    candidate.predicted_time =
        EstimateTime(candidate, *calibration);

    const SaturatingByteEstimate& selected_peak =
        SelectedPrecisionMemory(
            candidate, options.selection_precision)
            .peak_bytes_upper;
    candidate.feasible_under_memory_cap =
        candidate.predicted_time.available &&
        (!options.peak_memory_cap_bytes.has_value() ||
         (selected_peak.exact &&
          selected_peak.value <=
              *options.peak_memory_cap_bytes));

    result.candidates.push_back(std::move(candidate));
  }

  for (std::size_t index = 0U;
       index < result.candidates.size(); ++index) {
    const BlockGeometryCandidate& candidate =
        result.candidates[index];
    if (!candidate.feasible_under_memory_cap) {
      continue;
    }
    if (!result.selected_candidate_index.has_value() ||
        CandidateIsBetter(
            candidate,
            result.candidates[
                *result.selected_candidate_index],
            options.selection_precision)) {
      result.selected_candidate_index = index;
    }
  }

  if (result.selected_candidate_index.has_value()) {
    result.status = BlockGeometryPlanStatus::kSelected;
  }
  return result;
}

}  // namespace sparseq
