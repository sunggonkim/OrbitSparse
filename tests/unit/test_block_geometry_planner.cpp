#include "sparseq/block_geometry_planner.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::BlockGeometryCalibration;
using sparseq::BlockGeometryCandidate;
using sparseq::BlockGeometryPlan;
using sparseq::BlockGeometryPlannerOptions;
using sparseq::Circuit;
using sparseq::Control;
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
  return MakeGate(
      "x", {target},
      {
          {0.0, 0.0}, {1.0, 0.0},
          {1.0, 0.0}, {0.0, 0.0},
      },
      std::move(controls));
}

Gate H(std::uint32_t target) {
  const double scale = 1.0 / std::sqrt(2.0);
  return MakeGate(
      "h", {target},
      {
          {scale, 0.0}, {scale, 0.0},
          {scale, 0.0}, {-scale, 0.0},
      });
}

Gate Phase(std::uint32_t target, double radians) {
  return MakeGate(
      "phase", {target},
      {
          {1.0, 0.0}, {0.0, 0.0},
          {0.0, 0.0}, std::polar(1.0, radians),
      });
}

Gate Rbs(std::uint32_t first, std::uint32_t second,
         double radians) {
  const double cosine = std::cos(radians);
  const double sine = std::sin(radians);
  return MakeGate(
      "rbs", {first, second},
      {
          {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
          {0.0, 0.0}, {cosine, 0.0}, {-sine, 0.0}, {0.0, 0.0},
          {0.0, 0.0}, {sine, 0.0}, {cosine, 0.0}, {0.0, 0.0},
          {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
      });
}

BlockGeometryCalibration SyntheticCalibration() {
  BlockGeometryCalibration calibration;
  calibration.calibration_id = "synthetic-test-v1";
  calibration.fp32_payload_bytes_per_amplitude = 8U;
  calibration.fp64_payload_bytes_per_amplitude = 16U;
  calibration.directory_bytes_per_logical_block = 8U;
  calibration.metadata_bytes_per_active_block = 12U;
  calibration.peak_payload_copies = 1U;
  calibration.peak_metadata_copies = 1U;
  return calibration;
}

Circuit AffineReversibleCircuit(std::uint32_t num_qubits) {
  Circuit circuit{num_qubits, 19U, {}};
  for (std::uint32_t qubit = 0U;
       qubit < num_qubits; ++qubit) {
    circuit.gates.push_back(X(qubit));
  }
  for (std::uint32_t target = 1U;
       target < num_qubits; ++target) {
    circuit.gates.push_back(
        X(target, {{target - 1U, true}}));
  }
  circuit.Validate();
  return circuit;
}

Circuit GhzCircuit(std::uint32_t num_qubits) {
  Circuit circuit{num_qubits, 23U, {}};
  circuit.gates.push_back(H(0U));
  for (std::uint32_t target = 1U;
       target < num_qubits; ++target) {
    circuit.gates.push_back(
        X(target, {{target - 1U, true}}));
  }
  circuit.Validate();
  return circuit;
}

const BlockGeometryCandidate& FindCandidate(
    const BlockGeometryPlan& plan, std::uint32_t block_bits) {
  const auto found = std::find_if(
      plan.candidates.begin(), plan.candidates.end(),
      [block_bits](const BlockGeometryCandidate& candidate) {
        return candidate.block_bits == block_bits;
      });
  if (found == plan.candidates.end()) {
    throw std::logic_error("test candidate was not planned");
  }
  return *found;
}

bool IsBijection(std::span<const std::uint32_t> mapping) {
  std::vector<std::uint32_t> sorted(
      mapping.begin(), mapping.end());
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t index = 0U; index < sorted.size(); ++index) {
    if (sorted[index] !=
        static_cast<std::uint32_t>(index)) {
      return false;
    }
  }
  return true;
}

void TestSupportEnvelope() {
  const Circuit reversible = AffineReversibleCircuit(5U);
  const auto reversible_support =
      sparseq::PropagateStaticSupportUpperEnvelope(reversible);
  Check(reversible_support.final_support_upper == 1U &&
            reversible_support.widening_gates == 0U &&
            reversible_support.support_preserving_gates ==
                reversible.gates.size(),
        "affine reversible gates preserve the |0> support envelope");

  Circuit hadamard{5U, 0U, {H(3U), Phase(3U, 0.37)}};
  const auto hadamard_support =
      sparseq::PropagateStaticSupportUpperEnvelope(hadamard);
  Check(hadamard_support.final_support_upper == 2U &&
            hadamard_support.steps[0U].widening_factor == 2U &&
            hadamard_support.steps[1U].output_support_upper == 2U,
        "H widens by two and a general diagonal preserves support");

  const auto ghz_support =
      sparseq::PropagateStaticSupportUpperEnvelope(GhzCircuit(7U));
  Check(ghz_support.final_support_upper == 2U &&
            ghz_support.widening_gates == 1U,
        "GHZ remains under a two-amplitude static envelope");

  Circuit rbs{2U, 0U, {Rbs(0U, 1U, 0.31)}};
  const auto rbs_support =
      sparseq::PropagateStaticSupportUpperEnvelope(rbs);
  Check(rbs_support.final_support_upper == 4U &&
            rbs_support.steps[0U].widening_factor == 4U &&
            rbs_support.steps[0U].capped_at_state_dimension,
        "unsupported two-target RBS mixing widens by four and caps at 2^q");
  Check(rbs_support.authority ==
            sparseq::EstimatorAuthority::kCostOnly,
        "support envelopes carry cost-only authority");
}

void TestAllGeometriesAndBZeroSelection() {
  const Circuit circuit = AffineReversibleCircuit(4U);
  BlockGeometryCalibration calibration =
      SyntheticCalibration();
  calibration.metadata_only_gate_ns = 1.0;
  calibration.payload_gate_launch_ns = 100.0;
  calibration.internal_gate_ns_per_payload_amplitude = 100.0;
  calibration.mixed_gate_ns_per_payload_amplitude = 100.0;
  calibration.external_gate_ns_per_active_block = 100.0;

  const BlockGeometryPlan plan =
      sparseq::PlanBlockGeometry(circuit, calibration);
  Check(plan.status ==
            sparseq::BlockGeometryPlanStatus::kSelected &&
            plan.selected() != nullptr &&
            plan.selected()->block_bits == 0U,
        "b=0 wins for a fully affine reversible circuit under calibration");
  Check(plan.candidates.size() == 5U &&
            plan.candidates.front().block_bits == 0U &&
            plan.candidates.back().block_bits == 4U,
        "default geometry audit evaluates every b in [0,q]");

  const BlockGeometryCandidate& zero = FindCandidate(plan, 0U);
  Check(zero.block_size_amplitudes == 1U &&
            zero.logical_blocks == 16U &&
            zero.active_blocks_upper == 1U &&
            zero.metadata_only_gate_count == circuit.gates.size(),
        "b=0 geometry and metadata-only counts are explicit");
  Check(zero.prediction_authority ==
            sparseq::EstimatorAuthority::kCostOnly,
        "calibrated geometry time has cost-only authority");
}

void TestDenseMixingAvoidsBZero() {
  Circuit dense{4U, 41U, {}};
  for (std::uint32_t qubit = 0U; qubit < 4U; ++qubit) {
    dense.gates.push_back(H(qubit));
  }
  dense.Validate();

  BlockGeometryCalibration calibration =
      SyntheticCalibration();
  calibration.payload_gate_launch_ns = 1.0;
  calibration.internal_gate_ns_per_payload_amplitude = 0.01;
  calibration.mixed_gate_ns_per_payload_amplitude = 10.0;
  calibration.external_gate_ns_per_active_block = 100.0;

  const BlockGeometryPlan plan =
      sparseq::PlanBlockGeometry(dense, calibration);
  Check(plan.selected() != nullptr &&
            plan.selected()->block_bits == 4U,
        "dense generic mixing rejects b=0 when external work is calibrated");
  const BlockGeometryCandidate& zero = FindCandidate(plan, 0U);
  Check(zero.active_blocks_upper == 16U &&
            zero.external_payload_gate_count == 4U,
        "dense b=0 cost exposes all active singleton blocks");
}

void TestMemoryCapAndNoFeasibleStatus() {
  const Circuit circuit = AffineReversibleCircuit(4U);
  BlockGeometryCalibration calibration =
      SyntheticCalibration();
  calibration.metadata_only_gate_ns = 1.0;
  calibration.payload_gate_launch_ns = 100.0;
  calibration.internal_gate_ns_per_payload_amplitude = 100.0;
  calibration.external_gate_ns_per_active_block = 100.0;

  BlockGeometryPlannerOptions capped;
  capped.peak_memory_cap_bytes = 80U;
  const BlockGeometryPlan constrained =
      sparseq::PlanBlockGeometry(circuit, calibration, capped);
  Check(constrained.selected() != nullptr &&
            constrained.selected()->block_bits == 2U &&
            constrained.selected()->fp32_memory.peak_bytes_upper.exact &&
            constrained.selected()->fp32_memory.peak_bytes_upper.value ==
                76U,
        "finite memory cap excludes faster b=0 and selects feasible b=2");

  capped.peak_memory_cap_bytes = 10U;
  const BlockGeometryPlan impossible =
      sparseq::PlanBlockGeometry(circuit, calibration, capped);
  Check(impossible.status ==
            sparseq::BlockGeometryPlanStatus::kNoFeasibleCandidate &&
            impossible.selected() == nullptr,
        "planner fails closed when no geometry satisfies the memory cap");
}

void TestDeterministicTieBreakAndCostBreakdown() {
  const Circuit empty{3U, 0U, {}};
  BlockGeometryCalibration calibration =
      SyntheticCalibration();
  calibration.preprocess_fixed_ns = 5.0;
  calibration.restore_fixed_ns = 7.0;

  const BlockGeometryPlan first =
      sparseq::PlanBlockGeometry(empty, calibration);
  const BlockGeometryPlan second =
      sparseq::PlanBlockGeometry(empty, calibration);
  bool candidates_equal =
      first.candidates.size() == second.candidates.size();
  for (std::size_t index = 0U;
       candidates_equal && index < first.candidates.size(); ++index) {
    const BlockGeometryCandidate& left = first.candidates[index];
    const BlockGeometryCandidate& right = second.candidates[index];
    candidates_equal =
        left.block_bits == right.block_bits &&
        left.wire_layout.logical_to_physical ==
            right.wire_layout.logical_to_physical &&
        left.wire_layout.planned_cost ==
            right.wire_layout.planned_cost &&
        left.predicted_time == right.predicted_time &&
        left.fp32_memory == right.fp32_memory;
  }
  Check(candidates_equal &&
            first.selected_candidate_index ==
                second.selected_candidate_index,
        "geometry planning and calibrated estimates are deterministic");
  Check(first.selected() != nullptr &&
            first.selected()->block_bits == 1U,
        "time ties resolve by lower peak bytes and then lower b");
  Check(first.selected()->predicted_time.preprocessing_ns == 5.0 &&
            first.selected()->predicted_time.restore_ns == 7.0 &&
            first.selected()->predicted_time.net_ns == 12.0,
        "preprocessing and restore terms are included in net time");
}

void TestQ62SaturationIsExplicit() {
  const Circuit empty{62U, 0U, {}};
  const BlockGeometryCalibration calibration =
      SyntheticCalibration();
  BlockGeometryPlannerOptions endpoints;
  endpoints.candidate_block_bits = {0U, 62U};
  const BlockGeometryPlan plan =
      sparseq::PlanBlockGeometry(empty, calibration, endpoints);

  const BlockGeometryCandidate& zero = FindCandidate(plan, 0U);
  const BlockGeometryCandidate& dense = FindCandidate(plan, 62U);
  Check(zero.logical_blocks == (std::uint64_t{1U} << 62U) &&
            !zero.fp32_memory.metadata_bytes_upper.exact &&
            zero.fp32_memory.metadata_bytes_upper.value ==
                std::numeric_limits<std::uint64_t>::max(),
        "q62 b=0 metadata overflow saturates and reports unavailable");
  Check(dense.block_size_amplitudes ==
            (std::uint64_t{1U} << 62U) &&
            !dense.fp64_memory.payload_bytes_upper.exact &&
            !dense.fp64_memory.peak_bytes_upper.exact,
        "q62 b=q fp64 payload and peak overflow are explicit");
}

void TestWireLayoutsNeverRegressIdentity() {
  Circuit circuit{4U, 73U, {}};
  for (std::size_t repeat = 0U; repeat < 6U; ++repeat) {
    circuit.gates.push_back(Rbs(0U, 2U, 0.19));
  }
  circuit.gates.push_back(X(1U));
  circuit.gates.push_back(X(3U));
  circuit.Validate();

  const BlockGeometryPlan plan = sparseq::PlanBlockGeometry(
      circuit, SyntheticCalibration());
  for (const BlockGeometryCandidate& candidate :
       plan.candidates) {
    Check(candidate.wire_layout.planned_cost.weighted_cost_units <=
              candidate.wire_layout.original_cost.weighted_cost_units,
          "each geometry wire plan is no worse than identity");
    Check(IsBijection(
              candidate.wire_layout.logical_to_physical),
          "each geometry composes a complete wire-layout bijection");
  }
  Check(FindCandidate(plan, 1U).mixed_target_gate_count <
            circuit.gates.size(),
        "candidate reports planned mixed-target count");
}

void TestCalibrationAndCandidateValidation() {
  const Circuit circuit = AffineReversibleCircuit(3U);
  CheckThrows<std::invalid_argument>(
      [&circuit] {
        static_cast<void>(sparseq::PlanBlockGeometry(
            circuit, std::nullopt));
      },
      "absent calibration fails closed");

  BlockGeometryCalibration invalid =
      SyntheticCalibration();
  invalid.external_gate_ns_per_active_block =
      std::numeric_limits<double>::quiet_NaN();
  CheckThrows<std::invalid_argument>(
      [&circuit, &invalid] {
        static_cast<void>(
            sparseq::PlanBlockGeometry(circuit, invalid));
      },
      "non-finite calibration fails closed");

  BlockGeometryPlannerOptions missing_endpoint;
  missing_endpoint.candidate_block_bits = {0U, 1U};
  const BlockGeometryCalibration valid =
      SyntheticCalibration();
  CheckThrows<std::invalid_argument>(
      [&circuit, &valid, &missing_endpoint] {
        static_cast<void>(sparseq::PlanBlockGeometry(
            circuit, valid, missing_endpoint));
      },
      "explicit candidate audit must include q");
}

}  // namespace

int main() {
  TestSupportEnvelope();
  TestAllGeometriesAndBZeroSelection();
  TestDenseMixingAvoidsBZero();
  TestMemoryCapAndNoFeasibleStatus();
  TestDeterministicTieBreakAndCostBreakdown();
  TestQ62SaturationIsExplicit();
  TestWireLayoutsNeverRegressIdentity();
  TestCalibrationAndCandidateValidation();
  if (failures != 0) {
    std::cerr << failures
              << " block geometry planner test(s) failed\n";
    return 1;
  }
  std::cout << "block geometry planner tests passed\n";
  return 0;
}
