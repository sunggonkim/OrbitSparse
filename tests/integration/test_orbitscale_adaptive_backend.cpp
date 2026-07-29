#include "sparseq/orbitscale_adaptive_backend.hpp"

#include "sparseq/dense_backend.hpp"
#include "sparseq/workloads.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::BackendConfig;
using sparseq::Circuit;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;
using sparseq::orbitscale::OrbitScaleAdaptiveBackend;
using sparseq::orbitscale::OrbitScaleAdaptiveBackendConfig;
using sparseq::orbitscale::OrbitScaleControllerChoice;
using sparseq::orbitscale::OrbitScaleControllerReason;
using sparseq::orbitscale::OrbitScaleConversionFailure;
using sparseq::orbitscale::OrbitScaleLifecycleTrace;
using sparseq::orbitscale::OrbitScaleRepresentation;

constexpr std::uint32_t kQubits = 6U;
constexpr std::uint32_t kBlockBits = 2U;
constexpr std::uint64_t kAmplitudeCount = std::uint64_t{1} << kQubits;
constexpr std::uint64_t kLogicalBlocks =
    std::uint64_t{1} << (kQubits - kBlockBits);
constexpr std::uint32_t kPrimaryQubits = 18U;
constexpr std::uint32_t kPrimaryBlockBits = 8U;
constexpr std::uint64_t kPrimaryAmplitudeCount =
    std::uint64_t{1} << kPrimaryQubits;
constexpr std::uint64_t kPrimaryLogicalBlocks =
    std::uint64_t{1} << (kPrimaryQubits - kPrimaryBlockBits);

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
    Check(false, message + " (wrong exception: " + error.what() +
                     ")");
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

[[nodiscard]] double Tolerance(Precision precision) noexcept {
  return precision == Precision::kFp32 ? 4.0e-5 : 2.0e-12;
}

[[nodiscard]] double RelativeL2(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected) {
  Check(actual.size() == expected.size(),
        "state sizes differ in RelativeL2");
  double difference = 0.0;
  double reference = 0.0;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    difference += std::norm(actual[index] - expected[index]);
    reference += std::norm(expected[index]);
  }
  return reference == 0.0 ? std::sqrt(difference)
                          : std::sqrt(difference / reference);
}

[[nodiscard]] OrbitScaleAdaptiveBackendConfig Config(
    Precision precision) {
  OrbitScaleAdaptiveBackendConfig config;
  config.sparse.virtual_ranks = 4U;
  config.sparse.maximum_attempts = 3U;
  config.sparse.backend.precision = precision;
  config.sparse.backend.block_bits = kBlockBits;
  config.sparse.backend.max_export_amplitudes = kAmplitudeCount;
  config.sparse.backend.gate_trace_reserve = 128U;
  return config;
}

[[nodiscard]] BackendConfig DenseConfig(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = kBlockBits;
  config.max_export_amplitudes = kAmplitudeCount;
  config.gate_trace_reserve = 128U;
  return config;
}

void InitializePair(OrbitScaleAdaptiveBackend& adaptive,
                    DenseBackend& dense) {
  adaptive.Initialize(kQubits);
  dense.Initialize(kQubits);
}

void ApplyAndCompare(OrbitScaleAdaptiveBackend& adaptive,
                     DenseBackend& dense, const Gate& gate,
                     Precision precision,
                     const std::string& context) {
  dense.ApplyGate(gate);
  adaptive.ApplyGate(gate);
  const double relative_l2 =
      RelativeL2(adaptive.ExportState(), dense.ExportState());
  Check(relative_l2 <= Tolerance(precision),
        context + " relative L2 error " +
            std::to_string(relative_l2));
  Check(adaptive.stats().gates_applied ==
            dense.stats().gates_applied,
        context + " committed gate counts differ");
}

void ConfigureAlwaysSparse(
    OrbitScaleAdaptiveBackendConfig& config) {
  config.controller.sparse_fixed_cost = 1U;
  config.controller.sparse_active_block_cost = 1U;
  config.controller.sparse_live_orbit_cost = 1U;
  config.controller.sparse_complete_member_cost = 1U;
  config.controller.sparse_cross_owner_member_cost = 1U;
  config.controller.dense_fixed_cost = 1000000U;
  config.controller.dense_logical_block_cost = 1000000U;
  config.controller.conversion_fixed_cost = 1000000U;
  config.controller.conversion_sparse_block_cost = 1000000U;
  config.controller.conversion_dense_block_cost = 1000000U;
}

void ConfigureImmediateFallback(
    OrbitScaleAdaptiveBackendConfig& config) {
  config.controller.sparse_fixed_cost = 1000000U;
  config.controller.sparse_active_block_cost = 0U;
  config.controller.sparse_live_orbit_cost = 0U;
  config.controller.sparse_complete_member_cost = 0U;
  config.controller.sparse_cross_owner_member_cost = 0U;
  config.controller.dense_fixed_cost = 0U;
  config.controller.dense_logical_block_cost = 0U;
  config.controller.conversion_fixed_cost = 0U;
  config.controller.conversion_sparse_block_cost = 0U;
  config.controller.conversion_dense_block_cost = 0U;
  config.controller.minimum_densification_savings = 1U;
}

void CheckDecisionInput(const OrbitScaleLifecycleTrace& trace,
                        const std::string& context) {
  Check(trace.logical_blocks == kLogicalBlocks &&
            trace.support_density_numerator ==
                trace.active_blocks &&
            trace.support_density_denominator ==
                trace.logical_blocks &&
            trace.cross_owner_ratio_numerator ==
                trace.cross_owner_members &&
            trace.cross_owner_ratio_denominator ==
                (trace.active_blocks == 0U
                     ? 1U
                     : trace.active_blocks),
        context + " records exact density and cross-owner inputs");
  Check(trace.complete_orbit_members ==
            trace.live_orbits * trace.block_members_per_orbit,
        context + " records complete live-orbit geometry");
  Check(trace.controller_model_digest.starts_with(
            "fnv1a64-orbitscale-controller-model-v1:") &&
            trace.decision_digest.starts_with(
                "fnv1a64-orbitscale-controller-decision-v1:"),
        context + " records stable model and decision digests");
}

void TestSustainedSparseStaysSparse() {
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    OrbitScaleAdaptiveBackendConfig config = Config(precision);
    ConfigureAlwaysSparse(config);
    OrbitScaleAdaptiveBackend adaptive(config);
    DenseBackend dense(DenseConfig(precision));
    InitializePair(adaptive, dense);

    const Circuit circuit =
        sparseq::MakeAffineReversibleCircuit(
            kQubits, 24U, 0x51a7U);
    for (std::size_t index = 0U; index < circuit.gates.size();
         ++index) {
      ApplyAndCompare(
          adaptive, dense, circuit.gates[index], precision,
          "sustained sparse gate " + std::to_string(index));
      const OrbitScaleLifecycleTrace& trace =
          adaptive.lifecycle_traces().back();
      Check(trace.choice ==
                    OrbitScaleControllerChoice::kStaySparse &&
                trace.reason ==
                    OrbitScaleControllerReason::
                        kSparseCostNotHigher &&
                trace.active_blocks == 1U &&
                !trace.conversion_attempted,
            "basis-preserving workload remains certified sparse");
      CheckDecisionInput(trace, "sustained sparse trace");
    }
    Check(adaptive.representation() ==
              OrbitScaleRepresentation::kCertifiedSparse &&
              !adaptive.using_dense_backend() &&
              adaptive.successful_conversions() == 0U &&
              adaptive.stats().representation_conversions == 0U,
          "sustained sparse workload never allocates dense state");
  }
}

void RunCircuitToFallback(const Circuit& circuit, Precision precision,
                          const std::string& context) {
  OrbitScaleAdaptiveBackend adaptive(Config(precision));
  DenseBackend dense(DenseConfig(precision));
  InitializePair(adaptive, dense);
  bool observed_fallback = false;
  for (std::size_t index = 0U; index < circuit.gates.size();
       ++index) {
    ApplyAndCompare(adaptive, dense, circuit.gates[index], precision,
                    context + " gate " + std::to_string(index));
    const OrbitScaleLifecycleTrace& trace =
        adaptive.lifecycle_traces().back();
    CheckDecisionInput(trace, context + " decision");
    observed_fallback =
        observed_fallback || trace.conversion_succeeded;
  }
  Check(observed_fallback && adaptive.using_dense_backend() &&
            adaptive.successful_conversions() == 1U &&
            adaptive.stats().representation_conversions == 1U,
        context + " triggers exactly one successful fallback");
}

void TestQftAndHadamardRichFallback() {
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    RunCircuitToFallback(
        sparseq::MakeHadamardPrefixCircuit(kQubits, kQubits),
        precision, "Hadamard-rich");
    RunCircuitToFallback(
        sparseq::MakeQftCircuit(kQubits), precision, "QFT");
  }
}

void TestPrimaryGeometryDefaultControllerFallback() {
  Circuit circuit = sparseq::MakeHadamardPrefixCircuit(
      kPrimaryQubits, kPrimaryQubits);
  // Keep executing after full Hadamard coverage so the regression observes a
  // non-empty one-way dense suffix, including support cancellation.
  circuit.gates.push_back(sparseq::Hadamard(kPrimaryQubits - 1U));
  circuit.gates.push_back(sparseq::Rz(0U, 0.37));
  circuit.Validate();

  OrbitScaleAdaptiveBackendConfig adaptive_config;
  adaptive_config.sparse.virtual_ranks = 4U;
  adaptive_config.sparse.maximum_attempts = 3U;
  adaptive_config.sparse.backend.precision = Precision::kFp64;
  adaptive_config.sparse.backend.block_bits = kPrimaryBlockBits;
  adaptive_config.sparse.backend.max_export_amplitudes =
      kPrimaryAmplitudeCount;
  adaptive_config.sparse.backend.gate_trace_reserve =
      circuit.gates.size();

  BackendConfig dense_config;
  dense_config.precision = Precision::kFp64;
  dense_config.block_bits = kPrimaryBlockBits;
  dense_config.max_export_amplitudes = kPrimaryAmplitudeCount;
  dense_config.gate_trace_reserve = circuit.gates.size();

  OrbitScaleAdaptiveBackend adaptive(adaptive_config);
  DenseBackend dense(dense_config);
  adaptive.Initialize(kPrimaryQubits);
  dense.Initialize(kPrimaryQubits);

  std::size_t fallback_trace_index = circuit.gates.size();
  std::size_t successful_conversion_traces = 0U;
  for (std::size_t index = 0U; index < circuit.gates.size(); ++index) {
    ApplyAndCompare(
        adaptive, dense, circuit.gates[index], Precision::kFp64,
        "primary q18/b8 default-controller gate " +
            std::to_string(index));
    const OrbitScaleLifecycleTrace& trace =
        adaptive.lifecycle_traces().back();
    Check(trace.gate_index == index &&
              trace.logical_blocks == kPrimaryLogicalBlocks &&
              trace.support_density_numerator == trace.active_blocks &&
              trace.support_density_denominator ==
                  kPrimaryLogicalBlocks,
          "primary q18/b8 trace records the exact decision geometry");

    if (trace.conversion_succeeded) {
      ++successful_conversion_traces;
      Check(fallback_trace_index == circuit.gates.size() &&
                trace.choice == OrbitScaleControllerChoice::kDensify &&
                trace.reason ==
                    OrbitScaleControllerReason::kDensificationCostLower &&
                trace.representation_before ==
                    OrbitScaleRepresentation::kCertifiedSparse &&
                trace.representation_after ==
                    OrbitScaleRepresentation::kDense &&
                trace.fallback_gate && trace.conversion_attempted &&
                trace.conversion_failure ==
                    OrbitScaleConversionFailure::kNone &&
                trace.predicted_dense_total_cost <
                    trace.predicted_sparse_gate_cost,
            "primary q18/b8 default controller performs one justified "
            "fallback");
      fallback_trace_index = index;
      continue;
    }

    if (fallback_trace_index == circuit.gates.size()) {
      Check(trace.choice ==
                    OrbitScaleControllerChoice::kStaySparse &&
                trace.representation_before ==
                    OrbitScaleRepresentation::kCertifiedSparse &&
                trace.representation_after ==
                    OrbitScaleRepresentation::kCertifiedSparse &&
                !trace.conversion_attempted,
            "primary q18/b8 prefix remains sparse before its cost crossover");
    } else {
      Check(trace.choice == OrbitScaleControllerChoice::kStayDense &&
                trace.reason ==
                    OrbitScaleControllerReason::kOneWayDenseCommit &&
                trace.representation_before ==
                    OrbitScaleRepresentation::kDense &&
                trace.representation_after ==
                    OrbitScaleRepresentation::kDense &&
                !trace.fallback_gate && !trace.conversion_attempted,
            "primary q18/b8 post-fallback suffix remains one-way dense");
    }
  }

  Check(fallback_trace_index + 1U < circuit.gates.size() &&
            successful_conversion_traces == 1U &&
            adaptive.successful_conversions() == 1U &&
            adaptive.stats().representation_conversions == 1U &&
            adaptive.using_dense_backend() &&
            adaptive.lifecycle_traces().size() ==
                circuit.gates.size(),
        "primary q18/b8 full-qubit coverage has one conversion and a dense "
        "suffix");
}

void TestCrossOwnerAdversarialFallback() {
  OrbitScaleAdaptiveBackendConfig config = Config(Precision::kFp64);
  // Isolate cross-owner geometry as the reason this sparse state loses.
  config.controller.sparse_fixed_cost = 0U;
  config.controller.sparse_active_block_cost = 1U;
  config.controller.sparse_live_orbit_cost = 1U;
  config.controller.sparse_complete_member_cost = 1U;
  config.controller.sparse_cross_owner_member_cost = 1000U;
  config.controller.dense_fixed_cost = 1U;
  config.controller.dense_logical_block_cost = 1U;
  config.controller.conversion_fixed_cost = 1U;
  config.controller.conversion_sparse_block_cost = 1U;
  config.controller.conversion_dense_block_cost = 1U;

  OrbitScaleAdaptiveBackend adaptive(config);
  DenseBackend dense(DenseConfig(Precision::kFp64));
  InitializePair(adaptive, dense);
  std::vector<std::complex<double>> state(kAmplitudeCount);
  const double scale = 1.0 / std::sqrt(2.0);
  state[0U] = {scale, 0.0};  // Logical block 0, owner rank 0.
  state[4U] = {scale, 0.0};  // Logical block 1, owner rank 1.
  adaptive.ImportState(state);
  dense.ImportState(state);

  ApplyAndCompare(adaptive, dense, sparseq::Hadamard(2U),
                  Precision::kFp64, "cross-owner adversarial");
  const OrbitScaleLifecycleTrace& trace =
      adaptive.lifecycle_traces().back();
  Check(trace.active_blocks == 2U && trace.live_orbits == 1U &&
            trace.block_members_per_orbit == 2U &&
            trace.complete_orbit_members == 2U &&
            trace.cross_owner_members == 1U &&
            trace.cross_owner_ratio_numerator == 1U &&
            trace.cross_owner_ratio_denominator == 2U,
        "adversarial trace exposes the complete cross-owner orbit");
  Check(trace.choice == OrbitScaleControllerChoice::kDensify &&
            trace.reason ==
                OrbitScaleControllerReason::kDensificationCostLower &&
            trace.conversion_succeeded &&
            adaptive.using_dense_backend(),
        "cross-owner penalty causes deterministic fallback");
}

void TestOneWayLifecycleAndConversionAccounting() {
  OrbitScaleAdaptiveBackendConfig config = Config(Precision::kFp64);
  ConfigureImmediateFallback(config);
  OrbitScaleAdaptiveBackend adaptive(config);
  DenseBackend dense(DenseConfig(Precision::kFp64));
  InitializePair(adaptive, dense);

  ApplyAndCompare(adaptive, dense, sparseq::Hadamard(5U),
                  Precision::kFp64, "fallback gate");
  const OrbitScaleLifecycleTrace fallback =
      adaptive.lifecycle_traces().back();
  const std::uint64_t block_bytes =
      (std::uint64_t{1} << kBlockBits) * 16U;
  Check(fallback.fallback_gate &&
            fallback.conversion_attempted &&
            fallback.conversion_succeeded &&
            fallback.conversion_failure ==
                OrbitScaleConversionFailure::kNone &&
            fallback.frozen_sparse_generation == 0U &&
            !fallback.frozen_sparse_semantic_digest.empty(),
        "fallback trace binds its frozen committed sparse generation");
  Check(fallback.sparse_resident_bytes ==
                fallback.active_blocks * block_bytes &&
            fallback.dense_resident_bytes ==
                kLogicalBlocks * block_bytes &&
            fallback.conversion_bytes ==
                fallback.sparse_resident_bytes +
                    fallback.dense_resident_bytes &&
            fallback.conversion_staging_bytes ==
                kAmplitudeCount *
                    sizeof(std::complex<double>) &&
            fallback
                    .simultaneous_sparse_dense_resident_bytes ==
                fallback.sparse_resident_bytes +
                    fallback.dense_resident_bytes &&
            fallback.conversion_process_peak_bytes ==
                fallback
                    .simultaneous_sparse_dense_resident_bytes +
                    fallback.conversion_staging_bytes,
        "conversion bytes and both resident/process peaks are exact");

  // H followed by H returns to the original sparse mathematical support, but
  // the representation must never switch back.
  ApplyAndCompare(adaptive, dense, sparseq::Hadamard(5U),
                  Precision::kFp64, "one-way cancellation gate");
  ApplyAndCompare(adaptive, dense, sparseq::Rz(0U, 0.37),
                  Precision::kFp64, "one-way diagonal gate");
  for (std::size_t index = 1U;
       index < adaptive.lifecycle_traces().size(); ++index) {
    const OrbitScaleLifecycleTrace& trace =
        adaptive.lifecycle_traces()[index];
    Check(trace.choice == OrbitScaleControllerChoice::kStayDense &&
              trace.reason ==
                  OrbitScaleControllerReason::kOneWayDenseCommit &&
              trace.representation_before ==
                  OrbitScaleRepresentation::kDense &&
              trace.representation_after ==
                  OrbitScaleRepresentation::kDense &&
              !trace.conversion_attempted,
          "post-fallback gate remains dense without reconversion");
  }
  Check(adaptive.successful_conversions() == 1U,
        "one-way lifecycle contains exactly one conversion");
}

void TestInjectedConversionFailureStrongGuarantee() {
  OrbitScaleAdaptiveBackendConfig config = Config(Precision::kFp64);
  ConfigureImmediateFallback(config);
  config.inject_conversion_failure_once = true;
  OrbitScaleAdaptiveBackend adaptive(config);
  DenseBackend dense(DenseConfig(Precision::kFp64));
  InitializePair(adaptive, dense);

  const std::vector<std::complex<double>> before =
      adaptive.ExportState();
  CheckThrows<std::runtime_error>(
      [&adaptive] {
        adaptive.ApplyGate(sparseq::Hadamard(4U));
      },
      "injected conversion failure propagates to the caller");
  Check(adaptive.ExportState() == before &&
            adaptive.representation() ==
                OrbitScaleRepresentation::kCertifiedSparse &&
            adaptive.stats().gates_applied == 0U &&
            adaptive.successful_conversions() == 0U &&
            adaptive.stats().representation_conversions == 0U &&
            adaptive.conversion_failure_injection_consumed(),
        "conversion failure preserves the complete sparse semantic state");
  Check(adaptive.lifecycle_traces().size() == 1U &&
            adaptive.lifecycle_traces()[0U].conversion_attempted &&
            !adaptive.lifecycle_traces()[0U].conversion_succeeded &&
            adaptive.lifecycle_traces()[0U].conversion_failure ==
                OrbitScaleConversionFailure::
                    kInjectedAfterCandidateValidation &&
            adaptive.lifecycle_traces()[0U].representation_after ==
                OrbitScaleRepresentation::kCertifiedSparse,
        "failed conversion is explicitly traced before retry");

  dense.ApplyGate(sparseq::Hadamard(4U));
  adaptive.ApplyGate(sparseq::Hadamard(4U));
  Check(RelativeL2(adaptive.ExportState(), dense.ExportState()) <=
            Tolerance(Precision::kFp64) &&
            adaptive.using_dense_backend() &&
            adaptive.stats().gates_applied == 1U &&
            adaptive.successful_conversions() == 1U,
        "retry applies the fallback gate exactly once");
  Check(adaptive.lifecycle_traces().size() == 2U &&
            adaptive.lifecycle_traces()[0U].gate_index == 0U &&
            adaptive.lifecycle_traces()[1U].gate_index == 0U &&
            adaptive.lifecycle_traces()[0U].attempt_index == 0U &&
            adaptive.lifecycle_traces()[1U].attempt_index == 1U &&
            adaptive.lifecycle_traces()[0U].decision_digest ==
                adaptive.lifecycle_traces()[1U].decision_digest &&
            adaptive.lifecycle_traces()[1U].conversion_succeeded,
        "retry repeats the same deterministic decision on unchanged state");
}

void TestDecisionDeterminismAndOverflow() {
  OrbitScaleAdaptiveBackend first(Config(Precision::kFp64));
  OrbitScaleAdaptiveBackend second(Config(Precision::kFp64));
  first.Initialize(kQubits);
  second.Initialize(kQubits);
  const Circuit circuit =
      sparseq::MakeHadamardPrefixCircuit(kQubits, kQubits);
  for (const Gate& gate : circuit.gates) {
    first.ApplyGate(gate);
    second.ApplyGate(gate);
  }
  Check(first.lifecycle_traces().size() ==
            second.lifecycle_traces().size(),
        "deterministic runs emit the same decision count");
  for (std::size_t index = 0U;
       index < first.lifecycle_traces().size(); ++index) {
    const auto& left = first.lifecycle_traces()[index];
    const auto& right = second.lifecycle_traces()[index];
    Check(left.decision_digest == right.decision_digest &&
              left.choice == right.choice &&
              left.reason == right.reason &&
              left.active_blocks == right.active_blocks &&
              left.live_orbits == right.live_orbits &&
              left.complete_orbit_members ==
                  right.complete_orbit_members &&
              left.cross_owner_members ==
                  right.cross_owner_members &&
              left.predicted_sparse_gate_cost ==
                  right.predicted_sparse_gate_cost &&
              left.predicted_dense_total_cost ==
                  right.predicted_dense_total_cost,
          "controller decision is independent of measured wall time");
  }

  OrbitScaleAdaptiveBackendConfig overflow_config =
      Config(Precision::kFp64);
  overflow_config.controller.sparse_active_block_cost =
      std::numeric_limits<std::uint64_t>::max();
  OrbitScaleAdaptiveBackend overflow_backend(overflow_config);
  overflow_backend.Initialize(kQubits);
  const std::vector<std::complex<double>> before =
      overflow_backend.ExportState();
  CheckThrows<std::overflow_error>(
      [&overflow_backend] {
        overflow_backend.ApplyGate(sparseq::Hadamard(0U));
      },
      "controller arithmetic overflow fails closed");
  Check(overflow_backend.ExportState() == before &&
            overflow_backend.stats().gates_applied == 0U &&
            overflow_backend.lifecycle_traces().empty(),
        "overflowing controller publishes no decision or gate");
}

void TestUninitializedAccessFails() {
  OrbitScaleAdaptiveBackend backend(Config(Precision::kFp64));
  CheckThrows<std::logic_error>(
      [&backend] {
        static_cast<void>(backend.ExportState());
      },
      "uninitialized adaptive export is rejected");
  Check(std::string(sparseq::orbitscale::ToString(
            OrbitScaleRepresentation::kCertifiedSparse)) ==
            "certified_sparse" &&
            sparseq::orbitscale::ToString(
                OrbitScaleControllerChoice::kDensify) ==
                "densify" &&
            sparseq::orbitscale::ToString(
                OrbitScaleControllerReason::kOneWayDenseCommit) ==
                "one_way_dense_commit" &&
            sparseq::orbitscale::ToString(
                OrbitScaleConversionFailure::
                    kInjectedAfterCandidateValidation) ==
                "injected_after_candidate_validation",
        "lifecycle enums have stable JSONL strings");
}

}  // namespace

int main() {
  TestSustainedSparseStaysSparse();
  TestQftAndHadamardRichFallback();
  TestPrimaryGeometryDefaultControllerFallback();
  TestCrossOwnerAdversarialFallback();
  TestOneWayLifecycleAndConversionAccounting();
  TestInjectedConversionFailureStrongGuarantee();
  TestDecisionDeterminismAndOverflow();
  TestUninitializedAccessFails();

  if (failures != 0) {
    std::cerr << failures
              << " OrbitScale adaptive backend test(s) failed\n";
    return 1;
  }
  std::cout << "OrbitScale adaptive backend tests passed\n";
  return 0;
}
