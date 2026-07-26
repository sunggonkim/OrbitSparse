#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparseq/auto_backend.hpp"
#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/types.hpp"

namespace {

using sparseq::AutoBackend;
using sparseq::AutoCalibrationDomain;
using sparseq::AutoCalibrationModel;
using sparseq::BackendConfig;
using sparseq::BlockSparseBackend;
using sparseq::CalibrationPoint;
using sparseq::Control;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;

constexpr double kPi = 3.141592653589793238462643383279502884;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void CheckNear(std::complex<double> actual, std::complex<double> expected,
               double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message + ": expected " +
                             std::to_string(expected.real()) + "+" +
                             std::to_string(expected.imag()) + "i, got " +
                             std::to_string(actual.real()) + "+" +
                             std::to_string(actual.imag()) + "i");
  }
}

void CheckStateNear(const std::vector<std::complex<double>>& actual,
                    const std::vector<std::complex<double>>& expected,
                    double tolerance, const std::string& context) {
  Check(actual.size() == expected.size(), context + ": state sizes differ");
  double squared_error = 0.0;
  double squared_reference = 0.0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    squared_error += std::norm(actual[index] - expected[index]);
    squared_reference += std::norm(expected[index]);
  }
  const double relative_l2 =
      std::sqrt(squared_error / std::max(squared_reference, 1.0));
  Check(relative_l2 <= tolerance,
        context + ": relative L2 error " + std::to_string(relative_l2) +
            " exceeds " + std::to_string(tolerance));
}

template <typename Callable>
void CheckThrowsLogicError(Callable&& callable, const std::string& message) {
  bool rejected = false;
  try {
    std::forward<Callable>(callable)();
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Check(rejected, message);
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return {"x",
          {target},
          std::move(controls),
          {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}}};
}

Gate H(std::uint32_t target, std::vector<Control> controls = {}) {
  const double scale = 1.0 / std::sqrt(2.0);
  return {"h",
          {target},
          std::move(controls),
          {{scale, 0.0}, {scale, 0.0}, {scale, 0.0}, {-scale, 0.0}}};
}

Gate Phase(std::uint32_t target, double angle,
           std::vector<Control> controls = {}) {
  return {"phase",
          {target},
          std::move(controls),
          {{1.0, 0.0},
           {0.0, 0.0},
           {0.0, 0.0},
           {std::cos(angle), std::sin(angle)}}};
}

Gate Identity(std::uint32_t target) {
  return {"identity",
          {target},
          {},
          {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}}};
}

Gate Swap(std::uint32_t first, std::uint32_t second) {
  std::vector<std::complex<double>> matrix(16);
  matrix[0] = {1.0, 0.0};
  matrix[6] = {1.0, 0.0};
  matrix[9] = {1.0, 0.0};
  matrix[15] = {1.0, 0.0};
  return {"swap", {first, second}, {}, std::move(matrix)};
}

Gate Fourier2(std::uint32_t first, std::uint32_t second,
              std::vector<Control> controls = {}) {
  std::vector<std::complex<double>> matrix(16);
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t column = 0; column < 4; ++column) {
      const double angle =
          2.0 * kPi * static_cast<double>(row * column) / 4.0;
      matrix[row * 4 + column] =
          std::complex<double>{0.5 * std::cos(angle), 0.5 * std::sin(angle)};
    }
  }
  return {"fourier2", {first, second}, std::move(controls),
          std::move(matrix)};
}

BackendConfig Config(Precision precision = Precision::kFp64) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2;
  config.max_export_amplitudes = std::uint64_t{1} << 20;
  return config;
}

void BindCalibrationGate(AutoCalibrationDomain& domain, const Gate& gate) {
  domain.gate_arity = static_cast<std::uint32_t>(gate.targets.size());
  domain.target_signature = sparseq::GateTargetSignature(gate);
  domain.control_count = static_cast<std::uint32_t>(gate.controls.size());
  domain.control_signature = sparseq::GateControlSignature(gate);
  domain.algebra_class = sparseq::GateAlgebraClass(gate);
  domain.gate_semantic_digest = sparseq::GateSemanticDigest(gate);
}

void TestInternalAndHighTargets() {
  BlockSparseBackend sparse(Config());
  sparse.Initialize(4);
  Check(sparse.block_size() == 4, "block size must honor block_bits");
  Check(sparse.logical_block_count() == 4,
        "four-qubit state must have four logical blocks");
  Check(sparse.active_block_count() == 1,
        "|0> must allocate exactly one block");

  sparse.ApplyGate(H(0));
  const double scale = 1.0 / std::sqrt(2.0);
  CheckNear(sparse.Amplitude(0), {scale, 0.0}, 1e-15,
            "internal H amplitude 0");
  CheckNear(sparse.Amplitude(1), {scale, 0.0}, 1e-15,
            "internal H amplitude 1");
  Check(sparse.active_block_count() == 1,
        "internal target must stay within one block");
  Check(sparse.stats().gate_traces.back().candidate_orbits == 8,
        "one-target gate has 2^(n-1) candidate orbits");
  Check(sparse.stats().gate_traces.back().skipped_zero_orbits == 7,
        "only one internal orbit is nonzero after initialization");

  sparse.ApplyGate(X(3));
  CheckNear(sparse.Amplitude(8), {scale, 0.0}, 1e-15,
            "high X must create absent partner block");
  CheckNear(sparse.Amplitude(9), {scale, 0.0}, 1e-15,
            "high X must preserve low offset");
  CheckNear(sparse.Amplitude(0), {}, 0.0,
            "high X must clear the source block");
  Check(sparse.active_block_count() == 1,
        "zero source block must be reclaimed");

  sparse.ApplyGate(H(2));
  Check(sparse.active_block_count() == 2,
        "high H must materialize both sides of a block orbit");
}

void TestControlsAndExactReclamation() {
  BlockSparseBackend sparse(Config());
  sparse.Initialize(5);

  sparse.ApplyGate(X(4, {{0, true}}));
  CheckNear(sparse.Amplitude(0), {1.0, 0.0}, 0.0,
            "false control must leave the state unchanged");
  Check(sparse.stats().gate_traces.back().candidate_orbits == 16,
        "candidate target-orbit count must match the dense backend");
  Check(sparse.stats().gate_traces.back().eligible_orbits == 8,
        "control-filtered eligible orbit count must be explicit");
  Check(sparse.stats().gate_traces.back().skipped_zero_orbits == 8,
        "all control-matching orbits are zero");

  sparse.ApplyGate(X(0));
  sparse.ApplyGate(X(4, {{0, true}}));
  CheckNear(sparse.Amplitude(17), {1.0, 0.0}, 0.0,
            "true low control must drive a high target");
  Check(sparse.active_block_count() == 1,
        "permutation must reclaim its exact-zero source block");

  sparse.ApplyGate(H(4));
  Check(sparse.active_block_count() == 2,
        "first high H must populate its partner block");
  sparse.ApplyGate(H(4));
  Check(sparse.active_block_count() == 1,
        "exact cancellation must reclaim the zero partner block");
  CheckNear(sparse.Amplitude(17), {1.0, 0.0}, 1e-15,
            "H squared must recover the prior basis state");

  BlockSparseBackend zero_control(Config());
  zero_control.Initialize(4);
  zero_control.ApplyGate(X(3, {{1, false}}));
  CheckNear(zero_control.Amplitude(8), {1.0, 0.0}, 0.0,
            "zero-valued controls must be supported");
}

void TestSignedZeroAndNonFiniteAreClassifiedExactly() {
  BlockSparseBackend sparse(Config());
  sparse.Initialize(4);
  std::vector<std::complex<double>> state(16, {-0.0, +0.0});
  state[8] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
  state[12] = {std::numeric_limits<double>::infinity(), -0.0};
  sparse.ImportState(state);

  Check(sparse.active_block_count() == 2,
        "NaN and infinity must be active while signed zeros stay absent");
  Check(std::isnan(sparse.Amplitude(8).real()),
        "NaN amplitude must not be pruned");
  Check(std::isinf(sparse.Amplitude(12).real()),
        "infinite amplitude must not be pruned");

  bool sampling_failed = false;
  try {
    static_cast<void>(sparse.Sample(1, 7));
  } catch (const std::domain_error&) {
    sampling_failed = true;
  }
  Check(sampling_failed, "sampling a non-finite state must fail explicitly");

  BlockSparseBackend finite_extreme(Config());
  finite_extreme.Initialize(4);
  std::vector<std::complex<double>> finite_state(16, {0.0, 0.0});
  finite_state[7] = {std::numeric_limits<double>::max(),
                     std::numeric_limits<double>::max()};
  finite_extreme.ImportState(finite_state);
  const std::vector<std::uint64_t> samples = finite_extreme.Sample(32, 1977);
  Check(std::all_of(samples.begin(), samples.end(),
                    [](std::uint64_t index) { return index == 7U; }),
        "finite DBL_MAX complex amplitudes must remain sampleable");
}

void TestBackendInternalStructuralZeroAuthority() {
  BlockSparseBackend sparse(Config());
  sparse.Initialize(4);
  sparse.ApplyGate(H(3));
  sparse.ApplyGate(H(3));

  const sparseq::GateTrace& cancellation =
      sparse.stats().gate_traces.back();
  Check(cancellation.structural_zero_authority ==
            sparseq::StructuralZeroAuthority::
                kExactCandidatePayloadWitness,
        "CPU sparse trace identifies its exact payload authority");
  Check(cancellation.structural_zero_decisions == 1U &&
            cancellation.structural_false_zero_events == 0U,
        "CPU cancellation records one witnessed destructive zero decision");
  Check(sparse.stats().structural_zero_decisions == 1U &&
            sparse.stats().structural_false_zero_events == 0U,
        "CPU run totals aggregate gate-local structural decisions");

  const std::vector<std::complex<double>> before = sparse.ExportState();
  BlockSparseBackend::SetStructuralZeroMisclassificationForTesting(true);
  sparse.ApplyGate(Identity(0U));
  BlockSparseBackend::SetStructuralZeroMisclassificationForTesting(false);
  const sparseq::GateTrace& injected = sparse.stats().gate_traces.back();
  Check(injected.structural_zero_decisions == 1U &&
            injected.structural_false_zero_events == 1U,
        "CPU exact witness records an injected would-be false zero");
  Check(sparse.ExportState() == before && sparse.active_block_count() == 1U,
        "CPU exact witness vetoes the injected destructive decision");
  Check(sparse.stats().structural_zero_decisions == 2U &&
            sparse.stats().structural_false_zero_events == 1U,
        "CPU structural authority preserves complete run totals");

  DenseBackend dense(Config());
  dense.Initialize(4U);
  dense.ApplyGate(Identity(0U));
  Check(dense.stats().structural_zero_authority ==
            sparseq::StructuralZeroAuthority::kNotApplicable &&
            dense.stats().structural_zero_decisions == 0U &&
            dense.stats().structural_false_zero_events == 0U,
        "dense execution reports no structural deletion authority");
}

void TestAllocationFailureStrongGuarantee() {
  BackendConfig config = Config();
  config.trace_nonzero_amplitudes = false;

  const auto exercise = [&config](const Gate& gate, std::size_t minimum_failures,
                                  const std::string& label) {
    std::size_t observed_failures = 0U;
    bool reached_success = false;
    for (std::int64_t countdown = 0; countdown < 12; ++countdown) {
      BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
      BlockSparseBackend sparse(config);
      sparse.Initialize(6);
      const std::vector<std::complex<double>> before = sparse.ExportState();
      const std::uint64_t gates_before = sparse.stats().gates_applied;
      const std::uint64_t peak_before = sparse.stats().peak_allocated_bytes;
      const double elapsed_before = sparse.stats().total_elapsed_ns;
      const std::size_t traces_before = sparse.stats().gate_traces.size();

      BlockSparseBackend::SetAllocationFailureCountdownForTesting(countdown);
      try {
        sparse.ApplyGate(gate);
        BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
        reached_success = true;
        break;
      } catch (const std::bad_alloc&) {
        BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
        ++observed_failures;
        Check(sparse.ExportState() == before,
              label + " allocation failure preserves the exact state");
        Check(sparse.stats().gates_applied == gates_before,
              label + " allocation failure preserves gate count");
        Check(sparse.stats().peak_allocated_bytes == peak_before,
              label + " allocation failure preserves peak bytes");
        Check(sparse.stats().total_elapsed_ns == elapsed_before,
              label + " allocation failure preserves elapsed time");
        Check(sparse.stats().gate_traces.size() == traces_before,
              label + " allocation failure emits no trace");

        DenseBackend reference(config);
        reference.Initialize(6);
        reference.ApplyGate(gate);
        sparse.ApplyGate(gate);
        CheckStateNear(sparse.ExportState(), reference.ExportState(), 1e-12,
                       label + " backend remains usable after rollback");
      } catch (...) {
        BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
        throw;
      }
    }
    Check(reached_success,
          label + " fault sweep eventually reaches the commit path");
    Check(observed_failures >= minimum_failures,
          label + " fault sweep covers every payload allocation stage");
  };

  exercise(H(4), 2U, "one-external-target");
  exercise(Fourier2(4, 5), 4U, "two-external-target");

  bool rejected_invalid_countdown = false;
  try {
    BlockSparseBackend::SetAllocationFailureCountdownForTesting(-2);
  } catch (const std::invalid_argument&) {
    rejected_invalid_countdown = true;
  }
  Check(rejected_invalid_countdown,
        "invalid CPU allocation fault countdown must be rejected");
  BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
}

void CheckMovedFromOperationsRejected(BlockSparseBackend& backend,
                                      const std::string& context) {
  Check(backend.num_qubits() == 0U, context + " qubit count is reset");
  Check(backend.active_block_count() == 0U,
        context + " active block count is safe");
  Check(backend.logical_block_count() == 0U,
        context + " logical block count is safe");
  Check(backend.block_size() == 1U, context + " block size is reset");
  static_cast<void>(backend.name());
  static_cast<void>(backend.precision());
  static_cast<void>(backend.stats());

  const std::vector<std::complex<double>> state(1, {1.0, 0.0});
  CheckThrowsLogicError([&backend, &state] { backend.ImportState(state); },
                        context + " ImportState is rejected");
  CheckThrowsLogicError([&backend] { backend.ApplyGate(X(0)); },
                        context + " ApplyGate is rejected");
  CheckThrowsLogicError(
      [&backend] { static_cast<void>(backend.Amplitude(0)); },
      context + " Amplitude is rejected");
  CheckThrowsLogicError(
      [&backend] { static_cast<void>(backend.ExportState()); },
      context + " ExportState is rejected");
  CheckThrowsLogicError(
      [&backend] { static_cast<void>(backend.Sample(1, 1)); },
      context + " Sample is rejected");
}

void TestMoveSafety() {
  BlockSparseBackend source(Config());
  source.Initialize(4);
  source.ApplyGate(H(0));
  const std::vector<std::complex<double>> expected = source.ExportState();

  BlockSparseBackend moved(std::move(source));
  Check(moved.ExportState() == expected,
        "move construction preserves the destination state");
  CheckMovedFromOperationsRejected(source, "move-constructed source");
  source.Initialize(3);
  CheckNear(source.Amplitude(0), {1.0, 0.0}, 0.0,
            "move-constructed source can be reinitialized");

  BlockSparseBackend assigned(Config());
  assigned.Initialize(2);
  assigned = std::move(moved);
  Check(assigned.ExportState() == expected,
        "move assignment preserves the destination state");
  CheckMovedFromOperationsRejected(moved, "move-assigned source");
}

void TestTwoTargetAndRandomDifferential(Precision precision) {
  const BackendConfig config = Config(precision);
  DenseBackend dense(config);
  BlockSparseBackend sparse(config);
  dense.Initialize(6);
  sparse.Initialize(6);

  std::vector<std::complex<double>> initial(64);
  std::mt19937_64 generator(11939);
  std::normal_distribution<double> normal(0.0, 1.0);
  double norm = 0.0;
  for (std::size_t index = 0; index < initial.size(); ++index) {
    if (index % 7 == 0 || index == 35) {
      initial[index] = {normal(generator), normal(generator)};
      norm += std::norm(initial[index]);
    }
  }
  const double inverse_norm = 1.0 / std::sqrt(norm);
  for (auto& amplitude : initial) {
    amplitude *= inverse_norm;
  }
  dense.ImportState(initial);
  sparse.ImportState(initial);

  const std::vector<Gate> gates = {
      Swap(0, 5), H(4), Phase(1, kPi / 7.0),
      X(3, {{0, true}}), Swap(2, 4), H(0, {{5, false}}),
      Phase(5, -kPi / 5.0, {{1, true}}), X(2)};
  for (const Gate& gate : gates) {
    dense.ApplyGate(gate);
    sparse.ApplyGate(gate);
  }

  const double tolerance =
      precision == Precision::kFp32 ? 1e-5 : 1e-12;
  CheckStateNear(sparse.ExportState(), dense.ExportState(), tolerance,
                 precision == Precision::kFp32 ? "FP32 differential"
                                               : "FP64 differential");
}

void TestRandomizedBlockBoundaryCoverage() {
  std::mt19937_64 generator(0x5A17EULL);
  std::normal_distribution<double> normal(0.0, 1.0);

  for (std::uint32_t num_qubits = 2; num_qubits <= 7; ++num_qubits) {
    std::vector<std::uint32_t> block_bits = {
        0, 1, std::min(std::uint32_t{3}, num_qubits), num_qubits};
    std::sort(block_bits.begin(), block_bits.end());
    block_bits.erase(std::unique(block_bits.begin(), block_bits.end()),
                     block_bits.end());

    for (const std::uint32_t bits : block_bits) {
      BackendConfig config = Config();
      config.block_bits = bits;
      DenseBackend dense(config);
      BlockSparseBackend sparse(config);
      dense.Initialize(num_qubits);
      sparse.Initialize(num_qubits);

      const std::size_t state_size = std::size_t{1} << num_qubits;
      std::vector<std::complex<double>> initial(state_size);
      double squared_norm = 0.0;
      for (std::size_t index = 0; index < state_size; ++index) {
        if ((generator() % 5U) == 0U) {
          initial[index] = {normal(generator), normal(generator)};
          squared_norm += std::norm(initial[index]);
        }
      }
      if (squared_norm == 0.0) {
        initial[0] = {1.0, 0.0};
        squared_norm = 1.0;
      }
      const double inverse_norm = 1.0 / std::sqrt(squared_norm);
      for (auto& amplitude : initial) {
        amplitude *= inverse_norm;
      }
      dense.ImportState(initial);
      sparse.ImportState(initial);

      for (std::size_t gate_index = 0; gate_index < 24; ++gate_index) {
        const std::uint32_t first =
            static_cast<std::uint32_t>(generator() % num_qubits);
        std::uint32_t second =
            static_cast<std::uint32_t>(generator() % (num_qubits - 1));
        if (second >= first) {
          ++second;
        }

        std::vector<std::uint32_t> control_candidates;
        for (std::uint32_t qubit = 0; qubit < num_qubits; ++qubit) {
          if (qubit != first && qubit != second) {
            control_candidates.push_back(qubit);
          }
        }
        std::shuffle(control_candidates.begin(), control_candidates.end(),
                     generator);
        std::vector<Control> controls;
        const std::size_t control_count =
            std::min<std::size_t>(control_candidates.size(), generator() % 3U);
        for (std::size_t index = 0; index < control_count; ++index) {
          controls.push_back(
              {control_candidates[index], (generator() & 1U) != 0U});
        }

        Gate gate;
        switch (generator() % 4U) {
          case 0:
            gate = X(first, controls);
            break;
          case 1:
            gate = H(first, controls);
            break;
          case 2:
            gate = Phase(first, kPi / 11.0, controls);
            break;
          default:
            gate = Fourier2(first, second, controls);
            break;
        }

        dense.ApplyGate(gate);
        sparse.ApplyGate(gate);
        CheckStateNear(sparse.ExportState(), dense.ExportState(), 1e-12,
                       "randomized block-boundary differential");
        const auto& trace = sparse.stats().gate_traces.back();
        Check(trace.skipped_zero_orbits <= trace.candidate_orbits,
              "zero-orbit skips cannot exceed candidates");
        Check(sparse.active_block_count() <= sparse.logical_block_count(),
              "active blocks cannot exceed logical blocks");
      }
    }
  }
}

void TestAutoOneWayFallback() {
  const AutoCalibrationModel dense_always_wins{
      {{0.0, 2.0, 1.0}, {1.0, 2.0, 1.0}}};
  AutoBackend automatic(Config(), dense_always_wins);
  DenseBackend reference(Config());
  automatic.Initialize(4);
  reference.Initialize(4);

  for (std::uint32_t gate_index = 0; gate_index < 3; ++gate_index) {
    const Gate gate = Identity(gate_index);
    automatic.ApplyGate(gate);
    reference.ApplyGate(gate);
    Check(automatic.using_dense_backend() == (gate_index == 2),
          "auto must switch only after three consecutive dense wins");
  }
  Check(automatic.stats().representation_conversions == 1,
        "auto must record exactly one sparse-to-dense conversion");

  const Gate final_gate = H(3);
  automatic.ApplyGate(final_gate);
  reference.ApplyGate(final_gate);
  Check(automatic.using_dense_backend(),
        "v1 auto policy must never switch back to sparse");
  Check(automatic.stats().representation_conversions == 1,
        "one-way policy must not add conversions");
  CheckStateNear(automatic.ExportState(), reference.ExportState(), 1e-12,
                 "auto conversion differential");
  Check(automatic.stats().gate_traces.size() == 4,
        "auto must preserve one trace per gate across conversion");
}

void TestAutoStreakResetAndInternalMaterialization() {
  BackendConfig config = Config();
  config.max_export_amplitudes = 1;
  const AutoCalibrationModel density_crossover{
      {{0.0, 1.0, 2.0}, {1.0, 2.0, 1.0}}};
  AutoBackend automatic(config, density_crossover);
  DenseBackend reference(config);
  automatic.Initialize(4);
  reference.Initialize(4);

  const std::vector<Gate> gates = {
      H(2), Identity(0), H(2), H(2), Identity(1), Identity(3)};
  for (std::size_t index = 0; index < gates.size(); ++index) {
    automatic.ApplyGate(gates[index]);
    reference.ApplyGate(gates[index]);
    if (index < gates.size() - 1) {
      Check(!automatic.using_dense_backend(),
            "a sparse win must reset the dense-win streak");
    }
  }
  Check(automatic.using_dense_backend(),
        "three wins after a reset must still trigger conversion");
  Check(automatic.stats().representation_conversions == 1,
        "streak-reset scenario must convert exactly once");
  for (std::uint64_t index = 0; index < 16; ++index) {
    CheckNear(automatic.Amplitude(index), reference.Amplitude(index), 1e-12,
              "auto conversion must not depend on public export limits");
  }
}

void TestCalibrationValidation() {
  bool rejected_empty = false;
  try {
    AutoBackend invalid(Config(), {});
    static_cast<void>(invalid);
  } catch (const std::invalid_argument&) {
    rejected_empty = true;
  }
  Check(rejected_empty, "auto must reject a missing calibration table");

  bool rejected_unsorted = false;
  try {
    AutoBackend invalid(
        Config(), AutoCalibrationModel{{CalibrationPoint{0.5, 1.0, 2.0},
                                        CalibrationPoint{0.5, 2.0, 1.0}}});
    static_cast<void>(invalid);
  } catch (const std::invalid_argument&) {
    rejected_unsorted = true;
  }
  Check(rejected_unsorted,
        "auto must reject duplicate calibration density points");

  AutoCalibrationModel domain_model{
      {{0.0, 2.0, 1.0}, {1.0, 2.0, 1.0}}};
  domain_model.domain = AutoCalibrationDomain{};
  domain_model.domain->precision = Precision::kFp64;
  domain_model.domain->num_qubits = 4U;
  domain_model.domain->block_bits = 2U;
  domain_model.domain->gate_name = "identity";
  domain_model.domain->target = 0U;
  domain_model.domain->sparse_backend = "block_sparse";
  domain_model.domain->dense_backend = "cpu_reference";
  BindCalibrationGate(*domain_model.domain, Identity(0U));
  AutoBackend domain_auto(Config(), domain_model);
  domain_auto.Initialize(4U);
  domain_auto.ApplyGate(Identity(0U));
  domain_auto.ApplyGate(Identity(0U));
  domain_auto.ApplyGate(Identity(1U));
  Check(!domain_auto.using_dense_backend(),
        "non-domain target must reset the CPU auto streak");

  Gate controlled_alias = Identity(0U);
  controlled_alias.controls = {{1U, true}};
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    domain_auto.ApplyGate(controlled_alias);
  }
  Check(!domain_auto.using_dense_backend(),
        "same-name/target gate with different controls cannot consume a "
        "CPU calibration curve");

  Gate matrix_alias = X(0U);
  matrix_alias.name = "identity";
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    domain_auto.ApplyGate(matrix_alias);
  }
  Check(!domain_auto.using_dense_backend(),
        "same-name/target gate with a different matrix cannot consume a "
        "CPU calibration curve");

  domain_auto.ApplyGate(Identity(0U));
  domain_auto.ApplyGate(Identity(0U));
  domain_auto.ApplyGate(Identity(0U));
  Check(domain_auto.using_dense_backend(),
        "three matching CPU domain gates must trigger conversion");

  bool rejected_domain = false;
  try {
    AutoCalibrationModel wrong_pair = domain_model;
    wrong_pair.domain->dense_backend = "dense_cuda";
    AutoBackend invalid(Config(), std::move(wrong_pair));
    invalid.Initialize(4U);
  } catch (const std::invalid_argument&) {
    rejected_domain = true;
  }
  Check(rejected_domain,
        "CPU auto must reject a calibration for a different backend pair");

  bool rejected_unreserved_trace = false;
  try {
    AutoCalibrationModel trace_locked = domain_model;
    trace_locked.domain->gate_trace_preallocated = true;
    AutoBackend invalid(Config(), std::move(trace_locked));
    invalid.Initialize(4U);
  } catch (const std::invalid_argument&) {
    rejected_unreserved_trace = true;
  }
  Check(rejected_unreserved_trace,
        "CPU auto must preserve calibrated gate-trace preallocation");

  bool rejected_support_policy = false;
  try {
    AutoCalibrationModel wrong_support_policy = domain_model;
    wrong_support_policy.domain->certified_support_fast_path = false;
    AutoBackend invalid(Config(), std::move(wrong_support_policy));
    invalid.Initialize(4U);
  } catch (const std::invalid_argument&) {
    rejected_support_policy = true;
  }
  Check(rejected_support_policy,
        "CPU auto must preserve calibrated certified-support policy");

  bool rejected_legacy_identity = false;
  try {
    AutoCalibrationModel legacy_domain = domain_model;
    legacy_domain.domain->gate_semantic_digest.clear();
    AutoBackend invalid(Config(), std::move(legacy_domain));
    invalid.Initialize(4U);
  } catch (const std::invalid_argument&) {
    rejected_legacy_identity = true;
  }
  Check(rejected_legacy_identity,
        "CPU auto rejects a legacy domain without a semantic digest");

  const auto check_policy_mismatch =
      [&domain_model](const auto& mutate, const std::string& scenario) {
        bool rejected = false;
        try {
          AutoCalibrationModel mismatched = domain_model;
          mutate(*mismatched.domain);
          AutoBackend invalid(Config(), std::move(mismatched));
          invalid.Initialize(4U);
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        Check(rejected, scenario);
      };
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.trace_orbit_activity = false;
      },
      "CPU auto must preserve calibrated orbit-tracing policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.deferred_monomial_epoch = false;
      },
      "CPU auto must preserve calibrated deferred-epoch policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.affine_phase_compiler = true;
      },
      "CPU auto must preserve calibrated affine-compiler policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.block_phase_frame = false;
      },
      "CPU auto must preserve calibrated block-phase-frame policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.active_id_orbit_planner = true;
      },
      "CPU auto must preserve calibrated active-ID planner policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.zero_estimator_shadow = true;
      },
      "CPU auto must preserve calibrated zero-estimator policy");
  check_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.max_deferred_monomial_actions = 17U;
      },
      "CPU auto must preserve the calibrated deferred-action cap");
}

}  // namespace

int main() {
  try {
    TestInternalAndHighTargets();
    TestControlsAndExactReclamation();
    TestSignedZeroAndNonFiniteAreClassifiedExactly();
    TestBackendInternalStructuralZeroAuthority();
    TestAllocationFailureStrongGuarantee();
    TestMoveSafety();
    TestTwoTargetAndRandomDifferential(Precision::kFp64);
    TestTwoTargetAndRandomDifferential(Precision::kFp32);
    TestRandomizedBlockBoundaryCoverage();
    TestAutoOneWayFallback();
    TestAutoStreakResetAndInternalMaterialization();
    TestCalibrationValidation();
  } catch (const std::exception& error) {
    std::cerr << "test_block_sparse failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "test_block_sparse passed\n";
  return 0;
}
