#include "sparseq/cuda_backend.hpp"
#include "sparseq/cuda_sorted_sparse_inverse.hpp"
#include "sparseq/dense_backend.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::BackendConfig;
using sparseq::Control;
using sparseq::CudaBackend;
using sparseq::CudaSortedSparseInverseIndex;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

bool BitwiseEqual(
    const std::vector<std::complex<double>>& left,
    const std::vector<std::complex<double>>& right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < left.size(); ++index) {
    if (std::bit_cast<std::uint64_t>(left[index].real()) !=
            std::bit_cast<std::uint64_t>(right[index].real()) ||
        std::bit_cast<std::uint64_t>(left[index].imag()) !=
            std::bit_cast<std::uint64_t>(right[index].imag())) {
      return false;
    }
  }
  return true;
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " + error.what() + ')');
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

Gate MakeGate(std::string name, std::uint32_t target,
              std::vector<std::complex<double>> matrix,
              std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = std::move(name);
  gate.targets = {target};
  gate.controls = std::move(controls);
  gate.matrix = std::move(matrix);
  return gate;
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("x", target,
                  {{0.0, 0.0}, {1.0, 0.0},
                   {1.0, 0.0}, {0.0, 0.0}},
                  std::move(controls));
}

Gate Y(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("y", target,
                  {{0.0, 0.0}, {0.0, -1.0},
                   {0.0, 1.0}, {0.0, 0.0}},
                  std::move(controls));
}

Gate Z(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("z", target,
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {-1.0, 0.0}},
                  std::move(controls));
}

Gate S(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("s", target,
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {0.0, 1.0}},
                  std::move(controls));
}

Gate H(std::uint32_t target, std::vector<Control> controls = {}) {
  const double scale = 1.0 / std::sqrt(2.0);
  return MakeGate("h", target,
                  {{scale, 0.0}, {scale, 0.0},
                   {scale, 0.0}, {-scale, 0.0}},
                  std::move(controls));
}

Gate Rz(std::uint32_t target, double angle,
        std::vector<Control> controls = {}) {
  const std::complex<double> lower =
      std::exp(std::complex<double>{0.0, -angle / 2.0});
  const std::complex<double> upper =
      std::exp(std::complex<double>{0.0, angle / 2.0});
  return MakeGate("rz", target,
                  {lower, {0.0, 0.0}, {0.0, 0.0}, upper},
                  std::move(controls));
}

Gate Cz(std::uint32_t target, std::uint32_t control) {
  return MakeGate("cz", target,
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {-1.0, 0.0}},
                  {{control, true}});
}

Gate Swap(std::uint32_t target0, std::uint32_t target1,
          std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "swap";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
  };
  return gate;
}

Gate PhasedCycle(std::uint32_t target0, std::uint32_t target1,
                 std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "phased_cycle";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix.assign(16U, {0.0, 0.0});
  // Column-to-row transfer: 0 -> 2 (+i), 1 -> 0 (-1),
  // 2 -> 3 (-i), and 3 -> 1 (+1).
  gate.matrix[2U * 4U] = {0.0, 1.0};
  gate.matrix[1U] = {-1.0, 0.0};
  gate.matrix[3U * 4U + 2U] = {0.0, -1.0};
  gate.matrix[1U * 4U + 3U] = {1.0, 0.0};
  return gate;
}

Gate HadamardPair(std::uint32_t target0, std::uint32_t target1) {
  const double scale = 0.5;
  Gate gate;
  gate.name = "h_pair";
  gate.targets = {target0, target1};
  gate.matrix = {
      {scale, 0.0}, {scale, 0.0},  {scale, 0.0},  {scale, 0.0},
      {scale, 0.0}, {-scale, 0.0}, {scale, 0.0},  {-scale, 0.0},
      {scale, 0.0}, {scale, 0.0},  {-scale, 0.0}, {-scale, 0.0},
      {scale, 0.0}, {-scale, 0.0}, {-scale, 0.0}, {scale, 0.0},
  };
  return gate;
}

Gate TwoTargetDiagonal(std::uint32_t target0, std::uint32_t target1,
                       std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "two_target_diagonal";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix.assign(16U, {0.0, 0.0});
  gate.matrix[0U] = std::polar(1.0, 0.17);
  gate.matrix[5U] = std::polar(1.0, -0.29);
  gate.matrix[10U] = std::polar(1.0, 0.43);
  gate.matrix[15U] = std::polar(1.0, -0.71);
  return gate;
}

Gate AsymmetricCnot(std::uint32_t target0, std::uint32_t target1) {
  Gate gate;
  gate.name = "asymmetric_cnot";
  gate.targets = {target0, target1};
  // Matrix sub-index bit 0 is targets[0]. This flips targets[0] exactly when
  // targets[1] is one, so exchanging target order changes the operation.
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
  };
  return gate;
}

Gate ComplexUnderflowGate(std::uint32_t target) {
  return MakeGate("complex_underflow", target,
                  {{0.5, 0.5}, {0.5, 0.5},
                   {0.5, -0.5}, {-0.5, 0.5}});
}

class DeterministicRng {
 public:
  explicit DeterministicRng(std::uint64_t seed) : state_(seed) {}

  std::uint64_t Next() {
    state_ ^= state_ >> 12U;
    state_ ^= state_ << 25U;
    state_ ^= state_ >> 27U;
    return state_ * UINT64_C(2685821657736338717);
  }

 private:
  std::uint64_t state_;
};

Gate RandomEligibleAffineGate(DeterministicRng& rng,
                              std::size_t generator) {
  constexpr std::uint32_t kFirstExternalBit = 2U;
  constexpr std::uint32_t kExternalBits = 5U;
  const std::uint32_t target =
      kFirstExternalBit +
      static_cast<std::uint32_t>(rng.Next() % kExternalBits);
  std::uint32_t other =
      kFirstExternalBit +
      static_cast<std::uint32_t>(rng.Next() % (kExternalBits - 1U));
  if (other >= target) {
    ++other;
  }
  const bool control_value = (rng.Next() & UINT64_C(1)) != 0U;

  switch (generator) {
    case 0U:
      return X(target);
    case 1U:
      return Y(target);
    case 2U:
      return Z(target);
    case 3U:
      return S(target);
    case 4U:
      return X(target, {{other, control_value}});
    case 5U:
      return Y(target, {{other, control_value}});
    case 6U:
      return Z(target, {{other, control_value}});
    case 7U:
      return Swap(target, other);
    case 8U:
      return AsymmetricCnot(target, other);
    case 9U:
      return PhasedCycle(target, other);
    default:
      throw std::invalid_argument("unknown randomized affine generator");
  }
}

double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  double error_squared = 0.0;
  double reference_squared = 0.0;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error_squared += std::norm(actual[index] - expected[index]);
    reference_squared += std::norm(expected[index]);
  }
  return std::sqrt(error_squared / std::max(reference_squared, 1.0e-300));
}

std::vector<std::complex<double>> MakeAffineCompilerFixture() {
  constexpr std::uint32_t kQubits = 7U;
  constexpr std::uint32_t kBlockBits = 2U;
  constexpr std::uint64_t kBlockSize = std::uint64_t{1} << kBlockBits;
  constexpr std::uint64_t kLogicalBlocks =
      std::uint64_t{1} << (kQubits - kBlockBits);
  std::vector<std::complex<double>> state(std::size_t{1} << kQubits,
                                          {0.0, 0.0});
  for (std::uint64_t logical = 0U; logical < kLogicalBlocks; ++logical) {
    // Leave deterministic holes so point lookup must also find absent blocks.
    if (logical % 5U == 0U) {
      continue;
    }
    const std::uint64_t local = (logical * 3U) & (kBlockSize - 1U);
    const std::size_t index =
        static_cast<std::size_t>(logical * kBlockSize + local);
    const double real = static_cast<double>(logical + 1U) / 64.0;
    const auto imag_numerator =
        static_cast<std::int32_t>(logical % 7U) - 3;
    const double imag = static_cast<double>(imag_numerator) / 128.0;
    state[index] = {real, imag};
  }
  return state;
}

void CompareWithCpu(Precision precision, bool sparse_mode,
                    std::uint32_t block_bits,
                    const std::vector<std::complex<double>>& initial,
                    const std::vector<Gate>& gates,
                    const std::string& scenario) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = block_bits;
  config.trace_nonzero_amplitudes = true;
  DenseBackend cpu(config);
  CudaBackend cuda(config, sparse_mode);
  const auto state_size = static_cast<std::uint64_t>(initial.size());
  std::uint32_t num_qubits = 0U;
  while ((std::uint64_t{1} << num_qubits) < state_size) {
    ++num_qubits;
  }
  cpu.Initialize(num_qubits);
  cuda.Initialize(num_qubits);
  cpu.ImportState(initial);
  cuda.ImportState(initial);
  for (const Gate& gate : gates) {
    cpu.ApplyGate(gate);
    cuda.ApplyGate(gate);
    const double error = RelativeL2(cuda.ExportState(), cpu.ExportState());
    const double tolerance =
        precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
    Check(error <= tolerance,
          scenario + " after " + gate.name + " relative L2=" +
              std::to_string(error));
  }
  Check(cuda.stats().gates_applied == gates.size(),
        scenario + " records every gate");
  Check(cuda.stats().gate_traces.size() == gates.size(),
        scenario + " emits one trace per gate");
}

void TestCertifiedSupportFastPaths() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_nonzero_amplitudes = true;
  CudaBackend sparse(config, true);
  sparse.Initialize(5U);

  sparse.ApplyGate(X(1U));
  Check(sparse.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kSignedPermutation,
        "internal X uses a signed-permutation support certificate");
  Check(sparse.Amplitude(2U) == std::complex<double>{1.0, 0.0},
        "internal certified X preserves the exact state");

  sparse.ApplyGate(X(4U));
  const sparseq::GateTrace& external = sparse.stats().gate_traces.back();
  Check(external.support_proof ==
            sparseq::SupportProofKind::kExternalBlockMonomial,
        "uncontrolled external X uses a block-monomial certificate");
  Check(external.active_blocks == 1U,
        "external certified X remaps support without expansion");
  Check(external.skipped_zero_orbits == external.eligible_orbits - 1U,
        "external certified X retains exact processed-orbit accounting");
  Check(sparse.Amplitude(18U) == std::complex<double>{1.0, 0.0},
        "external certified X remaps the logical block exactly");

  sparse.ApplyGate(H(4U));
  Check(sparse.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "mixing gates retain post-gate exact reduction");

  BackendConfig ablation_config = config;
  ablation_config.enable_certified_support_fast_path = false;
  CudaBackend generic(ablation_config, true);
  generic.Initialize(5U);
  generic.ApplyGate(X(1U));
  generic.ApplyGate(X(4U));
  Check(generic.stats().gate_traces[0].support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction &&
            generic.stats().gate_traces[1].support_proof ==
                sparseq::SupportProofKind::kPostGateExactReduction,
        "ablation flag forces both X placements through exact reduction");

  CudaBackend certified_equivalent(config, true);
  certified_equivalent.Initialize(5U);
  certified_equivalent.ApplyGate(X(1U));
  certified_equivalent.ApplyGate(X(4U));
  Check(generic.ExportState() == certified_equivalent.ExportState(),
        "certified and generic finite X paths are bitwise equivalent");

  CudaBackend two_target_certified(config, true);
  two_target_certified.Initialize(5U);
  two_target_certified.ApplyGate(X(0U));
  two_target_certified.ApplyGate(Swap(0U, 1U));
  Check(two_target_certified.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kSignedPermutation,
        "internal two-target swap uses a signed-permutation certificate");
  Check(two_target_certified.Amplitude(2U) ==
            std::complex<double>{1.0, 0.0},
        "internal two-target certificate preserves the exact state");

  BackendConfig two_target_ablation = config;
  two_target_ablation.enable_certified_support_fast_path = false;
  CudaBackend two_target_generic(two_target_ablation, true);
  two_target_generic.Initialize(5U);
  two_target_generic.ApplyGate(X(0U));
  two_target_generic.ApplyGate(Swap(0U, 1U));
  Check(two_target_generic.ExportState() ==
            two_target_certified.ExportState(),
        "certified and generic finite two-target paths are bitwise equivalent");

  CudaBackend paired(config, true);
  paired.Initialize(5U);
  std::vector<std::complex<double>> paired_state(32U, {0.0, 0.0});
  paired_state[0U] = {0.5, 0.0};
  paired_state[16U] = {0.25, 0.0};
  paired_state[17U] = {-0.75, 0.0};
  paired.ImportState(paired_state);
  paired.ApplyGate(X(4U));
  const sparseq::GateTrace& paired_trace = paired.stats().gate_traces.back();
  Check(paired_trace.active_blocks == 2U,
        "external XOR certificate preserves paired active block count");
  Check(paired_trace.skipped_zero_orbits == 14U,
        "external XOR certificate deduplicates partner blocks in orbit count");
  Check(paired.Amplitude(0U) == std::complex<double>{0.25, 0.0} &&
            paired.Amplitude(1U) == std::complex<double>{-0.75, 0.0} &&
            paired.Amplitude(16U) == std::complex<double>{0.5, 0.0},
        "external XOR certificate swaps paired block payloads by logical ID");

  std::vector<std::complex<double>> controlled_state(32U, {0.0, 0.0});
  controlled_state[0U] = {0.25, 0.5};
  controlled_state[8U] = {-0.75, 0.125};
  CudaBackend controlled(config, true);
  DenseBackend controlled_cpu(config);
  controlled.Initialize(5U);
  controlled_cpu.Initialize(5U);
  controlled.ImportState(controlled_state);
  controlled_cpu.ImportState(controlled_state);
  controlled.ApplyGate(X(4U, {{3U, true}}));
  controlled_cpu.ApplyGate(X(4U, {{3U, true}}));
  Check(controlled.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kExternalBlockMonomial,
        "external control enables a block-deterministic monomial transfer");
  Check(controlled.stats().gate_traces.back().skipped_zero_orbits == 7U,
        "controlled block transfer counts only eligible nonzero orbits");
  Check(controlled.ExportState() == controlled_cpu.ExportState(),
        "external controlled X preserves the exact finite state");

  controlled.ApplyGate(X(4U, {{3U, false}}));
  controlled_cpu.ApplyGate(X(4U, {{3U, false}}));
  Check(controlled.ExportState() == controlled_cpu.ExportState(),
        "negative external control is transferred at block granularity");

  for (const Gate& gate : {Z(4U), S(4U), Y(4U)}) {
    controlled.ApplyGate(gate);
    controlled_cpu.ApplyGate(gate);
    Check(controlled.stats().gate_traces.back().support_proof ==
              sparseq::SupportProofKind::kExternalBlockMonomial,
          gate.name + " uses an external block-monomial certificate");
    Check(controlled.ExportState() == controlled_cpu.ExportState(),
          gate.name + " block transfer matches the dense finite-state oracle");
  }

  CudaBackend external_swap(config, true);
  DenseBackend external_swap_cpu(config);
  external_swap.Initialize(5U);
  external_swap_cpu.Initialize(5U);
  std::vector<std::complex<double>> swap_state(32U, {0.0, 0.0});
  swap_state[8U] = {0.5, -0.25};
  swap_state[17U] = {-0.125, 0.75};
  external_swap.ImportState(swap_state);
  external_swap_cpu.ImportState(swap_state);
  external_swap.ApplyGate(Swap(3U, 4U));
  external_swap_cpu.ApplyGate(Swap(3U, 4U));
  Check(external_swap.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kExternalBlockMonomial,
        "fully external SWAP uses a block-monomial certificate");
  Check(external_swap.ExportState() == external_swap_cpu.ExportState(),
        "fully external SWAP remaps blocks exactly");

  CudaBackend internal_control(config, true);
  internal_control.Initialize(5U);
  internal_control.ApplyGate(X(4U, {{0U, true}}));
  Check(internal_control.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "an internal control rejects block-deterministic certification");

  CudaBackend generic_phase(config, true);
  generic_phase.Initialize(5U);
  generic_phase.ApplyGate(Rz(4U, 0.37));
  Check(generic_phase.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kDiagonalSupportNonexpanding,
        "a non-signed external phase uses nonexpanding exact support");
  generic_phase.ApplyGate(S(4U));
  Check(generic_phase.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kExternalBlockMonomial,
        "a finite state is recertified after a generic mixing path");

  BackendConfig lazy_config = config;
  lazy_config.trace_orbit_activity = false;
  lazy_config.trace_nonzero_amplitudes = false;
  CudaBackend lazy(lazy_config, true);
  DenseBackend lazy_cpu(lazy_config);
  lazy.Initialize(5U);
  lazy_cpu.Initialize(5U);
  std::vector<std::complex<double>> lazy_state(32U, {0.0, 0.0});
  lazy_state[1U] = {0.25, -0.5};
  lazy_state[9U] = {-0.75, 0.125};
  lazy_state[18U] = {0.375, 0.25};
  lazy.ImportState(lazy_state);
  lazy_cpu.ImportState(lazy_state);
  const std::vector<Gate> lazy_epoch = {
      S(4U), S(4U), S(4U), S(4U),
      X(4U, {{3U, true}}), Z(3U), Swap(3U, 4U)};
  for (std::size_t gate_index = 0U; gate_index < lazy_epoch.size();
       ++gate_index) {
    const Gate& gate = lazy_epoch[gate_index];
    lazy.ApplyGate(gate);
    lazy_cpu.ApplyGate(gate);
    const sparseq::GateTrace& trace = lazy.stats().gate_traces.back();
    Check(trace.support_proof ==
              sparseq::SupportProofKind::kExternalBlockMonomial,
          gate.name + " stays in the lazy block-monomial epoch");
    Check(!trace.orbit_activity_traced,
          gate.name + " avoids telemetry-only payload reads");
    Check(trace.data_motion ==
              sparseq::DataMotionKind::kMetadataProgramAppend,
          gate.name + " appends to the deferred metadata program");
    Check(trace.payload_stationary && trace.payload_traffic_exact &&
              trace.payload_bytes_read == 0U &&
              trace.payload_bytes_written == 0U,
          gate.name + " proves exact zero amplitude-payload traffic");
    Check(trace.metadata_program_actions_pending == gate_index + 1U,
          gate.name + " records the pending metadata-program depth");
    Check(lazy.ExportState() == lazy_cpu.ExportState(),
          gate.name + " lazy phase/directory state exports exactly");
  }
  Check(lazy.Amplitude(1U) == lazy_cpu.Amplitude(1U),
        "point lookup remains exact while the dense directory is stale");
  lazy.ApplyGate(H(4U));
  lazy_cpu.ApplyGate(H(4U));
  const sparseq::GateTrace& mixing_boundary =
      lazy.stats().gate_traces.back();
  Check(mixing_boundary.support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "mixing gate forces a sound lazy-epoch materialization");
  Check(mixing_boundary.metadata_program_flushed &&
            mixing_boundary.metadata_program_actions_flushed ==
                lazy_epoch.size(),
        "mixing boundary accounts for the complete metadata-program flush");
  Check(RelativeL2(lazy.ExportState(), lazy_cpu.ExportState()) <= 1.0e-12,
        "mixing-boundary materialization preserves the exact state");

  BackendConfig bounded_config = lazy_config;
  bounded_config.max_deferred_monomial_actions = 2U;
  bounded_config.gate_trace_reserve = 3U;
  CudaBackend bounded(bounded_config, true);
  DenseBackend bounded_cpu(bounded_config);
  bounded.Initialize(5U);
  bounded_cpu.Initialize(5U);
  bounded.ImportState(lazy_state);
  bounded_cpu.ImportState(lazy_state);
  const std::vector<Gate> bounded_epoch = {S(4U), X(3U), Y(4U)};
  for (const Gate& gate : bounded_epoch) {
    bounded.ApplyGate(gate);
    bounded_cpu.ApplyGate(gate);
  }
  const sparseq::GateTrace& forced_boundary =
      bounded.stats().gate_traces.back();
  Check(forced_boundary.metadata_program_flushed &&
            forced_boundary.metadata_program_actions_flushed == 2U &&
            forced_boundary.metadata_program_actions_pending == 1U,
        "deferred action cap forces a bounded metadata-program boundary");
  Check(forced_boundary.metadata_bytes_read > 0U &&
            forced_boundary.metadata_bytes_written >
                sizeof(std::uint64_t),
        "forced metadata boundary reports its logical traffic");
  Check(bounded.ExportState() == bounded_cpu.ExportState(),
        "cap-triggered boundary preserves the exact logical state");
  const double timed_before_finalize = bounded.stats().total_elapsed_ns;
  bounded.Finalize();
  Check(bounded.stats().finalization_actions == 1U &&
            bounded.stats().finalization_elapsed_ns > 0.0 &&
            bounded.stats().total_elapsed_ns > timed_before_finalize,
        "Finalize charges the remaining deferred action to end-to-end time");
  Check(bounded.stats().finalization_metadata_bytes_read > 0U &&
            bounded.stats().finalization_metadata_bytes_written > 0U,
        "Finalize exposes metadata-program traffic");
  Check(bounded.ExportState() == bounded_cpu.ExportState(),
        "Finalize materializes metadata without changing the exact state");
  const sparseq::BackendStats finalized_stats = bounded.stats();
  bounded.Finalize();
  Check(bounded.stats().finalization_actions ==
            finalized_stats.finalization_actions &&
            bounded.stats().finalization_elapsed_ns ==
                finalized_stats.finalization_elapsed_ns,
        "Finalize is idempotent when no deferred actions remain");

  BackendConfig invalid_deferred_config = lazy_config;
  invalid_deferred_config.max_deferred_monomial_actions = 0U;
  CheckThrows<std::invalid_argument>(
      [&invalid_deferred_config] {
        CudaBackend invalid(invalid_deferred_config, true);
        static_cast<void>(invalid.name());
      },
      "zero deferred-action cap is rejected");
}

void TestZeroEstimatorTelemetryIsCostOnly() {
  BackendConfig disabled_config;
  disabled_config.precision = Precision::kFp64;
  disabled_config.block_bits = 2U;
  disabled_config.trace_nonzero_amplitudes = true;
  disabled_config.gate_trace_reserve = 3U;
  Check(!disabled_config.enable_zero_estimator_shadow,
        "zero estimator remains disabled unless explicitly requested");

  BackendConfig enabled_config = disabled_config;
  enabled_config.enable_zero_estimator_shadow = true;

  CudaBackend disabled(disabled_config, true);
  CudaBackend enabled(enabled_config, true);
  DenseBackend reference(disabled_config);
  disabled.Initialize(6U);
  enabled.Initialize(6U);
  reference.Initialize(6U);

  // The first H expands one exact input block to two candidates. X is a
  // certified signed-monomial metadata operation and must not train the
  // estimator. The second H cancels one of the two candidates exactly.
  const std::vector<Gate> gates = {H(4U), X(5U), H(4U)};
  for (const Gate& gate : gates) {
    disabled.ApplyGate(gate);
    enabled.ApplyGate(gate);
    reference.ApplyGate(gate);
  }

  const auto& disabled_traces = disabled.stats().gate_traces;
  Check(disabled_traces.size() == gates.size(),
        "estimator-off execution emits every gate trace");
  for (const sparseq::GateTrace& trace : disabled_traces) {
    Check(trace.estimator_authority ==
                  sparseq::EstimatorAuthority::kDisabled &&
              !trace.zero_estimator_prediction_valid &&
              !trace.zero_estimator_observation_valid &&
              trace.zero_estimator_observations == 0U &&
              trace.zero_estimator_elapsed_ns == 0.0,
          "estimator-off trace cannot claim learned authority or evidence");
  }
  Check(disabled_traces.front().candidate_blocks == 2U &&
            disabled_traces.front().input_active_blocks == 1U,
        "candidate and input support telemetry exists independently of the "
        "estimator");

  const auto& traces = enabled.stats().gate_traces;
  Check(traces.size() == gates.size(),
        "estimator-on execution emits every gate trace");
  const sparseq::GateTrace& expansion = traces[0];
  Check(expansion.support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "generic mixing retains exact post-gate support authority");
  Check(expansion.estimator_authority ==
                sparseq::EstimatorAuthority::kCostOnly &&
            expansion.zero_estimator_prediction_valid &&
            expansion.zero_estimator_observation_valid,
        "generic mixing exposes a cost-only prediction and exact observation");
  Check(expansion.candidate_blocks == 2U &&
            expansion.input_active_blocks == 1U &&
            expansion.active_blocks == 2U,
        "expansion trace identifies input, candidate, and output support");
  Check(expansion.predicted_candidate_zero_block_ratio >= 0.0 &&
            expansion.predicted_candidate_zero_block_ratio <= 1.0 &&
            expansion.observed_candidate_zero_block_ratio == 0.0 &&
            expansion.estimator_model_maturity >= 0.0 &&
            expansion.estimator_model_maturity <= 1.0 &&
            expansion.zero_estimator_elapsed_ns >= 0.0 &&
            expansion.zero_estimator_observations == 0U,
        "first estimator trace reports bounded cold-start telemetry");
  Check(std::abs(expansion.predicted_candidate_zero_block_ratio -
                 expansion.observed_candidate_zero_block_ratio) > 1.0e-3,
        "a wrong cold-start prediction is observable but nonsemantic");

  const sparseq::GateTrace& certified = traces[1];
  Check(certified.support_proof ==
                sparseq::SupportProofKind::kExternalBlockMonomial &&
            certified.estimator_authority ==
                sparseq::EstimatorAuthority::kDisabled &&
            !certified.zero_estimator_prediction_valid &&
            !certified.zero_estimator_observation_valid &&
            certified.candidate_blocks == 0U,
        "certified signed-monomial path neither invokes nor trains estimator");

  const sparseq::GateTrace& cancellation = traces[2];
  Check(cancellation.support_proof ==
                sparseq::SupportProofKind::kPostGateExactReduction &&
            cancellation.estimator_authority ==
                sparseq::EstimatorAuthority::kCostOnly &&
            cancellation.zero_estimator_prediction_valid &&
            cancellation.zero_estimator_observation_valid,
        "post-monomial mixing resumes shadow estimation under exact authority");
  Check(cancellation.input_active_blocks == 2U &&
            cancellation.candidate_blocks == 2U &&
            cancellation.active_blocks == 1U &&
            cancellation.observed_candidate_zero_block_ratio == 0.5,
        "exact cancellation produces the expected zero-candidate ratio");
  Check(cancellation.zero_estimator_observations == 1U,
        "certified monomial did not increment estimator training count");
  Check(cancellation.predicted_candidate_zero_block_ratio >= 0.0 &&
            cancellation.predicted_candidate_zero_block_ratio <= 1.0 &&
            cancellation.estimator_model_maturity >= 0.0 &&
            cancellation.estimator_model_maturity <= 1.0,
        "trained estimator telemetry remains bounded");

  const std::vector<std::complex<double>> enabled_state =
      enabled.ExportState();
  const std::vector<std::complex<double>> disabled_state =
      disabled.ExportState();
  Check(enabled_state == disabled_state,
        "estimator predictions cannot alter the exact CUDA sparse state");
  Check(RelativeL2(enabled_state, reference.ExportState()) <= 1.0e-12,
        "estimator-on execution matches the dense semantic oracle");
}

void TestDeferredMetadataProgramStateTransitions() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.gate_trace_reserve = 16U;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  initial[1U] = {0.25, -0.5};
  initial[9U] = {-0.75, 0.125};
  initial[18U] = {0.375, 0.25};
  initial[41U] = {-0.125, -0.625};

  {
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    const std::vector<Gate> gates = {
        X(3U),
        X(4U, {{3U, true}}),
        Y(5U, {{3U, false}}),
    };
    for (const Gate& gate : gates) {
      sparse.ApplyGate(gate);
      cpu.ApplyGate(gate);
    }
    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    Check(trace.metadata_program_actions_pending == gates.size() &&
              !trace.metadata_program_flushed,
          "later positive/negative controls remain in one moved-target "
          "metadata program");
    Check(sparse.ExportState() == cpu.ExportState(),
          "moved target bits feed later positive/negative controls exactly");
  }

  {
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    const std::vector<Gate> gates = {
        S(5U),
        Swap(3U, 5U),
        S(3U),
    };
    for (const Gate& gate : gates) {
      sparse.ApplyGate(gate);
      cpu.ApplyGate(gate);
    }
    Check(sparse.stats().gate_traces.back()
                  .metadata_program_actions_pending == gates.size(),
          "phase-permutation-phase remains a deferred metadata program");
    Check(sparse.ExportState() == cpu.ExportState(),
          "phase-permutation-phase composition follows logical payloads "
          "exactly");
  }

  {
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    sparse.ApplyGate(S(5U));
    cpu.ApplyGate(S(5U));
    sparse.ApplyGate(X(4U));
    cpu.ApplyGate(X(4U));
    sparse.ApplyGate(X(0U));
    cpu.ApplyGate(X(0U));
    const sparseq::GateTrace& signed_boundary =
        sparse.stats().gate_traces.back();
    Check(signed_boundary.support_proof ==
              sparseq::SupportProofKind::kSignedPermutation &&
              signed_boundary.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadDeferredFrame &&
              !signed_boundary.metadata_program_flushed &&
              signed_boundary.metadata_program_actions_pending == 2U &&
              !signed_boundary.phase_frame_materialized,
          "internal signed gate commutes with the complete deferred "
          "coordinate frame");
    Check(sparse.ExportState() == cpu.ExportState(),
          "pending-to-internal-signed boundary is exact");

    sparse.ApplyGate(Y(3U));
    cpu.ApplyGate(Y(3U));
    sparse.ApplyGate(H(1U));
    cpu.ApplyGate(H(1U));
    const sparseq::GateTrace& generic_boundary =
        sparse.stats().gate_traces.back();
    Check(generic_boundary.support_proof ==
              sparseq::SupportProofKind::kPostGateExactReduction &&
              generic_boundary.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadDeferredFrame &&
              !generic_boundary.metadata_program_flushed &&
              generic_boundary.metadata_program_actions_pending == 3U &&
              !generic_boundary.phase_frame_materialized,
          "internal generic gate preserves the pending affine/phase "
          "coordinate frame");
    Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
          "pending-to-internal-generic boundary matches the dense oracle");

    sparse.ApplyGate(HadamardPair(0U, 1U));
    cpu.ApplyGate(HadamardPair(0U, 1U));
    const sparseq::GateTrace& two_target_internal =
        sparse.stats().gate_traces.back();
    Check(two_target_internal.support_proof ==
              sparseq::SupportProofKind::kPostGateExactReduction &&
              two_target_internal.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadDeferredFrame &&
              two_target_internal.metadata_program_actions_pending == 3U &&
              !two_target_internal.phase_frame_materialized,
          "two-target block-local mixing preserves the deferred coordinate "
          "frame");
    Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
          "phase frame survives two-target block-local mixing");

    sparse.ApplyGate(H(5U));
    cpu.ApplyGate(H(5U));
    const sparseq::GateTrace& external_boundary =
        sparse.stats().gate_traces.back();
    Check(external_boundary.support_proof ==
              sparseq::SupportProofKind::kPostGateExactReduction &&
              external_boundary.metadata_program_flushed &&
              external_boundary.metadata_program_actions_flushed == 3U &&
              external_boundary.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
              !external_boundary.phase_frame_materialized,
          "external mixing fuses relative-phase reconciliation into its "
          "orbit kernel");
    Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
          "retained phase frame materializes exactly at external mixing");
  }

  {
    BackendConfig forced_materialization = config;
    forced_materialization.enable_block_phase_frame = false;
    CudaBackend sparse(forced_materialization, true);
    DenseBackend cpu(forced_materialization);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    sparse.ApplyGate(S(5U));
    cpu.ApplyGate(S(5U));
    sparse.ApplyGate(H(1U));
    cpu.ApplyGate(H(1U));
    const sparseq::GateTrace& boundary =
        sparse.stats().gate_traces.back();
    Check(boundary.metadata_program_flushed &&
              boundary.phase_frame_materialized &&
              boundary.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadKernel,
          "block-phase-frame ablation forces the legacy payload "
          "materialization boundary");
    Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
          "forced block-phase materialization remains exact");
  }

  {
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    const std::vector<Gate> gates = {
        S(5U), Swap(3U, 5U), X(4U, {{3U, true}})};
    for (const Gate& gate : gates) {
      sparse.ApplyGate(gate);
      cpu.ApplyGate(gate);
    }
    const std::uint64_t gates_before = sparse.stats().gates_applied;
    const std::uint64_t finalization_before =
        sparse.stats().finalization_actions;
    const std::vector<std::uint64_t> sparse_samples =
        sparse.Sample(512U, 0x5eedU);
    const std::vector<std::uint64_t> cpu_samples =
        cpu.Sample(512U, 0x5eedU);
    Check(sparse_samples == cpu_samples,
          "sampling interprets a pending metadata program exactly");
    Check(sparse.stats().gates_applied == gates_before &&
              sparse.stats().finalization_actions == finalization_before &&
              sparse.stats().gate_traces.back()
                      .metadata_program_actions_pending == gates.size(),
          "sampling is logically exact without mutating pending-program "
          "statistics");
  }

  {
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);
    sparse.ImportState(initial);
    cpu.ImportState(initial);
    sparse.ApplyGate(S(5U));
    cpu.ApplyGate(S(5U));
    sparse.ApplyGate(X(4U));
    cpu.ApplyGate(X(4U));
    Check(sparse.stats().gate_traces.back()
                  .metadata_program_actions_pending == 2U,
          "import-reset scenario starts with pending actions");

    std::vector<std::complex<double>> replacement(64U, {0.0, 0.0});
    replacement[2U] = {0.5, 0.25};
    replacement[35U] = {-0.125, 0.75};
    sparse.ImportState(replacement);
    cpu.ImportState(replacement);
    Check(sparse.stats().gates_applied == 0U &&
              sparse.stats().gate_traces.empty() &&
              sparse.stats().finalization_actions == 0U,
          "ImportState clears pending-program and accounting state");
    Check(sparse.ExportState() == cpu.ExportState(),
          "ImportState replaces rather than composes with pending metadata");
    sparse.ApplyGate(Y(5U));
    cpu.ApplyGate(Y(5U));
    Check(sparse.stats().gate_traces.back()
                  .metadata_program_actions_pending == 1U &&
              sparse.ExportState() == cpu.ExportState(),
          "post-import metadata epoch starts from the replacement state");
  }

  {
    CudaBackend move_source(config, true);
    DenseBackend move_cpu(config);
    move_source.Initialize(6U);
    move_cpu.Initialize(6U);
    move_source.ImportState(initial);
    move_cpu.ImportState(initial);
    for (const Gate& gate : {S(5U), X(4U), Swap(3U, 5U)}) {
      move_source.ApplyGate(gate);
      move_cpu.ApplyGate(gate);
    }
    CudaBackend move_destination(std::move(move_source));
    Check(move_destination.stats().gate_traces.back()
                  .metadata_program_actions_pending == 3U &&
              move_destination.ExportState() == move_cpu.ExportState(),
          "move construction preserves a pending metadata program");
    CheckThrows<std::logic_error>(
        [&move_source] { static_cast<void>(move_source.Sample(1U, 7U)); },
        "pending move-construction source rejects state access");
    move_destination.ApplyGate(Y(3U));
    move_cpu.ApplyGate(Y(3U));
    Check(move_destination.ExportState() == move_cpu.ExportState(),
          "move-constructed pending program remains appendable");

    CudaBackend assignment_source(config, true);
    DenseBackend assignment_cpu(config);
    assignment_source.Initialize(6U);
    assignment_cpu.Initialize(6U);
    assignment_source.ImportState(initial);
    assignment_cpu.ImportState(initial);
    for (const Gate& gate : {Y(5U), X(3U, {{4U, false}})}) {
      assignment_source.ApplyGate(gate);
      assignment_cpu.ApplyGate(gate);
    }
    CudaBackend assignment_destination(config, true);
    assignment_destination.Initialize(6U);
    assignment_destination.ApplyGate(S(4U));
    assignment_destination = std::move(assignment_source);
    Check(assignment_destination.stats().gate_traces.back()
                  .metadata_program_actions_pending == 2U &&
              assignment_destination.ExportState() ==
                  assignment_cpu.ExportState(),
          "move assignment replaces its old state with a pending program");
    CheckThrows<std::logic_error>(
        [&assignment_source] { assignment_source.Finalize(); },
        "pending move-assignment source rejects finalization");
    assignment_destination.ApplyGate(S(3U));
    assignment_cpu.ApplyGate(S(3U));
    Check(assignment_destination.ExportState() ==
              assignment_cpu.ExportState(),
          "move-assigned pending program remains appendable");
  }
}

void TestFusedPhaseAwareMixing() {
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    const double tolerance =
        precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
    BackendConfig config;
    config.precision = precision;
    config.block_bits = 2U;
    config.trace_orbit_activity = false;
    config.trace_nonzero_amplitudes = false;
    config.enable_deferred_monomial_epoch = true;
    config.enable_block_phase_frame = true;
    config.gate_trace_reserve = 8U;

    {
      CudaBackend sparse(config, true);
      DenseBackend dense(config);
      sparse.Initialize(5U);
      dense.Initialize(5U);
      const double scale = 1.0 / std::sqrt(2.0);
      std::vector<std::complex<double>> state(32U, {0.0, 0.0});
      state[0U] = {scale, 0.0};
      state[8U] = {scale, 0.0};
      sparse.ImportState(state);
      dense.ImportState(state);
      sparse.ApplyGate(Z(3U));
      dense.ApplyGate(Z(3U));
      sparse.ApplyGate(H(3U));
      dense.ApplyGate(H(3U));
      const sparseq::GateTrace& trace =
          sparse.stats().gate_traces.back();
      Check(trace.data_motion ==
                    sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
                trace.metadata_program_actions_flushed == 1U &&
                !trace.phase_frame_materialized &&
                trace.active_blocks == 1U,
            "fused external H preserves exact phase cancellation and "
            "reclaims its zero output block");
      Check(RelativeL2(sparse.ExportState(), dense.ExportState()) <=
                tolerance,
            "fused +1/-1 external phase cancellation matches dense");

      BackendConfig eager_config = config;
      eager_config.enable_block_phase_frame = false;
      CudaBackend eager(eager_config, true);
      DenseBackend eager_dense(eager_config);
      eager.Initialize(5U);
      eager_dense.Initialize(5U);
      eager.ImportState(state);
      eager_dense.ImportState(state);
      eager.ApplyGate(Z(3U));
      eager_dense.ApplyGate(Z(3U));
      eager.ApplyGate(H(3U));
      eager_dense.ApplyGate(H(3U));
      const sparseq::GateTrace& eager_trace =
          eager.stats().gate_traces.back();
      Check(eager_trace.phase_frame_materialized &&
                eager_trace.data_motion ==
                    sparseq::DataMotionKind::kSparsePayloadKernel,
            "external phase-frame ablation restores the standalone eager "
            "materialization pass");
      Check(RelativeL2(eager.ExportState(), eager_dense.ExportState()) <=
                tolerance,
            "eager external phase materialization remains an exact ablation");
    }

    {
      CudaBackend sparse(config, true);
      DenseBackend dense(config);
      sparse.Initialize(5U);
      dense.Initialize(5U);
      std::vector<std::complex<double>> state(32U, {0.0, 0.0});
      state[0U] = {0.5, 0.0};
      state[1U] = {0.5, 0.0};
      state[8U] = {0.5, 0.0};
      state[9U] = {0.5, 0.0};
      sparse.ImportState(state);
      dense.ImportState(state);
      sparse.ApplyGate(S(3U));
      dense.ApplyGate(S(3U));
      sparse.ApplyGate(H(3U, {{0U, true}}));
      dense.ApplyGate(H(3U, {{0U, true}}));
      const sparseq::GateTrace& controlled =
          sparse.stats().gate_traces.back();
      Check(controlled.data_motion ==
                    sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
                !controlled.phase_frame_materialized,
            "fused phase-aware external gate handles internal-control "
            "identity slices");
      Check(RelativeL2(sparse.ExportState(), dense.ExportState()) <=
                tolerance,
            "fused phase-aware controlled external H matches dense");
    }

    {
      CudaBackend sparse(config, true);
      DenseBackend dense(config);
      sparse.Initialize(5U);
      dense.Initialize(5U);
      std::vector<std::complex<double>> state(32U, {0.0, 0.0});
      state[0U] = {0.5, 0.0};
      state[1U] = {0.5, 0.0};
      state[8U] = {0.5, 0.0};
      state[9U] = {0.5, 0.0};
      sparse.ImportState(state);
      dense.ImportState(state);
      sparse.ApplyGate(S(3U));
      dense.ApplyGate(S(3U));
      sparse.ApplyGate(HadamardPair(0U, 3U));
      dense.ApplyGate(HadamardPair(0U, 3U));
      const sparseq::GateTrace& mixed =
          sparse.stats().gate_traces.back();
      Check(mixed.data_motion ==
                    sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
                !mixed.phase_frame_materialized,
            "fused phase-aware kernel covers mixed internal/external "
            "two-target gates");
      Check(RelativeL2(sparse.ExportState(), dense.ExportState()) <=
                tolerance,
            "fused phase-aware mixed-target gate matches dense");
    }

    {
      CudaBackend sparse(config, true);
      DenseBackend dense(config);
      sparse.Initialize(6U);
      dense.Initialize(6U);
      std::vector<std::complex<double>> state(64U, {0.0, 0.0});
      state[0U] = {0.5, 0.0};
      state[8U] = {0.5, 0.0};
      state[16U] = {0.5, 0.0};
      state[24U] = {0.5, 0.0};
      sparse.ImportState(state);
      dense.ImportState(state);
      sparse.ApplyGate(S(3U));
      dense.ApplyGate(S(3U));
      sparse.ApplyGate(Z(4U));
      dense.ApplyGate(Z(4U));
      sparse.ApplyGate(HadamardPair(3U, 4U));
      dense.ApplyGate(HadamardPair(3U, 4U));
      const sparseq::GateTrace& quartet =
          sparse.stats().gate_traces.back();
      Check(quartet.data_motion ==
                    sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
                quartet.metadata_program_actions_flushed == 2U &&
                !quartet.phase_frame_materialized,
            "fused phase-aware quartet consumes all four signed-unit "
            "relative phases");
      Check(RelativeL2(sparse.ExportState(), dense.ExportState()) <=
                tolerance,
            "fused phase-aware two-external-target gate matches dense");
    }
  }
}

void TestActiveIdOrbitPlannerDifferential(Precision precision) {
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  Check(!BackendConfig{}.enable_active_id_orbit_planner,
        "active-ID orbit planner remains an explicit default-off ablation");
  Check(BackendConfig{}.enable_sorted_inverse_publication_fast_path,
        "validated sorted-inverse publication is default-on");
  Check(BackendConfig{}.enable_external_diagonal_support_fast_path,
        "external diagonal support fast path is default-on");

  BackendConfig baseline_config;
  baseline_config.precision = precision;
  baseline_config.block_bits = 2U;
  baseline_config.trace_orbit_activity = false;
  baseline_config.trace_nonzero_amplitudes = false;
  baseline_config.enable_deferred_monomial_epoch = true;
  baseline_config.enable_block_phase_frame = true;
  baseline_config.gate_trace_reserve = 3U;
  BackendConfig planner_config = baseline_config;
  planner_config.enable_active_id_orbit_planner = true;

  struct Fixture {
    std::string label;
    std::vector<std::uint64_t> logical_blocks;
    bool exact_phase_cancellation{};
  };
  const std::vector<Fixture> fixtures = {
      {"empty", {}, false},
      {"one-sided", {0U, 2U, 4U, 6U, 7U}, false},
      {"paired", {0U, 2U, 5U, 8U, 10U, 13U}, false},
      {"scattered", {0U, 2U, 4U, 6U, 10U, 15U}, false},
      {"full",
       {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U,
        8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U},
       false},
      {"exact-cancellation", {0U, 8U}, true},
  };

  const std::vector<std::pair<std::string, Gate>> scenarios = {
      {"one-external", H(5U)},
      {"mixed", HadamardPair(0U, 5U)},
      {"two-external", HadamardPair(4U, 5U)},
  };
  for (const auto& [label, gate] : scenarios) {
    for (const Fixture& fixture : fixtures) {
      std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
      for (const std::uint64_t logical : fixture.logical_blocks) {
        const std::uint64_t local = (logical * 3U + 1U) & 3U;
        const double real = static_cast<double>(logical + 1U) / 32.0;
        const auto imag_numerator =
            static_cast<std::int32_t>(logical % 5U) - 2;
        const double imag = static_cast<double>(imag_numerator) / 32.0;
        initial[logical * 4U + local] = {real, imag};
      }
      if (fixture.exact_phase_cancellation) {
        const std::complex<double> lower{0.5, 0.25};
        initial[1U] = lower;
        initial[8U * 4U + 1U] =
            std::complex<double>{0.0, 1.0} * lower;
      }

      CudaBackend baseline(baseline_config, true);
      CudaBackend planner(planner_config, true);
      DenseBackend oracle(baseline_config);
      baseline.Initialize(6U);
      planner.Initialize(6U);
      oracle.Initialize(6U);
      baseline.ImportState(initial);
      planner.ImportState(initial);
      oracle.ImportState(initial);

      // X makes physical-slot order differ from logical-ID order. S then
      // leaves signed phases in the block frame, so the generic boundary
      // checks canonical owner election and phase-aware descriptors together.
      for (const Gate& operation : {X(4U), S(5U), gate}) {
        baseline.ApplyGate(operation);
        planner.ApplyGate(operation);
        oracle.ApplyGate(operation);
      }

      const std::string scenario =
          std::string(sparseq::ToString(precision)) + ' ' + label + ' ' +
          fixture.label;
      const std::vector<std::complex<double>> baseline_state =
          baseline.ExportState();
      const std::vector<std::complex<double>> planner_state =
          planner.ExportState();
      const std::vector<std::complex<double>> oracle_state =
          oracle.ExportState();
      Check(RelativeL2(baseline_state, oracle_state) <= tolerance,
            scenario + " logical-domain planner matches the dense oracle");
      Check(RelativeL2(planner_state, oracle_state) <= tolerance,
            scenario + " active-ID planner matches the dense oracle");
      Check(RelativeL2(planner_state, baseline_state) <= tolerance,
            scenario + " planner on/off states are differential-equivalent");

      const sparseq::GateTrace& baseline_trace =
          baseline.stats().gate_traces.back();
      const sparseq::GateTrace& planner_trace =
          planner.stats().gate_traces.back();
      Check(baseline_trace.candidate_orbits ==
                    planner_trace.candidate_orbits &&
                baseline_trace.eligible_orbits ==
                    planner_trace.eligible_orbits &&
                baseline_trace.skipped_zero_orbits ==
                    planner_trace.skipped_zero_orbits &&
                baseline_trace.active_blocks == planner_trace.active_blocks,
            scenario + " planner on/off preserves exact orbit accounting");
      Check(baseline_trace.metadata_program_flushed &&
                planner_trace.metadata_program_flushed &&
                baseline_trace.metadata_program_actions_flushed == 2U &&
                planner_trace.metadata_program_actions_flushed == 2U &&
                !baseline_trace.phase_frame_materialized &&
                !planner_trace.phase_frame_materialized,
            scenario + " planner on/off consumes the same fused phase frame");
      Check(baseline_trace.directory_materialized &&
                !planner_trace.directory_materialized,
            scenario +
                " sorted active-ID lookup avoids the stale dense-directory "
                "materialization used by the logical-domain baseline");
      if (fixture.exact_phase_cancellation) {
        const std::uint64_t expected_active_blocks =
            label == "two-external" ? 2U : 1U;
        Check(baseline_trace.active_blocks == expected_active_blocks &&
                  planner_trace.active_blocks == expected_active_blocks,
              scenario +
                  " compacts the analytically exact cancelled outputs");
      }
    }
  }
}

void TestSortedInversePublicationAblation() {
  BackendConfig fast_config;
  fast_config.precision = Precision::kFp64;
  fast_config.block_bits = 2U;
  fast_config.trace_orbit_activity = false;
  fast_config.trace_nonzero_amplitudes = false;
  fast_config.enable_deferred_monomial_epoch = false;
  fast_config.enable_active_id_orbit_planner = true;
  fast_config.enable_external_all_active_direct_commit = false;
  fast_config.enable_sorted_inverse_publication_fast_path = true;
  fast_config.gate_trace_reserve = 1U;
  BackendConfig radix_config = fast_config;
  radix_config.enable_sorted_inverse_publication_fast_path = false;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  for (const std::uint64_t logical : {0U, 2U, 5U, 7U, 10U, 15U}) {
    const std::uint64_t local = (logical * 3U + 1U) & 3U;
    initial[logical * 4U + local] = {
        static_cast<double>(logical + 1U) / 32.0,
        static_cast<double>(static_cast<std::int32_t>(logical % 5U) - 2) /
            64.0};
  }

  CudaBackend fast(fast_config, true);
  CudaBackend radix(radix_config, true);
  DenseBackend oracle(fast_config);
  fast.Initialize(6U);
  radix.Initialize(6U);
  oracle.Initialize(6U);
  fast.ImportState(initial);
  radix.ImportState(initial);
  oracle.ImportState(initial);
  fast.ApplyGate(H(5U));
  radix.ApplyGate(H(5U));
  oracle.ApplyGate(H(5U));

  const sparseq::GateTrace& fast_trace =
      fast.stats().gate_traces.back();
  const sparseq::GateTrace& radix_trace =
      radix.stats().gate_traces.back();
  Check(fast_trace.sparse_inverse_radix_sort_builds == 0U &&
            fast_trace.sparse_inverse_sorted_validation_builds == 1U &&
            fast.stats().sparse_inverse_radix_sort_builds == 0U &&
            fast.stats().sparse_inverse_sorted_validation_builds == 1U,
        "proven canonical compaction publishes one validated inverse "
        "without a redundant radix sort");
  Check(radix_trace.sparse_inverse_radix_sort_builds == 1U &&
            radix_trace.sparse_inverse_sorted_validation_builds == 0U &&
            radix.stats().sparse_inverse_radix_sort_builds == 1U &&
            radix.stats().sparse_inverse_sorted_validation_builds == 0U,
        "same-binary fast-path-off ablation retains one generic radix sort");
  Check(fast.ExportPhysicalLogicalIdsForTesting() ==
            radix.ExportPhysicalLogicalIdsForTesting(),
        "sorted-publication A/B preserves deterministic physical layout");
  Check(RelativeL2(fast.ExportState(), radix.ExportState()) <= 1.0e-12 &&
            RelativeL2(fast.ExportState(), oracle.ExportState()) <= 1.0e-12,
        "sorted-publication A/B preserves exact state semantics");
}

void TestPlannerExternalAllActiveDirectCommit() {
  BackendConfig direct_config;
  direct_config.precision = Precision::kFp64;
  direct_config.block_bits = 2U;
  direct_config.trace_orbit_activity = false;
  direct_config.trace_nonzero_amplitudes = false;
  direct_config.enable_deferred_monomial_epoch = false;
  direct_config.enable_active_id_orbit_planner = true;
  direct_config.enable_external_all_active_direct_commit = true;
  direct_config.enable_sorted_inverse_publication_fast_path = true;
  direct_config.gate_trace_reserve = 2U;
  BackendConfig compact_config = direct_config;
  compact_config.enable_external_all_active_direct_commit = false;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  initial[0U] = {0.75, 0.125};
  initial[4U] = {-0.25, 0.5};
  struct Scenario {
    std::string label;
    Gate gate;
    std::vector<std::uint64_t> expected_logical;
  };
  const std::vector<Scenario> scenarios = {
      {"one-external-target", H(4U), {0U, 1U, 4U, 5U}},
      {"two-external-targets",
       HadamardPair(4U, 5U),
       {0U, 1U, 4U, 5U, 8U, 9U, 12U, 13U}},
  };
  for (const Scenario& scenario : scenarios) {
    CudaBackend direct(direct_config, true);
    CudaBackend compact(compact_config, true);
    DenseBackend oracle(direct_config);
    direct.Initialize(6U);
    compact.Initialize(6U);
    oracle.Initialize(6U);
    direct.ImportState(initial);
    compact.ImportState(initial);
    oracle.ImportState(initial);
    direct.ApplyGate(scenario.gate);
    compact.ApplyGate(scenario.gate);
    oracle.ApplyGate(scenario.gate);

    const sparseq::GateTrace& direct_trace =
        direct.stats().gate_traces.back();
    const sparseq::GateTrace& compact_trace =
        compact.stats().gate_traces.back();
    Check(direct_trace.candidate_blocks ==
                  scenario.expected_logical.size() &&
              direct_trace.active_blocks ==
                  scenario.expected_logical.size() &&
              direct_trace.structural_zero_decisions == 0U &&
              direct_trace.structural_false_zero_events == 0U &&
              direct_trace.structural_zero_authority ==
                  sparseq::StructuralZeroAuthority::
                      kExactCandidatePayloadWitness,
          scenario.label +
              " direct publication retains exact all-active authority");
    Check(direct_trace.sparse_inverse_radix_sort_builds == 1U &&
              direct_trace.sparse_inverse_sorted_validation_builds == 0U &&
              direct_trace.external_all_active_direct_commits == 1U &&
              direct.stats().sparse_inverse_radix_sort_builds == 1U &&
              direct.stats()
                      .sparse_inverse_sorted_validation_builds == 0U &&
              direct.stats().external_all_active_direct_commits == 1U,
          scenario.label +
              " direct publication builds one generic sparse inverse");
    Check(compact_trace.sparse_inverse_radix_sort_builds == 0U &&
              compact_trace.sparse_inverse_sorted_validation_builds == 1U &&
              compact_trace.external_all_active_direct_commits == 0U &&
              compact.stats().external_all_active_direct_commits == 0U,
          scenario.label +
              " toggle-off ablation retains sorted full compaction");
    Check(direct_trace.data_motion ==
                  sparseq::DataMotionKind::kSparsePayloadKernel &&
              !direct_trace.directory_materialized &&
              direct.DenseDirectoryBytesForTesting() == 0U,
          scenario.label +
              " direct publication retains sparse payload and no O(L) "
              "directory");

    std::vector<std::uint64_t> direct_layout =
        direct.ExportPhysicalLogicalIdsForTesting();
    const std::vector<std::uint64_t> compact_layout =
        compact.ExportPhysicalLogicalIdsForTesting();
    Check(!std::is_sorted(direct_layout.begin(), direct_layout.end()),
          scenario.label +
              " direct publication retains unsorted candidate slot order");
    std::sort(direct_layout.begin(), direct_layout.end());
    Check(direct_layout == scenario.expected_logical &&
              compact_layout == scenario.expected_logical,
          scenario.label +
              " direct and compact paths publish the same logical support");
    Check(RelativeL2(direct.ExportState(), oracle.ExportState()) <=
                  1.0e-12 &&
              RelativeL2(compact.ExportState(), oracle.ExportState()) <=
                  1.0e-12,
          scenario.label +
              " direct and compact paths match the dense oracle");
    Check(direct.stats().peak_allocated_bytes <
              compact.stats().peak_allocated_bytes,
          scenario.label +
              " direct publication lowers exact gate peak allocation");
  }

  // H followed by H creates one exact-zero candidate. Even with the direct
  // shortcut enabled, the second gate must fall through to deterministic
  // compaction. Inject one additional false proposal and require the
  // independent exact witness to veto it.
  std::vector<std::complex<double>> basis_state(64U, {0.0, 0.0});
  basis_state[0U] = {1.0, 0.0};
  CudaBackend partial(direct_config, true);
  DenseBackend partial_oracle(direct_config);
  partial.Initialize(6U);
  partial_oracle.Initialize(6U);
  partial.ImportState(basis_state);
  partial_oracle.ImportState(basis_state);
  partial.ApplyGate(H(4U));
  partial_oracle.ApplyGate(H(4U));
  Check(partial.stats().gate_traces.back()
                .sparse_inverse_radix_sort_builds == 1U &&
            partial.stats().gate_traces.back()
                    .sparse_inverse_sorted_validation_builds == 0U &&
            partial.stats().gate_traces.back()
                    .external_all_active_direct_commits == 1U,
        "planner first H uses external all-active direct publication");
  CudaBackend::SetStructuralZeroMisclassificationForTesting(true);
  try {
    partial.ApplyGate(H(4U));
  } catch (...) {
    CudaBackend::SetStructuralZeroMisclassificationForTesting(false);
    throw;
  }
  CudaBackend::SetStructuralZeroMisclassificationForTesting(false);
  partial_oracle.ApplyGate(H(4U));
  const sparseq::GateTrace& partial_trace =
      partial.stats().gate_traces.back();
  Check(partial_trace.candidate_blocks == 2U &&
            partial_trace.active_blocks == 1U &&
            partial_trace.structural_zero_decisions == 2U &&
            partial_trace.structural_false_zero_events == 1U &&
            partial_trace.sparse_inverse_radix_sort_builds == 0U &&
            partial_trace.sparse_inverse_sorted_validation_builds == 1U &&
            partial_trace.external_all_active_direct_commits == 0U &&
            partial.stats().external_all_active_direct_commits == 1U,
        "partial-zero output falls back to audited deterministic compaction");
  Check(RelativeL2(partial.ExportState(),
                   partial_oracle.ExportState()) <= 1.0e-12 &&
            partial.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{0U},
        "partial-zero fallback preserves exact state and support");

  // Preserve a nontrivial signed-unit block phase across direct publication,
  // then consume it through the partial-zero fallback.
  BackendConfig phase_config = direct_config;
  phase_config.enable_deferred_monomial_epoch = true;
  phase_config.enable_block_phase_frame = true;
  phase_config.gate_trace_reserve = 3U;
  std::vector<std::complex<double>> phased_state(64U, {0.0, 0.0});
  phased_state[32U] = {1.0, 0.0};
  CudaBackend phased(phase_config, true);
  DenseBackend phased_oracle(phase_config);
  phased.Initialize(6U);
  phased_oracle.Initialize(6U);
  phased.ImportState(phased_state);
  phased_oracle.ImportState(phased_state);
  phased.ApplyGate(S(5U));
  phased_oracle.ApplyGate(S(5U));
  phased.ApplyGate(H(5U));
  phased_oracle.ApplyGate(H(5U));
  const sparseq::GateTrace& phase_direct_trace =
      phased.stats().gate_traces.back();
  Check(phase_direct_trace.metadata_program_actions_flushed == 1U &&
            phase_direct_trace.data_motion ==
                sparseq::DataMotionKind::kSparsePayloadPhaseFrame &&
            !phase_direct_trace.phase_frame_materialized &&
            phase_direct_trace.sparse_inverse_radix_sort_builds == 2U &&
            phase_direct_trace
                    .sparse_inverse_sorted_validation_builds == 0U &&
            phase_direct_trace.external_all_active_direct_commits == 1U,
        "planner direct publication preserves the signed-unit phase frame");
  phased.ApplyGate(H(5U));
  phased_oracle.ApplyGate(H(5U));
  Check(RelativeL2(phased.ExportState(),
                   phased_oracle.ExportState()) <= 1.0e-12 &&
            !phased.stats().gate_traces.back().phase_frame_materialized &&
            phased.stats().gate_traces.back()
                    .external_all_active_direct_commits == 0U &&
            phased.stats().external_all_active_direct_commits == 1U,
        "phase-aware direct and fallback paths compose exactly");

  // Fail the direct path while its generic inverse is being built. The old
  // payload, layout, counters, and peak must remain committed and retryable.
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
  CudaBackend rollback(direct_config, true);
  DenseBackend rollback_oracle(direct_config);
  rollback.Initialize(6U);
  rollback_oracle.Initialize(6U);
  rollback.ImportState(initial);
  rollback_oracle.ImportState(initial);
  const std::vector<std::complex<double>> state_before =
      rollback.ExportState();
  const std::vector<std::uint64_t> layout_before =
      rollback.ExportPhysicalLogicalIdsForTesting();
  const std::uint64_t peak_before = rollback.stats().peak_allocated_bytes;
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(0);
  bool inverse_failure_observed = false;
  try {
    rollback.ApplyGate(H(4U));
  } catch (const std::bad_alloc&) {
    inverse_failure_observed = true;
  } catch (...) {
    CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
    throw;
  }
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
  Check(inverse_failure_observed,
        "planner direct publication exposes inverse allocation failure");
  Check(rollback.ExportState() == state_before &&
            rollback.ExportPhysicalLogicalIdsForTesting() == layout_before &&
            rollback.stats().gates_applied == 0U &&
            rollback.stats().sparse_inverse_radix_sort_builds == 0U &&
            rollback.stats().sparse_inverse_sorted_validation_builds == 0U &&
            rollback.stats().external_all_active_direct_commits == 0U &&
            rollback.stats().peak_allocated_bytes == peak_before &&
            rollback.DenseDirectoryBytesForTesting() == 0U,
        "planner direct publication failure rolls back the full generation");
  rollback.ApplyGate(H(4U));
  rollback_oracle.ApplyGate(H(4U));
  Check(RelativeL2(rollback.ExportState(),
                   rollback_oracle.ExportState()) <= 1.0e-12 &&
            rollback.stats().gate_traces.back()
                    .sparse_inverse_radix_sort_builds == 1U &&
            rollback.stats().gate_traces.back()
                    .external_all_active_direct_commits == 1U &&
            rollback.stats().external_all_active_direct_commits == 1U,
        "planner direct publication retry commits exactly once");

  // The direct path must remain active-cardinality bounded at the q=62
  // logical-universe boundary, while H^2 still takes the partial-zero path.
  BackendConfig q62_config = direct_config;
  q62_config.block_bits = 12U;
  q62_config.gate_trace_reserve = 2U;
  CudaBackend q62(q62_config, true);
  q62.Initialize(62U);
  constexpr std::uint64_t high_index = std::uint64_t{1} << 61U;
  constexpr std::uint64_t q62_capacity_bound = std::uint64_t{1} << 22U;
  const double scale = 1.0 / std::sqrt(2.0);
  q62.ApplyGate(H(61U));
  Check(q62.stats().gate_traces.back().active_blocks == 2U &&
            q62.stats().gate_traces.back()
                    .sparse_inverse_radix_sort_builds == 1U &&
            q62.stats().gate_traces.back()
                    .sparse_inverse_sorted_validation_builds == 0U &&
            q62.stats().gate_traces.back()
                    .external_all_active_direct_commits == 1U &&
            q62.DenseDirectoryBytesForTesting() == 0U &&
            q62.stats().peak_allocated_bytes < q62_capacity_bound &&
            std::abs(q62.Amplitude(high_index) -
                     std::complex<double>{scale, 0.0}) <= 1.0e-12,
        "q62 all-active direct publication remains O(A)");
  q62.ApplyGate(H(61U));
  Check(q62.stats().gate_traces.back().active_blocks == 1U &&
            q62.stats().gate_traces.back()
                    .sparse_inverse_radix_sort_builds == 0U &&
            q62.stats().gate_traces.back()
                    .sparse_inverse_sorted_validation_builds == 1U &&
            q62.stats().gate_traces.back()
                    .external_all_active_direct_commits == 0U &&
            q62.stats().external_all_active_direct_commits == 1U &&
            q62.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{0U} &&
            q62.stats().peak_allocated_bytes < q62_capacity_bound &&
            std::abs(q62.Amplitude(0U) -
                     std::complex<double>{1.0, 0.0}) <= 1.0e-12,
        "q62 partial-zero fallback reclaims exactly without O(L) state");
}

void TestActiveIdDeterministicCompactionLayout(Precision precision) {
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_active_id_orbit_planner = true;
  config.enable_external_all_active_direct_commit = false;
  config.gate_trace_reserve = 4U;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  for (const std::uint64_t logical :
       {0U, 2U, 5U, 7U, 8U, 10U, 13U, 15U}) {
    const std::uint64_t local = (logical * 3U + 1U) & 3U;
    initial[logical * 4U + local] = {
        static_cast<double>(logical + 1U) / 32.0,
        static_cast<double>(static_cast<std::int32_t>(logical % 7U) - 3) /
            64.0};
  }
  const std::vector<Gate> gates = {
      X(4U), S(5U), HadamardPair(4U, 5U)};

  std::vector<std::uint64_t> first_layout;
  for (std::size_t repetition = 0U; repetition < 4U; ++repetition) {
    CudaBackend sparse(config, true);
    DenseBackend oracle(config);
    sparse.Initialize(6U);
    oracle.Initialize(6U);
    sparse.ImportState(initial);
    oracle.ImportState(initial);
    for (const Gate& gate : gates) {
      sparse.ApplyGate(gate);
      oracle.ApplyGate(gate);
    }
    const std::vector<std::uint64_t> layout =
        sparse.ExportPhysicalLogicalIdsForTesting();
    Check(std::is_sorted(layout.begin(), layout.end()),
          std::string(sparseq::ToString(precision)) +
              " active-ID compaction publishes logical-ID-sorted slots");
    Check(std::adjacent_find(layout.begin(), layout.end()) == layout.end(),
          std::string(sparseq::ToString(precision)) +
              " active-ID compaction publishes each logical block once");
    if (repetition == 0U) {
      first_layout = layout;
    } else {
      Check(layout == first_layout,
            std::string(sparseq::ToString(precision)) +
                " active-ID compaction layout is launch-order independent");
    }
    Check(RelativeL2(sparse.ExportState(), oracle.ExportState()) <= tolerance,
          std::string(sparseq::ToString(precision)) +
              " deterministic compaction preserves the dense state");
  }

  // S leaves a signed-unit phase in the metadata frame. The following H
  // cancels the lower block exactly, and an internal H forces a second
  // compaction while preserving that frame.
  std::vector<std::complex<double>> cancellation(64U, {0.0, 0.0});
  const std::complex<double> lower{0.5, 0.25};
  cancellation[1U] = lower;
  cancellation[8U * 4U + 1U] =
      std::complex<double>{0.0, 1.0} * lower;
  CudaBackend sparse(config, true);
  DenseBackend oracle(config);
  sparse.Initialize(6U);
  oracle.Initialize(6U);
  sparse.ImportState(cancellation);
  oracle.ImportState(cancellation);
  for (const Gate& gate : {S(5U), H(5U), H(0U)}) {
    sparse.ApplyGate(gate);
    oracle.ApplyGate(gate);
  }
  const std::vector<std::uint64_t> reclaimed_layout =
      sparse.ExportPhysicalLogicalIdsForTesting();
  Check(reclaimed_layout == std::vector<std::uint64_t>{8U},
        std::string(sparseq::ToString(precision)) +
            " deterministic compaction reclaims the cancelled block");
  Check(RelativeL2(sparse.ExportState(), oracle.ExportState()) <= tolerance,
        std::string(sparseq::ToString(precision)) +
            " deterministic reclamation preserves signed-unit phase metadata");

  // The planner-off path intentionally retains its dense directory. With one
  // active block, planner-on replaces L int64 entries by two uint64 inverse
  // entries and releases the stale directory at generic commit.
  BackendConfig baseline_config = config;
  baseline_config.enable_active_id_orbit_planner = false;
  // This assertion isolates committed directory/index storage. Persistent
  // gate workspaces are covered by TestGateWorkspaceReuseAblation.
  baseline_config.enable_gate_scratch_reuse = false;
  CudaBackend baseline(baseline_config, true);
  baseline.Initialize(6U);
  baseline.ImportState(cancellation);
  baseline.ApplyGate(S(5U));
  baseline.ApplyGate(H(5U));
  BackendConfig planner_memory_config = config;
  planner_memory_config.enable_gate_scratch_reuse = false;
  CudaBackend planner(planner_memory_config, true);
  planner.Initialize(6U);
  planner.ImportState(cancellation);
  planner.ApplyGate(S(5U));
  planner.ApplyGate(H(5U));
  constexpr std::uint64_t logical_blocks = 16U;
  constexpr std::uint64_t active_blocks = 1U;
  const std::uint64_t dense_directory_bytes =
      logical_blocks * sizeof(std::int64_t);
  const std::uint64_t sparse_inverse_bytes =
      active_blocks * 2U * sizeof(std::uint64_t);
  Check(baseline.stats().gate_traces.back().allocated_bytes ==
            planner.stats().gate_traces.back().allocated_bytes +
                dense_directory_bytes - sparse_inverse_bytes,
        std::string(sparseq::ToString(precision)) +
            " planner compaction publishes no dense next directory");
}

void TestActiveIdDirectoryFreeInitializeAndImport() {
  BackendConfig baseline_config;
  baseline_config.precision = Precision::kFp64;
  baseline_config.block_bits = 2U;
  baseline_config.trace_nonzero_amplitudes = false;
  BackendConfig planner_config = baseline_config;
  planner_config.enable_active_id_orbit_planner = true;

  CudaBackend baseline(baseline_config, true);
  CudaBackend planner(planner_config, true);
  baseline.Initialize(6U);
  planner.Initialize(6U);
  constexpr std::uint64_t logical_blocks = 16U;
  constexpr std::uint64_t initial_active_blocks = 1U;
  const std::uint64_t directory_bytes =
      logical_blocks * sizeof(std::int64_t);
  const std::uint64_t initial_inverse_bytes =
      initial_active_blocks * 2U * sizeof(std::uint64_t);
  Check(baseline.stats().peak_allocated_bytes ==
            planner.stats().peak_allocated_bytes +
                directory_bytes - initial_inverse_bytes,
        "planner initialization replaces the dense directory with A metadata");
  Check(planner.DenseDirectoryBytesForTesting() == 0U,
        "planner initialization retains no dense logical directory");
  Check(planner.ExportPhysicalLogicalIdsForTesting() ==
            std::vector<std::uint64_t>{0U},
        "planner initialization publishes logical block zero");

  std::vector<std::complex<double>> state(64U, {0.0, 0.0});
  state[1U] = {0.25, -0.5};
  state[5U * 4U + 2U] = {-0.75, 0.125};
  state[12U * 4U + 3U] = {0.375, 0.25};
  baseline.ImportState(state);
  planner.ImportState(state);
  constexpr std::uint64_t imported_active_blocks = 3U;
  const std::uint64_t imported_inverse_bytes =
      imported_active_blocks * 2U * sizeof(std::uint64_t);
  Check(baseline.stats().peak_allocated_bytes ==
            planner.stats().peak_allocated_bytes +
                directory_bytes - imported_inverse_bytes,
        "planner dense-input import omits host/device logical directories");
  Check(planner.DenseDirectoryBytesForTesting() == 0U,
        "planner dense-input import retains no dense logical directory");
  Check(planner.ExportPhysicalLogicalIdsForTesting() ==
            std::vector<std::uint64_t>{0U, 5U, 12U},
        "planner import retains stable logical ordering");
  Check(planner.Amplitude(5U * 4U + 2U) ==
            std::complex<double>{-0.75, 0.125},
        "planner point lookup resolves an imported active block by inverse");
  Check(planner.Amplitude(7U * 4U) == std::complex<double>{0.0, 0.0},
        "planner point lookup returns exact zero for a missing block");
}

void TestActiveIdEmptyImportGenericGates() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_orbit_activity = true;
  config.trace_nonzero_amplitudes = false;
  config.enable_active_id_orbit_planner = true;
  config.gate_trace_reserve = 1U;

  const std::vector<std::pair<std::string, Gate>> scenarios = {
      {"external-monomial", X(5U)},
      {"one-external-target", H(5U)},
      {"mixed-target", HadamardPair(0U, 5U)},
      {"two-external-target", HadamardPair(4U, 5U)},
  };
  const std::vector<std::complex<double>> zero_state(
      64U, std::complex<double>{0.0, 0.0});
  for (const auto& [label, gate] : scenarios) {
    CudaBackend sparse(config, true);
    sparse.Initialize(6U);
    sparse.ImportState(zero_state);
    Check(sparse.ExportPhysicalLogicalIdsForTesting().empty(),
          label + " empty import publishes A=0");
    Check(sparse.DenseDirectoryBytesForTesting() == 0U,
          label + " empty import allocates no dense directory");

    sparse.ApplyGate(gate);
    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    Check(trace.active_blocks == 0U && !trace.directory_materialized,
          label + " leaves the exact-zero state empty");
    Check(sparse.ExportPhysicalLogicalIdsForTesting().empty() &&
              sparse.DenseDirectoryBytesForTesting() == 0U,
          label + " A=0 generic execution retains sparse-only metadata");
    Check(sparse.Amplitude(0U) == std::complex<double>{0.0, 0.0},
          label + " empty sorted inverse returns an exact-zero point lookup");
  }
}

void TestActiveIdTraceMonomialPlannerDifferential() {
  BackendConfig baseline_config;
  baseline_config.precision = Precision::kFp64;
  baseline_config.block_bits = 2U;
  baseline_config.trace_orbit_activity = true;
  baseline_config.trace_nonzero_amplitudes = false;
  baseline_config.gate_trace_reserve = 1U;
  BackendConfig planner_config = baseline_config;
  planner_config.enable_active_id_orbit_planner = true;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  for (const std::uint64_t logical :
       {0U, 1U, 2U, 3U, 4U, 5U, 8U, 10U, 12U, 13U, 15U}) {
    initial[logical * 4U] = {
        static_cast<double>(logical + 1U) / 64.0,
        -static_cast<double>((logical % 5U) + 1U) / 128.0};
    if ((logical & 1U) == 0U) {
      initial[logical * 4U + 2U] = {
          -static_cast<double>(logical + 2U) / 256.0,
          static_cast<double>((logical % 3U) + 1U) / 512.0};
    }
  }

  struct Scenario {
    std::string label;
    Gate gate;
    std::uint64_t candidate_orbits;
    std::uint64_t eligible_orbits;
    std::uint64_t skipped_zero_orbits;
  };
  const std::vector<Scenario> scenarios = {
      {"X/no-control", X(5U), 32U, 32U, 22U},
      {"X/positive-control", X(5U, {{3U, true}}), 32U, 16U, 12U},
      {"X/negative-control", X(5U, {{3U, false}}), 32U, 16U, 10U},
      {"SWAP/no-control", Swap(4U, 5U), 16U, 16U, 10U},
      {"SWAP/positive-control", Swap(4U, 5U, {{3U, true}}), 16U, 8U, 5U},
      {"SWAP/negative-control", Swap(4U, 5U, {{3U, false}}), 16U, 8U, 5U},
      {"SWAP/mixed-positive-negative",
       Swap(4U, 5U, {{2U, true}, {3U, false}}), 16U, 4U, 3U},
      {"SWAP/mixed-negative-positive",
       Swap(4U, 5U, {{2U, false}, {3U, true}}), 16U, 4U, 2U},
  };
  for (const Scenario& scenario : scenarios) {
    CudaBackend baseline(baseline_config, true);
    CudaBackend planner(planner_config, true);
    DenseBackend oracle(baseline_config);
    baseline.Initialize(6U);
    planner.Initialize(6U);
    oracle.Initialize(6U);
    baseline.ImportState(initial);
    planner.ImportState(initial);
    oracle.ImportState(initial);

    baseline.ApplyGate(scenario.gate);
    planner.ApplyGate(scenario.gate);
    oracle.ApplyGate(scenario.gate);

    const sparseq::GateTrace& baseline_trace =
        baseline.stats().gate_traces.back();
    const sparseq::GateTrace& planner_trace =
        planner.stats().gate_traces.back();
    Check(RelativeL2(baseline.ExportState(), oracle.ExportState()) <= 1.0e-12 &&
              RelativeL2(planner.ExportState(), oracle.ExportState()) <=
                  1.0e-12,
          scenario.label + " planner on/off match the dense oracle");
    Check(baseline_trace.support_proof ==
                  sparseq::SupportProofKind::kExternalBlockMonomial &&
              planner_trace.support_proof ==
                  sparseq::SupportProofKind::kExternalBlockMonomial,
          scenario.label + " uses the signed external-monomial certificate");
    Check(baseline_trace.orbit_activity_traced &&
              planner_trace.orbit_activity_traced &&
              baseline_trace.candidate_orbits ==
                  planner_trace.candidate_orbits &&
              baseline_trace.eligible_orbits ==
                  planner_trace.eligible_orbits &&
              baseline_trace.skipped_zero_orbits ==
                  planner_trace.skipped_zero_orbits &&
              baseline_trace.active_blocks == planner_trace.active_blocks,
          scenario.label +
              " planner on/off preserve exact traced orbit counts");
    Check(planner_trace.candidate_orbits == scenario.candidate_orbits &&
              planner_trace.eligible_orbits == scenario.eligible_orbits &&
              planner_trace.skipped_zero_orbits ==
                  scenario.skipped_zero_orbits,
          scenario.label +
              " trace matches an independent analytical orbit count");
    Check(baseline_trace.directory_materialized &&
              !planner_trace.directory_materialized &&
              planner.DenseDirectoryBytesForTesting() == 0U,
          scenario.label +
              " planner trace lookup retains only the sorted inverse");
  }

  BackendConfig trace_off_config = planner_config;
  trace_off_config.trace_orbit_activity = false;
  CudaBackend trace_on(planner_config, true);
  CudaBackend trace_off(trace_off_config, true);
  trace_on.Initialize(6U);
  trace_off.Initialize(6U);
  trace_on.ImportState(initial);
  trace_off.ImportState(initial);
  trace_on.ApplyGate(X(5U));
  trace_off.ApplyGate(X(5U));
  Check(RelativeL2(trace_on.ExportState(), trace_off.ExportState()) <= 1.0e-12,
        "trace on/off external X preserve the same exact state");
  Check(!trace_off.stats().gate_traces.back().orbit_activity_traced &&
            trace_off.DenseDirectoryBytesForTesting() == 0U,
        "trace-off planner execution also retains no dense directory");

  BackendConfig eager_trace_off_config = trace_off_config;
  eager_trace_off_config.enable_deferred_monomial_epoch = false;
  eager_trace_off_config.enable_affine_phase_compiler = false;
  CudaBackend eager_trace_off(eager_trace_off_config, true);
  eager_trace_off.Initialize(6U);
  eager_trace_off.ImportState(initial);
  eager_trace_off.ApplyGate(X(5U));
  Check(RelativeL2(trace_on.ExportState(), eager_trace_off.ExportState()) <=
            1.0e-12,
        "trace-off eager external X preserves the same exact state");
  Check(!eager_trace_off.stats().gate_traces.back().orbit_activity_traced &&
            eager_trace_off.stats().gate_traces.back().skipped_zero_orbits ==
                0U,
        "trace-off eager external X does not publish a fabricated orbit count");

  // Internal sparse gates do not need an orbit count to execute or compact.
  // Verify that disabling the trace leaves semantics unchanged while marking
  // the trace explicitly unavailable rather than synthesizing a zero count.
  CudaBackend internal_on(planner_config, true);
  CudaBackend internal_off(trace_off_config, true);
  internal_on.Initialize(6U);
  internal_off.Initialize(6U);
  internal_on.ImportState(initial);
  internal_off.ImportState(initial);
  internal_on.ApplyGate(H(1U));
  internal_off.ApplyGate(H(1U));
  Check(RelativeL2(internal_on.ExportState(), internal_off.ExportState()) <=
            1.0e-12,
        "trace on/off internal H preserve the same exact state");
  Check(!internal_off.stats().gate_traces.back().orbit_activity_traced &&
            internal_off.stats().gate_traces.back().skipped_zero_orbits == 0U,
        "trace-off internal H does not publish a fabricated orbit count");

  CudaBackend external_on(planner_config, true);
  CudaBackend external_off(trace_off_config, true);
  external_on.Initialize(6U);
  external_off.Initialize(6U);
  external_on.ImportState(initial);
  external_off.ImportState(initial);
  external_on.ApplyGate(H(5U));
  external_off.ApplyGate(H(5U));
  Check(RelativeL2(external_on.ExportState(), external_off.ExportState()) <=
            1.0e-12,
        "trace on/off external H preserve the same exact state");
  Check(!external_off.stats().gate_traces.back().orbit_activity_traced &&
            external_off.stats().gate_traces.back().skipped_zero_orbits == 0U,
        "trace-off external H does not publish a fabricated orbit count");

  CudaBackend pair_on(planner_config, true);
  CudaBackend pair_off(trace_off_config, true);
  pair_on.Initialize(6U);
  pair_off.Initialize(6U);
  pair_on.ImportState(initial);
  pair_off.ImportState(initial);
  pair_on.ApplyGate(HadamardPair(4U, 5U));
  pair_off.ApplyGate(HadamardPair(4U, 5U));
  Check(RelativeL2(pair_on.ExportState(), pair_off.ExportState()) <= 1.0e-12,
        "trace on/off two-target H preserve the same exact state");
  Check(!pair_off.stats().gate_traces.back().orbit_activity_traced &&
            pair_off.stats().gate_traces.back().skipped_zero_orbits == 0U,
        "trace-off two-target H does not publish a fabricated orbit count");
}

void TestActiveIdQ62CapacityAndTrace() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 12U;
  config.trace_orbit_activity = true;
  config.trace_nonzero_amplitudes = false;
  config.enable_active_id_orbit_planner = true;
  config.enable_external_all_active_direct_commit = false;
  config.gate_trace_reserve = 5U;

  CudaBackend sparse(config, true);
  sparse.Initialize(62U);
  constexpr std::uint64_t high_index = std::uint64_t{1} << 61U;
  constexpr std::uint64_t high_logical = std::uint64_t{1} << 49U;
  constexpr std::uint64_t eligible_orbits = std::uint64_t{1} << 61U;
  constexpr std::uint64_t capacity_bound = std::uint64_t{1} << 22U;
  Check(sparse.stats().peak_allocated_bytes < capacity_bound,
        "q62 planner initialization remains bounded by active metadata");
  Check(sparse.DenseDirectoryBytesForTesting() == 0U,
        "q62 planner initialization allocates zero directory bytes");
  Check(sparse.Amplitude(0U) == std::complex<double>{1.0, 0.0},
        "q62 planner point lookup resolves the initial amplitude");

  const double scale = 1.0 / std::sqrt(2.0);
  sparse.ApplyGate(H(61U));
  Check(sparse.stats().gate_traces.back().active_blocks == 2U &&
            sparse.stats().gate_traces.back()
                    .sparse_inverse_radix_sort_builds == 0U &&
            sparse.stats().gate_traces.back()
                    .sparse_inverse_sorted_validation_builds == 1U,
        "q62 high-target H expands one block to a small active set");
  Check(std::abs(sparse.Amplitude(0U) -
                 std::complex<double>{scale, 0.0}) <= 1.0e-12 &&
            std::abs(sparse.Amplitude(high_index) -
                     std::complex<double>{scale, 0.0}) <= 1.0e-12,
        "q62 point lookups resolve both expanded blocks");
  sparse.ApplyGate(H(61U));
  Check(sparse.stats().gate_traces.back().active_blocks == 1U &&
            sparse.stats().gate_traces.back()
                    .sparse_inverse_radix_sort_builds == 0U &&
            sparse.stats().gate_traces.back()
                    .sparse_inverse_sorted_validation_builds == 1U &&
            sparse.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{0U},
        "q62 second H reclaims the high block without redundant sorting");
  Check(std::abs(sparse.Amplitude(0U) -
                 std::complex<double>{1.0, 0.0}) <= 1.0e-12,
        "q62 reclamation preserves the original amplitude");

  sparse.ApplyGate(X(61U));
  const sparseq::GateTrace& x_trace = sparse.stats().gate_traces.back();
  Check(x_trace.active_blocks == 1U &&
            x_trace.candidate_orbits == eligible_orbits &&
            x_trace.eligible_orbits == eligible_orbits &&
            x_trace.skipped_zero_orbits == eligible_orbits - 1U &&
            x_trace.orbit_activity_traced &&
            !x_trace.directory_materialized,
        "q62 trace-on X uses sparse inverse orbit accounting");
  Check(sparse.ExportPhysicalLogicalIdsForTesting() ==
            std::vector<std::uint64_t>{high_logical} &&
            std::abs(sparse.Amplitude(high_index) -
                     std::complex<double>{1.0, 0.0}) <= 1.0e-12,
        "q62 trace-on X moves only sparse metadata");

  sparse.ApplyGate(S(61U));
  const sparseq::GateTrace& s_trace = sparse.stats().gate_traces.back();
  Check(s_trace.skipped_zero_orbits == eligible_orbits - 1U &&
            !s_trace.directory_materialized,
        "q62 trace-on S counts the occupied orbit without a directory");
  Check(std::abs(sparse.Amplitude(high_index) -
                 std::complex<double>{0.0, 1.0}) <= 1.0e-12,
        "q62 trace-on S preserves signed-unit phase metadata");

  sparse.ApplyGate(Y(61U));
  const sparseq::GateTrace& y_trace = sparse.stats().gate_traces.back();
  Check(y_trace.skipped_zero_orbits == eligible_orbits - 1U &&
            !y_trace.directory_materialized &&
            sparse.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{0U},
        "q62 trace-on Y returns the sparse block without materialization");
  Check(std::abs(sparse.Amplitude(0U) -
                 std::complex<double>{1.0, 0.0}) <= 1.0e-12,
        "q62 X/S/Y sequence preserves the exact phase");
  Check(sparse.stats().peak_allocated_bytes < capacity_bound,
        "q62 expansion, trace, and reclamation avoid O(L) allocation");
  Check(sparse.DenseDirectoryBytesForTesting() == 0U,
        "q62 generic compaction and traced X/S/Y retain zero directory bytes");
}

void TestActiveIdTraceMonomialFailureRollback() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_orbit_activity = true;
  config.trace_nonzero_amplitudes = false;
  config.enable_active_id_orbit_planner = true;
  config.gate_trace_reserve = 1U;

  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
  CudaBackend sparse(config, true);
  sparse.Initialize(5U);
  const std::vector<std::uint64_t> original_layout =
      sparse.ExportPhysicalLogicalIdsForTesting();

  CudaBackend::SetAllocationFailureCountdownForTesting(1);
  bool backend_failure_observed = false;
  try {
    sparse.ApplyGate(X(4U));
  } catch (const std::bad_alloc&) {
    backend_failure_observed = true;
  }
  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
  Check(backend_failure_observed,
        "trace-on monomial exposes metadata allocation failure");
  Check(sparse.stats().gates_applied == 0U &&
            sparse.ExportPhysicalLogicalIdsForTesting() == original_layout &&
            sparse.Amplitude(0U) == std::complex<double>{1.0, 0.0} &&
            sparse.DenseDirectoryBytesForTesting() == 0U,
        "trace-on metadata allocation failure preserves old generation");

  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(0);
  bool inverse_failure_observed = false;
  try {
    sparse.ApplyGate(X(4U));
  } catch (const std::bad_alloc&) {
    inverse_failure_observed = true;
  }
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
  Check(inverse_failure_observed,
        "trace-on monomial exposes next-inverse allocation failure");
  Check(sparse.stats().gates_applied == 0U &&
            sparse.ExportPhysicalLogicalIdsForTesting() == original_layout &&
            sparse.Amplitude(0U) == std::complex<double>{1.0, 0.0} &&
            sparse.DenseDirectoryBytesForTesting() == 0U,
        "trace-on inverse failure preserves payload, phase, and index");

  sparse.ApplyGate(X(4U));
  Check(sparse.stats().gates_applied == 1U &&
            sparse.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{4U} &&
            sparse.Amplitude(16U) == std::complex<double>{1.0, 0.0} &&
            sparse.DenseDirectoryBytesForTesting() == 0U,
        "trace-on monomial retry publishes one exact generation");
}

void TestActiveIdSortedInverseFailureRollback(Precision precision) {
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_deferred_monomial_epoch = true;
  config.enable_block_phase_frame = true;
  config.enable_active_id_orbit_planner = true;
  config.enable_external_all_active_direct_commit = false;
  config.gate_trace_reserve = 5U;

  std::vector<std::complex<double>> initial(64U, {0.0, 0.0});
  initial[1U] = {0.25, -0.5};
  initial[5U * 4U + 2U] = {-0.75, 0.125};
  initial[10U * 4U + 3U] = {0.375, 0.25};
  initial[15U * 4U] = {-0.125, -0.625};

  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
  CudaBackend sparse(config, true);
  DenseBackend oracle(config);
  sparse.Initialize(6U);
  oracle.Initialize(6U);
  sparse.ImportState(initial);
  oracle.ImportState(initial);

  // These metadata-only gates leave the committed active-ID generation
  // behind a pending coordinate transform. The first generic boundary must
  // build and publish the transformed sorted inverse transactionally.
  for (const Gate& gate : {X(4U), S(5U)}) {
    sparse.ApplyGate(gate);
    oracle.ApplyGate(gate);
  }
  const std::vector<std::complex<double>> before_boundary =
      sparse.ExportState();
  const std::uint64_t gates_before_boundary =
      sparse.stats().gates_applied;
  const std::uint64_t radix_before_boundary =
      sparse.stats().sparse_inverse_radix_sort_builds;
  const std::uint64_t sorted_before_boundary =
      sparse.stats().sparse_inverse_sorted_validation_builds;
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(0);
  try {
    sparse.ApplyGate(H(5U));
    Check(false,
          "sorted inverse stale-generation build failure is observable");
  } catch (const std::bad_alloc&) {
    Check(sparse.ExportState() == before_boundary,
          "sorted inverse stale-generation failure preserves logical state");
    Check(sparse.stats().gates_applied == gates_before_boundary,
          "sorted inverse stale-generation failure emits no gate trace");
    Check(sparse.stats().sparse_inverse_radix_sort_builds ==
                  radix_before_boundary &&
              sparse.stats().sparse_inverse_sorted_validation_builds ==
                  sorted_before_boundary,
          "stale-generation failure rolls back inverse-path counters");
  }
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);

  sparse.ApplyGate(H(5U));
  oracle.ApplyGate(H(5U));
  Check(RelativeL2(sparse.ExportState(), oracle.ExportState()) <= tolerance,
        std::string(sparseq::ToString(precision)) +
            " sorted inverse retry publishes the transformed generation");
  Check(sparse.stats().gate_traces.back()
                .sparse_inverse_radix_sort_builds == 1U &&
            sparse.stats().gate_traces.back()
                .sparse_inverse_sorted_validation_builds == 1U,
        std::string(sparseq::ToString(precision)) +
            " stale coordinate frame retains generic fallback before "
            "canonical publication");

  // A subsequent generic gate rebuilds the index from compacted IDs. An
  // injected candidate-build failure must leave the previously committed
  // payload, metadata, and index usable for an exact retry.
  const std::vector<std::complex<double>> before_compaction =
      sparse.ExportState();
  const std::uint64_t gates_before_compaction =
      sparse.stats().gates_applied;
  const std::uint64_t radix_before_compaction =
      sparse.stats().sparse_inverse_radix_sort_builds;
  const std::uint64_t sorted_before_compaction =
      sparse.stats().sparse_inverse_sorted_validation_builds;
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(0);
  try {
    sparse.ApplyGate(HadamardPair(4U, 5U));
    Check(false, "sorted inverse compaction build failure is observable");
  } catch (const std::bad_alloc&) {
    Check(sparse.ExportState() == before_compaction,
          "sorted inverse compaction failure preserves committed state");
    Check(sparse.stats().gates_applied == gates_before_compaction,
          "sorted inverse compaction failure emits no gate trace");
    Check(sparse.stats().sparse_inverse_radix_sort_builds ==
                  radix_before_compaction &&
              sparse.stats().sparse_inverse_sorted_validation_builds ==
                  sorted_before_compaction,
          "compaction failure rolls back inverse-path counters");
  }
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);

  sparse.ApplyGate(HadamardPair(4U, 5U));
  oracle.ApplyGate(HadamardPair(4U, 5U));
  Check(RelativeL2(sparse.ExportState(), oracle.ExportState()) <= tolerance,
        std::string(sparseq::ToString(precision)) +
            " sorted inverse compaction retry matches dense oracle");
  Check(sparse.stats().gate_traces.back()
                .sparse_inverse_radix_sort_builds == 0U &&
            sparse.stats().gate_traces.back()
                .sparse_inverse_sorted_validation_builds == 1U,
        std::string(sparseq::ToString(precision)) +
            " canonical compaction retry bypasses redundant radix sort");
}

void TestAffinePhaseCompilerEligibleEpoch(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_affine_phase_compiler = true;
  config.gate_trace_reserve = 8U;

  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(7U);
  cpu.Initialize(7U);
  const std::vector<std::complex<double>> initial =
      MakeAffineCompilerFixture();
  sparse.ImportState(initial);
  cpu.ImportState(initial);

  const std::vector<Gate> gates = {
      X(3U),
      AsymmetricCnot(4U, 3U),
      X(5U, {{4U, true}}),
      Y(6U, {{5U, false}}),
      S(3U),
      Cz(4U, 6U),
      Swap(3U, 5U),
      PhasedCycle(6U, 4U),
  };
  const std::string scenario =
      std::string(sparseq::ToString(precision)) +
      " affine-phase eligible epoch";
  for (std::size_t gate_index = 0U; gate_index < gates.size();
       ++gate_index) {
    sparse.ApplyGate(gates[gate_index]);
    cpu.ApplyGate(gates[gate_index]);
    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    Check(trace.support_proof ==
                  sparseq::SupportProofKind::kExternalBlockMonomial &&
              trace.data_motion ==
                  sparseq::DataMotionKind::kMetadataAffineCompose,
          scenario + " compiles gate " + std::to_string(gate_index));
    Check(!trace.metadata_program_flushed &&
              trace.metadata_program_actions_pending == gate_index + 1U &&
              trace.metadata_epoch_depth == gate_index + 1U,
          scenario + " keeps one compiled semantic epoch at gate " +
              std::to_string(gate_index));
    Check(trace.payload_stationary && trace.payload_traffic_exact &&
              trace.payload_bytes_read == 0U &&
              trace.payload_bytes_written == 0U &&
              !trace.phase_frame_materialized,
          scenario + " remains payload-stationary at gate " +
              std::to_string(gate_index));
  }

  const std::uint64_t gates_before_views = sparse.stats().gates_applied;
  const std::uint64_t finalization_before_views =
      sparse.stats().finalization_actions;
  const std::size_t traces_before_views =
      sparse.stats().gate_traces.size();
  const double elapsed_before_views = sparse.stats().total_elapsed_ns;
  for (std::uint64_t index = 0U;
       index < static_cast<std::uint64_t>(initial.size()); ++index) {
    Check(sparse.Amplitude(index) == cpu.Amplitude(index),
          scenario + " point lookup at amplitude " + std::to_string(index));
  }
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " exports the pending compiled epoch exactly");
  Check(sparse.Sample(512U, 0xa661eU) == cpu.Sample(512U, 0xa661eU),
        scenario + " samples the pending compiled epoch exactly");
  Check(sparse.stats().gates_applied == gates_before_views &&
            sparse.stats().finalization_actions ==
                finalization_before_views &&
            sparse.stats().gate_traces.size() == traces_before_views &&
            sparse.stats().total_elapsed_ns == elapsed_before_views &&
            sparse.stats().gate_traces.back()
                    .metadata_program_actions_pending == gates.size(),
        scenario + " logical views do not flush or mutate accounting");

  sparse.Finalize();
  Check(sparse.stats().finalization_actions == gates.size() &&
            sparse.stats().finalization_elapsed_ns > 0.0 &&
            sparse.stats().finalization_metadata_bytes_read > 0U &&
            sparse.stats().finalization_metadata_bytes_written > 0U,
        scenario + " charges all compiled actions at finalization");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " finalizes without changing the exact state");
  const sparseq::BackendStats finalized_stats = sparse.stats();
  sparse.Finalize();
  Check(sparse.stats().finalization_actions ==
                finalized_stats.finalization_actions &&
            sparse.stats().finalization_elapsed_ns ==
                finalized_stats.finalization_elapsed_ns &&
            sparse.stats().finalization_metadata_bytes_read ==
                finalized_stats.finalization_metadata_bytes_read &&
            sparse.stats().finalization_metadata_bytes_written ==
                finalized_stats.finalization_metadata_bytes_written,
        scenario + " finalization is idempotent");
}

void TestAffinePhaseCompilerRejectsNonclosedActions(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_affine_phase_compiler = true;
  config.gate_trace_reserve = 4U;

  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(7U);
  cpu.Initialize(7U);
  const std::vector<std::complex<double>> initial =
      MakeAffineCompilerFixture();
  sparse.ImportState(initial);
  cpu.ImportState(initial);
  const std::string scenario =
      std::string(sparseq::ToString(precision)) +
      " affine-phase nonclosed actions";

  sparse.ApplyGate(AsymmetricCnot(3U, 4U));
  cpu.ApplyGate(AsymmetricCnot(3U, 4U));
  const sparseq::GateTrace& affine_prefix =
      sparse.stats().gate_traces.back();
  Check(affine_prefix.data_motion ==
                sparseq::DataMotionKind::kMetadataAffineCompose &&
            !affine_prefix.metadata_program_flushed &&
            affine_prefix.metadata_program_actions_pending == 1U,
        scenario + " starts with an affine CNOT");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " affine prefix matches the dense oracle");

  // After the CNOT, controlled-S contributes
  // (x3 xor x4)*x5 = x3*x5 + x4*x5 - 2*x3*x4*x5 (mod 4).
  // The nonzero cubic term is outside the degree-two phase descriptor.
  sparse.ApplyGate(S(5U, {{3U, true}}));
  cpu.ApplyGate(S(5U, {{3U, true}}));
  const sparseq::GateTrace& controlled_s =
      sparse.stats().gate_traces.back();
  Check(controlled_s.data_motion ==
                sparseq::DataMotionKind::kMetadataProgramAppend &&
            controlled_s.metadata_program_flushed &&
            controlled_s.metadata_program_actions_flushed == 1U &&
            controlled_s.metadata_program_actions_pending == 1U,
        scenario + " rejects controlled-S and switches to the interpreter");
  Check(controlled_s.payload_stationary &&
            controlled_s.payload_traffic_exact &&
            controlled_s.payload_bytes_read == 0U &&
            controlled_s.payload_bytes_written == 0U,
        scenario + " controlled-S boundary remains metadata-only");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " controlled-S rejection preserves the exact state");

  sparse.ApplyGate(X(6U));
  cpu.ApplyGate(X(6U));
  const sparseq::GateTrace& affine_restart =
      sparse.stats().gate_traces.back();
  Check(affine_restart.data_motion ==
                sparseq::DataMotionKind::kMetadataAffineCompose &&
            affine_restart.metadata_program_flushed &&
            affine_restart.metadata_program_actions_flushed == 1U &&
            affine_restart.metadata_program_actions_pending == 1U,
        scenario + " flushes the interpreter and restarts affine compilation");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " interpreter-to-affine transition is exact");

  // A controlled two-target SWAP is Fredkin. Its conditional target map is
  // nonlinear over GF(2), so it must remain in the ordered interpreter.
  sparse.ApplyGate(Swap(3U, 4U, {{5U, true}}));
  cpu.ApplyGate(Swap(3U, 4U, {{5U, true}}));
  const sparseq::GateTrace& fredkin = sparse.stats().gate_traces.back();
  Check(fredkin.data_motion ==
                sparseq::DataMotionKind::kMetadataProgramAppend &&
            fredkin.metadata_program_flushed &&
            fredkin.metadata_program_actions_flushed == 1U &&
            fredkin.metadata_program_actions_pending == 1U,
        scenario + " rejects Fredkin and switches to the interpreter");
  Check(fredkin.payload_stationary && fredkin.payload_traffic_exact &&
            fredkin.payload_bytes_read == 0U &&
            fredkin.payload_bytes_written == 0U,
        scenario + " Fredkin boundary remains metadata-only");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " Fredkin rejection preserves the exact state");

  sparse.Finalize();
  Check(sparse.stats().finalization_actions == 1U &&
            sparse.stats().finalization_metadata_bytes_read > 0U &&
            sparse.stats().finalization_metadata_bytes_written > 0U,
        scenario + " finalizes the last interpreter action");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " final interpreter flush matches the dense oracle");
}

void TestAffinePhaseCompilerCapBoundary(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_affine_phase_compiler = true;
  config.max_deferred_monomial_actions = 2U;
  config.gate_trace_reserve = 3U;

  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(7U);
  cpu.Initialize(7U);
  const std::vector<std::complex<double>> initial =
      MakeAffineCompilerFixture();
  sparse.ImportState(initial);
  cpu.ImportState(initial);
  const std::vector<Gate> gates = {
      S(5U),
      AsymmetricCnot(3U, 4U),
      Cz(6U, 5U),
  };
  const std::string scenario =
      std::string(sparseq::ToString(precision)) +
      " affine-phase cap boundary";
  for (const Gate& gate : gates) {
    sparse.ApplyGate(gate);
    cpu.ApplyGate(gate);
  }

  const sparseq::GateTrace& at_cap = sparse.stats().gate_traces[1U];
  const sparseq::GateTrace& past_cap = sparse.stats().gate_traces[2U];
  Check(at_cap.data_motion ==
                sparseq::DataMotionKind::kMetadataAffineCompose &&
            !at_cap.metadata_program_flushed &&
            at_cap.metadata_program_actions_pending == 2U,
        scenario + " fills the semantic action cap without an early flush");
  Check(past_cap.data_motion ==
                sparseq::DataMotionKind::kMetadataAffineCompose &&
            past_cap.metadata_program_flushed &&
            past_cap.metadata_program_actions_flushed == 2U &&
            past_cap.metadata_program_actions_pending == 1U &&
            past_cap.metadata_epoch_depth == 1U,
        scenario + " flushes two actions and starts a new compiled epoch");
  Check(past_cap.payload_stationary && past_cap.payload_traffic_exact &&
            past_cap.payload_bytes_read == 0U &&
            past_cap.payload_bytes_written == 0U &&
            !past_cap.phase_frame_materialized &&
            past_cap.metadata_bytes_read > 0U &&
            past_cap.metadata_bytes_written > 0U,
        scenario + " reports a metadata-only compiled boundary");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " pending post-boundary state matches the dense oracle");
  for (std::uint64_t index = 0U;
       index < static_cast<std::uint64_t>(initial.size()); ++index) {
    Check(sparse.Amplitude(index) == cpu.Amplitude(index),
          scenario + " point lookup at amplitude " + std::to_string(index));
  }

  sparse.Finalize();
  Check(sparse.stats().finalization_actions == 1U &&
            sparse.stats().finalization_elapsed_ns > 0.0 &&
            sparse.stats().finalization_metadata_bytes_read > 0U &&
            sparse.stats().finalization_metadata_bytes_written > 0U,
        scenario + " charges the final post-boundary action");
  Check(sparse.ExportState() == cpu.ExportState(),
        scenario + " final state remains exact");
  const sparseq::BackendStats finalized_stats = sparse.stats();
  sparse.Finalize();
  Check(sparse.stats().finalization_actions ==
                finalized_stats.finalization_actions &&
            sparse.stats().finalization_elapsed_ns ==
                finalized_stats.finalization_elapsed_ns,
        scenario + " finalization remains idempotent");
}

void TestAffinePhaseCompilerLongRandomizedEpoch(Precision precision) {
  constexpr std::size_t kGeneratorCount = 10U;
  constexpr std::size_t kActionCap = 13U;
  constexpr std::size_t kCapBoundaries = 40U;
  constexpr std::size_t kFinalPendingActions = 7U;
  constexpr std::size_t kActionCount =
      kActionCap * kCapBoundaries + kFinalPendingActions;
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_affine_phase_compiler = true;
  config.max_deferred_monomial_actions = kActionCap;
  config.gate_trace_reserve = kActionCount;

  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(7U);
  cpu.Initialize(7U);
  const std::vector<std::complex<double>> initial =
      MakeAffineCompilerFixture();
  sparse.ImportState(initial);
  cpu.ImportState(initial);
  DeterministicRng rng(UINT64_C(0x9f27d4a13b6c805e));
  std::vector<std::size_t> generator_counts(kGeneratorCount, 0U);
  const std::string scenario =
      std::string(sparseq::ToString(precision)) +
      " long randomized affine-phase epoch";
  std::size_t observed_boundaries = 0U;

  for (std::size_t action = 0U; action < kActionCount; ++action) {
    const std::size_t generator =
        static_cast<std::size_t>(rng.Next() % kGeneratorCount);
    ++generator_counts[generator];
    const Gate gate = RandomEligibleAffineGate(rng, generator);
    sparse.ApplyGate(gate);
    cpu.ApplyGate(gate);

    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    const bool crosses_cap = action != 0U && action % kActionCap == 0U;
    const std::size_t expected_pending = action % kActionCap + 1U;
    Check(trace.support_proof ==
                  sparseq::SupportProofKind::kExternalBlockMonomial &&
              trace.data_motion ==
                  sparseq::DataMotionKind::kMetadataAffineCompose,
          scenario + " compiles action " + std::to_string(action));
    Check(trace.metadata_program_flushed == crosses_cap &&
              trace.metadata_program_actions_flushed ==
                  (crosses_cap ? kActionCap : 0U) &&
              trace.metadata_program_actions_pending == expected_pending &&
              trace.metadata_epoch_depth == expected_pending,
          scenario + " accounts for cap state at action " +
              std::to_string(action));
    Check(trace.payload_stationary && trace.payload_traffic_exact &&
              trace.payload_bytes_read == 0U &&
              trace.payload_bytes_written == 0U &&
              !trace.phase_frame_materialized,
          scenario + " remains payload-stationary at action " +
              std::to_string(action));

    if (crosses_cap) {
      ++observed_boundaries;
      const double error =
          RelativeL2(sparse.ExportState(), cpu.ExportState());
      const double tolerance =
          precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
      Check(error <= tolerance,
            scenario + " full-state differential at boundary " +
                std::to_string(observed_boundaries) +
                " relative L2=" + std::to_string(error));
    }
  }

  Check(observed_boundaries == kCapBoundaries,
        scenario + " crosses every planned action-cap boundary");
  for (std::size_t generator = 0U; generator < generator_counts.size();
       ++generator) {
    Check(generator_counts[generator] != 0U,
          scenario + " exercises generator " + std::to_string(generator));
  }
  Check(sparse.stats().gates_applied == kActionCount &&
            sparse.stats().gate_traces.size() == kActionCount &&
            sparse.stats().gate_traces.back()
                    .metadata_program_actions_pending ==
                kFinalPendingActions,
        scenario + " retains the expected final partial epoch");

  const double pre_finalize_error =
      RelativeL2(sparse.ExportState(), cpu.ExportState());
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  Check(pre_finalize_error <= tolerance,
        scenario + " pending final full-state differential relative L2=" +
            std::to_string(pre_finalize_error));
  sparse.Finalize();
  Check(sparse.stats().finalization_actions == kFinalPendingActions &&
            sparse.stats().finalization_elapsed_ns > 0.0 &&
            sparse.stats().finalization_metadata_bytes_read > 0U &&
            sparse.stats().finalization_metadata_bytes_written > 0U,
        scenario + " charges the final partial epoch");
  const double finalized_error =
      RelativeL2(sparse.ExportState(), cpu.ExportState());
  Check(finalized_error <= tolerance,
        scenario + " finalized full-state differential relative L2=" +
            std::to_string(finalized_error));
}

void TestDeferredMetadataProgramDefaultCapBoundary() {
  constexpr std::size_t kDefaultCap = 1024U;
  constexpr std::size_t kActionCount = kDefaultCap + 1U;
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.max_deferred_monomial_actions = kDefaultCap;
  config.gate_trace_reserve = kActionCount;
  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(5U);
  cpu.Initialize(5U);
  std::vector<std::complex<double>> state(32U, {0.0, 0.0});
  state[1U] = {0.25, -0.5};
  state[16U] = {-0.75, 0.125};
  sparse.ImportState(state);
  cpu.ImportState(state);
  const Gate phase = S(4U);
  for (std::size_t action = 0U; action < kActionCount; ++action) {
    sparse.ApplyGate(phase);
    cpu.ApplyGate(phase);
  }

  const sparseq::GateTrace& at_cap =
      sparse.stats().gate_traces[kDefaultCap - 1U];
  const sparseq::GateTrace& past_cap =
      sparse.stats().gate_traces[kDefaultCap];
  Check(!at_cap.metadata_program_flushed &&
            at_cap.metadata_program_actions_pending == kDefaultCap,
        "the 1024th action fills but does not prematurely flush the program");
  Check(past_cap.metadata_program_flushed &&
            past_cap.metadata_program_actions_flushed == kDefaultCap &&
            past_cap.metadata_program_actions_pending == 1U &&
            past_cap.metadata_epoch_depth == 1U,
        "the 1025th action flushes exactly 1024 and starts the next epoch");
  Check(past_cap.data_motion ==
            sparseq::DataMotionKind::kMetadataProgramAppend &&
            past_cap.payload_stationary &&
            past_cap.payload_bytes_read == 0U &&
            past_cap.payload_bytes_written == 0U,
        "the cap boundary remains an exact payload-stationary append");
  Check(sparse.stats().gates_applied == kActionCount &&
            sparse.stats().finalization_actions == 0U,
        "the cap boundary accounts for gates without implicit finalization");
  Check(sparse.ExportState() == cpu.ExportState(),
        "1025-action cap boundary matches the exact dense state");
}

void TestControlledExternalTwoTargetMonomial(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_nonzero_amplitudes = true;
  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(7U);
  cpu.Initialize(7U);

  std::vector<std::complex<double>> state(128U, {0.0, 0.0});
  // q2=1,q3=0: two nonzero local orbits for the first control predicate.
  state[4U] = {0.25, -0.5};
  state[21U] = {-0.75, 0.125};
  // q2=0,q3=1: three nonzero local orbits across two q6 shards for the
  // second predicate. These blocks are identity branches of the first gate.
  state[10U] = {0.375, 0.25};
  state[43U] = {-0.125, -0.625};
  state[88U] = {0.5, 0.5};
  sparse.ImportState(state);
  cpu.ImportState(state);

  const std::vector<Gate> gates = {
      Swap(4U, 5U, {{2U, true}, {3U, false}}),
      Swap(4U, 5U, {{2U, false}, {3U, true}}),
  };
  const std::uint64_t expected_skips[] = {6U, 5U};
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    sparse.ApplyGate(gates[index]);
    cpu.ApplyGate(gates[index]);
    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    const std::string scenario =
        std::string(sparseq::ToString(precision)) +
        " controlled external SWAP " + std::to_string(index);
    Check(trace.support_proof ==
              sparseq::SupportProofKind::kExternalBlockMonomial,
          scenario + " uses the block-monomial certificate");
    Check(trace.candidate_orbits == 32U && trace.eligible_orbits == 8U,
          scenario + " reports target/control orbit domains exactly");
    Check(trace.skipped_zero_orbits == expected_skips[index],
          scenario + " deduplicates only control-eligible active orbits");
    Check(trace.active_blocks == 5U,
          scenario + " preserves the exact compact block count");
    Check(sparse.ExportState() == cpu.ExportState(),
          scenario + " matches the dense finite-state oracle");
  }
}

void TestExternalPhasedMonomialOrbitOwnership(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_nonzero_amplitudes = true;
  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(6U);
  cpu.Initialize(6U);

  std::vector<std::complex<double>> state(64U, {0.0, 0.0});
  // One partially occupied target quartet. Its union has locals 0, 1, and 2.
  state[0U] = {0.25, -0.5};
  state[2U] = {-0.125, 0.25};
  state[17U] = {-0.75, 0.125};
  // A different target quartet with all four blocks occupied. Each block
  // contributes a distinct local, so its union contains four active orbits.
  state[4U] = {0.5, 0.25};
  state[21U] = {-0.25, 0.5};
  state[38U] = {0.125, -0.625};
  state[55U] = {-0.375, -0.125};
  sparse.ImportState(state);
  cpu.ImportState(state);

  const std::vector<Gate> gates = {
      PhasedCycle(4U, 5U),
      PhasedCycle(5U, 4U),
  };
  for (const Gate& gate : gates) {
    sparse.ApplyGate(gate);
    cpu.ApplyGate(gate);
    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    const std::string scenario =
        std::string(sparseq::ToString(precision)) + ' ' + gate.name;
    Check(trace.support_proof ==
              sparseq::SupportProofKind::kExternalBlockMonomial,
          scenario + " recognizes a phased 4x4 signed monomial");
    Check(trace.skipped_zero_orbits == 9U,
          scenario + " counts each partial/full target quartet once");
    Check(trace.active_blocks == 6U,
          scenario + " maps all occupied blocks without collision");
    Check(sparse.ExportState() == cpu.ExportState(),
          scenario + " preserves target-order and signed phases exactly");
  }
}

void TestExternalMonomialFiniteEdges() {
  for (const Precision precision : {Precision::kFp32, Precision::kFp64}) {
    BackendConfig config;
    config.precision = precision;
    config.block_bits = 2U;
    config.trace_nonzero_amplitudes = true;
    config.trace_orbit_activity = false;
    CudaBackend sparse(config, true);
    DenseBackend cpu(config);
    sparse.Initialize(6U);
    cpu.Initialize(6U);

    const double tiny =
        precision == Precision::kFp32
            ? static_cast<double>(std::numeric_limits<float>::denorm_min())
            : std::numeric_limits<double>::denorm_min();
    std::vector<std::complex<double>> state(64U, {-0.0, 0.0});
    state[17U] = {tiny, -0.0};
    state[34U] = {-0.0, -tiny};
    sparse.ImportState(state);
    cpu.ImportState(state);

    const std::vector<Gate> gates = {
        S(4U),
        Y(5U),
        PhasedCycle(4U, 5U),
    };
    for (const Gate& gate : gates) {
      sparse.ApplyGate(gate);
      cpu.ApplyGate(gate);
      const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
      const std::string scenario =
          std::string(sparseq::ToString(precision)) + ' ' + gate.name;
      Check(trace.support_proof ==
                sparseq::SupportProofKind::kExternalBlockMonomial,
            scenario + " certifies finite subnormal support");
      Check(!trace.orbit_activity_traced,
            scenario + " keeps telemetry disabled in the lazy epoch");
      Check(trace.active_blocks == 2U && trace.nonzero_amplitudes == 2U,
            scenario + " preserves subnormals and omits signed-zero blocks");
      const std::vector<std::complex<double>> output = sparse.ExportState();
      Check(output == cpu.ExportState(),
            scenario + " matches the dense signed-unit result");
      const std::size_t tiny_amplitudes = static_cast<std::size_t>(
          std::count_if(output.begin(), output.end(),
                        [tiny](std::complex<double> value) {
                          return std::abs(value.real()) == tiny ||
                                 std::abs(value.imag()) == tiny;
                        }));
      Check(tiny_amplitudes == 2U,
            scenario + " never flushes a representable subnormal");
    }
  }
}

void TestDenseAndSparseGateCoverage(Precision precision) {
  constexpr std::uint32_t qubits = 7U;
  std::vector<std::complex<double>> basis(std::size_t{1} << qubits);
  basis[3] = {1.0, 0.0};
  const std::vector<Gate> gates = {
      H(0U),
      Rz(2U, 0.37),
      X(6U),
      X(4U, {{0U, true}}),
      Cz(1U, 6U),
      H(5U, {{4U, true}, {0U, false}}),
  };
  CompareWithCpu(precision, false, 3U, basis, gates, "dense CUDA");
  CompareWithCpu(precision, true, 3U, basis, gates,
                 "compact sparse CUDA");
}

void TestSparseHighTargetExpansionAndCancellation() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(6U);
  cpu.Initialize(6U);

  sparse.ApplyGate(H(5U));
  cpu.ApplyGate(H(5U));
  Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
        "high target creates both output blocks correctly");
  Check(sparse.stats().gate_traces.back().active_blocks == 2U,
        "high-target H expands one compact block into two");
  Check(sparse.stats().gate_traces.back().skipped_zero_orbits > 0U,
        "inactive high-target block orbits are skipped");

  sparse.ApplyGate(H(5U));
  cpu.ApplyGate(H(5U));
  Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
        "high-target cancellation remains numerically correct");
  Check(sparse.stats().gate_traces.back().active_blocks == 1U,
        "exactly cancelled output block is reclaimed");
}

void TestTwoTargetBlockPlacements(Precision precision) {
  constexpr std::uint32_t qubits = 7U;
  std::vector<std::complex<double>> initial(std::size_t{1} << qubits,
                                             {0.0, 0.0});
  initial[1] = {0.5, -0.25};
  initial[66] = {-0.125, 0.75};
  const std::vector<Gate> gates = {
      HadamardPair(0U, 2U),       // both targets inside a block
      Swap(1U, 5U),               // mixed internal/external
      HadamardPair(6U, 0U),       // mixed, reversed target ordering
      Swap(4U, 6U),               // both targets outside a block
      Swap(1U, 5U, {{6U, true}})  // controlled two-target gate
  };
  CompareWithCpu(precision, false, 3U, initial, gates,
                 "dense CUDA two-target");
  CompareWithCpu(precision, true, 3U, initial, gates,
                 "sparse CUDA two-target block orbits");
}

void TestAsymmetricTwoTargetOrdering() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  for (const bool sparse_mode : {false, true}) {
    CudaBackend backend(config, sparse_mode);
    backend.Initialize(5U);
    std::vector<std::complex<double>> state(32U, {0.0, 0.0});
    state[16] = {1.0, 0.0};
    backend.ImportState(state);
    backend.ApplyGate(AsymmetricCnot(0U, 4U));
    Check(backend.Amplitude(17U) == std::complex<double>{1.0, 0.0},
          std::string(sparse_mode ? "sparse" : "dense") +
              " two-target matrix uses targets[0] as sub-index LSB");
    Check(backend.Amplitude(16U) == std::complex<double>{0.0, 0.0},
          std::string(sparse_mode ? "sparse" : "dense") +
              " asymmetric two-target gate clears its source");
  }
}

void TestEligibleOrbitAccounting() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  CudaBackend sparse(config, true);
  sparse.Initialize(5U);
  sparse.ApplyGate(X(4U, {{0U, true}}));
  const sparseq::GateTrace& false_control =
      sparse.stats().gate_traces.back();
  Check(false_control.candidate_orbits == 16U,
        "controlled CUDA candidate count fixes only target bits");
  Check(false_control.eligible_orbits == 8U,
        "controlled CUDA eligible count also fixes control bits");
  Check(false_control.skipped_zero_orbits == 8U,
        "all eligible false-control orbits are exact zero");

  sparse.ApplyGate(X(0U));
  sparse.ApplyGate(X(4U, {{0U, true}}));
  const sparseq::GateTrace& true_control = sparse.stats().gate_traces.back();
  Check(true_control.candidate_orbits == 16U,
        "full target-orbit candidate count remains stable");
  Check(true_control.eligible_orbits == 8U,
        "eligible controlled-orbit definition remains stable");
  Check(true_control.skipped_zero_orbits == 7U,
        "GPU counter finds the one nonzero eligible controlled orbit");
}

void TestShrinkPeakAccounting() {
  constexpr std::uint64_t complex_bytes = sizeof(std::complex<double>);
  constexpr std::uint64_t index_bytes = sizeof(std::uint64_t);
  constexpr std::uint64_t counter_bytes = sizeof(unsigned long long);

  // Internal target execution first performs exact post-gate classification:
  // finite-precision subnormal inputs can underflow despite mathematical
  // unitarity. When every block remains active, it publishes the transformed
  // transaction buffer directly instead of making a second compaction copy.
  BackendConfig internal_config;
  internal_config.precision = Precision::kFp64;
  internal_config.block_bits = 2U;
  internal_config.trace_nonzero_amplitudes = false;
  CudaBackend internal(internal_config, true);
  internal.Initialize(4U);
  std::vector<std::complex<double>> internal_state(16U, {0.0, 0.0});
  internal_state[0] = {1.0, 0.0};
  internal_state[8] = {1.0, 0.0};
  internal.ImportState(internal_state);
  const std::uint64_t internal_current = internal.stats().peak_allocated_bytes;
  internal.ApplyGate(H(0U));
  const std::uint64_t internal_full_compaction_bytes =
      8U * complex_bytes * 2U + 2U * index_bytes +
      4U * index_bytes;
  const std::uint64_t internal_all_active_bytes =
      8U * complex_bytes;
  Check(internal.stats().peak_allocated_bytes >=
            internal_current + internal_all_active_bytes,
        "internal one-target peak includes transformed payload and exact scan");
  Check(internal.stats().peak_allocated_bytes <
            internal_current + internal_full_compaction_bytes,
        "internal one-target all-active path avoids compaction payload copy");
  BackendConfig internal_ablation_config = internal_config;
  internal_ablation_config.enable_internal_all_active_direct_commit = false;
  CudaBackend internal_ablation(internal_ablation_config, true);
  internal_ablation.Initialize(4U);
  internal_ablation.ImportState(internal_state);
  const std::uint64_t ablation_current =
      internal_ablation.stats().peak_allocated_bytes;
  internal_ablation.ApplyGate(H(0U));
  Check(RelativeL2(internal.ExportState(), internal_ablation.ExportState()) <=
            1.0e-12,
        "internal direct-commit and full-compaction paths are exact peers");
  Check(internal_ablation.stats().peak_allocated_bytes >=
            ablation_current + internal_full_compaction_bytes,
        "internal direct-commit ablation restores full compaction accounting");
  BackendConfig scratch_off_config = internal_config;
  scratch_off_config.enable_gate_scratch_reuse = false;
  CudaBackend scratch_off(scratch_off_config, true);
  scratch_off.Initialize(4U);
  scratch_off.ImportState(internal_state);
  scratch_off.ApplyGate(H(0U));
  Check(RelativeL2(internal.ExportState(), scratch_off.ExportState()) <=
            1.0e-12,
        "gate scratch reuse is an allocation-only exactness ablation");
  const std::uint64_t before_internal_pair =
      internal.stats().gate_traces.back().allocated_bytes;
  internal.ApplyGate(HadamardPair(0U, 1U));
  Check(internal.stats().gate_traces.back().allocated_bytes ==
            before_internal_pair,
        "internal two-target fast path preserves compact support in place");
  Check(internal.stats().peak_allocated_bytes >=
            internal_current + internal_all_active_bytes,
        "internal two-target path retains exact active-block scan accounting");

  // One external target: H followed by H reclaims one of two blocks.
  CudaBackend external(internal_config, true);
  external.Initialize(4U);
  external.ApplyGate(H(2U));
  const std::uint64_t external_current =
      external.stats().gate_traces.back().allocated_bytes;
  external.ApplyGate(H(2U));
  const std::uint64_t two_block_payload = 8U * complex_bytes;
  const std::uint64_t two_block_indices = 2U * index_bytes;
  const std::uint64_t one_block_exact =
      4U * complex_bytes + index_bytes;
  const std::uint64_t external_counters = counter_bytes * 3U;
  const std::uint64_t external_next_directory = 4U * index_bytes;
  Check(external.stats().peak_allocated_bytes >=
            external_current + two_block_payload * 2U +
                two_block_indices * 2U + one_block_exact + external_counters +
                external_next_directory,
        "external peak includes next directory and exact shrink buffers");

  // Fully populated external mixing has no disappearing candidates. The
  // direct path still rebuilds the changed directory, but must avoid the
  // second packed-payload compaction copy and remain bitwise peer to the
  // forced full-compaction ablation.
  std::vector<std::complex<double>> full_state(16U);
  for (std::size_t index = 0U; index < full_state.size(); ++index) {
    full_state[index] = {static_cast<double>(index + 1U),
                         static_cast<double>(2U * index + 3U)};
  }
  BackendConfig external_ablation_config = internal_config;
  external_ablation_config.enable_external_all_active_direct_commit = false;
  CudaBackend external_direct(internal_config, true);
  CudaBackend external_full(external_ablation_config, true);
  external_direct.Initialize(4U);
  external_full.Initialize(4U);
  external_direct.ImportState(full_state);
  external_full.ImportState(full_state);
  external_direct.ApplyGate(H(2U));
  external_full.ApplyGate(H(2U));
  Check(RelativeL2(external_direct.ExportState(), external_full.ExportState()) <=
            1.0e-12,
        "external direct-commit and full-compaction paths are exact peers");
  Check(external_direct.stats().peak_allocated_bytes <
            external_full.stats().peak_allocated_bytes,
        "external all-active direct path avoids compaction payload copy");

  // Two external targets: HxH followed by HxH compacts four blocks to one.
  CudaBackend two_target(internal_config, true);
  two_target.Initialize(6U);
  two_target.ApplyGate(HadamardPair(4U, 5U));
  const std::uint64_t two_target_current =
      two_target.stats().gate_traces.back().allocated_bytes;
  two_target.ApplyGate(HadamardPair(4U, 5U));
  const std::uint64_t four_block_payload = 16U * complex_bytes;
  const std::uint64_t four_block_indices = 4U * index_bytes;
  const std::uint64_t two_target_next_directory = 16U * index_bytes;
  Check(two_target.stats().peak_allocated_bytes >=
            two_target_current + four_block_payload * 2U +
                four_block_indices * 2U + one_block_exact +
                external_counters + two_target_next_directory,
        "two-target peak includes next directory and exact shrink buffers");
}

void TestExternalDiagonalSupportNonexpanding(Precision precision) {
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  constexpr std::uint64_t kBlockSize = std::uint64_t{1} << kBlockBits;
  std::vector<std::complex<double>> initial(
      std::size_t{1} << kQubits, {0.0, -0.0});
  for (const std::uint64_t logical : {8U, 16U, 32U}) {
    for (std::uint64_t local = 0U; local < kBlockSize; ++local) {
      const double real =
          0.125 * static_cast<double>(1U + logical + local);
      const double imag =
          -0.0625 * static_cast<double>(1U + 2U * logical + local);
      initial[static_cast<std::size_t>(
          logical * kBlockSize + local)] = {real, imag};
    }
  }
  const std::vector<Gate> gates = {
      Rz(6U, 0.37, {{0U, true}}),
      Z(5U, {{7U, false}}),
      TwoTargetDiagonal(1U, 6U, {{7U, false}}),
      TwoTargetDiagonal(5U, 7U, {{0U, true}}),
  };

  for (const bool planner : {false, true}) {
    BackendConfig fast_config;
    fast_config.precision = precision;
    fast_config.block_bits = kBlockBits;
    fast_config.trace_nonzero_amplitudes = false;
    // Force signed-unit Z through the new diagonal path so the A/B covers
    // both general phases and an exactly signed diagonal matrix.
    fast_config.enable_certified_support_fast_path = false;
    fast_config.enable_deferred_monomial_epoch = false;
    fast_config.enable_active_id_orbit_planner = planner;
    fast_config.enable_external_diagonal_support_fast_path = true;
    fast_config.gate_trace_reserve = gates.size();
    BackendConfig slow_config = fast_config;
    slow_config.enable_external_diagonal_support_fast_path = false;

    CudaBackend fast(fast_config, true);
    CudaBackend slow(slow_config, true);
    DenseBackend reference(fast_config);
    fast.Initialize(kQubits);
    slow.Initialize(kQubits);
    reference.Initialize(kQubits);
    fast.ImportState(initial);
    slow.ImportState(initial);
    reference.ImportState(initial);
    for (const Gate& gate : gates) {
      fast.ApplyGate(gate);
      slow.ApplyGate(gate);
      reference.ApplyGate(gate);
      const std::string label =
          std::string(sparseq::ToString(precision)) +
          (planner ? " active-ID " : " directory ") + gate.name;
      const std::vector<std::complex<double>> fast_state =
          fast.ExportState();
      const std::vector<std::complex<double>> slow_state =
          slow.ExportState();
      Check(BitwiseEqual(fast_state, slow_state),
            label + " diagonal fast path is bitwise equal to generic CUDA");
      const double tolerance =
          precision == Precision::kFp32 ? 1.0e-6 : 1.0e-12;
      Check(RelativeL2(fast_state, reference.ExportState()) <= tolerance,
            label + " diagonal fast path matches the CPU oracle");

      const sparseq::GateTrace& trace =
          fast.stats().gate_traces.back();
      Check(trace.support_proof ==
                sparseq::SupportProofKind::
                    kDiagonalSupportNonexpanding &&
                trace.data_motion ==
                    sparseq::DataMotionKind::
                        kSparsePayloadSupportNonexpanding,
            label + " reports the exact nonexpanding support proof");
      Check(trace.candidate_blocks == trace.input_active_blocks &&
                trace.active_blocks == trace.input_active_blocks,
            label + " transforms only the pre-gate active block set");
      Check(trace.external_diagonal_support_fast_path_commits == 1U &&
                trace.external_all_active_direct_commits == 0U,
            label + " records exactly one diagonal fast-path publication");
      Check(!trace.orbit_activity_traced &&
                !trace.directory_materialized &&
                trace.structural_false_zero_events == 0U,
            label + " avoids candidate-orbit metadata without false zero");
      Check(
          slow.stats()
                  .gate_traces.back()
                  .external_diagonal_support_fast_path_commits == 0U &&
              slow.stats().gate_traces.back().support_proof ==
                  sparseq::SupportProofKind::kPostGateExactReduction,
          label + " same-binary ablation takes generic exact reduction");
    }
    Check(fast.stats().external_diagonal_support_fast_path_commits ==
              gates.size(),
          "diagonal fast-path aggregate counter matches gate count");
  }

  BackendConfig phased_config;
  phased_config.precision = precision;
  phased_config.block_bits = kBlockBits;
  phased_config.trace_nonzero_amplitudes = false;
  phased_config.trace_orbit_activity = false;
  phased_config.enable_certified_support_fast_path = true;
  phased_config.enable_deferred_monomial_epoch = true;
  phased_config.enable_block_phase_frame = true;
  phased_config.enable_external_diagonal_support_fast_path = true;
  phased_config.gate_trace_reserve = 3U;
  CudaBackend phased(phased_config, true);
  DenseBackend phased_reference(phased_config);
  phased.Initialize(kQubits);
  phased_reference.Initialize(kQubits);
  phased.ImportState(initial);
  phased_reference.ImportState(initial);
  phased.ApplyGate(S(7U));
  phased_reference.ApplyGate(S(7U));
  phased.ApplyGate(Rz(6U, -0.41));
  phased_reference.ApplyGate(Rz(6U, -0.41));
  Check(phased.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kDiagonalSupportNonexpanding &&
            phased.stats().gate_traces.back().metadata_program_flushed &&
            !phased.stats().gate_traces.back().phase_frame_materialized,
        "diagonal path flushes pending coordinates and preserves block phase");
  phased.ApplyGate(TwoTargetDiagonal(1U, 6U));
  phased_reference.ApplyGate(TwoTargetDiagonal(1U, 6U));
  const double phased_tolerance =
      precision == Precision::kFp32 ? 1.0e-6 : 1.0e-12;
  Check(RelativeL2(phased.ExportState(),
                   phased_reference.ExportState()) <= phased_tolerance,
        "diagonal path is exact with a retained block-phase frame");
}

void TestExternalDiagonalMemoryAndFaultEnvelope() {
  constexpr std::uint32_t kQubits = 14U;
  constexpr std::uint32_t kBlockBits = 8U;
  constexpr std::uint64_t kBlockSize = std::uint64_t{1} << kBlockBits;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  // Populate one side of every target-connected orbit. The generic path must
  // materialize twice as many candidates; a diagonal gate cannot populate
  // the absent side.
  for (std::uint64_t logical = 0U; logical < 32U; ++logical) {
    for (std::uint64_t local = 0U; local < kBlockSize; ++local) {
      state[static_cast<std::size_t>(
          logical * kBlockSize + local)] = {
          0.5 + static_cast<double>(local) / 1024.0,
          -0.25 - static_cast<double>(logical) / 256.0};
    }
  }

  BackendConfig fast_config;
  fast_config.precision = Precision::kFp64;
  fast_config.block_bits = kBlockBits;
  fast_config.trace_nonzero_amplitudes = false;
  fast_config.trace_orbit_activity = false;
  fast_config.enable_certified_support_fast_path = false;
  fast_config.enable_deferred_monomial_epoch = false;
  fast_config.enable_external_diagonal_support_fast_path = true;
  BackendConfig slow_config = fast_config;
  slow_config.enable_external_diagonal_support_fast_path = false;
  CudaBackend fast(fast_config, true);
  CudaBackend slow(slow_config, true);
  fast.Initialize(kQubits);
  slow.Initialize(kQubits);
  fast.ImportState(state);
  slow.ImportState(state);
  const Gate gate = Rz(13U, 0.44879895051282759);
  fast.ApplyGate(gate);
  slow.ApplyGate(gate);
  Check(BitwiseEqual(fast.ExportState(), slow.ExportState()),
        "diagonal memory A/B preserves bitwise state");
  Check(fast.stats().gate_traces.back().candidate_blocks == 32U &&
            slow.stats().gate_traces.back().candidate_blocks == 64U,
        "diagonal path prevents target-connected candidate doubling");
  Check(fast.stats().peak_allocated_bytes <
            slow.stats().peak_allocated_bytes,
        "diagonal support proof lowers exact temporary high-water memory");

  BackendConfig fault_config = fast_config;
  fault_config.block_bits = 2U;
  CudaBackend allocation_fault(fault_config, true);
  allocation_fault.Initialize(6U);
  const std::vector<std::complex<double>> before =
      allocation_fault.ExportState();
  CudaBackend::SetAllocationFailureCountdownForTesting(0);
  CheckThrows<std::bad_alloc>(
      [&allocation_fault] {
        allocation_fault.ApplyGate(Rz(5U, 0.37));
      },
      "diagonal transactional clone exposes allocation fault");
  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
  Check(allocation_fault.ExportState() == before &&
            allocation_fault.stats().gates_applied == 0U &&
            allocation_fault.stats()
                    .external_diagonal_support_fast_path_commits == 0U,
        "diagonal allocation failure preserves state and telemetry");
  allocation_fault.ApplyGate(Rz(5U, 0.37));
  Check(allocation_fault.stats()
            .external_diagonal_support_fast_path_commits == 1U,
        "diagonal allocation-fault retry commits once");

  CudaBackend publication_fault(fault_config, true);
  publication_fault.Initialize(6U);
  CudaBackend::SetPostPublicationFailureForTesting(true);
  CheckThrows<std::runtime_error>(
      [&publication_fault] {
        publication_fault.ApplyGate(Rz(5U, -0.51));
      },
      "diagonal post-publication fault is injected");
  CheckThrows<std::logic_error>(
      [&publication_fault] {
        static_cast<void>(publication_fault.ExportState());
      },
      "diagonal post-publication failure poisons observation");
  publication_fault.Initialize(6U);
  publication_fault.ApplyGate(Rz(5U, -0.51));
  Check(publication_fault.stats()
            .external_diagonal_support_fast_path_commits == 1U,
        "initialize recovers diagonal post-publication failure");
  CudaBackend::SetPostPublicationFailureForTesting(false);
}

void TestExternalDiagonalZeroAndNonfiniteEdges() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  config.enable_external_diagonal_support_fast_path = true;

  CudaBackend zero(config, true);
  zero.Initialize(5U);
  std::vector<std::complex<double>> signed_zero(
      32U, {-0.0, 0.0});
  zero.ImportState(signed_zero);
  zero.ApplyGate(Rz(4U, 0.37, {{0U, false}}));
  const sparseq::GateTrace& zero_trace =
      zero.stats().gate_traces.back();
  Check(zero_trace.support_proof ==
            sparseq::SupportProofKind::kDiagonalSupportNonexpanding &&
            zero_trace.candidate_blocks == 0U &&
            zero_trace.active_blocks == 0U,
        "diagonal fast path allocates no payload for signed-zero state");

  std::vector<std::complex<double>> mixed_signed_zero(
      32U, {0.0, 0.0});
  mixed_signed_zero[0U] = {1.0, 0.25};
  mixed_signed_zero[1U] = {-0.0, 0.0};
  mixed_signed_zero[2U] = {0.0, -0.0};
  BackendConfig generic_config = config;
  generic_config.enable_external_diagonal_support_fast_path = false;
  CudaBackend signed_zero_fast(config, true);
  CudaBackend signed_zero_generic(generic_config, true);
  signed_zero_fast.Initialize(5U);
  signed_zero_generic.Initialize(5U);
  signed_zero_fast.ImportState(mixed_signed_zero);
  signed_zero_generic.ImportState(mixed_signed_zero);
  const Gate two_target_diagonal =
      TwoTargetDiagonal(1U, 4U);
  signed_zero_fast.ApplyGate(two_target_diagonal);
  signed_zero_generic.ApplyGate(two_target_diagonal);
  Check(BitwiseEqual(signed_zero_fast.ExportState(),
                     signed_zero_generic.ExportState()),
        "two-target diagonal fast path preserves generic signed-zero bits");

  CudaBackend nonfinite(config, true);
  nonfinite.Initialize(5U);
  std::vector<std::complex<double>> exceptional(
      32U, {0.0, 0.0});
  exceptional[0U] = {
      std::numeric_limits<double>::quiet_NaN(), 0.0};
  exceptional[20U] = {
      std::numeric_limits<double>::infinity(), -0.0};
  nonfinite.ImportState(exceptional);
  nonfinite.ApplyGate(Rz(4U, -0.29));
  const sparseq::GateTrace& exceptional_trace =
      nonfinite.stats().gate_traces.back();
  Check(exceptional_trace.support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction &&
            exceptional_trace
                    .external_diagonal_support_fast_path_commits == 0U,
        "nonfinite diagonal state falls back to generic IEEE execution");
  Check(exceptional_trace.active_blocks != 0U &&
            exceptional_trace.structural_false_zero_events == 0U,
        "NaN and Inf remain conservatively active after diagonal fallback");
}

void TestGateWorkspaceReuseAblation() {
  BackendConfig base_config;
  base_config.precision = Precision::kFp64;
  base_config.block_bits = 2U;
  base_config.trace_nonzero_amplitudes = false;
  base_config.trace_orbit_activity = false;
  base_config.enable_certified_support_fast_path = false;
  base_config.enable_deferred_monomial_epoch = false;
  base_config.enable_block_phase_frame = false;
  base_config.enable_active_id_orbit_planner = true;
  base_config.enable_external_all_active_direct_commit = true;
  base_config.gate_trace_reserve = 1U;

  std::vector<std::complex<double>> full_state(64U);
  for (std::size_t index = 0U; index < full_state.size(); ++index) {
    full_state[index] = {
        static_cast<double>(index + 1U),
        0.25 + static_cast<double>(index % 7U)};
  }
  const Gate gate = H(5U);

  const auto allocation_boundaries =
      [&base_config, &full_state, &gate](bool reuse) {
        std::size_t allocation_failures = 0U;
        bool reached_success = false;
        for (std::int64_t countdown = 0; countdown < 12; ++countdown) {
          CudaBackend::SetAllocationFailureCountdownForTesting(-1);
          BackendConfig config = base_config;
          config.enable_gate_scratch_reuse = reuse;
          CudaBackend backend(config, true);
          backend.Initialize(6U);
          backend.ImportState(full_state);
          const std::vector<std::complex<double>> before =
              backend.ExportState();
          CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
          try {
            backend.ApplyGate(gate);
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            reached_success = true;
            break;
          } catch (const std::bad_alloc&) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            ++allocation_failures;
            Check(backend.ExportState() == before,
                  "gate-workspace allocation failure preserves exact state");
            Check(backend.stats().gates_applied == 0U,
                  "gate-workspace allocation failure publishes no trace");
          } catch (...) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            throw;
          }
        }
        Check(reached_success,
              "gate-workspace allocation sweep reaches direct publication");
        return allocation_failures;
      };

  const std::size_t reuse_on_allocations = allocation_boundaries(true);
  const std::size_t reuse_off_allocations = allocation_boundaries(false);
  Check(reuse_on_allocations == 3U,
        "workspace reuse leaves only candidate payload, IDs, and phases");
  Check(reuse_off_allocations == reuse_on_allocations + 3U,
        "same-binary workspace ablation restores counter and orbit churn");

  BackendConfig reuse_on_config = base_config;
  reuse_on_config.enable_gate_scratch_reuse = true;
  BackendConfig reuse_off_config = base_config;
  reuse_off_config.enable_gate_scratch_reuse = false;
  CudaBackend reuse_on(reuse_on_config, true);
  CudaBackend reuse_off(reuse_off_config, true);
  reuse_on.Initialize(6U);
  reuse_off.Initialize(6U);
  reuse_on.ImportState(full_state);
  reuse_off.ImportState(full_state);
  reuse_on.ApplyGate(gate);
  reuse_off.ApplyGate(gate);
  Check(reuse_on.ExportState() == reuse_off.ExportState(),
        "workspace toggle is bitwise exact on direct publication");
  const std::uint64_t large_workspace_bytes =
      reuse_on.stats().gate_traces.back().allocated_bytes;
  Check(large_workspace_bytes >
            reuse_off.stats().gate_traces.back().allocated_bytes,
        "persistent workspace remains visible in allocated-byte telemetry");

  reuse_on.Initialize(3U);
  Check(reuse_on.stats().peak_allocated_bytes < large_workspace_bytes,
        "reinitialize releases capacity inherited from a larger state");
  reuse_on.ApplyGate(H(2U));
  Check(reuse_on.stats().gates_applied == 1U,
        "reinitialized workspace remains usable");

  // Equal target-partner blocks make H cancel exactly in one output of every
  // external orbit.  This forces the deterministic planner compaction path,
  // whose five uint64 metadata arrays share one retained allocation.
  std::vector<std::complex<double>> cancelling_state(64U);
  constexpr std::uint64_t kTargetLogicalMask = std::uint64_t{1} << 3U;
  for (std::uint64_t logical = 0U; logical < 16U; ++logical) {
    const std::uint64_t canonical = logical & ~kTargetLogicalMask;
    for (std::uint64_t local = 0U; local < 4U; ++local) {
      cancelling_state[static_cast<std::size_t>(logical * 4U + local)] = {
          static_cast<double>(canonical * 4U + local + 1U),
          0.125 * static_cast<double>(local + 1U)};
    }
  }
  const auto fallback_allocation_boundaries =
      [&base_config, &cancelling_state, &gate](bool warm_workspace) {
        std::size_t allocation_failures = 0U;
        bool reached_success = false;
        for (std::int64_t countdown = 0; countdown < 24; ++countdown) {
          CudaBackend::SetAllocationFailureCountdownForTesting(-1);
          BackendConfig config = base_config;
          config.enable_gate_scratch_reuse = true;
          CudaBackend backend(config, true);
          backend.Initialize(6U);
          backend.ImportState(cancelling_state);
          if (warm_workspace) {
            backend.ApplyGate(gate);
            backend.ImportState(cancelling_state);
          }
          const std::vector<std::complex<double>> before =
              backend.ExportState();
          CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
          try {
            backend.ApplyGate(gate);
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            reached_success = true;
            break;
          } catch (const std::bad_alloc&) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            ++allocation_failures;
            Check(backend.ExportState() == before,
                  "compaction-scratch failure preserves exact state");
            Check(backend.stats().gates_applied == 0U,
                  "compaction-scratch failure publishes no gate");
          } catch (...) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            throw;
          }
        }
        Check(reached_success,
              "compaction-scratch allocation sweep reaches success");
        return allocation_failures;
      };
  const std::size_t cold_fallback_allocations =
      fallback_allocation_boundaries(false);
  const std::size_t warm_fallback_allocations =
      fallback_allocation_boundaries(true);
  Check(cold_fallback_allocations == warm_fallback_allocations + 2U,
        "warm deterministic compaction reuses metadata and CUB buffers");

  BackendConfig pooled_config = base_config;
  pooled_config.enable_gate_scratch_reuse = true;
  CudaBackend pooled(pooled_config, true);
  pooled.Initialize(6U);
  pooled.ImportState(cancelling_state);
  const std::uint64_t pre_growth_allocated =
      pooled.stats().peak_allocated_bytes;
  pooled.ApplyGate(gate);
  const std::uint64_t cold_peak = pooled.stats().peak_allocated_bytes;
  const std::uint64_t cold_committed_allocated =
      pooled.stats().gate_traces.back().allocated_bytes;
  pooled.ImportState(cancelling_state);
  const std::uint64_t retained_allocated =
      pooled.stats().peak_allocated_bytes;
  constexpr std::uint64_t kCandidateBlocks = 16U;
  constexpr std::uint64_t kCompactionMetadataArrays = 5U;
  const std::uint64_t exact_metadata_bytes =
      kCandidateBlocks * kCompactionMetadataArrays * sizeof(std::uint64_t);
  Check(retained_allocated >
            pre_growth_allocated + exact_metadata_bytes,
        "retained-byte telemetry includes exact metadata and nonempty CUB "
        "high-water capacity");
  pooled.ApplyGate(gate);
  Check(pooled.stats().gate_traces.back().allocated_bytes ==
            cold_committed_allocated,
        "cold and warm compaction publish identical retained allocation");
  Check(pooled.stats().peak_allocated_bytes == cold_peak,
        "cold growth and warm reuse have identical exact peak accounting");

  // Warm a deliberately smaller metadata/CUB high-water mark, then force a
  // larger compaction and fail at a downstream backend-owned allocation.  By
  // that point the larger replacement metadata workspace has been allocated
  // locally, but a shrink allocation has not published the gate.  Re-importing
  // the same state exposes CurrentAllocatedBytes(): a premature workspace
  // commit would make this value larger than the pre-failure baseline.
  std::vector<std::complex<double>> small_cancelling_state(64U);
  for (const std::uint64_t logical :
       {std::uint64_t{0U}, kTargetLogicalMask}) {
    for (std::uint64_t local = 0U; local < 4U; ++local) {
      small_cancelling_state[
          static_cast<std::size_t>(logical * 4U + local)] = {
          static_cast<double>(local + 1U),
          0.125 * static_cast<double>(local + 1U)};
    }
  }
  CudaBackend transactional_growth(pooled_config, true);
  transactional_growth.Initialize(6U);
  transactional_growth.ImportState(small_cancelling_state);
  transactional_growth.ApplyGate(gate);
  transactional_growth.ImportState(cancelling_state);
  const std::uint64_t small_pool_allocated =
      transactional_growth.stats().peak_allocated_bytes;
  const std::vector<std::complex<double>> before_growth_failure =
      transactional_growth.ExportState();
  Check(cold_fallback_allocations > 1U,
        "cold compaction exposes downstream allocation boundaries");
  CudaBackend::SetAllocationFailureCountdownForTesting(
      static_cast<std::int64_t>(cold_fallback_allocations - 2U));
  CheckThrows<std::bad_alloc>(
      [&transactional_growth, &gate] {
        transactional_growth.ApplyGate(gate);
      },
      "downstream failure rejects a larger transactional workspace");
  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
  Check(BitwiseEqual(transactional_growth.ExportState(),
                     before_growth_failure),
        "larger workspace failure preserves the exact old generation");
  Check(transactional_growth.stats().gates_applied == 0U,
        "larger workspace failure publishes no trace");
  transactional_growth.ImportState(cancelling_state);
  Check(transactional_growth.stats().peak_allocated_bytes ==
            small_pool_allocated,
        "larger workspace failure preserves the smaller retained pool");

  pooled.Initialize(3U);
  Check(pooled.stats().peak_allocated_bytes < retained_allocated,
        "reinitialize releases retained compaction metadata and CUB capacity");
  pooled.ApplyGate(H(2U));
  Check(pooled.stats().gates_applied == 1U,
        "backend remains usable after releasing compaction workspaces");

  for (const Precision precision : {Precision::kFp32, Precision::kFp64}) {
    for (const std::uint32_t geometry : {1U, 3U}) {
      constexpr std::uint32_t kGeometryQubits = 7U;
      const std::uint64_t geometry_block_size =
          std::uint64_t{1} << geometry;
      const std::uint64_t geometry_logical_blocks =
          std::uint64_t{1} << (kGeometryQubits - geometry);
      const std::uint64_t geometry_target_mask =
          std::uint64_t{1} << (6U - geometry);
      std::vector<std::complex<double>> geometry_state(128U);
      for (std::uint64_t logical = 0U;
           logical < geometry_logical_blocks; ++logical) {
        const std::uint64_t canonical =
            logical & ~geometry_target_mask;
        for (std::uint64_t local = 0U;
             local < geometry_block_size; ++local) {
          geometry_state[static_cast<std::size_t>(
              logical * geometry_block_size + local)] = {
              static_cast<double>(
                  canonical * geometry_block_size + local + 1U),
              0.0625 * static_cast<double>(local + 1U)};
        }
      }
      BackendConfig geometry_on_config = base_config;
      geometry_on_config.precision = precision;
      geometry_on_config.block_bits = geometry;
      geometry_on_config.enable_gate_scratch_reuse = true;
      BackendConfig geometry_off_config = geometry_on_config;
      geometry_off_config.enable_gate_scratch_reuse = false;
      CudaBackend geometry_on(geometry_on_config, true);
      CudaBackend geometry_off(geometry_off_config, true);
      geometry_on.Initialize(kGeometryQubits);
      geometry_off.Initialize(kGeometryQubits);
      geometry_on.ImportState(geometry_state);
      geometry_off.ImportState(geometry_state);
      geometry_on.ApplyGate(H(6U));
      geometry_off.ApplyGate(H(6U));
      const std::string label =
          std::string(sparseq::ToString(precision)) + " b" +
          std::to_string(geometry);
      Check(BitwiseEqual(geometry_on.ExportState(),
                         geometry_off.ExportState()),
            label + " compaction pooling is bitwise exact");
      const sparseq::GateTrace& trace =
          geometry_on.stats().gate_traces.back();
      Check(trace.candidate_blocks == geometry_logical_blocks &&
                trace.active_blocks == geometry_logical_blocks / 2U &&
                trace.structural_zero_decisions ==
                    geometry_logical_blocks / 2U,
            label + " compaction pooling preserves exact reclamation");
    }
  }
}

void TestInternalSubnormalReclamation() {
  for (const Precision precision : {Precision::kFp32, Precision::kFp64}) {
    for (const Gate& gate :
         {ComplexUnderflowGate(0U), HadamardPair(0U, 1U)}) {
      BackendConfig config;
      config.precision = precision;
      config.block_bits = 2U;
      CudaBackend sparse(config, true);
      sparse.Initialize(2U);
      std::vector<std::complex<double>> state(4U, {0.0, 0.0});
      state[0] = precision == Precision::kFp32
                     ? std::complex<double>{static_cast<double>(
                                                std::numeric_limits<
                                                    float>::denorm_min()),
                                            0.0}
                     : std::complex<double>{
                           std::numeric_limits<double>::denorm_min(), 0.0};
      sparse.ImportState(state);
      sparse.ApplyGate(gate);
      const std::string scenario =
          std::string(sparseq::ToString(precision)) + ' ' + gate.name;
      Check(sparse.stats().gate_traces.back().active_blocks == 0U,
            scenario + " underflow reclaims its zero block");
      const std::vector<std::complex<double>> output = sparse.ExportState();
      Check(std::all_of(output.begin(), output.end(),
                        [](std::complex<double> value) {
                          return value.real() == 0.0 && value.imag() == 0.0;
                        }),
            scenario + " underflow exports an exact zero state");
    }
  }
}

void TestAllocationFailureStrongGuarantee() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  config.trace_nonzero_amplitudes = false;

  const auto exercise = [&config](std::uint32_t qubits, const Gate& gate,
                                  const std::string& label) {
    std::size_t observed_failures = 0U;
    bool reached_success = false;
    for (std::int64_t countdown = 0; countdown < 20; ++countdown) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      CudaBackend backend(config, true);
      backend.Initialize(qubits);
      backend.ApplyGate(gate);
      const std::vector<std::complex<double>> before = backend.ExportState();
      const std::uint64_t gates_before = backend.stats().gates_applied;
      CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
      try {
        backend.ApplyGate(gate);
        CudaBackend::SetAllocationFailureCountdownForTesting(-1);
        reached_success = true;
        break;
      } catch (const std::bad_alloc&) {
        CudaBackend::SetAllocationFailureCountdownForTesting(-1);
        ++observed_failures;
        Check(backend.ExportState() == before,
              label + " allocation failure preserves the exact old state");
        Check(backend.stats().gates_applied == gates_before,
              label + " failed pre-commit gate emits no completed trace");
      } catch (...) {
        CudaBackend::SetAllocationFailureCountdownForTesting(-1);
        throw;
      }
    }
    Check(reached_success,
          label + " fault sweep eventually reaches the commit path");
    Check(observed_failures >= 10U,
          label + " fault sweep covers next-directory and shrink allocations");
  };

  exercise(6U, H(4U), "one-external-target");
  exercise(6U, HadamardPair(4U, 5U), "two-external-target");

  BackendConfig planner_config = config;
  planner_config.trace_orbit_activity = false;
  planner_config.enable_active_id_orbit_planner = true;
  std::size_t planner_failures = 0U;
  bool planner_success = false;
  for (std::int64_t countdown = 0; countdown < 40; ++countdown) {
    CudaBackend::SetAllocationFailureCountdownForTesting(-1);
    CudaBackend backend(planner_config, true);
    backend.Initialize(6U);
    backend.ApplyGate(H(4U));
    const std::vector<std::complex<double>> before = backend.ExportState();
    const std::vector<std::uint64_t> layout_before =
        backend.ExportPhysicalLogicalIdsForTesting();
    const std::uint64_t gates_before = backend.stats().gates_applied;
    CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
    try {
      backend.ApplyGate(H(4U));
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      planner_success = true;
      Check(backend.ExportPhysicalLogicalIdsForTesting() ==
                std::vector<std::uint64_t>{0U},
            "active-ID deterministic compaction retry reclaims and sorts");
      break;
    } catch (const std::bad_alloc&) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      ++planner_failures;
      Check(backend.ExportState() == before,
            "active-ID compaction allocation failure preserves exact state");
      Check(backend.ExportPhysicalLogicalIdsForTesting() == layout_before,
            "active-ID compaction allocation failure preserves layout");
      Check(backend.stats().gates_applied == gates_before,
            "active-ID compaction allocation failure emits no trace");
    } catch (...) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      throw;
    }
  }
  Check(planner_success,
        "active-ID compaction fault sweep eventually commits");
  Check(planner_failures >= 10U,
        "active-ID compaction fault sweep covers transactional outputs and "
        "the combined scan/sort/gather workspace");

  const auto exercise_certified =
      [&config](const Gate& gate, const std::string& label,
                bool allocates_transactional_scratch) {
        std::size_t observed_failures = 0U;
        bool reached_success = false;
        for (std::int64_t countdown = 0; countdown < 10; ++countdown) {
          CudaBackend::SetAllocationFailureCountdownForTesting(-1);
          CudaBackend backend(config, true);
          backend.Initialize(5U);
          const std::vector<std::complex<double>> before =
              backend.ExportState();
          CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
          try {
            backend.ApplyGate(gate);
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            reached_success = true;
            break;
          } catch (const std::bad_alloc&) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            ++observed_failures;
            Check(backend.ExportState() == before,
                  label + " allocation failure preserves exact old state");
            Check(backend.stats().gates_applied == 0U,
                  label + " failed transaction emits no completed trace");
          } catch (...) {
            CudaBackend::SetAllocationFailureCountdownForTesting(-1);
            throw;
          }
        }
        Check(reached_success,
              label + " fault sweep eventually reaches the commit path");
        if (allocates_transactional_scratch) {
          Check(observed_failures >= 2U,
                label + " fault sweep covers certified-path allocations");
        } else {
          // The common per-gate telemetry counter is still device-allocated,
          // but the former full packed-payload clone is not. A short sweep
          // must therefore fail only at that common allocation boundary.
          Check(observed_failures <= 1U,
                label + " certificate avoids a payload-clone allocation");
        }
      };
  exercise_certified(Swap(0U, 1U), "internal-certified", false);
  exercise_certified(X(4U), "external-certified", true);
  exercise_certified(S(4U), "external-phase-certified", true);
  exercise_certified(Swap(3U, 4U), "external-two-target-certified", true);
  exercise_certified(PhasedCycle(3U, 4U),
                     "external-two-target-phase-certified", true);

  std::size_t lazy_materialization_failures = 0U;
  bool lazy_materialization_success = false;
  for (std::int64_t countdown = 0; countdown < 40; ++countdown) {
    CudaBackend::SetAllocationFailureCountdownForTesting(-1);
    BackendConfig lazy_config = config;
    lazy_config.trace_orbit_activity = false;
    CudaBackend backend(lazy_config, true);
    backend.Initialize(6U);
    std::vector<std::complex<double>> state(64U, {0.0, 0.0});
    state[1U] = {0.25, -0.5};
    state[17U] = {-0.75, 0.125};
    state[38U] = {0.375, 0.25};
    backend.ImportState(state);
    backend.ApplyGate(S(4U));
    backend.ApplyGate(X(5U));
    const std::vector<std::complex<double>> before = backend.ExportState();
    const std::uint64_t gates_before = backend.stats().gates_applied;
    CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
    try {
      backend.ApplyGate(H(5U));
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      lazy_materialization_success = true;
      break;
    } catch (const std::bad_alloc&) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      ++lazy_materialization_failures;
      Check(backend.ExportState() == before,
            "lazy materialization allocation failure preserves logical state");
      Check(backend.stats().gates_applied == gates_before,
            "lazy materialization failure emits no completed gate trace");
    } catch (...) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      throw;
    }
  }
  Check(lazy_materialization_success,
        "lazy materialization fault sweep eventually commits");
  Check(lazy_materialization_failures >= 8U,
        "lazy materialization fault sweep covers phase, directory, and "
        "generic output allocations");

  std::size_t internal_failures = 0U;
  bool internal_success = false;
  for (std::int64_t countdown = 0; countdown < 16; ++countdown) {
    CudaBackend::SetAllocationFailureCountdownForTesting(-1);
    BackendConfig internal_config = config;
    internal_config.precision = Precision::kFp32;
    CudaBackend backend(internal_config, true);
    backend.Initialize(3U);
    std::vector<std::complex<double>> state(8U, {0.0, 0.0});
    state[0] = {1.0, 0.0};
    state[4] = {
        static_cast<double>(std::numeric_limits<float>::denorm_min()), 0.0};
    backend.ImportState(state);
    const std::vector<std::complex<double>> before = backend.ExportState();
    CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
    try {
      backend.ApplyGate(HadamardPair(0U, 1U));
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      internal_success = true;
      break;
    } catch (const std::bad_alloc&) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      ++internal_failures;
      Check(backend.ExportState() == before,
            "internal underflow allocation failure preserves old state");
      Check(backend.stats().gates_applied == 0U,
            "failed internal underflow transaction emits no trace");
    } catch (...) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      throw;
    }
  }
  Check(internal_success,
        "internal underflow fault sweep eventually commits");
  Check(internal_failures >= 8U,
        "internal underflow fault sweep covers exact shrink allocations");
  CheckThrows<std::invalid_argument>(
      [] { CudaBackend::SetAllocationFailureCountdownForTesting(-2); },
      "invalid CUDA allocation fault countdown is rejected");
  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
}

void TestPostPublicationFailurePoisonsBackend() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  CudaBackend backend(config, true);
  backend.Initialize(4U);

  CudaBackend::SetPostPublicationFailureForTesting(true);
  CheckThrows<std::runtime_error>(
      [&backend] { backend.ApplyGate(X(3U)); },
      "post-publication fault is injected after gate semantics");
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.ExportState()); },
      "poisoned backend rejects export rather than exposing partial state");
  CheckThrows<std::logic_error>(
      [&backend] { backend.ApplyGate(X(3U)); },
      "poisoned backend rejects retry that could double-apply a gate");

  std::vector<std::complex<double>> replacement(16U, {0.0, 0.0});
  replacement[0U] = {1.0, 0.0};
  backend.ImportState(replacement);
  backend.ApplyGate(X(3U));
  Check(backend.Amplitude(8U) == std::complex<double>{1.0, 0.0},
        "successful import explicitly recovers a poisoned backend");
  CudaBackend::SetPostPublicationFailureForTesting(false);
}

void TestSparseImportedSupportAndExactZero() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.block_bits = 2U;
  CudaBackend sparse(config, true);
  DenseBackend cpu(config);
  sparse.Initialize(5U);
  cpu.Initialize(5U);
  std::vector<std::complex<double>> state(32U, {0.0, 0.0});
  state[1] = {0.25, -0.5};
  state[19] = {-0.75, 0.25};
  sparse.ImportState(state);
  cpu.ImportState(state);
  const std::vector<Gate> gates = {H(1U), X(4U), Rz(0U, -0.9),
                                   X(3U, {{4U, false}})};
  for (const Gate& gate : gates) {
    sparse.ApplyGate(gate);
    cpu.ApplyGate(gate);
  }
  Check(RelativeL2(sparse.ExportState(), cpu.ExportState()) <= 1.0e-12,
        "arbitrary imported sparse support round-trips through low/high gates");

  std::vector<std::complex<double>> exact_zero(32U, {0.0, -0.0});
  sparse.ImportState(exact_zero);
  sparse.ApplyGate(H(4U));
  Check(sparse.stats().gate_traces.back().active_blocks == 0U,
        "signed-zero state allocates no payload blocks");
  Check(sparse.stats().gate_traces.back().nonzero_amplitudes == 0U,
        "signed zeros remain exact zeros");
}

void TestValidationAndSampling() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  CudaBackend dense(config, false);
  Check(dense.name() == "dense_cuda", "dense backend name is stable");
  CheckThrows<std::logic_error>(
      [&dense] { static_cast<void>(dense.ExportState()); },
      "uninitialized export is rejected");
  dense.Initialize(3U);
  Gate invalid;
  invalid.name = "three-target";
  invalid.targets = {0U, 1U, 2U};
  invalid.matrix.assign(64U, {0.0, 0.0});
  CheckThrows<std::invalid_argument>(
      [&dense, &invalid] { dense.ApplyGate(invalid); },
      "unsupported target count is rejected by common validation");
  dense.ApplyGate(H(2U));
  const std::vector<std::uint64_t> samples = dense.Sample(128U, 17U);
  Check(samples.size() == 128U, "CUDA backend returns requested samples");
  for (const std::uint64_t sample : samples) {
    Check(sample == 0U || sample == 4U,
          "samples only select supported basis states");
  }
  CheckThrows<std::out_of_range>(
      [&dense] { static_cast<void>(dense.Amplitude(8U)); },
      "CUDA amplitude bounds are checked");

  std::vector<std::complex<double>> tiny_state(8U, {0.0, 0.0});
  tiny_state[3U] = {std::numeric_limits<double>::denorm_min(), 0.0};
  for (const bool sparse_mode : {false, true}) {
    CudaBackend tiny(config, sparse_mode);
    tiny.Initialize(3U);
    tiny.ImportState(tiny_state);
    const std::vector<std::uint64_t> tiny_samples = tiny.Sample(16U, 91U);
    Check(std::all_of(tiny_samples.begin(), tiny_samples.end(),
                      [](std::uint64_t sample) { return sample == 3U; }),
          std::string(sparse_mode ? "sparse" : "dense") +
              " CUDA sampling scales FP64 subnormal probabilities");

    std::vector<std::complex<double>> large_state(8U, {0.0, 0.0});
    large_state[6U] = {std::numeric_limits<double>::max(),
                       std::numeric_limits<double>::max()};
    tiny.ImportState(large_state);
    const std::vector<std::uint64_t> large_samples = tiny.Sample(16U, 92U);
    Check(std::all_of(large_samples.begin(), large_samples.end(),
                      [](std::uint64_t sample) { return sample == 6U; }),
          std::string(sparse_mode ? "sparse" : "dense") +
              " CUDA sampling scales large finite amplitudes");
  }

  BackendConfig capped_config = config;
  capped_config.max_export_amplitudes = 1U;
  CudaBackend capped(capped_config, false);
  capped.Initialize(3U);
  Check(capped.Sample(0U, 93U).empty(),
        "zero-count CUDA sampling does not require state export");

  CudaBackend move_source(config, true);
  move_source.Initialize(3U);
  move_source.ApplyGate(X(2U));
  CudaBackend move_destination(std::move(move_source));
  Check(move_destination.Amplitude(4U) ==
            std::complex<double>{1.0, 0.0},
        "CUDA move construction preserves sparse state");
  CheckThrows<std::logic_error>(
      [&move_source] { static_cast<void>(move_source.ExportState()); },
      "moved-from CUDA backend rejects state access");

  CudaBackend sparse(config, true);
  Check(sparse.name() == "block_sparse_cuda",
        "sparse backend name is stable");
  sparse.Initialize(2U);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::complex<double>> exceptional = {
      {nan, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
  sparse.ImportState(exceptional);
  sparse.ApplyGate(Rz(0U, 0.0));
  Check(sparse.stats().gate_traces.back().active_blocks == 1U,
        "NaN is conservatively active rather than pruned");
}

void TestFp32ClassificationAfterConversion() {
  BackendConfig config;
  config.precision = Precision::kFp32;
  config.block_bits = 1U;
  CudaBackend sparse(config, true);
  sparse.Initialize(3U);

  std::vector<std::complex<double>> underflow(8U, {0.0, -0.0});
  underflow[6] = {1.0e-300, -1.0e-300};
  sparse.ImportState(underflow);
  sparse.ApplyGate(Rz(0U, 0.0));
  Check(sparse.stats().gate_traces.back().active_blocks == 0U,
        "FP32 underflow is classified after narrowing and omitted");
  Check(sparse.stats().gate_traces.back().nonzero_amplitudes == 0U,
        "FP32 underflow does not create a false active amplitude");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<std::complex<double>> exceptional(8U, {0.0, 0.0});
  exceptional[0] = {nan, 0.0};
  exceptional[6] = {infinity, 0.0};
  sparse.ImportState(exceptional);
  sparse.ApplyGate(X(2U));
  Check(sparse.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "nonfinite state rejects direct block-monomial execution");
  Check(sparse.stats().gate_traces.back().active_blocks > 0U,
        "FP32 NaN and Inf blocks are conservatively retained");
  Check(sparse.stats().gate_traces.back().nonzero_amplitudes > 0U,
        "FP32 NaN and Inf count as active amplitudes");

  // A trace-off generic internal gate intentionally does not initialize the
  // orbit-count scratch.  The subsequent nonfinite certificate must clear its
  // own scratch before deciding whether an external monomial is safe.
  BackendConfig trace_off_config = config;
  trace_off_config.trace_orbit_activity = false;
  CudaBackend trace_off(trace_off_config, true);
  trace_off.Initialize(3U);
  trace_off.ImportState(exceptional);
  trace_off.ApplyGate(H(0U));
  trace_off.ApplyGate(X(2U));
  Check(trace_off.stats().gate_traces.back().support_proof ==
            sparseq::SupportProofKind::kPostGateExactReduction,
        "trace-off nonfinite scan rejects external monomial safely");
}

void TestZeroBitBlockGeometry(Precision precision) {
  constexpr std::uint32_t kQubits = 20U;
  std::vector<std::complex<double>> initial(
      std::size_t{1} << kQubits, {0.0, 0.0});
  initial[0U] = {1.0, 0.0};
  const std::vector<Gate> gates = {
      X(19U),
      H(0U),
      X(17U, {{0U, true}}),
      S(18U),
      Swap(1U, 19U),
      H(15U, {{18U, false}}),
      HadamardPair(3U, 16U),
      PhasedCycle(2U, 14U, {{0U, true}}),
      H(0U),
  };
  CompareWithCpu(
      precision, true, 0U, initial, gates,
      "zero-bit blocks q20 " + std::string(sparseq::ToString(precision)));
}

void TestBackendInternalStructuralZeroAuthority() {
  for (const bool planner : {false, true}) {
    BackendConfig config;
    config.precision = Precision::kFp64;
    config.block_bits = 1U;
    config.enable_active_id_orbit_planner = planner;
    config.gate_trace_reserve = 2U;

    CudaBackend sparse(config, true);
    sparse.Initialize(3U);
    sparse.ApplyGate(H(2U));
    CudaBackend::SetStructuralZeroMisclassificationForTesting(true);
    sparse.ApplyGate(H(2U));
    CudaBackend::SetStructuralZeroMisclassificationForTesting(false);

    const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
    const std::string label =
        planner ? "active-ID CUDA audit" : "directory CUDA audit";
    Check(trace.structural_zero_authority ==
              sparseq::StructuralZeroAuthority::
                  kExactCandidatePayloadWitness,
          label + " identifies exact candidate-payload authority");
    Check(trace.structural_zero_decisions == 2U &&
              trace.structural_false_zero_events == 1U,
          label + " records the true zero and injected false decision");
    Check(sparse.stats().structural_zero_decisions == 2U &&
              sparse.stats().structural_false_zero_events == 1U,
          label + " aggregates backend-internal audit counters");
    Check(sparse.stats().gate_traces.front().structural_zero_decisions == 0U,
          label + " does not invent decisions on all-active publication");
    Check(std::abs(sparse.Amplitude(0U) -
                   std::complex<double>{1.0, 0.0}) <= 1.0e-12 &&
              sparse.stats().gate_traces.back().active_blocks == 1U,
          label + " vetoes the false zero and preserves H squared");
  }

  BackendConfig dense_config;
  dense_config.precision = Precision::kFp64;
  dense_config.block_bits = 1U;
  CudaBackend dense(dense_config, false);
  dense.Initialize(3U);
  dense.ApplyGate(H(2U));
  Check(dense.stats().structural_zero_authority ==
            sparseq::StructuralZeroAuthority::kNotApplicable &&
            dense.stats().structural_zero_decisions == 0U &&
            dense.stats().structural_false_zero_events == 0U,
        "dense CUDA reports no structural deletion authority");
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::cout << "SKIP: no CUDA device is available\n";
    return 0;
  }

  try {
    TestDenseAndSparseGateCoverage(Precision::kFp64);
    TestDenseAndSparseGateCoverage(Precision::kFp32);
    TestTwoTargetBlockPlacements(Precision::kFp64);
    TestTwoTargetBlockPlacements(Precision::kFp32);
    TestAsymmetricTwoTargetOrdering();
    TestCertifiedSupportFastPaths();
    TestZeroEstimatorTelemetryIsCostOnly();
    TestDeferredMetadataProgramStateTransitions();
    TestFusedPhaseAwareMixing();
    TestActiveIdOrbitPlannerDifferential(Precision::kFp64);
    TestActiveIdOrbitPlannerDifferential(Precision::kFp32);
    TestSortedInversePublicationAblation();
    TestPlannerExternalAllActiveDirectCommit();
    TestActiveIdDeterministicCompactionLayout(Precision::kFp64);
    TestActiveIdDeterministicCompactionLayout(Precision::kFp32);
    TestActiveIdDirectoryFreeInitializeAndImport();
    TestActiveIdEmptyImportGenericGates();
    TestActiveIdTraceMonomialPlannerDifferential();
    TestActiveIdQ62CapacityAndTrace();
    TestActiveIdTraceMonomialFailureRollback();
    TestActiveIdSortedInverseFailureRollback(Precision::kFp64);
    TestActiveIdSortedInverseFailureRollback(Precision::kFp32);
    TestAffinePhaseCompilerEligibleEpoch(Precision::kFp64);
    TestAffinePhaseCompilerEligibleEpoch(Precision::kFp32);
    TestAffinePhaseCompilerRejectsNonclosedActions(Precision::kFp64);
    TestAffinePhaseCompilerRejectsNonclosedActions(Precision::kFp32);
    TestAffinePhaseCompilerCapBoundary(Precision::kFp64);
    TestAffinePhaseCompilerCapBoundary(Precision::kFp32);
    TestAffinePhaseCompilerLongRandomizedEpoch(Precision::kFp64);
    TestAffinePhaseCompilerLongRandomizedEpoch(Precision::kFp32);
    TestDeferredMetadataProgramDefaultCapBoundary();
    TestControlledExternalTwoTargetMonomial(Precision::kFp64);
    TestControlledExternalTwoTargetMonomial(Precision::kFp32);
    TestExternalPhasedMonomialOrbitOwnership(Precision::kFp64);
    TestExternalPhasedMonomialOrbitOwnership(Precision::kFp32);
    TestExternalMonomialFiniteEdges();
    TestEligibleOrbitAccounting();
    TestShrinkPeakAccounting();
    TestExternalDiagonalSupportNonexpanding(Precision::kFp64);
    TestExternalDiagonalSupportNonexpanding(Precision::kFp32);
    TestExternalDiagonalMemoryAndFaultEnvelope();
    TestExternalDiagonalZeroAndNonfiniteEdges();
    TestGateWorkspaceReuseAblation();
    TestInternalSubnormalReclamation();
    TestAllocationFailureStrongGuarantee();
    TestPostPublicationFailurePoisonsBackend();
    TestSparseHighTargetExpansionAndCancellation();
    TestSparseImportedSupportAndExactZero();
    TestValidationAndSampling();
    TestFp32ClassificationAfterConversion();
    TestZeroBitBlockGeometry(Precision::kFp64);
    TestZeroBitBlockGeometry(Precision::kFp32);
    TestBackendInternalStructuralZeroAuthority();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    ++failures;
  }
  if (failures != 0) {
    std::cerr << failures << " CUDA backend test(s) failed\n";
    return 1;
  }
  std::cout << "CUDA backend integration tests passed\n";
  return 0;
}
