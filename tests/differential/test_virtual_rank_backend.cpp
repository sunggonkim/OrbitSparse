#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sparseq/dense_backend.hpp"
#include "sparseq/virtual_rank_backend.hpp"
#include "sparseq/workloads.hpp"

namespace {

using sparseq::BackendConfig;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;
using sparseq::orbitscale::GateAttemptOutcome;
using sparseq::orbitscale::VirtualEpochTrace;
using sparseq::orbitscale::VirtualFault;
using sparseq::orbitscale::VirtualFaultKind;
using sparseq::orbitscale::VirtualOwnershipEntry;
using sparseq::orbitscale::VirtualProtocolCounters;
using sparseq::orbitscale::VirtualRankBackend;
using sparseq::orbitscale::VirtualRankBackendConfig;
using sparseq::orbitscale::VirtualRankStoreEntry;

constexpr std::uint32_t kQubits = 6U;
constexpr std::uint32_t kBlockBits = 2U;
constexpr double kUnitaryConstructionTolerance = 5.0e-13;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

[[nodiscard]] bool IsExactZero(
    const std::complex<double>& value) noexcept {
  return value.real() == 0.0 && value.imag() == 0.0;
}

[[nodiscard]] bool IsFinite(
    const std::complex<double>& value) noexcept {
  return std::isfinite(value.real()) &&
         std::isfinite(value.imag());
}

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  Check(exponent < std::numeric_limits<std::uint64_t>::digits,
        "test power-of-two exponent is too large");
  return std::uint64_t{1} << exponent;
}

[[nodiscard]] double RelativeL2(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected) {
  Check(actual.size() == expected.size(), "state sizes differ");
  long double squared_error = 0.0L;
  long double squared_reference = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    const long double real_error =
        static_cast<long double>(actual[index].real()) -
        static_cast<long double>(expected[index].real());
    const long double imaginary_error =
        static_cast<long double>(actual[index].imag()) -
        static_cast<long double>(expected[index].imag());
    const long double reference_real =
        static_cast<long double>(expected[index].real());
    const long double reference_imaginary =
        static_cast<long double>(expected[index].imag());
    squared_error += real_error * real_error +
                     imaginary_error * imaginary_error;
    squared_reference += reference_real * reference_real +
                         reference_imaginary * reference_imaginary;
  }
  if (squared_reference == 0.0L) {
    return squared_error == 0.0L
               ? 0.0
               : std::numeric_limits<double>::infinity();
  }
  return std::sqrt(
      static_cast<double>(squared_error / squared_reference));
}

[[nodiscard]] double ToleranceFor(Precision precision) noexcept {
  return precision == Precision::kFp32 ? 1.5e-4 : 8.0e-12;
}

[[nodiscard]] std::string PrecisionLabel(Precision precision) {
  return precision == Precision::kFp32 ? "FP32" : "FP64";
}

[[nodiscard]] double StableNorm(
    const std::vector<std::complex<double>>& values) {
  double maximum = 0.0;
  for (const std::complex<double>& value : values) {
    Check(IsFinite(value), "norm input must be finite");
    maximum = std::max(maximum, std::abs(value));
  }
  Check(maximum > 0.0, "norm input must not be exactly zero");

  long double scaled_squared_norm = 0.0L;
  for (const std::complex<double>& value : values) {
    scaled_squared_norm +=
        static_cast<long double>(std::norm(value / maximum));
  }
  return maximum *
         std::sqrt(static_cast<double>(scaled_squared_norm));
}

[[nodiscard]] double SeededSignedUnit(
    std::mt19937_64& generator) noexcept {
  constexpr double kInverseTwoTo53 = 0x1.0p-53;
  const double unit =
      static_cast<double>(generator() >> 11U) * kInverseTwoTo53;
  return 2.0 * unit - 1.0;
}

void CheckUnitary(const std::vector<std::complex<double>>& matrix,
                  std::size_t dimension,
                  const std::string& context) {
  Check(dimension > 0U && matrix.size() == dimension * dimension,
        context + ": invalid matrix dimensions");
  double maximum_residual = 0.0;
  for (std::size_t left_column = 0U; left_column < dimension;
       ++left_column) {
    for (std::size_t right_column = 0U; right_column < dimension;
         ++right_column) {
      std::complex<double> inner_product{};
      for (std::size_t row = 0U; row < dimension; ++row) {
        inner_product +=
            std::conj(matrix[row * dimension + left_column]) *
            matrix[row * dimension + right_column];
      }
      const std::complex<double> expected =
          left_column == right_column
              ? std::complex<double>{1.0, 0.0}
              : std::complex<double>{0.0, 0.0};
      maximum_residual =
          std::max(maximum_residual,
                   std::abs(inner_product - expected));
    }
  }
  Check(maximum_residual <= kUnitaryConstructionTolerance,
        context + ": seeded QR residual exceeds tolerance");
}

[[nodiscard]] std::vector<std::complex<double>> MakeSeededUnitary(
    std::size_t dimension, std::uint64_t seed) {
  Check(dimension == 2U || dimension == 4U,
        "arbitrary gate dimension must be two or four");
  std::mt19937_64 generator(seed);
  std::vector<std::complex<double>> matrix(dimension * dimension);
  std::vector<std::complex<double>> candidate(dimension);
  constexpr std::size_t kMaximumAttempts = 32U;
  constexpr std::size_t kOrthogonalizationPasses = 2U;
  const double minimum_norm =
      64.0 * std::numeric_limits<double>::epsilon();

  for (std::size_t column = 0U; column < dimension; ++column) {
    bool accepted = false;
    for (std::size_t attempt = 0U;
         attempt < kMaximumAttempts && !accepted; ++attempt) {
      for (std::complex<double>& value : candidate) {
        value = {SeededSignedUnit(generator),
                 SeededSignedUnit(generator)};
      }
      for (std::size_t pass = 0U;
           pass < kOrthogonalizationPasses; ++pass) {
        for (std::size_t prior_column = 0U;
             prior_column < column; ++prior_column) {
          std::complex<double> projection{};
          for (std::size_t row = 0U; row < dimension; ++row) {
            projection +=
                std::conj(matrix[row * dimension + prior_column]) *
                candidate[row];
          }
          for (std::size_t row = 0U; row < dimension; ++row) {
            candidate[row] -=
                projection *
                matrix[row * dimension + prior_column];
          }
        }
      }
      const double norm = StableNorm(candidate);
      if (!std::isfinite(norm) || norm <= minimum_norm) {
        continue;
      }
      for (std::size_t row = 0U; row < dimension; ++row) {
        matrix[row * dimension + column] = candidate[row] / norm;
      }
      accepted = true;
    }
    Check(accepted,
          "seeded QR failed to produce an independent column");
  }

  CheckUnitary(matrix, dimension, "seeded complex QR");
  Check(std::none_of(matrix.begin(), matrix.end(), IsExactZero),
        "seeded arbitrary unitary contains an exact zero");
  return matrix;
}

[[nodiscard]] Gate MakeArbitraryGate(
    std::string name, std::vector<std::uint32_t> targets,
    std::uint64_t seed) {
  const std::size_t dimension = std::size_t{1} << targets.size();
  Gate gate{std::move(name), std::move(targets), {},
            MakeSeededUnitary(dimension, seed)};
  gate.Validate(kQubits);
  return gate;
}

[[nodiscard]] std::vector<std::complex<double>> MakeBasisState() {
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(PowerOfTwo(kQubits)));
  state[13U] = {1.0, 0.0};
  return state;
}

[[nodiscard]] std::vector<std::complex<double>>
MakeSeededSparseState(std::uint64_t seed) {
  const std::size_t state_size =
      static_cast<std::size_t>(PowerOfTwo(kQubits));
  constexpr std::size_t kNonzeroAmplitudes = 9U;
  std::mt19937_64 generator(seed);
  std::set<std::size_t> positions;
  while (positions.size() < kNonzeroAmplitudes) {
    positions.insert(
        static_cast<std::size_t>(
            generator() %
            static_cast<std::uint64_t>(state_size)));
  }

  std::vector<std::complex<double>> state(state_size);
  for (const std::size_t position : positions) {
    std::complex<double> value{SeededSignedUnit(generator),
                               SeededSignedUnit(generator)};
    if (IsExactZero(value)) {
      value = {1.0, 0.0};
    }
    state[position] = value;
  }
  const double norm = StableNorm(state);
  for (std::complex<double>& amplitude : state) {
    amplitude /= norm;
  }
  Check(std::count_if(
            state.begin(), state.end(),
            [](const std::complex<double>& amplitude) {
              return !IsExactZero(amplitude);
            }) ==
            static_cast<std::ptrdiff_t>(kNonzeroAmplitudes),
        "seeded sparse state lost exact support");
  return state;
}

[[nodiscard]] std::vector<std::complex<double>>
MakeCancellationState() {
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(PowerOfTwo(kQubits)));
  const double scale = 1.0 / std::sqrt(2.0);
  state[0U] = {scale, 0.0};
  state[4U] = {scale, 0.0};
  return state;
}

[[nodiscard]] std::vector<Gate> MakeGateSequence() {
  return {
      sparseq::Hadamard(0U),
      sparseq::Hadamard(2U),
      sparseq::Rz(5U, 0.371),
      sparseq::Cz(0U, 3U),
      sparseq::Cnot(0U, 2U),
      sparseq::Swap(0U, 4U),
      sparseq::Rbs(1U, 3U, -0.287),
      MakeArbitraryGate("seeded_u1", {3U},
                        0x8f3d9a217c4e6b05ULL),
      MakeArbitraryGate("seeded_u2", {2U, 4U},
                        0x243f6a8885a308d3ULL),
  };
}

[[nodiscard]] VirtualRankBackendConfig MakeConfig(
    std::uint32_t rank_count, Precision precision,
    std::vector<VirtualFault> faults = {}) {
  VirtualRankBackendConfig config;
  config.virtual_ranks = rank_count;
  config.maximum_attempts = 3U;
  config.backend.precision = precision;
  config.backend.block_bits = kBlockBits;
  config.backend.max_export_amplitudes = PowerOfTwo(kQubits);
  config.backend.gate_trace_reserve = 32U;
  config.fault_script = std::move(faults);
  return config;
}

[[nodiscard]] std::vector<std::uint64_t> ExactBlockSupport(
    const std::vector<std::complex<double>>& state) {
  const std::uint64_t block_size = PowerOfTwo(kBlockBits);
  Check(static_cast<std::uint64_t>(state.size()) % block_size == 0U,
        "state does not contain complete logical blocks");
  std::vector<std::uint64_t> support;
  for (std::uint64_t begin = 0U;
       begin < static_cast<std::uint64_t>(state.size());
       begin += block_size) {
    bool active = false;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      active =
          active ||
          !IsExactZero(
              state[static_cast<std::size_t>(begin + offset)]);
    }
    if (active) {
      support.push_back(begin / block_size);
    }
  }
  return support;
}

[[nodiscard]] bool SameOwnership(
    const VirtualOwnershipEntry& left,
    const VirtualOwnershipEntry& right) noexcept {
  return left.logical_block_id == right.logical_block_id &&
         left.owner_rank == right.owner_rank &&
         left.semantic_generation == right.semantic_generation &&
         left.owner_epoch == right.owner_epoch &&
         left.writer_fencing_token ==
             right.writer_fencing_token &&
         left.payload_version == right.payload_version &&
         left.payload_checksum == right.payload_checksum;
}

void CheckViolationCountersZero(
    const VirtualProtocolCounters& counters,
    const std::string& context) {
  Check(counters.false_zero_violations == 0U,
        context + ": false-zero violation");
  Check(counters.duplicate_kernel_invocations == 0U,
        context + ": duplicate kernel invocation");
  Check(counters.double_execution_violations == 0U,
        context + ": double execution");
  Check(counters.accepted_stale_messages == 0U,
        context + ": accepted stale message");
  Check(counters.accepted_wrong_version_messages == 0U,
        context + ": accepted wrong-version message");
  Check(counters.lost_updates == 0U,
        context + ": lost update");
  Check(counters.authoritative_owner_conflicts == 0U,
        context + ": authoritative owner conflict");
  Check(counters.present_without_owner == 0U,
        context + ": present block without owner");
  Check(counters.unfenced_stale_writes == 0U,
        context + ": unfenced stale write");
  Check(counters.partial_epoch_publications == 0U,
        context + ": partial epoch publication");
  Check(counters.support_directory_digest_mismatches == 0U,
        context + ": accepted support/directory digest mismatch");
  Check(counters.absent_payload_objects == 0U,
        context + ": absent payload object");
  Check(counters.absent_directory_entries == 0U,
        context + ": absent directory entry");
}

[[nodiscard]] std::uint64_t PositiveDetectionCount(
    const VirtualProtocolCounters& counters) noexcept {
  return counters.delayed_messages +
         counters.deduplicated_routes +
         counters.deduplicated_execution_requests +
         counters.deduplicated_acknowledgements +
         counters.rejected_phase_messages +
         counters.rejected_stale_messages +
         counters.rejected_wrong_version_messages +
         counters.rejected_checksum_messages +
         counters.rejected_wrong_block_messages +
         counters.rejected_incomplete_directory_lookups +
         counters.rejected_support_directory_mismatches +
         counters.retryable_aborts +
         counters.false_zero_vetoes +
         counters.migration_retries;
}

void CheckOwnershipCoherence(
    const VirtualRankBackend& backend, std::uint32_t rank_count,
    const std::string& context) {
  Check(backend.ValidateCommittedView(),
        context + ": committed view validation failed");
  const std::vector<std::complex<double>> state =
      backend.ExportState();
  Check(std::all_of(state.begin(), state.end(), IsFinite),
        context + ": committed state contains non-finite data");
  for (std::size_t index = 0U; index < state.size(); ++index) {
    Check(backend.Amplitude(static_cast<std::uint64_t>(index)) ==
              state[index],
          context + ": point lookup differs from export");
  }

  const std::vector<std::uint64_t> support =
      backend.support_snapshot();
  Check(std::is_sorted(support.begin(), support.end()),
        context + ": support snapshot is not sorted");
  Check(std::adjacent_find(support.begin(), support.end()) ==
            support.end(),
        context + ": support snapshot contains duplicates");
  Check(support == ExactBlockSupport(state),
        context + ": support snapshot differs from exact payload support");

  const std::vector<VirtualOwnershipEntry> directory =
      backend.directory_snapshot();
  Check(directory.size() == support.size(),
        context + ": directory/support cardinalities differ");
  std::map<std::uint64_t, VirtualOwnershipEntry> by_block;
  for (std::size_t index = 0U; index < directory.size(); ++index) {
    const VirtualOwnershipEntry& entry = directory[index];
    Check(entry.logical_block_id == support[index],
          context + ": directory is not support-key ordered");
    Check(entry.owner_rank < rank_count,
          context + ": directory owner rank is out of range");
    Check(entry.semantic_generation ==
              backend.committed_generation(),
          context + ": directory generation is stale");
    Check(entry.owner_epoch > 0U &&
              entry.writer_fencing_token > 0U &&
              entry.payload_version > 0U,
          context + ": directory version/fence is not initialized");
    const auto [iterator, inserted] =
        by_block.emplace(entry.logical_block_id, entry);
    static_cast<void>(iterator);
    Check(inserted,
          context + ": duplicate authoritative directory entry");
  }

  const std::vector<VirtualRankStoreEntry> stores =
      backend.rank_store_snapshot();
  Check(stores.size() == directory.size(),
        context + ": rank-store/directory cardinalities differ");
  std::set<std::uint64_t> stored_blocks;
  for (const VirtualRankStoreEntry& stored : stores) {
    Check(stored.rank < rank_count &&
              stored.rank == stored.ownership.owner_rank,
          context + ": rank store is on the wrong owner");
    Check(stored.authoritative && stored.resident,
          context + ": committed rank-store object is not authoritative "
                    "and resident");
    const auto directory_entry =
        by_block.find(stored.ownership.logical_block_id);
    Check(directory_entry != by_block.end() &&
              SameOwnership(directory_entry->second,
                            stored.ownership),
          context + ": rank-store metadata differs from directory");
    Check(stored_blocks.insert(
              stored.ownership.logical_block_id).second,
          context + ": block has more than one authoritative store");
  }
  Check(stored_blocks.size() == support.size(),
        context + ": support member lacks an authoritative store");

  Check(backend.stats().gates_applied ==
            backend.committed_generation(),
        context + ": gate count differs from semantic generation");
  Check(backend.stats().gate_traces.size() ==
            static_cast<std::size_t>(
                backend.committed_generation()) &&
            backend.epoch_traces().size() ==
                static_cast<std::size_t>(
                    backend.committed_generation()),
        context + ": committed trace counts differ from generation "
            "(generation=" +
            std::to_string(backend.committed_generation()) +
            ", backend=" +
            std::to_string(backend.stats().gate_traces.size()) +
            ", epoch=" +
            std::to_string(backend.epoch_traces().size()) + ")");
  CheckViolationCountersZero(backend.protocol_counters(), context);
}

void CheckStateAgainstDense(
    const VirtualRankBackend& backend, const DenseBackend& dense,
    Precision precision, const std::string& context) {
  const std::vector<std::complex<double>> actual =
      backend.ExportState();
  const std::vector<std::complex<double>> expected =
      dense.ExportState();
  const double relative_l2 = RelativeL2(actual, expected);
  Check(relative_l2 <= ToleranceFor(precision),
        context + ": relative L2 error " +
            std::to_string(relative_l2) + " exceeds " +
            std::to_string(ToleranceFor(precision)));
  Check(backend.support_snapshot() == ExactBlockSupport(expected),
        context + ": exact support differs from dense execution");
}

void CheckCommittedEpoch(
    const VirtualRankBackend& backend, const Gate& gate,
    std::uint64_t input_generation, std::uint64_t input_blocks,
    std::uint64_t expected_attempts,
    std::uint64_t expected_aborts,
    const std::string& context) {
  Check(!backend.epoch_traces().empty(),
        context + ": committed epoch trace is missing");
  const VirtualEpochTrace& trace = backend.epoch_traces().back();
  Check(trace.gate_index == input_generation &&
            trace.input_generation == input_generation &&
            trace.output_generation == input_generation + 1U,
        context + ": epoch generation fields are wrong");
  Check(trace.gate_name == gate.name &&
            trace.gate_semantic_digest ==
                sparseq::GateSemanticDigest(gate),
        context + ": epoch gate identity is wrong");
  std::uint64_t expected_external_target_mask = 0U;
  for (const std::uint32_t target : gate.targets) {
    if (target >= kBlockBits) {
      expected_external_target_mask |=
          std::uint64_t{1} << (target - kBlockBits);
    }
  }
  Check(trace.external_target_mask ==
            expected_external_target_mask,
        context + ": gate-derived external target mask is wrong");
  Check(trace.attempts == expected_attempts &&
            trace.aborted_attempts == expected_aborts,
        context + ": attempt/abort counts are wrong");
  Check(trace.input_active_blocks == input_blocks &&
            trace.output_active_blocks ==
                static_cast<std::uint64_t>(
                    backend.support_snapshot().size()),
        context + ": epoch support counts are wrong");
  for (const auto& orbit : trace.orbits) {
    Check(orbit.kernel_invocations == 1U &&
              orbit.prepared_results == 1U &&
              orbit.committed_executions == 1U,
          context + ": orbit did not execute and commit exactly once");
    Check(orbit.accepted_deliveries <=
              orbit.attempted_deliveries,
          context + ": accepted more deliveries than attempted");
  }
}

void RunCleanSequence(
    std::uint32_t rank_count, Precision precision,
    const std::vector<std::complex<double>>& initial,
    std::string_view state_label) {
  VirtualRankBackend backend(MakeConfig(rank_count, precision));
  backend.Initialize(kQubits);
  backend.ImportState(initial);

  BackendConfig dense_config;
  dense_config.precision = precision;
  dense_config.block_bits = kBlockBits;
  dense_config.max_export_amplitudes = PowerOfTwo(kQubits);
  DenseBackend dense(dense_config);
  dense.Initialize(kQubits);
  dense.ImportState(initial);

  const std::string prefix =
      std::to_string(rank_count) + " ranks " +
      PrecisionLabel(precision) + " " + std::string(state_label);
  CheckOwnershipCoherence(backend, rank_count, prefix + " import");
  Check(PositiveDetectionCount(backend.protocol_counters()) == 0U,
        prefix + ": clean import reported a fault detection");

  for (const Gate& gate : MakeGateSequence()) {
    const std::uint64_t input_generation =
        backend.committed_generation();
    const std::uint64_t input_blocks =
        static_cast<std::uint64_t>(
            backend.support_snapshot().size());
    const std::string pre_digest =
        backend.committed_semantic_digest();
    backend.ApplyGate(gate);
    dense.ApplyGate(gate);

    const std::string context = prefix + " gate " + gate.name;
    Check(backend.committed_generation() ==
              input_generation + 1U,
          context + ": generation did not increment exactly once");
    Check(backend.committed_semantic_digest() != pre_digest,
          context + ": committed digest did not advance");
    CheckOwnershipCoherence(backend, rank_count, context);
    CheckStateAgainstDense(backend, dense, precision, context);
    CheckCommittedEpoch(backend, gate, input_generation,
                        input_blocks, 1U, 0U, context);
    Check(backend.epoch_traces().back().injected_faults.empty(),
          context + ": clean execution reports an injected fault");
    Check(PositiveDetectionCount(backend.protocol_counters()) == 0U,
          context + ": clean execution reported a fault detection");
    Check(backend.stats().structural_false_zero_events == 0U,
          context + ": clean execution reported a false-zero event");
  }
}

void TestCleanRankPrecisionMatrix() {
  const std::vector<std::complex<double>> basis =
      MakeBasisState();
  const std::vector<std::complex<double>> seeded_sparse =
      MakeSeededSparseState(0xd1b54a32d192ed03ULL);
  for (const std::uint32_t rank_count : {2U, 4U, 8U}) {
    for (const Precision precision :
         {Precision::kFp64, Precision::kFp32}) {
      RunCleanSequence(rank_count, precision, basis, "basis");
      RunCleanSequence(rank_count, precision, seeded_sparse,
                       "seeded sparse");
    }
  }
}

void TestExactCancellationMatrix() {
  const std::vector<std::complex<double>> initial =
      MakeCancellationState();
  const Gate gate = sparseq::Hadamard(2U);
  for (const std::uint32_t rank_count : {2U, 4U, 8U}) {
    for (const Precision precision :
         {Precision::kFp64, Precision::kFp32}) {
      VirtualRankBackend backend(MakeConfig(rank_count, precision));
      backend.Initialize(kQubits);
      backend.ImportState(initial);

      BackendConfig dense_config;
      dense_config.precision = precision;
      dense_config.block_bits = kBlockBits;
      DenseBackend dense(dense_config);
      dense.Initialize(kQubits);
      dense.ImportState(initial);
      backend.ApplyGate(gate);
      dense.ApplyGate(gate);

      const std::string context =
          std::to_string(rank_count) + " ranks " +
          PrecisionLabel(precision) + " exact cancellation";
      Check(backend.support_snapshot() ==
                std::vector<std::uint64_t>{0U},
            context + ": zero output block was not removed");
      Check(backend.epoch_traces().back().
                structural_zero_proposals >= 1U &&
                backend.stats().structural_zero_decisions >= 1U,
            context + ": exact-zero deletion was not witnessed");
      Check(backend.epoch_traces().back().routed_state_bytes > 0U,
            context + ": cancellation did not cross an owner boundary");
      Check(backend.stats().structural_false_zero_events == 0U,
            context + ": true cancellation was reported as false zero");
      CheckOwnershipCoherence(backend, rank_count, context);
      CheckStateAgainstDense(backend, dense, precision, context);
      CheckCommittedEpoch(backend, gate, 0U, 2U, 1U, 0U,
                          context);
    }
  }
}

[[nodiscard]] std::vector<VirtualFaultKind> EveryFaultKind() {
  std::vector<VirtualFaultKind> faults;
  const auto first =
      static_cast<unsigned>(VirtualFaultKind::kDelayRoute);
  const auto last =
      static_cast<unsigned>(VirtualFaultKind::kFalseZeroProposal);
  faults.reserve(static_cast<std::size_t>(last - first + 1U));
  for (unsigned value = first; value <= last; ++value) {
    const auto kind = static_cast<VirtualFaultKind>(value);
    Check(sparseq::orbitscale::ToString(kind) != "unknown",
          "fault enumeration contains an unmapped value");
    faults.push_back(kind);
  }
  Check(faults.size() == 21U,
        "fault sweep does not cover every non-none fault");
  return faults;
}

[[nodiscard]] bool CommitsOnFirstAttempt(
    VirtualFaultKind kind) noexcept {
  switch (kind) {
    case VirtualFaultKind::kDelayRoute:
    case VirtualFaultKind::kDelayAcknowledgement:
    case VirtualFaultKind::kDuplicateRoute:
    case VirtualFaultKind::kDuplicateExecution:
    case VirtualFaultKind::kDuplicateAcknowledgement:
    case VirtualFaultKind::kFalseZeroProposal:
      return true;
    case VirtualFaultKind::kNone:
    case VirtualFaultKind::kReorderExecuteBeforePrepare:
    case VirtualFaultKind::kDropRoute:
    case VirtualFaultKind::kDropAcknowledgement:
    case VirtualFaultKind::kStaleGeneration:
    case VirtualFaultKind::kStaleOwnerEpoch:
    case VirtualFaultKind::kStaleFencingToken:
    case VirtualFaultKind::kWrongPayloadVersion:
    case VirtualFaultKind::kChecksumCorruption:
    case VirtualFaultKind::kWrongBlockId:
    case VirtualFaultKind::kTargetAllocationFailure:
    case VirtualFaultKind::kMigrationTransferFailure:
    case VirtualFaultKind::kMigrationDuringTransaction:
    case VirtualFaultKind::kIncompleteDirectory:
    case VirtualFaultKind::kSupportDirectoryDigestMismatch:
    case VirtualFaultKind::kPartialEpochPrepare:
      return false;
  }
  return false;
}

void CheckExpectedDetection(
    VirtualFaultKind kind,
    const VirtualProtocolCounters& counters,
    const std::string& context) {
  switch (kind) {
    case VirtualFaultKind::kDelayRoute:
    case VirtualFaultKind::kDelayAcknowledgement:
      Check(counters.delayed_messages > 0U,
            context + ": delay was not counted");
      return;
    case VirtualFaultKind::kDuplicateRoute:
      Check(counters.deduplicated_routes > 0U,
            context + ": duplicate route was not deduplicated");
      return;
    case VirtualFaultKind::kDuplicateExecution:
      Check(counters.deduplicated_execution_requests > 0U,
            context + ": duplicate execution was not deduplicated");
      return;
    case VirtualFaultKind::kDuplicateAcknowledgement:
      Check(counters.deduplicated_acknowledgements > 0U,
            context + ": duplicate acknowledgement was not deduplicated");
      return;
    case VirtualFaultKind::kReorderExecuteBeforePrepare:
      Check(counters.rejected_phase_messages > 0U,
            context + ": reordered phase message was not rejected");
      return;
    case VirtualFaultKind::kStaleGeneration:
    case VirtualFaultKind::kStaleOwnerEpoch:
    case VirtualFaultKind::kStaleFencingToken:
      Check(counters.rejected_stale_messages > 0U,
            context + ": stale message was not rejected");
      return;
    case VirtualFaultKind::kWrongPayloadVersion:
      Check(counters.rejected_wrong_version_messages > 0U,
            context + ": wrong payload version was not rejected");
      return;
    case VirtualFaultKind::kChecksumCorruption:
      Check(counters.rejected_checksum_messages > 0U,
            context + ": checksum corruption was not rejected");
      return;
    case VirtualFaultKind::kWrongBlockId:
      Check(counters.rejected_wrong_block_messages > 0U,
            context + ": wrong block ID was not rejected");
      return;
    case VirtualFaultKind::kMigrationTransferFailure:
    case VirtualFaultKind::kMigrationDuringTransaction:
      Check(counters.migration_retries > 0U,
            context + ": migration retry was not counted");
      return;
    case VirtualFaultKind::kIncompleteDirectory:
      Check(counters.rejected_incomplete_directory_lookups > 0U,
            context + ": incomplete directory was not rejected");
      return;
    case VirtualFaultKind::kSupportDirectoryDigestMismatch:
      Check(counters.rejected_support_directory_mismatches > 0U,
            context + ": support/directory mismatch was not rejected");
      return;
    case VirtualFaultKind::kFalseZeroProposal:
      Check(counters.false_zero_vetoes > 0U,
            context + ": false-zero proposal was not vetoed");
      return;
    case VirtualFaultKind::kDropRoute:
    case VirtualFaultKind::kDropAcknowledgement:
    case VirtualFaultKind::kTargetAllocationFailure:
    case VirtualFaultKind::kPartialEpochPrepare:
      Check(counters.retryable_aborts > 0U,
            context + ": retryable abort was not counted");
      return;
    case VirtualFaultKind::kNone:
      Check(false, context + ": kNone has no detection expectation");
      return;
  }
}

void RunFaultSweep(std::uint32_t rank_count, Precision precision) {
  const std::vector<std::complex<double>> initial =
      MakeCancellationState();
  const Gate gate = sparseq::Hadamard(2U);

  VirtualRankBackend clean(MakeConfig(rank_count, precision));
  clean.Initialize(kQubits);
  clean.ImportState(initial);
  clean.ApplyGate(gate);
  const std::vector<std::complex<double>> clean_state =
      clean.ExportState();
  const std::string clean_digest =
      clean.committed_semantic_digest();
  Check(clean.epoch_traces().size() == 1U &&
            clean.epoch_traces().front().routed_state_bytes > 0U,
        "fault fixture does not route state across owners");

  BackendConfig dense_config;
  dense_config.precision = precision;
  dense_config.block_bits = kBlockBits;
  DenseBackend dense(dense_config);
  dense.Initialize(kQubits);
  dense.ImportState(initial);
  dense.ApplyGate(gate);
  Check(RelativeL2(clean_state, dense.ExportState()) <=
            ToleranceFor(precision),
        "clean fault reference differs from dense execution");

  for (const VirtualFaultKind kind : EveryFaultKind()) {
    const std::uint64_t matching_occurrence =
        kind ==
                VirtualFaultKind::
                    kSupportDirectoryDigestMismatch
            ? 1U
            : 0U;
    VirtualFault fault;
    fault.kind = kind;
    fault.gate_index = 0U;
    fault.matching_occurrence = matching_occurrence;
    VirtualRankBackend backend(
        MakeConfig(rank_count, precision, {fault}));
    backend.Initialize(kQubits);
    backend.ImportState(initial);
    const std::uint64_t pre_generation =
        backend.committed_generation();
    const std::string pre_digest =
        backend.committed_semantic_digest();
    const std::vector<std::complex<double>> pre_state =
        backend.ExportState();
    const std::vector<std::uint64_t> pre_support =
        backend.support_snapshot();

    const std::string context =
        std::to_string(rank_count) + " ranks " +
        PrecisionLabel(precision) + " fault " +
        std::string(sparseq::orbitscale::ToString(kind));
    const GateAttemptOutcome first_outcome =
        backend.TryApplyGate(gate);
    if (CommitsOnFirstAttempt(kind)) {
      Check(first_outcome == GateAttemptOutcome::kCommitted,
            context + ": non-aborting fault unexpectedly aborted");
    } else {
      Check(first_outcome == GateAttemptOutcome::kRetryableAbort,
            context + ": aborting fault unexpectedly committed");
      Check(backend.committed_generation() == pre_generation &&
                backend.committed_semantic_digest() == pre_digest,
            context + ": aborted attempt changed generation/digest");
      Check(backend.ExportState() == pre_state &&
                backend.support_snapshot() == pre_support,
            context + ": aborted attempt changed committed state/support");
      Check(backend.stats().gates_applied == 0U &&
                backend.stats().gate_traces.empty() &&
                backend.epoch_traces().empty(),
            context + ": aborted attempt published telemetry");
      CheckOwnershipCoherence(backend, rank_count,
                              context + " after abort");
      CheckExpectedDetection(kind, backend.protocol_counters(),
                             context + " after abort");

      backend.ApplyGate(gate);
    }

    Check(backend.committed_generation() == 1U &&
              backend.stats().gates_applied == 1U,
          context + ": retry did not commit exactly one generation");
    Check(backend.ExportState() == clean_state,
          context + ": final state differs bitwise from clean execution");
    Check(RelativeL2(backend.ExportState(), dense.ExportState()) <=
              ToleranceFor(precision),
          context + ": final state differs from dense execution");
    Check(backend.committed_semantic_digest() == clean_digest,
          context + ": final semantic digest differs from clean execution");
    CheckOwnershipCoherence(backend, rank_count, context);
    CheckExpectedDetection(kind, backend.protocol_counters(), context);
    Check(PositiveDetectionCount(backend.protocol_counters()) > 0U,
          context + ": no positive fault detection counter");
    CheckCommittedEpoch(
        backend, gate, 0U, 2U,
        CommitsOnFirstAttempt(kind) ? 1U : 2U,
        CommitsOnFirstAttempt(kind) ? 0U : 1U, context);

    const VirtualEpochTrace& trace = backend.epoch_traces().back();
    Check(std::find(trace.injected_faults.begin(),
                    trace.injected_faults.end(), kind) !=
              trace.injected_faults.end(),
          context + ": committed trace omitted injected fault");
    if (kind == VirtualFaultKind::kFalseZeroProposal) {
      Check(trace.false_zero_vetoes > 0U &&
                backend.stats().structural_false_zero_events > 0U,
            context + ": false-zero witness was not surfaced");
    } else {
      Check(backend.stats().structural_false_zero_events == 0U,
            context + ": unrelated fault reported a false-zero event");
    }
  }
}

void TestEveryFaultKind() {
  for (const std::uint32_t rank_count : {2U, 4U, 8U}) {
    for (const Precision precision :
         {Precision::kFp64, Precision::kFp32}) {
      RunFaultSweep(rank_count, precision);
    }
  }
}

}  // namespace

int main() {
  try {
    TestCleanRankPrecisionMatrix();
    TestExactCancellationMatrix();
    TestEveryFaultKind();
    std::cout << "test_virtual_rank_backend passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "test_virtual_rank_backend failed: "
              << error.what() << '\n';
    return 1;
  }
}
