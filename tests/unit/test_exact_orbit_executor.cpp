#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparseq/dense_backend.hpp"
#include "sparseq/exact_orbit_executor.hpp"
#include "sparseq/workloads.hpp"

namespace {

using sparseq::BackendConfig;
using sparseq::Control;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;
using sparseq::orbitscale::ExactOrbitExecutorConfig;
using sparseq::orbitscale::ExactOrbitExecutionResult;
using sparseq::orbitscale::LogicalBlockMap;

constexpr std::uint32_t kDifferentialQubits = 6U;
constexpr std::uint32_t kDifferentialBlockBits = 2U;
constexpr double kUnitaryConstructionTolerance = 5.0e-13;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  bool rejected = false;
  try {
    std::forward<Callable>(callable)();
  } catch (const Exception&) {
    rejected = true;
  }
  Check(rejected, message);
}

[[nodiscard]] bool IsExactZero(
    const std::complex<double>& value) noexcept {
  return value.real() == 0.0 && value.imag() == 0.0;
}

[[nodiscard]] bool IsFinite(
    const std::complex<double>& value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  Check(exponent < std::numeric_limits<std::uint64_t>::digits,
        "test power-of-two exponent is too large");
  return std::uint64_t{1} << exponent;
}

LogicalBlockMap Pack(std::vector<std::complex<double>> state,
                     std::uint32_t block_bits) {
  const std::uint64_t block_size = PowerOfTwo(block_bits);
  Check(!state.empty() &&
            static_cast<std::uint64_t>(state.size()) % block_size == 0U,
        "state size must contain complete logical blocks");
  LogicalBlockMap blocks;
  for (std::uint64_t begin = 0U;
       begin < static_cast<std::uint64_t>(state.size());
       begin += block_size) {
    bool nonzero = false;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      const auto& amplitude =
          state[static_cast<std::size_t>(begin + offset)];
      nonzero = nonzero || !IsExactZero(amplitude);
    }
    if (!nonzero) {
      continue;
    }
    std::vector<std::complex<double>> payload(
        static_cast<std::size_t>(block_size));
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      payload[static_cast<std::size_t>(offset)] =
          state[static_cast<std::size_t>(begin + offset)];
    }
    blocks.emplace(begin / block_size, std::move(payload));
  }
  return blocks;
}

std::vector<std::complex<double>> Unpack(
    const LogicalBlockMap& blocks, std::uint32_t num_qubits,
    std::uint32_t block_bits) {
  const std::uint64_t state_size = PowerOfTwo(num_qubits);
  const std::uint64_t block_size = PowerOfTwo(block_bits);
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size));
  for (const auto& [logical_block, payload] : blocks) {
    Check(payload.size() == static_cast<std::size_t>(block_size),
          "output block has the wrong payload size");
    Check(logical_block < state_size / block_size,
          "output block ID is outside the state");
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      state[static_cast<std::size_t>(
          logical_block * block_size + offset)] =
          payload[static_cast<std::size_t>(offset)];
    }
  }
  return state;
}

double RelativeL2(const std::vector<std::complex<double>>& left,
                  const std::vector<std::complex<double>>& right) {
  Check(left.size() == right.size(), "state sizes differ");
  long double difference = 0.0L;
  long double reference = 0.0L;
  for (std::size_t index = 0U; index < left.size(); ++index) {
    const long double real_difference =
        static_cast<long double>(left[index].real()) -
        static_cast<long double>(right[index].real());
    const long double imaginary_difference =
        static_cast<long double>(left[index].imag()) -
        static_cast<long double>(right[index].imag());
    const long double reference_real =
        static_cast<long double>(right[index].real());
    const long double reference_imaginary =
        static_cast<long double>(right[index].imag());
    difference += real_difference * real_difference +
                  imaginary_difference * imaginary_difference;
    reference += reference_real * reference_real +
                 reference_imaginary * reference_imaginary;
  }
  if (reference == 0.0L) {
    return difference == 0.0L
               ? 0.0
               : std::numeric_limits<double>::infinity();
  }
  return std::sqrt(static_cast<double>(difference / reference));
}

void ApplyAndCompare(const Gate& gate, std::uint32_t num_qubits,
                     std::uint32_t block_bits,
                     std::vector<std::complex<double>> initial,
                     Precision precision, double tolerance) {
  BackendConfig dense_config;
  dense_config.precision = precision;
  DenseBackend dense(dense_config);
  dense.Initialize(num_qubits);
  dense.ImportState(initial);
  dense.ApplyGate(gate);

  ExactOrbitExecutorConfig orbit_config;
  orbit_config.num_qubits = num_qubits;
  orbit_config.block_bits = block_bits;
  orbit_config.precision = precision;
  const auto result = sparseq::orbitscale::ExecuteCompleteActiveOrbits(
      Pack(std::move(initial), block_bits), gate, orbit_config);
  const auto actual =
      Unpack(result.output_blocks, num_qubits, block_bits);
  Check(RelativeL2(actual, dense.ExportState()) <= tolerance,
        "exact orbit executor differs from dense reference");
  Check(result.counters.false_zero_violations == 0U,
        "exact orbit executor reported a false-zero violation");
  Check(result.counters.executed_nonzero_amplitude_orbits <=
            result.counters.eligible_amplitude_orbits,
        "nonzero amplitude-orbit accounting is invalid");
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
  for (const std::complex<double>& element : matrix) {
    Check(IsFinite(element),
          context + ": matrix contains a non-finite value");
  }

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
        context + ": QR unitary residual is too large");
}

[[nodiscard]] std::vector<std::complex<double>> MakeSeededUnitary(
    std::size_t dimension, std::uint64_t seed) {
  Check(dimension == 2U || dimension == 4U,
        "arbitrary gate dimension must be two or four");
  std::mt19937_64 generator(seed);
  std::vector<std::complex<double>> matrix(dimension * dimension);
  std::vector<std::complex<double>> candidate(dimension);
  constexpr std::size_t kMaximumAttempts = 32U;
  constexpr std::size_t kReorthogonalizationPasses = 2U;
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
           pass < kReorthogonalizationPasses; ++pass) {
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
          "seeded QR failed to find an independent column");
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
  gate.Validate(kDifferentialQubits);
  return gate;
}

[[nodiscard]] Gate Identity(std::uint32_t target) {
  return {"identity",
          {target},
          {},
          {{1.0, 0.0}, {0.0, 0.0},
           {0.0, 0.0}, {1.0, 0.0}}};
}

[[nodiscard]] Gate NegativeControlledHadamard(
    std::uint32_t control, std::uint32_t target) {
  Gate gate = sparseq::Hadamard(target);
  gate.name = "negative_controlled_h";
  gate.controls.push_back(Control{control, false});
  return gate;
}

[[nodiscard]] std::vector<std::complex<double>> MakeBasisState(
    std::uint64_t basis_index) {
  const std::size_t state_size =
      static_cast<std::size_t>(PowerOfTwo(kDifferentialQubits));
  Check(basis_index < static_cast<std::uint64_t>(state_size),
        "basis index is outside the differential state");
  std::vector<std::complex<double>> state(state_size);
  state[static_cast<std::size_t>(basis_index)] = {1.0, 0.0};
  return state;
}

[[nodiscard]] std::vector<std::complex<double>>
MakeSeededSparseState(std::uint64_t seed) {
  const std::size_t state_size =
      static_cast<std::size_t>(PowerOfTwo(kDifferentialQubits));
  constexpr std::size_t kNonzeroAmplitudes = 9U;
  std::mt19937_64 generator(seed);
  std::set<std::size_t> positions;
  while (positions.size() < kNonzeroAmplitudes) {
    positions.insert(
        static_cast<std::size_t>(generator() %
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
  Check(std::count_if(state.begin(), state.end(),
                      [](const std::complex<double>& value) {
                        return !IsExactZero(value);
                      }) ==
            static_cast<std::ptrdiff_t>(kNonzeroAmplitudes),
        "seeded sparse state lost support during normalization");
  return state;
}

[[nodiscard]] std::vector<std::uint64_t> BlockSupport(
    const std::vector<std::complex<double>>& state,
    std::uint32_t block_bits) {
  const LogicalBlockMap blocks = Pack(state, block_bits);
  std::vector<std::uint64_t> support;
  support.reserve(blocks.size());
  for (const auto& [logical_block, payload] : blocks) {
    static_cast<void>(payload);
    support.push_back(logical_block);
  }
  return support;
}

struct CardinalityExpectation {
  std::uint64_t block_orbit_members;
  std::uint64_t amplitude_target_members;
};

struct DifferentialGateCase {
  std::string label;
  Gate gate;
  CardinalityExpectation cardinality;
};

[[nodiscard]] std::vector<DifferentialGateCase>
MakeDifferentialGateCases() {
  return {
      {"internal H", sparseq::Hadamard(0U), {1U, 2U}},
      {"internal RZ", sparseq::Rz(1U, 0.371), {1U, 2U}},
      {"external H", sparseq::Hadamard(4U), {2U, 2U}},
      {"external RZ", sparseq::Rz(5U, -0.219), {2U, 2U}},
      {"controlled external CZ", sparseq::Cz(0U, 4U), {2U, 2U}},
      {"controlled internal CNOT", sparseq::Cnot(5U, 1U),
       {1U, 2U}},
      {"negative-controlled external H",
       NegativeControlledHadamard(5U, 3U), {2U, 2U}},
      {"internal SWAP", sparseq::Swap(0U, 1U), {1U, 4U}},
      {"mixed SWAP", sparseq::Swap(1U, 4U), {2U, 4U}},
      {"all-external SWAP", sparseq::Swap(3U, 5U), {4U, 4U}},
      {"seeded external U1",
       MakeArbitraryGate("seeded_u1", {2U},
                         0x8f3d9a217c4e6b05ULL),
       {2U, 2U}},
      {"seeded internal U2",
       MakeArbitraryGate("seeded_u2_internal", {0U, 1U},
                         0x243f6a8885a308d3ULL),
       {1U, 4U}},
      {"seeded mixed U2",
       MakeArbitraryGate("seeded_u2_mixed", {1U, 4U},
                         0x13198a2e03707344ULL),
       {2U, 4U}},
      {"seeded all-external U2",
       MakeArbitraryGate("seeded_u2_external", {2U, 5U},
                         0xa4093822299f31d0ULL),
       {4U, 4U}},
  };
}

void CheckAccounting(
    const LogicalBlockMap& input_blocks, const Gate& gate,
    const ExactOrbitExecutorConfig& config,
    const CardinalityExpectation& expected,
    const ExactOrbitExecutionResult& result,
    const std::string& context) {
  std::uint32_t external_target_count = 0U;
  std::uint64_t external_target_mask = 0U;
  for (const std::uint32_t target : gate.targets) {
    if (target >= config.block_bits) {
      ++external_target_count;
      external_target_mask |=
          std::uint64_t{1} << (target - config.block_bits);
    }
  }
  const std::uint64_t block_orbit_members =
      PowerOfTwo(external_target_count);
  const std::uint64_t amplitude_target_members =
      PowerOfTwo(static_cast<std::uint32_t>(gate.targets.size()));
  Check(block_orbit_members == expected.block_orbit_members,
        context + ": wrong expected block-orbit member cardinality");
  Check(amplitude_target_members ==
            expected.amplitude_target_members,
        context + ": wrong expected amplitude target cardinality");
  Check(result.counters.block_orbit_members_per_orbit ==
            block_orbit_members,
        context + ": executor conflated block and amplitude cardinality");

  std::set<std::uint64_t> block_orbit_bases;
  for (const auto& [logical_block, payload] : input_blocks) {
    static_cast<void>(payload);
    block_orbit_bases.insert(
        logical_block & ~external_target_mask);
  }
  const std::uint64_t active_block_orbits =
      static_cast<std::uint64_t>(block_orbit_bases.size());
  Check(result.counters.active_block_orbits ==
            active_block_orbits,
        context + ": active block-orbit count is wrong");
  Check(result.counters.complete_block_members_considered ==
            active_block_orbits * block_orbit_members,
        context + ": complete block-orbit member count is wrong");
  Check(result.counters.candidate_output_blocks ==
            result.counters.complete_block_members_considered,
        context + ": candidate set is not the complete active-orbit union");
  Check(result.counters.present_input_blocks ==
            static_cast<std::uint64_t>(input_blocks.size()) &&
            result.counters.present_input_members_loaded ==
                static_cast<std::uint64_t>(input_blocks.size()),
        context + ": present input member accounting is incomplete");

  const std::uint32_t fixed_bits = static_cast<std::uint32_t>(
      gate.targets.size() + gate.controls.size());
  const std::uint64_t eligible_orbits =
      PowerOfTwo(config.num_qubits - fixed_bits);
  Check(result.counters.eligible_amplitude_orbits ==
            eligible_orbits,
        context + ": eligible amplitude-orbit count is wrong");
  Check(result.counters.executed_nonzero_amplitude_orbits +
                result.counters.skipped_all_zero_amplitude_orbits ==
            eligible_orbits,
        context + ": amplitude-orbit accounting does not close");
  Check(eligible_orbits * amplitude_target_members *
                PowerOfTwo(
                    static_cast<std::uint32_t>(gate.controls.size())) ==
            PowerOfTwo(config.num_qubits),
        context + ": amplitude target/control cardinalities do not "
                  "cover the state");

  Check(result.counters.published_output_blocks ==
            static_cast<std::uint64_t>(result.output_blocks.size()) &&
            result.output_blocks.size() == result.output_support.size(),
        context + ": published support counters disagree");
  Check(result.counters.candidate_output_blocks >=
            result.counters.published_output_blocks,
        context + ": executor published more blocks than it considered");
  Check(result.counters.structural_zero_proposals ==
            result.counters.candidate_output_blocks -
                result.counters.published_output_blocks +
                result.counters.false_zero_vetoes,
        context + ": classifier/witness accounting does not close");
  Check(result.counters.false_zero_violations == 0U,
        context + ": executor reported a false-zero violation");
  if (!config.inject_false_zero_proposal) {
    Check(result.counters.injected_false_zero_proposals == 0U &&
              result.counters.false_zero_vetoes == 0U,
          context + ": ordinary execution reported an injected fault");
  }

  std::vector<std::uint64_t> map_support;
  map_support.reserve(result.output_blocks.size());
  for (const auto& [logical_block, payload] : result.output_blocks) {
    Check(payload.size() ==
              static_cast<std::size_t>(
                  PowerOfTwo(config.block_bits)),
          context + ": output payload has the wrong size");
    Check(std::any_of(payload.begin(), payload.end(),
                      [](const std::complex<double>& amplitude) {
                        return !IsExactZero(amplitude);
                      }),
          context + ": published support contains an exact-zero block");
    map_support.push_back(logical_block);
  }
  Check(map_support == result.output_support,
        context + ": support vector is not the ordered block map");
}

void RunDifferentialSequence(
    Precision precision,
    const std::vector<std::complex<double>>& initial,
    const std::string& state_label) {
  BackendConfig dense_config;
  dense_config.precision = precision;
  dense_config.block_bits = kDifferentialBlockBits;
  dense_config.max_export_amplitudes =
      PowerOfTwo(kDifferentialQubits);
  DenseBackend dense(dense_config);
  dense.Initialize(kDifferentialQubits);
  dense.ImportState(initial);

  ExactOrbitExecutorConfig config;
  config.num_qubits = kDifferentialQubits;
  config.block_bits = kDifferentialBlockBits;
  config.precision = precision;
  LogicalBlockMap blocks =
      Pack(initial, kDifferentialBlockBits);
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-4 : 5.0e-12;
  const std::string precision_label =
      precision == Precision::kFp32 ? "FP32" : "FP64";

  for (const DifferentialGateCase& gate_case :
       MakeDifferentialGateCases()) {
    const std::string context =
        precision_label + " " + state_label + " " +
        gate_case.label;
    const LogicalBlockMap immutable_snapshot = blocks;
    ExactOrbitExecutionResult result =
        sparseq::orbitscale::ExecuteCompleteActiveOrbits(
            blocks, gate_case.gate, config);
    Check(blocks == immutable_snapshot,
          context + ": executor mutated the committed input snapshot");
    CheckAccounting(blocks, gate_case.gate, config,
                    gate_case.cardinality, result, context);

    dense.ApplyGate(gate_case.gate);
    const std::vector<std::complex<double>> actual =
        Unpack(result.output_blocks, config.num_qubits,
               config.block_bits);
    const std::vector<std::complex<double>> expected_state =
        dense.ExportState();
    Check(std::all_of(actual.begin(), actual.end(), IsFinite) &&
              std::all_of(expected_state.begin(),
                          expected_state.end(), IsFinite),
          context + ": finite differential case produced non-finite data");
    const double relative_l2 = RelativeL2(actual, expected_state);
    Check(relative_l2 <= tolerance,
          context + ": relative L2 error " +
              std::to_string(relative_l2) + " exceeds " +
              std::to_string(tolerance));
    Check(result.output_support ==
              BlockSupport(expected_state, config.block_bits),
          context + ": exact block support differs from dense execution");
    blocks = std::move(result.output_blocks);
  }
}

void TestDeterministicDifferentialSuite() {
  const std::vector<std::complex<double>> basis =
      MakeBasisState(45U);
  const std::vector<std::complex<double>> seeded_sparse =
      MakeSeededSparseState(0xd1b54a32d192ed03ULL);
  for (const Precision precision :
       {Precision::kFp64, Precision::kFp32}) {
    RunDifferentialSequence(precision, basis, "basis");
    RunDifferentialSequence(precision, seeded_sparse,
                            "seeded sparse");
  }
}

void TestInternalMixedAndExternalTargets() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 2U;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits);
  state[1U] = {0.5, 0.0};
  state[9U] = {0.0, -0.5};
  state[33U] = {0.5, 0.0};
  state[45U] = {0.5, 0.0};

  ApplyAndCompare(sparseq::Hadamard(0U), kQubits, kBlockBits,
                  state, Precision::kFp64, 1.0e-12);
  ApplyAndCompare(sparseq::Rbs(1U, 4U, 0.37), kQubits, kBlockBits,
                  state, Precision::kFp64, 1.0e-12);
  ApplyAndCompare(sparseq::Swap(3U, 5U), kQubits, kBlockBits,
                  state, Precision::kFp32, 2.0e-6);
}

void RunExactCancellationAndWitnessVeto(Precision precision) {
  constexpr std::uint32_t kQubits = 3U;
  constexpr std::uint32_t kBlockBits = 1U;
  const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits);
  state[0U] = {inverse_sqrt_two, 0.0};
  state[4U] = {inverse_sqrt_two, 0.0};

  ExactOrbitExecutorConfig config;
  config.num_qubits = kQubits;
  config.block_bits = kBlockBits;
  config.precision = precision;
  config.inject_false_zero_proposal = true;
  const LogicalBlockMap input_blocks = Pack(state, kBlockBits);
  const auto result = sparseq::orbitscale::ExecuteCompleteActiveOrbits(
      input_blocks, sparseq::Hadamard(2U), config);

  Check(result.output_blocks.size() == 1U,
        "Hadamard cancellation should leave one exact block");
  Check(result.output_blocks.contains(0U),
        "Hadamard cancellation retained the wrong block");
  Check(result.counters.injected_false_zero_proposals == 1U,
        "false-zero classifier injection did not fire");
  Check(result.counters.false_zero_vetoes == 1U,
        "independent witness did not veto false zero");
  Check(result.counters.false_zero_violations == 0U,
        "witnessed output support contains a violation");
  Check(result.counters.structural_zero_proposals == 2U,
        "cancellation must witness one true zero and one injected "
        "false-zero proposal");
  Check(result.counters.candidate_output_blocks == 2U &&
            result.counters.published_output_blocks == 1U,
        "cancellation candidate/publication counts are wrong");
  Check(result.counters.executed_nonzero_amplitude_orbits == 1U,
        "cancellation should execute one nonzero amplitude orbit");
  CheckAccounting(input_blocks, sparseq::Hadamard(2U), config,
                  {2U, 2U}, result, "exact cancellation");

  BackendConfig dense_config;
  dense_config.precision = precision;
  DenseBackend dense(dense_config);
  dense.Initialize(kQubits);
  dense.ImportState(state);
  dense.ApplyGate(sparseq::Hadamard(2U));
  const auto actual =
      Unpack(result.output_blocks, kQubits, kBlockBits);
  const double tolerance =
      precision == Precision::kFp32 ? 2.0e-6 : 1.0e-12;
  Check(RelativeL2(actual, dense.ExportState()) <= tolerance,
        "cancellation differs from dense native-precision execution");
  const auto cancelled = result.output_blocks.find(2U);
  Check(cancelled == result.output_blocks.end(),
        "component-wise exact-zero cancellation block was published");
}

void TestExactCancellationAndWitnessVeto() {
  RunExactCancellationAndWitnessVeto(Precision::kFp64);
  RunExactCancellationAndWitnessVeto(Precision::kFp32);
}

void RunNativeSubnormalCase(Precision precision,
                            double native_subnormal) {
  Check(native_subnormal > 0.0 &&
            native_subnormal <
                (precision == Precision::kFp32
                     ? static_cast<double>(
                           std::numeric_limits<float>::min())
                     : std::numeric_limits<double>::min()),
        "subnormal fixture is not subnormal at native precision");
  ExactOrbitExecutorConfig config;
  config.num_qubits = 3U;
  config.block_bits = 1U;
  config.precision = precision;

  LogicalBlockMap blocks;
  blocks.emplace(
      0U,
      std::vector<std::complex<double>>{
          {native_subnormal, -0.0}, {-0.0, 0.0}});
  const LogicalBlockMap immutable_snapshot = blocks;
  const ExactOrbitExecutionResult result =
      sparseq::orbitscale::ExecuteCompleteActiveOrbits(
          blocks, Identity(0U), config);
  Check(blocks == immutable_snapshot,
        "subnormal execution mutated the committed snapshot");
  CheckAccounting(blocks, Identity(0U), config, {1U, 2U}, result,
                  "native subnormal");
  Check(result.output_blocks.size() == 1U &&
            result.output_blocks.contains(0U),
        "native subnormal support was deleted");
  const auto& payload = result.output_blocks.at(0U);
  Check(payload[0U].real() == native_subnormal &&
            IsExactZero(payload[1U]),
        "identity did not preserve native subnormal/signed-zero support");
  Check(std::count_if(payload.begin(), payload.end(),
                      [](const std::complex<double>& amplitude) {
                        return !IsExactZero(amplitude);
                      }) == 1,
        "signed zero was treated as active support");
}

void TestSignedZeroAndSubnormalSupport() {
  RunNativeSubnormalCase(
      Precision::kFp64,
      std::numeric_limits<double>::denorm_min());
  RunNativeSubnormalCase(
      Precision::kFp32,
      static_cast<double>(
          std::numeric_limits<float>::denorm_min()));

  ExactOrbitExecutorConfig fp32_config;
  fp32_config.num_qubits = 3U;
  fp32_config.block_bits = 1U;
  fp32_config.precision = Precision::kFp32;
  const double double_only_subnormal =
      std::numeric_limits<double>::denorm_min();
  Check(double_only_subnormal != 0.0 &&
            static_cast<float>(double_only_subnormal) == 0.0F,
        "double-only subnormal fixture does not narrow to FP32 zero");
  LogicalBlockMap rounded_zero;
  rounded_zero.emplace(
      0U, std::vector<std::complex<double>>{
              {double_only_subnormal, 0.0}, {-0.0, 0.0}});
  CheckThrows<std::invalid_argument>(
      [&rounded_zero, &fp32_config] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                rounded_zero, Identity(0U), fp32_config));
      },
      "FP32 accepted a committed block that is zero after native "
      "narrowing");

  for (const Precision precision :
       {Precision::kFp64, Precision::kFp32}) {
    ExactOrbitExecutorConfig config = fp32_config;
    config.precision = precision;
    LogicalBlockMap signed_zero_only;
    signed_zero_only.emplace(
        0U, std::vector<std::complex<double>>{
                {-0.0, 0.0}, {0.0, -0.0}});
    CheckThrows<std::invalid_argument>(
        [&signed_zero_only, &config] {
          static_cast<void>(
              sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                  signed_zero_only, Identity(0U), config));
        },
        "signed-zero-only committed block was treated as active");
  }
}

void TestNonFinitePayloadRemainsActive() {
  for (const Precision precision :
       {Precision::kFp64, Precision::kFp32}) {
    for (const double exceptional :
         {std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity()}) {
      ExactOrbitExecutorConfig config;
      config.num_qubits = 3U;
      config.block_bits = 1U;
      config.precision = precision;
      LogicalBlockMap blocks;
      blocks.emplace(
          0U, std::vector<std::complex<double>>{
                  {exceptional, 0.0}, {0.0, 0.0}});
      const ExactOrbitExecutionResult result =
          sparseq::orbitscale::ExecuteCompleteActiveOrbits(
              blocks, Identity(0U), config);
      CheckAccounting(blocks, Identity(0U), config, {1U, 2U},
                      result, "non-finite payload");
      Check(result.output_blocks.contains(0U) &&
                result.counters.published_output_blocks == 1U,
            "non-finite payload was omitted as structural zero");
      Check(result.counters.structural_zero_proposals == 0U,
            "non-finite payload was proposed as structural zero");
      const auto& payload = result.output_blocks.at(0U);
      Check(std::any_of(
                payload.begin(), payload.end(),
                [](const std::complex<double>& amplitude) {
                  return !IsFinite(amplitude);
                }),
            "non-finite payload unexpectedly became finite");
    }
  }
}

void TestInputValidation() {
  ExactOrbitExecutorConfig config;
  config.num_qubits = 3U;
  config.block_bits = 1U;
  LogicalBlockMap zero_block;
  zero_block.emplace(0U,
                     std::vector<std::complex<double>>(2U));
  CheckThrows<std::invalid_argument>(
      [&zero_block, &config] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                zero_block, sparseq::Hadamard(0U), config));
      },
      "zero block in committed support was not rejected");

  LogicalBlockMap wrong_payload_size;
  wrong_payload_size.emplace(
      0U, std::vector<std::complex<double>>{{1.0, 0.0}});
  CheckThrows<std::invalid_argument>(
      [&wrong_payload_size, &config] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                wrong_payload_size, Identity(0U), config));
      },
      "wrong logical-block payload size was not rejected");

  LogicalBlockMap outside_state;
  outside_state.emplace(
      4U, std::vector<std::complex<double>>{
              {1.0, 0.0}, {0.0, 0.0}});
  CheckThrows<std::out_of_range>(
      [&outside_state, &config] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                outside_state, Identity(0U), config));
      },
      "out-of-range logical-block ID was not rejected");

  LogicalBlockMap valid_block;
  valid_block.emplace(
      0U, std::vector<std::complex<double>>{
              {1.0, 0.0}, {0.0, 0.0}});
  ExactOrbitExecutorConfig invalid_geometry = config;
  invalid_geometry.block_bits = 4U;
  CheckThrows<std::invalid_argument>(
      [&valid_block, &invalid_geometry] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                valid_block, Identity(0U), invalid_geometry));
      },
      "block_bits greater than num_qubits was not rejected");

  ExactOrbitExecutorConfig too_many_qubits = config;
  too_many_qubits.num_qubits = 63U;
  CheckThrows<std::invalid_argument>(
      [&valid_block, &too_many_qubits] {
        static_cast<void>(
            sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                valid_block, Identity(0U), too_many_qubits));
      },
      "unsupported qubit count was not rejected");

  for (const double exceptional :
       {std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()}) {
    Gate invalid_gate = Identity(0U);
    invalid_gate.matrix[0U] = {exceptional, 0.0};
    CheckThrows<std::invalid_argument>(
        [&valid_block, &config, &invalid_gate] {
          static_cast<void>(
              sparseq::orbitscale::ExecuteCompleteActiveOrbits(
                  valid_block, invalid_gate, config));
        },
        "non-finite gate matrix element was not rejected");
  }
}

}  // namespace

int main() {
  try {
    TestDeterministicDifferentialSuite();
    TestInternalMixedAndExternalTargets();
    TestExactCancellationAndWitnessVeto();
    TestSignedZeroAndSubnormalSupport();
    TestNonFinitePayloadRemainsActive();
    TestInputValidation();
    std::cout << "test_exact_orbit_executor passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "test_exact_orbit_executor failed: " << error.what()
              << '\n';
    return 1;
  }
}
