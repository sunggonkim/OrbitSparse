#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/types.hpp"
#include "sparseq/workloads.hpp"

namespace {

using sparseq::BackendConfig;
using sparseq::BlockSparseBackend;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;

constexpr std::uint32_t kQubits = 6U;
constexpr std::uint32_t kBlockBits = 2U;
constexpr double kUnitaryConstructionTolerance = 5.0e-13;

struct FloatingTolerances {
  double relative_l2;
  double normalization;
};

[[nodiscard]] FloatingTolerances TolerancesFor(Precision precision) noexcept {
  // These tolerances apply only to floating-point state comparison. Structural
  // support checks below always use exact component-wise zero.
  return precision == Precision::kFp32
             ? FloatingTolerances{4.0e-5, 6.0e-5}
             : FloatingTolerances{3.0e-12, 5.0e-12};
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

[[nodiscard]] bool IsExactZero(
    const std::complex<double>& value) noexcept {
  return value.real() == 0.0 && value.imag() == 0.0;
}

[[nodiscard]] bool IsFinite(const std::complex<double>& value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

[[nodiscard]] double StableNorm(
    const std::vector<std::complex<double>>& values) {
  double maximum = 0.0;
  for (const std::complex<double>& value : values) {
    Check(IsFinite(value), "norm input must be finite");
    maximum = std::max(maximum, std::abs(value));
  }
  if (maximum == 0.0) {
    return 0.0;
  }

  long double scaled_squared_norm = 0.0L;
  for (const std::complex<double>& value : values) {
    scaled_squared_norm +=
        static_cast<long double>(std::norm(value / maximum));
  }
  return maximum *
         std::sqrt(static_cast<double>(scaled_squared_norm));
}

[[nodiscard]] double SeededSignedUnit(std::mt19937_64& generator) noexcept {
  constexpr double kInverseTwoTo53 = 0x1.0p-53;
  const double unit =
      static_cast<double>(generator() >> 11U) * kInverseTwoTo53;
  return 2.0 * unit - 1.0;
}

void CheckUnitary(const std::vector<std::complex<double>>& matrix,
                  std::size_t dimension, const std::string& context) {
  Check(dimension > 0U && matrix.size() == dimension * dimension,
        context + ": invalid matrix dimensions");
  for (const std::complex<double>& element : matrix) {
    Check(IsFinite(element), context + ": matrix contains a non-finite value");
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
          std::max(maximum_residual, std::abs(inner_product - expected));
    }
  }
  Check(maximum_residual <= kUnitaryConstructionTolerance,
        context + ": QR unitarity residual " +
            std::to_string(maximum_residual) + " exceeds " +
            std::to_string(kUnitaryConstructionTolerance));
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
        value = {SeededSignedUnit(generator), SeededSignedUnit(generator)};
      }

      // Twice-applied modified Gram--Schmidt is ample for the 2x2 and 4x4
      // matrices used here and avoids accepting a numerically dependent draw.
      for (std::size_t pass = 0U; pass < kReorthogonalizationPasses; ++pass) {
        for (std::size_t prior_column = 0U; prior_column < column;
             ++prior_column) {
          std::complex<double> projection{};
          for (std::size_t row = 0U; row < dimension; ++row) {
            projection +=
                std::conj(matrix[row * dimension + prior_column]) *
                candidate[row];
          }
          for (std::size_t row = 0U; row < dimension; ++row) {
            candidate[row] -=
                projection * matrix[row * dimension + prior_column];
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
    Check(accepted, "seeded complex QR failed to find an independent column");
  }

  CheckUnitary(matrix, dimension, "seeded complex QR");
  Check(std::none_of(matrix.begin(), matrix.end(), IsExactZero),
        "seeded arbitrary unitary unexpectedly contains an exact zero");
  return matrix;
}

[[nodiscard]] Gate MakeArbitraryGate(
    std::string name, std::vector<std::uint32_t> targets,
    std::uint64_t seed) {
  const std::size_t dimension = std::size_t{1} << targets.size();
  Gate gate{std::move(name), std::move(targets), {},
            MakeSeededUnitary(dimension, seed)};
  gate.Validate(kQubits);
  Check(sparseq::GateAlgebraClass(gate) == "mixing",
        "seeded arbitrary unitary must classify as mixing");
  return gate;
}

[[nodiscard]] BackendConfig Config(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = kBlockBits;
  config.max_export_amplitudes = std::uint64_t{1} << 20U;
  config.trace_nonzero_amplitudes = true;
  return config;
}

[[nodiscard]] std::uint64_t CountExactNonzero(
    const std::vector<std::complex<double>>& state) noexcept {
  std::uint64_t count = 0U;
  for (const std::complex<double>& amplitude : state) {
    if (!IsExactZero(amplitude)) {
      ++count;
    }
  }
  return count;
}

[[nodiscard]] std::uint64_t CountExactActiveBlocks(
    const std::vector<std::complex<double>>& state,
    std::uint64_t block_size) {
  Check(block_size > 0U &&
            block_size <=
                static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max()),
        "invalid block size");
  const std::size_t stride = static_cast<std::size_t>(block_size);
  std::uint64_t active_blocks = 0U;
  for (std::size_t begin = 0U; begin < state.size(); begin += stride) {
    const std::size_t end = std::min(state.size(), begin + stride);
    bool block_is_active = false;
    for (std::size_t state_index = begin; state_index < end; ++state_index) {
      block_is_active = block_is_active || !IsExactZero(state[state_index]);
    }
    if (block_is_active) {
      ++active_blocks;
    }
  }
  return active_blocks;
}

[[nodiscard]] double SquaredNorm(
    const std::vector<std::complex<double>>& state) noexcept {
  long double squared_norm = 0.0L;
  for (const std::complex<double>& amplitude : state) {
    squared_norm += static_cast<long double>(std::norm(amplitude));
  }
  return static_cast<double>(squared_norm);
}

[[nodiscard]] double RelativeL2(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected) {
  Check(actual.size() == expected.size(), "state sizes differ");
  long double squared_error = 0.0L;
  long double squared_reference = 0.0L;
  for (std::size_t state_index = 0U; state_index < actual.size();
       ++state_index) {
    squared_error +=
        static_cast<long double>(std::norm(actual[state_index] -
                                           expected[state_index]));
    squared_reference +=
        static_cast<long double>(std::norm(expected[state_index]));
  }
  const long double denominator = std::max(squared_reference, 1.0e-30L);
  return std::sqrt(static_cast<double>(squared_error / denominator));
}

void Checkpoint(const DenseBackend& dense, const BlockSparseBackend& sparse,
                const FloatingTolerances& tolerances,
                const std::string& context) {
  const std::vector<std::complex<double>> expected = dense.ExportState();
  const std::vector<std::complex<double>> actual = sparse.ExportState();
  Check(actual.size() == expected.size(), context + ": state sizes differ");
  Check(std::all_of(actual.begin(), actual.end(), IsFinite),
        context + ": sparse state contains a non-finite amplitude");
  Check(std::all_of(expected.begin(), expected.end(), IsFinite),
        context + ": dense state contains a non-finite amplitude");

  const double relative_l2 = RelativeL2(actual, expected);
  Check(relative_l2 <= tolerances.relative_l2,
        context + ": relative L2 error " + std::to_string(relative_l2) +
            " exceeds " + std::to_string(tolerances.relative_l2));
  Check(std::abs(SquaredNorm(actual) - 1.0) <= tolerances.normalization,
        context + ": sparse state violates normalization tolerance");
  Check(std::abs(SquaredNorm(expected) - 1.0) <= tolerances.normalization,
        context + ": dense state violates normalization tolerance");

  // This is deliberately an exact support check: no floating tolerance may
  // authorize retaining or deleting a sparse block.
  Check(sparse.active_block_count() ==
            CountExactActiveBlocks(actual, sparse.block_size()),
        context + ": sparse directory disagrees with exact payload support");
}

void ApplyAndCheckpoint(DenseBackend& dense, BlockSparseBackend& sparse,
                        const Gate& gate,
                        const FloatingTolerances& tolerances,
                        const std::string& context) {
  dense.ApplyGate(gate);
  sparse.ApplyGate(gate);
  Checkpoint(dense, sparse, tolerances, context);
}

[[nodiscard]] std::vector<std::complex<double>> MakeBasisState(
    std::uint64_t basis_index) {
  const std::size_t state_size = std::size_t{1} << kQubits;
  Check(basis_index < static_cast<std::uint64_t>(state_size),
        "basis index is outside the state");
  std::vector<std::complex<double>> state(state_size);
  state[static_cast<std::size_t>(basis_index)] = {1.0, 0.0};
  return state;
}

[[nodiscard]] std::vector<std::complex<double>> MakeSeededSparseState(
    std::uint64_t seed) {
  const std::size_t state_size = std::size_t{1} << kQubits;
  constexpr std::size_t kNonzeroAmplitudes = 9U;
  std::mt19937_64 generator(seed);
  std::vector<std::size_t> positions(state_size);
  std::iota(positions.begin(), positions.end(), std::size_t{0});
  std::shuffle(positions.begin(), positions.end(), generator);

  std::vector<std::complex<double>> state(state_size);
  for (std::size_t entry = 0U; entry < kNonzeroAmplitudes; ++entry) {
    std::complex<double> value{SeededSignedUnit(generator),
                               SeededSignedUnit(generator)};
    if (IsExactZero(value)) {
      value = {1.0, 0.0};
    }
    state[positions[entry]] = value;
  }
  const double norm = StableNorm(state);
  Check(std::isfinite(norm) && norm > 0.0,
        "seeded sparse state normalization failed");
  for (std::complex<double>& amplitude : state) {
    amplitude /= norm;
  }
  Check(CountExactNonzero(state) == kNonzeroAmplitudes,
        "seeded sparse state lost exact support during normalization");
  return state;
}

void RunTransitionCase(Precision precision,
                       const std::vector<std::complex<double>>& initial,
                       bool require_mixing_expansion,
                       const std::string& label) {
  const BackendConfig config = Config(precision);
  const FloatingTolerances tolerances = TolerancesFor(precision);
  DenseBackend dense(config);
  BlockSparseBackend sparse(config);
  dense.Initialize(kQubits);
  sparse.Initialize(kQubits);
  dense.ImportState(initial);
  sparse.ImportState(initial);
  Checkpoint(dense, sparse, tolerances, label + " import");

  const Gate rz = sparseq::Rz(5U, 0.371);
  const Gate cz = sparseq::Cz(1U, 4U);
  const Gate cnot = sparseq::Cnot(2U, 5U);
  const Gate swap = sparseq::Swap(0U, 4U);
  const Gate arbitrary_one =
      MakeArbitraryGate("seeded_u1", {5U}, 0x8f3d9a217c4e6b05ULL);
  const Gate arbitrary_two =
      MakeArbitraryGate("seeded_u2", {1U, 4U}, 0x243f6a8885a308d3ULL);

  Check(sparseq::GateIsExactlyDiagonal(rz) &&
            sparseq::GateIsExactlyDiagonal(cz),
        "RZ and CZ must be recognized as exact diagonal gates");
  Check(sparseq::GateAlgebraClass(cnot) == "signed_monomial" &&
            sparseq::GateAlgebraClass(swap) == "signed_monomial",
        "CNOT and SWAP must be recognized as signed monomial gates");

  const std::uint64_t imported_support = CountExactNonzero(sparse.ExportState());
  ApplyAndCheckpoint(dense, sparse, rz, tolerances, label + " diagonal RZ");
  ApplyAndCheckpoint(dense, sparse, cz, tolerances, label + " diagonal CZ");
  Check(CountExactNonzero(sparse.ExportState()) == imported_support,
        label + ": diagonal epoch changed exact amplitude support");

  ApplyAndCheckpoint(dense, sparse, cnot, tolerances,
                     label + " monomial CNOT");
  ApplyAndCheckpoint(dense, sparse, swap, tolerances,
                     label + " monomial SWAP");
  const std::uint64_t monomial_support =
      CountExactNonzero(sparse.ExportState());
  Check(monomial_support == imported_support,
        label + ": monomial epoch changed exact amplitude support");

  ApplyAndCheckpoint(dense, sparse, arbitrary_one, tolerances,
                     label + " arbitrary one-qubit mixing");
  ApplyAndCheckpoint(dense, sparse, arbitrary_two, tolerances,
                     label + " arbitrary two-qubit mixing");
  if (require_mixing_expansion) {
    Check(CountExactNonzero(sparse.ExportState()) > monomial_support,
          label + ": dense arbitrary gates did not expand basis support");
  }
}

void RunExactCancellationCase(Precision precision) {
  const BackendConfig config = Config(precision);
  const FloatingTolerances tolerances = TolerancesFor(precision);
  DenseBackend dense(config);
  BlockSparseBackend sparse(config);
  dense.Initialize(kQubits);
  sparse.Initialize(kQubits);

  const std::size_t state_size = std::size_t{1} << kQubits;
  const std::size_t low_index = 1U;
  const std::size_t high_index =
      low_index | (std::size_t{1} << 5U);
  const double scale = 1.0 / std::sqrt(2.0);
  std::vector<std::complex<double>> state(state_size);
  state[low_index] = {scale, 0.0};
  state[high_index] = {scale, 0.0};
  dense.ImportState(state);
  sparse.ImportState(state);
  Check(sparse.active_block_count() == 2U,
        "cancellation input must occupy two external blocks");

  ApplyAndCheckpoint(dense, sparse, sparseq::Hadamard(5U), tolerances,
                     "exact cross-block cancellation");
  Check(sparse.active_block_count() == 1U,
        "exact cancellation must delete the zero output block");
  Check(CountExactNonzero(sparse.ExportState()) == 1U,
        "exact cancellation must leave one nonzero amplitude");

  const std::size_t cancelled_block_begin =
      high_index - (high_index % (std::size_t{1} << kBlockBits));
  for (std::size_t offset = 0U;
       offset < (std::size_t{1} << kBlockBits); ++offset) {
    const std::uint64_t amplitude_index =
        static_cast<std::uint64_t>(cancelled_block_begin + offset);
    Check(IsExactZero(sparse.Amplitude(amplitude_index)),
          "cancelled block must be component-wise exact zero");
  }

  const sparseq::GateTrace& trace = sparse.stats().gate_traces.back();
  Check(trace.structural_zero_authority ==
            sparseq::StructuralZeroAuthority::
                kExactCandidatePayloadWitness,
        "cancellation deletion must use the exact payload witness");
  Check(trace.structural_zero_decisions >= 1U &&
            trace.structural_false_zero_events == 0U,
        "cancellation must record a witnessed, non-false zero decision");
}

}  // namespace

int main() {
  try {
    const std::vector<std::complex<double>> basis = MakeBasisState(5U);
    const std::vector<std::complex<double>> seeded_sparse =
        MakeSeededSparseState(0xd1b54a32d192ed03ULL);
    for (const Precision precision : {Precision::kFp64, Precision::kFp32}) {
      const std::string precision_name =
          precision == Precision::kFp32 ? "FP32" : "FP64";
      RunTransitionCase(precision, basis, true,
                        precision_name + " basis transition");
      RunTransitionCase(precision, seeded_sparse, false,
                        precision_name + " seeded sparse transition");
      RunExactCancellationCase(precision);
    }
  } catch (const std::exception& error) {
    std::cerr << "test_gate_semantic_exactness failed: " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "test_gate_semantic_exactness passed\n";
  return 0;
}
