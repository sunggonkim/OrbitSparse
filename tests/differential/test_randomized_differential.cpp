#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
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

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

[[nodiscard]] sparseq::Gate Swap(std::uint32_t first,
                                 std::uint32_t second) {
  std::vector<std::complex<double>> matrix(16);
  matrix[0] = {1.0, 0.0};
  matrix[6] = {1.0, 0.0};
  matrix[9] = {1.0, 0.0};
  matrix[15] = {1.0, 0.0};
  return {"swap", {first, second}, {}, std::move(matrix)};
}

[[nodiscard]] sparseq::Gate NegativeControlledX(std::uint32_t target,
                                                 std::uint32_t control) {
  sparseq::Gate gate = sparseq::PauliX(target);
  gate.name = "cx0";
  gate.controls = {{control, false}};
  return gate;
}

[[nodiscard]] std::vector<std::complex<double>> MakeSparseState(
    std::uint32_t qubits, std::uint64_t seed) {
  const std::size_t size = std::size_t{1} << qubits;
  std::vector<std::complex<double>> state(size);
  std::mt19937_64 generator(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  long double norm = 0.0L;
  for (std::size_t index = 0; index < size; ++index) {
    const bool active = index == 0U || index == size - 1U ||
                        ((generator() & std::uint64_t{15}) == 0U);
    if (!active) {
      continue;
    }
    state[index] = {normal(generator), normal(generator)};
    norm += static_cast<long double>(std::norm(state[index]));
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(norm));
  for (auto& amplitude : state) {
    amplitude *= scale;
  }
  return state;
}

[[nodiscard]] double RelativeL2(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected) {
  Check(actual.size() == expected.size(), "state sizes differ");
  long double error = 0.0L;
  long double reference = 0.0L;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    error += static_cast<long double>(std::norm(actual[index] - expected[index]));
    reference += static_cast<long double>(std::norm(expected[index]));
  }
  return std::sqrt(static_cast<double>(error / std::max(reference, 1.0e-30L)));
}

[[nodiscard]] double Norm(const std::vector<std::complex<double>>& state) {
  long double norm = 0.0L;
  for (const auto& amplitude : state) {
    norm += static_cast<long double>(std::norm(amplitude));
  }
  return static_cast<double>(norm);
}

[[nodiscard]] std::uint64_t CountActiveBlocks(
    const std::vector<std::complex<double>>& state, std::uint64_t block_size) {
  std::uint64_t active = 0;
  const std::size_t stride = static_cast<std::size_t>(block_size);
  for (std::size_t begin = 0; begin < state.size(); begin += stride) {
    bool nonzero = false;
    const std::size_t end = std::min(state.size(), begin + stride);
    for (std::size_t index = begin; index < end; ++index) {
      if (state[index].real() != 0.0 || state[index].imag() != 0.0) {
        nonzero = true;
        break;
      }
    }
    active += nonzero ? 1U : 0U;
  }
  return active;
}

[[nodiscard]] sparseq::Gate RandomGate(std::uint32_t qubits,
                                       std::mt19937_64& generator,
                                       std::size_t step) {
  std::vector<std::uint32_t> shuffled(qubits);
  std::iota(shuffled.begin(), shuffled.end(), std::uint32_t{0});
  std::shuffle(shuffled.begin(), shuffled.end(), generator);
  switch (step % 7U) {
    case 0:
      return sparseq::Hadamard(shuffled[0]);
    case 1:
      return sparseq::PauliX(shuffled[0]);
    case 2:
      return sparseq::Rz(shuffled[0],
                         static_cast<double>((generator() % 1000U) + 1U) /
                             997.0);
    case 3:
      return sparseq::Cnot(shuffled[0], shuffled[1]);
    case 4:
      return NegativeControlledX(shuffled[0], shuffled[1]);
    case 5:
      return Swap(shuffled[0], shuffled[1]);
    default:
      return sparseq::Cz(shuffled[0], shuffled[1]);
  }
}

void RunCase(sparseq::Precision precision, std::uint32_t qubits,
             std::uint32_t block_bits, std::uint64_t seed) {
  sparseq::BackendConfig config;
  config.precision = precision;
  config.block_bits = block_bits;
  config.max_export_amplitudes = std::uint64_t{1} << 20;
  config.trace_nonzero_amplitudes = true;

  sparseq::DenseBackend dense(config);
  sparseq::BlockSparseBackend sparse(config);
  dense.Initialize(qubits);
  sparse.Initialize(qubits);
  const auto initial = MakeSparseState(qubits, seed);
  dense.ImportState(initial);
  sparse.ImportState(initial);

  std::mt19937_64 generator(seed ^ 0x6a09e667f3bcc909ULL);
  constexpr std::size_t kGateCount = 48;
  const double tolerance =
      precision == sparseq::Precision::kFp32 ? 2.0e-5 : 1.0e-12;
  const double norm_tolerance =
      precision == sparseq::Precision::kFp32 ? 2.0e-5 : 2.0e-12;

  for (std::size_t step = 0; step < kGateCount; ++step) {
    const sparseq::Gate gate = RandomGate(qubits, generator, step);
    dense.ApplyGate(gate);
    sparse.ApplyGate(gate);
    const auto actual = sparse.ExportState();
    const auto expected = dense.ExportState();
    const double error = RelativeL2(actual, expected);
    Check(error <= tolerance,
          "random differential mismatch at step " + std::to_string(step) +
              ", q=" + std::to_string(qubits) +
              ", block_bits=" + std::to_string(block_bits) +
              ", error=" + std::to_string(error));
    Check(std::abs(Norm(actual) - 1.0) <= norm_tolerance,
          "unitary sequence violated normalization");
    Check(sparse.active_block_count() ==
              CountActiveBlocks(actual, sparse.block_size()),
          "directory contains an exact-zero block or omits an active block");
  }
}

}  // namespace

int main() {
  try {
    for (const sparseq::Precision precision :
         {sparseq::Precision::kFp32, sparseq::Precision::kFp64}) {
      for (const std::uint32_t qubits : {3U, 5U, 8U, 11U}) {
        const std::vector<std::uint32_t> block_sizes = {
            0U, 1U, std::min(3U, qubits), qubits};
        for (const std::uint32_t block_bits : block_sizes) {
          RunCase(precision, qubits, block_bits,
                  0x243f6a8885a308d3ULL + qubits * 17U + block_bits);
        }
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "test_randomized_differential failed: " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "test_randomized_differential passed\n";
  return 0;
}
