#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/workloads.hpp"

#include <unistd.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

[[nodiscard]] std::uint64_t ExactNonzeroCount(
    const sparseq::Circuit& circuit) {
  sparseq::BackendConfig config;
  config.precision = sparseq::Precision::kFp64;
  config.gate_trace_reserve = circuit.gates.size();
  sparseq::DenseBackend backend(config);
  backend.Initialize(circuit.num_qubits);
  for (const sparseq::Gate& gate : circuit.gates) {
    backend.ApplyGate(gate);
  }
  std::uint64_t count = 0U;
  for (const std::complex<double>& amplitude : backend.ExportState()) {
    if (amplitude != std::complex<double>{0.0, 0.0}) {
      ++count;
    }
  }
  return count;
}

[[nodiscard]] std::vector<std::uint64_t> ExactNonzeroTrace(
    const sparseq::Circuit& circuit) {
  sparseq::BackendConfig config;
  config.precision = sparseq::Precision::kFp64;
  config.gate_trace_reserve = circuit.gates.size();
  sparseq::DenseBackend backend(config);
  backend.Initialize(circuit.num_qubits);
  std::vector<std::uint64_t> trace;
  trace.reserve(circuit.gates.size());
  for (const sparseq::Gate& gate : circuit.gates) {
    backend.ApplyGate(gate);
    std::uint64_t count = 0U;
    for (const std::complex<double>& amplitude : backend.ExportState()) {
      if (amplitude != std::complex<double>{0.0, 0.0}) {
        ++count;
      }
    }
    trace.push_back(count);
  }
  return trace;
}

[[nodiscard]] bool IsSignedUnit(const std::complex<double>& value) {
  return value == std::complex<double>{1.0, 0.0} ||
         value == std::complex<double>{-1.0, 0.0} ||
         value == std::complex<double>{0.0, 1.0} ||
         value == std::complex<double>{0.0, -1.0};
}

[[nodiscard]] bool IsSignedMonomial(const sparseq::Gate& gate) {
  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  if (gate.matrix.size() != dimension * dimension) {
    return false;
  }
  std::vector<bool> occupied_columns(dimension, false);
  for (std::size_t row = 0U; row < dimension; ++row) {
    std::size_t row_nonzeros = 0U;
    for (std::size_t column = 0U; column < dimension; ++column) {
      const std::complex<double> value =
          gate.matrix[row * dimension + column];
      if (value == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      if (!IsSignedUnit(value) || occupied_columns[column]) {
        return false;
      }
      occupied_columns[column] = true;
      ++row_nonzeros;
    }
    if (row_nonzeros != 1U) {
      return false;
    }
  }
  for (const bool occupied : occupied_columns) {
    if (!occupied) {
      return false;
    }
  }
  return true;
}

void RequireExternalGate(const sparseq::Gate& gate,
                         std::uint32_t block_bits) {
  for (const std::uint32_t target : gate.targets) {
    Require(target >= block_bits,
            "block workload emitted an internal target");
  }
  for (const sparseq::Control& control : gate.controls) {
    Require(control.qubit >= block_bits,
            "block workload emitted an internal control");
  }
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  try {
    constexpr std::uint64_t kHighSeed =
        std::numeric_limits<std::uint64_t>::max() - 17U;
    const sparseq::Circuit original =
        sparseq::MakeRandomCircuit(6, 3, kHighSeed, 0.4);
    const auto path = fs::temp_directory_path() /
                      ("sparseq-circuit-" + std::to_string(getpid()) + ".json");
    sparseq::SaveCircuitJson(original, path);
    const sparseq::Circuit loaded = sparseq::LoadCircuitJson(path);
    fs::remove(path);

    Require(loaded.num_qubits == original.num_qubits,
            "num_qubits changed during JSON round trip");
    Require(loaded.seed == original.seed, "seed changed during JSON round trip");
    Require(loaded.gates.size() == original.gates.size(),
            "gate count changed during JSON round trip");
    Require(sparseq::CircuitDigest(loaded) == sparseq::CircuitDigest(original),
            "circuit digest changed during JSON round trip");

    const sparseq::Circuit ghz = sparseq::MakeGhzCircuit(8);
    Require(ghz.gates.size() == 8, "GHZ generator emitted wrong gate count");
    ghz.Validate();

    const sparseq::Circuit qft = sparseq::MakeQftCircuit(4U);
    Require(qft.gates.size() == 12U,
            "QFT generator emitted wrong canonical gate count");
    Require(qft.gates.front().name == "h" &&
                qft.gates[1U].name == "cp" &&
                qft.gates.back().name == "swap",
            "QFT generator did not preserve H/controlled-phase/reversal order");
    qft.Validate();

    const sparseq::Circuit seeded_qft =
        sparseq::MakeSeededQftCircuit(4U, 19U);
    const sparseq::Circuit seeded_qft_repeat =
        sparseq::MakeSeededQftCircuit(4U, 19U);
    Require(
        seeded_qft.seed == 19U &&
            seeded_qft.gates.size() >= qft.gates.size() &&
            seeded_qft.gates.size() <= qft.gates.size() + 4U,
        "seeded QFT has invalid preparation or gate count");
    Require(
        sparseq::CircuitDigest(seeded_qft) ==
            sparseq::CircuitDigest(seeded_qft_repeat),
        "seeded QFT generation is not deterministic");
    Require(
        sparseq::CircuitDigest(seeded_qft) !=
            sparseq::CircuitDigest(
                sparseq::MakeSeededQftCircuit(4U, 23U)),
        "seeded QFT instances did not vary with seed");

    const sparseq::Circuit qaoa = sparseq::MakeQaoaRingCircuit(4U, 2U, 19U);
    Require(qaoa.gates.size() == 36U,
            "ring QAOA generator emitted wrong decomposed gate count");
    Require(qaoa.gates.front().name == "h" && qaoa.gates[4U].name == "cx" &&
                qaoa.gates[5U].name == "rz" && qaoa.gates.back().name == "rx",
            "ring QAOA generator did not preserve canonical decomposition");
    qaoa.Validate();
    Require(sparseq::CircuitDigest(qaoa) ==
                sparseq::CircuitDigest(
                    sparseq::MakeQaoaRingCircuit(4U, 2U, 19U)),
            "ring QAOA generation is not seed-deterministic");

    const sparseq::Circuit fixed_hamming =
        sparseq::MakeFixedHammingWeightCircuit(6U, 31U, 23U);
    Require(fixed_hamming.gates.size() == 32U &&
                fixed_hamming.gates.front().name == "x" &&
                fixed_hamming.gates[1U].name == "rbs",
            "fixed-Hamming generator emitted the wrong decomposition");
    Require(ExactNonzeroCount(fixed_hamming) <= 6U,
            "fixed-Hamming circuit left the weight-one subspace");
    fixed_hamming.Validate();

    const sparseq::Gate y = sparseq::PauliY(0U);
    const sparseq::Gate s = sparseq::PhaseS(0U);
    const sparseq::Gate sdg = sparseq::PhaseSdg(0U);
    const sparseq::Gate swap = sparseq::Swap(0U, 1U);
    y.Validate(2U);
    s.Validate(2U);
    sdg.Validate(2U);
    swap.Validate(2U);
    Require(y.matrix[1] == std::complex<double>{0.0, -1.0} &&
                y.matrix[2] == std::complex<double>{0.0, 1.0},
            "Pauli-Y uses the wrong row-major phase convention");
    Require(s.matrix[3] == std::complex<double>{0.0, 1.0} &&
                sdg.matrix[3] == std::complex<double>{0.0, -1.0},
            "S/Sdg factories emitted the wrong signed phases");
    Require(swap.matrix[6] == std::complex<double>{1.0, 0.0} &&
                swap.matrix[9] == std::complex<double>{1.0, 0.0},
            "SWAP factory emitted the wrong target-bit permutation");

    const sparseq::Gate x = sparseq::PauliX(0U);
    sparseq::Gate controlled_x = x;
    controlled_x.controls = {{1U, true}};
    sparseq::Gate renamed_matrix = sparseq::PauliZ(0U);
    renamed_matrix.name = x.name;
    sparseq::Gate signed_zero_x = x;
    signed_zero_x.matrix[0U] = {-0.0, 0.0};
    Require(sparseq::GateTargetSignature(controlled_x) == "0" &&
                sparseq::GateControlSignature(controlled_x) == "1=1",
            "canonical gate signatures lost target/control order or value");
    Require(sparseq::GateSemanticDigest(x) ==
                sparseq::GateSemanticDigest(signed_zero_x),
            "gate semantic digest did not canonicalize signed zero");
    Require(sparseq::GateSemanticDigest(x) !=
                sparseq::GateSemanticDigest(controlled_x) &&
                sparseq::GateSemanticDigest(x) !=
                    sparseq::GateSemanticDigest(renamed_matrix),
            "gate semantic digest failed to bind controls or matrix bits");
    Require(sparseq::GateAlgebraClass(x) == "signed_monomial" &&
                sparseq::GateAlgebraClass(sparseq::Rz(0U, 0.37)) ==
                    "general_diagonal" &&
                sparseq::GateAlgebraClass(sparseq::Hadamard(0U)) ==
                    "mixing",
            "gate algebra classifier returned an unexpected class");

    const sparseq::Circuit affine =
        sparseq::MakeAffineReversibleCircuit(6U, 31U, kHighSeed);
    const sparseq::Circuit affine_repeat =
        sparseq::MakeAffineReversibleCircuit(6U, 31U, kHighSeed);
    Require(affine.gates.size() == 31U,
            "affine-reversible depth is not an exact gate count");
    Require(sparseq::CircuitDigest(affine) ==
                sparseq::CircuitDigest(affine_repeat),
            "affine-reversible generation is not seed-deterministic");
    Require(ExactNonzeroCount(affine) == 1U,
            "affine-reversible circuit expanded basis-state support");

    constexpr std::uint32_t kPhaseActiveQubits = 3U;
    const sparseq::Circuit phase_heavy = sparseq::MakePhaseHeavyCircuit(
        6U, 29U, kPhaseActiveQubits, kHighSeed);
    const sparseq::Circuit phase_heavy_repeat =
        sparseq::MakePhaseHeavyCircuit(
            6U, 29U, kPhaseActiveQubits, kHighSeed);
    Require(phase_heavy.gates.size() == 29U + kPhaseActiveQubits,
            "phase-heavy circuit gate count omitted preparation or depth");
    Require(sparseq::CircuitDigest(phase_heavy) ==
                sparseq::CircuitDigest(phase_heavy_repeat),
            "phase-heavy generation is not seed-deterministic");
    for (std::size_t index = kPhaseActiveQubits;
         index < phase_heavy.gates.size(); ++index) {
      const std::string& name = phase_heavy.gates[index].name;
      Require(name == "z" || name == "s" || name == "sdg" ||
                  name == "rz" || name == "cz",
              "phase-heavy body contains a support-expanding gate");
    }
    Require(ExactNonzeroCount(phase_heavy) ==
                (std::uint64_t{1} << kPhaseActiveQubits),
            "phase-heavy diagonal body changed prepared support");

    constexpr std::uint32_t kTailActiveQubits = 5U;
    constexpr std::uint32_t kTailDepth = 29U;
    const sparseq::Circuit heavy_tail =
        sparseq::MakeHeavyTailMonomialCircuit(
            6U, kTailDepth, kTailActiveQubits, kHighSeed);
    const sparseq::Circuit heavy_tail_repeat =
        sparseq::MakeHeavyTailMonomialCircuit(
            6U, kTailDepth, kTailActiveQubits, kHighSeed);
    Require(
        heavy_tail.gates.size() == kTailActiveQubits + kTailDepth,
        "heavy-tail circuit gate count omitted preparation or body");
    Require(
        sparseq::CircuitDigest(heavy_tail) ==
            sparseq::CircuitDigest(heavy_tail_repeat),
        "heavy-tail generation is not seed-deterministic");
    for (std::uint32_t index = 0U; index < kTailActiveQubits; ++index) {
      Require(heavy_tail.gates[index].name == "rx",
              "heavy-tail preparation contains a non-Rx gate");
    }
    for (std::size_t index = kTailActiveQubits;
         index < heavy_tail.gates.size(); ++index) {
      const std::string& name = heavy_tail.gates[index].name;
      Require(name == "rz" || name == "x" || name == "cz" ||
                  name == "cx" || name == "swap",
              "heavy-tail body contains a magnitude-mixing gate");
    }
    Require(
        ExactNonzeroCount(heavy_tail) ==
            (std::uint64_t{1} << kTailActiveQubits),
        "heavy-tail monomial body changed exact support cardinality");

    constexpr std::uint32_t kMixingBudget = 3U;
    const sparseq::Circuit controlled_mixing =
        sparseq::MakeControlledMixingCircuit(
            6U, 11U, kMixingBudget, kHighSeed);
    const sparseq::Circuit controlled_mixing_repeat =
        sparseq::MakeControlledMixingCircuit(
            6U, 11U, kMixingBudget, kHighSeed);
    Require(controlled_mixing.gates.size() == 12U,
            "controlled-mixing gate count omitted control preparation");
    Require(sparseq::CircuitDigest(controlled_mixing) ==
                sparseq::CircuitDigest(controlled_mixing_repeat),
            "controlled-mixing generation is not seed-deterministic");
    const std::uint32_t mixing_control =
        controlled_mixing.gates.front().targets.front();
    for (std::uint32_t index = 0U; index < kMixingBudget; ++index) {
      const sparseq::Gate& gate = controlled_mixing.gates[index + 1U];
      Require(gate.name == "ch" && gate.controls.size() == 1U &&
                  gate.controls.front().qubit == mixing_control &&
                  gate.controls.front().value,
              "controlled-mixing growth prefix is not positive-controlled H");
    }
    for (std::size_t index = kMixingBudget + 1U;
         index < controlled_mixing.gates.size(); ++index) {
      Require(controlled_mixing.gates[index].name == "crz",
              "controlled-mixing plateau contains another mixing gate");
    }
    Require(ExactNonzeroCount(controlled_mixing) ==
                1U + (std::uint64_t{1} << kMixingBudget),
            "controlled-mixing support does not match 1+2^k");

    constexpr std::uint32_t kBlockBits = 4U;
    constexpr std::uint32_t kEpochLength = 16U;
    const sparseq::Circuit monomial_epoch =
        sparseq::MakeBlockMonomialEpochCircuit(
            10U, kBlockBits, kEpochLength, kHighSeed);
    const sparseq::Circuit monomial_epoch_repeat =
        sparseq::MakeBlockMonomialEpochCircuit(
            10U, kBlockBits, kEpochLength, kHighSeed);
    Require(monomial_epoch.gates.size() == kEpochLength,
            "block-monomial depth is not the exact epoch length");
    Require(sparseq::CircuitDigest(monomial_epoch) ==
                sparseq::CircuitDigest(monomial_epoch_repeat),
            "block-monomial epoch is not seed-deterministic");
    constexpr std::array<std::string_view, 8U> kExpectedEpochNames = {
        "x", "y", "z", "s", "cx", "cz", "swap", "signed_monomial"};
    for (std::size_t index = 0U; index < monomial_epoch.gates.size();
         ++index) {
      const sparseq::Gate& gate = monomial_epoch.gates[index];
      Require(gate.name == kExpectedEpochNames[index % 8U],
              "block-monomial epoch gate schedule changed");
      RequireExternalGate(gate, kBlockBits);
      Require(IsSignedMonomial(gate),
              "block-monomial epoch contains a non-monomial matrix");
    }
    Require(ExactNonzeroCount(monomial_epoch) == 1U,
            "block-monomial epoch changed exact support cardinality");

    constexpr std::uint32_t kHybridEpochs = 3U;
    const sparseq::Circuit hybrid =
        sparseq::MakeMonomialMixingHybridCircuit(
            10U, kBlockBits, 8U, kHybridEpochs, kHighSeed);
    const sparseq::Circuit hybrid_repeat =
        sparseq::MakeMonomialMixingHybridCircuit(
            10U, kBlockBits, 8U, kHybridEpochs, kHighSeed);
    Require(hybrid.gates.size() == kHybridEpochs * 10U,
            "hybrid gate count does not match epochs*(E+2)");
    Require(sparseq::CircuitDigest(hybrid) ==
                sparseq::CircuitDigest(hybrid_repeat),
            "monomial-mixing hybrid is not seed-deterministic");
    for (std::uint32_t epoch = 0U; epoch < kHybridEpochs; ++epoch) {
      const std::size_t start = static_cast<std::size_t>(epoch) * 10U;
      for (std::size_t offset = 0U; offset < 8U; ++offset) {
        const sparseq::Gate& gate = hybrid.gates[start + offset];
        RequireExternalGate(gate, kBlockBits);
        Require(IsSignedMonomial(gate),
                "hybrid epoch contains a non-monomial gate");
      }
      const sparseq::Gate& h_boundary = hybrid.gates[start + 8U];
      const sparseq::Gate& rz_boundary = hybrid.gates[start + 9U];
      Require(h_boundary.name == "h" && rz_boundary.name == "rz",
              "hybrid boundary is not the registered H/Rz pair");
      RequireExternalGate(h_boundary, kBlockBits);
      RequireExternalGate(rz_boundary, kBlockBits);
      Require(h_boundary.targets == rz_boundary.targets,
              "hybrid H/Rz boundary targets different logical block bits");
    }
    const std::vector<std::uint64_t> hybrid_support =
        ExactNonzeroTrace(hybrid);
    Require(hybrid_support[7U] == 1U && hybrid_support[8U] == 2U &&
                hybrid_support[9U] == 2U,
            "first hybrid boundary did not expose 1 -> 2 -> 2 support");

    const sparseq::Circuit local_hybrid =
        sparseq::MakeMonomialLocalMixingHybridCircuit(
            10U, kBlockBits, 8U, kHybridEpochs, 0U, kHighSeed);
    const sparseq::Circuit local_hybrid_repeat =
        sparseq::MakeMonomialLocalMixingHybridCircuit(
            10U, kBlockBits, 8U, kHybridEpochs, 0U, kHighSeed);
    Require(local_hybrid.gates.size() == kHybridEpochs * 10U,
            "local hybrid gate count does not match epochs*(E+2)");
    Require(sparseq::CircuitDigest(local_hybrid) ==
                sparseq::CircuitDigest(local_hybrid_repeat),
            "monomial-local-mixing hybrid is not seed-deterministic");
    for (std::uint32_t epoch = 0U; epoch < kHybridEpochs; ++epoch) {
      const std::size_t start = static_cast<std::size_t>(epoch) * 10U;
      for (std::size_t offset = 0U; offset < 8U; ++offset) {
        RequireExternalGate(local_hybrid.gates[start + offset], kBlockBits);
      }
      const sparseq::Gate& h_boundary =
          local_hybrid.gates[start + 8U];
      const sparseq::Gate& rz_boundary =
          local_hybrid.gates[start + 9U];
      Require(h_boundary.name == "h" && rz_boundary.name == "rz",
              "local hybrid boundary is not the registered H/Rz pair");
      Require(h_boundary.targets.front() < kBlockBits &&
                  rz_boundary.targets == h_boundary.targets,
              "local hybrid H/Rz boundary is not block-local");
    }

    bool rejected = false;
    try {
      static_cast<void>(sparseq::MakeHadamardPrefixCircuit(4, 5));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "invalid workload parameters were not rejected");

    rejected = false;
    try {
      static_cast<void>(sparseq::MakeRandomCircuit(
          4, 2, 7, std::numeric_limits<double>::quiet_NaN()));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "NaN workload probability was not rejected");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeControlledMixingCircuit(4U, 2U, 4U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected,
            "controlled-mixing accepted no room for a control qubit");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeHeavyTailMonomialCircuit(4U, 2U, 0U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "heavy-tail accepted zero active qubits");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeBlockMonomialEpochCircuit(6U, 0U, 8U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "block-monomial accepted zero block_bits");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeBlockMonomialEpochCircuit(6U, 5U, 8U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected,
            "block-monomial accepted fewer than two external qubits");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeBlockMonomialEpochCircuit(6U, 3U, 0U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "block-monomial accepted an empty epoch");

    rejected = false;
    try {
      static_cast<void>(
          sparseq::MakeMonomialMixingHybridCircuit(
              6U, 3U, 8U, 0U, 7U));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "monomial-mixing accepted zero epochs");

    const auto nul_path = fs::temp_directory_path() /
                          ("sparseq-nul-name-" + std::to_string(getpid()) +
                           ".json");
    {
      std::ofstream output(nul_path);
      output << R"({"schema_version":1,"num_qubits":1,"gates":[{"name":"x\u0000hidden","targets":[0],"matrix":[1,0,0,1]}]})";
    }
    rejected = false;
    try {
      static_cast<void>(sparseq::LoadCircuitJson(nul_path));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    fs::remove(nul_path);
    Require(rejected, "embedded-NUL JSON gate name was not rejected");
  } catch (const std::exception& error) {
    std::cerr << "test_circuit_io: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "test_circuit_io: PASS\n";
  return 0;
}
