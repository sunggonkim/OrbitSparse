#include "sparseq/workloads.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <complex>
#include <iterator>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

constexpr std::complex<double> kZero{0.0, 0.0};
constexpr std::complex<double> kOne{1.0, 0.0};
constexpr std::complex<double> kImaginary{0.0, 1.0};

void CheckQubitCount(std::uint32_t num_qubits) {
  if (num_qubits == 0 || num_qubits >= 63) {
    throw std::invalid_argument("workloads require 1..62 qubits");
  }
}

void ReserveGates(Circuit& circuit, std::uint64_t count) {
  if (count > static_cast<std::uint64_t>(circuit.gates.max_size())) {
    throw std::length_error("workload gate count exceeds vector capacity");
  }
  circuit.gates.reserve(static_cast<std::size_t>(count));
}

[[nodiscard]] std::uint64_t BoundedRandom(std::mt19937_64& random,
                                          std::uint64_t bound) {
  if (bound == 0U) {
    throw std::invalid_argument("random bound must be positive");
  }
  const std::uint64_t threshold =
      (std::uint64_t{0} - bound) % bound;
  std::uint64_t value = 0U;
  do {
    value = random();
  } while (value < threshold);
  return value % bound;
}

[[nodiscard]] std::uint32_t RandomQubit(std::mt19937_64& random,
                                        std::uint32_t num_qubits) {
  return static_cast<std::uint32_t>(BoundedRandom(random, num_qubits));
}

[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> RandomQubitPair(
    std::mt19937_64& random, std::uint32_t num_qubits) {
  if (num_qubits < 2U) {
    throw std::invalid_argument("a two-qubit gate requires at least 2 qubits");
  }
  const std::uint32_t first = RandomQubit(random, num_qubits);
  std::uint32_t second =
      static_cast<std::uint32_t>(BoundedRandom(random, num_qubits - 1U));
  if (second >= first) {
    ++second;
  }
  return {first, second};
}

[[nodiscard]] std::uint32_t RandomQubitInRange(
    std::mt19937_64& random, std::uint32_t begin,
    std::uint32_t count) {
  if (count == 0U) {
    throw std::invalid_argument("qubit range must not be empty");
  }
  return begin +
         static_cast<std::uint32_t>(BoundedRandom(random, count));
}

[[nodiscard]] std::pair<std::uint32_t, std::uint32_t>
RandomQubitPairInRange(std::mt19937_64& random, std::uint32_t begin,
                       std::uint32_t count) {
  if (count < 2U) {
    throw std::invalid_argument(
        "a two-qubit gate requires at least 2 qubits in its range");
  }
  const std::uint32_t first_offset =
      static_cast<std::uint32_t>(BoundedRandom(random, count));
  std::uint32_t second_offset =
      static_cast<std::uint32_t>(BoundedRandom(random, count - 1U));
  if (second_offset >= first_offset) {
    ++second_offset;
  }
  return {begin + first_offset, begin + second_offset};
}

[[nodiscard]] std::vector<std::uint32_t> RandomQubitOrder(
    std::mt19937_64& random, std::uint32_t num_qubits) {
  std::vector<std::uint32_t> order(num_qubits);
  for (std::uint32_t qubit = 0U; qubit < num_qubits; ++qubit) {
    order[qubit] = qubit;
  }
  for (std::size_t remaining = order.size(); remaining > 1U; --remaining) {
    const std::size_t selected = static_cast<std::size_t>(
        BoundedRandom(random, static_cast<std::uint64_t>(remaining)));
    std::swap(order[remaining - 1U], order[selected]);
  }
  return order;
}

[[nodiscard]] double RandomAngle(std::mt19937_64& random) {
  // mt19937_64 is standardized. Mapping its high 53 bits explicitly avoids
  // implementation-defined uniform_real_distribution transformations.
  constexpr double kInverseTwoTo53 =
      1.0 / static_cast<double>(std::uint64_t{1} << 53U);
  const double unit =
      static_cast<double>(random() >> 11U) * kInverseTwoTo53;
  return (2.0 * unit - 1.0) * std::numbers::pi_v<double>;
}

[[nodiscard]] double RandomBoundaryAngle(std::mt19937_64& random) {
  constexpr double kInverseTwoTo53 =
      1.0 / static_cast<double>(std::uint64_t{1} << 53U);
  const double unit =
      static_cast<double>(random() >> 11U) * kInverseTwoTo53;
  // Keep the angle strictly away from 0 and pi. This prevents the generic Rz
  // boundary from accidentally degenerating into an identity/global phase.
  return (0.125 + 0.75 * unit) * std::numbers::pi_v<double>;
}

void CheckExternalBlockBoundary(std::uint32_t num_qubits,
                                std::uint32_t block_bits) {
  CheckQubitCount(num_qubits);
  if (block_bits == 0U || block_bits >= num_qubits) {
    throw std::invalid_argument(
        "block-monomial workloads require 0 < block_bits < num_qubits");
  }
  if (num_qubits - block_bits < 2U) {
    throw std::invalid_argument(
        "block-monomial workloads require at least 2 external qubits");
  }
}

[[nodiscard]] Gate UnnamedSignedMonomial(std::uint32_t first,
                                         std::uint32_t second) {
  Gate gate;
  gate.name = "signed_monomial";
  gate.targets = {first, second};
  gate.matrix.assign(16U, kZero);
  // Column-to-row action: 0->2(+i), 1->0(-1), 2->3(-i), 3->1(+1).
  // The non-semantic name ensures algebra recognition cannot depend on a
  // built-in gate name.
  gate.matrix[8U] = kImaginary;
  gate.matrix[1U] = {-1.0, 0.0};
  gate.matrix[14U] = -kImaginary;
  gate.matrix[7U] = kOne;
  return gate;
}

void AppendExternalMonomialEpoch(Circuit& circuit,
                                 std::uint32_t block_bits,
                                 std::uint32_t epoch_length,
                                 std::mt19937_64& random) {
  const std::uint32_t external_count =
      circuit.num_qubits - block_bits;
  for (std::uint32_t index = 0U; index < epoch_length; ++index) {
    switch (index % 8U) {
      case 0U:
        circuit.gates.push_back(PauliX(RandomQubitInRange(
            random, block_bits, external_count)));
        break;
      case 1U:
        circuit.gates.push_back(PauliY(RandomQubitInRange(
            random, block_bits, external_count)));
        break;
      case 2U:
        circuit.gates.push_back(PauliZ(RandomQubitInRange(
            random, block_bits, external_count)));
        break;
      case 3U:
        circuit.gates.push_back(PhaseS(RandomQubitInRange(
            random, block_bits, external_count)));
        break;
      case 4U: {
        const auto [control, target] = RandomQubitPairInRange(
            random, block_bits, external_count);
        circuit.gates.push_back(Cnot(control, target));
        break;
      }
      case 5U: {
        const auto [control, target] = RandomQubitPairInRange(
            random, block_bits, external_count);
        circuit.gates.push_back(Cz(control, target));
        break;
      }
      case 6U: {
        const auto [first, second] = RandomQubitPairInRange(
            random, block_bits, external_count);
        circuit.gates.push_back(Swap(first, second));
        break;
      }
      case 7U: {
        const auto [first, second] = RandomQubitPairInRange(
            random, block_bits, external_count);
        circuit.gates.push_back(UnnamedSignedMonomial(first, second));
        break;
      }
      default:
        throw std::logic_error("unreachable monomial epoch gate kind");
    }
  }
}

}  // namespace

Gate Hadamard(std::uint32_t target) {
  const double scale = 1.0 / std::numbers::sqrt2_v<double>;
  return {"h", {target}, {},
          {{scale, 0.0}, {scale, 0.0}, {scale, 0.0}, {-scale, 0.0}}};
}

Gate PauliX(std::uint32_t target) {
  return {"x", {target}, {}, {kZero, kOne, kOne, kZero}};
}

Gate PauliY(std::uint32_t target) {
  return {"y", {target}, {},
          {kZero, -kImaginary, kImaginary, kZero}};
}

Gate PauliZ(std::uint32_t target) {
  return {"z", {target}, {}, {kOne, kZero, kZero, {-1.0, 0.0}}};
}

Gate PhaseS(std::uint32_t target) {
  return {"s", {target}, {}, {kOne, kZero, kZero, kImaginary}};
}

Gate PhaseSdg(std::uint32_t target) {
  return {"sdg", {target}, {}, {kOne, kZero, kZero, -kImaginary}};
}

Gate Rz(std::uint32_t target, double radians) {
  const std::complex<double> low = std::polar(1.0, -0.5 * radians);
  const std::complex<double> high = std::polar(1.0, 0.5 * radians);
  return {"rz", {target}, {}, {low, kZero, kZero, high}};
}

Gate Rx(std::uint32_t target, double radians) {
  if (!std::isfinite(radians)) {
    throw std::invalid_argument("Rx angle must be finite");
  }
  const double cosine = std::cos(0.5 * radians);
  const double sine = std::sin(0.5 * radians);
  return {"rx", {target}, {},
          {{cosine, 0.0}, {0.0, -sine}, {0.0, -sine}, {cosine, 0.0}}};
}

Gate Cnot(std::uint32_t control, std::uint32_t target) {
  Gate gate = PauliX(target);
  gate.name = "cx";
  gate.controls.push_back({control, true});
  return gate;
}

Gate Cz(std::uint32_t control, std::uint32_t target) {
  Gate gate = PauliZ(target);
  gate.name = "cz";
  gate.controls.push_back({control, true});
  return gate;
}

Gate ControlledPhase(std::uint32_t control, std::uint32_t target,
                     double radians) {
  if (!std::isfinite(radians)) {
    throw std::invalid_argument("controlled phase angle must be finite");
  }
  Gate gate;
  gate.name = "cp";
  gate.targets = {target};
  gate.controls = {{control, true}};
  gate.matrix = {kOne, kZero, kZero, std::polar(1.0, radians)};
  return gate;
}

Gate Swap(std::uint32_t first, std::uint32_t second) {
  return {
      "swap",
      {first, second},
      {},
      {
          kOne,  kZero, kZero, kZero,
          kZero, kZero, kOne,  kZero,
          kZero, kOne,  kZero, kZero,
          kZero, kZero, kZero, kOne,
      },
  };
}

Gate Rbs(std::uint32_t first, std::uint32_t second, double radians) {
  if (!std::isfinite(radians)) {
    throw std::invalid_argument("RBS angle must be finite");
  }
  const double cosine = std::cos(radians);
  const double sine = std::sin(radians);
  return {"rbs", {first, second}, {},
          {kOne, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
           {0.0, 0.0}, {cosine, 0.0}, {-sine, 0.0}, {0.0, 0.0},
           {0.0, 0.0}, {sine, 0.0}, {cosine, 0.0}, {0.0, 0.0},
           {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, kOne}};
}

Circuit MakeGhzCircuit(std::uint32_t num_qubits) {
  CheckQubitCount(num_qubits);
  Circuit circuit{num_qubits, 0, {}};
  circuit.gates.reserve(num_qubits);
  circuit.gates.push_back(Hadamard(0));
  for (std::uint32_t target = 1; target < num_qubits; ++target) {
    circuit.gates.push_back(Cnot(target - 1, target));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeQftCircuit(std::uint32_t num_qubits) {
  CheckQubitCount(num_qubits);
  Circuit circuit{num_qubits, 0U, {}};
  const std::uint64_t phase_count =
      static_cast<std::uint64_t>(num_qubits) * (num_qubits - 1U) / 2U;
  const std::uint64_t swap_count = num_qubits / 2U;
  ReserveGates(circuit, num_qubits + phase_count + swap_count);
  for (std::uint32_t target = 0U; target < num_qubits; ++target) {
    circuit.gates.push_back(Hadamard(target));
    for (std::uint32_t control = target + 1U; control < num_qubits;
         ++control) {
      const std::uint32_t separation = control - target;
      const double radians = std::numbers::pi_v<double> /
                             static_cast<double>(std::uint64_t{1}
                                                 << separation);
      circuit.gates.push_back(ControlledPhase(control, target, radians));
    }
  }
  for (std::uint32_t low = 0U; low < num_qubits / 2U; ++low) {
    circuit.gates.push_back(Swap(low, num_qubits - low - 1U));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeSeededQftCircuit(std::uint32_t num_qubits,
                             std::uint64_t seed) {
  Circuit qft = MakeQftCircuit(num_qubits);
  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(
      circuit,
      static_cast<std::uint64_t>(num_qubits) +
          static_cast<std::uint64_t>(qft.gates.size()));
  const std::uint64_t basis_pattern = seed;
  for (std::uint32_t qubit = 0U; qubit < num_qubits; ++qubit) {
    if (((basis_pattern >> qubit) & 1U) != 0U) {
      circuit.gates.push_back(PauliX(qubit));
    }
  }
  circuit.gates.insert(
      circuit.gates.end(),
      std::make_move_iterator(qft.gates.begin()),
      std::make_move_iterator(qft.gates.end()));
  circuit.Validate();
  return circuit;
}

Circuit MakeQaoaRingCircuit(std::uint32_t num_qubits, std::uint32_t depth,
                            std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  if (num_qubits < 2U || depth == 0U) {
    throw std::invalid_argument(
        "ring QAOA requires at least two qubits and one layer");
  }
  Circuit circuit{num_qubits, seed, {}};
  // H preparation plus, per layer, three gates per ring edge and one mixer
  // gate per qubit. All choices are deterministic functions of the seed.
  ReserveGates(circuit, num_qubits +
                            static_cast<std::uint64_t>(depth) *
                                (4U * num_qubits));
  std::mt19937_64 random(seed);
  for (std::uint32_t qubit = 0U; qubit < num_qubits; ++qubit) {
    circuit.gates.push_back(Hadamard(qubit));
  }
  for (std::uint32_t layer = 0U; layer < depth; ++layer) {
    const double gamma = RandomBoundaryAngle(random);
    const double beta = RandomBoundaryAngle(random);
    for (std::uint32_t source = 0U; source < num_qubits; ++source) {
      const std::uint32_t target = (source + 1U) % num_qubits;
      circuit.gates.push_back(Cnot(source, target));
      circuit.gates.push_back(Rz(target, 2.0 * gamma));
      circuit.gates.push_back(Cnot(source, target));
    }
    for (std::uint32_t qubit = 0U; qubit < num_qubits; ++qubit) {
      circuit.gates.push_back(Rx(qubit, 2.0 * beta));
    }
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeFixedHammingWeightCircuit(std::uint32_t num_qubits,
                                      std::uint32_t depth,
                                      std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  if (num_qubits < 2U) {
    throw std::invalid_argument(
        "fixed-Hamming-weight circuit requires at least two qubits");
  }
  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, static_cast<std::uint64_t>(depth) + 1U);
  circuit.gates.push_back(PauliX(0U));
  std::mt19937_64 random(seed);
  for (std::uint32_t index = 0U; index < depth; ++index) {
    const auto [first, second] = RandomQubitPair(random, num_qubits);
    circuit.gates.push_back(Rbs(first, second, RandomBoundaryAngle(random)));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeReversibleCircuit(std::uint32_t num_qubits,
                              std::uint32_t depth,
                              std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  Circuit circuit{num_qubits, seed, {}};
  std::mt19937_64 random(seed);
  std::uniform_int_distribution<std::uint32_t> qubit(0, num_qubits - 1);
  std::bernoulli_distribution choose_controlled(num_qubits > 1 ? 0.6 : 0.0);
  circuit.gates.reserve(depth);
  for (std::uint32_t i = 0; i < depth; ++i) {
    const auto target = qubit(random);
    if (!choose_controlled(random)) {
      circuit.gates.push_back(PauliX(target));
      continue;
    }
    auto control = qubit(random);
    while (control == target) {
      control = qubit(random);
    }
    circuit.gates.push_back(Cnot(control, target));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeAffineReversibleCircuit(std::uint32_t num_qubits,
                                    std::uint32_t depth,
                                    std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, depth);
  std::mt19937_64 random(seed);
  const std::uint32_t kind_offset =
      static_cast<std::uint32_t>(seed % 3U);
  for (std::uint32_t index = 0U; index < depth; ++index) {
    if (num_qubits == 1U ||
        (index + kind_offset) % 3U == 0U) {
      circuit.gates.push_back(PauliX(RandomQubit(random, num_qubits)));
      continue;
    }
    const auto [first, second] = RandomQubitPair(random, num_qubits);
    if ((index + kind_offset) % 3U == 1U) {
      circuit.gates.push_back(Cnot(first, second));
    } else {
      circuit.gates.push_back(Swap(first, second));
    }
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeHadamardPrefixCircuit(std::uint32_t num_qubits,
                                  std::uint32_t active_qubits) {
  CheckQubitCount(num_qubits);
  if (active_qubits > num_qubits) {
    throw std::invalid_argument("active_qubits exceeds num_qubits");
  }
  Circuit circuit{num_qubits, 0, {}};
  circuit.gates.reserve(active_qubits);
  for (std::uint32_t qubit = 0; qubit < active_qubits; ++qubit) {
    circuit.gates.push_back(Hadamard(qubit));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakePhaseHeavyCircuit(std::uint32_t num_qubits,
                              std::uint32_t depth,
                              std::uint32_t active_qubits,
                              std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  if (active_qubits > num_qubits) {
    throw std::invalid_argument("active_qubits exceeds num_qubits");
  }
  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, static_cast<std::uint64_t>(active_qubits) +
                            static_cast<std::uint64_t>(depth));
  std::mt19937_64 random(seed);
  const std::vector<std::uint32_t> preparation_order =
      RandomQubitOrder(random, num_qubits);
  for (std::uint32_t index = 0U; index < active_qubits; ++index) {
    circuit.gates.push_back(Hadamard(preparation_order[index]));
  }

  const std::uint32_t kind_offset =
      static_cast<std::uint32_t>(seed % 5U);
  for (std::uint32_t layer = 0U; layer < depth; ++layer) {
    const std::uint32_t target = RandomQubit(random, num_qubits);
    switch ((layer + kind_offset) % 5U) {
      case 0U:
        circuit.gates.push_back(PauliZ(target));
        break;
      case 1U:
        circuit.gates.push_back(PhaseS(target));
        break;
      case 2U:
        circuit.gates.push_back(PhaseSdg(target));
        break;
      case 3U:
        circuit.gates.push_back(Rz(target, RandomAngle(random)));
        break;
      case 4U:
        if (num_qubits == 1U) {
          circuit.gates.push_back(Rz(target, RandomAngle(random)));
        } else {
          const auto [control, controlled_target] =
              RandomQubitPair(random, num_qubits);
          circuit.gates.push_back(Cz(control, controlled_target));
        }
        break;
      default:
        throw std::logic_error("unreachable phase workload gate kind");
    }
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeHeavyTailMonomialCircuit(std::uint32_t num_qubits,
                                     std::uint32_t depth,
                                     std::uint32_t active_qubits,
                                     std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  if (active_qubits == 0U || active_qubits > num_qubits) {
    throw std::invalid_argument(
        "heavy-tail active_qubits must be in [1, num_qubits]");
  }

  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, static_cast<std::uint64_t>(active_qubits) +
                            static_cast<std::uint64_t>(depth));
  std::mt19937_64 random(seed);
  const std::vector<std::uint32_t> order =
      RandomQubitOrder(random, num_qubits);

  // If p_i is the |1> probability for product factor i, Rx(2 asin(sqrt(p_i)))
  // prepares it exactly up to ordinary floating-point gate arithmetic. The
  // geometric decay creates a reproducible low-mass tail without embedding a
  // pruning threshold or an accuracy target in the workload itself.
  constexpr double kHeadProbability = 0.2;
  constexpr double kProbabilityHalfLifeQubits = 3.0;
  for (std::uint32_t index = 0U; index < active_qubits; ++index) {
    const double probability =
        kHeadProbability *
        std::exp2(-static_cast<double>(index) /
                  kProbabilityHalfLifeQubits);
    const double angle =
        2.0 * std::asin(std::sqrt(probability));
    circuit.gates.push_back(Rx(order[index], angle));
  }

  // The body changes phases and locations, but not the multiset of amplitude
  // magnitudes. It therefore measures pruning/compaction and sparse dispatch
  // costs after a known heavy-tailed preparation rather than manufacturing
  // fresh approximation opportunity at every layer.
  const std::uint32_t kind_offset =
      static_cast<std::uint32_t>(seed % 5U);
  for (std::uint32_t layer = 0U; layer < depth; ++layer) {
    switch ((layer + kind_offset) % 5U) {
      case 0U:
        circuit.gates.push_back(
            Rz(RandomQubit(random, num_qubits), RandomAngle(random)));
        break;
      case 1U:
        circuit.gates.push_back(PauliX(
            RandomQubit(random, num_qubits)));
        break;
      case 2U:
        if (num_qubits == 1U) {
          circuit.gates.push_back(PhaseS(0U));
        } else {
          const auto [control, target] =
              RandomQubitPair(random, num_qubits);
          circuit.gates.push_back(Cz(control, target));
        }
        break;
      case 3U:
        if (num_qubits == 1U) {
          circuit.gates.push_back(PauliZ(0U));
        } else {
          const auto [control, target] =
              RandomQubitPair(random, num_qubits);
          circuit.gates.push_back(Cnot(control, target));
        }
        break;
      case 4U:
        if (num_qubits == 1U) {
          circuit.gates.push_back(PhaseSdg(0U));
        } else {
          const auto [first, second] =
              RandomQubitPair(random, num_qubits);
          circuit.gates.push_back(Swap(first, second));
        }
        break;
      default:
        throw std::logic_error("unreachable heavy-tail gate kind");
    }
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeControlledMixingCircuit(std::uint32_t num_qubits,
                                    std::uint32_t depth,
                                    std::uint32_t active_qubits,
                                    std::uint64_t seed) {
  CheckQubitCount(num_qubits);
  if (num_qubits < 2U) {
    throw std::invalid_argument(
        "controlled-mixing workload requires at least 2 qubits");
  }
  if (active_qubits >= num_qubits) {
    throw std::invalid_argument(
        "controlled-mixing active_qubits must leave one control qubit");
  }

  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, static_cast<std::uint64_t>(depth) + 1U);
  std::mt19937_64 random(seed);
  const std::vector<std::uint32_t> order =
      RandomQubitOrder(random, num_qubits);
  const std::uint32_t control = order.front();
  circuit.gates.push_back(Hadamard(control));

  const std::uint32_t mixing_gates = std::min(depth, active_qubits);
  for (std::uint32_t layer = 0U; layer < depth; ++layer) {
    const std::size_t target_offset =
        1U + static_cast<std::size_t>(layer % (num_qubits - 1U));
    const std::uint32_t target = order[target_offset];
    if (layer < mixing_gates) {
      Gate gate = Hadamard(target);
      gate.name = "ch";
      gate.controls.push_back({control, true});
      circuit.gates.push_back(std::move(gate));
    } else {
      Gate gate = Rz(target, RandomAngle(random));
      gate.name = "crz";
      gate.controls.push_back({control, true});
      circuit.gates.push_back(std::move(gate));
    }
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeBlockMonomialEpochCircuit(std::uint32_t num_qubits,
                                      std::uint32_t block_bits,
                                      std::uint32_t epoch_length,
                                      std::uint64_t seed) {
  CheckExternalBlockBoundary(num_qubits, block_bits);
  if (epoch_length == 0U) {
    throw std::invalid_argument(
        "block-monomial epoch_length must be positive");
  }
  Circuit circuit{num_qubits, seed, {}};
  ReserveGates(circuit, epoch_length);
  std::mt19937_64 random(seed);
  AppendExternalMonomialEpoch(
      circuit, block_bits, epoch_length, random);
  circuit.Validate();
  return circuit;
}

Circuit MakeMonomialMixingHybridCircuit(std::uint32_t num_qubits,
                                        std::uint32_t block_bits,
                                        std::uint32_t epoch_length,
                                        std::uint32_t epochs,
                                        std::uint64_t seed) {
  CheckExternalBlockBoundary(num_qubits, block_bits);
  if (epoch_length == 0U) {
    throw std::invalid_argument(
        "monomial-mixing epoch_length must be positive");
  }
  if (epochs == 0U) {
    throw std::invalid_argument(
        "monomial-mixing epochs must be positive");
  }

  Circuit circuit{num_qubits, seed, {}};
  const std::uint64_t gates_per_epoch =
      static_cast<std::uint64_t>(epoch_length) + 2U;
  const std::uint64_t gate_count =
      gates_per_epoch * static_cast<std::uint64_t>(epochs);
  ReserveGates(circuit, gate_count);
  std::mt19937_64 random(seed);
  const std::uint32_t external_count = num_qubits - block_bits;
  for (std::uint32_t epoch = 0U; epoch < epochs; ++epoch) {
    AppendExternalMonomialEpoch(
        circuit, block_bits, epoch_length, random);
    const std::uint32_t boundary_target = RandomQubitInRange(
        random, block_bits, external_count);
    circuit.gates.push_back(Hadamard(boundary_target));
    circuit.gates.push_back(
        Rz(boundary_target, RandomBoundaryAngle(random)));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeMonomialLocalMixingHybridCircuit(
    std::uint32_t num_qubits, std::uint32_t block_bits,
    std::uint32_t epoch_length, std::uint32_t epochs,
    std::uint32_t active_external_qubits, std::uint64_t seed) {
  CheckExternalBlockBoundary(num_qubits, block_bits);
  if (epoch_length == 0U) {
    throw std::invalid_argument(
        "monomial-local-mixing epoch_length must be positive");
  }
  if (epochs == 0U) {
    throw std::invalid_argument(
        "monomial-local-mixing epochs must be positive");
  }
  const std::uint32_t external_count = num_qubits - block_bits;
  if (active_external_qubits > external_count) {
    throw std::invalid_argument(
        "monomial-local-mixing active external qubits exceed layout");
  }

  Circuit circuit{num_qubits, seed, {}};
  const std::uint64_t gates_per_epoch =
      static_cast<std::uint64_t>(epoch_length) + 2U;
  ReserveGates(circuit,
               static_cast<std::uint64_t>(active_external_qubits) +
                   gates_per_epoch * static_cast<std::uint64_t>(epochs));
  std::mt19937_64 random(seed);
  for (std::uint32_t offset = 0U;
       offset < active_external_qubits; ++offset) {
    circuit.gates.push_back(Hadamard(block_bits + offset));
  }
  for (std::uint32_t epoch = 0U; epoch < epochs; ++epoch) {
    AppendExternalMonomialEpoch(
        circuit, block_bits, epoch_length, random);
    const std::uint32_t boundary_target =
        RandomQubitInRange(random, 0U, block_bits);
    circuit.gates.push_back(Hadamard(boundary_target));
    circuit.gates.push_back(
        Rz(boundary_target, RandomBoundaryAngle(random)));
  }
  circuit.Validate();
  return circuit;
}

Circuit MakeRandomCircuit(std::uint32_t num_qubits, std::uint32_t depth,
                          std::uint64_t seed,
                          double hadamard_probability) {
  CheckQubitCount(num_qubits);
  if (!std::isfinite(hadamard_probability) ||
      hadamard_probability < 0.0 || hadamard_probability > 1.0) {
    throw std::invalid_argument(
        "hadamard_probability must be finite and in [0, 1]");
  }
  Circuit circuit{num_qubits, seed, {}};
  std::mt19937_64 random(seed);
  std::uniform_int_distribution<std::uint32_t> qubit(0, num_qubits - 1);
  std::uniform_real_distribution<double> angle(-std::numbers::pi_v<double>,
                                                std::numbers::pi_v<double>);
  std::bernoulli_distribution choose_h(hadamard_probability);
  std::bernoulli_distribution choose_entangle(num_qubits > 1 ? 0.35 : 0.0);
  circuit.gates.reserve(static_cast<std::size_t>(depth) * num_qubits);
  for (std::uint32_t layer = 0; layer < depth; ++layer) {
    for (std::uint32_t q = 0; q < num_qubits; ++q) {
      circuit.gates.push_back(choose_h(random) ? Hadamard(q)
                                               : Rz(q, angle(random)));
    }
    if (choose_entangle(random)) {
      const auto target = qubit(random);
      auto control = qubit(random);
      while (control == target) {
        control = qubit(random);
      }
      circuit.gates.push_back(Cnot(control, target));
    }
  }
  circuit.Validate();
  return circuit;
}

}  // namespace sparseq
