#pragma once

#include <cstdint>

#include "sparseq/types.hpp"

namespace sparseq {

[[nodiscard]] Gate Hadamard(std::uint32_t target);
[[nodiscard]] Gate PauliX(std::uint32_t target);
[[nodiscard]] Gate PauliY(std::uint32_t target);
[[nodiscard]] Gate PauliZ(std::uint32_t target);
[[nodiscard]] Gate PhaseS(std::uint32_t target);
[[nodiscard]] Gate PhaseSdg(std::uint32_t target);
[[nodiscard]] Gate Rz(std::uint32_t target, double radians);
[[nodiscard]] Gate Rx(std::uint32_t target, double radians);
[[nodiscard]] Gate Cnot(std::uint32_t control, std::uint32_t target);
[[nodiscard]] Gate Cz(std::uint32_t control, std::uint32_t target);
[[nodiscard]] Gate ControlledPhase(std::uint32_t control,
                                   std::uint32_t target, double radians);
[[nodiscard]] Gate Swap(std::uint32_t first, std::uint32_t second);
// Real number-conserving beam splitter on the |01>,|10> subspace.
[[nodiscard]] Gate Rbs(std::uint32_t first, std::uint32_t second,
                       double radians);

[[nodiscard]] Circuit MakeGhzCircuit(std::uint32_t num_qubits);
// Canonical computational-basis QFT: controlled phase rotations followed by
// the terminal bit reversal, emitted exclusively as supported 1--2 target IR.
[[nodiscard]] Circuit MakeQftCircuit(std::uint32_t num_qubits);
// Seeded computational-basis preparation followed by the canonical QFT.
// This preserves QFT's dense-support behavior while providing independent
// circuit instances for crossed-seed evaluation.
[[nodiscard]] Circuit MakeSeededQftCircuit(
    std::uint32_t num_qubits, std::uint64_t seed);
// Ring-MaxCut QAOA with `depth` cost/mixer layers, decomposed into supported
// H, CX, Rz, and Rx gates rather than an opaque multi-qubit primitive.
[[nodiscard]] Circuit MakeQaoaRingCircuit(std::uint32_t num_qubits,
                                          std::uint32_t depth,
                                          std::uint64_t seed);
// Starts in one excitation and applies deterministic number-conserving RBS
// gates; support remains in the Hamming-weight-one subspace while payload
// mixing, cancellation, and two-target block orbits remain nontrivial.
[[nodiscard]] Circuit MakeFixedHammingWeightCircuit(
    std::uint32_t num_qubits, std::uint32_t depth, std::uint64_t seed);
[[nodiscard]] Circuit MakeReversibleCircuit(std::uint32_t num_qubits,
                                            std::uint32_t depth,
                                            std::uint64_t seed);
// Emits exactly depth X/CX/SWAP gates and therefore preserves a one-amplitude
// computational-basis state throughout execution.
[[nodiscard]] Circuit MakeAffineReversibleCircuit(std::uint32_t num_qubits,
                                                  std::uint32_t depth,
                                                  std::uint64_t seed);
[[nodiscard]] Circuit MakeHadamardPrefixCircuit(std::uint32_t num_qubits,
                                                std::uint32_t active_qubits);
// Prepares 2^active_qubits amplitudes and follows with exactly depth diagonal
// Z/S/Sdg/Rz/CZ gates, so no phase gate can expand computational-basis support.
[[nodiscard]] Circuit MakePhaseHeavyCircuit(std::uint32_t num_qubits,
                                            std::uint32_t depth,
                                            std::uint32_t active_qubits,
                                            std::uint64_t seed);
// Synthetic approximation diagnostic. A deterministic sequence of unequal
// Rx probabilities prepares a long-tailed product distribution, after which
// only diagonal or signed-monomial gates preserve the probability multiset.
// This isolates whether an accuracy-budgeted backend can remove low-mass
// payload without conflating pruning with subsequent dense mixing.
[[nodiscard]] Circuit MakeHeavyTailMonomialCircuit(
    std::uint32_t num_qubits, std::uint32_t depth,
    std::uint32_t active_qubits, std::uint64_t seed);
// Places one control in superposition, then applies controlled-H to at most
// active_qubits distinct targets. After k=min(depth, active_qubits) mixing
// gates, exact mathematical support contains 1+2^k amplitudes. Remaining gates
// are controlled diagonal phases and do not expand support.
[[nodiscard]] Circuit MakeControlledMixingCircuit(
    std::uint32_t num_qubits, std::uint32_t depth,
    std::uint32_t active_qubits, std::uint64_t seed);
// Emits one epoch of exactly epoch_length signed-monomial gates. Every target
// and control is in [block_bits, num_qubits), so the complete epoch acts only
// on logical block-ID bits and preserves exact amplitude support cardinality.
[[nodiscard]] Circuit MakeBlockMonomialEpochCircuit(
    std::uint32_t num_qubits, std::uint32_t block_bits,
    std::uint32_t epoch_length, std::uint64_t seed);
// Repeats: epoch_length external signed-monomial gates, then external H and Rz
// boundary gates. The H forces a support-changing flush boundary while Rz
// supplies a generic, support-preserving phase immediately after it.
[[nodiscard]] Circuit MakeMonomialMixingHybridCircuit(
    std::uint32_t num_qubits, std::uint32_t block_bits,
    std::uint32_t epoch_length, std::uint32_t epochs,
    std::uint64_t seed);
// Repeats an external monomial epoch followed by block-local H and Rz. The
// payload kernels are universal within each block, while every block-global
// signed-unit phase can remain as metadata across the local boundary.
[[nodiscard]] Circuit MakeMonomialLocalMixingHybridCircuit(
    std::uint32_t num_qubits, std::uint32_t block_bits,
    std::uint32_t epoch_length, std::uint32_t epochs,
    std::uint32_t active_external_qubits, std::uint64_t seed);
[[nodiscard]] Circuit MakeRandomCircuit(std::uint32_t num_qubits,
                                        std::uint32_t depth,
                                        std::uint64_t seed,
                                        double hadamard_probability = 0.5);

}  // namespace sparseq
