#include "sparseq/exact_orbit_executor.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace sparseq::orbitscale {
namespace {

constexpr std::uint32_t kMaximumQubits = 62U;

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error("orbit executor dimension exceeds uint64_t");
  }
  return std::uint64_t{1} << exponent;
}

template <typename Real>
[[nodiscard]] bool IsExactZero(
    const std::complex<Real>& value) noexcept {
  return value.real() == Real{0} && value.imag() == Real{0};
}

template <typename Real>
[[nodiscard]] std::complex<Real> Narrow(
    const std::complex<double>& value) noexcept {
  return {static_cast<Real>(value.real()), static_cast<Real>(value.imag())};
}

template <typename Real>
[[nodiscard]] std::complex<double> Widen(
    const std::complex<Real>& value) noexcept {
  return {static_cast<double>(value.real()),
          static_cast<double>(value.imag())};
}

[[nodiscard]] bool ControlsMatch(
    std::uint64_t index, const std::vector<Control>& controls) noexcept {
  for (const Control& control : controls) {
    const bool value =
        ((index >> control.qubit) & std::uint64_t{1}) != 0U;
    if (value != control.value) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::uint64_t InsertTargetBits(
    std::uint64_t target_zero_index, std::uint32_t target_state,
    const std::vector<std::uint32_t>& targets) noexcept {
  std::uint64_t index = target_zero_index;
  for (std::size_t target_position = 0U;
       target_position < targets.size(); ++target_position) {
    if ((target_state &
         (std::uint32_t{1} << target_position)) != 0U) {
      index |= std::uint64_t{1} << targets[target_position];
    }
  }
  return index;
}

void ValidateConfiguration(const ExactOrbitExecutorConfig& config) {
  if (config.num_qubits > kMaximumQubits) {
    throw std::invalid_argument(
        "exact orbit executor supports at most 62 qubits");
  }
  if (config.block_bits > config.num_qubits) {
    throw std::invalid_argument(
        "block_bits cannot exceed num_qubits");
  }
  if (config.precision != Precision::kFp32 &&
      config.precision != Precision::kFp64) {
    throw std::invalid_argument(
        "exact orbit executor requires FP32 or FP64");
  }
}

void ValidateInputBlocks(const LogicalBlockMap& blocks,
                         std::uint64_t logical_block_count,
                         std::uint64_t block_size) {
  if (block_size >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("logical block size does not fit size_t");
  }
  const auto expected_size = static_cast<std::size_t>(block_size);
  for (const auto& [logical_block, payload] : blocks) {
    if (logical_block >= logical_block_count) {
      throw std::out_of_range(
          "logical block ID is outside the configured state");
    }
    if (payload.size() != expected_size) {
      throw std::invalid_argument(
          "logical block payload has the wrong amplitude count");
    }
  }
}

template <typename Real>
[[nodiscard]] ExactOrbitExecutionResult ExecuteTyped(
    const LogicalBlockMap& committed_blocks, const Gate& gate,
    const ExactOrbitExecutorConfig& config, std::uint64_t block_size,
    std::uint64_t logical_block_count) {
  using Complex = std::complex<Real>;
  using TypedPayload = std::vector<Complex>;
  using TypedBlockMap = std::map<std::uint64_t, TypedPayload>;

  const auto typed_block_size = static_cast<std::size_t>(block_size);
  TypedBlockMap input_blocks;
  for (const auto& [logical_block, payload] : committed_blocks) {
    TypedPayload typed_payload(typed_block_size);
    bool native_payload_has_nonzero = false;
    for (std::size_t offset = 0U; offset < payload.size(); ++offset) {
      typed_payload[offset] = Narrow<Real>(payload[offset]);
      native_payload_has_nonzero =
          native_payload_has_nonzero ||
          !IsExactZero(typed_payload[offset]);
    }
    if (!native_payload_has_nonzero) {
      throw std::invalid_argument(
          "committed support contains an exactly zero native-precision "
          "block");
    }
    input_blocks.emplace(logical_block, std::move(typed_payload));
  }

  // The candidate begins as an isolated copy. Untouched controlled blocks
  // remain unchanged, and no write is externally visible before the caller's
  // generation commit.
  TypedBlockMap candidate_blocks = input_blocks;

  std::uint64_t high_target_mask = 0U;
  std::uint64_t low_target_mask = 0U;
  std::uint32_t external_target_count = 0U;
  for (const std::uint32_t target : gate.targets) {
    if (target < config.block_bits) {
      low_target_mask |= std::uint64_t{1} << target;
    } else {
      high_target_mask |=
          std::uint64_t{1} << (target - config.block_bits);
      ++external_target_count;
    }
  }

  std::set<std::uint64_t> block_orbit_bases;
  for (const auto& [logical_block, payload] : input_blocks) {
    static_cast<void>(payload);
    block_orbit_bases.insert(logical_block & ~high_target_mask);
  }

  ExactOrbitExecutionCounters counters;
  counters.active_block_orbits =
      static_cast<std::uint64_t>(block_orbit_bases.size());
  counters.block_orbit_members_per_orbit =
      PowerOfTwo(external_target_count);
  if (counters.active_block_orbits >
      std::numeric_limits<std::uint64_t>::max() /
          counters.block_orbit_members_per_orbit) {
    throw std::overflow_error("complete block member count overflow");
  }
  counters.complete_block_members_considered =
      counters.active_block_orbits *
      counters.block_orbit_members_per_orbit;
  counters.present_input_blocks =
      static_cast<std::uint64_t>(input_blocks.size());

  for (const std::uint64_t block_orbit_base : block_orbit_bases) {
    for (std::uint64_t member_bits = 0U;
         member_bits < counters.block_orbit_members_per_orbit;
         ++member_bits) {
      std::uint64_t member = block_orbit_base;
      std::uint32_t external_position = 0U;
      for (const std::uint32_t target : gate.targets) {
        if (target < config.block_bits) {
          continue;
        }
        if ((member_bits &
             (std::uint64_t{1} << external_position)) != 0U) {
          member |=
              std::uint64_t{1} << (target - config.block_bits);
        }
        ++external_position;
      }
      if (input_blocks.contains(member)) {
        ++counters.present_input_members_loaded;
      }
      // Every member of an active block orbit is a real candidate, including
      // an absent member whose computed output remains exactly zero. It must
      // reach the independent classifier/witness passes below rather than
      // disappearing as a side effect of sparse allocation.
      candidate_blocks.try_emplace(member, typed_block_size);
    }
  }

  const std::uint32_t target_states =
      std::uint32_t{1} << gate.targets.size();
  std::array<Complex, 4U> inputs{};
  std::array<Complex, 4U> outputs{};
  std::array<Complex, 16U> matrix{};
  for (std::size_t index = 0U; index < gate.matrix.size(); ++index) {
    matrix[index] = Narrow<Real>(gate.matrix[index]);
  }

  const auto read_input =
      [&input_blocks, block_size](std::uint64_t index) -> Complex {
    const std::uint64_t logical_block = index / block_size;
    const auto found = input_blocks.find(logical_block);
    if (found == input_blocks.end()) {
      return {};
    }
    return found->second[static_cast<std::size_t>(index % block_size)];
  };

  const auto write_candidate =
      [&candidate_blocks, block_size,
       typed_block_size](std::uint64_t index, Complex value) {
    const std::uint64_t logical_block = index / block_size;
    const std::size_t offset =
        static_cast<std::size_t>(index % block_size);
    auto found = candidate_blocks.find(logical_block);
    if (found == candidate_blocks.end()) {
      if (IsExactZero(value)) {
        return;
      }
      TypedPayload payload(typed_block_size);
      payload[offset] = value;
      candidate_blocks.emplace(logical_block, std::move(payload));
      return;
    }
    found->second[offset] = value;
  };

  for (const std::uint64_t block_orbit_base : block_orbit_bases) {
    const std::uint64_t representative =
        block_orbit_base * block_size;
    for (std::uint64_t local_base = 0U; local_base < block_size;
         ++local_base) {
      if ((local_base & low_target_mask) != 0U) {
        continue;
      }
      const std::uint64_t orbit_base = representative | local_base;
      if (!ControlsMatch(orbit_base, gate.controls)) {
        continue;
      }

      bool orbit_is_zero = true;
      for (std::uint32_t column = 0U; column < target_states;
           ++column) {
        const std::uint64_t index =
            InsertTargetBits(orbit_base, column, gate.targets);
        inputs[column] = read_input(index);
        orbit_is_zero =
            orbit_is_zero && IsExactZero(inputs[column]);
      }
      if (orbit_is_zero) {
        continue;
      }
      ++counters.executed_nonzero_amplitude_orbits;

      for (std::uint32_t row = 0U; row < target_states; ++row) {
        Complex sum{};
        for (std::uint32_t column = 0U; column < target_states;
             ++column) {
          sum +=
              matrix[static_cast<std::size_t>(row) * target_states +
                     column] *
              inputs[column];
        }
        outputs[row] = sum;
      }
      for (std::uint32_t row = 0U; row < target_states; ++row) {
        write_candidate(
            InsertTargetBits(orbit_base, row, gate.targets),
            outputs[row]);
      }
    }
  }

  const std::uint32_t fixed_bits = static_cast<std::uint32_t>(
      gate.targets.size() + gate.controls.size());
  counters.eligible_amplitude_orbits =
      PowerOfTwo(config.num_qubits - fixed_bits);
  if (counters.executed_nonzero_amplitude_orbits >
      counters.eligible_amplitude_orbits) {
    throw std::logic_error(
        "executed nonzero orbit count exceeds eligible orbits");
  }
  counters.skipped_all_zero_amplitude_orbits =
      counters.eligible_amplitude_orbits -
      counters.executed_nonzero_amplitude_orbits;
  counters.candidate_output_blocks =
      static_cast<std::uint64_t>(candidate_blocks.size());
  if (counters.present_input_members_loaded !=
      counters.present_input_blocks) {
    throw std::logic_error(
        "complete block-orbit plan omitted a present input member");
  }
  if (counters.candidate_output_blocks !=
      counters.complete_block_members_considered) {
    throw std::logic_error(
        "candidate output set is not a complete block-orbit union");
  }

  ExactOrbitExecutionResult result;
  bool false_zero_injected = false;
  for (const auto& [logical_block, payload] : candidate_blocks) {
    bool classifier_says_zero = true;
    for (const Complex& amplitude : payload) {
      if (!IsExactZero(amplitude)) {
        classifier_says_zero = false;
        break;
      }
    }
    if (config.inject_false_zero_proposal && !false_zero_injected &&
        !classifier_says_zero) {
      classifier_says_zero = true;
      false_zero_injected = true;
      ++counters.injected_false_zero_proposals;
    }

    bool witness_has_nonzero = false;
    if (classifier_says_zero) {
      ++counters.structural_zero_proposals;
      // This full pass is intentionally separate from the short-circuit
      // classifier above.
      for (const Complex& amplitude : payload) {
        witness_has_nonzero =
            witness_has_nonzero || !IsExactZero(amplitude);
      }
      if (!witness_has_nonzero) {
        continue;
      }
      ++counters.false_zero_vetoes;
    } else {
      witness_has_nonzero = true;
    }

    if (!witness_has_nonzero) {
      ++counters.false_zero_violations;
      continue;
    }
    LogicalBlockPayload widened_payload(typed_block_size);
    for (std::size_t offset = 0U; offset < payload.size(); ++offset) {
      widened_payload[offset] = Widen(payload[offset]);
    }
    result.output_blocks.emplace(logical_block,
                                 std::move(widened_payload));
    result.output_support.push_back(logical_block);
  }
  counters.published_output_blocks =
      static_cast<std::uint64_t>(result.output_blocks.size());
  result.counters = counters;

  if (result.output_blocks.size() > logical_block_count) {
    throw std::logic_error(
        "orbit executor produced too many logical blocks");
  }
  return result;
}

}  // namespace

ExactOrbitExecutionResult ExecuteCompleteActiveOrbits(
    const LogicalBlockMap& committed_blocks, const Gate& gate,
    const ExactOrbitExecutorConfig& config) {
  ValidateConfiguration(config);
  gate.Validate(config.num_qubits);

  const std::uint64_t block_size = PowerOfTwo(config.block_bits);
  const std::uint64_t logical_block_count =
      PowerOfTwo(config.num_qubits - config.block_bits);
  ValidateInputBlocks(committed_blocks, logical_block_count, block_size);

  if (config.precision == Precision::kFp32) {
    return ExecuteTyped<float>(committed_blocks, gate, config, block_size,
                               logical_block_count);
  }
  return ExecuteTyped<double>(committed_blocks, gate, config, block_size,
                              logical_block_count);
}

}  // namespace sparseq::orbitscale
