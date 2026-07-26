#include "sparseq/block_sparse_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace sparseq {
namespace {

constexpr std::uint32_t kMaximumQubits = 62;
std::atomic<std::int64_t> allocation_failure_countdown{-1};
std::atomic<bool> structural_zero_misclassification_for_testing{false};

void MaybeFailBlockAllocationForTesting() {
  std::int64_t current =
      allocation_failure_countdown.load(std::memory_order_relaxed);
  while (current >= 0) {
    const std::int64_t next = current == 0 ? -1 : current - 1;
    if (allocation_failure_countdown.compare_exchange_weak(
            current, next, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      if (current == 0) {
        throw std::bad_alloc();
      }
      return;
    }
  }
}

[[nodiscard]] bool IsExactZero(const std::complex<double>& value) noexcept {
  return value.real() == 0.0 && value.imag() == 0.0;
}

template <typename Real>
[[nodiscard]] bool IsExactZero(const std::complex<Real>& value) noexcept {
  return value.real() == Real{0} && value.imag() == Real{0};
}

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error("state dimension exceeds the 64-bit index space");
  }
  return std::uint64_t{1} << exponent;
}

template <typename Real>
class BlockPool {
 public:
  using Complex = std::complex<Real>;

  explicit BlockPool(std::size_t block_size) : block_size_(block_size) {}

  BlockPool(const BlockPool&) = default;
  BlockPool& operator=(const BlockPool&) = default;
  BlockPool(BlockPool&&) noexcept = default;
  BlockPool& operator=(BlockPool&&) noexcept = default;

  [[nodiscard]] std::size_t Allocate() {
    MaybeFailBlockAllocationForTesting();
    auto block = std::make_shared<Complex[]>(block_size_);
    std::fill_n(block.get(), block_size_, Complex{});
    if (!free_slots_.empty()) {
      const std::size_t slot = free_slots_.back();
      free_slots_.pop_back();
      slots_[slot] = std::move(block);
      return slot;
    }

    const std::size_t slot = slots_.size();
    slots_.push_back(std::move(block));
    return slot;
  }

  void EnsureUnique(std::size_t slot) {
    auto& block = slots_.at(slot);
    if (block == nullptr) {
      throw std::logic_error("attempted to clone an invalid sparse block slot");
    }
    if (block.unique()) {
      return;
    }
    MaybeFailBlockAllocationForTesting();
    auto replacement = std::make_shared<Complex[]>(block_size_);
    std::copy_n(block.get(), block_size_, replacement.get());
    block = std::move(replacement);
  }

  void ReserveReleases(std::size_t count) {
    if (count > free_slots_.max_size() - free_slots_.size()) {
      throw std::length_error("sparse block free-list capacity overflow");
    }
    free_slots_.reserve(free_slots_.size() + count);
  }

  void Release(std::size_t slot) {
    if (slot >= slots_.size() || slots_[slot] == nullptr) {
      throw std::logic_error("attempted to release an invalid sparse block slot");
    }
    free_slots_.push_back(slot);
    slots_[slot].reset();
  }

  [[nodiscard]] Complex* Data(std::size_t slot) {
    return slots_.at(slot).get();
  }

  [[nodiscard]] const Complex* Data(std::size_t slot) const {
    return slots_.at(slot).get();
  }

  [[nodiscard]] std::uint64_t resident_bytes(
      std::size_t active_blocks) const noexcept {
    const auto block_bytes = static_cast<std::uint64_t>(block_size_) *
                             static_cast<std::uint64_t>(sizeof(Complex));
    return static_cast<std::uint64_t>(active_blocks) * block_bytes;
  }

 private:
  std::size_t block_size_;
  std::vector<std::shared_ptr<Complex[]>> slots_;
  std::vector<std::size_t> free_slots_;
};

template <typename Real>
[[nodiscard]] std::complex<Real> CastComplex(
    const std::complex<double>& value) noexcept {
  return {static_cast<Real>(value.real()), static_cast<Real>(value.imag())};
}

template <typename Real>
[[nodiscard]] std::complex<double> WidenComplex(
    const std::complex<Real>& value) noexcept {
  return {static_cast<double>(value.real()), static_cast<double>(value.imag())};
}

[[nodiscard]] std::uint64_t InsertTargetBits(
    std::uint64_t target_zero_index, std::uint32_t target_state,
    const std::vector<std::uint32_t>& targets) noexcept {
  std::uint64_t index = target_zero_index;
  for (std::size_t target_position = 0; target_position < targets.size();
       ++target_position) {
    if ((target_state & (std::uint32_t{1} << target_position)) != 0U) {
      index |= std::uint64_t{1} << targets[target_position];
    }
  }
  return index;
}

[[nodiscard]] bool ControlsMatch(std::uint64_t index,
                                 const std::vector<Control>& controls) noexcept {
  for (const Control& control : controls) {
    const bool bit = ((index >> control.qubit) & std::uint64_t{1}) != 0U;
    if (bit != control.value) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::uint64_t EligibleControlledOrbitCount(
    std::uint32_t num_qubits, const Gate& gate) {
  const std::size_t fixed_bits = gate.targets.size() + gate.controls.size();
  if (fixed_bits > num_qubits) {
    throw std::invalid_argument("gate fixes more qubits than the state contains");
  }
  return PowerOfTwo(num_qubits - static_cast<std::uint32_t>(fixed_bits));
}

}  // namespace

struct BlockSparseBackend::Impl {
  using FloatPool = BlockPool<float>;
  using DoublePool = BlockPool<double>;

  explicit Impl(Precision precision, std::size_t block_size)
      : pool(precision == Precision::kFp32
                 ? PoolVariant{std::in_place_type<FloatPool>, block_size}
                 : PoolVariant{std::in_place_type<DoublePool>, block_size}) {}

  using PoolVariant = std::variant<FloatPool, DoublePool>;

  PoolVariant pool;
  std::unordered_map<std::uint64_t, std::size_t> directory;
};

BlockSparseBackend::BlockSparseBackend(BackendConfig config)
    : config_(std::move(config)) {
  if (config_.precision != Precision::kFp32 &&
      config_.precision != Precision::kFp64) {
    throw std::invalid_argument(
        "block-sparse backend received an invalid precision");
  }
  stats_.backend_name = "block_sparse";
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
}

BlockSparseBackend::~BlockSparseBackend() = default;
BlockSparseBackend::BlockSparseBackend(BlockSparseBackend&& other) noexcept
    : config_(std::move(other.config_)),
      num_qubits_(std::exchange(other.num_qubits_, 0U)),
      effective_block_bits_(std::exchange(other.effective_block_bits_, 0U)),
      block_size_(std::exchange(other.block_size_, std::uint64_t{1})),
      initialized_(std::exchange(other.initialized_, false)),
      stats_(std::move(other.stats_)),
      impl_(std::move(other.impl_)) {}

BlockSparseBackend& BlockSparseBackend::operator=(
    BlockSparseBackend&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  config_ = std::move(other.config_);
  num_qubits_ = std::exchange(other.num_qubits_, 0U);
  effective_block_bits_ = std::exchange(other.effective_block_bits_, 0U);
  block_size_ = std::exchange(other.block_size_, std::uint64_t{1});
  initialized_ = std::exchange(other.initialized_, false);
  stats_ = std::move(other.stats_);
  impl_ = std::move(other.impl_);
  return *this;
}

void BlockSparseBackend::SetAllocationFailureCountdownForTesting(
    std::int64_t allocations_before_failure) {
  if (allocations_before_failure < -1) {
    throw std::invalid_argument(
        "allocation failure countdown must be -1 or nonnegative");
  }
  allocation_failure_countdown.store(allocations_before_failure,
                                     std::memory_order_relaxed);
}

void BlockSparseBackend::SetStructuralZeroMisclassificationForTesting(
    bool enabled) {
  structural_zero_misclassification_for_testing.store(
      enabled, std::memory_order_relaxed);
}

std::string_view BlockSparseBackend::name() const noexcept {
  return "block_sparse";
}

Precision BlockSparseBackend::precision() const noexcept {
  return config_.precision;
}

std::uint32_t BlockSparseBackend::num_qubits() const noexcept {
  return num_qubits_;
}

void BlockSparseBackend::Initialize(std::uint32_t num_qubits) {
  if (num_qubits > kMaximumQubits) {
    throw std::invalid_argument("block-sparse backend supports at most 62 qubits");
  }

  const std::uint32_t next_block_bits = std::min(config_.block_bits, num_qubits);
  const std::uint64_t next_block_size = PowerOfTwo(next_block_bits);
  if (next_block_size > static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("configured sparse block does not fit in size_t");
  }

  auto next_impl = std::make_unique<Impl>(
      config_.precision, static_cast<std::size_t>(next_block_size));
  BackendStats next_stats;
  next_stats.backend_name = "block_sparse";
  next_stats.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  next_stats.gate_traces.reserve(config_.gate_trace_reserve);

  std::visit(
      [&next_impl, &next_stats](auto& pool) {
        const std::size_t slot = pool.Allocate();
        pool.Data(slot)[0] = typename std::remove_reference_t<decltype(pool)>::Complex{
            1, 0};
        next_impl->directory.emplace(0, slot);
        next_stats.peak_allocated_bytes = pool.resident_bytes(1);
      },
      next_impl->pool);

  num_qubits_ = num_qubits;
  effective_block_bits_ = next_block_bits;
  block_size_ = next_block_size;
  impl_ = std::move(next_impl);
  stats_ = std::move(next_stats);
  initialized_ = true;
}

void BlockSparseBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error("Initialize must be called before ImportState");
  }
  const std::uint64_t expected_size = PowerOfTwo(num_qubits_);
  if (state.size() != expected_size) {
    throw std::invalid_argument("imported state length does not equal 2^num_qubits");
  }

  auto next_impl = std::make_unique<Impl>(
      config_.precision, static_cast<std::size_t>(block_size_));
  BackendStats next_stats;
  next_stats.backend_name = "block_sparse";
  next_stats.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  next_stats.gate_traces.reserve(config_.gate_trace_reserve);

  std::visit(
      [this, state, &next_impl, &next_stats](auto& pool) {
        using Pool = std::remove_reference_t<decltype(pool)>;
        using Complex = typename Pool::Complex;
        using Real = typename Complex::value_type;

        const std::uint64_t block_count = logical_block_count();
        for (std::uint64_t logical_block = 0; logical_block < block_count;
             ++logical_block) {
          const std::uint64_t begin = logical_block * block_size_;
          bool block_is_zero = true;
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            if (!IsExactZero(CastComplex<Real>(state[begin + offset]))) {
              block_is_zero = false;
              break;
            }
          }
          if (block_is_zero) {
            continue;
          }

          const std::size_t slot = pool.Allocate();
          Complex* const block = pool.Data(slot);
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            block[offset] = CastComplex<Real>(state[begin + offset]);
          }
          next_impl->directory.emplace(logical_block, slot);
        }
        next_stats.peak_allocated_bytes =
            pool.resident_bytes(next_impl->directory.size());
      },
      next_impl->pool);

  impl_ = std::move(next_impl);
  stats_ = std::move(next_stats);
}

void BlockSparseBackend::ApplyGate(const Gate& gate) {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error("Initialize must be called before ApplyGate");
  }
  gate.Validate(num_qubits_);
  if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("block-sparse gate counter overflow");
  }
  const std::uint64_t maximum_gate_zero_decisions = logical_block_count();
  if (stats_.structural_zero_decisions >
          std::numeric_limits<std::uint64_t>::max() -
              maximum_gate_zero_decisions ||
      stats_.structural_false_zero_events >
          std::numeric_limits<std::uint64_t>::max() -
              maximum_gate_zero_decisions) {
    throw std::overflow_error(
        "block-sparse structural-zero counter overflow");
  }
  PrepareGateTraceAppend(stats_);

  const auto start = std::chrono::steady_clock::now();
  GateTrace trace;
  trace.gate_index = stats_.gate_traces.size();
  trace.gate_name = gate.name;
  trace.support_proof = SupportProofKind::kPostGateExactReduction;
  trace.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  trace.input_active_blocks =
      static_cast<std::uint64_t>(impl_->directory.size());
  trace.candidate_orbits = PowerOfTwo(
      num_qubits_ - static_cast<std::uint32_t>(gate.targets.size()));
  const std::uint64_t eligible_controlled_orbits =
      EligibleControlledOrbitCount(num_qubits_, gate);
  trace.eligible_orbits = eligible_controlled_orbits;

  std::uint64_t high_target_mask = 0;
  std::vector<std::uint32_t> low_targets;
  low_targets.reserve(gate.targets.size());
  for (const std::uint32_t target : gate.targets) {
    if (target < effective_block_bits_) {
      low_targets.push_back(target);
    } else {
      high_target_mask |= std::uint64_t{1}
                          << (target - effective_block_bits_);
    }
  }

  // A gate whose target orbit crosses block boundaries can allocate and
  // reclaim blocks. Execute it against a shallow snapshot: directory and slot
  // metadata are copied, while payloads are cloned lazily at first write. The
  // original Impl remains an immutable rollback point until the noexcept
  // pointer commit below. Purely block-internal gates cannot allocate payloads;
  // they retain the in-place fast path after every fallible auxiliary
  // allocation has completed.
  std::unique_ptr<Impl> transaction;
  Impl* working_impl = impl_.get();
  const bool transactional = high_target_mask != 0U;
  if (transactional) {
    transaction = std::make_unique<Impl>(*impl_);
    working_impl = transaction.get();
  }

  std::unordered_set<std::uint64_t> block_orbit_bases;
  block_orbit_bases.reserve(working_impl->directory.size());
  for (const auto& [logical_block, slot] : working_impl->directory) {
    static_cast<void>(slot);
    block_orbit_bases.insert(logical_block & ~high_target_mask);
  }
  std::unordered_set<std::uint64_t> touched_blocks;
  touched_blocks.reserve(working_impl->directory.size());
  // For cross-block gates this generation-bound witness records every actual
  // nonzero output observed before allocation/publication. It makes an absent
  // candidate plus a nonzero output an explicit backend invariant violation,
  // rather than something inferred later from ExportState().
  std::unordered_set<std::uint64_t> output_nonzero_witnesses;
  output_nonzero_witnesses.reserve(working_impl->directory.size());
  const bool inject_structural_false_zero =
      structural_zero_misclassification_for_testing.exchange(
          false, std::memory_order_relaxed);
  bool structural_fault_injected = false;

  if (!transactional) {
    // Pre-populating this set ensures that no node allocation can occur after
    // the first in-place amplitude write. Reserve the pool free-list for the
    // worst-case exact-underflow reclamation for the same reason.
    for (const auto& [logical_block, slot] : working_impl->directory) {
      static_cast<void>(slot);
      touched_blocks.insert(logical_block);
    }
    std::visit(
        [working_impl](auto& pool) {
          pool.ReserveReleases(working_impl->directory.size());
        },
        working_impl->pool);
  }

  std::uint64_t processed_nonzero_orbits = 0;
  std::uint64_t next_peak_allocated_bytes = stats_.peak_allocated_bytes;
  std::visit(
      [this, working_impl, transactional, &gate, &block_orbit_bases,
       &low_targets, &processed_nonzero_orbits, &trace, &touched_blocks,
       &output_nonzero_witnesses, inject_structural_false_zero,
       &structural_fault_injected, &next_peak_allocated_bytes](auto& pool) {
        using Pool = std::remove_reference_t<decltype(pool)>;
        using Complex = typename Pool::Complex;
        using Real = typename Complex::value_type;

        const std::uint32_t target_states =
            std::uint32_t{1} << gate.targets.size();
        std::array<Complex, 4> inputs{};
        std::array<Complex, 4> outputs{};
        std::array<Complex, 16> matrix{};
        for (std::size_t index = 0; index < gate.matrix.size(); ++index) {
          matrix[index] = CastComplex<Real>(gate.matrix[index]);
        }

        std::uint64_t low_target_mask = 0;
        for (const std::uint32_t target : low_targets) {
          low_target_mask |= std::uint64_t{1} << target;
        }

        const auto read_amplitude =
            [this, working_impl, &pool](std::uint64_t index) {
          const std::uint64_t logical_block = index / block_size_;
          const auto found = working_impl->directory.find(logical_block);
          if (found == working_impl->directory.end()) {
            return Complex{};
          }
          return pool.Data(found->second)[index % block_size_];
        };

        const auto write_amplitude =
            [this, working_impl, transactional, &pool, &touched_blocks,
             &output_nonzero_witnesses,
             &next_peak_allocated_bytes](std::uint64_t index, Complex value) {
          const std::uint64_t logical_block = index / block_size_;
          const std::uint64_t offset = index % block_size_;
          if (transactional) {
            // In the transactional path this insertion may allocate safely.
            // It ensures a completely zero candidate that never acquires a
            // physical slot is still audited exactly once at publication.
            touched_blocks.insert(logical_block);
            if (!IsExactZero(value)) {
              output_nonzero_witnesses.insert(logical_block);
            }
          }
          auto found = working_impl->directory.find(logical_block);
          if (found == working_impl->directory.end()) {
            if (IsExactZero(value)) {
              return;
            }
            if (!transactional) {
              throw std::logic_error(
                  "internal gate attempted cross-block materialization");
            }
            touched_blocks.insert(logical_block);
            const std::size_t slot = pool.Allocate();
            const auto [inserted, ok] =
                working_impl->directory.emplace(logical_block, slot);
            if (!ok) {
              throw std::logic_error("duplicate sparse logical block allocation");
            }
            found = inserted;
            next_peak_allocated_bytes = std::max(
                next_peak_allocated_bytes,
                pool.resident_bytes(working_impl->directory.size()));
          } else {
            if (transactional) {
              touched_blocks.insert(logical_block);
              pool.EnsureUnique(found->second);
            }
          }
          pool.Data(found->second)[offset] = value;
        };

        for (const std::uint64_t block_orbit_base : block_orbit_bases) {
          const std::uint64_t representative =
              block_orbit_base * block_size_;
          if (!ControlsMatch(representative, gate.controls)) {
            // High controls are decided here. Low controls are checked below.
            bool has_low_control = false;
            for (const Control& control : gate.controls) {
              if (control.qubit < effective_block_bits_) {
                has_low_control = true;
                break;
              }
            }
            if (!has_low_control) {
              continue;
            }
          }

          for (std::uint64_t local_base = 0; local_base < block_size_;
               ++local_base) {
            if ((local_base & low_target_mask) != 0U) {
              continue;
            }
            const std::uint64_t orbit_base = representative | local_base;
            if (!ControlsMatch(orbit_base, gate.controls)) {
              continue;
            }

            bool orbit_is_zero = true;
            for (std::uint32_t column = 0; column < target_states; ++column) {
              const std::uint64_t index =
                  InsertTargetBits(orbit_base, column, gate.targets);
              inputs[column] = read_amplitude(index);
              if (!IsExactZero(inputs[column])) {
                orbit_is_zero = false;
              }
            }
            if (orbit_is_zero) {
              continue;
            }
            ++processed_nonzero_orbits;

            for (std::uint32_t row = 0; row < target_states; ++row) {
              Complex sum{};
              for (std::uint32_t column = 0; column < target_states; ++column) {
                sum += matrix[static_cast<std::size_t>(row) * target_states +
                              column] *
                       inputs[column];
              }
              outputs[row] = sum;
            }
            for (std::uint32_t row = 0; row < target_states; ++row) {
              write_amplitude(
                  InsertTargetBits(orbit_base, row, gate.targets), outputs[row]);
            }
          }
        }

        for (const std::uint64_t logical_block : touched_blocks) {
          const auto iterator = working_impl->directory.find(logical_block);
          if (iterator == working_impl->directory.end()) {
            ++trace.structural_zero_decisions;
            if (output_nonzero_witnesses.contains(logical_block)) {
              ++trace.structural_false_zero_events;
              throw std::logic_error(
                  "sparse publication omitted a block with an exact nonzero "
                  "output witness");
            }
            continue;
          }
          Complex* const block = pool.Data(iterator->second);
          bool classifier_says_zero = true;
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            if (!IsExactZero(block[offset])) {
              classifier_says_zero = false;
              break;
            }
          }
          if (inject_structural_false_zero &&
              !structural_fault_injected && !classifier_says_zero) {
            classifier_says_zero = true;
            structural_fault_injected = true;
          }
          if (!classifier_says_zero) {
            continue;
          }
          ++trace.structural_zero_decisions;

          // This second, complete payload scan is deliberately independent of
          // the short-circuit classifier above. A proposed zero decision that
          // has any exact nonzero witness is counted and vetoed before the
          // physical slot can be released.
          bool witness_is_nonzero = false;
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            witness_is_nonzero =
                witness_is_nonzero || !IsExactZero(block[offset]);
          }
          if (witness_is_nonzero) {
            ++trace.structural_false_zero_events;
            continue;
          }
          pool.Release(iterator->second);
          working_impl->directory.erase(iterator);
        }

        trace.candidate_blocks =
            static_cast<std::uint64_t>(touched_blocks.size());
        trace.allocated_bytes =
            pool.resident_bytes(working_impl->directory.size());
        next_peak_allocated_bytes =
            std::max(next_peak_allocated_bytes, trace.allocated_bytes);
      },
      working_impl->pool);

  const auto end = std::chrono::steady_clock::now();

  if (processed_nonzero_orbits > eligible_controlled_orbits) {
    throw std::logic_error("processed sparse orbit count exceeds candidates");
  }
  trace.skipped_zero_orbits =
      eligible_controlled_orbits - processed_nonzero_orbits;
  trace.active_blocks =
      static_cast<std::uint64_t>(working_impl->directory.size());
  if (config_.trace_nonzero_amplitudes) {
    std::visit(
        [this, working_impl, &trace](const auto& pool) {
          for (const auto& [logical_block, slot] : working_impl->directory) {
            static_cast<void>(logical_block);
            const auto* const block = pool.Data(slot);
            for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
              if (!IsExactZero(block[offset])) {
                ++trace.nonzero_amplitudes;
              }
            }
          }
        },
        working_impl->pool);
  }

  trace.elapsed_ns =
      std::chrono::duration<double, std::nano>(end - start).count();

  // All operations after this point are non-throwing: the trace vector has
  // spare capacity, GateTrace has a noexcept move, and unique_ptr commit is a
  // pointer exchange. Failed transactions therefore leave state and semantic
  // statistics exactly as they were before this call.
  static_assert(std::is_nothrow_move_constructible_v<GateTrace>);
  if (transactional) {
    impl_ = std::move(transaction);
  }
  stats_.peak_allocated_bytes = next_peak_allocated_bytes;
  stats_.structural_zero_decisions += trace.structural_zero_decisions;
  stats_.structural_false_zero_events +=
      trace.structural_false_zero_events;
  ++stats_.gates_applied;
  stats_.total_elapsed_ns += trace.elapsed_ns;
  stats_.gate_traces.push_back(std::move(trace));
}

std::complex<double> BlockSparseBackend::Amplitude(
    std::uint64_t index) const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error("Initialize must be called before Amplitude");
  }
  if (index >= PowerOfTwo(num_qubits_)) {
    throw std::out_of_range("amplitude index is outside the state vector");
  }
  const std::uint64_t logical_block = index / block_size_;
  const auto found = impl_->directory.find(logical_block);
  if (found == impl_->directory.end()) {
    return {};
  }
  return std::visit(
      [this, index, slot = found->second](const auto& pool) {
        return WidenComplex(pool.Data(slot)[index % block_size_]);
      },
      impl_->pool);
}

std::vector<std::complex<double>> BlockSparseBackend::ExportState() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error("Initialize must be called before ExportState");
  }
  const std::uint64_t state_size = PowerOfTwo(num_qubits_);
  if (state_size > config_.max_export_amplitudes) {
    throw std::length_error("state export exceeds max_export_amplitudes");
  }
  if (state_size >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("state export length does not fit in size_t");
  }

  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size));
  std::visit(
      [this, &state](const auto& pool) {
        for (const auto& [logical_block, slot] : impl_->directory) {
          const auto* const block = pool.Data(slot);
          const std::uint64_t begin = logical_block * block_size_;
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            state[begin + offset] = WidenComplex(block[offset]);
          }
        }
      },
      impl_->pool);
  return state;
}

std::vector<std::uint64_t> BlockSparseBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error("Initialize must be called before Sample");
  }
  if (count == 0U) {
    return {};
  }

  std::vector<std::pair<std::uint64_t, double>> weighted_indices;
  weighted_indices.reserve(impl_->directory.size());
  double maximum_component = 0.0;

  std::visit(
      [this, &maximum_component](const auto& pool) {
        for (const auto& [logical_block, slot] : impl_->directory) {
          static_cast<void>(logical_block);
          const auto* const block = pool.Data(slot);
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            if (IsExactZero(block[offset])) {
              continue;
            }
            const double real = static_cast<double>(block[offset].real());
            const double imaginary =
                static_cast<double>(block[offset].imag());
            if (!std::isfinite(real) || !std::isfinite(imaginary)) {
              throw std::domain_error(
                  "cannot sample a state containing NaN or infinity");
            }
            maximum_component =
                std::max({maximum_component, std::abs(real),
                          std::abs(imaginary)});
          }
        }
      },
      impl_->pool);

  if (maximum_component == 0.0) {
    throw std::domain_error("cannot sample a state with invalid total norm");
  }

  std::visit(
      [this, maximum_component, &weighted_indices](const auto& pool) {
        for (const auto& [logical_block, slot] : impl_->directory) {
          const auto* const block = pool.Data(slot);
          for (std::uint64_t offset = 0; offset < block_size_; ++offset) {
            if (IsExactZero(block[offset])) {
              continue;
            }
            const double scaled_real =
                static_cast<double>(block[offset].real()) / maximum_component;
            const double scaled_imaginary =
                static_cast<double>(block[offset].imag()) / maximum_component;
            const double scaled_weight = scaled_real * scaled_real +
                                         scaled_imaginary * scaled_imaginary;
            weighted_indices.emplace_back(logical_block * block_size_ + offset,
                                          scaled_weight);
          }
        }
      },
      impl_->pool);

  std::sort(weighted_indices.begin(), weighted_indices.end(),
            [](const auto& left, const auto& right) {
              return left.first < right.first;
            });
  std::vector<double> cumulative_weights;
  cumulative_weights.reserve(weighted_indices.size());
  double total_weight = 0.0;
  double compensation = 0.0;
  for (const auto& [index, scaled_weight] : weighted_indices) {
    static_cast<void>(index);
    const double corrected = scaled_weight - compensation;
    const double next_total = total_weight + corrected;
    compensation = (next_total - total_weight) - corrected;
    total_weight = next_total;
    cumulative_weights.push_back(total_weight);
  }
  if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
    throw std::domain_error("cannot sample a state with invalid total norm");
  }

  std::mt19937_64 generator(seed);
  std::vector<std::uint64_t> samples;
  samples.reserve(count);
  for (std::size_t sample = 0; sample < count; ++sample) {
    const double draw =
        std::generate_canonical<double, 64>(generator) * total_weight;
    const auto found = std::upper_bound(cumulative_weights.begin(),
                                        cumulative_weights.end(), draw);
    const std::size_t position =
        found == cumulative_weights.end()
            ? cumulative_weights.size() - 1
            : static_cast<std::size_t>(found - cumulative_weights.begin());
    samples.push_back(weighted_indices[position].first);
  }
  return samples;
}

const BackendStats& BlockSparseBackend::stats() const noexcept {
  return stats_;
}

std::uint64_t BlockSparseBackend::active_block_count() const noexcept {
  return impl_ == nullptr ? 0
                          : static_cast<std::uint64_t>(impl_->directory.size());
}

std::uint64_t BlockSparseBackend::logical_block_count() const noexcept {
  if (!initialized_ || impl_ == nullptr) {
    return 0;
  }
  return std::uint64_t{1} << (num_qubits_ - effective_block_bits_);
}

std::uint64_t BlockSparseBackend::block_size() const noexcept {
  return block_size_;
}

}  // namespace sparseq
