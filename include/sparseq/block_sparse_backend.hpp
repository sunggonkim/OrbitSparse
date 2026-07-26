#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "sparseq/backend.hpp"

namespace sparseq {

// Exact block-sparse CPU backend used as the correctness-first implementation
// and as the host-side prototype for the CUDA block-orbit executor.
class BlockSparseBackend final : public Backend {
 public:
  explicit BlockSparseBackend(BackendConfig config = {});
  ~BlockSparseBackend() override;

  BlockSparseBackend(const BlockSparseBackend&) = delete;
  BlockSparseBackend& operator=(const BlockSparseBackend&) = delete;
  BlockSparseBackend(BlockSparseBackend&&) noexcept;
  BlockSparseBackend& operator=(BlockSparseBackend&&) noexcept;

  // Test-only deterministic fault injection. A value of zero fails the next
  // sparse block payload allocation, a positive value fails after that many
  // successful payload allocations, and -1 disables injection. The setting
  // is process-global and should only be changed while CPU sparse backends are
  // idle.
  static void SetAllocationFailureCountdownForTesting(
      std::int64_t allocations_before_failure);

  // Test-only classifier fault injection. The next exact block classifier is
  // forced to propose zero for one active block. The independent payload
  // witness must count the false-zero event and preserve that block.
  static void SetStructuralZeroMisclassificationForTesting(bool enabled);

  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] Precision precision() const noexcept override;
  [[nodiscard]] std::uint32_t num_qubits() const noexcept override;

  void Initialize(std::uint32_t num_qubits) override;
  void ImportState(std::span<const std::complex<double>> state) override;
  void ApplyGate(const Gate& gate) override;

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const override;
  [[nodiscard]] std::vector<std::complex<double>> ExportState() const override;
  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const override;
  [[nodiscard]] const BackendStats& stats() const noexcept override;

  [[nodiscard]] std::uint64_t active_block_count() const noexcept;
  [[nodiscard]] std::uint64_t logical_block_count() const noexcept;
  [[nodiscard]] std::uint64_t block_size() const noexcept;

 private:
  struct Impl;

  BackendConfig config_;
  std::uint32_t num_qubits_{0};
  std::uint32_t effective_block_bits_{0};
  std::uint64_t block_size_{1};
  bool initialized_{false};
  BackendStats stats_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
