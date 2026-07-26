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

// A CUDA state-vector backend.  In sparse mode, amplitudes are stored in
// compact fixed-size blocks and all-zero block orbits are omitted exactly.
// The implementation intentionally exposes no CUDA types in this header so
// non-CUDA translation units can consume the common Backend interface.
class CudaBackend final : public Backend {
 public:
  CudaBackend(BackendConfig config, bool sparse_mode);
  ~CudaBackend() override;

  CudaBackend(const CudaBackend&) = delete;
  CudaBackend& operator=(const CudaBackend&) = delete;
  CudaBackend(CudaBackend&&) noexcept;
  CudaBackend& operator=(CudaBackend&&) noexcept;

  // Test-only deterministic fault injection. A value of zero fails the next
  // non-empty device allocation, a positive value fails after that many
  // successful allocations, and -1 disables injection. The setting is
  // process-global and should only be changed while CUDA backends are idle.
  static void SetAllocationFailureCountdownForTesting(
      std::int64_t allocations_before_failure);

  // Test-only post-publication fault injection. When enabled, the next gate
  // fails after its state semantics have been published but before telemetry
  // is committed. The backend must then reject observation and retry until a
  // successful Initialize or ImportState explicitly establishes a new state.
  static void SetPostPublicationFailureForTesting(bool enabled);

  // Test-only classifier fault injection. The next exact compaction
  // classifier is forced to propose zero for one active candidate. The
  // independent candidate-payload witness must count the event and publish
  // the candidate instead of losing it.
  static void SetStructuralZeroMisclassificationForTesting(bool enabled);

  // Test-only physical-layout observation. The returned logical block IDs are
  // in physical payload-slot order; a pending metadata program is intentionally
  // not interpreted. Dense backends reject this operation.
  [[nodiscard]] std::vector<std::uint64_t>
  ExportPhysicalLogicalIdsForTesting() const;
  [[nodiscard]] std::uint64_t DenseDirectoryBytesForTesting() const;
  // Exact runtime precondition used by sequence-aware calibration selection.
  // A false result is conservative: the state may still be finite, but the
  // backend would have to scan the resident payload before using a
  // nonfinite-sensitive support proof.
  [[nodiscard]] bool has_finite_state_certificate() const noexcept;
  // Calibration-only hook: discard the cached certificate without changing
  // payload bytes. The next nonfinite-sensitive gate then measures its
  // mandatory resident-payload scan inside ApplyGate. Production execution
  // must never call this method.
  void ClearFiniteStateCertificateForCalibration();

  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] Precision precision() const noexcept override;
  [[nodiscard]] std::uint32_t num_qubits() const noexcept override;

  void Initialize(std::uint32_t num_qubits) override;
  void ImportState(std::span<const std::complex<double>> state) override;
  void ApplyGate(const Gate& gate) override;
  void Finalize() override;

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const override;
  [[nodiscard]] std::vector<std::complex<double>> ExportState() const override;
  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const override;
  [[nodiscard]] const BackendStats& stats() const noexcept override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
