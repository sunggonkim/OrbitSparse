#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "sparseq/auto_backend.hpp"

namespace sparseq {

// Exact, calibrated, one-way dispatcher from the compact CUDA representation
// to NVIDIA cuStateVec.  Unlike the policy-mechanics AutoBackend variants, this
// production backend requires a complete calibration domain and validates the
// gate semantic identity, backend pair, execution policy, and platform/build
// provenance before allocating state.
//
// The current backend contract exposes no device-to-device representation
// transfer, so conversion is deliberately host staged.  The source sparse
// representation remains live until cuStateVec has imported the complete
// state.  A failed conversion therefore cannot roll back an already committed
// trigger gate; it permanently disables further attempts and continues from
// the exact sparse state.
class CudaCuStateVecAutoBackend final : public Backend {
 public:
  CudaCuStateVecAutoBackend(BackendConfig config,
                            AutoCalibrationModel calibration);
  ~CudaCuStateVecAutoBackend() override;

  CudaCuStateVecAutoBackend(const CudaCuStateVecAutoBackend&) = delete;
  CudaCuStateVecAutoBackend& operator=(
      const CudaCuStateVecAutoBackend&) = delete;
  CudaCuStateVecAutoBackend(CudaCuStateVecAutoBackend&&) noexcept;
  CudaCuStateVecAutoBackend& operator=(
      CudaCuStateVecAutoBackend&&) noexcept;

  // Deterministic strong-exception-boundary test hook.  The next conversion
  // fails after the candidate cuStateVec backend has imported the state but
  // before representation publication.  It is process-global and must only be
  // changed while tests have exclusive access to this backend type.
  static void SetPostImportConversionFailureForTesting(bool enabled) noexcept;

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

  [[nodiscard]] bool using_dense_backend() const noexcept;
  [[nodiscard]] bool conversion_disabled_due_to_export_cap() const noexcept;
  [[nodiscard]] bool conversion_disabled_due_to_failure() const noexcept;
  [[nodiscard]] std::string_view conversion_disabled_reason() const noexcept;
  [[nodiscard]] std::uint64_t conversion_disable_events() const noexcept;
  [[nodiscard]] std::uint64_t conversion_attempts() const noexcept;
  [[nodiscard]] std::uint64_t conversion_failures() const noexcept;
  [[nodiscard]] double conversion_elapsed_ns() const noexcept;
  [[nodiscard]] std::uint64_t conversion_host_staging_bytes() const noexcept;
  [[nodiscard]] std::uint64_t conversion_transfer_bytes() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
