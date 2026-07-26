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

class CudaBackend;

// Calibrated one-way dispatcher for the compact-sparse and dense custom CUDA
// backends. When AutoCalibrationModel carries domain metadata, this backend
// enforces its precision, state shape, backend pair, gate family, and exact
// target. Domain-free models remain permissive solely for policy-mechanics
// tests; production calibration artifacts should always carry a domain.
//
// The current CudaBackend interface does not expose a device-to-
// device representation conversion. Consequently, the single sparse-to-dense
// transition is deliberately host staged through ExportState/ImportState. The
// measured wall time is included in BackendStats::total_elapsed_ns, and the
// accessors below expose the staging and transfer costs so callers do not
// mistake the transition for a zero-cost policy decision. This also means the
// state must fit BackendConfig::max_export_amplitudes. If it does not, fallback
// is permanently disabled for that run and execution continues in the valid
// sparse representation without throwing after a gate has committed.
class CudaAutoBackend final : public Backend {
 public:
  CudaAutoBackend(BackendConfig config, AutoCalibrationModel calibration);
  ~CudaAutoBackend() override;

  CudaAutoBackend(const CudaAutoBackend&) = delete;
  CudaAutoBackend& operator=(const CudaAutoBackend&) = delete;
  CudaAutoBackend(CudaAutoBackend&&) noexcept;
  CudaAutoBackend& operator=(CudaAutoBackend&&) noexcept;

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
  [[nodiscard]] double conversion_elapsed_ns() const noexcept;

  // Peak bytes occupied by the full complex<double> materialization required
  // by the public backend contract. Internal precision-specific host scratch is
  // additionally accounted for in BackendStats::peak_allocated_bytes.
  [[nodiscard]] std::uint64_t conversion_host_staging_bytes() const noexcept;

  // Device/host payload and compact-index bytes copied by ExportState plus the
  // dense payload bytes copied by ImportState. This is a logical byte count;
  // Jetson unified memory may realize the copies differently at runtime.
  [[nodiscard]] std::uint64_t conversion_transfer_bytes() const noexcept;

 private:
  [[nodiscard]] Backend& active_backend();
  [[nodiscard]] const Backend& active_backend() const;
  void ValidateCalibration() const;
  void ValidateDomainForInitialization(std::uint32_t num_qubits) const;
  [[nodiscard]] bool GateMatchesCalibrationDomain(
      const Gate& gate, bool finite_state_certificate) const;
  [[nodiscard]] CalibrationPoint Predict(double active_block_ratio) const;
  void RecordLatestGate(const BackendStats& child_stats);
  void ConvertToDense();
  void ResetRunStats();

  BackendConfig config_;
  AutoCalibrationModel calibration_;
  std::uint32_t num_qubits_{0U};
  std::uint32_t consecutive_dense_wins_{0U};
  bool initialized_{false};
  BackendStats stats_;
  std::unique_ptr<CudaBackend> sparse_;
  std::unique_ptr<CudaBackend> dense_;
  bool conversion_disabled_due_to_export_cap_{false};
  bool conversion_disabled_due_to_failure_{false};
  std::uint64_t conversion_disable_events_{0U};
  double conversion_elapsed_ns_{0.0};
  std::uint64_t conversion_host_staging_bytes_{0U};
  std::uint64_t conversion_transfer_bytes_{0U};
};

}  // namespace sparseq
