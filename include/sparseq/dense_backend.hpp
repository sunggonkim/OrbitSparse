#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "sparseq/backend.hpp"

namespace sparseq {

// Deterministic host reference backend used as the correctness oracle for
// accelerated backends. Target zero is the least-significant matrix index bit.
class DenseBackend final : public Backend {
 public:
  explicit DenseBackend(BackendConfig config = {});

  DenseBackend(const DenseBackend&) = delete;
  DenseBackend& operator=(const DenseBackend&) = delete;
  DenseBackend(DenseBackend&& other) noexcept;
  DenseBackend& operator=(DenseBackend&& other) noexcept;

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

 private:
  using State32 = std::vector<std::complex<float>>;
  using State64 = std::vector<std::complex<double>>;
  using State = std::variant<State32, State64>;

  void RequireInitialized() const;
  void ResetStats();
  [[nodiscard]] std::uint64_t StateSize() const noexcept;
  [[nodiscard]] std::uint64_t AllocatedBytes() const noexcept;

  BackendConfig config_;
  State state_;
  std::uint32_t num_qubits_{0};
  bool initialized_{false};
  BackendStats stats_;
};

}  // namespace sparseq
