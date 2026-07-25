#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "sparseq/types.hpp"

namespace sparseq {

class Backend {
 public:
  virtual ~Backend() = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual Precision precision() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t num_qubits() const noexcept = 0;

  virtual void Initialize(std::uint32_t num_qubits) = 0;
  virtual void ImportState(std::span<const std::complex<double>> state) = 0;
  virtual void ApplyGate(const Gate& gate) = 0;
  // Complete backend-deferred logical work without requiring a host state
  // export. Eager backends have nothing to do.
  virtual void Finalize() {}

  [[nodiscard]] virtual std::complex<double> Amplitude(
      std::uint64_t index) const = 0;
  [[nodiscard]] virtual std::vector<std::complex<double>> ExportState() const = 0;
  [[nodiscard]] virtual std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const = 0;
  [[nodiscard]] virtual const BackendStats& stats() const noexcept = 0;
};

}  // namespace sparseq
