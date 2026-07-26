#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sparseq/backend.hpp"

namespace sparseq {

struct CuStateVecLibraryVersion {
  std::int32_t major{};
  std::int32_t minor{};
  std::int32_t patch{};

  [[nodiscard]] std::string ToString() const;
};

// Dense single-GPU reference backend implemented with NVIDIA cuStateVec.
// CUDA and cuStateVec implementation types remain behind the pimpl boundary,
// so clients of the common Backend interface do not inherit vendor headers.
class CuStateVecBackend final : public Backend {
 public:
  explicit CuStateVecBackend(BackendConfig config = {});
  ~CuStateVecBackend() override;

  CuStateVecBackend(const CuStateVecBackend&) = delete;
  CuStateVecBackend& operator=(const CuStateVecBackend&) = delete;
  CuStateVecBackend(CuStateVecBackend&&) noexcept;
  CuStateVecBackend& operator=(CuStateVecBackend&&) noexcept;

  [[nodiscard]] static CuStateVecLibraryVersion LibraryVersion();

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

  // Exposes only the reusable extra-workspace capacity, not an implementation
  // pointer. It is used to verify that steady-state gates do not allocate and
  // is also useful for baseline memory accounting.
  [[nodiscard]] std::size_t extra_workspace_bytes() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
