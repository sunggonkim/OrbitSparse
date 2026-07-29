#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sparseq/auto_backend.hpp"

namespace sparseq {

// The representation conversion is a separate calibrated operation.  Binding
// it to a complete AutoCalibrationDomain prevents a latency measured on a
// different state geometry, build, device, or sparse execution policy from
// being combined with otherwise valid per-gate curves.
struct HostStagedConversionCalibration {
  double elapsed_ns{};
  std::string artifact_digest;
  AutoCalibrationDomain domain;
};

// Cost curves use a deterministic coarse bucket based on locality and algebra
// shape; the bucket is not a proof of exact cost equivalence. Exact semantic
// digests remain a separate finite-horizon correctness binding: sharing a
// coarse cost class never relaxes schedule validation or authorizes mutation.
[[nodiscard]] std::string PortfolioCostClassKey(
    const Gate& gate, std::uint32_t effective_block_bits);
[[nodiscard]] std::string PortfolioCostClassKey(
    const AutoCalibrationDomain& domain);

struct CudaCuStateVecPortfolioCalibration {
  std::map<std::string, AutoCalibrationModel, std::less<>> curves;
  HostStagedConversionCalibration conversion;
  std::vector<std::string> planned_gate_semantic_digests;
  std::vector<std::string> planned_gate_cost_class_keys;
};

enum class PortfolioBackendChoice : std::uint8_t {
  kSparse,
  kVendorDense,
};

enum class PortfolioDecisionReason : std::uint8_t {
  kDenseResident,
  kSignatureOutOfDomain,
  kScheduleOutOfDomain,
  kDensityOutOfDomain,
  kSparsePredictedWinner,
  kBuildingDenseWinStreak,
  kHorizonOutOfDomain,
  kConversionNotAmortized,
  kConversionDisabled,
  kConverted,
  kConversionFailed,
};

[[nodiscard]] const char* ToString(PortfolioBackendChoice choice) noexcept;
[[nodiscard]] const char* ToString(PortfolioDecisionReason reason) noexcept;

// Counterfactual values are model predictions, not measured execution time.
// "fixed vendor" includes the calibrated host-staged conversion cost when it
// refers to a remaining sparse-to-vendor horizon.  The offline oracle is the
// better of exactly two reproducible policies at that decision boundary:
// remain sparse for the suffix, or convert once and remain vendor dense.
// Because future support is not observable without executing the future, all
// suffix curves are evaluated at the exact post-current active-block ratio
// recorded below.  This explicit persistence assumption is an input to regret
// analysis, never a structural-zero or correctness authority.
struct PortfolioDecisionTelemetry {
  std::size_t gate_index{};
  std::string gate_semantic_digest;
  std::string cost_class_key;
  PortfolioBackendChoice online_choice{PortfolioBackendChoice::kSparse};
  PortfolioDecisionReason reason{
      PortfolioDecisionReason::kSignatureOutOfDomain};

  bool curve_matched{};
  bool schedule_matched{};
  bool active_block_ratio_valid{};
  bool density_in_domain{};
  bool predicted_dense_win{};
  bool horizon_in_domain{};
  bool offline_oracle_prefers_vendor{};
  bool conversion_triggered{};

  double active_block_ratio{};
  double predicted_sparse_gate_ns{};
  double predicted_vendor_gate_ns{};
  double predicted_offline_oracle_gate_ns{};
  std::uint32_t consecutive_dense_wins{};

  std::uint64_t remaining_gates{};
  std::uint64_t horizon_covered_gates{};
  double predicted_remaining_fixed_sparse_ns{};
  double predicted_remaining_fixed_vendor_ns{};
  double predicted_remaining_offline_oracle_ns{};
  double predicted_online_counterfactual_ns{};
  double predicted_regret_input_ns{};
  double calibrated_conversion_ns{};
  double selector_elapsed_ns{};
};

struct PortfolioSelectorTelemetry {
  std::uint64_t sparse_decision_gates{};
  std::uint64_t matched_signature_gates{};
  std::uint64_t signature_ood_gates{};
  std::uint64_t schedule_ood_gates{};
  std::uint64_t density_ood_gates{};
  std::uint64_t horizon_ood_evaluations{};
  std::uint64_t predicted_dense_win_gates{};
  std::uint64_t break_even_evaluations{};
  std::uint64_t amortized_conversion_decisions{};
  std::uint64_t nonamortized_conversion_decisions{};

  double predicted_fixed_sparse_prefix_ns{};
  double predicted_fixed_vendor_prefix_ns{};
  double predicted_offline_oracle_prefix_ns{};
  double predicted_online_prefix_ns{};
  double selector_elapsed_ns{};
  std::vector<PortfolioDecisionTelemetry> decisions;

  [[nodiscard]] double decision_domain_coverage() const noexcept;
};

// Production exact controller for a heterogeneous calibrated gate portfolio.
//
// Every sparse gate commits before the selector observes its exact active
// block count.  Therefore neither a curve, an OOD outcome, nor a conversion
// decision can suppress an orbit or influence structural-zero authority.  A
// successful transition is one-way and host staged because the public backend
// contract currently exposes no sparse device-to-device import primitive.
class CudaCuStateVecPortfolioBackend final : public Backend {
 public:
  CudaCuStateVecPortfolioBackend(
      BackendConfig config,
      CudaCuStateVecPortfolioCalibration calibration);
  ~CudaCuStateVecPortfolioBackend() override;

  CudaCuStateVecPortfolioBackend(
      const CudaCuStateVecPortfolioBackend&) = delete;
  CudaCuStateVecPortfolioBackend& operator=(
      const CudaCuStateVecPortfolioBackend&) = delete;
  CudaCuStateVecPortfolioBackend(
      CudaCuStateVecPortfolioBackend&&) noexcept;
  CudaCuStateVecPortfolioBackend& operator=(
      CudaCuStateVecPortfolioBackend&&) noexcept;

  // Deterministic strong-publication-boundary test hook.  The candidate
  // cuStateVec state is fully imported before the injected failure; the exact
  // sparse source remains authoritative and future conversion is disabled.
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
  [[nodiscard]] const PortfolioSelectorTelemetry& selector_telemetry()
      const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
