#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sparseq/backend.hpp"

namespace sparseq {

class BlockSparseBackend;
class DenseBackend;

struct CalibrationPoint {
  double active_block_ratio{};
  double sparse_gate_ns{};
  double dense_gate_ns{};
};

// Identity of the microbenchmark population that produced a density curve.
// Production curves bind the complete gate semantics rather than trusting a
// human-readable gate label: target/control order and matrix values can all
// materially change sparse orbit construction and dense kernel cost.
struct AutoCalibrationDomain {
  Precision precision{Precision::kFp64};
  std::uint32_t num_qubits{};
  std::uint32_t block_bits{};
  std::string gate_name;
  std::uint32_t target{};
  std::string sparse_backend;
  std::string dense_backend;
  std::uint32_t gate_arity{};
  std::string target_signature;
  std::uint32_t control_count{};
  std::string control_signature;
  std::string algebra_class;
  std::string gate_semantic_digest;

  // Optional provenance constraints. Runtime-produced calibration artifacts
  // should populate all of them. Null, empty-string, and zero values are
  // intentionally unconstrained so small hand-authored policy tests remain
  // portable and backward compatible.
  std::optional<std::string> device_name{std::nullopt};
  std::optional<std::string> hostname{std::nullopt};
  std::optional<std::string> compute_capability{std::nullopt};
  std::optional<std::string> compiled_cuda_architectures{std::nullopt};
  std::optional<std::uint32_t> cuda_runtime_version{std::nullopt};
  std::optional<std::uint32_t> cuda_driver_version{std::nullopt};
  std::optional<std::string> power_profile{std::nullopt};
  std::optional<std::string> timing_scope{std::nullopt};
  std::optional<std::string> git_sha{std::nullopt};
  std::optional<std::string> version{std::nullopt};
  std::optional<std::string> compiler{std::nullopt};
  std::optional<std::string> build_type{std::nullopt};
  std::optional<std::string> build_flags{std::nullopt};
  // A runtime-produced calibration sets this when every measured gate trace
  // was backed by capacity reserved before the timed loop. Runtime execution
  // must preserve that allocation discipline, though its circuit length need
  // not equal the benchmark's iteration count.
  std::optional<bool> gate_trace_preallocated{std::nullopt};
  // A support-aware latency curve is valid only for the same certified
  // structural fast-path policy that produced it.
  std::optional<bool> certified_support_fast_path{std::nullopt};
  std::optional<bool> internal_all_active_direct_commit{std::nullopt};
  std::optional<bool> external_all_active_direct_commit{std::nullopt};
  std::optional<bool> external_diagonal_support_fast_path{std::nullopt};
  // "known_finite_certificate" isolates an external-diagonal curve to
  // executions whose resident sparse state carries the same pre-gate
  // certificate as the benchmark. "none" has no certificate precondition.
  std::optional<std::string> finiteness_precondition{std::nullopt};
  // Policy switches below alter either the timed sparse path or when deferred
  // work is charged. A calibration curve is therefore valid only for an
  // identical execution policy.
  std::optional<bool> trace_orbit_activity{std::nullopt};
  std::optional<bool> deferred_monomial_epoch{std::nullopt};
  std::optional<bool> affine_phase_compiler{std::nullopt};
  std::optional<bool> block_phase_frame{std::nullopt};
  std::optional<bool> active_id_orbit_planner{std::nullopt};
  std::optional<bool> sorted_inverse_publication_fast_path{std::nullopt};
  std::optional<bool> gate_scratch_reuse{std::nullopt};
  std::optional<bool> zero_estimator_shadow{std::nullopt};
  std::optional<std::size_t> max_deferred_monomial_actions{std::nullopt};
};

// Piecewise-linear, platform-specific latency model. Points must be sorted by
// strictly increasing active_block_ratio values in [0, 1]. Values outside the
// measured range are clamped to the nearest endpoint. A missing domain retains
// permissive behavior only for isolated in-process policy-mechanics tests.
// Every file-loaded production calibration requires a complete schema-v3
// domain and is rejected before execution if any semantic identity is absent.
struct AutoCalibrationModel {
  std::vector<CalibrationPoint> points;
  std::optional<AutoCalibrationDomain> domain{std::nullopt};
};

class AutoBackend final : public Backend {
 public:
  AutoBackend(BackendConfig config, AutoCalibrationModel calibration);
  ~AutoBackend() override;

  AutoBackend(const AutoBackend&) = delete;
  AutoBackend& operator=(const AutoBackend&) = delete;
  AutoBackend(AutoBackend&&) noexcept;
  AutoBackend& operator=(AutoBackend&&) noexcept;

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

  [[nodiscard]] bool using_dense_backend() const noexcept;
  [[nodiscard]] bool conversion_disabled() const noexcept;
  [[nodiscard]] std::string_view conversion_disabled_reason() const noexcept;
  [[nodiscard]] std::uint64_t conversion_disable_events() const noexcept;

 private:
  [[nodiscard]] Backend& active_backend();
  [[nodiscard]] const Backend& active_backend() const;
  void ValidateCalibration() const;
  void ValidateDomainForInitialization(std::uint32_t num_qubits) const;
  [[nodiscard]] bool GateMatchesCalibrationDomain(
      const Gate& gate) const;
  [[nodiscard]] CalibrationPoint Predict(double active_block_ratio) const;
  void RecordLatestGate(const BackendStats& child_stats);
  void ConvertToDense();

  BackendConfig config_;
  AutoCalibrationModel calibration_;
  std::uint32_t num_qubits_{0};
  std::uint32_t consecutive_dense_wins_{0};
  bool initialized_{false};
  bool conversion_disabled_{false};
  std::uint64_t conversion_disable_events_{0U};
  BackendStats stats_;
  std::unique_ptr<BlockSparseBackend> sparse_;
  std::unique_ptr<DenseBackend> dense_;
};

}  // namespace sparseq
