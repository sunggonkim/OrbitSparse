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
#include "sparseq/virtual_rank_backend.hpp"

namespace sparseq {

class DenseBackend;

namespace orbitscale {

enum class OrbitScaleRepresentation : std::uint8_t {
  kCertifiedSparse,
  kDense,
};

enum class OrbitScaleControllerChoice : std::uint8_t {
  kStaySparse,
  kDensify,
  kStayDense,
};

enum class OrbitScaleControllerReason : std::uint8_t {
  kSparseCostNotHigher,
  kDensificationCostLower,
  kOneWayDenseCommit,
};

enum class OrbitScaleConversionFailure : std::uint8_t {
  kNone,
  kSparseSnapshotExport,
  kSparseSnapshotChanged,
  kDenseCandidateConstruction,
  kDenseCandidateValidation,
  kInjectedAfterCandidateValidation,
  kFallbackGateExecution,
};

[[nodiscard]] std::string_view ToString(
    OrbitScaleRepresentation representation) noexcept;
[[nodiscard]] std::string_view ToString(
    OrbitScaleControllerChoice choice) noexcept;
[[nodiscard]] std::string_view ToString(
    OrbitScaleControllerReason reason) noexcept;
[[nodiscard]] std::string_view ToString(
    OrbitScaleConversionFailure failure) noexcept;

// Integer cost units are intentionally abstract: an experiment binds them to
// measured platform coefficients, while replay remains deterministic and free
// from floating-point threshold drift.
//
// sparse_gate_cost =
//   sparse_fixed_cost
//   + active_blocks * sparse_active_block_cost
//   + live_orbits * sparse_live_orbit_cost
//   + complete_orbit_members * sparse_complete_member_cost
//   + cross_owner_members * sparse_cross_owner_member_cost
//
// dense_total_cost =
//   dense_fixed_cost + logical_blocks * dense_logical_block_cost
//   + conversion_fixed_cost
//   + active_blocks * conversion_sparse_block_cost
//   + logical_blocks * conversion_dense_block_cost
//
// Densification requires dense_total_cost < sparse_gate_cost and at least
// minimum_densification_savings units of strict savings.
struct OrbitScaleControllerCoefficients {
  std::uint64_t sparse_fixed_cost{4U};
  std::uint64_t sparse_active_block_cost{6U};
  std::uint64_t sparse_live_orbit_cost{2U};
  std::uint64_t sparse_complete_member_cost{2U};
  std::uint64_t sparse_cross_owner_member_cost{16U};
  std::uint64_t dense_fixed_cost{4U};
  std::uint64_t dense_logical_block_cost{3U};
  std::uint64_t conversion_fixed_cost{4U};
  std::uint64_t conversion_sparse_block_cost{1U};
  std::uint64_t conversion_dense_block_cost{1U};
  std::uint64_t minimum_densification_savings{1U};

  friend bool operator==(const OrbitScaleControllerCoefficients&,
                         const OrbitScaleControllerCoefficients&) = default;
};

struct OrbitScaleAdaptiveBackendConfig {
  VirtualRankBackendConfig sparse;
  OrbitScaleControllerCoefficients controller;
  // Test-only, one-shot failure after a complete dense candidate has been
  // imported and validated but before the fallback gate or pointer swap.
  bool inject_conversion_failure_once{false};
};

// JSONL-friendly lifecycle record. All controller inputs and predicted costs
// are deterministic integers. Measured time fields are evidence only and are
// deliberately excluded from decision_digest.
struct OrbitScaleLifecycleTrace {
  std::uint64_t attempt_index{};
  std::uint64_t gate_index{};
  std::string gate_name;
  std::string gate_semantic_digest;
  std::string controller_model_digest;
  std::string decision_digest;

  OrbitScaleRepresentation representation_before{
      OrbitScaleRepresentation::kCertifiedSparse};
  OrbitScaleRepresentation representation_after{
      OrbitScaleRepresentation::kCertifiedSparse};
  OrbitScaleControllerChoice choice{
      OrbitScaleControllerChoice::kStaySparse};
  OrbitScaleControllerReason reason{
      OrbitScaleControllerReason::kSparseCostNotHigher};

  std::uint64_t active_blocks{};
  std::uint64_t logical_blocks{};
  // Exact current representation density is active_blocks/logical_blocks.
  std::uint64_t support_density_numerator{};
  std::uint64_t support_density_denominator{};
  std::uint64_t live_orbits{};
  std::uint64_t complete_orbit_members{};
  std::uint64_t block_members_per_orbit{};
  std::uint64_t cross_owner_members{};
  // Exact current routing ratio is cross_owner_members/active_blocks. A zero
  // active-block denominator is represented as 0/1.
  std::uint64_t cross_owner_ratio_numerator{};
  std::uint64_t cross_owner_ratio_denominator{1U};

  std::uint64_t predicted_sparse_gate_cost{};
  std::uint64_t predicted_dense_gate_cost{};
  std::uint64_t predicted_conversion_cost{};
  std::uint64_t predicted_dense_total_cost{};
  std::uint64_t predicted_densification_savings{};

  std::uint64_t controller_time_ns{};
  bool fallback_gate{false};
  bool conversion_attempted{false};
  bool conversion_succeeded{false};
  OrbitScaleConversionFailure conversion_failure{
      OrbitScaleConversionFailure::kNone};
  std::uint64_t frozen_sparse_generation{};
  std::string frozen_sparse_semantic_digest;
  // Logical representation-transfer volume: sparse resident bytes read plus
  // dense resident bytes written.
  std::uint64_t conversion_bytes{};
  std::uint64_t conversion_time_ns{};
  std::uint64_t sparse_resident_bytes{};
  std::uint64_t dense_resident_bytes{};
  std::uint64_t conversion_staging_bytes{};
  // Both backend representations resident simultaneously, excluding the
  // explicitly reported staging allocation.
  std::uint64_t simultaneous_sparse_dense_resident_bytes{};
  // Complete process high-water model for this implementation:
  // sparse resident + dense candidate + complete export staging.
  std::uint64_t conversion_process_peak_bytes{};

  friend bool operator==(const OrbitScaleLifecycleTrace&,
                         const OrbitScaleLifecycleTrace&) = default;
};

// Exact one-way lifecycle wrapper. Every sparse gate is committed by
// VirtualRankBackend. At a densification boundary, the sparse generation and
// semantic digest are frozen, a complete candidate DenseBackend is built and
// validated, and the fallback gate executes on the candidate before the
// active pointer is swapped. Any conversion or fallback-gate failure leaves
// the complete sparse semantic state and committed generation unchanged.
class OrbitScaleAdaptiveBackend final : public Backend {
 public:
  explicit OrbitScaleAdaptiveBackend(
      OrbitScaleAdaptiveBackendConfig config = {});
  ~OrbitScaleAdaptiveBackend() override;

  OrbitScaleAdaptiveBackend(const OrbitScaleAdaptiveBackend&) = delete;
  OrbitScaleAdaptiveBackend& operator=(
      const OrbitScaleAdaptiveBackend&) = delete;
  OrbitScaleAdaptiveBackend(OrbitScaleAdaptiveBackend&&) noexcept;
  OrbitScaleAdaptiveBackend& operator=(
      OrbitScaleAdaptiveBackend&&) noexcept;

  [[nodiscard]] std::string_view name() const noexcept override;
  [[nodiscard]] Precision precision() const noexcept override;
  [[nodiscard]] std::uint32_t num_qubits() const noexcept override;

  void Initialize(std::uint32_t num_qubits) override;
  void ImportState(
      std::span<const std::complex<double>> state) override;
  void ApplyGate(const Gate& gate) override;
  void Finalize() override;

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const override;
  [[nodiscard]] std::vector<std::complex<double>>
  ExportState() const override;
  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const override;
  [[nodiscard]] const BackendStats& stats() const noexcept override;

  [[nodiscard]] OrbitScaleRepresentation representation() const noexcept;
  [[nodiscard]] bool using_dense_backend() const noexcept;
  [[nodiscard]] std::uint64_t successful_conversions() const noexcept;
  [[nodiscard]] bool conversion_failure_injection_consumed() const noexcept;
  [[nodiscard]] const std::vector<OrbitScaleLifecycleTrace>&
  lifecycle_traces() const noexcept;

 private:
  struct ControllerEvaluation;

  [[nodiscard]] Backend& ActiveBackend();
  [[nodiscard]] const Backend& ActiveBackend() const;
  void RequireInitialized(std::string_view operation) const;
  void ResetLifecycleStats(std::uint64_t initial_peak_bytes);
  [[nodiscard]] ControllerEvaluation EvaluateController(
      const Gate& gate) const;
  void ApplySparseGate(
      const Gate& gate, OrbitScaleLifecycleTrace trace);
  void ApplyDenseGate(
      const Gate& gate, OrbitScaleLifecycleTrace trace);
  void ConvertAndApply(
      const Gate& gate, OrbitScaleLifecycleTrace trace);
  void RecordCommittedGate(
      GateTrace trace, std::uint64_t child_peak_bytes,
      std::uint64_t lifecycle_overhead_ns);

  OrbitScaleAdaptiveBackendConfig config_;
  std::uint32_t num_qubits_{0U};
  bool initialized_{false};
  bool conversion_failure_injection_consumed_{false};
  std::uint64_t successful_conversions_{0U};
  BackendStats stats_;
  std::vector<OrbitScaleLifecycleTrace> lifecycle_traces_;
  std::unique_ptr<VirtualRankBackend> sparse_;
  std::unique_ptr<DenseBackend> dense_;
};

}  // namespace orbitscale
}  // namespace sparseq
