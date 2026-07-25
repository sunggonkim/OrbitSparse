#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sparseq {

enum class Precision : std::uint8_t {
  kFp32,
  kFp64,
};

enum class SupportProofKind : std::uint8_t {
  kNone,
  kPostGateExactReduction,
  kSignedPermutation,
  kExternalXorPermutation,
  kExternalBlockMonomial,
};

enum class DataMotionKind : std::uint8_t {
  kUnclassified,
  kDensePayloadKernel,
  kSparsePayloadKernel,
  kSparsePayloadPhaseFrame,
  kSparsePayloadDeferredFrame,
  kMetadataOnly,
  kMetadataProgramAppend,
  kMetadataAffineCompose,
};

// An estimator may guide cost decisions, but only an exact observation may
// authorize a semantic state transition.  Keeping this authority in the public
// trace schema prevents a learned zero prediction from being mistaken for a
// support certificate.
enum class EstimatorAuthority : std::uint8_t {
  kDisabled,
  kCostOnly,
};

struct Control {
  std::uint32_t qubit{};
  bool value{};
};

struct Gate {
  std::string name;
  std::vector<std::uint32_t> targets;
  std::vector<Control> controls;
  std::vector<std::complex<double>> matrix;

  void Validate(std::uint32_t num_qubits) const;
};

// Canonical, order-preserving calibration identity helpers. The digest binds
// the gate name, ordered target/control signatures (including control values),
// and the exact row-major matrix bits, with signed zero canonicalized because
// +0 and -0 have identical gate semantics.
[[nodiscard]] std::string GateTargetSignature(const Gate& gate);
[[nodiscard]] std::string GateControlSignature(const Gate& gate);
[[nodiscard]] std::string_view GateAlgebraClass(const Gate& gate) noexcept;
[[nodiscard]] std::string GateSemanticDigest(const Gate& gate);

struct Circuit {
  std::uint32_t num_qubits{};
  std::uint64_t seed{};
  std::vector<Gate> gates;

  void Validate() const;
};

struct GateTrace {
  std::size_t gate_index{};
  std::string gate_name;
  std::uint64_t candidate_orbits{};
  std::uint64_t candidate_blocks{};
  std::uint64_t eligible_orbits{};
  std::uint64_t skipped_zero_orbits{};
  std::uint64_t input_active_blocks{};
  std::uint64_t active_blocks{};
  std::uint64_t nonzero_amplitudes{};
  std::uint64_t allocated_bytes{};
  double elapsed_ns{};
  SupportProofKind support_proof{SupportProofKind::kNone};
  DataMotionKind data_motion{DataMotionKind::kUnclassified};
  bool orbit_activity_traced{true};
  bool payload_stationary{false};
  bool payload_traffic_exact{false};
  bool directory_materialized{false};
  bool phase_frame_materialized{false};
  bool finiteness_certificate_scanned{false};
  bool metadata_program_flushed{false};
  std::uint64_t payload_bytes_read{};
  std::uint64_t payload_bytes_written{};
  std::uint64_t metadata_bytes_read{};
  std::uint64_t metadata_bytes_written{};
  std::uint64_t metadata_epoch_depth{};
  std::uint64_t metadata_program_actions_pending{};
  std::uint64_t metadata_program_actions_flushed{};
  EstimatorAuthority estimator_authority{EstimatorAuthority::kDisabled};
  bool zero_estimator_prediction_valid{false};
  bool zero_estimator_observation_valid{false};
  // These ratios are scoped to the materialized candidate set, not to all
  // logical blocks in the state. Global representation density is emitted
  // separately by sparseq-run from active_blocks and the state geometry.
  double predicted_candidate_zero_block_ratio{};
  double observed_candidate_zero_block_ratio{};
  // Count-derived training maturity, not a statistical confidence interval.
  double estimator_model_maturity{};
  double zero_estimator_elapsed_ns{};
  std::uint64_t zero_estimator_observations{};
};

struct BackendStats {
  std::string backend_name;
  std::uint64_t gates_applied{};
  std::uint64_t representation_conversions{};
  std::uint64_t peak_allocated_bytes{};
  std::uint64_t finalization_actions{};
  std::uint64_t finalization_metadata_bytes_read{};
  std::uint64_t finalization_metadata_bytes_written{};
  double total_elapsed_ns{};
  double finalization_elapsed_ns{};
  std::vector<GateTrace> gate_traces;
};

struct BackendConfig {
  Precision precision{Precision::kFp64};
  std::uint32_t block_bits{12};
  bool trace_nonzero_amplitudes{true};
  // Certified metadata-only paths can disable payload reads used solely for
  // exact per-amplitude orbit telemetry. Correctness does not depend on it.
  bool trace_orbit_activity{true};
  // Exact semantic fast paths may be disabled only for controlled ablation.
  bool enable_certified_support_fast_path{true};
  // After an internal mixing gate, scan exact output support. If every input
  // block remains active, publish the transformed payload directly instead of
  // copying it through compaction. Disabling is a performance ablation only.
  bool enable_internal_all_active_direct_commit{true};
  // The analogous exact all-active shortcut for external/mixed candidate
  // orbits. It still rebuilds changed logical-ID metadata but avoids a second
  // packed-payload copy when every candidate output block is active.
  bool enable_external_all_active_direct_commit{true};
  // Keep common gate control/counter buffers resident across ApplyGate calls.
  // Disabling is a microbenchmark-only allocation-churn ablation.
  bool enable_gate_scratch_reuse{true};
  // Consecutive block-deterministic monomial gates can be recorded as a
  // metadata program and interpreted without touching amplitude payload.
  bool enable_deferred_monomial_epoch{true};
  // Compile the exact all-external monomial-Clifford subset into a GF(2)
  // affine block map and degree-2 mod-4 phase polynomial. Unsupported
  // monomials retain the ordered interpreter representation.
  bool enable_affine_phase_compiler{false};
  // Preserve a block-global signed-unit phase tag across block-local unitary
  // payload kernels. Disabling this forces the materialization ablation.
  bool enable_block_phase_frame{true};
  // Experimental orbit-construction ablation. When enabled, external and
  // mixed gates elect one canonical owner from the active-ID array instead of
  // scanning every logical orbit, with partner slots resolved by a persistent
  // sorted sparse inverse. Generic compaction deterministically publishes
  // logical-ID-sorted survivors without constructing a dense next directory.
  // Planner-on initialization, dense-input import, and signed-monomial orbit
  // telemetry also retain only sparse metadata.
  bool enable_active_id_orbit_planner{false};
  // Experimental online estimator.  It runs in shadow mode and may influence
  // only future cost/scheduling choices.  It cannot skip an orbit, suppress an
  // allocation, reclaim a block, or alter publication.
  bool enable_zero_estimator_shadow{false};
  // Bound the interpreter work and temporary action buffer at every explicit
  // metadata-program boundary. Reaching the bound forces a metadata-only
  // flush before the next action is appended.
  std::size_t max_deferred_monomial_actions{1024U};
  std::uint64_t max_export_amplitudes{std::uint64_t{1} << 26};
  // Expected number of gate traces in a run. Benchmarks set this so trace
  // bookkeeping allocation occurs outside the measured ApplyGate region.
  std::size_t gate_trace_reserve{0U};
};

[[nodiscard]] const char* ToString(Precision precision) noexcept;
[[nodiscard]] const char* ToString(SupportProofKind proof) noexcept;
[[nodiscard]] const char* ToString(DataMotionKind data_motion) noexcept;
[[nodiscard]] const char* ToString(EstimatorAuthority authority) noexcept;
[[nodiscard]] Precision ParsePrecision(const std::string& value);

// Reserve amortized growth before a backend mutates its state. This preserves
// the strong exception boundary without paying one host allocation per gate.
void PrepareGateTraceAppend(BackendStats& stats);

}  // namespace sparseq
