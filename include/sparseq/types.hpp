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
  kDiagonalSupportNonexpanding,
};

enum class DataMotionKind : std::uint8_t {
  kUnclassified,
  kDensePayloadKernel,
  kSparsePayloadKernel,
  kSparsePayloadPhaseFrame,
  kSparsePayloadDeferredFrame,
  kSparsePayloadSupportNonexpanding,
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

// Structural-zero telemetry is authoritative only when it is produced at the
// backend publication boundary from the actual candidate payload. A dense
// backend never makes a structural deletion and therefore reports
// kNotApplicable instead of manufacturing a zero-valued measurement.
enum class StructuralZeroAuthority : std::uint8_t {
  kNotApplicable,
  kExactCandidatePayloadWitness,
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

// Coarse execution semantics for the gate-epoch IR. Diagonal takes
// precedence over monomial because a diagonal gate preserves both support
// membership and logical basis IDs. Generic fallback is fail-closed: it is
// returned when the compact one/two-target matrix representation is not
// structurally classifiable.
enum class GateSemanticClass : std::uint8_t {
  kDiagonal,
  kMonomial,
  kMixing,
  kGenericFallback,
};

// Orthogonal exact matrix capabilities accompany the primary execution class
// because diagonal signed-unit gates are also monomial. The primary class uses
// diagonal precedence for epoch construction; calibration code can retain its
// historical signed-monomial precedence through the capability bits.
struct GateSemanticTraits {
  GateSemanticClass primary_class{
      GateSemanticClass::kGenericFallback};
  bool exactly_diagonal{false};
  bool monomial{false};
  bool signed_unit_monomial{false};

  friend bool operator==(const GateSemanticTraits&,
                         const GateSemanticTraits&) = default;
};

// Canonical, order-preserving calibration identity helpers. The digest binds
// the gate name, ordered target/control signatures (including control values),
// and the exact row-major matrix bits, with signed zero canonicalized because
// +0 and -0 have identical gate semantics.
[[nodiscard]] std::string GateTargetSignature(const Gate& gate);
[[nodiscard]] std::string GateControlSignature(const Gate& gate);
[[nodiscard]] GateSemanticTraits AnalyzeGateSemantics(
    const Gate& gate) noexcept;
[[nodiscard]] GateSemanticClass ClassifyGateSemantic(
    const Gate& gate) noexcept;
// This legacy string taxonomy is part of the calibration schema. In
// particular, signed diagonal gates remain "signed_monomial" here even though
// AnalyzeGateSemantics() classifies them as kDiagonal.
[[nodiscard]] std::string_view GateAlgebraClass(const Gate& gate) noexcept;
[[nodiscard]] bool GateIsExactlyDiagonal(const Gate& gate) noexcept;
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
  StructuralZeroAuthority structural_zero_authority{
      StructuralZeroAuthority::kNotApplicable};
  // Number of candidate blocks classified as exact zero immediately before a
  // destructive publication decision. A caught false-zero decision is
  // included here and in structural_false_zero_events, but is published as
  // active so the audit cannot corrupt the state it protects.
  std::uint64_t structural_zero_decisions{};
  std::uint64_t structural_false_zero_events{};
  // Successful non-empty sparse-inverse publications performed by this gate.
  // The two counters are mutually exclusive per inverse build and make the
  // same-binary sorted-publication A/B path machine-auditable.
  std::uint64_t sparse_inverse_radix_sort_builds{};
  std::uint64_t sparse_inverse_sorted_validation_builds{};
  // Successful external/mixed all-active direct publications performed by
  // this gate. A value is recorded only after the candidate payload,
  // logical-ID metadata, phase frame, and inverse/directory generation have
  // all committed.
  std::uint64_t external_all_active_direct_commits{};
  // Successful exact diagonal publications that transformed only the
  // pre-gate active payload. Such a gate can delete blocks through
  // finite-precision zero formation, but cannot create a new active block.
  std::uint64_t external_diagonal_support_fast_path_commits{};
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
  StructuralZeroAuthority structural_zero_authority{
      StructuralZeroAuthority::kNotApplicable};
  std::uint64_t structural_zero_decisions{};
  std::uint64_t structural_false_zero_events{};
  std::uint64_t sparse_inverse_radix_sort_builds{};
  std::uint64_t sparse_inverse_sorted_validation_builds{};
  std::uint64_t external_all_active_direct_commits{};
  std::uint64_t external_diagonal_support_fast_path_commits{};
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
  // A diagonal gate with at least one target outside the payload block cannot
  // expand block support. Transform a transactional clone of the currently
  // active payload and retain the exact post-gate zero scan instead of
  // materializing target-connected candidate blocks. Disabling this switch is
  // a same-binary performance ablation only.
  bool enable_external_diagonal_support_fast_path{true};
  // Keep common gate control/counter buffers and O(active-block) orbit
  // workspace resident across ApplyGate calls. Disabling is a same-binary
  // microbenchmark-only allocation-churn ablation.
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
  // When planner-on code has a construction proof that physical payload slots
  // already follow strictly increasing logical block IDs, validate and
  // publish that order directly instead of sorting it a second time.  The
  // validation remains mandatory; disabling this switch is a same-binary
  // performance ablation that uses the generic radix-sort builder.
  bool enable_sorted_inverse_publication_fast_path{true};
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

// Returns whether this gate's exact support-nonexpanding CUDA path is the
// first applicable sparse fast path and therefore requires a known-finite
// resident-state certificate. This predicate is policy-only; a missing
// certificate makes the gate fall back rather than changing semantics.
[[nodiscard]] bool GateRequiresFiniteCertificateForExternalDiagonal(
    const Gate& gate, const BackendConfig& config,
    std::uint32_t effective_block_bits) noexcept;

[[nodiscard]] const char* ToString(Precision precision) noexcept;
[[nodiscard]] const char* ToString(
    GateSemanticClass semantic_class) noexcept;
[[nodiscard]] const char* ToString(SupportProofKind proof) noexcept;
[[nodiscard]] const char* ToString(DataMotionKind data_motion) noexcept;
[[nodiscard]] const char* ToString(EstimatorAuthority authority) noexcept;
[[nodiscard]] const char* ToString(
    StructuralZeroAuthority authority) noexcept;
[[nodiscard]] Precision ParsePrecision(const std::string& value);

// Reserve amortized growth before a backend mutates its state. This preserves
// the strong exception boundary without paying one host allocation per gate.
void PrepareGateTraceAppend(BackendStats& stats);

}  // namespace sparseq
