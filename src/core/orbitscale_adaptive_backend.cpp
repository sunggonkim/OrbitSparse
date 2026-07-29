#include "sparseq/orbitscale_adaptive_backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sparseq/dense_backend.hpp"

namespace sparseq::orbitscale {

namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

[[nodiscard]] std::uint64_t CheckedAdd(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t CheckedPowerOfTwo(
    std::uint32_t exponent, std::string_view field) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return std::uint64_t{1} << exponent;
}

[[nodiscard]] std::uint64_t SizeToUint64(
    std::size_t value, std::string_view field) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(std::string(field) + " overflow");
    }
  }
  return static_cast<std::uint64_t>(value);
}

void AddTo(std::uint64_t& destination, std::uint64_t value,
           std::string_view field) {
  destination = CheckedAdd(destination, value, field);
}

class StableHasher {
 public:
  void AddUint64(std::uint64_t value) noexcept {
    std::array<unsigned char, 8U> bytes{};
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
      bytes[index] =
          static_cast<unsigned char>(value & std::uint64_t{0xffU});
      value >>= 8U;
    }
    for (const unsigned char byte : bytes) {
      hash_ ^= byte;
      hash_ *= kFnvPrime;
    }
  }

  void AddString(std::string_view value) {
    AddUint64(SizeToUint64(value.size(), "digest string length"));
    for (const char character : value) {
      hash_ ^= static_cast<unsigned char>(character);
      hash_ *= kFnvPrime;
    }
  }

  [[nodiscard]] std::string Finish(std::string_view prefix) const {
    std::ostringstream stream;
    stream << prefix << std::hex << std::setfill('0') << std::setw(16)
           << hash_;
    return stream.str();
  }

 private:
  std::uint64_t hash_{kFnvOffsetBasis};
};

[[nodiscard]] std::uint64_t RepresentationCode(
    OrbitScaleRepresentation representation) {
  switch (representation) {
    case OrbitScaleRepresentation::kCertifiedSparse:
      return 0U;
    case OrbitScaleRepresentation::kDense:
      return 1U;
  }
  throw std::invalid_argument("invalid OrbitScale representation");
}

[[nodiscard]] std::uint64_t ChoiceCode(
    OrbitScaleControllerChoice choice) {
  switch (choice) {
    case OrbitScaleControllerChoice::kStaySparse:
      return 0U;
    case OrbitScaleControllerChoice::kDensify:
      return 1U;
    case OrbitScaleControllerChoice::kStayDense:
      return 2U;
  }
  throw std::invalid_argument("invalid OrbitScale controller choice");
}

[[nodiscard]] std::uint64_t ReasonCode(
    OrbitScaleControllerReason reason) {
  switch (reason) {
    case OrbitScaleControllerReason::kSparseCostNotHigher:
      return 0U;
    case OrbitScaleControllerReason::kDensificationCostLower:
      return 1U;
    case OrbitScaleControllerReason::kOneWayDenseCommit:
      return 2U;
  }
  throw std::invalid_argument("invalid OrbitScale controller reason");
}

[[nodiscard]] std::string ControllerModelDigest(
    const OrbitScaleControllerCoefficients& coefficients) {
  StableHasher hasher;
  hasher.AddString("sparseq-orbitscale-controller-model-v1");
  hasher.AddUint64(coefficients.sparse_fixed_cost);
  hasher.AddUint64(coefficients.sparse_active_block_cost);
  hasher.AddUint64(coefficients.sparse_live_orbit_cost);
  hasher.AddUint64(coefficients.sparse_complete_member_cost);
  hasher.AddUint64(
      coefficients.sparse_cross_owner_member_cost);
  hasher.AddUint64(coefficients.dense_fixed_cost);
  hasher.AddUint64(coefficients.dense_logical_block_cost);
  hasher.AddUint64(coefficients.conversion_fixed_cost);
  hasher.AddUint64(coefficients.conversion_sparse_block_cost);
  hasher.AddUint64(coefficients.conversion_dense_block_cost);
  hasher.AddUint64(
      coefficients.minimum_densification_savings);
  return hasher.Finish("fnv1a64-orbitscale-controller-model-v1:");
}

[[nodiscard]] std::string ControllerDecisionDigest(
    const OrbitScaleLifecycleTrace& trace) {
  StableHasher hasher;
  hasher.AddString("sparseq-orbitscale-controller-decision-v1");
  hasher.AddString(trace.controller_model_digest);
  hasher.AddUint64(trace.gate_index);
  hasher.AddString(trace.gate_semantic_digest);
  hasher.AddUint64(
      RepresentationCode(trace.representation_before));
  hasher.AddUint64(ChoiceCode(trace.choice));
  hasher.AddUint64(ReasonCode(trace.reason));
  hasher.AddUint64(trace.active_blocks);
  hasher.AddUint64(trace.logical_blocks);
  hasher.AddUint64(trace.support_density_numerator);
  hasher.AddUint64(trace.support_density_denominator);
  hasher.AddUint64(trace.live_orbits);
  hasher.AddUint64(trace.complete_orbit_members);
  hasher.AddUint64(trace.block_members_per_orbit);
  hasher.AddUint64(trace.cross_owner_members);
  hasher.AddUint64(trace.cross_owner_ratio_numerator);
  hasher.AddUint64(trace.cross_owner_ratio_denominator);
  hasher.AddUint64(trace.predicted_sparse_gate_cost);
  hasher.AddUint64(trace.predicted_dense_gate_cost);
  hasher.AddUint64(trace.predicted_conversion_cost);
  hasher.AddUint64(trace.predicted_dense_total_cost);
  hasher.AddUint64(trace.predicted_densification_savings);
  return hasher.Finish("fnv1a64-orbitscale-controller-decision-v1:");
}

[[nodiscard]] std::uint64_t ElapsedNanoseconds(
    std::chrono::steady_clock::time_point begin,
    std::chrono::steady_clock::time_point end) {
  const auto count =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
          .count();
  if (count < 0) {
    throw std::logic_error("steady clock moved backwards");
  }
  return static_cast<std::uint64_t>(count);
}

void PrepareLifecycleTraceAppend(
    std::vector<OrbitScaleLifecycleTrace>& traces) {
  if (traces.size() == traces.max_size()) {
    throw std::length_error("OrbitScale lifecycle trace is full");
  }
  if (traces.size() < traces.capacity()) {
    return;
  }
  const std::size_t required = traces.size() + 1U;
  std::size_t next = traces.capacity() == 0U
                         ? 1U
                         : traces.capacity();
  if (next <= traces.max_size() / 2U) {
    next *= 2U;
  } else {
    next = traces.max_size();
  }
  traces.reserve(std::max(required, next));
}

[[nodiscard]] std::uint64_t NativeComplexBytes(
    Precision precision) {
  switch (precision) {
    case Precision::kFp32:
      return 8U;
    case Precision::kFp64:
      return 16U;
  }
  throw std::invalid_argument("invalid adaptive backend precision");
}

struct GateGeometry {
  std::uint64_t active_blocks{};
  std::uint64_t logical_blocks{};
  std::uint64_t live_orbits{};
  std::uint64_t complete_orbit_members{};
  std::uint64_t block_members_per_orbit{};
  std::uint64_t cross_owner_members{};
};

[[nodiscard]] std::uint64_t ExternalTargetMask(
    const Gate& gate, std::uint32_t block_bits) noexcept {
  std::uint64_t mask = 0U;
  for (const std::uint32_t target : gate.targets) {
    if (target >= block_bits) {
      mask |= std::uint64_t{1} << (target - block_bits);
    }
  }
  return mask;
}

[[nodiscard]] GateGeometry SparseGateGeometry(
    const VirtualRankBackend& backend, const Gate& gate,
    std::uint32_t num_qubits, std::uint32_t configured_block_bits) {
  if (!backend.ValidateCommittedView()) {
    throw std::logic_error(
        "adaptive controller requires a coherent committed sparse view");
  }
  const std::uint32_t block_bits =
      std::min(configured_block_bits, num_qubits);
  GateGeometry geometry;
  geometry.logical_blocks =
      CheckedPowerOfTwo(num_qubits - block_bits,
                        "logical block count");

  const std::vector<std::uint64_t> support =
      backend.support_snapshot();
  const std::vector<VirtualOwnershipEntry> directory =
      backend.directory_snapshot();
  if (support.size() != directory.size()) {
    throw std::logic_error(
        "adaptive controller support/directory cardinality mismatch");
  }
  geometry.active_blocks =
      SizeToUint64(support.size(), "active block count");

  std::map<std::uint64_t, std::uint32_t> owners;
  for (std::size_t index = 0U; index < support.size(); ++index) {
    const VirtualOwnershipEntry& entry = directory[index];
    if (entry.logical_block_id != support[index]) {
      throw std::logic_error(
          "adaptive controller directory is not support ordered");
    }
    const auto [iterator, inserted] =
        owners.emplace(entry.logical_block_id, entry.owner_rank);
    static_cast<void>(iterator);
    if (!inserted) {
      throw std::logic_error(
          "adaptive controller observed a duplicate owner");
    }
  }

  const std::uint64_t external_mask =
      ExternalTargetMask(gate, block_bits);
  const std::uint32_t external_targets =
      static_cast<std::uint32_t>(std::popcount(external_mask));
  geometry.block_members_per_orbit =
      CheckedPowerOfTwo(external_targets,
                        "block members per orbit");

  std::map<std::uint64_t, std::uint32_t> canonical_owners;
  for (const std::uint64_t block : support) {
    const std::uint64_t base = block & ~external_mask;
    const std::uint32_t owner = owners.at(block);
    const auto [iterator, inserted] =
        canonical_owners.emplace(base, owner);
    if (!inserted) {
      iterator->second = std::min(iterator->second, owner);
    }
  }
  geometry.live_orbits =
      SizeToUint64(canonical_owners.size(), "live orbit count");
  geometry.complete_orbit_members = CheckedMultiply(
      geometry.live_orbits, geometry.block_members_per_orbit,
      "complete orbit member count");
  if (geometry.complete_orbit_members > geometry.logical_blocks) {
    throw std::logic_error(
        "complete live orbit geometry exceeds logical state");
  }
  for (const std::uint64_t block : support) {
    const std::uint64_t base = block & ~external_mask;
    if (owners.at(block) != canonical_owners.at(base)) {
      AddTo(geometry.cross_owner_members, 1U,
            "cross-owner member count");
    }
  }
  return geometry;
}

[[nodiscard]] GateGeometry DenseGateGeometry(
    const Gate& gate, std::uint32_t num_qubits,
    std::uint32_t configured_block_bits) {
  const std::uint32_t block_bits =
      std::min(configured_block_bits, num_qubits);
  GateGeometry geometry;
  geometry.logical_blocks =
      CheckedPowerOfTwo(num_qubits - block_bits,
                        "dense logical block count");
  geometry.active_blocks = geometry.logical_blocks;
  const std::uint64_t external_mask =
      ExternalTargetMask(gate, block_bits);
  const std::uint32_t external_targets =
      static_cast<std::uint32_t>(std::popcount(external_mask));
  geometry.block_members_per_orbit =
      CheckedPowerOfTwo(external_targets,
                        "dense block members per orbit");
  geometry.live_orbits =
      geometry.logical_blocks / geometry.block_members_per_orbit;
  geometry.complete_orbit_members = geometry.logical_blocks;
  return geometry;
}

[[nodiscard]] std::uint64_t SparsePredictedCost(
    const GateGeometry& geometry,
    const OrbitScaleControllerCoefficients& coefficients) {
  std::uint64_t cost = coefficients.sparse_fixed_cost;
  AddTo(cost,
        CheckedMultiply(
            geometry.active_blocks,
            coefficients.sparse_active_block_cost,
            "sparse active-block cost"),
        "sparse predicted cost");
  AddTo(cost,
        CheckedMultiply(
            geometry.live_orbits,
            coefficients.sparse_live_orbit_cost,
            "sparse live-orbit cost"),
        "sparse predicted cost");
  AddTo(cost,
        CheckedMultiply(
            geometry.complete_orbit_members,
            coefficients.sparse_complete_member_cost,
            "sparse complete-member cost"),
        "sparse predicted cost");
  AddTo(cost,
        CheckedMultiply(
            geometry.cross_owner_members,
            coefficients.sparse_cross_owner_member_cost,
            "sparse cross-owner cost"),
        "sparse predicted cost");
  return cost;
}

[[nodiscard]] std::uint64_t DenseGatePredictedCost(
    const GateGeometry& geometry,
    const OrbitScaleControllerCoefficients& coefficients) {
  return CheckedAdd(
      coefficients.dense_fixed_cost,
      CheckedMultiply(
          geometry.logical_blocks,
          coefficients.dense_logical_block_cost,
          "dense logical-block cost"),
      "dense predicted gate cost");
}

[[nodiscard]] std::uint64_t ConversionPredictedCost(
    const GateGeometry& geometry,
    const OrbitScaleControllerCoefficients& coefficients) {
  std::uint64_t cost = coefficients.conversion_fixed_cost;
  AddTo(cost,
        CheckedMultiply(
            geometry.active_blocks,
            coefficients.conversion_sparse_block_cost,
            "conversion sparse-block cost"),
        "predicted conversion cost");
  AddTo(cost,
        CheckedMultiply(
            geometry.logical_blocks,
            coefficients.conversion_dense_block_cost,
            "conversion dense-block cost"),
        "predicted conversion cost");
  return cost;
}

[[nodiscard]] bool SameState(
    const DenseBackend& candidate,
    const std::vector<std::complex<double>>& expected) {
  for (std::size_t index = 0U; index < expected.size(); ++index) {
    const std::complex<double> actual =
        candidate.Amplitude(static_cast<std::uint64_t>(index));
    if (actual.real() != expected[index].real() ||
        actual.imag() != expected[index].imag()) {
      return false;
    }
  }
  return true;
}

void AddElapsedToStats(BackendStats& stats,
                       std::uint64_t elapsed_ns) {
  const double next =
      stats.total_elapsed_ns + static_cast<double>(elapsed_ns);
  if (!std::isfinite(next)) {
    throw std::overflow_error(
        "adaptive backend elapsed-time accounting overflow");
  }
  stats.total_elapsed_ns = next;
}

}  // namespace

struct OrbitScaleAdaptiveBackend::ControllerEvaluation {
  OrbitScaleLifecycleTrace trace;
};

std::string_view ToString(
    OrbitScaleRepresentation representation) noexcept {
  switch (representation) {
    case OrbitScaleRepresentation::kCertifiedSparse:
      return "certified_sparse";
    case OrbitScaleRepresentation::kDense:
      return "dense";
  }
  return "unknown";
}

std::string_view ToString(
    OrbitScaleControllerChoice choice) noexcept {
  switch (choice) {
    case OrbitScaleControllerChoice::kStaySparse:
      return "stay_sparse";
    case OrbitScaleControllerChoice::kDensify:
      return "densify";
    case OrbitScaleControllerChoice::kStayDense:
      return "stay_dense";
  }
  return "unknown";
}

std::string_view ToString(
    OrbitScaleControllerReason reason) noexcept {
  switch (reason) {
    case OrbitScaleControllerReason::kSparseCostNotHigher:
      return "sparse_cost_not_higher";
    case OrbitScaleControllerReason::kDensificationCostLower:
      return "densification_cost_lower";
    case OrbitScaleControllerReason::kOneWayDenseCommit:
      return "one_way_dense_commit";
  }
  return "unknown";
}

std::string_view ToString(
    OrbitScaleConversionFailure failure) noexcept {
  switch (failure) {
    case OrbitScaleConversionFailure::kNone:
      return "none";
    case OrbitScaleConversionFailure::kSparseSnapshotExport:
      return "sparse_snapshot_export";
    case OrbitScaleConversionFailure::kSparseSnapshotChanged:
      return "sparse_snapshot_changed";
    case OrbitScaleConversionFailure::kDenseCandidateConstruction:
      return "dense_candidate_construction";
    case OrbitScaleConversionFailure::kDenseCandidateValidation:
      return "dense_candidate_validation";
    case OrbitScaleConversionFailure::kInjectedAfterCandidateValidation:
      return "injected_after_candidate_validation";
    case OrbitScaleConversionFailure::kFallbackGateExecution:
      return "fallback_gate_execution";
  }
  return "unknown";
}

OrbitScaleAdaptiveBackend::OrbitScaleAdaptiveBackend(
    OrbitScaleAdaptiveBackendConfig config)
    : config_(std::move(config)),
      sparse_(std::make_unique<VirtualRankBackend>(config_.sparse)) {
  stats_.backend_name = "orbitscale_adaptive";
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.gate_traces.reserve(
      config_.sparse.backend.gate_trace_reserve);
  lifecycle_traces_.reserve(
      config_.sparse.backend.gate_trace_reserve);
  static_cast<void>(ControllerModelDigest(config_.controller));
}

OrbitScaleAdaptiveBackend::~OrbitScaleAdaptiveBackend() = default;

OrbitScaleAdaptiveBackend::OrbitScaleAdaptiveBackend(
    OrbitScaleAdaptiveBackend&& other) noexcept
    : config_(std::move(other.config_)),
      num_qubits_(other.num_qubits_),
      initialized_(other.initialized_),
      conversion_failure_injection_consumed_(
          other.conversion_failure_injection_consumed_),
      successful_conversions_(other.successful_conversions_),
      stats_(std::move(other.stats_)),
      lifecycle_traces_(std::move(other.lifecycle_traces_)),
      sparse_(std::move(other.sparse_)),
      dense_(std::move(other.dense_)) {
  other.num_qubits_ = 0U;
  other.initialized_ = false;
  other.conversion_failure_injection_consumed_ = false;
  other.successful_conversions_ = 0U;
}

OrbitScaleAdaptiveBackend& OrbitScaleAdaptiveBackend::operator=(
    OrbitScaleAdaptiveBackend&& other) noexcept {
  if (this != &other) {
    config_ = std::move(other.config_);
    num_qubits_ = other.num_qubits_;
    initialized_ = other.initialized_;
    conversion_failure_injection_consumed_ =
        other.conversion_failure_injection_consumed_;
    successful_conversions_ = other.successful_conversions_;
    stats_ = std::move(other.stats_);
    lifecycle_traces_ = std::move(other.lifecycle_traces_);
    sparse_ = std::move(other.sparse_);
    dense_ = std::move(other.dense_);
    other.num_qubits_ = 0U;
    other.initialized_ = false;
    other.conversion_failure_injection_consumed_ = false;
    other.successful_conversions_ = 0U;
  }
  return *this;
}

std::string_view OrbitScaleAdaptiveBackend::name() const noexcept {
  return "orbitscale_adaptive";
}

Precision OrbitScaleAdaptiveBackend::precision() const noexcept {
  return config_.sparse.backend.precision;
}

std::uint32_t OrbitScaleAdaptiveBackend::num_qubits() const noexcept {
  return initialized_ ? num_qubits_ : 0U;
}

void OrbitScaleAdaptiveBackend::ResetLifecycleStats(
    std::uint64_t initial_peak_bytes) {
  BackendStats next;
  next.backend_name = "orbitscale_adaptive";
  next.peak_allocated_bytes = initial_peak_bytes;
  next.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  next.gate_traces.reserve(
      config_.sparse.backend.gate_trace_reserve);
  stats_ = std::move(next);
  lifecycle_traces_.clear();
  if (lifecycle_traces_.capacity() <
      config_.sparse.backend.gate_trace_reserve) {
    lifecycle_traces_.reserve(
        config_.sparse.backend.gate_trace_reserve);
  }
  successful_conversions_ = 0U;
  conversion_failure_injection_consumed_ = false;
}

void OrbitScaleAdaptiveBackend::Initialize(
    std::uint32_t num_qubits) {
  auto candidate =
      std::make_unique<VirtualRankBackend>(config_.sparse);
  candidate->Initialize(num_qubits);
  if (!candidate->ValidateCommittedView()) {
    throw std::logic_error(
        "new adaptive sparse backend has an invalid committed view");
  }

  const std::uint64_t initial_peak =
      candidate->stats().peak_allocated_bytes;
  sparse_ = std::move(candidate);
  dense_.reset();
  num_qubits_ = num_qubits;
  ResetLifecycleStats(initial_peak);
  initialized_ = true;
}

void OrbitScaleAdaptiveBackend::ImportState(
    std::span<const std::complex<double>> state) {
  RequireInitialized("ImportState");
  auto candidate =
      std::make_unique<VirtualRankBackend>(config_.sparse);
  candidate->Initialize(num_qubits_);
  candidate->ImportState(state);
  if (!candidate->ValidateCommittedView()) {
    throw std::logic_error(
        "imported adaptive sparse backend has an invalid committed view");
  }

  const std::uint64_t initial_peak =
      candidate->stats().peak_allocated_bytes;
  sparse_ = std::move(candidate);
  dense_.reset();
  ResetLifecycleStats(initial_peak);
}

OrbitScaleAdaptiveBackend::ControllerEvaluation
OrbitScaleAdaptiveBackend::EvaluateController(
    const Gate& gate) const {
  ControllerEvaluation evaluation;
  OrbitScaleLifecycleTrace& trace = evaluation.trace;
  trace.gate_index = stats_.gates_applied;
  trace.gate_name = gate.name;
  trace.gate_semantic_digest = GateSemanticDigest(gate);
  trace.controller_model_digest =
      ControllerModelDigest(config_.controller);
  trace.representation_before = representation();
  trace.representation_after = representation();

  const GateGeometry geometry =
      dense_ == nullptr
          ? SparseGateGeometry(
                *sparse_, gate, num_qubits_,
                config_.sparse.backend.block_bits)
          : DenseGateGeometry(
                gate, num_qubits_,
                config_.sparse.backend.block_bits);
  trace.active_blocks = geometry.active_blocks;
  trace.logical_blocks = geometry.logical_blocks;
  trace.support_density_numerator = geometry.active_blocks;
  trace.support_density_denominator = geometry.logical_blocks;
  trace.live_orbits = geometry.live_orbits;
  trace.complete_orbit_members =
      geometry.complete_orbit_members;
  trace.block_members_per_orbit =
      geometry.block_members_per_orbit;
  trace.cross_owner_members = geometry.cross_owner_members;
  trace.cross_owner_ratio_numerator =
      geometry.cross_owner_members;
  trace.cross_owner_ratio_denominator =
      geometry.active_blocks == 0U ? 1U : geometry.active_blocks;

  trace.predicted_sparse_gate_cost =
      SparsePredictedCost(geometry, config_.controller);
  trace.predicted_dense_gate_cost =
      DenseGatePredictedCost(geometry, config_.controller);
  trace.predicted_conversion_cost =
      ConversionPredictedCost(geometry, config_.controller);
  trace.predicted_dense_total_cost = CheckedAdd(
      trace.predicted_dense_gate_cost,
      trace.predicted_conversion_cost,
      "predicted dense total cost");

  if (dense_ != nullptr) {
    trace.choice = OrbitScaleControllerChoice::kStayDense;
    trace.reason =
        OrbitScaleControllerReason::kOneWayDenseCommit;
    trace.representation_after = OrbitScaleRepresentation::kDense;
  } else if (
      trace.predicted_dense_total_cost <
      trace.predicted_sparse_gate_cost) {
    trace.predicted_densification_savings =
        trace.predicted_sparse_gate_cost -
        trace.predicted_dense_total_cost;
    if (trace.predicted_densification_savings >=
        config_.controller.minimum_densification_savings) {
      trace.choice = OrbitScaleControllerChoice::kDensify;
      trace.reason =
          OrbitScaleControllerReason::kDensificationCostLower;
      trace.representation_after = OrbitScaleRepresentation::kDense;
      trace.fallback_gate = true;
    }
  }
  trace.decision_digest = ControllerDecisionDigest(trace);
  return evaluation;
}

void OrbitScaleAdaptiveBackend::ApplyGate(const Gate& gate) {
  RequireInitialized("ApplyGate");
  gate.Validate(num_qubits_);
  if (stats_.gates_applied ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error(
        "adaptive backend gate counter overflow");
  }
  if (stats_.gates_applied >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "adaptive backend gate index does not fit size_t");
  }
  PrepareGateTraceAppend(stats_);
  PrepareLifecycleTraceAppend(lifecycle_traces_);

  const auto controller_begin = std::chrono::steady_clock::now();
  ControllerEvaluation evaluation = EvaluateController(gate);
  const auto controller_end = std::chrono::steady_clock::now();
  evaluation.trace.controller_time_ns =
      ElapsedNanoseconds(controller_begin, controller_end);
  evaluation.trace.attempt_index =
      SizeToUint64(lifecycle_traces_.size(),
                   "lifecycle attempt index");

  switch (evaluation.trace.choice) {
    case OrbitScaleControllerChoice::kStaySparse:
      ApplySparseGate(gate, std::move(evaluation.trace));
      return;
    case OrbitScaleControllerChoice::kDensify:
      ConvertAndApply(gate, std::move(evaluation.trace));
      return;
    case OrbitScaleControllerChoice::kStayDense:
      ApplyDenseGate(gate, std::move(evaluation.trace));
      return;
  }
  throw std::logic_error("invalid adaptive controller choice");
}

void OrbitScaleAdaptiveBackend::RecordCommittedGate(
    GateTrace trace, std::uint64_t child_peak_bytes,
    std::uint64_t lifecycle_overhead_ns) {
  trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
  AddTo(stats_.gates_applied, 1U,
        "adaptive committed gate count");
  AddTo(stats_.structural_zero_decisions,
        trace.structural_zero_decisions,
        "adaptive structural-zero decisions");
  AddTo(stats_.structural_false_zero_events,
        trace.structural_false_zero_events,
        "adaptive false-zero events");
  AddTo(stats_.sparse_inverse_radix_sort_builds,
        trace.sparse_inverse_radix_sort_builds,
        "adaptive radix inverse builds");
  AddTo(stats_.sparse_inverse_sorted_validation_builds,
        trace.sparse_inverse_sorted_validation_builds,
        "adaptive sorted inverse builds");
  AddTo(stats_.external_all_active_direct_commits,
        trace.external_all_active_direct_commits,
        "adaptive direct commits");
  AddTo(stats_.external_diagonal_support_fast_path_commits,
        trace.external_diagonal_support_fast_path_commits,
        "adaptive diagonal fast-path commits");
  const double next_elapsed =
      stats_.total_elapsed_ns + trace.elapsed_ns +
      static_cast<double>(lifecycle_overhead_ns);
  if (!std::isfinite(next_elapsed)) {
    throw std::overflow_error(
        "adaptive total elapsed time overflow");
  }
  stats_.total_elapsed_ns = next_elapsed;
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, child_peak_bytes);
  stats_.gate_traces.push_back(std::move(trace));
}

void OrbitScaleAdaptiveBackend::ApplySparseGate(
    const Gate& gate, OrbitScaleLifecycleTrace trace) {
  if (sparse_ == nullptr || dense_ != nullptr) {
    throw std::logic_error(
        "adaptive sparse execution has no sparse backend");
  }
  sparse_->ApplyGate(gate);
  if (sparse_->stats().gate_traces.empty()) {
    throw std::logic_error(
        "virtual-rank backend omitted its committed gate trace");
  }
  GateTrace committed = sparse_->stats().gate_traces.back();
  RecordCommittedGate(
      std::move(committed), sparse_->stats().peak_allocated_bytes,
      trace.controller_time_ns);
  trace.representation_after =
      OrbitScaleRepresentation::kCertifiedSparse;
  lifecycle_traces_.push_back(std::move(trace));
}

void OrbitScaleAdaptiveBackend::ApplyDenseGate(
    const Gate& gate, OrbitScaleLifecycleTrace trace) {
  if (dense_ == nullptr || sparse_ != nullptr) {
    throw std::logic_error(
        "adaptive dense execution has no dense backend");
  }
  dense_->ApplyGate(gate);
  if (dense_->stats().gate_traces.empty()) {
    throw std::logic_error(
        "dense backend omitted its committed gate trace");
  }
  GateTrace committed = dense_->stats().gate_traces.back();
  RecordCommittedGate(
      std::move(committed), dense_->stats().peak_allocated_bytes,
      trace.controller_time_ns);
  trace.representation_after = OrbitScaleRepresentation::kDense;
  lifecycle_traces_.push_back(std::move(trace));
}

void OrbitScaleAdaptiveBackend::ConvertAndApply(
    const Gate& gate, OrbitScaleLifecycleTrace trace) {
  if (sparse_ == nullptr || dense_ != nullptr) {
    throw std::logic_error(
        "adaptive conversion requires a sparse-only state");
  }
  trace.conversion_attempted = true;
  trace.fallback_gate = true;
  trace.frozen_sparse_generation =
      sparse_->committed_generation();
  trace.frozen_sparse_semantic_digest =
      sparse_->committed_semantic_digest();
  const std::vector<std::uint64_t> frozen_support =
      sparse_->support_snapshot();

  const std::uint32_t effective_block_bits =
      std::min(config_.sparse.backend.block_bits, num_qubits_);
  const std::uint64_t block_size =
      CheckedPowerOfTwo(effective_block_bits,
                        "conversion block size");
  const std::uint64_t block_bytes = CheckedMultiply(
      block_size, NativeComplexBytes(precision()),
      "conversion block bytes");
  trace.sparse_resident_bytes = CheckedMultiply(
      trace.active_blocks, block_bytes,
      "conversion sparse resident bytes");
  trace.dense_resident_bytes = CheckedMultiply(
      trace.logical_blocks, block_bytes,
      "conversion dense resident bytes");
  const std::uint64_t amplitude_count =
      CheckedPowerOfTwo(num_qubits_,
                        "conversion amplitude count");
  if (amplitude_count >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::length_error(
        "conversion amplitude count does not fit size_t");
  }
  trace.conversion_staging_bytes = CheckedMultiply(
      amplitude_count,
      static_cast<std::uint64_t>(
          sizeof(std::complex<double>)),
      "conversion staging bytes");
  trace.conversion_bytes = CheckedAdd(
      trace.sparse_resident_bytes, trace.dense_resident_bytes,
      "logical conversion bytes");
  trace.simultaneous_sparse_dense_resident_bytes = CheckedAdd(
      trace.sparse_resident_bytes, trace.dense_resident_bytes,
      "simultaneous sparse and dense resident bytes");
  trace.conversion_process_peak_bytes = CheckedAdd(
      trace.simultaneous_sparse_dense_resident_bytes,
      trace.conversion_staging_bytes,
      "conversion process peak bytes");

  OrbitScaleConversionFailure pending_failure =
      OrbitScaleConversionFailure::kSparseSnapshotExport;
  const auto conversion_begin = std::chrono::steady_clock::now();
  std::exception_ptr original_failure;
  try {
    const std::vector<std::complex<double>> snapshot =
        sparse_->ExportState();
    if (sparse_->committed_generation() !=
            trace.frozen_sparse_generation ||
        sparse_->committed_semantic_digest() !=
            trace.frozen_sparse_semantic_digest ||
        sparse_->support_snapshot() != frozen_support ||
        !sparse_->ValidateCommittedView()) {
      pending_failure =
          OrbitScaleConversionFailure::kSparseSnapshotChanged;
      throw std::logic_error(
          "sparse generation changed while conversion was frozen");
    }
    if (snapshot.size() !=
        static_cast<std::size_t>(amplitude_count)) {
      pending_failure =
          OrbitScaleConversionFailure::kDenseCandidateValidation;
      throw std::logic_error(
          "complete sparse export has the wrong amplitude count");
    }

    pending_failure =
        OrbitScaleConversionFailure::kDenseCandidateConstruction;
    auto candidate =
        std::make_unique<DenseBackend>(
            config_.sparse.backend);
    candidate->Initialize(num_qubits_);
    candidate->ImportState(snapshot);

    pending_failure =
        OrbitScaleConversionFailure::kDenseCandidateValidation;
    if (candidate->precision() != precision() ||
        candidate->num_qubits() != num_qubits_ ||
        !SameState(*candidate, snapshot)) {
      throw std::logic_error(
          "dense conversion candidate failed exact validation");
    }
    const auto conversion_end = std::chrono::steady_clock::now();
    trace.conversion_time_ns =
        ElapsedNanoseconds(conversion_begin, conversion_end);

    if (config_.inject_conversion_failure_once &&
        !conversion_failure_injection_consumed_) {
      conversion_failure_injection_consumed_ = true;
      pending_failure =
          OrbitScaleConversionFailure::
              kInjectedAfterCandidateValidation;
      throw std::runtime_error(
          "injected OrbitScale conversion failure");
    }

    pending_failure =
        OrbitScaleConversionFailure::kFallbackGateExecution;
    candidate->ApplyGate(gate);
    if (candidate->stats().gate_traces.empty()) {
      throw std::logic_error(
          "dense fallback gate omitted its committed trace");
    }
    GateTrace committed =
        candidate->stats().gate_traces.back();
    const std::uint64_t candidate_peak =
        candidate->stats().peak_allocated_bytes;

    // Recheck the frozen source immediately before the one-way pointer swap.
    if (sparse_->committed_generation() !=
            trace.frozen_sparse_generation ||
        sparse_->committed_semantic_digest() !=
            trace.frozen_sparse_semantic_digest ||
        sparse_->support_snapshot() != frozen_support ||
        !sparse_->ValidateCommittedView()) {
      pending_failure =
          OrbitScaleConversionFailure::kSparseSnapshotChanged;
      throw std::logic_error(
          "sparse generation changed before conversion commit");
    }

    dense_ = std::move(candidate);
    sparse_.reset();
    successful_conversions_ = CheckedAdd(
        successful_conversions_, 1U,
        "successful conversion count");
    stats_.representation_conversions =
        successful_conversions_;
    stats_.peak_allocated_bytes = std::max(
        stats_.peak_allocated_bytes,
        trace.conversion_process_peak_bytes);
    trace.conversion_succeeded = true;
    trace.conversion_failure =
        OrbitScaleConversionFailure::kNone;
    trace.representation_after =
        OrbitScaleRepresentation::kDense;
    RecordCommittedGate(
        std::move(committed), candidate_peak,
        CheckedAdd(trace.controller_time_ns,
                   trace.conversion_time_ns,
                   "adaptive lifecycle overhead"));
    lifecycle_traces_.push_back(std::move(trace));
    return;
  } catch (...) {
    original_failure = std::current_exception();
  }

  if (trace.conversion_time_ns == 0U) {
    trace.conversion_time_ns = ElapsedNanoseconds(
        conversion_begin, std::chrono::steady_clock::now());
  }
  bool source_preserved =
      sparse_ != nullptr && dense_ == nullptr &&
      sparse_->committed_generation() ==
          trace.frozen_sparse_generation &&
      sparse_->committed_semantic_digest() ==
          trace.frozen_sparse_semantic_digest &&
      sparse_->support_snapshot() == frozen_support &&
      sparse_->ValidateCommittedView();
  if (!source_preserved) {
    pending_failure =
        OrbitScaleConversionFailure::kSparseSnapshotChanged;
  }
  trace.conversion_succeeded = false;
  trace.conversion_failure = pending_failure;
  trace.representation_after =
      OrbitScaleRepresentation::kCertifiedSparse;
  stats_.peak_allocated_bytes = std::max(
      stats_.peak_allocated_bytes,
      trace.conversion_process_peak_bytes);
  AddElapsedToStats(
      stats_, CheckedAdd(trace.controller_time_ns,
                         trace.conversion_time_ns,
                         "failed conversion elapsed time"));
  lifecycle_traces_.push_back(std::move(trace));
  if (!source_preserved) {
    throw std::logic_error(
        "adaptive conversion failed to preserve sparse state");
  }
  std::rethrow_exception(original_failure);
}

void OrbitScaleAdaptiveBackend::Finalize() {
  RequireInitialized("Finalize");
  ActiveBackend().Finalize();
}

std::complex<double> OrbitScaleAdaptiveBackend::Amplitude(
    std::uint64_t index) const {
  RequireInitialized("Amplitude");
  return ActiveBackend().Amplitude(index);
}

std::vector<std::complex<double>>
OrbitScaleAdaptiveBackend::ExportState() const {
  RequireInitialized("ExportState");
  return ActiveBackend().ExportState();
}

std::vector<std::uint64_t> OrbitScaleAdaptiveBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  RequireInitialized("Sample");
  return ActiveBackend().Sample(count, seed);
}

const BackendStats& OrbitScaleAdaptiveBackend::stats() const noexcept {
  return stats_;
}

OrbitScaleRepresentation
OrbitScaleAdaptiveBackend::representation() const noexcept {
  return dense_ == nullptr
             ? OrbitScaleRepresentation::kCertifiedSparse
             : OrbitScaleRepresentation::kDense;
}

bool OrbitScaleAdaptiveBackend::using_dense_backend() const noexcept {
  return dense_ != nullptr;
}

std::uint64_t
OrbitScaleAdaptiveBackend::successful_conversions() const noexcept {
  return successful_conversions_;
}

bool OrbitScaleAdaptiveBackend::
    conversion_failure_injection_consumed() const noexcept {
  return conversion_failure_injection_consumed_;
}

const std::vector<OrbitScaleLifecycleTrace>&
OrbitScaleAdaptiveBackend::lifecycle_traces() const noexcept {
  return lifecycle_traces_;
}

Backend& OrbitScaleAdaptiveBackend::ActiveBackend() {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error(
      "adaptive backend has no active representation");
}

const Backend& OrbitScaleAdaptiveBackend::ActiveBackend() const {
  if (dense_ != nullptr) {
    return *dense_;
  }
  if (sparse_ != nullptr) {
    return *sparse_;
  }
  throw std::logic_error(
      "adaptive backend has no active representation");
}

void OrbitScaleAdaptiveBackend::RequireInitialized(
    std::string_view operation) const {
  if (!initialized_) {
    throw std::logic_error(
        std::string("Initialize must be called before ") +
        std::string(operation));
  }
}

}  // namespace sparseq::orbitscale
