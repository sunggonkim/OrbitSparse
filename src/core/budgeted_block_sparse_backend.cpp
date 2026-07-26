#include "sparseq/budgeted_block_sparse_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace sparseq {
namespace {

constexpr std::string_view kBackendName =
    "budgeted_block_sparse_cpu_oracle";

std::atomic<bool> post_exact_failure_for_testing{false};

[[nodiscard]] bool IsExactZero(
    const std::complex<double>& value) noexcept {
  return value.real() == 0.0 && value.imag() == 0.0;
}

[[nodiscard]] bool IsZeroDigest(const PolicyDigest& digest) noexcept {
  return std::all_of(digest.begin(), digest.end(),
                     [](std::uint8_t value) { return value == 0U; });
}

void ValidateConfiguration(const BudgetedBlockSparseConfig& config) {
  if (config.approximation_interval == 0U) {
    throw std::invalid_argument(
        "approximation interval must be greater than zero");
  }
  static_cast<void>(MakeAccuracyContract(config.accuracy_contract));

  switch (config.policy_kind) {
    case BudgetedBlockPolicyKind::kRetainedMass:
      if (!std::isfinite(
              config.retained_mass.minimum_retained_mass_fraction) ||
          config.retained_mass.minimum_retained_mass_fraction < 0.0 ||
          config.retained_mass.minimum_retained_mass_fraction > 1.0) {
        throw std::invalid_argument(
            "retained-mass fraction must be finite and in [0, 1]");
      }
      break;
    case BudgetedBlockPolicyKind::kBlockL2Threshold:
      if (!std::isfinite(
              config.block_l2_threshold.maximum_block_l2_norm) ||
          config.block_l2_threshold.maximum_block_l2_norm < 0.0L) {
        throw std::invalid_argument(
            "block-L2 threshold must be finite and nonnegative");
      }
      break;
    default:
      throw std::invalid_argument("unknown budgeted block policy kind");
  }

  if (config.accuracy_contract != AccuracyContractId::kExact) {
    if (config.backend.precision != Precision::kFp64) {
      throw std::invalid_argument(
          "approximate CPU oracle currently requires fp64; fp32 "
          "quantization is not yet represented in the accuracy ledger");
    }
    if (IsZeroDigest(config.policy_digest)) {
      throw std::invalid_argument(
          "approximate contract requires a nonzero policy digest");
    }
  }
}

[[nodiscard]] BackendStats MakeInitialStats(
    const BlockSparseBackend& backend) {
  BackendStats stats;
  stats.backend_name = std::string(kBackendName);
  stats.peak_allocated_bytes = backend.stats().peak_allocated_bytes;
  stats.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  return stats;
}

void SaturatingIncrement(std::uint64_t& value) noexcept {
  if (value != std::numeric_limits<std::uint64_t>::max()) {
    ++value;
  }
}

void SaturatingAdd(std::uint64_t increment,
                   std::uint64_t& value) noexcept {
  if (increment > std::numeric_limits<std::uint64_t>::max() - value) {
    value = std::numeric_limits<std::uint64_t>::max();
  } else {
    value += increment;
  }
}

[[nodiscard]] double NormalizedSquaredFidelity(
    std::span<const std::complex<double>> left,
    std::span<const std::complex<double>> right) {
  if (left.size() != right.size()) {
    throw std::logic_error(
        "candidate validation received unequal state dimensions");
  }
  long double left_norm2 = 0.0L;
  long double right_norm2 = 0.0L;
  std::complex<long double> inner{};
  for (std::size_t index = 0U; index < left.size(); ++index) {
    const std::complex<double>& left_value = left[index];
    const std::complex<double>& right_value = right[index];
    if (!std::isfinite(left_value.real()) ||
        !std::isfinite(left_value.imag()) ||
        !std::isfinite(right_value.real()) ||
        !std::isfinite(right_value.imag())) {
      throw std::domain_error(
          "cannot validate a non-finite projected candidate");
    }
    const std::complex<long double> widened_left{
        static_cast<long double>(left_value.real()),
        static_cast<long double>(left_value.imag())};
    const std::complex<long double> widened_right{
        static_cast<long double>(right_value.real()),
        static_cast<long double>(right_value.imag())};
    left_norm2 += std::norm(widened_left);
    right_norm2 += std::norm(widened_right);
    inner += std::conj(widened_left) * widened_right;
  }
  if (!(left_norm2 > 0.0L) || !(right_norm2 > 0.0L) ||
      !std::isfinite(left_norm2) || !std::isfinite(right_norm2) ||
      !std::isfinite(inner.real()) || !std::isfinite(inner.imag())) {
    throw std::domain_error(
        "cannot validate a zero-norm or overflowing projected candidate");
  }
  const long double fidelity =
      std::norm(inner) / (left_norm2 * right_norm2);
  if (!std::isfinite(fidelity)) {
    throw std::domain_error("projected candidate fidelity overflowed");
  }
  return static_cast<double>(std::clamp(fidelity, 0.0L, 1.0L));
}

}  // namespace

BudgetedBlockSparseBackend::BudgetedBlockSparseBackend(
    BudgetedBlockSparseConfig config)
    : config_(std::move(config)),
      backend_(config_.backend),
      ledger_(MakeAccuracyContract(config_.accuracy_contract)) {
  ValidateConfiguration(config_);
  stats_.backend_name = std::string(kBackendName);
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  stats_.gate_traces.reserve(config_.backend.gate_trace_reserve);
}

void BudgetedBlockSparseBackend::SetPostExactFailureForTesting(
    bool enabled) noexcept {
  post_exact_failure_for_testing.store(enabled, std::memory_order_relaxed);
}

std::string_view BudgetedBlockSparseBackend::name() const noexcept {
  return kBackendName;
}

Precision BudgetedBlockSparseBackend::precision() const noexcept {
  return config_.backend.precision;
}

std::uint32_t BudgetedBlockSparseBackend::num_qubits() const noexcept {
  return initialized_ ? backend_.num_qubits() : 0U;
}

void BudgetedBlockSparseBackend::Initialize(std::uint32_t num_qubits) {
  BlockSparseBackend next_backend(config_.backend);
  next_backend.Initialize(num_qubits);
  AccuracyLedger next_ledger(
      MakeAccuracyContract(config_.accuracy_contract));
  BackendStats next_stats = MakeInitialStats(next_backend);
  next_stats.gate_traces.reserve(config_.backend.gate_trace_reserve);
  BudgetedApproximationCounters next_counters;
  std::optional<ApproximationTransactionPlan> next_last_plan;

  static_assert(
      std::is_nothrow_move_assignable_v<BlockSparseBackend>);
  static_assert(std::is_nothrow_move_assignable_v<AccuracyLedger>);
  static_assert(std::is_nothrow_move_assignable_v<BackendStats>);
  static_assert(std::is_nothrow_move_assignable_v<
                std::optional<ApproximationTransactionPlan>>);

  backend_ = std::move(next_backend);
  ledger_ = std::move(next_ledger);
  stats_ = std::move(next_stats);
  approximation_counters_ = next_counters;
  last_plan_ = std::move(next_last_plan);
  next_receipt_id_ = 1U;
  next_operation_index_ = 0U;
  initialized_ = true;
  poisoned_ = false;
}

void BudgetedBlockSparseBackend::ImportState(
    std::span<const std::complex<double>> state) {
  RequireUsable("ImportState");

  BlockSparseBackend next_backend(config_.backend);
  next_backend.Initialize(backend_.num_qubits());
  next_backend.ImportState(state);
  AccuracyLedger next_ledger(
      MakeAccuracyContract(config_.accuracy_contract));
  BackendStats next_stats = MakeInitialStats(next_backend);
  next_stats.gate_traces.reserve(config_.backend.gate_trace_reserve);
  BudgetedApproximationCounters next_counters;
  std::optional<ApproximationTransactionPlan> next_last_plan;

  backend_ = std::move(next_backend);
  ledger_ = std::move(next_ledger);
  stats_ = std::move(next_stats);
  approximation_counters_ = next_counters;
  last_plan_ = std::move(next_last_plan);
  next_receipt_id_ = 1U;
  next_operation_index_ = 0U;
}

void BudgetedBlockSparseBackend::ApplyGate(const Gate& gate) {
  RequireUsable("ApplyGate");
  gate.Validate(backend_.num_qubits());

  if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max() ||
      ledger_.semantic_generation() ==
          std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("budgeted backend generation overflow");
  }
  const std::uint64_t maximum_structural_decisions =
      backend_.logical_block_count();
  if (stats_.structural_zero_decisions >
          std::numeric_limits<std::uint64_t>::max() -
              maximum_structural_decisions ||
      stats_.structural_false_zero_events >
          std::numeric_limits<std::uint64_t>::max() -
              maximum_structural_decisions) {
    throw std::overflow_error(
        "budgeted backend structural-zero counter overflow");
  }

  const std::uint64_t next_gate_count = stats_.gates_applied + 1U;
  const bool projection_point =
      (next_gate_count %
       static_cast<std::uint64_t>(config_.approximation_interval)) == 0U;
  const bool approximation_enabled =
      config_.accuracy_contract != AccuracyContractId::kExact;
  if (projection_point && approximation_enabled &&
      (next_receipt_id_ == std::numeric_limits<std::uint64_t>::max() ||
       next_operation_index_ ==
           std::numeric_limits<std::uint64_t>::max())) {
    throw std::overflow_error(
        "budgeted backend receipt or operation counter overflow");
  }
  if (projection_point && approximation_enabled &&
      stats_.representation_conversions ==
          std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error(
        "budgeted backend representation conversion counter overflow");
  }

  // Reserve wrapper telemetry before the exact state can change.
  PrepareGateTraceAppend(stats_);
  const auto start = std::chrono::steady_clock::now();
  backend_.ApplyGate(gate);

  try {
    if (post_exact_failure_for_testing.exchange(
            false, std::memory_order_relaxed)) {
      throw std::runtime_error(
          "injected post-exact budgeted-backend failure");
    }

    const BackendStats& exact_stats = backend_.stats();
    if (exact_stats.gate_traces.empty()) {
      throw std::logic_error(
          "exact backend published a gate without a trace");
    }
    // This copy can allocate because GateTrace owns its gate-name string. It
    // intentionally occurs inside the poisoned transaction region.
    GateTrace trace = exact_stats.gate_traces.back();
    bool representation_conversion = false;
    std::uint64_t current_peak_bytes = exact_stats.peak_allocated_bytes;

    if (!approximation_enabled) {
      ledger_.CommitExact(ledger_.semantic_generation());
      SaturatingIncrement(approximation_counters_.exact_commits);
      SaturatingIncrement(
          approximation_counters_.exact_contract_commits);
    } else if (!projection_point) {
      ledger_.CommitExact(ledger_.semantic_generation());
      SaturatingIncrement(approximation_counters_.exact_commits);
      SaturatingIncrement(
          approximation_counters_.interval_exact_commits);
    } else {
      const std::vector<std::complex<double>> exact_state =
          backend_.ExportState();
      const PackedBlockPayload payload = PackActiveBlocks(exact_state);
      ApproximationTransactionPlan plan = PlanProjection(
          payload, stats_.gates_applied, next_operation_index_);
      ++next_operation_index_;

      if (plan.receipt.has_value()) {
        const std::vector<std::complex<double>> projected_state =
            BuildProjectedState(exact_state, plan);

        BlockSparseBackend candidate(config_.backend);
        candidate.Initialize(backend_.num_qubits());
        candidate.ImportState(projected_state);
        const std::vector<std::complex<double>> candidate_state =
            candidate.ExportState();
        const double local_fidelity =
            NormalizedSquaredFidelity(exact_state, candidate_state);
        const double validation_slack =
            256.0 * std::numeric_limits<double>::epsilon();
        if (local_fidelity + validation_slack <
            plan.receipt->debit.local_fidelity_squared_lower) {
          throw std::logic_error(
              "candidate projection violates its prepared receipt");
        }

        std::optional<ApproximationTransactionPlan> next_last_plan(
            std::move(plan));
        const ApproximationReceipt receipt =
            *next_last_plan->receipt;
        const std::uint64_t candidate_peak =
            candidate.stats().peak_allocated_bytes;

        // CommitPrepared is allocation-free. Once it succeeds, the backend
        // move is statically noexcept, so state and receipt publish together.
        if (!ledger_.CommitPrepared(receipt)) {
          throw std::logic_error(
              "prepared approximation receipt could not commit");
        }
        backend_ = std::move(candidate);
        representation_conversion = true;
        current_peak_bytes =
            std::max(current_peak_bytes, candidate_peak);
        ++next_receipt_id_;
        last_plan_ = std::move(next_last_plan);
        AccountPlan(*last_plan_);
        SaturatingIncrement(
            approximation_counters_.approximation_commits);
        SaturatingIncrement(
            approximation_counters_.candidate_rebuilds);
      } else {
        std::optional<ApproximationTransactionPlan> next_last_plan(
            std::move(plan));
        ledger_.CommitExact(ledger_.semantic_generation());
        last_plan_ = std::move(next_last_plan);
        AccountPlan(*last_plan_);
        SaturatingIncrement(approximation_counters_.exact_commits);
        SaturatingIncrement(
            approximation_counters_.no_prune_exact_commits);
      }
    }

    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ns =
        std::chrono::duration<double, std::nano>(end - start).count();
    PublishGateStats(std::move(trace), elapsed_ns, current_peak_bytes,
                     representation_conversion);
  } catch (...) {
    ledger_.CancelPrepared();
    MarkPoisoned();
    throw;
  }
}

void BudgetedBlockSparseBackend::Finalize() {
  RequireUsable("Finalize");
  try {
    backend_.Finalize();
  } catch (...) {
    MarkPoisoned();
    throw;
  }
}

std::complex<double> BudgetedBlockSparseBackend::Amplitude(
    std::uint64_t index) const {
  RequireUsable("Amplitude");
  return backend_.Amplitude(index);
}

std::vector<std::complex<double>>
BudgetedBlockSparseBackend::ExportState() const {
  RequireUsable("ExportState");
  return backend_.ExportState();
}

std::vector<std::uint64_t> BudgetedBlockSparseBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  RequireUsable("Sample");
  return backend_.Sample(count, seed);
}

const BackendStats& BudgetedBlockSparseBackend::stats() const noexcept {
  return stats_;
}

const AccuracyLedger& BudgetedBlockSparseBackend::ledger() const noexcept {
  return ledger_;
}

const std::optional<ApproximationTransactionPlan>&
BudgetedBlockSparseBackend::last_plan() const noexcept {
  return last_plan_;
}

const BudgetedApproximationCounters&
BudgetedBlockSparseBackend::approximation_counters() const noexcept {
  return approximation_counters_;
}

bool BudgetedBlockSparseBackend::poisoned() const noexcept {
  return poisoned_;
}

std::uint64_t
BudgetedBlockSparseBackend::active_block_count() const noexcept {
  return initialized_ ? backend_.active_block_count() : 0U;
}

std::uint64_t
BudgetedBlockSparseBackend::logical_block_count() const noexcept {
  return initialized_ ? backend_.logical_block_count() : 0U;
}

std::uint64_t BudgetedBlockSparseBackend::block_size() const noexcept {
  return initialized_ ? backend_.block_size() : 0U;
}

void BudgetedBlockSparseBackend::RequireUsable(
    std::string_view operation) const {
  if (!initialized_) {
    throw std::logic_error("Initialize must be called before " +
                           std::string(operation));
  }
  if (poisoned_) {
    throw std::logic_error(
        "budgeted backend is poisoned; Initialize is required before " +
        std::string(operation));
  }
}

BudgetedBlockSparseBackend::PackedBlockPayload
BudgetedBlockSparseBackend::PackActiveBlocks(
    std::span<const std::complex<double>> state) const {
  const std::uint64_t raw_block_size = backend_.block_size();
  if (raw_block_size == 0U ||
      raw_block_size >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
    throw std::logic_error("exact backend reported an invalid block size");
  }
  const std::size_t packed_block_size =
      static_cast<std::size_t>(raw_block_size);
  if ((state.size() % packed_block_size) != 0U) {
    throw std::logic_error(
        "exported exact state is not block aligned");
  }

  PackedBlockPayload payload;
  const std::size_t logical_blocks = state.size() / packed_block_size;
  const std::uint64_t raw_active_blocks =
      backend_.active_block_count();
  if (raw_active_blocks >
      static_cast<std::uint64_t>(
          payload.logical_block_ids.max_size())) {
    throw std::length_error(
        "active block count exceeds payload vector capacity");
  }
  const std::size_t active_blocks =
      static_cast<std::size_t>(raw_active_blocks);
  if (active_blocks >
      payload.amplitudes.max_size() / packed_block_size) {
    throw std::length_error(
        "active block payload exceeds vector capacity");
  }
  payload.logical_block_ids.reserve(active_blocks);
  payload.amplitudes.reserve(active_blocks * packed_block_size);

  for (std::size_t logical_block = 0U;
       logical_block < logical_blocks; ++logical_block) {
    const std::size_t begin = logical_block * packed_block_size;
    bool active = false;
    for (std::size_t offset = 0U; offset < packed_block_size; ++offset) {
      active = active || !IsExactZero(state[begin + offset]);
    }
    if (!active) {
      continue;
    }
    payload.logical_block_ids.push_back(
        static_cast<std::uint64_t>(logical_block));
    payload.amplitudes.insert(
        payload.amplitudes.end(), state.begin() +
                                      static_cast<std::ptrdiff_t>(begin),
        state.begin() + static_cast<std::ptrdiff_t>(
                            begin + packed_block_size));
  }
  if (payload.logical_block_ids.size() !=
      active_blocks) {
    throw std::logic_error(
        "export-derived active block count disagrees with exact backend");
  }
  return payload;
}

ApproximationTransactionPlan
BudgetedBlockSparseBackend::PlanProjection(
    const PackedBlockPayload& payload, std::uint64_t gate_index,
    std::uint64_t operation_index) {
  const ApproximationPlanContext context{
      next_receipt_id_,
      gate_index,
      operation_index,
      ledger_.semantic_generation(),
      config_.policy_digest,
  };
  const std::size_t packed_block_size =
      static_cast<std::size_t>(backend_.block_size());
  switch (config_.policy_kind) {
    case BudgetedBlockPolicyKind::kRetainedMass:
      return PlanRetainedMass(
          payload.logical_block_ids, payload.amplitudes,
          packed_block_size, config_.retained_mass, context, ledger_);
    case BudgetedBlockPolicyKind::kBlockL2Threshold:
      return PlanBlockL2Threshold(
          payload.logical_block_ids, payload.amplitudes,
          packed_block_size, config_.block_l2_threshold, context, ledger_);
  }
  throw std::logic_error("unknown budgeted block policy kind");
}

std::vector<std::complex<double>>
BudgetedBlockSparseBackend::BuildProjectedState(
    std::span<const std::complex<double>> exact_state,
    const ApproximationTransactionPlan& plan) const {
  if (!plan.receipt.has_value() ||
      plan.approximately_deleted_logical_block_ids.empty() ||
      !(plan.retained_norm2 > 0.0L) ||
      !std::isfinite(plan.retained_norm2)) {
    throw std::logic_error(
        "cannot materialize an invalid approximation plan");
  }

  std::vector<std::complex<double>> projected(
      exact_state.begin(), exact_state.end());
  const std::uint64_t raw_block_size = backend_.block_size();
  const std::size_t projected_block_size =
      static_cast<std::size_t>(raw_block_size);
  for (const std::uint64_t logical_block :
       plan.deleted_logical_block_ids) {
    if (logical_block >
        std::numeric_limits<std::uint64_t>::max() / raw_block_size) {
      throw std::overflow_error("deleted logical block offset overflow");
    }
    const std::uint64_t raw_begin = logical_block * raw_block_size;
    if (raw_begin >
        static_cast<std::uint64_t>(projected.size()) ||
        raw_block_size >
            static_cast<std::uint64_t>(projected.size()) - raw_begin) {
      throw std::logic_error(
          "approximation plan deletes an out-of-range block");
    }
    const std::size_t begin = static_cast<std::size_t>(raw_begin);
    std::fill_n(projected.begin() +
                    static_cast<std::ptrdiff_t>(begin),
                projected_block_size, std::complex<double>{});
  }

  const long double scale = 1.0L / std::sqrt(plan.retained_norm2);
  if (!std::isfinite(scale) || !(scale > 0.0L)) {
    throw std::domain_error(
        "projected state normalization factor is invalid");
  }
  for (std::complex<double>& value : projected) {
    if (IsExactZero(value)) {
      value = {};
      continue;
    }
    if (!std::isfinite(value.real()) ||
        !std::isfinite(value.imag())) {
      throw std::domain_error(
          "non-finite amplitude reached projection publication");
    }
    const long double real =
        static_cast<long double>(value.real()) * scale;
    const long double imaginary =
        static_cast<long double>(value.imag()) * scale;
    if (!std::isfinite(real) || !std::isfinite(imaginary) ||
        std::fabs(real) >
            static_cast<long double>(
                std::numeric_limits<double>::max()) ||
        std::fabs(imaginary) >
            static_cast<long double>(
                std::numeric_limits<double>::max())) {
      throw std::overflow_error(
          "renormalized projected amplitude is not representable");
    }
    value = {static_cast<double>(real),
             static_cast<double>(imaginary)};
  }
  return projected;
}

void BudgetedBlockSparseBackend::PublishGateStats(
    GateTrace trace, double elapsed_ns,
    std::uint64_t current_peak_bytes,
    bool representation_conversion) noexcept {
  static_assert(std::is_nothrow_move_constructible_v<GateTrace>);
  trace.gate_index = stats_.gate_traces.size();
  trace.elapsed_ns = elapsed_ns;
  trace.active_blocks = backend_.active_block_count();
  if (representation_conversion) {
    // Candidate ImportState starts a fresh exact backend, so its peak equals
    // the current fully reconstructed resident representation.
    trace.allocated_bytes = backend_.stats().peak_allocated_bytes;
  }
  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, current_peak_bytes);
  stats_.structural_zero_decisions +=
      trace.structural_zero_decisions;
  stats_.structural_false_zero_events +=
      trace.structural_false_zero_events;
  ++stats_.gates_applied;
  if (representation_conversion) {
    ++stats_.representation_conversions;
  }
  stats_.total_elapsed_ns += elapsed_ns;
  stats_.gate_traces.push_back(std::move(trace));
}

void BudgetedBlockSparseBackend::AccountPlan(
    const ApproximationTransactionPlan& plan) noexcept {
  SaturatingIncrement(approximation_counters_.policy_attempts);
  SaturatingAdd(
      static_cast<std::uint64_t>(
          plan.approximately_deleted_logical_block_ids.size()),
      approximation_counters_.approximately_deleted_blocks);
  switch (plan.status) {
    case ApproximationPlanStatus::kNoOp:
    case ApproximationPlanStatus::kExactZeroDeletion:
    case ApproximationPlanStatus::kApproximationPrepared:
      break;
    case ApproximationPlanStatus::kExactContractFallback:
      SaturatingIncrement(
          approximation_counters_.exact_contract_fallbacks);
      break;
    case ApproximationPlanStatus::kPolicyFallback:
      SaturatingIncrement(
          approximation_counters_.policy_fallbacks);
      break;
    case ApproximationPlanStatus::kBudgetFallback:
      SaturatingIncrement(
          approximation_counters_.budget_fallbacks);
      break;
    case ApproximationPlanStatus::kNonFiniteFallback:
      SaturatingIncrement(
          approximation_counters_.nonfinite_fallbacks);
      break;
    case ApproximationPlanStatus::kArithmeticOverflowFallback:
      SaturatingIncrement(
          approximation_counters_.arithmetic_overflow_fallbacks);
      break;
    case ApproximationPlanStatus::kZeroNormFallback:
      SaturatingIncrement(
          approximation_counters_.zero_norm_fallbacks);
      break;
  }
}

void BudgetedBlockSparseBackend::MarkPoisoned() noexcept {
  poisoned_ = true;
  SaturatingIncrement(
      approximation_counters_.poisoned_failures);
}

}  // namespace sparseq
