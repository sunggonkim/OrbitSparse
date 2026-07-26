#include "sparseq/approximation_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

[[nodiscard]] bool IsDiagonalMatrix(const Gate& gate) noexcept {
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    return false;
  }
  const std::size_t dimension =
      std::size_t{1} << gate.targets.size();
  if (gate.matrix.size() != dimension * dimension) {
    return false;
  }
  for (std::size_t row = 0U; row < dimension; ++row) {
    for (std::size_t column = 0U; column < dimension; ++column) {
      if (row != column &&
          gate.matrix[row * dimension + column] !=
              std::complex<double>{0.0, 0.0}) {
        return false;
      }
    }
  }
  return true;
}

struct MonomialBlockEvolution {
  bool is_monomial{};
  bool block_deterministic{};
  bool block_ids_identity{};
};

[[nodiscard]] MonomialBlockEvolution AnalyzeMonomialBlockEvolution(
    const Gate& gate, std::uint32_t block_bits) noexcept {
  MonomialBlockEvolution result;
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    return result;
  }
  const std::uint32_t dimension =
      1U << static_cast<std::uint32_t>(gate.targets.size());
  if (gate.matrix.size() !=
      static_cast<std::size_t>(dimension * dimension)) {
    return result;
  }

  std::array<std::uint32_t, 4U> output_rows{};
  std::array<bool, 4U> occupied_rows{};
  for (std::uint32_t column = 0U; column < dimension; ++column) {
    std::uint32_t nonzero_count = 0U;
    for (std::uint32_t row = 0U; row < dimension; ++row) {
      const std::complex<double> value =
          gate.matrix[static_cast<std::size_t>(
              row * dimension + column)];
      if (value == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      if (occupied_rows[row]) {
        return result;
      }
      output_rows[column] = row;
      occupied_rows[row] = true;
      ++nonzero_count;
    }
    if (nonzero_count != 1U) {
      return result;
    }
  }
  result.is_monomial = true;

  std::array<int, 4U> output_signature_for_input{
      -1, -1, -1, -1};
  bool external_identity = true;
  bool output_independent_of_internal_targets = true;
  for (std::uint32_t column = 0U; column < dimension; ++column) {
    std::uint32_t input_signature = 0U;
    std::uint32_t output_signature = 0U;
    for (std::uint32_t target_index = 0U;
         target_index <
         static_cast<std::uint32_t>(gate.targets.size());
         ++target_index) {
      if (gate.targets[target_index] < block_bits) {
        continue;
      }
      if ((column & (1U << target_index)) != 0U) {
        input_signature |= 1U << target_index;
      }
      if ((output_rows[column] & (1U << target_index)) != 0U) {
        output_signature |= 1U << target_index;
      }
    }
    external_identity =
        external_identity &&
        input_signature == output_signature;
    int& observed = output_signature_for_input[input_signature];
    if (observed == -1) {
      observed = static_cast<int>(output_signature);
    } else if (observed != static_cast<int>(output_signature)) {
      output_independent_of_internal_targets = false;
    }
  }

  const bool has_internal_control = std::any_of(
      gate.controls.begin(), gate.controls.end(),
      [block_bits](const Control& control) {
        return control.qubit < block_bits;
      });
  result.block_ids_identity = external_identity;
  result.block_deterministic =
      output_independent_of_internal_targets &&
      (!has_internal_control || external_identity);
  return result;
}

[[nodiscard]] bool IsSignedMonomial(const Gate& gate) noexcept {
  return GateAlgebraClass(gate) ==
         std::string_view{"signed_monomial"};
}

enum class PolicyKind {
  kL2Threshold,
  kRetainedMass,
};

struct PlanningPolicy {
  PolicyKind kind{PolicyKind::kL2Threshold};
  long double maximum_block_l2_norm{};
  double minimum_retained_mass_fraction{1.0};
};

struct ScaledSumSquares {
  long double scale{};
  long double scaled_sum{};
  bool nonzero{};
};

[[nodiscard]] double RoundUpToDouble(long double value) {
  if (!std::isfinite(value) || value < 0.0L ||
      value > static_cast<long double>(std::numeric_limits<double>::max())) {
    throw std::overflow_error("mass bound cannot be represented as double");
  }
  double rounded = static_cast<double>(value);
  if (static_cast<long double>(rounded) < value) {
    rounded =
        std::nextafter(rounded, std::numeric_limits<double>::infinity());
  }
  return rounded;
}

[[nodiscard]] bool AddComponent(long double magnitude,
                                ScaledSumSquares& sum) noexcept {
  if (magnitude == 0.0L) {
    return true;
  }
  sum.nonzero = true;
  if (sum.scale < magnitude) {
    const long double ratio =
        sum.scale == 0.0L ? 0.0L : sum.scale / magnitude;
    sum.scaled_sum = 1.0L + sum.scaled_sum * ratio * ratio;
    sum.scale = magnitude;
  } else {
    const long double ratio = magnitude / sum.scale;
    sum.scaled_sum += ratio * ratio;
  }
  return std::isfinite(sum.scaled_sum);
}

[[nodiscard]] bool MaterializeNorm2(const ScaledSumSquares& sum,
                                    long double& norm2) noexcept {
  if (!sum.nonzero) {
    norm2 = 0.0L;
    return true;
  }
  const long double square = sum.scale * sum.scale;
  norm2 = square * sum.scaled_sum;
  return std::isfinite(square) && std::isfinite(norm2) && norm2 > 0.0L;
}

void ValidateShape(std::span<const std::uint64_t> logical_block_ids,
                   std::span<const std::complex<double>> block_payloads,
                   std::size_t block_size) {
  if (block_size == 0U) {
    throw std::invalid_argument("approximation block size must be positive");
  }
  if (logical_block_ids.size() >
      std::numeric_limits<std::size_t>::max() / block_size) {
    throw std::overflow_error("approximation payload dimension overflow");
  }
  const std::size_t expected = logical_block_ids.size() * block_size;
  if (expected != block_payloads.size()) {
    throw std::invalid_argument(
        "flat approximation payload has the wrong dimension");
  }

  std::unordered_set<std::uint64_t> unique_ids;
  unique_ids.reserve(logical_block_ids.size());
  for (const std::uint64_t logical_id : logical_block_ids) {
    if (!unique_ids.insert(logical_id).second) {
      throw std::invalid_argument(
          "approximation input contains duplicate logical block IDs");
    }
  }
}

void ValidateTransaction(const ApproximationPlanContext& context,
                         const AccuracyLedger& ledger) {
  if (ledger.has_prepared_receipt()) {
    throw std::logic_error(
        "cannot plan while another approximation receipt is prepared");
  }
  if (context.expected_semantic_generation !=
      ledger.semantic_generation()) {
    throw std::invalid_argument(
        "approximation planner semantic generation is stale");
  }
}

[[nodiscard]] bool MeasureBlocks(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, ApproximationTransactionPlan& plan,
    bool& arithmetic_overflow) {
  plan.measured_blocks.reserve(logical_block_ids.size());
  bool all_finite = true;
  arithmetic_overflow = false;

  for (std::size_t block = 0U; block < logical_block_ids.size(); ++block) {
    ScaledSumSquares norm;
    bool block_finite = true;
    const std::size_t begin = block * block_size;
    for (std::size_t offset = 0U; offset < block_size; ++offset) {
      const std::complex<double>& value = block_payloads[begin + offset];
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        block_finite = false;
        all_finite = false;
        continue;
      }
      const long double real =
          std::fabs(static_cast<long double>(value.real()));
      const long double imag =
          std::fabs(static_cast<long double>(value.imag()));
      if (!AddComponent(real, norm) || !AddComponent(imag, norm)) {
        arithmetic_overflow = true;
      }
    }

    long double norm2 = 0.0L;
    if (block_finite && !MaterializeNorm2(norm, norm2)) {
      arithmetic_overflow = true;
    }
    plan.measured_blocks.push_back(
        {logical_block_ids[block], block, norm2,
         block_finite && !norm.nonzero});
  }
  return all_finite;
}

void CanonicalizeMeasurements(ApproximationTransactionPlan& plan) {
  std::sort(
      plan.measured_blocks.begin(), plan.measured_blocks.end(),
      [](const BlockMassMeasurement& left,
         const BlockMassMeasurement& right) {
        if (left.norm2 != right.norm2) {
          return left.norm2 < right.norm2;
        }
        return left.logical_block_id < right.logical_block_id;
      });
}

void KeepEverything(ApproximationTransactionPlan& plan) {
  plan.deleted_logical_block_ids.clear();
  plan.approximately_deleted_logical_block_ids.clear();
  plan.kept_logical_block_ids.clear();
  plan.kept_logical_block_ids.reserve(plan.measured_blocks.size());
  for (const BlockMassMeasurement& block : plan.measured_blocks) {
    plan.kept_logical_block_ids.push_back(block.logical_block_id);
  }
  plan.removed_norm2 = 0.0L;
  plan.retained_norm2 = plan.candidate_pre_norm2;
  plan.removed_mass_fraction_upper = 0.0;
  plan.receipt.reset();
}

void PublishSelection(const std::vector<unsigned char>& delete_block,
                      ApproximationTransactionPlan& plan) {
  plan.deleted_logical_block_ids.clear();
  plan.approximately_deleted_logical_block_ids.clear();
  plan.kept_logical_block_ids.clear();
  plan.deleted_logical_block_ids.reserve(plan.measured_blocks.size());
  plan.approximately_deleted_logical_block_ids.reserve(
      plan.measured_blocks.size());
  plan.kept_logical_block_ids.reserve(plan.measured_blocks.size());

  for (std::size_t index = 0U; index < plan.measured_blocks.size(); ++index) {
    const BlockMassMeasurement& block = plan.measured_blocks[index];
    if (delete_block[index] != 0U) {
      plan.deleted_logical_block_ids.push_back(block.logical_block_id);
      if (!block.exact_zero) {
        plan.approximately_deleted_logical_block_ids.push_back(
            block.logical_block_id);
      }
    } else {
      plan.kept_logical_block_ids.push_back(block.logical_block_id);
    }
  }
}

[[nodiscard]] bool EligibleByPolicy(const BlockMassMeasurement& block,
                                    const PlanningPolicy& policy) {
  if (block.exact_zero) {
    return false;
  }
  if (policy.kind == PolicyKind::kRetainedMass) {
    return true;
  }
  return std::sqrt(block.norm2) <= policy.maximum_block_l2_norm;
}

[[nodiscard]] bool SatisfiesRetainedMass(
    long double removed_norm2, long double total_norm2,
    const PlanningPolicy& policy, double& removed_fraction_upper) {
  const long double fraction = removed_norm2 / total_norm2;
  removed_fraction_upper = RoundUpToDouble(fraction);
  if (removed_fraction_upper <= 0.0 ||
      removed_fraction_upper >= 1.0) {
    return false;
  }
  if (policy.kind != PolicyKind::kRetainedMass) {
    return true;
  }
  const long double retained_lower =
      1.0L - static_cast<long double>(removed_fraction_upper);
  return retained_lower >=
         static_cast<long double>(policy.minimum_retained_mass_fraction);
}

[[nodiscard]] bool SatisfiesLedgerBudget(
    double removed_fraction_upper, const AccuracyLedger& ledger) {
  const ProjectionDebit debit =
      ComputeProjectionDebit(1.0, removed_fraction_upper);
  const long double cumulative =
      static_cast<long double>(ledger.cumulative_debit()) +
      static_cast<long double>(debit.trace_distance_debit_upper);
  const double cumulative_upper = RoundUpToDouble(cumulative);
  return cumulative_upper <= ledger.contract().trace_distance_budget;
}

[[nodiscard]] ApproximationTransactionPlan PlanImpl(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, const PlanningPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger,
    ApproximationMethod method) {
  ValidateShape(logical_block_ids, block_payloads, block_size);
  ValidateTransaction(context, ledger);

  ApproximationTransactionPlan plan;
  plan.method = method;
  plan.semantic_generation = context.expected_semantic_generation;
  plan.block_size = block_size;

  if (logical_block_ids.empty()) {
    return plan;
  }

  bool arithmetic_overflow = false;
  const bool all_finite =
      MeasureBlocks(logical_block_ids, block_payloads, block_size, plan,
                    arithmetic_overflow);
  CanonicalizeMeasurements(plan);

  if (!all_finite) {
    plan.status = ApproximationPlanStatus::kNonFiniteFallback;
    KeepEverything(plan);
    return plan;
  }
  if (arithmetic_overflow) {
    plan.status = ApproximationPlanStatus::kArithmeticOverflowFallback;
    KeepEverything(plan);
    return plan;
  }

  for (const BlockMassMeasurement& block : plan.measured_blocks) {
    plan.candidate_pre_norm2 += block.norm2;
  }
  if (!std::isfinite(plan.candidate_pre_norm2)) {
    plan.status = ApproximationPlanStatus::kArithmeticOverflowFallback;
    KeepEverything(plan);
    return plan;
  }
  if (plan.candidate_pre_norm2 <= 0.0L) {
    plan.status = ApproximationPlanStatus::kZeroNormFallback;
    KeepEverything(plan);
    return plan;
  }

  std::vector<unsigned char> delete_block(plan.measured_blocks.size(), 0U);
  bool deleted_exact_zero = false;
  for (std::size_t index = 0U; index < plan.measured_blocks.size(); ++index) {
    if (plan.measured_blocks[index].exact_zero) {
      delete_block[index] = 1U;
      deleted_exact_zero = true;
    } else if (EligibleByPolicy(plan.measured_blocks[index], policy)) {
      ++plan.eligible_nonzero_block_count;
    }
  }

  if (plan.eligible_nonzero_block_count == 0U) {
    PublishSelection(delete_block, plan);
    plan.retained_norm2 = plan.candidate_pre_norm2;
    plan.status = deleted_exact_zero
                      ? ApproximationPlanStatus::kExactZeroDeletion
                      : ApproximationPlanStatus::kNoOp;
    return plan;
  }

  if (!ledger.contract().deliberate_deletion_allowed) {
    PublishSelection(delete_block, plan);
    plan.retained_norm2 = plan.candidate_pre_norm2;
    plan.status = ApproximationPlanStatus::kExactContractFallback;
    return plan;
  }

  long double selected_norm2 = 0.0L;
  double selected_fraction_upper = 0.0;
  bool policy_limited = false;
  bool budget_limited = false;
  for (std::size_t index = 0U; index < plan.measured_blocks.size(); ++index) {
    const BlockMassMeasurement& block = plan.measured_blocks[index];
    if (!EligibleByPolicy(block, policy)) {
      continue;
    }

    const long double tentative_norm2 = selected_norm2 + block.norm2;
    double tentative_fraction_upper = 0.0;
    if (!SatisfiesRetainedMass(tentative_norm2,
                               plan.candidate_pre_norm2, policy,
                               tentative_fraction_upper)) {
      policy_limited = true;
      break;
    }
    if (!SatisfiesLedgerBudget(tentative_fraction_upper, ledger)) {
      budget_limited = true;
      break;
    }
    delete_block[index] = 1U;
    selected_norm2 = tentative_norm2;
    selected_fraction_upper = tentative_fraction_upper;
  }

  if (selected_norm2 <= 0.0L) {
    PublishSelection(delete_block, plan);
    plan.retained_norm2 = plan.candidate_pre_norm2;
    plan.status = budget_limited
                      ? ApproximationPlanStatus::kBudgetFallback
                      : (policy_limited
                             ? ApproximationPlanStatus::kPolicyFallback
                             : (deleted_exact_zero
                                    ? ApproximationPlanStatus::
                                          kExactZeroDeletion
                                    : ApproximationPlanStatus::kNoOp));
    return plan;
  }

  plan.removed_norm2 = selected_norm2;
  plan.retained_norm2 = plan.candidate_pre_norm2 - selected_norm2;
  plan.removed_mass_fraction_upper = selected_fraction_upper;
  PublishSelection(delete_block, plan);

  const ApproximationProposal proposal{
      context.receipt_id,
      context.gate_index,
      context.operation_index,
      context.expected_semantic_generation,
      ledger.contract().id,
      method,
      1.0,
      selected_fraction_upper,
      context.policy_digest,
  };
  const ProjectionAdmission admission = ledger.PrepareProjection(proposal);
  if (admission.decision != AdmissionDecision::kAdmit ||
      !admission.receipt.has_value()) {
    // PrepareProjection did not leave a pending receipt on exact fallback.
    std::fill(delete_block.begin(), delete_block.end(), 0U);
    for (std::size_t index = 0U; index < plan.measured_blocks.size();
         ++index) {
      if (plan.measured_blocks[index].exact_zero) {
        delete_block[index] = 1U;
      }
    }
    PublishSelection(delete_block, plan);
    plan.removed_norm2 = 0.0L;
    plan.retained_norm2 = plan.candidate_pre_norm2;
    plan.removed_mass_fraction_upper = 0.0;
    plan.status = ApproximationPlanStatus::kBudgetFallback;
    return plan;
  }

  plan.receipt = admission.receipt;
  plan.status = ApproximationPlanStatus::kApproximationPrepared;
  return plan;
}

[[nodiscard]] AmplitudeApproximationTransactionPlan
ConvertAmplitudePlan(ApproximationTransactionPlan source,
                     AccuracyLedger& ledger) {
  const bool prepared_receipt = source.receipt.has_value();
  try {
    if (source.block_size != 1U ||
        source.method != ApproximationMethod::kAmplitudeRetainedMass) {
      throw std::logic_error(
          "amplitude planner produced an incompatible transaction");
    }

    AmplitudeApproximationTransactionPlan result;
    result.status = source.status;
    result.method = source.method;
    result.semantic_generation = source.semantic_generation;
    result.candidate_pre_norm2 = source.candidate_pre_norm2;
    result.removed_norm2 = source.removed_norm2;
    result.retained_norm2 = source.retained_norm2;
    result.removed_mass_fraction_upper =
        source.removed_mass_fraction_upper;
    result.eligible_nonzero_amplitude_count =
        source.eligible_nonzero_block_count;

    result.measured_amplitudes.reserve(source.measured_blocks.size());
    for (const BlockMassMeasurement& measurement :
         source.measured_blocks) {
      result.measured_amplitudes.push_back(
          {measurement.logical_block_id,
           measurement.input_block_index,
           measurement.norm2,
           measurement.exact_zero});
    }
    result.deleted_basis_indices =
        std::move(source.deleted_logical_block_ids);
    result.approximately_deleted_basis_indices =
        std::move(source.approximately_deleted_logical_block_ids);
    result.kept_basis_indices =
        std::move(source.kept_logical_block_ids);
    result.receipt = std::move(source.receipt);
    return result;
  } catch (...) {
    if (prepared_receipt) {
      ledger.CancelPrepared();
    }
    throw;
  }
}

}  // namespace

const char* ToString(BlockMassEvolution evolution) noexcept {
  switch (evolution) {
    case BlockMassEvolution::kPreserveIds:
      return "preserve_ids";
    case BlockMassEvolution::kPermuteIds:
      return "permute_ids";
    case BlockMassEvolution::kUnknown:
      return "unknown";
  }
  return "unknown";
}

BlockMassEvolution ClassifyBlockMassEvolution(
    const Gate& gate, std::uint32_t block_bits) noexcept {
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    return BlockMassEvolution::kUnknown;
  }
  const bool all_targets_internal = std::all_of(
      gate.targets.begin(), gate.targets.end(),
      [block_bits](std::uint32_t target) {
        return target < block_bits;
      });
  if (all_targets_internal || IsDiagonalMatrix(gate)) {
    return BlockMassEvolution::kPreserveIds;
  }

  const MonomialBlockEvolution monomial =
      AnalyzeMonomialBlockEvolution(gate, block_bits);
  if (!monomial.is_monomial || !monomial.block_deterministic) {
    return BlockMassEvolution::kUnknown;
  }
  return monomial.block_ids_identity
             ? BlockMassEvolution::kPreserveIds
             : BlockMassEvolution::kPermuteIds;
}

std::vector<ProjectionOpportunityHint>
PlanMassEpochProjectionOpportunities(
    const Circuit& circuit, std::uint32_t block_bits) {
  circuit.Validate();
  if (block_bits > circuit.num_qubits) {
    throw std::invalid_argument(
        "block_bits exceeds the circuit qubit count");
  }

  std::vector<BlockMassEvolution> evolution;
  evolution.reserve(circuit.gates.size());
  for (const Gate& gate : circuit.gates) {
    evolution.push_back(
        ClassifyBlockMassEvolution(gate, block_bits));
  }

  std::vector<ProjectionOpportunityHint> opportunities;
  const auto append_opportunity =
      [&](std::size_t gate_index, std::size_t stable_begin,
          std::size_t epoch_end) {
    std::uint64_t future_payload_gates = 0U;
    for (std::size_t future = stable_begin;
         future < epoch_end; ++future) {
      if (!IsSignedMonomial(circuit.gates[future])) {
        if (future_payload_gates ==
            std::numeric_limits<std::uint64_t>::max()) {
          throw std::overflow_error(
              "projection epoch payload-gate count overflow");
        }
        ++future_payload_gates;
      }
    }
    opportunities.push_back(
        {gate_index, epoch_end, future_payload_gates,
         GateSemanticDigest(circuit.gates[gate_index])});
  };

  std::size_t cursor = 0U;
  if (!circuit.gates.empty() &&
      evolution.front() != BlockMassEvolution::kUnknown) {
    std::size_t epoch_end = 1U;
    while (epoch_end < circuit.gates.size() &&
           evolution[epoch_end] != BlockMassEvolution::kUnknown) {
      ++epoch_end;
    }
    append_opportunity(0U, 1U, epoch_end);
    cursor = epoch_end;
  }
  while (cursor < circuit.gates.size()) {
    if (evolution[cursor] != BlockMassEvolution::kUnknown) {
      throw std::logic_error(
          "projection epoch planner lost its boundary invariant");
    }
    std::size_t epoch_end = cursor + 1U;
    while (epoch_end < circuit.gates.size() &&
           evolution[epoch_end] != BlockMassEvolution::kUnknown) {
      ++epoch_end;
    }
    append_opportunity(cursor, cursor + 1U, epoch_end);
    cursor = epoch_end;
  }
  return opportunities;
}

const char* ToString(ApproximationPlanStatus status) noexcept {
  switch (status) {
    case ApproximationPlanStatus::kNoOp:
      return "no_op";
    case ApproximationPlanStatus::kExactZeroDeletion:
      return "exact_zero_deletion";
    case ApproximationPlanStatus::kApproximationPrepared:
      return "approximation_prepared";
    case ApproximationPlanStatus::kExactContractFallback:
      return "exact_contract_fallback";
    case ApproximationPlanStatus::kPolicyFallback:
      return "policy_fallback";
    case ApproximationPlanStatus::kBudgetFallback:
      return "budget_fallback";
    case ApproximationPlanStatus::kNonFiniteFallback:
      return "nonfinite_fallback";
    case ApproximationPlanStatus::kArithmeticOverflowFallback:
      return "arithmetic_overflow_fallback";
    case ApproximationPlanStatus::kZeroNormFallback:
      return "zero_norm_fallback";
  }
  return "unknown";
}

ApproximationTransactionPlan PlanBlockL2Threshold(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, const BlockL2ThresholdPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger) {
  if (!std::isfinite(policy.maximum_block_l2_norm) ||
      policy.maximum_block_l2_norm < 0.0L) {
    throw std::invalid_argument(
        "block L2 threshold must be finite and nonnegative");
  }
  return PlanImpl(logical_block_ids, block_payloads, block_size,
                  {PolicyKind::kL2Threshold,
                   policy.maximum_block_l2_norm, 1.0},
                  context, ledger, ApproximationMethod::kBlockNorm);
}

ApproximationTransactionPlan PlanRetainedMass(
    std::span<const std::uint64_t> logical_block_ids,
    std::span<const std::complex<double>> block_payloads,
    std::size_t block_size, const RetainedMassPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger) {
  if (!std::isfinite(policy.minimum_retained_mass_fraction) ||
      policy.minimum_retained_mass_fraction < 0.0 ||
      policy.minimum_retained_mass_fraction > 1.0) {
    throw std::invalid_argument(
        "minimum retained mass fraction must be finite and in [0, 1]");
  }
  return PlanImpl(logical_block_ids, block_payloads, block_size,
                  {PolicyKind::kRetainedMass, 0.0L,
                   policy.minimum_retained_mass_fraction},
                  context, ledger,
                  ApproximationMethod::kBlockRetainedMass);
}

AmplitudeApproximationTransactionPlan PlanAmplitudeRetainedMass(
    std::span<const std::uint64_t> basis_indices,
    std::span<const std::complex<double>> amplitudes,
    const RetainedMassPolicy& policy,
    const ApproximationPlanContext& context, AccuracyLedger& ledger) {
  if (!std::isfinite(policy.minimum_retained_mass_fraction) ||
      policy.minimum_retained_mass_fraction < 0.0 ||
      policy.minimum_retained_mass_fraction > 1.0) {
    throw std::invalid_argument(
        "minimum retained mass fraction must be finite and in [0, 1]");
  }
  ApproximationTransactionPlan plan = PlanImpl(
      basis_indices, amplitudes, 1U,
      {PolicyKind::kRetainedMass, 0.0L,
       policy.minimum_retained_mass_fraction},
      context, ledger,
      ApproximationMethod::kAmplitudeRetainedMass);
  return ConvertAmplitudePlan(std::move(plan), ledger);
}

}  // namespace sparseq
