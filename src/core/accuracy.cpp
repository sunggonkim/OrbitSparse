#include "sparseq/accuracy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sparseq {
namespace {

constexpr std::uint64_t kTargetDenominator = 10000U;
constexpr double kF9999TraceDistanceBudget = 0x1.47ae147ae147ap-7;
constexpr double kF99TraceDistanceBudget = 0x1.9999999999999p-4;
constexpr double kF95TraceDistanceBudget = 0x1.c9f25c5bfedd9p-3;
constexpr double kF90TraceDistanceBudget = 0x1.43d136248490ep-2;

static_assert(std::numeric_limits<double>::is_iec559,
              "trace-v2 requires IEEE-754 binary64 arithmetic");

// Each helper moves one representable value in the conservative direction.
// This remains outward even when the ambient IEEE-754 rounding mode is not
// round-to-nearest: the exact result lies between the two adjacent values.
[[nodiscard]] double DivideUp(double numerator, double denominator) {
  const double nearest = numerator / denominator;
  if (!std::isfinite(nearest) || nearest < 0.0) {
    throw std::invalid_argument("accuracy bound must be finite and nonnegative");
  }
  return std::nextafter(nearest, std::numeric_limits<double>::infinity());
}

[[nodiscard]] double SqrtUp(double value) {
  const double nearest = std::sqrt(value);
  if (!std::isfinite(nearest) || nearest < 0.0) {
    throw std::invalid_argument("accuracy bound must be finite and nonnegative");
  }
  if (nearest == 0.0) {
    return 0.0;
  }
  return std::nextafter(nearest, std::numeric_limits<double>::infinity());
}

[[nodiscard]] double OneMinusDown(double value_upper) noexcept {
  if (value_upper >= 1.0) {
    return 0.0;
  }
  const double nearest = 1.0 - value_upper;
  return nearest == 0.0 ? 0.0 : std::nextafter(nearest, 0.0);
}

[[nodiscard]] double SqrtDown(double value_lower) noexcept {
  const double nearest = std::sqrt(value_lower);
  return nearest == 0.0 ? 0.0 : std::nextafter(nearest, 0.0);
}

[[nodiscard]] double AddUp(double left_upper, double right_upper) {
  if (left_upper == 0.0) {
    return right_upper;
  }
  if (right_upper == 0.0) {
    return left_upper;
  }
  const double nearest = left_upper + right_upper;
  if (!std::isfinite(nearest) || nearest < 0.0) {
    throw std::overflow_error("cumulative accuracy bound overflow");
  }
  return std::nextafter(nearest, std::numeric_limits<double>::infinity());
}

[[nodiscard]] bool SameReceipt(const ApproximationReceipt& left,
                               const ApproximationReceipt& right) noexcept {
  return left.schema_version == right.schema_version &&
         left.receipt_id == right.receipt_id &&
         left.gate_index == right.gate_index &&
         left.operation_index == right.operation_index &&
         left.pre_semantic_generation == right.pre_semantic_generation &&
         left.post_semantic_generation == right.post_semantic_generation &&
         left.contract_id == right.contract_id &&
         left.method == right.method &&
         left.debit.candidate_pre_norm2_lower ==
             right.debit.candidate_pre_norm2_lower &&
         left.debit.removed_norm2_upper ==
             right.debit.removed_norm2_upper &&
         left.debit.removed_mass_fraction_upper ==
             right.debit.removed_mass_fraction_upper &&
         left.debit.local_overlap_abs_lower ==
             right.debit.local_overlap_abs_lower &&
         left.debit.local_fidelity_squared_lower ==
             right.debit.local_fidelity_squared_lower &&
         left.debit.trace_distance_debit_upper ==
             right.debit.trace_distance_debit_upper &&
         left.cumulative_debit_before == right.cumulative_debit_before &&
         left.cumulative_debit_after == right.cumulative_debit_after &&
         left.policy_digest == right.policy_digest;
}

[[nodiscard]] constexpr double TargetAsDouble(std::uint64_t numerator) {
  return static_cast<double>(numerator) /
         static_cast<double>(kTargetDenominator);
}

}  // namespace

double NormalizeMeasuredSquaredFidelity(double value) {
  if (!std::isfinite(value)) {
    throw std::domain_error(
        "measured squared fidelity must be finite");
  }
  if (value < -kMeasuredSquaredFidelityBoundarySlack ||
      value > 1.0 + kMeasuredSquaredFidelityBoundarySlack) {
    throw std::domain_error(
        "measured squared fidelity exceeds the registered finite "
        "roundoff envelope around [0, 1]");
  }
  if (value <= 0.0) {
    return 0.0;
  }
  if (value >= 1.0) {
    return 1.0;
  }
  return value;
}

AccuracyContract MakeAccuracyContract(AccuracyContractId id) {
  switch (id) {
    case AccuracyContractId::kExact:
      return {id, 1.0, kTargetDenominator, kTargetDenominator, 0.0, false};
    case AccuracyContractId::kF9999:
      return {id,
              TargetAsDouble(9999U),
              9999U,
              kTargetDenominator,
              kF9999TraceDistanceBudget,
              true};
    case AccuracyContractId::kF99:
      return {id,
              TargetAsDouble(9900U),
              9900U,
              kTargetDenominator,
              kF99TraceDistanceBudget,
              true};
    case AccuracyContractId::kF95:
      return {id,
              TargetAsDouble(9500U),
              9500U,
              kTargetDenominator,
              kF95TraceDistanceBudget,
              true};
    case AccuracyContractId::kF90:
      return {id,
              TargetAsDouble(9000U),
              9000U,
              kTargetDenominator,
              kF90TraceDistanceBudget,
              true};
  }
  throw std::invalid_argument("unknown accuracy contract");
}

AccuracyContract ParseAccuracyContract(std::string_view value) {
  if (value == "exact") {
    return MakeAccuracyContract(AccuracyContractId::kExact);
  }
  if (value == "f9999") {
    return MakeAccuracyContract(AccuracyContractId::kF9999);
  }
  if (value == "f99") {
    return MakeAccuracyContract(AccuracyContractId::kF99);
  }
  if (value == "f95") {
    return MakeAccuracyContract(AccuracyContractId::kF95);
  }
  if (value == "f90") {
    return MakeAccuracyContract(AccuracyContractId::kF90);
  }
  throw std::invalid_argument("unknown accuracy contract: " +
                              std::string(value));
}

const char* ToString(AccuracyContractId id) noexcept {
  switch (id) {
    case AccuracyContractId::kExact:
      return "exact";
    case AccuracyContractId::kF9999:
      return "f9999";
    case AccuracyContractId::kF99:
      return "f99";
    case AccuracyContractId::kF95:
      return "f95";
    case AccuracyContractId::kF90:
      return "f90";
  }
  return "unknown";
}

const char* ToString(ApproximationMethod method) noexcept {
  switch (method) {
    case ApproximationMethod::kBlockNorm:
      return "block_norm";
    case ApproximationMethod::kBlockRetainedMass:
      return "block_retained_mass";
    case ApproximationMethod::kAmplitudeRetainedMass:
      return "amplitude_retained_mass";
    case ApproximationMethod::kBasisAdaptiveRetainedMass:
      return "basis_adaptive_retained_mass";
    case ApproximationMethod::kLossyCodec:
      return "lossy_codec";
  }
  return "unknown";
}

ProjectionDebit ComputeProjectionDebit(double candidate_pre_norm2_lower,
                                       double removed_norm2_upper) {
  if (!std::isfinite(candidate_pre_norm2_lower) ||
      candidate_pre_norm2_lower <= 0.0) {
    throw std::invalid_argument(
        "candidate pre-projection norm lower bound must be finite and "
        "positive");
  }
  if (!std::isfinite(removed_norm2_upper) || removed_norm2_upper <= 0.0 ||
      removed_norm2_upper >= candidate_pre_norm2_lower) {
    throw std::invalid_argument(
        "removed norm upper bound must be finite, positive, and smaller than "
        "the pre-norm lower bound");
  }

  const double fraction_upper =
      DivideUp(removed_norm2_upper, candidate_pre_norm2_lower);
  const double debit_upper = SqrtUp(fraction_upper);
  const double fidelity_lower = OneMinusDown(fraction_upper);
  const double overlap_lower = SqrtDown(fidelity_lower);
  return {
      candidate_pre_norm2_lower,
      removed_norm2_upper,
      fraction_upper,
      overlap_lower,
      fidelity_lower,
      debit_upper,
  };
}

AccuracyLedger::AccuracyLedger(AccuracyContract contract)
    : contract_(std::move(contract)) {
  const AccuracyContract canonical = MakeAccuracyContract(contract_.id);
  if (contract_.target_fidelity_squared !=
          canonical.target_fidelity_squared ||
      contract_.target_fidelity_squared_numerator !=
          canonical.target_fidelity_squared_numerator ||
      contract_.target_fidelity_squared_denominator !=
          canonical.target_fidelity_squared_denominator ||
      contract_.trace_distance_budget != canonical.trace_distance_budget ||
      contract_.deliberate_deletion_allowed !=
          canonical.deliberate_deletion_allowed) {
    throw std::invalid_argument("accuracy contract is not canonical");
  }
}

const AccuracyContract& AccuracyLedger::contract() const noexcept {
  return contract_;
}

std::uint64_t AccuracyLedger::semantic_generation() const noexcept {
  return semantic_generation_;
}

double AccuracyLedger::cumulative_debit() const noexcept {
  return cumulative_debit_;
}

const std::vector<ApproximationReceipt>& AccuracyLedger::receipts() const
    noexcept {
  return receipts_;
}

bool AccuracyLedger::has_prepared_receipt() const noexcept {
  return prepared_.has_value();
}

ProjectionAdmission AccuracyLedger::PrepareProjection(
    const ApproximationProposal& proposal) {
  if (!contract_.deliberate_deletion_allowed) {
    throw std::logic_error(
        "exact accuracy contract forbids approximation receipts");
  }
  if (prepared_.has_value()) {
    throw std::logic_error("an approximation receipt is already prepared");
  }
  if (proposal.contract_id != contract_.id) {
    throw std::invalid_argument("proposal contract does not match ledger");
  }
  if (proposal.pre_semantic_generation != semantic_generation_) {
    throw std::invalid_argument("proposal semantic generation is stale");
  }
  if (proposal.receipt_id == 0U || HasReceiptId(proposal.receipt_id)) {
    throw std::invalid_argument("proposal receipt ID is zero or duplicated");
  }
  if (semantic_generation_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("semantic generation overflow");
  }

  const ProjectionDebit debit = ComputeProjectionDebit(
      proposal.candidate_pre_norm2_lower, proposal.removed_norm2_upper);
  const double cumulative_after_upper =
      AddUp(cumulative_debit_, debit.trace_distance_debit_upper);
  if (cumulative_after_upper > contract_.trace_distance_budget) {
    return {AdmissionDecision::kExactFallback, std::nullopt};
  }

  ApproximationReceipt receipt{
      kAccuracyReceiptSchemaVersion,
      proposal.receipt_id,
      proposal.gate_index,
      proposal.operation_index,
      proposal.pre_semantic_generation,
      proposal.pre_semantic_generation + 1U,
      proposal.contract_id,
      proposal.method,
      debit,
      cumulative_debit_,
      cumulative_after_upper,
      proposal.policy_digest,
  };

  // Reserve before the backend publishes state. With capacity available and a
  // trivially movable receipt, CommitPrepared performs no allocation.
  receipts_.reserve(receipts_.size() + 1U);
  prepared_ = receipt;
  return {AdmissionDecision::kAdmit, receipt};
}

bool AccuracyLedger::CommitPrepared(
    const ApproximationReceipt& receipt) noexcept {
  if (!prepared_.has_value() || !SameReceipt(*prepared_, receipt) ||
      receipt.pre_semantic_generation != semantic_generation_ ||
      receipt.cumulative_debit_before != cumulative_debit_ ||
      receipt.contract_id != contract_.id ||
      receipts_.size() == receipts_.capacity()) {
    return false;
  }
  try {
    receipts_.push_back(receipt);
  } catch (...) {
    return false;
  }
  cumulative_debit_ = receipt.cumulative_debit_after;
  semantic_generation_ = receipt.post_semantic_generation;
  prepared_.reset();
  return true;
}

void AccuracyLedger::CancelPrepared() noexcept { prepared_.reset(); }

void AccuracyLedger::CommitExact(std::uint64_t expected_generation) {
  if (prepared_.has_value()) {
    throw std::logic_error(
        "cannot commit exact gate while approximation is prepared");
  }
  if (expected_generation != semantic_generation_) {
    throw std::invalid_argument("exact commit semantic generation is stale");
  }
  if (semantic_generation_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("semantic generation overflow");
  }
  ++semantic_generation_;
}

bool AccuracyLedger::HasReceiptId(std::uint64_t receipt_id) const noexcept {
  return std::any_of(
      receipts_.begin(), receipts_.end(),
      [receipt_id](const ApproximationReceipt& receipt) {
        return receipt.receipt_id == receipt_id;
      });
}

}  // namespace sparseq
