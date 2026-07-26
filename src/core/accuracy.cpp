#include "sparseq/accuracy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sparseq {
namespace {

[[nodiscard]] double RoundUpFromLongDouble(long double value) {
  if (!std::isfinite(value) || value < 0.0L) {
    throw std::invalid_argument("accuracy bound must be finite and nonnegative");
  }
  double rounded = static_cast<double>(value);
  if (static_cast<long double>(rounded) < value) {
    rounded = std::nextafter(rounded, std::numeric_limits<double>::infinity());
  }
  return rounded;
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
         left.debit.candidate_pre_norm2 ==
             right.debit.candidate_pre_norm2 &&
         left.debit.removed_norm2 == right.debit.removed_norm2 &&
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

[[nodiscard]] double BudgetFor(double target_fidelity_squared) {
  return std::sqrt(1.0 - target_fidelity_squared);
}

}  // namespace

AccuracyContract MakeAccuracyContract(AccuracyContractId id) {
  switch (id) {
    case AccuracyContractId::kExact:
      return {id, 1.0, 0.0, false};
    case AccuracyContractId::kF9999:
      return {id, 0.9999, BudgetFor(0.9999), true};
    case AccuracyContractId::kF99:
      return {id, 0.99, BudgetFor(0.99), true};
    case AccuracyContractId::kF95:
      return {id, 0.95, BudgetFor(0.95), true};
    case AccuracyContractId::kF90:
      return {id, 0.90, BudgetFor(0.90), true};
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

ProjectionDebit ComputeProjectionDebit(double candidate_pre_norm2,
                                       double removed_norm2) {
  if (!std::isfinite(candidate_pre_norm2) || candidate_pre_norm2 <= 0.0) {
    throw std::invalid_argument(
        "candidate pre-projection norm must be finite and positive");
  }
  if (!std::isfinite(removed_norm2) || removed_norm2 <= 0.0 ||
      removed_norm2 >= candidate_pre_norm2) {
    throw std::invalid_argument(
        "removed norm must be finite, positive, and smaller than pre-norm");
  }

  const long double fraction =
      static_cast<long double>(removed_norm2) /
      static_cast<long double>(candidate_pre_norm2);
  const double fraction_upper = RoundUpFromLongDouble(fraction);
  const double debit_upper =
      RoundUpFromLongDouble(std::sqrt(static_cast<long double>(fraction_upper)));

  const long double fidelity_lower =
      std::max(0.0L, 1.0L - static_cast<long double>(fraction_upper));
  const long double overlap_lower = std::sqrt(fidelity_lower);
  return {
      candidate_pre_norm2,
      removed_norm2,
      fraction_upper,
      static_cast<double>(overlap_lower),
      static_cast<double>(fidelity_lower),
      debit_upper,
  };
}

AccuracyLedger::AccuracyLedger(AccuracyContract contract)
    : contract_(std::move(contract)) {
  const AccuracyContract canonical = MakeAccuracyContract(contract_.id);
  if (contract_.target_fidelity_squared !=
          canonical.target_fidelity_squared ||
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
      proposal.candidate_pre_norm2, proposal.removed_norm2);
  const long double cumulative_after =
      static_cast<long double>(cumulative_debit_) +
      static_cast<long double>(debit.trace_distance_debit_upper);
  const double cumulative_after_upper =
      RoundUpFromLongDouble(cumulative_after);
  if (cumulative_after_upper > contract_.trace_distance_budget) {
    return {AdmissionDecision::kExactFallback, std::nullopt};
  }

  ApproximationReceipt receipt{
      1U,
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
