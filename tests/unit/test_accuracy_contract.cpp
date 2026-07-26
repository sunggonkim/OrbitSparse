#include "sparseq/accuracy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

template <typename Exception, typename Function>
void ExpectThrows(Function&& function, const std::string& message) {
  try {
    function();
  } catch (const Exception&) {
    return;
  }
  Check(false, message);
}

sparseq::ApproximationProposal Proposal(
    const sparseq::AccuracyLedger& ledger, std::uint64_t receipt_id,
    double removed_norm2) {
  sparseq::PolicyDigest digest{};
  digest[0] = 0x5aU;
  return {
      receipt_id,
      ledger.semantic_generation(),
      receipt_id,
      ledger.semantic_generation(),
      ledger.contract().id,
      sparseq::ApproximationMethod::kBlockNorm,
      1.0,
      removed_norm2,
      digest,
  };
}

void TestContracts() {
  struct Expected {
    const char* name;
    double fidelity;
    double budget;
    bool approximate;
  };
  const Expected expected[] = {
      {"exact", 1.0, 0.0, false},
      {"f9999", 0.9999, 0.01, true},
      {"f99", 0.99, 0.1, true},
      {"f95", 0.95, std::sqrt(0.05), true},
      {"f90", 0.90, std::sqrt(0.10), true},
  };
  for (const Expected& item : expected) {
    const sparseq::AccuracyContract contract =
        sparseq::ParseAccuracyContract(item.name);
    Check(std::string(sparseq::ToString(contract.id)) == item.name,
          "contract round trip");
    Check(std::abs(contract.target_fidelity_squared - item.fidelity) < 1.0e-15,
          "contract fidelity");
    Check(std::abs(contract.trace_distance_budget - item.budget) < 1.0e-15,
          "contract budget");
    Check(contract.deliberate_deletion_allowed == item.approximate,
          "contract deletion authority");
  }
  ExpectThrows<std::invalid_argument>(
      [] { static_cast<void>(sparseq::ParseAccuracyContract("99")); },
      "unknown contract must fail");
}

void TestProjectionBounds() {
  const sparseq::ProjectionDebit debit =
      sparseq::ComputeProjectionDebit(2.0, 0.5);
  Check(debit.removed_mass_fraction_upper >= 0.25,
        "removed mass is outward rounded");
  Check(debit.trace_distance_debit_upper >= 0.5,
        "distance debit is outward rounded");
  Check(debit.local_fidelity_squared_lower <= 0.75,
        "fidelity lower bound is conservative");

  for (const double invalid : {
           -1.0, 0.0, std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN()}) {
    ExpectThrows<std::invalid_argument>(
        [invalid] {
          static_cast<void>(sparseq::ComputeProjectionDebit(invalid, 0.1));
        },
        "invalid pre-norm must fail");
  }
  for (const double invalid : {
           -1.0, 0.0, 1.0, std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN()}) {
    ExpectThrows<std::invalid_argument>(
        [invalid] {
          static_cast<void>(sparseq::ComputeProjectionDebit(1.0, invalid));
        },
        "invalid removed norm must fail");
  }
}

void TestExactContract() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(sparseq::AccuracyContractId::kExact));
  ExpectThrows<std::logic_error>(
      [&ledger] {
        static_cast<void>(
            ledger.PrepareProjection(Proposal(ledger, 1U, 1.0e-8)));
      },
      "exact contract must reject approximation");
  ledger.CommitExact(0U);
  Check(ledger.semantic_generation() == 1U, "exact commit advances generation");
  Check(ledger.receipts().empty(), "exact commit creates no receipt");
  ExpectThrows<std::invalid_argument>(
      [&ledger] { ledger.CommitExact(0U); }, "stale exact commit must fail");
}

void TestTransactionalAdmission() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(sparseq::AccuracyContractId::kF99));
  const sparseq::ProjectionAdmission first =
      ledger.PrepareProjection(Proposal(ledger, 1U, 0.0025));
  Check(first.decision == sparseq::AdmissionDecision::kAdmit &&
            first.receipt.has_value(),
        "within-budget proposal is admitted");
  Check(ledger.semantic_generation() == 0U && ledger.receipts().empty(),
        "prepare does not mutate committed state");

  sparseq::ApproximationReceipt stale = *first.receipt;
  ++stale.receipt_id;
  Check(!ledger.CommitPrepared(stale), "different receipt cannot commit");
  Check(ledger.CommitPrepared(*first.receipt), "prepared receipt commits");
  Check(ledger.semantic_generation() == 1U && ledger.receipts().size() == 1U,
        "commit advances state and appends receipt");
  Check(ledger.cumulative_debit() >= 0.05,
        "committed debit is conservative");

  ExpectThrows<std::invalid_argument>(
      [&ledger] {
        sparseq::ApproximationProposal duplicate =
            Proposal(ledger, 1U, 1.0e-8);
        static_cast<void>(ledger.PrepareProjection(duplicate));
      },
      "duplicate receipt ID must fail");

  const sparseq::ProjectionAdmission exhausted =
      ledger.PrepareProjection(Proposal(ledger, 2U, 0.0026));
  Check(exhausted.decision == sparseq::AdmissionDecision::kExactFallback &&
            !exhausted.receipt.has_value(),
        "over-budget proposal falls back without mutation");
  Check(!ledger.has_prepared_receipt(), "fallback leaves no pending receipt");
  ledger.CommitExact(1U);
  Check(ledger.semantic_generation() == 2U,
        "exact fallback can commit the logical gate");
}

void TestPendingAndStaleGuards() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(sparseq::AccuracyContractId::kF90));
  const auto admission =
      ledger.PrepareProjection(Proposal(ledger, 11U, 0.01));
  Check(admission.receipt.has_value(), "proposal prepared");
  ExpectThrows<std::logic_error>(
      [&ledger] { ledger.CommitExact(0U); },
      "exact commit cannot bypass prepared receipt");
  ExpectThrows<std::logic_error>(
      [&ledger] {
        static_cast<void>(
            ledger.PrepareProjection(Proposal(ledger, 12U, 0.01)));
      },
      "only one receipt may be pending");
  ledger.CancelPrepared();
  Check(!ledger.has_prepared_receipt(), "cancel clears pending receipt");
  ledger.CommitExact(0U);

  sparseq::ApproximationProposal stale = Proposal(ledger, 12U, 0.01);
  stale.pre_semantic_generation = 0U;
  ExpectThrows<std::invalid_argument>(
      [&ledger, &stale] {
        static_cast<void>(ledger.PrepareProjection(stale));
      },
      "stale proposal generation must fail");

  sparseq::ApproximationProposal wrong = Proposal(ledger, 12U, 0.01);
  wrong.contract_id = sparseq::AccuracyContractId::kF95;
  ExpectThrows<std::invalid_argument>(
      [&ledger, &wrong] {
        static_cast<void>(ledger.PrepareProjection(wrong));
      },
      "wrong contract must fail");
}

}  // namespace

int main() {
  TestContracts();
  TestProjectionBounds();
  TestExactContract();
  TestTransactionalAdmission();
  TestPendingAndStaleGuards();
  std::cout << "accuracy contract tests passed\n";
  return 0;
}
