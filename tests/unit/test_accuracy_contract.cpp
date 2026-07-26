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
    std::uint64_t numerator;
    std::uint64_t denominator;
    double budget;
    bool approximate;
  };
  const Expected expected[] = {
      {"exact", 10000U, 10000U, 0.0, false},
      {"f9999", 9999U, 10000U, 0x1.47ae147ae147ap-7, true},
      {"f99", 9900U, 10000U, 0x1.9999999999999p-4, true},
      {"f95", 9500U, 10000U, 0x1.c9f25c5bfedd9p-3, true},
      {"f90", 9000U, 10000U, 0x1.43d136248490ep-2, true},
  };
  for (const Expected& item : expected) {
    const sparseq::AccuracyContract contract =
        sparseq::ParseAccuracyContract(item.name);
    Check(std::string(sparseq::ToString(contract.id)) == item.name,
          "contract round trip");
    Check(contract.target_fidelity_squared_numerator == item.numerator &&
              contract.target_fidelity_squared_denominator == item.denominator,
          "contract preserves the exact rational target");
    Check(contract.target_fidelity_squared ==
              static_cast<double>(item.numerator) /
                  static_cast<double>(item.denominator),
          "contract display fidelity is derived from the rational target");
    Check(contract.trace_distance_budget == item.budget,
          "contract uses the canonical binary64 budget");
    Check(contract.deliberate_deletion_allowed == item.approximate,
          "contract deletion authority");

    if (item.approximate) {
      const long double omitted_mass =
          static_cast<long double>(item.denominator - item.numerator) /
          static_cast<long double>(item.denominator);
      const long double budget = contract.trace_distance_budget;
      const double next_budget = std::nextafter(
          contract.trace_distance_budget,
          std::numeric_limits<double>::infinity());
      const long double next = next_budget;
      Check(budget * budget <= omitted_mass,
            "canonical budget is no greater than the rational limit");
      Check(next * next > omitted_mass,
            "canonical budget is the greatest binary64 lower bound");
    }
  }
  Check(sparseq::kAccuracyReceiptSchemaVersion == 2U,
        "trace-v2 receipt schema is fixed");
  Check(sparseq::kAccuracyCompositionRule ==
            "pure_state_trace_distance_sum_v2",
        "composition rule is evidence-visible");
  Check(sparseq::kAccuracyRoundingPolicy ==
            "rational_target_budget_down_projection_interval_outward_v2",
        "rounding policy is evidence-visible");
  ExpectThrows<std::invalid_argument>(
      [] { static_cast<void>(sparseq::ParseAccuracyContract("99")); },
      "unknown contract must fail");
}

void TestMeasuredSquaredFidelityPhysicalRange() {
  Check(sparseq::kMeasuredSquaredFidelityBoundarySlack == 2.0e-12,
        "measured squared-fidelity boundary slack is registered");
  Check(sparseq::kMeasuredSquaredFidelityRoundoffPolicy ==
            "finite_absolute_boundary_slack_then_endpoint_normalization_v1",
        "measured squared-fidelity roundoff policy is evidence-visible");
  Check(sparseq::NormalizeMeasuredSquaredFidelity(0.0) == 0.0 &&
            sparseq::NormalizeMeasuredSquaredFidelity(0.25) == 0.25 &&
            sparseq::NormalizeMeasuredSquaredFidelity(1.0) == 1.0,
        "physical measured squared fidelities are unchanged");

  const double slight_negative =
      -sparseq::kMeasuredSquaredFidelityBoundarySlack;
  const double slight_overshoot =
      1.0 + sparseq::kMeasuredSquaredFidelityBoundarySlack;
  Check(sparseq::NormalizeMeasuredSquaredFidelity(slight_negative) == 0.0 &&
            !std::signbit(
                sparseq::NormalizeMeasuredSquaredFidelity(-0.0)),
        "finite lower-bound roundoff normalizes to positive zero");
  Check(sparseq::NormalizeMeasuredSquaredFidelity(slight_overshoot) == 1.0,
        "finite upper-bound roundoff normalizes to one");

  const double below_envelope =
      std::nextafter(slight_negative,
                     -std::numeric_limits<double>::infinity());
  const double above_envelope =
      std::nextafter(slight_overshoot,
                     std::numeric_limits<double>::infinity());
  for (const double invalid : {
           below_envelope, above_envelope,
           -std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN()}) {
    ExpectThrows<std::domain_error>(
        [invalid] {
          static_cast<void>(
              sparseq::NormalizeMeasuredSquaredFidelity(invalid));
        },
        "nonphysical measured squared fidelity must fail closed");
  }
}

void TestCanonicalContractValidation() {
  const sparseq::AccuracyContract canonical =
      sparseq::MakeAccuracyContract(sparseq::AccuracyContractId::kF99);

  sparseq::AccuracyContract changed = canonical;
  ++changed.target_fidelity_squared_numerator;
  ExpectThrows<std::invalid_argument>(
      [changed] {
        sparseq::AccuracyLedger ledger(changed);
        static_cast<void>(ledger);
      },
      "changed rational numerator must fail canonical validation");

  changed = canonical;
  ++changed.target_fidelity_squared_denominator;
  ExpectThrows<std::invalid_argument>(
      [changed] {
        sparseq::AccuracyLedger ledger(changed);
        static_cast<void>(ledger);
      },
      "changed rational denominator must fail canonical validation");

  changed = canonical;
  changed.trace_distance_budget = std::nextafter(
      changed.trace_distance_budget, std::numeric_limits<double>::infinity());
  ExpectThrows<std::invalid_argument>(
      [changed] {
        sparseq::AccuracyLedger ledger(changed);
        static_cast<void>(ledger);
      },
      "upward-rounded budget must fail canonical validation");

  changed = canonical;
  changed.target_fidelity_squared = std::nextafter(
      changed.target_fidelity_squared, 0.0);
  ExpectThrows<std::invalid_argument>(
      [changed] {
        sparseq::AccuracyLedger ledger(changed);
        static_cast<void>(ledger);
      },
      "changed display target must fail canonical validation");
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
  Check(debit.local_overlap_abs_lower <= std::sqrt(0.75),
        "overlap lower bound is conservative");
  Check(debit.candidate_pre_norm2_lower == 2.0 &&
            debit.removed_norm2_upper == 0.5,
        "receipt retains explicit interval endpoints");

  const sparseq::ProjectionDebit nonrepresentable =
      sparseq::ComputeProjectionDebit(3.0, 0.1);
  const long double exact_fraction =
      static_cast<long double>(0.1) / static_cast<long double>(3.0);
  const long double exact_fidelity = 1.0L - exact_fraction;
  Check(static_cast<long double>(
            nonrepresentable.removed_mass_fraction_upper) >= exact_fraction,
        "division is rounded upward");
  Check(static_cast<long double>(
            nonrepresentable.trace_distance_debit_upper) >=
            std::sqrt(exact_fraction),
        "square-root debit is rounded upward");
  Check(static_cast<long double>(
            nonrepresentable.local_fidelity_squared_lower) <= exact_fidelity,
        "subtraction is rounded downward");
  Check(static_cast<long double>(
            nonrepresentable.local_overlap_abs_lower) <=
            std::sqrt(exact_fidelity),
        "local overlap is rounded downward");

  const double subnormal = std::numeric_limits<double>::denorm_min();
  const sparseq::ProjectionDebit tiny =
      sparseq::ComputeProjectionDebit(1.0, subnormal);
  Check(tiny.removed_mass_fraction_upper >= subnormal &&
            tiny.trace_distance_debit_upper > 0.0,
        "subnormal deletion remains visible in the debit");
  Check(tiny.local_fidelity_squared_lower < 1.0 &&
            tiny.local_overlap_abs_lower < 1.0,
        "subnormal deletion cannot round local lower bounds up to one");

  const sparseq::ProjectionDebit subnormal_ratio =
      sparseq::ComputeProjectionDebit(
          std::nextafter(subnormal, std::numeric_limits<double>::infinity()),
          subnormal);
  Check(subnormal_ratio.removed_mass_fraction_upper >= 0.5,
        "subnormal interval endpoints retain an outward ratio");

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

void TestRationalAdmissionBoundaries() {
  const sparseq::AccuracyContractId ids[] = {
      sparseq::AccuracyContractId::kF9999,
      sparseq::AccuracyContractId::kF99,
      sparseq::AccuracyContractId::kF95,
      sparseq::AccuracyContractId::kF90,
  };

  for (const sparseq::AccuracyContractId id : ids) {
    const sparseq::AccuracyContract contract =
        sparseq::MakeAccuracyContract(id);
    const long double rational_removed =
        static_cast<long double>(
            contract.target_fidelity_squared_denominator -
            contract.target_fidelity_squared_numerator) /
        static_cast<long double>(
            contract.target_fidelity_squared_denominator);
    double candidate = static_cast<double>(rational_removed);
    double safe_removed = 0.0;
    for (std::size_t step = 0; step < 128U; ++step) {
      const sparseq::ProjectionDebit debit =
          sparseq::ComputeProjectionDebit(1.0, candidate);
      if (debit.trace_distance_debit_upper <=
          contract.trace_distance_budget) {
        safe_removed = candidate;
        break;
      }
      candidate = std::nextafter(candidate, 0.0);
    }
    Check(safe_removed > 0.0,
          "a conservative representable point exists below each boundary");
    Check(static_cast<long double>(safe_removed) < rational_removed,
          "admitted boundary point is strictly below the rational limit");

    double unsafe_removed = std::nextafter(
        safe_removed, std::numeric_limits<double>::infinity());
    for (std::size_t step = 0; step < 128U; ++step) {
      if (sparseq::ComputeProjectionDebit(1.0, unsafe_removed)
              .trace_distance_debit_upper >
          contract.trace_distance_budget) {
        break;
      }
      unsafe_removed = std::nextafter(
          unsafe_removed, std::numeric_limits<double>::infinity());
    }
    Check(sparseq::ComputeProjectionDebit(1.0, unsafe_removed)
                  .trace_distance_debit_upper >
              contract.trace_distance_budget,
          "the next outward-rounded boundary is rejected");

    sparseq::AccuracyLedger ledger(contract);
    const sparseq::ProjectionAdmission safe =
        ledger.PrepareProjection(Proposal(ledger, 1U, safe_removed));
    Check(safe.decision == sparseq::AdmissionDecision::kAdmit &&
              safe.receipt.has_value(),
          "point below rational boundary is admitted");
    Check(safe.receipt->schema_version ==
              sparseq::kAccuracyReceiptSchemaVersion,
          "admitted projection uses receipt schema two");
    ledger.CancelPrepared();

    const sparseq::ProjectionAdmission unsafe =
        ledger.PrepareProjection(Proposal(ledger, 2U, unsafe_removed));
    Check(unsafe.decision == sparseq::AdmissionDecision::kExactFallback &&
              !unsafe.receipt.has_value(),
          "point above conservative binary64 boundary falls back");

    const double rational_as_double =
        static_cast<double>(rational_removed);
    const sparseq::ProjectionAdmission rational =
        ledger.PrepareProjection(Proposal(ledger, 3U, rational_as_double));
    Check(rational.decision ==
              sparseq::AdmissionDecision::kExactFallback,
          "rounded rational boundary cannot exceed the downward budget");
    const sparseq::ProjectionAdmission above = ledger.PrepareProjection(
        Proposal(ledger, 4U,
                 std::nextafter(
                     rational_as_double,
                     std::numeric_limits<double>::infinity())));
    Check(above.decision == sparseq::AdmissionDecision::kExactFallback,
          "one ULP above the rational boundary is rejected");
  }
}

void TestSequentialOutwardAdmission() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(sparseq::AccuracyContractId::kF90));
  double previous = 0.0;
  for (std::uint64_t receipt_id = 1U; receipt_id <= 6U; ++receipt_id) {
    const sparseq::ProjectionAdmission admission =
        ledger.PrepareProjection(Proposal(ledger, receipt_id, 0.0025));
    Check(admission.decision == sparseq::AdmissionDecision::kAdmit &&
              admission.receipt.has_value(),
          "sequential projection within composed budget is admitted");
    Check(admission.receipt->schema_version ==
              sparseq::kAccuracyReceiptSchemaVersion,
          "sequential receipt uses trace-v2 schema");
    Check(admission.receipt->cumulative_debit_before == previous &&
              admission.receipt->cumulative_debit_after > previous,
          "sequential cumulative debit is monotonic and linked");
    Check(ledger.CommitPrepared(*admission.receipt),
          "sequential prepared receipt commits");
    previous = ledger.cumulative_debit();
  }

  const sparseq::ProjectionAdmission exhausted =
      ledger.PrepareProjection(Proposal(ledger, 7U, 0.0025));
  Check(exhausted.decision == sparseq::AdmissionDecision::kExactFallback &&
            !exhausted.receipt.has_value(),
        "outward-rounded sequential sum cannot overrun the target");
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

  sparseq::ApproximationReceipt legacy = *first.receipt;
  legacy.schema_version = 1U;
  Check(!ledger.CommitPrepared(legacy),
        "legacy receipt schema cannot commit a trace-v2 preparation");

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
  TestMeasuredSquaredFidelityPhysicalRange();
  TestCanonicalContractValidation();
  TestProjectionBounds();
  TestRationalAdmissionBoundaries();
  TestSequentialOutwardAdmission();
  TestExactContract();
  TestTransactionalAdmission();
  TestPendingAndStaleGuards();
  std::cout << "accuracy contract tests passed\n";
  return 0;
}
