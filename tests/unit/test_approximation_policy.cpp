#include "sparseq/approximation_policy.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using sparseq::AccuracyContractId;
using sparseq::ApproximationPlanStatus;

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

[[nodiscard]] sparseq::ApproximationPlanContext Context(
    const sparseq::AccuracyLedger& ledger, std::uint64_t receipt_id) {
  sparseq::PolicyDigest digest{};
  digest[0] = static_cast<std::uint8_t>(receipt_id & 0xffU);
  return {
      receipt_id,
      receipt_id + 100U,
      receipt_id + 200U,
      ledger.semantic_generation(),
      digest,
  };
}

[[nodiscard]] std::vector<std::complex<double>> PayloadFromMasses(
    std::span<const double> masses) {
  std::vector<std::complex<double>> payload;
  payload.reserve(masses.size());
  for (const double mass : masses) {
    payload.emplace_back(std::sqrt(mass), 0.0);
  }
  return payload;
}

[[nodiscard]] long double SquaredFidelityAfterProjection(
    std::span<const std::uint64_t> logical_ids,
    std::span<const std::complex<double>> payload, std::size_t block_size,
    const sparseq::ApproximationTransactionPlan& plan) {
  std::unordered_set<std::uint64_t> deleted(
      plan.deleted_logical_block_ids.begin(),
      plan.deleted_logical_block_ids.end());
  long double total_norm2 = 0.0L;
  long double retained_norm2 = 0.0L;
  for (std::size_t block = 0U; block < logical_ids.size(); ++block) {
    long double block_norm2 = 0.0L;
    for (std::size_t offset = 0U; offset < block_size; ++offset) {
      const std::complex<double>& value =
          payload[block * block_size + offset];
      const long double real = static_cast<long double>(value.real());
      const long double imag = static_cast<long double>(value.imag());
      block_norm2 += real * real + imag * imag;
    }
    total_norm2 += block_norm2;
    if (!deleted.contains(logical_ids[block])) {
      retained_norm2 += block_norm2;
    }
  }
  if (total_norm2 == 0.0L || retained_norm2 == 0.0L) {
    return 0.0L;
  }

  // Projection followed by normalization has squared overlap
  // ||P psi||^2 / ||psi||^2 with the original normalized dense state.
  return retained_norm2 / total_norm2;
}

[[nodiscard]] const sparseq::BlockMassMeasurement& FindMeasurement(
    const sparseq::ApproximationTransactionPlan& plan,
    std::uint64_t logical_id) {
  const auto found = std::find_if(
      plan.measured_blocks.begin(), plan.measured_blocks.end(),
      [logical_id](const sparseq::BlockMassMeasurement& block) {
        return block.logical_block_id == logical_id;
      });
  Check(found != plan.measured_blocks.end(), "measurement must exist");
  return *found;
}

[[nodiscard]] long double VectorNorm2(
    std::span<const std::complex<double>> state) {
  long double norm2 = 0.0L;
  for (const std::complex<double>& value : state) {
    const long double real = static_cast<long double>(value.real());
    const long double imag = static_cast<long double>(value.imag());
    norm2 += real * real + imag * imag;
  }
  return norm2;
}

void Normalize(std::vector<std::complex<double>>& state) {
  const long double norm2 = VectorNorm2(state);
  Check(std::isfinite(norm2) && norm2 > 0.0L,
        "test state must have a finite positive norm");
  const long double inverse_norm = 1.0L / std::sqrt(norm2);
  for (std::complex<double>& value : state) {
    value *= static_cast<double>(inverse_norm);
  }
}

[[nodiscard]] long double FullStateSquaredFidelity(
    std::span<const std::complex<double>> left,
    std::span<const std::complex<double>> right) {
  Check(left.size() == right.size(),
        "full-state fidelity requires equal dimensions");
  std::complex<long double> inner{};
  for (std::size_t index = 0U; index < left.size(); ++index) {
    inner +=
        std::conj(std::complex<long double>{
            static_cast<long double>(left[index].real()),
            static_cast<long double>(left[index].imag())}) *
        std::complex<long double>{
            static_cast<long double>(right[index].real()),
            static_cast<long double>(right[index].imag())};
  }
  const long double denominator = VectorNorm2(left) * VectorNorm2(right);
  Check(std::isfinite(denominator) && denominator > 0.0L,
        "full-state fidelity denominator must be positive");
  return std::norm(inner) / denominator;
}

[[nodiscard]] std::vector<std::complex<double>> ApplyAmplitudeProjection(
    std::span<const std::uint64_t> basis_indices,
    std::span<const std::complex<double>> state,
    const sparseq::AmplitudeApproximationTransactionPlan& plan) {
  Check(basis_indices.size() == state.size(),
        "amplitude projection coordinates must match the state");
  const std::unordered_set<std::uint64_t> deleted(
      plan.deleted_basis_indices.begin(),
      plan.deleted_basis_indices.end());
  std::vector<std::complex<double>> candidate(state.begin(), state.end());
  for (std::size_t index = 0U; index < basis_indices.size(); ++index) {
    if (deleted.contains(basis_indices[index])) {
      candidate[index] = {0.0, 0.0};
    }
  }
  Normalize(candidate);
  return candidate;
}

void ApplyCommonMonomialStep(
    std::vector<std::complex<double>>& state, std::size_t shift,
    double phase_radians) {
  Check(!state.empty(), "monomial test step requires nonempty state");
  shift %= state.size();
  std::rotate(state.begin(), state.begin() + shift, state.end());
  const std::complex<double> phase{
      std::cos(phase_radians), std::sin(phase_radians)};
  for (std::size_t index = 1U; index < state.size(); index += 2U) {
    state[index] *= phase;
  }
}

void TestValidation() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const std::vector<std::uint64_t> ids{1U, 2U};
  const std::vector<std::complex<double>> payload{
      {1.0, 0.0}, {0.0, 0.0}};

  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, payload, 0U, {0.99}, Context(ledger, 1U), ledger));
      },
      "zero block size must fail");
  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, payload, 2U, {0.99}, Context(ledger, 1U), ledger));
      },
      "payload dimension mismatch must fail");

  const std::vector<std::uint64_t> duplicate_ids{3U, 3U};
  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            duplicate_ids, payload, 1U, {0.99}, Context(ledger, 1U),
            ledger));
      },
      "duplicate logical IDs must fail");
  ExpectThrows<std::overflow_error>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, std::span<const std::complex<double>>{},
            std::numeric_limits<std::size_t>::max(), {0.99},
            Context(ledger, 1U), ledger));
      },
      "dimension multiplication overflow must fail");

  sparseq::ApproximationPlanContext stale = Context(ledger, 1U);
  ++stale.expected_semantic_generation;
  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, payload, 1U, {0.99}, stale, ledger));
      },
      "stale semantic generation must fail");

  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanBlockL2Threshold(
            ids, payload, 1U,
            {std::numeric_limits<long double>::quiet_NaN()},
            Context(ledger, 1U), ledger));
      },
      "nonfinite threshold must fail");
  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, payload, 1U, {-0.1}, Context(ledger, 1U), ledger));
      },
      "invalid retained fraction must fail");

  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanAmplitudeRetainedMass(
            duplicate_ids, payload, {0.99}, Context(ledger, 1U),
            ledger));
      },
      "duplicate amplitude basis indices must fail");
  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(sparseq::PlanAmplitudeRetainedMass(
            ids, std::span<const std::complex<double>>{}, {0.99},
            Context(ledger, 1U), ledger));
      },
      "amplitude coordinate and payload dimensions must match");
}

void TestExactContractFallback() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kExact));
  const std::vector<std::uint64_t> ids{8U, 3U, 5U};
  const std::vector<std::complex<double>> payload{
      {0.01, 0.0}, {0.0, -0.0}, {0.99995, 0.0}};
  const auto plan = sparseq::PlanBlockL2Threshold(
      ids, payload, 1U, {2.0L}, Context(ledger, 1U), ledger);

  Check(plan.status == ApproximationPlanStatus::kExactContractFallback,
        "exact contract must cleanly reject nonzero pruning");
  Check(!plan.receipt.has_value() && !ledger.has_prepared_receipt(),
        "exact fallback must not prepare a receipt");
  Check(plan.approximately_deleted_logical_block_ids.empty(),
        "exact fallback must retain every nonzero block");
  Check(plan.deleted_logical_block_ids ==
            std::vector<std::uint64_t>{3U},
        "exact fallback may still compact an exact-zero block");
  Check(plan.kept_logical_block_ids ==
            std::vector<std::uint64_t>({8U, 5U}),
        "nonzero blocks remain in norm order");
}

void TestContractBudgetOrdering() {
  const std::vector<std::uint64_t> ids{70U, 10U, 60U, 20U, 50U, 30U, 40U};
  const std::vector<double> masses{
      0.00002, 0.00005, 0.0005, 0.004, 0.02, 0.1, 0.87543};
  const auto payload = PayloadFromMasses(masses);
  const AccuracyContractId contracts[]{
      AccuracyContractId::kF9999,
      AccuracyContractId::kF99,
      AccuracyContractId::kF95,
      AccuracyContractId::kF90,
  };

  std::size_t previous_deleted = 0U;
  for (std::size_t index = 0U; index < std::size(contracts); ++index) {
    sparseq::AccuracyLedger ledger(
        sparseq::MakeAccuracyContract(contracts[index]));
    const auto plan = sparseq::PlanRetainedMass(
        ids, payload, 1U, {0.0}, Context(ledger, index + 1U), ledger);
    Check(plan.status == ApproximationPlanStatus::kApproximationPrepared,
          "each approximate contract should admit a nonempty prefix");
    Check(plan.receipt.has_value() && ledger.has_prepared_receipt(),
          "admitted prefix must prepare one receipt");
    Check(plan.approximately_deleted_logical_block_ids.size() >=
              previous_deleted,
          "looser contracts cannot delete fewer sorted-prefix blocks");
    previous_deleted =
        plan.approximately_deleted_logical_block_ids.size();

    const long double fidelity = SquaredFidelityAfterProjection(
        ids, payload, 1U, plan);
    Check(fidelity >= static_cast<long double>(
                          ledger.contract().target_fidelity_squared),
          "achieved dense squared fidelity must satisfy the contract");
    ledger.CancelPrepared();
  }
}

void TestThresholdAndRetainedMassPolicies() {
  const std::vector<std::uint64_t> ids{1U, 2U, 3U, 4U};
  const std::vector<double> masses{0.00002, 0.00002, 0.01, 0.98996};
  const auto payload = PayloadFromMasses(masses);

  sparseq::AccuracyLedger threshold_ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const auto threshold_plan = sparseq::PlanBlockL2Threshold(
      ids, payload, 1U, {0.02L}, Context(threshold_ledger, 1U),
      threshold_ledger);
  Check(threshold_plan.approximately_deleted_logical_block_ids ==
            std::vector<std::uint64_t>({1U, 2U}),
        "L2 threshold deletes only eligible low-norm blocks");
  threshold_ledger.CancelPrepared();

  sparseq::AccuracyLedger retained_ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const auto retained_plan = sparseq::PlanRetainedMass(
      ids, payload, 1U, {0.99995}, Context(retained_ledger, 2U),
      retained_ledger);
  Check(retained_plan.approximately_deleted_logical_block_ids ==
            std::vector<std::uint64_t>({1U, 2U}),
        "retained-mass policy stops at its conservative mass boundary");
  Check(retained_plan.removed_mass_fraction_upper <= 0.00005,
        "retained-mass upper bound is not exceeded");
  retained_ledger.CancelPrepared();
}

void TestDeterministicTies() {
  const std::vector<std::uint64_t> ids{9U, 2U, 8U};
  const std::vector<double> masses{0.006, 0.006, 0.988};
  const auto payload = PayloadFromMasses(masses);
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const auto plan = sparseq::PlanRetainedMass(
      ids, payload, 1U, {0.0}, Context(ledger, 1U), ledger);

  Check(plan.approximately_deleted_logical_block_ids ==
            std::vector<std::uint64_t>{2U},
        "equal norms use logical ID as deterministic tie-breaker");
  Check(plan.measured_blocks[0].logical_block_id == 2U &&
            plan.measured_blocks[1].logical_block_id == 9U,
        "measurement ledger uses norm then logical-ID order");
  ledger.CancelPrepared();
}

void TestNonFiniteFailClosed() {
  for (const double exceptional : {
           std::numeric_limits<double>::quiet_NaN(),
           std::numeric_limits<double>::infinity()}) {
    sparseq::AccuracyLedger ledger(
        sparseq::MakeAccuracyContract(AccuracyContractId::kF90));
    const std::vector<std::uint64_t> ids{4U, 1U, 7U};
    const std::vector<std::complex<double>> payload{
        {0.0, 0.0}, {exceptional, 0.0}, {1.0, 0.0}};
    const auto plan = sparseq::PlanRetainedMass(
        ids, payload, 1U, {0.0}, Context(ledger, 1U), ledger);
    Check(plan.status == ApproximationPlanStatus::kNonFiniteFallback,
          "NaN and Inf must fail closed");
    Check(plan.deleted_logical_block_ids.empty() &&
              plan.kept_logical_block_ids.size() == ids.size(),
          "nonfinite input must not delete even exact-zero neighbors");
    Check(!plan.receipt.has_value() && !ledger.has_prepared_receipt(),
          "nonfinite input must not prepare a receipt");
  }
}

void TestSignedZeroAndSubnormal() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kExact));
  const double subnormal = std::numeric_limits<double>::denorm_min();
  const std::vector<std::uint64_t> ids{11U, 12U};
  const std::vector<std::complex<double>> payload{
      {0.0, -0.0}, {-0.0, 0.0}, {subnormal, -0.0}, {0.0, 0.0}};
  const auto plan = sparseq::PlanBlockL2Threshold(
      ids, payload, 2U, {1.0L}, Context(ledger, 1U), ledger);

  Check(FindMeasurement(plan, 11U).exact_zero,
        "positive and negative signed zeros are exact zero");
  Check(!FindMeasurement(plan, 12U).exact_zero,
        "a subnormal component remains active");
  Check(plan.deleted_logical_block_ids ==
            std::vector<std::uint64_t>{11U},
        "only the signed-zero block may be exactly compacted");
  Check(plan.kept_logical_block_ids ==
            std::vector<std::uint64_t>{12U},
        "exact fallback retains the subnormal block");
}

void TestEmptyNoOpAndZeroNorm() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF95));
  const auto empty = sparseq::PlanRetainedMass(
      std::span<const std::uint64_t>{},
      std::span<const std::complex<double>>{}, 4U, {0.9},
      Context(ledger, 1U), ledger);
  Check(empty.status == ApproximationPlanStatus::kNoOp &&
            !empty.receipt.has_value(),
        "empty input is a receipt-free no-op");

  const std::vector<std::uint64_t> ids{1U};
  const std::vector<std::complex<double>> nonzero{{1.0, 0.0}};
  const auto no_op = sparseq::PlanBlockL2Threshold(
      ids, nonzero, 1U, {0.0L}, Context(ledger, 2U), ledger);
  Check(no_op.status == ApproximationPlanStatus::kNoOp &&
            no_op.deleted_logical_block_ids.empty() &&
            !ledger.has_prepared_receipt(),
        "no selected block requires no approximation receipt");

  const std::vector<std::complex<double>> zero{{0.0, -0.0}};
  const auto zero_norm = sparseq::PlanRetainedMass(
      ids, zero, 1U, {0.0}, Context(ledger, 3U), ledger);
  Check(zero_norm.status == ApproximationPlanStatus::kZeroNormFallback &&
            zero_norm.deleted_logical_block_ids.empty(),
        "invalid zero-norm state fails closed");
}

void TestBudgetExhaustionAndTransactions() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const std::vector<std::uint64_t> ids{1U, 2U};
  const std::vector<double> first_masses{0.009, 0.991};
  const auto first_payload = PayloadFromMasses(first_masses);
  const auto first = sparseq::PlanRetainedMass(
      ids, first_payload, 1U, {0.0}, Context(ledger, 1U), ledger);
  Check(first.receipt.has_value(), "first transaction is prepared");
  Check(ledger.CommitPrepared(*first.receipt),
        "caller can atomically commit the prepared pruning receipt");

  const std::vector<double> second_masses{0.0001, 0.9999};
  const auto second_payload = PayloadFromMasses(second_masses);
  const auto exhausted = sparseq::PlanRetainedMass(
      ids, second_payload, 1U, {0.0}, Context(ledger, 2U), ledger);
  Check(exhausted.status == ApproximationPlanStatus::kBudgetFallback &&
            exhausted.approximately_deleted_logical_block_ids.empty(),
        "exhausted cumulative budget falls back to exact state");
  Check(!exhausted.receipt.has_value() && !ledger.has_prepared_receipt(),
        "budget fallback leaves no pending receipt");

  sparseq::AccuracyLedger cancel_ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF90));
  const auto cancel_plan = sparseq::PlanRetainedMass(
      ids, second_payload, 1U, {0.0}, Context(cancel_ledger, 10U),
      cancel_ledger);
  Check(cancel_plan.receipt.has_value(), "rollback transaction is prepared");
  cancel_ledger.CancelPrepared();
  Check(cancel_ledger.semantic_generation() == 0U &&
            cancel_ledger.receipts().empty() &&
            !cancel_ledger.has_prepared_receipt(),
        "cancel rolls back the ledger preparation");
}

void TestPendingReceiptGuard() {
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF90));
  const std::vector<std::uint64_t> ids{1U, 2U};
  const std::vector<double> masses{0.01, 0.99};
  const auto payload = PayloadFromMasses(masses);
  const auto first = sparseq::PlanRetainedMass(
      ids, payload, 1U, {0.0}, Context(ledger, 1U), ledger);
  Check(first.receipt.has_value(), "first receipt is pending");
  ExpectThrows<std::logic_error>(
      [&] {
        static_cast<void>(sparseq::PlanRetainedMass(
            ids, payload, 1U, {0.0}, Context(ledger, 2U), ledger));
      },
      "planner must not bypass an existing prepared transaction");
  ledger.CancelPrepared();
}

void TestAdversarialAndRandomFidelity() {
  const AccuracyContractId contracts[]{
      AccuracyContractId::kF9999,
      AccuracyContractId::kF99,
      AccuracyContractId::kF95,
      AccuracyContractId::kF90,
  };

  for (std::size_t contract_index = 0U;
       contract_index < std::size(contracts); ++contract_index) {
    const auto contract =
        sparseq::MakeAccuracyContract(contracts[contract_index]);
    const double maximum_removed = 1.0 - contract.target_fidelity_squared;
    const std::vector<double> adversarial_masses{
        maximum_removed * 0.000001,
        maximum_removed * 0.999998,
        maximum_removed * 0.000002,
        1.0 - maximum_removed * 1.000001,
    };
    const std::vector<std::uint64_t> adversarial_ids{9U, 4U, 7U, 1U};
    const auto adversarial_payload =
        PayloadFromMasses(adversarial_masses);
    sparseq::AccuracyLedger adversarial_ledger(contract);
    const auto adversarial_plan = sparseq::PlanRetainedMass(
        adversarial_ids, adversarial_payload, 1U, {0.0},
        Context(adversarial_ledger, 100U + contract_index),
        adversarial_ledger);
    const long double adversarial_fidelity =
        SquaredFidelityAfterProjection(adversarial_ids,
                                       adversarial_payload, 1U,
                                       adversarial_plan);
    Check(adversarial_fidelity >=
              static_cast<long double>(contract.target_fidelity_squared),
          "near-boundary adversarial projection satisfies fidelity");
    if (adversarial_plan.receipt.has_value()) {
      adversarial_ledger.CancelPrepared();
    }

    std::mt19937_64 generator(
        0x5eed0000ULL + static_cast<std::uint64_t>(contract_index));
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    for (std::size_t trial = 0U; trial < 64U; ++trial) {
      const std::size_t block_count = 2U + (trial % 7U);
      constexpr std::size_t kBlockSize = 2U;
      std::vector<std::uint64_t> ids;
      std::vector<std::complex<double>> payload;
      ids.reserve(block_count);
      payload.reserve(block_count * kBlockSize);
      for (std::size_t block = 0U; block < block_count; ++block) {
        ids.push_back(1000U + static_cast<std::uint64_t>(
                                  (block_count - block) * 3U));
        for (std::size_t offset = 0U; offset < kBlockSize; ++offset) {
          payload.emplace_back(distribution(generator),
                               distribution(generator));
        }
      }

      sparseq::AccuracyLedger ledger(contract);
      const auto plan = sparseq::PlanRetainedMass(
          ids, payload, kBlockSize, {0.0},
          Context(ledger, 1000U + trial), ledger);
      const long double fidelity =
          SquaredFidelityAfterProjection(ids, payload, kBlockSize, plan);
      Check(fidelity >=
                static_cast<long double>(contract.target_fidelity_squared),
            "fixed-seed random projection satisfies dense fidelity");
      if (plan.receipt.has_value()) {
        ledger.CancelPrepared();
      }
    }
  }
}

[[nodiscard]] sparseq::Gate OneQubitGate(
    std::string name, std::uint32_t target,
    std::vector<std::complex<double>> matrix,
    std::vector<sparseq::Control> controls = {}) {
  return {
      std::move(name),
      {target},
      std::move(controls),
      std::move(matrix),
  };
}

[[nodiscard]] sparseq::Gate Hadamard(std::uint32_t target) {
  const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
  return OneQubitGate(
      "h", target,
      {{inverse_sqrt_two, 0.0}, {inverse_sqrt_two, 0.0},
       {inverse_sqrt_two, 0.0}, {-inverse_sqrt_two, 0.0}});
}

[[nodiscard]] sparseq::Gate PauliX(
    std::uint32_t target,
    std::vector<sparseq::Control> controls = {}) {
  return OneQubitGate(
      "x", target,
      {{0.0, 0.0}, {1.0, 0.0},
       {1.0, 0.0}, {0.0, 0.0}},
      std::move(controls));
}

[[nodiscard]] sparseq::Gate ExternalPhase(std::uint32_t target) {
  const double angle = 0.37;
  return OneQubitGate(
      "rz", target,
      {std::polar(1.0, -angle), {0.0, 0.0},
       {0.0, 0.0}, std::polar(1.0, angle)});
}

void TestBlockMassEvolutionAndEpochPlanning() {
  using sparseq::BlockMassEvolution;

  Check(sparseq::ClassifyBlockMassEvolution(Hadamard(1U), 2U) ==
            BlockMassEvolution::kPreserveIds,
        "an all-internal unitary preserves each block mass");
  Check(sparseq::ClassifyBlockMassEvolution(Hadamard(2U), 2U) ==
            BlockMassEvolution::kUnknown,
        "an external mixing gate changes block masses");
  Check(sparseq::ClassifyBlockMassEvolution(ExternalPhase(3U), 2U) ==
            BlockMassEvolution::kPreserveIds,
        "an external diagonal gate preserves block IDs and masses");
  Check(sparseq::ClassifyBlockMassEvolution(PauliX(3U), 2U) ==
            BlockMassEvolution::kPermuteIds,
        "an external monomial permutes whole blocks");
  Check(
      sparseq::ClassifyBlockMassEvolution(
          PauliX(3U, {{1U, true}}), 2U) ==
          BlockMassEvolution::kUnknown,
      "an internal control on an external nonidentity target can split mass");
  Check(
      sparseq::ClassifyBlockMassEvolution(
          PauliX(3U, {{2U, true}}), 2U) ==
          BlockMassEvolution::kPermuteIds,
      "an external control is constant within each block");
  Check(std::string(sparseq::ToString(
            BlockMassEvolution::kPermuteIds)) == "permute_ids",
        "block-mass evolution has a stable evidence token");

  sparseq::Circuit circuit;
  circuit.num_qubits = 4U;
  circuit.gates = {
      Hadamard(2U),
      Hadamard(0U),
      ExternalPhase(3U),
      PauliX(2U),
      Hadamard(3U),
      Hadamard(1U),
  };
  const auto opportunities =
      sparseq::PlanMassEpochProjectionOpportunities(circuit, 2U);
  Check(opportunities.size() == 2U,
        "each mass-changing boundary creates one epoch opportunity");
  Check(opportunities[0].gate_index == 0U &&
            opportunities[0].epoch_end_gate_exclusive == 4U &&
            opportunities[0].future_payload_gates_lower_bound == 2U,
        "the first epoch excludes metadata-only signed monomial work");
  Check(opportunities[0].gate_semantic_digest ==
            sparseq::GateSemanticDigest(circuit.gates[0]),
        "the opportunity binds its boundary gate semantics");
  Check(opportunities[1].gate_index == 4U &&
            opportunities[1].epoch_end_gate_exclusive == 6U &&
            opportunities[1].future_payload_gates_lower_bound == 1U,
        "the final stable epoch is bounded by circuit end");

  sparseq::Circuit stable_prefix;
  stable_prefix.num_qubits = 4U;
  stable_prefix.gates = {
      Hadamard(0U), ExternalPhase(3U), PauliX(2U), Hadamard(3U)};
  const auto prefix_opportunities =
      sparseq::PlanMassEpochProjectionOpportunities(
          stable_prefix, 2U);
  Check(prefix_opportunities.size() == 2U &&
            prefix_opportunities[0].gate_index == 0U &&
            prefix_opportunities[0].epoch_end_gate_exclusive == 3U &&
            prefix_opportunities[0]
                    .future_payload_gates_lower_bound == 1U,
        "a leading stable epoch gets one post-first-gate opportunity");

  ExpectThrows<std::invalid_argument>(
      [&] {
        static_cast<void>(
            sparseq::PlanMassEpochProjectionOpportunities(circuit, 5U));
      },
      "epoch planning rejects block geometry outside the circuit");
}

void TestAmplitudeRetainedMassDeterminism() {
  const std::vector<std::uint64_t> basis_indices{9U, 2U, 8U};
  const std::vector<double> masses{0.006, 0.006, 0.988};
  const auto amplitudes = PayloadFromMasses(masses);
  sparseq::AccuracyLedger ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF99));
  const auto plan = sparseq::PlanAmplitudeRetainedMass(
      basis_indices, amplitudes, {0.0}, Context(ledger, 1U), ledger);

  Check(plan.status == ApproximationPlanStatus::kApproximationPrepared,
        "amplitude retained-mass top-k prepares an admitted projection");
  Check(plan.method ==
            sparseq::ApproximationMethod::kAmplitudeRetainedMass &&
            plan.receipt.has_value() &&
            plan.receipt->method ==
                sparseq::ApproximationMethod::kAmplitudeRetainedMass,
        "amplitude plan and receipt carry the amplitude method");
  Check(plan.approximately_deleted_basis_indices ==
            std::vector<std::uint64_t>{2U},
        "equal-mass amplitudes use basis index as deterministic tie-breaker");
  Check(plan.measured_amplitudes.size() == basis_indices.size() &&
            plan.measured_amplitudes[0].basis_index == 2U &&
            plan.measured_amplitudes[0].input_amplitude_index == 1U,
        "canonical amplitude measurements retain their input coordinates");

  const auto candidate =
      ApplyAmplitudeProjection(basis_indices, amplitudes, plan);
  const long double measured_fidelity =
      FullStateSquaredFidelity(amplitudes, candidate);
  Check(measured_fidelity +
            256.0L * std::numeric_limits<double>::epsilon() >=
        static_cast<long double>(
            plan.receipt->debit.local_fidelity_squared_lower),
        "independent common-state overlap satisfies the amplitude receipt");
  Check(ledger.CommitPrepared(*plan.receipt),
        "amplitude projection receipt commits transactionally");
}

void TestAmplitudeGranularityOpportunity() {
  const std::vector<std::complex<double>> state{
      {0.001, 0.0},
      {std::sqrt(0.499999), 0.0},
      {-0.001, 0.0},
      {0.0, std::sqrt(0.499999)}};

  sparseq::AccuracyLedger block_ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF9999));
  const std::vector<std::uint64_t> block_ids{0U, 1U};
  const auto block_plan = sparseq::PlanRetainedMass(
      block_ids, state, 2U, {0.0}, Context(block_ledger, 1U),
      block_ledger);
  Check(block_plan.approximately_deleted_logical_block_ids.empty(),
        "whole-block policy cannot remove a high-mass mixed block");

  sparseq::AccuracyLedger amplitude_ledger(
      sparseq::MakeAccuracyContract(AccuracyContractId::kF9999));
  const std::vector<std::uint64_t> basis_indices{0U, 1U, 2U, 3U};
  const auto amplitude_plan = sparseq::PlanAmplitudeRetainedMass(
      basis_indices, state, {0.0}, Context(amplitude_ledger, 2U),
      amplitude_ledger);
  Check(amplitude_plan.approximately_deleted_basis_indices ==
            std::vector<std::uint64_t>({0U, 2U}),
        "amplitude policy exposes low-mass values inside retained blocks");
  const auto candidate =
      ApplyAmplitudeProjection(basis_indices, state, amplitude_plan);
  Check(FullStateSquaredFidelity(state, candidate) >= 0.9999L,
        "finer selection still satisfies the common-state contract");
  Check(amplitude_plan.receipt.has_value(),
        "nonzero intra-block deletion remains ledgered");
  amplitude_ledger.CancelPrepared();
}

void TestAmplitudeFailClosedAndExactZeros() {
  {
    sparseq::AccuracyLedger ledger(
        sparseq::MakeAccuracyContract(AccuracyContractId::kF90));
    const std::vector<std::uint64_t> basis_indices{5U, 1U, 9U};
    const std::vector<std::complex<double>> amplitudes{
        {0.0, -0.0},
        {std::numeric_limits<double>::quiet_NaN(), 0.0},
        {1.0, 0.0}};
    const auto plan = sparseq::PlanAmplitudeRetainedMass(
        basis_indices, amplitudes, {0.0}, Context(ledger, 1U), ledger);
    Check(plan.status == ApproximationPlanStatus::kNonFiniteFallback &&
              plan.deleted_basis_indices.empty() &&
              plan.kept_basis_indices.size() == basis_indices.size(),
          "nonfinite amplitude input fails closed without deleting neighbors");
    Check(!plan.receipt.has_value() && !ledger.has_prepared_receipt(),
          "nonfinite amplitude fallback leaves no pending receipt");
  }

  {
    sparseq::AccuracyLedger ledger(
        sparseq::MakeAccuracyContract(AccuracyContractId::kExact));
    const double subnormal = std::numeric_limits<double>::denorm_min();
    const std::vector<std::uint64_t> basis_indices{11U, 12U, 13U};
    const std::vector<std::complex<double>> amplitudes{
        {0.0, -0.0}, {subnormal, 0.0}, {1.0, 0.0}};
    const auto plan = sparseq::PlanAmplitudeRetainedMass(
        basis_indices, amplitudes, {0.0}, Context(ledger, 2U), ledger);
    Check(plan.status == ApproximationPlanStatus::kExactContractFallback,
          "exact contract rejects deliberate amplitude deletion");
    Check(plan.deleted_basis_indices ==
              std::vector<std::uint64_t>{11U} &&
              plan.approximately_deleted_basis_indices.empty(),
          "signed zero is removable but a subnormal amplitude remains active");
    const auto subnormal_measurement = std::find_if(
        plan.measured_amplitudes.begin(),
        plan.measured_amplitudes.end(),
        [](const sparseq::AmplitudeMassMeasurement& measurement) {
          return measurement.basis_index == 12U;
        });
    Check(subnormal_measurement != plan.measured_amplitudes.end() &&
              !subnormal_measurement->exact_zero,
          "amplitude measurement never classifies a subnormal as exact zero");
  }
}

void TestAmplitudeSequentialCommonStateDifferential() {
  const AccuracyContractId contracts[]{
      AccuracyContractId::kF9999,
      AccuracyContractId::kF99,
      AccuracyContractId::kF95,
      AccuracyContractId::kF90,
  };
  constexpr std::size_t kDimension = 64U;
  constexpr std::size_t kProjectionCount = 8U;

  for (std::size_t contract_index = 0U;
       contract_index < std::size(contracts); ++contract_index) {
    const sparseq::AccuracyContract contract =
        sparseq::MakeAccuracyContract(contracts[contract_index]);
    const double local_distance =
        contract.trace_distance_budget /
        static_cast<double>(kProjectionCount);
    const double local_mass_cap =
        local_distance * local_distance;
    const double small_mass = local_mass_cap / 6.0;

    std::vector<std::complex<double>> exact(kDimension);
    long double assigned_mass = 0.0L;
    for (std::size_t index = 0U; index < 48U; ++index) {
      const double phase = 0.17 * static_cast<double>(index);
      exact[index] =
          std::polar(std::sqrt(small_mass), phase);
      assigned_mass += static_cast<long double>(small_mass);
    }
    Check(assigned_mass < 1.0L,
          "constructed amplitude differential state has positive tail mass");
    exact.back() = {
        std::sqrt(static_cast<double>(1.0L - assigned_mass)), 0.0};
    Normalize(exact);
    std::vector<std::complex<double>> approximate = exact;
    std::vector<std::uint64_t> basis_indices(kDimension);
    std::iota(basis_indices.begin(), basis_indices.end(), 0U);

    sparseq::AccuracyLedger ledger(contract);
    std::size_t committed_receipts = 0U;
    for (std::size_t step = 0U; step < kProjectionCount; ++step) {
      ApplyCommonMonomialStep(
          exact, 1U + step % 5U,
          0.03125 * static_cast<double>(step + 1U));
      ApplyCommonMonomialStep(
          approximate, 1U + step % 5U,
          0.03125 * static_cast<double>(step + 1U));

      const std::vector<std::complex<double>> pre_projection =
          approximate;
      const auto plan = sparseq::PlanAmplitudeRetainedMass(
          basis_indices, pre_projection,
          {1.0 - local_mass_cap},
          Context(ledger, 1000U * (contract_index + 1U) + step + 1U),
          ledger);
      if (plan.receipt.has_value()) {
        const auto candidate = ApplyAmplitudeProjection(
            basis_indices, pre_projection, plan);
        const long double local_fidelity =
            FullStateSquaredFidelity(pre_projection, candidate);
        Check(local_fidelity +
                  512.0L * std::numeric_limits<double>::epsilon() >=
              static_cast<long double>(
                  plan.receipt->debit.local_fidelity_squared_lower),
              "every amplitude projection satisfies its immutable receipt");
        Check(ledger.CommitPrepared(*plan.receipt),
              "sequential amplitude receipt commits");
        approximate = candidate;
        ++committed_receipts;
      } else {
        ledger.CommitExact(ledger.semantic_generation());
      }
    }

    Check(committed_receipts >= 2U,
          "each fidelity tier exercises repeated amplitude projections");
    const long double achieved =
        FullStateSquaredFidelity(exact, approximate);
    Check(achieved +
              2048.0L * std::numeric_limits<double>::epsilon() >=
          static_cast<long double>(contract.target_fidelity_squared),
          "cumulative amplitude ledger bounds common-state final fidelity");
    Check(ledger.cumulative_debit() <=
              contract.trace_distance_budget,
          "sequential amplitude receipts remain within cumulative budget");
  }
}

}  // namespace

int main() {
  TestBlockMassEvolutionAndEpochPlanning();
  TestValidation();
  TestExactContractFallback();
  TestContractBudgetOrdering();
  TestThresholdAndRetainedMassPolicies();
  TestDeterministicTies();
  TestNonFiniteFailClosed();
  TestSignedZeroAndSubnormal();
  TestEmptyNoOpAndZeroNorm();
  TestBudgetExhaustionAndTransactions();
  TestPendingReceiptGuard();
  TestAdversarialAndRandomFidelity();
  TestAmplitudeRetainedMassDeterminism();
  TestAmplitudeGranularityOpportunity();
  TestAmplitudeFailClosedAndExactZeros();
  TestAmplitudeSequentialCommonStateDifferential();
  std::cout << "approximation policy tests passed\n";
  return 0;
}
