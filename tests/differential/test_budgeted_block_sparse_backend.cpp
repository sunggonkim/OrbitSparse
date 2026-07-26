#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sparseq/budgeted_block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"

namespace {

using sparseq::AccuracyContract;
using sparseq::AccuracyContractId;
using sparseq::ApproximationMethod;
using sparseq::ApproximationPlanStatus;
using sparseq::BackendConfig;
using sparseq::BlockSparseBackend;
using sparseq::BudgetedBlockPolicyKind;
using sparseq::BudgetedBlockSparseBackend;
using sparseq::BudgetedBlockSparseConfig;
using sparseq::Control;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::MakeAccuracyContract;
using sparseq::PolicyDigest;
using sparseq::Precision;

constexpr double kPi = 3.141592653589793238462643383279502884;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  bool threw_expected = false;
  try {
    std::forward<Callable>(callable)();
  } catch (const Exception&) {
    threw_expected = true;
  }
  Check(threw_expected, message);
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return {"x",
          {target},
          std::move(controls),
          {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}}};
}

Gate H(std::uint32_t target, std::vector<Control> controls = {}) {
  const double scale = 1.0 / std::sqrt(2.0);
  return {"h",
          {target},
          std::move(controls),
          {{scale, 0.0}, {scale, 0.0}, {scale, 0.0}, {-scale, 0.0}}};
}

Gate Phase(std::uint32_t target, double angle) {
  return {"phase",
          {target},
          {},
          {{1.0, 0.0},
           {0.0, 0.0},
           {0.0, 0.0},
           {std::cos(angle), std::sin(angle)}}};
}

Gate Identity(std::uint32_t target) {
  return {"identity",
          {target},
          {},
          {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}}};
}

BackendConfig BackendConfiguration(
    Precision precision = Precision::kFp64) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.max_export_amplitudes = std::uint64_t{1} << 16;
  config.gate_trace_reserve = 64U;
  return config;
}

PolicyDigest TestDigest(std::uint8_t discriminator = 1U) {
  PolicyDigest digest{};
  digest[0] = discriminator;
  digest[1] = 0xA5U;
  digest[31] = 0x5AU;
  return digest;
}

BudgetedBlockSparseConfig ApproximateConfiguration(
    AccuracyContractId contract) {
  BudgetedBlockSparseConfig config;
  config.backend = BackendConfiguration();
  config.accuracy_contract = contract;
  config.policy_kind = BudgetedBlockPolicyKind::kRetainedMass;
  config.retained_mass.minimum_retained_mass_fraction = 0.0;
  config.approximation_interval = 1U;
  config.policy_digest =
      TestDigest(static_cast<std::uint8_t>(contract) + 1U);
  return config;
}

double NormalizedSquaredFidelity(
    const std::vector<std::complex<double>>& left,
    const std::vector<std::complex<double>>& right) {
  Check(left.size() == right.size(),
        "fidelity state dimensions must match");
  std::complex<long double> inner{};
  long double left_norm2 = 0.0L;
  long double right_norm2 = 0.0L;
  for (std::size_t index = 0U; index < left.size(); ++index) {
    const std::complex<long double> widened_left{
        static_cast<long double>(left[index].real()),
        static_cast<long double>(left[index].imag())};
    const std::complex<long double> widened_right{
        static_cast<long double>(right[index].real()),
        static_cast<long double>(right[index].imag())};
    inner += std::conj(widened_left) * widened_right;
    left_norm2 += std::norm(widened_left);
    right_norm2 += std::norm(widened_right);
  }
  Check(left_norm2 > 0.0L && right_norm2 > 0.0L,
        "fidelity requires nonzero states");
  const long double fidelity =
      std::norm(inner) / (left_norm2 * right_norm2);
  return static_cast<double>(std::clamp(fidelity, 0.0L, 1.0L));
}

void CheckStateNear(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected,
    double tolerance, const std::string& context) {
  Check(actual.size() == expected.size(),
        context + ": state dimensions differ");
  long double error2 = 0.0L;
  long double reference2 = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error2 += std::norm(
        std::complex<long double>{
            static_cast<long double>(actual[index].real() -
                                     expected[index].real()),
            static_cast<long double>(actual[index].imag() -
                                     expected[index].imag())});
    reference2 += std::norm(
        std::complex<long double>{
            static_cast<long double>(expected[index].real()),
            static_cast<long double>(expected[index].imag())});
  }
  const long double denominator = std::max(reference2, 1.0L);
  const double relative_error =
      static_cast<double>(std::sqrt(error2 / denominator));
  Check(relative_error <= tolerance,
        context + ": relative L2 error " +
            std::to_string(relative_error));
}

std::vector<std::complex<double>> MultiScaleBlockState(
    std::uint32_t num_qubits) {
  const std::size_t state_size =
      std::size_t{1} << num_qubits;
  std::vector<std::complex<double>> state(state_size);
  // One populated amplitude per four-amplitude block. The small masses span
  // all fidelity contracts while summing exactly to one.
  const std::vector<double> small_masses{
      0.000001, 0.000010, 0.000050, 0.000200,
      0.001000, 0.005000, 0.020000, 0.070000};
  double small_total = 0.0;
  for (const double mass : small_masses) {
    small_total += mass;
  }
  state[0] = {std::sqrt(1.0 - small_total), 0.0};
  for (std::size_t index = 0U; index < small_masses.size();
       ++index) {
    const std::size_t amplitude_index = (index + 1U) * 4U;
    Check(amplitude_index < state.size(),
          "test state exceeds state-vector dimension");
    state[amplitude_index] = {std::sqrt(small_masses[index]), 0.0};
  }
  return state;
}

void CheckPerGateContract(
    AccuracyContractId contract_id, bool adverse) {
  constexpr std::uint32_t kQubits = 6U;
  const AccuracyContract contract = MakeAccuracyContract(contract_id);
  BudgetedBlockSparseBackend approximate(
      ApproximateConfiguration(contract_id));
  DenseBackend ideal(BackendConfiguration());
  approximate.Initialize(kQubits);
  ideal.Initialize(kQubits);
  const std::vector<std::complex<double>> initial =
      MultiScaleBlockState(kQubits);
  approximate.ImportState(initial);
  ideal.ImportState(initial);

  const std::vector<Gate> favorable{
      Phase(0U, kPi / 7.0), X(1U), Phase(1U, -kPi / 9.0),
      X(0U), Identity(1U)};
  const std::vector<Gate> adverse_gates{
      H(2U), H(4U), Phase(5U, kPi / 5.0), H(3U), H(2U)};
  const std::vector<Gate>& gates =
      adverse ? adverse_gates : favorable;

  std::size_t expected_receipts = 0U;
  for (std::size_t gate_index = 0U; gate_index < gates.size();
       ++gate_index) {
    ideal.ApplyGate(gates[gate_index]);
    approximate.ApplyGate(gates[gate_index]);
    const double fidelity = NormalizedSquaredFidelity(
        ideal.ExportState(), approximate.ExportState());
    Check(fidelity + 2.0e-13 >=
              contract.target_fidelity_squared,
          "per-gate squared fidelity fell below " +
              std::string(sparseq::ToString(contract_id)) +
              (adverse ? " on adverse circuit" :
                         " on favorable circuit"));
    Check(approximate.ledger().cumulative_debit() <=
              contract.trace_distance_budget,
          "ledger exceeded the immutable trace-distance budget");
    Check(approximate.ledger().semantic_generation() ==
              static_cast<std::uint64_t>(gate_index + 1U),
          "each gate must advance semantic generation once");
    if (approximate.last_plan().has_value() &&
        approximate.last_plan()->receipt.has_value()) {
      expected_receipts =
          approximate.ledger().receipts().size();
      const auto& receipt =
          approximate.ledger().receipts().back();
      Check(receipt.post_semantic_generation ==
                receipt.pre_semantic_generation + 1U,
            "receipt generations must be consecutive");
      Check(receipt.contract_id == contract_id,
            "receipt must bind the active accuracy contract");
    }
  }

  Check(!approximate.ledger().receipts().empty(),
        "multi-scale state must produce an admitted projection for " +
            std::string(sparseq::ToString(contract_id)));
  Check(expected_receipts ==
            approximate.ledger().receipts().size(),
        "observed receipt count must match the ledger");
  Check(approximate.approximation_counters().
            approximation_commits ==
            approximate.ledger().receipts().size(),
        "approximation counter must match committed receipts");
  Check(approximate.stats().gates_applied == gates.size() &&
            approximate.stats().gate_traces.size() == gates.size(),
        "wrapper statistics must survive candidate replacement");
}

void TestExactModeRandomizedDifferential() {
  std::mt19937_64 generator(0x5EEDB10CULL);
  for (std::uint32_t qubits = 2U; qubits <= 8U; ++qubits) {
    BudgetedBlockSparseConfig config;
    config.backend = BackendConfiguration();
    config.accuracy_contract = AccuracyContractId::kExact;
    BudgetedBlockSparseBackend exact(config);
    DenseBackend ideal(config.backend);
    exact.Initialize(qubits);
    ideal.Initialize(qubits);

    for (std::size_t gate_index = 0U; gate_index < 40U;
         ++gate_index) {
      const std::uint32_t target =
          static_cast<std::uint32_t>(generator() % qubits);
      Gate gate;
      switch (generator() % 4U) {
        case 0U:
          gate = X(target);
          break;
        case 1U:
          gate = H(target);
          break;
        case 2U: {
          const double angle =
              static_cast<double>(generator() % 1000U) *
              (2.0 * kPi / 1000.0);
          gate = Phase(target, angle);
          break;
        }
        default: {
          std::uint32_t control =
              static_cast<std::uint32_t>(generator() % qubits);
          if (control == target) {
            control = (control + 1U) % qubits;
          }
          gate = X(target, {{control, (generator() & 1U) != 0U}});
          break;
        }
      }
      ideal.ApplyGate(gate);
      exact.ApplyGate(gate);
      CheckStateNear(exact.ExportState(), ideal.ExportState(), 2.0e-12,
                     "exact randomized q=" +
                         std::to_string(qubits) + " gate=" +
                         std::to_string(gate_index));
      Check(exact.ledger().semantic_generation() ==
                static_cast<std::uint64_t>(gate_index + 1U),
            "exact mode generation must track gates");
    }
    Check(exact.ledger().receipts().empty(),
          "exact mode must never create a receipt");
    Check(exact.approximation_counters().
              exact_contract_commits == 40U,
          "exact mode must account every exact gate");
    Check(exact.approximation_counters().policy_attempts == 0U,
          "exact mode must not invoke deletion policy");
  }
}

void TestAllAccuracyContractsAndCircuitShapes() {
  const std::vector<AccuracyContractId> contracts{
      AccuracyContractId::kF9999, AccuracyContractId::kF99,
      AccuracyContractId::kF95, AccuracyContractId::kF90};
  for (const AccuracyContractId contract : contracts) {
    CheckPerGateContract(contract, false);
    CheckPerGateContract(contract, true);
  }
}

void TestBlockL2PolicyAndInterval() {
  BudgetedBlockSparseConfig config =
      ApproximateConfiguration(AccuracyContractId::kF90);
  config.policy_kind =
      BudgetedBlockPolicyKind::kBlockL2Threshold;
  config.block_l2_threshold.maximum_block_l2_norm =
      std::sqrt(0.02L);
  config.approximation_interval = 2U;
  config.policy_digest = TestDigest(0x42U);

  BudgetedBlockSparseBackend backend(config);
  backend.Initialize(4U);
  std::vector<std::complex<double>> state(16U);
  state[0] = {std::sqrt(0.98), 0.0};
  state[4] = {std::sqrt(0.01), 0.0};
  state[8] = {std::sqrt(0.009), 0.0};
  state[12] = {std::sqrt(0.001), 0.0};
  backend.ImportState(state);

  backend.ApplyGate(Identity(0U));
  Check(!backend.last_plan().has_value() &&
            backend.ledger().semantic_generation() == 1U,
        "interval-skipped gate must commit exactly without a plan");
  backend.ApplyGate(Identity(0U));
  Check(backend.last_plan().has_value() &&
            backend.last_plan()->receipt.has_value(),
        "second gate must admit a block-L2 projection");
  Check(backend.last_plan()->method ==
            ApproximationMethod::kBlockNorm,
        "plan must record the block-L2 method");
  Check(backend.approximation_counters().
            interval_exact_commits == 1U &&
            backend.approximation_counters().
                    approximation_commits == 1U,
        "interval and approximation counters must be distinct");
}

void TestBudgetExhaustionFallsBackExactly() {
  BudgetedBlockSparseBackend backend(
      ApproximateConfiguration(AccuracyContractId::kF90));
  backend.Initialize(4U);
  std::vector<std::complex<double>> state(16U);
  state[0] = {std::sqrt(0.88), 0.0};
  state[4] = {0.2, 0.0};
  state[8] = {0.2, 0.0};
  state[12] = {0.2, 0.0};
  backend.ImportState(state);

  backend.ApplyGate(Identity(0U));
  Check(backend.ledger().receipts().size() == 1U,
        "first projection must consume part of the budget");
  const double debit_after_first =
      backend.ledger().cumulative_debit();
  const std::vector<std::complex<double>> before_second =
      backend.ExportState();

  backend.ApplyGate(Identity(0U));
  Check(backend.ledger().receipts().size() == 1U &&
            backend.ledger().cumulative_debit() ==
                debit_after_first,
        "budget fallback must not create or debit a receipt");
  Check(backend.last_plan().has_value() &&
            backend.last_plan()->status ==
                ApproximationPlanStatus::kBudgetFallback,
        "second projection must report budget fallback");
  Check(backend.ExportState() == before_second,
        "budget fallback must preserve the exact gate result");
  Check(backend.ledger().semantic_generation() == 2U,
        "budget fallback remains a semantic exact commit");
}

void TestZeroAndNonFiniteFailClosed() {
  BudgetedBlockSparseBackend zero(
      ApproximateConfiguration(AccuracyContractId::kF90));
  zero.Initialize(4U);
  const std::vector<std::complex<double>> zero_state(16U);
  zero.ImportState(zero_state);
  zero.ApplyGate(Identity(0U));
  Check(zero.ledger().receipts().empty() &&
            zero.ledger().semantic_generation() == 1U,
        "zero state must never produce a deliberate deletion receipt");
  const std::vector<std::complex<double>> exported_zero =
      zero.ExportState();
  Check(std::all_of(
            exported_zero.begin(), exported_zero.end(),
            [](const std::complex<double>& value) {
              return value.real() == 0.0 && value.imag() == 0.0;
            }),
        "zero state must remain zero");
  CheckThrows<std::domain_error>(
      [&zero] { static_cast<void>(zero.Sample(1U, 9U)); },
      "zero state sampling must fail explicitly");

  BudgetedBlockSparseBackend nonfinite(
      ApproximateConfiguration(AccuracyContractId::kF90));
  nonfinite.Initialize(4U);
  std::vector<std::complex<double>> nonfinite_state(16U);
  nonfinite_state[0] = {1.0, 0.0};
  nonfinite_state[4] = {
      std::numeric_limits<double>::quiet_NaN(), 0.0};
  nonfinite.ImportState(nonfinite_state);
  nonfinite.ApplyGate(Identity(0U));
  Check(nonfinite.last_plan().has_value() &&
            nonfinite.last_plan()->status ==
                ApproximationPlanStatus::kNonFiniteFallback,
        "non-finite payload must fail closed to an exact commit");
  Check(nonfinite.ledger().receipts().empty() &&
            !nonfinite.poisoned(),
        "non-finite fallback must not publish a receipt or poison");
  CheckThrows<std::domain_error>(
      [&nonfinite] {
        static_cast<void>(nonfinite.Sample(1U, 17U));
      },
      "non-finite state sampling must fail explicitly");
}

void TestSamplingExportAndImportReset() {
  BudgetedBlockSparseConfig config;
  config.backend = BackendConfiguration();
  config.accuracy_contract = AccuracyContractId::kExact;
  BudgetedBlockSparseBackend backend(config);
  backend.Initialize(5U);
  backend.ApplyGate(X(4U));
  const std::vector<std::complex<double>> state =
      backend.ExportState();
  Check(state[16] == std::complex<double>{1.0, 0.0},
        "export must expose the delegated exact state");
  const std::vector<std::uint64_t> samples =
      backend.Sample(64U, 12345U);
  Check(std::all_of(samples.begin(), samples.end(),
                    [](std::uint64_t sample) {
                      return sample == 16U;
                    }),
        "basis-state samples must be deterministic");

  std::vector<std::complex<double>> replacement(32U);
  replacement[3] = {1.0, 0.0};
  backend.ImportState(replacement);
  Check(backend.ledger().semantic_generation() == 0U &&
            backend.stats().gates_applied == 0U &&
            backend.approximation_counters().exact_commits == 0U,
        "ImportState must begin a fresh evidence run");
  Check(backend.Amplitude(3U) ==
            std::complex<double>{1.0, 0.0},
        "replacement state must be observable");
}

void TestStrictErrorsAndPoisonLifecycle() {
  BudgetedBlockSparseConfig invalid_interval;
  invalid_interval.approximation_interval = 0U;
  CheckThrows<std::invalid_argument>(
      [&invalid_interval] {
        BudgetedBlockSparseBackend backend(invalid_interval);
        static_cast<void>(backend);
      },
      "zero approximation interval must be rejected");

  BudgetedBlockSparseConfig zero_digest =
      ApproximateConfiguration(AccuracyContractId::kF99);
  zero_digest.policy_digest = {};
  CheckThrows<std::invalid_argument>(
      [&zero_digest] {
        BudgetedBlockSparseBackend backend(zero_digest);
        static_cast<void>(backend);
      },
      "unbound approximate policy must be rejected");

  BudgetedBlockSparseConfig fp32 =
      ApproximateConfiguration(AccuracyContractId::kF99);
  fp32.backend.precision = Precision::kFp32;
  CheckThrows<std::invalid_argument>(
      [&fp32] {
        BudgetedBlockSparseBackend backend(fp32);
        static_cast<void>(backend);
      },
      "unledgered fp32 quantization must be rejected");

  BudgetedBlockSparseConfig exact_config;
  exact_config.backend = BackendConfiguration();
  exact_config.accuracy_contract = AccuracyContractId::kExact;
  BudgetedBlockSparseBackend backend(exact_config);
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.ExportState()); },
      "export before initialization must fail");
  CheckThrows<std::logic_error>(
      [&backend] { backend.ApplyGate(X(0U)); },
      "gate before initialization must fail");

  backend.Initialize(4U);
  const std::vector<std::complex<double>> initial =
      backend.ExportState();
  CheckThrows<std::out_of_range>(
      [&backend] {
        backend.ApplyGate(
            {"bad", {4U}, {},
             {{1.0, 0.0}, {0.0, 0.0},
              {0.0, 0.0}, {1.0, 0.0}}});
      },
      "invalid gate must be rejected before publication");
  Check(!backend.poisoned() &&
            backend.ExportState() == initial,
        "pre-publication validation failure must remain recoverable");
  CheckThrows<std::invalid_argument>(
      [&backend] {
        const std::vector<std::complex<double>> wrong(15U);
        backend.ImportState(wrong);
      },
      "wrong import dimension must fail");
  Check(backend.ExportState() == initial,
        "failed replacement import must preserve the current state");

  BlockSparseBackend::SetAllocationFailureCountdownForTesting(0);
  CheckThrows<std::bad_alloc>(
      [&backend] { backend.ApplyGate(H(3U)); },
      "exact backend allocation failure must propagate");
  BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
  Check(!backend.poisoned() &&
            backend.ExportState() == initial,
        "strong exact-backend rollback must not poison the wrapper");

  BudgetedBlockSparseBackend::SetPostExactFailureForTesting(true);
  CheckThrows<std::runtime_error>(
      [&backend] { backend.ApplyGate(X(0U)); },
      "post-exact injected failure must propagate");
  Check(backend.poisoned() &&
            backend.approximation_counters().
                    poisoned_failures == 1U,
        "post-publication failure must poison the wrapper");
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.Amplitude(0U)); },
      "poisoned state must not be readable");
  CheckThrows<std::logic_error>(
      [&backend] { backend.ApplyGate(X(0U)); },
      "poisoned state must not execute");

  backend.Initialize(4U);
  Check(!backend.poisoned() &&
            backend.ledger().semantic_generation() == 0U &&
            backend.ExportState() == initial,
        "Initialize must be the explicit poison recovery boundary");
}

}  // namespace

int main() {
  try {
    TestExactModeRandomizedDifferential();
    TestAllAccuracyContractsAndCircuitShapes();
    TestBlockL2PolicyAndInterval();
    TestBudgetExhaustionFallsBackExactly();
    TestZeroAndNonFiniteFailClosed();
    TestSamplingExportAndImportReset();
    TestStrictErrorsAndPoisonLifecycle();
    std::cout << "budgeted block-sparse backend tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    BlockSparseBackend::SetAllocationFailureCountdownForTesting(-1);
    BudgetedBlockSparseBackend::SetPostExactFailureForTesting(false);
    std::cerr << "budgeted block-sparse backend test failure: "
              << error.what() << '\n';
    return 1;
  }
}
