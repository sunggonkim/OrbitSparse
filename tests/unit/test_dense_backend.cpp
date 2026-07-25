#include "sparseq/dense_backend.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::BackendConfig;
using sparseq::Control;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " + error.what() + ")");
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

bool Near(std::complex<double> lhs, std::complex<double> rhs,
          double tolerance = 1.0e-12) {
  return std::abs(lhs - rhs) <= tolerance;
}

Gate MakeGate(std::string name, std::vector<std::uint32_t> targets,
              std::vector<std::complex<double>> matrix,
              std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = std::move(name);
  gate.targets = std::move(targets);
  gate.controls = std::move(controls);
  gate.matrix = std::move(matrix);
  return gate;
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("x", {target}, {{0.0, 0.0}, {1.0, 0.0},
                                  {1.0, 0.0}, {0.0, 0.0}},
                  std::move(controls));
}

Gate Identity(std::uint32_t target) {
  return MakeGate("identity", {target}, {{1.0, 0.0}, {0.0, 0.0},
                                         {0.0, 0.0}, {1.0, 0.0}});
}

void TestTypeValidation() {
  Check(sparseq::ParsePrecision("fp32") == Precision::kFp32,
        "fp32 parses");
  Check(sparseq::ParsePrecision("fp64") == Precision::kFp64,
        "fp64 parses");
  Check(std::string(sparseq::ToString(Precision::kFp32)) == "fp32",
        "fp32 formats");
  CheckThrows<std::invalid_argument>(
      [] { static_cast<void>(sparseq::ParsePrecision("float")); },
      "invalid precision is rejected");

  X(0).Validate(2);
  CheckThrows<std::invalid_argument>(
      [] { MakeGate("none", {}, {}).Validate(2); },
      "zero-target gate is rejected");
  CheckThrows<std::invalid_argument>(
      [] {
        MakeGate("three", {0, 1, 2},
                 std::vector<std::complex<double>>(64))
            .Validate(3);
      },
      "three-target gate is rejected");
  CheckThrows<std::invalid_argument>(
      [] {
        MakeGate("duplicate", {0, 0},
                 std::vector<std::complex<double>>(16))
            .Validate(2);
      },
      "duplicate targets are rejected");
  CheckThrows<std::out_of_range>([] { X(2).Validate(2); },
                                 "out-of-range target is rejected");
  CheckThrows<std::invalid_argument>(
      [] { MakeGate("bad-matrix", {0}, {{1.0, 0.0}}).Validate(1); },
      "bad matrix dimensions are rejected");
  CheckThrows<std::invalid_argument>(
      [] {
        MakeGate("non-unitary", {0},
                 {{0.0, 0.0}, {0.0, 0.0},
                  {0.0, 0.0}, {0.0, 0.0}})
            .Validate(1);
      },
      "non-unitary matrices are rejected");
  CheckThrows<std::invalid_argument>(
      [] {
        MakeGate("non-finite", {0},
                 {{1.0, 0.0}, {0.0, 0.0},
                  {0.0, 0.0},
                  {std::numeric_limits<double>::quiet_NaN(), 0.0}})
            .Validate(1);
      },
      "non-finite matrices are rejected");
  CheckThrows<std::invalid_argument>(
      [] { X(0, {{0, true}}).Validate(2); },
      "target-control overlap is rejected");
  CheckThrows<std::invalid_argument>(
      [] { X(0, {{1, true}, {1, false}}).Validate(3); },
      "duplicate controls are rejected");
  CheckThrows<std::invalid_argument>(
      [] {
        Gate embedded_nul = X(0);
        embedded_nul.name = std::string("x\0hidden", 8U);
        embedded_nul.Validate(1);
      },
      "embedded NUL gate names are rejected");

  sparseq::Circuit circuit;
  circuit.num_qubits = 63;
  CheckThrows<std::invalid_argument>([&circuit] { circuit.Validate(); },
                                     "63-qubit circuit is rejected");
}

void TestInitializationAndImport() {
  DenseBackend backend(BackendConfig{.precision = Precision::kFp64});
  Check(backend.name() == "cpu_reference", "backend name is stable");
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.Amplitude(0)); },
                                "uninitialized access is rejected");

  backend.Initialize(3);
  Check(backend.num_qubits() == 3, "qubit count is reported");
  Check(Near(backend.Amplitude(0), {1.0, 0.0}),
        "Initialize prepares |0>");
  for (std::uint64_t index = 1; index < 8; ++index) {
    Check(Near(backend.Amplitude(index), {0.0, 0.0}),
          "nonzero basis states initialize to zero");
  }
  CheckThrows<std::out_of_range>(
      [&backend] { static_cast<void>(backend.Amplitude(8)); },
                                 "amplitude bounds are checked");
  Check(backend.stats().gates_applied == 0,
        "initialization resets gate statistics");
  Check(backend.stats().peak_allocated_bytes == 8U * sizeof(std::complex<double>),
        "FP64 allocated bytes are reported");

  const std::vector<std::complex<double>> imported = {
      {0.0, 0.0}, {0.25, -0.5}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0},   {0.0, 0.0}, {0.75, 0.5}};
  backend.ImportState(imported);
  Check(Near(backend.Amplitude(1), imported[1]), "FP64 import is exact");
  Check(Near(backend.Amplitude(7), imported[7]), "last amplitude imports");
  Check(backend.ExportState() == imported, "FP64 export round-trips");
  CheckThrows<std::invalid_argument>(
      [&backend] {
        const std::vector<std::complex<double>> wrong(7);
        backend.ImportState(wrong);
      },
      "wrong import size is rejected");

  BackendConfig fp32_config;
  fp32_config.precision = Precision::kFp32;
  DenseBackend fp32(fp32_config);
  fp32.Initialize(1);
  const std::vector<std::complex<double>> fp32_input = {
      {1.0 / 3.0, -1.0 / 7.0}, {2.0 / 3.0, 1.0 / 11.0}};
  fp32.ImportState(fp32_input);
  const std::complex<double> expected{
      static_cast<double>(static_cast<float>(fp32_input[0].real())),
      static_cast<double>(static_cast<float>(fp32_input[0].imag()))};
  Check(fp32.Amplitude(0) == expected,
        "FP32 import applies one well-defined narrowing conversion");
  Check(fp32.stats().peak_allocated_bytes == 2U * sizeof(std::complex<float>),
        "FP32 allocated bytes are reported");

  CheckThrows<std::invalid_argument>([&fp32] { fp32.Initialize(63); },
                                     "n >= 63 is rejected before shifting");
  CheckThrows<std::length_error>([&fp32] { fp32.Initialize(62); },
                                 "unrepresentable state byte size is rejected");

  BackendConfig capped_config;
  capped_config.max_export_amplitudes = 2;
  DenseBackend capped(capped_config);
  capped.Initialize(2);
  CheckThrows<std::length_error>(
      [&capped] { static_cast<void>(capped.ExportState()); },
                                 "export amplitude cap is enforced");
}

void TestOneTargetAndControls() {
  DenseBackend backend;
  backend.Initialize(3);
  backend.ApplyGate(X(2));
  Check(Near(backend.Amplitude(4), {1.0, 0.0}),
        "X applies to a high target bit");

  backend.Initialize(3);
  backend.ApplyGate(X(0, {{1, false}}));
  Check(Near(backend.Amplitude(1), {1.0, 0.0}),
        "zero-valued control enables a gate");
  backend.ApplyGate(X(2, {{1, true}}));
  Check(Near(backend.Amplitude(1), {1.0, 0.0}),
        "unsatisfied one-valued control leaves state unchanged");
  backend.ApplyGate(X(1));
  backend.ApplyGate(X(2, {{0, true}, {1, true}}));
  Check(Near(backend.Amplitude(7), {1.0, 0.0}),
        "multiple satisfied controls enable a gate");

  const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
  const Gate hadamard = MakeGate(
      "h", {1}, {{inverse_sqrt_two, 0.0}, {inverse_sqrt_two, 0.0},
                 {inverse_sqrt_two, 0.0}, {-inverse_sqrt_two, 0.0}});
  backend.Initialize(2);
  backend.ApplyGate(hadamard);
  Check(Near(backend.Amplitude(0), {inverse_sqrt_two, 0.0}),
        "row-major H output row zero is correct");
  Check(Near(backend.Amplitude(2), {inverse_sqrt_two, 0.0}),
        "row-major H output row one is correct");
}

void TestTwoTargetOrdering() {
  DenseBackend backend;
  backend.Initialize(3);
  backend.ApplyGate(X(0));

  const Gate swap = MakeGate(
      "swap", {0, 2},
      {{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}});
  backend.ApplyGate(swap);
  Check(Near(backend.Amplitude(4), {1.0, 0.0}),
        "targets[0] is the matrix sub-index least-significant bit");
  Check(Near(backend.Amplitude(1), {0.0, 0.0}),
        "two-target operation updates in-place safely");

  const auto& stats = backend.stats();
  Check(stats.gates_applied == 2, "gate count is tracked");
  Check(stats.gate_traces.size() == 2, "one trace is emitted per gate");
  Check(stats.gate_traces[1].candidate_orbits == 2,
        "two-target candidate orbit count is correct");
  Check(stats.gate_traces[1].nonzero_amplitudes == 1,
        "exact nonzero amplitude count is reported");
  Check(stats.total_elapsed_ns >= 0.0, "elapsed time is nonnegative");
}

void TestExactNonzeroAccounting() {
  DenseBackend backend;
  backend.Initialize(2);
  const double negative_zero = -0.0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::complex<double>> state = {
      {negative_zero, 0.0}, {1.0, 0.0}, {nan, 0.0}, {0.0, -0.0}};
  backend.ImportState(state);
  backend.ApplyGate(Identity(0));
  Check(backend.stats().gate_traces.back().nonzero_amplitudes == 3,
        "signed zero is zero while IEEE NaN results remain active");

  BackendConfig no_count_config;
  no_count_config.trace_nonzero_amplitudes = false;
  DenseBackend no_count(no_count_config);
  no_count.Initialize(1);
  no_count.ApplyGate(Identity(0));
  Check(no_count.stats().gate_traces.back().nonzero_amplitudes == 0,
        "nonzero tracing can be disabled");
}

void TestDenseRepresentationBlockAccounting() {
  BackendConfig config;
  config.block_bits = 1U;
  DenseBackend backend(config);
  backend.Initialize(3U);
  backend.ApplyGate(X(0U));
  const auto& trace = backend.stats().gate_traces.back();
  Check(trace.input_active_blocks == 4U && trace.active_blocks == 4U,
        "dense trace materializes every configured logical block");
}

void TestSampling() {
  DenseBackend backend;
  backend.Initialize(2);
  const std::vector<std::complex<double>> state = {
      {0.5, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {std::sqrt(0.75), 0.0}};
  backend.ImportState(state);
  const std::vector<std::uint64_t> first = backend.Sample(20000, 42);
  const std::vector<std::uint64_t> second = backend.Sample(20000, 42);
  Check(first == second, "sampling is deterministic for a fixed seed");
  const std::size_t threes = static_cast<std::size_t>(
      std::count(first.begin(), first.end(), std::uint64_t{3}));
  const bool only_expected = std::all_of(
      first.begin(), first.end(),
      [](std::uint64_t value) { return value == 0U || value == 3U; });
  Check(only_expected, "zero-probability outcomes are never sampled");
  const double fraction = static_cast<double>(threes) /
                          static_cast<double>(first.size());
  Check(fraction > 0.72 && fraction < 0.78,
        "sampling follows squared amplitude probabilities");
  Check(backend.Sample(0, 7).empty(), "zero samples returns an empty result");

  std::vector<std::complex<double>> tiny_state(4, {0.0, 0.0});
  tiny_state[1] = {std::numeric_limits<double>::denorm_min(), 0.0};
  backend.ImportState(tiny_state);
  const auto tiny_samples = backend.Sample(16, 8);
  Check(std::all_of(tiny_samples.begin(), tiny_samples.end(),
                    [](std::uint64_t value) { return value == 1U; }),
        "sampling scales subnormal finite amplitudes");

  std::vector<std::complex<double>> huge_state(4, {0.0, 0.0});
  huge_state[2] = {std::numeric_limits<double>::max(),
                   std::numeric_limits<double>::max()};
  backend.ImportState(huge_state);
  const auto huge_samples = backend.Sample(16, 9);
  Check(std::all_of(huge_samples.begin(), huge_samples.end(),
                    [](std::uint64_t value) { return value == 2U; }),
        "sampling scales finite components whose magnitude would overflow");

  const std::vector<std::complex<double>> zero_state(4);
  backend.ImportState(zero_state);
  CheckThrows<std::domain_error>(
      [&backend] { static_cast<void>(backend.Sample(1, 0)); },
                                 "zero-norm sampling is rejected");
  std::vector<std::complex<double>> invalid_state(4);
  invalid_state[0] = {std::numeric_limits<double>::infinity(), 0.0};
  backend.ImportState(invalid_state);
  CheckThrows<std::domain_error>(
      [&backend] { static_cast<void>(backend.Sample(1, 0)); },
                                 "non-finite sampling is rejected");
}

void TestMoveSafety() {
  DenseBackend source;
  source.Initialize(2U);
  source.ApplyGate(X(1U));
  DenseBackend destination(std::move(source));
  Check(destination.Amplitude(2U) == std::complex<double>{1.0, 0.0},
        "move construction preserves the dense state");
  Check(source.num_qubits() == 0U,
        "moved-from dense backend reports no initialized state");
  CheckThrows<std::logic_error>(
      [&source] { static_cast<void>(source.ExportState()); },
      "moved-from dense backend rejects state access");

  DenseBackend assigned;
  assigned = std::move(destination);
  Check(assigned.Amplitude(2U) == std::complex<double>{1.0, 0.0},
        "move assignment preserves the dense state");
  CheckThrows<std::logic_error>(
      [&destination] { static_cast<void>(destination.Amplitude(0U)); },
      "move-assigned dense source rejects state access");
}

}  // namespace

int main() {
  TestTypeValidation();
  TestInitializationAndImport();
  TestOneTargetAndControls();
  TestTwoTargetOrdering();
  TestExactNonzeroAccounting();
  TestDenseRepresentationBlockAccounting();
  TestSampling();
  TestMoveSafety();

  if (failures != 0) {
    std::cerr << failures << " dense backend test(s) failed\n";
    return 1;
  }
  std::cout << "dense backend tests passed\n";
  return 0;
}
