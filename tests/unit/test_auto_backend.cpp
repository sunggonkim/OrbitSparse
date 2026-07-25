#include "sparseq/auto_backend.hpp"

#include <complex>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

sparseq::Gate X(std::uint32_t target) {
  return {"x",
          {target},
          {},
          {{0.0, 0.0}, {1.0, 0.0},
           {1.0, 0.0}, {0.0, 0.0}}};
}

sparseq::AutoCalibrationModel DenseAlwaysWins() {
  return {{{0.0, 2.0, 1.0}, {1.0, 2.0, 1.0}}};
}

void TestPostCommitConversionFailureIsNotRetried() {
  sparseq::BackendConfig config;
  config.precision = sparseq::Precision::kFp64;
  config.block_bits = 1U;
  sparseq::AutoBackend automatic(config, DenseAlwaysWins());
  automatic.Initialize(60U);

  for (std::uint32_t gate = 0U; gate < 3U; ++gate) {
    automatic.ApplyGate(X(0U));
  }
  Check(!automatic.using_dense_backend(),
        "unrepresentable dense state remains sparse");
  Check(automatic.conversion_disabled(),
        "failed dense materialization disables future attempts");
  Check(automatic.conversion_disable_events() == 1U,
        "conversion failure is recorded exactly once");
  Check(!automatic.conversion_disabled_reason().empty(),
        "conversion failure exposes a stable reason");
  Check(automatic.stats().gates_applied == 3U &&
            automatic.stats().gate_traces.size() == 3U,
        "trigger gate is committed and accounted exactly once");
  Check(automatic.Amplitude(1U) == std::complex<double>{1.0, 0.0},
        "three X gates leave the committed sparse state at |1>");

  automatic.ApplyGate(X(0U));
  Check(automatic.stats().gates_applied == 4U &&
            automatic.conversion_disable_events() == 1U,
        "later gates execute without retrying conversion");
  Check(automatic.Amplitude(0U) == std::complex<double>{1.0, 0.0},
        "post-disable gate applies once rather than being duplicated");
}

void TestMoveSafety() {
  sparseq::BackendConfig config;
  config.block_bits = 2U;
  sparseq::AutoBackend source(config, DenseAlwaysWins());
  source.Initialize(4U);
  source.ApplyGate(X(3U));

  sparseq::AutoBackend destination(std::move(source));
  Check(destination.Amplitude(8U) == std::complex<double>{1.0, 0.0},
        "auto move construction preserves sparse state");
  Check(source.num_qubits() == 0U,
        "moved-from auto backend reports no initialized state");
  bool rejected = false;
  try {
    static_cast<void>(source.ExportState());
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Check(rejected, "moved-from auto backend rejects state access");
}

}  // namespace

int main() {
  try {
    TestPostCommitConversionFailureIsNotRetried();
    TestMoveSafety();
  } catch (const std::exception& error) {
    std::cerr << "test_auto_backend: unexpected exception: " << error.what()
              << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cerr << failures << " auto backend test(s) failed\n";
    return 1;
  }
  std::cout << "auto backend tests passed\n";
  return 0;
}
