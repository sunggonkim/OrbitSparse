#include "sparseq/cuda_backend.hpp"
#include "sparseq/custatevec_backend.hpp"
#include "sparseq/dense_backend.hpp"

#include <cuda_runtime_api.h>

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

namespace {

using sparseq::BackendConfig;
using sparseq::Control;
using sparseq::CuStateVecBackend;
using sparseq::CudaBackend;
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
    Check(false, message + " (wrong exception: " + error.what() + ')');
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

Gate OneTarget(std::string name, std::uint32_t target,
               std::vector<std::complex<double>> matrix,
               std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = std::move(name);
  gate.targets = {target};
  gate.controls = std::move(controls);
  gate.matrix = std::move(matrix);
  return gate;
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return OneTarget("x", target,
                   {{0.0, 0.0}, {1.0, 0.0},
                    {1.0, 0.0}, {0.0, 0.0}},
                   std::move(controls));
}

Gate H(std::uint32_t target, std::vector<Control> controls = {}) {
  const double scale = 1.0 / std::sqrt(2.0);
  return OneTarget("h", target,
                   {{scale, 0.0}, {scale, 0.0},
                    {scale, 0.0}, {-scale, 0.0}},
                   std::move(controls));
}

Gate Rz(std::uint32_t target, double angle,
        std::vector<Control> controls = {}) {
  return OneTarget(
      "rz", target,
      {std::polar(1.0, -angle / 2.0), {0.0, 0.0},
       {0.0, 0.0}, std::polar(1.0, angle / 2.0)},
      std::move(controls));
}

Gate Swap(std::uint32_t target0, std::uint32_t target1,
          std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "swap";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
  };
  return gate;
}

Gate AsymmetricCnot(std::uint32_t target0, std::uint32_t target1) {
  Gate gate;
  gate.name = "asymmetric_cnot";
  gate.targets = {target0, target1};
  // Matrix bit zero is targets[0]. This matrix flips targets[0] iff
  // targets[1] is one, so target sorting or reversal changes the result.
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
  };
  return gate;
}

Gate PhasedCycle(std::uint32_t target0, std::uint32_t target1,
                 std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "phased_cycle";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix.assign(16U, {0.0, 0.0});
  gate.matrix[2U * 4U] = {0.0, 1.0};
  gate.matrix[1U] = {-1.0, 0.0};
  gate.matrix[3U * 4U + 2U] = {0.0, -1.0};
  gate.matrix[1U * 4U + 3U] = {1.0, 0.0};
  return gate;
}

std::vector<std::complex<double>> MakeNormalizedState(
    std::uint32_t num_qubits, std::uint64_t seed) {
  const std::size_t count = std::size_t{1} << num_qubits;
  std::mt19937_64 generator(seed);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  std::vector<std::complex<double>> state(count);
  long double norm = 0.0L;
  for (std::complex<double>& amplitude : state) {
    amplitude = {distribution(generator), distribution(generator)};
    norm += static_cast<long double>(std::norm(amplitude));
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(norm));
  for (std::complex<double>& amplitude : state) {
    amplitude *= scale;
  }
  return state;
}

double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::infinity();
  }
  long double error_squared = 0.0L;
  long double reference_squared = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error_squared +=
        static_cast<long double>(std::norm(actual[index] - expected[index]));
    reference_squared +=
        static_cast<long double>(std::norm(expected[index]));
  }
  return std::sqrt(
      static_cast<double>(error_squared /
                          std::max(reference_squared, 1.0e-300L)));
}

void CompareState(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected,
                  double tolerance, const std::string& message) {
  const double relative_l2 = RelativeL2(actual, expected);
  Check(relative_l2 <= tolerance,
        message + " relative-L2=" + std::to_string(relative_l2));
}

std::vector<Gate> CoverageGates(std::uint32_t num_qubits) {
  const std::uint32_t high = num_qubits - 1U;
  const std::uint32_t middle = num_qubits / 2U;
  return {
      H(0U),
      X(high),
      Rz(middle, 0.371),
      X(1U, {{high, false}}),
      X(1U, {{high, true}}),
      AsymmetricCnot(0U, high),
      AsymmetricCnot(high, 0U),
      PhasedCycle(middle, high),
      H(1U, {{high, false}, {0U, true}, {middle, false}}),
      Swap(0U, middle, {{high, true}}),
      PhasedCycle(high, middle, {{0U, false}}),
  };
}

void TestLibraryAndLifecycle() {
  const sparseq::CuStateVecLibraryVersion version =
      CuStateVecBackend::LibraryVersion();
  Check(version.major == 1 && version.minor == 14 && version.patch == 0,
        "pinned cuStateVec runtime is version 1.14.0, got " +
            version.ToString());

  BackendConfig config;
  config.precision = Precision::kFp64;
  config.trace_nonzero_amplitudes = false;
  CuStateVecBackend backend(config);
  Check(backend.name() == "dense_cuquantum",
        "backend exposes the stable dense_cuquantum name");
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.ExportState()); },
      "uninitialized backend rejects export");

  backend.Initialize(4U);
  backend.ApplyGate(H(3U));
  Check(backend.Amplitude(8U) != std::complex<double>{0.0, 0.0},
        "high target uses state-index bit ordering");
  CheckThrows<std::out_of_range>(
      [&backend] { static_cast<void>(backend.Amplitude(16U)); },
      "amplitude bounds are checked");

  CuStateVecBackend moved(std::move(backend));
  Check(moved.num_qubits() == 4U,
        "move construction preserves the initialized state");
  CheckThrows<std::logic_error>(
      [&backend] { static_cast<void>(backend.ExportState()); },
      "moved-from backend rejects observation");

  moved.Initialize(5U);
  Check(moved.Amplitude(0U) == std::complex<double>{1.0, 0.0},
        "reinitialize establishes a fresh zero state");
  Check(moved.stats().gates_applied == 0U,
        "reinitialize clears prior gate statistics");
}

void TestQubitSweep(Precision precision) {
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  for (std::uint32_t num_qubits = 4U; num_qubits <= 20U;
       ++num_qubits) {
    BackendConfig config;
    config.precision = precision;
    config.block_bits = 3U;
    config.trace_nonzero_amplitudes = false;
    const std::vector<std::complex<double>> initial =
        MakeNormalizedState(num_qubits,
                            UINT64_C(0x4d595df4d0f33173) + num_qubits);
    const std::vector<Gate> gates = CoverageGates(num_qubits);

    DenseBackend cpu(config);
    CudaBackend custom_dense(config, false);
    CuStateVecBackend vendor_dense(config);
    cpu.Initialize(num_qubits);
    custom_dense.Initialize(num_qubits);
    vendor_dense.Initialize(num_qubits);
    cpu.ImportState(initial);
    custom_dense.ImportState(initial);
    vendor_dense.ImportState(initial);

    for (std::size_t gate_index = 0U; gate_index < gates.size();
         ++gate_index) {
      cpu.ApplyGate(gates[gate_index]);
      custom_dense.ApplyGate(gates[gate_index]);
      vendor_dense.ApplyGate(gates[gate_index]);
      const std::vector<std::complex<double>> expected = cpu.ExportState();
      CompareState(
          vendor_dense.ExportState(), expected, tolerance,
          std::string("cuStateVec/CPU ") + sparseq::ToString(precision) + " q" +
              std::to_string(num_qubits) + " gate " +
              std::to_string(gate_index) + " (" +
              gates[gate_index].name + ')');
      CompareState(
          vendor_dense.ExportState(), custom_dense.ExportState(), tolerance,
          std::string("cuStateVec/custom-CUDA ") +
              sparseq::ToString(precision) + " q" +
              std::to_string(num_qubits) + " gate " +
              std::to_string(gate_index) + " (" +
              gates[gate_index].name + ')');
    }

    Check(vendor_dense.stats().gates_applied == gates.size(),
          "cuStateVec records every q" + std::to_string(num_qubits) +
              " gate");
    Check(vendor_dense.stats().gate_traces.size() == gates.size(),
          "cuStateVec emits one dense trace per gate");
    Check(std::all_of(
              vendor_dense.stats().gate_traces.begin(),
              vendor_dense.stats().gate_traces.end(),
              [](const sparseq::GateTrace& trace) {
                return trace.data_motion ==
                           sparseq::DataMotionKind::kDensePayloadKernel &&
                       trace.structural_zero_authority ==
                           sparseq::StructuralZeroAuthority::kNotApplicable;
              }),
          "cuStateVec traces identify dense payload execution");
  }
}

void TestControlValuePairingAndTargetOrder() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.trace_nonzero_amplitudes = false;
  const std::vector<std::complex<double>> initial =
      MakeNormalizedState(5U, UINT64_C(0x91f372db63));
  const std::vector<Gate> gates = {
      X(2U, {{4U, false}, {0U, true}, {3U, false}}),
      PhasedCycle(4U, 1U, {{3U, true}, {0U, false}}),
      AsymmetricCnot(0U, 4U),
      AsymmetricCnot(4U, 0U),
  };

  DenseBackend cpu(config);
  CudaBackend custom_dense(config, false);
  CuStateVecBackend vendor_dense(config);
  cpu.Initialize(5U);
  custom_dense.Initialize(5U);
  vendor_dense.Initialize(5U);
  cpu.ImportState(initial);
  custom_dense.ImportState(initial);
  vendor_dense.ImportState(initial);
  for (const Gate& gate : gates) {
    cpu.ApplyGate(gate);
    custom_dense.ApplyGate(gate);
    vendor_dense.ApplyGate(gate);
  }
  CompareState(vendor_dense.ExportState(), cpu.ExportState(), 1.0e-12,
               "unsorted positive/negative controls and ordered targets");
  CompareState(vendor_dense.ExportState(), custom_dense.ExportState(),
               1.0e-12,
               "vendor and custom CUDA preserve control-value pairing");
}

void TestReusableWorkspaceAndSampling() {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.trace_nonzero_amplitudes = false;
  CuStateVecBackend backend(config);
  backend.Initialize(12U);
  const Gate gate = PhasedCycle(11U, 3U, {{7U, false}, {0U, true}});
  backend.ApplyGate(gate);
  const std::size_t first_workspace = backend.extra_workspace_bytes();
  const std::uint64_t first_peak = backend.stats().peak_allocated_bytes;
  backend.ApplyGate(gate);
  Check(backend.extra_workspace_bytes() == first_workspace,
        "identical steady-state gate reuses its extra workspace");
  Check(backend.stats().peak_allocated_bytes == first_peak,
        "identical steady-state gate does not grow dense allocation");

  backend.Initialize(5U);
  backend.ApplyGate(H(4U));
  const std::vector<std::uint64_t> samples = backend.Sample(256U, 17U);
  Check(samples.size() == 256U, "sampling returns the requested count");
  Check(std::all_of(samples.begin(), samples.end(),
                    [](std::uint64_t sample) {
                      return sample == 0U || sample == 16U;
                    }),
        "sampling returns only supported high-target outcomes");
  Check(backend.Sample(0U, 18U).empty(),
        "zero-count sampling returns an empty vector");

  std::vector<std::complex<double>> zero_state(32U, {0.0, -0.0});
  backend.ImportState(zero_state);
  CheckThrows<std::domain_error>(
      [&backend] { static_cast<void>(backend.Sample(1U, 19U)); },
      "zero-norm state is not sampleable");

  zero_state[7U] = {
      std::numeric_limits<double>::quiet_NaN(), 0.0};
  backend.ImportState(zero_state);
  CheckThrows<std::domain_error>(
      [&backend] { static_cast<void>(backend.Sample(1U, 20U)); },
      "nonfinite state is not sampleable");
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::cout << "SKIP: no CUDA device is available\n";
    return 0;
  }

  try {
    TestLibraryAndLifecycle();
    TestControlValuePairingAndTargetOrder();
    TestReusableWorkspaceAndSampling();
    TestQubitSweep(Precision::kFp32);
    TestQubitSweep(Precision::kFp64);
  } catch (const std::exception& error) {
    std::cerr << "fatal test error: " << error.what() << '\n';
    return 1;
  }

  if (failures != 0) {
    std::cerr << failures << " cuStateVec backend test(s) failed\n";
    return 1;
  }
  std::cout << "cuStateVec backend tests passed\n";
  return 0;
}
