#include "sparseq/cuda_auto_backend.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/dense_backend.hpp"
#include "sparseq/cuda_backend.hpp"

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CUDA_ARCHITECTURES
#define SPARSEQ_CUDA_ARCHITECTURES "unknown"
#endif

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_VERSION
#define SPARSEQ_VERSION "unknown"
#endif

namespace {

using sparseq::AutoCalibrationModel;
using sparseq::AutoCalibrationDomain;
using sparseq::BackendConfig;
using sparseq::CalibrationPoint;
using sparseq::Control;
using sparseq::CudaAutoBackend;
using sparseq::CudaBackend;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::Precision;

int failures = 0;

constexpr std::string_view kCalibrationTimingScope =
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize";

class ScopedPowerProfile {
 public:
  explicit ScopedPowerProfile(const std::string& value) {
    const char* const previous = std::getenv("SPARSEQ_POWER_PROFILE");
    if (previous != nullptr) {
      previous_ = previous;
    }
    if (::setenv("SPARSEQ_POWER_PROFILE", value.c_str(), 1) != 0) {
      throw std::runtime_error("failed to set SPARSEQ_POWER_PROFILE");
    }
  }

  ~ScopedPowerProfile() {
    if (previous_.has_value()) {
      static_cast<void>(
          ::setenv("SPARSEQ_POWER_PROFILE", previous_->c_str(), 1));
    } else {
      static_cast<void>(::unsetenv("SPARSEQ_POWER_PROFILE"));
    }
  }

  ScopedPowerProfile(const ScopedPowerProfile&) = delete;
  ScopedPowerProfile& operator=(const ScopedPowerProfile&) = delete;

 private:
  std::optional<std::string> previous_;
};

struct RuntimeProvenance {
  std::string device_name;
  std::string hostname;
  std::string compute_capability;
  std::string power_profile;
  std::uint32_t cuda_runtime_version{};
  std::uint32_t cuda_driver_version{};
};

RuntimeProvenance ReadRuntimeProvenance() {
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice failed: ") +
                             cudaGetErrorString(status));
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, device);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("cudaGetDeviceProperties failed: ") +
        cudaGetErrorString(status));
  }

  int runtime_version = 0;
  status = cudaRuntimeGetVersion(&runtime_version);
  if (status != cudaSuccess || runtime_version < 0) {
    throw std::runtime_error("cudaRuntimeGetVersion failed");
  }
  int driver_version = 0;
  status = cudaDriverGetVersion(&driver_version);
  if (status != cudaSuccess || driver_version < 0) {
    throw std::runtime_error("cudaDriverGetVersion failed");
  }

  std::array<char, 256U> hostname{};
  std::string hostname_value = "unknown";
  if (gethostname(hostname.data(), hostname.size()) == 0) {
    hostname.back() = '\0';
    hostname_value = hostname.data();
  }
  const char* const power_profile = std::getenv("SPARSEQ_POWER_PROFILE");
  return {properties.name,
          std::move(hostname_value),
          std::to_string(properties.major) + "." +
              std::to_string(properties.minor),
          power_profile == nullptr ? "unknown" : power_profile,
          static_cast<std::uint32_t>(runtime_version),
          static_cast<std::uint32_t>(driver_version)};
}

std::string RuntimeBuildType() {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

std::string RuntimeBuildFlags() {
#ifdef NDEBUG
  return "NDEBUG;CXX20;CUDA20;-O3;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#else
  return "assertions;CXX20;CUDA20;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#endif
}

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

Gate MakeGate(std::string name, std::uint32_t target,
              std::vector<std::complex<double>> matrix,
              std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = std::move(name);
  gate.targets = {target};
  gate.controls = std::move(controls);
  gate.matrix = std::move(matrix);
  return gate;
}

Gate Identity(std::uint32_t target) {
  return MakeGate("identity", target,
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {1.0, 0.0}});
}

Gate X(std::uint32_t target, std::vector<Control> controls = {}) {
  return MakeGate("x", target,
                  {{0.0, 0.0}, {1.0, 0.0},
                   {1.0, 0.0}, {0.0, 0.0}},
                  std::move(controls));
}

Gate H(std::uint32_t target) {
  const double scale = 1.0 / std::sqrt(2.0);
  return MakeGate("h", target,
                  {{scale, 0.0}, {scale, 0.0},
                   {scale, 0.0}, {-scale, 0.0}});
}

Gate S(std::uint32_t target) {
  return MakeGate("s", target,
                  {{1.0, 0.0}, {0.0, 0.0},
                   {0.0, 0.0}, {0.0, 1.0}});
}

Gate Rz(std::uint32_t target, double angle) {
  const std::complex<double> lower =
      std::exp(std::complex<double>{0.0, -angle / 2.0});
  const std::complex<double> upper =
      std::exp(std::complex<double>{0.0, angle / 2.0});
  return MakeGate("rz", target,
                  {lower, {0.0, 0.0}, {0.0, 0.0}, upper});
}

double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  Check(actual.size() == expected.size(),
        "differential states must have equal sizes");
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::infinity();
  }
  double error_squared = 0.0;
  double reference_squared = 0.0;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error_squared += std::norm(actual[index] - expected[index]);
    reference_squared += std::norm(expected[index]);
  }
  return std::sqrt(error_squared / std::max(reference_squared, 1.0e-300));
}

AutoCalibrationModel DenseAlwaysWins() {
  return {{{0.0, 2.0, 1.0}, {1.0, 2.0, 1.0}}};
}

AutoCalibrationModel SparseAlwaysWins() {
  return {{{0.0, 1.0, 2.0}, {1.0, 1.0, 2.0}}};
}

AutoCalibrationModel DomainDenseAlwaysWins(
    Precision precision, std::uint32_t num_qubits,
    std::uint32_t block_bits, std::string gate_name,
    std::uint32_t target) {
  AutoCalibrationModel model = DenseAlwaysWins();
  model.domain = AutoCalibrationDomain{};
  model.domain->precision = precision;
  model.domain->num_qubits = num_qubits;
  model.domain->block_bits = block_bits;
  model.domain->gate_name = std::move(gate_name);
  model.domain->target = target;
  model.domain->sparse_backend = "block_sparse_cuda";
  model.domain->dense_backend = "dense_cuda";
  const Gate calibrated_gate = Identity(target);
  model.domain->gate_arity =
      static_cast<std::uint32_t>(calibrated_gate.targets.size());
  model.domain->target_signature =
      sparseq::GateTargetSignature(calibrated_gate);
  model.domain->control_count =
      static_cast<std::uint32_t>(calibrated_gate.controls.size());
  model.domain->control_signature =
      sparseq::GateControlSignature(calibrated_gate);
  model.domain->algebra_class = sparseq::GateAlgebraClass(calibrated_gate);
  model.domain->gate_semantic_digest =
      sparseq::GateSemanticDigest(calibrated_gate);
  model.domain->external_diagonal_support_fast_path = true;
  model.domain->finiteness_precondition = "none";
  return model;
}

AutoCalibrationModel ExternalDiagonalDenseAlwaysWins(
    Precision precision, std::uint32_t num_qubits,
    std::uint32_t block_bits, const Gate& gate) {
  AutoCalibrationModel model = DomainDenseAlwaysWins(
      precision, num_qubits, block_bits, gate.name,
      gate.targets.front());
  AutoCalibrationDomain& domain = *model.domain;
  domain.gate_name = gate.name;
  domain.target = gate.targets.front();
  domain.gate_arity =
      static_cast<std::uint32_t>(gate.targets.size());
  domain.target_signature = sparseq::GateTargetSignature(gate);
  domain.control_count =
      static_cast<std::uint32_t>(gate.controls.size());
  domain.control_signature = sparseq::GateControlSignature(gate);
  domain.algebra_class = sparseq::GateAlgebraClass(gate);
  domain.gate_semantic_digest = sparseq::GateSemanticDigest(gate);
  domain.finiteness_precondition = "known_finite_certificate";
  return model;
}

AutoCalibrationModel ProvenanceLockedModel(
    const RuntimeProvenance& provenance, std::uint32_t num_qubits) {
  AutoCalibrationModel model = DomainDenseAlwaysWins(
      Precision::kFp64, num_qubits, 2U, "identity", 0U);
  AutoCalibrationDomain& domain = *model.domain;
  domain.device_name = provenance.device_name;
  domain.hostname = provenance.hostname;
  domain.compute_capability = provenance.compute_capability;
  domain.compiled_cuda_architectures = SPARSEQ_CUDA_ARCHITECTURES;
  domain.cuda_runtime_version = provenance.cuda_runtime_version;
  domain.cuda_driver_version = provenance.cuda_driver_version;
  domain.power_profile = provenance.power_profile;
  domain.timing_scope = std::string(kCalibrationTimingScope);
  domain.git_sha = SPARSEQ_GIT_SHA;
  domain.version = SPARSEQ_VERSION;
  domain.compiler = __VERSION__;
  domain.build_type = RuntimeBuildType();
  domain.build_flags = RuntimeBuildFlags();
  return model;
}

BackendConfig Config(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.max_export_amplitudes = std::uint64_t{1} << 20U;
  return config;
}

void TestDifferentialConversionAndCost(Precision precision) {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(precision);
  CudaAutoBackend automatic(config, DenseAlwaysWins());
  DenseBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  std::vector<std::complex<double>> initial(std::size_t{1} << qubits,
                                             {0.0, 0.0});
  initial[3] = {1.0, 0.0};
  automatic.ImportState(initial);
  reference.ImportState(initial);

  const std::vector<Gate> gates = {
      H(5U), Rz(0U, 0.37), X(4U, {{0U, true}}),
      H(1U), Rz(3U, -0.91), X(5U)};
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    automatic.ApplyGate(gates[index]);
    reference.ApplyGate(gates[index]);
    Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
              tolerance,
          std::string(precision == Precision::kFp32 ? "FP32" : "FP64") +
              " CUDA auto differential after gate " +
              std::to_string(index));
    Check(automatic.using_dense_backend() == (index >= 2U),
          "dense conversion must occur exactly after the third predicted win");
  }

  const auto& stats = automatic.stats();
  Check(automatic.name() == "auto_cuda", "CUDA auto name is stable");
  Check(stats.backend_name == "auto_cuda",
        "CUDA auto statistics retain the wrapper name");
  Check(stats.gates_applied == gates.size(),
        "CUDA auto preserves the gate count across conversion");
  Check(stats.gate_traces.size() == gates.size(),
        "CUDA auto preserves one trace per applied gate");
  Check(stats.representation_conversions == 1U,
        "CUDA auto records exactly one conversion");
  Check(automatic.conversion_elapsed_ns() > 0.0,
        "host-staged conversion latency is measured");

  const std::uint64_t state_size = std::uint64_t{1} << qubits;
  const std::uint64_t expected_staging =
      state_size * sizeof(std::complex<double>);
  const std::uint64_t dense_payload =
      state_size * (precision == Precision::kFp32
                        ? 2U * sizeof(float)
                        : 2U * sizeof(double));
  Check(automatic.conversion_host_staging_bytes() == expected_staging,
        "full host materialization bytes are exposed");
  Check(automatic.conversion_transfer_bytes() >= dense_payload,
        "conversion transfer bytes include the dense host-to-device copy");
  Check(stats.peak_allocated_bytes >= expected_staging + dense_payload,
        "conversion peak includes host staging and precision scratch");

  const double traced_gate_ns = std::accumulate(
      stats.gate_traces.begin(), stats.gate_traces.end(), 0.0,
      [](double total, const sparseq::GateTrace& trace) {
        return total + trace.elapsed_ns;
      });
  Check(stats.total_elapsed_ns >=
            traced_gate_ns + automatic.conversion_elapsed_ns(),
        "total time retains gates and host-staged conversion cost");

  automatic.ApplyGate(Identity(0U));
  reference.ApplyGate(Identity(0U));
  Check(automatic.using_dense_backend(),
        "CUDA auto never returns to sparse after conversion");
  Check(automatic.stats().representation_conversions == 1U,
        "one-way execution never records a second conversion");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            tolerance,
        "post-conversion one-way execution stays correct");
}

void TestDenseWinStreakReset() {
  BackendConfig config = Config(Precision::kFp64);
  const AutoCalibrationModel density_crossover{
      {{0.25, 2.0, 1.0}, {0.5, 1.0, 2.0}}};
  CudaAutoBackend automatic(config, density_crossover);
  DenseBackend reference(config);
  automatic.Initialize(4U);
  reference.Initialize(4U);

  const std::vector<Gate> gates = {
      Identity(0U), Identity(1U), H(2U),
      H(2U), Identity(0U), Identity(1U)};
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    automatic.ApplyGate(gates[index]);
    reference.ApplyGate(gates[index]);
    if (index + 1U < gates.size()) {
      Check(!automatic.using_dense_backend(),
            "a sparse prediction must reset the dense-win streak");
    }
  }
  Check(automatic.using_dense_backend(),
        "three new dense wins after reset trigger conversion");
  Check(automatic.stats().representation_conversions == 1U,
        "streak reset scenario converts once");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <= 1.0e-12,
        "streak reset conversion is state preserving");
}

void TestExportCapDisablesFallbackWithoutStateMutation() {
  BackendConfig config = Config(Precision::kFp64);
  config.max_export_amplitudes = 1U;
  CudaAutoBackend automatic(config, DenseAlwaysWins());
  DenseBackend reference(config);
  automatic.Initialize(5U);
  reference.Initialize(5U);

  for (std::uint32_t index = 0U; index < 3U; ++index) {
    automatic.ApplyGate(Identity(index));
    reference.ApplyGate(Identity(index));
  }
  Check(automatic.conversion_disabled_due_to_export_cap(),
        "oversize host staging permanently disables fallback");
  Check(!automatic.conversion_disabled_reason().empty(),
        "disabled fallback exposes a stable reason");
  Check(automatic.conversion_disable_events() == 1U,
        "export-cap fallback is disabled exactly once");
  Check(!automatic.using_dense_backend(),
        "disabled conversion leaves the sparse representation active");
  Check(automatic.stats().representation_conversions == 0U,
        "disabled conversion does not increment the conversion counter");
  Check(automatic.stats().gates_applied == 3U &&
            automatic.stats().gate_traces.size() == 3U,
        "the trigger gate succeeds and remains accounted for");
  Check(automatic.conversion_elapsed_ns() == 0.0 &&
            automatic.conversion_transfer_bytes() == 0U,
        "cap preflight does not report an unperformed transfer");

  const std::vector<Gate> later_gates = {H(4U), X(0U)};
  for (const Gate& gate : later_gates) {
    automatic.ApplyGate(gate);
    reference.ApplyGate(gate);
  }
  Check(automatic.stats().gates_applied == 5U &&
            automatic.stats().gate_traces.size() == 5U,
        "post-disable gates execute exactly once without repeated attempts");
  Check(automatic.conversion_disable_events() == 1U,
        "post-disable gates do not retry the unavailable conversion");
  for (std::uint64_t index = 0U; index < 32U; ++index) {
    Check(std::abs(automatic.Amplitude(index) - reference.Amplitude(index)) <=
              1.0e-12,
          "disabled conversion preserves every sparse amplitude");
  }
}

void TestConversionAllocationFailureCommitsGateOnce() {
  bool observed_conversion_failure = false;
  for (std::int64_t countdown = 0; countdown < 40; ++countdown) {
    BackendConfig config = Config(Precision::kFp64);
    CudaAutoBackend automatic(config, DenseAlwaysWins());
    automatic.Initialize(5U);
    automatic.ApplyGate(Identity(0U));
    automatic.ApplyGate(Identity(0U));

    CudaBackend::SetAllocationFailureCountdownForTesting(countdown);
    try {
      automatic.ApplyGate(Identity(0U));
    } catch (const std::exception&) {
      CudaBackend::SetAllocationFailureCountdownForTesting(-1);
      Check(automatic.stats().gates_applied == 2U,
            "pre-commit sparse allocation failure does not record trigger gate");
      Check(automatic.Amplitude(0U) == std::complex<double>{1.0, 0.0},
            "pre-commit sparse allocation failure preserves state");
      continue;
    }
    CudaBackend::SetAllocationFailureCountdownForTesting(-1);

    if (!automatic.conversion_disabled_due_to_failure()) {
      continue;
    }
    observed_conversion_failure = true;
    Check(!automatic.using_dense_backend(),
          "failed CUDA conversion retains sparse representation");
    Check(automatic.conversion_disable_events() == 1U,
          "failed CUDA conversion is recorded once");
    Check(automatic.stats().gates_applied == 3U &&
              automatic.stats().gate_traces.size() == 3U,
          "CUDA conversion trigger gate is committed exactly once");
    Check(automatic.Amplitude(0U) == std::complex<double>{1.0, 0.0},
          "failed CUDA conversion retains committed trigger-gate state");

    automatic.ApplyGate(X(0U));
    Check(automatic.stats().gates_applied == 4U &&
              automatic.conversion_disable_events() == 1U,
          "post-failure CUDA gate does not retry conversion");
    Check(automatic.Amplitude(1U) == std::complex<double>{1.0, 0.0},
          "post-failure CUDA gate executes once");
    break;
  }
  CudaBackend::SetAllocationFailureCountdownForTesting(-1);
  Check(observed_conversion_failure,
        "fault sweep reaches a CUDA sparse-to-dense conversion allocation");
}

void TestActiveIdPlannerSparseToDenseConversion() {
  BackendConfig config = Config(Precision::kFp64);
  config.block_bits = 2U;
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_active_id_orbit_planner = true;
  config.gate_trace_reserve = 3U;

  CudaAutoBackend automatic(config, DenseAlwaysWins());
  DenseBackend reference(config);
  automatic.Initialize(6U);
  reference.Initialize(6U);
  std::vector<std::complex<double>> state(64U, {0.0, 0.0});
  const std::complex<double> lower{0.5, 0.25};
  state[1U] = lower;
  state[8U * 4U + 1U] = std::complex<double>{0.0, 1.0} * lower;
  automatic.ImportState(state);
  reference.ImportState(state);

  // S leaves a signed-unit frame, H forces planner-on deterministic
  // compaction to one block without a dense directory, and the identity is
  // the third calibrated dense win that host-stages the sparse state.
  for (const Gate& gate : {S(5U), H(5U), Identity(0U)}) {
    automatic.ApplyGate(gate);
    reference.ApplyGate(gate);
  }
  Check(automatic.using_dense_backend(),
        "active-ID planner converts after three dense wins");
  Check(automatic.stats().representation_conversions == 1U,
        "active-ID planner performs exactly one sparse-to-dense conversion");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "directory-free planner state survives sparse-to-dense conversion");
  Check(automatic.conversion_transfer_bytes() > 0U &&
            automatic.conversion_host_staging_bytes() > 0U,
        "active-ID conversion retains explicit staging accounting");
}

void CheckDomainInitializationRejected(
    BackendConfig config, AutoCalibrationModel model,
    std::uint32_t initialize_qubits, const std::string& scenario) {
  bool rejected = false;
  try {
    CudaAutoBackend automatic(std::move(config), std::move(model));
    automatic.Initialize(initialize_qubits);
  } catch (const std::invalid_argument&) {
    rejected = true;
  } catch (const std::exception& error) {
    Check(false, scenario + " raised the wrong exception: " + error.what());
    return;
  }
  Check(rejected, scenario);
}

void TestCalibrationDomainShapeValidation() {
  constexpr std::uint32_t qubits = 5U;

  CheckDomainInitializationRejected(
      Config(Precision::kFp64),
      DomainDenseAlwaysWins(Precision::kFp64, qubits, 2U, "identity", 0U),
      qubits + 1U, "domain with wrong qubit count is rejected");

  CheckDomainInitializationRejected(
      Config(Precision::kFp32),
      DomainDenseAlwaysWins(Precision::kFp64, qubits, 2U, "identity", 0U),
      qubits, "domain with wrong precision is rejected");

  BackendConfig wrong_block_config = Config(Precision::kFp64);
  wrong_block_config.block_bits = 3U;
  CheckDomainInitializationRejected(
      wrong_block_config,
      DomainDenseAlwaysWins(Precision::kFp64, qubits, 2U, "identity", 0U),
      qubits, "domain with wrong effective block size is rejected");

  AutoCalibrationModel wrong_pair = DomainDenseAlwaysWins(
      Precision::kFp64, qubits, 2U, "identity", 0U);
  wrong_pair.domain->dense_backend = "dense_cuquantum";
  CheckDomainInitializationRejected(
      Config(Precision::kFp64), std::move(wrong_pair), qubits,
      "domain with wrong backend pair is rejected");

  AutoCalibrationModel trace_locked = DomainDenseAlwaysWins(
      Precision::kFp64, qubits, 2U, "identity", 0U);
  trace_locked.domain->gate_trace_preallocated = true;
  CheckDomainInitializationRejected(
      Config(Precision::kFp64), std::move(trace_locked), qubits,
      "domain requiring preallocated traces rejects zero reserve");

  AutoCalibrationModel wrong_support_policy = DomainDenseAlwaysWins(
      Precision::kFp64, qubits, 2U, "identity", 0U);
  wrong_support_policy.domain->certified_support_fast_path = false;
  CheckDomainInitializationRejected(
      Config(Precision::kFp64), std::move(wrong_support_policy), qubits,
      "domain with wrong certified-support policy is rejected");

  AutoCalibrationModel legacy_identity = DomainDenseAlwaysWins(
      Precision::kFp64, qubits, 2U, "identity", 0U);
  legacy_identity.domain->gate_semantic_digest.clear();
  CheckDomainInitializationRejected(
      Config(Precision::kFp64), std::move(legacy_identity), qubits,
      "legacy domain without a semantic digest is rejected");

  const auto reject_policy_mismatch =
      [qubits](const auto& mutate, const std::string& scenario) {
        AutoCalibrationModel mismatched = DomainDenseAlwaysWins(
            Precision::kFp64, qubits, 2U, "identity", 0U);
        mutate(*mismatched.domain);
        CheckDomainInitializationRejected(
            Config(Precision::kFp64), std::move(mismatched), qubits, scenario);
      };
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.external_all_active_direct_commit = false;
      },
      "domain with wrong external all-active direct-commit policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.external_diagonal_support_fast_path = false;
      },
      "domain with wrong external diagonal support policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.external_diagonal_support_fast_path.reset();
      },
      "domain without an external diagonal support policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.finiteness_precondition.reset();
      },
      "domain without a finiteness precondition is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.finiteness_precondition = "unchecked";
      },
      "domain with an unknown finiteness precondition is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.internal_all_active_direct_commit = false;
      },
      "domain with wrong internal all-active direct-commit policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.trace_orbit_activity = false;
      },
      "domain with wrong orbit-tracing policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.deferred_monomial_epoch = false;
      },
      "domain with wrong deferred-epoch policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.affine_phase_compiler = true;
      },
      "domain with wrong affine-compiler policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.block_phase_frame = false;
      },
      "domain with wrong block-phase-frame policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.active_id_orbit_planner = true;
      },
      "domain with wrong active-ID orbit-planner policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.zero_estimator_shadow = true;
      },
      "domain with wrong zero-estimator policy is rejected");
  reject_policy_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.max_deferred_monomial_actions = 17U;
      },
      "domain with wrong deferred-action cap is rejected");
}

void TestCalibrationProvenanceValidation() {
  constexpr std::uint32_t qubits = 5U;
  const ScopedPowerProfile power_profile("sparseq-test-power-profile");
  const RuntimeProvenance provenance = ReadRuntimeProvenance();
  const AutoCalibrationModel matching =
      ProvenanceLockedModel(provenance, qubits);

  {
    CudaAutoBackend automatic(Config(Precision::kFp64), matching);
    automatic.Initialize(qubits);
    Check(!automatic.using_dense_backend(),
          "fully matching provenance domain initializes in sparse mode");
  }

  const auto expect_mismatch =
      [&matching](const auto& mutate, const std::string& scenario) {
        AutoCalibrationModel mismatched = matching;
        mutate(*mismatched.domain);
        CheckDomainInitializationRejected(
            Config(Precision::kFp64), std::move(mismatched), qubits, scenario);
      };

  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.device_name = provenance.device_name + "-other";
      },
      "device-name provenance mismatch is rejected");
  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.hostname = provenance.hostname + "-other";
      },
      "hostname provenance mismatch is rejected");
  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.compute_capability = provenance.compute_capability + "-other";
      },
      "compute-capability provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.compiled_cuda_architectures =
            std::string(SPARSEQ_CUDA_ARCHITECTURES) + "-other";
      },
      "compiled-architecture provenance mismatch is rejected");
  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.cuda_runtime_version = provenance.cuda_runtime_version + 1U;
      },
      "CUDA runtime-version provenance mismatch is rejected");
  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.cuda_driver_version = provenance.cuda_driver_version + 1U;
      },
      "CUDA driver-version provenance mismatch is rejected");
  expect_mismatch(
      [&provenance](AutoCalibrationDomain& domain) {
        domain.power_profile = provenance.power_profile + "-other";
      },
      "power-profile provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.timing_scope = "cuda_event_only";
      },
      "timing-scope provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.git_sha = std::string(SPARSEQ_GIT_SHA) + "-other";
      },
      "Git provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.version = std::string(SPARSEQ_VERSION) + "-other";
      },
      "version provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.compiler = std::string(__VERSION__) + "-other";
      },
      "compiler provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.build_type = RuntimeBuildType() == "release" ? "debug"
                                                             : "release";
      },
      "build-type provenance mismatch is rejected");
  expect_mismatch(
      [](AutoCalibrationDomain& domain) {
        domain.build_flags = RuntimeBuildFlags() + ";-DOTHER_BUILD";
      },
      "build-flags provenance mismatch is rejected");

  AutoCalibrationModel default_provenance = DomainDenseAlwaysWins(
      Precision::kFp64, qubits, 2U, "identity", 0U);
  AutoCalibrationDomain& defaults = *default_provenance.domain;
  defaults.device_name = "";
  defaults.hostname = "";
  defaults.compute_capability = "";
  defaults.compiled_cuda_architectures = "";
  defaults.cuda_runtime_version = 0U;
  defaults.cuda_driver_version = 0U;
  defaults.power_profile = "";
  defaults.timing_scope = "";
  defaults.git_sha = "";
  defaults.version = "";
  defaults.compiler = "";
  defaults.build_type = "";
  defaults.build_flags = "";
  CudaAutoBackend mechanics(Config(Precision::kFp64),
                            std::move(default_provenance));
  mechanics.Initialize(qubits);
  Check(!mechanics.using_dense_backend(),
        "empty/default provenance remains unconstrained for mechanics tests");
}

void TestCalibrationDomainGateAndTargetMatching() {
  constexpr std::uint32_t qubits = 4U;
  BackendConfig config = Config(Precision::kFp64);
  CudaAutoBackend automatic(
      config, DomainDenseAlwaysWins(Precision::kFp64, qubits, 2U,
                                    "identity", 0U));
  DenseBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  // Two matching wins are interrupted first by a gate-name mismatch and then
  // by an exact-target mismatch. Neither pair may leak into the next streak.
  const std::vector<Gate> mixed = {
      Identity(0U), Identity(0U), Rz(0U, 0.17),
      Identity(0U), Identity(0U), Identity(1U),
      Identity(0U), Identity(0U)};
  for (const Gate& gate : mixed) {
    automatic.ApplyGate(gate);
    reference.ApplyGate(gate);
    Check(!automatic.using_dense_backend(),
          "non-domain gate or target resets the conversion streak");
  }
  Check(automatic.stats().gates_applied == mixed.size(),
        "all mixed-domain gates still execute in sparse mode");

  const Gate controlled_alias =
      MakeGate("identity", 0U,
               {{1.0, 0.0}, {0.0, 0.0},
                {0.0, 0.0}, {1.0, 0.0}},
               {{1U, true}});
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(controlled_alias);
    reference.ApplyGate(controlled_alias);
  }
  Check(!automatic.using_dense_backend(),
        "same-name/target gate with different controls cannot consume a "
        "CUDA calibration curve");

  Gate matrix_alias = X(0U);
  matrix_alias.name = "identity";
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(matrix_alias);
    reference.ApplyGate(matrix_alias);
  }
  Check(!automatic.using_dense_backend(),
        "same-name/target gate with a different matrix cannot consume a "
        "CUDA calibration curve");

  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(Identity(0U));
    reference.ApplyGate(Identity(0U));
  }
  Check(automatic.using_dense_backend(),
        "three consecutive domain-matching gates trigger conversion");
  Check(automatic.stats().representation_conversions == 1U,
        "domain-matching policy converts exactly once");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <= 1.0e-12,
        "domain-filtered conversion preserves the state");
}

void TestCalibrationValidation() {
  bool empty_rejected = false;
  try {
    CudaAutoBackend invalid(Config(Precision::kFp64), {});
    static_cast<void>(invalid);
  } catch (const std::invalid_argument&) {
    empty_rejected = true;
  }
  Check(empty_rejected, "CUDA auto rejects an empty calibration model");

  bool duplicate_rejected = false;
  try {
    CudaAutoBackend invalid(
        Config(Precision::kFp64),
        AutoCalibrationModel{{CalibrationPoint{0.5, 1.0, 2.0},
                              CalibrationPoint{0.5, 2.0, 1.0}}});
    static_cast<void>(invalid);
  } catch (const std::invalid_argument&) {
    duplicate_rejected = true;
  }
  Check(duplicate_rejected,
        "CUDA auto rejects duplicate calibration densities");
}

void TestMoveSafety() {
  BackendConfig config = Config(Precision::kFp64);
  CudaAutoBackend source(config, DenseAlwaysWins());
  source.Initialize(4U);
  source.ApplyGate(X(3U));
  CudaAutoBackend destination(std::move(source));
  Check(destination.Amplitude(8U) == std::complex<double>{1.0, 0.0},
        "CUDA auto move construction preserves state");
  Check(source.num_qubits() == 0U,
        "moved-from CUDA auto reports no initialized state");
  bool rejected = false;
  try {
    static_cast<void>(source.ExportState());
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Check(rejected, "moved-from CUDA auto rejects state access");
}

void TestDeferredFinalizationAccounting() {
  BackendConfig config = Config(Precision::kFp64);
  config.trace_orbit_activity = false;
  config.trace_nonzero_amplitudes = false;
  config.enable_affine_phase_compiler = true;
  config.gate_trace_reserve = 3U;
  CudaAutoBackend automatic(config, SparseAlwaysWins());
  CheckThrows<std::logic_error>(
      [&automatic] { automatic.Finalize(); },
      "CUDA auto rejects finalization before initialization");
  automatic.Initialize(5U);
  automatic.ApplyGate(X(4U));
  automatic.ApplyGate(X(3U));
  Check(!automatic.using_dense_backend(),
        "sparse-winning policy retains the compiled affine representation");
  Check(automatic.stats().gate_traces.back().data_motion ==
            sparseq::DataMotionKind::kMetadataAffineCompose,
        "CUDA auto exposes the child affine-phase compiler trace");
  const std::vector<std::complex<double>> before =
      automatic.ExportState();
  const double elapsed_before = automatic.stats().total_elapsed_ns;
  automatic.Finalize();
  Check(automatic.stats().finalization_actions == 2U &&
            automatic.stats().finalization_elapsed_ns > 0.0 &&
            automatic.stats().total_elapsed_ns > elapsed_before,
        "CUDA auto propagates child finalization cost");
  Check(automatic.stats().finalization_metadata_bytes_read > 0U &&
            automatic.stats().finalization_metadata_bytes_written > 0U,
        "CUDA auto propagates child finalization traffic");
  Check(automatic.ExportState() == before,
        "CUDA auto finalization preserves the exact logical state");
}

void TestExternalDiagonalTelemetryPropagation() {
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  CudaAutoBackend automatic(config, SparseAlwaysWins());
  automatic.Initialize(5U);
  automatic.ApplyGate(Rz(4U, 0.37));
  Check(
      automatic.stats()
              .external_diagonal_support_fast_path_commits == 1U &&
          automatic.stats().gate_traces.back()
                  .external_diagonal_support_fast_path_commits == 1U,
      "CUDA auto propagates external diagonal child telemetry");
  automatic.Initialize(5U);
  Check(
      automatic.stats()
              .external_diagonal_support_fast_path_commits == 0U,
      "CUDA auto resets external diagonal aggregate telemetry");
}

void TestExternalDiagonalCalibrationFinitenessIsolation() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate diagonal = Rz(4U, 0.37);
  CudaAutoBackend automatic(
      config, ExternalDiagonalDenseAlwaysWins(
                  Precision::kFp64, qubits, config.block_bits, diagonal));
  DenseBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  // Internal mixing invalidates the resident finite-state certificate. Each
  // following Rz remains correct and takes the exact support-nonexpanding
  // path after its own scan, but a fresh-import calibration curve must not
  // consume any of those underpriced steady-state samples.
  automatic.ApplyGate(H(0U));
  reference.ApplyGate(H(0U));
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(diagonal);
    reference.ApplyGate(diagonal);
    Check(!automatic.using_dense_backend(),
          "unknown pre-gate finiteness cannot consume a fresh-import "
          "external-diagonal calibration curve");
  }
  const auto& traces = automatic.stats().gate_traces;
  Check(traces.size() == 4U,
        "finiteness isolation preserves one trace per committed gate");
  Check(std::all_of(
            traces.begin() + 1, traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "isolated steady-state diagonal gates expose their exact scan and "
        "fast-path commits");
  Check(automatic.stats().representation_conversions == 0U,
        "isolated calibration samples cannot trigger dense conversion");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "finiteness isolation preserves exact external-diagonal semantics");
}

void TestExternalDiagonalRuntimeScanCalibration() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate diagonal = Rz(4U, 0.37);
  AutoCalibrationModel model = ExternalDiagonalDenseAlwaysWins(
      Precision::kFp64, qubits, config.block_bits, diagonal);
  model.domain->finiteness_precondition = "runtime_scan_included";
  CudaAutoBackend automatic(config, std::move(model));
  DenseBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  automatic.ApplyGate(H(0U));
  reference.ApplyGate(H(0U));
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(diagonal);
    reference.ApplyGate(diagonal);
  }
  Check(automatic.using_dense_backend() &&
            automatic.stats().representation_conversions == 1U,
        "scan-inclusive diagonal calibration remains in-domain after the "
        "fresh-state certificate is invalidated");
  Check(std::all_of(
            automatic.stats().gate_traces.begin() + 1,
            automatic.stats().gate_traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "scan-inclusive calibration executes each priced scan before "
        "conversion");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "scan-inclusive CUDA auto selection preserves exact semantics");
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
    TestDifferentialConversionAndCost(Precision::kFp64);
    TestDifferentialConversionAndCost(Precision::kFp32);
    TestDenseWinStreakReset();
    TestExportCapDisablesFallbackWithoutStateMutation();
    TestConversionAllocationFailureCommitsGateOnce();
    TestActiveIdPlannerSparseToDenseConversion();
    TestCalibrationDomainShapeValidation();
    TestCalibrationProvenanceValidation();
    TestCalibrationDomainGateAndTargetMatching();
    TestCalibrationValidation();
    TestMoveSafety();
    TestDeferredFinalizationAccounting();
    TestExternalDiagonalTelemetryPropagation();
    TestExternalDiagonalCalibrationFinitenessIsolation();
    TestExternalDiagonalRuntimeScanCalibration();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    ++failures;
  }
  if (failures != 0) {
    std::cerr << failures << " CUDA auto backend test(s) failed\n";
    return 1;
  }
  std::cout << "CUDA auto backend integration tests passed\n";
  return 0;
}
