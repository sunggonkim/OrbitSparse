#include "sparseq/cuda_custatevec_auto_backend.hpp"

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
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/custatevec_backend.hpp"

#ifndef SPARSEQ_CUDA_ARCHITECTURES
#define SPARSEQ_CUDA_ARCHITECTURES "unknown"
#endif

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_VERSION
#define SPARSEQ_VERSION "unknown"
#endif

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT
#define SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT "unknown"
#endif

namespace {

using sparseq::AutoCalibrationDomain;
using sparseq::AutoCalibrationModel;
using sparseq::BackendConfig;
using sparseq::CalibrationPoint;
using sparseq::Control;
using sparseq::CudaCuStateVecAutoBackend;
using sparseq::CuStateVecBackend;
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

Gate Identity(std::uint32_t target) {
  return OneTarget("identity", target,
                   {{1.0, 0.0}, {0.0, 0.0},
                    {0.0, 0.0}, {1.0, 0.0}});
}

Gate X(std::uint32_t target) {
  return OneTarget("x", target,
                   {{0.0, 0.0}, {1.0, 0.0},
                    {1.0, 0.0}, {0.0, 0.0}});
}

Gate H(std::uint32_t target) {
  const double scale = 1.0 / std::sqrt(2.0);
  return OneTarget("h", target,
                   {{scale, 0.0}, {scale, 0.0},
                    {scale, 0.0}, {-scale, 0.0}});
}

Gate Rz(std::uint32_t target, double angle) {
  return OneTarget(
      "rz", target,
      {std::polar(1.0, -angle / 2.0), {0.0, 0.0},
       {0.0, 0.0}, std::polar(1.0, angle / 2.0)});
}

Gate Swap(std::uint32_t target0, std::uint32_t target1) {
  Gate gate;
  gate.name = "swap";
  gate.targets = {target0, target1};
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
  };
  return gate;
}

[[nodiscard]] std::string Hostname() {
  std::array<char, 256U> hostname{};
  if (gethostname(hostname.data(), hostname.size()) != 0) {
    return "unknown";
  }
  hostname.back() = '\0';
  return hostname.data();
}

[[nodiscard]] std::string PowerProfile() {
  const char* const value = std::getenv("SPARSEQ_POWER_PROFILE");
  return value == nullptr ? "unknown" : std::string(value);
}

[[nodiscard]] std::string BuildType() {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

[[nodiscard]] std::string BuildFlags() {
#ifdef NDEBUG
  return "NDEBUG;CXX20;CUDA20;-O3;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT
         ";cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
#else
  return "assertions;CXX20;CUDA20;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
         "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT
         ";cuquantum_fingerprint=" SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT;
#endif
}

[[nodiscard]] BackendConfig Config(Precision precision) {
  BackendConfig config;
  config.precision = precision;
  config.block_bits = 2U;
  config.trace_nonzero_amplitudes = false;
  config.trace_orbit_activity = true;
  config.gate_trace_reserve = 32U;
  return config;
}

[[nodiscard]] AutoCalibrationModel CompleteModel(
    const BackendConfig& config, std::uint32_t num_qubits,
    const Gate& calibrated_gate, bool dense_wins) {
  AutoCalibrationModel model;
  model.points = {
      CalibrationPoint{0.0, dense_wins ? 20.0 : 1.0,
                       dense_wins ? 1.0 : 20.0},
      CalibrationPoint{1.0, dense_wins ? 20.0 : 1.0,
                       dense_wins ? 1.0 : 20.0},
  };
  AutoCalibrationDomain domain;
  domain.precision = config.precision;
  domain.num_qubits = num_qubits;
  domain.block_bits = std::min(config.block_bits, num_qubits);
  domain.gate_name = calibrated_gate.name;
  domain.target = calibrated_gate.targets.front();
  domain.sparse_backend = "block_sparse_cuda";
  domain.dense_backend = "dense_cuquantum";
  domain.gate_arity =
      static_cast<std::uint32_t>(calibrated_gate.targets.size());
  domain.target_signature =
      sparseq::GateTargetSignature(calibrated_gate);
  domain.control_count =
      static_cast<std::uint32_t>(calibrated_gate.controls.size());
  domain.control_signature =
      sparseq::GateControlSignature(calibrated_gate);
  domain.algebra_class = sparseq::GateAlgebraClass(calibrated_gate);
  domain.gate_semantic_digest =
      sparseq::GateSemanticDigest(calibrated_gate);

  int device = 0;
  cudaDeviceProp properties{};
  int runtime_version = 0;
  int driver_version = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
      cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
      cudaDriverGetVersion(&driver_version) != cudaSuccess) {
    throw std::runtime_error("failed to read CUDA test provenance");
  }
  domain.device_name = properties.name;
  domain.hostname = Hostname();
  domain.compute_capability =
      std::to_string(properties.major) + "." +
      std::to_string(properties.minor);
  domain.compiled_cuda_architectures = SPARSEQ_CUDA_ARCHITECTURES;
  domain.cuda_runtime_version =
      static_cast<std::uint32_t>(runtime_version);
  domain.cuda_driver_version =
      static_cast<std::uint32_t>(driver_version);
  domain.power_profile = PowerProfile();
  domain.timing_scope =
      "host_wall_Backend::ApplyGate_plus_Backend::Finalize";
  domain.git_sha = SPARSEQ_GIT_SHA;
  domain.version = SPARSEQ_VERSION;
  domain.compiler = __VERSION__;
  domain.build_type = BuildType();
  domain.build_flags = BuildFlags();
  domain.gate_trace_preallocated = true;
  domain.certified_support_fast_path =
      config.enable_certified_support_fast_path;
  domain.internal_all_active_direct_commit =
      config.enable_internal_all_active_direct_commit;
  domain.external_all_active_direct_commit =
      config.enable_external_all_active_direct_commit;
  domain.external_diagonal_support_fast_path =
      config.enable_external_diagonal_support_fast_path;
  domain.finiteness_precondition =
      sparseq::GateRequiresFiniteCertificateForExternalDiagonal(
          calibrated_gate, config, domain.block_bits)
          ? "known_finite_certificate"
          : "none";
  domain.trace_orbit_activity = config.trace_orbit_activity;
  domain.deferred_monomial_epoch =
      config.enable_deferred_monomial_epoch;
  domain.affine_phase_compiler =
      config.enable_affine_phase_compiler;
  domain.block_phase_frame = config.enable_block_phase_frame;
  domain.active_id_orbit_planner =
      config.enable_active_id_orbit_planner;
  domain.sorted_inverse_publication_fast_path =
      config.enable_sorted_inverse_publication_fast_path;
  domain.gate_scratch_reuse = config.enable_gate_scratch_reuse;
  domain.zero_estimator_shadow = config.enable_zero_estimator_shadow;
  domain.max_deferred_monomial_actions =
      config.max_deferred_monomial_actions;
  model.domain = std::move(domain);
  return model;
}

double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::infinity();
  }
  long double error_squared = 0.0L;
  long double reference_squared = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error_squared += static_cast<long double>(
        std::norm(actual[index] - expected[index]));
    reference_squared +=
        static_cast<long double>(std::norm(expected[index]));
  }
  return std::sqrt(static_cast<double>(
      error_squared / std::max(reference_squared, 1.0e-300L)));
}

void TestDifferentialConversion(Precision precision) {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(precision);
  const Gate calibrated = Identity(0U);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, calibrated, true));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  const std::vector<Gate> gates = {
      H(5U), calibrated, calibrated, calibrated,
      Rz(3U, 0.371), Swap(0U, 5U), X(2U),
  };
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    automatic.ApplyGate(gates[index]);
    reference.ApplyGate(gates[index]);
    const double tolerance =
        precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
    Check(RelativeL2(automatic.ExportState(),
                     reference.ExportState()) <= tolerance,
          "automatic/vendor differential gate " +
              std::to_string(index) + " precision " +
              sparseq::ToString(precision));
  }

  Check(automatic.name() == "auto_cuda_cuquantum",
        "backend exposes stable pair name");
  Check(automatic.using_dense_backend(),
        "third consecutive predicted dense win converts");
  Check(automatic.stats().representation_conversions == 1U &&
            automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 0U,
        "successful transition is attempted and published exactly once");
  Check(automatic.stats().gates_applied == gates.size() &&
            automatic.stats().gate_traces.size() == gates.size(),
        "transition does not lose or duplicate gate traces");
  Check(automatic.stats().gate_traces[3U].structural_zero_authority ==
            sparseq::StructuralZeroAuthority::
                kExactCandidatePayloadWitness &&
            automatic.stats().gate_traces[4U].data_motion ==
                sparseq::DataMotionKind::kDensePayloadKernel,
        "trace boundary identifies sparse trigger and vendor-dense successor");
  Check(automatic.conversion_elapsed_ns() > 0.0 &&
            automatic.conversion_host_staging_bytes() ==
                (std::uint64_t{1} << qubits) *
                    sizeof(std::complex<double>) &&
            automatic.conversion_transfer_bytes() > 0U,
        "host-staged conversion time and bytes are explicit");
  Check(automatic.stats().peak_allocated_bytes >=
            automatic.conversion_host_staging_bytes(),
        "conversion host materialization contributes to peak bytes");
  const double before_finalize = automatic.stats().total_elapsed_ns;
  automatic.Finalize();
  Check(automatic.stats().total_elapsed_ns >= before_finalize,
        "vendor finalization accounting cannot regress");
}

void TestMismatchBreaksStreak() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate calibrated = Identity(0U);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, calibrated, true));
  automatic.Initialize(qubits);
  for (const Gate& gate :
       {calibrated, calibrated, Identity(1U),
        calibrated, calibrated}) {
    automatic.ApplyGate(gate);
  }
  Check(!automatic.using_dense_backend() &&
            automatic.conversion_attempts() == 0U,
        "different exact gate signature breaks dense-win streak");
  automatic.ApplyGate(calibrated);
  Check(automatic.using_dense_backend(),
        "fresh three-gate semantic streak converts");
}

void TestExportCapFailClosed() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  config.max_export_amplitudes = 32U;
  const Gate calibrated = Identity(0U);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, calibrated, true));
  automatic.Initialize(qubits);
  automatic.ApplyGate(X(5U));
  for (std::uint32_t index = 0U; index < 6U; ++index) {
    automatic.ApplyGate(calibrated);
  }
  Check(!automatic.using_dense_backend() &&
            automatic.conversion_disabled_due_to_export_cap() &&
            !automatic.conversion_disabled_due_to_failure(),
        "oversized host export permanently disables conversion");
  Check(automatic.conversion_disable_events() == 1U &&
            automatic.conversion_attempts() == 0U &&
            automatic.stats().representation_conversions == 0U,
        "export-cap disable is counted once without an attempted transfer");
  Check(automatic.Amplitude(std::uint64_t{1} << 5U) ==
            std::complex<double>{1.0, 0.0},
        "export-cap policy leaves exact committed sparse state available");
}

void TestPostCommitConversionFailure() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate calibrated = Identity(0U);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, calibrated, true));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);
  automatic.ApplyGate(H(5U));
  reference.ApplyGate(H(5U));
  CudaCuStateVecAutoBackend::
      SetPostImportConversionFailureForTesting(true);
  for (std::uint32_t index = 0U; index < 3U; ++index) {
    automatic.ApplyGate(calibrated);
    reference.ApplyGate(calibrated);
  }

  Check(!automatic.using_dense_backend() &&
            automatic.conversion_disabled_due_to_failure(),
        "failed candidate publication retains sparse representation");
  Check(automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 1U &&
            automatic.conversion_disable_events() == 1U &&
            automatic.stats().representation_conversions == 0U,
        "post-commit failure is counted once without false conversion");
  Check(automatic.conversion_elapsed_ns() > 0.0 &&
            automatic.conversion_host_staging_bytes() > 0U &&
            automatic.conversion_transfer_bytes() > 0U,
        "failed full transfer remains visible in cost accounting");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "failed conversion preserves the exact trigger-gate state");

  for (std::uint32_t index = 0U; index < 6U; ++index) {
    automatic.ApplyGate(calibrated);
    reference.ApplyGate(calibrated);
  }
  Check(automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 1U,
        "permanent fail-closed policy prevents retry storms");
  Check(automatic.stats().gates_applied == 10U &&
            RelativeL2(automatic.ExportState(),
                       reference.ExportState()) <= 1.0e-12,
        "post-failure gates commit once in the retained sparse state");
}

void TestCompleteDomainValidation() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaCuStateVecAutoBackend invalid(
            config,
            AutoCalibrationModel{{CalibrationPoint{0.0, 2.0, 1.0}}});
        static_cast<void>(invalid);
      },
      "domain-free mechanics calibration is rejected");

  AutoCalibrationModel wrong_pair =
      CompleteModel(config, qubits, Identity(0U), true);
  wrong_pair.domain->dense_backend = "dense_cuda";
  CudaCuStateVecAutoBackend pair_invalid(config, std::move(wrong_pair));
  CheckThrows<std::invalid_argument>(
      [&pair_invalid] { pair_invalid.Initialize(qubits); },
      "wrong dense backend pair is rejected");

  AutoCalibrationModel missing_provenance =
      CompleteModel(config, qubits, Identity(0U), true);
  missing_provenance.domain->device_name.reset();
  CudaCuStateVecAutoBackend provenance_invalid(
      config, std::move(missing_provenance));
  CheckThrows<std::invalid_argument>(
      [&provenance_invalid] {
        provenance_invalid.Initialize(qubits);
      },
      "missing platform provenance is rejected");

  AutoCalibrationModel wrong_device =
      CompleteModel(config, qubits, Identity(0U), true);
  *wrong_device.domain->device_name += "-other";
  CudaCuStateVecAutoBackend device_invalid(
      config, std::move(wrong_device));
  CheckThrows<std::invalid_argument>(
      [&device_invalid] { device_invalid.Initialize(qubits); },
      "mismatched platform provenance is rejected");

  AutoCalibrationModel missing_finiteness =
      CompleteModel(config, qubits, Identity(0U), true);
  missing_finiteness.domain->finiteness_precondition.reset();
  CudaCuStateVecAutoBackend finiteness_invalid(
      config, std::move(missing_finiteness));
  CheckThrows<std::invalid_argument>(
      [&finiteness_invalid] {
        finiteness_invalid.Initialize(qubits);
      },
      "missing calibration finiteness precondition is rejected");
}

void TestSparseFinalizationAndMove() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  config.trace_orbit_activity = false;
  config.enable_affine_phase_compiler = true;
  const Gate calibrated = Identity(0U);
  CudaCuStateVecAutoBackend source(
      config, CompleteModel(config, qubits, calibrated, false));
  source.Initialize(qubits);
  source.ApplyGate(X(5U));
  source.ApplyGate(X(4U));
  const double before = source.stats().total_elapsed_ns;
  source.Finalize();
  Check(source.stats().finalization_actions == 2U &&
            source.stats().finalization_elapsed_ns > 0.0 &&
            source.stats().total_elapsed_ns > before &&
            source.stats().finalization_metadata_bytes_read > 0U &&
            source.stats().finalization_metadata_bytes_written > 0U,
        "sparse deferred finalization metrics propagate through auto");

  CudaCuStateVecAutoBackend destination(std::move(source));
  Check(destination.Amplitude(48U) ==
            std::complex<double>{1.0, 0.0},
        "move construction preserves finalized exact state");
  Check(source.num_qubits() == 0U,
        "moved-from auto backend reports no state");
  CheckThrows<std::logic_error>(
      [&source] { static_cast<void>(source.ExportState()); },
      "moved-from auto backend rejects observation");
}

void TestExternalDiagonalTelemetryPropagation() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate rotation = Rz(4U, 0.37);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, rotation, false));
  automatic.Initialize(qubits);
  automatic.ApplyGate(rotation);
  Check(
      automatic.stats()
              .external_diagonal_support_fast_path_commits == 1U &&
          automatic.stats().gate_traces.back()
                  .external_diagonal_support_fast_path_commits == 1U,
      "CUDA/cuStateVec auto propagates external diagonal child telemetry");
  automatic.Initialize(qubits);
  Check(
      automatic.stats()
              .external_diagonal_support_fast_path_commits == 0U,
      "CUDA/cuStateVec auto resets external diagonal aggregate telemetry");
}

void TestExternalDiagonalFinitenessIsolation() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate rotation = Rz(4U, 0.37);
  CudaCuStateVecAutoBackend automatic(
      config, CompleteModel(config, qubits, rotation, true));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  automatic.ApplyGate(H(0U));
  reference.ApplyGate(H(0U));
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(rotation);
    reference.ApplyGate(rotation);
  }
  Check(!automatic.using_dense_backend() &&
            automatic.conversion_attempts() == 0U,
        "unknown steady-state finiteness cannot consume a fresh-import "
        "CUDA/cuStateVec diagonal curve");
  Check(std::all_of(
            automatic.stats().gate_traces.begin() + 1,
            automatic.stats().gate_traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "isolated CUDA/cuStateVec diagonal gates retain scan/commit evidence");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "CUDA/cuStateVec finiteness isolation remains exact");
}

void TestExternalDiagonalRuntimeScanCalibration() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate rotation = Rz(4U, 0.37);
  AutoCalibrationModel model =
      CompleteModel(config, qubits, rotation, true);
  model.domain->finiteness_precondition = "runtime_scan_included";
  CudaCuStateVecAutoBackend automatic(config, std::move(model));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);

  automatic.ApplyGate(H(0U));
  reference.ApplyGate(H(0U));
  for (std::uint32_t repetition = 0U; repetition < 3U; ++repetition) {
    automatic.ApplyGate(rotation);
    reference.ApplyGate(rotation);
  }
  Check(automatic.using_dense_backend() &&
            automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 0U,
        "scan-inclusive CUDA/cuStateVec calibration remains in-domain for "
        "unknown steady-state finiteness");
  Check(std::all_of(
            automatic.stats().gate_traces.begin() + 1,
            automatic.stats().gate_traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "scan-inclusive CUDA/cuStateVec calibration prices each executed "
        "scan before conversion");
  Check(RelativeL2(automatic.ExportState(), reference.ExportState()) <=
            1.0e-12,
        "scan-inclusive CUDA/cuStateVec selection remains exact");
}

}  // namespace

int main() {
  if (setenv("SPARSEQ_POWER_PROFILE",
             "sparseq-auto-integration-test", 1) != 0) {
    std::cerr << "FAIL: could not establish test power-profile provenance\n";
    return 1;
  }
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::cout << "SKIP: no CUDA device is available\n";
    return 0;
  }
  try {
    TestDifferentialConversion(Precision::kFp64);
    TestDifferentialConversion(Precision::kFp32);
    TestMismatchBreaksStreak();
    TestExportCapFailClosed();
    TestPostCommitConversionFailure();
    TestCompleteDomainValidation();
    TestSparseFinalizationAndMove();
    TestExternalDiagonalTelemetryPropagation();
    TestExternalDiagonalFinitenessIsolation();
    TestExternalDiagonalRuntimeScanCalibration();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    ++failures;
  }
  if (failures != 0) {
    std::cerr << failures
              << " CUDA/cuStateVec auto backend test(s) failed\n";
    return 1;
  }
  std::cout
      << "CUDA/cuStateVec auto backend integration tests passed\n";
  return 0;
}
