#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/cuda_custatevec_portfolio_backend.hpp"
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
using sparseq::CudaCuStateVecPortfolioBackend;
using sparseq::CudaCuStateVecPortfolioCalibration;
using sparseq::CuStateVecBackend;
using sparseq::Gate;
using sparseq::PortfolioDecisionReason;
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
  } catch (const Exception&) {
    return;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << message << " (unexpected exception: "
              << error.what() << ")\n";
    ++failures;
    return;
  }
  std::cerr << "FAIL: " << message << " (no exception)\n";
  ++failures;
}

Gate OneTarget(std::string name, std::uint32_t target,
               std::vector<std::complex<double>> matrix) {
  Gate gate;
  gate.name = std::move(name);
  gate.targets = {target};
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

Gate ControlledX(std::uint32_t target, std::uint32_t control,
                 bool control_value) {
  Gate gate = X(target);
  gate.name = "cx";
  gate.controls = {{control, control_value}};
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

struct CurveSpec {
  Gate gate;
  double sparse_ns{};
  double vendor_ns{};
  double minimum_density{0.0};
  double maximum_density{1.0};
};

[[nodiscard]] AutoCalibrationModel CompleteModel(
    const BackendConfig& config, std::uint32_t num_qubits,
    const CurveSpec& specification) {
  AutoCalibrationModel model;
  model.points.push_back(
      CalibrationPoint{specification.minimum_density,
                       specification.sparse_ns,
                       specification.vendor_ns});
  if (specification.maximum_density !=
      specification.minimum_density) {
    model.points.push_back(
        CalibrationPoint{specification.maximum_density,
                         specification.sparse_ns,
                         specification.vendor_ns});
  }

  AutoCalibrationDomain domain;
  domain.precision = config.precision;
  domain.num_qubits = num_qubits;
  domain.block_bits = std::min(config.block_bits, num_qubits);
  domain.gate_name = specification.gate.name;
  domain.target = specification.gate.targets.front();
  domain.sparse_backend = "block_sparse_cuda";
  domain.dense_backend = "dense_cuquantum";
  domain.gate_arity =
      static_cast<std::uint32_t>(specification.gate.targets.size());
  domain.target_signature =
      sparseq::GateTargetSignature(specification.gate);
  domain.control_count =
      static_cast<std::uint32_t>(specification.gate.controls.size());
  domain.control_signature =
      sparseq::GateControlSignature(specification.gate);
  domain.algebra_class =
      sparseq::GateAlgebraClass(specification.gate);
  domain.gate_semantic_digest =
      sparseq::GateSemanticDigest(specification.gate);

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
          specification.gate, config, domain.block_bits)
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

[[nodiscard]] CudaCuStateVecPortfolioCalibration MakePortfolio(
    const BackendConfig& config, std::uint32_t num_qubits,
    const std::vector<CurveSpec>& specifications,
    const std::vector<Gate>& planned_gates,
    double conversion_ns) {
  CudaCuStateVecPortfolioCalibration result;
  for (const CurveSpec& specification : specifications) {
    AutoCalibrationModel model =
        CompleteModel(config, num_qubits, specification);
    const std::string cost_class =
        sparseq::PortfolioCostClassKey(*model.domain);
    const auto existing = result.curves.find(cost_class);
    if (existing == result.curves.end()) {
      result.curves.emplace(cost_class, std::move(model));
    } else {
      const auto& current = existing->second;
      if (current.points.size() != model.points.size() ||
          !std::equal(
              current.points.begin(), current.points.end(),
              model.points.begin(),
              [](const CalibrationPoint& left,
                 const CalibrationPoint& right) {
                return left.active_block_ratio ==
                           right.active_block_ratio &&
                       left.sparse_gate_ns == right.sparse_gate_ns &&
                       left.dense_gate_ns == right.dense_gate_ns;
              }) ||
          current.domain->finiteness_precondition !=
              model.domain->finiteness_precondition) {
        throw std::invalid_argument(
            "test portfolio has conflicting curves for one cost class");
      }
    }
  }
  for (const Gate& gate : planned_gates) {
    result.planned_gate_semantic_digests.push_back(
        sparseq::GateSemanticDigest(gate));
    result.planned_gate_cost_class_keys.push_back(
        sparseq::PortfolioCostClassKey(
            gate, std::min(config.block_bits, num_qubits)));
  }
  if (result.curves.empty()) {
    throw std::invalid_argument(
        "test portfolio helper requires at least one curve");
  }
  result.conversion.elapsed_ns = conversion_ns;
  result.conversion.artifact_digest =
      "sha256:test-host-staged-conversion";
  result.conversion.domain = *result.curves.begin()->second.domain;
  return result;
}

[[nodiscard]] double RelativeL2(
    const std::vector<std::complex<double>>& actual,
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
      error_squared /
      std::max(reference_squared, 1.0e-300L)));
}

void ApplyDifferential(
    CudaCuStateVecPortfolioBackend& automatic,
    CuStateVecBackend& reference, const std::vector<Gate>& gates,
    Precision precision) {
  const double tolerance =
      precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    automatic.ApplyGate(gates[index]);
    reference.ApplyGate(gates[index]);
    Check(RelativeL2(automatic.ExportState(),
                     reference.ExportState()) <= tolerance,
          "portfolio/vendor differential gate " +
              std::to_string(index) + " precision " +
              sparseq::ToString(precision));
  }
}

void TestMixedSignatureDifferential(Precision precision) {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(precision);
  const std::vector<Gate> gates = {
      X(5U), Identity(0U), Rz(3U, 0.371), X(1U),
      Swap(0U, 5U), ControlledX(4U, 1U, true),
      H(1U), Rz(4U, -0.217),
  };
  std::vector<CurveSpec> specifications;
  specifications.reserve(gates.size());
  for (std::size_t index = 0U; index < gates.size(); ++index) {
    specifications.push_back(
        CurveSpec{gates[index], index == 0U ? 1.0 : 20.0,
                  index == 0U ? 20.0 : 1.0});
  }
  CudaCuStateVecPortfolioBackend automatic(
      config, MakePortfolio(config, qubits, specifications, gates, 5.0));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);
  ApplyDifferential(automatic, reference, gates, precision);

  const auto& selector = automatic.selector_telemetry();
  Check(automatic.name() == "auto_cuda_cuquantum_portfolio",
        "portfolio exposes stable backend name");
  Check(automatic.using_dense_backend() &&
            automatic.stats().representation_conversions == 1U &&
            automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 0U,
        "three different calibrated signatures publish one conversion");
  Check(selector.decisions.size() == gates.size() &&
            selector.sparse_decision_gates == 4U &&
            selector.matched_signature_gates == 4U &&
            selector.predicted_dense_win_gates == 3U &&
            selector.decision_domain_coverage() == 1.0,
        "selector coverage counts only the sparse decision prefix");
  Check(selector.decisions[1U].reason ==
            PortfolioDecisionReason::kBuildingDenseWinStreak &&
            selector.decisions[2U].reason ==
                PortfolioDecisionReason::kBuildingDenseWinStreak &&
            selector.decisions[3U].reason ==
                PortfolioDecisionReason::kConverted &&
            selector.decisions[3U].conversion_triggered,
        "dense-win streak spans distinct cost classes");
  Check(selector.decisions[3U].
                predicted_remaining_fixed_sparse_ns == 80.0 &&
            selector.decisions[3U].
                predicted_remaining_fixed_vendor_ns == 9.0 &&
            selector.decisions[3U].
                predicted_remaining_offline_oracle_ns == 9.0 &&
            selector.decisions[3U].predicted_regret_input_ns == 0.0,
        "fixed baselines and one-switch oracle expose break-even inputs");
  Check(selector.predicted_fixed_sparse_prefix_ns == 61.0 &&
            selector.predicted_fixed_vendor_prefix_ns == 23.0 &&
            selector.predicted_offline_oracle_prefix_ns == 4.0 &&
            selector.predicted_online_prefix_ns == 61.0 &&
            selector.selector_elapsed_ns > 0.0,
        "prefix counterfactuals and selector overhead are explicit");
  Check(automatic.conversion_elapsed_ns() > 0.0 &&
            automatic.conversion_host_staging_bytes() ==
                (std::uint64_t{1} << qubits) *
                    sizeof(std::complex<double>) &&
            automatic.conversion_transfer_bytes() > 0U,
        "actual host-staged conversion time and bytes are visible");
  Check(automatic.stats().structural_false_zero_events == 0U,
        "selector never changes exact structural-zero correctness");
  Check(
      automatic.stats()
              .external_diagonal_support_fast_path_commits == 1U &&
          automatic.stats().gate_traces[2U]
                  .external_diagonal_support_fast_path_commits == 1U,
      "portfolio preserves external diagonal child telemetry");
}

void TestUnmatchedAndDensityOodReset() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate identity = Identity(0U);
  const Gate rotation = Rz(3U, 0.19);
  const Gate unknown = H(5U);
  const Gate bit_flip = X(0U);
  const Gate second_identity = Identity(1U);
  const Gate swap = Swap(0U, 5U);
  const std::vector<Gate> gates = {
      identity, rotation, unknown, identity, bit_flip, second_identity,
      swap, rotation, swap,
  };
  const std::vector<CurveSpec> specifications = {
      {identity, 20.0, 1.0}, {rotation, 20.0, 1.0},
      {bit_flip, 20.0, 1.0}, {second_identity, 20.0, 1.0},
      {swap, 20.0, 1.0},
  };
  std::vector<Gate> planned = gates;
  planned[2U] = rotation;
  CudaCuStateVecPortfolioBackend automatic(
      config, MakePortfolio(
                  config, qubits, specifications, planned, 5.0));
  automatic.Initialize(qubits);
  for (const Gate& gate : gates) {
    automatic.ApplyGate(gate);
  }
  const auto& telemetry = automatic.selector_telemetry();
  Check(telemetry.decisions[2U].reason ==
            PortfolioDecisionReason::kSignatureOutOfDomain &&
            telemetry.signature_ood_gates == 1U,
        "unmatched exact gate signature is OOD and resets the streak");
  Check(telemetry.decisions[3U].consecutive_dense_wins == 1U &&
            telemetry.decisions[4U].consecutive_dense_wins == 2U &&
            telemetry.decisions[5U].reason ==
                PortfolioDecisionReason::kConverted,
        "three new covered signatures are required after signature OOD");

  const std::vector<Gate> density_plan = {
      identity, identity, identity, identity,
  };
  const std::vector<CurveSpec> density_specs = {
      {identity, 20.0, 1.0, 0.5, 1.0},
  };
  CudaCuStateVecPortfolioBackend density_ood(
      config, MakePortfolio(config, qubits, density_specs,
                            density_plan, 1.0));
  density_ood.Initialize(qubits);
  for (const Gate& gate : density_plan) {
    density_ood.ApplyGate(gate);
  }
  Check(!density_ood.using_dense_backend() &&
            density_ood.selector_telemetry().density_ood_gates ==
                density_plan.size() &&
            density_ood.selector_telemetry().decisions.front().reason ==
                PortfolioDecisionReason::kDensityOutOfDomain &&
            density_ood.selector_telemetry().
                    decision_domain_coverage() == 0.0,
        "density extrapolation is rejected rather than clamped");
}

void TestExternalDiagonalFinitenessIsolation() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  config.enable_certified_support_fast_path = false;
  config.enable_deferred_monomial_epoch = false;
  const Gate mixing = H(0U);
  const Gate rotation = Rz(4U, 0.31);
  const std::vector<Gate> planned = {
      mixing, rotation, rotation, rotation,
  };
  const std::vector<CurveSpec> specifications = {
      {mixing, 1.0, 20.0}, {rotation, 20.0, 1.0},
  };
  CudaCuStateVecPortfolioBackend automatic(
      config, MakePortfolio(config, qubits, specifications,
                            planned, 1.0));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);
  ApplyDifferential(automatic, reference, planned, Precision::kFp64);

  const auto& telemetry = automatic.selector_telemetry();
  Check(!automatic.using_dense_backend() &&
            automatic.stats().representation_conversions == 0U,
        "fresh-import external-diagonal curves cannot consume unknown "
        "steady-state finiteness");
  Check(telemetry.signature_ood_gates == 3U &&
            telemetry.predicted_dense_win_gates == 0U,
        "portfolio classifies every uncertified diagonal pre-state as OOD");
  Check(std::all_of(
            automatic.stats().gate_traces.begin() + 1,
            automatic.stats().gate_traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "isolated diagonal execution retains exact scan/commit evidence");

  const std::vector<CurveSpec> scan_inclusive_specifications = {
      {mixing, 1.0, 20.0}, {rotation, 1.0, 20.0},
  };
  CudaCuStateVecPortfolioCalibration scan_inclusive_calibration =
      MakePortfolio(config, qubits, scan_inclusive_specifications,
                    planned, 1.0);
  const std::string rotation_cost_class =
      sparseq::PortfolioCostClassKey(
          rotation, std::min(config.block_bits, qubits));
  auto rotation_curve =
      scan_inclusive_calibration.curves.find(rotation_cost_class);
  Check(rotation_curve != scan_inclusive_calibration.curves.end(),
        "scan-inclusive portfolio contains the diagonal curve");
  rotation_curve->second.domain->finiteness_precondition =
      "runtime_scan_included";
  CudaCuStateVecPortfolioBackend scan_inclusive(
      config, std::move(scan_inclusive_calibration));
  CuStateVecBackend scan_reference(config);
  scan_inclusive.Initialize(qubits);
  scan_reference.Initialize(qubits);
  ApplyDifferential(
      scan_inclusive, scan_reference, planned, Precision::kFp64);
  const auto& scan_telemetry =
      scan_inclusive.selector_telemetry();
  Check(!scan_inclusive.using_dense_backend() &&
            scan_telemetry.matched_signature_gates == planned.size() &&
            scan_telemetry.signature_ood_gates == 0U &&
            scan_telemetry.decision_domain_coverage() == 1.0,
        "scan-inclusive portfolio curve matches every unknown-finiteness "
        "diagonal pre-state");
  Check(std::all_of(
            scan_inclusive.stats().gate_traces.begin() + 1,
            scan_inclusive.stats().gate_traces.end(),
            [](const sparseq::GateTrace& trace) {
              return trace.finiteness_certificate_scanned &&
                     trace.external_diagonal_support_fast_path_commits == 1U;
            }),
        "scan-inclusive portfolio execution retains exact scan evidence");
}

void TestCostClassReuseKeepsExactScheduleBinding() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate representative = Rz(0U, 0.71);
  const std::vector<Gate> planned = {
      Rz(0U, 0.11), Rz(1U, -0.22), Rz(0U, 0.37),
  };
  const std::vector<CurveSpec> specifications = {
      {representative, 1.0, 20.0},
  };
  CudaCuStateVecPortfolioCalibration calibration =
      MakePortfolio(config, qubits, specifications, planned, 1.0);
  Check(calibration.curves.size() == 1U &&
            calibration.curves.begin()->first ==
                "sparseq-cost-class-v1:b=2|a=general_diagonal"
                "|r=1|t=I|c=0|u=none" &&
            sparseq::GateSemanticDigest(representative) !=
                sparseq::GateSemanticDigest(planned.front()) &&
            std::all_of(
                calibration.planned_gate_cost_class_keys.begin(),
                calibration.planned_gate_cost_class_keys.end(),
                [&calibration](const std::string& key) {
                  return key == calibration.curves.begin()->first;
                }),
        "angles and internal target numbers share one deterministic cost "
        "class");

  CudaCuStateVecPortfolioBackend reusable(
      config, std::move(calibration));
  reusable.Initialize(qubits);
  for (const Gate& gate : planned) {
    reusable.ApplyGate(gate);
  }
  const auto& reusable_telemetry =
      reusable.selector_telemetry();
  Check(reusable_telemetry.matched_signature_gates == planned.size() &&
            reusable_telemetry.schedule_ood_gates == 0U &&
            std::all_of(
                reusable_telemetry.decisions.begin(),
                reusable_telemetry.decisions.end(),
                [](const auto& decision) {
                  return decision.curve_matched &&
                         decision.schedule_matched &&
                         !decision.cost_class_key.empty();
                }),
        "one cost curve covers multiple exact gates in the bound schedule");

  CudaCuStateVecPortfolioBackend exact_guard(
      config, MakePortfolio(
                  config, qubits, specifications, planned, 1.0));
  exact_guard.Initialize(qubits);
  const Gate same_class_wrong_schedule = Rz(1U, -0.91);
  exact_guard.ApplyGate(same_class_wrong_schedule);
  const auto& guarded =
      exact_guard.selector_telemetry().decisions.front();
  Check(guarded.curve_matched && !guarded.schedule_matched &&
            guarded.reason ==
                PortfolioDecisionReason::kScheduleOutOfDomain,
        "cost-class reuse never relaxes exact semantic schedule binding");
}

void TestScheduleAndHorizonOod() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate identity = Identity(0U);
  const Gate rotation = Rz(3U, 0.29);
  const Gate bit_flip = X(2U);
  const Gate swap = Swap(0U, 5U);
  const std::vector<Gate> planned = {
      identity, rotation, bit_flip, swap, swap, swap,
  };
  const std::vector<CurveSpec> specifications = {
      {identity, 20.0, 1.0}, {rotation, 20.0, 1.0},
      {bit_flip, 20.0, 1.0}, {swap, 20.0, 1.0},
  };
  CudaCuStateVecPortfolioBackend schedule_ood(
      config, MakePortfolio(config, qubits, specifications,
                            planned, 1.0));
  schedule_ood.Initialize(qubits);
  const std::vector<Gate> actual = {
      identity, bit_flip, bit_flip, swap,
  };
  for (const Gate& gate : actual) {
    schedule_ood.ApplyGate(gate);
  }
  Check(!schedule_ood.using_dense_backend() &&
            schedule_ood.selector_telemetry().schedule_ood_gates ==
                1U &&
            schedule_ood.selector_telemetry().decisions[1U].reason ==
                PortfolioDecisionReason::kScheduleOutOfDomain,
        "runtime schedule mismatch fails closed and resets the streak");

  const Gate unknown_suffix = H(5U);
  const std::vector<Gate> horizon_plan = {
      identity, rotation, bit_flip, unknown_suffix,
  };
  std::vector<CurveSpec> horizon_specifications = specifications;
  horizon_specifications.push_back(
      {unknown_suffix, 20.0, 1.0, 0.5, 1.0});
  CudaCuStateVecPortfolioBackend horizon_ood(
      config, MakePortfolio(config, qubits, horizon_specifications,
                            horizon_plan, 1.0));
  horizon_ood.Initialize(qubits);
  for (const Gate& gate : horizon_plan) {
    horizon_ood.ApplyGate(gate);
  }
  Check(!horizon_ood.using_dense_backend() &&
            horizon_ood.selector_telemetry().
                    horizon_ood_evaluations == 1U &&
            horizon_ood.selector_telemetry().decisions[2U].reason ==
                PortfolioDecisionReason::kHorizonOutOfDomain &&
            horizon_ood.selector_telemetry().decisions[2U].
                    horizon_covered_gates == 0U,
        "out-of-density remaining cost class prevents conversion");
}

void TestBreakEvenAndExportCap() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const std::vector<Gate> short_plan = {
      Identity(0U), Rz(3U, 0.33), X(2U), Swap(0U, 5U),
  };
  std::vector<CurveSpec> specifications;
  for (const Gate& gate : short_plan) {
    specifications.push_back({gate, 20.0, 1.0});
  }
  CudaCuStateVecPortfolioBackend not_amortized(
      config, MakePortfolio(config, qubits, specifications,
                            short_plan, 100.0));
  not_amortized.Initialize(qubits);
  for (const Gate& gate : short_plan) {
    not_amortized.ApplyGate(gate);
  }
  Check(!not_amortized.using_dense_backend() &&
            not_amortized.conversion_attempts() == 0U &&
            not_amortized.selector_telemetry().
                    nonamortized_conversion_decisions >= 1U &&
            not_amortized.selector_telemetry().decisions[2U].reason ==
                PortfolioDecisionReason::kConversionNotAmortized,
        "three local wins cannot switch without suffix amortization");

  BackendConfig capped_config = config;
  capped_config.max_export_amplitudes = 32U;
  const std::vector<Gate> long_plan = {
      Identity(0U), Rz(3U, 0.33), X(2U), Swap(0U, 5U),
      Identity(0U), Rz(3U, 0.33), X(2U),
  };
  specifications.clear();
  for (const Gate& gate : long_plan) {
    specifications.push_back({gate, 20.0, 1.0});
  }
  CudaCuStateVecPortfolioBackend export_capped(
      capped_config,
      MakePortfolio(capped_config, qubits, specifications,
                    long_plan, 1.0));
  export_capped.Initialize(qubits);
  for (const Gate& gate : long_plan) {
    export_capped.ApplyGate(gate);
  }
  Check(!export_capped.using_dense_backend() &&
            export_capped.conversion_disabled_due_to_export_cap() &&
            !export_capped.conversion_disabled_due_to_failure() &&
            export_capped.conversion_disable_events() == 1U &&
            export_capped.conversion_attempts() == 0U,
        "export cap permanently disables conversion before transfer");
}

void TestConversionFailureIsExact() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  const std::vector<Gate> gates = {
      Identity(0U), Rz(3U, 0.41), X(2U), Swap(0U, 5U),
      ControlledX(4U, 1U, true), H(5U), Rz(1U, -0.27),
  };
  std::vector<CurveSpec> specifications;
  for (const Gate& gate : gates) {
    specifications.push_back({gate, 20.0, 1.0});
  }
  CudaCuStateVecPortfolioBackend automatic(
      config, MakePortfolio(config, qubits, specifications, gates, 1.0));
  CuStateVecBackend reference(config);
  automatic.Initialize(qubits);
  reference.Initialize(qubits);
  CudaCuStateVecPortfolioBackend::
      SetPostImportConversionFailureForTesting(true);
  ApplyDifferential(automatic, reference, gates, Precision::kFp64);

  Check(!automatic.using_dense_backend() &&
            automatic.conversion_disabled_due_to_failure() &&
            automatic.conversion_attempts() == 1U &&
            automatic.conversion_failures() == 1U &&
            automatic.conversion_disable_events() == 1U &&
            automatic.stats().representation_conversions == 0U,
        "failed candidate publication retains exact sparse authority");
  Check(automatic.selector_telemetry().decisions[2U].reason ==
            PortfolioDecisionReason::kConversionFailed &&
            automatic.selector_telemetry().decisions[2U].
                conversion_triggered &&
            automatic.conversion_elapsed_ns() > 0.0 &&
            automatic.conversion_host_staging_bytes() > 0U &&
            automatic.conversion_transfer_bytes() > 0U,
        "failed conversion remains visible in decisions, time, and bytes");
  Check(automatic.stats().gates_applied == gates.size() &&
            automatic.stats().structural_false_zero_events == 0U,
        "post-failure gates commit exactly once with no false zeros");
}

void TestValidation() {
  constexpr std::uint32_t qubits = 5U;
  BackendConfig config = Config(Precision::kFp64);
  const Gate identity = Identity(0U);
  const Gate rotation = Rz(3U, 0.51);
  const std::vector<Gate> plan = {identity, rotation, identity};
  const std::vector<CurveSpec> specs = {
      {identity, 20.0, 1.0}, {rotation, 20.0, 1.0},
  };

  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaCuStateVecPortfolioBackend invalid(
            config, CudaCuStateVecPortfolioCalibration{});
        static_cast<void>(invalid);
      },
      "empty portfolio is rejected");

  CudaCuStateVecPortfolioCalibration bad_key =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  auto node = bad_key.curves.extract(bad_key.curves.begin());
  node.key() = "different-cost-class";
  bad_key.curves.insert(std::move(node));
  CheckThrows<std::invalid_argument>(
      [&config, &bad_key] {
        CudaCuStateVecPortfolioBackend invalid(config,
                                               std::move(bad_key));
        static_cast<void>(invalid);
      },
      "map key must bind the deterministic cost class");

  CudaCuStateVecPortfolioCalibration mismatched_horizons =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  mismatched_horizons.planned_gate_cost_class_keys.pop_back();
  CheckThrows<std::invalid_argument>(
      [&config, &mismatched_horizons] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(mismatched_horizons));
        static_cast<void>(invalid);
      },
      "semantic and cost-class horizons must remain parallel");

  CudaCuStateVecPortfolioCalibration duplicate_targets =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  auto& duplicate_target_domain =
      *duplicate_targets.curves.begin()->second.domain;
  duplicate_target_domain.gate_arity = 2U;
  duplicate_target_domain.target_signature =
      std::to_string(duplicate_target_domain.target) + "," +
      std::to_string(duplicate_target_domain.target);
  CheckThrows<std::invalid_argument>(
      [&config, &duplicate_targets] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(duplicate_targets));
        static_cast<void>(invalid);
      },
      "duplicate calibration targets are rejected");

  CudaCuStateVecPortfolioCalibration duplicate_controls =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  auto& duplicate_control_domain =
      *duplicate_controls.curves.begin()->second.domain;
  const std::uint32_t distinct_control =
      duplicate_control_domain.target == 0U ? 1U : 0U;
  duplicate_control_domain.control_count = 2U;
  duplicate_control_domain.control_signature =
      std::to_string(distinct_control) + "=1," +
      std::to_string(distinct_control) + "=0";
  CheckThrows<std::invalid_argument>(
      [&config, &duplicate_controls] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(duplicate_controls));
        static_cast<void>(invalid);
      },
      "duplicate calibration controls are rejected");

  CudaCuStateVecPortfolioCalibration overlapping_control =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  auto& overlapping_domain =
      *overlapping_control.curves.begin()->second.domain;
  overlapping_domain.control_count = 1U;
  overlapping_domain.control_signature =
      std::to_string(overlapping_domain.target) + "=1";
  CheckThrows<std::invalid_argument>(
      [&config, &overlapping_control] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(overlapping_control));
        static_cast<void>(invalid);
      },
      "target-control overlap is rejected");

  CudaCuStateVecPortfolioCalibration mixed_policy =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  auto second = std::next(mixed_policy.curves.begin());
  second->second.domain->trace_orbit_activity = false;
  CheckThrows<std::invalid_argument>(
      [&config, &mixed_policy] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(mixed_policy));
        static_cast<void>(invalid);
      },
      "portfolio curves must share one execution policy");

  CudaCuStateVecPortfolioCalibration wrong_pair =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  wrong_pair.curves.begin()->second.domain->dense_backend =
      "dense_cuda";
  CheckThrows<std::invalid_argument>(
      [&config, &wrong_pair] {
        CudaCuStateVecPortfolioBackend invalid(config,
                                               std::move(wrong_pair));
        static_cast<void>(invalid);
      },
      "wrong backend pair is rejected");

  CudaCuStateVecPortfolioCalibration missing_provenance =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  missing_provenance.curves.begin()->second.domain->device_name.reset();
  CheckThrows<std::invalid_argument>(
      [&config, &missing_provenance] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(missing_provenance));
        static_cast<void>(invalid);
      },
      "missing per-curve provenance is rejected");

  CudaCuStateVecPortfolioCalibration wrong_conversion_domain =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  wrong_conversion_domain.conversion.domain.block_bits = 1U;
  CheckThrows<std::invalid_argument>(
      [&config, &wrong_conversion_domain] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(wrong_conversion_domain));
        static_cast<void>(invalid);
      },
      "conversion calibration must share geometry and provenance");

  CudaCuStateVecPortfolioCalibration zero_conversion =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  zero_conversion.conversion.elapsed_ns = 0.0;
  CheckThrows<std::invalid_argument>(
      [&config, &zero_conversion] {
        CudaCuStateVecPortfolioBackend invalid(
            config, std::move(zero_conversion));
        static_cast<void>(invalid);
      },
      "zero conversion latency is not a production calibration");

  CudaCuStateVecPortfolioCalibration wrong_runtime =
      MakePortfolio(config, qubits, specs, plan, 1.0);
  for (auto& [digest, model] : wrong_runtime.curves) {
    static_cast<void>(digest);
    *model.domain->device_name += "-different";
  }
  *wrong_runtime.conversion.domain.device_name += "-different";
  CudaCuStateVecPortfolioBackend runtime_invalid(
      config, std::move(wrong_runtime));
  CheckThrows<std::invalid_argument>(
      [&runtime_invalid] { runtime_invalid.Initialize(qubits); },
      "runtime platform mismatch fails before state allocation");
}

void TestSparseFinalizeImportAndMove() {
  constexpr std::uint32_t qubits = 6U;
  BackendConfig config = Config(Precision::kFp64);
  config.trace_orbit_activity = false;
  config.enable_affine_phase_compiler = true;
  const std::vector<Gate> gates = {X(5U), X(4U)};
  const std::vector<CurveSpec> specs = {
      {gates[0U], 1.0, 20.0}, {gates[1U], 1.0, 20.0},
  };
  CudaCuStateVecPortfolioBackend source(
      config, MakePortfolio(config, qubits, specs, gates, 5.0));
  source.Initialize(qubits);
  for (const Gate& gate : gates) {
    source.ApplyGate(gate);
  }
  const double before = source.stats().total_elapsed_ns;
  source.Finalize();
  Check(source.stats().finalization_actions == 2U &&
            source.stats().finalization_elapsed_ns > 0.0 &&
            source.stats().total_elapsed_ns > before,
        "sparse deferred finalization propagates through portfolio");

  CudaCuStateVecPortfolioBackend destination(std::move(source));
  Check(destination.Amplitude(48U) ==
            std::complex<double>{1.0, 0.0},
        "move construction preserves exact finalized state");
  Check(source.num_qubits() == 0U &&
            source.selector_telemetry().decisions.empty(),
        "moved-from portfolio exposes inert telemetry");
  CheckThrows<std::logic_error>(
      [&source] { static_cast<void>(source.ExportState()); },
      "moved-from portfolio rejects observation");

  std::vector<std::complex<double>> initial(
      std::uint64_t{1} << qubits, {0.0, 0.0});
  initial[7U] = {1.0, 0.0};
  destination.ImportState(initial);
  Check(destination.stats().gates_applied == 0U &&
            destination.selector_telemetry().decisions.empty() &&
            destination.Amplitude(7U) ==
                std::complex<double>{1.0, 0.0},
        "ImportState starts a fresh exact portfolio execution horizon");
}

}  // namespace

int main() {
  if (setenv("SPARSEQ_POWER_PROFILE",
             "sparseq-portfolio-integration-test", 1) != 0) {
    std::cerr
        << "FAIL: could not establish test power-profile provenance\n";
    return 1;
  }
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::cout << "SKIP: no CUDA device is available\n";
    return 0;
  }
  try {
    TestMixedSignatureDifferential(Precision::kFp64);
    TestMixedSignatureDifferential(Precision::kFp32);
    TestUnmatchedAndDensityOodReset();
    TestExternalDiagonalFinitenessIsolation();
    TestCostClassReuseKeepsExactScheduleBinding();
    TestScheduleAndHorizonOod();
    TestBreakEvenAndExportCap();
    TestConversionFailureIsExact();
    TestValidation();
    TestSparseFinalizeImportAndMove();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
    ++failures;
  }
  CudaCuStateVecPortfolioBackend::
      SetPostImportConversionFailureForTesting(false);
  if (failures != 0) {
    std::cerr << failures
              << " CUDA/cuStateVec portfolio test(s) failed\n";
    return 1;
  }
  std::cout
      << "CUDA/cuStateVec portfolio integration tests passed\n";
  return 0;
}
