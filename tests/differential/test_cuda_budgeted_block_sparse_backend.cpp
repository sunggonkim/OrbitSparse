#include "sparseq/cuda_backend.hpp"
#include "sparseq/cuda_budgeted_block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"

#include <cuda_runtime_api.h>

#ifdef SPARSEQ_HAS_CUQUANTUM
#include "sparseq/custatevec_backend.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::AccuracyContractId;
using sparseq::Backend;
using sparseq::BackendConfig;
using sparseq::Control;
using sparseq::CudaBackend;
using sparseq::CudaBudgetedBlockSparseBackend;
using sparseq::CudaBudgetedBlockSparseConfig;
using sparseq::CudaBudgetedPublicationMode;
using sparseq::CudaBudgetedProjectionMode;
using sparseq::DenseBackend;
using sparseq::Gate;
using sparseq::PolicyDigest;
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

PolicyDigest TestDigest(std::uint8_t seed = 1U) {
  PolicyDigest digest{};
  for (std::size_t index = 0U; index < digest.size(); ++index) {
    digest[index] =
        static_cast<std::uint8_t>(seed + static_cast<std::uint8_t>(index));
  }
  return digest;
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
  return OneTarget(
      "x", target,
      {{0.0, 0.0}, {1.0, 0.0},
       {1.0, 0.0}, {0.0, 0.0}},
      std::move(controls));
}

Gate Y(std::uint32_t target, std::vector<Control> controls = {}) {
  return OneTarget(
      "y", target,
      {{0.0, 0.0}, {0.0, -1.0},
       {0.0, 1.0}, {0.0, 0.0}},
      std::move(controls));
}

Gate Z(std::uint32_t target, std::vector<Control> controls = {}) {
  return OneTarget(
      "z", target,
      {{1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {-1.0, 0.0}},
      std::move(controls));
}

Gate S(std::uint32_t target, std::vector<Control> controls = {}) {
  return OneTarget(
      "s", target,
      {{1.0, 0.0}, {0.0, 0.0},
       {0.0, 0.0}, {0.0, 1.0}},
      std::move(controls));
}

Gate H(std::uint32_t target, std::vector<Control> controls = {}) {
  const double scale = 1.0 / std::sqrt(2.0);
  return OneTarget(
      "h", target,
      {{scale, 0.0}, {scale, 0.0},
       {scale, 0.0}, {-scale, 0.0}},
      std::move(controls));
}

Gate Ry(std::uint32_t target, double small_probability) {
  const double sine = std::sqrt(small_probability);
  const double cosine = std::sqrt(1.0 - small_probability);
  return OneTarget(
      "ry", target,
      {{cosine, 0.0}, {-sine, 0.0},
       {sine, 0.0}, {cosine, 0.0}});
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

Gate AsymmetricCnot(std::uint32_t target0,
                    std::uint32_t target1) {
  Gate gate;
  gate.name = "asymmetric_cnot";
  gate.targets = {target0, target1};
  // Matrix sub-index bit zero is targets[0].
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
  };
  return gate;
}

Gate Cz(std::uint32_t target0, std::uint32_t target1,
        std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "cz";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  gate.matrix = {
      {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {-1.0, 0.0},
  };
  return gate;
}

Gate CustomSignedMonomial(
    std::uint32_t target0, std::uint32_t target1,
    std::vector<Control> controls = {}) {
  Gate gate;
  gate.name = "unnamed_signed_monomial";
  gate.targets = {target0, target1};
  gate.controls = std::move(controls);
  // Column-to-row map [2, 0, 3, 1] with phases [i, -1, -i, 1].
  gate.matrix = {
      {0.0, 0.0}, {-1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0},
      {0.0, 1.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0},
      {0.0, 0.0}, {0.0, 0.0}, {0.0, -1.0}, {0.0, 0.0},
  };
  return gate;
}

Gate HadamardPair(std::uint32_t target0,
                  std::uint32_t target1) {
  constexpr double kScale = 0.5;
  Gate gate;
  gate.name = "hadamard_pair";
  gate.targets = {target0, target1};
  gate.matrix = {
      {kScale, 0.0}, {kScale, 0.0},
      {kScale, 0.0}, {kScale, 0.0},
      {kScale, 0.0}, {-kScale, 0.0},
      {kScale, 0.0}, {-kScale, 0.0},
      {kScale, 0.0}, {kScale, 0.0},
      {-kScale, 0.0}, {-kScale, 0.0},
      {kScale, 0.0}, {-kScale, 0.0},
      {-kScale, 0.0}, {kScale, 0.0},
  };
  return gate;
}

double RelativeL2(
    std::span<const std::complex<double>> actual,
    std::span<const std::complex<double>> expected) {
  long double error2 = 0.0L;
  long double reference2 = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error2 += std::norm(
        std::complex<long double>{
            static_cast<long double>(
                actual[index].real() - expected[index].real()),
            static_cast<long double>(
                actual[index].imag() - expected[index].imag())});
    reference2 += std::norm(
        std::complex<long double>{
            static_cast<long double>(expected[index].real()),
            static_cast<long double>(expected[index].imag())});
  }
  return static_cast<double>(
      std::sqrt(error2 / std::max(reference2, 1.0e-300L)));
}

double SquaredFidelity(
    std::span<const std::complex<double>> left,
    std::span<const std::complex<double>> right) {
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
  return static_cast<double>(
      std::norm(inner) / (left_norm2 * right_norm2));
}

double SquaredNorm(
    std::span<const std::complex<double>> state) {
  long double norm2 = 0.0L;
  for (const std::complex<double> value : state) {
    norm2 += std::norm(
        std::complex<long double>{
            static_cast<long double>(value.real()),
            static_cast<long double>(value.imag())});
  }
  return static_cast<double>(norm2);
}

std::uint64_t CountNonzero(
    std::span<const std::complex<double>> state) {
  return static_cast<std::uint64_t>(std::count_if(
      state.begin(), state.end(),
      [](const std::complex<double> value) {
        return value.real() != 0.0 || value.imag() != 0.0;
      }));
}

std::vector<std::complex<double>> TwoBlockFixture(
    std::uint32_t qubits, std::uint32_t block_bits,
    double removable_mass);

void ApplyAndCompare(
    CudaBudgetedBlockSparseBackend& budgeted, Backend& reference,
    const Gate& gate, double tolerance, const std::string& scenario) {
  budgeted.ApplyGate(gate);
  reference.ApplyGate(gate);
  const double error =
      RelativeL2(budgeted.ExportState(), reference.ExportState());
  Check(error <= tolerance,
        scenario + " after " + gate.name +
            " relative-L2=" + std::to_string(error));
}

void TestConfigurationValidation() {
  CudaBudgetedBlockSparseConfig config;
  config.accuracy_contract = AccuracyContractId::kF99;
  config.backend.precision = Precision::kFp32;
  config.policy_digest = TestDigest();
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "approximate FP32 is rejected because quantization is unbudgeted");

  config.backend.precision = Precision::kFp64;
  config.policy_digest = {};
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "approximate policy requires a digest");

  config.policy_digest = TestDigest();
  config.approximation_interval = 0U;
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "zero approximation interval is rejected");

  config.approximation_interval = 1U;
  config.minimum_retained_mass_fraction =
      std::numeric_limits<double>::quiet_NaN();
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "nonfinite retained-mass policy is rejected");

  config.minimum_retained_mass_fraction = 0.0;
  config.policy_digest = TestDigest(42U);
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "arbitrary nonzero policy digest is rejected");
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend valid(config);
  static_cast<void>(valid);
  config.enable_signed_monomial_fast_path =
      !config.enable_signed_monomial_fast_path;
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "policy digest binds the signed-monomial fast-path ablation");
  config.enable_signed_monomial_fast_path =
      !config.enable_signed_monomial_fast_path;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  config.enable_support_only_fast_path =
      !config.enable_support_only_fast_path;
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "policy digest binds the support-only fast-path ablation");
  config.enable_support_only_fast_path =
      !config.enable_support_only_fast_path;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  config.projection_mode =
      CudaBudgetedProjectionMode::kFixedScoped;
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "policy digest binds the projection controller mode");
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend scoped(config);
  static_cast<void>(scoped);

  const PolicyDigest commit_digest = config.policy_digest;
  config.publication_mode =
      CudaBudgetedPublicationMode::kShadowNoDelete;
  const PolicyDigest shadow_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  Check(commit_digest != shadow_digest,
        "policy digest separates commit and shadow publication");
  config.policy_digest = shadow_digest;
  CudaBudgetedBlockSparseBackend shadow(config);
  Check(shadow.shadow_ledger() != nullptr,
        "shadow publication exposes its counterfactual ledger");
  Check(std::string_view(sparseq::ToString(
            CudaBudgetedPublicationMode::kCommit)) == "commit" &&
            std::string_view(sparseq::ToString(
                CudaBudgetedPublicationMode::kShadowNoDelete)) ==
                "shadow_no_delete",
        "publication modes have canonical strings");
  config.publication_mode =
      static_cast<CudaBudgetedPublicationMode>(255U);
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "unknown publication mode is rejected");
  config.publication_mode =
      CudaBudgetedPublicationMode::kCommit;

  config.projection_opportunities = {
      {0U, 1U, 0U, "fnv1a64-gate-v1:0000000000000001"}};
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CheckThrows<std::invalid_argument>(
      [&config] {
        CudaBudgetedBlockSparseBackend backend(config);
        static_cast<void>(backend);
      },
      "fixed projection mode rejects mass-epoch plan fields");
}

void TestExactDifferential() {
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    const double tolerance =
        precision == Precision::kFp32 ? 1.0e-5 : 1.0e-12;
    for (const std::uint32_t qubits : {4U, 8U, 12U, 16U, 20U}) {
      CudaBudgetedBlockSparseConfig config;
      config.backend.precision = precision;
      config.backend.block_bits = std::min(5U, qubits);
      config.backend.max_export_amplitudes =
          std::uint64_t{1} << 20U;
      config.backend.trace_nonzero_amplitudes = true;
      config.accuracy_contract = AccuracyContractId::kExact;

      CudaBudgetedBlockSparseBackend budgeted(config);
      BackendConfig dense_config = config.backend;
      CudaBackend dense(dense_config, false);
      budgeted.Initialize(qubits);
      dense.Initialize(qubits);

      const std::uint32_t high = qubits - 1U;
      const std::uint32_t middle = qubits / 2U;
      const std::vector<Gate> gates{
          H(0U),
          X(high),
          H(high),
          X(middle, {{high, true}}),
          Swap(0U, high),
          AsymmetricCnot(0U, high),
          HadamardPair(0U, high),
      };
      const std::string scenario =
          std::string("exact ") +
          (precision == Precision::kFp32 ? "fp32 q" : "fp64 q") +
          std::to_string(qubits);
      for (const Gate& gate : gates) {
        ApplyAndCompare(
            budgeted, dense, gate, tolerance, scenario);
      }
      Check(budgeted.ledger().receipts().empty(),
            scenario + " has no approximation receipt");
      Check(
          budgeted.pruning_counters().approximately_deleted_blocks == 0U,
          scenario + " makes no approximate deletion");
      Check(
          budgeted.stats().structural_false_zero_events == 0U,
          scenario + " has zero false-zero events");
      Check(
          budgeted.ledger().semantic_generation() == gates.size(),
          scenario + " advances one semantic generation per gate");
      if (qubits == 20U) {
        const std::uint64_t dense_payload_bytes =
            (std::uint64_t{1} << qubits) *
            (precision == Precision::kFp32 ? 8U : 16U);
        Check(
            budgeted.stats().peak_allocated_bytes <
                dense_payload_bytes,
            scenario +
                " keeps packed state and active-ID metadata below dense");
        Check(
            budgeted.pruning_counters().host_scalar_bytes < 4096U,
            scenario +
                " transfers only bounded receipt scalars to host");
      }
    }
  }
}

void TestEndpointBlockGeometries() {
  constexpr std::uint32_t kQubits = 12U;
  for (const std::uint32_t block_bits : {0U, kQubits}) {
    CudaBudgetedBlockSparseConfig config;
    config.backend.precision = Precision::kFp64;
    config.backend.block_bits = block_bits;
    config.backend.max_export_amplitudes =
        std::uint64_t{1} << kQubits;
    CudaBudgetedBlockSparseBackend budgeted(config);
    CudaBackend dense(config.backend, false);
    budgeted.Initialize(kQubits);
    dense.Initialize(kQubits);
    const std::vector<Gate> gates{
        H(0U),
        H(kQubits - 1U),
        AsymmetricCnot(0U, kQubits - 1U),
        X(5U, {{kQubits - 1U, false}}),
        HadamardPair(1U, kQubits - 2U),
    };
    for (const Gate& gate : gates) {
      ApplyAndCompare(
          budgeted, dense, gate, 1.0e-12,
          "endpoint b=" + std::to_string(block_bits));
    }
  }
}

class TestRng {
 public:
  explicit TestRng(std::uint64_t seed) : state_(seed) {}
  std::uint64_t Next() {
    state_ ^= state_ >> 12U;
    state_ ^= state_ << 25U;
    state_ ^= state_ >> 27U;
    return state_ * UINT64_C(2685821657736338717);
  }

 private:
  std::uint64_t state_;
};

void TestRandomizedExactDifferential() {
  constexpr std::uint32_t kQubits = 9U;
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 3U;
  CudaBudgetedBlockSparseBackend budgeted(config);
  CudaBackend dense(config.backend, false);
  budgeted.Initialize(kQubits);
  dense.Initialize(kQubits);
  TestRng rng(0x6a09e667f3bcc909ULL);
  for (std::size_t operation = 0U; operation < 48U; ++operation) {
    const std::uint32_t target =
        static_cast<std::uint32_t>(rng.Next() % kQubits);
    const std::uint64_t selector = rng.Next() % 5U;
    Gate gate;
    if (selector == 0U) {
      gate = H(target);
    } else if (selector == 1U) {
      std::uint32_t control =
          static_cast<std::uint32_t>(rng.Next() % (kQubits - 1U));
      if (control >= target) {
        ++control;
      }
      gate = X(target, {{control, (rng.Next() & 1U) != 0U}});
    } else if (selector == 2U) {
      gate = Ry(target, 0.125);
    } else {
      std::uint32_t other =
          static_cast<std::uint32_t>(rng.Next() % (kQubits - 1U));
      if (other >= target) {
        ++other;
      }
      gate = selector == 3U
                 ? Swap(target, other)
                 : AsymmetricCnot(target, other);
    }
    ApplyAndCompare(
        budgeted, dense, gate, 1.0e-12,
        "randomized exact operation " + std::to_string(operation));
  }
}

std::vector<std::complex<double>> DenseComplexFixture(
    std::uint32_t qubits) {
  std::vector<std::complex<double>> state(
      std::size_t{1} << qubits);
  long double norm2 = 0.0L;
  for (std::size_t index = 0U; index < state.size(); ++index) {
    const double real =
        std::sin(static_cast<double>(index + 1U) * 0.173);
    const double imaginary =
        std::cos(static_cast<double>(index + 3U) * 0.117);
    state[index] = {real, imaginary};
    norm2 += static_cast<long double>(std::norm(state[index]));
  }
  const double scale =
      1.0 / std::sqrt(static_cast<double>(norm2));
  for (std::complex<double>& value : state) {
    value *= scale;
  }
  return state;
}

void TestSignedMonomialSingleSupportAllGeometries() {
  constexpr std::uint32_t kQubits = 8U;
  const std::vector<Gate> gates{
      X(0U),
      Y(7U),
      Z(3U),
      S(5U),
      X(6U, {{1U, false}}),
      X(2U, {{7U, true}}),
      AsymmetricCnot(1U, 6U),
      Cz(0U, 7U),
      Swap(2U, 6U),
      CustomSignedMonomial(1U, 7U, {{3U, false}}),
  };
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    const double tolerance =
        precision == Precision::kFp32 ? 1.0e-6 : 0.0;
    for (const std::uint32_t block_bits :
         {0U, 4U, kQubits}) {
      CudaBudgetedBlockSparseConfig config;
      config.backend.precision = precision;
      config.backend.block_bits = block_bits;
      config.backend.max_export_amplitudes =
          std::uint64_t{1} << kQubits;
      CudaBudgetedBlockSparseBackend budgeted(config);
      CudaBackend reference(config.backend, false);
      budgeted.Initialize(kQubits);
      reference.Initialize(kQubits);
      const std::string scenario =
          std::string("single-support signed monomial ") +
          (precision == Precision::kFp32 ? "fp32 b=" : "fp64 b=") +
          std::to_string(block_bits);
      for (const Gate& gate : gates) {
        ApplyAndCompare(
            budgeted, reference, gate, tolerance, scenario);
      }
      const auto& counters = budgeted.pruning_counters();
      Check(
          counters.signed_monomial_fast_path_gates ==
              gates.size() &&
              counters.signed_monomial_single_support_gates ==
                  gates.size(),
          scenario +
              " maps every internal/external/mixed gate directly");
      Check(
          counters.mass_measurements == 0U &&
              counters.device_radix_sorts == 0U &&
              counters.device_compactions == 0U &&
              counters.total_pruning_elapsed_ns == 0.0,
          scenario +
              " bypasses classification, pruning sort, and compaction");
      Check(counters.signed_monomial_id_radix_sorts == 0U,
            scenario + " needs no ID sort for one support amplitude");
      for (const sparseq::GateTrace& trace :
           budgeted.stats().gate_traces) {
        Check(
            trace.support_proof ==
                    sparseq::SupportProofKind::kSignedPermutation &&
                trace.structural_zero_decisions == 0U &&
                trace.structural_false_zero_events == 0U,
            scenario +
                " publishes an exact signed-permutation certificate");
      }
    }
  }
}

void TestSignedMonomialDenseBlockMappings() {
  constexpr std::uint32_t kQubits = 7U;
  const std::vector<std::complex<double>> initial =
      DenseComplexFixture(kQubits);
  const std::vector<Gate> gates{
      X(0U),
      Y(6U),
      Z(2U),
      S(5U),
      X(6U, {{5U, false}}),
      AsymmetricCnot(0U, 1U),
      Cz(0U, 6U, {{4U, false}}),
      Swap(5U, 6U),
      CustomSignedMonomial(4U, 6U),
      Swap(1U, 6U),
      CustomSignedMonomial(2U, 5U, {{0U, false}}),
  };
  for (const Precision precision :
       {Precision::kFp32, Precision::kFp64}) {
    const double tolerance =
        precision == Precision::kFp32 ? 2.0e-5 : 1.0e-12;
    for (const std::uint32_t block_bits :
         {0U, 3U, kQubits}) {
      CudaBudgetedBlockSparseConfig config;
      config.backend.precision = precision;
      config.backend.block_bits = block_bits;
      config.backend.max_export_amplitudes =
          std::uint64_t{1} << kQubits;
      CudaBudgetedBlockSparseBackend budgeted(config);
      CudaBackend reference(config.backend, false);
      budgeted.Initialize(kQubits);
      reference.Initialize(kQubits);
      budgeted.ImportState(initial);
      reference.ImportState(initial);
      const std::string scenario =
          std::string("dense signed monomial ") +
          (precision == Precision::kFp32 ? "fp32 b=" : "fp64 b=") +
          std::to_string(block_bits);
      for (const Gate& gate : gates) {
        ApplyAndCompare(
            budgeted, reference, gate, tolerance, scenario);
      }
      const auto& counters = budgeted.pruning_counters();
      Check(counters.signed_monomial_fast_path_gates != 0U,
            scenario + " exercises the block-mapping fast path");
      Check(
          counters.mass_measurements == 0U &&
              counters.support_only_scans ==
                  gates.size() -
                      counters.signed_monomial_fast_path_gates,
          scenario +
              "uses support-only scans for exact generic fallbacks");
      Check(
          counters.pruning_bypassed_gates ==
              counters.signed_monomial_fast_path_gates,
          scenario + " accounts for every pruning bypass");
      if (block_bits == 0U) {
        Check(counters.signed_monomial_id_radix_sorts != 0U,
              scenario +
                  " deterministically sorts permuted multi-block IDs");
      }
      if (block_bits == kQubits) {
        Check(counters.signed_monomial_id_radix_sorts == 0U,
              scenario +
                  " keeps all-internal logical IDs stationary");
      }
      Check(
          RelativeL2(budgeted.ExportState(),
                     reference.ExportState()) <= tolerance,
          scenario + " final state remains differential-correct");
    }
  }
}

void TestSignedMonomialProjectionIntervalAccounting() {
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF99;
  config.approximation_interval = 3U;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend budgeted(config);
  DenseBackend exact(config.backend);
  const std::vector<std::complex<double>> initial =
      TwoBlockFixture(kQubits, kBlockBits, 0.005);
  budgeted.Initialize(kQubits);
  exact.Initialize(kQubits);
  budgeted.ImportState(initial);
  exact.ImportState(initial);

  budgeted.ApplyGate(Z(0U));
  exact.ApplyGate(Z(0U));
  budgeted.ApplyGate(S(1U));
  exact.ApplyGate(S(1U));
  Check(
      budgeted.pruning_counters().mass_measurements == 0U &&
          budgeted.pruning_counters().projection_points == 0U &&
          budgeted.pruning_counters().total_pruning_elapsed_ns == 0.0,
      "signed monomial interval gates skip all pruning work");
  Check(
      budgeted.pruning_counters().pruning_bypassed_gates == 2U &&
          budgeted.pruning_counters().interval_exact_commits == 2U,
      "signed monomial interval telemetry records two exact bypasses");

  budgeted.ApplyGate(Z(0U));
  exact.ApplyGate(Z(0U));
  Check(
      budgeted.pruning_counters().mass_measurements == 1U &&
          budgeted.pruning_counters().projection_points == 1U,
      "projection interval performs retained-mass accounting");
  Check(budgeted.ledger().receipts().size() == 1U,
        "projection interval commits one fidelity receipt");
  const double pruning_time_after_projection =
      budgeted.pruning_counters().total_pruning_elapsed_ns;

  budgeted.ApplyGate(Y(1U));
  exact.ApplyGate(Y(1U));
  Check(
      budgeted.pruning_counters().mass_measurements == 1U &&
          budgeted.pruning_counters().total_pruning_elapsed_ns ==
              pruning_time_after_projection,
      "post-projection interval gate leaves pruning counters/time unchanged");
  Check(
      SquaredFidelity(
          budgeted.ExportState(), exact.ExportState()) >= 0.99,
      "interval bypass preserves the cumulative fidelity contract");
}

#ifdef SPARSEQ_HAS_CUQUANTUM
void TestCuStateVecExactDifferential() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 4U;
  config.backend.max_export_amplitudes = std::uint64_t{1} << 20U;
  CudaBudgetedBlockSparseBackend budgeted(config);
  sparseq::CuStateVecBackend vendor(config.backend);
  budgeted.Initialize(14U);
  vendor.Initialize(14U);
  for (const Gate& gate :
       {H(0U), H(13U), X(7U, {{13U, true}}), Swap(0U, 13U)}) {
    ApplyAndCompare(
        budgeted, vendor, gate, 1.0e-12,
        "exact cuStateVec differential");
  }
}
#endif

std::vector<std::complex<double>> TwoBlockFixture(
    std::uint32_t qubits, std::uint32_t block_bits,
    double removable_mass) {
  std::vector<std::complex<double>> state(
      std::size_t{1} << qubits, {0.0, 0.0});
  const std::size_t block_size = std::size_t{1} << block_bits;
  state[0] = {std::sqrt(1.0 - removable_mass), 0.0};
  state[block_size] = {std::sqrt(removable_mass), 0.0};
  return state;
}

void TestEveryAccuracyTier() {
  struct Tier {
    AccuracyContractId id;
    double target;
  };
  const std::vector<Tier> tiers{
      {AccuracyContractId::kF9999, 0.9999},
      {AccuracyContractId::kF99, 0.99},
      {AccuracyContractId::kF95, 0.95},
      {AccuracyContractId::kF90, 0.90},
  };
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  for (std::size_t tier_index = 0U; tier_index < tiers.size();
       ++tier_index) {
    const Tier tier = tiers[tier_index];
    const double removable_mass = (1.0 - tier.target) * 0.5;
    const std::vector<std::complex<double>> initial =
        TwoBlockFixture(kQubits, kBlockBits, removable_mass);

    CudaBudgetedBlockSparseConfig config;
    config.backend.precision = Precision::kFp64;
    config.backend.block_bits = kBlockBits;
    config.accuracy_contract = tier.id;
    config.minimum_retained_mass_fraction = 0.0;
    config.policy_digest =
        sparseq::MakeCudaBudgetedPolicyDigest(config);
    CudaBudgetedBlockSparseBackend budgeted(config);
    DenseBackend exact(config.backend);
    budgeted.Initialize(kQubits);
    exact.Initialize(kQubits);
    budgeted.ImportState(initial);
    exact.ImportState(initial);
    budgeted.ApplyGate(Z(0U));
    exact.ApplyGate(Z(0U));

    const std::vector<std::complex<double>> approximate_state =
        budgeted.ExportState();
    const double fidelity =
        SquaredFidelity(approximate_state, exact.ExportState());
    Check(fidelity + 1.0e-13 >= tier.target,
          std::string(sparseq::ToString(tier.id)) +
              " achieved squared fidelity=" +
              std::to_string(fidelity));
    Check(budgeted.ledger().receipts().size() == 1U,
          std::string(sparseq::ToString(tier.id)) +
              " emits one immutable receipt");
    if (!budgeted.ledger().receipts().empty()) {
      const sparseq::ApproximationReceipt& receipt =
          budgeted.ledger().receipts().front();
      Check(
          receipt.debit.candidate_pre_norm2_lower > 0.0 &&
              receipt.debit.removed_norm2_upper > 0.0 &&
              receipt.debit.removed_norm2_upper <
                  receipt.debit.candidate_pre_norm2_lower,
          std::string(sparseq::ToString(tier.id)) +
              " receipt retains raw measured mass bounds");
      Check(receipt.policy_digest == config.policy_digest,
            std::string(sparseq::ToString(tier.id)) +
                " receipt binds canonical policy digest");
    }
    Check(
        budgeted.pruning_counters().approximately_deleted_blocks == 1U,
        std::string(sparseq::ToString(tier.id)) +
            " deletes the low-mass block");
    Check(
        budgeted.ledger().cumulative_debit() <=
            budgeted.ledger().contract().trace_distance_budget,
        std::string(sparseq::ToString(tier.id)) +
            " remains inside cumulative debit");
    Check(
        budgeted.stats().structural_false_zero_events == 0U,
        std::string(sparseq::ToString(tier.id)) +
            " records no false zero");
    Check(std::abs(SquaredNorm(approximate_state) - 1.0) <= 1.0e-12,
          std::string(sparseq::ToString(tier.id)) +
              " renormalizes the projected state");
  }
}

void TestExactContractKeepsNonzeroBlocks() {
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kExact;
  config.enable_approximation_selection_witness = true;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(kQubits);
  backend.ImportState(
      TwoBlockFixture(kQubits, kBlockBits, 0.05));
  backend.ApplyGate(Z(0U));
  Check(backend.active_block_count() == 2U,
        "exact contract retains every nonzero block");
  Check(backend.ledger().receipts().empty(),
        "exact contract emits no receipt");
  Check(
      backend.approximation_selection_witness_enabled() &&
          backend.approximation_selection_witnesses_valid() &&
          backend.approximation_selection_witnesses().empty() &&
          backend.approximation_shadow_selection_witnesses().empty() &&
          backend.pruning_counters().selection_witness_captures == 0U,
      "exact contract emits no approximation selection witness");
  Check(
      backend.pruning_counters().approximately_deleted_blocks == 0U,
      "exact contract makes zero deliberate deletions");
}

void TestShadowExactContractAndFinalizeFence() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 2U;
  config.accuracy_contract = AccuracyContractId::kExact;
  config.publication_mode =
      CudaBudgetedPublicationMode::kShadowNoDelete;

  CudaBudgetedBlockSparseBackend uninitialized(config);
  CheckThrows<std::logic_error>(
      [&uninitialized] { uninitialized.Finalize(); },
      "shadow completion fence rejects finalization before initialization");

  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(6U);
  Check(backend.shadow_ledger() != nullptr &&
            backend.shadow_ledger()->contract().id ==
                AccuracyContractId::kExact,
        "exact shadow mode owns a zero-budget decision ledger");
  backend.ApplyGate(X(0U));
  const auto& first_counters = backend.pruning_counters();
  Check(
      first_counters.shadow_no_delete_exact_commits == 1U &&
          first_counters.shadow_projection_attempts == 0U &&
          first_counters.shadow_admissions == 0U &&
          first_counters.shadow_publication_vetoes == 0U &&
          first_counters
                  .shadow_proposed_approximately_deleted_blocks == 0U &&
          first_counters.shadow_restore_passes == 0U &&
          first_counters
                  .shadow_restore_device_kernel_launches == 0U &&
          first_counters.shadow_restore_host_scalar_bytes == 0U &&
          first_counters.shadow_restore_elapsed_ns == 0.0 &&
          first_counters.projection_points == 0U &&
          first_counters.device_radix_sorts == 0U &&
          first_counters.approximately_deleted_blocks == 0U &&
          first_counters.device_renormalizations == 0U,
      "exact shadow A2 publishes exactly without approximation work");
  Check(backend.ledger().receipts().empty() &&
            backend.ledger().cumulative_debit() == 0.0 &&
            backend.shadow_ledger()->receipts().empty() &&
            backend.shadow_ledger()->cumulative_debit() == 0.0,
        "exact shadow A2 carries no actual or counterfactual debit");

  const double elapsed_before = backend.stats().total_elapsed_ns;
  backend.Finalize();
  const sparseq::BackendStats finalized = backend.stats();
  Check(finalized.finalization_actions == 1U &&
            finalized.finalization_elapsed_ns >= 0.0 &&
            finalized.total_elapsed_ns ==
                elapsed_before + finalized.finalization_elapsed_ns,
        "Finalize charges one CUDA completion fence to end-to-end time");
  backend.Finalize();
  Check(backend.stats().finalization_actions ==
            finalized.finalization_actions &&
            backend.stats().finalization_elapsed_ns ==
                finalized.finalization_elapsed_ns &&
            backend.stats().total_elapsed_ns ==
                finalized.total_elapsed_ns,
        "CUDA completion finalization is idempotent without new gates");

  backend.ApplyGate(X(0U));
  backend.Finalize();
  Check(backend.stats().finalization_actions == 2U &&
            backend.pruning_counters()
                    .shadow_no_delete_exact_commits == 2U &&
            backend.ledger().semantic_generation() == 2U &&
            backend.shadow_ledger()->semantic_generation() == 2U,
        "a later monomial tail requires one new completion fence");
}

void TestShadowApproximationDecisionWithoutPublication() {
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  const std::vector<std::complex<double>> initial =
      TwoBlockFixture(kQubits, kBlockBits, 0.005);

  CudaBudgetedBlockSparseConfig commit_config;
  commit_config.backend.precision = Precision::kFp64;
  commit_config.backend.block_bits = kBlockBits;
  commit_config.accuracy_contract = AccuracyContractId::kF99;
  commit_config.enable_approximation_selection_witness = true;
  commit_config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(commit_config);
  CudaBudgetedBlockSparseConfig shadow_config = commit_config;
  shadow_config.publication_mode =
      CudaBudgetedPublicationMode::kShadowNoDelete;
  shadow_config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(shadow_config);

  CudaBudgetedBlockSparseBackend committed(commit_config);
  CudaBudgetedBlockSparseBackend shadow(shadow_config);
  DenseBackend exact(shadow_config.backend);
  committed.Initialize(kQubits);
  shadow.Initialize(kQubits);
  exact.Initialize(kQubits);
  committed.ImportState(initial);
  shadow.ImportState(initial);
  exact.ImportState(initial);
  const Gate gate = Z(0U);
  committed.ApplyGate(gate);
  shadow.ApplyGate(gate);
  exact.ApplyGate(gate);

  const std::vector<std::complex<double>> shadow_state =
      shadow.ExportState();
  const std::vector<std::complex<double>> exact_state =
      exact.ExportState();
  Check(shadow_state == exact_state &&
            RelativeL2(shadow_state, exact_state) == 0.0,
        "shadow mode publishes the exact gate result bit-for-bit");
  Check(shadow.active_block_count() == 2U &&
            committed.active_block_count() == 1U,
        "shadow retains the nonzero block that commit mode deletes");
  Check(shadow.ledger().receipts().empty() &&
            shadow.ledger().cumulative_debit() == 0.0 &&
            shadow.ledger().semantic_generation() == 1U,
        "primary shadow ledger describes the exact published state");
  const sparseq::AccuracyLedger* decision = shadow.shadow_ledger();
  Check(decision != nullptr && decision->receipts().size() == 1U &&
            decision->cumulative_debit() > 0.0 &&
            decision->semantic_generation() == 1U,
        "shadow decision ledger commits the counterfactual debit");

  const auto& counters = shadow.pruning_counters();
  Check(
      counters.shadow_projection_attempts == 1U &&
          counters.shadow_admissions == 1U &&
          counters.shadow_publication_vetoes == 1U &&
          counters.shadow_proposed_approximately_deleted_blocks == 1U &&
          counters.shadow_no_delete_exact_commits == 1U &&
          counters.shadow_restore_passes == 1U &&
          counters.shadow_restore_device_kernel_launches == 2U &&
          counters.shadow_restore_host_scalar_bytes > 0U &&
          counters.shadow_restore_elapsed_ns >= 0.0,
      "shadow telemetry separates proposal, admission, and publication veto");
  Check(
      counters.mass_measurements == 1U &&
          counters.device_radix_sorts == 1U &&
          counters.approximation_commits == 0U &&
          counters.exact_commits == 1U &&
          counters.approximately_deleted_blocks == 0U &&
          counters.device_renormalizations == 0U &&
          shadow.stats().representation_conversions == 0U,
      "shadow executes decision work but no lossy publication work");

  Check(committed.ledger().receipts().size() == 1U &&
            committed.pruning_counters()
                    .approximately_deleted_blocks == 1U &&
            committed.pruning_counters().device_renormalizations == 1U,
        "paired commit mode publishes the selected approximation");
  const auto& committed_witnesses =
      committed.approximation_selection_witnesses();
  const auto& shadow_witnesses =
      shadow.approximation_shadow_selection_witnesses();
  Check(
      committed.approximation_selection_witnesses_valid() &&
          shadow.approximation_selection_witnesses_valid() &&
          committed_witnesses.size() == 1U &&
          committed.approximation_shadow_selection_witnesses().empty() &&
          shadow.approximation_selection_witnesses().empty() &&
          shadow_witnesses.size() == 1U,
      "commit and shadow route one witness to their respective receipt "
      "authority");
  if (!committed_witnesses.empty() &&
      !shadow_witnesses.empty()) {
    const sparseq::ApproximationSelectionWitness& actual =
        committed_witnesses.front();
    const sparseq::ApproximationSelectionWitness& counterfactual =
        shadow_witnesses.front();
    Check(
        actual.approximately_deleted_logical_block_count == 1U &&
            counterfactual
                    .approximately_deleted_logical_block_count == 1U &&
            actual.selection_digest ==
                counterfactual.selection_digest,
        "paired commit and shadow runs witness the same first selected "
        "logical block IDs");
    Check(
        actual.policy_digest != counterfactual.policy_digest &&
            actual.receipt_selection_binding_digest !=
                counterfactual.receipt_selection_binding_digest,
        "receipt-selection binding includes publication-specific policy "
        "identity");
  }
  Check(
      committed.pruning_counters().selection_witness_captures == 1U &&
          shadow.pruning_counters().selection_witness_captures == 1U &&
          committed.pruning_counters()
                  .selection_witness_device_to_host_bytes > 0U &&
          shadow.pruning_counters()
                  .selection_witness_device_to_host_bytes > 0U &&
          committed.pruning_counters()
                  .selection_witness_elapsed_ns >= 0.0 &&
          shadow.pruning_counters()
                  .selection_witness_elapsed_ns >= 0.0,
      "correctness-only selection capture accounts its D2H and hashing "
      "overhead");
  if (decision != nullptr && !decision->receipts().empty() &&
      !committed.ledger().receipts().empty()) {
    const sparseq::ProjectionDebit& actual =
        committed.ledger().receipts().front().debit;
    const sparseq::ProjectionDebit& counterfactual =
        decision->receipts().front().debit;
    Check(
        actual.candidate_pre_norm2_lower ==
                counterfactual.candidate_pre_norm2_lower &&
            actual.removed_norm2_upper ==
                counterfactual.removed_norm2_upper &&
            actual.trace_distance_debit_upper ==
                counterfactual.trace_distance_debit_upper,
        "paired commit and shadow runs make the same first mass selection");
  }
}

void TestSupportOnlyAblationAndDirectPublication() {
  constexpr std::uint32_t kQubits = 3U;
  CudaBudgetedBlockSparseConfig fast_config;
  fast_config.backend.precision = Precision::kFp64;
  fast_config.backend.block_bits = 1U;
  fast_config.enable_signed_monomial_fast_path = false;
  fast_config.enable_support_only_fast_path = true;
  CudaBudgetedBlockSparseConfig legacy_config = fast_config;
  legacy_config.enable_support_only_fast_path = false;

  CudaBudgetedBlockSparseBackend fast(fast_config);
  CudaBudgetedBlockSparseBackend legacy(legacy_config);
  fast.Initialize(kQubits);
  legacy.Initialize(kQubits);
  for (std::size_t gate = 0U; gate < 2U; ++gate) {
    fast.ApplyGate(H(2U));
    legacy.ApplyGate(H(2U));
  }
  Check(RelativeL2(fast.ExportState(), legacy.ExportState()) <= 1.0e-12,
        "support-only and legacy mass classification publish equal states");
  Check(
      fast.pruning_counters().support_only_scans == 2U &&
          fast.pruning_counters().mass_measurements == 0U &&
          fast.pruning_counters().device_radix_sorts == 0U,
      "support-only exact gates avoid every mass measurement and radix sort");
  Check(
      legacy.pruning_counters().support_only_scans == 0U &&
          legacy.pruning_counters().mass_measurements == 2U &&
          legacy.pruning_counters().device_radix_sorts == 0U,
      "disabled support-only optimization recovers the legacy mass scan");
  Check(
      fast.active_block_count() == 1U &&
          fast.pruning_counters().exact_zero_blocks_deleted == 1U &&
          fast.pruning_counters().structural_zero_witnessed_decisions == 1U &&
          fast.pruning_counters()
                  .structural_zero_witness_payload_bytes_read == 32U,
      "support-only cancellation compacts one independently witnessed zero");

  CudaBudgetedBlockSparseBackend direct(fast_config);
  direct.Initialize(kQubits);
  direct.ApplyGate(H(0U));
  Check(
      direct.active_block_count() == 1U &&
          direct.pruning_counters().device_compactions == 0U &&
          direct.pruning_counters().structural_zero_witnessed_decisions ==
              0U &&
          direct.pruning_counters()
                  .structural_zero_witness_payload_bytes_read == 0U &&
          direct.stats().gate_traces.back().structural_zero_decisions == 0U,
      "all-active support scan publishes directly without inventing a "
      "witnessed decision");

  CudaBudgetedBlockSparseConfig retained_all = fast_config;
  retained_all.accuracy_contract = AccuracyContractId::kF99;
  retained_all.minimum_retained_mass_fraction = 1.0;
  retained_all.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(retained_all);
  CudaBudgetedBlockSparseBackend no_budget(retained_all);
  no_budget.Initialize(kQubits);
  no_budget.ApplyGate(H(0U));
  Check(
      no_budget.pruning_counters().projection_points == 1U &&
          no_budget.pruning_counters().support_only_scans == 1U &&
          no_budget.pruning_counters().mass_measurements == 0U &&
          no_budget.pruning_counters().device_radix_sorts == 0U &&
          no_budget.pruning_counters().no_prune_exact_commits == 1U &&
          no_budget.ledger().receipts().empty(),
      "unit retained-mass floor proves projection unavailable before mass "
      "measurement");
}

void TestSupportOnlySignedZeroSubnormalAndNonfinite() {
  constexpr std::uint32_t kQubits = 4U;
  constexpr std::uint32_t kBlockBits = 2U;
  constexpr std::size_t kBlockSize = std::size_t{1} << kBlockBits;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  state[0] = {-0.0, +0.0};
  state[1] = {1.0, 0.0};
  state[kBlockSize] = {
      std::numeric_limits<double>::denorm_min(), -0.0};
  state[2U * kBlockSize] = {
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity()};
  state[3U * kBlockSize] = {-0.0, +0.0};

  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.enable_signed_monomial_fast_path = false;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(kQubits);
  backend.ImportState(state);
  backend.ApplyGate(Z(0U));

  const sparseq::GateTrace& trace =
      backend.stats().gate_traces.back();
  Check(
      backend.active_block_count() == 3U &&
          trace.nonzero_amplitudes >= 3U &&
          backend.Amplitude(0U) ==
              std::complex<double>{0.0, 0.0},
      "support-only scan treats signed zeros as zero and subnormal/nonfinite "
      "amplitudes as active");
  Check(
      backend.pruning_counters().support_only_scans == 1U &&
          backend.pruning_counters().mass_measurements == 0U &&
          backend.pruning_counters().device_radix_sorts == 0U,
      "exact nonfinite state requires no mass arithmetic");
  Check(
      backend.Amplitude(3U * kBlockSize) ==
          std::complex<double>{0.0, 0.0},
      "all-signed-zero logical block remains unallocated");
  Check(
      backend.Amplitude(kBlockSize).real() != 0.0,
      "finite subnormal remains in exact support");
  const std::complex<double> nonfinite =
      backend.Amplitude(2U * kBlockSize);
  Check(!std::isfinite(nonfinite.real()) ||
            !std::isfinite(nonfinite.imag()),
        "nonfinite payload remains active and observable");
}

void TestSupportOnlyStructuralZeroWitnessVeto() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 1U;
  config.enable_signed_monomial_fast_path = false;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(3U);
  backend.ApplyGate(H(2U));
  CudaBudgetedBlockSparseBackend::
      SetStructuralZeroMisclassificationForTesting(true);
  backend.ApplyGate(H(2U));
  CudaBudgetedBlockSparseBackend::
      SetStructuralZeroMisclassificationForTesting(false);

  const sparseq::GateTrace& trace =
      backend.stats().gate_traces.back();
  Check(
      trace.structural_zero_authority ==
              sparseq::StructuralZeroAuthority::
                  kExactCandidatePayloadWitness &&
          trace.structural_zero_decisions == 2U &&
          trace.structural_false_zero_events == 1U,
      "independent support-only witness records one cancellation zero and "
      "one injected false-zero proposal");
  Check(
      backend.stats().structural_zero_decisions == 2U &&
          backend.stats().structural_false_zero_events == 1U &&
          backend.pruning_counters().structural_zero_witnessed_decisions ==
              2U &&
          backend.pruning_counters().structural_false_zero_vetoes == 1U,
      "trace, aggregate stats, and pruning witness counters agree");
  Check(
      backend.pruning_counters()
              .structural_zero_witness_payload_bytes_read == 64U,
      "witness telemetry accounts for both full FP64 candidate-block "
      "rescans");
  Check(
      backend.active_block_count() == 1U &&
          std::abs(backend.Amplitude(0U) -
                   std::complex<double>{1.0, 0.0}) <= 1.0e-12,
      "witness veto preserves H squared while the true zero compacts");
  Check(
      backend.pruning_counters().mass_measurements == 0U &&
          backend.pruning_counters().device_radix_sorts == 0U,
      "fault-injected support-only path still executes no mass or sort work");

  CudaBudgetedBlockSparseConfig projected = config;
  projected.accuracy_contract = AccuracyContractId::kF99;
  projected.approximation_interval = 2U;
  projected.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(projected);
  CudaBudgetedBlockSparseBackend mass_path(projected);
  mass_path.Initialize(3U);
  mass_path.ApplyGate(H(2U));
  CudaBudgetedBlockSparseBackend::
      SetStructuralZeroMisclassificationForTesting(true);
  mass_path.ApplyGate(H(2U));
  CudaBudgetedBlockSparseBackend::
      SetStructuralZeroMisclassificationForTesting(false);
  Check(
      mass_path.pruning_counters().support_only_scans == 1U &&
          mass_path.pruning_counters().mass_measurements == 1U &&
          mass_path.pruning_counters()
                  .structural_zero_witnessed_decisions == 2U &&
          mass_path.pruning_counters().structural_false_zero_vetoes == 1U &&
          mass_path.stats().structural_false_zero_events == 1U,
      "projection-point mass classifier uses the same independent witness");
  Check(
      mass_path.active_block_count() == 1U &&
          std::abs(mass_path.Amplitude(0U) -
                   std::complex<double>{1.0, 0.0}) <= 1.0e-12,
      "mass-path witness veto preserves state while cancellation zero "
      "compacts");
}

void TestCumulativeFidelityContract() {
  struct Tier {
    AccuracyContractId id;
    double target;
  };
  const std::vector<Tier> tiers{
      {AccuracyContractId::kF9999, 0.9999},
      {AccuracyContractId::kF99, 0.99},
      {AccuracyContractId::kF95, 0.95},
      {AccuracyContractId::kF90, 0.90},
  };
  for (std::size_t tier_index = 0U; tier_index < tiers.size();
       ++tier_index) {
    const Tier tier = tiers[tier_index];
    const double trace_budget = std::sqrt(1.0 - tier.target);
    const double per_gate_mass =
        (trace_budget / 4.0) * (trace_budget / 4.0);

    CudaBudgetedBlockSparseConfig config;
    config.backend.precision = Precision::kFp64;
    config.backend.block_bits = 2U;
    config.accuracy_contract = tier.id;
    config.policy_digest =
        sparseq::MakeCudaBudgetedPolicyDigest(config);
    CudaBudgetedBlockSparseBackend budgeted(config);
    DenseBackend exact(config.backend);
    budgeted.Initialize(8U);
    exact.Initialize(8U);
    for (const std::uint32_t target : {2U, 3U, 4U}) {
      const Gate gate = Ry(target, per_gate_mass);
      budgeted.ApplyGate(gate);
      exact.ApplyGate(gate);
    }
    const std::vector<std::complex<double>> approximate_state =
        budgeted.ExportState();
    const double fidelity =
        SquaredFidelity(approximate_state, exact.ExportState());
    Check(fidelity + 1.0e-12 >= tier.target,
          std::string(sparseq::ToString(tier.id)) +
              " cumulative fidelity remains in contract");
    Check(budgeted.ledger().receipts().size() == 3U,
          std::string(sparseq::ToString(tier.id)) +
              " accumulates three projection receipts");
    Check(
        budgeted.ledger().cumulative_debit() <= trace_budget,
        std::string(sparseq::ToString(tier.id)) +
            " cumulative trace debit remains bounded");
    Check(std::abs(SquaredNorm(approximate_state) - 1.0) <= 1.0e-12,
          std::string(sparseq::ToString(tier.id)) +
              " cumulative projections remain normalized");
  }
}

void TestPostPruneMixedGateAndTelemetry() {
  constexpr std::uint32_t kQubits = 8U;
  constexpr std::uint32_t kBlockBits = 2U;
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF99;
  config.approximation_interval = 3U;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend budgeted(config);
  DenseBackend exact(config.backend);
  const std::vector<std::complex<double>> initial =
      TwoBlockFixture(kQubits, kBlockBits, 0.005);
  budgeted.Initialize(kQubits);
  exact.Initialize(kQubits);
  budgeted.ImportState(initial);
  exact.ImportState(initial);
  for (std::size_t gate = 0U; gate < 3U; ++gate) {
    budgeted.ApplyGate(Z(0U));
    exact.ApplyGate(Z(0U));
  }
  Check(budgeted.ledger().receipts().size() == 1U,
        "third gate establishes a post-prune fixture");
  const std::vector<std::complex<double>> pruned =
      budgeted.ExportState();
  Check(
      budgeted.stats().gate_traces.back().nonzero_amplitudes ==
          CountNonzero(pruned),
      "post-prune trace reports surviving amplitudes");

  exact.ImportState(pruned);
  const std::vector<Gate> post_prune_gates{
      HadamardPair(0U, 7U),
      X(3U, {{7U, false}}),
  };
  for (const Gate& gate : post_prune_gates) {
    ApplyAndCompare(
        budgeted, exact, gate, 1.0e-12,
        "post-prune mixed/negative-control differential");
  }
}

void TestDeterministicEqualMassTie() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 1U;
  constexpr std::size_t kBlockSize = std::size_t{1} << kBlockBits;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  state[0] = {std::sqrt(0.988), 0.0};
  state[kBlockSize] = {std::sqrt(0.006), 0.0};
  state[2U * kBlockSize] = {std::sqrt(0.006), 0.0};

  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF99;
  config.enable_approximation_selection_witness = true;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend first(config);
  CudaBudgetedBlockSparseBackend second(config);
  first.Initialize(kQubits);
  second.Initialize(kQubits);
  first.ImportState(state);
  second.ImportState(state);
  first.ApplyGate(Z(0U));
  second.ApplyGate(Z(0U));
  const std::vector<std::complex<double>> first_state =
      first.ExportState();
  const std::vector<std::complex<double>> second_state =
      second.ExportState();
  Check(first_state == second_state,
        "equal-mass device selection is reproducible");
  Check(first_state[kBlockSize] == std::complex<double>{0.0, 0.0},
        "stable tie deletes the lower logical block ID first");
  Check(first_state[2U * kBlockSize] !=
            std::complex<double>{0.0, 0.0},
        "stable tie retains the higher logical block ID at the cap");
  Check(
      first.approximation_selection_witnesses_valid() &&
          second.approximation_selection_witnesses_valid() &&
          first.approximation_selection_witnesses().size() == 1U &&
          second.approximation_selection_witnesses().size() == 1U &&
          first.approximation_selection_witnesses()
                  .front()
                  .selection_digest ==
              second.approximation_selection_witnesses()
                  .front()
                  .selection_digest,
      "equal-mass selection witness is deterministic across replays");

  std::vector<std::complex<double>> shifted_state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  shifted_state[0] = {std::sqrt(0.988), 0.0};
  shifted_state[2U * kBlockSize] = {std::sqrt(0.006), 0.0};
  shifted_state[3U * kBlockSize] = {std::sqrt(0.006), 0.0};
  CudaBudgetedBlockSparseBackend shifted(config);
  shifted.Initialize(kQubits);
  shifted.ImportState(shifted_state);
  shifted.ApplyGate(Z(0U));
  Check(
      shifted.approximation_selection_witnesses_valid() &&
          shifted.approximation_selection_witnesses().size() == 1U &&
          shifted.approximation_selection_witnesses()
                  .front()
                  .approximately_deleted_logical_block_count == 1U &&
          shifted.approximation_selection_witnesses()
                  .front()
                  .selection_digest !=
              first.approximation_selection_witnesses()
                  .front()
                  .selection_digest &&
          shifted.approximation_selection_witnesses()
                  .front()
                  .receipt_selection_binding_digest !=
              first.approximation_selection_witnesses()
                  .front()
                  .receipt_selection_binding_digest,
      "equal deletion counts with different logical block IDs produce "
      "different selection and binding digests");
}

void TestIntervalAndRetainedMassCap() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 1U;
  constexpr std::size_t kBlockSize = std::size_t{1} << kBlockBits;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  state[0] = {std::sqrt(0.988), 0.0};
  state[kBlockSize] = {std::sqrt(0.006), 0.0};
  state[2U * kBlockSize] = {std::sqrt(0.006), 0.0};

  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF90;
  config.approximation_interval = 2U;
  config.minimum_retained_mass_fraction = 0.99;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(kQubits);
  backend.ImportState(state);
  backend.ApplyGate(Z(0U));
  Check(backend.active_block_count() == 3U,
        "interval gate remains exact");
  Check(backend.ledger().receipts().empty(),
        "interval gate emits no receipt");
  backend.ApplyGate(Z(0U));
  Check(backend.active_block_count() == 2U,
        "projection point deletes one bounded block");
  Check(backend.ledger().receipts().size() == 1U,
        "projection point emits one receipt");
  Check(
      backend.pruning_counters().interval_exact_commits == 1U,
      "interval telemetry records the exact gate");
  Check(
      backend.pruning_counters().approximately_deleted_blocks == 1U,
      "minimum-retained-mass cap prevents deleting both blocks");
}

void TestMassEpochRoiController() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 1U;
  const std::vector<std::complex<double>> initial =
      TwoBlockFixture(kQubits, kBlockBits, 0.005);
  const std::vector<Gate> gates{
      Ry(0U, 0.125), Ry(0U, 0.25)};
  sparseq::Circuit circuit;
  circuit.num_qubits = kQubits;
  circuit.gates = gates;
  const auto opportunities =
      sparseq::PlanMassEpochProjectionOpportunities(
          circuit, kBlockBits);
  Check(opportunities.size() == 1U &&
            opportunities.front().gate_index == 0U &&
            opportunities.front()
                    .future_payload_gates_lower_bound == 1U,
        "mass-epoch fixture has one bound leading opportunity");

  const auto make_config =
      [&](std::uint64_t minimum_avoided_uses) {
        CudaBudgetedBlockSparseConfig config;
        config.backend.precision = Precision::kFp64;
        config.backend.block_bits = kBlockBits;
        config.accuracy_contract = AccuracyContractId::kF90;
        config.minimum_retained_mass_fraction = 0.0;
        config.projection_mode =
            CudaBudgetedProjectionMode::kMassEpochScoped;
        config.projection_opportunities = opportunities;
        config.minimum_avoided_block_gate_uses =
            minimum_avoided_uses;
        config.policy_digest =
            sparseq::MakeCudaBudgetedPolicyDigest(config);
        return config;
      };

  CudaBudgetedBlockSparseBackend admitted(make_config(0U));
  CudaBudgetedBlockSparseBackend vetoed(make_config(1U));
  DenseBackend exact(make_config(0U).backend);
  admitted.Initialize(kQubits);
  vetoed.Initialize(kQubits);
  exact.Initialize(kQubits);
  admitted.ImportState(initial);
  vetoed.ImportState(initial);
  exact.ImportState(initial);
  for (const Gate& gate : gates) {
    admitted.ApplyGate(gate);
    vetoed.ApplyGate(gate);
    exact.ApplyGate(gate);
  }

  Check(admitted.ledger().receipts().size() == 1U &&
            admitted.pruning_counters().roi_evaluations == 1U &&
            admitted.pruning_counters().roi_admissions == 1U &&
            admitted.pruning_counters().roi_vetoes == 0U,
        "profitable epoch projection commits exactly one receipt");
  Check(vetoed.ledger().receipts().empty() &&
            vetoed.pruning_counters().roi_evaluations == 1U &&
            vetoed.pruning_counters().roi_admissions == 0U &&
            vetoed.pruning_counters().roi_vetoes == 1U &&
            vetoed.pruning_counters()
                    .roi_proposed_approximately_deleted_blocks == 1U,
        "ROI can veto an actual mass proposal without a debit");
  Check(RelativeL2(vetoed.ExportState(), exact.ExportState()) <=
            1.0e-12,
        "ROI veto republishes the exact state");
  Check(
      SquaredFidelity(admitted.ExportState(), exact.ExportState()) +
              1.0e-13 >=
          admitted.ledger().contract().target_fidelity_squared,
      "admitted epoch projection satisfies its fidelity contract");
  Check(
      admitted.pruning_counters().mass_epoch_opportunities == 1U &&
          admitted.pruning_counters().mass_measurements == 1U,
      "one stable epoch performs one mass measurement");
  Check(
      admitted.pruning_counters()
              .projection_workspace_retirements >= 1U &&
          admitted.pruning_counters()
                  .projection_workspace_peak_bytes > 0U &&
          admitted.pruning_counters()
                  .logical_publication_spare_bytes_retired > 0U,
      "scoped mode retires projection workspace and oversized spares");

  CudaBudgetedBlockSparseConfig shadow_config = make_config(0U);
  shadow_config.publication_mode =
      CudaBudgetedPublicationMode::kShadowNoDelete;
  shadow_config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(shadow_config);
  CudaBudgetedBlockSparseBackend shadow(shadow_config);
  DenseBackend shadow_exact(shadow_config.backend);
  shadow.Initialize(kQubits);
  shadow_exact.Initialize(kQubits);
  shadow.ImportState(initial);
  shadow_exact.ImportState(initial);
  for (const Gate& gate : gates) {
    shadow.ApplyGate(gate);
    shadow_exact.ApplyGate(gate);
  }
  Check(
      RelativeL2(shadow.ExportState(), shadow_exact.ExportState()) <=
              1.0e-12 &&
          shadow.ledger().receipts().empty() &&
          shadow.ledger().cumulative_debit() == 0.0 &&
          shadow.pruning_counters()
                  .approximately_deleted_blocks == 0U &&
          shadow.pruning_counters().device_renormalizations == 0U,
      "shadow mass-epoch controller leaves the published trajectory exact");
  Check(
      shadow.shadow_ledger() != nullptr &&
          shadow.shadow_ledger()->receipts().size() == 1U &&
          shadow.shadow_ledger()->cumulative_debit() > 0.0 &&
          shadow.pruning_counters().roi_evaluations == 1U &&
          shadow.pruning_counters().roi_admissions == 1U &&
          shadow.pruning_counters().shadow_projection_attempts == 1U &&
          shadow.pruning_counters().shadow_admissions == 1U &&
          shadow.pruning_counters().shadow_publication_vetoes == 1U &&
          shadow.pruning_counters().shadow_restore_passes == 1U &&
          shadow.pruning_counters()
                  .shadow_restore_device_kernel_launches == 2U &&
          shadow.pruning_counters()
                  .shadow_restore_host_scalar_bytes > 0U &&
          shadow.pruning_counters().shadow_restore_elapsed_ns >= 0.0 &&
          shadow.pruning_counters()
                  .shadow_proposed_approximately_deleted_blocks == 1U &&
          shadow.pruning_counters()
                  .shadow_no_delete_exact_commits ==
              static_cast<std::uint64_t>(gates.size()),
      "shadow mass-epoch mode executes ROI and ledger admission before its "
      "publication veto");

  sparseq::Circuit zero_horizon_circuit;
  zero_horizon_circuit.num_qubits = kQubits;
  zero_horizon_circuit.gates = {X(0U)};
  const auto zero_horizon_opportunities =
      sparseq::PlanMassEpochProjectionOpportunities(
          zero_horizon_circuit, kBlockBits);
  Check(
      zero_horizon_opportunities.size() == 1U &&
          zero_horizon_opportunities.front()
                  .future_payload_gates_lower_bound == 0U,
      "single-gate mass epoch has a zero payload horizon");
  CudaBudgetedBlockSparseConfig zero_horizon_config =
      make_config(0U);
  zero_horizon_config.projection_opportunities =
      zero_horizon_opportunities;
  zero_horizon_config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(
          zero_horizon_config);
  CudaBudgetedBlockSparseBackend zero_horizon(
      zero_horizon_config);
  DenseBackend zero_horizon_exact(
      zero_horizon_config.backend);
  zero_horizon.Initialize(kQubits);
  zero_horizon_exact.Initialize(kQubits);
  zero_horizon.ImportState(initial);
  zero_horizon_exact.ImportState(initial);
  zero_horizon.ApplyGate(zero_horizon_circuit.gates.front());
  zero_horizon_exact.ApplyGate(
      zero_horizon_circuit.gates.front());
  Check(
      zero_horizon.pruning_counters()
                  .mass_epoch_opportunities == 1U &&
          zero_horizon.pruning_counters()
                  .roi_preflight_vetoes == 1U &&
          zero_horizon.pruning_counters()
                  .mass_measurements == 0U &&
          zero_horizon.pruning_counters()
                  .signed_monomial_fast_path_gates == 1U &&
          zero_horizon.ledger().receipts().empty() &&
          RelativeL2(zero_horizon.ExportState(),
                     zero_horizon_exact.ExportState()) <=
              1.0e-12,
      "static ROI upper-bound veto preserves the exact monomial path");

  CudaBudgetedBlockSparseConfig ood_config = make_config(0U);
  CudaBudgetedBlockSparseBackend ood(ood_config);
  DenseBackend ood_exact(ood_config.backend);
  ood.Initialize(kQubits);
  ood_exact.Initialize(kQubits);
  ood.ImportState(initial);
  ood_exact.ImportState(initial);
  ood.ApplyGate(H(0U));
  ood_exact.ApplyGate(H(0U));
  ood.ApplyGate(gates[1]);
  ood_exact.ApplyGate(gates[1]);
  Check(
      ood.ledger().receipts().empty() &&
          ood.pruning_counters()
                  .mass_epoch_schedule_ood_fallbacks == 1U &&
          RelativeL2(ood.ExportState(), ood_exact.ExportState()) <=
              1.0e-12,
      "gate-digest OOD disables deliberate projection and stays exact");
}

void TestNonfiniteFailsClosed() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 2U;
  constexpr std::size_t kBlockSize = std::size_t{1} << kBlockBits;
  std::vector<std::complex<double>> state(
      std::size_t{1} << kQubits, {0.0, 0.0});
  state[0] = {0.9, 0.0};
  state[kBlockSize] = {
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity()};
  state[2U * kBlockSize] = {0.01, 0.0};

  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF90;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(kQubits);
  backend.ImportState(state);
  backend.ApplyGate(Z(0U));
  Check(backend.ledger().receipts().empty(),
        "nonfinite state emits no approximation receipt");
  Check(
      backend.pruning_counters().approximately_deleted_blocks == 0U,
      "nonfinite state makes no deliberate deletion");
  Check(
      backend.pruning_counters().nonfinite_fallbacks == 1U,
      "nonfinite state records a fail-closed fallback");
  Check(
      backend.stats().structural_false_zero_events == 0U,
      "nonfinite state is never misclassified as exact zero");
}

void TestSubnormalAndOverflowMassBounds() {
  constexpr std::uint32_t kQubits = 6U;
  constexpr std::uint32_t kBlockBits = 2U;
  constexpr std::size_t kBlockSize = std::size_t{1} << kBlockBits;
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = kBlockBits;
  config.accuracy_contract = AccuracyContractId::kF90;
  config.policy_digest =
      sparseq::MakeCudaBudgetedPolicyDigest(config);

  {
    std::vector<std::complex<double>> state(
        std::size_t{1} << kQubits, {0.0, 0.0});
    state[0] = {1.0, 0.0};
    state[kBlockSize] = {
        std::numeric_limits<double>::denorm_min(), 0.0};
    CudaBudgetedBlockSparseBackend backend(config);
    backend.Initialize(kQubits);
    backend.ImportState(state);
    backend.ApplyGate(Z(0U));
    Check(backend.stats().structural_false_zero_events == 0U,
          "subnormal payload is never classified as exact zero");
    Check(!backend.ledger().receipts().empty(),
          "directed upper mass can conservatively receipt a subnormal");
  }

  {
    std::vector<std::complex<double>> state(
        std::size_t{1} << kQubits, {0.0, 0.0});
    state[0] = {
        std::numeric_limits<double>::max() / 4.0, 0.0};
    state[kBlockSize] = {0.01, 0.0};
    CudaBudgetedBlockSparseBackend backend(config);
    backend.Initialize(kQubits);
    backend.ImportState(state);
    backend.ApplyGate(Z(0U));
    Check(backend.ledger().receipts().empty(),
          "overflowing mass emits no approximation receipt");
    Check(
        backend.pruning_counters().arithmetic_fallbacks == 1U,
        "overflowing mass records arithmetic fail-closed fallback");
    Check(
        backend.pruning_counters().approximately_deleted_blocks == 0U,
        "overflowing mass makes no deliberate deletion");
  }
}

void TestZeroStateAndObservation() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 2U;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(5U);
  std::vector<std::complex<double>> zero_state(
      std::size_t{1} << 5U, {0.0, 0.0});
  backend.ImportState(zero_state);
  backend.ApplyGate(X(4U));
  Check(backend.active_block_count() == 0U,
        "zero state remains allocation-free after a gate");
  Check(backend.Amplitude(0U) == std::complex<double>{0.0, 0.0},
        "point observation of absent block returns exact zero");
  Check(backend.ExportState() == zero_state,
        "zero-state export is exact");
}

void TestPrepublicationValidationPreservesState() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 2U;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(5U);
  backend.ApplyGate(X(4U));
  const std::vector<std::complex<double>> before =
      backend.ExportState();

  std::vector<std::complex<double>> wrong_size(7U, {0.0, 0.0});
  CheckThrows<std::invalid_argument>(
      [&backend, &wrong_size] { backend.ImportState(wrong_size); },
      "wrong-sized import fails before publication");
  Check(backend.ExportState() == before,
        "failed import preserves the published state");

  CheckThrows<std::invalid_argument>(
      [&backend] { backend.Initialize(63U); },
      "unsupported qubit count fails before publication");
  Check(backend.num_qubits() == 5U &&
            backend.ExportState() == before,
        "failed reinitialize preserves geometry and state");

  CheckThrows<std::out_of_range>(
      [&backend] { backend.ApplyGate(X(5U)); },
      "invalid gate fails before publication");
  Check(backend.ExportState() == before,
        "invalid gate preserves the published state");
}

void TestAllocationFailureRollback() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 2U;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(8U);
  backend.ApplyGate(X(0U));
  const std::vector<std::complex<double>> before =
      backend.ExportState();
  const std::uint64_t generation_before =
      backend.ledger().semantic_generation();
  const std::uint64_t gates_before =
      backend.stats().gates_applied;
  const std::uint64_t scalar_bytes_before =
      backend.pruning_counters().host_scalar_bytes;

  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(0);
  CheckThrows<std::bad_alloc>(
      [&backend] { backend.ApplyGate(H(7U)); },
      "injected device allocation failure propagates");
  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(-1);
  Check(backend.ExportState() == before,
        "allocation failure preserves device state");
  Check(
      backend.ledger().semantic_generation() == generation_before &&
          backend.stats().gates_applied == gates_before,
      "allocation failure preserves ledger and gate publication");
  Check(
      backend.pruning_counters().host_scalar_bytes ==
          scalar_bytes_before,
      "allocation failure rolls back pruning telemetry");
  backend.ApplyGate(H(7U));
  Check(backend.stats().gates_applied == gates_before + 1U,
        "backend remains usable after allocation failure");

  CudaBudgetedBlockSparseBackend monomial(config);
  monomial.Initialize(8U);
  const std::vector<std::complex<double>> monomial_before =
      monomial.ExportState();
  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(0);
  CheckThrows<std::bad_alloc>(
      [&monomial] { monomial.ApplyGate(X(7U)); },
      "signed-monomial output allocation failure propagates");
  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(-1);
  Check(
      monomial.ExportState() == monomial_before &&
          monomial.ledger().semantic_generation() == 0U &&
          monomial.stats().gates_applied == 0U &&
          monomial.pruning_counters()
                  .signed_monomial_fast_path_gates == 0U,
      "signed-monomial allocation failure rolls back state, ledger, and "
      "telemetry");

  CudaBudgetedBlockSparseBackend enqueued_failure(config);
  enqueued_failure.Initialize(8U);
  // H(7) allocates five candidate-index buffers, launches candidate-ID
  // generation, then requests CUB scratch. Failing that sixth allocation
  // exercises a failed ApplyGate with earlier default-stream work pending.
  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(5);
  CheckThrows<std::bad_alloc>(
      [&enqueued_failure] {
        enqueued_failure.ApplyGate(H(7U));
      },
      "post-enqueue allocation failure propagates");
  CudaBudgetedBlockSparseBackend::
      SetAllocationFailureCountdownForTesting(-1);
  Check(
      enqueued_failure.stats().gates_applied == 0U &&
          enqueued_failure.stats().finalization_actions == 0U,
      "post-enqueue failure does not publish a successful gate");
  enqueued_failure.Finalize();
  const sparseq::BackendStats failed_finalized =
      enqueued_failure.stats();
  Check(
      failed_finalized.gates_applied == 0U &&
          failed_finalized.finalization_actions == 1U &&
          failed_finalized.finalization_elapsed_ns >= 0.0,
      "Finalize fences attempted CUDA work even when gate publication "
      "failed");
  enqueued_failure.Finalize();
  Check(
      enqueued_failure.stats().finalization_actions ==
              failed_finalized.finalization_actions &&
          enqueued_failure.stats().finalization_elapsed_ns ==
              failed_finalized.finalization_elapsed_ns &&
          enqueued_failure.stats().total_elapsed_ns ==
              failed_finalized.total_elapsed_ns,
      "failed-attempt completion fence remains idempotent");
}

void TestSteadyStateMemoryPool() {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = 10U;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(12U);
  for (std::size_t warmup = 0U; warmup < 12U; ++warmup) {
    backend.ApplyGate(H(0U));
  }
  const std::uint64_t peak_before =
      backend.stats().peak_allocated_bytes;
  std::size_t free_before = 0U;
  std::size_t total_before = 0U;
  Check(cudaMemGetInfo(&free_before, &total_before) == cudaSuccess,
        "cudaMemGetInfo succeeds before steady-state gates");
  for (std::size_t iteration = 0U; iteration < 64U; ++iteration) {
    backend.ApplyGate(H(0U));
  }
  std::size_t free_after = 0U;
  std::size_t total_after = 0U;
  Check(cudaMemGetInfo(&free_after, &total_after) == cudaSuccess,
        "cudaMemGetInfo succeeds after steady-state gates");
  constexpr std::size_t kAllocatorSlack =
      std::size_t{16} << 20U;
  Check(total_before == total_after,
        "CUDA total memory is stable");
  Check(free_after + kAllocatorSlack >= free_before,
        "stream-ordered memory pool reaches steady state");
  Check(
      backend.stats().peak_allocated_bytes == peak_before,
      "logical peak allocation is stable after warm-up");
}

std::vector<Gate> AffineReversibleBenchmarkCircuit(
    std::uint32_t qubits, std::size_t repetitions) {
  std::vector<Gate> gates;
  gates.reserve(repetitions * 8U);
  for (std::size_t repetition = 0U; repetition < repetitions;
       ++repetition) {
    const std::uint32_t shift =
        static_cast<std::uint32_t>(repetition % qubits);
    const auto qubit = [qubits, shift](std::uint32_t offset) {
      return (shift + offset) % qubits;
    };
    gates.push_back(X(qubit(0U)));
    gates.push_back(Y(qubit(3U)));
    gates.push_back(S(qubit(5U)));
    gates.push_back(X(
        qubit(7U),
        {{qubit(11U), (repetition & 1U) != 0U}}));
    gates.push_back(Swap(qubit(2U), qubit(13U)));
    gates.push_back(
        AsymmetricCnot(qubit(1U), qubit(9U)));
    gates.push_back(Cz(qubit(4U), qubit(15U)));
    gates.push_back(CustomSignedMonomial(
        qubit(6U), qubit(12U),
        {{qubit(17U), (repetition & 2U) != 0U}}));
  }
  return gates;
}

std::uint64_t MedianNanoseconds(
    std::vector<std::uint64_t> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2U];
}

void SynchronizeBenchmarkDevice() {
  const cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    throw std::runtime_error(
        std::string("benchmark CUDA synchronization failed: ") +
        cudaGetErrorString(error));
  }
}

std::uint64_t BenchmarkBudgeted(
    std::uint32_t block_bits, bool enable_fast_path,
    const std::vector<Gate>& gates) {
  constexpr std::size_t kMeasuredRepetitions = 7U;
  std::vector<std::uint64_t> samples;
  samples.reserve(kMeasuredRepetitions);
  for (std::size_t repetition = 0U;
       repetition < kMeasuredRepetitions; ++repetition) {
    CudaBudgetedBlockSparseConfig config;
    config.backend.precision = Precision::kFp64;
    config.backend.block_bits = block_bits;
    config.backend.gate_trace_reserve = gates.size() * 2U;
    config.enable_signed_monomial_fast_path = enable_fast_path;
    CudaBudgetedBlockSparseBackend backend(config);
    backend.Initialize(18U);
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    SynchronizeBenchmarkDevice();
    const auto start = std::chrono::steady_clock::now();
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    backend.Finalize();
    SynchronizeBenchmarkDevice();
    const auto stop = std::chrono::steady_clock::now();
    samples.push_back(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            stop - start)
            .count()));
  }
  return MedianNanoseconds(std::move(samples));
}

std::vector<std::complex<double>> RunBudgetedBenchmarkState(
    std::uint32_t block_bits, bool enable_fast_path,
    const std::vector<Gate>& gates) {
  CudaBudgetedBlockSparseConfig config;
  config.backend.precision = Precision::kFp64;
  config.backend.block_bits = block_bits;
  config.backend.max_export_amplitudes = std::uint64_t{1} << 18U;
  config.enable_signed_monomial_fast_path = enable_fast_path;
  CudaBudgetedBlockSparseBackend backend(config);
  backend.Initialize(18U);
  for (const Gate& gate : gates) {
    backend.ApplyGate(gate);
  }
  return backend.ExportState();
}

std::uint64_t BenchmarkSupportOnlyClassifier(
    bool enable_support_only, const std::vector<Gate>& gates) {
  constexpr std::size_t kMeasuredRepetitions = 7U;
  std::vector<std::uint64_t> samples;
  samples.reserve(kMeasuredRepetitions);
  for (std::size_t repetition = 0U;
       repetition < kMeasuredRepetitions; ++repetition) {
    CudaBudgetedBlockSparseConfig config;
    config.backend.precision = Precision::kFp64;
    config.backend.block_bits = 10U;
    config.backend.gate_trace_reserve = gates.size() * 2U;
    config.enable_signed_monomial_fast_path = false;
    config.enable_support_only_fast_path = enable_support_only;
    CudaBudgetedBlockSparseBackend backend(config);
    backend.Initialize(18U);
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    SynchronizeBenchmarkDevice();
    const auto start = std::chrono::steady_clock::now();
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    backend.Finalize();
    SynchronizeBenchmarkDevice();
    const auto stop = std::chrono::steady_clock::now();
    samples.push_back(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            stop - start)
            .count()));
  }
  return MedianNanoseconds(std::move(samples));
}

int RunSupportOnlyBenchmark() {
  std::vector<Gate> gates;
  gates.reserve(256U);
  for (std::size_t pair = 0U; pair < 128U; ++pair) {
    gates.push_back(H(0U));
    gates.push_back(H(0U));
  }
  const std::uint64_t legacy_ns =
      BenchmarkSupportOnlyClassifier(false, gates);
  const std::uint64_t support_only_ns =
      BenchmarkSupportOnlyClassifier(true, gates);
  std::cout
      << std::fixed << std::setprecision(3)
      << "q=18 b=10 gates=" << gates.size()
      << " legacy_mass_total_ns=" << legacy_ns
      << " support_only_total_ns=" << support_only_ns
      << " support_only_over_legacy="
      << static_cast<double>(legacy_ns) /
             static_cast<double>(support_only_ns)
      << '\n';
  return 0;
}

#ifdef SPARSEQ_HAS_CUQUANTUM
std::uint64_t BenchmarkCuStateVec(
    const std::vector<Gate>& gates) {
  constexpr std::size_t kMeasuredRepetitions = 7U;
  std::vector<std::uint64_t> samples;
  samples.reserve(kMeasuredRepetitions);
  for (std::size_t repetition = 0U;
       repetition < kMeasuredRepetitions; ++repetition) {
    BackendConfig config;
    config.precision = Precision::kFp64;
    config.gate_trace_reserve = gates.size() * 2U;
    sparseq::CuStateVecBackend backend(config);
    backend.Initialize(18U);
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    SynchronizeBenchmarkDevice();
    const auto start = std::chrono::steady_clock::now();
    for (const Gate& gate : gates) {
      backend.ApplyGate(gate);
    }
    backend.Finalize();
    SynchronizeBenchmarkDevice();
    const auto stop = std::chrono::steady_clock::now();
    samples.push_back(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            stop - start)
            .count()));
  }
  return MedianNanoseconds(std::move(samples));
}

std::vector<std::complex<double>> RunCuStateVecBenchmarkState(
    const std::vector<Gate>& gates) {
  BackendConfig config;
  config.precision = Precision::kFp64;
  config.max_export_amplitudes = std::uint64_t{1} << 18U;
  sparseq::CuStateVecBackend backend(config);
  backend.Initialize(18U);
  for (const Gate& gate : gates) {
    backend.ApplyGate(gate);
  }
  return backend.ExportState();
}
#endif

int RunAffineReversibleBenchmark() {
  const std::vector<Gate> gates =
      AffineReversibleBenchmarkCircuit(18U, 32U);
#ifdef SPARSEQ_HAS_CUQUANTUM
  const std::uint64_t custatevec_ns =
      BenchmarkCuStateVec(gates);
  const std::vector<std::complex<double>> custatevec_state =
      RunCuStateVecBenchmarkState(gates);
#endif
  std::cout << std::fixed << std::setprecision(3);
  for (const std::uint32_t block_bits : {0U, 8U}) {
    const std::uint64_t baseline_ns =
        BenchmarkBudgeted(block_bits, false, gates);
    const std::uint64_t fast_ns =
        BenchmarkBudgeted(block_bits, true, gates);
    const std::vector<std::complex<double>> baseline_state =
        RunBudgetedBenchmarkState(block_bits, false, gates);
    const std::vector<std::complex<double>> fast_state =
        RunBudgetedBenchmarkState(block_bits, true, gates);
    std::cout
        << "q=18 b=" << block_bits
        << " gates=" << gates.size()
        << " baseline_total_ns=" << baseline_ns
        << " baseline_ns_per_gate="
        << static_cast<double>(baseline_ns) /
               static_cast<double>(gates.size())
        << " fast_total_ns=" << fast_ns
        << " fast_ns_per_gate="
        << static_cast<double>(fast_ns) /
               static_cast<double>(gates.size())
        << " fast_over_baseline="
        << static_cast<double>(baseline_ns) /
               static_cast<double>(fast_ns)
        << " fast_vs_baseline_relative_l2="
        << RelativeL2(fast_state, baseline_state);
#ifdef SPARSEQ_HAS_CUQUANTUM
    std::cout
        << " custatevec_total_ns=" << custatevec_ns
        << " custatevec_ns_per_gate="
        << static_cast<double>(custatevec_ns) /
               static_cast<double>(gates.size())
        << " fast_over_custatevec="
        << static_cast<double>(custatevec_ns) /
               static_cast<double>(fast_ns)
        << " fast_vs_custatevec_relative_l2="
        << RelativeL2(fast_state, custatevec_state);
#endif
    std::cout << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0) {
    std::cout << "SKIP: no CUDA device is available\n";
    return 0;
  }
  if (argc == 2 &&
      std::string_view(argv[1]) == "--benchmark-affine") {
    try {
      return RunAffineReversibleBenchmark();
    } catch (const std::exception& error) {
      std::cerr << "BENCHMARK EXCEPTION: " << error.what() << '\n';
      return 1;
    }
  }
  if (argc == 2 &&
      std::string_view(argv[1]) == "--benchmark-support-only") {
    try {
      return RunSupportOnlyBenchmark();
    } catch (const std::exception& error) {
      std::cerr << "BENCHMARK EXCEPTION: " << error.what() << '\n';
      return 1;
    }
  }
  const bool instrumented_kernel_check =
      argc == 2 &&
      std::string_view(argv[1]) == "--instrumented-kernel-check";
  if (argc > 2 ||
      (argc == 2 && !instrumented_kernel_check)) {
    std::cerr
        << "usage: " << argv[0]
        << " [--benchmark-affine|--benchmark-support-only|"
           "--instrumented-kernel-check]\n";
    return 2;
  }
  try {
    TestConfigurationValidation();
    TestExactDifferential();
    TestEndpointBlockGeometries();
    TestRandomizedExactDifferential();
    TestSignedMonomialSingleSupportAllGeometries();
    TestSignedMonomialDenseBlockMappings();
    TestSignedMonomialProjectionIntervalAccounting();
#ifdef SPARSEQ_HAS_CUQUANTUM
    TestCuStateVecExactDifferential();
#endif
    TestEveryAccuracyTier();
    TestExactContractKeepsNonzeroBlocks();
    TestShadowExactContractAndFinalizeFence();
    TestShadowApproximationDecisionWithoutPublication();
    TestSupportOnlyAblationAndDirectPublication();
    TestSupportOnlySignedZeroSubnormalAndNonfinite();
    TestSupportOnlyStructuralZeroWitnessVeto();
    TestCumulativeFidelityContract();
    TestPostPruneMixedGateAndTelemetry();
    TestDeterministicEqualMassTie();
    TestIntervalAndRetainedMassCap();
    TestMassEpochRoiController();
    TestNonfiniteFailsClosed();
    TestSubnormalAndOverflowMassBounds();
    TestZeroStateAndObservation();
    TestPrepublicationValidationPreservesState();
    TestAllocationFailureRollback();
    if (!instrumented_kernel_check) {
      TestSteadyStateMemoryPool();
    }
  } catch (const std::exception& error) {
    std::cerr << "UNEXPECTED EXCEPTION: " << error.what() << '\n';
    ++failures;
  }
  if (failures != 0) {
    std::cerr << failures
              << " CUDA budgeted block-sparse test(s) failed\n";
    return 1;
  }
  std::cout
      << "CUDA budgeted block-sparse differential tests passed\n";
  return 0;
}
