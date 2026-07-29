#include "sparseq/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sparseq {

namespace {

constexpr std::uint32_t kMaximumSupportedQubits = 62;

void ValidateQubitCount(std::uint32_t num_qubits) {
  if (num_qubits > kMaximumSupportedQubits) {
    throw std::invalid_argument(
        "num_qubits must be less than 63 for 64-bit state indices");
  }
}

void HashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t index = 0U; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

void HashUint64(std::uint64_t& hash, std::uint64_t value) {
  std::array<unsigned char, 8U> little_endian{};
  for (std::size_t index = 0U; index < little_endian.size(); ++index) {
    little_endian[index] = static_cast<unsigned char>(value & 0xffU);
    value >>= 8U;
  }
  HashBytes(hash, little_endian.data(), little_endian.size());
}

void HashDouble(std::uint64_t& hash, double value) {
  // Signed zero is not a distinct gate semantic. Keeping every other IEEE-754
  // bit makes the binding exact and deterministic across the supported hosts.
  const std::uint64_t bits =
      value == 0.0 ? 0U : std::bit_cast<std::uint64_t>(value);
  HashUint64(hash, bits);
}

[[nodiscard]] bool IsSignedUnit(std::complex<double> value) noexcept {
  return value == std::complex<double>{1.0, 0.0} ||
         value == std::complex<double>{-1.0, 0.0} ||
         value == std::complex<double>{0.0, 1.0} ||
         value == std::complex<double>{0.0, -1.0};
}

}  // namespace

void Gate::Validate(std::uint32_t num_qubits) const {
  ValidateQubitCount(num_qubits);

  if (name.empty()) {
    throw std::invalid_argument("gate name must not be empty");
  }
  if (name.find('\0') != std::string::npos) {
    throw std::invalid_argument("gate name must not contain NUL bytes");
  }

  if (targets.empty() || targets.size() > 2U) {
    throw std::invalid_argument("a gate must have one or two target qubits");
  }

  std::vector<bool> occupied(num_qubits, false);
  for (const std::uint32_t target : targets) {
    if (target >= num_qubits) {
      throw std::out_of_range("gate target qubit is outside the circuit");
    }
    if (occupied[target]) {
      throw std::invalid_argument("gate target qubits must be unique");
    }
    occupied[target] = true;
  }

  for (const Control& control : controls) {
    if (control.qubit >= num_qubits) {
      throw std::out_of_range("gate control qubit is outside the circuit");
    }
    if (occupied[control.qubit]) {
      throw std::invalid_argument(
          "gate controls must be unique and disjoint from targets");
    }
    occupied[control.qubit] = true;
  }

  const std::size_t dimension = std::size_t{1} << targets.size();
  const std::size_t expected_matrix_elements = dimension * dimension;
  if (matrix.size() != expected_matrix_elements) {
    throw std::invalid_argument(
        "gate matrix dimensions do not match its target count");
  }

  for (const std::complex<double>& element : matrix) {
    if (!std::isfinite(element.real()) || !std::isfinite(element.imag())) {
      throw std::invalid_argument("gate matrix elements must be finite");
    }
  }

  constexpr double kUnitarityTolerance = 1.0e-12;
  for (std::size_t left_column = 0; left_column < dimension;
       ++left_column) {
    for (std::size_t right_column = 0; right_column < dimension;
         ++right_column) {
      std::complex<double> inner{};
      for (std::size_t row = 0; row < dimension; ++row) {
        inner += std::conj(matrix[row * dimension + left_column]) *
                 matrix[row * dimension + right_column];
      }
      const std::complex<double> expected =
          left_column == right_column ? std::complex<double>{1.0, 0.0}
                                      : std::complex<double>{0.0, 0.0};
      if (std::abs(inner - expected) > kUnitarityTolerance) {
        throw std::invalid_argument("gate matrix must be unitary");
      }
    }
  }
}

std::string GateTargetSignature(const Gate& gate) {
  std::string signature;
  for (std::size_t index = 0U; index < gate.targets.size(); ++index) {
    if (index != 0U) {
      signature.push_back(',');
    }
    signature += std::to_string(gate.targets[index]);
  }
  return signature;
}

std::string GateControlSignature(const Gate& gate) {
  if (gate.controls.empty()) {
    return "none";
  }
  std::string signature;
  for (std::size_t index = 0U; index < gate.controls.size(); ++index) {
    if (index != 0U) {
      signature.push_back(',');
    }
    signature += std::to_string(gate.controls[index].qubit);
    signature.push_back('=');
    signature.push_back(gate.controls[index].value ? '1' : '0');
  }
  return signature;
}

GateSemanticTraits AnalyzeGateSemantics(const Gate& gate) noexcept {
  GateSemanticTraits traits;
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    return traits;
  }
  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  if (gate.matrix.size() != dimension * dimension) {
    return traits;
  }

  bool all_finite = true;
  bool exactly_diagonal = true;
  bool monomial = true;
  bool signed_unit_entries = true;
  std::array<bool, 4U> occupied_rows{};
  for (std::size_t column = 0U; column < dimension; ++column) {
    std::size_t nonzero_count = 0U;
    std::size_t nonzero_row = 0U;
    for (std::size_t row = 0U; row < dimension; ++row) {
      const std::complex<double> value =
          gate.matrix[row * dimension + column];
      all_finite =
          all_finite && std::isfinite(value.real()) &&
          std::isfinite(value.imag());
      if (row != column &&
          value != std::complex<double>{0.0, 0.0}) {
        exactly_diagonal = false;
      }
      if (value == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      ++nonzero_count;
      nonzero_row = row;
      signed_unit_entries =
          signed_unit_entries && IsSignedUnit(value);
    }
    if (nonzero_count != 1U || occupied_rows[nonzero_row]) {
      monomial = false;
    } else {
      occupied_rows[nonzero_row] = true;
    }
  }

  traits.exactly_diagonal = exactly_diagonal;
  traits.monomial = monomial;
  traits.signed_unit_monomial =
      monomial && signed_unit_entries;
  if (!all_finite) {
    return traits;
  }
  if (exactly_diagonal) {
    traits.primary_class = GateSemanticClass::kDiagonal;
  } else if (monomial) {
    traits.primary_class = GateSemanticClass::kMonomial;
  } else {
    traits.primary_class = GateSemanticClass::kMixing;
  }
  return traits;
}

GateSemanticClass ClassifyGateSemantic(const Gate& gate) noexcept {
  return AnalyzeGateSemantics(gate).primary_class;
}

std::string_view GateAlgebraClass(const Gate& gate) noexcept {
  const GateSemanticTraits traits = AnalyzeGateSemantics(gate);
  if (traits.signed_unit_monomial) {
    return "signed_monomial";
  }
  if (traits.exactly_diagonal) {
    return "general_diagonal";
  }
  if (traits.monomial) {
    return "general_monomial";
  }
  return "mixing";
}

bool GateIsExactlyDiagonal(const Gate& gate) noexcept {
  return AnalyzeGateSemantics(gate).exactly_diagonal;
}

std::string GateSemanticDigest(const Gate& gate) {
  std::uint64_t hash = 14695981039346656037ULL;
  constexpr std::string_view kDomain = "sparseq-gate-semantics-v1";
  HashUint64(hash, kDomain.size());
  HashBytes(hash, kDomain.data(), kDomain.size());
  HashUint64(hash, gate.name.size());
  HashBytes(hash, gate.name.data(), gate.name.size());
  HashUint64(hash, gate.targets.size());
  for (const std::uint32_t target : gate.targets) {
    HashUint64(hash, target);
  }
  HashUint64(hash, gate.controls.size());
  for (const Control& control : gate.controls) {
    HashUint64(hash, control.qubit);
    HashUint64(hash, control.value ? 1U : 0U);
  }
  HashUint64(hash, gate.matrix.size());
  for (const std::complex<double> value : gate.matrix) {
    HashDouble(hash, value.real());
    HashDouble(hash, value.imag());
  }
  std::ostringstream stream;
  stream << "fnv1a64-gate-v1:" << std::hex << std::setfill('0')
         << std::setw(16) << hash;
  return stream.str();
}

bool GateRequiresFiniteCertificateForExternalDiagonal(
    const Gate& gate, const BackendConfig& config,
    std::uint32_t effective_block_bits) noexcept {
  const GateSemanticTraits traits = AnalyzeGateSemantics(gate);
  if (!config.enable_external_diagonal_support_fast_path ||
      !traits.exactly_diagonal) {
    return false;
  }
  const bool targets_are_internal =
      std::all_of(gate.targets.begin(), gate.targets.end(),
                  [effective_block_bits](std::uint32_t target) {
                    return target < effective_block_bits;
                  });
  if (targets_are_internal) {
    return false;
  }
  const bool certified_external_monomial =
      config.enable_certified_support_fast_path &&
      traits.signed_unit_monomial &&
      std::all_of(gate.targets.begin(), gate.targets.end(),
                  [effective_block_bits](std::uint32_t target) {
                    return target >= effective_block_bits;
                  }) &&
      std::all_of(gate.controls.begin(), gate.controls.end(),
                  [effective_block_bits](const Control& control) {
                    return control.qubit >= effective_block_bits;
                  });
  return !certified_external_monomial;
}

void Circuit::Validate() const {
  ValidateQubitCount(num_qubits);
  for (const Gate& gate : gates) {
    gate.Validate(num_qubits);
  }
}

const char* ToString(Precision precision) noexcept {
  switch (precision) {
    case Precision::kFp32:
      return "fp32";
    case Precision::kFp64:
      return "fp64";
  }
  return "unknown";
}

const char* ToString(GateSemanticClass semantic_class) noexcept {
  switch (semantic_class) {
    case GateSemanticClass::kDiagonal:
      return "diagonal";
    case GateSemanticClass::kMonomial:
      return "monomial";
    case GateSemanticClass::kMixing:
      return "mixing";
    case GateSemanticClass::kGenericFallback:
      return "generic_fallback";
  }
  return "unknown";
}

const char* ToString(SupportProofKind proof) noexcept {
  switch (proof) {
    case SupportProofKind::kNone:
      return "none";
    case SupportProofKind::kPostGateExactReduction:
      return "post_gate_exact_reduction";
    case SupportProofKind::kSignedPermutation:
      return "signed_permutation";
    case SupportProofKind::kExternalXorPermutation:
      return "external_xor_permutation";
    case SupportProofKind::kExternalBlockMonomial:
      return "external_block_monomial";
    case SupportProofKind::kDiagonalSupportNonexpanding:
      return "diagonal_support_nonexpanding";
  }
  return "unknown";
}

const char* ToString(DataMotionKind data_motion) noexcept {
  switch (data_motion) {
    case DataMotionKind::kUnclassified:
      return "unclassified";
    case DataMotionKind::kDensePayloadKernel:
      return "dense_payload_kernel";
    case DataMotionKind::kSparsePayloadKernel:
      return "sparse_payload_kernel";
    case DataMotionKind::kSparsePayloadPhaseFrame:
      return "sparse_payload_phase_frame";
    case DataMotionKind::kSparsePayloadDeferredFrame:
      return "sparse_payload_deferred_frame";
    case DataMotionKind::kSparsePayloadSupportNonexpanding:
      return "sparse_payload_support_nonexpanding";
    case DataMotionKind::kMetadataOnly:
      return "metadata_only";
    case DataMotionKind::kMetadataProgramAppend:
      return "metadata_program_append";
    case DataMotionKind::kMetadataAffineCompose:
      return "metadata_affine_compose";
  }
  return "unknown";
}

const char* ToString(EstimatorAuthority authority) noexcept {
  switch (authority) {
    case EstimatorAuthority::kDisabled:
      return "disabled";
    case EstimatorAuthority::kCostOnly:
      return "cost_only";
  }
  return "unknown";
}

const char* ToString(StructuralZeroAuthority authority) noexcept {
  switch (authority) {
    case StructuralZeroAuthority::kNotApplicable:
      return "not_applicable";
    case StructuralZeroAuthority::kExactCandidatePayloadWitness:
      return "exact_candidate_payload_witness";
  }
  return "unknown";
}

Precision ParsePrecision(const std::string& value) {
  if (value == "fp32") {
    return Precision::kFp32;
  }
  if (value == "fp64") {
    return Precision::kFp64;
  }
  throw std::invalid_argument("unsupported precision: " + value);
}

void PrepareGateTraceAppend(BackendStats& stats) {
  if (stats.gate_traces.size() < stats.gate_traces.capacity()) {
    return;
  }
  const std::size_t size = stats.gate_traces.size();
  const std::size_t maximum = stats.gate_traces.max_size();
  if (size == maximum) {
    throw std::length_error("backend gate trace capacity exhausted");
  }
  const std::size_t doubled =
      size == 0U ? 1U
                 : (size > maximum / 2U ? maximum : size * 2U);
  stats.gate_traces.reserve(std::max(size + 1U, doubled));
}

}  // namespace sparseq
