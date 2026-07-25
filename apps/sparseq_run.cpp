#include "sparseq/auto_backend.hpp"
#include "sparseq/backend.hpp"
#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/types.hpp"
#include "sparseq/workloads.hpp"

#ifdef SPARSEQ_HAS_CUDA
#include <cuda_runtime_api.h>

#include "sparseq/cuda_auto_backend.hpp"
#include "sparseq/cuda_backend.hpp"
#endif

#include <json-c/json.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unavailable"
#endif

namespace {

struct Options {
  std::filesystem::path circuit_path;
  std::filesystem::path calibration_path;
  std::filesystem::path platform_path;
  std::filesystem::path output_path{"-"};
  std::string builtin{"ghz"};
  std::string backend{"block_sparse"};
  std::string verification_backend{"cpu_reference"};
  sparseq::Precision precision{sparseq::Precision::kFp64};
  std::uint32_t qubits{12};
  std::uint32_t depth{8};
  std::uint32_t active_qubits{6};
  std::uint32_t epochs{4};
  std::uint32_t block_bits{8};
  std::size_t gate_trace_reserve{0U};
  std::size_t max_deferred_actions{1024U};
  std::uint64_t seed{41};
  bool verify_each_gate{true};
  bool verify_final_state{false};
  bool trace_nonzero_amplitudes{false};
  bool trace_orbit_activity{true};
  bool certified_support{true};
  bool internal_all_active_direct_commit{true};
  bool external_all_active_direct_commit{true};
  bool deferred_monomial_epoch{true};
  bool affine_phase_compiler{false};
  bool block_phase_frame{true};
  bool active_id_orbit_planner{false};
  bool zero_estimator_shadow{false};
  bool final_state_evidence{false};
  std::string numerical_contract{"strict"};
};

struct Accuracy {
  double relative_l2{};
  double norm_drift{};
  double fidelity{1.0};
};

struct NumericalBudget {
  double relative_l2_tolerance{};
  double norm_drift_tolerance{};
  double fidelity_tolerance{};
};

[[nodiscard]] NumericalBudget MakeNumericalBudget(
    const Options& options, std::size_t gate_count) {
  const double base = options.precision == sparseq::Precision::kFp32
                          ? 1.0e-5
                          : 1.0e-12;
  if (options.numerical_contract == "strict") {
    return {base, base, base};
  }
  if (options.numerical_contract != "accumulated-v1") {
    throw std::invalid_argument(
        "--numerical-contract must be strict or accumulated-v1");
  }
  // This is a registered acceptance envelope, not a claim of bitwise
  // reproducibility. Four is a conservative bound on the rounded complex
  // arithmetic stages of the supported 1--2 target matrix kernels. Relative
  // L2 remains strict; only absolute norm drift receives a length-aware bound.
  const double epsilon = options.precision == sparseq::Precision::kFp32
                             ? std::numeric_limits<float>::epsilon()
                             : std::numeric_limits<double>::epsilon();
  const double operations = 4.0 * static_cast<double>(gate_count);
  const double gamma = operations * epsilon / (1.0 - operations * epsilon);
  if (!std::isfinite(gamma) || gamma < 0.0) {
    throw std::length_error("numerical contract gate count is not representable");
  }
  return {base, std::max(base, gamma), base};
}

[[nodiscard]] std::string AccuracyFailureMessage(
    std::string_view phase, const Accuracy& accuracy, double tolerance) {
  return std::string(phase) + " validation failed: relative_l2=" +
         std::to_string(accuracy.relative_l2) + ", norm_drift=" +
         std::to_string(accuracy.norm_drift) + ", fidelity=" +
         std::to_string(accuracy.fidelity) + ", tolerance=" +
         std::to_string(tolerance);
}

struct PlatformInfo {
  std::string name{"unspecified"};
  std::string digest{"none"};
};

struct FinalStateEvidence {
  std::string final_state_digest;
  std::string final_state_semantic_digest;
  std::string exact_support_digest;
  std::uint64_t exact_support_amplitudes{};
  bool finite{};
  double export_elapsed_ns{};
  double digest_elapsed_ns{};
  std::uint64_t state_amplitudes{};
};

class JsonOwner {
 public:
  explicit JsonOwner(json_object* object) : object_(object) {
    if (object_ == nullptr) {
      throw std::bad_alloc();
    }
  }
  ~JsonOwner() { json_object_put(object_); }
  JsonOwner(const JsonOwner&) = delete;
  JsonOwner& operator=(const JsonOwner&) = delete;
  [[nodiscard]] json_object* get() const noexcept { return object_; }

 private:
  json_object* object_;
};

class Sha256 {
 public:
  void UpdateByte(std::uint8_t value) {
    buffer_[buffer_size_] = value;
    ++buffer_size_;
    ++total_bytes_;
    if (buffer_size_ == buffer_.size()) {
      Transform(buffer_);
      buffer_size_ = 0U;
    }
  }

  void UpdateString(std::string_view value) {
    for (const char character : value) {
      UpdateByte(static_cast<std::uint8_t>(
          static_cast<unsigned char>(character)));
    }
  }

  void UpdateUint64(std::uint64_t value) {
    for (std::uint32_t byte = 0U; byte < 8U; ++byte) {
      UpdateByte(static_cast<std::uint8_t>(value & 0xffU));
      value >>= 8U;
    }
  }

  [[nodiscard]] std::string Finalize() {
    if (total_bytes_ >
        (std::numeric_limits<std::uint64_t>::max() / 8U)) {
      throw std::length_error("SHA-256 input length is not representable");
    }
    const std::uint64_t total_bits = total_bytes_ * 8U;
    UpdateByte(0x80U);
    while (buffer_size_ != 56U) {
      UpdateByte(0U);
    }
    for (std::int32_t byte = 7; byte >= 0; --byte) {
      const auto shift = static_cast<std::uint32_t>(byte) * 8U;
      UpdateByte(
          static_cast<std::uint8_t>((total_bits >> shift) & 0xffU));
    }
    if (buffer_size_ != 0U) {
      throw std::logic_error("SHA-256 finalization left a partial block");
    }
    constexpr char kHex[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(state_.size() * 8U);
    for (const std::uint32_t word : state_) {
      for (std::int32_t nibble = 7; nibble >= 0; --nibble) {
        const auto shift = static_cast<std::uint32_t>(nibble) * 4U;
        encoded.push_back(kHex[(word >> shift) & 0x0fU]);
      }
    }
    return encoded;
  }

 private:
  static constexpr std::array<std::uint32_t, 64> kRoundConstants{
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
      0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
      0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
      0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
      0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
      0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
      0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
      0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
      0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
      0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
      0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
      0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
      0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
      0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
      0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
      0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

  static std::uint32_t RotateRight(std::uint32_t value,
                                   std::uint32_t shift) {
    return (value >> shift) | (value << (32U - shift));
  }

  void Transform(const std::array<std::uint8_t, 64>& block) {
    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t index = 0U; index < 16U; ++index) {
      const std::size_t offset = index * 4U;
      schedule[index] =
          (static_cast<std::uint32_t>(block[offset]) << 24U) |
          (static_cast<std::uint32_t>(block[offset + 1U]) << 16U) |
          (static_cast<std::uint32_t>(block[offset + 2U]) << 8U) |
          static_cast<std::uint32_t>(block[offset + 3U]);
    }
    for (std::size_t index = 16U; index < schedule.size(); ++index) {
      const std::uint32_t x = schedule[index - 15U];
      const std::uint32_t y = schedule[index - 2U];
      const std::uint32_t small0 =
          RotateRight(x, 7U) ^ RotateRight(x, 18U) ^ (x >> 3U);
      const std::uint32_t small1 =
          RotateRight(y, 17U) ^ RotateRight(y, 19U) ^ (y >> 10U);
      schedule[index] =
          schedule[index - 16U] + small0 + schedule[index - 7U] + small1;
    }

    std::uint32_t a = state_[0U];
    std::uint32_t b = state_[1U];
    std::uint32_t c = state_[2U];
    std::uint32_t d = state_[3U];
    std::uint32_t e = state_[4U];
    std::uint32_t f = state_[5U];
    std::uint32_t g = state_[6U];
    std::uint32_t h = state_[7U];
    for (std::size_t index = 0U; index < schedule.size(); ++index) {
      const std::uint32_t big1 =
          RotateRight(e, 6U) ^ RotateRight(e, 11U) ^ RotateRight(e, 25U);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 =
          h + big1 + choose + kRoundConstants[index] + schedule[index];
      const std::uint32_t big0 =
          RotateRight(a, 2U) ^ RotateRight(a, 13U) ^ RotateRight(a, 22U);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = big0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0U] += a;
    state_[1U] += b;
    state_[2U] += c;
    state_[3U] += d;
    state_[4U] += e;
    state_[5U] += f;
    state_[6U] += g;
    state_[7U] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t buffer_size_{};
  std::uint64_t total_bytes_{};
};

[[nodiscard]] std::uint64_t ParseUnsigned(std::string_view value,
                                          std::string_view option) {
  std::uint64_t parsed = 0;
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (error != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(option) + " expects an integer");
  }
  return parsed;
}

[[nodiscard]] std::uint32_t ParseUint32(std::string_view value,
                                        std::string_view option) {
  const std::uint64_t parsed = ParseUnsigned(value, option);
  if (parsed > std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds uint32 range");
  }
  return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::size_t ParseSize(std::string_view value,
                                    std::string_view option) {
  const std::uint64_t parsed = ParseUnsigned(value, option);
  if (parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds size_t range");
  }
  return static_cast<std::size_t>(parsed);
}

[[nodiscard]] int JsonArrayCapacity(std::size_t size) {
  constexpr auto kMaximumCapacity =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (size > kMaximumCapacity) {
    throw std::length_error("JSON array exceeds json-c capacity");
  }
  return static_cast<int>(size);
}

[[nodiscard]] json_object* RequireJsonField(json_object* object,
                                            const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    throw std::invalid_argument(std::string("missing JSON field: ") + field);
  }
  return value;
}

[[nodiscard]] std::string RequireJsonString(json_object* object,
                                            const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_string)) {
    throw std::invalid_argument(std::string("JSON field must be a string: ") +
                                field);
  }
  const char* text = json_object_get_string(value);
  if (text == nullptr || *text == '\0') {
    throw std::invalid_argument(std::string("JSON string must be non-empty: ") +
                                field);
  }
  return text;
}

[[nodiscard]] std::uint32_t RequireJsonUint32(json_object* object,
                                              const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be an integer: ") +
                                field);
  }
  const std::int64_t parsed = json_object_get_int64(value);
  if (parsed < 0 ||
      static_cast<std::uint64_t>(parsed) >
          std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string("JSON uint32 field is out of range: ") +
                            field);
  }
  return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::optional<bool> OptionalJsonBool(json_object* object,
                                                   const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    return std::nullopt;
  }
  if (!json_object_is_type(value, json_type_boolean)) {
    throw std::invalid_argument(std::string("JSON field must be a boolean: ") +
                                field);
  }
  return json_object_get_boolean(value) != 0;
}

[[nodiscard]] std::optional<std::size_t> OptionalJsonPositiveSize(
    json_object* object, const char* field) {
  json_object* value = nullptr;
  if (!json_object_is_type(object, json_type_object) ||
      !json_object_object_get_ex(object, field, &value) || value == nullptr) {
    return std::nullopt;
  }
  if (!json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be an integer: ") +
                                field);
  }
  const std::int64_t parsed = json_object_get_int64(value);
  if (parsed <= 0 ||
      static_cast<std::uint64_t>(parsed) >
          std::numeric_limits<std::size_t>::max()) {
    throw std::out_of_range(
        std::string("JSON positive size field is out of range: ") + field);
  }
  return static_cast<std::size_t>(parsed);
}

[[nodiscard]] double RequireJsonNumber(json_object* object,
                                       const char* field) {
  json_object* value = RequireJsonField(object, field);
  if (!json_object_is_type(value, json_type_double) &&
      !json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string("JSON field must be numeric: ") +
                                field);
  }
  return json_object_get_double(value);
}

[[nodiscard]] std::string DigestFile(const std::filesystem::path& path,
                                     std::string_view description) {
  std::ifstream source(path, std::ios::binary);
  if (!source) {
    throw std::runtime_error("cannot read " + std::string(description));
  }
  std::uint64_t hash = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::array<char, 4096> buffer{};
  while (source) {
    source.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize count = source.gcount();
    for (std::streamsize index = 0; index < count; ++index) {
      hash ^= static_cast<unsigned char>(
          buffer[static_cast<std::size_t>(index)]);
      hash *= kFnvPrime;
    }
  }
  if (!source.eof()) {
    throw std::runtime_error("failed while hashing " +
                             std::string(description));
  }
  std::ostringstream digest;
  digest << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16)
         << hash;
  return digest.str();
}

void HashDomain(Sha256& digest, std::string_view domain) {
  digest.UpdateUint64(domain.size());
  digest.UpdateString(domain);
}

void HashDoubleBits(Sha256& digest, double value, bool canonical_zero) {
  std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  if (canonical_zero && value == 0.0) {
    bits = 0U;
  }
  digest.UpdateUint64(bits);
}

[[nodiscard]] std::string CircuitSemanticDigest(
    const sparseq::Circuit& circuit) {
  Sha256 digest;
  HashDomain(digest, "sparseq-circuit-semantics-v1");
  digest.UpdateUint64(circuit.num_qubits);
  digest.UpdateUint64(circuit.gates.size());
  for (const sparseq::Gate& gate : circuit.gates) {
    digest.UpdateUint64(gate.targets.size());
    for (const std::uint32_t target : gate.targets) {
      digest.UpdateUint64(target);
    }
    digest.UpdateUint64(gate.controls.size());
    for (const sparseq::Control& control : gate.controls) {
      digest.UpdateUint64(control.qubit);
      digest.UpdateUint64(control.value ? 1U : 0U);
    }
    digest.UpdateUint64(gate.matrix.size());
    for (const std::complex<double> value : gate.matrix) {
      HashDoubleBits(digest, value.real(), false);
      HashDoubleBits(digest, value.imag(), false);
    }
  }
  return "sha256:" + digest.Finalize();
}

[[nodiscard]] FinalStateEvidence CollectFinalStateEvidence(
    const sparseq::Backend& backend) {
  const auto export_start = std::chrono::steady_clock::now();
  const std::vector<std::complex<double>> state = backend.ExportState();
  const auto export_end = std::chrono::steady_clock::now();

  const auto digest_start = std::chrono::steady_clock::now();
  Sha256 raw_digest;
  HashDomain(raw_digest, "sparseq-final-state-ieee754-v1");
  raw_digest.UpdateUint64(state.size());
  Sha256 semantic_digest;
  HashDomain(semantic_digest, "sparseq-final-state-signed-zero-v1");
  semantic_digest.UpdateUint64(state.size());
  Sha256 support_digest;
  HashDomain(support_digest, "sparseq-exact-support-index-v1");
  support_digest.UpdateUint64(state.size());

  std::uint64_t support_count = 0U;
  bool finite = true;
  for (std::size_t index = 0U; index < state.size(); ++index) {
    const std::complex<double> amplitude = state[index];
    HashDoubleBits(raw_digest, amplitude.real(), false);
    HashDoubleBits(raw_digest, amplitude.imag(), false);
    HashDoubleBits(semantic_digest, amplitude.real(), true);
    HashDoubleBits(semantic_digest, amplitude.imag(), true);
    finite = finite && std::isfinite(amplitude.real()) &&
             std::isfinite(amplitude.imag());
    if (amplitude.real() != 0.0 || amplitude.imag() != 0.0) {
      support_digest.UpdateUint64(index);
      ++support_count;
    }
  }
  support_digest.UpdateUint64(support_count);
  FinalStateEvidence evidence;
  evidence.final_state_digest = "sha256:" + raw_digest.Finalize();
  evidence.final_state_semantic_digest =
      "sha256:" + semantic_digest.Finalize();
  evidence.exact_support_digest =
      "sha256:" + support_digest.Finalize();
  evidence.exact_support_amplitudes = support_count;
  evidence.finite = finite;
  evidence.export_elapsed_ns =
      std::chrono::duration<double, std::nano>(export_end - export_start)
          .count();
  evidence.digest_elapsed_ns =
      std::chrono::duration<double, std::nano>(
          std::chrono::steady_clock::now() - digest_start)
          .count();
  evidence.state_amplitudes =
      static_cast<std::uint64_t>(state.size());
  return evidence;
}

[[nodiscard]] Options ParseArguments(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    const auto require_value = [&]() -> std::string {
      if (index + 1 >= argc) {
        throw std::invalid_argument(argument + " requires a value");
      }
      return argv[++index];
    };
    if (argument == "--circuit") {
      options.circuit_path = require_value();
    } else if (argument == "--builtin") {
      options.builtin = require_value();
    } else if (argument == "--backend") {
      options.backend = require_value();
    } else if (argument == "--precision") {
      options.precision = sparseq::ParsePrecision(require_value());
    } else if (argument == "--qubits") {
      options.qubits = ParseUint32(require_value(), argument);
    } else if (argument == "--depth") {
      options.depth = ParseUint32(require_value(), argument);
    } else if (argument == "--active-qubits") {
      options.active_qubits = ParseUint32(require_value(), argument);
    } else if (argument == "--epochs") {
      options.epochs = ParseUint32(require_value(), argument);
    } else if (argument == "--block-bits") {
      options.block_bits = ParseUint32(require_value(), argument);
    } else if (argument == "--max-deferred-actions") {
      options.max_deferred_actions = ParseSize(require_value(), argument);
      if (options.max_deferred_actions == 0U) {
        throw std::invalid_argument(
            "--max-deferred-actions must be positive");
      }
    } else if (argument == "--seed") {
      options.seed = ParseUnsigned(require_value(), argument);
    } else if (argument == "--calibration") {
      options.calibration_path = require_value();
    } else if (argument == "--platform") {
      options.platform_path = require_value();
    } else if (argument == "--output") {
      options.output_path = require_value();
    } else if (argument == "--verify-each-gate") {
      options.verify_each_gate = true;
    } else if (argument == "--no-verify-each-gate") {
      options.verify_each_gate = false;
    } else if (argument == "--verify-final-state") {
      options.verify_final_state = true;
    } else if (argument == "--no-verify-final-state") {
      options.verify_final_state = false;
    } else if (argument == "--verification-backend") {
      options.verification_backend = require_value();
    } else if (argument == "--trace-nonzero-amplitudes") {
      options.trace_nonzero_amplitudes = true;
    } else if (argument == "--no-trace-nonzero-amplitudes") {
      options.trace_nonzero_amplitudes = false;
    } else if (argument == "--trace-orbit-activity") {
      options.trace_orbit_activity = true;
    } else if (argument == "--no-trace-orbit-activity") {
      options.trace_orbit_activity = false;
    } else if (argument == "--certified-support") {
      options.certified_support = true;
    } else if (argument == "--no-certified-support") {
      options.certified_support = false;
    } else if (argument == "--internal-all-active-direct-commit") {
      options.internal_all_active_direct_commit = true;
    } else if (argument == "--no-internal-all-active-direct-commit") {
      options.internal_all_active_direct_commit = false;
    } else if (argument == "--external-all-active-direct-commit") {
      options.external_all_active_direct_commit = true;
    } else if (argument == "--no-external-all-active-direct-commit") {
      options.external_all_active_direct_commit = false;
    } else if (argument == "--deferred-monomial-epoch") {
      options.deferred_monomial_epoch = true;
    } else if (argument == "--no-deferred-monomial-epoch") {
      options.deferred_monomial_epoch = false;
    } else if (argument == "--affine-phase-compiler") {
      options.affine_phase_compiler = true;
    } else if (argument == "--no-affine-phase-compiler") {
      options.affine_phase_compiler = false;
    } else if (argument == "--block-phase-frame") {
      options.block_phase_frame = true;
    } else if (argument == "--no-block-phase-frame") {
      options.block_phase_frame = false;
    } else if (argument == "--active-id-orbit-planner") {
      options.active_id_orbit_planner = true;
    } else if (argument == "--no-active-id-orbit-planner") {
      options.active_id_orbit_planner = false;
    } else if (argument == "--zero-estimator-shadow") {
      options.zero_estimator_shadow = true;
    } else if (argument == "--no-zero-estimator-shadow") {
      options.zero_estimator_shadow = false;
    } else if (argument == "--final-state-evidence") {
      options.final_state_evidence = true;
    } else if (argument == "--no-final-state-evidence") {
      options.final_state_evidence = false;
    } else if (argument == "--numerical-contract") {
      options.numerical_contract = require_value();
    } else if (argument == "--help" || argument == "-h") {
      std::cout
          << "usage: sparseq-run [--circuit FILE | --builtin NAME] "
             "[--qubits N] [--depth N] [--active-qubits N] [--epochs N] "
             "[--backend cpu_reference|block_sparse|auto|dense_cuda|"
             "block_sparse_cuda|auto_cuda] [--precision fp32|fp64] "
             "[--block-bits N] "
             "[--max-deferred-actions N] "
             "[--platform FILE] [--calibration FILE] [--verify-each-gate] "
             "[--verify-final-state] "
             "[--verification-backend cpu_reference|dense_cuda] "
             "[--trace-nonzero-amplitudes] "
             "[--trace-orbit-activity] [--certified-support] "
             "[--internal-all-active-direct-commit|--no-internal-all-active-direct-commit] "
             "[--external-all-active-direct-commit|--no-external-all-active-direct-commit] "
             "[--deferred-monomial-epoch] "
             "[--affine-phase-compiler] "
             "[--block-phase-frame|--no-block-phase-frame] "
             "[--active-id-orbit-planner|--no-active-id-orbit-planner] "
             "[--zero-estimator-shadow|--no-zero-estimator-shadow] "
             "[--final-state-evidence|--no-final-state-evidence] "
             "[--numerical-contract strict|accumulated-v1] "
             "[--output FILE|-]\n"
             "builtins: ghz, qft, qaoa-ring, fixed-hamming, reversible, affine-reversible, "
             "hadamard-prefix, phase-heavy, controlled-mixing, "
             "block-monomial-epoch, monomial-mixing-hybrid, "
             "monomial-local-mixing-hybrid, random\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + argument);
    }
  }
  return options;
}

[[nodiscard]] PlatformInfo LoadPlatform(
    const std::filesystem::path& requested_path) {
  if (requested_path.empty()) {
    return {};
  }
  std::filesystem::path path = requested_path;
  if (!std::filesystem::is_regular_file(path)) {
    path = std::filesystem::path("configs/platforms") /
           (requested_path.string() + ".json");
  }
  if (!std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument("platform profile does not exist");
  }

  json_object* parsed = json_object_from_file(path.c_str());
  if (parsed == nullptr) {
    throw std::invalid_argument("cannot parse platform profile");
  }
  JsonOwner root(parsed);
  json_object* platform = nullptr;
  if (!json_object_is_type(root.get(), json_type_object) ||
      !json_object_object_get_ex(root.get(), "platform", &platform) ||
      !json_object_is_type(platform, json_type_string)) {
    throw std::invalid_argument(
        "platform profile requires a string platform field");
  }

  return {json_object_get_string(platform),
          DigestFile(path, "platform profile")};
}

[[nodiscard]] sparseq::Circuit SelectCircuit(const Options& options) {
  if (!options.circuit_path.empty()) {
    return sparseq::LoadCircuitJson(options.circuit_path);
  }
  if (options.builtin == "ghz") {
    return sparseq::MakeGhzCircuit(options.qubits);
  }
  if (options.builtin == "qft") {
    return sparseq::MakeQftCircuit(options.qubits);
  }
  if (options.builtin == "qaoa-ring") {
    return sparseq::MakeQaoaRingCircuit(options.qubits, options.depth,
                                         options.seed);
  }
  if (options.builtin == "fixed-hamming") {
    return sparseq::MakeFixedHammingWeightCircuit(options.qubits,
                                                   options.depth, options.seed);
  }
  if (options.builtin == "reversible") {
    return sparseq::MakeReversibleCircuit(options.qubits, options.depth,
                                          options.seed);
  }
  if (options.builtin == "affine-reversible") {
    return sparseq::MakeAffineReversibleCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.builtin == "hadamard-prefix") {
    return sparseq::MakeHadamardPrefixCircuit(options.qubits,
                                              options.active_qubits);
  }
  if (options.builtin == "phase-heavy") {
    return sparseq::MakePhaseHeavyCircuit(
        options.qubits, options.depth, options.active_qubits, options.seed);
  }
  if (options.builtin == "controlled-mixing") {
    return sparseq::MakeControlledMixingCircuit(
        options.qubits, options.depth, options.active_qubits, options.seed);
  }
  if (options.builtin == "block-monomial-epoch") {
    return sparseq::MakeBlockMonomialEpochCircuit(
        options.qubits, options.block_bits, options.depth, options.seed);
  }
  if (options.builtin == "monomial-mixing-hybrid") {
    return sparseq::MakeMonomialMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth, options.epochs,
        options.seed);
  }
  if (options.builtin == "monomial-local-mixing-hybrid") {
    return sparseq::MakeMonomialLocalMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth, options.epochs,
        options.active_qubits, options.seed);
  }
  if (options.builtin == "random") {
    return sparseq::MakeRandomCircuit(options.qubits, options.depth,
                                      options.seed);
  }
  throw std::invalid_argument("unknown builtin circuit: " + options.builtin);
}

[[nodiscard]] sparseq::AutoCalibrationModel LoadCalibration(
    const std::filesystem::path& path) {
  if (path.empty()) {
    throw std::invalid_argument("auto backend requires --calibration FILE");
  }
  json_object* parsed = json_object_from_file(path.c_str());
  if (parsed == nullptr) {
    throw std::invalid_argument("cannot parse calibration file: " +
                                path.string());
  }
  JsonOwner root(parsed);
  if (!json_object_is_type(root.get(), json_type_object)) {
    throw std::invalid_argument("calibration root must be an object");
  }
  const std::uint32_t calibration_schema_version =
      RequireJsonUint32(root.get(), "schema_version");
  if (calibration_schema_version != 2U) {
    throw std::invalid_argument(
        calibration_schema_version == 1U
            ? "legacy calibration schema_version 1 is not executable; "
              "regenerate a schema-v2 semantic-bound calibration"
            : "unsupported calibration schema_version");
  }
  if (RequireJsonString(root.get(), "kind") !=
      "sparseq.auto-calibration") {
    throw std::invalid_argument("unsupported calibration artifact kind");
  }

  const std::string sparse_backend =
      RequireJsonString(root.get(), "sparse_backend");
  const std::string dense_backend =
      RequireJsonString(root.get(), "dense_backend");
  json_object* domain = RequireJsonField(root.get(), "domain");
  if (!json_object_is_type(domain, json_type_object)) {
    throw std::invalid_argument("calibration domain must be an object");
  }

  json_object* points = nullptr;
  if (!json_object_object_get_ex(root.get(), "points", &points) ||
      !json_object_is_type(points, json_type_array)) {
    throw std::invalid_argument("calibration file requires a points array");
  }
  sparseq::AutoCalibrationModel model;
  sparseq::AutoCalibrationDomain calibration_domain;
  calibration_domain.precision =
      sparseq::ParsePrecision(RequireJsonString(domain, "precision"));
  calibration_domain.num_qubits = RequireJsonUint32(domain, "qubits");
  calibration_domain.block_bits = RequireJsonUint32(domain, "block_bits");
  calibration_domain.gate_name = RequireJsonString(domain, "gate");
  calibration_domain.target = RequireJsonUint32(domain, "target");
  calibration_domain.sparse_backend = sparse_backend;
  calibration_domain.dense_backend = dense_backend;
  calibration_domain.gate_arity = RequireJsonUint32(domain, "arity");
  calibration_domain.target_signature =
      RequireJsonString(domain, "target_signature");
  calibration_domain.control_count =
      RequireJsonUint32(domain, "control_count");
  calibration_domain.control_signature =
      RequireJsonString(domain, "control_signature");
  calibration_domain.algebra_class =
      RequireJsonString(domain, "algebra_class");
  calibration_domain.gate_semantic_digest =
      RequireJsonString(domain, "gate_semantic_digest");
  calibration_domain.hostname = RequireJsonString(domain, "hostname");
  calibration_domain.power_profile =
      RequireJsonString(domain, "power_profile");
  calibration_domain.timing_scope =
      RequireJsonString(domain, "timing_scope");
  calibration_domain.git_sha = RequireJsonString(domain, "git_sha");
  calibration_domain.version = RequireJsonString(domain, "version");
  calibration_domain.build_flags =
      RequireJsonString(domain, "build_flags");
  const std::uint32_t measured_trace_reserve =
      RequireJsonUint32(domain, "gate_trace_reserve");
  if (measured_trace_reserve == 0U) {
    throw std::invalid_argument(
        "calibration gate_trace_reserve must be positive");
  }
  calibration_domain.gate_trace_preallocated = true;
  calibration_domain.certified_support_fast_path =
      OptionalJsonBool(domain, "certified_support_fast_path");
  calibration_domain.internal_all_active_direct_commit =
      OptionalJsonBool(domain, "internal_all_active_direct_commit");
  calibration_domain.external_all_active_direct_commit =
      OptionalJsonBool(domain, "external_all_active_direct_commit");
  calibration_domain.trace_orbit_activity =
      OptionalJsonBool(domain, "trace_orbit_activity");
  calibration_domain.deferred_monomial_epoch =
      OptionalJsonBool(domain, "deferred_monomial_epoch");
  calibration_domain.affine_phase_compiler =
      OptionalJsonBool(domain, "affine_phase_compiler");
  calibration_domain.block_phase_frame =
      OptionalJsonBool(domain, "block_phase_frame");
  calibration_domain.active_id_orbit_planner =
      OptionalJsonBool(domain, "active_id_orbit_planner");
  calibration_domain.zero_estimator_shadow =
      OptionalJsonBool(domain, "zero_estimator_shadow");
  calibration_domain.max_deferred_monomial_actions =
      OptionalJsonPositiveSize(domain, "max_deferred_monomial_actions");

  if (sparse_backend == "block_sparse_cuda" &&
      dense_backend == "dense_cuda") {
    calibration_domain.device_name = RequireJsonString(domain, "device");
    calibration_domain.compute_capability =
        RequireJsonString(domain, "compute_capability");
    calibration_domain.compiled_cuda_architectures =
        RequireJsonString(domain, "compiled_cuda_architectures");
    calibration_domain.cuda_runtime_version =
        RequireJsonUint32(domain, "cuda_runtime_version");
    calibration_domain.cuda_driver_version =
        RequireJsonUint32(domain, "cuda_driver_version");
    calibration_domain.compiler = RequireJsonString(domain, "compiler");
    calibration_domain.build_type = RequireJsonString(domain, "build_type");
  } else if (sparse_backend == "block_sparse" &&
             dense_backend == "cpu_reference") {
    calibration_domain.compiler = RequireJsonString(domain, "compiler");
    calibration_domain.build_type = RequireJsonString(domain, "build_type");
  } else {
    throw std::invalid_argument(
        "calibration artifact contains an unsupported backend pair");
  }
  model.domain = std::move(calibration_domain);
  const auto size = json_object_array_length(points);
  if (size == 0U) {
    throw std::invalid_argument("calibration points array must not be empty");
  }
  model.points.reserve(size);
  for (std::size_t index = 0; index < size; ++index) {
    json_object* point = json_object_array_get_idx(points, index);
    if (!json_object_is_type(point, json_type_object)) {
      throw std::invalid_argument("calibration point must be an object");
    }
    model.points.push_back(
        {RequireJsonNumber(point, "active_block_ratio"),
         RequireJsonNumber(point, "sparse_gate_ns"),
         RequireJsonNumber(point, "dense_gate_ns")});
  }
  return model;
}

[[nodiscard]] std::unique_ptr<sparseq::Backend> MakeBackend(
    const Options& options) {
  sparseq::BackendConfig config;
  config.precision = options.precision;
  config.block_bits = options.block_bits;
  config.gate_trace_reserve = options.gate_trace_reserve;
  config.trace_nonzero_amplitudes = options.trace_nonzero_amplitudes;
  config.trace_orbit_activity = options.trace_orbit_activity;
  config.enable_certified_support_fast_path = options.certified_support;
  config.enable_internal_all_active_direct_commit =
      options.internal_all_active_direct_commit;
  config.enable_external_all_active_direct_commit =
      options.external_all_active_direct_commit;
  config.enable_deferred_monomial_epoch =
      options.deferred_monomial_epoch;
  config.enable_affine_phase_compiler =
      options.affine_phase_compiler;
  config.enable_block_phase_frame = options.block_phase_frame;
  config.enable_active_id_orbit_planner =
      options.active_id_orbit_planner;
  config.enable_zero_estimator_shadow =
      options.zero_estimator_shadow;
  config.max_deferred_monomial_actions =
      options.max_deferred_actions;
  if (options.backend == "cpu_reference") {
    return std::make_unique<sparseq::DenseBackend>(config);
  }
  if (options.backend == "block_sparse") {
    return std::make_unique<sparseq::BlockSparseBackend>(config);
  }
  if (options.backend == "auto") {
    return std::make_unique<sparseq::AutoBackend>(
        config, LoadCalibration(options.calibration_path));
  }
#ifdef SPARSEQ_HAS_CUDA
  if (options.backend == "dense_cuda") {
    return std::make_unique<sparseq::CudaBackend>(config, false);
  }
  if (options.backend == "block_sparse_cuda") {
    return std::make_unique<sparseq::CudaBackend>(config, true);
  }
  if (options.backend == "auto_cuda") {
    return std::make_unique<sparseq::CudaAutoBackend>(
        config, LoadCalibration(options.calibration_path));
  }
#endif
  if (options.backend == "dense_cuquantum") {
    throw std::invalid_argument(
        "dense_cuquantum is unavailable in this build; use dense_cuda");
  }
  throw std::invalid_argument("unknown or unavailable backend: " +
                              options.backend);
}

[[nodiscard]] std::unique_ptr<sparseq::Backend> MakeVerificationBackend(
    const Options& options) {
  if (options.verification_backend != "cpu_reference"
#ifdef SPARSEQ_HAS_CUDA
      && options.verification_backend != "dense_cuda"
#endif
  ) {
    throw std::invalid_argument(
        "verification backend must be cpu_reference"
#ifdef SPARSEQ_HAS_CUDA
        " or dense_cuda"
#endif
    );
  }
  Options verification_options = options;
  verification_options.backend = options.verification_backend;
  verification_options.calibration_path.clear();
  verification_options.verify_each_gate = false;
  verification_options.verify_final_state = false;
  verification_options.final_state_evidence = false;
  return MakeBackend(verification_options);
}

[[nodiscard]] Accuracy CompareStates(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& reference) {
  if (actual.size() != reference.size()) {
    throw std::logic_error("state comparison size mismatch");
  }
  long double diff_norm = 0.0L;
  long double actual_norm = 0.0L;
  long double reference_norm = 0.0L;
  std::complex<long double> inner{};
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const std::complex<long double> lhs(actual[index].real(),
                                        actual[index].imag());
    const std::complex<long double> rhs(reference[index].real(),
                                        reference[index].imag());
    diff_norm += std::norm(lhs - rhs);
    actual_norm += std::norm(lhs);
    reference_norm += std::norm(rhs);
    inner += std::conj(rhs) * lhs;
  }
  const long double denominator =
      std::max(std::sqrt(reference_norm),
               std::numeric_limits<long double>::min());
  Accuracy accuracy;
  accuracy.relative_l2 =
      static_cast<double>(std::sqrt(diff_norm) / denominator);
  accuracy.norm_drift = static_cast<double>(std::abs(actual_norm - 1.0L));
  if (actual_norm > 0.0L && reference_norm > 0.0L) {
    accuracy.fidelity = static_cast<double>(
        std::norm(inner) / (actual_norm * reference_norm));
  } else {
    accuracy.fidelity = 0.0;
  }
  return accuracy;
}

[[nodiscard]] json_object* TraceJson(const sparseq::GateTrace& trace,
                                     std::uint64_t logical_blocks) {
  if (logical_blocks == 0U || trace.active_blocks > logical_blocks) {
    throw std::logic_error(
        "gate trace active-block count is inconsistent with state geometry");
  }
  const double active_block_ratio =
      static_cast<double>(trace.active_blocks) /
      static_cast<double>(logical_blocks);
  json_object* object = json_object_new_object();
  json_object_object_add(object, "gate_index",
                         json_object_new_uint64(trace.gate_index));
  json_object_object_add(object, "gate_name",
                         json_object_new_string(trace.gate_name.c_str()));
  json_object_object_add(object, "candidate_orbits",
                         json_object_new_uint64(trace.candidate_orbits));
  json_object_object_add(object, "candidate_blocks",
                         json_object_new_uint64(trace.candidate_blocks));
  json_object_object_add(object, "eligible_orbits",
                         json_object_new_uint64(trace.eligible_orbits));
  json_object_object_add(object, "skipped_zero_orbits",
                         json_object_new_uint64(trace.skipped_zero_orbits));
  json_object_object_add(
      object, "input_active_blocks",
      json_object_new_uint64(trace.input_active_blocks));
  json_object_object_add(object, "support_proof",
                         json_object_new_string(
                             sparseq::ToString(trace.support_proof)));
  json_object_object_add(
      object, "orbit_activity_traced",
      json_object_new_boolean(trace.orbit_activity_traced));
  json_object_object_add(
      object, "data_motion",
      json_object_new_string(sparseq::ToString(trace.data_motion)));
  json_object_object_add(object, "payload_stationary",
                         json_object_new_boolean(trace.payload_stationary));
  json_object_object_add(
      object, "payload_traffic_exact",
      json_object_new_boolean(trace.payload_traffic_exact));
  json_object_object_add(
      object, "directory_materialized",
      json_object_new_boolean(trace.directory_materialized));
  json_object_object_add(
      object, "phase_frame_materialized",
      json_object_new_boolean(trace.phase_frame_materialized));
  json_object_object_add(
      object, "finiteness_certificate_scanned",
      json_object_new_boolean(trace.finiteness_certificate_scanned));
  json_object_object_add(
      object, "metadata_program_flushed",
      json_object_new_boolean(trace.metadata_program_flushed));
  json_object_object_add(object, "payload_bytes_read",
                         json_object_new_uint64(trace.payload_bytes_read));
  json_object_object_add(object, "payload_bytes_written",
                         json_object_new_uint64(trace.payload_bytes_written));
  json_object_object_add(object, "metadata_bytes_read",
                         json_object_new_uint64(trace.metadata_bytes_read));
  json_object_object_add(
      object, "metadata_bytes_written",
      json_object_new_uint64(trace.metadata_bytes_written));
  json_object_object_add(
      object, "metadata_epoch_depth",
      json_object_new_uint64(trace.metadata_epoch_depth));
  json_object_object_add(
      object, "metadata_program_actions_pending",
      json_object_new_uint64(trace.metadata_program_actions_pending));
  json_object_object_add(
      object, "metadata_program_actions_flushed",
      json_object_new_uint64(trace.metadata_program_actions_flushed));
  json_object_object_add(
      object, "estimator_authority",
      json_object_new_string(
          sparseq::ToString(trace.estimator_authority)));
  json_object_object_add(
      object, "zero_estimator_prediction_valid",
      json_object_new_boolean(trace.zero_estimator_prediction_valid));
  json_object_object_add(
      object, "zero_estimator_observation_valid",
      json_object_new_boolean(trace.zero_estimator_observation_valid));
  json_object_object_add(
      object, "predicted_candidate_zero_block_ratio",
      trace.zero_estimator_prediction_valid
          ? json_object_new_double(
                trace.predicted_candidate_zero_block_ratio)
          : nullptr);
  json_object_object_add(
      object, "observed_candidate_zero_block_ratio",
      trace.zero_estimator_observation_valid
          ? json_object_new_double(
                trace.observed_candidate_zero_block_ratio)
          : nullptr);
  json_object_object_add(
      object, "estimator_model_maturity",
      trace.zero_estimator_prediction_valid
          ? json_object_new_double(trace.estimator_model_maturity)
          : nullptr);
  json_object_object_add(
      object, "zero_estimator_elapsed_ns",
      json_object_new_double(trace.zero_estimator_elapsed_ns));
  json_object_object_add(
      object, "zero_estimator_observations",
      json_object_new_uint64(trace.zero_estimator_observations));
  json_object_object_add(object, "active_blocks",
                         json_object_new_uint64(trace.active_blocks));
  json_object_object_add(object, "active_block_ratio",
                         json_object_new_double(active_block_ratio));
  json_object_object_add(object, "zero_block_ratio",
                         json_object_new_double(1.0 - active_block_ratio));
  json_object_object_add(
      object, "block_ratio_scope",
      json_object_new_string("all_logical_blocks_in_representation"));
  json_object_object_add(object, "nonzero_amplitudes",
                         json_object_new_uint64(trace.nonzero_amplitudes));
  json_object_object_add(object, "allocated_bytes",
                         json_object_new_uint64(trace.allocated_bytes));
  json_object_object_add(object, "elapsed_ns",
                         json_object_new_double(trace.elapsed_ns));
  return object;
}

void WriteResult(const Options& options, const sparseq::Circuit& circuit,
                 const sparseq::Backend& backend, double elapsed_ns,
                 const std::optional<Accuracy>& accuracy,
                 const std::optional<FinalStateEvidence>& final_state_evidence,
                 const std::string& accuracy_scope,
                 const NumericalBudget& numerical_budget,
                 const PlatformInfo& platform,
                 const std::string& status,
                 const std::optional<std::string>& termination_reason) {
  JsonOwner root(json_object_new_object());
  json_object_object_add(root.get(), "schema_version", json_object_new_int(1));
  json_object_object_add(root.get(), "record_type",
                         json_object_new_string("run"));
  json_object_object_add(root.get(), "benchmark",
                         json_object_new_string(
                             options.circuit_path.empty()
                                 ? options.builtin.c_str()
                                 : "file"));
  const std::string backend_name(backend.name());
  json_object_object_add(root.get(), "backend",
                         json_object_new_string(backend_name.c_str()));
  json_object_object_add(root.get(), "precision",
                         json_object_new_string(sparseq::ToString(
                             backend.precision())));
  json_object_object_add(root.get(), "qubits",
                         json_object_new_int64(circuit.num_qubits));
  json_object_object_add(root.get(), "block_bits",
                         json_object_new_int64(options.block_bits));
  json_object_object_add(root.get(), "requested_depth",
                         json_object_new_int64(options.depth));
  json_object_object_add(root.get(), "requested_active_qubits",
                         json_object_new_int64(options.active_qubits));
  json_object_object_add(root.get(), "requested_epochs",
                         json_object_new_int64(options.epochs));
  json_object_object_add(
      root.get(), "gate_trace_reserve",
      json_object_new_uint64(options.gate_trace_reserve));
  json_object_object_add(
      root.get(), "trace_orbit_activity",
      json_object_new_boolean(options.trace_orbit_activity));
  json_object_object_add(
      root.get(), "certified_support_fast_path",
      json_object_new_boolean(options.certified_support));
  json_object_object_add(
      root.get(), "internal_all_active_direct_commit",
      json_object_new_boolean(options.internal_all_active_direct_commit));
  json_object_object_add(
      root.get(), "external_all_active_direct_commit",
      json_object_new_boolean(options.external_all_active_direct_commit));
  json_object_object_add(
      root.get(), "deferred_monomial_epoch",
      json_object_new_boolean(options.deferred_monomial_epoch));
  json_object_object_add(
      root.get(), "affine_phase_compiler",
      json_object_new_boolean(options.affine_phase_compiler));
  json_object_object_add(
      root.get(), "block_phase_frame",
      json_object_new_boolean(options.block_phase_frame));
  json_object_object_add(
      root.get(), "active_id_orbit_planner",
      json_object_new_boolean(options.active_id_orbit_planner));
  json_object_object_add(
      root.get(), "zero_estimator_shadow",
      json_object_new_boolean(options.zero_estimator_shadow));
  json_object_object_add(
      root.get(), "max_deferred_monomial_actions",
      json_object_new_uint64(options.max_deferred_actions));
  json_object_object_add(root.get(), "seed",
                         json_object_new_uint64(circuit.seed));
  json_object_object_add(root.get(), "circuit_digest",
                         json_object_new_string(
                             sparseq::CircuitDigest(circuit).c_str()));
  const std::string circuit_semantic_digest =
      CircuitSemanticDigest(circuit);
  json_object_object_add(
      root.get(), "circuit_semantic_digest",
      json_object_new_string(circuit_semantic_digest.c_str()));
  json_object_object_add(root.get(), "git_sha",
                         json_object_new_string(SPARSEQ_GIT_SHA));
  json_object_object_add(root.get(), "version",
                         json_object_new_string(SPARSEQ_VERSION));
  std::array<char, 256> hostname_buffer{};
  std::string hostname;
  if (gethostname(hostname_buffer.data(), hostname_buffer.size() - 1U) == 0) {
    hostname = hostname_buffer.data();
  } else {
    hostname = "unknown";
  }
  json_object_object_add(root.get(), "hostname",
                         json_object_new_string(hostname.c_str()));
  json_object_object_add(root.get(), "platform",
                         json_object_new_string(platform.name.c_str()));
  json_object_object_add(root.get(), "platform_digest",
                         json_object_new_string(platform.digest.c_str()));
  if (options.calibration_path.empty()) {
    json_object_object_add(root.get(), "calibration_digest", nullptr);
  } else {
    const std::string calibration_digest =
        DigestFile(options.calibration_path, "calibration artifact");
    json_object_object_add(
        root.get(), "calibration_digest",
        json_object_new_string(calibration_digest.c_str()));
  }
  json_object_object_add(root.get(), "timing_scope",
                         json_object_new_string(
                             accuracy_scope ==
                                     "per_gate_cpu_dense_differential"
                                 ? "backend gate application plus CPU per-gate differential verification and explicit backend finalization"
                                 : (accuracy_scope.rfind(
                                            "final_state_", 0U) == 0U
                                        ? "backend and verification-backend gate application loops plus explicit finalization; final exports, digest, and comparison excluded"
                                        : "backend gate application loop plus explicit backend finalization; final validation excluded")));
  const std::string build_flags =
      "C++20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror;"
      "core_fingerprint=" SPARSEQ_CORE_BUILD_FINGERPRINT ";"
      "cuda_fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
  json_object_object_add(root.get(), "build_flags",
                         json_object_new_string(build_flags.c_str()));
#ifdef SPARSEQ_HAS_CUDA
  json_object_object_add(root.get(), "compiled_cuda_architectures",
                         json_object_new_string(
                             SPARSEQ_CUDA_ARCHITECTURES));
  int cuda_runtime_version = 0;
  int cuda_driver_version = 0;
  const cudaError_t runtime_status =
      cudaRuntimeGetVersion(&cuda_runtime_version);
  const cudaError_t driver_status = cudaDriverGetVersion(&cuda_driver_version);
  json_object_object_add(
      root.get(), "cuda_runtime_version",
      json_object_new_int(runtime_status == cudaSuccess ? cuda_runtime_version
                                                        : 0));
  json_object_object_add(
      root.get(), "cuda_driver_version",
      json_object_new_int(driver_status == cudaSuccess ? cuda_driver_version
                                                       : 0));
  int device = 0;
  cudaDeviceProp device_properties{};
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&device_properties, device) == cudaSuccess) {
    json_object_object_add(root.get(), "gpu_name",
                           json_object_new_string(device_properties.name));
    json_object_object_add(root.get(), "gpu_compute_capability",
                           json_object_new_string(
                               (std::to_string(device_properties.major) + "." +
                                std::to_string(device_properties.minor))
                                   .c_str()));
    json_object_object_add(
        root.get(), "gpu_global_memory_bytes",
        json_object_new_uint64(
            static_cast<std::uint64_t>(device_properties.totalGlobalMem)));
  }
#endif
  json_object_object_add(root.get(), "elapsed_ns",
                         json_object_new_double(elapsed_ns));
  json_object_object_add(root.get(), "accuracy_scope",
                         json_object_new_string(accuracy_scope.c_str()));
  json_object_object_add(root.get(), "numerical_contract",
                         json_object_new_string(
                             options.numerical_contract.c_str()));
  json_object_object_add(root.get(), "relative_l2_tolerance",
                         json_object_new_double(
                             numerical_budget.relative_l2_tolerance));
  json_object_object_add(root.get(), "norm_drift_tolerance",
                         json_object_new_double(
                             numerical_budget.norm_drift_tolerance));
  json_object_object_add(root.get(), "accuracy_validated",
                         json_object_new_boolean(accuracy.has_value()));
  if (accuracy.has_value()) {
    json_object_object_add(root.get(), "relative_l2",
                           json_object_new_double(accuracy->relative_l2));
    json_object_object_add(root.get(), "norm_drift",
                           json_object_new_double(accuracy->norm_drift));
    json_object_object_add(root.get(), "fidelity",
                           json_object_new_double(accuracy->fidelity));
  } else {
    json_object_object_add(root.get(), "relative_l2", nullptr);
    json_object_object_add(root.get(), "norm_drift", nullptr);
    json_object_object_add(root.get(), "fidelity", nullptr);
  }
  json_object_object_add(root.get(), "status",
                         json_object_new_string(status.c_str()));
  json_object_object_add(
      root.get(), "termination_reason",
      termination_reason.has_value()
          ? json_object_new_string(termination_reason->c_str())
          : nullptr);
  json_object_object_add(root.get(), "verified_each_gate",
                         json_object_new_boolean(
                             accuracy_scope ==
                             "per_gate_cpu_dense_differential"));
  json_object_object_add(
      root.get(), "verified_final_state",
      json_object_new_boolean(accuracy_scope.rfind("final_state_", 0U) == 0U));
  json_object_object_add(
      root.get(), "final_state_verification_requested",
      json_object_new_boolean(options.verify_final_state));
  json_object_object_add(
      root.get(), "verification_backend",
      (options.verify_each_gate || options.verify_final_state)
          ? json_object_new_string(
                (options.verify_each_gate ? "cpu_reference"
                                         : options.verification_backend)
                    .c_str())
          : nullptr);
  json_object_object_add(root.get(), "verification_requested",
                         json_object_new_boolean(options.verify_each_gate ||
                                                 options.verify_final_state));
  json_object_object_add(
      root.get(), "final_state_evidence_requested",
      json_object_new_boolean(options.final_state_evidence));
  json_object_object_add(
      root.get(), "final_state_evidence_scope",
      json_object_new_string(
          final_state_evidence.has_value()
              ? "post_timer_backend_export_and_host_digest"
              : (options.final_state_evidence ? "requested_but_unavailable"
                                              : "not_requested")));
  json_object_object_add(
      root.get(), "final_state_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->final_state_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over domain-separated amplitude count and ordered "
                "IEEE-754 binary64 real/imaginary bit patterns")
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_semantic_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->final_state_semantic_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_semantic_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over final-state bits with +0 and -0 canonicalized; "
                "no numerical tolerance")
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_digest",
      final_state_evidence.has_value()
          ? json_object_new_string(
                final_state_evidence->exact_support_digest.c_str())
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_digest_method",
      final_state_evidence.has_value()
          ? json_object_new_string(
                "sha256 over ordered basis indices whose real or imaginary "
                "component compares unequal to exact zero; signed zero is "
                "zero and NaN/Inf is active")
          : nullptr);
  json_object_object_add(
      root.get(), "exact_support_amplitudes",
      final_state_evidence.has_value()
          ? json_object_new_uint64(
                final_state_evidence->exact_support_amplitudes)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_finite",
      final_state_evidence.has_value()
          ? json_object_new_boolean(final_state_evidence->finite)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_amplitudes",
      final_state_evidence.has_value()
          ? json_object_new_uint64(final_state_evidence->state_amplitudes)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_export_elapsed_ns",
      final_state_evidence.has_value()
          ? json_object_new_double(final_state_evidence->export_elapsed_ns)
          : nullptr);
  json_object_object_add(
      root.get(), "final_state_digest_elapsed_ns",
      final_state_evidence.has_value()
          ? json_object_new_double(final_state_evidence->digest_elapsed_ns)
          : nullptr);
  // A final dense export can prove exact-support equality for this concrete
  // replay, but it cannot attribute a missing value to a structural pruning
  // decision. Keep the counter explicitly unmeasured until the backend
  // exposes a certificate-level event counter.
  json_object_object_add(root.get(), "structural_false_zero_events", nullptr);
  json_object_object_add(
      root.get(), "structural_false_zero_measurement",
      json_object_new_string("not_measured_by_final_state_export"));
  json_object_object_add(
      root.get(), "trace_nonzero_amplitudes",
      json_object_new_boolean(options.trace_nonzero_amplitudes));
  const auto& stats = backend.stats();
  std::uint64_t zero_estimator_predictions = 0U;
  std::uint64_t zero_estimator_observations = 0U;
  double zero_estimator_elapsed_ns = 0.0;
  double zero_estimator_absolute_error = 0.0;
  double zero_estimator_squared_error = 0.0;
  for (const sparseq::GateTrace& trace : stats.gate_traces) {
    zero_estimator_elapsed_ns += trace.zero_estimator_elapsed_ns;
    if (trace.zero_estimator_prediction_valid) {
      ++zero_estimator_predictions;
    }
    if (trace.zero_estimator_observation_valid) {
      ++zero_estimator_observations;
      const double error =
          trace.predicted_candidate_zero_block_ratio -
          trace.observed_candidate_zero_block_ratio;
      zero_estimator_absolute_error += std::abs(error);
      zero_estimator_squared_error += error * error;
    }
  }
  json_object_object_add(
      root.get(), "zero_estimator_evaluation_scope",
      json_object_new_string(
          zero_estimator_predictions != 0U
              ? "online_prequential_prediction_before_exact_observation"
              : (options.zero_estimator_shadow
                     ? "enabled_but_no_supported_predictions"
                     : "disabled")));
  json_object_object_add(
      root.get(), "zero_estimator_predictions",
      json_object_new_uint64(zero_estimator_predictions));
  json_object_object_add(
      root.get(), "zero_estimator_observations",
      json_object_new_uint64(zero_estimator_observations));
  json_object_object_add(
      root.get(), "zero_estimator_total_elapsed_ns",
      json_object_new_double(zero_estimator_elapsed_ns));
  json_object_object_add(
      root.get(), "zero_estimator_prequential_mae",
      zero_estimator_observations == 0U
          ? nullptr
          : json_object_new_double(
                zero_estimator_absolute_error /
                static_cast<double>(zero_estimator_observations)));
  json_object_object_add(
      root.get(), "zero_estimator_prequential_rmse",
      zero_estimator_observations == 0U
          ? nullptr
          : json_object_new_double(std::sqrt(
                zero_estimator_squared_error /
                static_cast<double>(zero_estimator_observations))));
  json_object_object_add(root.get(), "gates_applied",
                         json_object_new_uint64(stats.gates_applied));
  json_object_object_add(
      root.get(), "backend_timed_region_scope",
      json_object_new_string(
          "backend_gate_or_cuda_event_regions_exclude_zero_estimator_host_shadow"));
  json_object_object_add(root.get(), "backend_timed_region_ns",
                         json_object_new_double(stats.total_elapsed_ns));
  json_object_object_add(
      root.get(), "finalization_elapsed_ns",
      json_object_new_double(stats.finalization_elapsed_ns));
  json_object_object_add(
      root.get(), "finalization_actions",
      json_object_new_uint64(stats.finalization_actions));
  json_object_object_add(
      root.get(), "finalization_metadata_bytes_read",
      json_object_new_uint64(
          stats.finalization_metadata_bytes_read));
  json_object_object_add(
      root.get(), "finalization_metadata_bytes_written",
      json_object_new_uint64(
          stats.finalization_metadata_bytes_written));
  json_object_object_add(root.get(), "peak_allocated_bytes",
                         json_object_new_uint64(stats.peak_allocated_bytes));
  json_object_object_add(root.get(), "representation_conversions",
                         json_object_new_uint64(
                             stats.representation_conversions));
  if (const auto* automatic =
          dynamic_cast<const sparseq::AutoBackend*>(&backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "conversion_disabled",
        json_object_new_boolean(automatic->conversion_disabled()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(conversion_disable_reason.c_str()));
  }
#ifdef SPARSEQ_HAS_CUDA
  if (const auto* automatic =
          dynamic_cast<const sparseq::CudaAutoBackend*>(&backend);
      automatic != nullptr) {
    json_object_object_add(
        root.get(), "conversion_elapsed_ns",
        json_object_new_double(automatic->conversion_elapsed_ns()));
    json_object_object_add(
        root.get(), "conversion_host_staging_bytes",
        json_object_new_uint64(
            automatic->conversion_host_staging_bytes()));
    json_object_object_add(
        root.get(), "conversion_transfer_bytes",
        json_object_new_uint64(automatic->conversion_transfer_bytes()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_export_cap",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_export_cap()));
    json_object_object_add(
        root.get(), "conversion_disabled_due_to_failure",
        json_object_new_boolean(
            automatic->conversion_disabled_due_to_failure()));
    json_object_object_add(
        root.get(), "conversion_disable_events",
        json_object_new_uint64(automatic->conversion_disable_events()));
    const std::string conversion_disable_reason(
        automatic->conversion_disabled_reason());
    json_object_object_add(
        root.get(), "conversion_disabled_reason",
        conversion_disable_reason.empty()
            ? nullptr
            : json_object_new_string(conversion_disable_reason.c_str()));
  }
#endif
  json_object* traces = json_object_new_array_ext(
      JsonArrayCapacity(stats.gate_traces.size()));
  const std::uint32_t effective_block_bits =
      std::min(options.block_bits, circuit.num_qubits);
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (circuit.num_qubits - effective_block_bits);
  for (const auto& trace : stats.gate_traces) {
    json_object_array_add(traces, TraceJson(trace, logical_blocks));
  }
  json_object_object_add(root.get(), "gate_traces", traces);
  json_object_object_add(root.get(), "storage_read_bytes",
                         json_object_new_uint64(0));
  json_object_object_add(root.get(), "storage_write_bytes",
                         json_object_new_uint64(0));
  json_object_object_add(root.get(), "mpi_bytes",
                         json_object_new_uint64(0));
  json_object_object_add(root.get(), "cuquantum_version", nullptr);
  json_object_object_add(root.get(), "mpi_version", nullptr);

  const char* encoded =
      json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PLAIN);
  if (options.output_path == "-") {
    std::cout << encoded << '\n';
    return;
  }
  const auto parent = options.output_path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent);
  }
  std::ofstream output(options.output_path, std::ios::app);
  if (!output) {
    throw std::runtime_error("cannot open result file: " +
                             options.output_path.string());
  }
  output << encoded << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("cannot write result file: " +
                             options.output_path.string());
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::optional<Options> options;
  std::optional<PlatformInfo> platform;
  std::optional<sparseq::Circuit> circuit;
  std::unique_ptr<sparseq::Backend> backend;
  std::optional<std::chrono::steady_clock::time_point> execution_start;
  NumericalBudget numerical_budget{};
  try {
    options = ParseArguments(argc, argv);
    platform = LoadPlatform(options->platform_path);
    circuit = SelectCircuit(*options);
    options->block_bits =
        std::min(options->block_bits, circuit->num_qubits);
    // Reserve the complete trace before initialization so allocations cannot
    // contaminate Backend::ApplyGate timing or invalidate calibrated policy.
    options->gate_trace_reserve = circuit->gates.size();
    numerical_budget = MakeNumericalBudget(*options, circuit->gates.size());
    backend = MakeBackend(*options);
    backend->Initialize(circuit->num_qubits);

    sparseq::BackendConfig reference_config;
    reference_config.precision = options->precision;
    reference_config.max_export_amplitudes = std::uint64_t{1} << 24;
    reference_config.gate_trace_reserve = options->gate_trace_reserve;
    reference_config.trace_nonzero_amplitudes =
        options->trace_nonzero_amplitudes;
    std::unique_ptr<sparseq::Backend> reference;
    if (options->verify_each_gate && backend->name() != "cpu_reference") {
      if (circuit->num_qubits > 24) {
        throw std::invalid_argument(
            "per-gate verification is limited to 24 qubits; pass "
            "--no-verify-each-gate for larger runs");
      }
      reference = std::make_unique<sparseq::DenseBackend>(reference_config);
      reference->Initialize(circuit->num_qubits);
    } else if (options->verify_final_state) {
      reference = MakeVerificationBackend(*options);
      reference->Initialize(circuit->num_qubits);
    }

    Accuracy worst_accuracy;
    std::optional<Accuracy> measured_accuracy;
    std::string accuracy_scope = "not_computed";
    const double tolerance = numerical_budget.relative_l2_tolerance;
    execution_start = std::chrono::steady_clock::now();
    for (const auto& gate : circuit->gates) {
      backend->ApplyGate(gate);
      if (reference) {
        reference->ApplyGate(gate);
        if (options->verify_each_gate) {
          const Accuracy current =
              CompareStates(backend->ExportState(), reference->ExportState());
          worst_accuracy.relative_l2 =
              std::max(worst_accuracy.relative_l2, current.relative_l2);
          worst_accuracy.norm_drift =
              std::max(worst_accuracy.norm_drift, current.norm_drift);
          worst_accuracy.fidelity =
              std::min(worst_accuracy.fidelity, current.fidelity);
          if (!std::isfinite(current.relative_l2) ||
              !std::isfinite(current.norm_drift) ||
              !std::isfinite(current.fidelity) ||
              current.relative_l2 > tolerance ||
              current.norm_drift > numerical_budget.norm_drift_tolerance ||
              current.fidelity < 1.0 - (10.0 * tolerance)) {
            throw std::runtime_error(AccuracyFailureMessage(
                "per-gate differential", current,
                numerical_budget.norm_drift_tolerance));
          }
        }
      }
    }
    // A successful run may not leave logical gate work hidden in a host-side
    // queue. Include the backend's explicit materialization boundary in the
    // reported end-to-end execution interval.
    backend->Finalize();
    if (reference) {
      reference->Finalize();
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ns = std::chrono::duration<double, std::nano>(
                                  end - *execution_start)
                                  .count();
    if (options->verify_each_gate && reference) {
      measured_accuracy = worst_accuracy;
      accuracy_scope = "per_gate_cpu_dense_differential";
    } else if (options->verify_final_state && reference) {
      const Accuracy current =
          CompareStates(backend->ExportState(), reference->ExportState());
      if (!std::isfinite(current.relative_l2) ||
          !std::isfinite(current.norm_drift) ||
          !std::isfinite(current.fidelity) ||
          current.relative_l2 > tolerance ||
          current.norm_drift > numerical_budget.norm_drift_tolerance ||
          current.fidelity < 1.0 - (10.0 * tolerance)) {
        throw std::runtime_error(AccuracyFailureMessage(
            "final-state differential", current,
            numerical_budget.norm_drift_tolerance));
      }
      measured_accuracy = current;
      accuracy_scope =
          "final_state_" + options->verification_backend + "_differential";
    } else if (options->verify_each_gate) {
      const auto state = backend->ExportState();
      measured_accuracy = CompareStates(state, state);
      accuracy_scope = "final_norm_only";
      if (!std::isfinite(measured_accuracy->norm_drift) ||
          measured_accuracy->norm_drift > numerical_budget.norm_drift_tolerance) {
        throw std::runtime_error(AccuracyFailureMessage(
            "final-state normalization", *measured_accuracy,
            numerical_budget.norm_drift_tolerance));
      }
    }
    std::optional<FinalStateEvidence> final_state_evidence;
    if (options->final_state_evidence) {
      final_state_evidence = CollectFinalStateEvidence(*backend);
    }
    WriteResult(*options, *circuit, *backend, elapsed_ns, measured_accuracy,
                final_state_evidence, accuracy_scope, numerical_budget,
                *platform, "PASS",
                std::nullopt);
  } catch (const std::exception& error) {
    std::cerr << "sparseq-run: " << error.what() << '\n';
    if (options.has_value() && platform.has_value() && circuit.has_value() &&
        backend != nullptr) {
      const double elapsed_ns = execution_start.has_value()
                                    ? std::chrono::duration<double, std::nano>(
                                          std::chrono::steady_clock::now() -
                                          *execution_start)
                                          .count()
                                    : 0.0;
      try {
        WriteResult(*options, *circuit, *backend, elapsed_ns, std::nullopt,
                    std::nullopt, "failed_before_accuracy_validation",
                    numerical_budget, *platform, "FAIL",
                    std::string{"exception"});
      } catch (const std::exception& write_error) {
        std::cerr << "sparseq-run: could not record failure: "
                  << write_error.what() << '\n';
      }
    }
    return 1;
  }
  return 0;
}
