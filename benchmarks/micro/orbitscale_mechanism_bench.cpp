#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/orbit_evidence.hpp"
#include "sparseq/orbit_policy.hpp"
#include "sparseq/orbitscale_adaptive_backend.hpp"
#include "sparseq/types.hpp"
#include "sparseq/virtual_rank_backend.hpp"
#include "sparseq/workloads.hpp"

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT
#define SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

namespace {

namespace os = sparseq::orbitscale;

using Clock = std::chrono::steady_clock;

constexpr std::string_view kSchemaName =
    "sparseq.orbitscale.mechanism_bench.v1";
constexpr std::uint32_t kSchemaVersion = 1U;
constexpr std::size_t kMinimumWarmups = 5U;
constexpr std::size_t kMinimumRepetitions = 10U;
constexpr std::size_t kMaximumRepetitions = 10000U;
constexpr std::uint32_t kMaximumQubits = 20U;
constexpr std::uint32_t kMaximumDepth = 65536U;
constexpr std::uint64_t kMaximumOutputRecords = 1000000U;
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

constexpr std::array<sparseq::OrbitPolicyMode, 6U> kPolicyModes{
    sparseq::OrbitPolicyMode::kDenseStaticRangePartition,
    sparseq::OrbitPolicyMode::kStaticSparseOwner,
    sparseq::OrbitPolicyMode::kFullReplicaSparse,
    sparseq::OrbitPolicyMode::kTopologyBlindActiveRouting,
    sparseq::OrbitPolicyMode::kCertifiedOrbitOwnership,
    sparseq::OrbitPolicyMode::kSparseToDenseFallback,
};

enum class AdaptiveControllerProfile : std::uint8_t {
  kDefault,
  kForceImmediateFallback,
};

struct Options {
  std::string workload{"hadamard-rich"};
  std::uint32_t qubits{6U};
  std::uint32_t depth{6U};
  std::uint64_t seed{41U};
  sparseq::Precision precision{sparseq::Precision::kFp64};
  std::uint32_t block_bits{2U};
  std::uint32_t ranks{4U};
  std::size_t controller_horizon{2U};
  std::size_t warmups{kMinimumWarmups};
  std::size_t repetitions{kMinimumRepetitions};
  AdaptiveControllerProfile adaptive_profile{
      AdaptiveControllerProfile::kDefault};
  bool require_fallback{true};
  std::string power_profile{"UNSPECIFIED"};
  bool help{false};
  bool describe_schema{false};
};

struct ErrorMetrics {
  double relative_l2{};
  double maximum_absolute_error{};
  double squared_fidelity{1.0};
  std::uint64_t support_mismatch_count{};
  bool pass{true};
};

struct Manifest {
  std::string circuit_digest;
  std::string config_digest;
  std::string run_digest;
  std::uint64_t state_amplitudes{};
  std::uint64_t logical_block_count{};
  std::uint64_t native_block_bytes{};
  std::size_t circuit_gate_count{};
};

struct VirtualEpochRecord {
  std::size_t sample_index{};
  std::uint64_t epoch_index{};
  std::uint64_t input_generation{};
  std::uint64_t output_generation{};
  std::string gate_name;
  std::string gate_semantic_digest;
  sparseq::GateSemanticClass semantic_class{
      sparseq::GateSemanticClass::kGenericFallback};
  std::uint64_t input_active_blocks{};
  std::uint64_t output_active_blocks{};
  std::uint64_t complete_orbit_count{};
  std::uint64_t routed_state_bytes{};
  std::uint64_t message_count{};
  std::uint64_t epoch_wall_time_ns{};
  std::uint64_t exact_orbit_kernel_sum_ns{};
  std::uint64_t residual_local_ownership_directory_protocol_time_ns{};
  std::uint64_t committed_directory_snapshot_time_ns{};
  std::uint64_t committed_directory_entry_count{};
  std::uint64_t committed_view_validation_time_ns{};
  bool timing_decomposition_pass{};
  bool committed_view_valid{};
  std::uint64_t fault_detection_count{};
  std::uint64_t semantic_violation_count{};
  std::string final_state_checksum;
  ErrorMetrics exactness;
};

struct PolicyReplayRecord {
  std::size_t sample_index{};
  sparseq::OrbitPolicyMode policy{
      sparseq::OrbitPolicyMode::kDenseStaticRangePartition};
  std::uint64_t replay_wall_time_ns{};
  std::uint64_t replay_epoch_count{};
  std::uint64_t routed_bytes{};
  std::uint64_t messages{};
  std::uint64_t migration_bytes{};
  std::uint64_t replica_bytes{};
  std::uint64_t metadata_bytes{};
  std::uint64_t sparse_to_dense_conversion_bytes{};
  std::uint64_t total_charged_bytes{};
  std::string semantic_trace_digest;
  std::string policy_digest;
  std::string replay_digest;
  std::string result_checksum;
  std::uint64_t semantic_violation_count{};
  ErrorMetrics exactness;
};

struct AdaptiveLifecycleRecord {
  std::size_t sample_index{};
  std::uint64_t attempt_index{};
  std::uint64_t gate_index{};
  std::string gate_name;
  std::string gate_semantic_digest;
  std::string controller_model_digest;
  std::string decision_digest;
  os::OrbitScaleRepresentation representation_before{
      os::OrbitScaleRepresentation::kCertifiedSparse};
  os::OrbitScaleRepresentation representation_after{
      os::OrbitScaleRepresentation::kCertifiedSparse};
  os::OrbitScaleControllerChoice choice{
      os::OrbitScaleControllerChoice::kStaySparse};
  os::OrbitScaleControllerReason reason{
      os::OrbitScaleControllerReason::kSparseCostNotHigher};
  std::uint64_t active_blocks{};
  std::uint64_t logical_blocks{};
  std::uint64_t support_density_numerator{};
  std::uint64_t support_density_denominator{};
  std::uint64_t live_orbits{};
  std::uint64_t complete_orbit_members{};
  std::uint64_t block_members_per_orbit{};
  std::uint64_t cross_owner_members{};
  std::uint64_t cross_owner_ratio_numerator{};
  std::uint64_t cross_owner_ratio_denominator{};
  std::uint64_t predicted_sparse_gate_cost{};
  std::uint64_t predicted_dense_gate_cost{};
  std::uint64_t predicted_conversion_cost{};
  std::uint64_t predicted_dense_total_cost{};
  std::uint64_t predicted_densification_savings{};
  std::uint64_t gate_wall_time_ns{};
  std::uint64_t controller_time_ns{};
  std::uint64_t conversion_time_ns{};
  std::uint64_t residual_gate_execution_time_ns{};
  bool timing_decomposition_pass{};
  bool fallback_gate{};
  bool conversion_attempted{};
  bool conversion_succeeded{};
  os::OrbitScaleConversionFailure conversion_failure{
      os::OrbitScaleConversionFailure::kNone};
  std::uint64_t frozen_sparse_generation{};
  std::string frozen_sparse_semantic_digest;
  std::uint64_t conversion_bytes{};
  std::uint64_t sparse_resident_bytes{};
  std::uint64_t dense_resident_bytes{};
  std::uint64_t conversion_staging_bytes{};
  std::uint64_t simultaneous_sparse_dense_resident_bytes{};
  std::uint64_t conversion_process_peak_bytes{};
  std::uint64_t workload_successful_conversions{};
  bool workload_final_representation_dense{};
  std::uint64_t semantic_violation_count{};
  std::string final_state_checksum;
  ErrorMetrics exactness;
};

using Record =
    std::variant<VirtualEpochRecord, PolicyReplayRecord,
                 AdaptiveLifecycleRecord>;

class StableHasher {
 public:
  void AddUint64(std::uint64_t value) noexcept {
    for (std::size_t byte = 0U; byte < 8U; ++byte) {
      hash_ ^= static_cast<unsigned char>(value & 0xffU);
      hash_ *= kFnvPrime;
      value >>= 8U;
    }
  }

  void AddString(std::string_view value) {
    AddUint64(static_cast<std::uint64_t>(value.size()));
    for (const unsigned char byte : value) {
      hash_ ^= byte;
      hash_ *= kFnvPrime;
    }
  }

  [[nodiscard]] std::uint64_t value() const noexcept {
    return hash_;
  }

  [[nodiscard]] std::string Finish(std::string_view prefix) const {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << prefix << std::hex << std::setfill('0') << std::setw(16)
           << hash_;
    return output.str();
  }

 private:
  std::uint64_t hash_{kFnvOffsetBasis};
};

class JsonObject {
 public:
  JsonObject() { output_ << '{'; }

  void String(std::string_view key, std::string_view value) {
    Key(key);
    output_ << '"' << Escape(value) << '"';
  }

  void Uint64(std::string_view key, std::uint64_t value) {
    Key(key);
    output_ << value;
  }

  void Size(std::string_view key, std::size_t value) {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
      if (value >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max())) {
        throw std::overflow_error(std::string(key) + " exceeds uint64");
      }
    }
    Uint64(key, static_cast<std::uint64_t>(value));
  }

  void Bool(std::string_view key, bool value) {
    Key(key);
    output_ << (value ? "true" : "false");
  }

  void Double(std::string_view key, double value) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(
          std::string(key) + " cannot serialize NaN or infinity");
    }
    Key(key);
    output_ << std::setprecision(
                   std::numeric_limits<double>::max_digits10)
            << value;
  }

  [[nodiscard]] std::string Finish() {
    output_ << '}';
    return output_.str();
  }

 private:
  static std::string Escape(std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string escaped;
    escaped.reserve(value.size());
    for (const unsigned char byte : value) {
      switch (byte) {
        case '"':
          escaped.append("\\\"");
          break;
        case '\\':
          escaped.append("\\\\");
          break;
        case '\b':
          escaped.append("\\b");
          break;
        case '\f':
          escaped.append("\\f");
          break;
        case '\n':
          escaped.append("\\n");
          break;
        case '\r':
          escaped.append("\\r");
          break;
        case '\t':
          escaped.append("\\t");
          break;
        default:
          if (byte < 0x20U || byte >= 0x80U) {
            escaped.append("\\u00");
            escaped.push_back(kHex[(byte >> 4U) & 0x0fU]);
            escaped.push_back(kHex[byte & 0x0fU]);
          } else {
            escaped.push_back(static_cast<char>(byte));
          }
          break;
      }
    }
    return escaped;
  }

  void Key(std::string_view key) {
    if (!first_) {
      output_ << ',';
    }
    first_ = false;
    output_ << '"' << Escape(key) << "\":";
  }

  bool first_{true};
  std::ostringstream output_;
};

[[nodiscard]] std::uint64_t CheckedAdd(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(
    std::uint64_t left, std::uint64_t right,
    std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t PowerOfTwo(
    std::uint32_t exponent, std::string_view field) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return std::uint64_t{1} << exponent;
}

[[nodiscard]] std::uint64_t SizeToUint64(
    std::size_t value, std::string_view field) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(std::string(field) + " overflow");
    }
  }
  return static_cast<std::uint64_t>(value);
}

[[nodiscard]] std::uint64_t ElapsedNanoseconds(
    Clock::time_point begin, Clock::time_point end) {
  const auto count =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin)
          .count();
  if (count < 0) {
    throw std::logic_error("steady clock moved backwards");
  }
  return static_cast<std::uint64_t>(count);
}

template <typename Unsigned>
[[nodiscard]] Unsigned ParseUnsigned(
    std::string_view value, std::string_view option) {
  static_assert(std::is_unsigned_v<Unsigned>);
  if (value.empty()) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  Unsigned parsed{};
  const char* const begin = value.data();
  const char* const end = begin + value.size();
  const auto [position, error] =
      std::from_chars(begin, end, parsed);
  if (error != std::errc{} || position != end) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  return parsed;
}

[[nodiscard]] std::string_view RequireValue(
    int argc, char** argv, int* index, std::string_view option) {
  if (*index + 1 >= argc) {
    throw std::invalid_argument(std::string(option) +
                                " requires a value");
  }
  ++(*index);
  return argv[*index];
}

[[nodiscard]] std::string_view ToString(
    AdaptiveControllerProfile profile) noexcept {
  switch (profile) {
    case AdaptiveControllerProfile::kDefault:
      return "default_cost_model";
    case AdaptiveControllerProfile::kForceImmediateFallback:
      return "force_immediate_fallback_microbenchmark";
  }
  return "invalid";
}

[[nodiscard]] Options ParseOptions(int argc, char** argv) {
  Options options;
  std::set<std::string> supplied;
  const auto mark_once = [&supplied](std::string key) {
    if (!supplied.insert(key).second) {
      throw std::invalid_argument("duplicate option: " + key);
    }
  };

  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--help" || option == "-h") {
      mark_once("help");
      options.help = true;
    } else if (option == "--describe-schema") {
      mark_once("describe-schema");
      options.describe_schema = true;
    } else if (option == "--workload") {
      mark_once("workload");
      options.workload = RequireValue(argc, argv, &index, option);
    } else if (option == "--qubits") {
      mark_once("qubits");
      options.qubits = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--depth") {
      mark_once("depth");
      options.depth = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--seed") {
      mark_once("seed");
      options.seed = ParseUnsigned<std::uint64_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--precision") {
      mark_once("precision");
      options.precision = sparseq::ParsePrecision(
          std::string(RequireValue(argc, argv, &index, option)));
    } else if (option == "--block-bits") {
      mark_once("block-bits");
      options.block_bits = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--ranks") {
      mark_once("ranks");
      options.ranks = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--controller-horizon") {
      mark_once("controller-horizon");
      options.controller_horizon = ParseUnsigned<std::size_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--warmups" || option == "--warmup") {
      mark_once("warmups");
      options.warmups = ParseUnsigned<std::size_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--repetitions" ||
               option == "--iterations") {
      mark_once("repetitions");
      options.repetitions = ParseUnsigned<std::size_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--adaptive-controller") {
      mark_once("adaptive-controller");
      const std::string_view value =
          RequireValue(argc, argv, &index, option);
      if (value == "default") {
        options.adaptive_profile =
            AdaptiveControllerProfile::kDefault;
      } else if (value == "force-immediate-fallback") {
        options.adaptive_profile =
            AdaptiveControllerProfile::kForceImmediateFallback;
      } else {
        throw std::invalid_argument(
            "--adaptive-controller must be default or "
            "force-immediate-fallback");
      }
    } else if (option == "--allow-no-fallback") {
      mark_once("allow-no-fallback");
      options.require_fallback = false;
    } else {
      throw std::invalid_argument(
          "unknown option: " + std::string(option));
    }
  }
  return options;
}

[[nodiscard]] std::string ReadPowerProfile() {
  const char* const value = std::getenv("SPARSEQ_POWER_PROFILE");
  if (value == nullptr || *value == '\0') {
    return "UNSPECIFIED";
  }
  std::string profile(value);
  if (profile.size() > 256U) {
    throw std::invalid_argument(
        "SPARSEQ_POWER_PROFILE exceeds 256 bytes");
  }
  return profile;
}

void PrintHelp() {
  std::cout
      << "usage: orbitscale_mechanism_bench [options]\n"
         "  --workload hadamard-rich|affine-reversible|"
         "fixed-hamming|controlled-mixing|random\n"
         "  --qubits N --depth N --seed N\n"
         "  --precision fp32|fp64 --block-bits N --ranks 2|4|8\n"
         "  --controller-horizon N\n"
         "  --warmups N       at least 5 (default: 5)\n"
         "  --repetitions N   at least 10 (default: 10)\n"
         "  --adaptive-controller default|force-immediate-fallback\n"
         "  --allow-no-fallback\n"
         "  --describe-schema --help\n"
         "\n"
         "All timings are local CPU steady-clock measurements. Virtual-rank "
         "traffic is semantic emulation; physical network time is never "
         "reported.\n";
}

void PrintSchemaDescription() {
  std::cout
      << "{\"schema_name\":\"" << kSchemaName
      << "\",\"schema_version\":" << kSchemaVersion
      << ",\"record_types\":[\"virtual_rank_epoch\","
         "\"policy_controller_replay\",\"adaptive_lifecycle\"],"
         "\"minimum_warmups\":" << kMinimumWarmups
      << ",\"minimum_measured_repetitions\":"
      << kMinimumRepetitions
      << ",\"virtual_timing_identity\":"
         "\"epoch_wall=exact_orbit_kernel_sum+residual_local_ownership_"
         "directory_protocol\","
         "\"adaptive_timing_identity\":"
         "\"gate_wall=controller+conversion+residual_gate_execution\","
         "\"timing_scope\":\"local_cpu_steady_clock\","
         "\"network_timing_scope\":\"not_measured\"}\n";
}

void ValidateOptions(const Options& options) {
  if (options.qubits < 2U || options.qubits > kMaximumQubits) {
    throw std::invalid_argument("--qubits must be in [2, 20]");
  }
  if (options.depth == 0U || options.depth > kMaximumDepth) {
    throw std::invalid_argument("--depth must be in [1, 65536]");
  }
  if (options.block_bits == 0U ||
      options.block_bits >= options.qubits) {
    throw std::invalid_argument(
        "--block-bits must be in [1, qubits-1]");
  }
  if (options.ranks != 2U && options.ranks != 4U &&
      options.ranks != 8U) {
    throw std::invalid_argument("--ranks must be 2, 4, or 8");
  }
  if (options.controller_horizon == 0U) {
    throw std::invalid_argument(
        "--controller-horizon must be positive");
  }
  if (options.warmups < kMinimumWarmups ||
      options.warmups > kMaximumRepetitions) {
    throw std::invalid_argument("--warmups must be in [5, 10000]");
  }
  if (options.repetitions < kMinimumRepetitions ||
      options.repetitions > kMaximumRepetitions) {
    throw std::invalid_argument(
        "--repetitions must be in [10, 10000]");
  }
  const std::set<std::string_view> workloads{
      "hadamard-rich", "affine-reversible", "fixed-hamming",
      "controlled-mixing", "random"};
  if (!workloads.contains(options.workload)) {
    throw std::invalid_argument("unsupported --workload: " +
                                options.workload);
  }
}

[[nodiscard]] sparseq::Circuit BuildCircuit(const Options& options) {
  if (options.workload == "hadamard-rich") {
    sparseq::Circuit circuit;
    circuit.num_qubits = options.qubits;
    circuit.seed = options.seed;
    circuit.gates.reserve(options.depth);
    for (std::uint32_t layer = 0U; layer < options.depth; ++layer) {
      const std::uint64_t target =
          (options.seed + static_cast<std::uint64_t>(layer)) %
          options.qubits;
      circuit.gates.push_back(
          sparseq::Hadamard(static_cast<std::uint32_t>(target)));
    }
    circuit.Validate();
    return circuit;
  }
  if (options.workload == "affine-reversible") {
    return sparseq::MakeAffineReversibleCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "fixed-hamming") {
    return sparseq::MakeFixedHammingWeightCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "controlled-mixing") {
    return sparseq::MakeControlledMixingCircuit(
        options.qubits, options.depth, options.qubits - 1U,
        options.seed);
  }
  if (options.workload == "random") {
    return sparseq::MakeRandomCircuit(
        options.qubits, options.depth, options.seed);
  }
  throw std::logic_error("validated workload was not implemented");
}

[[nodiscard]] sparseq::BackendConfig BackendConfiguration(
    const Options& options, std::size_t gate_count) {
  sparseq::BackendConfig config;
  config.precision = options.precision;
  config.block_bits = options.block_bits;
  config.max_export_amplitudes =
      PowerOfTwo(options.qubits, "state amplitude count");
  config.gate_trace_reserve = gate_count;
  return config;
}

[[nodiscard]] os::VirtualRankBackendConfig VirtualConfiguration(
    const Options& options, std::size_t gate_count) {
  os::VirtualRankBackendConfig config;
  config.backend = BackendConfiguration(options, gate_count);
  config.virtual_ranks = options.ranks;
  config.maximum_attempts = 3U;
  config.state_uuid_low ^= options.seed;
  return config;
}

[[nodiscard]] os::OrbitScaleAdaptiveBackendConfig
AdaptiveConfiguration(const Options& options, std::size_t gate_count) {
  os::OrbitScaleAdaptiveBackendConfig config;
  config.sparse = VirtualConfiguration(options, gate_count);
  if (options.adaptive_profile ==
      AdaptiveControllerProfile::kForceImmediateFallback) {
    config.controller.sparse_fixed_cost = 1000000U;
    config.controller.sparse_active_block_cost = 0U;
    config.controller.sparse_live_orbit_cost = 0U;
    config.controller.sparse_complete_member_cost = 0U;
    config.controller.sparse_cross_owner_member_cost = 0U;
    config.controller.dense_fixed_cost = 0U;
    config.controller.dense_logical_block_cost = 0U;
    config.controller.conversion_fixed_cost = 0U;
    config.controller.conversion_sparse_block_cost = 0U;
    config.controller.conversion_dense_block_cost = 0U;
    config.controller.minimum_densification_savings = 1U;
  }
  return config;
}

[[nodiscard]] double Tolerance(
    sparseq::Precision precision) noexcept {
  return precision == sparseq::Precision::kFp32 ? 4.0e-5 : 2.0e-12;
}

[[nodiscard]] std::vector<std::uint64_t> ExactBlockSupport(
    const std::vector<std::complex<double>>& state,
    std::uint32_t block_bits) {
  const std::uint64_t block_size =
      PowerOfTwo(block_bits, "exact support block size");
  if (state.size() % static_cast<std::size_t>(block_size) != 0U) {
    throw std::invalid_argument(
        "state size is not divisible by the logical block size");
  }
  std::vector<std::uint64_t> support;
  const std::uint64_t block_count =
      SizeToUint64(state.size(), "state size") / block_size;
  support.reserve(static_cast<std::size_t>(block_count));
  for (std::uint64_t block = 0U; block < block_count; ++block) {
    bool present = false;
    const std::uint64_t begin = block * block_size;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      const std::complex<double>& amplitude =
          state[static_cast<std::size_t>(begin + offset)];
      present =
          present || amplitude.real() != 0.0 ||
          amplitude.imag() != 0.0;
    }
    if (present) {
      support.push_back(block);
    }
  }
  return support;
}

[[nodiscard]] std::uint64_t SupportMismatchCount(
    const std::vector<std::uint64_t>& actual,
    const std::vector<std::uint64_t>& expected) {
  std::size_t left = 0U;
  std::size_t right = 0U;
  std::uint64_t mismatch = 0U;
  while (left < actual.size() || right < expected.size()) {
    if (left == actual.size()) {
      mismatch = CheckedAdd(
          mismatch, SizeToUint64(expected.size() - right,
                                 "remaining expected support"),
          "support mismatch count");
      break;
    }
    if (right == expected.size()) {
      mismatch = CheckedAdd(
          mismatch, SizeToUint64(actual.size() - left,
                                 "remaining actual support"),
          "support mismatch count");
      break;
    }
    if (actual[left] == expected[right]) {
      ++left;
      ++right;
    } else if (actual[left] < expected[right]) {
      mismatch =
          CheckedAdd(mismatch, 1U, "support mismatch count");
      ++left;
    } else {
      mismatch =
          CheckedAdd(mismatch, 1U, "support mismatch count");
      ++right;
    }
  }
  return mismatch;
}

[[nodiscard]] ErrorMetrics CompareStates(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected,
    std::span<const std::uint64_t> actual_support,
    std::span<const std::uint64_t> expected_support,
    sparseq::Precision precision) {
  if (actual.size() != expected.size() || actual.empty()) {
    throw std::invalid_argument(
        "exactness comparison requires equal nonempty states");
  }

  long double squared_error = 0.0L;
  long double expected_norm = 0.0L;
  long double actual_norm = 0.0L;
  std::complex<long double> overlap{};
  double maximum_error = 0.0;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    const std::complex<long double> actual_value{
        static_cast<long double>(actual[index].real()),
        static_cast<long double>(actual[index].imag())};
    const std::complex<long double> expected_value{
        static_cast<long double>(expected[index].real()),
        static_cast<long double>(expected[index].imag())};
    squared_error += std::norm(actual_value - expected_value);
    actual_norm += std::norm(actual_value);
    expected_norm += std::norm(expected_value);
    overlap += std::conj(expected_value) * actual_value;
    maximum_error =
        std::max(maximum_error, std::abs(actual[index] - expected[index]));
  }
  if (!(expected_norm > 0.0L) || !(actual_norm > 0.0L)) {
    throw std::domain_error(
        "exactness comparison observed a zero-norm state");
  }

  const std::vector<std::uint64_t> actual_support_copy(
      actual_support.begin(), actual_support.end());
  const std::vector<std::uint64_t> expected_support_copy(
      expected_support.begin(), expected_support.end());
  ErrorMetrics metrics;
  metrics.relative_l2 =
      static_cast<double>(std::sqrt(squared_error / expected_norm));
  metrics.maximum_absolute_error = maximum_error;
  metrics.squared_fidelity = static_cast<double>(
      std::norm(overlap) / (expected_norm * actual_norm));
  metrics.support_mismatch_count = SupportMismatchCount(
      actual_support_copy, expected_support_copy);
  const double tolerance = Tolerance(precision);
  metrics.pass =
      std::isfinite(metrics.relative_l2) &&
      std::isfinite(metrics.maximum_absolute_error) &&
      std::isfinite(metrics.squared_fidelity) &&
      metrics.relative_l2 <= tolerance &&
      metrics.maximum_absolute_error <= tolerance &&
      metrics.squared_fidelity >= 1.0 - 10.0 * tolerance &&
      metrics.support_mismatch_count == 0U;
  return metrics;
}

[[nodiscard]] std::string StateChecksum(
    const std::vector<std::complex<double>>& state) {
  StableHasher hasher;
  hasher.AddString("orbitscale-mechanism-state-v1");
  hasher.AddUint64(SizeToUint64(state.size(), "state checksum size"));
  for (const std::complex<double>& amplitude : state) {
    double real = amplitude.real();
    double imaginary = amplitude.imag();
    if (real == 0.0) {
      real = 0.0;
    }
    if (imaginary == 0.0) {
      imaginary = 0.0;
    }
    hasher.AddUint64(std::bit_cast<std::uint64_t>(real));
    hasher.AddUint64(std::bit_cast<std::uint64_t>(imaginary));
  }
  return hasher.Finish("fnv1a64-orbitscale-state-v1:");
}

[[nodiscard]] std::uint64_t SemanticViolationCount(
    const os::VirtualProtocolCounters& counters) {
  std::uint64_t total = 0U;
  const std::array<std::uint64_t, 13U> values{
      counters.false_zero_violations,
      counters.duplicate_kernel_invocations,
      counters.double_execution_violations,
      counters.accepted_stale_messages,
      counters.accepted_wrong_version_messages,
      counters.lost_updates,
      counters.authoritative_owner_conflicts,
      counters.present_without_owner,
      counters.unfenced_stale_writes,
      counters.partial_epoch_publications,
      counters.support_directory_digest_mismatches,
      counters.absent_payload_objects,
      counters.absent_directory_entries,
  };
  for (const std::uint64_t value : values) {
    total = CheckedAdd(total, value, "semantic violation count");
  }
  return total;
}

[[nodiscard]] std::uint64_t FaultDetectionCount(
    const os::VirtualProtocolCounters& counters) {
  std::uint64_t total = 0U;
  const std::array<std::uint64_t, 14U> values{
      counters.delayed_messages,
      counters.deduplicated_routes,
      counters.deduplicated_execution_requests,
      counters.deduplicated_acknowledgements,
      counters.rejected_phase_messages,
      counters.rejected_stale_messages,
      counters.rejected_wrong_version_messages,
      counters.rejected_checksum_messages,
      counters.rejected_wrong_block_messages,
      counters.rejected_incomplete_directory_lookups,
      counters.rejected_support_directory_mismatches,
      counters.retryable_aborts,
      counters.false_zero_vetoes,
      counters.migration_retries,
  };
  for (const std::uint64_t value : values) {
    total = CheckedAdd(total, value, "fault detection count");
  }
  return total;
}

[[nodiscard]] std::vector<std::complex<double>> ReferenceState(
    const Options& options, const sparseq::Circuit& circuit) {
  sparseq::DenseBackend dense(
      BackendConfiguration(options, circuit.gates.size()));
  dense.Initialize(options.qubits);
  for (const sparseq::Gate& gate : circuit.gates) {
    dense.ApplyGate(gate);
  }
  return dense.ExportState();
}

struct VirtualRun {
  std::vector<VirtualEpochRecord> records;
  std::vector<os::VirtualEpochTrace> traces;
  os::VirtualProtocolCounters counters;
  ErrorMetrics exactness;
  std::string state_checksum;
};

[[nodiscard]] VirtualRun RunVirtualIteration(
    const Options& options, const sparseq::Circuit& circuit,
    const std::vector<std::complex<double>>& expected_state,
    const std::vector<std::uint64_t>& expected_support,
    std::size_t sample_index, bool retain_records) {
  os::VirtualRankBackend backend(
      VirtualConfiguration(options, circuit.gates.size()));
  backend.Initialize(options.qubits);

  struct Timing {
    std::uint64_t wall_ns{};
    std::uint64_t kernel_ns{};
    std::uint64_t residual_ns{};
    std::uint64_t directory_snapshot_ns{};
    std::uint64_t directory_entry_count{};
    std::uint64_t committed_view_validation_ns{};
  };
  std::vector<Timing> timings;
  timings.reserve(circuit.gates.size());
  for (std::size_t gate_index = 0U;
       gate_index < circuit.gates.size(); ++gate_index) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const auto begin = Clock::now();
    backend.ApplyGate(circuit.gates[gate_index]);
    const auto end = Clock::now();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const std::uint64_t wall_ns = ElapsedNanoseconds(begin, end);
    const auto directory_begin = Clock::now();
    const std::vector<os::VirtualOwnershipEntry> directory =
        backend.directory_snapshot();
    const auto directory_end = Clock::now();
    const auto validation_begin = Clock::now();
    const bool committed_view_valid = backend.ValidateCommittedView();
    const auto validation_end = Clock::now();
    if (!committed_view_valid) {
      throw std::runtime_error(
          "virtual-rank committed view failed after epoch " +
          std::to_string(gate_index));
    }
    if (backend.epoch_traces().size() != gate_index + 1U) {
      throw std::runtime_error(
          "virtual-rank backend omitted a committed epoch trace");
    }
    const os::VirtualEpochTrace& trace =
        backend.epoch_traces().back();
    std::uint64_t kernel_ns = 0U;
    for (const os::VirtualOrbitTrace& orbit : trace.orbits) {
      kernel_ns = CheckedAdd(
          kernel_ns, orbit.local_kernel_time_ns,
          "exact orbit kernel sum");
    }
    if (kernel_ns > wall_ns) {
      throw std::runtime_error(
          "nested exact-orbit timing exceeds complete epoch wall time");
    }
    if (directory.size() != trace.output_active_blocks) {
      throw std::runtime_error(
          "committed directory cardinality differs from output support");
    }
    timings.push_back(
        {wall_ns, kernel_ns, wall_ns - kernel_ns,
         ElapsedNanoseconds(directory_begin, directory_end),
         SizeToUint64(directory.size(),
                      "committed directory entry count"),
         ElapsedNanoseconds(validation_begin, validation_end)});
  }

  const std::vector<std::complex<double>> actual_state =
      backend.ExportState();
  const std::vector<std::uint64_t> actual_support =
      backend.support_snapshot();
  VirtualRun result;
  result.exactness = CompareStates(
      actual_state, expected_state, actual_support, expected_support,
      options.precision);
  if (!result.exactness.pass) {
    throw std::runtime_error(
        "virtual-rank final state failed dense differential validation");
  }
  result.state_checksum = StateChecksum(actual_state);
  result.counters = backend.protocol_counters();
  const std::uint64_t violations =
      SemanticViolationCount(result.counters);
  const std::uint64_t detections =
      FaultDetectionCount(result.counters);
  if (violations != 0U || detections != 0U) {
    throw std::runtime_error(
        "fault-free virtual-rank benchmark emitted protocol telemetry");
  }
  result.traces = backend.epoch_traces();

  if (retain_records) {
    result.records.reserve(result.traces.size());
    for (std::size_t index = 0U; index < result.traces.size();
         ++index) {
      const os::VirtualEpochTrace& trace = result.traces[index];
      if (trace.attempts != 1U || trace.aborted_attempts != 0U ||
          trace.fault_detections != 0U ||
          !trace.injected_faults.empty()) {
        throw std::runtime_error(
            "fault-free virtual epoch was retry-contaminated");
      }
      VirtualEpochRecord record;
      record.sample_index = sample_index;
      record.epoch_index = trace.gate_index;
      record.input_generation = trace.input_generation;
      record.output_generation = trace.output_generation;
      record.gate_name = trace.gate_name;
      record.gate_semantic_digest = trace.gate_semantic_digest;
      record.semantic_class = trace.semantic_class;
      record.input_active_blocks = trace.input_active_blocks;
      record.output_active_blocks = trace.output_active_blocks;
      record.complete_orbit_count = SizeToUint64(
          trace.orbits.size(), "virtual complete orbit count");
      record.routed_state_bytes = trace.routed_state_bytes;
      record.message_count = trace.message_count;
      record.epoch_wall_time_ns = timings[index].wall_ns;
      record.exact_orbit_kernel_sum_ns =
          timings[index].kernel_ns;
      record
          .residual_local_ownership_directory_protocol_time_ns =
          timings[index].residual_ns;
      record.committed_directory_snapshot_time_ns =
          timings[index].directory_snapshot_ns;
      record.committed_directory_entry_count =
          timings[index].directory_entry_count;
      record.committed_view_validation_time_ns =
          timings[index].committed_view_validation_ns;
      record.timing_decomposition_pass =
          record.epoch_wall_time_ns ==
          CheckedAdd(
              record.exact_orbit_kernel_sum_ns,
              record
                  .residual_local_ownership_directory_protocol_time_ns,
              "virtual timing decomposition");
      record.committed_view_valid = true;
      record.fault_detection_count = detections;
      record.semantic_violation_count = violations;
      record.final_state_checksum = result.state_checksum;
      record.exactness = result.exactness;
      result.records.push_back(std::move(record));
    }
  }
  return result;
}

[[nodiscard]] os::OrbitEvidenceBundle BuildPolicyEvidence(
    const Options& options, const Manifest& manifest,
    const VirtualRun& canonical) {
  std::vector<os::VirtualEpochTrace> deterministic_traces =
      canonical.traces;
  for (os::VirtualEpochTrace& epoch : deterministic_traces) {
    for (os::VirtualOrbitTrace& orbit : epoch.orbits) {
      std::sort(orbit.block_member_ids.begin(),
                orbit.block_member_ids.end());
      if (std::adjacent_find(orbit.block_member_ids.begin(),
                             orbit.block_member_ids.end()) !=
          orbit.block_member_ids.end()) {
        throw std::logic_error(
            "virtual trace contains duplicate complete-orbit members");
      }
      // Placement replay is measured independently below. Zeroing executor
      // samples makes this seal deterministic and prevents setup jitter from
      // entering the controller input or replay digest.
      orbit.local_kernel_time_ns = 0U;
    }
  }

  os::OrbitEvidenceGeometry geometry;
  geometry.logical_block_count = manifest.logical_block_count;
  geometry.block_bytes = manifest.native_block_bytes;
  geometry.rank_count = options.ranks;
  geometry.num_qubits = options.qubits;
  geometry.block_bits = options.block_bits;
  geometry.precision = options.precision;

  os::OrbitEvidenceProvenance provenance;
  provenance.run_id = manifest.run_digest;
  provenance.source_digest =
      std::string("git:") + SPARSEQ_GIT_SHA;
  provenance.build_digest =
      std::string("core-build:") +
      SPARSEQ_CORE_BUILD_FINGERPRINT;
  provenance.binary_digest =
      std::string("mechanism-bench-build:") +
      SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT;
  provenance.config_digest = manifest.config_digest;
  provenance.circuit_digest = manifest.circuit_digest;
  provenance.workload_name = options.workload;
  provenance.seed = options.seed;
  provenance.topology_digest = "uniform";
  provenance.controller_version =
      "orbitscale-policy-replay-v1|mechanism-bench";
  provenance.coefficient_digest =
      "orbitscale-policy-default-integer-cost-v1";
  provenance.timing_scope = "excluded_deterministic_zero";

  os::OrbitEvidenceExactness exactness;
  exactness.reference_backend = "cpu_reference_dense";
  exactness.tolerance =
      options.precision == sparseq::Precision::kFp32
          ? "relative_l2<=4e-5;max_abs<=4e-5;support=exact"
          : "relative_l2<=2e-12;max_abs<=2e-12;support=exact";
  exactness.relative_l2 = canonical.exactness.relative_l2;
  exactness.max_absolute_error =
      canonical.exactness.maximum_absolute_error;
  exactness.squared_fidelity =
      canonical.exactness.squared_fidelity;
  exactness.support_mismatch_count =
      canonical.exactness.support_mismatch_count;
  exactness.exactness_pass = canonical.exactness.pass;

  sparseq::OrbitPolicyOptions policy_options;
  policy_options.certified_lookahead_epochs =
      options.controller_horizon;
  policy_options.topology_kind =
      sparseq::OrbitPolicyTopologyKind::kUniform;
  return os::BuildOrbitEvidence(
      deterministic_traces, geometry, std::move(provenance),
      canonical.counters, policy_options, std::move(exactness));
}

[[nodiscard]] std::string PolicyResultChecksum(
    const sparseq::OrbitPolicyReplayResult& replay) {
  StableHasher hasher;
  hasher.AddString("orbitscale-policy-benchmark-result-v1");
  hasher.AddString(replay.semantic_trace_digest);
  hasher.AddString(replay.policy_digest);
  hasher.AddString(replay.replay_digest);
  hasher.AddUint64(
      SizeToUint64(replay.epochs.size(), "policy epoch count"));
  hasher.AddUint64(replay.total_cost.routed_bytes);
  hasher.AddUint64(replay.total_cost.messages);
  hasher.AddUint64(replay.total_cost.migration_bytes);
  hasher.AddUint64(replay.total_cost.replica_bytes);
  hasher.AddUint64(replay.total_cost.metadata_bytes);
  hasher.AddUint64(
      replay.total_cost.sparse_to_dense_conversion_bytes);
  hasher.AddUint64(replay.total_cost.total_charged_bytes);
  return hasher.Finish("fnv1a64-orbitscale-policy-result-v1:");
}

[[nodiscard]] std::vector<PolicyReplayRecord> RunPolicyIteration(
    const os::OrbitEvidenceBundle& evidence,
    const ErrorMetrics& exactness, std::size_t sample_index,
    bool retain_records) {
  std::vector<PolicyReplayRecord> records;
  if (retain_records) {
    records.reserve(kPolicyModes.size());
  }
  for (const sparseq::OrbitPolicyMode mode : kPolicyModes) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const auto begin = Clock::now();
    sparseq::OrbitPolicyReplayResult replay =
        sparseq::ReplayOrbitPolicy(
            evidence.semantic_trace, mode,
            evidence.policy_options);
    const auto end = Clock::now();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const std::uint64_t elapsed_ns =
        ElapsedNanoseconds(begin, end);
    sparseq::ValidateOrbitPolicyReplay(
        evidence.semantic_trace, replay,
        evidence.policy_options);
    const std::string checksum = PolicyResultChecksum(replay);
    if (checksum.empty() || replay.replay_digest.empty()) {
      throw std::runtime_error(
          "policy replay omitted its optimization guard");
    }
    if (!retain_records) {
      continue;
    }

    PolicyReplayRecord record;
    record.sample_index = sample_index;
    record.policy = mode;
    record.replay_wall_time_ns = elapsed_ns;
    record.replay_epoch_count =
        SizeToUint64(replay.epochs.size(), "policy epoch count");
    record.routed_bytes = replay.total_cost.routed_bytes;
    record.messages = replay.total_cost.messages;
    record.migration_bytes = replay.total_cost.migration_bytes;
    record.replica_bytes = replay.total_cost.replica_bytes;
    record.metadata_bytes = replay.total_cost.metadata_bytes;
    record.sparse_to_dense_conversion_bytes =
        replay.total_cost.sparse_to_dense_conversion_bytes;
    record.total_charged_bytes =
        replay.total_cost.total_charged_bytes;
    record.semantic_trace_digest =
        replay.semantic_trace_digest;
    record.policy_digest = replay.policy_digest;
    record.replay_digest = replay.replay_digest;
    record.result_checksum = checksum;
    record.semantic_violation_count =
        SemanticViolationCount(evidence.protocol_counters);
    record.exactness = exactness;
    records.push_back(std::move(record));
  }
  return records;
}

[[nodiscard]] std::vector<AdaptiveLifecycleRecord>
RunAdaptiveIteration(
    const Options& options, const sparseq::Circuit& circuit,
    const std::vector<std::complex<double>>& expected_state,
    const std::vector<std::uint64_t>& expected_support,
    std::size_t sample_index, bool retain_records) {
  os::OrbitScaleAdaptiveBackend adaptive(
      AdaptiveConfiguration(options, circuit.gates.size()));
  adaptive.Initialize(options.qubits);
  std::vector<std::uint64_t> gate_wall_ns;
  gate_wall_ns.reserve(circuit.gates.size());
  for (const sparseq::Gate& gate : circuit.gates) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const auto begin = Clock::now();
    adaptive.ApplyGate(gate);
    const auto end = Clock::now();
    std::atomic_signal_fence(std::memory_order_seq_cst);
    gate_wall_ns.push_back(ElapsedNanoseconds(begin, end));
  }
  if (adaptive.lifecycle_traces().size() != circuit.gates.size()) {
    throw std::runtime_error(
        "adaptive backend omitted a lifecycle trace");
  }

  const std::vector<std::complex<double>> actual_state =
      adaptive.ExportState();
  const std::vector<std::uint64_t> actual_support =
      ExactBlockSupport(actual_state, options.block_bits);
  const ErrorMetrics exactness = CompareStates(
      actual_state, expected_state, actual_support, expected_support,
      options.precision);
  if (!exactness.pass) {
    throw std::runtime_error(
        "adaptive final state failed dense differential validation");
  }
  const std::string state_checksum = StateChecksum(actual_state);
  const std::uint64_t successful_conversions =
      adaptive.successful_conversions();
  if (successful_conversions > 1U) {
    throw std::runtime_error(
        "one-way adaptive backend converted more than once");
  }
  if (options.require_fallback &&
      (successful_conversions != 1U ||
       !adaptive.using_dense_backend())) {
    throw std::runtime_error(
        "selected workload did not trigger required adaptive fallback; "
        "use an adverse workload or --allow-no-fallback");
  }

  std::vector<AdaptiveLifecycleRecord> records;
  if (!retain_records) {
    return records;
  }
  records.reserve(circuit.gates.size());
  bool dense_committed = false;
  for (std::size_t index = 0U;
       index < adaptive.lifecycle_traces().size(); ++index) {
    const os::OrbitScaleLifecycleTrace& trace =
        adaptive.lifecycle_traces()[index];
    const std::uint64_t classified_ns = CheckedAdd(
        trace.controller_time_ns, trace.conversion_time_ns,
        "adaptive classified timing");
    if (classified_ns > gate_wall_ns[index]) {
      throw std::runtime_error(
          "nested adaptive timing exceeds gate wall time");
    }
    if (dense_committed &&
        (trace.representation_before !=
             os::OrbitScaleRepresentation::kDense ||
         trace.representation_after !=
             os::OrbitScaleRepresentation::kDense ||
         trace.choice !=
             os::OrbitScaleControllerChoice::kStayDense ||
         trace.conversion_attempted)) {
      throw std::runtime_error(
          "adaptive representation violated one-way dense handoff");
    }
    dense_committed =
        dense_committed || trace.conversion_succeeded;

    AdaptiveLifecycleRecord record;
    record.sample_index = sample_index;
    record.attempt_index = trace.attempt_index;
    record.gate_index = trace.gate_index;
    record.gate_name = trace.gate_name;
    record.gate_semantic_digest = trace.gate_semantic_digest;
    record.controller_model_digest =
        trace.controller_model_digest;
    record.decision_digest = trace.decision_digest;
    record.representation_before =
        trace.representation_before;
    record.representation_after =
        trace.representation_after;
    record.choice = trace.choice;
    record.reason = trace.reason;
    record.active_blocks = trace.active_blocks;
    record.logical_blocks = trace.logical_blocks;
    record.support_density_numerator =
        trace.support_density_numerator;
    record.support_density_denominator =
        trace.support_density_denominator;
    record.live_orbits = trace.live_orbits;
    record.complete_orbit_members =
        trace.complete_orbit_members;
    record.block_members_per_orbit =
        trace.block_members_per_orbit;
    record.cross_owner_members =
        trace.cross_owner_members;
    record.cross_owner_ratio_numerator =
        trace.cross_owner_ratio_numerator;
    record.cross_owner_ratio_denominator =
        trace.cross_owner_ratio_denominator;
    record.predicted_sparse_gate_cost =
        trace.predicted_sparse_gate_cost;
    record.predicted_dense_gate_cost =
        trace.predicted_dense_gate_cost;
    record.predicted_conversion_cost =
        trace.predicted_conversion_cost;
    record.predicted_dense_total_cost =
        trace.predicted_dense_total_cost;
    record.predicted_densification_savings =
        trace.predicted_densification_savings;
    record.gate_wall_time_ns = gate_wall_ns[index];
    record.controller_time_ns = trace.controller_time_ns;
    record.conversion_time_ns = trace.conversion_time_ns;
    record.residual_gate_execution_time_ns =
        gate_wall_ns[index] - classified_ns;
    record.timing_decomposition_pass =
        record.gate_wall_time_ns ==
        CheckedAdd(
            CheckedAdd(record.controller_time_ns,
                       record.conversion_time_ns,
                       "adaptive timing decomposition"),
            record.residual_gate_execution_time_ns,
            "adaptive timing decomposition");
    record.fallback_gate = trace.fallback_gate;
    record.conversion_attempted = trace.conversion_attempted;
    record.conversion_succeeded = trace.conversion_succeeded;
    record.conversion_failure = trace.conversion_failure;
    record.frozen_sparse_generation =
        trace.frozen_sparse_generation;
    record.frozen_sparse_semantic_digest =
        trace.frozen_sparse_semantic_digest;
    record.conversion_bytes = trace.conversion_bytes;
    record.sparse_resident_bytes =
        trace.sparse_resident_bytes;
    record.dense_resident_bytes = trace.dense_resident_bytes;
    record.conversion_staging_bytes =
        trace.conversion_staging_bytes;
    record.simultaneous_sparse_dense_resident_bytes =
        trace.simultaneous_sparse_dense_resident_bytes;
    record.conversion_process_peak_bytes =
        trace.conversion_process_peak_bytes;
    record.workload_successful_conversions =
        successful_conversions;
    record.workload_final_representation_dense =
        adaptive.using_dense_backend();
    // Every sparse commit validates the internal VirtualRankBackend view,
    // and conversion validates the frozen source before the atomic handoff.
    record.semantic_violation_count = 0U;
    record.final_state_checksum = state_checksum;
    record.exactness = exactness;
    records.push_back(std::move(record));
  }
  return records;
}

[[nodiscard]] std::uint64_t NativeBlockBytes(
    const Options& options) {
  const std::uint64_t scalar_bytes =
      options.precision == sparseq::Precision::kFp32
          ? sizeof(float)
          : sizeof(double);
  return CheckedMultiply(
      PowerOfTwo(options.block_bits, "native block amplitudes"),
      CheckedMultiply(scalar_bytes, 2U, "native complex bytes"),
      "native block bytes");
}

[[nodiscard]] Manifest BuildManifest(
    const Options& options, const sparseq::Circuit& circuit) {
  Manifest manifest;
  manifest.circuit_digest = sparseq::CircuitDigest(circuit);
  manifest.state_amplitudes =
      PowerOfTwo(options.qubits, "state amplitude count");
  manifest.logical_block_count = PowerOfTwo(
      options.qubits - options.block_bits,
      "logical block count");
  manifest.native_block_bytes = NativeBlockBytes(options);
  manifest.circuit_gate_count = circuit.gates.size();

  StableHasher config;
  config.AddString("orbitscale-mechanism-bench-config-v1");
  config.AddString(options.workload);
  config.AddUint64(options.qubits);
  config.AddUint64(options.depth);
  config.AddUint64(options.seed);
  config.AddString(sparseq::ToString(options.precision));
  config.AddUint64(options.block_bits);
  config.AddUint64(options.ranks);
  config.AddUint64(SizeToUint64(
      options.controller_horizon, "controller horizon"));
  config.AddUint64(
      SizeToUint64(options.warmups, "warmup repetitions"));
  config.AddUint64(
      SizeToUint64(options.repetitions, "measured repetitions"));
  config.AddString(ToString(options.adaptive_profile));
  config.AddUint64(options.require_fallback ? 1U : 0U);
  config.AddString(options.power_profile);
  config.AddString(manifest.circuit_digest);
  config.AddString(SPARSEQ_CORE_BUILD_FINGERPRINT);
  config.AddString(
      SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT);
  manifest.config_digest =
      config.Finish("fnv1a64-orbitscale-mechanism-config-v1:");

  StableHasher run;
  run.AddString("orbitscale-mechanism-bench-run-v1");
  run.AddString(manifest.config_digest);
  run.AddString(std::string("git:") + SPARSEQ_GIT_SHA);
  manifest.run_digest =
      run.Finish("fnv1a64-orbitscale-mechanism-run-v1:");
  return manifest;
}

void ValidateOutputCardinality(
    const Options& options, const Manifest& manifest) {
  const std::uint64_t per_sample = CheckedAdd(
      CheckedMultiply(
          SizeToUint64(manifest.circuit_gate_count,
                       "circuit gate count"),
          2U, "virtual and adaptive record count"),
      SizeToUint64(kPolicyModes.size(), "policy count"),
      "records per sample");
  const std::uint64_t total = CheckedMultiply(
      SizeToUint64(options.repetitions, "measured repetitions"),
      per_sample, "output record count");
  if (total > kMaximumOutputRecords) {
    throw std::length_error(
        "benchmark would emit more than 1,000,000 JSONL records");
  }
}

void AddCommonFields(
    JsonObject& json, std::string_view record_type,
    std::size_t sample_index, const Options& options,
    const Manifest& manifest) {
  json.String("schema_name", kSchemaName);
  json.Uint64("schema_version", kSchemaVersion);
  json.String("record_type", record_type);
  json.Size("sample_index", sample_index);
  json.Size("warmup_repetitions", options.warmups);
  json.Size("measured_repetitions", options.repetitions);
  json.String("workload", options.workload);
  json.Uint64("num_qubits", options.qubits);
  json.Uint64("requested_depth", options.depth);
  json.Size("circuit_gate_count", manifest.circuit_gate_count);
  json.Uint64("seed", options.seed);
  json.String("precision", sparseq::ToString(options.precision));
  json.Uint64("block_bits", options.block_bits);
  json.Uint64("virtual_rank_count", options.ranks);
  json.Size("controller_horizon", options.controller_horizon);
  json.String("adaptive_controller_profile",
              ToString(options.adaptive_profile));
  json.Bool("fallback_required", options.require_fallback);
  json.Uint64("state_amplitudes", manifest.state_amplitudes);
  json.Uint64("logical_block_count",
              manifest.logical_block_count);
  json.Uint64("native_block_bytes",
              manifest.native_block_bytes);
  json.String("circuit_digest", manifest.circuit_digest);
  json.String("config_digest", manifest.config_digest);
  json.String("run_digest", manifest.run_digest);
  json.String("git_revision", std::string("git:") + SPARSEQ_GIT_SHA);
  json.String("core_build_fingerprint",
              SPARSEQ_CORE_BUILD_FINGERPRINT);
  json.String("benchmark_build_fingerprint",
              SPARSEQ_ORBITSCALE_MECHANISM_BENCH_BUILD_FINGERPRINT);
  json.String("clock", "std::chrono::steady_clock");
  json.String("timing_scope", "local_cpu_only");
  json.String("network_timing_scope", "not_measured");
  json.String("traffic_scope",
              "virtual_semantic_state_bytes_and_messages");
  json.String("power_profile", options.power_profile);
}

void AddExactnessFields(
    JsonObject& json, const ErrorMetrics& exactness) {
  json.Bool("exactness_pass", exactness.pass);
  json.Double("relative_l2", exactness.relative_l2);
  json.Double("maximum_absolute_error",
              exactness.maximum_absolute_error);
  json.Double("squared_fidelity",
              exactness.squared_fidelity);
  json.Uint64("support_mismatch_count",
              exactness.support_mismatch_count);
}

[[nodiscard]] std::string SerializeRecord(
    const Record& record, const Options& options,
    const Manifest& manifest) {
  return std::visit(
      [&](const auto& typed) {
        using T = std::decay_t<decltype(typed)>;
        JsonObject json;
        if constexpr (std::is_same_v<T, VirtualEpochRecord>) {
          AddCommonFields(json, "virtual_rank_epoch",
                          typed.sample_index, options, manifest);
          json.Uint64("epoch_index", typed.epoch_index);
          json.Uint64("input_generation",
                      typed.input_generation);
          json.Uint64("output_generation",
                      typed.output_generation);
          json.String("gate_name", typed.gate_name);
          json.String("gate_semantic_digest",
                      typed.gate_semantic_digest);
          json.String("semantic_class",
                      sparseq::ToString(typed.semantic_class));
          json.Uint64("input_active_blocks",
                      typed.input_active_blocks);
          json.Uint64("output_active_blocks",
                      typed.output_active_blocks);
          json.Uint64("complete_orbit_count",
                      typed.complete_orbit_count);
          json.Uint64("routed_state_bytes",
                      typed.routed_state_bytes);
          json.Uint64("message_count", typed.message_count);
          json.Uint64("epoch_wall_time_ns",
                      typed.epoch_wall_time_ns);
          json.Uint64("exact_orbit_kernel_sum_ns",
                      typed.exact_orbit_kernel_sum_ns);
          json.Uint64(
              "residual_local_ownership_directory_protocol_time_ns",
              typed
                  .residual_local_ownership_directory_protocol_time_ns);
          json.Uint64(
              "committed_directory_snapshot_time_ns",
              typed.committed_directory_snapshot_time_ns);
          json.Uint64(
              "committed_directory_entry_count",
              typed.committed_directory_entry_count);
          json.Uint64(
              "committed_view_validation_time_ns",
              typed.committed_view_validation_time_ns);
          json.String(
              "residual_definition",
              "epoch_wall_minus_exact_orbit_kernel_sum;includes_local_"
              "ownership_directory_protocol_and_runtime_bookkeeping");
          json.Bool("timing_decomposition_pass",
                    typed.timing_decomposition_pass);
          json.Bool("committed_view_valid",
                    typed.committed_view_valid);
          json.Uint64("fault_detection_count",
                      typed.fault_detection_count);
          json.Uint64("semantic_violation_count",
                      typed.semantic_violation_count);
          json.String("final_state_checksum",
                      typed.final_state_checksum);
          AddExactnessFields(json, typed.exactness);
        } else if constexpr (
            std::is_same_v<T, PolicyReplayRecord>) {
          AddCommonFields(json, "policy_controller_replay",
                          typed.sample_index, options, manifest);
          json.String("policy", sparseq::ToString(typed.policy));
          json.Uint64("replay_wall_time_ns",
                      typed.replay_wall_time_ns);
          json.Uint64("replay_epoch_count",
                      typed.replay_epoch_count);
          json.Uint64("routed_bytes", typed.routed_bytes);
          json.Uint64("messages", typed.messages);
          json.Uint64("migration_bytes",
                      typed.migration_bytes);
          json.Uint64("replica_bytes", typed.replica_bytes);
          json.Uint64("metadata_bytes", typed.metadata_bytes);
          json.Uint64("sparse_to_dense_conversion_bytes",
                      typed.sparse_to_dense_conversion_bytes);
          json.Uint64("total_charged_bytes",
                      typed.total_charged_bytes);
          json.String("semantic_trace_digest",
                      typed.semantic_trace_digest);
          json.String("policy_digest", typed.policy_digest);
          json.String("replay_digest", typed.replay_digest);
          json.String("result_checksum",
                      typed.result_checksum);
          json.Uint64("semantic_violation_count",
                      typed.semantic_violation_count);
          AddExactnessFields(json, typed.exactness);
        } else {
          AddCommonFields(json, "adaptive_lifecycle",
                          typed.sample_index, options, manifest);
          json.Uint64("attempt_index", typed.attempt_index);
          json.Uint64("gate_index", typed.gate_index);
          json.String("gate_name", typed.gate_name);
          json.String("gate_semantic_digest",
                      typed.gate_semantic_digest);
          json.String("controller_model_digest",
                      typed.controller_model_digest);
          json.String("decision_digest",
                      typed.decision_digest);
          json.String("representation_before",
                      os::ToString(typed.representation_before));
          json.String("representation_after",
                      os::ToString(typed.representation_after));
          json.String("choice", os::ToString(typed.choice));
          json.String("reason", os::ToString(typed.reason));
          json.Uint64("active_blocks", typed.active_blocks);
          json.Uint64("logical_blocks", typed.logical_blocks);
          json.Uint64("support_density_numerator",
                      typed.support_density_numerator);
          json.Uint64("support_density_denominator",
                      typed.support_density_denominator);
          json.Uint64("live_orbits", typed.live_orbits);
          json.Uint64("complete_orbit_members",
                      typed.complete_orbit_members);
          json.Uint64("block_members_per_orbit",
                      typed.block_members_per_orbit);
          json.Uint64("cross_owner_members",
                      typed.cross_owner_members);
          json.Uint64("cross_owner_ratio_numerator",
                      typed.cross_owner_ratio_numerator);
          json.Uint64("cross_owner_ratio_denominator",
                      typed.cross_owner_ratio_denominator);
          json.Uint64("predicted_sparse_gate_cost",
                      typed.predicted_sparse_gate_cost);
          json.Uint64("predicted_dense_gate_cost",
                      typed.predicted_dense_gate_cost);
          json.Uint64("predicted_conversion_cost",
                      typed.predicted_conversion_cost);
          json.Uint64("predicted_dense_total_cost",
                      typed.predicted_dense_total_cost);
          json.Uint64("predicted_densification_savings",
                      typed.predicted_densification_savings);
          json.Uint64("gate_wall_time_ns",
                      typed.gate_wall_time_ns);
          json.Uint64("controller_time_ns",
                      typed.controller_time_ns);
          json.Uint64("conversion_time_ns",
                      typed.conversion_time_ns);
          json.Uint64("residual_gate_execution_time_ns",
                      typed.residual_gate_execution_time_ns);
          json.Bool("timing_decomposition_pass",
                    typed.timing_decomposition_pass);
          json.Bool("fallback_gate", typed.fallback_gate);
          json.Bool("conversion_attempted",
                    typed.conversion_attempted);
          json.Bool("conversion_succeeded",
                    typed.conversion_succeeded);
          json.String("conversion_failure",
                      os::ToString(typed.conversion_failure));
          json.Uint64("frozen_sparse_generation",
                      typed.frozen_sparse_generation);
          json.String("frozen_sparse_semantic_digest",
                      typed.frozen_sparse_semantic_digest);
          json.Uint64("conversion_bytes",
                      typed.conversion_bytes);
          json.Uint64("sparse_resident_bytes",
                      typed.sparse_resident_bytes);
          json.Uint64("dense_resident_bytes",
                      typed.dense_resident_bytes);
          json.Uint64("conversion_staging_bytes",
                      typed.conversion_staging_bytes);
          json.Uint64(
              "simultaneous_sparse_dense_resident_bytes",
              typed.simultaneous_sparse_dense_resident_bytes);
          json.Uint64("conversion_process_peak_bytes",
                      typed.conversion_process_peak_bytes);
          json.Uint64("workload_successful_conversions",
                      typed.workload_successful_conversions);
          json.Bool("workload_final_representation_dense",
                    typed.workload_final_representation_dense);
          json.String(
              "violation_scope",
              "adaptive_committed_view_and_frozen_source_validation");
          json.Uint64("semantic_violation_count",
                      typed.semantic_violation_count);
          json.String("final_state_checksum",
                      typed.final_state_checksum);
          AddExactnessFields(json, typed.exactness);
        }
        return json.Finish();
      },
      record);
}

[[nodiscard]] std::vector<Record> Run(
    const Options& options, const sparseq::Circuit& circuit,
    const Manifest& manifest) {
  const std::vector<std::complex<double>> expected_state =
      ReferenceState(options, circuit);
  const std::vector<std::uint64_t> expected_support =
      ExactBlockSupport(expected_state, options.block_bits);

  const VirtualRun canonical = RunVirtualIteration(
      options, circuit, expected_state, expected_support, 0U, false);
  const os::OrbitEvidenceBundle evidence =
      BuildPolicyEvidence(options, manifest, canonical);
  os::ValidateOrbitEvidence(evidence);

  for (std::size_t warmup = 0U; warmup < options.warmups; ++warmup) {
    static_cast<void>(RunVirtualIteration(
        options, circuit, expected_state, expected_support,
        warmup, false));
    static_cast<void>(RunPolicyIteration(
        evidence, canonical.exactness, warmup, false));
    static_cast<void>(RunAdaptiveIteration(
        options, circuit, expected_state, expected_support,
        warmup, false));
  }

  const std::uint64_t per_sample = CheckedAdd(
      CheckedMultiply(
          SizeToUint64(circuit.gates.size(), "circuit gate count"),
          2U, "per-sample gate records"),
      SizeToUint64(kPolicyModes.size(), "policy count"),
      "per-sample record count");
  const std::uint64_t total = CheckedMultiply(
      SizeToUint64(options.repetitions, "measured repetitions"),
      per_sample, "measured record count");
  if (total >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::length_error(
        "measured record count exceeds addressable memory");
  }

  std::vector<Record> records;
  records.reserve(static_cast<std::size_t>(total));
  for (std::size_t sample = 0U; sample < options.repetitions;
       ++sample) {
    VirtualRun virtual_run = RunVirtualIteration(
        options, circuit, expected_state, expected_support,
        sample, true);
    for (VirtualEpochRecord& record : virtual_run.records) {
      records.emplace_back(std::move(record));
    }

    std::vector<PolicyReplayRecord> policy_records =
        RunPolicyIteration(
            evidence, canonical.exactness, sample, true);
    for (PolicyReplayRecord& record : policy_records) {
      records.emplace_back(std::move(record));
    }

    std::vector<AdaptiveLifecycleRecord> adaptive_records =
        RunAdaptiveIteration(
            options, circuit, expected_state, expected_support,
            sample, true);
    for (AdaptiveLifecycleRecord& record : adaptive_records) {
      records.emplace_back(std::move(record));
    }
  }
  if (SizeToUint64(records.size(), "actual record count") != total) {
    throw std::logic_error(
        "benchmark emitted an unexpected record count");
  }
  return records;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options options = ParseOptions(argc, argv);
    if (options.help) {
      PrintHelp();
      return 0;
    }
    if (options.describe_schema) {
      PrintSchemaDescription();
      return 0;
    }
    options.power_profile = ReadPowerProfile();
    ValidateOptions(options);
    const sparseq::Circuit circuit = BuildCircuit(options);
    if (circuit.gates.empty()) {
      throw std::invalid_argument(
          "selected workload produced an empty circuit");
    }
    const Manifest manifest = BuildManifest(options, circuit);
    ValidateOutputCardinality(options, manifest);
    const std::vector<Record> records =
        Run(options, circuit, manifest);

    for (const Record& record : records) {
      std::cout << SerializeRecord(
                       record, options, manifest)
                << '\n';
    }
    if (!std::cout.good()) {
      throw std::runtime_error(
          "failed to write mechanism JSONL to stdout");
    }
    std::cerr
        << "orbitscale_mechanism_bench: PASS; warmups="
        << options.warmups
        << "; measured_repetitions=" << options.repetitions
        << "; timing_scope=local_cpu_only"
        << "; network_time=not_measured\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "orbitscale_mechanism_bench: error: "
              << error.what() << '\n';
    return 2;
  } catch (...) {
    std::cerr
        << "orbitscale_mechanism_bench: error: "
           "non-standard exception\n";
    return 2;
  }
}
