#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/orbit_evidence.hpp"
#include "sparseq/types.hpp"
#include "sparseq/virtual_rank_backend.hpp"
#include "sparseq/workloads.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

namespace {

namespace os = sparseq::orbitscale;

constexpr std::uint32_t kMaximumReferenceQubits = 26U;
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

enum class TimingMode : std::uint8_t {
  kMeasured,
  kZero,
};

struct Options {
  std::string workload{"affine-reversible"};
  std::filesystem::path circuit_path;
  std::uint32_t qubits{8U};
  std::uint32_t depth{8U};
  std::uint32_t active_qubits{3U};
  std::uint32_t epochs{2U};
  std::uint64_t seed{41U};
  sparseq::Precision precision{sparseq::Precision::kFp64};
  std::uint32_t block_bits{4U};
  std::uint32_t ranks{2U};
  std::size_t controller_horizon{2U};
  std::vector<std::size_t> controller_horizons;
  sparseq::OrbitPolicyOptions policy_options;
  std::string topology_digest;
  std::vector<std::string> topology_digests;
  std::string run_id;
  std::string source_digest;
  std::string build_digest;
  std::string binary_digest;
  std::string config_digest;
  std::string controller_version{"orbitscale-cli-controller-v2"};
  std::string coefficient_digest;
  std::string output_format{"jsonl"};
  TimingMode timing_mode{TimingMode::kMeasured};
  bool qubits_supplied{};
  bool depth_supplied{};
  bool controller_horizon_supplied{};
  bool topology_digest_supplied{};
  bool help{};
  bool describe_schema{};
};

struct ErrorMetrics {
  double relative_l2{};
  double max_absolute_error{};
  double squared_fidelity{1.0};
};

class StableHasher {
 public:
  void AddBytes(const void* data, std::size_t size) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < size; ++index) {
      value_ ^= bytes[index];
      value_ *= kFnvPrime;
    }
  }

  void AddUint64(std::uint64_t value) noexcept {
    std::array<unsigned char, 8U> bytes{};
    for (std::size_t index = 0U; index < bytes.size(); ++index) {
      bytes[index] =
          static_cast<unsigned char>(value & std::uint64_t{0xffU});
      value >>= 8U;
    }
    AddBytes(bytes.data(), bytes.size());
  }

  void AddString(std::string_view value) {
    if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
      if (value.size() >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max())) {
        throw std::overflow_error(
            "string does not fit the stable digest encoding");
      }
    }
    AddUint64(static_cast<std::uint64_t>(value.size()));
    AddBytes(value.data(), value.size());
  }

  [[nodiscard]] std::string Finish(std::string_view prefix) const {
    std::ostringstream stream;
    stream << prefix << std::hex << std::setfill('0') << std::setw(16)
           << value_;
    return stream.str();
  }

 private:
  std::uint64_t value_{kFnvOffsetBasis};
};

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent,
                                       std::string_view field) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error(std::string(field) +
                              " exceeds uint64_t geometry");
  }
  return std::uint64_t{1} << exponent;
}

template <typename Integer>
[[nodiscard]] Integer ParseUnsigned(std::string_view text,
                                    std::string_view option) {
  static_assert(std::numeric_limits<Integer>::is_integer);
  static_assert(!std::numeric_limits<Integer>::is_signed);
  std::uint64_t parsed = 0U;
  const char* const begin = text.data();
  const char* const end = text.data() + text.size();
  const auto result = std::from_chars(begin, end, parsed, 10);
  if (text.empty() || result.ec != std::errc{} ||
      result.ptr != end ||
      parsed > static_cast<std::uint64_t>(
                   std::numeric_limits<Integer>::max())) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  return static_cast<Integer>(parsed);
}

void RequireNonempty(std::string_view value, std::string_view option) {
  if (value.empty()) {
    throw std::invalid_argument(std::string(option) +
                                " cannot be empty");
  }
}

[[nodiscard]] const char* TimingModeName(TimingMode mode) noexcept {
  switch (mode) {
    case TimingMode::kMeasured:
      return "measured";
    case TimingMode::kZero:
      return "zero";
  }
  return "unknown";
}

[[nodiscard]] std::string TimingScope(TimingMode mode) {
  if (mode == TimingMode::kMeasured) {
    return "timing_scope=measured_local_virtual_rank_orbit_kernel_"
           "steady_clock;network_timing_scope=not_measured_"
           "emulated_bytes_and_messages_only";
  }
  return "timing_scope=excluded_zero_for_deterministic_replay;"
         "network_timing_scope=not_measured_"
         "emulated_bytes_and_messages_only";
}

void PrintHelp() {
  std::cout
      << "usage: orbitscale-run [options]\n"
         "  --workload NAME (built-in name or provenance label)\n"
         "  --circuit PATH (optional OrbitScale circuit JSON)\n"
         "  --qubits N --depth N --active-qubits N --epochs N\n"
         "  --seed N --precision fp32|fp64 --block-bits N\n"
         "  --ranks 2|4|8 --controller-horizon N\n"
         "  --controller-horizons N,N,...\n"
         "  --topology-digest TOPOLOGY | --topologies TOPOLOGY,...\n"
         "    TOPOLOGY: uniform, ring, ring:LABEL, two_group,\n"
         "              or two_group_hierarchical\n"
         "  --uniform-remote-distance-cost N\n"
         "  --ring-hop-distance-cost N\n"
         "  --hierarchy-intra-group-distance-cost N\n"
         "  --hierarchy-inter-group-distance-cost N\n"
         "  --fallback-density-guard-enabled on|off\n"
         "  --fallback-density-numerator N\n"
         "  --fallback-density-denominator N\n"
         "  --fallback-routed-byte-weight N\n"
         "  --fallback-message-weight N\n"
         "  --fallback-migration-byte-weight N\n"
         "  --fallback-rank-imbalance-weight N\n"
         "  --fallback-metadata-byte-weight N\n"
         "  --fallback-conversion-byte-weight N\n"
         "  --fallback-minimum-savings N\n"
         "  --metadata-bytes-per-block N\n"
         "  --metadata-bytes-per-orbit N\n"
         "  --controller-base-time-ns N\n"
         "  --controller-time-per-orbit-ns N\n"
         "  --controller-time-per-lookahead-orbit-ns N\n"
         "  --run-id TEXT | --run-digest TEXT\n"
         "  --provenance-digest TEXT | --source-digest TEXT\n"
         "  --build-digest TEXT --binary-digest TEXT\n"
         "  --config-digest TEXT --coefficient-digest TEXT\n"
         "  --controller-version TEXT\n"
         "  --timing-mode measured|zero\n"
         "  --output-format jsonl|csv\n"
         "  --describe-schema --help\n"
         "\n"
         "Required campaign workload families:\n"
         "  affine-reversible, phase-heavy, "
         "monomial-local-mixing-hybrid,\n"
         "  fixed-hamming, controlled-mixing, qft-seeded,\n"
         "  hadamard-prefix, random, qaoa-ring\n"
         "Additional existing generators:\n"
         "  ghz, qft, reversible, heavy-tail-monomial,\n"
         "  block-monomial-epoch, monomial-mixing-hybrid\n"
         "\n"
         "Traffic and messages are deterministic virtual-rank models. "
         "This CLI never reports physical network time.\n";
}

void PrintSchemaDescription() {
  std::cout
      << "{\"schema_name\":\""
      << os::kOrbitEvidenceSchemaName
      << "\",\"schema_version\":"
      << os::kOrbitEvidenceSchemaVersion
      << ",\"rows_per_epoch\":6,"
         "\"row_order\":\"epoch_major_then_policy_enum\","
         "\"matrix_order\":\"topology_then_controller_horizon\","
         "\"supported_topologies\":[\"uniform\",\"ring\","
         "\"ring:LABEL\",\"two_group\","
         "\"two_group_hierarchical\"],"
         "\"policy_coefficients_explicit_in_every_row\":true,"
         "\"fallback_controller\":\"density_guard_then_current_"
         "representation_footprint_then_symmetric_horizon_integer_cost\","
         "\"output_formats\":[\"jsonl\",\"csv\"],"
         "\"timing_modes\":[\"measured\",\"zero\"],"
         "\"measured_timing_scope\":\"local_virtual_rank_orbit_kernel_"
         "steady_clock_only\","
         "\"network_timing_scope\":\"not_measured\","
         "\"traffic_scope\":\"emulated_semantic_state_bytes_and_messages\"}"
      << '\n';
}

[[nodiscard]] std::vector<std::string> SplitCommaList(
    std::string_view value, std::string_view option) {
  if (value.empty()) {
    throw std::invalid_argument(std::string(option) +
                                " cannot be empty");
  }
  std::vector<std::string> items;
  std::size_t cursor = 0U;
  while (cursor <= value.size()) {
    const std::size_t delimiter = value.find(',', cursor);
    const std::size_t end =
        delimiter == std::string_view::npos ? value.size() : delimiter;
    if (end == cursor) {
      throw std::invalid_argument(std::string(option) +
                                  " contains an empty item");
    }
    items.emplace_back(value.substr(cursor, end - cursor));
    if (delimiter == std::string_view::npos) {
      break;
    }
    cursor = delimiter + 1U;
  }
  const std::set<std::string> unique(items.begin(), items.end());
  if (unique.size() != items.size()) {
    throw std::invalid_argument(std::string(option) +
                                " contains a duplicate item");
  }
  return items;
}

[[nodiscard]] sparseq::OrbitPolicyTopologyKind ParseTopologyKind(
    std::string_view topology) {
  if (topology == "uniform") {
    return sparseq::OrbitPolicyTopologyKind::kUniform;
  }
  if (topology == "ring" ||
      (topology.starts_with("ring:") &&
       topology.size() > std::string_view{"ring:"}.size())) {
    return sparseq::OrbitPolicyTopologyKind::kRing;
  }
  if (topology == "two_group" ||
      topology == "two_group_hierarchical") {
    return sparseq::OrbitPolicyTopologyKind::kTwoGroupHierarchy;
  }
  throw std::invalid_argument(
      "unsupported topology '" + std::string(topology) +
      "'; expected uniform, ring, ring:LABEL, two_group, "
      "or two_group_hierarchical");
}

[[nodiscard]] bool ParseOnOff(std::string_view value,
                              std::string_view option) {
  if (value == "on" || value == "true") {
    return true;
  }
  if (value == "off" || value == "false") {
    return false;
  }
  throw std::invalid_argument(
      std::string(option) +
      " must be on, off, true, or false");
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
    const std::string argument = argv[index];
    const auto require_value = [&]() -> std::string {
      if (index + 1 >= argc) {
        throw std::invalid_argument(argument + " requires a value");
      }
      ++index;
      return argv[index];
    };

    if (argument == "--help" || argument == "-h") {
      mark_once("help");
      options.help = true;
    } else if (argument == "--describe-schema") {
      mark_once("describe-schema");
      options.describe_schema = true;
    } else if (argument == "--workload" || argument == "--builtin") {
      mark_once("workload");
      options.workload = require_value();
    } else if (argument == "--circuit") {
      mark_once("circuit");
      options.circuit_path = require_value();
    } else if (argument == "--qubits") {
      mark_once("qubits");
      options.qubits = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
      options.qubits_supplied = true;
    } else if (argument == "--depth") {
      mark_once("depth");
      options.depth = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
      options.depth_supplied = true;
    } else if (argument == "--active-qubits") {
      mark_once("active-qubits");
      options.active_qubits = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
    } else if (argument == "--epochs") {
      mark_once("epochs");
      options.epochs = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
    } else if (argument == "--seed") {
      mark_once("seed");
      options.seed = ParseUnsigned<std::uint64_t>(
          require_value(), argument);
    } else if (argument == "--precision") {
      mark_once("precision");
      options.precision = sparseq::ParsePrecision(require_value());
    } else if (argument == "--block-bits") {
      mark_once("block-bits");
      options.block_bits = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
    } else if (argument == "--ranks") {
      mark_once("ranks");
      options.ranks = ParseUnsigned<std::uint32_t>(
          require_value(), argument);
    } else if (argument == "--controller-horizon") {
      mark_once("controller-horizon");
      options.controller_horizon = ParseUnsigned<std::size_t>(
          require_value(), argument);
      options.controller_horizon_supplied = true;
    } else if (argument == "--controller-horizons") {
      mark_once("controller-horizons");
      const std::vector<std::string> values =
          SplitCommaList(require_value(), argument);
      options.controller_horizons.reserve(values.size());
      for (const std::string& value : values) {
        options.controller_horizons.push_back(
            ParseUnsigned<std::size_t>(value, argument));
      }
    } else if (argument == "--topology-digest") {
      mark_once("topology-digest");
      options.topology_digest = require_value();
      options.topology_digest_supplied = true;
    } else if (argument == "--topologies") {
      mark_once("topologies");
      options.topology_digests =
          SplitCommaList(require_value(), argument);
    } else if (argument ==
               "--uniform-remote-distance-cost") {
      mark_once("uniform-remote-distance-cost");
      options.policy_options.uniform_remote_distance_cost =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--ring-hop-distance-cost") {
      mark_once("ring-hop-distance-cost");
      options.policy_options.ring_hop_distance_cost =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument ==
        "--hierarchy-intra-group-distance-cost") {
      mark_once("hierarchy-intra-group-distance-cost");
      options.policy_options
          .hierarchy_intra_group_distance_cost =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument ==
        "--hierarchy-inter-group-distance-cost") {
      mark_once("hierarchy-inter-group-distance-cost");
      options.policy_options
          .hierarchy_inter_group_distance_cost =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-density-guard-enabled") {
      mark_once("fallback-density-guard-enabled");
      options.policy_options.fallback_density_guard_enabled =
          ParseOnOff(require_value(), argument);
    } else if (
        argument == "--fallback-density-numerator") {
      mark_once("fallback-density-numerator");
      options.policy_options.fallback_density_numerator =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-density-denominator") {
      mark_once("fallback-density-denominator");
      options.policy_options.fallback_density_denominator =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-routed-byte-weight") {
      mark_once("fallback-routed-byte-weight");
      options.policy_options.fallback_routed_byte_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--fallback-message-weight") {
      mark_once("fallback-message-weight");
      options.policy_options.fallback_message_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-migration-byte-weight") {
      mark_once("fallback-migration-byte-weight");
      options.policy_options.fallback_migration_byte_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-rank-imbalance-weight") {
      mark_once("fallback-rank-imbalance-weight");
      options.policy_options.fallback_rank_imbalance_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-metadata-byte-weight") {
      mark_once("fallback-metadata-byte-weight");
      options.policy_options.fallback_metadata_byte_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-conversion-byte-weight") {
      mark_once("fallback-conversion-byte-weight");
      options.policy_options.fallback_conversion_byte_weight =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--fallback-minimum-savings") {
      mark_once("fallback-minimum-savings");
      options.policy_options.fallback_minimum_savings =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--metadata-bytes-per-block") {
      mark_once("metadata-bytes-per-block");
      options.policy_options.metadata_bytes_per_block =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--metadata-bytes-per-orbit") {
      mark_once("metadata-bytes-per-orbit");
      options.policy_options.metadata_bytes_per_orbit =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--controller-base-time-ns") {
      mark_once("controller-base-time-ns");
      options.policy_options.controller_base_time_ns =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument == "--controller-time-per-orbit-ns") {
      mark_once("controller-time-per-orbit-ns");
      options.policy_options.controller_time_per_orbit_ns =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (
        argument ==
        "--controller-time-per-lookahead-orbit-ns") {
      mark_once("controller-time-per-lookahead-orbit-ns");
      options.policy_options
          .controller_time_per_lookahead_orbit_ns =
          ParseUnsigned<std::uint64_t>(
              require_value(), argument);
    } else if (argument == "--run-id" ||
               argument == "--run-digest") {
      mark_once("run-id");
      options.run_id = require_value();
    } else if (argument == "--provenance-digest" ||
               argument == "--source-digest") {
      mark_once("source-digest");
      options.source_digest = require_value();
    } else if (argument == "--build-digest") {
      mark_once("build-digest");
      options.build_digest = require_value();
    } else if (argument == "--binary-digest") {
      mark_once("binary-digest");
      options.binary_digest = require_value();
    } else if (argument == "--config-digest") {
      mark_once("config-digest");
      options.config_digest = require_value();
    } else if (argument == "--controller-version") {
      mark_once("controller-version");
      options.controller_version = require_value();
    } else if (argument == "--coefficient-digest") {
      mark_once("coefficient-digest");
      options.coefficient_digest = require_value();
    } else if (argument == "--output-format" ||
               argument == "--format") {
      mark_once("output-format");
      options.output_format = require_value();
    } else if (argument == "--timing-mode") {
      mark_once("timing-mode");
      const std::string value = require_value();
      if (value == "measured") {
        options.timing_mode = TimingMode::kMeasured;
      } else if (value == "zero") {
        options.timing_mode = TimingMode::kZero;
      } else {
        throw std::invalid_argument(
            "--timing-mode must be measured or zero");
      }
    } else {
      throw std::invalid_argument("unknown argument: " + argument);
    }
  }
  return options;
}

void ValidateExecutionOptions(const Options& options) {
  RequireNonempty(options.workload, "--workload");
  if (options.qubits == 0U ||
      options.qubits > kMaximumReferenceQubits) {
    throw std::invalid_argument(
        "--qubits must be in [1, 26] for dense reference validation");
  }
  if (options.block_bits > options.qubits) {
    throw std::invalid_argument(
        "--block-bits cannot exceed --qubits");
  }
  if (options.depth == 0U) {
    throw std::invalid_argument("--depth must be positive");
  }
  if (options.epochs == 0U) {
    throw std::invalid_argument("--epochs must be positive");
  }
  if (options.active_qubits > options.qubits) {
    throw std::invalid_argument(
        "--active-qubits cannot exceed --qubits");
  }
  if (options.ranks != 2U && options.ranks != 4U &&
      options.ranks != 8U) {
    throw std::invalid_argument("--ranks must be 2, 4, or 8");
  }
  if (options.output_format != "jsonl" &&
      options.output_format != "csv") {
    throw std::invalid_argument(
        "--output-format must be jsonl or csv");
  }
  RequireNonempty(options.controller_version,
                  "--controller-version");
  if (options.controller_horizon_supplied &&
      !options.controller_horizons.empty()) {
    throw std::invalid_argument(
        "--controller-horizon and --controller-horizons "
        "cannot be combined");
  }
  if (options.topology_digest_supplied &&
      !options.topology_digests.empty()) {
    throw std::invalid_argument(
        "--topology-digest and --topologies cannot be combined");
  }
  if (!options.topology_digest.empty()) {
    RequireNonempty(options.topology_digest,
                    "--topology-digest");
    static_cast<void>(
        ParseTopologyKind(options.topology_digest));
  }
  for (const std::string& topology : options.topology_digests) {
    RequireNonempty(topology, "--topologies");
    static_cast<void>(ParseTopologyKind(topology));
  }
  if (options.policy_options.fallback_density_denominator == 0U ||
      options.policy_options.fallback_density_numerator >
          options.policy_options.fallback_density_denominator) {
    throw std::invalid_argument(
        "fallback density must be a fraction in [0, 1]");
  }
  const std::set<std::size_t> unique_horizons(
      options.controller_horizons.begin(),
      options.controller_horizons.end());
  if (unique_horizons.size() !=
      options.controller_horizons.size()) {
    throw std::invalid_argument(
        "--controller-horizons contains a duplicate value");
  }
  if (!options.run_id.empty()) {
    RequireNonempty(options.run_id, "--run-id");
  }
  if (!options.source_digest.empty()) {
    RequireNonempty(options.source_digest, "--source-digest");
  }
  if (!options.build_digest.empty()) {
    RequireNonempty(options.build_digest, "--build-digest");
  }
  if (!options.binary_digest.empty()) {
    RequireNonempty(options.binary_digest, "--binary-digest");
  }
  if (!options.config_digest.empty()) {
    RequireNonempty(options.config_digest, "--config-digest");
  }
  if (!options.coefficient_digest.empty()) {
    RequireNonempty(options.coefficient_digest,
                    "--coefficient-digest");
  }
}

[[nodiscard]] sparseq::Circuit BuildCircuit(const Options& options) {
  if (options.workload == "ghz") {
    return sparseq::MakeGhzCircuit(options.qubits);
  }
  if (options.workload == "qft") {
    return sparseq::MakeQftCircuit(options.qubits);
  }
  if (options.workload == "qft-seeded") {
    return sparseq::MakeSeededQftCircuit(options.qubits, options.seed);
  }
  if (options.workload == "qaoa-ring" ||
      options.workload == "qaoa") {
    return sparseq::MakeQaoaRingCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "fixed-hamming" ||
      options.workload == "fixed-hamming-weight") {
    return sparseq::MakeFixedHammingWeightCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "reversible") {
    return sparseq::MakeReversibleCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "affine-reversible") {
    return sparseq::MakeAffineReversibleCircuit(
        options.qubits, options.depth, options.seed);
  }
  if (options.workload == "hadamard-prefix") {
    sparseq::Circuit circuit = sparseq::MakeHadamardPrefixCircuit(
        options.qubits, options.active_qubits);
    circuit.seed = options.seed;
    for (std::uint32_t layer = 0U; layer < options.depth; ++layer) {
      const std::uint32_t target = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(layer) + options.seed) %
          options.qubits);
      const double angle =
          0.03125 * static_cast<double>(layer + 1U);
      circuit.gates.push_back(sparseq::Rz(target, angle));
    }
    circuit.Validate();
    return circuit;
  }
  if (options.workload == "phase-heavy") {
    return sparseq::MakePhaseHeavyCircuit(
        options.qubits, options.depth, options.active_qubits,
        options.seed);
  }
  if (options.workload == "heavy-tail-monomial") {
    return sparseq::MakeHeavyTailMonomialCircuit(
        options.qubits, options.depth, options.active_qubits,
        options.seed);
  }
  if (options.workload == "controlled-mixing") {
    return sparseq::MakeControlledMixingCircuit(
        options.qubits, options.depth, options.active_qubits,
        options.seed);
  }
  if (options.workload == "block-monomial-epoch") {
    return sparseq::MakeBlockMonomialEpochCircuit(
        options.qubits, options.block_bits, options.depth,
        options.seed);
  }
  if (options.workload == "monomial-mixing-hybrid") {
    return sparseq::MakeMonomialMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth,
        options.epochs, options.seed);
  }
  if (options.workload ==
      "monomial-local-mixing-hybrid") {
    return sparseq::MakeMonomialLocalMixingHybridCircuit(
        options.qubits, options.block_bits, options.depth,
        options.epochs, options.active_qubits, options.seed);
  }
  if (options.workload == "random") {
    return sparseq::MakeRandomCircuit(
        options.qubits, options.depth, options.seed);
  }
  throw std::invalid_argument("unsupported workload: " +
                              options.workload);
}

[[nodiscard]] std::optional<sparseq::Circuit> LoadExternalCircuit(
    Options& options) {
  if (options.circuit_path.empty()) {
    return std::nullopt;
  }
  sparseq::Circuit circuit =
      sparseq::LoadCircuitJson(options.circuit_path);
  if (options.qubits_supplied &&
      options.qubits != circuit.num_qubits) {
    throw std::invalid_argument(
        "--qubits=" + std::to_string(options.qubits) +
        " does not match --circuit num_qubits=" +
        std::to_string(circuit.num_qubits));
  }
  if (circuit.gates.size() >
      static_cast<std::size_t>(
          std::numeric_limits<std::uint32_t>::max())) {
    throw std::length_error(
        "--circuit gate count does not fit --depth");
  }
  const auto circuit_depth =
      static_cast<std::uint32_t>(circuit.gates.size());
  if (options.depth_supplied && options.depth != circuit_depth) {
    throw std::invalid_argument(
        "--depth=" + std::to_string(options.depth) +
        " does not match --circuit gate count=" +
        std::to_string(circuit_depth));
  }
  options.qubits = circuit.num_qubits;
  options.depth = circuit_depth;
  return circuit;
}

[[nodiscard]] double ToleranceFor(sparseq::Precision precision) noexcept {
  return precision == sparseq::Precision::kFp32 ? 2.0e-5 : 2.0e-12;
}

[[nodiscard]] std::string ToleranceDescription(double tolerance) {
  std::ostringstream stream;
  stream << std::scientific
         << std::setprecision(std::numeric_limits<double>::max_digits10)
         << "relative_l2<=" << tolerance << ";max_abs<=" << tolerance
         << ";squared_fidelity>=1-10*tolerance;support=exact";
  return stream.str();
}

[[nodiscard]] ErrorMetrics ComputeErrorMetrics(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected) {
  if (actual.size() != expected.size() || actual.empty()) {
    throw std::invalid_argument(
        "state vectors have incompatible dimensions");
  }

  long double squared_error = 0.0L;
  long double expected_norm2 = 0.0L;
  long double actual_norm2 = 0.0L;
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
    expected_norm2 += std::norm(expected_value);
    actual_norm2 += std::norm(actual_value);
    overlap += std::conj(expected_value) * actual_value;
    maximum_error = std::max(
        maximum_error, std::abs(actual[index] - expected[index]));
  }
  if (!(expected_norm2 > 0.0L) || !(actual_norm2 > 0.0L)) {
    throw std::runtime_error(
        "state comparison encountered a zero norm");
  }
  const long double raw_fidelity =
      std::norm(overlap) / (expected_norm2 * actual_norm2);
  constexpr long double kFidelityRoundoffSlack = 1.0e-12L;
  if (!std::isfinite(raw_fidelity) ||
      raw_fidelity < -kFidelityRoundoffSlack ||
      raw_fidelity > 1.0L + kFidelityRoundoffSlack) {
    throw std::runtime_error(
        "state comparison produced nonphysical squared fidelity");
  }

  ErrorMetrics metrics;
  metrics.relative_l2 = static_cast<double>(
      std::sqrt(squared_error / expected_norm2));
  metrics.max_absolute_error = maximum_error;
  metrics.squared_fidelity = static_cast<double>(
      std::clamp(raw_fidelity, 0.0L, 1.0L));
  return metrics;
}

[[nodiscard]] std::vector<std::uint64_t> ExactBlockSupport(
    const std::vector<std::complex<double>>& state,
    std::uint32_t block_bits) {
  const std::uint64_t block_size =
      PowerOfTwo(block_bits, "block size");
  if (state.size() >
      static_cast<std::size_t>(
          std::numeric_limits<std::uint64_t>::max())) {
    throw std::overflow_error(
        "state length exceeds support-index encoding");
  }
  const std::uint64_t state_size =
      static_cast<std::uint64_t>(state.size());
  if (state_size == 0U || state_size % block_size != 0U) {
    throw std::logic_error(
        "reference state does not contain complete logical blocks");
  }

  std::vector<std::uint64_t> support;
  const std::uint64_t block_count = state_size / block_size;
  support.reserve(static_cast<std::size_t>(block_count));
  for (std::uint64_t block = 0U; block < block_count; ++block) {
    bool active = false;
    const std::uint64_t begin = block * block_size;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      const std::complex<double>& value =
          state[static_cast<std::size_t>(begin + offset)];
      if (value.real() != 0.0 || value.imag() != 0.0) {
        active = true;
        break;
      }
    }
    if (active) {
      support.push_back(block);
    }
  }
  return support;
}

[[nodiscard]] std::uint64_t SupportMismatchCount(
    const std::vector<std::uint64_t>& actual,
    const std::vector<std::uint64_t>& expected) {
  std::vector<std::uint64_t> difference;
  difference.reserve(actual.size() + expected.size());
  std::set_symmetric_difference(
      actual.begin(), actual.end(), expected.begin(), expected.end(),
      std::back_inserter(difference));
  return static_cast<std::uint64_t>(difference.size());
}

void ValidateProtocolCounters(
    const os::VirtualProtocolCounters& counters) {
  const std::array<std::uint64_t, 13U> violations{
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
  if (std::any_of(violations.begin(), violations.end(),
                  [](std::uint64_t value) { return value != 0U; })) {
    throw std::runtime_error(
        "virtual ownership semantic violation counter is nonzero");
  }
}

[[nodiscard]] std::string ComputeConfigDigest(
    const Options& options, std::string_view circuit_digest) {
  StableHasher hasher;
  hasher.AddString("orbitscale-cli-config-v2");
  hasher.AddString(options.workload);
  hasher.AddUint64(options.qubits);
  hasher.AddUint64(options.depth);
  hasher.AddUint64(options.active_qubits);
  hasher.AddUint64(options.epochs);
  hasher.AddUint64(options.seed);
  hasher.AddString(sparseq::ToString(options.precision));
  hasher.AddUint64(options.block_bits);
  hasher.AddUint64(options.ranks);
  hasher.AddUint64(
      static_cast<std::uint64_t>(options.controller_horizon));
  hasher.AddString(options.topology_digest);
  hasher.AddUint64(
      options.policy_options.uniform_remote_distance_cost);
  hasher.AddUint64(
      options.policy_options.ring_hop_distance_cost);
  hasher.AddUint64(
      options.policy_options
          .hierarchy_intra_group_distance_cost);
  hasher.AddUint64(
      options.policy_options
          .hierarchy_inter_group_distance_cost);
  hasher.AddUint64(
      options.policy_options.fallback_density_guard_enabled
          ? 1U
          : 0U);
  hasher.AddUint64(
      options.policy_options.fallback_density_numerator);
  hasher.AddUint64(
      options.policy_options.fallback_density_denominator);
  hasher.AddUint64(
      options.policy_options.fallback_routed_byte_weight);
  hasher.AddUint64(
      options.policy_options.fallback_message_weight);
  hasher.AddUint64(
      options.policy_options.fallback_migration_byte_weight);
  hasher.AddUint64(
      options.policy_options.fallback_rank_imbalance_weight);
  hasher.AddUint64(
      options.policy_options.fallback_metadata_byte_weight);
  hasher.AddUint64(
      options.policy_options.fallback_conversion_byte_weight);
  hasher.AddUint64(
      options.policy_options.fallback_minimum_savings);
  hasher.AddUint64(
      options.policy_options.metadata_bytes_per_block);
  hasher.AddUint64(
      options.policy_options.metadata_bytes_per_orbit);
  hasher.AddUint64(
      options.policy_options.controller_base_time_ns);
  hasher.AddUint64(
      options.policy_options.controller_time_per_orbit_ns);
  hasher.AddUint64(
      options.policy_options
          .controller_time_per_lookahead_orbit_ns);
  hasher.AddString(TimingModeName(options.timing_mode));
  hasher.AddString(circuit_digest);
  return hasher.Finish("fnv1a64-orbitscale-cli-config-v2:");
}

[[nodiscard]] std::string ComputeCoefficientDigest(
    const sparseq::OrbitPolicyOptions& policy_options) {
  StableHasher hasher;
  hasher.AddString("orbitscale-policy-coefficients-v2");
  hasher.AddUint64(static_cast<std::uint64_t>(
      policy_options.certified_lookahead_epochs));
  hasher.AddUint64(static_cast<std::uint64_t>(
      policy_options.topology_kind));
  hasher.AddUint64(
      policy_options.uniform_remote_distance_cost);
  hasher.AddUint64(policy_options.ring_hop_distance_cost);
  hasher.AddUint64(
      policy_options.hierarchy_intra_group_distance_cost);
  hasher.AddUint64(
      policy_options.hierarchy_inter_group_distance_cost);
  hasher.AddUint64(
      policy_options.fallback_density_guard_enabled ? 1U : 0U);
  hasher.AddUint64(policy_options.fallback_density_numerator);
  hasher.AddUint64(policy_options.fallback_density_denominator);
  hasher.AddUint64(policy_options.fallback_routed_byte_weight);
  hasher.AddUint64(policy_options.fallback_message_weight);
  hasher.AddUint64(
      policy_options.fallback_migration_byte_weight);
  hasher.AddUint64(
      policy_options.fallback_rank_imbalance_weight);
  hasher.AddUint64(
      policy_options.fallback_metadata_byte_weight);
  hasher.AddUint64(
      policy_options.fallback_conversion_byte_weight);
  hasher.AddUint64(policy_options.fallback_minimum_savings);
  hasher.AddUint64(policy_options.metadata_bytes_per_block);
  hasher.AddUint64(policy_options.metadata_bytes_per_orbit);
  hasher.AddUint64(policy_options.controller_base_time_ns);
  hasher.AddUint64(policy_options.controller_time_per_orbit_ns);
  hasher.AddUint64(
      policy_options.controller_time_per_lookahead_orbit_ns);
  return hasher.Finish("fnv1a64-orbitscale-policy-coefficients-v2:");
}

[[nodiscard]] std::string ComputeRunId(
    std::string_view config_digest, std::string_view circuit_digest) {
  StableHasher hasher;
  hasher.AddString("orbitscale-run-id-v2");
  hasher.AddString(config_digest);
  hasher.AddString(circuit_digest);
  return hasher.Finish("fnv1a64-orbitscale-run-v2:");
}

[[nodiscard]] std::string BindMatrixCellIdentity(
    std::string_view domain, std::string_view base,
    std::string_view topology, std::size_t horizon) {
  StableHasher hasher;
  hasher.AddString(domain);
  hasher.AddString(base);
  hasher.AddString(topology);
  hasher.AddUint64(static_cast<std::uint64_t>(horizon));
  return hasher.Finish("fnv1a64-orbitscale-matrix-cell-v2:");
}

[[nodiscard]] std::uint64_t NativeBlockBytes(
    sparseq::Precision precision, std::uint32_t block_bits) {
  const std::uint64_t scalar_bytes =
      precision == sparseq::Precision::kFp32
          ? static_cast<std::uint64_t>(sizeof(float))
          : static_cast<std::uint64_t>(sizeof(double));
  const std::uint64_t complex_bytes = scalar_bytes * 2U;
  const std::uint64_t amplitudes =
      PowerOfTwo(block_bits, "block amplitude count");
  if (amplitudes >
      std::numeric_limits<std::uint64_t>::max() / complex_bytes) {
    throw std::overflow_error("native logical-block bytes overflow");
  }
  return amplitudes * complex_bytes;
}

[[nodiscard]] std::vector<os::VirtualEpochTrace> EvidenceTraces(
    const std::vector<os::VirtualEpochTrace>& measured,
    TimingMode timing_mode) {
  std::vector<os::VirtualEpochTrace> traces = measured;
  for (os::VirtualEpochTrace& epoch : traces) {
    for (os::VirtualOrbitTrace& orbit : epoch.orbits) {
      // The protocol preserves target-bit enumeration order; the evidence
      // seal requires the same logical set in canonical ID order.
      std::sort(orbit.block_member_ids.begin(),
                orbit.block_member_ids.end());
      if (std::adjacent_find(orbit.block_member_ids.begin(),
                             orbit.block_member_ids.end()) !=
          orbit.block_member_ids.end()) {
        throw std::logic_error(
            "virtual trace contains duplicate complete-orbit members");
      }
      if (timing_mode == TimingMode::kZero) {
        orbit.local_kernel_time_ns = 0U;
      }
    }
  }
  return traces;
}

[[nodiscard]] std::vector<os::OrbitEvidenceBundle> Run(
    const Options& options, const sparseq::Circuit& circuit) {
  if (circuit.gates.empty()) {
    throw std::invalid_argument(
        "selected workload produced an empty semantic trace");
  }
  const std::uint64_t state_size =
      PowerOfTwo(options.qubits, "state size");

  sparseq::BackendConfig backend_config;
  backend_config.precision = options.precision;
  backend_config.block_bits = options.block_bits;
  backend_config.max_export_amplitudes = state_size;
  backend_config.gate_trace_reserve = circuit.gates.size();

  os::VirtualRankBackendConfig virtual_config;
  virtual_config.backend = backend_config;
  virtual_config.virtual_ranks = options.ranks;
  virtual_config.maximum_attempts = 3U;
  virtual_config.state_uuid_low ^= options.seed;

  os::VirtualRankBackend virtual_backend(virtual_config);
  sparseq::DenseBackend dense_backend(backend_config);
  virtual_backend.Initialize(options.qubits);
  dense_backend.Initialize(options.qubits);

  const double tolerance = ToleranceFor(options.precision);
  ErrorMetrics final_metrics;
  std::uint64_t final_support_mismatch = 0U;
  for (std::size_t gate_index = 0U;
       gate_index < circuit.gates.size(); ++gate_index) {
    const sparseq::Gate& gate = circuit.gates[gate_index];
    virtual_backend.ApplyGate(gate);
    dense_backend.ApplyGate(gate);
    if (!virtual_backend.ValidateCommittedView()) {
      throw std::runtime_error(
          "virtual committed view failed coherence validation at gate " +
          std::to_string(gate_index));
    }
    ValidateProtocolCounters(virtual_backend.protocol_counters());

    const std::vector<std::complex<double>> actual =
        virtual_backend.ExportState();
    const std::vector<std::complex<double>> expected =
        dense_backend.ExportState();
    const ErrorMetrics metrics =
        ComputeErrorMetrics(actual, expected);
    const std::vector<std::uint64_t> expected_support =
        ExactBlockSupport(expected, options.block_bits);
    const std::vector<std::uint64_t> actual_support =
        virtual_backend.support_snapshot();
    const std::uint64_t support_mismatch =
        SupportMismatchCount(actual_support, expected_support);

    if (!std::isfinite(metrics.relative_l2) ||
        !std::isfinite(metrics.max_absolute_error) ||
        !std::isfinite(metrics.squared_fidelity) ||
        metrics.relative_l2 > tolerance ||
        metrics.max_absolute_error > tolerance ||
        metrics.squared_fidelity < 1.0 - 10.0 * tolerance ||
        support_mismatch != 0U) {
      std::ostringstream message;
      message << std::scientific
              << std::setprecision(
                     std::numeric_limits<double>::max_digits10)
              << "dense differential validation failed at gate "
              << gate_index << " (" << gate.name
              << "): relative_l2=" << metrics.relative_l2
              << ", max_abs=" << metrics.max_absolute_error
              << ", squared_fidelity=" << metrics.squared_fidelity
              << ", support_mismatch=" << support_mismatch
              << ", tolerance=" << tolerance;
      throw std::runtime_error(message.str());
    }
    final_metrics = metrics;
    final_support_mismatch = support_mismatch;
  }

  if (virtual_backend.epoch_traces().size() !=
          circuit.gates.size() ||
      virtual_backend.committed_generation() !=
          static_cast<std::uint64_t>(circuit.gates.size())) {
    throw std::runtime_error(
        "virtual runtime did not commit exactly one epoch per gate");
  }

  const std::string circuit_digest = sparseq::CircuitDigest(circuit);
  os::OrbitEvidenceGeometry geometry;
  geometry.logical_block_count = PowerOfTwo(
      options.qubits - options.block_bits,
      "logical block count");
  geometry.block_bytes =
      NativeBlockBytes(options.precision, options.block_bits);
  geometry.rank_count = options.ranks;
  geometry.num_qubits = options.qubits;
  geometry.block_bits = options.block_bits;
  geometry.precision = options.precision;

  constexpr std::string_view kDefaultTopology = "uniform";
  os::OrbitEvidenceExactness exactness;
  exactness.reference_backend = "cpu_reference_dense";
  exactness.tolerance = ToleranceDescription(tolerance);
  exactness.relative_l2 = final_metrics.relative_l2;
  exactness.max_absolute_error =
      final_metrics.max_absolute_error;
  exactness.squared_fidelity = final_metrics.squared_fidelity;
  exactness.support_mismatch_count = final_support_mismatch;
  exactness.exactness_pass = true;

  const std::vector<os::VirtualEpochTrace> traces =
      EvidenceTraces(virtual_backend.epoch_traces(),
                     options.timing_mode);

  std::vector<std::string> topologies =
      options.topology_digests;
  if (topologies.empty()) {
    topologies.push_back(options.topology_digest.empty()
                             ? std::string(kDefaultTopology)
                             : options.topology_digest);
  }
  std::vector<std::size_t> horizons =
      options.controller_horizons;
  if (horizons.empty()) {
    horizons.push_back(options.controller_horizon);
  }
  const bool matrix =
      topologies.size() > 1U || horizons.size() > 1U;

  std::vector<os::OrbitEvidenceBundle> bundles;
  if (horizons.size() >
      bundles.max_size() / topologies.size()) {
    throw std::length_error(
        "topology/horizon replay matrix is too large");
  }
  bundles.reserve(topologies.size() * horizons.size());
  for (const std::string& topology_digest : topologies) {
    for (const std::size_t horizon : horizons) {
      sparseq::OrbitPolicyOptions policy_options =
          options.policy_options;
      policy_options.certified_lookahead_epochs = horizon;
      policy_options.topology_kind =
          ParseTopologyKind(topology_digest);

      Options digest_options = options;
      digest_options.controller_horizon = horizon;
      digest_options.controller_horizons.clear();
      digest_options.topology_digest = topology_digest;
      digest_options.topology_digests.clear();
      const std::string computed_config =
          ComputeConfigDigest(digest_options, circuit_digest);
      std::string config_digest =
          options.config_digest.empty() ? computed_config
                                        : options.config_digest;
      if (matrix && !options.config_digest.empty()) {
        config_digest = BindMatrixCellIdentity(
            "orbitscale-user-config-matrix-cell-v2",
            options.config_digest, topology_digest, horizon);
      }

      os::OrbitEvidenceProvenance provenance;
      provenance.run_id =
          options.run_id.empty()
              ? ComputeRunId(config_digest, circuit_digest)
              : options.run_id;
      if (matrix && !options.run_id.empty()) {
        provenance.run_id = BindMatrixCellIdentity(
            "orbitscale-user-run-matrix-cell-v2", options.run_id,
            topology_digest, horizon);
      }
      provenance.source_digest =
          options.source_digest.empty()
              ? std::string("git:") + SPARSEQ_GIT_SHA
              : options.source_digest;
      provenance.build_digest =
          options.build_digest.empty()
              ? std::string("core-build:") +
                    SPARSEQ_CORE_BUILD_FINGERPRINT
              : options.build_digest;
      provenance.binary_digest =
          options.binary_digest.empty()
              ? std::string("build-equivalent:") +
                    SPARSEQ_CORE_BUILD_FINGERPRINT
              : options.binary_digest;
      provenance.config_digest = config_digest;
      provenance.circuit_digest = circuit_digest;
      provenance.workload_name = options.workload;
      provenance.seed = options.seed;
      provenance.topology_digest = topology_digest;
      provenance.controller_version =
          options.controller_version + "|" +
          TimingScope(options.timing_mode);
      provenance.coefficient_digest =
          options.coefficient_digest.empty()
              ? ComputeCoefficientDigest(policy_options)
              : options.coefficient_digest;
      provenance.timing_scope =
          options.timing_mode == TimingMode::kZero
              ? "excluded_deterministic_zero"
              : "local_virtual_rank_orbit_kernel_steady_clock_only";

      os::OrbitEvidenceBundle evidence = os::BuildOrbitEvidence(
          traces, geometry, std::move(provenance),
          virtual_backend.protocol_counters(), policy_options,
          exactness);
      os::ValidateOrbitEvidence(evidence);
      bundles.push_back(std::move(evidence));
    }
  }
  return bundles;
}

[[nodiscard]] std::string SerializeBundles(
    const std::vector<os::OrbitEvidenceBundle>& bundles,
    std::string_view output_format) {
  if (bundles.empty()) {
    throw std::invalid_argument(
        "cannot serialize an empty evidence matrix");
  }
  std::string output;
  for (std::size_t index = 0U; index < bundles.size(); ++index) {
    std::string serialized =
        output_format == "jsonl"
            ? os::SerializeOrbitEvidenceJsonl(bundles[index])
            : os::SerializeOrbitEvidenceCsv(bundles[index]);
    if (serialized.empty()) {
      throw std::runtime_error(
          "orbit evidence serializer returned empty output");
    }
    if (output_format == "csv" && index != 0U) {
      const std::size_t header_end = serialized.find('\n');
      if (header_end == std::string::npos) {
        throw std::runtime_error(
            "CSV evidence serializer omitted its header terminator");
      }
      serialized.erase(0U, header_end + 1U);
    }
    if (!output.empty() && output.back() != '\n') {
      output.push_back('\n');
    }
    output += serialized;
  }
  return output;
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
    std::optional<sparseq::Circuit> external_circuit =
        LoadExternalCircuit(options);
    ValidateExecutionOptions(options);
    const sparseq::Circuit circuit =
        external_circuit.has_value()
            ? std::move(*external_circuit)
            : BuildCircuit(options);
    const std::vector<os::OrbitEvidenceBundle> evidence =
        Run(options, circuit);
    std::cout << SerializeBundles(evidence, options.output_format);
    if (!std::cout.good()) {
      throw std::runtime_error("failed to write evidence to stdout");
    }
    std::cerr
        << "orbitscale-run: PASS; timing_mode="
        << TimingModeName(options.timing_mode)
        << "; network_time=not_measured; traffic="
           "emulated_semantic_state_bytes_and_messages\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "orbitscale-run: error: " << error.what() << '\n';
    return 2;
  } catch (...) {
    std::cerr
        << "orbitscale-run: error: non-standard exception\n";
    return 2;
  }
}
