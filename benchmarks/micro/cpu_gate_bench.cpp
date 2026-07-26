#include <array>
#include <algorithm>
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
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <unistd.h>

#include "sparseq/backend.hpp"
#include "sparseq/block_sparse_backend.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/types.hpp"
#include "sparseq/workloads.hpp"

#ifndef SPARSEQ_CORE_BUILD_FINGERPRINT
#define SPARSEQ_CORE_BUILD_FINGERPRINT "unknown"
#endif

namespace {

constexpr std::size_t kDefaultWarmups = 10;
constexpr std::size_t kDefaultIterations = 100;
constexpr std::uint32_t kDefaultQubits = 18;
constexpr std::uint32_t kPreferredBlockBits = 10;
constexpr double kRzAngle = 0.44879895051282759;  // pi / 7

struct Options {
  std::uint32_t qubits{kDefaultQubits};
  std::optional<std::uint32_t> block_bits;
  std::size_t warmups{kDefaultWarmups};
  std::size_t iterations{kDefaultIterations};
  std::vector<double> densities{1.0 / 64.0, 1.0 / 16.0, 1.0 / 4.0,
                                1.0};
  std::vector<sparseq::Precision> precisions{sparseq::Precision::kFp32,
                                             sparseq::Precision::kFp64};
  bool show_help{false};
};

struct GateCase {
  sparseq::Gate gate;
  std::string_view target_class;
};

[[nodiscard]] std::string_view BuildType() noexcept {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

[[nodiscard]] std::string BuildFlags() {
#ifdef NDEBUG
  constexpr std::string_view flags =
      "NDEBUG;CXX20;-O3;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror";
#else
  constexpr std::string_view flags =
      "assertions;CXX20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror";
#endif
  return std::string(flags) + ";fingerprint=" +
         SPARSEQ_CORE_BUILD_FINGERPRINT;
}

[[nodiscard]] std::string JsonEscape(std::string_view value) {
  std::string escaped;
  escaped.reserve(value.size());
  constexpr char kHex[] = "0123456789abcdef";
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        escaped += "\\\"";
        break;
      case '\\':
        escaped += "\\\\";
        break;
      case '\b':
        escaped += "\\b";
        break;
      case '\f':
        escaped += "\\f";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        if (character < 0x20U) {
          escaped += "\\u00";
          escaped += kHex[character >> 4U];
          escaped += kHex[character & 0x0fU];
        } else {
          escaped += static_cast<char>(character);
        }
        break;
    }
  }
  return escaped;
}

[[nodiscard]] const std::string& Hostname() {
  static const std::string hostname = [] {
    std::array<char, 256> buffer{};
    if (gethostname(buffer.data(), buffer.size() - 1U) != 0) {
      return std::string("unknown");
    }
    return std::string(buffer.data());
  }();
  return hostname;
}

[[nodiscard]] const std::string& PowerProfile() {
  static const std::string profile = [] {
    const char* const configured = std::getenv("SPARSEQ_POWER_PROFILE");
    return configured == nullptr ? std::string("unknown")
                                 : std::string(configured);
  }();
  return profile;
}

[[nodiscard]] std::string_view RequireValue(int argc, char** argv,
                                            int* argument,
                                            std::string_view option) {
  if (*argument + 1 >= argc) {
    throw std::invalid_argument(std::string(option) + " requires a value");
  }
  ++(*argument);
  return argv[*argument];
}

template <typename Unsigned>
[[nodiscard]] Unsigned ParseUnsigned(std::string_view value,
                                     std::string_view option) {
  static_assert(std::is_unsigned_v<Unsigned>);
  Unsigned parsed{};
  const char* const begin = value.data();
  const char* const end = begin + value.size();
  const auto [position, error] = std::from_chars(begin, end, parsed);
  if (error != std::errc{} || position != end) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  return parsed;
}

[[nodiscard]] double ParseDensity(std::string_view value) {
  std::string owned(value);
  char* end = nullptr;
  const double density = std::strtod(owned.c_str(), &end);
  if (end != owned.c_str() + owned.size() || !std::isfinite(density) ||
      !(density > 0.0) || density > 1.0) {
    throw std::invalid_argument("densities must be finite values in (0, 1]");
  }
  return density;
}

[[nodiscard]] std::vector<double> ParseDensities(std::string_view value) {
  std::vector<double> densities;
  std::size_t begin = 0;
  while (begin <= value.size()) {
    const std::size_t comma = value.find(',', begin);
    const std::size_t end =
        comma == std::string_view::npos ? value.size() : comma;
    if (end == begin) {
      throw std::invalid_argument("density list contains an empty value");
    }
    densities.push_back(ParseDensity(value.substr(begin, end - begin)));
    if (comma == std::string_view::npos) {
      break;
    }
    begin = comma + 1U;
  }
  if (densities.empty()) {
    throw std::invalid_argument("density list must not be empty");
  }
  return densities;
}

[[nodiscard]] std::vector<sparseq::Precision> ParsePrecisions(
    std::string_view value) {
  if (value == "both") {
    return {sparseq::Precision::kFp32, sparseq::Precision::kFp64};
  }
  return {sparseq::ParsePrecision(std::string(value))};
}

[[nodiscard]] Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int argument = 1; argument < argc; ++argument) {
    const std::string_view option(argv[argument]);
    if (option == "--help" || option == "-h") {
      options.show_help = true;
    } else if (option == "--qubits") {
      options.qubits = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &argument, option), option);
    } else if (option == "--block-bits") {
      options.block_bits = ParseUnsigned<std::uint32_t>(
          RequireValue(argc, argv, &argument, option), option);
    } else if (option == "--warmup" || option == "--warmups") {
      options.warmups = ParseUnsigned<std::size_t>(
          RequireValue(argc, argv, &argument, option), option);
    } else if (option == "--iterations") {
      options.iterations = ParseUnsigned<std::size_t>(
          RequireValue(argc, argv, &argument, option), option);
    } else if (option == "--densities") {
      options.densities =
          ParseDensities(RequireValue(argc, argv, &argument, option));
    } else if (option == "--precision") {
      options.precisions =
          ParsePrecisions(RequireValue(argc, argv, &argument, option));
    } else {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  return options;
}

void PrintUsage(std::ostream& output) {
  output
      << "Usage: cpu_gate_bench [options]\n"
      << "  --qubits N             state-vector qubits (default: 18)\n"
      << "  --block-bits N         amplitudes per block as log2; default min(10, N-1)\n"
      << "  --warmup N             untimed repetitions (default: 10)\n"
      << "  --iterations N         measured repetitions (default: 100)\n"
      << "  --densities D,...      requested block occupancy in (0,1]\n"
      << "  --precision fp32|fp64|both (default: both)\n";
}

void ValidateOptions(const Options& options, std::uint32_t block_bits) {
  if (options.qubits < 2U || options.qubits >= 63U) {
    throw std::invalid_argument("--qubits must be in [2, 62]");
  }
  if (block_bits == 0U || block_bits >= options.qubits) {
    throw std::invalid_argument(
        "--block-bits must leave at least one low and one high target");
  }
  if (options.iterations == 0U) {
    throw std::invalid_argument("--iterations must be greater than zero");
  }
}

[[nodiscard]] std::size_t CheckedStateSize(std::uint32_t qubits) {
  const std::uint64_t size64 = std::uint64_t{1} << qubits;
  if (size64 > std::numeric_limits<std::size_t>::max() ||
      size64 > std::numeric_limits<std::size_t>::max() /
                   sizeof(std::complex<double>)) {
    throw std::length_error("benchmark state size is not representable");
  }
  const std::size_t size = static_cast<std::size_t>(size64);
  const std::vector<std::complex<double>> empty;
  if (size > empty.max_size()) {
    throw std::length_error("benchmark state exceeds vector capacity");
  }
  return size;
}

[[nodiscard]] std::uint64_t ActiveBlockCount(double requested_density,
                                             std::uint64_t logical_blocks) {
  const long double scaled =
      static_cast<long double>(requested_density) *
      static_cast<long double>(logical_blocks);
  const long double rounded = std::round(scaled);
  const long double bounded =
      std::clamp(rounded, 1.0L, static_cast<long double>(logical_blocks));
  return static_cast<std::uint64_t>(bounded);
}

[[nodiscard]] std::vector<std::complex<double>> MakeBlockSparseState(
    std::size_t state_size, std::uint32_t block_bits,
    std::uint64_t active_blocks) {
  const std::uint64_t block_size = std::uint64_t{1} << block_bits;
  std::vector<std::complex<double>> state(state_size);
  const double amplitude =
      1.0 / std::sqrt(static_cast<double>(active_blocks));
  for (std::uint64_t block = 0; block < active_blocks; ++block) {
    const std::uint64_t index = block * block_size;
    state[static_cast<std::size_t>(index)] = {amplitude, 0.0};
  }
  return state;
}

[[nodiscard]] std::vector<GateCase> MakeGateCases(std::uint32_t qubits) {
  const std::uint32_t high_target = qubits - 1U;
  std::vector<GateCase> cases;
  cases.push_back({sparseq::Rz(0, kRzAngle), "low"});
  cases.push_back({sparseq::Hadamard(high_target), "high"});
  cases.push_back({sparseq::PauliX(high_target), "high"});
  return cases;
}

[[nodiscard]] std::unique_ptr<sparseq::Backend> MakeBackend(
    std::string_view backend, const sparseq::BackendConfig& config) {
  if (backend == "cpu_reference") {
    return std::make_unique<sparseq::DenseBackend>(config);
  }
  if (backend == "block_sparse") {
    return std::make_unique<sparseq::BlockSparseBackend>(config);
  }
  throw std::logic_error("unknown benchmark backend");
}

void EmitMeasurement(const sparseq::Backend& backend,
                     const sparseq::BackendConfig& config,
                     std::uint32_t qubits, std::uint32_t block_bits,
                     double active_block_ratio, const GateCase& gate_case,
                     double elapsed_ns, std::size_t iteration,
                     std::size_t warmups, std::size_t measured_iterations,
                     std::size_t gate_trace_reserve) {
  const auto& stats = backend.stats();
  if (stats.structural_false_zero_events != 0U) {
    throw std::runtime_error(
        "CPU benchmark caught a structural false-zero decision");
  }
  const std::uint64_t allocated_bytes = stats.gate_traces.empty()
                                            ? 0U
                                            : stats.gate_traces.back().allocated_bytes;
  std::cout << "{\"schema_version\":1,\"record_type\":\"measurement\""
            << ",\"benchmark\":\"cpu_gate\",\"backend\":\""
            << backend.name()
            << "\",\"precision\":\"" << sparseq::ToString(backend.precision())
            << "\",\"qubits\":" << qubits << ",\"block_bits\":"
            << block_bits << ",\"density\":" << active_block_ratio
            << ",\"active_block_ratio\":" << active_block_ratio
            << ",\"gate\":\"" << gate_case.gate.name
            << "\",\"algebra_class\":\""
            << sparseq::GateAlgebraClass(gate_case.gate)
            << "\",\"gate_semantic_digest\":\""
            << sparseq::GateSemanticDigest(gate_case.gate)
            << "\",\"arity\":" << gate_case.gate.targets.size()
            << ",\"target_signature\":\""
            << sparseq::GateTargetSignature(gate_case.gate)
            << "\",\"target_class\":\"" << gate_case.target_class
            << "\",\"elapsed_ns\":" << elapsed_ns
            << ",\"iteration\":" << iteration
            << ",\"warmup_iterations\":" << warmups
            << ",\"measured_iterations\":" << measured_iterations
            << ",\"seed\":0"
            << ",\"allocated_bytes\":" << allocated_bytes
            << ",\"peak_allocated_bytes\":" << stats.peak_allocated_bytes
            << ",\"structural_zero_authority\":\""
            << sparseq::ToString(stats.structural_zero_authority) << '"'
            << ",\"structural_zero_decisions\":"
            << stats.structural_zero_decisions
            << ",\"structural_false_zero_events\":"
            << stats.structural_false_zero_events
            << ",\"git_sha\":\"" << JsonEscape(SPARSEQ_GIT_SHA) << "\""
            << ",\"version\":\"" << JsonEscape(SPARSEQ_VERSION) << "\""
            << ",\"hostname\":\"" << JsonEscape(Hostname()) << "\""
            << ",\"power_profile\":\"" << JsonEscape(PowerProfile()) << "\""
            << ",\"build_type\":\"" << BuildType() << "\""
            << ",\"compiler\":\"" << JsonEscape(__VERSION__) << "\""
            << ",\"build_flags\":\"" << JsonEscape(BuildFlags()) << "\""
            << ",\"target\":" << gate_case.gate.targets.front()
            << ",\"target_stride\":"
            << (std::uint64_t{1} << gate_case.gate.targets.front())
            << ",\"control_count\":" << gate_case.gate.controls.size()
            << ",\"control_signature\":\""
            << sparseq::GateControlSignature(gate_case.gate) << '"'
            << ",\"gate_trace_reserve\":" << gate_trace_reserve
            << ",\"certified_support_fast_path\":"
            << (config.enable_certified_support_fast_path ? "true" : "false")
            << ",\"internal_all_active_direct_commit\":"
            << (config.enable_internal_all_active_direct_commit ? "true" : "false")
            << ",\"external_all_active_direct_commit\":"
            << (config.enable_external_all_active_direct_commit ? "true" : "false")
            << ",\"trace_orbit_activity\":"
            << (config.trace_orbit_activity ? "true" : "false")
            << ",\"deferred_monomial_epoch\":"
            << (config.enable_deferred_monomial_epoch ? "true" : "false")
            << ",\"affine_phase_compiler\":"
            << (config.enable_affine_phase_compiler ? "true" : "false")
            << ",\"block_phase_frame\":"
            << (config.enable_block_phase_frame ? "true" : "false")
            << ",\"active_id_orbit_planner\":"
            << (config.enable_active_id_orbit_planner ? "true" : "false")
            << ",\"max_deferred_monomial_actions\":"
            << config.max_deferred_monomial_actions
            << ",\"timing_scope\":\"one Backend::ApplyGate call; state import excluded\"}\n";
}

void RunCase(std::string_view backend_name,
             const sparseq::BackendConfig& config, std::uint32_t qubits,
             std::span<const std::complex<double>> initial_state,
             double active_block_ratio, const GateCase& gate_case,
             std::size_t warmups, std::size_t iterations) {
  std::unique_ptr<sparseq::Backend> backend =
      MakeBackend(backend_name, config);
  backend->Initialize(qubits);

  for (std::size_t warmup = 0; warmup < warmups; ++warmup) {
    backend->ImportState(initial_state);
    backend->ApplyGate(gate_case.gate);
  }

  for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
    backend->ImportState(initial_state);
    const auto begin = std::chrono::steady_clock::now();
    backend->ApplyGate(gate_case.gate);
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ns =
        std::chrono::duration<double, std::nano>(end - begin).count();
    EmitMeasurement(*backend, config, qubits, config.block_bits,
                    active_block_ratio, gate_case, elapsed_ns, iteration,
                    warmups, iterations, config.gate_trace_reserve);
  }
}

void Run(const Options& options, std::uint32_t block_bits) {
  const std::size_t state_size = CheckedStateSize(options.qubits);
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (options.qubits - block_bits);
  const std::vector<GateCase> gate_cases = MakeGateCases(options.qubits);
  constexpr std::string_view backends[] = {"cpu_reference", "block_sparse"};

  std::cout << std::setprecision(17);
  for (const sparseq::Precision precision : options.precisions) {
    sparseq::BackendConfig config;
    config.precision = precision;
    config.block_bits = block_bits;
    config.trace_nonzero_amplitudes = false;
    config.gate_trace_reserve = 1U;

    for (const double requested_density : options.densities) {
      const std::uint64_t active_blocks =
          ActiveBlockCount(requested_density, logical_blocks);
      const double active_block_ratio =
          static_cast<double>(active_blocks) /
          static_cast<double>(logical_blocks);
      const std::vector<std::complex<double>> state = MakeBlockSparseState(
          state_size, block_bits, active_blocks);

      for (const GateCase& gate_case : gate_cases) {
        for (const std::string_view backend : backends) {
          RunCase(backend, config, options.qubits, state, active_block_ratio,
                  gate_case, options.warmups, options.iterations);
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    if (options.show_help) {
      PrintUsage(std::cout);
      return 0;
    }
    if (options.qubits < 2U) {
      throw std::invalid_argument("--qubits must be in [2, 62]");
    }
    const std::uint32_t block_bits = options.block_bits.value_or(
        std::min(kPreferredBlockBits, options.qubits - 1U));
    ValidateOptions(options, block_bits);
    Run(options, block_bits);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "cpu_gate_bench: " << error.what() << '\n';
    return 1;
  }
}
