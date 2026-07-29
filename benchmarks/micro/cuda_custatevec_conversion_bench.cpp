#include "sparseq/cuda_backend.hpp"
#include "sparseq/custatevec_backend.hpp"

#include <cuda_runtime_api.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_VERSION
#define SPARSEQ_VERSION "unknown"
#endif

#ifndef SPARSEQ_CUDA_ARCHITECTURES
#define SPARSEQ_CUDA_ARCHITECTURES "unknown"
#endif

#ifndef SPARSEQ_CUDA_BUILD_FINGERPRINT
#define SPARSEQ_CUDA_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT
#define SPARSEQ_CUQUANTUM_BUILD_FINGERPRINT "unknown"
#endif

#ifndef SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT
#define SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT "unknown"
#endif

constexpr std::string_view kTimingScope =
    "host_wall_CudaBackend::ExportState_plus_"
    "CuStateVecBackend::Initialize_plus_ImportState";
constexpr std::string_view kStateDigestMethod =
    "fnv1a64-complex128-components-le-v1";

using sparseq::BackendConfig;
using sparseq::CudaBackend;
using sparseq::CuStateVecBackend;
using sparseq::Precision;

struct Options {
  std::uint32_t qubits{20U};
  std::uint32_t block_bits{12U};
  double density{0.25};
  std::size_t warmup{10U};
  std::size_t iterations{100U};
  std::uint64_t seed{20260726U};
  Precision precision{Precision::kFp32};
  bool trace_orbit_activity{true};
  bool affine_phase_compiler{false};
  bool active_id_orbit_planner{false};
};

struct Provenance {
  std::string device_name;
  std::string hostname;
  std::string build_type;
  std::string build_flags;
  std::string compiler;
  std::string power_profile;
  std::string custatevec_version;
  int device_ordinal{};
  int cuda_runtime_version{};
  int cuda_driver_version{};
  int compute_major{};
  int compute_minor{};
  std::uint64_t device_global_memory_bytes{};
};

struct ConversionObservation {
  double elapsed_ns{};
  std::string sparse_export_state_digest;
  std::string dense_import_state_digest;
  std::uint64_t dense_peak_allocated_bytes{};
};

[[nodiscard]] std::uint64_t ParseUnsigned(std::string_view text,
                                          std::string_view option) {
  std::uint64_t value = 0U;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  return value;
}

[[nodiscard]] std::size_t ParseSize(std::string_view text,
                                    std::string_view option) {
  const std::uint64_t value = ParseUnsigned(text, option);
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] std::uint32_t ParseUint32(std::string_view text,
                                        std::string_view option) {
  const std::uint64_t value = ParseUnsigned(text, option);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds uint32_t");
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] double ParseDensity(std::string_view text) {
  double value = 0.0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      !std::isfinite(value) || value <= 0.0 || value > 1.0) {
    throw std::invalid_argument(
        "--density requires a finite value in (0, 1]");
  }
  return value;
}

[[nodiscard]] bool ParseOnOff(std::string_view text,
                              std::string_view option) {
  if (text == "on") {
    return true;
  }
  if (text == "off") {
    return false;
  }
  throw std::invalid_argument(std::string(option) +
                              " must be 'on' or 'off'");
}

[[nodiscard]] Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--help") {
      std::cout
          << "usage: cuda_custatevec_conversion_bench "
             "[--qubits N] [--block-bits N] [--density R] "
             "[--precision fp32|fp64] [--warmup N] "
             "[--iterations N] [--seed N] "
             "[--trace-orbit-activity on|off] "
             "[--affine-phase-compiler on|off] "
             "[--active-id-orbit-planner on|off]\n"
             "\n"
             "Production defaults are 10 warm-up and 100 measured "
             "host-staged conversions. SPARSEQ_POWER_PROFILE must identify "
             "the active power/clock profile. Policy defaults are "
             "trace-orbit-activity=on, affine-phase-compiler=off, and "
             "active-id-orbit-planner=off.\n";
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::invalid_argument(std::string(option) + " requires a value");
    }
    const std::string_view value(argv[++index]);
    if (option == "--qubits") {
      options.qubits = ParseUint32(value, option);
    } else if (option == "--block-bits") {
      options.block_bits = ParseUint32(value, option);
    } else if (option == "--density") {
      options.density = ParseDensity(value);
    } else if (option == "--precision") {
      options.precision = sparseq::ParsePrecision(std::string(value));
    } else if (option == "--warmup") {
      options.warmup = ParseSize(value, option);
    } else if (option == "--iterations") {
      options.iterations = ParseSize(value, option);
    } else if (option == "--seed") {
      options.seed = ParseUnsigned(value, option);
    } else if (option == "--trace-orbit-activity") {
      options.trace_orbit_activity = ParseOnOff(value, option);
    } else if (option == "--affine-phase-compiler") {
      options.affine_phase_compiler = ParseOnOff(value, option);
    } else if (option == "--active-id-orbit-planner") {
      options.active_id_orbit_planner = ParseOnOff(value, option);
    } else {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  if (options.qubits == 0U || options.qubits > 28U) {
    throw std::invalid_argument("--qubits must be in [1, 28]");
  }
  if (options.block_bits > options.qubits) {
    throw std::invalid_argument("--block-bits must be in [0, qubits]");
  }
  if (options.iterations == 0U) {
    throw std::invalid_argument("--iterations must be positive");
  }
  return options;
}

[[nodiscard]] std::uint64_t ActiveBlockCount(const Options& options) {
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (options.qubits - options.block_bits);
  const double requested =
      std::ceil(options.density * static_cast<double>(logical_blocks));
  return std::max<std::uint64_t>(
      1U, std::min(logical_blocks, static_cast<std::uint64_t>(requested)));
}

[[nodiscard]] std::vector<std::complex<double>> MakeBlockSparseState(
    const Options& options) {
  const std::uint64_t state_size = std::uint64_t{1} << options.qubits;
  const std::uint64_t block_size =
      std::uint64_t{1} << options.block_bits;
  const std::uint64_t logical_blocks = state_size / block_size;
  const std::uint64_t active_blocks = ActiveBlockCount(options);
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size), {0.0, 0.0});

  // An odd affine multiplier is a bijection over the power-of-two logical
  // block space. It gives reproducible, distributed block IDs without a
  // second O(logical_blocks) shuffle allocation.
  const std::uint64_t multiplier =
      (options.seed * 0x9e3779b97f4a7c15ULL) | 1U;
  const std::uint64_t offset =
      (options.seed ^ 0xd1b54a32d192ed03ULL) &
      (logical_blocks - 1U);
  std::mt19937_64 generator(options.seed);
  std::uniform_real_distribution<double> phase_distribution(
      0.0, 2.0 * std::acos(-1.0));
  const double scale =
      1.0 / std::sqrt(static_cast<double>(active_blocks * block_size));

  for (std::uint64_t slot = 0U; slot < active_blocks; ++slot) {
    const std::uint64_t logical =
        (multiplier * slot + offset) & (logical_blocks - 1U);
    const std::uint64_t base = logical * block_size;
    for (std::uint64_t local = 0U; local < block_size; ++local) {
      const double phase = phase_distribution(generator);
      std::complex<double> value = std::polar(scale, phase);
      if (options.precision == Precision::kFp32) {
        value = {
            static_cast<double>(static_cast<float>(value.real())),
            static_cast<double>(static_cast<float>(value.imag())),
        };
      }
      state[static_cast<std::size_t>(base + local)] = value;
    }
  }
  return state;
}

[[nodiscard]] std::string StateDigest(
    const std::vector<std::complex<double>>& state) {
  constexpr std::uint64_t kOffset = 1469598103934665603ULL;
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t digest = kOffset;
  for (const std::complex<double> value : state) {
    for (const double component : {value.real(), value.imag()}) {
      std::uint64_t bits = std::bit_cast<std::uint64_t>(component);
      for (std::uint32_t byte = 0U; byte < 8U; ++byte) {
        digest ^= bits & 0xffU;
        digest *= kPrime;
        bits >>= 8U;
      }
    }
  }
  constexpr char kHex[] = "0123456789abcdef";
  std::string result(16U, '0');
  for (std::size_t index = 0U; index < result.size(); ++index) {
    const std::size_t shift = (result.size() - index - 1U) * 4U;
    result[index] = kHex[(digest >> shift) & 0xfU];
  }
  return "fnv1a64:" + result;
}

[[nodiscard]] std::string JsonEscape(std::string_view input) {
  std::string result;
  result.reserve(input.size());
  constexpr char kHex[] = "0123456789abcdef";
  for (const char raw_character : input) {
    const auto character = static_cast<unsigned char>(raw_character);
    if (character == static_cast<unsigned char>('"') ||
        character == static_cast<unsigned char>('\\')) {
      result.push_back('\\');
      result.push_back(static_cast<char>(character));
    } else if (character < 0x20U) {
      result += "\\u00";
      result += kHex[character >> 4U];
      result += kHex[character & 0x0fU];
    } else {
      result.push_back(static_cast<char>(character));
    }
  }
  return result;
}

[[nodiscard]] std::string RuntimeBuildType() {
#ifdef NDEBUG
  return "release";
#else
  return "debug";
#endif
}

[[nodiscard]] std::string RuntimeBuildFlags() {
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

[[nodiscard]] Provenance ReadProvenance() {
  Provenance provenance;
  cudaError_t status = cudaGetDevice(&provenance.device_ordinal);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDevice failed: ") +
                             cudaGetErrorString(status));
  }
  cudaDeviceProp properties{};
  status = cudaGetDeviceProperties(&properties, provenance.device_ordinal);
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string("cudaGetDeviceProperties failed: ") +
        cudaGetErrorString(status));
  }
  provenance.device_name = properties.name;
  provenance.compute_major = properties.major;
  provenance.compute_minor = properties.minor;
  provenance.device_global_memory_bytes =
      static_cast<std::uint64_t>(properties.totalGlobalMem);

  std::array<char, 256U> hostname{};
  if (gethostname(hostname.data(), hostname.size()) == 0) {
    hostname.back() = '\0';
    provenance.hostname = hostname.data();
  } else {
    provenance.hostname = "unknown";
  }
  provenance.build_type = RuntimeBuildType();
  provenance.build_flags = RuntimeBuildFlags();
  provenance.compiler = __VERSION__;

  const char* const power_profile = std::getenv("SPARSEQ_POWER_PROFILE");
  if (power_profile == nullptr || std::string_view(power_profile).empty() ||
      std::string_view(power_profile) == "unknown") {
    throw std::invalid_argument(
        "SPARSEQ_POWER_PROFILE must identify the active power/clock profile");
  }
  provenance.power_profile = power_profile;

  status = cudaRuntimeGetVersion(&provenance.cuda_runtime_version);
  if (status != cudaSuccess || provenance.cuda_runtime_version <= 0) {
    throw std::runtime_error(
        std::string("cudaRuntimeGetVersion failed: ") +
        cudaGetErrorString(status));
  }
  status = cudaDriverGetVersion(&provenance.cuda_driver_version);
  if (status != cudaSuccess || provenance.cuda_driver_version <= 0) {
    throw std::runtime_error(
        std::string("cudaDriverGetVersion failed: ") +
        cudaGetErrorString(status));
  }
  const sparseq::CuStateVecLibraryVersion version =
      CuStateVecBackend::LibraryVersion();
  provenance.custatevec_version = version.ToString();
  return provenance;
}

[[nodiscard]] BackendConfig MakeConfig(const Options& options) {
  BackendConfig config;
  config.precision = options.precision;
  config.block_bits = options.block_bits;
  config.trace_nonzero_amplitudes = false;
  config.trace_orbit_activity = options.trace_orbit_activity;
  config.enable_certified_support_fast_path = true;
  config.enable_internal_all_active_direct_commit = true;
  config.enable_external_all_active_direct_commit = true;
  config.enable_external_diagonal_support_fast_path = true;
  config.enable_gate_scratch_reuse = true;
  config.enable_deferred_monomial_epoch = true;
  config.enable_affine_phase_compiler = options.affine_phase_compiler;
  config.enable_block_phase_frame = true;
  config.enable_active_id_orbit_planner = options.active_id_orbit_planner;
  config.enable_sorted_inverse_publication_fast_path = true;
  config.enable_zero_estimator_shadow = false;
  config.max_deferred_monomial_actions = 1024U;
  config.max_export_amplitudes = std::uint64_t{1} << options.qubits;
  config.gate_trace_reserve = 1U;
  return config;
}

[[nodiscard]] ConversionObservation ObserveConversion(
    const CudaBackend& sparse, const BackendConfig& config,
    const Options& options, std::string_view expected_state_digest) {
  std::unique_ptr<CuStateVecBackend> dense;
  std::vector<std::complex<double>> exported;
  const auto start = std::chrono::steady_clock::now();
  exported = sparse.ExportState();
  dense = std::make_unique<CuStateVecBackend>(config);
  dense->Initialize(options.qubits);
  dense->ImportState(exported);
  const auto stop = std::chrono::steady_clock::now();

  ConversionObservation observation;
  observation.elapsed_ns =
      std::chrono::duration<double, std::nano>(stop - start).count();
  observation.sparse_export_state_digest = StateDigest(exported);
  if (observation.sparse_export_state_digest != expected_state_digest) {
    throw std::runtime_error(
        "sparse ExportState digest differs from the imported source state");
  }
  exported.clear();
  exported.shrink_to_fit();
  const std::vector<std::complex<double>> imported = dense->ExportState();
  observation.dense_import_state_digest = StateDigest(imported);
  if (observation.dense_import_state_digest != expected_state_digest) {
    throw std::runtime_error(
        "cuStateVec ImportState did not preserve the source-state digest");
  }
  observation.dense_peak_allocated_bytes =
      dense->stats().peak_allocated_bytes;
  return observation;
}

void EmitRecord(const Options& options, const Provenance& provenance,
                std::size_t iteration, std::string_view case_id,
                std::string_view source_state_digest,
                const ConversionObservation& observation,
                const CudaBackend& sparse) {
  const std::uint64_t state_size = std::uint64_t{1} << options.qubits;
  const std::uint64_t block_size =
      std::uint64_t{1} << options.block_bits;
  const std::uint64_t logical_blocks = state_size / block_size;
  const std::uint64_t active_blocks = ActiveBlockCount(options);
  const double realized_density =
      static_cast<double>(active_blocks) /
      static_cast<double>(logical_blocks);
  const std::uint64_t device_complex_bytes =
      options.precision == Precision::kFp32 ? 8U : 16U;
  const std::uint64_t sparse_payload_bytes =
      active_blocks * block_size * device_complex_bytes;
  const std::uint64_t sparse_index_bytes =
      active_blocks * static_cast<std::uint64_t>(sizeof(std::uint64_t));
  const std::uint64_t sparse_phase_bytes =
      active_blocks * static_cast<std::uint64_t>(sizeof(std::uint32_t));
  const std::uint64_t dense_payload_bytes =
      state_size * device_complex_bytes;
  const std::uint64_t host_staging_bytes =
      state_size *
      static_cast<std::uint64_t>(sizeof(std::complex<double>));
  const std::uint64_t estimated_transfer_bytes =
      sparse_payload_bytes + sparse_index_bytes + sparse_phase_bytes +
      dense_payload_bytes;
  const bool production_protocol =
      options.warmup == 10U && options.iterations == 100U;

  std::cout << std::setprecision(17)
            << "{\"schema_version\":1"
            << ",\"record_type\":\"cuda_custatevec_conversion_raw\""
            << ",\"benchmark\":\"cuda_custatevec_conversion\""
            << ",\"case_id\":\"" << JsonEscape(case_id) << '"'
            << ",\"source_backend\":\"block_sparse_cuda\""
            << ",\"destination_backend\":\"dense_cuquantum\""
            << ",\"backend\":\"block_sparse_cuda_to_dense_cuquantum\""
            << ",\"implementation_variant\":\"host_staged_exact\""
            << ",\"precision\":\"" << sparseq::ToString(options.precision)
            << "\",\"qubits\":" << options.qubits
            << ",\"block_bits\":" << options.block_bits
            << ",\"requested_block_density\":" << options.density
            << ",\"active_block_ratio\":" << realized_density
            << ",\"active_blocks\":" << active_blocks
            << ",\"logical_blocks\":" << logical_blocks
            << ",\"block_amplitudes\":" << block_size
            << ",\"seed\":" << options.seed
            << ",\"warmup_iterations\":" << options.warmup
            << ",\"measured_iterations\":" << options.iterations
            << ",\"iteration\":" << iteration
            << ",\"production_protocol\":"
            << (production_protocol ? "true" : "false")
            << ",\"pre_state_policy\":\"fixed_sparse_source_per_case\""
            << ",\"timing_scope\":\"" << kTimingScope << '"'
            << ",\"elapsed_ns\":" << observation.elapsed_ns
            << ",\"source_state_digest\":\""
            << JsonEscape(source_state_digest) << '"'
            << ",\"sparse_export_state_digest\":\""
            << JsonEscape(observation.sparse_export_state_digest) << '"'
            << ",\"dense_import_state_digest\":\""
            << JsonEscape(observation.dense_import_state_digest) << '"'
            << ",\"state_digest_method\":\"" << kStateDigestMethod << '"'
            << ",\"state_digest_verified\":true"
            << ",\"host_staging_bytes\":" << host_staging_bytes
            << ",\"sparse_payload_bytes\":" << sparse_payload_bytes
            << ",\"sparse_index_bytes\":" << sparse_index_bytes
            << ",\"sparse_phase_bytes\":" << sparse_phase_bytes
            << ",\"dense_payload_bytes\":" << dense_payload_bytes
            << ",\"estimated_transfer_bytes\":" << estimated_transfer_bytes
            << ",\"sparse_peak_allocated_bytes\":"
            << sparse.stats().peak_allocated_bytes
            << ",\"dense_peak_allocated_bytes\":"
            << observation.dense_peak_allocated_bytes
            << ",\"gate_trace_reserve\":1"
            << ",\"certified_support_fast_path\":true"
            << ",\"internal_all_active_direct_commit\":true"
            << ",\"external_all_active_direct_commit\":true"
            << ",\"external_diagonal_support_fast_path\":true"
            << ",\"trace_orbit_activity\":"
            << (options.trace_orbit_activity ? "true" : "false")
            << ",\"deferred_monomial_epoch\":true"
            << ",\"affine_phase_compiler\":"
            << (options.affine_phase_compiler ? "true" : "false")
            << ",\"block_phase_frame\":true"
            << ",\"active_id_orbit_planner\":"
            << (options.active_id_orbit_planner ? "true" : "false")
            << ",\"sorted_inverse_publication_fast_path\":true"
            << ",\"gate_scratch_reuse\":true"
            << ",\"zero_estimator_shadow\":false"
            << ",\"max_deferred_monomial_actions\":1024"
            << ",\"device\":\"" << JsonEscape(provenance.device_name) << '"'
            << ",\"device_ordinal\":" << provenance.device_ordinal
            << ",\"device_global_memory_bytes\":"
            << provenance.device_global_memory_bytes
            << ",\"hostname\":\"" << JsonEscape(provenance.hostname) << '"'
            << ",\"git_sha\":\"" << JsonEscape(SPARSEQ_GIT_SHA) << '"'
            << ",\"version\":\"" << JsonEscape(SPARSEQ_VERSION) << '"'
            << ",\"build_type\":\"" << provenance.build_type << '"'
            << ",\"build_flags\":\""
            << JsonEscape(provenance.build_flags) << '"'
            << ",\"benchmark_build_fingerprint\":\""
            << JsonEscape(SPARSEQ_CONVERSION_BENCH_BUILD_FINGERPRINT) << '"'
            << ",\"compiler\":\"" << JsonEscape(provenance.compiler) << '"'
            << ",\"cuda_runtime_version\":"
            << provenance.cuda_runtime_version
            << ",\"cuda_driver_version\":"
            << provenance.cuda_driver_version
            << ",\"compute_capability\":\""
            << provenance.compute_major << '.' << provenance.compute_minor
            << "\",\"compiled_cuda_architectures\":\""
            << JsonEscape(SPARSEQ_CUDA_ARCHITECTURES) << '"'
            << ",\"custatevec_version\":\""
            << JsonEscape(provenance.custatevec_version) << '"'
            << ",\"power_profile\":\""
            << JsonEscape(provenance.power_profile) << "\"}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count == 0) {
      std::cerr << "no CUDA device is available\n";
      return 77;
    }
    const Provenance provenance = ReadProvenance();
    const BackendConfig config = MakeConfig(options);
    const std::vector<std::complex<double>> state =
        MakeBlockSparseState(options);
    const std::string source_state_digest = StateDigest(state);

    CudaBackend sparse(config, true);
    sparse.Initialize(options.qubits);
    sparse.ImportState(state);
    const std::size_t observed_active_blocks =
        sparse.ExportPhysicalLogicalIdsForTesting().size();
    if (observed_active_blocks !=
        static_cast<std::size_t>(ActiveBlockCount(options))) {
      throw std::runtime_error(
          "sparse backend realized a different active-block count");
    }

    for (std::size_t iteration = 0U; iteration < options.warmup;
         ++iteration) {
      static_cast<void>(ObserveConversion(
          sparse, config, options, source_state_digest));
    }

    const std::string case_id =
        "cuda-custatevec-conversion-q" +
        std::to_string(options.qubits) + "-b" +
        std::to_string(options.block_bits) + "-a" +
        std::to_string(ActiveBlockCount(options)) + "-s" +
        std::to_string(options.seed) + "-" +
        sparseq::ToString(options.precision);
    for (std::size_t iteration = 0U; iteration < options.iterations;
         ++iteration) {
      const ConversionObservation observation = ObserveConversion(
          sparse, config, options, source_state_digest);
      EmitRecord(options, provenance, iteration, case_id,
                 source_state_digest, observation, sparse);
    }
  } catch (const std::exception& error) {
    std::cerr << "cuda_custatevec_conversion_bench: "
              << error.what() << '\n';
    return 1;
  }
  return 0;
}
