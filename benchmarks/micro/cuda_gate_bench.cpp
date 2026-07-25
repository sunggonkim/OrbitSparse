#include "sparseq/cuda_backend.hpp"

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
#include <optional>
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

using sparseq::BackendConfig;
using sparseq::CudaBackend;
using sparseq::Gate;
using sparseq::Precision;

struct Options {
  std::uint32_t qubits{22U};
  std::size_t warmup{10U};
  std::size_t iterations{100U};
  std::uint64_t seed{20260723U};
  Precision precision{Precision::kFp32};
  bool certified_support{true};
  bool trace_orbit_activity{true};
  bool deferred_monomial_epoch{true};
  bool affine_phase_compiler{false};
  bool block_phase_frame{true};
  bool active_id_orbit_planner{false};
  bool zero_estimator_shadow{false};
  bool internal_all_active_direct_commit{true};
  bool external_all_active_direct_commit{true};
  bool gate_scratch_reuse{true};
  bool final_export{false};
  std::size_t max_deferred_actions{1024U};
  std::optional<std::uint32_t> block_bits;
  std::optional<std::uint32_t> target;
  std::optional<std::uint32_t> target2;
  std::optional<std::uint32_t> control;
  bool control_value{true};
  std::string gate{"x"};
};

struct Provenance {
  std::string device_name;
  std::string hostname;
  std::string build_type;
  std::string build_flags;
  std::string compiler;
  std::string power_profile;
  int cuda_runtime_version{};
  int cuda_driver_version{};
  int compute_major{};
  int compute_minor{};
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
    throw std::out_of_range(std::string(option) + " exceeds size_t range");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] std::uint32_t ParseUint32(std::string_view text,
                                        std::string_view option) {
  const std::uint64_t value = ParseUnsigned(text, option);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range(std::string(option) + " exceeds uint32 range");
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--help") {
      std::cout
          << "usage: cuda_gate_bench [--qubits N] [--warmup N] "
             "[--iterations N] [--seed N] [--precision fp32|fp64] "
             "[--certified-support on|off] "
             "[--trace-orbit-activity on|off] [--gate NAME] "
             "[--deferred-monomial-epoch on|off] "
             "[--affine-phase-compiler on|off] "
             "[--block-phase-frame on|off] "
             "[--active-id-orbit-planner on|off] "
             "[--zero-estimator-shadow on|off] "
             "[--gate-scratch-reuse on|off] "
             "[--final-export on|off] "
             "[--max-deferred-actions N] "
             "[--block-bits N] [--target N] [--target2 N] "
             "[--control N] [--control-value 0|1]\n";
      std::exit(0);
    }
    if (index + 1 >= argc) {
      throw std::invalid_argument(std::string(option) + " requires a value");
    }
    const std::string_view value(argv[++index]);
    if (option == "--qubits") {
      const std::uint64_t parsed = ParseUnsigned(value, option);
      if (parsed < 2U || parsed > 28U) {
        throw std::invalid_argument("--qubits must be in [2, 28]");
      }
      options.qubits = static_cast<std::uint32_t>(parsed);
    } else if (option == "--warmup") {
      options.warmup = ParseSize(value, option);
    } else if (option == "--iterations") {
      options.iterations = ParseSize(value, option);
      if (options.iterations == 0U) {
        throw std::invalid_argument("--iterations must be positive");
      }
    } else if (option == "--seed") {
      options.seed = ParseUnsigned(value, option);
    } else if (option == "--precision") {
      options.precision = sparseq::ParsePrecision(std::string(value));
    } else if (option == "--block-bits") {
      options.block_bits = ParseUint32(value, option);
    } else if (option == "--target") {
      options.target = ParseUint32(value, option);
    } else if (option == "--target2") {
      options.target2 = ParseUint32(value, option);
    } else if (option == "--control") {
      options.control = ParseUint32(value, option);
    } else if (option == "--control-value") {
      if (value == "0") {
        options.control_value = false;
      } else if (value == "1") {
        options.control_value = true;
      } else {
        throw std::invalid_argument("--control-value must be 0 or 1");
      }
    } else if (option == "--gate") {
      options.gate = std::string(value);
    } else if (option == "--certified-support") {
      if (value == "on") {
        options.certified_support = true;
      } else if (value == "off") {
        options.certified_support = false;
      } else {
        throw std::invalid_argument(
            "--certified-support must be 'on' or 'off'");
      }
    } else if (option == "--trace-orbit-activity") {
      if (value == "on") {
        options.trace_orbit_activity = true;
      } else if (value == "off") {
        options.trace_orbit_activity = false;
      } else {
        throw std::invalid_argument(
            "--trace-orbit-activity must be 'on' or 'off'");
      }
    } else if (option == "--deferred-monomial-epoch") {
      if (value == "on") {
        options.deferred_monomial_epoch = true;
      } else if (value == "off") {
        options.deferred_monomial_epoch = false;
      } else {
        throw std::invalid_argument(
            "--deferred-monomial-epoch must be 'on' or 'off'");
      }
    } else if (option == "--affine-phase-compiler") {
      if (value == "on") {
        options.affine_phase_compiler = true;
      } else if (value == "off") {
        options.affine_phase_compiler = false;
      } else {
        throw std::invalid_argument(
            "--affine-phase-compiler must be 'on' or 'off'");
      }
    } else if (option == "--block-phase-frame") {
      if (value == "on") {
        options.block_phase_frame = true;
      } else if (value == "off") {
        options.block_phase_frame = false;
      } else {
        throw std::invalid_argument(
            "--block-phase-frame must be 'on' or 'off'");
      }
    } else if (option == "--active-id-orbit-planner") {
      if (value == "on") {
        options.active_id_orbit_planner = true;
      } else if (value == "off") {
        options.active_id_orbit_planner = false;
      } else {
        throw std::invalid_argument(
            "--active-id-orbit-planner must be 'on' or 'off'");
      }
    } else if (option == "--zero-estimator-shadow") {
      if (value == "on") {
        options.zero_estimator_shadow = true;
      } else if (value == "off") {
        options.zero_estimator_shadow = false;
      } else {
        throw std::invalid_argument(
            "--zero-estimator-shadow must be 'on' or 'off'");
      }
    } else if (option == "--internal-all-active-direct-commit") {
      if (value == "on") {
        options.internal_all_active_direct_commit = true;
      } else if (value == "off") {
        options.internal_all_active_direct_commit = false;
      } else {
        throw std::invalid_argument(
            "--internal-all-active-direct-commit must be 'on' or 'off'");
      }
    } else if (option == "--external-all-active-direct-commit") {
      if (value == "on") {
        options.external_all_active_direct_commit = true;
      } else if (value == "off") {
        options.external_all_active_direct_commit = false;
      } else {
        throw std::invalid_argument(
            "--external-all-active-direct-commit must be 'on' or 'off'");
      }
    } else if (option == "--gate-scratch-reuse") {
      if (value == "on") {
        options.gate_scratch_reuse = true;
      } else if (value == "off") {
        options.gate_scratch_reuse = false;
      } else {
        throw std::invalid_argument(
            "--gate-scratch-reuse must be 'on' or 'off'");
      }
    } else if (option == "--final-export") {
      if (value == "on") {
        options.final_export = true;
      } else if (value == "off") {
        options.final_export = false;
      } else {
        throw std::invalid_argument("--final-export must be 'on' or 'off'");
      }
    } else if (option == "--max-deferred-actions") {
      options.max_deferred_actions = ParseSize(value, option);
      if (options.max_deferred_actions == 0U) {
        throw std::invalid_argument(
            "--max-deferred-actions must be positive");
      }
    } else {
      throw std::invalid_argument("unknown option: " + std::string(option));
    }
  }
  for (const std::optional<std::uint32_t> qubit :
       {options.target, options.target2, options.control}) {
    if (qubit.has_value() && *qubit >= options.qubits) {
      throw std::invalid_argument(
          "target/control qubits must be smaller than --qubits");
    }
  }
  if (options.block_bits.has_value() &&
      (*options.block_bits == 0U || *options.block_bits > options.qubits)) {
    throw std::invalid_argument("--block-bits must be in [1, qubits]");
  }
  return options;
}

[[nodiscard]] Gate MakeGate(const Options& options, std::uint32_t target) {
  const std::complex<double> zero{0.0, 0.0};
  const std::complex<double> one{1.0, 0.0};
  Gate gate;
  gate.name = options.gate;
  if (options.gate == "swap") {
    if (!options.target2.has_value()) {
      throw std::invalid_argument("--gate swap requires --target2");
    }
    gate.targets = {target, *options.target2};
    gate.matrix = {
        one,  zero, zero, zero,
        zero, zero, one,  zero,
        zero, one,  zero, zero,
        zero, zero, zero, one,
    };
  } else {
    gate.targets = {target};
    if (options.gate == "x" || options.gate == "cx") {
      gate.matrix = {zero, one, one, zero};
    } else if (options.gate == "y") {
      gate.matrix = {zero, {0.0, -1.0}, {0.0, 1.0}, zero};
    } else if (options.gate == "z" || options.gate == "cz") {
      gate.matrix = {one, zero, zero, {-1.0, 0.0}};
    } else if (options.gate == "s") {
      gate.matrix = {one, zero, zero, {0.0, 1.0}};
    } else if (options.gate == "heldout_monomial") {
      gate.matrix = {zero, {0.0, 1.0}, {0.0, -1.0}, zero};
    } else if (options.gate == "h") {
      const double scale = 1.0 / std::sqrt(2.0);
      gate.matrix = {{scale, 0.0}, {scale, 0.0},
                     {scale, 0.0}, {-scale, 0.0}};
    } else if (options.gate == "rz") {
      constexpr double angle = 0.44879895051282759;
      gate.matrix = {std::polar(1.0, -angle / 2.0), zero, zero,
                     std::polar(1.0, angle / 2.0)};
    } else {
      throw std::invalid_argument("unsupported --gate value: " +
                                  options.gate);
    }
  }
  if (options.control.has_value()) {
    gate.controls.push_back({*options.control, options.control_value});
  } else if (options.gate == "cx" || options.gate == "cz") {
    throw std::invalid_argument(options.gate + " requires --control");
  }
  return gate;
}

[[nodiscard]] std::vector<std::complex<double>> MakeBlockSparseState(
    std::uint32_t qubits, std::uint32_t block_bits, double block_density,
    std::uint64_t seed, const Gate& gate) {
  const std::uint64_t state_size = std::uint64_t{1} << qubits;
  const std::uint64_t block_size = std::uint64_t{1} << block_bits;
  const std::uint64_t logical_blocks = state_size / block_size;
  const double requested =
      std::ceil(block_density * static_cast<double>(logical_blocks));
  const std::uint64_t active_blocks = std::max<std::uint64_t>(
      1U, std::min<std::uint64_t>(logical_blocks,
                                  static_cast<std::uint64_t>(requested)));
  std::vector<std::uint32_t> stratification_bits;
  for (const std::uint32_t target : gate.targets) {
    if (target >= block_bits) {
      stratification_bits.push_back(target - block_bits);
    }
  }
  for (const sparseq::Control& control : gate.controls) {
    if (control.qubit >= block_bits) {
      stratification_bits.push_back(control.qubit - block_bits);
    }
  }
  std::sort(stratification_bits.begin(), stratification_bits.end());
  stratification_bits.erase(
      std::unique(stratification_bits.begin(), stratification_bits.end()),
      stratification_bits.end());
  const std::size_t stratum_count =
      std::size_t{1} << stratification_bits.size();
  std::vector<std::vector<std::uint64_t>> strata(stratum_count);
  for (std::uint64_t index = 0U; index < logical_blocks; ++index) {
    std::size_t pattern = 0U;
    for (std::size_t bit = 0U; bit < stratification_bits.size(); ++bit) {
      if ((index & (std::uint64_t{1} << stratification_bits[bit])) != 0U) {
        pattern |= std::size_t{1} << bit;
      }
    }
    strata[pattern].push_back(index);
  }
  std::mt19937_64 generator(seed);
  for (auto& stratum : strata) {
    std::shuffle(stratum.begin(), stratum.end(), generator);
  }
  std::vector<std::size_t> stratum_offsets(stratum_count, 0U);
  std::vector<std::uint64_t> logical;
  logical.reserve(static_cast<std::size_t>(active_blocks));
  for (std::uint64_t slot = 0U; slot < active_blocks; ++slot) {
    const std::size_t stratum =
        static_cast<std::size_t>(slot) % stratum_count;
    const std::size_t offset = stratum_offsets[stratum]++;
    if (offset >= strata[stratum].size()) {
      throw std::logic_error("stratified state selection exhausted a stratum");
    }
    logical.push_back(strata[stratum][offset]);
  }

  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size), {0.0, 0.0});
  const double scale = 1.0 / std::sqrt(
                                 static_cast<double>(active_blocks * block_size));
  std::uniform_real_distribution<double> phase_distribution(
      0.0, 2.0 * std::acos(-1.0));
  for (std::uint64_t slot = 0U; slot < active_blocks; ++slot) {
    const std::uint64_t base =
        logical[static_cast<std::size_t>(slot)] * block_size;
    for (std::uint64_t local = 0U; local < block_size; ++local) {
      const double phase = phase_distribution(generator);
      state[static_cast<std::size_t>(base + local)] =
          std::polar(scale, phase);
    }
  }
  return state;
}

[[nodiscard]] std::uint64_t ActiveBlockCount(std::uint32_t qubits,
                                             std::uint32_t block_bits,
                                             double block_density) {
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (qubits - block_bits);
  const double requested =
      std::ceil(block_density * static_cast<double>(logical_blocks));
  return std::max<std::uint64_t>(
      1U, std::min<std::uint64_t>(logical_blocks,
                                  static_cast<std::uint64_t>(requested)));
}

[[nodiscard]] std::vector<std::uint32_t> BlockBitSweep(
    const Options& options) {
  if (options.block_bits.has_value()) {
    return {*options.block_bits};
  }
  const std::uint32_t qubits = options.qubits;
  std::vector<std::uint32_t> values = {
      std::min(4U, qubits), std::min(8U, qubits),
      std::min(12U, qubits)};
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

[[nodiscard]] std::vector<std::uint32_t> TargetSweep(
    const Options& options, std::uint32_t block_bits) {
  if (options.target.has_value()) {
    return {*options.target};
  }
  const std::uint32_t qubits = options.qubits;
  std::vector<std::uint32_t> values = {
      0U, std::min(block_bits - 1U, qubits - 1U),
      std::min(block_bits, qubits - 1U), qubits - 1U};
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

[[nodiscard]] std::string Locality(const std::vector<std::uint32_t>& qubits,
                                   std::uint32_t block_bits) {
  bool has_internal = false;
  bool has_external = false;
  for (const std::uint32_t qubit : qubits) {
    has_internal = has_internal || qubit < block_bits;
    has_external = has_external || qubit >= block_bits;
  }
  if (has_internal && has_external) {
    return "mixed";
  }
  return has_external ? "external" : "internal";
}

[[nodiscard]] std::string ControlLocality(const Gate& gate,
                                          std::uint32_t block_bits) {
  if (gate.controls.empty()) {
    return "none";
  }
  std::vector<std::uint32_t> controls;
  controls.reserve(gate.controls.size());
  for (const sparseq::Control& control : gate.controls) {
    controls.push_back(control.qubit);
  }
  return Locality(controls, block_bits);
}

[[nodiscard]] std::string CaseId(const Options& options, const Gate& gate,
                                 std::uint32_t block_bits,
                                 double requested_density,
                                 std::uint64_t state_seed) {
  return options.gate + "-q" + std::to_string(options.qubits) + "-b" +
         std::to_string(block_bits) + "-t" +
         sparseq::GateTargetSignature(gate) + "-c" +
         sparseq::GateControlSignature(gate) + "-a" +
         std::to_string(ActiveBlockCount(options.qubits, block_bits,
                                         requested_density)) +
         "-s" + std::to_string(state_seed);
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

void EmitRecord(const Options& options, const Provenance& provenance,
                bool sparse_mode, std::uint32_t block_bits,
                const Gate& gate, double requested_density,
                std::uint64_t state_seed, std::size_t iteration,
                std::string_view pre_state_digest,
                double wall_elapsed_ns,
                const sparseq::GateTrace& trace,
                const sparseq::BackendStats& stats) {
  const std::uint64_t logical_blocks =
      std::uint64_t{1} << (options.qubits - block_bits);
  const double input_density =
      static_cast<double>(ActiveBlockCount(options.qubits, block_bits,
                                           requested_density)) /
      static_cast<double>(logical_blocks);
  const double representation_density =
      static_cast<double>(trace.active_blocks) /
      static_cast<double>(logical_blocks);
  const std::string target_signature = sparseq::GateTargetSignature(gate);
  const std::string control_signature = sparseq::GateControlSignature(gate);
  const std::string target_locality = Locality(gate.targets, block_bits);
  const std::string control_locality = ControlLocality(gate, block_bits);
  const std::string case_id =
      CaseId(options, gate, block_bits, requested_density, state_seed);
  std::cout << std::setprecision(17)
            << "{\"schema_version\":1,\"record_type\":\"cuda_gate_raw\""
            << ",\"benchmark\":\"cuda_gate\""
            << ",\"case_id\":\"" << JsonEscape(case_id) << '"'
            << ",\"device\":\"" << JsonEscape(provenance.device_name) << '"'
            << ",\"hostname\":\"" << JsonEscape(provenance.hostname) << '"'
            << ",\"git_sha\":\"" << JsonEscape(SPARSEQ_GIT_SHA) << '"'
            << ",\"version\":\"" << JsonEscape(SPARSEQ_VERSION) << '"'
            << ",\"build_type\":\"" << provenance.build_type << '"'
            << ",\"build_flags\":\"" << provenance.build_flags << '"'
            << ",\"compiler\":\"" << JsonEscape(provenance.compiler) << '"'
            << ",\"cuda_runtime_version\":"
            << provenance.cuda_runtime_version
            << ",\"cuda_driver_version\":" << provenance.cuda_driver_version
            << ",\"compute_capability\":\"" << provenance.compute_major << '.'
            << provenance.compute_minor << '"'
            << ",\"compiled_cuda_architectures\":\""
            << JsonEscape(SPARSEQ_CUDA_ARCHITECTURES) << '"'
            << ",\"power_profile\":\""
            << JsonEscape(provenance.power_profile) << '"'
            << ",\"backend\":\""
            << (sparse_mode ? "block_sparse_cuda" : "dense_cuda") << '"'
            << ",\"implementation_variant\":\""
            << (sparse_mode
                    ? (options.affine_phase_compiler
                           ? "sparse_affine_phase"
                           : (options.certified_support
                                  ? "sparse_gate_algebra"
                                  : "sparse_generic"))
                    : "dense_cuda")
            << '"'
            << ",\"certified_support_fast_path\":"
            << (options.certified_support ? "true" : "false")
            << ",\"internal_all_active_direct_commit\":"
            << (options.internal_all_active_direct_commit ? "true" : "false")
            << ",\"external_all_active_direct_commit\":"
            << (options.external_all_active_direct_commit ? "true" : "false")
            << ",\"gate_scratch_reuse\":"
            << (options.gate_scratch_reuse ? "true" : "false")
            << ",\"trace_orbit_activity\":"
            << (options.trace_orbit_activity ? "true" : "false")
            << ",\"deferred_monomial_epoch\":"
            << (options.deferred_monomial_epoch ? "true" : "false")
            << ",\"affine_phase_compiler\":"
            << (options.affine_phase_compiler ? "true" : "false")
            << ",\"block_phase_frame\":"
            << (options.block_phase_frame ? "true" : "false")
            << ",\"active_id_orbit_planner\":"
            << (options.active_id_orbit_planner ? "true" : "false")
            << ",\"zero_estimator_shadow\":"
            << (options.zero_estimator_shadow ? "true" : "false")
            << ",\"max_deferred_monomial_actions\":"
            << options.max_deferred_actions
            << ",\"precision\":\"" << sparseq::ToString(options.precision)
            << "\",\"qubits\":" << options.qubits
            << ",\"block_bits\":" << block_bits
            << ",\"density\":" << input_density
            << ",\"active_block_ratio\":" << input_density
            << ",\"gate\":\"" << JsonEscape(gate.name) << '"'
            << ",\"algebra_class\":\""
            << sparseq::GateAlgebraClass(gate) << '"'
            << ",\"gate_semantic_digest\":\""
            << sparseq::GateSemanticDigest(gate) << '"'
            << ",\"arity\":" << gate.targets.size()
            << ",\"target_signature\":\""
            << JsonEscape(target_signature) << '"'
            << ",\"target_class\":\"" << target_locality << '"'
            << ",\"target_locality\":\"" << target_locality << '"'
            << ",\"target\":" << gate.targets.front()
            << ",\"target2\":";
  if (gate.targets.size() == 2U) {
    std::cout << gate.targets[1U];
  } else {
    std::cout << "null";
  }
  std::cout << ",\"target_stride\":"
            << (std::uint64_t{1} << gate.targets.front())
            << ",\"control_count\":" << gate.controls.size()
            << ",\"control_signature\":\""
            << JsonEscape(control_signature) << '"'
            << ",\"control_locality\":\"" << control_locality << '"'
            << ",\"requested_block_density\":" << requested_density
            << ",\"input_active_blocks\":"
            << ActiveBlockCount(options.qubits, block_bits, requested_density)
            << ",\"realized_output_block_density\":"
            << representation_density
            << ",\"representation_block_density\":"
            << representation_density
            << ",\"warmups\":" << options.warmup
            << ",\"iterations\":" << options.iterations
            << ",\"warmup_iterations\":" << options.warmup
            << ",\"measured_iterations\":" << options.iterations
            << ",\"iteration\":" << iteration
            << ",\"seed\":" << state_seed
            << ",\"pre_state_policy\":\"fresh_backend_import_per_iteration\""
            << ",\"pre_state_digest\":\""
            << JsonEscape(pre_state_digest) << '\"'
            << ",\"gate_trace_reserve\":1"
            << ",\"timing_scope\":\"host_wall_Backend::ApplyGate\""
            << ",\"elapsed_ns\":" << wall_elapsed_ns
            << ",\"cuda_event_region_ns\":"
            << (trace.data_motion ==
                            sparseq::DataMotionKind::kMetadataProgramAppend &&
                        !trace.metadata_program_flushed
                    ? 0.0
                    : trace.elapsed_ns)
            << ",\"metadata_program_append_ns\":"
            << (trace.data_motion ==
                            sparseq::DataMotionKind::kMetadataProgramAppend &&
                        !trace.metadata_program_flushed
                    ? trace.elapsed_ns
                    : 0.0)
            << ",\"metadata_program_boundary_ns\":"
            << (trace.metadata_program_flushed ? trace.elapsed_ns : 0.0)
            << ",\"candidate_orbits\":" << trace.candidate_orbits
            << ",\"candidate_blocks\":" << trace.candidate_blocks
            << ",\"eligible_orbits\":" << trace.eligible_orbits
            << ",\"skipped_zero_orbits\":" << trace.skipped_zero_orbits
            << ",\"support_proof\":\""
            << sparseq::ToString(trace.support_proof) << '"'
            << ",\"orbit_activity_traced\":"
            << (trace.orbit_activity_traced ? "true" : "false")
            << ",\"data_motion\":\""
            << sparseq::ToString(trace.data_motion) << '"'
            << ",\"payload_stationary\":"
            << (trace.payload_stationary ? "true" : "false")
            << ",\"payload_traffic_exact\":"
            << (trace.payload_traffic_exact ? "true" : "false")
            << ",\"directory_materialized\":"
            << (trace.directory_materialized ? "true" : "false")
            << ",\"phase_frame_materialized\":"
            << (trace.phase_frame_materialized ? "true" : "false")
            << ",\"finiteness_certificate_scanned\":"
            << (trace.finiteness_certificate_scanned ? "true" : "false")
            << ",\"metadata_program_flushed\":"
            << (trace.metadata_program_flushed ? "true" : "false")
            << ",\"payload_bytes_read\":" << trace.payload_bytes_read
            << ",\"payload_bytes_written\":" << trace.payload_bytes_written
            << ",\"metadata_bytes_read\":" << trace.metadata_bytes_read
            << ",\"metadata_bytes_written\":"
            << trace.metadata_bytes_written
            << ",\"metadata_epoch_depth\":" << trace.metadata_epoch_depth
            << ",\"metadata_program_actions_pending\":"
            << trace.metadata_program_actions_pending
            << ",\"metadata_program_actions_flushed\":"
            << trace.metadata_program_actions_flushed
            << ",\"estimator_authority\":\""
            << sparseq::ToString(trace.estimator_authority) << '"'
            << ",\"zero_estimator_prediction_valid\":"
            << (trace.zero_estimator_prediction_valid ? "true" : "false")
            << ",\"zero_estimator_observation_valid\":"
            << (trace.zero_estimator_observation_valid ? "true" : "false")
            << ",\"predicted_candidate_zero_block_ratio\":";
  if (trace.zero_estimator_prediction_valid) {
    std::cout << trace.predicted_candidate_zero_block_ratio;
  } else {
    std::cout << "null";
  }
  std::cout << ",\"observed_candidate_zero_block_ratio\":";
  if (trace.zero_estimator_observation_valid) {
    std::cout << trace.observed_candidate_zero_block_ratio;
  } else {
    std::cout << "null";
  }
  std::cout << ",\"estimator_model_maturity\":";
  if (trace.zero_estimator_prediction_valid) {
    std::cout << trace.estimator_model_maturity;
  } else {
    std::cout << "null";
  }
  std::cout
            << ",\"zero_estimator_elapsed_ns\":"
            << trace.zero_estimator_elapsed_ns
            << ",\"zero_estimator_observations\":"
            << trace.zero_estimator_observations
            << ",\"trace_input_active_blocks\":"
            << trace.input_active_blocks
            << ",\"active_blocks\":" << trace.active_blocks
            << ",\"current_allocated_bytes\":" << trace.allocated_bytes
            << ",\"peak_allocated_bytes\":" << stats.peak_allocated_bytes
            << "}\n";
}

void EmitFinalizeRecord(
    const Options& options, const Provenance& provenance, bool sparse_mode,
    std::uint32_t block_bits, const Gate& gate, double requested_density,
    std::uint64_t state_seed, std::string_view pre_state_digest,
    double metadata_finalize_elapsed_ns,
    double state_export_elapsed_ns,
    const std::vector<std::complex<double>>* state,
    const sparseq::BackendStats& stats) {
  const std::string case_id =
      CaseId(options, gate, block_bits, requested_density, state_seed);
  std::cout << std::setprecision(17)
            << "{\"schema_version\":1"
            << ",\"record_type\":\"cuda_gate_finalize\""
            << ",\"benchmark\":\"cuda_gate\""
            << ",\"case_id\":\"" << JsonEscape(case_id) << '"'
            << ",\"device\":\"" << JsonEscape(provenance.device_name) << '"'
            << ",\"hostname\":\"" << JsonEscape(provenance.hostname) << '"'
            << ",\"git_sha\":\"" << JsonEscape(SPARSEQ_GIT_SHA) << '"'
            << ",\"version\":\"" << JsonEscape(SPARSEQ_VERSION) << '"'
            << ",\"build_type\":\"" << provenance.build_type << '"'
            << ",\"build_flags\":\"" << provenance.build_flags << '"'
            << ",\"compiler\":\"" << JsonEscape(provenance.compiler) << '"'
            << ",\"cuda_runtime_version\":"
            << provenance.cuda_runtime_version
            << ",\"cuda_driver_version\":" << provenance.cuda_driver_version
            << ",\"compute_capability\":\"" << provenance.compute_major << '.'
            << provenance.compute_minor << '"'
            << ",\"compiled_cuda_architectures\":\""
            << JsonEscape(SPARSEQ_CUDA_ARCHITECTURES) << '"'
            << ",\"power_profile\":\""
            << JsonEscape(provenance.power_profile) << '"'
            << ",\"backend\":\""
            << (sparse_mode ? "block_sparse_cuda" : "dense_cuda") << '"'
            << ",\"implementation_variant\":\""
            << (sparse_mode
                    ? (options.affine_phase_compiler
                           ? "sparse_affine_phase"
                           : (options.certified_support
                                  ? "sparse_gate_algebra"
                                  : "sparse_generic"))
                    : "dense_cuda")
            << "\",\"certified_support_fast_path\":"
            << (options.certified_support ? "true" : "false")
            << ",\"internal_all_active_direct_commit\":"
            << (options.internal_all_active_direct_commit ? "true" : "false")
            << ",\"external_all_active_direct_commit\":"
            << (options.external_all_active_direct_commit ? "true" : "false")
            << ",\"trace_orbit_activity\":"
            << (options.trace_orbit_activity ? "true" : "false")
            << ",\"deferred_monomial_epoch\":"
            << (options.deferred_monomial_epoch ? "true" : "false")
            << ",\"affine_phase_compiler\":"
            << (options.affine_phase_compiler ? "true" : "false")
            << ",\"block_phase_frame\":"
            << (options.block_phase_frame ? "true" : "false")
            << ",\"active_id_orbit_planner\":"
            << (options.active_id_orbit_planner ? "true" : "false")
            << ",\"zero_estimator_shadow\":"
            << (options.zero_estimator_shadow ? "true" : "false")
            << ",\"max_deferred_monomial_actions\":"
            << options.max_deferred_actions
            << ",\"precision\":\"" << sparseq::ToString(options.precision)
            << "\",\"qubits\":" << options.qubits
            << ",\"block_bits\":" << block_bits
            << ",\"gate\":\"" << JsonEscape(gate.name) << '"'
            << ",\"arity\":" << gate.targets.size()
            << ",\"algebra_class\":\""
            << sparseq::GateAlgebraClass(gate) << '"'
            << ",\"gate_semantic_digest\":\""
            << sparseq::GateSemanticDigest(gate) << '"'
            << ",\"target_signature\":\""
            << JsonEscape(sparseq::GateTargetSignature(gate)) << '"'
            << ",\"control_count\":" << gate.controls.size()
            << ",\"control_signature\":\""
            << JsonEscape(sparseq::GateControlSignature(gate)) << '"'
            << ",\"requested_block_density\":" << requested_density
            << ",\"seed\":" << state_seed
            << ",\"pre_state_policy\":\"fresh_backend_import_per_iteration\""
            << ",\"pre_state_digest\":\""
            << JsonEscape(pre_state_digest) << '\"'
            << ",\"warmup_iterations\":" << options.warmup
            << ",\"measured_iterations\":" << options.iterations
            << ",\"gate_trace_reserve\":" << options.iterations
            << ",\"timing_scope\":\"host_wall_Finalize_plus_optional_ExportState\""
            << ",\"final_export_enabled\":"
            << (options.final_export ? "true" : "false")
            << ",\"elapsed_ns\":"
            << (metadata_finalize_elapsed_ns + state_export_elapsed_ns)
            << ",\"metadata_finalize_elapsed_ns\":"
            << metadata_finalize_elapsed_ns
            << ",\"state_export_elapsed_ns\":"
            << state_export_elapsed_ns
            << ",\"finalization_actions\":" << stats.finalization_actions
            << ",\"finalization_metadata_bytes_read\":"
            << stats.finalization_metadata_bytes_read
            << ",\"finalization_metadata_bytes_written\":"
            << stats.finalization_metadata_bytes_written
            << ",\"final_state_amplitudes\":"
            << (state == nullptr ? 0U : state->size())
            << ",\"final_state_digest\":";
  if (state == nullptr) {
    std::cout << "null";
  } else {
    std::cout << '"' << StateDigest(*state) << '"';
  }
  std::cout
            << ",\"peak_allocated_bytes\":" << stats.peak_allocated_bytes
            << "}\n";
}

void RunCase(const Options& options, const Provenance& provenance,
             bool sparse_mode, std::uint32_t block_bits, std::uint32_t target,
             double density, std::uint64_t case_seed) {
  BackendConfig config;
  config.precision = options.precision;
  config.block_bits = block_bits;
  config.trace_nonzero_amplitudes = false;
  config.enable_certified_support_fast_path = options.certified_support;
  config.trace_orbit_activity = options.trace_orbit_activity;
  config.enable_deferred_monomial_epoch =
      options.deferred_monomial_epoch;
  config.enable_affine_phase_compiler =
      options.affine_phase_compiler;
  config.enable_block_phase_frame = options.block_phase_frame;
  config.enable_active_id_orbit_planner =
      options.active_id_orbit_planner;
  config.enable_zero_estimator_shadow =
      options.zero_estimator_shadow;
  config.enable_internal_all_active_direct_commit =
      options.internal_all_active_direct_commit;
  config.enable_external_all_active_direct_commit =
      options.external_all_active_direct_commit;
  config.enable_gate_scratch_reuse = options.gate_scratch_reuse;
  config.max_deferred_monomial_actions =
      options.max_deferred_actions;
  config.max_export_amplitudes =
      options.final_export ? (std::uint64_t{1} << options.qubits) : 1U;
  config.gate_trace_reserve = options.iterations;
  const Gate gate = MakeGate(options, target);
  gate.Validate(options.qubits);
  const std::vector<std::complex<double>> state = MakeBlockSparseState(
      options.qubits, block_bits, density, case_seed, gate);
  const std::string pre_state_digest = StateDigest(state);
  // A mixing gate changes its input support.  Restore the identical state
  // outside the timed interval for every warmup and sample so a row measures
  // one fixed gate/pre-state pair rather than an alternating gate sequence.
  // The JSON provenance makes this boundary machine-checkable downstream.
  for (std::size_t iteration = 0U; iteration < options.warmup; ++iteration) {
    BackendConfig warmup_config = config;
    warmup_config.gate_trace_reserve = 1U;
    CudaBackend warmup_backend(warmup_config, sparse_mode);
    warmup_backend.Initialize(options.qubits);
    warmup_backend.ImportState(state);
    warmup_backend.ApplyGate(gate);
    warmup_backend.Finalize();
  }
  for (std::size_t iteration = 0U; iteration < options.iterations;
       ++iteration) {
    BackendConfig measurement_config = config;
    measurement_config.gate_trace_reserve = 1U;
    CudaBackend backend(measurement_config, sparse_mode);
    backend.Initialize(options.qubits);
    backend.ImportState(state);
    const auto start = std::chrono::steady_clock::now();
    backend.ApplyGate(gate);
    const auto stop = std::chrono::steady_clock::now();
    const double wall_elapsed_ns =
        std::chrono::duration<double, std::nano>(stop - start).count();
    EmitRecord(options, provenance, sparse_mode, block_bits, gate, density,
               case_seed, iteration, pre_state_digest, wall_elapsed_ns,
               backend.stats().gate_traces.back(),
               backend.stats());
  }
  BackendConfig finalize_config = config;
  finalize_config.gate_trace_reserve = 1U;
  CudaBackend backend(finalize_config, sparse_mode);
  backend.Initialize(options.qubits);
  backend.ImportState(state);
  backend.ApplyGate(gate);
  const auto finalize_start = std::chrono::steady_clock::now();
  backend.Finalize();
  const auto finalize_stop = std::chrono::steady_clock::now();
  const double metadata_finalize_elapsed_ns =
      std::chrono::duration<double, std::nano>(finalize_stop - finalize_start)
          .count();
  std::vector<std::complex<double>> final_state;
  double state_export_elapsed_ns = 0.0;
  if (options.final_export) {
    const auto export_start = std::chrono::steady_clock::now();
    final_state = backend.ExportState();
    const auto export_stop = std::chrono::steady_clock::now();
    state_export_elapsed_ns =
        std::chrono::duration<double, std::nano>(export_stop - export_start)
            .count();
  }
  EmitFinalizeRecord(
      options, provenance, sparse_mode, block_bits, gate, density, case_seed,
      pre_state_digest, metadata_finalize_elapsed_ns, state_export_elapsed_ns,
      options.final_export ? &final_state : nullptr, backend.stats());
}

[[nodiscard]] Provenance ReadProvenance(const cudaDeviceProp& properties) {
  Provenance provenance;
  provenance.device_name = properties.name;
  provenance.compute_major = properties.major;
  provenance.compute_minor = properties.minor;
  std::array<char, 256U> hostname{};
  if (gethostname(hostname.data(), hostname.size()) == 0) {
    hostname.back() = '\0';
    provenance.hostname = hostname.data();
  } else {
    provenance.hostname = "unknown";
  }
#ifdef NDEBUG
  provenance.build_type = "release";
  provenance.build_flags =
      "NDEBUG;CXX20;CUDA20;-O3;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
      "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#else
  provenance.build_type = "debug";
  provenance.build_flags =
      "assertions;CXX20;CUDA20;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
      "fingerprint=" SPARSEQ_CUDA_BUILD_FINGERPRINT;
#endif
  provenance.compiler = __VERSION__;
  const char* const configured_power_profile =
      std::getenv("SPARSEQ_POWER_PROFILE");
  provenance.power_profile = configured_power_profile == nullptr
                                 ? "unknown"
                                 : configured_power_profile;
  const cudaError_t runtime_status =
      cudaRuntimeGetVersion(&provenance.cuda_runtime_version);
  if (runtime_status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaRuntimeGetVersion failed: ") +
                             cudaGetErrorString(runtime_status));
  }
  const cudaError_t driver_status =
      cudaDriverGetVersion(&provenance.cuda_driver_version);
  if (driver_status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaDriverGetVersion failed: ") +
                             cudaGetErrorString(driver_status));
  }
  return provenance;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
      std::cerr << "no CUDA device is available\n";
      return 77;
    }
    cudaDeviceProp properties{};
    const cudaError_t property_status = cudaGetDeviceProperties(&properties, 0);
    if (property_status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") +
                               cudaGetErrorString(property_status));
    }
    const Provenance provenance = ReadProvenance(properties);
    const std::vector<double> densities = {1.0 / 64.0, 1.0 / 16.0, 0.25,
                                           1.0};
    std::uint64_t case_index = 0U;
    for (const std::uint32_t block_bits : BlockBitSweep(options)) {
      for (const std::uint32_t target :
           TargetSweep(options, block_bits)) {
        for (const double density : densities) {
          for (const bool sparse_mode : {false, true}) {
            RunCase(options, provenance, sparse_mode, block_bits, target,
                    density, options.seed + case_index);
          }
          ++case_index;
        }
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "cuda_gate_bench: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
