#include "sparseq/cuda_backend.hpp"
#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"
#include "sparseq/workloads.hpp"

#include <cuda_runtime_api.h>
#include <mpi.h>

#include <chrono>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Complex = std::complex<double>;

struct Options {
  std::uint32_t qubits{20U};
  std::uint32_t depth{4U};
  std::uint32_t block_bits{8U};
  std::uint64_t seed{41U};
  std::filesystem::path output{"-"};
  std::filesystem::path circuit_path{};
  std::string workload{"mix"};
  bool verify{true};
};

void CheckMpi(int code, const char* what) {
  if (code != MPI_SUCCESS) throw std::runtime_error(what);
}

std::uint64_t ParseU64(std::string_view text, const char* name) {
  std::size_t consumed = 0U;
  const std::string value(text);
  const std::uint64_t parsed = std::stoull(value, &consumed, 10);
  if (consumed != value.size()) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return parsed;
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    auto value = [&](const char* name) -> std::string_view {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(name) + " requires a value");
      }
      ++index;
      return argv[index];
    };
    if (argument == "--qubits") {
      options.qubits = static_cast<std::uint32_t>(ParseU64(value("--qubits"),
                                                            "--qubits"));
    } else if (argument == "--depth") {
      options.depth = static_cast<std::uint32_t>(ParseU64(value("--depth"),
                                                           "--depth"));
    } else if (argument == "--block-bits") {
      options.block_bits = static_cast<std::uint32_t>(
          ParseU64(value("--block-bits"), "--block-bits"));
    } else if (argument == "--seed") {
      options.seed = ParseU64(value("--seed"), "--seed");
    } else if (argument == "--output") {
      options.output = std::string(value("--output"));
    } else if (argument == "--circuit") {
      options.circuit_path = std::string(value("--circuit"));
    } else if (argument == "--workload") {
      options.workload = std::string(value("--workload"));
    } else if (argument == "--no-verify") {
      options.verify = false;
    } else if (argument == "--help") {
      std::cout << "orbitsparse-mpi-dense-baseline [--circuit FILE] --qubits N --depth N "
                   "--block-bits B --seed S --workload mix|internal-local "
                   "--output FILE [--no-verify]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + std::string(argument));
    }
  }
  if (options.circuit_path.empty() && (options.qubits < 2U || options.qubits >= 31U ||
      options.block_bits >= options.qubits)) {
    throw std::invalid_argument("invalid dense baseline geometry");
  }
  if (options.workload != "mix" && options.workload != "internal-local") {
    throw std::invalid_argument("unsupported workload");
  }
  return options;
}

std::vector<sparseq::Gate> BuildFixture(const Options& options) {
  if (!options.circuit_path.empty()) {
    return sparseq::LoadCircuitJson(options.circuit_path).gates;
  }
  if (options.workload == "internal-local") {
    std::vector<sparseq::Gate> gates;
    for (std::uint32_t step = 0U; step < options.depth; ++step) {
      gates.push_back(sparseq::Hadamard(step % options.block_bits));
      if ((step % 2U) == 1U && options.block_bits >= 2U) {
        gates.push_back(sparseq::Rbs(step % options.block_bits,
                                     (step + 1U) % options.block_bits,
                                     0.37 + 0.01 * static_cast<double>(step)));
      }
    }
    sparseq::Circuit circuit{options.qubits, options.seed, std::move(gates)};
    circuit.Validate();
    return circuit.gates;
  }
  const std::uint32_t external = options.qubits - options.block_bits;
  std::vector<sparseq::Gate> gates;
  const std::uint32_t first_external = options.block_bits;
  for (std::uint32_t step = 0U; step < options.depth; ++step) {
    const std::uint32_t target =
        first_external + (step % std::min(external, 3U));
    gates.push_back(sparseq::Hadamard(target));
    gates.push_back(sparseq::Hadamard(step % options.block_bits));
    if (external >= 2U && (step % 2U) == 1U) {
      gates.push_back(sparseq::Rbs(first_external, first_external + 1U,
                                   0.37 + 0.01 * static_cast<double>(step)));
    }
  }
  sparseq::Circuit circuit{options.qubits, options.seed, std::move(gates)};
  circuit.Validate();
  return circuit.gates;
}

double RelativeL2(const std::vector<Complex>& actual,
                  const std::vector<Complex>& expected) {
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::infinity();
  }
  long double error = 0.0L;
  long double norm = 0.0L;
  for (std::size_t index = 0U; index < actual.size(); ++index) {
    error += static_cast<long double>(std::norm(actual[index] - expected[index]));
    norm += static_cast<long double>(std::norm(expected[index]));
  }
  return norm == 0.0L ? std::sqrt(static_cast<double>(error))
                      : std::sqrt(static_cast<double>(error / norm));
}

}  // namespace

int main(int argc, char** argv) {
  CheckMpi(MPI_Init(&argc, &argv), "MPI_Init");
  int rank = 0;
  int world = 0;
  MPI_Comm local_comm = MPI_COMM_NULL;
  try {
    CheckMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    CheckMpi(MPI_Comm_size(MPI_COMM_WORLD, &world), "MPI_Comm_size");
    Options options = ParseOptions(argc, argv);
    if (!options.circuit_path.empty()) {
      const sparseq::Circuit circuit =
          sparseq::LoadCircuitJson(options.circuit_path);
      options.qubits = circuit.num_qubits;
      options.seed = circuit.seed;
      if (options.block_bits == 0U || options.block_bits >= options.qubits) {
        throw std::invalid_argument("--block-bits must be smaller than circuit num_qubits");
      }
    }
    CheckMpi(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                 MPI_INFO_NULL, &local_comm),
             "MPI_Comm_split_type");
    int local_rank = 0;
    int local_size = 0;
    CheckMpi(MPI_Comm_rank(local_comm, &local_rank), "local rank");
    CheckMpi(MPI_Comm_size(local_comm, &local_size), "local size");
    int device_count = 0;
    const cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count < 1) {
      throw std::runtime_error("no CUDA device visible");
    }
    const int selected_device = device_count == 1 ? 0 : local_rank;
    if (cudaSetDevice(selected_device) != cudaSuccess) {
      throw std::runtime_error("cudaSetDevice failed");
    }

    const auto simulation_start = std::chrono::steady_clock::now();
    const auto gates = BuildFixture(options);
    const std::string circuit_digest = options.circuit_path.empty()
                                           ? "fixture-not-common-ir"
                                           : sparseq::CircuitDigest(
                                                 sparseq::LoadCircuitJson(
                                                     options.circuit_path));
    sparseq::BackendConfig config;
    config.precision = sparseq::Precision::kFp64;
    config.block_bits = options.block_bits;
    config.trace_orbit_activity = false;
    config.enable_active_id_orbit_planner = false;
    // This is an exact dense state per rank. It is a runnable denominator, not
    // a claim that it is ScaleQsim/cuStateVec Ex.
    sparseq::CudaBackend backend(config, false);
    backend.Initialize(options.qubits);
    std::vector<Complex> initial(std::size_t{1} << options.qubits,
                                 Complex{0.0, 0.0});
    initial.front() = Complex{1.0, 0.0};
    backend.ImportState(initial);
    double total_ms = 0.0;
    for (const sparseq::Gate& gate : gates) {
      CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "gate barrier");
      const auto start = std::chrono::steady_clock::now();
      backend.ApplyGate(gate);
      backend.Finalize();
      const auto stop = std::chrono::steady_clock::now();
      total_ms +=
          std::chrono::duration<double, std::milli>(stop - start).count();
    }
    CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "final barrier");
    double max_ms = 0.0;
    CheckMpi(MPI_Reduce(&total_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, 0,
                        MPI_COMM_WORLD),
             "timing reduction");

    double relative_l2 = 0.0;
    bool accuracy_pass = !options.verify;
    if (rank == 0 && options.verify) {
      const auto actual = backend.ExportState();
      sparseq::DenseBackend reference;
      reference.Initialize(options.qubits);
      reference.ImportState(initial);
      for (const sparseq::Gate& gate : gates) reference.ApplyGate(gate);
      relative_l2 = RelativeL2(actual, reference.ExportState());
      accuracy_pass = relative_l2 <= 1.0e-12;
    }
    CheckMpi(MPI_Bcast(&relative_l2, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD),
             "broadcast relative l2");
    int pass = accuracy_pass ? 1 : 0;
    CheckMpi(MPI_Bcast(&pass, 1, MPI_INT, 0, MPI_COMM_WORLD),
             "broadcast accuracy");
    accuracy_pass = pass != 0;
    const auto simulation_stop = std::chrono::steady_clock::now();
    const double local_simulation_ms =
        std::chrono::duration<double, std::milli>(simulation_stop - simulation_start).count();
    double simulation_end_to_end_ms = 0.0;
    CheckMpi(MPI_Reduce(&local_simulation_ms, &simulation_end_to_end_ms, 1,
                        MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD),
             "simulation end-to-end timing reduction");

    if (rank == 0) {
      std::ostream* output = &std::cout;
      std::ofstream file;
      if (options.output != "-") {
        file.open(options.output);
        if (!file) throw std::runtime_error("cannot open dense output");
        output = &file;
      }
      *output << std::setprecision(17)
              << "{\"record_type\":\"dense_baseline_run\","
              << "\"baseline_name\":\"replicated_dense_exact_v1\","
              << "\"claim_scope\":\"runnable_exact_denominator\","
              << "\"state_semantics\":\"full_dense_state_per_rank\","
              << "\"rank_count\":" << world << ","
              << "\"node_count\":" << (world / local_size) << ","
              << "\"gpu_count\":" << world << ","
              << "\"qubits\":" << options.qubits << ","
              << "\"block_bits\":" << options.block_bits << ","
              << "\"seed\":" << options.seed << ","
              << "\"workload\":\"" << options.workload << "\","
              << "\"gate_count\":" << gates.size() << ","
              << "\"common_ir_consumed\":"
              << (!options.circuit_path.empty() ? "true" : "false") << ","
              << "\"circuit_digest\":\"" << circuit_digest << "\","
              << "\"max_rank_end_to_end_ms\":" << max_ms << ","
              << "\"gate_steady_state_ms\":" << max_ms << ","
              << "\"simulation_end_to_end_ms\":" << simulation_end_to_end_ms << ","
              << "\"timed_scope\":\"gate_steady_state_includes_dense_gate_and_sync;simulation_end_to_end_includes_initialization_and_requested_final_materialization\","
              << "\"relative_l2\":" << relative_l2 << ","
              << "\"accuracy_pass\":" << (accuracy_pass ? "true" : "false")
              << ",\"sota_claim_eligible\":false}\n";
    }
    CheckMpi(MPI_Comm_free(&local_comm), "MPI_Comm_free");
    CheckMpi(MPI_Finalize(), "MPI_Finalize");
    return accuracy_pass ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "orbitsparse-mpi-dense-baseline rank=" << rank
              << " ERROR: " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}
