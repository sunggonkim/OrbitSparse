#include <custatevec.h>
#include <custatevecEx.h>

#include "sparseq/circuit_io.hpp"
#include "sparseq/dense_backend.hpp"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Complex64 { double real; double imag; };

void Mpi(int code, const char* what) {
  if (code != MPI_SUCCESS) throw std::runtime_error(what);
}
void Cvs(custatevecStatus_t code, const char* what) {
  if (code != CUSTATEVEC_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " status=" +
                             std::to_string(static_cast<int>(code)));
  }
}
int Log2Exact(int value) {
  if (value <= 1 || (value & (value - 1)) != 0) {
    throw std::invalid_argument("world must be a power of two and greater than one; got=" +
                                std::to_string(value));
  }
  int bits = 0;
  while ((1 << bits) < value) ++bits;
  return bits;
}
double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  if (actual.size() != expected.size()) return std::numeric_limits<double>::infinity();
  long double error = 0.0L;
  long double norm = 0.0L;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    error += static_cast<long double>(std::norm(actual[i] - expected[i]));
    norm += static_cast<long double>(std::norm(expected[i]));
  }
  return norm == 0.0L ? std::sqrt(static_cast<double>(error))
                      : std::sqrt(static_cast<double>(error / norm));
}

}  // namespace

int main(int argc, char** argv) {
  Mpi(MPI_Init(&argc, &argv), "MPI_Init");
  int rank = 0;
  int world = 0;
    Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    Mpi(MPI_Comm_size(MPI_COMM_WORLD, &world), "MPI_Comm_size");
    auto env_or_null = [](const char* name) {
      const char* value = std::getenv(name);
      return value == nullptr ? "<unset>" : value;
    };
    std::cerr << "custatevec-ex-common-ir rank=" << rank
              << " world=" << world << " host_env=" << env_or_null("HOSTNAME")
              << " slurm_procid=" << env_or_null("SLURM_PROCID")
              << " slurm_ntasks=" << env_or_null("SLURM_NTASKS")
              << " pmi_rank=" << env_or_null("PMI_RANK")
              << " pmi_size=" << env_or_null("PMI_SIZE")
              << " pmix_rank=" << env_or_null("PMIX_RANK")
              << " pmix_size=" << env_or_null("PMIX_SIZE") << "\n";
  try {
    if (argc < 3) throw std::invalid_argument("usage: ... --circuit FILE --output FILE [--dump FILE]");
    std::filesystem::path circuit_path;
    std::filesystem::path output_path{"-"};
    std::filesystem::path dump_path{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg(argv[i]);
      if (arg == "--circuit" && i + 1 < argc) circuit_path = argv[++i];
      else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
      else if (arg == "--dump" && i + 1 < argc) dump_path = argv[++i];
      else throw std::invalid_argument("unknown or incomplete option: " + arg);
    }
    if (circuit_path.empty()) throw std::invalid_argument("--circuit is required");
    const sparseq::Circuit circuit = sparseq::LoadCircuitJson(circuit_path);
    char processor[MPI_MAX_PROCESSOR_NAME] = {};
    int processor_length = 0;
    Mpi(MPI_Get_processor_name(processor, &processor_length), "processor name");
    std::vector<char> all_processors(static_cast<std::size_t>(world) * MPI_MAX_PROCESSOR_NAME, '\0');
    Mpi(MPI_Allgather(processor, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                      all_processors.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                      MPI_COMM_WORLD), "processor names");
    std::vector<std::string> unique_hosts;
    for (int r = 0; r < world; ++r) {
      std::string host(all_processors.data() + static_cast<std::size_t>(r) * MPI_MAX_PROCESSOR_NAME);
      if (std::find(unique_hosts.begin(), unique_hosts.end(), host) == unique_hosts.end()) {
        unique_hosts.push_back(std::move(host));
      }
    }
    const auto simulation_start = std::chrono::steady_clock::now();
    const int global_bits = Log2Exact(world);
    const int local_wires = static_cast<int>(circuit.num_qubits) - global_bits;
    if (local_wires <= 0) throw std::invalid_argument("world is too large for circuit");
    const char* mpi_library = std::getenv("SPARSEQ_CUSTATEVEC_MPI_LIBRARY");
    custatevecExCommunicatorStatus_t comm_status =
        CUSTATEVEC_EX_COMMUNICATOR_STATUS_SUCCESS;
    Cvs(custatevecExCommunicatorInitialize(
            CUSTATEVEC_COMMUNICATOR_TYPE_MPICH,
            mpi_library == nullptr ? nullptr : mpi_library, &argc, &argv,
            &comm_status), "custatevecExCommunicatorInitialize");
    custatevecExCommunicatorDescriptor_t communicator = nullptr;
    custatevecExDictionaryDescriptor_t config = nullptr;
    custatevecExStateVectorDescriptor_t state = nullptr;
    Cvs(custatevecExCommunicatorCreate(&communicator), "communicator create");
    const custatevecExGlobalIndexBitClass_t classes[] = {
        CUSTATEVEC_EX_GLOBAL_INDEX_BIT_CLASS_COMMUNICATOR};
    const int32_t bits_per_layer[] = {global_bits};
    Cvs(custatevecExConfigureStateVectorMultiProcess(
            &config, CUDA_C_64F, static_cast<int32_t>(circuit.num_qubits),
            local_wires, 0, CUSTATEVEC_EX_MEMORY_SHARING_METHOD_NONE, classes,
            bits_per_layer, 1, 1U << 20U, nullptr,
            CUSTATEVEC_EX_SV_CAPABILITY_NONE), "state config");
    Cvs(custatevecExStateVectorCreateMultiProcess(
            &state, config, nullptr, communicator, nullptr), "state create");

    // cuStateVec Ex may choose a local-first wire ordering for a distributed
    // state. The common IR and DenseBackend oracle use logical wire q as bit
    // q, so make that canonical ordering explicit when requested. Keeping it
    // opt-in lets us compare the vendor default and the corrected adapter on
    // disjoint qualification runs.
    const char* custom_ordering_env =
        std::getenv("SPARSEQ_EX_WIRE_ORDERING");
    const char* identity_ordering_env =
        std::getenv("SPARSEQ_EX_IDENTITY_WIRE_ORDERING");
    std::vector<int32_t> requested_ordering;
    std::string wire_ordering_mode = "vendor_default";
    if (custom_ordering_env != nullptr && *custom_ordering_env != '\0') {
      // Slurm's --export syntax uses commas to separate assignments, so a
      // comma-delimited permutation is truncated before it reaches the
      // process.  Accept both comma (direct launch) and colon (Slurm-safe)
      // forms; the launch manifest records the normalized permutation.
      std::string ordering_text(custom_ordering_env);
      std::replace(ordering_text.begin(), ordering_text.end(), ':', ',');
      std::stringstream parser(ordering_text);
      std::string token;
      while (std::getline(parser, token, ',')) {
        if (token.empty()) throw std::invalid_argument("empty wire ordering token");
        requested_ordering.push_back(static_cast<int32_t>(std::stoi(token)));
      }
      wire_ordering_mode = "custom_explicit";
    } else if (identity_ordering_env != nullptr &&
               std::string(identity_ordering_env) == "1") {
      requested_ordering.resize(static_cast<std::size_t>(circuit.num_qubits));
      std::iota(requested_ordering.begin(), requested_ordering.end(), 0);
      wire_ordering_mode = "identity_explicit";
    }
    if (!requested_ordering.empty()) {
      if (requested_ordering.size() != circuit.num_qubits) {
        throw std::invalid_argument("wire ordering length does not match qubits");
      }
      std::vector<bool> seen(requested_ordering.size(), false);
      for (const int32_t wire : requested_ordering) {
        if (wire < 0 || static_cast<std::size_t>(wire) >= seen.size() ||
            seen[static_cast<std::size_t>(wire)]) {
          throw std::invalid_argument("wire ordering is not a permutation");
        }
        seen[static_cast<std::size_t>(wire)] = true;
      }
      Cvs(custatevecExStateVectorReassignWireOrdering(
              state, requested_ordering.data(),
              static_cast<int32_t>(requested_ordering.size())),
          "explicit wire ordering");
    }
    Cvs(custatevecExStateVectorSetZeroState(state), "set zero state");

    int32_t sub_index = -1;
    const std::size_t local_size = std::size_t{1} << local_wires;
    double local_ms = 0.0;
    Mpi(MPI_Barrier(MPI_COMM_WORLD), "gate barrier");
    const auto start = std::chrono::steady_clock::now();
    for (const sparseq::Gate& gate : circuit.gates) {
      std::vector<int32_t> targets;
      std::vector<int32_t> controls;
      std::vector<int32_t> control_values;
      targets.reserve(gate.targets.size());
      for (const std::uint32_t target : gate.targets) targets.push_back(static_cast<int32_t>(target));
      controls.reserve(gate.controls.size());
      control_values.reserve(gate.controls.size());
      for (const sparseq::Control& control : gate.controls) {
        controls.push_back(static_cast<int32_t>(control.qubit));
        control_values.push_back(control.value ? 1 : 0);
      }
      if (targets.empty() || targets.size() > 2U) throw std::invalid_argument("Ex adapter supports one/two target gates");
      Cvs(custatevecExApplyMatrix(
              state, gate.matrix.data(), CUDA_C_64F, CUSTATEVEC_EX_MATRIX_DENSE,
              CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, targets.data(),
              static_cast<int32_t>(targets.size()), controls.empty() ? nullptr : controls.data(),
              control_values.empty() ? nullptr : control_values.data(),
              static_cast<int32_t>(controls.size())), "Ex gate");
    }
    Cvs(custatevecExStateVectorSynchronize(state), "Ex synchronize");
    const auto stop = std::chrono::steady_clock::now();
    local_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    double max_ms = 0.0;
    Mpi(MPI_Reduce(&local_ms, &max_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD), "timing reduce");

    // Materialization is outside the steady-state timer.  Restore Ex's
    // possibly migrated wire layout to the canonical identity layout before
    // copying slices; this is the API-supported way to obtain a logical
    // DenseBackend ordering and avoids guessing sub-state bit placement.
    std::vector<int32_t> wire_ordering(static_cast<std::size_t>(circuit.num_qubits));
    Cvs(custatevecExStateVectorGetProperty(
            state, CUSTATEVEC_EX_SV_PROP_WIRE_ORDERING, wire_ordering.data(),
            wire_ordering.size() * sizeof(int32_t)),
        "wire ordering property");
    Cvs(custatevecExStateVectorPermuteIndexBits(
            state, wire_ordering.data(), static_cast<int32_t>(wire_ordering.size()),
            CUSTATEVEC_EX_PERMUTATION_SCATTER),
        "restore canonical wire ordering");
    Cvs(custatevecExStateVectorSynchronize(state), "Ex synchronize canonicalization");
    Cvs(custatevecExStateVectorGetProperty(
            state, CUSTATEVEC_EX_SV_PROP_DEVICE_SUBSV_INDICES, &sub_index,
            sizeof(sub_index)),
        "canonical sub-state index");
    const std::size_t canonical_begin = static_cast<std::size_t>(sub_index) * local_size;
    const std::size_t canonical_end = canonical_begin + local_size;
    std::vector<Complex64> local(local_size);
    Cvs(custatevecExStateVectorGetState(
            state, local.data(), CUDA_C_64F, canonical_begin, canonical_end, 1),
        "Ex get state");
    Cvs(custatevecExStateVectorSynchronize(state), "Ex synchronize get");
    const auto simulation_stop = std::chrono::steady_clock::now();
    const double local_simulation_ms =
        std::chrono::duration<double, std::milli>(simulation_stop - simulation_start).count();
    double simulation_end_to_end_ms = 0.0;
    Mpi(MPI_Reduce(&local_simulation_ms, &simulation_end_to_end_ms, 1,
                   MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD),
        "simulation end-to-end timing reduction");
    std::vector<Complex64> by_rank;
    std::vector<int32_t> sub_indices;
    if (rank == 0) {
      by_rank.resize(static_cast<std::size_t>(world) * local_size);
      sub_indices.resize(static_cast<std::size_t>(world));
    }
    Mpi(MPI_Gather(local.data(), static_cast<int>(2U * local_size), MPI_DOUBLE,
                   rank == 0 ? by_rank.data() : nullptr,
                   static_cast<int>(2U * local_size), MPI_DOUBLE, 0,
                   MPI_COMM_WORLD), "gather Ex state");
    Mpi(MPI_Gather(&sub_index, 1, MPI_INT32_T,
                   rank == 0 ? sub_indices.data() : nullptr, 1, MPI_INT32_T, 0,
                   MPI_COMM_WORLD), "gather sub-index");
    std::vector<int32_t> rank_wire_orderings;
    if (rank == 0) {
      rank_wire_orderings.resize(
          static_cast<std::size_t>(world) * wire_ordering.size());
    }
    Mpi(MPI_Gather(wire_ordering.data(), static_cast<int>(wire_ordering.size()),
                   MPI_INT32_T,
                   rank == 0 ? rank_wire_orderings.data() : nullptr,
                   static_cast<int>(wire_ordering.size()), MPI_INT32_T, 0,
                   MPI_COMM_WORLD),
        "gather wire ordering");
    double relative_l2 = 0.0;
    bool accuracy = false;
    if (rank == 0) {
      // The state was canonicalized before GetState, so each local slice is
      // now in the ordinary identity wire layout and can be placed by its
      // canonical sub-state index.
      std::vector<Complex64> ordered(static_cast<std::size_t>(world) * local_size);
      const std::size_t num_substates = std::size_t{1} << global_bits;
      std::vector<int> rank_for_substate(num_substates, -1);
      for (int r = 0; r < world; ++r) {
        const int sub = sub_indices[static_cast<std::size_t>(r)];
        if (sub < 0 || static_cast<std::size_t>(sub) >= num_substates ||
            rank_for_substate[static_cast<std::size_t>(sub)] != -1) {
          throw std::runtime_error("invalid or duplicate Ex sub-state index");
        }
        rank_for_substate[static_cast<std::size_t>(sub)] = r;
      }
      for (std::size_t sub = 0; sub < num_substates; ++sub) {
        const int source_rank = rank_for_substate[sub];
        if (source_rank < 0) throw std::runtime_error("missing Ex sub-state index");
        const std::size_t source = static_cast<std::size_t>(source_rank) * local_size;
        std::copy_n(by_rank.begin() + static_cast<std::ptrdiff_t>(source), local_size,
                    ordered.begin() + static_cast<std::ptrdiff_t>(sub * local_size));
      }
      std::vector<std::complex<double>> actual(ordered.size());
      for (std::size_t i = 0; i < ordered.size(); ++i) actual[i] = {ordered[i].real, ordered[i].imag};
      sparseq::DenseBackend reference;
      reference.Initialize(circuit.num_qubits);
      std::vector<std::complex<double>> initial(std::size_t{1} << circuit.num_qubits, {0.0, 0.0});
      initial.front() = {1.0, 0.0};
      reference.ImportState(initial);
      for (const sparseq::Gate& gate : circuit.gates) reference.ApplyGate(gate);
      relative_l2 = RelativeL2(actual, reference.ExportState());
      accuracy = relative_l2 <= 1.0e-12;
      if (!dump_path.empty()) {
        std::ofstream dump(dump_path, std::ios::binary);
        if (!dump) throw std::runtime_error("cannot open Ex dump");
        for (const Complex64& value : ordered) dump.write(reinterpret_cast<const char*>(&value.real), sizeof(double));
        for (const Complex64& value : ordered) dump.write(reinterpret_cast<const char*>(&value.imag), sizeof(double));
      }
      std::ostream* out = &std::cout;
      std::ofstream file;
      if (output_path != "-") { file.open(output_path); if (!file) throw std::runtime_error("cannot open Ex output"); out = &file; }
      *out << std::setprecision(17)
           << "{\"record_type\":\"custatevec_ex_common_ir_run\",\"backend\":\"cuStateVec Ex\","
           << "\"rank_count\":" << world << ",\"node_count\":" << unique_hosts.size() << ",\"gpu_count\":" << world
           << ",\"common_ir_consumed\":true,\"circuit_digest\":\"" << sparseq::CircuitDigest(circuit)
           << "\",\"wire_ordering_mode\":\""
           << wire_ordering_mode
           << "\",\"wire_ordering\":[";
      for (std::size_t i = 0; i < wire_ordering.size(); ++i) {
        if (i != 0) *out << ",";
        *out << wire_ordering[i];
      }
      *out << "],\"rank_wire_orderings\":[";
      for (std::size_t r = 0; r < rank_wire_orderings.size(); ++r) {
        if (r != 0) *out << ",";
        *out << rank_wire_orderings[r];
      }
      *out << "],\"sub_state_index\":" << sub_index
           << ",\"gate_count\":" << circuit.gates.size() << ",\"max_rank_end_to_end_ms\":" << max_ms
           << ",\"gate_steady_state_ms\":" << max_ms
           << ",\"simulation_end_to_end_ms\":" << simulation_end_to_end_ms
           << ",\"relative_l2\":" << relative_l2 << ",\"accuracy_pass\":" << (accuracy ? "true" : "false")
           << ",\"runtime_library_version\":\"" << CUSTATEVEC_VER_MAJOR << "." << CUSTATEVEC_VER_MINOR << "." << CUSTATEVEC_VER_PATCH
           << "\",\"claim_eligible\":false,\"sota_status\":\"SOTA_HOLD_UNTIL_MATCHED_TIMING\"}\n";
    }
    Cvs(custatevecExStateVectorDestroy(state), "state destroy");
    Cvs(custatevecExDictionaryDestroy(config), "config destroy");
    Cvs(custatevecExCommunicatorDestroy(communicator), "communicator destroy");
    custatevecExCommunicatorStatus_t final_status = CUSTATEVEC_EX_COMMUNICATOR_STATUS_SUCCESS;
    Cvs(custatevecExCommunicatorFinalize(&final_status), "communicator finalize");
    int pass = accuracy ? 1 : 0;
    Mpi(MPI_Bcast(&pass, 1, MPI_INT, 0, MPI_COMM_WORLD), "broadcast accuracy");
    Mpi(MPI_Finalize(), "MPI_Finalize");
    return pass == 1 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "custatevec-ex-common-ir rank=" << rank << " ERROR: " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}
