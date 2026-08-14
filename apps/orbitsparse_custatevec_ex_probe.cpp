#include <custatevec.h>
#include <custatevecEx.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckMpi(int code, const char* what) {
  if (code != MPI_SUCCESS) throw std::runtime_error(what);
}

void CheckCvs(custatevecStatus_t code, const char* what) {
  if (code != CUSTATEVEC_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " (cuStateVec status=" +
                             std::to_string(static_cast<int>(code)) + ")");
  }
}

struct Complex64 {
  double real;
  double imag;
};

double Abs2(const Complex64& value) {
  return value.real * value.real + value.imag * value.imag;
}

int Log2Exact(int value) {
  if (value <= 1 || (value & (value - 1)) != 0) {
    throw std::invalid_argument("cuStateVec Ex requires a power-of-two world > 1");
  }
  int bits = 0;
  while ((1 << bits) < value) ++bits;
  return bits;
}

void DestroyNoThrow(custatevecExStateVectorDescriptor_t& state,
                    custatevecExDictionaryDescriptor_t& config,
                    custatevecExCommunicatorDescriptor_t& communicator,
                    bool communicator_initialized) {
  if (state != nullptr) {
    (void)custatevecExStateVectorDestroy(state);
    state = nullptr;
  }
  if (config != nullptr) {
    (void)custatevecExDictionaryDestroy(config);
    config = nullptr;
  }
  if (communicator != nullptr) {
    (void)custatevecExCommunicatorDestroy(communicator);
    communicator = nullptr;
  }
  if (communicator_initialized) {
    custatevecExCommunicatorStatus_t status =
        CUSTATEVEC_EX_COMMUNICATOR_STATUS_SUCCESS;
    (void)custatevecExCommunicatorFinalize(&status);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int mpi_initialized = 0;
  CheckMpi(MPI_Initialized(&mpi_initialized), "MPI_Initialized");
  if (mpi_initialized == 0) CheckMpi(MPI_Init(&argc, &argv), "MPI_Init");

  int rank = 0;
  int world = 0;
  CheckMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
  CheckMpi(MPI_Comm_size(MPI_COMM_WORLD, &world), "MPI_Comm_size");

  custatevecExCommunicatorDescriptor_t communicator = nullptr;
  custatevecExDictionaryDescriptor_t config = nullptr;
  custatevecExStateVectorDescriptor_t state = nullptr;
  bool communicator_initialized = false;
  bool success = false;
  std::string failure;
  double norm_after_first_gate = 0.0;
  double max_abs_after_round_trip = std::numeric_limits<double>::infinity();
  int local_wires = 0;
  int sub_state_index = -1;
  int major = CUSTATEVEC_VER_MAJOR;
  int minor = CUSTATEVEC_VER_MINOR;
  int patch = CUSTATEVEC_VER_PATCH;

  try {
    const int global_wires = 8;
    const int global_index_bits = Log2Exact(world);
    local_wires = global_wires - global_index_bits;
    if (local_wires <= 0) throw std::invalid_argument("probe world is too large for q=8");

    custatevecExCommunicatorStatus_t comm_status =
        CUSTATEVEC_EX_COMMUNICATOR_STATUS_SUCCESS;
    const char* mpi_library = std::getenv("SPARSEQ_CUSTATEVEC_MPI_LIBRARY");
    CheckCvs(custatevecExCommunicatorInitialize(
                 CUSTATEVEC_COMMUNICATOR_TYPE_MPICH, mpi_library, &argc, &argv,
                 &comm_status),
             "custatevecExCommunicatorInitialize");
    communicator_initialized = true;
    CheckCvs(custatevecExCommunicatorCreate(&communicator),
             "custatevecExCommunicatorCreate");

    int32_t ex_world = 0;
    int32_t ex_rank = 0;
    CheckCvs(custatevecExCommunicatorGetSizeAndRank(
                 &ex_world, &ex_rank, &comm_status),
             "custatevecExCommunicatorGetSizeAndRank");
    if (ex_world != world || ex_rank != rank) {
      throw std::runtime_error("cuStateVec Ex communicator/MPI rank mismatch");
    }

    const custatevecExGlobalIndexBitClass_t bit_classes[] = {
        CUSTATEVEC_EX_GLOBAL_INDEX_BIT_CLASS_COMMUNICATOR};
    const int32_t bits_per_layer[] = {global_index_bits};
    CheckCvs(custatevecExConfigureStateVectorMultiProcess(
                 &config, CUDA_C_64F, global_wires, local_wires, 0,
                 CUSTATEVEC_EX_MEMORY_SHARING_METHOD_NONE, bit_classes,
                 bits_per_layer, 1, 1U << 20U, nullptr,
                 CUSTATEVEC_EX_SV_CAPABILITY_NONE),
             "custatevecExConfigureStateVectorMultiProcess");
    CheckCvs(custatevecExStateVectorCreateMultiProcess(
                 &state, config, nullptr, communicator, nullptr),
             "custatevecExStateVectorCreateMultiProcess");
    CheckCvs(custatevecExStateVectorSetZeroState(state),
             "custatevecExStateVectorSetZeroState");

    int32_t reported_local_wires = 0;
    CheckCvs(custatevecExStateVectorGetProperty(
                 state, CUSTATEVEC_EX_SV_PROP_NUM_LOCAL_WIRES,
                 &reported_local_wires, sizeof(reported_local_wires)),
             "custatevecExStateVectorGetProperty local wires");
    if (reported_local_wires != local_wires) {
      throw std::runtime_error("unexpected Ex local-wire count");
    }
    int32_t sub_sv_count = 0;
    CheckCvs(custatevecExStateVectorGetProperty(
                 state, CUSTATEVEC_EX_SV_PROP_NUM_DEVICE_SUBSVS,
                 &sub_sv_count, sizeof(sub_sv_count)),
             "custatevecExStateVectorGetProperty subSV count");
    if (sub_sv_count != 1) throw std::runtime_error("expected one local subSV");
    CheckCvs(custatevecExStateVectorGetProperty(
                 state, CUSTATEVEC_EX_SV_PROP_DEVICE_SUBSV_INDICES,
                 &sub_state_index, sizeof(sub_state_index)),
             "custatevecExStateVectorGetProperty subSV index");

    // A target on the first communicator-owned global wire forces an
    // inter-process operation. Applying H twice is an independent round-trip
    // oracle: |0> -> H|0> -> |0>, while the first norm checks the remote path.
    const double inv_sqrt_two = 0.70710678118654752440;
    const Complex64 h_matrix[4] = {{inv_sqrt_two, 0.0},
                                   {inv_sqrt_two, 0.0},
                                   {inv_sqrt_two, 0.0},
                                   {-inv_sqrt_two, 0.0}};
    const int32_t target = local_wires;
    CheckCvs(custatevecExApplyMatrix(
                 state, h_matrix, CUDA_C_64F, CUSTATEVEC_EX_MATRIX_DENSE,
                 CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, &target, 1, nullptr, nullptr,
                 0),
             "custatevecExApplyMatrix cross-rank H #1");
    CheckCvs(custatevecExStateVectorSynchronize(state),
             "custatevecExStateVectorSynchronize #1");

    const std::size_t local_size = std::size_t{1} << local_wires;
    const std::size_t begin = static_cast<std::size_t>(sub_state_index) * local_size;
    const std::size_t end = begin + local_size;
    std::vector<Complex64> local_state(local_size);
    CheckCvs(custatevecExStateVectorGetState(
                 state, local_state.data(), CUDA_C_64F, begin, end, 1),
             "custatevecExStateVectorGetState #1");
    CheckCvs(custatevecExStateVectorSynchronize(state),
             "custatevecExStateVectorSynchronize get #1");
    double local_norm = 0.0;
    for (const Complex64& value : local_state) local_norm += Abs2(value);
    CheckMpi(MPI_Allreduce(&local_norm, &norm_after_first_gate, 1, MPI_DOUBLE,
                           MPI_SUM, MPI_COMM_WORLD),
             "MPI_Allreduce Ex norm");

    CheckCvs(custatevecExApplyMatrix(
                 state, h_matrix, CUDA_C_64F, CUSTATEVEC_EX_MATRIX_DENSE,
                 CUSTATEVEC_MATRIX_LAYOUT_ROW, 0, &target, 1, nullptr, nullptr,
                 0),
             "custatevecExApplyMatrix cross-rank H #2");
    CheckCvs(custatevecExStateVectorSynchronize(state),
             "custatevecExStateVectorSynchronize #2");
    CheckCvs(custatevecExStateVectorGetState(
                 state, local_state.data(), CUDA_C_64F, begin, end, 1),
             "custatevecExStateVectorGetState #2");
    CheckCvs(custatevecExStateVectorSynchronize(state),
             "custatevecExStateVectorSynchronize get #2");
    double local_max = 0.0;
    for (std::size_t index = 0; index < local_state.size(); ++index) {
      const std::size_t global_index = begin + index;
      const double expected_real = global_index == 0 ? 1.0 : 0.0;
      const double error_real = local_state[index].real - expected_real;
      const double error_imag = local_state[index].imag;
      local_max = std::max(local_max,
                           std::sqrt(error_real * error_real +
                                     error_imag * error_imag));
    }
    CheckMpi(MPI_Allreduce(&local_max, &max_abs_after_round_trip, 1, MPI_DOUBLE,
                           MPI_MAX, MPI_COMM_WORLD),
             "MPI_Allreduce Ex round-trip error");
    success = std::abs(norm_after_first_gate - 1.0) <= 1.0e-12 &&
              max_abs_after_round_trip <= 1.0e-12;
    if (!success) failure = "cross-rank H round-trip invariant failed";
  } catch (const std::exception& error) {
    failure = error.what();
  }

  int local_success = success ? 1 : 0;
  int global_success = 0;
  CheckMpi(MPI_Allreduce(&local_success, &global_success, 1, MPI_INT, MPI_MIN,
                         MPI_COMM_WORLD),
           "MPI_Allreduce Ex status");
  if (global_success == 0) success = false;

  if (rank == 0) {
    std::printf(
        "{\"record_type\":\"custatevec_ex_runtime_probe\","
        "\"rank_count\":%d,\"header_api\":true,"
        "\"library_symbol_linked\":true,\"runtime_library_version\":\"%d.%d.%d\","
        "\"runtime_state_vector_created\":%s,"
        "\"cross_rank_gate_round_trip\":%s,"
        "\"norm_after_first_gate\":%.17g,"
        "\"max_abs_after_round_trip\":%.17g,"
        "\"claim_eligible\":false,\"failure\":\"%s\"}\n",
        world, major, minor, patch, success ? "true" : "false",
        success ? "true" : "false", norm_after_first_gate,
        max_abs_after_round_trip, failure.c_str());
  }

  DestroyNoThrow(state, config, communicator, communicator_initialized);
  int finalized = 0;
  CheckMpi(MPI_Finalized(&finalized), "MPI_Finalized");
  if (finalized == 0) CheckMpi(MPI_Finalize(), "MPI_Finalize");
  return global_success == 1 ? 0 : 3;
}
