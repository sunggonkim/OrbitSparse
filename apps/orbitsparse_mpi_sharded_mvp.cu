#include "sparseq/dense_backend.hpp"
#include "sparseq/backend_controller.hpp"
#include "sparseq/circuit_io.hpp"
#include "sparseq/distributed_transaction.hpp"
#include "sparseq/distributed_ownership.hpp"
#include "sparseq/exact_dense_fallback.hpp"
#include "sparseq/orbit_router.hpp"
#include "sparseq/workloads.hpp"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

struct DeviceComplex {
  double real;
  double imag;

  __host__ __device__ DeviceComplex() : real(0.0), imag(0.0) {}
  __host__ __device__ DeviceComplex(double r, double i) : real(r), imag(i) {}
  __host__ __device__ DeviceComplex& operator+=(const DeviceComplex& rhs) {
    real += rhs.real;
    imag += rhs.imag;
    return *this;
  }
};

__host__ __device__ DeviceComplex operator+(DeviceComplex lhs,
                                             const DeviceComplex& rhs) {
  lhs += rhs;
  return lhs;
}

__host__ __device__ DeviceComplex operator*(const DeviceComplex& lhs,
                                             const DeviceComplex& rhs) {
  return DeviceComplex(lhs.real * rhs.real - lhs.imag * rhs.imag,
                       lhs.real * rhs.imag + lhs.imag * rhs.real);
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t size) { Allocate(size); }
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0U;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = other.data_;
      size_ = other.size_;
      other.data_ = nullptr;
      other.size_ = 0U;
    }
    return *this;
  }

  void Allocate(std::size_t size) {
    Reset();
    if (size == 0U) {
      return;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&data_), size * sizeof(T)) !=
        cudaSuccess) {
      throw std::runtime_error("cudaMalloc failed");
    }
    size_ = size;
  }
  void Reset() noexcept {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
      data_ = nullptr;
      size_ = 0U;
    }
  }
  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  T* data_{nullptr};
  std::size_t size_{0U};
};

void CheckCuda(cudaError_t code, const char* what) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(code));
  }
}

void CheckMpi(int code, const char* what) {
  if (code != MPI_SUCCESS) {
    throw std::runtime_error(what);
  }
}

struct DeviceGate {
  int dimension;
  std::array<DeviceComplex, 16> matrix;
};

struct Descriptor {
  std::uint64_t orbit;
  std::uint64_t block;
  int source;
  std::uint8_t member;
};

struct RouteCommand {
  std::uint64_t orbit;
  std::uint64_t block;
  int source;
  int executor;
  std::uint8_t member;
  std::uint8_t present;
  std::uint8_t kind;  // 1 = source pack, 2 = executor receive.
};

struct OutputDescriptor {
  std::uint64_t block;
  std::uint64_t output_slot;
};

struct Options {
  std::uint32_t qubits{12U};
  std::uint32_t block_bits{8U};
  std::uint32_t depth{4U};
  std::uint64_t seed{41U};
  std::filesystem::path output{"-"};
  std::filesystem::path dump{};
  std::filesystem::path circuit_path{};
  std::string workload{"mix"};
  bool verify{true};
  bool force_remote_executor{false};
  bool force_dense_fallback{false};
  bool research_prototype_mode{false};
};

std::uint64_t ParseU64(std::string_view value, const char* name) {
  std::size_t consumed = 0U;
  const std::string text(value);
  const std::uint64_t result = std::stoull(text, &consumed, 10);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return result;
}

Options ParseOptions(int argc, char** argv) {
  Options result;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    auto value = [&](const char* name) -> std::string_view {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string(name) + " requires a value");
      }
      ++i;
      return argv[i];
    };
    if (arg == "--qubits") {
      result.qubits = static_cast<std::uint32_t>(ParseU64(value("--qubits"),
                                                          "--qubits"));
    } else if (arg == "--block-bits") {
      result.block_bits = static_cast<std::uint32_t>(
          ParseU64(value("--block-bits"), "--block-bits"));
    } else if (arg == "--depth") {
      result.depth = static_cast<std::uint32_t>(ParseU64(value("--depth"),
                                                         "--depth"));
    } else if (arg == "--seed") {
      result.seed = ParseU64(value("--seed"), "--seed");
    } else if (arg == "--output") {
      result.output = std::string(value("--output"));
    } else if (arg == "--dump") {
      result.dump = std::string(value("--dump"));
    } else if (arg == "--circuit") {
      result.circuit_path = std::string(value("--circuit"));
    } else if (arg == "--workload") {
      result.workload = std::string(value("--workload"));
    } else if (arg == "--no-verify") {
      result.verify = false;
    } else if (arg == "--force-remote-executor") {
      result.force_remote_executor = true;
    } else if (arg == "--force-dense-fallback") {
      result.force_dense_fallback = true;
    } else if (arg == "--prototype-mode") {
      result.research_prototype_mode = true;
    } else if (arg == "--help") {
      std::cout << "orbitsparse-mpi-sharded-mvp [--circuit FILE] --qubits N --block-bits B "
                   "--depth D --seed S --workload mix|internal-local "
                   "--output FILE [--dump FILE] [--no-verify] "
                   "[--force-dense-fallback] [--prototype-mode]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + std::string(arg));
    }
  }
  if (result.circuit_path.empty() && (result.qubits < 2U || result.qubits >= 31U ||
      result.block_bits == 0U || result.block_bits >= result.qubits ||
      result.qubits - result.block_bits < 2U)) {
    throw std::invalid_argument(
        "MVP requires 2 <= qubits < 31 and at least two external bits");
  }
  if (result.workload != "mix" && result.workload != "internal-local") {
    throw std::invalid_argument("unsupported workload");
  }
  if (result.research_prototype_mode && result.force_dense_fallback) {
    throw std::invalid_argument(
        "--prototype-mode cannot be combined with --force-dense-fallback");
  }
  return result;
}

template <typename T>
std::vector<T> AlltoallvHost(const std::vector<std::vector<T>>& by_dest) {
  const int world = static_cast<int>(by_dest.size());
  std::vector<int> send_counts(static_cast<std::size_t>(world));
  std::vector<int> send_displacements(static_cast<std::size_t>(world));
  std::vector<T> flat;
  for (int dest = 0; dest < world; ++dest) {
    const std::size_t offset = flat.size();
    if (offset > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        by_dest[static_cast<std::size_t>(dest)].size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("host MPI metadata exceeds int range");
    }
    send_displacements[static_cast<std::size_t>(dest)] =
        static_cast<int>(offset * sizeof(T));
    send_counts[static_cast<std::size_t>(dest)] = static_cast<int>(
        by_dest[static_cast<std::size_t>(dest)].size() * sizeof(T));
    flat.insert(flat.end(), by_dest[static_cast<std::size_t>(dest)].begin(),
                by_dest[static_cast<std::size_t>(dest)].end());
  }
  std::vector<int> recv_counts(static_cast<std::size_t>(world));
  CheckMpi(MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                        MPI_INT, MPI_COMM_WORLD),
           "MPI_Alltoall metadata counts");
  std::vector<int> recv_displacements(static_cast<std::size_t>(world));
  int total_bytes = 0;
  for (int peer = 0; peer < world; ++peer) {
    recv_displacements[static_cast<std::size_t>(peer)] = total_bytes;
    if (recv_counts[static_cast<std::size_t>(peer)] >
        std::numeric_limits<int>::max() - total_bytes) {
      throw std::overflow_error("received metadata exceeds int range");
    }
    total_bytes += recv_counts[static_cast<std::size_t>(peer)];
  }
  if (total_bytes % static_cast<int>(sizeof(T)) != 0) {
    throw std::runtime_error("received metadata has invalid byte alignment");
  }
  std::vector<T> received(static_cast<std::size_t>(total_bytes) / sizeof(T));
  const T* send_ptr = flat.empty() ? nullptr : flat.data();
  T* recv_ptr = received.empty() ? nullptr : received.data();
  CheckMpi(MPI_Alltoallv(send_ptr, send_counts.data(), send_displacements.data(),
                         MPI_BYTE, recv_ptr, recv_counts.data(),
                         recv_displacements.data(), MPI_BYTE, MPI_COMM_WORLD),
           "MPI_Alltoallv metadata");
  return received;
}

bool UseWordFallbackTransport() {
  const char* value = std::getenv("SPARSEQ_MPI_TRANSPORT");
  return value != nullptr && std::string_view(value) == "word-fallback";
}

bool UseHostStagedTransport() {
  const char* value = std::getenv("SPARSEQ_MPI_TRANSPORT");
  return value != nullptr &&
         std::string_view(value) == "host-staged-coalesced";
}

bool ClaimConfirmationModeEnabled() {
  const char* value = std::getenv("SPARSEQ_CLAIM_MODE");
  return value != nullptr && std::string_view(value) == "confirmation";
}

bool InternalEpochModeEnabled() {
  const char* value = std::getenv("SPARSEQ_INTERNAL_EPOCH");
  return value != nullptr && std::string_view(value) == "1";
}

int CoalescedChunkValues() {
  const char* value = std::getenv("SPARSEQ_MPI_CHUNK_VALUES");
  // Keep 64 uint64 values (512 B) as the conservative claim-path default.
  // Larger segments have passed bounded HBM80 calibration for selected
  // payload/circuit shapes, but no single value has won across the frozen
  // N2/N4 families. They therefore remain explicit SPARSEQ_MPI_CHUNK_VALUES
  // experiments and are never silently promoted after a GTL/CUDA-IPC change.
  if (value == nullptr || *value == '\0') return 64;
  try {
    const std::uint64_t parsed = ParseU64(value, "SPARSEQ_MPI_CHUNK_VALUES");
    if (parsed == 0U || parsed > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("chunk value count is outside the int range");
    }
    return static_cast<int>(parsed);
  } catch (const std::exception& error) {
    throw std::invalid_argument(std::string("invalid SPARSEQ_MPI_CHUNK_VALUES: ") + error.what());
  }
}

void AlltoallvDevice(const DeviceBuffer<DeviceComplex>& send,
                     const std::vector<std::uint64_t>& send_blocks,
                     std::uint64_t block_size,
                     DeviceBuffer<DeviceComplex>& received,
                     std::vector<std::uint64_t>& recv_blocks,
                     std::vector<int>& recv_counts_blocks,
                     std::vector<int>& recv_displacements_blocks,
                     std::uint64_t* host_staging_bytes) {
  const int world = static_cast<int>(send_blocks.size());
  std::vector<int> send_counts(static_cast<std::size_t>(world));
  std::vector<int> send_displacements(static_cast<std::size_t>(world));
  if (block_size == 0U) {
    throw std::invalid_argument("device payload block size must be positive");
  }
  const std::size_t block_bytes =
      static_cast<std::size_t>(block_size) * sizeof(DeviceComplex);
  std::size_t flat_blocks = 0U;
  for (int peer = 0; peer < world; ++peer) {
    const std::uint64_t blocks = send_blocks[static_cast<std::size_t>(peer)];
    const std::size_t bytes = static_cast<std::size_t>(blocks) * block_bytes;
    (void)bytes;
    if (blocks > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("device block count exceeds int range");
    }
    const std::size_t byte_offset = flat_blocks * block_bytes;
    if (byte_offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("device MPI displacement exceeds int range");
    }
    send_displacements[static_cast<std::size_t>(peer)] =
        static_cast<int>(byte_offset);
    const std::size_t count_bytes = blocks * block_bytes;
    if (count_bytes > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("device MPI count exceeds int range");
    }
    send_counts[static_cast<std::size_t>(peer)] = static_cast<int>(count_bytes);
    flat_blocks += static_cast<std::size_t>(blocks);
  }
  std::vector<int> recv_counts_bytes(static_cast<std::size_t>(world));
  CheckMpi(MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts_bytes.data(),
                        1, MPI_INT, MPI_COMM_WORLD),
           "MPI_Alltoall device counts");
  recv_counts_blocks.assign(static_cast<std::size_t>(world), 0);
  recv_displacements_blocks.assign(static_cast<std::size_t>(world), 0);
  std::vector<int> recv_displacements_bytes(static_cast<std::size_t>(world), 0);
  int total_bytes = 0;
  for (int peer = 0; peer < world; ++peer) {
    const int bytes = recv_counts_bytes[static_cast<std::size_t>(peer)];
    if (bytes % static_cast<int>(block_bytes) != 0) {
      throw std::runtime_error("received device payload misaligned");
    }
    recv_displacements_blocks[static_cast<std::size_t>(peer)] =
        total_bytes / static_cast<int>(block_bytes);
    recv_displacements_bytes[static_cast<std::size_t>(peer)] = total_bytes;
    recv_counts_blocks[static_cast<std::size_t>(peer)] =
        bytes / static_cast<int>(block_bytes);
    if (bytes > std::numeric_limits<int>::max() - total_bytes) {
      throw std::overflow_error("received device payload exceeds int range");
    }
    total_bytes += bytes;
  }
  const std::size_t total_blocks =
      static_cast<std::size_t>(total_bytes) / block_bytes;
  received.Allocate(total_blocks * static_cast<std::size_t>(block_size));
  DeviceBuffer<DeviceComplex> dummy_send(1U);
  DeviceBuffer<DeviceComplex> dummy_recv(1U);
  const DeviceComplex* send_ptr = send.data() == nullptr ? dummy_send.data()
                                                          : send.data();
  DeviceComplex* recv_ptr = received.data() == nullptr ? dummy_recv.data()
                                                        : received.data();
  int rank = 0;
  CheckMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank),
           "MPI_Comm_rank device payload");
  // Cray MPICH's point-to-point CUDA path is used with bounded coalesced
  // Isend/Irecv windows.  Counts/displacements are host metadata; amplitude
  // bytes remain device resident for every non-self transfer.  The old
  // one-word Sendrecv path is retained only behind an explicit correctness
  // environment switch because it is not a performance transport.
  constexpr int payload_tag = 3107;
  CheckCuda(cudaDeviceSynchronize(), "synchronize payload before MPI");
  if (sizeof(DeviceComplex) % sizeof(std::uint64_t) != 0U) {
    throw std::logic_error("device payload is not uint64-aligned");
  }
  const bool word_fallback = UseWordFallbackTransport();
  const bool host_staged = UseHostStagedTransport();
  const int max_device_values_per_transfer =
      (word_fallback || host_staged) ? 1 : CoalescedChunkValues();
  // Validate self traffic before posting any remote operations.
  for (int peer = 0; peer < world; ++peer) {
    const int send_bytes = send_counts[static_cast<std::size_t>(peer)];
    const int recv_bytes = recv_counts_bytes[static_cast<std::size_t>(peer)];
    if (peer != rank) continue;
    if (send_bytes != recv_bytes) {
      throw std::runtime_error("self device payload count mismatch");
    }
    if (send_bytes != 0) {
      const std::size_t send_offset =
          static_cast<std::size_t>(send_displacements[
              static_cast<std::size_t>(peer)]) /
          sizeof(DeviceComplex);
      const std::size_t recv_offset =
          static_cast<std::size_t>(recv_displacements_bytes[
              static_cast<std::size_t>(peer)]) /
          sizeof(DeviceComplex);
      CheckCuda(cudaMemcpy(recv_ptr + recv_offset, send_ptr + send_offset,
                           static_cast<std::size_t>(send_bytes),
                           cudaMemcpyDeviceToDevice),
                "self device payload copy");
    }
  }

  const int uint64_per_complex =
      static_cast<int>(sizeof(DeviceComplex) / sizeof(std::uint64_t));
  for (int peer = 0; peer < world; ++peer) {
    if (send_counts[static_cast<std::size_t>(peer)] %
            static_cast<int>(sizeof(std::uint64_t)) != 0 ||
        recv_counts_bytes[static_cast<std::size_t>(peer)] %
            static_cast<int>(sizeof(std::uint64_t)) != 0) {
      throw std::runtime_error("device payload count is not uint64-aligned");
    }
  }
  auto value_count = [max_device_values_per_transfer](int values, int transfer) {
    const std::int64_t base = static_cast<std::int64_t>(transfer) *
                              max_device_values_per_transfer;
    if (base >= values) return 0;
    return static_cast<int>(std::min<std::int64_t>(
        max_device_values_per_transfer, static_cast<std::int64_t>(values) - base));
  };

  // The explicit word fallback is deliberately pairwise and correctness-only.
  // The production candidate posts all receives for a bounded round first,
  // then all sends, so one MPI progress/wait covers every peer in the round.
  // This removes the old (world-1) serialized peer loop without changing the
  // generation/byte-count contract or allowing an unbounded request window.
  if (host_staged) {
    // Diagnostic transport only: aggregate each peer's complete payload in
    // host memory so Cray MPICH does not repeatedly open small CUDA IPC
    // regions. This path is explicitly claim-ineligible because it stages
    // amplitudes through host memory; it measures whether message aggregation
    // rather than sparse planning dominates the current bottleneck.
    std::vector<DeviceComplex> host_send(
        flat_blocks * static_cast<std::size_t>(block_size));
    std::vector<DeviceComplex> host_recv(
        total_blocks * static_cast<std::size_t>(block_size));
    if (!host_send.empty()) {
      CheckCuda(cudaMemcpy(host_send.data(), send_ptr,
                           host_send.size() * sizeof(DeviceComplex),
                           cudaMemcpyDeviceToHost),
                "stage device payload to host");
    }
    for (int peer = 0; peer < world; ++peer) {
      if (peer != rank) continue;
      const int bytes = send_counts[static_cast<std::size_t>(peer)];
      if (bytes == 0) continue;
      const std::size_t send_offset = static_cast<std::size_t>(
          send_displacements[static_cast<std::size_t>(peer)]);
      const std::size_t recv_offset = static_cast<std::size_t>(
          recv_displacements_bytes[static_cast<std::size_t>(peer)]);
      std::copy_n(reinterpret_cast<const std::byte*>(host_send.data()) +
                      send_offset,
                  static_cast<std::size_t>(bytes),
                  reinterpret_cast<std::byte*>(host_recv.data()) +
                      recv_offset);
    }
    std::vector<MPI_Request> requests;
    requests.reserve(static_cast<std::size_t>(2 * std::max(world - 1, 0)));
    constexpr int host_payload_tag = payload_tag + 1;
    for (int peer = 0; peer < world; ++peer) {
      if (peer == rank) continue;
      const int bytes = recv_counts_bytes[static_cast<std::size_t>(peer)];
      if (bytes == 0) continue;
      MPI_Request request = MPI_REQUEST_NULL;
      CheckMpi(MPI_Irecv(
                   reinterpret_cast<std::byte*>(host_recv.data()) +
                       recv_displacements_bytes[static_cast<std::size_t>(peer)],
                   bytes, MPI_BYTE, peer, host_payload_tag, MPI_COMM_WORLD,
                   &request),
               "MPI_Irecv host-staged device payload");
      requests.push_back(request);
    }
    for (int peer = 0; peer < world; ++peer) {
      if (peer == rank) continue;
      const int bytes = send_counts[static_cast<std::size_t>(peer)];
      if (bytes == 0) continue;
      MPI_Request request = MPI_REQUEST_NULL;
      CheckMpi(MPI_Isend(
                   reinterpret_cast<const std::byte*>(host_send.data()) +
                       send_displacements[static_cast<std::size_t>(peer)],
                   bytes, MPI_BYTE, peer, host_payload_tag, MPI_COMM_WORLD,
                   &request),
               "MPI_Isend host-staged device payload");
      requests.push_back(request);
    }
    if (!requests.empty()) {
      CheckMpi(MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                           MPI_STATUSES_IGNORE),
               "MPI_Waitall host-staged device payload");
    }
    if (!host_recv.empty()) {
      CheckCuda(cudaMemcpy(recv_ptr, host_recv.data(),
                           host_recv.size() * sizeof(DeviceComplex),
                           cudaMemcpyHostToDevice),
                "stage host payload to device");
    }
    if (host_staging_bytes != nullptr) {
      *host_staging_bytes += static_cast<std::uint64_t>(
          (host_send.size() + host_recv.size()) * sizeof(DeviceComplex));
    }
  } else if (word_fallback) {
    for (int peer = 0; peer < world; ++peer) {
      if (peer == rank) continue;
      const int send_bytes = send_counts[static_cast<std::size_t>(peer)];
      const int recv_bytes = recv_counts_bytes[static_cast<std::size_t>(peer)];
      const std::size_t send_offset =
          static_cast<std::size_t>(send_displacements[
              static_cast<std::size_t>(peer)]) /
          sizeof(DeviceComplex);
      const std::size_t recv_offset =
          static_cast<std::size_t>(recv_displacements_bytes[
              static_cast<std::size_t>(peer)]) /
          sizeof(DeviceComplex);
      const int send_values = send_bytes / static_cast<int>(sizeof(std::uint64_t));
      const int recv_values = recv_bytes / static_cast<int>(sizeof(std::uint64_t));
      const int rounds = std::max((send_values + max_device_values_per_transfer - 1) /
                                      max_device_values_per_transfer,
                                  (recv_values + max_device_values_per_transfer - 1) /
                                      max_device_values_per_transfer);
      for (int transfer = 0; transfer < rounds; ++transfer) {
        const int send_chunk = value_count(send_values, transfer);
        const int recv_chunk = value_count(recv_values, transfer);
        const std::size_t send_word_offset =
            send_offset * static_cast<std::size_t>(uint64_per_complex) +
            static_cast<std::size_t>(transfer);
        const std::size_t recv_word_offset =
            recv_offset * static_cast<std::size_t>(uint64_per_complex) +
            static_cast<std::size_t>(transfer);
        CheckMpi(MPI_Sendrecv(
                     reinterpret_cast<const std::uint64_t*>(send_ptr) +
                         send_word_offset,
                     send_chunk, MPI_UINT64_T, peer, payload_tag + transfer % 1000,
                     reinterpret_cast<std::uint64_t*>(recv_ptr) + recv_word_offset,
                     recv_chunk, MPI_UINT64_T, peer, payload_tag + transfer % 1000,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE),
                 "MPI_Sendrecv device payload fallback");
      }
    }
  } else {
    int max_rounds = 0;
    for (int peer = 0; peer < world; ++peer) {
      if (peer == rank) continue;
      const int send_values = send_counts[static_cast<std::size_t>(peer)] /
                              static_cast<int>(sizeof(std::uint64_t));
      const int recv_values = recv_counts_bytes[static_cast<std::size_t>(peer)] /
                              static_cast<int>(sizeof(std::uint64_t));
      max_rounds = std::max(max_rounds,
                            std::max((send_values + max_device_values_per_transfer - 1) /
                                         max_device_values_per_transfer,
                                     (recv_values + max_device_values_per_transfer - 1) /
                                         max_device_values_per_transfer));
    }
    for (int transfer = 0; transfer < max_rounds; ++transfer) {
      const int transfer_tag = payload_tag + (transfer % 1000);
      std::vector<MPI_Request> requests;
      requests.reserve(static_cast<std::size_t>(2 * std::max(world - 1, 0)));
      // Post receives for every peer before any send to avoid a peer-order
      // dependency when route sizes are highly skewed.
      for (int peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        const int recv_bytes = recv_counts_bytes[static_cast<std::size_t>(peer)];
        const int recv_values = recv_bytes / static_cast<int>(sizeof(std::uint64_t));
        const int recv_chunk = value_count(recv_values, transfer);
        if (recv_chunk == 0) continue;
        const std::size_t recv_offset =
            static_cast<std::size_t>(recv_displacements_bytes[
                static_cast<std::size_t>(peer)]) /
            sizeof(DeviceComplex);
        const std::size_t recv_word_offset =
            recv_offset * static_cast<std::size_t>(uint64_per_complex) +
            static_cast<std::size_t>(transfer) * max_device_values_per_transfer;
        MPI_Request request = MPI_REQUEST_NULL;
        CheckMpi(MPI_Irecv(reinterpret_cast<std::uint64_t*>(recv_ptr) + recv_word_offset,
                           recv_chunk, MPI_UINT64_T, peer, transfer_tag,
                           MPI_COMM_WORLD, &request),
                 "MPI_Irecv coalesced device payload");
        requests.push_back(request);
      }
      for (int peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        const int send_bytes = send_counts[static_cast<std::size_t>(peer)];
        const int send_values = send_bytes / static_cast<int>(sizeof(std::uint64_t));
        const int send_chunk = value_count(send_values, transfer);
        if (send_chunk == 0) continue;
        const std::size_t send_offset =
            static_cast<std::size_t>(send_displacements[
                static_cast<std::size_t>(peer)]) /
            sizeof(DeviceComplex);
        const std::size_t send_word_offset =
            send_offset * static_cast<std::size_t>(uint64_per_complex) +
            static_cast<std::size_t>(transfer) * max_device_values_per_transfer;
        MPI_Request request = MPI_REQUEST_NULL;
        CheckMpi(MPI_Isend(reinterpret_cast<const std::uint64_t*>(send_ptr) + send_word_offset,
                           send_chunk, MPI_UINT64_T, peer, transfer_tag,
                           MPI_COMM_WORLD, &request),
                 "MPI_Isend coalesced device payload");
        requests.push_back(request);
      }
      if (!requests.empty()) {
        CheckMpi(MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                             MPI_STATUSES_IGNORE),
                 "MPI_Waitall coalesced device payload");
      }
    }
  }
  recv_blocks = {};
  recv_blocks.reserve(total_blocks);
}

__global__ void ApplyInternalKernel(DeviceComplex* output,
                                    const DeviceComplex* input,
                                    std::uint64_t blocks,
                                    std::uint64_t block_size,
                                    std::uint32_t target,
                                    DeviceGate gate) {
  const std::uint64_t pair_count = block_size / 2U;
  const std::uint64_t work =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (work >= blocks * pair_count) {
    return;
  }
  const std::uint64_t block = work / pair_count;
  const std::uint64_t pair = work % pair_count;
  const std::uint64_t low_mask = (std::uint64_t{1} << target) - 1U;
  const std::uint64_t i0 = ((pair & ~low_mask) << 1U) | (pair & low_mask);
  const std::uint64_t i1 = i0 | (std::uint64_t{1} << target);
  const std::uint64_t base = block * block_size;
  const DeviceComplex a = input[base + i0];
  const DeviceComplex b = input[base + i1];
  output[base + i0] = gate.matrix[0] * a + gate.matrix[1] * b;
  output[base + i1] = gate.matrix[2] * a + gate.matrix[3] * b;
}

__global__ void ApplyInternalTwoTargetKernel(DeviceComplex* output,
                                             const DeviceComplex* input,
                                             std::uint64_t blocks,
                                             std::uint64_t block_size,
                                             std::uint32_t target0,
                                             std::uint32_t target1,
                                             DeviceGate gate) {
  const std::uint64_t work =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (work >= blocks * block_size) return;
  const std::uint64_t block = work / block_size;
  const std::uint64_t local = work % block_size;
  const std::uint64_t bit0 = std::uint64_t{1} << target0;
  const std::uint64_t bit1 = std::uint64_t{1} << target1;
  const std::uint64_t base = local & ~bit0 & ~bit1;
  const int row = static_cast<int>(((local & bit0) != 0U) ? 1U : 0U) |
                  static_cast<int>(((local & bit1) != 0U) ? 2U : 0U);
  DeviceComplex result;
  for (int column = 0; column < 4; ++column) {
    std::uint64_t source = base;
    if ((column & 1) != 0) source |= bit0;
    if ((column & 2) != 0) source |= bit1;
    result += gate.matrix[static_cast<std::size_t>(row * 4 + column)] *
              input[block * block_size + source];
  }
  output[work] = result;
}

__global__ void ApplyExternalKernel(DeviceComplex* output,
                                    const DeviceComplex* input,
                                    std::uint64_t orbit_count,
                                    std::uint64_t block_size,
                                    int dimension,
                                    DeviceGate gate) {
  const std::uint64_t work =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total = orbit_count * static_cast<std::uint64_t>(dimension) *
                              block_size;
  if (work >= total) {
    return;
  }
  const std::uint64_t local = work % block_size;
  const std::uint64_t slot = (work / block_size) %
                             static_cast<std::uint64_t>(dimension);
  const std::uint64_t orbit =
      work / (block_size * static_cast<std::uint64_t>(dimension));
  DeviceComplex result;
  for (int column = 0; column < dimension; ++column) {
    result += gate.matrix[static_cast<std::size_t>(slot * dimension + column)] *
              input[(orbit * static_cast<std::uint64_t>(dimension) +
                     static_cast<std::uint64_t>(column)) *
                        block_size +
                    local];
  }
  output[work] = result;
}

__global__ void MarkActiveBlocks(const DeviceComplex* payload,
                                 unsigned int* active,
                                 std::uint64_t blocks,
                                 std::uint64_t block_size) {
  const std::uint64_t work =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total = blocks * block_size;
  if (work >= total) {
    return;
  }
  const DeviceComplex value = payload[work];
  if (value.real != 0.0 || value.imag != 0.0) {
    atomicExch(active + work / block_size, 1U);
  }
}

DeviceGate ConvertGate(const sparseq::Gate& gate) {
  const std::size_t dimension =
      static_cast<std::size_t>(1U) << gate.targets.size();
  if (dimension > 4U || gate.matrix.size() != dimension * dimension) {
    throw std::invalid_argument("MVP supports one- and two-target gates");
  }
  DeviceGate result{};
  result.dimension = static_cast<int>(dimension);
  result.matrix.fill(DeviceComplex{});
  for (std::size_t i = 0U; i < gate.matrix.size(); ++i) {
    result.matrix[i] =
        DeviceComplex(gate.matrix[i].real(), gate.matrix[i].imag());
  }
  return result;
}

void CopyHostToDevice(DeviceBuffer<DeviceComplex>& destination,
                      const std::vector<DeviceComplex>& source) {
  destination.Allocate(source.size());
  if (!source.empty()) {
    CheckCuda(cudaMemcpy(destination.data(), source.data(),
                         source.size() * sizeof(DeviceComplex),
                         cudaMemcpyHostToDevice),
              "copy initial payload");
  }
}

void MaterializeDenseFallback(
    std::uint64_t logical_blocks, std::uint32_t world, std::uint32_t rank,
    std::uint64_t block_size, std::vector<std::uint64_t>& ids,
    DeviceBuffer<DeviceComplex>& payload) {
  std::vector<DeviceComplex> sparse_host(payload.size());
  if (!sparse_host.empty()) {
    CheckCuda(cudaMemcpy(sparse_host.data(), payload.data(),
                         sparse_host.size() * sizeof(DeviceComplex),
                         cudaMemcpyDeviceToHost),
              "dense fallback sparse snapshot");
  }
  const auto slice =
      sparseq::distributed::ExactDenseFallback::MaterializeOwnedSlice(
          logical_blocks, world, rank, block_size, ids, sparse_host);
  std::vector<std::uint64_t> dense_ids;
  dense_ids.reserve(static_cast<std::size_t>(slice.block_count));
  for (std::uint64_t offset = 0U; offset < slice.block_count; ++offset) {
    dense_ids.push_back(slice.first_block + offset);
  }
  DeviceBuffer<DeviceComplex> dense_payload;
  CopyHostToDevice(dense_payload, slice.payload);
  ids = std::move(dense_ids);
  payload = std::move(dense_payload);
}

DeviceBuffer<DeviceComplex> CloneDeviceBuffer(
    const DeviceBuffer<DeviceComplex>& source) {
  DeviceBuffer<DeviceComplex> clone(source.size());
  if (source.size() != 0U) {
    CheckCuda(cudaMemcpy(clone.data(), source.data(),
                         source.size() * sizeof(DeviceComplex),
                         cudaMemcpyDeviceToDevice),
              "clone committed payload");
  }
  return clone;
}

std::string DeviceBlockDigest(const DeviceComplex* host,
                              std::size_t offset, std::size_t count,
                              std::uint64_t block,
                              const sparseq::distributed::Generation& generation) {
  std::uint64_t hash = 1469598103934665603ULL;
  auto update = [&hash](const void* data, std::size_t bytes) {
    const auto* encoded = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0U; index < bytes; ++index) {
      hash ^= encoded[index];
      hash *= 1099511628211ULL;
    }
  };
  update(&block, sizeof(block));
  update(&generation.semantic, sizeof(generation.semantic));
  update(host + offset, count * sizeof(DeviceComplex));
  std::ostringstream digest;
  digest << "fnv1a64-payload-v1:" << std::hex << hash;
  return digest.str();
}

std::vector<sparseq::distributed::BlockDescriptor> BuildCommittedDescriptors(
    const std::vector<std::uint64_t>& ids,
    const DeviceBuffer<DeviceComplex>& payload, std::uint64_t block_size,
    std::uint32_t owner_rank,
    const sparseq::distributed::Generation& generation) {
  std::vector<DeviceComplex> host(payload.size());
  if (!host.empty()) {
    CheckCuda(cudaMemcpy(host.data(), payload.data(),
                         host.size() * sizeof(DeviceComplex),
                         cudaMemcpyDeviceToHost),
              "witness payload copy");
  }
  if (host.size() != ids.size() * static_cast<std::size_t>(block_size)) {
    throw std::runtime_error("witness payload/ID cardinality mismatch");
  }
  std::vector<sparseq::distributed::BlockDescriptor> descriptors;
  descriptors.reserve(ids.size());
  for (std::size_t index = 0U; index < ids.size(); ++index) {
    descriptors.push_back({ids[index], owner_rank,
                            block_size * sizeof(DeviceComplex),
                            DeviceBlockDigest(host.data(),
                                              index * static_cast<std::size_t>(block_size),
                                              static_cast<std::size_t>(block_size),
                                              ids[index], generation),
                            generation});
  }
  return descriptors;
}

bool TransactionalPublicationEnabled(bool common_ir) {
  const char* value = std::getenv("SPARSEQ_TRANSACTIONAL_PUBLICATION");
  if (value != nullptr) return std::string_view(value) != "0";
  return common_ir;
}

std::size_t FindLocalSlot(const std::vector<std::uint64_t>& ids,
                          std::uint64_t block) {
  const auto it = std::lower_bound(ids.begin(), ids.end(), block);
  if (it == ids.end() || *it != block) {
    throw std::runtime_error("route requested a non-local block");
  }
  return static_cast<std::size_t>(it - ids.begin());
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

std::vector<std::string> GatherLocalityLabels(MPI_Comm local_comm, int rank,
                                               int world) {
  // MPI_COMM_TYPE_SHARED is the authoritative node-locality relation.  Use
  // the smallest global rank in each shared communicator as an opaque node
  // label, then exchange those labels.  This avoids rank/4 assumptions and
  // does not rely on MPI_Get_processor_name or a shell hostname being unique.
  int local_leader = rank;
  CheckMpi(MPI_Allreduce(&rank, &local_leader, 1, MPI_INT, MPI_MIN,
                         local_comm),
           "local communicator leader");
  std::vector<int> leaders(static_cast<std::size_t>(world), -1);
  CheckMpi(MPI_Allgather(&local_leader, 1, MPI_INT, leaders.data(), 1, MPI_INT,
                         MPI_COMM_WORLD),
           "MPI_Allgather locality labels");
  std::vector<std::string> result(static_cast<std::size_t>(world));
  for (int peer = 0; peer < world; ++peer) {
    result[static_cast<std::size_t>(peer)] =
        "shared-node-leader-" + std::to_string(leaders[static_cast<std::size_t>(peer)]);
  }
  return result;
}

// Generation agreement is an O(P) control-plane witness.  The payload and
// active-ID manifest remain sharded, but a rank that advances a different
// epoch must fail before it can contribute a stale aggregate witness.  Do not
// compare the C++ Generation object bytewise: state_uuid is a variable-length
// string and may have different object padding across ranks.
void ValidateGlobalGeneration(
    const sparseq::distributed::Generation& generation, int world) {
  constexpr std::size_t uuid_width = 256U;
  if (generation.state_uuid.size() >= uuid_width) {
    throw std::invalid_argument("state UUID exceeds generation witness width");
  }
  std::array<char, uuid_width> local_uuid{};
  std::copy(generation.state_uuid.begin(), generation.state_uuid.end(),
            local_uuid.begin());
  std::vector<char> all_uuid(static_cast<std::size_t>(world) * uuid_width,
                             '\0');
  CheckMpi(MPI_Allgather(local_uuid.data(), static_cast<int>(uuid_width),
                         MPI_CHAR, all_uuid.data(),
                         static_cast<int>(uuid_width), MPI_CHAR,
                         MPI_COMM_WORLD),
           "generation UUID witness");
  for (int peer = 1; peer < world; ++peer) {
    const std::string peer_uuid(
        all_uuid.data() + static_cast<std::size_t>(peer) * uuid_width);
    if (peer_uuid != generation.state_uuid) {
      throw std::runtime_error("rank generation UUID disagreement");
    }
  }

  const std::array<std::uint64_t, 4U> local_fields{
      generation.semantic, generation.support, generation.owner,
      generation.layout};
  std::array<std::uint64_t, 4U> minimum{};
  std::array<std::uint64_t, 4U> maximum{};
  CheckMpi(MPI_Allreduce(local_fields.data(), minimum.data(), 4, MPI_UINT64_T,
                         MPI_MIN, MPI_COMM_WORLD),
           "generation minimum witness");
  CheckMpi(MPI_Allreduce(local_fields.data(), maximum.data(), 4, MPI_UINT64_T,
                         MPI_MAX, MPI_COMM_WORLD),
           "generation maximum witness");
  if (minimum != maximum) {
    throw std::runtime_error("rank generation tuple disagreement");
  }
}

struct RunCounters {
  std::uint64_t descriptor_bytes{0U};
  std::uint64_t payload_bytes{0U};
  std::uint64_t inter_node_payload_bytes{0U};
  std::uint64_t gates{0U};
  std::uint64_t transaction_epochs{0U};
  std::uint64_t full_payload_allgather_calls{0U};
  std::uint64_t per_gate_full_state_reconstruction_calls{0U};
  std::uint64_t application_host_staging_payload_bytes{0U};
  bool executor_reservation_global{true};
  bool forced_executor_route{false};
  std::uint64_t forced_route_attempts{0U};
  std::uint64_t forced_route_realized{0U};
  std::uint64_t forced_route_present_orbits{0U};
  std::uint64_t forced_route_missing_source{0U};
  std::uint64_t forced_route_remote_candidates{0U};
  bool dense_fallback_preflight_ready{false};
  std::uint64_t dense_fallback_peak_bytes{0U};
  std::uint64_t dense_fallback_free_hbm_bytes{0U};
  bool dense_fallback_active{false};
  bool controller_override{false};
  bool controller_evaluated{false};
  sparseq::distributed::BackendDecision controller_decision =
      sparseq::distributed::BackendDecision::kHold;
  // Outgoing rank-local accounting.  These are gathered into P-by-P matrices
  // in the final receipt; a matrix entry is logical application bytes, not a
  // physical NIC-wire counter.
  std::vector<std::uint64_t> control_bytes_by_peer;
  std::vector<std::uint64_t> payload_bytes_by_peer;
  std::vector<std::uint64_t> message_count_by_peer;
};

void EnsureRouteAccounting(RunCounters& counters, int world) {
  if (world < 1) throw std::invalid_argument("world must be positive");
  const auto size = static_cast<std::size_t>(world);
  if (counters.control_bytes_by_peer.size() != size) {
    counters.control_bytes_by_peer.assign(size, 0U);
    counters.payload_bytes_by_peer.assign(size, 0U);
    counters.message_count_by_peer.assign(size, 0U);
  }
}

const char* BackendDecisionName(
    sparseq::distributed::BackendDecision decision) noexcept {
  switch (decision) {
    case sparseq::distributed::BackendDecision::kSparse:
      return "sparse";
    case sparseq::distributed::BackendDecision::kDenseFallback:
      return "dense-fallback";
    case sparseq::distributed::BackendDecision::kHold:
      return "hold";
  }
  return "hold";
}

const char* ClaimHoldReason(bool research_prototype_mode,
                            bool accuracy_evaluated, bool word_fallback,
                            bool host_staged,
                            bool controller_override,
                            bool claim_confirmation_enabled,
                            bool transactional_publication) noexcept {
  if (research_prototype_mode) return "research-prototype-mode";
  if (!accuracy_evaluated) return "accuracy-not-evaluated";
  if (word_fallback) return "word-fallback-correctness-only";
  if (host_staged) return "host-staged-correctness-only";
  if (controller_override) return "diagnostic-dense-fallback-override";
  if (!claim_confirmation_enabled) return "discovery-or-calibration-only";
  if (transactional_publication) return "single-rank-or-non-common-ir-smoke";
  return "transaction-disabled";
}

struct OrbitPlan {
  std::uint64_t orbit{0U};
  int dimension{0};
  std::vector<RouteCommand> members;
};

std::vector<Descriptor> BuildLocalDescriptors(
    const std::vector<std::uint64_t>& ids, std::uint32_t block_bits,
    const sparseq::Gate& gate, int rank) {
  const std::uint32_t external_count =
      static_cast<std::uint32_t>(std::count_if(
          gate.targets.begin(), gate.targets.end(),
          [block_bits](std::uint32_t target) { return target >= block_bits; }));
  if (external_count != gate.targets.size() || external_count == 0U ||
      external_count > 2U || !gate.controls.empty()) {
    throw std::invalid_argument(
        "MVP external path requires one/two external targets and no controls");
  }
  std::uint64_t target_mask = 0U;
  for (const std::uint32_t target : gate.targets) {
    target_mask |= std::uint64_t{1} << (target - block_bits);
  }
  std::vector<Descriptor> result;
  result.reserve(ids.size());
  for (const std::uint64_t id : ids) {
    std::uint8_t member = 0U;
    for (std::uint32_t i = 0U; i < gate.targets.size(); ++i) {
      if (((id >> (gate.targets[i] - block_bits)) & 1U) != 0U) {
        member = static_cast<std::uint8_t>(member | (1U << i));
      }
    }
    result.push_back(Descriptor{id & ~target_mask, id, rank, member});
  }
  return result;
}

std::uint64_t CanonicalBlock(std::uint64_t orbit,
                             const sparseq::Gate& gate,
                             std::uint32_t block_bits,
                             std::uint8_t member) {
  std::uint64_t block = orbit;
  for (std::uint32_t i = 0U; i < gate.targets.size(); ++i) {
    if ((member & (1U << i)) != 0U) {
      block |= std::uint64_t{1} << (gate.targets[i] - block_bits);
    }
  }
  return block;
}

void RouteExternalGate(const sparseq::Gate& gate,
                       std::uint32_t block_bits,
                       std::uint64_t logical_blocks,
                       int rank,
                       int world,
                       const std::vector<std::string>& hostnames,
                       const sparseq::distributed::Generation& generation,
                       bool force_remote_executor,
                       bool preserve_dense,
                       std::vector<std::uint64_t>& ids,
                       DeviceBuffer<DeviceComplex>& payload,
                       RunCounters& counters) {
  EnsureRouteAccounting(counters, world);
  const DeviceGate device_gate = ConvertGate(gate);
  const std::uint64_t block_size = std::uint64_t{1} << block_bits;
  const auto local_descriptors =
      BuildLocalDescriptors(ids, block_bits, gate, rank);
  std::vector<std::vector<Descriptor>> descriptor_buckets(
      static_cast<std::size_t>(world));
  for (const Descriptor& descriptor : local_descriptors) {
    descriptor_buckets[static_cast<std::size_t>(descriptor.orbit %
                                                 static_cast<std::uint64_t>(world))]
        .push_back(descriptor);
  }
  for (int peer = 0; peer < world; ++peer) {
    const auto bytes = static_cast<std::uint64_t>(
        descriptor_buckets[static_cast<std::size_t>(peer)].size() *
        sizeof(Descriptor));
    counters.control_bytes_by_peer[static_cast<std::size_t>(peer)] += bytes;
    if (bytes != 0U) {
      ++counters.message_count_by_peer[static_cast<std::size_t>(peer)];
    }
  }
  const auto received_descriptors = AlltoallvHost(descriptor_buckets);
  counters.descriptor_bytes +=
      static_cast<std::uint64_t>(received_descriptors.size() * sizeof(Descriptor));

  std::map<std::uint64_t, std::map<std::uint8_t, Descriptor>> grouped;
  for (const Descriptor& descriptor : received_descriptors) {
    auto& members = grouped[descriptor.orbit];
    if (!members.emplace(descriptor.member, descriptor).second) {
      throw std::runtime_error("duplicate support descriptor");
    }
  }
  const int dimension = device_gate.dimension;
  std::vector<std::vector<RouteCommand>> command_buckets(
      static_cast<std::size_t>(world));
  sparseq::distributed::OrbitRouter router(static_cast<std::uint32_t>(world));
  // The CLI flag is the primary diagnostic control.  Keep the environment
  // variable as a compatibility alias, but do not rely on MPI environment
  // propagation for route correctness.
  const char* force_remote_env = std::getenv("SPARSEQ_FORCE_REMOTE_EXECUTOR");
  force_remote_executor = force_remote_executor ||
      (force_remote_env != nullptr && std::string(force_remote_env) == "1");
  force_remote_executor = force_remote_executor && world > 1;
  // Coordinators own disjoint orbit IDs, but their executor reservations can
  // target the same rank. Pass only the O(P) reservation vector through the
  // coordinators in rank order; no O(A) active-ID manifest is replicated.
  std::vector<std::uint64_t> reserved_output_bytes(
      static_cast<std::size_t>(world), 0U);
  constexpr int reservation_tag = 3191;
  if (rank > 0) {
    CheckMpi(MPI_Recv(reserved_output_bytes.data(), world, MPI_UINT64_T,
                      rank - 1, reservation_tag, MPI_COMM_WORLD,
                      MPI_STATUS_IGNORE),
             "receive global executor reservation token");
  }
  for (const auto& [orbit, members] : grouped) {
    std::vector<sparseq::distributed::OrbitMember> orbit_members;
    orbit_members.reserve(static_cast<std::size_t>(dimension));
    for (int member = 0; member < dimension; ++member) {
      const auto found = members.find(static_cast<std::uint8_t>(member));
      const std::uint64_t block = CanonicalBlock(
          orbit, gate, block_bits, static_cast<std::uint8_t>(member));
      const bool present = found != members.end();
      const std::uint32_t owner = present
                                      ? static_cast<std::uint32_t>(found->second.source)
                                      : sparseq::distributed::OwnerForBlock(
                                            block, logical_blocks,
                                            static_cast<std::uint32_t>(world));
      orbit_members.push_back({block, owner,
                               present ? block_size * sizeof(DeviceComplex) : 0U,
                               present});
    }
    sparseq::distributed::OrbitSpec orbit_spec{
        orbit, generation, std::move(orbit_members)};
    const sparseq::distributed::RoutePlan route_plan =
        router.Plan(orbit_spec, reserved_output_bytes);
    int executor = static_cast<int>(route_plan.executor_rank);
    if (force_remote_executor) {
      // Diagnostic-only route stress: preserve the planner as the baseline,
      // then choose a deterministic rank on a different *observed* host from
      // one present source.  A rank/world offset is not a valid topology
      // assumption when Slurm placement changes.  This row is always
      // claim-ineligible and exists only to prove inter-node accounting.
      ++counters.forced_route_attempts;
      int source_rank = -1;
      for (const auto& member : orbit_spec.members) {
        if (member.present) {
          source_rank = static_cast<int>(member.owner_rank);
          break;
        }
      }
      if (source_rank >= 0) {
        ++counters.forced_route_present_orbits;
        const std::string& source_host =
            hostnames[static_cast<std::size_t>(source_rank)];
        bool remote_candidate = false;
        for (int candidate = 0; candidate < world; ++candidate) {
          if (hostnames[static_cast<std::size_t>(candidate)] != source_host) {
            executor = candidate;
            remote_candidate = true;
            break;
          }
        }
        if (remote_candidate) ++counters.forced_route_remote_candidates;
        // The shared-communicator label comparison is the authoritative
        // selection proof.  Physical realization is checked independently by
        // inter_node_payload_bytes; do not require a second owner-host string
        // comparison that can turn a valid remote selection into a false zero.
        if (remote_candidate) {
          counters.forced_executor_route = true;
          ++counters.forced_route_realized;
        }
      } else {
        ++counters.forced_route_missing_source;
      }
    }
    reserved_output_bytes[static_cast<std::size_t>(executor)] +=
        route_plan.projected_output_bytes;
    for (int member = 0; member < dimension; ++member) {
      const auto found = members.find(static_cast<std::uint8_t>(member));
      const bool present = found != members.end();
      const std::uint64_t block =
          CanonicalBlock(orbit, gate, block_bits,
                         static_cast<std::uint8_t>(member));
      const int source = present ? found->second.source : -1;
      command_buckets[static_cast<std::size_t>(executor)].push_back(
          RouteCommand{orbit, block, source, executor,
                       static_cast<std::uint8_t>(member),
                       static_cast<std::uint8_t>(present), 2U});
      if (present) {
        command_buckets[static_cast<std::size_t>(source)].push_back(
            RouteCommand{orbit, block, source, executor,
                         static_cast<std::uint8_t>(member), 1U, 1U});
      }
      if (!present && source != -1) {
        throw std::logic_error("invalid absent descriptor source");
      }
    }
  }
  if (rank + 1 < world) {
    CheckMpi(MPI_Send(reserved_output_bytes.data(), world, MPI_UINT64_T,
                      rank + 1, reservation_tag, MPI_COMM_WORLD),
             "send global executor reservation token");
  }
  counters.executor_reservation_global = true;
  const auto received_commands = AlltoallvHost(command_buckets);
  counters.descriptor_bytes +=
      static_cast<std::uint64_t>(received_commands.size() * sizeof(RouteCommand));
  std::vector<RouteCommand> source_commands;
  std::vector<RouteCommand> executor_commands;
  for (const RouteCommand& command : received_commands) {
    if (command.kind == 1U && command.source == rank) {
      source_commands.push_back(command);
    }
    if (command.kind == 2U && command.executor == rank) {
      executor_commands.push_back(command);
    }
  }
  std::vector<std::vector<RouteCommand>> source_by_executor(
      static_cast<std::size_t>(world));
  for (const RouteCommand& command : source_commands) {
    source_by_executor[static_cast<std::size_t>(command.executor)].push_back(
        command);
  }
  for (auto& bucket : source_by_executor) {
    std::sort(bucket.begin(), bucket.end(), [](const RouteCommand& lhs,
                                               const RouteCommand& rhs) {
      if (lhs.orbit != rhs.orbit) return lhs.orbit < rhs.orbit;
      return lhs.member < rhs.member;
    });
  }
  std::vector<std::uint64_t> send_blocks(static_cast<std::size_t>(world));
  std::size_t total_send_blocks = 0U;
  for (int peer = 0; peer < world; ++peer) {
    send_blocks[static_cast<std::size_t>(peer)] =
        source_by_executor[static_cast<std::size_t>(peer)].size();
    total_send_blocks += source_by_executor[static_cast<std::size_t>(peer)].size();
  }
  for (int peer = 0; peer < world; ++peer) {
    const auto bytes = static_cast<std::uint64_t>(
        command_buckets[static_cast<std::size_t>(peer)].size() *
        sizeof(RouteCommand));
    counters.control_bytes_by_peer[static_cast<std::size_t>(peer)] += bytes;
    if (bytes != 0U) {
      ++counters.message_count_by_peer[static_cast<std::size_t>(peer)];
    }
  }
  DeviceBuffer<DeviceComplex> send_payload(total_send_blocks * block_size);
  std::size_t send_offset_blocks = 0U;
  for (int peer = 0; peer < world; ++peer) {
    for (const RouteCommand& command :
         source_by_executor[static_cast<std::size_t>(peer)]) {
      const std::size_t slot = FindLocalSlot(ids, command.block);
      CheckCuda(cudaMemcpy(
                    send_payload.data() +
                        (send_offset_blocks * block_size),
                    payload.data() + slot * block_size,
                    block_size * sizeof(DeviceComplex),
                    cudaMemcpyDeviceToDevice),
                "pack input payload");
      ++send_offset_blocks;
    }
  }
  DeviceBuffer<DeviceComplex> received_payload;
  std::vector<std::uint64_t> ignored_blocks;
  std::vector<int> receive_counts_blocks;
  std::vector<int> receive_displacements_blocks;
  const int node_count_dummy = 0;
  (void)node_count_dummy;
  AlltoallvDevice(send_payload, send_blocks, block_size, received_payload,
                  ignored_blocks, receive_counts_blocks,
                  receive_displacements_blocks,
                  &counters.application_host_staging_payload_bytes);
  for (int peer = 0; peer < world; ++peer) {
    const std::uint64_t bytes = send_blocks[static_cast<std::size_t>(peer)] *
                                block_size * sizeof(DeviceComplex);
    counters.payload_bytes += bytes;
    counters.payload_bytes_by_peer[static_cast<std::size_t>(peer)] += bytes;
    if (bytes != 0U) {
      ++counters.message_count_by_peer[static_cast<std::size_t>(peer)];
    }
    if (hostnames[static_cast<std::size_t>(peer)] != hostnames[static_cast<std::size_t>(rank)]) {
      counters.inter_node_payload_bytes += bytes;
    }
  }

  std::sort(executor_commands.begin(), executor_commands.end(),
            [](const RouteCommand& lhs, const RouteCommand& rhs) {
              if (lhs.source != rhs.source) return lhs.source < rhs.source;
              if (lhs.orbit != rhs.orbit) return lhs.orbit < rhs.orbit;
              return lhs.member < rhs.member;
            });
  std::map<std::uint64_t, std::vector<RouteCommand>> executor_orbits;
  std::map<int, std::size_t> source_ordinals;
  std::map<std::tuple<int, std::uint64_t, std::uint8_t>, std::size_t>
      payload_indices;
  for (const RouteCommand& command : executor_commands) {
    if (command.present != 0U) {
      const std::size_t ordinal = source_ordinals[command.source]++;
      const int base = receive_displacements_blocks[
          static_cast<std::size_t>(command.source)];
      payload_indices[std::make_tuple(command.source, command.orbit,
                                      command.member)] =
          static_cast<std::size_t>(base) + ordinal;
    }
    executor_orbits[command.orbit].push_back(command);
  }
  for (int peer = 0; peer < world; ++peer) {
    const std::size_t expected = static_cast<std::size_t>(
        receive_counts_blocks[static_cast<std::size_t>(peer)]);
    const std::size_t actual = source_ordinals[peer];
    if (expected != actual) {
      throw std::runtime_error("device payload count disagrees with route plan");
    }
  }
  std::vector<std::uint64_t> orbit_keys;
  orbit_keys.reserve(executor_orbits.size());
  for (const auto& item : executor_orbits) orbit_keys.push_back(item.first);
  const std::size_t orbit_count = orbit_keys.size();
  DeviceBuffer<DeviceComplex> orbit_input(
      orbit_count * static_cast<std::size_t>(dimension) * block_size);
  DeviceBuffer<DeviceComplex> orbit_output(
      orbit_count * static_cast<std::size_t>(dimension) * block_size);
  if (orbit_input.size() != 0U) {
    CheckCuda(cudaMemset(orbit_input.data(), 0,
                         orbit_input.size() * sizeof(DeviceComplex)),
              "clear orbit input");
  }
  std::map<std::uint64_t, std::size_t> orbit_indices;
  for (std::size_t index = 0U; index < orbit_keys.size(); ++index) {
    orbit_indices[orbit_keys[index]] = index;
    for (const RouteCommand& command : executor_orbits[orbit_keys[index]]) {
      if (command.present == 0U) continue;
      const auto found = payload_indices.find(std::make_tuple(
          command.source, command.orbit, command.member));
      if (found == payload_indices.end()) {
        throw std::runtime_error("missing receive payload index");
      }
      const std::size_t source_slot = found->second;
      const std::size_t destination_slot =
          (index * static_cast<std::size_t>(dimension) + command.member) *
          block_size;
      if (source_slot + block_size > received_payload.size() ||
          destination_slot + block_size > orbit_input.size()) {
        throw std::runtime_error(
            "route payload slot exceeds device buffer source_slot=" +
            std::to_string(source_slot) + " block_size=" +
            std::to_string(block_size) + " received_elements=" +
            std::to_string(received_payload.size()) + " destination_slot=" +
            std::to_string(destination_slot) + " orbit_elements=" +
            std::to_string(orbit_input.size()));
      }
      CheckCuda(cudaMemcpy(
                    orbit_input.data() + destination_slot,
                    received_payload.data() + source_slot * block_size,
                    block_size * sizeof(DeviceComplex),
                    cudaMemcpyDeviceToDevice),
                "assemble orbit input");
    }
  }
  const std::uint64_t work = static_cast<std::uint64_t>(orbit_input.size());
  if (work != 0U) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((work + threads - 1U) / threads);
    ApplyExternalKernel<<<blocks, threads>>>(
        orbit_output.data(), orbit_input.data(), orbit_count, block_size,
        dimension, device_gate);
    CheckCuda(cudaGetLastError(), "external orbit kernel");
  }
  DeviceBuffer<unsigned int> active_flags(orbit_count * dimension);
  if (active_flags.size() != 0U) {
    CheckCuda(cudaMemset(active_flags.data(), 0,
                         active_flags.size() * sizeof(unsigned int)),
              "clear output flags");
  }
  if (work != 0U) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((work + threads - 1U) / threads);
    MarkActiveBlocks<<<blocks, threads>>>(orbit_output.data(), active_flags.data(),
                                          orbit_count * dimension, block_size);
    CheckCuda(cudaGetLastError(), "active output flags");
    CheckCuda(cudaDeviceSynchronize(), "external orbit completion");
  }
  std::vector<unsigned int> host_flags(active_flags.size());
  if (!host_flags.empty()) {
    CheckCuda(cudaMemcpy(host_flags.data(), active_flags.data(),
                         host_flags.size() * sizeof(unsigned int),
                         cudaMemcpyDeviceToHost),
              "copy output flags");
  }
  std::vector<std::vector<OutputDescriptor>> output_by_owner(
      static_cast<std::size_t>(world));
  for (std::size_t orbit_index = 0U; orbit_index < orbit_keys.size(); ++orbit_index) {
    for (int member = 0; member < dimension; ++member) {
      const std::size_t flag = orbit_index * static_cast<std::size_t>(dimension) +
                               static_cast<std::size_t>(member);
      if (host_flags[flag] == 0U && !preserve_dense) continue;
      const std::uint64_t block = CanonicalBlock(
          orbit_keys[orbit_index], gate, block_bits,
          static_cast<std::uint8_t>(member));
      const auto owner = sparseq::distributed::OwnerForBlock(
          block, logical_blocks, static_cast<std::uint32_t>(world));
      output_by_owner[owner].push_back(OutputDescriptor{
          block, orbit_index * static_cast<std::size_t>(dimension) +
                     static_cast<std::size_t>(member)});
    }
  }
  for (auto& bucket : output_by_owner) {
    std::sort(bucket.begin(), bucket.end(),
              [](const OutputDescriptor& lhs, const OutputDescriptor& rhs) {
                return lhs.block < rhs.block;
    });
  }
  for (int peer = 0; peer < world; ++peer) {
    const auto bytes = static_cast<std::uint64_t>(
        output_by_owner[static_cast<std::size_t>(peer)].size() *
        sizeof(OutputDescriptor));
    counters.control_bytes_by_peer[static_cast<std::size_t>(peer)] += bytes;
    if (bytes != 0U) {
      ++counters.message_count_by_peer[static_cast<std::size_t>(peer)];
    }
  }
  std::size_t output_blocks = 0U;
  std::vector<std::uint64_t> output_send_blocks(static_cast<std::size_t>(world));
  for (int peer = 0; peer < world; ++peer) {
    output_send_blocks[static_cast<std::size_t>(peer)] =
        output_by_owner[static_cast<std::size_t>(peer)].size();
    output_blocks += output_by_owner[static_cast<std::size_t>(peer)].size();
  }
  DeviceBuffer<DeviceComplex> output_send(output_blocks * block_size);
  std::size_t output_offset = 0U;
  for (int peer = 0; peer < world; ++peer) {
    for (const OutputDescriptor& descriptor :
         output_by_owner[static_cast<std::size_t>(peer)]) {
      CheckCuda(cudaMemcpy(
                    output_send.data() + output_offset * block_size,
                    orbit_output.data() + descriptor.output_slot * block_size,
                    block_size * sizeof(DeviceComplex),
                    cudaMemcpyDeviceToDevice),
                "pack output payload");
      ++output_offset;
    }
  }
  const auto received_output_descriptors = AlltoallvHost(output_by_owner);
  DeviceBuffer<DeviceComplex> received_output;
  std::vector<std::uint64_t> ignored_output_blocks;
  std::vector<int> output_receive_counts;
  std::vector<int> output_receive_displacements;
  AlltoallvDevice(output_send, output_send_blocks, block_size, received_output,
                  ignored_output_blocks, output_receive_counts,
                  output_receive_displacements,
                  &counters.application_host_staging_payload_bytes);
  for (int peer = 0; peer < world; ++peer) {
    const std::uint64_t bytes = output_send_blocks[static_cast<std::size_t>(peer)] *
                                block_size * sizeof(DeviceComplex);
    counters.payload_bytes += bytes;
    counters.payload_bytes_by_peer[static_cast<std::size_t>(peer)] += bytes;
    if (bytes != 0U) {
      ++counters.message_count_by_peer[static_cast<std::size_t>(peer)];
    }
    if (hostnames[static_cast<std::size_t>(rank)] != hostnames[static_cast<std::size_t>(peer)]) {
      counters.inter_node_payload_bytes += bytes;
    }
  }
  if (received_output_descriptors.size() != received_output.size() / block_size) {
    throw std::runtime_error("output descriptor/payload count mismatch");
  }
  struct ReceivedBlock {
    std::uint64_t block;
    std::size_t payload_slot;
  };
  std::vector<ReceivedBlock> received_blocks;
  std::size_t offset = 0U;
  for (const OutputDescriptor& descriptor : received_output_descriptors) {
    received_blocks.push_back(ReceivedBlock{descriptor.block, offset++});
  }
  std::sort(received_blocks.begin(), received_blocks.end(),
            [](const ReceivedBlock& lhs, const ReceivedBlock& rhs) {
              return lhs.block < rhs.block;
            });
  ids.clear();
  ids.reserve(received_blocks.size());
  DeviceBuffer<DeviceComplex> next_payload(
      received_blocks.size() * static_cast<std::size_t>(block_size));
  for (std::size_t new_slot = 0U; new_slot < received_blocks.size(); ++new_slot) {
    if (new_slot != 0U &&
        ids.back() == received_blocks[new_slot].block) {
      throw std::runtime_error("duplicate output owner block");
    }
    ids.push_back(received_blocks[new_slot].block);
    CheckCuda(cudaMemcpy(
                  next_payload.data() + new_slot * block_size,
                  received_output.data() + received_blocks[new_slot].payload_slot *
                                                block_size,
                  block_size * sizeof(DeviceComplex),
                  cudaMemcpyDeviceToDevice),
              "sort output payload");
  }
  payload = std::move(next_payload);
}

void ApplyInternalGate(const sparseq::Gate& gate, std::uint32_t block_bits,
                       std::vector<std::uint64_t>& ids,
                       DeviceBuffer<DeviceComplex>& payload) {
  if ((gate.targets.size() != 1U && gate.targets.size() != 2U) ||
      !gate.controls.empty() ||
      std::any_of(gate.targets.begin(), gate.targets.end(),
                  [block_bits](std::uint32_t target) {
                    return target >= block_bits;
                  })) {
    throw std::invalid_argument(
        "MVP internal path supports one/two targets/no controls");
  }
  const DeviceGate device_gate = ConvertGate(gate);
  const std::uint64_t block_size = std::uint64_t{1} << block_bits;
  DeviceBuffer<DeviceComplex> output(payload.size());
  const std::uint64_t work =
      static_cast<std::uint64_t>(ids.size()) * block_size / 2U;
  if (work != 0U) {
    constexpr int threads = 256;
    const int blocks = static_cast<int>((work + threads - 1U) / threads);
    if (gate.targets.size() == 1U) {
      ApplyInternalKernel<<<blocks, threads>>>(
          output.data(), payload.data(), ids.size(), block_size,
          gate.targets[0], device_gate);
    } else {
      ApplyInternalTwoTargetKernel<<<blocks, threads>>>(
          output.data(), payload.data(), ids.size(), block_size,
          gate.targets[0], gate.targets[1], device_gate);
    }
    CheckCuda(cudaGetLastError(), "internal gate kernel");
    CheckCuda(cudaDeviceSynchronize(), "internal gate completion");
  }
  payload = std::move(output);
}

double RelativeL2(const std::vector<std::complex<double>>& actual,
                  const std::vector<std::complex<double>>& expected) {
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::infinity();
  }
  long double error = 0.0L;
  long double norm = 0.0L;
  for (std::size_t i = 0U; i < actual.size(); ++i) {
    error += static_cast<long double>(std::norm(actual[i] - expected[i]));
    norm += static_cast<long double>(std::norm(expected[i]));
  }
  return norm == 0.0L ? std::sqrt(static_cast<double>(error))
                      : std::sqrt(static_cast<double>(error / norm));
}

void WriteCanonicalStateDump(const std::filesystem::path& path,
                             const std::vector<std::complex<double>>& state) {
  std::vector<double> values(state.size() * 2U, 0.0);
  for (std::size_t i = 0U; i < state.size(); ++i) {
    values[i] = state[i].real();
    values[state.size() + i] = state[i].imag();
  }
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) throw std::runtime_error("cannot open state dump");
  stream.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(double)));
  if (!stream) throw std::runtime_error("cannot write state dump");
}

std::vector<std::complex<double>> GatherFinalState(
    const std::vector<std::uint64_t>& ids,
    const DeviceBuffer<DeviceComplex>& payload,
    std::uint64_t block_size,
    std::uint64_t logical_blocks,
    std::uint32_t qubits,
    int rank,
    int world) {
  std::vector<DeviceComplex> host_payload(payload.size());
  if (!host_payload.empty()) {
    CheckCuda(cudaMemcpy(host_payload.data(), payload.data(),
                         host_payload.size() * sizeof(DeviceComplex),
                         cudaMemcpyDeviceToHost),
              "post-timer verification payload copy");
  }
  const std::uint64_t local_count = ids.size();
  std::vector<std::uint64_t> counts(static_cast<std::size_t>(world));
  CheckMpi(MPI_Allgather(&local_count, 1, MPI_UINT64_T, counts.data(), 1,
                         MPI_UINT64_T, MPI_COMM_WORLD),
           "verification block counts");
  std::vector<int> id_counts(static_cast<std::size_t>(world));
  std::vector<int> id_displacements(static_cast<std::size_t>(world));
  // Keep logical byte offsets 64-bit. MPI_Allgatherv counts/displacements are
  // still int-sized on this Cray MPICH path, so payload verification is
  // segmented below instead of rejecting a dense q28 fallback at 2 GiB.
  std::vector<std::uint64_t> byte_displacements(static_cast<std::size_t>(world));
  std::uint64_t total_blocks = 0U;
  std::uint64_t total_bytes = 0U;
  for (int peer = 0; peer < world; ++peer) {
    id_displacements[static_cast<std::size_t>(peer)] =
        static_cast<int>(total_blocks);
    id_counts[static_cast<std::size_t>(peer)] =
        static_cast<int>(counts[static_cast<std::size_t>(peer)]);
    const std::uint64_t bytes = counts[static_cast<std::size_t>(peer)] *
                                block_size * sizeof(DeviceComplex);
    if (bytes > std::numeric_limits<std::size_t>::max() - total_bytes) {
      throw std::overflow_error("verification payload exceeds host size range");
    }
    byte_displacements[static_cast<std::size_t>(peer)] = total_bytes;
    total_blocks += counts[static_cast<std::size_t>(peer)];
    total_bytes += bytes;
  }
  std::vector<std::uint64_t> all_ids(static_cast<std::size_t>(total_blocks));
  CheckMpi(MPI_Allgatherv(ids.data(), static_cast<int>(ids.size()), MPI_UINT64_T,
                          all_ids.data(), id_counts.data(), id_displacements.data(),
                          MPI_UINT64_T, MPI_COMM_WORLD),
           "verification IDs");
  std::vector<DeviceComplex> all_payload(static_cast<std::size_t>(total_bytes) /
                                          sizeof(DeviceComplex));
  // MPI-3 count/displacement arguments are int on the site stack. Gather in
  // bounded segments so a dense q28 state remains independently checkable
  // without changing the application-level output contract. Each segment is
  // at most 64 MiB per rank and the aggregate receive segment is checked
  // against INT_MAX before the collective.
  constexpr std::uint64_t kVerificationSegmentBytes = 64U * 1024U * 1024U;
  std::uint64_t max_peer_bytes = 0U;
  for (const std::uint64_t count : counts) {
    const std::uint64_t bytes = count * block_size * sizeof(DeviceComplex);
    max_peer_bytes = std::max(max_peer_bytes, bytes);
  }
  for (std::uint64_t segment_start = 0U;
       segment_start < max_peer_bytes;
       segment_start += kVerificationSegmentBytes) {
    std::vector<int> segment_counts(static_cast<std::size_t>(world), 0);
    std::vector<int> segment_displacements(static_cast<std::size_t>(world), 0);
    std::uint64_t segment_total = 0U;
    for (int peer = 0; peer < world; ++peer) {
      const std::uint64_t peer_bytes =
          counts[static_cast<std::size_t>(peer)] * block_size *
          sizeof(DeviceComplex);
      const std::uint64_t available =
          segment_start < peer_bytes ? peer_bytes - segment_start : 0U;
      const std::uint64_t take = std::min(kVerificationSegmentBytes, available);
      if (take > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
          segment_total >
              static_cast<std::uint64_t>(std::numeric_limits<int>::max()) - take) {
        throw std::overflow_error("verification segment exceeds MPI int range");
      }
      segment_displacements[static_cast<std::size_t>(peer)] =
          static_cast<int>(segment_total);
      segment_counts[static_cast<std::size_t>(peer)] = static_cast<int>(take);
      segment_total += take;
    }
    std::vector<unsigned char> segment(static_cast<std::size_t>(segment_total));
    const std::uint64_t local_bytes =
        static_cast<std::uint64_t>(host_payload.size()) * sizeof(DeviceComplex);
    const std::uint64_t local_available =
        segment_start < local_bytes ? local_bytes - segment_start : 0U;
    const int local_take = static_cast<int>(
        std::min(kVerificationSegmentBytes, local_available));
    const auto* local_ptr =
        (host_payload.empty() || segment_start >= local_bytes)
            ? nullptr
            : reinterpret_cast<const unsigned char*>(host_payload.data()) +
                  static_cast<std::size_t>(segment_start);
    CheckMpi(MPI_Allgatherv(local_ptr, local_take, MPI_BYTE, segment.data(),
                            segment_counts.data(), segment_displacements.data(),
                            MPI_BYTE, MPI_COMM_WORLD),
             "verification payload segment");
    for (int peer = 0; peer < world; ++peer) {
      const int take = segment_counts[static_cast<std::size_t>(peer)];
      if (take == 0) continue;
      const std::uint64_t destination =
          byte_displacements[static_cast<std::size_t>(peer)] + segment_start;
      std::copy_n(segment.data() +
                      segment_displacements[static_cast<std::size_t>(peer)],
                  take,
                  reinterpret_cast<unsigned char*>(all_payload.data()) +
                      static_cast<std::size_t>(destination));
    }
  }
  std::vector<std::uint64_t> sorted_ids = all_ids;
  std::sort(sorted_ids.begin(), sorted_ids.end());
  for (std::size_t index = 1U; index < sorted_ids.size(); ++index) {
    if (sorted_ids[index] == sorted_ids[index - 1U]) {
      throw std::runtime_error("duplicate final block across owners");
    }
  }
  std::vector<std::complex<double>> state(std::size_t{1} << qubits,
                                           std::complex<double>{0.0, 0.0});
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(total_blocks), 0U);
  for (std::uint64_t peer = 0U; peer < static_cast<std::uint64_t>(world); ++peer) {
    const std::uint64_t begin =
        static_cast<std::uint64_t>(id_displacements[static_cast<std::size_t>(peer)]);
    const std::uint64_t count = counts[static_cast<std::size_t>(peer)];
    const std::size_t payload_begin = static_cast<std::size_t>(
        byte_displacements[static_cast<std::size_t>(peer)] /
        sizeof(DeviceComplex));
    for (std::uint64_t item = 0U; item < count; ++item) {
      const std::uint64_t block = all_ids[static_cast<std::size_t>(begin + item)];
      if (sparseq::distributed::OwnerForBlock(
              block, logical_blocks, static_cast<std::uint32_t>(world)) !=
          static_cast<std::uint32_t>(peer)) {
        throw std::runtime_error("final block has incorrect owner");
      }
      const std::size_t flag = static_cast<std::size_t>(begin + item);
      if (seen[flag] != 0U) throw std::runtime_error("duplicate final block");
      seen[flag] = 1U;
      for (std::uint64_t local = 0U; local < block_size; ++local) {
        const DeviceComplex value = all_payload[payload_begin +
                                                 static_cast<std::size_t>(item * block_size + local)];
        state[static_cast<std::size_t>(block * block_size + local)] =
            std::complex<double>(value.real, value.imag);
      }
    }
  }
  if (rank != 0) return {};
  return state;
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
      if (options.block_bits == 0U || options.block_bits >= options.qubits ||
          options.qubits - options.block_bits < 2U) {
        throw std::invalid_argument(
            "--block-bits must leave at least two external circuit bits");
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
    CheckCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count < 1 || (device_count != 1 && local_size > device_count)) {
      throw std::runtime_error("more MPI ranks than visible local GPUs");
    }
    // Slurm's --gpus-per-task=1 normally masks each rank to one CUDA device;
    // in that mode every rank must select visible device 0.  If the process
    // sees the whole node instead, use the shared-communicator local rank.
    const int selected_device = device_count == 1 ? 0 : local_rank;
    CheckCuda(cudaSetDevice(selected_device), "cudaSetDevice");
    const auto hostnames = GatherLocalityLabels(local_comm, rank, world);
    const auto simulation_start = std::chrono::steady_clock::now();
    const auto circuit_gates = BuildFixture(options);
    const std::string circuit_digest = options.circuit_path.empty()
                                           ? "fixture-not-common-ir"
                                           : sparseq::CircuitDigest(
                                                 sparseq::LoadCircuitJson(
                                                     options.circuit_path));
    const std::uint64_t block_size = std::uint64_t{1} << options.block_bits;
    const std::uint64_t logical_blocks = sparseq::distributed::LogicalBlockCount(
        options.qubits, options.block_bits);
    if (logical_blocks == 0U) {
      throw std::runtime_error("logical block count must be positive");
    }
    if (logical_blocks >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("logical block count exceeds host index range");
    }
    const sparseq::distributed::ShardedSupportDirectory support_directory(
        static_cast<std::uint32_t>(world), logical_blocks);
    std::vector<std::uint64_t> ids;
    if (sparseq::distributed::OwnerForBlock(0U, logical_blocks,
                                            static_cast<std::uint32_t>(world)) ==
        static_cast<std::uint32_t>(rank)) {
      ids.push_back(0U);
    }
    std::vector<DeviceComplex> initial(ids.size() * block_size);
    if (!initial.empty()) initial.front().real = 1.0;
    DeviceBuffer<DeviceComplex> payload;
    CopyHostToDevice(payload, initial);
    // Runtime admission is deliberately fail-closed.  The controller may
    // only choose a backend after a frozen prediction policy is supplied;
    // this MVP has no validated prediction coefficients yet, so both timing
    // features are NaN and the decision remains HOLD.  We still perform the
    // real HBM overlap preflight and emit it in the receipt so the eventual
    // one-way dense conversion cannot silently overcommit a rank.
    const std::uint64_t ownership_quotient = logical_blocks /
                                              static_cast<std::uint64_t>(world);
    const std::uint64_t ownership_remainder = logical_blocks %
                                               static_cast<std::uint64_t>(world);
    const std::uint64_t local_first_block =
        ownership_quotient * static_cast<std::uint64_t>(rank) +
        ownership_remainder * static_cast<std::uint64_t>(rank) /
            static_cast<std::uint64_t>(world);
    const std::uint64_t local_end_block =
        ownership_quotient * static_cast<std::uint64_t>(rank + 1) +
        ownership_remainder * static_cast<std::uint64_t>(rank + 1) /
            static_cast<std::uint64_t>(world);
    if (local_end_block < local_first_block ||
        local_end_block - local_first_block >
            std::numeric_limits<std::size_t>::max() / block_size) {
      throw std::overflow_error("dense fallback local slice overflow");
    }
    const std::uint64_t local_dense_elements =
        (local_end_block - local_first_block) * block_size;
    if (local_dense_elements >
        std::numeric_limits<std::size_t>::max() / sizeof(DeviceComplex)) {
      throw std::overflow_error("dense fallback byte size overflow");
    }
    std::size_t free_hbm = 0U;
    std::size_t total_hbm = 0U;
    CheckCuda(cudaMemGetInfo(&free_hbm, &total_hbm),
              "dense fallback HBM preflight");
    (void)total_hbm;
    const auto fallback_plan =
        sparseq::distributed::ExactDenseFallback::Preflight({
            static_cast<std::uint64_t>(free_hbm),
            static_cast<std::uint64_t>(payload.size() * sizeof(DeviceComplex)),
            static_cast<std::uint64_t>(local_dense_elements *
                                       sizeof(DeviceComplex)),
            static_cast<std::uint64_t>(local_dense_elements *
                                       sizeof(DeviceComplex))});
    if (ids.size() > static_cast<std::size_t>(logical_blocks)) {
      throw std::runtime_error(
          "rank-local initial active block count exceeds logical block count");
    }
    std::uint64_t local_active_blocks = static_cast<std::uint64_t>(ids.size());
    std::uint64_t global_active_blocks = 0U;
    CheckMpi(MPI_Allreduce(&local_active_blocks, &global_active_blocks, 1,
                           MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD),
             "controller active-support witness");
    if (global_active_blocks > logical_blocks) {
      throw std::runtime_error(
          "initial active block count exceeds logical block count");
    }
    const sparseq::distributed::ControllerFeatures controller_features{
        static_cast<double>(global_active_blocks) /
            static_cast<double>(logical_blocks),
        0.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN(),
        fallback_plan.ready};
    RunCounters counters;
    counters.dense_fallback_preflight_ready = fallback_plan.ready;
    counters.dense_fallback_peak_bytes = fallback_plan.peak_bytes;
    counters.dense_fallback_free_hbm_bytes =
        static_cast<std::uint64_t>(free_hbm);
    if (options.research_prototype_mode) {
      // Research runs exercise the sparse implementation directly.  They do
      // not consume the unfitted frozen controller or silently cross over to
      // the dense fallback, so timing cells remain explicit and comparable.
      counters.controller_decision =
          sparseq::distributed::BackendDecision::kSparse;
    } else {
      sparseq::distributed::BackendController controller;
      controller.Freeze({});
      counters.controller_decision = controller.Decide(controller_features);
      counters.controller_evaluated = true;
      if (options.force_dense_fallback) {
        if (!fallback_plan.ready) {
          throw std::runtime_error(
              "forced dense fallback rejected by HBM capacity preflight");
        }
        counters.controller_decision =
            sparseq::distributed::BackendDecision::kDenseFallback;
        counters.controller_override = true;
      }
    }
    const bool transactional_publication =
        TransactionalPublicationEnabled(!options.circuit_path.empty());
    std::optional<sparseq::distributed::DistributedTransaction> transaction;
    sparseq::distributed::Generation generation{circuit_digest, 0U, 0U, 0U,
                                                 0U};
    bool transaction_publish_pass = !transactional_publication;
    if (transactional_publication) {
      const auto initial_descriptors = BuildCommittedDescriptors(
          ids, payload, block_size, static_cast<std::uint32_t>(rank), generation);
      support_directory.ValidateOwnerStream(
          generation, static_cast<std::uint32_t>(rank), initial_descriptors);
      transaction.emplace(
          generation, initial_descriptors);
      transaction_publish_pass = true;
    }
    if (counters.controller_decision ==
        sparseq::distributed::BackendDecision::kDenseFallback) {
      MaterializeDenseFallback(logical_blocks,
                               static_cast<std::uint32_t>(world),
                               static_cast<std::uint32_t>(rank), block_size, ids,
                               payload);
      counters.dense_fallback_active = true;
      if (transactional_publication) {
        const auto dense_descriptors = BuildCommittedDescriptors(
            ids, payload, block_size, static_cast<std::uint32_t>(rank),
            generation);
        support_directory.ValidateOwnerStream(
            generation, static_cast<std::uint32_t>(rank), dense_descriptors);
        transaction.reset();
        transaction.emplace(generation, dense_descriptors);
      }
    }
    std::vector<double> gate_ms;
    gate_ms.reserve(circuit_gates.size());
    const auto is_internal_gate = [bits = options.block_bits](
                                      const sparseq::Gate& gate) {
      return std::all_of(
          gate.targets.begin(), gate.targets.end(),
          [bits](std::uint32_t target) { return target < bits; });
    };
    // A consecutive internal-only circuit cannot change block ownership or
    // support.  In the opt-in epoch experiment, execute all such gates on one
    // candidate snapshot and perform one generation-bound transaction at the
    // epoch boundary.  This preserves the witness/publication contract while
    // measuring the cost that can be amortized by a production monomial/phase
    // epoch.  The default remains one transaction per gate until held-out
    // evidence promotes this mode.
    const bool internal_epoch_mode =
        InternalEpochModeEnabled() && transactional_publication &&
        !counters.dense_fallback_active && !circuit_gates.empty() &&
        std::all_of(circuit_gates.begin(), circuit_gates.end(),
                    is_internal_gate);
    if (internal_epoch_mode) {
      CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "internal epoch barrier");
      const auto epoch_start = std::chrono::steady_clock::now();
      ValidateGlobalGeneration(generation, world);
      std::vector<std::uint64_t> candidate_ids = ids;
      DeviceBuffer<DeviceComplex> candidate_payload = CloneDeviceBuffer(payload);
      for (const sparseq::Gate& gate : circuit_gates) {
        ApplyInternalGate(gate, options.block_bits, candidate_ids,
                          candidate_payload);
      }
      sparseq::distributed::Generation next_generation = generation;
      next_generation.semantic += circuit_gates.size();
      next_generation.support += circuit_gates.size();
      ValidateGlobalGeneration(next_generation, world);
      const auto candidate_descriptors = BuildCommittedDescriptors(
          candidate_ids, candidate_payload, block_size,
          static_cast<std::uint32_t>(rank), next_generation);
      support_directory.ValidateOwnerStream(
          next_generation, static_cast<std::uint32_t>(rank),
          candidate_descriptors);
      sparseq::distributed::CandidateManifest candidate{
          generation, next_generation, candidate_descriptors};
      candidate.gate_count = circuit_gates.size();
      const sparseq::distributed::RankWitness local_witness =
          transaction->Prepare(candidate);
      const int local_prepared = local_witness.prepared ? 1 : 0;
      int global_prepared = 0;
      CheckMpi(MPI_Allreduce(&local_prepared, &global_prepared, 1, MPI_INT,
                             MPI_MIN, MPI_COMM_WORLD),
               "internal epoch prepared witness");
      const std::uint64_t local_count = local_witness.descriptor_count;
      const std::uint64_t local_bytes = local_witness.payload_bytes;
      std::uint64_t global_count = 0U;
      std::uint64_t global_bytes = 0U;
      CheckMpi(MPI_Allreduce(&local_count, &global_count, 1, MPI_UINT64_T,
                             MPI_SUM, MPI_COMM_WORLD),
               "internal epoch descriptor count witness");
      CheckMpi(MPI_Allreduce(&local_bytes, &global_bytes, 1, MPI_UINT64_T,
                             MPI_SUM, MPI_COMM_WORLD),
               "internal epoch payload byte witness");
      std::uint64_t local_digest_hash = 1469598103934665603ULL;
      for (const char byte : local_witness.digest) {
        local_digest_hash ^= static_cast<unsigned char>(byte);
        local_digest_hash *= 1099511628211ULL;
      }
      std::uint64_t global_digest_hash = 0U;
      CheckMpi(MPI_Allreduce(&local_digest_hash, &global_digest_hash, 1,
                             MPI_UINT64_T, MPI_BXOR, MPI_COMM_WORLD),
               "internal epoch digest witness");
      std::ostringstream aggregate_digest;
      aggregate_digest << "aggregate-xor-v1:" << std::hex << global_digest_hash;
      sparseq::distributed::RankWitness global_witness{
          global_prepared != 0, generation, next_generation, global_count,
          global_bytes, aggregate_digest.str()};
      const auto status = transaction->Publish(candidate, {global_witness});
      const int local_published =
          status == sparseq::distributed::TransactionStatus::kCommitted ? 1 : 0;
      int global_published = 0;
      CheckMpi(MPI_Allreduce(&local_published, &global_published, 1, MPI_INT,
                             MPI_MIN, MPI_COMM_WORLD),
               "internal epoch post-publish acknowledgement");
      if (global_published == 0) {
        throw std::runtime_error("internal epoch transaction aborted");
      }
      CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "internal epoch post-publish barrier");
      generation = next_generation;
      ids = std::move(candidate_ids);
      payload = std::move(candidate_payload);
      counters.gates = circuit_gates.size();
      ++counters.transaction_epochs;
      CheckCuda(cudaDeviceSynchronize(), "internal epoch synchronize");
      const auto epoch_stop = std::chrono::steady_clock::now();
      const double epoch_ms = std::chrono::duration<double, std::milli>(
                                  epoch_stop - epoch_start)
                                  .count();
      gate_ms.assign(circuit_gates.size(),
                     epoch_ms / static_cast<double>(circuit_gates.size()));
    } else {
    for (const sparseq::Gate& gate : circuit_gates) {
      CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "gate barrier");
      const auto start = std::chrono::steady_clock::now();
      ValidateGlobalGeneration(generation, world);
      const bool all_internal = std::all_of(
          gate.targets.begin(), gate.targets.end(),
          [bits = options.block_bits](std::uint32_t target) { return target < bits; });
      const bool all_external = std::all_of(
          gate.targets.begin(), gate.targets.end(),
          [bits = options.block_bits](std::uint32_t target) { return target >= bits; });
      if (transactional_publication) {
        std::vector<std::uint64_t> candidate_ids = ids;
        DeviceBuffer<DeviceComplex> candidate_payload = CloneDeviceBuffer(payload);
        if (all_internal) {
          ApplyInternalGate(gate, options.block_bits, candidate_ids,
                            candidate_payload);
        } else if (all_external) {
          RouteExternalGate(gate, options.block_bits, logical_blocks, rank, world,
                            hostnames, generation, options.force_remote_executor,
                            counters.dense_fallback_active,
                            candidate_ids, candidate_payload,
                            counters);
        } else {
          throw std::invalid_argument(
              "mixed internal/external MVP gate unsupported");
        }
        sparseq::distributed::Generation next_generation = generation;
        ++next_generation.semantic;
        ++next_generation.support;
        ValidateGlobalGeneration(next_generation, world);
        const auto candidate_descriptors = BuildCommittedDescriptors(
            candidate_ids, candidate_payload, block_size,
            static_cast<std::uint32_t>(rank), next_generation);
        support_directory.ValidateOwnerStream(
            next_generation, static_cast<std::uint32_t>(rank),
            candidate_descriptors);
        sparseq::distributed::CandidateManifest candidate{
            generation,
            next_generation,
            candidate_descriptors};
        const sparseq::distributed::RankWitness local_witness =
            transaction->Prepare(candidate);
        const int local_prepared = local_witness.prepared ? 1 : 0;
        int global_prepared = 0;
        CheckMpi(MPI_Allreduce(&local_prepared, &global_prepared, 1, MPI_INT,
                               MPI_MIN, MPI_COMM_WORLD),
                 "transaction prepared witness");
        const std::uint64_t local_count = local_witness.descriptor_count;
        const std::uint64_t local_bytes = local_witness.payload_bytes;
        std::uint64_t global_count = 0U;
        std::uint64_t global_bytes = 0U;
        CheckMpi(MPI_Allreduce(&local_count, &global_count, 1, MPI_UINT64_T,
                               MPI_SUM, MPI_COMM_WORLD),
                 "transaction descriptor count witness");
        CheckMpi(MPI_Allreduce(&local_bytes, &global_bytes, 1, MPI_UINT64_T,
                               MPI_SUM, MPI_COMM_WORLD),
                 "transaction payload byte witness");
        std::uint64_t local_digest_hash = 1469598103934665603ULL;
        for (const char byte : local_witness.digest) {
          local_digest_hash ^= static_cast<unsigned char>(byte);
          local_digest_hash *= 1099511628211ULL;
        }
        std::uint64_t global_digest_hash = 0U;
        CheckMpi(MPI_Allreduce(&local_digest_hash, &global_digest_hash, 1,
                               MPI_UINT64_T, MPI_BXOR, MPI_COMM_WORLD),
                 "transaction digest witness");
        std::ostringstream aggregate_digest;
        aggregate_digest << "aggregate-xor-v1:" << std::hex
                         << global_digest_hash;
        sparseq::distributed::RankWitness global_witness{
            global_prepared != 0,
            generation,
            next_generation,
            global_count,
            global_bytes,
            aggregate_digest.str()};
        const auto status = transaction->Publish(candidate, {global_witness});
        const int local_published =
            status == sparseq::distributed::TransactionStatus::kCommitted ? 1 : 0;
        int global_published = 0;
        CheckMpi(MPI_Allreduce(&local_published, &global_published, 1, MPI_INT,
                               MPI_MIN, MPI_COMM_WORLD),
                 "transaction post-publish acknowledgement");
        if (global_published == 0) {
          throw std::runtime_error("generation-bound transaction aborted");
        }
        // Do not expose the next generation until every rank has completed its
        // local candidate swap and the collective acknowledgement agrees.
        CheckMpi(MPI_Barrier(MPI_COMM_WORLD),
                 "transaction post-publish barrier");
        ++counters.transaction_epochs;
        generation = next_generation;
        ids = std::move(candidate_ids);
        payload = std::move(candidate_payload);
      } else if (all_internal) {
        ApplyInternalGate(gate, options.block_bits, ids, payload);
      } else if (all_external) {
        RouteExternalGate(gate, options.block_bits, logical_blocks, rank, world,
                          hostnames, generation, options.force_remote_executor,
                          counters.dense_fallback_active,
                          ids, payload, counters);
      } else {
        throw std::invalid_argument("mixed internal/external MVP gate unsupported");
      }
      ++counters.gates;
      CheckCuda(cudaDeviceSynchronize(), "gate synchronize");
      const auto stop = std::chrono::steady_clock::now();
      gate_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    }
    // Full-state reconstruction is an explicit output/verification action,
    // not an implicit cost of every timed run.  The old runner always
    // gathered the entire logical state even with --no-verify and no --dump,
    // while the dense denominator skipped that work; that made cross-node
    // timing rows incomparable.  Keep the independent oracle and canonical
    // dump paths intact, but leave the state sharded for no-output timing.
    std::vector<std::complex<double>> final_state;
    if (options.verify || !options.dump.empty()) {
      final_state = GatherFinalState(ids, payload, block_size, logical_blocks,
                                     options.qubits, rank, world);
    }
    const bool accuracy_evaluated = options.verify;
    double relative_l2 = 0.0;
    bool accuracy_pass = false;
    if (rank == 0 && options.verify) {
      sparseq::DenseBackend reference;
      reference.Initialize(options.qubits);
      std::vector<std::complex<double>> initial_state(
          std::size_t{1} << options.qubits, std::complex<double>{0.0, 0.0});
      initial_state.front() = std::complex<double>{1.0, 0.0};
      reference.ImportState(initial_state);
      for (const sparseq::Gate& gate : circuit_gates) reference.ApplyGate(gate);
      relative_l2 = RelativeL2(final_state, reference.ExportState());
      accuracy_pass = relative_l2 <= 1.0e-12;
    }
    if (rank == 0 && !options.dump.empty()) {
      WriteCanonicalStateDump(options.dump, final_state);
    }
    CheckMpi(MPI_Bcast(&relative_l2, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD),
             "broadcast relative l2");
    int accuracy_int = accuracy_pass ? 1 : 0;
    CheckMpi(MPI_Bcast(&accuracy_int, 1, MPI_INT, 0, MPI_COMM_WORLD),
             "broadcast accuracy");
    accuracy_pass = accuracy_int != 0;
    const auto simulation_stop = std::chrono::steady_clock::now();
    if (ids.size() > static_cast<std::size_t>(logical_blocks)) {
      throw std::runtime_error(
          "rank-local final active block count exceeds logical block count");
    }
    const std::uint64_t local_final_active_blocks =
        static_cast<std::uint64_t>(ids.size());
    std::uint64_t global_final_active_blocks = 0U;
    CheckMpi(MPI_Allreduce(&local_final_active_blocks,
                           &global_final_active_blocks, 1, MPI_UINT64_T,
                           MPI_SUM, MPI_COMM_WORLD),
             "final active-support witness");
    if (global_final_active_blocks > logical_blocks) {
      throw std::runtime_error(
          "final active block count exceeds logical block count");
    }
    const double initial_support_density =
        static_cast<double>(global_active_blocks) /
        static_cast<double>(logical_blocks);
    const double final_support_density =
        static_cast<double>(global_final_active_blocks) /
        static_cast<double>(logical_blocks);
    const double local_simulation_ms =
        std::chrono::duration<double, std::milli>(simulation_stop - simulation_start).count();
    double simulation_end_to_end_ms = 0.0;
    CheckMpi(MPI_Reduce(&local_simulation_ms, &simulation_end_to_end_ms, 1,
                        MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD),
             "simulation end-to-end timing reduction");
    std::uint64_t global_inter_bytes = 0U;
    CheckMpi(MPI_Reduce(&counters.inter_node_payload_bytes, &global_inter_bytes,
                        1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD),
             "reduce inter-node bytes");
    // Payload accounting is accumulated per source rank while packing both
    // input and output routes.  The receipt is emitted by rank 0, but its
    // payload_bytes field is a job-wide logical byte count; reduce it before
    // comparing it with the gathered P-by-P matrix.  Emitting rank-0's local
    // value here silently broke conservation whenever more than one rank
    // transferred data.
    std::uint64_t global_payload_bytes = 0U;
    CheckMpi(MPI_Reduce(&counters.payload_bytes, &global_payload_bytes, 1,
                        MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD),
             "reduce payload bytes");
    std::uint64_t global_descriptor_bytes = 0U;
    CheckMpi(MPI_Reduce(&counters.descriptor_bytes, &global_descriptor_bytes,
                        1, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD),
             "reduce descriptor bytes");
    std::uint64_t global_host_staging_bytes = 0U;
    CheckMpi(MPI_Reduce(&counters.application_host_staging_payload_bytes,
                        &global_host_staging_bytes, 1, MPI_UINT64_T, MPI_SUM,
                        0, MPI_COMM_WORLD),
             "reduce host staging bytes");
    const std::uint64_t local_free_hbm = counters.dense_fallback_free_hbm_bytes;
    std::uint64_t minimum_free_hbm = 0U;
    CheckMpi(MPI_Reduce(&local_free_hbm, &minimum_free_hbm, 1, MPI_UINT64_T,
                        MPI_MIN, 0, MPI_COMM_WORLD),
             "reduce dense fallback free HBM");
    const std::uint64_t local_peak_bytes = counters.dense_fallback_peak_bytes;
    std::uint64_t maximum_peak_bytes = 0U;
    CheckMpi(MPI_Reduce(&local_peak_bytes, &maximum_peak_bytes, 1,
                        MPI_UINT64_T, MPI_MAX, 0, MPI_COMM_WORLD),
             "reduce dense fallback peak bytes");
    const int local_preflight_ready =
        counters.dense_fallback_preflight_ready ? 1 : 0;
    int all_preflight_ready = 0;
    CheckMpi(MPI_Reduce(&local_preflight_ready, &all_preflight_ready, 1,
                        MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD),
             "reduce dense fallback preflight");
    // The forced-remote diagnostic is selected by whichever coordinator sees
    // the active orbit.  Rank 0 may not own that orbit, so a rank-local flag
    // must never determine the provenance label in the final receipt.
    const int local_forced_route = counters.forced_executor_route ? 1 : 0;
    int global_forced_route = 0;
    CheckMpi(MPI_Allreduce(&local_forced_route, &global_forced_route, 1,
                           MPI_INT, MPI_MAX, MPI_COMM_WORLD),
             "reduce forced route provenance");
    const int local_controller_override = counters.controller_override ? 1 : 0;
    int global_controller_override = 0;
    CheckMpi(MPI_Reduce(&local_controller_override, &global_controller_override,
                        1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD),
             "reduce controller override");
    double local_total_ms =
        std::accumulate(gate_ms.begin(), gate_ms.end(), 0.0);
    double max_total_ms = 0.0;
    CheckMpi(MPI_Reduce(&local_total_ms, &max_total_ms, 1, MPI_DOUBLE, MPI_MAX,
                        0, MPI_COMM_WORLD),
             "reduce gate time");
    // Gather logical application accounting into explicit P-by-P matrices.
    // Row r is the outgoing accounting from rank r and column p is its
    // destination.  These are not physical NIC-wire counters; unavailable
    // hardware attribution remains outside this schema.
    const auto accounting_vector = [world](
        const std::vector<std::uint64_t>& values) {
      std::vector<std::uint64_t> result(static_cast<std::size_t>(world), 0U);
      if (values.size() == result.size()) result = values;
      return result;
    };
    const auto local_control_matrix =
        accounting_vector(counters.control_bytes_by_peer);
    const auto local_payload_matrix =
        accounting_vector(counters.payload_bytes_by_peer);
    const auto local_message_matrix =
        accounting_vector(counters.message_count_by_peer);
    std::vector<std::uint64_t> control_matrix;
    std::vector<std::uint64_t> payload_matrix;
    std::vector<std::uint64_t> message_matrix;
    if (rank == 0) {
      const auto matrix_size = static_cast<std::size_t>(world) *
                               static_cast<std::size_t>(world);
      control_matrix.resize(matrix_size);
      payload_matrix.resize(matrix_size);
      message_matrix.resize(matrix_size);
    }
    CheckMpi(MPI_Gather(local_control_matrix.data(), world, MPI_UINT64_T,
                        rank == 0 ? control_matrix.data() : nullptr, world,
                        MPI_UINT64_T, 0, MPI_COMM_WORLD),
             "gather control accounting matrix");
    CheckMpi(MPI_Gather(local_payload_matrix.data(), world, MPI_UINT64_T,
                        rank == 0 ? payload_matrix.data() : nullptr, world,
                        MPI_UINT64_T, 0, MPI_COMM_WORLD),
             "gather payload accounting matrix");
    CheckMpi(MPI_Gather(local_message_matrix.data(), world, MPI_UINT64_T,
                        rank == 0 ? message_matrix.data() : nullptr, world,
                        MPI_UINT64_T, 0, MPI_COMM_WORLD),
             "gather message accounting matrix");
    if (rank == 0) {
      const std::uint64_t matrix_payload_sum = std::accumulate(
          payload_matrix.begin(), payload_matrix.end(), std::uint64_t{0});
      if (matrix_payload_sum != global_payload_bytes) {
        throw std::runtime_error(
            "logical payload matrix does not conserve global payload bytes");
      }
      const std::uint64_t matrix_control_sum = std::accumulate(
          control_matrix.begin(), control_matrix.end(), std::uint64_t{0});
      if (matrix_control_sum < global_descriptor_bytes) {
        throw std::runtime_error(
            "logical control matrix is smaller than global descriptors");
      }
      std::vector<std::string> unique_hosts = hostnames;
      std::sort(unique_hosts.begin(), unique_hosts.end());
      unique_hosts.erase(std::unique(unique_hosts.begin(), unique_hosts.end()),
                         unique_hosts.end());
      const bool physical_pass = accuracy_pass &&
                                  counters.full_payload_allgather_calls == 0U &&
                                  counters.per_gate_full_state_reconstruction_calls == 0U &&
                                  global_host_staging_bytes == 0U &&
                                  (unique_hosts.size() == 1U || global_inter_bytes > 0U);
      const bool word_fallback = UseWordFallbackTransport();
      const bool host_staged = UseHostStagedTransport();
      const bool transport_claim_eligible = !word_fallback && !host_staged;
      const bool claim_evidence_eligible =
          !options.research_prototype_mode && physical_pass &&
          transport_claim_eligible &&
          counters.executor_reservation_global &&
          transactional_publication && !options.circuit_path.empty() &&
          world >= 2 && ClaimConfirmationModeEnabled() &&
          global_controller_override == 0;
      std::ostream* output = &std::cout;
      std::ofstream file;
      if (options.output != "-") {
        file.open(options.output);
        if (!file) throw std::runtime_error("cannot open output");
        output = &file;
      }
      const auto emit_matrix = [&](const std::vector<std::uint64_t>& matrix) {
        *output << '[';
        for (std::size_t index = 0U; index < matrix.size(); ++index) {
          if (index != 0U) *output << ',';
          *output << matrix[index];
        }
        *output << ']';
      };
      *output << std::setprecision(17)
              << "{\"record_type\":\"distributed_run\","
              << "\"claim_scope\":\"physical_distributed\","
              << "\"execution_model\":\"physical_sharded_sparse_v2_mvp\","
              << "\"research_prototype_mode\":"
              << (options.research_prototype_mode ? "true" : "false") << ","
              << "\"state_semantics\":\"single_sharded_state\","
              << "\"support_directory\":\"descriptor_owner_manifest_mvp\","
              << "\"owner_policy\":\"range_v1\","
              << "\"payload_wire_datatype\":\"MPI_UINT64_T\","
              << "\"payload_chunk_values\":"
              << (word_fallback ? 1 : CoalescedChunkValues()) << ","
              << "\"transport_mode\":\""
              << (word_fallback
                      ? "word-fallback"
                      : (host_staged ? "host-staged-coalesced"
                                     : "coalesced-isend-irecv"))
              << "\","
              << "\"transport_schedule\":\""
              << (word_fallback
                      ? "pairwise-sendrecv"
                      : (host_staged ? "host-all-peer-bounded-rounds"
                                     : "all-peer-bounded-rounds"))
              << "\","
              << "\"transport_peer_window\":"
              << ((word_fallback || host_staged) ? 1 : std::max(world - 1, 0))
              << ","
              << "\"executor_policy\":\"largest-input-owner-with-reservation-v1\","
              << "\"executor_reservation_global\":"
              << (counters.executor_reservation_global ? "true" : "false")
              << ","
              << "\"route_origin\":\""
              << (global_forced_route != 0 ? "forced_diagnostic"
                                           : "production_planner_realized")
              << "\","
              << "\"force_remote_requested\":"
              << (options.force_remote_executor ? "true" : "false") << ","
              << "\"forced_route_attempts\":"
              << counters.forced_route_attempts << ","
              << "\"forced_route_realized\":"
              << counters.forced_route_realized << ","
              << "\"forced_route_present_orbits\":"
              << counters.forced_route_present_orbits << ","
              << "\"forced_route_missing_source\":"
              << counters.forced_route_missing_source << ","
              << "\"forced_route_remote_candidates\":"
              << counters.forced_route_remote_candidates << ","
              << "\"rank_count\":" << world << ","
              << "\"node_count\":" << unique_hosts.size() << ","
              << "\"gpu_count\":" << world << ","
              << "\"qubits\":" << options.qubits << ","
              << "\"block_bits\":" << options.block_bits << ","
              << "\"logical_block_count\":" << logical_blocks << ","
              << "\"initial_active_blocks\":" << global_active_blocks << ","
              << "\"initial_support_density\":"
              << initial_support_density << ","
              << "\"final_active_blocks\":" << global_final_active_blocks
              << ","
              << "\"final_support_density\":" << final_support_density
              << ","
              << "\"seed\":" << options.seed << ","
              << "\"precision\":\"fp64\","
              << "\"workload\":\"" << options.workload << "\","
              << "\"gate_count\":" << circuit_gates.size() << ","
              << "\"transaction_epochs\":" << counters.transaction_epochs << ","
              << "\"internal_epoch_mode\":"
              << (InternalEpochModeEnabled() ? "true" : "false") << ","
              << "\"common_ir_consumed\":"
              << (!options.circuit_path.empty() ? "true" : "false") << ","
              << "\"circuit_digest\":\"" << circuit_digest << "\","
              << "\"transaction_enabled\":"
              << (transactional_publication ? "true" : "false") << ","
              << "\"transaction_generation\":" << generation.semantic << ","
              << "\"transaction_publish_pass\":"
              << (transaction_publish_pass ? "true" : "false") << ","
              << "\"dense_fallback_runtime_integrated\":"
              << (counters.dense_fallback_active ? "true" : "false") << ","
              << "\"dense_fallback_active\":"
              << (counters.dense_fallback_active ? "true" : "false") << ","
              << "\"controller_override\":"
              << (counters.controller_override ? "true" : "false") << ","
              << "\"backend_controller_evaluated\":"
              << (counters.controller_evaluated ? "true" : "false") << ","
              << "\"dense_fallback_preflight_all_ranks_ready\":"
              << (all_preflight_ready != 0 ? "true" : "false") << ","
              << "\"dense_fallback_min_free_hbm_bytes\":"
              << minimum_free_hbm << ","
              << "\"dense_fallback_max_peak_bytes\":"
              << maximum_peak_bytes << ","
              << "\"backend_controller_decision\":\""
              << BackendDecisionName(counters.controller_decision) << "\","
              << "\"max_rank_end_to_end_ms\":" << max_total_ms << ","
              << "\"gate_steady_state_ms\":" << max_total_ms << ","
              << "\"simulation_end_to_end_ms\":" << simulation_end_to_end_ms << ","
              << "\"descriptor_bytes\":" << global_descriptor_bytes << ","
              << "\"payload_bytes\":" << global_payload_bytes << ","
              << "\"inter_node_payload_bytes\":" << global_inter_bytes << ","
              << "\"full_payload_allgather_calls\":0,"
              << "\"per_gate_full_state_reconstruction_calls\":0,"
              << "\"verification_host_reconstruction_calls\":"
              << ((options.verify || !options.dump.empty()) ? 1 : 0) << ","
              << "\"verification_outside_timed_path\":true,"
              << "\"timed_scope\":\"gate_steady_state_includes_planning_pack_transfer_unpack_kernel_witness_commit;simulation_end_to_end_includes_initialization_and_requested_final_materialization\","
              << "\"application_host_staging_payload_bytes\":"
              << global_host_staging_bytes << ","
              << "\"logical_matrix_layout\":\"row=source_rank,column=destination_rank\","
              << "\"logical_control_bytes_matrix\":";
      emit_matrix(control_matrix);
      *output << ",\"logical_payload_bytes_matrix\":";
      emit_matrix(payload_matrix);
      *output << ",\"logical_message_count_matrix\":";
      emit_matrix(message_matrix);
      *output << ","
              << "\"replicated_full_state\":false,"
              << "\"dense_replay_all_ranks\":false,"
              << "\"relative_l2\":" << relative_l2 << ","
              << "\"accuracy_evaluated\":"
              << (accuracy_evaluated ? "true" : "false") << ","
              << "\"accuracy_pass\":" << (accuracy_pass ? "true" : "false")
              << ",\"physical_shard_pass\":"
              << (physical_pass ? "true" : "false")
              << ",\"transport_claim_eligible\":"
              << (transport_claim_eligible ? "true" : "false")
              << ",\"claim_eligible\":"
              << (claim_evidence_eligible ? "true" : "false")
              << ",\"claim_hold_reason\":\""
              << (claim_evidence_eligible
                      ? ""
                      : ClaimHoldReason(
                            options.research_prototype_mode,
                            accuracy_evaluated, word_fallback, host_staged,
                            global_controller_override != 0,
                            ClaimConfirmationModeEnabled(),
                            transactional_publication))
              << "\"}\n";
    }
    CheckMpi(MPI_Comm_free(&local_comm), "MPI_Comm_free");
    CheckMpi(MPI_Finalize(), "MPI_Finalize");
    return (!accuracy_evaluated || accuracy_pass) ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "orbitsparse-mpi-sharded-mvp rank=" << rank
              << " ERROR: " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 2);
    return 2;
  }
}
