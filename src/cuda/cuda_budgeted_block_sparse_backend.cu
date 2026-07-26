#include "sparseq/cuda_budgeted_block_sparse_backend.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

constexpr std::string_view kBackendName =
    "budgeted_block_sparse_cuda";
constexpr unsigned int kThreadsPerBlock = 256U;
constexpr unsigned int kMaximumGridBlocks = 65535U;
std::atomic<std::int64_t> allocation_failure_countdown{-1};
std::atomic<bool> structural_zero_misclassification_for_testing{false};

constexpr std::size_t kStructuralZeroDecisionCount = 0U;
constexpr std::size_t kStructuralFalseZeroCount = 1U;
constexpr std::size_t kStructuralFaultClaimed = 2U;
constexpr std::size_t kStructuralAuditCounterCount = 3U;

void MaybeFailDeviceAllocationForTesting() {
  std::int64_t current =
      allocation_failure_countdown.load(std::memory_order_relaxed);
  while (current >= 0) {
    const std::int64_t next = current == 0 ? -1 : current - 1;
    if (allocation_failure_countdown.compare_exchange_weak(
            current, next, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      if (current == 0) {
        throw std::bad_alloc();
      }
      return;
    }
  }
}

[[noreturn]] void ThrowCudaError(cudaError_t error, const char* expression,
                                 const char* file, int line) {
  throw std::runtime_error(std::string("CUDA call failed: ") + expression +
                           " at " + file + ':' + std::to_string(line) +
                           ": " + cudaGetErrorString(error));
}

void CheckCuda(cudaError_t error, const char* expression, const char* file,
               int line) {
  if (error != cudaSuccess) {
    ThrowCudaError(error, expression, file, line);
  }
}

#define SPARSEQ_BUDGET_CUDA_CHECK(expression) \
  CheckCuda((expression), #expression, __FILE__, __LINE__)

[[nodiscard]] std::size_t CheckedElementCount(std::uint64_t count,
                                              std::size_t element_size) {
  if (element_size == 0U ||
      count > static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max() / element_size)) {
    throw std::length_error("CUDA allocation size is not representable");
  }
  return static_cast<std::size_t>(count);
}

[[nodiscard]] std::uint64_t CheckedMultiply(std::uint64_t left,
                                            std::uint64_t right) {
  if (right != 0U &&
      left > std::numeric_limits<std::uint64_t>::max() / right) {
    throw std::length_error("CUDA element count overflows uint64_t");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t SaturatingAdd(std::uint64_t left,
                                          std::uint64_t right) noexcept {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left + right;
}

[[nodiscard]] std::uint64_t SaturatingMultiply(
    std::uint64_t left, std::uint64_t right) noexcept {
  if (right != 0U &&
      left > std::numeric_limits<std::uint64_t>::max() / right) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

void SaturatingIncrement(std::uint64_t& value) noexcept {
  if (value != std::numeric_limits<std::uint64_t>::max()) {
    ++value;
  }
}

void SaturatingAccumulate(std::uint64_t increment,
                          std::uint64_t& value) noexcept {
  value = SaturatingAdd(value, increment);
}

class Sha256DigestBuilder {
 public:
  void UpdateByte(std::uint8_t value) noexcept {
    buffer_[buffer_size_] = value;
    ++buffer_size_;
    ++total_bytes_;
    if (buffer_size_ == buffer_.size()) {
      Transform(buffer_);
      buffer_size_ = 0U;
    }
  }

  void UpdateBytes(std::span<const std::uint8_t> values) noexcept {
    for (const std::uint8_t value : values) {
      UpdateByte(value);
    }
  }

  void UpdateString(std::string_view value) noexcept {
    for (const char character : value) {
      UpdateByte(static_cast<std::uint8_t>(
          static_cast<unsigned char>(character)));
    }
  }

  void UpdateUint64(std::uint64_t value) noexcept {
    for (std::uint32_t byte = 0U; byte < 8U; ++byte) {
      UpdateByte(static_cast<std::uint8_t>(value & 0xffU));
      value >>= 8U;
    }
  }

  [[nodiscard]] PolicyDigest Finalize() noexcept {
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
    PolicyDigest digest{};
    for (std::size_t word = 0U; word < state_.size(); ++word) {
      for (std::size_t byte = 0U; byte < 4U; ++byte) {
        const std::size_t output = word * 4U + byte;
        const std::uint32_t shift =
            static_cast<std::uint32_t>(3U - byte) * 8U;
        digest[output] =
            static_cast<std::uint8_t>((state_[word] >> shift) & 0xffU);
      }
    }
    return digest;
  }

 private:
  static constexpr std::array<std::uint32_t, 64U> kRoundConstants{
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

  [[nodiscard]] static std::uint32_t RotateRight(
      std::uint32_t value, std::uint32_t shift) noexcept {
    return (value >> shift) | (value << (32U - shift));
  }

  void Transform(
      const std::array<std::uint8_t, 64U>& block) noexcept {
    std::array<std::uint32_t, 64U> schedule{};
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
          schedule[index - 16U] + small0 +
          schedule[index - 7U] + small1;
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
          RotateRight(e, 6U) ^ RotateRight(e, 11U) ^
          RotateRight(e, 25U);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 =
          h + big1 + choose + kRoundConstants[index] +
          schedule[index];
      const std::uint32_t big0 =
          RotateRight(a, 2U) ^ RotateRight(a, 13U) ^
          RotateRight(a, 22U);
      const std::uint32_t majority =
          (a & b) ^ (a & c) ^ (b & c);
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

  std::array<std::uint32_t, 8U> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64U> buffer_{};
  std::size_t buffer_size_{};
  std::uint64_t total_bytes_{};
};

void HashDomain(
    Sha256DigestBuilder& digest, std::string_view domain) noexcept {
  digest.UpdateUint64(
      static_cast<std::uint64_t>(domain.size()));
  digest.UpdateString(domain);
}

[[nodiscard]] PolicyDigest MakeSelectionDigest(
    std::span<const std::uint64_t> sorted_logical_ids) noexcept {
  Sha256DigestBuilder digest;
  HashDomain(digest, kApproximationSelectionDigestDomain);
  digest.UpdateUint64(
      static_cast<std::uint64_t>(sorted_logical_ids.size()));
  for (const std::uint64_t logical_id : sorted_logical_ids) {
    digest.UpdateUint64(logical_id);
  }
  return digest.Finalize();
}

[[nodiscard]] PolicyDigest MakeSelectionBindingDigest(
    const ApproximationSelectionWitness& witness) noexcept {
  Sha256DigestBuilder digest;
  HashDomain(digest, kApproximationSelectionBindingDigestDomain);
  digest.UpdateUint64(witness.receipt_id);
  digest.UpdateUint64(witness.gate_index);
  digest.UpdateUint64(witness.operation_index);
  digest.UpdateUint64(witness.pre_semantic_generation);
  digest.UpdateBytes(witness.policy_digest);
  digest.UpdateUint64(
      witness.approximately_deleted_logical_block_count);
  digest.UpdateBytes(witness.selection_digest);
  return digest.Finalize();
}

[[nodiscard]] bool SelectionWitnessMatchesReceipt(
    const ApproximationSelectionWitness& witness,
    const ApproximationReceipt& receipt) noexcept {
  return witness.schema_version ==
             kApproximationSelectionWitnessSchemaVersion &&
         witness.receipt_id == receipt.receipt_id &&
         witness.gate_index == receipt.gate_index &&
         witness.operation_index == receipt.operation_index &&
         witness.pre_semantic_generation ==
             receipt.pre_semantic_generation &&
         witness.policy_digest == receipt.policy_digest &&
         witness.approximately_deleted_logical_block_count != 0U &&
         witness.receipt_selection_binding_digest ==
             MakeSelectionBindingDigest(witness);
}

[[nodiscard]] unsigned int GridFor(std::uint64_t work_items) {
  if (work_items == 0U) {
    return 0U;
  }
  const std::uint64_t blocks =
      (work_items + kThreadsPerBlock - 1U) / kThreadsPerBlock;
  return static_cast<unsigned int>(
      std::min<std::uint64_t>(blocks, kMaximumGridBlocks));
}

[[nodiscard]] unsigned int BlockGridFor(std::uint64_t blocks) {
  if (blocks == 0U) {
    return 0U;
  }
  return static_cast<unsigned int>(
      std::min<std::uint64_t>(blocks, kMaximumGridBlocks));
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::uint64_t count) { Allocate(count); }
  ~DeviceBuffer() { Release(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0U)),
        stream_ordered_(
            std::exchange(other.stream_ordered_, false)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0U);
      stream_ordered_ =
          std::exchange(other.stream_ordered_, false);
    }
    return *this;
  }

  void Allocate(std::uint64_t count) {
    DeviceBuffer replacement;
    if (count != 0U) {
      const std::size_t converted = CheckedElementCount(count, sizeof(T));
      const std::size_t bytes = converted * sizeof(T);
      MaybeFailDeviceAllocationForTesting();
      cudaError_t allocation = cudaMallocAsync(
          reinterpret_cast<void**>(&replacement.data_), bytes,
          nullptr);
      if (allocation == cudaSuccess) {
        replacement.stream_ordered_ = true;
      } else if (allocation == cudaErrorNotSupported) {
        static_cast<void>(cudaGetLastError());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&replacement.data_), bytes));
      } else {
        SPARSEQ_BUDGET_CUDA_CHECK(allocation);
      }
      replacement.size_ = converted;
    }
    *this = std::move(replacement);
  }

  void Ensure(std::uint64_t count) {
    if (count > static_cast<std::uint64_t>(size_)) {
      Allocate(count);
    }
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::uint64_t bytes() const noexcept {
    return static_cast<std::uint64_t>(size_) * sizeof(T);
  }

 private:
  void Release() noexcept {
    if (data_ != nullptr) {
      if (stream_ordered_) {
        static_cast<void>(cudaFreeAsync(data_, nullptr));
      } else {
        static_cast<void>(cudaFree(data_));
      }
      data_ = nullptr;
      size_ = 0U;
      stream_ordered_ = false;
    }
  }

  T* data_{nullptr};
  std::size_t size_{0U};
  bool stream_ordered_{false};
};

class PublicationEvent {
 public:
  PublicationEvent() {
    SPARSEQ_BUDGET_CUDA_CHECK(
        cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
  }
  ~PublicationEvent() {
    if (event_ != nullptr) {
      static_cast<void>(cudaEventDestroy(event_));
    }
  }

  PublicationEvent(const PublicationEvent&) = delete;
  PublicationEvent& operator=(const PublicationEvent&) = delete;

  void Synchronize() {
    SPARSEQ_BUDGET_CUDA_CHECK(cudaEventRecord(event_, nullptr));
    SPARSEQ_BUDGET_CUDA_CHECK(cudaEventSynchronize(event_));
  }

 private:
  cudaEvent_t event_{nullptr};
};

template <typename Scalar>
struct DeviceComplex {
  Scalar real;
  Scalar imag;
};

template <typename Scalar>
struct DeviceGate {
  std::uint32_t target_count{};
  std::uint32_t target0{};
  std::uint32_t target1{};
  DeviceComplex<Scalar> matrix[16]{};
};

enum class SignedUnitCode : std::uint8_t {
  kOne,
  kNegativeOne,
  kImaginary,
  kNegativeImaginary,
};

struct SignedMonomialDescriptor {
  std::uint32_t target_count{};
  std::uint32_t target0{};
  std::uint32_t target1{};
  std::uint32_t output_row[4]{};
  SignedUnitCode phase[4]{};
};

struct DeviceControl {
  std::uint32_t qubit{};
  std::uint32_t value{};
};

struct DeviceMassSummary {
  double total_norm2_nearest{};
  double total_norm2_lower{};
  double total_norm2_upper{};
  std::uint64_t exact_zero_blocks{};
  std::uint64_t nonfinite_blocks{};
  std::uint64_t invalid_mass_blocks{};
  std::uint64_t nonzero_amplitudes{};
};

struct DeviceSelectionSummary {
  double approximately_removed_norm2_upper{};
  double retained_norm2_nearest{};
  std::uint64_t exact_zero_deleted{};
  std::uint64_t approximately_deleted{};
  std::uint64_t kept{};
  std::uint64_t kept_nonzero_amplitudes{};
  std::uint64_t approximate_last_order_plus_one{};
  std::uint64_t structural_zero_decisions{};
  std::uint64_t structural_false_zero_events{};
};

template <typename Scalar>
__device__ DeviceComplex<Scalar> Add(DeviceComplex<Scalar> left,
                                     DeviceComplex<Scalar> right) {
  return {left.real + right.real, left.imag + right.imag};
}

template <typename Scalar>
__device__ bool IsExactlyNonzero(DeviceComplex<Scalar> value) {
  // IEEE signed zeros compare equal to zero. Subnormals and every nonfinite
  // value compare unequal and therefore remain active, fail-closed.
  return value.real != Scalar{0} || value.imag != Scalar{0};
}

template <typename Scalar>
__device__ DeviceComplex<Scalar> Multiply(DeviceComplex<Scalar> left,
                                          DeviceComplex<Scalar> right) {
  return {left.real * right.real - left.imag * right.imag,
          left.real * right.imag + left.imag * right.real};
}

template <typename Scalar>
__host__ __device__ DeviceComplex<Scalar> ApplySignedUnit(
    DeviceComplex<Scalar> value, SignedUnitCode phase) {
  switch (phase) {
    case SignedUnitCode::kOne:
      return value;
    case SignedUnitCode::kNegativeOne:
      return {-value.real, -value.imag};
    case SignedUnitCode::kImaginary:
      return {-value.imag, value.real};
    case SignedUnitCode::kNegativeImaginary:
      return {value.imag, -value.real};
  }
  return value;
}

__device__ bool ControlsSatisfied(std::uint64_t basis_index,
                                  const DeviceControl* controls,
                                  std::uint32_t control_count) {
  for (std::uint32_t index = 0U; index < control_count; ++index) {
    const std::uint32_t actual = static_cast<std::uint32_t>(
        (basis_index >> controls[index].qubit) & 1U);
    if (actual != controls[index].value) {
      return false;
    }
  }
  return true;
}

__host__ __device__ std::uint64_t ApplySignedMonomialIndex(
    std::uint64_t input, const SignedMonomialDescriptor& monomial,
    bool controls_satisfied, SignedUnitCode& phase) {
  phase = SignedUnitCode::kOne;
  if (!controls_satisfied) {
    return input;
  }
  const std::uint64_t target0_mask =
      std::uint64_t{1} << monomial.target0;
  const std::uint64_t target1_mask =
      monomial.target_count == 2U
          ? std::uint64_t{1} << monomial.target1
          : 0U;
  const std::uint32_t column =
      ((input & target0_mask) != 0U ? 1U : 0U) |
      ((input & target1_mask) != 0U ? 2U : 0U);
  const std::uint32_t row = monomial.output_row[column];
  std::uint64_t output = input & ~(target0_mask | target1_mask);
  if ((row & 1U) != 0U) {
    output |= target0_mask;
  }
  if ((row & 2U) != 0U) {
    output |= target1_mask;
  }
  phase = monomial.phase[column];
  return output;
}

__global__ void GenerateCandidateIdsKernel(
    const std::uint64_t* logical_ids, std::uint64_t active_blocks,
    std::uint32_t block_bits, std::uint32_t target_count,
    std::uint32_t target0, std::uint32_t target1,
    std::uint32_t combinations, std::uint64_t* candidate_ids) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks; slot += stride) {
    std::uint32_t external_count = 0U;
    std::uint32_t external_bits[2]{};
    if (target0 >= block_bits) {
      external_bits[external_count++] = target0 - block_bits;
    }
    if (target_count == 2U && target1 >= block_bits) {
      external_bits[external_count++] = target1 - block_bits;
    }
    std::uint64_t target_mask = 0U;
    for (std::uint32_t index = 0U; index < external_count; ++index) {
      target_mask |= std::uint64_t{1} << external_bits[index];
    }
    const std::uint64_t base = logical_ids[slot] & ~target_mask;
    for (std::uint32_t combination = 0U; combination < combinations;
         ++combination) {
      std::uint64_t candidate = base;
      for (std::uint32_t bit = 0U; bit < external_count; ++bit) {
        if ((combination & (1U << bit)) != 0U) {
          candidate |= std::uint64_t{1} << external_bits[bit];
        }
      }
      candidate_ids[
          slot * static_cast<std::uint64_t>(combinations) +
          combination] = candidate;
    }
  }
}

__global__ void FinalizeScanCountKernel(
    const std::uint64_t* flags, const std::uint64_t* offsets,
    std::uint64_t count, std::uint64_t* result) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    *result = count == 0U ? 0U : offsets[count - 1U] + flags[count - 1U];
  }
}

__global__ void MarkUniqueIdsKernel(
    const std::uint64_t* sorted_ids, std::uint64_t count,
    std::uint64_t* unique_flags) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = first; index < count; index += stride) {
    unique_flags[index] =
        index == 0U || sorted_ids[index] != sorted_ids[index - 1U]
            ? 1U
            : 0U;
  }
}

__global__ void ScatterUniqueIdsKernel(
    const std::uint64_t* sorted_ids, const std::uint64_t* unique_flags,
    const std::uint64_t* unique_offsets, std::uint64_t count,
    std::uint64_t* unique_ids) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = first; index < count; index += stride) {
    if (unique_flags[index] != 0U) {
      unique_ids[unique_offsets[index]] = sorted_ids[index];
    }
  }
}

__global__ void GenerateMonomialBlockDestinationsKernel(
    const std::uint64_t* input_logical_ids,
    std::uint64_t active_blocks, std::uint32_t block_bits,
    SignedMonomialDescriptor monomial, const DeviceControl* controls,
    std::uint32_t control_count, std::uint64_t* output_logical_ids,
    std::uint64_t* source_slots) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks;
       slot += stride) {
    const std::uint64_t representative =
        input_logical_ids[slot] << block_bits;
    SignedUnitCode phase = SignedUnitCode::kOne;
    const std::uint64_t output = ApplySignedMonomialIndex(
        representative, monomial,
        ControlsSatisfied(representative, controls, control_count),
        phase);
    output_logical_ids[slot] = output >> block_bits;
    source_slots[slot] = slot;
  }
}

template <typename Scalar>
__global__ void MapBlockDeterministicMonomialKernel(
    const DeviceComplex<Scalar>* input_payload,
    const std::uint64_t* input_logical_ids,
    const std::uint64_t* sorted_source_slots,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t block_bits, SignedMonomialDescriptor monomial,
    const DeviceControl* controls, std::uint32_t control_count,
    DeviceComplex<Scalar>* output_payload) {
  const std::uint64_t total = active_blocks * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t work = first; work < total; work += stride) {
    const std::uint64_t output_slot = work / block_size;
    const std::uint64_t input_local =
        work - output_slot * block_size;
    const std::uint64_t input_slot =
        sorted_source_slots == nullptr
            ? output_slot
            : sorted_source_slots[output_slot];
    const std::uint64_t input =
        (input_logical_ids[input_slot] << block_bits) |
        input_local;
    SignedUnitCode phase = SignedUnitCode::kOne;
    const std::uint64_t output = ApplySignedMonomialIndex(
        input, monomial,
        ControlsSatisfied(input, controls, control_count), phase);
    const std::uint64_t output_local =
        output & (block_size - 1U);
    output_payload[output_slot * block_size + output_local] =
        ApplySignedUnit(
            input_payload[input_slot * block_size + input_local],
            phase);
  }
}

template <typename Scalar>
__global__ void MapSingleSupportMonomialKernel(
    const DeviceComplex<Scalar>* input_payload,
    std::uint64_t input_index, std::uint64_t output_index,
    std::uint64_t block_size, SignedUnitCode phase,
    DeviceComplex<Scalar>* output_payload,
    std::uint64_t* output_logical_id) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    const std::uint64_t input_local =
        input_index & (block_size - 1U);
    const std::uint64_t output_local =
        output_index & (block_size - 1U);
    output_payload[output_local] =
        ApplySignedUnit(input_payload[input_local], phase);
    *output_logical_id =
        output_index /
        block_size;
  }
}

template <typename Scalar>
__device__ DeviceComplex<Scalar> ReadPackedAmplitude(
    const DeviceComplex<Scalar>* payload,
    const std::uint64_t* active_logical_ids,
    std::uint64_t active_blocks,
    std::uint64_t block_size, std::uint32_t block_bits,
    std::uint64_t global_index) {
  const std::uint64_t logical = global_index >> block_bits;
  std::uint64_t lower = 0U;
  std::uint64_t upper = active_blocks;
  while (lower < upper) {
    const std::uint64_t middle = lower + ((upper - lower) >> 1U);
    if (active_logical_ids[middle] < logical) {
      lower = middle + 1U;
    } else {
      upper = middle;
    }
  }
  if (lower == active_blocks ||
      active_logical_ids[lower] != logical) {
    return {Scalar{0}, Scalar{0}};
  }
  const std::uint64_t local = global_index & (block_size - 1U);
  return payload[lower * block_size + local];
}

template <typename Scalar>
__global__ void ApplyGateToCandidatesKernel(
    const DeviceComplex<Scalar>* input_payload,
    const std::uint64_t* input_logical_ids,
    std::uint64_t input_active_blocks,
    const std::uint64_t* candidate_ids, std::uint64_t candidate_blocks,
    std::uint64_t block_size, std::uint32_t block_bits,
    DeviceGate<Scalar> gate, const DeviceControl* controls,
    std::uint32_t control_count, DeviceComplex<Scalar>* output_payload) {
  const std::uint64_t total =
      candidate_blocks * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target0_mask =
      std::uint64_t{1} << gate.target0;
  const std::uint64_t target1_mask =
      gate.target_count == 2U ? std::uint64_t{1} << gate.target1 : 0U;
  const std::uint64_t target_mask = target0_mask | target1_mask;
  const std::uint32_t dimension = 1U << gate.target_count;
  const bool targets_internal =
      gate.target0 < block_bits &&
      (gate.target_count == 1U || gate.target1 < block_bits);
  for (std::uint64_t work = first; work < total; work += stride) {
    const std::uint64_t candidate_slot = work / block_size;
    const std::uint64_t local = work - candidate_slot * block_size;
    const std::uint64_t global =
        (candidate_ids[candidate_slot] << block_bits) | local;
    if (!ControlsSatisfied(global, controls, control_count)) {
      output_payload[work] =
          targets_internal
              ? input_payload[candidate_slot * block_size + local]
              : ReadPackedAmplitude(
                    input_payload, input_logical_ids,
                    input_active_blocks, block_size, block_bits,
                    global);
      continue;
    }

    const std::uint32_t row =
        ((global & target0_mask) != 0U ? 1U : 0U) |
        ((global & target1_mask) != 0U ? 2U : 0U);
    const std::uint64_t base = global & ~target_mask;
    DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
    for (std::uint32_t column = 0U; column < dimension; ++column) {
      const std::uint64_t input_index =
          base |
          ((column & 1U) != 0U ? target0_mask : 0U) |
          ((column & 2U) != 0U ? target1_mask : 0U);
      const DeviceComplex<Scalar> input =
          targets_internal
              ? input_payload[
                    candidate_slot * block_size +
                    (input_index & (block_size - 1U))]
              : ReadPackedAmplitude(
                    input_payload, input_logical_ids,
                    input_active_blocks, block_size, block_bits,
                    input_index);
      sum = Add(sum, Multiply(gate.matrix[row * dimension + column], input));
    }
    output_payload[work] = sum;
  }
}

template <typename Scalar>
__global__ void MeasureBlockMassKernel(
    const DeviceComplex<Scalar>* payload, std::uint64_t block_size,
    std::uint64_t active_blocks, double* block_norm2_nearest,
    double* block_norm2_lower, double* block_norm2_upper,
    unsigned char* block_nonzero, unsigned char* block_finite,
    std::uint64_t* block_nonzero_amplitudes) {
  __shared__ double nearest[kThreadsPerBlock];
  __shared__ double lower[kThreadsPerBlock];
  __shared__ double upper[kThreadsPerBlock];
  __shared__ unsigned int nonzero[kThreadsPerBlock];
  __shared__ unsigned int finite[kThreadsPerBlock];
  __shared__ std::uint64_t nonzero_amplitudes[kThreadsPerBlock];

  for (std::uint64_t slot = blockIdx.x; slot < active_blocks;
       slot += gridDim.x) {
    double local_nearest = 0.0;
    double local_lower = 0.0;
    double local_upper = 0.0;
    unsigned int local_nonzero = 0U;
    unsigned int local_finite = 1U;
    std::uint64_t local_nonzero_amplitudes = 0U;
    for (std::uint64_t offset = threadIdx.x; offset < block_size;
         offset += blockDim.x) {
      const DeviceComplex<Scalar> value =
          payload[slot * block_size + offset];
      const double real = static_cast<double>(value.real);
      const double imaginary = static_cast<double>(value.imag);
      const bool amplitude_nonzero = real != 0.0 || imaginary != 0.0;
      if (amplitude_nonzero) {
        ++local_nonzero_amplitudes;
        local_nonzero = 1U;
      }
      if (!isfinite(real) || !isfinite(imaginary)) {
        local_finite = 0U;
        local_nonzero = 1U;
        continue;
      }
      const double nearest_contribution =
          real * real + imaginary * imaginary;
      const double lower_contribution = __dadd_rd(
          __dmul_rd(real, real), __dmul_rd(imaginary, imaginary));
      const double upper_contribution = __dadd_ru(
          __dmul_ru(real, real), __dmul_ru(imaginary, imaginary));
      local_nearest += nearest_contribution;
      local_lower = __dadd_rd(local_lower, lower_contribution);
      local_upper = __dadd_ru(local_upper, upper_contribution);
    }

    nearest[threadIdx.x] = local_nearest;
    lower[threadIdx.x] = local_lower;
    upper[threadIdx.x] = local_upper;
    nonzero[threadIdx.x] = local_nonzero;
    finite[threadIdx.x] = local_finite;
    nonzero_amplitudes[threadIdx.x] = local_nonzero_amplitudes;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
         offset >>= 1U) {
      if (threadIdx.x < offset) {
        nearest[threadIdx.x] +=
            nearest[threadIdx.x + offset];
        lower[threadIdx.x] = __dadd_rd(
            lower[threadIdx.x], lower[threadIdx.x + offset]);
        upper[threadIdx.x] = __dadd_ru(
            upper[threadIdx.x], upper[threadIdx.x + offset]);
        nonzero[threadIdx.x] |= nonzero[threadIdx.x + offset];
        finite[threadIdx.x] &= finite[threadIdx.x + offset];
        nonzero_amplitudes[threadIdx.x] +=
            nonzero_amplitudes[threadIdx.x + offset];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0U) {
      block_norm2_nearest[slot] = nearest[0];
      block_norm2_lower[slot] = lower[0];
      block_norm2_upper[slot] = upper[0];
      block_nonzero[slot] =
          static_cast<unsigned char>(nonzero[0] != 0U ? 1U : 0U);
      block_finite[slot] =
          static_cast<unsigned char>(finite[0] != 0U ? 1U : 0U);
      block_nonzero_amplitudes[slot] = nonzero_amplitudes[0];
    }
    __syncthreads();
  }
}

// Exact support classification for gates at which retained-mass projection is
// provably unavailable. This deliberately performs no floating-point square,
// directed rounding, mass summary, or sort.
template <typename Scalar>
__global__ void ClassifyBlockSupportKernel(
    const DeviceComplex<Scalar>* payload, std::uint64_t block_size,
    std::uint64_t active_blocks, unsigned char* block_nonzero,
    std::uint64_t* block_nonzero_amplitudes) {
  __shared__ unsigned int active[kThreadsPerBlock];
  __shared__ std::uint64_t nonzero_amplitudes[kThreadsPerBlock];
  for (std::uint64_t slot = blockIdx.x; slot < active_blocks;
       slot += gridDim.x) {
    unsigned int local_active = 0U;
    std::uint64_t local_nonzero_amplitudes = 0U;
    for (std::uint64_t offset = threadIdx.x; offset < block_size;
         offset += blockDim.x) {
      if (IsExactlyNonzero(payload[slot * block_size + offset])) {
        local_active = 1U;
        ++local_nonzero_amplitudes;
      }
    }
    active[threadIdx.x] = local_active;
    nonzero_amplitudes[threadIdx.x] = local_nonzero_amplitudes;
    __syncthreads();
    for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
         offset >>= 1U) {
      if (threadIdx.x < offset) {
        active[threadIdx.x] |= active[threadIdx.x + offset];
        nonzero_amplitudes[threadIdx.x] +=
            nonzero_amplitudes[threadIdx.x + offset];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0U) {
      block_nonzero[slot] =
          static_cast<unsigned char>(active[0] != 0U ? 1U : 0U);
      block_nonzero_amplitudes[slot] = nonzero_amplitudes[0];
    }
    // Prevent the next candidate from overwriting shared reduction state
    // before every thread has observed this publication.
    __syncthreads();
  }
}

// Every proposed structural-zero deletion receives an independent second pass
// over the generation-bound candidate payload. The primary classifier reduces
// through a shared tree; this witness uses a shared atomic flag. A witnessed
// nonzero vetoes publication of the destructive decision.
template <typename Scalar>
__global__ void AuditStructuralZeroDecisionsKernel(
    const DeviceComplex<Scalar>* payload, std::uint64_t block_size,
    std::uint64_t active_blocks, unsigned char* block_nonzero,
    unsigned long long* audit_counters, bool inject_misclassification) {
  __shared__ unsigned int witness_active;
  __shared__ unsigned int publish_active;
  for (std::uint64_t slot = blockIdx.x; slot < active_blocks;
       slot += gridDim.x) {
    if (threadIdx.x == 0U) {
      unsigned int proposed_active =
          block_nonzero[slot] == 0U ? 0U : 1U;
      if (inject_misclassification && proposed_active != 0U &&
          atomicCAS(&audit_counters[kStructuralFaultClaimed], 0ULL,
                    1ULL) == 0ULL) {
        proposed_active = 0U;
      }
      publish_active = proposed_active;
    }
    __syncthreads();

    if (publish_active == 0U) {
      if (threadIdx.x == 0U) {
        witness_active = 0U;
      }
      __syncthreads();
      bool local_witness = false;
      for (std::uint64_t offset = threadIdx.x; offset < block_size;
           offset += blockDim.x) {
        local_witness =
            local_witness ||
            IsExactlyNonzero(payload[slot * block_size + offset]);
      }
      if (local_witness) {
        atomicExch(&witness_active, 1U);
      }
      __syncthreads();
      if (threadIdx.x == 0U) {
        atomicAdd(&audit_counters[kStructuralZeroDecisionCount], 1ULL);
        if (witness_active != 0U) {
          atomicAdd(&audit_counters[kStructuralFalseZeroCount], 1ULL);
          publish_active = 1U;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0U) {
      block_nonzero[slot] = static_cast<unsigned char>(
          publish_active == 0U ? 0U : 1U);
    }
    __syncthreads();
  }
}

__global__ void SummarizeMassKernel(
    const double* block_norm2_nearest,
    const double* block_norm2_lower,
    const double* block_norm2_upper,
    const unsigned char* block_nonzero,
    const unsigned char* block_finite,
    const std::uint64_t* block_nonzero_amplitudes,
    std::uint64_t active_blocks, DeviceMassSummary* summary) {
  __shared__ double nearest[kThreadsPerBlock];
  __shared__ double lower[kThreadsPerBlock];
  __shared__ double upper[kThreadsPerBlock];
  __shared__ std::uint64_t exact_zero[kThreadsPerBlock];
  __shared__ std::uint64_t nonfinite[kThreadsPerBlock];
  __shared__ std::uint64_t invalid[kThreadsPerBlock];
  __shared__ std::uint64_t nonzero_amplitudes[kThreadsPerBlock];

  double local_nearest = 0.0;
  double local_lower = 0.0;
  double local_upper = 0.0;
  std::uint64_t local_exact_zero = 0U;
  std::uint64_t local_nonfinite = 0U;
  std::uint64_t local_invalid = 0U;
  std::uint64_t local_nonzero_amplitudes = 0U;
  for (std::uint64_t slot = threadIdx.x; slot < active_blocks;
       slot += blockDim.x) {
    local_nonzero_amplitudes += block_nonzero_amplitudes[slot];
    if (block_nonzero[slot] == 0U) {
      ++local_exact_zero;
      continue;
    }
    if (block_finite[slot] == 0U) {
      ++local_nonfinite;
      continue;
    }
    const double nearest_mass = block_norm2_nearest[slot];
    const double lower_mass = block_norm2_lower[slot];
    const double upper_mass = block_norm2_upper[slot];
    if (!isfinite(nearest_mass) || !isfinite(lower_mass) ||
        !isfinite(upper_mass) || !(upper_mass > 0.0) ||
        lower_mass < 0.0 || lower_mass > upper_mass) {
      ++local_invalid;
      continue;
    }
    local_nearest += nearest_mass;
    local_lower = __dadd_rd(local_lower, lower_mass);
    local_upper = __dadd_ru(local_upper, upper_mass);
  }
  nearest[threadIdx.x] = local_nearest;
  lower[threadIdx.x] = local_lower;
  upper[threadIdx.x] = local_upper;
  exact_zero[threadIdx.x] = local_exact_zero;
  nonfinite[threadIdx.x] = local_nonfinite;
  invalid[threadIdx.x] = local_invalid;
  nonzero_amplitudes[threadIdx.x] =
      local_nonzero_amplitudes;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
       offset >>= 1U) {
    if (threadIdx.x < offset) {
      nearest[threadIdx.x] += nearest[threadIdx.x + offset];
      lower[threadIdx.x] = __dadd_rd(
          lower[threadIdx.x], lower[threadIdx.x + offset]);
      upper[threadIdx.x] = __dadd_ru(
          upper[threadIdx.x], upper[threadIdx.x + offset]);
      exact_zero[threadIdx.x] += exact_zero[threadIdx.x + offset];
      nonfinite[threadIdx.x] += nonfinite[threadIdx.x + offset];
      invalid[threadIdx.x] += invalid[threadIdx.x + offset];
      nonzero_amplitudes[threadIdx.x] +=
          nonzero_amplitudes[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    DeviceMassSummary result{};
    result.exact_zero_blocks = exact_zero[0];
    result.nonfinite_blocks = nonfinite[0];
    result.invalid_mass_blocks = invalid[0];
    result.nonzero_amplitudes = nonzero_amplitudes[0];
    if (!isfinite(nearest[0]) || !isfinite(lower[0]) ||
        !isfinite(upper[0]) || nearest[0] < 0.0 ||
        lower[0] < 0.0 || lower[0] > upper[0]) {
      ++result.invalid_mass_blocks;
    } else {
      result.total_norm2_nearest = nearest[0];
      result.total_norm2_lower = lower[0];
      result.total_norm2_upper = upper[0];
    }
    *summary = result;
  }
}

__global__ void InitializeSortPairsKernel(
    const double* block_norm2_upper,
    const unsigned char* block_nonzero,
    const unsigned char* block_finite, std::uint64_t active_blocks,
    double* keys, std::uint64_t* indices) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks; slot += stride) {
    indices[slot] = slot;
    if (block_nonzero[slot] == 0U) {
      keys[slot] = 0.0;
    } else if (block_finite[slot] == 0U ||
               !isfinite(block_norm2_upper[slot]) ||
               !(block_norm2_upper[slot] > 0.0)) {
      keys[slot] = CUDART_INF;
    } else {
      keys[slot] = block_norm2_upper[slot];
    }
  }
}

__global__ void SelectExactZerosKernel(
    const unsigned char* block_nonzero,
    std::uint64_t active_blocks,
    std::uint64_t* keep_flags, DeviceSelectionSummary* summary) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  std::uint64_t local_zero = 0U;
  std::uint64_t local_kept = 0U;
  for (std::uint64_t slot = first; slot < active_blocks;
       slot += stride) {
    if (block_nonzero[slot] == 0U) {
      keep_flags[slot] = 0U;
      ++local_zero;
    } else {
      keep_flags[slot] = 1U;
      ++local_kept;
    }
  }
  if (local_zero != 0U) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            &summary->exact_zero_deleted),
        static_cast<unsigned long long>(local_zero));
  }
  if (local_kept != 0U) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(&summary->kept),
        static_cast<unsigned long long>(local_kept));
  }
}

__global__ void SelectApproximatePrefixKernel(
    const double* sorted_mass_upper,
    const double* sorted_prefix_upper,
    const std::uint64_t* sorted_indices,
    const unsigned char* block_nonzero, const unsigned char* block_finite,
    std::uint64_t active_blocks, double removal_cap,
    std::uint64_t* keep_flags, DeviceSelectionSummary* summary) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
      threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  std::uint64_t local_zero = 0U;
  std::uint64_t local_approximate = 0U;
  std::uint64_t local_kept = 0U;
  std::uint64_t local_last = 0U;
  for (std::uint64_t order = first; order < active_blocks;
       order += stride) {
    const std::uint64_t slot = sorted_indices[order];
    if (block_nonzero[slot] == 0U) {
      keep_flags[slot] = 0U;
      ++local_zero;
      continue;
    }
    const double mass = sorted_mass_upper[order];
    const double prefix = sorted_prefix_upper[order];
    const bool delete_approximately =
        block_finite[slot] != 0U && isfinite(mass) &&
        mass > 0.0 && isfinite(prefix) &&
        prefix > 0.0 && prefix <= removal_cap;
    if (delete_approximately) {
      keep_flags[slot] = 0U;
      ++local_approximate;
      local_last = max(local_last, order + 1U);
    } else {
      keep_flags[slot] = 1U;
      ++local_kept;
    }
  }
  if (local_zero != 0U) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            &summary->exact_zero_deleted),
        static_cast<unsigned long long>(local_zero));
  }
  if (local_approximate != 0U) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(
            &summary->approximately_deleted),
        static_cast<unsigned long long>(local_approximate));
  }
  if (local_kept != 0U) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(&summary->kept),
        static_cast<unsigned long long>(local_kept));
  }
  if (local_last != 0U) {
    atomicMax(
        reinterpret_cast<unsigned long long*>(
            &summary->approximate_last_order_plus_one),
        static_cast<unsigned long long>(local_last));
  }
}

struct DirectedUpperAdd {
  __host__ __device__ double operator()(double left,
                                        double right) const {
#if defined(__CUDA_ARCH__)
    return __dadd_ru(left, right);
#else
    const double sum = left + right;
    return std::isfinite(sum)
               ? std::nextafter(
                     sum, std::numeric_limits<double>::infinity())
               : sum;
#endif
  }
};

__global__ void FinalizeSelectionSummaryKernel(
    const double* block_norm2_nearest,
    const std::uint64_t* block_nonzero_amplitudes,
    const std::uint64_t* keep_flags, std::uint64_t active_blocks,
    const double* sorted_prefix_upper,
    const unsigned long long* structural_audit,
    DeviceSelectionSummary* summary) {
  __shared__ double retained[kThreadsPerBlock];
  __shared__ std::uint64_t nonzero_amplitudes[kThreadsPerBlock];
  double local_retained = 0.0;
  std::uint64_t local_nonzero_amplitudes = 0U;
  for (std::uint64_t slot = threadIdx.x; slot < active_blocks;
       slot += blockDim.x) {
    if (keep_flags[slot] != 0U) {
      local_retained += block_norm2_nearest[slot];
      local_nonzero_amplitudes +=
          block_nonzero_amplitudes[slot];
    }
  }
  retained[threadIdx.x] = local_retained;
  nonzero_amplitudes[threadIdx.x] =
      local_nonzero_amplitudes;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
       offset >>= 1U) {
    if (threadIdx.x < offset) {
      retained[threadIdx.x] += retained[threadIdx.x + offset];
      nonzero_amplitudes[threadIdx.x] +=
          nonzero_amplitudes[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    summary->retained_norm2_nearest = retained[0];
    summary->kept_nonzero_amplitudes = nonzero_amplitudes[0];
    if (summary->approximate_last_order_plus_one != 0U &&
        sorted_prefix_upper != nullptr) {
      summary->approximately_removed_norm2_upper =
          sorted_prefix_upper[
              summary->approximate_last_order_plus_one - 1U];
    }
    summary->structural_zero_decisions =
        structural_audit[kStructuralZeroDecisionCount];
    summary->structural_false_zero_events =
        structural_audit[kStructuralFalseZeroCount];
  }
}

__global__ void FinalizeSupportSelectionSummaryKernel(
    const std::uint64_t* block_nonzero_amplitudes,
    const std::uint64_t* keep_flags, std::uint64_t active_blocks,
    const unsigned long long* structural_audit,
    DeviceSelectionSummary* summary) {
  __shared__ std::uint64_t nonzero_amplitudes[kThreadsPerBlock];
  std::uint64_t local_nonzero_amplitudes = 0U;
  for (std::uint64_t slot = threadIdx.x; slot < active_blocks;
       slot += blockDim.x) {
    if (keep_flags[slot] != 0U) {
      local_nonzero_amplitudes += block_nonzero_amplitudes[slot];
    }
  }
  nonzero_amplitudes[threadIdx.x] = local_nonzero_amplitudes;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
       offset >>= 1U) {
    if (threadIdx.x < offset) {
      nonzero_amplitudes[threadIdx.x] +=
          nonzero_amplitudes[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U) {
    summary->kept_nonzero_amplitudes = nonzero_amplitudes[0];
    summary->structural_zero_decisions =
        structural_audit[kStructuralZeroDecisionCount];
    summary->structural_false_zero_events =
        structural_audit[kStructuralFalseZeroCount];
  }
}

template <typename Scalar>
__global__ void GatherAndRenormalizeKernel(
    const DeviceComplex<Scalar>* candidate_payload,
    const std::uint64_t* candidate_ids, const std::uint64_t* keep_flags,
    const std::uint64_t* output_offsets, std::uint64_t candidate_blocks,
    std::uint64_t block_size, double scale,
    DeviceComplex<Scalar>* output_payload, std::uint64_t* output_ids) {
  const std::uint64_t total = candidate_blocks * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t work = first; work < total; work += stride) {
    const std::uint64_t source_slot = work / block_size;
    if (keep_flags[source_slot] == 0U) {
      continue;
    }
    const std::uint64_t local = work - source_slot * block_size;
    const std::uint64_t output_slot = output_offsets[source_slot];
    const DeviceComplex<Scalar> input = candidate_payload[work];
    output_payload[output_slot * block_size + local] = {
        static_cast<Scalar>(static_cast<double>(input.real) * scale),
        static_cast<Scalar>(static_cast<double>(input.imag) * scale)};
    if (local == 0U) {
      output_ids[output_slot] = candidate_ids[source_slot];
    }
  }
}

template <typename Scalar>
[[nodiscard]] DeviceComplex<Scalar> ConvertComplex(
    std::complex<double> value) {
  return {static_cast<Scalar>(value.real()),
          static_cast<Scalar>(value.imag())};
}

template <typename Scalar>
[[nodiscard]] std::complex<double> ConvertComplex(
    DeviceComplex<Scalar> value) {
  return {static_cast<double>(value.real),
          static_cast<double>(value.imag)};
}

template <typename Scalar>
[[nodiscard]] DeviceGate<Scalar> ConvertGate(const Gate& gate) {
  DeviceGate<Scalar> converted{};
  converted.target_count =
      static_cast<std::uint32_t>(gate.targets.size());
  converted.target0 = gate.targets[0];
  converted.target1 =
      gate.targets.size() == 2U ? gate.targets[1] : 0U;
  for (std::size_t index = 0U; index < gate.matrix.size(); ++index) {
    converted.matrix[index] = ConvertComplex<Scalar>(gate.matrix[index]);
  }
  return converted;
}

[[nodiscard]] std::vector<DeviceControl> ConvertControls(
    const Gate& gate) {
  std::vector<DeviceControl> controls;
  controls.reserve(gate.controls.size());
  for (const Control& control : gate.controls) {
    controls.push_back(
        {control.qubit, control.value ? 1U : 0U});
  }
  return controls;
}

[[nodiscard]] std::optional<SignedUnitCode> ClassifySignedUnit(
    std::complex<double> value) noexcept {
  if (value == std::complex<double>{1.0, 0.0}) {
    return SignedUnitCode::kOne;
  }
  if (value == std::complex<double>{-1.0, 0.0}) {
    return SignedUnitCode::kNegativeOne;
  }
  if (value == std::complex<double>{0.0, 1.0}) {
    return SignedUnitCode::kImaginary;
  }
  if (value == std::complex<double>{0.0, -1.0}) {
    return SignedUnitCode::kNegativeImaginary;
  }
  return std::nullopt;
}

struct SignedMonomialAnalysis {
  SignedMonomialDescriptor descriptor{};
  bool block_deterministic{};
  bool block_ids_identity{};
};

[[nodiscard]] std::optional<SignedMonomialAnalysis>
AnalyzeSignedMonomial(const Gate& gate,
                      std::uint32_t block_bits) noexcept {
  if (gate.targets.empty() || gate.targets.size() > 2U) {
    return std::nullopt;
  }
  const std::uint32_t dimension =
      1U << static_cast<std::uint32_t>(gate.targets.size());
  if (gate.matrix.size() !=
      static_cast<std::size_t>(dimension * dimension)) {
    return std::nullopt;
  }

  SignedMonomialAnalysis analysis;
  analysis.descriptor.target_count =
      static_cast<std::uint32_t>(gate.targets.size());
  analysis.descriptor.target0 = gate.targets[0];
  analysis.descriptor.target1 =
      gate.targets.size() == 2U ? gate.targets[1] : 0U;
  std::array<bool, 4U> occupied_rows{};
  for (std::uint32_t column = 0U; column < dimension; ++column) {
    std::uint32_t nonzero_count = 0U;
    for (std::uint32_t row = 0U; row < dimension; ++row) {
      const std::complex<double> value =
          gate.matrix[static_cast<std::size_t>(
              row * dimension + column)];
      if (value == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      const std::optional<SignedUnitCode> phase =
          ClassifySignedUnit(value);
      if (!phase.has_value() || occupied_rows[row]) {
        return std::nullopt;
      }
      analysis.descriptor.output_row[column] = row;
      analysis.descriptor.phase[column] = *phase;
      occupied_rows[row] = true;
      ++nonzero_count;
    }
    if (nonzero_count != 1U) {
      return std::nullopt;
    }
  }

  std::array<int, 4U> output_signature_for_input{
      -1, -1, -1, -1};
  bool external_identity = true;
  bool output_independent_of_internal_targets = true;
  for (std::uint32_t column = 0U; column < dimension; ++column) {
    std::uint32_t input_signature = 0U;
    std::uint32_t output_signature = 0U;
    for (std::uint32_t target_index = 0U;
         target_index < analysis.descriptor.target_count;
         ++target_index) {
      if (gate.targets[target_index] < block_bits) {
        continue;
      }
      if ((column & (1U << target_index)) != 0U) {
        input_signature |= 1U << target_index;
      }
      if ((analysis.descriptor.output_row[column] &
           (1U << target_index)) != 0U) {
        output_signature |= 1U << target_index;
      }
    }
    external_identity =
        external_identity &&
        input_signature == output_signature;
    int& observed =
        output_signature_for_input[input_signature];
    if (observed == -1) {
      observed = static_cast<int>(output_signature);
    } else if (observed != static_cast<int>(output_signature)) {
      output_independent_of_internal_targets = false;
    }
  }

  const bool has_internal_control = std::any_of(
      gate.controls.begin(), gate.controls.end(),
      [block_bits](const Control& control) {
        return control.qubit < block_bits;
      });
  analysis.block_ids_identity = external_identity;
  analysis.block_deterministic =
      output_independent_of_internal_targets &&
      (!has_internal_control || external_identity);
  return analysis;
}

[[nodiscard]] bool HostControlsSatisfied(
    std::uint64_t basis_index,
    const std::vector<Control>& controls) noexcept {
  return std::all_of(
      controls.begin(), controls.end(),
      [basis_index](const Control& control) {
        return ((basis_index >> control.qubit) & 1U) ==
               static_cast<std::uint64_t>(control.value ? 1U : 0U);
      });
}

[[nodiscard]] std::pair<std::uint64_t, SignedUnitCode>
ApplySignedMonomialHost(
    std::uint64_t input, const Gate& gate,
    const SignedMonomialDescriptor& monomial) noexcept {
  SignedUnitCode phase = SignedUnitCode::kOne;
  const std::uint64_t output = ApplySignedMonomialIndex(
      input, monomial, HostControlsSatisfied(input, gate.controls),
      phase);
  return {output, phase};
}

[[nodiscard]] bool IsZeroDigest(const PolicyDigest& digest) noexcept {
  return std::all_of(
      digest.begin(), digest.end(),
      [](std::uint8_t byte) { return byte == 0U; });
}

void HashPolicyByte(std::uint64_t& hash, std::uint8_t byte) noexcept {
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  hash ^= byte;
  hash *= kFnvPrime;
}

void HashPolicyUint64(std::uint64_t& hash,
                      std::uint64_t value) noexcept {
  for (std::size_t index = 0U; index < 8U; ++index) {
    HashPolicyByte(
        hash, static_cast<std::uint8_t>(value & 0xffU));
    value >>= 8U;
  }
}

void HashPolicyString(std::uint64_t& hash,
                      std::string_view value) noexcept {
  HashPolicyUint64(hash, value.size());
  for (const char character : value) {
    HashPolicyByte(
        hash, static_cast<std::uint8_t>(
                  static_cast<unsigned char>(character)));
  }
}

[[nodiscard]] PolicyDigest ComputeCudaBudgetedPolicyDigest(
    const CudaBudgetedBlockSparseConfig& config) {
  constexpr std::string_view kDomain =
      "sparseq-cuda-budgeted-block-retained-mass-v6-publication-v1";
  const AccuracyContract contract =
      MakeAccuracyContract(config.accuracy_contract);
  PolicyDigest digest{};
  for (std::size_t lane = 0U; lane < 4U; ++lane) {
    std::uint64_t hash =
        14695981039346656037ULL ^
        (0x9e3779b97f4a7c15ULL *
         static_cast<std::uint64_t>(lane + 1U));
    for (const char character : kDomain) {
      HashPolicyByte(
          hash, static_cast<std::uint8_t>(
                    static_cast<unsigned char>(character)));
    }
    HashPolicyUint64(
        hash, static_cast<std::uint64_t>(config.accuracy_contract));
    HashPolicyUint64(hash, kAccuracyReceiptSchemaVersion);
    HashPolicyString(hash, kAccuracyCompositionRule);
    HashPolicyUint64(
        hash, contract.target_fidelity_squared_numerator);
    HashPolicyUint64(
        hash, contract.target_fidelity_squared_denominator);
    HashPolicyUint64(
        hash, std::bit_cast<std::uint64_t>(
                  contract.trace_distance_budget));
    HashPolicyString(hash, kAccuracyRoundingPolicy);
    HashPolicyUint64(
        hash, static_cast<std::uint64_t>(config.backend.precision));
    HashPolicyUint64(hash, config.backend.block_bits);
    HashPolicyUint64(
        hash, static_cast<std::uint64_t>(
                  config.approximation_interval));
    const double retained_mass =
        config.minimum_retained_mass_fraction == 0.0
            ? 0.0
            : config.minimum_retained_mass_fraction;
    HashPolicyUint64(
        hash, std::bit_cast<std::uint64_t>(retained_mass));
    HashPolicyUint64(
        hash, config.enable_signed_monomial_fast_path ? 1U : 0U);
    HashPolicyUint64(
        hash, config.enable_support_only_fast_path ? 1U : 0U);
    HashPolicyUint64(
        hash, static_cast<std::uint64_t>(config.projection_mode));
    HashPolicyUint64(
        hash, static_cast<std::uint64_t>(config.publication_mode));
    HashPolicyUint64(
        hash, config.minimum_avoided_block_gate_uses);
    HashPolicyUint64(
        hash, config.projection_opportunities.size());
    for (const ProjectionOpportunityHint& opportunity :
         config.projection_opportunities) {
      HashPolicyUint64(hash, opportunity.gate_index);
      HashPolicyUint64(
          hash, opportunity.epoch_end_gate_exclusive);
      HashPolicyUint64(
          hash, opportunity.future_payload_gates_lower_bound);
      HashPolicyString(hash, opportunity.gate_semantic_digest);
    }
    for (std::size_t byte = 0U; byte < 8U; ++byte) {
      digest[lane * 8U + byte] =
          static_cast<std::uint8_t>(hash & 0xffU);
      hash >>= 8U;
    }
  }
  return digest;
}

void ValidateConfiguration(
    const CudaBudgetedBlockSparseConfig& config) {
  static_cast<void>(MakeAccuracyContract(config.accuracy_contract));
  if (config.backend.precision != Precision::kFp32 &&
      config.backend.precision != Precision::kFp64) {
    throw std::invalid_argument("unknown CUDA precision");
  }
  if (config.approximation_interval == 0U) {
    throw std::invalid_argument(
        "approximation interval must be greater than zero");
  }
  if (!std::isfinite(config.minimum_retained_mass_fraction) ||
      config.minimum_retained_mass_fraction < 0.0 ||
      config.minimum_retained_mass_fraction > 1.0) {
    throw std::invalid_argument(
        "minimum retained mass must be finite and in [0, 1]");
  }
  switch (config.projection_mode) {
    case CudaBudgetedProjectionMode::kLegacyFixedRetain:
    case CudaBudgetedProjectionMode::kFixedScoped:
      if (!config.projection_opportunities.empty() ||
          config.minimum_avoided_block_gate_uses != 0U) {
        throw std::invalid_argument(
            "fixed CUDA projection modes reject mass-epoch ROI fields");
      }
      break;
    case CudaBudgetedProjectionMode::kMassEpochScoped: {
      std::size_t previous_gate = 0U;
      bool first = true;
      for (const ProjectionOpportunityHint& opportunity :
           config.projection_opportunities) {
        if (opportunity.gate_semantic_digest.empty() ||
            opportunity.gate_index >=
                opportunity.epoch_end_gate_exclusive ||
            opportunity.future_payload_gates_lower_bound >
                opportunity.epoch_end_gate_exclusive -
                    opportunity.gate_index - 1U ||
            (!first && opportunity.gate_index <= previous_gate)) {
          throw std::invalid_argument(
              "mass-epoch CUDA projection plan is not canonical");
        }
        previous_gate = opportunity.gate_index;
        first = false;
      }
      break;
    }
  }
  switch (config.publication_mode) {
    case CudaBudgetedPublicationMode::kCommit:
    case CudaBudgetedPublicationMode::kShadowNoDelete:
      break;
    default:
      throw std::invalid_argument(
          "unknown CUDA approximation publication mode");
  }
  if (config.accuracy_contract != AccuracyContractId::kExact) {
    if (config.backend.precision != Precision::kFp64) {
      throw std::invalid_argument(
          "approximate CUDA contracts require fp64 because FP32 "
          "quantization is not represented in AccuracyLedger");
    }
    if (IsZeroDigest(config.policy_digest)) {
      throw std::invalid_argument(
          "approximate CUDA contract requires a nonzero policy digest");
    }
    if (config.policy_digest !=
        ComputeCudaBudgetedPolicyDigest(config)) {
      throw std::invalid_argument(
          "CUDA approximation policy digest does not bind its "
          "configuration");
    }
  }
}

[[nodiscard]] double RemovalMassCap(
    const AccuracyLedger& ledger, double total_norm2,
    double minimum_retained_mass_fraction) {
  const double remaining =
      ledger.contract().trace_distance_budget -
      ledger.cumulative_debit();
  if (!std::isfinite(remaining) || !(remaining > 0.0) ||
      !std::isfinite(total_norm2) || !(total_norm2 > 0.0)) {
    return 0.0;
  }
  const long double ledger_fraction =
      static_cast<long double>(remaining) *
      static_cast<long double>(remaining);
  const long double policy_fraction =
      1.0L -
      static_cast<long double>(minimum_retained_mass_fraction);
  const long double fraction =
      std::min(ledger_fraction, policy_fraction);
  if (!(fraction > 0.0L)) {
    return 0.0;
  }
  const long double exact_cap =
      static_cast<long double>(total_norm2) * fraction;
  double cap = static_cast<double>(exact_cap);
  if (static_cast<long double>(cap) >= exact_cap) {
    cap = std::nextafter(cap, 0.0);
  }
  return std::max(0.0, cap);
}

class PreparedLedgerGuard {
 public:
  explicit PreparedLedgerGuard(AccuracyLedger& ledger) noexcept
      : ledger_(ledger) {}
  ~PreparedLedgerGuard() {
    if (!released_) {
      ledger_.CancelPrepared();
    }
  }

  PreparedLedgerGuard(const PreparedLedgerGuard&) = delete;
  PreparedLedgerGuard& operator=(const PreparedLedgerGuard&) = delete;

  void Release() noexcept { released_ = true; }

 private:
  AccuracyLedger& ledger_;
  bool released_{false};
};

template <typename Scalar>
struct PackedHostState {
  std::vector<std::uint64_t> logical_ids;
  std::vector<DeviceComplex<Scalar>> payload;
  std::uint64_t nonzero_amplitudes{};
  std::optional<std::uint64_t> single_support_index;
};

template <typename Scalar>
[[nodiscard]] PackedHostState<Scalar> PackHostState(
    std::span<const std::complex<double>> state,
    std::uint64_t block_size) {
  PackedHostState<Scalar> packed;
  const std::uint64_t logical_blocks =
      static_cast<std::uint64_t>(state.size()) / block_size;
  for (std::uint64_t logical = 0U; logical < logical_blocks; ++logical) {
    const std::uint64_t begin = logical * block_size;
    bool nonzero = false;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      const DeviceComplex<Scalar> converted = ConvertComplex<Scalar>(
          state[static_cast<std::size_t>(begin + offset)]);
      if (converted.real != Scalar{0} ||
          converted.imag != Scalar{0}) {
        nonzero = true;
        ++packed.nonzero_amplitudes;
        if (packed.nonzero_amplitudes == 1U) {
          packed.single_support_index = begin + offset;
        } else {
          packed.single_support_index.reset();
        }
      }
    }
    if (!nonzero) {
      continue;
    }
    packed.logical_ids.push_back(logical);
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      packed.payload.push_back(ConvertComplex<Scalar>(
          state[static_cast<std::size_t>(begin + offset)]));
    }
  }
  return packed;
}

}  // namespace

const char* ToString(CudaBudgetedProjectionMode mode) noexcept {
  switch (mode) {
    case CudaBudgetedProjectionMode::kLegacyFixedRetain:
      return "legacy_fixed_retain";
    case CudaBudgetedProjectionMode::kFixedScoped:
      return "fixed_scoped";
    case CudaBudgetedProjectionMode::kMassEpochScoped:
      return "mass_epoch_scoped";
  }
  return "unknown";
}

const char* ToString(CudaBudgetedPublicationMode mode) noexcept {
  switch (mode) {
    case CudaBudgetedPublicationMode::kCommit:
      return "commit";
    case CudaBudgetedPublicationMode::kShadowNoDelete:
      return "shadow_no_delete";
  }
  return "unknown";
}

PolicyDigest MakeCudaBudgetedPolicyDigest(
    const CudaBudgetedBlockSparseConfig& config) {
  return ComputeCudaBudgetedPolicyDigest(config);
}

class CudaBudgetedBlockSparseBackend::Impl {
 public:
  explicit Impl(CudaBudgetedBlockSparseConfig config)
      : config_(std::move(config)),
        ledger_(MakeAccuracyContract(config_.accuracy_contract)),
        shadow_ledger_(
            config_.publication_mode ==
                    CudaBudgetedPublicationMode::kShadowNoDelete
                ? std::optional<AccuracyLedger>(
                      std::in_place,
                      MakeAccuracyContract(config_.accuracy_contract))
                : std::nullopt) {
    ValidateConfiguration(config_);
    static_assert(
        std::is_nothrow_move_assignable_v<AccuracyLedger>);
    static_assert(
        std::is_nothrow_move_assignable_v<BackendStats>);
    static_assert(
        std::is_nothrow_move_assignable_v<
            std::optional<AccuracyLedger>>);
    stats_ = MakeInitialStats();
  }

  [[nodiscard]] Precision precision() const noexcept {
    return config_.backend.precision;
  }

  [[nodiscard]] std::uint32_t num_qubits() const noexcept {
    return initialized_ ? num_qubits_ : 0U;
  }

  void Initialize(std::uint32_t num_qubits) {
    if (num_qubits > 62U) {
      throw std::invalid_argument(
          "num_qubits must be less than 63 for 64-bit state indices");
    }
    const std::uint32_t next_block_bits =
        std::min(config_.backend.block_bits, num_qubits);
    const std::uint64_t next_block_size =
        std::uint64_t{1} << next_block_bits;
    const std::uint64_t next_state_size =
        std::uint64_t{1} << num_qubits;
    const std::uint64_t next_logical_blocks =
        next_state_size / next_block_size;
    AccuracyLedger next_ledger(
        MakeAccuracyContract(config_.accuracy_contract));
    std::optional<AccuracyLedger> next_shadow_ledger;
    if (ShadowMode()) {
      next_shadow_ledger.emplace(
          MakeAccuracyContract(config_.accuracy_contract));
    }
    BackendStats next_stats = MakeInitialStats();

    DeviceBuffer<std::uint64_t> next_ids(1U);
    const std::uint64_t zero = 0U;
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
        next_ids.data(), &zero, sizeof(zero), cudaMemcpyHostToDevice));

    ResetScratch();
    if (config_.backend.precision == Precision::kFp32) {
      DeviceBuffer<DeviceComplex<float>> next_payload(next_block_size);
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
          next_payload.data(), 0,
          next_payload.size() * sizeof(DeviceComplex<float>)));
      const DeviceComplex<float> one{1.0F, 0.0F};
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          next_payload.data(), &one, sizeof(one), cudaMemcpyHostToDevice));
      state32_ = std::move(next_payload);
      state64_ = {};
    } else if (config_.backend.precision == Precision::kFp64) {
      DeviceBuffer<DeviceComplex<double>> next_payload(next_block_size);
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
          next_payload.data(), 0,
          next_payload.size() * sizeof(DeviceComplex<double>)));
      const DeviceComplex<double> one{1.0, 0.0};
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          next_payload.data(), &one, sizeof(one), cudaMemcpyHostToDevice));
      state64_ = std::move(next_payload);
      state32_ = {};
    } else {
      throw std::invalid_argument("unknown CUDA precision");
    }

    active_ids_ = std::move(next_ids);
    num_qubits_ = num_qubits;
    block_bits_ = next_block_bits;
    block_size_ = next_block_size;
    state_size_ = next_state_size;
    logical_blocks_ = next_logical_blocks;
    active_blocks_ = 1U;
    nonzero_amplitudes_ = 1U;
    single_support_index_ = 0U;
    initialized_ = true;
    ledger_ = std::move(next_ledger);
    shadow_ledger_ = std::move(next_shadow_ledger);
    stats_ = std::move(next_stats);
    counters_ = {};
    approximation_selection_witnesses_.clear();
    approximation_shadow_selection_witnesses_.clear();
    if (config_.enable_approximation_selection_witness) {
      approximation_selection_witnesses_.reserve(
          config_.backend.gate_trace_reserve);
      approximation_shadow_selection_witnesses_.reserve(
          config_.backend.gate_trace_reserve);
    }
    next_receipt_id_ = 1U;
    next_operation_index_ = 0U;
    projection_schedule_disabled_ = false;
    attempted_work_epoch_ = 0U;
    finalized_work_epoch_ = 0U;
    stats_.peak_allocated_bytes = CurrentAllocatedBytes();
  }

  void ImportState(std::span<const std::complex<double>> state) {
    RequireInitialized("ImportState");
    if (state.size() != CheckedElementCount(state_size_, sizeof(*state.data()))) {
      throw std::invalid_argument(
          "imported state length does not equal 2^num_qubits");
    }
    AccuracyLedger next_ledger(
        MakeAccuracyContract(config_.accuracy_contract));
    std::optional<AccuracyLedger> next_shadow_ledger;
    if (ShadowMode()) {
      next_shadow_ledger.emplace(
          MakeAccuracyContract(config_.accuracy_contract));
    }
    BackendStats next_stats = MakeInitialStats();
    if (config_.backend.precision == Precision::kFp32) {
      ImportTyped<float>(state);
    } else {
      ImportTyped<double>(state);
    }
    ledger_ = std::move(next_ledger);
    shadow_ledger_ = std::move(next_shadow_ledger);
    stats_ = std::move(next_stats);
    counters_ = {};
    approximation_selection_witnesses_.clear();
    approximation_shadow_selection_witnesses_.clear();
    next_receipt_id_ = 1U;
    next_operation_index_ = 0U;
    projection_schedule_disabled_ = false;
    attempted_work_epoch_ = 0U;
    finalized_work_epoch_ = 0U;
    stats_.peak_allocated_bytes = CurrentAllocatedBytes();
  }

  void ApplyGate(const Gate& gate) {
    RequireInitialized("ApplyGate");
    gate.Validate(num_qubits_);
    if (stats_.gates_applied ==
            std::numeric_limits<std::uint64_t>::max() ||
        attempted_work_epoch_ ==
            std::numeric_limits<std::uint64_t>::max() ||
        ledger_.semantic_generation() ==
            std::numeric_limits<std::uint64_t>::max() ||
        (shadow_ledger_.has_value() &&
         shadow_ledger_->semantic_generation() ==
             std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(
          "CUDA budgeted backend generation overflow");
    }
    PrepareGateTraceAppend(stats_);
    GateTrace trace;
    trace.gate_index =
        static_cast<std::size_t>(stats_.gates_applied);
    trace.gate_name = gate.name;
    trace.candidate_orbits =
        state_size_ >> gate.targets.size();
    trace.eligible_orbits =
        state_size_ >> (gate.targets.size() + gate.controls.size());
    trace.input_active_blocks = active_blocks_;
    trace.orbit_activity_traced = false;
    trace.support_proof = SupportProofKind::kPostGateExactReduction;
    trace.data_motion = DataMotionKind::kSparsePayloadKernel;
    trace.structural_zero_authority =
        StructuralZeroAuthority::kExactCandidatePayloadWitness;

    // Keep failed attempts visible to Finalize. An ApplyGate failure can
    // occur after cudaMallocAsync, a kernel launch, or another default-stream
    // operation has been enqueued but before gates_applied is published.
    // Rolling back logical state must not make that pending device work
    // invisible to the terminal completion fence.
    ++attempted_work_epoch_;
    const auto start = std::chrono::steady_clock::now();
    const CudaBudgetedPruningCounters counters_before = counters_;
    const std::uint64_t operation_index_before =
        next_operation_index_;
    const std::uint64_t receipt_id_before = next_receipt_id_;
    const std::size_t selection_witness_count_before =
        approximation_selection_witnesses_.size();
    const std::size_t shadow_selection_witness_count_before =
        approximation_shadow_selection_witnesses_.size();
    const bool projection_schedule_disabled_before =
        projection_schedule_disabled_;
    try {
      const ProjectionContext projection_context =
          ResolveProjectionContext(gate);
      if (config_.backend.precision == Precision::kFp32) {
        ApplyTyped<float>(gate, trace, projection_context);
      } else {
        ApplyTyped<double>(gate, trace, projection_context);
      }
    } catch (...) {
      counters_ = counters_before;
      next_operation_index_ = operation_index_before;
      next_receipt_id_ = receipt_id_before;
      approximation_selection_witnesses_.resize(
          selection_witness_count_before);
      approximation_shadow_selection_witnesses_.resize(
          shadow_selection_witness_count_before);
      projection_schedule_disabled_ =
          projection_schedule_disabled_before;
      throw;
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ns =
        std::chrono::duration<double, std::nano>(stop - start).count();
    trace.elapsed_ns = elapsed_ns;
    trace.active_blocks = active_blocks_;
    trace.allocated_bytes = CurrentAllocatedBytes();

    stats_.gate_traces.push_back(std::move(trace));
    ++stats_.gates_applied;
    stats_.total_elapsed_ns += elapsed_ns;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, CurrentAllocatedBytes());
  }

  void Finalize() {
    RequireInitialized("Finalize");
    if (finalized_work_epoch_ == attempted_work_epoch_) {
      return;
    }
    if (stats_.finalization_actions ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA budgeted finalization action counter overflow");
    }
    const auto start = std::chrono::steady_clock::now();
    publication_event_.Synchronize();
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ns =
        std::chrono::duration<double, std::nano>(stop - start).count();
    ++stats_.finalization_actions;
    stats_.finalization_elapsed_ns += elapsed_ns;
    stats_.total_elapsed_ns += elapsed_ns;
    finalized_work_epoch_ = attempted_work_epoch_;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, CurrentAllocatedBytes());
  }

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const {
    RequireInitialized("Amplitude");
    if (index >= state_size_) {
      throw std::out_of_range("amplitude index is outside the state");
    }
    std::vector<std::uint64_t> ids(
        CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
    if (!ids.empty()) {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          ids.data(), active_ids_.data(),
          ids.size() * sizeof(ids[0]), cudaMemcpyDeviceToHost));
    }
    const std::uint64_t logical = index >> block_bits_;
    const auto position =
        std::lower_bound(ids.begin(), ids.end(), logical);
    if (position == ids.end() || *position != logical) {
      return {0.0, 0.0};
    }
    const std::uint64_t slot =
        static_cast<std::uint64_t>(
            std::distance(ids.begin(), position));
    const std::uint64_t local = index & (block_size_ - 1U);
    if (config_.backend.precision == Precision::kFp32) {
      DeviceComplex<float> value{};
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          &value, state32_.data() + slot * block_size_ + local,
          sizeof(value), cudaMemcpyDeviceToHost));
      return ConvertComplex(value);
    }
    DeviceComplex<double> value{};
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
        &value, state64_.data() + slot * block_size_ + local,
        sizeof(value), cudaMemcpyDeviceToHost));
    return ConvertComplex(value);
  }

  [[nodiscard]] std::vector<std::complex<double>> ExportState() const {
    RequireInitialized("ExportState");
    if (state_size_ > config_.backend.max_export_amplitudes) {
      throw std::length_error(
          "state export exceeds BackendConfig::max_export_amplitudes");
    }
    if (config_.backend.precision == Precision::kFp32) {
      return ExportTyped<float>();
    }
    return ExportTyped<double>();
  }

  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const {
    RequireInitialized("Sample");
    if (count == 0U) {
      return {};
    }
    const std::vector<std::complex<double>> state = ExportState();
    std::vector<double> weights;
    weights.reserve(state.size());
    bool any_positive = false;
    for (const std::complex<double> value : state) {
      if (!std::isfinite(value.real()) ||
          !std::isfinite(value.imag())) {
        throw std::domain_error(
            "cannot sample a state containing NaN or infinity");
      }
      const double weight = std::norm(value);
      if (!std::isfinite(weight)) {
        throw std::domain_error(
            "cannot sample a state with overflowing probability");
      }
      weights.push_back(weight);
      any_positive = any_positive || weight > 0.0;
    }
    if (!any_positive) {
      throw std::domain_error(
          "cannot sample a state with invalid total norm");
    }
    std::mt19937_64 generator(seed);
    std::discrete_distribution<std::size_t> distribution(
        weights.begin(), weights.end());
    std::vector<std::uint64_t> samples;
    samples.reserve(count);
    for (std::size_t sample = 0U; sample < count; ++sample) {
      samples.push_back(
          static_cast<std::uint64_t>(distribution(generator)));
    }
    return samples;
  }

  [[nodiscard]] const BackendStats& stats() const noexcept {
    return stats_;
  }

  [[nodiscard]] const AccuracyLedger& ledger() const noexcept {
    return ledger_;
  }

  [[nodiscard]] const AccuracyLedger* shadow_ledger() const noexcept {
    return shadow_ledger_.has_value()
               ? std::addressof(*shadow_ledger_)
               : nullptr;
  }

  [[nodiscard]] const std::vector<ApproximationSelectionWitness>&
  approximation_selection_witnesses() const noexcept {
    return approximation_selection_witnesses_;
  }

  [[nodiscard]] const std::vector<ApproximationSelectionWitness>&
  approximation_shadow_selection_witnesses() const noexcept {
    return approximation_shadow_selection_witnesses_;
  }

  [[nodiscard]] bool approximation_selection_witness_enabled()
      const noexcept {
    return config_.enable_approximation_selection_witness;
  }

  [[nodiscard]] bool approximation_selection_witnesses_valid()
      const noexcept {
    if (!config_.enable_approximation_selection_witness) {
      return approximation_selection_witnesses_.empty() &&
             approximation_shadow_selection_witnesses_.empty();
    }
    const auto matches =
        [](const std::vector<ApproximationSelectionWitness>& witnesses,
           const std::vector<ApproximationReceipt>& receipts) noexcept {
          if (witnesses.size() != receipts.size()) {
            return false;
          }
          for (std::size_t index = 0U; index < receipts.size(); ++index) {
            if (!SelectionWitnessMatchesReceipt(
                    witnesses[index], receipts[index])) {
              return false;
            }
          }
          return true;
        };
    if (ShadowMode()) {
      return approximation_selection_witnesses_.empty() &&
             ledger_.receipts().empty() &&
             shadow_ledger_.has_value() &&
             matches(approximation_shadow_selection_witnesses_,
                     shadow_ledger_->receipts());
    }
    return approximation_shadow_selection_witnesses_.empty() &&
           !shadow_ledger_.has_value() &&
           matches(approximation_selection_witnesses_,
                   ledger_.receipts());
  }

  [[nodiscard]] const CudaBudgetedPruningCounters& counters()
      const noexcept {
    return counters_;
  }

  [[nodiscard]] std::uint64_t active_blocks() const noexcept {
    return initialized_ ? active_blocks_ : 0U;
  }

  [[nodiscard]] std::uint64_t logical_blocks() const noexcept {
    return initialized_ ? logical_blocks_ : 0U;
  }

  [[nodiscard]] std::uint64_t block_size() const noexcept {
    return initialized_ ? block_size_ : 0U;
  }

 private:
  template <typename T>
  [[nodiscard]] static DeviceBuffer<T> TakeBestSpare(
      DeviceBuffer<T>& first, DeviceBuffer<T>& second,
      std::uint64_t count) {
    if (count == 0U) {
      return {};
    }

    const bool first_fits =
        static_cast<std::uint64_t>(first.size()) >= count;
    const bool second_fits =
        static_cast<std::uint64_t>(second.size()) >= count;
    DeviceBuffer<T>* selected = nullptr;
    if (first_fits && second_fits) {
      selected = first.size() <= second.size() ? &first : &second;
    } else if (first_fits) {
      selected = &first;
    } else if (second_fits) {
      selected = &second;
    } else {
      selected = first.size() <= second.size() ? &first : &second;
    }

    DeviceBuffer<T> result = std::move(*selected);
    result.Ensure(count);
    return result;
  }

  template <typename T>
  static void RecycleBestSpare(
      DeviceBuffer<T> buffer, DeviceBuffer<T>& first,
      DeviceBuffer<T>& second) noexcept {
    if (buffer.size() == 0U) {
      return;
    }
    if (first.size() == 0U) {
      first = std::move(buffer);
      return;
    }
    if (second.size() == 0U) {
      second = std::move(buffer);
      return;
    }
    DeviceBuffer<T>* smaller =
        first.size() <= second.size() ? &first : &second;
    if (buffer.size() > smaller->size()) {
      *smaller = std::move(buffer);
    }
  }

  template <typename Scalar>
  [[nodiscard]] DeviceBuffer<DeviceComplex<Scalar>>
  TakePayloadSpare(std::uint64_t count) {
    if constexpr (std::is_same_v<Scalar, float>) {
      return TakeBestSpare(
          payload_spare32_a_, payload_spare32_b_, count);
    } else {
      return TakeBestSpare(
          payload_spare64_a_, payload_spare64_b_, count);
    }
  }

  template <typename Scalar>
  void RecyclePayloadSpare(
      DeviceBuffer<DeviceComplex<Scalar>> buffer) noexcept {
    if constexpr (std::is_same_v<Scalar, float>) {
      RecycleBestSpare(
          std::move(buffer), payload_spare32_a_,
          payload_spare32_b_);
    } else {
      RecycleBestSpare(
          std::move(buffer), payload_spare64_a_,
          payload_spare64_b_);
    }
  }

  [[nodiscard]] DeviceBuffer<std::uint64_t> TakeIdSpare(
      std::uint64_t count) {
    if (count == 0U) {
      return {};
    }
    DeviceBuffer<std::uint64_t> result =
        std::move(id_spare_);
    result.Ensure(count);
    return result;
  }

  void RecycleIdSpare(
      DeviceBuffer<std::uint64_t> buffer) noexcept {
    if (buffer.size() > id_spare_.size()) {
      id_spare_ = std::move(buffer);
    }
  }

  [[nodiscard]] bool ShadowMode() const noexcept {
    return config_.publication_mode ==
           CudaBudgetedPublicationMode::kShadowNoDelete;
  }

  [[nodiscard]] AccuracyLedger& DecisionLedger() noexcept {
    return shadow_ledger_.has_value() ? *shadow_ledger_ : ledger_;
  }

  [[nodiscard]] const AccuracyLedger& DecisionLedger() const noexcept {
    return shadow_ledger_.has_value() ? *shadow_ledger_ : ledger_;
  }

  void CommitExactPublication() {
    const std::uint64_t actual_generation =
        ledger_.semantic_generation();
    ledger_.CommitExact(actual_generation);
    if (shadow_ledger_.has_value()) {
      shadow_ledger_->CommitExact(
          shadow_ledger_->semantic_generation());
      SaturatingIncrement(
          counters_.shadow_no_delete_exact_commits);
    }
  }

  [[nodiscard]] bool ScopedProjectionMode() const noexcept {
    return config_.projection_mode !=
           CudaBudgetedProjectionMode::kLegacyFixedRetain;
  }

  [[nodiscard]] std::uint64_t ProjectionWorkspaceBytes()
      const noexcept {
    std::uint64_t bytes = 0U;
    const std::array<std::uint64_t, 8U> allocations{
        block_norm2_.bytes(),
        block_norm2_lower_.bytes(),
        block_norm2_upper_.bytes(),
        block_finite_.bytes(),
        mass_summary_.bytes(),
        sort_keys_input_.bytes(),
        sort_keys_output_.bytes(),
        sorted_prefix_upper_.bytes(),
    };
    for (const std::uint64_t allocation : allocations) {
      bytes = SaturatingAdd(bytes, allocation);
    }
    return bytes;
  }

  void MaybeReleaseProjectionWorkspace() noexcept {
    const std::uint64_t bytes = ProjectionWorkspaceBytes();
    counters_.projection_workspace_peak_bytes = std::max(
        counters_.projection_workspace_peak_bytes, bytes);
    if (!ScopedProjectionMode() || bytes == 0U) {
      return;
    }
    block_norm2_ = {};
    block_norm2_lower_ = {};
    block_norm2_upper_ = {};
    block_finite_ = {};
    mass_summary_ = {};
    sort_keys_input_ = {};
    sort_keys_output_ = {};
    sorted_prefix_upper_ = {};
    SaturatingIncrement(
        counters_.projection_workspace_retirements);
  }

  template <typename T>
  [[nodiscard]] static std::uint64_t RetireOversizedSpareSet(
      DeviceBuffer<T>& first, DeviceBuffer<T>& second,
      std::uint64_t committed_elements) noexcept {
    std::uint64_t retired = 0U;
    const auto retire = [&retired](DeviceBuffer<T>& buffer) {
      retired = SaturatingAdd(retired, buffer.bytes());
      buffer = {};
    };
    if (static_cast<std::uint64_t>(first.size()) >
        committed_elements) {
      retire(first);
    }
    if (static_cast<std::uint64_t>(second.size()) >
        committed_elements) {
      retire(second);
    }
    if (first.size() != 0U && second.size() != 0U) {
      if (first.size() >= second.size()) {
        retire(second);
      } else {
        retire(first);
      }
    }
    return retired;
  }

  template <typename Scalar>
  void MaybeRetirePublicationSpares(
      std::uint64_t committed_blocks) noexcept {
    if (!ScopedProjectionMode()) {
      return;
    }
    const std::uint64_t committed_amplitudes =
        SaturatingMultiply(committed_blocks, block_size_);
    std::uint64_t retired = 0U;
    if constexpr (std::is_same_v<Scalar, float>) {
      retired = RetireOversizedSpareSet(
          payload_spare32_a_, payload_spare32_b_,
          committed_amplitudes);
    } else {
      retired = RetireOversizedSpareSet(
          payload_spare64_a_, payload_spare64_b_,
          committed_amplitudes);
    }
    if (static_cast<std::uint64_t>(id_spare_.size()) >
        committed_blocks) {
      retired = SaturatingAdd(retired, id_spare_.bytes());
      id_spare_ = {};
    }
    SaturatingAccumulate(
        retired,
        counters_.logical_publication_spare_bytes_retired);
  }

  struct ProjectionContext {
    bool projection_point{};
    bool mass_epoch{};
    std::uint64_t future_payload_gates_lower_bound{};
  };

  [[nodiscard]] ProjectionContext ResolveProjectionContext(
      const Gate& gate) {
    if (!DecisionLedger().contract().deliberate_deletion_allowed) {
      return {};
    }
    if (config_.projection_mode !=
        CudaBudgetedProjectionMode::kMassEpochScoped) {
      const std::uint64_t next_gate = stats_.gates_applied + 1U;
      return {
          (next_gate %
           static_cast<std::uint64_t>(
               config_.approximation_interval)) == 0U,
          false,
          0U,
      };
    }
    if (projection_schedule_disabled_ ||
        stats_.gates_applied >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max())) {
      return {};
    }
    const std::size_t gate_index =
        static_cast<std::size_t>(stats_.gates_applied);
    const auto opportunity = std::lower_bound(
        config_.projection_opportunities.begin(),
        config_.projection_opportunities.end(), gate_index,
        [](const ProjectionOpportunityHint& candidate,
           std::size_t requested_gate) {
          return candidate.gate_index < requested_gate;
        });
    if (opportunity == config_.projection_opportunities.end() ||
        opportunity->gate_index != gate_index) {
      return {};
    }
    SaturatingIncrement(counters_.mass_epoch_opportunities);
    if (opportunity->gate_semantic_digest !=
        GateSemanticDigest(gate)) {
      projection_schedule_disabled_ = true;
      SaturatingIncrement(
          counters_.mass_epoch_schedule_ood_fallbacks);
      return {};
    }
    // Fail closed before changing an otherwise exact signed-monomial gate
    // into the generic candidate/materialization path.  Even deleting every
    // logical block cannot satisfy a strict ROI threshold when this upper
    // bound is too small.  This is only a veto: it grants no deletion
    // authority and therefore does not depend on floating-point mass.
    const std::uint64_t maximum_avoided_block_gate_uses =
        SaturatingMultiply(
            logical_blocks_,
            opportunity->future_payload_gates_lower_bound);
    if (maximum_avoided_block_gate_uses <=
        config_.minimum_avoided_block_gate_uses) {
      if (next_operation_index_ ==
          std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error(
            "CUDA approximation operation index overflow");
      }
      ++next_operation_index_;
      SaturatingIncrement(counters_.roi_preflight_vetoes);
      return {};
    }
    return {
        true,
        true,
        opportunity->future_payload_gates_lower_bound,
    };
  }

  void RecordMonomialBypass(
      GateTrace& trace, std::uint64_t payload_bytes,
      std::uint64_t metadata_bytes_read,
      std::uint64_t metadata_bytes_written,
      bool single_support, bool id_sort) noexcept {
    trace.candidate_blocks = active_blocks_;
    trace.nonzero_amplitudes = nonzero_amplitudes_;
    trace.support_proof = SupportProofKind::kSignedPermutation;
    trace.data_motion = DataMotionKind::kSparsePayloadKernel;
    trace.orbit_activity_traced = false;
    trace.payload_stationary = payload_bytes == 0U;
    trace.payload_traffic_exact = true;
    trace.payload_bytes_read = payload_bytes;
    trace.payload_bytes_written = payload_bytes;
    trace.metadata_bytes_read = metadata_bytes_read;
    trace.metadata_bytes_written = metadata_bytes_written;
    trace.structural_zero_decisions = 0U;
    trace.structural_false_zero_events = 0U;
    SaturatingIncrement(counters_.signed_monomial_fast_path_gates);
    SaturatingIncrement(counters_.pruning_bypassed_gates);
    if (single_support) {
      SaturatingIncrement(
          counters_.signed_monomial_single_support_gates);
    } else {
      SaturatingIncrement(
          counters_.signed_monomial_block_mapping_gates);
    }
    if (id_sort) {
      SaturatingIncrement(
          counters_.signed_monomial_id_radix_sorts);
    }
    SaturatingIncrement(counters_.exact_commits);
    if (ledger_.contract().deliberate_deletion_allowed) {
      SaturatingIncrement(counters_.interval_exact_commits);
    } else {
      SaturatingIncrement(counters_.exact_contract_commits);
    }
  }

  template <typename Scalar>
  void ApplySingleSupportMonomial(
      const Gate& gate, const SignedMonomialAnalysis& analysis,
      GateTrace& trace) {
    if (!single_support_index_.has_value() ||
        nonzero_amplitudes_ != 1U || active_blocks_ != 1U) {
      throw std::logic_error(
          "single-support monomial path lost its support invariant");
    }
    const std::uint64_t input_index = *single_support_index_;
    const auto [output_index, phase] = ApplySignedMonomialHost(
        input_index, gate, analysis.descriptor);
    DeviceBuffer<DeviceComplex<Scalar>>& current =
        StateBuffer<Scalar>();
    DeviceBuffer<DeviceComplex<Scalar>> output_payload =
        TakePayloadSpare<Scalar>(block_size_);
    DeviceBuffer<std::uint64_t> output_ids = TakeIdSpare(1U);
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
        output_payload.data(), 0,
        CheckedElementCount(
            block_size_, sizeof(DeviceComplex<Scalar>)) *
            sizeof(DeviceComplex<Scalar>)));
    MapSingleSupportMonomialKernel<<<1U, 1U>>>(
        current.data(), input_index, output_index, block_size_,
        phase, output_payload.data(), output_ids.data());
    SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

    CommitExactPublication();
    DeviceBuffer<DeviceComplex<Scalar>> previous_payload =
        std::move(current);
    DeviceBuffer<std::uint64_t> previous_ids =
        std::move(active_ids_);
    current = std::move(output_payload);
    active_ids_ = std::move(output_ids);
    RecyclePayloadSpare(std::move(previous_payload));
    RecycleIdSpare(std::move(previous_ids));
    single_support_index_ = output_index;

    const std::uint64_t payload_bytes =
        CheckedMultiply(block_size_, sizeof(DeviceComplex<Scalar>));
    RecordMonomialBypass(
        trace, payload_bytes, sizeof(std::uint64_t),
        sizeof(std::uint64_t), true, false);
  }

  template <typename Scalar>
  void ApplyBlockDeterministicMonomial(
      const SignedMonomialAnalysis& analysis,
      std::uint32_t control_count, GateTrace& trace) {
    DeviceBuffer<DeviceComplex<Scalar>>& current =
        StateBuffer<Scalar>();
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    const std::uint64_t payload_bytes =
        CheckedMultiply(
            amplitude_count, sizeof(DeviceComplex<Scalar>));
    const std::uint64_t metadata_bytes =
        CheckedMultiply(active_blocks_, sizeof(std::uint64_t));
    if (amplitude_count == 0U) {
      CommitExactPublication();
      RecordMonomialBypass(
          trace, 0U, 0U, 0U, false, false);
      return;
    }

    const bool ids_identity = analysis.block_ids_identity;
    bool id_sort = false;
    const std::uint64_t* sorted_source_slots = nullptr;
    DeviceBuffer<std::uint64_t> output_ids;
    if (!ids_identity) {
      raw_candidate_ids_.Ensure(active_blocks_);
      sort_indices_input_.Ensure(active_blocks_);
      GenerateMonomialBlockDestinationsKernel<<<
          GridFor(active_blocks_), kThreadsPerBlock>>>(
          active_ids_.data(), active_blocks_, block_bits_,
          analysis.descriptor, controls_.data(), control_count,
          raw_candidate_ids_.data(), sort_indices_input_.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

      output_ids = TakeIdSpare(active_blocks_);
      if (active_blocks_ == 1U) {
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
            output_ids.data(), raw_candidate_ids_.data(),
            sizeof(std::uint64_t), cudaMemcpyDeviceToDevice));
      } else {
        sorted_candidate_ids_.Ensure(active_blocks_);
        sort_indices_output_.Ensure(active_blocks_);
        std::size_t sort_bytes = 0U;
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes, raw_candidate_ids_.data(),
            sorted_candidate_ids_.data(),
            sort_indices_input_.data(),
            sort_indices_output_.data(), active_blocks_));
        cub_temporary_.Ensure(
            static_cast<std::uint64_t>(sort_bytes));
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            cub_temporary_.data(), sort_bytes,
            raw_candidate_ids_.data(),
            sorted_candidate_ids_.data(),
            sort_indices_input_.data(),
            sort_indices_output_.data(), active_blocks_));
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
            output_ids.data(), sorted_candidate_ids_.data(),
            CheckedElementCount(
                active_blocks_, sizeof(std::uint64_t)) *
                sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice));
        sorted_source_slots = sort_indices_output_.data();
        id_sort = true;
      }
    }

    DeviceBuffer<DeviceComplex<Scalar>> output_payload =
        TakePayloadSpare<Scalar>(amplitude_count);
    MapBlockDeterministicMonomialKernel<<<
        GridFor(amplitude_count), kThreadsPerBlock>>>(
        current.data(), active_ids_.data(), sorted_source_slots,
        active_blocks_, block_size_, block_bits_,
        analysis.descriptor, controls_.data(), control_count,
        output_payload.data());
    SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

    CommitExactPublication();
    DeviceBuffer<DeviceComplex<Scalar>> previous_payload =
        std::move(current);
    current = std::move(output_payload);
    RecyclePayloadSpare(std::move(previous_payload));
    if (!ids_identity) {
      DeviceBuffer<std::uint64_t> previous_ids =
          std::move(active_ids_);
      active_ids_ = std::move(output_ids);
      RecycleIdSpare(std::move(previous_ids));
    }
    RecordMonomialBypass(
        trace, payload_bytes, metadata_bytes,
        ids_identity ? 0U : metadata_bytes, false, id_sort);
  }

  template <typename Scalar>
  void ImportTyped(std::span<const std::complex<double>> state) {
    PackedHostState<Scalar> packed =
        PackHostState<Scalar>(state, block_size_);
    const std::uint64_t next_active =
        static_cast<std::uint64_t>(packed.logical_ids.size());
    DeviceBuffer<std::uint64_t> next_ids(next_active);
    DeviceBuffer<DeviceComplex<Scalar>> next_payload(
        CheckedMultiply(next_active, block_size_));
    if (next_active != 0U) {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          next_ids.data(), packed.logical_ids.data(),
          packed.logical_ids.size() * sizeof(packed.logical_ids[0]),
          cudaMemcpyHostToDevice));
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          next_payload.data(), packed.payload.data(),
          packed.payload.size() * sizeof(packed.payload[0]),
          cudaMemcpyHostToDevice));
    }
    active_ids_ = std::move(next_ids);
    if constexpr (std::is_same_v<Scalar, float>) {
      state32_ = std::move(next_payload);
    } else {
      state64_ = std::move(next_payload);
    }
    active_blocks_ = next_active;
    nonzero_amplitudes_ = packed.nonzero_amplitudes;
    single_support_index_ = packed.single_support_index;
  }

  template <typename Scalar>
  void ApplyTyped(const Gate& gate, GateTrace& trace,
                  const ProjectionContext& projection_context) {
    DeviceBuffer<DeviceComplex<Scalar>>& current =
        StateBuffer<Scalar>();
    const std::vector<DeviceControl> host_controls =
        ConvertControls(gate);
    controls_.Ensure(
        static_cast<std::uint64_t>(host_controls.size()));
    if (!host_controls.empty()) {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          controls_.data(), host_controls.data(),
          host_controls.size() * sizeof(host_controls[0]),
          cudaMemcpyHostToDevice));
    }

    if (config_.enable_signed_monomial_fast_path &&
        !projection_context.projection_point) {
      const std::optional<SignedMonomialAnalysis> monomial =
          AnalyzeSignedMonomial(gate, block_bits_);
      if (monomial.has_value()) {
        if (single_support_index_.has_value()) {
          ApplySingleSupportMonomial<Scalar>(
              gate, *monomial, trace);
          return;
        }
        if (monomial->block_deterministic) {
          ApplyBlockDeterministicMonomial<Scalar>(
              *monomial,
              static_cast<std::uint32_t>(host_controls.size()),
              trace);
          return;
        }
      }
    }

    std::uint32_t external_target_count = 0U;
    for (const std::uint32_t target : gate.targets) {
      if (target >= block_bits_) {
        ++external_target_count;
      }
    }
    const std::uint32_t combinations =
        1U << external_target_count;
    std::uint64_t candidate_blocks = active_blocks_;
    if (combinations == 1U) {
      candidate_ids_.Ensure(candidate_blocks);
      if (candidate_blocks != 0U) {
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
            candidate_ids_.data(), active_ids_.data(),
            CheckedElementCount(candidate_blocks,
                                sizeof(std::uint64_t)) *
                sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice));
      }
    } else {
      const std::uint64_t raw_candidate_count =
          CheckedMultiply(
              active_blocks_,
              static_cast<std::uint64_t>(combinations));
      raw_candidate_ids_.Ensure(raw_candidate_count);
      sorted_candidate_ids_.Ensure(raw_candidate_count);
      unique_flags_.Ensure(raw_candidate_count);
      unique_offsets_.Ensure(raw_candidate_count);
      scalar_count_.Ensure(1U);
      if (raw_candidate_count != 0U) {
        GenerateCandidateIdsKernel<<<GridFor(active_blocks_),
                                     kThreadsPerBlock>>>(
            active_ids_.data(), active_blocks_, block_bits_,
            static_cast<std::uint32_t>(gate.targets.size()),
            gate.targets[0],
            gate.targets.size() == 2U ? gate.targets[1] : 0U,
            combinations, raw_candidate_ids_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

        std::size_t sort_bytes = 0U;
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            nullptr, sort_bytes, raw_candidate_ids_.data(),
            sorted_candidate_ids_.data(), raw_candidate_count));
        cub_temporary_.Ensure(
            static_cast<std::uint64_t>(sort_bytes));
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            cub_temporary_.data(), sort_bytes,
            raw_candidate_ids_.data(), sorted_candidate_ids_.data(),
            raw_candidate_count));
        MarkUniqueIdsKernel<<<GridFor(raw_candidate_count),
                              kThreadsPerBlock>>>(
            sorted_candidate_ids_.data(), raw_candidate_count,
            unique_flags_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

        std::size_t scan_bytes = 0U;
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr, scan_bytes, unique_flags_.data(),
            unique_offsets_.data(), raw_candidate_count));
        cub_temporary_.Ensure(
            static_cast<std::uint64_t>(scan_bytes));
        SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            cub_temporary_.data(), scan_bytes, unique_flags_.data(),
            unique_offsets_.data(), raw_candidate_count));
        FinalizeScanCountKernel<<<1U, 1U>>>(
            unique_flags_.data(), unique_offsets_.data(),
            raw_candidate_count, scalar_count_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
            &candidate_blocks, scalar_count_.data(),
            sizeof(candidate_blocks), cudaMemcpyDeviceToHost));
        SaturatingAccumulate(sizeof(candidate_blocks),
                             counters_.host_scalar_bytes);
        candidate_ids_.Ensure(candidate_blocks);
        ScatterUniqueIdsKernel<<<GridFor(raw_candidate_count),
                                 kThreadsPerBlock>>>(
            sorted_candidate_ids_.data(), unique_flags_.data(),
            unique_offsets_.data(), raw_candidate_count,
            candidate_ids_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      } else {
        candidate_blocks = 0U;
      }
    }
    if (candidate_blocks > logical_blocks_) {
      throw std::logic_error(
          "candidate block count exceeds logical block count");
    }
    const std::uint64_t candidate_amplitudes =
        CheckedMultiply(candidate_blocks, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> candidate_payload =
        TakePayloadSpare<Scalar>(candidate_amplitudes);
    if (candidate_amplitudes != 0U) {
      const DeviceGate<Scalar> device_gate =
          ConvertGate<Scalar>(gate);
      ApplyGateToCandidatesKernel<<<GridFor(candidate_amplitudes),
                                    kThreadsPerBlock>>>(
          current.data(), active_ids_.data(), active_blocks_,
          candidate_ids_.data(), candidate_blocks, block_size_,
          block_bits_, device_gate,
          controls_.data(),
          static_cast<std::uint32_t>(host_controls.size()),
          candidate_payload.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
    }
    trace.candidate_blocks = candidate_blocks;
    trace.payload_bytes_written =
        candidate_payload.bytes();
    trace.payload_bytes_read =
        SaturatingAdd(current.bytes(), current.bytes());
    trace.payload_traffic_exact = false;

    const auto pruning_start = std::chrono::steady_clock::now();
    ProjectionResult<Scalar> projection = PruneAndCompact(
        candidate_payload, candidate_blocks, projection_context,
        trace);
    const auto pruning_stop = std::chrono::steady_clock::now();
    const double pruning_elapsed =
        std::chrono::duration<double, std::nano>(
            pruning_stop - pruning_start)
            .count();
    counters_.total_pruning_elapsed_ns += pruning_elapsed;

    if (projection.selection_witness.has_value() &&
        !projection.receipt.has_value()) {
      throw std::logic_error(
          "CUDA approximation selection witness has no receipt");
    }
    if (config_.enable_approximation_selection_witness &&
        projection.receipt.has_value() &&
        !projection.selection_witness.has_value()) {
      throw std::logic_error(
          "CUDA approximation receipt is missing its selection witness");
    }
    if (!config_.enable_approximation_selection_witness &&
        projection.selection_witness.has_value()) {
      throw std::logic_error(
          "CUDA approximation selection witness was captured while disabled");
    }

    if (projection.receipt.has_value()) {
      AccuracyLedger& decision_ledger = DecisionLedger();
      std::vector<ApproximationSelectionWitness>* witness_vector =
          ShadowMode()
              ? std::addressof(
                    approximation_shadow_selection_witnesses_)
              : std::addressof(
                    approximation_selection_witnesses_);
      if (projection.selection_witness.has_value()) {
        if (!SelectionWitnessMatchesReceipt(
                *projection.selection_witness,
                *projection.receipt)) {
          throw std::logic_error(
              "CUDA approximation selection witness identity differs from "
              "its prepared receipt");
        }
        witness_vector->push_back(
            *projection.selection_witness);
      }
      if (!decision_ledger.CommitPrepared(*projection.receipt)) {
        if (projection.selection_witness.has_value()) {
          witness_vector->pop_back();
        }
        decision_ledger.CancelPrepared();
        throw std::logic_error(
            "prepared CUDA approximation receipt could not commit");
      }
      ++next_receipt_id_;
      if (ShadowMode()) {
        ledger_.CommitExact(ledger_.semantic_generation());
        SaturatingIncrement(counters_.exact_commits);
        SaturatingIncrement(counters_.shadow_admissions);
        SaturatingIncrement(counters_.shadow_publication_vetoes);
        SaturatingIncrement(
            counters_.shadow_no_delete_exact_commits);
      } else {
        SaturatingIncrement(counters_.approximation_commits);
        stats_.representation_conversions =
            SaturatingAdd(stats_.representation_conversions, 1U);
      }
    } else {
      CommitExactPublication();
      SaturatingIncrement(counters_.exact_commits);
    }
    if (!approximation_selection_witnesses_valid()) {
      throw std::logic_error(
          "CUDA approximation selection witness/receipt cardinality or "
          "identity invariant failed");
    }

    DeviceBuffer<DeviceComplex<Scalar>> previous_payload =
        std::move(current);
    DeviceBuffer<std::uint64_t> previous_ids =
        std::move(active_ids_);
    current = std::move(projection.payload);
    active_ids_ = std::move(projection.logical_ids);
    RecyclePayloadSpare(std::move(previous_payload));
    RecyclePayloadSpare(std::move(candidate_payload));
    RecycleIdSpare(std::move(previous_ids));
    active_blocks_ = projection.active_blocks;
    nonzero_amplitudes_ = projection.nonzero_amplitudes;
    single_support_index_.reset();
    MaybeReleaseProjectionWorkspace();
    MaybeRetirePublicationSpares<Scalar>(active_blocks_);
    stats_.peak_allocated_bytes = std::max(
        stats_.peak_allocated_bytes,
        projection.peak_allocated_bytes);
    trace.nonzero_amplitudes = projection.nonzero_amplitudes;
    trace.structural_zero_decisions =
        projection.structural_zero_decisions;
    trace.structural_false_zero_events =
        projection.structural_false_zero_events;
    stats_.structural_zero_decisions = SaturatingAdd(
        stats_.structural_zero_decisions,
        projection.structural_zero_decisions);
    stats_.structural_false_zero_events = SaturatingAdd(
        stats_.structural_false_zero_events,
        projection.structural_false_zero_events);
    trace.metadata_bytes_read = active_ids_.bytes();
    trace.metadata_bytes_written = active_ids_.bytes();
  }

  template <typename Scalar>
  struct ProjectionResult {
    DeviceBuffer<DeviceComplex<Scalar>> payload;
    DeviceBuffer<std::uint64_t> logical_ids;
    std::uint64_t active_blocks{};
    std::uint64_t exact_zero_deleted{};
    std::uint64_t structural_zero_decisions{};
    std::uint64_t structural_false_zero_events{};
    std::uint64_t nonzero_amplitudes{};
    std::uint64_t peak_allocated_bytes{};
    std::optional<ApproximationReceipt> receipt;
    std::optional<ApproximationSelectionWitness> selection_witness;
  };

  [[nodiscard]] ApproximationSelectionWitness
  CaptureApproximationSelectionWitness(
      const ApproximationReceipt& receipt,
      std::uint64_t candidate_blocks,
      std::uint64_t expected_approximately_deleted) {
    if (!config_.enable_approximation_selection_witness ||
        expected_approximately_deleted == 0U) {
      throw std::logic_error(
          "invalid CUDA approximation selection witness request");
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::uint64_t> candidate_logical_ids(
        CheckedElementCount(
            candidate_blocks, sizeof(std::uint64_t)));
    std::vector<std::uint64_t> pre_publication_keep_flags(
        CheckedElementCount(
            candidate_blocks, sizeof(std::uint64_t)));
    std::vector<unsigned char> candidate_nonzero_flags(
        CheckedElementCount(
            candidate_blocks, sizeof(unsigned char)));
    if (candidate_blocks != 0U) {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          candidate_logical_ids.data(), candidate_ids_.data(),
          candidate_logical_ids.size() *
              sizeof(candidate_logical_ids[0]),
          cudaMemcpyDeviceToHost));
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          pre_publication_keep_flags.data(), keep_flags_.data(),
          pre_publication_keep_flags.size() *
              sizeof(pre_publication_keep_flags[0]),
          cudaMemcpyDeviceToHost));
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          candidate_nonzero_flags.data(), block_nonzero_.data(),
          candidate_nonzero_flags.size() *
              sizeof(candidate_nonzero_flags[0]),
          cudaMemcpyDeviceToHost));
    }

    std::vector<std::uint64_t> approximately_deleted_logical_ids;
    approximately_deleted_logical_ids.reserve(
        CheckedElementCount(
            expected_approximately_deleted,
            sizeof(std::uint64_t)));
    for (std::size_t slot = 0U;
         slot < candidate_logical_ids.size(); ++slot) {
      if (slot != 0U &&
          candidate_logical_ids[slot - 1U] >=
              candidate_logical_ids[slot]) {
        throw std::logic_error(
            "CUDA approximation witness candidate IDs are not strictly "
            "increasing");
      }
      if (candidate_logical_ids[slot] >= logical_blocks_) {
        throw std::logic_error(
            "CUDA approximation witness candidate ID is out of range");
      }
      if (pre_publication_keep_flags[slot] > 1U ||
          candidate_nonzero_flags[slot] > 1U) {
        throw std::logic_error(
            "CUDA approximation witness observed a non-Boolean selection "
            "flag");
      }
      if (pre_publication_keep_flags[slot] == 0U &&
          candidate_nonzero_flags[slot] != 0U) {
        approximately_deleted_logical_ids.push_back(
            candidate_logical_ids[slot]);
      }
    }
    if (approximately_deleted_logical_ids.size() !=
        expected_approximately_deleted) {
      throw std::logic_error(
          "CUDA approximation witness deletion count disagrees with the "
          "device selection summary: expected=" +
          std::to_string(expected_approximately_deleted) +
          ", observed=" +
          std::to_string(
              approximately_deleted_logical_ids.size()));
    }

    ApproximationSelectionWitness witness;
    witness.receipt_id = receipt.receipt_id;
    witness.gate_index = receipt.gate_index;
    witness.operation_index = receipt.operation_index;
    witness.pre_semantic_generation =
        receipt.pre_semantic_generation;
    witness.policy_digest = receipt.policy_digest;
    witness.approximately_deleted_logical_block_count =
        expected_approximately_deleted;
    witness.selection_digest =
        MakeSelectionDigest(approximately_deleted_logical_ids);
    witness.receipt_selection_binding_digest =
        MakeSelectionBindingDigest(witness);
    if (!SelectionWitnessMatchesReceipt(witness, receipt)) {
      throw std::logic_error(
          "CUDA approximation witness did not bind to its prepared receipt");
    }

    SaturatingIncrement(counters_.selection_witness_captures);
    const std::uint64_t transferred_bytes = SaturatingAdd(
        CheckedMultiply(candidate_blocks, sizeof(std::uint64_t)),
        SaturatingAdd(
            CheckedMultiply(candidate_blocks, sizeof(unsigned char)),
            CheckedMultiply(candidate_blocks,
                            sizeof(std::uint64_t))));
    SaturatingAccumulate(
        transferred_bytes,
        counters_.selection_witness_device_to_host_bytes);
    counters_.selection_witness_elapsed_ns +=
        std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start)
            .count();
    return witness;
  }

  template <typename Scalar>
  [[nodiscard]] ProjectionResult<Scalar> PruneAndCompact(
      DeviceBuffer<DeviceComplex<Scalar>>& candidate_payload,
      std::uint64_t candidate_blocks,
      const ProjectionContext& projection_context,
      GateTrace& trace) {
    AccuracyLedger& decision_ledger = DecisionLedger();
    PreparedLedgerGuard ledger_guard(decision_ledger);
    const bool projection_point =
        projection_context.projection_point;
    const bool approximate_contract =
        decision_ledger.contract().deliberate_deletion_allowed;
    const std::uint64_t preflight_avoided_block_gate_uses =
        projection_context.mass_epoch
            ? SaturatingMultiply(
                  candidate_blocks,
                  projection_context
                      .future_payload_gates_lower_bound)
            : 0U;
    const bool roi_preflight_veto =
        projection_context.mass_epoch &&
        preflight_avoided_block_gate_uses <=
            config_.minimum_avoided_block_gate_uses;
    const bool attempted_approximation =
        projection_point && approximate_contract &&
        !roi_preflight_veto;
    if (ShadowMode() && attempted_approximation) {
      SaturatingIncrement(counters_.shadow_projection_attempts);
    }
    if (roi_preflight_veto) {
      SaturatingIncrement(counters_.roi_preflight_vetoes);
    }
    const double remaining_budget =
        decision_ledger.contract().trace_distance_budget -
        decision_ledger.cumulative_debit();
    const bool positive_removal_budget_possible =
        std::isfinite(remaining_budget) &&
        remaining_budget > 0.0 &&
        config_.minimum_retained_mass_fraction < 1.0;
    const bool support_only =
        config_.enable_support_only_fast_path &&
        !(attempted_approximation &&
          positive_removal_budget_possible);
    const std::uint64_t operation_index = next_operation_index_;
    if (projection_point && approximate_contract &&
        next_operation_index_ ==
            std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA approximation operation index overflow");
    }

    block_nonzero_.Ensure(candidate_blocks);
    block_nonzero_amplitudes_.Ensure(candidate_blocks);
    structural_audit_.Ensure(kStructuralAuditCounterCount);
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
        structural_audit_.data(), 0,
        kStructuralAuditCounterCount *
            sizeof(unsigned long long)));
    const bool inject_misclassification =
        candidate_blocks != 0U &&
        structural_zero_misclassification_for_testing.exchange(
            false, std::memory_order_relaxed);

    DeviceMassSummary host_mass{};
    if (support_only) {
      SaturatingIncrement(counters_.support_only_scans);
      SaturatingAccumulate(candidate_blocks,
                           counters_.support_only_candidate_blocks);
      if (candidate_blocks != 0U) {
        ClassifyBlockSupportKernel<<<BlockGridFor(candidate_blocks),
                                     kThreadsPerBlock>>>(
            candidate_payload.data(), block_size_, candidate_blocks,
            block_nonzero_.data(),
            block_nonzero_amplitudes_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      }
    } else {
      SaturatingIncrement(counters_.mass_measurements);
      block_norm2_.Ensure(candidate_blocks);
      block_norm2_lower_.Ensure(candidate_blocks);
      block_norm2_upper_.Ensure(candidate_blocks);
      block_finite_.Ensure(candidate_blocks);
      mass_summary_.Ensure(1U);
      if (candidate_blocks != 0U) {
        MeasureBlockMassKernel<<<BlockGridFor(candidate_blocks),
                                 kThreadsPerBlock>>>(
            candidate_payload.data(), block_size_, candidate_blocks,
            block_norm2_.data(), block_norm2_lower_.data(),
            block_norm2_upper_.data(), block_nonzero_.data(),
            block_finite_.data(), block_nonzero_amplitudes_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      }
    }

    if (candidate_blocks != 0U) {
      AuditStructuralZeroDecisionsKernel<<<
          BlockGridFor(candidate_blocks), kThreadsPerBlock>>>(
          candidate_payload.data(), block_size_, candidate_blocks,
          block_nonzero_.data(), structural_audit_.data(),
          inject_misclassification);
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
    }
    if (!support_only) {
      SummarizeMassKernel<<<1U, kThreadsPerBlock>>>(
          block_norm2_.data(), block_norm2_lower_.data(),
          block_norm2_upper_.data(), block_nonzero_.data(),
          block_finite_.data(), block_nonzero_amplitudes_.data(),
          candidate_blocks, mass_summary_.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          &host_mass, mass_summary_.data(), sizeof(host_mass),
          cudaMemcpyDeviceToHost));
      SaturatingAccumulate(sizeof(host_mass),
                           counters_.host_scalar_bytes);
    }
    SaturatingAccumulate(
        candidate_payload.bytes(),
        counters_.pruning_payload_bytes_read);

    keep_flags_.Ensure(candidate_blocks);
    selection_summary_.Ensure(1U);
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
        selection_summary_.data(), 0,
        sizeof(DeviceSelectionSummary)));
    const bool arithmetic_valid =
        !support_only &&
        host_mass.invalid_mass_blocks == 0U &&
        std::isfinite(host_mass.total_norm2_nearest) &&
        std::isfinite(host_mass.total_norm2_lower) &&
        std::isfinite(host_mass.total_norm2_upper) &&
        host_mass.total_norm2_nearest > 0.0 &&
        host_mass.total_norm2_lower > 0.0 &&
        host_mass.total_norm2_lower <=
            host_mass.total_norm2_upper;
    const bool finite_state =
        !support_only && host_mass.nonfinite_blocks == 0U;
    double removal_cap = 0.0;
    if (!support_only && attempted_approximation &&
        finite_state && arithmetic_valid) {
      removal_cap = RemovalMassCap(
          decision_ledger, host_mass.total_norm2_lower,
          config_.minimum_retained_mass_fraction);
    }

    if (projection_point) {
      SaturatingIncrement(counters_.projection_points);
    }
    if (!approximate_contract) {
      SaturatingIncrement(counters_.exact_contract_commits);
    } else if (!projection_point) {
      SaturatingIncrement(counters_.interval_exact_commits);
    } else if (support_only) {
      SaturatingIncrement(counters_.no_prune_exact_commits);
    } else if (!finite_state) {
      SaturatingIncrement(counters_.nonfinite_fallbacks);
    } else if (!arithmetic_valid) {
      SaturatingIncrement(counters_.arithmetic_fallbacks);
    }

    bool sorted = false;
    if (attempted_approximation && finite_state && arithmetic_valid &&
        removal_cap > 0.0 && candidate_blocks != 0U) {
      sort_keys_input_.Ensure(candidate_blocks);
      sort_keys_output_.Ensure(candidate_blocks);
      sort_indices_input_.Ensure(candidate_blocks);
      sort_indices_output_.Ensure(candidate_blocks);
      InitializeSortPairsKernel<<<GridFor(candidate_blocks),
                                  kThreadsPerBlock>>>(
          block_norm2_upper_.data(), block_nonzero_.data(),
          block_finite_.data(), candidate_blocks,
          sort_keys_input_.data(), sort_indices_input_.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      std::size_t sort_bytes = 0U;
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
          nullptr, sort_bytes, sort_keys_input_.data(),
          sort_keys_output_.data(), sort_indices_input_.data(),
          sort_indices_output_.data(), candidate_blocks));
      cub_temporary_.Ensure(
          static_cast<std::uint64_t>(sort_bytes));
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
          cub_temporary_.data(), sort_bytes, sort_keys_input_.data(),
          sort_keys_output_.data(), sort_indices_input_.data(),
          sort_indices_output_.data(), candidate_blocks));
      sorted_prefix_upper_.Ensure(candidate_blocks);
      std::size_t prefix_scan_bytes = 0U;
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
          nullptr, prefix_scan_bytes, sort_keys_output_.data(),
          sorted_prefix_upper_.data(), DirectedUpperAdd{},
          candidate_blocks));
      cub_temporary_.Ensure(
          static_cast<std::uint64_t>(prefix_scan_bytes));
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
          cub_temporary_.data(), prefix_scan_bytes,
          sort_keys_output_.data(), sorted_prefix_upper_.data(),
          DirectedUpperAdd{}, candidate_blocks));
      SelectApproximatePrefixKernel<<<GridFor(candidate_blocks),
                                      kThreadsPerBlock>>>(
          sort_keys_output_.data(), sorted_prefix_upper_.data(),
          sort_indices_output_.data(),
          block_nonzero_.data(), block_finite_.data(),
          candidate_blocks, removal_cap, keep_flags_.data(),
          selection_summary_.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      SaturatingIncrement(counters_.device_radix_sorts);
      sorted = true;
    } else {
      if (candidate_blocks != 0U) {
        SelectExactZerosKernel<<<GridFor(candidate_blocks),
                                 kThreadsPerBlock>>>(
            block_nonzero_.data(), candidate_blocks,
            keep_flags_.data(), selection_summary_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      }
    }
    if (support_only) {
      FinalizeSupportSelectionSummaryKernel<<<1U, kThreadsPerBlock>>>(
          block_nonzero_amplitudes_.data(), keep_flags_.data(),
          candidate_blocks, structural_audit_.data(),
          selection_summary_.data());
    } else {
      FinalizeSelectionSummaryKernel<<<1U, kThreadsPerBlock>>>(
          block_norm2_.data(), block_nonzero_amplitudes_.data(),
          keep_flags_.data(), candidate_blocks,
          sorted ? sorted_prefix_upper_.data() : nullptr,
          structural_audit_.data(),
          selection_summary_.data());
    }
    SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());

    DeviceSelectionSummary host_selection{};
    SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
        &host_selection, selection_summary_.data(),
        sizeof(host_selection), cudaMemcpyDeviceToHost));
    SaturatingAccumulate(sizeof(host_selection),
                         counters_.host_scalar_bytes);
    const std::uint64_t structural_zero_decisions =
        host_selection.structural_zero_decisions;
    const std::uint64_t structural_false_zero_events =
        host_selection.structural_false_zero_events;
    if (structural_zero_decisions > candidate_blocks ||
        structural_false_zero_events >
            structural_zero_decisions) {
      throw std::logic_error(
          "CUDA budgeted structural-zero audit counters are inconsistent");
    }
    if (host_selection.exact_zero_deleted !=
        structural_zero_decisions -
            structural_false_zero_events) {
      throw std::logic_error(
          "CUDA budgeted structural-zero witness disagrees with selection");
    }
    SaturatingAccumulate(
        structural_zero_decisions,
        counters_.structural_zero_witnessed_decisions);
    SaturatingAccumulate(
        structural_false_zero_events,
        counters_.structural_false_zero_vetoes);
    SaturatingAccumulate(
        CheckedMultiply(
            CheckedMultiply(structural_zero_decisions, block_size_),
            sizeof(DeviceComplex<Scalar>)),
        counters_.structural_zero_witness_payload_bytes_read);
    const auto restore_exact_zero_selection = [&] {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemset(
          selection_summary_.data(), 0,
          sizeof(DeviceSelectionSummary)));
      if (candidate_blocks != 0U) {
        SelectExactZerosKernel<<<GridFor(candidate_blocks),
                                 kThreadsPerBlock>>>(
            block_nonzero_.data(), candidate_blocks,
            keep_flags_.data(), selection_summary_.data());
        SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      }
      FinalizeSelectionSummaryKernel<<<1U, kThreadsPerBlock>>>(
          block_norm2_.data(), block_nonzero_amplitudes_.data(),
          keep_flags_.data(), candidate_blocks, nullptr,
          structural_audit_.data(), selection_summary_.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          &host_selection, selection_summary_.data(),
          sizeof(host_selection), cudaMemcpyDeviceToHost));
      SaturatingAccumulate(sizeof(host_selection),
                           counters_.host_scalar_bytes);
    };
    const auto restore_shadow_publication_selection = [&] {
      const auto restore_start = std::chrono::steady_clock::now();
      const std::uint64_t kernel_launches =
          candidate_blocks == 0U ? 1U : 2U;
      restore_exact_zero_selection();
      const auto restore_stop = std::chrono::steady_clock::now();
      SaturatingIncrement(counters_.shadow_restore_passes);
      SaturatingAccumulate(
          kernel_launches,
          counters_.shadow_restore_device_kernel_launches);
      SaturatingAccumulate(
          sizeof(host_selection),
          counters_.shadow_restore_host_scalar_bytes);
      counters_.shadow_restore_elapsed_ns +=
          std::chrono::duration<double, std::nano>(
              restore_stop - restore_start)
              .count();
    };

    std::optional<ApproximationReceipt> receipt;
    std::optional<ApproximationSelectionWitness> selection_witness;
    if (host_selection.approximately_deleted != 0U) {
      if (ShadowMode()) {
        SaturatingAccumulate(
            host_selection.approximately_deleted,
            counters_
                .shadow_proposed_approximately_deleted_blocks);
      }
      if (next_receipt_id_ ==
          std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error(
            "CUDA approximation receipt ID overflow");
      }
      if (!sorted || !attempted_approximation ||
          !(host_selection.approximately_removed_norm2_upper > 0.0) ||
          !(host_selection.approximately_removed_norm2_upper <
            host_mass.total_norm2_lower)) {
        throw std::logic_error(
            "device selection produced an invalid approximation");
      }
      bool roi_allows_publication = true;
      if (projection_context.mass_epoch) {
        SaturatingIncrement(counters_.roi_evaluations);
        SaturatingAccumulate(
            host_selection.approximately_deleted,
            counters_
                .roi_proposed_approximately_deleted_blocks);
        const std::uint64_t avoided_block_gate_uses =
            SaturatingMultiply(
                host_selection.approximately_deleted,
                projection_context
                    .future_payload_gates_lower_bound);
        SaturatingAccumulate(
            avoided_block_gate_uses,
            counters_
                .roi_predicted_avoided_block_gate_uses);
        roi_allows_publication =
            avoided_block_gate_uses >
            config_.minimum_avoided_block_gate_uses;
        if (!roi_allows_publication) {
          SaturatingIncrement(counters_.roi_vetoes);
          restore_exact_zero_selection();
        }
      }

      if (roi_allows_publication) {
        const ApproximationProposal proposal{
            next_receipt_id_,
            stats_.gates_applied,
            operation_index,
            decision_ledger.semantic_generation(),
            decision_ledger.contract().id,
            ApproximationMethod::kBlockRetainedMass,
            host_mass.total_norm2_lower,
            host_selection.approximately_removed_norm2_upper,
            config_.policy_digest};
        const ProjectionAdmission admission =
            decision_ledger.PrepareProjection(proposal);
        if (admission.decision == AdmissionDecision::kAdmit &&
            admission.receipt.has_value()) {
          receipt = admission.receipt;
          if (config_.enable_approximation_selection_witness) {
            selection_witness =
                CaptureApproximationSelectionWitness(
                    *receipt, candidate_blocks,
                    host_selection.approximately_deleted);
          }
          if (projection_context.mass_epoch) {
            SaturatingIncrement(counters_.roi_admissions);
          }
        } else {
          restore_exact_zero_selection();
          SaturatingIncrement(counters_.budget_fallbacks);
        }
      } else {
        SaturatingIncrement(counters_.no_prune_exact_commits);
      }
      if (ShadowMode() && receipt.has_value()) {
        // The exact-state counterfactual receipt remains prepared on
        // shadow_ledger_ and is committed only after the exact buffers are
        // ready to publish. Restore the authoritative selection before
        // compaction so neither approximate deletion nor renormalization can
        // affect actual state. Later shadow decisions remain on this exact
        // trajectory rather than reproducing commit mode after deletion.
        restore_shadow_publication_selection();
      }
    } else if (attempted_approximation && finite_state &&
               arithmetic_valid) {
      SaturatingIncrement(counters_.no_prune_exact_commits);
    }

    if (host_selection.exact_zero_deleted == 0U &&
        host_selection.approximately_deleted == 0U) {
      DeviceBuffer<std::uint64_t> output_ids =
          TakeIdSpare(candidate_blocks);
      if (candidate_blocks != 0U) {
        SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
            output_ids.data(), candidate_ids_.data(),
            CheckedElementCount(candidate_blocks,
                                sizeof(std::uint64_t)) *
                sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice));
      }
      publication_event_.Synchronize();
      ProjectionResult<Scalar> result;
      result.payload = std::move(candidate_payload);
      result.logical_ids = std::move(output_ids);
      result.active_blocks = candidate_blocks;
      result.exact_zero_deleted =
          host_selection.exact_zero_deleted;
      result.structural_zero_decisions =
          structural_zero_decisions;
      result.structural_false_zero_events =
          structural_false_zero_events;
      result.nonzero_amplitudes =
          host_selection.kept_nonzero_amplitudes;
      result.peak_allocated_bytes = SaturatingAdd(
          CurrentAllocatedBytes(),
          SaturatingAdd(result.payload.bytes(),
                        result.logical_ids.bytes()));
      result.receipt = receipt;
      result.selection_witness = selection_witness;
      if (projection_point && approximate_contract) {
        ++next_operation_index_;
      }
      ledger_guard.Release();
      return result;
    }

    output_offsets_.Ensure(candidate_blocks);
    if (candidate_blocks != 0U) {
      std::size_t scan_bytes = 0U;
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          nullptr, scan_bytes, keep_flags_.data(),
          output_offsets_.data(), candidate_blocks));
      cub_temporary_.Ensure(
          static_cast<std::uint64_t>(scan_bytes));
      SPARSEQ_BUDGET_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
          cub_temporary_.data(), scan_bytes, keep_flags_.data(),
          output_offsets_.data(), candidate_blocks));
    }

    if (host_selection.kept > candidate_blocks) {
      if (receipt.has_value()) {
        decision_ledger.CancelPrepared();
      }
      throw std::logic_error(
          "device compaction kept count exceeds candidate count");
    }
    DeviceBuffer<DeviceComplex<Scalar>> output_payload =
        TakePayloadSpare<Scalar>(
            CheckedMultiply(host_selection.kept, block_size_));
    DeviceBuffer<std::uint64_t> output_ids =
        TakeIdSpare(host_selection.kept);
    double scale = 1.0;
    if (receipt.has_value() && !ShadowMode()) {
      const double retained =
          host_selection.retained_norm2_nearest;
      if (!std::isfinite(retained) || !(retained > 0.0)) {
        decision_ledger.CancelPrepared();
        throw std::logic_error(
            "CUDA projection has invalid retained norm");
      }
      scale = 1.0 / std::sqrt(retained);
      if (!std::isfinite(scale) || !(scale > 0.0)) {
        decision_ledger.CancelPrepared();
        throw std::logic_error(
            "CUDA projection renormalization is invalid");
      }
      SaturatingIncrement(counters_.device_renormalizations);
    }
    const std::uint64_t candidate_amplitudes =
        CheckedMultiply(candidate_blocks, block_size_);
    if (candidate_amplitudes != 0U) {
      GatherAndRenormalizeKernel<<<GridFor(candidate_amplitudes),
                                   kThreadsPerBlock>>>(
          candidate_payload.data(), candidate_ids_.data(),
          keep_flags_.data(), output_offsets_.data(),
          candidate_blocks, block_size_, scale,
          output_payload.data(), output_ids.data());
      SPARSEQ_BUDGET_CUDA_CHECK(cudaGetLastError());
    }
    publication_event_.Synchronize();

    SaturatingIncrement(counters_.device_compactions);
    SaturatingAccumulate(host_selection.exact_zero_deleted,
                         counters_.exact_zero_blocks_deleted);
    SaturatingAccumulate(host_selection.approximately_deleted,
                         counters_.approximately_deleted_blocks);
    SaturatingAccumulate(output_payload.bytes(),
                         counters_.pruning_payload_bytes_written);
    SaturatingAccumulate(candidate_payload.bytes(),
                         counters_.pruning_payload_bytes_read);
    trace.payload_bytes_read = SaturatingAdd(
        trace.payload_bytes_read, candidate_payload.bytes());
    trace.payload_bytes_written = SaturatingAdd(
        trace.payload_bytes_written, output_payload.bytes());

    ProjectionResult<Scalar> result;
    result.payload = std::move(output_payload);
    result.logical_ids = std::move(output_ids);
    result.active_blocks = host_selection.kept;
    result.exact_zero_deleted =
        host_selection.exact_zero_deleted;
    result.structural_zero_decisions =
        structural_zero_decisions;
    result.structural_false_zero_events =
        structural_false_zero_events;
    result.nonzero_amplitudes =
        host_selection.kept_nonzero_amplitudes;
    result.peak_allocated_bytes = SaturatingAdd(
        CurrentAllocatedBytes(),
        SaturatingAdd(candidate_payload.bytes(),
                      SaturatingAdd(result.payload.bytes(),
                                    result.logical_ids.bytes())));
    result.receipt = receipt;
    result.selection_witness = selection_witness;
    if (projection_point && approximate_contract) {
      ++next_operation_index_;
    }
    ledger_guard.Release();
    return result;
  }

  template <typename Scalar>
  [[nodiscard]] DeviceBuffer<DeviceComplex<Scalar>>& StateBuffer() {
    if constexpr (std::is_same_v<Scalar, float>) {
      return state32_;
    } else {
      return state64_;
    }
  }

  template <typename Scalar>
  [[nodiscard]] const DeviceBuffer<DeviceComplex<Scalar>>&
  StateBuffer() const {
    if constexpr (std::is_same_v<Scalar, float>) {
      return state32_;
    } else {
      return state64_;
    }
  }

  template <typename Scalar>
  [[nodiscard]] std::vector<std::complex<double>> ExportTyped() const {
    std::vector<std::complex<double>> result(
        CheckedElementCount(state_size_, sizeof(std::complex<double>)),
        {0.0, 0.0});
    std::vector<std::uint64_t> ids(
        CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
    std::vector<DeviceComplex<Scalar>> payload(
        CheckedElementCount(
            CheckedMultiply(active_blocks_, block_size_),
            sizeof(DeviceComplex<Scalar>)));
    if (active_blocks_ != 0U) {
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          ids.data(), active_ids_.data(),
          ids.size() * sizeof(ids[0]), cudaMemcpyDeviceToHost));
      SPARSEQ_BUDGET_CUDA_CHECK(cudaMemcpy(
          payload.data(), StateBuffer<Scalar>().data(),
          payload.size() * sizeof(payload[0]), cudaMemcpyDeviceToHost));
    }
    for (std::uint64_t slot = 0U; slot < active_blocks_; ++slot) {
      if (ids[static_cast<std::size_t>(slot)] >= logical_blocks_) {
        throw std::logic_error(
            "CUDA packed state contains an out-of-range logical ID");
      }
      const std::uint64_t begin =
          ids[static_cast<std::size_t>(slot)] * block_size_;
      for (std::uint64_t local = 0U; local < block_size_; ++local) {
        result[static_cast<std::size_t>(begin + local)] =
            ConvertComplex(payload[static_cast<std::size_t>(
                slot * block_size_ + local)]);
      }
    }
    return result;
  }

  void RequireInitialized(std::string_view operation) const {
    if (!initialized_) {
      throw std::logic_error(
          "Initialize must be called before " +
          std::string(operation));
    }
  }

  void ResetScratch() {
    payload_spare32_a_ = {};
    payload_spare32_b_ = {};
    payload_spare64_a_ = {};
    payload_spare64_b_ = {};
    id_spare_ = {};
    raw_candidate_ids_ = {};
    sorted_candidate_ids_ = {};
    unique_flags_ = {};
    unique_offsets_ = {};
    candidate_ids_ = {};
    controls_ = {};
    scalar_count_ = {};
    block_norm2_ = {};
    block_norm2_lower_ = {};
    block_norm2_upper_ = {};
    block_nonzero_ = {};
    block_finite_ = {};
    block_nonzero_amplitudes_ = {};
    structural_audit_ = {};
    mass_summary_ = {};
    selection_summary_ = {};
    sort_keys_input_ = {};
    sort_keys_output_ = {};
    sorted_prefix_upper_ = {};
    sort_indices_input_ = {};
    sort_indices_output_ = {};
    keep_flags_ = {};
    output_offsets_ = {};
    cub_temporary_ = {};
  }

  [[nodiscard]] BackendStats MakeInitialStats() const {
    BackendStats stats;
    stats.backend_name = std::string(kBackendName);
    stats.structural_zero_authority =
        StructuralZeroAuthority::kExactCandidatePayloadWitness;
    stats.gate_traces.reserve(config_.backend.gate_trace_reserve);
    return stats;
  }

  [[nodiscard]] std::uint64_t CurrentAllocatedBytes() const noexcept {
    std::uint64_t bytes = 0U;
    const std::array<std::uint64_t, 32U> allocations{
        state32_.bytes(),
        state64_.bytes(),
        active_ids_.bytes(),
        payload_spare32_a_.bytes(),
        payload_spare32_b_.bytes(),
        payload_spare64_a_.bytes(),
        payload_spare64_b_.bytes(),
        id_spare_.bytes(),
        raw_candidate_ids_.bytes(),
        sorted_candidate_ids_.bytes(),
        unique_flags_.bytes(),
        unique_offsets_.bytes(),
        candidate_ids_.bytes(),
        controls_.bytes(),
        scalar_count_.bytes(),
        block_norm2_.bytes(),
        block_norm2_lower_.bytes(),
        block_norm2_upper_.bytes(),
        block_nonzero_.bytes(),
        block_finite_.bytes(),
        block_nonzero_amplitudes_.bytes(),
        structural_audit_.bytes(),
        mass_summary_.bytes(),
        selection_summary_.bytes(),
        sort_keys_input_.bytes(),
        sort_keys_output_.bytes(),
        sorted_prefix_upper_.bytes(),
        sort_indices_input_.bytes(),
        sort_indices_output_.bytes(),
        keep_flags_.bytes(),
        output_offsets_.bytes(),
        cub_temporary_.bytes()};
    for (const std::uint64_t allocation : allocations) {
      bytes = SaturatingAdd(bytes, allocation);
    }
    return bytes;
  }

  CudaBudgetedBlockSparseConfig config_;
  PublicationEvent publication_event_;
  AccuracyLedger ledger_;
  std::optional<AccuracyLedger> shadow_ledger_;
  std::vector<ApproximationSelectionWitness>
      approximation_selection_witnesses_;
  std::vector<ApproximationSelectionWitness>
      approximation_shadow_selection_witnesses_;
  BackendStats stats_;
  CudaBudgetedPruningCounters counters_;

  std::uint32_t num_qubits_{};
  std::uint32_t block_bits_{};
  std::uint64_t state_size_{};
  std::uint64_t block_size_{};
  std::uint64_t logical_blocks_{};
  std::uint64_t active_blocks_{};
  std::uint64_t nonzero_amplitudes_{};
  std::optional<std::uint64_t> single_support_index_;
  std::uint64_t next_receipt_id_{1U};
  std::uint64_t next_operation_index_{};
  std::uint64_t attempted_work_epoch_{};
  std::uint64_t finalized_work_epoch_{};
  bool projection_schedule_disabled_{};
  bool initialized_{false};

  DeviceBuffer<DeviceComplex<float>> state32_;
  DeviceBuffer<DeviceComplex<double>> state64_;
  DeviceBuffer<std::uint64_t> active_ids_;
  DeviceBuffer<DeviceComplex<float>> payload_spare32_a_;
  DeviceBuffer<DeviceComplex<float>> payload_spare32_b_;
  DeviceBuffer<DeviceComplex<double>> payload_spare64_a_;
  DeviceBuffer<DeviceComplex<double>> payload_spare64_b_;
  DeviceBuffer<std::uint64_t> id_spare_;

  DeviceBuffer<std::uint64_t> raw_candidate_ids_;
  DeviceBuffer<std::uint64_t> sorted_candidate_ids_;
  DeviceBuffer<std::uint64_t> unique_flags_;
  DeviceBuffer<std::uint64_t> unique_offsets_;
  DeviceBuffer<std::uint64_t> candidate_ids_;
  DeviceBuffer<DeviceControl> controls_;
  DeviceBuffer<std::uint64_t> scalar_count_;

  DeviceBuffer<double> block_norm2_;
  DeviceBuffer<double> block_norm2_lower_;
  DeviceBuffer<double> block_norm2_upper_;
  DeviceBuffer<unsigned char> block_nonzero_;
  DeviceBuffer<unsigned char> block_finite_;
  DeviceBuffer<std::uint64_t> block_nonzero_amplitudes_;
  DeviceBuffer<unsigned long long> structural_audit_;
  DeviceBuffer<DeviceMassSummary> mass_summary_;
  DeviceBuffer<DeviceSelectionSummary> selection_summary_;
  DeviceBuffer<double> sort_keys_input_;
  DeviceBuffer<double> sort_keys_output_;
  DeviceBuffer<double> sorted_prefix_upper_;
  DeviceBuffer<std::uint64_t> sort_indices_input_;
  DeviceBuffer<std::uint64_t> sort_indices_output_;
  DeviceBuffer<std::uint64_t> keep_flags_;
  DeviceBuffer<std::uint64_t> output_offsets_;
  DeviceBuffer<std::byte> cub_temporary_;
};

CudaBudgetedBlockSparseBackend::CudaBudgetedBlockSparseBackend(
    CudaBudgetedBlockSparseConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

CudaBudgetedBlockSparseBackend::~CudaBudgetedBlockSparseBackend() = default;

CudaBudgetedBlockSparseBackend::CudaBudgetedBlockSparseBackend(
    CudaBudgetedBlockSparseBackend&&) noexcept = default;

CudaBudgetedBlockSparseBackend&
CudaBudgetedBlockSparseBackend::operator=(
    CudaBudgetedBlockSparseBackend&&) noexcept = default;

void CudaBudgetedBlockSparseBackend::
    SetAllocationFailureCountdownForTesting(
        std::int64_t allocations_before_failure) {
  if (allocations_before_failure < -1) {
    throw std::invalid_argument(
        "allocation failure countdown must be -1 or nonnegative");
  }
  allocation_failure_countdown.store(
      allocations_before_failure, std::memory_order_relaxed);
}

void CudaBudgetedBlockSparseBackend::
    SetStructuralZeroMisclassificationForTesting(bool enabled) {
  structural_zero_misclassification_for_testing.store(
      enabled, std::memory_order_relaxed);
}

std::string_view CudaBudgetedBlockSparseBackend::name() const noexcept {
  return kBackendName;
}

Precision CudaBudgetedBlockSparseBackend::precision() const noexcept {
  return impl_ == nullptr ? Precision::kFp64 : impl_->precision();
}

std::uint32_t CudaBudgetedBlockSparseBackend::num_qubits() const noexcept {
  return impl_ == nullptr ? 0U : impl_->num_qubits();
}

void CudaBudgetedBlockSparseBackend::Initialize(
    std::uint32_t num_qubits) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot Initialize a moved-from CUDA budgeted backend");
  }
  impl_->Initialize(num_qubits);
}

void CudaBudgetedBlockSparseBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot ImportState on a moved-from CUDA budgeted backend");
  }
  impl_->ImportState(state);
}

void CudaBudgetedBlockSparseBackend::ApplyGate(const Gate& gate) {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot ApplyGate on a moved-from CUDA budgeted backend");
  }
  impl_->ApplyGate(gate);
}

void CudaBudgetedBlockSparseBackend::Finalize() {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot Finalize a moved-from CUDA budgeted backend");
  }
  impl_->Finalize();
}

std::complex<double> CudaBudgetedBlockSparseBackend::Amplitude(
    std::uint64_t index) const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot observe a moved-from CUDA budgeted backend");
  }
  return impl_->Amplitude(index);
}

std::vector<std::complex<double>>
CudaBudgetedBlockSparseBackend::ExportState() const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot export a moved-from CUDA budgeted backend");
  }
  return impl_->ExportState();
}

std::vector<std::uint64_t>
CudaBudgetedBlockSparseBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "cannot sample a moved-from CUDA budgeted backend");
  }
  return impl_->Sample(count, seed);
}

const BackendStats&
CudaBudgetedBlockSparseBackend::stats() const noexcept {
  static const BackendStats kMovedFromStats{};
  return impl_ == nullptr ? kMovedFromStats : impl_->stats();
}

const AccuracyLedger&
CudaBudgetedBlockSparseBackend::ledger() const noexcept {
  static const AccuracyLedger kMovedFromLedger(
      MakeAccuracyContract(AccuracyContractId::kExact));
  return impl_ == nullptr ? kMovedFromLedger : impl_->ledger();
}

const AccuracyLedger*
CudaBudgetedBlockSparseBackend::shadow_ledger() const noexcept {
  return impl_ == nullptr ? nullptr : impl_->shadow_ledger();
}

const std::vector<ApproximationSelectionWitness>&
CudaBudgetedBlockSparseBackend::
    approximation_selection_witnesses() const noexcept {
  static const std::vector<ApproximationSelectionWitness> kEmpty;
  return impl_ == nullptr
             ? kEmpty
             : impl_->approximation_selection_witnesses();
}

const std::vector<ApproximationSelectionWitness>&
CudaBudgetedBlockSparseBackend::
    approximation_shadow_selection_witnesses() const noexcept {
  static const std::vector<ApproximationSelectionWitness> kEmpty;
  return impl_ == nullptr
             ? kEmpty
             : impl_->approximation_shadow_selection_witnesses();
}

bool CudaBudgetedBlockSparseBackend::
    approximation_selection_witness_enabled() const noexcept {
  return impl_ != nullptr &&
         impl_->approximation_selection_witness_enabled();
}

bool CudaBudgetedBlockSparseBackend::
    approximation_selection_witnesses_valid() const noexcept {
  return impl_ != nullptr &&
         impl_->approximation_selection_witnesses_valid();
}

const CudaBudgetedPruningCounters&
CudaBudgetedBlockSparseBackend::pruning_counters() const noexcept {
  static const CudaBudgetedPruningCounters kMovedFromCounters{};
  return impl_ == nullptr ? kMovedFromCounters : impl_->counters();
}

std::uint64_t
CudaBudgetedBlockSparseBackend::active_block_count() const noexcept {
  return impl_ == nullptr ? 0U : impl_->active_blocks();
}

std::uint64_t
CudaBudgetedBlockSparseBackend::logical_block_count() const noexcept {
  return impl_ == nullptr ? 0U : impl_->logical_blocks();
}

std::uint64_t
CudaBudgetedBlockSparseBackend::block_size() const noexcept {
  return impl_ == nullptr ? 0U : impl_->block_size();
}

}  // namespace sparseq
