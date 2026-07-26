#include "sparseq/cuda_sorted_sparse_inverse.hpp"

#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

constexpr unsigned int kThreadsPerBlock = 256U;
constexpr unsigned int kMaximumGridBlocks = 65535U;
constexpr unsigned int kOutOfRangeError = 1U;
constexpr unsigned int kDuplicateError = 2U;
constexpr unsigned int kDescendingOrderError = 4U;

std::atomic<std::int64_t> allocation_failure_countdown{-1};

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

#define SPARSEQ_CUDA_CHECK(expression) \
  CheckCuda((expression), #expression, __FILE__, __LINE__)

[[nodiscard]] std::size_t CheckedElementCount(std::uint64_t count,
                                              std::size_t element_size) {
  const auto maximum = std::numeric_limits<std::size_t>::max() / element_size;
  if (count > static_cast<std::uint64_t>(maximum)) {
    throw std::length_error("sparse inverse allocation is not representable");
  }
  return static_cast<std::size_t>(count);
}

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t left,
                                       std::uint64_t right) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw std::overflow_error("sparse inverse byte count overflow");
  }
  return left + right;
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::uint64_t count) { Allocate(count); }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0U)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        static_cast<void>(cudaFree(data_));
      }
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0U);
    }
    return *this;
  }

  void Allocate(std::uint64_t count) {
    DeviceBuffer replacement;
    if (count != 0U) {
      const std::size_t converted = CheckedElementCount(count, sizeof(T));
      MaybeFailDeviceAllocationForTesting();
      SPARSEQ_CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void**>(&replacement.data_),
          converted * sizeof(T)));
      replacement.size_ = converted;
    }
    *this = std::move(replacement);
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::uint64_t bytes() const noexcept {
    constexpr std::uint64_t kElementBytes = sizeof(T);
    if (size_ > std::numeric_limits<std::uint64_t>::max() / kElementBytes) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    return static_cast<std::uint64_t>(size_) * kElementBytes;
  }

 private:
  T* data_{nullptr};
  std::size_t size_{0U};
};

[[nodiscard]] unsigned int GridBlocks(std::uint64_t item_count) {
  if (item_count == 0U) {
    return 0U;
  }
  const std::uint64_t blocks =
      1U + (item_count - 1U) / kThreadsPerBlock;
  return static_cast<unsigned int>(
      std::min<std::uint64_t>(blocks, kMaximumGridBlocks));
}

__global__ void InitializePhysicalSlotsKernel(std::uint64_t* physical_slots,
                                              std::uint64_t size) {
  const std::uint64_t start =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = start; index < size; index += stride) {
    physical_slots[index] = index;
  }
}

__global__ void ValidateSortedIndexKernel(
    const std::uint64_t* logical_block_ids, std::uint64_t size,
    std::uint64_t logical_block_count, unsigned int* errors) {
  const std::uint64_t start =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = start; index < size; index += stride) {
    unsigned int local_errors = 0U;
    if (logical_block_ids[index] >= logical_block_count) {
      local_errors |= kOutOfRangeError;
    }
    if (index != 0U &&
        logical_block_ids[index - 1U] == logical_block_ids[index]) {
      local_errors |= kDuplicateError;
    }
    if (index != 0U &&
        logical_block_ids[index - 1U] > logical_block_ids[index]) {
      local_errors |= kDescendingOrderError;
    }
    if (local_errors != 0U) {
      atomicOr(errors, local_errors);
    }
  }
}

__device__ std::uint64_t LookupSorted(
    const std::uint64_t* logical_block_ids,
    const std::uint64_t* physical_slots, std::uint64_t size,
    std::uint64_t query) {
  std::uint64_t begin = 0U;
  std::uint64_t end = size;
  while (begin < end) {
    const std::uint64_t middle = begin + (end - begin) / 2U;
    const std::uint64_t candidate = logical_block_ids[middle];
    if (candidate < query) {
      begin = middle + 1U;
    } else {
      end = middle;
    }
  }
  if (begin < size && logical_block_ids[begin] == query) {
    return physical_slots[begin];
  }
  return CudaSortedSparseInverseIndex::kMissingSlot;
}

__global__ void LookupSortedIndexKernel(
    const std::uint64_t* logical_block_ids,
    const std::uint64_t* physical_slots, std::uint64_t size,
    const std::uint64_t* queries, std::uint64_t query_count,
    std::uint64_t* results) {
  const std::uint64_t start =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = start; index < query_count; index += stride) {
    results[index] = LookupSorted(logical_block_ids, physical_slots, size,
                                  queries[index]);
  }
}

enum class CopyKind : std::uint8_t {
  kHost,
  kDevice,
};

enum class InputOrder : std::uint8_t {
  kUnspecified,
  kStrictlyIncreasing,
};

}  // namespace

class CudaSortedSparseInverseIndex::Impl {
 public:
  static std::unique_ptr<Impl> Build(
      const std::uint64_t* logical_block_ids, std::uint64_t active_blocks,
      std::uint64_t logical_block_count, CopyKind copy_kind,
      InputOrder input_order) {
    if (active_blocks != 0U && logical_block_ids == nullptr) {
      throw std::invalid_argument(
          "non-empty sparse inverse source must not be null");
    }
    // CUDA 13's CUB radix-sort API is templated on NumItemsT, so retaining
    // uint64_t here avoids the historical INT_MAX narrowing limit.  Device
    // allocations and host byte counts are nevertheless size_t-addressed.
    static_cast<void>(
        CheckedElementCount(active_blocks, sizeof(std::uint64_t)));

    auto candidate = std::make_unique<Impl>();
    candidate->logical_block_count_ = logical_block_count;
    candidate->size_ = active_blocks;
    candidate->build_path_ =
        input_order == InputOrder::kStrictlyIncreasing
            ? CudaSortedSparseInverseBuildPath::kValidatedSorted
            : CudaSortedSparseInverseBuildPath::kRadixSort;
    if (active_blocks == 0U) {
      return candidate;
    }

    candidate->sorted_logical_.Allocate(active_blocks);
    candidate->sorted_slots_.Allocate(active_blocks);

    const std::size_t byte_count =
        CheckedElementCount(active_blocks, sizeof(std::uint64_t)) *
        sizeof(std::uint64_t);
    const cudaMemcpyKind cuda_copy_kind =
        copy_kind == CopyKind::kHost ? cudaMemcpyHostToDevice
                                     : cudaMemcpyDeviceToDevice;
    const unsigned int blocks = GridBlocks(active_blocks);
    DeviceBuffer<unsigned int> validation_errors(1U);
    if (input_order == InputOrder::kStrictlyIncreasing) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          candidate->sorted_logical_.data(), logical_block_ids, byte_count,
          cuda_copy_kind));
      InitializePhysicalSlotsKernel<<<blocks, kThreadsPerBlock>>>(
          candidate->sorted_slots_.data(), active_blocks);
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
      candidate->build_peak_allocated_bytes_ =
          CheckedAdd(
              CheckedAdd(candidate->sorted_logical_.bytes(),
                         candidate->sorted_slots_.bytes()),
              validation_errors.bytes());
    } else {
      // Keep source and slot inputs separate from the committed outputs so a
      // failed sort or validation cannot mutate a previously published index.
      DeviceBuffer<std::uint64_t> unsorted_logical(active_blocks);
      DeviceBuffer<std::uint64_t> unsorted_slots(active_blocks);
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          unsorted_logical.data(), logical_block_ids, byte_count,
          cuda_copy_kind));
      InitializePhysicalSlotsKernel<<<blocks, kThreadsPerBlock>>>(
          unsorted_slots.data(), active_blocks);
      SPARSEQ_CUDA_CHECK(cudaGetLastError());

      std::size_t temporary_bytes = 0U;
      SPARSEQ_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
          nullptr, temporary_bytes, unsorted_logical.data(),
          candidate->sorted_logical_.data(), unsorted_slots.data(),
          candidate->sorted_slots_.data(), active_blocks));
      DeviceBuffer<std::byte> temporary(
          static_cast<std::uint64_t>(temporary_bytes));
      SPARSEQ_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
          temporary.data(), temporary_bytes, unsorted_logical.data(),
          candidate->sorted_logical_.data(), unsorted_slots.data(),
          candidate->sorted_slots_.data(), active_blocks));
      candidate->build_peak_allocated_bytes_ =
          CheckedAdd(
              CheckedAdd(candidate->sorted_logical_.bytes(),
                         candidate->sorted_slots_.bytes()),
              CheckedAdd(
                  CheckedAdd(unsorted_logical.bytes(),
                             unsorted_slots.bytes()),
                  CheckedAdd(temporary.bytes(),
                             validation_errors.bytes())));
    }
    SPARSEQ_CUDA_CHECK(cudaMemset(validation_errors.data(), 0,
                                  sizeof(unsigned int)));
    ValidateSortedIndexKernel<<<blocks, kThreadsPerBlock>>>(
        candidate->sorted_logical_.data(), active_blocks,
        logical_block_count, validation_errors.data());
    SPARSEQ_CUDA_CHECK(cudaGetLastError());

    unsigned int host_errors = 0U;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&host_errors, validation_errors.data(),
                                  sizeof(host_errors),
                                  cudaMemcpyDeviceToHost));
    if ((host_errors & (kOutOfRangeError | kDuplicateError |
                        kDescendingOrderError)) != 0U) {
      std::string message = "invalid sparse inverse IDs:";
      if ((host_errors & kOutOfRangeError) != 0U) {
        message += " out-of-range";
      }
      if ((host_errors & kDuplicateError) != 0U) {
        message += " duplicate";
      }
      if ((host_errors & kDescendingOrderError) != 0U) {
        message += " descending-order";
      }
      throw std::invalid_argument(message);
    }
    return candidate;
  }

  [[nodiscard]] std::vector<std::uint64_t> Lookup(
      std::span<const std::uint64_t> queries) const {
    if (queries.empty()) {
      return {};
    }
    std::vector<std::uint64_t> results(
        queries.size(), CudaSortedSparseInverseIndex::kMissingSlot);
    if (size_ == 0U) {
      return results;
    }

    const std::uint64_t query_count =
        static_cast<std::uint64_t>(queries.size());
    DeviceBuffer<std::uint64_t> device_queries(query_count);
    DeviceBuffer<std::uint64_t> device_results(query_count);
    const std::size_t byte_count = queries.size() * sizeof(std::uint64_t);
    SPARSEQ_CUDA_CHECK(cudaMemcpy(device_queries.data(), queries.data(),
                                  byte_count, cudaMemcpyHostToDevice));
    LookupSortedIndexKernel<<<GridBlocks(query_count), kThreadsPerBlock>>>(
        sorted_logical_.data(), sorted_slots_.data(), size_,
        device_queries.data(), query_count, device_results.data());
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    SPARSEQ_CUDA_CHECK(cudaMemcpy(results.data(), device_results.data(),
                                  byte_count, cudaMemcpyDeviceToHost));
    return results;
  }

  [[nodiscard]] std::vector<std::uint64_t> Export(
      const DeviceBuffer<std::uint64_t>& buffer) const {
    std::vector<std::uint64_t> result(
        CheckedElementCount(size_, sizeof(std::uint64_t)));
    if (size_ != 0U) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          result.data(), buffer.data(), result.size() * sizeof(std::uint64_t),
          cudaMemcpyDeviceToHost));
    }
    return result;
  }

  DeviceBuffer<std::uint64_t> sorted_logical_;
  DeviceBuffer<std::uint64_t> sorted_slots_;
  std::uint64_t size_{0U};
  std::uint64_t logical_block_count_{0U};
  std::uint64_t build_peak_allocated_bytes_{0U};
  CudaSortedSparseInverseBuildPath build_path_{
      CudaSortedSparseInverseBuildPath::kNone};
};

CudaSortedSparseInverseIndex::CudaSortedSparseInverseIndex()
    : impl_(std::make_unique<Impl>()) {}

CudaSortedSparseInverseIndex::~CudaSortedSparseInverseIndex() = default;

CudaSortedSparseInverseIndex::CudaSortedSparseInverseIndex(
    CudaSortedSparseInverseIndex&&) noexcept = default;

CudaSortedSparseInverseIndex& CudaSortedSparseInverseIndex::operator=(
    CudaSortedSparseInverseIndex&&) noexcept = default;

void CudaSortedSparseInverseIndex::Build(
    std::span<const std::uint64_t> logical_block_ids,
    std::uint64_t logical_block_count) {
  const auto active_blocks =
      static_cast<std::uint64_t>(logical_block_ids.size());
  auto candidate = Impl::Build(logical_block_ids.data(), active_blocks,
                               logical_block_count, CopyKind::kHost,
                               InputOrder::kUnspecified);
  impl_ = std::move(candidate);
}

void CudaSortedSparseInverseIndex::BuildFromDevice(
    const std::uint64_t* device_logical_block_ids,
    std::uint64_t active_blocks, std::uint64_t logical_block_count) {
  auto candidate =
      Impl::Build(device_logical_block_ids, active_blocks,
                  logical_block_count, CopyKind::kDevice,
                  InputOrder::kUnspecified);
  impl_ = std::move(candidate);
}

void CudaSortedSparseInverseIndex::BuildFromSortedDevice(
    const std::uint64_t* device_logical_block_ids,
    std::uint64_t active_blocks, std::uint64_t logical_block_count) {
  auto candidate =
      Impl::Build(device_logical_block_ids, active_blocks,
                  logical_block_count, CopyKind::kDevice,
                  InputOrder::kStrictlyIncreasing);
  impl_ = std::move(candidate);
}

std::uint64_t CudaSortedSparseInverseIndex::size() const noexcept {
  return impl_ == nullptr ? 0U : impl_->size_;
}

std::uint64_t CudaSortedSparseInverseIndex::logical_block_count()
    const noexcept {
  return impl_ == nullptr ? 0U : impl_->logical_block_count_;
}

bool CudaSortedSparseInverseIndex::empty() const noexcept {
  return size() == 0U;
}

CudaSortedSparseInverseBuildPath
CudaSortedSparseInverseIndex::build_path() const noexcept {
  return impl_ == nullptr ? CudaSortedSparseInverseBuildPath::kNone
                          : impl_->build_path_;
}

std::uint64_t CudaSortedSparseInverseIndex::allocated_bytes() const noexcept {
  constexpr std::uint64_t kBytesPerEntry =
      2U * sizeof(std::uint64_t);
  const std::uint64_t entry_count = size();
  if (entry_count >
      std::numeric_limits<std::uint64_t>::max() / kBytesPerEntry) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return entry_count * kBytesPerEntry;
}

std::uint64_t CudaSortedSparseInverseIndex::build_peak_allocated_bytes()
    const noexcept {
  return impl_ == nullptr ? 0U : impl_->build_peak_allocated_bytes_;
}

std::uint64_t CudaSortedSparseInverseIndex::build_transient_allocated_bytes()
    const noexcept {
  const std::uint64_t peak = build_peak_allocated_bytes();
  const std::uint64_t persistent = allocated_bytes();
  return peak >= persistent ? peak - persistent : 0U;
}

CudaSortedSparseInverseView CudaSortedSparseInverseIndex::device_view()
    const noexcept {
  if (impl_ == nullptr) {
    return {};
  }
  return {impl_->sorted_logical_.data(), impl_->sorted_slots_.data(),
          impl_->size_};
}

std::uint64_t CudaSortedSparseInverseIndex::Lookup(
    std::uint64_t logical_block_id) const {
  const std::array<std::uint64_t, 1U> query{logical_block_id};
  return Lookup(query).front();
}

std::vector<std::uint64_t> CudaSortedSparseInverseIndex::Lookup(
    std::span<const std::uint64_t> logical_block_ids) const {
  if (impl_ == nullptr) {
    return std::vector<std::uint64_t>(logical_block_ids.size(),
                                      kMissingSlot);
  }
  return impl_->Lookup(logical_block_ids);
}

std::vector<std::uint64_t>
CudaSortedSparseInverseIndex::ExportLogicalBlockIds() const {
  return impl_ == nullptr ? std::vector<std::uint64_t>{}
                          : impl_->Export(impl_->sorted_logical_);
}

std::vector<std::uint64_t>
CudaSortedSparseInverseIndex::ExportPhysicalSlots() const {
  return impl_ == nullptr ? std::vector<std::uint64_t>{}
                          : impl_->Export(impl_->sorted_slots_);
}

void CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
    std::int64_t allocations_before_failure) {
  if (allocations_before_failure < -1) {
    throw std::invalid_argument(
        "allocation failure countdown must be -1 or non-negative");
  }
  allocation_failure_countdown.store(allocations_before_failure,
                                     std::memory_order_relaxed);
}

}  // namespace sparseq
