#include "sparseq/cuda_sorted_sparse_inverse.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <exception>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::CudaSortedSparseInverseIndex;
using sparseq::CudaSortedSparseInverseBuildPath;

int failures = 0;

class DeviceIds final {
 public:
  explicit DeviceIds(std::span<const std::uint64_t> host) {
    if (host.empty()) {
      return;
    }
    const cudaError_t allocation_status =
        cudaMalloc(reinterpret_cast<void**>(&data_),
                   host.size_bytes());
    if (allocation_status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMalloc failed: ") +
                               cudaGetErrorString(allocation_status));
    }
    const cudaError_t copy_status =
        cudaMemcpy(data_, host.data(), host.size_bytes(),
                   cudaMemcpyHostToDevice);
    if (copy_status != cudaSuccess) {
      static_cast<void>(cudaFree(data_));
      data_ = nullptr;
      throw std::runtime_error(std::string("cudaMemcpy failed: ") +
                               cudaGetErrorString(copy_status));
    }
  }

  ~DeviceIds() {
    if (data_ != nullptr) {
      static_cast<void>(cudaFree(data_));
    }
  }

  DeviceIds(const DeviceIds&) = delete;
  DeviceIds& operator=(const DeviceIds&) = delete;

  [[nodiscard]] const std::uint64_t* data() const noexcept { return data_; }

 private:
  std::uint64_t* data_{nullptr};
};

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " + error.what() + ')');
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

void CheckVector(const std::vector<std::uint64_t>& actual,
                 const std::vector<std::uint64_t>& expected,
                 const std::string& message) {
  Check(actual == expected, message);
}

void TestEmptyAndSingleton() {
  CudaSortedSparseInverseIndex index;
  index.Build({}, 0U);
  Check(index.empty(), "A=0 index is empty");
  Check(index.size() == 0U, "A=0 index reports zero size");
  Check(index.logical_block_count() == 0U,
        "A=0 index preserves zero logical universe");
  Check(index.allocated_bytes() == 0U,
        "A=0 index reports no persistent device bytes");
  Check(index.build_peak_allocated_bytes() == 0U &&
            index.build_transient_allocated_bytes() == 0U,
        "A=0 index allocates no build workspace");
  Check(index.Lookup(0U) == CudaSortedSparseInverseIndex::kMissingSlot,
        "A=0 lookup misses");
  Check(index.device_view().size == 0U, "A=0 device view is empty");

  const std::vector<std::uint64_t> singleton{7U};
  index.Build(singleton, 16U);
  Check(!index.empty(), "A=1 index is nonempty");
  Check(index.size() == 1U, "A=1 index reports one element");
  Check(index.logical_block_count() == 16U,
        "A=1 index records logical universe");
  Check(index.allocated_bytes() == 2U * sizeof(std::uint64_t),
        "A=1 index reports exactly two persistent uint64 arrays");
  Check(index.build_peak_allocated_bytes() >=
            index.allocated_bytes() + 2U * sizeof(std::uint64_t) +
                sizeof(unsigned int) &&
            index.build_transient_allocated_bytes() >=
                2U * sizeof(std::uint64_t) + sizeof(unsigned int),
        "A=1 build peak includes unsorted radix inputs and validation word");
  Check(index.Lookup(7U) == 0U, "A=1 hit returns physical slot zero");
  Check(index.Lookup(6U) == CudaSortedSparseInverseIndex::kMissingSlot,
        "A=1 lower miss");
  Check(index.Lookup(16U) == CudaSortedSparseInverseIndex::kMissingSlot,
        "query outside universe is a miss");
  CheckVector(index.ExportLogicalBlockIds(), {7U},
              "A=1 sorted logical export");
  CheckVector(index.ExportPhysicalSlots(), {0U},
              "A=1 physical export");
}

void TestLargeLogicalUniverseHasActiveOnlyFootprint() {
  // q=62 and block_bits=12 imply L=2^50 logical blocks.  Constructing this
  // A=1 index must allocate only the two one-entry persistent arrays; any
  // hidden O(L) directory would require multiple pebibytes and fail here.
  constexpr std::uint64_t kLogicalBlockCount = UINT64_C(1) << 50U;
  constexpr std::uint64_t kHighLogicalId = kLogicalBlockCount - 1U;
  const std::vector<std::uint64_t> logical{kHighLogicalId};

  CudaSortedSparseInverseIndex index;
  index.Build(logical, kLogicalBlockCount);
  Check(index.size() == 1U,
        "q62/b12 analogue keeps index cardinality at A=1");
  Check(index.device_view().size == 1U,
        "q62/b12 device view contains only the active ID");
  Check(index.logical_block_count() == kLogicalBlockCount,
        "q62/b12 analogue records L without allocating L entries");
  Check(index.allocated_bytes() == 2U * sizeof(std::uint64_t),
        "q62/b12 analogue persistent footprint is independent of L");
  Check(index.build_peak_allocated_bytes() < (UINT64_C(1) << 20U),
        "q62/b12 analogue build workspace is active-cardinality bounded");
  Check(index.Lookup(kHighLogicalId) == 0U,
        "high logical ID maps to its physical slot");
  Check(index.Lookup(kHighLogicalId - 1U) ==
            CudaSortedSparseInverseIndex::kMissingSlot,
        "adjacent high logical ID misses");
  CheckVector(index.ExportLogicalBlockIds(), {kHighLogicalId},
              "q62/b12 analogue exports one logical ID");
  CheckVector(index.ExportPhysicalSlots(), {0U},
              "q62/b12 analogue exports one physical slot");
}

void TestDeterministicLayoutAndLookup() {
  CudaSortedSparseInverseIndex index;
  const std::vector<std::uint64_t> logical{9U, 1U, 7U, 3U};
  index.Build(logical, 12U);

  CheckVector(index.ExportLogicalBlockIds(), {1U, 3U, 7U, 9U},
              "logical IDs have deterministic ascending layout");
  CheckVector(index.ExportPhysicalSlots(), {1U, 3U, 2U, 0U},
              "sorted layout preserves physical-slot mapping");
  Check(index.device_view().logical_block_ids != nullptr,
        "nonempty view exposes sorted logical IDs");
  Check(index.device_view().physical_slots != nullptr,
        "nonempty view exposes physical slots");
  Check(index.device_view().size == logical.size(),
        "nonempty view reports active count");

  const std::vector<std::uint64_t> queries{0U, 1U, 2U, 3U, 7U, 9U, 11U};
  CheckVector(
      index.Lookup(queries),
      {CudaSortedSparseInverseIndex::kMissingSlot, 1U,
       CudaSortedSparseInverseIndex::kMissingSlot, 3U, 2U, 0U,
       CudaSortedSparseInverseIndex::kMissingSlot},
      "batched binary search distinguishes hits and misses");

  const auto first_logical = index.ExportLogicalBlockIds();
  const auto first_slots = index.ExportPhysicalSlots();
  index.Build(logical, 12U);
  CheckVector(index.ExportLogicalBlockIds(), first_logical,
              "repeat build has identical logical layout");
  CheckVector(index.ExportPhysicalSlots(), first_slots,
              "repeat build has identical slot layout");
}

void TestPhysicalPermutations() {
  CudaSortedSparseInverseIndex index;
  const std::vector<std::uint64_t> first{2U, 8U, 5U, 1U};
  index.Build(first, 10U);
  CheckVector(index.ExportLogicalBlockIds(), {1U, 2U, 5U, 8U},
              "first permutation canonicalizes logical layout");
  CheckVector(index.ExportPhysicalSlots(), {3U, 0U, 2U, 1U},
              "first permutation retains slot identities");

  const std::vector<std::uint64_t> second{5U, 1U, 2U, 8U};
  index.Build(second, 10U);
  CheckVector(index.ExportLogicalBlockIds(), {1U, 2U, 5U, 8U},
              "second permutation has same logical layout");
  CheckVector(index.ExportPhysicalSlots(), {1U, 2U, 0U, 3U},
              "second permutation retains its slot identities");
  CheckVector(index.Lookup(std::vector<std::uint64_t>{1U, 2U, 5U, 8U}),
              {1U, 2U, 0U, 3U},
              "permuted physical slots are queryable");
}

void TestValidationRollback() {
  CudaSortedSparseInverseIndex index;
  const std::vector<std::uint64_t> committed{6U, 2U, 9U};
  index.Build(committed, 12U);
  const auto expected_logical = index.ExportLogicalBlockIds();
  const auto expected_slots = index.ExportPhysicalSlots();

  const std::vector<std::uint64_t> duplicate{4U, 1U, 4U};
  CheckThrows<std::invalid_argument>(
      [&] { index.Build(duplicate, 12U); },
      "duplicate logical IDs are rejected");
  CheckVector(index.ExportLogicalBlockIds(), expected_logical,
              "duplicate rejection preserves committed logical layout");
  CheckVector(index.ExportPhysicalSlots(), expected_slots,
              "duplicate rejection preserves committed slot layout");

  const std::vector<std::uint64_t> out_of_range{0U, 12U};
  CheckThrows<std::invalid_argument>(
      [&] { index.Build(out_of_range, 12U); },
      "logical ID equal to universe size is rejected");
  CheckVector(index.ExportLogicalBlockIds(), expected_logical,
              "range rejection preserves committed logical layout");
  CheckVector(index.ExportPhysicalSlots(), expected_slots,
              "range rejection preserves committed slot layout");

  CheckThrows<std::invalid_argument>(
      [&] { index.BuildFromDevice(nullptr, 1U, 12U); },
      "nonempty null device source is rejected");
  CheckVector(index.ExportLogicalBlockIds(), expected_logical,
              "null-source rejection preserves committed index");

  bool allocation_sweep_reached_success = false;
  for (std::int64_t countdown = 0; countdown < 16; ++countdown) {
    CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
        countdown);
    try {
      index.Build(std::vector<std::uint64_t>{1U, 3U}, 12U);
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      allocation_sweep_reached_success = true;
      break;
    } catch (const std::bad_alloc&) {
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      CheckVector(
          index.ExportLogicalBlockIds(), expected_logical,
          "each injected allocation failure preserves logical layout");
      CheckVector(index.ExportPhysicalSlots(), expected_slots,
                  "each injected allocation failure preserves slot layout");
    } catch (...) {
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      throw;
    }
  }
  Check(allocation_sweep_reached_success,
        "allocation failure sweep reaches a successful transaction");
  CheckVector(index.ExportLogicalBlockIds(), {1U, 3U},
              "successful transaction commits after allocation sweep");
  CheckVector(index.ExportPhysicalSlots(), {0U, 1U},
              "successful transaction commits matching physical slots");

  CheckThrows<std::invalid_argument>(
      [] {
        CudaSortedSparseInverseIndex::
            SetAllocationFailureCountdownForTesting(-2);
      },
      "invalid allocation failure countdown is rejected");
  CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(-1);
}

void TestDeviceBuild() {
  const std::vector<std::uint64_t> logical{10U, 0U, 4U, 6U};
  const DeviceIds device_logical(logical);
  CudaSortedSparseInverseIndex index;
  index.BuildFromDevice(device_logical.data(),
                        static_cast<std::uint64_t>(logical.size()), 16U);
  Check(index.build_path() ==
            CudaSortedSparseInverseBuildPath::kRadixSort,
        "generic device build reports radix-sort publication");
  CheckVector(index.ExportLogicalBlockIds(), {0U, 4U, 6U, 10U},
              "device build sorts IDs");
  CheckVector(index.ExportPhysicalSlots(), {1U, 2U, 3U, 0U},
              "device build preserves physical slots");
}

void TestValidatedSortedDeviceBuild() {
  const std::vector<std::uint64_t> logical{0U, 4U, 6U, 10U};
  const DeviceIds device_logical(logical);

  CudaSortedSparseInverseIndex generic;
  generic.BuildFromDevice(device_logical.data(),
                          static_cast<std::uint64_t>(logical.size()), 16U);
  CudaSortedSparseInverseIndex sorted;
  sorted.BuildFromSortedDevice(
      device_logical.data(), static_cast<std::uint64_t>(logical.size()), 16U);

  Check(sorted.build_path() ==
            CudaSortedSparseInverseBuildPath::kValidatedSorted,
        "validated sorted device build reports its publication path");
  CheckVector(sorted.ExportLogicalBlockIds(), logical,
              "validated sorted build preserves canonical logical order");
  CheckVector(sorted.ExportPhysicalSlots(), {0U, 1U, 2U, 3U},
              "validated sorted build publishes identity physical slots");
  CheckVector(sorted.Lookup(logical), {0U, 1U, 2U, 3U},
              "validated sorted build remains queryable");
  Check(sorted.build_peak_allocated_bytes() <
            generic.build_peak_allocated_bytes(),
        "validated sorted build has a lower construction peak than radix");

  const auto expected_logical = sorted.ExportLogicalBlockIds();
  const auto expected_slots = sorted.ExportPhysicalSlots();
  const std::vector<std::uint64_t> descending{1U, 8U, 4U};
  const DeviceIds device_descending(descending);
  CheckThrows<std::invalid_argument>(
      [&] {
        sorted.BuildFromSortedDevice(
            device_descending.data(),
            static_cast<std::uint64_t>(descending.size()), 16U);
      },
      "validated sorted build rejects descending input");
  CheckVector(sorted.ExportLogicalBlockIds(), expected_logical,
              "descending rejection preserves committed logical layout");
  CheckVector(sorted.ExportPhysicalSlots(), expected_slots,
              "descending rejection preserves committed slot layout");

  const std::vector<std::uint64_t> duplicate{1U, 4U, 4U};
  const DeviceIds device_duplicate(duplicate);
  CheckThrows<std::invalid_argument>(
      [&] {
        sorted.BuildFromSortedDevice(
            device_duplicate.data(),
            static_cast<std::uint64_t>(duplicate.size()), 16U);
      },
      "validated sorted build rejects duplicate input");
  const std::vector<std::uint64_t> out_of_range{1U, 16U};
  const DeviceIds device_out_of_range(out_of_range);
  CheckThrows<std::invalid_argument>(
      [&] {
        sorted.BuildFromSortedDevice(
            device_out_of_range.data(),
            static_cast<std::uint64_t>(out_of_range.size()), 16U);
      },
      "validated sorted build rejects out-of-range input");
  CheckThrows<std::invalid_argument>(
      [&] { sorted.BuildFromSortedDevice(nullptr, 1U, 16U); },
      "validated sorted build rejects a nonempty null source");
  CheckVector(sorted.ExportLogicalBlockIds(), expected_logical,
              "all sorted-input validation failures preserve publication");
  Check(sorted.build_path() ==
            CudaSortedSparseInverseBuildPath::kValidatedSorted,
        "failed sorted build preserves prior publication-path evidence");

  const std::vector<std::uint64_t> replacement{2U, 9U};
  const DeviceIds device_replacement(replacement);
  bool allocation_sweep_reached_success = false;
  for (std::int64_t countdown = 0; countdown < 8; ++countdown) {
    CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
        countdown);
    try {
      sorted.BuildFromSortedDevice(
          device_replacement.data(),
          static_cast<std::uint64_t>(replacement.size()), 16U);
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      allocation_sweep_reached_success = true;
      break;
    } catch (const std::bad_alloc&) {
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      CheckVector(sorted.ExportLogicalBlockIds(), expected_logical,
                  "sorted-path allocation failure rolls back logical IDs");
      CheckVector(sorted.ExportPhysicalSlots(), expected_slots,
                  "sorted-path allocation failure rolls back slots");
    } catch (...) {
      CudaSortedSparseInverseIndex::SetAllocationFailureCountdownForTesting(
          -1);
      throw;
    }
  }
  Check(allocation_sweep_reached_success,
        "sorted-path allocation sweep reaches successful publication");
  CheckVector(sorted.ExportLogicalBlockIds(), replacement,
              "successful sorted transaction commits after failure sweep");
  CheckVector(sorted.ExportPhysicalSlots(), {0U, 1U},
              "successful sorted transaction retains identity slots");
}

void TestValidatedSortedLargeLogicalUniverse() {
  constexpr std::uint64_t kLogicalBlockCount = UINT64_C(1) << 50U;
  constexpr std::uint64_t kHighLogicalId = kLogicalBlockCount - 1U;
  const std::vector<std::uint64_t> logical{kHighLogicalId};
  const DeviceIds device_logical(logical);

  CudaSortedSparseInverseIndex index;
  index.BuildFromSortedDevice(device_logical.data(), 1U,
                              kLogicalBlockCount);
  Check(index.build_path() ==
            CudaSortedSparseInverseBuildPath::kValidatedSorted,
        "q62/b12 analogue uses validated sorted publication");
  Check(index.build_peak_allocated_bytes() < (UINT64_C(1) << 20U),
        "q62/b12 sorted publication remains active-cardinality bounded");
  Check(index.Lookup(kHighLogicalId) == 0U,
        "q62/b12 sorted publication maps the high logical ID");
}

}  // namespace

int main() {
  try {
    TestEmptyAndSingleton();
    TestLargeLogicalUniverseHasActiveOnlyFootprint();
    TestDeterministicLayoutAndLookup();
    TestPhysicalPermutations();
    TestValidationRollback();
    TestDeviceBuild();
    TestValidatedSortedDeviceBuild();
    TestValidatedSortedLargeLogicalUniverse();
  } catch (const std::exception& error) {
    std::cerr << "UNCAUGHT: " << error.what() << '\n';
    return 2;
  }

  if (failures != 0) {
    std::cerr << failures << " CUDA sorted sparse inverse test(s) failed\n";
    return 1;
  }
  std::cout << "CUDA sorted sparse inverse tests passed\n";
  return 0;
}
