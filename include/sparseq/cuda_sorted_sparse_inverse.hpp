#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sparseq {

// The construction path is explicit so correctness tests and experiment
// evidence can distinguish an actual radix-sort build from the validated
// publication fast path.  kNone is used only by a default-constructed or
// moved-from index.
enum class CudaSortedSparseInverseBuildPath : std::uint8_t {
  kNone,
  kRadixSort,
  kValidatedSorted,
};

// Device-resident, read-only view of a deterministic sparse inverse index.
//
// Both arrays are sorted by logical_block_ids.  physical_slots[i] is the
// physical slot corresponding to logical_block_ids[i].  CUDA kernels can use
// this view for binary-search lookups without allocating an O(L) directory.
struct CudaSortedSparseInverseView {
  const std::uint64_t* logical_block_ids{nullptr};
  const std::uint64_t* physical_slots{nullptr};
  std::uint64_t size{0U};
};

// Experimental first stage of the production sparse inverse.
//
// Build is transactional: duplicate or out-of-range logical IDs, injected
// allocation failures, and CUDA failures leave the previously committed index
// intact.  The layout is deterministic because CUB stably radix-sorts logical
// IDs while physical slots retain their input positions.
//
// CudaBackend's default-off active-ID planner uses this index for partner
// lookup, generic post-gate compaction, initialization/import, and
// signed-monomial orbit telemetry. The planner-off path still owns the O(L)
// directory.
class CudaSortedSparseInverseIndex final {
 public:
  static constexpr std::uint64_t kMissingSlot = UINT64_MAX;

  CudaSortedSparseInverseIndex();
  ~CudaSortedSparseInverseIndex();

  CudaSortedSparseInverseIndex(const CudaSortedSparseInverseIndex&) = delete;
  CudaSortedSparseInverseIndex& operator=(
      const CudaSortedSparseInverseIndex&) = delete;
  CudaSortedSparseInverseIndex(CudaSortedSparseInverseIndex&&) noexcept;
  CudaSortedSparseInverseIndex& operator=(
      CudaSortedSparseInverseIndex&&) noexcept;

  // Build from physical-slot-ordered host IDs.  Element i maps to slot i.
  void Build(std::span<const std::uint64_t> logical_block_ids,
             std::uint64_t logical_block_count);

  // Build from physical-slot-ordered device IDs.  The source may be released
  // after this synchronous call returns.  Element i maps to slot i.
  void BuildFromDevice(const std::uint64_t* device_logical_block_ids,
                       std::uint64_t active_blocks,
                       std::uint64_t logical_block_count);

  // Build from physical-slot-ordered device IDs that the caller proves are
  // already in strictly increasing logical-ID order.  The proof is never
  // trusted blindly: a device validation pass rejects an out-of-range,
  // duplicate, or descending ID before publication.  The old index remains
  // committed on every allocation, CUDA, or validation failure.
  //
  // Because physical slots follow the same ascending order, this path copies
  // the IDs, initializes identity slots, and validates them without invoking
  // CUB radix sort.
  void BuildFromSortedDevice(
      const std::uint64_t* device_logical_block_ids,
      std::uint64_t active_blocks, std::uint64_t logical_block_count);

  [[nodiscard]] std::uint64_t size() const noexcept;
  [[nodiscard]] std::uint64_t logical_block_count() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  [[nodiscard]] CudaSortedSparseInverseBuildPath build_path() const noexcept;
  // Bytes retained by the published logical-ID/physical-slot arrays.
  [[nodiscard]] std::uint64_t allocated_bytes() const noexcept;
  // Peak requested device bytes owned by this index while its most recent
  // successful build was in progress.  This includes allocated_bytes(), the
  // unsorted radix-sort inputs, CUB workspace, and the validation word, but
  // excludes the caller-owned source-ID buffer and any previously published
  // index that remains live until a transactional commit.
  [[nodiscard]] std::uint64_t build_peak_allocated_bytes() const noexcept;
  [[nodiscard]] std::uint64_t build_transient_allocated_bytes() const noexcept;
  [[nodiscard]] CudaSortedSparseInverseView device_view() const noexcept;

  // Query IDs outside the logical universe are ordinary misses.
  [[nodiscard]] std::uint64_t Lookup(std::uint64_t logical_block_id) const;
  [[nodiscard]] std::vector<std::uint64_t> Lookup(
      std::span<const std::uint64_t> logical_block_ids) const;

  [[nodiscard]] std::vector<std::uint64_t> ExportLogicalBlockIds() const;
  [[nodiscard]] std::vector<std::uint64_t> ExportPhysicalSlots() const;

  // Test-only deterministic allocation failure injection.  Zero fails the
  // next non-empty allocation, a positive value fails after that many
  // successful allocations, and -1 disables injection.
  static void SetAllocationFailureCountdownForTesting(
      std::int64_t allocations_before_failure);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sparseq
