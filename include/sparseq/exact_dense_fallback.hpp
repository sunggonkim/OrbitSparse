#pragma once

#include "sparseq/distributed_ownership.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sparseq::distributed {

struct DenseFallbackCapacity {
  std::uint64_t free_hbm_bytes{0U};
  std::uint64_t committed_sparse_bytes{0U};
  std::uint64_t dense_bytes{0U};
  std::uint64_t workspace_bytes{0U};
};

struct DenseFallbackPlan {
  bool ready{false};
  std::uint64_t peak_bytes{0U};
};

// A rank-local dense slice produced from the rank's authoritative sparse
// blocks.  `first_block` and `block_count` describe the deterministic
// contiguous ownership interval; no other rank's payload is materialized.
template <typename Scalar>
struct DenseFallbackSlice {
  std::uint64_t first_block{0U};
  std::uint64_t block_count{0U};
  std::uint64_t block_size{0U};
  std::vector<Scalar> payload;
};

class ExactDenseFallback {
 public:
  // The conversion is one-way and must preserve the committed sparse state
  // until this overlap preflight has passed.  This function has no side
  // effects and is therefore safe to run before a candidate allocation.
  [[nodiscard]] static DenseFallbackPlan Preflight(
      const DenseFallbackCapacity& capacity) noexcept {
    std::uint64_t peak = 0U;
    const auto add_checked = [&peak](std::uint64_t value) noexcept {
      if (value > std::numeric_limits<std::uint64_t>::max() - peak) {
        return false;
      }
      peak += value;
      return true;
    };
    if (!add_checked(capacity.committed_sparse_bytes) ||
        !add_checked(capacity.dense_bytes) ||
        !add_checked(capacity.workspace_bytes)) {
      return {false, std::numeric_limits<std::uint64_t>::max()};
    }
    return {peak <= capacity.free_hbm_bytes, peak};
  }

  // Materialize one deterministic rank-owned dense slice.  This is the
  // conversion primitive used by the eventual one-way dense fallback: it
  // rejects wrong-owner, duplicate, unsorted, or cardinality-mismatched
  // input instead of silently turning a routing bug into a valid-looking
  // dense state.  The committed sparse state is never modified.
  template <typename Scalar>
  [[nodiscard]] static DenseFallbackSlice<Scalar> MaterializeOwnedSlice(
      std::uint64_t logical_blocks, std::uint32_t ranks,
      std::uint32_t rank, std::uint64_t block_size,
      const std::vector<std::uint64_t>& block_ids,
      const std::vector<Scalar>& block_payload) {
    if (ranks == 0U || rank >= ranks || logical_blocks == 0U ||
        block_size == 0U) {
      throw std::invalid_argument("invalid dense fallback geometry");
    }
    if (block_size > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("dense fallback block size overflow");
    }
    if (block_ids.size() > std::numeric_limits<std::size_t>::max() /
                              block_size ||
        block_payload.size() != block_ids.size() * block_size) {
      throw std::invalid_argument("sparse payload cardinality mismatch");
    }

    const std::uint64_t quotient = logical_blocks / ranks;
    const std::uint64_t remainder = logical_blocks % ranks;
    const std::uint64_t first = quotient * rank + remainder * rank / ranks;
    const std::uint64_t end =
        quotient * (static_cast<std::uint64_t>(rank) + 1U) +
        remainder * (static_cast<std::uint64_t>(rank) + 1U) / ranks;
    if (end < first || end - first >
                          std::numeric_limits<std::size_t>::max() / block_size) {
      throw std::overflow_error("dense fallback slice size overflow");
    }

    DenseFallbackSlice<Scalar> result;
    result.first_block = first;
    result.block_count = end - first;
    result.block_size = block_size;
    result.payload.assign(static_cast<std::size_t>(result.block_count * block_size),
                          Scalar{});

    std::uint64_t previous = 0U;
    bool have_previous = false;
    for (std::size_t index = 0U; index < block_ids.size(); ++index) {
      const std::uint64_t block_id = block_ids[index];
      if (block_id >= logical_blocks || OwnerForBlock(block_id, logical_blocks,
                                                       ranks) != rank ||
          (have_previous && block_id <= previous)) {
        throw std::invalid_argument(
            "dense fallback block IDs are not sorted and uniquely owned");
      }
      have_previous = true;
      previous = block_id;
      const std::uint64_t local_block = block_id - first;
      const std::size_t destination =
          static_cast<std::size_t>(local_block * block_size);
      const std::size_t source = index * static_cast<std::size_t>(block_size);
      std::copy_n(block_payload.data() + source,
                  static_cast<std::size_t>(block_size),
                  result.payload.data() + destination);
    }
    return result;
  }
};

}  // namespace sparseq::distributed
