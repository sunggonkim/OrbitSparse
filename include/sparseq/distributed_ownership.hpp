#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sparseq::distributed {

// Overflow-safe contiguous ownership for logical block IDs. The interval is
// [rank * logical_blocks / ranks, (rank + 1) * logical_blocks / ranks).
[[nodiscard]] inline std::uint32_t OwnerForBlock(
    std::uint64_t block_id, std::uint64_t logical_blocks,
    std::uint32_t ranks) {
  if (ranks == 0U || logical_blocks == 0U || block_id >= logical_blocks) {
    throw std::invalid_argument("invalid block ownership domain");
  }
  // Compute exact floor-partition boundaries without multiplying the block ID
  // by the rank count. The remainder is distributed over the final intervals.
  for (std::uint32_t rank = 0U; rank < ranks; ++rank) {
    const std::uint64_t begin =
        logical_blocks / ranks * rank + logical_blocks % ranks * rank / ranks;
    const std::uint64_t end =
        logical_blocks / ranks * (static_cast<std::uint64_t>(rank) + 1U) +
        logical_blocks % ranks * (static_cast<std::uint64_t>(rank) + 1U) /
            ranks;
    if (block_id >= begin && block_id < end) {
      return rank;
    }
  }
  // The final interval must contain the final logical block.
  if (block_id == logical_blocks - 1U) {
    return ranks - 1U;
  }
  throw std::logic_error("block ownership mapping failed");
}

[[nodiscard]] inline std::uint64_t LogicalBlockCount(
    std::uint32_t qubits, std::uint32_t block_bits) {
  if (block_bits > qubits || qubits >= 63U) {
    throw std::invalid_argument("invalid qubit/block geometry");
  }
  return std::uint64_t{1} << (qubits - block_bits);
}

}  // namespace sparseq::distributed
