#include "sparseq/sharded_support_directory.hpp"

#include <algorithm>
#include <stdexcept>

namespace sparseq::distributed {

bool BlockDescriptor::operator==(const BlockDescriptor& rhs) const noexcept {
  return block_id == rhs.block_id && owner_rank == rhs.owner_rank &&
         payload_bytes == rhs.payload_bytes &&
         payload_digest == rhs.payload_digest && generation == rhs.generation;
}

ShardedSupportDirectory::ShardedSupportDirectory(std::uint32_t ranks,
                                                 std::uint64_t logical_blocks)
    : ranks_(ranks), logical_blocks_(logical_blocks) {
  if (ranks_ == 0U || logical_blocks_ == 0U) {
    throw std::invalid_argument("directory requires non-empty rank/block domain");
  }
}

std::uint32_t ShardedSupportDirectory::Owner(std::uint64_t block_id) const {
  return OwnerForBlock(block_id, logical_blocks_, ranks_);
}

void ShardedSupportDirectory::ValidateOwnerStream(
    const Generation& generation, std::uint32_t owner_rank,
    const std::vector<BlockDescriptor>& stream) const {
  if (owner_rank >= ranks_) throw std::invalid_argument("owner rank out of range");
  std::uint64_t previous = 0U;
  bool first = true;
  for (const BlockDescriptor& descriptor : stream) {
    if (descriptor.generation != generation) {
      throw std::invalid_argument("descriptor generation is stale");
    }
    if (descriptor.owner_rank != owner_rank || Owner(descriptor.block_id) != owner_rank) {
      throw std::invalid_argument("descriptor has the wrong owner");
    }
    if (!first && descriptor.block_id <= previous) {
      throw std::invalid_argument("owner descriptor stream is not sorted unique");
    }
    if (descriptor.payload_digest.empty()) {
      throw std::invalid_argument("descriptor digest is empty");
    }
    previous = descriptor.block_id;
    first = false;
  }
}

void ShardedSupportDirectory::Publish(
    const Generation& generation, const std::vector<BlockDescriptor>& descriptors) {
  const std::vector<BlockDescriptor> ordered = descriptors;
  std::vector<std::vector<BlockDescriptor>> by_owner(ranks_);
  for (const BlockDescriptor& descriptor : ordered) {
    if (descriptor.owner_rank >= ranks_) {
      throw std::invalid_argument("descriptor owner is out of range");
    }
    by_owner[descriptor.owner_rank].push_back(descriptor);
  }
  for (std::uint32_t owner = 0U; owner < ranks_; ++owner) {
    ValidateOwnerStream(generation, owner, by_owner[owner]);
  }
  std::vector<BlockDescriptor> sorted = ordered;
  std::sort(sorted.begin(), sorted.end(),
            [](const BlockDescriptor& lhs, const BlockDescriptor& rhs) {
              return lhs.block_id < rhs.block_id;
            });
  for (std::size_t index = 1U; index < sorted.size(); ++index) {
    if (sorted[index - 1U].block_id == sorted[index].block_id) {
      throw std::invalid_argument("duplicate committed block descriptor");
    }
  }
  generation_ = generation;
  descriptors_ = std::move(sorted);
}

}  // namespace sparseq::distributed
