#pragma once

#include "sparseq/distributed_epoch.hpp"
#include "sparseq/distributed_ownership.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sparseq::distributed {

struct BlockDescriptor {
  std::uint64_t block_id{0U};
  std::uint32_t owner_rank{0U};
  std::uint64_t payload_bytes{0U};
  std::string payload_digest;
  Generation generation;

  [[nodiscard]] bool operator==(const BlockDescriptor& rhs) const noexcept;
};

class ShardedSupportDirectory {
 public:
  ShardedSupportDirectory(std::uint32_t ranks, std::uint64_t logical_blocks);

  [[nodiscard]] std::uint32_t Owner(std::uint64_t block_id) const;
  [[nodiscard]] std::uint32_t ranks() const noexcept { return ranks_; }
  [[nodiscard]] std::uint64_t logical_blocks() const noexcept {
    return logical_blocks_;
  }

  // Validate one owner's exhaustive sorted present-ID stream.  An absent
  // block is never certified by a sketch; it is absent only after every owner
  // stream for the same generation has passed this check.
  void ValidateOwnerStream(const Generation& generation,
                           std::uint32_t owner_rank,
                           const std::vector<BlockDescriptor>& stream) const;

  void Publish(const Generation& generation,
               const std::vector<BlockDescriptor>& descriptors);
  [[nodiscard]] const Generation& generation() const noexcept {
    return generation_;
  }
  [[nodiscard]] const std::vector<BlockDescriptor>& descriptors() const noexcept {
    return descriptors_;
  }

 private:
  std::uint32_t ranks_;
  std::uint64_t logical_blocks_;
  Generation generation_;
  std::vector<BlockDescriptor> descriptors_;
};

}  // namespace sparseq::distributed
