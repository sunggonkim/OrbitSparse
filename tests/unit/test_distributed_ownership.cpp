#include "sparseq/distributed_ownership.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

int main() {
  using sparseq::distributed::OwnerForBlock;
  for (std::uint32_t ranks = 1U; ranks <= 16U; ++ranks) {
    constexpr std::uint64_t blocks = 257U;
    for (std::uint64_t block = 0U; block < blocks; ++block) {
      const std::uint32_t owner = OwnerForBlock(block, blocks, ranks);
      Require(owner < ranks, "owner outside rank range");
      if (block > 0U) {
        const std::uint32_t previous = OwnerForBlock(block - 1U, blocks, ranks);
        Require(owner >= previous, "ownership intervals are not monotonic");
      }
    }
  }
  bool rejected = false;
  try {
    (void)OwnerForBlock(0U, 0U, 1U);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "zero logical block domain was accepted");
  rejected = false;
  try {
    (void)OwnerForBlock(3U, 3U, 2U);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "out-of-range block was accepted");
  return 0;
}
