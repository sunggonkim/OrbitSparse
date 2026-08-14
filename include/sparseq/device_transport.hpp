#pragma once

#include <cstdint>

namespace sparseq::distributed {

enum class TransportMode { kOfflineCpu, kCoalescedCudaAwareMpi, kWordFallback };

struct TransportContract {
  TransportMode mode{TransportMode::kOfflineCpu};
  std::uint64_t descriptor_bytes{0U};
  std::uint64_t payload_bytes{0U};
  std::uint64_t message_count{0U};
  bool full_state_gather{false};

  [[nodiscard]] bool ClaimEligible() const noexcept {
    return mode == TransportMode::kCoalescedCudaAwareMpi &&
           !full_state_gather;
  }
};

}  // namespace sparseq::distributed
