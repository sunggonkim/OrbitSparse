#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace sparseq::distributed {

struct Generation {
  std::string state_uuid;
  std::uint64_t semantic{0U};
  std::uint64_t support{0U};
  std::uint64_t owner{0U};
  std::uint64_t layout{0U};

  [[nodiscard]] bool operator==(const Generation& rhs) const noexcept;
  [[nodiscard]] bool operator!=(const Generation& rhs) const noexcept {
    return !(*this == rhs);
  }
};

struct EpochContract {
  Generation generation;
  std::uint64_t gate_sequence{0U};
  std::string precision;
  std::string output_contract_digest;
};

class DistributedEpoch {
 public:
  static DistributedEpoch Begin(EpochContract contract);

  [[nodiscard]] const EpochContract& contract() const noexcept {
    return contract_;
  }
  [[nodiscard]] std::string Digest() const;
  void ValidatePeer(const EpochContract& peer) const;

 private:
  explicit DistributedEpoch(EpochContract contract)
      : contract_(std::move(contract)) {}
  EpochContract contract_;
};

}  // namespace sparseq::distributed
