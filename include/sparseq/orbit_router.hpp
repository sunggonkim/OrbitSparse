#pragma once

#include "sparseq/distributed_epoch.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sparseq::distributed {

struct OrbitMember {
  std::uint64_t block_id{0U};
  std::uint32_t owner_rank{0U};
  std::uint64_t payload_bytes{0U};
  bool present{false};
};

struct OrbitSpec {
  std::uint64_t orbit_id{0U};
  Generation generation;
  std::vector<OrbitMember> members;
};

struct RoutePlan {
  std::uint64_t orbit_id{0U};
  Generation generation;
  std::uint32_t executor_rank{0U};
  std::vector<OrbitMember> present_inputs;
  std::uint64_t projected_input_bytes{0U};
  std::uint64_t projected_output_bytes{0U};
  std::string digest;
};

class OrbitRouter {
 public:
  explicit OrbitRouter(std::uint32_t ranks) : ranks_(ranks) {}

  [[nodiscard]] RoutePlan Plan(const OrbitSpec& orbit,
                               const std::vector<std::uint64_t>&
                                   reserved_output_bytes) const;

 private:
  std::uint32_t ranks_;
};

}  // namespace sparseq::distributed
