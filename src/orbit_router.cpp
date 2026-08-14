#include "sparseq/orbit_router.hpp"

#include <algorithm>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace sparseq::distributed {
namespace {

std::string Digest(const RoutePlan& plan) {
  std::ostringstream encoded;
  encoded << plan.orbit_id << '|' << plan.executor_rank << '|'
          << plan.projected_input_bytes << '|' << plan.projected_output_bytes;
  // Bind the route commitment to the semantic/support/owner/layout epoch so a
  // delayed command from an earlier publication cannot be accepted as a
  // current plan.
  encoded << "|generation=" << plan.generation.semantic << ':'
          << plan.generation.support << ':' << plan.generation.owner << ':'
          << plan.generation.layout << ':' << plan.generation.state_uuid;
  for (const OrbitMember& member : plan.present_inputs) {
    encoded << '|' << member.block_id << ':' << member.owner_rank << ':'
            << member.payload_bytes;
  }
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char byte : encoded.str()) {
    hash ^= static_cast<unsigned char>(byte);
    hash *= 1099511628211ULL;
  }
  std::ostringstream result;
  result << "fnv1a64-route-v1:" << std::hex << std::setw(16)
         << std::setfill('0') << hash;
  return result.str();
}

}  // namespace

RoutePlan OrbitRouter::Plan(
    const OrbitSpec& orbit,
    const std::vector<std::uint64_t>& reserved_output_bytes) const {
  if (ranks_ == 0U || (orbit.members.size() != 2U && orbit.members.size() != 4U) ||
      reserved_output_bytes.size() != ranks_) {
    throw std::invalid_argument("orbit route geometry is invalid");
  }
  RoutePlan plan;
  plan.orbit_id = orbit.orbit_id;
  plan.generation = orbit.generation;
  plan.present_inputs.reserve(orbit.members.size());
  std::uint32_t preferred_owner = ranks_;
  std::uint64_t largest_payload = 0U;
  for (const OrbitMember& member : orbit.members) {
    if (member.owner_rank >= ranks_) throw std::invalid_argument("orbit owner out of range");
    if (member.present) {
      plan.present_inputs.push_back(member);
      plan.projected_input_bytes += member.payload_bytes;
      if (member.payload_bytes > largest_payload ||
          (member.payload_bytes == largest_payload && member.owner_rank < preferred_owner)) {
        largest_payload = member.payload_bytes;
        preferred_owner = member.owner_rank;
      }
    }
  }
  if (plan.present_inputs.empty()) {
    throw std::invalid_argument("incomplete orbit has no present input");
  }
  // Project output from the input orbit before transfer; no post-execution
  // feature is allowed to influence the executor decision.
  plan.projected_output_bytes = plan.projected_input_bytes;
  plan.executor_rank = preferred_owner;
  std::uint64_t best_reserved = reserved_output_bytes[preferred_owner];
  for (std::uint32_t rank = 0U; rank < ranks_; ++rank) {
    if (reserved_output_bytes[rank] < best_reserved &&
        reserved_output_bytes[rank] + plan.projected_output_bytes <=
            best_reserved + plan.projected_output_bytes) {
      plan.executor_rank = rank;
      best_reserved = reserved_output_bytes[rank];
    }
  }
  plan.digest = Digest(plan);
  return plan;
}

}  // namespace sparseq::distributed
