#include "sparseq/distributed_epoch.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace sparseq::distributed {

bool Generation::operator==(const Generation& rhs) const noexcept {
  return state_uuid == rhs.state_uuid && semantic == rhs.semantic &&
         support == rhs.support && owner == rhs.owner && layout == rhs.layout;
}

DistributedEpoch DistributedEpoch::Begin(EpochContract contract) {
  if (contract.generation.state_uuid.empty() || contract.precision.empty() ||
      contract.output_contract_digest.empty()) {
    throw std::invalid_argument("epoch contract has an empty identity field");
  }
  return DistributedEpoch(std::move(contract));
}

std::string DistributedEpoch::Digest() const {
  std::ostringstream encoded;
  encoded << contract_.generation.state_uuid << '|'
          << contract_.generation.semantic << '|'
          << contract_.generation.support << '|'
          << contract_.generation.owner << '|'
          << contract_.generation.layout << '|' << contract_.gate_sequence
          << '|' << contract_.precision << '|'
          << contract_.output_contract_digest;
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char byte : encoded.str()) {
    hash ^= static_cast<unsigned char>(byte);
    hash *= 1099511628211ULL;
  }
  std::ostringstream digest;
  digest << "fnv1a64-epoch-v1:" << std::hex << std::setw(16)
         << std::setfill('0') << hash;
  return digest.str();
}

void DistributedEpoch::ValidatePeer(const EpochContract& peer) const {
  if (peer.generation != contract_.generation ||
      peer.gate_sequence != contract_.gate_sequence ||
      peer.precision != contract_.precision ||
      peer.output_contract_digest != contract_.output_contract_digest) {
    throw std::invalid_argument("peer epoch contract differs");
  }
}

}  // namespace sparseq::distributed
