#include "sparseq/distributed_transaction.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace sparseq::distributed {
namespace {

std::string ManifestDigest(const Generation& generation,
                           const std::vector<BlockDescriptor>& descriptors) {
  std::ostringstream encoded;
  encoded << generation.state_uuid << '|' << generation.semantic << '|'
          << generation.support << '|' << generation.owner << '|'
          << generation.layout;
  for (const BlockDescriptor& descriptor : descriptors) {
    encoded << '|' << descriptor.block_id << ':' << descriptor.owner_rank << ':'
            << descriptor.payload_bytes << ':' << descriptor.payload_digest;
  }
  std::uint64_t hash = 1469598103934665603ULL;
  for (const char byte : encoded.str()) {
    hash ^= static_cast<unsigned char>(byte);
    hash *= 1099511628211ULL;
  }
  std::ostringstream result;
  result << "fnv1a64-manifest-v1:" << std::hex << std::setw(16)
         << std::setfill('0') << hash;
  return result.str();
}

void ValidateSorted(const std::vector<BlockDescriptor>& descriptors) {
  for (std::size_t index = 1U; index < descriptors.size(); ++index) {
    if (descriptors[index - 1U].block_id >= descriptors[index].block_id) {
      throw std::invalid_argument("candidate descriptors are not sorted unique");
    }
  }
  for (const BlockDescriptor& descriptor : descriptors) {
    if (descriptor.payload_digest.empty()) {
      throw std::invalid_argument("candidate descriptor digest is empty");
    }
  }
}

}  // namespace

DistributedTransaction::DistributedTransaction(
    Generation generation, std::vector<BlockDescriptor> committed)
    : generation_(std::move(generation)), committed_(std::move(committed)) {
  ValidateSorted(committed_);
}

RankWitness DistributedTransaction::Prepare(
    const CandidateManifest& candidate) const {
  RankWitness witness;
  witness.base_generation = candidate.base_generation;
  witness.next_generation = candidate.next_generation;
  const bool generation_step_valid =
      candidate.gate_count != 0U &&
      candidate.gate_count <=
          std::numeric_limits<std::uint64_t>::max() - generation_.semantic &&
      candidate.gate_count <=
          std::numeric_limits<std::uint64_t>::max() - generation_.support &&
      candidate.next_generation.semantic ==
          generation_.semantic + candidate.gate_count &&
      candidate.next_generation.support ==
          generation_.support + candidate.gate_count;
  if (aborted_ || candidate.base_generation != generation_ ||
      candidate.next_generation.state_uuid != generation_.state_uuid ||
      !generation_step_valid ||
      candidate.next_generation.owner != generation_.owner ||
      candidate.next_generation.layout != generation_.layout) {
    return witness;
  }
  try {
    ValidateSorted(candidate.descriptors);
  } catch (const std::invalid_argument&) {
    return witness;
  }
  witness.prepared = true;
  witness.descriptor_count = candidate.descriptors.size();
  witness.payload_bytes = std::accumulate(
      candidate.descriptors.begin(), candidate.descriptors.end(), std::uint64_t{0U},
      [](std::uint64_t total, const BlockDescriptor& descriptor) {
        return total + descriptor.payload_bytes;
      });
  witness.digest = ManifestDigest(candidate.next_generation, candidate.descriptors);
  return witness;
}

bool DistributedTransaction::GlobalWitness(
    const std::vector<RankWitness>& witnesses) {
  if (witnesses.empty() ||
      std::any_of(witnesses.begin(), witnesses.end(),
                  [](const RankWitness& witness) { return !witness.prepared; })) {
    return false;
  }
  const RankWitness& first = witnesses.front();
  return std::all_of(witnesses.begin() + 1U, witnesses.end(),
                     [&first](const RankWitness& witness) {
                       return witness.base_generation == first.base_generation &&
                              witness.next_generation == first.next_generation &&
                              witness.descriptor_count == first.descriptor_count &&
                              witness.payload_bytes == first.payload_bytes &&
                              witness.digest == first.digest;
                     });
}

TransactionStatus DistributedTransaction::Publish(
    const CandidateManifest& candidate,
    const std::vector<RankWitness>& witnesses) {
  if (!GlobalWitness(witnesses)) {
    Abort();
    return TransactionStatus::kAborted;
  }
  const RankWitness local = Prepare(candidate);
  if (!local.prepared) {
    Abort();
    return TransactionStatus::kAborted;
  }
  // The CUDA MPI runner supplies one all-reduced aggregate witness rather
  // than a vector of equal-sized per-rank manifests. A singleton witness is
  // valid only when it commits this generation and its aggregate counters
  // dominate the local candidate. Without these checks,
  // GlobalWitness({aggregate}) is vacuously true for a stale/foreign
  // aggregate.
  if (witnesses.size() == 1U) {
    const RankWitness& aggregate = witnesses.front();
    const bool generation_step_valid =
        candidate.gate_count != 0U &&
        candidate.gate_count <=
            std::numeric_limits<std::uint64_t>::max() - generation_.semantic &&
        candidate.gate_count <=
            std::numeric_limits<std::uint64_t>::max() - generation_.support &&
        candidate.next_generation.semantic ==
            generation_.semantic + candidate.gate_count &&
        candidate.next_generation.support ==
            generation_.support + candidate.gate_count;
    if (aggregate.base_generation != generation_ ||
        aggregate.next_generation.state_uuid != generation_.state_uuid ||
        !generation_step_valid ||
        aggregate.next_generation.owner != generation_.owner ||
        aggregate.next_generation.layout != generation_.layout ||
        aggregate.descriptor_count < local.descriptor_count ||
        aggregate.payload_bytes < local.payload_bytes ||
        aggregate.digest.empty()) {
      Abort();
      return TransactionStatus::kAborted;
    }
  }
  committed_ = candidate.descriptors;
  generation_ = candidate.next_generation;
  return TransactionStatus::kCommitted;
}

void DistributedTransaction::Abort() { aborted_ = true; }

}  // namespace sparseq::distributed
