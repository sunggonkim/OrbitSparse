#pragma once

#include "sparseq/distributed_epoch.hpp"
#include "sparseq/sharded_support_directory.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sparseq::distributed {

struct CandidateManifest {
  Generation base_generation;
  Generation next_generation;
  std::vector<BlockDescriptor> descriptors;
  // A transaction may publish a bounded internal-gate epoch.  The default of
  // one preserves the original gate-by-gate protocol; larger values are
  // accepted only when the caller explicitly binds the generation jump to the
  // number of gates executed in that candidate.
  std::uint64_t gate_count{1U};
};

struct RankWitness {
  bool prepared{false};
  Generation base_generation;
  Generation next_generation;
  std::uint64_t descriptor_count{0U};
  std::uint64_t payload_bytes{0U};
  std::string digest;
};

enum class TransactionStatus { kCommitted, kAborted };

class DistributedTransaction {
 public:
  DistributedTransaction(Generation generation,
                          std::vector<BlockDescriptor> committed);

  [[nodiscard]] RankWitness Prepare(const CandidateManifest& candidate) const;
  [[nodiscard]] static bool GlobalWitness(
      const std::vector<RankWitness>& witnesses);
  TransactionStatus Publish(const CandidateManifest& candidate,
                             const std::vector<RankWitness>& witnesses);
  void Abort();

  [[nodiscard]] const Generation& generation() const noexcept {
    return generation_;
  }
  [[nodiscard]] const std::vector<BlockDescriptor>& committed() const noexcept {
    return committed_;
  }

 private:
  Generation generation_;
  std::vector<BlockDescriptor> committed_;
  bool aborted_{false};
};

}  // namespace sparseq::distributed
