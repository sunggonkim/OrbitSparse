#include "sparseq/device_transport.hpp"
#include "sparseq/distributed_transaction.hpp"
#include "sparseq/orbit_router.hpp"
#include "sparseq/sharded_support_directory.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

sparseq::distributed::Generation GenerationAt(std::uint64_t semantic) {
  return {"state-fixture", semantic, semantic, 0U, 0U};
}

sparseq::distributed::BlockDescriptor Descriptor(
    std::uint64_t block, std::uint32_t owner,
    const sparseq::distributed::Generation& generation) {
  return {block, owner, 128U, "digest-" + std::to_string(block), generation};
}

}  // namespace

int main() {
  using namespace sparseq::distributed;
  const Generation generation = GenerationAt(0U);
  ShardedSupportDirectory directory(4U, 16U);
  std::vector<BlockDescriptor> descriptors{
      Descriptor(0U, directory.Owner(0U), generation),
      Descriptor(5U, directory.Owner(5U), generation),
      Descriptor(10U, directory.Owner(10U), generation),
      Descriptor(15U, directory.Owner(15U), generation)};
  directory.Publish(generation, descriptors);
  Require(directory.descriptors().size() == 4U, "directory did not publish descriptors");

  bool stale_rejected = false;
  try {
    directory.ValidateOwnerStream(GenerationAt(1U), 0U,
                                  {descriptors.front()});
  } catch (const std::invalid_argument&) {
    stale_rejected = true;
  }
  Require(stale_rejected, "stale descriptor stream was accepted");

  EpochContract contract{generation, 3U, "fp64", "output-v1"};
  const DistributedEpoch epoch = DistributedEpoch::Begin(contract);
  Require(epoch.Digest() == DistributedEpoch::Begin(contract).Digest(),
          "epoch digest is not deterministic");
  EpochContract mismatched = contract;
  mismatched.gate_sequence = 4U;
  bool peer_rejected = false;
  try {
    epoch.ValidatePeer(mismatched);
  } catch (const std::invalid_argument&) {
    peer_rejected = true;
  }
  Require(peer_rejected, "mismatched epoch was accepted");

  OrbitRouter router(4U);
  OrbitSpec orbit{7U, generation,
                  {{0U, 0U, 128U, true}, {5U, 1U, 128U, true},
                   {10U, 2U, 0U, false}, {15U, 3U, 0U, false}}};
  const RoutePlan plan = router.Plan(orbit, {0U, 128U, 0U, 0U});
  Require(plan.present_inputs.size() == 2U, "router included absent payload");
  Require(plan.projected_input_bytes == 256U, "router byte projection is wrong");
  Require(!plan.digest.empty(), "router did not bind a plan digest");
  const Generation next_route_generation = GenerationAt(1U);
  OrbitSpec next_orbit = orbit;
  next_orbit.generation = next_route_generation;
  const RoutePlan next_plan = router.Plan(next_orbit, {0U, 128U, 0U, 0U});
  Require(plan.generation == generation && next_plan.generation == next_route_generation,
          "router did not retain route generation");
  Require(plan.digest != next_plan.digest,
          "route digest did not change across semantic generations");

  const Generation next = GenerationAt(1U);
  CandidateManifest candidate{generation, next,
                              {Descriptor(0U, 0U, next),
                               Descriptor(5U, 1U, next)}};
  DistributedTransaction transaction(generation, descriptors);
  const RankWitness witness = transaction.Prepare(candidate);
  Require(witness.prepared, "valid candidate was not prepared");
  std::vector<RankWitness> witnesses(4U, witness);
  Require(DistributedTransaction::GlobalWitness(witnesses),
          "identical rank witnesses did not agree");
  Require(transaction.Publish(candidate, witnesses) ==
              TransactionStatus::kCommitted,
          "valid transaction did not publish");
  Require(transaction.generation() == next && transaction.committed().size() == 2U,
          "published candidate was not atomically installed");

  const Generation epoch_next = GenerationAt(3U);
  CandidateManifest epoch_candidate{next, epoch_next,
                                    {Descriptor(0U, 0U, epoch_next),
                                     Descriptor(5U, 1U, epoch_next)}};
  epoch_candidate.gate_count = 2U;
  DistributedTransaction epoch_transaction(next, transaction.committed());
  const RankWitness epoch_witness = epoch_transaction.Prepare(epoch_candidate);
  Require(epoch_witness.prepared, "multi-gate epoch was not prepared");
  std::vector<RankWitness> epoch_witnesses(4U, epoch_witness);
  Require(epoch_transaction.Publish(epoch_candidate, epoch_witnesses) ==
              TransactionStatus::kCommitted &&
              epoch_transaction.generation() == epoch_next,
          "multi-gate epoch did not publish atomically");

  CandidateManifest wrong_support{generation,
                                  Generation{generation.state_uuid,
                                             generation.semantic + 1U,
                                             generation.support,
                                             generation.owner,
                                             generation.layout},
                                  candidate.descriptors};
  DistributedTransaction reject_wrong_support(generation, descriptors);
  Require(!reject_wrong_support.Prepare(wrong_support).prepared,
          "candidate with an unchanged support generation was prepared");

  // The CUDA MPI runner uses one all-reduced aggregate witness.  It must be
  // bound to the local generation and dominate the local candidate rather
  // than being accepted vacuously as a singleton vector.
  DistributedTransaction aggregate_transaction(generation, descriptors);
  RankWitness aggregate{true, generation, next, witness.descriptor_count * 4U,
                        witness.payload_bytes * 4U, "aggregate-digest"};
  Require(aggregate_transaction.Publish(candidate, {aggregate}) ==
              TransactionStatus::kCommitted,
          "valid aggregate witness did not publish");
  DistributedTransaction stale_aggregate(generation, descriptors);
  RankWitness foreign = aggregate;
  foreign.base_generation = next;
  Require(stale_aggregate.Publish(candidate, {foreign}) ==
              TransactionStatus::kAborted,
          "foreign aggregate witness was accepted");

  CandidateManifest stale{generation, GenerationAt(2U), candidate.descriptors};
  DistributedTransaction aborting(next, transaction.committed());
  const RankWitness stale_witness = aborting.Prepare(stale);
  Require(!stale_witness.prepared, "stale base generation was prepared");
  Require(aborting.Publish(stale, {stale_witness, stale_witness}) ==
              TransactionStatus::kAborted,
          "invalid witness was published");
  Require(aborting.generation() == next && aborting.committed().size() == 2U,
          "abort did not retain the committed state");

  TransportContract fallback{TransportMode::kWordFallback, 64U, 128U, 2U,
                             false};
  TransportContract coalesced{TransportMode::kCoalescedCudaAwareMpi, 64U,
                              128U, 1U, false};
  Require(!fallback.ClaimEligible(), "word fallback became claim eligible");
  Require(coalesced.ClaimEligible(), "coalesced transport was not claim eligible");
  return 0;
}
