#include "sparseq/backend_controller.hpp"
#include "sparseq/exact_dense_fallback.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void Require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main() {
  using namespace sparseq::distributed;
  const DenseFallbackPlan ready = ExactDenseFallback::Preflight({1000U, 100U, 500U, 200U});
  Require(ready.ready && ready.peak_bytes == 800U, "valid dense preflight failed");
  const DenseFallbackPlan oom = ExactDenseFallback::Preflight({799U, 100U, 500U, 200U});
  Require(!oom.ready, "OOM dense preflight was accepted");
  const DenseFallbackPlan overflow = ExactDenseFallback::Preflight(
      {std::numeric_limits<std::uint64_t>::max(),
       std::numeric_limits<std::uint64_t>::max(), 1U, 0U});
  Require(!overflow.ready &&
              overflow.peak_bytes == std::numeric_limits<std::uint64_t>::max(),
          "overflow dense preflight was accepted");

  const std::vector<std::uint64_t> ids{0U, 1U};
  const std::vector<double> sparse_payload{1.0, 2.0, 3.0, 4.0};
  const auto slice = ExactDenseFallback::MaterializeOwnedSlice<double>(
      4U, 2U, 0U, 2U, ids, sparse_payload);
  Require(slice.first_block == 0U && slice.block_count == 2U &&
              slice.payload == std::vector<double>({1.0, 2.0, 3.0, 4.0}),
          "rank-local dense materialization failed");
  bool rejected_wrong_owner = false;
  try {
    (void)ExactDenseFallback::MaterializeOwnedSlice<double>(
        4U, 2U, 0U, 2U, std::vector<std::uint64_t>{0U, 2U},
        std::vector<double>{1.0, 2.0, 3.0, 4.0});
  } catch (const std::invalid_argument&) {
    rejected_wrong_owner = true;
  }
  Require(rejected_wrong_owner, "wrong-owner dense payload was accepted");
  const auto rank_one_slice = ExactDenseFallback::MaterializeOwnedSlice<double>(
      4U, 2U, 1U, 2U, std::vector<std::uint64_t>{2U, 3U},
      std::vector<double>{5.0, 6.0, 7.0, 8.0});
  Require(rank_one_slice.first_block == 2U && rank_one_slice.block_count == 2U &&
              rank_one_slice.payload == std::vector<double>({5.0, 6.0, 7.0, 8.0}),
          "rank-one dense materialization failed");
  bool rejected_duplicate = false;
  try {
    (void)ExactDenseFallback::MaterializeOwnedSlice<double>(
        4U, 2U, 0U, 2U, std::vector<std::uint64_t>{0U, 0U},
        std::vector<double>{1.0, 2.0, 3.0, 4.0});
  } catch (const std::invalid_argument&) {
    rejected_duplicate = true;
  }
  Require(rejected_duplicate, "duplicate dense payload was accepted");
  bool rejected_cardinality = false;
  try {
    (void)ExactDenseFallback::MaterializeOwnedSlice<double>(
        4U, 2U, 0U, 2U, std::vector<std::uint64_t>{0U},
        std::vector<double>{1.0, 2.0, 3.0});
  } catch (const std::invalid_argument&) {
    rejected_cardinality = true;
  }
  Require(rejected_cardinality, "cardinality-invalid dense payload was accepted");

  BackendController controller;
  Require(controller.Decide({0.1, 0.0, 1.0, 2.0, true}) == BackendDecision::kHold,
          "unfrozen controller made a decision");
  controller.Freeze({0.25, 0.75});
  Require(controller.Decide({0.1, 0.2, 1.0, 2.0, true}) == BackendDecision::kSparse,
          "favorable sparse controller decision failed");
  Require(controller.Decide({0.8, 0.2, 2.0, 1.0, true}) == BackendDecision::kDenseFallback,
          "dense fallback controller decision failed");
  Require(controller.Decide({0.1, 0.2, 1.0, 2.0, false}) == BackendDecision::kHold,
          "capacity-unsafe controller did not fail closed");
  Require(controller.Decide({0.1, 0.9, 1.0, 2.0, true}) == BackendDecision::kHold,
          "out-of-domain controller did not fail closed");
  return 0;
}
