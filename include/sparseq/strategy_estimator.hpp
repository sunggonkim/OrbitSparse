#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "sparseq/types.hpp"

namespace sparseq {

// Cheap features available before a gate mutates the state.  The estimator is
// intentionally independent of amplitude values: reading a shadow state would
// risk costing more than the 1--2 target gate it is trying to optimize.
struct ZeroEstimatorFeatures {
  double active_block_ratio{};
  std::uint32_t target_count{};
  std::uint32_t external_target_count{};
  bool controlled{false};
  bool signed_monomial{false};

  void Validate() const;
};

struct ZeroEstimatorPrediction {
  double candidate_zero_block_ratio{};
  // Count-derived training maturity. This does not represent calibrated
  // uncertainty and must not be treated as semantic authority.
  double model_maturity{};
  std::uint64_t observations{};
  EstimatorAuthority authority{EstimatorAuthority::kCostOnly};
};

// A fixed-size online logistic estimator for candidate-output zero density.
// It is deterministic, allocation-free, and trained only from exact
// post-publication observations.  Its output has kCostOnly authority: callers
// must still execute an exact support certificate, witness probe, or complete
// scan before changing logical state.
class TinyZeroEstimator final {
 public:
  TinyZeroEstimator() noexcept;

  [[nodiscard]] ZeroEstimatorPrediction Predict(
      const ZeroEstimatorFeatures& features) const;
  // The counter saturates and the model freezes instead of throwing after a
  // gate has published state. Feature/range validation remains fail-fast.
  void Observe(const ZeroEstimatorFeatures& features,
               double observed_candidate_zero_block_ratio);
  void Reset() noexcept;

  [[nodiscard]] std::uint64_t observations() const noexcept;

 private:
  static constexpr std::size_t kFeatureCount = 8U;
  using FeatureVector = std::array<double, kFeatureCount>;

  [[nodiscard]] static FeatureVector Encode(
      const ZeroEstimatorFeatures& features);
  [[nodiscard]] double Probability(const FeatureVector& features) const noexcept;

  std::array<double, kFeatureCount> weights_{};
  std::uint64_t observations_{0U};
};

}  // namespace sparseq
