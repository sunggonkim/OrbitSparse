#include "sparseq/strategy_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sparseq {
namespace {

constexpr double kInitialZeroProbability = 0.1;
constexpr double kLearningRate = 0.05;
constexpr double kL2Penalty = 1.0e-4;
constexpr double kMaturityPrior = 16.0;
constexpr double kMaximumLogit = 30.0;

[[nodiscard]] double Logit(double probability) noexcept {
  return std::log(probability / (1.0 - probability));
}

}  // namespace

void ZeroEstimatorFeatures::Validate() const {
  if (!std::isfinite(active_block_ratio) || active_block_ratio < 0.0 ||
      active_block_ratio > 1.0) {
    throw std::invalid_argument(
        "zero estimator active_block_ratio must be finite and in [0, 1]");
  }
  if (target_count == 0U || target_count > 2U) {
    throw std::invalid_argument(
        "zero estimator target_count must be one or two");
  }
  if (external_target_count > target_count) {
    throw std::invalid_argument(
        "zero estimator external_target_count exceeds target_count");
  }
}

TinyZeroEstimator::TinyZeroEstimator() noexcept {
  Reset();
}

ZeroEstimatorPrediction TinyZeroEstimator::Predict(
    const ZeroEstimatorFeatures& features) const {
  features.Validate();
  const FeatureVector encoded = Encode(features);
  const double model_maturity =
      static_cast<double>(observations_) /
      (static_cast<double>(observations_) + kMaturityPrior);
  return {Probability(encoded), model_maturity, observations_,
          EstimatorAuthority::kCostOnly};
}

void TinyZeroEstimator::Observe(const ZeroEstimatorFeatures& features,
                                double observed_candidate_zero_block_ratio) {
  features.Validate();
  if (!std::isfinite(observed_candidate_zero_block_ratio) ||
      observed_candidate_zero_block_ratio < 0.0 ||
      observed_candidate_zero_block_ratio > 1.0) {
    throw std::invalid_argument(
        "observed candidate zero-block ratio must be finite and in [0, 1]");
  }
  if (observations_ == std::numeric_limits<std::uint64_t>::max()) {
    return;
  }

  const FeatureVector encoded = Encode(features);
  const double error =
      observed_candidate_zero_block_ratio - Probability(encoded);
  const double decay =
      1.0 / std::sqrt(1.0 + static_cast<double>(observations_) / 64.0);
  const double step = kLearningRate * decay;
  for (std::size_t index = 0U; index < weights_.size(); ++index) {
    const double regularization =
        index == 0U ? 0.0 : kL2Penalty * weights_[index];
    weights_[index] +=
        step * (error * encoded[index] - regularization);
  }
  ++observations_;
}

void TinyZeroEstimator::Reset() noexcept {
  weights_.fill(0.0);
  weights_[0] = Logit(kInitialZeroProbability);
  observations_ = 0U;
}

std::uint64_t TinyZeroEstimator::observations() const noexcept {
  return observations_;
}

TinyZeroEstimator::FeatureVector TinyZeroEstimator::Encode(
    const ZeroEstimatorFeatures& features) {
  const double inactive = 1.0 - features.active_block_ratio;
  const double external_fraction =
      static_cast<double>(features.external_target_count) /
      static_cast<double>(features.target_count);
  const bool mixed = features.external_target_count != 0U &&
                     features.external_target_count != features.target_count;
  return {
      1.0,
      inactive,
      inactive * inactive,
      external_fraction,
      features.target_count == 2U ? 1.0 : 0.0,
      mixed ? 1.0 : 0.0,
      features.controlled ? 1.0 : 0.0,
      features.signed_monomial ? 1.0 : 0.0,
  };
}

double TinyZeroEstimator::Probability(
    const FeatureVector& features) const noexcept {
  double logit = 0.0;
  for (std::size_t index = 0U; index < weights_.size(); ++index) {
    logit += weights_[index] * features[index];
  }
  logit = std::clamp(logit, -kMaximumLogit, kMaximumLogit);
  return 1.0 / (1.0 + std::exp(-logit));
}

}  // namespace sparseq
