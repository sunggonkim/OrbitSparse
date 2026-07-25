#include "sparseq/strategy_estimator.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

template <typename Callable>
void CheckInvalid(Callable&& callable, const std::string& message) {
  bool rejected = false;
  try {
    callable();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected, message);
}

sparseq::ZeroEstimatorFeatures SparseExternalFeatures() {
  return {
      .active_block_ratio = 0.015625,
      .target_count = 1U,
      .external_target_count = 1U,
      .controlled = false,
      .signed_monomial = false,
  };
}

void TestAuthorityAndBounds() {
  const sparseq::BackendConfig default_config;
  Check(!default_config.enable_zero_estimator_shadow,
        "zero estimator is opt-in by default");

  sparseq::TinyZeroEstimator estimator;
  const auto prediction = estimator.Predict(SparseExternalFeatures());
  Check(prediction.authority == sparseq::EstimatorAuthority::kCostOnly,
        "estimator has cost-only authority");
  Check(prediction.candidate_zero_block_ratio >= 0.0 &&
            prediction.candidate_zero_block_ratio <= 1.0,
        "initial prediction is a probability");
  Check(prediction.model_maturity == 0.0 && prediction.observations == 0U,
        "untrained estimator reports zero model maturity");

  const auto repeated = estimator.Predict(SparseExternalFeatures());
  Check(repeated.candidate_zero_block_ratio ==
                prediction.candidate_zero_block_ratio &&
            repeated.model_maturity == prediction.model_maturity &&
            repeated.observations == prediction.observations &&
            estimator.observations() == 0U,
        "prediction is deterministic and does not train itself");
}

void TestOnlineLearningAndReset() {
  sparseq::TinyZeroEstimator zero_leaning;
  sparseq::TinyZeroEstimator active_leaning;
  const auto features = SparseExternalFeatures();
  for (std::size_t iteration = 0U; iteration < 512U; ++iteration) {
    zero_leaning.Observe(features, 1.0);
    active_leaning.Observe(features, 0.0);
  }
  const auto zero_prediction = zero_leaning.Predict(features);
  const auto active_prediction = active_leaning.Predict(features);
  Check(zero_prediction.candidate_zero_block_ratio > 0.8,
        "online estimator learns a high zero ratio");
  Check(active_prediction.candidate_zero_block_ratio < 0.05,
        "online estimator learns a low zero ratio");
  Check(zero_prediction.model_maturity > 0.95,
        "observation count raises model maturity");

  zero_leaning.Reset();
  const auto reset = zero_leaning.Predict(features);
  Check(reset.observations == 0U && reset.model_maturity == 0.0,
        "reset clears learned evidence");
}

void TestFeatureAndObservationValidation() {
  sparseq::TinyZeroEstimator estimator;
  auto features = SparseExternalFeatures();
  features.active_block_ratio = std::numeric_limits<double>::quiet_NaN();
  CheckInvalid([&] { static_cast<void>(estimator.Predict(features)); },
               "NaN density is rejected");

  features = SparseExternalFeatures();
  features.target_count = 0U;
  CheckInvalid([&] { static_cast<void>(estimator.Predict(features)); },
               "zero-target feature is rejected");

  features = SparseExternalFeatures();
  features.target_count = 3U;
  CheckInvalid([&] { static_cast<void>(estimator.Predict(features)); },
               "unsupported target arity is rejected");

  features = SparseExternalFeatures();
  features.external_target_count = 2U;
  CheckInvalid([&] { static_cast<void>(estimator.Predict(features)); },
               "impossible external-target count is rejected");

  features = SparseExternalFeatures();
  CheckInvalid([&] { estimator.Observe(features, -0.01); },
               "negative observation is rejected");
  CheckInvalid([&] { estimator.Observe(features, 1.01); },
               "observation above one is rejected");
  CheckInvalid(
      [&] {
        estimator.Observe(features,
                          std::numeric_limits<double>::infinity());
      },
      "non-finite observation is rejected");
}

}  // namespace

int main() {
  TestAuthorityAndBounds();
  TestOnlineLearningAndReset();
  TestFeatureAndObservationValidation();
  std::cout << "strategy estimator tests passed\n";
  return 0;
}
