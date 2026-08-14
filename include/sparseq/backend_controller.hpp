#pragma once

#include <cmath>

namespace sparseq::distributed {

enum class BackendDecision { kSparse, kDenseFallback, kHold };

struct ControllerFeatures {
  double active_density{0.0};
  double inter_node_gate_fraction{0.0};
  double predicted_sparse_ms{0.0};
  double predicted_dense_ms{0.0};
  bool capacity_safe{false};
};

struct FrozenControllerPolicy {
  double sparse_density_threshold{0.25};
  double max_inter_node_gate_fraction{1.0};
};

class BackendController {
 public:
  void Freeze(FrozenControllerPolicy policy) noexcept {
    policy_ = policy;
    frozen_ = true;
  }

  [[nodiscard]] BackendDecision Decide(
      const ControllerFeatures& features) const noexcept {
    if (!frozen_ || !std::isfinite(features.active_density) ||
        !std::isfinite(features.inter_node_gate_fraction) ||
        !std::isfinite(features.predicted_sparse_ms) ||
        !std::isfinite(features.predicted_dense_ms) ||
        features.active_density < 0.0 || features.active_density > 1.0 ||
        features.inter_node_gate_fraction < 0.0 ||
        features.inter_node_gate_fraction > policy_.max_inter_node_gate_fraction ||
        !features.capacity_safe) {
      return BackendDecision::kHold;
    }
    if (features.active_density <= policy_.sparse_density_threshold &&
        features.predicted_sparse_ms <= features.predicted_dense_ms) {
      return BackendDecision::kSparse;
    }
    return BackendDecision::kDenseFallback;
  }

 private:
  FrozenControllerPolicy policy_;
  bool frozen_{false};
};

}  // namespace sparseq::distributed
