#include "sparseq/orbit_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using sparseq::GateSemanticClass;
using sparseq::LogicalBlockOrbitTrace;
using sparseq::OrbitFallbackDecisionReason;
using sparseq::OrbitPolicyCost;
using sparseq::OrbitPolicyMode;
using sparseq::OrbitPolicyOptions;
using sparseq::OrbitPolicyReplayResult;
using sparseq::OrbitPolicyTopologyKind;
using sparseq::OrbitSemanticEpochTrace;
using sparseq::SealedOrbitSemanticTrace;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <typename Exception, typename Callable>
void CheckThrows(Callable&& callable, const std::string& message) {
  try {
    std::forward<Callable>(callable)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (wrong exception: " + error.what() +
                     ")");
  } catch (...) {
    Check(false, message + " (non-standard exception)");
  }
}

LogicalBlockOrbitTrace Orbit(
    std::uint64_t id, std::vector<std::uint64_t> members,
    std::uint64_t local_kernel_time_ns) {
  return {id, std::move(members), local_kernel_time_ns};
}

OrbitSemanticEpochTrace Epoch(
    std::uint64_t index, GateSemanticClass semantic_class,
    std::string digest, std::vector<std::uint64_t> input,
    std::vector<std::uint64_t> output,
    std::vector<LogicalBlockOrbitTrace> orbits,
    std::uint64_t external_target_mask =
        std::numeric_limits<std::uint64_t>::max()) {
  if (external_target_mask ==
      std::numeric_limits<std::uint64_t>::max()) {
    external_target_mask = 0U;
    for (const LogicalBlockOrbitTrace& orbit : orbits) {
      const std::uint64_t base = orbit.logical_block_ids.front();
      for (const std::uint64_t member : orbit.logical_block_ids) {
        external_target_mask |= base ^ member;
      }
    }
  }
  OrbitSemanticEpochTrace epoch;
  epoch.epoch_index = index;
  epoch.semantic_class = semantic_class;
  epoch.gate_semantic_digest = std::move(digest);
  epoch.external_target_mask = external_target_mask;
  epoch.input_support = std::move(input);
  epoch.output_support = std::move(output);
  epoch.orbits = std::move(orbits);
  return epoch;
}

SealedOrbitSemanticTrace MainTrace() {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 16U;
  trace.block_bytes = 128U;
  trace.rank_count = 4U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:h-external",
            {0U, 3U}, {0U, 1U, 2U, 3U},
            {
                Orbit(10U, {0U, 1U}, 11U),
                Orbit(11U, {2U, 3U}, 17U),
            }),
      Epoch(1U, GateSemanticClass::kMonomial,
            "gate:cross-block-swap", {0U, 1U, 2U, 3U},
            {4U, 5U, 6U, 7U},
            {
                Orbit(20U, {0U, 2U, 4U, 6U}, 23U),
                Orbit(21U, {1U, 3U, 5U, 7U}, 29U),
            }),
      Epoch(2U, GateSemanticClass::kDiagonal, "gate:rz",
            {4U, 5U, 6U, 7U}, {4U, 6U},
            {
                Orbit(30U, {4U, 5U}, 13U),
                Orbit(31U, {6U, 7U}, 19U),
            }),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void CheckCostIdentity(const OrbitPolicyCost& cost,
                       const std::string& context) {
  Check(cost.communication_bytes ==
            cost.routed_bytes + cost.migration_bytes +
                cost.replica_bytes +
                cost.sparse_to_dense_conversion_bytes,
        context + " has the exact communication-byte identity");
  Check(cost.total_charged_bytes ==
            cost.communication_bytes + cost.metadata_bytes,
        context + " has the exact charged-byte identity");
  Check(cost.total_charged_time_ns ==
            cost.local_kernel_time_ns +
                cost.controller_time_ns +
                cost.rank_imbalance_time_ns,
        context + " has the exact charged-time identity");
}

void CheckPredictedCostIdentity(
    const sparseq::OrbitPolicyPredictedCost& cost,
    const OrbitPolicyOptions& options,
    const std::string& context) {
  Check(cost.routed_cost ==
                cost.routed_bytes *
                    options.fallback_routed_byte_weight &&
            cost.message_cost ==
                cost.messages * options.fallback_message_weight &&
            cost.migration_cost ==
                cost.migration_bytes *
                    options.fallback_migration_byte_weight &&
            cost.rank_imbalance_cost ==
                cost.rank_imbalance_units *
                    options.fallback_rank_imbalance_weight &&
            cost.metadata_cost ==
                cost.metadata_bytes *
                    options.fallback_metadata_byte_weight &&
            cost.conversion_cost ==
                cost.conversion_bytes *
                    options.fallback_conversion_byte_weight,
        context + " has exact weighted component identities");
  Check(cost.total_cost ==
            cost.routed_cost + cost.message_cost +
                cost.migration_cost + cost.rank_imbalance_cost +
                cost.metadata_cost + cost.conversion_cost,
        context + " has the exact six-term total identity");
}

constexpr std::array<OrbitPolicyMode, 6U> kAllModes{
    OrbitPolicyMode::kDenseStaticRangePartition,
    OrbitPolicyMode::kStaticSparseOwner,
    OrbitPolicyMode::kFullReplicaSparse,
    OrbitPolicyMode::kTopologyBlindActiveRouting,
    OrbitPolicyMode::kCertifiedOrbitOwnership,
    OrbitPolicyMode::kSparseToDenseFallback,
};

void TestAllSixModesAndSemanticNoninterference() {
  const SealedOrbitSemanticTrace trace = MainTrace();
  std::vector<OrbitPolicyReplayResult> replays;
  std::set<std::string> names;

  OrbitPolicyOptions options;
  // Keep the fallback sparse in this cross-policy semantic comparison.
  options.fallback_density_numerator = 3U;
  options.fallback_density_denominator = 4U;

  for (const OrbitPolicyMode mode : kAllModes) {
    const OrbitPolicyReplayResult replay =
        sparseq::ReplayOrbitPolicy(trace, mode, options);
    const OrbitPolicyReplayResult repeat =
        sparseq::ReplayOrbitPolicy(trace, mode, options);
    Check(replay == repeat,
          std::string(sparseq::ToString(mode)) +
              " replay is byte-for-byte deterministic");
    sparseq::ValidateOrbitPolicyReplay(trace, replay, options);
    Check(replay.mode == mode &&
              replay.epochs.size() == trace.epochs.size() &&
              replay.semantic_trace_digest == trace.digest &&
              replay.final_support ==
                  trace.epochs.back().output_support,
          std::string(sparseq::ToString(mode)) +
              " consumes the complete sealed trace");
    Check(replay.replay_digest.starts_with(
              "fnv1a64-orbit-policy-replay-v2:") &&
              replay.policy_digest.starts_with(
                  "fnv1a64-orbit-policy-v2:"),
          std::string(sparseq::ToString(mode)) +
              " emits versioned stable digests");
    CheckCostIdentity(replay.total_cost,
                      sparseq::ToString(mode));
    for (std::size_t index = 0U; index < replay.epochs.size();
         ++index) {
      const auto& actual = replay.epochs[index];
      const auto& semantic = trace.epochs[index];
      Check(actual.epoch_index == semantic.epoch_index &&
                actual.semantic_class == semantic.semantic_class &&
                actual.gate_semantic_digest ==
                    semantic.gate_semantic_digest &&
                actual.orbit_owner_ranks.size() ==
                    semantic.orbits.size(),
            std::string(sparseq::ToString(mode)) +
                " preserves the epoch semantic identity");
      Check(actual.decision_digest.starts_with(
                "fnv1a64-orbit-decision-v2:") &&
                actual.record_digest.starts_with(
                    "fnv1a64-orbit-policy-record-v2:"),
            std::string(sparseq::ToString(mode)) +
                " emits decision and record audit digests");
      CheckCostIdentity(actual.cost,
                        sparseq::ToString(mode));
    }
    Check(replay.total_cost.dense_static_equivalent_bytes ==
              16U * 128U &&
              (mode ==
                       OrbitPolicyMode::kDenseStaticRangePartition
                   ? replay.total_cost.metadata_bytes == 0U
                   : replay.total_cost.metadata_bytes > 0U) &&
              replay.total_cost.controller_time_ns > 0U &&
              replay.total_cost.local_kernel_time_ns == 112U,
          std::string(sparseq::ToString(mode)) +
              " explicitly charges cross-range comparator, metadata, "
              "controller, and measured kernel terms");
    names.emplace(sparseq::ToString(mode));
    replays.push_back(replay);
  }

  Check(names.size() == kAllModes.size(),
        "all six modes have distinct JSONL-friendly names");
  Check(replays[0U].epochs[0U].cost.routed_bytes == 0U &&
            replays[0U].epochs[1U].cost.routed_bytes ==
                16U * 128U &&
            replays[0U].epochs[1U].cost.messages == 4U &&
            replays[0U].epochs[2U].cost.routed_bytes == 0U,
        "one observed range-crossing gate geometry charges one full "
        "logical dense-state pair exchange, not only active orbits");
  Check(replays[1U].total_cost.routed_bytes > 0U,
        "static sparse owner charges cross-owner routing");
  Check(replays[2U].total_cost.replica_bytes > 0U,
        "full-replica sparse charges replication traffic");
  Check(replays[3U].total_cost.routed_bytes > 0U,
        "topology-blind policy charges active routing");
  Check(replays[4U].total_cost.routed_bytes == 0U &&
            replays[4U].total_cost.migration_bytes > 0U &&
            replays[4U].total_cost.migration_count > 0U,
        "Certified Orbit Ownership classifies authority-changing "
        "payload exclusively as migration traffic");
  Check(replays[4U].total_cost.routed_bytes +
                replays[4U].total_cost.migration_bytes ==
            replays[4U].total_cost.migration_bytes,
        "routed plus migration bytes reports active state traffic "
        "without double counting");
  Check(replays[5U].total_cost
                .sparse_to_dense_conversion_bytes == 0U,
        "fallback remains sparse below its configured threshold");

  for (std::size_t policy = 1U; policy < replays.size();
       ++policy) {
    Check(replays[policy].semantic_trace_digest ==
              replays.front().semantic_trace_digest &&
              replays[policy].final_support ==
                  replays.front().final_support,
          "placement policy cannot perturb final semantic support");
    for (std::size_t epoch = 0U;
         epoch < replays.front().epochs.size(); ++epoch) {
      Check(replays[policy].epochs[epoch].input_support_digest ==
                    replays.front()
                        .epochs[epoch]
                        .input_support_digest &&
                replays[policy].epochs[epoch].output_support_digest ==
                    replays.front()
                        .epochs[epoch]
                        .output_support_digest,
            "placement policy cannot perturb an epoch transition");
    }
  }
}

SealedOrbitSemanticTrace FutureSupportTrace(
    std::vector<std::uint64_t> future_input,
    std::vector<std::uint64_t> future_output,
    bool include_inactive_future_orbit = false) {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  std::vector<LogicalBlockOrbitTrace> future_orbits{
      Orbit(2U, {0U, 1U, 2U, 3U}, 11U),
  };
  if (include_inactive_future_orbit) {
    future_orbits.push_back(
        Orbit(3U, {4U, 5U, 6U, 7U}, 13U));
  }
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:current",
            {0U, 1U}, future_input,
            {Orbit(1U, {0U, 1U, 2U, 3U}, 7U)}, 3U),
      Epoch(1U, GateSemanticClass::kMixing, "gate:future",
            std::move(future_input), std::move(future_output),
            std::move(future_orbits), 3U),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

SealedOrbitSemanticTrace FarGeometryTrace(bool split_far_orbit) {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  std::vector<LogicalBlockOrbitTrace> far_orbits;
  if (split_far_orbit) {
    far_orbits = {
        Orbit(3U, {0U, 2U}, 5U),
        Orbit(4U, {1U, 3U}, 5U),
    };
  } else {
    far_orbits = {
        Orbit(3U, {0U, 1U, 2U, 3U}, 10U),
    };
  }
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:now",
            {0U, 1U}, {0U, 1U},
            {Orbit(1U, {0U, 1U}, 7U)}),
      Epoch(1U, GateSemanticClass::kDiagonal, "gate:near",
            {0U, 1U}, {0U, 1U},
            {Orbit(2U, {0U, 1U}, 3U)}),
      Epoch(2U, GateSemanticClass::kMonomial, "gate:far",
            {0U, 1U}, {0U, 1U}, std::move(far_orbits)),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestBoundedLookaheadHasNoSupportLeakage() {
  const SealedOrbitSemanticTrace left =
      FutureSupportTrace({0U}, {0U});
  const SealedOrbitSemanticTrace right =
      FutureSupportTrace({2U, 3U}, {3U});
  const SealedOrbitSemanticTrace extra_future_orbit =
      FutureSupportTrace({0U}, {0U}, true);
  Check(left.digest != right.digest &&
            left.digest != extra_future_orbit.digest,
        "future realized support and active-orbit lists remain sealed "
        "into the full execution trace");

  OrbitPolicyOptions options;
  options.certified_lookahead_epochs = 1U;
  const OrbitPolicyReplayResult left_replay =
      sparseq::ReplayOrbitPolicy(
          left, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  const OrbitPolicyReplayResult right_replay =
      sparseq::ReplayOrbitPolicy(
          right, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  const OrbitPolicyReplayResult extra_orbit_replay =
      sparseq::ReplayOrbitPolicy(
          extra_future_orbit,
          OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  Check(left_replay.epochs[0U].orbit_owner_ranks ==
            right_replay.epochs[0U].orbit_owner_ranks &&
            left_replay.epochs[0U].orbit_owner_ranks ==
                extra_orbit_replay.epochs[0U].orbit_owner_ranks &&
            left_replay.epochs[0U].decision_digest ==
                right_replay.epochs[0U].decision_digest &&
            left_replay.epochs[0U].decision_digest ==
                extra_orbit_replay.epochs[0U].decision_digest,
        "future support and future active-orbit lists cannot influence "
        "a current decision");
  Check(left_replay.epochs[0U].lookahead_epochs_inspected == 1U &&
            left_replay.epochs[0U].lookahead_orbits_inspected == 1U,
        "decision records its exact bounded lookahead work");

  OrbitPolicyOptions fallback_options;
  fallback_options.certified_lookahead_epochs = 1U;
  fallback_options.fallback_density_guard_enabled = false;
  fallback_options.fallback_migration_byte_weight = 100U;
  const auto left_fallback = sparseq::ReplayOrbitPolicy(
      left, OrbitPolicyMode::kSparseToDenseFallback,
      fallback_options);
  const auto right_fallback = sparseq::ReplayOrbitPolicy(
      right, OrbitPolicyMode::kSparseToDenseFallback,
      fallback_options);
  const auto extra_orbit_fallback = sparseq::ReplayOrbitPolicy(
      extra_future_orbit, OrbitPolicyMode::kSparseToDenseFallback,
      fallback_options);
  Check(left_fallback.epochs[0U].decision_digest ==
                right_fallback.epochs[0U].decision_digest &&
            left_fallback.epochs[0U].decision_digest ==
                extra_orbit_fallback.epochs[0U].decision_digest &&
            left_fallback.epochs[0U]
                    .fallback_sparse_representation_bytes ==
                right_fallback.epochs[0U]
                    .fallback_sparse_representation_bytes &&
            left_fallback.epochs[0U]
                    .fallback_sparse_representation_bytes ==
                extra_orbit_fallback.epochs[0U]
                    .fallback_sparse_representation_bytes &&
            left_fallback.epochs[0U]
                    .fallback_dense_representation_bytes ==
                right_fallback.epochs[0U]
                    .fallback_dense_representation_bytes &&
            left_fallback.epochs[0U].fallback_reason ==
                right_fallback.epochs[0U].fallback_reason &&
            left_fallback.epochs[0U]
                    .predicted_sparse_current_cost ==
                right_fallback.epochs[0U]
                    .predicted_sparse_current_cost &&
            left_fallback.epochs[0U]
                    .predicted_dense_suffix_cost ==
                right_fallback.epochs[0U]
                    .predicted_dense_suffix_cost,
        "equal-horizon fallback cannot inspect future support or "
        "future active-orbit lists");

  SealedOrbitSemanticTrace changed_timing = left;
  changed_timing.epochs[0U].orbits[0U].local_kernel_time_ns += 97U;
  changed_timing =
      sparseq::SealOrbitSemanticTrace(std::move(changed_timing));
  const auto timing_fallback = sparseq::ReplayOrbitPolicy(
      changed_timing, OrbitPolicyMode::kSparseToDenseFallback,
      fallback_options);
  Check(left_fallback.epochs[0U].decision_digest ==
                timing_fallback.epochs[0U].decision_digest &&
            left_fallback.epochs[0U].record_digest !=
                timing_fallback.epochs[0U].record_digest,
        "measured kernel timing is excluded from the controller but "
        "retained in the execution record");

  const SealedOrbitSemanticTrace joined = FarGeometryTrace(false);
  const SealedOrbitSemanticTrace split = FarGeometryTrace(true);
  const auto joined_bounded = sparseq::ReplayOrbitPolicy(
      joined, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  const auto split_bounded = sparseq::ReplayOrbitPolicy(
      split, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  Check(joined_bounded.epochs[0U].decision_digest ==
            split_bounded.epochs[0U].decision_digest,
        "geometry beyond the configured horizon is invisible");

  options.certified_lookahead_epochs = 2U;
  const auto joined_wide = sparseq::ReplayOrbitPolicy(
      joined, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  const auto split_wide = sparseq::ReplayOrbitPolicy(
      split, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  Check(joined_wide.epochs[0U].decision_digest !=
            split_wide.epochs[0U].decision_digest,
        "geometry becomes visible only when it enters the horizon");
}

SealedOrbitSemanticTrace MonomialProjectionTrace() {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kDiagonal, "gate:now",
            {0U}, {0U}, {Orbit(1U, {0U}, 1U)}, 0U),
      Epoch(1U, GateSemanticClass::kMonomial, "gate:permutation",
            {0U}, {3U},
            {Orbit(2U, {0U, 1U, 2U, 3U}, 1U)}, 3U),
      Epoch(2U, GateSemanticClass::kDiagonal, "gate:after",
            {3U}, {3U}, {Orbit(3U, {3U}, 1U)}, 0U),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestMonomialProjectionPreservesCardinality() {
  const SealedOrbitSemanticTrace trace = MonomialProjectionTrace();
  OrbitPolicyOptions options;
  options.certified_lookahead_epochs = 2U;
  options.fallback_density_guard_enabled = false;
  const auto certified = sparseq::ReplayOrbitPolicy(
      trace, OrbitPolicyMode::kCertifiedOrbitOwnership, options);
  const auto fallback = sparseq::ReplayOrbitPolicy(
      trace, OrbitPolicyMode::kSparseToDenseFallback, options);
  Check(certified.epochs[0U].lookahead_orbits_inspected == 2U,
        "monomial structural projection preserves one-block support "
        "cardinality instead of applying a mixing closure");
  Check(fallback.epochs[0U].fallback_sparse_epochs_considered == 3U &&
            fallback.epochs[0U].fallback_dense_epochs_considered == 3U &&
            fallback.epochs[0U]
                    .predicted_sparse_current_cost.metadata_bytes ==
                3U * ((2U * 32U) + 32U),
        "sparse and dense fallback candidates cover the same three "
        "epochs with cardinality-preserving monomial projection");
}

SealedOrbitSemanticTrace DenseGateSemanticTrace(
    std::uint64_t orbit_base) {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kDiagonal,
            "gate:external-diagonal", {orbit_base}, {orbit_base},
            {Orbit(1U, {orbit_base, orbit_base | 4U}, 1U)}, 4U),
      Epoch(1U, GateSemanticClass::kMixing,
            "gate:external-mixing", {orbit_base},
            {orbit_base, orbit_base | 4U},
            {Orbit(2U, {orbit_base, orbit_base | 4U}, 1U)}, 4U),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestDenseExchangeUsesOnlyGateSemanticsAndGeometry() {
  const auto left = sparseq::ReplayOrbitPolicy(
      DenseGateSemanticTrace(0U),
      OrbitPolicyMode::kDenseStaticRangePartition);
  const auto right = sparseq::ReplayOrbitPolicy(
      DenseGateSemanticTrace(1U),
      OrbitPolicyMode::kDenseStaticRangePartition);
  for (const OrbitPolicyReplayResult* replay : {&left, &right}) {
    Check(replay->epochs[0U].cost.routed_bytes == 0U &&
              replay->epochs[0U].cost.messages == 0U &&
              replay->epochs[1U].cost.routed_bytes == 8U * 64U &&
              replay->epochs[1U].cost.messages == 2U,
          "diagonal external masks charge zero dense exchange while "
          "range-crossing mixing masks charge one full state and all "
          "rank messages");
  }
  Check(left.epochs[1U].cost.routed_bytes ==
            right.epochs[1U].cost.routed_bytes &&
            left.epochs[1U].cost.messages ==
                right.epochs[1U].cost.messages,
        "dense exchange denominator is independent of observed sparse "
        "support and active orbit identity");
}

SealedOrbitSemanticTrace FallbackTrace() {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:dense-crossing",
            {0U, 1U, 2U, 3U}, {0U, 1U},
            {
                Orbit(1U, {0U, 1U}, 5U),
                Orbit(2U, {2U, 3U}, 7U),
            }),
      Epoch(1U, GateSemanticClass::kDiagonal, "gate:sparser",
            {0U, 1U}, {0U},
            {Orbit(3U, {0U, 1U}, 3U)}),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestOneWayDenseFallback() {
  const SealedOrbitSemanticTrace trace = FallbackTrace();
  OrbitPolicyOptions options;
  options.fallback_density_numerator = 1U;
  options.fallback_density_denominator = 2U;
  // Make the current certified migrations more expensive than full
  // conversion plus the complete visible dense suffix.
  options.fallback_migration_byte_weight = 20U;
  const OrbitPolicyReplayResult dense =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback, options);
  Check(!dense.epochs[0U].dense_before &&
            dense.epochs[0U].dense_after &&
            dense.epochs[0U].converted_to_dense &&
            dense.epochs[0U].fallback_reason ==
                OrbitFallbackDecisionReason::kDenseCostLower &&
            dense.epochs[0U].fallback_density_guard_passed &&
            dense.epochs[0U]
                    .predicted_sparse_current_cost.total_cost >
                dense.epochs[0U]
                    .predicted_dense_suffix_cost.total_cost &&
            dense.epochs[0U].predicted_fallback_savings ==
                dense.epochs[0U]
                        .predicted_sparse_current_cost.total_cost -
                    dense.epochs[0U]
                        .predicted_dense_suffix_cost.total_cost &&
            dense.epochs[0U]
                    .cost.sparse_to_dense_conversion_bytes ==
                (4U * 64U) + (8U * 64U) &&
            dense.epochs[0U]
                    .cost
                    .sparse_to_dense_simultaneous_peak_bytes ==
                (4U * 64U) + (8U * 64U),
        "fallback charges sparse read, dense construction, and "
        "simultaneous resident peak exactly once");
  Check(dense.epochs[1U].dense_before &&
            dense.epochs[1U].dense_after &&
            !dense.epochs[1U].converted_to_dense &&
            dense.epochs[1U].fallback_reason ==
                OrbitFallbackDecisionReason::
                    kOneWayDenseAlreadyCommitted &&
            dense.epochs[1U]
                    .cost.sparse_to_dense_conversion_bytes == 0U,
        "fallback is one-way even after support becomes sparse again");
  Check(dense.total_cost
                .sparse_to_dense_simultaneous_peak_bytes ==
            dense.epochs[0U]
                .cost.sparse_to_dense_simultaneous_peak_bytes,
        "aggregate conversion peak is a maximum, not a sum");

  OrbitPolicyOptions sparse_options;
  sparse_options.fallback_density_guard_enabled = false;
  sparse_options.fallback_metadata_byte_weight = 0U;
  const OrbitPolicyReplayResult sparse =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback,
          sparse_options);
  Check(!sparse.epochs[0U].dense_after &&
            !sparse.epochs[1U].dense_after &&
            sparse.epochs[0U].fallback_reason ==
                OrbitFallbackDecisionReason::
                    kSparseCostNotHigher &&
            sparse.epochs[0U]
                    .predicted_sparse_current_cost.total_cost <=
                sparse.epochs[0U]
                    .predicted_dense_suffix_cost.total_cost &&
            sparse.total_cost.sparse_to_dense_conversion_bytes ==
                0U,
        "cost-favorable sparse case remains sparse at every epoch");

  OrbitPolicyOptions guarded = options;
  guarded.fallback_density_numerator = 3U;
  guarded.fallback_density_denominator = 4U;
  const OrbitPolicyReplayResult guard_blocked =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback, guarded);
  Check(!guard_blocked.epochs[0U].converted_to_dense &&
            !guard_blocked.epochs[0U]
                 .fallback_density_guard_passed &&
            guard_blocked.epochs[0U].fallback_reason ==
                OrbitFallbackDecisionReason::kDensityGuardBlocked,
        "declared density guard can veto but never solely authorize "
        "densification");

  OrbitPolicyOptions minimum_blocked = options;
  minimum_blocked.fallback_minimum_savings =
      std::numeric_limits<std::uint64_t>::max();
  const OrbitPolicyReplayResult savings_blocked =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback,
          minimum_blocked);
  Check(!savings_blocked.epochs[0U].converted_to_dense &&
            savings_blocked.epochs[0U].predicted_fallback_savings >
                0U &&
            savings_blocked.epochs[0U].fallback_reason ==
                OrbitFallbackDecisionReason::
                    kDenseSavingsBelowMinimum,
        "strict minimum savings can reject a lower dense prediction");

  Check(dense.epochs[0U]
                .predicted_sparse_current_cost.routed_bytes == 0U &&
            dense.epochs[0U]
                    .predicted_sparse_current_cost.migration_bytes ==
            2U * 64U &&
            dense.epochs[0U]
                    .predicted_sparse_current_cost.messages == 2U &&
            dense.epochs[0U]
                    .predicted_sparse_current_cost.metadata_bytes ==
                2U * ((8U * 32U) + (2U * 32U)) &&
            dense.epochs[0U]
                    .predicted_dense_suffix_cost.routed_bytes ==
                0U &&
            dense.epochs[0U]
                    .predicted_dense_suffix_cost.metadata_bytes == 0U &&
            dense.epochs[0U]
                    .predicted_dense_suffix_cost.conversion_bytes ==
                (4U * 64U) + (8U * 64U) &&
            dense.epochs[0U].fallback_sparse_epochs_considered == 2U &&
            dense.epochs[0U].fallback_dense_epochs_considered == 2U,
        "equal-horizon fallback prediction charges disjoint migrations, "
        "full conversion, and no sparse metadata for dense execution");
  CheckPredictedCostIdentity(
      dense.epochs[0U].predicted_sparse_current_cost, options,
      "predicted sparse current action");
  CheckPredictedCostIdentity(
      dense.epochs[0U].predicted_dense_suffix_cost, options,
      "predicted dense suffix action");

  OrbitPolicyOptions rebound = options;
  ++rebound.fallback_migration_byte_weight;
  const OrbitPolicyReplayResult rebound_replay =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback, rebound);
  Check(rebound_replay.policy_digest != dense.policy_digest &&
            rebound_replay.epochs[0U].decision_digest !=
                dense.epochs[0U].decision_digest &&
            rebound_replay.epochs[0U]
                    .predicted_sparse_current_cost.migration_cost !=
                dense.epochs[0U]
                    .predicted_sparse_current_cost.migration_cost,
        "manifest coefficient changes bind policy, predicted "
        "components, and decision digests");
}

SealedOrbitSemanticTrace RepresentationFootprintTrace() {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 4U;
  trace.block_bytes = 64U;
  trace.rank_count = 2U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing,
            "gate:representation-boundary", {0U, 1U, 2U}, {0U},
            {Orbit(1U, {0U, 1U, 2U, 3U}, 5U)}, 3U),
      Epoch(1U, GateSemanticClass::kDiagonal,
            "gate:sparse-after-fallback", {0U}, {0U},
            {Orbit(2U, {0U}, 3U)}, 0U),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestCurrentRepresentationFootprintFallback() {
  const SealedOrbitSemanticTrace trace =
      RepresentationFootprintTrace();
  OrbitPolicyOptions boundary;
  boundary.fallback_density_numerator = 1U;
  boundary.fallback_density_denominator = 2U;
  boundary.metadata_bytes_per_block = 0U;
  boundary.metadata_bytes_per_orbit = 64U;

  const OrbitPolicyReplayResult converted =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback, boundary);
  const auto& first = converted.epochs[0U];
  Check(first.fallback_density_guard_passed &&
            first.fallback_sparse_representation_bytes == 256U &&
            first.fallback_dense_representation_bytes == 256U &&
            first.predicted_sparse_current_cost.total_cost <
                first.predicted_dense_suffix_cost.total_cost &&
            first.converted_to_dense &&
            first.fallback_reason ==
                OrbitFallbackDecisionReason::
                    kSparseRepresentationNotSmaller,
        "equal sparse and dense representation footprints authorize "
        "fallback independently of the six-term suffix delta");
  Check(converted.epochs[1U].dense_before &&
            converted.epochs[1U].dense_after &&
            !converted.epochs[1U].converted_to_dense &&
            converted.epochs[1U].fallback_reason ==
                OrbitFallbackDecisionReason::
                    kOneWayDenseAlreadyCommitted &&
            converted.epochs[1U]
                    .fallback_sparse_representation_bytes == 0U &&
            converted.epochs[1U]
                    .fallback_dense_representation_bytes == 0U,
        "representation-triggered fallback remains a one-way dense "
        "commit even when the later support is sparse");

  OrbitPolicyOptions below = boundary;
  below.metadata_bytes_per_orbit = 63U;
  const OrbitPolicyReplayResult retained =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kSparseToDenseFallback, below);
  Check(!retained.epochs[0U].converted_to_dense &&
            retained.epochs[0U]
                    .fallback_sparse_representation_bytes == 255U &&
            retained.epochs[0U]
                    .fallback_dense_representation_bytes == 256U &&
            retained.epochs[0U].fallback_reason ==
                OrbitFallbackDecisionReason::kSparseCostNotHigher,
        "one byte below the representation boundary preserves the "
        "symmetric-horizon cost decision");

  OrbitPolicyReplayResult tampered = converted;
  ++tampered.epochs[0U].fallback_sparse_representation_bytes;
  CheckThrows<std::invalid_argument>(
      [&trace, &boundary, &tampered] {
        sparseq::ValidateOrbitPolicyReplay(
            trace, tampered, boundary);
      },
      "representation-footprint tampering is rejected");
}

SealedOrbitSemanticTrace TopologyTrace() {
  SealedOrbitSemanticTrace trace;
  trace.logical_block_count = 8U;
  trace.block_bytes = 64U;
  trace.rank_count = 4U;
  trace.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:topology",
            {0U, 2U, 3U}, {0U, 2U, 3U},
            {Orbit(1U, {0U, 1U, 2U, 3U}, 17U)}),
  };
  return sparseq::SealOrbitSemanticTrace(std::move(trace));
}

void TestTopologyIsPrimaryCertifiedOwnerScore() {
  const SealedOrbitSemanticTrace trace = TopologyTrace();

  OrbitPolicyOptions uniform_options;
  uniform_options.certified_lookahead_epochs = 0U;
  uniform_options.topology_kind =
      OrbitPolicyTopologyKind::kUniform;
  const OrbitPolicyReplayResult uniform =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kCertifiedOrbitOwnership,
          uniform_options);

  OrbitPolicyOptions ring_options = uniform_options;
  ring_options.topology_kind = OrbitPolicyTopologyKind::kRing;
  ring_options.ring_hop_distance_cost = 1U;
  const OrbitPolicyReplayResult ring =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kCertifiedOrbitOwnership,
          ring_options);

  OrbitPolicyOptions hierarchy_options = uniform_options;
  hierarchy_options.topology_kind =
      OrbitPolicyTopologyKind::kTwoGroupHierarchy;
  hierarchy_options.hierarchy_intra_group_distance_cost = 1U;
  hierarchy_options.hierarchy_inter_group_distance_cost = 10U;
  const OrbitPolicyReplayResult hierarchy =
      sparseq::ReplayOrbitPolicy(
          trace, OrbitPolicyMode::kCertifiedOrbitOwnership,
          hierarchy_options);
  Check(uniform.epochs[0U].orbit_owner_ranks ==
            std::vector<std::uint32_t>{0U} &&
            ring.epochs[0U].orbit_owner_ranks ==
                std::vector<std::uint32_t>{1U} &&
            hierarchy.epochs[0U].orbit_owner_ranks ==
                std::vector<std::uint32_t>{0U},
        "uniform, ring, and two-group topology choose their "
        "deterministic minimum-distance owners");
  Check(ring.epochs[0U].orbit_owner_topology_costs ==
            std::vector<std::uint64_t>{2U} &&
            ring.epochs[0U].selected_topology_distance_cost == 2U &&
            hierarchy.epochs[0U].orbit_owner_topology_costs ==
                std::vector<std::uint64_t>{11U} &&
            hierarchy.epochs[0U]
                    .selected_topology_distance_cost == 11U,
        "certified decision exposes the selected topology score");
  Check(uniform.policy_digest != ring.policy_digest &&
            ring.policy_digest != hierarchy.policy_digest &&
            ring.epochs[0U].decision_digest !=
                hierarchy.epochs[0U].decision_digest,
        "topology kind and distance coefficients bind policy and "
        "decision digests");
  Check(std::string(sparseq::ToString(
            OrbitPolicyTopologyKind::kUniform)) == "uniform" &&
            sparseq::ToString(OrbitPolicyTopologyKind::kRing) ==
                std::string_view{"ring"} &&
            sparseq::ToString(
                OrbitPolicyTopologyKind::kTwoGroupHierarchy) ==
                std::string_view{"two_group_hierarchy"},
        "topology kinds have stable JSONL-friendly names");

  OrbitPolicyOptions overflowing = ring_options;
  overflowing.ring_hop_distance_cost =
      std::numeric_limits<std::uint64_t>::max();
  CheckThrows<std::overflow_error>(
      [&trace, &overflowing] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            trace, OrbitPolicyMode::kCertifiedOrbitOwnership,
            overflowing));
      },
      "topology distance multiplication rejects overflow");
}

void TestMalformedInputsAndOverflowFailClosed() {
  const SealedOrbitSemanticTrace valid = MainTrace();

  SealedOrbitSemanticTrace unsealed = valid;
  unsealed.digest.clear();
  CheckThrows<std::invalid_argument>(
      [&unsealed] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            unsealed, OrbitPolicyMode::kStaticSparseOwner));
      },
      "replay rejects an unsealed semantic trace");

  SealedOrbitSemanticTrace tampered = valid;
  tampered.epochs[0U].output_support.pop_back();
  CheckThrows<std::invalid_argument>(
      [&tampered] {
        sparseq::ValidateSealedOrbitSemanticTrace(tampered);
      },
      "replay rejects support changed after sealing");

  SealedOrbitSemanticTrace duplicate = valid;
  duplicate.digest.clear();
  duplicate.epochs[0U].orbits[1U].logical_block_ids.push_back(1U);
  std::sort(
      duplicate.epochs[0U].orbits[1U].logical_block_ids.begin(),
      duplicate.epochs[0U].orbits[1U].logical_block_ids.end());
  CheckThrows<std::invalid_argument>(
      [&duplicate] {
        static_cast<void>(
            sparseq::SealOrbitSemanticTrace(duplicate));
      },
      "sealing rejects a block assigned to two complete orbits");

  SealedOrbitSemanticTrace invalid_mask = valid;
  invalid_mask.digest.clear();
  invalid_mask.epochs[0U].external_target_mask = 3U;
  CheckThrows<std::invalid_argument>(
      [&invalid_mask] {
        static_cast<void>(
            sparseq::SealOrbitSemanticTrace(invalid_mask));
      },
      "sealing rejects gate-derived masks inconsistent with complete "
      "orbit geometry");

  SealedOrbitSemanticTrace stale_mask = valid;
  stale_mask.epochs[0U].external_target_mask = 3U;
  CheckThrows<std::invalid_argument>(
      [&stale_mask] {
        sparseq::ValidateSealedOrbitSemanticTrace(stale_mask);
      },
      "validation rejects a gate-derived mask changed after sealing");

  OrbitPolicyOptions invalid_options;
  invalid_options.fallback_density_denominator = 0U;
  CheckThrows<std::invalid_argument>(
      [&valid, &invalid_options] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            valid, OrbitPolicyMode::kSparseToDenseFallback,
            invalid_options));
      },
      "zero fallback denominator is rejected");
  CheckThrows<std::invalid_argument>(
      [&valid] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            valid, static_cast<OrbitPolicyMode>(99U)));
      },
      "unknown policy enum is rejected");
  OrbitPolicyOptions invalid_topology;
  invalid_topology.topology_kind =
      static_cast<OrbitPolicyTopologyKind>(99U);
  CheckThrows<std::invalid_argument>(
      [&valid, &invalid_topology] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            valid, OrbitPolicyMode::kCertifiedOrbitOwnership,
            invalid_topology));
      },
      "unknown topology enum is rejected");

  OrbitPolicyReplayResult corrupted =
      sparseq::ReplayOrbitPolicy(
          valid, OrbitPolicyMode::kStaticSparseOwner);
  ++corrupted.total_cost.total_charged_bytes;
  CheckThrows<std::invalid_argument>(
      [&valid, &corrupted] {
        sparseq::ValidateOrbitPolicyReplay(valid, corrupted);
      },
      "validator rejects a broken exact accounting identity");

  SealedOrbitSemanticTrace overflow;
  overflow.logical_block_count =
      std::numeric_limits<std::uint64_t>::max();
  overflow.block_bytes =
      std::numeric_limits<std::uint64_t>::max();
  overflow.rank_count = 2U;
  overflow.epochs = {
      Epoch(0U, GateSemanticClass::kMixing, "gate:overflow",
            {0U}, {0U},
            {Orbit(1U,
                   {0U, std::uint64_t{1} << 63U}, 1U)},
            std::uint64_t{1} << 63U),
  };
  overflow =
      sparseq::SealOrbitSemanticTrace(std::move(overflow));
  CheckThrows<std::overflow_error>(
      [&overflow] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            overflow, OrbitPolicyMode::kStaticSparseOwner));
      },
      "cross-range dense-static exchange rejects overflow");

  OrbitPolicyOptions metadata_overflow;
  metadata_overflow.metadata_bytes_per_block =
      std::numeric_limits<std::uint64_t>::max();
  CheckThrows<std::overflow_error>(
      [&valid, &metadata_overflow] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            valid, OrbitPolicyMode::kStaticSparseOwner,
            metadata_overflow));
      },
      "metadata accounting rejects overflow");

  OrbitPolicyOptions controller_overflow;
  controller_overflow.fallback_density_guard_enabled = false;
  controller_overflow.fallback_migration_byte_weight =
      std::numeric_limits<std::uint64_t>::max();
  const SealedOrbitSemanticTrace fallback = FallbackTrace();
  CheckThrows<std::overflow_error>(
      [&fallback, &controller_overflow] {
        static_cast<void>(sparseq::ReplayOrbitPolicy(
            fallback, OrbitPolicyMode::kSparseToDenseFallback,
            controller_overflow));
      },
      "fallback weighted-cost multiplication rejects overflow");

  Check(std::string(sparseq::ToString(
            OrbitFallbackDecisionReason::kDenseCostLower)) ==
            "dense_cost_lower" &&
            sparseq::ToString(
                OrbitFallbackDecisionReason::
                    kSparseRepresentationNotSmaller) ==
                std::string_view{
                    "sparse_representation_not_smaller"} &&
            sparseq::ToString(
                OrbitFallbackDecisionReason::
                    kDensityGuardBlocked) ==
                std::string_view{"density_guard_blocked"},
        "fallback reasons have stable evidence strings");
}

}  // namespace

int main() {
  TestAllSixModesAndSemanticNoninterference();
  TestBoundedLookaheadHasNoSupportLeakage();
  TestMonomialProjectionPreservesCardinality();
  TestDenseExchangeUsesOnlyGateSemanticsAndGeometry();
  TestOneWayDenseFallback();
  TestCurrentRepresentationFootprintFallback();
  TestTopologyIsPrimaryCertifiedOwnerScore();
  TestMalformedInputsAndOverflowFailClosed();

  if (failures != 0) {
    std::cerr << failures << " orbit policy test(s) failed\n";
    return 1;
  }
  std::cout << "orbit policy tests passed\n";
  return 0;
}
