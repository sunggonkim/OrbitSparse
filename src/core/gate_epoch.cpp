#include "sparseq/gate_epoch.hpp"

#include <array>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "sparseq/circuit_io.hpp"

namespace sparseq {

namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void HashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t index = 0U; index < size; ++index) {
    hash ^= bytes[index];
    hash *= kFnvPrime;
  }
}

void HashUint64(std::uint64_t& hash, std::uint64_t value) {
  std::array<unsigned char, 8U> little_endian{};
  for (std::size_t index = 0U; index < little_endian.size(); ++index) {
    little_endian[index] =
        static_cast<unsigned char>(value & std::uint64_t{0xffU});
    value >>= 8U;
  }
  HashBytes(hash, little_endian.data(), little_endian.size());
}

[[nodiscard]] std::uint64_t CheckedSizeToUint64(
    std::size_t value, std::string_view field) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint64_t>::max())) {
      throw std::overflow_error(std::string(field) +
                                " exceeds the stable digest encoding");
    }
  }
  return static_cast<std::uint64_t>(value);
}

void HashSize(std::uint64_t& hash, std::size_t value,
              std::string_view field) {
  HashUint64(hash, CheckedSizeToUint64(value, field));
}

void HashString(std::uint64_t& hash, std::string_view value,
                std::string_view field) {
  HashSize(hash, value.size(), field);
  HashBytes(hash, value.data(), value.size());
}

[[nodiscard]] std::uint64_t SemanticClassCode(
    GateSemanticClass semantic_class) {
  switch (semantic_class) {
    case GateSemanticClass::kDiagonal:
      return 0U;
    case GateSemanticClass::kMonomial:
      return 1U;
    case GateSemanticClass::kMixing:
      return 2U;
    case GateSemanticClass::kGenericFallback:
      return 3U;
  }
  throw std::invalid_argument("gate epoch has an invalid semantic class");
}

[[nodiscard]] bool IsFusible(
    GateSemanticClass semantic_class) noexcept {
  return semantic_class == GateSemanticClass::kDiagonal ||
         semantic_class == GateSemanticClass::kMonomial;
}

[[nodiscard]] std::string FormatDigest(std::string_view prefix,
                                       std::uint64_t hash) {
  std::ostringstream stream;
  stream << prefix << std::hex << std::setfill('0') << std::setw(16)
         << hash;
  return stream.str();
}

[[nodiscard]] std::string ComputeEpochDigest(const GateEpoch& epoch) {
  std::uint64_t hash = kFnvOffsetBasis;
  constexpr std::string_view kDomain = "sparseq-gate-epoch-v1";
  HashString(hash, kDomain, "gate epoch digest domain length");
  HashUint64(hash, SemanticClassCode(epoch.semantic_class));
  HashSize(hash, epoch.begin_gate_index,
           "gate epoch begin index");
  HashSize(hash, epoch.end_gate_index, "gate epoch end index");
  HashSize(hash, epoch.gate_semantic_digests.size(),
           "gate epoch digest count");
  for (const std::string& gate_digest :
       epoch.gate_semantic_digests) {
    HashString(hash, gate_digest, "gate semantic digest length");
  }
  return FormatDigest("fnv1a64-gate-epoch-v1:", hash);
}

[[nodiscard]] std::string ComputePlanDigest(
    const GateEpochPlan& plan) {
  std::uint64_t hash = kFnvOffsetBasis;
  constexpr std::string_view kDomain = "sparseq-gate-epoch-plan-v1";
  HashString(hash, kDomain, "gate epoch plan digest domain length");
  HashSize(hash, plan.source_gate_count,
           "gate epoch plan source gate count");
  HashSize(hash, plan.max_fused_gates,
           "gate epoch plan fusion bound");
  HashString(hash, plan.source_circuit_digest,
             "source circuit digest length");
  HashSize(hash, plan.epochs.size(), "gate epoch count");
  for (const GateEpoch& epoch : plan.epochs) {
    HashString(hash, epoch.digest, "gate epoch digest length");
  }
  return FormatDigest("fnv1a64-gate-epoch-plan-v1:", hash);
}

void ValidateFusionBound(std::size_t max_fused_gates) {
  if (max_fused_gates == 0U) {
    throw std::invalid_argument(
        "gate epoch max_fused_gates must be positive");
  }
}

}  // namespace

GateEpochPlan BuildGateEpochPlan(const Circuit& circuit,
                                 GateEpochBuilderOptions options) {
  ValidateFusionBound(options.max_fused_gates);

  GateEpochPlan plan;
  // CircuitDigest performs the complete circuit and gate validation before
  // epoch construction allocates or publishes a partial plan.
  plan.source_circuit_digest = CircuitDigest(circuit);
  plan.source_gate_count = circuit.gates.size();
  plan.max_fused_gates = options.max_fused_gates;
  plan.epochs.reserve(circuit.gates.size());

  std::size_t cursor = 0U;
  while (cursor < circuit.gates.size()) {
    const GateSemanticClass semantic_class =
        AnalyzeGateSemantics(circuit.gates[cursor]).primary_class;
    std::size_t end = cursor + 1U;
    if (IsFusible(semantic_class)) {
      while (end < circuit.gates.size() &&
             end - cursor < options.max_fused_gates &&
             AnalyzeGateSemantics(circuit.gates[end]).primary_class ==
                 semantic_class) {
        ++end;
      }
    }

    GateEpoch epoch;
    epoch.semantic_class = semantic_class;
    epoch.begin_gate_index = cursor;
    epoch.end_gate_index = end;
    epoch.gate_semantic_digests.reserve(end - cursor);
    for (std::size_t gate_index = cursor; gate_index < end;
         ++gate_index) {
      epoch.gate_semantic_digests.push_back(
          GateSemanticDigest(circuit.gates[gate_index]));
    }
    epoch.digest = ComputeEpochDigest(epoch);
    plan.epochs.push_back(std::move(epoch));
    cursor = end;
  }

  plan.digest = ComputePlanDigest(plan);
  return plan;
}

void ValidateGateEpochPlan(const Circuit& circuit,
                           const GateEpochPlan& plan) {
  ValidateFusionBound(plan.max_fused_gates);
  const std::string source_circuit_digest = CircuitDigest(circuit);
  if (plan.source_circuit_digest != source_circuit_digest) {
    throw std::invalid_argument(
        "gate epoch plan source circuit digest mismatch");
  }
  if (plan.source_gate_count != circuit.gates.size()) {
    throw std::invalid_argument(
        "gate epoch plan source gate count mismatch");
  }

  std::size_t cursor = 0U;
  for (const GateEpoch& epoch : plan.epochs) {
    static_cast<void>(SemanticClassCode(epoch.semantic_class));
    if (epoch.begin_gate_index != cursor) {
      throw std::invalid_argument(
          "gate epochs must provide contiguous source coverage");
    }
    if (epoch.end_gate_index <= epoch.begin_gate_index ||
        epoch.end_gate_index > plan.source_gate_count) {
      throw std::invalid_argument(
          "gate epoch has an invalid half-open source range");
    }

    const std::size_t gate_count =
        epoch.end_gate_index - epoch.begin_gate_index;
    if (IsFusible(epoch.semantic_class)) {
      if (gate_count > plan.max_fused_gates) {
        throw std::invalid_argument(
            "fused gate epoch exceeds max_fused_gates");
      }
    } else if (gate_count != 1U) {
      throw std::invalid_argument(
          "mixing and fallback gate epochs must be singleton");
    }
    if (epoch.gate_semantic_digests.size() != gate_count) {
      throw std::invalid_argument(
          "gate epoch ordered digest count does not match its range");
    }

    for (std::size_t offset = 0U; offset < gate_count; ++offset) {
      const std::size_t gate_index =
          epoch.begin_gate_index + offset;
      if (AnalyzeGateSemantics(circuit.gates[gate_index])
              .primary_class !=
          epoch.semantic_class) {
        throw std::invalid_argument(
            "gate epoch contains a different semantic class");
      }
      if (epoch.gate_semantic_digests[offset] !=
          GateSemanticDigest(circuit.gates[gate_index])) {
        throw std::invalid_argument(
            "gate epoch contains a noncanonical gate digest");
      }
    }

    if (epoch.digest != ComputeEpochDigest(epoch)) {
      throw std::invalid_argument("gate epoch digest mismatch");
    }
    if (IsFusible(epoch.semantic_class) &&
        gate_count < plan.max_fused_gates &&
        epoch.end_gate_index < plan.source_gate_count &&
        AnalyzeGateSemantics(
            circuit.gates[epoch.end_gate_index])
                .primary_class ==
            epoch.semantic_class) {
      throw std::invalid_argument(
          "gate epoch boundary is not maximal under its fusion bound");
    }
    cursor = epoch.end_gate_index;
  }

  if (cursor != plan.source_gate_count) {
    throw std::invalid_argument(
        "gate epochs do not cover the complete source circuit");
  }
  if (plan.digest != ComputePlanDigest(plan)) {
    throw std::invalid_argument("gate epoch plan digest mismatch");
  }
}

}  // namespace sparseq
