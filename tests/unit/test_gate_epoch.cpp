#include "sparseq/gate_epoch.hpp"
#include "sparseq/workloads.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using sparseq::Gate;
using sparseq::GateEpoch;
using sparseq::GateSemanticClass;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

template <class Exception, class Function>
void CheckThrows(Function&& function, const std::string& message) {
  try {
    std::forward<Function>(function)();
    Check(false, message + " (no exception)");
  } catch (const Exception&) {
  } catch (const std::exception& error) {
    Check(false, message + " (unexpected exception: " + error.what() +
                     ")");
  }
}

Gate GeneralMonomial(std::uint32_t target) {
  return {
      "general_monomial",
      {target},
      {},
      {
          {0.0, 0.0},
          std::polar(1.0, 0.37),
          std::polar(1.0, -0.23),
          {0.0, 0.0},
      },
  };
}

void TestTypedClassifierAndLegacyCalibration() {
  const Gate z = sparseq::PauliZ(0U);
  const sparseq::GateSemanticTraits z_traits =
      sparseq::AnalyzeGateSemantics(z);
  Check(z_traits.primary_class == GateSemanticClass::kDiagonal &&
            z_traits.exactly_diagonal && z_traits.monomial &&
            z_traits.signed_unit_monomial,
        "Z exposes diagonal primary semantics and overlapping monomial "
        "capabilities");
  Check(sparseq::GateAlgebraClass(z) == "signed_monomial",
        "typed diagonal precedence does not change legacy Z calibration");

  const Gate rz = sparseq::Rz(1U, 0.37);
  const sparseq::GateSemanticTraits rz_traits =
      sparseq::AnalyzeGateSemantics(rz);
  Check(rz_traits.primary_class == GateSemanticClass::kDiagonal &&
            rz_traits.exactly_diagonal && rz_traits.monomial &&
            !rz_traits.signed_unit_monomial &&
            sparseq::GateAlgebraClass(rz) == "general_diagonal",
        "general diagonal traits preserve the legacy calibration class");

  for (const Gate& gate :
       std::vector<Gate>{sparseq::PauliX(0U),
                         sparseq::PauliY(1U),
                         sparseq::Cnot(0U, 1U),
                         sparseq::Swap(0U, 1U)}) {
    const sparseq::GateSemanticTraits traits =
        sparseq::AnalyzeGateSemantics(gate);
    Check(traits.primary_class == GateSemanticClass::kMonomial &&
              !traits.exactly_diagonal && traits.monomial &&
              traits.signed_unit_monomial &&
              sparseq::GateAlgebraClass(gate) ==
                  "signed_monomial",
          gate.name + " has exact signed-monomial traits");
  }

  const Gate general_monomial = GeneralMonomial(0U);
  const sparseq::GateSemanticTraits general_traits =
      sparseq::AnalyzeGateSemantics(general_monomial);
  Check(general_traits.primary_class ==
                GateSemanticClass::kMonomial &&
            !general_traits.exactly_diagonal &&
            general_traits.monomial &&
            !general_traits.signed_unit_monomial &&
            sparseq::GateAlgebraClass(general_monomial) ==
                "general_monomial",
        "general complex monomial capability is classified exactly");

  for (const Gate& gate :
       std::vector<Gate>{sparseq::Hadamard(0U),
                         sparseq::Rx(1U, 0.41),
                         sparseq::Rbs(0U, 1U, -0.29)}) {
    const sparseq::GateSemanticTraits traits =
        sparseq::AnalyzeGateSemantics(gate);
    Check(traits.primary_class == GateSemanticClass::kMixing &&
              !traits.exactly_diagonal && !traits.monomial &&
              !traits.signed_unit_monomial &&
              sparseq::GateAlgebraClass(gate) == "mixing",
          gate.name + " is classified as mixing");
  }

  Gate malformed = sparseq::Hadamard(0U);
  malformed.matrix.pop_back();
  const sparseq::GateSemanticTraits fallback_traits =
      sparseq::AnalyzeGateSemantics(malformed);
  Check(fallback_traits.primary_class ==
                GateSemanticClass::kGenericFallback &&
            !fallback_traits.exactly_diagonal &&
            !fallback_traits.monomial &&
            !fallback_traits.signed_unit_monomial &&
            sparseq::GateAlgebraClass(malformed) == "mixing",
        "unsupported matrix shape fails closed without changing the legacy "
        "fallback string");

  Check(std::string_view{sparseq::ToString(
            GateSemanticClass::kDiagonal)} == "diagonal" &&
            sparseq::ToString(GateSemanticClass::kMonomial) ==
                std::string_view{"monomial"} &&
            sparseq::ToString(GateSemanticClass::kMixing) ==
                std::string_view{"mixing"} &&
            sparseq::ToString(
                GateSemanticClass::kGenericFallback) ==
                std::string_view{"generic_fallback"},
        "typed semantic classes have stable evidence strings");
}

sparseq::Circuit MixedCircuit() {
  sparseq::Circuit circuit{
      4U,
      0x5eedU,
      {
          sparseq::PauliZ(0U),
          sparseq::Rz(1U, 0.19),
          sparseq::Cz(1U, 2U),
          sparseq::PauliX(0U),
          sparseq::Cnot(0U, 1U),
          sparseq::Swap(2U, 3U),
          sparseq::Hadamard(0U),
          sparseq::Rx(1U, -0.31),
          sparseq::Rbs(2U, 3U, 0.27),
          sparseq::Rz(3U, -0.43),
      },
  };
  circuit.Validate();
  return circuit;
}

void CheckEpoch(const GateEpoch& epoch,
                GateSemanticClass semantic_class,
                std::size_t begin, std::size_t end,
                const sparseq::Circuit& circuit,
                const std::string& context) {
  Check(epoch.semantic_class == semantic_class &&
            epoch.begin_gate_index == begin &&
            epoch.end_gate_index == end,
        context + " has the expected class and source range");
  Check(epoch.gate_semantic_digests.size() == end - begin,
        context + " records one digest per source gate");
  for (std::size_t index = begin; index < end; ++index) {
    Check(epoch.gate_semantic_digests[index - begin] ==
              sparseq::GateSemanticDigest(circuit.gates[index]),
          context + " preserves ordered source-gate identity");
  }
  Check(epoch.digest.starts_with("fnv1a64-gate-epoch-v1:"),
        context + " uses the versioned stable digest domain");
}

void TestBoundedContiguousFusion() {
  const sparseq::Circuit circuit = MixedCircuit();
  sparseq::GateEpochBuilderOptions options;
  options.max_fused_gates = 2U;
  const sparseq::GateEpochPlan plan =
      sparseq::BuildGateEpochPlan(circuit, options);
  const sparseq::GateEpochPlan repeat =
      sparseq::BuildGateEpochPlan(circuit, options);

  Check(plan == repeat,
        "epoch boundaries and all digest fields are deterministic");
  Check(plan.source_gate_count == circuit.gates.size() &&
            plan.max_fused_gates == options.max_fused_gates &&
            plan.epochs.size() == 8U,
        "bounded builder emits the complete expected epoch count");
  Check(plan.digest.starts_with("fnv1a64-gate-epoch-plan-v1:"),
        "plan uses the versioned stable digest domain");

  CheckEpoch(plan.epochs[0U], GateSemanticClass::kDiagonal, 0U, 2U,
             circuit, "first bounded diagonal epoch");
  CheckEpoch(plan.epochs[1U], GateSemanticClass::kDiagonal, 2U, 3U,
             circuit, "diagonal cap remainder");
  CheckEpoch(plan.epochs[2U], GateSemanticClass::kMonomial, 3U, 5U,
             circuit, "first bounded monomial epoch");
  CheckEpoch(plan.epochs[3U], GateSemanticClass::kMonomial, 5U, 6U,
             circuit, "monomial cap remainder");
  CheckEpoch(plan.epochs[4U], GateSemanticClass::kMixing, 6U, 7U,
             circuit, "first singleton mixing boundary");
  CheckEpoch(plan.epochs[5U], GateSemanticClass::kMixing, 7U, 8U,
             circuit, "second singleton mixing boundary");
  CheckEpoch(plan.epochs[6U], GateSemanticClass::kMixing, 8U, 9U,
             circuit, "third singleton mixing boundary");
  CheckEpoch(plan.epochs[7U], GateSemanticClass::kDiagonal, 9U, 10U,
             circuit, "terminal diagonal epoch");

  sparseq::ValidateGateEpochPlan(circuit, plan);

  const sparseq::GateEpochPlan default_bound =
      sparseq::BuildGateEpochPlan(circuit);
  Check(default_bound.epochs.size() == 6U &&
            default_bound.epochs[0U].begin_gate_index == 0U &&
            default_bound.epochs[0U].end_gate_index == 3U &&
            default_bound.epochs[1U].begin_gate_index == 3U &&
            default_bound.epochs[1U].end_gate_index == 6U,
        "default bound maximally fuses each adjacent symbolic class");
  Check(default_bound.digest != plan.digest,
        "plan digest binds the configured fusion boundary");
}

void TestDigestSensitivityAndSignedZero() {
  sparseq::Circuit circuit{
      2U,
      17U,
      {sparseq::PauliX(0U), sparseq::Rz(1U, 0.23),
       sparseq::Hadamard(0U)},
  };
  sparseq::Circuit signed_zero = circuit;
  signed_zero.gates[0U].matrix[0U] = {-0.0, 0.0};
  const sparseq::GateEpochPlan canonical =
      sparseq::BuildGateEpochPlan(circuit);
  const sparseq::GateEpochPlan canonical_signed_zero =
      sparseq::BuildGateEpochPlan(signed_zero);
  Check(canonical.epochs == canonical_signed_zero.epochs,
        "ordered gate and epoch semantic digests canonicalize signed zero");
  Check(canonical.source_circuit_digest !=
                canonical_signed_zero.source_circuit_digest &&
            canonical.digest != canonical_signed_zero.digest,
        "plan digest retains the existing source CircuitDigest identity");

  sparseq::Circuit reordered = circuit;
  std::swap(reordered.gates[0U], reordered.gates[1U]);
  const sparseq::GateEpochPlan reordered_plan =
      sparseq::BuildGateEpochPlan(reordered);
  Check(reordered_plan.digest != canonical.digest &&
            reordered_plan.source_circuit_digest !=
                canonical.source_circuit_digest,
        "plan digest binds source gate order");

  sparseq::Circuit renamed = circuit;
  renamed.gates[0U].name = "renamed_x";
  Check(sparseq::BuildGateEpochPlan(renamed).digest !=
            canonical.digest,
        "plan digest binds canonical gate semantic identity");
}

void TestValidationAndOverflowGuards() {
  const sparseq::Circuit circuit = MixedCircuit();

  sparseq::GateEpochBuilderOptions zero_bound;
  zero_bound.max_fused_gates = 0U;
  CheckThrows<std::invalid_argument>(
      [&circuit, zero_bound] {
        static_cast<void>(
            sparseq::BuildGateEpochPlan(circuit, zero_bound));
      },
      "zero fusion bound is rejected");

  sparseq::Circuit invalid = circuit;
  invalid.gates[0U].matrix.pop_back();
  CheckThrows<std::invalid_argument>(
      [&invalid] {
        static_cast<void>(sparseq::BuildGateEpochPlan(invalid));
      },
      "invalid source circuit is rejected before planning");

  sparseq::GateEpochBuilderOptions options;
  options.max_fused_gates = 2U;
  const sparseq::GateEpochPlan valid =
      sparseq::BuildGateEpochPlan(circuit, options);

  sparseq::GateEpochPlan overflowed_range = valid;
  overflowed_range.epochs[0U].end_gate_index =
      std::numeric_limits<std::size_t>::max();
  CheckThrows<std::invalid_argument>(
      [&circuit, &overflowed_range] {
        sparseq::ValidateGateEpochPlan(circuit, overflowed_range);
      },
      "range validation rejects SIZE_MAX before subtraction");

  sparseq::GateEpochPlan reversed_range = valid;
  reversed_range.epochs[0U].begin_gate_index =
      reversed_range.epochs[0U].end_gate_index;
  CheckThrows<std::invalid_argument>(
      [&circuit, &reversed_range] {
        sparseq::ValidateGateEpochPlan(circuit, reversed_range);
      },
      "range validation rejects an empty or reversed epoch");

  sparseq::GateEpochPlan nonmaximal = valid;
  nonmaximal.max_fused_gates = 3U;
  CheckThrows<std::invalid_argument>(
      [&circuit, &nonmaximal] {
        sparseq::ValidateGateEpochPlan(circuit, nonmaximal);
      },
      "validator rejects a nonmaximal same-class boundary");

  sparseq::GateEpochPlan missing_tail = valid;
  missing_tail.epochs.pop_back();
  CheckThrows<std::invalid_argument>(
      [&circuit, &missing_tail] {
        sparseq::ValidateGateEpochPlan(circuit, missing_tail);
      },
      "validator rejects incomplete circuit coverage");

  sparseq::GateEpochPlan tampered_gate_digest = valid;
  tampered_gate_digest.epochs[0U].gate_semantic_digests[0U] =
      "fnv1a64-gate-v1:0000000000000000";
  CheckThrows<std::invalid_argument>(
      [&circuit, &tampered_gate_digest] {
        sparseq::ValidateGateEpochPlan(circuit,
                                       tampered_gate_digest);
      },
      "validator rejects a noncanonical ordered gate digest");

  sparseq::GateEpochPlan tampered_plan_digest = valid;
  tampered_plan_digest.digest =
      "fnv1a64-gate-epoch-plan-v1:0000000000000000";
  CheckThrows<std::invalid_argument>(
      [&circuit, &tampered_plan_digest] {
        sparseq::ValidateGateEpochPlan(circuit,
                                       tampered_plan_digest);
      },
      "validator rejects a plan digest mismatch");

  const sparseq::Circuit empty{0U, 9U, {}};
  const sparseq::GateEpochPlan empty_plan =
      sparseq::BuildGateEpochPlan(empty);
  Check(empty_plan.source_gate_count == 0U &&
            empty_plan.epochs.empty() && !empty_plan.digest.empty(),
        "empty circuit has a deterministic valid plan");
  sparseq::ValidateGateEpochPlan(empty, empty_plan);
}

}  // namespace

int main() {
  TestTypedClassifierAndLegacyCalibration();
  TestBoundedContiguousFusion();
  TestDigestSensitivityAndSignedZero();
  TestValidationAndOverflowGuards();

  if (failures != 0) {
    std::cerr << failures << " gate epoch test(s) failed\n";
    return 1;
  }
  std::cout << "gate epoch tests passed\n";
  return 0;
}
