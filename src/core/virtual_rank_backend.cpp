#include "sparseq/virtual_rank_backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "sparseq/exact_orbit_executor.hpp"

namespace sparseq::orbitscale {
namespace {

constexpr std::uint32_t kMaximumQubits = 62U;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

[[nodiscard]] std::uint64_t PowerOfTwo(std::uint32_t exponent) {
  if (exponent >= std::numeric_limits<std::uint64_t>::digits) {
    throw std::overflow_error("virtual-rank state dimension exceeds uint64_t");
  }
  return std::uint64_t{1} << exponent;
}

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t left,
                                       std::uint64_t right,
                                       std::string_view field) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw std::overflow_error(std::string(field) + " counter overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(std::uint64_t left,
                                            std::uint64_t right,
                                            std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " counter overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint64_t NextVersion(std::uint64_t current,
                                        std::string_view field) {
  return CheckedAdd(current, 1U, field);
}

void HashByte(std::uint64_t& hash, std::uint8_t byte) noexcept {
  hash ^= byte;
  hash *= kFnvPrime;
}

template <typename Integer>
void HashInteger(std::uint64_t& hash, Integer value) noexcept {
  using Unsigned = std::make_unsigned_t<Integer>;
  const Unsigned bits = static_cast<Unsigned>(value);
  for (std::size_t index = 0U; index < sizeof(Unsigned); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(
                       (bits >> (index * 8U)) & Unsigned{0xffU}));
  }
}

void HashComplex(std::uint64_t& hash,
                 const std::complex<double>& value) noexcept {
  HashInteger(hash, std::bit_cast<std::uint64_t>(value.real()));
  HashInteger(hash, std::bit_cast<std::uint64_t>(value.imag()));
}

[[nodiscard]] std::uint64_t PayloadChecksum(
    const LogicalBlockPayload& payload) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashInteger(hash, static_cast<std::uint64_t>(payload.size()));
  for (const std::complex<double>& amplitude : payload) {
    HashComplex(hash, amplitude);
  }
  return hash;
}

[[nodiscard]] bool PayloadBitwiseEqual(
    const LogicalBlockPayload& left,
    const LogicalBlockPayload& right) noexcept {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t index = 0U; index < left.size(); ++index) {
    if (std::bit_cast<std::uint64_t>(left[index].real()) !=
            std::bit_cast<std::uint64_t>(right[index].real()) ||
        std::bit_cast<std::uint64_t>(left[index].imag()) !=
            std::bit_cast<std::uint64_t>(right[index].imag())) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::string HexDigest(std::uint64_t value) {
  std::ostringstream stream;
  stream << std::hex << std::setw(16) << std::setfill('0') << value;
  return stream.str();
}

template <typename Real>
[[nodiscard]] bool IsExactZero(
    const std::complex<Real>& value) noexcept {
  return value.real() == Real{0} && value.imag() == Real{0};
}

template <typename Real>
[[nodiscard]] LogicalBlockMap PackNativeState(
    std::span<const std::complex<double>> state,
    std::uint64_t block_size) {
  using Complex = std::complex<Real>;
  LogicalBlockMap blocks;
  const std::uint64_t state_size =
      static_cast<std::uint64_t>(state.size());
  for (std::uint64_t begin = 0U; begin < state_size;
       begin += block_size) {
    std::vector<Complex> native(
        static_cast<std::size_t>(block_size));
    bool block_has_nonzero = false;
    for (std::uint64_t offset = 0U; offset < block_size; ++offset) {
      const auto& source =
          state[static_cast<std::size_t>(begin + offset)];
      Complex value{static_cast<Real>(source.real()),
                    static_cast<Real>(source.imag())};
      block_has_nonzero =
          block_has_nonzero || !IsExactZero(value);
      native[static_cast<std::size_t>(offset)] = value;
    }
    if (!block_has_nonzero) {
      continue;
    }
    LogicalBlockPayload payload(
        static_cast<std::size_t>(block_size));
    for (std::size_t offset = 0U; offset < native.size(); ++offset) {
      payload[offset] = {
          static_cast<double>(native[offset].real()),
          static_cast<double>(native[offset].imag())};
    }
    blocks.emplace(begin / block_size, std::move(payload));
  }
  return blocks;
}

[[nodiscard]] std::uint64_t ExternalTargetMask(
    const Gate& gate, std::uint32_t block_bits) noexcept {
  std::uint64_t mask = 0U;
  for (const std::uint32_t target : gate.targets) {
    if (target >= block_bits) {
      mask |= std::uint64_t{1} << (target - block_bits);
    }
  }
  return mask;
}

[[nodiscard]] std::vector<std::uint64_t> OrbitMembers(
    std::uint64_t orbit_base, const Gate& gate,
    std::uint32_t block_bits) {
  std::vector<std::uint32_t> external_targets;
  for (const std::uint32_t target : gate.targets) {
    if (target >= block_bits) {
      external_targets.push_back(target - block_bits);
    }
  }
  const std::uint64_t member_count =
      PowerOfTwo(static_cast<std::uint32_t>(external_targets.size()));
  std::vector<std::uint64_t> members;
  members.reserve(static_cast<std::size_t>(member_count));
  for (std::uint64_t target_state = 0U; target_state < member_count;
       ++target_state) {
    std::uint64_t member = orbit_base;
    for (std::size_t position = 0U;
         position < external_targets.size(); ++position) {
      if ((target_state & (std::uint64_t{1} << position)) != 0U) {
        member |= std::uint64_t{1} << external_targets[position];
      }
    }
    members.push_back(member);
  }
  return members;
}

[[nodiscard]] std::uint32_t CanonicalOwner(
    const std::vector<std::uint64_t>& members,
    const std::map<std::uint64_t, VirtualOwnershipEntry>& directory) {
  std::uint32_t owner = std::numeric_limits<std::uint32_t>::max();
  for (const std::uint64_t member : members) {
    const auto found = directory.find(member);
    if (found != directory.end()) {
      owner = std::min(owner, found->second.owner_rank);
    }
  }
  if (owner == std::numeric_limits<std::uint32_t>::max()) {
    throw std::logic_error(
        "active block orbit has no authoritative input owner");
  }
  return owner;
}

[[nodiscard]] std::uint64_t TransactionId(
    std::uint64_t state_uuid_high, std::uint64_t state_uuid_low,
    std::uint64_t generation, std::uint64_t gate_index,
    std::uint64_t orbit_base, std::uint64_t attempt) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashInteger(hash, state_uuid_high);
  HashInteger(hash, state_uuid_low);
  HashInteger(hash, generation);
  HashInteger(hash, gate_index);
  HashInteger(hash, orbit_base);
  HashInteger(hash, attempt);
  return hash;
}

[[nodiscard]] std::uint64_t NativeBlockBytes(
    Precision precision, std::uint64_t block_size) {
  const std::uint64_t complex_bytes =
      precision == Precision::kFp32 ? 8U : 16U;
  return CheckedMultiply(block_size, complex_bytes,
                         "native block bytes");
}

}  // namespace

struct VirtualRankBackend::Impl {
  struct StoredPayload {
    VirtualOwnershipEntry ownership;
    LogicalBlockPayload payload;
    bool authoritative{true};
    bool resident{true};
  };

  std::uint64_t generation{};
  std::uint64_t next_fencing_token{1U};
  LogicalBlockMap blocks;
  std::map<std::uint64_t, VirtualOwnershipEntry> directory;
  std::vector<std::map<std::uint64_t, StoredPayload>> rank_stores;
  VirtualProtocolCounters counters;
  std::vector<VirtualEpochTrace> epoch_traces;
  std::vector<bool> consumed_faults;
  std::uint64_t pending_gate_index{
      std::numeric_limits<std::uint64_t>::max()};
  std::string pending_gate_digest;
  std::uint64_t pending_attempts{};
  std::uint64_t pending_aborts{};
  std::vector<VirtualFaultKind> pending_faults;
};

namespace {

void ValidateConfig(const VirtualRankBackendConfig& config) {
  if (config.virtual_ranks != 2U && config.virtual_ranks != 4U &&
      config.virtual_ranks != 8U) {
    throw std::invalid_argument(
        "virtual_ranks must be one of 2, 4, or 8");
  }
  if (config.maximum_attempts == 0U) {
    throw std::invalid_argument("maximum_attempts must be positive");
  }
  if (config.backend.precision != Precision::kFp32 &&
      config.backend.precision != Precision::kFp64) {
    throw std::invalid_argument(
        "virtual-rank backend requires FP32 or FP64");
  }
  for (std::size_t index = 0U; index < config.fault_script.size();
       ++index) {
    const VirtualFault& fault = config.fault_script[index];
    if (fault.kind == VirtualFaultKind::kNone) {
      throw std::invalid_argument(
          "fault script cannot contain kNone entries");
    }
    if (index != 0U &&
        config.fault_script[index - 1U].gate_index >
            fault.gate_index) {
      throw std::invalid_argument(
          "fault script must be sorted by gate index");
    }
  }
}

void BuildCommittedMetadata(
    VirtualRankBackend::Impl& impl, std::uint32_t rank_count,
    std::uint64_t generation, const LogicalBlockMap& blocks,
    const std::map<std::uint64_t, VirtualOwnershipEntry>* previous,
    const std::map<std::uint64_t, std::uint32_t>* requested_owners) {
  std::map<std::uint64_t, VirtualOwnershipEntry> directory;
  std::vector<std::map<std::uint64_t, VirtualRankBackend::Impl::StoredPayload>>
      rank_stores(rank_count);

  for (const auto& [logical_block, payload] : blocks) {
    const auto prior =
        previous == nullptr ? std::map<std::uint64_t,
                                      VirtualOwnershipEntry>::const_iterator{}
                            : previous->find(logical_block);
    const bool had_prior =
        previous != nullptr && prior != previous->end();
    std::uint32_t owner =
        static_cast<std::uint32_t>(logical_block % rank_count);
    if (requested_owners != nullptr) {
      const auto requested = requested_owners->find(logical_block);
      if (requested == requested_owners->end()) {
        throw std::logic_error(
            "candidate owner map omits an output block");
      }
      owner = requested->second;
    }
    if (owner >= rank_count) {
      throw std::logic_error("candidate owner rank is out of range");
    }

    VirtualOwnershipEntry entry;
    entry.logical_block_id = logical_block;
    entry.owner_rank = owner;
    entry.semantic_generation = generation;
    entry.payload_checksum = PayloadChecksum(payload);
    if (!had_prior) {
      entry.owner_epoch = 1U;
      entry.writer_fencing_token = impl.next_fencing_token;
      impl.next_fencing_token =
          NextVersion(impl.next_fencing_token, "fencing token");
      entry.payload_version = 1U;
    } else {
      entry.owner_epoch = prior->second.owner_epoch;
      entry.writer_fencing_token =
          prior->second.writer_fencing_token;
      if (prior->second.owner_rank != owner) {
        entry.owner_epoch =
            NextVersion(entry.owner_epoch, "owner epoch");
        entry.writer_fencing_token = impl.next_fencing_token;
        impl.next_fencing_token =
            NextVersion(impl.next_fencing_token, "fencing token");
      }
      entry.payload_version =
          NextVersion(prior->second.payload_version,
                      "payload version");
    }

    const auto [directory_iterator, inserted] =
        directory.emplace(logical_block, entry);
    if (!inserted) {
      throw std::logic_error("duplicate authoritative directory entry");
    }
    VirtualRankBackend::Impl::StoredPayload stored;
    stored.ownership = directory_iterator->second;
    stored.payload = payload;
    const auto [store_iterator, store_inserted] =
        rank_stores[owner].emplace(logical_block, std::move(stored));
    static_cast<void>(store_iterator);
    if (!store_inserted) {
      throw std::logic_error("duplicate authoritative rank-store entry");
    }
  }

  impl.generation = generation;
  impl.blocks = blocks;
  impl.directory = std::move(directory);
  impl.rank_stores = std::move(rank_stores);
}

[[nodiscard]] bool IsSemanticViolationFree(
    const VirtualProtocolCounters& counters) noexcept {
  return counters.false_zero_violations == 0U &&
         counters.duplicate_kernel_invocations == 0U &&
         counters.double_execution_violations == 0U &&
         counters.accepted_stale_messages == 0U &&
         counters.accepted_wrong_version_messages == 0U &&
         counters.lost_updates == 0U &&
         counters.authoritative_owner_conflicts == 0U &&
         counters.present_without_owner == 0U &&
         counters.unfenced_stale_writes == 0U &&
         counters.partial_epoch_publications == 0U &&
         counters.support_directory_digest_mismatches == 0U &&
         counters.absent_payload_objects == 0U &&
         counters.absent_directory_entries == 0U;
}

}  // namespace

std::string_view ToString(VirtualFaultKind kind) noexcept {
  switch (kind) {
    case VirtualFaultKind::kNone:
      return "none";
    case VirtualFaultKind::kDelayRoute:
      return "delay_route";
    case VirtualFaultKind::kDelayAcknowledgement:
      return "delay_acknowledgement";
    case VirtualFaultKind::kDuplicateRoute:
      return "duplicate_route";
    case VirtualFaultKind::kDuplicateExecution:
      return "duplicate_execution";
    case VirtualFaultKind::kDuplicateAcknowledgement:
      return "duplicate_acknowledgement";
    case VirtualFaultKind::kReorderExecuteBeforePrepare:
      return "reorder_execute_before_prepare";
    case VirtualFaultKind::kDropRoute:
      return "drop_route";
    case VirtualFaultKind::kDropAcknowledgement:
      return "drop_acknowledgement";
    case VirtualFaultKind::kStaleGeneration:
      return "stale_generation";
    case VirtualFaultKind::kStaleOwnerEpoch:
      return "stale_owner_epoch";
    case VirtualFaultKind::kStaleFencingToken:
      return "stale_fencing_token";
    case VirtualFaultKind::kWrongPayloadVersion:
      return "wrong_payload_version";
    case VirtualFaultKind::kChecksumCorruption:
      return "checksum_corruption";
    case VirtualFaultKind::kWrongBlockId:
      return "wrong_block_id";
    case VirtualFaultKind::kTargetAllocationFailure:
      return "target_allocation_failure";
    case VirtualFaultKind::kMigrationTransferFailure:
      return "migration_transfer_failure";
    case VirtualFaultKind::kMigrationDuringTransaction:
      return "migration_during_transaction";
    case VirtualFaultKind::kIncompleteDirectory:
      return "incomplete_directory";
    case VirtualFaultKind::kSupportDirectoryDigestMismatch:
      return "support_directory_digest_mismatch";
    case VirtualFaultKind::kPartialEpochPrepare:
      return "partial_epoch_prepare";
    case VirtualFaultKind::kFalseZeroProposal:
      return "false_zero_proposal";
  }
  return "unknown";
}

VirtualRankBackend::VirtualRankBackend(VirtualRankBackendConfig config)
    : config_(std::move(config)), impl_(std::make_unique<Impl>()) {
  ValidateConfig(config_);
  stats_.backend_name = "orbitscale_virtual_rank";
  stats_.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
}

VirtualRankBackend::~VirtualRankBackend() = default;

VirtualRankBackend::VirtualRankBackend(VirtualRankBackend&& other) noexcept =
    default;

VirtualRankBackend& VirtualRankBackend::operator=(
    VirtualRankBackend&& other) noexcept = default;

std::string_view VirtualRankBackend::name() const noexcept {
  return "orbitscale_virtual_rank";
}

Precision VirtualRankBackend::precision() const noexcept {
  return config_.backend.precision;
}

std::uint32_t VirtualRankBackend::num_qubits() const noexcept {
  return initialized_ ? num_qubits_ : 0U;
}

void VirtualRankBackend::Initialize(std::uint32_t num_qubits) {
  if (num_qubits > kMaximumQubits) {
    throw std::invalid_argument(
        "virtual-rank backend supports at most 62 qubits");
  }
  const std::uint32_t next_block_bits =
      std::min(config_.backend.block_bits, num_qubits);
  const std::uint64_t next_block_size =
      PowerOfTwo(next_block_bits);
  if (next_block_size >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max())) {
    throw std::length_error("logical block size does not fit size_t");
  }

  auto next_impl = std::make_unique<Impl>();
  next_impl->consumed_faults.assign(config_.fault_script.size(), false);
  LogicalBlockMap blocks;
  LogicalBlockPayload initial_payload(
      static_cast<std::size_t>(next_block_size));
  initial_payload.front() = {1.0, 0.0};
  blocks.emplace(0U, std::move(initial_payload));
  BuildCommittedMetadata(*next_impl, config_.virtual_ranks, 0U, blocks,
                         nullptr, nullptr);
  next_impl->epoch_traces.reserve(
      config_.backend.gate_trace_reserve);

  BackendStats next_stats;
  next_stats.backend_name = "orbitscale_virtual_rank";
  next_stats.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  next_stats.gate_traces.reserve(config_.backend.gate_trace_reserve);
  next_stats.peak_allocated_bytes =
      CheckedMultiply(
          static_cast<std::uint64_t>(blocks.size()),
          NativeBlockBytes(config_.backend.precision, next_block_size),
          "initial resident bytes");

  num_qubits_ = num_qubits;
  effective_block_bits_ = next_block_bits;
  block_size_ = next_block_size;
  impl_ = std::move(next_impl);
  stats_ = std::move(next_stats);
  initialized_ = true;
}

void VirtualRankBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before ImportState");
  }
  const std::uint64_t expected = PowerOfTwo(num_qubits_);
  if (state.size() != expected) {
    throw std::invalid_argument(
        "imported state length does not equal 2^num_qubits");
  }
  const LogicalBlockMap blocks =
      config_.backend.precision == Precision::kFp32
          ? PackNativeState<float>(state, block_size_)
          : PackNativeState<double>(state, block_size_);
  auto next_impl = std::make_unique<Impl>();
  next_impl->consumed_faults.assign(config_.fault_script.size(), false);
  BuildCommittedMetadata(*next_impl, config_.virtual_ranks, 0U, blocks,
                         nullptr, nullptr);
  next_impl->epoch_traces.reserve(
      config_.backend.gate_trace_reserve);

  BackendStats next_stats;
  next_stats.backend_name = "orbitscale_virtual_rank";
  next_stats.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  next_stats.gate_traces.reserve(config_.backend.gate_trace_reserve);
  next_stats.peak_allocated_bytes = CheckedMultiply(
      static_cast<std::uint64_t>(blocks.size()),
      NativeBlockBytes(config_.backend.precision, block_size_),
      "import resident bytes");

  impl_ = std::move(next_impl);
  stats_ = std::move(next_stats);
}

namespace {

struct AttemptFaults {
  std::vector<std::size_t> indices;
};

[[nodiscard]] AttemptFaults MatchingFaults(
    const VirtualRankBackendConfig& config,
    const VirtualRankBackend::Impl& impl, std::uint64_t gate_index,
    std::uint64_t orbit_ordinal) {
  AttemptFaults result;
  for (std::size_t index = 0U; index < config.fault_script.size();
       ++index) {
    const VirtualFault& fault = config.fault_script[index];
    if (!impl.consumed_faults[index] &&
        fault.gate_index == gate_index &&
        fault.matching_occurrence == orbit_ordinal) {
      result.indices.push_back(index);
    }
  }
  return result;
}

[[nodiscard]] AttemptFaults MatchingGateFaults(
    const VirtualRankBackendConfig& config,
    const VirtualRankBackend::Impl& impl, std::uint64_t gate_index) {
  AttemptFaults result;
  for (std::size_t index = 0U; index < config.fault_script.size();
       ++index) {
    if (!impl.consumed_faults[index] &&
        config.fault_script[index].gate_index == gate_index) {
      result.indices.push_back(index);
    }
  }
  return result;
}

[[nodiscard]] bool ConsumeFault(
    VirtualFaultKind kind, const VirtualRankBackendConfig& config,
    VirtualRankBackend::Impl& impl, const AttemptFaults& faults,
    VirtualEpochTrace& epoch_trace) {
  for (const std::size_t index : faults.indices) {
    if (!impl.consumed_faults[index] &&
        config.fault_script[index].kind == kind) {
      impl.consumed_faults[index] = true;
      epoch_trace.injected_faults.push_back(kind);
      impl.pending_faults.push_back(kind);
      epoch_trace.fault_detections =
          CheckedAdd(epoch_trace.fault_detections, 1U,
                     "fault detection");
      return true;
    }
  }
  return false;
}

void RecordAbort(VirtualRankBackend::Impl& impl) {
  impl.pending_aborts =
      CheckedAdd(impl.pending_aborts, 1U, "pending abort");
  impl.counters.retryable_aborts =
      CheckedAdd(impl.counters.retryable_aborts, 1U,
                 "retryable abort");
}

}  // namespace

GateAttemptOutcome VirtualRankBackend::TryApplyGate(const Gate& gate) {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before TryApplyGate");
  }
  gate.Validate(num_qubits_);
  const std::uint64_t gate_index = stats_.gates_applied;
  if (gate_index == std::numeric_limits<std::uint64_t>::max() ||
      impl_->generation == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error(
        "virtual-rank semantic generation overflow");
  }
  const std::string gate_digest = GateSemanticDigest(gate);
  if (impl_->pending_gate_index ==
      std::numeric_limits<std::uint64_t>::max()) {
    impl_->pending_gate_index = gate_index;
    impl_->pending_gate_digest = gate_digest;
  } else if (impl_->pending_gate_index != gate_index ||
             impl_->pending_gate_digest != gate_digest) {
    throw std::logic_error(
        "a retryable gate attempt must be retried before another gate");
  }
  impl_->pending_attempts =
      CheckedAdd(impl_->pending_attempts, 1U, "pending attempts");
  const std::uint64_t attempt = impl_->pending_attempts - 1U;

  const auto start = std::chrono::steady_clock::now();
  VirtualEpochTrace epoch_trace;
  epoch_trace.gate_index = gate_index;
  epoch_trace.gate_name = gate.name;
  epoch_trace.gate_semantic_digest = gate_digest;
  epoch_trace.semantic_class =
      AnalyzeGateSemantics(gate).primary_class;
  epoch_trace.external_target_mask =
      ExternalTargetMask(gate, effective_block_bits_);
  epoch_trace.input_generation = impl_->generation;
  epoch_trace.output_generation =
      NextVersion(impl_->generation, "semantic generation");
  epoch_trace.input_active_blocks =
      static_cast<std::uint64_t>(impl_->blocks.size());
  epoch_trace.input_support.reserve(impl_->blocks.size());
  for (const auto& [logical_block, payload] : impl_->blocks) {
    static_cast<void>(payload);
    epoch_trace.input_support.push_back(logical_block);
  }

  const std::uint64_t high_target_mask =
      epoch_trace.external_target_mask;
  std::set<std::uint64_t> orbit_bases;
  for (const auto& [logical_block, payload] : impl_->blocks) {
    static_cast<void>(payload);
    orbit_bases.insert(logical_block & ~high_target_mask);
  }

  LogicalBlockMap candidate_blocks;
  std::map<std::uint64_t, std::uint32_t> candidate_owners;
  std::uint64_t total_structural_zero_proposals = 0U;
  std::uint64_t total_false_zero_vetoes = 0U;
  std::uint64_t orbit_ordinal = 0U;
  std::uint64_t total_migrations = 0U;
  std::uint64_t total_migration_bytes = 0U;
  const std::uint64_t block_bytes =
      NativeBlockBytes(config_.backend.precision, block_size_);

  for (const std::uint64_t orbit_base : orbit_bases) {
    const std::vector<std::uint64_t> members =
        OrbitMembers(orbit_base, gate, effective_block_bits_);
    const std::uint32_t canonical_owner =
        CanonicalOwner(members, impl_->directory);
    const AttemptFaults faults =
        MatchingFaults(config_, *impl_, gate_index, orbit_ordinal);

    VirtualOrbitTrace orbit_trace;
    orbit_trace.canonical_orbit_id = orbit_base;
    orbit_trace.canonical_owner_rank = canonical_owner;
    orbit_trace.block_member_ids = members;
    orbit_trace.block_members =
        static_cast<std::uint64_t>(members.size());

    LogicalBlockMap orbit_inputs;
    for (const std::uint64_t member : members) {
      const auto payload = impl_->blocks.find(member);
      if (payload == impl_->blocks.end()) {
        continue;
      }
      ++orbit_trace.present_input_members;
      const auto owner = impl_->directory.find(member);
      if (owner == impl_->directory.end()) {
        ++impl_->counters.absent_directory_entries;
        ++impl_->counters.present_without_owner;
        throw std::logic_error(
            "committed support is missing a directory owner");
      }

      if (ConsumeFault(VirtualFaultKind::kIncompleteDirectory,
                       config_, *impl_, faults, epoch_trace)) {
        ++impl_->counters.rejected_incomplete_directory_lookups;
        RecordAbort(*impl_);
        return GateAttemptOutcome::kRetryableAbort;
      }
      if (ConsumeFault(VirtualFaultKind::kStaleGeneration,
                       config_, *impl_, faults, epoch_trace) ||
          ConsumeFault(VirtualFaultKind::kStaleOwnerEpoch,
                       config_, *impl_, faults, epoch_trace) ||
          ConsumeFault(VirtualFaultKind::kStaleFencingToken,
                       config_, *impl_, faults, epoch_trace)) {
        ++impl_->counters.rejected_stale_messages;
        ++orbit_trace.rejected_messages;
        RecordAbort(*impl_);
        return GateAttemptOutcome::kRetryableAbort;
      }
      if (ConsumeFault(VirtualFaultKind::kWrongPayloadVersion,
                       config_, *impl_, faults, epoch_trace)) {
        ++impl_->counters.rejected_wrong_version_messages;
        ++orbit_trace.rejected_messages;
        RecordAbort(*impl_);
        return GateAttemptOutcome::kRetryableAbort;
      }
      if (ConsumeFault(VirtualFaultKind::kChecksumCorruption,
                       config_, *impl_, faults, epoch_trace)) {
        ++impl_->counters.rejected_checksum_messages;
        ++orbit_trace.rejected_messages;
        RecordAbort(*impl_);
        return GateAttemptOutcome::kRetryableAbort;
      }
      if (ConsumeFault(VirtualFaultKind::kWrongBlockId,
                       config_, *impl_, faults, epoch_trace)) {
        ++impl_->counters.rejected_wrong_block_messages;
        ++orbit_trace.rejected_messages;
        RecordAbort(*impl_);
        return GateAttemptOutcome::kRetryableAbort;
      }

      const auto& owner_store =
          impl_->rank_stores.at(owner->second.owner_rank);
      const auto stored = owner_store.find(member);
      if (stored == owner_store.end() ||
          !stored->second.authoritative ||
          !stored->second.resident ||
          stored->second.ownership.payload_version !=
              owner->second.payload_version ||
          PayloadChecksum(stored->second.payload) !=
              owner->second.payload_checksum) {
        ++impl_->counters.lost_updates;
        throw std::logic_error(
            "committed owner payload failed version/checksum validation");
      }

      if (owner->second.owner_rank != canonical_owner) {
        orbit_trace.routed_input_members =
            CheckedAdd(orbit_trace.routed_input_members, 1U,
                       "routed input members");
        orbit_trace.routed_input_bytes =
            CheckedAdd(orbit_trace.routed_input_bytes, block_bytes,
                       "routed input bytes");
        orbit_trace.attempted_deliveries =
            CheckedAdd(orbit_trace.attempted_deliveries, 1U,
                       "attempted deliveries");
        epoch_trace.message_count =
            CheckedAdd(epoch_trace.message_count, 1U,
                       "message count");
        if (ConsumeFault(VirtualFaultKind::kDelayRoute, config_,
                         *impl_, faults, epoch_trace)) {
          ++impl_->counters.delayed_messages;
        }
        if (ConsumeFault(VirtualFaultKind::kDropRoute, config_,
                         *impl_, faults, epoch_trace)) {
          RecordAbort(*impl_);
          return GateAttemptOutcome::kRetryableAbort;
        }
        if (ConsumeFault(VirtualFaultKind::kDuplicateRoute,
                         config_, *impl_, faults, epoch_trace)) {
          ++impl_->counters.deduplicated_routes;
          orbit_trace.attempted_deliveries =
              CheckedAdd(orbit_trace.attempted_deliveries, 1U,
                         "duplicate route delivery");
          epoch_trace.message_count =
              CheckedAdd(epoch_trace.message_count, 1U,
                         "duplicate route message");
        }
        orbit_trace.accepted_deliveries =
            CheckedAdd(orbit_trace.accepted_deliveries, 1U,
                       "accepted deliveries");
      }
      orbit_inputs.emplace(member, payload->second);
    }

    if (ConsumeFault(VirtualFaultKind::kMigrationTransferFailure,
                     config_, *impl_, faults, epoch_trace) ||
        ConsumeFault(VirtualFaultKind::kMigrationDuringTransaction,
                     config_, *impl_, faults, epoch_trace)) {
      ++impl_->counters.migration_retries;
      RecordAbort(*impl_);
      return GateAttemptOutcome::kRetryableAbort;
    }
    if (ConsumeFault(VirtualFaultKind::kReorderExecuteBeforePrepare,
                     config_, *impl_, faults, epoch_trace)) {
      ++impl_->counters.rejected_phase_messages;
      ++orbit_trace.rejected_messages;
      RecordAbort(*impl_);
      return GateAttemptOutcome::kRetryableAbort;
    }
    if (ConsumeFault(VirtualFaultKind::kTargetAllocationFailure,
                     config_, *impl_, faults, epoch_trace)) {
      RecordAbort(*impl_);
      return GateAttemptOutcome::kRetryableAbort;
    }

    const std::uint64_t transaction_id = TransactionId(
        config_.state_uuid_high, config_.state_uuid_low,
        impl_->generation, gate_index, orbit_base, attempt);
    orbit_trace.transaction_id = transaction_id;
    orbit_trace.attempted_deliveries =
        CheckedAdd(orbit_trace.attempted_deliveries, 1U,
                   "execution request");
    epoch_trace.message_count =
        CheckedAdd(epoch_trace.message_count, 1U,
                   "execution request message");
    ++orbit_trace.kernel_invocations;
    const bool duplicate_execution =
        ConsumeFault(VirtualFaultKind::kDuplicateExecution,
                     config_, *impl_, faults, epoch_trace);
    if (duplicate_execution) {
      ++impl_->counters.deduplicated_execution_requests;
      orbit_trace.attempted_deliveries =
          CheckedAdd(orbit_trace.attempted_deliveries, 1U,
                     "duplicate execution request");
      epoch_trace.message_count =
          CheckedAdd(epoch_trace.message_count, 1U,
                     "duplicate execution message");
    }

    ExactOrbitExecutorConfig executor_config;
    executor_config.num_qubits = num_qubits_;
    executor_config.block_bits = effective_block_bits_;
    executor_config.precision = config_.backend.precision;
    executor_config.inject_false_zero_proposal =
        ConsumeFault(VirtualFaultKind::kFalseZeroProposal,
                     config_, *impl_, faults, epoch_trace);
    const auto kernel_start = std::chrono::steady_clock::now();
    const ExactOrbitExecutionResult orbit_result =
        ExecuteCompleteActiveOrbits(orbit_inputs, gate,
                                    executor_config);
    const auto kernel_end = std::chrono::steady_clock::now();
    const auto kernel_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            kernel_end - kernel_start)
            .count();
    if (kernel_ns < 0) {
      throw std::logic_error("steady clock moved backwards");
    }
    orbit_trace.local_kernel_time_ns =
        static_cast<std::uint64_t>(kernel_ns);
    ++orbit_trace.prepared_results;
    total_structural_zero_proposals = CheckedAdd(
        total_structural_zero_proposals,
        orbit_result.counters.structural_zero_proposals,
        "structural zero proposals");
    total_false_zero_vetoes = CheckedAdd(
        total_false_zero_vetoes,
        orbit_result.counters.false_zero_vetoes,
        "false-zero vetoes");
    impl_->counters.false_zero_vetoes = CheckedAdd(
        impl_->counters.false_zero_vetoes,
        orbit_result.counters.false_zero_vetoes,
        "protocol false-zero vetoes");
    impl_->counters.false_zero_violations = CheckedAdd(
        impl_->counters.false_zero_violations,
        orbit_result.counters.false_zero_violations,
        "protocol false-zero violations");

    for (const auto& [logical_block, payload] :
         orbit_result.output_blocks) {
      const auto [candidate_iterator, inserted] =
          candidate_blocks.emplace(logical_block, payload);
      static_cast<void>(candidate_iterator);
      if (!inserted) {
        ++impl_->counters.double_execution_violations;
        throw std::logic_error(
            "two complete block orbits produced the same output block");
      }
      candidate_owners.emplace(logical_block, canonical_owner);
      const auto prior = impl_->directory.find(logical_block);
      if (prior != impl_->directory.end() &&
          prior->second.owner_rank != canonical_owner) {
        total_migrations =
            CheckedAdd(total_migrations, 1U, "migration count");
        total_migration_bytes =
            CheckedAdd(total_migration_bytes, block_bytes,
                       "migration bytes");
      }
    }

    if (ConsumeFault(VirtualFaultKind::kPartialEpochPrepare,
                     config_, *impl_, faults, epoch_trace)) {
      RecordAbort(*impl_);
      return GateAttemptOutcome::kRetryableAbort;
    }
    if (ConsumeFault(VirtualFaultKind::kDelayAcknowledgement,
                     config_, *impl_, faults, epoch_trace)) {
      ++impl_->counters.delayed_messages;
    }
    if (ConsumeFault(VirtualFaultKind::kDropAcknowledgement,
                     config_, *impl_, faults, epoch_trace)) {
      RecordAbort(*impl_);
      return GateAttemptOutcome::kRetryableAbort;
    }
    if (ConsumeFault(VirtualFaultKind::kDuplicateAcknowledgement,
                     config_, *impl_, faults, epoch_trace)) {
      ++impl_->counters.deduplicated_acknowledgements;
      epoch_trace.message_count =
          CheckedAdd(epoch_trace.message_count, 1U,
                     "duplicate acknowledgement");
    }
    epoch_trace.message_count =
        CheckedAdd(epoch_trace.message_count, 1U,
                   "acknowledgement message");
    ++orbit_trace.committed_executions;
    epoch_trace.routed_state_bytes =
        CheckedAdd(epoch_trace.routed_state_bytes,
                   orbit_trace.routed_input_bytes,
                   "epoch routed bytes");
    epoch_trace.orbits.push_back(std::move(orbit_trace));
    ++orbit_ordinal;
  }

  const AttemptFaults commit_faults =
      MatchingGateFaults(config_, *impl_, gate_index);
  if (ConsumeFault(
          VirtualFaultKind::kSupportDirectoryDigestMismatch,
          config_, *impl_, commit_faults, epoch_trace)) {
    ++impl_->counters.rejected_support_directory_mismatches;
    RecordAbort(*impl_);
    return GateAttemptOutcome::kRetryableAbort;
  }

  // Prepare the entire next committed view in isolation. BuildCommittedMetadata
  // mutates only this candidate object; readers still observe impl_.
  auto candidate_impl = std::make_unique<Impl>();
  candidate_impl->generation = impl_->generation;
  candidate_impl->next_fencing_token = impl_->next_fencing_token;
  BuildCommittedMetadata(
      *candidate_impl, config_.virtual_ranks,
      epoch_trace.output_generation, candidate_blocks,
      &impl_->directory, &candidate_owners);

  epoch_trace.output_active_blocks =
      static_cast<std::uint64_t>(candidate_blocks.size());
  epoch_trace.output_support.reserve(candidate_blocks.size());
  for (const auto& [logical_block, payload] : candidate_blocks) {
    static_cast<void>(payload);
    epoch_trace.output_support.push_back(logical_block);
  }
  epoch_trace.migration_count = total_migrations;
  epoch_trace.migration_bytes = total_migration_bytes;
  epoch_trace.structural_zero_proposals =
      total_structural_zero_proposals;
  epoch_trace.false_zero_vetoes = total_false_zero_vetoes;
  epoch_trace.attempts = impl_->pending_attempts;
  epoch_trace.aborted_attempts = impl_->pending_aborts;
  epoch_trace.injected_faults = impl_->pending_faults;

  const auto end = std::chrono::steady_clock::now();
  GateTrace gate_trace;
  gate_trace.gate_index = static_cast<std::size_t>(gate_index);
  gate_trace.gate_name = gate.name;
  gate_trace.input_active_blocks = epoch_trace.input_active_blocks;
  gate_trace.active_blocks = epoch_trace.output_active_blocks;
  gate_trace.candidate_blocks =
      CheckedMultiply(
          static_cast<std::uint64_t>(orbit_bases.size()),
          PowerOfTwo(static_cast<std::uint32_t>(
              std::count_if(
                  gate.targets.begin(), gate.targets.end(),
                  [this](std::uint32_t target) {
                    return target >= effective_block_bits_;
                  }))),
          "candidate block count");
  gate_trace.support_proof =
      SupportProofKind::kPostGateExactReduction;
  gate_trace.structural_zero_authority =
      StructuralZeroAuthority::kExactCandidatePayloadWitness;
  gate_trace.structural_zero_decisions =
      total_structural_zero_proposals;
  gate_trace.structural_false_zero_events =
      total_false_zero_vetoes;
  gate_trace.data_motion = DataMotionKind::kSparsePayloadKernel;
  gate_trace.payload_stationary = false;
  gate_trace.payload_traffic_exact = true;
  gate_trace.payload_bytes_read =
      CheckedMultiply(epoch_trace.input_active_blocks, block_bytes,
                      "payload bytes read");
  gate_trace.payload_bytes_written =
      CheckedMultiply(epoch_trace.output_active_blocks, block_bytes,
                      "payload bytes written");
  gate_trace.allocated_bytes = gate_trace.payload_bytes_written;
  gate_trace.elapsed_ns =
      std::chrono::duration<double, std::nano>(end - start).count();

  // Reserve every fallible telemetry append before the linearization point.
  if (stats_.gate_traces.size() == stats_.gate_traces.max_size() ||
      impl_->epoch_traces.size() == impl_->epoch_traces.max_size()) {
    throw std::length_error("virtual-rank trace capacity exhausted");
  }
  if (stats_.gate_traces.size() == stats_.gate_traces.capacity()) {
    stats_.gate_traces.reserve(
        CheckedAdd(
            static_cast<std::uint64_t>(stats_.gate_traces.size()), 1U,
            "gate trace reserve"));
  }
  if (impl_->epoch_traces.size() == impl_->epoch_traces.capacity()) {
    impl_->epoch_traces.reserve(
        CheckedAdd(
            static_cast<std::uint64_t>(impl_->epoch_traces.size()), 1U,
            "epoch trace reserve"));
  }

  // Atomic semantic publication: all prepared maps are moved together, then
  // the old generation becomes unreachable. Detection telemetry remains on
  // the long-lived Impl.
  impl_->generation = candidate_impl->generation;
  impl_->next_fencing_token =
      candidate_impl->next_fencing_token;
  impl_->blocks = std::move(candidate_impl->blocks);
  impl_->directory = std::move(candidate_impl->directory);
  impl_->rank_stores = std::move(candidate_impl->rank_stores);

  stats_.peak_allocated_bytes =
      std::max(stats_.peak_allocated_bytes, gate_trace.allocated_bytes);
  stats_.structural_zero_decisions = CheckedAdd(
      stats_.structural_zero_decisions,
      gate_trace.structural_zero_decisions,
      "backend structural zero decisions");
  stats_.structural_false_zero_events = CheckedAdd(
      stats_.structural_false_zero_events,
      gate_trace.structural_false_zero_events,
      "backend structural false-zero events");
  stats_.gates_applied =
      CheckedAdd(stats_.gates_applied, 1U, "gates applied");
  stats_.total_elapsed_ns += gate_trace.elapsed_ns;
  stats_.gate_traces.push_back(std::move(gate_trace));
  impl_->epoch_traces.push_back(std::move(epoch_trace));

  impl_->pending_gate_index =
      std::numeric_limits<std::uint64_t>::max();
  impl_->pending_gate_digest.clear();
  impl_->pending_attempts = 0U;
  impl_->pending_aborts = 0U;
  impl_->pending_faults.clear();

  if (!ValidateCommittedView()) {
    ++impl_->counters.partial_epoch_publications;
    throw std::logic_error(
        "virtual-rank committed view failed post-commit validation");
  }
  return GateAttemptOutcome::kCommitted;
}

void VirtualRankBackend::ApplyGate(const Gate& gate) {
  for (std::uint32_t attempt = 0U;
       attempt < config_.maximum_attempts; ++attempt) {
    if (TryApplyGate(gate) == GateAttemptOutcome::kCommitted) {
      return;
    }
  }
  throw std::runtime_error(
      "virtual-rank gate exhausted retry budget");
}

std::complex<double> VirtualRankBackend::Amplitude(
    std::uint64_t index) const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before Amplitude");
  }
  const std::uint64_t state_size = PowerOfTwo(num_qubits_);
  if (index >= state_size) {
    throw std::out_of_range(
        "amplitude index is outside the state vector");
  }
  const std::uint64_t logical_block = index / block_size_;
  const auto block = impl_->blocks.find(logical_block);
  if (block == impl_->blocks.end()) {
    return {};
  }
  return block->second[static_cast<std::size_t>(index % block_size_)];
}

std::vector<std::complex<double>> VirtualRankBackend::ExportState() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before ExportState");
  }
  const std::uint64_t state_size = PowerOfTwo(num_qubits_);
  if (state_size > config_.backend.max_export_amplitudes ||
      state_size >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
    throw std::length_error(
        "virtual-rank state export exceeds configured limit");
  }
  std::vector<std::complex<double>> state(
      static_cast<std::size_t>(state_size));
  for (const auto& [logical_block, payload] : impl_->blocks) {
    const std::uint64_t begin = logical_block * block_size_;
    for (std::uint64_t offset = 0U; offset < block_size_; ++offset) {
      state[static_cast<std::size_t>(begin + offset)] =
          payload[static_cast<std::size_t>(offset)];
    }
  }
  return state;
}

std::vector<std::uint64_t> VirtualRankBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before Sample");
  }
  if (count == 0U) {
    return {};
  }
  const std::vector<std::complex<double>> state = ExportState();
  double maximum_component = 0.0;
  for (const std::complex<double>& amplitude : state) {
    if (!std::isfinite(amplitude.real()) ||
        !std::isfinite(amplitude.imag())) {
      throw std::domain_error(
          "cannot sample a state containing NaN or infinity");
    }
    maximum_component =
        std::max({maximum_component, std::abs(amplitude.real()),
                  std::abs(amplitude.imag())});
  }
  if (maximum_component == 0.0) {
    throw std::domain_error(
        "cannot sample a zero-norm state");
  }
  std::vector<double> cumulative(state.size());
  double total = 0.0;
  double compensation = 0.0;
  for (std::size_t index = 0U; index < state.size(); ++index) {
    const double real = state[index].real() / maximum_component;
    const double imaginary =
        state[index].imag() / maximum_component;
    const double weight = real * real + imaginary * imaginary;
    const double corrected = weight - compensation;
    const double next = total + corrected;
    compensation = (next - total) - corrected;
    total = next;
    cumulative[index] = total;
  }
  if (!(total > 0.0) || !std::isfinite(total)) {
    throw std::domain_error(
        "virtual-rank state norm is not sampleable");
  }
  std::vector<std::uint64_t> samples(count);
  std::mt19937_64 generator(seed);
  for (std::uint64_t& sample : samples) {
    const double unit =
        std::generate_canonical<double, 64>(generator);
    const double draw = unit * total;
    auto selected =
        std::upper_bound(cumulative.begin(), cumulative.end(), draw);
    if (selected == cumulative.end()) {
      selected = std::prev(cumulative.end());
    }
    sample = static_cast<std::uint64_t>(
        std::distance(cumulative.begin(), selected));
  }
  return samples;
}

const BackendStats& VirtualRankBackend::stats() const noexcept {
  return stats_;
}

std::uint64_t VirtualRankBackend::committed_generation() const noexcept {
  return impl_ == nullptr ? 0U : impl_->generation;
}

std::vector<std::uint64_t> VirtualRankBackend::support_snapshot() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before support_snapshot");
  }
  std::vector<std::uint64_t> support;
  support.reserve(impl_->blocks.size());
  for (const auto& [logical_block, payload] : impl_->blocks) {
    static_cast<void>(payload);
    support.push_back(logical_block);
  }
  return support;
}

std::vector<VirtualOwnershipEntry>
VirtualRankBackend::directory_snapshot() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before directory_snapshot");
  }
  std::vector<VirtualOwnershipEntry> result;
  result.reserve(impl_->directory.size());
  for (const auto& [logical_block, entry] : impl_->directory) {
    static_cast<void>(logical_block);
    result.push_back(entry);
  }
  return result;
}

std::vector<VirtualRankStoreEntry>
VirtualRankBackend::rank_store_snapshot() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before rank_store_snapshot");
  }
  std::vector<VirtualRankStoreEntry> result;
  for (std::size_t rank = 0U; rank < impl_->rank_stores.size(); ++rank) {
    for (const auto& [logical_block, stored] :
         impl_->rank_stores[rank]) {
      static_cast<void>(logical_block);
      VirtualRankStoreEntry entry;
      entry.rank = static_cast<std::uint32_t>(rank);
      entry.ownership = stored.ownership;
      entry.authoritative = stored.authoritative;
      entry.resident = stored.resident;
      result.push_back(entry);
    }
  }
  return result;
}

std::string VirtualRankBackend::committed_semantic_digest() const {
  if (!initialized_ || impl_ == nullptr) {
    throw std::logic_error(
        "Initialize must be called before committed_semantic_digest");
  }
  std::uint64_t hash = kFnvOffset;
  HashInteger(hash, config_.state_uuid_high);
  HashInteger(hash, config_.state_uuid_low);
  HashInteger(hash, impl_->generation);
  for (const auto& [logical_block, payload] : impl_->blocks) {
    HashInteger(hash, logical_block);
    const auto directory = impl_->directory.find(logical_block);
    if (directory == impl_->directory.end()) {
      throw std::logic_error(
          "semantic digest observed missing directory entry");
    }
    HashInteger(hash, directory->second.owner_rank);
    HashInteger(hash, directory->second.owner_epoch);
    HashInteger(hash, directory->second.writer_fencing_token);
    HashInteger(hash, directory->second.payload_version);
    HashInteger(hash, directory->second.payload_checksum);
    for (const std::complex<double>& amplitude : payload) {
      HashComplex(hash, amplitude);
    }
  }
  return HexDigest(hash);
}

bool VirtualRankBackend::ValidateCommittedView() const noexcept {
  try {
    if (!initialized_ || impl_ == nullptr ||
        impl_->rank_stores.size() != config_.virtual_ranks ||
        impl_->blocks.size() != impl_->directory.size()) {
      return false;
    }
    std::size_t store_entries = 0U;
    for (const auto& store : impl_->rank_stores) {
      store_entries += store.size();
    }
    if (store_entries != impl_->blocks.size()) {
      return false;
    }
    for (const auto& [logical_block, payload] : impl_->blocks) {
      bool has_nonzero = false;
      for (const std::complex<double>& amplitude : payload) {
        has_nonzero =
            has_nonzero || !IsExactZero(amplitude);
      }
      if (!has_nonzero) {
        return false;
      }
      const auto directory = impl_->directory.find(logical_block);
      if (directory == impl_->directory.end() ||
          directory->second.logical_block_id != logical_block ||
          directory->second.semantic_generation != impl_->generation ||
          directory->second.owner_rank >= config_.virtual_ranks ||
          directory->second.payload_checksum !=
              PayloadChecksum(payload)) {
        return false;
      }
      const auto& store =
          impl_->rank_stores[directory->second.owner_rank];
      const auto stored = store.find(logical_block);
      if (stored == store.end() || !stored->second.authoritative ||
          !stored->second.resident ||
          stored->second.ownership.owner_rank !=
              directory->second.owner_rank ||
          stored->second.ownership.owner_epoch !=
              directory->second.owner_epoch ||
          stored->second.ownership.writer_fencing_token !=
              directory->second.writer_fencing_token ||
          stored->second.ownership.payload_version !=
              directory->second.payload_version ||
          stored->second.ownership.payload_checksum !=
              directory->second.payload_checksum ||
          !PayloadBitwiseEqual(stored->second.payload, payload)) {
        return false;
      }
    }
    return IsSemanticViolationFree(impl_->counters);
  } catch (...) {
    return false;
  }
}

const VirtualProtocolCounters&
VirtualRankBackend::protocol_counters() const noexcept {
  return impl_->counters;
}

const std::vector<VirtualEpochTrace>&
VirtualRankBackend::epoch_traces() const noexcept {
  return impl_->epoch_traces;
}

}  // namespace sparseq::orbitscale
