#include <mpi.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifndef SPARSEQ_GIT_SHA
#define SPARSEQ_GIT_SHA "unknown"
#endif

#ifndef SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT
#define SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT "unknown"
#endif

namespace {

constexpr std::string_view kSchemaName =
    "sparseq.orbitscale.mpi_transport_calibration.v1";
constexpr std::uint32_t kSchemaVersion = 1U;
constexpr std::size_t kWireHeaderBytes = 64U;
constexpr std::uint64_t kWireMagic = 0x4f534d5049545231ULL;
constexpr int kMessageTag = 17031;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kMaximumSemanticPayloadBytes =
    std::uint64_t{1} << 30U;
constexpr std::uint64_t kMaximumMessageCount = std::uint64_t{1} << 16U;
constexpr std::uint32_t kMaximumRepetitions = 100000U;

struct Options {
  std::vector<std::uint64_t> semantic_payload_bytes{
      64U, 4096U, 65536U, 1048576U};
  std::vector<std::uint64_t> message_counts{1U, 4U, 16U};
  std::uint32_t warmups{10U};
  std::uint32_t repetitions{100U};
  std::string transport_label;
  bool help{};
  bool describe_schema{};
};

struct MessageExpectation {
  std::uint64_t cell_id{};
  std::uint64_t sample_id{};
  std::uint64_t message_index{};
  std::uint64_t message_count{};
  std::uint64_t payload_bytes{};
  std::uint64_t payload_checksum{};
};

struct PreparedMessages {
  std::vector<std::vector<std::byte>> outbound;
  std::vector<std::vector<std::byte>> inbound;
  std::vector<MessageExpectation> expectations;
  std::uint64_t aggregate_payload_checksum{};
};

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t left,
                                       std::uint64_t right,
                                       std::string_view field) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left + right;
}

[[nodiscard]] std::uint64_t CheckedMultiply(std::uint64_t left,
                                            std::uint64_t right,
                                            std::string_view field) {
  if (left != 0U &&
      right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(field) + " overflow");
  }
  return left * right;
}

[[nodiscard]] std::size_t CheckedSize(std::uint64_t value,
                                      std::string_view field) {
  if (value >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::length_error(std::string(field) + " does not fit size_t");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] int CheckedMpiCount(std::size_t value,
                                  std::string_view field) {
  if (value >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error(std::string(field) +
                            " exceeds the MPI int count interface");
  }
  return static_cast<int>(value);
}

void CheckMpi(int status, std::string_view operation) {
  if (status == MPI_SUCCESS) {
    return;
  }
  std::array<char, MPI_MAX_ERROR_STRING> error{};
  int length = 0;
  static_cast<void>(
      MPI_Error_string(status, error.data(), &length));
  std::string message(operation);
  message += " failed";
  if (length > 0) {
    message += ": ";
    message.append(error.data(), static_cast<std::size_t>(length));
  }
  throw std::runtime_error(message);
}

class MpiSession final {
 public:
  MpiSession(int& argc, char**& argv) {
    const int status = MPI_Init_thread(
        &argc, &argv, MPI_THREAD_FUNNELED, &provided_thread_level_);
    if (status != MPI_SUCCESS) {
      throw std::runtime_error("MPI_Init_thread failed");
    }
    active_ = true;
    const int handler_status =
        MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    if (handler_status != MPI_SUCCESS) {
      static_cast<void>(MPI_Finalize());
      active_ = false;
      throw std::runtime_error("MPI_Comm_set_errhandler failed");
    }
  }

  ~MpiSession() {
    if (!active_) {
      return;
    }
    int finalized = 0;
    if (MPI_Finalized(&finalized) == MPI_SUCCESS && finalized == 0) {
      static_cast<void>(MPI_Finalize());
    }
  }

  MpiSession(const MpiSession&) = delete;
  MpiSession& operator=(const MpiSession&) = delete;
  MpiSession(MpiSession&&) = delete;
  MpiSession& operator=(MpiSession&&) = delete;

  [[nodiscard]] int provided_thread_level() const noexcept {
    return provided_thread_level_;
  }

  void Finalize() {
    if (!active_) {
      return;
    }
    const int status = MPI_Finalize();
    active_ = false;
    if (status != MPI_SUCCESS) {
      throw std::runtime_error("MPI_Finalize failed");
    }
  }

 private:
  bool active_{};
  int provided_thread_level_{};
};

[[nodiscard]] std::uint64_t ParseUnsigned(
    std::string_view text, std::string_view option) {
  std::uint64_t value = 0U;
  const char* const begin = text.data();
  const char* const end = text.data() + text.size();
  const auto parsed = std::from_chars(begin, end, value, 10);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::invalid_argument(std::string(option) +
                                " requires an unsigned integer");
  }
  return value;
}

[[nodiscard]] std::vector<std::uint64_t> ParseGrid(
    std::string_view text, std::string_view option) {
  if (text.empty()) {
    throw std::invalid_argument(std::string(option) +
                                " cannot be empty");
  }
  std::vector<std::uint64_t> values;
  std::size_t begin = 0U;
  while (begin <= text.size()) {
    const std::size_t comma = text.find(',', begin);
    const std::size_t end =
        comma == std::string_view::npos ? text.size() : comma;
    values.push_back(ParseUnsigned(text.substr(begin, end - begin), option));
    if (comma == std::string_view::npos) {
      break;
    }
    begin = comma + 1U;
  }
  if (std::adjacent_find(values.begin(), values.end()) != values.end()) {
    throw std::invalid_argument(std::string(option) +
                                " cannot contain adjacent duplicates");
  }
  std::vector<std::uint64_t> canonical = values;
  std::sort(canonical.begin(), canonical.end());
  if (std::adjacent_find(canonical.begin(), canonical.end()) !=
      canonical.end()) {
    throw std::invalid_argument(std::string(option) +
                                " cannot contain duplicates");
  }
  return values;
}

[[nodiscard]] bool IsLabelCharacter(char value) noexcept {
  return (value >= 'a' && value <= 'z') ||
         (value >= 'A' && value <= 'Z') ||
         (value >= '0' && value <= '9') || value == '_' ||
         value == '-' || value == '.' || value == ':';
}

void ValidateOptions(const Options& options) {
  if (options.transport_label.empty()) {
    throw std::invalid_argument("--transport-label is required");
  }
  if (options.transport_label.size() > 128U ||
      !std::all_of(options.transport_label.begin(),
                   options.transport_label.end(), IsLabelCharacter)) {
    throw std::invalid_argument(
        "--transport-label must contain 1-128 portable label characters");
  }
  if (options.semantic_payload_bytes.empty() ||
      options.message_counts.empty()) {
    throw std::invalid_argument("benchmark grids cannot be empty");
  }
  if (options.warmups > kMaximumRepetitions ||
      options.repetitions == 0U ||
      options.repetitions > kMaximumRepetitions) {
    throw std::invalid_argument(
        "warmups/repetitions exceed the validated range");
  }
  for (const std::uint64_t payload : options.semantic_payload_bytes) {
    if (payload == 0U || payload > kMaximumSemanticPayloadBytes) {
      throw std::invalid_argument(
          "semantic payload bytes must be in [1, 2^30]");
    }
    for (const std::uint64_t messages : options.message_counts) {
      if (messages == 0U || messages > kMaximumMessageCount ||
          messages > payload) {
        throw std::invalid_argument(
            "message count must be positive, at most 2^16, and no "
            "greater than semantic payload bytes");
      }
      const std::uint64_t maximum_chunk =
          CheckedAdd(payload / messages,
                     payload % messages == 0U ? 0U : 1U,
                     "maximum payload chunk");
      const std::uint64_t maximum_message =
          CheckedAdd(maximum_chunk,
                     static_cast<std::uint64_t>(kWireHeaderBytes),
                     "maximum application message");
      static_cast<void>(
          CheckedMpiCount(CheckedSize(maximum_message,
                                      "maximum application message"),
                          "maximum application message"));
    }
  }
}

[[nodiscard]] Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    const auto require_value =
        [&index, argc, argv, argument]() -> std::string_view {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(argument) +
                                    " requires a value");
      }
      ++index;
      return argv[index];
    };

    if (argument == "--semantic-payload-bytes") {
      options.semantic_payload_bytes =
          ParseGrid(require_value(), argument);
    } else if (argument == "--message-counts") {
      options.message_counts = ParseGrid(require_value(), argument);
    } else if (argument == "--warmups") {
      const std::uint64_t value =
          ParseUnsigned(require_value(), argument);
      if (value >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("--warmups exceeds uint32");
      }
      options.warmups = static_cast<std::uint32_t>(value);
    } else if (argument == "--repetitions") {
      const std::uint64_t value =
          ParseUnsigned(require_value(), argument);
      if (value >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("--repetitions exceeds uint32");
      }
      options.repetitions = static_cast<std::uint32_t>(value);
    } else if (argument == "--transport-label") {
      options.transport_label = std::string(require_value());
    } else if (argument == "--describe-schema") {
      options.describe_schema = true;
    } else if (argument == "--help") {
      options.help = true;
    } else {
      throw std::invalid_argument("unknown option: " +
                                  std::string(argument));
    }
  }
  if (!options.help && !options.describe_schema) {
    ValidateOptions(options);
  }
  return options;
}

void PrintHelp() {
  std::cout
      << "usage: orbitscale_mpi_transport_bench [options]\n"
         "  --semantic-payload-bytes BYTES,...  total bytes per direction\n"
         "  --message-counts COUNT,...          messages per direction\n"
         "  --warmups N --repetitions N\n"
         "  --transport-label LABEL             required provenance label\n"
         "  --describe-schema --help\n"
         "\n"
         "Launch with exactly two MPI ranks. Transport selection belongs to\n"
         "the mpirun command, for example:\n"
         "  mpirun -np 2 --mca pml ob1 --mca btl self,vader \\\n"
         "    ./orbitscale_mpi_transport_bench \\\n"
         "    --transport-label vader_shared_memory\n"
         "  mpirun -np 2 --mca pml ob1 --mca btl self,tcp \\\n"
         "    --mca btl_tcp_if_include lo \\\n"
         "    ./orbitscale_mpi_transport_bench \\\n"
         "    --transport-label tcp_loopback\n"
         "\n"
         "Scope: synthetic host-buffer, single-host process-transport\n"
         "calibration only. This is not OrbitScale end-to-end execution,\n"
         "a physical ownership data plane, network performance, multi-node,\n"
         "multi-GPU, CUDA-aware MPI, NCCL, or NVLink evidence.\n"
         "Payload preparation and checksum validation are outside the timed\n"
         "region; samples time only nonblocking MPI post/wait round trips.\n";
}

void PrintSchema() {
  std::cout
      << "{\"schema_name\":\"" << kSchemaName
      << "\",\"schema_version\":" << kSchemaVersion
      << ",\"record_type\":\"sample\","
         "\"mode\":\"host_buffer_ping_pong\","
         "\"scope\":\"single_host_process_transport_calibration\","
         "\"payload_scope\":\"synthetic_trace_shaped_host_buffer\","
         "\"claim_boundary\":"
         "\"not_orbitscale_end_to_end_not_multi_node_not_network_performance\","
         "\"one_way_equivalent\":\"round_trip_elapsed_divided_by_two\","
         "\"timed_region\":\"mpi_nonblocking_post_wait_round_trip_only\","
         "\"byte_accounting_scope\":"
         "\"application_payload_and_64_byte_envelope_not_mpi_wire_bytes\","
         "\"node_count\":1,\"gpu_count\":1,"
         "\"cuda_aware\":false,\"nccl\":false,\"nvlink\":false,"
         "\"process_transport_time_measured\":true,"
         "\"network_time_measured\":false,"
         "\"physical_ownership_data_plane\":false}\n";
}

void StoreU32(std::vector<std::byte>& destination, std::size_t offset,
              std::uint32_t value) {
  for (std::size_t index = 0U; index < 4U; ++index) {
    destination.at(offset + index) =
        static_cast<std::byte>((value >> (index * 8U)) & 0xffU);
  }
}

void StoreU64(std::vector<std::byte>& destination, std::size_t offset,
              std::uint64_t value) {
  for (std::size_t index = 0U; index < 8U; ++index) {
    destination.at(offset + index) =
        static_cast<std::byte>((value >> (index * 8U)) & 0xffU);
  }
}

[[nodiscard]] std::uint32_t LoadU32(
    const std::vector<std::byte>& source, std::size_t offset) {
  std::uint32_t value = 0U;
  for (std::size_t index = 0U; index < 4U; ++index) {
    value |= static_cast<std::uint32_t>(
                 std::to_integer<unsigned char>(
                     source.at(offset + index)))
             << (index * 8U);
  }
  return value;
}

[[nodiscard]] std::uint64_t LoadU64(
    const std::vector<std::byte>& source, std::size_t offset) {
  std::uint64_t value = 0U;
  for (std::size_t index = 0U; index < 8U; ++index) {
    value |= static_cast<std::uint64_t>(
                 std::to_integer<unsigned char>(
                     source.at(offset + index)))
             << (index * 8U);
  }
  return value;
}

void HashByte(std::uint64_t& hash, std::byte value) noexcept {
  hash ^= static_cast<std::uint64_t>(
      std::to_integer<unsigned char>(value));
  hash *= kFnvPrime;
}

void HashU64(std::uint64_t& hash, std::uint64_t value) noexcept {
  for (std::size_t index = 0U; index < 8U; ++index) {
    HashByte(hash, static_cast<std::byte>(
                       (value >> (index * 8U)) & 0xffU));
  }
}

[[nodiscard]] std::uint64_t PayloadChecksum(
    const std::vector<std::byte>& message) noexcept {
  std::uint64_t hash = kFnvOffset;
  for (std::size_t index = kWireHeaderBytes;
       index < message.size(); ++index) {
    HashByte(hash, message[index]);
  }
  return hash;
}

[[nodiscard]] std::byte PayloadByte(std::uint64_t cell_id,
                                    std::uint64_t message_index,
                                    std::uint64_t offset) noexcept {
  std::uint64_t value =
      cell_id * 0x9e3779b97f4a7c15ULL +
      message_index * 0xbf58476d1ce4e5b9ULL +
      offset * 0x94d049bb133111ebULL;
  value ^= value >> 30U;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27U;
  value *= 0x94d049bb133111ebULL;
  value ^= value >> 31U;
  return static_cast<std::byte>(value & 0xffU);
}

[[nodiscard]] std::uint64_t ChunkBytes(
    std::uint64_t total_payload_bytes, std::uint64_t message_count,
    std::uint64_t message_index) noexcept {
  const std::uint64_t quotient = total_payload_bytes / message_count;
  const std::uint64_t remainder = total_payload_bytes % message_count;
  return quotient + (message_index < remainder ? 1U : 0U);
}

[[nodiscard]] std::vector<std::byte> BuildMessage(
    const MessageExpectation& expected) {
  const std::uint64_t total_bytes =
      CheckedAdd(static_cast<std::uint64_t>(kWireHeaderBytes),
                 expected.payload_bytes, "application message bytes");
  std::vector<std::byte> message(
      CheckedSize(total_bytes, "application message bytes"));
  for (std::uint64_t offset = 0U; offset < expected.payload_bytes;
       ++offset) {
    message[kWireHeaderBytes +
            CheckedSize(offset, "payload byte offset")] =
        PayloadByte(expected.cell_id, expected.message_index, offset);
  }
  const std::uint64_t checksum = PayloadChecksum(message);
  StoreU64(message, 0U, kWireMagic);
  StoreU32(message, 8U, kSchemaVersion);
  StoreU32(message, 12U,
           static_cast<std::uint32_t>(kWireHeaderBytes));
  StoreU64(message, 16U, expected.cell_id);
  StoreU64(message, 24U, expected.sample_id);
  StoreU64(message, 32U, expected.message_index);
  StoreU64(message, 40U, expected.message_count);
  StoreU64(message, 48U, expected.payload_bytes);
  StoreU64(message, 56U, checksum);
  return message;
}

[[nodiscard]] bool ValidateMessage(
    const std::vector<std::byte>& message,
    const MessageExpectation& expected) noexcept {
  try {
    if (message.size() < kWireHeaderBytes ||
        LoadU64(message, 0U) != kWireMagic ||
        LoadU32(message, 8U) != kSchemaVersion ||
        LoadU32(message, 12U) !=
            static_cast<std::uint32_t>(kWireHeaderBytes) ||
        LoadU64(message, 16U) != expected.cell_id ||
        LoadU64(message, 24U) != expected.sample_id ||
        LoadU64(message, 32U) != expected.message_index ||
        LoadU64(message, 40U) != expected.message_count ||
        LoadU64(message, 48U) != expected.payload_bytes ||
        message.size() !=
            kWireHeaderBytes +
                CheckedSize(expected.payload_bytes,
                            "expected payload bytes")) {
      return false;
    }
    const std::uint64_t encoded_checksum = LoadU64(message, 56U);
    return encoded_checksum == expected.payload_checksum &&
           PayloadChecksum(message) == encoded_checksum;
  } catch (...) {
    return false;
  }
}

[[nodiscard]] PreparedMessages PrepareMessages(
    int rank, std::uint64_t cell_id, std::uint64_t sample_id,
    std::uint64_t total_payload_bytes, std::uint64_t message_count) {
  PreparedMessages prepared;
  const std::size_t count =
      CheckedSize(message_count, "message count");
  prepared.inbound.reserve(count);
  prepared.expectations.reserve(count);
  if (rank == 0) {
    prepared.outbound.reserve(count);
  }
  std::uint64_t aggregate = kFnvOffset;
  for (std::uint64_t index = 0U; index < message_count; ++index) {
    MessageExpectation expected;
    expected.cell_id = cell_id;
    expected.sample_id = sample_id;
    expected.message_index = index;
    expected.message_count = message_count;
    expected.payload_bytes =
        ChunkBytes(total_payload_bytes, message_count, index);

    std::vector<std::byte> template_message = BuildMessage(expected);
    expected.payload_checksum = LoadU64(template_message, 56U);
    prepared.expectations.push_back(expected);
    HashU64(aggregate, index);
    HashU64(aggregate, expected.payload_checksum);
    if (rank == 0) {
      prepared.outbound.push_back(std::move(template_message));
    }
    const std::uint64_t message_bytes =
        CheckedAdd(static_cast<std::uint64_t>(kWireHeaderBytes),
                   expected.payload_bytes, "receive message bytes");
    prepared.inbound.emplace_back(
        CheckedSize(message_bytes, "receive message bytes"));
  }
  prepared.aggregate_payload_checksum = aggregate;
  return prepared;
}

[[nodiscard]] std::string Hex(std::uint64_t value) {
  std::ostringstream stream;
  stream << std::hex << std::setw(16) << std::setfill('0') << value;
  return stream.str();
}

[[nodiscard]] std::string JsonEscape(std::string_view value) {
  std::ostringstream stream;
  for (const unsigned char byte : value) {
    switch (byte) {
      case '"':
        stream << "\\\"";
        break;
      case '\\':
        stream << "\\\\";
        break;
      case '\b':
        stream << "\\b";
        break;
      case '\f':
        stream << "\\f";
        break;
      case '\n':
        stream << "\\n";
        break;
      case '\r':
        stream << "\\r";
        break;
      case '\t':
        stream << "\\t";
        break;
      default:
        if (byte < 0x20U) {
          stream << "\\u00" << std::hex << std::setw(2)
                 << std::setfill('0') << static_cast<unsigned>(byte)
                 << std::dec;
        } else {
          stream << static_cast<char>(byte);
        }
        break;
    }
  }
  return stream.str();
}

[[nodiscard]] std::string Trim(std::string value) {
  while (!value.empty() &&
         (value.back() == '\0' || value.back() == '\n' ||
          value.back() == '\r' ||
          value.back() == ' ' || value.back() == '\t')) {
    value.pop_back();
  }
  return value;
}

[[nodiscard]] std::string MpiLibraryVersion() {
  std::array<char, MPI_MAX_LIBRARY_VERSION_STRING> buffer{};
  int length = 0;
  CheckMpi(MPI_Get_library_version(buffer.data(), &length),
           "MPI_Get_library_version");
  if (length < 0 ||
      length > static_cast<int>(buffer.size())) {
    throw std::runtime_error(
        "MPI_Get_library_version returned an invalid length");
  }
  return Trim(std::string(buffer.data(),
                          static_cast<std::size_t>(length)));
}

[[nodiscard]] std::string ValidateSingleHost(int rank) {
  std::array<char, MPI_MAX_PROCESSOR_NAME> local{};
  int length = 0;
  CheckMpi(MPI_Get_processor_name(local.data(), &length),
           "MPI_Get_processor_name");
  if (length < 0 ||
      length >= static_cast<int>(local.size())) {
    throw std::runtime_error(
        "MPI_Get_processor_name returned an invalid length");
  }
  local[static_cast<std::size_t>(length)] = '\0';

  std::array<std::array<char, MPI_MAX_PROCESSOR_NAME>, 2U> names{};
  CheckMpi(
      MPI_Allgather(local.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                    names.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
                    MPI_COMM_WORLD),
      "MPI_Allgather processor names");
  const std::string first(names[0U].data());
  const std::string second(names[1U].data());
  if (first.empty() || first != second) {
    if (rank == 0) {
      std::cerr
          << "orbitscale_mpi_transport_bench: ERROR: both ranks must "
             "run on one host\n";
    }
    throw std::runtime_error(
        "single-host scope validation failed");
  }
  return first;
}

[[nodiscard]] bool ReplaySample(
    int rank, std::uint64_t cell_id, std::uint64_t sample_id,
    std::uint64_t total_payload_bytes, std::uint64_t message_count,
    double& elapsed_seconds, std::uint64_t& aggregate_checksum) {
  PreparedMessages prepared =
      PrepareMessages(rank, cell_id, sample_id, total_payload_bytes,
                      message_count);
  aggregate_checksum = prepared.aggregate_payload_checksum;
  CheckMpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier before sample");

  const double start = rank == 0 ? MPI_Wtime() : 0.0;
  const std::size_t count = CheckedSize(message_count, "message count");
  if (rank == 0) {
    const std::uint64_t request_count_u64 =
        CheckedMultiply(message_count, 2U, "rank 0 MPI request count");
    std::vector<MPI_Request> requests(
        CheckedSize(request_count_u64, "rank 0 MPI request count"),
        MPI_REQUEST_NULL);
    for (std::size_t position = 0U; position < count; ++position) {
      CheckMpi(
          MPI_Irecv(
              prepared.inbound[position].data(),
              CheckedMpiCount(prepared.inbound[position].size(),
                              "echo receive"),
              MPI_BYTE, 1, kMessageTag, MPI_COMM_WORLD,
              &requests[position]),
          "MPI_Irecv echo");
    }
    for (std::size_t position = 0U; position < count; ++position) {
      CheckMpi(
          MPI_Isend(
              prepared.outbound[position].data(),
              CheckedMpiCount(prepared.outbound[position].size(),
                              "payload send"),
              MPI_BYTE, 1, kMessageTag, MPI_COMM_WORLD,
              &requests[count + position]),
          "MPI_Isend payload");
    }
    CheckMpi(
        MPI_Waitall(
            CheckedMpiCount(requests.size(),
                            "rank 0 MPI request count"),
            requests.data(), MPI_STATUSES_IGNORE),
        "MPI_Waitall rank 0");
  } else {
    std::vector<MPI_Request> requests(count, MPI_REQUEST_NULL);
    for (std::size_t position = 0U; position < count; ++position) {
      CheckMpi(
          MPI_Irecv(
              prepared.inbound[position].data(),
              CheckedMpiCount(prepared.inbound[position].size(),
                              "payload receive"),
              MPI_BYTE, 0, kMessageTag, MPI_COMM_WORLD,
              &requests[position]),
          "MPI_Irecv payload");
    }
    CheckMpi(
        MPI_Waitall(
            CheckedMpiCount(requests.size(),
                            "rank 1 receive request count"),
            requests.data(), MPI_STATUSES_IGNORE),
        "MPI_Waitall rank 1 receives");
    std::fill(requests.begin(), requests.end(), MPI_REQUEST_NULL);
    for (std::size_t position = 0U; position < count; ++position) {
      CheckMpi(
          MPI_Isend(
              prepared.inbound[position].data(),
              CheckedMpiCount(prepared.inbound[position].size(),
                              "echo send"),
              MPI_BYTE, 0, kMessageTag, MPI_COMM_WORLD,
              &requests[position]),
          "MPI_Isend echo");
    }
    CheckMpi(
        MPI_Waitall(
            CheckedMpiCount(requests.size(),
                            "rank 1 send request count"),
            requests.data(), MPI_STATUSES_IGNORE),
        "MPI_Waitall rank 1 sends");
  }
  if (rank == 0) {
    elapsed_seconds = MPI_Wtime() - start;
  }

  bool local_pass = true;
  for (std::size_t position = 0U; position < count; ++position) {
    local_pass =
        local_pass &&
        ValidateMessage(prepared.inbound[position],
                        prepared.expectations[position]);
  }
  const int local = local_pass ? 1 : 0;
  int global = 0;
  CheckMpi(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                         MPI_COMM_WORLD),
           "MPI_Allreduce checksum status");
  return global == 1;
}

void PrintSample(const Options& options, std::string_view host,
                 std::string_view mpi_version, int provided_thread_level,
                 std::uint64_t cell_id, std::uint64_t sample_index,
                 std::uint64_t semantic_payload_bytes,
                 std::uint64_t semantic_message_count,
                 double elapsed_seconds, std::uint64_t checksum,
                 bool checksum_pass) {
  if (!std::isfinite(elapsed_seconds) || elapsed_seconds < 0.0) {
    throw std::runtime_error("MPI_Wtime produced an invalid duration");
  }
  const double round_trip_ns = elapsed_seconds * 1.0e9;
  const double one_way_equivalent_ns = round_trip_ns / 2.0;
  const std::uint64_t payload_bytes_round_trip =
      CheckedMultiply(semantic_payload_bytes, 2U,
                      "round-trip payload bytes");
  const std::uint64_t control_bytes_round_trip =
      CheckedMultiply(
          CheckedMultiply(
              semantic_message_count,
              static_cast<std::uint64_t>(kWireHeaderBytes),
              "one-way application control bytes"),
          2U, "round-trip application control bytes");
  const std::uint64_t total_bytes_round_trip =
      CheckedAdd(payload_bytes_round_trip, control_bytes_round_trip,
                 "round-trip application bytes");
  const std::uint64_t mpi_messages_round_trip =
      CheckedMultiply(semantic_message_count, 2U,
                      "round-trip MPI data messages");
  const double mpi_wtick_ns = MPI_Wtick() * 1.0e9;

  std::cout
      << "{\"schema_name\":\"" << kSchemaName
      << "\",\"schema_version\":" << kSchemaVersion
      << ",\"record_type\":\"sample\""
      << ",\"mode\":\"host_buffer_ping_pong\""
      << ",\"scope\":\"single_host_process_transport_calibration\""
      << ",\"payload_scope\":\"synthetic_trace_shaped_host_buffer\""
      << ",\"claim_boundary\":"
         "\"not_orbitscale_end_to_end_not_multi_node_not_network_performance\""
      << ",\"transport_label\":\""
      << JsonEscape(options.transport_label) << "\""
      << ",\"transport_selection\":\"external_mpirun_cli\""
      << ",\"host\":\"" << JsonEscape(host) << "\""
      << ",\"rank_count\":2"
      << ",\"node_count\":1"
      << ",\"gpu_count\":1"
      << ",\"gpu_count_scope\":"
         "\"declared_single_jetson_capability_not_used_by_benchmark\""
      << ",\"host_buffer\":true"
      << ",\"same_host_process_transport\":true"
      << ",\"cuda_aware\":false"
      << ",\"nccl\":false"
      << ",\"nvlink\":false"
      << ",\"multi_node\":false"
      << ",\"orbitscale_end_to_end\":false"
      << ",\"physical_ownership_data_plane\":false"
      << ",\"process_transport_time_measured\":true"
      << ",\"network_time_measured\":false"
      << ",\"byte_accounting_scope\":"
         "\"application_payload_and_64_byte_envelope_not_mpi_wire_bytes\""
      << ",\"mpi_library_version\":\""
      << JsonEscape(mpi_version) << "\""
      << ",\"mpi_standard_version\":" << MPI_VERSION
      << ",\"mpi_standard_subversion\":" << MPI_SUBVERSION
      << ",\"mpi_thread_requested\":" << MPI_THREAD_FUNNELED
      << ",\"mpi_thread_provided\":" << provided_thread_level
      << ",\"mpi_wtick_ns\":" << std::fixed
      << std::setprecision(3) << mpi_wtick_ns
      << ",\"warmup_repetitions\":" << options.warmups
      << ",\"measured_repetitions\":" << options.repetitions
      << ",\"cell_id\":" << cell_id
      << ",\"sample_index\":" << sample_index
      << ",\"semantic_payload_bytes_per_direction\":"
      << semantic_payload_bytes
      << ",\"semantic_message_count_per_direction\":"
      << semantic_message_count
      << ",\"wire_header_bytes_per_message\":"
      << kWireHeaderBytes
      << ",\"application_payload_bytes_round_trip\":"
      << payload_bytes_round_trip
      << ",\"application_control_bytes_round_trip\":"
      << control_bytes_round_trip
      << ",\"application_total_bytes_round_trip\":"
      << total_bytes_round_trip
      << ",\"mpi_data_messages_round_trip\":"
      << mpi_messages_round_trip
      << ",\"round_trip_ns\":" << std::fixed
      << std::setprecision(3) << round_trip_ns
      << ",\"sample_one_way_equivalent_ns\":" << std::fixed
      << std::setprecision(3) << one_way_equivalent_ns
      << ",\"one_way_equivalent_definition\":"
         "\"round_trip_elapsed_divided_by_two\""
      << ",\"timed_region\":"
         "\"mpi_nonblocking_post_wait_round_trip_only\""
      << ",\"payload_checksum\":\"" << Hex(checksum) << "\""
      << ",\"checksum_pass\":"
      << (checksum_pass ? "true" : "false")
      << ",\"pass\":" << (checksum_pass ? "true" : "false")
      << ",\"git_revision\":\"" << JsonEscape(SPARSEQ_GIT_SHA)
      << "\",\"benchmark_build_fingerprint\":\""
      << JsonEscape(SPARSEQ_MPI_TRANSPORT_BENCH_BUILD_FINGERPRINT)
      << "\"}\n";
}

int RunBenchmark(int argc, char** argv, const Options& options) {
  MpiSession session(argc, argv);
  int rank = -1;
  int rank_count = 0;
  CheckMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
  CheckMpi(MPI_Comm_size(MPI_COMM_WORLD, &rank_count), "MPI_Comm_size");
  if (rank_count != 2) {
    if (rank == 0) {
      std::cerr
          << "orbitscale_mpi_transport_bench: ERROR: exactly two MPI "
             "ranks are required\n";
    }
    session.Finalize();
    return 2;
  }
  if (session.provided_thread_level() < MPI_THREAD_FUNNELED) {
    if (rank == 0) {
      std::cerr
          << "orbitscale_mpi_transport_bench: ERROR: MPI did not "
             "provide MPI_THREAD_FUNNELED\n";
    }
    session.Finalize();
    return 2;
  }

  const std::string host = ValidateSingleHost(rank);
  const std::string mpi_version = MpiLibraryVersion();
  std::uint64_t cell_id = 0U;
  bool all_passed = true;
  for (const std::uint64_t payload_bytes :
       options.semantic_payload_bytes) {
    for (const std::uint64_t message_count :
         options.message_counts) {
      for (std::uint32_t sample = 0U;
           sample < options.warmups; ++sample) {
        double elapsed_seconds = 0.0;
        std::uint64_t checksum = 0U;
        const bool passed = ReplaySample(
            rank, cell_id, static_cast<std::uint64_t>(sample),
            payload_bytes, message_count, elapsed_seconds, checksum);
        all_passed = all_passed && passed;
      }
      for (std::uint32_t sample = 0U;
           sample < options.repetitions; ++sample) {
        const std::uint64_t sample_id =
            CheckedAdd(
                static_cast<std::uint64_t>(options.warmups),
                static_cast<std::uint64_t>(sample), "sample id");
        double elapsed_seconds = 0.0;
        std::uint64_t checksum = 0U;
        const bool passed = ReplaySample(
            rank, cell_id, sample_id, payload_bytes, message_count,
            elapsed_seconds, checksum);
        all_passed = all_passed && passed;
        if (rank == 0) {
          PrintSample(
              options, host, mpi_version,
              session.provided_thread_level(), cell_id,
              static_cast<std::uint64_t>(sample), payload_bytes,
              message_count, elapsed_seconds, checksum, passed);
        }
      }
      cell_id = CheckedAdd(cell_id, 1U, "grid cell id");
    }
  }

  if (rank == 0) {
    std::cerr
        << "orbitscale_mpi_transport_bench: "
        << (all_passed ? "PASS" : "FAIL")
        << "; scope=single_host_process_transport_calibration"
        << "; transport_label=" << options.transport_label
        << "; not_orbitscale_end_to_end=true"
        << "; multi_node=false\n";
  }
  session.Finalize();
  return all_passed ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    if (options.help) {
      PrintHelp();
      return 0;
    }
    if (options.describe_schema) {
      PrintSchema();
      return 0;
    }
    return RunBenchmark(argc, argv, options);
  } catch (const std::exception& error) {
    std::cerr << "orbitscale_mpi_transport_bench: ERROR: "
              << error.what() << '\n';
    return 2;
  }
}
