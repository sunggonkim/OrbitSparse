#include "sparseq/circuit_io.hpp"

#include <json-c/json.h>

#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace sparseq {
namespace {

struct JsonDeleter {
  void operator()(json_object* object) const noexcept {
    if (object != nullptr) {
      json_object_put(object);
    }
  }
};

using JsonPtr = std::unique_ptr<json_object, JsonDeleter>;

[[nodiscard]] int JsonArrayCapacity(std::size_t size) {
  constexpr auto kMaximumCapacity =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (size > kMaximumCapacity) {
    throw std::length_error("JSON array exceeds json-c capacity");
  }
  return static_cast<int>(size);
}

[[nodiscard]] json_object* RequiredMember(json_object* object,
                                          const char* key,
                                          json_type expected) {
  json_object* value = nullptr;
  if (!json_object_object_get_ex(object, key, &value) || value == nullptr) {
    throw std::invalid_argument(std::string("missing JSON member: ") + key);
  }
  if (!json_object_is_type(value, expected)) {
    throw std::invalid_argument(std::string("invalid JSON type for member: ") +
                                key);
  }
  return value;
}

[[nodiscard]] std::uint64_t ReadUnsigned(json_object* value,
                                         std::string_view context) {
  if (!json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string(context) + " must be an integer");
  }
  const std::string_view encoded(json_object_get_string(value));
  std::uint64_t parsed = 0;
  const auto [end, error] =
      std::from_chars(encoded.data(), encoded.data() + encoded.size(), parsed);
  if (error != std::errc{} || end != encoded.data() + encoded.size()) {
    throw std::invalid_argument(std::string(context) +
                                " must be a uint64 integer");
  }
  return parsed;
}

[[nodiscard]] double ReadNumber(json_object* value,
                                std::string_view context) {
  if (!json_object_is_type(value, json_type_double) &&
      !json_object_is_type(value, json_type_int)) {
    throw std::invalid_argument(std::string(context) + " must be numeric");
  }
  return json_object_get_double(value);
}

[[nodiscard]] std::complex<double> ReadComplex(json_object* value,
                                               std::string_view context) {
  if (json_object_is_type(value, json_type_double) ||
      json_object_is_type(value, json_type_int)) {
    return {ReadNumber(value, context), 0.0};
  }
  if (!json_object_is_type(value, json_type_array) ||
      json_object_array_length(value) != 2U) {
    throw std::invalid_argument(std::string(context) +
                                " must be a number or [real, imag]");
  }
  return {ReadNumber(json_object_array_get_idx(value, 0), context),
          ReadNumber(json_object_array_get_idx(value, 1), context)};
}

[[nodiscard]] json_object* ComplexJson(const std::complex<double>& value) {
  json_object* pair = json_object_new_array_ext(2);
  if (pair == nullptr) {
    throw std::bad_alloc();
  }
  json_object_array_add(pair, json_object_new_double(value.real()));
  json_object_array_add(pair, json_object_new_double(value.imag()));
  return pair;
}

void HashBytes(std::uint64_t& hash, const void* data, std::size_t size) {
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= kFnvPrime;
  }
}

void HashUint64(std::uint64_t& hash, std::uint64_t value) {
  std::array<unsigned char, 8> little_endian{};
  for (std::size_t index = 0; index < little_endian.size(); ++index) {
    little_endian[index] = static_cast<unsigned char>(value & 0xffU);
    value >>= 8U;
  }
  HashBytes(hash, little_endian.data(), little_endian.size());
}

void HashDouble(std::uint64_t& hash, double value) {
  HashUint64(hash, std::bit_cast<std::uint64_t>(value));
}

}  // namespace

Circuit LoadCircuitJson(const std::filesystem::path& path) {
  errno = 0;
  JsonPtr root(json_object_from_file(path.c_str()));
  if (!root) {
    const std::string detail = errno == 0 ? "JSON parse failure"
                                          : std::strerror(errno);
    throw std::runtime_error("cannot load circuit '" + path.string() +
                             "': " + detail);
  }
  if (!json_object_is_type(root.get(), json_type_object)) {
    throw std::invalid_argument("circuit root must be a JSON object");
  }

  json_object* schema = nullptr;
  if (json_object_object_get_ex(root.get(), "schema_version", &schema) &&
      ReadUnsigned(schema, "schema_version") != 1U) {
    throw std::invalid_argument("unsupported circuit schema_version");
  }

  Circuit circuit;
  const auto qubits = ReadUnsigned(
      RequiredMember(root.get(), "num_qubits", json_type_int), "num_qubits");
  if (qubits > std::numeric_limits<std::uint32_t>::max()) {
    throw std::out_of_range("num_qubits does not fit uint32");
  }
  circuit.num_qubits = static_cast<std::uint32_t>(qubits);

  json_object* seed = nullptr;
  if (json_object_object_get_ex(root.get(), "seed", &seed)) {
    circuit.seed = ReadUnsigned(seed, "seed");
  }

  json_object* gates = RequiredMember(root.get(), "gates", json_type_array);
  const auto gate_count = json_object_array_length(gates);
  circuit.gates.reserve(gate_count);
  for (std::size_t gate_index = 0; gate_index < gate_count; ++gate_index) {
    json_object* gate_json = json_object_array_get_idx(gates, gate_index);
    if (!json_object_is_type(gate_json, json_type_object)) {
      throw std::invalid_argument("gate entry must be an object");
    }
    Gate gate;
    json_object* name = nullptr;
    if (json_object_object_get_ex(gate_json, "name", &name)) {
      if (!json_object_is_type(name, json_type_string)) {
        throw std::invalid_argument("gate name must be a string");
      }
      const char* const encoded_name = json_object_get_string(name);
      const int encoded_length = json_object_get_string_len(name);
      if (encoded_name == nullptr || encoded_length < 0) {
        throw std::invalid_argument("gate name could not be decoded");
      }
      gate.name.assign(encoded_name,
                       static_cast<std::size_t>(encoded_length));
    }

    json_object* targets =
        RequiredMember(gate_json, "targets", json_type_array);
    const auto target_count = json_object_array_length(targets);
    gate.targets.reserve(target_count);
    for (std::size_t i = 0; i < target_count; ++i) {
      const auto target = ReadUnsigned(json_object_array_get_idx(targets, i),
                                       "gate target");
      if (target > std::numeric_limits<std::uint32_t>::max()) {
        throw std::out_of_range("gate target does not fit uint32");
      }
      gate.targets.push_back(static_cast<std::uint32_t>(target));
    }

    json_object* controls = nullptr;
    if (json_object_object_get_ex(gate_json, "controls", &controls)) {
      if (!json_object_is_type(controls, json_type_array)) {
        throw std::invalid_argument("controls must be an array");
      }
      const auto control_count = json_object_array_length(controls);
      gate.controls.reserve(control_count);
      for (std::size_t i = 0; i < control_count; ++i) {
        json_object* control = json_object_array_get_idx(controls, i);
        if (!json_object_is_type(control, json_type_object)) {
          throw std::invalid_argument("control entry must be an object");
        }
        const auto qubit = ReadUnsigned(
            RequiredMember(control, "qubit", json_type_int), "control qubit");
        if (qubit > std::numeric_limits<std::uint32_t>::max()) {
          throw std::out_of_range("control qubit does not fit uint32");
        }
        json_object* expected = RequiredMember(control, "value", json_type_int);
        const auto control_value = ReadUnsigned(expected, "control value");
        if (control_value > 1U) {
          throw std::invalid_argument("control value must be 0 or 1");
        }
        gate.controls.push_back(
            {static_cast<std::uint32_t>(qubit), control_value == 1U});
      }
    }

    json_object* matrix =
        RequiredMember(gate_json, "matrix", json_type_array);
    const auto matrix_size = json_object_array_length(matrix);
    gate.matrix.reserve(matrix_size);
    for (std::size_t i = 0; i < matrix_size; ++i) {
      gate.matrix.push_back(ReadComplex(json_object_array_get_idx(matrix, i),
                                        "gate matrix element"));
    }
    circuit.gates.push_back(std::move(gate));
  }
  circuit.Validate();
  return circuit;
}

void SaveCircuitJson(const Circuit& circuit,
                     const std::filesystem::path& path) {
  circuit.Validate();
  JsonPtr root(json_object_new_object());
  if (!root) {
    throw std::bad_alloc();
  }
  json_object_object_add(root.get(), "schema_version", json_object_new_int(1));
  json_object_object_add(root.get(), "num_qubits",
                         json_object_new_int64(circuit.num_qubits));
  json_object_object_add(root.get(), "seed",
                         json_object_new_uint64(circuit.seed));
  json_object* gates =
      json_object_new_array_ext(JsonArrayCapacity(circuit.gates.size()));
  if (gates == nullptr) {
    throw std::bad_alloc();
  }
  json_object_object_add(root.get(), "gates", gates);
  for (const auto& gate : circuit.gates) {
    json_object* gate_json = json_object_new_object();
    json_object_object_add(gate_json, "name",
                           json_object_new_string(gate.name.c_str()));
    json_object* targets =
        json_object_new_array_ext(JsonArrayCapacity(gate.targets.size()));
    for (const auto target : gate.targets) {
      json_object_array_add(targets, json_object_new_int64(target));
    }
    json_object_object_add(gate_json, "targets", targets);

    json_object* controls =
        json_object_new_array_ext(JsonArrayCapacity(gate.controls.size()));
    for (const auto& control : gate.controls) {
      json_object* item = json_object_new_object();
      json_object_object_add(item, "qubit",
                             json_object_new_int64(control.qubit));
      json_object_object_add(item, "value",
                             json_object_new_int(control.value ? 1 : 0));
      json_object_array_add(controls, item);
    }
    json_object_object_add(gate_json, "controls", controls);

    json_object* matrix =
        json_object_new_array_ext(JsonArrayCapacity(gate.matrix.size()));
    for (const auto& element : gate.matrix) {
      json_object_array_add(matrix, ComplexJson(element));
    }
    json_object_object_add(gate_json, "matrix", matrix);
    json_object_array_add(gates, gate_json);
  }

  if (json_object_to_file_ext(path.c_str(), root.get(),
                              JSON_C_TO_STRING_PRETTY) != 0) {
    throw std::runtime_error("cannot write circuit '" + path.string() +
                             "': " + std::strerror(errno));
  }
}

std::string CircuitDigest(const Circuit& circuit) {
  circuit.Validate();
  std::uint64_t hash = 14695981039346656037ULL;
  HashUint64(hash, circuit.num_qubits);
  HashUint64(hash, circuit.seed);
  HashUint64(hash, circuit.gates.size());
  for (const auto& gate : circuit.gates) {
    HashUint64(hash, gate.name.size());
    HashBytes(hash, gate.name.data(), gate.name.size());
    HashUint64(hash, gate.targets.size());
    for (const auto target : gate.targets) {
      HashUint64(hash, target);
    }
    HashUint64(hash, gate.controls.size());
    for (const auto& control : gate.controls) {
      HashUint64(hash, control.qubit);
      HashUint64(hash, control.value ? 1U : 0U);
    }
    HashUint64(hash, gate.matrix.size());
    for (const auto& element : gate.matrix) {
      HashDouble(hash, element.real());
      HashDouble(hash, element.imag());
    }
  }
  std::ostringstream stream;
  stream << "fnv1a64-canonical-v1:" << std::hex << std::setfill('0')
         << std::setw(16) << hash;
  return stream.str();
}

}  // namespace sparseq
