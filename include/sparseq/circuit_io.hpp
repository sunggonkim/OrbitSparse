#pragma once

#include <filesystem>
#include <string>

#include "sparseq/types.hpp"

namespace sparseq {

[[nodiscard]] Circuit LoadCircuitJson(const std::filesystem::path& path);
void SaveCircuitJson(const Circuit& circuit, const std::filesystem::path& path);
[[nodiscard]] std::string CircuitDigest(const Circuit& circuit);

}  // namespace sparseq
