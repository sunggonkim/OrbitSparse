#include "sparseq/cuda_backend.hpp"
#include "sparseq/cuda_sorted_sparse_inverse.hpp"
#include "sparseq/strategy_estimator.hpp"

#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace sparseq {
namespace {

constexpr unsigned int kThreadsPerBlock = 256U;
constexpr unsigned int kMaximumGridBlocks = 65535U;
std::atomic<std::int64_t> allocation_failure_countdown{-1};
std::atomic<bool> post_publication_failure_for_testing{false};
std::atomic<bool> structural_zero_misclassification_for_testing{false};

constexpr std::size_t kStructuralPublishedCount = 0U;
constexpr std::size_t kStructuralZeroDecisionCount = 1U;
constexpr std::size_t kStructuralFalseZeroCount = 2U;
constexpr std::size_t kStructuralFaultClaimed = 3U;
constexpr std::size_t kStructuralAuditCounterCount = 4U;

void MaybeFailDeviceAllocationForTesting() {
  std::int64_t current =
      allocation_failure_countdown.load(std::memory_order_relaxed);
  while (current >= 0) {
    const std::int64_t next = current == 0 ? -1 : current - 1;
    if (allocation_failure_countdown.compare_exchange_weak(
            current, next, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      if (current == 0) {
        throw std::bad_alloc();
      }
      return;
    }
  }
}

void MaybeFailPostPublicationForTesting() {
  if (post_publication_failure_for_testing.exchange(
          false, std::memory_order_relaxed)) {
    throw std::runtime_error("injected post-publication CUDA backend failure");
  }
}

[[noreturn]] void ThrowCudaError(cudaError_t error, const char* expression,
                                 const char* file, int line) {
  throw std::runtime_error(std::string("CUDA call failed: ") + expression +
                           " at " + file + ':' + std::to_string(line) +
                           ": " + cudaGetErrorString(error));
}

void CheckCuda(cudaError_t error, const char* expression, const char* file,
               int line) {
  if (error != cudaSuccess) {
    ThrowCudaError(error, expression, file, line);
  }
}

#define SPARSEQ_CUDA_CHECK(expression) \
  CheckCuda((expression), #expression, __FILE__, __LINE__)

[[nodiscard]] std::size_t CheckedElementCount(std::uint64_t count,
                                              std::size_t element_size) {
  const auto maximum = std::numeric_limits<std::size_t>::max() / element_size;
  if (count > static_cast<std::uint64_t>(maximum)) {
    throw std::length_error("CUDA allocation size is not representable");
  }
  return static_cast<std::size_t>(count);
}

[[nodiscard]] std::uint64_t CheckedMultiply(std::uint64_t lhs,
                                            std::uint64_t rhs) {
  if (rhs != 0U && lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
    throw std::length_error("CUDA allocation byte count overflows uint64_t");
  }
  return lhs * rhs;
}

[[nodiscard]] std::uint64_t CheckedAdd(std::uint64_t lhs,
                                       std::uint64_t rhs) {
  if (lhs > std::numeric_limits<std::uint64_t>::max() - rhs) {
    throw std::length_error("CUDA allocation byte count overflows uint64_t");
  }
  return lhs + rhs;
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::uint64_t count) { Allocate(count); }

  ~DeviceBuffer() {
    Release();
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0U)),
        stream_ordered_(std::exchange(other.stream_ordered_, false)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Release();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0U);
      stream_ordered_ = std::exchange(other.stream_ordered_, false);
    }
    return *this;
  }

  void Allocate(std::uint64_t count) {
    DeviceBuffer replacement;
    if (count != 0U) {
      const std::size_t converted = CheckedElementCount(count, sizeof(T));
      MaybeFailDeviceAllocationForTesting();
      const std::size_t bytes = converted * sizeof(T);
      cudaError_t allocation = cudaMallocAsync(
          reinterpret_cast<void**>(&replacement.data_), bytes, nullptr);
      if (allocation == cudaSuccess) {
        replacement.stream_ordered_ = true;
      } else if (allocation == cudaErrorNotSupported) {
        // CUDA 13 Jetson supports stream-ordered allocation. Keep the
        // correctness path portable to older CUDA devices rather than
        // requiring callers to select an allocator policy manually.
        static_cast<void>(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&replacement.data_), bytes));
      } else {
        SPARSEQ_CUDA_CHECK(allocation);
      }
      replacement.size_ = converted;
    }
    *this = std::move(replacement);
  }

  void Ensure(std::uint64_t count) {
    if (count > static_cast<std::uint64_t>(size_)) {
      Allocate(count);
    }
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::uint64_t bytes() const noexcept {
    return static_cast<std::uint64_t>(size_) * sizeof(T);
  }

 private:
  void Release() noexcept {
    if (data_ == nullptr) {
      return;
    }
    if (stream_ordered_) {
      static_cast<void>(cudaFreeAsync(data_, nullptr));
    } else {
      static_cast<void>(cudaFree(data_));
    }
    data_ = nullptr;
    size_ = 0U;
    stream_ordered_ = false;
  }

  T* data_{nullptr};
  std::size_t size_{0U};
  bool stream_ordered_{false};
};

class CudaTimer {
 public:
  CudaTimer() {
    SPARSEQ_CUDA_CHECK(cudaEventCreate(&start_));
    try {
      SPARSEQ_CUDA_CHECK(cudaEventCreate(&stop_));
    } catch (...) {
      static_cast<void>(cudaEventDestroy(start_));
      throw;
    }
  }

  ~CudaTimer() {
    static_cast<void>(cudaEventDestroy(stop_));
    static_cast<void>(cudaEventDestroy(start_));
  }

  CudaTimer(const CudaTimer&) = delete;
  CudaTimer& operator=(const CudaTimer&) = delete;

  void Start() { SPARSEQ_CUDA_CHECK(cudaEventRecord(start_)); }

  [[nodiscard]] double StopNanoseconds() {
    SPARSEQ_CUDA_CHECK(cudaEventRecord(stop_));
    SPARSEQ_CUDA_CHECK(cudaEventSynchronize(stop_));
    float milliseconds = 0.0F;
    SPARSEQ_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, stop_));
    return static_cast<double>(milliseconds) * 1.0e6;
  }

 private:
  cudaEvent_t start_{nullptr};
  cudaEvent_t stop_{nullptr};
};

template <typename Scalar>
struct DeviceComplex {
  Scalar real;
  Scalar imag;
};

template <typename Scalar>
struct DeviceMatrix2 {
  DeviceComplex<Scalar> values[4];
};

template <typename Scalar>
struct DeviceMatrix4 {
  DeviceComplex<Scalar> values[16];
};

struct DeviceControl {
  std::uint32_t qubit;
  std::uint32_t value;
};

enum class SignedUnitCode : std::uint32_t {
  kOne = 0U,
  kImaginary = 1U,
  kNegativeOne = 2U,
  kNegativeImaginary = 3U,
};

struct DeviceSignedMonomial {
  std::uint32_t dimension;
  std::uint32_t output_row[4];
  SignedUnitCode phase[4];
};

struct ExternalControlMasks {
  std::uint64_t required_one;
  std::uint64_t required_zero;
};

struct DeviceBlockMonomialAction {
  std::uint32_t target0_block_bit;
  std::uint32_t target1_block_bit;
  std::uint32_t target_count;
  DeviceSignedMonomial monomial;
  ExternalControlMasks control_masks;
};

constexpr std::uint32_t kMaximumAffineBits = 62U;

// Canonical monomial-Clifford action on the external block-ID bits:
//   |x> -> i^p(x) |M x xor c>
// where p is a degree-2 polynomial modulo four and every quadratic
// coefficient is either zero or two.
struct DeviceAffinePhaseProgram {
  std::uint32_t bit_count{};
  std::uint32_t phase_constant{};
  std::uint64_t affine_offset{};
  std::uint64_t affine_rows[kMaximumAffineBits]{};
  std::uint32_t phase_linear[kMaximumAffineBits]{};
  // Row i contains only j>i bits whose x_i*x_j coefficient is two.
  std::uint64_t phase_quadratic[kMaximumAffineBits]{};
};

struct PendingAffinePhaseProgram {
  DeviceAffinePhaseProgram program{};
  std::uint64_t actions{};
};

struct MetadataProgramTraffic {
  std::uint64_t actions{};
  std::uint64_t bytes_read{};
  std::uint64_t bytes_written{};
};

enum class StateFiniteness : std::uint8_t {
  kFinite,
  kNonfinite,
  kUnknown,
};

struct DeviceOrbit {
  std::uint64_t lower_logical;
  std::uint64_t upper_logical;
  std::int64_t lower_slot;
  std::int64_t upper_slot;
  SignedUnitCode lower_phase;
  SignedUnitCode upper_phase;
};

struct DeviceOrbit4 {
  std::uint64_t logical[4];
  std::int64_t slot[4];
  SignedUnitCode phase[4];
};

template <typename Scalar>
__device__ DeviceComplex<Scalar> Add(DeviceComplex<Scalar> lhs,
                                     DeviceComplex<Scalar> rhs) {
  return {lhs.real + rhs.real, lhs.imag + rhs.imag};
}

template <typename Scalar>
__device__ DeviceComplex<Scalar> Multiply(DeviceComplex<Scalar> lhs,
                                          DeviceComplex<Scalar> rhs) {
  return {lhs.real * rhs.real - lhs.imag * rhs.imag,
          lhs.real * rhs.imag + lhs.imag * rhs.real};
}

template <typename Scalar>
__device__ bool IsNonzero(DeviceComplex<Scalar> value) {
  // This deliberately uses exact comparison. NaN compares unequal to zero,
  // while both signs of IEEE zero compare equal.
  return value.real != Scalar{0} || value.imag != Scalar{0};
}

template <typename Scalar>
__host__ __device__ DeviceComplex<Scalar> ApplySignedUnit(
    DeviceComplex<Scalar> value, SignedUnitCode phase) {
  switch (phase) {
    case SignedUnitCode::kOne:
      return value;
    case SignedUnitCode::kNegativeOne:
      return {-value.real, -value.imag};
    case SignedUnitCode::kImaginary:
      return {-value.imag, value.real};
    case SignedUnitCode::kNegativeImaginary:
      return {value.imag, -value.real};
  }
  return value;
}

__host__ __device__ SignedUnitCode ComposeSignedUnits(
    SignedUnitCode outer, SignedUnitCode inner) {
  const auto exponent =
      (static_cast<std::uint32_t>(outer) +
       static_cast<std::uint32_t>(inner)) &
      3U;
  return static_cast<SignedUnitCode>(exponent);
}

__host__ __device__ SignedUnitCode InvertSignedUnit(SignedUnitCode phase) {
  const auto exponent =
      (4U - static_cast<std::uint32_t>(phase)) & 3U;
  return static_cast<SignedUnitCode>(exponent);
}

__host__ __device__ void ApplyBlockMonomialAction(
    const DeviceBlockMonomialAction& action, std::uint64_t& logical,
    SignedUnitCode& accumulated_phase) {
  const std::uint64_t target0_mask =
      std::uint64_t{1} << action.target0_block_bit;
  const std::uint64_t target1_mask =
      action.target_count == 2U
          ? std::uint64_t{1} << action.target1_block_bit
          : 0U;
  const bool controls_satisfied =
      (logical & action.control_masks.required_one) ==
          action.control_masks.required_one &&
      (logical & action.control_masks.required_zero) == 0U;
  if (!controls_satisfied) {
    return;
  }
  const std::uint32_t input_basis =
      ((logical & target0_mask) != 0U ? 1U : 0U) |
      ((logical & target1_mask) != 0U ? 2U : 0U);
  const std::uint32_t output_basis =
      action.monomial.output_row[input_basis];
  accumulated_phase = ComposeSignedUnits(
      action.monomial.phase[input_basis], accumulated_phase);
  logical &= ~(target0_mask | target1_mask);
  if ((output_basis & 1U) != 0U) {
    logical |= target0_mask;
  }
  if ((output_basis & 2U) != 0U) {
    logical |= target1_mask;
  }
}

__host__ __device__ std::uint32_t Parity64(std::uint64_t value) {
#if defined(__CUDA_ARCH__)
  return static_cast<std::uint32_t>(__popcll(value) & 1U);
#else
  return static_cast<std::uint32_t>(std::popcount(value) & 1U);
#endif
}

__host__ __device__ void ApplyAffinePhaseProgram(
    const DeviceAffinePhaseProgram& program, std::uint64_t& logical,
    SignedUnitCode& accumulated_phase) {
  const std::uint64_t input = logical;
  std::uint64_t output = 0U;
  std::uint32_t exponent = program.phase_constant & 3U;
  std::uint32_t quadratic_parity = 0U;
  for (std::uint32_t bit = 0U; bit < program.bit_count; ++bit) {
    const std::uint64_t mask = std::uint64_t{1} << bit;
    if ((Parity64(program.affine_rows[bit] & input) ^
         static_cast<std::uint32_t>(
             (program.affine_offset & mask) != 0U)) != 0U) {
      output |= mask;
    }
    if ((input & mask) != 0U) {
      exponent =
          (exponent + (program.phase_linear[bit] & 3U)) & 3U;
      quadratic_parity ^=
          Parity64(program.phase_quadratic[bit] & input);
    }
  }
  exponent = (exponent + (quadratic_parity << 1U)) & 3U;
  logical = output;
  accumulated_phase = ComposeSignedUnits(
      static_cast<SignedUnitCode>(exponent), accumulated_phase);
}

[[nodiscard]] DeviceAffinePhaseProgram MakeIdentityAffinePhaseProgram(
    std::uint32_t bit_count) {
  if (bit_count > kMaximumAffineBits) {
    throw std::invalid_argument(
        "affine phase program exceeds the supported logical-bit count");
  }
  DeviceAffinePhaseProgram program{};
  program.bit_count = bit_count;
  for (std::uint32_t bit = 0U; bit < bit_count; ++bit) {
    program.affine_rows[bit] = std::uint64_t{1} << bit;
  }
  return program;
}

void AddPhaseConstant(DeviceAffinePhaseProgram& program,
                      std::uint32_t coefficient) {
  program.phase_constant =
      (program.phase_constant + coefficient) & 3U;
}

// Add coefficient times the Boolean affine form
//   offset xor parity(row & x)
// to a mod-four degree-two phase polynomial.
void AddAffinePhase(DeviceAffinePhaseProgram& program, std::uint64_t row,
                    bool offset, std::uint32_t coefficient) {
  coefficient &= 3U;
  if (coefficient == 0U) {
    return;
  }
  if (offset) {
    AddPhaseConstant(program, coefficient);
  }
  const std::uint32_t linear_delta =
      offset ? ((4U - coefficient) & 3U) : coefficient;
  std::uint64_t remaining = row;
  while (remaining != 0U) {
    const std::uint32_t bit =
        static_cast<std::uint32_t>(std::countr_zero(remaining));
    program.phase_linear[bit] =
        (program.phase_linear[bit] + linear_delta) & 3U;
    remaining &= remaining - 1U;
  }
  if ((coefficient & 1U) == 0U) {
    return;
  }
  for (std::uint32_t left = 0U; left < program.bit_count; ++left) {
    const std::uint64_t left_mask = std::uint64_t{1} << left;
    if ((row & left_mask) == 0U) {
      continue;
    }
    const std::uint64_t higher_mask =
        left + 1U == 64U
            ? 0U
            : ~((std::uint64_t{1} << (left + 1U)) - 1U);
    program.phase_quadratic[left] ^= row & higher_mask;
  }
}

// Add 2*f*g, where f and g are Boolean affine forms. The factor two
// makes the GF(2) algebra exact modulo four and eliminates all cubic terms.
void AddTwiceAffineProduct(DeviceAffinePhaseProgram& program,
                           std::uint64_t left_row, bool left_offset,
                           std::uint64_t right_row, bool right_offset) {
  if (left_offset && right_offset) {
    AddPhaseConstant(program, 2U);
  }
  for (std::uint32_t bit = 0U; bit < program.bit_count; ++bit) {
    const bool left = (left_row & (std::uint64_t{1} << bit)) != 0U;
    const bool right = (right_row & (std::uint64_t{1} << bit)) != 0U;
    const bool linear =
        (left_offset && right) ^ (right_offset && left) ^ (left && right);
    if (linear) {
      program.phase_linear[bit] =
          (program.phase_linear[bit] + 2U) & 3U;
    }
  }
  for (std::uint32_t left = 0U; left < program.bit_count; ++left) {
    const bool left_in_left =
        (left_row & (std::uint64_t{1} << left)) != 0U;
    const bool left_in_right =
        (right_row & (std::uint64_t{1} << left)) != 0U;
    for (std::uint32_t right = left + 1U;
         right < program.bit_count; ++right) {
      const bool coefficient =
          (left_in_left &&
           (right_row & (std::uint64_t{1} << right)) != 0U) ^
          (left_in_right &&
           (left_row & (std::uint64_t{1} << right)) != 0U);
      if (coefficient) {
        program.phase_quadratic[left] ^=
            std::uint64_t{1} << right;
      }
    }
  }
}

struct LocalAffinePhaseUpdate {
  std::uint32_t width{};
  std::uint32_t touched_bits[2]{};
  bool output_constant[2]{};
  bool output_coefficient[2][2]{};
  std::uint32_t phase_constant{};
  std::uint32_t phase_linear[2]{};
  bool phase_quadratic{};
};

[[nodiscard]] std::optional<std::uint32_t> SingleControlBit(
    const ExternalControlMasks& controls) {
  const std::uint64_t mask =
      controls.required_one | controls.required_zero;
  if (std::popcount(mask) != 1) {
    return std::nullopt;
  }
  return static_cast<std::uint32_t>(std::countr_zero(mask));
}

[[nodiscard]] std::optional<LocalAffinePhaseUpdate>
ClassifyLocalAffinePhaseUpdate(const DeviceBlockMonomialAction& action) {
  const bool has_controls =
      (action.control_masks.required_one |
       action.control_masks.required_zero) != 0U;
  if (action.target_count == 0U || action.target_count > 2U ||
      (action.target_count == 2U && has_controls)) {
    return std::nullopt;
  }

  LocalAffinePhaseUpdate update{};
  update.width = action.target_count;
  update.touched_bits[0] = action.target0_block_bit;
  if (action.target_count == 2U) {
    update.touched_bits[1] = action.target1_block_bit;
  } else if (has_controls) {
    const std::optional<std::uint32_t> control =
        SingleControlBit(action.control_masks);
    if (!control.has_value() || *control == action.target0_block_bit) {
      return std::nullopt;
    }
    update.width = 2U;
    update.touched_bits[1] = *control;
  }

  const std::uint32_t entry_count = 1U << update.width;
  std::uint32_t output[4]{};
  std::uint32_t phase[4]{};
  for (std::uint32_t input = 0U; input < entry_count; ++input) {
    std::uint64_t logical = 0U;
    for (std::uint32_t bit = 0U; bit < update.width; ++bit) {
      if ((input & (1U << bit)) != 0U) {
        logical |= std::uint64_t{1} << update.touched_bits[bit];
      }
    }
    SignedUnitCode accumulated = SignedUnitCode::kOne;
    ApplyBlockMonomialAction(action, logical, accumulated);
    std::uint32_t local_output = 0U;
    for (std::uint32_t bit = 0U; bit < update.width; ++bit) {
      if ((logical & (std::uint64_t{1} << update.touched_bits[bit])) !=
          0U) {
        local_output |= 1U << bit;
      }
    }
    output[input] = local_output;
    phase[input] = static_cast<std::uint32_t>(accumulated);
  }

  for (std::uint32_t output_bit = 0U; output_bit < update.width;
       ++output_bit) {
    const bool value0 = (output[0] & (1U << output_bit)) != 0U;
    update.output_constant[output_bit] = value0;
    for (std::uint32_t input_bit = 0U; input_bit < update.width;
         ++input_bit) {
      update.output_coefficient[output_bit][input_bit] =
          value0 ^
          ((output[1U << input_bit] & (1U << output_bit)) != 0U);
    }
    for (std::uint32_t input = 0U; input < entry_count; ++input) {
      bool predicted = value0;
      for (std::uint32_t input_bit = 0U; input_bit < update.width;
           ++input_bit) {
        predicted ^=
            update.output_coefficient[output_bit][input_bit] &&
            ((input & (1U << input_bit)) != 0U);
      }
      if (predicted !=
          ((output[input] & (1U << output_bit)) != 0U)) {
        return std::nullopt;
      }
    }
  }

  update.phase_constant = phase[0] & 3U;
  update.phase_linear[0] =
      (phase[1] + 4U - update.phase_constant) & 3U;
  if (update.width == 2U) {
    update.phase_linear[1] =
        (phase[2] + 4U - update.phase_constant) & 3U;
    const std::uint32_t quadratic =
        (phase[3] + 12U - update.phase_constant -
         update.phase_linear[0] - update.phase_linear[1]) &
        3U;
    if ((quadratic & 1U) != 0U) {
      return std::nullopt;
    }
    update.phase_quadratic = quadratic == 2U;
  }
  for (std::uint32_t input = 0U; input < entry_count; ++input) {
    std::uint32_t predicted = update.phase_constant;
    if ((input & 1U) != 0U) {
      predicted += update.phase_linear[0];
    }
    if ((input & 2U) != 0U) {
      predicted += update.phase_linear[1];
    }
    if (update.phase_quadratic && (input & 3U) == 3U) {
      predicted += 2U;
    }
    if ((predicted & 3U) != phase[input]) {
      return std::nullopt;
    }
  }
  return update;
}

[[nodiscard]] bool TryComposeAffinePhaseProgram(
    const DeviceBlockMonomialAction& action,
    DeviceAffinePhaseProgram& program) {
  const std::optional<LocalAffinePhaseUpdate> update =
      ClassifyLocalAffinePhaseUpdate(action);
  if (!update.has_value()) {
    return false;
  }
  DeviceAffinePhaseProgram next = program;
  AddPhaseConstant(next, update->phase_constant);
  for (std::uint32_t input = 0U; input < update->width; ++input) {
    const std::uint32_t bit = update->touched_bits[input];
    if (bit >= program.bit_count) {
      return false;
    }
    AddAffinePhase(
        next, program.affine_rows[bit],
        (program.affine_offset & (std::uint64_t{1} << bit)) != 0U,
        update->phase_linear[input]);
  }
  if (update->phase_quadratic) {
    const std::uint32_t left = update->touched_bits[0];
    const std::uint32_t right = update->touched_bits[1];
    AddTwiceAffineProduct(
        next, program.affine_rows[left],
        (program.affine_offset & (std::uint64_t{1} << left)) != 0U,
        program.affine_rows[right],
        (program.affine_offset & (std::uint64_t{1} << right)) != 0U);
  }

  for (std::uint32_t output = 0U; output < update->width; ++output) {
    std::uint64_t row = 0U;
    bool offset = update->output_constant[output];
    for (std::uint32_t input = 0U; input < update->width; ++input) {
      if (!update->output_coefficient[output][input]) {
        continue;
      }
      const std::uint32_t input_bit = update->touched_bits[input];
      row ^= program.affine_rows[input_bit];
      offset ^=
          (program.affine_offset &
           (std::uint64_t{1} << input_bit)) != 0U;
    }
    const std::uint32_t output_bit = update->touched_bits[output];
    next.affine_rows[output_bit] = row;
    const std::uint64_t output_mask =
        std::uint64_t{1} << output_bit;
    if (offset) {
      next.affine_offset |= output_mask;
    } else {
      next.affine_offset &= ~output_mask;
    }
  }
  program = next;
  return true;
}

[[nodiscard]] bool AffineProgramHasPhase(
    const DeviceAffinePhaseProgram& program) {
  if ((program.phase_constant & 3U) != 0U) {
    return true;
  }
  for (std::uint32_t bit = 0U; bit < program.bit_count; ++bit) {
    if ((program.phase_linear[bit] & 3U) != 0U ||
        program.phase_quadratic[bit] != 0U) {
      return true;
    }
  }
  return false;
}

__device__ std::uint64_t InsertZeroBit(std::uint64_t compact,
                                      std::uint32_t bit) {
  const std::uint64_t lower_mask =
      bit == 0U ? 0U : ((std::uint64_t{1} << bit) - 1U);
  return ((compact & ~lower_mask) << 1U) | (compact & lower_mask);
}

__device__ std::uint64_t InsertZeroBits(std::uint64_t compact,
                                       std::uint32_t bit0, bool use_bit0,
                                       std::uint32_t bit1, bool use_bit1) {
  if (use_bit0 && use_bit1) {
    const std::uint32_t lower = min(bit0, bit1);
    const std::uint32_t upper = max(bit0, bit1);
    return InsertZeroBit(InsertZeroBit(compact, lower), upper);
  }
  if (use_bit0) {
    return InsertZeroBit(compact, bit0);
  }
  if (use_bit1) {
    return InsertZeroBit(compact, bit1);
  }
  return compact;
}

__device__ bool ControlsSatisfied(std::uint64_t basis_index,
                                  const DeviceControl* controls,
                                  std::uint32_t control_count) {
  for (std::uint32_t index = 0U; index < control_count; ++index) {
    const std::uint32_t actual =
        static_cast<std::uint32_t>((basis_index >> controls[index].qubit) & 1U);
    if (actual != controls[index].value) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] unsigned int GridFor(std::uint64_t work_items,
                                   unsigned int threads = kThreadsPerBlock) {
  if (work_items == 0U) {
    return 0U;
  }
  const std::uint64_t blocks =
      (work_items + static_cast<std::uint64_t>(threads) - 1U) /
      static_cast<std::uint64_t>(threads);
  return static_cast<unsigned int>(
      std::min<std::uint64_t>(blocks, kMaximumGridBlocks));
}

[[nodiscard]] unsigned int BlockGridFor(std::uint64_t blocks) {
  if (blocks == 0U) {
    return 0U;
  }
  return static_cast<unsigned int>(
      std::min<std::uint64_t>(blocks, kMaximumGridBlocks));
}

template <typename Scalar>
__global__ void DenseOneTargetKernel(DeviceComplex<Scalar>* state,
                                     std::uint64_t pair_count,
                                     std::uint32_t target,
                                     DeviceMatrix2<Scalar> matrix,
                                     const DeviceControl* controls,
                                     std::uint32_t control_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target_mask = std::uint64_t{1} << target;
  for (std::uint64_t pair = first; pair < pair_count; pair += stride) {
    const std::uint64_t lower = InsertZeroBit(pair, target);
    if (!ControlsSatisfied(lower, controls, control_count)) {
      continue;
    }
    const std::uint64_t upper = lower | target_mask;
    const DeviceComplex<Scalar> input_lower = state[lower];
    const DeviceComplex<Scalar> input_upper = state[upper];
    state[lower] = Add(Multiply(matrix.values[0], input_lower),
                       Multiply(matrix.values[1], input_upper));
    state[upper] = Add(Multiply(matrix.values[2], input_lower),
                       Multiply(matrix.values[3], input_upper));
  }
}

template <typename Scalar>
__global__ void DenseTwoTargetKernel(DeviceComplex<Scalar>* state,
                                     std::uint64_t orbit_count,
                                     std::uint32_t target0,
                                     std::uint32_t target1,
                                     DeviceMatrix4<Scalar> matrix,
                                     const DeviceControl* controls,
                                     std::uint32_t control_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target0_mask = std::uint64_t{1} << target0;
  const std::uint64_t target1_mask = std::uint64_t{1} << target1;
  for (std::uint64_t orbit = first; orbit < orbit_count; orbit += stride) {
    const std::uint64_t base =
        InsertZeroBits(orbit, target0, true, target1, true);
    if (!ControlsSatisfied(base, controls, control_count)) {
      continue;
    }
    DeviceComplex<Scalar> input[4];
    DeviceComplex<Scalar> output[4];
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t offset =
          ((basis & 1U) != 0U ? target0_mask : 0U) |
          ((basis & 2U) != 0U ? target1_mask : 0U);
      input[basis] = state[base | offset];
    }
#pragma unroll
    for (std::uint32_t row = 0U; row < 4U; ++row) {
      DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
      for (std::uint32_t column = 0U; column < 4U; ++column) {
        sum = Add(sum,
                  Multiply(matrix.values[row * 4U + column], input[column]));
      }
      output[row] = sum;
    }
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t offset =
          ((basis & 1U) != 0U ? target0_mask : 0U) |
          ((basis & 2U) != 0U ? target1_mask : 0U);
      state[base | offset] = output[basis];
    }
  }
}

__device__ std::int64_t LookupSortedSparseInverse(
    CudaSortedSparseInverseView inverse, std::uint64_t query);

template <typename Scalar>
__device__ DeviceComplex<Scalar> LoadSparseAmplitudeForDiagonal(
    const DeviceComplex<Scalar>* payload,
    const std::uint64_t* active_logical, std::uint64_t current_slot,
    const std::int64_t* directory, CudaSortedSparseInverseView inverse,
    std::uint64_t block_size, std::uint64_t basis_index) {
  const std::uint64_t logical = basis_index / block_size;
  const std::uint64_t local = basis_index - logical * block_size;
  std::int64_t slot = -1;
  if (logical == active_logical[current_slot]) {
    slot = static_cast<std::int64_t>(current_slot);
  } else if (directory != nullptr) {
    slot = directory[logical];
  } else if (inverse.size != 0U) {
    slot = LookupSortedSparseInverse(inverse, logical);
  }
  return slot < 0
             ? DeviceComplex<Scalar>{Scalar{0}, Scalar{0}}
             : payload[static_cast<std::uint64_t>(slot) * block_size +
                       local];
}

// A diagonal gate maps every basis amplitude independently and therefore
// cannot activate a logical block that was absent before the gate.  Operating
// on the packed payload avoids constructing target-connected candidate
// blocks.  The caller owns the transactional clone and performs the
// authoritative exact block scan before publication.
template <typename Scalar>
__global__ void SparseOneTargetDiagonalKernel(
    const DeviceComplex<Scalar>* input_payload,
    DeviceComplex<Scalar>* output_payload,
    const std::uint64_t* active_logical,
    const std::int64_t* directory, CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t target, DeviceMatrix2<Scalar> matrix,
    const DeviceControl* controls, std::uint32_t control_count) {
  const std::uint64_t amplitude_count = active_blocks * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t packed = first; packed < amplitude_count;
       packed += stride) {
    const std::uint64_t slot = packed / block_size;
    const std::uint64_t local = packed - slot * block_size;
    const std::uint64_t basis_index =
        active_logical[slot] * block_size + local;
    if (!ControlsSatisfied(basis_index, controls, control_count)) {
      output_payload[packed] = input_payload[packed];
      continue;
    }
    const std::uint32_t basis =
        static_cast<std::uint32_t>((basis_index >> target) & 1U);
    // Preserve the generic kernel's column-ordered arithmetic, including
    // accumulation of exact off-diagonal zeros. This keeps the performance
    // ablation bitwise comparable in finite precision rather than changing
    // FMA contraction solely because the support proof removed partner loads.
    DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
    for (std::uint32_t column = 0U; column < 2U; ++column) {
      const std::uint64_t input_index =
          (basis_index & ~(std::uint64_t{1} << target)) |
          (static_cast<std::uint64_t>(column) << target);
      const DeviceComplex<Scalar> input =
          LoadSparseAmplitudeForDiagonal(
              input_payload, active_logical, slot, directory, inverse,
              block_size, input_index);
      sum = Add(
          sum, Multiply(matrix.values[basis * 2U + column],
                        input));
    }
    output_payload[packed] = sum;
  }
}

template <typename Scalar>
__global__ void SparseTwoTargetDiagonalAmplitudeKernel(
    const DeviceComplex<Scalar>* input_payload,
    DeviceComplex<Scalar>* output_payload,
    const std::uint64_t* active_logical,
    const std::int64_t* directory, CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t target0, std::uint32_t target1,
    DeviceMatrix4<Scalar> matrix, const DeviceControl* controls,
    std::uint32_t control_count) {
  const std::uint64_t amplitude_count = active_blocks * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t packed = first; packed < amplitude_count;
       packed += stride) {
    const std::uint64_t slot = packed / block_size;
    const std::uint64_t local = packed - slot * block_size;
    const std::uint64_t basis_index =
        active_logical[slot] * block_size + local;
    if (!ControlsSatisfied(basis_index, controls, control_count)) {
      output_payload[packed] = input_payload[packed];
      continue;
    }
    const std::uint32_t basis =
        static_cast<std::uint32_t>((basis_index >> target0) & 1U) |
        (static_cast<std::uint32_t>((basis_index >> target1) & 1U) << 1U);
    DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
    for (std::uint32_t column = 0U; column < 4U; ++column) {
      std::uint64_t input_index =
          basis_index &
          ~((std::uint64_t{1} << target0) |
            (std::uint64_t{1} << target1));
      if ((column & 1U) != 0U) {
        input_index |= std::uint64_t{1} << target0;
      }
      if ((column & 2U) != 0U) {
        input_index |= std::uint64_t{1} << target1;
      }
      const DeviceComplex<Scalar> input =
          LoadSparseAmplitudeForDiagonal(
              input_payload, active_logical, slot, directory, inverse,
              block_size, input_index);
      sum = Add(
          sum, Multiply(matrix.values[basis * 4U + column],
                        input));
    }
    output_payload[packed] = sum;
  }
}

template <typename Scalar>
__global__ void SparseTwoTargetDiagonalOrbitKernel(
    const DeviceComplex<Scalar>* input_payload,
    DeviceComplex<Scalar>* output_payload,
    const std::uint64_t* active_logical,
    const std::int64_t* directory, CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t block_bits, std::uint32_t target0,
    std::uint32_t target1, DeviceMatrix4<Scalar> matrix,
    const DeviceControl* controls, std::uint32_t control_count) {
  const bool target0_internal = target0 < block_bits;
  const bool target1_internal = target1 < block_bits;
  const std::uint32_t internal_count =
      static_cast<std::uint32_t>(target0_internal) +
      static_cast<std::uint32_t>(target1_internal);
  const std::uint64_t local_orbits = block_size >> internal_count;
  const std::uint64_t work_items = active_blocks * local_orbits;
  const std::uint64_t target0_logical_mask =
      target0_internal ? 0U : std::uint64_t{1} << (target0 - block_bits);
  const std::uint64_t target1_logical_mask =
      target1_internal ? 0U : std::uint64_t{1} << (target1 - block_bits);
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t work = first; work < work_items; work += stride) {
    const std::uint64_t active_slot = work / local_orbits;
    const std::uint64_t compact_local =
        work - active_slot * local_orbits;
    const std::uint64_t logical_base =
        active_logical[active_slot] &
        ~(target0_logical_mask | target1_logical_mask);
    std::uint64_t logical[4];
    std::int64_t slots[4];
    std::int64_t owner = -1;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      logical[basis] =
          logical_base |
          (((basis & 1U) != 0U) ? target0_logical_mask : 0U) |
          (((basis & 2U) != 0U) ? target1_logical_mask : 0U);
      if (logical[basis] == active_logical[active_slot]) {
        slots[basis] = static_cast<std::int64_t>(active_slot);
      } else if (directory != nullptr) {
        slots[basis] = directory[logical[basis]];
      } else {
        slots[basis] =
            LookupSortedSparseInverse(inverse, logical[basis]);
      }
      if (owner < 0 && slots[basis] >= 0) {
        owner = slots[basis];
      }
    }
    if (owner != static_cast<std::int64_t>(active_slot)) {
      continue;
    }

    const std::uint64_t local_base = InsertZeroBits(
        compact_local, target0, target0_internal, target1,
        target1_internal);
    DeviceComplex<Scalar> input_values[4];
    DeviceComplex<Scalar> output_values[4];
    bool nonzero_input = false;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      std::uint64_t local = local_base;
      if (target0_internal && (basis & 1U) != 0U) {
        local |= std::uint64_t{1} << target0;
      }
      if (target1_internal && (basis & 2U) != 0U) {
        local |= std::uint64_t{1} << target1;
      }
      input_values[basis] =
          slots[basis] < 0
              ? DeviceComplex<Scalar>{Scalar{0}, Scalar{0}}
              : input_payload[
                    static_cast<std::uint64_t>(slots[basis]) * block_size +
                    local];
      output_values[basis] = input_values[basis];
      nonzero_input = nonzero_input || IsNonzero(input_values[basis]);
    }
    const std::uint64_t global_base =
        logical[0] * block_size + local_base;
    if (ControlsSatisfied(global_base, controls, control_count) &&
        nonzero_input) {
#pragma unroll
      for (std::uint32_t row = 0U; row < 4U; ++row) {
        DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
        for (std::uint32_t column = 0U; column < 4U; ++column) {
          sum = Add(sum,
                    Multiply(matrix.values[row * 4U + column],
                             input_values[column]));
        }
        output_values[row] = sum;
      }
    }
#pragma unroll
    for (std::uint32_t row = 0U; row < 4U; ++row) {
      if (slots[row] < 0) {
        continue;
      }
      std::uint64_t local = local_base;
      if (target0_internal && (row & 1U) != 0U) {
        local |= std::uint64_t{1} << target0;
      }
      if (target1_internal && (row & 2U) != 0U) {
        local |= std::uint64_t{1} << target1;
      }
      output_payload[
          static_cast<std::uint64_t>(slots[row]) * block_size + local] =
          output_values[row];
    }
  }
}

template <typename Scalar, bool CountProcessedOrbits>
__global__ void SparseInternalTargetKernel(
    DeviceComplex<Scalar>* payload, const std::uint64_t* active_logical,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t target, DeviceMatrix2<Scalar> matrix,
    const DeviceControl* controls, std::uint32_t control_count,
    unsigned long long* processed_nonzero_orbits) {
  const std::uint64_t pairs_per_block = block_size >> 1U;
  const std::uint64_t total_pairs = active_blocks * pairs_per_block;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target_mask = std::uint64_t{1} << target;
  unsigned long long local_processed = 0ULL;
  for (std::uint64_t work = first; work < total_pairs; work += stride) {
    const std::uint64_t slot = work / pairs_per_block;
    const std::uint64_t pair = work - slot * pairs_per_block;
    const std::uint64_t local_lower = InsertZeroBit(pair, target);
    const std::uint64_t global_lower =
        active_logical[slot] * block_size + local_lower;
    if (!ControlsSatisfied(global_lower, controls, control_count)) {
      continue;
    }
    const std::uint64_t lower_offset = slot * block_size + local_lower;
    const std::uint64_t upper_offset = lower_offset | target_mask;
    const DeviceComplex<Scalar> input_lower = payload[lower_offset];
    const DeviceComplex<Scalar> input_upper = payload[upper_offset];
    if (!IsNonzero(input_lower) && !IsNonzero(input_upper)) {
      continue;
    }
    if constexpr (CountProcessedOrbits) {
      ++local_processed;
    }
    payload[lower_offset] =
        Add(Multiply(matrix.values[0], input_lower),
            Multiply(matrix.values[1], input_upper));
    payload[upper_offset] =
        Add(Multiply(matrix.values[2], input_lower),
            Multiply(matrix.values[3], input_upper));
  }
  // Orbit counts are observability only: exact execution and subsequent
  // compaction never consume them.  Avoid a block-wide reduction and global
  // atomic on the normal trace-off benchmark/runtime path.
  if constexpr (!CountProcessedOrbits) {
    return;
  }
  __shared__ unsigned long long block_counts[256];
  block_counts[threadIdx.x] = local_processed;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U; offset >>= 1U) {
    if (threadIdx.x < offset) {
      block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U && block_counts[0] != 0ULL) {
    atomicAdd(processed_nonzero_orbits, block_counts[0]);
  }
}

template <typename Scalar, bool CountProcessedOrbits>
__global__ void SparseInternalTwoTargetKernel(
    DeviceComplex<Scalar>* payload, const std::uint64_t* active_logical,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t target0, std::uint32_t target1,
    DeviceMatrix4<Scalar> matrix, const DeviceControl* controls,
    std::uint32_t control_count,
    unsigned long long* processed_nonzero_orbits) {
  const std::uint64_t orbits_per_block = block_size >> 2U;
  const std::uint64_t total_orbits = active_blocks * orbits_per_block;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target0_mask = std::uint64_t{1} << target0;
  const std::uint64_t target1_mask = std::uint64_t{1} << target1;
  unsigned long long local_processed = 0ULL;
  for (std::uint64_t work = first; work < total_orbits; work += stride) {
    const std::uint64_t slot = work / orbits_per_block;
    const std::uint64_t orbit = work - slot * orbits_per_block;
    const std::uint64_t local_base =
        InsertZeroBits(orbit, target0, true, target1, true);
    const std::uint64_t global_base =
        active_logical[slot] * block_size + local_base;
    if (!ControlsSatisfied(global_base, controls, control_count)) {
      continue;
    }
    DeviceComplex<Scalar> input[4];
    DeviceComplex<Scalar> output[4];
    bool nonzero_input = false;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t local_offset =
          local_base | ((basis & 1U) != 0U ? target0_mask : 0U) |
          ((basis & 2U) != 0U ? target1_mask : 0U);
      input[basis] = payload[slot * block_size + local_offset];
      nonzero_input = nonzero_input || IsNonzero(input[basis]);
    }
    if (!nonzero_input) {
      continue;
    }
    if constexpr (CountProcessedOrbits) {
      ++local_processed;
    }
#pragma unroll
    for (std::uint32_t row = 0U; row < 4U; ++row) {
      DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
      for (std::uint32_t column = 0U; column < 4U; ++column) {
        sum = Add(sum,
                  Multiply(matrix.values[row * 4U + column], input[column]));
      }
      output[row] = sum;
    }
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t local_offset =
          local_base | ((basis & 1U) != 0U ? target0_mask : 0U) |
          ((basis & 2U) != 0U ? target1_mask : 0U);
      payload[slot * block_size + local_offset] = output[basis];
    }
  }
  if constexpr (!CountProcessedOrbits) {
    return;
  }
  __shared__ unsigned long long block_counts[256];
  block_counts[threadIdx.x] = local_processed;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U; offset >>= 1U) {
    if (threadIdx.x < offset) {
      block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U && block_counts[0] != 0ULL) {
    atomicAdd(processed_nonzero_orbits, block_counts[0]);
  }
}

template <typename Scalar, bool TraceOrbitActivity>
__global__ void TransferExternalBlockMonomialKernel(
    const DeviceComplex<Scalar>* payload,
    const std::uint64_t* active_logical, const std::int64_t* directory,
    CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint64_t block_size,
    std::uint32_t target0_block_bit, std::uint32_t target1_block_bit,
    std::uint32_t target_count, DeviceSignedMonomial monomial,
    ExternalControlMasks control_masks,
    const SignedUnitCode* block_phases,
    SignedUnitCode* output_block_phases,
    std::uint64_t* output_active_logical, std::int64_t* output_directory,
    unsigned long long* processed_nonzero_orbits) {
  const std::uint64_t target0_mask =
      std::uint64_t{1} << target0_block_bit;
  const std::uint64_t target1_mask =
      target_count == 2U ? std::uint64_t{1} << target1_block_bit : 0U;
  const std::uint64_t target_masks = target0_mask | target1_mask;
  __shared__ std::uint64_t logical;
  __shared__ std::int64_t orbit_slots[4];
  __shared__ std::int64_t owner_slot;
  __shared__ SignedUnitCode phase;
  __shared__ bool controls_satisfied;
  for (std::uint64_t slot = blockIdx.x; slot < active_blocks;
       slot += gridDim.x) {
    if (threadIdx.x == 0U) {
      logical = active_logical[slot];
      controls_satisfied =
          (logical & control_masks.required_one) ==
              control_masks.required_one &&
          (logical & control_masks.required_zero) == 0U;
      const std::uint32_t input_basis =
          ((logical & target0_mask) != 0U ? 1U : 0U) |
          ((logical & target1_mask) != 0U ? 2U : 0U);
      const std::uint32_t output_basis =
          controls_satisfied ? monomial.output_row[input_basis] : input_basis;
      phase = controls_satisfied ? monomial.phase[input_basis]
                                 : SignedUnitCode::kOne;
      std::uint64_t output_logical = logical & ~target_masks;
      if ((output_basis & 1U) != 0U) {
        output_logical |= target0_mask;
      }
      if ((output_basis & 2U) != 0U) {
        output_logical |= target1_mask;
      }
      output_active_logical[slot] = output_logical;
      if (output_directory != nullptr) {
        output_directory[output_logical] =
            static_cast<std::int64_t>(slot);
      }
      output_block_phases[slot] =
          ComposeSignedUnits(phase, block_phases[slot]);
      if constexpr (TraceOrbitActivity) {
        owner_slot = -1;
#pragma unroll
        for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
          orbit_slots[basis] = -1;
          if (basis >= monomial.dimension || !controls_satisfied) {
            continue;
          }
          const std::uint64_t orbit_base = logical & ~target_masks;
          const std::uint64_t orbit_logical =
              orbit_base |
              ((basis & 1U) != 0U ? target0_mask : 0U) |
              ((basis & 2U) != 0U ? target1_mask : 0U);
          orbit_slots[basis] =
              directory != nullptr
                  ? directory[orbit_logical]
                  : LookupSortedSparseInverse(inverse, orbit_logical);
          if (owner_slot < 0 && orbit_slots[basis] >= 0) {
            owner_slot = orbit_slots[basis];
          }
        }
      }
    }
    __syncthreads();

    if constexpr (TraceOrbitActivity) {
      __shared__ unsigned long long block_counts[256];
      unsigned long long local_processed = 0ULL;
      for (std::uint64_t local = threadIdx.x; local < block_size;
           local += blockDim.x) {
        if (!controls_satisfied ||
            static_cast<std::int64_t>(slot) != owner_slot) {
          continue;
        }
        bool nonzero = false;
#pragma unroll
        for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
          if (basis >= monomial.dimension) {
            break;
          }
          const std::int64_t orbit_slot = orbit_slots[basis];
          if (orbit_slot >= 0 &&
              IsNonzero(payload[static_cast<std::uint64_t>(orbit_slot) *
                                    block_size +
                                local])) {
            nonzero = true;
          }
        }
        if (nonzero) {
          ++local_processed;
        }
      }
      block_counts[threadIdx.x] = local_processed;
      __syncthreads();
      for (unsigned int offset = blockDim.x >> 1U; offset != 0U;
           offset >>= 1U) {
        if (threadIdx.x < offset) {
          block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0U && block_counts[0] != 0ULL) {
        atomicAdd(processed_nonzero_orbits, block_counts[0]);
      }
      __syncthreads();
    }
  }
}

__global__ void PopulateDirectoryKernel(
    const std::uint64_t* active_logical, std::uint64_t active_blocks,
    std::int64_t* directory) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks; slot += stride) {
    directory[active_logical[slot]] = static_cast<std::int64_t>(slot);
  }
}

__global__ void ExecuteBlockMonomialProgramKernel(
    const std::uint64_t* active_logical,
    const SignedUnitCode* block_phases, std::uint64_t active_blocks,
    const DeviceBlockMonomialAction* actions, std::uint64_t action_count,
    std::uint64_t* output_active_logical,
    SignedUnitCode* output_block_phases) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks; slot += stride) {
    std::uint64_t logical = active_logical[slot];
    SignedUnitCode phase = block_phases[slot];
    for (std::uint64_t action = 0U; action < action_count; ++action) {
      ApplyBlockMonomialAction(actions[action], logical, phase);
    }
    output_active_logical[slot] = logical;
    output_block_phases[slot] = phase;
  }
}

__global__ void ExecuteAffinePhaseProgramKernel(
    const std::uint64_t* active_logical,
    const SignedUnitCode* block_phases, std::uint64_t active_blocks,
    const DeviceAffinePhaseProgram* program,
    std::uint64_t* output_active_logical,
    SignedUnitCode* output_block_phases) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t slot = first; slot < active_blocks; slot += stride) {
    std::uint64_t logical = active_logical[slot];
    SignedUnitCode phase = block_phases[slot];
    ApplyAffinePhaseProgram(*program, logical, phase);
    output_active_logical[slot] = logical;
    output_block_phases[slot] = phase;
  }
}

template <typename Scalar>
__global__ void MaterializeBlockPhasesKernel(
    const DeviceComplex<Scalar>* input,
    const SignedUnitCode* block_phases, std::uint64_t active_blocks,
    std::uint64_t block_size, DeviceComplex<Scalar>* output) {
  __shared__ SignedUnitCode phase;
  for (std::uint64_t slot = blockIdx.x; slot < active_blocks;
       slot += gridDim.x) {
    if (threadIdx.x == 0U) {
      phase = block_phases[slot];
    }
    __syncthreads();
    const std::uint64_t base = slot * block_size;
    for (std::uint64_t local = threadIdx.x; local < block_size;
         local += blockDim.x) {
      output[base + local] = ApplySignedUnit(input[base + local], phase);
    }
    __syncthreads();
  }
}

__global__ void BuildActiveOrbitsKernel(
    const SignedUnitCode* block_phases, const std::int64_t* directory,
    std::uint64_t candidate_orbits, std::uint32_t target_block_bit,
    DeviceOrbit* active_orbits, unsigned long long* active_orbit_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target_mask =
      std::uint64_t{1} << target_block_bit;
  for (std::uint64_t orbit = first; orbit < candidate_orbits;
       orbit += stride) {
    const std::uint64_t lower = InsertZeroBit(orbit, target_block_bit);
    const std::uint64_t upper = lower | target_mask;
    const std::int64_t lower_slot = directory[lower];
    const std::int64_t upper_slot = directory[upper];
    if (lower_slot >= 0 || upper_slot >= 0) {
      const unsigned long long output = atomicAdd(active_orbit_count, 1ULL);
      active_orbits[output] = {
          lower,
          upper,
          lower_slot,
          upper_slot,
          lower_slot >= 0
              ? block_phases[static_cast<std::uint64_t>(lower_slot)]
              : SignedUnitCode::kOne,
          upper_slot >= 0
              ? block_phases[static_cast<std::uint64_t>(upper_slot)]
              : SignedUnitCode::kOne};
    }
  }
}

__device__ std::uint32_t PackedExternalPattern(std::uint32_t basis,
                                              bool target0_external,
                                              bool target1_external) {
  std::uint32_t pattern = 0U;
  std::uint32_t destination_bit = 0U;
  if (target0_external) {
    pattern |= (basis & 1U) << destination_bit;
    ++destination_bit;
  }
  if (target1_external) {
    pattern |= ((basis >> 1U) & 1U) << destination_bit;
  }
  return pattern;
}

__device__ std::uint32_t BasisForExternalPattern(
    std::uint32_t pattern, bool target0_external, bool target1_external) {
  std::uint32_t basis = 0U;
  std::uint32_t source_bit = 0U;
  if (target0_external) {
    basis |= ((pattern >> source_bit) & 1U);
    ++source_bit;
  }
  if (target1_external) {
    basis |= ((pattern >> source_bit) & 1U) << 1U;
  }
  return basis;
}

__global__ void BuildActiveTwoTargetOrbitsKernel(
    const SignedUnitCode* block_phases, const std::int64_t* directory,
    std::uint64_t candidate_orbits, std::uint32_t target0_block_bit,
    bool target0_external,
    std::uint32_t target1_block_bit, bool target1_external,
    DeviceOrbit4* active_orbits,
    unsigned long long* active_orbit_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t orbit = first; orbit < candidate_orbits;
       orbit += stride) {
    const std::uint64_t base = InsertZeroBits(
        orbit, target0_block_bit, target0_external, target1_block_bit,
        target1_external);
    DeviceOrbit4 descriptor{};
    bool active = false;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t target0_mask =
          target0_external && (basis & 1U) != 0U
              ? (std::uint64_t{1} << target0_block_bit)
              : 0U;
      const std::uint64_t target1_mask =
          target1_external && (basis & 2U) != 0U
              ? (std::uint64_t{1} << target1_block_bit)
              : 0U;
      const std::uint64_t logical = base | target0_mask | target1_mask;
      descriptor.logical[basis] = logical;
      descriptor.slot[basis] = directory[logical];
      descriptor.phase[basis] =
          descriptor.slot[basis] >= 0
              ? block_phases[
                    static_cast<std::uint64_t>(descriptor.slot[basis])]
              : SignedUnitCode::kOne;
      active = active || descriptor.slot[basis] >= 0;
    }
    if (active) {
      const unsigned long long output = atomicAdd(active_orbit_count, 1ULL);
      active_orbits[output] = descriptor;
    }
  }
}

__device__ std::int64_t LookupSortedSparseInverse(
    CudaSortedSparseInverseView inverse, std::uint64_t query) {
  std::uint64_t begin = 0U;
  std::uint64_t end = inverse.size;
  while (begin < end) {
    const std::uint64_t middle = begin + (end - begin) / 2U;
    if (inverse.logical_block_ids[middle] < query) {
      begin = middle + 1U;
    } else {
      end = middle;
    }
  }
  if (begin == inverse.size ||
      inverse.logical_block_ids[begin] != query) {
    return -1;
  }
  const std::uint64_t slot = inverse.physical_slots[begin];
  return slot <=
                 static_cast<std::uint64_t>(
                     std::numeric_limits<std::int64_t>::max())
             ? static_cast<std::int64_t>(slot)
             : -1;
}

// Experimental same-binary ablation: visit the compact active-ID array instead
// of scanning the complete logical orbit domain. Partner slots come from the
// persistent sorted sparse inverse, so this orbit-construction path performs
// no logical-domain directory lookup. Every active ID in a target orbit
// observes the same first occupied slot, which elects exactly one canonical
// owner without an additional deduplication structure.
__global__ void BuildActiveIdOrbitsKernel(
    const std::uint64_t* active_logical,
    const SignedUnitCode* block_phases,
    CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint32_t target_block_bit,
    DeviceOrbit* active_orbits, unsigned long long* active_orbit_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target_mask =
      std::uint64_t{1} << target_block_bit;
  for (std::uint64_t active_slot = first; active_slot < active_blocks;
       active_slot += stride) {
    const std::uint64_t logical = active_logical[active_slot];
    const std::uint64_t lower = logical & ~target_mask;
    const std::uint64_t upper = lower | target_mask;
    const std::int64_t lower_slot =
        LookupSortedSparseInverse(inverse, lower);
    const std::int64_t upper_slot =
        LookupSortedSparseInverse(inverse, upper);
    const std::int64_t owner_slot =
        lower_slot >= 0 ? lower_slot : upper_slot;
    if (owner_slot < 0 ||
        static_cast<std::int64_t>(active_slot) != owner_slot) {
      continue;
    }
    const unsigned long long output = atomicAdd(active_orbit_count, 1ULL);
    active_orbits[output] = {
        lower,
        upper,
        lower_slot,
        upper_slot,
        lower_slot >= 0
            ? block_phases[static_cast<std::uint64_t>(lower_slot)]
            : SignedUnitCode::kOne,
        upper_slot >= 0
            ? block_phases[static_cast<std::uint64_t>(upper_slot)]
            : SignedUnitCode::kOne};
  }
}

__global__ void BuildActiveIdTwoTargetOrbitsKernel(
    const std::uint64_t* active_logical,
    const SignedUnitCode* block_phases,
    CudaSortedSparseInverseView inverse,
    std::uint64_t active_blocks, std::uint32_t target0_block_bit,
    bool target0_external, std::uint32_t target1_block_bit,
    bool target1_external, DeviceOrbit4* active_orbits,
    unsigned long long* active_orbit_count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t target0_mask =
      target0_external ? std::uint64_t{1} << target0_block_bit : 0U;
  const std::uint64_t target1_mask =
      target1_external ? std::uint64_t{1} << target1_block_bit : 0U;
  const std::uint64_t target_masks = target0_mask | target1_mask;
  for (std::uint64_t active_slot = first; active_slot < active_blocks;
       active_slot += stride) {
    const std::uint64_t base =
        active_logical[active_slot] & ~target_masks;
    DeviceOrbit4 descriptor{};
    std::int64_t owner_slot = -1;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      const std::uint64_t logical =
          base | (((basis & 1U) != 0U) ? target0_mask : 0U) |
          (((basis & 2U) != 0U) ? target1_mask : 0U);
      descriptor.logical[basis] = logical;
      descriptor.slot[basis] =
          LookupSortedSparseInverse(inverse, logical);
      descriptor.phase[basis] =
          descriptor.slot[basis] >= 0
              ? block_phases[
                    static_cast<std::uint64_t>(descriptor.slot[basis])]
              : SignedUnitCode::kOne;
      if (owner_slot < 0 && descriptor.slot[basis] >= 0) {
        owner_slot = descriptor.slot[basis];
      }
    }
    if (owner_slot < 0 ||
        static_cast<std::int64_t>(active_slot) != owner_slot) {
      continue;
    }
    const unsigned long long output = atomicAdd(active_orbit_count, 1ULL);
    active_orbits[output] = descriptor;
  }
}

template <typename Scalar, bool CountProcessedOrbits>
__global__ void SparseTwoTargetKernel(
    const DeviceComplex<Scalar>* input, std::uint64_t block_size,
    const DeviceOrbit4* orbits, std::uint64_t orbit_count,
    std::uint32_t target0, bool target0_internal, std::uint32_t target1,
    bool target1_internal, std::uint32_t output_blocks_per_orbit,
    DeviceComplex<Scalar>* candidate_output,
    std::uint64_t* candidate_logical,
    SignedUnitCode* candidate_block_phases, DeviceMatrix4<Scalar> matrix,
    const DeviceControl* controls, std::uint32_t control_count,
    unsigned long long* processed_nonzero_orbits) {
  const std::uint32_t internal_count =
      static_cast<std::uint32_t>(target0_internal) +
      static_cast<std::uint32_t>(target1_internal);
  const std::uint64_t local_orbits = block_size >> internal_count;
  const std::uint64_t total = orbit_count * local_orbits;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const bool target0_external = !target0_internal;
  const bool target1_external = !target1_internal;
  unsigned long long local_processed = 0ULL;
  for (std::uint64_t work = first; work < total; work += stride) {
    const std::uint64_t orbit_index = work / local_orbits;
    const std::uint64_t compact_local = work - orbit_index * local_orbits;
    const std::uint64_t local_base = InsertZeroBits(
        compact_local, target0, target0_internal, target1, target1_internal);
    const DeviceOrbit4 descriptor = orbits[orbit_index];
    DeviceComplex<Scalar> input_values[4];
    DeviceComplex<Scalar> output_values[4];
    const DeviceComplex<Scalar> zero{Scalar{0}, Scalar{0}};
    SignedUnitCode anchor_phase = SignedUnitCode::kOne;
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      if (descriptor.slot[basis] >= 0) {
        anchor_phase = descriptor.phase[basis];
        break;
      }
    }
    const SignedUnitCode inverse_anchor = InvertSignedUnit(anchor_phase);
#pragma unroll
    for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
      std::uint64_t local = local_base;
      if (target0_internal && (basis & 1U) != 0U) {
        local |= std::uint64_t{1} << target0;
      }
      if (target1_internal && (basis & 2U) != 0U) {
        local |= std::uint64_t{1} << target1;
      }
      input_values[basis] = descriptor.slot[basis] < 0
                                ? zero
                                : input[static_cast<std::uint64_t>(
                                            descriptor.slot[basis]) *
                                            block_size +
                                        local];
      if (candidate_block_phases != nullptr &&
          descriptor.slot[basis] >= 0) {
        input_values[basis] = ApplySignedUnit(
            input_values[basis],
            ComposeSignedUnits(descriptor.phase[basis], inverse_anchor));
      }
      output_values[basis] = input_values[basis];
    }
    const std::uint64_t global_base =
        descriptor.logical[0] * block_size + local_base;
    if (ControlsSatisfied(global_base, controls, control_count)) {
      bool nonzero_input = false;
#pragma unroll
      for (std::uint32_t basis = 0U; basis < 4U; ++basis) {
        nonzero_input = nonzero_input || IsNonzero(input_values[basis]);
      }
      if (nonzero_input) {
        if constexpr (CountProcessedOrbits) {
          ++local_processed;
        }
#pragma unroll
        for (std::uint32_t row = 0U; row < 4U; ++row) {
          DeviceComplex<Scalar> sum{Scalar{0}, Scalar{0}};
#pragma unroll
          for (std::uint32_t column = 0U; column < 4U; ++column) {
            sum = Add(sum, Multiply(matrix.values[row * 4U + column],
                                    input_values[column]));
          }
          output_values[row] = sum;
        }
      }
    }
#pragma unroll
    for (std::uint32_t row = 0U; row < 4U; ++row) {
      std::uint64_t local = local_base;
      if (target0_internal && (row & 1U) != 0U) {
        local |= std::uint64_t{1} << target0;
      }
      if (target1_internal && (row & 2U) != 0U) {
        local |= std::uint64_t{1} << target1;
      }
      const std::uint32_t pattern = PackedExternalPattern(
          row, target0_external, target1_external);
      const std::uint64_t output_slot =
          orbit_index * output_blocks_per_orbit + pattern;
      candidate_output[output_slot * block_size + local] =
          output_values[row];
    }
    if (compact_local == 0U) {
      for (std::uint32_t pattern = 0U; pattern < output_blocks_per_orbit;
           ++pattern) {
        const std::uint32_t basis = BasisForExternalPattern(
            pattern, target0_external, target1_external);
        candidate_logical[orbit_index * output_blocks_per_orbit + pattern] =
            descriptor.logical[basis];
        if (candidate_block_phases != nullptr) {
          candidate_block_phases[
              orbit_index * output_blocks_per_orbit + pattern] =
              anchor_phase;
        }
      }
    }
  }
  if constexpr (!CountProcessedOrbits) {
    return;
  }
  __shared__ unsigned long long block_counts[256];
  block_counts[threadIdx.x] = local_processed;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U; offset >>= 1U) {
    if (threadIdx.x < offset) {
      block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U && block_counts[0] != 0ULL) {
    atomicAdd(processed_nonzero_orbits, block_counts[0]);
  }
}

template <typename Scalar, bool CountProcessedOrbits>
__global__ void SparseExternalTargetKernel(
    const DeviceComplex<Scalar>* input, std::uint64_t block_size,
    const DeviceOrbit* orbits, std::uint64_t orbit_count,
    DeviceComplex<Scalar>* candidate_output,
    std::uint64_t* candidate_logical,
    SignedUnitCode* candidate_block_phases, DeviceMatrix2<Scalar> matrix,
    const DeviceControl* controls, std::uint32_t control_count,
    unsigned long long* processed_nonzero_orbits) {
  const std::uint64_t total = orbit_count * block_size;
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  unsigned long long local_processed = 0ULL;
  for (std::uint64_t work = first; work < total; work += stride) {
    const std::uint64_t orbit_index = work / block_size;
    const std::uint64_t local = work - orbit_index * block_size;
    const DeviceOrbit orbit = orbits[orbit_index];
    const DeviceComplex<Scalar> zero{Scalar{0}, Scalar{0}};
    const SignedUnitCode anchor_phase =
        orbit.lower_slot >= 0 ? orbit.lower_phase : orbit.upper_phase;
    const SignedUnitCode inverse_anchor = InvertSignedUnit(anchor_phase);
    DeviceComplex<Scalar> input_lower =
        orbit.lower_slot < 0
            ? zero
            : input[static_cast<std::uint64_t>(orbit.lower_slot) * block_size +
                    local];
    DeviceComplex<Scalar> input_upper =
        orbit.upper_slot < 0
            ? zero
            : input[static_cast<std::uint64_t>(orbit.upper_slot) * block_size +
                    local];
    if (candidate_block_phases != nullptr) {
      if (orbit.lower_slot >= 0) {
        input_lower = ApplySignedUnit(
            input_lower,
            ComposeSignedUnits(orbit.lower_phase, inverse_anchor));
      }
      if (orbit.upper_slot >= 0) {
        input_upper = ApplySignedUnit(
            input_upper,
            ComposeSignedUnits(orbit.upper_phase, inverse_anchor));
      }
    }
    DeviceComplex<Scalar> output_lower = input_lower;
    DeviceComplex<Scalar> output_upper = input_upper;
    const std::uint64_t global_lower = orbit.lower_logical * block_size + local;
    if (ControlsSatisfied(global_lower, controls, control_count)) {
      if (IsNonzero(input_lower) || IsNonzero(input_upper)) {
        if constexpr (CountProcessedOrbits) {
          ++local_processed;
        }
        output_lower = Add(Multiply(matrix.values[0], input_lower),
                           Multiply(matrix.values[1], input_upper));
        output_upper = Add(Multiply(matrix.values[2], input_lower),
                           Multiply(matrix.values[3], input_upper));
      }
    }
    const std::uint64_t lower_output_slot = orbit_index << 1U;
    const std::uint64_t upper_output_slot = lower_output_slot + 1U;
    candidate_output[lower_output_slot * block_size + local] = output_lower;
    candidate_output[upper_output_slot * block_size + local] = output_upper;
    if (local == 0U) {
      candidate_logical[lower_output_slot] = orbit.lower_logical;
      candidate_logical[upper_output_slot] = orbit.upper_logical;
      if (candidate_block_phases != nullptr) {
        candidate_block_phases[lower_output_slot] = anchor_phase;
        candidate_block_phases[upper_output_slot] = anchor_phase;
      }
    }
  }
  if constexpr (!CountProcessedOrbits) {
    return;
  }
  __shared__ unsigned long long block_counts[256];
  block_counts[threadIdx.x] = local_processed;
  __syncthreads();
  for (unsigned int offset = blockDim.x >> 1U; offset != 0U; offset >>= 1U) {
    if (threadIdx.x < offset) {
      block_counts[threadIdx.x] += block_counts[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0U && block_counts[0] != 0ULL) {
    atomicAdd(processed_nonzero_orbits, block_counts[0]);
  }
}

template <typename Scalar>
__device__ unsigned int ClassifyExactActiveBlock(
    const DeviceComplex<Scalar>* payload, std::uint64_t input_base,
    std::uint64_t block_size, unsigned int* warp_active) {
  static_assert(kThreadsPerBlock % 32U == 0U);
  constexpr unsigned int kWarpsPerBlock = kThreadsPerBlock / 32U;
  bool local_active = false;
  for (std::uint64_t local = threadIdx.x; local < block_size;
       local += blockDim.x) {
    local_active = local_active || IsNonzero(payload[input_base + local]);
  }
  const unsigned int warp_mask = __ballot_sync(0xffffffffU, local_active);
  if ((threadIdx.x & 31U) == 0U) {
    warp_active[threadIdx.x / 32U] = warp_mask == 0U ? 0U : 1U;
  }
  __syncthreads();
  unsigned int is_active = 0U;
  if (threadIdx.x == 0U) {
#pragma unroll
    for (unsigned int warp = 0U; warp < kWarpsPerBlock; ++warp) {
      is_active |= warp_active[warp];
    }
  }
  // No warp may start classifying the next candidate until thread 0 has
  // consumed every shared warp flag for this candidate.
  __syncthreads();
  return is_active;
}

// Veto a destructive zero decision unless a second exact pass over the same
// generation-bound candidate payload also finds no nonzero value. The witness
// uses an independent shared atomic reduction instead of the classifier's
// warp-ballot reduction. This is intentionally executed only for proposed
// zero blocks.
template <typename Scalar>
__device__ unsigned int AuditStructuralZeroDecision(
    const DeviceComplex<Scalar>* payload, std::uint64_t input_base,
    std::uint64_t block_size, unsigned int classifier_active,
    bool inject_misclassification, unsigned int* witness_active,
    unsigned int* publish_active, unsigned long long* audit_counters) {
  if (threadIdx.x == 0U) {
    unsigned int proposed_active = classifier_active;
    if (inject_misclassification && proposed_active != 0U &&
        atomicCAS(
            &audit_counters[kStructuralFaultClaimed], 0ULL, 1ULL) == 0ULL) {
      proposed_active = 0U;
    }
    *publish_active = proposed_active;
  }
  __syncthreads();

  if (*publish_active == 0U) {
    if (threadIdx.x == 0U) {
      *witness_active = 0U;
    }
    __syncthreads();
    bool local_witness = false;
    for (std::uint64_t local = threadIdx.x; local < block_size;
         local += blockDim.x) {
      local_witness =
          local_witness || IsNonzero(payload[input_base + local]);
    }
    if (local_witness) {
      atomicExch(witness_active, 1U);
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
      atomicAdd(
          &audit_counters[kStructuralZeroDecisionCount], 1ULL);
      if (*witness_active != 0U) {
        atomicAdd(
            &audit_counters[kStructuralFalseZeroCount], 1ULL);
        // A caught false-zero is evidence of a classifier defect, not
        // permission to corrupt the state. Preserve it for publication.
        *publish_active = 1U;
      }
    }
    __syncthreads();
  }
  return *publish_active;
}

template <typename Scalar>
__global__ void MarkSortedCandidateBlocksKernel(
    const DeviceComplex<Scalar>* candidate_payload,
    const std::uint64_t* sorted_candidate_indices,
    std::uint64_t block_size, std::uint64_t candidate_blocks,
    std::uint64_t* active_flags, unsigned long long* audit_counters,
    bool inject_misclassification) {
  constexpr unsigned int kWarpsPerBlock = kThreadsPerBlock / 32U;
  __shared__ unsigned int warp_active[kWarpsPerBlock];
  __shared__ unsigned int witness_active;
  __shared__ unsigned int publish_active;
  for (std::uint64_t sorted_position = blockIdx.x;
       sorted_position < candidate_blocks;
       sorted_position += gridDim.x) {
    const std::uint64_t candidate =
        sorted_candidate_indices[sorted_position];
    const std::uint64_t input_base = candidate * block_size;
    const unsigned int is_active = ClassifyExactActiveBlock(
        candidate_payload, input_base, block_size, warp_active);
    const unsigned int audited_active = AuditStructuralZeroDecision(
        candidate_payload, input_base, block_size, is_active,
        inject_misclassification, &witness_active, &publish_active,
        audit_counters);
    if (threadIdx.x == 0U) {
      active_flags[sorted_position] =
          audited_active == 0U ? std::uint64_t{0} : std::uint64_t{1};
    }
    __syncthreads();
  }
}

// This is deliberately an exact (not tolerance-based) post-gate test.  It is
// used only to avoid a second payload copy when every transformed internal
// block remains active; a zero result always falls back to normal compaction.
template <typename Scalar>
__global__ void CountExactActiveBlocksKernel(
    const DeviceComplex<Scalar>* payload, std::uint64_t block_size,
    std::uint64_t candidate_blocks, unsigned long long* active_count) {
  constexpr unsigned int kWarpsPerBlock = kThreadsPerBlock / 32U;
  __shared__ unsigned int warp_active[kWarpsPerBlock];
  for (std::uint64_t candidate = blockIdx.x; candidate < candidate_blocks;
       candidate += gridDim.x) {
    const std::uint64_t input_base = candidate * block_size;
    const unsigned int is_active = ClassifyExactActiveBlock(
        payload, input_base, block_size, warp_active);
    if (threadIdx.x == 0U) {
      if (is_active != 0U) {
        atomicAdd(active_count, 1ULL);
      }
    }
    __syncthreads();
  }
}

__global__ void InitializeSequenceKernel(std::uint64_t* values,
                                         std::uint64_t count) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = first; index < count; index += stride) {
    values[index] = index;
  }
}

__global__ void FinalizeCompactionCountKernel(
    const std::uint64_t* active_flags,
    const std::uint64_t* output_offsets, std::uint64_t candidate_blocks,
    unsigned long long* output_count) {
  if (blockIdx.x == 0U && threadIdx.x == 0U) {
    *output_count =
        candidate_blocks == 0U
            ? 0ULL
            : static_cast<unsigned long long>(
                  output_offsets[candidate_blocks - 1U] +
                  active_flags[candidate_blocks - 1U]);
  }
}

template <typename Scalar>
__global__ void ScatterSortedActiveBlocksKernel(
    const DeviceComplex<Scalar>* candidate_payload,
    const std::uint64_t* sorted_candidate_logical,
    const std::uint64_t* sorted_candidate_indices,
    const SignedUnitCode* candidate_block_phases,
    const std::uint64_t* active_flags,
    const std::uint64_t* output_offsets, std::uint64_t block_size,
    std::uint64_t candidate_blocks,
    DeviceComplex<Scalar>* compact_payload,
    std::uint64_t* compact_logical,
    SignedUnitCode* compact_block_phases) {
  for (std::uint64_t sorted_position = blockIdx.x;
       sorted_position < candidate_blocks;
       sorted_position += gridDim.x) {
    if (active_flags[sorted_position] == 0U) {
      continue;
    }
    const std::uint64_t output_slot = output_offsets[sorted_position];
    const std::uint64_t candidate =
        sorted_candidate_indices[sorted_position];
    if (threadIdx.x == 0U) {
      compact_logical[output_slot] =
          sorted_candidate_logical[sorted_position];
      if (candidate_block_phases != nullptr &&
          compact_block_phases != nullptr) {
        compact_block_phases[output_slot] =
            candidate_block_phases[candidate];
      }
    }
    const std::uint64_t input_base = candidate * block_size;
    const std::uint64_t output_base = output_slot * block_size;
    for (std::uint64_t local = threadIdx.x; local < block_size;
         local += blockDim.x) {
      compact_payload[output_base + local] =
          candidate_payload[input_base + local];
    }
  }
}

template <typename Scalar>
__global__ void CompactNonzeroBlocksKernel(
    const DeviceComplex<Scalar>* candidate_payload,
    const std::uint64_t* candidate_logical, std::uint64_t block_size,
    std::uint64_t candidate_blocks, DeviceComplex<Scalar>* compact_payload,
    std::uint64_t* compact_logical,
    const SignedUnitCode* candidate_block_phases,
    SignedUnitCode* compact_block_phases,
    std::int64_t* output_directory,
    unsigned long long* audit_counters,
    bool inject_misclassification) {
  constexpr unsigned int kWarpsPerBlock = kThreadsPerBlock / 32U;
  __shared__ unsigned int warp_active[kWarpsPerBlock];
  __shared__ unsigned int witness_active;
  __shared__ unsigned int publish_active;
  __shared__ unsigned long long output_slot;

  for (std::uint64_t candidate = blockIdx.x; candidate < candidate_blocks;
       candidate += gridDim.x) {
    const std::uint64_t input_base = candidate * block_size;
    const unsigned int is_active = ClassifyExactActiveBlock(
        candidate_payload, input_base, block_size, warp_active);
    const unsigned int audited_active = AuditStructuralZeroDecision(
        candidate_payload, input_base, block_size, is_active,
        inject_misclassification, &witness_active, &publish_active,
        audit_counters);
    if (threadIdx.x == 0U) {
      if (audited_active != 0U) {
        output_slot = atomicAdd(
            &audit_counters[kStructuralPublishedCount], 1ULL);
        const std::uint64_t logical = candidate_logical[candidate];
        compact_logical[output_slot] = logical;
        if (candidate_block_phases != nullptr &&
            compact_block_phases != nullptr) {
          compact_block_phases[output_slot] =
              candidate_block_phases[candidate];
        }
        if (output_directory != nullptr) {
          output_directory[logical] =
              static_cast<std::int64_t>(output_slot);
        }
      } else {
        output_slot = ~0ULL;
      }
    }
    __syncthreads();
    if (output_slot != ~0ULL) {
      const std::uint64_t output_base = output_slot * block_size;
      for (std::uint64_t local = threadIdx.x; local < block_size;
           local += blockDim.x) {
        compact_payload[output_base + local] =
            candidate_payload[input_base + local];
      }
    }
    __syncthreads();
  }
}

template <typename Scalar>
__global__ void CountNonzeroKernel(const DeviceComplex<Scalar>* values,
                                   std::uint64_t count,
                                   unsigned long long* result) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  unsigned long long local_count = 0ULL;
  for (std::uint64_t index = first; index < count; index += stride) {
    if (IsNonzero(values[index])) {
      ++local_count;
    }
  }
  if (local_count != 0ULL) {
    atomicAdd(result, local_count);
  }
}

template <typename Scalar>
__global__ void DetectNonfiniteKernel(const DeviceComplex<Scalar>* values,
                                      std::uint64_t count,
                                      unsigned long long* result) {
  const std::uint64_t first =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t index = first; index < count; index += stride) {
    if (!isfinite(values[index].real) || !isfinite(values[index].imag)) {
      atomicExch(result, 1ULL);
      return;
    }
  }
}

template <typename Scalar>
[[nodiscard]] DeviceComplex<Scalar> ConvertComplex(
    std::complex<double> value) {
  return {static_cast<Scalar>(value.real()),
          static_cast<Scalar>(value.imag())};
}

template <typename Scalar>
[[nodiscard]] std::complex<double> ConvertComplex(
    DeviceComplex<Scalar> value) {
  return {static_cast<double>(value.real), static_cast<double>(value.imag)};
}

template <typename Scalar>
[[nodiscard]] DeviceMatrix2<Scalar> ConvertMatrix(const Gate& gate) {
  DeviceMatrix2<Scalar> result{};
  for (std::size_t index = 0U; index < 4U; ++index) {
    result.values[index] = ConvertComplex<Scalar>(gate.matrix[index]);
  }
  return result;
}

template <typename Scalar>
[[nodiscard]] DeviceMatrix4<Scalar> ConvertMatrix4(const Gate& gate) {
  DeviceMatrix4<Scalar> result{};
  for (std::size_t index = 0U; index < 16U; ++index) {
    result.values[index] = ConvertComplex<Scalar>(gate.matrix[index]);
  }
  return result;
}

[[nodiscard]] std::vector<DeviceControl> ConvertControls(const Gate& gate) {
  std::vector<DeviceControl> controls;
  controls.reserve(gate.controls.size());
  for (const Control& control : gate.controls) {
    controls.push_back(
        DeviceControl{control.qubit, control.value ? 1U : 0U});
  }
  return controls;
}

[[nodiscard]] std::optional<SignedUnitCode> ClassifySignedUnit(
    std::complex<double> value) noexcept {
  if (value == std::complex<double>{1.0, 0.0}) {
    return SignedUnitCode::kOne;
  }
  if (value == std::complex<double>{-1.0, 0.0}) {
    return SignedUnitCode::kNegativeOne;
  }
  if (value == std::complex<double>{0.0, 1.0}) {
    return SignedUnitCode::kImaginary;
  }
  if (value == std::complex<double>{0.0, -1.0}) {
    return SignedUnitCode::kNegativeImaginary;
  }
  return std::nullopt;
}

[[nodiscard]] DeviceSignedMonomial LowerSignedMonomialChecked(
    const Gate& gate, const GateSemanticTraits& semantics) {
  if (!semantics.signed_unit_monomial) {
    throw std::invalid_argument(
        "CUDA signed-monomial lowering requires a certified semantic trait");
  }
  const std::size_t dimension = std::size_t{1} << gate.targets.size();
  if (dimension > 4U || gate.matrix.size() != dimension * dimension) {
    throw std::logic_error(
        "certified signed monomial has an unsupported CUDA matrix shape");
  }
  DeviceSignedMonomial monomial{};
  monomial.dimension = static_cast<std::uint32_t>(dimension);
  std::array<bool, 4U> occupied_rows{};
  for (std::size_t column = 0U; column < dimension; ++column) {
    std::size_t nonzero_count = 0U;
    for (std::size_t row = 0U; row < dimension; ++row) {
      const std::complex<double> value =
          gate.matrix[row * dimension + column];
      if (value == std::complex<double>{0.0, 0.0}) {
        continue;
      }
      const std::optional<SignedUnitCode> phase = ClassifySignedUnit(value);
      if (!phase.has_value() || occupied_rows[row]) {
        throw std::logic_error(
            "CUDA lowering disagrees with the signed-monomial certificate");
      }
      monomial.output_row[column] = static_cast<std::uint32_t>(row);
      monomial.phase[column] = *phase;
      occupied_rows[row] = true;
      ++nonzero_count;
    }
    if (nonzero_count != 1U) {
      throw std::logic_error(
          "CUDA lowering found a non-monomial certified matrix column");
    }
  }
  if (!std::all_of(occupied_rows.begin(),
                   occupied_rows.begin() +
                       static_cast<std::ptrdiff_t>(dimension),
                   [](bool occupied) { return occupied; })) {
    throw std::logic_error(
        "CUDA lowering found an incomplete certified monomial permutation");
  }
  return monomial;
}

[[nodiscard]] std::optional<ExternalControlMasks> ClassifyExternalControls(
    const Gate& gate, std::uint32_t block_bits) {
  ExternalControlMasks masks{};
  for (const Control& control : gate.controls) {
    if (control.qubit < block_bits) {
      return std::nullopt;
    }
    const std::uint64_t mask =
        std::uint64_t{1} << (control.qubit - block_bits);
    if (control.value) {
      masks.required_one |= mask;
    } else {
      masks.required_zero |= mask;
    }
  }
  return masks;
}

}  // namespace

class CudaBackend::Impl {
 public:
  Impl(BackendConfig config, bool sparse_mode)
      : config_(config), sparse_mode_(sparse_mode) {
    if (config_.precision != Precision::kFp32 &&
        config_.precision != Precision::kFp64) {
      throw std::invalid_argument("CudaBackend received an invalid precision");
    }
    if (config_.max_deferred_monomial_actions == 0U) {
      throw std::invalid_argument(
          "max_deferred_monomial_actions must be positive");
    }
    stats_.backend_name = sparse_mode_ ? "block_sparse_cuda" : "dense_cuda";
    stats_.structural_zero_authority =
        sparse_mode_
            ? StructuralZeroAuthority::kExactCandidatePayloadWitness
            : StructuralZeroAuthority::kNotApplicable;
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
    if (sparse_mode_) {
      pending_monomial_actions_.reserve(
          std::min(config_.gate_trace_reserve,
                   config_.max_deferred_monomial_actions));
    }
  }

  [[nodiscard]] std::string_view name() const noexcept {
    return stats_.backend_name;
  }

  [[nodiscard]] Precision precision() const noexcept { return config_.precision; }

  [[nodiscard]] std::uint32_t num_qubits() const noexcept {
    return num_qubits_;
  }

  void Initialize(std::uint32_t num_qubits) {
    if (num_qubits >= 63U) {
      throw std::invalid_argument(
          "CUDA backend requires num_qubits to be less than 63");
    }
    num_qubits_ = num_qubits;
    state_size_ = std::uint64_t{1} << num_qubits_;
    block_bits_ = std::min(config_.block_bits, num_qubits_);
    block_size_ = std::uint64_t{1} << block_bits_;
    logical_blocks_ = state_size_ / block_size_;
    initialized_ = false;
    ReleaseState();
    if (config_.precision == Precision::kFp32) {
      InitializeTyped<float>();
    } else {
      InitializeTyped<double>();
    }
    InitializeGateScratch();
    InitializeGateTimer();
    initialized_ = true;
    poisoned_ = false;
    state_finiteness_ = StateFiniteness::kFinite;
    directory_valid_ = !UsesSortedSparseInverse();
    ResetStats();
    stats_.peak_allocated_bytes = CurrentAllocatedBytes();
  }

  void ImportState(std::span<const std::complex<double>> state) {
    RequireInitialized();
    if (state.size() != CheckedElementCount(state_size_, sizeof(std::complex<double>))) {
      throw std::invalid_argument("imported state has the wrong amplitude count");
    }
    if (config_.precision == Precision::kFp32) {
      ImportTyped<float>(state);
    } else {
      ImportTyped<double>(state);
    }
    poisoned_ = false;
    ResetStats();
    stats_.peak_allocated_bytes = CurrentAllocatedBytes();
  }

  void ApplyGate(const Gate& gate) {
    RequireInitialized();
    RequireUsable();
    gate.Validate(num_qubits_);
    const GateSemanticTraits gate_semantics = AnalyzeGateSemantics(gate);
    if (gate_semantics.primary_class ==
        GateSemanticClass::kGenericFallback) {
      throw std::logic_error(
          "validated CUDA gate lacks a semantic classification");
    }
    // A sparse gate consumes at most one orbit record per currently active
    // block. Grow this non-semantic workspace before the gate transaction is
    // timed or armed for publication, then account for the retained capacity.
    // ImportState normally prepares the exact capacity, while this guard also
    // covers support growth produced by the preceding gate.
    EnsureGateScratchForActiveBlocks(active_blocks_);
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, CurrentAllocatedBytes());
    current_structural_zero_decisions_ = 0U;
    current_structural_false_zero_events_ = 0U;
    current_sparse_inverse_radix_sort_builds_ = 0U;
    current_sparse_inverse_sorted_validation_builds_ = 0U;
    current_external_all_active_direct_commits_ = 0U;
    current_external_diagonal_support_fast_path_commits_ = 0U;
    inject_structural_zero_misclassification_ =
        sparse_mode_ &&
        structural_zero_misclassification_for_testing.exchange(
            false, std::memory_order_relaxed);
    std::optional<ZeroEstimatorFeatures> estimator_features;
    std::optional<ZeroEstimatorPrediction> estimator_prediction;
    double estimator_elapsed_ns = 0.0;
    const bool estimator_shadow_evaluated =
        sparse_mode_ && config_.enable_zero_estimator_shadow;
    if (estimator_shadow_evaluated) {
      const auto prediction_start = std::chrono::steady_clock::now();
      const bool certified_signed_monomial =
          config_.enable_certified_support_fast_path &&
          gate_semantics.signed_unit_monomial;
      if (!certified_signed_monomial) {
        const std::uint32_t external_target_count =
            static_cast<std::uint32_t>(std::count_if(
                gate.targets.begin(), gate.targets.end(),
                [this](std::uint32_t target) {
                  return target >= block_bits_;
                }));
        estimator_features = ZeroEstimatorFeatures{
            .active_block_ratio =
                static_cast<double>(active_blocks_) /
                static_cast<double>(logical_blocks_),
            .target_count =
                static_cast<std::uint32_t>(gate.targets.size()),
            .external_target_count = external_target_count,
            .controlled = !gate.controls.empty(),
            .signed_monomial = false,
        };
        estimator_prediction =
            zero_estimator_.Predict(*estimator_features);
      }
      const auto prediction_stop = std::chrono::steady_clock::now();
      estimator_elapsed_ns +=
          std::chrono::duration<double, std::nano>(
              prediction_stop - prediction_start)
              .count();
    }
    input_active_blocks_for_gate_ =
        sparse_mode_ ? active_blocks_ : logical_blocks_;
    current_candidate_blocks_ = 0U;
    const std::uint64_t peak_before = stats_.peak_allocated_bytes;
    const std::uint64_t directory_materializations_before =
        directory_materializations_;
    const std::uint64_t phase_materializations_before =
        phase_materializations_;
    const std::uint64_t finiteness_scans_before = finiteness_scans_;
    const std::uint64_t metadata_epoch_depth_before = metadata_epoch_depth_;
    const std::uint64_t pending_actions_before =
        PendingMetadataActionCount();
    const std::uint64_t boundary_commits_before =
        deferred_boundary_commits_;
    const std::uint64_t inverse_radix_builds_before =
        stats_.sparse_inverse_radix_sort_builds;
    const std::uint64_t inverse_sorted_builds_before =
        stats_.sparse_inverse_sorted_validation_builds;
    const std::uint64_t external_direct_commits_before =
        stats_.external_all_active_direct_commits;
    const std::uint64_t external_diagonal_commits_before =
        stats_.external_diagonal_support_fast_path_commits;
    gate_semantics_published_ = false;
    try {
      if (config_.precision == Precision::kFp32) {
        ApplyGateTyped<float>(gate, gate_semantics);
      } else {
        ApplyGateTyped<double>(gate, gate_semantics);
      }
      if (estimator_shadow_evaluated) {
        if (stats_.gate_traces.empty()) {
          throw std::logic_error(
              "CUDA zero estimator cannot annotate a missing gate trace");
        }
        GateTrace& trace = stats_.gate_traces.back();
        trace.zero_estimator_elapsed_ns = estimator_elapsed_ns;
        if (estimator_prediction.has_value()) {
          trace.estimator_authority = estimator_prediction->authority;
          trace.zero_estimator_prediction_valid = true;
          trace.predicted_candidate_zero_block_ratio =
              estimator_prediction->candidate_zero_block_ratio;
          trace.estimator_model_maturity =
              estimator_prediction->model_maturity;
          trace.zero_estimator_observations =
              estimator_prediction->observations;
          if (trace.support_proof ==
                  SupportProofKind::kPostGateExactReduction &&
              trace.candidate_blocks != 0U) {
            if (trace.active_blocks > trace.candidate_blocks) {
              throw std::logic_error(
                  "CUDA exact-active count exceeds zero-estimator candidates");
            }
            trace.zero_estimator_observation_valid = true;
            trace.observed_candidate_zero_block_ratio =
                static_cast<double>(
                    trace.candidate_blocks - trace.active_blocks) /
                static_cast<double>(trace.candidate_blocks);
            const auto observation_start = std::chrono::steady_clock::now();
            zero_estimator_.Observe(
                *estimator_features,
                trace.observed_candidate_zero_block_ratio);
            const auto observation_stop = std::chrono::steady_clock::now();
            estimator_elapsed_ns +=
                std::chrono::duration<double, std::nano>(
                    observation_stop - observation_start)
                    .count();
          }
          trace.zero_estimator_elapsed_ns = estimator_elapsed_ns;
        }
      }
      gate_semantics_published_ = false;
    } catch (...) {
      const bool deferred_boundary_committed =
          deferred_boundary_commits_ != boundary_commits_before;
      if (!deferred_boundary_committed) {
        stats_.peak_allocated_bytes = peak_before;
        stats_.sparse_inverse_radix_sort_builds =
            inverse_radix_builds_before;
        stats_.sparse_inverse_sorted_validation_builds =
            inverse_sorted_builds_before;
        stats_.external_all_active_direct_commits =
            external_direct_commits_before;
        stats_.external_diagonal_support_fast_path_commits =
            external_diagonal_commits_before;
        directory_materializations_ = directory_materializations_before;
        phase_materializations_ = phase_materializations_before;
        finiteness_scans_ = finiteness_scans_before;
      }
      metadata_epoch_depth_ =
          PendingMetadataActionCount() == pending_actions_before
              ? metadata_epoch_depth_before
              : PendingMetadataActionCount();
      if (gate_semantics_published_) {
        poisoned_ = true;
      }
      gate_semantics_published_ = false;
      throw;
    }
  }

  void Finalize() {
    RequireInitialized();
    RequireUsable();
    if (!HasPendingMetadataProgram()) {
      return;
    }
    const MetadataProgramTraffic expected =
        MetadataProgramTrafficForPendingActions();
    if (stats_.finalization_actions >
            std::numeric_limits<std::uint64_t>::max() - expected.actions ||
        stats_.finalization_metadata_bytes_read >
            std::numeric_limits<std::uint64_t>::max() - expected.bytes_read ||
        stats_.finalization_metadata_bytes_written >
            std::numeric_limits<std::uint64_t>::max() -
                expected.bytes_written) {
      throw std::overflow_error("CUDA finalization counters overflow");
    }
    const auto start = std::chrono::steady_clock::now();
    const MetadataProgramTraffic traffic =
        FlushDeferredMetadataEpoch(0U);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ns =
        std::chrono::duration<double, std::nano>(stop - start).count();
    stats_.finalization_actions += traffic.actions;
    stats_.finalization_metadata_bytes_read += traffic.bytes_read;
    stats_.finalization_metadata_bytes_written += traffic.bytes_written;
    stats_.finalization_elapsed_ns += elapsed_ns;
    stats_.total_elapsed_ns += elapsed_ns;
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, CurrentAllocatedBytes());
  }

  [[nodiscard]] std::complex<double> Amplitude(std::uint64_t index) const {
    RequireInitialized();
    RequireUsable();
    if (index >= state_size_) {
      throw std::out_of_range("amplitude index is outside the state vector");
    }
    if (config_.precision == Precision::kFp32) {
      return AmplitudeTyped<float>(index);
    }
    return AmplitudeTyped<double>(index);
  }

  [[nodiscard]] std::vector<std::complex<double>> ExportState() const {
    RequireInitialized();
    RequireUsable();
    if (state_size_ > config_.max_export_amplitudes) {
      throw std::length_error("state exceeds max_export_amplitudes");
    }
    if (config_.precision == Precision::kFp32) {
      return ExportTyped<float>();
    }
    return ExportTyped<double>();
  }

  [[nodiscard]] std::vector<std::uint64_t> Sample(std::size_t count,
                                                  std::uint64_t seed) const {
    RequireInitialized();
    RequireUsable();
    if (count == 0U) {
      return {};
    }
    const std::vector<std::uint64_t> empty_samples;
    if (count > empty_samples.max_size()) {
      throw std::length_error("sample count exceeds vector capacity");
    }

    const std::vector<std::complex<double>> state = ExportState();
    double maximum_component = 0.0;
    for (const std::complex<double> amplitude : state) {
      if (!std::isfinite(amplitude.real()) ||
          !std::isfinite(amplitude.imag())) {
        throw std::domain_error(
            "sampling requires finite state-vector probabilities");
      }
      maximum_component =
          std::max({maximum_component, std::abs(amplitude.real()),
                    std::abs(amplitude.imag())});
    }
    if (maximum_component == 0.0) {
      throw std::domain_error("sampling requires positive finite total weight");
    }

    std::vector<double> cumulative(state.size());
    double total_weight = 0.0;
    double compensation = 0.0;
    for (std::size_t index = 0U; index < state.size(); ++index) {
      const double scaled_real = state[index].real() / maximum_component;
      const double scaled_imag = state[index].imag() / maximum_component;
      const double weight =
          scaled_real * scaled_real + scaled_imag * scaled_imag;
      const double corrected = weight - compensation;
      const double next_total = total_weight + corrected;
      compensation = (next_total - total_weight) - corrected;
      total_weight = next_total;
      cumulative[index] = total_weight;
    }
    if (!(total_weight > 0.0) || !std::isfinite(total_weight)) {
      throw std::domain_error("sampling requires positive finite total weight");
    }

    std::mt19937_64 generator(seed);
    std::vector<std::uint64_t> samples(count);
    for (std::uint64_t& sample : samples) {
      const double draw =
          std::generate_canonical<double, 64>(generator) * total_weight;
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

  [[nodiscard]] const BackendStats& stats() const noexcept { return stats_; }
  [[nodiscard]] bool has_finite_state_certificate() const noexcept {
    return initialized_ && !poisoned_ && sparse_mode_ &&
           state_finiteness_ == StateFiniteness::kFinite;
  }

  void ClearFiniteStateCertificateForCalibration() {
    RequireInitialized();
    RequireUsable();
    if (!sparse_mode_) {
      throw std::logic_error(
          "finite-state calibration is unavailable in dense mode");
    }
    state_finiteness_ = StateFiniteness::kUnknown;
  }

  [[nodiscard]] std::vector<std::uint64_t>
  ExportPhysicalLogicalIdsForTesting() const {
    RequireInitialized();
    RequireUsable();
    if (!sparse_mode_) {
      throw std::logic_error(
          "physical sparse logical IDs are unavailable in dense mode");
    }
    std::vector<std::uint64_t> logical(
        CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
    if (!logical.empty()) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          logical.data(), active_logical_.data(),
          logical.size() * sizeof(logical[0]), cudaMemcpyDeviceToHost));
    }
    return logical;
  }

  [[nodiscard]] std::uint64_t DenseDirectoryBytesForTesting() const {
    RequireInitialized();
    RequireUsable();
    return directory_.bytes();
  }

 private:
  template <typename Scalar>
  [[nodiscard]] DeviceBuffer<DeviceComplex<Scalar>>& StateBuffer() {
    if constexpr (std::is_same_v<Scalar, float>) {
      return state32_;
    } else {
      return state64_;
    }
  }

  template <typename Scalar>
  [[nodiscard]] const DeviceBuffer<DeviceComplex<Scalar>>& StateBuffer() const {
    if constexpr (std::is_same_v<Scalar, float>) {
      return state32_;
    } else {
      return state64_;
    }
  }

  [[nodiscard]] std::uint64_t PendingMetadataActionCount() const noexcept {
    if (pending_affine_phase_program_.has_value()) {
      return pending_affine_phase_program_->actions;
    }
    return static_cast<std::uint64_t>(pending_monomial_actions_.size());
  }

  [[nodiscard]] bool HasPendingMetadataProgram() const noexcept {
    return pending_affine_phase_program_.has_value() ||
           !pending_monomial_actions_.empty();
  }

  void ClearPendingMetadataProgram() noexcept {
    pending_monomial_actions_.clear();
    pending_affine_phase_program_.reset();
  }

  void ApplyPendingMetadataProgram(std::uint64_t& logical,
                                   SignedUnitCode& phase) const {
    if (pending_affine_phase_program_.has_value()) {
      ApplyAffinePhaseProgram(pending_affine_phase_program_->program,
                              logical, phase);
      return;
    }
    for (const DeviceBlockMonomialAction& action :
         pending_monomial_actions_) {
      ApplyBlockMonomialAction(action, logical, phase);
    }
  }

  void RequireInitialized() const {
    if (!initialized_) {
      throw std::logic_error("CUDA backend has not been initialized");
    }
  }

  void RequireUsable() const {
    if (poisoned_) {
      throw std::logic_error(
          "CUDA backend is poisoned after a post-publication failure; "
          "call Initialize or ImportState before reuse");
    }
  }

  [[nodiscard]] bool UsesSortedSparseInverse() const noexcept {
    return sparse_mode_ && config_.enable_active_id_orbit_planner;
  }

  [[nodiscard]] std::uint64_t NextSparseGeneration() const {
    if (sparse_generation_ == std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("CUDA sparse generation counter overflow");
    }
    return sparse_generation_ + 1U;
  }

  [[nodiscard]] CudaSortedSparseInverseIndex BuildSparseInverseCandidate(
      const std::uint64_t* logical_ids, std::uint64_t active_blocks,
      bool logical_ids_are_strictly_sorted = false) {
    CudaSortedSparseInverseIndex candidate;
    if (UsesSortedSparseInverse()) {
      const bool use_sorted_publication =
          logical_ids_are_strictly_sorted &&
          config_.enable_sorted_inverse_publication_fast_path;
      if (use_sorted_publication) {
        candidate.BuildFromSortedDevice(logical_ids, active_blocks,
                                        logical_blocks_);
      } else {
        candidate.BuildFromDevice(logical_ids, active_blocks,
                                  logical_blocks_);
      }
      // Empty indexes launch neither validation nor radix-sort work. Keep
      // these counters scoped to actual non-empty construction so their names
      // remain literal in performance evidence.
      if (active_blocks != 0U) {
        std::uint64_t& total_counter =
            use_sorted_publication
                ? stats_.sparse_inverse_sorted_validation_builds
                : stats_.sparse_inverse_radix_sort_builds;
        std::uint64_t& gate_counter =
            use_sorted_publication
                ? current_sparse_inverse_sorted_validation_builds_
                : current_sparse_inverse_radix_sort_builds_;
        if (total_counter == std::numeric_limits<std::uint64_t>::max() ||
            gate_counter == std::numeric_limits<std::uint64_t>::max()) {
          throw std::overflow_error(
              "CUDA sparse-inverse build counter overflow");
        }
        ++total_counter;
        ++gate_counter;
      }
    }
    return candidate;
  }

  void CommitSparseGeneration(
      CudaSortedSparseInverseIndex candidate,
      std::uint64_t generation) {
    sparse_generation_ = generation;
    if (UsesSortedSparseInverse()) {
      sorted_sparse_inverse_ = std::move(candidate);
      sorted_sparse_inverse_generation_ = generation;
    } else {
      sorted_sparse_inverse_generation_.reset();
    }
  }

  void EnsureSortedSparseInverseCurrent(
      std::uint64_t gate_auxiliary_bytes) {
    if (!UsesSortedSparseInverse()) {
      throw std::logic_error(
          "sorted sparse inverse requested outside active-ID planner");
    }
    if (sorted_sparse_inverse_generation_.has_value() &&
        *sorted_sparse_inverse_generation_ == sparse_generation_ &&
        sorted_sparse_inverse_.size() == active_blocks_ &&
        sorted_sparse_inverse_.logical_block_count() ==
            logical_blocks_) {
      return;
    }
    CudaSortedSparseInverseIndex candidate =
        BuildSparseInverseCandidate(active_logical_.data(),
                                    active_blocks_, false);
    TrackPeakWithInverseBuild(gate_auxiliary_bytes, candidate);
    sorted_sparse_inverse_ = std::move(candidate);
    sorted_sparse_inverse_generation_ = sparse_generation_;
  }

  void ReleaseState() {
    gate_timer_.reset();
    state32_ = {};
    state64_ = {};
    directory_ = {};
    active_logical_ = {};
    block_phases_ = {};
    gate_controls_scratch_ = {};
    processed_nonzero_scratch_ = {};
    post_gate_nonzero_scratch_ = {};
    structural_audit_scratch_ = {};
    active_orbit_scratch_ = {};
    compaction_metadata_scratch_ = {};
    compaction_cub_scratch_ = {};
    sorted_sparse_inverse_ = CudaSortedSparseInverseIndex{};
    active_blocks_ = 0U;
    state_finiteness_ = StateFiniteness::kUnknown;
    has_deferred_block_phases_ = false;
    directory_valid_ = false;
    sparse_generation_ = 0U;
    sorted_sparse_inverse_generation_.reset();
    directory_materializations_ = 0U;
    phase_materializations_ = 0U;
    finiteness_scans_ = 0U;
    metadata_epoch_depth_ = 0U;
    deferred_boundary_commits_ = 0U;
    ClearPendingMetadataProgram();
  }

  void ResetStats() {
    stats_.gates_applied = 0U;
    stats_.representation_conversions = 0U;
    stats_.peak_allocated_bytes = 0U;
    stats_.finalization_actions = 0U;
    stats_.finalization_metadata_bytes_read = 0U;
    stats_.finalization_metadata_bytes_written = 0U;
    stats_.total_elapsed_ns = 0.0;
    stats_.finalization_elapsed_ns = 0.0;
    stats_.structural_zero_authority =
        sparse_mode_
            ? StructuralZeroAuthority::kExactCandidatePayloadWitness
            : StructuralZeroAuthority::kNotApplicable;
    stats_.structural_zero_decisions = 0U;
    stats_.structural_false_zero_events = 0U;
    stats_.sparse_inverse_radix_sort_builds = 0U;
    stats_.sparse_inverse_sorted_validation_builds = 0U;
    stats_.external_all_active_direct_commits = 0U;
    stats_.external_diagonal_support_fast_path_commits = 0U;
    stats_.gate_traces.clear();
    directory_materializations_ = 0U;
    phase_materializations_ = 0U;
    finiteness_scans_ = 0U;
    metadata_epoch_depth_ = 0U;
    deferred_boundary_commits_ = 0U;
    current_candidate_blocks_ = 0U;
    input_active_blocks_for_gate_ = 0U;
    current_structural_zero_decisions_ = 0U;
    current_structural_false_zero_events_ = 0U;
    current_sparse_inverse_radix_sort_builds_ = 0U;
    current_sparse_inverse_sorted_validation_builds_ = 0U;
    current_external_all_active_direct_commits_ = 0U;
    current_external_diagonal_support_fast_path_commits_ = 0U;
    inject_structural_zero_misclassification_ = false;
    zero_estimator_.Reset();
    ClearPendingMetadataProgram();
  }

  void InitializeGateScratch() {
    // Gate validation bounds the number of controls by num_qubits_.  These
    // buffers are deliberately allocated before a backend becomes initialized:
    // an ApplyGate() never pays cudaMalloc/cudaFree for its common control and
    // telemetry counters, and allocation faults remain pre-operation faults.
    if (!config_.enable_gate_scratch_reuse) {
      return;
    }
    gate_controls_scratch_.Allocate(num_qubits_);
    processed_nonzero_scratch_.Allocate(sparse_mode_ ? 1U : 0U);
    post_gate_nonzero_scratch_.Allocate(
        config_.trace_nonzero_amplitudes ? 1U : 0U);
    structural_audit_scratch_.Allocate(
        sparse_mode_ ? kStructuralAuditCounterCount : 0U);
    EnsureGateScratchForActiveBlocks(active_blocks_);
  }

  void EnsureGateScratchForActiveBlocks(std::uint64_t active_blocks) {
    if (!config_.enable_gate_scratch_reuse || !sparse_mode_) {
      return;
    }
    structural_audit_scratch_.Ensure(kStructuralAuditCounterCount);
    active_orbit_scratch_.Ensure(
        CheckedMultiply(active_blocks, sizeof(DeviceOrbit4)));
  }

  void InitializeGateTimer() {
    // Gate elapsed time remains a CUDA event interval, but the events are
    // backend resources rather than per-gate allocations.  ApplyGate is
    // synchronous at StopNanoseconds(), so one pair is safe to reuse.
    gate_timer_.reset();
    gate_timer_.emplace();
  }

  template <typename Scalar>
  void InitializeTyped() {
    auto& state = StateBuffer<Scalar>();
    if (!sparse_mode_) {
      state.Allocate(state_size_);
      SPARSEQ_CUDA_CHECK(cudaMemset(state.data(), 0,
                                    state.size() * sizeof(DeviceComplex<Scalar>)));
      const DeviceComplex<Scalar> one{Scalar{1}, Scalar{0}};
      SPARSEQ_CUDA_CHECK(cudaMemcpy(state.data(), &one, sizeof(one),
                                    cudaMemcpyHostToDevice));
      active_blocks_ = logical_blocks_;
      return;
    }

    if (!UsesSortedSparseInverse()) {
      directory_.Allocate(logical_blocks_);
      SPARSEQ_CUDA_CHECK(cudaMemset(
          directory_.data(), 0xff,
          directory_.size() * sizeof(std::int64_t)));
    }
    active_logical_.Allocate(1U);
    block_phases_.Allocate(1U);
    state.Allocate(block_size_);
    SPARSEQ_CUDA_CHECK(cudaMemset(state.data(), 0,
                                  state.size() * sizeof(DeviceComplex<Scalar>)));
    const DeviceComplex<Scalar> one{Scalar{1}, Scalar{0}};
    const std::uint64_t logical_zero = 0U;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(state.data(), &one, sizeof(one),
                                  cudaMemcpyHostToDevice));
    SPARSEQ_CUDA_CHECK(cudaMemcpy(active_logical_.data(), &logical_zero,
                                  sizeof(logical_zero), cudaMemcpyHostToDevice));
    SPARSEQ_CUDA_CHECK(cudaMemset(block_phases_.data(), 0,
                                  sizeof(SignedUnitCode)));
    if (!UsesSortedSparseInverse()) {
      const std::int64_t slot_zero = 0;
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          directory_.data(), &slot_zero, sizeof(slot_zero),
          cudaMemcpyHostToDevice));
    }
    active_blocks_ = 1U;
    const std::uint64_t next_generation = NextSparseGeneration();
    CudaSortedSparseInverseIndex next_inverse =
        BuildSparseInverseCandidate(active_logical_.data(), active_blocks_,
                                    true);
    CommitSparseGeneration(std::move(next_inverse), next_generation);
  }

  template <typename Scalar>
  void ImportTyped(std::span<const std::complex<double>> input) {
    auto& state = StateBuffer<Scalar>();
    bool all_finite = true;
    if (!sparse_mode_) {
      std::vector<DeviceComplex<Scalar>> converted;
      converted.reserve(input.size());
      for (const std::complex<double> value : input) {
        const DeviceComplex<Scalar> narrowed = ConvertComplex<Scalar>(value);
        all_finite =
            all_finite && std::isfinite(narrowed.real) &&
            std::isfinite(narrowed.imag);
        converted.push_back(narrowed);
      }
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          state.data(), converted.data(), converted.size() * sizeof(converted[0]),
          cudaMemcpyHostToDevice));
      active_blocks_ = logical_blocks_;
      state_finiteness_ = all_finite ? StateFiniteness::kFinite
                                     : StateFiniteness::kNonfinite;
      return;
    }

    const bool build_dense_directory = !UsesSortedSparseInverse();
    std::vector<std::int64_t> directory;
    if (build_dense_directory) {
      directory.assign(
          CheckedElementCount(logical_blocks_, sizeof(std::int64_t)), -1);
    }
    std::vector<std::uint64_t> active_logical;
    std::vector<DeviceComplex<Scalar>> packed;
    for (std::uint64_t logical = 0U; logical < logical_blocks_; ++logical) {
      const std::uint64_t base = logical * block_size_;
      bool active = false;
      for (std::uint64_t local = 0U; local < block_size_; ++local) {
        const DeviceComplex<Scalar> value = ConvertComplex<Scalar>(
            input[static_cast<std::size_t>(base + local)]);
        all_finite =
            all_finite && std::isfinite(value.real) &&
            std::isfinite(value.imag);
        if (value.real != Scalar{0} || value.imag != Scalar{0}) {
          active = true;
        }
      }
      if (!active) {
        continue;
      }
      if (build_dense_directory) {
        directory[static_cast<std::size_t>(logical)] =
            static_cast<std::int64_t>(active_logical.size());
      }
      active_logical.push_back(logical);
      for (std::uint64_t local = 0U; local < block_size_; ++local) {
        packed.push_back(ConvertComplex<Scalar>(
            input[static_cast<std::size_t>(base + local)]));
      }
    }

    DeviceBuffer<std::int64_t> next_directory(
        build_dense_directory ? logical_blocks_ : 0U);
    DeviceBuffer<std::uint64_t> next_active_logical(active_logical.size());
    DeviceBuffer<SignedUnitCode> next_block_phases(active_logical.size());
    DeviceBuffer<DeviceComplex<Scalar>> next_state(packed.size());
    if (build_dense_directory) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          next_directory.data(), directory.data(),
          directory.size() * sizeof(directory[0]),
          cudaMemcpyHostToDevice));
    }
    if (!active_logical.empty()) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          next_active_logical.data(), active_logical.data(),
          active_logical.size() * sizeof(active_logical[0]),
          cudaMemcpyHostToDevice));
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          next_state.data(), packed.data(), packed.size() * sizeof(packed[0]),
          cudaMemcpyHostToDevice));
      SPARSEQ_CUDA_CHECK(cudaMemset(
          next_block_phases.data(), 0,
          next_block_phases.size() * sizeof(SignedUnitCode)));
    }
    DeviceBuffer<std::byte> next_active_orbit_scratch;
    if (config_.enable_gate_scratch_reuse && sparse_mode_) {
      const std::uint64_t required_orbit_bytes =
          CheckedMultiply(
              static_cast<std::uint64_t>(active_logical.size()),
              sizeof(DeviceOrbit4));
      if (required_orbit_bytes >
          static_cast<std::uint64_t>(active_orbit_scratch_.size())) {
        next_active_orbit_scratch.Allocate(required_orbit_bytes);
      }
    }
    const std::uint64_t next_generation = NextSparseGeneration();
    CudaSortedSparseInverseIndex next_inverse =
        BuildSparseInverseCandidate(
            next_active_logical.data(),
            static_cast<std::uint64_t>(active_logical.size()), true);
    if (next_active_orbit_scratch.size() != 0U) {
      active_orbit_scratch_ = std::move(next_active_orbit_scratch);
    }
    directory_ = std::move(next_directory);
    active_logical_ = std::move(next_active_logical);
    block_phases_ = std::move(next_block_phases);
    state = std::move(next_state);
    active_blocks_ = static_cast<std::uint64_t>(active_logical.size());
    CommitSparseGeneration(std::move(next_inverse), next_generation);
    has_deferred_block_phases_ = false;
    directory_valid_ = build_dense_directory;
    metadata_epoch_depth_ = 0U;
    state_finiteness_ = all_finite ? StateFiniteness::kFinite
                                   : StateFiniteness::kNonfinite;
  }

  template <typename Scalar>
  void ApplyGateTyped(const Gate& gate,
                      const GateSemanticTraits& gate_semantics) {
    if (stats_.gates_applied == std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("CUDA backend gate counter overflow");
    }
    if (stats_.structural_zero_decisions >
            std::numeric_limits<std::uint64_t>::max() - logical_blocks_ ||
        stats_.structural_false_zero_events >
            std::numeric_limits<std::uint64_t>::max() - logical_blocks_) {
      throw std::overflow_error(
          "CUDA structural-zero counter overflow");
    }
    PrepareGateTraceAppend(stats_);
    std::string gate_name = gate.name;
    std::optional<DeviceSignedMonomial> signed_monomial;
    if (sparse_mode_ && config_.enable_certified_support_fast_path &&
        gate_semantics.signed_unit_monomial) {
      signed_monomial =
          LowerSignedMonomialChecked(gate, gate_semantics);
    }
    const bool signed_permutation = signed_monomial.has_value();
    const std::optional<ExternalControlMasks> external_control_masks =
        signed_permutation ? ClassifyExternalControls(gate, block_bits_)
                           : std::nullopt;
    const bool targets_are_external =
        std::all_of(gate.targets.begin(), gate.targets.end(),
                    [this](std::uint32_t target) {
                      return target >= block_bits_;
                    });
    const bool targets_are_internal =
        std::all_of(gate.targets.begin(), gate.targets.end(),
                    [this](std::uint32_t target) {
                      return target < block_bits_;
                    });
    const bool external_diagonal_support_candidate =
        sparse_mode_ &&
        config_.enable_external_diagonal_support_fast_path &&
        !targets_are_internal && gate_semantics.exactly_diagonal;
    const bool controls_are_internal =
        std::all_of(gate.controls.begin(), gate.controls.end(),
                    [this](const Control& control) {
                      return control.qubit < block_bits_;
                    });
    const bool trace_orbit_activity =
        sparse_mode_ && config_.trace_orbit_activity;
    if (sparse_mode_ && config_.enable_deferred_monomial_epoch &&
        !config_.trace_orbit_activity &&
        !config_.trace_nonzero_amplitudes &&
        state_finiteness_ == StateFiniteness::kFinite &&
        signed_monomial.has_value() && external_control_masks.has_value() &&
        targets_are_external) {
      const DeviceBlockMonomialAction action{
          gate.targets[0] - block_bits_,
          gate.targets.size() == 2U ? gate.targets[1] - block_bits_ : 0U,
          static_cast<std::uint32_t>(gate.targets.size()), *signed_monomial,
          *external_control_masks};
      const auto start = std::chrono::steady_clock::now();
      MetadataProgramTraffic boundary_traffic;
      DeviceAffinePhaseProgram classified =
          MakeIdentityAffinePhaseProgram(num_qubits_ - block_bits_);
      const bool affine_eligible =
          config_.enable_affine_phase_compiler &&
          TryComposeAffinePhaseProgram(action, classified);
      if (affine_eligible) {
        if (!pending_monomial_actions_.empty()) {
          boundary_traffic = FlushDeferredMetadataEpoch(0U);
        } else if (pending_affine_phase_program_.has_value() &&
                   pending_affine_phase_program_->actions ==
                       config_.max_deferred_monomial_actions) {
          boundary_traffic = FlushDeferredMetadataEpoch(0U);
        }
        if (!pending_affine_phase_program_.has_value()) {
          pending_affine_phase_program_ =
              PendingAffinePhaseProgram{classified, 1U};
        } else {
          DeviceAffinePhaseProgram composed =
              pending_affine_phase_program_->program;
          if (!TryComposeAffinePhaseProgram(action, composed)) {
            throw std::logic_error(
                "affine phase compiler lost closure for an eligible action");
          }
          pending_affine_phase_program_->program = composed;
          ++pending_affine_phase_program_->actions;
        }
      } else {
        if (pending_affine_phase_program_.has_value()) {
          boundary_traffic = FlushDeferredMetadataEpoch(0U);
        } else if (pending_monomial_actions_.size() ==
                   config_.max_deferred_monomial_actions) {
          boundary_traffic = FlushDeferredMetadataEpoch(0U);
        }
        pending_monomial_actions_.push_back(action);
      }
      // The deferred program is itself the published representation of this
      // gate. Any subsequent failure must make retry/observation impossible.
      gate_semantics_published_ = true;
      MaybeFailPostPublicationForTesting();
      const auto stop = std::chrono::steady_clock::now();
      const double elapsed_ns =
          std::chrono::duration<double, std::nano>(stop - start).count();
      metadata_epoch_depth_ = PendingMetadataActionCount();
      GateTrace trace;
      trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
      trace.gate_name = std::move(gate_name);
      trace.candidate_orbits = state_size_ >> gate.targets.size();
      trace.candidate_blocks = 0U;
      trace.eligible_orbits =
          state_size_ >> (gate.targets.size() + gate.controls.size());
      trace.input_active_blocks = active_blocks_;
      trace.active_blocks = active_blocks_;
      trace.allocated_bytes = CurrentAllocatedBytes();
      trace.elapsed_ns = elapsed_ns;
      trace.support_proof = SupportProofKind::kExternalBlockMonomial;
      trace.structural_zero_authority =
          StructuralZeroAuthority::kExactCandidatePayloadWitness;
      trace.data_motion =
          affine_eligible ? DataMotionKind::kMetadataAffineCompose
                          : DataMotionKind::kMetadataProgramAppend;
      trace.orbit_activity_traced = false;
      trace.payload_stationary = true;
      trace.payload_traffic_exact = true;
      trace.metadata_program_flushed = boundary_traffic.actions != 0U;
      trace.metadata_bytes_read = boundary_traffic.bytes_read;
      trace.metadata_bytes_written = CheckedAdd(
          boundary_traffic.bytes_written,
          affine_eligible ? sizeof(DeviceAffinePhaseProgram)
                          : sizeof(DeviceBlockMonomialAction));
      trace.metadata_epoch_depth = metadata_epoch_depth_;
      trace.metadata_program_actions_pending = metadata_epoch_depth_;
      trace.metadata_program_actions_flushed = boundary_traffic.actions;
      stats_.gate_traces.push_back(std::move(trace));
      ++stats_.gates_applied;
      stats_.total_elapsed_ns += elapsed_ns;
      return;
    }
    const std::vector<DeviceControl> host_controls = ConvertControls(gate);
    DeviceBuffer<DeviceControl> local_controls(
        config_.enable_gate_scratch_reuse ? 0U : host_controls.size());
    DeviceBuffer<DeviceControl>& controls =
        config_.enable_gate_scratch_reuse ? gate_controls_scratch_
                                          : local_controls;
    if (controls.size() < host_controls.size()) {
      throw std::logic_error(
          "CUDA gate control scratch is smaller than validated control count");
    }
    if (!host_controls.empty()) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          controls.data(), host_controls.data(),
          host_controls.size() * sizeof(host_controls[0]),
          cudaMemcpyHostToDevice));
    }
    DeviceBuffer<unsigned long long> local_processed_nonzero_orbits(
        !config_.enable_gate_scratch_reuse && sparse_mode_ ? 1U : 0U);
    DeviceBuffer<unsigned long long>& processed_nonzero_orbits =
        config_.enable_gate_scratch_reuse ? processed_nonzero_scratch_
                                          : local_processed_nonzero_orbits;
    if (trace_orbit_activity) {
      SPARSEQ_CUDA_CHECK(cudaMemset(processed_nonzero_orbits.data(), 0,
                                    sizeof(unsigned long long)));
    }
    DeviceBuffer<unsigned long long> local_post_gate_nonzero(
        !config_.enable_gate_scratch_reuse &&
                config_.trace_nonzero_amplitudes
            ? 1U
            : 0U);
    DeviceBuffer<unsigned long long>& post_gate_nonzero =
        config_.enable_gate_scratch_reuse ? post_gate_nonzero_scratch_
                                          : local_post_gate_nonzero;
    if (config_.trace_nonzero_amplitudes) {
      SPARSEQ_CUDA_CHECK(cudaMemset(post_gate_nonzero.data(), 0,
                                    sizeof(unsigned long long)));
    }
    // These common buffers are persistent backend allocation, included in
    // CurrentAllocatedBytes(), not temporary per-gate scratch.
    const std::uint64_t gate_auxiliary_bytes =
        config_.enable_gate_scratch_reuse
            ? 0U
            : CheckedAdd(
                  CheckedAdd(local_controls.bytes(),
                             local_processed_nonzero_orbits.bytes()),
                  local_post_gate_nonzero.bytes());
    TrackPeakWithTemporary(gate_auxiliary_bytes);
    if (!gate_timer_.has_value()) {
      throw std::logic_error("CUDA gate timer is unavailable after initialize");
    }
    CudaTimer& timer = *gate_timer_;
    timer.Start();
    const std::uint64_t pending_actions_before =
        PendingMetadataActionCount();
    const bool deferred_coordinate_frame_preserved =
        sparse_mode_ && pending_actions_before != 0U &&
        targets_are_internal && controls_are_internal &&
        (signed_permutation || config_.enable_block_phase_frame);
    MetadataProgramTraffic boundary_traffic;
    if (pending_actions_before != 0U &&
        !deferred_coordinate_frame_preserved) {
      boundary_traffic =
          FlushDeferredMetadataEpoch(gate_auxiliary_bytes);
    }
    SupportProofKind support_proof =
        sparse_mode_ ? SupportProofKind::kPostGateExactReduction
                     : SupportProofKind::kNone;
    const std::uint64_t directory_materializations_before =
        directory_materializations_;
    const std::uint64_t phase_materializations_before =
        phase_materializations_;
    const std::uint64_t finiteness_scans_before = finiteness_scans_;
    bool metadata_only_path = false;
    bool external_diagonal_support_path = false;
    bool gate_orbit_activity_traced = trace_orbit_activity;
    bool block_phase_frame_preserved = false;
    if (gate.targets.size() == 1U) {
      const DeviceMatrix2<Scalar> matrix = ConvertMatrix<Scalar>(gate);
      const std::uint32_t target = gate.targets.front();
      if (!sparse_mode_) {
        const std::uint64_t pair_count = state_size_ >> 1U;
        DenseOneTargetKernel<<<GridFor(pair_count), kThreadsPerBlock>>>(
            StateBuffer<Scalar>().data(), pair_count, target, matrix,
            controls.data(), static_cast<std::uint32_t>(host_controls.size()));
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
      } else if (target < block_bits_) {
        if (!signed_permutation && !config_.enable_block_phase_frame) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        block_phase_frame_preserved =
            !signed_permutation && config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        const std::uint64_t pairs_per_block = block_size_ >> 1U;
        const std::uint64_t active_pairs = active_blocks_ * pairs_per_block;
        if (active_pairs != 0U) {
          ApplyInternalTargetTransactional<Scalar>(
              target, matrix, controls.data(),
              static_cast<std::uint32_t>(host_controls.size()),
              processed_nonzero_orbits.data(), gate_auxiliary_bytes,
              signed_permutation);
          support_proof =
              signed_permutation
                  ? SupportProofKind::kSignedPermutation
                  : SupportProofKind::kPostGateExactReduction;
        }
      } else if (signed_monomial.has_value() &&
                 external_control_masks.has_value() &&
                 EnsureSparseStateFinite<Scalar>(
                     processed_nonzero_orbits.data())) {
        ApplyExternalBlockMonomial<Scalar>(
            target, 0U, 1U, *signed_monomial, *external_control_masks,
            processed_nonzero_orbits.data(), gate_auxiliary_bytes);
        support_proof = SupportProofKind::kExternalBlockMonomial;
        metadata_only_path = true;
      } else if (external_diagonal_support_candidate &&
                 EnsureSparseStateFinite<Scalar>(
                     processed_nonzero_orbits.data())) {
        block_phase_frame_preserved =
            config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        if (!block_phase_frame_preserved) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        ApplyOneTargetDiagonalTransactional<Scalar>(
            target, matrix, controls.data(),
            static_cast<std::uint32_t>(host_controls.size()),
            gate_auxiliary_bytes);
        support_proof =
            SupportProofKind::kDiagonalSupportNonexpanding;
        external_diagonal_support_path = true;
        gate_orbit_activity_traced = false;
      } else {
        block_phase_frame_preserved =
            config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        if (!block_phase_frame_preserved) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        if (config_.enable_active_id_orbit_planner) {
          EnsureSortedSparseInverseCurrent(gate_auxiliary_bytes);
        } else {
          EnsureDirectoryCurrent(gate_auxiliary_bytes);
        }
        ApplyExternalTarget<Scalar>(
            target, matrix, controls.data(),
            static_cast<std::uint32_t>(host_controls.size()),
            processed_nonzero_orbits.data(), gate_auxiliary_bytes,
            block_phase_frame_preserved);
      }
    } else {
      const DeviceMatrix4<Scalar> matrix = ConvertMatrix4<Scalar>(gate);
      const std::uint32_t target0 = gate.targets[0];
      const std::uint32_t target1 = gate.targets[1];
      if (!sparse_mode_) {
        const std::uint64_t orbit_count = state_size_ >> 2U;
        DenseTwoTargetKernel<<<GridFor(orbit_count), kThreadsPerBlock>>>(
            StateBuffer<Scalar>().data(), orbit_count, target0, target1, matrix,
            controls.data(), static_cast<std::uint32_t>(host_controls.size()));
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
      } else if (target0 < block_bits_ && target1 < block_bits_) {
        if (!signed_permutation && !config_.enable_block_phase_frame) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        block_phase_frame_preserved =
            !signed_permutation && config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        const std::uint64_t active_orbits =
            active_blocks_ * (block_size_ >> 2U);
        if (active_orbits != 0U) {
          ApplyInternalTwoTargetTransactional<Scalar>(
              target0, target1, matrix, controls.data(),
              static_cast<std::uint32_t>(host_controls.size()),
              processed_nonzero_orbits.data(), gate_auxiliary_bytes,
              signed_permutation);
          support_proof =
              signed_permutation
                  ? SupportProofKind::kSignedPermutation
                  : SupportProofKind::kPostGateExactReduction;
        }
      } else if (target0 >= block_bits_ && target1 >= block_bits_ &&
                 signed_monomial.has_value() &&
                 external_control_masks.has_value() &&
                 EnsureSparseStateFinite<Scalar>(
                     processed_nonzero_orbits.data())) {
        ApplyExternalBlockMonomial<Scalar>(
            target0, target1, 2U, *signed_monomial,
            *external_control_masks, processed_nonzero_orbits.data(),
            gate_auxiliary_bytes);
        support_proof = SupportProofKind::kExternalBlockMonomial;
        metadata_only_path = true;
      } else if (external_diagonal_support_candidate &&
                 EnsureSparseStateFinite<Scalar>(
                     processed_nonzero_orbits.data())) {
        block_phase_frame_preserved =
            config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        if (!block_phase_frame_preserved) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        ApplyTwoTargetDiagonalTransactional<Scalar>(
            target0, target1, matrix, controls.data(),
            static_cast<std::uint32_t>(host_controls.size()),
            gate_auxiliary_bytes);
        support_proof =
            SupportProofKind::kDiagonalSupportNonexpanding;
        external_diagonal_support_path = true;
        gate_orbit_activity_traced = false;
      } else {
        block_phase_frame_preserved =
            config_.enable_block_phase_frame &&
            has_deferred_block_phases_;
        if (!block_phase_frame_preserved) {
          MaterializeDeferredBlockPhases<Scalar>(gate_auxiliary_bytes);
        }
        if (config_.enable_active_id_orbit_planner) {
          EnsureSortedSparseInverseCurrent(gate_auxiliary_bytes);
        } else {
          EnsureDirectoryCurrent(gate_auxiliary_bytes);
        }
        ApplyTwoTargetSparse<Scalar>(
            target0, target1, matrix, controls.data(),
            static_cast<std::uint32_t>(host_controls.size()),
            processed_nonzero_orbits.data(), gate_auxiliary_bytes,
            block_phase_frame_preserved);
      }
    }

    gate_semantics_published_ = true;
    MaybeFailPostPublicationForTesting();
    const double elapsed_ns = timer.StopNanoseconds();
    unsigned long long processed_nonzero = 0ULL;
    if (gate_orbit_activity_traced) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          &processed_nonzero, processed_nonzero_orbits.data(),
          sizeof(processed_nonzero), cudaMemcpyDeviceToHost));
    }
    const std::uint64_t nonzero_amplitudes =
        CountNonzero<Scalar>(post_gate_nonzero);
    const std::uint64_t allocated_bytes = CurrentAllocatedBytes();
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, allocated_bytes);
    GateTrace trace;
    trace.gate_index = static_cast<std::size_t>(stats_.gates_applied);
    trace.gate_name = std::move(gate_name);
    const std::size_t fixed_bits =
        gate.targets.size() + gate.controls.size();
    trace.candidate_orbits = state_size_ >> gate.targets.size();
    trace.candidate_blocks = current_candidate_blocks_;
    trace.eligible_orbits = state_size_ >> fixed_bits;
    trace.input_active_blocks = input_active_blocks_for_gate_;
    trace.orbit_activity_traced = gate_orbit_activity_traced;
    if (sparse_mode_) {
      if (trace.orbit_activity_traced &&
          processed_nonzero > trace.eligible_orbits) {
        throw std::logic_error(
            "CUDA sparse processed orbit count exceeds eligible candidates");
      }
      if (trace.orbit_activity_traced) {
        trace.skipped_zero_orbits =
            trace.eligible_orbits - processed_nonzero;
      }
    }
    trace.active_blocks = sparse_mode_ ? active_blocks_ : logical_blocks_;
    trace.nonzero_amplitudes = nonzero_amplitudes;
    trace.allocated_bytes = allocated_bytes;
    trace.elapsed_ns = elapsed_ns;
    trace.support_proof = support_proof;
    trace.structural_zero_authority =
        sparse_mode_
            ? StructuralZeroAuthority::kExactCandidatePayloadWitness
            : StructuralZeroAuthority::kNotApplicable;
    trace.structural_zero_decisions =
        current_structural_zero_decisions_;
    trace.structural_false_zero_events =
        current_structural_false_zero_events_;
    trace.sparse_inverse_radix_sort_builds =
        current_sparse_inverse_radix_sort_builds_;
    trace.sparse_inverse_sorted_validation_builds =
        current_sparse_inverse_sorted_validation_builds_;
    trace.external_all_active_direct_commits =
        current_external_all_active_direct_commits_;
    trace.external_diagonal_support_fast_path_commits =
        current_external_diagonal_support_fast_path_commits_;
    if (metadata_only_path) {
      trace.data_motion = DataMotionKind::kMetadataOnly;
    } else if (external_diagonal_support_path) {
      trace.data_motion =
          DataMotionKind::kSparsePayloadSupportNonexpanding;
    } else if (deferred_coordinate_frame_preserved) {
      trace.data_motion = DataMotionKind::kSparsePayloadDeferredFrame;
    } else if (block_phase_frame_preserved) {
      trace.data_motion = DataMotionKind::kSparsePayloadPhaseFrame;
    } else {
      trace.data_motion =
          sparse_mode_ ? DataMotionKind::kSparsePayloadKernel
                       : DataMotionKind::kDensePayloadKernel;
    }
    trace.payload_stationary = metadata_only_path;
    trace.directory_materialized =
        directory_materializations_ != directory_materializations_before;
    trace.phase_frame_materialized =
        phase_materializations_ != phase_materializations_before;
    trace.finiteness_certificate_scanned =
        finiteness_scans_ != finiteness_scans_before;
    trace.metadata_program_flushed = boundary_traffic.actions != 0U;
    trace.metadata_program_actions_flushed = boundary_traffic.actions;
    if (metadata_only_path) {
      if (metadata_epoch_depth_ !=
          std::numeric_limits<std::uint64_t>::max()) {
        ++metadata_epoch_depth_;
      }
      const std::uint64_t state_bytes =
          CheckedMultiply(
              CheckedMultiply(active_blocks_, block_size_),
              sizeof(DeviceComplex<Scalar>));
      trace.payload_bytes_written = 0U;
      trace.payload_bytes_read =
          trace.finiteness_certificate_scanned ? state_bytes : 0U;
      trace.payload_traffic_exact = !config_.trace_orbit_activity;
      const std::uint64_t per_block_metadata =
          sizeof(std::uint64_t) + sizeof(SignedUnitCode);
      trace.metadata_bytes_read =
          CheckedMultiply(active_blocks_, per_block_metadata);
      trace.metadata_bytes_written =
          CheckedMultiply(active_blocks_, per_block_metadata);
      if (config_.trace_orbit_activity && !UsesSortedSparseInverse()) {
        trace.metadata_bytes_written = CheckedAdd(
            trace.metadata_bytes_written,
            CheckedMultiply(active_blocks_, sizeof(std::int64_t)));
      }
    } else if (!deferred_coordinate_frame_preserved) {
      metadata_epoch_depth_ = 0U;
    } else {
      metadata_epoch_depth_ = PendingMetadataActionCount();
    }
    trace.metadata_bytes_read =
        CheckedAdd(trace.metadata_bytes_read, boundary_traffic.bytes_read);
    trace.metadata_bytes_written =
        CheckedAdd(trace.metadata_bytes_written,
                   boundary_traffic.bytes_written);
    trace.metadata_epoch_depth = metadata_epoch_depth_;
    trace.metadata_program_actions_pending =
        PendingMetadataActionCount();
    stats_.gate_traces.push_back(std::move(trace));
    stats_.structural_zero_decisions +=
        current_structural_zero_decisions_;
    stats_.structural_false_zero_events +=
        current_structural_false_zero_events_;
    ++stats_.gates_applied;
    stats_.total_elapsed_ns += elapsed_ns;
    if (state_finiteness_ == StateFiniteness::kFinite &&
        !signed_permutation) {
      state_finiteness_ = StateFiniteness::kUnknown;
    }
  }

  template <typename Scalar>
  [[nodiscard]] bool EnsureSparseStateFinite(
      unsigned long long* scratch) {
    if (state_finiteness_ == StateFiniteness::kFinite) {
      return true;
    }
    if (state_finiteness_ == StateFiniteness::kNonfinite) {
      return false;
    }
    const std::uint64_t count =
        CheckedMultiply(active_blocks_, block_size_);
    if (count == 0U) {
      state_finiteness_ = StateFiniteness::kFinite;
      return true;
    }
    // This certificate must not depend on the caller's trace policy.  In
    // particular, trace-off internal gates intentionally leave the shared
    // orbit counter untouched.
    SPARSEQ_CUDA_CHECK(cudaMemset(scratch, 0, sizeof(unsigned long long)));
    DetectNonfiniteKernel<<<GridFor(count), kThreadsPerBlock>>>(
        StateBuffer<Scalar>().data(), count, scratch);
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    unsigned long long contains_nonfinite = 0ULL;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&contains_nonfinite, scratch,
                                  sizeof(contains_nonfinite),
                                  cudaMemcpyDeviceToHost));
    SPARSEQ_CUDA_CHECK(
        cudaMemset(scratch, 0, sizeof(unsigned long long)));
    if (finiteness_scans_ != std::numeric_limits<std::uint64_t>::max()) {
      ++finiteness_scans_;
    }
    state_finiteness_ = contains_nonfinite == 0ULL
                            ? StateFiniteness::kFinite
                            : StateFiniteness::kNonfinite;
    return state_finiteness_ == StateFiniteness::kFinite;
  }

  [[nodiscard]] MetadataProgramTraffic
  MetadataProgramTrafficForPendingActions() const {
    MetadataProgramTraffic traffic;
    traffic.actions = PendingMetadataActionCount();
    if (traffic.actions == 0U) {
      return traffic;
    }
    const std::uint64_t per_block_metadata =
        sizeof(std::uint64_t) + sizeof(SignedUnitCode);
    const std::uint64_t program_bytes =
        pending_affine_phase_program_.has_value()
            ? sizeof(DeviceAffinePhaseProgram)
            : CheckedMultiply(traffic.actions,
                              sizeof(DeviceBlockMonomialAction));
    traffic.bytes_read = CheckedAdd(
        CheckedMultiply(active_blocks_, per_block_metadata),
        CheckedMultiply(active_blocks_, program_bytes));
    traffic.bytes_written = CheckedAdd(
        CheckedMultiply(active_blocks_, per_block_metadata), program_bytes);
    return traffic;
  }

  [[nodiscard]] MetadataProgramTraffic FlushDeferredMetadataEpoch(
      std::uint64_t gate_auxiliary_bytes) {
    if (!HasPendingMetadataProgram()) {
      return {};
    }
    const MetadataProgramTraffic traffic =
        MetadataProgramTrafficForPendingActions();
    DeviceBuffer<std::uint64_t> next_active_logical(active_blocks_);
    DeviceBuffer<SignedUnitCode> next_block_phases(active_blocks_);
    bool adds_phase = false;
    if (pending_affine_phase_program_.has_value()) {
      DeviceBuffer<DeviceAffinePhaseProgram> device_program(1U);
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          device_program.data(), &pending_affine_phase_program_->program,
          sizeof(DeviceAffinePhaseProgram), cudaMemcpyHostToDevice));
      TrackPeakWithTemporary(CheckedAdd(
          gate_auxiliary_bytes,
          CheckedAdd(device_program.bytes(),
                     CheckedAdd(next_active_logical.bytes(),
                                next_block_phases.bytes()))));
      if (active_blocks_ != 0U) {
        ExecuteAffinePhaseProgramKernel<<<GridFor(active_blocks_),
                                           kThreadsPerBlock>>>(
            active_logical_.data(), block_phases_.data(), active_blocks_,
            device_program.data(), next_active_logical.data(),
            next_block_phases.data());
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
      }
      adds_phase =
          AffineProgramHasPhase(pending_affine_phase_program_->program);
    } else {
      DeviceBuffer<DeviceBlockMonomialAction> device_actions(
          pending_monomial_actions_.size());
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          device_actions.data(), pending_monomial_actions_.data(),
          device_actions.size() * sizeof(DeviceBlockMonomialAction),
          cudaMemcpyHostToDevice));
      TrackPeakWithTemporary(CheckedAdd(
          gate_auxiliary_bytes,
          CheckedAdd(device_actions.bytes(),
                     CheckedAdd(next_active_logical.bytes(),
                                next_block_phases.bytes()))));
      if (active_blocks_ != 0U) {
        ExecuteBlockMonomialProgramKernel<<<GridFor(active_blocks_),
                                             kThreadsPerBlock>>>(
            active_logical_.data(), block_phases_.data(), active_blocks_,
            device_actions.data(),
            static_cast<std::uint64_t>(device_actions.size()),
            next_active_logical.data(), next_block_phases.data());
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
      }
      for (const DeviceBlockMonomialAction& action :
           pending_monomial_actions_) {
        for (std::uint32_t column = 0U;
             column < action.monomial.dimension; ++column) {
          adds_phase =
              adds_phase ||
              action.monomial.phase[column] != SignedUnitCode::kOne;
        }
      }
    }
    const std::uint64_t next_generation = NextSparseGeneration();
    CudaSortedSparseInverseIndex next_inverse =
        BuildSparseInverseCandidate(next_active_logical.data(),
                                    active_blocks_, false);
    TrackPeakWithInverseBuild(
        CheckedAdd(gate_auxiliary_bytes,
                   CheckedAdd(next_active_logical.bytes(),
                              next_block_phases.bytes())),
        next_inverse);
    active_logical_ = std::move(next_active_logical);
    block_phases_ = std::move(next_block_phases);
    CommitSparseGeneration(std::move(next_inverse), next_generation);
    has_deferred_block_phases_ = has_deferred_block_phases_ || adds_phase;
    if (UsesSortedSparseInverse()) {
      directory_ = {};
    }
    directory_valid_ = false;
    ClearPendingMetadataProgram();
    metadata_epoch_depth_ = 0U;
    if (deferred_boundary_commits_ !=
        std::numeric_limits<std::uint64_t>::max()) {
      ++deferred_boundary_commits_;
    }
    return traffic;
  }

  template <typename Scalar>
  void MaterializeDeferredBlockPhases(
      std::uint64_t gate_auxiliary_bytes) {
    if (!has_deferred_block_phases_ || active_blocks_ == 0U) {
      return;
    }
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> materialized(amplitude_count);
    DeviceBuffer<SignedUnitCode> identity_phases(active_blocks_);
    SPARSEQ_CUDA_CHECK(cudaMemset(
        identity_phases.data(), 0,
        identity_phases.size() * sizeof(SignedUnitCode)));
    TrackPeakWithTemporary(CheckedAdd(
        gate_auxiliary_bytes,
        CheckedAdd(materialized.bytes(), identity_phases.bytes())));
    MaterializeBlockPhasesKernel<<<BlockGridFor(active_blocks_),
                                   kThreadsPerBlock>>>(
        StateBuffer<Scalar>().data(), block_phases_.data(), active_blocks_,
        block_size_, materialized.data());
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
    StateBuffer<Scalar>() = std::move(materialized);
    block_phases_ = std::move(identity_phases);
    has_deferred_block_phases_ = false;
    if (phase_materializations_ !=
        std::numeric_limits<std::uint64_t>::max()) {
      ++phase_materializations_;
    }
  }

  template <typename Scalar>
  void ApplyInternalTargetTransactional(
      std::uint32_t target, DeviceMatrix2<Scalar> matrix,
      const DeviceControl* controls, std::uint32_t control_count,
      unsigned long long* processed_nonzero_orbits,
      std::uint64_t gate_auxiliary_bytes, bool preserve_block_support) {
    const std::uint64_t active_pairs = active_blocks_ * (block_size_ >> 1U);
    // A certified signed permutation cannot create or reclaim a block.  Each
    // kernel work item owns one disjoint in-block pair and loads both operands
    // before either store, so the payload can be updated in place.  Avoiding
    // the full packed-payload copy is material on sparse Jetson workloads.
    // From the successful launch onward an asynchronous CUDA failure may have
    // observed partially updated state, hence ApplyGate's poison envelope is
    // armed before any later telemetry or synchronization operation.
    if (preserve_block_support) {
      if (config_.trace_orbit_activity) {
        SparseInternalTargetKernel<Scalar, true>
            <<<GridFor(active_pairs), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), active_logical_.data(),
                active_blocks_, block_size_, target, matrix, controls,
                control_count, processed_nonzero_orbits);
      } else {
        SparseInternalTargetKernel<Scalar, false>
            <<<GridFor(active_pairs), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), active_logical_.data(),
                active_blocks_, block_size_, target, matrix, controls,
                control_count, nullptr);
      }
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
      gate_semantics_published_ = true;
      return;
    }
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> transformed(amplitude_count);
    SPARSEQ_CUDA_CHECK(cudaMemcpy(
        transformed.data(), StateBuffer<Scalar>().data(), transformed.bytes(),
        cudaMemcpyDeviceToDevice));
    if (config_.trace_orbit_activity) {
      SparseInternalTargetKernel<Scalar, true>
          <<<GridFor(active_pairs), kThreadsPerBlock>>>(
              transformed.data(), active_logical_.data(), active_blocks_,
              block_size_, target, matrix, controls, control_count,
              processed_nonzero_orbits);
    } else {
      SparseInternalTargetKernel<Scalar, false>
          <<<GridFor(active_pairs), kThreadsPerBlock>>>(
              transformed.data(), active_logical_.data(), active_blocks_,
              block_size_, target, matrix, controls, control_count, nullptr);
    }
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    CommitTransformedInternalBlocks<Scalar>(
        std::move(transformed), gate_auxiliary_bytes);
  }

  template <typename Scalar>
  void ApplyInternalTwoTargetTransactional(
      std::uint32_t target0, std::uint32_t target1,
      DeviceMatrix4<Scalar> matrix, const DeviceControl* controls,
      std::uint32_t control_count,
      unsigned long long* processed_nonzero_orbits,
      std::uint64_t gate_auxiliary_bytes, bool preserve_block_support) {
    const std::uint64_t active_orbits =
        active_blocks_ * (block_size_ >> 2U);
    // See the one-target counterpart: a certified permutation owns disjoint
    // four-amplitude orbits, reads each orbit before writes, and preserves the
    // compact block set.  It therefore needs no transactional payload clone.
    if (preserve_block_support) {
      if (config_.trace_orbit_activity) {
        SparseInternalTwoTargetKernel<Scalar, true>
            <<<GridFor(active_orbits), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), active_logical_.data(),
                active_blocks_, block_size_, target0, target1, matrix,
                controls, control_count, processed_nonzero_orbits);
      } else {
        SparseInternalTwoTargetKernel<Scalar, false>
            <<<GridFor(active_orbits), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), active_logical_.data(),
                active_blocks_, block_size_, target0, target1, matrix,
                controls, control_count, nullptr);
      }
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
      gate_semantics_published_ = true;
      return;
    }
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> transformed(amplitude_count);
    SPARSEQ_CUDA_CHECK(cudaMemcpy(
        transformed.data(), StateBuffer<Scalar>().data(), transformed.bytes(),
        cudaMemcpyDeviceToDevice));
    if (config_.trace_orbit_activity) {
      SparseInternalTwoTargetKernel<Scalar, true>
          <<<GridFor(active_orbits), kThreadsPerBlock>>>(
              transformed.data(), active_logical_.data(), active_blocks_,
              block_size_, target0, target1, matrix, controls, control_count,
              processed_nonzero_orbits);
    } else {
      SparseInternalTwoTargetKernel<Scalar, false>
          <<<GridFor(active_orbits), kThreadsPerBlock>>>(
              transformed.data(), active_logical_.data(), active_blocks_,
              block_size_, target0, target1, matrix, controls, control_count,
              nullptr);
    }
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    CommitTransformedInternalBlocks<Scalar>(
        std::move(transformed), gate_auxiliary_bytes);
  }

  template <typename Scalar>
  void ApplyOneTargetDiagonalTransactional(
      std::uint32_t target, DeviceMatrix2<Scalar> matrix,
      const DeviceControl* controls, std::uint32_t control_count,
      std::uint64_t gate_auxiliary_bytes) {
    if (stats_.external_diagonal_support_fast_path_commits ==
            std::numeric_limits<std::uint64_t>::max() ||
        current_external_diagonal_support_fast_path_commits_ ==
            std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA external diagonal fast-path counter overflow");
    }
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> transformed(amplitude_count);
    if (amplitude_count != 0U) {
      const bool inverse_current =
          UsesSortedSparseInverse() &&
          sorted_sparse_inverse_generation_.has_value() &&
          *sorted_sparse_inverse_generation_ == sparse_generation_;
      SparseOneTargetDiagonalKernel<Scalar>
          <<<GridFor(amplitude_count), kThreadsPerBlock>>>(
              StateBuffer<Scalar>().data(), transformed.data(),
              active_logical_.data(),
              directory_valid_ ? directory_.data() : nullptr,
              inverse_current
                  ? sorted_sparse_inverse_.device_view()
                  : CudaSortedSparseInverseView{},
              active_blocks_, block_size_, target, matrix, controls,
              control_count);
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    CommitTransformedInternalBlocks<Scalar>(
        std::move(transformed), gate_auxiliary_bytes);
    ++stats_.external_diagonal_support_fast_path_commits;
    ++current_external_diagonal_support_fast_path_commits_;
  }

  template <typename Scalar>
  void ApplyTwoTargetDiagonalTransactional(
      std::uint32_t target0, std::uint32_t target1,
      DeviceMatrix4<Scalar> matrix, const DeviceControl* controls,
      std::uint32_t control_count, std::uint64_t gate_auxiliary_bytes) {
    if (stats_.external_diagonal_support_fast_path_commits ==
            std::numeric_limits<std::uint64_t>::max() ||
        current_external_diagonal_support_fast_path_commits_ ==
            std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error(
          "CUDA external diagonal fast-path counter overflow");
    }
    const std::uint64_t amplitude_count =
        CheckedMultiply(active_blocks_, block_size_);
    DeviceBuffer<DeviceComplex<Scalar>> transformed(amplitude_count);
    if (amplitude_count != 0U) {
      const bool inverse_current =
          UsesSortedSparseInverse() &&
          sorted_sparse_inverse_generation_.has_value() &&
          *sorted_sparse_inverse_generation_ == sparse_generation_;
      const CudaSortedSparseInverseView inverse =
          inverse_current
              ? sorted_sparse_inverse_.device_view()
              : CudaSortedSparseInverseView{};
      if (!has_deferred_block_phases_ &&
          (directory_valid_ || inverse_current)) {
        const std::uint32_t internal_count =
            static_cast<std::uint32_t>(target0 < block_bits_) +
            static_cast<std::uint32_t>(target1 < block_bits_);
        const std::uint64_t work_items = CheckedMultiply(
            active_blocks_, block_size_ >> internal_count);
        SparseTwoTargetDiagonalOrbitKernel<Scalar>
            <<<GridFor(work_items), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), transformed.data(),
                active_logical_.data(),
                directory_valid_ ? directory_.data() : nullptr,
                inverse, active_blocks_, block_size_, block_bits_,
                target0, target1, matrix, controls, control_count);
      } else {
        SparseTwoTargetDiagonalAmplitudeKernel<Scalar>
            <<<GridFor(amplitude_count), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), transformed.data(),
                active_logical_.data(),
                directory_valid_ ? directory_.data() : nullptr,
                inverse, active_blocks_, block_size_, target0, target1,
                matrix, controls, control_count);
      }
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    CommitTransformedInternalBlocks<Scalar>(
        std::move(transformed), gate_auxiliary_bytes);
    ++stats_.external_diagonal_support_fast_path_commits;
    ++current_external_diagonal_support_fast_path_commits_;
  }

  template <typename Scalar>
  void ApplyExternalBlockMonomial(
      std::uint32_t target0, std::uint32_t target1,
      std::uint32_t target_count, DeviceSignedMonomial monomial,
      ExternalControlMasks control_masks,
      unsigned long long* processed_nonzero_orbits,
      std::uint64_t gate_auxiliary_bytes) {
    if (active_blocks_ == 0U) {
      return;
    }
    if (config_.trace_orbit_activity) {
      if (UsesSortedSparseInverse()) {
        EnsureSortedSparseInverseCurrent(gate_auxiliary_bytes);
      } else {
        EnsureDirectoryCurrent(gate_auxiliary_bytes);
      }
    }
    DeviceBuffer<SignedUnitCode> next_block_phases(active_blocks_);
    DeviceBuffer<std::uint64_t> next_active_logical(active_blocks_);
    DeviceBuffer<std::int64_t> next_directory(
        config_.trace_orbit_activity && !UsesSortedSparseInverse()
            ? logical_blocks_
            : 0U);
    if (next_directory.size() != 0U) {
      SPARSEQ_CUDA_CHECK(cudaMemset(next_directory.data(), 0xff,
                                    next_directory.size() *
                                        sizeof(std::int64_t)));
    }
    TrackPeakWithTemporary(CheckedAdd(
        gate_auxiliary_bytes,
        CheckedAdd(next_block_phases.bytes(),
                   CheckedAdd(next_active_logical.bytes(),
                              next_directory.bytes()))));
    if (config_.trace_orbit_activity) {
      TransferExternalBlockMonomialKernel<Scalar, true>
          <<<BlockGridFor(active_blocks_), kThreadsPerBlock>>>(
              StateBuffer<Scalar>().data(), active_logical_.data(),
              !UsesSortedSparseInverse() ? directory_.data() : nullptr,
              UsesSortedSparseInverse()
                  ? sorted_sparse_inverse_.device_view()
                  : CudaSortedSparseInverseView{},
              active_blocks_, block_size_, target0 - block_bits_,
              target_count == 2U ? target1 - block_bits_ : 0U, target_count,
              monomial, control_masks, block_phases_.data(),
              next_block_phases.data(), next_active_logical.data(),
              next_directory.size() != 0U ? next_directory.data() : nullptr,
              processed_nonzero_orbits);
    } else {
      TransferExternalBlockMonomialKernel<Scalar, false>
          <<<BlockGridFor(active_blocks_), kThreadsPerBlock>>>(
              StateBuffer<Scalar>().data(), active_logical_.data(), nullptr,
              CudaSortedSparseInverseView{}, active_blocks_, block_size_,
              target0 - block_bits_,
              target_count == 2U ? target1 - block_bits_ : 0U, target_count,
              monomial, control_masks, block_phases_.data(),
              next_block_phases.data(), next_active_logical.data(), nullptr,
              nullptr);
    }
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
    const std::uint64_t next_generation = NextSparseGeneration();
    CudaSortedSparseInverseIndex next_inverse =
        BuildSparseInverseCandidate(next_active_logical.data(),
                                    active_blocks_, false);
    TrackPeakWithInverseBuild(
        CheckedAdd(gate_auxiliary_bytes,
                        CheckedAdd(
                       CheckedAdd(next_active_logical.bytes(),
                                  next_block_phases.bytes()),
                       next_directory.bytes())),
        next_inverse);
    block_phases_ = std::move(next_block_phases);
    active_logical_ = std::move(next_active_logical);
    CommitSparseGeneration(std::move(next_inverse), next_generation);
    if (config_.trace_orbit_activity && !UsesSortedSparseInverse()) {
      directory_ = std::move(next_directory);
      directory_valid_ = true;
      if (directory_materializations_ !=
          std::numeric_limits<std::uint64_t>::max()) {
        ++directory_materializations_;
      }
    } else {
      if (UsesSortedSparseInverse()) {
        directory_ = {};
      }
      directory_valid_ = false;
    }
    for (std::uint32_t column = 0U; column < monomial.dimension; ++column) {
      has_deferred_block_phases_ =
          has_deferred_block_phases_ ||
          monomial.phase[column] != SignedUnitCode::kOne;
    }
  }

  void EnsureDirectoryCurrent(std::uint64_t gate_auxiliary_bytes) {
    if (UsesSortedSparseInverse()) {
      throw std::logic_error(
          "active-ID planner must not materialize a dense directory");
    }
    if (directory_valid_) {
      return;
    }
    DeviceBuffer<std::int64_t> next_directory(logical_blocks_);
    SPARSEQ_CUDA_CHECK(cudaMemset(next_directory.data(), 0xff,
                                  next_directory.size() *
                                      sizeof(std::int64_t)));
    TrackPeakWithTemporary(
        CheckedAdd(gate_auxiliary_bytes, next_directory.bytes()));
    if (active_blocks_ != 0U) {
      PopulateDirectoryKernel<<<GridFor(active_blocks_),
                                kThreadsPerBlock>>>(
          active_logical_.data(), active_blocks_, next_directory.data());
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
    directory_ = std::move(next_directory);
    directory_valid_ = true;
    if (directory_materializations_ !=
        std::numeric_limits<std::uint64_t>::max()) {
      ++directory_materializations_;
    }
  }

  template <typename Scalar>
  void CompactAndCommit(
      DeviceBuffer<DeviceComplex<Scalar>>& candidate_payload,
      DeviceBuffer<std::uint64_t>& candidate_logical,
      DeviceBuffer<SignedUnitCode>& candidate_phases,
      std::uint64_t candidate_blocks,
      std::uint64_t outer_temporary_bytes,
      bool preserve_deferred_phases,
      bool permit_external_all_active_direct_commit = false) {
    const std::uint64_t candidate_amplitudes =
        CheckedMultiply(candidate_blocks, block_size_);
    if (candidate_payload.size() !=
            CheckedElementCount(candidate_amplitudes,
                                sizeof(DeviceComplex<Scalar>)) ||
        candidate_logical.size() !=
            CheckedElementCount(candidate_blocks, sizeof(std::uint64_t)) ||
        (preserve_deferred_phases &&
         candidate_phases.size() !=
            CheckedElementCount(
                candidate_blocks, sizeof(SignedUnitCode)))) {
      throw std::logic_error(
          "CUDA compaction candidate buffers have inconsistent sizes");
    }

    // External/mixed gate construction has already produced one unique output
    // candidate per logical block.  Retain the mandatory exact scan, but when
    // all candidates survive, publish those buffers directly rather than copy
    // their payload a second time through compaction. Unlike the internal
    // shortcut, logical metadata may have changed and is rebuilt below. The
    // planner retains candidate slot order and transactionally radix-builds
    // its O(C) inverse because orbit-append order is not proven sorted.
    if (permit_external_all_active_direct_commit &&
        config_.enable_external_all_active_direct_commit &&
        candidate_blocks != 0U) {
      DeviceBuffer<unsigned long long> local_active_count_buffer(
          config_.enable_gate_scratch_reuse ? 0U : 1U);
      DeviceBuffer<unsigned long long>& active_count_buffer =
          config_.enable_gate_scratch_reuse
              ? structural_audit_scratch_
              : local_active_count_buffer;
      SPARSEQ_CUDA_CHECK(cudaMemset(active_count_buffer.data(), 0,
                                    sizeof(unsigned long long)));
      CountExactActiveBlocksKernel<<<BlockGridFor(candidate_blocks),
                                     kThreadsPerBlock>>>(
          candidate_payload.data(), block_size_, candidate_blocks,
          active_count_buffer.data());
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
      unsigned long long active_count_raw = 0ULL;
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          &active_count_raw, active_count_buffer.data(),
          sizeof(active_count_raw), cudaMemcpyDeviceToHost));
      if (active_count_raw > candidate_blocks) {
        throw std::logic_error(
            "CUDA external exact-active count exceeds candidate capacity");
      }
      if (active_count_raw == candidate_blocks) {
        if (stats_.external_all_active_direct_commits ==
                std::numeric_limits<std::uint64_t>::max() ||
            current_external_all_active_direct_commits_ ==
                std::numeric_limits<std::uint64_t>::max()) {
          throw std::overflow_error(
              "CUDA external all-active direct-commit counter overflow");
        }
        DeviceBuffer<SignedUnitCode> direct_phases;
        if (preserve_deferred_phases) {
          direct_phases = std::move(candidate_phases);
        } else {
          direct_phases.Allocate(candidate_blocks);
          SPARSEQ_CUDA_CHECK(cudaMemset(
              direct_phases.data(), 0,
              direct_phases.size() * sizeof(SignedUnitCode)));
        }
        DeviceBuffer<std::int64_t> direct_directory(
            UsesSortedSparseInverse() ? 0U : logical_blocks_);
        // candidate_phases is already included in outer_temporary_bytes when
        // it is moved into direct_phases; only a newly synthesized identity
        // phase array contributes additional live storage.
        const std::uint64_t new_phase_bytes =
            preserve_deferred_phases ? 0U : direct_phases.bytes();
        const std::uint64_t active_count_temporary_bytes =
            config_.enable_gate_scratch_reuse
                ? 0U
                : active_count_buffer.bytes();
        const std::uint64_t direct_temporary_bytes = CheckedAdd(
            CheckedAdd(outer_temporary_bytes,
                       active_count_temporary_bytes),
            CheckedAdd(new_phase_bytes, direct_directory.bytes()));
        if (!UsesSortedSparseInverse()) {
          SPARSEQ_CUDA_CHECK(cudaMemset(
              direct_directory.data(), 0xff,
              direct_directory.size() * sizeof(std::int64_t)));
          PopulateDirectoryKernel<<<GridFor(candidate_blocks),
                                    kThreadsPerBlock>>>(
              candidate_logical.data(), candidate_blocks,
              direct_directory.data());
          SPARSEQ_CUDA_CHECK(cudaGetLastError());
          SPARSEQ_CUDA_CHECK(cudaDeviceSynchronize());
        }
        const std::uint64_t next_generation = NextSparseGeneration();
        CudaSortedSparseInverseIndex next_inverse =
            BuildSparseInverseCandidate(candidate_logical.data(),
                                        candidate_blocks, false);
        TrackPeakWithInverseBuild(direct_temporary_bytes, next_inverse);
        StateBuffer<Scalar>() = std::move(candidate_payload);
        active_logical_ = std::move(candidate_logical);
        block_phases_ = std::move(direct_phases);
        directory_ = std::move(direct_directory);
        active_blocks_ = candidate_blocks;
        CommitSparseGeneration(std::move(next_inverse), next_generation);
        has_deferred_block_phases_ = preserve_deferred_phases;
        directory_valid_ = !UsesSortedSparseInverse();
        ++stats_.external_all_active_direct_commits;
        ++current_external_all_active_direct_commits_;
        return;
      }
    }

    DeviceBuffer<DeviceComplex<Scalar>> compact_payload(
        candidate_amplitudes);
    DeviceBuffer<std::uint64_t> compact_logical(candidate_blocks);
    DeviceBuffer<SignedUnitCode> compact_phases(
        preserve_deferred_phases ? candidate_blocks : 0U);
    DeviceBuffer<std::int64_t> next_directory(
        UsesSortedSparseInverse() ? 0U : logical_blocks_);
    // Growth of the reusable planner workspace is transactional.  A larger
    // buffer remains local until the semantic state publication below
    // succeeds; an allocation, kernel, or inverse-build failure therefore
    // leaves both the committed state and the previously reusable capacity
    // unchanged.
    DeviceBuffer<std::uint64_t> next_compaction_metadata_scratch;
    DeviceBuffer<std::byte> next_compaction_cub_scratch;
    std::uint64_t compact_count = 0U;
    std::array<unsigned long long, kStructuralAuditCounterCount>
        structural_audit{};

    if (!UsesSortedSparseInverse()) {
      DeviceBuffer<unsigned long long> local_compact_count_buffer(
          config_.enable_gate_scratch_reuse
              ? 0U
              : kStructuralAuditCounterCount);
      DeviceBuffer<unsigned long long>& compact_count_buffer =
          config_.enable_gate_scratch_reuse
              ? structural_audit_scratch_
              : local_compact_count_buffer;
      SPARSEQ_CUDA_CHECK(cudaMemset(
          compact_count_buffer.data(), 0, compact_count_buffer.bytes()));
      SPARSEQ_CUDA_CHECK(cudaMemset(
          next_directory.data(), 0xff,
          next_directory.size() * sizeof(std::int64_t)));
      if (candidate_blocks != 0U) {
        CompactNonzeroBlocksKernel<<<BlockGridFor(candidate_blocks),
                                     kThreadsPerBlock>>>(
            candidate_payload.data(), candidate_logical.data(), block_size_,
            candidate_blocks, compact_payload.data(), compact_logical.data(),
            preserve_deferred_phases ? candidate_phases.data() : nullptr,
            preserve_deferred_phases ? compact_phases.data() : nullptr,
            next_directory.data(), compact_count_buffer.data(),
            inject_structural_zero_misclassification_);
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
      }
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          structural_audit.data(), compact_count_buffer.data(),
          sizeof(structural_audit), cudaMemcpyDeviceToHost));
      compact_count =
          static_cast<std::uint64_t>(
              structural_audit[kStructuralPublishedCount]);
      if (!config_.enable_gate_scratch_reuse) {
        outer_temporary_bytes = CheckedAdd(
            outer_temporary_bytes, compact_count_buffer.bytes());
      }
    } else {
      // The active-ID planner cannot inherit atomic append order from orbit
      // construction: that order is launch-schedule dependent. Sort every
      // candidate by logical ID, compute a deterministic exclusive scan over
      // exact nonzero flags, then gather payload and signed-unit metadata.
      // Candidate capacity is at most a small multiple of active blocks, so
      // this path is O(C) metadata rather than O(L) directory storage.
      DeviceBuffer<std::uint64_t> local_candidate_indices(
          config_.enable_gate_scratch_reuse ? 0U : candidate_blocks);
      DeviceBuffer<std::uint64_t> local_sorted_candidate_logical(
          config_.enable_gate_scratch_reuse ? 0U : candidate_blocks);
      DeviceBuffer<std::uint64_t> local_sorted_candidate_indices(
          config_.enable_gate_scratch_reuse ? 0U : candidate_blocks);
      DeviceBuffer<std::uint64_t> local_active_flags(
          config_.enable_gate_scratch_reuse ? 0U : candidate_blocks);
      DeviceBuffer<std::uint64_t> local_output_offsets(
          config_.enable_gate_scratch_reuse ? 0U : candidate_blocks);
      std::uint64_t* pooled_metadata = nullptr;
      if (config_.enable_gate_scratch_reuse) {
        constexpr std::uint64_t kCompactionMetadataArrays = 5U;
        const std::uint64_t required_elements = CheckedMultiply(
            candidate_blocks, kCompactionMetadataArrays);
        if (required_elements >
            static_cast<std::uint64_t>(
                compaction_metadata_scratch_.size())) {
          next_compaction_metadata_scratch.Allocate(required_elements);
          pooled_metadata = next_compaction_metadata_scratch.data();
        } else {
          pooled_metadata = compaction_metadata_scratch_.data();
        }
      }
      const auto pooled_segment =
          [pooled_metadata, candidate_blocks](std::uint64_t segment)
          -> std::uint64_t* {
        if (candidate_blocks == 0U) {
          return nullptr;
        }
        return pooled_metadata + segment * candidate_blocks;
      };
      std::uint64_t* const candidate_indices =
          config_.enable_gate_scratch_reuse
              ? pooled_segment(0U)
              : local_candidate_indices.data();
      std::uint64_t* const sorted_candidate_logical =
          config_.enable_gate_scratch_reuse
              ? pooled_segment(1U)
              : local_sorted_candidate_logical.data();
      std::uint64_t* const sorted_candidate_indices =
          config_.enable_gate_scratch_reuse
              ? pooled_segment(2U)
              : local_sorted_candidate_indices.data();
      std::uint64_t* const active_flags =
          config_.enable_gate_scratch_reuse
              ? pooled_segment(3U)
              : local_active_flags.data();
      std::uint64_t* const output_offsets =
          config_.enable_gate_scratch_reuse
              ? pooled_segment(4U)
              : local_output_offsets.data();
      DeviceBuffer<unsigned long long> local_compact_count_buffer(
          config_.enable_gate_scratch_reuse
              ? 0U
              : kStructuralAuditCounterCount);
      DeviceBuffer<unsigned long long>& compact_count_buffer =
          config_.enable_gate_scratch_reuse
              ? structural_audit_scratch_
              : local_compact_count_buffer;

      std::size_t sort_temporary_bytes = 0U;
      std::size_t scan_temporary_bytes = 0U;
      if (candidate_blocks != 0U) {
        SPARSEQ_CUDA_CHECK(cudaMemset(
            compact_count_buffer.data(), 0, compact_count_buffer.bytes()));
        InitializeSequenceKernel<<<GridFor(candidate_blocks),
                                   kThreadsPerBlock>>>(
            candidate_indices, candidate_blocks);
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, sort_temporary_bytes, candidate_logical.data(),
            sorted_candidate_logical, candidate_indices,
            sorted_candidate_indices, candidate_blocks));
        SPARSEQ_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr, scan_temporary_bytes, active_flags,
            output_offsets, candidate_blocks));
      }
      const std::size_t cub_temporary_bytes =
          std::max(sort_temporary_bytes, scan_temporary_bytes);
      DeviceBuffer<std::byte> local_cub_temporary(
          config_.enable_gate_scratch_reuse
              ? 0U
              : static_cast<std::uint64_t>(cub_temporary_bytes));
      std::byte* cub_temporary = local_cub_temporary.data();
      if (config_.enable_gate_scratch_reuse) {
        if (cub_temporary_bytes > compaction_cub_scratch_.size()) {
          next_compaction_cub_scratch.Allocate(
              static_cast<std::uint64_t>(cub_temporary_bytes));
          cub_temporary = next_compaction_cub_scratch.data();
        } else {
          cub_temporary = compaction_cub_scratch_.data();
        }
      }
      if (candidate_blocks != 0U) {
        SPARSEQ_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            cub_temporary, sort_temporary_bytes,
            candidate_logical.data(), sorted_candidate_logical,
            candidate_indices, sorted_candidate_indices,
            candidate_blocks));
        MarkSortedCandidateBlocksKernel<<<BlockGridFor(candidate_blocks),
                                          kThreadsPerBlock>>>(
            candidate_payload.data(), sorted_candidate_indices,
            block_size_, candidate_blocks, active_flags,
            compact_count_buffer.data(),
            inject_structural_zero_misclassification_);
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            cub_temporary, scan_temporary_bytes, active_flags,
            output_offsets, candidate_blocks));
        FinalizeCompactionCountKernel<<<1U, 1U>>>(
            active_flags, output_offsets, candidate_blocks,
            compact_count_buffer.data());
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            structural_audit.data(), compact_count_buffer.data(),
            sizeof(structural_audit), cudaMemcpyDeviceToHost));
        compact_count =
            static_cast<std::uint64_t>(
                structural_audit[kStructuralPublishedCount]);
        if (compact_count > candidate_blocks) {
          throw std::logic_error(
              "CUDA deterministic compaction count exceeds capacity");
        }
        if (compact_count != 0U) {
          ScatterSortedActiveBlocksKernel<<<BlockGridFor(candidate_blocks),
                                            kThreadsPerBlock>>>(
              candidate_payload.data(), sorted_candidate_logical,
              sorted_candidate_indices,
              preserve_deferred_phases ? candidate_phases.data() : nullptr,
              active_flags, output_offsets, block_size_,
              candidate_blocks, compact_payload.data(), compact_logical.data(),
              preserve_deferred_phases ? compact_phases.data() : nullptr);
          SPARSEQ_CUDA_CHECK(cudaGetLastError());
        }
      }
      std::uint64_t deterministic_temporary_bytes = 0U;
      for (const std::uint64_t bytes :
           {local_candidate_indices.bytes(),
            local_sorted_candidate_logical.bytes(),
            local_sorted_candidate_indices.bytes(),
            local_active_flags.bytes(), local_output_offsets.bytes(),
            next_compaction_metadata_scratch.bytes(),
            next_compaction_cub_scratch.bytes(),
            config_.enable_gate_scratch_reuse
                ? 0U
                : compact_count_buffer.bytes(),
            local_cub_temporary.bytes()}) {
        deterministic_temporary_bytes =
            CheckedAdd(deterministic_temporary_bytes, bytes);
      }
      outer_temporary_bytes = CheckedAdd(
          outer_temporary_bytes, deterministic_temporary_bytes);
    }

    const std::uint64_t zero_decisions =
        static_cast<std::uint64_t>(
            structural_audit[kStructuralZeroDecisionCount]);
    const std::uint64_t false_zero_events =
        static_cast<std::uint64_t>(
            structural_audit[kStructuralFalseZeroCount]);
    if (compact_count > candidate_blocks ||
        zero_decisions > candidate_blocks ||
        false_zero_events > zero_decisions ||
        compact_count != candidate_blocks - zero_decisions +
                             false_zero_events) {
      throw std::logic_error(
          "CUDA structural-zero audit counters are inconsistent");
    }
    current_structural_zero_decisions_ = zero_decisions;
    current_structural_false_zero_events_ = false_zero_events;

    ShrinkAndCommit<Scalar>(
        std::move(compact_payload), std::move(compact_logical),
        std::move(compact_phases), std::move(next_directory), compact_count,
        outer_temporary_bytes, preserve_deferred_phases);
    if (next_compaction_metadata_scratch.size() != 0U) {
      compaction_metadata_scratch_ =
          std::move(next_compaction_metadata_scratch);
    }
    if (next_compaction_cub_scratch.size() != 0U) {
      compaction_cub_scratch_ = std::move(next_compaction_cub_scratch);
    }
  }

  template <typename Scalar>
  void CommitTransformedInternalBlocks(
      DeviceBuffer<DeviceComplex<Scalar>> transformed,
      std::uint64_t gate_auxiliary_bytes) {
    // General in-block mixing can create an exact-zero block through
    // cancellation or finite-precision underflow, so it must still run an
    // exact post-gate scan.  If that scan proves every existing block remains
    // active, IDs, phases, directory, and sorted inverse are unchanged: avoid
    // the otherwise redundant compact payload copy and inverse rebuild.
    current_candidate_blocks_ = active_blocks_;
    DeviceBuffer<unsigned long long> local_active_count_buffer(
        config_.enable_gate_scratch_reuse ? 0U : 1U);
    DeviceBuffer<unsigned long long>& active_count_buffer =
        config_.enable_gate_scratch_reuse
            ? structural_audit_scratch_
            : local_active_count_buffer;
    SPARSEQ_CUDA_CHECK(cudaMemset(active_count_buffer.data(), 0,
                                  sizeof(unsigned long long)));
    if (active_blocks_ != 0U) {
      CountExactActiveBlocksKernel<<<BlockGridFor(active_blocks_),
                                     kThreadsPerBlock>>>(
          transformed.data(), block_size_, active_blocks_,
          active_count_buffer.data());
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long active_count_raw = 0ULL;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(
        &active_count_raw, active_count_buffer.data(),
        sizeof(active_count_raw), cudaMemcpyDeviceToHost));
    const std::uint64_t exact_active_count = active_count_raw;
    if (exact_active_count > active_blocks_) {
      throw std::logic_error(
          "CUDA internal exact-active count exceeds input block count");
    }
    const std::uint64_t active_count_temporary_bytes =
        config_.enable_gate_scratch_reuse
            ? 0U
            : active_count_buffer.bytes();
    const std::uint64_t outer_temporary_bytes = CheckedAdd(
        CheckedAdd(gate_auxiliary_bytes, transformed.bytes()),
        active_count_temporary_bytes);
    if (config_.enable_internal_all_active_direct_commit &&
        exact_active_count == active_blocks_) {
      // Advance the representation generation even though the index itself is
      // reusable: state values have been published, while logical ownership
      // has not changed.  Preserve the already-validated sparse inverse.
      const std::uint64_t next_generation = NextSparseGeneration();
      TrackPeakWithTemporary(outer_temporary_bytes);
      StateBuffer<Scalar>() = std::move(transformed);
      sparse_generation_ = next_generation;
      if (UsesSortedSparseInverse()) {
        sorted_sparse_inverse_generation_ = next_generation;
      }
      return;
    }
    const bool preserve_deferred_phases = has_deferred_block_phases_;
    CompactAndCommit<Scalar>(
        transformed, active_logical_, block_phases_, active_blocks_,
        outer_temporary_bytes, preserve_deferred_phases);
  }

  template <typename Scalar>
  void ApplyExternalTarget(
      std::uint32_t target, DeviceMatrix2<Scalar> matrix,
      const DeviceControl* controls, std::uint32_t control_count,
      unsigned long long* processed_nonzero_orbits,
      std::uint64_t gate_auxiliary_bytes,
      bool preserve_block_phase_frame) {
    const std::uint32_t target_block_bit = target - block_bits_;
    const std::uint64_t candidate_orbits = logical_blocks_ >> 1U;
    // Each active block belongs to exactly one target orbit, so this is a
    // strict output-capacity bound that preserves compact metadata at low
    // density. The experimental planner scans active IDs and uses a sorted
    // sparse inverse for partner lookup. Its compaction path sorts surviving
    // logical IDs and publishes no dense next directory.
    DeviceBuffer<DeviceOrbit> local_active_orbits(
        config_.enable_gate_scratch_reuse ? 0U : active_blocks_);
    DeviceOrbit* const active_orbits =
        config_.enable_gate_scratch_reuse
            ? reinterpret_cast<DeviceOrbit*>(
                  active_orbit_scratch_.data())
            : local_active_orbits.data();
    // The common gate counter is initially zero.  Reuse it for the short
    // orbit-construction phase, then reset it before the payload kernel uses
    // it for the trace's processed-orbit count.  The host copy is a required
    // synchronization boundary between those phases, so no kernel can race
    // on the scalar.  This avoids one cudaMalloc/cudaFree per external gate.
    SPARSEQ_CUDA_CHECK(cudaMemset(processed_nonzero_orbits, 0,
                                  sizeof(unsigned long long)));
    if (config_.enable_active_id_orbit_planner) {
      if (active_blocks_ != 0U) {
        BuildActiveIdOrbitsKernel<<<GridFor(active_blocks_),
                                    kThreadsPerBlock>>>(
            active_logical_.data(), block_phases_.data(),
            sorted_sparse_inverse_.device_view(),
            active_blocks_, target_block_bit, active_orbits,
            processed_nonzero_orbits);
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
      }
    } else if (candidate_orbits != 0U) {
      BuildActiveOrbitsKernel<<<GridFor(candidate_orbits), kThreadsPerBlock>>>(
          block_phases_.data(), directory_.data(), candidate_orbits,
          target_block_bit,
          active_orbits, processed_nonzero_orbits);
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long orbit_count_raw = 0ULL;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&orbit_count_raw, processed_nonzero_orbits,
                                  sizeof(orbit_count_raw),
                                  cudaMemcpyDeviceToHost));
    const std::uint64_t orbit_count = orbit_count_raw;
    SPARSEQ_CUDA_CHECK(cudaMemset(processed_nonzero_orbits, 0,
                                  sizeof(unsigned long long)));
    const std::uint64_t candidate_blocks = CheckedMultiply(orbit_count, 2U);
    current_candidate_blocks_ = candidate_blocks;
    DeviceBuffer<DeviceComplex<Scalar>> candidate_payload(
        CheckedMultiply(candidate_blocks, block_size_));
    DeviceBuffer<std::uint64_t> candidate_logical(candidate_blocks);
    DeviceBuffer<SignedUnitCode> candidate_phases(
        preserve_block_phase_frame ? candidate_blocks : 0U);
    const std::uint64_t work_items = CheckedMultiply(orbit_count, block_size_);
    if (work_items != 0U) {
      if (config_.trace_orbit_activity) {
        SparseExternalTargetKernel<Scalar, true>
            <<<GridFor(work_items), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), block_size_, active_orbits,
                orbit_count, candidate_payload.data(), candidate_logical.data(),
                preserve_block_phase_frame ? candidate_phases.data() : nullptr,
                matrix, controls, control_count, processed_nonzero_orbits);
      } else {
        SparseExternalTargetKernel<Scalar, false>
            <<<GridFor(work_items), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), block_size_, active_orbits,
                orbit_count, candidate_payload.data(), candidate_logical.data(),
                preserve_block_phase_frame ? candidate_phases.data() : nullptr,
                matrix, controls, control_count, nullptr);
      }
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }

    std::uint64_t outer_temporary_bytes = gate_auxiliary_bytes;
    if (!config_.enable_gate_scratch_reuse) {
      outer_temporary_bytes =
          CheckedAdd(outer_temporary_bytes, local_active_orbits.bytes());
    }
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_payload.bytes());
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_logical.bytes());
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_phases.bytes());
    CompactAndCommit<Scalar>(
        candidate_payload, candidate_logical, candidate_phases,
        candidate_blocks, outer_temporary_bytes,
        preserve_block_phase_frame, true);
  }

  template <typename Scalar>
  void ApplyTwoTargetSparse(
      std::uint32_t target0, std::uint32_t target1,
      DeviceMatrix4<Scalar> matrix, const DeviceControl* controls,
      std::uint32_t control_count,
      unsigned long long* processed_nonzero_orbits,
      std::uint64_t gate_auxiliary_bytes,
      bool preserve_block_phase_frame) {
    const bool target0_internal = target0 < block_bits_;
    const bool target1_internal = target1 < block_bits_;
    const bool target0_external = !target0_internal;
    const bool target1_external = !target1_internal;
    const std::uint32_t external_count =
        static_cast<std::uint32_t>(target0_external) +
        static_cast<std::uint32_t>(target1_external);
    const std::uint32_t internal_count = 2U - external_count;
    const std::uint64_t candidate_orbits =
        logical_blocks_ >> external_count;
    const std::uint32_t target0_block_bit =
        target0_external ? target0 - block_bits_ : 0U;
    const std::uint32_t target1_block_bit =
        target1_external ? target1 - block_bits_ : 0U;
    // An active block contributes to exactly one two-target block orbit. The
    // experimental path elects a canonical owner with sorted sparse-inverse
    // lookups; the baseline scans the complete logical domain with the dense
    // directory.
    DeviceBuffer<DeviceOrbit4> local_active_orbits(
        config_.enable_gate_scratch_reuse ? 0U : active_blocks_);
    DeviceOrbit4* const active_orbits =
        config_.enable_gate_scratch_reuse
            ? reinterpret_cast<DeviceOrbit4*>(
                  active_orbit_scratch_.data())
            : local_active_orbits.data();
    // See ApplyExternalTarget: this scalar is safely reused after the host
    // orbit-count copy, then becomes the payload kernel's trace counter.
    SPARSEQ_CUDA_CHECK(cudaMemset(processed_nonzero_orbits, 0,
                                  sizeof(unsigned long long)));
    if (config_.enable_active_id_orbit_planner) {
      if (active_blocks_ != 0U) {
        BuildActiveIdTwoTargetOrbitsKernel<<<GridFor(active_blocks_),
                                             kThreadsPerBlock>>>(
            active_logical_.data(), block_phases_.data(),
            sorted_sparse_inverse_.device_view(),
            active_blocks_, target0_block_bit, target0_external,
            target1_block_bit, target1_external, active_orbits,
            processed_nonzero_orbits);
        SPARSEQ_CUDA_CHECK(cudaGetLastError());
      }
    } else if (candidate_orbits != 0U) {
      BuildActiveTwoTargetOrbitsKernel<<<GridFor(candidate_orbits),
                                         kThreadsPerBlock>>>(
          block_phases_.data(), directory_.data(), candidate_orbits,
          target0_block_bit,
          target0_external, target1_block_bit, target1_external,
          active_orbits, processed_nonzero_orbits);
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long orbit_count_raw = 0ULL;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&orbit_count_raw, processed_nonzero_orbits,
                                  sizeof(orbit_count_raw),
                                  cudaMemcpyDeviceToHost));
    const std::uint64_t orbit_count = orbit_count_raw;
    SPARSEQ_CUDA_CHECK(cudaMemset(processed_nonzero_orbits, 0,
                                  sizeof(unsigned long long)));
    const std::uint32_t output_blocks_per_orbit = 1U << external_count;
    const std::uint64_t candidate_blocks = CheckedMultiply(
        orbit_count, static_cast<std::uint64_t>(output_blocks_per_orbit));
    current_candidate_blocks_ = candidate_blocks;
    DeviceBuffer<DeviceComplex<Scalar>> candidate_payload(
        CheckedMultiply(candidate_blocks, block_size_));
    DeviceBuffer<std::uint64_t> candidate_logical(candidate_blocks);
    DeviceBuffer<SignedUnitCode> candidate_phases(
        preserve_block_phase_frame ? candidate_blocks : 0U);
    const std::uint64_t local_orbits = block_size_ >> internal_count;
    const std::uint64_t work_items = CheckedMultiply(orbit_count, local_orbits);
    if (work_items != 0U) {
      if (config_.trace_orbit_activity) {
        SparseTwoTargetKernel<Scalar, true>
            <<<GridFor(work_items), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), block_size_, active_orbits,
                orbit_count, target0, target0_internal, target1,
                target1_internal, output_blocks_per_orbit,
                candidate_payload.data(), candidate_logical.data(),
                preserve_block_phase_frame ? candidate_phases.data() : nullptr,
                matrix, controls, control_count, processed_nonzero_orbits);
      } else {
        SparseTwoTargetKernel<Scalar, false>
            <<<GridFor(work_items), kThreadsPerBlock>>>(
                StateBuffer<Scalar>().data(), block_size_, active_orbits,
                orbit_count, target0, target0_internal, target1,
                target1_internal, output_blocks_per_orbit,
                candidate_payload.data(), candidate_logical.data(),
                preserve_block_phase_frame ? candidate_phases.data() : nullptr,
                matrix, controls, control_count, nullptr);
      }
      SPARSEQ_CUDA_CHECK(cudaGetLastError());
    }

    std::uint64_t outer_temporary_bytes = gate_auxiliary_bytes;
    if (!config_.enable_gate_scratch_reuse) {
      outer_temporary_bytes =
          CheckedAdd(outer_temporary_bytes, local_active_orbits.bytes());
    }
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_payload.bytes());
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_logical.bytes());
    outer_temporary_bytes =
        CheckedAdd(outer_temporary_bytes, candidate_phases.bytes());
    CompactAndCommit<Scalar>(
        candidate_payload, candidate_logical, candidate_phases,
        candidate_blocks, outer_temporary_bytes,
        preserve_block_phase_frame, true);
  }

  template <typename Scalar>
  void ShrinkAndCommit(DeviceBuffer<DeviceComplex<Scalar>> compact_payload,
                       DeviceBuffer<std::uint64_t> compact_logical,
                       DeviceBuffer<SignedUnitCode> compact_phases,
                       DeviceBuffer<std::int64_t> next_directory,
                       std::uint64_t compact_count,
                       std::uint64_t outer_temporary_bytes,
                       bool preserve_deferred_phases) {
    const bool next_directory_is_current =
        next_directory.size() ==
        CheckedElementCount(logical_blocks_, sizeof(std::int64_t));
    if ((UsesSortedSparseInverse() && next_directory.size() != 0U) ||
        (!UsesSortedSparseInverse() && !next_directory_is_current)) {
      throw std::logic_error(
          "CUDA compaction directory does not match planner policy");
    }
    const bool phases_were_provided = compact_phases.size() != 0U;
    if (!phases_were_provided) {
      compact_phases.Allocate(compact_count);
    }
    if (!phases_were_provided && compact_count != 0U) {
      SPARSEQ_CUDA_CHECK(cudaMemset(
          compact_phases.data(), 0,
          compact_phases.size() * sizeof(SignedUnitCode)));
    }
    const std::uint64_t compact_bytes = CheckedAdd(
        CheckedAdd(
            CheckedAdd(compact_payload.bytes(), compact_logical.bytes()),
            compact_phases.bytes()),
        next_directory.bytes());
    TrackPeakWithTemporary(
        CheckedAdd(outer_temporary_bytes, compact_bytes));
    const std::uint64_t compact_amplitudes =
        CheckedMultiply(compact_count, block_size_);
    const std::uint64_t next_generation = NextSparseGeneration();
    CudaSortedSparseInverseIndex next_inverse;
    if (compact_payload.size() !=
        CheckedElementCount(compact_amplitudes,
                            sizeof(DeviceComplex<Scalar>))) {
      DeviceBuffer<DeviceComplex<Scalar>> exact_payload(compact_amplitudes);
      DeviceBuffer<std::uint64_t> exact_logical(compact_count);
      DeviceBuffer<SignedUnitCode> exact_phases(compact_count);
      const std::uint64_t exact_bytes =
          CheckedAdd(
              CheckedAdd(exact_payload.bytes(), exact_logical.bytes()),
              exact_phases.bytes());
      TrackPeakWithTemporary(CheckedAdd(
          CheckedAdd(outer_temporary_bytes, compact_bytes), exact_bytes));
      if (compact_count != 0U) {
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            exact_payload.data(), compact_payload.data(),
            exact_payload.size() * sizeof(DeviceComplex<Scalar>),
            cudaMemcpyDeviceToDevice));
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            exact_logical.data(), compact_logical.data(),
            exact_logical.size() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice));
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            exact_phases.data(), compact_phases.data(),
            exact_phases.size() * sizeof(SignedUnitCode),
            cudaMemcpyDeviceToDevice));
      }
      next_inverse =
          BuildSparseInverseCandidate(exact_logical.data(), compact_count,
                                      true);
      TrackPeakWithInverseBuild(
          CheckedAdd(CheckedAdd(outer_temporary_bytes, compact_bytes),
                     exact_bytes),
          next_inverse);
      StateBuffer<Scalar>() = std::move(exact_payload);
      active_logical_ = std::move(exact_logical);
      block_phases_ = std::move(exact_phases);
    } else {
      next_inverse =
          BuildSparseInverseCandidate(compact_logical.data(), compact_count,
                                      true);
      TrackPeakWithInverseBuild(
          CheckedAdd(outer_temporary_bytes, compact_bytes), next_inverse);
      StateBuffer<Scalar>() = std::move(compact_payload);
      active_logical_ = std::move(compact_logical);
      block_phases_ = std::move(compact_phases);
    }
    directory_ = std::move(next_directory);
    active_blocks_ = compact_count;
    CommitSparseGeneration(std::move(next_inverse), next_generation);
    has_deferred_block_phases_ =
        preserve_deferred_phases && compact_count != 0U;
    directory_valid_ = next_directory_is_current;
  }

  template <typename Scalar>
  [[nodiscard]] std::uint64_t CountNonzero(
      DeviceBuffer<unsigned long long>& result) {
    if (!config_.trace_nonzero_amplitudes) {
      return 0U;
    }
    const std::uint64_t count = sparse_mode_
                                    ? active_blocks_ * block_size_
                                    : state_size_;
    if (count == 0U) {
      return 0U;
    }
    CountNonzeroKernel<<<GridFor(count), kThreadsPerBlock>>>(
        StateBuffer<Scalar>().data(), count, result.data());
    SPARSEQ_CUDA_CHECK(cudaGetLastError());
    unsigned long long host_result = 0ULL;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&host_result, result.data(),
                                  sizeof(host_result), cudaMemcpyDeviceToHost));
    return host_result;
  }

  template <typename Scalar>
  [[nodiscard]] std::complex<double> AmplitudeTyped(
      std::uint64_t index) const {
    const auto& state = StateBuffer<Scalar>();
    if (!sparse_mode_) {
      DeviceComplex<Scalar> value{};
      SPARSEQ_CUDA_CHECK(cudaMemcpy(&value, state.data() + index, sizeof(value),
                                    cudaMemcpyDeviceToHost));
      return ConvertComplex(value);
    }
    const std::uint64_t logical = index / block_size_;
    const std::uint64_t local = index - logical * block_size_;
    std::int64_t slot = -1;
    SignedUnitCode phase = SignedUnitCode::kOne;
    if (HasPendingMetadataProgram()) {
      std::vector<std::uint64_t> active(
          CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
      std::vector<SignedUnitCode> phases(
          CheckedElementCount(active_blocks_, sizeof(SignedUnitCode)));
      if (!active.empty()) {
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            active.data(), active_logical_.data(),
            active.size() * sizeof(active[0]), cudaMemcpyDeviceToHost));
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            phases.data(), block_phases_.data(),
            phases.size() * sizeof(phases[0]), cudaMemcpyDeviceToHost));
      }
      for (std::size_t candidate = 0U; candidate < active.size();
           ++candidate) {
        std::uint64_t transformed_logical = active[candidate];
        SignedUnitCode transformed_phase = phases[candidate];
        ApplyPendingMetadataProgram(transformed_logical,
                                    transformed_phase);
        if (transformed_logical == logical) {
          slot = static_cast<std::int64_t>(candidate);
          phase = transformed_phase;
          break;
        }
      }
    } else if (UsesSortedSparseInverse()) {
      if (directory_valid_ || directory_.size() != 0U) {
        throw std::logic_error(
            "active-ID planner retained a dense directory");
      }
      if (!sorted_sparse_inverse_generation_.has_value() ||
          *sorted_sparse_inverse_generation_ != sparse_generation_ ||
          sorted_sparse_inverse_.size() != active_blocks_ ||
          sorted_sparse_inverse_.logical_block_count() != logical_blocks_) {
        throw std::logic_error(
            "CUDA point lookup observed a stale sparse inverse");
      }
      const std::uint64_t physical =
          sorted_sparse_inverse_.Lookup(logical);
      if (physical != CudaSortedSparseInverseIndex::kMissingSlot) {
        if (physical >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::int64_t>::max())) {
          throw std::overflow_error(
              "CUDA sparse physical slot exceeds int64_t");
        }
        slot = static_cast<std::int64_t>(physical);
      }
    } else if (directory_valid_) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(&slot, directory_.data() + logical,
                                    sizeof(slot), cudaMemcpyDeviceToHost));
    } else {
      std::vector<std::uint64_t> active(
          CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
      if (!active.empty()) {
        SPARSEQ_CUDA_CHECK(cudaMemcpy(
            active.data(), active_logical_.data(),
            active.size() * sizeof(active[0]), cudaMemcpyDeviceToHost));
      }
      const auto found = std::find(active.begin(), active.end(), logical);
      if (found != active.end()) {
        slot = static_cast<std::int64_t>(
            std::distance(active.begin(), found));
      }
    }
    if (slot < 0) {
      return {0.0, 0.0};
    }
    DeviceComplex<Scalar> value{};
    const std::uint64_t offset =
        static_cast<std::uint64_t>(slot) * block_size_ + local;
    SPARSEQ_CUDA_CHECK(cudaMemcpy(&value, state.data() + offset, sizeof(value),
                                  cudaMemcpyDeviceToHost));
    if (!HasPendingMetadataProgram()) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          &phase, block_phases_.data() + static_cast<std::uint64_t>(slot),
          sizeof(phase), cudaMemcpyDeviceToHost));
    }
    return ConvertComplex(ApplySignedUnit(value, phase));
  }

  template <typename Scalar>
  [[nodiscard]] std::vector<std::complex<double>> ExportTyped() const {
    std::vector<std::complex<double>> output(
        CheckedElementCount(state_size_, sizeof(std::complex<double>)),
        {0.0, 0.0});
    const auto& state = StateBuffer<Scalar>();
    if (!sparse_mode_) {
      std::vector<DeviceComplex<Scalar>> host(state.size());
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          host.data(), state.data(), host.size() * sizeof(host[0]),
          cudaMemcpyDeviceToHost));
      for (std::size_t index = 0U; index < host.size(); ++index) {
        output[index] = ConvertComplex(host[index]);
      }
      return output;
    }

    std::vector<std::uint64_t> logical(
        CheckedElementCount(active_blocks_, sizeof(std::uint64_t)));
    std::vector<SignedUnitCode> phases(
        CheckedElementCount(active_blocks_, sizeof(SignedUnitCode)));
    std::vector<DeviceComplex<Scalar>> packed(state.size());
    if (active_blocks_ != 0U) {
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          logical.data(), active_logical_.data(),
          logical.size() * sizeof(logical[0]), cudaMemcpyDeviceToHost));
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          packed.data(), state.data(), packed.size() * sizeof(packed[0]),
          cudaMemcpyDeviceToHost));
      SPARSEQ_CUDA_CHECK(cudaMemcpy(
          phases.data(), block_phases_.data(),
          phases.size() * sizeof(phases[0]), cudaMemcpyDeviceToHost));
    }
    for (std::uint64_t slot = 0U; slot < active_blocks_; ++slot) {
      std::uint64_t transformed_logical =
          logical[static_cast<std::size_t>(slot)];
      SignedUnitCode transformed_phase =
          phases[static_cast<std::size_t>(slot)];
      ApplyPendingMetadataProgram(transformed_logical,
                                  transformed_phase);
      const std::uint64_t output_base =
          transformed_logical * block_size_;
      const std::uint64_t input_base = slot * block_size_;
      for (std::uint64_t local = 0U; local < block_size_; ++local) {
        output[static_cast<std::size_t>(output_base + local)] = ConvertComplex(
            ApplySignedUnit(
                packed[static_cast<std::size_t>(input_base + local)],
                transformed_phase));
      }
    }
    return output;
  }

  [[nodiscard]] std::uint64_t CurrentAllocatedBytes() const {
    const std::uint64_t state_bytes = config_.precision == Precision::kFp32
                                          ? state32_.bytes()
                                          : state64_.bytes();
    const std::uint64_t host_program_bytes = CheckedMultiply(
        static_cast<std::uint64_t>(pending_monomial_actions_.capacity()),
        sizeof(DeviceBlockMonomialAction));
    const std::uint64_t affine_program_bytes =
        pending_affine_phase_program_.has_value()
            ? sizeof(PendingAffinePhaseProgram)
            : 0U;
    std::uint64_t total = state_bytes;
    for (const std::uint64_t bytes : {
             directory_.bytes(), active_logical_.bytes(),
             sorted_sparse_inverse_.allocated_bytes(), block_phases_.bytes(),
             gate_controls_scratch_.bytes(),
             processed_nonzero_scratch_.bytes(),
             post_gate_nonzero_scratch_.bytes(),
             structural_audit_scratch_.bytes(),
             active_orbit_scratch_.bytes(),
             compaction_metadata_scratch_.bytes(),
             compaction_cub_scratch_.bytes(), host_program_bytes,
             affine_program_bytes}) {
      total = CheckedAdd(total, bytes);
    }
    return total;
  }

  void TrackPeakWithTemporary(std::uint64_t temporary_bytes) {
    stats_.peak_allocated_bytes = std::max(
        stats_.peak_allocated_bytes,
        CheckedAdd(CurrentAllocatedBytes(), temporary_bytes));
  }

  void TrackPeakWithInverseBuild(
      std::uint64_t caller_temporary_bytes,
      const CudaSortedSparseInverseIndex& candidate) {
    TrackPeakWithTemporary(CheckedAdd(
        caller_temporary_bytes, candidate.build_peak_allocated_bytes()));
  }

  BackendConfig config_;
  TinyZeroEstimator zero_estimator_;
  bool sparse_mode_{false};
  bool initialized_{false};
  bool poisoned_{false};
  bool gate_semantics_published_{false};
  std::uint32_t num_qubits_{0U};
  std::uint32_t block_bits_{0U};
  std::uint64_t state_size_{0U};
  std::uint64_t block_size_{1U};
  std::uint64_t logical_blocks_{0U};
  std::uint64_t active_blocks_{0U};
  std::uint64_t current_candidate_blocks_{0U};
  std::uint64_t input_active_blocks_for_gate_{0U};
  std::uint64_t current_structural_zero_decisions_{0U};
  std::uint64_t current_structural_false_zero_events_{0U};
  std::uint64_t current_sparse_inverse_radix_sort_builds_{0U};
  std::uint64_t current_sparse_inverse_sorted_validation_builds_{0U};
  std::uint64_t current_external_all_active_direct_commits_{0U};
  std::uint64_t current_external_diagonal_support_fast_path_commits_{0U};
  bool inject_structural_zero_misclassification_{false};
  StateFiniteness state_finiteness_{StateFiniteness::kUnknown};
  DeviceBuffer<DeviceComplex<float>> state32_;
  DeviceBuffer<DeviceComplex<double>> state64_;
  DeviceBuffer<std::int64_t> directory_;
  DeviceBuffer<std::uint64_t> active_logical_;
  DeviceBuffer<SignedUnitCode> block_phases_;
  DeviceBuffer<DeviceControl> gate_controls_scratch_;
  DeviceBuffer<unsigned long long> processed_nonzero_scratch_;
  DeviceBuffer<unsigned long long> post_gate_nonzero_scratch_;
  DeviceBuffer<unsigned long long> structural_audit_scratch_;
  // One raw O(A) allocation serves either one-target DeviceOrbit or
  // two-target DeviceOrbit4 records. cudaMalloc alignment is sufficient for
  // both views, and the larger record size bounds both uses.
  DeviceBuffer<std::byte> active_orbit_scratch_;
  // Five equal uint64_t segments back the deterministic planner compaction:
  // sequence indices, sorted logical IDs, sorted indices, exact-active flags,
  // and exclusive-scan offsets.  Capacity grows transactionally and is
  // retained only after the corresponding gate publishes successfully.
  DeviceBuffer<std::uint64_t> compaction_metadata_scratch_;
  // CUB radix-sort and exclusive-scan never overlap, so one byte-addressed
  // high-water buffer serves both.  Growth follows the same transactional
  // publication rule as the metadata workspace above.
  DeviceBuffer<std::byte> compaction_cub_scratch_;
  std::optional<CudaTimer> gate_timer_;
  CudaSortedSparseInverseIndex sorted_sparse_inverse_;
  bool has_deferred_block_phases_{false};
  bool directory_valid_{false};
  std::uint64_t sparse_generation_{0U};
  std::optional<std::uint64_t> sorted_sparse_inverse_generation_;
  std::uint64_t directory_materializations_{0U};
  std::uint64_t phase_materializations_{0U};
  std::uint64_t finiteness_scans_{0U};
  std::uint64_t metadata_epoch_depth_{0U};
  std::uint64_t deferred_boundary_commits_{0U};
  std::vector<DeviceBlockMonomialAction> pending_monomial_actions_;
  std::optional<PendingAffinePhaseProgram> pending_affine_phase_program_;
  BackendStats stats_;
};

CudaBackend::CudaBackend(BackendConfig config, bool sparse_mode)
    : impl_(std::make_unique<Impl>(config, sparse_mode)) {}

CudaBackend::~CudaBackend() = default;
CudaBackend::CudaBackend(CudaBackend&&) noexcept = default;
CudaBackend& CudaBackend::operator=(CudaBackend&&) noexcept = default;

void CudaBackend::SetAllocationFailureCountdownForTesting(
    std::int64_t allocations_before_failure) {
  if (allocations_before_failure < -1) {
    throw std::invalid_argument(
        "allocation failure countdown must be -1 or nonnegative");
  }
  allocation_failure_countdown.store(allocations_before_failure,
                                     std::memory_order_relaxed);
}

void CudaBackend::SetPostPublicationFailureForTesting(bool enabled) {
  post_publication_failure_for_testing.store(enabled,
                                             std::memory_order_relaxed);
}

void CudaBackend::SetStructuralZeroMisclassificationForTesting(bool enabled) {
  structural_zero_misclassification_for_testing.store(
      enabled, std::memory_order_relaxed);
}

std::vector<std::uint64_t>
CudaBackend::ExportPhysicalLogicalIdsForTesting() const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA backend has no physical sparse layout");
  }
  return impl_->ExportPhysicalLogicalIdsForTesting();
}

std::uint64_t CudaBackend::DenseDirectoryBytesForTesting() const {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA backend has no sparse directory");
  }
  return impl_->DenseDirectoryBytesForTesting();
}

bool CudaBackend::has_finite_state_certificate() const noexcept {
  return impl_ != nullptr && impl_->has_finite_state_certificate();
}

void CudaBackend::ClearFiniteStateCertificateForCalibration() {
  if (impl_ == nullptr) {
    throw std::logic_error(
        "moved-from CUDA backend has no finiteness certificate");
  }
  impl_->ClearFiniteStateCertificateForCalibration();
}

std::string_view CudaBackend::name() const noexcept {
  return impl_ != nullptr ? impl_->name() : std::string_view{"moved_cuda"};
}

Precision CudaBackend::precision() const noexcept {
  return impl_ != nullptr ? impl_->precision() : Precision::kFp64;
}

std::uint32_t CudaBackend::num_qubits() const noexcept {
  return impl_ != nullptr ? impl_->num_qubits() : 0U;
}

void CudaBackend::Initialize(std::uint32_t num_qubits) {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  impl_->Initialize(num_qubits);
}

void CudaBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  impl_->ImportState(state);
}

void CudaBackend::ApplyGate(const Gate& gate) {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  impl_->ApplyGate(gate);
}

void CudaBackend::Finalize() {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  impl_->Finalize();
}

std::complex<double> CudaBackend::Amplitude(std::uint64_t index) const {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  return impl_->Amplitude(index);
}

std::vector<std::complex<double>> CudaBackend::ExportState() const {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  return impl_->ExportState();
}

std::vector<std::uint64_t> CudaBackend::Sample(std::size_t count,
                                               std::uint64_t seed) const {
  if (impl_ == nullptr) {
    throw std::logic_error("cannot use a moved-from CUDA backend");
  }
  return impl_->Sample(count, seed);
}

const BackendStats& CudaBackend::stats() const noexcept {
  static const BackendStats kMovedFromStats{};
  return impl_ != nullptr ? impl_->stats() : kMovedFromStats;
}

}  // namespace sparseq
