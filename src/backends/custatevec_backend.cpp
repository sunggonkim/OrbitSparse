#include "sparseq/custatevec_backend.hpp"

#include <cuComplex.h>
#include <cuda_runtime_api.h>
#include <custatevec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparseq {

namespace {

constexpr std::string_view kBackendName = "dense_cuquantum";
constexpr std::uint32_t kMaximumSupportedQubits = 62U;

[[noreturn]] void ThrowCudaError(cudaError_t status,
                                 std::string_view operation) {
  throw std::runtime_error(std::string(operation) + " failed: " +
                           cudaGetErrorName(status) + " (" +
                           cudaGetErrorString(status) + ')');
}

void CheckCuda(cudaError_t status, std::string_view operation) {
  if (status != cudaSuccess) {
    ThrowCudaError(status, operation);
  }
}

[[noreturn]] void ThrowCuStateVecError(custatevecStatus_t status,
                                       std::string_view operation) {
  throw std::runtime_error(std::string(operation) + " failed: " +
                           custatevecGetErrorName(status) + " (" +
                           custatevecGetErrorString(status) + ')');
}

void CheckCuStateVec(custatevecStatus_t status,
                     std::string_view operation) {
  if (status != CUSTATEVEC_STATUS_SUCCESS) {
    ThrowCuStateVecError(status, operation);
  }
}

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept { Swap(other); }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      DeviceBuffer old;
      old.Swap(*this);
      Swap(other);
    }
    return *this;
  }

  void Allocate(std::size_t bytes) {
    DeviceBuffer next;
    if (bytes != 0U) {
      void* pointer = nullptr;
      CheckCuda(cudaMalloc(&pointer, bytes), "cudaMalloc");
      next.pointer_ = pointer;
      next.bytes_ = bytes;
    }
    Swap(next);
  }

  void Reset() noexcept {
    if (pointer_ != nullptr) {
      static_cast<void>(cudaFree(pointer_));
    }
    pointer_ = nullptr;
    bytes_ = 0U;
  }

  void Swap(DeviceBuffer& other) noexcept {
    std::swap(pointer_, other.pointer_);
    std::swap(bytes_, other.bytes_);
  }

  [[nodiscard]] void* data() noexcept { return pointer_; }
  [[nodiscard]] const void* data() const noexcept { return pointer_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

 private:
  void* pointer_{nullptr};
  std::size_t bytes_{0U};
};

struct StateGeometry {
  std::uint64_t amplitudes{};
  std::size_t bytes{};
};

[[nodiscard]] StateGeometry CheckedStateGeometry(std::uint32_t num_qubits,
                                                 Precision precision) {
  if (num_qubits > kMaximumSupportedQubits) {
    throw std::invalid_argument(
        "CuStateVecBackend requires num_qubits to be less than 63");
  }
  const std::uint64_t amplitudes = std::uint64_t{1} << num_qubits;
  const std::size_t element_bytes =
      precision == Precision::kFp32 ? sizeof(cuFloatComplex)
                                    : sizeof(cuDoubleComplex);
  if (amplitudes >
      static_cast<std::uint64_t>(
          std::numeric_limits<std::size_t>::max() / element_bytes)) {
    throw std::length_error(
        "cuStateVec dense state byte size is not representable");
  }
  return {
      amplitudes,
      static_cast<std::size_t>(amplitudes) * element_bytes,
  };
}

[[nodiscard]] std::int32_t CheckedIndexBit(std::uint32_t bit) {
  if (bit >
      static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::length_error("cuStateVec index bit exceeds int32_t");
  }
  return static_cast<std::int32_t>(bit);
}

[[nodiscard]] std::uint64_t CheckedAllocatedBytes(
    const DeviceBuffer& state, const DeviceBuffer& workspace) {
  const std::uint64_t state_bytes =
      static_cast<std::uint64_t>(state.bytes());
  const std::uint64_t workspace_bytes =
      static_cast<std::uint64_t>(workspace.bytes());
  if (state_bytes >
      std::numeric_limits<std::uint64_t>::max() - workspace_bytes) {
    throw std::overflow_error("cuStateVec allocated-byte counter overflow");
  }
  return state_bytes + workspace_bytes;
}

}  // namespace

std::string CuStateVecLibraryVersion::ToString() const {
  return std::to_string(major) + "." + std::to_string(minor) + "." +
         std::to_string(patch);
}

class CuStateVecBackend::Impl {
 public:
  explicit Impl(BackendConfig config) : config_(config) {
    if (config_.precision != Precision::kFp32 &&
        config_.precision != Precision::kFp64) {
      throw std::invalid_argument(
          "CuStateVecBackend received an invalid precision");
    }
    stats_.backend_name = kBackendName;
    stats_.structural_zero_authority =
        StructuralZeroAuthority::kNotApplicable;
    stats_.gate_traces.reserve(config_.gate_trace_reserve);
    targets_.reserve(2U);
    try {
      CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                "cudaStreamCreateWithFlags");
      CheckCuStateVec(custatevecCreate(&handle_), "custatevecCreate");
      CheckCuStateVec(custatevecSetStream(handle_, stream_),
                      "custatevecSetStream");
      CheckCuStateVec(
          custatevecSetMathMode(
              handle_,
              CUSTATEVEC_MATH_MODE_DISALLOW_FP32_EMULATED_BF16X9),
          "custatevecSetMathMode");
      CheckCuda(cudaEventCreate(&start_event_), "cudaEventCreate(start)");
      CheckCuda(cudaEventCreate(&stop_event_), "cudaEventCreate(stop)");
    } catch (...) {
      ReleaseResources();
      throw;
    }
  }

  ~Impl() { ReleaseResources(); }

  [[nodiscard]] std::string_view name() const noexcept {
    return kBackendName;
  }

  [[nodiscard]] Precision precision() const noexcept {
    return config_.precision;
  }

  [[nodiscard]] std::uint32_t num_qubits() const noexcept {
    return initialized_ ? num_qubits_ : 0U;
  }

  void Initialize(std::uint32_t num_qubits) {
    const StateGeometry geometry =
        CheckedStateGeometry(num_qubits, config_.precision);
    controls_.reserve(num_qubits);
    control_values_.reserve(num_qubits);
    if (stats_.gate_traces.capacity() < config_.gate_trace_reserve) {
      stats_.gate_traces.reserve(config_.gate_trace_reserve);
    }

    DeviceBuffer next_state;
    next_state.Allocate(geometry.bytes);
    CheckCuda(cudaMemsetAsync(next_state.data(), 0, next_state.bytes(),
                              stream_),
              "cudaMemsetAsync(initial state)");
    if (config_.precision == Precision::kFp32) {
      const cuFloatComplex one = make_cuFloatComplex(1.0F, 0.0F);
      CheckCuda(cudaMemcpyAsync(next_state.data(), &one, sizeof(one),
                                cudaMemcpyHostToDevice, stream_),
                "cudaMemcpyAsync(initial fp32 amplitude)");
    } else {
      const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
      CheckCuda(cudaMemcpyAsync(next_state.data(), &one, sizeof(one),
                                cudaMemcpyHostToDevice, stream_),
                "cudaMemcpyAsync(initial fp64 amplitude)");
    }
    CheckCuda(cudaStreamSynchronize(stream_),
              "cudaStreamSynchronize(initial state)");

    state_.Swap(next_state);
    num_qubits_ = num_qubits;
    state_size_ = geometry.amplitudes;
    initialized_ = true;
    poisoned_ = false;
    ResetStats();
    UpdatePeakAllocatedBytes();
  }

  void ImportState(std::span<const std::complex<double>> state) {
    RequireInitialized();
    if (state.size() != static_cast<std::size_t>(state_size_)) {
      throw std::invalid_argument(
          "imported state size must equal 2^num_qubits amplitudes");
    }

    DeviceBuffer next_state;
    next_state.Allocate(state_.bytes());
    if (config_.precision == Precision::kFp32) {
      std::vector<cuFloatComplex> staging(state.size());
      for (std::size_t index = 0U; index < state.size(); ++index) {
        staging[index] = make_cuFloatComplex(
            static_cast<float>(state[index].real()),
            static_cast<float>(state[index].imag()));
      }
      CheckCuda(cudaMemcpyAsync(next_state.data(), staging.data(),
                                next_state.bytes(), cudaMemcpyHostToDevice,
                                stream_),
                "cudaMemcpyAsync(import fp32 state)");
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(import fp32 state)");
    } else {
      std::vector<cuDoubleComplex> staging(state.size());
      for (std::size_t index = 0U; index < state.size(); ++index) {
        staging[index] =
            make_cuDoubleComplex(state[index].real(), state[index].imag());
      }
      CheckCuda(cudaMemcpyAsync(next_state.data(), staging.data(),
                                next_state.bytes(), cudaMemcpyHostToDevice,
                                stream_),
                "cudaMemcpyAsync(import fp64 state)");
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(import fp64 state)");
    }

    state_.Swap(next_state);
    poisoned_ = false;
    ResetStats();
    UpdatePeakAllocatedBytes();
  }

  void ApplyGate(const Gate& gate) {
    RequireInitialized();
    RequireUsable();
    gate.Validate(num_qubits_);
    if (stats_.gates_applied ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("cuStateVec gate counter overflow");
    }
    if (config_.trace_nonzero_amplitudes &&
        state_size_ > config_.max_export_amplitudes) {
      throw std::length_error(
          "cuStateVec nonzero trace exceeds max_export_amplitudes");
    }

    PrepareGateTraceAppend(stats_);
    GateTrace trace;
    trace.gate_index = stats_.gate_traces.size();
    trace.gate_name = gate.name;
    trace.candidate_orbits = state_size_ >> gate.targets.size();
    trace.eligible_orbits =
        state_size_ >> (gate.targets.size() + gate.controls.size());
    const std::uint32_t effective_block_bits =
        std::min(config_.block_bits, num_qubits_);
    const std::uint64_t logical_blocks =
        std::uint64_t{1} << (num_qubits_ - effective_block_bits);
    trace.input_active_blocks = logical_blocks;
    trace.active_blocks = logical_blocks;
    trace.support_proof = SupportProofKind::kNone;
    trace.data_motion = DataMotionKind::kDensePayloadKernel;
    trace.structural_zero_authority =
        StructuralZeroAuthority::kNotApplicable;

    targets_.clear();
    for (const std::uint32_t target : gate.targets) {
      targets_.push_back(CheckedIndexBit(target));
    }
    controls_.clear();
    control_values_.clear();
    for (const Control& control : gate.controls) {
      controls_.push_back(CheckedIndexBit(control.qubit));
      control_values_.push_back(control.value ? 1 : 0);
    }

    bool operation_may_have_mutated_state = false;
    try {
      std::size_t required_workspace = 0U;
      if (config_.precision == Precision::kFp32) {
        std::array<cuFloatComplex, 16U> matrix{};
        for (std::size_t index = 0U; index < gate.matrix.size(); ++index) {
          matrix[index] = make_cuFloatComplex(
              static_cast<float>(gate.matrix[index].real()),
              static_cast<float>(gate.matrix[index].imag()));
        }
        QueryWorkspace(matrix.data(), CUDA_C_32F,
                       CUSTATEVEC_COMPUTE_32F, gate, required_workspace);
        EnsureWorkspace(required_workspace);
        CheckCuda(cudaEventRecord(start_event_, stream_),
                  "cudaEventRecord(cuStateVec start)");
        operation_may_have_mutated_state = true;
        CheckCuStateVec(
            custatevecApplyMatrix(
                handle_, state_.data(), CUDA_C_32F, num_qubits_,
                matrix.data(), CUDA_C_32F, CUSTATEVEC_MATRIX_LAYOUT_ROW, 0,
                targets_.data(),
                static_cast<std::uint32_t>(targets_.size()),
                controls_.empty() ? nullptr : controls_.data(),
                control_values_.empty() ? nullptr : control_values_.data(),
                static_cast<std::uint32_t>(controls_.size()),
                CUSTATEVEC_COMPUTE_32F, workspace_.data(),
                workspace_.bytes()),
            "custatevecApplyMatrix(fp32)");
      } else {
        std::array<cuDoubleComplex, 16U> matrix{};
        for (std::size_t index = 0U; index < gate.matrix.size(); ++index) {
          matrix[index] = make_cuDoubleComplex(gate.matrix[index].real(),
                                               gate.matrix[index].imag());
        }
        QueryWorkspace(matrix.data(), CUDA_C_64F,
                       CUSTATEVEC_COMPUTE_64F, gate, required_workspace);
        EnsureWorkspace(required_workspace);
        CheckCuda(cudaEventRecord(start_event_, stream_),
                  "cudaEventRecord(cuStateVec start)");
        operation_may_have_mutated_state = true;
        CheckCuStateVec(
            custatevecApplyMatrix(
                handle_, state_.data(), CUDA_C_64F, num_qubits_,
                matrix.data(), CUDA_C_64F, CUSTATEVEC_MATRIX_LAYOUT_ROW, 0,
                targets_.data(),
                static_cast<std::uint32_t>(targets_.size()),
                controls_.empty() ? nullptr : controls_.data(),
                control_values_.empty() ? nullptr : control_values_.data(),
                static_cast<std::uint32_t>(controls_.size()),
                CUSTATEVEC_COMPUTE_64F, workspace_.data(),
                workspace_.bytes()),
            "custatevecApplyMatrix(fp64)");
      }

      CheckCuda(cudaEventRecord(stop_event_, stream_),
                "cudaEventRecord(cuStateVec stop)");
      CheckCuda(cudaEventSynchronize(stop_event_),
                "cudaEventSynchronize(cuStateVec stop)");
      float elapsed_ms = 0.0F;
      CheckCuda(cudaEventElapsedTime(&elapsed_ms, start_event_, stop_event_),
                "cudaEventElapsedTime(cuStateVec)");
      trace.elapsed_ns = static_cast<double>(elapsed_ms) * 1.0e6;
      if (config_.trace_nonzero_amplitudes) {
        trace.nonzero_amplitudes = CountExactNonzero();
      }
      trace.allocated_bytes = AllocatedBytes();
      stats_.total_elapsed_ns += trace.elapsed_ns;
      ++stats_.gates_applied;
      stats_.gate_traces.push_back(std::move(trace));
      UpdatePeakAllocatedBytes();
      operation_may_have_mutated_state = false;
    } catch (...) {
      if (operation_may_have_mutated_state) {
        poisoned_ = true;
      }
      throw;
    }
  }

  void Finalize() {
    RequireInitialized();
    RequireUsable();
    try {
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(cuStateVec finalize)");
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

  [[nodiscard]] std::complex<double> Amplitude(
      std::uint64_t index) const {
    RequireInitialized();
    RequireUsable();
    if (index >= state_size_) {
      throw std::out_of_range("amplitude index is outside the state vector");
    }
    if (config_.precision == Precision::kFp32) {
      cuFloatComplex value{};
      const auto* source =
          static_cast<const cuFloatComplex*>(state_.data()) + index;
      CheckCuda(cudaMemcpyAsync(&value, source, sizeof(value),
                                cudaMemcpyDeviceToHost, stream_),
                "cudaMemcpyAsync(fp32 amplitude)");
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(fp32 amplitude)");
      return {static_cast<double>(cuCrealf(value)),
              static_cast<double>(cuCimagf(value))};
    }
    cuDoubleComplex value{};
    const auto* source =
        static_cast<const cuDoubleComplex*>(state_.data()) + index;
    CheckCuda(cudaMemcpyAsync(&value, source, sizeof(value),
                              cudaMemcpyDeviceToHost, stream_),
              "cudaMemcpyAsync(fp64 amplitude)");
    CheckCuda(cudaStreamSynchronize(stream_),
              "cudaStreamSynchronize(fp64 amplitude)");
    return {cuCreal(value), cuCimag(value)};
  }

  [[nodiscard]] std::vector<std::complex<double>> ExportState() const {
    RequireInitialized();
    RequireUsable();
    if (state_size_ > config_.max_export_amplitudes) {
      throw std::length_error("state exceeds max_export_amplitudes");
    }
    return ExportStateUnchecked();
  }

  [[nodiscard]] std::vector<std::uint64_t> Sample(
      std::size_t count, std::uint64_t seed) const {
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
      throw std::domain_error(
          "sampling requires positive finite total weight");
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
      throw std::domain_error(
          "sampling requires positive finite total weight");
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

  [[nodiscard]] std::size_t extra_workspace_bytes() const noexcept {
    return workspace_.bytes();
  }

 private:
  void RequireInitialized() const {
    if (!initialized_) {
      throw std::logic_error(
          "cuStateVec backend has not been initialized");
    }
  }

  void RequireUsable() const {
    if (poisoned_) {
      throw std::logic_error(
          "cuStateVec backend is poisoned after an in-place gate failure; "
          "call Initialize or ImportState before reuse");
    }
  }

  void QueryWorkspace(const void* matrix, cudaDataType_t matrix_type,
                      custatevecComputeType_t compute_type,
                      const Gate& gate,
                      std::size_t& required_workspace) const {
    CheckCuStateVec(
        custatevecApplyMatrixGetWorkspaceSize(
            handle_, matrix_type, num_qubits_, matrix, matrix_type,
            CUSTATEVEC_MATRIX_LAYOUT_ROW, 0,
            static_cast<std::uint32_t>(gate.targets.size()),
            static_cast<std::uint32_t>(gate.controls.size()), compute_type,
            &required_workspace),
        "custatevecApplyMatrixGetWorkspaceSize");
  }

  void EnsureWorkspace(std::size_t required_workspace) {
    if (required_workspace <= workspace_.bytes()) {
      return;
    }
    DeviceBuffer next_workspace;
    next_workspace.Allocate(required_workspace);
    workspace_.Swap(next_workspace);
    UpdatePeakAllocatedBytes();
  }

  [[nodiscard]] std::uint64_t AllocatedBytes() const {
    return CheckedAllocatedBytes(state_, workspace_);
  }

  void UpdatePeakAllocatedBytes() {
    stats_.peak_allocated_bytes =
        std::max(stats_.peak_allocated_bytes, AllocatedBytes());
  }

  void ResetStats() {
    stats_.backend_name = kBackendName;
    stats_.gates_applied = 0U;
    stats_.representation_conversions = 0U;
    stats_.peak_allocated_bytes = 0U;
    stats_.finalization_actions = 0U;
    stats_.finalization_metadata_bytes_read = 0U;
    stats_.finalization_metadata_bytes_written = 0U;
    stats_.total_elapsed_ns = 0.0;
    stats_.finalization_elapsed_ns = 0.0;
    stats_.structural_zero_authority =
        StructuralZeroAuthority::kNotApplicable;
    stats_.structural_zero_decisions = 0U;
    stats_.structural_false_zero_events = 0U;
    stats_.gate_traces.clear();
  }

  [[nodiscard]] std::vector<std::complex<double>>
  ExportStateUnchecked() const {
    std::vector<std::complex<double>> result(
        static_cast<std::size_t>(state_size_));
    if (config_.precision == Precision::kFp32) {
      std::vector<cuFloatComplex> staging(result.size());
      CheckCuda(cudaMemcpyAsync(staging.data(), state_.data(),
                                state_.bytes(), cudaMemcpyDeviceToHost,
                                stream_),
                "cudaMemcpyAsync(export fp32 state)");
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(export fp32 state)");
      for (std::size_t index = 0U; index < result.size(); ++index) {
        result[index] = {
            static_cast<double>(cuCrealf(staging[index])),
            static_cast<double>(cuCimagf(staging[index])),
        };
      }
    } else {
      std::vector<cuDoubleComplex> staging(result.size());
      CheckCuda(cudaMemcpyAsync(staging.data(), state_.data(),
                                state_.bytes(), cudaMemcpyDeviceToHost,
                                stream_),
                "cudaMemcpyAsync(export fp64 state)");
      CheckCuda(cudaStreamSynchronize(stream_),
                "cudaStreamSynchronize(export fp64 state)");
      for (std::size_t index = 0U; index < result.size(); ++index) {
        result[index] = {
            cuCreal(staging[index]),
            cuCimag(staging[index]),
        };
      }
    }
    return result;
  }

  [[nodiscard]] std::uint64_t CountExactNonzero() const {
    const std::vector<std::complex<double>> state = ExportStateUnchecked();
    std::uint64_t count = 0U;
    for (const std::complex<double> amplitude : state) {
      if (amplitude.real() != 0.0 || amplitude.imag() != 0.0) {
        ++count;
      }
    }
    return count;
  }

  void ReleaseResources() noexcept {
    if (stream_ != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream_));
    }
    if (handle_ != nullptr) {
      static_cast<void>(custatevecDestroy(handle_));
      handle_ = nullptr;
    }
    workspace_.Reset();
    state_.Reset();
    if (stop_event_ != nullptr) {
      static_cast<void>(cudaEventDestroy(stop_event_));
      stop_event_ = nullptr;
    }
    if (start_event_ != nullptr) {
      static_cast<void>(cudaEventDestroy(start_event_));
      start_event_ = nullptr;
    }
    if (stream_ != nullptr) {
      static_cast<void>(cudaStreamDestroy(stream_));
      stream_ = nullptr;
    }
    initialized_ = false;
    poisoned_ = false;
  }

  BackendConfig config_;
  custatevecHandle_t handle_{nullptr};
  cudaStream_t stream_{nullptr};
  cudaEvent_t start_event_{nullptr};
  cudaEvent_t stop_event_{nullptr};
  DeviceBuffer state_;
  DeviceBuffer workspace_;
  std::vector<std::int32_t> targets_;
  std::vector<std::int32_t> controls_;
  std::vector<std::int32_t> control_values_;
  std::uint32_t num_qubits_{0U};
  std::uint64_t state_size_{0U};
  bool initialized_{false};
  bool poisoned_{false};
  BackendStats stats_;
};

CuStateVecBackend::CuStateVecBackend(BackendConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

CuStateVecBackend::~CuStateVecBackend() = default;

CuStateVecBackend::CuStateVecBackend(CuStateVecBackend&&) noexcept = default;

CuStateVecBackend& CuStateVecBackend::operator=(
    CuStateVecBackend&&) noexcept = default;

CuStateVecLibraryVersion CuStateVecBackend::LibraryVersion() {
  CuStateVecLibraryVersion version;
  CheckCuStateVec(custatevecGetProperty(MAJOR_VERSION, &version.major),
                  "custatevecGetProperty(MAJOR_VERSION)");
  CheckCuStateVec(custatevecGetProperty(MINOR_VERSION, &version.minor),
                  "custatevecGetProperty(MINOR_VERSION)");
  CheckCuStateVec(custatevecGetProperty(PATCH_LEVEL, &version.patch),
                  "custatevecGetProperty(PATCH_LEVEL)");
  return version;
}

std::string_view CuStateVecBackend::name() const noexcept {
  return impl_ == nullptr ? kBackendName : impl_->name();
}

Precision CuStateVecBackend::precision() const noexcept {
  return impl_ == nullptr ? Precision::kFp64 : impl_->precision();
}

std::uint32_t CuStateVecBackend::num_qubits() const noexcept {
  return impl_ == nullptr ? 0U : impl_->num_qubits();
}

void CuStateVecBackend::Initialize(std::uint32_t num_qubits) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  impl_->Initialize(num_qubits);
}

void CuStateVecBackend::ImportState(
    std::span<const std::complex<double>> state) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  impl_->ImportState(state);
}

void CuStateVecBackend::ApplyGate(const Gate& gate) {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  impl_->ApplyGate(gate);
}

void CuStateVecBackend::Finalize() {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  impl_->Finalize();
}

std::complex<double> CuStateVecBackend::Amplitude(
    std::uint64_t index) const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  return impl_->Amplitude(index);
}

std::vector<std::complex<double>> CuStateVecBackend::ExportState() const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  return impl_->ExportState();
}

std::vector<std::uint64_t> CuStateVecBackend::Sample(
    std::size_t count, std::uint64_t seed) const {
  if (impl_ == nullptr) {
    throw std::logic_error("moved-from cuStateVec backend");
  }
  return impl_->Sample(count, seed);
}

const BackendStats& CuStateVecBackend::stats() const noexcept {
  if (impl_ != nullptr) {
    return impl_->stats();
  }
  static const BackendStats moved_from_stats = [] {
    BackendStats result;
    result.backend_name = kBackendName;
    result.structural_zero_authority =
        StructuralZeroAuthority::kNotApplicable;
    return result;
  }();
  return moved_from_stats;
}

std::size_t CuStateVecBackend::extra_workspace_bytes() const noexcept {
  return impl_ == nullptr ? 0U : impl_->extra_workspace_bytes();
}

}  // namespace sparseq
