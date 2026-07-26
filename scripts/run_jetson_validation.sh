#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=${SPARSEQ_BUILD_DIR:-"${repo_root}/build"}
raw_dir=${SPARSEQ_RAW_DIR:-"${repo_root}/data/raw/jetson"}
processed_dir=${SPARSEQ_PROCESSED_DIR:-"${repo_root}/data/processed/jetson"}
build_type=${SPARSEQ_BUILD_TYPE:-Release}
cuda_architectures=${SPARSEQ_CUDA_ARCHITECTURES:-110}
power_profile=${SPARSEQ_POWER_PROFILE:-auto}

if [[ "${power_profile}" == auto ]] && command -v nvpmodel >/dev/null 2>&1; then
  if detected_power_profile=$(nvpmodel -q 2>/dev/null); then
    first_line=${detected_power_profile%%$'\n'*}
    power_profile=${first_line#NV Power Mode: }
    power_profile+=";clocks=unverified"
  fi
fi
if [[ "${power_profile}" == auto ]]; then
  power_profile="unknown;clocks=unverified"
fi

cmake -S "${repo_root}" -B "${build_dir}" -G Ninja \
  -DCMAKE_BUILD_TYPE="${build_type}" \
  -DCMAKE_CUDA_ARCHITECTURES="${cuda_architectures}" \
  -DSPARSEQ_ENABLE_CUDA=ON \
  -DSPARSEQ_BUILD_TESTS=ON \
  -DSPARSEQ_BUILD_BENCHMARKS=ON
cmake --build "${build_dir}" --parallel
ctest --test-dir "${build_dir}" --output-on-failure

sanitize_build_dir="${build_dir}-cpu-sanitize"
sanitizer_flags="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake -S "${repo_root}" -B "${sanitize_build_dir}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="${sanitizer_flags}" \
  -DCMAKE_EXE_LINKER_FLAGS="${sanitizer_flags}" \
  -DSPARSEQ_ENABLE_CUDA=OFF \
  -DSPARSEQ_BUILD_TESTS=ON \
  -DSPARSEQ_BUILD_BENCHMARKS=OFF
cmake --build "${sanitize_build_dir}" --parallel
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  ctest --test-dir "${sanitize_build_dir}" --output-on-failure

if [[ ! -x "${build_dir}/test_cuda_backend" ||
      ! -x "${build_dir}/test_cuda_auto_backend" ||
      ! -x "${build_dir}/test_cuda_sorted_sparse_inverse" ||
      ! -x "${build_dir}/test_cuda_budgeted_block_sparse_backend" ||
      ! -x "${build_dir}/cuda_gate_bench" ]]; then
  echo "Jetson validation requires CUDA test and benchmark targets" >&2
  exit 1
fi
if ! command -v compute-sanitizer >/dev/null 2>&1; then
  echo "Jetson validation requires compute-sanitizer" >&2
  exit 1
fi

cuda_sanitizer_tests=(
  test_cuda_backend
  test_cuda_auto_backend
  test_cuda_sorted_sparse_inverse
  test_cuda_budgeted_block_sparse_backend
)
for optional_cuda_test in \
  test_custatevec_backend \
  test_cuda_custatevec_auto_backend \
  test_cuda_custatevec_portfolio_backend; do
  if [[ -x "${build_dir}/${optional_cuda_test}" ]]; then
    cuda_sanitizer_tests+=("${optional_cuda_test}")
  fi
done

for sanitizer_tool in memcheck initcheck racecheck synccheck; do
  for cuda_test in "${cuda_sanitizer_tests[@]}"; do
    compute-sanitizer --tool "${sanitizer_tool}" --error-exitcode=99 \
      "${build_dir}/${cuda_test}"
  done
done

correctness_dir="${raw_dir}/correctness"
benchmark_dir="${raw_dir}/benchmarks"
mkdir -p "${correctness_dir}" "${benchmark_dir}" "${processed_dir}"
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
correctness_file="${correctness_dir}/correctness_${timestamp}.jsonl"
platform_profile="${repo_root}/configs/platforms/jetson-thor.json"

for qubits in 4 8 12 16 20; do
  if (( qubits <= 12 )); then
    depth=8
  else
    depth=4
  fi
  block_candidates=(1)
  if (( qubits < 8 )); then
    block_candidates+=("${qubits}")
  else
    block_candidates+=(8)
  fi
  for block_bits in "${block_candidates[@]}"; do
    for precision in fp32 fp64; do
      for seed in 41 193 769; do
        "${build_dir}/sparseq-run" \
          --builtin random --qubits "${qubits}" --depth "${depth}" \
          --seed "${seed}" --backend block_sparse_cuda \
          --precision "${precision}" --block-bits "${block_bits}" \
          --platform "${platform_profile}" --verify-each-gate \
          --trace-nonzero-amplitudes \
          --output "${correctness_file}"
      done
    done
  done
  for precision in fp32 fp64; do
    "${build_dir}/sparseq-run" \
      --builtin random --qubits "${qubits}" --depth "${depth}" \
      --seed 41 --backend dense_cuda --precision "${precision}" \
      --block-bits 1 --platform "${platform_profile}" \
      --verify-each-gate --trace-nonzero-amplitudes \
      --output "${correctness_file}"
  done
done

SPARSEQ_POWER_PROFILE="${power_profile}" \
  "${build_dir}/cpu_gate_bench" \
  --qubits 18 --warmup 10 --iterations 100 \
  > "${benchmark_dir}/cpu_gate_${timestamp}.jsonl"

SPARSEQ_POWER_PROFILE="${power_profile}" \
  "${build_dir}/cuda_gate_bench" \
  --qubits 22 --warmup 10 --iterations 100 --precision fp32 \
  > "${benchmark_dir}/cuda_gate_${timestamp}.jsonl"

python3 "${repo_root}/scripts/summarize_results.py" \
  "${benchmark_dir}/cpu_gate_${timestamp}.jsonl" \
  "${benchmark_dir}/cuda_gate_${timestamp}.jsonl" \
  --source-root "${repo_root}" \
  --output "${processed_dir}/gate_summary_${timestamp}.json"

python3 "${repo_root}/scripts/calibrate_auto.py" \
  --sparse-backend block_sparse_cuda --dense-backend dense_cuda \
  --where qubits=22 --where block_bits=12 --where gate='"x"' \
  --where target=11 --where precision='"fp32"' \
  --where certified_support_fast_path=true \
  --source-root "${repo_root}" \
  --output "${processed_dir}/auto_q22_b12_t11_fp32_${timestamp}.json" \
  "${benchmark_dir}/cuda_gate_${timestamp}.jsonl"

auto_file="${correctness_dir}/auto_cuda_${timestamp}.jsonl"
SPARSEQ_POWER_PROFILE="${power_profile}" \
  "${build_dir}/sparseq-run" \
  --circuit "${repo_root}/data/fixtures/auto-crossover-q22.json" \
  --backend auto_cuda --precision fp32 --block-bits 12 \
  --calibration \
    "${processed_dir}/auto_q22_b12_t11_fp32_${timestamp}.json" \
  --platform "${platform_profile}" --verify-each-gate \
  --output "${auto_file}"

python3 - "${auto_file}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
records = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if len(records) != 1:
    raise SystemExit("auto smoke must emit exactly one JSONL record")
record = records[0]
checks = {
    "status": record.get("status") == "PASS",
    "backend": record.get("backend") == "auto_cuda",
    "accuracy": record.get("accuracy_validated") is True
    and record.get("relative_l2", float("inf")) <= 1.0e-5
    and record.get("norm_drift", float("inf")) <= 1.0e-5
    and record.get("fidelity", 0.0) >= 0.9999,
    "conversion": record.get("representation_conversions") == 1,
    "conversion_failure": record.get("conversion_disable_events") == 0,
    "trace_preallocation": record.get("gate_trace_reserve")
    == record.get("gates_applied")
    == len(record.get("gate_traces", [])),
}
failed = [name for name, passed in checks.items() if not passed]
if failed:
    raise SystemExit("auto smoke invariant failure: " + ", ".join(failed))
PY

echo "Jetson CUDA validation passed (sm_${cuda_architectures}, ${power_profile}); raw records: ${raw_dir}; auto smoke: ${auto_file}"
