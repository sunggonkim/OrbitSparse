#!/bin/bash
# One-allocation research-prototype matrix for OrbitSparse.
#
# The job deliberately favors fast scientific feedback over claim promotion:
# it uses one four-node HBM80 allocation, runs N1/N2/N4 sequentially, writes a
# single append-only normalized JSONL checkpoint, and never resubmits itself.
# A failed/unavailable cuStateVec Ex cell falls back to the in-tree exact dense
# backend and remains HOLD.  Every emitted record is claim-ineligible.
#
# Login-node control-flow check (does not invoke module, Slurm, GPUs, or write):
#   ORBITSPARSE_DRY_RUN=1 bash jobs/perlmutter/orbitsparse_research_matrix.sbatch
#
# Manual resume after preemption (there is no automatic requeue):
#   sbatch --export=ALL,ORBITSPARSE_RESUME_DIR=/pscratch/sd/s/sgkim/Skim-orbitSparse/research-prototype-runs/research-matrix-JOBID \
#     jobs/perlmutter/orbitsparse_research_matrix.sbatch
#
#SBATCH --job-name=orbit_research_matrix
#SBATCH --account=m5320_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm80g
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@90
#SBATCH --output=/pscratch/sd/s/sgkim/Skim-orbitSparse/slurm-logs/orbit_research_matrix_%j.out
#SBATCH --error=/pscratch/sd/s/sgkim/Skim-orbitSparse/slurm-logs/orbit_research_matrix_%j.err

set -euo pipefail

readonly REPEATS=5
readonly TIMER_METRIC=gate_steady_state_ms

emit_dry_run() {
  local topology nodes ranks qubits regime fixture block_bits repeat order
  jq -cn \
    --argjson repeats "${REPEATS}" --arg timer_metric "${TIMER_METRIC}" \
    '{record_type:"orbitsparse_research_dry_run_v1",allocation_nodes:4,
      sequence:["N1","N2","N4"],repeats:$repeats,
      timer_metric:$timer_metric,prototype_mode:true,claim_eligible:false}'

  for topology_spec in N1:1:4 N2:2:8 N4:4:16; do
    IFS=: read -r topology nodes ranks <<< "${topology_spec}"
    for qubits in 8 12 20; do
      jq -cn --arg topology "${topology}" --argjson nodes "${nodes}" \
        --argjson ranks "${ranks}" --argjson qubits "${qubits}" \
        '{record_type:"orbitsparse_research_dry_run_capability_v1",
          topology:$topology,node_count:$nodes,rank_count:$ranks,qubits:$qubits,
          backend:"cuStateVec Ex",phase:"before_timing",claim_eligible:false}'
    done
  done

  for topology_spec in N1:1:4 N2:2:8 N4:4:16; do
    IFS=: read -r topology nodes ranks <<< "${topology_spec}"
    for regime_spec in \
      local_support:research_prototype_local_support.00:20:8 \
      real_remote:research_prototype_real_remote.00:20:8 \
      dense_adverse:research_prototype_dense_adverse.00:20:8; do
      IFS=: read -r regime fixture qubits block_bits <<< "${regime_spec}"
      jq -cn --arg topology "${topology}" --argjson nodes "${nodes}" \
        --argjson ranks "${ranks}" --arg regime "${regime}" \
        --arg fixture "${fixture}" --argjson qubits "${qubits}" \
        --argjson block_bits "${block_bits}" \
        --argjson remote_possible "$([[ "${regime}" != real_remote || "${nodes}" -gt 1 ]] && echo true || echo false)" \
        '{record_type:"orbitsparse_research_dry_run_cell_v1",
          cell_id:($topology+"."+$regime),topology:$topology,
          node_count:$nodes,rank_count:$ranks,regime:$regime,fixture:$fixture,
          qubits:$qubits,block_bits:$block_bits,logical_blocks:4096,
          gate_count:96,occupancy_class:"small-discovery",
          correctness_companion:"one exact run per backend before timing",
          baseline_policy:"cuStateVec Ex when its matching capability and companion pass; otherwise in-tree dense HOLD",
          remote_positive_inter_node_bytes_required:($regime=="real_remote"),
          remote_timing_possible:$remote_possible,prototype_mode:true,
          timer_metric:"gate_steady_state_ms",claim_eligible:false}'
      if [[ "${regime}" == real_remote && "${nodes}" -eq 1 ]]; then
        jq -cn --arg cell_id "${topology}.${regime}" \
          '{record_type:"orbitsparse_research_dry_run_skip_v1",cell_id:$cell_id,
            status:"NOT_APPLICABLE",reason:"single_node_has_no_inter_node_transport",
            planned_pairs:0,claim_eligible:false}'
        continue
      fi
      for repeat in 1 2 3 4 5; do
        if ((repeat % 2 == 1)); then order=orbit-first; else order=baseline-first; fi
        jq -cn --arg cell_id "${topology}.${regime}" \
          --argjson repeat "${repeat}" --arg order "${order}" \
          '{record_type:"orbitsparse_research_dry_run_pair_v1",
            cell_id:$cell_id,repeat:$repeat,order:$order,
            timer_metric:"gate_steady_state_ms",claim_eligible:false}'
      done
    done
  done
}

if [[ "${ORBITSPARSE_DRY_RUN:-0}" == 1 ]]; then
  emit_dry_run
  exit 0
fi

: "${SLURM_JOB_ID:?submit this script with sbatch, or set ORBITSPARSE_DRY_RUN=1}"
: "${SLURM_JOB_NUM_NODES:?missing Slurm allocation metadata}"
if [[ "${SLURM_JOB_NUM_NODES}" -ne 4 ]]; then
  echo "ERROR: research matrix requires exactly four allocated nodes" >&2
  exit 2
fi

readonly WORKSPACE_ROOT=/pscratch/sd/s/sgkim/Skim-orbitSparse
readonly REPO_ROOT=${ORBITSPARSE_REPO_ROOT:-${WORKSPACE_ROOT}/OrbitSparse}
readonly BUILD_DIR=${ORBITSPARSE_BUILD_DIR:-${REPO_ROOT}/build/perlmutter-physical-mvp}
readonly EX_BUILD_DIR=${ORBITSPARSE_EX_BUILD_DIR:-${REPO_ROOT}/build/perlmutter-custatevec-ex-audit}
readonly CATALOG_CIRCUIT_ROOT=${REPO_ROOT}/configs/circuits/instances-v1
readonly MATRIX_CONFIG=${REPO_ROOT}/configs/experiments/research-prototype-matrix.json
readonly RUN_BASE=${WORKSPACE_ROOT}/research-prototype-runs

if [[ -n "${ORBITSPARSE_RESUME_DIR:-}" ]]; then
  case "${ORBITSPARSE_RESUME_DIR}" in
    "${RUN_BASE}"/*) ;;
    *)
      echo "ERROR: ORBITSPARSE_RESUME_DIR must be a child of ${RUN_BASE}" >&2
      exit 2
      ;;
  esac
  RUN_DIR=${ORBITSPARSE_RESUME_DIR}
else
  RUN_DIR=${RUN_BASE}/research-matrix-${SLURM_JOB_ID}
fi
readonly RUN_DIR
readonly RAW_DIR=${RUN_DIR}/raw
readonly BIN_DIR=${RUN_DIR}/bin
readonly CIRCUIT_ROOT=${RUN_DIR}/circuits
readonly RECORDS=${RUN_DIR}/records.jsonl
# Keep one launch shorter than the 90-second preemption notice so a hung Ex
# step cannot consume the checkpoint window or the rest of the allocation.
readonly RUN_TIMEOUT_SECONDS=${ORBITSPARSE_RUN_TIMEOUT_SECONDS:-60}

mkdir -p "${WORKSPACE_ROOT}/slurm-logs" "${RAW_DIR}" "${BIN_DIR}" "${CIRCUIT_ROOT}"
touch "${RECORDS}"
if [[ -s "${RECORDS}" ]] && ! jq -e . "${RECORDS}" >/dev/null; then
  echo "ERROR: resume checkpoint is not valid JSONL: ${RECORDS}" >&2
  exit 2
fi

cd "${REPO_ROOT}"
if ! jq -e '
    .record_type=="orbitsparse_research_prototype_matrix_v1" and
    .qubits==20 and .block_bits==8 and .logical_blocks==4096 and
    .repeats==5 and .timer_metric=="gate_steady_state_ms" and
    .prototype_mode==true and .claim_eligible==false' "${MATRIX_CONFIG}" >/dev/null; then
  echo "ERROR: invalid research prototype matrix config: ${MATRIX_CONFIG}" >&2
  exit 2
fi

materialize_circuit() {
  local regime=$1 destination=$2
  if [[ -s "${destination}" ]]; then return 0; fi
  jq --arg regime "${regime}" '
    def h($q): {matrix:[0.7071067811865475,0.7071067811865475,0.7071067811865475,-0.7071067811865475],name:"h",op:"h",targets:[$q]};
    def x($q): {matrix:[0,1,1,0],name:"x",op:"x",targets:[$q]};
    def z($q): {matrix:[1,0,0,-1],name:"z",op:"z",targets:[$q]};
    . as $config | .circuits[$regime] as $cell |
    (if $cell.recipe.kind=="repeated_internal_h_x_z" then
       [$cell.recipe.cycles as $cycles |
        range(0;$cycles) as $cycle |
        $cell.recipe.internal_qubits[] as $q | h($q),x($q),z($q)]
     elif $cell.recipe.kind=="external_h_round_trips" then
       [$cell.recipe.cycles as $cycles |
        range(0;$cycles) as $cycle |
        $cell.recipe.base_targets[] as $q | h($q)]
     elif $cell.recipe.kind=="external_h_density_saturation" then
       ([$cell.recipe.external_targets[] as $q | h($q)] +
        [$cell.recipe.padding_cycles as $cycles |
         range(0;$cycles) as $cycle |
         $cell.recipe.padding_internal_qubits[] as $q | h($q),x($q),z($q)])
     else error("unsupported research circuit recipe")
     end) | to_entries | map(.value + {index:.key}) as $gates |
    if ($gates|length)!=$cell.gate_count then error("research circuit gate count mismatch") else
    {catalog_id:"research-prototype-matrix-v1",family:$regime,gates:$gates,
     instance_id:$cell.fixture,num_qubits:$config.qubits,
     output_contract:{full_state:true,kind:"canonical_statevector",tolerance_fp32:1e-5,tolerance_fp64:1e-12},
     precision:$config.precision,record_type:"orbitsparse_circuit_v1",
     schema_id:"orbitsparse-circuit-ir-v1",schema_version:1,seed:$cell.seed}
    end' \
    "${MATRIX_CONFIG}" > "${destination}"
}

materialize_circuit local_support "${CIRCUIT_ROOT}/research_prototype_local_support.00.json"
materialize_circuit real_remote "${CIRCUIT_ROOT}/research_prototype_real_remote.00.json"
materialize_circuit dense_adverse "${CIRCUIT_ROOT}/research_prototype_dense_adverse.00.json"
for circuit_file in \
  "${CIRCUIT_ROOT}/research_prototype_local_support.00.json" \
  "${CIRCUIT_ROOT}/research_prototype_real_remote.00.json" \
  "${CIRCUIT_ROOT}/research_prototype_dense_adverse.00.json"; do
  if ! jq -e '
      .record_type=="orbitsparse_circuit_v1" and .num_qubits==20 and
      .precision=="fp64" and (.gates|length)==96 and
      ([.gates[].index]==[range(0;96)]) and
      all(.gates[]; (.targets|length)>=1)' "${circuit_file}" >/dev/null; then
    echo "ERROR: invalid/stale materialized research circuit: ${circuit_file}" >&2
    exit 2
  fi
done

module reset
module load cudatoolkit/12.9 gcc-native/14 cray-mpich/9.0.1
export MPICH_GPU_SUPPORT_ENABLED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1
export FI_CXI_DISABLE_HMEM_DEV_REGISTER=1
export SPARSEQ_CUSTATEVEC_MPI_LIBRARY=/opt/cray/pe/mpich/9.0.1/ofi/gnu/12.3/lib/libmpi.so
export SPARSEQ_EX_IDENTITY_WIRE_ORDERING=1
export SPARSEQ_TRANSACTIONAL_PUBLICATION=1
# Freeze the experiment against flags inherited through sbatch --export=ALL.
# This matrix measures the ordinary planner with one transaction per gate.
unset SPARSEQ_INTERNAL_EPOCH SPARSEQ_CLAIM_MODE SPARSEQ_FORCE_REMOTE_EXECUTOR
unset SPARSEQ_FORCE_DENSE_FALLBACK SPARSEQ_POWER_PROFILE
export SPARSEQ_MPI_TRANSPORT=coalesced-isend-irecv
export SPARSEQ_MPI_CHUNK_VALUES=64
unset SLURM_MPI_TYPE

freeze_binary() {
  local source=$1 destination=$2 required=$3
  if [[ -x "${destination}" ]]; then
    return 0
  fi
  if [[ ! -x "${source}" ]]; then
    if [[ "${required}" == required ]]; then
      echo "ERROR: missing required binary: ${source}" >&2
      return 2
    fi
    return 1
  fi
  cp --reflink=auto "${source}" "${destination}"
  chmod u+x "${destination}"
}

readonly SPARSE=${BIN_DIR}/orbitsparse-mpi-sharded-mvp
readonly DENSE=${BIN_DIR}/orbitsparse-mpi-dense-baseline
readonly EX=${BIN_DIR}/orbitsparse-custatevec-ex-common-ir
readonly EX_PROBE=${BIN_DIR}/orbitsparse-custatevec-ex-probe

freeze_binary "${BUILD_DIR}/orbitsparse-mpi-sharded-mvp" "${SPARSE}" required
freeze_binary "${BUILD_DIR}/orbitsparse-mpi-dense-baseline" "${DENSE}" required
freeze_binary "${EX_BUILD_DIR}/orbitsparse-custatevec-ex-common-ir" "${EX}" optional || true
freeze_binary "${EX_BUILD_DIR}/orbitsparse-custatevec-ex-probe" "${EX_PROBE}" optional || true

readonly SPARSE_SHA=$(sha256sum "${SPARSE}" | awk '{print $1}')
readonly DENSE_SHA=$(sha256sum "${DENSE}" | awk '{print $1}')
if [[ -x "${EX}" ]]; then EX_SHA=$(sha256sum "${EX}" | awk '{print $1}'); else EX_SHA=; fi
if [[ -x "${EX_PROBE}" ]]; then EX_PROBE_SHA=$(sha256sum "${EX_PROBE}" | awk '{print $1}'); else EX_PROBE_SHA=; fi
readonly EX_SHA EX_PROBE_SHA

record_exists() {
  local record_type=$1 key=$2 identifier=$3
  jq -se --arg record_type "${record_type}" --arg key "${key}" --arg identifier "${identifier}" \
    'any(.[]; .record_type == $record_type and .[$key] == $identifier)' \
    "${RECORDS}" >/dev/null
}

get_record() {
  local record_type=$1 key=$2 identifier=$3
  jq -sc --arg record_type "${record_type}" --arg key "${key}" --arg identifier "${identifier}" \
    '[.[] | select(.record_type == $record_type and .[$key] == $identifier)][-1] // {}' \
    "${RECORDS}"
}

append_event() {
  # jq -c guarantees one compact line; records.jsonl is never truncated.
  jq -c . >> "${RECORDS}"
}

if ! record_exists orbitsparse_research_environment_v1 environment_id initial; then
  source_sha=$(git rev-parse HEAD 2>/dev/null || printf unknown)
  source_status=$(git status --short 2>/dev/null || printf unavailable)
  modules=$(module -t list 2>&1 || true)
  nodelist=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" 2>/dev/null || true)
  gpu_info=$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,uuid,pci.bus_id \
    --format=csv 2>/dev/null || true)
  jq -cn --arg environment_id initial --arg job_id "${SLURM_JOB_ID}" \
    --arg timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg source_sha "${source_sha}" --arg source_status "${source_status}" \
    --arg modules "${modules}" --arg nodelist "${nodelist}" --arg gpu_info "${gpu_info}" \
    --arg sparse_sha "${SPARSE_SHA}" --arg dense_sha "${DENSE_SHA}" \
    --arg ex_sha "${EX_SHA}" --arg ex_probe_sha "${EX_PROBE_SHA}" \
      --arg timer_metric "${TIMER_METRIC}" --argjson repeats "${REPEATS}" \
      --arg matrix_config_sha "$(sha256sum "${MATRIX_CONFIG}" | awk '{print $1}')" \
    '{record_type:"orbitsparse_research_environment_v1",environment_id:$environment_id,
      job_id:$job_id,timestamp_utc:$timestamp,allocation_nodes:4,
      topology_sequence:["N1","N2","N4"],source_sha:$source_sha,
      source_status:$source_status,modules:$modules,nodelist:($nodelist|split("\n")|map(select(length>0))),
      gpu_inventory:$gpu_info,prototype_mode:true,repeats:$repeats,
      timer_metric:$timer_metric,matrix_config_sha256:$matrix_config_sha,
      effective_experiment_environment:{SPARSEQ_TRANSACTIONAL_PUBLICATION:"1",
        SPARSEQ_INTERNAL_EPOCH:null,SPARSEQ_CLAIM_MODE:null,
        SPARSEQ_FORCE_REMOTE_EXECUTOR:null,SPARSEQ_FORCE_DENSE_FALLBACK:null,
        SPARSEQ_MPI_TRANSPORT:"coalesced-isend-irecv",SPARSEQ_MPI_CHUNK_VALUES:"64"},
      binaries:{orbitsparse:{sha256:$sparse_sha},in_tree_dense:{sha256:$dense_sha},
        custatevec_ex:{sha256:(if $ex_sha=="" then null else $ex_sha end)},
        custatevec_ex_probe:{sha256:(if $ex_probe_sha=="" then null else $ex_probe_sha end)}},
      checkpoint_file:"records.jsonl",automatic_resubmission:false,
      claim_eligible:false}' | append_event
else
  initial_environment=$(get_record orbitsparse_research_environment_v1 environment_id initial)
  current_matrix_sha=$(sha256sum "${MATRIX_CONFIG}" | awk '{print $1}')
  if ! jq -e --arg sparse_sha "${SPARSE_SHA}" --arg dense_sha "${DENSE_SHA}" \
      --arg ex_sha "${EX_SHA}" --arg ex_probe_sha "${EX_PROBE_SHA}" \
      --arg matrix_sha "${current_matrix_sha}" '
      .matrix_config_sha256==$matrix_sha and
      .binaries.orbitsparse.sha256==$sparse_sha and
      .binaries.in_tree_dense.sha256==$dense_sha and
      ((.binaries.custatevec_ex.sha256 // "")==$ex_sha) and
      ((.binaries.custatevec_ex_probe.sha256 // "")==$ex_probe_sha) and
      .timer_metric=="gate_steady_state_ms" and .repeats==5' \
      <<< "${initial_environment}" >/dev/null; then
    echo "ERROR: manual resume config/binaries differ from the append-only checkpoint" >&2
    exit 2
  fi
  jq -cn --arg job_id "${SLURM_JOB_ID}" --arg resume_dir "${RUN_DIR}" \
    --arg timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '{record_type:"orbitsparse_research_resume_v1",job_id:$job_id,
      timestamp_utc:$timestamp,resume_dir:$resume_dir,automatic_resubmission:false,
      claim_eligible:false}' | append_event
fi

STOP_REQUESTED=0
STOP_SIGNAL=
STOP_RECORDED=0
request_stop() {
  STOP_REQUESTED=1
  STOP_SIGNAL=$1
  echo "Checkpoint requested by ${1}; stopping before the next launch" >&2
}
trap 'request_stop USR1' USR1
trap 'request_stop TERM' TERM
trap 'request_stop INT' INT

check_stop() {
  if ((STOP_REQUESTED == 0)); then return 0; fi
  if ((STOP_RECORDED == 0)); then
    jq -cn --arg job_id "${SLURM_JOB_ID}" --arg signal "${STOP_SIGNAL}" \
      --arg timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      '{record_type:"orbitsparse_research_checkpoint_v1",job_id:$job_id,
        timestamp_utc:$timestamp,reason:("signal_"+$signal),resume_requires_manual_sbatch:true,
        automatic_resubmission:false,claim_eligible:false}' | append_event
    STOP_RECORDED=1
  fi
  echo "ORBITSPARSE_RESEARCH_CHECKPOINT run_dir=${RUN_DIR}" >&2
  exit 75
}

run_mpi() {
  local nodes=$1 ranks=$2 log_path=$3
  shift 3
  : > "${log_path}"
  timeout --foreground --signal=TERM --kill-after=10s "${RUN_TIMEOUT_SECONDS}s" \
    srun --mpi=cray_shasta --exact -N"${nodes}" -n"${ranks}" \
      --ntasks-per-node=4 --distribution=block:block --cpus-per-task=32 \
      --gpus-per-task=1 --gpu-bind=per_task:1 --cpu-bind=cores \
      --kill-on-bad-exit=1 --wait=5 "$@" > "${log_path}" 2>&1
}

raw_record() {
  local path=$1 record_type=$2
  if [[ ! -s "${path}" ]]; then printf '{}\n'; return 0; fi
  jq -sc --arg record_type "${record_type}" \
    '[.[] | select(.record_type == $record_type)][0] // {}' "${path}" 2>/dev/null || printf '{}\n'
}

json_number() {
  local json=$1 expression=$2
  jq -c "(${expression}) as \$v | if (\$v|type)==\"number\" then \$v else null end" <<< "${json}"
}

json_string() {
  local json=$1 expression=$2
  jq -r "(${expression}) // empty" <<< "${json}"
}

capability_passes() {
  local capability_id=$1
  jq -se --arg capability_id "${capability_id}" \
    'any(.[]; .record_type=="orbitsparse_research_capability_v1" and
      .capability_id==$capability_id and .status=="PASS")' "${RECORDS}" >/dev/null
}

run_capability() {
  local topology=$1 nodes=$2 ranks=$3 qubits=$4 fixture=$5
  local capability_id=capability-${topology}-q${qubits}
  if record_exists orbitsparse_research_capability_v1 capability_id "${capability_id}"; then
    return 0
  fi

  local raw_path=${RAW_DIR}/capability.jsonl
  local log_path=${RAW_DIR}/capability.log
  local rc=127 raw='{}' pass=false backend_sha=${EX_SHA} runtime_version= hold_reason=
  : > "${raw_path}"
  if [[ "${qubits}" -eq 8 && -x "${EX_PROBE}" ]]; then
    backend_sha=${EX_PROBE_SHA}
    if run_mpi "${nodes}" "${ranks}" "${log_path}" "${EX_PROBE}"; then rc=0; else rc=$?; fi
    check_stop
    cp "${log_path}" "${raw_path}"
    raw=$(raw_record "${raw_path}" custatevec_ex_runtime_probe)
    runtime_version=$(json_string "${raw}" '.runtime_library_version')
    if [[ "${rc}" -eq 0 ]] && jq -e '.runtime_state_vector_created==true and .cross_rank_gate_round_trip==true' <<< "${raw}" >/dev/null; then
      pass=true
    else
      hold_reason=custatevec_q8_runtime_probe_failed
    fi
  elif [[ -x "${EX}" ]]; then
    local capability_circuit
    if [[ "${fixture}" == /* ]]; then
      capability_circuit=${fixture}.json
    else
      capability_circuit=${CIRCUIT_ROOT}/${fixture}.json
    fi
    if run_mpi "${nodes}" "${ranks}" "${log_path}" "${EX}" \
      --circuit "${capability_circuit}" --output "${raw_path}"; then rc=0; else rc=$?; fi
    check_stop
    raw=$(raw_record "${raw_path}" custatevec_ex_common_ir_run)
    runtime_version=$(json_string "${raw}" '.runtime_library_version')
    if [[ "${rc}" -eq 0 ]] && jq -e '.accuracy_pass==true' <<< "${raw}" >/dev/null; then
      pass=true
    else
      hold_reason=custatevec_common_ir_capability_failed
    fi
  else
    : > "${log_path}"
    hold_reason=custatevec_binary_unavailable
  fi

  jq -cn --arg capability_id "${capability_id}" --arg topology "${topology}" \
    --argjson nodes "${nodes}" --argjson ranks "${ranks}" --argjson qubits "${qubits}" \
    --arg fixture "${fixture}" --arg backend_sha "${backend_sha}" --argjson returncode "${rc}" \
    --argjson pass "${pass}" --arg runtime_version "${runtime_version}" \
    --arg hold_reason "${hold_reason}" \
    '{record_type:"orbitsparse_research_capability_v1",capability_id:$capability_id,
      topology:$topology,node_count:$nodes,rank_count:$ranks,qubits:$qubits,
      fixture:$fixture,backend:"cuStateVec Ex",binary_sha256:(if $backend_sha=="" then null else $backend_sha end),
      returncode:$returncode,state_vector_created:$pass,accuracy_evaluated:true,
      accuracy_pass:$pass,runtime_library_version:(if $runtime_version=="" then null else $runtime_version end),
      status:(if $pass then "PASS" else "HOLD" end),
      hold_reason:(if $hold_reason=="" then null else $hold_reason end),
      fallback_backend:"in_tree_dense_exact",claim_eligible:false}' | append_event
}

run_orbit() {
  local nodes=$1 ranks=$2 regime=$3 circuit=$4 block_bits=$5 verification=$6
  local output=${RAW_DIR}/orbit.jsonl log=${RAW_DIR}/orbit.log
  local args=(--prototype-mode --circuit "${circuit}" --block-bits "${block_bits}" --output "${output}")
  : > "${output}"
  # real_remote uses high external wires from the common IR.  Do not force the
  # diagnostic executor: positive inter-node bytes must come from the ordinary
  # production planner and are checked before the timing cell is accepted.
  if [[ "${verification}" == timing ]]; then args+=(--no-verify); fi
  if run_mpi "${nodes}" "${ranks}" "${log}" "${SPARSE}" "${args[@]}"; then return 0; else return $?; fi
}

run_baseline() {
  local backend=$1 nodes=$2 ranks=$3 regime=$4 circuit=$5 block_bits=$6 verification=$7
  local output=${RAW_DIR}/baseline.jsonl log=${RAW_DIR}/baseline.log
  : > "${output}"
  if [[ "${backend}" == custatevec_ex ]]; then
    if run_mpi "${nodes}" "${ranks}" "${log}" "${EX}" \
      --circuit "${circuit}" --output "${output}"; then return 0; else return $?; fi
  fi
  local workload=mix
  if [[ "${regime}" == local_support ]]; then workload=internal-local; fi
  local args=(--circuit "${circuit}" --block-bits "${block_bits}" --workload "${workload}" --output "${output}")
  if [[ "${verification}" == timing ]]; then args+=(--no-verify); fi
  if run_mpi "${nodes}" "${ranks}" "${log}" "${DENSE}" "${args[@]}"; then return 0; else return $?; fi
}

append_correctness_record() {
  local companion_id=$1 cell_id=$2 topology=$3 nodes=$4 ranks=$5 regime=$6
  local fixture=$7 circuit_sha=$8 baseline_backend=$9 baseline_sha=${10}
  local orbit_rc=${11} baseline_rc=${12} orbit_raw=${13} baseline_raw=${14}
  local inherited_hold=${15}
  local orbit_accuracy=false baseline_accuracy=false digest_match=false remote_valid=true
  local orbit_digest baseline_digest inter_node_bytes logical_blocks initial_active_blocks
  local final_active_blocks initial_support_density final_support_density
  local qubits block_bits gate_count
  orbit_digest=$(json_string "${orbit_raw}" '.circuit_digest')
  baseline_digest=$(json_string "${baseline_raw}" '.circuit_digest')
  inter_node_bytes=$(json_number "${orbit_raw}" '.inter_node_payload_bytes')
  logical_blocks=$(json_number "${orbit_raw}" '.logical_block_count')
  initial_active_blocks=$(json_number "${orbit_raw}" '.initial_active_blocks')
  final_active_blocks=$(json_number "${orbit_raw}" '.final_active_blocks')
  initial_support_density=$(json_number "${orbit_raw}" '.initial_support_density')
  final_support_density=$(json_number "${orbit_raw}" '.final_support_density')
  qubits=$(json_number "${orbit_raw}" '.qubits')
  block_bits=$(json_number "${orbit_raw}" '.block_bits')
  gate_count=$(json_number "${orbit_raw}" '.gate_count')
  if [[ "${orbit_rc}" -eq 0 ]] && jq -e '.accuracy_pass==true' <<< "${orbit_raw}" >/dev/null; then orbit_accuracy=true; fi
  if [[ "${baseline_rc}" -eq 0 ]] && jq -e '.accuracy_pass==true' <<< "${baseline_raw}" >/dev/null; then baseline_accuracy=true; fi
  if [[ -n "${orbit_digest}" && "${orbit_digest}" == "${baseline_digest}" ]]; then digest_match=true; fi
  if [[ "${regime}" == real_remote ]]; then
    remote_valid=false
    if [[ "${nodes}" -gt 1 ]] && jq -e 'type=="number" and .>0' <<< "${inter_node_bytes}" >/dev/null; then remote_valid=true; fi
  fi
  local correctness_pass=false valid_for_timing=false hold_reason= selection_reason=${inherited_hold}
  if [[ "${orbit_accuracy}" == true && "${baseline_accuracy}" == true && "${digest_match}" == true ]]; then
    correctness_pass=true
  fi
  if [[ "${correctness_pass}" == true && "${remote_valid}" == true ]]; then valid_for_timing=true; fi
  if [[ "${orbit_accuracy}" != true ]]; then hold_reason=orbitsparse_correctness_failed
  elif [[ "${baseline_accuracy}" != true ]]; then hold_reason=${baseline_backend}_correctness_failed
  elif [[ "${digest_match}" != true ]]; then hold_reason=circuit_digest_mismatch
  elif [[ "${remote_valid}" != true ]]; then
    if [[ "${nodes}" -eq 1 ]]; then hold_reason=real_remote_not_defined_for_single_node
    else hold_reason=nonpositive_inter_node_payload_bytes; fi
  fi

  jq -cn --arg companion_id "${companion_id}" --arg cell_id "${cell_id}" \
    --arg topology "${topology}" --argjson nodes "${nodes}" --argjson ranks "${ranks}" \
    --arg regime "${regime}" --arg fixture "${fixture}" --arg circuit_sha "${circuit_sha}" \
    --arg orbit_sha "${SPARSE_SHA}" --arg baseline_backend "${baseline_backend}" \
    --arg baseline_sha "${baseline_sha}" --argjson orbit_rc "${orbit_rc}" \
    --argjson baseline_rc "${baseline_rc}" --arg orbit_digest "${orbit_digest}" \
    --arg baseline_digest "${baseline_digest}" --argjson orbit_accuracy "${orbit_accuracy}" \
    --argjson baseline_accuracy "${baseline_accuracy}" --argjson digest_match "${digest_match}" \
    --argjson inter_node_bytes "${inter_node_bytes}" --argjson correctness_pass "${correctness_pass}" \
    --argjson logical_blocks "${logical_blocks}" --argjson initial_active_blocks "${initial_active_blocks}" \
    --argjson final_active_blocks "${final_active_blocks}" \
    --argjson initial_support_density "${initial_support_density}" \
    --argjson final_support_density "${final_support_density}" \
    --argjson qubits "${qubits}" --argjson block_bits "${block_bits}" --argjson gate_count "${gate_count}" \
    --argjson remote_valid "${remote_valid}" --argjson valid_for_timing "${valid_for_timing}" \
    --arg hold_reason "${hold_reason}" --arg selection_reason "${selection_reason}" \
    '{record_type:"orbitsparse_research_correctness_v1",companion_id:$companion_id,
      cell_id:$cell_id,topology:$topology,node_count:$nodes,rank_count:$ranks,
      regime:$regime,fixture:$fixture,circuit_file_sha256:$circuit_sha,
      orbitsparse:{backend:"orbitsparse",binary_sha256:$orbit_sha,returncode:$orbit_rc,
        accuracy_evaluated:true,accuracy_pass:$orbit_accuracy,circuit_digest:(if $orbit_digest=="" then null else $orbit_digest end)},
      baseline:{backend:$baseline_backend,binary_sha256:$baseline_sha,returncode:$baseline_rc,
        accuracy_evaluated:true,accuracy_pass:$baseline_accuracy,circuit_digest:(if $baseline_digest=="" then null else $baseline_digest end)},
      correctness:{evaluated:true,orbit_accuracy_pass:$orbit_accuracy,
        baseline_accuracy_pass:$baseline_accuracy,digest_match:$digest_match,pass:$correctness_pass},
      qubits:$qubits,block_bits:$block_bits,gate_count:$gate_count,
      occupancy_class:"small-discovery",
      logical_block_count:$logical_blocks,initial_active_blocks:$initial_active_blocks,
      final_active_blocks:$final_active_blocks,initial_support_density:$initial_support_density,
      final_support_density:$final_support_density,
      inter_node_payload_bytes:$inter_node_bytes,
      remote_positive_inter_node_bytes_required:($regime=="real_remote"),
      remote_transport_valid:$remote_valid,valid_for_timing:$valid_for_timing,
      baseline_selection_reason:(if $selection_reason=="" then null else $selection_reason end),
      research_context_hold:($baseline_backend=="in_tree_dense_exact"),
      status:(if $valid_for_timing and $hold_reason=="" then "READY" else "HOLD" end),
      hold_reason:(if $hold_reason=="" then null else $hold_reason end),
      prototype_mode:true,claim_eligible:false}' | append_event
}

prepare_companion() {
  local cell_id=$1 topology=$2 nodes=$3 ranks=$4 regime=$5 fixture=$6 qubits=$7 block_bits=$8
  local companion_id=correctness-${cell_id}
  if record_exists orbitsparse_research_correctness_v1 companion_id "${companion_id}"; then
    return 0
  fi
  local circuit=${CIRCUIT_ROOT}/${fixture}.json
  local circuit_sha
  circuit_sha=$(sha256sum "${circuit}" | awk '{print $1}')
  local capability_id=capability-${topology}-q${qubits}
  local baseline_backend baseline_sha inherited_hold=
  if capability_passes "${capability_id}" && [[ -x "${EX}" ]]; then
    baseline_backend=custatevec_ex
    baseline_sha=${EX_SHA}
  else
    baseline_backend=in_tree_dense_exact
    baseline_sha=${DENSE_SHA}
    inherited_hold=custatevec_capability_hold_fallback_in_tree_dense
  fi

  local orbit_rc baseline_rc orbit_raw baseline_raw
  if run_orbit "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" exact; then orbit_rc=0; else orbit_rc=$?; fi
  check_stop
  orbit_raw=$(raw_record "${RAW_DIR}/orbit.jsonl" distributed_run)

  if run_baseline "${baseline_backend}" "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" exact; then baseline_rc=0; else baseline_rc=$?; fi
  check_stop
  if [[ "${baseline_backend}" == custatevec_ex ]]; then
    baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" custatevec_ex_common_ir_run)
  else
    baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
  fi

  if [[ "${baseline_backend}" == custatevec_ex ]] &&
     { [[ "${baseline_rc}" -ne 0 ]] || ! jq -e '.accuracy_pass==true' <<< "${baseline_raw}" >/dev/null; }; then
    baseline_backend=in_tree_dense_exact
    baseline_sha=${DENSE_SHA}
    inherited_hold=custatevec_correctness_failed_fallback_in_tree_dense
    if run_baseline "${baseline_backend}" "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" exact; then baseline_rc=0; else baseline_rc=$?; fi
    check_stop
    baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
  fi
  append_correctness_record "${companion_id}" "${cell_id}" "${topology}" "${nodes}" "${ranks}" \
    "${regime}" "${fixture}" "${circuit_sha}" "${baseline_backend}" "${baseline_sha}" \
    "${orbit_rc}" "${baseline_rc}" "${orbit_raw}" "${baseline_raw}" "${inherited_hold}"
}

ensure_dense_fallback_companion() {
  local cell_id=$1 topology=$2 nodes=$3 ranks=$4 regime=$5 fixture=$6 block_bits=$7
  local original_companion=$8 fallback_cell_id=$9
  local fallback_id=${original_companion}.dense-fallback
  if record_exists orbitsparse_research_correctness_v1 companion_id "${fallback_id}"; then return 0; fi
  local original orbit_accuracy orbit_digest circuit circuit_sha baseline_rc baseline_raw
  original=$(get_record orbitsparse_research_correctness_v1 companion_id "${original_companion}")
  orbit_accuracy=$(jq -r '.orbitsparse.accuracy_pass // false' <<< "${original}")
  orbit_digest=$(jq -r '.orbitsparse.circuit_digest // empty' <<< "${original}")
  circuit=${CIRCUIT_ROOT}/${fixture}.json
  circuit_sha=$(sha256sum "${circuit}" | awk '{print $1}')
  if run_baseline in_tree_dense_exact "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" exact; then baseline_rc=0; else baseline_rc=$?; fi
  check_stop
  baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
  # Recreate the already-verified OrbitSparse portion in the raw schema used by
  # append_correctness_record; no second OrbitSparse correctness launch is needed.
  local orbit_raw
  orbit_raw=$(jq -cn --arg digest "${orbit_digest}" --argjson accuracy "${orbit_accuracy}" \
    --argjson bytes "$(jq -c '.inter_node_payload_bytes // null' <<< "${original}")" \
    --argjson logical_blocks "$(jq -c '.logical_block_count // null' <<< "${original}")" \
    --argjson initial_active "$(jq -c '.initial_active_blocks // null' <<< "${original}")" \
    --argjson final_active "$(jq -c '.final_active_blocks // null' <<< "${original}")" \
    --argjson initial_density "$(jq -c '.initial_support_density // null' <<< "${original}")" \
    --argjson final_density "$(jq -c '.final_support_density // null' <<< "${original}")" \
    --argjson qubits "$(jq -c '.qubits // null' <<< "${original}")" \
    --argjson block_bits "$(jq -c '.block_bits // null' <<< "${original}")" \
    --argjson gate_count "$(jq -c '.gate_count // null' <<< "${original}")" \
    '{circuit_digest:$digest,accuracy_pass:$accuracy,inter_node_payload_bytes:$bytes,
      logical_block_count:$logical_blocks,initial_active_blocks:$initial_active,
      final_active_blocks:$final_active,initial_support_density:$initial_density,
      final_support_density:$final_density,qubits:$qubits,block_bits:$block_bits,
      gate_count:$gate_count}')
  append_correctness_record "${fallback_id}" "${fallback_cell_id}" "${topology}" "${nodes}" "${ranks}" \
    "${regime}" "${fixture}" "${circuit_sha}" in_tree_dense_exact "${DENSE_SHA}" \
    0 "${baseline_rc}" "${orbit_raw}" "${baseline_raw}" custatevec_timing_failed_fallback_in_tree_dense
}

append_placeholder_pair() {
  local cell_id=$1 topology=$2 nodes=$3 ranks=$4 regime=$5 fixture=$6 repeat=$7 order=$8
  local companion_id=$9 hold_reason=${10} companion=${11}
  local baseline_backend baseline_sha circuit_digest inter_node_bytes
  local logical_blocks initial_active_blocks final_active_blocks initial_support_density final_support_density
  local qubits block_bits gate_count
  baseline_backend=$(jq -r '.baseline.backend // "unknown"' <<< "${companion}")
  baseline_sha=$(jq -r '.baseline.binary_sha256 // empty' <<< "${companion}")
  circuit_digest=$(jq -r '.orbitsparse.circuit_digest // empty' <<< "${companion}")
  inter_node_bytes=$(jq -c '.inter_node_payload_bytes // null' <<< "${companion}")
  logical_blocks=$(jq -c '.logical_block_count // null' <<< "${companion}")
  initial_active_blocks=$(jq -c '.initial_active_blocks // null' <<< "${companion}")
  final_active_blocks=$(jq -c '.final_active_blocks // null' <<< "${companion}")
  initial_support_density=$(jq -c '.initial_support_density // null' <<< "${companion}")
  final_support_density=$(jq -c '.final_support_density // null' <<< "${companion}")
  qubits=$(jq -c '.qubits // null' <<< "${companion}")
  block_bits=$(jq -c '.block_bits // null' <<< "${companion}")
  gate_count=$(jq -c '.gate_count // null' <<< "${companion}")
  jq -cn --arg cell_id "${cell_id}" --arg companion_id "${companion_id}" \
    --arg topology "${topology}" --argjson nodes "${nodes}" --argjson ranks "${ranks}" \
    --arg regime "${regime}" --arg fixture "${fixture}" --argjson repeat "${repeat}" \
    --arg order "${order}" --arg orbit_sha "${SPARSE_SHA}" \
    --arg baseline_backend "${baseline_backend}" --arg baseline_sha "${baseline_sha}" \
    --arg circuit_digest "${circuit_digest}" --argjson inter_node_bytes "${inter_node_bytes}" \
    --argjson logical_blocks "${logical_blocks}" --argjson initial_active_blocks "${initial_active_blocks}" \
    --argjson final_active_blocks "${final_active_blocks}" \
    --argjson initial_support_density "${initial_support_density}" \
    --argjson final_support_density "${final_support_density}" \
    --argjson qubits "${qubits}" --argjson block_bits "${block_bits}" --argjson gate_count "${gate_count}" \
    --arg hold_reason "${hold_reason}" \
    '{record_type:"orbitsparse_research_pair_v1",cell_id:$cell_id,
      companion_id:$companion_id,topology:$topology,node_count:$nodes,rank_count:$ranks,
      regime:$regime,fixture:$fixture,circuit_digest:(if $circuit_digest=="" then null else $circuit_digest end),
      repeat:$repeat,order:$order,timer_metric:"gate_steady_state_ms",
      orbitsparse:{backend:"orbitsparse",binary_sha256:$orbit_sha,returncode:null,
        gate_steady_state_ms:null,simulation_ms:null,accuracy_evaluated:false,
        accuracy_pass:false,timed_scope:null},
      baseline:{backend:$baseline_backend,binary_sha256:(if $baseline_sha=="" then null else $baseline_sha end),
        returncode:null,gate_steady_state_ms:null,simulation_ms:null,
        accuracy_evaluated:false,accuracy_pass:false,timed_scope:null},
      correctness:{evaluated:true,orbit_accuracy_pass:false,baseline_accuracy_pass:false,digest_match:false},
      qubits:$qubits,block_bits:$block_bits,gate_count:$gate_count,
      occupancy_class:"small-discovery",
      logical_block_count:$logical_blocks,initial_active_blocks:$initial_active_blocks,
      final_active_blocks:$final_active_blocks,initial_support_density:$initial_support_density,
      final_support_density:$final_support_density,
      inter_node_payload_bytes:$inter_node_bytes,valid_pair:false,
      status:"HOLD",hold_reason:$hold_reason,prototype_mode:true,claim_eligible:false}' | append_event
}

append_timing_pair() {
  local cell_id=$1 companion_id=$2 topology=$3 nodes=$4 ranks=$5 regime=$6 fixture=$7
  local repeat=$8 order=$9 baseline_backend=${10} baseline_sha=${11}
  local orbit_rc=${12} baseline_rc=${13} orbit_raw=${14} baseline_raw=${15} inherited_hold=${16}
  local orbit_ms baseline_ms orbit_digest baseline_digest inter_node_bytes
  local logical_blocks initial_active_blocks final_active_blocks initial_support_density final_support_density
  local qubits block_bits gate_count
  local orbit_scope baseline_scope digest_match=false valid_pair=false hold_reason= baseline_selection_reason=
  if [[ -n "${inherited_hold}" ]]; then baseline_selection_reason=${inherited_hold}; fi
  orbit_ms=$(json_number "${orbit_raw}" '.gate_steady_state_ms')
  baseline_ms=$(json_number "${baseline_raw}" '.gate_steady_state_ms')
  orbit_digest=$(json_string "${orbit_raw}" '.circuit_digest')
  baseline_digest=$(json_string "${baseline_raw}" '.circuit_digest')
  orbit_scope=$(json_string "${orbit_raw}" '.timed_scope')
  baseline_scope=$(json_string "${baseline_raw}" '.timed_scope')
  inter_node_bytes=$(json_number "${orbit_raw}" '.inter_node_payload_bytes')
  logical_blocks=$(json_number "${orbit_raw}" '.logical_block_count')
  initial_active_blocks=$(json_number "${orbit_raw}" '.initial_active_blocks')
  final_active_blocks=$(json_number "${orbit_raw}" '.final_active_blocks')
  initial_support_density=$(json_number "${orbit_raw}" '.initial_support_density')
  final_support_density=$(json_number "${orbit_raw}" '.final_support_density')
  qubits=$(json_number "${orbit_raw}" '.qubits')
  block_bits=$(json_number "${orbit_raw}" '.block_bits')
  gate_count=$(json_number "${orbit_raw}" '.gate_count')
  if [[ -n "${orbit_digest}" && "${orbit_digest}" == "${baseline_digest}" ]]; then digest_match=true; fi
  local companion correctness_pass
  companion=$(get_record orbitsparse_research_correctness_v1 companion_id "${companion_id}")
  correctness_pass=$(jq -r '.correctness.pass // false' <<< "${companion}")
  if [[ "${orbit_rc}" -eq 0 && "${baseline_rc}" -eq 0 && "${correctness_pass}" == true && "${digest_match}" == true ]] &&
     jq -e 'type=="number" and .>=0' <<< "${orbit_ms}" >/dev/null &&
     jq -e 'type=="number" and .>=0' <<< "${baseline_ms}" >/dev/null; then
    valid_pair=true
  fi
  if [[ "${regime}" == real_remote ]] &&
     ! jq -e 'type=="number" and .>0' <<< "${inter_node_bytes}" >/dev/null; then
    valid_pair=false
    hold_reason=nonpositive_inter_node_payload_bytes
  elif [[ "${orbit_rc}" -ne 0 ]]; then hold_reason=orbitsparse_timing_failed
  elif [[ "${baseline_rc}" -ne 0 ]]; then hold_reason=${baseline_backend}_timing_failed
  elif [[ "${correctness_pass}" != true ]]; then hold_reason=correctness_companion_failed
  elif [[ "${digest_match}" != true ]]; then hold_reason=circuit_digest_mismatch
  elif [[ "${valid_pair}" != true ]]; then hold_reason=missing_gate_steady_state_metric
  fi
  local baseline_accuracy_evaluated=false baseline_accuracy=false
  if [[ "${baseline_backend}" == custatevec_ex ]]; then
    baseline_accuracy_evaluated=true
    baseline_accuracy=$(jq -c 'if .accuracy_pass==true then true elif .accuracy_pass==false then false else null end' <<< "${baseline_raw}")
  fi
  local companion_orbit companion_baseline companion_digest
  companion_orbit=$(jq -c '.orbitsparse.accuracy_pass // false' <<< "${companion}")
  companion_baseline=$(jq -c '.baseline.accuracy_pass // false' <<< "${companion}")
  companion_digest=$(jq -c '.correctness.digest_match // false' <<< "${companion}")
  jq -cn --arg cell_id "${cell_id}" --arg companion_id "${companion_id}" \
    --arg topology "${topology}" --argjson nodes "${nodes}" --argjson ranks "${ranks}" \
    --arg regime "${regime}" --arg fixture "${fixture}" --argjson repeat "${repeat}" \
    --arg order "${order}" --arg circuit_digest "${orbit_digest}" \
    --arg orbit_sha "${SPARSE_SHA}" --argjson orbit_rc "${orbit_rc}" --argjson orbit_ms "${orbit_ms}" \
    --arg orbit_scope "${orbit_scope}" --arg baseline_backend "${baseline_backend}" \
    --arg baseline_sha "${baseline_sha}" --argjson baseline_rc "${baseline_rc}" \
    --argjson baseline_ms "${baseline_ms}" --argjson baseline_accuracy_evaluated "${baseline_accuracy_evaluated}" \
    --argjson baseline_accuracy "${baseline_accuracy}" --arg baseline_scope "${baseline_scope}" \
    --argjson companion_orbit "${companion_orbit}" --argjson companion_baseline "${companion_baseline}" \
    --argjson companion_digest "${companion_digest}" --argjson inter_node_bytes "${inter_node_bytes}" \
    --argjson logical_blocks "${logical_blocks}" --argjson initial_active_blocks "${initial_active_blocks}" \
    --argjson final_active_blocks "${final_active_blocks}" \
    --argjson initial_support_density "${initial_support_density}" \
    --argjson final_support_density "${final_support_density}" \
    --argjson qubits "${qubits}" --argjson block_bits "${block_bits}" --argjson gate_count "${gate_count}" \
    --argjson valid_pair "${valid_pair}" --arg hold_reason "${hold_reason}" \
    --arg baseline_selection_reason "${baseline_selection_reason}" \
    '{record_type:"orbitsparse_research_pair_v1",cell_id:$cell_id,
      companion_id:$companion_id,topology:$topology,node_count:$nodes,rank_count:$ranks,
      regime:$regime,fixture:$fixture,circuit_digest:(if $circuit_digest=="" then null else $circuit_digest end),
      repeat:$repeat,order:$order,timer_metric:"gate_steady_state_ms",
      orbitsparse:{backend:"orbitsparse",binary_sha256:$orbit_sha,returncode:$orbit_rc,
        gate_steady_state_ms:$orbit_ms,simulation_ms:$orbit_ms,
        accuracy_evaluated:false,accuracy_pass:false,
        timed_scope:(if $orbit_scope=="" then null else $orbit_scope end)},
      baseline:{backend:$baseline_backend,binary_sha256:$baseline_sha,returncode:$baseline_rc,
        gate_steady_state_ms:$baseline_ms,simulation_ms:$baseline_ms,
        accuracy_evaluated:$baseline_accuracy_evaluated,
        accuracy_pass:$baseline_accuracy,timed_scope:(if $baseline_scope=="" then null else $baseline_scope end)},
      correctness:{evaluated:true,orbit_accuracy_pass:$companion_orbit,
        baseline_accuracy_pass:$companion_baseline,digest_match:$companion_digest},
      qubits:$qubits,block_bits:$block_bits,gate_count:$gate_count,
      occupancy_class:"small-discovery",
      logical_block_count:$logical_blocks,initial_active_blocks:$initial_active_blocks,
      final_active_blocks:$final_active_blocks,initial_support_density:$initial_support_density,
      final_support_density:$final_support_density,
      inter_node_payload_bytes:$inter_node_bytes,valid_pair:$valid_pair,
      baseline_selection_reason:(if $baseline_selection_reason=="" then null else $baseline_selection_reason end),
      research_context_hold:($baseline_backend=="in_tree_dense_exact"),
      status:(if $valid_pair and $hold_reason=="" then "PASS" else "HOLD" end),
      hold_reason:(if $hold_reason=="" then null else $hold_reason end),
      prototype_mode:true,claim_eligible:false}' | append_event
}

run_dense_fallback_group() {
  local primary_cell_id=$1 topology=$2 nodes=$3 ranks=$4 regime=$5 fixture=$6 block_bits=$7
  local primary_companion=$8
  local fallback_cell_id=${primary_cell_id}.dense-fallback
  local fallback_companion_id=${primary_companion}.dense-fallback
  local circuit=${CIRCUIT_ROOT}/${fixture}.json

  ensure_dense_fallback_companion "${primary_cell_id}" "${topology}" "${nodes}" "${ranks}" \
    "${regime}" "${fixture}" "${block_bits}" "${primary_companion}" "${fallback_cell_id}"
  local companion companion_ready
  companion=$(get_record orbitsparse_research_correctness_v1 companion_id "${fallback_companion_id}")
  companion_ready=$(jq -r '.valid_for_timing // false' <<< "${companion}")
  if [[ "${companion_ready}" != true ]]; then
    local repeat order
    for repeat in 1 2 3 4 5; do
      if jq -se --arg cell_id "${fallback_cell_id}" --argjson repeat "${repeat}" \
        'any(.[]; .record_type=="orbitsparse_research_pair_v1" and .cell_id==$cell_id and .repeat==$repeat)' \
        "${RECORDS}" >/dev/null; then continue; fi
      if ((repeat % 2 == 1)); then order=orbit-first; else order=baseline-first; fi
      append_placeholder_pair "${fallback_cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
        "${fixture}" "${repeat}" "${order}" "${fallback_companion_id}" \
        dense_fallback_correctness_failed "${companion}"
    done
    return 0
  fi

  local repeat order orbit_rc baseline_rc orbit_raw baseline_raw timing_disabled=false disabled_reason=
  for repeat in 1 2 3 4 5; do
    if jq -se --arg cell_id "${fallback_cell_id}" --argjson repeat "${repeat}" \
      'any(.[]; .record_type=="orbitsparse_research_pair_v1" and .cell_id==$cell_id and .repeat==$repeat)' \
      "${RECORDS}" >/dev/null; then continue; fi
    if ((repeat % 2 == 1)); then order=orbit-first; else order=baseline-first; fi
    if [[ "${timing_disabled}" == true ]]; then
      append_placeholder_pair "${fallback_cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
        "${fixture}" "${repeat}" "${order}" "${fallback_companion_id}" "${disabled_reason}" "${companion}"
      continue
    fi

    orbit_rc=125; baseline_rc=125; orbit_raw='{}'; baseline_raw='{}'
    if [[ "${order}" == orbit-first ]]; then
      if run_orbit "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then orbit_rc=0; else orbit_rc=$?; fi
      check_stop
      orbit_raw=$(raw_record "${RAW_DIR}/orbit.jsonl" distributed_run)
      if run_baseline in_tree_dense_exact "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then baseline_rc=0; else baseline_rc=$?; fi
      check_stop
      baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
    else
      if run_baseline in_tree_dense_exact "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then baseline_rc=0; else baseline_rc=$?; fi
      check_stop
      baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
      if run_orbit "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then orbit_rc=0; else orbit_rc=$?; fi
      check_stop
      orbit_raw=$(raw_record "${RAW_DIR}/orbit.jsonl" distributed_run)
    fi
    append_timing_pair "${fallback_cell_id}" "${fallback_companion_id}" "${topology}" "${nodes}" "${ranks}" \
      "${regime}" "${fixture}" "${repeat}" "${order}" in_tree_dense_exact "${DENSE_SHA}" \
      "${orbit_rc}" "${baseline_rc}" "${orbit_raw}" "${baseline_raw}" \
      custatevec_timing_failed_fallback_in_tree_dense
    if [[ "${orbit_rc}" -ne 0 ]]; then
      timing_disabled=true; disabled_reason=orbitsparse_timing_failed_no_retry
    elif [[ "${baseline_rc}" -ne 0 ]]; then
      timing_disabled=true; disabled_reason=in_tree_dense_exact_timing_failed_no_retry
    elif [[ "${regime}" == real_remote ]] &&
         ! jq -e '(.inter_node_payload_bytes // 0)>0' <<< "${orbit_raw}" >/dev/null; then
      timing_disabled=true; disabled_reason=nonpositive_inter_node_payload_bytes_no_retry
    fi
  done
}

run_cell() {
  local topology=$1 nodes=$2 ranks=$3 regime=$4 fixture=$5 qubits=$6 block_bits=$7
  local cell_id=${topology}.${regime}
  if [[ "${regime}" == real_remote && "${nodes}" -eq 1 ]]; then
    if ! record_exists orbitsparse_research_cell_v1 cell_id "${cell_id}"; then
      jq -cn --arg cell_id "${cell_id}" --arg topology "${topology}" \
        --argjson nodes "${nodes}" --argjson ranks "${ranks}" --arg regime "${regime}" \
        --arg fixture "${fixture}" \
        '{record_type:"orbitsparse_research_cell_v1",cell_id:$cell_id,
          topology:$topology,node_count:$nodes,rank_count:$ranks,regime:$regime,
          fixture:$fixture,status:"NOT_APPLICABLE",
          reason:"single_node_has_no_inter_node_transport",planned_pairs:0,
          prototype_mode:true,claim_eligible:false}' | append_event
    fi
    return 0
  fi
  local circuit=${CIRCUIT_ROOT}/${fixture}.json
  local primary_companion=correctness-${cell_id}
  prepare_companion "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" "${fixture}" "${qubits}" "${block_bits}"
  local companion baseline_backend baseline_sha companion_id=${primary_companion} inherited_hold=
  companion=$(get_record orbitsparse_research_correctness_v1 companion_id "${companion_id}")
  baseline_backend=$(jq -r '.baseline.backend // "unknown"' <<< "${companion}")
  baseline_sha=$(jq -r '.baseline.binary_sha256 // empty' <<< "${companion}")
  inherited_hold=$(jq -r '.baseline_selection_reason // empty' <<< "${companion}")

  if [[ "${baseline_backend}" == custatevec_ex ]] &&
     jq -se --arg cell_id "${cell_id}" 'any(.[]; .record_type=="orbitsparse_research_backend_event_v1" and
       .cell_id==$cell_id and .fallback_backend=="in_tree_dense_exact")' \
       "${RECORDS}" >/dev/null; then
    local fallback_ready_event
    fallback_ready_event=$(jq -sr --arg cell_id "${cell_id}" \
      '[.[]|select(.record_type=="orbitsparse_research_backend_event_v1" and .cell_id==$cell_id)][-1].fallback_ready // false' \
      "${RECORDS}")
    if [[ "${fallback_ready_event}" == true ]]; then
      run_dense_fallback_group "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
        "${fixture}" "${block_bits}" "${primary_companion}"
    fi
    return 0
  fi

  local companion_ready
  companion_ready=$(jq -r '.valid_for_timing // false' <<< "${companion}")
  if [[ "${companion_ready}" != true ]]; then
    local repeat order
    for repeat in 1 2 3 4 5; do
      if jq -se --arg cell_id "${cell_id}" --argjson repeat "${repeat}" \
        'any(.[]; .record_type=="orbitsparse_research_pair_v1" and .cell_id==$cell_id and .repeat==$repeat)' \
        "${RECORDS}" >/dev/null; then
        continue
      fi
      if ((repeat % 2 == 1)); then order=orbit-first; else order=baseline-first; fi
      append_placeholder_pair "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" "${fixture}" \
        "${repeat}" "${order}" "${companion_id}" "${inherited_hold:-correctness_companion_failed}" "${companion}"
    done
    return 0
  fi

  local timing_disabled=false disabled_reason=
  local repeat order orbit_rc baseline_rc orbit_raw baseline_raw
  for repeat in 1 2 3 4 5; do
    if jq -se --arg cell_id "${cell_id}" --argjson repeat "${repeat}" \
      'any(.[]; .record_type=="orbitsparse_research_pair_v1" and .cell_id==$cell_id and .repeat==$repeat)' \
      "${RECORDS}" >/dev/null; then
      continue
    fi
    if ((repeat % 2 == 1)); then order=orbit-first; else order=baseline-first; fi
    if [[ "${timing_disabled}" == true ]]; then
      append_placeholder_pair "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" "${fixture}" \
        "${repeat}" "${order}" "${companion_id}" "${disabled_reason}" "${companion}"
      continue
    fi

    orbit_rc=125; baseline_rc=125; orbit_raw='{}'; baseline_raw='{}'
    if [[ "${order}" == orbit-first ]]; then
      if run_orbit "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then orbit_rc=0; else orbit_rc=$?; fi
      check_stop
      orbit_raw=$(raw_record "${RAW_DIR}/orbit.jsonl" distributed_run)
      if run_baseline "${baseline_backend}" "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then baseline_rc=0; else baseline_rc=$?; fi
      check_stop
    else
      if run_baseline "${baseline_backend}" "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then baseline_rc=0; else baseline_rc=$?; fi
      check_stop
      if [[ "${baseline_backend}" == custatevec_ex ]]; then
        baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" custatevec_ex_common_ir_run)
      else
        baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
      fi
      if run_orbit "${nodes}" "${ranks}" "${regime}" "${circuit}" "${block_bits}" timing; then orbit_rc=0; else orbit_rc=$?; fi
      check_stop
      orbit_raw=$(raw_record "${RAW_DIR}/orbit.jsonl" distributed_run)
    fi
    if [[ "${order}" == orbit-first ]]; then
      if [[ "${baseline_backend}" == custatevec_ex ]]; then
        baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" custatevec_ex_common_ir_run)
      else
        baseline_raw=$(raw_record "${RAW_DIR}/baseline.jsonl" dense_baseline_run)
      fi
    fi

    if [[ "${baseline_backend}" == custatevec_ex && "${baseline_rc}" -ne 0 ]]; then
      local fallback_cell_id=${cell_id}.dense-fallback
      ensure_dense_fallback_companion "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
        "${fixture}" "${block_bits}" "${primary_companion}" "${fallback_cell_id}"
      local fallback_id=${primary_companion}.dense-fallback fallback_companion fallback_ready
      fallback_companion=$(get_record orbitsparse_research_correctness_v1 companion_id "${fallback_id}")
      fallback_ready=$(jq -r '.valid_for_timing // false' <<< "${fallback_companion}")
      jq -cn --arg cell_id "${cell_id}" --argjson repeat "${repeat}" --argjson ex_returncode "${baseline_rc}" \
        --argjson fallback_ready "${fallback_ready}" \
        '{record_type:"orbitsparse_research_backend_event_v1",cell_id:$cell_id,repeat:$repeat,
          failed_backend:"custatevec_ex",failed_returncode:$ex_returncode,
          fallback_backend:"in_tree_dense_exact",fallback_ready:$fallback_ready,
          status:"HOLD",claim_eligible:false}' | append_event
      # Preserve the failed cuStateVec pair as an incomplete/HOLD primary
      # comparison row, then start a fresh five-repeat dense comparison group.
      append_timing_pair "${cell_id}" "${companion_id}" "${topology}" "${nodes}" "${ranks}" \
        "${regime}" "${fixture}" "${repeat}" "${order}" "${baseline_backend}" "${baseline_sha}" \
        "${orbit_rc}" "${baseline_rc}" "${orbit_raw}" "${baseline_raw}" "${inherited_hold}"
      if [[ "${fallback_ready}" == true ]]; then
        run_dense_fallback_group "${cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
          "${fixture}" "${block_bits}" "${primary_companion}"
      else
        local remaining next_order
        for remaining in 1 2 3 4 5; do
          if jq -se --arg cell_id "${fallback_cell_id}" --argjson repeat "${remaining}" \
            'any(.[]; .record_type=="orbitsparse_research_pair_v1" and .cell_id==$cell_id and .repeat==$repeat)' \
            "${RECORDS}" >/dev/null; then continue; fi
          if ((remaining % 2 == 1)); then next_order=orbit-first; else next_order=baseline-first; fi
          append_placeholder_pair "${fallback_cell_id}" "${topology}" "${nodes}" "${ranks}" "${regime}" \
            "${fixture}" "${remaining}" "${next_order}" "${fallback_id}" \
            custatevec_and_dense_fallback_failed "${fallback_companion}"
        done
      fi
      return 0
    fi

    append_timing_pair "${cell_id}" "${companion_id}" "${topology}" "${nodes}" "${ranks}" \
      "${regime}" "${fixture}" "${repeat}" "${order}" "${baseline_backend}" "${baseline_sha}" \
      "${orbit_rc}" "${baseline_rc}" "${orbit_raw}" "${baseline_raw}" "${inherited_hold}"

    if [[ "${orbit_rc}" -ne 0 ]]; then
      timing_disabled=true; disabled_reason=orbitsparse_timing_failed_no_retry
    elif [[ "${baseline_rc}" -ne 0 ]]; then
      timing_disabled=true; disabled_reason=${baseline_backend}_timing_failed_no_retry
    elif [[ "${regime}" == real_remote ]] &&
         ! jq -e '(.inter_node_payload_bytes // 0)>0' <<< "${orbit_raw}" >/dev/null; then
      timing_disabled=true; disabled_reason=nonpositive_inter_node_payload_bytes_no_retry
    fi
  done
}

# Capability probes are deliberately completed before any timing collection.
# They are small q=8/q=12/q=20 checks at every topology; a failed probe is
# recorded once and is never retried automatically inside this allocation.
for topology_spec in N1:1:4 N2:2:8 N4:4:16; do
  IFS=: read -r topology nodes ranks <<< "${topology_spec}"
  run_capability "${topology}" "${nodes}" "${ranks}" 8 "${CATALOG_CIRCUIT_ROOT}/adverse.00"
  run_capability "${topology}" "${nodes}" "${ranks}" 12 "${CATALOG_CIRCUIT_ROOT}/structured_sparse_q12.00"
  run_capability "${topology}" "${nodes}" "${ranks}" 20 "${CIRCUIT_ROOT}/research_prototype_local_support.00"
done

# Run the scientific matrix sequentially so all pairs share this allocation.
for topology_spec in N1:1:4 N2:2:8 N4:4:16; do
  IFS=: read -r topology nodes ranks <<< "${topology_spec}"
  run_cell "${topology}" "${nodes}" "${ranks}" local_support research_prototype_local_support.00 20 8
  run_cell "${topology}" "${nodes}" "${ranks}" real_remote research_prototype_real_remote.00 20 8
  run_cell "${topology}" "${nodes}" "${ranks}" dense_adverse research_prototype_dense_adverse.00 20 8
done

readonly SUMMARY=${RUN_DIR}/summary.json
if python3 scripts/summarize_research_matrix.py "${RECORDS}" --output "${SUMMARY}"; then
  summary_status=PASS
  summary_returncode=0
else
  summary_returncode=$?
  summary_status=HOLD
fi
if ! record_exists orbitsparse_research_analysis_v1 analysis_id final; then
  jq -cn --arg analysis_id final --arg status "${summary_status}" \
    --argjson returncode "${summary_returncode}" --arg summary_path "${SUMMARY}" \
    '{record_type:"orbitsparse_research_analysis_v1",analysis_id:$analysis_id,
      analyzer:"scripts/summarize_research_matrix.py",status:$status,
      returncode:$returncode,summary_path:$summary_path,
      claim_eligible:false,sota_claim_status:"SOTA_HOLD"}' | append_event
fi

if ! record_exists orbitsparse_research_campaign_complete_v1 completion_id complete; then
  summary=$(jq -sc '
    {capability_pass:([.[]|select(.record_type=="orbitsparse_research_capability_v1" and .status=="PASS")]|length),
     capability_hold:([.[]|select(.record_type=="orbitsparse_research_capability_v1" and .status=="HOLD")]|length),
     correctness_companions:([.[]|select(.record_type=="orbitsparse_research_correctness_v1")]|length),
     timing_pairs:([.[]|select(.record_type=="orbitsparse_research_pair_v1")]|length),
     valid_pairs:([.[]|select(.record_type=="orbitsparse_research_pair_v1" and .valid_pair==true)]|length),
     custatevec_pairs:([.[]|select(.record_type=="orbitsparse_research_pair_v1" and .baseline.backend=="custatevec_ex")]|length),
     dense_fallback_pairs:([.[]|select(.record_type=="orbitsparse_research_pair_v1" and .baseline.backend=="in_tree_dense_exact")]|length)}' \
    "${RECORDS}")
  jq -cn --arg completion_id complete --arg job_id "${SLURM_JOB_ID}" \
    --arg timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson summary "${summary}" \
    --arg analysis_status "${summary_status}" --argjson analysis_returncode "${summary_returncode}" \
    '{record_type:"orbitsparse_research_campaign_complete_v1",completion_id:$completion_id,
      job_id:$job_id,timestamp_utc:$timestamp,summary:$summary,
      analysis_status:$analysis_status,analysis_returncode:$analysis_returncode,
      status:(if $analysis_status=="PASS" then "COMPLETE_DISCOVERY" else "HOLD" end),
      automatic_resubmission:false,prototype_mode:true,claim_eligible:false}' | append_event
fi

jq -c 'select(.record_type=="orbitsparse_research_campaign_complete_v1")' "${RECORDS}" | tail -1
echo "ORBITSPARSE_RESEARCH_MATRIX_COMPLETE run_dir=${RUN_DIR} records=${RECORDS} summary=${SUMMARY} analysis_status=${summary_status}"
