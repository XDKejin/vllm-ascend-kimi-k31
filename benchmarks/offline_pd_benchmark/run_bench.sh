#!/usr/bin/env bash
# Extra arguments after prefill/decode/all are passed unchanged to vllm_infer.py.
set -euo pipefail
CONTAINER=${CONTAINER:-vllm-ascend-bench}
MODE=${1:-all}
shift || true
WORK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if [[ ! -f /.dockerenv ]]; then
    env_args=()
    for key in ASCEND_RT_VISIBLE_DEVICES QRUN_JOB_ID QRUN_ASSIGNED_CARDS PREFILL_YAML DECODE_YAML; do
        [[ ! -v $key ]] || env_args+=(-e "$key=${!key}")
    done
    exec docker exec "${env_args[@]}" -w "$WORK_DIR" "$CONTAINER" bash "$WORK_DIR/run_bench.sh" "$MODE" "$@"
fi

# A lease wrapper may already have loaded a matching CANN/custom-op runtime.
if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    set +u
    for toolkit in /usr/local/Ascend/cann-* /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest; do
        if [[ -f $toolkit/set_env.sh ]]; then
            source "$toolkit/set_env.sh"
            break
        fi
    done
    set -u
fi
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$(awk '$2=="00000000"{print $1; exit}' /proc/net/route)}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
cd "$WORK_DIR"
mkdir -p logs

run_case() {
    local config=$1
    shift
    local tag
    tag=$(basename "$config" .yaml)_$(date +%Y%m%d_%H%M%S)
    python3 -u vllm_infer.py --config "$config" "$@" 2>&1 | tee "logs/$tag.log"
}
case "$MODE" in
    prefill) run_case "${PREFILL_YAML:-config/kimi_k3_prefill_only_8p.yaml}" "$@" ;;
    decode) run_case "${DECODE_YAML:-config/kimi_k3_decode_only_8p.yaml}" "$@" ;;
    all) run_case "${PREFILL_YAML:-config/kimi_k3_prefill_only_8p.yaml}" "$@"
         run_case "${DECODE_YAML:-config/kimi_k3_decode_only_8p.yaml}" "$@" ;;
    *) echo "Usage: $0 {prefill|decode|all} [vllm_infer.py args]" >&2; exit 2 ;;
esac
