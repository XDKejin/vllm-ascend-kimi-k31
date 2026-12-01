#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)

if [[ ${1:-} != --leased ]]; then
    container=${PD_CONTAINER:-k3_panchao}
    model=${MODEL_PATH:-/home/models/Kimi-K3-C8-112E}
    draft=${DRAFT_MODEL_PATH:-/home/z00940086/Kimi-K3-DSpark-Block5}
    container_root=${PD_CONTAINER_ROOT:-$root}
    mode=${PD_MODE:-serve}
    [[ $mode == serve || $mode == smoke ]] || { echo "PD_MODE must be serve or smoke" >&2; exit 2; }

    # The guard attributes container processes to the container's owner. A
    # root-owned lease does not authorize an owner's compute container.
    if [[ $(id -u) == 0 ]]; then
        owner=$(docker inspect --format '{{index .Config.Labels "owner"}}' "$container")
        [[ -n $owner && $owner != root ]] && id "$owner" >/dev/null || {
            echo "Container must have a valid non-root owner label" >&2; exit 2;
        }
        cd "$root"
        exec runuser -u "$owner" -- bash "$root/$(basename "$0")" "$@"
    fi

    # Check access and mounts before occupying an eight-card queue entry.
    docker inspect --format '{{.State.Running}}' "$container" | grep -qx true
    docker exec "$container" bash -c '
        set -e
        for name in pd_smoke.sh prefill_container.sh decode_container.sh pd_proxy.py; do
            test -r "$1/$name" || { echo "Missing container script: $1/$name" >&2; exit 1; }
        done
        for model in "$2" "$3"; do
            test -r "$model/config.json" || { echo "Missing model config: $model/config.json" >&2; exit 1; }
        done
    ' bash "$container_root" "$model" "$draft"

    # Queue one lease for the complete P/D pair. The leased phase receives
    # actual runtime device IDs from qrun-next; no physical IDs are fixed here.
    exec qrun-next run --num-cards 8 --name kimi-c8-p4d4 --timeout 1800 --detach -- \
        bash "$root/submit_pd.sh" --leased "$container" "$model" "$draft" \
        "${TOKENIZER_PATH:-$model}" "$container_root" "$mode" \
        "env_file=${PD_ENV_FILE:-}" "nic=${NIC_NAME:-}"
fi

[[ $# == 9 ]] || { echo "Invalid leased invocation" >&2; exit 2; }
: "${QRUN_JOB_ID:?submit this script through qrun-next}"
: "${ASCEND_RT_VISIBLE_DEVICES:?qrun-next did not assign devices}"
container=$2
leased_start=$SECONDS

# qrun and the model container have separate PID namespaces. Relay cancellation
# into the container and stop only processes carrying this lease's job tag.
cleanup() {
    local status=$?
    trap - EXIT
    trap '' TERM INT
    docker exec -i "$container" python3 - "$QRUN_JOB_ID" <<'PY' || status=1
import os
from pathlib import Path
import signal
import sys
import time

tag = ("QRUN_JOB_ID=" + sys.argv[1]).encode()

def stop(sig):
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            fd = os.pidfd_open(int(path.name))
        except OSError:
            continue
        try:
            if tag in (path / "environ").read_bytes().split(b"\0"):
                signal.pidfd_send_signal(fd, sig)
        except OSError:
            pass
        finally:
            os.close(fd)

stop(signal.SIGTERM)
time.sleep(2)
stop(signal.SIGKILL)
PY
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# qrun reserves devices without inspecting physical occupancy. Let recently
# stopped workers or a guard-cleaned unleased workload leave before loading.
mkdir -p "$root/runs"
snapshot="$root/runs/lease-$QRUN_JOB_ID.npu.txt"
until npu-smi info >"$snapshot" && python3 - "$snapshot" <<'PY'
import os
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
cards = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
sys.exit(0 if all(re.search(r"No running processes found in NPU " + re.escape(c) + r"\b", text) for c in cards) else 1)
PY
do
    ((SECONDS - leased_start < 120)) || { echo "Assigned devices still have running processes" >&2; exit 75; }
    echo "Waiting for assigned devices to become physically idle"
    sleep 5
done
runtime=$((1680 - SECONDS + leased_start))

docker exec \
    -e "QRUN_JOB_ID=$QRUN_JOB_ID" -e "QRUN_ASSIGNED_CARDS=${QRUN_ASSIGNED_CARDS:-}" \
    -e "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES" \
    -e "MODEL_PATH=$3" -e "DRAFT_MODEL_PATH=$4" -e "TOKENIZER_PATH=$5" \
    -e "PD_MODE=$7" -e "PD_ENV_FILE=${8#env_file=}" -e "NIC_NAME=${9#nic=}" -e TZ=Asia/Shanghai \
    "$container" \
    timeout --signal=TERM --kill-after=75s "${runtime}s" bash "$6/pd_smoke.sh" &
wait "$!"
