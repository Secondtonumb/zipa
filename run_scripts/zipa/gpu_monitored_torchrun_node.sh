#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
EXP_DIR="${EXP_DIR:?EXP_DIR is required}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-5}"
host="$(hostname)"
monitor_dir="${EXP_DIR}/gpu_monitor"
monitor_file="${monitor_dir}/${host}.csv"
mkdir -p "${monitor_dir}"

{
  echo "timestamp,node,index,name,memory_total_mib,memory_used_mib,gpu_util_percent,memory_util_percent,power_watts"
  while true; do
    timestamp="$(date -Is)"
    nvidia-smi \
      --query-gpu=index,name,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw \
      --format=csv,noheader,nounits |
      while IFS= read -r row; do
        echo "${timestamp},${host},${row}"
      done
    sleep "${MONITOR_INTERVAL}"
  done
} >> "${monitor_file}" 2>&1 &
monitor_pid=$!

cleanup() {
  kill "${monitor_pid}" 2>/dev/null || true
  wait "${monitor_pid}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

bash "${ZIPA_ROOT}/run_scripts/zipa/torchrun_node.sh"
