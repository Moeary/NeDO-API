#!/usr/bin/env bash
# Offline checks inside an existing CANN image, using the project's locked environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-}
[[ "$mode" == npu || "$mode" == serve ]] || { echo 'Use npu or serve' >&2; exit 2; }
shift
root=$(pwd -P)
chip=${ASCEND_DEVICE_ID:?Select the physical Ascend chip first}
[[ "$chip" =~ ^[0-9]+$ ]] && [[ -c "/dev/davinci$chip" ]] || { echo 'Unknown Ascend chip' >&2; exit 2; }
if [[ "$(id -u)" == 0 ]]; then echo 'Use a non-root account with Docker access via sudo' >&2; exit 2; fi
image=${CANN_IMAGE:-quay.io/ascend/vllm-ascend:v0.32.0rc1-a3}
mapping=$(sudo npu-smi info -m)
board=$(awk -v chip="$chip" '$4 == chip && $1 ~ /^[0-9]+$/ {print $1}' <<< "$mapping")
[[ "$board" =~ ^[0-9]+$ ]] || { echo 'Cannot map the requested chip to a board' >&2; exit 1; }
status=$(sudo npu-smi info)
if ! grep -Fq "No running processes found in NPU $board " <<< "$status"; then
    echo "Board $board is busy or unavailable. No container started." >&2
    exit 1
fi
mkdir -p .cache/home
opts=()
if [[ "$mode" == serve ]]; then
    opts=(--name "nedo-api-$(id -u)-$chip")
    set -- -u -m nedo_api --uds .cache/http/nedo.sock
    echo "Private socket $root/.cache/http/nedo.sock" >&2
fi
sudo docker run --rm "${opts[@]}" --pull=never --network none --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" --shm-size 512m \
    --device "/dev/davinci$chip" --device /dev/davinci_manager --device /dev/devmm_svm \
    --device /dev/hisi_hdc --group-add "$(stat -c '%g' "/dev/davinci$chip")" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$root:$root:ro" -v "$root/.cache:$root/.cache" -w "$root" \
    -e "NEDO_NPU_GRAPH=${NEDO_NPU_GRAPH:-1}" \
    -e "HOME=$root/.cache/home" -e "WARP_CACHE_PATH=$root/.cache/warp" \
    -e "ASCEND_PROCESS_LOG_PATH=$root/.cache/home/ascend" -e "ASCEND_WORK_PATH=$root/.cache/home" \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -e "PATH=$root/.pixi/envs/default/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/bin" \
    --entrypoint "$root/.pixi/envs/default/bin/python" "$image" "$@"
