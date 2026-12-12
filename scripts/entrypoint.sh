#!/usr/bin/env bash
set -e
umask 077
if [[ "${NEDO_CUDA_BOOTSTRAP:-0}" == 1 ]]; then
    bash scripts/ensure-cuda.sh
fi
if [[ "${NEDO_BACKEND:-auto}" == ascend || -n "${CANN_ROOT:-}" ]]; then
    root=${CANN_ROOT:-/usr/local/Ascend/cann-9.2.1}
    if [[ ! -r "$root/set_env.sh" || ! -d /usr/local/Ascend/driver/lib64 ]]; then
        echo 'Mount a compatible CANN_ROOT and the host Ascend driver before starting NeDO.' >&2
        exit 2
    fi
    # set_env.sh is supplied by the local CANN installation and runs without privileges.
    source "$root/set_env.sh"
    export ASCEND_HOME_PATH="$root"
    export ASCEND_OPP_PATH="$root/opp"
    export LD_LIBRARY_PATH="$root/lib64:$root/lib64/plugin/opskernel:$root/lib64/plugin/nnengine:$root/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="/opt/nedo/.pixi/envs/default/bin:$PATH"
fi
exec python -m nedo_api "$@"
