#!/usr/bin/env bash
# Compile reviewed source with the local CANN toolkit. Never load a supplied binary.
set -e
umask 077
cd /opt/nedo
root=${CANN_ROOT:?CANN_ROOT is required}
if [[ "$NEDO_BACKEND" != ascend || "${NEDO_NPU_GRAPH:-1}" != 1 || ! -r "$root/set_env.sh" ]]; then
    echo 'The experimental kernel requires Ascend, graph replay and a complete CANN toolkit.' >&2
    exit 2
fi
source "$root/set_env.sh"
export ASCEND_HOME_PATH="$root"
export ASCEND_OPP_PATH="$root/opp"
export LD_LIBRARY_PATH="$root/lib64:$root/lib64/plugin/opskernel:$root/lib64/plugin/nnengine:$root/opp/built-in/op_impl/ai_core/tbe/op_tiling:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/opt/nedo/.pixi/envs/default/bin:$PATH"
exec python -m ascendc_gelu.server
