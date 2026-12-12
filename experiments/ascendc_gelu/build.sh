#!/usr/bin/env bash
# The caller selects a new private build directory on each start.
set -euo pipefail
root=${ASCEND_HOME_PATH:?CANN is required}
for cmd in bisheng g++ python; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd. Use the regular image configuration." >&2; exit 2; }
done
site=$(python -c 'import site; print(site.getsitepackages()[0])')
pt="$site/torch"
npu="$site/torch_npu"
pinc=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
src=$(dirname "$(realpath "$0")")
echo "Building the optional AscendC GELU for dav-2201" >&2
bisheng -x asc --npu-arch=dav-2201 -std=c++17 -O2 -fPIC -I"$root/asc/include" \
    -c "$src/kernel.asc" -o kernel.o
g++ -std=c++17 -O1 -fPIC -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$pt/include" -I"$pt/include/torch/csrc/api/include" -I"$npu/include" \
    -I"$root/include" -I"$pinc" -c "$src/register.cpp" -o host.o
g++ -shared -o erf_gelu.so host.o kernel.o \
    -L"$pt/lib" -L"$npu/lib" -L"$root/lib64" -Wl,-rpath,"$pt/lib:$npu/lib:$root/lib64" \
    -ltorch_npu -ltorch_cpu -ltorch -lc10 -ltiling_api -lplatform \
    -lascendc_runtime -lascendcl -lruntime -lstdc++ -ldl
