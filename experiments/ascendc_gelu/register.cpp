#include <torch/library.h>
#include <ATen/ATen.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" void launch_erf_gelu(void *, void *, void *, uint32_t, uint32_t, uint32_t, uint32_t);

struct Hardware {
    uint32_t cores;
    uint64_t ub;
    Hardware() {
        auto *p = platform_ascendc::PlatformAscendCManager::GetInstance();
        TORCH_CHECK(p, "platform information unavailable");
        cores = p->GetCoreNumAiv();
        p->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
        TORCH_CHECK(cores > 0 && ub >= 4096, "invalid platform information");
    }
};

static const Hardware &hardware() {
    static const Hardware data;
    return data;
}

at::Tensor erf_gelu(const at::Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kFloat && x.is_contiguous() && x.device().index() == 0,
                "expected a contiguous FP32 input on npu:0");
    TORCH_CHECK(!x.requires_grad() && x.numel() <= INT32_MAX, "inference inputs only");
    auto y = at::empty_like(x);
    if (!x.numel()) return y;
    const uint32_t n = x.numel();
    const auto &hw = hardware();
    const uint32_t span = ((n + hw.cores * 128 - 1) / (hw.cores * 128)) * 128;
    const uint32_t tile = std::min<uint32_t>(span, hw.ub / 32 / 128 * 128);
    const uint32_t cores = (n + span - 1) / span;
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream();
    auto src = x.data_ptr();
    auto dst = y.data_ptr();
    at_npu::native::OpCommand::RunOpApi("NeDOErfGelu", [=]() {
        launch_erf_gelu(stream, src, dst, n, cores, span, tile);
        return 0;
    });
    return y;
}

TORCH_LIBRARY(nedo_experiment, m) {
    m.def("erf_gelu(Tensor x) -> Tensor");
    m.def("platform() -> (int, int)", []() -> std::tuple<int64_t,int64_t> {
        return {hardware().cores, hardware().ub};
    });
}
TORCH_LIBRARY_IMPL(nedo_experiment, PrivateUse1, m) {
    m.impl("erf_gelu", TORCH_FN(erf_gelu));
}
