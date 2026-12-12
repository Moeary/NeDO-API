# Optional AscendC GELU for NeDO

[中文](README.md) · [Standard setup](../../README.en.md) · [Ascend measurements](https://huggingface.co/Moear/NeDO-Ascend)

This experiment combines the five device kernels in `(0.5*x) * (1 + erf(x/sqrt(2)))` into one. It preserves the FP32 operation order, model weights and Warp CPU physics. The standard service does not build an extension. NVIDIA users can follow the [CUDA instructions](../../README.en.md).

## Requirements

- Tested with Linux ARM64, an `Ascend910_9362` device, CANN 9.2.1, Bisheng 15.0.5, torch 2.12.0+cpu and torch-npu 2.12.0.post3. Compilation targets `dav-2201`. The external CANN installation must include the compiler, AscendC headers and libraries.
- The extension uses internal torch-npu C++ interfaces. Other versions and chips are unverified. Startup checks the chip and framework versions. Graph replay must be enabled. The kernel accepts contiguous FP32 inference tensors on logical NPU 0.
- Use a checkout containing this directory. The v1.0.0 source tag predates the experiment. Compose uses the original [pinned image](../../docs/images.json) and mounts these sources read-only.
- Only run trusted code. The non-root container user compiles the C++ and AscendC sources at each start, then loads the newly built library. A normal shutdown frees the private temporary build directory. No extension binary is bundled.

## Start and revert

Follow the [Ascend setup](../../README.en.md) to configure the service token, idle chip, device group and CANN mount. Before changing an existing service, finish all jobs and download their results. Switching configurations recreates the container and discards transient jobs.

Run from the repository root in one Bash session.

```bash
export NEDO_NPU_GRAPH=1
export COMPOSE_FILE=compose.yaml:compose.verified.yaml:experiments/ascendc_gelu/compose.yaml
docker compose --profile ascend config --images
docker compose --profile ascend up -d --wait --wait-timeout 600 ascend
docker compose --profile ascend exec -T ascend python -m scripts.smoke
```

Open the [local interface](http://127.0.0.1:19118/). Authenticated `GET /v1/info` reports `"activation": "ascendc-erf-gelu"` and `"activation_bit_check": true`. Preflight checks FP32 bits on an empty tensor, signed zeros, a short tail, a 65,537-point grid, a random 625 × 384 matrix and graph replays with changed inputs. Compilation errors or failed checks prevent startup. Inspect `docker compose --profile ascend logs ascend` if needed.

To restore the default activation in the same image, run the following commands.

```bash
export COMPOSE_FILE=compose.yaml:compose.verified.yaml
docker compose --profile ascend up -d --wait --wait-timeout 600 ascend
docker compose --profile ascend exec -T ascend python -m scripts.smoke
```

## Reproduce the comparison

On a dedicated idle test service, run the same [model card benchmark](https://huggingface.co/Moear/NeDO-Ascend) twice per configuration. Keep `API_TOKEN` exported. Change the port if you mapped a different host port.

```bash
hf download Moear/NeDO-Ascend --local-dir ../nedo-bench
pixi exec --spec python=3.12 --spec numpy python ../nedo-bench/benchmark.py --port 19118
```

| Loopback HTTP, 625 vertices, 48 frames | Standard graph | Fused GELU | Median time saved |
| --- | ---: | ---: | ---: |
| long, 2,800 updates | 4.388 s | 4.221 s | 3.83% |
| long2x, 5,600 updates | 7.598 s | 7.311 s | 3.77% |

On 2026-12-12 a single 910C chip ran fused, standard, standard and fused configurations in that order. Each batch had one warm-up and three timed requests per case. The table pools six measurements per configuration. Times include 50 ms polling and the NPZ download. They exclude startup, compilation and result comparison. Both fused batches used the same kernel and self-test. The last batch moved temporary build directory management into the service. All 32 solves including warm-ups reproduced the supplied Ascend coordinates exactly. Further checks covered restart, cancellation during a solve, subsequent requests and 129 MDD playback samples in Blender 5.2.5.

In separate tests the median synchronized 625-vertex network replay went from 424.00 to 388.43 µs. All 38 activation cases and 48 network outputs matched the earlier Ascend implementation bit for bit. An alternative formulation using `erfc` improved activation accuracy for negative inputs while changing 47 frames in each long case. This extension uses the validated `erf` formulation.

[Startup](start.sh) · [Compiler invocation](build.sh) · [Kernel](kernel.asc) · [PyTorch registration](register.cpp) · [Service entry point](server.py)
