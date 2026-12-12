# NeDO-API

[简体中文](README.md) · [HTTP v1](HTTP_API.md) · [Blender add-on](https://github.com/Moeary/Blender-Kimodo-NeDO) · [Ascend materials](https://huggingface.co/Moear/NeDO-Ascend)

NeDO-API runs the [Neural Deformable Optimizer](https://github.com/zhojyu/nedo) as a single-device cloth solver. The Blender add-on samples panels, seams, pins and collision meshes. Submit an NPZ and retrieve vertex positions in metres, in Blender Z-up coordinates, with optional half-frame samples. Motion generation and rig retargeting remain separate.

![Cloth simulation and downloads in the NeDO-API web interface](docs/web.png)

## Try a simulation

Install Git and [Pixi](https://pixi.sh/). On a CUDA-capable x86-64 Windows or Linux host, run the following commands. Allow disk space for PyTorch and its runtime libraries.

```sh
git clone https://github.com/Moeary/NeDO-API.git
cd NeDO-API
pixi install --locked
pixi run --locked prepare
pixi run --locked serve
```

Open [the local page](http://127.0.0.1:19118/). Leave the file field empty to use the [synthetic sample](examples/pinned.npz), a 10 × 10 grid with ten pinned vertices and four frames. Choose an iteration count, enable half frames if needed, preview the result and download it. The page uses the same origin as the API. For your own scene, export an NPZ from the [Blender add-on](https://github.com/Moeary/Blender-Kimodo-NeDO) or select its HTTP backend.

In a second terminal, run `pixi run --locked smoke` to check real submissions, progress, network call counts, pinned vertices, downloads and cleanup. The default address is `127.0.0.1:19118`. Press Ctrl+C in the server terminal to stop it.

## Backends

| Platform and locked dependencies | Execution |
|---|---|
| Windows / Linux x86-64, PyTorch 2.14.1+cu126, Warp 1.20 | CUDA physics and learned optimizer with upstream CUDA Graph and Triton |
| Linux ARM64, PyTorch 2.12 CPU, torch-npu 2.12.0.post3, Warp 1.18 | CPU Warp physics and contacts, FP32 learned optimizer on one logical `npu:0` |

`NEDO_BACKEND=auto` tries CUDA first, then Ascend with exactly one visible chip. Platforms select different targets from one `pixi.lock`. Each process loads one model on a single solver thread. To use more devices, start separate instances with different ports and limit the devices visible to each. For explicit selection, run `pixi run --locked serve --backend cuda --port 19118`. Startup fails if no matching device is available.

CUDA needs an NVIDIA driver compatible with PyTorch, Warp and graph execution. Check `nvidia-smi` and `CUDA_VISIBLE_DEVICES` if the device is unavailable. Floating-point reduction order can vary on CUDA, so repeated long trajectories can differ.

Ascend uses static graph replay, precomputed neighborhoods, packed transfers in each direction and cached CPU Warp launches. It keeps FP32, disables HF32 matrix multiplication and retains erf-based GELU. Set `NEDO_NPU_GRAPH=0` for eager inference. CPU contacts and dense subframe sampling can still account for substantial runtime.

## Verified images and performance

We tested the public image with Docker Compose on an Ascend 910C using 625 vertices and 48 frames. With graph replay enabled, 2,800 network calls went from **8.359 s to 4.441 s** and 5,600 calls went from **15.590 s to 7.600 s**. Each time is the median of three loopback requests after one warm-up, from submission through NPZ download. Both results exactly matched their Ascend FP32 reference coordinates. See [Hugging Face](https://huggingface.co/Moear/NeDO-Ascend) for the cross-device comparison, fixtures and reproduction script.

The [image manifest](docs/images.json) links the builds and digests. Both images support anonymous pulls. A CPU runner tested the CUDA image's initial install and offline restart. NVIDIA hardware inference used the Pixi source environment. The [Blender integration test](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md) ran NeDO and [Kimodo-API](https://github.com/Moeary/Kimodo-API) on separate Ascend cards.

To pin these builds, run `export COMPOSE_FILE=compose.yaml:compose.verified.yaml` in Bash at the repository root. The [Compose override](compose.verified.yaml) selects images by digest. Keep the other steps unchanged. Use `unset COMPOSE_FILE` to return to tags.

An optional [AscendC GELU extension](experiments/ascendc_gelu/README.en.md) is available for `Ascend910_9362`, a complete CANN 9.2.1 toolkit and the pinned image. It replaces five device kernels per activation with one. Across two long cases, the median HTTP time dropped by a further 3.8% relative to the default graph path. The experiment builds locally at container startup and is disabled by default.

## Docker Compose

Image tags are `ghcr.io/moeary/nedo-api:cuda` and `ghcr.io/moeary/nedo-api:ascend`. Run the examples from the repository root. You can also build locally on the corresponding architecture. Compose publishes port `19118` on host loopback only. The process inside the container binds `0.0.0.0` and requires a token. These Bash commands read a previously generated random token without echoing it and make it available to Compose as a secret. Keep the token out of command arguments and source control.

```sh
read -rs -p 'API token: ' API_TOKEN
echo
export API_TOKEN
```

### NVIDIA

Use an x86-64 Linux host with NVIDIA GPU support for Docker. The Ubuntu 24.04 bootstrap image includes Pixi, the lock file, the application and the verified upstream model. On first launch, the user's machine downloads CUDA, PyTorch and Warp packages directly from their package sources according to the lock file. Allow network access and sufficient storage. The server starts listening after installation. Select an idle GPU.

```sh
export CUDA_DEVICE_ID=0
docker compose --profile cuda up cuda
```

UID 10001 installs the environment into `/opt/nedo/.pixi`. The named volume `nedo-cuda-env` persists this installation. Override its name with `NEDO_CUDA_VOLUME`. Later starts with the same image and lock file reuse the volume and can run offline. Restart to retry an interrupted download. Stop older instances sharing the volume before updating dependencies. For `docker run`, pass `-v nedo-cuda-env:/opt/nedo/.pixi` and keep Docker's default volume initialization enabled. A read-only or root-owned empty bind mount will prevent installation.

### Ascend

An ARM64 Linux host needs the Ascend driver, device nodes and DCMI. The service image expects an external CANN runtime. The example uses CANN 9.2.1. Check the physical device mapping with `npu-smi info -m` and verify availability with `npu-smi info`.

```sh
read -r -p 'Physical Ascend device ID: ' ASCEND_DEVICE_ID
export ASCEND_DEVICE_ID
export ASCEND_DEVICE_GID="$(stat -c %g "/dev/davinci$ASCEND_DEVICE_ID")"
export CANN_ROOT=/usr/local/Ascend/cann-9.2.1
```

Choose one CANN source.

1. For a host installation, set `export ASCEND_CANN_PATH=/usr/local/Ascend`. This directory must include `cann-9.2.1/set_env.sh` and the toolkit symlinks.
2. On a driver-only host with an existing CANN image you are authorized to use, run the one-time import below. It disables networking, refuses to pull the source image and copies the toolkit and compatibility links into an empty local volume. The default source is `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`. Override it with `CANN_IMAGE`. The default volume is `nedo-cann`. Use `NEDO_CANN_VOLUME` to select a new volume when upgrading.

```sh
unset ASCEND_CANN_PATH
docker compose --profile cann-init run --rm cann-init
```

After choosing a source, start the service. The toolkit, driver and DCMI are mounted read-only. The container runs as a non-root user, with access to the selected chip and management devices. The entrypoint loads `set_env.sh` and configures library paths.

```sh
docker compose --profile ascend up ascend
```

### Build locally

Run each command on its matching native architecture. Both builds fetch and verify upstream files and run HTTP tests as a non-root user without an accelerator. Ascend preinstalls the locked Python environment. CUDA prepares it on the user's host at first launch.

```sh
docker build --platform linux/amd64 -f Dockerfile.cuda -t ghcr.io/moeary/nedo-api:cuda .
docker build --platform linux/arm64 -f Dockerfile.ascend -t ghcr.io/moeary/nedo-api:ascend .
```

## Access and job lifetime

- Direct loopback access allows an empty token by default. Setting `API_TOKEN` or a read-only `API_TOKEN_FILE` requires `Authorization: Bearer …` on every API route. The public root serves a static page for entering the token. A non-loopback bind requires authentication. Access logs are disabled. Cross-origin browser requests and forwarding headers are rejected.
- For remote use, prefer `ssh -NT -L 127.0.0.1:19118:127.0.0.1:19118 user@server` and open the local address. A container still requires the token. For a public or LAN endpoint, terminate TLS at an HTTPS proxy, preserve Host, Origin and Authorization, strip `Forwarded`, `X-Forwarded-*` and `X-Real-IP`, and set `NEDO_PUBLIC_ORIGIN=https://cloth.example.org`. Preserve an accurate Content-Length. Restrict source networks, rates and upload size.
- Jobs are temporary. The service retains up to four jobs. Keep polling while queued or running. Jobs may be cancelled after 90 seconds without contact. Download first, then DELETE. Finished jobs expire after 300 idle seconds. Shutdown cancels unfinished jobs. Run a single Uvicorn worker.
- See [HTTP_API.md](HTTP_API.md) for file, frame, vertex and budget limits. Use trusted simulation inputs. Complex or degenerate geometry may still exceed available device memory.

## Model and tests

`prepare` reads [upstream revision 50b39c7](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c) and verifies the source, configuration, license and `2026-12-08.pt`. Ascend then applies the [compatibility patch](third_party/portable.patch). Images include the verified model. A source install downloads it once. To prepare offline from an existing Git checkout containing that commit, run `pixi run --locked prepare --source /path/to/nedo`. The original checkout stays untouched.

```sh
pixi run --locked test
pixi run --locked smoke --self-test
```

The first command checks access controls and job management against a temporary HTTP server without a model or accelerator. The second starts a temporary service on real hardware and checks 192 and 96 network calls. Regenerate the sample with `examples/make_pinned.py`. Hosts with a local CANN container can also use the [isolated check](HTTP_API.md#isolated-check).

[Hardware validation](docs/validation.json) includes two synthetic 625-vertex, 48-frame cases and their input SHA-256 values. Ascend was compared to the previous FP32 path. CUDA and its previous default worker were each run four times. [Reproduction](HTTP_API.md#reproduction) explains how to compare repeated solves on the same input.

This project uses the [Apache-2.0 license](LICENSE). See [Third-party notices](THIRD_PARTY_NOTICES.md) for the upstream authors, original license, patch scope and model checksum.
