# NeDO-API

[English](README.en.md) · [HTTP v1](HTTP_API.md) · [Blender 插件](https://github.com/Moeary/Blender-Kimodo-NeDO) · [Ascend 适配资料](https://huggingface.co/Moear/NeDO-Ascend)

NeDO-API 把 [Neural Deformable Optimizer](https://github.com/zhojyu/nedo) 封装为单设备布料求解服务。Blender 插件负责采样衣片、缝线、锚点和碰撞网格，服务接收 NPZ，返回米制、Z 轴向上的整帧顶点和可选半帧顶点。动作生成与骨骼重定向留在各自工具中。

![NeDO-API 网页中的布料模拟与下载](docs/web.png)

## 先跑一个样例

安装 Git 和 [Pixi](https://pixi.sh/)。在支持 CUDA 的 Windows 或 Linux x86-64 主机上执行以下命令。首次安装会下载 PyTorch 和运行库，请留出足够的磁盘空间。

```sh
git clone https://github.com/Moeary/NeDO-API.git
cd NeDO-API
pixi install --locked
pixi run --locked prepare
pixi run --locked serve
```

打开 [本机网页](http://127.0.0.1:19118/)。不选文件即可使用[合成样例](examples/pinned.npz)。该样例是 10 × 10 的网格，固定一排 10 个点，共 4 帧。可调迭代次数、选择半帧、查看预览并下载结果。网页与 API 同源，页面资源随服务提供。自己的场景请从 [Blender 插件](https://github.com/Moeary/Blender-Kimodo-NeDO) 导出 NPZ，也可在插件内直接使用 HTTP 后端。

第二个终端执行 `pixi run --locked smoke`，验证真实请求、进度、调用次数、固定点、下载和释放。服务默认监听 `127.0.0.1:19118`。在启动终端按 Ctrl+C 停止。

## 选择后端

| 平台和锁定依赖 | 路径 |
|---|---|
| Windows / Linux x86-64，PyTorch 2.14.1+cu126、Warp 1.20 | CUDA 上执行物理与学习优化器，保留上游 CUDA Graph 和 Triton |
| Linux ARM64，PyTorch 2.12 CPU、torch-npu 2.12.0.post3、Warp 1.18 | CPU Warp 处理物理与接触，单个逻辑 `npu:0` 上执行 FP32 学习优化器 |

`NEDO_BACKEND=auto` 优先选择可用的 CUDA，其次选择仅暴露一个芯片的 Ascend。两个平台使用同一份 `pixi.lock` 的不同目标。单进程只加载一个模型，一个求解线程串行用卡。需要多个设备时，请启动独立实例并分别限制可见设备、分配端口。可用 `pixi run --locked serve --backend cuda --port 19118` 显式指定。启动时找不到匹配设备会报错。

CUDA 需要兼容 PyTorch、Warp 和图执行的 NVIDIA 驱动。安装锁定环境后若设备不可用，先检查 `nvidia-smi` 以及 `CUDA_VISIBLE_DEVICES`。默认 CUDA 浮点归约的顺序可能随运行变化，长轨迹不保证逐位相等。

Ascend 使用静态图重放、预计算邻接、每方向一次打包传输和 CPU Warp 启动缓存。模型以 FP32 运行，关闭矩阵乘的 HF32，保留基于 erf 的 GELU。设 `NEDO_NPU_GRAPH=0` 可回到逐次执行路径。物理仍消耗 CPU，复杂碰撞和稠密子帧会延长运行时间。

## 已验证的镜像与性能

在 Ascend 910C 上用 Docker Compose 部署公开镜像，固定 625 个顶点、48 帧。打开静态图回放后，2,800 次网络调用由 **8.359 秒降至 4.441 秒**，5,600 次由 **15.590 秒降至 7.600 秒**。计时从本机提交到完整 NPZ 下载，每组预热 1 次后取 3 次中位数。两组结果与原 Ascend FP32 参考坐标逐值相同。跨设备精度、输入和复测脚本见 [Hugging Face](https://huggingface.co/Moear/NeDO-Ascend)。

[镜像清单](docs/images.json)列出构建记录与摘要。两个平台均已匿名拉取。CUDA 镜像在无 GPU 的 CI 环境通过首次安装和离线重启测试，NVIDIA 实卡推理使用 Pixi 源码环境验证。两张不同的昇腾卡分别运行本服务和 [Kimodo-API](https://github.com/Moeary/Kimodo-API)，已通过 [Blender 动作驱动布料测试](https://github.com/Moeary/Blender-Kimodo-NeDO/blob/main/docs/validation.md)。

如需锁定复测版本，在仓库根目录的 Bash 中先执行 `export COMPOSE_FILE=compose.yaml:compose.verified.yaml`，让 [Compose 覆盖文件](compose.verified.yaml)按摘要选择镜像。其余步骤不变。恢复标签方式用 `unset COMPOSE_FILE`。

如果使用 `Ascend910_9362`、完整的 CANN 9.2.1 工具包与下方固定版本镜像，可选用 [AscendC 融合 GELU](experiments/ascendc_gelu/README.md)。它把一次激活的 5 个设备内核合为 1 个。在已开启图回放的基础上，两组长样例的 HTTP 中位用时又缩短了约 3.8%。这个实验在容器启动时本地编译，默认关闭。

## Docker Compose

镜像标签为 `ghcr.io/moeary/nedo-api:cuda` 和 `ghcr.io/moeary/nedo-api:ascend`。从仓库根运行以下示例。也可在匹配架构上按下方命令本地构建。Compose 默认只向宿主机回环地址发布 `19118`。容器内部监听 `0.0.0.0`，必须提供令牌。以下 Bash 示例从终端静默读入预先生成的随机令牌，通过 Compose secret 挂载。请勿把它写进仓库或命令行。

```sh
read -rs -p 'API token: ' API_TOKEN
echo
export API_TOKEN
```

### NVIDIA

Linux x86-64 主机需要 Docker 的 NVIDIA GPU 支持。Ubuntu 24.04 启动镜像只预置 Pixi、锁文件、应用和校验过的上游模型。CUDA、PyTorch 和 Warp 包由用户机器在首次启动时从各自的软件源按锁文件下载。首次启动需要网络和足够的存储空间，安装完成前服务不会监听端口。选择一张空闲卡。

```sh
export CUDA_DEVICE_ID=0
docker compose --profile cuda up cuda
```

容器以 UID 10001 在 `/opt/nedo/.pixi` 安装环境。默认命名卷 `nedo-cuda-env` 保存安装结果，可通过 `NEDO_CUDA_VOLUME` 改名。同一镜像、同一锁文件的后续启动直接复用该卷，可离线运行。首次下载中断时重新启动即可重试。升级涉及依赖变化时会重新安装，请先停止使用该卷的旧实例。若用 `docker run`，请显式添加 `-v nedo-cuda-env:/opt/nedo/.pixi`，保留 Docker 的默认卷初始化行为。不要用不可写的空宿主目录覆盖它。

### Ascend

Linux ARM64 主机需要驱动、设备节点和 DCMI。服务镜像不含 CANN。下面使用 CANN 9.2.1。请先运行 `npu-smi info -m` 核对物理芯片编号，并用 `npu-smi info` 确认资源可用。

```sh
read -r -p 'Physical Ascend device ID: ' ASCEND_DEVICE_ID
export ASCEND_DEVICE_ID
export ASCEND_DEVICE_GID="$(stat -c %g "/dev/davinci$ASCEND_DEVICE_ID")"
export CANN_ROOT=/usr/local/Ascend/cann-9.2.1
```

下面两种方式任选其一。

1. 宿主机已装 CANN 时，设置 `export ASCEND_CANN_PATH=/usr/local/Ascend`。该目录应包含 `cann-9.2.1/set_env.sh` 及 CANN 自带的软链接。
2. 仅有驱动和本机已有、可合法使用的 CANN 镜像时，运行下面的初始化命令。它禁用网络，拒绝拉取源镜像，仅向空的本地 Docker 卷复制工具包和兼容链接。默认源为 `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`，可设置 `CANN_IMAGE` 替换。默认卷名为 `nedo-cann`，升级时可另设 `NEDO_CANN_VOLUME`，避免覆盖已有内容。

```sh
unset ASCEND_CANN_PATH
docker compose --profile cann-init run --rm cann-init
```

选定一种来源后启动服务。工具包、宿主驱动和 DCMI 都以只读方式挂载。容器以非 root 用户运行，只暴露选中的芯片和管理节点，启动脚本加载 `set_env.sh` 并补齐动态库搜索路径。

```sh
docker compose --profile ascend up ascend
```

### 本地构建

每条命令在对应的原生架构上执行。两个构建都会下载并校验上游文件，以非 root 用户运行无需加速卡的 HTTP 测试。Ascend 预装锁定的 Python 环境，CUDA 在用户主机首次运行时准备环境。

```sh
docker build --platform linux/amd64 -f Dockerfile.cuda -t ghcr.io/moeary/nedo-api:cuda .
docker build --platform linux/arm64 -f Dockerfile.ascend -t ghcr.io/moeary/nedo-api:ascend .
```

## 接入、安全与生命周期

- 默认本机直连可免令牌。设置 `API_TOKEN` 或指向只读文件的 `API_TOKEN_FILE` 后，所有 API 均要求 `Authorization: Bearer …`。根路径只返回静态网页，便于输入令牌。非回环监听必须启用认证。服务禁用访问日志，拒绝来路不符的浏览器请求和代理转发头。
- 远程优先使用 `ssh -NT -L 127.0.0.1:19118:127.0.0.1:19118 user@server`，随后访问本机地址。Docker 场景仍需令牌。局域网或公网应由 HTTPS 反向代理终结 TLS，保留原始 Host、Origin、Authorization，删除 `Forwarded`、`X-Forwarded-*` 和 `X-Real-IP`，设置 `NEDO_PUBLIC_ORIGIN=https://cloth.example.org`。代理须保留准确的 Content-Length。请限制网络来源、请求速率和上传大小。
- 任务为临时数据。最多保留 4 个作业，排队或运行期间保持轮询，失联 90 秒后可取消。完成后先下载再 DELETE，空闲 300 秒自动清理。停止服务会取消未完成任务。请勿启用多进程 Uvicorn。
- 文件、帧数、顶点数、预算及所有接口约定见 [HTTP_API.md](HTTP_API.md)。只提交可信的模拟数据，复杂或退化几何仍可能超出设备内存。

## 模型与复测

`prepare` 固定读取 [上游版本 50b39c7](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c)，校验源码、配置、许可和 `2026-12-08.pt`，Ascend 构建再应用 [兼容补丁](third_party/portable.patch)。镜像自带已校验模型，源码安装只在首次准备时下载。已有含该提交的本地 Git 仓库时，用 `pixi run --locked prepare --source /path/to/nedo` 进行离线准备。不会更改原仓库。

```sh
pixi run --locked test
pixi run --locked smoke --self-test
```

第一条用临时 HTTP 服务测试权限和作业管理，无需模型或加速卡。第二条在已准备的真实设备上启动临时服务，分别验证 192 次和 96 次网络调用。`examples/make_pinned.py` 可重新生成公开样例。已有 CANN 容器的开发主机也可参考 [隔离复测](HTTP_API.md#isolated-check)。

实际设备上的[验证记录](docs/validation.json)包含 625 顶点、48 帧的两组合成测试及输入 SHA-256。Ascend 与其原 FP32 路径对照，CUDA 与旧默认 CUDA 路径各重复 4 次。可参照[误差复测](HTTP_API.md#reproduction)检查同一输入的多次运行结果。

项目使用 [Apache-2.0](LICENSE)。上游作者、原始许可、补丁范围及模型校验值见 [第三方说明](THIRD_PARTY_NOTICES.md)。
