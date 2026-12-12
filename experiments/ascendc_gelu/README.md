# 可选的 AscendC 融合 GELU

[English](README.en.md) · [常规安装](../../README.md) · [测量与误差](https://huggingface.co/Moear/NeDO-Ascend)

适用于希望进一步减少 NeDO 网络分派的 Ascend 910C 用户。这个实验把 `(0.5*x) * (1 + erf(x/sqrt(2)))` 的 5 个设备内核合成 1 个。权重、FP32 计算顺序和 Warp CPU 物理路径不变。常规部署不编译扩展。NVIDIA 用户请沿用 [CUDA 路径](../../README.md#nvidia)。

## 使用条件

- 实测平台为 Linux ARM64、设备名 `Ascend910_9362`、CANN 9.2.1、毕昇 15.0.5、PyTorch 2.12.0+cpu、torch-npu 2.12.0.post3。构建目标为 `dav-2201`。需要完整工具包中的编译器、AscendC 头文件和运行库。外接 CANN 只有运行库时请使用常规配置。
- 代码依赖 torch-npu 的内部 C++ 接口。其他硬件、版本及二进制接口未经验证。启动时会核对芯片名、torch 和 torch-npu 版本。需要 `NEDO_NPU_GRAPH=1`。算子仅接受推理使用的连续 FP32 张量。
- 使用带有本目录的仓库版本。v1.0.0 源码标签发布时尚无此实验。Compose 仍按 [原镜像摘要](../../docs/images.json)拉取 v1.0.0 运行环境。只有额外挂载本目录才启用扩展。
- 启动时以容器的普通用户编译本目录的 C++ 与 AscendC 源码，加载本次构建的动态库。请只运行可信来源。每次重启均需重新编译，构建目录在服务正常退出时释放。仓库和镜像均未预置扩展二进制。

## 启动与回退

先按 [Compose 指南](../../README.md#ascend)配置服务令牌、空闲物理芯片、设备组和 CANN 挂载。已在使用服务时，请等当前任务全部完成并下载结果，再切换配置。切换会重建该 Compose 项目的容器，尚未下载的作业会丢失。

在仓库根目录的同一 Bash 终端中执行。先确认没有其他服务使用指定芯片。

```bash
export NEDO_NPU_GRAPH=1
export COMPOSE_FILE=compose.yaml:compose.verified.yaml:experiments/ascendc_gelu/compose.yaml
docker compose --profile ascend config --images
docker compose --profile ascend up -d --wait --wait-timeout 600 ascend
docker compose --profile ascend exec -T ascend python -m scripts.smoke
```

访问 [本地网页](http://127.0.0.1:19118/)。认证后的 `GET /v1/info` 应同时返回 `"activation": "ascendc-erf-gelu"` 与 `"activation_bit_check": true`。启动前自检涵盖空输入、带符号零、尾块、65,537 个网格值、625 × 384 随机张量和更换输入后的图回放。自检按 FP32 位模式比较，失败会中止启动。若编译或检查未通过，可查看 `docker compose --profile ascend logs ascend`。

恢复同一镜像的默认配置无需重新下载权重。

```bash
export COMPOSE_FILE=compose.yaml:compose.verified.yaml
docker compose --profile ascend up -d --wait --wait-timeout 600 ascend
docker compose --profile ascend exec -T ascend python -m scripts.smoke
```

## 复测

在单独的测试实例上，使用[模型卡](https://huggingface.co/Moear/NeDO-Ascend)的输入、参考坐标和 `benchmark.py`。保留 `API_TOKEN`，每种配置运行两轮。使用自定义端口时将 `--port` 改为对应的宿主端口。

```bash
hf download Moear/NeDO-Ascend --local-dir ../nedo-bench
pixi exec --spec python=3.12 --spec numpy python ../nedo-bench/benchmark.py --port 19118
```

| 本机 HTTP 请求 | 默认图回放 | 融合 GELU | 中位用时减少 |
| --- | ---: | ---: | ---: |
| long，625 顶点，48 帧，2,800 次更新 | 4.388 s | 4.221 s | 3.83% |
| long2x，同一规模，5,600 次更新 | 7.598 s | 7.311 s | 3.77% |

2026-12-12 在同一颗 910C 上按融合、默认、默认、融合的顺序测试。每轮每个样例各预热 1 次、测量 3 次。上表合并每种配置的 6 次正式测量取中位数。计时含 50 毫秒状态轮询和完整 NPZ 下载，不含启动、编译及结果比对。首轮与末轮使用同一算子和启动自检，末轮改由服务进程管理临时构建目录。含预热在内的 32 次求解均与两份昇腾参考坐标逐值相同。另测了容器重启、运行中取消、后续请求和 Blender 5.2.5 的 129 个 MDD 回放样本。不同负载的收益会变化。

单独的 625 点整网同步回放中位数从 424.00 降至 388.43 微秒。38 组激活和 48 组网络输出与原昇腾实现逐位相同。控制实验中，使用 `erfc` 改善了负数区间的数学精度，但两组长样例各改变 47 帧。此选项仅使用保留原结果的 `erf` 版。

[构建入口](start.sh) · [本地编译](build.sh) · [算子](kernel.asc) · [PyTorch 注册](register.cpp) · [独立服务入口](server.py)
