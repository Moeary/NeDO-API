# NeDO HTTP v1

[简体中文](README.md) · [English](README.en.md) · [Open a local instance](http://127.0.0.1:19118/)

协议版本为 1。默认地址 `http://127.0.0.1:19118`。同一进程服务一个加速设备，模型和求解器由一个线程串行使用。客户端只上传数值 NPZ。任务不接收服务端文件名、模型路径或 Python 代码。

## 请求与认证

- `API_TOKEN` 与 `API_TOKEN_FILE` 二选一。配置令牌后，除 `GET /` 的静态页面外，所有接口都要求 `Authorization: Bearer <token>`。令牌使用不含空白的可打印 ASCII，建议随机生成至少 32 字节后用十六进制编码。请勿放入 URL、日志或场景。
- 未配置令牌时仅支持本机回环连接或明确启用的私有 Unix 套接字，Host 也必须是回环 IP 或 `localhost`。公开监听无令牌时拒绝启动。容器发布在宿主回环地址时仍须鉴权。
- 浏览器请求须同源。拒绝跨域 Origin、跨站请求，以及 `Forwarded`、`X-Forwarded-*`、`X-Real-IP` 等代理头。服务不信任代理推断的客户端地址。HTTPS 反向代理需设置精确的 `NEDO_PUBLIC_ORIGIN=https://cloth.example.org`，不含末尾斜杠或路径，保留该 Host 和浏览器 Origin，剥离转发头，不改写 API 路径。请勿把免令牌的本地实例通过代理公开。
- 可选 `X-NeDO-Protocol: 1`。显式传入其他版本会被拒绝。提交使用 `Content-Type: application/octet-stream` 和准确的 `Content-Length`。请求体直接为 NPZ 文件字节，不接受 multipart、HTTP 分块或额外的内容编码。
- `X-NeDO-Half-Frame: 1` 请求半帧，默认 `0`。唯一的提交查询参数是 `iterations`，取值 1 到 200 的整数，用来覆盖本次作业所有帧的迭代次数，包括 `iterations_by_frame`。省略时沿用输入里的设置。不会改写上传的文件。

## 路径

| 请求 | 成功结果 |
|---|---|
| `GET /` | 200，单文件网页。无令牌或模型数据嵌入 |
| `GET /health` | 200，`{"service":"nedo","status":"ok","ready":true}` |
| `GET /v1/health` 和 `GET /v1/info` | 200，服务、设备、后端、权重、接口和限制 |
| `GET /v1/example` | 200，可直接提交的合成 pinned.npz |
| `POST /v1/simulate` 和 `POST /v1/jobs` | 202，作业对象。新旧路径共用相同的队列与请求格式 |
| `GET /v1/jobs/{id}` | 200，作业对象。轮询续租 |
| `GET /v1/jobs/{id}/result` | 200，具有 Content-Length 的二进制 NPZ。未成功完成时返回 409 和作业对象 |
| `DELETE /v1/jobs/{id}` | 200，`{"id":"…","job_id":"…","status":"released"}`。排队时移除，运行中发出取消，已完成则释放文件 |

`/v1/info` 返回 `service`、`api_version`、`protocol`、`accelerator`（`cuda` 或 `ascend`）、`backend`、`device`、`network_device`、`physics`、`checkpoint`、`sha256`、`npu_graph`、`managed`、`endpoints`、`formats` 和 `limits`。旧客户端可继续使用 `/v1/health` 返回的 `protocol=1` 及设备和权重字段。

作业对象的典型形式如下。

```json
{
  "id": "46cbfb39a84c45b4bcdfcfc116a3fee8",
  "job_id": "46cbfb39a84c45b4bcdfcfc116a3fee8",
  "status": "queued",
  "frame": 1,
  "frames": 4,
  "network_calls": 0,
  "error": null,
  "status_url": "/v1/jobs/46cbfb39a84c45b4bcdfcfc116a3fee8",
  "result_url": "/v1/jobs/46cbfb39a84c45b4bcdfcfc116a3fee8/result"
}
```

`id` 和 `job_id` 是相同的 32 位小写十六进制值。状态为 `queued`、`running`、`done`、`failed` 或 `cancelled`。第一帧来自初始姿态。`network_calls` 表示求解迭代中的逻辑网络调用，图回放次数、设备算子和 HTTP 请求数与此数值含义不同。

建议每 0.2 到 1 秒轮询。排队或运行中超过 90 秒未续租可被取消。DELETE 会立即让任务对后续查询不可见，已下发的设备工作在下个安全检查点停止。下载进行中会保留文件直到传输结束。成功、失败或已取消的任务在 300 秒无访问后清理。客户端应在 `finally` 中释放作业。服务器停止后不恢复作业。

## NPZ 结构

完整字段与可选控制以 [load_job](nedo_api/worker/solve.py) 为准。坐标单位为米，使用 Blender 的 Z-up 坐标系，面索引从 0 开始。建议坐标用 float32，索引用 int32。以下 F 为整数帧数，V 为衣片顶点数，B 为碰撞体顶点数。

| 输入字段 | 形状与含义 |
|---|---|
| `rest`、`positions` | 各为 `[V,3]`，静止形状和第一帧位置 |
| `faces` | `[T,3]`，衣片三角面。每个顶点均须被面使用 |
| `body_positions` | `[F,B,3]`，逐帧碰撞网格。没有碰撞体时仍传 `[F,0,3]` |
| `body_faces` | `[C,3]`，碰撞三角面，允许 `[0,3]` |
| `stitches` | `[S,2]`，缝合端点对，允许 `[0,2]` |
| `pin_indices` | 可选 `[P]` 固定点，配合 `pin_targets[F,P,3]` 使用移动锚点 |
| `fps`、`substeps`、`iterations` | 每秒帧数不低于 0.01，子步数 1 到 120，每个子步的迭代数 1 到 200 |
| `iterations_by_frame` | 可选 `[F]`，每帧的整数迭代数，范围 1 到 200 |

还支持材料、缝线弯曲、临时定位、表面引导、碰撞距离、分段采样与加密子帧控制。输出含 `positions[F,V,3]`（float32）、`device`（字符串），请求半帧时另有 `midpoints[F-1,V,3]`（float32）。奇数子步时，取中间两次采样的均值。

单次请求、解压后的成员总量和结果各限 512 MiB。输出预算按 `F × V × 12` 字节估算，半帧模式保守按两倍估算，另留 4096 字节元数据。最多 100 个 NPY v1 成员，允许 ZIP Stored 和 Deflate，名称为小写字母、数字或下划线加 `.npy`。数组限原始布尔、整数或浮点类型，最多 4 维，各轴不超过 5,000,000。禁用 pickle。帧数为 2 到 10,000，衣片顶点为 3 到 200,000。每次上传限时 120 秒。

最多保留 4 个任务，含正在接收的上传和等待下载的结果。基础结构和预算在入队前检查，索引范围、数值和可选字段组合由求解线程进一步检查。Ascend 的填充邻接表最多 8,388,608 个条目，单次接触查询最多 67,108,864 对。几何复杂度、设备内存和碰撞数量可能限制实际可处理规模。

## 客户端示例

以下命令在已运行的服务上使用 [标准 HTTP 客户端](scripts/smoke.py)。它读取 `API_TOKEN` 或 `API_TOKEN_FILE`，验证旧入口的半帧和新入口的迭代覆盖，并释放结果。

```sh
pixi run --locked smoke --url http://127.0.0.1:19118
```

若只需要自定义输入并保存输出，可在仓库目录下使用以下 Python 片段。

```python
from pathlib import Path
from nedo_api.access import Settings
from scripts.smoke import Client

client = Client("http://127.0.0.1:19118", Settings.from_env().token)
data = Path("examples/pinned.npz").read_bytes()
job = client.request("POST", "/v1/simulate?iterations=8", data,
                     {"X-NeDO-Half-Frame": "1"}, expect=202)
try:
    state = client.wait(job, timeout=1800)
    result = client.request("GET", state["result_url"])
    with Path("result.npz").open("xb") as stream:
        stream.write(result)
finally:
    client.request("DELETE", job["status_url"])
```

常见失败码为 400（无效 NPZ 或选项）、401（缺少或错误令牌）、403（来源或协议拒绝）、404（作业不存在或已释放）、408（上传超时）、409（结果不可用）、413（长度不符合限制）、415（内容类型不符）、429（队列已满）和 503（正在停止）。一般错误体含 `error`。异步任务失败时，状态接口仍返回 200，请检查作业状态。

## Isolated check

在已装好 ARM64 Pixi 环境、有匹配的本地 CANN 镜像和 Docker 权限的测试主机上，可选用 `scripts/container.sh`。它检查物理芯片对应的板卡是否空闲，只把选定设备映射给临时的非 root 容器。若无法核对拓扑或占用情况则退出。以下命令需从仓库根执行。

```sh
pixi install --locked
pixi run --locked prepare --backend ascend
read -r -p 'Physical Ascend device ID: ' ASCEND_DEVICE_ID
export ASCEND_DEVICE_ID
sudo -v
bash scripts/container.sh npu -u -m scripts.smoke --self-test
```

脚本默认使用 `CANN_IMAGE` 对应的本地镜像，禁用容器网络。可改为 `bash scripts/container.sh serve` 启动私有 `.cache/http/nedo.sock`，其父目录模式为 0700，套接字模式为 0600。宿主可用 `curl --unix-socket .cache/http/nedo.sock http://localhost/v1/info` 验证。跨主机连接优先使用 README 的 Docker 回环映射和 TCP SSH 隧道。

## Reproduction

[匿名验证记录](docs/validation.json) 汇总真实设备上的调用数与误差。可用 [scripts/compare.py](scripts/compare.py) 比较多次求解，或用多个 `--reference` 指定既有结果。脚本会将数组保留在内存中，适合中小型测试。`--output` 仅创建新文件。样例和基准必须来自同一输入，半帧选项须匹配。

```sh
pixi run --locked python -m scripts.compare examples/pinned.npz --self-test --half --repeat 2
pixi run --locked python -m scripts.compare input.npz --reference output-a.npz --reference output-b.npz --repeat 4 --output metrics.json
```

坐标误差按所有 XYZ 分量计算，单位为毫米。组内比较使用全部不重复配对，跨组使用所有笛卡尔积配对。报告给出整体均方根误差、每对最大绝对误差的中位数、全局最大绝对误差。测试数据与误差均为观测值，不作为通用精度保证。
