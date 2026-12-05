# `tinymodel` 离线 Docker 部署指南（RTX 2080 Ti 22GB + 128GB RAM / Qwen4-35B-A3B Q8）

## 1. 镜像特点

- **极简离线包（~45–55 MB `.tar.gz`）**：无需携带数 GB 的 CUDA Toolkit 用户态库；`tinymodel` 二进制内置了针对 **RTX 2080 Ti Turing (`sm_75` / `compute_75`)** 与 Ampere+ (`sm_80+`) 的预编译 PTX，运行时自动动态加载宿主机 `nvidia-container-toolkit` 透传的 `libcuda.so.1`。
- **RTX 2080 Ti 22GB + 128GB RAM 最佳内存排布**：
  - `Qwen4-35B-A3B Q8`（`59.99 GB` 双分片）自动分配：**全部 `4.36 GiB` 稠密层 + `Q8_0` KV Cache + `~13–15 GiB` 热点 MoE 专家常驻 `22 GB` GDDR6 显存（Tier-1，`616 GB/s`）**，其余 **`~18–20 GiB` MoE 专家全部锁定在 `128 GB` 主机内存 `DEVICEMAP`（Tier-2）**，**零磁盘 Tier-3 卸载、全程启用 `CudaGraphExec`**！
- **OpenAI 兼容接口**：默认暴露 `0.0.0.0:8080`，支持 `/health`、`/v1/models`、`/v1/chat/completions`（SSE 流式、Qwen4 原生 Jinja2 模板、`<think>` 思考分离、`<function=...>` 工具调用解析、`timings` 性能字段）与 `/v1/completions`。

---

## 2. 离线机三步上线

### 第 1 步：拷贝并导入镜像
将 `tinymodel-cuda-offline-amd64.tar.gz` 与 `Qwen4-35B-A3B-UD-Q8_K_XL/`（需同时包含 `00001-of-00002.gguf` 与 `00002-of-00002.gguf`）拷到离线机后执行：

```sh
docker load -i tinymodel-cuda-offline-amd64.tar.gz
```

### 第 2 步：启动容器对外提供服务
```sh
docker run -d --name tinymodel-qwen4 \
  --restart unless-stopped \
  --gpus all \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  -p 8080:8080 \
  -v /path/to/Qwen4-35B-A3B-UD-Q8_K_XL:/models:ro \
  -e CTX_SIZE=8192 \
  -e KV_TYPE=q8_0 \
  tinymodel:cuda-offline
```

> **重要参数说明**：
> - `--gpus all`：通过 `nvidia-container-toolkit` 把 RTX 2080 Ti 与 `libcuda.so.1` 透传进容器（宿主机需已安装 NVIDIA 驱动与 `nvidia-container-toolkit`）。
> - `--ulimit memlock=-1:-1 --ipc=host`：允许 CUDA Driver 在 `128 GB` 主机内存中锁定约 `~20 GiB` `DEVICEMAP` 二级专家池（避免默认 `64 MB` memlock 限制）。
> - 如需接口鉴权，追加 `-e TM_API_KEY="sk-your-secret"`。
> - 如需更高上下文（例如 16K/32K），调整 `-e CTX_SIZE=16384`（`qwen4exp` 仅 10 层全注意力 × 2 KV 头，`Q8_0` KV 极省显存）。
> - 如需对 `temperature=0` 请求开启内置 `nextn` MTP 投机解码，追加 `-e SPEC_MODE=mtp -e DRAFT_MAX=2`（或挂载外置 MTP `-e MTP_PATH=/models/mtp-Qwen4-35B-A3B-Q8_0.gguf`）。

查看启动日志（首次加载 60 GB 到显存 + 锁页内存约需 15–40 秒）：
```sh
docker logs -f tinymodel-qwen4
```

### 第 3 步：调用接口验收
```sh
# 1. 健康检查（确认 backend="cuda" 且 device 显示 RTX 2080 Ti）
curl http://<离线机IP>:8080/health

# 2. 模型列表
curl http://<离线机IP>:8080/v1/models

# 3. OpenAI 对话接口（支持 stream: true SSE 流式）
curl http://<离线机IP>:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002",
    "messages": [{"role": "user", "content": "用三句话介绍 Rust 零拷贝推理的优势"}],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": true
  }'
```

Python `openai` SDK 直接复用：
```python
from openai import OpenAI
client = OpenAI(base_url="http://<离线机IP>:8080/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002",
    messages=[{"role": "user", "content": "写一个 Python 快速排序"}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```
