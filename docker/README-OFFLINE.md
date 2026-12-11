# `tinymodel` 离线 Docker 部署指南（RTX 2080 Ti 22GB + 128GB RAM / Qwen4-35B-A3B Q8）

## 1. 镜像特点

- **极简离线包（~45–55 MB `.tar.gz`）**：无需携带数 GB 的 CUDA Toolkit 用户态库；`tinymodel` 二进制内置了针对 **RTX 2080 Ti Turing (`sm_75` / `compute_75`)** 与 Ampere+ (`sm_80+`) 的预编译 PTX，运行时自动动态加载宿主机 `nvidia-container-toolkit` 透传的 `libcuda.so.1`。
- **RTX 2080 Ti 22GB + 128GB RAM 最佳内存排布**：
  - `Qwen4-35B-A3B Q8`（`59.99 GB` 双分片）自动分配：**全部 `4.36 GiB` 稠密层 + `Q8_0` KV Cache + `~13–15 GiB` 热点 MoE 专家常驻 `22 GB` GDDR6 显存（Tier-1，`616 GB/s`）**，其余 **`~18–20 GiB` MoE 专家全部锁定在 `128 GB` 主机内存 `DEVICEMAP`（Tier-2）**，**零磁盘 Tier-3 卸载、全程启用 `CudaGraphExec`**！
- **OpenAI 兼容接口（含多模态图片识图）**：默认暴露 `0.0.0.0:8080`，支持 `/health`、`/v1/models`、`/v1/chat/completions`（SSE 流式、OpenAI Base64 `image_url` 多模态识图［PNG / JPEG / WebP / BMP / PPM / GIF，单请求体上限 64 MiB］、Qwen4 原生 Jinja2 模板、`<think>` 思考分离、`<function=...>` 工具调用解析、`timings` 性能字段）与 `/v1/completions`。
- **零显存占用自动识图（`mmproj` 自动发现）**：只需将 `mmproj-BF16.gguf`（`~861 MiB`）放进挂载的 `/models` 目录，容器启动时会自动识别并附加 `--mmproj /models/mmproj-BF16.gguf`。视觉编码器使用只读 `mmap` 在主机 CPU 多核执行（占用 `0 MiB` 显存，不挤占 22 GB VRAM 中的 MoE 专家槽位），视觉 token 通过批处理波次注入 CUDA LLM（兼容 `SPEC_MODE=mtp`）。

---

## 2. 离线机一键上线（推荐：`run-offline.sh`）

将本目录（含 `tinymodel-cuda-offline-amd64.tar.gz` 与 `run-offline.sh`）以及 `Qwen4-35B-A3B-UD-Q8_K_XL/`（双分片 + 可选 `mmproj-BF16.gguf`）拷到离线机后，直接执行一条命令即可：

```sh
# 1. 一键启动（自动 docker load 镜像、自动发现模型与 mmproj-BF16.gguf、自动适配 GPU 透传）
bash run-offline.sh

# 常用管理与可选参数：
bash run-offline.sh status                   # 查看容器与 /health（确认 backend=cuda, vision=true）
bash run-offline.sh logs                     # 查看实时日志
bash run-offline.sh stop                     # 停止服务
bash run-offline.sh --reload                 # 升级新版 36 MB 镜像包后强制重新 docker load 并重启
bash run-offline.sh --mtp --ctx 16384        # 开启内置 nextn MTP 投机解码 + 16K 上下文
bash run-offline.sh --api-key sk-your-key    # 开启 Bearer 鉴权
bash run-offline.sh --model-dir /path/to/dir # 显式指定模型目录
bash run-offline.sh --help                   # 查看全部参数
```

> **提示**：脚本会自动探测同级/上级、`/opt/tinymodel`、`/opt/strata-qwen4`、`/data/models` 下的 `Qwen4-35B-A3B-UD-Q8_K_XL`；如果离线机未安装 `nvidia-container-toolkit`，也会自动回退到 `/dev/nvidia*` + 宿主机 `libcuda.so.1` 只读挂载直通 GPU。

### 手动 `docker load` / `docker run` 参考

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
> - 多模态识图：只要 `/models` 目录里存在 `mmproj*.gguf`（如 `mmproj-BF16.gguf`），容器会自动启用 `--mmproj`；也可用 `-e MMPROJ_PATH=/models/mmproj-BF16.gguf` 显式指定，或用 `-e VISION=off` 关闭。

查看启动日志（首次加载 60 GB 到显存 + 锁页内存约需 15–40 秒）：
```sh
docker logs -f tinymodel-qwen4
```

### 第 3 步：调用接口验收
```sh
# 1. 健康检查（确认 backend="cuda"、device 显示 RTX 2080 Ti 且 vision=true）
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

多模态识图（OpenAI Base64 `image_url`，支持 PNG / JPEG / WebP / BMP / PPM / GIF）：
```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://<离线机IP>:8080/v1", api_key="not-needed")
with open("photo.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode("ascii")

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "请详细描述这张图片的内容"},
            ],
        }
    ],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```
