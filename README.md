# tinymodel

用 **Rust stable** 编写的端侧与全场景 LLM 推理及微调引擎，一套代码覆盖 **512 MB 树莓派**、**手机与 ARM 开发板** 到 **Apple Silicon / AMD / Intel / NVIDIA GPU 主机**。

## 核心特性

- **热路径零分配**：不依赖动态计算图，按模型结构手写前向与投机验证路径，推理热路径零堆分配。
- **三档硬件裁剪**：按 `micro`（≤0.5B）、`edge`（≤5B）、`host`（稠密 ≤9B 与 26B–120B 稀疏 MoE）精准裁剪二进制体积与指令集。
- **多后端原生加速**：支持 CPU（`NEON` / `dotprod` / `i8mm` / `AVX2`）、**Apple Metal**、**跨平台 Vulkan**（预编译 SPIR-V 1.2，零 SDK 依赖）与 **NVIDIA CUDA**（动态加载 `libcuda` + Tensor Core + 图捕获）。
- **受限显存三层调度**：针对大型稀疏 MoE 支持 `VRAM + 零拷贝主机内存 + NVMe O_DIRECT` 循环感知分层调度，在 `8 GB 独显 + 16 GB 内存` 主机上零 Swap 稳定运行 26B 模型。
- **端侧微调与多模态**：兼容 `--mmproj` 多模态视觉输入，支持动态挂载 GGUF LoRA 及 100% safe Rust 逐层重算 **QLoRA** 微调。

## 硬件分档

| 分档 | 目标设备 | 模型规模 | 核心能力 |
|---|---|---|---|
| `micro` | Pi Zero 2W / Pi 3 / Pi 4B | ≤ 0.5B | 纯 ARMv8.0 NEON 查表内核、离线词表裁剪、**`1.18 MiB`** 纯静态 `musl` 二进制 |
| `edge` | Google Pixel 8、Raspberry Pi 5、RK3588 | ≤ 5B | NEON `dotprod` / `i8mm`、大核亲和绑定、Mali / V3DV Vulkan、`Q4_0x4` 零膨胀重排与 `Q8_0` KV |
| `host` | Apple Silicon、AMD / Intel / NVIDIA 独显主机 | ≤ 9B 稠密 & 26B–120B MoE | `AVX2`、Metal、Vulkan CoopMat、CUDA Tensor Core、多步投机解码与显存/内存/NVMe 协同卸载 |

## 支持的模型与能力

- **稠密模型**：`Llama`、`Qwen2 / Qwen2.5 / Qwen3`、`SmolLM2 / SmolLM3`、`Phi-3 / Phi-4-mini`、`Mistral / Ministral`、`OLMo 2 / 3`、`Granite`、`EXAONE`。
- **混合线性与省内存模型**：`Qwen3.5`（Gated DeltaNet）、`Gemma 2 / 3 / 4`（按需 `mmap` 逐层词表 PLE + 共享 KV）、`LFM2 / LFM3`（短卷积）、`Mamba-2`（含 `Nemotron-H`、`Falcon-H1`、`GraniteHybrid`）。
- **稀疏 MoE 与投机解码**：`OLMoE`、`GraniteMoE`、`Qwen2MoE`、`Qwen3MoE`、`BailingMoE2`、`Qwen3.6-35B-A3B`（内置 MTP）、`Inkling-2-Mini`（26B 循环 MoE + `DSpark`）、`Qwen3.8-Flash-Next`（双分片直读 + MTP）、`Hy4-Flash`（矩阵吸收式 MLA + `DFly2`）。
- **多模态与微调**：`SigLIP` / `Qwen-VL` / `Pixtral` / `SmolVLM` 视觉编码器；GGUF LoRA 动态挂载/合并、全架构 safe Rust QLoRA 与 MTP 草稿头训练。

## 真机实测速览

| 硬件平台 | 模型与模式 | 实测表现 |
|---|---|---|
| **NVIDIA RTX PRO 6000** (`--cuda`) | `Qwen3.6-35B-A3B Q8_0` (`+内置 MTP`) | Prefill `2,579.8 tok/s`，Decode **`239.4 tok/s`**；30.6 GiB 显存卸载模式达 **`109.6 tok/s`** |
| **NVIDIA T1000 8GB + 16GB DDR4** (`--cuda`) | `Inkling-2-Mini 26B` (`UD-Q4_K_M` / `Q8_0`) | `UD-Q4_K_M` 零读盘 Decode **`8.05 tok/s`**（RSS `9.18 GiB`）；`Q8_0` 三层流式达 **`4.89–5.35 tok/s`** |
| **AMD RX 9060 XT** (`--vulkan`) | `SmolLM2-360M` / `Qwen3.5-0.8B` (`Q4_0`) | Decode **`608.8` / `366.5 tok/s`**（同机 ROCm HIP 的 **`2.26×` / `2.18×`**） |
| **Apple M4 16GB** (`--metal` & CPU) | `SmolLM2-360M` / `Qwen3.5-0.8B` / `Gemma 4 E2B` | CPU **`270.5 tok/s`**；Metal **`129.0` / `52.3 tok/s`**（达同机 `llama.cpp` `95%–106%`） |
| **Google Pixel 8** (`Tensor G3`) | `Llama-3.2-1B` / `Gemma 4 E2B` (`Q4_0x4`) | Prefill 达 `llama.cpp --repack 0` 的 **`155.5%`**；`E2B` 总 RSS 仅 **`1.47 GiB`** |
| **4× Cortex-A510** (`micro` 纯静态) | `SmolLM2-360M Q2_0`（词表裁剪 `93.6 MiB`） | Decode **`20.9 tok/s`**，峰值 RSS `96–200 MiB`（折算 Pi Zero 2W 约 **`8.3–9.8 tok/s`**） |

## 快速开始

```sh
# 1. 编译（按需启用后端特性：cuda / vulkan / metal）
cargo build --release --features "vulkan,cuda"

# 2. 文本生成（自动启用内置投机解码）
./target/release/tinymodel run -m model.gguf -p "Explain Rust ownership in three bullet points:" -n 128 --cuda --spec auto

# 3. 吞吐与内存基准测试
./target/release/tinymodel bench -m model.gguf -c 2048 -n 64 -t 8 --cuda

# 4. 交叉编译树莓派 Zero 2W 纯静态 micro 二进制
cargo zigbuild --release --target aarch64-unknown-linux-musl --no-default-features --features micro

# 5. 本地预览静态官网
python3 -m http.server 8000 --directory website
```

## 仓库结构与文档

```text
crates/tm-core       基础类型、量化块、Arena 内存池（零外部依赖）
crates/tm-gguf       单/多分片 GGUF 解析、mmap、离线重排与词表裁剪
crates/tm-cpu        CPU 内核（generic / NEON / dotprod / i8mm / AVX2）与线程池
crates/tm-metal      Apple Metal 后端
crates/tm-vulkan     跨平台 Vulkan 后端（预编译 SPIR-V 1.2）
crates/tm-cuda       NVIDIA CUDA 后端（Driver API + Tensor Core + CudaGraph）
crates/tm-models     各模型零分配前向、多模态视觉编码器与投机头
crates/tm-lora       GGUF LoRA 动态挂载与无损合并
crates/tm-train      100% safe Rust QLoRA 与 MTP 草稿头训练
crates/tm-runtime    会话管理、状态缓存、采样与投机控制器
crates/tm-tokenizer  内置 BPE / SentencePiece / HF JSON 分词器
crates/tm-cli        命令行工具（run / bench / convert / finetune / probe）
```

更多细节请参阅：[架构设计](docs/ARCHITECTURE.md) · [需求规格](docs/REQUIREMENTS.md) · [路线图](docs/ROADMAP.md) · [架构决策记录](docs/DECISIONS.md) · [环境变量表](docs/SETTINGS.md) · [测试与基准协议](docs/TESTING.md)。

## 许可证

本项目采用 **Apache License 2.0**（[LICENSE-APACHE](LICENSE-APACHE)）或 **MIT License**（[LICENSE-MIT](LICENSE-MIT)）双许可发布。第三方开源致谢与版权声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
