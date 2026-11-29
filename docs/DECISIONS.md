# 架构决策记录（ADR）

格式：编号 / 状态（Proposed、Accepted、Superseded）/ 背景 / 决策 / 后果。新增决策追加在文末，不修改已接受的条目；需要推翻时新增一条，并把旧条目标记为 Superseded。

---

### ADR-001 硬件分三档：micro / edge / host
- **状态**：Accepted（2026-11-19）
- **背景**：需求从“≤5B、主机到树莓派”逐步扩展为“Zero 2W 也要支持，主机要跑 8B”。三档设备在带宽、内存和指令集上相差一到两个数量级。
- **决策**：一份代码，通过 cargo feature 和 profile 编出 `micro`（≤0.5B）、`edge`（≤5B）、`host`（≤8B）三种配置。模型层共用，后端和功能开关不同。
- **后果**：内核需要额外维护 ARMv8.0 这一档；功能必须能按 feature 裁剪。

### ADR-002 实现语言：Rust（stable）
- **状态**：Accepted（2026-11-19）
- **背景**：见 `research/03-rust-feasibility.md`。本机实测：dotprod intrinsics 已经稳定；i8mm 和 FP16 还不稳定，但用 `asm!` 可以在 stable 上使用。
- **决策**：全部使用 Rust stable。还不稳定的指令集中放在 `tm-cpu::asm` 模块；GPU 内核使用各平台原生的着色器语言。
- **后果**：要自己移植 ggml、KleidiAI 的内核；换来交叉编译简单、内存安全，以及能用 feature 裁剪。

### ADR-003 自研运行时 + 兼容 GGUF + 移植内核（方案 A，保留方案 B 作为后路）
- **状态**：Accepted（2026-11-19，用户确认）
- **决策**：运行时和模型层自研；直接读 GGUF；CPU 内核以 Strata `src/quant/`（ggml quants.c 的 MIT 移植）为蓝本移植成 Rust。如果 PoC 中某个内核明显落后，允许暂时通过 `cc` crate 接入 C 内核（ggml MIT、KleidiAI Apache-2.0）。
- **后果**：不依赖 candle 这类动态张量框架；必须保留上游的版权声明。

### ADR-004 每个模型手写 forward，不做通用计算图
- **状态**：Accepted
- **背景**：≤8B 模型的结构种类有限；Strata 的实践也证明手写 forward 可行。
- **决策**：`tm-models` 里每个模型结构一个模块，配合静态内存规划。
- **后果**：新模型结构需要写代码，靠模板和 logits 比对工具降低成本。

### ADR-005 统一 LayerState，投机验证采用“只读状态 + 重放提交”
- **状态**：Accepted
- **背景**：混合模型的递归状态不能像 KV 那样截断；做快照代价大。参考 Strata `verify.hpp`。
- **决策**：见 `ARCHITECTURE.md` 5.2 节。
- **后果**：验证窗口期间需要保存每行的输入；内核需要支持 `write=false` 模式。

### ADR-006 正确性优先：标量参考实现 + 逐位对齐
- **状态**：Accepted
- **决策**：每种格式先写标量参考实现；SIMD 和 GPU 版本必须和它逐位一致（GPU 允许按文档规定的容差）；端到端测试比对多 token logits（KL 散度、top-1 一致率）。
- **后果**：新增一个内核时，必须同时提供对齐测试和 bench。

### ADR-007 GPU 后端顺序：Metal → CUDA → Vulkan
- **状态**：Superseded by ADR-008
- **背景**：主力开发机是 M4；Strata 的 Metal 内核可以直接参考。
- **决策**：M2 阶段做 Metal，M3 阶段做 CUDA，M5 阶段做 Vulkan。wgpu 和 CubeCL 只作为对比实验，不作为主路径。

### ADR-008 GPU 后端顺序调整为：Metal → Vulkan → CUDA
- **状态**：Accepted（2026-11-19，用户确认）；替代 ADR-007
- **背景**：项目的重点是端侧和跨平台。Vulkan 一套实现就能覆盖 AMD、Intel、NVIDIA 显卡，以及 Mali（手机、RK3588）和 VideoCore VII（Pi 5），对 edge 档也有价值；CUDA 只服务于 NVIDIA 显卡。
- **决策**：M2 阶段做 Metal（主力开发机是 M4），M3 阶段做 Vulkan，M5 阶段做 CUDA。CUDA 定位为 NVIDIA 显卡上的极致性能路径；在它实现之前，NVIDIA 显卡先用 Vulkan 后端。
- **后果**：Vulkan 的量化 GEMV 和 matmul 需要较早投入（可以参考 llama.cpp 的 ggml-vulkan，MIT）；需要处理不同驱动对 subgroup 和 cooperative matrix 扩展的支持差异。

### ADR-009 许可证：MIT OR Apache-2.0 双许可
- **状态**：Accepted（2026-11-19，用户确认）
- **背景**：这是 Rust 生态的惯例；它和要移植的上游许可证都兼容：ggml 和 Strata 是 MIT，KleidiAI 是 Apache-2.0。
- **决策**：项目以 `MIT OR Apache-2.0` 双许可发布，许可证文本放在仓库根目录的 `LICENSE-MIT` 和 `LICENSE-APACHE`；每个 crate 的 `Cargo.toml` 都写 `license = "MIT OR Apache-2.0"`。
- **后果**：移植的文件要保留上游的版权声明；第三方声明汇总在 `THIRD_PARTY_NOTICES.md` 中（第一次移植代码时创建）。

### ADR-010 M2 混合模型状态管理、混合前缀缓存与 Gemma 4 PLE 按需查表
- **状态**：Accepted（2026-11-21）
- **背景**：M2 引入三类异构层结构——`Qwen3.5`（GDN 线性注意力递归状态 + Conv1d 历史）、`Gemma 4`（262k 词表 × 35 层 = 1.27GB 的 `per_layer_token_embd` PLE 词表、4:1 滑动窗口 SWA/比例 RoPE 全注意力、20 层跨层共享 KV 缓存 `shared_kv_layers`、`BF16` 模型投影）以及 `LFM2`（门控因果 `ShortConv` + QK-Norm GQA）。在 4GB–8GB 手机/SBC 上，全量解压 PLE 词表或为共享层重复分配 KV 缓存会直接突破内存上限；而递归层无法像标准 KV 那样任意截断回退。
- **决策**：
  1. 在 `tm-models::LayerState` 统一建模 `Kv { window }`、`SharedKv { source_layer, window }`、`DeltaNet { state, conv_hist }`、`ShortConv { conv_hist }` 四种变体，跨层共享层零重复 KV 分配，且在 Prefill 进入 `n_layer_kv_from_start` 时自动裁剪非输出 token 行。
  2. 在 `tm-runtime` 实现带内存字节硬上限的 LRU `PrefixCache`：对纯注意力/SWA/共享 KV 模型支持**任意最长公共前缀截断复用**；对包含 `DeltaNet`/`ShortConv` 递归层的混合模型支持**精确检查点（含定期 `checkpoint_every` 边界快照）恢复**，保证多轮会话与未缓存全量 Prefill **逐位一致（bit-exact）**。
  3. `Gemma 4` 的 `per_layer_token_embd` 保持 GGUF mmap 原位不解压，CPU 与 Metal 均仅按当前输入 token ID 按需读取单行（约 5KB/token），省下 ~1.2GB 常驻内存。
- **后果**：`Gemma 4 E2B` 在 Pixel 8 真机总 RSS 仅 1.47GiB、匿名堆内存仅 55.6MiB 即可流畅运行；`tm-runtime` 作为上层 CLI/Server/FFI 的统一会话入口。

### ADR-011 M3 零膨胀离线权重重排 `Q4_0x4`、自适应投机解码与纯 Rust 编译期 SPIR-V Vulkan 后端
- **状态**：Accepted（2026-11-21）
- **背景**：M3 需要同时提升端侧 CPU 的 Prefill GEMM 与有效 Decode 吞吐，并落地跨平台 Vulkan 后端。`llama.cpp` 默认的运行时 KleidiAI 重排（`--repack 1`）虽能加速 GEMM，但会将全部权重复制进匿名堆内存导致 RSS 翻倍（在 Pixel 8 上多占 `613 MiB – 1.30 GiB`，在 512MB Zero 2W 上直接 OOM）；同时 Vulkan 若在构建期依赖外部 C++ `shaderc`/`glslc`，会破坏 `cargo zigbuild` 单命令交叉编译体验。
- **决策**：
  1. **零膨胀离线交错布局 `DType::Q4_0x4`（`GGML_TYPE_TM_Q4_0X4 = 100`）**：通过 `tinymodel convert` 离线将 4 行乘数对齐的 `Q4_0` 二维权重重排为 72 字节 `BlockQ4_0x4`（`4×f16` 缩放因子 + `2×2` 半块交错的 64B 半字节负载，文件字节数与原 GGUF 完全相同），推理时直接 0 拷贝 `mmap` 映射进 `i8mm` `smmla` / `dotprod` `sdot` / `neon_v80` / Vulkan 内核，且保证与原始 `Q4_0` **0 ULP 逐位一致**。
  2. **在线收益门控投机解码（`--spec auto`）与 `Q8_0` KV 缓存（`--kv-type q8_0`）**：在 `tm-runtime` 实现固定容量（384 KiB）4 路组相联 4-gram/3-gram/2-gram `SuffixDrafter`、`MtpDrafter`/`LinearMtpHead` 与在线 EMA `SpecController`（预期净收益 `< 5%` 自动进入冷却关闭）；底层全部五类模型结构严格遵循 `ADR-005` 只读验证 + `commit_speculative` 重放提交，确保投机开关不影响贪心输出的任何一个 token。
  3. **纯 Rust 编译期 SPIR-V 1.0 Vulkan 后端（`tm-vulkan`）**：使用 `ash` 运行时动态 `dlopen` `libvulkan`，构建期使用纯 Rust `naga` 将 GLSL 450 着色器编译为不依赖可选 8/16-bit SSBO 扩展的 SPIR-V 1.0（工作组统一 `≤ 256` 以兼容 Pi 5 V3DV），并在 `build.rs` 修正 `naga` 24 的 `Barrier::SUB_GROUP` 作用域降级问题、展平多维共享数组，UMA 设备优先选择 `HOST_CACHED` 内存类型。
- **后果**：Pixel 8 上 `Llama-3.2-1B` 零拷贝 Prefill 达 `1.56×` `llama.cpp (--repack 0)` 且省 `810 MiB` 内存，`Qwen3.5-0.8B` 与 `SmolLM2-360M` Decode 反超 `llama.cpp KleidiAI`；结构化任务有效 Decode 提速 `1.30×–1.33×`；`tm-vulkan` 在无 Vulkan SDK 环境下可直接交叉编译至 Linux musl 与 Android Bionic，并在 Mali-G715 真机通过 `Qwen3.5` GDN 多 token 端到端验证（`mean_KL = 8.88e-9`）。

### ADR-012 M4 `micro` 档：16 行 T-MAC 二补数有符号 `TBL` 激活查表、低比特码本与 BPE 闭包离线词表裁剪
- **状态**：Accepted（2026-11-21）
- **背景**：M4 面向 `micro` 档极限硬件（Raspberry Pi Zero 2W：`512 MB` LPDDR2 可用约 `350 MB`、持续带宽 `~2 GB/s`、四核顺序执行 Cortex-A53 仅有纯 ARMv8.0 NEON，**无 `dotprod`、无 `i8mm`、无硬件 FP16 运算**）。在该档位上：① 传统逐元素解包乘加（`SMULL`/`SMLAL`）对 2-bit / BitNet b1.58 三值权重的指令开销高；② 小模型（如 `SmolLM2-360M` 49k 词表、`Qwen3.5-0.8B` 248k 词表）的嵌入与 LM Head 占总权重体积的 `20%–50%`；③ 纯静态二进制体积必须 `≤ 2 MB`（`N-05`），且全内核仍须满足 `ADR-006` 与标量参考 `0-ULP` 逐位一致。
- **决策**：
  1. **16 行 T-MAC 二补数有符号 `vqtbl1q` 激活查表内核（`tm-cpu::aarch64::lut`）**：针对 `Q2_0`（2.25 bpw）与 BitNet b1.58 三值 `TQ2_0`（2.06 bpw），每个 K-tile 在栈上（`8–16 KiB`，零堆分配，完全常驻 Cortex-A53 的 `32 KiB` L1D）将量化激活对 `(y0, y1)` 预计算为 16 项二补数拆分的 `(lo: u8, hi: i8)` 表（满足恒等式 `(hi as i16) * 256 + (lo as i16) == val`，无需零点偏移补偿）；内层对 16 行权重做 `vld1q_u8` 连续读取 + 寄存器内 `16×16` 字节转置后，仅靠 `vqtbl1q_u8`/`vqtbl1q_s8` 与 `vaddl_u8`/`vaddl_s8` 宽加完成 16 行累加（**内层权重循环 0 条乘法指令**，且与 `generic` **0-ULP 逐位一致**）。
  2. **低比特码本内核（`IQ2_XXS` / `IQ3_XXS` / `IQ4_NL`）**：在 `tm-core::iq_tables` 移植 `IQ2XXS_GRID`、`IQ3XXS_GRID`、`KSIGNS64` 奇偶校验符号表与 `KVALUES_IQ4NL` 非线性码本；ARMv8.0 端用无分支二补数异或 `(g ^ sm) - sm` 与单指令 `vqtbl1q_s8` 16 项非线性查表实现，同时提供 `dotprod` `sdot` 加速路径；`tinymodel convert` 在张量列数非 256 整数倍时（如 `SmolLM2-360M` `n_embd=960`）自动按张量回退至 `Q2_0`（64 块）或 `IQ4_NL`（32 块）。
  3. **BPE 闭包离线词表裁剪（`tinymodel convert --prune-vocab <N> [--vocab-corpus <file>]`）**：强制保留特殊控制 token 与全部 256 个 GPT-2 字节级回退单字符 / `<0xXX>` token（占用 `< 350` 槽位，数学保证任意语言 UTF-8 输入 **0% UNK 无损编码**），对语料高频词与剩余预算按 BPE merge 排名递归补齐祖先闭包，同步裁剪并重映射 `tokenizer.ggml.{tokens,merges,scores,token_type}` 与 `token_embd`/`output`/`per_layer_token_embd` 行，保持 32 字节对齐零拷贝 `mmap`。
- **后果**：`micro` 档 `aarch64-unknown-linux-musl` 纯静态 stripped ELF 仅 `1.2 MB` 且经机器码全量扫描确认含 `0` 条 `sdot`/`udot`/`smmla`/`ummla` 指令；`TQ2_0` 在纯 ARMv8.0 NEON 下较标量提速 `11.3×`；`SmolLM2-360M` 在 `micro` 配置下峰值 RSS 控制在 `190–248 MiB`（远低于 Zero 2W 的 `350 MB` 红线）。

### ADR-013 AMD GPU 支持走 Vulkan 1.2/1.3 预编译 SPIR-V + Cooperative Matrix 架构（升级 ADR-011 第 3 条）
- **状态**：Accepted（2026-11-21，用户确认）
- **背景**：x86 开发主机配备 AMD Radeon RX 9060 XT（RDNA4/`gfx1200`，8 GiB）与 Intel UHD 770（ANV），可选 Vulkan 或 HIP/ROCm 7.1.1（分析见 `research/11-amdgpu.md`）。`ADR-011` 第 3 条的 `naga` SPIR-V 1.0 过渡方案无法生成 `VK_KHR_cooperative_matrix`、`subgroupAdd`、`subgroupShuffleXor` 与 16/8-bit 算术指令，且引入 239 个构建期依赖 crate。
- **决策**：AMD 显卡通过 `tm-vulkan`（`ash` + GLSL 450 → SPIR-V 1.2）一等公民支持；仓库直接提交经 `spirv-val` 校验的 28 个预编译 `spv/*.spv`（本机有 `glslc` 时自动重编，无 Vulkan SDK 时零外部依赖直接构建，同时彻底移除 `naga` 构建依赖）；实现预录制 Decode 命令缓冲、`16×16×16` FP16/INT8 Cooperative Matrix Prefill、融合 SwiGLU、`fa_coopmat`、LDS 预取 GDN 递推、Subgroup `8/16/32/64` 全适配（AMD 默认 `wave32`、Intel 默认 `SIMD16`）、Pi 5 `V3DV` 无 Shuffle `gdn_recurrence_lds` 退回，以及 `Q4_0x4` / 低比特权重的加载期无损解交错兼容。
- **后果**：保持普通 `cargo build` 与 `aarch64` 交叉编译零 SDK 依赖，同时解锁硬件矩阵与 Subgroup 原语；CI 通过 `lavapipe` 跑全套对齐测试。

### ADR-014 V6 决策门结论：维持 `tm-vulkan` 为 AMD 与跨平台主力后端，HIP 留至 M5 与 `tm-cuda` 共源评估
- **状态**：Accepted（2026-11-21）
- **背景**：完成 V0–V5（见 `research/11-amdgpu.md`）后，在 AMD Radeon RX 9060 XT（Mesa 25.2.8 vs ROCm 7.1.1）和 Intel UHD 770（ANV）上的 5 轮实测显示：
  1. **Decode（`tg128`）全面超越 HIP**：全部 5 个基准模型上 `tinymodel --vulkan` 同时击败 `llama.cpp` Vulkan（`104%–183%`）和 **ROCm 7.1.1 HIP（`108%–226%`）**（`SmolLM2-360M` `608.8 tok/s = 225.9%` HIP、`Qwen3.5-0.8B` `366.5 tok/s = 217.8%` HIP、`Qwen3.5-2B` `184.5 tok/s = 137.4%` HIP、`Qwen3-8B` `64.0 tok/s = 108.0%` HIP）。
  2. **Prefill（`pp512`）追平乃至反超 HIP**：达 `llama.cpp` Vulkan 的 **`96.5%–474.9%`**、ROCm HIP 的 **`66.9%–116.3%`**（GPU 硬件时间戳热态达 HIP 的 **`82.7%–116.3%`**，其中 `Qwen3.5-0.8B` `13566.6 tok/s` 直接反超 HIP `16.3%`）。
  3. **单后端跨厂商复用**：同一套 `tm-vulkan` 在 **Intel UHD 770** 核显上 Decode 超越 `llama.cpp` Vulkan **`18.2%–50.0%`**，且通过 `aarch64-linux-android` 与 `aarch64-unknown-linux-gnu` 交叉编译检查。
- **决策**：**不单独提前开辟 HIP 后端**，`tm-vulkan` 作为 AMD、Intel 及 Arm 端侧 GPU 的正式主力后端；待 M5 建设 `tm-cuda` 时，再按需评估 `.cu` 内核对 `hipcc` 的共源复用。
- **后果**：省去维护第三套 GPU 后端及 `~2 GiB` ROCm 运行时依赖，直接衔接 M5 服务层与 `tm-cuda`。

### ADR-015 支持 GGUF LoRA 推理与量化基座上的手写逐层微调（QLoRA + MTP 草稿头）
- **状态**：Accepted（2026-11-22，用户确认）
- **背景**：端侧与单机场景存在强烈的本地指令对齐、工具调用微调与 MTP 投机草稿头自举需求。对比上游 `llama.cpp` 当前重新引入的 `llama-finetune`（仅支持 FP32 全参数微调，1B 模型约需 `24 GB` 内存且关闭 FlashAttention），`tinymodel` 需要一条能在几百 MiB 脏内存内直接基于冻结量化权重（`Q4_0 / Q4_0x4 / Q5_K / Q6_K / 低比特`）训练 LoRA 的路径，同时不能污染 `micro` 档 `≤ 2 MB` 的纯静态二进制（`N-05`），也不能破坏推理热路径的零堆分配契约（`MUST #4`）。此外，推理前向采用了 `Q8_0` 动态激活量化，不能直接套用纯 FP32 框架的 `1e-4` 梯度阈值。
- **决策**：
  1. **范围界定**：调整 `REQUIREMENTS.md` 第 5 节——正式支持 **GGUF LoRA 动态挂载/离线合并、MTP 投机草稿头训练，以及冻结量化基座上的 LoRA 微调（QLoRA）**；**不做全参数预训练/全参数微调**。
  2. **模块与 Feature 隔离**：新增两个 `#![forbid(unsafe_code)]` crate——`crates/tm-lora`（兼容 `llama.cpp` `general.type = "adapter"` / `adapter.type = "lora"` 规范的零拷贝/轻量适配器加载、多适配器缩放叠加与 `lora-merge` 离线融合）和 `crates/tm-train`（通过 `tm-cli` 的 `train` feature 开关挂载，默认不编入 `micro` 档）；所有 `unsafe` 反向算子（如 `matmul_q_transposed_f32`）严格留在 `tm-cpu / tm-metal / tm-vulkan` 内并配齐三件套（`MUST #2, #3`）。
  3. **独立训练前向 + 零 LoRA 逐位一致门禁**：不把激活保存逻辑塞进零分配推理路径，而是在 `tm-train` 编写调用同一套底层算子的独立训练前向（含逐层 `FP16` 入口检查点、单层静态 `TrainArena` 与跳过 `label = -100` 的分块交叉熵），并用硬性测试强制约束 **“LoRA 权重全零时，训练前向输出的 logits 与推理 `forward_batch` 逐位一致（0 ULP）”**，防止训练与部署数值漂移。
  4. **Q8 激活直通估计（STE）与三层梯度验收**：前向保持与部署一致的量化点积，反向采用 STE + FP32 累加（固定归约顺序以保证确定性 `N-10`）；按 ① 算子级 `f64` 中心差分（`< 1e-5`）、② 含同款 `Q8` fake-quant 的模拟量化 Oracle（`< 1e-3`）、③ 纯 FP32 PEFT 梯度方向余弦（`> 0.99`）与多步 loss 收敛三层验收。
  5. **渐进实施顺序**：按 **`T1`（LoRA 加载与合并）→ `T2a`（MTP 投机头训练与 CLI `--mtp` 接入）→ `T2b`（标准 Transformer CPU QLoRA）→ `T3`（Qwen3.5 GDN / Gemma 4 / LFM2 混合反向）→ `T4`（Metal / Vulkan GPU 反向加速）** 推进。
- **后果**：`micro` 推理产物保持 `< 1.2 MB` 零体积膨胀；M3 已实现的 `--spec mtp` 获得真实模型可用的训练闭环；端侧与主机可在数百 MiB 额外内存下直接微调量化 GGUF 模型并导出与 `llama.cpp --lora` 互通的适配器。

### ADR-016 `host` 档支持 `Inkling-2-Mini` (`inkling2_loop`) 全量 `Q8_0` 三层循环感知存储与 `DSpark` (`dflash`) 分块投机
- **状态**：Accepted（2026-11-22，用户确认在新分支 `feat/inkling2-q8` 实施）
- **背景**：用户希望利用 `tinymodel` 在本机（i7-12700 `15.4 GiB` DDR4 + RX 9060 XT `8 GiB` GDDR6 + Predator GM7000 PCIe 4.0 NVMe）及 32GB+ 主机上全量运行 26.07B 物理参数的循环稀疏 MoE 模型 `Inkling-2-Mini-Q8_0.gguf`（`25.91 GiB`）及原生草稿器 `dspark-Inkling-2-Mini-Q8_0.gguf`（`383.6 MiB`）。全量 `Q8_0` 仅含 `Q8_0`/`BF16`/`F32` 三种已有 `DType`，且单 token 实际读取仅 `5.15 GiB`（其中 85.3% 流量集中在 `14.13 GiB` 的稠密层与 `3×` 循环核专家上），但 `26.3 GiB` 总权重超出本机 `21 GiB` 易失存储上限，常规 `mmap` 会触发全层 LRU 随机缺页风暴并造成页缓存双份驻留。
- **决策**：
  1. **三层循环感知存储规划（Tier 0 VRAM + Tier 1 匿名 RAM + Tier 2 `O_DIRECT` NVMe 双缓冲槽）**：加载期按“每 token 逻辑访问频次 ÷ 字节体积”静态划分权重驻留层级——优先将全部 24 层稠密注意力/卷积/Loop 控制器、LM Head、`DSpark` 及高频 `blk.6..17`（`3×` 循环核）专家锁入 VRAM 与主机匿名 RAM（通过不触碰 `mmap` 页的无缓存 `DirectTensorReader` 加载，彻底杜绝 Linux 页缓存双份占用）；当 `VRAM + 可用 RAM < 总权重` 时，仅将单遍外层专家留在 NVMe，运行期通过预分配的 4096 字节对齐槽位并发 `O_DIRECT` 直读 Top-8 激活专家（生成路径零堆分配、零 `unsafe` 越界）。
  2. **严格遵守 48 逻辑层独立状态与填充词表截断契约**：24 层物理权重展开为 48 个独立逻辑层状态槽（40 层 `SWA=1024` 环形 KV + 8 层全局 KV + 48 份 4 路 `ShortConv` 历史）；采样前严格将 `201,024` 行填充 logits 截断至 `vocab_size_unpadded = 200,058`。
  3. **补齐 `tm-cpu::x86_64::avx2` 0-ULP 内核并隔离 `micro` 边界**：在 `tm-cpu` 实装 `x86_64` `AVX2+FMA` 向量化内核（与 `generic` 逐位一致），同时保持 `micro` 档 `aarch64-musl` 静态构建零体积膨胀。
- **后果**：在不破坏 `micro`/`edge` 零拷贝精简架构的前提下，使 `tinymodel` 能够在 16GB RAM + 8GB VRAM 主机上无 OOM、无 Swap 抖动地全量运行 `25.91 GiB` `Inkling-2-Mini-Q8_0` + `DSpark`，并在 32GB+ 主机上自动退化为纯内存+显存零读盘运行。

### ADR-017 P1 架构扩展：`olmo2`/`granite` 稠密路径增强与统一 Mamba-2 SSM 混合架构（`mamba2` / `nemotron_h` / `falcon-h1` / `granitehybrid`）
- **状态**：Accepted（2026-11-24，用户确认）
- **背景**：完成 Hugging Face ≤8B 模型全量普查与 P0 架构合入（见 `research/15-hf-sub8b-architectures.md`）后，剩余高价值 ≤8B 生态集中在两类 P1 需求：① AI2 全开源基线 `OLMo 2 / OLMo 3`（纯 Post-Norm、无 Pre-Norm、全向量 `[q_dim]`/`[kv_dim]` QK-Norm 及 3:1 SWA）与 IBM 企业级 `Granite 3.x / 4.0`（四重 muP 缩放系数：`embedding_scale`、`attention.scale`、`residual_scale`、`1 / logit_scale`）；② 新一代 **Mamba-2 选择性状态空间模型（SSM）** 及其三大端侧混合变体——NVIDIA `Nemotron-H`（按层分离的 Mamba-2 / 无 RoPE GQA / ReLU² FFN）、TII `Falcon-H1`（同层并行的 GQA + Mamba-2 + 串行 SwiGLU）和 IBM `Granite-4.0-Hybrid`（按层交替的 Mamba-2 / Norm-RoPE GQA + muP 缩放 SwiGLU）。上游 `llama.cpp` 对这四类 SSM 模型共享完全一致的 `build_mamba2_layer` 张量契约（`ssm_in` / `ssm_conv1d` / `ssm_dt.bias` / `ssm_a` / `ssm_d` / 分组 `ssm_norm` / `ssm_out`）。
- **决策**：
  1. **稠密路径零分叉复用**：在 `LlamaModel` / `LlamaMetalRunner` / `LlamaTrainer` 中支持可选 Pre-Norm（`olmo2` 为 `None`）、Post-Norm（`post_attention_norm` / `post_ffw_norm`）、按张量维度自动判别逐头 `[head_dim]` 或全向量 `[q_dim]`/`[kv_dim]` QK-Norm、逐层 `is_swa` 掩码，以及 Granite 的四重 muP 缩放系数与可选 MLP 偏置，统一承载 `olmo2`（含 OLMo 3）与 `granite`。
  2. **落地 `LayerState::Ssm { state, conv_hist }` 与 0-ULP `mamba2_scan_head` 内核三件套**：按 `ARCHITECTURE.md` §5.2 补齐 `LayerState::Ssm`（支持 `PrefixCache` 检查点恢复与 `ADR-005` 投机验证只读扫描 + 重放提交）；在 `tm-cpu` 实现 `generic`、`aarch64::neon_v80` 与 `x86_64::avx2` 三档 `mamba2_scan_head`（统一 8 路成对树形 FMA 归约，达成全 CPU ISA **0-ULP** 逐位一致），并在 `tm-metal` 实现 `mamba2_conv_scan_f32` GPU 内核。
  3. **单一 `Mamba2Model` 统一驱动四类 SSM/混合架构（`mamba2`、`nemotron_h`、`falcon-h1`、`granitehybrid`）**：将每层建模为可组合的算子序列（纯 `Mamba2Mixer`、按层异构 `Ssm | Attn | Relu2Ffn`、或同层并行 `Attn + Ssm -> SwiGLU`），严格遵守分组 RMSNorm（`n_group` 组独立归一化）与 `ssm_d` 按头广播契约，并配套 `Mamba2Trainer` 支持 `O(1)` 块边界状态检查点的精确 QLoRA 反向传播。
- **后果**：新增一套 Mamba-2 核心算子即可一举打通 `mamba2`、`nemotron_h`、`falcon-h1`、`granitehybrid` 四大架构（连同 `olmo2`/`granite` 共 6 类架构标识），使 `tinymodel` 对 Hugging Face 现代 ≤8B 文本与混合架构实现近乎全量覆盖，且保持推理热路径零堆分配与 `micro` 档静态体积预算。

## ADR-018：通用细粒度稀疏 MoE 子模块（`SparseMoeFfn`）与 P2a 架构群支持（2026-11-24）

- **状态**：已接受
- **背景**：按 `docs/research/15-hf-sub8b-architectures.md` P2a 路线，端侧 ≤8B 稀疏混合专家模型（`olmoe`、`granitemoe`、`granitehybrid`/`granitemoehybrid`、`qwen2moe`、`qwen3moe`、`bailingmoe2`）可将每 token 访存压至 0.2B–1.0B，显著缓解 Pixel 8、RK3588 与 Pi 5 的内存带宽瓶颈；此前 MoE 路由与专家求值仅内嵌在 `inkling2.rs` 中，尚未复用于标准 Attention 与 Mamba-2 混合主干。
- **决策**：
  1. 在 `crates/tm-models/src/moe.rs`（`#![forbid(unsafe_code)]`）新增可复用的 `SparseMoeFfn` 与预分配 `MoeScratch`，支持三维打包专家张量（分离 `ffn_{gate,up,down}_exps.weight` 与融合 `ffn_gate_up_exps.weight` 零拷贝切片，各带自身 `DType`）、`Softmax` / `Sigmoid` / `SoftmaxWeight` / `SqrtSoftplus` 门控、可选 `exp_probs_b.bias` 路由偏置、`expert_weights_norm`（`6.103515625e-5` F16 下限保护）与 `expert_weights_scale`，以及可选共享专家（`ffn_{gate,up,down}_shexp.weight` 及 `qwen2moe` 的 `sigmoid(ffn_gate_inp_shexp)` 门控）；单步与批处理严格按确定性 `0..n_expert_used` 顺序归约以保持 `0-ULP` 批不变性。
  2. 将 `SparseMoeFfn` 同时挂载到 `LlamaModel`（解锁 `olmoe`、`granitemoe`、`qwen2moe`、`qwen3moe`、`bailingmoe2`，并顺带接入同构稠密架构 `exaone`）与 `Mamba2Model`（解锁 `expert_count > 0` 的 `granitehybrid` / `granitemoehybrid`）。
  3. 在 `tm-metal` 新增单 `MTLCommandBuffer` 零 CPU 往返的 GPU 路由与间接专家偏移内核（`moe_router_topk_f32` + 索引化专家投影），并在 `tm-train`（`LlamaTrainer`、`Mamba2Trainer`）补齐通过激活专家、共享专家与门控路由器的 **0-ULP** 前向门禁及精确解析反向传播。
- **后果**：无需新增底层 CPU SIMD 指令即可在稠密 Attention 与 Mamba-2 混合两条主干上同时解锁全部主流端侧细粒度 MoE 架构，保持 token 生成零堆分配与全栈 `CPU + Metal + QLoRA` 一致性。

## ADR-019：通用多模态视觉编码器（`VisionModel`）与阶段加载 VLM 运行时（2026-11-25）

- **状态**：已接受
- **背景**：按 `docs/research/15-hf-sub8b-architectures.md` §4.2 P2 与 `ROADMAP.md` M6，2025–2026 年主流端侧 ≤8B 模型（`Qwen3.5`、`Qwen3-VL`、`Qwen2.5-VL`、`Gemma 3/4`、`Ministral 3`、`SmolVLM`、`LFM2-VL`）普遍以原生 VLM 形态发布，在 `llama.cpp` 生态中统一通过独立 `mmproj` GGUF 承载视觉编码器与多模态投影器。端侧设备（Apple M4 / Pixel 8 / RK3588 / Pi 5）内存受限，不能让视觉编码器权重在纯文本解码阶段常驻内存，也不能引入重型第三方图像依赖膨胀 `micro` 档体积。
- **决策**：
  1. 在 `crates/tm-models/src/vision.rs`（`#![forbid(unsafe_code)]`，零新增外部 crate）实现兼容 `llama.cpp` / `mtmd` `mmproj` GGUF 规范的零拷贝 `VisionModel`，统一覆盖四大视觉编码器与投影族：**SigLIP / Gemma 3 & 4**（2D Patch Conv + 可学习位置编码 + Pre-LN + 空间平均池化 + `mm.soft_emb_norm` + 线性投影）、**Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5**（3D 时序-2 卷积 `v.patch_embd.weight` + `.weight.1` + 2D Vision RoPE + 融合 QKV + SwiGLU + 2×2 空间合并 MLP + 3D M-RoPE 坐标）、**Pixtral / Mistral-3**（2D Vision RoPE + Pre-RMSNorm + SwiGLU + `mm.patch_merger`）及 **SmolVLM / LFM2-VL**（双线性位置编码插值 + Pixel-Shuffle MLP），并内置纯 Rust PPM/PGM/BMP 解码、Keys 双三次缩放与 Qwen-VL `smart_resize_dims`。
  2. 在全部五大主干（`LlamaModel`、`Qwen35Model`、`Gemma4Model`、`Lfm2Model`、`Mamba2Model`）及对应的 Apple Metal GPU Runner（`MetalRunner::forward_embed`）补齐零堆分配 `forward_embed` 视觉嵌入注入接口，在 `tm-runtime` 提供 `Session::prefill_multimodal` 与**阶段加载（Staged Load）**`encode_image_staged`（编码完成后立即释放 `mmproj` mmap，稳态解码零额外内存占用），并在 `tm-cli` `run` 接入 `--mmproj <file> --image <file>`。
- **后果**：零外部依赖一次打通全栈原生多模态推理（CPU + Apple Metal），全部 4 大视觉族通过独立 FP64 Python Oracle（`tools/oracle/p2_vision_oracle.py`）对齐与 CPU/Metal `forward_embed` 0-ULP/精确一致验收，且不影响 `micro` 档纯文本静态二进制体积。

## ADR-020：NVIDIA CUDA 后端（`tm-cuda` 动态 Driver API + CUDA Graph）与原生 `NVFP4` (`ggml_type = 40`) 支持（2026-11-27）

- **状态**：已接受
- **背景**：按 `ROADMAP.md` M5 GPU 后端顺序（Metal → Vulkan → CUDA）及 Unsloth Dynamic 混合精度 GGUF（如 `Inkling-2-Mini-UD-Q8_K_XL.gguf` 采用 `GGML_TYPE_NVFP4 = 40` + 逐专家 `F32` `.scale`），需要为 `tinymodel` 落地零编译期 CUDA SDK 硬依赖的 `tm-cuda` 后端，并在全栈补齐 `DType::NvFp4` 内核三件套及 macOS 16GB 统一内存零 Swap 调度。
- **决策**：
  1. **动态 `libcuda` Driver API + 双路径 PTX 构建（`crates/tm-cuda`）**：通过 `libloading` 在运行时动态加载 `libcuda.so.1`（macOS / 无 GPU 宿主机可无痛编译检查）；`build.rs` 自动检测 `nvcc` 编译 `kernels/cuda_ops.cu`（无 `nvcc` 时回退到随仓预编译 `ptx/cuda_ops.ptx`）。每次 `cuLaunchKernel` 前显式校验线程块与动态共享内存上限。
  2. **双模态 `__dp4a` MMVQ + `wmma` Tensor Core GEMM + 单次 `cuGraphLaunch` 解码**：移植并扩展 `Strata`（MIT）风格 4-warp 协同 `__dp4a` MMVQ（覆盖 `Q4_0`/`Q4_1`/`Q8_0`/`Q5_K`/`Q6_K`/`F16`/`BF16`/`F32`/`NVFP4`）与 `16×16×16` FP16 Tensor Core 预填充 GEMM；`LlamaCudaRunner`（覆盖稠密与 `SparseMoe` 架构群）与 `Qwen35CudaRunner`（严格遵循 `GDN_CONTRACT` 五大不变量）共享绑定词表 `Arc<CudaBuffer>`，并将整步 Decode 捕获为可参数化更新 `(token_id, pos)` 的 `CUDA Graph`，消除百余次内核发射开销。
  3. **原生 `DType::NvFp4` (`ggml_type = 40`, `4.50 bpw`) 与 macOS 统一内存分层增强**：在 `tm-core` / `tm-cpu` 实现 `BlockNvFp4`（4×`UE4M3` 子块缩放 + 64×`E2M1` 码本）及 `generic` / `neon` / `dotprod` 4 行 `vqtbl1q_s8 + vdotq_s32` 内核（全四档 ISA **0-ULP** 逐位一致）；在 `Inkling2Model` 支持逐专家 `.scale`、macOS `F_NOCACHE` 无缓存 8 路并发 SSD 流式直读、稠密 `BF16` 权重 `mlock` 防压缩与 32-token 锁步批处理 Prefill。
- **后果**：`tinymodel --cuda` 在 NVIDIA Tesla T4 (`sm_75`) 上通过 L1/L3 对齐校验并在核心 MMVQ/GDN 微基准上达到 `Strata` 的 `100%–112%`；Apple M4 (16 GB) 可无 Swap 流畅运行 21.30 GiB `Inkling-2-Mini-UD-Q8_K_XL`（RAM MoE 有效带宽 `63.2 GB/s`，`lm_head` `66.2 GB/s`）。

## ADR-021：Vulkan P0 性能优化三件套——预录制解码命令缓冲 + CPU/GPU 异步分拆 MoE、全 GPU 单 CB `DSpark` (`DFlashVkRunner`) 与 `OpSDotKHR` (`dp4a`) 融合解码内核（2026-11-26）

- **状态**：已接受
- **背景**：在远程 NVIDIA L4（`sm_89`，`23 GiB` GDDR6）与本机多显卡对比分析 `tinymodel` Vulkan 后端与 `Strata v0.1.69` CUDA/Metal 后端的性能差距时，定位到三大 P0 瓶颈：① `Inkling2VkRunner` 单步解码每 token 动态录制 24 段 Vulkan Command Buffer（`3.37 ms/tok` CPU 开销），且显存放不下的外层 MoE 专家（`14.03 ms/tok`）纯靠主机 DDR 串行求值，闲置了 PCIe 零拷贝带宽与 GPU 算力；② `DSpark`（`dflash`）投机草稿器此前在主机 CPU 运行并通过 PCIe 逐步回传/投影，导致 `k=3` 投机解码（`20.26 tok/s`）未能显著超越纯解码（`20.49 tok/s`）；③ 在启用 `CoopMatF16` 预填充的独立显卡（NVIDIA L4、AMD RDNA4）上，权重保持 AoS `BlockQ4_0`/`BlockQ8_0` 布局以兼容 `gemm_coopmat_f16`，导致单步解码退回逐半字 `uint16` 读取与 FP32 解包乘加（`Qwen3.5-9B-Q4_0` 仅发挥约 `65%` 显存带宽）。
- **决策**：
  1. **零录制开销 `BakedCb` 解码图 + CPU DDR 与 GPU 零拷贝 PCIe 异步分拆 MoE（P0-1）**：在 `VulkanContext` 扩容持久描述符集缓存（`32,768` 组）并引入可重放的 `BakedCb`，将动态 `pos`/`tau` 下沉至持久映射 `dyn_pos_buf`，使稳态解码 CPU 录制开销降至 `0.00 ms/tok`；对主机内存层 MoE，将 Top-8 激活专家按 `TM_VK_HYBRID_GPU_EXPS`（独立显卡默认分担 `2` 个专家）拆分为主机多线程 AVX2/NEON 与 GPU `VK_EXT_external_memory_host` 零拷贝子命令缓冲并发执行，并在统一归约阶段按原始 `0..top_k` 顺序精确累加。
  2. **100% GPU 单 Command Buffer `DFlashVkRunner` + `0-ULP` 去重分组验证（P0-2）**：新增 `crates/tm-vulkan/src/dflash_runner.rs`（`dflash_ops.comp`、`dflash_attn.comp`），直接借用目标模型驻留显存的 `tok_embd` 与 `output`（省去 `938 MiB` 重复显存），将“提交窗口特征注入（`inject_batch`）+ `bs=8` 非因果分块注意力三层 Transformer + `k` 步链式循环 Markov 头 + 软上限贪心 Argmax”合并为**单次 Vulkan 提交**（零中间 CPU-GPU 同步，仅回读 `4 × k` 字节草稿 token ID），支持可选 `TM_VK_DRAFT_VOCAB` 高频+特殊词表裁剪加速；目标模型验证窗口（`w <= 8`）采用单次读权重的寄存器多步 GEMV（`M = 4/8`）与专家去重寄存器 MoE（`op = 5`），严格保持与单步解码 `0-ULP` 逐位一致（`AGENTS.md` §9）。
  3. **全布局 `OpSDotKHR` (`dp4a`) 整数点积 GEMV + 单工作组融合 `RMSNorm + Q8_1`（P0-3）**：基于 SPIR-V `SPV_KHR_integer_dot_product`（`OpSDotKHR` `4×i8` 硬件加速指令，无需 `#![feature]`）补齐 AoS 与 SoA 全套解码内核（`gemv_dp4a`、`gemv_pair_dp4a`、`gemv_qkv_q4_0_dp4a`、`gemv_pair_silu_q4_0_dp4a` 及其 SoA 变体与 `inkling2_moe_dp4a`），解决 AoS 双块 `36B = 9 × uint32` 对齐加载与 `Q8_0` 8 通道合并读取问题；配套单工作组零全局屏障（`sg == 32` 快路径）融合 `rms_norm_q8_1.comp`，一次全局访存同时输出 FP32 归一化向量（供残差/路由使用）与 `Q8_1` 量化块，并统一接入 `Qwen35VkRunner`、`LlamaVkRunner`、`Inkling2VkRunner` 与 `DFlashVkRunner`（支持 `TM_VK_DP4A=0` 降档对照）。
- **后果**：在不引入任何外部依赖或破坏 `Fallback`/`llvmpipe` 兼容性的前提下，全面消除 Vulkan 解码录制开销、CPU-GPU 草稿往返同步与 FP32 解包算术瓶颈，并通过 NVIDIA、Intel ANV 与 `llvmpipe` 多驱动对齐门禁与 `0-ULP` 投机窗口确定性验证。

## ADR-022：Vulkan P1/P2 深度优化六件套——自适应置信度投机控制、词表范数排序与验证图预烘焙、隔离式 `Q8_1` 融合算子、短窗口 PCIe/DDR 分工、`Q6_K dp4a` + GDN 融合解码及双缓冲流水上传（2026-11-27）

- **状态**：已接受
- **背景**：完成 Vulkan P0 优化后，在 NVIDIA L4（`23 GiB` GDDR6 + PCIe Gen4）上的逐阶段硬件时间戳剖析揭示了剩余六项次生瓶颈：① `DSpark` 在开放域散文等低接受率（`~36%`）文本上固定生成 `k=3` 草稿，导致验证窗口成本高于收益（`19.38 tok/s` 低于纯解码 `24.27 tok/s`）；② 朴素 `0..N` 词表截断会漏掉 `o200k_base` 高 ID 编程符号，且 `w=2..8` 多 token 投机验证窗口仍动态录制 Command Buffer；③ 将 `Q8_1` 量化算子塞入主干大着色器（`inkling2_ops.comp` / `inkling2_moe.comp`）会抬高共享内存占用并拉低 SM 驻留度，而未融合 `quantize_q8_1` 会引入额外全局屏障；④ 短 prompt（`w <= 64`）混合预填充仅走单侧 PCIe 或单侧 CPU 未能并行吃满双通道带宽；⑤ `Q6_K`（如 `Qwen3.5` 24.8 万词表 `output.weight`）尚未接入 `OpSDotKHR`（`dp4a`），且 GDN/FullAttn 解码仍存在可融合的门控与激活量化步骤；⑥ 单缓冲 `64 MiB` staging 上传使磁盘/页缓存拷贝与 PCIe DMA 严格串行。
- **决策**：
  1. **Markov 在线置信度门控与收益守护控制器（P1-1）**：在 `dflash_ops.comp`（`op=9`）零额外共享内存复用 `wg_reduce_sum` 在线计算精确软上限 Softmax Top-1 概率 `p_top1`，并在 `tm-cli` 引入零堆分配 `DSparkAdaptiveCtrl`——既在提交 26B 目标验证前即时截断低置信度尾部草稿，又按 EMA 接受率与实测单步吞吐守护动态调节 `active_k ∈ 0..=max_k`（`k=0` 冷却期通过动态槽位累积特征并在恢复探测时批量注入）。
  2. **`||markov_w1[id]||_2` 词表重要性排序 + 全窗口 `BakedSpecPlan` 预烘焙（P1-2）**：`DFlashVkRunner` 在 `TM_VK_DRAFT_VOCAB` 裁剪时保留 ASCII 头尾特殊 token 并按 `markov_w1` 行 L2 范数降序选出高活跃子集（升序排列保确定性平局规则）；`Inkling2VkRunner` 为 `w ∈ 1..=8` 缓存完整预录制 `BakedSpecPlan`（含动态 `dspark_taps_buf` 写入偏移与按窗口规模自适应缩放的 PCIe 并发专家数），将多步验证的 CPU 录制开销降至 `0.00 ms`。
  3. **隔离式零屏障 `Q8_1` 融合着色器与并行投影波次（P1-3）**：将 `Inkling-2` 的 `rmsnorm_q8_1`、`sigmoid_mul_q8_1` 与 `moe_situ_glu_q8_1` 隔离至独立 `inkling2_q8_ops.comp`，确保主干 FP32/MoE 着色器零额外共享内存与满驻留度；同时引入 `dispatch_gemv_prequant` 恢复注意力多分支单波次并发发射并裁掉 SWA 层冗余 KV 输入拷贝，在 `DFlashVkRunner` 融合 `op=4/8` `Q8_1` 打包驱动 `lm_head` `dp4a`。
  4. **短窗口预填充批量输出与 PCIe/DDR4 专家并发切分（P1-4）**：放开 `w >= 2` 批量 2D 输出阶段与 `final_tap` 提取；在 `w ∈ 9..=64` 混合卸载预填充中按专家 ID 50/50 切分（GPU 零拷贝 PCIe 负责前半专家，`moe_reduce` `max_e_excl` 过滤；主机多线程 DDR 并发负责后半专家），而 `w > 64`（如 `pp512`）保持全 GPU `CoopMatF16` 分组 MoE 复用专家权重。
  5. **SWAR 符号扩展 `Q6_K × Q8_1` `dp4a` GEMV + GDN/FullAttn 融合解码（P2-1）**：在 `gemv_dp4a.comp`（含 `M=1/4/8`）与 `gemv_pair_dp4a.comp` 新增 `DTYPE=4`（`Q6_K`），利用无借位 SWAR 位运算将 4×6-bit `(q - 32)` 直接扩展为有符号 `int8x4` 送入 `OpSDotKHR`（零额外 `dm.y` 修正项）；在 `Qwen35VkRunner` 新增 `gdn_prep_decode.comp`（合并 `gdn_gates` + `gdn_conv_silu_l2`）、`gdn_norm_gated_silu_q8_1.comp` 与 `sigmoid_mul_q8_1.comp` 消除中间激活回写重读。
  6. **双缓冲 `2 × 8 MiB` 固定内存流水线 DMA 上传（P2-2）**：在 `VulkanContext` 将单块 `64 MiB` staging 替换为双槽 `2 × 8 MiB` 环形缓冲（主机峰值常驻减半至 `16 MiB`），通过 `write_bytes_from_chunks` 让槽 `i & 1` 的 CPU `pread`/`memcpy` 与槽 `1 - (i & 1)` 的 GPU `vkCmdCopyBuffer` PCIe DMA 全程流水重叠。
- **后果**：在 NVIDIA L4 实测中，`Inkling-2-Mini + DSpark` 开放域散文从负加速 `19.38 tok/s` 提升至 `22.08 tok/s`（`+13.9%`，被拒草稿减少 `52.5%`），Rust 代码在 `TM_VK_DRAFT_VOCAB=65536` 下保持 `88` 接受数与逐位一致 `last_tok` 达 `29.22 tok/s`（短 prompt `pp39` 提速 `+12.6%`），`Qwen3.5-9B` 与 `Inkling-2-Mini`（`26 GiB`）加载耗时缩短 `12.2%–20.4%`，且全量通过本地 NVIDIA、Intel ANV 与 `llvmpipe` 三驱动对齐门禁。

## ADR-023：`qwen35moe`（Qwen3.6-35B-A3B）混合 GDN + 稀疏 MoE 双后端接入与 `Q8_0` 3D 专家 8-lane 合并访存（2026-11-27）

- **状态**：已接受
- **背景**：在与 `Strata` 支持的全部模型家族对比实测中，`Qwen3.6-35B-A3B` 采用 `general.architecture = "qwen35moe"`：主干注意力与状态空间层沿用 3:1 交错的 `Gated DeltaNet`（30 层）与门控全注意力（10 层），但每层 FFN 替换为 **256 路由专家 Top-8（Softmax 重归一化，`norm_weights = true`）+ Sigmoid 标量门控共享专家（`ffn_gate_inp_shexp.weight`）**，且 GGUF `block_count = 41` 包含末尾 1 层 `nextn_predict_layers = 1` MTP 预测块、同时省略顶层 `feed_forward_length` 元数据。此前 `Qwen35Model` 与 `Qwen35VkRunner` 仅接受稠密 `"qwen35"`，且 `moe_indexed_gemv.comp` 的 `Q8_0`（`DTYPE = 2`）分支在 `sg_size <= 32` 下逐块单字节串行读取，未能发挥高带宽显存潜力。
- **决策**：
  1. **统一 `qwen35` / `qwen35moe` 模型与状态契约**：在 `tm-models::qwen35`、`tm-vulkan::qwen35_runner`、`tm-runtime` 与 `tm-cli` 同时识别 `"qwen35"` 与 `"qwen35moe"`；自动按 `block_count - nextn_predict_layers` 裁剪尾部 MTP 块，兼容缺失顶层 `feed_forward_length` 的 MoE GGUF，并将 `"qwen35moe"` 纳入 `parse_moe_arch_params` 的 `default_norm_w = true` 默认规则。
  2. **零拷贝复用 `SparseMoeFfn` 与单 CommandBuffer Vulkan MoE 管线**：CPU 端将 `Qwen35LayerWeights::ffn` 泛化为 `Dense | Moe(Box<SparseMoeFfn>)`（保持单 token 与批处理 `0-ULP` 逐位一致及热路径零堆分配）；Vulkan 端在 `Qwen35VkRunner` 接入 `PendingMat3D`、`moe_router_topk`、`moe_indexed_gemv`（按 `gemv_nr` 启用 `NR=4` 四行复用）与 `moe_reduce`（含 `mode=1` Sigmoid 共享专家门控归约，且 `ffn_gate_inp_shexp` 固定读取 `s_xb` 避免被共享专家 `s_hb` 量化覆盖）。
  3. **工作组级共享内存并行路由（`moe_router_topk.comp` `WG=64`）与 `moe_indexed_gemv.comp` `Q8_0` 8-lane 合并向量化**：将 `moe_router_topk.comp` 从单线程全局内存选择排序升级为每 token 单工作组（`WG = 64`）共享内存（`sh_probs[512]` / `sh_sel[512]`）并行归约与精确索引平局裁决（`e_a < e_b`）；同时将 `moe_indexed_gemv.comp` 的 `DTYPE == 2u` 升级为跨 Subgroup 宽度（`8/16/32/64`）可移植的 8-lane 协作块步进（每轮并行解包 `sg_size / 8` 个 `Q8_0` 块，使用 32-bit `w32` 读取与 `vec4` 激活点积，零 `subgroupShuffle`）。
- **后果**：`tinymodel` 在 CPU 与 Vulkan GPU 双后端原生支持 `Qwen3.6-35B-A3B` 等 `qwen35moe` 模型；合成 `F32` 与 `Q8_0` 多步解码/预填充对齐测试在 NVIDIA、Intel ANV 与 `llvmpipe` 三套驱动全部通过（`F32 rel <= 1e-5`、`Q8_0` 批处理与逐步解码 `rel <= 1e-5`）。

## ADR-024：`main` 融合全家族 CUDA 推理扩展——多分片 GGUF + `qwen4exp`（`Qwen3.8-Flash-Next`）与 `.strata` v1 `hy4flash`（`Tencent Hy4-Flash`）原生支持（2026-11-27）

- **状态**：已接受
- **背景**：将 `origin/feat/cuda` 与 `feat/inkling2-colab-opt` 合入 `main` 后，`tinymodel` 需在 `--cuda` 模式下完整支持 `Strata` 当前覆盖的全部四大稀疏 MoE 模型家族并完成同机实测对比：① `Inkling-2-Mini`（`inkling2_loop` + `dflash` `DSpark`）与 `Qwen3.6-35B-A3B`（`qwen35moe`）此前仅有 Vulkan/CPU 路径；② `Qwen3.8-Flash-Next`（`general.architecture = "qwen4exp"`）采用双分片 GGUF（`-00001-of-00002.gguf` + `-00002-of-00002.gguf`）、`GSQ-RCO` 混合量化（含 `ggml_type = 42` `Q2_0`、`Q3_K`、`Q4_K`、`Q5_0`、`IQ4_NL`、`IQ4_XS`、`BF16`）、4 流低秩超连接（`HC`）、Sigmoid 门控 `GDN`、QSA 压缩块稀疏注意力、每层 512 路由专家及 `26.8 GiB`（3.2 亿行）PLE N-gram 词表；③ `Tencent Hy4-Flash` 仅以 `.strata` v1.0/v1.1 容器发布（ZSTD 压缩 JSON 清单 + 内嵌 HuggingFace `tokenizer.json`、`S_K`［`S1.25`..`S8_K`］与 `Q8_ROW` 量化、`56.04 GB` Section 4 `LatentMoE` 专家体、非吸收双频 MLA + 可学习注意力汇聚点 `learnable_sink_param`、以及 `64 MiB` 热种子 Section 2 + `67.6 GB` 外部 `Hy4-Flash-Engram-Q8.strata` 页式记忆表）。
- **决策**：
  1. **全家族统一 `CudaRunner` 调度与 `Inkling-2` / `DSpark` / `Qwen3.6` CUDA 落地**：修复 `CudaContext` 默认流顺序保证，在 `tm-cuda` 新增 `Inkling2CudaRunner`（24 物理层 × 3 循环 = 48 逻辑槽、对数桶相对位置偏置 SWA、`CudaGraphExec` 零录制解码）、全 GPU 单次提交 `DFlashCudaRunner`（共享目标词嵌入与输出头、在线置信度门控与确定性投机窗口提交）及 512 专家共享内存并行路由 `Qwen35CudaRunner`。
  2. **零重排双分片 GGUF 直读与 `Qwen4Exp`（`Qwen3.8-Flash-Next`）CPU + CUDA 全栈支持**：在 `tm-gguf` 自动发现并映射同目录 `-NNNNN-of-MMMMM.gguf` 分片（零 `.pack` 磁盘膨胀）；在 `tm-core`/`tm-cpu`/`tm-cuda` 补齐 `Q2_0`（`type=42`，18B/64 权重 `{-1,0,+1,+2}×d`）、`Q3_K`、`Q4_K`、`Q5_0`、`IQ4_NL`、`IQ4_XS` 编解码与 `__dp4a` 主干/MoE 索引内核，并为 `BF16`/`F16`/`Q4_K`/`IQ4_XS` 单步解码引入 4-warp 协作 128-bit 向量化归约；在 `tm-models::qwen4exp`（零热路径堆分配）与 `tm-cuda::qwen4exp_runner` 实现 4 流低秩 `HC`、Sigmoid-`GDN`、`*pos_dev` 驱动的全程 `CudaGraphExec` QSA 稀疏块选择注意力，以及自持有安全 `GgufFile` 句柄（彻底消除裸指针生命周期风险）加主机内存充裕时 16 线程顺序页缓存预热的零拷贝 PLE 查表。
  3. **`.strata` v1 容器直读与 `Hy4-Flash`（`Hy4Model` + `Hy4CudaRunner`）全栈支持**：在 `tm-tokenizer` 新增零外部依赖 HuggingFace `tokenizer.json` 加载器与 `DeepSeek3ByteBpe` 预分词；在 `tm-models::hy4`（`#![forbid(unsafe_code)]`）与 `tm-cuda::hy4_runner` 原生解析 `.strata` 6 段式页对齐容器与外部 `EngramShard`（Section 2 二分热种子 + Section 4 `4096 B` Clock-LRU 页缓存），以 `64 MiB` 块流式将 Section 1 主干与 Section 4 专家体直接灌入显存（主机常驻开销 `< 512 MiB`，跳过冗余 `cuMemsetD8` 清零），并在 GPU 实现 `BlockQ8_1_G64` × `S_K` / `Q8_ROW` `__dp4a` MMVQ、并行多槽 `LatentMoE`（`SmoothQuant` `sq16` + 截断 SwiGLU）、双频非吸收 MLA（SWA 环形缓冲扩容至 `window + MAX_CUDA_BATCH` 保证批处理无冲突）与 42 层完整 `CudaGraphExec` 解码；同时加固 `block256_reduce_sum` 双屏障重入安全性。
- **后果**：`tinymodel` 在 `main` 分支原生打通 `Strata` 全部四大模型家族的 CPU 参考实现与 `--cuda` GPU 加速路径，全工作区通过 `clippy -D warnings` 及 `F32` / 混合低比特多步端到端对齐门禁（`parity_cuda` 全 6 套件全绿）。

---

## ADR-025：P0–P2 全栈内核与投机优化（内置 `nextn` MTP & `DFly2`、MoE 分桶 Tensor Core GEMM、融合双门控 MoE、矩阵吸收式 MLA、锁页异步 H2D、`sm_80+` PTX & L2 驻留及 `Q2_0` / DDR MoE 卸载）

- **状态**：Accepted（2026-11-27）
- **背景**：在 `ADR-024` 打通 `Strata` 四大家族后，对标 `RTX PRO 6000 Blackwell` 实测剖析暴露出六项结构性优化空间：① `Qwen3.6` 的 GGUF 内置 `blk.{L}.nextn.*` MTP 层与 `Hy4-Flash` `.strata` 内置 5 层 `model.dfly_layers.*`（`DFly2`）尚未参与投机草稿；② 稀疏 MoE 在 `n_tok >= 16` 预填充时逐 token 走索引 GEMV，未利用 Tensor Core；③ MoE 解码分开执行 `gate_exps`、`up_exps`、`SwiGLU/SiTU` 与重编码内核，重复读取输入并产生跨内核气泡；④ `Hy4-Flash` 非吸收式 MLA 在 `max_ctx=4096` 下需展开 `~9.19 GiB` 多头 KV 缓存；⑤ H2D 走同步拷贝且单份 `compute_75` PTX 未利用 Ampere+ L2 持久化缓存；⑥ `tm-cpu`（`x86_64`）与 `tm-vulkan` 缺少原生 `Q2_0` 内核，且超显存稀疏 MoE 缺少零拷贝主机 DDR 卸载路径。
- **决策**：
  1. **内置神经草稿头（P0-1）**：在 `tm-models` 与 `tm-cuda` 原生支持 `Qwen3.5/3.6` 的 `.nextn.{enorm,hnorm,eh_proj,shared_head_norm}` 链式 GPU MTP（含 GDN 状态快照零矩阵乘重放与单步 `fix_tokens` 延迟补齐）以及 `Hy4-Flash` 5 层并行掩码 + 链式残差修正 + `confidence_head` 置信度门控 `DFly2`（共享主干 `[25, 29, 33, 37, 41]` 层潜变量 KV），统一接入 CLI `--spec auto|mtp|suffix` 与 `<5%` 净增益自动熔断器 `SpecController`。
  2. **稀疏 MoE 分桶 Tensor Core 预填充与双门控融合解码（P0-2 & P0-3）**：新增确定性 `0..n_ent` 专家分桶 `moe_build_expert_buckets_u32` 与 16B 对齐共享内存 `wmma_moe_grouped_f32`（`BM=64, BN=16, BK=32`，`n_tok >= 16` 自动启用）；在 `n_tok < 16` 时当 `gate/up` 同量化格式，启用单次读 `Q8_1` 激活的 `moe_indexed_dual_gu_act_f32`（支持标准 `SwiGLU` 与 `Inkling-2` `SiTU`）及 `hy4_latmoe_dual_gu_swiglu_sq_f32`。
  3. **矩阵吸收式 MLA（P1-1）**：将 `Hy4` 的 CPU 与 CUDA 注意力切换为压缩潜变量缓存 `[cap, kv_lora + qk_rope]` FP16（`576` 维 vs 原 `16,384` 维，**压缩 28.4×**），配套 SWA 跨圈因果分块保护。权衡记录：吸收式 MLA 直接省去 `8.87 GiB` 显存并在长上下文（`≥4K`）显著降低注意力带宽；但在短上下文（`<512`）单步验证下因按头吸收 `W_kb` 计算量高于单 token `kv_b_proj` MMVQ，后续可在 `sm_80+` 上视上下文长度自适应双路径切换。
  4. **锁页异步 H2D、`sm_80+` PTX 双编译与 L2 驻留（P1-2 & P1-3）**：封装 `CudaPinnedBuffer`（`cuMemHostAlloc`）+ `cuMemcpyHtoDAsync_v2` / `cuMemcpyDtoDAsync_v2` 及 `.strata` 双缓冲异步流式上云；`build.rs` 并行产出 `compute_75` 与 `compute_80` 双份 PTX 按 `cc_major >= 8` 分派，并通过 `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW` 将高频共享权重 / 草稿头钉入持久 L2 缓存。
  5. **`AVX2` & Vulkan 原生 `Q2_0` 内核及 CUDA 零拷贝 DDR MoE 卸载（P2）**：补齐 0-ULP 对齐的 `avx2::{vec_dot,gemv,gemm}_q2_0_q8_0` 与 Vulkan SPIR-V `DTYPE=6`（`gemv_dp4a`、`gemv_res`、`moe_indexed_gemv`、`gemm_tiled`、`gemm_coopmat_f16`、`embed`）；在 `tm-cuda` 引入 `CU_MEMHOSTALLOC_DEVICEMAP` 零拷贝主机映射专家卸载（`TM_CUDA_MOE_HOST_OFFLOAD`，登记于 `docs/SETTINGS.md`）。
- **后果**：全工作区零警告通过 `L0/L1/L3/L5` 对齐与多步投机贪心逐位确定性门禁；在同台 **RTX PRO 6000 Blackwell** 上，`Inkling-2-Mini` 纯解码提速 **`+61.6%`（`54.39 → 87.90 tok/s`）**、`+DSpark` 代码达 **`98.90 tok/s`**；`Qwen3.6-35B-A3B` 纯解码提速 **`+36.8%`（`129.87 → 177.69 tok/s`）**，启用内置 `nextn` MTP 后代码解码达 **`200.65 tok/s`（较基线 `+61.9%`，接受率 `81.5%`）**，10 层 DDR 卸载省 **`8.14 GiB`** 显存仍达 `69.27 tok/s`；`Hy4-Flash` 净省 **`2.57 GiB`** 显存且热加载提速至 **`4.34 s`**（超越 Strata `6.0 s`），`DFly2` 接受率达 **`67.7%–71.7%`**。

---

## ADR-026：第二轮 P0–P2 深度性能与架构优化（宽 N `64×64` WMMA + `.strata` Tensor Core + 寄存器驻留批 GDN、`verify_graphs` 投机图捕获与 `qwen4exp-mtp`、高并发 `Hy4` 吸收式 MLA、CUDA/Vulkan 异构双门控 MoE 及 VRAM 热专家频率缓存）

- **状态**：Accepted（2026-11-27）
- **背景**：完成 `ADR-025` 第一轮优化并在 `RTX PRO 6000 Blackwell`（`sm_120`）复测后，进一步定位出五项制约四大家族预填充、投机验证与跨层级卸载的核心瓶颈：① CUDA 预填充 `MAX_CUDA_BATCH=64` 偏小、共享内存反量化 stride `32` 存在 bank 冲突、缺少宽 N `64×64` WMMA 块与 `.strata` `S_K` Tensor Core 路径，且 `GDN` 在多 token 时仍按步串行发射；② 多 token 投机验证（`Qwen3.6` 40 层、`Qwen3.8` 48 层）未做 `CudaGraphExec` 图捕获导致每次投机产生 700–960 次主机发射开销，`Qwen3.8` 缺少外部 `qwen4exp-mtp` GGUF 支持，且 `DSpark` / `SpecController` 在低命中域熔断后仍走慢速或未校准路径；③ `Hy4-Flash` 吸收式 MLA 仅启动 `64` 个 CTA（在 188-SM Blackwell 上仅 0.34 波）且多 token 验证按 `w` 重复读取 `W_kb`/`W_vb`；④ `Qwen3.8` `GSQ-RCO` 同一层内 `gate_exps`（`Q2_0`）与 `up_exps`（`Q3_K`/`IQ4_XS`）格式异构，且 Vulkan 缺少双门控融合 MoE 着色器；⑤ `TM_CUDA_MOE_HOST_OFFLOAD` 零拷贝卸载在专家重复命中时每次均穿透 PCIe 读取主机内存。
- **决策**：
  1. **CUDA 预填充宽 N Tensor Core、`.strata` `S_K` WMMA 与 0-ULP 寄存器驻留批 GDN（P0-A）**：将全 CUDA Runner `MAX_CUDA_BATCH` 扩容至 `512`；重写无 bank 冲突 `uint2` 向量化反量化（`WMMA_SMEM_STRIDE = 40`），为 `n_tok >= 64` 引入双倍权重复用 `wmma_gemm_mixed_64x64_f32`（`BM=64, BN=64, BK=32`），并为 `.strata` `Hy4-Flash` 新增 `wmma_hy4_sk_gemm_f32` 与专家分桶 `wmma_hy4_latmoe_grouped_f32`；新增 `gdn_causal_conv1d_batch_f32`、`gdn_step_batch_f32` 与 `qwen4exp_gdn_step_batch_f32`，将 `[S, S]` 状态驻留寄存器内一次跑完整个 token 批次，严格保持与单步递推 **0-ULP 逐位一致**。
  2. **`CudaGraphExec` 多步投机验证图捕获、`qwen4exp-mtp` 原生支持与自适应收益熔断（P0-B）**：为 `Qwen35CudaRunner`（含融合 `gdn_conv1d_snap_batch_f32` / `gdn_step_snap_batch_f32` 设备端内联状态快照与零矩阵乘重放）和 `Qwen4ExpCudaRunner` 实现按窗口长度缓存的 `verify_graphs: [Option<CudaGraphExec>; MAX_SPEC_WINDOW]`；原生解析并加载 `general.architecture = "qwen4exp-mtp"`（支持 `--mtp <path>` 及同目录 `mtp*.gguf` 自动发现，完整执行双 RMSNorm + `fc_hidden`/`fc_embedding` + 4 流 HC + QSA 块稀疏注意力 + 512 专家 MoE）；在 `SuffixDrafter` 修复首步频次门槛，为 `SpecController` 增加实测单步解码速率自动校准，并在 `Inkling-2 + DSpark` 永久熔断后自动切回单图 `ik.forward_token_greedy`。
  3. **`Hy4-Flash` 高占用率多 token 共享权重 MLA 与 `NR=4` `S_K` MMVQ（P0-C）**：新增 `hy4_mla_absorb_q`（`Grid=(64, 8, ceil(n_tok/8))` 共 `512`+ CTA，共享内存缓存最多 8 个 token 的 `q_nope` 使 `W_kb` 读取降至 `1.0×`）与 `hy4_mla_vup_gate`（`NR=2` × 8 token 共享 `attn_c`，`W_vb` 读取降至 `1.0×` + 原位 Sigmoid 门控），将主干与 `LatentMoE` `S_K` MMVQ 扩展至 `NR=4`（16 行/CTA）并新增融合 `swiglu_quantize_g64_f32`。
  4. **CUDA 异构 `(gate_dt, up_dt)` 双门控融合与 Vulkan 跨驱动双门控 MoE（P1）**：扩展 `moe_indexed_dual_gu_act_f32` 独立接收 `(gate_dtype, gate_rb)` 与 `(up_dtype, up_rb)`，解锁 `Qwen3.8` 混合量化层单遍读取激活；在 `tm-vulkan` 新增兼容 Subgroup `8/16/32/64` 及无 Shuffle 共享内存退回的 `moe_dual_gu_act.comp`（省去 `up` 中间缓冲显存）及 `inkling2_moe` `op=6`（`NR_PAIR=2` SiTU 融合）。
  5. **图捕获安全的 GPU 频率老化热专家 VRAM 缓存（P2）**：在 `tm-cuda` 新增 `CudaMoeVramCache`（由 `TM_CUDA_MOE_CACHE_EXPERTS` 控制，登记于 `docs/SETTINGS.md`），在每次 MoE 分派前于设备端运行 `moe_cache_tick_promote` 维护访问计数与槽位映射，并在 `moe_indexed_dual_gu_act_f32`、`moe_indexed_gemv_q8_1`、`wmma_moe_grouped_f32` 中命中最热专家时直读 GDDR7 槽位、未命中时回退零拷贝主机指针。
- **后果**：全工作区零警告通过 `clippy` 与全套 `L0/L1/L3/L5`（含 `n_tok=68` `WMMA64`、`Hy4` `S_K` WMMA、`TM_CUDA_MOE_CACHE_EXPERTS` **0-ULP**、`verify_graphs` 与 `qwen4exp-mtp` 贪心逐位确定性）门禁；同台 **RTX PRO 6000 Blackwell** 复测显示：**预填充全线飙升 `2.34×–7.40×`**（`Inkling-2` `337.55 → 789.88 tok/s`、`Qwen3.6` `413.48 → 2,579.79 tok/s`、`Qwen3.8` `153.20 → 1,133.54 tok/s` **反超 Strata `1,115.6`**、`Hy4-Flash` `134.94 → 425.58 tok/s`）；**投机解码再创新高**（`Inkling-2 + DSpark` 代码达 **`114.56 tok/s`** 稳超 Strata `94.5` `+21.2%` 且散文熔断回升 `+25.1%` 至 `74.60 tok/s`；`Qwen3.6 + MTP` 代码 **`239.39 tok/s`** / 散文 **`238.79 tok/s`**，较初版接近翻倍；`Hy4 + DFly2` 升至 **`44.09–44.58 tok/s`**）；**`P2` 64 槽 VRAM 专家缓存**仅加 `2.0 GiB` 显存（总 `30.59 GiB < 32 GB`）即将 `Qwen3.6` 10 层 DDR 卸载解码从 `71.20` 推高至 **`109.61 tok/s`（`+54.0%`，0-ULP）**。

---

## ADR-027：受限显存/内存主机（8 GB VRAM + 16 GB RAM + NVMe）上的 `Inkling-2-Mini Q8_0` 全栈三层调度深度优化与 3-Tier CUDA 落地（2026-11-28）

- **状态**：Accepted（2026-11-28）
- **背景**：在 `i7-12700 + 15.39 GiB DDR4 + NVIDIA T1000 8GB (sm_75, PCIe Gen3 x16) + PCIe 4.0 NVMe` 主机上实测 `25.90 GiB` 全量 `Inkling-2-Mini-Q8_0.gguf` 并与 `Strata 0.1.70` 对比时发现：① 主机端 `eval_moe_experts` 在混合模式下仍走浮点激活反量化点积（`float_act = true`），既慢于 `AVX2` 整数 `Q8_0 × Q8_0` 内积，又与 GPU `Q8_1` `dp4a` 存在微小激活量化差异；② Linux `15.4 GiB` 主机扣除 `10` 层整层 RAM 专家后剩余约 `350–600 MiB` 零头内存被闲置，同时若盲目扩至 `11` 层会挤占 NVIDIA/Vulkan 驱动页表并触发 `kswapd` Swap 换出；③ `DSpark` 投机草稿器固定按 `512 MiB + 680 MiB` 扣减显存预算，把第 5 层 `3×` 循环核专家挤出 `8 GB` 显存，且在存在 NVMe 流式层的机器上 `w = 1 + k` 验证窗口的不重复专家读盘放大会吃掉投机收益（基线掉至 `3.08–3.21 tok/s`）；④ 多 token 预填充在 NVMe 层逐专家随机 `pread` 未与 CPU `matmul_f32` 双缓冲重叠，且非 CoopMat 图灵架构 GPU 未与主机 DDR4 并发分担 `ext` 预填充专家；⑤ `Inkling2CudaRunner` 仅支持全量显存加载，在 `8 GB` 独显上直接报 `OutOfDeviceMemory`（而 `Strata --gpu 0 --ssd-experts` 同样因缺乏循环感知三层规划触发 OOM / Swap 超时 `< 0.25 tok/s`）。
- **决策**：
  1. **主机整数 `Q8_0 × Q8_0` MoE 对齐与无排空单屏障 NVMe 并发流（P0-1）**：在混合 Vulkan/CUDA 与纯 CPU 路径启用整数 `Q8_0 × Q8_0` `AVX2` 专家内积（`float_act = !runner.fused_q8_active()`），消除浮点反量化开销并实现 Vulkan / CUDA / CPU 三后端贪心序列逐 token 一致；单步解码保持每专家独立双槽（`slot` + `dn_slot`）单屏障连续 `QD = 8` `O_DIRECT` 读取，避免 `gate_up` 与 `down` 之间的队列排空气泡；Vulkan `build_decode_segments` 在 `k_cpu == 0` 时跳过主机分段中断。
  2. **防 Swap 物理内存水位上限与按层频率老化热专家 RAM 缓存（P0-2）**：在 GPU 混合卸载模式下将主机匿名 MoE + 缓存 + `340 MiB` `O_DIRECT` 槽位严格限制在物理内存 `70%` 以内（纯 CPU 模式 `84%`），并将装不满整层的零头预算自动切分为每个 `NvmeDirect` 层的 `NvmeLayerRamCache`（`TM_INKLING2_CACHE_EXPERTS` 可显式覆盖，每 64 步右移半衰老化，命中专家零系统调用直跑 `AVX2`）。
  3. **精确 `DSpark` 显存预留、NVMe 分级置信度门控与熔断直通（P0-3）**：按草稿 GGUF 实际张量字节数精算显存预留并将独显 Vulkan 安全余量收紧至 `460 MiB`，在 `8 GB` 显存上完整保住 `5` 层 `3×` 循环核专家；在存在 `NvmeDirect` 层时启用严格置信度门控（`j=0: p >= 0.25`、`j>=1: p >= 0.40 && cum_p >= 0.22`、`max_k <= 3`）及首步实测单步耗时自动校准，永久熔断后直走零拷贝单步解码。
  4. **预填充 `16` 专家连续超块双缓冲流水线与非 CoopMat PCIe+DDR4 并发分流（P1-1）**：在 `ThreadPool` 新增 `join_pair`，当 `n_uniq >= 24` 时按 `16` 专家（`4` 条带并发 `O_DIRECT`）连续超块乒乓双缓冲重叠 NVMe 顺序 DMA 与 8 核 `AVX2` `matmul_f32`，同时在超块驻留期以同超块保护策略（`try_insert_protecting`）免费预热 `NvmeLayerRamCache`；在无 CoopMat 的独显（如 `T1000`）上对全部 `w >= 9` 预填充窗口开启 `25%` PCIe GPU + `75%` CPU DDR4 并发专家切分。
  5. **`Inkling2CudaRunner` 循环感知三层异构调度与核心前缀 `CudaGraphExec`（P1-2 & P2）**：在 `tm-cuda` 封装 `cuMemHostRegister_v2(DEVICEMAP)`（`CudaHostRegistered` RAII 守卫，与 CPU `AVX2` 零拷贝共享同一份 `2 MiB` 对齐 `HugePageBytes`，零额外内存），结合动态 `cuMemGetInfo_v2` 显存水位保护、`CudaEvent`（`ev_dtoh`）异步重叠 PCIe `k_gpu = 2` / `split_e = 32` `wmma_moe_grouped` 与主机 DDR4/NVMe 专家执行、以及连续 VRAM 循环核前缀的 `core_prefix_graphs` 图捕获重放；全部新增环境变量登记入 `docs/SETTINGS.md`。
- **后果**：全工作区零警告通过 `clippy -D warnings` 及 `tm-models` / `parity_vk_inkling2` / `parity_cuda` 对齐测试；在同台 `i7-12700 + 15.39 GiB DDR4 + NVIDIA T1000 8GB + NVMe` 上，**Vulkan、Vulkan+DSpark、CUDA、CUDA+DSpark 与纯 CPU 五种模式的贪心生成 token 序列哈希 `100%` 逐位一致**（`p_code` 64 步均为 `2a276dafadb21afa`，32 步与纯 CPU 均为 `ad7bce5b3518320d`）；**`--vulkan` 单步解码从 `4.32–4.36` 跃升至 `5.21–5.35 tok/s`（`+20%–24%`）**、预填充升至 **`15.86 tok/s`（`+18.9%`）**，`host_moe` 耗时立降 `-33.0 ms/tok`；**`--vulkan + DSpark` 从 `3.08–3.21` 回升至 `4.98–5.04 tok/s`（`+58%–62%`）**；**`--cuda` 从 `OutOfDeviceMemory` 变为原生 `8.1 s` 加载、稳定达 `4.89–5.00 tok/s`（反超同机 `Strata` GPU `>20×`）**；**纯 CPU `AVX2` 解码从 `1.51` 升至 `1.79 tok/s`（`+18.5%`，达同机 `Strata` CPU `1.10 tok/s` 的 `1.63×`）**。

## ADR-028：`Inkling-2-Mini-UD-Q4_K_M` 异构混合精度（`NVFP4 + Q5_K + Q8_0 + BF16 + .scale`）全栈快路径内核与零读盘 `DEVICEMAP` 协同（2026-11-28）

- **状态**：Accepted（2026-11-28）
- **背景**：`unsloth/Inkling-2-Mini-GGUF` 的推荐平衡档 `Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.470 GiB`，共 `744` 个张量）采用五种异构张量格式混合——`20` 层专家使用原生 `NVFP4`（`ggml_type = 40`，配逐专家 `F32` `.scale`）、`4` 层敏感专家使用 `Q5_K`（`gate_up`）+ `Q8_0`（`down`）+ `.scale`、`attn_sink_proj` 使用 `BF16`、其余注意力主干与 `output.weight` 保持 `Q8_0`/`F32`。此前：① `x86_64 AVX2_TABLE` 中 `NVFP4` 与 `Q5_K` 仍回退至标量 `generic`（单核仅 `1.5 GB/s` / `8.4 GFLOP/s`），在主机 DDR4 上形成严重算力瓶颈；② CUDA `dot_moe_row_q8_1` 与 Tensor Core `dequant_tile_64x32_to_smem_f16` 尚未覆盖向量化 `DTYPE_NVFP4` / `DTYPE_Q5_K`；③ `Inkling2Model::host_importable_expert_pins` 仅导出 `Q8_0` 大页缓冲，导致 `NVFP4`/`Q5_K` 主机层无法注册 `cuMemHostRegister_v2(DEVICEMAP)` 零拷贝 PCIe 并发分流。
- **决策**：
  1. **CPU `AVX2` 0-ULP `NVFP4` & `Q5_K` 内核三件套**：在 `tm-cpu/src/x86_64/avx2.rs` 新增基于 `_mm256_shuffle_epi8` 无符号偏置 `+16` 查表 + `_mm256_maddubs_epi16` 四行共享激活的 `vec_dot/gemv/gemm_nvfp4_q8_0` 以及 `vec_dot/gemv_q5_k_q8_k`，接入 `AVX2_TABLE`/`AVX512_TABLE`，严格保持与 `generic` **0-ULP 逐位一致**，并补齐 `parity_m3` / `parity_m4` 对齐门禁与 `benches/kernels.rs` 微基准（`i7-12700` 单核 `gemv_nvfp4_q8_0` 从 `1.5–1.6 GB/s` 跃升至 **`12.2 GB/s`，`7.6×–8.1×`**；`gemv_q5_k_q8_k` 从 `8.4` 跃升至 **`39.6 GFLOP/s`，`4.7×`**）。
  2. **CUDA `__dp4a` + Tensor Core `WMMA` 原生 `NVFP4` / `Q5_K` 快路径**：在 `tm-cuda/kernels/cuda_ops.cu` 新增常量表 `c_kvalues_fp4[16]` 与 `decode_ue4m3_f32`，为 `dot_moe_row_q8_1` 补齐 4-lane `__dp4a` `NVFP4 × Q8_1` 向量化分支（同步开启 `is_q8_1_moe_dtype` 的 `40 => cols.is_multiple_of(64)`），并在 `dequant_tile_64x32_to_smem_f16` 补齐无 bank-conflict 的 `DTYPE_NVFP4` 与 `DTYPE_Q5_K` 共享内存解包，直接加速 `wmma_moe_grouped_f32` 预填充。
  3. **任意量化格式 `HugePageBytes` 零拷贝 `DEVICEMAP` 导出与异构层大小适配**：放开 `Inkling2Model::host_importable_expert_pins` 对 `Q8_0` 的类型限制（保留 `Inkling2VkRunner` 侧字节长度保护），并将 `nvme_cache_slots_per_layer` 预算分母改为跨层最大专家体积 `max()`，新增 `parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap` 覆盖显存 `dp4a`/`WMMA` 与零拷贝 `DEVICEMAP` 混合协同校验。
- **后果**：在同台 **`i7-12700 + 15.39 GiB DDR4 + NVIDIA T1000 8GB`** 工作站上，`15.47 GiB` 的 `Inkling-2-Mini-UD-Q4_K_M.gguf` 实现 **`tiered_cuda(vram=9, devmap=15, nvme=0)` 全程 `0 MiB/tok` 零 SSD 读盘**（峰值 RSS 仅 **`9.18 GiB`**）；**`--cuda` 单步解码跃升至 `8.05 tok/s`（`124.2 ms/tok`，等效带宽 `31.79 GB/s`，较同机 `Q8_0` `--cuda` `4.89 tok/s` 提速 `+64.6%`，较 `Q8_0` 最优 `--vulkan` `5.21 tok/s` 提速 `+54.5%`）**，预填充跃升至 **`18.53–20.70 tok/s`（`+34%–59%`）**，`+DSpark` 与单步贪心哈希 `7c2aa17a338affe8` **100% 逐位一致**；**纯 CPU `AVX2` 解码达 `2.84 tok/s`（较 `Q8_0` CPU `1.79 tok/s` 提速 `+58.7%`，达同机 `Strata` CPU `Q8_0` `1.10 tok/s` 的 `2.58×`）**。

## ADR-029：领域知识注入流水线、CUDA 训练加速与大稀疏 MoE 适配器架构（2026-11-28）

- **状态**：Accepted（2026-11-28）
- **背景**：在 `ADR-015` 冻结量化基座参数高效微调边界内，面向“领域知识注入（继续预训练 CPT + 可选问答 SFT）”场景扩展主机 CUDA 工作站（如 `NVIDIA T1000 8GB + 15.4 GiB DDR4`）与数据中心级显卡（如 `RTX PRO 6000 Blackwell 98GB`）的微调能力时，需要解决四个核心工程问题：① `tm-cuda` 尚未实现 `LinearAccel` 与覆盖 15 种量化格式（含 `NVFP4 / Q5_K / Q4_K / Q6_K / Q8_0 / BF16`）的转置反向矩阵乘，且反向梯度 `dy` 量级常低至 `1e-5..1e-12`，直接转 FP16 送入 Tensor Core `wmma` 会发生严重尾数丢失或下溢；② 纯文本领域语料缺乏文档级防泄漏切分、近重复去重、跨文档状态隔离序列打包（`--pack`）、通用语料防遗忘回放（`--replay`）与三指标评测（领域 PPL、通用 PPL、闭卷问答）；③ 仅靠原始文本继续预训练易陷入表面措辞记忆，需要本地大模型改写与有据问答增强；④ 对 `Inkling-2-Mini`（26B 稀疏循环 MoE，128 专家 top-8）与 `Qwen3.6-35B-A3B`（256 专家 + GDN）等大稀疏 MoE，仅训练注意力 LoRA 的事实容量不足，而给全部路由专家挂 LoRA 会导致显存与优化器状态膨胀。
- **决策**：
  1. **CUDA 训练加速后端（`D0`：`CudaGpuAccel` + 动态 `ldexp` 2 的幂缩放 `WMMA` 转置反向内核）**：在 `tm-cuda` 实现 `LinearAccel` 语义的 `CudaGpuAccel`，预分配设备缓冲与锁页主机传输缓冲（训练微批次热路径零堆分配），并按 `cuMemGetInfo_v2` 动态水位缓存权重（超出显存预算的溢出层复用单块设备暂存缓冲以兼容 `8 GB` 显卡训练 `7B–8B` 模型）。新增精确 FP32 参考内核 `gemm_bwd_transposed_f32` 与 Tensor Core 内核 `wmma_gemm_bwd_transposed_f32`：后者先由 `row_ldexp_scale_f32` 计算每 token 梯度行最大幅值并选取精确 2 的幂缩放因子 `scale_t = ldexpf(1.0f, exp_t)` 将非零行归一化至 `[64, 128]` 区间（消除缩放本身的尾数舍入误差并彻底杜绝 `1e-37..1e+37` 下溢/上溢），再直接按 `wmma::col_major` 零转置零 bank-conflict 读取 `dequant_tile_64x32_to_smem_f16` 共享内存块完成 `dX = dY · W`（对应前向 `Y = X · Wᵀ` 的输入梯度），输出时乘回 `scale_t`。
  2. **纯文本领域语料流水线、零串扰序列打包与三维评测（`D1`）**：新增 `tinymodel data prepare`（递归扫描 UTF-8 `.txt`/`.md`、保留最近标题前缀按段落切块、5-gram MinHash 近重复去重、按文档确定性划分训练/验证集以杜绝同文档泄漏）；在 `TrainSample` 与五类训练器（`Llama` / `Qwen35` / `Gemma4` / `Lfm2` / `Mamba2`）引入文档边界偏移 `doc_offs`，使 `--pack` 保持全序列批量线性投影以吃满 Tensor Core，同时在每个文档起点严格重置 RoPE 位置、阻断跨文档注意力、清零 `GDN / ShortConv / Mamba-2` 递推与卷积状态（确保打包与单跑单样本 loss 0-ULP 一致）；训练循环补齐 `--replay` / `--replay-ratio` 通用回放、`--epochs` 每轮确定性打乱、`--val-data` / `--eval-every` / 早停与最优适配器保存；新增 `tinymodel eval` 统一评测领域 PPL、通用 PPL 与闭卷问答包含准确率。
  3. **本地教师模型知识增强与两阶段 CPT→SFT（`D2`）**：新增 `tinymodel data augment`，复用本机/主机模型（如 `Inkling-2-Mini-UD-Q4_K_M` 或 `Qwen3-8B`）为每个语料块生成多视角改写与问答对，强制执行原文有据性校验（答案关键片段须出现在原块中，否则丢弃并统计过滤率），输出阶段 1 CPT（原文+改写）与阶段 2 SFT（问答）语料。
  4. **大稀疏 MoE 组合式适配器架构（`D3` `Inkling-2` & `D4` `Qwen3.6-35B`）**：冻结全部路由器与量化专家权重，支持可组合的三种适配器形态——① 注意力标准 LoRA（`q,k,v,o,gate`）；② **并行领域专家适配器（Parallel Domain Expert）**：在每层稀疏 MoE 旁并联一个常开低秩稠密 SwiGLU/SiLU FFN 分支 `y_moe += scale · W_down_p · silu(W_gate_p · x) ⊙ (W_up_p · x)`（或双矩阵瓶颈 `B · silu(A · x)`），以标准 GGUF 适配器扩展张量名持久化并由 `tinymodel` 的 `--cuda` / CPU 推理器原生挂载（明确不合并进量化基座权重、不追求 `llama.cpp --lora` 兼容）；③ 可选热专家 LoRA（按领域语料路由频次选每层 Top-K 热专家挂载低秩 LoRA）。在 `Inkling-2` 上前向记录 48 个逻辑槽的路由专家索引供反向重算确定性复用，在 3× 循环核上跨步累加物理槽梯度，并复用 `ADR-027/028` 的显存 + 零拷贝 `DEVICEMAP` 分层执行穿过冻结专家求输入梯度。
- **后果**：打通从原始纯文本领域文档整理、本地大模型知识改写增强、稠密与 26B–35B 稀疏 MoE 的 CUDA QLoRA 训练，到防遗忘评测与单文件适配器部署的完整闭环；同时严格遵守 `tm-train` / `tm-lora` `100% safe Rust`、新内核三件套及 `micro` 档零体积膨胀边界。

## ADR-030：Turing `sm_75` 寄存器 `PRMT` `NVFP4` 融合内核与 22GB 独显 Vulkan 安全水位（2026-11-29）

- **状态**：Accepted（2026-11-29）
- **背景**：在 `NVIDIA GeForce RTX 2080 Ti (22GB GDDR6, sm_75, 616 GB/s)` + `15.4 GiB DDR4` 工作站上对 `Inkling-2-Mini`（`UD-Q4_K_M` 全显存与 `Q8_0` 混合卸载）做多后端交叉对标时发现三项瓶颈与边界问题：① `cuda_ops.cu` 中 `NVFP4`（E2M1）解包在 warp 内 32 线程持随机 4-bit 索引访问 `__constant__ c_kvalues_fp4[16]` 时发生最高 16 路常量缓存串行化，且 `moe_indexed_dual_gu_act_f32` 未内置 `NVFP4` 单遍分支导致 `BlockQ8_1` 激活重复读取，使全显存 `UD-Q4_K_M` 有效带宽仅达 `106.54 GB/s`（`17.3%`）；② Vulkan `Inkling2VkRunner` 在 `22.5 GiB` 独显上沿用固定 `460 MiB` 预留，未计入 NVIDIA Linux 驱动/显示预留（`~532 MiB`）与 36 个专家 `VkBuffer` 对齐开销，导致默认参数触发 `ERROR_OUT_OF_DEVICE_MEMORY`；③ Vulkan CoopMat 开启时误将 `F32` 敏感小矩阵（如路由器 `ffn_gate_inp`）截断送入 `gemm_coopmat_f16`。
- **决策**：
  1. **零常量缓存串行化 `PRMT` 寄存器查表与 `NVFP4` 双门控融合**：新增 `unpack_nvfp4_8_s8x4`，以单周期 `__byte_perm(0x03020100u, 0x0C080604u, sel)` 在寄存器内一次查出 4 个幅值并以零进位掩码恢复有符号 `int8x4`（显式屏蔽 `nib == 8` 即 `-0.0` 符号位），配合 4 字节对齐 `uint32_t` 读取接入 `dot_moe_row_q8_1`、`wmma` 反量化及 `moe_indexed_dual_gu_act_f32` 单遍双门控分支，严格保持 **`0-ULP` 逐位一致**。
  2. **Vulkan 比例显存安全水位与 FP32 路由器保护**：在 `Inkling2VkRunner` 将非统一内存独显预留改为 `max(460 MiB, device_local_bytes / 18)`（`8 GB` 卡保持 `460 MiB` 不变，`22.5 GB` 卡预留 `~1.25 GiB` 零配置稳跑 18 层显存 + `DSpark`），并仅对量化类型 `0..5` 绑定 `gemm_coopmat_f16`，使 `F32` 路由器/循环门控保持精确 FP32 累加。
- **后果**：同台 **RTX 2080 Ti 22GB** 实测 `UD-Q4_K_M --cuda` 内核剖析从 `27.07 → 49.22 tok/s`（`+81.8%`），端到端 `pp512 = 339.24 tok/s`、**`tg128 = 60.81 tok/s`（最高 `61.32 tok/s`，较优化前 `30.30 tok/s` 提速 `2.01×`，较 8GB T1000 `8.05 tok/s` 提速 `7.55×`）**；`25.90 GiB` 全量 `Q8_0` 零读盘混合运行（`vram=18, ram=6, nvme=0`）下 `--vulkan` `pp512` 达 **`180.28 tok/s`**，`--cuda` 解码达 **`30.53 tok/s`**、`+DSpark` 代码冲上 **`34.20 tok/s`（`+15.4%`）**，且全部 6 种 GPU 配置 128 token 代码续写贪心哈希 `fd8c31b1e7a0d780` **100% 一致**（详见 `docs/research/18-inkling2-mini-rtx2080ti-22gb-benchmark.md`）。

## ADR-031：`Qwen3.8-Flash-Next`（`111.33 GB` 4 分片 `UD-Q4_K_XL`）原生 `Q5_1` 三件套内核、`BlockQ8_1` 有限 `FP16` 钳位与 `120 GiB` cgroup 分片内存编排（2026-11-29）

- **状态**：Accepted（2026-11-29）
- **背景**：在 `NVIDIA GeForce RTX 5090 (32GB GDDR7, sm_120, PCIe Gen5 x16)` + `120 GiB` cgroup v2 容器 + AutoFS 网络共享盘环境下对 `unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL`（4 分片 `111.33 GB`，48 层 `36 GDN + 12 QSA + 4-stream HC + 28.8 GB 64-way PLE + 512 专家 Top-10 MoE`）与 `Strata` 做同机实测对标时定位四项关键问题：① Unsloth `UD-Q4_K_XL` 全 48 层 `ffn_down_exps` 采用 `Q5_1`（`ggml_type = 7`，24B），且 `moe_indexed_dual_gu_act_f32` 缺少 `Q4_K`/`Q5_K` 单遍激活复用分支；② 首位置汇聚激活在部分层 SwiGLU 中间态出现 32 元素和 `|sum_x| > 65,504`，导致 `BlockQ8_1.ds.y` 溢出为 `±inf` 并在对称块 `dm.y = 0` 上触发 `0 × inf = NaN`；③ 在 `120 GiB` cgroup 容器内若于上传 48 层专家前先缺页预热 `28.8 GB` PLE 表，后续分片文件缓存与锁页内存会由 LRU 将 PLE 页逐出至慢速网络盘；④ `Qwen4ExpCudaRunner` 未扣除 `MAX_CUDA_BATCH=512` 激活与图捕获显存（`~1.25 GiB`）且未自动利用 `expert-profile.bin` 预置热专家槽位。
- **决策**：
  1. **`DType::Q5_1` CPU + CUDA 三件套内核与 `Q4_K`/`Q5_K` 双门控融合**：在 `tm-core`、`tm-cpu`（`generic`、`aarch64::dotprod`、`x86_64::avx2` 均 `0-ULP` 逐位一致 + `kernels.rs` 基准）与 `tm-cuda`（`mmvq_q5_1_q8_1`、`dequant_tile_64x32_to_smem_f16` WMMA 反量化、`dot_moe_row_q8_1`）补齐 `Q5_1 × Q8_1`，并在 `moe_indexed_dual_gu_act_f32` 增加单遍 `Q4_K`/`Q5_K` 分支。
  2. **`BlockQ8_1` 有限 `FP16` 钳位**：在 `quantize_q8_1_f32`、`swiglu_quantize_q8_1_f32`、`swiglu_fused_quantize_q8_1_f32` 中将 `(d, sum_x)` 钳位至 `[-65504.0f, 65504.0f]`，彻底消除汇聚激活溢出引发的 `NaN`。
  3. **多分片目录直开、逐层页缓存回收与后置并行 PLE 预热**：`GgufFile::open` 原生支持分片目录并暴露只读映射 `drop_tensor_page_cache`（`MADV_DONTNEED`）；`Qwen4ExpCudaRunner` 预留 `1.25 GiB` 工作区显存、自动探测 `expert-profile.bin` 预热 VRAM 槽位、逐层释放已拷贝专家的分片页缓存，并将 16 线程并行 `per_layer_token_embd.weight` 预热后置至 48 层装载完成之后；同时为 `tinymodel bench --cuda` 增加 `--runs` 与 `--bench-manifest` 常驻多负载连测支持。
- **后果**：`tinymodel --cuda` 零 `.pack` 在 `120 GiB` cgroup 容器内零配置无 OOM 运行（稳态容器内存 `~84.7 GiB`，对比 `Strata` 默认 Arena `SIGKILL`），加载耗时 **`118–246 s`（快于 `Strata` `551–661 s` 达 `2.24×–5.60×`）**；16 步 × 248,320 词表对齐 `Strata` 达 **`Top-1 = 93.75% (15/16)`、`Top-1-in-Top-5 = 100.0%`、`mean_cos = 0.9879`**；RTX 5090 常驻 5 轮实测 `pp128/512/2048 = 22.16 / 32.92–33.94 / 34.58 tok/s`、`tg128 = 16.31–17.08 tok/s`（`Q8_0` KV `16.48 tok/s`，热轮标准差仅 `0.005 tok/s`），且 `--spec off` 与 `--spec suffix` 10 轮贪心哈希 `8f1e10f88e7a4efc` **100% 逐位一致**；同时定位出跨层全局热专家 VRAM 预算分配（`Strata` 借此达 `92.7%–94.5%` VRAM 命中与 `78–127 tok/s` 热峰值）作为下一阶段高收益优化靶点（详见 `docs/research/19-qwen38-flash-next-rtx5090-32gb-strata-comparison.md`）。
