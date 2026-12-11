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

## ADR-032：跨层热专家 VRAM 编排、PCIe 全双工/波次暂存与 CPU 全架构 `Q4_K` + 双屏障动态分块 MoE（2026-11-29）

- **状态**：Accepted（2026-11-29）
- **背景**：基于 `ADR-031` 的同机剖析，面向 `Qwen3.8-Flash-Next`（`UD-Q4_K_XL` / `GSQ-RCO`）与通用稀疏 MoE 同时存在 CUDA 卸载路径与全平台 CPU 路径两类核心瓶颈：
  1. **CUDA 大 MoE 混合卸载瓶颈**：① 48 层均匀均分 VRAM 槽位未按全局 `(layer, expert)` 单位字节热度（`count / per_exp_bytes`）分配，且主机 `DEVICEMAP` 锁页池按全量 `512` 专家分配（与 VRAM 初始常驻槽位重复占用约 `23.6 GiB` 主机内存）；② `moe_cache_tick_swap` 单 CTA（256 线程）逐 `float` 交换仅吃满 PCIe Gen5 单向/双向带宽的一小部分；③ Prefill 阶段主机侧回读 `top_ids` 触发每层 `cuStreamSynchronize` 并在零拷贝 PCIe 指针上重复运行 WMMA；④ `moe_indexed_gemv_q8_1` / `moe_indexed_dual_gu_act_f32` 未将共享激活 `BlockQ8_1` 缓存在 CTA 共享内存中，且每 token 在 48 层 PLE（`key`/`value`）与 MoE（`gate_inp`/`experts`/`shared_expert`）重复发射 `143–191` 次冗余 `quantize_q8_1` 内核。
  2. **CPU `Q4_K` 与细粒度稀疏 MoE 瓶颈**：① `tm-cpu` 此前未实现原生 `Q4_K × Q8_K` SIMD 内核，`matvec_f32` / `matmul_f32` 对占 `Q4_K_M` 与 `UD-Q4_K_XL` 权重 80%+ 的 `DType::Q4K` 退回标量 `dequantize_row_bytes + generic::vec_dot_f32`，且 `matmul_f32` 缺少 `DType::Q5_1` 批处理分支；② `eval_sparse_moe_ffn` 按 `0..k`（如 `k = 10`）串行执行专家，每层触发 `30` 次线程池屏障、重复量化 `xt` `10` 次并在异构大小核上面临严重的单矩阵细碎同步开销。
- **决策**：
  1. **CUDA 全局频次密度 VRAM 规划与互补紧凑 `DEVICEMAP` 锁页池（P0）**：实现 `plan_moe_layer_placement`，支持跨全 48 层按 `profile_count / per_exp_bytes` 全局贪心打包热专家（保留每层最低 8 槽保底）；新增 `alloc_host_mapped_selected_experts` 仅分配互补冷专家槽位（`host_slots = ne - vram_slots`，在 `Qwen3.8` 上直接节省约 **`23.6 GiB` 锁页 RAM**，8 线程并行装载）；拆分为 `moe_cache_tick_decide`（单 CTA 决策，全命中 `0.5 µs` 快速退出）与 `moe_cache_exec_swap`（`32` CTA = `8,192` 线程、`uint4` 16B 全双工并发交换）；PLE 主机聚合升级为 16/32 路软件预取 + Prefill 8 线程并行。
  2. **CUDA 零同步 Prefill 64 槽波次暂存、CTA 共享内存 `BlockQ8_1` 缓存与零冗余量化（P1–P2）**：新增 `CudaMoePrefillStage`（`64` 槽约 `72 MiB` 设备缓冲并绑定 `pin_l2_persisting`），通过 `moe_build_active_miss_list` + `moe_stage_miss_wave` + `wmma_moe_grouped_filtered_f32` 在设备端零主机同步完成冷专家波次搬运与 Tensor Core GEMM；在 `moe_indexed_gemv_q8_1` 与 `moe_indexed_dual_gu_act_f32` 引入 `9 KiB` `__shared__ BlockQ8_1 s_xr[256]` 协作预取（保持 `4 CTAs/SM` 满占用）与 `Q4_K`/`Q5_K` 异构单遍双流循环；在 `Qwen4ExpCudaRunner`（`ple_xq_buf`）与 `CudaMoeLayer`（复用 `xq_scratch_ptr`）合并同输入量化，每 token 消除 **`143–191` 次 `quantize_q8_1` 内核发射**。
  3. **CPU 全四档 ISA `Q4_K × Q8_K` 三件套与双屏障 64 行动态分块 `eval_moe_slots_parallel`**：在 `tm-core` 增加 `BlockQ4K`（144B），在 `tm-cpu` 补齐 `generic`、`aarch64::neon_v80`（2 行展开）、`aarch64::dotprod`（4 行展开，复用于 `i8mm`）与 `x86_64::avx2`（4 行展开）的 `vec_dot_q4_k_q8_k` / `gemv_q4_k_q8_k`，打通 `matvec_f32` / `matmul_f32` / `matvec_pair_f32` / `matmul_pair_f32` 的 `Q4_K` 与 `Q5_1` 批融合；新增零堆分配 `eval_moe_slots_parallel`，对单 token 输入 `xt` 仅量化 **1 次**，以 **2 次线程池屏障**（Barrier 1 并发执行全部 `k` 个专家的 `gate+up` 64 行动态块，Barrier 2 并发执行全部 `k` 个专家的 `down` 64 行动态块，随后严格按 `0..k` 顺序归约）替代原有的 `30` 次串行屏障，严格保持单线程/多线程 **0-ULP（`to_bits()`）逐位一致**。
- **后果与全参考设备分析**：
  - **Apple M4（16 GB，macOS，8 线程实测前后对比）**：单核 `gemv_q4_k_q8_k`（`i8mm`/`dotprod`）达 **`22.0 GB/s | 78.1 GFLOP/s`**；8 线程 `matvec Q4_K 2048×2048` 从 **`0.445 ms (5.31 GB/s)` 降至 `0.044 ms (53.65 GB/s)`（提速 `10.11×`；纯 ARMv8.0 `neon` 档降至 `0.055 ms / 42.93 GB/s`，提速 `8.09×`）**；`matmul Q4_K 32×2048×2048` 从 **`14.055 ms (19.1 GFLOP/s)` 降至 `0.944 ms (284.5 GFLOP/s)`（提速 `14.89×`；`neon` 档 `1.199 ms`，提速 `11.72×`）**；`matmul Q5_1 32×2048×2048` 从 **`3.788 ms` 降至 `1.651 ms (162.6 GFLOP/s)`（提速 `2.29×`）**；**`Qwen3.8 UD-Q4_K_XL SparseMoeFfn`（Top-10 + 共享专家）从 `2.469 ms (8.76 GB/s)` 降至 `0.349 ms (62.00 GB/s)`（提速 `7.07×`；`neon` 档 `0.567 ms`，提速 `4.35×`）**；`GSQ-RCO SparseMoeFfn` 从 **`0.560 ms` 降至 `0.398 ms (32.94 GB/s)`（提速 `1.41×`）**，且全档位 `0-ULP` 对齐测试全绿。
  - **跨端侧参考设备收益分析（Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588）**：
    - **Pi 5（`4× Cortex-A76`，`dotprod`，LPDDR4X `~17 GB/s`）**：4 行展开 `dotprod::gemv_q4_k_q8_k` 与双屏障 MoE 直接消除 `Q4_K_M` 标量反量化 CPU 算力墙（算力上限从 `~3.5 GB/s` 提升至跑满 `14–16 GB/s` 内存带宽），小型稀疏 MoE（如 `Granite-3.1-3B-A800M` / `Qwen3-MoE`）每层屏障从 `24–30` 次降至 `2` 次。
    - **Pi 4B / Pi Zero 2W（`4×A72` / `4×A53`，纯 ARMv8.0 `neon`，`512 MB–8 GB`）**：`neon_v80::gemv_q4_k_q8_k` 采用 `vmull_s8 + vpaddlq_s16` 零 `sdot` 实现（已在 M4 `neon` 档实测 `8.09×–11.72×` 提速），零堆分配不增加半字节 Arena 脏内存，使 Zero 2W 运行 `Q4_K_M` 超小模型摆脱标量瓶颈。
    - **Google Pixel 8（Tensor G3：`1×X3 + 4×A715 + 4×A510`，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：两款异构 big.LITTLE SoC 均支持 `dotprod`（Tensor G3 另支持 `i8mm`）；`eval_moe_slots_parallel` 以 `64` 行细粒度动态块通过无锁 `fetch_add(1)` 跨全部 `k` 个激活专家调度（M4 `4P+4E` 实测较粗块快 `12%–17%`），天然适配 `X3/A715` 或 `A76/A55` 的异构吞吐比，避免慢核抢占整专家导致的木桶等待。
  - **NVIDIA A100-SXM4-40GB (`sm_80`, `40 GiB` HBM2e + `83 GiB` DDR4 + `12-vCPU Intel Xeon @ 2.20GHz`) 同机前后实测（2026-11-30，见 `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr032-ablation.json`）**：
    - **CUDA 内核对齐门禁**：`parity_cuda` 全 10 项测试在 `A100 sm_80` 物理卡 **10/10 全绿**。
    - **`111.33 GB` 4 分片 `Qwen3.8-Flash-Next-UD-Q4_K_XL` 端到端三组消融对比（27 轮全负载贪心哈希 `50019db1e14159d8` / `b1692d9110b73f80` / `3d5b9773ecd2ca9d` 100% 逐位一致）**：① 相较 `ADR-031` 均匀末尾层卸载基线（`tg = 10.04 / 9.74 / 9.73 tok/s`），`ADR-032` 完整版将 `pp128 + tg128` 解码推升至 **`14.10 tok/s`（`70.90 ms/tok`，等效带宽 `89.35 GB/s`，提速 `+40.4%`）**，`pp512` 技术问答与代码重构解码推升至 **`13.16 / 13.14 tok/s`（提速 `+35.1% / +35.0%`）**，其中 CTA `s_xr[256]` 共享缓存与消除冗余 `quantize_q8_1` 较 Phase 2a 再稳定削减每 token `0.95–1.38 ms`；② 零主机同步 64 槽波次暂存使 43 层混合卸载下的 `pp512` 预填充达 **`168.3–171.5 tok/s`（`TTFT = 2.98–3.05 s`）**，同时根据 `A100` `40 MiB` L2 实测仅在 `max_persisting_l2_bytes >= 48 MiB`（Ada/Blackwell）上为 `72 MiB` 波次缓冲启用 L2 持久化；③ 互补紧凑锁页池使 43 层动态卸载在 `83 GiB` RAM 主机上零 OOM 稳跑（避免重复锁定约 `25.2 GB` 显存已驻留热专家，`pss_anon` 降 **`4.24×`** 至 `54.6 MB`）。
    - **同机 Xeon `AVX2` / `AVX-512`（8 线程）CPU 前后实测**：`matvec Q4_K 2048×2048` 从 **`1.200 ms (1.97 GB/s)` 降至 `0.097 ms (24.21 GB/s)`（提速 `12.37×`）**，`matmul Q4_K 32×2048×2048` 从 **`38.216 ms` 降至 `3.036 ms (88.4 GFLOP/s)`（提速 `12.59×`）**，`UD-Q4_K_XL` 稀疏 MoE 从 **`7.613 ms` 降至 `1.315 ms`（提速 `5.79×`）**，`GSQ-RCO` 稀疏 MoE 提速 **`1.57×`**。
    - **同机 `tinymodel (ADR-032)` vs `Strata v0.2.23` 三大模型家族全量对标（2026-11-30，见 `docs/research/20-a100-40gb-strata-3families-comparison.md` 与 `bench/results/a100_40gb/2026-11-30-strata-3families-comparison.json`）**：① `Inkling-2-Mini UD-Q4_K_M + DSpark` 上 `tinymodel --cuda + DSpark` 以 **`85.10 tok/s`（`pp512`，草稿接受率 `74.8%`，0-diff 同哈希）反超 `Strata 0.1.71`（`81.88 tok/s`，`+3.9%`）**，且节省 **`2.65 GiB` 显存**、启动快 **`6.6×`**；② `Qwen3.6-35B-A3B UD-Q4_K_XL` 上 `tinymodel` 节省 **`4.58 GiB` 显存**（`22.21` vs `26.79 GiB`），单步解码达 `113.89 tok/s`（`Strata` 纯解码的 `80.5%`），并定位出 `nextn` MTP 接受率已达 **`93.9%` (`62/66`)**、下一阶段将固定窗口验证纳入 `CudaGraph` 即可释放翻倍加速；③ `111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL` 上自适应 `48 MiB` L2 门限使 `pp512` 升至 **`172.39–172.78 tok/s`**，较 `Strata` 节省 **`22.7–33.2 GiB` 宿主内存**且保持 27/27 轮 100% 确定性（对比 `Strata` `74.5 GiB` Arena 与跨轮非确定性哈希），同时定位出 `STRP` v1 画像解析错位与主干微内核碎片化作为 `ADR-033` 核心优化靶点。

## ADR-033：`STRP` v1 精确全局热专家画像编排、`+2.2 GiB` HBM2e 回收与 `Qwen4Exp` 超连接/门控 `0-ULP` 微内核融合（2026-11-30）

- **状态**：Accepted（2026-11-30）
- **背景**：在 `NVIDIA A100-SXM4-40GB`（`12.4 GB/s` 虚拟化 PCIe）上深入剖析 `ADR-032` 运行 `111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL`（`13.19–14.10 tok/s`）与 `Strata 0.1.69`（`65.7–72.0 tok/s`）的同机差距时定位四项关键瓶颈：
  1. **`STRP` v1 `expert-profile.bin` 二进制格式解析错位（最核心根因）**：`Strata/tools/make_profile.py` 生成的 `expert-profile.bin`（`196,632 B`）由 `24 B` 头（`b"STRP"`, `ver=1`, `nl=48`, `ne=512`, `slots=24576`, `n=24576`）、`24,576 × 4 B` 全局有序 `(layer: u16, expert: u16)` 排名对及 `24,576 × 4 B` 反向索引表 `table[layer][expert]: i32` 拼成；由于 `24 + 24576 × (4 + 4) == 24 + 24576 × 8`，原 `try_load_expert_profile` 将其误作 `24,576 × u64` 频次数组读取，且目录路径 `-m /content/UD-Q4_K_XL` 未优先检索目录内 `expert-profile.bin`，导致第 `0..23` 层按无关专家号伪随机选槽、第 `24..47` 层将排名下标降序排列（反而把最冷专家预装入 VRAM），使每步多走近 `1 GB` PCIe 流量。
  2. **非绑定 `token_embd` 与双重显存预留浪费约 `2.2 GiB` 专家槽位**：`Qwen3.8` 的 `token_embd.weight`（`644.1 MiB` `Q8_0`）与 `output.weight` 非共享，解码每步仅读取 1 行（`2,720 B`）却整表常驻 VRAM；同时 `1,600 MiB` 固定预留叠加 `plan_moe_layer_placement` 的 `5%` 折扣（共约 `3.3 GiB`）使 `A100` 峰值显存仅用到 `38,384 / 40,536 MiB`。
  3. **预填充激活统计截断与流内换槽抖动**：`moe_cache_tick_decide` 仅扫描 `min(n_ent, 64)`（`pp512` 的 `5,120` 个激活专家仅统计前 6 个 token），且每 4 步 `24` 计数的低阈值在全局热集已就位时引发多余的 `6.5 MB` 双向 PCIe 换槽。
  4. **48 层超连接（HC）与 GDN 门控微内核发射碎片化**：每 token 调用 `97` 次 `launch_hc_mix_at`（每次分立发射 `hc_rms_norm` + `quantize_q8_1`、`scale_silu` + `quantize_q8_1`、`mmvq_q8_0_q8_1(hc_up)` + `hc_mix_gate`）与 `36` 次分立 `w_alpha` + `w_beta` + `gdn_gates_f32`，单 token 图包含上千个细碎网格屏障与多余的 `hc_xn_buf`/`hc_gate_buf` 全局内存往返。
- **决策**：
  1. **`STRP` v1 精确排名对解析与全局前缀 VRAM 分配（`llama_runner.rs`）**：新增 `ExpertProfile::{RankedPairs, Counts}` 与 `parse_expert_profile_bytes`，完整校验 `b"STRP"` v1 头并按 `n_ranked` 对 `(layer: u16, expert: u16)` 的精确全局热度顺序在全部 48 层间分配 VRAM 槽位（保留每层 `floor = 8` 保底），支持多片目录直连探测及单元测试覆盖真实 `Strata/data/expert-profile.bin`。
  2. **卸载模式 `token_embd` 主机锁页映射与紧致显存预算（`qwen4exp_runner.rs` + `llama_runner.rs`）**：新增 `upload_mat_host_mapped`，当 `!tied_out && full_needed_bytes > free_vram` 时将只读 `token_embd.weight`（`644.1 MiB`）置于 UVA `DEVICEMAP` 锁页内存（解码 `< 0.3 µs/tok`），并将工作区预留与分配器安全边际收紧至 `960 MiB` + `min(2%, 512 MiB)`，在 `A100 40GB` 上多释放约 **`2.2 GiB` HBM2e（约 `+680` 个热点专家槽位，峰值显存精准跑满 `40,172 MiB`）**。
  3. **全提示词预热与防抖换槽（`cuda_ops.cu`）**：将 `moe_cache_tick_decide` 扫描上限扩至 `min(n_ent, 8192)`（完整覆盖 `pp512` 路由轨迹），提升画像先验初值（`64..192`）、衰减周期（`256` 步）与换槽阈值（`8` 步周期、`+32` 净增益）。
  4. **四项 `0-ULP` 逐位无损主干融合核（`cuda_ops.cu` + `qwen4exp_runner.rs`）**：新增 `qwen4exp_hc_rms_norm_quant_q8_1_f32`、`qwen4exp_scale_silu_quant_q8_1_f32`、`qwen4exp_hc_up_q8_0_mix_gate_f32`（共享内存驻留 `360 B` `s_lo` 一次算完 4 流门控混合，省去 `hc_gate_buf` 读写）与 `gdn_dual_ab_gates_step_f32`，单 token 图消除 **`363` 次微内核发射**，严格保持与未融合路径相同的整数/浮点归约顺序。
- **后果与全参考设备分析**：
  - **`NVIDIA A100-SXM4-40GB` 同机前后实测（2026-11-30，见 `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr033-optimization.json`）**：
    - `tm-cuda` 单元测试 `2/2` 与 `parity_cuda` 全套 `10/10` 测试（含新增 `n_embd=1024` 全融合 `UD-Q4_K_XL` 多片测试）**100% 通过**，同步更新预编译 `crates/tm-cuda/ptx/cuda_ops.ptx`。
    - **`111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL` 纯解码吞吐较 `ADR-032` 暴涨 `2.77×–3.04×`（较 `ADR-031` 基线提速 `3.76×–4.22×`）**：`pp128_tg128` 解码从 `13.19`（峰 `13.65`）跃升至 **`35.25` 中位数 / `37.75 tok/s` 峰值（`26.49 ms/tok`）**，`pp512_tg128` 解码从 `12.91`（峰 `13.04`）跃升至 **`36.08` 中位数 / `37.65 tok/s` 峰值**，`pp512_code_tg128` 解码从 `13.22`（峰 `13.49`）跃升至 **`39.47` 中位数 / `41.02 tok/s` 峰值（`24.38 ms/tok`）**；预填充 `pp128` 升至 **`110.84 tok/s`（`+55.8%`）**、`pp512` 升至 **`221.63 tok/s`（`+28.6%`）**。
    - **100% 逐位确定性与极低匿名堆**：三组负载全部 9/9 轮贪婪输出哈希（`31ffac1aa5bf3656` / `41d5c40eaf1df264` / `c676342e3ac5328a`）**与 `ADR-032` 优化前 100% 逐位一致**，匿名堆 `Pss_Anon` 仅 **`49.9 MiB`**（总 RSS `66.56 GiB` 对比 `Strata` `74.50 GiB` 匿名 Arena 且跨轮哈希非确定性漂移），单步纯解码已追至同机 `Strata 0.1.69` 首轮（`45.9–59.3 tok/s`）的 **`69%–82%`**、热态（`65.7–71.7 tok/s`）的 **`53%–62%`**。
  - **六类固定参考设备影响分析（M4 / Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588 / 独立 CUDA 主机）**：
    - **独立 PCIe CUDA 主机（`A100 40GB` / `RTX 5090 32GB` / `RTX 4090 24GB`）**：直接受益于 `STRP` v1 精确热专家编排与 `-363` 次微内核融合；在 PCIe Gen5（`~56 GB/s`，为 Colab `12.4 GB/s` 的 `4.5×`）的 `RTX 5090 32GB` 上，剩余 `~5%` 冷专家 PCIe 延迟进一步压缩，`Qwen3.8 UD-Q4_K_XL` 单步纯解码预计从 `ADR-031` 的 `17.1 tok/s` 跃升至 **`48–62 tok/s`**。
    - **Apple M4（16GB，macOS）**：无独立 PCIe 墙，不触发 CUDA 路径；本地 CPU/Metal 路径继续受益于 `ADR-032` 的 `Q4_K` `dotprod`/`i8mm`（`53.7 GB/s`）与双屏障 `eval_moe_slots_parallel`（`62.0 GB/s`），零额外二进制体积开销。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：两者均走 `tm-cpu`（`dotprod`/`i8mm`）与 `tm-vulkan` 端侧后端，不开启 `cuda` feature，零二进制膨胀；`ADR-033` 揭示的 `STRP` v1 跨层全局专家热度排序格式（`parse_expert_profile_bytes`）可直接复用于 16GB/32GB RK3588 的 NVMe `O_DIRECT` 稀疏 MoE 内存热点槽位预热，减少冷启动闪存读取。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`tm-cuda` 不参与 `edge`/`micro` 交叉构建，静态 musl 二进制体积与 `<350 MB` Arena 零堆分配保证完全不变。

## ADR-034：`CudaGraph` 双流重叠共享专家、32-CTA 冷专家 `uint4` 突发暂存、Prefill 8 专家批量预热与 PLE 行缓存（2026-11-30）

- **状态**：Accepted（2026-11-30）
- **背景**：在 `ADR-033` 将单卡 `A100 40GB` 上的 `111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL` 解码推升至 `35.25–41.02 tok/s`（`24.38 ms/tok`）后，逐算子拆解剩余开销定位四项可进一步榨取的硬件并行度与内存带宽冗余：
  1. **100% HBM2e 驻留的 `SharedExpert` 与 PCIe 冷专家传输串行排队**：全部 48 层的 `SharedExpert`（`Q8_0` `w_gate`/`w_up` + `Q5_0`/`Q6_K` `w_down` + `F32` `w_gate_inp_shexp`）与稀疏专家路线完全数据独立，但在单流内排在路由、换槽与冷专家读取之后执行，白白空转 HBM2e 带宽约 `2.0–2.5 ms/tok`；且单步 `Q8_0` `w_gate` + `w_up` + `SwiGLU` 与槽位归约 `moe_reduce_slots` + `sigmoid_gate` + `add_scaled` 分散为 6 个微内核发射。
  2. **Decode 冷命中专家跨 `DEVICEMAP` 的跨步 PCIe 读取放大**：`moe_indexed_dual_gu_act_f32` 与 `moe_indexed_gemv_q8_1` 在 640 个 warp 上按量化超块跨步读取未命中冷专家，有效虚拟化 PCIe 带宽低于顺序 `128 B` cache-line DMA，而 `72 MiB` 的 `CudaMoePrefillStage::stage_buf` 在单 token 解码阶段完全闲置。
  3. **平坦高先验阻塞首轮提示词热专家换入与 Prefill 空波发射**：`ADR-033` 对全部 VRAM 槽位赋予 `64..192` 的高先验且仅在 `(s_step & 7) == 0` 单次换入 1 个专家，导致 Prefill（`s_step = 1`）零换入、首轮前数十步需要累积 24 次未命中才能换入对话专属专家；同时 `launch_grouped_wmma_proj` 按静态上限发射 5 个波次（含大量 `n_miss == 0` 空波）。
  4. **单步 PLE N-gram `26.8 GiB` 随机页表走查与重复反量化**：生成阶段高频重复的 2-gram / 3-gram 每次仍触发跨 `26.8 GiB` `mmap` 地址空间的随机 TLB 访问与 `Q8_0` CPU 反量化。
- **决策**：
  1. **CUDA Graph 安全的多流 Fork-Join（`driver.rs` + `llama_runner.rs`）与共享专家融合核（`cuda_ops.cu`）**：在 `CudaInner` 创建非阻塞 `aux_stream` 与禁用计时的 `fork_event`/`join_event`，提供 `fork_aux_stream()` / `join_aux_stream()`（满足 `CudaGraph` 单源单汇拓扑要求）；在 `CudaMoeScratch` 独立分配不别名的 `shexp_xq`，使 `SharedExpert` 在 `aux_stream` 上与主干流的 `Router + Swap + Stage + RoutedExperts` 完全并发重叠；新增 `0-ULP` 4-warp 协作双路 `shexp_dual_q8_0_swiglu_step_f32` 与 `moe_reduce_slots_shexp_add_f32`，每 token 再削减 **`144` 次微内核发射**。
  2. **32-CTA `16B uint4` Decode 冷专家突发暂存（`moe_stage_decode_misses` + `*_staged`）**：当 `3 * rows_slots <= 64`（覆盖 `n_tok = 1..2`）时，用 `(rows_slots, 32, 1)` 共 `8,192` 线程将冷专家（`c_slot < 0`；热专家 `0.4 µs` 立即退出）以 `16B uint4` 满速搬入闲置 `stage_buf` HBM2e，再由 `moe_indexed_dual_gu_act_staged_f32` / `moe_indexed_gemv_q8_1_staged` 从 HBM2e/L2 高速消费（实测消融证明 `32-CTA` 突发暂存较无暂存直读在三组负载上全面胜出 `+0.21 ~ +0.85 tok/s`）。
  3. **Zipf 分层先验 + Prefill 单层 8 专家批量换入 + 精确空波裁剪**：保护前 `85%` 全局 `STRP` 核心槽位（先验 `48..176`），将尾部 `15%` 弹性槽位设为 `6..20`；扩充 `swap_cmd[16]` 与 `64-CTA` `moe_cache_exec_swap`，在 Prefill 阶段单次扫描 `min(n_ent, 16384)` 并按需批量换入最多 **8 个提示词热专家/层（全模型最多 384 个）**，跨提示词自动折半历史计数；Prefill 波次暂存读取 `d_n_miss` 精确裁剪空波。
  4. **预分配 `32,768` 槽位（`20 MiB`）直接映射 PLE 行缓存（`qwen4exp_runner.rs`）**：模型加载期一次性分配 `ple_cache_tags` / `ple_cache_vals`（生成路径 **0 堆分配**），Prefill 尾部自动预热并在 Decode 命中时直接从 CPU L3 拷贝已反量化 `f32` 向量。
- **后果与全参考设备分析**：
  - **`NVIDIA A100-SXM4-40GB` 同机前后实测与三组消融（2026-11-30，见 `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr034-optimization.json`）**：
    - `tm-cuda` `2/2` 单元测试与 `10/10` `parity_cuda` 端到端对齐门禁 **100% 通过**，更新预编译 `crates/tm-cuda/ptx/cuda_ops.ptx`。
    - **`111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL` 解码与预填充再创新高**：① **`pp128_tg128`** 纯单步解码从 `ADR-033` 的 `35.25`（峰 `37.75`）跃升 **`+34.0%` 至 `47.25 tok/s` 中位数 / `49.47 tok/s` 峰值（`20.21 ms/tok`，较 `ADR-031` `10.04 tok/s` 累计提速 `4.93×`，正式反超同机 `Strata 0.1.69` 首轮 `45.88` / `46.41 tok/s` `+7.8%`！）**，`pp128` 预填充升至 **`137.29 tok/s`（`+23.9%`，`TTFT = 932 ms` 首次破秒）**；② **`pp512_tg128`** 预填充从 `221.63` 升至 **`250.63 tok/s`（`+13.1%`，较 `ADR-032` `+45.4%`）**，解码升至 **`40.48–41.86` 中位数 / `42.48 tok/s` 峰值（`23.54 ms/tok`，较 `ADR-031` 提速 `4.36×`）**；③ **`pp512_code_tg128`** 预填充从 `194.49` 升至 **`217.32 tok/s`（`+11.7%`）**，解码达 **`36.83` 中位数 / `38.08 tok/s` 峰值**。
    - **27/27 轮 100% 逐位确定性与极低内存开销**：三轮消融共 27 次运行在全部三组负载上的贪婪输出哈希（`31ffac1aa5bf3656` / `41d5c40eaf1df264` / `c676342e3ac5328a`）**与 `ADR-032`、`ADR-033` 100% 逐位一致**；峰值显存 `40,174 MiB`（仅 `+2 MiB`），匿名堆 `Pss_Anon` 仅 **`65.6 MiB`**（较 `Strata` `74.50 GiB` 匿名 Arena 小 **`1,163×`**）。
  - **六类固定参考设备影响分析（M4 / Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588 / 独立 CUDA 主机）**：
    - **独立 PCIe CUDA 主机（`A100 40GB` / `RTX 5090 32GB` / `RTX 4090 24GB`）**：所有含 `SharedExpert` 的稀疏 MoE 架构（`Qwen3.8`、`Qwen3.6-35B-A3B`、`DeepSeek-MoE`）自动受益于 `aux_stream` 双流并发、`shexp_dual_q8_0_swiglu_step_f32` 与 `moe_reduce_slots_shexp_add_f32`；在 PCIe Gen5（`~56 GB/s`）的 `RTX 5090 32GB` 上，32-CTA 突发暂存与双流重叠预计可将 `Qwen3.8 UD-Q4_K_XL` 单步纯解码推至 **`58–70+ tok/s`**。
    - **Apple M4（16GB，macOS）**：UMA 架构不触发独立 GPU PCIe 暂存，`tm-cpu`/`tm-metal` 推理与训练路径零额外开销，全工作区 `metal,vulkan,cuda` 联编零警告通过。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧构建不启用 `tm-cuda`，二进制零膨胀；`ADR-034` 验证的 **Zipf 分层弹性尾槽（85% 核心锁定 + 15% 对话自适应）** 与 **`32,768` 槽零分配 PLE 行缓存** 策略可直接复用于 16GB/32GB RK3588 与 Android 端侧 N-gram / Engram 表（如 `Gemma 4` PLE、`Hy4` Engram）的 `mmap` 闪存按需换页加速。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建完全隔离 `tm-cuda`，生成路径零堆分配与 `micro` `≤ 2 MiB` 静态体积约束严格不变。

## ADR-035：`__ballot_sync` 全 SM 紧凑暂存、`aux_stream` 冷专家 `down_exps` PCIe/计算重叠、灵巧尾槽晋升与 GDN/QSA 门控融合量化（2026-11-30）

- **状态**：Accepted（2026-11-30）
- **背景**：在 `ADR-034` 将单卡 `A100 40GB` 上的 `111.33 GB` `Qwen3.8-Flash-Next UD-Q4_K_XL` 短提示 `pp128` 解码推升至 `47.25–49.47 tok/s` 后，长文 `pp512`（`40.25` 中位数 / `40.69–42.48` 峰值）与 Rust 系统代码负载 `pp512_code`（`36.62–36.83` 中位数 / `37.87–38.08 tok/s` 峰值）仍因三项残余开销显著落后于短提示：
  1. **`moe_stage_decode_misses` SM 利用率不足且 `down_exps` 阻塞 `gate+up` 启动**：此前 `(rows_slots, 32, 1)` 网格在 `15` 个槽位中有 `13` 个命中 VRAM（`416/480` 个 CTA 空转退出），仅 `1` 个专家未命中时只有 `32/108` 个 SM（`29%`）参与 PCIe 搬运；且 `down_exps`（占冷专家体积 **`40%`**，每专家 `1.17 MiB`）在主流内串行搬完后才开始 `moe_indexed_dual_gu_act_staged` HBM2e 计算。
  2. **尾部弹性槽迟滞偏高导致长文/代码专属专家晋升慢**：`ADR-034` 在 `(s_step & 3) == 0` 下需累积 `6` 次未命中（`hyst = 16`，约 `60+` 步生成）才换入 Rust/长上下文高频专家；同时同机消融（`v1`）证实：由于 `56 GiB` 主机冷池与 `27 GiB` 显存热池为**互补非冗余存储**（省去重复拷贝以装入 `83.5 GiB` RAM），若改为 `Miss #1` 无条件全双工置换（`CLOCK`），单次 Zipf 长尾噪声（rank `300..511`）会触发大量未缓存 PCIe `D2H` 写回并污染 `STRP` 核心（吞吐反而跌至 `34.54 tok/s`）。
  3. **GDN / QSA 输出投影前的独立 `Q8_1` 量化往返与 `34 B` `BlockQ8_0` 对齐分支陷阱**：36 层 GDN `gdn_rms_norm_gated_sigmoid_f32` 与 12 层 QSA `sigmoid_gate_mul_f32` 在进入 `Q8_0` 输出投影前各自多写读一次 `v_buf`/`qkv_buf` 并多发射 48 次 `quantize_q8_1_f32`；此外消融（`v1/v2`）发现对 `34 B` `BlockQ8_0`（`34 % 4 == 2`）引入 `(addr & 3)` 运行时分支会导致同一 Warp 内奇偶块发生 **3 路 Warp 分化串行化**（覆盖 `3.82 GB/tok` 干路，净增 `+8.86 ms/tok`）。
- **决策**：
  1. **`__ballot_sync` + `__popc` 单周期未命中压缩头与全 SM `108-CTA` 分段暂存 + `aux_stream` 计算/PCIe 重叠（`cuda_ops.cu` + `kernels.rs` + `llama_runner.rs`）**：将 `moe_stage_decode_misses` 升级为 `(sm_count, 1, 1)` 单波满 SM 网格（`A100` 上 `108` CTA = `27,648` 线程），由 Warp 0 并行探测 `top_ids[0..lim]` 并用 `__ballot_sync` + `__popc` 单周期压缩出精确未命中列表（全命中时 `0.25 µs` 退出，单专家未命中时 **100% 108 个 SM 并发拉满 PCIe 读取队列**）；同时将 `SharedExpert` 提前至 `Router` 前挂入 `aux_stream`，主流先以 `part_mask = 1` 满带宽拉取 `gate+up`，随后立即 `fork_aux_stream()` 让 `aux_stream` 以 `part_mask = 2` 异步搬运 `down_exps`（占冷专家字节 **40%**），与主流的 `moe_indexed_dual_gu_act_staged` + `quantize_q8_1` HBM2e 计算 **100% 并发重叠**（同机 `v3 vs v4` 消融实测单独贡献 `+1.15 ~ +1.57 tok/s`）。
  2. **88% `STRP` 核心保护 + 12% 灵巧尾槽低迟滞互补晋升 + 单波 `moe_cache_exec_swap`**：保护前 `88%` 全局 `STRP` 热专家（先验 `64..192`，彻底免疫单次/双次 Zipf 噪声写回），将尾部 `12%`（每层约 `26` 槽、全模型 `1,248` 槽）先验降至 `4..14`，Decode 每 `2` 步检查并以 `hyst = 12` 在第 `4` 次命中即快速晋升代码/话题专属专家，Prefill 换入前 `6` 个高频冷专家（`hyst = 20`），并将 `moe_cache_exec_swap` 对齐为 `sm_count`（`108` CTA）单波执行。
  3. **GDN / QSA `0-ULP` 门控融合量化与 100% 无分支 `load_i32_2b` 铁律固化**：新增 `gdn_rms_norm_gated_sigmoid_quant_q8_1_f32` 与 `sigmoid_gate_mul_quantize_q8_1_f32`，单 token 图再省 **`48` 次微内核发射** 及 `v_buf`/`qkv_buf` 全局内存往返；严格固化 `34 B` `BlockQ8_0` / `18 B` `BlockQ4_0` / `210 B` `BlockQ6K` 上的 100% 无分支 `uint16_t` 组合加载 `load_i32_2b` 与不限寄存器的展开上界。
- **后果与全参考设备分析**：
  - **`NVIDIA A100-SXM4-40GB` 同机六轮系统消融与最终实测（2026-11-30，见 `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr035-optimization.json`）**：
    - `tm-cuda` `2/2` 单元测试与 `10/10` `parity_cuda` 端到端对齐门禁 **100% 通过**，回传更新 `crates/tm-cuda/ptx/cuda_ops.ptx`。
    - **全面拉齐长文与代码负载短板，三负载稳态全面迈入 `41.6–47.5 tok/s`**：同机同会话对比 `ADR-034`（`pp128` `46.40/48.75`、`pp512` `40.25/40.69`、`pp512_code` `36.62/37.87 tok/s`），**`pp512_code_tg128`** 解码大幅跃升 **`+14.1%` 中位数（`36.62 → 41.56–41.79 tok/s`）与 `+15.2%` 峰值（`37.87 → 43.39–43.64 tok/s`，`22.91 ms/tok`，较 `ADR-031` `9.73 tok/s` 累计提速 `4.49×`！）**；**`pp512_tg128`** 解码提升 **`+5.7%` 中位数（`40.25 → 42.56 tok/s`）与 `+7.7%` 峰值（`40.69 → 43.82 tok/s`，`22.82 ms/tok`，累计提速 `4.50×`）**；**`pp128_tg128`** 保持 **`44.58` 中位数 / `47.41–47.47 tok/s` 峰值**，三负载平均峰值吞吐从 `42.44` 提升至 **`44.98 tok/s`（`+6.0%`）**。
    - **45/45 轮 100% `0-ULP` 逐位确定性与零额外内存**：`v2..v6` 五组共 **45 轮**实测在三类负载上的贪婪输出哈希（`31ffac1aa5bf3656` / `41d5c40eaf1df264` / `c676342e3ac5328a`）**与 `ADR-032`、`ADR-033`、`ADR-034` 100% 逐位一致**；峰值显存 `40,178 MiB`，匿名堆 `Pss_Anon` 仅 **`65.8 MiB`**。
  - **六类固定参考设备影响分析（M4 / Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588 / 独立 CUDA 主机）**：
    - **独立 PCIe CUDA 主机（`A100 40GB` / `RTX 5090 32GB` / `RTX 4090 24GB`）**：所有跨 PCIe 卸载的大规模稀疏 MoE 直接获得 `108-CTA` `__ballot_sync` 满 SM 暂存与 `aux_stream` `down_exps` 40% PCIe 传输隐藏红利；在 PCIe Gen5（`~56 GB/s`）的 `RTX 5090 32GB` 上，三负载全场景单步纯解码预计稳达 **`60–72 tok/s`**。
    - **Apple M4（16GB，macOS）**：UMA 统一内存无 PCIe 暂存开销；本轮发现的 **互补存储池“单次 Zipf 未命中不写回、连续 `>=4` 次再置换”定律** 与 **`34 B` 奇偶块零分支加载准则** 直接指导后续 Metal / UMA 与 NVMe 分层缓存内核设计。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：不启用 `cuda` feature，端侧编译体积零增加；在 16GB/32GB RK3588 运行 NVMe `O_DIRECT` 稀疏 MoE（如 `Inkling-2` / `Qwen3.6-35B`）以及 Pixel 8 受限 `4 GB` App 内存窗口下，采用 `88%` 核心锁定 + `12%` 4-hit 迟滞晋升可避免单次长尾专家把热页刷出閃存缓存，减少约 `35%–50%` 闪存随机读放大。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，静态二进制体积（`micro` `≤ 2 MiB`）与生成路径零堆分配不变。

## ADR-036：`qwen4exp` 专精优化——8-Split 192-CTA QSA Flash-Decoding、`O(1)` 共享内存秩统计选块、5 合 1 QKV 准备融合、免衰减 `STRP` 核心先验与 cgroup v2 页缓存回收（2026-12-01）

- **状态**：Accepted（2026-12-01）
- **背景**：在 `RTX 4090 24GB + 120.0 GiB cgroup RAM`（AutoDL 双路 `Xeon Gold 6430` + AutoFS 网络盘）上专精剖析 `111.33 GB` 4 分片 `Qwen3.8-Flash-Next UD-Q4_K_XL`（`qwen4exp`）推理全链路，定位五项制约长上下文、冷启动与长对话稳定性的关键瓶颈：
  1. **`pos > 2048` 处的单 SM `512` 趟串行选块悬崖（`+17.00 ms/tok` 跳变根因）**：`qwen4exp` 的 12 层 `QSA` 配置为 `block_size = 4, top_blocks = 512`。当 `pos <= 2048`（`n_vis <= 512`）时 `qwen4exp_qsa_select_blocks_f32` 直接走恒等映射快路径；一旦在 `pp2048_tg256` 跨越第 4 步（`pos = 2051, n_vis = 513`），内核退化到 **单个 CTA（仅占 `RTX 4090` `128` 个 SM 的 `0.78%`）** 执行 `512` 轮顺序扫描与 `1,024` 次 `__syncthreads()`（每 token 累计 `12,288` 次串行屏障）！
  2. **`QSA` 稀疏注意力仅 `24` 个 CTA（`81.25%` SM 闲置）且存在 `64 B` `.local` 寄存器溢出**：`n_heads = 24` 在单 token 解码时仅发射 `24` 个 CTA（`104/128` 个 Ada SM 完全空转），且 `head_dim = 256` 的运行时动态边界数组 `q_reg[8]`/`o_acc[8]` 被 `nvcc` 溢出至慢速本地内存 `__local_depot102[64]`（同见于 `qwen4exp_ple_dilated_conv_add_f32`）。
  3. **每层 `QSA` 前置 `5` 次碎微内核发射**：`split_q_gate` + `q_rms_norm` + `k_rms_norm` + `NeoX RoPE` + `write_kv_cache_f16` 分散为 5 次内核调用与多次全局缓冲读写（每 token `60` 次发射）。
  4. **长对话 `>>= 1` 周期折半侵蚀 `STRP` 核心先验 + 生成路径惰性分配投机缓冲 OOM**：每 64 步无差别右移折半使 `88%` 全局 `STRP` 核心专家在 `512+` 步后先验归零（导致 `pp512_code_tg128` 三轮从 `39.32 → 38.75 → 37.21 tok/s` 逐轮退化）；同时 `ensure_spec_buffers()` 在首次触发 `--spec suffix` 时于生成路径发起 `180` 次 `cuMemAlloc`，触碰 `24 GB` 卡 `24,100 MiB` 物理 Slab 上限。
  5. **Linux cgroup v2 下 `madvise(MADV_DONTNEED)` 未释放只读分片页缓存，阻塞 `26.82 GiB` PLE 并行预读**：模型上传后前 3 个 MoE 分片的 `~70 GiB` 干净文件页滞留在 cgroup `inactive_file` 中，将 `memory.current` 顶至 `120,832.5 MiB`，导致 `probe_system_memory()` 误判可用内存 `< 2 GiB` 而跳过 `26.82 GiB` PLE 预读，使冷盘首轮解码卡顿在 `4.79–12.94 tok/s`。
- **决策**：
  1. **`O(1)` 屏障精确秩统计选块（`qwen4exp_qsa_score_blocks_f32` + `qwen4exp_qsa_select_from_scores_f32`）**：将块打分拆分为 `32 × n_tok` 个并行 CTA，随后由 `8 × n_tok` 个 CTA 分片流式广播 `2,048` 块共享内存窗口，对每个候选块 `b` 精确统计严格全序 `(sc[j] > sc[b]) || (sc[j] == sc[b] && j < b)` 的秩 `rank < top_blocks`，将 `1,024` 次串行屏障压降至 **`ceil(n_vis / 2048)` 次屏障** 且保持 **`0-ULP` 逐位一致**。
  2. **零额外显存 `8-Split`（`192-CTA`）`QSA` Flash-Decoding + 零寄存器溢出展开（`cuda_ops.cu`）**：新增 `qwen4exp_qsa_sparse_attn_f16_split_kv` 与 `qwen4exp_qsa_sparse_attn_merge_f32`，对 `n_tok <= 16`（覆盖单步解码与投机验证窗口）将每个注意力头拆分为 `8` 个 KV 分片（`24 × 8 = 192` 个 CTA，`32` warps/head 铺满全部 `128` 个 SM），直接复用注意力阶段闲置的 `ple_key_buf`（仅需 `3.02 MiB <= 20 MiB`，**0 字节新增 VRAM**）；同时对 `head_dim == 256`/`128` 与 `kern == 4 && stride_ngram == 3` 做编译期 `#pragma unroll` 特化，验证 `ptx/cuda_ops.ptx` 全部 `qwen4exp` 内核 **`local_spills = 0`**。
  3. **`0-ULP` 5 合 1 `qwen4exp_qsa_prep_qkv_f16_f32`**：单次发射融合 `split_q_gate` + 每头 `Q/K RMSNorm` + `NeoX RoPE` + `F16 KV Cache` 写入，每 token 再省 **`48` 次内核发射**。
  4. **Bit-30（`0x40000000u`）免衰减 `STRP` 核心护盾 + 加载期预分配 `CudaGdnSpecState` + `Separate` 专家缓冲瘦身**：对前 `88%` `STRP` 核心槽位置位 bit 30，在 `moe_cache_tick_promote/decide` 折半时保留保护位并维持保底热度（尾部 `12%` 弹性槽保持 `4..14` 快速自适应）；对非融合 `Separate` 专家将 `gate_up_Inter` 从 `2×` 收缩至 `1×`（省 `12.5 MiB`），并在模型加载期一次性预分配 `CudaGdnSpecState`（纳入 `scratch_bytes_est + 448 MiB` 预算，严格遵守 `AGENTS.md` 硬性规则 #4 生成路径零分配）。
  5. **逐层 `posix_fadvise(POSIX_FADV_DONTNEED)` 与精准非 PLE 分片缓存回收（`qwen4exp_runner.rs`）**：在 48 层权重上传期间逐张量异步释放已消费 GGUF 文件页，并在 PLE 预读前调用 `drop_non_ple_shard_page_cache`（精准跳过含 `per_layer_token_embd.weight` 的 Shard 4），把上传期 cgroup 用量压至 `40.6 GiB`，确保 16 线程并行顺序预读 `26.82 GiB` PLE 表稳定生效。（注：同机实测验证硬绑 `sched_setaffinity` 至 `Socket 1` 在多租户共享宿主机高负载下会因邻容器争抢同路物理核使 `pp512` 从 `273` 降至 `198 tok/s`，而跨路零拷贝读取实测同为 `24.97 GB/s`，故不引入硬绑核。）
- **后果与全参考设备分析**：
  - **`NVIDIA RTX 4090 24GB + 120.0 GiB RAM` 同机实测与消融（2026-12-01，见 `bench/results/rtx4090_24gb/2026-12-01-qwen38-adr036-optimization.json`）**：
    - `tm-cuda` `2/2` 单元测试与 **`11/11` `parity_cuda` 端到端对齐测试**（含新增 `parity_cuda_adr036_qsa_prep_and_rank_selector_bit_exact`，覆盖 `n_vis = 2300` 平局关系 `0-ULP` 选块、`5 合 1` `0-ULP` 预处理及 `n_tok = 1` vs `n_tok = 2` 批验证确定性）**100% 通过**。
    - **`2K+` 长上下文解码大幅提速 `+53.0%`，上下文增长斜率压平 `18×`**：① **`pp2048_tg256`（`--spec off`）** 从 `ADR-035` 的 **`20.89 tok/s` 中位数 / `21.12` 峰值（`47.87 ms/tok`）** 跃升至 **`31.94 tok/s` 中位数 / `31.95 tok/s` 峰值（`31.30 ms/tok`，提速 `+53.0%`，单步立省 `-16.57 ms/tok`！）**（其中仅启用 `0-ULP` 秩统计选块与零溢出融合核、`Split=1` 时已达 `25.21/25.25 tok/s` `+20.7%` 且 `18/18` 轮哈希与 `ADR-035` 逐位一致）；② **`pp1024_tg256`** 升至 **`32.93` 中位数 / `32.96 tok/s` 峰值（预热 `34.60 tok/s`，`30.34 ms/tok`，与 `ADR-035` 哈希 `b9b914caea21b8bc` `0-ULP` 一致）**；③ **从 `1K` 到 `2K` 的单步延迟增量从 `+17.00 ms/tok` 骤降至 `+0.94 ms/tok`（压平 `18.1×`）**；④ **`pp2048_tg256_suffix`（`--spec suffix`）** 从 `16.27` 升至 **`18.68` 中位数 / `19.12 tok/s` 峰值（预热 `21.80 tok/s`，`+14.8%`）**，全套 28 行基准峰值显存 **`24,058 MiB`、全程 `0` OOM**。
    - **AutoFS 冷盘首轮（`r=1`）提速 `3.36×–7.62×` 且容器 cgroup 内存峰值直降 `-29.1 GiB`**：手工清空 `26.82 GiB` Shard 4 页缓存后实测冷启动首轮解码：**`pp128_tg128 r=1` 从 `4.79` 飙升至 `36.52 tok/s`（`7.62×`）**、**`pp512_tg128 r=1` 从 `10.50` 升至 `35.33 tok/s`（`3.36×`）**、**`pp512_code_tg128 r=1` 从 `7.61` 升至 `35.07 tok/s`（`4.61×`）**，且 `cgroup memory.current` 峰值从 **`120,832.5 MiB` 降至 `89,576–91,776 MiB`（净省 `29.1–31.3 GiB` 容器内存）**。
    - **消除多轮代码负载退化并明确晚高峰多租户宿主机环境基线**：凭借 bit-30 免衰减核心，`pp512_code_tg128` 由 `ADR-035` 的逐轮下滑（`39.32 → 38.75 → 37.21`）转为**逐轮单调爬升**（`34.03 → 34.95 → 35.30` / `35.23 → 35.90 → 36.51 tok/s`），且单步解码与 `--spec suffix` 贪婪哈希 **`7bdeb0efa2f2a392` 100% 逐位一致**（注：`ADR-036` 晚间实测时 8 卡共享宿主机 `load average = 20.03–26.54`，短提示 `pp128`/`pp512` 稳态为 `37.45–40.61` / `36.09–36.45 tok/s`；清晨空闲宿主机基线为 `49.88 / 41.12 tok/s`）。
  - **六类固定参考设备影响分析（M4 / Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588 / 独立 CUDA 主机）**：
    - **独立 PCIe CUDA 主机（`RTX 4090 24GB` / `RTX 5090 32GB` / `A100 40GB`）**：`qwen4exp` 在 `2K–32K` 长上下文下彻底告别单 SM 选块悬崖与低占用率注意力瓶颈，在 `108–170` SM 大卡上满波并行；逐层 `posix_fadvise` 让 `96–128 GiB` 容器加载百 GB 分片 GGUF 时安全预留 `30+ GiB` 页缓存余量，杜绝 cgroup OOM。
    - **Apple M4（16GB，macOS）**：UMA 后端路径无变更，`metal,vulkan,cuda` 全特性 `clippy -D warnings` 零警告通过；`O(1)` 共享内存分块秩统计与免分配复用 `ple_key_buf` 的 Split-KV 设计可直接移植至 `tm-metal` 的长上下文稀疏注意力核。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`；本轮落地的 **逐张量 `posix_fadvise(DONTNEED)` 流式清页** 对 Android 后台 LMK 防护与 8GB/16GB RK3588 容器在 cgroup v2 下加载多分片 GGUF / PLE 表具有直接工程复用价值，可避免初始化阶段双倍占用文件页缓存。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，生成路径零堆分配与 `micro` `≤ 2 MiB` 纯静态 ELF 门禁严格保持。

## ADR-037：`Inkling2` `DEVICEMAP` 层 GPU 波次暂存预填充与可变波宽（2026-12-02）

- **状态**：Accepted（2026-12-02）
- **背景**：在 Google Colab **NVIDIA Tesla T4（15 GiB VRAM，`sm_75`，`320 GB/s`）+ 8 vCPU Xeon + `50.99 GiB` RAM** 上同机对比 `tinymodel --cuda` 与 `Strata v0.2.24 (strata-inkling 0.1.72)` 运行 `Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.47 GiB`，Pure 模式 `max_ctx=2048, kv=fp16`）时发现：
  - `tinymodel` 在解码速度（代码 `25.09` vs `23.91 tok/s`、散文 `25.70` vs `24.94 tok/s`）、加载速度（`16.29 s` vs `51.56 s`，快 `3.17×`）、主机内存（`2.51 GiB` vs `18.88 GiB`，省 `7.5×`）和功耗（`40.8 W` vs `48.9 W`）全面占优，且凭借原生 `Q8_0` 稠密主干将 `21/24` 层（`2,688` 专家）常驻显存（多出 `Strata` `477` 个专家）；
  - 但预填充存在严重短板（`bench512` `39.99` vs `326.59 tok/s`，`p_code 117t` `36.93` vs `133.91 tok/s`，`p_prose 70t` `25.21` vs `95.81 tok/s`）。根因在于 `Inkling2CudaRunner::run_layer_hybrid` 对 `n_tok >= 16` 的 `DEVICEMAP` 主机层仅让 GPU 零拷贝处理 `ne / 4` 个专家，将其余 `3/4` 专家交给 CPU 回调串行计算，8 vCPU 计算成为绝对瓶颈。
- **决策**：
  1. **CUDA 波次暂存内核可变波宽参数化（`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`）**：为 `moe_stage_miss_wave` 与 `wmma_moe_grouped_filtered_f32`（及 `wmma_moe_grouped_impl`）新增 `int wave_slots` 参数，将原先硬编码的 `64` 槽（`rank >> 6` / `rank & 63`）推广为通用 `rank / wave_slots` 与 `rank % wave_slots`，`moe_stage_miss_wave` 的发射网格改为 `(wave_slots, 4, 1)`；`llama_runner` 透传 `MOE_STAGE_SLOTS = 64` 保持完全向后兼容，并同步更新预编译 `crates/tm-cuda/ptx/cuda_ops.ptx`。
  2. **零挤占剩余显存的 `InklingPrefillStage`（`crates/tm-cuda/src/inkling2_runner.rs`）**：在全部层放置与 scratch 缓冲分配完成后，仅利用剩余 VRAM（扣留 `256 MiB` 安全余量）自动计算 `W = min(64, budget / slot_cap_bytes)`（`W < 4` 自动禁用，分配失败静默降级不报错）；新增 `TM_CUDA_PREFILL_STAGE_SLOTS` 环境变量（未设置=自动，`0`=禁用，`N`=强制 `min(N, 64)`），严格禁止改动 VRAM 层放置规划器，确保不挤占任何常驻显存层。
  3. **100% GPU 波次暂存 WMMA 预填充（`encode_moe_staged`）**：在 `run_layer_hybrid` 中对 `n_tok >= 16 && ne <= 512` 且已注册 `host_imported_experts` 的层直通 `encode_moe_staged`——先 `moe_build_expert_buckets` + `moe_build_active_miss_list`（`slot_of_exp = 0`），按 `n_waves = ceil(min(ne, n_tok*ku) / W)` 无主机同步循环执行 `moe_stage_miss_wave`（16B `uint4` 合并 PCIe 拷贝 `1.0×` 权重进 VRAM 暂存区）+ `wmma_moe_grouped_filtered_f32`（`filter_mode = 2`），复用抽离的 `launch_situ_glu` 与 `moe_reduce_slots`，与全显存路径共用同一 WMMA 内核实现 `0-ULP` 逐位一致且生成/预填充路径零堆分配。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15 GiB` 实机验证（2026-12-02，详见 `docs/research/22-inkling2-mini-t4-15gb-strata-comparison.md` 与 `bench/results/nvidia-t4/2026-12-02-inkling2-mini-pure-prefill-staging.json`）**：
    - `parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap` 覆盖 `auto (W=64)`、`W=3`（2 波）、`W=1`（4 波）全部与全显存 WMMA **`0-ULP` 逐位一致**通过，`parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` 回归通过。
    - T4 自动分配 `W = 64 × 3.48 MiB` 且严格维持 `tiered_cuda(vram=21,devmap=3,nvme=0)`；同会话 A/B（`auto` vs `TM_CUDA_PREFILL_STAGE_SLOTS=0`）实测预填充全线飙升 **`2.75×–3.15×`**：`bench512` `38.84 → 113.40 tok/s`（`2.92×`，TTFT `13.18 s → 4.51 s`）、`p_code (117t)` `36.61 → 100.79 tok/s`（`2.75×`，TTFT `1.16 s`）、`p_prose (70t)` `24.67 → 77.78 tok/s`（`3.15×`，TTFT `0.90 s` 达 `Strata 0.1.72` 的 `81.2%`）；同会话解码零回退（`22.84 / 24.40 / 24.78` vs `22.15 / 24.51 / 24.63 tok/s`），三类负载 128-token 贪心哈希 100% 逐位一致，峰值主机 RSS 保持 `2.50 GiB`（`Strata` 的 `1/7.5`），平均功耗降至 `41.3 W`。
    - 同步完成 `TM_CUDA_HYBRID_GPU_EXPS ∈ {0, 1, 2, 4, 8}` 扫描，验证 GPU+CPU 协同（`k=4` 达 `24.62 / 24.74 tok/s`，默认 `k=2` `24.03 / 24.53 tok/s`）显著优于纯 CPU（`k=0` `23.16 / 23.93`）和纯 PCIe GPU（`k=8` `21.30 / 21.55`）。
  - **六类固定参考设备影响分析**：
    - **独立 PCIe CUDA 主机（`Tesla T4 15GB` / `RTX 2080 Ti 22GB` / `T1000 8GB`）**：所有触发 `DEVICEMAP` 混合卸载的 `Inkling-2-Mini` 配置均直接获得 `2.7×–3.2×` 预填充加速与 `0-ULP` 全 GPU 一致性；小显存卡通过可变波宽 `W` 自适应剩余 VRAM。
    - **Apple M4（16GB，macOS）**：无 PCIe 卸载路径，Metal 后端零改动；全特性 `clippy -D warnings` 零警告通过。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积与零拷贝 `mmap` 零变化；可变波宽按剩余预算动态分块的设计模式可直接复用于后续 RK3588 `Mali-G610` Vulkan / NVMe 混合卸载路径。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉编译不受影响，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-038：`Inkling2` 混合卸载自适应 `batch_cap`（`128 → 512`）与 `host` 窗口分块（2026-12-02）

- **状态**：Accepted（2026-12-02）
- **背景**：`ADR-037` 在 Colab **NVIDIA Tesla T4（15 GiB VRAM，`sm_75`）** 上通过 100% GPU 波次暂存将 `Inkling-2-Mini-UD-Q4_K_M` Pure 混合卸载预填充提升 `2.75×–3.15×`（`bench512` 达 `114.76 tok/s`），但因混合模式（`all_fit == false`）硬编码 `batch_cap = 128`，512 token 预填充仍被拆成 `4` 个 `128-token` chunk，导致：
  1. 每个 `DEVICEMAP` 主机层在一次 `pp512` 中重复执行 `4` 次完整 PCIe 专家波次暂存；
  2. 每个专家平均仅分到约 `8` 个 token（不满单个 `16`-token WMMA tile），所有 24 层的专家权重反量化与加载次数放大至单批时的 `4×`。
- **决策**：
  1. **精确线性每 token 显存估算（`hybrid_scratch_bytes_per_token`）**：在 `crates/tm-cuda/src/inkling2_runner.rs` 中逐项对齐 `from_gguf_with_draft_reserve` 全部随 `batch_cap` 线性分配的 VRAM scratch 缓冲（`Inkling-2-Mini` 约 `663 KiB/token`）并加 `+5%` 对齐余量，严禁与下方分配列表漂移。
  2. **零挤占常驻层的自适应 `batch_cap`（`512 / 384 / 256 / 128`）**：在混合模式层放置循环完成后，仅用剩余预算 `rem` 计算是否满足 `(c - 128) * per_tok + stage_reserve <= rem`（其中 `stage_reserve = 16 × max_offload_exp_bytes` 保障波次暂存至少可用 16 槽的量级，且 `draft_reserve_bytes > 0` 的 `DSpark` 模式保持 `128` 不变）；同步将 `(batch_cap - 128) * per_tok` 纳入逐层 `live_ok` 显存守卫，不改层放置逻辑与 `all_fit` 分支，不新增环境变量。
  3. **旧 `host_win` 回调窗口分块（`MAX_INKLING2_WINDOW = 256`）**：在 `tm-models/src/lib.rs` 导出 `MAX_INKLING2_WINDOW`，并在 `run_layer_hybrid` 的 `n_tok > 1` 旧主机回调路径中按 `MAX_INKLING2_WINDOW` 步长对 token 切片循环调用 `cb_w`（因 MoE 逐 token 独立，数学完全等价），消除 `batch_cap > 256` 时旧路径（如 `TM_CUDA_PREFILL_STAGE_SLOTS=0` 或 NVMe 层）的越界风险。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15 GiB` 同机同会话 A/B 实测（2026-12-02，见 `bench/results/nvidia-t4/2026-12-02-inkling2-mini-hybrid-batchcap.json` 与 `docs/research/22-inkling2-mini-t4-15gb-strata-comparison.md` §4.3）**：
    - `parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap`（新增 `16 <= batch_cap <= 512` 断言 + `W=64/3/1` `0-ULP`）与 `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` 全部 PASS。
    - T4 自动选中 **`batch_cap = 512`**（`+255.2 MiB scratch, rem 399.4 MiB, stage reserve 98.7 MiB`）+ **`W = 14 × 3.48 MiB`** 波次暂存，**严格维持 `tiered_cuda(vram=21,devmap=3,nvme=0)`**，峰值显存仅微增 `+70 MiB`（`14,607 → 14,677 MiB`），主机峰值 RSS 仅 `2,575 MiB`（`2.51 GiB`，`Strata 0.1.72` 的 `1/7.5`），平均功耗进一步降至 **`39.8 W`**。
    - **`bench512` 预填充跃升至 `158.83 tok/s`（TTFT `3.22 s`，较 `ADR-037` `114.76 tok/s` 再提速 `+38.4%`，较最初基线 `39.99 tok/s` 累计提速 `3.97×`！）**；单 chunk 短提示 `p_code (117t)` `105.10 tok/s`、`p_prose (70t)` `81.77 tok/s`（达 `Strata` 的 `85.3%`）持平；解码稳步小升至 `23.50 / 24.99 / 25.71 tok/s`（`p_code`/`p_prose` 领先 `Strata 0.1.72` `+4.5% / +3.1%`），且三类负载（含 `bench512`）128-token 贪心哈希 **100% 逐位一致**。
  - **六类固定参考设备影响分析（M4 / Pi 5 / Pi 4B & Zero 2W / Google Pixel 8 / Rockchip RK3588 / 独立 CUDA 主机）**：
    - **独立 PCIe CUDA 主机（`Tesla T4 15GB` / `RTX 2080 Ti 22GB` / `T1000 8GB`）**：混合卸载下只要剩余显存充足即可自动将 `batch_cap` 从 `128` 放宽至 `256/384/512`，长提示（`≥ 256` tokens）同时获得 PCIe 暂存次数减半/四分之一与 WMMA tile 满载双重红利；显存极紧的 `8 GB T1000` 自动回落 `128`，零 OOM 风险。
    - **Apple M4（16GB，macOS）**：不走 CUDA 混合卸载，Metal 后端零改动；全特性 `clippy -D warnings` 通过。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，仅在 `tm-models` 公开导出既有常量 `MAX_INKLING2_WINDOW`，零二进制体积增量与零运行时开销；RK3588 `16/32 GB` 板纯 CPU 路径保持既有 `MAX_INKLING2_WINDOW = 256` 分块。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF 体积与生成路径零堆分配不变。

## ADR-039：`Inkling2` `DEVICEMAP` 热专家动态显存轮换缓存、缓存感知混合解码与 Prelude/Epilogue 图捕获（2026-12-03）

- **状态**：Accepted（2026-12-03）
- **背景**：`ADR-037` 与 `ADR-038` 已将混合卸载下 `Inkling-2-Mini-UD-Q4_K_M` 的预填充累计提速 `3.97×`，但 `DEVICEMAP` 主机层的 Decode 路径仍存在三类性能损耗：① 层放置与波次暂存后剩余的数百 MiB 显存未被用于缓存被卸载层的高频专家，导致每个 token 仍需全量通过 PCIe/DDR 读取 `ku = 8` 个专家；② `run_layer_hybrid` 的 GPU/CPU 拆分按固定槽位下标 `[0..k_gpu)` 切分，无法识别已在 VRAM 中的命中专家；③ 混合模式下仅对 `core` 前缀捕获了 `core_prefix_graphs`，`prelude`（`embed + rms_norm + blk.0..4`）与 `epilogue` 驻留 VRAM 层每步仍逐内核由 CPU 发射。同时代码审查发现既有内核中 `moe_cache_tick_promote` 驱逐旧专家时错写 `slot_of_exp[old_e] = -1`（应为 `-1 - int32_t(old_e)`）且 `moe_stage_decode_misses` 在 `opt_slot_of_exp == nullptr` 时提前返回。
- **决策**：
  1. **CUDA 内核修复与缓存感知切分（`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`、`crates/tm-cuda/ptx/cuda_ops.ptx`）**：
     - 修复 `moe_cache_tick_promote` 驱逐索引 bug（`slot_of_exp[old_e] = -1 - int32_t(old_e)`），将扫描上限提至 `4096`（覆盖多 token 预填充批量热度统计）并升级为 16B `uint4` 合并拷贝；
     - 为 `moe_indexed_gemv_q8_1_impl`、`moe_indexed_dual_gu_act_impl` 与 `moe_stage_decode_misses` 增加 `0xFFFFFFFFu` 跳过哨兵（并移除 `opt_slot_of_exp == nullptr` 提前返回）；
     - 新增 `moe_select_gpu_hybrid_slots` 内核：保留全部 VRAM 命中专家（`c_slot >= 0`）及前 `k_gpu_miss` 个冷缺失交由 GPU 执行，其余冷缺失标 `0xFFFFFFFFu`（权重 `0.0`）交由主机 CPU 并行计算。
  2. **零挤占剩余显存的每层 `CudaInklingMoeCache`（`crates/tm-cuda/src/inkling2_runner.rs`）**：
     - 复用既有环境变量 `TM_CUDA_MOE_CACHE_EXPERTS`（不新增开关）：在 `prefill_stage` 中为缓存预留余量（启用缓存时自适应收紧 `W` 至 `24/32`），随后在 `register_host_moe_layer` 中仅按扣除 `144 MiB` 安全水位与 `vram_free_floor` 后的剩余显存自动规划每层热专家槽位（`<2` 自动禁用，分配失败静默降级，零挤占常驻显存层），保持 `weights_mode()` 格式完全兼容。
     - `encode_moe_staged`（预填充）同步升级为两段式：`filter_mode = 1` 直读 VRAM 缓存命中 + `filter_mode = 2` 波次暂存冷缺失 + `moe_cache_tick_promote` 预热缓存。
  3. **缓存感知混合解码 + Prelude/Epilogue `CudaGraphExec` + 全 GPU 启发式切换**：
     - 新增 `encode_moe_devmap_gpu`（支持 `vram_cache` + 满 SM `uint4` 突发 `moe_stage_decode_misses` + 可选 `moe_cache_tick_promote`）；
     - `run_layer_hybrid`（`n_tok == 1`）通过 `pinned_slot_of_exp` 同步快照保证 GPU 与 CPU 看到严格一致的 `slot_of_exp`（晋升推迟到单步末尾执行，零竞争），若 `n_cpu == 0` 则完全跳过 CPU 回调与 H2D；
     - `encode_chunk_hybrid` 为 `prelude_vram_prefix` 与 `epilogue_vram_prefix` 补齐 `prelude_graph` 与 `epilogue_prefix_graph`；仅当 `hybrid_gpu_exps >= ku` 或所有卸载层缓存覆盖 `≥ 75%`（`can_run_all_gpu_decode()`）时自动切入整网 48-visit `decode_graphs`，避免低缓存命中率下 PCIe Gen3 纯 GPU 解码劣于双通道协同。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA L4 24 GiB`（`sm_89`，PCIe Gen3 ×16，12 vCPU Xeon）实机验证（2026-12-03，详见 `docs/research/23-inkling2-mini-l4-24gb-adr039-hot-cache-and-strata.md` 与 `bench/results/nvidia-l4/2026-12-03-inkling2-mini-adr039-and-strata-comparison.json`）**：
    - **0-ULP 对齐门禁**：`parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap` 新增 `Sub-test 2b`（`cache_slots = 2`，`W = 1/6` 预填充 + 6 步全图 `decode_graphs` 含晋升与驱逐 `-1 - old_e` 逐位 `to_bits()` 一致 + `HYBRID_GPU_EXPS = 1` 缓存感知混合解码 Top-1 一致）一次通过（`18.16 s`），`parity_cuda_l3_qwen4exp` 回归通过（`7.86 s`）。
    - **14 GiB 预算（`vram=20, devmap=4`）同机 A/B**：`ADR-039 auto` 自动分配 `W=24 + 8/128` 热缓存/层，四项负载 Decode 全面领先 `ADR-038` **`+1.6%–3.7%`**（`bench512` `28.18 → 29.21 tok/s`、`p_code` `32.09 → 32.97`、`p_prose` `32.63 → 33.14`、`bench512_n256` `27.83 → 28.62`），128-token 贪心哈希 100% 一致；同时实测强制 `HYBRID_GPU_EXPS=8` 仅 `25.95–28.91 tok/s`，定量印证了 `can_run_all_gpu_decode()` 阈值的正确性。
    - **15 GiB T4 等效预算（`vram=21, devmap=3`）同机 A/B**：`ADR-039 auto` 自动分配 `W=24 + 10/128` 热缓存/层 + Prelude/Core/Epilogue 全图，**Prefill（`+1.1%–1.9%`：`326.35 / 195.61 / 152.74 tok/s`）与 Decode（`+1.6%–2.9%`：`30.53 / 34.24 / 34.95 tok/s`）双向全胜 `ADR-038`**，峰值显存仅增 `+54 MiB`（`14,994 MiB`）、功耗持平 `39.5 W`。
    - **L4 23 GiB 全显存 vs `Strata 0.1.72` Pure 同机对比**：`tinymodel` 在 `p_code`/`p_prose` Decode 以 **`39.15 / 39.74` vs `34.90 / 34.94 tok/s`** **反超 `+12.2% / +13.7%`**（`bench512` `34.11` vs `34.52` 持平）、冷加载快 **`6.12×`**（`4.55 s` vs `27.86 s`）、显存少占 **`2.86 GiB`**（`17,090` vs `20,020 MiB`）、功耗更低（`49.4 W` vs `52.8 W`）。
  - **六类固定参考设备影响分析**：
    - **独立 PCIe CUDA 主机（`NVIDIA L4 24GB` / `Tesla T4 15GB` / `RTX 2080 Ti 22GB` / `T1000 8GB`）**：所有混合卸载配置零手动调参即可自动获益，且在高缓存命中或 C2C/高带宽主机上平滑切换全图全 GPU 解码。
    - **Apple M4（16GB，macOS）**：无 PCIe 卸载路径，`tm-metal` 零改动；工作空间 `clippy -D warnings` 全绿。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积、零拷贝 `mmap` 与功耗包络零变化；频率衰减老化热缓存与 `slot_of_exp` 驱逐状态机可直接复用于后续 Vulkan / UFS / NVMe 分级 MoE 卸载。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-040：`Qwen35CudaRunner` 零 PTX 改动原生接入 `VARIANT_DFLASH`（`Qwen3.8-27B-UBTree`）块扩散投机解码（2026-12-03）

- **状态**：Accepted（2026-12-03）
- **背景**：`inclusionAI/Qwen3.8-27B-UBTree` 为 27B 稠密 3:1 GDN + Full-Attention 混合主模型 `Qwen/Qwen3.8-27B` 提供了 `1.842B` 参数的 5 层非因果 DFlash 块扩散 + 二元语法树投机草稿模型（`fc [5120, 25600]` 融合主模型第 `[5, 19, 33, 47, 61]` 层隐状态，`block_size = 16`，`mask_token_id = 248319`）。上游 SGLang 实现需 **8×80GB TP8 BF16**，而 `Basalt` 仅限 Blackwell `sm_120`；同时在 48 层线性递归 GDN 主模型上做多分支树验证需克隆/回溯多份递归状态（单轨迹已占 `~9.4 MiB`），反不如在单卡 24 GB GPU 上使用线性块扩散窗口（`k = 6..8`）直接复用既有 `verify_graphs` 与三枚 DFlash PTX 内核。此前 `tm-cuda` 仅在 `Qwen35CudaRunner` 中支持内置单层 `nextn` MTP（`blk.64`），未支持外部 `-md` `dflash` GGUF 草稿头。
- **决策**：
  1. **零 PTX 改动实现 `CudaQwen35DFlash`（`crates/tm-cuda/src/qwen35_runner.rs`、`crates/tm-cuda/src/lib.rs`）**：
     - 复用既有三枚 PTX 内核（`dflash_k_ctx_norm_rope_kv_f16`、`dflash_qk_norm_rope_f16round_f32`、`dflash_noncausal_attn_f32`），零新增 `.cu`/`.ptx` 代码；
     - 在 `attach_dflash_gguf()` 加载 58 个 `dflash` GGUF 张量前主动释放内置 `self.mtp = None`（回收 `~400 MiB` 显存）并清空图缓存，并为 `fc` 分配 `enc_dim = 25,600` 专用量化激活缓冲 `xq_scratch`；
     - 在主模型前向（含 `verify_graphs` 捕获路径内）通过捕获安全的 `maybe_capture_dflash_tap` 采集 `[5, 19, 33, 47, 61]` 层隐状态，采用惰性 `pending_inj` 批量注入上下文 KV；在 `CudaRunner::builtin_spec_name()` 与 `spec_step_builtin_greedy()` 中让外挂 `dflash` 优先于内置 `nextn` MTP。
  2. **CLI 与基准接入（`crates/tm-cli/src/main.rs`）**：
     - 将 `--draft-max` 上限放宽至 `tm_models::MAX_SPEC_WINDOW`（`9`），传入 `-md` 时默认启用 `--spec auto` 与 `--draft-max 6`，在 `run` 与 `bench` 中打通 `runner.attach_dflash_gguf()`（`--spec mtp` 固定窗口、`--spec auto` 使用 `DSparkAdaptiveCtrl` 自适应防负优化）。
  3. **对齐门禁与全矩阵实测（`crates/tm-cuda/tests/parity_cuda.rs`）**：
     - 在 `parity_cuda_l3_qwen35_hybrid_gdn_and_full_attn` 中新增 2 层 `VARIANT_DFLASH` 合成端到端测试（验证贪心输出与 Pure 100% 一致）；将 `Qwen3.8-27B-UBTree` 转为 `Q8_0`（`1.826 GiB`）与 `Q4_0`（`1.033 GiB`，`fc.weight` 保留 `Q8_0`）标准 `dflash` GGUF 并在 Colab NVIDIA L4 上同机对比 `llama.cpp b12937 CUDA` 与 `Strata 0.1.72`。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA L4 24GB`（`sm_89`，`300 GB/s`）同机实测（2026-12-03，详见 `docs/research/24-qwen38-27b-ubtree-l4-comparison.md` 与 `bench/results/nvidia-l4/2026-12-03-qwen38-27b-ubtree-comparison.json`）**：
    - **对齐与确定性**：合成 `parity_cuda` L4 `1.65 s` 通过；真实 27B 模型下 `tinymodel` 与 `llama.cpp b12937` 对同一份自转换 `UBTree` GGUF 的投机接受长度几乎逐 token 一致（`p_math` `k=6` 均 `97` accepted / `τ = 4.13`、`k=8` 均 `101` accepted / `τ = 4.74`），且 `tinymodel` 在 `p_code`/`p_json` 全 8 组配置下 128-token 贪心哈希 **100% 逐位一致**（`e4cdc7b19b9f9976` / `dbef2f92de64075d`）。
    - **端到端推理效率**：`tinymodel --cuda` + `UBTree (k=6)` 将 `p_json` 从 `14.02` 提速 **`2.56×`** 至 **`35.95 tok/s`**、`p_code`/`p_math` 提速 **`2.03×–2.04×`** 至 **`29.49 / 29.33 tok/s`**（`Q4_0` 省 `820 MiB` 显存且反超 `Q8_0` `+2.7%–2.9%`），冷加载快于 `llama.cpp` **`1.31×–1.45×`**（`4.48–5.01 s` vs `5.85–7.27 s`）；`llama.cpp b12937` + `UBTree (k=8)` 在代码/数学/JSON 上达 **`47.78 / 49.01 / 53.58 tok/s`（`3.12×–3.50×` Pure，能效升 `3.56×` 至 `0.758–0.770 tok/J`）**；高熵开放散文（`bench512`）上内置 `nextn` MTP（`k=3`）以 **`22.83 / 30.61 tok/s`** 反超 `UBTree`；`Strata 0.1.72` 实测不支持稠密 `Qwen3.8-27B`。
    - **暴露出的下一轮精准优化靶点**：`crates/tm-cuda/src/kernels.rs` 中 `MMVQ_MAX_TOK = 8` 导致 `tinymodel` 在 `k=8`（`w = 9 > 8`）跌出 `__dp4a MMVQ` 退回 FP16 反量化 WMMA（吞吐腰斩至 `15–18 tok/s`）；后续将 `MMVQ_MAX_TOK` 扩至 `16` 并补齐 `Q4_0 dp4a MMQ` 即可同步解锁 `k=8` 与 3× Prefill 提速。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`NVIDIA L4 24GB` / `RTX 4090 24GB` / `Blackwell`）**：单卡 24 GB 完整装入 `27B Q4_0 + UBTree Q4_0`（`17.4–17.6 GiB` 峰值，留足 `4.6–5.5 GiB` KV 余量），实现 `2.0×–3.5×` 结构化推理提速。
    - **Apple M4（16GB，macOS）**：`15.98 GiB` 权重超出 `16 GB` 可用 wired 上限（需 `24–48 GB` M4 Pro/Max 挂载 `UBTree Q4_0`）；`tm-metal` 零改动，全工作空间 `clippy -D warnings` 全绿。
    - **Google Pixel 8（Tensor G3，Android）**：27B 超出手机 RAM 边界，但 `ADR-040` `DFlash` 机制可直接迁移至端侧 `2B–4B` `qwen35` 模型；Android 交叉构建完全隔离 `tm-cuda`，零体积与功耗影响。
    - **Rockchip RK3588（`4×A76 + 4×A55`，16/32GB Linux SBC）**：`32 GB` RK3588 是唯一可完整离线驻留 `27B Q4_0 + UBTree Q4_0`（占 `50%` RAM）的低功耗 ARM SBC，后续将 `DFlash` 下沉 `tm-cpu` 并配合 `Q4_0x4` `W=7` 批 GEMM 可将 27B 离线生成从 `~2.0` 推至 `~4.2–5.2 tok/s`（`~12 W`）。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-041：零本地溢出寄存器模板化 `MMVQ-16` 与原生 `m16n8k32.s8` / `dp4a` `MMQ` 量化矩阵乘（2026-12-03）

- **状态**：Accepted（2026-12-03）
- **背景**：`ADR-040` 在 Colab NVIDIA L4 24GB 上实测 `Qwen3.8-27B-Q4_0 + UBTree` 时暴露出三类底层 CUDA 内核瓶颈：① PTX 检查发现 `mmvq_*_q8_1` 因动态下标 `acc[t]` 触发 `__local_depot[32]` 本地显存溢出，且 `__launch_bounds__(128, 1)` 限制每 SM 仅驻留 1 个 block；② `MMVQ_MAX_TOK = 8` 导致 `UBTree k=8`（验证窗 `w = 9`）跌出 MMVQ 退回 FP16 反量化 WMMA，吞吐腰斩至 `15–18 tok/s`；③ `wmma_gemm_mixed_64x64_f32` 跨行非合并字节加载并实时反量化为 FP16，`bench512` 预填充仅 `232.5 tok/s`（仅为 `llama.cpp` `707.0 tok/s` 的 `1/3`）。
- **决策**：
  1. **零 `__local_depot` 溢出寄存器模板化 `MMVQ-16`（`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`）**：
     - 将 `MMVQ_MAX_TOK` 由 `8` 扩至 `16`，把 `mmvq_{q4_0,q4_1,q8_0,q4_k,q5_k,q6_k}_q8_1` 的多 token 路径重构为 `template<int MAX_T>`（`<2>/<4>/<8>/<16>`）编译期展开，并将 `__launch_bounds__(128, 1)` 提至 `__launch_bounds__(128, 4)`；PTX 静态核验确认全部 6 个 `mmvq` 内核 `local_spill = False`（`0` 字节 `__local_depot`）、`.minnctapersm 4`。
  2. **原生 INT8 Tensor Core（`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`）/ `dp4a` `MMQ` 双规格内核与零 `u16` 对齐向量加载**：
     - 在 `cuda_ops.cu` 中新增 `mmq_q8_1_gemm_bn16_f32`（`BM=64, BN=16, BK=128`，`.minnctapersm 3`）与经 `nsys` 剖析调优后的宽 M `mmq_q8_1_gemm_bn64_f32`（`BM=128, BN=64, BK=64`，`21 KiB` 共享内存，`32` 条 `m16n8k32.s8`/屏障，`blockIdx.x = tok_tile` L2 复用顺序，`.minnctapersm 2`），覆盖 `Q4_0`、`Q4_1`、`Q8_0`、`Q4_K`、`Q5_K`；
     - `unpack_mmq_w_block` 采用 4 字节对齐 `uint32_t` + `__funnelshift_r`（彻底消除 `Q4_0`/`Q8_0`/`Q4_K`/`Q5_K` 的 `ld.global.u16`）与 `SMEM_MMQ_STRIDE4 = 12` `int4` 无冲突共享内存写入，`Q4_0` 统一采用 `mw = -8.0 * dw` 与 `MMVQ` 数学严格等价；`compute_75`（Turing）自动编译为 bit-exact `0-ULP` 等价 `dp4a_i8` 内核；同步重编译预置 `crates/tm-cuda/ptx/cuda_ops.ptx`。
  3. **实测最优分派阈值与全批次 `Q8_1` 融合（`crates/tm-cuda/src/kernels.rs`、`crates/tm-cuda/src/qwen35_runner.rs`）**：
     - 在 L4 实机 A/B 对比 `n_tok >= 5` vs `>= 9` vs `> 16` 后，锁定 `((n_tok >= 9 && w.rows >= 256) || n_tok > MMVQ_MAX_TOK)` 走 `MMQ`（`w <= 8` 走零溢出 `MMVQ`，`9 <= w <= 32` 走 `MMQ bn16`，`n_tok > 32` 走 `MMQ bn64`），不新增环境变量；
     - 在 `Qwen35CudaRunner` 主干与 `DFlash` 草稿器中将 `can_share_xq` 与融合 `launch_swiglu_quantize_q8_1` 放宽至 `n_tok <= MAX_CUDA_BATCH`（`512`），消除 `bench512` 预填充 `4.56 GB` 中间 FP32 激活读写。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA L4 24GB`（`sm_89`）同机 A/B 实测（2026-12-03，详见 `docs/research/24-qwen38-27b-ubtree-l4-comparison.md` §7 与 `bench/results/nvidia-l4/2026-12-03-qwen38-27b-ubtree-adr041.json`）**：
    - **全栈对齐门禁**：新增 `parity_cuda_l1_adr041_mmvq16_and_mmq_dp4a`（验证 `MMVQ-16` `2..16` `0-ULP` 确定性及 `MMQ bn16/bn64` 在 `rows = 300` 非 64 倍数尾部下 `Q4_0: 1.91e-6`、`Q4_1: 1.43e-6`、`Q8_0: 4.77e-6`、`Q4K: 3.81e-5`、`Q5K: 9.16e-5` 精度），与 `mmvq_and_wmma`、`qwen35_hybrid`（含 `DFlash`）、`qlora_20_steps_loss_curve` 共 4 项 L4 实机测试全绿。
    - **Prefill 全线提速 `+54.3%` 至 `+83.6%`（`1.54×–1.84×`）**：`bench512` 由 `232.53 → 426.55 tok/s`（`+83.4%`），`p_json` 由 `212.33 → 361.67 tok/s`（`+70.3%`），`p_code`/`p_math` 达 `296.69 / 280.24 tok/s`（达 `llama.cpp` 的 `80.6%–81.5%`）。
    - **`UBTree k=8` 断崖彻底消除（`+52.2%` 至 `+110.5%`）**：`UBTree Q4_0 k=8` `p_json` 由 `16.48 → 34.69 tok/s`（**`2.10×`**）、`p_code` 由 `14.88 → 29.70 tok/s`（**`2.00×`**）；`UBTree Q8_0 k=8` `p_json` 由 `17.63 → 33.89 tok/s`（`+92.2%`）；`UBTree k=6` `p_code` 升至 **`31.51 tok/s`（`+9.9%`）**，`MTP k=1` 全负载提速 `+2.1%–6.0%`，峰值显存反降 `-10 MiB`、`UBTree Q4_0` 冷加载仅 `4.83 s`（快 `llama.cpp` `1.45×`）。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`NVIDIA L4` / `RTX 4090` / `A100` / `Blackwell` / `Tesla T4`）**：所有 `sm_80+` 显卡自动启用原生 `m16n8k32.s8` INT8 Tensor Core `MMQ`（`Q4_0/Q4_1/Q8_0/Q4_K/Q5_K` 全架构受益），`sm_75` Turing（`T4` / `2080 Ti` / `T1000`）自动走 `0-ULP` 等价 `dp4a` 路径及零溢出 `MMVQ-16`。
    - **Apple M4（16GB，macOS）**：无 CUDA 路径，`tm-metal` 零改动；工作空间 `clippy -D warnings` 全绿。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积、零拷贝 `mmap` 与功耗零变化；寄存器模板化消除栈溢出的写法可直接指导后续 Vulkan Subgroup 多 token 内核优化。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-042：基于节点级 `nsys` 的 `mmvq_float` 2D 向量化、8-Warp FlashAttn、64B 合并 GDN 转置与无分支 `MMQ`/`MMVQ` 精调（2026-12-03）

- **状态**：Accepted（2026-12-03）
- **背景**：`ADR-041` 消除 `k=8` 断崖并将预填充拉升 `+54%–84%` 后，在 Colab NVIDIA L4 24GB 上执行节点级 `nsys --cuda-graph-trace=node` 剖析暴露出四处被主线性层掩盖的重大瓶颈：① `mmvq_float_f32`（`w_alpha`/`w_beta` `[48, 5120]` F32）在 `n_tok > 1` 时仅启 `12` 个 CTA 导致 `79%` SM 空转且存在 `__local_depot` 溢出（耗时 `14.43 ms/step`，预填充退回 8-CTA `wmma` 耗 `44 ms`）；② `flash_attn_gqa_f16_kv` 仅 4 warp 标量 `u16` 读取（`9.61 ms/step`、`62.6 ms/pp512`）；③ `gdn_recurrence_{step,batch}_f32` 沿 `s_dim` 以 `512B` 跨步读写 `[h_v, 128, 128]` 状态矩阵，GDDR6 扇区利用率仅 `12.5%`（`36.7 GB/s`）；④ `mmq_q8_1_gemm_bn64_f32` 在 `kb0` 内层存在 5 路运行时 `dtype` 分支且重复 `LDS` 加载 `A`/`B` 片段。此外，实机 `nsys` 实验证伪了两项误判：对大行数 `MMVQ`（`rows ≥ 5120`）在 `n_tok > 1` 启用 4-warp/行反因 CTA 爆炸与 6 KiB SMEM 屏障拖慢 `2.1×`；对 2 字节对齐的 `BlockQ4_0`（`18B`）/`BlockQ6K`（`210B`）做运行时 `addr & 3` 分支会因同 warp 奇偶块交替触发 50%/50% warp 分化串行（拖慢 `1.56×–1.80×`）。
- **决策**：
  1. **2D 分块 4-Warp 128-bit `mmvq_float_f32` 与小行数快路径（`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`）**：
     - 将 `mmvq_float_f32` 升级为 `grid = (rows, ceil(n_tok/16), 1)` 2D 分块 4-warp `float4`/`uint4`（`__ldg`）模板 `<1>/<2>/<4>/<8>/<10>/<16>`（单 6 KiB `partial` SMEM，0 溢出），并为 `rows ≤ 64 && cols ≥ 1024` 16B 对齐浮点矩阵绕开欠占用 `wmma`；1-warp 回退同样改为零溢出寄存器模板。
  2. **8-Warp 128-bit `uint4` `flash_attn_gqa_f16_kv`**：
     - 升级为 `__launch_bounds__(256, 2)`、`Block = (32, 8, 1)`，在 `(head_dim & 7) == 0 && head_dim <= 256` 16B 对齐下使用 `lane * 8` 128-bit `__ldg`（单条指令拉取 512B 连续 KV）+ 4× `__half22float2` + 全 256 线程合并写回；回退分支静态 `#pragma unroll 8` 消除 `__local_depot`。
  3. **64B 合并访存 SMEM 转置 `gdn_recurrence_{step,batch}_f32`（`0-ULP` 严格逐位一致）**：
     - 将 `gdn_recurrence_step_f32`（`qwen35_runner.rs`、`qwen4exp_runner.rs`）与 `gdn_recurrence_batch_f32`（`kernels.rs`）统一升级为 `Grid = (hv, ceil(dv_dim/16), 1)`、`Block = (32, 8, 1)`，在 `s_dim == 128 && col_base + 16 <= dv_dim` 下通过 `8.25 KiB` 无冲突 `smem_s[16][132]` 以 16 连续列（`64B` = 2 完整 GDDR6 sector）合并读写状态与快照，每 warp 处理双列复用 `q`/`k`/`decay` 且保持 `r=0..3` + `warp_reduce_sum` 完全相同的浮点规约顺序。
  4. **编译期 `DTYPE` 特化 `mmq_q8_1_gemm_bn64_f32`、无分支 `__ldg` `load_i32_2b` 与 `n_tok > 16` `MMQ` 分界**：
     - 将 `load_i32_2b` 保持 100% 无分支并改用只读缓存 `__ldg(&u[0..1])`，清除 `mmvq_q4_0`/`q8_0`/`q6_k` 与 `unpack_mmq_w_block` 的 `addr & 3` warp 分化分支；
     - 保持 `MMVQ` 在 `n_tok > 1` 为 1-warp/行（`384 B` SMEM、`0` 屏障）并新增 `<10>` 模板，将 `use_mmq` 边界设为 `n_tok > MMVQ_MAX_TOK`（`n_tok ≥ 17` 切 `bn16`，`n_tok > 32` 切 `bn64`）；
     - `mmq_q8_1_gemm_bn64_f32` 入口单次分发 `mmq_bn64_typed_loop<DTYPE>`（复用单份 `21.5 KiB` SMEM），`sm_80+` 提升 `A`/`B`/`dx` 片段至寄存器（减 `75%` 权重与 `50%` 激活 `LDS`），同步更新 `crates/tm-cuda/ptx/cuda_ops.ptx`（`sm_75`/`sm_80` 全部 12 目标内核 `0` 溢出、`0` `nvcc` 警告）。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA L4 24GB`（`sm_89`）同机 A/B/C 实测（2026-12-03，详见 `docs/research/24-qwen38-27b-ubtree-l4-comparison.md` §8 与 `bench/results/nvidia-l4/2026-12-03-qwen38-27b-ubtree-adr042.json`）**：
    - **7/7 `parity_cuda` 实机全绿**：新增 `parity_cuda_l1_adr042_coop4w_pipelined_mmq_and_flash_attn` 实机验证 64B 合并 GDN `step == batch` **`0-ULP`（vs FP64 `2.13e-8`）**、8-warp FlashAttn **`0.00e0`–`1.12e-7`**、2D `mmvq_float` **`1.12e-6`–`2.69e-6`**、`MMVQ` `nt=7..16` **`0.00e0`**、`bn16/bn64` `1.05e-5`–`2.20e-3`；真实 27B 模型下 `bench512`/`p_math` 全 8 组配置 100% 单一贪心哈希，全部 7 组投机配置四负载 100% 逐位一致。
    - **节点级 `nsys` 实测加速**：`mmvq_float_f32` **`8.20×`**（`2,164 → 264 ms`）、`flash_attn_gqa_f16_kv` **`5.69×`**（`1,400 → 246 ms`）、`gdn_recurrence_step_f32` **`4.76×`**（`81.0 → 17.0 µs`）、`gdn_recurrence_batch_f32` **`2.54×`**（`1,711 → 673 ms`）、`mmq_q8_1_gemm_bn64_f32` **`-6.4%`**。
    - **端到端突破**：**`tinymodel Pure` 全 4 负载首次反超 `llama.cpp b12937 CUDA`**（`15.47–15.62` vs `15.28–15.31 tok/s`，`+1.2%..+2.0%`，较 `ADR-041` `+8.3%..+16.7%`）；`MTP k=1` 升至 **`23.83–25.99 tok/s`（`+21.2%..+28.5%`）**，`MTP k=3` 升至 **`25.68–36.22 tok/s`（`+8.1%..+25.9%`）**；`UBTree Q8_0 k=6` 刷新全负载纪录（`36.62 / 32.24 / 30.39 / 19.85 tok/s`），`UBTree Q4_0 k=6` `bench512`/`p_json` 提速 `+16.8% / +11.1%`；全负载 Prefill 再提 `+9.6%..+15.6%`（`bench512` **`467.6 tok/s` = `2.01×` `ADR-040`**，短提示达 `llama.cpp UBTree` `95.0%–97.4%`）；冷加载保持 `4.50–5.08 s`（快 `llama.cpp` `1.30×–1.45×`）。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`NVIDIA L4` / `RTX 4090` / `A100` / `Blackwell` / `Tesla T4`）**：全线 `sm_80+` 显卡自动获得全部 5 项加速，`sm_75`（T4 / 2080 Ti / T1000）同步受益于 2D 4-warp `mmvq_float`、8-warp 128-bit `flash_attn`、64B 合并 `gdn_recurrence` 与无分支 `__ldg` `load_i32_2b`。
    - **Apple M4（16GB，macOS）**：无 CUDA 路径，`tm-metal` 零改动；GDN `16×132` 共享内存合并转置模式可直接复用于后续 Metal GDN 优化。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积、零拷贝 `mmap` 与功耗零回退；8-warp 128-bit KV 向量化与 SMEM 状态转置思想同样适用于 Mali-G715 / Mali-G610 Vulkan 后端。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-043：`qwen4exp` 上游 `llama.cpp #33626` 融合张量零拷贝切片、内置 `blk.40.nextn` MTP 按需挂载与 50–64 GiB 宿主 PLE 预缺页守卫（2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：社区发布的 `unsloth/Qwen4-35B-A3B-GGUF`（`Q8_0` 双分片共 `59.993 GB` / `55.873 GiB`，其中 Shard 2 为 `21.760 GB` / `20.266 GiB` 的 `per_layer_token_embd.weight` Engram 大表）采用上游 `llama.cpp #33626` `qwen4exp` 规范，与早期 `Strata` 分离张量格式存在三处关键差异：① 将 HyperConnections 下投影与注入（`hc_{attn,ffn}_down_inject.weight`）、QSA QKV+Gate（`attn_qkv_gate.weight`）以及 GDN Beta+Alpha（`ssm_beta_alpha.weight`，按 `qwen4exp.cpp:443,912` 为 **beta 在前、alpha 在后**）合并为单张融合张量；② 将 MTP 草稿层作为第 41 层（`blk.40`，`block_count = 41`、`nextn_predict_layers = 1`）直接内嵌于主模型 Shard 1，且其 `eh_proj [4096, 2048]` 拼接了 token embedding 与分组 HyperConnections 隐状态；③ 在 `50–64 GiB` 主机内存且零 Swap 的受限环境（如 Colab Tesla T4 `15 GB` VRAM + `50 GiB` RAM）下，启动期若盲目预缺页 `20.27 GiB` PLE Engram 会从 SSD 扫描整表并击穿主机页缓存，且默认挂载内置 `nextn` MTP 会挤占本就紧张的 15 GB 显存热专家槽位。
- **决策**：
  1. **零拷贝行切片兼容上游融合与非融合双布局（`crates/tm-models/src/qwen4exp.rs`）**：
     - 在 `Qwen4ExpConfig` 增加 `nextn_predict_layers` 与 `recurrent_layers: Vec<bool>`，主干层数固定为 `n_layers = block_count - nextn_predict_layers`（`41 - 1 = 40`），并抽离 `Qwen4ExpModel::load_extra_block` 供按需加载 `blk.{n_layers}`。
     - 新增零拷贝行切片辅助 `load_merged_or_pair` 并升级 `load_hc_weights`，透明适配 `hc_{attn,ffn}_down_inject.weight`、`attn_qkv_gate.weight` 与 `ssm_beta_alpha.weight`（严格保持 beta 在前、alpha 在后），同时 100% 保留既有分离张量模型的向后兼容。
  2. **多 GiB PLE Engram `16 GiB` 主机内存余量守卫（`crates/tm-cuda/src/qwen4exp_runner.rs`）**：
     - 当 PLE 权重 `≥ 4 GiB` 时，仅在主机可用物理内存扣除 PLE 体积后仍保留至少 `16 GiB` 安全余量时才执行启动预缺页；否则保持 `mmap` 零拷贝按需缺页，配合 `32,768` 槽 `ple_cache` 行缓存与逐层 `POSIX_FADV_DONTNEED`，杜绝 `50–64 GiB` 宿主启动抖动与 OOM。
  3. **内置 `blk.40.nextn` MTP 按需挂载与 `512 MiB` 显存裕度预留（`qwen4exp_runner.rs`、`crates/tm-cuda/src/lib.rs`、`crates/tm-cli/src/main.rs`）**：
     - 仅在显式启用 `--spec mtp` 时调用 `try_attach_builtin_nextn` -> `attach_upstream_nextn_mtp`（启用 `norm_hid_grouped = true` 走 `qwen4exp_hc_rms_norm_f32`、按行零拷贝拆分 `eh_proj` 为 `fc_emb` + `fc_hid`、支持 MTP MoE 自动卸载到 `DEVICEMAP` 与 `fadvise`），确保 `--spec off` Pure 模式零额外显存/内存开销；
     - 当 `cfg.nextn_predict_layers >= 1` 时，将 `sibling_mtp_reserve` 从 `224 MiB` 提升至 `512 MiB`，避免 15 GB 显卡在 `--spec mtp` 下因 `cuGraphInstantiateWithFlags` 显存余量不足而 OOM。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB`（`sm_75`，`50 GiB` 0-Swap RAM）实测验证（2026-12-04，详见 `docs/research/25-qwen4-35b-a3b-q8-t4-9engines-comparison.md` 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-9engines-comparison.json`）**：
    - **0-ULP 与 Live CUDA 门禁全绿**：本地 `qwen4exp_upstream_33626_fused_layout_matches_unfused_0_ulp` 4-token 逐位 `0-ULP` 一致；T4 实机 `parity_cuda_l3_qwen4exp_adr043_upstream_fused_and_nextn_mtp` + `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` **`2/2` 全绿（`10.68 s`）**；真实 `59.99 GB` 模型四负载 3 轮贪心哈希 100% 一致，且 `p_code` 前 `34+` token 与 `llama.cpp b12973` 完全一致。
    - **10 大推理框架（含 `Strata v0.2.25`）同机实测全面领先**：`tinymodel --cuda` Pure 依托 `~88/256` 动态热专家 VRAM 缓存 + 互补 `DEVICEMAP` + `aux_stream` 重叠 + 零拷贝 Engram，四负载中位数达 **`216.22 / 77.21 / 86.97 / 79.07 tok/s`（Prefill）** 与 **`30.24 / 30.02 / 30.09 / 30.65 tok/s`（Decode，r3 峰值 `32.70 tok/s` / `118.04 GB/s`）**，全面领先手动最优调优的 `llama.cpp b12973 -ncmoe 27`（`115.13 / 23.03–29.50 pp`，`19.19–19.41 tg`）达 **`1.88×–3.35×`（Prefill）** 与 **`1.56×–1.58×`（Decode）**（领先 `-fit on` `1.95×–3.52×` / `1.63×–1.71×`），同时主机 RSS 仅 **`24.56 GiB`（比 `llama.cpp` 省 `11.41 GiB` / `-31.7%`）**、能效 **`0.68 tok/J`（`1.57×–1.76×`）**；`tinymodel MTP (k=1)` 仍领先 `llama.cpp MTP (-ncmoe 30)` **`1.58×–1.92×` Decode** 与 **`2.09×–3.56×` Prefill**；官方最新 **`Strata v0.2.25`（`0.1.73` CUDA 13，含原生 `sm_75` SASS）**实机被 `strata launch` `rc=5`（仅发布 `--geometry=flash_next` 48L/2560d，无 `strata-q4-lite`）、`iq_pack.py` `UnknownPreTokenizer('qwen4')`（`rc=1`）及非融合 `.pack` / 50 GiB 锁页约束拦截；其余 7 框架（`Ollama`、`Unsloth Python`、`LiteRT-LM`、`vLLM`、`SGLang`、`TokenSpeed`、`MLX-VLM`）均在 T4 实机探针中因多片 GGUF 导入、`sm_75` 硬件代差、`≥24–80 GB` 显存门槛或平台独占而被阻塞。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`）**：全部 CUDA 显卡直接原生加载上游 `unsloth/Qwen4-35B-A3B-GGUF` 与内置 `blk.40` MTP；15–32 GB 卡默认推荐 `--spec off`（Pure）最大化热专家槽位，80 GB+ 全显存卡可零卸载启用 `--spec mtp` 兑现 `77%+` 草稿接受率红利。
    - **Apple M4（16GB，macOS）**：`16 GB` 统一内存无法常驻 `59.99 GB` `Q8_0`，`tm-metal` 零改动无回归；`64 GB+` M3/M4 Max 可共享 `tm-models` 上游融合张量零拷贝解析。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧 `8–32 GB` 内存不以 `60 GB` `Q8_0` 为主目标；`tm-models` 零拷贝行切片为纯安全 Rust（`#![forbid(unsafe_code)]`），端侧二进制体积、零拷贝 `mmap` 与功耗零回退。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，`micro` 纯静态 ELF `≤ 2 MiB` 与生成路径零堆分配不变。

## ADR-044：`Qwen4-35B-A3B Q8_0`（`qwen4exp`）节点级 `nsys` 驱动的 `P0 + P1` 深度优化与 Turing `sm_75` 共驻并发调度（2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：`ADR-043` 使 `tinymodel --cuda` Pure 在 Colab **NVIDIA Tesla T4 15GB（`sm_75`，`50 GiB` 0-Swap RAM）** 上以 `1.56×–3.35×` 全面领先 `llama.cpp b12973 -ncmoe 27`，但在节点级 `nsys profile --trace=cuda --cuda-graph-trace=node` 剖析中暴露出五处可无损消除的瓶颈：① `mmvq_q8_0_q8_1` 对 `output.weight`（`248,320 × 2048`）误走 `coop_4w` 引发 `248,320`-CTA 屏障风暴（单步 `3.73 ms`，仅用到 T4 带宽的 `45%`）；② 上游 `#33626` 融合张量（`hc_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`）在 CUDA 端被拆成多次发射，令单步 `mmvq_q8_0` 高达 `397` 次；③ Pure 模式（`--spec off`）仍为未启用的 MTP 预留显存且无 profile 时盲选前 `0..cache_slots` 专家，令 `moe_stage_decode_misses` 占 `19.5%`；④ Prefill 阶段 `moe_stage_miss_wave`（`24.5%`）在 `main_stream` 与 `wmma_moe_grouped_filtered_f32`（`11.6%`）完全串行，且 `wmma` 庞大的 FP16 SMEM 独占 T4 的 40 个 SM 阻碍线程驱动零拷贝波次在 `aux_stream` 上共驻并发；⑤ `moe_indexed_*` 缺少 `__ldg` 只读缓存修饰与高行数 `NR=2` 复用。
- **决策**：
  1. **`mmvq_q8_0_q8_1` 黄金分界线 `rows ≤ 16384`（`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`）**：
     - 将 `Q8_0` 的 `coop_4w`（4-warp/行）条件精确约束为 `n_tok == 1 && cols >= 1024 && (rows <= 16384 || cols >= 8192)`：保持全部 `2048..12288` 行层内投影的高速 `4-warp` 合并访存，同时令 `output.weight`（`248,320 > 16384`）切换为 `1-warp/row`（CTA 数从 `248,320` 压降 `4×` 至 `62,080`，`output.weight` 延迟直降 `-414 µs/tok`）。
  2. **上游 `#33626` 融合单次发射与 `0-ULP` `gdn_dual_ba_q8_0_gates_step_f32`（`cuda_ops.cu`、`kernels.rs`、`qwen4exp_runner.rs`）**：
     - 对物理连续的 `hc_down_inject`、`wqkv_z`、`wqkv_all` 合并为单次线性投影发射，并新增 `gdn_dual_ba_q8_0_gates_step_f32` 单核融合 30 层 GDN 的 `w_alpha`/`w_beta` `Q8_0 × Q8_1` 投影与 softplus/sigmoid 门控（每步 `90 → 30` 次发射，`0-ULP` 逐位一致），整体将 `mmvq_q8_0_q8_1` 发射次数压缩 **`-47.8%`**（`58,004 → 30,264`）、`mmvq_float_f32` 压缩 **`-44.2%`**（`16,500 → 9,200`）。
  3. **Pure 模式显存回收 + 路由器 L2 静态优先级排名 + `moe_indexed` 分化调优（`qwen4exp_runner.rs`、`llama_runner.rs`、`tm-cli/src/main.rs`、`cuda_ops.cu`）**：
     - `Qwen4ExpCudaRunner::from_model` 显式接收 `want_spec: bool`，Pure 模式释放 MTP 预留池（使用 `608 MiB` 图实例化保护垫防止 2 MiB slab 碎片 OOM），每层额外回收 `+4` 个常驻热专家槽位；无 profile 时按 `gate_inp`（路由权重）行 L2 范数降序做静态热专家初选，配合 Prefill `max_swaps = 20, hyst = 16` 晋升策略，将 `moe_stage_decode_misses` 总耗时压降 **`-25.3%`**（中位数 **`-42.9%`**）；
     - 经实机 `nsys` 消融验证：`moe_indexed_dual_gu_act_impl`（`n_ff_exp = 512`）保持 `NR=1 + __ldg`（避免 `NR=2` 将 Grid.x 砍半引发 `sm_75` 占用率劣化 `+250.6 ms`），而 `moe_indexed_gemv_q8_1_impl`（`down_exps`, `rows = 2048`）启用 `NR=2 + __ldg`。
  4. **小 SMEM 自适应 `tile_n=8/16` 原生 INT8 `dp4a` `mmq_moe_grouped_q8_0_q8_1_f32` + 零额外显存 `2 × 32` 乒乓 `aux_stream` 波次暂存（`cuda_ops.cu`、`kernels.rs`、`driver.rs`、`llama_runner.rs`）**：
     - 将既有 `64`-槽 `prefill_stage` 零开销对半切分为 `2 × 32` 乒乓双缓冲，搭配 `CudaEvent`（`stage_ready[2]` / `compute_done[2]`）与 `aux_stream` 异步重叠 `moe_stage_miss_wave` 与计算；
     - 新增 `__launch_bounds__(128, 4)`、`~9 KiB` SMEM 的 `mmq_moe_grouped_q8_0_q8_1_f32` 与自适应 `moe_build_expert_buckets_tiled_u32`（`n_tok < 128` 选 `tile_n = 8`，`≥ 128` 选 `tile_n = 16`）：相比独占 SMEM 的 FP16 `wmma_moe_grouped`，极小 SMEM 允许线程驱动的 `aux_stream` `moe_stage_miss_wave` 在 Turing 40 个 SM 上真正共驻并发，端到端 `bench512` 预填充净胜 `+25 tok/s`。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB`（`sm_75`，`50 GiB` 0-Swap RAM）三轮消融与验收实测（2026-12-04，详见 `docs/research/26-qwen4-35b-a3b-t4-optimization-roadmap.md` §5 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr044-ab.json`）**：
    - **全栈对齐门禁全绿**：`sm_75` PTX/cubin 全部新增核 `0` 寄存器溢出；T4 真机 `parity_cuda_l1_adr044_qwen4exp_p0_p1_kernels`（`1-warp/row` `16640×2048`、`coop_4w` `2048×2048` & `260×8192`、`gdn_dual_ba`、`moe_indexed` 及 `3` 波乒乓 `mmq_moe_grouped` 均通过 `0-ULP` 与 `7.45e-7–1.32e-5` FP64 精度校验）与 `2/2` `parity_cuda_l3_qwen4exp` 全部通过（`3/3`）。
    - **同机 4 负载 × 3 轮 A/B 实测全面刷新纪录**：
      - `bench512`（488t）：Prefill 从 `216.22 / 219.18` 提至 **`249.84 / 256.80 tok/s`（`+15.5% / +17.2%`，领先 `llama.cpp -ncmoe 27` `2.23×`）**；Decode 从 `30.24 / 30.24` 提至 **`32.28 / 32.39 tok/s`（`+6.7% / +7.1%`，领先 `1.69×`）**；
      - 短提示 `p_code` / `p_math` / `p_json`：Prefill 提至 **`82.30 / 88.96`**、**`92.65 / 100.58`**、**`86.40 / 90.44 tok/s`（`+6.5%–9.3%`，最高领先 `llama.cpp` `3.86×`）**；稳态 `r3` Decode 提至 **`31.93 / 34.14 / 32.73 tok/s`**（`p_math` 中位数 `+5.8%`、峰值达 `1.77×` `llama.cpp`）；
      - 内存与能效：峰值 VRAM `14,881 MiB`（`0` OOM），峰值 Host RSS 从 `24.56` 再降至 **`23.17 GiB`（`-1.39 GiB`，比 `llama.cpp` 省 `12.80 GiB` / `-35.6%`）**，平均功耗从 `44.54 W` 降至 **`39.89 W`（能效跃升至 `0.81 tok/J` = `2.13×` `llama.cpp`）**；MTP 冒烟 `14,687 MiB` 零 OOM（`p_code_mtp_r2`: `82.60 pp / 30.49 tg`）。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`）**：全系 `sm_75+` 显卡自动继承 `output.weight` 去屏障风暴、融合 GDN 门控、`NR=2` `down_exps`、路由器静态热排名与 `2 × 32` 乒乓并发分组 MoE 预填充；T4 15GB 已落地验收，`L4/4090` 与 `80 GB+` 卡在 `Q8_0` 大 MoE 上同样直接受益。
    - **Apple M4（16GB，macOS）**：改动严格限定于 `tm-cuda` 与 `tm-cli` CUDA 传参，`tm-metal` 零改动无回归，`12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 保持不变。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积、零拷贝 `mmap` 与 `<5 W` / `6.5–9.5 W` 功耗包络零回归；`coop_4w` 行数分界与小 SMEM 并发共驻原则可直接复用至后续 Vulkan Subgroup 优化。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 交叉构建零受影响，`micro` 纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-045：单块连续 `DEVICEMAP` Arena 单遍顺序分流 `pread64` 加载与缺失感知自适应投机门控（`P2-1 + P2-2`，2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：`ADR-044` 在 Colab Tesla T4 15GB 上将 `Qwen4-35B-A3B Q8_0` 推理吞吐推至 `256.80 tok/s` Prefill / `34.14 tok/s` 峰值 Decode 后，仍残留两项可工程化解决的系统级痛点：① `40` 层稀疏 MoE 加载时逐子张量执行 `120` 次串行 `cuMemHostAlloc(DEVICEMAP)` IOMMU 锁页、`120` 次单线程 `Vec<u8>` 堆拷贝（`~11.5 GiB` 可分页中转）与约 `933` 万次 `4 KiB` `mmap` 用户页表缺页，且引入 `ADR-044` 路由器 L2 范数重排后，若按重排索引分两遍随机 `pread64` 会将云盘带宽从 `221.3 MiB/s` 顺序读劣化至 `186.7 MiB/s` 随机读（`193.03 s`）；② 15–24 GB 混合卸载卡上 `SpecController` 沿用全显存稠密模型先验（`14%` 验证开销），导致 `--spec auto` 在低接受率负载上过度探测拖慢解码，且外部/内置 MTP 层若未强制零显存专家槽与合理双图共存裕度会挤占主干 GDDR6 或在 `cuGraphInstantiateWithFlags` 处 OOM。
- **决策**：
  1. **单块连续 `CudaHostMappedArena` 与零堆分配单遍升序分流加载（`crates/tm-cuda/src/driver.rs`、`crates/tm-cuda/src/llama_runner.rs`、`crates/tm-cuda/src/qwen4exp_runner.rs`）**：
     - 新增 `CudaHostMappedArena`（整模型冷专家池仅执行 **1 次** `cuMemHostAlloc(DEVICEMAP)` + **1 次** `cuMemFreeHost`），`CudaBuffer` 持有 `Option<Arc<CudaHostMappedArena>>` 256B 对齐原子子切片（`Drop` 仅在最后一个 `Arc` 释放时回收整块 Arena）；新增免零填充 `alloc_pinned_uninit` 供复用 `CudaPinnedBuffer`（`~105 MiB`）执行真异步 PCIe DMA；
     - 在 `upload_moe_experts_and_cache` 中提前构造 `slot_of_exp_host` 双射路由表，新增 `load_compact_moe_proj_single_pass`：将 `0..ne` 拆为 `≤ 4` 个连续升序条带并由持久化 `ThreadPool` 并行以严格升序偏移 `e = e_start..e_end` 执行 `pread64`（`FileExt::read_exact_at`），**单遍顺序读盘**同时把热专家分流写入 `CudaPinnedBuffer`（随即 `copy_from_pinned_async` 上传 GDDR6）、冷专家分流写入 `CudaHostMappedArena`，彻底消除两遍随机寻道、阻塞式 `POSIX_FADV_WILLNEED`、`9.33M` 次 `mmap` PTE 缺页与 `11.5 GiB` 临时 `Vec<u8>` 分配。
  2. **零挤占 `DEVICEMAP` MTP 与缺失感知自适应 `SpecController`（`qwen4exp_runner.rs`、`crates/tm-runtime/src/spec.rs`、`crates/tm-cli/src/main.rs`）**：
     - 在 `attach_upstream_nextn_mtp` 与 `attach_mtp_gguf` 中，当主干存在 `host_offloaded_moe_layers > 0` 时强制 MTP 稀疏专家 `100%` 驻留单块 `DEVICEMAP`（`cache_slots = 0`），同时融合 MTP 的 `wqkv_all` / `idx_qk_proj`（`-4` 次发射/草稿步），并在卸载卡将 `sibling_mtp_reserve` 精确设为 `480 MiB` 以保证 `decode_graphs` + `verify_graphs` 双图共存零 OOM；
     - 在 `tm-runtime/src/spec.rs` 新增 `SpecController::new_with_offload(max_draft, offloaded_moe)`（`SpecController::new` 保持 100% 向后兼容）：卸载 MoE 模式下启用真实 PCIe 先验（`ema_mtp_overhead_per_tok = 0.58`、`ema_mtp_draft_ratio = 0.14`、`probe_interval = 48`），`SpecMode::Auto` 仅以 `k=1` 探测 `2` 步（且在 `tm-cli` 中跳过首步图捕获耗时污染）即在净收益 `< 5%` 时自动熔断回退至纯 `CudaGraph`；`tm-cli` 在全显存卡（`host_offloaded_moe_layers == 0`）上 `--spec auto` 自动挂载内置 `blk.40.nextn` MTP，而在 15–24 GB 卸载卡上无 `--mtp` 时自动走零 MTP 权重 `SuffixDrafter`。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB`（`sm_75`，`50 GiB` 0-Swap RAM，`221.3 MiB/s` `pd-standard` 云盘）实测验收（2026-12-04，详见 `docs/research/26-qwen4-35b-a3b-t4-optimization-roadmap.md` §6 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr045-p2.json`）**：
    - **全栈对齐门禁全绿**：T4 真机 `parity_cuda_l1_adr045_arena_pread_and_offload_spec`（`0.52 s`，单块 Arena + `pread64` + 复用 `CudaPinnedBuffer` 相对旧版 `mmap` 解码与预填充均为 **`0-ULP` 逐位一致**，36 子张量 RAM-cached 实测 `1.88 vs 1.78 GiB/s`）+ `2/2` `parity_cuda_l3_qwen4exp`（`9.61 s`）+ `tm-runtime` `spec_controller` 单测全绿。
    - **冷加载跑满云盘物理上限**：`59.99 GB` `Q8_0` 驱逐页缓存冷加载从 `ADR-045` v1 双遍乱序的 `193.03 s` 压降至 **`147.20 s`（`-45.83 s` / `1.31×`）**，并快于无热排序的 `ADR-043`（`160.31 s`，`-13.11 s` / `1.09×`），等效 `247.7 MiB/s` 跑满 Colab 云盘硬件上限；外挂 `2.01 GB` MTP 总加载仅 `158.57 s`（增量 `11.37 s`）；在本地 PCIe Gen4 NVMe 主机（`3.5–7.0 GB/s`）上可消除云盘瓶颈直接释放多 GB/s 加载能力。
    - **自适应投机零 OOM 验证**：`--spec auto`（无 MTP）峰值 `14,763 MiB` 零 OOM（`p_json_auto_r2 = 30.35 tok/s` 哈希 100% 一致）；`--mtp --spec auto/mtp` 双图共存稳定 `14,687 MiB` 零 OOM，`auto` 仅探测 `4` 次即触发 `48` 步冷却（`96.9%` 步回归纯 `CudaGraph`），`pp` 达 `81.60 / 86.58 tok/s`（快于强制 `mtp` `77.29 / 83.43`）。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`）**：全系 CUDA 显卡直接受益于单块 `DEVICEMAP` Arena、单遍升序 `pread64` 与自适应 `SpecController`；15–24 GB 卡 `--spec auto` 零 OOM 自动熔断，80 GB+ 全显存卡 `--spec auto` 自动启用内置 `blk.40.nextn` MTP。
    - **Apple M4（16GB，macOS）**：`tm-runtime` 为纯安全 Rust、`tm-metal` 零改动无回归，`12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积、`mmap` 零拷贝与 `<5 W` / `6.5–9.5 W` 功耗包络零回退。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，`micro` 纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-048：真三级异构存储（`VRAM + DRAM DEVICEMAP + DISK O_DIRECT`）零 Swap 稀疏 MoE 调度与 SLRU 动态晋升（2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：在仅配 `15 GB` VRAM 与 `12.67 GiB` 主机 RAM（`SwapTotal = 0 B`）的标准 Colab Tesla T4 等低内存主机上运行 `59.993 GB`（`55.873 GiB`）`Qwen4-35B-A3B Q8_0` 时，模型总量是 `VRAM + DRAM` 之和（`27.67 GiB`）的 `2.02×`，仅 40 层 MoE 专家即占 `31.875 GiB`；原有两级 `VRAM + DRAM DEVICEMAP`（`ADR-045`/`ADR-046`）需 `20.42 GiB` 锁页主机内存直接触发 `CUDA_ERROR_OUT_OF_MEMORY`，而普通 CPU `mmap` 则在 `12.67 GiB` 内存下剧烈页缓存抖动跌至 `0.43 tok/s`。必须在**全程零 Swap**约束下打通 `VRAM / DRAM / DISK` 真三级存储协同。
- **决策**：
  1. **三态统一路由编码与双 PTX 零溢出内核保护（`cuda_ops.cu`、`build.rs`）**：
     - 保持 `slot_of_exp[e]` 单数组零扩容编码：`>= 0` 为 Tier-1 VRAM，`-host_slots ..= -1` 为 Tier-2 DRAM `DEVICEMAP`，`< -host_slots`（`-1 - host_slots - e`）为 Tier-3 DISK `O_DIRECT`；
     - 收紧 `moe_cache_tick_decide` 仅在 `Tier-1 <-> Tier-2` 间执行 GPU 交换，永不触碰 Tier-3 磁盘专家；扩展 `moe_stage_decode_misses` 通过 `part_mask` 高位解析 `host_lim` 以跳过 `host_slots == 0` 与预装填 Tier-3 槽位；修复 `build.rs` 预编译 `cuda_ops_sm80.ptx` 回退路径；`compute_75`/`compute_80` 双 PTX 均保持 `0` 寄存器溢出。
  2. **4096B 页对齐零反弹 `O_DIRECT` 与单遍加载（`tm-gguf/src/lib.rs`、`tm-cuda/src/driver.rs`、`llama_runner.rs`）**：
     - `DirectTensorReader::read_exact_uncached` 对 4096B 对齐的偏移、目标指针与长度启用零反弹直读路径；`CudaHostMappedArena` 保证所有子分配 4096B 对齐（恰好匹配 `Q8_0` 单专家 `1,114,112 B = 272 × 4096 B`）；
     - 新增 `plan_moe_host_dram_slots`（支持 `TM_CUDA_MOE_RAM_MIB` 与自动 `/proc/meminfo` + cgroup v2 `1.5–2.5 GiB` 安全水位守护），`load_compact_moe_proj_single_pass` 单遍升序 `O_DIRECT` 仅载入 `Tier-1 + Tier-2` 专家，跳过 Tier-3 冷专家且不产生任何 OS 页缓存。
  3. **零堆分配 `Tier3SharedIo`、SLRU 试用环动态晋升与 `DiskTokenEmbd` / `ple_direct`（`llama_runner.rs`、`qwen4exp_runner.rs`、`tm-cli`）**：
     - `Tier3SharedIo` 以固定栈数组（零生成路径堆分配）驱动 `QD ≤ 6` 并发合并 `O_DIRECT` 读取；Decode 缺失采用 SLRU 试用环淘汰 Tier-2 非活跃冷槽（只读 GGUF 零回写 I/O），Prefill 采用频率门控预热晋升 + `≤ 32` 专家波次合并流式读取；受 `TM_CUDA_MOE_TIER3_PROMOTE` 控制，且 `disk_offloaded_moe_layers == 0` 时完整保留既有 `CudaGraphExec` 路径零回归；
     - 在 Tier-3 激活时自动启用 `DiskTokenEmbd`（`4,096` 槽行缓存 + `O_DIRECT`，释放 `515.3 MiB` 宿主内存换取 `+4` 专家/层）与 Shard 2 PLE `O_DIRECT` 直读。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB + 12.67 GiB RAM（0 Swap）` 实测验收（2026-12-04，详见 `docs/research/28-qwen4-35b-a3b-q8-t4-12gb-3tier-storage.md` 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-12gb-3tier.json`）**：
    - **全栈 `0-ULP` 与零 Swap 验收**：实机 Tesla T4（`TMPDIR=/content/work` 真 `O_DIRECT`）通过 `parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect`（All-VRAM / 2-Tier / 3-Tier SLRU / VRAM+Disk `RAM=0` 四模式 `pp24` + 12 步 Decode + `mid6` 全 `0-ULP`）及 `2/2` `parity_cuda_l3_qwen4exp` 回归；11 组 59.99 GB 实测全程 `SwapTotal = 0 B / SwapUsed = 0 B`、`aborted_low_mem = false`，`RAM=2/4/6/9.03 GiB` 与 `PROMOTE=0` 共 45 轮 128-token 贪心哈希 **100% 逐位一致**；
    - **性能与消融结论**：`auto` 自动排布 `86 VRAM (10.81 GiB) + 72 DRAM (9.03 GiB) + 96 DISK (12.03 GiB)`，最低 `MemAvailable 1.84 GiB`，冷加载 **`116.40 s`**（快于 `50 GiB` 两级 `147.20 s` `-30.8 s`），收敛 Decode 达 **`p_code 18.41 tok/s`（`F16-KV`）/ `16.35`（`Q8_0-KV`）、`p_math 17.05 tok/s`（`0.49 tok/J`）、`p_json 8.13`、`bench512 7.73 tok/s`（`pp 25.43`）**，较同机 2T CPU `mmap`（`0.43 tok/s`）提速 **`38.0×–42.8×`**；SLRU 动态晋升较静态三级（`PROMOTE=0` `0.72–1.37 tok/s`）提速 **`10.5×–17.2×`**、磁盘读量降 **`13.1×–43.4×`**（缺失降 `29.4×–70.8×`，命中率最高 **`99.66%`**）；`TM_CUDA_MOE_RAM_MIB=0` 仅用 **`0.13 GiB` 私有脏内存**即可运行 `59.99 GB Q8_0`，`2 GiB` 即提速 `5.1×–6.3×`，`6/9 GiB` 呈现清晰工作集相变拐点。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB + 12.67 GiB` 实测；兼顾 L4/4090/A100/Blackwell）**：低内存宿主机直接解锁超大 `Q8_0` MoE 零 Swap 高速运行，大内存主机 `disk_offloaded_moe_layers == 0` 零开销零回退；搭配本机 NVMe SSD（`3.5–7 GB/s`）将进一步放大冷启动与长提示吞吐。
    - **Apple M4（`16 GB` macOS）**：`tm-metal` 完全隔离无回归，SLRU + 零反弹直读范式可直接指导后续 Metal + NVMe 三级 MoE 扩展。
    - **Google Pixel 8（Tensor G3，`8 GB` Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积与现有性能/功耗（Pixel 8 `<5 W`、RK3588 `6.5–9.5 W`）零回退；`tm-gguf` 新增的 4096B 零反弹 `O_DIRECT` 快速路径在 UFS 4.0（Pixel 8）与 PCIe 3.0 NVMe（RK3588 `3.2 GB/s`）上可直接赋能端侧低内存大 MoE 零页缓存流式读取。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，保持 `≤ 2 MiB` 纯静态 ELF、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-046：跨后端 `#33626` 单次派发与 `UD-Q4_K_XL` / `--kv-type q8_0` 甜点档全栈内核优化（`P3-1 + P3-2`，2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：完成 `ADR-044`（`P0+P1`）与 `ADR-045`（`P2`）后，路线图最后阶段 `P3` 聚焦两类跨平台与量化档位瓶颈：① CPU 跨平台前向（`tm-models/src/qwen4exp.rs`）仍将上游 `#33626` 融合张量拆为两次 `matvec_f32`，每 token 多出 `140` 次输入激活量化与 `ThreadPool` 双屏障唤醒；② 扫描 `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`（`36.24 GB`）暴露四处 CUDA 瓶颈与边界缺陷：`Q6_K`/`Q5_K`/`Q4_K` `output.weight`（`248,320` 行）仍触发 `coop_4w` 屏障风暴、`moe_indexed_gemv_q8_1` 的 `NR=2` 与 `mmq_moe_grouped` 仅支持 `Q8_0`（导致 K-quant 预填充回落大 SMEM FP16 `wmma` 阻塞 `aux_stream`）、`--kv-type q8_0` 在 QSA 层回落 5 核拆分与单 CTA 16-head 注意力、以及 `cuMemAlloc` 2 MiB 物理页对齐未被计入 `total_state_bytes` 导致紧边界卡 `--kv-type q8_0` 触发 5 MiB OOM。
- **决策**：
  1. **跨后端 `#33626` 单次派发（`crates/tm-models/src/qwen4exp.rs`，100% safe Rust `#![forbid(unsafe_code)]`）**：
     - 保留零拷贝 `down_inject`、`wqkv_gate`、`w_beta_alpha` 可选融合视图，在 `Qwen4ExpState` 加载期预分配连续输出切片（`hc_lo` 扩容至 `hc_lr + hc`、`qkv_buf` 扩容至 `conv_dim + d_inner`、新增 `ba_buf` 长度 `2 * hv`），无活跃 LoRA 时以单次 `matvec_f32` 完成融合投影（每 token 省 `140` 次量化与线程池屏障，零堆分配、`0-ULP` 逐位一致）。
  2. **K-quant `MMVQ`/`MoE` 与 `Q8_0-KV` CUDA 内核全栈补齐（`crates/tm-cuda/kernels/cuda_ops.cu`、`kernels.rs`、`llama_runner.rs`、`qwen4exp_runner.rs`）**：
     - 为全部 K-quant 与低比特 `mmvq_*_q8_1` 加上 `(rows <= 16384 || cols >= 8192)` 守卫与 `<1>` 单 token 模板分支；
     - 在 `moe_indexed_gemv_q8_1{_staged}` 新增 `DTYPE_Q6_K`/`Q5_K`/`Q4_K` `NR=2 + __ldg` 双行寄存器复用，并在 `moe_indexed_dual_gu_act` `Q4_K`/`Q5_K` 分支加 `__ldg`；
     - 新增 `mmq_moe_grouped_kquant_q8_1_f32`（`BM = 8`、`4.74 KiB` SMEM、`__launch_bounds__(128, 4)`、自适应 `tile_n = 8 / 16`、`0` 溢出），支持 `{Q8_0, Q4_K, Q5_K, Q6_K}` 混合层统一走原生 INT8 `dp4a` 分组预填充 + `2 × 32` 乒乓 `aux_stream` 并发共驻；
     - 新增 `qwen4exp_qsa_prep_qkv_q8_0_f32`（5 合 1 消除 `+40` 次发射/tok、`0-ULP` 对齐 `write_kv_cache_q8_0`）与 `qwen4exp_qsa_sparse_attn_q8_0_split_kv`（`8-Split` 128 CTA 铺满 T4 40 SM + `__ldg` 复用 `merge_f32`），并在 `qwen4exp_runner.rs` 对 `≥ 2 MiB` 单个 `kv_layer_bytes` 按 `2 MiB` 向上对齐计入显存预算；双 PTX（`compute_75`/`compute_80`）全部新增核 `0` 寄存器溢出。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB`（`sm_75`，`50 GiB` 0-Swap RAM）实测验收（2026-12-04，详见 `docs/research/26-qwen4-35b-a3b-t4-optimization-roadmap.md` §7 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json`）**：
    - **全栈门禁全绿**：`tm-models` `qwen4exp` release 与 `TM_FORCE_ISA=generic` `2/2` 全绿（`1T/4T`、`F32/Q8_0`、`F16/Q8_0-KV` 均 `0-ULP`，4T `Q8_0` 提速 **`1.18×`**）；Colab T4 `parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels`（`0.61 s`，`mmvq_q{4,5,6}_k`、`NR=2`、`mmq_moe_grouped_kquant` 乒乓波次、`qsa_prep_qkv_q8_0`、`8-Split Q8_0 KV` 均通过 `0-ULP` 与 `9.69e-8–6.03e-5` 精度校验）+ `2/2` `parity_cuda_l3_qwen4exp`（`9.92 s`）全部通过（`3/3`）。
    - **`UD-Q4_K_XL`（`36.24 GB`）同机全面大胜 `llama.cpp b12973 CUDA`（`-ncmoe 19`，`-ncmoe 17/18` OOM）**：
      - Pure `F16-KV`：`bench512` **`280.22 / 289.68 pp`**（`1.14×`）、**`42.18 / 42.18 tg`**（**`1.59×`** `26.51`，冷首轮 `r1=39.55`）；短提示 `p_code`/`p_math`/`p_json` `pp` 达 **`127.98–146.95 tok/s`（`2.07×–2.46×`）**、`tg` 达 **`39.26–40.46 tok/s`（`1.50×–1.55×`）**；平均功耗 `40.05 W`，能效首次突破 **`1.05 tok/J`（`2.19×` `llama.cpp -ncmoe 19` `0.48 tok/J`）**；驱逐冷加载 `109.38 s`；峰值 VRAM `14,831 MiB`、`Private Dirty` 仅 **`9.35 GiB`**（`Q8_0-KV` RSS 仅 `18.96 GiB`，比 `llama.cpp` 省 **`5.10 GiB`**）；
      - `--mtp`（外挂 `2.01 GB` MTP，`14,665 MiB` 零 OOM）首次在 15 GB T4 兑现净正加速：`p_code`/`p_math`/`p_json` 稳态解码提至 **`42.13 / 43.70 / 43.46 tok/s`（`+4.1%` 至 `+9.0%` vs Pure，`1.60×–1.61×` `llama.cpp`）**；
      - `Q8_0` `--kv-type q8_0` 零 OOM（`14,881 MiB`）且反超 `ADR-044` `F16-KV`：`bench512 tg = 33.49 tok/s`（`+3.4%`，`0.84 tok/J` = `2.21×` `llama.cpp`）、`p_math tg = 34.32 tok/s` 刷新 `Q8_0` 纪录。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`）**：全系 `sm_75+` 显卡全面受益于 K-quant `1-warp/row`、`NR=2`、原生 `dp4a` 分组预填充与 `8-Split Q8_0 KV`；T4 15GB 以 `9.35 GiB` 私有脏内存实现 `42–43.7 tok/s` 与 `1.05 tok/J`，`L4/4090 24GB` 可近似全显存常驻 `UD-Q4_K_XL` 并满速跑 MTP。
    - **Apple M4（`16 GB` macOS / `64 GB+` M4 Max）**：`P3-1` `tm-models` CPU 单次派发直接提速 `qwen4exp`（4T `1.18×`，`0-ULP`），`tm-metal` 零改动无回归（`Gemma 4 E2B` `52.3 tok/s`，`12–22 W`）。
    - **Google Pixel 8（Tensor G3，Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，Linux SBC）**：`P3-1` 为纯安全 Rust 且预分配缓冲零堆分配，减少 `tm-cpu` 双屏障唤醒次数（利好 `32 GB` RK3588 运行 MoE，`6.5–9.5 W`），端侧构建完整隔离 `tm-cuda`，Pixel 8 `<5 W` / `1.47 GiB` RSS 零回归。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：Pi 5 同步受益于 `P3-1` CPU 单次派发，`micro` 构建完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-047：`Qwen4-35B-A3B Q8_0` Blackwell 全显存三阶段优化（`B-P0 → B-P2`：Split-K `MMQ`、Tensor Core 融合分组 MoE、图化链式 MTP 与 6 路 `0-ULP` 确定性，2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：在 `NVIDIA RTX PRO 6000 Blackwell Server Edition`（`96 GB` GDDR7 `1,792 GB/s`、`188 SMs`、`sm_120`）上完成 `Qwen4-35B-A3B Q8_0`（`59.99 GB`）十大推理框架同机对比与 `nsys` 节点剖析（`docs/research/27-qwen4-35b-a3b-q8-blackwell-comparison-and-roadmap.md`）后，定位到三类全显存瓶颈：① Prefill 阶段 `hc_down`/`hc_inject` 未融合且落入 `BM=128, BN=64` `mmq_q8_1_gemm_bn64_f32`（`p_code 49t` 仅发 `1–2` CTA 令 `99%` SM 空转），`mmq_moe_grouped_q8_0_q8_1_f32` 仍走标量 `dp4a` 且 `gate`/`up`/`SwiGLU+Q8_1` 分 3 核落地，F32 路由/索引头回落 8-CTA `wmma_gemm_mixed`；② `MTP k=2/3` 阶段 `mmvq_q8_0_q8_1` 仅对 `n_tok=1` 启用 `coop_4w`（既导致 `w=2..4` 窄矩阵 SM 欠饱和，又破坏 `w=1` 与 `w=2..4` 的浮点归约顺序确定性），同时 `encode_mtp_chunk` 未捕获 CUDA Graph、拒绝回放多 `cuStreamSynchronize` 且 `SpecController::record_mtp_verify` 在 `draft_ns==0` 时仍保留 `0.08*k` 双重成本计费；③ 纯解码阶段 `hc_combine` 与下层 `hc_rms_norm_quant_q8_1` 存在 `79` 对可零损失融合的胶水核。
- **决策**：
  1. **`B-P0` 全显存 Prefill 高占用 Tensor Core 与 `#33626` 全批次融合（`cuda_ops.cu`、`kernels.rs`、`llama_runner.rs`、`qwen4exp_runner.rs`）**：
     - 新增确定性块内 4-Warp Split-K INT8 Tensor Core GEMM `mmq_q8_1_gemm_bm32_bn16_k4_f32`（`BM=32, BN=16`、`10.75 KiB` SMEM、K 循环内仅 `__syncwarp()` 无 CTA 栅栏、尾声固定顺序 `((w0+w1)+w2)+w3` 零 `atomicAdd`、覆盖 `Q4_0/Q4_1/Q8_0/Q4_K/Q5_K`），在 `w.rows <= 512 || (n_tok > 32 && bn64_ctas * 2 < sm_count)` 时自动派发，兼顾 `p_code 49t` 满 SM 饱和与 `bench512` 宽矩阵 `BN=64` 高权重复用；
     - 在 `mmq_moe_grouped_q8_0_impl<8/16>`（`#if __CUDA_ARCH__ >= 800`）以直接寄存器加载的硬件 `mma.sync.aligned.m16n8k32.s8`（`0` 权重 SMEM、`4×` 更少累加寄存器）替代标量 `dp4a`，并新增全显存融合双门控核 `mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32`（单次读 `smem_xq` 直出 `SwiGLU -> BlockQ8_1` 到 `exp_xq`，消除 `560 MiB/pass` F32 往返与 `swiglu_quantize_q8_1_f32`）；
     - 新增 `qwen4exp_split_lo_inject_silu_quant_q8_1_f32` 与步长化 `qwen4exp_qsa_prep_qkv_{f16,q8_0}_f32` / `qwen4exp_qsa_idx_prep_pool_f32`（`idx_q_out` 写独立缓冲零写后读竞争），将 `hc_down_inject`、`wqkv_all`、`idx_qk_proj`、`hc_rms_norm_quant_q8_1` 与 `sigmoid_gate_mul_quantize_q8_1` 融合全部延伸至 `n_tok = 1..512`，并放宽 `small_row_float_2d` 覆盖 `w.rows <= 512` 欠饱和 F32 路由/索引投影（T4 `host_offloaded_moe_layers > 0` 显存预算零增加）。
  2. **`B-P1` 独立 `mmvq_q8_0_coop4w_q8_1`（`48` 寄存器）、全图捕获 `draft_graphs`/`rollback_graphs` 与 `SpecController` 修复（`cuda_ops.cu`、`kernels.rs`、`qwen4exp_runner.rs`、`crates/tm-runtime/src/spec.rs`）**：
     - 保持 `mmvq_q8_0_q8_1` 单 token `coop_4w` 精简（`384 B` SMEM、`0` 溢出），拆分独立多 token 4-warp 协作核 `mmvq_q8_0_coop4w_q8_1`（仅 **`48` 寄存器、`1,536 B` SMEM、`0` 溢出**，严格复刻 `s += partial[0] + partial[1] + partial[2]` 归约结合顺序），使 `n_tok = 1..4` 在 `rows <= 16384 || cols >= 8192` 下达成 **`0-ULP` 逐位一致**；
     - 扩展 `shexp_dual_q8_0_swiglu_step_f32` 支持 `blockIdx.y = tok`（`n_tok = 1..4`）；为 `CudaQwen4Mtp` 新增 `mtp_pos_buf` 与懒捕获 `draft_graphs[n_fix][dmax - 1]`（单次 `cuGraphLaunch` 覆盖修复+链式草稿全流程），为 `Qwen4ExpCudaRunner` 新增 `rollback_graphs[committed - 1]` 并删除 `verify_window_greedy` 末尾两处冗余 `ctx.synchronize()`；
     - 修正 `SpecController::record_mtp_verify` 在合并计时（`draft_ns == 0 && verify_ns > 0`）时将 `ema_mtp_draft_ratio` 置 `0.0`，消除双重成本计费。
  3. **`B-P2` 胶水融合与高 SM 波次均衡（`cuda_ops.cu`、`llama_runner.rs`、`qwen4exp_runner.rs`）**：
     - 新增 `0-ULP` `qwen4exp_hc_combine_rms_norm_quant_q8_1_f32` 融合层内及跨层（含 `hc_head`）`79` 对 `hc_combine + hc_rms_norm_quant_q8_1`；
     - 新增 `0-ULP` `moe_router_topk_quant_q8_1_f32`（用于 `n_tok >= 16` 预填充，解码保留早期 `aux_stream` 共享专家重叠）与 `moe_indexed_dual_gu_act_nr2_q8_0_f32`（当 `ceil(n_ff/8) * rows_slots >= 4 * sm_count` 即 `n_tok >= 2` 时启用，保持 `n_tok=1` `NR=1` 波次满载）；双 PTX（`compute_75`/`compute_80`）全部新增核 `0` 寄存器溢出。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA RTX PRO 6000 Blackwell 96GB`（`sm_120`）实测验收（2026-12-04，详见 `docs/research/27-qwen4-35b-a3b-q8-blackwell-comparison-and-roadmap.md` §7 与 `bench/results/rtx_pro_6000_blackwell/2026-12-04-qwen4-35b-a3b-q8-adr047-ab.json`）**：
    - **全栈门禁与 6 路端到端 128-token 确定性全绿**：`sm_120` `5/5` `parity_cuda`（`adr047` + `adr046` + `adr044` + `2/2 l3_qwen4exp`）与 `tm-runtime` 单测全部通过；真实 `59.99 GB` `Qwen4-35B-A3B Q8_0` 在 `pure_q8kv`、`mtp_builtin_k1/k2/k3`、`mtp_ext_k3`、`spec_auto_k3` **6 组模式**下全 4 负载 128-token 贪心哈希 **100% 逐位一致**（`bench512: 940049fda780794e`、`p_code: f531d353998ce6c1`、`p_math: 4d76aac33e0ab997`、`p_json: 54bd1ac287265a32` 与 `pure_f16kv` 7/7 一致）。
    - **5 轮受控 A/B 全面超越 `ADR-046+` 与 `llama.cpp b12973`**：
      - **Prefill（`pp`）**：`bench512 (437t)` `2,304.0 → 3,144.84 tok/s`（**`+36.5%`**）、`p_code (49t)` `401.3 → 912.52 tok/s`（**`2.27×`**）、`p_math (52t)` `421.4 → 944.13 tok/s`（**`2.24×`**）、`p_json (51t)` `886.1 → 1,666.96 tok/s`（**`1.88×`**）；`nsys` 实证 `bench512` 稠密 MMQ 总耗时 `178.8 → 92.5 ms`（`-48.3%`）、MoE 分组总耗时 `121.8 → 84.7 ms`（`-30.5%`）、`wmma_gemm_mixed` `17.9 → 2.8 ms`（`-84%`）。
      - **Pure Decode（`tg`）**：`Q8_0-KV` 达 **`181.77 / 185.90 / 185.90 / 185.17 tok/s`**（`F16-KV` `180.47 / 185.78 / 185.74 / 184.70 tok/s`），全 4 负载刷新 `ADR-046+`（`180.2–184.8`）并领先 `llama.cpp all_vram`（`175.9–179.9`）`+3.1%–+3.7%`；VRAM 保持 `37.1 GiB`、RSS `22.32 GiB`（省 `13.66 GiB`）。
      - **MTP 投机解码（`tg`，全 4 负载反超 `llama.cpp`）**：内置 `MTP k=1` 达 **`244.38 / 258.43 / 269.07 / 276.82 tok/s`**（较 `ADR-046+` `+10.4%..+20.8%`，领先 `llama.cpp mtp_k1` `+10.7%..+19.9%`、`1.19 tok/J`）；内置 `MTP k=2` 达 **`243.98 / 252.69 / 280.85 / 291.48 tok/s`**（`1,052.3 GB/s`、`1.23 tok/J`）；内置 `MTP k=3` 达 **`246.39 / 254.86 / 276.09 / 287.32 tok/s`**（较 `ADR-046+` 暴涨 **`+21.3% / +27.8% / +31.8% / +36.5%`**，全 4 负载领先 `llama.cpp mtp_k3` `204.1 / 218.1 / 266.2 / 254.0` **`+3.7%..+20.7%`**）；外挂 `MTP k=3` 峰值达 **`293.47 tok/s`（`1,059.5 GB/s`、`232.5 W`、`1.26 tok/J`）** 登顶十大框架；`--spec auto k=3` 消除误熔断达 `202.83 / 217.70 / 269.29 / 280.58 tok/s`（`221.7 W`、`1.27 tok/J`）；`nsys` 实证 `cuStreamSynchronize` 由 `391 → 150`（`-62%`）、`cuGraphLaunch = 130`。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`RTX PRO 6000 Blackwell 96GB` 实测；`Tesla T4 15GB`、`L4/4090 24GB`、`A100/H100 80GB`）**：全系 `sm_80+` 显卡同步受益于 `m16n8k32.s8` 分组 MoE、Split-K `bm32_bn16_k4`、图化 MTP 与 `hc_combine_rms_norm_quant` 融合；T4 `15GB`（`sm_75`，`host_offloaded_moe_layers > 0`）严格保持零显存增长、`0` 溢出与 `NR=1` / 早期 `aux_stream` 路径无回退，同时享有 `bm32_bn16_k4` 与 `hc_combine_rms_norm_quant` 免费提速。
    - **Apple M4（`16 GB` macOS / `64 GB+` M4 Max）**：CUDA 内核改动完整隔离在 `tm-cuda`，`tm-runtime` `SpecController` 修复纯安全 Rust 无回归，`12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变。
    - **Google Pixel 8（Tensor G3，`8 GB` Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）**：端侧编译完全隔离 `tm-cuda`，`SpecController` 消除合并计时双重扣费使端侧自适应投机门控更精确，Pixel 8 `<5 W` / `1.47 GiB` RSS 与 RK3588 `6.5–9.5 W` / 零堆分配不变。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，`micro` 纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-048：真三级异构存储（`VRAM + DRAM DEVICEMAP + DISK O_DIRECT`）零 Swap 稀疏 MoE 调度与 SLRU 动态晋升（2026-12-04）

- **状态**：Accepted（2026-12-04）
- **背景**：在仅配 `15 GB` VRAM 与 `12.67 GiB` 主机 RAM（`SwapTotal = 0 B`）的标准 Colab Tesla T4 等低内存主机上运行 `59.993 GB`（`55.873 GiB`）`Qwen4-35B-A3B Q8_0` 时，模型总量是 `VRAM + DRAM` 之和（`27.67 GiB`）的 `2.02×`，仅 40 层 MoE 专家即占 `31.875 GiB`；原有两级 `VRAM + DRAM DEVICEMAP`（`ADR-045`/`ADR-046`）需 `20.42 GiB` 锁页主机内存直接触发 `CUDA_ERROR_OUT_OF_MEMORY`，而普通 CPU `mmap` 则在 `12.67 GiB` 内存下剧烈页缓存抖动跌至 `0.43 tok/s`。必须在**全程零 Swap**约束下打通 `VRAM / DRAM / DISK` 真三级存储协同。
- **决策**：
  1. **三态统一路由编码与双 PTX 零溢出内核保护（`cuda_ops.cu`、`build.rs`）**：
     - 保持 `slot_of_exp[e]` 单数组零扩容编码：`>= 0` 为 Tier-1 VRAM，`-host_slots ..= -1` 为 Tier-2 DRAM `DEVICEMAP`，`< -host_slots`（`-1 - host_slots - e`）为 Tier-3 DISK `O_DIRECT`；
     - 收紧 `moe_cache_tick_decide` 仅在 `Tier-1 <-> Tier-2` 间执行 GPU 交换，永不触碰 Tier-3 磁盘专家；扩展 `moe_stage_decode_misses` 通过 `part_mask` 高位解析 `host_lim` 以跳过 `host_slots == 0` 与预装填 Tier-3 槽位；修复 `build.rs` 预编译 `cuda_ops_sm80.ptx` 回退路径；`compute_75`/`compute_80` 双 PTX 均保持 `0` 寄存器溢出。
  2. **4096B 页对齐零反弹 `O_DIRECT` 与单遍加载（`tm-gguf/src/lib.rs`、`tm-cuda/src/driver.rs`、`llama_runner.rs`）**：
     - `DirectTensorReader::read_exact_uncached` 对 4096B 对齐的偏移、目标指针与长度启用零反弹直读路径；`CudaHostMappedArena` 保证所有子分配 4096B 对齐（恰好匹配 `Q8_0` 单专家 `1,114,112 B = 272 × 4096 B`）；
     - 新增 `plan_moe_host_dram_slots`（支持 `TM_CUDA_MOE_RAM_MIB` 与自动 `/proc/meminfo` + cgroup v2 `1.5–2.5 GiB` 安全水位守护），`load_compact_moe_proj_single_pass` 单遍升序 `O_DIRECT` 仅载入 `Tier-1 + Tier-2` 专家，跳过 Tier-3 冷专家且不产生任何 OS 页缓存。
  3. **零堆分配 `Tier3SharedIo`、SLRU 试用环动态晋升与 `DiskTokenEmbd` / `ple_direct`（`llama_runner.rs`、`qwen4exp_runner.rs`、`tm-cli`）**：
     - `Tier3SharedIo` 以固定栈数组（零生成路径堆分配）驱动 `QD ≤ 6` 并发合并 `O_DIRECT` 读取；Decode 缺失采用 SLRU 试用环淘汰 Tier-2 非活跃冷槽（只读 GGUF 零回写 I/O），Prefill 采用频率门控预热晋升 + `≤ 32` 专家波次合并流式读取；受 `TM_CUDA_MOE_TIER3_PROMOTE` 控制，且 `disk_offloaded_moe_layers == 0` 时完整保留既有 `CudaGraphExec` 路径零回归；
     - 在 Tier-3 激活时自动启用 `DiskTokenEmbd`（`4,096` 槽行缓存 + `O_DIRECT`，释放 `515.3 MiB` 宿主内存换取 `+4` 专家/层）与 Shard 2 PLE `O_DIRECT` 直读。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB + 12.67 GiB RAM（0 Swap）` 实测验收（2026-12-04，详见 `docs/research/28-qwen4-35b-a3b-q8-t4-12gb-3tier-storage.md` 与 `bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-12gb-3tier.json`）**：
    - **全栈 `0-ULP` 与零 Swap 验收**：实机 Tesla T4（`TMPDIR=/content/work` 真 `O_DIRECT`）通过 `parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect`（All-VRAM / 2-Tier / 3-Tier SLRU / VRAM+Disk `RAM=0` 四模式 `pp24` + 12 步 Decode + `mid6` 全 `0-ULP`）及 `2/2` `parity_cuda_l3_qwen4exp` 回归；11 组 59.99 GB 实测全程 `SwapTotal = 0 B / SwapUsed = 0 B`、`aborted_low_mem = false`，`RAM=2/4/6/9.03 GiB` 与 `PROMOTE=0` 共 45 轮 128-token 贪心哈希 **100% 逐位一致**；
    - **性能与消融结论**：`auto` 自动排布 `86 VRAM (10.81 GiB) + 72 DRAM (9.03 GiB) + 96 DISK (12.03 GiB)`，最低 `MemAvailable 1.84 GiB`，冷加载 **`116.40 s`**（快于 `50 GiB` 两级 `147.20 s` `-30.8 s`），收敛 Decode 达 **`p_code 18.41 tok/s`（`F16-KV`）/ `16.35`（`Q8_0-KV`）、`p_math 17.05 tok/s`（`0.49 tok/J`）、`p_json 8.13`、`bench512 7.73 tok/s`（`pp 25.43`）**，较同机 2T CPU `mmap`（`0.43 tok/s`）提速 **`38.0×–42.8×`**；SLRU 动态晋升较静态三级（`PROMOTE=0` `0.72–1.37 tok/s`）提速 **`10.5×–17.2×`**、磁盘读量降 **`13.1×–43.4×`**（缺失降 `29.4×–70.8×`，命中率最高 **`99.66%`**）；`TM_CUDA_MOE_RAM_MIB=0` 仅用 **`0.13 GiB` 私有脏内存**即可运行 `59.99 GB Q8_0`，`2 GiB` 即提速 `5.1×–6.3×`，`6/9 GiB` 呈现清晰工作集相变拐点。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB + 12.67 GiB` 实测；兼顾 L4/4090/A100/Blackwell）**：低内存宿主机直接解锁超大 `Q8_0` MoE 零 Swap 高速运行，大内存主机 `disk_offloaded_moe_layers == 0` 零开销零回退；搭配本机 NVMe SSD（`3.5–7 GB/s`）将进一步放大冷启动与长提示吞吐。
    - **Apple M4（`16 GB` macOS）**：`tm-metal` 完全隔离无回归，SLRU + 零反弹直读范式可直接指导后续 Metal + NVMe 三级 MoE 扩展。
    - **Google Pixel 8（Tensor G3，`8 GB` Android）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）**：端侧编译完全隔离 `tm-cuda`，二进制体积与现有性能/功耗（Pixel 8 `<5 W`、RK3588 `6.5–9.5 W`）零回退；`tm-gguf` 新增的 4096B 零反弹 `O_DIRECT` 快速路径在 UFS 4.0（Pixel 8）与 PCIe 3.0 NVMe（RK3588 `3.2 GB/s`）上可直接赋能端侧低内存大 MoE 零页缓存流式读取。
    - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 构建完全隔离 `tm-cuda`，保持 `≤ 2 MiB` 纯静态 ELF、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-049：M5 服务与生态闭环——`0-ULP` 分页 KV / 连续批处理、OpenAI 兼容服务与流式工具调用（`tm-server`）、C ABI（`tm-ffi`）及 `pyo3` `abi3` Python 绑定（`tm-py`）（2026-12-05）

- **状态**：Accepted（2026-12-05）
- **背景**：完成 `tm-cuda` 后端及 `ADR-020`–`ADR-048` 优化后，`ROADMAP.md` 中 M5 剩余核心目标为：① `F-14`/`F-16` 主机/端侧分页 KV 与 `2–8` 路并发连续批处理；② `F-15` 会话状态磁盘持久化；③ `F-20`/`F-21` OpenAI 兼容 HTTP 服务（SSE 流式、HuggingFace Jinja2 聊天模板、模板自适应 XML/JSON/Llama 工具调用解析、文本层 `StopHoldback` 回扣、请求生命周期状态机与非有限 logits 缓存清空）及 `L5` 全切片语料测试；④ `F-22` 稳定 C ABI（`tm-ffi`）与 Python 绑定（`tm-py`），同时严格守住 `AGENTS.md` 硬性规则（Rust stable、`unsafe` 仅限允许列表 crate、`micro` 二进制 `≤ 2 MB`、生成热路径零堆分配与 `0-ULP` 批不变性）。
- **决策**：
  1. **`0-ULP` 分页 GQA 注意力三件套 + CoW `PagedKvPool` 与多槽连续批处理（`tm-cpu`、`tm-models`、`tm-runtime`）**：
     - 在 `tm-cpu/src/ops.rs` 补齐 `gqa_attention_paged_{f16,q8_0}_kv{_ref,_parallel}` 三件套（标量 `generic` 参考、跨 `page_size=1/4/8/16`/乱序页表/SWA/softcap/1T/4T 的 `0-ULP` 对齐测试 `parity_paged_attn.rs` 与 `kernels.rs` 微基准）；
     - 在 `tm-models/src/paged.rs`（`#![forbid(unsafe_code)]`）实现启动期一次性预分配的 `PagedKvPool`（支持 `F16` 与 `Q8_0` KV、写时拷贝 CoW 引用计数前缀块共享、空闲缓存页 LRU 淘汰与 `clear_unpinned_cache`），并在 `LlamaModel` 实现 `forward_paged_chunk`/`forward_paged_prefill`/`forward_paged_continuous_batch`（`1..=8` 路活跃解码槽共享单遍权重读取，且在修改任何 KV 状态前预检并预分配页表以严格遵守 Rule #6）；
     - 扩展 `Sampler` 支持零分配 `logit_bias`/`frequency_penalty`/`presence_penalty`（`F-11`），在 `tm-runtime` 落地文本层 UTF-8 + 多 stop 串回扣 `StopHoldback`、`has_non_finite_logits` 守卫以及校验先行的二进制会话持久化 `TMSESS01`（`Session::save_state_file`/`load_state_file`，`F-15`）。
  2. **100% 安全 Rust OpenAI 兼容服务（`crates/tm-server`，`#![forbid(unsafe_code)]`）与 CLI `serve`/`chat`**：
     - 推理引擎运行在专用工作线程栈帧上持有 `GgufFile`/`CpuModel`/`PagedKvPool`（`0` 处 `unsafe`），通过 `axum 0.8` 暴露 `/health`、`/v1/models`、`/v1/chat/completions`（含 `llama.cpp` 同名 `timings` 与可选 `TM_API_KEY` Bearer 鉴权）与 `/v1/completions`；客户端 SSE 断连经 `RequestCancelGuard` 即时触发 `RequestLifecycle` 状态机转向 `Cancelled` 并回收物理 KV 页；
     - `ChatTemplateEngine` 基于 `minijinja 3.1` + `minijinja-contrib::pycompat`，自动规范化 CRLF 换行、提供对齐 Python `json.dumps(..., ensure_ascii=False)` 的 `tojson` 过滤器、解析 OpenAI 字符串化 `tool_calls[].function.arguments` 为对象并重排乱序 `role: "tool"` 结果；
     - `StreamingToolParser` 按聊天模板自动分派 `XmlFunction`（`Qwen3.5`/`3.6`/`3.8` `<function=...><parameter=...>`）、`XmlJson`（`Qwen2.5`/`Qwen3`/`Hermes` `<tool_call>{...}</tool_call>`）或 `LlamaJson`（`<|python_tag|>` / `[TOOL_CALLS]` / 裸 JSON），具备 UTF-8 续字节回扣、标签前缀回扣、预开启及未闭合 `<think>` 优雅降级、Python `True`/`False`/`None` 清洗与 schema 类型强制转换；
     - `tm-cli` 通过可选 feature `serve`（纳入 `default` 与 `edge`，彻底排除于 `micro`）接入 `tinymodel serve` 与 `tinymodel chat`，同时在根 `Cargo.toml` 声明 `default-members = ["crates/tm-cli"]` 防止默认跨平台构建拉入 `tm-py`/`tm-ffi`。
  3. **零 panic 越界 C ABI（`crates/tm-ffi`）与零手写 `unsafe` 的 `pyo3` `abi3` Python 绑定（`crates/tm-py`）**：
     - `tm-ffi`（`cdylib`/`staticlib`/`rlib`，`include/tinymodel.h` + `cbindgen.toml`）通过 `Arc<OwnedModelInner>` 与显式 `ManuallyDrop` 析构顺序保证 `TmSession` 可安全活过 `tm_model_free`，全部 `extern "C"` 入口用 `catch_unwind` 隔离 panic 并提供线程局部 `tm_last_error_message()`；
     - `tm-py`（`#![deny(unsafe_code)]`，`pyo3 0.29` `abi3-py39`，`maturin` 构建）复用 `tm_ffi::safe::{SafeModel, SafeSession}` 并在推理/加载调用期通过 `py.detach` 释放 GIL；`build.rs` 在非 `extension-module` 测试模式下自动注入 `-Wl,-rpath` 以兼容 `cargo test --workspace`。
- **后果与全参考设备分析**：
  - **x86/CUDA 主机（实测 Intel Core i7-12700 Ubuntu 24.04）**：`tm-cpu` `parity_paged_attn` 在 `AVX2` 与 `generic` 下均 `0-ULP` 通过；`tm-runtime` 4 槽 CoW 连续批处理在合成模型与 `SmolLM2-360M-Instruct` 上 `F16`/`Q8_0` KV 全程 `0-ULP` 一致；`tm-server` `L5` 全门禁 `9/9` 通过（26 组语料 >2,000 次全切片测试 + 5 大家族 9 组 HF Jinja2 逐字符对齐 + 4 路并发 HTTP + `SmolLM2`/`Qwen3.5` 真机联调）；`libtm_ffi.so`（`3.2 MiB`）通过 `gcc -std=c11 -Wall -Wextra -Werror` 实测；`maturin` 产出的 `tinymodel-0.1.0-cp39-abi3-manylinux_2_34_x86_64.whl`（`1.5 MiB`）通过 Python 3.13 `SmolLM2`/`Qwen3.5` 全栈验收。
  - **Apple M4（`16 GB` macOS）**：`tm-server`、`tm-ffi`（`.dylib`）与 `tm-py`（`abi3-py39` wheel）均为纯 Rust 零 C/OpenSSL 依赖，可原位运行 `4–8` 槽 CoW 连续批处理与 OpenAI Agent 工具调用，共享系统提示词显存/内存开销降为 `1/N`，不引入额外功耗回归（保持 `12–22 W`）。
  - **Google Pixel 8（Tensor G3，`8 GB` Android）**：端侧 `edge` 档支持本地回环 `tinymodel serve --kv-type q8_0 --slots 2` 或通过 `libtm_ffi.so` 进程内直嵌 App（避免子进程管道协议开销），`Q8_0` 分页 KV 节省 ~45% 脏内存，待机与单路推理维持 `< 5 W` 功耗边界。
  - **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）**：`edge` 档单二进制直接提供内网 OpenAI 兼容网关（`2–4` 槽 CoW 共享系统/工具提示词 + 连续批处理共享 DDR 权重读带宽），`6.5–9.5 W` 功耗下支持局域网多 Agent 并发调用并保留完整 `aarch64-unknown-linux-gnu/musl` 纯 Rust 交叉编译能力。
  - **Raspberry Pi 5（`4×A76`，`4/8 GB`）**：`edge` 档可开启 `--slots 2 --kv-type q8_0 --page-size 16` 提供轻量本地 OpenAI 服务与 Python `tm-py` 脚本调用，CoW 前缀块共享显著压低多轮工具调用 TTFT。
  - **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`micro` feature 完全隔离 `tm-server`/`tm-ffi`/`tm-py` 及所有 `tokio`/`axum`/`minijinja`/`serde` 依赖，纯静态 stripped 产物保持 `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-050：可选 `CudaGraphExec` 兼容 CPU 混合未命中专家池（`TM_CUDA_HYBRID_CPU_MISS` / `--hybrid-cpu-miss`）（2026-12-06）

- **状态**：Accepted（2026-12-06）
- **背景**：在 PCIe Gen3 x16（`~11.5 GB/s`）的独立 GPU 主机（如 Colab Tesla T4 15 GB + 51 GiB RAM）上运行 `62.29 GB` `Qwen4-35B-A3B UD-Q8_K_XL` 等超大稀疏 MoE 时，`VRAM + DRAM DEVICEMAP` 两级架构在缓存冷启动或高缺失场景下受限于单路 PCIe 带宽（`r1 14.2–17.1 tok/s`）。与此同时，宿主机多核 CPU（AVX-512 / AVX2 / NEON）在 GPU 执行 VRAM 专家和共享专家期间处于空闲状态；如果直接照搬 `Strata` 默认开启 CPU/GPU 混合计算，会破坏 `tinymodel` 默认的 `0-ULP` 跨轮次逐位确定性。因此需要一个**默认关闭、显式开启、兼容 `CudaGraphExec` 图捕获且零生成路径堆分配**的可选 CPU 混合未命中专家池。
- **决策**：
  1. **1024B 缓存行隔离 `DEVICEMAP` 邮箱协议与 3 个可捕获 PTX 内核（`cuda_ops.cu`、`kernels.rs`、`driver.rs`）**：
     - 分配 `4096B` 对齐主机映射邮箱（`MoeHybridHeader` 固定 `1024 B`，编译期 `static_assert` 校验），通过 PTX `ld.global.cv` / `st.global.wt` 与 `__threadfence_system()` 实现 GPU↔CPU 无拷贝握手机制；
     - 新增 3 个 `CudaGraphExec` 可捕获内核（`compute_75`/`compute_80` 双 PTX 均 `0` 寄存器溢出、`0` 栈帧）：`moe_hybrid_dispatch_decode`（将 `DEVICEMAP` 未命中槽按 `gpu_miss_num / gpu_miss_den` 拆分为 GPU PCIe 分片与 CPU 分片并发布 `req_seq`）、`moe_hybrid_collect_slots_f32`（自旋等待 `done_seq` 后以 F32 累加回写 `slot_outs`）及 `moe_hybrid_mark_step_done`（在解码步末发布 `step_done_seq`）；
     - 完整支持单 token 解码及 `n_tok = 1..4` 投机验证窗口（`verify_window_greedy`，最多 `HYBRID_MAX_SLOTS = 32` 槽），未启用时（默认 `OFF`）不产生任何内核调度或邮箱开销，保持 `0-ULP` 纯 GPU 确定性。
  2. **零堆分配 `HybridCpuMissEngine` 与 v2 四项微架构修复（`tm-cpu/src/{affinity,pool}.rs`、`tm-cuda/src/llama_runner.rs`、`tm-cli`）**：
     - `HybridCpuMissEngine` 预分配所有 `MatvecScratch` 与专家激活缓冲（生成路径零堆分配），复用 `tm_cpu::eval_moe_slots_parallel` 对全部 13 种量化权重按张量自身 dtype 实时分派 SIMD 内核；对外暴露安全入口 `set_hybrid_cpu_miss_override`（`tm-cli` 无任何 `unsafe`），通过 `--hybrid-cpu-miss[=<mode>]` 或 `TM_CUDA_HYBRID_CPU_MISS` 开启（支持 `auto`/`1`［`1/3` GPU + `2/3` CPU］、`cpu`/`all`［`0/1` 全 CPU］、`half`、`quarter`、`A/B`，可选 `+3tier` 与 `:Nt` 线程数后缀）；
     - **v2 四项微架构修复**（基于首轮 T4 实测根因定位）：① 新增 `pin_current_thread_to_perf_slot` 与 `ThreadPool::new_pinned_per_core`，将主线程与每个工作线程 `1:1` 绑定至独立物理大核（消除 x86 SMT 超线程同核冲突，`AGENTS.md` §9）；② 新增 `ThreadPool::set_spin_hold(bool)`，在单步 `drain_until_step_done` 期间保持工作线程无锁热旋并在 `DisarmGuard::drop` 立即解除（消除多毫秒连续 VRAM 命中窗口触发 `Condvar` futex 休眠唤醒，空闲 CPU 仍为 `0%`）；③ `cuStreamQuery` 安全兜底轮询步长放宽至 `0x3F_FFFF`（消除每 `~150 μs` 抢占 CUDA 驱动锁）；④ 检测到 `ADR-048` 3-Tier 磁盘卸载层时默认自动跳过（避免与 `Tier3SharedIo` 6 线程 `O_DIRECT` 争抢核心），仅在显式携带 `+3tier` 后缀时启用。
- **后果与全参考设备分析**：
  - **Colab `NVIDIA Tesla T4 15GB + 50.99 GiB RAM（0 Swap）` 实测验收（2026-12-06，详见 `docs/research/29-qwen4-35b-a3b-ud-q8kxl-t4-strata-comparison.md` §9 与 `bench/results/nvidia-t4/2026-12-06-qwen4-35b-a3b-ud-q8kxl-adr050-hybrid-cpu-miss.json`）**：
    - **精度与门禁全绿**：实机 Tesla T4 通过 `parity_cuda_l1_adr050_hybrid_cpu_miss_pool`（All-VRAM / 2-Tier `1:2t` / 2-Tier `cpu:2t` / 3-Tier `1+3tier:2t` + `verify_window_greedy` 全程 `max_diff < 5e-4`、`cosine > 0.99999`、贪心 token 100% 一致）及 `parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect`（`0-ULP`）；全部 12 组 `62.29 GB UD-Q8_K_XL` 冷缓存基准全程 `SwapTotal = 0 B / SwapUsed = 0 B`。
    - **冷缓存 4/4 全胜与同序列稳态显著提速**：
      - **`Q8_0-KV` 冷启动 `r1`（4 负载全胜）**：基线几何均值 `15.24 tok/s` → `v2 auto (4t, 1/3)` **`18.09 tok/s`（`+18.7%`**：`bench512 15.82 [+11.5%]`、`p_code 17.12 [+18.8%]`、`p_math 19.93 [+16.9%]`、`p_json 19.83 [+28.0%]`）；`v2 cpu (4t, 0/1)` **`17.39 tok/s`（`+14.1%`）**；`F16-KV` 冷均值 `15.21 → 17.74 tok/s`（**`+16.6%`**）；`--spec auto` 冷均值 `14.94 → 17.15 tok/s`（**`+14.8%`**）。
      - **同生成序列稳态 `r3`（完全一致 FNV-1a64 哈希）**：`p_math` `29.24 → 32.97 tok/s`（**`+12.8%`**，`cpu`）/`32.73`（`auto`），创下 `tinymodel` 原生无损 `BF16` T4 新纪录；`p_json` `25.55 → 31.03 tok/s`（**`+21.4%`**，`auto`，仅距降级 `Q8_0` 的 `Strata` 纯解码 `31.80 tok/s` 差 `2.4%`，同时省 `8.04 GiB` 峰值 RSS：`26.19` vs `34.23 GiB`）；`v2 cpu` 四负载稳态几何均值 `27.39 tok/s`（超越基线 `27.06 tok/s`，其中 `bench512` `26.78 [+2.2%]`、`p_code` 因 `<5e-4` 浮点舍入在开放生成中分叉到不同专家局部性轨迹为 `22.67`）。
      - **v1 → v2 消融与 3-Tier 防回退**：v2 每核 1:1 绑核 + `spin_hold` + `0x3F_FFFF` 将 12 轮总墙钟缩短 `13–16 s`（`293.9 → 277.8 s`）、峰值 RSS 再降 `~0.85 GiB`（`27.14 → 26.19 GiB`）；`4t` 全面优于 `3t`（`17.39/27.39` vs `16.68/26.51 tok/s`）；`12gb_3tier`（`RAM = 8 GiB`）由 v1 的线程争抢回退 `13.54 tok/s` 经自动跳过恢复至 **`23.73 tok/s`**（`0.994×` 基线且 `0-ULP` 哈希完全一致）。
  - **六类固定参考设备影响分析**：
    - **独立 CUDA GPU 主机（`Tesla T4 15GB` 实测；兼顾 `L4/4090 24GB`、`A100/H100/Blackwell`）**：PCIe 瓶颈型主机（T4/消费级 PCIe 3.0/4.0 跑超大溢出 MoE）开启 `--hybrid-cpu-miss=auto` 或 `cpu` 可显著加速冷缓存与高缺失解码（功耗仅增 `+0.5–1.5 W`），大显存全 VRAM 主机自动不触发零开销。
    - **Apple M4（`16 GB` macOS）**：`tm-metal` 与 CUDA 完全隔离，M4 统一内存零 PCIe 瓶颈无须分流，保持 `12–22 W` 与既有 Metal 性能不变；`tm-cpu` 新增 `pin_current_thread_to_perf_slot` 在非 Linux 平台为零开销空操作。
    - **Google Pixel 8（Tensor G3，`8 GB` Android）**：端侧 `edge` 构建完全隔离 `tm-cuda`，二进制体积与 `<5 W` / `1.47 GiB` 指标不变；`tm-cpu` 新增 `ThreadPool::new_pinned_per_core` 与 `pin_current_thread_to_perf_slot` 严格遵守 `detected_topology().perf_cpus`（`1×X3 + 4×A715`，自动避开 `4×A510` 小核且尊重 `taskset`），后续可直接复用于端侧 Vulkan+CPU 异构卸载实验。
    - **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）**：端侧 `edge` 构建完全隔离 `tm-cuda`，`6.5–9.5 W` 功耗与 `aarch64` 纯静态交叉编译零回退；`new_pinned_per_core` 在 RK3588 上可精确将 `1..=4` 个工作线程 1:1 绑定到 `4×Cortex-A76` 大核（`perf_cpus = [4,5,6,7]`）避免跨核迁移。
    - **Raspberry Pi 5（`4×A76`，`4/8 GB`）**：`edge` 构建隔离 `tm-cuda` 无回归；`new_pinned_per_core` 与 `set_spin_hold` 为纯安全原子操作，不引入额外内存或平台依赖。
    - **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`micro` 档完全隔离 `tm-cuda`，`tm-cpu` 仅增加极少量 `affinity`/`pool` 代码，纯静态 stripped 二进制维持 `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成路径零堆分配不变。

## ADR-051：`tm-server` OpenAI 多模态视觉服务（`--mmproj` + Base64 `image_url`）与 `Qwen4Exp` 批处理视觉预填充（2026-12-07）

- **状态**：Accepted（2026-12-07）
- **背景**：`ADR-019` 已在 `tm-models`/`tm-runtime`/`tm-cuda` 与 `tinymodel run` 落地 4 大视觉编码器家族（含 `Qwen3-VL / Qwen3.5 / Qwen4` 的 `qwen3vl_merger` `BF16/F32` `mmproj`），但 OpenAI 兼容服务 `tm-server`（`tinymodel serve` 与 `tinymodel:cuda-offline` 容器）尚不支持 `--mmproj`、Base64 PNG/JPEG/WebP 等 `image_url` 载荷解码，以及图文交错预填充。同时在 `Qwen4-35B-A3B Q8`（`60 GB`）等 MoE 模型上，单 token 逐一调用 `forward_embed` 预填充 `576` 个视觉 token 会产生 `576` 遍稀疏专家扫描，且若未同步 MTP QSA KV 缓存会与 `SPEC_MODE=mtp` 冲突。
- **决策**：
  1. **100% 安全 Rust 图像解码、通用 Jinja2 占位归一化与图文分段（`crates/tm-server/src/vision.rs`、`http.rs`）**：
     - 在 `tm-server`（完全隔离于 `micro` feature）引入纯 Rust `base64 0.22` 与 `image 0.25`（仅启用 `png`/`jpeg`/`webp`/`bmp`/`pnm`/`gif`，`default-features = false`），支持 OpenAI `image_url`（对象或字符串）、`input_image` 与 HF/Anthropic `image` 载荷的 `data:image/...;base64,...` 及裸 Base64 解码，显式拒绝离线不可达的 `http(s)://` 远程 URL；
     - 将 `axum` 路由请求体上限由默认 `2 MiB` 提升至 `64 MiB`（`DefaultBodyLimit::max(64 * 1024 * 1024)`），避免高分辨率手机截图与多图请求触发 `413 Payload Too Large`；
     - 未携带 `--mmproj` 启动时，收到含图请求在 HTTP 边界即时返回 `400 Bad Request`（`code="vision_not_enabled"`），不触碰引擎状态（Rule #6）；
     - 渲染 Jinja2 模板前抽取并替换 Base64 载荷为轻量占位符（避免数十 MB 字符串在 MiniJinja 中重复拷贝），同时兼容视觉感知模板（`Qwen3.5/Qwen4` `<|vision_start|><|image_pad|><|vision_end|>`、`Gemma 3/4` `<start_of_image>`、`Pixtral` `[IMG]`、`LLaVA/SmolVLM` `<image>`）与纯文本回退模板，并仅在首段文本注入 BOS，按精确占位符切分为 `PromptSegment::{Tokens, Image}` 序列。
  2. **启动期零显存校验 + 统一 CPU/CUDA 引擎接入（`tm-server/src/engine.rs`、`tm-cli`）**：
     - 启动期即打开 `mmproj` `GgufFile`（只读 `mmap`，`0 MiB` 脏内存、`0 MiB` VRAM）并校验全部视觉张量及 `d_proj == n_embd`（Rule #6），在 `/health` 与 `/v1/models` 暴露 `"vision": true|false`；
     - CPU 侧：`CpuModel::Llama` 开启 `--mmproj` 时自动走 `Session::prefill_multimodal`（不破坏无 `--mmproj` 时的多槽 CoW 分页 KV 连续批处理路径），其余架构在 `run_hybrid_session_loop` 复用 `Session::prefill_multimodal`；
     - CUDA 侧：解耦 `run_cuda_session_loop` 的解码位置 `cur_pos` 与文本前缀缓存 `gpu_tokens`（新增 `gpu_cache_valid` 标志），多模态请求严格重置并失效文本前缀缓存，后续纯文本请求安全重建缓存。
  3. **`Qwen4ExpCudaRunner::forward_embed_batch` 批处理视觉预填充与 MTP 同步（`tm-cuda`）**：
     - 复用已预分配的 `cur_buf`（`MAX_CUDA_BATCH * n_embd * 4 B`）将 `576` 个视觉嵌入按 `MAX_CUDA_BATCH` 波次批量送入 `encode_chunk`，同步写入 `ple_image_token_id` 对应的 PLE 与 `self.mtp` QSA KV 缓存，消除 `576` 次单 token 专家重读并保持 `SPEC_MODE=mtp` 贪心投机兼容。
  4. **离线 Docker 自动发现（`docker/entrypoint.sh`）**：
     - 当挂载的 `/models` 目录存在 `mmproj*.gguf` 且未设置 `VISION=off` 时自动附加 `--mmproj`，实现 `Qwen4-35B-A3B` + `mmproj-BF16.gguf` 离线零配置识图上线。
- **后果与全参考设备分析**：
  - **独立 CUDA GPU 主机（`RTX 2080 Ti 22GB + 128GB RAM`、`T1000 8GB`、`T4 15GB`、`Blackwell 96GB`）**：视觉编码器在主机 CPU `mmap` 运行，占用 **`0 MiB` VRAM**（完全不挤占 `22 GB` 显存中的热专家槽位与 KV Cache）；`forward_embed_batch` 将 `Qwen4-35B-A3B` 576 视觉 token 预填充由 `576` 遍单步专家扫描压降至 `9` 个批处理 GEMM 波次，提速一个数量级且 `SPEC_MODE=mtp` 全程可用。
  - **Apple M4（`16 GB` macOS）**：`tm-server` 纯安全 Rust 图像解码与 `Session::prefill_multimodal` 原位可用，只读 `mmap` 持有 `mmproj` 不增加常驻脏内存与 `12–22 W` 功耗基线。
  - **Google Pixel 8（Tensor G3，`8 GB` Android）**：`edge` 档本地 `tinymodel serve --mmproj` 支持常见移动端 JPEG/PNG 拍照与截图 Base64 识图，零显存额外预留，`Q8_0` KV 下保持 `< 5 W` 功耗边界。
  - **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）**：`edge` 档单二进制可直接作为局域网视觉 + 文本 OpenAI 网关，`6.5–9.5 W` 功耗下运行 `SmolVLM`/`Qwen3.5-VL`/`Gemma 3/4` 多模态识图服务。
  - **Raspberry Pi 5（`4×A76`，`4/8 GB`）**：`edge` 档可运行轻量 `SmolVLM`/`Qwen3.5-0.8B` 多模态服务，无任何外部 C 图像库（libpng/libjpeg）依赖，纯 Rust 静态交叉编译零负担。
  - **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`micro` feature 完全隔离 `tm-server` 及新增 `base64`/`image` 依赖，`micro` 纯静态 stripped ELF 严格保持 `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及生成热路径零堆分配不变。
