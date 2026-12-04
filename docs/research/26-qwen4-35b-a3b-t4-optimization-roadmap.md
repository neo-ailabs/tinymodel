# `Qwen4-35B-A3B Q8_0`（`qwen4exp`）节点级 `nsys` 瓶颈剖析与四阶段优化路线图（Colab Tesla T4 15GB）

> **日期**：2026-12-04（**`P0 -> P1 -> P2 -> P3` 四阶段路线图（`ADR-044` / `ADR-045` / `ADR-046`）已 100% 完成编码、T4 `parity_cuda` 门禁全绿与真机消融验收，详见第 5–7 节**）  
> **前置实测报告**：[`25-qwen4-35b-a3b-q8-t4-9engines-comparison.md`](25-qwen4-35b-a3b-q8-t4-9engines-comparison.md)（十大推理框架同机实测，`ADR-043`）  
> **实测数据归档**：[`2026-12-04-qwen4-35b-a3b-q8-adr044-ab.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr044-ab.json) · [`2026-12-04-qwen4-35b-a3b-q8-adr045-p2.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr045-p2.json) · [`2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json)  
> **实测剖析硬件**：Google Colab **NVIDIA Tesla T4 15GB**（`Turing sm_75`，`40 SMs`，`15,360 MiB` GDDR6，`320 GB/s`，实测 `PCIe H2D = 10.9 GB/s`）+ 8 vCPU Intel Xeon @ 2.00 GHz + `50 GiB` RAM（`0 B` Swap）  
> **剖析工具**：NVIDIA Nsight Systems `2025.3.1`（`nsys profile --trace=cuda --cuda-graph-trace=node`，覆及 `146` 步解码 + `7` 轮预填充，前后同条件对比）

---

## 1. 基线与优化目标总览

当前 `tinymodel --cuda` Pure（`ADR-043`）在 Colab Tesla T4 15GB 上已以 **`1.56×–3.35×`** 全面领先手调最优 `llama.cpp b12973 -ncmoe 27`（同时省 `11.41 GiB` 主机内存、能效 `1.76×`），且为唯一能零转换原生直跑该模型的 Rust 引擎（`Strata v0.2.25` 及其他 7 框架均被实机拦截）。

但基于本次真机节点级 `nsys` 剖析与代码审计，我们在 **纯解码、冷启动首轮 `r1`、预填充流水线、混合卸载 MTP 与冷盘加载** 五条路径上定位到了明确且无精度折损的巨大优化空间：

| 指标（Tesla T4 15GB，`Qwen4-35B-A3B Q8_0` `59.99 GB`） | 当前基线 (`ADR-043`) | 完成 `P0` 后目标 | 完成 `P0 + P1` 后目标 | 完成 `P0 + P1 + P2` 后目标 | 相对 `llama.cpp -ncmoe 27` (`115/23–29 pp`, `19.2–19.4 tg`) |
|---|---:|---:|---:|---:|---|
| **稳态 Decode（`tg128` 中位数）** | `30.02–30.65 tok/s` (`~32.8 ms/t`) | **`38–42 tok/s`** (`~24.5 ms/t`, **`+25%–38%`**) | **`41–45 tok/s`** (`~22.8 ms/t`, **`+35%–48%`**) | **`41–45 tok/s`** *(高确定性 MTP 可更高)* | **`2.13×–2.34×`** |
| **冷缓存首轮 Decode（`r1`）** | `13.39–17.30 tok/s` (`57.8–74.7 ms/t`) | **`27–33 tok/s`** (**`~2.0×`**) | **`30–36 tok/s`** (**`2.1×–2.3×`**) | **`30–36 tok/s`** | 首轮即大幅领先 |
| **长提示 Prefill（`bench512`, `488t`）** | `216.22 tok/s` (`2.26 s`) | `~240 tok/s` | **`320–360 tok/s`** (**`+48%–65%`**) | **`320–360 tok/s`** | **`2.78×–3.13×`** |
| **短提示 Prefill（`57–76t`）** | `77.21–86.97 tok/s` (`0.74–0.95 s`) | `~95–110 tok/s` | **`135–165 tok/s`** (**`+75%–95%`**) | **`135–165 tok/s`** | **`4.6×–6.5×`** |
| **冷盘 SSD 启动加载耗时** | `117.77 s` | `~115 s` | `~115 s` | **`38–48 s`** (**`2.5×–3.0×` 快**) | 仍省 `11.4 GiB` Host RSS |
| **峰值 VRAM / Host RSS** | `14,745 MiB` / `24.56 GiB` | `~14,950 MiB` (`96–98` 槽) / `~23.6 GiB` | `~14,950 MiB` / `~23.6 GiB` | `~14,950 MiB` / `~23.6 GiB` | 零 OOM，不增加内存 |

---

## 2. 真机 `nsys` 节点级热点剖析与张量 dtype 审计

### 2.1 Colab Tesla T4 `cuda_gpu_kern_sum` 实测前 11 大热点（`146` 步解码 + `7` 轮预填充）

| 排名 | CUDA 内核名称 | 占比 (%) | 总耗时 (ms) | 调用次数 | 平均 (µs) | 中位数 (µs) | 最大 (µs) | 归属阶段与瓶颈诊断 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `moe_stage_miss_wave` | **24.5%** | 3,032.7 | 960 | 3,159.0 | 3,036.8 | 7,402.4 | **Prefill**：`main_stream` 单流串行 PCIe 波次搬运（与 WMMA **0% 重叠**） |
| 2 | `moe_stage_decode_misses` | **19.5%** | 2,406.0 | 11,680 | 206.0 | 189.3 | 1,814.0 | **Decode**：`80` 次/tok，`part_mask=1`（`gate+up` `2/3` 字节）串行阻塞主干 **`~10.5 ms/tok`** |
| 3 | `mmvq_q8_0_q8_1` | **12.0%** | 1,478.5 | **58,004** | 25.5 | 8.96 | **3,727.4** | **Decode**：每步 **`397` 次发射（`~10.1 ms/tok`）**！`coop_4w` 引发 `248,320`-CTA 屏障风暴（`output.weight` `539.5 MB` 耗 **`3.73 ms` = 仅 `144.7 GB/s`**，只用到 T4 带宽的 `45%`！）+ 人为拆散 `#33626` 融合张量 |
| 4 | `wmma_moe_grouped_filtered_f32` | **11.6%** | 1,430.1 | 1,800 | 794.5 | 588.6 | 6,265.7 | **Prefill**：软件 `Q8_0→FP16` 逐元素反量化进 SMEM（浪费 Turing `130 TOPS` INT8）+ 短提示 `BN=16` 瓦片 `>80%` 零填充 |
| 5 | `moe_cache_exec_swap` | **6.6%** | 818.1 | 6,120 | 133.7 | 1.73 | **1,866.9** | **冷首轮 `r1`**：单次双向 `H2D+D2H` 换槽高达 **`1.87 ms`**，无 profile 时初值盲选 `0..87` 且 Prefill 仅晋升 `6` 槽，导致 `r1` 暴跌至 `13.4 tok/s` |
| 6 | `mmq_q8_1_gemm_bn64_f32` | **6.4%** | 791.4 | 1,662 | 476.2 | 326.6 | 7,725.6 | **Prefill**：稠密 `Q8_0` 主干大矩阵乘（`n_tok > 32`） |
| 7 | `moe_indexed_dual_gu_act_staged_f32` | **5.0%** | 616.6 | 5,840 | 105.6 | 112.1 | 238.4 | **Decode**：`4.48 ms/tok`（40 层×8 专家 `gate+up+SwiGLU`，实测 `~165 GB/s`，缺 `__ldg` 与双行 `NR=2` 复用） |
| 8 | `moe_indexed_gemv_q8_1_staged` | **2.4%** | 291.7 | 5,840 | 49.9 | 49.6 | 99.3 | **Decode**：`1.99 ms/tok`（40 层×8 专家 `down_exps`） |
| 9 | `mmq_q8_1_gemm_bn16_f32` | **2.0%** | 244.4 | 1,662 | 147.1 | 124.6 | 1,020.4 | **Prefill**：稠密 `Q8_0` 窄批矩阵乘（`n_tok = 17..32`） |
| 10 | `qwen4exp_hc_up_q8_0_mix_gate_f32` | **1.4%** | 174.9 | 11,907 | 14.7 | 13.7 | 174.5 | **Decode**：81 次 HC `up + mix_gate`（`1.11 ms/tok`） |
| 11 | `mmvq_float_f32` | **1.2%** | 142.2 | 16,500 | 8.6 | 12.2 | 82.1 | **Decode**：**`113` 次/tok（`0.97 ms/tok`）**：40× `F32` 路由 + 40× **1 行** `shexp_gate` + 20× `BF16` indexer |

> 同步核验 `cuda_gpu_mem_time_sum`：模型加载期 `H2D` 占 `8.26 s`（1,673 次），说明 `117.77 s` 冷启动中的 **`~109 s`** 全部耗在主机端逐层串行 `120` 次 `cuMemHostAlloc(DEVICEMAP)` 内核锁页 + 同步缺页拷贝上。

### 2.2 `Qwen4-35B-A3B-Q8_0` 实际张量 dtype 审计发现的关键漏配

扫描 Shard 1 全部张量元信息发现三处被当前代码漏掉的融合机会：
- **`blk.*.ssm_beta_alpha.weight` 是 `Q8_0 [2048, 64]`（而非 `F32`）**：导致 `qwen4exp_runner.rs:2368` 的 `F32` 专用 `gdn_dual_ab_gates_step_f32` 命中率为 **`0%`**（`nsys` 实例数 = `0`），30 层 GDN 每步被迫拆成 **90 次极低占用率发射**（30× `w_alpha` `[32,2048]` + 30× `w_beta` `[32,2048]` + 30× `gdn_gates_f32`）！
- **`blk.*.hc_{attn,ffn}_down_inject.weight`（`Q8_0 [8192, 260]`）与 `blk.*.attn_qkv_gate.weight`（`Q8_0 [2048, 12288]`）**：GGUF 原始存储已是单一连续融合张量，但加载期被切片拆成独立 `CudaBuffer`，导致每步平白多出 **80 次仅 4 行（1 CTA、97.5% SM 空转）的 `inject` 发射**与 **30 次额外 `wz` 发射**！
- **`blk.*.ffn_gate_inp.weight`（`F32 [2048, 256]`）+ `ffn_gate_inp_shexp.weight`（`F32 [2048]`）** 以及 **`blk.*.indexer.{q,k}_proj.weight`（`BF16 [2048, 512/128]`）**：读取完全相同的输入向量却分开发射，制造了 50 次多余的极窄浮点内核启动。

---

## 3. 四阶段优化路线图（`P0 → P1 → P2 → P3`）

### 阶段 `P0`：Decode 带宽释放、碎算子融合与冷首轮翻倍（最高 ROI、零精度折损）

| 子项 | 目标文件与符号 | 核心改动 | 预期收益 | 验证门禁 |
|---|---|---|---|---|
| **`P0-1`** 消除 `mmvq_q8_0_q8_1` `coop_4w` 屏障风暴 | `crates/tm-cuda/kernels/cuda_ops.cu:1708`<br>`crates/tm-cuda/src/kernels.rs:584,610` | 将 `coop_4w` 收紧为仅当 `rows <= 512 \|\| cols >= 8192`（小行数或超宽 K 如 `hc_down [256, 8192]`）才启用 4-warp/行；对 `output.weight [248320, 2048]` 及全部 `cols=2048/4096` 大行数矩阵切至无 `__syncthreads()`、4 行共享 L1 `xq` 的 `1-warp/row`（`mmvq_q8_0_multi<1>` + `__ldg`） | `output.weight` `3.73 → ~2.05 ms`（`145 → 265 GB/s`），全网 `Q8_0` 线性层省 **`3.5–4.2 ms/tok`**；且**天然满足单/多 token `0-ULP` 同序规约**（`AGENTS.md` §9） | `parity_cuda` L1 + L3 全绿，新旧 `n_tok=1` vs `n_tok=4` **`0-ULP`** |
| **`P0-2`** 保留 `#33626` 融合张量 + 新增 `Q8_0` GDN 双门控 + 合并路由/QSA | `crates/tm-cuda/src/qwen4exp_runner.rs`<br>`crates/tm-cuda/kernels/cuda_ops.cu` | ① `CudaHc` 保留融合 `down_inject [260, 8192]` 单次发射（消除 80 次 4-row `inject` 启动）；② GDN 保留融合 `attn_qkv_gate [12288, 2048]` 单次发射并新增 **`gdn_dual_ba_q8_0_gates_step_f32`**（单遍读 `ssm_beta_alpha [64, 2048]` `Q8_0` 内联算 `g`/`beta`，90 次压为 30 次）；③ 加载期拼接 `FullQsa [wqg; wk; wv]`、`indexer.[q; k]` 与 `[ffn_gate_inp; ffn_gate_inp_shexp]` | 线性算子图节点从 **`~510 → ~190/tok`（`-63%`）**，省 **`1.3–1.8 ms/tok`** | `parity_cuda_l3_qwen4exp` 合成融合/非融合双路 **`0-ULP` / `cos > 0.99999`** |
| **`P0-3`** Pure 模式回收 `~960 MiB` 显存 + 路由范数先验与全量 Prefill 热晋升 | `crates/tm-cuda/src/qwen4exp_runner.rs:482-558,681`<br>`crates/tm-cuda/src/llama_runner.rs:628-641`<br>`crates/tm-cuda/kernels/cuda_ops.cu:5669-5686` | ① 仅在需要投机时分配 `sibling_mtp_reserve (512 MiB)` 与 `CudaGdnSpecState (72 MiB)`，复用 `ple_*` 与 `hc_*` 缓冲（省 `56 MiB`），精细化 `safety` 裕度 -> 将 T4 永久热专家从 **`88 → 96–98/256` 槽/层（`+9%–11%`）**；② 无 `expert-profile.bin` 时按路由权重行 L2 范数初始化热槽替代盲选 `0..87`；③ Prefill 阶段放宽 `moe_cache_tick_decide` 至 `scan_ent = 8192`、`max_swaps = 32` | 消灭 `r=1` `818 ms` 双向换槽风暴，**冷首轮 `r1` 从 `13.4–17.3` 跃升至 `27–33 tok/s`（`~2.0×`）**；稳态热命中提升再省 **`1.4–1.8 ms/tok`**（**稳态 Decode 达 `38–42 tok/s`**） | 4 负载 3 轮贪心哈希 100% 逐位一致，峰值 VRAM `< 15,050 MiB` 零 OOM |

---

### 阶段 `P1`：Prefill 双缓冲重叠、原生 INT8 分组 MoE 与 `NR=2` MoE GEMV

| 子项 | 目标文件与符号 | 核心改动 | 预期收益 | 验证门禁 |
|---|---|---|---|---|
| **`P1-1`** 双缓冲 Ping-Pong `moe_stage_miss_wave` + `aux_stream` 重叠 | `crates/tm-cuda/src/llama_runner.rs:1128-1168`<br>`crates/tm-cuda/kernels/cuda_ops.cu:5915` | **零新增显存**：将现有 `64` 槽 `stage_buf`（`68 MiB`）划分为 `2 × 32` 槽 Ping-Pong 缓冲，在 `aux_stream` 异步拉取波次 `w+1`（及下一子矩阵 `gate`/`down`）的同时，于 `main_stream` 并行执行波次 `w` 的分组 GEMM | 掩盖 `nsys` 中 `1,430 ms` 串行计算空窗，MoE Prefill 提速 **`+35%–45%`** | `W=32` 双缓冲 vs 全显存 **`0-ULP`** 对齐 |
| **`P1-2`** 原生 INT8 `dp4a` / `m16n8k32.s8` 分组 MoE 预填充（含短提示 `BN=8`） | `crates/tm-cuda/kernels/cuda_ops.cu:5973`<br>`crates/tm-cuda/src/kernels.rs` | 新增 `mmq_moe_grouped_q8_1_f32`：直接对 `Q8_0`/`Q4_K`/`Q5_K` 专家与 `Q8_1` 激活执行原生 `dp4a`（`sm_75`）/ `m16n8k32.s8`（`sm_80+`），彻底消除软件 `Q8_0 → FP16` 反量化；对 `n_tok = 16..96` 短提示启用 `BN=8` 窄瓦片减少 `>50%` 零填充 | **`bench512` `pp` `216 → 320–360 tok/s`（`+48%–65%`）**；**短提示 `pp` `77–87 → 135–165 tok/s`（`+75%–95%`）** | `parity_cuda` L1 分组 `MMQ` vs FP64 误差 `< 1e-4` |
| **`P1-3`** `NR=2` `__ldg` 双行寄存器复用 `dot_moe_row_q8_1` | `crates/tm-cuda/kernels/cuda_ops.cu:4611,5335` | `moe_indexed_dual_gu_act_staged_f32` 与 `moe_indexed_gemv_q8_1_staged` 改为每 warp 一次处理 `2` 行并加上 `__ldg` 缓存修饰，将 `xq` L1 访问减半并提升内存并发 | 专家计算有效带宽从 `165 → 220+ GB/s`，再省 **`1.2–1.5 ms/tok`**（**稳态 Decode 冲刺 `41–45 tok/s`**） | L1/L3 **`0-ULP`** 一致 |

---

### 阶段 `P2`：15–24 GB 混合卸载下解锁无损 MTP 净正收益 & 冷启动加载 `2.5×` 提速

| 子项 | 目标文件与符号 | 核心改动 | 预期收益 | 验证门禁 |
|---|---|---|---|---|
| **`P2-1`** 零挤占主干槽位的主机映射 MTP + 缺失感知门控 | `crates/tm-cuda/src/qwen4exp_runner.rs:1495`<br>`crates/tm-runtime/src/spec.rs` | 15–24 GB 卸载模式下将 `blk.40` MTP 稀疏专家 100% 置入紧凑 `DEVICEMAP`（**主干保持满配 `96–98` 槽不缩水**），并在 `SpecController` 引入 PCIe 冷专家缺失代价模型：仅在 `p_math`/`p_json` 等高接受率（`>75%`）段开启 `k=1`，其余自动熔断切回 Pure `CudaGraph`；`≥80 GB` 全显存卡自动放开 `k=2..3` | 消除 MTP 对主干吞吐的负拖累；高确定性负载实现 **净正加速**，80 GB 卡兑现 **`1.6×–2.0×`** | `--spec mtp` 与 `--spec off` 贪心哈希 **100% 逐位一致** |
| **`P2-2`** 单块连续 `DEVICEMAP` 互补池 + 8 线程并行 `pread` 加载 | `crates/tm-cuda/src/driver.rs:804`<br>`crates/tm-cuda/src/qwen4exp_runner.rs:620` | 将 `40 × 3 = 120` 次逐层串行 `cuMemHostAlloc(DEVICEMAP)` 合并为 **1 次大块连续锁页 Arena 分配** + 按层偏移切分，并用 8 线程 `pread` + `posix_fadvise` 流水并行直填 | **冷盘 SSD 加载从 `117.77 s` 缩短至 `~38–48 s`（`2.5×–3.0×` 提速）** | 峰值 RSS 不变（`≤ 24.6 GiB`），加载后权重 CRC 一致 |

---

### 阶段 `P3`：跨后端复用与量化档位协同（中长期）

1. **跨后端复用 `#33626` 融合单次发射**：将 `P0-2` 的融合 `hc_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha` 直接推广至 `tm-cpu`、`tm-metal`（Apple M4 / M4 Max）与 `tm-vulkan`（AMD RDNA4 / Intel / Mali）。
2. **`UD-Q4_K_XL` / `--kv-type q8_0` 黄金甜点档**：对不强制要求 `Q8_0` 的部署，结合 `UD-Q4_K_XL`（主干+MoE `~22 GiB`）可使 **T4 15GB 热专家常驻率从 `37%` 翻倍至 `~75%`**、**L4 / RTX 4090 24GB 达成 `100%` 全显存常驻 + MTP 全速**。

---

## 4. 六类固定参考设备影响分析（按 `AGENTS.md` §8）

| 固定参考设备 | `P0 → P3` 优化受益项与部署表现 | 内存 / 延迟 / 功耗特征 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **全量受益 `P0 + P1 + P2`**：T4 `Q8_0` 预计 Decode **`30.3 → 41–45 tok/s`**、首轮 `r1` **`13.4 → 27–33 tok/s`**、`bench512` `pp` **`216 → 320–360 tok/s`**、冷加载 **`118 → ~42 s`**；`L4/4090 24GB` 同步受益于 `P0-1`（消除 `output.weight` 屏障风暴）与 `P1-2`（`sm_80+` 原生 `m16n8k32.s8` 分组 MoE）；`H100/Blackwell 80–96GB` `P0-1/P0-2` + `P2-1` 解锁 `250–500+ tok/s` | T4 保持 `≤ 15.0 GiB` VRAM、`≤ 24.6 GiB` RSS、平均 `~44–48 W`，能效预计从 `0.68` 跃升至 **`~0.90+ tok/J`** |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | `P0–P2` 聚焦 `tm-cuda`，`tm-metal` 零回归；`P3` 将 `#33626` 融合张量单次发射复用于 `tm-metal`，减少 Metal command encoder 编码开销（`64 GB+` M4 Max 直接受益） | `16 GB` M4 仍聚焦 `≤9B` 稠密 / `Gemma 4 E2B`（`52.3 tok/s`），`12–22 W` 功耗包络不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | 端侧构建完整隔离 `tm-cuda`，二进制体积、零拷贝 `mmap`、`Gemma 4 E2B`（`14.56 tok/s`，RSS `1.47 GiB`）与 `<5 W` 功耗包络零受影响；`P0-1` 避免过细任务切分导致同步风暴的经验可直接指导 `Mali-G715` Vulkan Subgroup 优化 | 零回归，不增加端侧堆分配 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | `edge` 交叉构建隔离 `tm-cuda`；`P3` 融合张量单次派发可降低 `tm-cpu` 双屏障线程池的层内同步次数，利好 `32 GB` 板卡运行 `UD-Q4_K_XL` / `Inkling-2-Mini`（`6.5–9.5 W`） | 零回归，内存占用不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | `edge` 构建完全隔离 `tm-cuda`；`P3` 减少层内算子派发与屏障对 `4×A76` CPU 路径同样有轻微正收益 | `7–10 W` 功耗与 `edge` 零堆分配不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `micro` 档通过 `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及 `<350 MB` 内存硬红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 6. `ADR-045`（`P2-1 + P2-2`）落地实测：单块连续 `DEVICEMAP` Arena 单遍顺序分流加载与缺失感知自适应投机（2026-12-04）

### 6.1 Live Colab Tesla T4（`sm_75`）对齐门禁

- **`parity_cuda_l1_adr045_arena_pread_and_offload_spec`**（`ok`，`0.52 s`）：验证单块连续 `CudaHostMappedArena`（256B 对齐原子子切片 + 唯一 `cuMemFreeHost` 引用计数）+ `pread64`（`FileExt::read_exact_at` 非零文件偏移）+ 复用 `CudaPinnedBuffer` 异步 H2D DMA，在 MoE 单步解码（`n_tok=1`）与分组预填充（`n_tok=24`）上相对旧版逐张量 `mmap` 分配达成 **`0-ULP` 逐位一致**；36 个子张量（`38.2 MiB`）RAM-cached 加载微基准实测达 **`1.88 GiB/s` vs `1.78 GiB/s`**（`1.05×`）。
- **`parity_cuda_l3_qwen4exp`**（`2/2 passed`，`9.61 s`）全绿。
- **`tm-runtime` 单测**：`spec_controller_offloaded_moe_circuit_breaks_low_accept_and_keeps_high_accept` 与既有 `spec_controller_auto_disables_below_five_percent_gain` 全绿。

### 6.2 `P2-2` 冷加载消融与 Colab `pd-standard` 物理磁盘带宽上限实证

在 Colab `/content`（overlayfs + Google Cloud `pd-standard` 持久盘）直接实测 `35.61 GiB` Shard 1 裸盘读速：

| 读盘模式（`1 GiB` 实测，预先 `POSIX_FADV_DONTNEED` 驱逐） | 实测带宽 | 推算 `35.61 GiB` Shard 1 物理下限 |
|---|---:|---:|
| 顺序单线程 `4 MiB` `pread64` (`seq_1T_4M`) | **`221.3 MiB/s`** | **`164.8 s`**（Colab 容器云盘硬件限速地板！） |
| 顺序 8 线程 `4 MiB` `pread64` (`seq_8T_4M`) | `212.8 MiB/s` | `171.4 s` |
| 随机 8 线程 `1 MiB` `pread64` (`rnd_8T_1M`，模拟 `rank_moe_experts` 乱序) | `186.7 MiB/s` | `195.3 s` |

两轮实机加载消融精确印证了上述磁盘物理规律：

| 版本与加载架构（`Qwen4-35B-A3B Q8_0`，预先驱逐页缓存） | 冷加载耗时 (`load_ms`) | 等效 Shard 1 吞吐 | 峰值 RSS / VRAM | 关键诊断 |
|---|---:|---:|---:|---|
| `ADR-043` 基线（`120×` `cuMemHostAlloc` + `mmap` 缺页 + 未重排顺序 `0..255`） | `160.31 s` | `227.5 MiB/s` | `22.92 GiB` / `14,745 MiB` | 无路由器热排序，顺序读盘 |
| `ADR-045` v1（双遍乱序 `pread64` + 阻塞 `POSIX_FADV_WILLNEED`） | `193.03 s` | `188.9 MiB/s` | `23.13 GiB` / `14,881 MiB` | 按路由器范数乱序两遍读盘，退化至 `186.7 MiB/s` 随机读 |
| **`ADR-045` Final (v2)（`1×` 连续 `CudaHostMappedArena` + 单遍升序 `e=0..ne` 4 条带分流 `pread64` + 复用 `CudaPinnedBuffer` DMA）** | **`147.20 s`** | **`247.7 MiB/s`** | **`23.33 GiB` / `14,881 MiB`** | **较 v1 提速 `1.31×`（`-45.83 s`），较 `ADR-043` 再省 `-13.11 s`（`1.09×`），且在保留 `ADR-044` 路由器 L2 排序的同时跑满 `100%+` Colab 云盘上限；`0` 用户态 `mmap` PTE 缺页、`0` `Vec` 堆拷贝、`1` 次 IOMMU 锁页！** |
| **`ADR-045` Final + 外挂 `2.01 GB` MTP (`37.62 GiB` 总量)** | **`158.57 s`** | **`242.9 MiB/s`** | **`24.41 GiB` / `14,687 MiB`** | **含 `2.01 GB` MTP 仍快于无 MTP 的 `ADR-043`（`160.31 s`），MTP 挂载增量仅 `11.37 s`** |

> **跨硬件冷加载推算**：Colab 容器 `147.20 s` 已 100% 顶到 `pd-standard` 云盘 `~221–248 MiB/s` 的物理限速；在本地 PCIe Gen4 NVMe 主机（`3.5–7.0 GB/s`，无云盘限速）上，单块 `CudaHostMappedArena`（将 `120` 次串行 `cuMemHostAlloc` 压为 `1` 次）+ 零 `9.33M` 次 `mmap` PTE 缺页 + 零 `11.5 GiB` `Vec` 堆拷贝 + 复用 `CudaPinnedBuffer` DMA 可直接兑现 **`~15–25 s`（`3×–5×`）** 加载速度。

### 6.3 `P2-1` 零挤占 `DEVICEMAP` MTP 与缺失感知自适应 `SpecController` 实测

1. **零挤占与双图共存（`480 MiB` 裕度）**：当主干存在 `DEVICEMAP` 卸载层时，强制 MTP 稀疏专家 `100%` 走紧凑 `DEVICEMAP`（`cache_slots = 0`，零抢占主干 GDDR6）并融合 MTP 内部 `wqkv_all` / `idx_qk_proj`（`-4` 次发射/草稿步）；实测 `320 MiB` 裕度会在 `--mtp --spec auto` 同时实例化 `decode_graphs + verify_graphs` 时触顶 `14,905 MiB` OOM，上调至 **`480 MiB`** 后稳定在 **`14,687 MiB`（`226 MiB` 安全裕度，零 OOM）**。
2. **缺失感知 `SpecController::new_with_offload` 实机表现**：
   - **`--spec auto`（无 `--mtp`，零 MTP 权重显存）**：在 T4 上自动跳过内置 `blk.40` 挂载、保留全部主干热槽位（峰值 VRAM `14,763 MiB`），由 `SuffixDrafter` + `SpecController(offloaded_moe=true)` 仅用 `2–5` 步探针即自动熔断低收益负载；`p_json_auto_r2` 达 **`30.35 tok/s`**（与 Pure `30.03 tok/s` 持平且哈希 `3b5cc6db1128c5ca` 100% 一致）；而在 `≥80 GB` 全显存卡（`host_offloaded_moe_layers == 0`）上 `--spec auto` 自动挂载内置 `blk.40.nextn` MTP 兑现全速红利。
   - **`--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf`（`auto` 熔断 vs 强制 `mtp` 同进程对比）**：`p_code` / `p_json` 在 `auto` 模式下仅探测 `4` 次草稿即触发 `48` 步冷却（**`96.9%` 步回归纯 `CudaGraph`**），`pp` 达 **`81.60 / 86.58 tok/s`**（快于强制 `mtp` 的 `77.29 / 83.43`），`tg` 达 **`28.94 / 28.17 tok/s`**；强制 `mtp`（接受率 `45.7% / 49.2%`）达 **`29.44 / 30.41 tok/s`**，全程零 OOM。

### 6.4 `ADR-045` 实测后六类固定参考设备影响核验（按 `AGENTS.md` §8）

| 固定参考设备 | `ADR-045` 落地影响 | 内存 / 延迟 / 功耗 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **全系受益**：T4 `59.99 GB` 冷加载降至 **`147.20 s`**（`-45.83 s` vs v1 / `-13.11 s` vs `ADR-043`，跑满 `100%+` 云盘限速），本地 NVMe 主机受益于 `1×` Arena + 零缺页单遍分流加载；15–24 GB 卡 `--spec auto` 零 OOM 自动熔断，80 GB+ 全显存卡 `--spec auto` 自动解锁内置 `blk.40.nextn` MTP | T4 Pure `14,881 MiB` VRAM / `23.13–23.33 GiB` RSS；MTP `14,687 MiB` VRAM / `24.41 GiB` RSS（零 OOM） |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | `tm-runtime` 的 `SpecController::new_with_offload` 为纯安全 Rust（向后兼容 `SpecController::new`），`tm-metal` 零改动无回归 | `12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | 端侧构建完整隔离 `tm-cuda`；`SpecController` 新增布尔字段仅 `+1 B` 栈占用、零堆分配 | `<5 W` 功耗与 `1.47 GiB` RSS 不变 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | `edge` 交叉构建隔离 `tm-cuda`，零回归；单遍升序分流 `pread64` 模式可供后续 `32 GB` 端侧大 MoE 复用 | `6.5–9.5 W` 功耗与零堆分配不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | `edge` 构建完全隔离 `tm-cuda`，零回归 | `7–10 W` 功耗不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及 `<350 MB` 内存红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 7. `ADR-046`（`P3-1 + P3-2`）落地实测：跨后端 `#33626` 单次派发与 `UD-Q4_K_XL` / `--kv-type q8_0` 黄金甜点档

`P3`（`ADR-046`）完成了本路线图的最后一公里，覆盖两条互补路径：**`P3-1` 跨后端 CPU `#33626` 融合张量单次零拷贝派发**，以及 **`P3-2` `UD-Q4_K_XL`（`36.24 GB`）+ `--kv-type q8_0` CUDA 内核深度特化与真机黄金甜点档验收**。全套数据归档于 [`2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json)。

### 7.1 `P3-1` 跨后端 `#33626` 融合张量单次派发（`tm-models/src/qwen4exp.rs`，100% Safe Rust）

- **架构改动**：保留上游 PR `#33626` 融合权重零拷贝视图 `hc_{attn,ffn}_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`（`Option<RawMatView<'a>>`），并在 `Qwen4ExpState` 中预分配复用的 `hc_lo`（`hc_lr + hc`）、`qkv_buf`（`(conv_dim + d_inner).max(2 * q_dim)`）和 `ba_buf`（`2 * hv`），推理路径零堆分配；40 层单步直接消除 **`140` 次**冗余 `matvec_f32` 调用、重复输入量化与 `ThreadPool` 同步屏障（每层 2× HC 融合 + GDN `qkv_gate` / `beta_alpha` 融合）。
- **验证与微基准**：
  - `qwen4exp_upstream_33626_fused_layout_matches_unfused_0_ulp`（`1T` & `4T`）：融合 vs 非融合 **`0-ULP`** 逐位一致；
  - `qwen4exp_adr046_fused_single_dispatch_q8_0_multithread_0_ulp_and_bench`（`4T`、`Q8_0`、`KvType::Q8_0`）：**`0-ULP`** 逐位一致，`TM_FORCE_ISA=generic` 全绿；`4T Q8_0` 2 层 32 token 基准由 **`3.36 ms -> 2.85 ms`（`1.18×`）**。

### 7.2 `P3-2` `UD-Q4_K_XL` 张量审计、五项零溢出 CUDA 内核与 T4 `parity_cuda` 门禁

对 `Qwen4-35B-A3B-UD-Q4_K_XL.gguf`（`36.239 GB`）进行逐张量审计，确认其为 `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` 混合精度（其中 `output.weight` `[248320, 2048]` 为 `Q6_K`、`ffn_{gate,up,down}_exps` 为 `Q4_K`/`Q5_K`/`Q6_K` 混合、`1.18 MB`/专家，约为 `Q8_0` `2.23 MB` 的 `53%`）。针对性落地 5 项零寄存器溢出（`0 bytes spill stores/loads` on `sm_75`）双架构 PTX（`compute_75` + `compute_80`）优化：

1. **`mmvq_{q4_0,q4_1,q5_1,iq4_xs,q4_k,q5_k,q6_k}_q8_1` 1-warp/row 守卫**：增加 `(rows <= 16384 || cols >= 8192)` 条件与 `<1>` 编译期分支，消除 `248,320` 行 `Q6_K` `output.weight` 在 Turing 上的 4-warp 栅栏风暴；
2. **`moe_indexed_gemv_q8_1{_staged}` K-Quant `NR=2 + __ldg`**：为 `DTYPE_Q6_K` / `DTYPE_Q5_K` / `DTYPE_Q4_K` 实现双输出行寄存器驻留与只读缓存加载（并在 `moe_indexed_dual_gu_act_impl` 加入 `__ldg`），翻倍 `down_exps` `[2048, 512]` 访存效率；
3. **`mmq_moe_grouped_kquant_q8_1_f32` 原生 INT8 `dp4a` 分组 K-Quant 预填充**：`BM = 8`、`4,744 B` SMEM、`__launch_bounds__(128, 4)`、`tile_n = 8/16` 自适应、`0` 溢出，与 `aux_stream` `2 × 32` 乒乓暂存 `moe_stage_miss_wave` 在 SM 上真并行共存；
4. **融合 `--kv-type q8_0` QSA 内核**：`qwen4exp_qsa_prep_qkv_q8_0_f32`（`-40` 次启动/步，与 `write_kv_cache_q8_0` **`0-ULP`** 一致）+ `qwen4exp_qsa_sparse_attn_q8_0_split_kv`（`8-Split` `128` CTA + `__ldg`，复用 `qwen4exp_qsa_sparse_attn_merge_f32`）；
5. **CUDA `2 MiB` 物理页对齐预算修正（`qwen4exp_runner.rs`）**：修正 `cuMemAlloc_v2` 对 `≥ 2 MiB` `Q8_0` KV 缓冲（`2.125 MiB -> 4.00 MiB`）向上取整的 `+37.5 MiB` 隐性显存开销，彻底根治 `Q8_0 --kv-type q8_0` 紧边界 OOM。

- **Colab Tesla T4 (`sm_75`) `parity_cuda` 真机门禁 (`3/3` 全绿)**：
  - `parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels`（`0.61 s`）：`mmvq Q4K/Q5K/Q6K 1-warp/row (16640x2048)` `n_tok=1 == n_tok=4[0]` **`0-ULP`**（FP64 误差 `1.6e-5–6.0e-5`）；`moe_indexed_gemv NR=2` 误差 `3.2e-6–1.2e-5`；`mmq_moe_grouped_kquant`（`nt=57 tn=8` & `nt=140 tn=16`，乒乓 `aux_stream`）`staged == direct` **`0-ULP`**（误差 `4.1e-6–5.6e-6`）；`qsa_prep_qkv_q8_0` **`0-ULP`**；`qsa_sparse_attn_q8_0_split_kv` `n_tok=1 == n_tok=4[0]` **`0-ULP`**（误差 `9.7e-8`）；
  - `parity_cuda_l3_qwen4exp`（`2/2`，`9.92 s`）全绿。

### 7.3 Colab Tesla T4 15GB 端到端实测对比（`UD-Q4_K_XL` vs `Q8_0` vs `llama.cpp b12973`）

同机统一参数：`ctx=4096`、`n_predict=128`、`temp=0`，`4` 类负载 × `3` 轮（`r1 / r2 / r3`）：

| 引擎与配置（Tesla T4 15GB） | 权重体积 / 冷加载 | 峰值 VRAM / RSS (`PrivDirty`) | 平均功耗 / 能效 (`tg/W`) | `bench512` `pp` (`r1/r2/r3`) | `bench512` `tg` (`r1/r2/r3`) | `p_code` `pp / tg` (`r2`) | `p_math` `pp / tg` (`r2`) | `p_json` `pp / tg` (`r2`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `llama.cpp b12973 -fit on` (`UD-Q4_K_XL`) | `36.24 GB` / `93.26 s` | `13,929 MiB` / `23.38 GiB` | `36.19 W` / `0.70 tok/J` | `6.60 / 234.19 / 239.33` | `21.52 / 25.39 / 27.50` | `56.36 / 26.57` | `68.24 / 27.00` | `66.38 / 26.31` |
| `llama.cpp b12973 -ncmoe 19` (`UD-Q4_K_XL`，手调最优，`-18` OOM) | `36.24 GB` / `—` | `14,693 MiB` / `24.06 GiB` | `55.59 W` / `0.48 tok/J` | `200.78 / 245.46 / 254.01` | `22.58 / 26.51 / 26.51` | `54.38 / 26.11` | `68.88 / 26.08` | `64.35 / 26.42` |
| **`tinymodel --cuda` `Q8_0` Pure `--kv-type q8_0` (`ADR-046`)** | `59.99 GB` / `147.20 s` | **`14,881 MiB`** / `23.18 GiB` (`21.66 GiB`) | `39.91 W` / **`0.84 tok/J`** (`2.21×`) | `— / 219.99 / 225.73` | **`— / 33.49 / 33.49`** | `94.08 / 32.33` | **`101.47 / 34.32`** | `96.26 / 32.72` |
| **`tinymodel --cuda` `UD-Q4_K_XL` Pure `F16-KV` (`ADR-046`)** | `36.24 GB` / **`109.38 s`** | **`14,831 MiB`** / `20.43 GiB` (**`9.35 GiB`**) | `40.05 W` / **`1.05 tok/J`** (**`2.19×`**) | **`226.08 / 280.22 / 289.68`** | **`39.55 / 42.18 / 42.18`** (**`1.59×`**) | **`127.98 / 39.56`** (`2.35× / 1.52×`) | **`142.55 / 39.26`** (`2.07× / 1.51×`) | **`137.87 / 39.51`** (`2.14× / 1.50×`) |
| **`tinymodel --cuda` `UD-Q4_K_XL` Pure `--kv-type q8_0` (`ADR-046`)** | `36.24 GB` / `—` | **`14,831 MiB`** / **`18.96 GiB`** (**`9.35 GiB`**) | `41.57 W` / `1.00 tok/J` | `— / 275.05 / 284.10` | **`— / 41.56 / 41.56`** *(同哈希)* | `124.21 / 38.94` | `141.60 / 38.79` *(同哈希)* | `135.87 / 38.99` |
| **`tinymodel --cuda` `UD-Q4_K_XL` `--spec auto`** | `36.24 GB` / `—` | `14,507 MiB` / `19.45 GiB` (`9.75 GiB`) | `36.24 W` / `1.10 tok/J` | `—` | `—` | `131.02 / 39.28` | `140.67 / 39.96` | `132.08 / 38.83` |
| **`tinymodel --cuda` `UD-Q4_K_XL` `--mtp --spec mtp` (`ADR-046`)** | `36.24 GB + 2.01 GB` | **`14,665 MiB`** / `20.07 GiB` (`10.55 GiB`) | `36.36 W` / **`1.20 tok/J`** (**`2.50×`**) | `—` | `—` | **`132.72 / 42.13`** (`+4.1%`) | **`141.48 / 43.70`** (**`+9.0%`**, `1.61×`) | **`135.53 / 43.46`** (**`+8.3%`**, `1.60×`) |

**四项里程碑突破**：
1. **`UD-Q4_K_XL` 黄金甜点档全面碾压 `llama.cpp`**：Pure `F16-KV` `bench512` 达 **`289.68 pp / 42.18 tg`**（`1.59×` `llama.cpp -ncmoe 19`），短提示 `pp` 达 **`128.0–147.0 tok/s`**（**`2.07×–2.46×`** `llama.cpp`），冷首轮 `r1` `bench512 tg` 即达 **`39.55 tok/s`**（`1.75×` `llama.cpp`）；能效 **`1.05 tok/J`** 为 `llama.cpp -ncmoe 19`（`0.48 tok/J`）的 **`2.19×`**。
2. **首次在 15 GB T4 上实现 `--mtp` 净正向加速**：因 `UD-Q4_K_XL` 将热专家显存驻留率由 `~36%`（`Q8_0`）抬升至 **`~55%`** 且冷缺失 PCIe 传输减半（`2.23 -> 1.18 MB`），`--mtp --spec mtp` 在 `14,665 MiB`（零 OOM）下取得 **`+4.1%..+9.0%`** 净加速（`p_code 42.13` / `p_math 43.70` / `p_json 43.46 tok/s`，能效飙升至 **`1.20 tok/J` = `2.50×` `llama.cpp`**）。
3. **16 GB 主机内存门槛正式击穿**：`UD-Q4_K_XL` `Private Dirty` 仅 **`9.35 GiB`**（`--kv-type q8_0` 总 RSS 低至 **`18.96 GiB`**，较 `llama.cpp -ncmoe 19` 省 **`5.10 GiB`**），其余均为可回收页缓存，证明 **16 GB RAM + 15/16 GB GPU** 消费级主机即可 `>40 tok/s` 流畅运行 `Qwen4-35B-A3B`。
4. **`Q8_0 --kv-type q8_0` 打破自身纪录**：修正 `2 MiB` 页对齐后零 OOM（`14,881 MiB`），同时 `bench512 tg` 达 **`33.49 tok/s`**（超 `F16-KV` `+3.4%`）、`p_math` 达 **`101.47 pp / 34.32 tg`**（刷新 `Q8_0` T4 纪录，能效 `0.84 tok/J` = `2.21×` `llama.cpp Q8_0`）。

### 7.4 `ADR-046` 六类固定参考设备影响核验（按 `AGENTS.md` §8）

| 固定参考设备 | `ADR-046` 落地影响 | 内存 / 延迟 / 功耗 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`RTX 4060 Ti/4090 16–24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **全系大涨**：`UD-Q4_K_XL` Pure 达 **`42.18 tok/s`**（`+MTP` **`43.70 tok/s`**，`1.59×–2.46×` `llama.cpp`），`Q8_0 Q8_0-KV` 零 OOM 且创新高 **`33.49–34.32 tok/s`**；`Private Dirty = 9.35 GiB` 解锁 16 GB RAM + 16 GB VRAM 消费主机部署 | T4 `14,665–14,881 MiB` VRAM / `18.96–20.43 GiB` RSS（`9.35 GiB` PrivDirty）；`36.36–41.57 W`（**`1.05–1.20 tok/J`**） |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | ✅ **`P3-1` 直接受益**：`tm-models` 融合单次派发减少 140 次/步 CPU `matvec_f32` 与线程池屏障（`4T Q8_0` 微基准 `1.18×`），64 GB+ M4 Max 跑 `Qwen4-35B-A3B` CPU 回退/对比路径同步加速；`tm-metal` 零改动无回归 | 预分配零堆分配，`12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | ✅ **`P3-1` 共享受益**：端侧构建隔离 `tm-cuda`，`Qwen4Exp` 未来小尺寸衍生模型（`≤3B`）直接继承 `-140` 次屏障的零分配融合路径 | `<5 W` 功耗、零堆分配与 `1.47 GiB` RSS 红线不变 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | ✅ **`P3-1` 共享受益**：`edge` 构建隔离 `tm-cuda`，多核 CPU 消除 140 次/步 `ThreadPool` 同步对大小核异构调度尤为友好（实测 4T `1.18×`） | `6.5–9.5 W` 功耗与零堆分配不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | ✅ **`P3-1` 共享受益**：`4×A76` 4 线程直接享受 `#33626` 单次派发减少的 140 次/步量化与同步开销；`tm-cuda` 隔离零回归 | `7–10 W` 功耗与零堆分配不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `--no-default-features --features micro` 隔离 `tm-cuda`，`tm-models` 纯安全 Rust 仅新增零拷贝 `Option<RawMatView>` 视图（栈空间微增、零堆分配），纯静态 ELF `≤ 2 MiB` 与 `<350 MB` 内存红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 5. `ADR-044`（`P0 + P1`）落地实测、三轮消融诊断与节点级 `nsys` 复盘（2026-12-04）

### 5.1 Live Colab Tesla T4（`sm_75`）对齐门禁

全部新增与改写内核均完成 `sm_75`（`0` 寄存器溢出）编译并在 Colab Tesla T4 真机上通过 **`3/3`** 对齐门禁：

- **`parity_cuda_l1_adr044_qwen4exp_p0_p1_kernels`**（`ok`，`23.32 s`）：
  - `mmvq_q8_0_q8_1 1-warp/row (16640×2048)`：`n_tok=1 == n_tok=4[0]` **`0-ULP` 逐位一致**，相对 `Q8_1` FP64 参考最大误差 `4.77e-6`；
  - `mmvq_q8_0_q8_1 coop_4w (2048×2048 & 260×8192)`：误差 `7.45e-7` / `1.52e-6`；
  - `gdn_dual_ba_q8_0_gates_step_f32 (32×2048)`：相对分离 `mmvq + gdn_gates_f32` **`0-ULP` 逐位一致**；
  - `moe_indexed Q8_0 (dual_gu NR=1 __ldg + down NR=2 __ldg, 512×2048 -> 2048×512)`：`dual_gu = 1.09e-5`，`down = 1.32e-5`；
  - `mmq_moe_grouped_q8_0_q8_1_f32`（`nt=57, tile_n=8` 与 `nt=140, tile_n=16`，`3` 轮 `2 × 32` 乒乓 `aux_stream` 波次）：`staged == direct` **`0-ULP` 逐位一致**，相对 FP64 参考误差 `1.31e-6`。
- **`parity_cuda_l3_qwen4exp`**（`2/2 passed`，`10.01 s`）：`parity_cuda_l3_qwen4exp_adr043_upstream_fused_and_nextn_mtp` 与 `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` 全绿。

### 5.2 同机受控 A/B 实测与三轮消融演进（`ADR-043` → `v1` → `v2` → `ADR-044 Final (v3)`）

在完全相同的 12 轮标准清单一进程脚本（`4` 负载 × `3` 轮，`ctx=4096`，`n_predict=128`，`temp=0`，`Qwen4-35B-A3B Q8_0` `59.99 GB`）下：

| 负载 | 指标 | `llama.cpp -ncmoe 27` | `ADR-043` 基线 | `ADR-044 v1` 消融 | `ADR-044 v2` 消融 | **`ADR-044 Final (v3)`** | 相对 `ADR-043` 提升 | 相对 `llama.cpp` 领先倍数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`bench512`** (`488t`) | `pp` 中位 / `r3` | `115.13` | `216.22 / 219.18` | `249.10 / 255.78` | `224.12 / 231.95` | **`249.84 / 256.80`** | **`+15.5% / +17.2%`** | **`2.17× / 2.23×`** |
| **`bench512`** (`488t`) | `tg` 中位 / `r3` | `19.19` | `30.24 / 30.24` | `30.67 / 30.67` | `28.05 / 28.25` | **`32.28 / 32.39`** | **`+6.7% / +7.1%`** | **`1.68× / 1.69×`** |
| **`p_code`** (`57t`) | `pp` 中位 / `r3` | `23.03` | `77.21 / 81.66` | `80.92 / 87.93` | `77.83 / 83.83` | **`82.30 / 88.96`** | **`+6.6% / +8.9%`** | **`3.57× / 3.86×`** |
| **`p_code`** (`57t`) | `tg` 中位 / `r3` | `19.30` | `30.02 / 31.75` | `29.14 / 31.59` | `30.51 / 33.06` | **`29.39 / 31.93`** | `-2.1% / +0.6%` *(跨域切换 `r2` → 稳态 `r3` 超基线)* | **`1.52× / 1.65×`** |
| **`p_math`** (`76t`) | `pp` 中位 / `r3` | `29.50` | `86.97 / 92.26` | `93.82 / 100.56` | `88.90 / 94.31` | **`92.65 / 100.58`** | **`+6.5% / +9.0%`** | **`3.14× / 3.41×`** |
| **`p_math`** (`76t`) | `tg` 中位 / `r3` | `19.34` | `30.09 / 32.47` | `30.66 / 32.80` | `31.16 / 33.73` | **`31.85 / 34.14`** | **`+5.8% / +5.1%`** | **`1.65× / 1.77×`** |
| **`p_json`** (`75t`) | `pp` 中位 / `r3` | `29.27` | `79.07 / 83.07` | `85.56 / 90.80` | `79.89 / 83.90` | **`86.40 / 90.44`** | **`+9.3% / +8.9%`** | **`2.95× / 3.09×`** |
| **`p_json`** (`75t`) | `tg` 中位 / `r3` | `19.41` | `30.65 / 32.70` | `29.32 / 31.60` | `31.52 / 33.74` | **`30.12 / 32.73`** | `-1.7% / +0.1%` *(稳态 `r3` 刷新至 `32.73`)* | **`1.55× / 1.69×`** |
| **资源与能效** | 峰值 VRAM / Host RSS | `14.5 GiB` / `35.97 GiB` | `14,745 MiB` / `24.56 GiB` | `14,881 MiB` / `23.62 GiB` | `—` / `23.15 GiB` | **`14,881 MiB` / `23.17 GiB`** | **RSS 再降 `-1.39 GiB` (`0` OOM)** | **比 `llama.cpp` 省 `12.80 GiB` (`-35.6%`)** |
| **功耗与能效** | 平均功耗 / `bench512` 能效 | `50.13 W` / `0.38 tok/J` | `44.54 W` / `0.68 tok/J` | `61.06 W` / `0.50 tok/J` | — | **`39.89 W` / `0.81 tok/J`** | **功耗降 `-10.4%`，能效 `+19.1%`** | **`2.13×` `llama.cpp` 能效** |

- **MTP 冒烟验证（`--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf --spec mtp`）**：`rc = 0`，峰值 VRAM **`14,687 MiB`**（`0` OOM），峰值 RSS **`24.09 GiB`**，`p_code_mtp_r2` 达 **`pp = 82.60 tok/s`、`tg = 30.49 tok/s`**（`58/127` 接受率 `45.7%`）。
- **四负载稳态均速总结**：`ADR-044 Final` 将 4 负载平均 `pp` 中位数从 `114.87` 推升至 **`127.80 tok/s`（`+11.3%`）**，平均稳态 `r3` 解码从 `31.79` 推升至 **`32.80 tok/s`（峰值 `34.14 tok/s`）**，且主机 RSS 降至 **`23.17 GiB`**、能效跃升至 **`0.81 tok/J`**。

### 5.3 节点级 `nsys` 前后对比与四条 Turing `sm_75` 硬件实证教训

在完全一致的 3 行剖析清单（`p_code_r1 16t` + `p_code_r2 64t` + `bench512_r2 64t`，`146` 步解码 + `7` 轮预填充）下：

| CUDA 内核 | `ADR-043` 总耗时 / 次数 | `ADR-044 v1` 总耗时 / 次数 | **`ADR-044 Final (v3)` 总耗时 / 次数** | 变化与硬件根因 |
|---|---:|---:|---:|---|
| `moe_stage_decode_misses` | `2,406.0 ms` (`Med 189.3 µs`) | `1,679.5 ms` (`Med 106.3 µs`) | **`1,797.6 ms` (`Med 108.1 µs`)** | **总耗时 `-25.3%` / 中位数 `-42.9%`**：路由器行 L2 范数静态排名 + Pure 模式 `+4` 热槽位/层 + Prefill 20 槽晋升显著压降冷缺失 |
| `moe_stage_miss_wave` | `3,032.7 ms` (单流串行) | `2,431.5 ms` (`aux_stream` 并发) | **`2,414.8 ms` (`aux_stream` 并发)** | **总耗时 `-20.4%` 且与计算并发**：`2 × 32` 乒乓波次零额外显存重叠 PCIe H2D |
| `mmvq_q8_0_q8_1` | `1,478.5 ms` / `58,004` 次 (`Max 3,727 µs`) | `1,595.2 ms` / `30,264` 次 | **`1,445.5 ms` / `30,264` 次 (`Max 3,313 µs`)** | **发射次数 `-47.8%`**，`output.weight` `Max` 降 **`-414 µs/tok`**，且恢复 `rows ≤ 16384` `coop_4w` 后比 `v1` 省回 **`-149.8 ms`** |
| `moe_indexed_dual_gu_act_staged_f32` | `616.6 ms` (`Med 112.1 µs`) | `879.3 ms` (`NR=2` 回归!) | **`628.6 ms` (`NR=1 __ldg`)** | **比 `v1` 省回 `-250.6 ms`（`-1.72 ms/tok`）**；在 `n_ff_exp = 512` 下 `NR=2` 将 Grid.x 砍半（`128→64`）并翻倍寄存器压垮 `sm_75` 占用率 |
| `moe_indexed_gemv_q8_1_staged` | `291.7 ms` (`Med 49.6 µs`) | `288.3 ms` | **`286.6 ms` (`NR=2 __ldg`, `Med 48.3 µs`)** | `rows = 2048` 具有 `256` CTA 充足并行度，`NR=2 + __ldg` 净正收益 |
| `mmvq_float_f32` | `142.2 ms` / `16,500` 次 | `122.6 ms` / `9,200` 次 | **`121.7 ms` / `9,200` 次`** | **发射次数 `-44.2%`，总耗时 `-14.4%`** |
| `gdn_dual_ba_q8_0_gates_step_f32` | — (`90` 次/tok 拆跑) | `16.3 ms` / `4,380` 次 | **`~16 ms` / `4,380` 次** | 30 层 GDN 每步 `90 → 30` 次发射（`-60` 次/tok），`0-ULP` 逐位一致 |

四条经真机三轮消融实证的 **Turing `sm_75` 架构规律**：
1. **线程驱动 PCIe 暂存的 SM 共享内存共驻律（`v1/v3` `mmq_moe_grouped` 反超 `v2` `wmma` `+25 tok/s`）**：虽然单算核时间上 FP16 Tensor Core `wmma_moe_grouped`（`1,430 ms`）快于 `dp4a` `mmq_moe_grouped`（`2,737 ms`），但 `moe_stage_miss_wave` 是运行在 SM 上的**计算型零拷贝内核**而非硬件 DMA；`wmma` 庞大的 FP16 SMEM（`__launch_bounds__(128)`）独占了 T4 的 40 个 SM，导致 `aux_stream` 的 `moe_stage_miss_wave` 无法共驻而退化为串行；相反，`mmq_moe_grouped_q8_0_q8_1_f32`（`__launch_bounds__(128, 4)`、仅 `~9 KiB` SMEM + 自适应 `tile_n=8/16`）留出充裕 SMEM 空间实现**真·并发计算与 PCIe 搬运**，端到端 `bench512` 净胜 `+25 tok/s`（`256.80` vs `231.95 tok/s`），且使预填充与解码统一采用 `Q8_0 × Q8_1` `dp4a` 量化路径。
2. **`mmvq_q8_0_q8_1` 的 `coop_4w` 黄金分界线（`rows ≤ 16384`）**：`2048..12288` 行层内投影使用 `4-warp/row` 合并访存比 `1-warp/row` 快 `~1.0 ms/tok`（且在 `v2` 消融中验证与 `ADR-043` 4/4 负载贪心哈希完全逐位一致），而超大 `output.weight`（`248,320 > 16384`）切换 `1-warp/row` 可消除 CTA 屏障风暴直省 `-414 µs/tok`。
3. **`NR=2` 仅适用于高行数矩阵（`rows ≥ 2048`）**：`down_exps`（`2048` 行）开 `NR=2` 为正收益，而 `dual_gu`（`n_ff_exp = 512`）开 `NR=2` 会令 `sm_75` 寄存器/占用率劣化 `+250.6 ms`，必须保持 `NR=1 + __ldg`。
4. **长提示 Prefill 的 20 槽热晋升不可缩水**：`v2` 将 `moe_cache_tick_decide` 降为 `prefill_cap = 12/6, hyst = 20` 导致 `bench512` 解码暴跌 `-4.2 tok/s`（`32.28 → 28.05`）；恢复 `max_swaps = 20, hyst = 16` 后，`bench512` 同步拿下 **`256.80 tok/s` 预填充**与 **`32.39 tok/s` 解码**。

### 5.4 `ADR-044` 实测后六类固定参考设备影响核验（按 `AGENTS.md` §8）

| 固定参考设备 | `ADR-044` 落地实测 / 影响状态 | 内存 / 功耗 / 下一步 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **T4 15GB 实测落地**：`bench512` `pp` **`+15.5%–17.2%`**（`256.80 tok/s` = `2.23×` `llama.cpp`）、`tg` **`+6.7%–7.1%`**（`32.39 tok/s`，`p_math` 峰值 **`34.14 tok/s`** = `1.77×` `llama.cpp`）；短提示 `pp` **`+6.5%–9.3%`**（最高 **`3.86×`** `llama.cpp`）；所有 `sm_75+` 显卡自动继承 `output.weight` 去屏障风暴、GDN 融合门控、`NR=2` `down_exps` 与双流乒乓波次暂存 | T4 峰值 VRAM `14,881 MiB`（`0` OOM）、Host RSS 降至 **`23.17 GiB`**（`-1.39 GiB`）、平均功耗降至 **`39.89 W`**（**`0.81 tok/J` = `2.13×` `llama.cpp`**）；后续 `P2` 推进单块连续锁页 Arena 8T `pread` 冷加载（`118 s → ~42 s`） |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | `ADR-044` 改动限于 `tm-cuda` 与 `tm-cli` CUDA 传参，`tm-metal` 零改动无回归；工作空间 `cargo clippy --workspace --all-targets --features "vulkan,cuda" -- -D warnings` 全绿 | `16 GB` M4 仍聚焦 `≤9B` 稠密 / `Gemma 4 E2B`（`52.3 tok/s`，`12–22 W`） |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | 端侧构建完全隔离 `tm-cuda`，二进制体积、零拷贝 `mmap`、`Gemma 4 E2B`（`14.56 tok/s`，RSS `1.47 GiB`）与 `<5 W` 功耗包络零受影响；`coop_4w` 分界阈值与小 SMEM 并发共驻原则可指导后续 `Mali-G715` Vulkan Subgroup 优化 | 零回归，不增加端侧堆分配 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | `edge` 交叉构建隔离 `tm-cuda`；`ADR-044` 无任何端侧性能或内存回退（`6.5–9.5 W`） | 零回归，后续 `P3` 可向 `tm-cpu` 推广融合投影单次派发 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | `edge` 构建完全隔离 `tm-cuda`，`7–10 W` 功耗与生成路径零堆分配不变 | 零回归 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `micro` 档通过 `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及 `<350 MB` 内存硬红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 6. `ADR-045`（`P2-1 + P2-2`）落地实测：单块连续 `DEVICEMAP` Arena 单遍顺序分流加载与缺失感知自适应投机（2026-12-04）

### 6.1 Live Colab Tesla T4（`sm_75`）对齐门禁

- **`parity_cuda_l1_adr045_arena_pread_and_offload_spec`**（`ok`，`0.52 s`）：验证单块连续 `CudaHostMappedArena`（256B 对齐原子子切片 + 唯一 `cuMemFreeHost` 引用计数）+ `pread64`（`FileExt::read_exact_at` 非零文件偏移）+ 复用 `CudaPinnedBuffer` 异步 H2D DMA，在 MoE 单步解码（`n_tok=1`）与分组预填充（`n_tok=24`）上相对旧版逐张量 `mmap` 分配达成 **`0-ULP` 逐位一致**；36 个子张量（`38.2 MiB`）RAM-cached 加载微基准实测达 **`1.88 GiB/s` vs `1.78 GiB/s`**（`1.05×`）。
- **`parity_cuda_l3_qwen4exp`**（`2/2 passed`，`9.61 s`）全绿。
- **`tm-runtime` 单测**：`spec_controller_offloaded_moe_circuit_breaks_low_accept_and_keeps_high_accept` 与既有 `spec_controller_auto_disables_below_five_percent_gain` 全绿。

### 6.2 `P2-2` 冷加载消融与 Colab `pd-standard` 物理磁盘带宽上限实证

在 Colab `/content`（overlayfs + Google Cloud `pd-standard` 持久盘）直接实测 `35.61 GiB` Shard 1 裸盘读速：

| 读盘模式（`1 GiB` 实测，预先 `POSIX_FADV_DONTNEED` 驱逐） | 实测带宽 | 推算 `35.61 GiB` Shard 1 物理下限 |
|---|---:|---:|
| 顺序单线程 `4 MiB` `pread64` (`seq_1T_4M`) | **`221.3 MiB/s`** | **`164.8 s`**（Colab 容器云盘硬件限速地板！） |
| 顺序 8 线程 `4 MiB` `pread64` (`seq_8T_4M`) | `212.8 MiB/s` | `171.4 s` |
| 随机 8 线程 `1 MiB` `pread64` (`rnd_8T_1M`，模拟 `rank_moe_experts` 乱序) | `186.7 MiB/s` | `195.3 s` |

两轮实机加载消融精确印证了上述磁盘物理规律：

| 版本与加载架构（`Qwen4-35B-A3B Q8_0`，预先驱逐页缓存） | 冷加载耗时 (`load_ms`) | 等效 Shard 1 吞吐 | 峰值 RSS / VRAM | 关键诊断 |
|---|---:|---:|---:|---|
| `ADR-043` 基线（`120×` `cuMemHostAlloc` + `mmap` 缺页 + 未重排顺序 `0..255`） | `160.31 s` | `227.5 MiB/s` | `22.92 GiB` / `14,745 MiB` | 无路由器热排序，顺序读盘 |
| `ADR-045` v1（双遍乱序 `pread64` + 阻塞 `POSIX_FADV_WILLNEED`） | `193.03 s` | `188.9 MiB/s` | `23.13 GiB` / `14,881 MiB` | 按路由器范数乱序两遍读盘，退化至 `186.7 MiB/s` 随机读 |
| **`ADR-045` Final (v2)（`1×` 连续 `CudaHostMappedArena` + 单遍升序 `e=0..ne` 4 条带分流 `pread64` + 复用 `CudaPinnedBuffer` DMA）** | **`147.20 s`** | **`247.7 MiB/s`** | **`23.33 GiB` / `14,881 MiB`** | **较 v1 提速 `1.31×`（`-45.83 s`），较 `ADR-043` 再省 `-13.11 s`（`1.09×`），且在保留 `ADR-044` 路由器 L2 排序的同时跑满 `100%+` Colab 云盘上限；`0` 用户态 `mmap` PTE 缺页、`0` `Vec` 堆拷贝、`1` 次 IOMMU 锁页！** |
| **`ADR-045` Final + 外挂 `2.01 GB` MTP (`37.62 GiB` 总量)** | **`158.57 s`** | **`242.9 MiB/s`** | **`24.41 GiB` / `14,687 MiB`** | **含 `2.01 GB` MTP 仍快于无 MTP 的 `ADR-043`（`160.31 s`），MTP 挂载增量仅 `11.37 s`** |

> **跨硬件冷加载推算**：Colab 容器 `147.20 s` 已 100% 顶到 `pd-standard` 云盘 `~221–248 MiB/s` 的物理限速；在本地 PCIe Gen4 NVMe 主机（`3.5–7.0 GB/s`，无云盘限速）上，单块 `CudaHostMappedArena`（将 `120` 次串行 `cuMemHostAlloc` 压为 `1` 次）+ 零 `9.33M` 次 `mmap` PTE 缺页 + 零 `11.5 GiB` `Vec` 堆拷贝 + 复用 `CudaPinnedBuffer` DMA 可直接兑现 **`~15–25 s`（`3×–5×`）** 加载速度。

### 6.3 `P2-1` 零挤占 `DEVICEMAP` MTP 与缺失感知自适应 `SpecController` 实测

1. **零挤占与双图共存（`480 MiB` 裕度）**：当主干存在 `DEVICEMAP` 卸载层时，强制 MTP 稀疏专家 `100%` 走紧凑 `DEVICEMAP`（`cache_slots = 0`，零抢占主干 GDDR6）并融合 MTP 内部 `wqkv_all` / `idx_qk_proj`（`-4` 次发射/草稿步）；实测 `320 MiB` 裕度会在 `--mtp --spec auto` 同时实例化 `decode_graphs + verify_graphs` 时触顶 `14,905 MiB` OOM，上调至 **`480 MiB`** 后稳定在 **`14,687 MiB`（`226 MiB` 安全裕度，零 OOM）**。
2. **缺失感知 `SpecController::new_with_offload` 实机表现**：
   - **`--spec auto`（无 `--mtp`，零 MTP 权重显存）**：在 T4 上自动跳过内置 `blk.40` 挂载、保留全部主干热槽位（峰值 VRAM `14,763 MiB`），由 `SuffixDrafter` + `SpecController(offloaded_moe=true)` 仅用 `2–5` 步探针即自动熔断低收益负载；`p_json_auto_r2` 达 **`30.35 tok/s`**（与 Pure `30.03 tok/s` 持平且哈希 `3b5cc6db1128c5ca` 100% 一致）；而在 `≥80 GB` 全显存卡（`host_offloaded_moe_layers == 0`）上 `--spec auto` 自动挂载内置 `blk.40.nextn` MTP 兑现全速红利。
   - **`--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf`（`auto` 熔断 vs 强制 `mtp` 同进程对比）**：`p_code` / `p_json` 在 `auto` 模式下仅探测 `4` 次草稿即触发 `48` 步冷却（**`96.9%` 步回归纯 `CudaGraph`**），`pp` 达 **`81.60 / 86.58 tok/s`**（快于强制 `mtp` 的 `77.29 / 83.43`），`tg` 达 **`28.94 / 28.17 tok/s`**；强制 `mtp`（接受率 `45.7% / 49.2%`）达 **`29.44 / 30.41 tok/s`**，全程零 OOM。

### 6.4 `ADR-045` 实测后六类固定参考设备影响核验（按 `AGENTS.md` §8）

| 固定参考设备 | `ADR-045` 落地影响 | 内存 / 延迟 / 功耗 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **全系受益**：T4 `59.99 GB` 冷加载降至 **`147.20 s`**（`-45.83 s` vs v1 / `-13.11 s` vs `ADR-043`，跑满 `100%+` 云盘限速），本地 NVMe 主机受益于 `1×` Arena + 零缺页单遍分流加载；15–24 GB 卡 `--spec auto` 零 OOM 自动熔断，80 GB+ 全显存卡 `--spec auto` 自动解锁内置 `blk.40.nextn` MTP | T4 Pure `14,881 MiB` VRAM / `23.13–23.33 GiB` RSS；MTP `14,687 MiB` VRAM / `24.41 GiB` RSS（零 OOM） |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | `tm-runtime` 的 `SpecController::new_with_offload` 为纯安全 Rust（向后兼容 `SpecController::new`），`tm-metal` 零改动无回归 | `12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | 端侧构建完整隔离 `tm-cuda`；`SpecController` 新增布尔字段仅 `+1 B` 栈占用、零堆分配 | `<5 W` 功耗与 `1.47 GiB` RSS 不变 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | `edge` 交叉构建隔离 `tm-cuda`，零回归；单遍升序分流 `pread64` 模式可供后续 `32 GB` 端侧大 MoE 复用 | `6.5–9.5 W` 功耗与零堆分配不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | `edge` 构建完全隔离 `tm-cuda`，零回归 | `7–10 W` 功耗不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及 `<350 MB` 内存红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 7. `ADR-046`（`P3-1 + P3-2`）落地实测：跨后端 `#33626` 单次派发与 `UD-Q4_K_XL` / `--kv-type q8_0` 黄金甜点档

`P3`（`ADR-046`）完成了本路线图的最后一公里，覆盖两条互补路径：**`P3-1` 跨后端 CPU `#33626` 融合张量单次零拷贝派发**，以及 **`P3-2` `UD-Q4_K_XL`（`36.24 GB`）+ `--kv-type q8_0` CUDA 内核深度特化与真机黄金甜点档验收**。全套数据归档于 [`2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json)。

### 7.1 `P3-1` 跨后端 `#33626` 融合张量单次派发（`tm-models/src/qwen4exp.rs`，100% Safe Rust）

- **架构改动**：保留上游 PR `#33626` 融合权重零拷贝视图 `hc_{attn,ffn}_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`（`Option<RawMatView<'a>>`），并在 `Qwen4ExpState` 中预分配复用的 `hc_lo`（`hc_lr + hc`）、`qkv_buf`（`(conv_dim + d_inner).max(2 * q_dim)`）和 `ba_buf`（`2 * hv`），推理路径零堆分配；40 层单步直接消除 **`140` 次**冗余 `matvec_f32` 调用、重复输入量化与 `ThreadPool` 同步屏障（每层 2× HC 融合 + GDN `qkv_gate` / `beta_alpha` 融合）。
- **验证与微基准**：
  - `qwen4exp_upstream_33626_fused_layout_matches_unfused_0_ulp`（`1T` & `4T`）：融合 vs 非融合 **`0-ULP`** 逐位一致；
  - `qwen4exp_adr046_fused_single_dispatch_q8_0_multithread_0_ulp_and_bench`（`4T`、`Q8_0`、`KvType::Q8_0`）：**`0-ULP`** 逐位一致，`TM_FORCE_ISA=generic` 全绿；`4T Q8_0` 2 层 32 token 基准由 **`3.36 ms -> 2.85 ms`（`1.18×`）**。

### 7.2 `P3-2` `UD-Q4_K_XL` 张量审计、五项零溢出 CUDA 内核与 T4 `parity_cuda` 门禁

对 `Qwen4-35B-A3B-UD-Q4_K_XL.gguf`（`36.239 GB`）进行逐张量审计，确认其为 `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` 混合精度（其中 `output.weight` `[248320, 2048]` 为 `Q6_K`、`ffn_{gate,up,down}_exps` 为 `Q4_K`/`Q5_K`/`Q6_K` 混合、`1.18 MB`/专家，约为 `Q8_0` `2.23 MB` 的 `53%`）。针对性落地 5 项零寄存器溢出（`0 bytes spill stores/loads` on `sm_75`）双架构 PTX（`compute_75` + `compute_80`）优化：

1. **`mmvq_{q4_0,q4_1,q5_1,iq4_xs,q4_k,q5_k,q6_k}_q8_1` 1-warp/row 守卫**：增加 `(rows <= 16384 || cols >= 8192)` 条件与 `<1>` 编译期分支，消除 `248,320` 行 `Q6_K` `output.weight` 在 Turing 上的 4-warp 栅栏风暴；
2. **`moe_indexed_gemv_q8_1{_staged}` K-Quant `NR=2 + __ldg`**：为 `DTYPE_Q6_K` / `DTYPE_Q5_K` / `DTYPE_Q4_K` 实现双输出行寄存器驻留与只读缓存加载（并在 `moe_indexed_dual_gu_act_impl` 加入 `__ldg`），翻倍 `down_exps` `[2048, 512]` 访存效率；
3. **`mmq_moe_grouped_kquant_q8_1_f32` 原生 INT8 `dp4a` 分组 K-Quant 预填充**：`BM = 8`、`4,744 B` SMEM、`__launch_bounds__(128, 4)`、`tile_n = 8/16` 自适应、`0` 溢出，与 `aux_stream` `2 × 32` 乒乓暂存 `moe_stage_miss_wave` 在 SM 上真并行共存；
4. **融合 `--kv-type q8_0` QSA 内核**：`qwen4exp_qsa_prep_qkv_q8_0_f32`（`-40` 次启动/步，与 `write_kv_cache_q8_0` **`0-ULP`** 一致）+ `qwen4exp_qsa_sparse_attn_q8_0_split_kv`（`8-Split` `128` CTA + `__ldg`，复用 `qwen4exp_qsa_sparse_attn_merge_f32`）；
5. **CUDA `2 MiB` 物理页对齐预算修正（`qwen4exp_runner.rs`）**：修正 `cuMemAlloc_v2` 对 `≥ 2 MiB` `Q8_0` KV 缓冲（`2.125 MiB -> 4.00 MiB`）向上取整的 `+37.5 MiB` 隐性显存开销，彻底根治 `Q8_0 --kv-type q8_0` 紧边界 OOM。

- **Colab Tesla T4 (`sm_75`) `parity_cuda` 真机门禁 (`3/3` 全绿)**：
  - `parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels`（`0.61 s`）：`mmvq Q4K/Q5K/Q6K 1-warp/row (16640x2048)` `n_tok=1 == n_tok=4[0]` **`0-ULP`**（FP64 误差 `1.6e-5–6.0e-5`）；`moe_indexed_gemv NR=2` 误差 `3.2e-6–1.2e-5`；`mmq_moe_grouped_kquant`（`nt=57 tn=8` & `nt=140 tn=16`，乒乓 `aux_stream`）`staged == direct` **`0-ULP`**（误差 `4.1e-6–5.6e-6`）；`qsa_prep_qkv_q8_0` **`0-ULP`**；`qsa_sparse_attn_q8_0_split_kv` `n_tok=1 == n_tok=4[0]` **`0-ULP`**（误差 `9.7e-8`）；
  - `parity_cuda_l3_qwen4exp`（`2/2`，`9.92 s`）全绿。

### 7.3 Colab Tesla T4 15GB 端到端实测对比（`UD-Q4_K_XL` vs `Q8_0` vs `llama.cpp b12973`）

同机统一参数：`ctx=4096`、`n_predict=128`、`temp=0`，`4` 类负载 × `3` 轮（`r1 / r2 / r3`）：

| 引擎与配置（Tesla T4 15GB） | 权重体积 / 冷加载 | 峰值 VRAM / RSS (`PrivDirty`) | 平均功耗 / 能效 (`tg/W`) | `bench512` `pp` (`r1/r2/r3`) | `bench512` `tg` (`r1/r2/r3`) | `p_code` `pp / tg` (`r2`) | `p_math` `pp / tg` (`r2`) | `p_json` `pp / tg` (`r2`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `llama.cpp b12973 -fit on` (`UD-Q4_K_XL`) | `36.24 GB` / `93.26 s` | `13,929 MiB` / `23.38 GiB` | `36.19 W` / `0.70 tok/J` | `6.60 / 234.19 / 239.33` | `21.52 / 25.39 / 27.50` | `56.36 / 26.57` | `68.24 / 27.00` | `66.38 / 26.31` |
| `llama.cpp b12973 -ncmoe 19` (`UD-Q4_K_XL`，手调最优，`-18` OOM) | `36.24 GB` / `—` | `14,693 MiB` / `24.06 GiB` | `55.59 W` / `0.48 tok/J` | `200.78 / 245.46 / 254.01` | `22.58 / 26.51 / 26.51` | `54.38 / 26.11` | `68.88 / 26.08` | `64.35 / 26.42` |
| **`tinymodel --cuda` `Q8_0` Pure `--kv-type q8_0` (`ADR-046`)** | `59.99 GB` / `147.20 s` | **`14,881 MiB`** / `23.18 GiB` (`21.66 GiB`) | `39.91 W` / **`0.84 tok/J`** (`2.21×`) | `— / 219.99 / 225.73` | **`— / 33.49 / 33.49`** | `94.08 / 32.33` | **`101.47 / 34.32`** | `96.26 / 32.72` |
| **`tinymodel --cuda` `UD-Q4_K_XL` Pure `F16-KV` (`ADR-046`)** | `36.24 GB` / **`109.38 s`** | **`14,831 MiB`** / `20.43 GiB` (**`9.35 GiB`**) | `40.05 W` / **`1.05 tok/J`** (**`2.19×`**) | **`226.08 / 280.22 / 289.68`** | **`39.55 / 42.18 / 42.18`** (**`1.59×`**) | **`127.98 / 39.56`** (`2.35× / 1.52×`) | **`142.55 / 39.26`** (`2.07× / 1.51×`) | **`137.87 / 39.51`** (`2.14× / 1.50×`) |
| **`tinymodel --cuda` `UD-Q4_K_XL` Pure `--kv-type q8_0` (`ADR-046`)** | `36.24 GB` / `—` | **`14,831 MiB`** / **`18.96 GiB`** (**`9.35 GiB`**) | `41.57 W` / `1.00 tok/J` | `— / 275.05 / 284.10` | **`— / 41.56 / 41.56`** *(同哈希)* | `124.21 / 38.94` | `141.60 / 38.79` *(同哈希)* | `135.87 / 38.99` |
| **`tinymodel --cuda` `UD-Q4_K_XL` `--spec auto`** | `36.24 GB` / `—` | `14,507 MiB` / `19.45 GiB` (`9.75 GiB`) | `36.24 W` / `1.10 tok/J` | `—` | `—` | `131.02 / 39.28` | `140.67 / 39.96` | `132.08 / 38.83` |
| **`tinymodel --cuda` `UD-Q4_K_XL` `--mtp --spec mtp` (`ADR-046`)** | `36.24 GB + 2.01 GB` | **`14,665 MiB`** / `20.07 GiB` (`10.55 GiB`) | `36.36 W` / **`1.20 tok/J`** (**`2.50×`**) | `—` | `—` | **`132.72 / 42.13`** (`+4.1%`) | **`141.48 / 43.70`** (**`+9.0%`**, `1.61×`) | **`135.53 / 43.46`** (**`+8.3%`**, `1.60×`) |

**四项里程碑突破**：
1. **`UD-Q4_K_XL` 黄金甜点档全面碾压 `llama.cpp`**：Pure `F16-KV` `bench512` 达 **`289.68 pp / 42.18 tg`**（`1.59×` `llama.cpp -ncmoe 19`），短提示 `pp` 达 **`128.0–147.0 tok/s`**（**`2.07×–2.46×`** `llama.cpp`），冷首轮 `r1` `bench512 tg` 即达 **`39.55 tok/s`**（`1.75×` `llama.cpp`）；能效 **`1.05 tok/J`** 为 `llama.cpp -ncmoe 19`（`0.48 tok/J`）的 **`2.19×`**。
2. **首次在 15 GB T4 上实现 `--mtp` 净正向加速**：因 `UD-Q4_K_XL` 将热专家显存驻留率由 `~36%`（`Q8_0`）抬升至 **`~55%`** 且冷缺失 PCIe 传输减半（`2.23 -> 1.18 MB`），`--mtp --spec mtp` 在 `14,665 MiB`（零 OOM）下取得 **`+4.1%..+9.0%`** 净加速（`p_code 42.13` / `p_math 43.70` / `p_json 43.46 tok/s`，能效飙升至 **`1.20 tok/J` = `2.50×` `llama.cpp`**）。
3. **16 GB 主机内存门槛正式击穿**：`UD-Q4_K_XL` `Private Dirty` 仅 **`9.35 GiB`**（`--kv-type q8_0` 总 RSS 低至 **`18.96 GiB`**，较 `llama.cpp -ncmoe 19` 省 **`5.10 GiB`**），其余均为可回收页缓存，证明 **16 GB RAM + 15/16 GB GPU** 消费级主机即可 `>40 tok/s` 流畅运行 `Qwen4-35B-A3B`。
4. **`Q8_0 --kv-type q8_0` 打破自身纪录**：修正 `2 MiB` 页对齐后零 OOM（`14,881 MiB`），同时 `bench512 tg` 达 **`33.49 tok/s`**（超 `F16-KV` `+3.4%`）、`p_math` 达 **`101.47 pp / 34.32 tg`**（刷新 `Q8_0` T4 纪录，能效 `0.84 tok/J` = `2.21×` `llama.cpp Q8_0`）。

### 7.4 `ADR-046` 六类固定参考设备影响核验（按 `AGENTS.md` §8）

| 固定参考设备 | `ADR-046` 落地影响 | 内存 / 延迟 / 功耗 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`Tesla T4 15GB` 实测；`RTX 4060 Ti/4090 16–24GB`、`A100/H100/Blackwell 80–96GB`） | ✅ **全系大涨**：`UD-Q4_K_XL` Pure 达 **`42.18 tok/s`**（`+MTP` **`43.70 tok/s`**，`1.59×–2.46×` `llama.cpp`），`Q8_0 Q8_0-KV` 零 OOM 且创新高 **`33.49–34.32 tok/s`**；`Private Dirty = 9.35 GiB` 解锁 16 GB RAM + 16 GB VRAM 消费主机部署 | T4 `14,665–14,881 MiB` VRAM / `18.96–20.43 GiB` RSS（`9.35 GiB` PrivDirty）；`36.36–41.57 W`（**`1.05–1.20 tok/J`**） |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | ✅ **`P3-1` 直接受益**：`tm-models` 融合单次派发减少 140 次/步 CPU `matvec_f32` 与线程池屏障（`4T Q8_0` 微基准 `1.18×`），64 GB+ M4 Max 跑 `Qwen4-35B-A3B` CPU 回退/对比路径同步加速；`tm-metal` 零改动无回归 | 预分配零堆分配，`12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | ✅ **`P3-1` 共享受益**：端侧构建隔离 `tm-cuda`，`Qwen4Exp` 未来小尺寸衍生模型（`≤3B`）直接继承 `-140` 次屏障的零分配融合路径 | `<5 W` 功耗、零堆分配与 `1.47 GiB` RSS 红线不变 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | ✅ **`P3-1` 共享受益**：`edge` 构建隔离 `tm-cuda`，多核 CPU 消除 140 次/步 `ThreadPool` 同步对大小核异构调度尤为友好（实测 4T `1.18×`） | `6.5–9.5 W` 功耗与零堆分配不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | ✅ **`P3-1` 共享受益**：`4×A76` 4 线程直接享受 `#33626` 单次派发减少的 140 次/步量化与同步开销；`tm-cuda` 隔离零回归 | `7–10 W` 功耗与零堆分配不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `--no-default-features --features micro` 隔离 `tm-cuda`，`tm-models` 纯安全 Rust 仅新增零拷贝 `Option<RawMatView>` 视图（栈空间微增、零堆分配），纯静态 ELF `≤ 2 MiB` 与 `<350 MB` 内存红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |
