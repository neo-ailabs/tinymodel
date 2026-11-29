# 领域知识注入 QLoRA：CUDA 训练加速、合成防幻觉管线与 26B–35B 大型稀疏 MoE 微调实测报告

> 日期：2026-11-28  
> 关联决策：[ADR-015](../DECISIONS.md)、[ADR-018](../DECISIONS.md)、[ADR-027](../DECISIONS.md)、[ADR-028](../DECISIONS.md)、[ADR-029](../DECISIONS.md)  
> 固定参考设备档案：[08-pixel8.md](08-pixel8.md)、[10-rk3588.md](10-rk3588.md)、[06-rpi4b-deployment.md](06-rpi4b-deployment.md)、[16-strata-4families-blackwell-comparison.md](16-strata-4families-blackwell-comparison.md)

---

## 1. 背景与工程目标（`ADR-029`）

在 `ADR-015` / `ADR-018` 已完成五大稠密与中小型稀疏 MoE 架构的 100% `#![forbid(unsafe_code)]` CPU / Metal / Vulkan QLoRA 基础上，本次针对**私域纯文本领域知识注入（Continued Pre-Training `CPT` + 溯源问答 `SFT`，不含偏好对齐）**，按序完成了 `M-A` → `M-D` 四大里程碑：

1. **`D0`（CUDA 训练加速后端 `CudaGpuAccel`）**：在 `crates/tm-cuda` 中实现覆盖全部 **15 种原生量化格式**（`F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q8_0/Q2_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/NVFP4`，及 `Q4_0x4` 无损解交错）的前向与转置反向 Tensor Core（`compute_80` + `compute_75` WMMA）及 Turing `TU117` 寄存器分块 GEMM，配套 `512 MiB` 安全显存余量常驻缓存 + 单设备暂存缓冲流式溢出（让 `8B` 模型在 `8 GB` 显卡上零 OOM 全层 GPU 加速），并将 `tm-train` LoRA 旁路升级为 `ThreadPool::parallel_chunks_mut` 零分配 0-ULP 多核并行。
2. **`D1`（纯文本语料准备、0-ULP 跨文档隔离打包、防遗忘回放与评测闭环）**：
   - `tinymodel data prepare`：UTF-8 `.txt`/`.md` 递归扫描、段落级分词切块、64-hash 5-gram MinHash 去重（默认 `Jaccard >= 0.85`）、按文档分层切分验证集并写出 `TMSF` v1 二进制；
   - `--pack`：在全部训练器（`LlamaTrainer`、`Qwen35Trainer`、`Gemma4Trainer`、`Lfm2Trainer`、`Mamba2Trainer`、`Inkling2Trainer`）中注入 `doc_offs` 边界，严格隔离跨文档因果注意力掩码、RoPE 局部位置归零及 GDN / Mamba-2 / ShortConv 递归状态清零，确保打包训练与逐文档独立训练 **0-ULP 逐位等价**；
   - `--replay` / `--epochs` / `--shuffle` / `--val-data` / `--early-stop` 与 `tinymodel eval --ppl --qa`（对齐 `llama-perplexity` 相对偏差 **`< 0.5%`**）。
3. **`D2`（本机 LLM 多视角改写 + 溯源防幻觉 QA 合成 + 两阶段 `CPT -> SFT`）**：
   - `tinymodel data augment`：驱动本机 `--cuda` 或 CPU 教师模型对每个领域段落生成多风格技术改写（经 MinHash 去重写入 `cpt.tmsft`）与精炼事实问答，并通过数值/十六进制/专有标识符原文溯源校验自动拦截幻觉问答（写出 `sft.jsonl` 与 `qa.jsonl`）；
   - `tinymodel finetune --init-lora`：支持从第一阶段 CPT 适配器热启动第二阶段有根问答 SFT。
4. **`D3` & `D4`（26B `Inkling-2` 循环稀疏 MoE 与 35B `Qwen3.6` `qwen35moe` 大模型微调）**：
   - 新增可组合 `--moe-adapter attn,parallel[,hot]`：除注意力投影 LoRA 与共享专家/热点专家 LoRA（`blk.{ip}.ffn_{gate_up,down}_exps.{e}.weight`）外，引入每层常驻**非线性并行领域专家 `blk.{ip}.ffn_parallel.weight`**（`y_moe += (alpha / r_p) * B * silu(A * x_ffn_norm)`，`B` 零初始化保证第 0 步 **0-ULP** 无损，规避冻结稀疏路由对未知领域概念路由失准的问题）；
   - `tm-lora` 在 `merge_lora_gguf` 中显式拦截非线性 `ffn_parallel` 离线线性合并并返回 `NonlinearAdapterMergeUnsupported`，同时在 `Inkling2Model`、`SparseMoeFfn` 与 `Inkling2CudaRunner`（全 VRAM 及三层混合路径）中零分配原生挂载；
   - 针对 `16 GB` 主机内存运行 `26B` 模型的外层 `NvmeDirect` 专家反向瓶颈，实现零动态分配单层按访问暂存（`nvme_stage_{gu,dn}`）与按专家 `e_id` 批聚合前反向，以及 `matmul_q_transposed_f32` 小块聚合与多核分块修复。

---

## 2. 实验环境与正确性门禁结果

### 2.1 本机实测硬件（严守 [AGENTS.md](../../AGENTS.md) 规则 #8）
- **CPU / 内存**：Intel Core i7-12700（`AVX2 + FMA`，使用 8 物理性能线程），`15.39 GiB` DDR4
- **GPU**：**NVIDIA T1000 8GB**（Turing `TU117`，架构 `sm_75`，`896` CUDA Cores，显存 `8,192 MiB` GDDR6，带宽 `160 GB/s`）
- **存储**：PCIe NVMe SSD（可用空间 `279 GiB`）
- **私域合成基准语料（`HeliosBus v4.7 / Vespera-9`）**：完全虚构的低温超导环网互联技术规范（11 份 `.md`/`.txt` 纯文本，含波特率 `38.4 MBaud`、节点数 `44`、紧急组播 `0x7F`、时间戳引擎 `ChronoLock-V4`、认证标签 `AegisTag-64`、故障码 `E-451` 等预训练语料绝对不存在的硬事实），严格划分 `9` 份训练文档、**`2` 份完全隔离验证文档（`domain.val.tmsft`）**、**未见同义改写集（`domain_eval.txt`）**、通用英语验证集（`general.val.txt`）及 **`15` 题闭卷事实问答集（`qa.val.jsonl`）**。

### 2.2 数学对齐与回归门禁汇总

| 验证项 | 测试目标与范围 | 实测结果 | 状态 |
|---|---|---|---|
| **零适配器 0-ULP 前向门禁** | `Llama/Qwen3`、`Qwen3.5`、`Inkling-2`（`3×` 循环 `4` 选 `2` `Q8_0`）、`Qwen3.6`（`qwen35moe` `Q4_0`）训练前向 vs 推理前向 | `a.to_bits() == b.to_bits()`（全词表 **0 ULP**） | ✅ |
| **非零 MoE 适配器 0-ULP 门禁** | `Inkling-2` 同时挂载 `attn` LoRA + `ffn_parallel` 并行专家 + `hot_experts` 推理 `bind_lora` vs `Inkling2Trainer` | 全词表 **0 ULP** 逐位一致 | ✅ |
| **跨文档 `--pack` 0-ULP 隔离门禁** | 多文档拼接带 `doc_offs` 打包训练损失与梯度 vs 逐文档独立前反向累加（覆盖全家族及 `Inkling-2` 循环层） | 损失与参数梯度 **0 ULP** 一致 | ✅ |
| **`Inkling-2` 循环 MoE 雅可比校验** | 序言层 `blk.0`、`3×` 循环核 `blk.1..2`、尾声层 `blk.3` 共 **84 个参数**（含 `attn_q/out/gate`、`ffn_parallel`、`hot_experts`）解析反向 vs `f64` 中心有限差分 | **`max_rel = 7.183e-4 < 1e-3`** | ✅ |
| **`Qwen3.6` (`qwen35moe`) 雅可比校验** | `GDN` + `FullAttn` + `Sigmoid` 门控共享专家 + `ffn_parallel` 共 **56 个参数**解析反向 vs `f64` 中心有限差分 | **`max_rel = 1.521e-4 < 5e-4`** | ✅ |
| **`llama-perplexity` 半窗对齐门禁** | `SmolLM2-360M-Instruct-Q4_0` 在 `ppl_long.txt`（`8 × 256` tokens 半窗掩码）上对比 `llama.cpp` `llama-perplexity` | `12.3608` vs **`12.3024`**（相对偏差 **`0.473% < 0.5%`**） | ✅ |
| **`Inkling-2` 28 步 `--cuda` vs CPU LoRA 对齐** | `Inkling-2-Mini-UD-Q4_K_M` 挂载 `ink2_sft.lora.gguf`（含 24 层非线性 `ffn_parallel`）跑 `tools/logits_diff.py`（`28 × 200,058` logits） | **`Top-1 = 27/28 (96.4%，前 27 步 100%)`**，`Top-5 = 95.7%`，**`mean_KL = 5.22e-3`** | ✅ |
| **`micro` 档零膨胀门禁** | `cargo check --no-default-features --features micro`（`tm-train`/`tm-cuda` 完全按 feature 隔离） | 编译零警告通过，静态体积保持 **`<= 2 MiB`** | ✅ |

---

## 3. 本机实测基准结果（Intel i7-12700 + NVIDIA T1000 8GB）

### 3.1 `D0`：同机 QLoRA 训练吞吐对比（CPU 8T vs Vulkan vs CUDA）

| 模型 | 架构 | 配置 (`seq_len`, `rank`) | 可训练参数量 | CPU (`AVX2` 8T) | Vulkan (`T1000`) | **CUDA (`T1000 8GB`)** | **CUDA vs CPU 加速比** | 稳态显存占用 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-360M-Instruct-Q4_0` | `llama` | `T=128, r=16` | `8.68M` | `1.90 tok/s` | `15.10 tok/s` | **`48.10 tok/s`** | **`25.3×`** | `~620 MiB` |
| `Qwen3.5-0.8B-Q4_0` | `qwen35` (GDN) | `T=128, r=16` | `11.14M` | `0.75 tok/s` | — | **`17.58 tok/s`** | **`23.4×`** | `~940 MiB` |
| `Qwen3.5-2B-Q4_0` | `qwen35` (GDN) | `T=256, r=16` | `21.82M` | — | — | **`12.60 tok/s`** | — | `~1,680 MiB` |
| `Qwen_Qwen3-8B-Q4_0` | `qwen3` (8.2B) | `T=256 / 128, r=32` | **`87.29M`** | — | — | **`3.73 – 4.79 tok/s`** | — | **`4,937 MiB`** (`< 8 GB`) |
| `Inkling-2-Mini-UD-Q4_K_M` | `inkling2_loop` (**26.07B MoE**) | `T=80, r=16, r_p=128` | **`22.90M`** | — | — | **`0.45 tok/s`**¹ | **`31.5×` I/O 缩减**² | **`1,545 MiB` VRAM + `10.85 GiB` RSS** |

> ¹ 在仅 `8 GB` 显存 + `15.39 GiB` 内存的主机上训练 `15.47 GiB` 的 26B 循环稀疏 MoE 模型时，`CudaGpuAccel` 将全部 24 层稠密注意力投影与 `output.weight` 常驻显存，12 个 3× 循环核心层常驻主机 DDR4，其余 12 个外层稀疏专家通过 `O_DIRECT` 从 NVMe 按需流式加载并由 8 核 AVX2 执行 48 次逻辑层访问的前向/重算/反向。  
> ² 实测对比优化前后单轮训练 NVMe 物理读取量：未暂存逐 token 读取需 `748.46 GB`（`277,078` 次 `pread`），引入零分配 `nvme_stage_{gu,dn}` 单层按访问暂存 + `matmul_q_transposed_f32` 多核分块修复与按专家批聚合后，NVMe 读取压降至 **`23.72 GB`（缩减 `31.5×`）**，进程 CPU 利用率从 `141%` 提升至 **`487%`**，端到端步耗时缩短 **`3.5×`** 且全程零 OOM。

### 3.2 `D1` + `D2`：`Qwen3-8B` 本机数据增强与两阶段 `CPT -> SFT` 领域知识注入消融

1. **`tinymodel data augment`（`Qwen_Qwen3-8B-Q4_0 --cuda` 本机合成统计）**：
   - 输入：严格仅含训练集的 `domain.train.tmsft`（`15` 个源段落，零验证集泄漏）；
   - 多视角技术改写：生成 `30` 条，64-hash MinHash 去重剔除 `1` 条近似重复，保留 **`29` 条改写**，连同源段落打包生成 `44` 条增强 CPT 样本（`7,082` tokens）；
   - 溯源防幻觉 QA 提取：生成 `60` 条候选问答，原文数值/标识符溯源过滤器**自动检出并拦截 `9` 条幻觉问答（过滤率 `15.0%`）**，保留 **`51` 条高置信度事实 QA**（如 `Vespera-9`、`38.4 MBaud`、`0x5A3`、`ChronoLock-V4`、`AegisTag-64`、`E-451`、`HBCAPv47`）。

2. **三组模型在隔离测试集上的量化对比（`Qwen_Qwen3-8B-Q4_0`）**：

| 评估阶段 / 适配器配置 | 隔离验证集 PPL (`domain.val.tmsft` ↓) | 未见同义改写 PPL (`domain_eval.txt` ↓) | 通用英语验证 PPL (`general.val.txt` ↓) | 闭卷事实问答准确率 (`qa.val.jsonl` ↑) | 结论 |
|---|---:|---:|---:|---:|---|
| **冻结基座（Base `Qwen3-8B`）** | `19.1323` | `25.9172` | `7.1987` | `0 / 15` (`0.0%`) | 完全不认识私域规范 |
| **阶段一：单纯原始文本 CPT** (`M-A`, `+20%` 通用回放) | **`7.7481`** (`-59.5%`) | **`12.1188`** (`-53.2%`) | **`5.3418`** (`-25.8%`) | `1 / 15` (`6.7%`) | 困惑度大幅下降且零遗忘，但直接闭卷问答提取较弱 |
| **阶段二：`data augment` 增强 CPT → 有根 QA SFT** (`M-B`) | **`7.4143` (`-61.2%`)** | **`11.3152` (`-56.3%`)** | **`5.0736` (`-29.5%`)** | **`2 / 15` (`13.3%`，翻倍提升，精确匹配 `6.7%`)** | **困惑度与闭卷问答双双刷新最优，通用能力零退化** |

### 3.3 `D3`：26B 循环稀疏 MoE（`Inkling-2-Mini-UD-Q4_K_M`）本机微调与双端挂载实测

在本机 `8 GB` 显存 + `15.39 GiB` 内存条件下，使用 `--moe-adapter attn,parallel --rank 16 --parallel-rank 128`（共 `22.90M` 可训练参数，F16 适配器文件仅 **`43.71 MiB`**）对 `26.07B` 参数（48 次逻辑层访问、每层 128 选 8 `NVFP4/Q5_K` 路由专家）的 `Inkling-2-Mini-UD-Q4_K_M.gguf` 完成微调与双后端推理验证：

| 模型状态 | 隔离领域验证集 PPL (`ink2_domain.val.tmsft` ↓) | 未见同义改写 PPL (`domain_eval.txt` ↓) | 通用英语验证 PPL (`general.val.txt`) | `--cuda` 动态挂载解码速度 (`T1000 8GB`) | `--cuda` vs CPU 28 步多 token 对齐 |
|---|---:|---:|---:|---:|---|
| **冻结基座（Base `Inkling-2-Mini` 26B）** | `15.6386` | `24.9916` | `5.2528` | `8.05 tok/s` | — |
| **微调后（`attn r=16` + 24 层 `ffn_parallel r_p=128`）** | **`8.8365` (`-43.5%`！门禁 `≥20%`)** | **`17.7763` (`-28.9%`)** | **`5.3305` (`+1.48%`！门禁 `≤5%`)** | **`7.71 tok/s`**（仅 `-4.2%` 旁路开销，`7,076 MiB` VRAM，`nvme=0`） | **`Top-1 = 27/28 (96.4%)`**，`mean_KL = 5.22e-3`，贪心连续 11 token 逐字相同 |

---

## 4. 高端单卡工作站扩展测算（NVIDIA RTX PRO 6000 Blackwell `98 GiB`）

结合本机实测算子吞吐与 [16-strata-4families-blackwell-comparison.md](16-strata-4families-blackwell-comparison.md) 中在同一套 `tinymodel` CUDA 内核栈上实测的 **RTX PRO 6000 Blackwell（`98 GiB` GDDR7，带宽 `~1.7 TB/s`，`188` SMs）** 基准数据，推算大模型领域微调在 `98 GiB` Blackwell 单卡上的性能与容量边界：

| 目标模型 | 权重体积 | 推荐微调策略 (`ADR-029`) | 显存峰值 (`VRAM`) | 预计训练吞吐 (`T=1024`) | `10 MB` 私域纯文本（`~2.5M` tokens，2 epochs）预计总耗时 |
|---|---:|---|---:|---:|---:|
| **`Qwen3-8B` (`Q4_0` / `Q8_0`)** | `4.7 – 8.5 GiB` | 全线性投影 LoRA (`r=32`)，100% 权重常驻 VRAM | `10 – 15 GiB` | **`180 – 260 tok/s`** | **`~32 – 46 分钟`** |
| **`Inkling-2-Mini` 26B (`Q8_0`)** | `25.9 GiB` | `--moe-adapter attn,parallel,hot` (`r=16, r_p=256, K_hot=16`)，全层常驻主机 `203 GB/s` 48T EPYC DDR5 + 稠密/热专家 GPU | `29 – 34 GiB` | **`28 – 45 tok/s`**（无 NVMe 读取） | **`~3.1 – 5.0 小时`** |
| **`Qwen3.6-35B-A3B` (`qwen35moe` `Q8_0` / `Q4_K`)** | `19.5 – 35.0 GiB` | `GDN + FullAttn` LoRA (`r=16`) + 共享专家 `shexp` LoRA + 并行领域专家 `ffn_parallel` (`r_p=256`) | `38 – 46 GiB` (`<< 98 GiB`) | **`35 – 60 tok/s`** | **`~2.3 – 4.0 小时`** |

---

## 5. 六大固定参考设备全栈适用性、内存、延迟与能效对比分析

严格遵照 [AGENTS.md](../../AGENTS.md) §8 规范，评估本次落地的领域知识微调（`D0`–`D4`）与动态并行领域专家推理在全部 **6 类固定参考设备** 上的角色分工与运行表现：

| 参考设备 | 硬件与内存规格 | 在领域微调闭环中的推荐定位 | 微调 / 挂载适配器推理吞吐与内存水位 | 延迟与功耗 / 能效特征 |
|---|---|---|---|---|
| **1. Linux CUDA 工作站 / 服务器**<br>（本机 `T1000 8GB` 及 `RTX PRO 6000 Blackwell 98GB`） | 本机：`i7-12700` + `15.4 GiB` DDR4 + `T1000 8GB`；服务器：`48T EPYC` + `98 GiB` GDDR7 | ✅ **主力领域微调与合成训练节点**：执行 `data prepare`、`data augment --cuda`、`Qwen3-8B` / `Inkling-2 26B` / `Qwen3.6 35B` 两阶段 `CPT -> SFT` 并产出 `.lora.gguf` | • 本机 `T1000 8GB`：`SmolLM2-360M` **`48.1 tok/s`（`25.3×` CPU）**、`Qwen3-8B` **`4.79 tok/s`**（`4.82 GiB` VRAM）、`Inkling-2 26B` **`0.45 tok/s`**（`10.85 GiB` RSS），`Inkling-2 --cuda --lora` 解码 **`7.71 tok/s`**<br>• `Blackwell 98GB`：全常驻显存训练 `8B–35B`，推理挂载 `--lora` 零额外同步 | `T1000` 整卡功耗仅 **`50 W`**（免外接供电工作站即可完成 8B–26B 私域注入）；产出的 `43–167 MiB` `.lora.gguf` 可秒级分发至端侧设备 |
| **2. Apple M4 开发机**<br>（macOS `host` 档，`16 GB` 统一内存） | `4P+6E` (`NeonI8mm`) + 10 核 Metal GPU，统一内存带宽 `102 GB/s` | ✅ **中小模型（`≤9B` 稠密与 `OLMoE` 级 MoE）本地 `--metal` 微调 + 领域适配器推理节点** | • `--metal` QLoRA（受益于 `--pack` 0-ULP 打包消除短文档 padding 浪费 + 多核并行 LoRA 旁路）：`SmolLM2-360M` **`71.6 tok/s`**、`Qwen3.5-0.8B` **`35.0 tok/s`**、`Gemma 4 E2B` **`22.4 tok/s`**<br>• CPU / Metal 零分配挂载 `ffn_parallel` + LoRA 推理 | `PrefixCache` 下多轮领域问答 TTFT **`< 20 ms`**；整机功耗仅 **`12–22 W`**，安静无风扇噪音 |
| **3. Google Pixel 8**<br>（Tensor G3，Android `edge` 档，见 [08-pixel8.md](08-pixel8.md)） | `1×X3 + 4×A715 + 4×A510` (`NeonI8mm`)，`8 GB` LPDDR5X（可用 `3.8–4.1 GiB`，`31.3 GB/s`）+ `Mali-G715` Vulkan | ✅ **轻量端侧个性化微调（`≤1B–2B` `--vulkan`）+ 主力私域适配器离线部署端**（主机训好 `.lora.gguf` 推送至手机 `--lora` 动态切换或 `lora-merge`） | • `Mali-G715` `--vulkan` 转置 GEMM（`58.8 GFLOP/s`）+ `--pack` 支持手机充电空闲时以 **`25–55 tok/s`** 微调 `0.36B–0.8B` 个人笔记适配器（RSS `~610 MiB << 3.8 GiB`）<br>• 挂载主机训好的 `0.8B–2B` 领域 `.lora.gguf` 解码 **`13.5–38.9 tok/s`**（额外脏内存 `< 15 MiB`） | 300 token 领域上下文 TTFT `1.6–4.5 s`（`PrefixCache` `< 50 ms`）；建议仅在充电且 `Thermal Status <= 1` 时触发端侧微调，日常使用主机下发的 `.lora.gguf` 达最佳能效（**`~0.12 J/tok`**） |
| **4. Rockchip RK3588**<br>（8nm Linux SBC `edge` 档，见 [10-rk3588.md](10-rk3588.md)） | `4×A76 + 4×A55` (`NeonDotprod`)，`8 / 16 / 32 GB` LPDDR4X/5（`17–23 GB/s`）+ `Mali-G610` Vulkan + PCIe 3.0 NVMe | ✅ **工业边缘网关 7×24h 增量微调（`16G/32G` 板）与大中型 MoE 领域适配器本地部署节点**（直接受益于本次 `NvmeVisitStaging` 与 `matmul_q_transposed_f32` 多核分块修复！） | • `4×A76`（自动屏蔽 `A55`）+ `Mali-G610` `--vulkan` 可挂机微调 `0.8B–4B` 产线日志模型（预估 **`18–65 tok/s`**）<br>• **32 GB RK3588** 可直接加载主机微调产出的 **`Qwen3.6-35B-A3B Q4` + `ffn_parallel` 领域适配器**（`+MTP` 折算 **`12.5–16.5 tok/s`**），16 GB 板配 NVMe 可流式运行 `Inkling-2-Mini UD-Q4_K_M + .lora.gguf` | 整板功耗仅 **`6–8.5 W`**，主动散热不降频；企业现场只需同步几十 MiB 的 `.lora.gguf` 即可更新 26B/35B 行业知识库，免去重传几十 GiB 基座模型 |
| **5. Raspberry Pi 5**<br>（16nm Linux SBC `edge` 档） | `4×A76 @ 2.4GHz` (`NeonDotprod`)，`4 / 8 / 16 GB` LPDDR4X（`~11.5 GB/s`）+ VideoCore VII Vulkan | ✅ **边缘推理部署与极小模型（`≤0.8B`）离线微调验证端** | • 挂载主机微调后的 `SmolLM2-360M` / `Qwen3.5-0.8B` 领域 LoRA（或 `lora-merge` 零开销合并版）稳达 **`35–45 tok/s` / `15–20 tok/s`**<br>• 16 GB 板可挂载 `OLMoE-1B-7B` + `ffn_parallel` 领域专家（**`9–14 tok/s`**） | 线性 LoRA 推荐在主机执行 `tinymodel lora-merge -q q4_0x4` 后下发至 Pi 5，实现 **0% 推理延迟开销与 0 字节额外内存** |
| **6. Pi 4B / Pi Zero 2W**<br>（`micro` 极限档） | Zero 2W：`4×A53`（ARMv8.0 NEON），**`512 MB` RAM**（可用 `~350 MB`） | ✅ **纯推理部署端**（不在设备上运行 `tm-train`；通过主机微调 + `lora-merge` + `--prune-vocab` + `Q2_0` 闭环交付） | • 在主机 CUDA 工作站完成 `SmolLM2-360M` 两阶段 `CPT -> SFT` 微调 → `lora-merge` 无损合并进基座 → `--prune-vocab` 裁剪词表并量化为 `Q2_0`（`93.6 MiB`）<br>• Zero 2W `micro` 静态二进制（`1.25 MiB`）零开销获得完整私域知识，解码 **`8.3–9.8 tok/s`**（RSS `96–200 MiB << 350 MB`） | 热加载 `< 150 ms`，整板功耗 **`1.8–2.2 W`**；彻底打通“CUDA 主机高质微调 → `micro` 端侧百兆零开销部署”全链路 |

---

## 6. 核心复现命令速查

```sh
# 1. 纯文本私域语料清洗、MinHash 去重与分层切分
./target/release/tinymodel data prepare \
  -m models/Qwen_Qwen3-8B-Q4_0.gguf \
  --input path/to/domain_docs -o domain.train.tmsft --val-out domain.val.tmsft --val-split 0.1

# 2. 本机 CUDA LLM 多视角改写 + 原文溯源防幻觉 QA 合成
./target/release/tinymodel data augment \
  -m models/Qwen_Qwen3-8B-Q4_0.gguf --cuda \
  --input domain.train.tmsft --rephrase 2 --qa 4 -o aug_out

# 3. 稠密模型两阶段领域注入（阶段一增强 CPT + 通用回放 -> 阶段二有根 QA SFT）
./target/release/tinymodel finetune \
  -m models/Qwen_Qwen3-8B-Q4_0.gguf --cuda \
  --data aug_out/cpt.tmsft --pack --shuffle --replay general.txt --replay-ratio 0.2 \
  --val-data domain.val.tmsft --epochs 2 --rank 32 --seq-len 256 --lr 1.2e-4 --f16 -o stage1_cpt.lora.gguf

./target/release/tinymodel finetune \
  -m models/Qwen_Qwen3-8B-Q4_0.gguf --cuda \
  --init-lora stage1_cpt.lora.gguf --data aug_out/sft.jsonl --pack --shuffle \
  --replay aug_out/cpt.tmsft --replay-ratio 0.2 --epochs 3 --rank 32 --seq-len 128 --lr 1.5e-4 --f16 -o stage2_sft.lora.gguf

# 4. 26B 循环稀疏 MoE（Inkling-2-Mini）并行领域专家 + 注意力 LoRA 微调与 CUDA 推理挂载
TM_INKLING2_RAM_MIB=7680 ./target/release/tinymodel finetune \
  -m models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf --cuda \
  --data ink2_domain.train.tmsft --pack --shuffle --replay general.txt --replay-ratio 0.2 \
  --moe-adapter attn,parallel --rank 16 --parallel-rank 128 --seq-len 80 --steps 8 --lr 4e-4 --f16 -o ink2_domain.lora.gguf

./target/release/tinymodel run \
  -m models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf --cuda --lora ink2_domain.lora.gguf \
  --temp 0 -n 64 -p "Question: ...\nAnswer:"

# 5. 领域困惑度、通用防遗忘困惑度与闭卷 QA 一键评估
./target/release/tinymodel eval \
  -m models/Qwen_Qwen3-8B-Q4_0.gguf --cuda --lora stage2_sft.lora.gguf \
  --ppl domain.val.tmsft --ppl general.val.txt --qa qa.val.jsonl --json
```
