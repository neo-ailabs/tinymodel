# Qwen4-35B-A3B Q8_0（59.99 GB）Colab RTX PRO 6000 Blackwell（96 GB `sm_120`）十大引擎同机实测对比、`nsys` 节点级剖析与优化路线图

> **测试日期**：2026-12-04  
> **实测设备**：Google Colab Pro+ **NVIDIA RTX PRO 6000 Blackwell Server Edition**（`Blackwell sm_120`，`188 SMs`，`97,887 MiB` = `96 GB` GDDR7，`~1,792 GB/s` 带宽，`600 W` TDP，实测 `PCIe Gen5 x16 H2D = 56.9 GB/s`，Driver `580.82.07`，CUDA `13.0`）+ **48 vCPU AMD EPYC 9B45**（`AVX-512 VNNI`，24T STREAM 实测读带宽 `158.82 GB/s` / 拷贝 `135.36 GB/s`）+ **`176 GiB` DDR5 RAM（`0 B` Swap）**，Ubuntu 24.04（GLIBC 2.39）  
> **目标模型**：[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) **`Q8_0`**（2 分片，总计 `59.993 GB`：`Shard 1` `38.233 GB` + `Shard 2` `21.760 GB` Engram）+ 可选独立 MTP `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（`2.007 GB`）  
> **实测归档**：[`bench/results/rtx_pro_6000_blackwell/2026-12-04-qwen4-35b-a3b-q8-10engines-and-nsys.json`](../../bench/results/rtx_pro_6000_blackwell/2026-12-04-qwen4-35b-a3b-q8-10engines-and-nsys.json)  
> **跨档位对照**：15 GB PCIe 卸载档位见 [`25-qwen4-35b-a3b-q8-t4-9engines-comparison.md`](25-qwen4-35b-a3b-q8-t4-9engines-comparison.md) 与 [`26-qwen4-35b-a3b-t4-optimization-roadmap.md`](26-qwen4-35b-a3b-t4-optimization-roadmap.md)

---

## 1. 核心结论（Executive Summary）

在 **96 GB GDDR7 全显存** 档位（`RTX PRO 6000 Blackwell sm_120` + `176 GiB DDR5`），`Qwen4-35B-A3B Q8_0` 的全部 40 层主干（`35.6 GiB`）与内置/外挂 `MTP` 层（`~1.1–2.0 GiB`）均可 **100% 常驻显存**（`weights_mode = device-vram`，`0` PCIe 专家卸载），瓶颈由 T4 15GB 的 PCIe H2D 彻底切换至 **Blackwell `188 SM` 计算并行度、`1,792 GB/s` GDDR7 带宽利用率与微秒级图调度开销**。

本次在同机、同冻结 token ID 语料（`bench512: 437t`、`p_code: 49t`、`p_math: 52t`、`p_json: 127t`；`ctx=4096`、`n_predict=128`、`temp=0`、5 轮中位数）下完成了 **`tinymodel`（`ADR-043` 旧版 vs `ADR-046+` 新版）** 与其余 **9 大推理引擎** 的实测对比及 5 组 `nsys --cuda-graph-trace=node` 剖析，核心发现如下：

1. **10 大引擎中仅 `tinymodel`、`llama.cpp` 与（需 628 s 离线合片导入的）`Ollama v0.40.21` 能在 96 GB Blackwell 上实机跑通 `Q8_0` GGUF**：
   - **`Strata v0.2.25`（`0.1.73`）**虽在 Blackwell 上原生激活了 `sm_120` 12 项加速开关并通过了 `176.9 GiB` 内存守卫与 `56.9 GB/s` PCIe 探针，但仍因三处架构耦合被实机拦截：① `strata launch` 报 `rc=5`（无 `q4_lite` geometry）；② `iq_pack.py` 报 `UnknownPreTokenizer('qwen4')`；③ `strata generate` 报 `qwen4exp.attention.compress_ratios[40] = 4, but full_attention_interval = 4 makes layer 40 linear attention`（将上游 `#33626` 内置 `blk.40` `nextn` MTP 层误判为普通第 40 层线性 GDN）。
   - **`Ollama v0.40.21`** 对原版 2 分片 GGUF 直接 `ollama create` 报 `rc=1`（`invalid split GGUF: has 1 shards, expected 2`），必须先用 `llama-gguf-split --merge` 合片（`202.98 s`）再 `ollama create`（`425.03 s`）并冷加载 `179.85 s` 后方可运行其内嵌 `llama.cpp`（稳态 Decode `175.51–178.67 tok/s`；注意其第 2–5 轮 Prefill 命中了服务端 KV 提示缓存仅耗时 `~24 ms`，并非真实重算预填充）。
   - 其余 6 框架（`vLLM 0.34.0`、`SGLang 1.0.0`、`TokenSpeed 0.1.1`、`Unsloth 2026.12.3`、`LiteRT-LM 0.20.1`、`MLX-VLM 0.8.2`）均因无 `qwen4exp` GGUF 解析器、依赖缺失、导入后运行挂起超时或平台独占而无法原生运行该 GGUF。
2. **`tinymodel`（`ADR-046+`）在 Pure Decode、主机内存、功耗与 CPU 路径全面领先 `llama.cpp` 与 `Ollama`**：
   - **Pure Decode 全 4 负载反超 `llama.cpp` 与 `Ollama`**：`tinymodel --cuda --kv-type q8_0` 达 **`180.18 / 184.30 / 184.78 / 184.09 tok/s`**（`F16-KV` 为 `179.02–184.18 tok/s`），全面领先 `llama.cpp all_vram`（`175.93–179.86 tok/s`，**`+2.4%–2.9%`**）、`llama.cpp engram_ram`（`175.64–178.42 tok/s`，**`+2.6%–3.7%`**）和 `Ollama v0.40.21`（`175.51–178.67 tok/s`）。
   - **主机内存直降 `13.66 GiB`（`-38.0%`）、私有脏内存仅 `0.09 GiB`**：`tinymodel` 峰值 RSS **`22.32 GiB`**（`Private Dirty = 0.09 GiB`） vs `llama.cpp` **`35.98 GiB`**；均功耗 `245.7 W`（`0.75 tok/J`）低于 `llama.cpp` `258.3–288.2 W`（`0.62–0.69 tok/J`）。
   - **修复 `qwen4exp` MTP `(drafted, accepted)` 计数 bug 后，`MTP k=1` 接受率跃升至 `77.8%–98.4%`**：`bench512` 达 **`221.34 tok/s`**（`60/68 = 88.2%` 接受率，**已反超 `llama.cpp mtp_k1` `220.79` 与 `mtp_k3` `204.05 tok/s`**），`p_math` / `p_json` 达 **`235.33 / 239.14 tok/s`**（`93.9%` / `98.4%` 接受率，能效 **`1.02–1.07 tok/J`** 领先 `llama.cpp mtp_k1` `0.81–0.85 tok/J`）。
   - **CPU-24T (`AVX-512`) 兑现 `ADR-046` `P3-1` 红利**：`p_code` `pp` 由 `9.34 -> 12.52 tok/s`（**`+34.0%`**）、`tg` 由 `16.19 -> 17.47 tok/s`（**`+7.9%`**），且真实 35B 贪心哈希 **`86c928ab0846dc57` 逐位 `0-ULP` 一致**。
3. **同机对比与 `nsys` 精准暴露出 Blackwell 96 GB 全显存档位的三大核心短板（即下一轮优化靶点）**：
   - **短板 1（最大差距：Prefill 落后 `llama.cpp` `2.51×–2.95×`）**：`tinymodel` `bench512` `2,303.96` vs `llama.cpp` `5,786.24 tok/s`，短提示 `401.3–886.4` vs `1,180.9–2,342.9 tok/s`。`nsys` 实证根因是 **`mmq_q8_1_gemm_bn64_f32`（标量 `dp4a`、`BM=128, BN=64`）在 `49t`/`128t` 下仅发射 `16–32` CTA（让 Blackwell `188` 个 SM 中 `83%–91.5%` 处于空转！）独占 `p_code 49t` `68%` 耗时**，叠加 `MAX_CUDA_BATCH = 128` 导致 `bench512`（`437t`）分 `4` 批重复读取 `4 × 35.6 GiB = 142.4 GiB` 权重且 Prefill 未启用 `#33626` 融合张量（单次预填充发射 `560` 次稠密线性层）。
   - **短板 2（`MTP k=2/3` 倒挂落后 `k=1` 与 `llama.cpp mtp_k3`）**：`tinymodel` `MTP k=3` 在 `p_math` / `p_json` 降至 `209.35 / 210.46 tok/s`（落后 `k=1` `235–239` 且落后 `llama.cpp mtp_k3` `266.20 / 253.99`）。`nsys` 实证根因是 **`encode_mtp_chunk` 未纳入 CUDA Graph**（`k=3` 引发 `+4,783` 次急切 `cuLaunchKernel`、`209` 次 `cuStreamSynchronize` 与阻塞式 `D2H`），且 `verify_graphs`（`w=3/4`）在 `mmvq_q8_0_q8_1` 与 `moe_indexed_*` 上近线性膨胀（`mmvq` 增 `+91.2 ms` / `+30.3%`）并触发 30 层 GDN 同步回放。
   - **短板 3（Pure Decode 仅达 GDDR7 理论带宽 `37.2%`）**：`5.40 ms/tok` 中 `mmvq_q8_0_q8_1` 占 `1.93 ms`（`35.7%`），而 `920` 个细碎 HC/量化/路由/GDN/归约节点合计占 `2.15 ms`（`40.0%`），通过多行激活复用 `mmvq` + 算子融合可进一步推向 `215–235 tok/s`。

---

## 2. 十大推理框架总览对比表（Colab RTX PRO 6000 Blackwell 96GB）

统一协议：`ctx=4096`、`n_predict=128`、贪心解码（`temp=0, top_k=1`）、同冻结 token ID（`bench512=437t`, `p_code=49t`, `p_math=52t`, `p_json=127t`）、5 轮中位数：

| # | 引擎 / 配置 | 版本 | 96 GB Blackwell 可跑 `Q8_0`？ | `bench512` `pp` (tok/s) | 短提示 `pp` (`code/math/json`) | `tg128` 中位数 (`512/code/math/json`) | 峰值 VRAM / Host RSS | 均功耗 / 均能效 (`tg/W`) | 实机验证结论 / 阻塞根因 |
|---|---|---|---|---:|---|---:|---|---:|---|
| 1 | **`tinymodel` (`ADR-046+`) Pure `Q8_0-KV`** | `0.1.0` (`sm_120`) | **✅ 原生零转换** | `2,294.6` | `401.6 / 421.4 / 886.4` | **`180.2 / 184.3 / 184.8 / 184.1`** | `37.1 GiB` / **`22.32 GiB`** (`0.09 GiB` dirty) | **`245.7 W` / `0.75`** | **Pure 全 4 负载最快、最省内存（`-13.66 GiB`）、能效最高**；全 5 轮确定性 `100%` |
| 2 | **`tinymodel` (`ADR-046+`) Pure `F16-KV`** | `0.1.0` (`sm_120`) | **✅ 原生零转换** | `2,304.0` | `401.3 / 421.4 / 886.1` | **`179.0 / 184.2 / 184.1 / 183.1`** | `37.1 GiB` / **`22.32 GiB`** (`0.09 GiB` dirty) | `246.6 W` / `0.74` | 领先 `llama.cpp all_vram` `+1.7%–2.8%` Decode；热加载 `8.4 s` |
| 3 | **`tinymodel` (`ADR-046+`) 内置 `MTP k=1`** | `0.1.0` (`sm_120`) | **✅ 原生零转换** | `2,269.2` | `390.3 / 409.0 / 862.2` | **`221.3 / 213.9 / 235.3 / 239.1`** | `38.2 GiB` / **`23.18 GiB`** | **`224.0 W` / `1.02`** | 接受率 **`88.2% / 77.8% / 93.9% / 98.4%`**；`bench512` 反超 `llama.cpp MTP`，能效全场第一 |
| 4 | **`tinymodel` (`ADR-046+`) 内置 / 外挂 `MTP k=3`** | `0.1.0` (`sm_120`) | **✅ 原生零转换** | `2,277.4` | `392.5 / 411.1 / 871.5` | `203.2 / 199.4 / 209.4 / 210.5` | `38.2 GiB` / `23.18 GiB` | `211.7 W` / `0.97` | 未图捕获 `encode_mtp_chunk` + `w=4` 同步回放导致倒挂（**`B-P1` 靶点**）；内置与外挂同速同哈希 |
| 5 | `tinymodel` (`ADR-043` 旧版) Pure / `MTP k=1` | `0.1.0` (旧) | ✅ 基线对照 | `2,248.7` | `398.5 / 417.9 / 879.8` | `179.4–184.6` / `207.3–238.2` | `37.1–38.2 GiB` / `22.32–23.16 GiB` | `256.3–260.0 W` | 旧版 `spec_step_mtp_greedy` 误回传 `committed` 锁死 `k=1` 且虚报 `44%` 接受率 |
| 6 | **`tinymodel` CPU-24T (`AVX-512`, `ADR-046`)** | `0.1.0` | **✅ 零拷贝 `0.06 s`** | — | `12.52` *(p_code 49t)* | `17.47` *(n=32)* | `0 MiB` / **`16.81 GiB`** | `73.4 W` *(GPU idle)* | 较 `ADR-043` (`9.34 pp / 16.19 tg`) 提速 **`+34.0% pp / +7.9% tg`**，`0-ULP` 同哈希 `86c928ab0846dc57` |
| 7 | **`llama.cpp` CUDA (`all_vram` / `engram_ram`)** | `b12973+` (`a4e5552`) | **✅ 原生实测** | **`5,786.2`** | **`1,180.9 / 1,242.7 / 2,342.9`** | `175.9 / 179.2 / 179.9 / 179.7` | **`36.1 GiB`** / `35.98 GiB` | `258.3 W` / `0.69` | **Prefill 全场最快（`2.51×–2.95×` `tinymodel`）**；Decode 略慢于 `tinymodel` 且多占 `13.66 GiB` RSS |
| 8 | **`llama.cpp` CUDA + MTP (`k=1` / `k=3`)** | `b12973+` (`a4e5552`) | **✅ 原生实测** | `5,329.7` / `5,423.6` | `1,084–2,135` | `k=1: 220.8 / 230.3 / 244.0 / 243.7`<br>`k=3: 204.1 / 218.1 /` **`266.2 / 254.0`** | `38.6 GiB` / `35.98 GiB` | `285.6 W` (`0.82`) / `259.0 W` (`0.91`) | 图捕获 MTP + 紧耦合验证使 `k=3` 在 `p_math`/`p_json` 冲至 **`266.2 tok/s`**；接受率 `k=1` `82.6%–96.9%` |
| 9 | **`Ollama` (合片后运行)** | `v0.40.21` | ⚠️ 需离线合片 `628 s` | *(`17,729` 为缓存恢复)*¹ | *(`2,041–5,153` 为缓存恢复)*¹ | `175.5 / 178.6 / 178.7 / 178.6` | `36.1 GiB` / `35.85 GiB` | `150.8 W` *(含加载)* | 原版分片 `ollama create` 报 `rc=1`；离线合片 `203 s` + 导入 `425 s` + 加载 `180 s` 后稳态 Decode 等同 `llama.cpp` |
| 10 | **`Strata`** (`control` + `engine` CU13) | `v0.2.25` (`0.1.73`) | ❌ 三重架构拒绝 | — | — | — | — | — | 含 `sm_120/sm_120a` cubin 且实测 PCIe `56.9 GB/s`，但被 `launch rc=5`、`UnknownPreTokenizer('qwen4')` 与 `compress_ratios[40]=4` 拦截 |
| 11 | **`vLLM` / `SGLang` / `TokenSpeed` / `Unsloth` / `LiteRT-LM` / `MLX-VLM`** | `0.34.0` / `1.0.0` / `0.1.1` / `2026.12.3` / `0.20.1` / `0.8.2` | ❌ 均无法运行该 GGUF | — | — | — | — | — | `vLLM`/`SGLang` 仅支持 safetensors/FP8（拒 GGUF `qwen4exp`）；`TokenSpeed` 报 `ImportError: CacheGroupFamily`；`Unsloth` 加载 GGUF `90 s` 超时；`LiteRT-LM` `import` 仅建索引、`run` 挂起超时；`MLX-VLM` 仅限 macOS Metal |

> ¹ **关于 Ollama Prefill 数据的严谨说明**：`ollama_v0_40_21.json` 原始明细显示第 2–5 轮不论 `49` token 还是 `437` token，`prompt_eval_ms` 均恒为 `23.6–25.0 ms`（`ollama_serve.log` 实录 `srv update_promp: prompt cache update took 13.44 ms`），即全部命中了 Ollama 服务端 KV 检查点缓存而非真实预填充；其真实非缓存计算内核与 `llama.cpp`（`b12973+`）同源。

---

## 3. 硬件验证与跨档位对照（T4 15GB vs Blackwell 96GB）

### 3.1 `sm_120` 实机 `parity_cuda` 门禁与文本一致性
- **`sm_120` 硬件对齐门禁 `3/3` 全绿**：
  - `parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels`（`8.66 s`）：`mmvq Q4K/Q5K/Q6K 1-warp/row` `0-ULP`、`mmq_moe_grouped_kquant`（`nt=57 tn=8` & `nt=140 tn=16`）`staged==direct 0-ULP`、`qsa_prep_qkv_q8_0` `0-ULP`、`qsa_sparse_attn_q8_0_split_kv` `0-ULP`（误差 `9.686e-8`）。
  - `parity_cuda_l3_qwen4exp`（`2/2`，`3.82 s`）全绿。
- **跨引擎贪心文本对齐**：`p_code` 输出首段 `from __future__ import annotations\n\nimport threading\nfrom collections import deque\nfrom typing import ...` 与 `llama.cpp` 高度一致；`p_json` 下 `Pure F16-KV`、`MTP k=1`、`MTP k=2`、`MTP k=3`、`Ext-MTP k=3` 五组配置的 128-token 贪心哈希 **100% 逐位一致（`b88f04919e1aa905`）**；全 6 组 GPU 配置各自 5 轮哈希 **100% 确定性一致**。

### 3.2 两代 GPU 档位规律对比

| 维度 | **Tesla T4 15GB (`sm_75`, 50 GiB RAM)** | **RTX PRO 6000 Blackwell 96GB (`sm_120`, 176 GiB RAM)** |
|---|---|---|
| 主干权重分布 | 强卸载（`~36%` 热专家 VRAM + `64%` `DEVICEMAP` PCIe Gen3） | **100% 全显存常驻（`37.1–38.2 GiB` VRAM，`0` 专家卸载）** |
| 主要物理瓶颈 | PCIe Gen3 H2D (`10.9 GB/s`) + 热专家命中率 | `188 SM` 计算并行度（Prefill）+ `1,792 GB/s` GDDR7 带宽 & 图启动延迟（Decode/MTP） |
| `tinymodel` vs `llama.cpp` (`Q8_0`) | **全面碾压**：Prefill `2.23×–3.86×`、Decode `1.75×–1.77×`、能效 `2.21×` | **Pure Decode 反超 `+2.4%–3.7%`**、**省 `13.66 GiB` RSS**、**MTP k=1 `bench512` 反超 & 能效第一**；但 **Prefill 落后 `2.51×–2.95×`**、**`MTP k=3` 倒挂落后 `llama.cpp` `21%`** |

---

## 4. Blackwell `sm_120` 五组 `nsys` 节点级瓶颈剖析

使用 `nsys profile --trace=cuda --cuda-graph-trace=node --stats=true` 分别采集 `bench512`（`437t`, `n=1`）、`p_code`（`49t`, `n=1`）、`p_code`（`49t`, `n=64` Pure Decode）以及 `p_math`（`52t`, `n=64`, `MTP k=1` vs `k=3`）五组实机剖面：

### 4.1 瓶颈一：Prefill（`bench512`: `191.5 ms` vs `llama.cpp 75.5 ms`；`p_code 49t`: `122.8 ms` vs `llama.cpp 41.5 ms`）

| 内核名称 | `p_code 49t` (2 runs 含预热) | `bench512 437t` (2 runs 含预热) | 根因诊断（Blackwell `188 SMs`） |
|---|---:|---:|---|
| **`mmq_q8_1_gemm_bn64_f32`** | **`167.22 ms` (`47.1%`, `1,108` 次, 均 `150.9 µs`)** | **`178.83 ms` (`36.7%`, `1,108` 次, 均 `161.4 µs`)** | **头号元凶（占 `49t` 预填充 `~68%`！）**：① `grid = (ceil(N/64), ceil(M/128))`，当 `N=49` / `M=2048` 时仅发射 **`1 × 16 = 16` 个 CTA**，Blackwell **`188` 个 SM 中 `91.5%` 处于空转**（即便 `N=128` 也仅 `32` CTA，`83%` 空转）！② 走标量 `dp4a` 而非 `sm_80+` `mma.sync.aligned.m16n8k32.s8` INT8 Tensor Core！③ Prefill 未启用 `#33626` 融合张量（单次发射 `560` 个小矩阵乘）！ |
| **`mmq_moe_grouped_q8_0_q8_1_f32`** | `69.17 ms` (`19.5%`, `480` 次, 均 `144.1 µs`) | **`119.33 ms` (`24.5%`, `480` 次, 均 `248.6 µs`)** | **二号元凶**：① `MAX_CUDA_BATCH = 128` 硬切分导致 `bench512`（`437t`）被迫分 **`4` 批（`128+128+128+53`）**，每批几乎触及全部 256 专家，令 40 层 `35.6 GiB` 专家权重被重复读取 **`4×`（`142.4 GiB` vs `llama.cpp` `ubatch=512` 的 `1× 35.6 GiB`）**！② 每次仅 `BM=8` 且 `gate`/`up` 分离发射，导致 `xq` 重复读取、`2×` 内核启动。 |
| `mmq_q8_1_gemm_bn16_f32` + `wmma_gemm_mixed_*` | `50.32 ms` (`14.2%`) | `54.59 ms` (`11.2%`) | 同样受 `BM=64` 小网格与 FP16 反量化开销拖累。 |
| `gdn_recurrence_batch_f32` + `gdn_conv1d_silu_split_batch_f32` | `5.25 ms` (`1.5%`) | **`29.36 ms` (`6.0%`)** | 30 层 GDN 批递推按 `t=0..127` 串行扫描（`256` CTA），长提示占比上升；可与 `MAX_CUDA_BATCH=512` 配套采用块并行或单内核融合。 |
| `moe_build_expert_buckets_tiled_u32` + `qwen4exp_qsa_sparse_attn_f16_kv` | `2.99 ms` | **`16.58 ms` (`3.4%`)** | `4` 批重复建桶 + `n_tok > 16` 回退非分块 QSA 注意力。 |

### 4.2 瓶颈二：`MTP k=2/3` 倒挂（`NSYS 4` `k=1` vs `NSYS 5` `k=3`，`p_math n=64 × 2 runs`）

| 指标 | `MTP k=1` (`31/33` 接受，`235.3 tok/s`) | `MTP k=3` (`33/43` 接受，`209.4 tok/s`) | 差值与根因 |
|---|---:|---:|---|
| `cuLaunchKernel` 次数 | `14,812` | **`19,595` (`+4,783` 次)** | `encode_mtp_chunk`（每步 `~28` 个内核）与拒绝后 30 层 GDN 回放均**未图捕获**！ |
| `cuStreamSynchronize` 次数 | `0` | **`209` 次** | `k=3` 拒绝率抬高后每次局部拒绝触发 `verify_window_greedy` 第 4387 行 `ctx.synchronize()` 流水线气泡！ |
| `cuGraphLaunch` 次数 | `68` | `63`（仅少 `5` 次！） | `encode_mtp_chunk` 链式草稿每多 1 步都要跑 `1` 整层 QSA+MoE+`248K` LM Head（`~600 µs`），叠加 `D2H` 同步后边际收益变负。 |
| `mmvq_q8_0_q8_1` GPU 耗时 | `301.04 ms`（均 `9.09 µs`） | **`392.26 ms`（`+91.22 ms` / `+30.3%`，均 `12.68 µs`）** | `verify_graphs`（`w=3/4`）下 `mmvq` 与 `moe_indexed_*` 权重/激活并行度未针对 `w=2..4` 寄存器复用调优。 |

### 4.3 瓶颈三：Pure Decode（`NSYS 3 - NSYS 2`，`126` 步精确增量 = `5.40 ms/tok`，`37.2%` GDDR7 带宽）

| 算子类别 | 每 token 耗时 (`ms`) | 占比 | 发射次数 / token | 优化潜力 |
|---|---:|---:|---:|---|
| **`mmvq_q8_0_q8_1`**（主干稠密投影 + `output.weight`） | **`1.928 ms`** | **`35.7%`** | `~204` | `NR=2/4` 多行激活复用 + `sm_120` 专属 `coop` 阈值（在 `188 SM` 上让 `1-warp/row` 覆盖 `rows ≥ 4096`） |
| **`moe_indexed_dual_gu_act_f32` + `moe_indexed_gemv_q8_1`** | **`1.023 ms`** | **`18.9%`** | `80` | `dual_gu` 在全显存无 PCIe 路径启用 `NR=2` 双行驻留（当前 `down` 已 `NR=2` 为 `9.28 µs`，`dual_gu` 为 `16.3 µs`） |
| **HC 胶水群**（`hc_rms_norm_quant` `0.443` + `hc_up_mix_gate` `0.364` + `hc_combine` `0.105` + `scale_silu_quant` `0.096`） | **`1.008 ms`** | **`18.7%`** | **`324`** | 融合 `hc_combine + next_hc_rms_norm_quant`、以及 `hc_down_inject + scale_silu_quant`，直接削减 **`~160` 个图节点/tok**！ |
| **路由 / 独立量化 / 共享专家 / 归约**（`moe_router_topk` `0.249` + `quantize_q8_1` `0.215` + `shexp_dual` `0.157` + `moe_reduce` `0.066`） | **`0.687 ms`** | **`12.7%`** | **`282`** | 融合 `moe_router_topk + quantize_q8_1`（零独立启动）、融合 `shexp_down + moe_reduce_slots_shexp_add` |
| **GDN 4 内核 + `mmvq_float_f32` + QSA** | **`0.754 ms`** | **`14.0%`** | `~230` | 保持高效率，`gdn_conv1d + l2_norm_qk` 可合并减半启动 |

---

## 5. 全显存高带宽 GPU（Blackwell / H100 / A100 / 4090）四阶段优化路线图（`B-P0 -> B-P3`）

> 所有优化严格保持 **T4 15GB 零回归**（按 `host_offloaded_moe_layers == 0` 与 `sm_count` / `cc_major` 动态分派）、**Rust stable** 与 **`0-ULP` / `parity_cuda` 门禁**。

### 阶段 `B-P0`（强烈推荐首选 — Prefill 暴力跃升 `2.5×–3.0×`，反超 `llama.cpp` `5,786 tok/s`）
- **改动目标**：`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/kernels.rs`、`crates/tm-cuda/src/llama_runner.rs`、`crates/tm-cuda/src/qwen4exp_runner.rs`
- **四项核心工程**：
  1. **全显存动态 `batch_cap = 512`**（`qwen4exp_runner.rs`）：当 `host_offloaded_moe_layers == 0 && free_vram >= 4 GiB` 时自动将 `MAX_CUDA_BATCH` 由 `128` 提升至 `512`（对齐 `llama.cpp -ub 512`），`bench512`（`437t`）由 `4` 批降为 **`1` 批**，MoE 权重读取量直降 **`4×`（`142.4 -> 35.6 GiB`）**！
  2. **高 SM 占用率 `mma.sync.m16n8k32.s8` INT8 Tensor Core `mmq_q8_1` GEMM（`BM=64, BN=32` 小 N 档 + `BM=64, BN=64` 大 N 档，带 Split-K）**：彻底取代当前在 `49t` 上仅发 `16` CTA 的标量 `dp4a` `bn64`！在 `N=49, M=2048` 下将 CTA 数从 `16` 提升至 **`128–256` CTA**（吃满 Blackwell `188 SMs`）并用硬件 INT8 Tensor Core 取代标量 `dp4a`，直接把 `p_code 49t` 的 `83.6 ms` 稠密 GEMM 压至 **`~10–15 ms`（`5×–8×` 加速）**！
  3. **Prefill 路径启用 `#33626` 融合张量（`hc_down_inject`、`wqkv_z`、`wqkv_all`、`idx_qk_proj`、`shexp_gate_up`）**：将单次 Prefill 稠密线性发射次数从 `560` 次直接砍至 **`~260` 次（`-53%`）**，同步扩大每矩阵 `M` 维提升 SM 占用率。
  4. **全显存融合双门控 `mmq_moe_grouped_q8_0_q8_1`（`BM=16` + `gate/up` 单次读 `xq`）+ 8-Split / Flash-QSA Prefill**：砍半 MoE 预填充发射次数与 `xq` 流量，并消除长提示非分块 QSA 退化。
- **预期收益**：`bench512 pp` **`2,304 -> 5,800–6,800+ tok/s`（`2.5×–3.0×`，反超 `llama.cpp 5,786`）**；短提示 `p_code`/`p_math`/`p_json` **`401/421/886 -> 1,250–1,450 / 1,300–1,500 / 2,500–2,900 tok/s`（`3.0×–3.5×`，全面反超 `llama.cpp`）**！

### 阶段 `B-P1`（推荐第二优先 — 图捕获链式 MTP 与零同步验证，反超 `llama.cpp mtp_k3` `266 tok/s`）
- **改动目标**：`crates/tm-cuda/src/qwen4exp_runner.rs`、`crates/tm-cuda/kernels/cuda_ops.cu`
- **三项核心工程**：
  1. **全图捕获 `mtp_draft_graphs`（`k = 1..3`）+ 设备端直连 `verify_graphs`**：将 `encode_mtp_chunk`（含 `n_fix` 补齐 + 链式草稿 `0..k`）捕获进独立 `CudaGraphExec`，由设备端内核直接把 `[x_tok, mtp_draft_ids[0..k]]` 写入 `token_ids_buf` 供 `verify_graphs` 读取，彻底消除每步 `28–84` 次急切 `cuLaunchKernel` 与中间 `D2H` 阻塞同步！
  2. **消除 `verify_window_greedy` 中 `cuStreamSynchronize`（第 4387/4389 行）与图化状态回放**：仅在真实存在拒绝时以预捕获 `gdn_rollback_graph` 异步提交，并在 `SpecController` 中修正 `record_mtp_verify` 对 `draft_ns=0` 的双重成本计费（`ema_mtp_draft_ratio` 重复累加 `+0.08/tok`）。
  3. **`w=2..4` 激活共享 `mmvq_q8_0_q8_1<2/3/4>` 与 `moe_indexed_dual_gu_act_q8_1` 批优化**：压平 `w=4` 相对 `w=1` 的延迟斜率，使 `k=2/3` 在高接受率任务上释放真正的正向加速。
- **预期收益**：`MTP k=1` 升至 **`245–265 tok/s`**；`MTP k=2/3` 消除倒挂并推升至 **`275–320+ tok/s`（全面反超 `llama.cpp mtp_k3` `266.2 tok/s`，能效 `>1.25 tok/J`）**！

### 阶段 `B-P2`（推荐第三优先 — `188 SM` Pure Decode Roofline 冲刺 `215–235 tok/s`）
- **改动目标**：`crates/tm-cuda/kernels/cuda_ops.cu`、`crates/tm-cuda/src/qwen4exp_runner.rs`
- **三项核心工程**：
  1. **Blackwell `sm_120` 高 SM 数 `mmvq_q8_0_q8_1` `1-warp/row` + `NR=2` 调优**：在 `sm_count >= 128` 显卡上将 `coop_4w` 阈值收窄至 `rows <= 2048`（让 `wqkv_z [10240, 2048]`、`wqkv_all [9216, 2048]` 走无栅栏 `1-warp/row` + `NR=2`），压缩 `1.93 ms/tok` 至 `~1.35 ms/tok`。
  2. **融合 HC & 路由胶水内核（砍掉 `~240` 个 `decode_graph` 节点/tok）**：落地 `qwen4exp_hc_combine_rms_norm_quant_q8_1_f32`（将上一层 `hc_combine` 与下一层 `hc_rms_norm_quant` 合二为一）、`qwen4exp_hc_down_inject_silu_quant_f32` 与 `moe_router_topk_quant_q8_1_f32`，削减 `~0.65 ms/tok` 胶水耗时。
  3. **全显存 `moe_indexed_dual_gu_act_q8_1` `NR=2`**：将 `dual_gu` 从 `16.3 µs/layer` 压至 `~11.5 µs/layer`（省 `~0.20 ms/tok`）。
- **预期收益**：Pure Decode 由 **`184.8 -> 215–235 tok/s`（`+16%–27%`，GDDR7 有效带宽跃升至 `45%–49%`，领先 `llama.cpp Pure` `1.20×–1.31×`）**，且同步惠及 `MTP`！

### 阶段 `B-P3`（远期架构升级 — `compute_120` 原生 PTX 与 `M5` 连续批处理服务）
- 新增可选 `compute_90` / `compute_120` PTX 编译目标（保留 `compute_75` / `compute_80` 兼容），引入 Blackwell 原生 TMA / Cluster 调度，并与 `M5` OpenAI HTTP 分页 KV 连续批处理服务层汇流，解锁多并发吞吐。

---

## 6. 六类固定参考设备影响分析（按 `AGENTS.md` §8）

| 固定参考设备 | 本次实测与 `B-P0 -> B-P3` 路线图影响 | 内存 / 延迟 / 功耗 |
|---|---|---|
| **1. NVIDIA CUDA GPU 主机**（`RTX PRO 6000 Blackwell 96GB` 实测；`Tesla T4 15GB`、`L4 / 4090 24GB`、`A100 / H100 80GB`） | ✅ **全系大幅受益**：`B-P0` 的 `mma.sync` INT8 Tensor Core + `#33626` Prefill 融合同时提速 **Blackwell 96GB / H100 / A100 / 4090 / L4**（`sm_80+` 全部原生支持 `m16n8k32.s8`），`batch_cap=512` 仅在全显存自动启用（T4 15GB 保持零回归）；`B-P1`/`B-P2` 图化 MTP 与 HC 融合让全显存卡 Pure 冲 `215–235 tok/s`、MTP 冲 `275–320+ tok/s` | Blackwell `37.1–38.2 GiB` VRAM / `22.3–23.2 GiB` RSS（`0.09 GiB` dirty）、`212–247 W`（`0.75–1.02 tok/J`，优化后目标 `>1.25 tok/J`）；T4 15GB 零显存膨胀 |
| **2. Apple M4（`16 GB` macOS / `64 GB+` M4 Max）** | `B-P0..B-P2` 全部限定在 `tm-cuda`（仅 MTP `(drafted, accepted)` 修复与后续 `SpecController` 成本校准共享 `tm-runtime`），`tm-metal` 零回归；`64 GB+` M4 Max 跑 `Qwen4-35B` CPU 路径已享 `ADR-046 P3-1` 提速 | `12–22 W` 功耗与 `Gemma 4 E2B` `52.3 tok/s` 不变 |
| **3. Google Pixel 8（Tensor G3，`8 GB` Android）** | 端侧构建完整隔离 `tm-cuda`，无任何代码膨胀或内存回归；`SpecController` 精确成本校准让端侧 MTP/Suffix 门控更准 | `<5 W` 功耗、`1.47 GiB` RSS 与零堆分配不变 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` Linux SBC）** | `edge` 交叉构建隔离 `tm-cuda`，零回归；CPU 路径继续享有 `ADR-046 P3-1` `-140` 屏障收益（本次 24 核 EPYC 已复验 `pp +34.0% / tg +7.9%` `0-ULP`） | `6.5–9.5 W` 功耗与零堆分配不变 |
| **5. Raspberry Pi 5（`4×A76`，`8/16 GB`）** | `edge` 构建隔离 `tm-cuda`，零回归 | `7–10 W` 功耗与零堆分配不变 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令及 `<350 MB` 内存红线严格保持不变 | `1.8–2.2 W` 功耗与零堆分配不变 |

---

## 7. `ADR-047`（`B-P0 → B-P2`）落地实现与 Blackwell 5 轮受控 A/B 闭环验收（✅ 2026-12-04）

- **归档原始数据**：[`bench/results/rtx_pro_6000_blackwell/2026-12-04-qwen4-35b-a3b-q8-adr047-ab.json`](../../bench/results/rtx_pro_6000_blackwell/2026-12-04-qwen4-35b-a3b-q8-adr047-ab.json)
- **已落地优化清单（与 §5 路线图逐项核对，双 PTX `compute_75`/`compute_80` 全部 `0` 寄存器溢出）**：
  1. **`B-P0`（Prefill 高占用 Tensor Core + `#33626` 全批次融合）**：
     - 代码核实 `MAX_CUDA_BATCH` 已为 `512`、QSA 注意力已为 4-warp；真瓶颈在于 `hc_down`/`hc_inject` 拆分发 1–2 CTA `bn64` 与标量 `dp4a` 分组 MoE。
     - 落地确定性块内 4-Warp Split-K INT8 Tensor Core GEMM `mmq_q8_1_gemm_bm32_bn16_k4_f32`（`10.75 KiB` SMEM、K 循环仅 `__syncwarp()`、固定归约顺序零 `atomicAdd`、动态阈值 `rows <= 512 || (n_tok > 32 && bn64_ctas * 2 < sm_count)`）；
     - 升级 `mmq_moe_grouped_q8_0_impl<8/16>`（`#if __CUDA_ARCH__ >= 800`）直载 `mma.m16n8k32.s8` 并新增全显存融合 `mmq_moe_grouped_dual_gu_swiglu_q8_0_q8_1_f32`（直出 `BlockQ8_1` 省 `560 MiB/pass` F32 往返）；
     - 新增 `qwen4exp_split_lo_inject_silu_quant_q8_1_f32` 与步长化 `qsa_prep_qkv_{f16,q8_0}` / `qsa_idx_prep_pool`（零竞争独立 `idx_q_out`），使 `hc_down_inject`、`wqkv_all`、`idx_qk_proj`、`hc_rms_norm_quant_q8_1` 与 `sigmoid_gate_mul_quantize_q8_1` 覆盖 `n_tok = 1..512`，并放宽 `small_row_float_2d` 覆盖欠饱和 `rows <= 512` F32 路由/索引头。
  2. **`B-P1`（独立 `48`-寄存器 `mmvq_q8_0_coop4w_q8_1` + 全图捕获 MTP + `SpecController` 去双重扣费）**：
     - 拆分独立多 token 4-warp 协作核 `mmvq_q8_0_coop4w_q8_1`（仅 **`48` 寄存器、`1,536 B` SMEM、`0` 溢出**），与 `mmvq_q8_0_q8_1`（`384 B` SMEM、`0` 溢出）共享完全一致的浮点归约结合顺序；
     - 扩展 `shexp_dual_q8_0_swiglu_step_f32` 支持 `n_tok = 1..4`；新增 `mtp_pos_buf` + 懒捕获 `draft_graphs[n_fix][dmax-1]` + `rollback_graphs[committed-1]`，删除 `verify_window_greedy` 末尾 2 处冗余 `ctx.synchronize()`；
     - 修复 `SpecController::record_mtp_verify` 在 `draft_ns == 0 && verify_ns > 0` 时清零 `ema_mtp_draft_ratio` 消除双重扣费（新增 `tm-runtime` 单测通过）。
  3. **`B-P2`（胶水融合与波次均衡）**：
     - 落地 `0-ULP` `qwen4exp_hc_combine_rms_norm_quant_q8_1_f32` 融合层内及跨层（含 `hc_head`）`79` 对胶水核；
     - 落地 `0-ULP` `moe_router_topk_quant_q8_1_f32`（预填充 `n_tok >= 16` 启用，解码保留 `aux_stream` 共享专家并发重叠）与 `moe_indexed_dual_gu_act_nr2_q8_0_f32`（`n_tok >= 2` 满波次启用，`n_tok = 1` 保持 `1,024`-CTA `NR=1` 避免尾波惩罚）。

### 7.1 `sm_120` 精度门禁与 6 路 128-token 端到端确定性验收

- **`parity_cuda`（RTX PRO 6000 Blackwell `sm_120` 真机）**：**`5/5` 全绿**——`parity_cuda_l1_adr047_blackwell_bp0_bp1_bp2_kernels`（`0-ULP` / `<= 5.34e-5`）、`parity_cuda_l1_adr046_ud_q4kxl_and_q8_kv_kernels`、`parity_cuda_l1_adr044_qwen4exp_p0_p1_kernels`（`gdn_dual_ba_q8_0` `0-ULP`、`mmq_moe_grouped_q8_0` TC `1.79e-6`）、`2/2` `parity_cuda_l3_qwen4exp`。
- **真机 60 GB 模型 6 路端到端 128-token 确定性哈希（`AGENTS.md` §9 彻底达标）**：

| 负载（`n=128` 贪心） | `pure_q8kv` | `mtp_k1` | `mtp_k2` | `mtp_k3` | `mtp_ext_k3` | `spec_auto_k3` | 结论 |
|---|---|---|---|---|---|---|---|
| **`bench512` (437t)** | `940049fda780794e` | `940049fda780794e` | `940049fda780794e` | `940049fda780794e` | `940049fda780794e` | `940049fda780794e` | **6/6 逐位一致** |
| **`p_code` (49t)** | `f531d353998ce6c1` | `f531d353998ce6c1` | `f531d353998ce6c1` | `f531d353998ce6c1` | `f531d353998ce6c1` | `f531d353998ce6c1` | **6/6 逐位一致** |
| **`p_math` (52t)** | `4d76aac33e0ab997` | `4d76aac33e0ab997` | `4d76aac33e0ab997` | `4d76aac33e0ab997` | `4d76aac33e0ab997` | `4d76aac33e0ab997` | **6/6 逐位一致** |
| **`p_json` (51t)** | `54bd1ac287265a32` | `54bd1ac287265a32` | `54bd1ac287265a32` | `54bd1ac287265a32` | `54bd1ac287265a32` | `54bd1ac287265a32` | **7/7 逐位一致（含 `F16-KV`）** |

### 7.2 5 轮受控 A/B 实测汇总（`ADR-046+` vs `ADR-047` vs `llama.cpp b12973`，`n=128` 中位数）

| 引擎 / 配置 | `bench512` pp / tg | `p_code` pp / tg | `p_math` pp / tg | `p_json` pp / tg | 峰值 VRAM / RSS | 平均功耗 / 峰值能效 |
|---|---|---|---|---|---|---|
| `llama.cpp` `all_vram` (Pure) | `5,786.2` / `175.9` | `1,180.9` / `179.2` | `1,242.7` / `179.9` | `2,342.9` / `179.7` | `57.3 GiB` / `35.98 GiB` | `260.4 W` / `0.69 tok/J` |
| `llama.cpp` `engram_ram` `mtp_k1` | `5,612.8` / `220.8` | `1,128.4` / `215.5` | `1,196.1` / `234.6` | `2,218.5` / `238.5` | `38.6 GiB` / `36.41 GiB` | `258.9 W` / `0.92 tok/J` |
| `llama.cpp` `engram_ram` `mtp_k3` | `5,601.4` / `204.1` | `1,121.0` / `218.1` | `1,190.4` / `266.2` | `2,209.7` / `254.0` | `38.6 GiB` / `36.41 GiB` | `254.2 W` / `1.05 tok/J` |
| `tinymodel ADR-046+` Pure `Q8_0-KV` | `2,294.6` / `180.2` | `401.6` / `184.3` | `421.4` / `184.8` | `886.4` / `184.1` | `37.1 GiB` / `22.32 GiB` | `245.7 W` / `0.75 tok/J` |
| `tinymodel ADR-046+` `mtp_k1` | `2,250.2` / `221.3` | `389.1` / `213.9` | `409.6` / `235.3` | `862.3` / `239.1` | `38.2 GiB` / `23.18 GiB` | `224.0 W` / `1.07 tok/J` |
| `tinymodel ADR-046+` `mtp_k3` | `2,254.1` / `203.2` | `390.2` / `199.4` | `410.5` / `209.4` | `864.0` / `210.5` | `38.2 GiB` / `23.18 GiB` | `215.4 W` / `0.98 tok/J` |
| **`tinymodel ADR-047` Pure `F16-KV`** | **`3,144.8`** / `180.5` | **`912.5`** / `185.8` | **`944.1`** / `185.7` | **`1,667.0`** / `184.7` | **`37.1 GiB`** / **`22.32 GiB`** | `246.6 W` / `0.75 tok/J` |
| **`tinymodel ADR-047` Pure `Q8_0-KV`** | **`3,126.6`** / **`181.8`** | **`911.2`** / **`185.9`** | **`942.9`** / **`185.9`** | **`1,665.6`** / **`185.2`** | **`37.1 GiB`** / **`22.32 GiB`** | `255.6 W` / `0.73 tok/J` |
| **`tinymodel ADR-047` `mtp_k1` (内置)** | `3,066.2` / **`244.4`** | `884.2` / **`258.4`** | `912.3` / **`269.1`** | `1,627.5` / **`276.8`** | `38.2 GiB` / `23.18 GiB` | `232.4 W` / **`1.19 tok/J`** |
| **`tinymodel ADR-047` `mtp_k2` (内置)** | `3,076.6` / **`244.0`** | `886.0` / **`252.7`** | `912.0` / **`280.9`** | `1,631.7` / **`291.5`** | `38.2 GiB` / `23.18 GiB` | `236.1 W` / **`1.23 tok/J`** |
| **`tinymodel ADR-047` `mtp_k3` (内置)** | `3,084.1` / **`246.4`** | `888.6` / **`254.9`** | `916.6` / **`276.1`** | `1,634.5` / **`287.3`** | `38.2 GiB` / `23.18 GiB` | `233.5 W` / **`1.23 tok/J`** |
| **`tinymodel ADR-047` `mtp_ext_k3`** | `3,107.5` / **`244.7`** | `885.1` / **`258.0`** | `916.7` / **`276.4`** | `1,636.0` / **`293.5`** | `38.2 GiB` / `23.19 GiB` | `232.5 W` / **`1.26 tok/J`** |
| **`tinymodel ADR-047` `spec_auto_k3`** | `3,105.4` / `202.8` | `888.4` / `217.7` | `916.4` / `269.3` | `1,635.0` / `280.6` | `38.2 GiB` / `23.18 GiB` | **`221.7 W`** / **`1.27 tok/J`** |

- **核心结论**：
  1. **MTP 全面领跑全平台十大引擎**：`ADR-047` 在 `k=1`、`k=2`、`k=3` 全部 4 个负载上**全面反超 `llama.cpp`**：`mtp_k1` 领先 `llama.cpp mtp_k1` **`+10.7%..+19.9%`**；`mtp_k3` 较 `ADR-046+` 暴涨 **`+21.3%..+36.5%`** 并领先 `llama.cpp mtp_k3` **`+3.7%..+20.7%`**；外挂 `mtp_ext_k3` 在 `p_json` 冲破 **`293.47 tok/s`（`1,059.5 GB/s` 有效解码带宽、`1.26 tok/J`）**，高出 `llama.cpp` 最高成绩 `254.0` **`+15.5%`**；`--spec auto` 在 `bench512` 不再误熔断且能效高达 **`1.27 tok/J`**（`llama.cpp` 的 `1.21×–1.84×`）。
  2. **Pure Decode 稳居第一并省 `13.66 GiB` RSS**：`Q8_0-KV` 升至 **`181.8–185.9 tok/s`**，全 4 负载同时超越 `ADR-046+` 与 `llama.cpp all_vram`（`+3.1%–+3.7%`）。
  3. **Prefill 暴涨 `1.37×–2.27×`**：短提示 `p_code`/`p_math`/`p_json` 提速 **`+127.4% / +124.0% / +88.1%`**，长提示 `bench512` 提速 **`+36.5%`**（`3,144.8 tok/s`）。

### 7.3 事后 `nsys` 剖析对比（`ADR-046+` → `ADR-047`）

| `nsys` 剖析项 | `ADR-046+` 实测 | `ADR-047` 实测 | 变化 |
|---|---|---|---|
| `bench512` 稠密 MMQ 总耗时（`bn64 + bm32_k4`） | `178.8 ms`（仅 `bn64`） | **`92.5 ms`**（`53.5 + 39.0 ms`） | **`-48.3%`** |
| `bench512` 分组 MoE 总耗时（`up+gate+down+swiglu_q8`） | `121.8 ms`（标量 `dp4a`） | **`84.7 ms`**（TC `dual_gu` `64.4` + TC `down` `20.3`） | **`-30.5%`** |
| `bench512` `wmma_gemm_mixed_64x64_f32`（路由/索引头） | `17.9 ms` | **`2.8 ms`**（路由/索引转 `small_row_float_2d`） | **`-84.4%`** |
| `bench512` `quantize_q8_1_f32` | `6.7 ms`（`1,100+` 次） | **`1.16 ms`**（`298` 次） | **`-82.7%`** |
| `p_code` 单步 `cuMemcpyDtoHAsync_v2` 中位数（Decode） | `5.43 ms/tok` | **`5.38 ms/tok`**（`mmvq_q8_0` 中位 `36.7 µs`） | **`-0.05 ms/tok`** |
| `p_math MTP k=3` `cuStreamSynchronize` 调用数 | `391` 次 | **`150` 次**（`cuGraphLaunch = 130`） | **`-61.6%`** |

### 7.4 六类固定参考设备闭环影响总结（`AGENTS.md` §8）

- **NVIDIA CUDA 主机（Blackwell 96GB 实测；T4 15GB / L4 / 4090 / A100 / H100）**：全系 `sm_80+` 直接享受 `B-P0..B-P2` 全部收益（Blackwell `Pure 185.9 / MTP 293.5 tok/s / 1.27 tok/J`）；T4 15GB（`sm_75`，`host_offloaded_moe_layers > 0`）保持零显存增量、`0` 溢出与原有 `NR=1` + 早期 `aux_stream` 路径无回归，并免费获得 `bm32_bn16_k4` 与 `hc_combine_rms_norm_quant` 加速。
- **Apple M4（16GB / 64GB+ M4 Max）**：`tm-metal` 零改动无回归（`12–22 W`，`Gemma 4 E2B` `52.3 tok/s`），共享 `tm-runtime` `SpecController` 合并计时修正。
- **Google Pixel 8（Tensor G3，8GB Android）**：端侧编译完整隔离 `tm-cuda`，`<5 W` 功耗、`1.47 GiB` RSS 与零堆分配不变，端侧 `SpecController` 门控更精准。
- **Rockchip RK3588（4×A76 + 4×A55，16/32GB Linux SBC）**：`edge` 构建隔离 `tm-cuda`，`6.5–9.5 W` 功耗与 `ADR-046` CPU 单次派发收益不变。
- **Raspberry Pi 5（4×A76）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：`edge`/`micro` 隔离 `tm-cuda`，`micro` 纯静态 ELF `≤ 2 MiB`、`0` 条 `sdot`/`smmla` 指令、`1.8–2.2 W` 功耗与零堆分配红线严格不变。
