# Inkling-2-Mini（26B 循环 MoE）NVIDIA L4 24GB 实测：ADR-039 热专家动态显存缓存与 Strata 0.1.72 全显存对比报告

> 日期：2026-12-03  
> 实测数据：`bench/results/nvidia-l4/2026-12-03-inkling2-mini-adr039-and-strata-comparison.json`  
> 关联决策：`docs/DECISIONS.md` `ADR-037` / `ADR-038` / `ADR-039`  
> 关联前置报告：`docs/research/22-inkling2-mini-t4-15gb-strata-comparison.md`

---

## 1. 测试背景与硬件环境

在前两轮 Pure 模式优化（`ADR-037` 可变波宽 GPU 波次暂存预填充、`ADR-038` 混合卸载自适应 `batch_cap=512`）将 15 GiB 级 GPU 上的 `bench512` 预填充累计推升 **`3.97×`** 之后，本轮（**`ADR-039` / 方向 2**）聚焦混合卸载下的 **Decode 阶段**：

1. **每 `DEVICEMAP` 层热专家 VRAM 动态轮换缓存（`CudaInklingMoeCache`）**：利用层放置与波次暂存之后的剩余显存，为被卸载到主机锁页 DDR 的外层 MoE 分配热专家 VRAM 槽位，由 GPU 端捕获安全的频率衰减老化晋升内核 `moe_cache_tick_promote` 零同步自动将高频专家拉入 VRAM；
2. **缓存感知的 GPU+CPU 混合解码切分（`moe_select_gpu_hybrid_slots` + `encode_moe_devmap_gpu`）**：在 `n_tok == 1` 混合解码中，所有 VRAM 命中槽位直接走本地显存计算，仅将前 `k_gpu_miss` 个冷缺失留在 GPU 侧通过满 SM `uint4` 突发暂存（`moe_stage_decode_misses`）处理，剩余冷缺失并行交给主机 CPU DDR 计算；若全部 `ku=8` 命中缓存则完全跳过 CPU 回调与 H2D 拷贝；
3. **Prelude / Epilogue VRAM 区间 `CudaGraphExec` 图捕获**：在既有 `core_prefix_graphs` 之外，将混合模式下的 `prelude_graph`（`embed + rms_norm + 0..prelude_vram_prefix`）与 `epilogue_prefix_graph`（`ce..ce + epilogue_vram_prefix`）纳入 CUDA Graph，削减逐层内核发射 CPU 开销；当 `hybrid_gpu_exps >= ku` 或所有卸载层缓存覆盖率 `≥ 75%` 时自动切入全 48-visit `decode_graphs`；
4. **修复两个既有 CUDA 内核隐患**：修正 `moe_cache_tick_promote` 驱逐旧专家时 `slot_of_exp[old_e] = -1` 漏写 `-1 - int32_t(old_e)` 导致的回查偏移错误，并补全 `moe_stage_decode_misses` 空表回退与 `0xFFFFFFFFu` 跳过哨兵。

### 实测环境（Google Colab NVIDIA L4）

| 项目 | 规格 |
|---|---|
| GPU | **NVIDIA L4**（`23,034 MiB` GDDR6，`sm_89` Ada Lovelace，`300 GB/s`，PCIe Gen3 ×16，Driver `580.82.07`，CUDA 13.0） |
| CPU / RAM | `12 vCPU` Intel Xeon @ `2.20 GHz`（AVX2 / AVX-512），`52.0 GiB` RAM |
| 模型 | `Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.47 GiB`，24 物理层 / 48 循环访问，`blk.00..19` 为 `NVFP4`，`blk.20..23` 为 `Q5_K` gate_up + `Q8_0` down，`128` 专家取 top-8） |
| 协议 | `max_ctx = 2048`、`kv_type = fp16`、`temperature = 0`（贪心）、`--spec off` / `--draft off`（Pure 模式），每负载 3 轮取中位数；`Strata 0.1.72` 通过交错三负载验证 `reused_tokens == 0` |
| 负载 | `bench512`（`512t`，`n=128` 及长生成 `n=256`）、`p_code`（`117t` Rust SPSC 队列代码补全，`n=128`）、`p_prose`（`70t` 架构散文分析，`n=128`） |

---

## 2. 真机 0-ULP 正确性校验（Colab L4）

在运行真实 26B 模型前，在同台 NVIDIA L4 上运行了含新增 `Sub-test 2b`（`TM_CUDA_MOE_CACHE_EXPERTS=2`、`W=1` 与 `W=6` 预填充 + 6 步 `decode_graphs` 含晋升与驱逐 `-1 - old_e`、`HYBRID_GPU_EXPS=1` 缓存感知混合解码）的全量 CUDA 对齐测试：

- `parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap`：**PASS（18.16 s）** — 全 GPU 缓存预填充（`W=1`/`W=6`）与 6 步全图解码（含热替换驱逐）与全显存 `cuda_vram` **`0-ULP` 逐位一致**；缓存感知 GPU+CPU 混合解码 6 步 Top-1 100% 一致；
- `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe`：**PASS（7.86 s）** — 零回归。

---

## 3. 混合卸载同机 A/B 实测（14 GiB 与 15 GiB 显存预算）

为在 23 GiB L4 上精确复现 `14 GiB`（4 层卸载）与 `15 GiB`（T4 等效 3 层卸载）的显存水位，`ADR-039` 引入 `vram_free_floor` 确保 `TM_CUDA_INKLING2_VRAM_MIB` 同步约束层放置、波次暂存和热专家缓存三者总预算；对照组为同一代码库修改前备份的独立二进制 `tinymodel.adr038`。

### 3.1 Group 1a：14 GiB 显存预算（`TM_CUDA_INKLING2_VRAM_MIB=13800`，`vram=20, devmap=4`）

三组均保持 `tiered_cuda(vram=20,devmap=4,nvme=0)`（零挤占常驻显存层）及 `batch_cap=512`；`ADR-039` 自动分配 **`W=24 × 3.48 MiB`** 暂存槽 + **`8/128` 热专家 VRAM 缓存/层**（峰值显存 `14,212 MiB` vs `14,150 MiB`，仅 `+62 MiB`；主机 RSS 反而从 `3,562.6` 降至 `3,360.9 MiB`）。

| 负载 | `ADR-038` 基线 (`pp` / `tg`) | **`ADR-039 auto`** (`pp` / `tg`) | `ADR-039` vs `038` Decode 增益 | `ADR-039` 强制全 GPU (`HYBRID_GPU_EXPS=8`) | 128t 贪心哈希一致性 |
|---|---|---|---|---|---|
| `bench512` (`512t→128t`) | `319.97` / `28.18 tok/s` | `317.63` / **`29.21 tok/s`** | **`+3.7%`** (`35.48 → 34.24 ms/t`) | `315.58` / `25.95 tok/s` | 三组全同 (`d74e040f6d387304`) |
| `p_code` (`117t→128t`) | `180.91` / `32.09 tok/s` | **`182.23`** / **`32.97 tok/s`** | **`+2.7%`** (`31.16 → 30.33 ms/t`) | `182.20` / `28.01 tok/s` | 三组全同 (`4db038ba0cf9011d`) |
| `p_prose` (`70t→128t`) | `137.28` / `32.63 tok/s` | **`139.89`** / **`33.14 tok/s`** | **`+1.6%`** (`30.64 → 30.17 ms/t`) | `139.93` / `28.91 tok/s` | 三组全同 (`84d731c1a3b694e3`) |
| `bench512_n256` (`512t→256t`) | `316.34` / `27.83 tok/s` | **`316.83`** / **`28.62 tok/s`** | **`+2.8%`** (`35.93 → 34.94 ms/t`) | `316.84` / `25.57 tok/s` | 前 128t 全同（注 1） |

> 注 1：全部三类负载的 128-token 贪心哈希不仅在 14 GiB / 15 GiB 组内一致，而且与 23 GiB 全显存 `device-vram` **100% 完全一致**。`bench512_n256` 在超过 ~150 步自回归后，GPU（`Q8_1`）与 CPU（`Q8_K`）动态分担专家的 1-ULP 舍入差异在极近 Top-2 处产生分叉，属正常异构浮点边界现象。

**关键架构验证**：在仅有 `8/128`（`6.25%`）热缓存槽位的 PCIe Gen3 ×16 环境下，强制 `HYBRID_GPU_EXPS=8`（全 GPU PCIe 拉取冷专家）解码降至 `25.95–28.91 tok/s`，比 **`ADR-039 auto`**（缓存命中走 VRAM + 冷缺失由 GPU/CPU 双通道协同 + Prelude/Core 图捕获）慢 `11.2%–15.0%`。这直接用实测数据验证了 `can_run_all_gpu_decode()` 仅在显式 `HYBRID_GPU_EXPS >= ku` 或缓存覆盖 `≥ 75%` 时才切全 GPU 解码的启发式设计。

### 3.2 Group 1b：15 GiB T4 等效预算（`TM_CUDA_INKLING2_VRAM_MIB=14572`，`vram=21, devmap=3`）

严格维持 `tiered_cuda(vram=21,devmap=3,nvme=0)`（峰值显存 `14,994 MiB` vs `14,940 MiB`，主机 RSS `2,568.9 MiB`，平均功耗 `39.5 W`），`ADR-039 auto` 自动分配 **`W=24 × 3.48 MiB`** + **`10/128` 热专家 VRAM 缓存/层** + **Prelude (`blk.0..4`) / Core (`blk.4..20`) / Epilogue (`blk.20`) 完整 VRAM 图捕获**，在**全部三项负载的 Prefill 和 Decode 上双向全面领先 `ADR-038`**：

| 负载 | `ADR-038` (`pp` / `tg`) | **`ADR-039 auto`** (`pp` / `tg`) | Prefill 增益 | Decode 增益 | 128t 哈希 |
|---|---|---|---|---|---|
| `bench512` (`512t→128t`) | `322.69` / `29.69 tok/s` | **`326.35`** / **`30.53 tok/s`** | **`+1.1%`** | **`+2.8%`** (`33.68 → 32.75 ms/t`) | `d74e040f6d387304` ✅ |
| `p_code` (`117t→128t`) | `191.91` / `33.70 tok/s` | **`195.61`** / **`34.24 tok/s`** | **`+1.9%`** | **`+1.6%`** (`29.68 → 29.20 ms/t`) | `4db038ba0cf9011d` ✅ |
| `p_prose` (`70t→128t`) | `149.94` / `33.96 tok/s` | **`152.74`** / **`34.95 tok/s`** | **`+1.9%`** | **`+2.9%`** (`29.45 → 28.61 ms/t`) | `84d731c1a3b694e3` ✅ |

---

## 4. Group 2：NVIDIA L4 23 GiB 全显存 `tinymodel` Pure vs `Strata 0.1.72` Pure 同机对比

在 L4 原始 23 GiB 显存下（无任何环境变量），双方均可将全部 24 层 `3,072` 个专家放进 VRAM（`tinymodel` 为 `device-vram` 全 48-visit `decode_graphs`；`Strata 0.1.72` 为 `experts=3072 GPU0, chunk=2048`）：

| 指标 / 负载 | **`tinymodel --cuda` (Pure)** | `Strata 0.1.72 CUDA` (Pure) | 对比结果 |
|---|---|---|---|
| **冷启动加载时间** | **`4.55 s`** | `27.86 s` | **`tinymodel` 快 `6.12×`** |
| **峰值显存（VRAM）** | **`17,090 MiB`** (`16.69 GiB`) | `20,020 MiB` (`19.55 GiB`) | **`tinymodel` 省 `2.86 GiB`** |
| **平均 GPU 功耗** | **`49.4 W`** | `52.8 W` | **`tinymodel` 省 `3.4 W`** |
| **`p_code` Decode (`tg128`)** | **`39.15 tok/s`** (`25.54 ms/t`) | `34.90 tok/s` (`28.65 ms/t`) | **`tinymodel` 反超 `+12.2%`** |
| **`p_prose` Decode (`tg128`)** | **`39.74 tok/s`** (`25.16 ms/t`) | `34.94 tok/s` (`28.62 ms/t`) | **`tinymodel` 反超 `+13.7%`** |
| **`bench512` Decode (`tg128`)** | `34.11 tok/s` (`29.31 ms/t`) | **`34.52 tok/s`** (`28.97 ms/t`) | 基本持平（`98.8%`） |
| **`bench512` Prefill (`pp512`)** | `352.64 tok/s` (`1451.9 ms`) | **`873.57 tok/s`** (`586.1 ms`) | `Strata` 快 `2.48×` |
| **`p_code` Prefill (`pp117`)** | `251.87 tok/s` (`464.5 ms`) | **`443.69 tok/s`** (`263.7 ms`) | `Strata` 快 `1.76×` |
| **`p_prose` Prefill (`pp70`)** | `199.68 tok/s` (`350.6 ms`) | **`346.36 tok/s`** (`202.1 ms`) | `Strata` 快 `1.73×` |

### 瓶颈解剖与下一步 Pure 优化线索

1. **全显存 Decode 优势来源**：`tinymodel` 通过整网 48-visit 单次 `CudaGraphExec` 发射、原生 `Q8_0` 紧致主干与融合双门控 `moe_indexed_dual_gu_act_f32`，在 `p_code`/`p_prose` 上达到 **`39.15–39.74 tok/s`**（在 L4 `300 GB/s` 显存带宽上折算有效带宽利用率已非常高，领先 `Strata` `+12.2%–13.7%`）；而 `bench512`（上下文 `512→640`）相对 `p_prose`（`70→198`）多出 `~4.1 ms/tok`，说明长上下文下 `inkling2_rel_attn_f16_kv` 的全注意力 KV 读取尚有 Split-KV Flash-Decoding 空间。
2. **全显存 Prefill 差距根因**：`Strata` 在 L4（`sm_89`）上启用 `chunk=2048` 与针对性优化的 `NVFP4`/融合相对位置 Flash-Attention 预填充内核；而 `tinymodel` 仍使用 `compute_75` PTX、固定 `batch_cap=512` 与基础 `rel_attn` prefill 内核，后续若将全显存 `Inkling2` 的稠密投影/MoE 分组 GEMM 升级为 `sm_80/sm_89` 异步流水线并优化 `rel_attn` prefill，预计可将 L4/RTX 4090 全显存预填充进一步推升 `1.8×–2.3×`。

---

## 5. 三轮 Pure 优化累计效果总览（`ADR-037` → `ADR-038` → `ADR-039`）

| 阶段 | 核心改动 | 代表指标（同机 A/B） | 正确性与资源 |
|---|---|---|---|
| **初始基线（T4 15GB）** | 混合 `DEVICEMAP` 预填充 3/4 专家落 CPU | `bench512` `39.99 tok/s`，`tg` `23.38–25.70` | `21 VRAM + 3 DEVICEMAP`，RSS `2.51 GiB` |
| **`ADR-037`（方向 0）** | 可变波宽 `W` GPU 波次暂存预填充 | T4 `bench512` **`38.84 → 113.40 tok/s` (`2.92×`)** | `0-ULP`，零挤占常驻层 |
| **`ADR-038`（方向 1）** | 混合卸载自适应 `batch_cap=512` + 窗口分块 | T4 `bench512` **`114.76 → 158.83 tok/s` (`+38.4%`，累计 `3.97×`)** | `0-ULP`，TTFT `12.80 s → 3.22 s` |
| **`ADR-039`（方向 2）** | `DEVICEMAP` 热专家 VRAM 动态缓存 + 缓存感知混合切分 + Prelude/Epilogue 图捕获 | L4 14GB/15GB 全负载 Decode **`+1.6%–3.7%`**（15GB Prefill 同步 **`+1.1%–1.9%`**）；23GB 全显存 Decode **`39.15–39.74 tok/s`（领先 Strata `+12.2%–13.7%`）** | `0-ULP` 6 步全图含驱逐通过，零挤占常驻层 |

---

## 6. 六大固定参考设备全覆盖分析（按 `AGENTS.md` §8）

| 参考设备 | 硬件画像 | `ADR-039` 影响与部署/性能/功耗分析 |
|---|---|---|
| **独立 CUDA 主机（NVIDIA L4 24GB / Tesla T4 15GB / RTX 4090 / T1000 8GB）** | PCIe Gen3/4 ×16，`8–24 GiB` VRAM | 凡触发 `DEVICEMAP` 混合卸载的场景（12–16 GB 显存跑 16 GB `Inkling-2-Mini`、8 GB T1000 卸载更多层）均自动从剩余显存切出热专家缓存槽位（`8–10+` 槽/层）并启用 Prelude/Epilogue 图捕获，零挤占常驻层、零 OOM；当缓存覆盖 `≥75%`（如高剩余显存或 C2C/PCIe Gen5 主机）自动切入全 48-visit `decode_graphs`。L4 23 GB 全显存实测加载仅 `4.55 s`、功耗 `49.4 W`、短中上下文 Decode `39.15–39.74 tok/s`。 |
| **Apple M4（16GB 统一内存，macOS）** | `120 GB/s` 统一内存，Metal GPU + NEON/i8mm/SME2 | 无 PCIe 卸载路径，`tm-metal` 零改动、零回归；`Inkling-2-Mini UD-Q4_K_M`（15.47 GiB）在 16 GB M4 上受统一内存上限约束仍以较小模型（≤9B 稠密或低比特裁剪）为主力，若未来引入统一内存按层/按专家流式加载，可直接复用 `ADR-039` 的频率衰减老化缓存与 `slot_of_exp = -1 - e` 映射约定。 |
| **Google Pixel 8（Tensor G3，8 GB LPDDR5X，Android）** | `1×X3 + 4×A715 + 4×A510` + `Mali-G715`，`~51 GB/s`，`3–5 W` 持续功耗包络 | 端侧构建完全隔离 `tm-cuda`，`aarch64` 二进制体积、零拷贝 `mmap` 与既定功耗包络零变化；受 8 GB RAM 与热设计功耗约束，Pixel 8 仍聚焦 `≤3B` 端侧模型（`Gemma 4 E2B` `14.56 tok/s`、`Qwen3.5-0.8B` `38.96 tok/s`）。`ADR-039` 验证的“热点槽位驻留快存 + 冷缺失回退慢存且不挤占主干常驻区”思路同样适用于未来手机端 UFS 4.0 闪存稀疏 MoE 流式试验。 |
| **Rockchip RK3588（`4×A76 + 4×A55`，8/16/32 GB LPDDR4X/5，Linux SBC）** | `Mali-G610` + `RKNPU2`，`~34–42 GB/s`，`6–12 W` | `edge` 交叉构建完全隔离 `tm-cuda`，零二进制与内存开销。对 `16 GB / 32 GB` RK3588 主板，在 CPU + NVMe `O_DIRECT` 路线下已有 `tm-models` 的 `NvmeLayerRamCache`（同源频率衰减老化策略）；若后续在 `tm-vulkan`（`Mali-G610`）上接入稀疏 MoE 分级缓存，可直接复用本轮在 CUDA 上验证通过的 `slot_of_exp` 驱逐与热晋升状态机。 |
| **Raspberry Pi 5（`4× Cortex-A76`，4/8 GB LPDDR4X）** | `~17 GB/s`，`edge` 档，`5–8 W` | `edge` 交叉编译与运行时完全不受 `tm-cuda` 改动影响；无回归风险，聚焦 `≤3B` 端侧推理。 |
| **Raspberry Pi 4B / Zero 2W（`ARMv8.0 NEON`，512 MB–4 GB）** | `micro` 档，`≤2 MiB` 静态 ELF，`<350 MB` 内存上限 | `micro` 纯静态 `aarch64-unknown-linux-musl` 体积与生成路径零堆分配硬性约束 100% 保持不变。 |
