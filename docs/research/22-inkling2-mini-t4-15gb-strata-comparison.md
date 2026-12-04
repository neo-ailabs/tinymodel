# 22 — `Inkling-2-Mini` 在 NVIDIA Tesla T4 (15GB) 上与 `Strata 0.1.72` 同机对比及 `ADR-037` Pure 预填充波次暂存优化实测报告

> 日期：2026-12-02  
> 关联决策：[ADR-038](../DECISIONS.md)、[ADR-037](../DECISIONS.md)、[ADR-032](../DECISIONS.md)、[ADR-030](../DECISIONS.md)、[ADR-027](../DECISIONS.md)  
> 运行时配置登记：[SETTINGS.md](../SETTINGS.md)（`TM_CUDA_PREFILL_STAGE_SLOTS`、`TM_CUDA_HYBRID_GPU_EXPS`、`TM_CUDA_INKLING2_VRAM_MIB`）  
> 原始基准 JSON：[2026-12-02-inkling2-mini-strata-0.1.72-comparison.json](../../bench/results/nvidia-t4/2026-12-02-inkling2-mini-strata-0.1.72-comparison.json)、[2026-12-02-inkling2-mini-pure-prefill-staging.json](../../bench/results/nvidia-t4/2026-12-02-inkling2-mini-pure-prefill-staging.json)、[2026-12-02-inkling2-mini-hybrid-batchcap.json](../../bench/results/nvidia-t4/2026-12-02-inkling2-mini-hybrid-batchcap.json)  
> 固定参考设备档案：[08-pixel8.md](08-pixel8.md)、[10-rk3588.md](10-rk3588.md)、[06-rpi4b-deployment.md](06-rpi4b-deployment.md)

---

## 1. 测试环境与基准协议

- **实测硬件（Google Colab / Cloudflare SSH 隧道）**：
  - **GPU**：**NVIDIA Tesla T4**（Turing `sm_75`，`40` SMs，显存 **`15,360 MiB` ≈ `15.0 GiB` GDDR6**，理论带宽 `320.1 GB/s`，驱动 `580.82.07`，CUDA `13.0`）
  - **CPU / 主机内存**：8 vCPU Intel Xeon @ 2.00GHz（`AVX2` / `AVX-512`），可用主机内存 **`50.99 GiB`**，Swap `0 B`
- **评测模型**：`unsloth/Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.47 GiB`，24 物理层 / 48 循环逻辑层，`20` 层 `NVFP4 + .scale` + `4` 层 `Q5_K/Q8_0` 专家 + `Q8_0` 稠密主干）+ `Old_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`（`383.6 MiB`）
- **对照引擎**：
  - **`tinymodel --cuda`**：基线版（`main @ 1dd0684`）与本次 **`ADR-037`** 波次暂存优化版（同机同会话 A/B：`auto` vs `TM_CUDA_PREFILL_STAGE_SLOTS=0`）
  - **`Strata v0.2.24`**：官方 `strata-inkling-0.1.72-linux-x86_64-cuda-cuda13`
- **公平测量控制（严守 `AGENTS.md` §5 规则 #8）**：
  - 统一 `max_ctx = 2048`、`kv = fp16`（`--kv-type f16` vs `--kv fp16`）、`temperature = 0`（贪心）、`n_predict = 128`、三类固定负载各跑 **3 轮取中位数**，`Strata --serve` 交错发送三类提示词并校验每轮 `reused_tokens == 0`：
    1. **`bench512`**：512 token 稀疏 MoE 推理系统技术说明；
    2. **`p_code`**：117 token Rust `no_std` 无锁 SPSC 环形缓冲区代码续写；
    3. **`p_prose`**：70 token 循环 MoE / GDN / 投机解码架构权衡英文技术散文。

---

## 2. 基线同机全量对比（优化前 vs `Strata 0.1.72`）

| 引擎与模式 | 专家分布 (GPU / Host) | 加载耗时 | 峰值 VRAM | 峰值主机 RSS | 平均功耗 | `bench512` 预填充 (`512t`) | `p_code` 预填充 (`117t`) | `p_prose` 预填充 (`70t`) | `bench512` 解码 (`tg128`) | `p_code` 代码解码 (`tg128`) | `p_prose` 散文解码 (`tg128`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel --cuda` (Pure 基线)** | **21/24 层 (`2,688 / 384`)** | **`16.29 s`** | **`14,383 MiB`** | **`2,570 MiB`** | **`40.8 W`** | `39.99 tok/s` (`12.80 s`) | `36.93 tok/s` (`3.17 s`) | `25.21 tok/s` (`2.78 s`) | `23.50 tok/s` | **`25.09 tok/s`** | **`25.70 tok/s`** |
| **`Strata 0.1.72 CUDA` (Pure)** | `2,211 / 861` (`InkTier` 换入) | `51.56 s` | `14,491 MiB` | `19,334 MiB` | `48.9 W` | **`326.59 tok/s`** (`1.57 s`) | **`133.91 tok/s`** (`0.87 s`) | **`95.81 tok/s`** (`0.73 s`) | **`26.16 tok/s`** *(首轮 23.09)* | `23.91 tok/s` | `24.94 tok/s` |
| `tinymodel --cuda (+DSpark)` | 20/24 层 (`2,560 / 512`) + GPU DSpark | `16.06 s` | `14,025 MiB` | `3,367 MiB` | `42.5 W` | `35.12 tok/s` (`14.58 s`) | `30.20 tok/s` (`3.87 s`) | `22.21 tok/s` (`3.15 s`) | `22.60 tok/s` | `17.58 tok/s` | `22.11 tok/s` |
| `Strata 0.1.72 CUDA (+DSpark)` | `2,074 / 998` *(启动退回 `off`)* | `54.57 s` | `14,491 MiB` | `19,594 MiB` | `48.1 W` | `313.76 tok/s` (`1.63 s`) | `125.56 tok/s` (`0.93 s`) | `87.83 tok/s` (`0.80 s`) | `24.65 tok/s` | `22.35 tok/s` | `23.43 tok/s` |

基线诊断清晰指向 **`tinymodel` Pure 混合卸载预填充**这一首要短板：
- 解码与资源占用 `tinymodel` 已全面占优（代码/散文解码快 `+3.0%–4.9%`，加载快 **`3.17×`**，主机内存省 **`7.5×`**［`2.51 GiB` vs `18.88 GiB`］，功耗低 **`16.6%`**，显存多放 `+477` 个常驻专家）；
- 唯独预填充明显落后（`bench512` `39.99` vs `326.59 tok/s`，`p_code` `36.93` vs `133.91 tok/s`，`p_prose` `25.21` vs `95.81 tok/s`）。

---

## 3. 根因剖析与 `ADR-037` 优化实现

### 3.1 根因定位
在 `crates/tm-cuda/src/inkling2_runner.rs::run_layer_hybrid` 中，对 3 层经 `CU_MEMHOSTREGISTER_DEVICEMAP` 映射的零拷贝主机 MoE 层执行 `n_tok >= 16` 预填充时：
- 旧逻辑让 GPU 直接经 PCIe 零拷贝读取仅 `ne / 4 = 32` 个专家（且 `wmma` 瓦片跨步访问导致多次重复 PCIe 事务放大），而将其余 **`3/4`（96 个专家）全部下发给 8 vCPU CPU 回调** 计算；
- 在 Colab 8 线程 Xeon（主频 2.00 GHz）上，这 3 层×96 专家的 CPU 矩阵乘吞掉了 `12.80 s` 预填充耗时中的绝大部分（约 `9 s`）。

### 3.2 `ADR-037` 实现方案
1. **CUDA 波次暂存内核可变波宽参数化（`crates/tm-cuda/kernels/cuda_ops.cu` & `src/kernels.rs`）**：
   - 将 `moe_stage_miss_wave` 与 `wmma_moe_grouped_filtered_f32`（`filter_mode == 2`）原先硬编码的 `64` 槽（`rank >> 6` / `rank & 63`）参数化为 `int wave_slots`（`rank / wave_slots` / `rank % wave_slots`），保持 `llama_runner` 传入 `MOE_STAGE_SLOTS = 64` 零回归。
2. **剩余显存零挤占分配 `InklingPrefillStage`（`crates/tm-cuda/src/inkling2_runner.rs`）**：
   - 在全部 21 个常驻 VRAM 层与 scratch 分配完毕后，仅利用剩余空闲显存（扣除 `256 MiB` 安全余量）动态计算 `W = min(64, budget / slot_cap_bytes)`（`W < 4` 自动禁用），支持 `TM_CUDA_PREFILL_STAGE_SLOTS` 显式覆盖（`0` 禁用，`1..=64` 强制槽数）；在 15 GiB Tesla T4 上自动获得满配 **`W = 64 × 3.48 MiB`（`222.7 MiB`）**，**绝不挤占任何常驻 VRAM 层**（`weights_mode` 严格保持 `tiered_cuda(vram=21,devmap=3,nvme=0)`）。
3. **100% GPU 波次暂存 WMMA 预填充（`encode_moe_staged`）**：
   - 对 `DEVICEMAP` 层的 `n_tok >= 16` 预填充，先执行 `moe_build_expert_buckets` + `moe_build_active_miss_list`（`slot_of_exp = 0` 视为全量活跃专家），按 `n_waves = ceil(min(ne, n_tok*ku) / W)` 无主机同步循环：每波次用 `moe_stage_miss_wave` 以 16B `uint4` 合并读经 PCIe 仅读 **1.0×** 权重进 VRAM 暂存区，再直接跑与全 VRAM 路径完全相同的 `wmma_moe_grouped_filtered_f32` + 融合 `inkling2_situ_glu_fused_f32` + `moe_reduce_slots_f32`；
   - 全程生成/预填充路径零堆分配，且在 T4 实机 `parity_cuda_inkling2_mixed_nvfp4_q5k_vram_and_devicemap` 中通过 `auto (W=64)`、`W=3`（2 波）、`W=1`（4 波）相对全显存 WMMA 的 **`0-ULP` 逐位一致** 校验。

---

## 4. `ADR-037` 优化后同机 A/B 实测结果（Tesla T4 15 GiB）

### 4.1 主体 A/B 对比（同会话同二进制：`auto W=64` vs `W=0` vs `Strata 0.1.72`）

| 引擎与模式 | 专家分布 & 暂存 | 加载耗时 | 峰值 VRAM | 峰值主机 RSS | 平均功耗 | `bench512` 预填充 (`512t`) | `p_code` 预填充 (`117t`) | `p_prose` 预填充 (`70t`) | `bench512` 解码 (`tg128`) | `p_code` 代码解码 (`tg128`) | `p_prose` 散文解码 (`tg128`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel --cuda` (`ADR-037` auto)** | `21 VRAM + 3 DEVICEMAP`<br>**`W=64 × 3.48 MiB`** | **`16.47 s`** | `14,607 MiB` | **`2,561 MiB`** | **`41.3 W`** | **`113.40 tok/s`**<br>(`4.51 s`, **`2.92×`**) | **`100.79 tok/s`**<br>(`1.16 s`, **`2.75×`**) | **`77.78 tok/s`**<br>(`0.90 s`, **`3.15×`**) | **`22.84 tok/s`**<br>*(+3.1% vs W=0)* | **`24.40 tok/s`**<br>*(-0.4% vs W=0)* | **`24.78 tok/s`**<br>*(+0.6% vs W=0)* |
| `tinymodel --cuda` (A/B `W=0` 旧路径) | `21 VRAM + 3 DEVICEMAP`<br>无暂存 | `16.67 s` | `14,383 MiB` | `2,570 MiB` | `45.5 W` | `38.84 tok/s` (`13.18 s`) | `36.61 tok/s` (`3.20 s`) | `24.67 tok/s` (`2.84 s`) | `22.15 tok/s` | `24.51 tok/s` | `24.63 tok/s` |
| `Strata 0.1.72 CUDA` (Pure 参考) | `2,211 GPU / 861 Host`<br>`InkTier` 动态换入 | `51.56 s` | `14,491 MiB` | `19,334 MiB` | `48.9 W` | `326.59 tok/s` (`1.57 s`) | `133.91 tok/s` (`0.87 s`) | `95.81 tok/s` (`0.73 s`) | `26.16 tok/s` | `23.91 tok/s` | `24.94 tok/s` |

- **预填充大幅跃升 `2.75×–3.15×`**：`bench512` 从 `38.84` 跃至 **`113.40 tok/s`（TTFT 从 `13.18 s` 压降至 `4.51 s`，净省 `8.67 s`）**；日常短提示 `p_code`（`117t`）达 **`100.79 tok/s`（TTFT `1.16 s`，仅差 Strata `0.29 s`）**、`p_prose`（`70t`）达 **`77.78 tok/s`（TTFT `0.90 s`，仅差 Strata `0.17 s`，达 Strata 速度的 `81.2%`）**。
- **零解码回退 + 零精度损失**：同会话 A/B 解码吞吐完全持平略升（`+3.1% / -0.4% / +0.6%`；相比早先基线 `23.50/25.09/25.70` 约 `~2.5%` 的绝对波动在 `W=0` 对照组同幅出现，属 Colab 共享宿主机波动）；三类负载 128-token 贪心哈希（`d74e040f6d387304`、`4db038ba0cf9011d`、`84d731c1a3b694e3`）在 `auto W=64`、`W=0` 与原基线之间 **100% 逐位一致**。
- **低功耗与低内存优势完整保留**：峰值主机 RSS 仍仅 **`2.50 GiB`**（`Strata` 的 `1/7.5`），加载仍快 **`3.13×`**，平均功耗因消除 CPU 长时间等待而进一步降至 **`41.3 W`**（比 `W=0` 低 `4.2 W`，比 `Strata` 低 `7.6 W`）。

### 4.2 `TM_CUDA_HYBRID_GPU_EXPS` 单步解码并行分担扫描（3 轮中位数）

固定启用 `ADR-037`（`W=64`），扫描 3 层 `DEVICEMAP` 单步解码中 GPU PCIe 分担的 top-k 专家数 `k_gpu ∈ {0, 1, 2, 4, 8}`（其余 `8 - k_gpu` 由 8 vCPU CPU 同步计算）：

| `TM_CUDA_HYBRID_GPU_EXPS` | 分工模式 (`GPU / CPU`) | `p_code` 预填充 | `p_code` 解码 (`tg128`) | `p_prose` 预填充 | `p_prose` 解码 (`tg128`) | 128-tok 贪心哈希一致性 |
|---:|---|---:|---:|---:|---:|---|
| `0` | `0 GPU / 8 CPU`（纯 CPU 算冷层） | `99.10 tok/s` | `23.16 tok/s` | `77.76 tok/s` | `23.93 tok/s` | 100% 一致 |
| `1` | `1 GPU / 7 CPU` | `101.03 tok/s` | `23.57 tok/s` | `76.95 tok/s` | `24.33 tok/s` | 100% 一致 |
| `2` *(默认)* | `2 GPU / 6 CPU` | `99.85 tok/s` | `24.03 tok/s` | `76.69 tok/s` | `24.53 tok/s` | 100% 一致 |
| **`4`** | **`4 GPU / 4 CPU`** | `98.23 tok/s` | **`24.62 tok/s`** | `77.30 tok/s` | **`24.74 tok/s`** | 100% 一致 |
| `8` | `8 GPU / 0 CPU`（纯 PCIe 零拷贝） | `99.07 tok/s` | `21.30 tok/s` | `77.29 tok/s` | `21.55 tok/s` | 100% 一致 |

结论：在 T4（PCIe Gen3 ×16）+ 8 vCPU Xeon 上，GPU+CPU 异步并行分担明显优于纯 CPU（`k=0`）和纯 GPU 零拷贝（`k=8`），在 **`k=4`** 达到解码甜点（`24.62 / 24.74 tok/s`，领先 `Strata 0.1.72` `p_code` `23.91` 约 `+3.0%`）；默认 `k=2` 已接近最优，本次保持默认不变。

### 4.3 `ADR-038` 自适应 `batch_cap`（`128 → 512`）同机 A/B 实测

在 `ADR-037` 基础上，利用层放置后的剩余 VRAM 自适应将混合模式 `batch_cap` 从 `128` 放宽至 `512`（同时预留 `stage_reserve` 保证波次暂存可用，并将旧 `host_win` 回调按 `MAX_INKLING2_WINDOW = 256` 分块）。在同台 Tesla T4 上实测自动选中 **`batch_cap = 512`（`+255.2 MiB scratch, rem 399.4 MiB, stage reserve 98.7 MiB`）+ `W = 14 × 3.48 MiB`**，同会话 A/B 对比如下：

| 引擎与模式 | 配置与显存占用 | 加载耗时 | 峰值主机 RSS | 平均功耗 | `bench512` 预填充 (`512t`) | `p_code` 预填充 (`117t`) | `p_prose` 预填充 (`70t`) | `bench512` 解码 (`tg128`) | `p_code` 解码 (`tg128`) | `p_prose` 解码 (`tg128`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel --cuda` (`ADR-038`)** | `21 VRAM + 3 DEVICEMAP`<br>`batch_cap=512, W=14`, `14,677 MiB` | `16.58 s` | **`2,575 MiB`** | **`39.8 W`** | **`158.83 tok/s`**<br>(`3.22 s`, **`+38.4%`** vs 037 / **`3.97×`** vs 原基线) | **`105.10 tok/s`**<br>(`1.11 s`) | **`81.77 tok/s`**<br>(`0.86 s`, `85.3%` Strata) | **`23.50 tok/s`**<br>*(+1.0% vs 037)* | **`24.99 tok/s`**<br>*(+4.5% vs Strata)* | **`25.71 tok/s`**<br>*(+3.1% vs Strata)* |
| `tinymodel --cuda` (`ADR-037` 基线) | `21 VRAM + 3 DEVICEMAP`<br>`batch_cap=128, W=64`, `14,607 MiB` | `16.52 s` | `2,561 MiB` | `41.4 W` | `114.76 tok/s` (`4.46 s`) | `105.15 tok/s` (`1.11 s`) | `82.05 tok/s` (`0.85 s`) | `23.26 tok/s` | `24.93 tok/s` | `25.47 tok/s` |
| `Strata 0.1.72 CUDA` (Pure 参考) | `2,211 GPU / 861 Host`<br>`InkTier`, `14,491 MiB` | `51.56 s` | `19,334 MiB` | `48.9 W` | `326.59 tok/s` (`1.57 s`) | `133.91 tok/s` (`0.87 s`) | `95.81 tok/s` (`0.73 s`) | `26.16 tok/s` | `23.91 tok/s` | `24.94 tok/s` |

- **长提示预填充再跃升 `+38.4%`（累计 `3.97×`）**：`bench512` 单批完成，TTFT 从最初 `12.80 s → 4.46 s → 3.22 s`；峰值显存仅净增 `+70 MiB`（`stage_buf` 弹性收缩腾出缓冲），常驻层严格保持 `vram = 21`。
- **短提示与解码零回退、哈希 100% 逐位一致**：`p_code` / `p_prose` 预填充持平（变化 `< 0.4%`），解码全面略升（`+0.2%–1.0%`，代码与散文均反超 `Strata 0.1.72`），三类负载（包括 1-chunk vs 4-chunk 的 `bench512`）128-token 贪心哈希（`d74e040f6d387304` / `4db038ba0cf9011d` / `84d731c1a3b694e3`）全部 **100% 一致**。

---

## 5. 六大固定参考设备部署、性能、延迟与功耗分析（`AGENTS.md` §8）

| 参考设备 | 硬件与带宽特征 | `ADR-037` 受益与部署边界 | 实测 / 折算吞吐与内存水位 | 延迟（TTFT）与功耗 / 能效特征 |
|---|---|---|---|---|
| **1. Host 独立 CUDA 卡**<br>**Tesla T4 (15GB)** / RTX 2080 Ti (22GB) / T1000 (8GB) / RTX 4090 (24GB) | T4：`15 GiB` GDDR6 (`320 GB/s`) + PCIe Gen3 + 8T Xeon；2080 Ti：`22 GiB` (`616 GB/s`) | ✅ **直接受益 `ADR-037`**：任何触发 `DEVICEMAP` 混合卸载的 8–22 GB CUDA 卡（如 T4 跑 `UD-Q4_K_M`、2080 Ti 跑 `Q8_0`、T1000 8GB 跑 `UD-Q4_K_M`）均可在零挤占常驻层前提下将预填充提速 **`2.7×–3.2×`** | • **T4 (15GB) `UD-Q4_K_M` Pure**：`pp512 = 113.40`（`2.92×`）、`p_code pp = 100.79`、`tg = 24.40–24.78 tok/s`，主机 RSS 仅 **`2.50 GiB`**<br>• **2080 Ti (22GB) `Q8_0`**：此前 `pp512 = 155.65`，启用可变波宽暂存后预计同步提升至 `230–280 tok/s`<br>• **T1000 (8GB) `UD-Q4_K_M`**：`tg = 8.05 tok/s`，`W = 16–32` 小波宽显著改善短提示首字延迟 | T4 `p_code` TTFT 从 `3.20 s` 降至 **`1.16 s`**、`bench512` TTFT 从 `13.18 s` 降至 **`4.51 s`**；平均功耗仅 **`41.3 W`（`~1.7 J/tok`）**，低于 `Strata` `48.9 W` |
| **2. Apple M4 开发机**<br>（`16 GB / 24–32 GB+` macOS UMA） | 10 核 CPU (`NeonI8mm`/`SME2`) + 10 核 Metal GPU，`102–120 GB/s` 统一内存 | ℹ️ 无 PCIe 卸载路径，本次 CUDA 改动对 `tm-metal` 零侵入；`16 GB` UMA 靠 `F_NOCACHE` 流式防压缩 | • 端侧甜点：`Qwen3.5-0.8B` **`129.0 tok/s`**、`Gemma 4 E2B` **`52.3 tok/s`**<br>• `24 GB+` M4 跑 `Inkling-2-Mini UD-Q4_K_M` 折算 `36–48 tok/s` | 整机 `12–22 W`（UMA 全常驻约 `0.1–0.5 J/tok`） |
| **3. Google Pixel 8**<br>（Tensor G3，Android `edge` 档） | `8 GB` LPDDR5X（可用 `3.8–4.1 GiB`，5T STREAM `31.3 GB/s`），`NeonI8mm` + `Mali-G715` Vulkan | ℹ️ Android 编译完全隔离 `tm-cuda`，二进制体积与零拷贝 `mmap` 零变化；`26B` 模型超出手机物理 RAM，主力部署 `0.36B–3B` 端侧模型 | • `SmolLM2-360M Q4_0x4`：**`103.95 tok/s`**<br>• `Qwen3.5-0.8B`：**`38.96 tok/s`**<br>• `Gemma 4 E2B`（PLE 单行 `mmap`）：**`14.56 tok/s`**（RSS `1.47 GiB`，脏页 `55.6 MiB`） | `300 tok` TTFT `1.6–4.5 s`；SoC `3.5–5.5 W`（`~0.12 J/tok`），无 LMK 风险 |
| **4. Rockchip RK3588**<br>（8nm Linux SBC `edge` 档） | `4×A76 + 4×A55`（`NeonDotprod`），`8/16/32 GB` LPDDR4X/5（`17–23 GB/s`）+ `Mali-G610` Vulkan + NVMe | ℹ️ 不启用 `cuda` feature；32 GB 板可直接全内存运行 `Inkling-2-Mini UD-Q4_K_M`，16 GB 板结合 `ADR-027` 循环核锁内存 + `NVMe O_DIRECT` 运行；可变波宽暂存思想可复用于后续 `tm-vulkan` 分层卸载 | • `32 GB` 板跑 `Inkling-2-Mini UD-Q4_K_M`：折算 **`6.5–8.5 tok/s`**（`Strata` 无 Linux `aarch64` 构建）<br>• `16 GB` 板跑 `UD-Q4_K_M`：折算 **`4.2–5.5 tok/s`**；`Qwen3.5-0.8B` `24–38 tok/s` | 整板功耗仅 **`6.5–9.5 W`**（`~1.2 J/tok`），适合离线边缘推理盒 |
| **5. Raspberry Pi 5**<br>（16nm Linux SBC `edge` 档） | `4×A76 @ 2.4 GHz`（`NeonDotprod`），`4/8/16 GB` LPDDR4X（`~11.5 GB/s`）+ V3DV Vulkan | ℹ️ `edge` 交叉编译隔离 `tm-cuda`；16 GB Pi 5 配 NVMe HAT 可运行 `UD-Q4_K_M` | • `SmolLM2-360M`：`35–45 tok/s`、`Qwen3.5-0.8B`：`15–20 tok/s`<br>• 16 GB 板 + NVMe HAT 跑 `UD-Q4_K_M`：折算 `2.5–3.4 tok/s` | 整板 `7–10 W` |
| **6. Pi 4B / Pi Zero 2W**<br>（`micro` 极限档） | Zero 2W：`4×A53`（ARMv8.0 NEON），**`512 MB` RAM**（可用 `~350 MB`） | ℹ️ `micro` 纯静态 ELF 体积与生成路径零堆分配严格不变（`< 1.3 MiB`） | • Zero 2W 跑 `SmolLM2-360M Q2_0`（词表裁剪后 `93.6 MiB`）：折算 **`8.3–9.8 tok/s`**（RSS `< 200 MiB`） | 满载功耗 **`1.8–2.2 W`（`~0.22 J/tok`）** |

---

## 6. 局限与后续演进方向

1. **已落地 `ADR-038` 自适应 `batch_cap = 512`**：将 T4 `bench512` 进一步推升至 **`158.83 tok/s`**（`3.22 s`）；与 `Strata 0.1.72`（`326.59 tok/s`，`1.57 s`）的剩余约 `2.05×` 差距主要来自 `sm_75` 上 `Strata` 将稠密主干展开为 `3.29 GB` BF16 直跑 FP16 Tensor Core（以多消耗 `~16.4 GiB` 主机内存与少放 `477` 个显存专家为代价），而 `tinymodel` 在线反量化原生 `Q8_0`/`NVFP4` 权重并维持极低 `2.51 GiB` 主机内存与更快加载（`3.1×`）。
2. **解码期热专家 VRAM 轮换（方向 2，对标 `Strata InkTier`）**：在 `bench512` 这类高重复长上下文解码中，若在解码期将剩余显存（如复用 `prefill_stage` 槽位）用于高频冷专家动态晋升（类似 `ADR-032` / `ADR-035` 在 `llama_runner` 中的 `CudaMoeVramCache`），有望在保持 `2.5 GiB` 超低主机内存的同时把 `bench512` 热态解码再推高 `10%–15%`。
3. **`sm_75` 预填充在线反量化与 `batch_cap` 细粒度复用**：进一步优化 `wmma_moe_grouped_f32` 在 Turing `sm_75` 上的 NVFP4 反量化指令吞吐，或对 `stage_buf` 采用双缓冲异步预取下一波次专家，可继续缩小长提示预填充与 `Strata` 的差距。
