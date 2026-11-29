# 18 — `Inkling-2-Mini` 在本地 NVIDIA RTX 2080 Ti (22GB) 上与 `Strata 0.2.23 (0.1.71)` 同机全量对比实测报告

> 日期：2026-11-29  
> 实测硬件：12th Gen Intel Core i7-12700（8P+4E，`15.39 GiB` DDR4 @ `32.73 GB/s`）+ **NVIDIA GeForce RTX 2080 Ti 22GB**（Turing `sm_75`，68 SMs，`22,528 MiB` GDDR6 @ `616.0 GB/s`，驱动 `580.95.05`，CUDA `13.0` / Vulkan `1.4.312`）+ PCIe 4.0 NVMe  
> 对照引擎：**`tinymodel`（`ADR-030` CUDA & Vulkan）** vs **`Strata 0.2.23`（官方签名 `strata-inkling 0.1.71` `linux-x86_64-cuda-cuda13`）** vs 本机 `llama.cpp` (`b10741`)  
> 评测模型：`Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.47 GiB`）+ `Inkling-2-Mini-Q8_0.gguf`（`25.90 GiB`）+ `dspark-Inkling-2-Mini-Q8_0.gguf`（`383.6 MiB`）  
> 原始基准 JSON：[2026-11-29-inkling2-mini-comparison.json](../../bench/results/nvidia-rtx2080ti/2026-11-29-inkling2-mini-comparison.json)、[2026-11-29-strata-0.1.71-comparison.json](../../bench/results/nvidia-rtx2080ti/2026-11-29-strata-0.1.71-comparison.json)

---

## 1. 核心结论速览：`tinymodel` vs `Strata 0.1.71` 胜负全景

在同一台 **`RTX 2080 Ti 22GB + 15.4 GiB DDR4`** 主机、完全相同的 prompt token 序列（`bench512`、`p_rust38` 117-tok Rust 代码续写、`p64` 93-tok 技术散文，均校验 `reused_tokens == 0`、`max_ctx = 2048`、`temperature = 0`、连续生成 `128` 步，3 轮取中位数）上，两款引擎呈现出极其清晰的架构取舍与胜负边界：

1. **在 `25.90 GiB` 满血 `Q8_0` 混合卸载场景下：`tinymodel` 全维度大幅击败 `Strata 0.1.71`**：
   - **根因**：在 Turing `sm_75`（`< sm_80`）上，`Strata 0.1.71` 将 `1.7 GiB` 的 `Q8_0` 稠密主干膨胀解压为 **`3.93 GB` BF16**，挤占了 `2.2 GiB` 宝贵显存，导致多达 **`1,077–1,105` 个专家（`9.11–9.35 GB`）溢出到未锁页主机内存并把主机挤入 `4.35–5.90 GiB` Linux Swap**！而 `tinymodel` 保持原生 `Q8_0` 稠密层，将 **18/24 层（`2,304` 个专家，含 100% `3×` 循环核）常驻显存**，仅留 **6 层外层（`768` 个专家）常驻锁页零拷贝 DDR4（`0 MiB` Swap）**。
   - **实测差距**：
     - **加载耗时**：`tinymodel` **`10.92 s` (VK) / `16.73 s` (CUDA)** vs `Strata` `56.42–69.18 s`（**快 `3.35×–6.34×`**）；
     - **预填充**：`tinymodel` `pp512` **`180.28` (VK) / `155.65` (CUDA)** vs `Strata` `117.02 tok/s`（短代码预填充 **`160.17 / 139.84` vs `53.60 tok/s`，快 `2.61×–3.04×`**）；
     - **纯解码**：`tinymodel --cuda` **`30.53 tok/s`** vs `Strata` `25.20 tok/s`（**快 `+21.2%`**）；
     - **开启 `DSpark` 投机**：**`tinymodel --cuda + DSpark` 代码冲上 `34.20 tok/s`（`+15.4%` 正加速）**，而 `Strata 0.1.71 + DSpark` 因树投机验证频繁触发 `4.35 GiB` Swap 冷专家缺页，**解码崩盘至代码 `11.57 tok/s`、散文 `9.88 tok/s`（`tinymodel` 快 `2.85×–2.96×`！）**。
2. **在 `15.47 GiB` `UD-Q4_K_M` 全显存场景下：纯解码打平略胜、资源省一半；`Strata` 赢在 BF16 预填充与树投机**：
   - **纯解码（`draft=off`）**：经 `ADR-030` `PRMT` 寄存器查表优化后，**`tinymodel --cuda` `bench512` 达 `60.81 tok/s`（最高 `61.32`），反超 `Strata 0.1.71` 的 `58.39 tok/s`（`+4.1%`）**；代码与散文纯解码（`57.89–59.14` / `58.39 tok/s`）与 `Strata`（`59.27` / `59.29 tok/s`）完全打平（差距 `<1.5%`）。
   - **内存、显存、加载与功耗**：`tinymodel` 加载快 **`2.66×`**（`11.37 s` vs `30.19 s`），**省 `2.50–3.16 GiB` 显存**（`17.07 GiB` vs `19.63–20.75 GiB`），**主机 RSS 仅 `625 MiB`（仅为 `Strata` `9,371 MiB` 的 `1/15`，零 Swap vs `Strata + DSpark` 触发 `2.45 GiB` Swap）**，且平均功耗低 **`30–46 W`**（`201–215 W` vs `247 W`）。
   - **`Strata 0.1.71` 的两项优势（可作为 `tinymodel` 后续演进参考）**：
     1. 因主干在加载期已解压为 `3.93 GB` FP16/BF16，`Strata` 长提示预填充 `pp512` 达 **`887.35 tok/s`**（`tinymodel` 在线反量化 `WMMA64` 为 `339.24 tok/s`，短提示首字延迟分别为 `0.30 s` vs `0.42 s`）；
     2. 全显存下 `Strata` 采用 **多分支 Beam-Tree `DSpark` 树验证**（`drafts = 87/214`），在额外消耗 `+1.1 GiB` 显存下将 `UD-Q4_K_M` 解码推至 **`68.53 tok/s`**（代码）/ **`61.40 tok/s`**（散文），比单步提升 `+15.6%`。

---

## 2. 同机全维度实测对比总表（RTX 2080 Ti `22 GB` + `15.4 GiB` DDR4）

### 2.1 `Inkling-2-Mini-UD-Q4_K_M`（`15.47 GiB`，24 层全部常驻 22GB 显存）

| 引擎与模式 | 加载耗时 | 峰值显存 (`VRAM`) | 主机峰值 `RSS` / `Swap` | 平均功耗 | `bench pp512` | `p_rust38` 预填充 | `bench tg128` 解码 | `p_rust38` 代码解码 | `p64` 散文解码 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel --cuda`（纯解码）** | **`11.37 s`** | **`17,067 MiB`** | **`625 MiB / 0 MiB`** | **`201–215 W`** | `339.24 tok/s` | `280.71 tok/s` (`417ms`) | **`60.81 tok/s`**<br>*(最高 61.32)* | **`57.89–59.14 tok/s`** | **`58.39 tok/s`** |
| **`Strata 0.1.71 CUDA`（`--draft off`）** | `30.19 s` | `19,627 MiB` | `9,371 MiB / 0 MiB` | `247.2 W` | **`887.35 tok/s`** | **`384.74 tok/s`** (`304ms`) | `58.39 tok/s` | `59.27 tok/s` | `59.29 tok/s` |
| `tinymodel --cuda + DSpark` *(线性 k=7)* | `11.48 s` | **`17,511 MiB`** | **`642 MiB / 0 MiB`** | `218–222 W` | `339.00 tok/s` | `280.48 tok/s` | `57.85 tok/s` | `51.02 tok/s` *(36/111)* | `53.27 tok/s` |
| **`Strata 0.1.71 CUDA + DSpark`** *(Beam-Tree)* | `31.07 s` | `20,751 MiB` | `9,371 MiB / 2,447 MiB` ⚠️ | `245.7 W` | `873.87 tok/s` | `382.48 tok/s` | **`68.53 tok/s`** *(80/191)* | **`68.53 tok/s`** *(87/214)* | **`61.40 tok/s`** *(70/184)* |
| `tinymodel --gpu cpu` *(8T `AVX2`)* | `4.70 s` | `0 MiB` | `11,866 MiB / 0 MiB` | CPU 65W | `4.51 tok/s` | — | — | `2.70 tok/s` | — |

---

### 2.2 `Inkling-2-Mini-Q8_0`（`25.90 GiB` 满血 8-bit，22GB 显存 + 15.4GB 主机内存混合）

| 引擎与模式 | 显存 / 主机专家分布 | 加载耗时 | 峰值显存 (`VRAM`) | 主机峰值 `RSS` / `Swap` | `bench pp512` | `p_rust38` 预填充 | `bench tg128` 解码 | `p_rust38` 代码解码 | `p64` 散文解码 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel --cuda`（纯解码）** | **`2,304` GPU + `768` 锁页 RAM** (`18+6` 层) | `16.73 s` | `21,311 MiB` | **`6,404 MiB / 0 MiB`** | `155.65 tok/s` | `139.84 tok/s` (`837ms`) | **`30.53 tok/s`** | `29.64 tok/s` | **`29.86 tok/s`** |
| **`tinymodel --cuda + DSpark`** | **`2,304` GPU + `768` 锁页 RAM** | `16.85 s` | `21,743 MiB` | **`6,409 MiB / 0 MiB`** | `156.19 tok/s` | `138.66 tok/s` | `29.24 tok/s` | **`34.20 tok/s` (`+15.4%`)**<br>*(最高 34.35, 86/165)* | **`28.20 tok/s`**<br>*(自动熔断保护)* |
| **`tinymodel --vulkan`（纯解码）** | **`2,304` GPU + `768` ExtRAM** | **`10.92 s`** | **`21,018 MiB`** | **`6,615 MiB / 0 MiB`** | **`178.04 tok/s`** | `152.10 tok/s` (`769ms`) | `24.38 tok/s` | `24.21 tok/s` | `24.28 tok/s` |
| **`tinymodel --vulkan + DSpark`** | **`2,304` GPU + `768` ExtRAM** | `11.20 s` | `21,453 MiB` | **`6,657 MiB / 0 MiB`** | **`180.28 tok/s`** | **`160.17 tok/s`** (`730ms`) | `23.45 tok/s` | `23.78–25.51 tok/s` | `22.63 tok/s` |
| **`Strata 0.1.71 CUDA`（`--draft off`）** | `1,995` GPU + `1,077` 可分页 RAM | `69.18 s` | `21,389 MiB` | `10,295 MiB / 5,897 MiB` ⚠️ | `117.02 tok/s` | `53.60 tok/s` (`2,183ms`) | `25.20 tok/s` | `25.23 tok/s` | `25.17 tok/s` |
| **`Strata 0.1.71 CUDA + DSpark`** | `1,967` GPU + `1,105` 可分页 RAM | `56.42 s` | `21,659 MiB` | `10,650 MiB / 4,351 MiB` ⚠️ | `116.15 tok/s` | `52.67 tok/s` (`2,221ms`) | `24.81 tok/s` | **`11.57 tok/s`** ⚠️<br>*(Swap 抖动 -54%)* | **`9.88 tok/s`** ⚠️<br>*(抖动 -61%，哈希漂移)* |
| `tinymodel --gpu cpu` *(8T `AVX2`)* | `1,280` RAM + `1,792` NVMe (`O_DIRECT`) | `4.80 s` | `0 MiB` | `12,004 MiB / 0 MiB` | `4.12 tok/s` | — | — | `1.71 tok/s` | — |
| `llama.cpp` (`b10741` CUDA / VK) | — | — | — | — | ❌ 失败 | — | ❌ 不支持 `inkling2_loop` | — | — |

---

## 3. 架构级根因剖析：为什么两者在不同配置下分野如此鲜明？

### 3.1 稠密主干存储策略：原生 `Q8_0`（`tinymodel`）vs `sm_75` 解压 `BF16`（`Strata`）
- `Strata` 在 `sm_80+`（Ampere / Ada / Blackwell）上保留 `Q8_0` 稠密主干走 INT8 Tensor Core，但在 `sm_75`（Turing RTX 2080 Ti）上由于没有 `mma.s8.s8` `m16n8k32` 指令，将 24 层全部稠密投影与词表头解压为 **`3.93 GB` BF16**。
- **代价与收益**：
  - 在 `15.5 GiB` 的 `UD-Q4_K_M` 上，22GB 显存勉强装得下这额外膨胀的 `+2.2 GiB`，换来了 `pp512 = 887 tok/s` 的 FP16 Tensor Core 预填充，但吃掉了 `19.6–20.8 GiB` 显存与 `9.4 GiB` 主机转码缓冲；
  - 一旦换成 `25.9 GiB` 的 `Q8_0`，这 `+2.2 GiB` 显存膨胀直接迫使 `Strata` 多把 **`309–337` 个专家（约 2.5–2.7 层）踢出显存**，叠加 `9.35 GB` 主机专家池超过 `15.4 GiB` 主机可用内存的 45% 锁页线，退化为 **可分页内存 + `4.4–5.9 GiB` Linux Swap**，导致预填充慢 `2.6×–3.0×`、投机解码直接暴跌至 `9.9–11.6 tok/s`！
- **`tinymodel` 的选择**：在 `sm_75` 上对稠密主干与专家统一保持原生量化存储，解码走 `__dp4a`（及本次 `ADR-030` `PRMT` 寄存器查表），预填充走无 bank 冲突共享内存即时反量化 `WMMA64` + `madvise(MADV_DONTNEED)` 释放文件页缓存，实现 **`UD-Q4_K_M` 仅占 `625 MiB` RSS、`Q8_0` 全程 `0 MiB` Swap 且纯解码/混合投机双双领先**。

### 3.2 `DSpark` 投机策略：线性窗口 + 自适应熔断（`tinymodel`）vs 静态多分支 Beam-Tree（`Strata`）
- `Strata 0.1.71` 默认对贪心请求启用多分支树状草稿验证（`spec_tree = true`）：在全显存 `UD-Q4_K_M` 上提高了单步平均命中长度（`58.4 → 68.5 tok/s`，`+17%`）；但在 `Q8_0` 混合模式下，树状大窗口一次激活大量冷专家，没有根据实际冷专家延迟自动熔断，反而将吞吐从 `25.2 tok/s` 拖垮至 `9.88–11.57 tok/s`（且 `p64` 贪心哈希从 `7fbe2c46caad5969` 变为 `5a1f1b3f4a717f29`）。
- `tinymodel` 采用线性分块验证 + 基于实测单步耗时的自适应 `SpecController`：在 `Q8_0` 代码上兑现 **`+15.4%` 净加速（`34.20 tok/s`）**，在低命中散文上 3 次探针后无感切回单步 `CudaGraphExec`（`28.20 tok/s`），且 **全部 6 种 GPU 配置的 128-token 贪心哈希 `fd8c31b1e7a0d780` 100% 严格一致**。

---

## 4. 六大固定参考设备全栈部署、延迟与能效对比分析（`AGENTS.md` §8）

| 参考设备 | 硬件规格与带宽 | `tinymodel` vs `Strata` 部署边界与受惠项 | 实测 / 折算吞吐与内存水位 | 首字延迟（TTFT）与能效特征 |
|---|---|---|---|---|
| **1. Host NVIDIA 独显工作站**<br>（**RTX 2080 Ti 22GB** / T1000 8GB / Blackwell 98GB） | **本机：`22 GB` GDDR6 (`616 GB/s`) + `15.4 GiB` DDR4** | ✅ **`Q8_0` 全线胜出 `Strata 0.1.71`（快 `21%–196%` 且零 Swap）**；`UD-Q4_K_M` 纯解码反超 `Strata`（`60.81` vs `58.39 tok/s`）且省 `2.5G` 显存 + `8.7G` 内存 | • **`UD-Q4_K_M --cuda`**：`pp512 = 339.24`、**`tg128 = 60.81 tok/s`**（RSS 仅 `625 MiB`）<br>• **`Q8_0 --cuda + DSpark`**：代码 **`34.20 tok/s`**（`Strata` `11.57`）、通用 **`30.53 tok/s`**<br>• **Blackwell `98GB`**：`Q8_0 + DSpark` **`114.56 tok/s`**（超 `Strata` `94.5` 达 `+21.2%`） | `UD-Q4_K_M` 单 token 能耗 **`~3.4 J/tok`**（比 `Strata` `~4.2 J/tok` 省电 `19%`）；剩余显存与主机内存可同时跑 RAG / IDE / 本机 QLoRA 微调 |
| **2. Apple M4 开发机**<br>（`16 GB` / `24–32 GB+` macOS UMA） | 10 核 CPU (`NeonI8mm`) + 10 核 Metal GPU，统一内存带宽 `102 GB/s` | ✅ `tinymodel --metal` 原生支持零转码直载 GGUF（无需 `Strata` `.strata` 离线打包）；16GB 版靠 `F_NOCACHE` 循环感知流式防 XNU 内存压缩 | • `24 GB+` M4 跑 `UD-Q4_K_M`：折算 **`36–48 tok/s`**；`32 GB+` 跑 `Q8_0 + DSpark`：**`30–38 tok/s`**<br>• `16 GB` M4 跑 `UD-Q4_K_M`：**`10–14 tok/s`**（稠密 `Qwen3.5-0.8B` 实测 **`129.0 tok/s`**） | 整机功耗 **`15–22 W`**（UMA 全常驻约 **`0.5 J/tok`**） |
| **3. Google Pixel 8**<br>（Tensor G3，Android `edge` 档） | `8 GB` LPDDR5X（可用 `3.8–4.1 GiB`，`31.3 GB/s`），`NeonI8mm` + `Mali-G715` Vulkan | ✅ `Strata` 不支持 Android 端侧部署；`tinymodel` 单一静态二进制原生覆盖 Android CPU + `Mali-G715` Vulkan（26B 模型超出手机物理 RAM，部署端侧模型） | • `SmolLM2-360M Q4_0x4`：**`103.95 tok/s`**<br>• `Qwen3.5-0.8B`（GDN）：**`38.96 tok/s`**<br>• `Gemma 4 E2B`（PLE 单行 `mmap`）：**`14.56 tok/s`**（RSS `1.47 GiB`） | SoC 功耗 `3.5–5.5 W`（`~0.12 J/tok`），零 Swap 杜绝 Android LMK |
| **4. Rockchip RK3588**<br>（8nm Linux SBC `edge` 档） | `4×A76 + 4×A55`（`NeonDotprod`），`16 / 32 GB` LPDDR4X/5（`17–23 GB/s`）+ PCIe 3.0 ×4 NVMe | ✅ `Strata` 无 ARM SBC `Mali-G610` / 异构大小核绑定支持；`tinymodel` 自动绑 `4×A76` 大核并支持 16GB/32GB 板运行 `Inkling-2` | • 16GB 板跑 `UD-Q4_K_M`：折算 **`4.2–5.5 tok/s`**<br>• **32GB 板零读盘跑 `UD-Q4_K_M`**：**`6.5–8.5 tok/s`**；跑 `Q8_0 + DSpark`：**`5.5–7.5 tok/s`** | 整板功耗仅 **`6.5–9.5 W`（`~1.2 J/tok`）** |
| **5. Raspberry Pi 5**<br>（16nm Linux SBC `edge` 档） | `4×A76 @ 2.4GHz`（`NeonDotprod`），`8 / 16 GB` LPDDR4X（`~11.5 GB/s`）+ Gen3×1 NVMe HAT | ✅ 16GB Pi 5 借助循环核锁内存 + `NvmeLayerRamCache` 将 Gen3×1 NVMe 读取压至 `~70 MiB/tok` | • 16GB Pi 5 跑 `UD-Q4_K_M`：折算 **`2.5–3.4 tok/s`**<br>• 端侧 MoE `OLMoE-1B-7B Q4/Q2_0`：**`9.5–14.5 tok/s`** | 整板功耗 `7–10 W`（需配 NVMe HAT） |
| **6. Pi 4B / Pi Zero 2W**<br>（`micro` 档，`512 MB – 8 GB`） | Zero 2W：`4×A53`（ARMv8.0 NEON），**`512 MB` RAM**（可用 `~350 MB`） | ✅ `micro` 纯静态二进制仅 `1.25 MiB`（本次主机 GPU 优化零体积侵入） | • Zero 2W 跑 `SmolLM2-360M Q2_0`（裁剪词表 `93.6 MiB`）：折算 **`8.3–9.8 tok/s`**（RSS `< 200 MiB`） | 满载功耗 **`1.8–2.2 W`（`~0.22 J/tok`）** |
