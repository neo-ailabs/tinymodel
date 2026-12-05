# Qwen4-35B-A3B Q8_0（59.99 GB）在 Colab Tesla T4（15 GB VRAM + 12.67 GiB DRAM，零 Swap）上的真三级异构存储推理研究与 `ADR-048` 实测报告

> **日期**：2026-12-04  
> **关联架构决策**：[ADR-048](../DECISIONS.md)（真三级 `VRAM + DRAM DEVICEMAP + DISK O_DIRECT` 零 Swap 稀疏 MoE 调度与 SLRU 动态晋升）  
> **原始归档 JSON**：[2026-12-04-qwen4-35b-a3b-q8-12gb-3tier.json](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-12gb-3tier.json)（共 11 组受控实验、全程 `250 ms` 看门狗遥测、100% `Swap = 0 B` 校验）  
> **前置对照报告**：[报告 #25（50 GiB 主机 T4 十大框架对比）](25-qwen4-35b-a3b-q8-t4-9engines-comparison.md)、[报告 #26（T4 `P0→P3` 优化闭环）](26-qwen4-35b-a3b-t4-optimization-roadmap.md)

---

## 1. 核心结论一览

在仅配备 **`15.00 GiB` Tesla T4 VRAM + `12.67 GiB` 主机 DRAM + `235.5 GiB` 云盘、且严禁触碰任何 Swap（`SwapTotal = 0 B`）** 的标准免费 Colab 实例上，直接运行 **`59.993 GB`（`55.873 GiB`）的 `unsloth/Qwen4-35B-A3B-GGUF Q8_0`** 是一个典型的**双端容量溢出（Double-Cliff Overflow）**难题：模型总容量是 **VRAM + DRAM 总和（`27.67 GiB`）的 `2.02×`**，仅 40 层稀疏 MoE 专家权重就达 `31.875 GiB`——传统两级 `VRAM + DRAM DEVICEMAP` 需要 `20.42 GiB` 锁页主机内存（直接 OOM / `CUDA_ERROR_OUT_OF_MEMORY`），而常规 CPU `mmap` 则因页缓存剧烈抖动跌至 **`0.43 tok/s`**。

通过落地 **`ADR-048` 真三级存储架构**，我们在实机上完成全套 `0-ULP` 对齐验证与 11 组受控实验，取得以下突破：

1. **全程严格零 Swap、零 OOM、精确可控内存包络**：11 组实验累计运行超 2 小时，所有轮次 **`SwapTotal = 0 B`、`SwapUsed = 0 B`**；`auto` 模式下自动将 256 专家切分为 **`86/256` Tier-1 VRAM（`10.81 GiB`）+ `72/256` Tier-2 DRAM `DEVICEMAP`（`9.03 GiB`）+ `96/256` Tier-3 DISK `O_DIRECT`（`12.03 GiB`）**，全进程峰值 `Private_Dirty` 恒定 **`9.16–9.27 GiB`**，最低 `MemAvailable` 稳守 **`1.84 GiB`**（两倍于 `900 MiB` 守护线），极限 `TM_CUDA_MOE_RAM_MIB=0` 模式更是仅凭 **`0.13–0.21 GiB` 私有脏内存**即可无 Swap 跑通 60 GB `Q8_0`。
2. **吞吐突破与相对 50 GiB 主机的极高保持率**：
   - **最优热收敛 Decode**：`p_code` 达 **`18.41 tok/s`（`F16-KV`，`54.3 ms/tok`，`0.495 tok/J`）** / **`16.35 tok/s`（`Q8_0-KV`）**，`p_math` 达 **`17.05 tok/s`（`Q8_0-KV`，`58.6 ms/tok`，`0.490 tok/J`）**，`p_json` `8.13 tok/s`，长提示 `bench512` `7.73 tok/s`（`pp 25.43 tok/s`）。
   - 相比同机 2 核 CPU `mmap`（`pp 0.41 / tg 0.43 tok/s`），Decode 提速 **`38.0×–42.8×`**，Prefill 提速 **`39.7×–62.0×`**。
   - 仅用不足四分之一的主机内存（`12.67 GiB` vs `50 GiB`，省下 `13.7–15.1 GiB` RSS），仍保住了 `50 GiB` 无盘 I/O 两级引擎（`32–34 tok/s`）**`50%–56%`** 的解码速度，且冷加载耗时反而从 `147.20 s` 缩短至 **`116.40 s`（快 `30.8 s`）**。
3. **揭示“动态 SLRU 晋升 > 静态 DRAM 容量”的核心规律**：在完全相同的 `86 VRAM + 72 DRAM + 96 DISK` 配额下，关闭 Tier-3→Tier-2 SLRU 晋升（`TM_CUDA_MOE_TIER3_PROMOTE=0`）时，每轮需重读 `37.4–57.0 GiB` 磁盘，速度停滞在 **`0.72–1.37 tok/s`**（几乎等同于 `0 GiB` DRAM）；开启 SLRU + 频率门控预填充预热后，磁盘缺失骤降 **`29.4×–70.8×`**（综合 VRAM+DRAM 命中率最高达 **`99.62%`**），磁盘读量骤降 **`13.1×–43.4×`**，解码提速 **`10.5×–17.2×`**！
4. **Pareto 工作集相变拐点**：`TM_CUDA_MOE_RAM_MIB` 扫描（`0 / 2 / 4 / 6 / auto 9.03 GiB`）清晰呈现非均匀相变——仅给 **`2 GiB` SLRU DRAM** 即可实现 **`5.1×–6.3×`** 一阶跃升（`0.87 → 5.44 tok/s`）；`p_code` 在 **`6 GiB`** 越过工作集拐点跃至 **`15.33 tok/s`**，`p_math` 在 **`9.03 GiB (auto)`** 越过拐点跃至 **`17.05 tok/s`**。
5. **全栈 `0-ULP` 数值确定性**：Tesla T4 实机通过 `parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect`（All-VRAM / 2-Tier / 3-Tier SLRU / VRAM+Disk 四模式逐位 `0-ULP`）及 `2/2` `parity_cuda_l3_qwen4exp` 回归；真实 `59.99 GB` 模型在 `RAM=2/4/6/9.03 GiB` 与 `PROMOTE=0` 共 **5 组配置 × 3 轮 = 45 次独立运行**中，128-token 贪心 FNV-1a64 哈希 **100% 逐位一致**，并实机生成流畅、准确的 Python 无锁环形队列推导文本。

---

## 2. 硬件约束与 `59.993 GB` 字节级三级存储拆解

### 2.1 Colab Tesla T4 标准实例实测硬件画像

| 存储/计算层级 | 实测硬件规格 | 可用容量 | 实测带宽 / IOPS | 本架构分工 |
|---|---|---:|---:|---|
| **GPU 计算与 Tier-1 VRAM** | NVIDIA Tesla T4（`sm_75`, 40 SM, `70 W` TDP, CUDA 13.0） | `15,360 MiB` (`15.00 GiB`) | `320 GB/s` GDDR6 / PCIe Gen3 ×16 (`~10.9 GB/s`) | 全部稠密主干 + KV/GDN 状态 + 共享专家 + **`86/256` 最热专家/层（`10.81 GiB`）** + `64` 槽暂存池 |
| **CPU 与 Tier-2 DRAM** | 2 vCPU Intel Xeon @ `2.00 GHz`（1C/2T, AVX-512 无 VNNI） | `12.671 GiB`（开机 `MemAvailable 11.45 GiB`） | 经 PCIe Gen3 ×16 `DEVICEMAP` 零拷贝供给 GPU | 单块 4096B 对齐 `CudaHostMappedArena` 承载 **`72/256` 温专家/层（`9.03 GiB`）** + `~0.13 GiB` 运行时缓冲；严守 **`≥1.84 GiB` 空闲余量** |
| **Swap** | **严格禁用** | **`0 B`** | — | **全程零创建、零触碰（`SwapTotal = 0 B`）** |
| **Tier-3 DISK** | `/content` `overlay` over GCE PersistentDisk（`ROTA=0`, 4 KiB 块） | `235.5 GiB` 空闲 | 突发 `O_DIRECT` `3.57 GiB/s`（云盘持续稳态 `~220–250 MiB/s`） | **`96/256` 冷专家/层（`12.03 GiB`）** + Shard 2 `20.27 GiB` PLE Engram + `515.3 MiB` `token_embd`，全程 `O_DIRECT` 零 OS 页缓存 |

### 2.2 `Qwen4-35B-A3B Q8_0` 精确存储预算（`59,992,567,808 B` / `55.873 GiB`）

- **模型结构**：40 层混合主干（30 层 Sigmoid-GDN + 10 层 QSA + 4-stream Hyper-Connection + PLE Engram）+ 1 层内置 `blk.40.nextn` MTP（Pure 模式按需跳过，零显存占用）；每层 `256` 个路由专家（`k_used = 8`, `d = 2048`, `n_ff_exp = 512`）。
- **单专家 4 KiB 天然对齐**：每子投影 `gate/up/down` 精确为 `1,114,112 B = 272 × 4096 B`（总计 `3.1875 MiB/专家`，40 层全量 `31.875 GiB`）——这意味着 `O_DIRECT` 可直接零拷贝读入 4096B 对齐的 `CudaHostMappedArena` 槽位，**零中间反弹缓冲（Zero-Bounce DMA）**！
- **`DiskTokenEmbd` 与 `ple_direct` 协同省内存**：
  - 将 `token_embd.weight`（`248,320 × 2048 Q8_0` = `515.3 MiB`）移至 Tier-3 `O_DIRECT` + `4,096` 槽轻量量化行缓存（仅占 `8.5 MiB`），在 Tier-2 DRAM 中净腾出 **`+4` 个专家/层（+160 专家）**；
  - Shard 2 `per_layer_token_embd.weight`（`20.27 GiB` `Q8_0`）全程通过 `DirectTensorReader` (`O_DIRECT`) 按需单行直读 + `32,768` 槽行缓存，**零 `mmap` 页缓存污染**。

---

## 3. `ADR-048` 真三级异构引擎架构设计

1. **三态统一 `slot_of_exp[e]` 编码（零表扩容、兼容原内核）**：
   - `0 <= c_slot < cache_slots`：驻留 **Tier-1 VRAM**；
   - `-host_slots <= c_slot <= -1`（`0 <= -1 - c_slot < host_slots`）：驻留 **Tier-2 DRAM `DEVICEMAP`**；
   - `c_slot = -1 - host_slots - e < -host_slots`：驻留 **Tier-3 DISK `O_DIRECT`**。
   - 同步收紧 `cuda_ops.cu` 中 `moe_cache_tick_decide`（仅允许 GPU 在 `Tier-1 <-> Tier-2` 之间交换，永不触碰 `c_slot < -host_slots`）与 `moe_stage_decode_misses`（通过 `part_mask` 高位传入 `host_lim`，跳过 `host_slots == 0` 与已由主机预装填至 `stage_buf` 的 Tier-3 槽位），`sm_75`/`sm_80` 双 PTX 均保持 **`0 bytes stack frame / 0 spills`**。
2. **单遍升序 `O_DIRECT` 冷加载**：`load_compact_moe_proj_single_pass` 在加载阶段仅按升序流式读取 `Tier-1 + Tier-2` 专家（共 `158/256 = 61.7%`），跳过 `96/256` 冷专家且不污染任何 OS 页缓存，将冷加载从 `147.20 s` 压缩至 **`116.40 s`**（`RAM=0` 时仅 **`66.10 s`**）。
3. **零堆分配 `QD=6` 并行 `O_DIRECT` + SLRU 试用环动态晋升**：
   - **Decode 路径**：`handle_tier3_decode_misses` 异步拷回仅 `32 B` 的 `top_ids`（隐藏于 `aux_stream` 共享专家执行之后），以主机侧 `in_tier3[e]` 精确判定（**零盘缺失步零 GPU 同步、零堆分配**）。命中 Tier-3 缺失时，采用 **SLRU 试用环（Probation Ring）** 筛选 `Tier-2` 非活跃冷槽位（绝不驱逐当前步活跃专家及核心位），直接并发下发 `QD ≤ 6` 零反弹 `O_DIRECT` 读入 4096B 对齐 `DEVICEMAP` 槽位（仅需丢弃旧只读 GGUF 槽，**零回写 I/O**），随后更新路由表并无缝交由 GPU `moe_indexed_gemv_q8_1_staged` 执行。当 `host_slots == 0` 或 `PROMOTE=0` 时，则经复用锁页 `pinned_wave` 直传 `pst.stage_buf` 完成 `0-ULP` 计算。
   - **Prefill 路径**：`prepare_tier3_prefill` 将全批次缺失拆分为 Tier-2 与 Tier-3 两级列表，先对多命中提示专家执行**频率门控预热晋升（Frequency-Gated Prompt Warm-up）**，剩余冷专家按升序分 `≤ 32` 专家波次经 `O_DIRECT` 合并读取（单次系统调用最高 `4 MiB`）重叠 GPU Tier-1/Tier-2 分组 `MMQ` 计算。
4. **物理安全水位规划器 (`plan_moe_host_dram_slots`)**：自动读取 `/proc/meminfo` 与 cgroup v2 限额，扣除 `clamp(total/6, 1.5 GiB, 2.5 GiB)` 安全余量与运行时预留后切分单块 `CudaHostMappedArena`；显式 `TM_CUDA_MOE_RAM_MIB` 亦受硬安全上限封顶，确保绝不触碰 Swap 或威胁宿主机守护进程。

---

## 4. `0-ULP` 对齐验证与端到端生成质量

### 4.1 Live Tesla T4 `parity_cuda` 门禁（`TMPDIR=/content/work`，实盘 `O_DIRECT`）

| 测试项 | 覆盖路径 | 校验结果 |
|---|---|---|
| `parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect` | 2 分片合成 `qwen4exp`（`Q8_0` 32 专家 + `IQ4_NL` Shard 2 PLE + 独立 `token_embd`），对比 **All-VRAM / 2-Tier / 3-Tier SLRU / VRAM+Disk (`RAM=0`)** 4 模式：`pp24` + 12 步贪心 Decode + `mid6`（跨越 `3×rows_slots > 64` 边界） | **PASS (`0-ULP` 逐位一致)**；SLRU 实测即刻将缺失由 `40→31`、读盘由 `5.01→3.81 MB` |
| `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` | 混合量化（`F32`/`GSQ`/`UD-Q4_K_XL`）多片 `qwen4exp` CPU vs CUDA | **PASS**（零回归） |
| `parity_cuda_l3_qwen4exp_adr043_upstream_fused_and_nextn_mtp` | 上游 `#33626` 融合布局 + 内置 `nextn` MTP | **PASS**（零回归） |

### 4.2 真实 `59.99 GB Q8_0` 贪心文本生成校验（`expB_pcode_text`，`--temp 0 -n 96`）

在 `auto` 三级存储（`VRAM 86 + DRAM 72 + DISK 96`，`Swap = 0 B`）下实机生成 Python 无锁环形队列提示词回复：

```text
<think>The user wants a thread-safe, lock-free ring buffer in Python with type annotations, fixed capacity, push/pop operations, full/empty checks, and a usage example.

Key considerations: Python has the GIL, so "lock-free" here means avoiding explicit locks — relying on atomic operations of individual bytecode-level operations. But true lock-free single-producer single-consumer (SPSC) is achievable with careful use of `collections.deque` or a preallocated list
```

逻辑严密、语法与专业术语 100% 正常，无任何精度退化。

---

## 5. 完整实测性能与消融矩阵（Colab Tesla T4 `15 GB + 12.67 GiB`，`0 Swap`）

### 5.1 实验 A：默认 `auto` 三级存储全 4 负载 × 3 轮（`Q8_0-KV` vs `F16-KV`，`ctx=4096`，`n_predict=128`）

| 配置（`86 VRAM + 72 DRAM + 96 DISK`） | 负载（Token 数） | Prefill `pp` (`r1 → r2 → r3`, tok/s) | Decode `tg128` (`r1 → r2 → r3`, tok/s) | `r3` 单步延迟 | `r1 → r2 → r3` 磁盘读量 (MiB) | `r3` 综合命中率 (`VRAM+DRAM`) | 3 轮贪心 FNV-1a64 哈希 |
|---|---|---:|---:|---:|---:|---:|---|
| **`--kv-type q8_0`**<br>冷加载 `116.40 s`<br>VRAM `14,847 MiB` / RSS `9.47 GiB`<br>均功耗 `34.8 W` / 最低空闲 `1.84 GiB` | `bench512` (538t) | `11.16 → 20.69 →` **`25.43`** | `4.10 → 7.23 →` **`7.58`** | `131.95 ms` | `10,123.5 → 5,068.1 → 4,465.7` | `98.75%` | `2a8a0119b81742fc` (3/3 ✅) |
| | `p_code` (46t) | `4.70 → 10.11 →` **`16.59`** | `4.68 → 13.17 →` **`16.35`** | `61.17 ms` | `4,271.2 → 1,351.5 → 882.9` | **`99.62%`** | `4c768e0628a6558d` (3/3 ✅) |
| | `p_math` (96t) | `6.47 → 10.63 →` **`14.37`** | `4.40 → 12.72 →` **`17.05`** | **`58.65 ms`** | `5,555.8 → 2,084.6 → 1,357.9` | **`99.59%`** | `6379fb3a259b05ba` (3/3 ✅) |
| | `p_json` (110t) | `5.98 → 8.40 →` **`10.72`** | `2.93 → 6.29 →` **`8.13`** | `123.06 ms` | `7,831.7 → 3,834.6 → 3,012.2` | `98.82%` | `27a7b3655b09531d` (3/3 ✅) |
| **`--kv-type f16`**<br>冷加载 `116.53 s`<br>VRAM `14,847 MiB` / RSS `9.53 GiB`<br>均功耗 `37.2 W` / 最低空闲 `1.84 GiB` | `bench512` (538t) | `11.21 → 20.14 → 22.69` | `4.26 → 7.40 →` **`7.73`** | `129.38 ms` | `10,158.6 → 5,179.7 → 4,564.5` | `98.89%` | `2e20255621322840` (3/3 ✅) |
| | `p_code` (46t) | `4.75 → 9.22 → 16.28` | `4.55 → 13.09 →` **`18.41`** | **`54.33 ms`** | `4,350.9 → 1,316.4 → 822.4` | **`99.66%`** | `0bbaa1c3a144350b` (3/3 ✅) |
| | `p_math` (96t) | `6.46 → 10.27 → 15.20` | `4.11 → 11.33 → 15.54` | `64.34 ms` | `5,613.2 → 2,244.0 → 1,568.2` | `99.47%` | `28bac3e88f2dd6c4` (3/3 ✅) |
| | `p_json` (110t) | `5.76 → 9.03 → 12.36` | `3.20 → 6.57 → 7.92` | `126.22 ms` | `7,535.2 → 3,646.5 → 2,871.9` | `98.84%` | `e34c2b483f47a9f2` (3/3 ✅) |

> **关键观察**：虽然 VRAM+DRAM 物理仅装下 `61.7%`（`158/256`）专家，但得益于 MoE 领域高度偏斜的专家分布与 SLRU 动态吸附，`p_code` 与 `p_math` 在 `r3` 的综合命中率飙升至 **`99.59%–99.66%`**（每 token 平均仅 `1.08–1.30` 个专家落盘，覆盖 40 层 × 8 专家 = `320` 次调用！），在 `34.8–37.2 W` 功耗下实现 **`0.49–0.50 tok/J`** 的高能效解码！

### 5.2 实验 C1：SLRU 动态晋升消融（`TM_CUDA_MOE_TIER3_PROMOTE=0` vs `1`）

在**完全相同的三级容量配额**（`86 VRAM + 72 DRAM + 96 DISK`，`Private_Dirty = 9.16–9.25 GiB`，`Swap = 0 B`）下对比静态三级与 SLRU 动态三级：

| 负载 | 静态三级 (`PROMOTE=0`) `tg128` | **动态 SLRU (`PROMOTE=1`) `tg128` (`r1 → r3`)** | **Decode 提速倍率** | 每轮解码盘缺失 (`PROMOTE=0 → r3`) | 每轮读盘量 (`PROMOTE=0 → r3`) | 128-token 贪心哈希一致性 |
|---|---:|---:|---:|---:|---:|---|
| `bench512` | `0.72 tok/s` | `4.10 →` **`7.58 tok/s`** | **`5.69×` (r1) / `10.53×` (r3)** | `15,005 → 511` (**`-96.6%` / `29.4×`**) | `58.38 → 4.47 GiB` (**`13.1×`**) | `2a8a0119b81742fc` (**0-ULP ✅**) |
| `p_code` | `0.95 tok/s` | `4.68 →` **`16.35 tok/s`** | **`4.93×` (r1) / `17.21×` (r3)** | `10,970 → 155` (**`-98.6%` / `70.8×`**) | `38.28 → 0.88 GiB` (**`43.4×`**) | `4c768e0628a6558d` (**0-ULP ✅**) |
| `p_math` | `1.37 tok/s` | `4.40 →` **`17.05 tok/s`** | **`3.21×` (r1) / `12.45×` (r3)** | `7,128 → 166` (**`-97.7%` / `42.9×`**) | `27.30 → 1.36 GiB` (**`20.1×`**) | `6379fb3a259b05ba` (**0-ULP ✅**) |

> **系统级洞见**：仅在静态放置基础上加挂 `9 GiB` DRAM 却不做动态晋升，每轮仍会反复读盘 `27–58 GiB`、速度几乎锁死在 `~1 tok/s`；**SLRU 试用环晋升 + 频率门控预填充预热**是撬动 `10.5×–17.2×` 真实性能跃迁的决定性机制。

### 5.3 实验 C2：`TM_CUDA_MOE_RAM_MIB` 三级存储 Pareto 相变曲线（`0 / 2 / 4 / 6 / auto GiB`）

所有档位均使用 `--kv-type q8_0 -c 4096`，`VRAM = 86/256 (10.81 GiB)` 固定不变，全程 `Swap = 0 B`：

| `TM_CUDA_MOE_RAM_MIB` | 专家分布 (`VRAM + DRAM + DISK`) | 在内存占比 | 冷加载 (s) | 峰值 `Private_Dirty` | 最低 `MemAvailable` | `bench512` `tg` (`r1 → r3`) | `p_code` `tg` (`r1 → r3`) | `p_math` `tg` (`r1 → r3`) | 贪心哈希一致性 (`n=128`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`0` (`VRAM+DISK`)** | `86 + 0 + 169` | `33.6%` | **`66.10 s`** | **`0.13 GiB`** *(看门狗峰 `0.21`)* | **`11.15 GiB`** | `0.70 → 0.74` *(n=32)* | `0.80 → 0.87` *(n=32)* | `0.87 → 0.86` *(n=32)* | `r1 == r2` 100% ✅ |
| **`2048` (`2 GiB`)** | `86 + 16 + 153` | `39.8%` | `74.28 s` | `2.13 GiB` | `9.13 GiB` | `2.12 →` **`3.78`** *(5.1×)* | `2.90 →` **`5.44`** *(6.3×)* | `2.45 →` **`5.19`** *(6.0×)* | **3/3 全一致 ✅** |
| **`4096` (`4 GiB`)** | `86 + 32 + 137` | `46.1%` | `83.37 s` | `4.13 GiB` | `7.11 GiB` | `2.64 → 4.16` | `3.35 → 7.20` | `2.84 → 5.33` | **3/3 全一致 ✅** |
| **`6144` (`6 GiB`)** | `86 + 48 + 121` | `52.3%` | `102.98 s` | `6.13 GiB` | `4.95 GiB` | `3.31 → 5.06` | `4.03 →` **`15.33`** *(拐点!)* | `3.46 → 7.11` | **3/3 全一致 ✅** |
| **`auto` (`9.03 GiB`)** | `86 + 72 + 96` | **`61.7%`** | `116.40 s` | `9.16 GiB` | `1.84 GiB` | `4.10 →` **`7.58`** | `4.68 →` **`16.35`** *(F16 `18.41`)* | `4.40 →` **`17.05`** *(拐点!)* | **3/3 全一致 ✅** |

**相变规律解读**：
1. **固定开销极低且绝对线性**：从 `0 GiB` 到 `auto (9.03 GiB)`，`Private_Dirty` 精确遵循 `0.13 GiB + RAM_BUDGET`，**零隐藏内存泄漏、零页缓存膨胀**；
2. **第一甜点（`2 GiB`，8 GB 主机友好）**：仅划出 `2 GiB` Tier-2 SLRU 缓存，解码即暴涨 **`5.1×–6.3×`**（`3.78–5.44 tok/s`），同时保持 **`9.13 GiB` 可用内存**；
3. **领域工作集临界拐点（`6 GiB → 9 GiB`）**：代码生成（`p_code`）活跃工作集更集中，在 `52.3%`（`6 GiB`）率先完成工作集全覆盖，吞吐陡增 **`2.13×`** 至 `15.33 tok/s`；数学推导（`p_math`）则在 `61.7%`（`9.03 GiB`）越过拐点陡增 **`2.40×`** 至 `17.05 tok/s`。

### 5.4 实验 B：单次冷生成内部收敛曲线（`p_code`，冷进程 `r1`，`n_predict = 16 / 64 / 128`）

| 截断长度 | 进程状态 | Prefill `pp46` | 累计 `tg` (tok/s) | 区间边际速度 (tok/s) | 解码磁盘缺失总数（每 token 均缺失） | 磁盘读量 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `n = 16` (`expB_conv16`) | 全冷启动 | `5.08 tok/s` | `1.86 tok/s` | `1.86 tok/s` (`tok 1..16`) | `336`（`21.00 / tok`） | `2,189.8` |
| `n = 64` (`expB_conv64`) | 全冷启动 | `5.36 tok/s` | `2.73 tok/s` | **`3.24 tok/s`** (`tok 17..64`) | `952`（`14.88 / tok`，后 48 步 `12.83 / tok`） | `4,153.3` |
| `n = 128` (`expA_auto_kvq8 r1`) | 跨任务首轮 | `4.70 tok/s` | **`4.68 tok/s`** | `~6.8+ tok/s` (后半段) | `863`（`6.74 / tok`） | `4,271.2` |
| `n = 128` (`expA_auto_kvq8 r3`) | 稳态会话 | **`16.59 tok/s`** | **`16.35 tok/s`** | **`16.35 tok/s`** | **`155`（`1.21 / tok`）** | **`882.9`** |

即使在完全冷启动的**单次回答内部**，前 16 个 token 迅速把核心领域专家拉入 Tier-2 DRAM 后，第 `17..64` 个 token 的边际生成速度已立竿见影提速 **`+74%`**（`1.86 → 3.24 tok/s`）；进入多轮对话或长输出后稳定在 **`16.35–18.41 tok/s`**。

### 5.5 实验 D：同机对照与跨容量档位横评（`15 GB VRAM + 12.67 GiB DRAM` vs `50 GiB` 主机）

| 方案 / 运行环境 | 能否零 Swap 运行 `59.99 GB Q8_0`？ | 冷加载 (s) | `p_code` `pp` / `tg` (tok/s) | `p_math` `tg` (tok/s) | 峰值 VRAM (MiB) | 峰值 Host RSS / 脏内存 | 均功耗 / 能效 | 相对本机 CPU `mmap` 倍率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel ADR-048` 3-Tier (`auto`, `Q8_0-KV`)**<br>*(本报告 `12.67 GiB` RAM, 0 Swap)* | ✅ **完全稳定**（最低空闲 `1.84 GiB`） | **`116.40 s`** | `16.59` / **`16.35`** | **`17.05`** | `14,847` | `9.47 / 9.16 GiB` | `34.8 W` / **`0.49 tok/J`** | **`38.0×–39.7×`** |
| **`tinymodel ADR-048` 3-Tier (`auto`, `F16-KV`)**<br>*(本报告 `12.67 GiB` RAM, 0 Swap)* | ✅ **完全稳定**（最低空闲 `1.84 GiB`） | `116.53 s` | `16.28` / **`18.41`** | `15.54` | `14,847` | `9.53 / 9.19 GiB` | `37.2 W` / **`0.50 tok/J`** | **`42.8×`** |
| **`tinymodel ADR-048` 2-Tier (`RAM=0`, `VRAM+DISK`)**<br>*(本报告 `12.67 GiB` RAM, 0 Swap)* | ✅ **极限低内存**（空闲 `11.15 GiB`） | **`66.10 s`** | `5.44` / `0.87` | `0.87` | `14,829` | `2.03` / **`0.13 GiB`** | `33.7 W` / `0.026 tok/J` | `2.0×` *(省 `98.6%` 内存)* |
| **`tinymodel` 2T CPU `mmap` (`expD_cpu_mmap`)**<br>*(本报告 `12.67 GiB` RAM, 0 Swap)* | ✅ 可运行但页缓存剧烈抖动 | `0.62 s` *(延迟缺页)* | `0.41` / **`0.43`** | — | `0` | `9.09 / 0.12 GiB` | `11.8 W` / `0.036 tok/J` | `1.0×` (基线) |
| 旧版 2-Tier `DEVICEMAP`（`ADR-046` 无 Tier-3） | ❌ **物理不可行**（需 `20.42 GiB` 锁页 RAM > `12.67 GiB`） | — | — | — | — | 需 `~23.2 GiB` | — | OOM / `CUDA_ERROR_OUT_OF_MEMORY` |
| `Strata v0.2.25`（全 `DEVICEMAP`） | ❌ **物理不可行**（需 `~45 GiB` 锁页 RAM） | — | — | — | — | 需 `~45 GiB` | — | 立即 OOM |
| *参考上限：`tinymodel ADR-046` 2-Tier*<br>*(报告 #26，同款 T4 但配 **`50 GiB` RAM**)* | ✅ 无盘 I/O（全专家驻留 VRAM+DRAM） | `147.20 s` | `82.30` / `32.70` | `34.32` | `14,687` | `23.17 GiB` | `39.9 W` / `0.84 tok/J` | *12 GiB 3-Tier 保住 `50%–56%` 速度，省 `13.7 GiB` 内存，加载反快 `30.8 s`* |

---

## 6. 零 Swap 与全时序内存水位证明

所有 11 组实验均在 `/content/work/run_bench_safe.py` 的 `250 ms` 看门狗监护下完成，采样覆盖冷加载、预填充、SLRU 动态晋升与多轮解码全过程：

- **Swap 遥测**：11 组实验共计超过 `25,000` 个采样点，**`SwapTotal == 0 B` 且 `SwapUsed == 0 B`（100% 校验通过）**；
- **无页缓存堆积证明**：传统 `mmap` 在读取 `59.99 GB` 模型时会把 `Cached` 顶死并挤压匿名页，而 `ADR-048` 全程采用 `O_DIRECT` 读取 Tier-3 冷专家、PLE Engram 与 `token_embd`——以 `expA_auto_kvq8` 为例，累计磁盘读量高达 **`60.07 GiB`**，但进程 `Private_Dirty` 始终纹丝不动锁定在 **`9.16–9.24 GiB`**，`MemAvailable` 从未低于 **`1.84 GiB`**，宿主 SSH 与隧道零抖动。

---

## 7. 六类固定参考设备分析（按 `AGENTS.md` §8）

| 固定参考设备 | 硬件与内存/存储规格 | 对 `ADR-048` 三级存储与本报告发现的适配与性能/功耗评估 |
|---|---|---|
| **1. 独立 CUDA GPU 主机**（Colab **Tesla T4 15GB + 12.67 GiB RAM** 实测；兼顾 L4/4090 24GB、A100/Blackwell 80–96GB） | T4：`15 GB` VRAM + `12.67 GiB` RAM + 云盘 `O_DIRECT`（`0 Swap`）；桌面/工作站：`16–32 GB` 内存配 `12–24 GB` 显卡 | **直接受益者**：在 `12–16 GB` 低内存宿主机上首次打通 `60 GB Q8_0` 稀疏 MoE 的 **`16.35–18.41 tok/s`** 零 Swap 推理（`34.8–37.2 W`，`0.49–0.50 tok/J`）；在 `50–96 GB` 大内存主机上 `disk_offloaded_moe_layers == 0` 自动保持原有零开销 `CudaGraph` 路径，零回归。若用户采用本机 NVMe SSD（`3.5–7.0 GB/s`，较 Colab 云盘持续 `220 MiB/s` 快 `15×–30×`），冷轮 `r1` 与长提示 `bench512` 速度还将再跃升至 **`15–25+ tok/s`**。 |
| **2. Apple M4（16 GB 统一内存，macOS）** | 16 GB 统一内存（`~120 GB/s`）、Metal GPU + `~3.2 GB/s` 内部 NVMe、`12–22 W` | `tm-cuda` 改动与 `tm-metal` 完全隔离，M4 上 `Gemma 4 E2B`（`52.3 tok/s`）与 `Qwen3.5-0.8B`（`129.0 tok/s`）零回归。本报告验证的 **`SLRU` 试用环 + `O_DIRECT` (`F_NOCACHE`) 零反弹直读** 与 `2–6 GiB` 拐点规律可直接复用于未来 Metal 统一内存 + NVMe 三级 MoE（如在 `16 GB` M4 Mac mini 上零 Swap 运行 `UD-Q4_K_XL 36 GB` 级大模型，`mlock` 护住热专家集合、`F_NOCACHE` 流式拉取冷专家）。 |
| **3. Google Pixel 8（Tensor G3，`8 GB` LPDDR5X，Android 16）** | `1×X3 + 4×A715 + 4×A510`、`31.3 GB/s`（`0x1f0`）、`UFS 4.0 >2 GB/s`、可用内存 `3.8–4.1 GiB`、`<5 W` 被动散热 | `edge` / Android 构建完全不包含 `tm-cuda`，二进制体积、`Gemma 4 E2B`（`14.56 tok/s`, `55.6 MiB` 脏内存）与 `Qwen3.5-0.8B`（`38.96 tok/s`）零回退。`tm-gguf` 中新增的 `4096B` 零反弹 `O_DIRECT` 快速路径在 Android Linux 内核 + UFS 4.0 上同样可用，为端侧未来运行 `8B–14B` 稀疏 MoE（`2 GiB` 热专家常驻 RAM + UFS `O_DIRECT` 零页缓存流式读取，规避 Android `lmkd` 查杀）奠定基础设施。 |
| **4. Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB` Linux SBC）** | `4×A76`（`dotprod`）、`17–23 GB/s` 64-bit LPDDR4X/5、Mali-G610 Vulkan、**PCIe 3.0 ×4 NVMe（`~3.2 GB/s`）**、`6.5–9.5 W` | 端侧构建隔离 `tm-cuda`，`4×A76` 绑核与 `tm-models` 零堆分配路径零回退。RK3588 拥有 `16–32 GB` 大内存与 `3.2 GB/s` PCIe 3.0 NVMe，是端侧最适合复用 `tm-gguf` 零反弹 `O_DIRECT` + SLRU 思想的边缘平台：在 `16 GB` RK3588 上可将 `UD-Q4_K_XL`（`36 GB`）或 `Inkling-2-Mini Q8_0` 的热专家驻留 `10–12 GB` RAM、冷专家走 NVMe `O_DIRECT` 零 Swap 跑满边缘大 MoE 推理。 |
| **5. Raspberry Pi 5（`4×Cortex-A76`，`4/8 GB` LPDDR4X）** | `4×A76`（`dotprod`）、`~11.5 GB/s`、PCIe 2.0 ×1 NVMe（`~450–800 MB/s`）、`5–8 W` | `edge` 特性构建完全隔离 `tm-cuda`，现有 `≤4B` 稠密模型吞吐与零分配不变；外接 NVMe HAT 时可受益于 `tm-gguf` 零反弹 `O_DIRECT` 降低 `4/8 GB` 内存页缓存争抢，避免 SD 卡/NVMe 触发 Swap 拖垮系统。 |
| **6. Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | Pi 4B：`4×A72, 4 GB`；Zero 2W：`4×A53 @ 1.0 GHz, 512 MiB`（`~350 MiB` 可用, `1.6–2.2 GB/s`）、`<2.5 W` | `micro` 纯静态 `aarch64-musl` 构建完全隔离 `tm-cuda`，保持 `≤2 MiB` 二进制、`0` 条 `sdot`/`smmla` 指令与生成路径零堆分配；`tm-gguf` 零反弹分支仅增加约 `~200 B` 代码体积，对 `micro` 档零内存/性能开销。 |

---

## 8. 复现与推荐生产命令（Colab 15 GB T4 + 12.67 GiB RAM，0 Swap）

```sh
# 1. 默认推荐（auto 三级存储：自动保留 ~2 GiB 安全余量，零 Swap，p_math 17.05 / p_code 16.35 tok/s）
/content/tinymodel run \
  -m /content/models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --cuda --kv-type q8_0 -c 4096 -n 256 --temp 0 \
  -p "<|im_start|>user\nImplement a lock-free ring buffer in Python.<|im_end|>\n<|im_start|>assistant\n"

# 2. 低内存主机模式（如仅允许占用 4 GiB 宿主内存，仍保持 7.20 tok/s 且 0 Swap）
TM_CUDA_MOE_RAM_MIB=4096 /content/tinymodel bench \
  -m /content/models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --cuda --kv-type q8_0 -c 4096 --runs 3 --bench-manifest /content/work/qwen4_4cases.tsv --json

# 3. 极限零 DRAM 模式（仅用 ~215 MiB 宿主脏内存，纯 VRAM + DISK O_DIRECT）
TM_CUDA_MOE_RAM_MIB=0 /content/tinymodel bench \
  -m /content/models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --cuda --kv-type q8_0 -c 4096 --runs 1 -n 32 --json
```
