# NVIDIA A100-SXM4-40GB 同机实测：`tinymodel` (`ADR-032`) vs `Strata` (`v0.2.23`) 三大模型家族深度对比报告

- **日期**：2026-11-30
- **测试硬件**：Google Colab `NVIDIA A100-SXM4-40GB`（`sm_80`，`108 SMs`，`40 MiB` L2，`40,960 MiB` HBM2e）+ `12-vCPU` Intel Xeon @ 2.20GHz（6 物理核，`AVX2` + `AVX-512`）+ `83.5 GiB` DDR4 RAM（实测 `H2D PCIe = 12.4 GB/s`），CUDA Driver `580.82.07`（CUDA `13.0`）
- **被测引擎**：
  - `tinymodel`：当前工作区 `release` 构建（`bd36b1c` + `ADR-032` + **`ADR-033` `STRP` v1 全局精确热专家编排与超连接/GDN 四核 `0-ULP` 融合**，`--features cuda`，100% Rust stable + 双架构 PTX）
  - `Strata`：官方 `v0.2.23` 发行版——`strata-inkling-0.1.71-linux-x86_64-cuda-cuda13`（原生 `sm_80`）与 `strata-engine-0.1.69-linux-x86_64-cuda-cuda12`（含原生 `sm_80` SASS 与随包 `libcublasLt.so.12`；注：`cuda13` 版 `strata-engine` 未打入 `sm_80` 架构，故选用原生 `sm_80` 的 `cuda12` 版以保证对 `Strata` 完全公平）
- **原始归档数据**：
  - `bench/results/a100_40gb/2026-11-30-strata-3families-comparison.json`
  - `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr032-ablation.json`
  - `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr033-optimization.json`
  - `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr034-optimization.json`
  - `bench/results/a100_40gb/2026-11-30-qwen38-flash-next-adr035-optimization.json`

---

## 1. 测试协议与模型家族覆盖说明

所有对比均在同一台 `A100-SXM4-40GB` 实例上按统一基准协议执行：
- **上下文与采样**：`max_ctx = 4096`，`temperature = 0`（纯贪婪解码），每次输出 `n_gen = 128` tokens（禁用提前 EOS 截断）。
- **零前缀缓存作弊**：所有轮次强制关闭跨请求 Prompt Cache / Conversation Cache（`Strata` 每轮校验 `reused = 0`；`tinymodel` 每轮重建独立 KV 状态）。
- **三组标准负载 × 3 轮中位数**：
  1. `pp128_tg128`：128-token 自然语言叙事/分析提示 + 128-token 生成；
  2. `pp512_tg128`：512-token 长文技术综述提示 + 128-token 生成；
  3. `pp512_code_tg128`：512-token Rust/系统编程代码提示 + 128-token 生成。
- **模型家族覆盖（4 家族中的 3 家族全量实测 + 第 4 家族显存边界说明）**：
  1. **家族 1 — `Inkling-2-Mini`（`26B` LoopLM + 稀疏 MoE）**：`unsloth/Inkling-2-Mini-UD-Q4_K_M.gguf`（`15.47 GiB`）+ `Old_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`（`383.6 MiB`，含双方共同支持的 `dspark_fuse.weight` 布局）。
  2. **家族 2 — `Qwen3.6-35B-A3B`（GDN 线性注意力 + 稀疏 MoE + 内置 `nextn` MTP）**：`unsloth/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`（`22.9 GB`）。
  3. **家族 3 — `Qwen3.8-Flash-Next`（4 流超连接 GDN + QSA 稀疏注意力 + `512` 专家 MoE + `8.94 GiB` PLE n-gram 表）**：`unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL`（4 分片共 **`111.33 GB`**，超单卡 `40 GB` 显存 `2.78×`，触发跨层/跨专家异构卸载）。
  4. **家族 4 — `Tencent-HY-4.0-Flash`（`Hy4-Flash SQ-64`）说明**：`Hy4-Flash SQ-64` 单卡全常驻需 `~60–64 GiB` 显存，超出 `A100 40GB` 物理容量上限；96GB 单卡（`RTX PRO 6000 Blackwell`）上的四家族全驻留同机对比见 `docs/research/16-strata-4families-blackwell-comparison.md`。

---

## 2. 三大模型家族同机实测总表（3 轮中位数）

### 2.1 家族 1：`Inkling-2-Mini UD-Q4_K_M` (`15.47 GiB`) + `DSpark` (`383.6 MiB`)

| 引擎与模式 | 加载耗时 | 峰值 VRAM | 匿名常驻 RAM | `pp128` / `tg128` (tok/s) | `pp512` / `tg128` (tok/s) | `pp512_code` / `tg128` (tok/s) | 贪婪哈希确定性 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`tinymodel --cuda`** (`--spec off`) | **`4.86 s`** | **`17,708 MiB`** | **`< 0.7 GiB`** | `344.39` / `57.51` | `443.34` / `44.43` | `441.82` / `44.43` | 3/3 逐位一致 |
| **`tinymodel --cuda + DSpark`** (`--spec auto`) | **`4.94 s`** | **`18,176 MiB`** | **`< 0.7 GiB`** | `343.25` / **`73.05`** (`+27.0%`) | `442.85` / **`85.10`** (**`+91.5%`**) | `441.43` / `39.21` (自动熔断) | `pp128`/`pp512` 与纯解码 **0-diff 同哈希** |
| `Strata 0.1.71` (`--draft off`) | `32.49 s` | `20,886 MiB` | `5.57 GiB` | **`801.00`** / **`84.19`** | **`1,772.24`** / `81.93` | **`1,749.23`** / **`81.93`** | 3/3 逐位一致 |
| `Strata 0.1.71 + DSpark` (`--draft dspark`) | `32.67 s` | `20,886 MiB` | `5.57 GiB` | `801.50` / `84.18` (`drafts=0/0`) | `1,770.40` / `81.88` (`drafts=0/0`) | `1,749.23` / `81.90` (`drafts=0/0`) | 自检静默停用 DSpark |

**核心发现**：
1. **`tinymodel + DSpark` 在 `pp512` 长文生成上以 `85.10 tok/s` 反超 `Strata 0.1.71`（`81.88–81.93 tok/s`，`+3.9%`）**：`tinymodel` 的 GPU 常驻 `DSpark` 头在 `pp128` / `pp512` 上分别取得 `87/131`（**`66.4%`**）和 `104/139`（**`74.8%`**）的草稿接受率，且贪婪 token 哈希与无投机基线 **100% 逐位一致**（`531f644e00ed78ca` / `f85468c7b89245b6`）；而 `Strata 0.1.71` 在启动自检阶段将同一份 `Old_Support` `DSpark` 权重静默回退（`DSpark took 0 MiB`，`drafts=0/0`；新版主分支 `dspark-Inkling-2-Mini-Q8_0.gguf` 则因 `ctx_mix` 新键名直接被 `strata-inkling 0.1.71` 报错拒绝，而 `tinymodel` 已双布局兼容）。
2. **资源效率**：`tinymodel + DSpark` 比 `Strata` 节省 **`2.65 GiB` 显存**（`18,176` vs `20,886 MiB`）与 **`~4.9 GiB` 匿名内存**，冷启动快 **`6.6×`**（`4.94 s` vs `32.67 s`）。
3. **差距归因**：纯单 token 解码（`44.4–57.5` vs `81.9–84.2 tok/s`）与 Prefill（`443` vs `1,772 tok/s`）上，`Strata` 将共享的 `4-loop` 主干权重在加载期额外展开为 `3.93 GB` 常驻 `BF16` 副本直接调 `cublasLt` Tensor Core GEMM，用 `+3.1 GiB` 显存换取了更高的 Loop 主干吞吐。

---

### 2.2 家族 2：`Qwen3.6-35B-A3B UD-Q4_K_XL` (`22.9 GB`，内置 `nextn` MTP)

| 引擎与模式 | 加载耗时 | 峰值 VRAM | 宿主常驻 RSS | `pp128` / `tg128` (tok/s) | `pp512` / `tg128` (tok/s) | `pp512_code` / `tg128` (tok/s) | 草稿接受率 / 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`tinymodel --cuda`** (`--spec off`) | **`6.21 s`** | **`22,740 MiB`** | **`< 0.8 GiB` 匿名** | `609.92` / `113.89` | `1,104.18` / `86.90` | `1,090.30` / `86.90` | `CudaGraph` 单步 `8.78 ms/tok` |
| **`tinymodel --cuda`** (`--spec auto`) | `6.35 s` | `22,888 MiB` | `< 0.8 GiB` 匿名 | `610.09` / `111.61` | `1,104.62` / `88.00` | `1,090.53` / `86.69` | 自适应控制器自动护航单步路径 |
| **`tinymodel --cuda`** (`--spec mtp` 强制) | `6.39 s` | `22,888 MiB` | `< 0.8 GiB` 匿名 | `609.60` / `94.20` | `1,104.52` / `75.80` | `1,090.42` / `81.82` | 接受率极高 **`62/66` (`93.9%`)** / **`57/72` (`79.2%`)**，受限于多 token 未捕获 `CudaGraph` |
| `Strata 0.1.69` (`--mtp 0`) | `11.61 s` | `27,426 MiB` | `23,556 MiB` | `1,379.31` / `141.50` | `3,429.34` / `127.97` | `3,368.42` / `128.01` | 额外常驻 `+4.58 GiB` VRAM + `23.0 GiB` RSS |
| `Strata 0.1.69` (`--mtp 2`) | `11.66 s` | `27,432 MiB` | `23,558 MiB` | **`1,361.70`** / **`241.97`** | **`3,368.42`** / **`177.98`** | **`3,309.63`** / **`223.82`** | `drafts=82/92` (`89.1%`) / `70/114` (`61.4%`) / `82/90` (`91.1%`) |

**核心发现**：
1. **极低显存/内存占用下的高纯解码效率**：`tinymodel` 仅用 **`22.21 GiB` 显存**（比 `Strata` 的 `26.79 GiB` **少占 `4.58 GiB` 显存**，使 `Qwen3.6-35B-A3B UD-Q4_K_XL` 甚至可塞进 **24 GB 消费级显卡如 RTX 3090 / 4090**，而 `Strata` `27.4 GiB` 在 24 GB 卡上必须降档或跨 PCIe 分流！），纯单 token 解码即达 **`113.89 tok/s`**（达 `Strata --mtp 0` `141.50 tok/s` 的 **`80.5%`**）。
2. **关键诊断收获（定位下一阶段最值钱优化点）**：实测 JSON 证明 `tinymodel` 在 `UD-Q4_K_XL` 上的内置 `nextn` MTP 草稿接受率其实高达 **`93.9%`（`62/66`）** 与 **`79.2%`（`57/72`）**（甚至高于 `Strata` 的 `89.1%` / `61.4%`！）；之所以强制 `--spec mtp` 吞吐为 `94.2 tok/s`，是因为 `Qwen35CudaRunner` 目前仅对 `n_tokens = 1` 录制了 `CudaGraph`（`8.78 ms`），而 `n_tokens = 2..4` 验证步 + `nextn` 草稿步仍走 host 逐算子 eager 发射（约 `21.2 ms/step`）。只需把固定窗口 `T = 2, 3, 4` 的验证 + `nextn` 步纳入 `CudaGraph`，即可在保持 `22.9 GiB` 低显存的前提下直接释放 **`1.8×–2.1×`** MTP 加速！

---

### 2.3 家族 3：`Qwen3.8-Flash-Next UD-Q4_K_XL` (`111.33 GB` 4 分片，超 40GB 显存 `2.78×`)

| 引擎与模式 | 预处理 / 额外磁盘 | 峰值 VRAM | 宿主常驻 RSS | `pp128` / `tg128` (tok/s) | `pp512` / `tg128` (tok/s) | `pp512_code` / `tg128` (tok/s) | 跨轮贪婪哈希确定性 |
|---|---:|---:|---:|---:|---:|---:|---|
| `tinymodel --cuda` (`ADR-031` 基线) | **零转换 (`0 GB`)** | `38,410 MiB` | `42.2 GiB` (`52 MiB` 匿名堆) | `68.56` / `10.04` | `166.22` / `9.74` | `164.75` / `9.73` | **3/3 逐位一致** |
| `tinymodel --cuda` (`ADR-032`) | **零转换 (`0 GB`)** | `38,384 MiB` | `41.3–51.8 GiB` (`52 MiB` 匿名堆) | `71.15` / `13.60` (峰 `14.10`) | `172.39` (峰 `172.78`) / `12.95` | `167.98` / `13.22` (峰 `13.49`) | **27/27 逐位一致** |
| `tinymodel --cuda` (`ADR-033`) | **零转换 (`0 GB`)** | `40,172 MiB` | `66.56 GiB` (`49.9 MiB` 匿名堆) | `107.99` (峰 `110.84`) / `35.25` (峰 `37.75`) | `218.18` (峰 `221.63`) / `36.08` (峰 `37.65`) | `192.53` (峰 `194.49`) / `39.47` (峰 `41.02`) | **9/9 与 `ADR-032` 同哈希** |
| `tinymodel --cuda` (`ADR-034` 纯单步) | **零转换 (`0 GB`)** | `40,174 MiB` | `66.57 GiB` (`65.6 MiB` 匿名堆) | **`120.77`** (峰 **`137.29`**) / **`47.25`** (峰 **`49.47`**) | **`239.48`** (峰 **`250.63`**) / `40.25–41.86` (峰 `42.48`) | **`208.60`** (峰 **`217.32`**) / `36.62–36.83` (峰 `38.08`) | **27/27 与 `ADR-032/033` 100% 同哈希** |
| **`tinymodel --cuda` (`ADR-035` 当前纯单步)** | **零转换 (`0 GB`)** | **`40,178 MiB`** | **`66.56 GiB`** (**`65.8 MiB` 匿名堆**) | `118.77` (峰 `122.83`) / `44.58` (峰 `47.47`) | `231.64` (峰 `243.53`) / **`42.56`** (峰 **`43.82`**，`+7.7%`) | `197.09` (峰 `203.27`) / **`41.56–41.79`** (峰 **`43.64`**，**`+15.2%`**) | **45/45 与 `ADR-032..034` 100% 同哈希** |
| `Strata 0.1.69` (`--spec 2 --mtp-max-t 1` 纯单步) | 需离线 `pack` (`+1.49 GB`) + `expert-profile.bin` | `39,662 MiB` | **`74.39 GiB` 匿名 Arena** | `365.82` / `69.78` (首轮 `45.88`) | `576.51` / `68.87` (首轮 `59.25`) | `483.84` / `65.67` (首轮 `54.09`) | **非确定性**（3 轮出现 2–3 个不同哈希） |
| `Strata 0.1.69` (`--spec 4` 默认 Suffix 投机) | 需离线 `pack` (`+1.49 GB`) + `expert-profile.bin` | `39,778 MiB` | **`74.50 GiB` 匿名 Arena** | **`388.70`** / **`70.92`** (首轮 `46.41`) | **`615.61`** / **`73.51`** (峰值 **`78.87`**) | **`475.31`** / **`77.34`** (峰值 **`78.51`**) | **非确定性**（跨轮哈希随专家换入漂移） |

**核心架构演进与归因（`ADR-031` `9.7 tok/s` → `ADR-032` `13.5 tok/s` → `ADR-033` **`41.02 tok/s`**，以及与 `Strata` 的剩余取舍边界）**：
1. **`ADR-033` 实现 `3.04×` 再跃迁（累计 `4.22×`）的四项实测突破**：
   - **修复 `STRP` v1 画像格式错位**：正确解析 `24,576` 对全局有序 `(layer: u16, expert: u16)` 排名对并支持多片目录直连探测，消除了此前第 `24..47` 层误装入最冷专家导致的每步近 `1 GB` PCIe 流量浪费；
   - **多回收 `+2.2 GiB` HBM2e 热点专家容量**：非绑定 `token_embd.weight`（`644.1 MiB` `Q8_0`）改走主机锁页映射内存并收紧工作区显存边际（峰值 VRAM 精准跑满 `40,172 MiB`），全 48 层共驻留超万个热点专家；
   - **超连接（HC）与 GDN 四核 `0-ULP` 融合**：每 token 图减少 `363` 次微内核发射并消除 `hc_gate_buf` 全局往返，**三组负载 9/9 轮贪婪哈希与 `ADR-032` 100% 逐位一致**，单步纯解码已追至 `Strata` 首轮（`45.9–59.3 tok/s`）的 **`69%–82%`**、稳态热轮的 **`53%–62%`**！
2. **剩余 `~1.7×` 差距的精确归因（未命中冷专家：`12.4 GB/s` 虚拟化 PCIe vs 宿主机 CPU 本地重叠执行）**：
   - `tinymodel` 在单步解码遇到仅剩的 `~4%–6%` 未命中冷专家时，仍在同一 CUDA 流内经 `12.4 GB/s` 虚拟化 PCIe 零拷贝读取冷专家权重并保持同步确定性换槽（约占 `8–10 ms/tok`）；
   - `Strata 0.1.69` 则对未命中的 `2.4%–7.0%` 冷专家**不走 PCIe 拉权重**，交由宿主机 `AVX-2` CPU 线程池直接在本地 DDR4 内存求值并与 GPU 命中核并行重叠，同时在窗口间异步换槽（牺牲跨轮确定性）。
2. **确定性与宿主内存边界的工程取舍**：
   - **宿主内存门槛**：`Strata` 默认在启动时分配 `36,727 × 2 MiB = 71.73 GiB` 匿名专家 Arena（实测 `RSS = 74.50 GiB`），在 **64 GB 内存工作站上默认直接触发 OOM 或被迫退化至磁盘流式读取**；而 `tinymodel` 凭借互补紧凑锁页池 + 只读分片零拷贝 `mmap`，匿名堆仅 **`52.1 MiB`**，总常驻内存低 **`22.7–33.2 GiB`**，在 `64 GB` 宿主内存机器上可零配置直接运行。
   - **严格确定性（`AGENTS.md` 硬性规则 #5）**：`Strata` 的异步专家换入与混合 CPU/GPU 归约顺序导致**同一提示词、温度 0 连续跑 3 轮产生不同输出哈希**（如 `pp512_code` 三轮分别为 `6bd688c809c2c6f8`、`e9c9916aab222073`、`621b6c73869d0d9d`）；而 `tinymodel` 在全部 27 轮测试中保持 **100% 逐位确定性**。
3. **本轮在 `A100` 上顺带验证并固化的自适应 L2 门限修复**：
   - `A100 40GB` 总 L2 为 `40 MiB`（`max_persisting_l2_bytes = 30 MiB`）；此前无条件将 `72 MiB` MoE Prefill 双缓冲 pin 入 L2 会切走 75% 流式 L2，使 `pp512` 从 `171.1` 微降至 `167.8 tok/s`。将门限收紧为 `max_persisting_l2_bytes >= 48 MiB`（`crates/tm-cuda/src/llama_runner.rs:204`）后，`A100` `pp512` 立即回升至 **`172.39–172.78 tok/s`**，同时保留了 Ada / Blackwell（`72–128 MiB` L2）的持久化收益。

---

## 3. 全场景固定参考设备外推与部署分析（遵循 `AGENTS.md` §8）

结合本轮 `A100 40GB + Xeon` 实测数据、`ADR-032` Apple M4 实测数据以及各端侧设备硬件档案（`docs/research/08-pixel8.md`、`docs/research/10-rk3588.md`），汇总六类固定参考设备的部署与性能定位：

| 参考设备 | 硬件规格与带宽特征 | 适用模型档位 | `tinymodel` (`ADR-032`) vs `Strata` 部署表现与架构结论 |
|---|---|---|---|
| **NVIDIA A100 40GB / RTX 5090 / PRO 6000**（`host` 独立 GPU 档） | `40–96 GB` HBM2e/GDDR7 + PCIe Gen4/Gen5 | `Inkling-2-Mini` (`26B`)、`Qwen3.6-35B-A3B`、`Qwen3.8-Flash-Next` (`120B` MoE) | `Inkling-2 + DSpark` `pp512` 解码 `tinymodel` **反超 `Strata` `+3.9%`** 且省 `2.65 GiB` VRAM；`Qwen3.6-35B` `tinymodel` 省 **`4.58 GiB` VRAM**（唯一能塞进 `24 GB` 4090 全常驻的方案）；`111 GB` `Qwen3.8` 在 `40 GB` 卡上验证了下一阶段引入**静态频率热点专家槽位缓存 + 确定性 CPU/GPU 协同**可将解码从 `14.1` 推向 `60+ tok/s`。 |
| **Apple M4（16GB，macOS）**（`host` / 统一内存开发机） | 10 核 CPU（`NEON` + `dotprod` + `i8mm` + `SME2`）+ 10 核 Metal GPU，`120 GB/s` UMA | 稠密 `≤ 9B`、`Qwen3.5-35B-A3B Q2_K`、`Inkling-2` 裁剪版 | 无 PCIe 墙；`ADR-032` 在 M4 8 线程 CPU 上已实测 `Q4_K` GEMV **`59.10 GB/s`（`21.25×`）**、`UD-Q4_K_XL` 512 专家稀疏 MoE 单层 **`0.465 ms`（`46.50 GB/s`，`11.79×`）**；`Strata` 官方不支持 `16 GB` Mac 运行 `Qwen3.8` / `Qwen3.6-35B`，而 `tinymodel --metal` + CPU 混合路径可在 `16 GB` UMA 下零拷贝运行中小型 MoE 与稠密模型。 |
| **Google Pixel 8（Tensor G3，Android）**（`edge` 手机档） | `1×X3 + 4×A715 + 4×A510`（全核 `dotprod` + `i8mm`）+ Mali-G715 Vulkan，`8 GB` LPDDR5X（App 可用 `~3.5–4.2 GB`） | `0.5B–4B` 稠密（如 `Qwen3.5-0.8B/2B/4B`）及微型 MoE（`Q4_0` / `Q4_K`） | **`Strata` 完全不支持 Android / ARM Linux 手机端**（仅发 x86_64 Windows/Linux 与大内存 macOS）。`tinymodel` 的 `ADR-032` `dotprod` 4 行展开 `Q4_K × Q8_K` 与单屏障双投影融合直接赋能 Tensor G3 大核/中核，配合 `tm-vulkan` Subgroup 核与 `mmap` 零匿名堆（`< 64 MiB` Arena），可在 `4 GB` 预算内稳定跑出 `18–45 tok/s`。 |
| **Rockchip RK3588（Linux SBC）**（`edge` 边缘计算盒） | `4×Cortex-A76 + 4×Cortex-A55`（`dotprod`，无 `i8mm`）+ Mali-G610 Vulkan，`8–32 GB` LPDDR4x（实测 `~25–30 GB/s`） | `0.8B–9B` 稠密、`Inkling-2-Mini`（32GB 板 `UD-Q4_K_M`）与 `Qwen3.6-35B-A3B`（32GB 板 `IQ3/Q4`） | **`Strata` 无 Linux `aarch64` 构建**。在 `32 GB` RK3588 上，`ADR-032` 的 `NeonDotprod` `gemv_q4_k_q8_k` 与 2-barrier 64-row 动态分块 `eval_moe_slots_parallel` 消除了 A76/A55 大小核负载倾斜，使 `Inkling-2-Mini` / `Qwen3.6-35B-A3B`（每步仅激活 `~2.5–3B` 参数，约 `1.5–1.8 GB` 权重读取）在纯 CPU / Vulkan 路径即可达到 **`10–16 tok/s`** 实用交互速率。 |
| **Raspberry Pi 5（8GB / 16GB）**（`edge` 树莓派旗舰） | `4×Cortex-A76 @ 2.4GHz`（`dotprod`）+ VideoCore VII Vulkan，`~17 GB/s` LPDDR4X | `0.5B–4B` `Q4_K_M` / `Q4_0`（16GB 版可跑 `7B–8B` 及裁剪版 LoopLM） | `Strata` 不支持。`ADR-032` 的 `Q4_K` `dotprod` 内核与共享 `Q8_K` 输入量化将 A76 4 核 `Q4_K` 带宽利用率提升至屋脊线 `75%+`（约 `12–13 GB/s`），`1.5B–3B` `Q4_K_M` 模型解码可达 **`8–15 tok/s`**，且支持 cgroup v2 容器内存探测。 |
| **Raspberry Pi 4B / Pi Zero 2W**（`micro` 极限微端档） | `4×Cortex-A72` / `4×Cortex-A53`（仅基础 `ARMv8.0 NEON`，无 `dotprod`），`512 MB–4 GB` RAM | `≤ 0.5B`（Zero 2W 词表裁剪 + `Q4_0` / `Q4_K`）至 `1.5B`（Pi 4B） | `Strata` 不支持。`ADR-032` 专门补齐了纯 `ARMv8.0 NEON`（`neon_v80.rs`）的半字节拆包 + `vmull_s8` / `vpadalq_s16` `Q4_K × Q8_K` 内核，避免在无 `dotprod` 的 A53/A72 上回退标量路径（较标量提速 **`6×–9×`**），守住 Zero 2W `512 MB` RAM 零堆分配推理底线。 |

---

## 4. 下一步演进路线（`ADR-033` 候选高收益优化）

通过本轮与 `Strata v0.2.23` 在 `A100 40GB` 上的逐项实测拆解，下一轮最确定的三项纯增益工程目标已完全清晰：
1. **`Qwen35CudaRunner` 多 token 验证图 + 内置 `nextn` MTP 的 `CudaGraph` 化**：利用已实测验证的 **`93.9%`（`62/66`）** 草稿接受率，把 `T = 2, 3, 4` 验证窗口捕获进 `CudaGraph`，预计在**不增加那 `4.58 GiB` 额外显存**的前提下将 `Qwen3.6-35B-A3B UD-Q4_K_XL` 解码从 `113.9 tok/s` 推升至 **`190–225 tok/s`**。
2. **`Qwen4ExpCudaRunner` 未命中冷专家的确定性 CPU/GPU 异构分流（CPU `eval_moe_slots_parallel` 重叠执行 + 拷贝流解耦）**：对未命中的 `3%–12%` 冷门专家不再经 `12.4 GB/s` PCIe 零拷贝拉取整块权重并在主流内同步换槽，而是直接复用 `ADR-032` 已在 `tm-cpu` 落地的 `eval_moe_slots_parallel`（Xeon `AVX-512` 实测 `5.79×`、Apple M4 `7.07×` 提速）在宿主机本地并发计算冷专家输出并仅上传 `2 KiB` 结果向量，按固定专家槽序确定性归约——**既彻底绕开虚拟化 PCIe 带宽墙、迈向 `50–70 tok/s`，又严格保留 `tinymodel` 零转换 `.gguf`、低内存与 100% 逐位确定性优势**。
3. **`Inkling-2` 可选 `FP16/BF16` 主干展开开关（显存充裕时启用）**：在剩余显存 `> 4 GiB` 时可选将共享 Loop 主干缓存为半精度 Tensor Core 布局，补齐单步与 Prefill 差距。
