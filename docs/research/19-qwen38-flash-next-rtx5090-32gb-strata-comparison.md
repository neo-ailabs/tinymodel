# RTX 5090 (32GB) 同机实测对比：`tinymodel` vs `Strata`（`Qwen3.8-Flash-Next UD-Q4_K_XL` 111.33 GB）

> 日期：2026-11-29  
> 分支：`main`（新增 `ADR-031`：`DType::Q5_1` CPU/CUDA 三件套内核、`BlockQ8_1` 有限 `FP16` 钳位、分片目录打开与页缓存逐层回收、`expert-profile.bin` 预热及 `--bench-manifest` 常驻套件）  
> 关联决策：[ADR-024](../DECISIONS.md)、[ADR-025](../DECISIONS.md)、[ADR-026](../DECISIONS.md)、[ADR-031](../DECISIONS.md)  
> 原始基准数据：[2026-11-29-qwen38-flash-next-ud-q4kxl.json](../../bench/results/rtx5090/2026-11-29-qwen38-flash-next-ud-q4kxl.json)  
> 固定参考设备档案：[08-pixel8.md](08-pixel8.md)、[10-rk3588.md](10-rk3588.md)、[06-rpi4b-deployment.md](06-rpi4b-deployment.md)、[16-strata-4families-blackwell-comparison.md](16-strata-4families-blackwell-comparison.md)

---

## 1. 测试硬件、容器边界与模型规格

### 1.1 远程实测硬件（AutoDL `bjb1` 节点）
- **GPU**：**NVIDIA GeForce RTX 5090**（Blackwell `sm_120`，显存 **`32,607 MiB` GDDR7**，峰值显存带宽 `1,792 GB/s`，**PCIe Gen 5 ×16** 实测 Host→Device 持续带宽 **`56.5 GB/s`**，驱动 `595.71.05`，CUDA `12.8.93`）
- **CPU**：**Intel Xeon Platinum 8470Q**（宿主机 208 线程，容器 **cgroup 配额 `25` vCPU**，支持 `AVX2` / `FMA` / `AVX-512 VNNI`）
- **内存边界**：宿主机 `1.0 TiB`，容器 **cgroup v2 硬上限 `memory.max = 120.0 GiB`（`128,849,018,880 B`）**——这是单张 `32 GB` 显卡运行 `111.33 GB` 超大稀疏 MoE 时最严苛也最真实的云容器边界
- **存储层级**：
  - `~/autodl-fs/UD-Q4_K_XL/`：AutoFS 网络共享存储（顺序读带宽约 `180–320 MB/s`，随机 4 KiB 读仅约 `5 MB/s` / `1,261 rows/s`），存放全部 4 个分片 GGUF；
  - `/root/autodl-tmp/`：本地 NVMe RAID0（`50 GB`），存放编译产物与 `Strata` 打包稠密头（`1.4 GB`）。

### 1.2 被测模型：`unsloth/Qwen3.8-Flash-Next-GGUF`（`UD-Q4_K_XL`，4 分片共 `111.33 GB`）
- **架构标识**：`qwen4exp`（48 层混合主干：**36 层 Gated DeltaNet 线性递归 + 12 层 Query-Sparse Attention 稀疏块注意力**，4 流 Hyper-Connections 超连接，`d_model = 2048`，词表 `248,320`）
- **稀疏 MoE 与巨型 PLE 表**：
  - 每层 **512 个路由专家**（每 token 激活 **Top-10** 路由专家 + 1 个门控共享专家）；
  - Unsloth `UD-Q4_K_XL` 异构混合量化：`ffn_gate_exps` / `ffn_up_exps` 为 `Q4_K`（部分重点层 `Q5_K`/`Q6_K`），**全 48 层 `ffn_down_exps` 为 `Q5_1`（`ggml_type = 7`，24 B / 32 元素）**，48 层专家权重合计约 **`71.7–77.3 GiB`**；
  - 第 4 分片含 **`28.8 GB`（`26.8 GiB`）64 路 N-gram Per-Layer Token Embedding（`per_layer_token_embd.weight`，`Q4_0`）**。

---

## 2. 本次适配与关键工程修复（`ADR-031`）

1. **补齐 `DType::Q5_1` CPU + CUDA 三件套内核与双门控 `Q4_K`/`Q5_K` 融合**：
   - 在 `tm-core`、`tm-cpu`（`generic`、`aarch64::dotprod`、`x86_64::avx2`）与 `tm-cuda`（`mmvq_q5_1_q8_1`、`dequant_tile_64x32_to_smem_f16` Tensor Core 反量化、`dot_moe_row_q8_1`）完整实现 `Q5_1 × Q8_1`，CPU 四档 ISA 达 **`0-ULP` 逐位一致**，CUDA 通过 `parity_cuda` 含合成 4 分片 `ud_q4kxl` 在内的 **10/10 门禁**；同时在 `moe_indexed_dual_gu_act_f32` 新增单次激活读取的 `Q4_K` / `Q5_K` 融合分支。
2. **修复 `BlockQ8_1` 首 token 汇聚峰值 `FP16` 溢出（`0.0 × +inf = NaN`）**：
   - `Qwen3.8` 在首位置（`<|im_start|>` 注意力汇聚点）部分层 SwiGLU 中间激活 32 元素之和 `sum_x` 会超过 `FP16` 上限 `65,504`，此前 `__floats2half2_rn(d, sum_x)` 产生 `+inf`，遇到对称块 `dm.y = 0` 时触发 IEEE-754 `0 × inf = NaN`。现已在全部 3 个 `quantize_q8_1*` 内核对 `(d, sum_x)` 施加 `±65504.0f` 有限钳位（对齐 `q8_1_finite` 契约）。
3. **分片目录直接加载、逐层页缓存回收（`MADV_DONTNEED`）与后置 16 线程并行 PLE 预热**：
   - `GgufFile::open` 支持直接传入分片目录；每层专家拷入显存/锁页内存后立即释放其分片文件页缓存，并在 48 层全部装载完毕后再用 16 线程并行预热 `26.8 GiB` PLE 表，使 `tinymodel` 在 `120 GiB` cgroup 容器内**开箱零配置无 OOM 运行**（对比之下，`Strata` 默认专家 Arena 因同时锁定 `26.8 GiB` PLE + 分配 `71.7 GiB` 主机专家副本触发 **cgroup OOM `SIGKILL (rc=-9)`**，必须手工传入 `--ple-io ram --resident-budget-gib 40 --memory-limit-mib 114688` 才能启动）。

---

## 3. 多步全词表 Logits 与贪心续写对齐验证（`AGENTS.md` 规则 #7）

在同一 16-token 前缀（词表维度 `248,320`）与 60-token 提示词贪心 32-token 续写上对比 `tinymodel --cuda`（纯 GGUF 原生权重）与 `Strata v0.1.61`（`iq_pack.py --compat-bf16` + `STRATA_HC_Q8=1`）：

| 指标 | 实测结果 | 说明 |
|---|---:|---|
| **16 步 × 248,320 词表 Top-1 一致率** | **`93.75%`（`15 / 16`）** | 唯一分歧步的 Top-1 候选互在对方前 2 名 |
| **Top-1 落入对方 Top-5 比例** | **`100.0%`（`16 / 16`）** | 全步高置信度概率分布完全吻合 |
| **全词表 Logits 平均余弦相似度** | **`0.987944`**（最低 `0.952737`） | 跨 48 层 GDN + QSA + 4 流 HC + 64 路 PLE 高度对齐 |
| **平均 KL 散度 `KL(Strata \|\| tinymodel)`** | **`0.04225`** | 微差源于 `Strata` `--compat-bf16` 将 `F32` HC 截断为 `BF16`/`Q8_0` 且混合 GPU FP16 与 CPU VNNI 规约 |
| **32-token 贪心续写行为** | 两端均立即进入 `\n\n<think>\nThe user asks/is asking me to explain...` | 结构化思考链与技术语义完全一致 |

---

## 4. 5 轮常驻基准实测总表（`RTX 5090 32GB` + `120 GiB` cgroup，`max_ctx = 8192`，`temperature = 0`）

> **测量控制**：双端均以常驻进程模式连续执行 5 轮满长生成（`tinymodel bench --cuda --runs 5 --bench-manifest` vs `Strata --serve --eos-ids 999999`，每轮前清空/隔离 KV、GDN 与 PLE 状态，校验 `produced_n == n_gen` 且 `reused == 0`）。表中同时给出 **全 5 轮中位数** 与 **热稳态后 4 轮中位数（`±标准差`）**，以透明呈现 AutoFS 网盘首轮冷页/换页影响。

### 4.1 核心吞吐、首字延迟（TTFT）、资源占用与稳定性对比

| 测试场景 | 指标 | `tinymodel --cuda`（零 `.pack` 直读 GGUF） | `Strata v0.1.61`（需 `1.4 GB` `.pack` + 手工内存限流） | 同机对比结论 |
|---|---|---:|---:|---|
| **启动与部署成本** | 额外离线打包文件 | **`0 GB`（直读 4 分片 GGUF）** | `1.4 GB`（`iq_pack.py` 预处理） | **`tinymodel` 零转换开箱即跑** |
| | `120 GiB` cgroup 默认参数 | **✅ 零 OOM 直跑（稳态 `~84.7 GiB`）** | ❌ **默认 Arena 触发 OOM `SIGKILL`**（调参后占 `117.98 GiB`） | **`tinymodel` 容器内存安全水位领先 `+33 GiB`** |
| | 模型加载耗时 `load_ms` | **`118.2 – 246.1 s`** | `551.1 – 661.5 s` | **`tinymodel` 加载快 `2.24× – 5.60×`** |
| | 稳态显存占用 `VRAM` | `31,252 – 31,772 MiB` | `31,450 – 31,512 MiB` | 两端均打满 `32 GB` 显存预算 |
| **Track 1A：`pp128 + tg128`**<br>（`FP16` KV，纯主干无投机） | 预填充 `pp128`（5轮中位 / 热4轮） | `22.15` / **`22.16 ± 0.006 tok/s`** | `102.86` / **`185.00 ± 129.1 tok/s`** | `Strata` `libstrata_kq` 批核峰值达 `283.9`，但抖动大（`17.9–283.9`） |
| | 首字延迟 `TTFT`（热4轮中位） | `5,777.5 ms` | **`871.4 ms`**（范围 `455–7,093 ms`） | 热缓存下 `Strata` TTFT 快 `6.6×` |
| | 解码 `tg128`（5轮中位 / 热4轮） | `17.08` / **`17.08 ± 0.005 tok/s`** | `78.20` / **`87.97 ± 38.06 tok/s`** | `Strata` 热轮达 **`4.6×–5.1×`**（`92.7%` VRAM 命中），但首轮/换页轮跌至 **`5.96 / 21.94 tok/s`** |
| | 5 轮贪心确定性 | **✅ `fe24c97fb1383b7a`（5/5 逐位一致）** | ⚠️ 异步自适应换入非逐轮逐位恒定 | **`tinymodel` 抖动低 `7,600×`（`±0.005` vs `±38.1`）** |
| **Track 1A：`pp512 + tg128`**<br>（`FP16` KV，纯主干无投机） | 预填充 `pp512`（5轮中位 / 热4轮） | `32.92` / **`32.92 ± 0.025 tok/s`** | `102.77` / **`102.90 ± 31.77 tok/s`** | `Strata` 预填充快 **`3.12×`** |
| | 首字延迟 `TTFT`（热4轮中位） | `15,552.4 ms` | **`4,388.0 ms`**（范围 `4,185–10,191 ms`） | `Strata` TTFT 快 `3.54×` |
| | 解码 `tg128`（5轮中位 / 热4轮） | `16.31` / **`16.31 ± 0.005 tok/s`** | `92.45` / **`102.40 ± 39.74 tok/s`** | `Strata` 峰值 `127.43 tok/s`（`93.7%` VRAM 命中），`r=4` 换页跌至 `36.60 tok/s`；`tinymodel` 恒定 `61.31 ms/tok` |
| **Track 1A：`pp2048 + tg64`**<br>（长上下文稀疏 QSA + GDN） | 预填充 `pp2048`（5轮中位 / 热4轮） | `34.58` / **`34.58 ± 0.022 tok/s`** | `128.00` / **`165.47 ± 73.22 tok/s`** | 两端在 2K 上下文下预填充吞吐均反而上升（稀疏 QSA 线性复杂度生效） |
| | 解码 `tg64`（5轮中位 / 热4轮） | `12.99` / **`12.99 ± 0.008 tok/s`** | `92.50` / **`97.44 ± 37.11 tok/s`** | `Strata` 峰值 `110.14 tok/s`（`r=1/3` 为 `23.76 / 28.87`）；`tinymodel` 5/5 哈希 `712f516a61728dfc` |
| **Track 1B：`Q8_0` KV 消融**<br>（`pp512 + tg128`） | `tinymodel --kv-type q8_0` | **`pp512 = 33.91 tok/s`**（`+3.0%`）<br>**`tg128 = 16.48 tok/s`**（`+1.0%`） | —（容器于该组启动时到时下线） | `Q8_0` KV 省显存同时小幅提速，5/5 哈希 `6c6b7ee0d3478971` |
| **Track 2：代码重构投机解码**<br>（`pp512_code + tg128`） | 纯主干基线（无投机，热4轮中位） | `pp = 33.94` / **`tg = 16.31 tok/s`** | `pp = 150.25` / **`tg = 71.68 tok/s`** | 代码域冷专家更多，`Strata` VRAM 命中率降至 `86.9%`（`r=1` `4.71 tok/s` → `r=5` `108.89 tok/s`） |
| | 开启 `Suffix` 投机（热4轮中位） | `tg = 12.10 tok/s`（接受 **`86/149 = 57.7%`**，哈希 **`8f1e10f88e7a4efc` 100% 一致**） | `tg = 69.28 tok/s`（`r=1` 接受 `70/90 = 77.8%` 后 `CostLearner` 自动关停至 `0/0`） | **重大共性发现**：在 PCIe/混合卸载的 512 专家 Top-10 模型上，多 token 验证窗口使路由专家并集膨胀，**双端纯 Suffix 投机均呈零/负净收益**！ |

---

## 5. 深度根因剖析：为什么双端在各维度互有胜负？

### 5.1 `Strata` 在热稳态吞吐领先 `4.5×–6.2×` 的三大核心机制（及 `tinymodel` 下一阶段直接路线图）
1. **全局跨层路由频次排序的 VRAM 专家预算（`8,493 / 24,576 = 34.6%` 槽位拿下 `92.7%–94.5%` 命中率！）**：
   - `tinymodel` 当前默认卸载策略按**整层**划分：前 16 层将全部 `512` 个专家（共 `8,192` 个，其中约 `70%` 为极少激活的冷专家）整层放进 VRAM，导致后 32 层（`16..47`）几乎分不到 VRAM 缓存槽，每 token 仍需跨 PCIe Gen5 零拷贝读取约 `800+ MiB` 专家权重（受限于单流零拷贝有效带宽 `~14 GB/s`，锚定在 `16.3–17.1 tok/s`）。
   - `Strata` 利用 `expert-profile.bin` 在全模型 `48 × 512 = 24,576` 个 `(layer, expert)` 对上做**全局非均匀分配**，将 `24.78 GiB` 显存全部分给最热的 `8,493` 个专家，并配合后台异步自适应替换，在稳态轮将 VRAM 命中率推高至 **`92.7%–94.5%`**（即每层 10 个激活专家中有 **9.3–9.5 个直接在 `1,792 GB/s` GDDR7 显存内算完**，仅剩 **0.5–0.7 个专家**回落主机）！
2. **21 线程 Xeon `AVX-512 VNNI` CPU 专家池与 GPU PCIe（`pcie_frac = 0.55`）双路重叠排空**：
   - 对未命中的少量专家，`Strata` 同时使用 21 个物理核跑 `AVX-512 VNNI` 点积并与 GPU PCIe 读取（55% 份额）及共享专家计算做流水线重叠；而 `tinymodel --cuda` 目前将全部卸载专家交由 GPU 单端零拷贝读取，25 个 Xeon vCPU 在解码期处于空闲状态。
3. **预填充 `libstrata_kq.so` 分块借用显存双缓冲**：
   - 预填充期 `Strata` 临时借用专家缓存尾部空间将整块激活专家拷入 GDDR7 跑融合 K-quant MMQ GEMM；`tinymodel` 虽已支持 `WMMA` 分桶，但在 PCIe 零拷贝指针上直接按 `k0 += 32` 反量化存在跨行非合并 PCIe TLP 放大。

### 5.2 `tinymodel` 在工程落地、内存鲁棒性、启动速度与确定性上的四大优势
1. **开箱零 `.pack`、容器 cgroup 零 OOM**：无需 `iq_pack.py` 转换，自动识别 `120 GiB` cgroup v2 水位并逐层 `MADV_DONTNEED` 回收分片页缓存，峰值容器内存比 `Strata` 低 **`~33 GiB`**（`Strata` 默认参数直接 `SIGKILL` 崩溃）。
2. **冷/换页加载快 `2.24×–5.60×`**：`118–246 s` vs `Strata` `551–661 s`（避免单线程拷贝 `40 GiB` 主机专家副本 + `24.8 GiB` 显存预填）。
3. **微秒级零抖动稳态延迟（`stdev = 0.005 tok/s` vs `Strata` `37–40 tok/s`）**：在 `120 GiB` 容器 + 网络盘环境下，`tinymodel` 锁页内存常驻后绝不触发二次磁盘读取；`Strata` 因 `6.9 GiB` 冷尾专家留在文件层，一旦路由触及冷专家或触发后台换页，单轮吞吐会从 `110 tok/s` 骤降至 `4.7–28.9 tok/s`。
4. **跨投机/非投机 `100%` 逐位确定性**：`--spec off` 与 `--spec suffix` 10 轮 128-token 贪心哈希 `8f1e10f88e7a4efc` 逐位完全一致。

---

## 6. 六大固定参考设备全栈部署、性能、内存与功耗分析（`AGENTS.md` §8）

针对 `Qwen3.8-Flash-Next`（`111.3 GB UD-Q4_K_XL` / `61.6 GB Q2_0`）及其同源混合架构家族（`Qwen3.5` GDN + `Gemma 4` PLE + 细粒度稀疏 MoE）在全场景六档硬件上的部署边界与实测/推算表现：

| 参考设备 | 硬件与内存规格 | `Qwen3.8-Flash-Next` 可行性与推荐形态 | 同家族可部署模型与吞吐（实测 / 折算） | 延迟（TTFT）与功耗特征 |
|---|---|---|---|---|
| **1. Blackwell 主机档**<br>**RTX 5090 (32GB)** / RTX PRO 6000 (98GB) | `sm_120` GDDR7 `1,792 GB/s` + PCIe Gen5 `56.5 GB/s` + `120 GiB` DDR5 | ✅ **主力目标档**：`111.3 GB UD-Q4_K_XL` 在 `32 GB` 5090 上零 `.pack` 稳跑 **`pp=33–35 / tg=16.5–17.1 tok/s`**（`Strata` 全局热缓存峰值 `92–127 tok/s`）；`61.6 GB Q2_0` 在 98GB 卡上全显存 **`pp512=1,133.5 / tg=85.0 tok/s`** | `Qwen3.6-35B Q8_0`（10 层卸载 `<31 GB` VRAM）：**`109.6 tok/s`**；`Inkling-2 + DSpark`：**`114.6 tok/s`** | `pp512` TTFT `4.4–15.1 s`（5090 混合卸载）/ `0.45 s`（全显存）；整卡 `320–575 W` |
| **2. Apple M4 开发主机**<br>（macOS，16GB 统一内存） | 10 核 CPU（NEON / `dotprod` / `i8mm` / `SME2`）+ 10 核 Metal GPU，`~102 GB/s` | ⚠️ `111 GB UD-Q4_K_XL` 超出 16GB 物理内存（仅可跑 `mmap` NVMe 实验验证，受 SSD 带宽限速 `<1.5 tok/s`）；`64 GB / 128 GB` M4 Max 可零拷贝统一内存全驻留 `Q2_0 / UD-Q4_K_XL` 达 **`35–65 tok/s`** | 16GB M4 真机实测：`Qwen3.5-0.8B` Metal **`129.0 tok/s`**、`Qwen3.5-2B` **`63.3 tok/s`**、`Gemma 4 E2B`（PLE）**`52.3 tok/s`** | 统一内存 `mlock` 零拷贝 TTFT `<0.4 s`（≤4B）；整机功耗仅 **`18–32 W`**（能效比极高） |
| **3. Google Pixel 8**<br>（Tensor G3，Android 16） | `1×X3 + 4×A715 + 4×A510`（`Isa::NeonI8mm`）+ Mali-G715 Vulkan，`7.39 GiB` LPDDR5X（`31.3 GB/s`） | ❌ 不可运行 111 GB `Qwen3.8`；✅ 原生流畅运行同构 GDN / PLE 端侧模型 **`Qwen3.5-0.8B / 2B`** 与 **`Gemma 4 E2B`** | 真机实测（`0x1f0`）：`Qwen3.5-0.8B` **`37.9–39.0 tok/s`**、`Qwen3.5-2B` **`11.0–13.1 tok/s`**（脏内存仅 `+41.4 MiB`）、`Gemma 4 E2B` **`pp512=121.9 / tg=14.6 tok/s`** | 300-tok TTFT `4.2–9.2 s`；被动散热连续十余轮仅温降 `18.7%`，整机功耗 **`~3.5–5.5 W`** |
| **4. Rockchip RK3588**<br>（Linux SBC，16GB / 32GB） | `4×A76 + 4×A55`（`NeonDotprod`）+ Mali-G610 MP4 Vulkan + PCIe 3.0 ×4 NVMe，`17–23 GB/s` | ⚠️ **32GB 高配板 + 高速 NVMe** 可通过按需 `mmap` 页缓存实验性运行 `61.6 GB Qwen3.8 Q2_0`（每 token 读 `~1.3 GB` 活跃权重，NVMe `3.2 GB/s` 理论上限 `~1.8–2.4 tok/s`）；主力推荐 **≤9B 稠密或 `Qwen3-30B-A3B Q2_0`（~11 GB 常驻内存）** | 推算（`taskset f0` 4×A76 + Mali Vulkan）：`Qwen3.5-0.8B` **`24–38 tok/s`**、`Qwen3.5-2B` **`10–15 tok/s`**、`30B-A3B Q2_0`（3B 激活）**`8–11 tok/s`** | NVMe 冷启动读模型 `<2 s`；整板功耗仅 **`6–10 W`**（7×24 边缘网关首选） |
| **5. Raspberry Pi 5**<br>（BCM2712，8GB / 16GB） | `4× Cortex-A76 @ 2.4 GHz`（`NeonDotprod`）+ VideoCore VII Vulkan，`~11.5 GB/s` LPDDR4X | ❌ 不可运行 `Qwen3.8`（PCIe 2.0 ×1 仅 `~450 MB/s` 且内存 `≤16 GB`）；✅ 面向 `edge` 档 **`Qwen3.5-0.8B / 2B`** 与裁剪版 **`Gemma 4 E2B`** | 推算：`SmolLM2-360M` **`35–45 tok/s`**、`Qwen3.5-0.8B` **`15–20 tok/s`**、`Qwen3.5-2B` **`6.5–8.5 tok/s`** | `Q4_0x4` + `Suffix` 投机使结构化任务有效解码再增 `1.3×`；整板功耗 **`5–8 W`** |
| **6. Pi 4B / Pi Zero 2W**<br>（`micro` 档，512MB–4GB） | `4×A53 / 4×A72`（纯 ARMv8.0 `NEON`，无 `dotprod`），Zero 2W 仅 **`512 MB`** 内存 | ❌ 严禁加载大模型；✅ 专跑 `tinymodel convert --prune-vocab` 裁剪后的 **`≤0.5B` `TQ2_0 / Q2_0 / Q4_0` 微模型**（`micro` 静态 ELF 仅 **`1.18–1.25 MiB`**） | Pixel 8 4×A510 顺序小核实测折算 Zero 2W：`SmolLM2-360M` **`8.3–9.8 tok/s`**（RSS `96–200 MiB << 350 MB`） | 16 行 T-MAC `vqtbl1q` 零乘法查表内核保障顺序小核低延迟，整板功耗 **`1.2–2.5 W`** |

---

## 7. 下一步高收益演进方向（瞄准 `RTX 5090 32GB` 追平 `Strata` 热吞吐）

本次同机实测已经精确量化了 `tinymodel --cuda` 在 `32 GB` 单卡跑 `111 GB` 512 专家模型上通往 `80–110 tok/s` 的两步最短路径：
1. **P0 — 全局跨层非均匀热专家 VRAM 预算分配**：将 `Qwen4ExpCudaRunner` 当前的“前 16 层全量 + 后 32 层零槽位”改为全 48 层统一按 `expert-profile.bin` 频次分配 `~8,000` 个 VRAM 专家槽，使全局 VRAM 命中率直接从 `~33%` 跃升至 **`85%–94%`**，单步 PCIe 流量压降 **`4×–6×`**。
2. **P1 — CPU `AVX2 / AVX-512` 线程池协同排空未命中专家**：复用 `tm-cpu` 已通过 `0-ULP` 校验的 `gemv_q4_k_q8_1` / `gemv_q5_1_q8_1` 线程池，在 GPU 计算 VRAM 命中专家与共享专家的同时，由 CPU 并行计算 DDR 锁页内存中的少量未命中专家并异步写回合并缓冲。
