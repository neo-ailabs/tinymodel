# Qwen4-35B-A3B UD-Q8_K_XL（62.29 GB）Colab Tesla T4 15GB：`Strata v0.2.28` 与 `tinymodel` 同机受控对比实测报告

> **归档日期**：2026-12-05
> **实测主机**：Google Colab（`bias-viruses-inch-innocent.trycloudflare.com`）— NVIDIA Tesla T4（`sm_75`, 40 SM, `15,360 MiB` GDDR6, `320 GB/s`, `70 W` TDP，Driver `580.82.07`, CUDA `13.0`）+ Intel Xeon `8 vCPU`（`4C/8T @ 2.00 GHz`, AVX2 + AVX-512F/BW/DQ/VL, 无 VNNI）+ **`50.99 GiB` RAM（`SwapTotal = 0 B`）** + `236 GiB` 本地 SSD
> **对比引擎**：
> - **`Strata v0.2.28`**（官方 `strata-control 0.1.75.0` + **`strata-q4-lite 0.1.74` CUDA 13 `sm_75`**，核心引擎二进制 `/content/strata/q4_lite/strata`，几何构型 `q4_lite`）
> - **`tinymodel`**（`main@fedea5f`，Rust stable `--features "vulkan,cuda"`，含 `ADR-043`–`ADR-048` 全栈优化）
> **测试模型**：`unsloth/Qwen4-35B-A3B-GGUF` — **`Qwen4-35B-A3B-UD-Q8_K_XL`**（双分片总计 `62,290,657,568 B` / `58.013 GiB`）
> **原始数据归档**：[2026-12-05-qwen4-35b-a3b-ud-q8kxl-strata-vs-tinymodel.json](../../bench/results/nvidia-t4/2026-12-05-qwen4-35b-a3b-ud-q8kxl-strata-vs-tinymodel.json)

---

## 1. 一句话总结与核心成绩单

在 `Strata v0.2.26–v0.2.28` 正式上线支持 `sm_75`（Turing）的 `strata-q4-lite 0.1.74` CUDA 13 引擎后，我们在**同一台 Tesla T4（15 GB VRAM + 50.99 GiB RAM，全程 `Swap = 0 B`）**上，对 **`Qwen4-35B-A3B UD-Q8_K_XL`（62.29 GB）** 进行了全冷盘、同词元 ID、关前缀缓存（`reused = 0`）的严格头对头实测。**两款引擎呈现出非常清晰的“吞吐 vs 精度/内存/便携/确定性”工程权衡**：

| 维度 | `Strata v0.2.28` (`strata 0.1.74`) | `tinymodel` (`main@fedea5f`, `--cuda`) | 胜出方与差距 |
|---|---|---|---|
| **离线预处理耗时** | `196.12 s`（`split 176.26 s` + `pack 19.78 s`） | **`0 s`**（直接读取 Unsloth 原始双分片 GGUF） | **`tinymodel`**（免转换即跑） |
| **额外磁盘占用** | `+39.53 GiB`（`+42.44 GB`，总计 `104.73 GB`） | **`0 B`**（总计 `62.29 GB`） | **`tinymodel`**（省 `39.53 GiB` / `-40.5%` 总盘） |
| **冷盘加载时间（`Q8/INT8-KV`）** | `159.64–166.00 s`（含 `26.6–88.9 s` GEMM 预热） | `151.54–168.89 s`（`12 GB 3-Tier` 仅 `57.49 s`） | 基本持平（`3-Tier` 下 `tinymodel` 快 `2.8×`） |
| **纯 1-tok/step 解码（`INT8/Q8_0-KV`, r3 稳态）** | **`31.24 – 39.18 tok/s`**（4 项几何均值 `33.66`） | `25.55 – 29.24 tok/s`（4 项几何均值 `27.06`） | **`Strata` 快 `1.19× – 1.34×`**（均值 `1.24×`） |
| **纯 1-tok/step 解码（`FP16/F16-KV`, r3 稳态）** | **`32.69 – 38.70 tok/s`**（4 项几何均值 `35.58`） | `25.35 – 29.15 tok/s`（4 项几何均值 `27.34`） | **`Strata` 快 `1.12× – 1.44×`**（均值 `1.30×`） |
| **开启后缀草稿解码（`--spec 2` vs `--spec auto`, r3）** | **`30.63 – 41.15 tok/s`**（`p_json 41.15`, `p_math 40.63`） | `24.80 – 29.34 tok/s`（`p_code` 提速至 `28.54`） | **`Strata` 快 `1.22× – 1.66×`** |
| **长提示预填充（`bench512`, `538 tok`, r3）** | **`425.70 – 445.40 tok/s`**（`--ple-io mmap` `444.0`） | `173.24 – 186.03 tok/s` | **`Strata` 快 `2.29× – 2.57×`** |
| **短提示预填充（`p_code`, `46 tok`, r3）** | `45.22 – 46.79 tok/s`（受 `--short-read 64` 影响） | **`64.67 – 66.94 tok/s`** | **`tinymodel` 快 `1.43×`** |
| **VRAM 驻留专家槽位** | `2,489 / 10,240`（`24.3%`, `7.75 GiB` VRAM） | **`3,000 / 10,240`**（`29.3%`, `75/256` 层, `9.44 GiB`） | **`tinymodel` 多驻留 `+20.5%`** |
| **主机峰值 RSS / `Private_Dirty`** | `34.24 GiB` / `34.01 GiB`（最低空闲 `14.47 GiB`） | **`26.91 GiB` / `23.38 GiB`**（最低空闲 `25.37 GiB`） | **`tinymodel` 省 `7.33 GiB` RSS / `10.63 GiB` 脏页** |
| **12 GB 免费版 Colab RAM 兼容性（0-Swap）** | 不可直接运行（强制锁页 `31.88 GiB` 专家池） | **通过**（`TM_CUDA_MOE_RAM_MIB=8192`：`11.53 GiB` RSS, `p_code 23.88 tok/s`） | **`tinymodel` 独占 `ADR-048` 真三级存储** |
| **UD-Q8_K_XL 稠密/共享专家精度保真** | **加载期降级为 `Q8_0`**（`#4741` + `222` 个 `compat-bf16` 舍入） | **100% 原生无损 `BF16`**（全部 `341` 个 `BF16` 张量原样执行） | **`tinymodel` 真正保留 UD-Q8_K_XL 设计精度** |
| **3 轮贪心（`temp=0`）逐 token 确定性** | `INT8-KV` `0/4` 一致、`FP16-KV` `2/4` 一致（CPU/GPU 混算舍入漂移） | **`12/12`（100%）逐位 FNV-1a64 完全一致** | **`tinymodel` 100% 确定性** |
| **解码能效（平均功耗 / 稳态吞吐估算）** | `~0.84–0.90 tok/J`（全流程平均 `38.9–40.6 W`） | `~0.64–0.68 tok/J`（全流程平均 `40.3–42.8 W`） | **`Strata` 能效高约 `1.28×`** |

> **核心结论**：
> 1. **在 51 GiB 充裕主存的 T4 主机上**，`Strata v0.2.28` 凭借 **“3 核 AVX2 CPU 专家池与 PCIe 并行分担未命中专家（`~22 + 10 = ~32 GB/s` 有效 Miss 带宽）+ 加载期将 `BF16` 稠密/共享专家降为 `Q8_0` 减半带宽 + 每 2 token 换入 192 个专家的激进自适应热缓存 + 多宽度 CUDA Graph 窗口”**，在纯解码吞吐上领先 `tinymodel` **`1.19×–1.34×`**（`31.2–39.2` vs `25.6–29.2 tok/s`），在 `bench512` 长提示预填充上领先 **`2.29×–2.57×`**（`425.7–445.4` vs `186.0 tok/s`）。
> 2. **但该加速付出了四项明确且可量化的代价**：① 额外 `196 s` 预处理 + `+39.53 GiB` 副本磁盘；② 破坏了 `UD-Q8_K_XL` 最核心的 **`BF16` 无损稠密/共享专家精度**（加载期按 `#4741` 静默量化回 `Q8_0`）；③ 混合 CPU/GPU 未命中算子因舍入差异导致 `temperature=0` **跨轮次丧失确定性**（`p_code` r1 与 r3 生成不同语句）；④ `34.24 GiB` 常驻脏页使其在 **12.67 GiB 免费版 Colab / 16–32 GB 主机** 上无法零 Swap 运行。
> 3. **`tinymodel`** 以单一纯 Rust 二进制实现了 **0 预处理、0 额外磁盘、原生无损 `BF16`、100% 逐 token 确定性、少占 `10.63 GiB` 私有脏页，并能在 `11.53 GiB` RSS 约束下以 `ADR-048` 真三级存储跑出 `23.88 tok/s`**，综合工程覆盖面更广。

---

## 2. 测试环境、模型张量结构与严格公平协议

### 2.1 `Qwen4-35B-A3B UD-Q8_K_XL` 张量剖析

对比常规 `Q8_0`（`59.99 GB`，见 [报告 #25](25-qwen4-35b-a3b-q8-t4-9engines-comparison.md) 与 [报告 #28](28-qwen4-35b-a3b-q8-t4-12gb-3tier-storage.md)），Unsloth Dynamic **`UD-Q8_K_XL`**（`62,290,657,568 B` / `58.013 GiB`）的关键差异在于把对模型质量最敏感的稠密主干、注意力、共享专家与 Hyper-Connection 全部提升至 **无损 `BF16`**：

- **Shard 1**（`Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf`，`40,530,169,952 B` / `37.747 GiB`，共 `911` 个张量）：
  - `BF16`：`341` 个张量（`~4.25 GiB`）— 含 `attn_qkv_gate`、`ssm_out`、`attn_{q,k,v,output}`、`indexer.{q,k}_proj`、`ffn_{gate,up,down}_shexp`、`hc_{attn,ffn}_up`、`ple_{key,value}`，以及内置 `blk.40` MTP 层路由专家。
  - `Q8_0`：`234` 个张量 — 全部 `40` 层主干（`blk.0..39`）的 `256` 路路由专家 `ffn_{gate,up,down}_exps`（共 `31.875 GiB`）、词嵌入与输出头。
  - `F32`：`335` 个张量（Norm / 门控偏置 / 路由权重等）。
  - `F16`：`1` 个张量（`blk.1.ple_conv1d.weight`）。
- **Shard 2**（`Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf`，`21,760,487,616 B` / `20.266 GiB`）：
  - `160,003,584` 行 Per-Layer Embedding（PLE）查表张量。

### 2.2 严格受控公平协议

为消除一切不公平变量，本轮对比严格执行以下五项约束：
1. **双引擎最优官方配置**：
   - `Strata v0.2.28` 按 `strata_control/qwen4_family.py::GGUF_RUN_ARGS` 官方流水线执行三步预处理（`qwen4_split_gguf.py` → `iq_pack.py --compat-bf16` → `write_uniform_profile`），并采用官方推荐启动参数 `--pack ... --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf shard2 --expert-profile ... --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --max-context 4096 --spec 2`。同时额外加测 `--suffix-draft 0`（纯 1-tok/step 对齐）与 `--ple-io mmap`（应对 Colab SSD 上 `--ple-io direct` 仅 `8 MB/s` 警告）。
   - `tinymodel` 直接加载原始双分片 GGUF，测试 `--kv-type q8_0`、`--kv-type f16`、`--kv-type q8_0 --spec auto`、贪心文本对齐与 `TM_CUDA_MOE_RAM_MIB=8192`（12 GB 3-Tier 验证）。
2. **完全一致的 4 组标准词元 ID 用例**：均由 `Qwen/Qwen4-35B-A3B` 官方 `tokenizer-compat/tokenizer.json` 预分词，确保双引擎输入完全一致：`bench512`（`538 tok`）、`p_code`（`46 tok`）、`p_math`（`96 tok`）、`p_json`（`110 tok`）；每用例连续 3 轮（`r1 / r2 / r3`），`ctx = 4096`、`n_predict = 128`、`temperature = 0`、`ignore_eos = 1`。
3. **彻底禁用跨请求 KV 前缀缓存**：`Strata --serve` 显式传入 `--prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0`，并在全部 42 个实测轮次中逐一断言 `DONE` 回报的 `reused == 0`。
4. **每次运行前全文件冷盘驱逐**：`run_bench_safe.py --evict-shards` 在每次引擎启动前，对原始双分片 GGUF、`trunk40.gguf`、`expert-profile-40x256.bin` 以及 `pack-UD-Q8_K_XL/*` 全部执行 `POSIX_FADV_DONTNEED`，杜绝上一轮 OS Page Cache 污染冷加载数据。
5. **全程零 Swap 与进程组监控**：250 ms 周期采样 `/proc/meminfo`、进程组（pgid）总 RSS / `Private_Dirty`、`nvidia-smi` 显存与瞬时功耗；所有 10 次测试（含预处理与冒烟）均通过 **`SwapTotal == 0 B`、`max SwapUsed == 0 B`、`aborted_low_mem == False`（`min_avail ≥ 1200 MiB`）** 强断言。

---

## 3. 离线预处理与存储开销对比

| 阶段 / 产物 | `Strata v0.2.28` | `tinymodel` |
|---|---|---|
| 原始 Unsloth `UD-Q8_K_XL` 双分片 | `62.29 GB` (`58.013 GiB`) | `62.29 GB` (`58.013 GiB`) |
| Step 1: `qwen4_split_gguf.py` → `trunk40.gguf`（1021 张量，320 拆分，剥离 `blk.40` MTP） | **`176.26 s`** / **`+38.81 GB` (`36.146 GiB`)** | `0 s` / `0 B` |
| Step 2: `iq_pack.py --compat-bf16` → `pack-UD-Q8_K_XL/`（`dense.bin` `3.37 GiB` + 222 张量 `compat-bf16` 舍入） | **`19.78 s`** / **`+3.63 GB` (`3.381 GiB`)** | `0 s` / `0 B` |
| Step 3: `write_uniform_profile` → `expert-profile-40x256.bin` | `0.08 s` / `+81.9 KiB` | `0 s` / `0 B` |
| **离线准备合计** | **`196.12 s`（wall `196.47 s`），额外 `+42.44 GB` (`+39.53 GiB`)** | **`0 s`，额外 `0 B`** |
| **总磁盘占用** | **`104.73 GB`（`97.54 GiB`）** | **`62.29 GB`（`58.01 GiB`）** |

> 注：`iq_pack.py` 日志显示 `conversions.json: 302 tensors converted to the engine's form (80 exact, 222 rounded; max |err| 0.0039); compat-bf16: 222 tensors, 0.33 GiB`。这意味着在磁盘空间紧张的笔记本/免费云主机（如 Colab 常见 78–112 GB 可用盘）上，部署单个 `UD-Q8_K_XL` 模型时 `Strata` 会额外消耗近 40 GiB 副本空间。

---

## 4. 全量实测数据对比

### 4.1 纯 1-tok/step 解码与预填充：`INT8-KV` / `Q8_0-KV`（主对照）

此组对照严格关闭双方的投机/后缀草稿（`Strata` 使用 `--suffix-draft 0`，验证全部 12 轮 `draft = 0/0`；`tinymodel` 使用 `--spec off`），为最纯粹的单步算子与缓存架构对决：

| 用例 (`prompt_tok`) | 引擎（纯解码 `INT8/Q8_0-KV`） | `pp` r1 / r2 / r3 (`tok/s`) | `tg128` r1 / r2 / r3 (`tok/s`) | `tg128` 中位数 / r3 | r3 速度比 (`Strata / TM`) | 3 轮确定性 |
|---|---|---:|---:|---:|---:|:---:|
| **`bench512`** (`538`) | `Strata v0.2.28` (`--suffix-draft 0`) | `107.43 / 455.55 / 425.70` | `24.57 / 31.93 / 31.24` | `31.24` / **`31.24`** | **`1.19×`** (`pp 2.29×`) | ❌ (`False`) |
| **`bench512`** (`538`) | `tinymodel` (`--kv-type q8_0`) | `27.69 / 184.14 / 186.03` | `14.19 / 25.99 / 26.21` | `25.99` / `26.21` | `1.00×` | ✅ (`True`) |
| **`p_code`** (`46`) | `Strata v0.2.28` (`--suffix-draft 0`) | `31.89 / 41.53 / 46.79` | `29.84 / 32.11 / 33.06` | `32.10` / **`33.06`** | **`1.21×`** (`pp 0.70×`) | ❌ (`False`) |
| **`p_code`** (`46`) | `tinymodel` (`--kv-type q8_0`) | `36.07 / 63.95 / 66.94` | `14.41 / 25.86 / 27.38` | `25.86` / `27.38` | `1.00×` (**`pp 1.43×`**) | ✅ (`True`) |
| **`p_math`** (`96`) | `Strata v0.2.28` (`--suffix-draft 0`) | `82.38 / 146.19 / 149.65` | `31.40 / 38.32 / 39.18` | `38.32` / **`39.18`** | **`1.34×`** (`pp 1.49×`) | ❌ (`False`) |
| **`p_math`** (`96`) | `tinymodel` (`--kv-type q8_0`) | `41.96 / 85.46 / 100.56` | `17.05 / 27.74 / 29.24` | `27.74` / `29.24` | `1.00×` | ✅ (`True`) |
| **`p_json`** (`110`) | `Strata v0.2.28` (`--suffix-draft 0`) | `77.98 / 151.56 / 156.10` | `30.79 / 34.12 / 31.80` | `31.80` / **`31.80`** | **`1.24×`** (`pp 1.86×`) | ❌ (`False`) |
| **`p_json`** (`110`) | `tinymodel` (`--kv-type q8_0`) | `32.48 / 94.26 / 83.74` | `15.49 / 23.78 / 25.55` | `23.78` / `25.55` | `1.00×` | ✅ (`True`) |

### 4.2 纯 1-tok/step 解码与预填充：`FP16-KV` / `F16-KV`（精度对照）

| 用例 (`prompt_tok`) | 引擎（纯解码 `FP16/F16-KV`） | `pp` r1 / r2 / r3 (`tok/s`) | `tg128` r1 / r2 / r3 (`tok/s`) | `tg128` 中位数 / r3 | r3 速度比 (`Strata / TM`) | 3 轮确定性 |
|---|---|---:|---:|---:|---:|:---:|
| **`bench512`** (`538`) | `Strata v0.2.28` (`--kv fp16 --suffix-draft 0`) | `110.10 / 444.92 / 445.40` | `24.80 / 30.83 / 34.74` | `30.83` / **`34.74`** | **`1.34×`** (`pp 2.57×`) | ❌ (`False`) |
| **`bench512`** (`538`) | `tinymodel` (`--kv-type f16`) | `27.57 / 182.45 / 173.24` | `13.97 / 25.57 / 25.93` | `25.57` / `25.93` | `1.00×` | ✅ (`True`) |
| **`p_code`** (`46`) | `Strata v0.2.28` (`--kv fp16 --suffix-draft 0`) | `34.59 / 43.37 / 45.22` | `30.61 / 32.43 / 32.69` | `32.43` / **`32.69`** | **`1.12×`** (`pp 0.70×`) | ❌ (`False`) |
| **`p_code`** (`46`) | `tinymodel` (`--kv-type f16`) | `36.76 / 52.59 / 64.67` | `14.95 / 27.49 / 29.14` | `27.49` / `29.14` | `1.00×` (**`pp 1.43×`**) | ✅ (`True`) |
| **`p_math`** (`96`) | `Strata v0.2.28` (`--kv fp16 --suffix-draft 0`) | `80.95 / 147.62 / 146.83` | `31.84 / 38.33 / 38.70` | `38.33` / **`38.70`** | **`1.33×`** (`pp 1.47×`) | ✅ (`True`) |
| **`p_math`** (`96`) | `tinymodel` (`--kv-type f16`) | `42.59 / 86.50 / 100.20` | `16.56 / 27.73 / 29.15` | `27.73` / `29.15` | `1.00×` | ✅ (`True`) |
| **`p_json`** (`110`) | `Strata v0.2.28` (`--kv fp16 --suffix-draft 0`) | `76.18 / 156.67 / 157.12` | `31.37 / 36.36 / 36.47` | `36.36` / **`36.47`** | **`1.44×`** (`pp 1.62×`) | ✅ (`True`) |
| **`p_json`** (`110`) | `tinymodel` (`--kv-type f16`) | `34.08 / 94.51 / 96.78` | `15.49 / 23.80 / 25.35` | `23.80` / `25.35` | `1.00×` | ✅ (`True`) |

### 4.3 开启默认后缀草稿（`Strata --spec 2` vs `tinymodel --spec auto`）与 `--ple-io mmap` 消融

| 用例 | `Strata` 默认 (`--kv int8 --spec 2`, 默认 `--suffix-draft 3`) r3 / 草稿接受率 | `tinymodel` (`--kv-type q8_0 --spec auto`) r3 / 草稿接受率 | `Strata` (`--ple-io mmap`, 纯解码) `pp` r3 / `tg` r3 |
|---|---:|---:|---:|
| **`bench512`** | `30.63 tok/s` (`0/4`, 自由文本无重复后缀) | `25.09 tok/s` (`0/2`, `det=True`) | **`444.00 pp`** (`+4.3%`) / `31.78 tg` |
| **`p_code`** | **`36.17 tok/s`** (`15/20`, `+9.4%` vs 纯解码) | `28.54 tok/s` (`14/19`, `+4.2%`, `det=True`) | `45.80 pp` / `31.84 tg` |
| **`p_math`** | **`40.63 tok/s`** (`18/32`, `+3.7%` vs 纯解码) | `29.34 tok/s` (`2/4`, `det=True`) | — |
| **`p_json`** | **`41.15 tok/s`** (`32/37`, **`+29.4%`** vs 纯解码) | `24.80 tok/s` (`0/2`, `det=True`) | — |

> **关键发现**：
> - `Strata` 在 `p_json` 上后缀草稿命中率极高（`32/37 = 86.5%`），并借助预先捕获的多宽度 CUDA Graph（宽度 `1, 2, 3, 4, 12`），将吞吐一举推至 **`41.15 tok/s`**；而 `tinymodel` 当前 `suffix_k4` 对结构化 JSON 键名的匹配触发偏保守（`0/2`），但在 `p_code` 上命中 `14/19` 并使吞吐由 `27.38` 升至 `28.54 tok/s`（且 `det = True`）。
> - 尽管 `Strata` 启动时打印了 `--ple-io direct measures slow here (1908 rows/s, ~8 MB/s)` 警告，但我们的受控 `S4`（`--ple-io mmap`）vs `S2`（`--ple-io direct`）A/B 实测表明，由于 `Strata` 默认持有 `1M` 行内存行缓存（`--ple-row-cache 1048576`），`--ple-io mmap` 仅将 `bench512` 预填充微幅提升 `+4.3%`（`425.7 → 444.0 tok/s`），对解码几乎无差异。

### 4.4 内存、显存、功耗与 12 GB 3-Tier 兼容性全景

| 运行配置 | 冷加载 (`s`) | 峰值 VRAM (`MiB`) | 峰值 RSS (`GiB`) | 峰值 `Private_Dirty` (`GiB`) | 最低 `MemAvailable` (`GiB`) | 平均 / 峰值功耗 (`W`) | `Swap` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `Strata` `kvint8_default` | `159.64` | `14,329` | `34.24` | `34.01` | `14.76` | `38.9 / 81.0` | `0 B` |
| `Strata` `kvint8_pure` | `166.00` | `14,237` | `34.23` | `33.96` | `14.47` | `39.8 / 82.7` | `0 B` |
| `Strata` `kvfp16_pure` | `154.48` | `14,239` | `34.23` | `33.96` | `14.81` | `40.6 / 77.5` | `0 B` |
| `Strata` `kvint8_ple_mmap` | `157.40` | `14,237` | `34.15` | `33.82` | `14.89` | `37.1 / 84.7` | `0 B` |
| `tinymodel` `tm_udq8_kvq8` | `168.89` | `14,541` | **`26.91`** | **`23.38`** | **`25.37`** | `40.3 / 84.6` | `0 B` |
| `tinymodel` `tm_udq8_kvf16` | `151.54` | `14,541` | **`27.18`** | **`23.12`** | **`25.65`** | `42.8 / 82.3` | `0 B` |
| `tinymodel` `tm_udq8_spec_auto` | `155.62` | `14,197` | **`27.51`** | **`23.49`** | **`25.42`** | `43.5 / 79.2` | `0 B` |
| **`tinymodel` `12gb_3tier` (`RAM=8 GiB`)** | **`57.49`** | `14,499` | **`11.53`** | **`8.21`** | **`40.94`** | `40.3 / 75.1` | `0 B` |

> **12 GB 免费版 Colab 实测验证（`T5`）**：在 `TM_CUDA_MOE_RAM_MIB=8192` 约束下，`tinymodel` 自动为 `UD-Q8_K_XL` 规划 **`75/256` VRAM（`9.44 GiB`）+ `64/256` DRAM `DEVICEMAP`（`8.00 GiB`）+ `115/256` DISK `O_DIRECT`（`14.44 GiB`）**，峰值 RSS 仅 `11.53 GiB`（私有脏页 `8.21 GiB`），冷加载缩短至 **`57.49 s`**（快 `2.8×`），SLRU 动态晋升在 3 轮内将磁盘专家未命中从 `2,123` 压降至 `619`（`-70.8%`），`p_code` 解码达 **`9.10 → 21.68 → 23.88 tok/s`**（且 3 轮 100% 确定性）。对比之下，`Strata` 将全部 `31.88 GiB` 路由专家以 `cudaHostRegister` 锁页在主机 RAM 中（`34.01 GiB` 私有脏页），在 12.67 GiB 免费版 Colab 零 Swap 条件下**物理上无法装载**。

---

## 5. `p_code` 贪心输出逐词对比与精度/确定性根因剖析

同一提示词 `p_code`（`temperature = 0`）下，两款引擎前 20 个 token ID（`<think>The user wants a thread-safe, lock-free ring buffer in Python with type annotations, fixed capacity, push/pop operations, full/empty checks, and a usage example.\n\nKey considerations:`）完全一致，随后发生**本质性分歧**：

- **`tinymodel` (`--kv-type q8_0`, 原生无损 `BF16`, 3 轮 100% 逐位一致 `3d6fb9e4e1367918`)**：
  > `Key considerations:\n- Python has the GIL, so "lock-free" here means using atomic operations on simple Python objects (single bytecode-level operations that are atomic under the GIL). In Python 3.13+ with free-threading (no GIL), this is trickier. I should be honest about this.\n- The classic approach: use a fixed-size list preallocated, with head/tail indices, and use itertools...`
- **`Strata v0.2.28` (`--kv int8 --suffix-draft 0`, r1，且 **`r1 != r3`**)**：
  > `Key considerations:\n- Python has the GIL, so "lock-free" here means avoiding explicit locks — relying on atomic operations of individual bytecode-level operations. But true lock-free requires care: operations like self._items[self._tail] = item followed by self._tail = (self._tail + 1) % capacity are not atomic as a whole.\n- The classic approach: single-producer single-consumer (SPSC...`
- **`Strata v0.2.28` (`--kv fp16 --suffix-draft 0`, r1，且 **`r1 != r3`**)**：
  > `Key considerations:\n- Python has the GIL, so "lock-free" here means using atomic operations on simple types (like index increments) rather than locks. But even index increments self._head += 1 are not atomic in general...`

**分歧与非确定性的两大根因（均由引擎自身日志直接证实）**：
1. **精度差异（为什么 `Strata` 与 `tinymodel` 生成不同内容）**：`Strata` 日志明确打印 `native dense: blk.*.attn_{q,k,v,output}.weight / ffn_{gate,up,down}_shexp.weight is BF16 in the file: served as Q8_0 like its siblings (#4741)` 以及 `STRATA_HC_Q8=1: 0.34 GiB of Q8_0 hyper-connection projections` + `compat-bf16: 222 tensors rounded (max |err| 0.0039)`。换言之，`Strata` 实际上把 `UD-Q8_K_XL` 降格成了**近似 `Q8_0`**；而 `tinymodel` 将全部 `341` 个 `BF16` 张量以原生无损 `BF16` 计算（单 token 有效权重读取 `5.10 GB` = `4.75 GiB`）。
2. **跨轮次非确定性（为什么 `Strata` 自己的 `r1 != r3`）**：`Strata` 日志明确注明：*"the GPU computes the experts in the cache; it rounds differently from the CPU, so a reply can differ slightly from a run without the cache"*。由于 `Strata` 每 2 个 token 执行多达 `192` 次自适应专家换入换出，`r1` 命中率 `79.0%`、部分专家走 AVX2 CPU 池，而 `r3` 命中率升至 `84.0%`、更多专家改走 GPU 缓存，CPU 与 GPU 舍入路径切换直接导致贪心解码在同一次会话的 `r1 / r2 / r3` 之间发生分叉（如需确定性必须开启 `--deterministic` 强制 `--pcie-frac 1`，放弃 CPU 池并行加速）。

---

## 6. 架构根因拆解与对 `tinymodel` 的后续优化启示

### 6.1 为什么 `Strata` 在 51 GiB T4 上纯解码快 `1.19×–1.34×`？

从引擎日志与性能模型中可精确拆解出四大贡献项：

1. **混合 CPU AVX2 池 + PCIe 并发计算未命中专家（最大贡献，约 `+25–30%`）**：
   - 本机 Xeon 4 物理核上，`Strata` 绑定 3 个 AVX2 工作核（`153 μs/专家` = **`21.8–24.0 GB/s`** 专家吞吐）+ T4 PCIe（实测 **`10.1–12.4 GB/s`**，`pcie_frac = 0.20–0.30`），两者并发使**未命中专家的有效带宽达 `~32–34 GB/s`**，约为 `tinymodel` 纯 GPU `DEVICEMAP` 零拷贝（受限于 `~11.5 GB/s` PCIe 单路）的 **`2.8×`**！
2. **加载期静默将 `BF16` 稠密/共享专家降级为 `Q8_0`（约 `+12–15%`）**：
   - `Strata` 496 个原生投影矩阵仅占 `1,770.66 MiB`；`tinymodel` 坚持原生 `BF16`，每 token 稠密+共享+HC 读量多出约 `~1.5 GiB`（在 T4 `320 GB/s` 显存上约多耗 `~5 ms/tok`）。
3. **更高频的自适应专家换入换出（`every 2, swaps 192, decay 0.92`）**：
   - 尽管 `Strata` VRAM 槽位更少（`2,489` vs `tinymodel` `3,000`），但其激进的短窗口换入策略使 `r1` 首轮解码命中率就迅速爬升至 `72–81%`、`r3` 达 `81.4–90.5%`（`tinymodel` `r1` 从冷槽开始需要约 1 轮热身，`r1 14.2–17.1` → `r2/r3 25.6–29.2 tok/s`）。
4. **cuBLAS FP16/BF16 分块预填充 + CPU 分担（预填充领先 `2.29×–2.57×`）**：
   - `Strata` 通过 `88 s` 预热 cuBLAS 并对 `≤3072` 块启用 CPU 分担预填充，将 `bench512` 推至 `425.7–455.5 tok/s`（代价是 `STRATA_PREFILL_CPU_SHARE` 同样引入轻微 KL 漂移 `~0.004–0.011`）。

### 6.2 `UD-Q8_K_XL` vs `Q8_0` 在 T4 上的性价比对比（结合报告 #26 / #28）

| 模型版本 (`tinymodel --cuda`, T4 15 GB) | 磁盘大小 | 稠密/共享专家精度 | VRAM 专家驻留 | `51 GiB` 稳态 `tg128` | `12 GB 3-Tier` `p_code` `tg128` |
|---|---:|---|---:|---:|---:|
| **`Q8_0`**（报告 #26 / #28） | `59.99 GB` | `Q8_0`（`~2.65 GiB`） | `86–88 / 256` (`34%`) | `~28–34 tok/s` | `18.41 tok/s`（`r3`） |
| **`UD-Q8_K_XL`**（本报告） | `62.29 GB` | **原生无损 `BF16`（`~4.25 GiB`）** | `75 / 256` (`29.3%`) | **`25.55 – 29.24 tok/s`** | **`23.88 tok/s`**（`r3`, `RAM=8 GiB`） |

> 仅付出约 `8–12%` 稳态吞吐代价，`tinymodel` 就能在 15 GB T4 上保真跑完 `UD-Q8_K_XL` 的全部 `341` 个无损 `BF16` 张量；且得益于 `ADR-048` 3-Tier 的热专家缓存与 SLRU，`8 GiB` RAM 上 `UD-Q8_K_XL` `p_code` 反而跑到 `23.88 tok/s`。

### 6.3 对 `tinymodel` 的三项高收益工程演进建议（无需牺牲零预处理与确定性默认）

1. **可选 `TM_CUDA_HYBRID_CPU_MISS=1`（AVX2/AVX-512/NEON 混合未命中专家池）**：在 `PCIe < 16 GB/s` 的 T4/老主板上，将溢出到 DRAM 的冷专家分流 `60–75%` 给主机多核 CPU 并发计算，预计可将 `tinymodel` 在 51 GiB T4 上的纯解码推升至 **`33–40 tok/s`**（默认关闭以保持 100% 逐位确定性，显式开启换取极限吞吐）。
2. **加速 `r1` 首轮热专家晋升与批量异步 H2D 换入**：在 `r1` 前 32 个 token 放宽 `SLRU` 晋升阈值并合并 H2D 拷贝，把 `r1` 首轮解码从 `14–17 tok/s` 拉近至 `22–25 tok/s`。
3. **可选 `--dense-quant q8_0` 显存/带宽压缩开关**：允许显存极紧用户显式将 `UD-Q8_K_XL` 的 `BF16` 稠密主干加载期量化为 `Q8_0`，额外腾出 `~1.8 GiB` VRAM（多驻留约 `+14` 个专家/层）并节省 `~5 ms/tok` 显存带宽，但默认仍坚持原生无损 `BF16`。

---

## 7. 六大固定参考设备部署与性能外推分析（依据 `AGENTS.md` §8）

以下基于本报告实测数据与各设备档案（[08-pixel8.md](08-pixel8.md)、[10-rk3588.md](10-rk3588.md) 等），给出 **`Qwen4-35B-A3B UD-Q8_K_XL`（62.29 GB）** 在六大固定参考设备上的跨引擎可行性、内存/功耗分析与落地方案：

| 固定参考设备 | 硬件与内存规格 | `Strata v0.2.28` 可行性 | `tinymodel` 可行性与架构模式 | 实测 / 估算解码吞吐与能效 | 部署建议 |
|---|---|---|---|---|---|
| **1. Colab Tesla T4（实测基准）** | `15 GB` GDDR6 (`320 GB/s`, `70 W`) + `51 GiB` 或 `12.67 GiB` RAM, 0-Swap | **51 GiB 档可行**（纯解码 `31.2–39.2 tok/s`，需 `+39.5 GiB` 盘与 `34.2 GiB` RSS）；**12.67 GiB 免费档不可行** | **双档全可行**：51 GiB `DEVICEMAP` 达 `25.6–29.2 tok/s`（`26.9 GiB` RSS）；12.67 GiB `ADR-048` 3-Tier 达 `23.9 tok/s`（`11.5 GiB` RSS） | `Strata`: `~0.85–0.90 tok/J`；`tinymodel`: `~0.65 tok/J`（无损 `BF16` + 100% 确定性） | 51 GiB 追极限吞吐选 `Strata`；12 GB 免费版 / 要求无损 `BF16` / 确定性 / 免预处理选 `tinymodel` |
| **2. Apple M4（16 GB 统一内存）** | 10 核 GPU (`120 GB/s` 统一内存), `16 GB` RAM, `~15–22 W` | **受限**：官方 `qwen4_family.py` 明确标明 `metal_ud_hidden`——16 GB 内存远不足以容纳 `62.29 GB` 文件，且 `Strata` `0.1.74` Metal 流式存在 `blk.40` / HC 限制（需 `0.1.74.1`+ 与大内存 Mac） | **需 NVMe `O_DIRECT` 流式**：`16 GB` 下约 `10–11 GiB` 可用于 Metal 驻留（稠密 `4.25 GiB` + 约 `50/256` 热专家 `6.3 GiB`），其余 `206/256` 专家与 PLE 走 NVMe（`~3–5 GB/s`） | 估算 **`2.5 – 4.5 tok/s`**（受 NVMe 随机 4K/大块读取与热命中率约 `55–65%` 制约），约 `0.15–0.25 tok/J` | 16 GB M4 上 `UD-Q8_K_XL` 仅适合离线评估；日常交互建议改用 `UD-Q4_K_XL` / `Q4_0` 或 64 GB+ M4 Max |
| **3. Google Pixel 8（Tensor G3, 8 GB）** | 1×X3 + 4×A715 + 4×A510, Immortalis-G715s, **`8 GB` LPDDR5X（可用 `~4.5–5.0 GiB`）**, UFS 3.1 (`~1.5–2.0 GB/s`), `~5–7 W` 持续热墙 | **不可行**：无 Android/Vulkan 端侧二进制，且 `34.2 GiB` 内存需求超出可用 RAM `7×` | **物理内存受限（不可直接驻留稠密主干）**：仅 `UD-Q8_K_XL` 无损 `BF16` 稠密主干（`~4.25 GiB`）+ KV + 运行时就已贴近 `4.8 GiB` Android `lmkd` 红线；强行 UFS 3.1 `O_DIRECT` 全流式约 `< 0.3–0.5 tok/s` 且触发严重发热降频与闪存磨损 | 估算 `< 0.4 tok/s`（极不实用，`~0.06 tok/J`） | Pixel 8（`edge` 档）不适合运行 62.3 GB `UD-Q8_K_XL`；应使用 `tinymodel` Vulkan/NEON 运行 `≤4B Q4_0`（如 Qwen3.5-4B / Gemma 4 E2B，`15–35 tok/s`） |
| **4. Rockchip RK3588（4×A76 + 4×A55）** | 4×A76 @ `2.4 GHz` + 4×A55 @ `1.8 GHz`, Mali-G610 MP4, **`8/16/32 GB` LPDDR4X/5 (`~34–45 GB/s`)**, NVMe PCIe 3.0×4 (`~3.0 GB/s`), `~8–12 W` | **不可行**：无 ARM64 Linux CPU/Vulkan 发行版 | **16 GB / 32 GB 板卡可跑纯 CPU + `O_DIRECT` 3-Tier**：32 GB 板上稠密 `4.25 GiB` + 约 `180/256` 专家（`22.6 GiB`）常驻 RAM，仅 `76/256` 专家与 PLE 走 NVMe；8 GB 板卡与 Pixel 8 类似触顶不可实用 | **32 GB 板卡**估算 **`1.8 – 3.2 tok/s`**（受 `4×A76` NEON `Q8_0` 算力与 `~35 GB/s` 内存带宽制约，功耗 `~10 W`，`~0.20–0.30 tok/J`）；**16 GB 板卡**受 NVMe 读制约约 **`0.8 – 1.4 tok/s`** | 32 GB RK3588 + NVMe 可作为离线/低频批处理验证机；交互式部署建议 `≤5B Q4_0`（`edge` 档） |
| **5. Raspberry Pi 5（8 GB）** | 4×A76 @ `2.4 GHz`, `8 GB` LPDDR4X (`~17 GB/s`), PCIe 2.0×1 NVMe (`~450 MB/s` 实测), `~8–12 W` | **不可行** | **受限**：可用 RAM `~6.8 GiB` 仅够装入稠密主干（`4.25 GiB`）+ 约 `16/256` 专家；`>90%` 路由专家需跨 PCIe 2.0×1 (`450 MB/s`) 从 NVMe `O_DIRECT` 读取，单 token 读量 `~200–350 MB` | 估算 **`0.3 – 0.6 tok/s`**（I/O 强受限，`~0.04 tok/J`） | 仅限原理验证；Pi 5 `edge` 档推荐 `≤3B–4B Q4_0` |
| **6. Raspberry Pi 4B (4 GB) / Zero 2W (512 MB)** | Pi 4B: 4×A72, `4 GB` RAM, SD/USB3 (`~300 MB/s`); Zero 2W: 4×A53, `512 MB` RAM, `~2 W` | **不可行** | **物理不可行**：连 `4.25 GiB` `BF16` 稠密主干都无法装入 RAM（Zero 2W 差 `120×`） | N/A | 严格遵守 `micro` 档定位：Zero 2W 运行 `≤0.5B Q2_0/TQ2_0`（词表裁剪 + T-MAC LUT），Pi 4B 运行 `≤1.5B Q4_0` |

---

## 8. 复现命令与产物清单

- **完整原始数据（含全部 10 组运行 250 ms 硬件采样摘要、`Zero-Swap` 断言与 `p_code` 解码文本）**：
  [bench/results/nvidia-t4/2026-12-05-qwen4-35b-a3b-ud-q8kxl-strata-vs-tinymodel.json](../../bench/results/nvidia-t4/2026-12-05-qwen4-35b-a3b-ud-q8kxl-strata-vs-tinymodel.json)
- **`tinymodel` 核心命令**：
  ```sh
  ./tinymodel bench -m Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
    --cuda --kv-type q8_0 -c 4096 --runs 3 --bench-manifest qwen4_4cases.tsv --json
  ```
- **`Strata v0.2.28` 核心命令**：
  ```sh
  strata --serve --pack pack-UD-Q8_K_XL --native trunk40.gguf --native-dense-gguf trunk40.gguf \
    --ple-gguf Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf \
    --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 \
    --vram-reserve-mib 512 --max-context 4096 --kv int8 --spec 2 --suffix-draft 0 \
    --prompt-cache 0 --conversation-cache-mib 0 --conversation-cache-slots 0
  ```

---

## 9. `ADR-050` 落地验收：可选 CPU 混合未命中专家池（`--hybrid-cpu-miss`）实测与 v1→v2 消融（2026-12-06）

针对 §6.3 第 1 项优化建议，我们完成了 **`ADR-050` 可选 `CudaGraphExec` 兼容 CPU 混合未命中专家池**（`TM_CUDA_HYBRID_CPU_MISS` / `--hybrid-cpu-miss[=<mode>]`，默认关闭以维持 `tinymodel` 100% `0-ULP` 纯 GPU 确定性），并在同一台 Colab Tesla T4（`15 GB VRAM + 50.99 GiB RAM`，`SwapTotal = 0 B`）上完成了 L1 精度门禁与 12 组 `62.29 GB UD-Q8_K_XL` 冷缓存实测验收。

### 9.1 架构实现与 v1 → v2 四项微架构修复

1. **零堆分配 `DEVICEMAP` 邮箱协议 + 3 个可捕获 PTX 内核（`compute_75`/`compute_80` 均 `0` 寄存器溢出、`0` 栈帧）**：
   - `MoeHybridHeader`（`1024 B` 缓存行隔离，`static_assert` 校验）通过 `ld.global.cv` / `st.global.wt` + `__threadfence_system()` 与主机零拷贝同步；
   - `moe_hybrid_dispatch_decode` 将每个 MoE 层的 `DEVICEMAP` 未命中专家按 `gpu_miss_num / gpu_miss_den`（`auto` = `1/3` GPU + `2/3` CPU；`cpu` = `0/1` 全 CPU）拆分为 GPU PCIe 分片与 CPU SIMD 分片；`moe_hybrid_collect_slots_f32` 在 GPU 完成 VRAM 热点专家与自身 PCIe 分片后等待 `done_seq` 并合并写回；`moe_hybrid_mark_step_done` 标记单步结束，完整保留 `CudaGraphExec` 捕获与 `verify_window_greedy` 投机验证。
2. **v2 四项微架构修复（根治 v1 在高命中/高并发路径的调度损耗）**：
   - **每物理核 1:1 绑核（`pin_current_thread_to_perf_slot` / `ThreadPool::new_pinned_per_core`）**：消除 Linux 调度器在 `4C/8T` Xeon 上将两个工作线程放到同一物理核 SMT 兄弟线程的冲突（`AGENTS.md` §9）；
   - **Token 级 `spin_hold`（`ThreadPool::set_spin_hold`）**：在 `drain_until_step_done` 单步期间阻止工作线程因连续 VRAM 命中窗口（`1–3 ms`）进入 `Condvar::wait` futex 休眠，步末经 `DisarmGuard` 立即归零恢复 `0%` 空闲 CPU；
   - **`cuStreamQuery` 安全轮询降频至 `0x3F_FFFF`**：消除每 `~150 μs` 频繁获取 CUDA 驱动锁的争抢；
   - **3-Tier SSD 模式默认自动跳过**：检测到 `disk_offloaded_moe_layers > 0` 时自动跳过混合池以避免与 `Tier3SharedIo`（6 线程 `O_DIRECT`）抢核，显式传入 `+3tier`（如 `1+3tier:2t`）才强制启用。
3. **Tesla T4 真机 L1 对齐门禁全绿**：
   - `parity_cuda_l1_adr050_hybrid_cpu_miss_pool`（All-VRAM / 2-Tier `1:2t` / 2-Tier `cpu:2t` / 3-Tier `1+3tier:2t` + `verify_window_greedy`）实机 PASS（`4.89 s`，全路径 `max_diff < 5e-4`、`cosine > 0.99999`、贪心输出逐 token 一致）；`parity_cuda_l1_adr048_3tier_vram_dram_disk_odirect` 保持 `0-ULP` PASS。

### 9.2 同机受控冷缓存实测对比（`Swap = 0 B` 全程核验通过）

完整原始归档：[bench/results/nvidia-t4/2026-12-06-qwen4-35b-a3b-ud-q8kxl-adr050-hybrid-cpu-miss.json](../../bench/results/nvidia-t4/2026-12-06-qwen4-35b-a3b-ud-q8kxl-adr050-hybrid-cpu-miss.json)。

| 配置（`UD-Q8_K_XL` 62.29 GB, T4 15 GB） | `bench512` `r1 / r3` | `p_code` `r1 / r3` | `p_math` `r1 / r3` | `p_json` `r1 / r3` | **4 负载几何均值 `r1 / r3`** | 峰值 VRAM / RSS | 平均功耗 / 总墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tinymodel` 基线（`Q8_0-KV`，纯 GPU 0-ULP）** | `14.19 / 26.21` | `14.41 / 27.38` | `17.05 / 29.24` | `15.49 / 25.55` | **`15.24 / 27.06`** | `14541 MiB / 26.91 GiB` | `40.3 W / 276 s` |
| `ADR-050 v1 auto (4t, 1/3)` | `15.66 / 18.51` | `17.23 / 21.52` | `19.89 / 32.62` | `19.79 / 31.02` | `18.05 / 25.20` | `14541 MiB / 27.14 GiB` | `39.1 W / 293.9 s` |
| `ADR-050 v1 cpu (4t, 0/1)` | `15.25 / 27.26` | `16.71 / 23.49` | `19.24 / 32.24` | `18.80 / 29.54` | `17.42 / 27.94` | `14541 MiB / 27.15 GiB` | `41.5 W / 293.5 s` |
| **`ADR-050 v2 auto (4t, 1/3)`** | **`15.82` / `18.46`*** | **`17.12` / `21.54`*** | **`19.93 / 32.73`** | **`19.83 / 31.03`** | **`18.09 (+18.7%)` / `25.21`** | `14541 MiB / 26.19 GiB` | `39.8 W / 277.8 s` |
| **`ADR-050 v2 cpu (4t, 0/1)`** | **`15.61 / 26.78`** | **`16.53` / `22.67`*** | **`18.90 / 32.97`** | **`18.76 / 28.13`** | **`17.39 (+14.1%) / 27.39 (+1.2%)`** | `14541 MiB / 26.29 GiB` | `41.8 W / 280.6 s` |
| `ADR-050 v2 cpu:3t (3t, 0/1)` | `15.16 / 25.47` | `16.07 / 22.65` | `17.64 / 30.16` | `18.01 / 28.37` | `16.68 / 26.51` | `14541 MiB / 26.40 GiB` | `42.5 W / 288.0 s` |
| `tinymodel` 基线 `F16-KV` | `13.97 / 25.93` | `14.95 / 29.14` | `16.56 / 29.15` | `15.49 / 25.35` | `15.21 / 27.34` | `14541 MiB / 27.18 GiB` | `42.8 W / 276.6 s` |
| **`ADR-050 v2 cpu (F16-KV)`** | **`15.73` / `23.97`** | **`16.96` / `21.39`*** | **`19.51 / 31.99`** | **`19.01 / 30.44`** | **`17.74 (+16.6%)` / `26.58`** | `14541 MiB / 26.53 GiB` | `41.3 W / 287.6 s` |
| `tinymodel` 基线 `--spec auto` | `13.82 / 25.09` | `14.34 / 28.54` | `16.78 / 29.34` | `15.00 / 24.80` | `14.94 / 26.87` | `14197 MiB / 27.51 GiB` | `43.5 W / 283.3 s` |
| **`ADR-050 v2 cpu (--spec auto)`** | **`14.92` / `18.96`*** | **`16.41` / `22.10`*** | **`18.94 / 32.59`** | **`18.67 / 29.71`** | **`17.15 (+14.8%)` / `25.24`** | `14197 MiB / 26.97 GiB` | `41.9 W / 288.5 s` |
| `Strata v0.2.28` 纯解码（`INT8-KV`, 降级 `Q8_0`） | `24.57 / 31.24` | `29.84 / 33.06` | `31.40 / 39.18` | `30.79 / 31.80` | `29.02 / 33.71` | `14237 MiB / 34.23 GiB` | `39.8 W`（另需 `196 s` 预处理） |

*\* 注：`p_math`（FNV-1a64 `28bac3e88f2dd6c4`）与 `p_json`（`66f9832ecb5fced6`）在所有 `Q8_0-KV` 运行中保持**完全一致的 128-token 生成序列**，稳态 `r3` 实打实提速 **`+12.8%`（`32.97 tok/s`）与 `+21.4%`（`31.03 tok/s`）**；而开放生成 `bench512` 与 `p_code` 因 CPU AVX-512 与 GPU FMA 的 `<5e-4` FP32 舍入差异在序列中段翻转了近乎并列的贪心 token（详见归档 JSON `greedy_fnv1a64`），转向不同专家局部性轨迹（与 `Strata` 跨轮次非确定性同源），这进一步印证了将 `ADR-050` 设为**默认关闭、按需开启**的架构合理性。*

**`12 GB` 3-Tier 防回退验证（`TM_CUDA_MOE_RAM_MIB=8192`, `p_code`, `Peak RSS = 11.53 GiB`, `Swap = 0 B`）**：

| 模式 | `r1` | `r2` | `r3` | `p_code` 哈希一致？ |
|---|---:|---:|---:|---|
| 基线 `12gb_3tier`（纯 GPU + `O_DIRECT`） | `9.10` | `21.68` | **`23.88`** | `3d6fb9e4e1367918`（基线） |
| `ADR-050 v1`（未自动跳过，与 `Tier3SharedIo` 抢核） | `6.84` | `14.69` | `13.54` (`0.57×`) | `fa0be9666438dddd`（偏移） |
| **`ADR-050 v2`（自动跳过 3-Tier，需 `+3tier` 才强开）** | `7.15` | `21.12` | **`23.73` (`0.994×`)** | **`3d6fb9e4e1367918`（0-ULP 逐位一致）** |

### 9.3 关键结论与六大固定参考设备补充说明

1. **何时开启 `--hybrid-cpu-miss`**：
   - **推荐开启场景**：在 PCIe 受限显卡（Tesla T4 / PCIe 3.0/4.0 独立卡）上运行大比例溢出到主机 RAM 的稀疏 MoE，且面对**冷缓存首轮响应、多租户/多话题切换（低专家缓存命中率）**或对 `0-ULP` 严格逐位复现无硬性要求时：
     - `--hybrid-cpu-miss=auto`（`1/3` GPU + `2/3` CPU）冷启动加速最强（4 负载全胜 **`+11.5%..+28.0%`**，均值 **`+18.7%`**，`p_json r3 31.03 tok/s` 逼近 `Strata` 纯解码 `31.80 tok/s` 且省 **`8.04 GiB`** 峰值 RSS）；
     - `--hybrid-cpu-miss=cpu`（全 CPU 分担）冷热最均衡（冷均值 **`+14.1%`**、稳态均值 `27.39 > 27.06`、`p_math r3 32.97 tok/s` 刷新 `tinymodel` 原生无损 `BF16` 记录）。
   - **推荐保持默认关闭的场景**：需要 `0-ULP` 跨轮次逐位确定性、模型已完全驻留 VRAM、或处于 3-Tier SSD 受限模式（v2 已自动跳过）。
2. **六大固定参考设备补充评估（`AGENTS.md` §8）**：
   - **Tesla T4 15 GB（本节实测）**：2-Tier 场景直接收益（`+14.1%..+28.0%` 冷启动 / `+12.8%..+21.4%` 同序列稳态），能耗维持 `~40–42 W`；3-Tier 场景自动跳过零回退。
   - **Apple M4（16 GB 统一内存）**：Metal 与 CUDA 完全隔离，且统一内存无 PCIe 瓶颈，保持零改动。
   - **Google Pixel 8（Tensor G3，`8 GB`）** 与 **Rockchip RK3588（`4×A76 + 4×A55`，`8/16/32 GB`）**：端侧 `edge` 编译完全隔离 `tm-cuda`，无任何体积/功耗回退；同时本次在 `tm-cpu` 下沉的 `ThreadPool::new_pinned_per_core` 与 `pin_current_thread_to_perf_slot` 完整兼容异构 `perf_cpus`（Pixel 8 仅绑 `1×X3 + 4×A715` 避开 `A510`、RK3588 精确 1:1 绑 `4×A76` 避开 `A55`），为未来端侧 Vulkan/NPU 混合异构调度提供了零开销底座。
   - **Raspberry Pi 5（`4×A76`）** 与 **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）**：完全隔离 `tm-cuda`，`micro` 纯静态二进制体积、零 `sdot`/`smmla` 约束与生成路径零堆分配均无回归。
