# Qwen4-35B-A3B Q8_0（59.99 GB）Colab Tesla T4 15GB 十大推理框架（含 `Strata v0.2.25`）同机实测对比与 `ADR-043` 报告

> **测试日期**：2026-12-04  
> **实测设备**：Google Colab **NVIDIA Tesla T4 15GB**（`Turing sm_75`，`15,360 MiB` GDDR6，`320 GB/s`，`70 W` TDP，实测 `PCIe H2D = 10.9 GB/s`，Driver `580.82.07`，CUDA `13.0`）+ **8 vCPU**（Intel Xeon @ 2.00 GHz，4 物理核 / 8 线程，AVX2，无 AVX512-VNNI/VBMI）+ **`50 GiB` RAM（`49 GiB` 可用，`0 B` Swap）** + `236 GB` SSD，Ubuntu 24.04.4 LTS（GLIBC 2.39）  
> **目标模型**：[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) **`Q8_0`**（2 分片，总计 **`59.993 GB` / `55.873 GiB`**）+ 可选独立 MTP 草稿模型 `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（`2.007 GB`）  
> **数据归档**：[`bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-9engines-comparison.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-9engines-comparison.json)  
> **对应架构决策**：[`docs/DECISIONS.md`](../DECISIONS.md) **`ADR-043`**  
> **后续优化更新（2026-12-04 `ADR-044` / `ADR-045` / `ADR-046` 全四阶段 `P0 → P3` 闭环）**：基于节点级 `nsys` 剖析已完成 `P0 + P1`（`ADR-044`）、`P2`（`ADR-045`）与 `P3`（`ADR-046`）全量落地验收（详见 [`26-qwen4-35b-a3b-t4-optimization-roadmap.md`](26-qwen4-35b-a3b-t4-optimization-roadmap.md) 第 5–7 节与 [`2026-12-04-qwen4-35b-a3b-q8-adr044-ab.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr044-ab.json) / [`2026-12-04-qwen4-35b-a3b-q8-adr045-p2.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-q8-adr045-p2.json) / [`2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json`](../../bench/results/nvidia-t4/2026-12-04-qwen4-35b-a3b-ud-q4kxl-p3.json)）：
> - **`Q8_0` 档（`59.99 GB`）**：`bench512` Prefill 推升至 **`249.84 / 256.80 tok/s`（`2.23×` `llama.cpp -ncmoe 27`）**、短提示升至 **`82.30–101.47 tok/s`（`2.95×–3.86×`）**，`ADR-046` `--kv-type q8_0`（融合 QSA 准备 + `8-Split` 注意力 + 2 MiB 页对齐预算）将 `bench512` / `p_math` Decode 进一步刷新至 **`33.49 / 34.32 tok/s`（`1.75×–1.77×`，`0.84 tok/J` = `2.21×` `llama.cpp`）**，单块连续 Arena 单遍顺序 `pread64` 冷加载 **`147.20 s`** 跑满 Colab 云盘限速；
> - **`UD-Q4_K_XL` 甜点档（`36.24 GB`，`ADR-046`）**：新增 `Q4_K/Q5_K/Q6_K` `1-warp/row` `output.weight`、`NR=2` MoE GEMV 与 `mmq_moe_grouped_kquant_q8_1_f32` 原生 `dp4a` 分组预填充，同机实测 Pure 达 **`bench512 280.22 / 289.68 pp`、`42.18 tg`（`1.05 tok/J` 首次破 1，`Private Dirty` 仅 `9.35 GiB`）**、短提示 `pp` **`127.98–146.95 tok/s`（`2.07×–2.46×` `llama.cpp -ncmoe 19`）**、`--mtp` 首次在 15 GB T4 兑现净正加速（`p_code / p_math / p_json` 达 **`42.13 / 43.70 / 43.46 tok/s`**，领先 `llama.cpp -ncmoe 19` **`1.50×–1.61×`**，冷加载 `109.38 s`）。

---

## 1. 核心结论（Executive Summary）

本次在 **15 GB 显存 + 50 GiB 零 Swap 内存** 的 Colab Tesla T4 主机上，对 **`59.99 GB`（近 `4×` 显存容量、且超过系统总内存）** 的 **`Qwen4-35B-A3B Q8_0`** 模型，对 **`tinymodel`** 与 **`Strata v0.2.25`、`llama.cpp`、`Ollama`、`Unsloth`、`LiteRT-LM`、`vLLM`、`SGLang`、`TokenSpeed`、`MLX-VLM`** 共 **10 大主流推理引擎** 进行了严格同机受控实测与在线环境/格式探针校验：

1. **10 大框架里仅 `tinymodel` 与 `llama.cpp b12973` 能在 T4 15GB 上原生跑通 `59.99 GB` `Qwen4-35B-A3B Q8_0`**：
   - **`Strata v0.2.25`（`2026-12-03` 最新官方发行版：`strata-control 0.1.73` + `strata-engine 0.1.73` CUDA 13）**虽经 `cuobjdump --list-elf` 验证原生内置了 Turing `sm_75` cubin SASS，但在 T4 实机上仍被**四重架构/格式约束**拦截：① `strata launch --model-path` 直接报 `rc=5`（`this is not a model size Strata knows`，`v0.2.25` 仅发布 `flash_next` + `hy4`/`inkling2`/`ling32`，无 `strata-q4-lite`）；② `iq_pack.py --compat-bf16` 在写出 `native_experts.txt` 前因 `strata_tokenizer.py` 报 `UnknownPreTokenizer('qwen4')` 中止（`rc=1`）；③ `strata-engine 0.1.73` 为编译期固定几何（`--geometry` = `flash_next`，`d=2560, L=48` vs `Qwen4-35B-A3B` `d=2048, L=40+1`）且依赖非融合张量布局与离线 `.pack`；④ 50 GiB 零 Swap 宿主也无法容纳其 `>55 GiB` 锁页 Arena + PLE。
   - 其余 7 个框架（`Ollama`、`Unsloth Python`、`LiteRT-LM`、`vLLM`、`SGLang`、`TokenSpeed`、`MLX-VLM`）亦受限于多片 GGUF 导入、`sm_75` 无原生 FP8/BF16 Tensor Core、显存下限（`≥24–80 GB`）或平台独占（Apple Silicon Metal）而在 T4 实机探针中明确拦截。
2. **`tinymodel --cuda` Pure（`ADR-043`）全面大幅领先手动最优调优的 `llama.cpp b12973 CUDA`（`-ncmoe 27`）**：
   - **Prefill（`pp` 中位数）领先 `1.88×–3.35×`**：`bench512`（488 tok）达 **`216.22` vs `115.13 tok/s`（`1.88×`）**；短提示 `p_code`/`p_math`/`p_json` 达 **`77.21 / 86.97 / 79.07` vs `23.03 / 29.50 / 26.83 tok/s`（`2.95×–3.35×`）**；对比 `llama.cpp -fit on` 默认配置更领先 **`1.95×–3.52×`**。
   - **Decode（`tg128` 中位数）领先 `1.56×–1.58×`**：四负载稳居 **`30.02–30.65 tok/s`**（热缓存第 3 轮峰值达 **`31.75–32.70 tok/s`**、有效带宽 **`114.6–118.0 GB/s`**），对比 `llama.cpp -ncmoe 27`（`19.19–19.41 tok/s`）领先 **`1.56×–1.58×`**，对比 `llama.cpp -fit on`（`17.65–18.42 tok/s`）领先 **`1.63×–1.71×`**。
   - **主机内存直降 `11.41 GiB`（`-31.7%`）**：`tinymodel` 峰值 RSS 仅 **`24.56 GiB`**（`private_dirty = 21.79 GiB`），远低于 `llama.cpp` 的 **`35.97 GiB`**，在 50 GiB 零 Swap 宿主上留出超过 `24 GiB` 安全余量。
   - **能效领先 `1.57×–1.76×`**：`tinymodel` 平均 GPU 功耗 `44.54 W`，能效达 **`0.68 tok/J`**，显著高于 `llama.cpp -fit on`（`0.43 tok/J`）与 `-ncmoe 27`（`0.38 tok/J`）。
   - **确定性与跨引擎文本对齐**：`tinymodel` 四负载 3 轮贪心 FNV-1a64 哈希 **100% 逐位一致**，且 `p_code` 贪心输出前 `34+` token 与 `llama.cpp b12973` 完全一致。
3. **15 GB 强卸载下的 MTP 投机解码规律**：`tinymodel`（内嵌 `blk.40.nextn` `k=1`）与 `llama.cpp`（外挂 `2.0 GB` MTP `draft-mtp`）在 T4 15GB 下**均略慢于各自的 Pure 单步模式**（`tinymodel` `27.77–30.06` vs `30.02–30.65 tok/s`；`llama.cpp` `14.43–18.90` vs `19.19–19.41 tok/s`），核心原因是稀疏 MoE 多 token 联合验证使跨 PCIe/CPU 的冷专家并集膨胀 `1.7×–2.3×` 且抢占 `1–2.4 GiB` 主干 MoE 显存；但即便在 MTP 模式下，`tinymodel MTP` 仍领先 `llama.cpp MTP` **`1.58×–1.92×`（Decode）**与 **`2.09×–3.56×`（Prefill）**。

---

## 2. 模型结构与 `ADR-043` 关键适配

### 2.1 `unsloth/Qwen4-35B-A3B-GGUF`（`Q8_0`）物理拓扑

| 属性 | 数值 / 规格 | 说明 |
|---|---|---|
| GGUF 架构 & 预分词 | `general.architecture = "qwen4exp"`，`tokenizer.ggml.pre = "qwen4"` | 兼容上游 `llama.cpp #33626` 融合张量规范 |
| 层结构 | `40` 主层（3:1 `GDN` 线性递推 + `QSA` 全注意力）+ `1` 内置 MTP 层（`blk.40`） | `block_count = 41`，`nextn_predict_layers = 1` |
| HyperConnections | `hc_count = 4`，`hc_low_rank = 256` | 四流残差交互，上游融合 `hc_{attn,ffn}_down_inject.weight` |
| 稀疏 MoE | `256` 路由专家（每 token 激活 `8` 路由 + `1` 共享），`n_ff_exp = 512` | 每 token 活跃权重约 `3.61 GB`（`active_decode_bytes = 3,610,254,088`） |
| PLE Engram 表 | `per_layer_token_embd.weight`（`[128, 160,003,584]` `Q8_0`，仅在 `blk.1` 注入） | 单独存放于 Shard 2，占 **`21.760 GB`（`20.266 GiB`）** |
| Shard 1 | `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`（911 张量） | **`38.233 GB`（`35.607 GiB`）** — 主干 + 40×256 MoE + `blk.40` MTP |
| Shard 2 | `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`（1 张量） | **`21.760 GB`（`20.266 GiB`）** — Engram 大表 |
| 总文件体积 | **`59.993 GB`（`55.873 GiB`）** | 独立 `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` 另占 `2.007 GB`（`1.869 GiB`） |

### 2.2 `ADR-043` 在 `tinymodel` 中的工程落地

为在不破坏 `Strata` 分离张量兼容性的前提下原生高效运行 `unsloth/Qwen4-35B-A3B-GGUF`（上游 `llama.cpp #33626` 布局），实施了四项零开销改造：

1. **上游融合张量零拷贝行切片（`crates/tm-models/src/qwen4exp.rs`）**：自动识别 `hc_{attn,ffn}_down_inject.weight`、`attn_qkv_gate.weight`、`ssm_beta_alpha.weight`（严格对齐 `qwen4exp.cpp:443,912` 的 **beta 在前、alpha 在后** 顺序），零拷贝切回既有子视图；合成 4-token 单测 `qwen4exp_upstream_33626_fused_layout_matches_unfused_0_ulp` 与非融合布局达成 **`0-ULP` 逐位一致**。
2. **多 GiB PLE Engram 16 GiB 内存余量守卫（`crates/tm-cuda/src/qwen4exp_runner.rs`）**：在 `50–64 GiB` 主机上禁止启动期全量预缺页 `20.27 GiB` Engram（避免从 SSD 盲扫 `21.7 GB` 挤爆页面缓存），改为全 `mmap` 按需缺页 + `32,768` 槽 `ple_cache` 行缓存 + 逐层 `POSIX_FADV_DONTNEED` 回收 Shard 1 页缓存。
3. **内置 `blk.40.nextn` MTP 按需挂载（`qwen4exp_runner.rs` + `tm-cli/src/main.rs`）**：仅在用户显式启用 `--spec mtp` 时挂载 `blk.{n_layers}`（`norm_hid_grouped = true` 复用 `qwen4exp_hc_rms_norm_f32`、按行拆分 `eh_proj [4096, 2048]` 为 `fc_emb` + `fc_hid`、支持 MTP MoE 自动卸载到 `DEVICEMAP` 并预留 `512 MiB` 显存裕度）；`--spec off` Pure 模式零额外显存/内存开销。
4. **Live T4（`sm_75`）CUDA 对齐门禁**：在 Colab Tesla T4 上实跑 `parity_cuda_l3_qwen4exp_adr043_upstream_fused_and_nextn_mtp` 与 `parity_cuda_l3_qwen4exp_multishard_ple_qsa_gdn_moe` 全部通过（**`2 passed; 0 failed`，耗时 `10.68 s`**）。

---

## 3. 测试协议

- **统一输入 Token**：4 条标准负载全部经 `llama-tokenize` 生成完全一致的 token ID 序列：`bench512`（`488` tok 长系统提示）、`p_code`（`57` tok 无锁环形队列 Python 实现）、`p_math`（`76` tok `mod 121` 同余证明）、`p_json`（`75` tok 推理引擎结构化 JSON 续写）。
- **采样与长度**：严格贪心解码（`temp = 0`，`top_k = 1`），`n_predict = 128`，上下文 `ctx = 4096`，单进程复用同一已加载权重连续执行 **3 轮（`r1` 冷热缓存预热 → `r2`/`r3` 稳态）**，取 3 轮中位数作为主指标，同时公开全 3 轮明细以客观反映动态热专家缓存的预热曲线。
- **硬件遥测**：全程通过独立采样线程每 `250 ms` 记录 `nvidia-smi` 显存/瞬时功耗以及目标进程树 `/proc/<pid>/status` `VmRSS`/`VmHWM`，计算平均 GPU 功耗与能效（`平均 tg128 / 平均 GPU 功耗`，单位 `tok/J`）。

---

## 4. 十大推理框架总览对比表（Colab Tesla T4 15GB）

| # | 引擎 / 框架 | 实测版本 | T4 15GB 可运行 `Q8_0`？ | `bench512` `pp` (tok/s) | 短提示 `pp` (tok/s) | `tg128` 中位数 (tok/s) | 峰值 VRAM (MiB) | 峰值 Host RSS (GiB) | 均功耗 (W) / 能效 (tok/J) | 实机验证结论 / 阻塞根因 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **`tinymodel --cuda` Pure (`ADR-043`)** | `0.1.0` (`sm_75`) | **✅ 原生实测** | **216.22** | **77.21–86.97** | **30.02–30.65** *(r3 32.70)* | 14,745 | **24.56** | **44.54 W / 0.68** | **全场最快、最省内存、最高能效**；88/256 动态热专家显存缓存 + `DEVICEMAP` + `aux_stream` 重叠 + 零拷贝 Engram |
| 2 | **`tinymodel --cuda` MTP (`k=1`)** | `0.1.0` (`sm_75`) | **✅ 原生实测** | 211.81 | 70.97–76.85 | 27.77–30.06 *(r3 33.44)* | 14,531 | 25.79 | 46.56 W / 0.62 | 内置 `blk.40.nextn`（76 槽热缓存）；领先 `llama.cpp MTP` **`1.58×–1.92×`** Decode / **`2.09×–3.56×`** Prefill |
| 3 | **`tinymodel` CPU-4T (`avx2`)** | `0.1.0` | **✅ 原生实测** | — | 3.86 *(11t)* | 3.90 *(15t)* | **0** | **16.83** | 12.15 W *(GPU idle)* | 零拷贝 `mmap` 仅 **`0.16 s`** 加载完成；证明 GPU 混合方案提速 **`7.7×–7.9×`** Decode / **`20×–56×`** Prefill |
| 4 | **`llama.cpp` CUDA（`-ncmoe 27` 最优）** | `b12973` (CU12.8) | **✅ 原生实测** | 115.13 | 23.03–29.50 | 19.19–19.41 | 13,979 | 35.97 | 50.13 W / 0.38 | 手调 13 层 MoE 在 GPU + 27 层在 4 核 Xeon CPU；`-ngl 999` 默认会 `cudaMalloc` 35 GB OOM |
| 5 | **`llama.cpp` CUDA（`-fit on` 默认）** | `b12973` (CU12.8) | **✅ 原生实测** | 111.15 | 21.95–27.45 | 17.65–18.42 | 13,967 | 35.94 | 41.47 W / 0.43 | 自动分层卸载，但静态整层落 CPU 导致 Prefill 落后 `tinymodel` `1.95×–3.52×`，RSS 多占 `11.38 GiB` |
| 6 | **`llama.cpp` CUDA + MTP（`-ncmoe 30`）** | `b12973` (CU12.8) | **✅ 原生实测** | 101.43 | 20.07–25.94 | 14.43–18.90 | 14,019 | 35.97 | 36.03 W / 0.48 | 接受率 `44.4%–77.8%`，但 `-ncmoe 27` 挂 MTP 会 OOM（`1388 MiB` 失败），退至 `-ncmoe 30` 反慢于 Pure |
| 7 | **`Strata`** (`strata-control` + `strata-engine` CU13) | **`v0.2.25`** (`0.1.73`, 含 `sm_75`) | ❌ 实机几何 / 分词 / 布局拒绝 | — | — | — | — | — | — | 实机验证内含 `sm_75` SASS，但：① `strata launch` `rc=5`（未发布 `q4_lite` shape 引擎，仅 `--geometry=flash_next` 48L/2560d）；② `iq_pack.py` 报 `UnknownPreTokenizer('qwen4')`（`rc=1`）；③ 要求非融合 `.pack` 且 `>55 GiB` 锁页超 50 GiB 0-Swap 宿主（详见 §6.3） |
| 8 | **`Ollama`** | `v0.40.20` (CUDA) | ❌ 实机导入失败 | — | — | — | — | — | — | `ollama create` 耗时 `280.7 s` 复制 38.2 GB 后报错：`invalid split GGUF: ... has 1 shards, expected 2`；官方库无 `q8_0` |
| 9 | **`Unsloth`** | `2026.12.1` | ⚠️ GGUF=同源 / Py ❌ | *(见 `tinymodel` / `llama.cpp`)* | — | — | — | — | — | 官方本地 `Q8_0` 产物即本测 `unsloth/Qwen4-35B-A3B-GGUF`（Unsloth Desktop 内嵌 `llama.cpp`）；Python `bitsandbytes` 8-bit 需 `56+ GB` 权重，无法塞入 15 GB `sm_75` + 50 GiB 0-Swap RAM |
| 10 | **`LiteRT-LM`** | `0.20.1` | ❌ 格式 & 显存不兼容 | — | — | — | — | — | — | 实机 `pip install litert-lm` 验证 CLI 可用，但不支持 GGUF/Q8（仅 `29.40 GB` ~4-bit `.litertlm`），且 NVIDIA `TensorRT-RTX` 后端要求 `≥24 GB` RTX GPU |
| 11 | **`vLLM`** | `0.34.0` | ❌ 架构 & `sm_75` 阻塞 | — | — | — | — | — | — | GGUF 加载器不支持多片 `qwen4exp`（HC+QSA+20.5B Engram）；FP8（`60.2 GB`）需 `sm_89+` & `≥80 GB` VRAM；BF16（`~115 GB`）需 `sm_80+` FA2 & `≥2×80 GB` |
| 12 | **`SGLang`** | `1.0.0` | ❌ 架构 & `sm_75` 阻塞 | — | — | — | — | — | — | 无多片 `qwen4exp` GGUF Q8 加载器；FP8 需 `sm_89+` & `≥80 GB` VRAM；BF16 需 `sm_80+` FlashInfer & 多卡 |
| 13 | **`TokenSpeed`** | `0.1.1` | ❌ 数据中心卡专属 | — | — | — | — | — | — | C++ FSM 控制面 + MLA/QSA 算子面向 Hopper/Blackwell（`sm_90`/`sm_100`）数据中心集群，无 GGUF Q8 及 15 GB PCIe Gen3 混合卸载路径 |
| 14 | **`MLX-VLM`** | `0.8.2` | ❌ 平台独占 | — | — | — | — | — | — | Apple Silicon macOS `arm64` + Metal 独占，不支持 Linux `x86_64` CUDA；8-bit 需 `≥64 GB` 统一内存 Mac（当前社区以 4-bit/6-bit 为主） |

---

## 5. 可运行引擎全 4 负载 × 3 轮详细实测数据

### 5.1 逐负载 Prefill（`pp`）与 Decode（`tg128`）对比

| 引擎配置 | `bench512` (488t) `pp` / `tg` | `p_code` (57t) `pp` / `tg` | `p_math` (76t) `pp` / `tg` | `p_json` (75t) `pp` / `tg` | 加载耗时 (s) | 峰值 VRAM (MiB) | 峰值 RSS (GiB) | 均 / 峰 GPU 功耗 (W) |
|---|---|---|---|---|---:|---:|---:|---:|
| **`tinymodel --cuda` Pure (`ADR-043`)** | **216.22** / **30.24** | **77.21** / **30.02** | **86.97** / **30.09** | **79.07** / **30.65** | 117.77 *(冷盘)* | 14,745 | **24.56** | **44.54** / 80.46 |
| **`tinymodel --cuda` MTP (`k=1`, 76 槽)** | 211.81 / 27.77 | 71.47 / 28.30 | 76.85 / 30.06 | 70.97 / 29.66 | 79.29 | 14,531 | 25.79 | 46.56 / 81.48 |
| **`llama.cpp b12973` (`-ncmoe 27` 最优)** | 115.13 / 19.19 | 23.03 / 19.22 | 29.50 / 19.35 | 26.83 / 19.41 | 7.52 *(热页缓存)* | 13,979 | 35.97 | 50.13 / 91.48 |
| **`llama.cpp b12973` (`-fit on` 默认)** | 111.15 / 17.65 | 21.95 / 18.42 | 27.45 / 17.82 | 26.43 / 17.91 | 79.24 *(冷→热)* | 13,967 | 35.94 | 41.47 / 74.81 |
| **`llama.cpp b12973` (`-ncmoe 30` + MTP)** | 101.43 / 14.43 | 20.07 / 16.68 | 25.94 / 18.90 | 23.60 / 18.74 | 138.86 | 14,019 | 35.97 | 36.03 / 77.88 |
| **`tinymodel` Pure vs `llama.cpp -ncmoe 27`** | **`1.88×`** / **`1.58×`** | **`3.35×`** / **`1.56×`** | **`2.95×`** / **`1.56×`** | **`2.95×`** / **`1.58×`** | — | +766 MiB | **`-11.41 GiB`** | **`-5.59 W`** (`1.76× tok/J`) |
| **`tinymodel` Pure vs `llama.cpp -fit on`** | **`1.95×`** / **`1.71×`** | **`3.52×`** / **`1.63×`** | **`3.17×`** / **`1.69×`** | **`2.99×`** / **`1.71×`** | — | +778 MiB | **`-11.38 GiB`** | +3.07 W (`1.57× tok/J`) |
| **`tinymodel` MTP vs `llama.cpp` MTP** | **`2.09×`** / **`1.92×`** | **`3.56×`** / **`1.70×`** | **`2.96×`** / **`1.59×`** | **`3.01×`** / **`1.58×`** | **`1.75×` 快** | +512 MiB | **`-10.18 GiB`** | +10.53 W (`1.30× tok/J`) |

> **注（冷/热加载耗时口径说明）**：`tinymodel --cuda` Pure 加载时从冷 SSD 逐层拷贝主干与 `DEVICEMAP` 互补专家池并主动调用 `POSIX_FADV_DONTNEED` 释放 Shard 1 页缓存，从而将常驻 Host RSS 压在 `24.56 GiB`（首冷盘加载 `117.77 s`）；`llama.cpp -ncmoe 27` 紧跟 `-fit on` 之后复用 OS 热页缓存加载仅 `7.52 s`，但其首次冷盘加载 `-fit on` 为 `79.24 s`（加外挂 MTP 为 `138.86 s`），且进程持续锁住 `35.97 GiB` 主机内存。

### 5.2 全 3 轮（`r1` 冷热专家缓存预热 → `r2`/`r3` 稳态）明细与有效带宽

| 负载 | `tinymodel` Pure `pp` `[r1, r2, r3]` | `tinymodel` Pure `tg` `[r1, r2, r3]` | `tinymodel` Pure `r3` 有效解码带宽 | `tinymodel` 贪心 FNV-1a64（3 轮全同） | `llama.cpp -ncmoe 27` `tg` `[r1, r2, r3]` | `llama.cpp` MTP 接受率中位数 |
|---|---|---|---|---|---|---:|
| `bench512` | `[97.04, 216.22, 219.18]` | `[13.39, 30.77, 30.24]` | `109.16 GB/s` *(r2 111.07)* | `892b10f5ad0bdcee` | `[17.85, 19.52, 19.19]` | `44.36%` |
| `p_code` | `[33.57, 77.21, 81.66]` | `[14.69, 30.02, 31.75]` | `114.61 GB/s` | `3ce30e43c0f58366` | `[17.52, 19.59, 19.22]` | `58.62%` |
| `p_math` | `[33.21, 86.97, 92.26]` | `[17.30, 30.09, 32.47]` | `117.22 GB/s` | `5e788cff28b409fc` | `[16.87, 19.35, 19.80]` | `76.77%` |
| `p_json` | `[33.09, 79.07, 83.07]` | `[15.35, 30.65, 32.70]` | **`118.04 GB/s`** | `87fab926035dce21` | `[18.04, 19.41, 19.50]` | **`77.78%`** |

- **跨引擎数值一致性实证**：在 `p_code` 负载下，`tinymodel --cuda` Pure 与 `llama.cpp b12973` 生成的贪心文本前 `34+` token 完全逐字一致（`import heapq\nfrom typing import List, Optional, Any\n\n\nclass LockFreeRingBuffer:\n    """\n    A thread-safe, lock-free ring buffer (circular queue)...`），之后因 `Q8_0` 浮点累乘顺序的微小 ULP 差异进入不同但同样高质量的注释续写。

---

## 6. 架构根因剖析

### 6.1 为什么 `tinymodel` 能在 15 GB T4 上以 `1.56×–3.35×` 全面拉开 `llama.cpp`？

1. **按专家细粒度动态热缓存（`88/256` 槽 × 全 40 层）vs 静态整层卸载（`13` 层 GPU + `27` 层 CPU）**：
   - `llama.cpp` 的 `-ncmoe 27` 将整整 `27/40`（`67.5%`）层的全部 256 个专家永久留在主机内存中，每次解码与预填充都必须由 **4 物理核 Xeon CPU** 串行完成 27 层 `Q8_0` MoE 矩阵乘，性能受限于主机 DDR4 与 4 核 CPU 算力天花板（`~19.3 tok/s`）。
   - `tinymodel` 通过 `ADR-032`/`ADR-035` 将每层最热的 **`~88/256`（`34.4%`）** 专家动态驻留在 **`320 GB/s` T4 GDDR6** 显存中，覆盖全部 40 层；其余 `168/256` 互补冷专家以紧凑锁页 **`DEVICEMAP`** 驻留主机内存，并通过 `88%/12%` 灵巧尾槽防抖晋升追踪真实路由热点。一旦经过首轮预热（`r1: 13.4–17.3 tok/s`），第 2/3 轮绝大多数活跃专家直接命中 GDDR6（Decode 有效带宽飙升至 **`109–118 GB/s`**，达 T4 理论峰值带宽 `36.9%`！）。
2. **`aux_stream` 共享专家与冷专家 PCIe 异步重叠 + 64 槽波次暂存 GPU Prefill**：
   - 预填充阶段，`tinymodel` 对冷专家采用 64 槽零同步 GPU 波次暂存，所有 `Q8_0` 矩阵乘仍在 Tesla T4 的 `sm_75` `dp4a` / Tensor Core 上批量完成，而非退回 4 核 CPU，因此短提示 `pp` 领先高达 **`2.95×–3.35×`**，长提示 `bench512` 领先 **`1.88×–1.95×`**。
3. **互补池 + 零拷贝 `mmap` Engram + `POSIX_FADV_DONTNEED` 省下 `11.41 GiB` 主机内存**：
   - 已被缓存到显存的 `88/256` 热专家不再在主机锁页池里重复拷贝，`20.27 GiB` Engram 全程 `mmap` 按需缺页（由 `32,768` 槽 `ple_cache` 拦截热点 token），加载完主干即释放 Shard 1 页缓存，把峰值 Host RSS 锁定在 **`24.56 GiB`**（`llama.cpp` 因全量常驻 Shard 1 达 `35.97 GiB`）。

### 6.2 为什么 15 GB 强卸载下双引擎 MTP 都慢于 Pure？

- **稀疏 MoE 的多 token 专家并集放大效应**：`Qwen4-35B-A3B` 每层有 256 个专家、单 token 选 8 个。验证 `k+1 = 2..3` 个 token 时，路由选中的不同专家并集数量膨胀 **`1.7×–2.3×`**，导致冷专家跨 PCIe Gen3（`Strata` 与 `tinymodel` 实测均约 **`10.9 GB/s`**）或落 4 核 CPU 的传输/计算量接近翻倍。
- **显存预算挤占**：在仅有 `15,360 MiB` 的 T4 上，挂载 MTP 草稿头（`~1.4–2.0 GiB`）迫使 `tinymodel` 将主干每层热专家槽位从 `~88` 压至 `76`（同时已将内置 `nextn` 默认 `sibling_mtp_reserve` 调优至 `512 MiB` 确保零环境变量 OOM-free），也迫使 `llama.cpp` 从 `-ncmoe 27` 退让到 `-ncmoe 30`（`-ncmoe 27` 直接 `cudaMalloc 1388 MiB` OOM）。
- **结论边界**：虽然 `llama.cpp` 实测出 `Qwen4` MTP 在 `p_math`/`p_json` 上高达 **`76.8%–77.8%`** 的优质接受率，但在 `15 GB` 强卸载场景下**推荐默认使用 Pure（`--spec off`）**；一旦迁移至 `≥80 GB` 全显存 HBM 卡（`A100 80GB` / `H100` / `RTX PRO 6000`），`77.8%` 接受率将直接转化为 **`1.5×–2.0×`** 净解码加速。

### 6.3 `tinymodel` vs `Strata v0.2.25` 深度同机实测与架构对照

在同台 Colab Tesla T4 上下载并通过 SHA-256 校验了官方最新发布的 **`Strata v0.2.25`（`2026-12-03T21:58:57Z`）** 发行包：`strata-control-0.1.73-linux-x86_64.tar.gz`（`90.85 MB`）与 `strata-engine-0.1.73-linux-x86_64-cuda-cuda13.tar.gz`（`612.55 MB`），依次对同一份 `Qwen4-35B-A3B-Q8_0` 双分片执行全部三条官方入口实测：

| 实机探针项 | 执行命令 / 校验手段 | 实测结果 | 技术含义 |
|---|---|---|---|
| **引擎版本与 CUDA 架构核验** | `strata --version` / `--geometry` / `cuobjdump --list-elf` | `strata 0.1.73`、`--geometry = flash_next`、ELF 含 **`[sm_75, sm_86, sm_89, sm_120, sm_120a]`**（实测 T4 `PCIe H2D = 10.9 GB/s`） | **T4 `sm_75` 硬件本身并非瓶颈**，官方 CUDA 13 包已原生编入 `sm_75` SASS |
| **入口 A：`strata launch` CLI** | `strata launch --model-path /content/qwen4_bench/model/Q8_0 --plan` 与 `--no-tui` | **`rc = 5`**：`strata: These files cannot be used as they are (this is not a model size Strata knows).` | `v0.2.25` `strata-feed.json` 仅发布 `flash_next` 与 `shape_engines: [hy4, inkling2, ling32]`，**尚未发布 `strata-q4-lite` shape 引擎** |
| **入口 B：`iq_pack.py --compat-bf16` 离线打包** | `python3 iq_pack.py --gguf ...00001-of-00002.gguf --compat-bf16 --out pack_test` | **`rc = 1`**（耗时 `10.78 s`，已写入 `420 MiB` `dense.bin`，转换 167 张量且 85 张量引入 `max \|err\| = 0.00781` 精度损失后崩溃）：`UnknownPreTokenizer: This model splits text with a rule Strata doesn't have yet ('qwen4')` | 在写出 `native_experts.txt` 前因不支持 `tokenizer.ggml.pre = "qwen4"` 直接中止 |
| **入口 C：`strata-engine --native --serve`** | `strata --pack pack_probe --native ...00001 --ple-gguf ...00002 --max-context 4096 --serve` | **`rc = 1`**：因打包未生成 `native_experts.txt` 回退至规范 `Q2_0` 路径并在 Colab Xeon 上报 `missing AVX512-VNNI AVX512-VBMI` | 即使跳过此步，`strata-engine` 仍被编译期几何锁与非融合张量布局双重拦截 |

**三大根因对比（为什么 `tinymodel` 可零转换直跑而 `Strata v0.2.25` 不能）**：
1. **运行时几何参数化 vs 编译期 `kCompiledGeometry` 锁死**：`tinymodel` 的 `Qwen4ExpConfig` 与全部 CUDA/CPU 内核均在运行时按 GGUF 元数据参数化，同一份单一二进制通吃 `Qwen3.8-Flash-Next`（`48L / 2560d / 512E`）与 `Qwen4-35B-A3B`（`40L+1 / 2048d / 256E`）；而 `Strata` 将 `n_embd`、`n_layers`、`ssm_v_heads`、`hc_lr`、`n_ff`、`n_mtp_layers` 以 `constexpr` 写死在 CUDA 内核中，每种新尺寸都必须单独编译并发布一套独立 `strata-q4-<shape>` 引擎组件。
2. **零拷贝融合张量切片 vs 离线 `.pack` + 非融合契约**：`tinymodel`（`ADR-043`）零拷贝行切片直接读取上游 `llama.cpp #33626` 融合张量（`hc_{attn,ffn}_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`）与内置 `blk.40.nextn` 且 `0` 精度折损、`0 GB` 额外磁盘；而 `Strata` 要求非融合张量命名与离线 `iq_pack.py --compat-bf16` 转换（且会引入 BF16 舍入误差并卡在 `qwen4` 预分词器）。
3. **互补 `DEVICEMAP` + 零拷贝 `mmap` Engram（`24.56 GiB` RSS）vs 全量锁页 Arena（`>55 GiB`）**：在 `50–64 GiB` 零 Swap 受限内存主机上，`Strata` 的 `qwen4exp` 全量主机专家锁页池（`~35 GiB`）+ `20.27 GiB` PLE 超出 `50 GiB` 物理内存上限，若强制降档为盘式 `FileExpertSource`（`--resident-budget-gib` + `--ple-io direct`），吞吐将大幅受限于磁盘 I/O。

**同硬件（Colab T4 15GB）与同家族（`qwen4exp` 受限内存）既有同机实测交叉参照**：

| 对照场景（均已归档同机实测 JSON） | `tinymodel --cuda` (Pure) | `Strata` 同机对照 | 关键对比结论 |
|---|---|---|---|
| **目标模型：`Qwen4-35B-A3B Q8_0` (`59.99 GB`)**<br>Colab Tesla T4 15GB + 50 GiB RAM（本文） | **✅ 零转换直跑**：`pp 77–216` / **`tg 30.02–30.65`**（r3 `32.70`），RSS **`24.56 GiB`**，`44.54 W` (`0.68 tok/J`) | ❌ `v0.2.25 (0.1.73)` 实机被几何锁 / `qwen4` 分词器 / 融合布局阻塞 | `tinymodel` 在新模型首日适配与受限内存零转换开箱可用性上具备决定性优势 |
| **同台 T4 15GB：`Inkling-2-Mini UD-Q4_K_M` (`15.47 GiB`)**<br>详见 [报告 #22](22-inkling2-mini-t4-15gb-strata-comparison.md) | `ADR-038`：加载 **`16.58 s`**，RSS **`2.51 GiB`**，功耗 **`39.8 W`**，`p_code`/`p_prose` **`tg 24.99 / 25.71`**，`bench512` `pp 158.83 / tg 23.50` | `Strata 0.1.72`：加载 `51.56 s`，RSS `18.88 GiB`，功耗 `48.9 W`，`p_code`/`p_prose` `tg 23.91 / 24.94`，`bench512` `pp 326.59 / tg 26.16` | **同卡 T4 上 `tinymodel` 代码/散文解码反超 `+3.1%–4.5%`，加载快 `3.11×`，主机内存仅 `1/7.5`，功耗低 `9.1 W`** |
| **同 `qwen4exp` 家族：`Qwen3.8-Flash-Next` (`111.33 GB`)**<br>`24 GB` GPU + `64 GB` 桌面内存档位，详见 [报告 #21](21-rtx4090-24gb-strata-comparison.md) | `ADR-035`：零 `.pack`，RSS **`61.3 GiB`**，`pp 146.7–317.5` / **`tg 38.75–49.88`**，**18/18 轮 0-ULP 确定性** | `Strata 0.1.69`（`--resident-budget-gib 40 --ple-io direct`）：`+1.40 GiB` `.pack`，RSS `74.0 GiB`，`pp 25.0–70.7` / `tg 13.57–15.23`，非确定性 | **受限内存档位 `tinymodel` 解码领先 `2.59×–3.27×`、预填充领先 `3.85×–5.86×`** 且 100% 确定性；`Strata` 仅在 `120+ GiB` 内存 + 多核 AVX-512 协算满池时反超 |

---

## 7. 六类固定参考设备综合分析（按 `AGENTS.md` §8）

| 固定参考设备 | 硬件与内存上限 | `Qwen4-35B-A3B Q8_0`（`59.99 GB`）部署可行性与预期表现 | 推荐引擎 / 量化档位与 `ADR-043` 影响 |
|---|---|---|---|
| **NVIDIA CUDA GPU 主机（实测 `Tesla T4 15GB`；扩展 `L4/4090 24GB`、`A100/H100/Blackwell 80–96GB`）** | `15–96 GB` VRAM，`320–3,350 GB/s` | **T4 15GB 实测**：`tinymodel --cuda` Pure 达 **`216.22 pp / 30.02–30.65 tg`**（RSS `24.56 GiB`、`0.68 tok/J`），全面领先 `llama.cpp` `1.56×–3.35×`（`Strata v0.2.25` 暂无法运行该架构尺寸）。推演至 **`24 GB` L4/4090**：热专家槽位升至 `~160–170/256`，预计 `tg` 达 **`48–75 tok/s`**；**`80–96 GB` H100/Blackwell**：全量 `55.87 GiB` 常驻 HBM，零卸载并开启 MTP 可望突破 **`220–450+ tok/s`**（高并发服务场景再接入 `vLLM`/`SGLang` FP8） | 15–32 GB 单卡首选 **`tinymodel --cuda` Pure**；`≥80 GB` 单卡低并发首选 **`tinymodel --cuda --spec mtp`**，高并发批量服务首选 `vLLM`/`SGLang`（FP8） |
| **Apple M4（16GB 统一内存，macOS）** | `16 GB` 统一内存，`120 GB/s`，`Metal` | `Q8_0`（`55.87 GiB`）远超 `16 GB` 物理内存，无法常驻内存推理；若依赖 SSD `mmap` 流式页缺页将受限于 ~3–4 GB/s SSD 带宽（仅 `~0.8–1.2 tok/s`）。但 **`64 GB+` M3/M4 Max 或 `128 GB` Ultra** 可通过 `tinymodel --metal` 或 `MLX-VLM`（4/6/8-bit）全内存运行（`M4 Max 546 GB/s` 理论 `Q8_0` 约 `90–115 tok/s`） | `16 GB` M4 建议运行 `≤9B` 稠密或 `Inkling-2-Mini Q4`；`ADR-043` 仅扩展 `qwen4exp` 解析与 CUDA 路径，`tm-metal` 零回退 |
| **Google Pixel 8（Tensor G3，Android，`8 GB` LPDDR5X）** | `8 GB` RAM，`~40–51 GB/s`，`Mali-G715` | 端侧 `8 GB` 内存远不足以承载 `59.99 GB` `Q8_0` 权重（连单步 `3.61 GB` 活跃权重都超移动端可用应用堆上限）；Pixel 8 仍聚焦 `≤3B–4B` 端侧模型（如 `Gemma 4 E2B` / `Qwen3.5-2B`） | `tm-cuda` 与 `qwen4exp` 大模型逻辑在端侧构建零侵入，`edge` 二进制与 `Gemma 4 E2B`（`14.56 tok/s`，RSS `1.47 GiB`）零回归 |
| **Rockchip RK3588（`4×A76 + 4×A55`，`16/32 GB` LPDDR4x/5，Linux SBC）** | `16–32 GB` RAM，`~25–34 GB/s`，`Mali-G610` | `32 GB` 版 RK3588 虽可借助 `tinymodel` 零拷贝 `mmap` 打开双分片 `Q8_0`（`20.27 GiB` Engram 按需缺页），但 `35.6 GiB` Shard 1 仍超过物理 RAM，触发持续 NVMe 缺页（预计仅 `0.5–1.5 tok/s`）；RK3588 实用上限为 `Q2_0/Q4_0` 的 `≤14B` 稠密或 `≤26B` 稀疏 MoE（如 `Inkling-2-Mini Q4`，且 `Strata` 无 Linux `aarch64` 通用 SBC 构建） | `ADR-043` 的融合张量零拷贝切片完全复用安全 Rust（`tm-models`），零增加 `edge` 内存占用与依赖 |
| **Raspberry Pi 5（`4×A76`，`8/16 GB` LPDDR4X）** | `8–16 GB` RAM，`~17 GB/s`，`VideoCore VII` | 与 RK3588 同理，物理内存无法承载 `59.99 GB` `Q8_0`；Pi 5 适用档位为 `0.8B–4B` 稠密模型（`Q4_0x4` + `Q8_0` KV） | `edge` 交叉编译零受影响，生成路径零堆分配不变 |
| **Raspberry Pi 4B / Zero 2W（`micro` 档 `ARMv8.0 NEON`）** | `512 MB–8 GB` RAM | Zero 2W（`512 MB` RAM）仅适配 `≤0.5B` 低比特裁剪模型（如 `SmolLM2-360M Q2_0/Q4_0x4`） | `micro` 档通过 `--no-default-features --features micro` 完整隔离 `tm-cuda`，纯静态 ELF `≤ 2 MiB` 且 `0` 条 `sdot`/`smmla` 指令不变 |

---

## 8. 复现命令

```sh
# 1. 本地门禁校验（零告警 + 0-ULP 融合张量单测）
cargo test -p tm-models qwen4exp
cargo clippy --workspace --all-targets --features "vulkan,cuda" -- -D warnings

# 2. Tesla T4 (15GB) 上验证 CUDA L3 对齐（含 ADR-043 融合布局 + 内置 nextn MTP）
LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH \
  ./parity_cuda parity_cuda_l3_qwen4exp -- --nocapture --test-threads=1

# 3. tinymodel --cuda Pure（推荐，T4 实测 216.22 pp / 30.02-30.65 tg / 24.56 GiB RSS）
LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH \
  ./tinymodel bench --cuda --spec off --max-ctx 4096 -n 128 \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

# 4. tinymodel --cuda 内置 blk.40.nextn MTP（ADR-043 已自动预留 512 MiB 裕度）
LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH \
  ./tinymodel bench --cuda --spec mtp --spec-k 1 --max-ctx 4096 -n 128 \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

# 5. llama.cpp b12973 手调最优对照（13 层 GPU + 27 层 CPU，T4 实测 115.13 pp / 19.19-19.41 tg / 35.97 GiB RSS）
./llama-server -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -ngl 999 -ncmoe 27 -fa on -t 4 -c 4096 -ot per_layer_token_embd=CPU

# 6. Strata v0.2.25 (0.1.73) 实机复核（解压 strata-control-0.1.73 与 strata-engine-0.1.73 后）
./strata/control/bin/strata launch --model-path /content/qwen4_bench/model/Q8_0 --plan   # rc=5 (unknown model size)
./strata/engine/strata --geometry                                                        # flash_next
python3 ./strata/control/tools/iq_pack.py --gguf Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --compat-bf16 --out /tmp/pack_test # rc=1 (UnknownPreTokenizer 'qwen4')
```
