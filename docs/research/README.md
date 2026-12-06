# 调研与实测报告索引

01–10 为项目立项期（2026-11-18 至 11-19）的基础调研与固定参考设备档案（保持原样归档）；11–16 为各里程碑阶段的架构扩展设计与真机实测验证报告。若早期调研与后续演进结论存在差异，以 `docs/DECISIONS.md`、`docs/ARCHITECTURE.md` 和 `docs/ROADMAP.md` 为准。

| 文件 | 内容 |
|---|---|
| [01-models-landscape.md](01-models-landscape.md) | 2026 年端侧小模型现状：Qwen3.5、Gemma 4、Phi-4-mini、SmolLM3、LFM2.5、MiniCPM 等，以及推理框架 |
| [02-engine-design-research.md](02-engine-design-research.md) | 引擎设计调研：带宽和算力上限推算、现有引擎对比、算子清单、Zero 2W 档（8.5 节）与主机档（8.6 节） |
| [03-rust-feasibility.md](03-rust-feasibility.md) | Rust 可行性：intrinsics 稳定性实测、GPU 库选型、实施策略与 PoC 计划 |
| [04-strata-lessons.md](04-strata-lessons.md) | Strata（MIT）借鉴清单：状态管理、量化层、Metal GEMV、测试实践与常见陷阱 |
| [05-profile-vs-llamacpp.md](05-profile-vs-llamacpp.md) | 性能剖析与 `llama.cpp` 基线对比 |
| [06-rpi4b-deployment.md](06-rpi4b-deployment.md) | Raspberry Pi 4B 部署要求与优化 |
| [07-on-device-finetuning.md](07-on-device-finetuning.md) | 端侧小模型微调路线（LoRA / QLoRA / MTP）与设备内存需求 |
| [08-pixel8.md](08-pixel8.md) | **Google Pixel 8（Tensor G3）设备档案**：固定参考设备，所有性能与部署报告必覆盖 |
| [09-power-efficiency.md](09-power-efficiency.md) | 降低推理功耗：能耗 / token 指标、线程亲和实测与测量方法 |
| [10-rk3588.md](10-rk3588.md) | **Rockchip RK3588 设备档案**：固定参考设备（4×A76 + 4×A55、Mali-G610、RKNPU2），所有报告必覆盖 |
| [11-amdgpu.md](11-amdgpu.md) | **AMD RX 9060 XT（RDNA4）与 Intel UHD 770 Vulkan 剖析**：预编译 SPIR-V、CoopMat 与对比 ROCm HIP 实测 |
| [11-m3-performance-and-vulkan.md](11-m3-performance-and-vulkan.md) | **M3 性能与跨平台 Vulkan 总结**：`Q4_0x4`、`Q8_0` KV、自适应投机解码及 Pixel 8 / M4 / RDNA4 实测 |
| [12-m4-micro-lowbit-lut-and-vocab-pruning.md](12-m4-micro-lowbit-lut-and-vocab-pruning.md) | **M4 micro 档总结**：`Q2_0`/`TQ2_0`/`IQ` 低比特、16 行 T-MAC `vqtbl1q` 查表内核、BPE 词表裁剪与 4×A510 实测 |
| [13-inkling2-mini-evaluation.md](13-inkling2-mini-evaluation.md) | **Inkling-2-Mini（26B 循环稀疏 MoE）评估**：架构特性与多层循环专家存储剖析 |
| [14-inkling2-mini-q8-design.md](14-inkling2-mini-q8-design.md) | **Inkling-2-Mini Q8_0 三层异构调度设计**：VRAM + RAM + NVMe `O_DIRECT` 零 Swap 与 `DSpark` 分块投机 |
| [15-hf-sub8b-architectures.md](15-hf-sub8b-architectures.md) | **Hugging Face ≤8B 模型架构深度调研**：六大架构谱系、`config.json` 核验与扩展优先级 |
| [16-strata-4families-blackwell-comparison.md](16-strata-4families-blackwell-comparison.md) | **Strata 四大家族与 tinymodel（Vulkan & CUDA 两轮 P0–P2 优化）Blackwell 同机实测报告**：`RTX PRO 6000` 全量吞吐、64 槽热专家缓存消融与六大固定设备对比 |
| [22-inkling2-mini-t4-15gb-strata-comparison.md](22-inkling2-mini-t4-15gb-strata-comparison.md) | **Inkling-2-Mini Tesla T4 15GB 与 Strata 0.1.72 同机对比 + ADR-037 DEVICEMAP 波次暂存预填充 2.75–3.15× 实测** |
| [23-inkling2-mini-l4-24gb-adr039-hot-cache-and-strata.md](23-inkling2-mini-l4-24gb-adr039-hot-cache-and-strata.md) | **Inkling-2-Mini NVIDIA L4 24GB 实测：ADR-039 热专家动态显存缓存 A/B（14/15 GiB）与 23 GiB 全显存对比 Strata 0.1.72** |
| [24-qwen38-27b-ubtree-l4-comparison.md](24-qwen38-27b-ubtree-l4-comparison.md) | **Qwen3.8-27B-UBTree（1.842B DFlash 块扩散草稿）NVIDIA L4 24GB 推理效率深度对比与 `ADR-041`/`ADR-042` 两轮同机 A/B/C 实测（Pure 反超 `llama.cpp`、Prefill 2.01×、`MTP` +28.5%）** |
| [25-qwen4-35b-a3b-q8-t4-9engines-comparison.md](25-qwen4-35b-a3b-q8-t4-9engines-comparison.md) | **Qwen4-35B-A3B Q8_0（59.99 GB）Colab Tesla T4 15GB 十大推理框架（含 `Strata v0.2.25`）同机对比与 `ADR-043` 实测（`tinymodel` 领先 `llama.cpp` Prefill `1.88×–3.35×` / Decode `1.56×–1.58×`、省 `11.41 GiB` 内存、能效 `1.76×`）** |
| [26-qwen4-35b-a3b-t4-optimization-roadmap.md](26-qwen4-35b-a3b-t4-optimization-roadmap.md) | **Qwen4-35B-A3B（`qwen4exp`）Colab Tesla T4 节点级 `nsys` 热点剖析与全四阶段 `P0 → P3`（`ADR-044` / `ADR-045` / `ADR-046`）闭环实测验收（`Q8_0` 达 `256.80 pp / 33.49–34.32 tg / 0.84 tok/J / 147.20 s` 冷加载；`UD-Q4_K_XL` 甜点档达 `289.68 pp / 42.18–43.70 tg / 1.05–1.20 tok/J / 109.38 s`、`9.35 GiB` 私有脏内存，全面领先 `llama.cpp b12973 -ncmoe 19` `1.50×–2.46×`，`tm-models` CPU 单次派发 `0-ULP` 提速 `1.18×`）** |
| [27-qwen4-35b-a3b-q8-blackwell-comparison-and-roadmap.md](27-qwen4-35b-a3b-q8-blackwell-comparison-and-roadmap.md) | **Qwen4-35B-A3B Q8_0（59.99 GB）Colab RTX PRO 6000 Blackwell（96 GB `sm_120`）十大引擎同机实测对比、`nsys` 剖析与 `ADR-047`（`B-P0 → B-P2`）闭环验收（`5/5` `sm_120` 门禁与 6 路 128-token `0-ULP` 确定性全绿；Prefill 提速 **`1.37×–2.27×`** 至 `3,144.8 / 912.5–1,667.0 tok/s`，Pure `Q8_0-KV` 达 **`181.8–185.9 tok/s`** 省 `13.66 GiB` RSS，内置 `MTP k=1/2/3` 达 **`244.4–291.5 tok/s`** 全面反超 `llama.cpp`，外挂 `MTP k=3` 峰值 **`293.47 tok/s` / `1,059.5 GB/s` / `1.26 tok/J`** 登顶十大框架）** |
| [28-qwen4-35b-a3b-q8-t4-12gb-3tier-storage.md](28-qwen4-35b-a3b-q8-t4-12gb-3tier-storage.md) | **Qwen4-35B-A3B Q8_0（59.99 GB）Colab Tesla T4（15 GB VRAM + 12.67 GiB DRAM，零 Swap）真三级存储（`VRAM + DRAM DEVICEMAP + DISK O_DIRECT`，`ADR-048`）研究与 11 组受控消融实测（四模式 `0-ULP` 与 45 轮贪心哈希 100% 一致、全程 `Swap = 0 B` 最低空闲 `1.84 GiB`；`auto` 排布 `86 VRAM + 72 DRAM + 96 DISK` 冷加载 `116.4 s`、收敛解码达 `p_code 18.41 / p_math 17.05 tok/s` 领先同机 CPU `mmap` `38.0×–42.8×`；SLRU 动态晋升提速 `10.5×–17.2×` 且磁盘读量降 `13.1×–43.4×`、`RAM=0` 仅占 `0.13 GiB` 私有脏内存）** |
| [29-qwen4-35b-a3b-ud-q8kxl-t4-strata-comparison.md](29-qwen4-35b-a3b-ud-q8kxl-t4-strata-comparison.md) | **Qwen4-35B-A3B UD-Q8_K_XL（62.29 GB）Colab Tesla T4 15GB：`Strata v0.2.28` 与 `tinymodel` 对比及 `ADR-050` 可选 CPU 混合未命中专家池（v1→v2 消融）实测验收（全程 `Swap = 0 B`、`reused = 0`；51 GiB 档 `ADR-050 v2` 在保持默认 `0-ULP` 关闭前提下，开启 `--hybrid-cpu-miss=auto/cpu` 使冷缓存 4/4 全胜提速 **`+11.5%..+28.0%`**［均值 `+18.7%`］、同序列稳态达 `p_math 32.97 (+12.8%) / p_json 31.03 tok/s (+21.4%)` 省 `8.04 GiB` RSS 且保留原生无损 `BF16`；`12gb_3tier` 自动跳过恢复 `23.73 tok/s` `0-ULP`；含六大固定设备分析）** |
| [poc/](poc/) | Rust NEON intrinsics 早期实测源码（`dot.rs`、`asm.rs`、`mmasm.rs` 等） |
