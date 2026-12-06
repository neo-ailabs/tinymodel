# 运行时环境变量登记表（`SETTINGS.md`）

本文件按 `AGENTS.md` §6 登记 `tinymodel` 中所有可配置环境变量、默认值、用途与状态。原则上尽量少加开关，所有开关必须保持确定性与向后兼容默认行为。

| 环境变量 | 默认值 | 适用后端 / Crate | 用途说明 | 状态 |
|---|---|---|---|---|
| `TM_FORCE_ISA` | 未设置（自动按 CPU 硬件能力选择最宽 ISA） | `tm-cpu` | 强制降档 CPU 内核分派表（可选值：`generic`、`neon`、`dotprod`、`i8mm`、`avx2`、`avx512vnni`），用于对齐测试与跨档位基准对比 | Active |
| `TM_CUDA_DEVICE` | 未设置（默认设备 `0`） | `tm-cuda` | 按设备序号或 GPU 名称子串选择 CUDA 设备 | Active |
| `TM_CUDA_MOE_HOST_OFFLOAD` | 未设置（VRAM 充足时 `0` 层；VRAM 不足时自动计算最少卸载层数） | `tm-cuda` | 控制稀疏 MoE 专家权重（`ffn_{gate,up,down}_exps`）通过 `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP)` 驻留主机锁页 DDR 并由 GPU PCIe/C2C 零拷贝按需读取的层数：`0`/`off` 禁用，`all` 卸载全部 MoE 层，或填正整数 `N` 卸载末尾 `N` 层 | Active |
| `TM_CUDA_MOE_CACHE_EXPERTS` | 未设置（`LlamaCudaRunner` 默认 `0`；`Inkling2CudaRunner` 自动按剩余显存分配 `0` 或 `≥2` 槽/层） | `tm-cuda` | 为零拷贝主机 DDR（`DEVICEMAP`）卸载的稀疏 MoE 层在 VRAM 中分配 `K` 个热点专家槽位（`0`/`off` 禁用，`0..=n_expert`），由捕获安全的频率衰减老化内核 `moe_cache_tick_promote` 自动将高频专家异步拉入 VRAM 槽位，保持 `0-ULP` 逐位无损并降低 PCIe 往返带宽（`ADR-039` 已扩展至 `Inkling2CudaRunner`） | Active |
| `TM_VK_DEVICE` | 未设置（优先独立 GPU，其次集成 GPU） | `tm-vulkan` | 按设备序号或 Vulkan 设备名子串选择 GPU | Active |
| `TM_VK_DP4A` | `auto` | `tm-vulkan` | 控制 Vulkan INT8 DP4A 解码内核开关（`auto` / `force` / `off`） | Active |
| `TM_INKLING2_RAM_MIB` | 未设置（按系统可用内存与安全水位自动规划） | `tm-models` | 显式指定 `Inkling-2-Mini` 循环感知主机 RAM 专家层预算（单位 MiB），其余外层自动走 NVMe `O_DIRECT` 流式按需读取 | Active |
| `TM_INKLING2_CACHE_EXPERTS` | 未设置（自动利用剩余分段 RAM 预算分配 `0..=32` 槽位/层） | `tm-models` | 为每个 `NvmeDirect` 外层 MoE 分配频率衰减老化（LFU-aging）热点专家主机 RAM 缓存槽位数（`0` 禁用），保持 `0-ULP` 逐位一致并消除高频专家重复 SSD 读取 | Active |
| `TM_CUDA_INKLING2_VRAM_MIB` | 未设置（自动按可用 VRAM 减去安全余量） | `tm-cuda` | 显式覆盖 `Inkling2CudaRunner` 三级（VRAM + `DEVICEMAP` 零拷贝主机 RAM + NVMe `O_DIRECT`）循环感知专家放置的 VRAM 预算（单位 MiB） | Active |
| `TM_CUDA_HYBRID_GPU_EXPS` | 未设置（独立 PCIe GPU 默认 `2`） | `tm-cuda` | 在 `Inkling2CudaRunner` 混合分级模式下，控制每个零拷贝 `DEVICEMAP` 主机 RAM 专家层由 GPU PCIe 并行分担的 top-k 专家槽位数（其余 `k - k_gpu` 个专家同时在 CPU DDR 上运行） | Active |
| `TM_CUDA_PREFILL_STAGE_SLOTS` | 未设置（自动利用层放置后剩余 VRAM，最多 `64` 槽；`<4` 槽时禁用） | `tm-cuda` | 控制 `Inkling2CudaRunner` `DEVICEMAP` 主机专家层在 `n_tok >= 16` 预填充时使用的 VRAM 波次暂存槽位数：`0` 禁用（回退旧 GPU+CPU 拆分路径），正整数 `N` 强制使用 `min(N, 64)` 槽 | Active |
| `TM_CUDA_MOE_RAM_MIB` | 未设置（`auto`：按系统 `MemAvailable` 自动扣除 `1.5–2.5 GiB` 安全水位规划 Tier-2 `DEVICEMAP` 预算） | `tm-cuda` | `ADR-048` 三级存储（`VRAM + DRAM DEVICEMAP + DISK O_DIRECT`）主机锁页内存上限（单位 MiB，支持小数）：`0`/`off` 禁用 Tier-2 仅走 `VRAM + DISK` 零拷贝流式读取，`auto` 自动探测物理内存防 Swap / OOM，正数 `M` 显式指定 Tier-2 DRAM 预算（硬受物理安全余量封顶） | Active |
| `TM_CUDA_MOE_TIER3_PROMOTE` | `1`（默认开启 SLRU 动态晋升） | `tm-cuda` | 控制 `ADR-048` 三级存储中 Tier-3（`DISK O_DIRECT`）冷专家向 Tier-2（`DEVICEMAP` DRAM）的频率门控预填充预热与 SLRU 试用环动态晋升开关：`0`/`off` 禁用（冷专家仅通过锁页暂存波次流式计算，不改写 Tier-2 驻留表） | Active |
| `TM_CUDA_HYBRID_CPU_MISS` | 未设置（默认关闭，保持 `0-ULP` 纯 GPU 确定性） | `tm-cuda` / `tm-cli` | `ADR-050` 可选 `CudaGraphExec` 兼容 CPU 混合未命中专家池（也可通过 `--hybrid-cpu-miss[=<mode>]` 开启）：将溢出到 `DEVICEMAP` 主机内存的未命中稀疏 MoE 专家分流至每核 1:1 绑定 + `spin_hold` 的 CPU SIMD 线程池并发计算。支持 `1`/`auto`（`1/3` GPU + `2/3` CPU）、`cpu`/`all`（全 CPU `0/1`）、`half`（`1/2`）、`quarter`（`1/4`）或 `A/B`，可附加 `+3tier`（3-Tier SSD 模式默认自动跳过，需此后缀强制启用）及 `:Nt` 线程数（如 `cpu:4t`、`1+3tier:2t`） | Active |
| `TM_API_KEY` | 未设置（默认无需鉴权，适合本机回环开发） | `tm-server` / `tm-cli` | 启用 `tinymodel serve` 的 `/v1/*` 路由 `Authorization: Bearer <TM_API_KEY>` 鉴权（`/health` 探针保持免鉴权）；未设置或为空串时关闭鉴权 | Active |

