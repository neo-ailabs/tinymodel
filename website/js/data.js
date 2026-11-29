export const I18N = {
  zh: {
    "nav.profiles": "硬件分档",
    "nav.models": "模型与微调",
    "nav.benchmarks": "实测性能",
    "nav.architecture": "系统架构",
    "nav.quickstart": "快速开始",
    "hero.eyebrow": "Rust Stable · CPU / Metal / Vulkan / CUDA · MIT / Apache-2.0",
    "hero.title_1": "一套纯 Rust 代码，覆盖",
    "hero.title_highlight": "512MB 树莓派到旗舰 GPU 主机",
    "hero.sub": "轻量、确定性的端侧与全场景 LLM 推理及微调引擎。推理热路径零堆分配，原生支持主流稠密架构、线性注意力混合模型、26B–120B 稀疏 MoE 三层卸载、多模态视觉与端侧 QLoRA 微调。",
    "hero.cta_start": "生成运行命令",
    "hero.cta_bench": "查看真机实测",
    "hero.cta_repo": "GitHub 仓库",
    "kpi.1.label": "35B MoE CUDA 投机解码",
    "kpi.1.desc": "Qwen3.6-35B Q8_0 图捕获解码；30.6 GiB 显存卸载模式达 109.6 tok/s",
    "kpi.2.label": "8GB 独显流畅跑 26B MoE",
    "kpi.2.desc": "T1000 8GB + 16GB 内存零读盘运行 Inkling-2 26B UD-Q4_K_M",
    "kpi.3.label": "跨平台 Vulkan 加速",
    "kpi.3.desc": "预编译 SPIR-V 零 SDK 依赖，RX 9060 XT 解码最高达 ROCm HIP 的 226%",
    "kpi.4.label": "micro 极简静态二进制",
    "kpi.4.desc": "512MB Zero 2W 纯 NEON 查表；Pixel 8 跑 Gemma 4 E2B 仅占 1.47 GiB",
    "profiles.tag": "Hardware Profiles",
    "profiles.title": "三档硬件精准裁剪",
    "profiles.desc": "通过编译期特性裁剪与运行时指令集自动分派，适配微控制器级 Linux 板卡、移动终端与桌面/服务器显卡。",
    "models.tag": "Models & Capabilities",
    "models.title": "模型架构、多模态与端侧微调",
    "models.desc": "手写零分配推理算子与确定性投机解码，配套 100% safe Rust 端侧 QLoRA 训练闭环。",
    "bench.tag": "Benchmarks",
    "bench.title": "真机实测表现",
    "bench.desc": "所有指标均按仓库基准协议在同一硬件上实测，保证多步数值精度与贪心解码确定性。",
    "arch.tag": "Architecture",
    "arch.title": "清晰模块化的 Rust 分层架构",
    "arch.desc": "将 unsafe 严格限制在底层内核、GPU 驱动与 mmap 边界内，上层模型、会话与训练管线保持纯安全 Rust。",
    "cli.tag": "Quickstart",
    "cli.title": "快速生成 CLI 命令",
    "cli.desc": "选择使用场景、硬件后端与示例模型，一键复制编译与运行命令。",
    "cli.mode": "功能子命令",
    "cli.backend": "计算后端",
    "cli.model": "示例模型",
    "cli.opt": "可选特性",
    "copy": "复制",
    "copied": "已复制到剪贴板",
    "footer.license": "MIT OR Apache-2.0 双许可开源",
    "footer.docs": "架构设计",
    "footer.roadmap": "路线图",
    "footer.decisions": "决策记录",
    "footer.testing": "测试协议"
  },
  en: {
    "nav.profiles": "Profiles",
    "nav.models": "Models & QLoRA",
    "nav.benchmarks": "Benchmarks",
    "nav.architecture": "Architecture",
    "nav.quickstart": "Quickstart",
    "hero.eyebrow": "Rust Stable · CPU / Metal / Vulkan / CUDA · MIT / Apache-2.0",
    "hero.title_1": "One Pure Rust Codebase Across",
    "hero.title_highlight": "512MB Pi Zero 2W to Desktop & Server GPUs",
    "hero.sub": "A lightweight, deterministic LLM inference and fine-tuning engine. Zero heap allocations on the decode hot path, supporting dense LLMs, hybrid linear-attention models, 3-tier 26B–120B sparse MoE offloading, multimodal vision, and safe-Rust QLoRA.",
    "hero.cta_start": "Command Builder",
    "hero.cta_bench": "View Benchmarks",
    "hero.cta_repo": "GitHub Repo",
    "kpi.1.label": "35B MoE CUDA Speculative",
    "kpi.1.desc": "Graphed MTP on Qwen3.6-35B Q8_0; 109.6 tok/s in 30.6 GiB VRAM via DDR cache",
    "kpi.2.label": "26B MoE on 8GB GPU",
    "kpi.2.desc": "Zero-SSD-I/O Inkling-2 26B UD-Q4_K_M on T1000 8GB + 16GB DDR4 RAM",
    "kpi.3.label": "Cross-Vendor Vulkan",
    "kpi.3.desc": "Zero-SDK precompiled SPIR-V; up to 2.26× faster decode than ROCm HIP on RX 9060 XT",
    "kpi.4.label": "micro Static Binary",
    "kpi.4.desc": "ARMv8.0 LUT on 512MB Zero 2W; Gemma 4 E2B runs in 1.47 GiB RSS on Pixel 8",
    "profiles.tag": "Hardware Profiles",
    "profiles.title": "Three Tailored Hardware Profiles",
    "profiles.desc": "Compile-time feature flags plus runtime SIMD & GPU dispatch from ultra-low-power SBCs to flagship GPUs.",
    "models.tag": "Models & Capabilities",
    "models.title": "Model Families, Vision & On-Device QLoRA",
    "models.desc": "Hand-written zero-allocation forward passes, deterministic speculative decoding, and safe-Rust QLoRA training.",
    "bench.tag": "Benchmarks",
    "bench.title": "Verified Hardware Benchmarks",
    "bench.desc": "Measured on real devices under our reproducible benchmark protocol with strict parity and determinism gates.",
    "arch.tag": "Architecture",
    "arch.title": "Clean, Modular Rust Architecture",
    "arch.desc": "Unsafe code strictly isolated to SIMD, GPU driver, FFI, and mmap boundaries; models, runtime, and training stay 100% safe Rust.",
    "cli.tag": "Quickstart",
    "cli.title": "Interactive CLI Command Builder",
    "cli.desc": "Pick your subcommand, backend, and model to generate copy-ready build and run commands.",
    "cli.mode": "Subcommand",
    "cli.backend": "Backend",
    "cli.model": "Sample Model",
    "cli.opt": "Option",
    "copy": "Copy",
    "copied": "Copied to clipboard",
    "footer.license": "Dual-licensed under MIT OR Apache-2.0",
    "footer.docs": "Architecture",
    "footer.roadmap": "Roadmap",
    "footer.decisions": "Decisions",
    "footer.testing": "Testing"
  }
};

export const PROFILES = [
  {
    id: "micro",
    badge: "profile: micro",
    scale: "≤ 0.5B",
    featured: false,
    zh: {
      title: "极低功耗微型设备",
      specs: [
        ["目标内存", "512 MB（可用 ~350 MB）"],
        ["计算指令", "纯 ARMv8.0 NEON 查表内核"],
        ["关键优化", "Q2_0 / TQ2_0 低比特 + 词表裁剪"],
        ["二进制体积", "1.18 MiB 纯静态 musl ELF"]
      ],
      devices: ["Pi Zero 2W", "Pi 3 / 4B", "4×A510 实测 20.9 tok/s"]
    },
    en: {
      title: "Ultra-Low-Power Micro SBCs",
      specs: [
        ["Memory", "512 MB (~350 MB usable)"],
        ["Compute", "Pure ARMv8.0 NEON LUT kernels"],
        ["Key Tech", "Q2_0 / TQ2_0 low-bit + Vocab pruning"],
        ["Binary Size", "1.18 MiB static musl ELF"]
      ],
      devices: ["Pi Zero 2W", "Pi 3 / 4B", "4×A510: 20.9 tok/s"]
    },
    cmd: "cargo zigbuild --release --target aarch64-unknown-linux-musl --no-default-features --features micro"
  },
  {
    id: "edge",
    badge: "profile: edge",
    scale: "≤ 5B",
    featured: false,
    zh: {
      title: "手机与 ARM 边缘开发板",
      specs: [
        ["目标内存", "4 – 16 GB（RK3588 可至 32 GB）"],
        ["计算后端", "NEON dotprod / i8mm + Mali / V3DV Vulkan"],
        ["关键优化", "零膨胀 Q4_0x4 重排 + Q8_0 KV 量化"],
        ["真机表现", "Pixel 8 带宽利用率 90.9%，脏内存 <56 MiB"]
      ],
      devices: ["Google Pixel 8", "Rockchip RK3588", "Raspberry Pi 5"]
    },
    en: {
      title: "Phones & ARM Edge SBCs",
      specs: [
        ["Memory", "4 – 16 GB (up to 32 GB on RK3588)"],
        ["Backends", "NEON dotprod / i8mm + Mali / V3DV Vulkan"],
        ["Key Tech", "Zero-bloat Q4_0x4 + Q8_0 KV cache"],
        ["Verified", "Pixel 8 90.9% BW util, <56 MiB dirty RAM"]
      ],
      devices: ["Google Pixel 8", "Rockchip RK3588", "Raspberry Pi 5"]
    },
    cmd: "cargo zigbuild --release --target aarch64-unknown-linux-musl --features edge"
  },
  {
    id: "host",
    badge: "profile: host",
    scale: "≤ 9B & 26B–120B MoE",
    featured: true,
    zh: {
      title: "Apple Silicon 与独显工作站/服务器",
      specs: [
        ["适用内存", "8 GB 独显 + 16 GB 内存 起"],
        ["计算后端", "CUDA / Vulkan CoopMat / Metal / AVX2"],
        ["关键优化", "Tensor Core + CudaGraph + 三层零 Swap 卸载"],
        ["全栈能力", "神经投机解码、多模态 ViT、GPU QLoRA"]
      ],
      devices: ["NVIDIA Turing–Blackwell", "AMD RDNA3 / RDNA4", "Apple M4"]
    },
    en: {
      title: "Apple Silicon & Desktop / Server GPUs",
      specs: [
        ["Memory", "From 8 GB VRAM + 16 GB RAM upward"],
        ["Backends", "CUDA / Vulkan CoopMat / Metal / AVX2"],
        ["Key Tech", "Tensor Core + CudaGraph + 3-Tier MoE Offload"],
        ["Full Stack", "Neural Speculative, Vision ViT, GPU QLoRA"]
      ],
      devices: ["NVIDIA Turing–Blackwell", "AMD RDNA3 / RDNA4", "Apple M4"]
    },
    cmd: "cargo build --release --features \"vulkan,cuda\""
  }
];

export const MODELS = [
  {
    kicker: "Dense LLMs",
    status: "CPU · Metal · Vulkan · CUDA",
    zh: {
      title: "主流稠密模型全覆盖",
      desc: "原生支持 Llama、Qwen2 / 2.5 / 3、SmolLM2 / 3、Phi-3 / 4-mini、Mistral、OLMo 2 / 3、Granite 与 EXAONE，配套 Q8_0 KV 量化省 45% 内存。",
      tags: ["10+ 家族", "Q4_0x4 零膨胀", "Q8_0 KV"]
    },
    en: {
      title: "10+ Mainstream Dense Families",
      desc: "First-class Llama, Qwen2 / 2.5 / 3, SmolLM2 / 3, Phi-3 / 4-mini, Mistral, OLMo 2 / 3, Granite, and EXAONE with Q8_0 KV cache quantization.",
      tags: ["10+ Families", "Zero-Bloat Q4_0x4", "Q8_0 KV"]
    }
  },
  {
    kicker: "Linear & SSM",
    status: "GDN · ShortConv · Mamba-2",
    zh: {
      title: "线性注意力与状态空间混合模型",
      desc: "支持 Qwen3.5 (Gated DeltaNet)、LFM2 / LFM3 短卷积混合，以及 Mamba-2 / Nemotron-H / Falcon-H1 / GraniteHybrid 状态空间模型与前缀检查点。",
      tags: ["Qwen3.5 GDN", "Mamba-2", "LRU 前缀缓存"]
    },
    en: {
      title: "Linear-Attention & SSM Hybrids",
      desc: "Supports Qwen3.5 (Gated DeltaNet), LFM2 / LFM3 short convolutions, and Mamba-2 / Nemotron-H / Falcon-H1 / GraniteHybrid with prefix checkpoints.",
      tags: ["Qwen3.5 GDN", "Mamba-2", "Prefix Cache"]
    }
  },
  {
    kicker: "Edge Memory Saver",
    status: "PLE mmap · Shared KV",
    zh: {
      title: "Gemma 2 / 3 / 4 端侧低内存引擎",
      desc: "262k 大词表逐层词嵌入保持 mmap 原位按需单行读取，立省约 1.2 GB 内存；完整支持滑动窗口注意力与跨层共享 KV。",
      tags: ["Gemma 4 E2B", "RSS 1.47 GiB", "原位 mmap"]
    },
    en: {
      title: "Gemma 2 / 3 / 4 Low-Memory Engine",
      desc: "Reads 262k per-layer embeddings on demand from mmap (~1.2 GB saved), with full sliding-window attention and cross-layer shared KV.",
      tags: ["Gemma 4 E2B", "1.47 GiB RSS", "On-Demand mmap"]
    }
  },
  {
    kicker: "26B–120B Sparse MoE",
    status: "VRAM + RAM + NVMe Tiered",
    zh: {
      title: "大规模稀疏 MoE 与神经投机解码",
      desc: "支持 Qwen3.6-35B (+MTP)、Inkling-2-Mini 26B (+DSpark)、Qwen3.8 双分片直读、Hy4-Flash (吸收式 MLA + DFly2) 及中小型 MoE，自适应三层存储零 Swap 调度。",
      tags: ["239.4 tok/s", "8GB 独显可跑 26B", "NVFP4 / Q2_0"]
    },
    en: {
      title: "Large Sparse MoEs & Neural Speculation",
      desc: "Runs Qwen3.6-35B (+MTP), Inkling-2-Mini 26B (+DSpark), Qwen3.8 2-shard GGUF, Hy4-Flash (Absorbed MLA + DFly2) & smaller MoEs with 3-tier zero-swap scheduling.",
      tags: ["239.4 tok/s", "26B on 8GB GPU", "NVFP4 / Q2_0"]
    }
  },
  {
    kicker: "Multimodal Vision",
    status: "Staged --mmproj",
    zh: {
      title: "轻量级多模态视觉编码器",
      desc: "零外部重依赖兼容 GGUF mmproj，支持 SigLIP、Qwen2.5 / 3-VL 3D 时序卷积、Pixtral 与 SmolVLM，视觉编码完成后可立即释放权重内存。",
      tags: ["SigLIP", "Qwen-VL", "阶段内存释放"]
    },
    en: {
      title: "Multimodal Vision Encoder",
      desc: "Zero-dependency GGUF mmproj support for SigLIP, Qwen2.5 / 3-VL, Pixtral, and SmolVLM with staged weight release right after image encoding.",
      tags: ["SigLIP", "Qwen-VL", "Staged Free"]
    }
  },
  {
    kicker: "Safe Rust Training",
    status: "LoRA · QLoRA · MTP",
    zh: {
      title: "动态 LoRA 与端侧 QLoRA 微调",
      desc: "支持 GGUF LoRA 动态缩放挂载与无损合并；100% safe Rust 手写逐层激活重算 QLoRA（覆盖稠密、GDN、PLE、Mamba-2 与 MoE）及 GPU 反向加速。",
      tags: ["Safe Rust", "全架构 QLoRA", "MTP 训练"]
    },
    en: {
      title: "Dynamic LoRA & Safe-Rust QLoRA",
      desc: "Runtime GGUF LoRA mounting and lossless merge, plus 100% safe-Rust activation-recomputed QLoRA across Dense, GDN, PLE, Mamba-2, and MoE.",
      tags: ["Safe Rust", "Full-Arch QLoRA", "MTP Train"]
    }
  }
];

export const BENCHMARKS = {
  cuda: {
    zh: {
      label: "NVIDIA GPU (CUDA)",
      note: "覆盖旗舰 RTX PRO 6000 Blackwell (98 GiB) 到主流受限显存工作站 T1000 8GB + 16GB DDR4 的同机实测（单位 tok/s）。",
      baseName: "优化前 / 对照基线"
    },
    en: {
      label: "NVIDIA GPU (CUDA)",
      note: "Measured from flagship RTX PRO 6000 Blackwell (98 GiB) down to 8GB T1000 + 16GB DDR4 workstations (tok/s).",
      baseName: "Baseline"
    },
    rows: [
      { model: "Qwen3.6-35B-A3B Q8_0 (+内置 MTP)", sub: "RTX PRO 6000 · Decode tg128", tm: 239.4, base: 124.0, baseLabel: "单步基线", ratio: "1.93×" },
      { model: "Qwen3.6-35B-A3B Q8_0 (Prefill)", sub: "RTX PRO 6000 · pp512 Tensor Core", tm: 2579.8, base: 413.5, baseLabel: "初版 CUDA", ratio: "6.24×" },
      { model: "Qwen3.6-35B Q8_0 (30.6G 显存卸载)", sub: "10 层 DDR 卸载 + 64 槽热专家缓存", tm: 109.6, base: 71.2, baseLabel: "无缓存卸载", ratio: "+54.0%" },
      { model: "Inkling-2-Mini 26B UD-Q4_K_M", sub: "T1000 8GB + 16GB DDR4 · 零读盘 Decode", tm: 8.05, base: 4.89, baseLabel: "同机 Q8_0", ratio: "+64.6%" }
    ]
  },
  vulkan: {
    zh: {
      label: "AMD / 跨平台 (Vulkan)",
      note: "预编译 SPIR-V 1.2 + Cooperative Matrix，同机对比 ROCm 7.1.1 HIP 与优化前基线（单位 tok/s）。",
      baseName: "ROCm HIP / 基线"
    },
    en: {
      label: "AMD / Cross-Vendor (Vulkan)",
      note: "Precompiled SPIR-V 1.2 + Cooperative Matrix vs same-machine ROCm 7.1.1 HIP & baselines (tok/s).",
      baseName: "ROCm HIP / Base"
    },
    rows: [
      { model: "SmolLM2-360M Q4_0", sub: "AMD RX 9060 XT · Decode tg128", tm: 608.8, base: 269.5, baseLabel: "ROCm HIP", ratio: "225.9%" },
      { model: "Qwen3.5-0.8B Q4_0 (GDN)", sub: "AMD RX 9060 XT · Decode tg128", tm: 366.5, base: 168.3, baseLabel: "ROCm HIP", ratio: "217.8%" },
      { model: "Qwen3.5-2B Q4_0 (GDN)", sub: "AMD RX 9060 XT · Decode tg128", tm: 184.5, base: 134.3, baseLabel: "ROCm HIP", ratio: "137.4%" },
      { model: "Inkling-2-Mini 26B Q8_0", sub: "T1000 8GB + 16GB DDR4 + NVMe 三层流式", tm: 5.35, base: 4.32, baseLabel: "初版三层基线", ratio: "+23.8%" }
    ]
  },
  m4: {
    zh: {
      label: "Apple M4 (Metal & CPU)",
      note: "Apple M4 16GB macOS 同机对比 llama.cpp（单位 tok/s）。",
      baseName: "llama.cpp"
    },
    en: {
      label: "Apple M4 (Metal & CPU)",
      note: "Same-machine comparison against llama.cpp on Apple M4 16GB macOS (tok/s).",
      baseName: "llama.cpp"
    },
    rows: [
      { model: "SmolLM2-360M Q4_0", sub: "M4 CPU · Decode tg128", tm: 270.5, base: 254.5, baseLabel: "llama.cpp", ratio: "106.3%" },
      { model: "Qwen3.5-0.8B Q4_0 (GDN)", sub: "M4 Metal · Decode tg128", tm: 129.0, base: 129.6, baseLabel: "llama.cpp Metal", ratio: "99.5%" },
      { model: "Llama-3.2-1B Q4_0", sub: "M4 Metal · Decode tg128", tm: 108.8, base: 115.1, baseLabel: "llama.cpp Metal", ratio: "94.5%" },
      { model: "Gemma 4 E2B (PLE)", sub: "M4 Metal · Decode tg128", tm: 52.3, base: 55.1, baseLabel: "llama.cpp Metal", ratio: "95.0%" }
    ]
  },
  edge: {
    zh: {
      label: "Pixel 8 & 端侧设备",
      note: "Google Pixel 8 (Tensor G3) 真机实测与 micro 极低功耗档表现（单位 tok/s）。",
      baseName: "llama.cpp / 目标线"
    },
    en: {
      label: "Pixel 8 & Micro Edge",
      note: "Measured on Google Pixel 8 (Tensor G3) and 4×Cortex-A510 micro profile (tok/s).",
      baseName: "llama.cpp / Target"
    },
    rows: [
      { model: "Gemma 4 E2B (PLE)", sub: "Pixel 8 CPU · pp512 (总 RSS 1.47 GiB)", tm: 121.9, base: 103.3, baseLabel: "llama.cpp --repack 0", ratio: "118.0%" },
      { model: "SmolLM2-360M Q4_0x4", sub: "Pixel 8 CPU · Decode tg64", tm: 103.95, base: 98.2, baseLabel: "llama.cpp KleidiAI", ratio: "105.9%" },
      { model: "Llama-3.2-1B Q4_0x4", sub: "Pixel 8 CPU · pp512 (省 810 MiB 内存)", tm: 93.3, base: 60.0, baseLabel: "llama.cpp --repack 0", ratio: "155.5%" },
      { model: "SmolLM2-360M Q2_0 (micro)", sub: "4×A510 小核 · 峰值 RSS <200 MiB", tm: 20.92, base: 5.0, baseLabel: "micro 目标线", ratio: "4.18×" }
    ]
  }
};

export const ARCH_HIGHLIGHTS = {
  zh: [
    {
      title: "推理热路径零堆分配与 0-ULP 对齐门禁",
      desc: "所有运行缓冲在加载期由静态 Arena 一次性切分；每个新增 SIMD 内核均配备标量参考实现、0-ULP 逐位对齐测试与微基准。"
    },
    {
      title: "循环感知三层存储调度（VRAM + RAM + NVMe）",
      desc: "自动优先将高频循环核心层驻留显存与大页内存，利用零拷贝 PCIe DEVICEMAP 与 O_DIRECT 异步并发，在受限硬件上消除 Swap 抖动。"
    },
    {
      title: "跨硬件零膨胀量化与确定性投机解码",
      desc: "支持 Q4_0x4 原位重排、NVFP4、Q2_0/TQ2_0 查表等十余种量化格式，内置 MTP / DSpark / DFly2 投机验证且保证贪心输出严格一致。"
    }
  ],
  en: [
    {
      title: "Zero-Allocation Hot Path & 0-ULP Parity Gates",
      desc: "All decode buffers are carved once from a static Arena at load time; every SIMD kernel ships with a scalar reference, 0-ULP test, and microbenchmark."
    },
    {
      title: "Loop-Aware 3-Tier Scheduling (VRAM + RAM + NVMe)",
      desc: "Prioritizes looped core layers in VRAM and huge-page RAM while overlapping zero-copy PCIe DEVICEMAP and O_DIRECT reads without swap thrashing."
    },
    {
      title: "Zero-Bloat Quantization & Deterministic Speculation",
      desc: "Spans Q4_0x4, NVFP4, Q2_0/TQ2_0 LUTs, and K-quants with built-in MTP / DSpark / DFly2 speculative verification preserving exact greedy outputs."
    }
  ]
};
