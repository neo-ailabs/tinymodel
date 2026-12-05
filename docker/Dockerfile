# Offline-ready slim CUDA + CPU inference server image for tinymodel
# - Zero CUDA Toolkit runtime bloat: `tm-cuda` embeds `compute_75` (RTX 2080 Ti / T4 Turing)
#   and `compute_80` (Ampere / Ada / Blackwell) PTX directly in the binary and dynamically
#   `dlopen`s `libcuda.so.1` injected by `nvidia-container-toolkit` (`docker run --gpus all`).
# - Uses locally cached `ubuntu:24.04` (glibc 2.39) with zero network access required.
FROM ubuntu:24.04

LABEL org.opencontainers.image.title="tinymodel" \
      org.opencontainers.image.description="Rust LLM OpenAI-compatible inference server (CUDA sm_75/sm_80+ & CPU AVX2) for Qwen4-35B-A3B Q8" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LANG=C.UTF-8 \
    HOST=0.0.0.0 \
    PORT=8080 \
    BACKEND=auto \
    CTX_SIZE=8192 \
    KV_TYPE=q8_0 \
    SPEC_MODE=off \
    PREFIX_CACHE_MIB=64

COPY target/release/tinymodel /usr/local/bin/tinymodel
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN chmod 0755 /usr/local/bin/tinymodel /usr/local/bin/entrypoint.sh \
    && mkdir -p /models

EXPOSE 8080
VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/${PORT:-8080} && printf 'GET /health HTTP/1.0\\r\\nHost: localhost\\r\\n\\r\\n' >&3 && head -n 1 <&3 | grep -q '200'"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
