#!/usr/bin/env bash
set -euo pipefail

BIN="/usr/local/bin/tinymodel"

# Direct pass-through for explicit tinymodel subcommands or shell debugging
if [ "$#" -gt 0 ]; then
    case "$1" in
        serve|run|chat|bench|probe|convert|lora-merge|finetune|train-mtp|-h|--help|-V|--version)
            exec "$BIN" "$@"
            ;;
        sh|bash|/bin/*|/usr/*)
            exec "$@"
            ;;
    esac
fi

# Auto-discover model file inside /models if MODEL_PATH is unset
MODEL_PATH="${MODEL_PATH:-}"
if [ -z "$MODEL_PATH" ]; then
    # Prefer shard-1 of multi-shard GGUF (e.g. Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf)
    MODEL_PATH="$(find /models -maxdepth 3 -type f -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -n 1 || true)"
fi
if [ -z "$MODEL_PATH" ]; then
    # Fallback to first non-MTP, non-mmproj GGUF
    MODEL_PATH="$(find /models -maxdepth 3 -type f -name '*.gguf' \
        ! -iname 'mtp-*' ! -iname '*mtp*.gguf' \
        ! -iname 'mmproj-*' ! -iname '*mmproj*.gguf' \
        2>/dev/null | sort | head -n 1 || true)"
fi
if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "[tinymodel-docker] ERROR: no GGUF model found in /models (and MODEL_PATH is unset)." >&2
    echo "[tinymodel-docker] Mount your model directory, e.g.:" >&2
    echo "  docker run --gpus all --ulimit memlock=-1:-1 --ipc=host -p 8080:8080 \\" >&2
    echo "    -v /path/to/Qwen4-35B-A3B-UD-Q8_K_XL:/models:ro tinymodel:cuda-offline" >&2
    exit 2
fi

BACKEND="${BACKEND:-auto}"
RESOLVED_BACKEND="$BACKEND"
if [ "$BACKEND" = "auto" ]; then
    if [ -e /dev/nvidiactl ] || [ -e /dev/nvidia0 ]; then
        RESOLVED_BACKEND="cuda"
    else
        RESOLVED_BACKEND="cpu"
        echo "[tinymodel-docker] NOTE: no /dev/nvidia* device detected; falling back to CPU backend (pass --gpus all on NVIDIA hosts)." >&2
    fi
fi

ARGS=(
    serve
    -m "$MODEL_PATH"
    --host "${HOST:-0.0.0.0}"
    --port "${PORT:-8080}"
    -c "${CTX_SIZE:-8192}"
    --kv-type "${KV_TYPE:-q8_0}"
    --prefix-cache-mib "${PREFIX_CACHE_MIB:-64}"
)

if [ -n "${MODEL_ID:-}" ]; then
    ARGS+=(--model-id "$MODEL_ID")
fi
if [ -n "${SLOTS:-}" ]; then
    ARGS+=(--slots "$SLOTS")
fi
if [ -n "${CHAT_TEMPLATE:-}" ]; then
    ARGS+=(--chat-template "$CHAT_TEMPLATE")
fi

# Auto-discover mmproj*.gguf inside /models unless MMPROJ_PATH is explicit or VISION=off
MMPROJ_PATH="${MMPROJ_PATH:-}"
if [ "${VISION:-auto}" != "off" ] && [ "${VISION:-auto}" != "0" ] && [ "${VISION:-auto}" != "false" ]; then
    if [ -z "$MMPROJ_PATH" ]; then
        MMPROJ_PATH="$(find /models -maxdepth 3 -type f \( -iname 'mmproj*.gguf' -o -iname '*mmproj*.gguf' \) 2>/dev/null | sort | head -n 1 || true)"
    fi
    if [ -n "$MMPROJ_PATH" ]; then
        if [ ! -f "$MMPROJ_PATH" ]; then
            echo "[tinymodel-docker] ERROR: MMPROJ_PATH='${MMPROJ_PATH}' does not exist." >&2
            exit 2
        fi
        ARGS+=(--mmproj "$MMPROJ_PATH")
    fi
else
    MMPROJ_PATH=""
fi

if [ -n "${THREADS:-}" ]; then
    ARGS+=(-t "$THREADS")
fi

if [ "$RESOLVED_BACKEND" = "cuda" ]; then
    MEMLOCK_KB="$(ulimit -l 2>/dev/null || echo "unknown")"
    if [ "$MEMLOCK_KB" != "unlimited" ] && [ "$MEMLOCK_KB" != "unknown" ]; then
        if [ "$MEMLOCK_KB" -lt 1048576 ] 2>/dev/null; then
            echo "[tinymodel-docker] WARNING: memlock ulimit is ${MEMLOCK_KB} KB; pass '--ulimit memlock=-1:-1 --ipc=host' so 128GB RAM can pin Tier-2 DEVICEMAP MoE experts cleanly." >&2
        fi
    fi
    ARGS+=(--cuda)
    if [ -n "${MTP_PATH:-}" ]; then
        ARGS+=(--mtp "$MTP_PATH" --draft-max "${DRAFT_MAX:-2}")
    elif [ "${SPEC_MODE:-off}" != "off" ]; then
        ARGS+=(--spec "${SPEC_MODE}" --draft-max "${DRAFT_MAX:-2}")
    fi
fi

echo "[tinymodel-docker] backend=${RESOLVED_BACKEND} model=${MODEL_PATH} mmproj=${MMPROJ_PATH:-none}" >&2
echo "[tinymodel-docker] exec: ${BIN} ${ARGS[*]} $*" >&2
exec "$BIN" "${ARGS[@]}" "$@"
