#!/usr/bin/env bash
# 一键启动 tinymodel 离线 Docker 推理服务（CUDA sm_75/sm_80+ & CPU，支持 Qwen4-35B-A3B Q8 + mmproj 多模态 + MTP）
# 用法: bash run-offline.sh [start|stop|logs|status] [选项...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE_NAME="${IMAGE_NAME:-tinymodel:cuda-offline}"
CONTAINER_NAME="${CONTAINER_NAME:-tinymodel-qwen4}"
HOST_PORT="${HOST_PORT:-8080}"
BACKEND="${BACKEND:-auto}"
CTX_SIZE="${CTX_SIZE:-8192}"
KV_TYPE="${KV_TYPE:-q8_0}"
VISION="${VISION:-auto}"
SPEC_MODE="${SPEC_MODE:-off}"
DRAFT_MAX="${DRAFT_MAX:-2}"
PREFIX_CACHE_MIB="${PREFIX_CACHE_MIB:-64}"
TM_API_KEY="${TM_API_KEY:-}"
TM_CUDA_MOE_RAM_MIB="${TM_CUDA_MOE_RAM_MIB:-}"
THREADS="${THREADS:-}"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-}"
MMPROJ_HOST_FILE="${MMPROJ_HOST_FILE:-}"
MTP_HOST_FILE="${MTP_HOST_FILE:-}"
MODEL_ID="${MODEL_ID:-}"
RELOAD="${RELOAD:-0}"
FOREGROUND="${FOREGROUND:-0}"
ACTION="start"

usage() {
  cat <<EOF
用法: bash $0 [start|stop|logs|status] [选项]

子命令:
  start                启动或重启离线容器（默认）
  status               查看容器运行状态与 /health 健康检查
  logs                 实时跟踪容器日志 (docker logs -f)
  stop                 停止并移除容器

常用选项（均可用同名环境变量覆盖）:
  --model-dir <目录>   模型目录（默认自动探测同级/上级、/opt/tinymodel、/opt/strata-qwen4、/data/models 下的 Qwen4-35B-A3B-UD-Q8_K_XL）
  --mmproj <文件>      显式指定视觉投影权重 mmproj*.gguf（默认自动发现模型目录或脚本旁的 mmproj*.gguf）
  --no-vision          关闭多模态视觉加载（等价于 VISION=off）
  --mtp                开启 Qwen4 MTP 贪心投机解码（SPEC_MODE=mtp，对 temperature=0 请求提速）
  --no-mtp             关闭 MTP（默认，为 22GB 显存留出更多热专家槽位）
  --mtp-file <文件>    显式指定外置 MTP GGUF（如 mtp-Qwen4-35B-A3B-Q8_0.gguf）
  --draft-max <1..3>   MTP 每步草稿长度（默认: ${DRAFT_MAX}）
  -p, --port <端口>    宿主机暴露端口（默认: ${HOST_PORT}）
  -c, --ctx <长度>     最大上下文长度（默认: ${CTX_SIZE}）
  --kv <q8_0|f16>      KV Cache 精度（默认: ${KV_TYPE}）
  --api-key <密钥>     启用 OpenAI Bearer 鉴权（TM_API_KEY，留空免鉴权）
  --ram-mib <值>       限制 Tier-2 DEVICEMAP 主机锁页内存上限（如 auto / 0 / 20480）
  --model-id <名称>    自定义 /v1/models 暴露的模型名
  --cpu                强制 CPU 推理模式（不挂载 GPU）
  -t, --threads <N>    CPU 线程数
  --name <容器名>      容器名称（默认: ${CONTAINER_NAME}）
  --reload             即使镜像已存在，也强制重新 docker load 同目录的离线 .tar.gz 归档
  --fg, --foreground   前台运行容器（退出自动 --rm），默认后台守护运行
  -h, --help           显示本帮助信息

示例:
  bash $0                                  # 默认一键启动（自动加载镜像、发现模型与 mmproj-BF16.gguf）
  bash $0 --reload                         # 升级镜像包后强制重新导入并重启
  bash $0 --mtp --ctx 16384 --port 8080    # 开启内置 MTP + 16K 上下文
  bash $0 --api-key sk-offline-123456      # 开启 Bearer API Key 鉴权
  bash $0 status                           # 检查服务状态与 vision=true
  bash $0 logs                             # 查看实时日志
  bash $0 stop                             # 停止服务
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    start|stop|logs|status)
      ACTION="$1"
      shift
      ;;
    --model-dir)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      MODEL_HOST_DIR="$2"
      shift 2
      ;;
    --mmproj)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      MMPROJ_HOST_FILE="$2"
      VISION="auto"
      shift 2
      ;;
    --no-vision)
      VISION="off"
      MMPROJ_HOST_FILE=""
      shift
      ;;
    --mtp)
      SPEC_MODE="mtp"
      shift
      ;;
    --no-mtp)
      SPEC_MODE="off"
      MTP_HOST_FILE=""
      shift
      ;;
    --mtp-file)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      MTP_HOST_FILE="$2"
      SPEC_MODE="mtp"
      shift 2
      ;;
    --draft-max)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      DRAFT_MAX="$2"
      shift 2
      ;;
    -p|--port)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      HOST_PORT="$2"
      shift 2
      ;;
    -c|--ctx)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      CTX_SIZE="$2"
      shift 2
      ;;
    --kv)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      KV_TYPE="$2"
      shift 2
      ;;
    --api-key)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      TM_API_KEY="$2"
      shift 2
      ;;
    --ram-mib)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      TM_CUDA_MOE_RAM_MIB="$2"
      shift 2
      ;;
    --model-id)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      MODEL_ID="$2"
      shift 2
      ;;
    --cpu)
      BACKEND="cpu"
      shift
      ;;
    -t|--threads)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      THREADS="$2"
      shift 2
      ;;
    --name)
      [ "$#" -ge 2 ] || { echo "[X] 缺少参数: $1" >&2; exit 2; }
      CONTAINER_NAME="$2"
      shift 2
      ;;
    --reload)
      RELOAD="1"
      shift
      ;;
    --fg|--foreground)
      FOREGROUND="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[X] 未知参数: $1（使用 --help 查看说明）" >&2
      exit 2
      ;;
  esac
done

case "${ACTION}" in
  stop)
    echo "==> 停止并移除容器: ${CONTAINER_NAME}"
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 && echo "已停止 ${CONTAINER_NAME}" || echo "容器 ${CONTAINER_NAME} 当前未运行"
    exit 0
    ;;
  logs)
    exec docker logs -f "${CONTAINER_NAME}"
    ;;
  status)
    docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    echo ""
    echo "==> GET http://127.0.0.1:${HOST_PORT}/health"
    if command -v curl >/dev/null 2>&1; then
      curl -fsS --max-time 5 "http://127.0.0.1:${HOST_PORT}/health" && echo "" || echo "[!] /health 暂不可达（模型可能仍在加载中，可运行: bash $0 logs）"
    else
      if exec 3<>"/dev/tcp/127.0.0.1/${HOST_PORT}" 2>/dev/null; then
        printf 'GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n' >&3
        cat <&3
        echo ""
        exec 3>&-
      else
        echo "[!] /health 暂不可达（模型可能仍在加载中，可运行: bash $0 logs）"
      fi
    fi
    exit 0
    ;;
esac

# 1. 若镜像不存在（或指定 --reload）则自动导入离线镜像包
if [ "${RELOAD}" = "1" ] || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  TAR_FILE=""
  for cand in \
    "${SCRIPT_DIR}/tinymodel-cuda-offline-amd64.tar.gz" \
    "$(dirname "${SCRIPT_DIR}")/tinymodel-cuda-offline-amd64.tar.gz"; do
    if [ -f "${cand}" ]; then
      TAR_FILE="${cand}"
      break
    fi
  done
  if [ -n "${TAR_FILE}" ]; then
    echo "==> 正在导入离线镜像: ${TAR_FILE} ..."
    docker load -i "${TAR_FILE}"
  else
    echo "[X] 未找到镜像 ${IMAGE_NAME}，也未在脚本目录找到 tinymodel-cuda-offline-amd64.tar.gz" >&2
    exit 1
  fi
fi

# 2. 自动定位模型目录
if [ -z "${MODEL_HOST_DIR}" ]; then
  for cand in \
    "${SCRIPT_DIR}/Qwen4-35B-A3B-UD-Q8_K_XL" \
    "$(dirname "${SCRIPT_DIR}")/Qwen4-35B-A3B-UD-Q8_K_XL" \
    "/opt/tinymodel/Qwen4-35B-A3B-UD-Q8_K_XL" \
    "/opt/strata-qwen4/Qwen4-35B-A3B-UD-Q8_K_XL" \
    "/data/models/Qwen4-35B-A3B-UD-Q8_K_XL" \
    "${HOME:-/root}/Qwen4-35B-A3B-UD-Q8_K_XL"; do
    if [ -d "${cand}" ] && find "${cand}" -maxdepth 2 -type f -name '*.gguf' \
        ! -iname 'mmproj*' ! -iname '*mmproj*.gguf' \
        ! -iname 'mtp-*' ! -iname '*mtp*.gguf' 2>/dev/null | grep -q .; then
      MODEL_HOST_DIR="${cand}"
      break
    fi
  done
fi

if [ -z "${MODEL_HOST_DIR}" ] || [ ! -d "${MODEL_HOST_DIR}" ]; then
  echo "[X] 未找到 GGUF 模型目录，请通过 --model-dir /path/to/Qwen4-35B-A3B-UD-Q8_K_XL 或 MODEL_HOST_DIR=... 指定。" >&2
  exit 1
fi
MODEL_HOST_DIR="$(cd "${MODEL_HOST_DIR}" && pwd)"

MODEL_FSTYPE="$(df -T "${MODEL_HOST_DIR}" 2>/dev/null | awk 'NR==2 {print $2}' || echo "")"
case "${MODEL_FSTYPE}" in
  fuseblk|ntfs|ntfs3|exfat|vfat|msdos)
    echo "[!] 提示: 模型目录 (${MODEL_HOST_DIR}) 当前位于 ${MODEL_FSTYPE}（可能是 U 盘），强烈建议先复制到本地 ext4/xfs NVMe SSD 以获得满速加载！"
    ;;
esac

# 3. 定位视觉权重 mmproj*.gguf（优先模型目录内部，其次脚本目录/上级目录外挂）
EXTRA_MOUNTS=()
EXTRA_ENVS=()
VISION_DESC="关闭 (VISION=off)"

if [ "${VISION}" != "off" ] && [ "${VISION}" != "0" ] && [ "${VISION}" != "false" ]; then
  if [ -n "${MMPROJ_HOST_FILE}" ]; then
    if [ ! -f "${MMPROJ_HOST_FILE}" ]; then
      echo "[X] 指定的 --mmproj 文件不存在: ${MMPROJ_HOST_FILE}" >&2
      exit 1
    fi
    MMPROJ_ABS="$(cd "$(dirname "${MMPROJ_HOST_FILE}")" && pwd)/$(basename "${MMPROJ_HOST_FILE}")"
    EXTRA_MOUNTS+=(-v "${MMPROJ_ABS}:/ext-mmproj.gguf:ro")
    EXTRA_ENVS+=(-e "MMPROJ_PATH=/ext-mmproj.gguf")
    VISION_DESC="开启（显式外挂: ${MMPROJ_ABS}）"
  else
    IN_DIR_MMPROJ="$(find "${MODEL_HOST_DIR}" -maxdepth 3 -type f \( -iname 'mmproj*.gguf' -o -iname '*mmproj*.gguf' \) 2>/dev/null | sort | head -n 1 || true)"
    if [ -n "${IN_DIR_MMPROJ}" ]; then
      VISION_DESC="开启（目录自动发现: $(basename "${IN_DIR_MMPROJ}")）"
    else
      EXT_MMPROJ=""
      for cand_dir in "${SCRIPT_DIR}" "$(dirname "${SCRIPT_DIR}")" "/opt/strata-qwen4" "/opt/tinymodel"; do
        if [ -d "${cand_dir}" ]; then
          found="$(find "${cand_dir}" -maxdepth 1 -type f \( -iname 'mmproj*.gguf' -o -iname '*mmproj*.gguf' \) 2>/dev/null | sort | head -n 1 || true)"
          if [ -n "${found}" ]; then
            EXT_MMPROJ="${found}"
            break
          fi
        fi
      done
      if [ -n "${EXT_MMPROJ}" ]; then
        EXTRA_MOUNTS+=(-v "${EXT_MMPROJ}:/ext-mmproj.gguf:ro")
        EXTRA_ENVS+=(-e "MMPROJ_PATH=/ext-mmproj.gguf")
        VISION_DESC="开启（自动挂载外部文件: ${EXT_MMPROJ}）"
      else
        VISION_DESC="未检测到 mmproj*.gguf（纯文本模式；放入 mmproj-BF16.gguf 后重启即自动识图）"
      fi
    fi
  fi
fi

# 4. 可选外置 MTP 文件挂载
MTP_DESC="关闭 (SPEC_MODE=off)"
if [ -n "${MTP_HOST_FILE}" ]; then
  if [ ! -f "${MTP_HOST_FILE}" ]; then
    echo "[X] 指定的 --mtp-file 文件不存在: ${MTP_HOST_FILE}" >&2
    exit 1
  fi
  MTP_ABS="$(cd "$(dirname "${MTP_HOST_FILE}")" && pwd)/$(basename "${MTP_HOST_FILE}")"
  EXTRA_MOUNTS+=(-v "${MTP_ABS}:/ext-mtp.gguf:ro")
  EXTRA_ENVS+=(-e "MTP_PATH=/ext-mtp.gguf")
  MTP_DESC="开启外置 MTP (${MTP_ABS}, DRAFT_MAX=${DRAFT_MAX})"
elif [ "${SPEC_MODE}" != "off" ]; then
  MTP_DESC="开启内置 MTP (SPEC_MODE=${SPEC_MODE}, DRAFT_MAX=${DRAFT_MAX})"
fi

# 5. 自动探测 GPU 透传方式（优先 --gpus all；若离线机未装 nvidia-container-toolkit 则自动降级直通 /dev/nvidia* + libcuda.so.1）
GPU_ARGS=()
GPU_MODE="CPU（未启用 GPU）"

find_host_lib() {
  local soname="$1"
  for d in /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/lib64 /lib64; do
    if [ -e "${d}/${soname}" ]; then
      readlink -f "${d}/${soname}"
      return 0
    fi
  done
  return 1
}

if [ "${BACKEND}" != "cpu" ]; then
  if [ -e /dev/nvidiactl ] || [ -e /dev/nvidia0 ]; then
    if docker run --rm --network none --gpus all "${IMAGE_NAME}" /bin/true >/dev/null 2>&1; then
      GPU_ARGS=(--gpus all)
      GPU_MODE="CUDA (--gpus all / nvidia-container-toolkit)"
    else
      echo "[!] 检测到 NVIDIA GPU，但宿主机未配置 nvidia-container-toolkit (--gpus all 不可用)，自动切换为直通 /dev/nvidia* + 宿主 libcuda.so.1 挂载..."
      for dev in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
        if [ -e "${dev}" ]; then
          GPU_ARGS+=(--device "${dev}")
        fi
      done
      LIBCUDA_REAL="$(find_host_lib libcuda.so.1 || true)"
      if [ -z "${LIBCUDA_REAL}" ]; then
        echo "[X] 宿主机未找到 libcuda.so.1，无法启用 CUDA；请安装 NVIDIA 驱动或加 --cpu 改用 CPU 模式。" >&2
        exit 1
      fi
      GPU_ARGS+=(-v "${LIBCUDA_REAL}:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro")
      for opt_lib in libnvidia-ptxjitcompiler.so.1 libnvidia-ml.so.1; do
        real_path="$(find_host_lib "${opt_lib}" || true)"
        if [ -n "${real_path}" ]; then
          GPU_ARGS+=(-v "${real_path}:/usr/lib/x86_64-linux-gnu/${opt_lib}:ro")
        fi
      done
      GPU_MODE="CUDA (直通 /dev/nvidia* + libcuda.so.1)"
    fi
  else
    if [ "${BACKEND}" = "cuda" ]; then
      echo "[X] 已指定 BACKEND=cuda，但宿主机未检测到 /dev/nvidia* 设备。" >&2
      exit 1
    fi
    BACKEND="cpu"
    GPU_MODE="CPU（未检测到 /dev/nvidia*，自动回退）"
  fi
fi

# 6. 组装可选环境变量
if [ -n "${TM_API_KEY}" ]; then
  EXTRA_ENVS+=(-e "TM_API_KEY=${TM_API_KEY}")
fi
if [ -n "${TM_CUDA_MOE_RAM_MIB}" ]; then
  EXTRA_ENVS+=(-e "TM_CUDA_MOE_RAM_MIB=${TM_CUDA_MOE_RAM_MIB}")
fi
if [ -n "${THREADS}" ]; then
  EXTRA_ENVS+=(-e "THREADS=${THREADS}")
fi
if [ -n "${MODEL_ID}" ]; then
  EXTRA_ENVS+=(-e "MODEL_ID=${MODEL_ID}")
fi

HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1")"
[ -n "${HOST_IP}" ] || HOST_IP="127.0.0.1"

echo "==> 启动 tinymodel 离线服务: ${CONTAINER_NAME}"
echo "    镜像:     ${IMAGE_NAME}"
echo "    后端:     ${GPU_MODE}"
echo "    模型目录: ${MODEL_HOST_DIR} (${MODEL_FSTYPE:-unknown}) -> /models (ro)"
echo "    多模态:   ${VISION_DESC}"
echo "    MTP 加速: ${MTP_DESC}"
echo "    上下文:   CTX_SIZE=${CTX_SIZE}, KV_TYPE=${KV_TYPE}, PREFIX_CACHE_MIB=${PREFIX_CACHE_MIB}"
echo "    鉴权:     $([ -n "${TM_API_KEY}" ] && echo "Bearer 已开启" || echo "免鉴权（可加 --api-key 开启）")"
echo "    接口地址: http://${HOST_IP}:${HOST_PORT}/v1"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

RUN_MODE_ARGS=(-d --restart unless-stopped)
if [ "${FOREGROUND}" = "1" ]; then
  RUN_MODE_ARGS=(--rm -it)
fi

docker run \
  "${RUN_MODE_ARGS[@]}" \
  --name "${CONTAINER_NAME}" \
  --stop-timeout 60 \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  "${GPU_ARGS[@]}" \
  -p "${HOST_PORT}:8080" \
  -v "${MODEL_HOST_DIR}:/models:ro" \
  "${EXTRA_MOUNTS[@]}" \
  -e BACKEND="${BACKEND}" \
  -e HOST="0.0.0.0" \
  -e PORT="8080" \
  -e CTX_SIZE="${CTX_SIZE}" \
  -e KV_TYPE="${KV_TYPE}" \
  -e VISION="${VISION}" \
  -e SPEC_MODE="${SPEC_MODE}" \
  -e DRAFT_MAX="${DRAFT_MAX}" \
  -e PREFIX_CACHE_MIB="${PREFIX_CACHE_MIB}" \
  "${EXTRA_ENVS[@]}" \
  "${IMAGE_NAME}"

if [ "${FOREGROUND}" != "1" ]; then
  echo ""
  echo "==> 容器已后台启动，常用管理命令:"
  echo "    查看日志: bash $0 logs"
  echo "    检查状态: bash $0 status"
  echo "    停止服务: bash $0 stop"
  echo "    健康探针: curl http://127.0.0.1:${HOST_PORT}/health"
fi
