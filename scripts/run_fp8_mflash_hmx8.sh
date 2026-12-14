#!/usr/bin/env bash
# run_fp8_mflash_hmx8.sh -- Turnkey packer & launcher for Qwen3.8-Flash-Next-FP8 on 4x Tesla V100
# with H-MX8-CE collectives + dual-partition MFlashKV raw NVMe offload (PLE + 3-tier FP8 MoE).
#
# Usage:
#   run_fp8_mflash_hmx8.sh status         check FP8 download, NVMe Partitions A/B, and server status
#   run_fp8_mflash_hmx8.sh pack           verify download, pack PLE (Partition A if needed) & FP8 MoE (Partition B)
#   run_fp8_mflash_hmx8.sh start          start the FP8 server (HMX8-CE + MFlashKV PLE + 3-tier MoE)
#   run_fp8_mflash_hmx8.sh all            pack (idempotent) then start
#   run_fp8_mflash_hmx8.sh wait           wait until API answers on PORT
#   run_fp8_mflash_hmx8.sh ask "..."      send a quick test prompt
#   run_fp8_mflash_hmx8.sh logs           follow container logs
#   run_fp8_mflash_hmx8.sh stop           stop the server cleanly
#   DRY_RUN=1 run_fp8_mflash_hmx8.sh start
#
# Tunables (environment variables):
#   VRAM_SLOTS=76          Tier-0 VRAM slots per layer out of 128 local EP experts (~16.96 GiB/GPU)
#   MOE_RAM_MIB=5120       Tier-1 pinned host RAM cache per GPU rank (5120 x 4 = 20 GiB total)
#   PLE_RAM_MIB=12288      PLE Tier-2 host RAM block cache (12 GiB total)
#   CUDAGRAPH_MODE=PIECEWISE   PIECEWISE (default, graphs non-MoE) | NONE (fast 30s eager bring-up)
#   CTX=524288             524288 (YaRN view) | 262144 (native)
#   DRAFT=dflash2          dflash2 (default) | none
#   FORCE_PACK_PLE=0       set 1 to force repacking NVMe Partition A (LBA 0)
#   FORCE_PACK_MOE=0       set 1 to force repacking NVMe Partition B (LBA 16777216)
set -euo pipefail

IMAGE=${IMAGE:-local/revolta:revlane-mflash}
NAME=${NAME:-revolta}
PORT=${PORT:-8080}
MODEL_DIR=${MODEL_DIR:-$HOME/ai-models/Qwen3.8-Flash-Next-FP8}
STATE=${STATE:-$HOME/ai-models/revolta}
SERVED_NAME=${SERVED_NAME:-Qwen3.8-Flash-Next-FP8}

# H-MX8-CE
HMX8=${HMX8:-1}
HMX8_SCATTER=${HMX8_SCATTER:-1}
HMX8_LANE=${HMX8_LANE:-1}

# MFlashKV Dual-Partition NVMe (/dev/mflashkv_target)
NVME_DEV=${NVME_DEV:-/dev/mflashkv_target}
PLE_RAM_MIB=${PLE_RAM_MIB:-12288}          # 12 GiB bounded PLE RAM cache (QID 1)
MOE_BASE_LBA=${MOE_BASE_LBA:-16777216}     # 64 GiB offset (strictly past 48.83 GiB PLE)
VRAM_SLOTS=${VRAM_SLOTS:-76}               # 76/128 = 59.4% experts in VRAM (~16.96 GiB/GPU)
MOE_RAM_MIB=${MOE_RAM_MIB:-5120}           # 5 GiB pinned RAM per rank (20 GiB across 4 GPUs)
MOE_CHUNK_BLOCKS=${MOE_CHUNK_BLOCKS:-128}  # 512 KiB NVMe commands
MOE_LOG_INTERVAL=${MOE_LOG_INTERVAL:-2000}

# Runtime knobs
MEM_LIMIT=${MEM_LIMIT:-54g}
CTX=${CTX:-524288}
MAX_SEQS=${MAX_SEQS:-8}
GPU_UTIL=${GPU_UTIL:-0.956}
CUDAGRAPH_MODE=${CUDAGRAPH_MODE:-PIECEWISE} # PIECEWISE | NONE
DRAFT=${DRAFT:-dflash2}                     # dflash2 | none
DFLASH_DIR=${DFLASH_DIR:-$HOME/ai-models/Qwen3.8-Flash-Next-DFlash2}
MM_IMAGES=${MM_IMAGES:-4}
P2P_CHECK=${P2P_CHECK:-1}
DRY_RUN=${DRY_RUN:-0}
FORCE_PACK_PLE=${FORCE_PACK_PLE:-0}
FORCE_PACK_MOE=${FORCE_PACK_MOE:-0}

VIEWS=$STATE/views
CACHE=$STATE/cache
FP8_VIEW=$VIEWS/fp8-target-512k

say() { printf '%s\n' "$*"; }
die() { printf 'run-revolta-fp8: %s\n' "$*" >&2; exit 1; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ]; }

check_checkpoint_complete() {
    python3 - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
if not (root / "config.json").is_file():
    print(f"MISSING config.json in {root}", file=sys.stderr)
    sys.exit(2)
idx_path = root / "model.safetensors.index.json"
shards = sorted(root.glob("*.safetensors"))
if not idx_path.is_file():
    print(f"INCOMPLETE: model.safetensors.index.json missing ({len(shards)} .safetensors shards present)")
    sys.exit(1)
wm = json.loads(idx_path.read_text()).get("weight_map", {})
needed = sorted(set(wm.values()))
missing = [f for f in needed if not (root / f).is_file()]
if missing:
    print(f"INCOMPLETE: {len(needed) - len(missing)}/{len(needed)} shards present (missing e.g. {missing[0]})")
    sys.exit(1)
print(f"COMPLETE: {len(needed)}/{len(needed)} shards + index verified in {root}")
PY
}

make_fp8_target_view() {
    python3 - "$MODEL_DIR" "$FP8_VIEW" <<'PY'
import json, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
YARN = {"rope_type": "yarn", "factor": 2, "original_max_position_embeddings": 262144}
dst.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    if item.name not in ("config.json", ".cache", ".git"):
        link = dst / item.name
        if not link.exists():
            link.symlink_to(item.resolve(), target_is_directory=item.is_dir())
config = json.loads((src / "config.json").read_text())
text = config["text_config"]
rope = dict(text["rope_parameters"])
config["rope_parameters"] = dict(rope)
rope.update(YARN)
text["rope_parameters"] = dict(rope)
text["rope_scaling"] = dict(rope)
(dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
PY
}

make_dflash_view() {
    python3 - "$DFLASH_DIR" "$1" "$2" <<'PY'
import json, sys
from pathlib import Path

src, dst, ctx = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    if item.name not in ("config.json", ".cache", ".git"):
        link = dst / item.name
        if not link.exists():
            link.symlink_to(item.resolve(), target_is_directory=item.is_dir())
config = json.loads((src / "config.json").read_text())
config["dflash_config"]["target_feature_reduction"] = "hc_mean"
config["max_position_embeddings"] = max(ctx, config.get("max_position_embeddings", 0))
(dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
PY
}

p2p_check() {
    local script=$STATE/p2pcheck.py rc=0
    if [ ! -f "$script" ]; then
        say "card-to-card check: $script is missing -- skipped"
        return 0
    fi
    say "card-to-card check (about 20 seconds)..."
    printf '\n%s  %s (%s)\n' "$(date '+%F %T')" "$NAME" "$IMAGE" >> "$STATE/p2pcheck.log"
    docker run -e VLLM_SM70_HMX8_CE_ALLREDUCE=$HMX8 --rm --gpus all -v "$STATE":"$STATE":ro --entrypoint python3 "$IMAGE" "$script" 2>&1 \
        | tee -a "$STATE/p2pcheck.log" || rc=$?
    [ "$rc" -eq 0 ] && return 0
    die "card-to-card check failed (exit $rc). P2P_CHECK=0 skips it."
}

do_pack() {
    [ -e "$NVME_DEV" ] || die "missing raw NVMe device $NVME_DEV (load mflashkv_target.ko first)"
    check_checkpoint_complete || die "wait for the FP8 download to finish before packing"

    if running; then
        say "stopping running '$NAME' container so QID 1 and GPU 0 are free for packing..."
        docker stop -t 120 "$NAME" >/dev/null 2>&1 || true
        docker rm "$NAME" >/dev/null 2>&1 || true
    fi

    # 1. Check / Pack Partition A (PLE, LBA 0) -- idempotent by checkpoint PLE fingerprint
    say "[1/2] Checking/packing NVMe Partition A (PLE at LBA 0)..."
    local ple_force=()
    [ "$FORCE_PACK_PLE" = 1 ] && ple_force+=(--force)
    docker run --rm --gpus '"device=0"' \
        --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1 \
        -v "$MODEL_DIR":"$MODEL_DIR":ro \
        --entrypoint python3 "$IMAGE" \
        -m vllm.model_executor.offloader.mflash_ple pack "$MODEL_DIR" \
        --device "$NVME_DEV" --gpu 0 --qid 1 "${ple_force[@]}"

    # 2. Check / Pack Partition B (FP8 MoE, LBA 16777216)
    say "[2/2] Checking NVMe Partition B (FP8 MoE at LBA $MOE_BASE_LBA)..."
    local moe_ok=0
    if [ "$FORCE_PACK_MOE" != 1 ]; then
        if docker run --rm --gpus '"device=0"' \
            --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1 \
            --entrypoint python3 "$IMAGE" -c "
from vllm.model_executor.offloader.mflash_fp8_moe import verify_nvme_moe
m = verify_nvme_moe(device_path='$NVME_DEV', base_lba=$MOE_BASE_LBA, gpu=0, qid=6)
assert 'packed_layers' not in m, f'Partial pack present: {m[\"packed_layers\"]}'
assert m['num_layers'] == 48 and m['num_experts'] == 512
print('Partition B FP8 MoE already packed (all 48 layers):', m['model_fingerprint'])
"; then
            moe_ok=1
        fi
    fi
    if [ "$moe_ok" != 1 ]; then
        say "Packing all 48 layers of FP8 MoE experts to NVMe Partition B (LBA $MOE_BASE_LBA, ~3 min)..."
        docker run --rm --gpus '"device=0"' \
            --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1 \
            -v "$MODEL_DIR":"$MODEL_DIR":ro \
            --entrypoint python3 "$IMAGE" \
            -m vllm.model_executor.offloader.mflash_fp8_moe pack "$MODEL_DIR" \
            --device "$NVME_DEV" --base-lba "$MOE_BASE_LBA" --gpu 0 --qid 6 \
            --chunk-blocks "$MOE_CHUNK_BLOCKS" --batch-experts 16
    fi
    say "NVMe packing & verification complete."
}

do_start() {
    [ -e "$NVME_DEV" ] || die "missing raw NVMe device $NVME_DEV"
    check_checkpoint_complete || die "wait for FP8 download to finish first"

    if [ "$DRY_RUN" != 1 ]; then
        running && die "'$NAME' is already running (stop it first: $0 stop)"
        docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE not found"
        local cards busy
        cards=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
        [ "$cards" -eq 4 ] || die "$cards GPUs visible, 4 required"
        busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 500' | wc -l)
        [ "$busy" -eq 0 ] || die "GPU memory is in use; stop other GPU processes first"

        # Verify Partition B has all 48 layers packed before launching vLLM
        docker run --rm --gpus '"device=0"' \
            --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1 \
            --entrypoint python3 "$IMAGE" -c "
from vllm.model_executor.offloader.mflash_fp8_moe import verify_nvme_moe
m = verify_nvme_moe(device_path='$NVME_DEV', base_lba=$MOE_BASE_LBA, gpu=0, qid=6)
assert 'packed_layers' not in m, 'Partition B is only partially packed; run: $0 pack'
print('Verified Partition B FP8 MoE manifest:', m['model_fingerprint'])
" || die "Partition B not ready; run '$0 pack' first"
    fi

    mkdir -p "$CACHE/tilelang" "$CACHE/vllm"
    local TARGET
    case "$CTX" in
        524288)
            make_fp8_target_view
            TARGET=$FP8_VIEW ;;
        *)
            TARGET=$MODEL_DIR ;;
    esac

    local mounts=(-v "$MODEL_DIR":"$MODEL_DIR":ro -v "$STATE":"$STATE")
    local extra=()
    case "$DRAFT" in
        dflash2)
            [ -f "$DFLASH_DIR/model.safetensors" ] || die "missing DFlash2 drafter in $DFLASH_DIR (or set DRAFT=none)"
            local DFLASH_VIEW=$VIEWS/dflash2-$CTX
            [ -f "$DFLASH_VIEW/config.json" ] || make_dflash_view "$DFLASH_VIEW" "$CTX"
            mounts+=(-v "$DFLASH_DIR":"$DFLASH_DIR":ro)
            extra+=(--speculative-config "{\"method\": \"dflash\", \"model\": \"${DFLASH_VIEW}\"}") ;;
        none) ;;
        *) die "DRAFT must be dflash2 or none" ;;
    esac

    local comp_cfg
    case "$CUDAGRAPH_MODE" in
        PIECEWISE) comp_cfg='{"mode": 3, "cudagraph_mode": "PIECEWISE"}' ;;
        NONE)      comp_cfg='{"mode": 0, "cudagraph_mode": "NONE"}' ;;
        *) die "CUDAGRAPH_MODE must be PIECEWISE or NONE (FULL graphs cannot wrap dynamic NVMe MoE tiering)" ;;
    esac

    if [ "$DRY_RUN" != 1 ]; then
        docker rm "$NAME" >/dev/null 2>&1 || true
        [ "$P2P_CHECK" = 0 ] || p2p_check || exit 1
    fi

    local env_args=(
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        -e PYTORCH_ALLOC_CONF=expandable_segments:True
        -e NCCL_GRAPH_REGISTER=0
        -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1200
        -e TILELANG_CACHE_DIR="$CACHE/tilelang"
        -e VLLM_CACHE_ROOT="$CACHE/vllm"
        -e HF_HUB_OFFLINE=1
        -e VLLM_NO_USAGE_STATS=1
        -e DO_NOT_TRACK=1
        # PLE MFlashKV (Partition A, QID 1)
        -e VLLM_PLE_CPU_OFFLOAD=1
        -e VLLM_PLE_DISK_OFFLOAD=1
        -e VLLM_SM70_QWEN38_HYBRID_PLE=0
        -e VLLM_PLE_MFLASHKV=1
        -e VLLM_PLE_MFLASHKV_DEVICE="$NVME_DEV"
        -e VLLM_PLE_MFLASHKV_QID=1
        -e VLLM_PLE_MFLASHKV_CACHE_MIB="$PLE_RAM_MIB"
        # FP8 MoE 3-tier MFlashKV (Partition B, QIDs 2..5)
        -e VLLM_MOE_MFLASHKV=1
        -e VLLM_MOE_MFLASHKV_DEVICE="$NVME_DEV"
        -e VLLM_MOE_MFLASHKV_BASE_LBA="$MOE_BASE_LBA"
        -e VLLM_MOE_MFLASHKV_BASE_QID=2
        -e VLLM_MOE_MFLASHKV_CHUNK_BLOCKS="$MOE_CHUNK_BLOCKS"
        -e VLLM_MOE_MFLASHKV_VRAM_SLOTS="$VRAM_SLOTS"
        -e VLLM_MOE_MFLASHKV_RAM_MIB="$MOE_RAM_MIB"
        -e VLLM_MOE_MFLASHKV_RAM_WRITEBACK=1
        -e VLLM_MOE_MFLASHKV_LOG_INTERVAL="$MOE_LOG_INTERVAL"
        # Ensure EP/windowed expert_map unpermute respects valid_num_tokens
        -e VLLM_SM70_MOE_SINGLE_TOKEN_FASTPATH=0
        -e VLLM_SM70_MOE_SINGLE_TOKEN_UNPERMUTE_FASTPATH=0
    )
    if [ "$HMX8" = 1 ]; then
        env_args+=(
            -e VLLM_SM70_HMX8_CE_ALLREDUCE=1
            -e VLLM_SM70_HMX8_CE_SCATTER="$HMX8_SCATTER"
            -e VLLM_SM70_HMX8_CE_LANE="$HMX8_LANE"
        )
    fi

    local limits=()
    [ -z "$MEM_LIMIT" ] || limits+=(--memory "$MEM_LIMIT")

    local cmd=(docker run -d --name "$NAME" --gpus all
        --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1
        --shm-size 8g --stop-timeout 120
        --cap-add SYS_PTRACE --security-opt seccomp=unconfined
        "${limits[@]}"
        -p "${PORT}:8000"
        "${mounts[@]}"
        "${env_args[@]}"
        "$IMAGE"
        "$TARGET"
        --served-model-name "$SERVED_NAME"
        --dtype half
        --tensor-parallel-size 4
        --enable-expert-parallel
        --decode-context-parallel-size 2
        --gpu-memory-utilization "$GPU_UTIL"
        --max-model-len "$CTX"
        --max-num-seqs "$MAX_SEQS"
        --max-num-batched-tokens 8192
        --enable-chunked-prefill
        --enable-prefix-caching
        --prefix-cache-retention-interval 0
        --mamba-cache-mode align
        --no-async-scheduling
        --kv-cache-dtype auto
        --no-language-model-only
        --limit-mm-per-prompt "{\"image\": ${MM_IMAGES}, \"video\": 1}"
        --media-io-kwargs '{"video": {"num_frames": 16}}'
        --compilation-config "$comp_cfg"
        --structured-outputs-config '{"backend": "xgrammar"}'
        --seed 0
        --attention-backend FLASH_ATTN_V100
        --prefill-pressure-token-budget 1024
        --prefill-pressure-threshold 1
        --long-prefill-token-threshold 4896
        --mixed-prefill-step-latency-ms 0
        --kernel-config '{"ple_disk_cascade": false, "ple_disk_release_pages": true}'
        --safetensors-load-strategy lazy
        "${extra[@]}"
        --shutdown-timeout 30
        --enable-auto-tool-choice
        --tool-call-parser qwen3_coder
        --reasoning-parser qwen3
        --enable-prompt-tokens-details
        --sse-keep-alive-interval 15
        --host 0.0.0.0 --port 8000)

    if [ "$DRY_RUN" = 1 ]; then
        say "would run:"
        printf '  %q' "${cmd[@]}"; printf '\n'
        return 0
    fi

    say "starting $NAME ($IMAGE): FP8 + EP4 + HMX8=$HMX8 + MFlashKV (PLE ${PLE_RAM_MIB} MiB, MoE ${VRAM_SLOTS}/128 VRAM + ${MOE_RAM_MIB} MiB/rank RAM), cudagraph=$CUDAGRAPH_MODE, ctx=$CTX, draft=$DRAFT, port=$PORT"
    "${cmd[@]}" >/dev/null
    say "started. Follow logs: $0 logs   |   wait ready: $0 wait"
}

case "${1:-status}" in
    status)
        say "=== FP8 Checkpoint ==="
        check_checkpoint_complete || true
        say "=== NVMe Partition B (LBA $MOE_BASE_LBA) ==="
        if [ -e "$NVME_DEV" ]; then
            docker run --rm --gpus '"device=0"' \
                --device "$NVME_DEV" --cap-add SYS_RAWIO --ulimit memlock=-1 \
                --entrypoint python3 "$IMAGE" -c "
from vllm.model_executor.offloader.mflash_fp8_moe import verify_nvme_moe
m = verify_nvme_moe(device_path='$NVME_DEV', base_lba=$MOE_BASE_LBA, gpu=0, qid=6)
pl = m.get('packed_layers')
scope = f'PARTIAL ({len(pl)}/48 layers)' if pl else 'COMPLETE (48/48 layers)'
print(f'MFMOE001 OK: {scope}, fp={m[\"model_fingerprint\"]}, blob={m[\"blob_bytes\"]/1048576:.3f} MiB')
" 2>&1 || true
        else
            say "missing $NVME_DEV"
        fi
        say "=== Container & GPUs ==="
        docker ps -a --filter "name=^${NAME}\$" --format '{{.Names}}: {{.Status}} ({{.Image}})'
        nvidia-smi --query-gpu=index,temperature.gpu,power.draw,memory.used,memory.total --format=csv,noheader
        curl -s -m 3 "http://localhost:${PORT}/v1/models" >/dev/null 2>&1 && say "API: answering on port ${PORT}" || say "API: not answering on port ${PORT}"
        ;;
    pack)  do_pack ;;
    start) do_start ;;
    all)   do_pack && do_start ;;
    stop)
        docker stop -t 120 "$NAME" >/dev/null 2>&1 && say "stopped" || say "not running"
        docker rm "$NAME" >/dev/null 2>&1 || true ;;
    logs)  exec docker logs -f --tail 200 "$NAME" ;;
    wait)
        say "waiting for API on port ${PORT}..."
        for _ in $(seq 1 360); do
            curl -s -m 3 "http://localhost:${PORT}/v1/models" >/dev/null 2>&1 && { say "ready"; exit 0; }
            running || { say "container stopped; last log lines:"; docker logs --tail 40 "$NAME" 2>&1 | cut -c1-240; exit 1; }
            sleep 5
        done
        die "no answer after 30 minutes" ;;
    ask)
        q=${2:-What is 17 + 23?}
        body=$(python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": sys.argv[2]}], "max_tokens": 256}))' "$SERVED_NAME" "$q")
        curl -s -m 300 "http://localhost:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" \
            | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d["choices"][0]["message"]; print(m.get("content") or m); print("--", d.get("usage"))' ;;
    *)
        die "usage: $0 [status|pack|start|all|wait|ask \"...\"|logs|stop]" ;;
esac
