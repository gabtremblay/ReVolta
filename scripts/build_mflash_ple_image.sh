#!/usr/bin/env bash
# build_mflash_ple_image.sh -- Build a derived ReVolta image with MFlashKV raw NVMe +
# Tier-2 RAM cache PLE backend on top of an existing local ReVolta image (default: local/revolta:main).
#
# Usage:
#   ./build_mflash_ple_image.sh [SRC_IMAGE] [DST_IMAGE] [REVOLTA_MFLASH_DIR]
set -euo pipefail

SRC_IMAGE=${1:-local/revolta:main}
DST_IMAGE=${2:-local/revolta:main-mflash}
REPO_DIR=${3:-$HOME/Work/ReVolta-mflash}

BRIDGE_SO="$REPO_DIR/csrc/mflash_moe_io/libmflashkv_bridge.so"
PLE_PY="$REPO_DIR/vllm/model_executor/offloader/mflash_ple.py"

[ -f "$BRIDGE_SO" ] || { echo "Missing $BRIDGE_SO" >&2; exit 1; }
[ -f "$PLE_PY" ] || { echo "Missing $PLE_PY" >&2; exit 1; }

TMP_CTX=$(mktemp -d)
trap 'rm -rf "$TMP_CTX"' EXIT
cp "$BRIDGE_SO" "$TMP_CTX/libmflashkv_bridge.so"
cp "$PLE_PY" "$TMP_CTX/mflash_ple.py"

cat > "$TMP_CTX/patch_ple.py" <<'PY'
import pathlib
import py_compile
import shutil
import vllm

root = pathlib.Path(vllm.__file__).parent
offloader_dir = root / "model_executor" / "offloader"
offloader_dir.mkdir(parents=True, exist_ok=True)
init_file = offloader_dir / "__init__.py"
if not init_file.exists():
    init_file.write_text("# MFlashKV offloader namespace\n")
shutil.copy2("/tmp/mflash_ple.py", offloader_dir / "mflash_ple.py")
py_compile.compile(str(offloader_dir / "mflash_ple.py"), doraise=True)

p = root / "models" / "qwen4_exp" / "nvidia" / "ple_layer.py"
s = p.read_text()

# 1. Init hook
old_init = """        self._disk_mapped_paths: set[str] = set()
        runtime = get_current_vllm_config_or_none()"""
new_init = """        self._disk_mapped_paths: set[str] = set()
        self._mflashkv_ple = None
        self._use_mflashkv = bool(
            self._file_backed_shards and os.environ.get("VLLM_PLE_MFLASHKV", "0") == "1"
        )
        self._mflashkv_seen_shards: set[int] = set()
        runtime = get_current_vllm_config_or_none()"""
assert s.count(old_init) == 1, "patch_ple: old_init not found uniquely"
s = s.replace(old_init, new_init, 1)

# 2. _gather_mapped_rows hook (serves cascade + disk)
old_gather = """        if any(shard is None for shard in self._disk_shards):
            raise RuntimeError("PLE disk lookup started before every shard was loaded")"""
new_gather = """        if self._mflashkv_ple is not None:
            return self._mflashkv_ple.gather_rows(flat_ids)
        if any(shard is None for shard in self._disk_shards):
            raise RuntimeError("PLE disk lookup started before every shard was loaded")"""
assert s.count(old_gather) == 1, "patch_ple: old_gather not found uniquely"
s = s.replace(old_gather, new_gather, 1)

# 3. _disk_embedding_lookup zero-copy fast path
old_lookup = """        rows = self._gather_mapped_rows(flat_ids)
        output.view(torch.uint8).reshape(-1, self.head_dim).numpy()[:] = rows"""
new_lookup = """        if self._mflashkv_ple is not None:
            self._mflashkv_ple.gather_rows_into(
                flat_ids,
                output.view(torch.uint8).reshape(-1, self.head_dim).numpy(),
            )
        else:
            rows = self._gather_mapped_rows(flat_ids)
            output.view(torch.uint8).reshape(-1, self.head_dim).numpy()[:] = rows"""
assert s.count(old_lookup) == 1, "patch_ple: old_lookup not found uniquely"
s = s.replace(old_lookup, new_lookup, 1)

# 4. load_weights: skip retaining 48 GiB safetensors mmaps when VLLM_PLE_MFLASHKV=1
old_load_shard = """                    mapped_path = _advise_random_file_access(loaded_weight)
                    self._disk_shards[shard_index] = loaded_weight
                    self._disk_mapped_paths.add(mapped_path)"""
new_load_shard = """                    if self._use_mflashkv:
                        self._mflashkv_seen_shards.add(shard_index)
                    else:
                        mapped_path = _advise_random_file_access(loaded_weight)
                        self._disk_shards[shard_index] = loaded_weight
                        self._disk_mapped_paths.add(mapped_path)"""
assert s.count(old_load_shard) == 1, "patch_ple: old_load_shard not found uniquely"
s = s.replace(old_load_shard, new_load_shard, 1)

# 5. load_weights finalization: attach verified MFlashKVPLEStore
old_finalize = """        if file_backed:
            missing_shards = [
                index for index, shard in enumerate(self._disk_shards) if shard is None
            ]
            if missing_shards:
                raise RuntimeError(
                    f"PLE disk offload did not load shards: {missing_shards}"
                )
            self._disk_shard_arrays = [
                shard.view(torch.uint8).numpy()
                for shard in self._disk_shards
                if shard is not None
            ]
            self._disk_shard_pointers = [
                array.ctypes.data for array in self._disk_shard_arrays
            ]
            mapped_gib = (
                sum(
                    shard.numel() * shard.element_size()
                    for shard in self._disk_shards
                    if shard is not None
                )
                / 2**30
            )
            logger.info(
                "Qwen4Exp PLE retained %.3f GiB across %d file-backed "
                "safetensor mappings without an anonymous table copy.",
                mapped_gib,
                len(self._disk_mapped_paths),
            )"""
new_finalize = """        if file_backed and self._use_mflashkv:
            missing_shards = [
                index
                for index in range(self.split_ngram_parts)
                if index not in self._mflashkv_seen_shards
            ]
            if missing_shards:
                raise RuntimeError(
                    f"PLE MFlashKV offload did not see checkpoint shards: {missing_shards}"
                )
            from vllm.model_executor.offloader.mflash_ple import MFlashKVPLEStore

            self._mflashkv_ple = MFlashKVPLEStore.from_env_and_verify(
                expected_total_rows=self.ngram_embedding.org_vocab_size,
                expected_row_bytes=self.head_dim,
            )
        elif file_backed:
            missing_shards = [
                index for index, shard in enumerate(self._disk_shards) if shard is None
            ]
            if missing_shards:
                raise RuntimeError(
                    f"PLE disk offload did not load shards: {missing_shards}"
                )
            self._disk_shard_arrays = [
                shard.view(torch.uint8).numpy()
                for shard in self._disk_shards
                if shard is not None
            ]
            self._disk_shard_pointers = [
                array.ctypes.data for array in self._disk_shard_arrays
            ]
            mapped_gib = (
                sum(
                    shard.numel() * shard.element_size()
                    for shard in self._disk_shards
                    if shard is not None
                )
                / 2**30
            )
            logger.info(
                "Qwen4Exp PLE retained %.3f GiB across %d file-backed "
                "safetensor mappings without an anonymous table copy.",
                mapped_gib,
                len(self._disk_mapped_paths),
            )"""
assert s.count(old_finalize) == 1, "patch_ple: old_finalize not found uniquely"
s = s.replace(old_finalize, new_finalize, 1)

p.write_text(s)
py_compile.compile(str(p), doraise=True)
print("Successfully patched", p)

# 6. Guard HC workspace reservation when PLE offload worker builds on meta device
# without a GPU WorkspaceManager (needed on revlane/hmx8 images that lack ple1).
hc_p = root / "models" / "qwen4_exp" / "nvidia" / "sm70_fp16_hc.py"
if hc_p.exists():
    hc_s = hc_p.read_text()
    if "is_workspace_manager_initialized" not in hc_s:
        old_imp = "from vllm.v1.worker.workspace import current_workspace_manager"
        new_imp = (
            "from vllm.v1.worker.workspace import (\n"
            "    current_workspace_manager,\n"
            "    is_workspace_manager_initialized,\n"
            ")"
        )
        assert hc_s.count(old_imp) == 1, "patch_ple: workspace import not found uniquely"
        hc_s = hc_s.replace(old_imp, new_imp, 1)

        patched_guard = False
        for max_rows_sym in ("_qwen38_chain_max_rows", "_QWEN38_HC_BATCH_MAX_ROWS"):
            old_blk = (
                "    if qwen4_batch:\n"
                "        _qwen4_replicated_hc_workspace(_HC_BATCH_MAX_ROWS)\n"
                "    if qwen38_batch:\n"
                f"        _qwen38_batch_hc_workspace({max_rows_sym})\n"
            )
            if hc_s.count(old_blk) == 1:
                new_blk = (
                    "    if is_workspace_manager_initialized():\n"
                    "        if qwen4_batch:\n"
                    "            _qwen4_replicated_hc_workspace(_HC_BATCH_MAX_ROWS)\n"
                    "        if qwen38_batch:\n"
                    f"            _qwen38_batch_hc_workspace({max_rows_sym})\n"
                )
                hc_s = hc_s.replace(old_blk, new_blk, 1)
                patched_guard = True
                break
        assert patched_guard, "patch_ple: HC workspace reservation block not found"
        hc_p.write_text(hc_s)
        py_compile.compile(str(hc_p), doraise=True)
        print("Successfully patched WorkspaceManager guard in", hc_p)
    else:
        print("WorkspaceManager guard already present in", hc_p)
PY

cat > "$TMP_CTX/Dockerfile" <<DOCKERFILE
FROM $SRC_IMAGE
COPY libmflashkv_bridge.so /usr/local/lib/libmflashkv_bridge.so
COPY mflash_ple.py /tmp/mflash_ple.py
COPY patch_ple.py /tmp/patch_ple.py
RUN ldconfig && python3 /tmp/patch_ple.py && rm -f /tmp/mflash_ple.py /tmp/patch_ple.py
LABEL local.revolta.mflashkv="ple-v1"
DOCKERFILE

docker build -t "$DST_IMAGE" "$TMP_CTX"
echo "Built $DST_IMAGE from $SRC_IMAGE"
