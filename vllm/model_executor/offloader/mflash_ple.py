# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MFlashKV raw NVMe backend for Qwen3.8/Qwen4Exp PLE n-gram embedding offload.

Replaces POSIX mmap page-fault gathering on the 48 GiB FP8 PLE table with:
  1. Direct GPU-driven raw NVMe 4 KiB block reads via libmflashkv_bridge.so
     (pipelined QD=256 waves over PCIe to a dedicated NVMe SSD, zero OS page
     cache pollution, <1 MiB GPU VRAM via cudaHostAllocMapped staging).
  2. An optional strictly-bounded 2-way set-associative C++ host-RAM block
     cache (O(1) lookup, zero page faults, MADV_NOHUGEPAGE).
  3. Zero-straddle packing: floor(4096 / row_bytes) rows per 4 KiB NVMe LBA
     (for 160-byte FP8 PLE rows, 25 rows/block = 4000/4096 bytes used),
     with an atomic LBA-0 manifest header + spot-check digests so container
     restarts verify and attach in <10 ms.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

BLOCK_BYTES = 4096
HEADER_MAGIC = b"MFPLE001"
HEADER_LBA = 0
DATA_BASE_LBA = 1
PLE_SHARD_SUFFIX = ".weight"


class _MFlashKVStats(ctypes.Structure):
    _fields_ = [
        ("blocks_read", ctypes.c_uint64),
        ("blocks_written", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
        ("batches_submitted", ctypes.c_uint64),
        ("total_read_ns", ctypes.c_uint64),
        ("total_write_ns", ctypes.c_uint64),
        ("block_count", ctypes.c_uint64),
        ("depth", ctypes.c_uint32),
        ("chunk_blocks", ctypes.c_uint32),
    ]


class _MFlashKVGatherStats(ctypes.Structure):
    _fields_ = [
        ("calls", ctypes.c_uint64),
        ("rows_requested", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("nvme_blocks_read", ctypes.c_uint64),
        ("total_gather_ns", ctypes.c_uint64),
        ("total_nvme_ns", ctypes.c_uint64),
        ("cache_slots", ctypes.c_uint64),
        ("cache_filled", ctypes.c_uint64),
    ]


def _default_bridge_paths() -> list[Path]:
    env_path = os.environ.get("VLLM_MFLASHKV_BRIDGE_LIB") or os.environ.get(
        "MFLASHKV_BRIDGE_LIB"
    )
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve()
    candidates.extend(
        [
            Path("/usr/local/lib/libmflashkv_bridge.so"),
            here.parents[3] / "csrc" / "mflashkv" / "libmflashkv_bridge.so",
        ]
    )
    return candidates


def _load_bridge_lib(bridge_lib: str | None = None) -> ctypes.CDLL:
    paths = [Path(bridge_lib)] if bridge_lib else _default_bridge_paths()
    last_err: Exception | None = None
    for p in paths:
        if not p.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(p))
            _configure_bridge_signatures(lib)
            return lib
        except OSError as exc:
            last_err = exc
    tried = ", ".join(str(p) for p in paths)
    raise RuntimeError(
        f"Failed to load libmflashkv_bridge.so (tried: {tried}): {last_err}"
    )


def _configure_bridge_signatures(lib: ctypes.CDLL) -> None:
    lib.mflashkv_bridge_open.argtypes = [
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    lib.mflashkv_bridge_open.restype = ctypes.c_void_p

    lib.mflashkv_bridge_close.argtypes = [ctypes.c_void_p]
    lib.mflashkv_bridge_close.restype = ctypes.c_int

    lib.mflashkv_bridge_read_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.mflashkv_bridge_read_host.restype = ctypes.c_int

    lib.mflashkv_bridge_write_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.mflashkv_bridge_write_host.restype = ctypes.c_int

    lib.mflashkv_bridge_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MFlashKVStats),
    ]
    lib.mflashkv_bridge_get_stats.restype = ctypes.c_int

    lib.mflashkv_bridge_configure_block_cache.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.mflashkv_bridge_configure_block_cache.restype = ctypes.c_int

    lib.mflashkv_bridge_gather_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.mflashkv_bridge_gather_rows.restype = ctypes.c_int

    lib.mflashkv_bridge_get_gather_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MFlashKVGatherStats),
    ]
    lib.mflashkv_bridge_get_gather_stats.restype = ctypes.c_int

    lib.mflashkv_bridge_reset_gather_stats.argtypes = [ctypes.c_void_p]
    lib.mflashkv_bridge_reset_gather_stats.restype = None


def encode_header_block(manifest: dict[str, Any]) -> bytes:
    payload = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    max_payload = BLOCK_BYTES - 16
    if len(payload) > max_payload:
        raise ValueError(f"PLE manifest too large ({len(payload)} > {max_payload})")
    digest = hashlib.sha256(payload).digest()[:4]
    header = HEADER_MAGIC + struct.pack("<I", len(payload)) + digest + payload
    return header + b"\x00" * (BLOCK_BYTES - len(header))


def decode_header_block(raw: bytes) -> dict[str, Any]:
    if len(raw) != BLOCK_BYTES:
        raise ValueError(f"Expected {BLOCK_BYTES}-byte header block, got {len(raw)}")
    if raw[:8] != HEADER_MAGIC:
        raise RuntimeError(
            f"MFlashKV NVMe LBA 0 does not contain a valid PLE manifest "
            f"(magic={raw[:8]!r}, expected={HEADER_MAGIC!r}). "
            f"Run: python3 -m vllm.model_executor.offloader.mflash_ple pack <model_dir>"
        )
    (payload_len,) = struct.unpack("<I", raw[8:12])
    if payload_len == 0 or payload_len > BLOCK_BYTES - 16:
        raise RuntimeError(f"Corrupt MFlashKV PLE manifest length: {payload_len}")
    expected_digest = raw[12:16]
    payload = raw[16 : 16 + payload_len]
    actual_digest = hashlib.sha256(payload).digest()[:4]
    if actual_digest != expected_digest:
        raise RuntimeError("Corrupt MFlashKV PLE manifest checksum mismatch")
    return json.loads(payload.decode("utf-8"))


@dataclass(frozen=True)
class PLEShardEntry:
    shard_index: int
    tensor_name: str
    file_path: Path
    data_offset: int
    num_rows: int
    row_bytes: int
    dtype: str


def discover_ple_shards(model_dir: str | Path) -> tuple[list[PLEShardEntry], str]:
    """Inspect safetensors headers only (zero weight I/O) and return ordered PLE shards."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}")
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]

    shard_keys: dict[int, tuple[str, str]] = {}
    for k, fname in weight_map.items():
        if ".ngram_embedding.shard_" in k and k.endswith(PLE_SHARD_SUFFIX):
            tail = k.rsplit(".ngram_embedding.shard_", 1)[1]
            idx_str = tail[: -len(PLE_SHARD_SUFFIX)]
            if idx_str.isdigit():
                shard_keys[int(idx_str)] = (k, fname)
    if not shard_keys:
        raise RuntimeError(
            f"No PLE ngram_embedding.shard_* tensors found in {index_path}"
        )

    num_shards = max(shard_keys) + 1
    if len(shard_keys) != num_shards:
        missing = sorted(set(range(num_shards)) - set(shard_keys))
        raise RuntimeError(f"Missing PLE shard indices: {missing[:10]}")

    headers: dict[str, tuple[int, dict[str, Any]]] = {}
    entries: list[PLEShardEntry] = []
    fp_hasher = hashlib.sha256()

    for si in range(num_shards):
        tname, fname = shard_keys[si]
        fpath = root / fname
        if fname not in headers:
            with open(fpath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdict = json.loads(f.read(hlen))
            headers[fname] = (8 + hlen, hdict)
        base_off, hdict = headers[fname]
        meta = hdict[tname]
        dtype = meta["dtype"]
        shape = meta["shape"]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D PLE shard {tname}, got shape={shape}")
        if dtype not in ("F8_E4M3", "U8"):
            raise ValueError(
                f"Expected 1-byte FP8/U8 PLE shard {tname}, got dtype={dtype}"
            )
        off_start, off_end = meta["data_offsets"]
        expected_bytes = shape[0] * shape[1]
        if off_end - off_start != expected_bytes:
            raise ValueError(
                f"Shard {tname} byte size mismatch: {off_end - off_start} != {expected_bytes}"
            )
        entries.append(
            PLEShardEntry(
                shard_index=si,
                tensor_name=tname,
                file_path=fpath,
                data_offset=base_off + off_start,
                num_rows=int(shape[0]),
                row_bytes=int(shape[1]),
                dtype=dtype,
            )
        )
        fp_hasher.update(
            f"{si}:{fname}:{shape[0]}x{shape[1]}:{dtype}:{off_start}:{off_end}\n".encode()
        )
    return entries, fp_hasher.hexdigest()[:24]


class MFlashKVPLEStore:
    """Runtime MFlashKV raw NVMe PLE row gatherer with optional 2-way RAM block cache."""

    def __init__(
        self,
        *,
        gpu: int = 0,
        target_index: int = 0,
        qid: int = 1,
        device_path: str = "/dev/mflashkv_target",
        chunk_blocks: int = 32,
        cache_mib: int = 8192,
        bridge_lib: str | None = None,
        log_interval: int = 0,
    ) -> None:
        self._lib = _load_bridge_lib(bridge_lib)
        self._handle = self._lib.mflashkv_bridge_open(
            int(gpu),
            int(target_index),
            int(qid),
            device_path.encode("utf-8"),
            int(chunk_blocks),
        )
        if not self._handle:
            raise RuntimeError(
                f"mflashkv_bridge_open failed (gpu={gpu}, target={target_index}, "
                f"qid={qid}, dev={device_path})"
            )
        atexit.register(self.close)

        self.gpu = int(gpu)
        self.qid = int(qid)
        self.device_path = device_path
        self.cache_mib = int(cache_mib)
        self.log_interval = int(log_interval)
        self._calls = 0

        self.total_rows = 0
        self.row_bytes = 0
        self.rows_per_block = 0
        self.base_lba = DATA_BASE_LBA
        self.manifest: dict[str, Any] = {}

        if self.cache_mib > 0:
            rc = self._lib.mflashkv_bridge_configure_block_cache(
                self._handle, ctypes.c_uint64(self.cache_mib)
            )
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"mflashkv_bridge_configure_block_cache({self.cache_mib} MiB) failed: rc={rc}"
                )

    @classmethod
    def from_env_and_verify(
        cls,
        *,
        expected_total_rows: int,
        expected_row_bytes: int,
    ) -> MFlashKVPLEStore:
        gpu = int(os.environ.get("VLLM_PLE_MFLASHKV_GPU", "0"))
        target_index = int(os.environ.get("VLLM_PLE_MFLASHKV_TARGET_INDEX", "0"))
        qid = int(os.environ.get("VLLM_PLE_MFLASHKV_QID", "1"))
        device_path = os.environ.get("VLLM_PLE_MFLASHKV_DEVICE", "/dev/mflashkv_target")
        cache_mib = int(os.environ.get("VLLM_PLE_MFLASHKV_CACHE_MIB", "28672"))
        bridge_lib = os.environ.get("VLLM_MFLASHKV_BRIDGE_LIB") or None
        log_interval = int(os.environ.get("VLLM_PLE_MFLASHKV_LOG_INTERVAL", "2000"))

        store = cls(
            gpu=gpu,
            target_index=target_index,
            qid=qid,
            device_path=device_path,
            cache_mib=cache_mib,
            bridge_lib=bridge_lib,
            log_interval=log_interval,
        )
        try:
            store.attach_and_verify(
                expected_total_rows=expected_total_rows,
                expected_row_bytes=expected_row_bytes,
            )
        except Exception:
            store.close()
            raise
        return store

    def read_manifest(self) -> dict[str, Any]:
        buf = (ctypes.c_uint8 * BLOCK_BYTES)()
        rc = self._lib.mflashkv_bridge_read_host(
            self._handle,
            ctypes.c_uint64(HEADER_LBA),
            ctypes.c_uint32(1),
            ctypes.byref(buf),
        )
        if rc != 0:
            raise RuntimeError(f"Failed to read MFlashKV PLE header LBA 0: rc={rc}")
        return decode_header_block(bytes(buf))

    def attach_and_verify(
        self,
        *,
        expected_total_rows: int,
        expected_row_bytes: int,
        expected_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        manifest = self.read_manifest()
        total_rows = int(manifest["total_rows"])
        row_bytes = int(manifest["row_bytes"])
        rows_per_block = int(manifest["rows_per_block"])
        base_lba = int(manifest["base_lba"])
        if total_rows != expected_total_rows:
            raise RuntimeError(
                f"MFlashKV PLE total_rows mismatch: nvme={total_rows}, "
                f"expected={expected_total_rows}"
            )
        if row_bytes != expected_row_bytes:
            raise RuntimeError(
                f"MFlashKV PLE row_bytes mismatch: nvme={row_bytes}, "
                f"expected={expected_row_bytes}"
            )
        if rows_per_block != BLOCK_BYTES // row_bytes:
            raise RuntimeError(
                f"MFlashKV PLE rows_per_block mismatch: {rows_per_block}"
            )
        if expected_fingerprint and manifest.get("fingerprint") != expected_fingerprint:
            raise RuntimeError(
                f"MFlashKV PLE checkpoint fingerprint mismatch: "
                f"nvme={manifest.get('fingerprint')}, expected={expected_fingerprint}"
            )

        self.total_rows = total_rows
        self.row_bytes = row_bytes
        self.rows_per_block = rows_per_block
        self.base_lba = base_lba
        self.manifest = manifest

        # Spot-check sample rows recorded in LBA 0 manifest via the real gather path.
        sample_ids = manifest.get("sample_row_ids")
        sample_sha = manifest.get("sample_sha256")
        if sample_ids and sample_sha:
            ids_arr = np.asarray(sample_ids, dtype=np.int64)
            rows = self.gather_rows(ids_arr)
            got_sha = hashlib.sha256(rows.tobytes()).hexdigest()
            if got_sha != sample_sha:
                raise RuntimeError(
                    f"MFlashKV PLE spot-check digest mismatch: got={got_sha}, "
                    f"expected={sample_sha}"
                )
            # Reset gather stats after verification spot-check.
            self._lib.mflashkv_bridge_reset_gather_stats(self._handle)

        gs = self.gather_stats()
        logger.info(
            "MFlashKV PLE attached: rows=%d row_bytes=%d (%d rows/4KiB block, %.2f GiB on NVMe), "
            "gpu=%d qid=%d cache=%d MiB (%d slots) fingerprint=%s spot_check=OK",
            self.total_rows,
            self.row_bytes,
            self.rows_per_block,
            (int(manifest["total_blocks"]) * BLOCK_BYTES) / (2**30),
            self.gpu,
            self.qid,
            self.cache_mib,
            gs["cache_slots"],
            manifest.get("fingerprint", "unknown"),
        )
        return manifest

    def gather_rows_into(self, flat_ids: np.ndarray, out_u8_2d: np.ndarray) -> None:
        if flat_ids.size == 0:
            return
        if flat_ids.dtype != np.int64 or not flat_ids.flags.c_contiguous:
            flat_ids = np.ascontiguousarray(flat_ids, dtype=np.int64)
        if not out_u8_2d.flags.c_contiguous:
            raise ValueError("MFlashKV PLE output buffer must be C-contiguous")
        n = int(flat_ids.size)
        rc = self._lib.mflashkv_bridge_gather_rows(
            self._handle,
            flat_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_uint32(n),
            ctypes.c_uint32(self.row_bytes),
            ctypes.c_uint32(self.rows_per_block),
            ctypes.c_uint64(self.base_lba),
            ctypes.c_void_p(out_u8_2d.ctypes.data),
        )
        if rc != 0:
            raise RuntimeError(
                f"mflashkv_bridge_gather_rows failed: rc={rc} (num_rows={n})"
            )
        self._calls += 1
        if self.log_interval > 0 and (self._calls % self.log_interval) == 0:
            gs = self.gather_stats()
            total_req = max(1, gs["rows_requested"])
            hit_pct = 100.0 * gs["cache_hits"] / total_req
            avg_us = (gs["total_gather_ns"] / max(1, gs["calls"])) / 1e3
            nvme_s = max(1e-9, gs["total_nvme_ns"] / 1e9)
            iops = gs["nvme_blocks_read"] / nvme_s
            logger.info(
                "MFlashKV PLE stats: calls=%d rows=%d cache_hit=%.1f%% "
                "nvme_blks=%d avg_call=%.1f us nvme_rate=%.1f kIOPS cache_fill=%d/%d",
                gs["calls"],
                gs["rows_requested"],
                hit_pct,
                gs["nvme_blocks_read"],
                avg_us,
                iops / 1e3,
                gs["cache_filled"],
                gs["cache_slots"],
            )

    def gather_rows(self, flat_ids: np.ndarray) -> np.ndarray:
        out = np.empty((flat_ids.size, self.row_bytes), dtype=np.uint8)
        self.gather_rows_into(flat_ids, out)
        return out

    def gather_stats(self) -> dict[str, int]:
        st = _MFlashKVGatherStats()
        self._lib.mflashkv_bridge_get_gather_stats(self._handle, ctypes.byref(st))
        return {
            "calls": int(st.calls),
            "rows_requested": int(st.rows_requested),
            "cache_hits": int(st.cache_hits),
            "cache_misses": int(st.cache_misses),
            "nvme_blocks_read": int(st.nvme_blocks_read),
            "total_gather_ns": int(st.total_gather_ns),
            "total_nvme_ns": int(st.total_nvme_ns),
            "cache_slots": int(st.cache_slots),
            "cache_filled": int(st.cache_filled),
        }

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            try:
                self._lib.mflashkv_bridge_close(handle)
            except Exception:
                pass


def _read_row_from_shards(
    entries: list[PLEShardEntry],
    shard_starts: list[int],
    row_id: int,
) -> bytes:
    # Binary search shard
    lo, hi = 0, len(entries) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if shard_starts[mid] <= row_id:
            lo = mid
        else:
            hi = mid - 1
    e = entries[lo]
    local_row = row_id - shard_starts[lo]
    with open(e.file_path, "rb") as f:
        f.seek(e.data_offset + local_row * e.row_bytes)
        return f.read(e.row_bytes)


def pack_ple_checkpoint_to_mflashkv(
    model_dir: str | Path,
    *,
    gpu: int = 0,
    target_index: int = 0,
    qid: int = 1,
    device_path: str = "/dev/mflashkv_target",
    bridge_lib: str | None = None,
    chunk_blocks_write: int = 16384,  # 64 MiB per NVMe slab write
    force: bool = False,
    verify_rows: int = 4096,
) -> dict[str, Any]:
    """Pack all PLE safetensors shards onto raw NVMe with 25 rows/4KiB block layout."""
    entries, fingerprint = discover_ple_shards(model_dir)
    row_bytes = entries[0].row_bytes
    if any(e.row_bytes != row_bytes for e in entries):
        raise ValueError("Inconsistent row_bytes across PLE shards")
    rows_per_block = BLOCK_BYTES // row_bytes
    total_rows = sum(e.num_rows for e in entries)
    total_blocks = (total_rows + rows_per_block - 1) // rows_per_block

    shard_starts: list[int] = []
    acc = 0
    for e in entries:
        shard_starts.append(acc)
        acc += e.num_rows

    store = MFlashKVPLEStore(
        gpu=gpu,
        target_index=target_index,
        qid=qid,
        device_path=device_path,
        chunk_blocks=32,
        cache_mib=0,
        bridge_lib=bridge_lib,
    )
    try:
        # Check if already packed with matching fingerprint unless --force.
        if not force:
            try:
                existing = store.attach_and_verify(
                    expected_total_rows=total_rows,
                    expected_row_bytes=row_bytes,
                    expected_fingerprint=fingerprint,
                )
                print(
                    f"[mflash_ple] Already packed & verified on {device_path}: "
                    f"fingerprint={fingerprint}, total_rows={total_rows}, "
                    f"blocks={existing['total_blocks']} ({existing['total_blocks'] * 4096 / 2**30:.2f} GiB)"
                )
                return existing
            except Exception as exc:
                print(f"[mflash_ple] Packing required ({exc})")

        st = _MFlashKVStats()
        store._lib.mflashkv_bridge_get_stats(store._handle, ctypes.byref(st))
        if DATA_BASE_LBA + total_blocks > int(st.block_count):
            raise RuntimeError(
                f"NVMe device too small: need {DATA_BASE_LBA + total_blocks} blocks, "
                f"device has {st.block_count}"
            )

        print(
            f"[mflash_ple] Packing {len(entries)} PLE shards ({total_rows:,} rows x {row_bytes} B = "
            f"{total_rows * row_bytes / 2**30:.2f} GiB) -> {total_blocks:,} blocks "
            f"({total_blocks * BLOCK_BYTES / 2**30:.2f} GiB, {rows_per_block} rows/4KiB block) "
            f"onto {device_path}..."
        )

        # Streaming carry-over buffer (at most rows_per_block - 1 rows)
        carry = np.empty((0, row_bytes), dtype=np.uint8)
        used_bytes = rows_per_block * row_bytes
        stage_cap_rows = chunk_blocks_write * rows_per_block
        stage_rows = np.empty((stage_cap_rows, row_bytes), dtype=np.uint8)
        stage_blocks = np.zeros((chunk_blocks_write, BLOCK_BYTES), dtype=np.uint8)
        stage_row_pos = 0
        next_lba = DATA_BASE_LBA
        t0 = time.perf_counter()
        blocks_written = 0

        def flush_stage(n_blocks: int) -> None:
            nonlocal next_lba, blocks_written
            if n_blocks <= 0:
                return
            stage_blocks[:n_blocks, :used_bytes] = stage_rows[
                : n_blocks * rows_per_block
            ].reshape(n_blocks, used_bytes)
            rc = store._lib.mflashkv_bridge_write_host(
                store._handle,
                ctypes.c_uint64(next_lba),
                ctypes.c_uint32(n_blocks),
                ctypes.c_void_p(stage_blocks.ctypes.data),
                ctypes.c_int(0),  # fua=0 for full 3.15 GB/s streaming write speed
            )
            if rc != 0:
                raise RuntimeError(
                    f"mflashkv_bridge_write_host failed at lba={next_lba} count={n_blocks}: rc={rc}"
                )
            next_lba += n_blocks
            blocks_written += n_blocks

        read_chunk_rows = 262144  # ~40 MiB per disk read

        for e in entries:
            with open(e.file_path, "rb") as f:
                f.seek(e.data_offset)
                rem_rows = e.num_rows
                while rem_rows > 0:
                    take = min(rem_rows, read_chunk_rows)
                    raw = f.read(take * row_bytes)
                    if len(raw) != take * row_bytes:
                        raise IOError(f"Short read on {e.file_path}")
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(take, row_bytes)
                    if carry.shape[0] > 0:
                        arr = np.concatenate([carry, arr], axis=0)
                        carry = np.empty((0, row_bytes), dtype=np.uint8)

                    pos = 0
                    n_arr = arr.shape[0]
                    while pos < n_arr:
                        space = stage_cap_rows - stage_row_pos
                        n_copy = min(space, n_arr - pos)
                        stage_rows[stage_row_pos : stage_row_pos + n_copy] = arr[
                            pos : pos + n_copy
                        ]
                        stage_row_pos += n_copy
                        pos += n_copy
                        if stage_row_pos == stage_cap_rows:
                            flush_stage(chunk_blocks_write)
                            stage_row_pos = 0
                    rem_rows -= take

            if (e.shard_index + 1) % 16 == 0 or e.shard_index == len(entries) - 1:
                dt = max(1e-6, time.perf_counter() - t0)
                gb = (blocks_written * BLOCK_BYTES) / 1e9
                print(
                    f"  shard {e.shard_index + 1:3d}/{len(entries)}: "
                    f"{blocks_written:,}/{total_blocks:,} blocks ({gb:.2f} GB, {gb / dt:.2f} GB/s)",
                    flush=True,
                )

        # Flush remaining partial stage
        if stage_row_pos > 0:
            rem_blocks = (stage_row_pos + rows_per_block - 1) // rows_per_block
            rem_padded_rows = rem_blocks * rows_per_block
            if rem_padded_rows > stage_row_pos:
                stage_rows[stage_row_pos:rem_padded_rows].fill(0)
            flush_stage(rem_blocks)
            stage_row_pos = 0

        if blocks_written != total_blocks:
            raise RuntimeError(
                f"Internal packing mismatch: blocks_written={blocks_written} != {total_blocks}"
            )

        # Build deterministic spot-check sample row IDs across the whole table
        sample_ids = sorted(
            {
                0,
                1,
                24,
                25,
                26,
                total_rows - 26,
                total_rows - 25,
                total_rows - 2,
                total_rows - 1,
                *(shard_starts[i] for i in range(0, len(entries), 4)),
                *(shard_starts[i] - 1 for i in range(4, len(entries), 4)),
            }
        )
        sample_bytes = b"".join(
            _read_row_from_shards(entries, shard_starts, rid) for rid in sample_ids
        )
        sample_sha = hashlib.sha256(sample_bytes).hexdigest()

        manifest = {
            "version": 1,
            "model_dir": str(Path(model_dir).resolve()),
            "fingerprint": fingerprint,
            "total_rows": total_rows,
            "row_bytes": row_bytes,
            "rows_per_block": rows_per_block,
            "base_lba": DATA_BASE_LBA,
            "total_blocks": total_blocks,
            "sample_row_ids": sample_ids,
            "sample_sha256": sample_sha,
        }
        hdr_bytes = encode_header_block(manifest)
        hdr_arr = np.frombuffer(hdr_bytes, dtype=np.uint8)
        rc = store._lib.mflashkv_bridge_write_host(
            store._handle,
            ctypes.c_uint64(HEADER_LBA),
            ctypes.c_uint32(1),
            ctypes.c_void_p(hdr_arr.ctypes.data),
            ctypes.c_int(1),  # fua=1 atomic commit for LBA 0 header
        )
        if rc != 0:
            raise RuntimeError(f"Failed to write LBA 0 manifest header: rc={rc}")

        elapsed = time.perf_counter() - t0
        print(
            f"[mflash_ple] Pack complete in {elapsed:.2f} s "
            f"({total_blocks * BLOCK_BYTES / 1e9 / elapsed:.2f} GB/s). Verifying..."
        )

        # Attach & spot-check LBA 0
        store.attach_and_verify(
            expected_total_rows=total_rows,
            expected_row_bytes=row_bytes,
            expected_fingerprint=fingerprint,
        )

        # Deep random verification across the full table
        if verify_rows > 0:
            rng = np.random.default_rng(20261213)
            test_ids = np.concatenate(
                [
                    np.asarray(sample_ids, dtype=np.int64),
                    rng.integers(0, total_rows, size=verify_rows, dtype=np.int64),
                ]
            )
            t_v0 = time.perf_counter()
            got = store.gather_rows(test_ids)
            t_v1 = time.perf_counter()
            # Compare 256 random points against raw safetensors files
            check_idx = rng.choice(
                len(test_ids), size=min(256, len(test_ids)), replace=False
            )
            mismatches = 0
            for ci in check_idx:
                rid = int(test_ids[ci])
                ref = _read_row_from_shards(entries, shard_starts, rid)
                if got[ci].tobytes() != ref:
                    mismatches += 1
                    if mismatches <= 5:
                        print(f"  MISMATCH at row_id={rid}!", file=sys.stderr)
            if mismatches:
                raise RuntimeError(f"Verification FAILED: {mismatches} row mismatches!")
            print(
                f"[mflash_ple] Verified {len(test_ids)} gathered rows "
                f"({(t_v1 - t_v0) * 1e3:.2f} ms, {len(check_idx)}/{len(check_idx)} byte-exact "
                f"vs safetensors)!"
            )

        return manifest
    finally:
        store.close()


def benchmark_gather(
    *,
    cache_mib: int = 8192,
    gpu: int = 0,
    qid: int = 1,
    device_path: str = "/dev/mflashkv_target",
    bridge_lib: str | None = None,
) -> None:
    store = MFlashKVPLEStore(
        gpu=gpu,
        qid=qid,
        device_path=device_path,
        cache_mib=cache_mib,
        bridge_lib=bridge_lib,
    )
    try:
        m = store.read_manifest()
        store.attach_and_verify(
            expected_total_rows=int(m["total_rows"]),
            expected_row_bytes=int(m["row_bytes"]),
        )
        rng = np.random.default_rng(42)
        total_rows = store.total_rows

        for label, n_rows, iters in [
            ("decode_1tok_16rows (cold)", 16, 100),
            ("decode_dflash7_112rows (cold)", 112, 100),
            ("prefill_1024tok_16384rows (cold)", 16384, 5),
        ]:
            times_ms = []
            for _ in range(iters):
                ids = rng.integers(0, total_rows, size=n_rows, dtype=np.int64)
                t0 = time.perf_counter()
                _ = store.gather_rows(ids)
                times_ms.append((time.perf_counter() - t0) * 1e3)
            med = float(np.median(times_ms))
            p95 = float(np.percentile(times_ms, 95))
            print(f"  {label:35s}: median={med:7.3f} ms  p95={p95:7.3f} ms")

        if cache_mib > 0:
            hot_ids = rng.integers(0, total_rows, size=112, dtype=np.int64)
            _ = store.gather_rows(hot_ids)
            times_ms = []
            for _ in range(500):
                t0 = time.perf_counter()
                _ = store.gather_rows(hot_ids)
                times_ms.append((time.perf_counter() - t0) * 1e3)
            print(
                f"  {'decode_dflash7_112rows (warm hit)':35s}: "
                f"median={float(np.median(times_ms)):7.4f} ms  "
                f"p95={float(np.percentile(times_ms, 95)):7.4f} ms"
            )
        print("  stats:", store.gather_stats())
    finally:
        store.close()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="MFlashKV raw NVMe PLE tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack PLE shards from model_dir onto raw NVMe")
    p_pack.add_argument("model_dir", type=str)
    p_pack.add_argument("--gpu", type=int, default=0)
    p_pack.add_argument("--qid", type=int, default=1)
    p_pack.add_argument("--device", type=str, default="/dev/mflashkv_target")
    p_pack.add_argument("--bridge-lib", type=str, default=None)
    p_pack.add_argument("--force", action="store_true")
    p_pack.add_argument("--verify-rows", type=int, default=4096)

    p_bench = sub.add_parser(
        "bench", help="Benchmark MFlashKV PLE random gather latencies"
    )
    p_bench.add_argument("--gpu", type=int, default=0)
    p_bench.add_argument("--qid", type=int, default=1)
    p_bench.add_argument("--device", type=str, default="/dev/mflashkv_target")
    p_bench.add_argument("--bridge-lib", type=str, default=None)
    p_bench.add_argument("--cache-mib", type=int, default=8192)

    args = parser.parse_args()
    if args.cmd == "pack":
        pack_ple_checkpoint_to_mflashkv(
            args.model_dir,
            gpu=args.gpu,
            qid=args.qid,
            device_path=args.device,
            bridge_lib=args.bridge_lib,
            force=args.force,
            verify_rows=args.verify_rows,
        )
    elif args.cmd == "bench":
        benchmark_gather(
            cache_mib=args.cache_mib,
            gpu=args.gpu,
            qid=args.qid,
            device_path=args.device,
            bridge_lib=args.bridge_lib,
        )


if __name__ == "__main__":
    _main()
