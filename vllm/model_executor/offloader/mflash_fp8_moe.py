# SPDX-License-Identifier: Apache-2.0
"""MFlashKV 3-tier (VRAM -> Bounded Pinned RAM -> Raw NVMe) backend for SM70 FP8 MoE.

Designed for large FP8 block-quantized MoE models (e.g. Qwen3.8-Flash-Next-FP8:
48 layers x 512 experts x [640, 2560] = 112.5 GiB) running on 4x Tesla V100 32 GB
with Expert Parallelism (EP=4 -> 128 unsharded experts/GPU = 28.125 GiB/GPU).

Architecture:
  - Partition B on /dev/mflashkv_target (default base LBA 16,777,216 = 64 GiB,
    strictly past Partition A's 48.83 GiB PLE table at LBA 0..~12.8M).
  - Offline packer (`pack` CLI) streams FP8 safetensors shards layer-by-layer,
    runs `sm70_ops.fp8_sm70_prepare()` per expert, packs the 4 TurboMind tensors
    (w13_tm_weight, w2_tm_weight, w13_tm_scales, w2_tm_scales) into one contiguous
    4 KiB-aligned blob per expert (~4.762 MiB = 1,219 NVMe blocks), writes directly
    to raw NVMe via `mflashkv_bridge_write_slabs_gpu`, and commits an atomic
    `MFMOE001` manifest header with SHA256 spot-checks.
  - Runtime 3-tier hierarchy per EP rank (zero lock contention via per-rank NVMe
    queue `qid = base_qid + rank`, default QIDs 2..5, disjoint from PLE QID 1):
      * Tier 0 (VRAM): `V` fixed TurboMind expert slots per layer (default 76/128
        = 59.4% resident in 900 GB/s HBM2), indexed through `layer._expert_map`
        with fixed `strided_ptrs` (never rebuilt at runtime).
      * Tier 1 (Bounded Pinned Host RAM): Exclusive LRU pool across all layers
        (`VLLM_MOE_MFLASHKV_RAM_MIB`, default 5120 MiB/rank = 20 GiB total across
        4 GPUs -> ~1,075 more experts/rank; zero OS page cache / swap).
      * Tier 2 (Raw NVMe via MFlashKV): Batched GPU-driven PCIe DMA reads
        (`mflashkv_bridge_read_slabs_gpu`, chunk_blocks=128 = 512 KiB commands)
        into a 4 KiB-aligned GPU staging buffer, then fast HBM2 D2D scatter.
  - Windowed prefill: when a large prefill batch activates > V local experts in
    one layer, splits into <= ceil(local_experts / V) windows via `expert_map`
    (`-1` masking) and sums outputs bit-exactly.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import json
import logging
import os
import re
import struct
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

BLOCK_BYTES = 4096
HEADER_MAGIC = b"MFMOE001"
DEFAULT_BASE_LBA = 16_777_216  # 64 GiB offset, strictly past 48.83 GiB PLE table
DEFAULT_DEVICE = "/dev/mflashkv_target"
DEFAULT_BASE_QID = 2  # QID 1 is reserved for PLE offload worker
DEFAULT_PACK_QID = 6  # Disjoint from PLE (1) and runtime TP0..TP3 (2..5)
DEFAULT_CHUNK_BLOCKS = 128  # 512 KiB NVMe commands
DEFAULT_VRAM_SLOTS = 76  # 76/128 = 59.4% per layer (~16.96 GiB/GPU across 48 layers)
DEFAULT_RAM_MIB = 5120  # 5 GiB pinned RAM per rank (20 GiB across 4 ranks)
DEFAULT_STAGE_SLOTS = 32  # ~152 MiB GPU staging buffer per rank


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
            here.parents[3] / "csrc" / "mflash_moe_io" / "libmflashkv_bridge.so",
            Path.home()
            / "Work"
            / "ReVolta-mflash"
            / "csrc"
            / "mflash_moe_io"
            / "libmflashkv_bridge.so",
        ]
    )
    return candidates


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

    lib.mflashkv_bridge_read_slabs_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.mflashkv_bridge_read_slabs_gpu.restype = ctypes.c_int

    lib.mflashkv_bridge_write_slabs_gpu.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.mflashkv_bridge_write_slabs_gpu.restype = ctypes.c_int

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


def load_bridge_lib(bridge_lib: str | None = None) -> ctypes.CDLL:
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


def encode_header_block(manifest: dict[str, Any]) -> bytes:
    payload = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    max_payload = BLOCK_BYTES - 16
    if len(payload) > max_payload:
        raise ValueError(f"MoE manifest too large ({len(payload)} > {max_payload})")
    digest = hashlib.sha256(payload).digest()[:4]
    header = HEADER_MAGIC + struct.pack("<I", len(payload)) + digest + payload
    return header + b"\x00" * (BLOCK_BYTES - len(header))


def decode_header_block(raw: bytes, base_lba: int) -> dict[str, Any]:
    if len(raw) != BLOCK_BYTES:
        raise ValueError(f"Expected {BLOCK_BYTES}-byte header block, got {len(raw)}")
    if raw[:8] != HEADER_MAGIC:
        raise RuntimeError(
            f"MFlashKV NVMe LBA {base_lba} does not contain a valid MoE manifest "
            f"(magic={raw[:8]!r}, expected={HEADER_MAGIC!r}). "
            f"Run: python3 -m vllm.model_executor.offloader.mflash_fp8_moe pack <model_dir>"
        )
    (payload_len,) = struct.unpack("<I", raw[8:12])
    if payload_len == 0 or payload_len > BLOCK_BYTES - 16:
        raise RuntimeError(f"Corrupt MFlashKV MoE manifest length: {payload_len}")
    expected_digest = raw[12:16]
    payload = raw[16 : 16 + payload_len]
    actual_digest = hashlib.sha256(payload).digest()[:4]
    if actual_digest != expected_digest:
        raise RuntimeError("Corrupt MFlashKV MoE manifest checksum mismatch")
    return json.loads(payload.decode("utf-8"))


def alloc_aligned_cuda_buffer(
    num_bytes: int, device: torch.device, alignment: int = BLOCK_BYTES
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a CUDA uint8 buffer whose data_ptr() is guaranteed `alignment`-aligned.

    Returns (backing_tensor, aligned_view). Caller MUST keep `backing_tensor` alive.
    """
    backing = torch.empty(num_bytes + alignment, dtype=torch.uint8, device=device)
    ptr = backing.data_ptr()
    pad = (-ptr) % alignment
    view = backing.narrow(0, pad, num_bytes)
    assert view.data_ptr() % alignment == 0
    return backing, view


def extract_moe_layer_idx(layer_name: str) -> int:
    parts = layer_name.split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "layers":
            try:
                return int(parts[idx + 1])
            except ValueError:
                return -1
    return -1


def is_mflash_fp8_moe_enabled() -> bool:
    return os.environ.get("VLLM_MOE_MFLASHKV", "0") == "1"


def mflash_noop_weight_loader(
    layer: Any,
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: str,
    expert_id: int,
) -> None:
    """No-op packed_expert_loader used when VLLM_MOE_MFLASHKV=1 skips disk loading."""
    del layer, param, loaded_weight, shard_id, expert_id
    return None


@dataclass(frozen=True)
class BlobLayout:
    w13_w_shape: tuple[int, int]
    w13_s_shape: tuple[int, int]
    w13_meta: tuple[int, int]
    w2_w_shape: tuple[int, int]
    w2_s_shape: tuple[int, int]
    w2_meta: tuple[int, int]
    w13_w_off: int
    w13_w_bytes: int
    w2_w_off: int
    w2_w_bytes: int
    w13_s_off: int
    w13_s_bytes: int
    w2_s_off: int
    w2_s_bytes: int
    blob_bytes: int
    blocks_per_expert: int

    @classmethod
    def from_manifest(cls, m: dict[str, Any]) -> "BlobLayout":
        w13_w_bytes = int(m["w13_weight_bytes"])
        w2_w_bytes = int(m["w2_weight_bytes"])
        w13_s_bytes = int(m["w13_scale_bytes"])
        w2_s_bytes = int(m["w2_scale_bytes"])
        w13_w_off = 0
        w2_w_off = w13_w_off + w13_w_bytes
        w13_s_off = w2_w_off + w2_w_bytes
        w2_s_off = w13_s_off + w13_s_bytes
        blob_bytes = int(m["blob_bytes"])
        blocks_per_expert = int(m["blocks_per_expert"])
        assert blob_bytes == blocks_per_expert * BLOCK_BYTES
        assert w2_s_off + w2_s_bytes <= blob_bytes
        return cls(
            w13_w_shape=tuple(int(x) for x in m["w13_weight_shape"]),
            w13_s_shape=tuple(int(x) for x in m["w13_scale_shape"]),
            w13_meta=tuple(int(x) for x in m["w13_meta"]),
            w2_w_shape=tuple(int(x) for x in m["w2_weight_shape"]),
            w2_s_shape=tuple(int(x) for x in m["w2_scale_shape"]),
            w2_meta=tuple(int(x) for x in m["w2_meta"]),
            w13_w_off=w13_w_off,
            w13_w_bytes=w13_w_bytes,
            w2_w_off=w2_w_off,
            w2_w_bytes=w2_w_bytes,
            w13_s_off=w13_s_off,
            w13_s_bytes=w13_s_bytes,
            w2_s_off=w2_s_off,
            w2_s_bytes=w2_s_bytes,
            blob_bytes=blob_bytes,
            blocks_per_expert=blocks_per_expert,
        )

    @classmethod
    def from_sample_tensors(
        cls,
        w13_tm_w: torch.Tensor,
        w13_tm_s: torch.Tensor,
        w13_meta: torch.Tensor,
        w2_tm_w: torch.Tensor,
        w2_tm_s: torch.Tensor,
        w2_meta: torch.Tensor,
    ) -> "BlobLayout":
        assert w13_tm_w.dtype == torch.uint8 and w2_tm_w.dtype == torch.uint8
        assert w13_tm_s.dtype == torch.float16 and w2_tm_s.dtype == torch.float16
        w13_w_bytes = w13_tm_w.numel() * w13_tm_w.element_size()
        w2_w_bytes = w2_tm_w.numel() * w2_tm_w.element_size()
        w13_s_bytes = w13_tm_s.numel() * w13_tm_s.element_size()
        w2_s_bytes = w2_tm_s.numel() * w2_tm_s.element_size()
        raw_total = w13_w_bytes + w2_w_bytes + w13_s_bytes + w2_s_bytes
        blocks_per_expert = (raw_total + BLOCK_BYTES - 1) // BLOCK_BYTES
        blob_bytes = blocks_per_expert * BLOCK_BYTES
        return cls(
            w13_w_shape=(int(w13_tm_w.shape[0]), int(w13_tm_w.shape[1])),
            w13_s_shape=(int(w13_tm_s.shape[0]), int(w13_tm_s.shape[1])),
            w13_meta=(int(w13_meta[0].item()), int(w13_meta[1].item())),
            w2_w_shape=(int(w2_tm_w.shape[0]), int(w2_tm_w.shape[1])),
            w2_s_shape=(int(w2_tm_s.shape[0]), int(w2_tm_s.shape[1])),
            w2_meta=(int(w2_meta[0].item()), int(w2_meta[1].item())),
            w13_w_off=0,
            w13_w_bytes=w13_w_bytes,
            w2_w_off=w13_w_bytes,
            w2_w_bytes=w2_w_bytes,
            w13_s_off=w13_w_bytes + w2_w_bytes,
            w13_s_bytes=w13_s_bytes,
            w2_s_off=w13_w_bytes + w2_w_bytes + w13_s_bytes,
            w2_s_bytes=w2_s_bytes,
            blob_bytes=blob_bytes,
            blocks_per_expert=blocks_per_expert,
        )

    def pack_into_blob(
        self,
        dst_blob: torch.Tensor,
        w13_w: torch.Tensor,
        w13_s: torch.Tensor,
        w2_w: torch.Tensor,
        w2_s: torch.Tensor,
    ) -> None:
        dst_blob.narrow(0, self.w13_w_off, self.w13_w_bytes).copy_(
            w13_w.contiguous().view(torch.uint8).view(-1)
        )
        dst_blob.narrow(0, self.w2_w_off, self.w2_w_bytes).copy_(
            w2_w.contiguous().view(torch.uint8).view(-1)
        )
        dst_blob.narrow(0, self.w13_s_off, self.w13_s_bytes).copy_(
            w13_s.contiguous().view(torch.uint8).view(-1)
        )
        dst_blob.narrow(0, self.w2_s_off, self.w2_s_bytes).copy_(
            w2_s.contiguous().view(torch.uint8).view(-1)
        )
        tail = self.w2_s_off + self.w2_s_bytes
        if tail < self.blob_bytes:
            dst_blob.narrow(0, tail, self.blob_bytes - tail).zero_()

    def unpack_from_blob(
        self,
        src_blob: torch.Tensor,
        dst_w13_w: torch.Tensor,
        dst_w13_s: torch.Tensor,
        dst_w2_w: torch.Tensor,
        dst_w2_s: torch.Tensor,
        *,
        non_blocking: bool = False,
    ) -> None:
        dst_w13_w.view(torch.uint8).view(-1).copy_(
            src_blob.narrow(0, self.w13_w_off, self.w13_w_bytes),
            non_blocking=non_blocking,
        )
        dst_w2_w.view(torch.uint8).view(-1).copy_(
            src_blob.narrow(0, self.w2_w_off, self.w2_w_bytes),
            non_blocking=non_blocking,
        )
        dst_w13_s.view(torch.uint8).view(-1).copy_(
            src_blob.narrow(0, self.w13_s_off, self.w13_s_bytes),
            non_blocking=non_blocking,
        )
        dst_w2_s.view(torch.uint8).view(-1).copy_(
            src_blob.narrow(0, self.w2_s_off, self.w2_s_bytes),
            non_blocking=non_blocking,
        )

    def pack_from_layer_slot(
        self,
        dst_blob: torch.Tensor,
        src_w13_w: torch.Tensor,
        src_w13_s: torch.Tensor,
        src_w2_w: torch.Tensor,
        src_w2_s: torch.Tensor,
        *,
        non_blocking: bool = False,
    ) -> None:
        dst_blob.narrow(0, self.w13_w_off, self.w13_w_bytes).copy_(
            src_w13_w.view(torch.uint8).view(-1), non_blocking=non_blocking
        )
        dst_blob.narrow(0, self.w2_w_off, self.w2_w_bytes).copy_(
            src_w2_w.view(torch.uint8).view(-1), non_blocking=non_blocking
        )
        dst_blob.narrow(0, self.w13_s_off, self.w13_s_bytes).copy_(
            src_w13_s.view(torch.uint8).view(-1), non_blocking=non_blocking
        )
        dst_blob.narrow(0, self.w2_s_off, self.w2_s_bytes).copy_(
            src_w2_s.view(torch.uint8).view(-1), non_blocking=non_blocking
        )


class _PinnedRamPool:
    """Strictly bounded LRU cache in pinned host RAM (zero OS page cache / swap)."""

    def __init__(self, ram_mib: int, blob_bytes: int) -> None:
        self.blob_bytes = blob_bytes
        self.ram_mib = max(0, int(ram_mib))
        self.num_slots = (self.ram_mib * 1024 * 1024) // blob_bytes if self.ram_mib > 0 else 0
        self.pool: torch.Tensor | None = None
        if self.num_slots > 0:
            self.pool = torch.empty(
                (self.num_slots, blob_bytes), dtype=torch.uint8, pin_memory=True
            )
        # OrderedDict[(layer_idx, global_expert_id) -> ram_slot]
        self._entries: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._free_slots: list[int] = list(range(self.num_slots - 1, -1, -1))

    @property
    def enabled(self) -> bool:
        return self.pool is not None and self.num_slots > 0

    def contains(self, key: tuple[int, int]) -> bool:
        return key in self._entries

    def get_slot(self, key: tuple[int, int]) -> int | None:
        slot = self._entries.get(key)
        if slot is not None:
            self._entries.move_to_end(key)
        return slot

    def allocate_slot(
        self, key: tuple[int, int], protected_slots: set[int] | None = None
    ) -> int | None:
        assert self.enabled
        existing = self._entries.get(key)
        if existing is not None:
            self._entries.move_to_end(key)
            return existing
        if self._free_slots:
            slot = self._free_slots.pop()
            self._entries[key] = slot
            return slot
        if not protected_slots:
            _, slot = self._entries.popitem(last=False)
            self._entries[key] = slot
            return slot
        victim_key = None
        victim_slot = -1
        for k, s in self._entries.items():
            if s not in protected_slots:
                victim_key = k
                victim_slot = s
                break
        if victim_key is None:
            return None
        del self._entries[victim_key]
        self._entries[key] = victim_slot
        return victim_slot

    def blob_view(self, slot: int) -> torch.Tensor:
        assert self.pool is not None
        return self.pool[slot]


class MFlashKVFp8MoEStore:
    """Per-rank MFlashKV raw NVMe + Tier-1 pinned host RAM store for SM70 FP8 MoE."""

    _INSTANCES: dict[int, "MFlashKVFp8MoEStore"] = {}

    def __init__(
        self,
        *,
        device: torch.device,
        ep_rank: int,
        ep_size: int,
        device_path: str,
        base_lba: int,
        qid: int,
        chunk_blocks: int,
        vram_slots_per_layer: int,
        ram_mib: int,
        stage_slots: int,
        writeback_to_ram: bool,
        log_interval: int,
        bridge_lib: str | None = None,
    ) -> None:
        self.device = device
        self.gpu = int(device.index if device.index is not None else torch.cuda.current_device())
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.device_path = device_path
        self.base_lba = base_lba
        self.qid = qid
        self.chunk_blocks = chunk_blocks
        self.vram_slots_per_layer = vram_slots_per_layer
        self.writeback_to_ram = writeback_to_ram
        self.log_interval = log_interval

        self._lib = load_bridge_lib(bridge_lib)
        self._handle = self._lib.mflashkv_bridge_open(
            self.gpu,
            0,
            self.qid,
            self.device_path.encode("utf-8"),
            self.chunk_blocks,
        )
        if not self._handle:
            raise RuntimeError(
                f"MFlashKV MoE failed to open {self.device_path} "
                f"(gpu={self.gpu}, qid={self.qid}, chunk_blocks={self.chunk_blocks}). "
                "Verify --device /dev/mflashkv_target --cap-add SYS_RAWIO --ulimit memlock=-1."
            )
        atexit.register(self.close)

        # Read and verify MFMOE001 manifest at base_lba
        hdr_buf = np.empty(BLOCK_BYTES, dtype=np.uint8)
        rc = self._lib.mflashkv_bridge_read_host(
            self._handle, self.base_lba, 1, hdr_buf.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"MFlashKV MoE failed to read header LBA {self.base_lba}: rc={rc}")
        self.manifest = decode_header_block(hdr_buf.tobytes(), self.base_lba)
        self.layout = BlobLayout.from_manifest(self.manifest)
        self.num_layers = int(self.manifest["num_layers"])
        self.num_experts = int(self.manifest["num_experts"])
        self.hidden_size = int(self.manifest["hidden_size"])
        self.intermediate_size = int(self.manifest["intermediate_size"])
        self.group_size = int(self.manifest["group_size"])
        self.data_base_lba = int(self.manifest["data_base_lba"])
        self.packed_layers: set[int] = set(
            int(x) for x in self.manifest.get("packed_layers", range(self.num_layers))
        )

        self._verify_spot_checks()

        # Allocate 4 KiB-aligned GPU staging buffer
        self._stage_cap = 0
        self._stage_backing: torch.Tensor | None = None
        self._stage_view: torch.Tensor | None = None
        self._ensure_stage_slots(max(1, stage_slots))

        # Allocate strictly bounded Tier-1 pinned host RAM pool
        self.ram_pool = _PinnedRamPool(ram_mib=ram_mib, blob_bytes=self.layout.blob_bytes)

        # Pre-allocated ctypes arrays for slab submission
        self._req_cap = 0
        self._c_first_blocks: Any = None
        self._c_block_counts: Any = None
        self._c_gpu_ptrs: Any = None
        self._ensure_req_arrays(max(16, stage_slots))

        # Aggregate runtime metrics
        self.calls = 0
        self.total_expert_reqs = 0
        self.vram_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.nvme_fetch_s = 0.0
        self.ram_fetch_s = 0.0
        self.windowed_calls = 0
        self.layers: dict[int, MFlashKVLayerCache] = {}

        logger.info(
            "MFlashKV FP8 MoE attached: gpu=%d ep=%d/%d qid=%d dev=%s base_lba=%d "
            "layers=%d experts=%d blob=%.3f MiB (%d blks) vram_slots=%d "
            "ram_cache=%d MiB (%d experts) spot_check=OK",
            self.gpu,
            self.ep_rank,
            self.ep_size,
            self.qid,
            self.device_path,
            self.base_lba,
            self.num_layers,
            self.num_experts,
            self.layout.blob_bytes / (1024 * 1024),
            self.layout.blocks_per_expert,
            self.vram_slots_per_layer,
            self.ram_pool.ram_mib,
            self.ram_pool.num_slots,
        )

    @classmethod
    def get_or_create(
        cls,
        device: torch.device,
        ep_rank: int,
        ep_size: int,
    ) -> "MFlashKVFp8MoEStore":
        gpu = int(device.index if device.index is not None else torch.cuda.current_device())
        existing = cls._INSTANCES.get(gpu)
        if existing is not None:
            return existing
        base_qid = int(os.environ.get("VLLM_MOE_MFLASHKV_BASE_QID", str(DEFAULT_BASE_QID)))
        qid = int(os.environ.get("VLLM_MOE_MFLASHKV_QID", str(base_qid + gpu)))
        store = cls(
            device=device,
            ep_rank=ep_rank,
            ep_size=ep_size,
            device_path=os.environ.get("VLLM_MOE_MFLASHKV_DEVICE", DEFAULT_DEVICE),
            base_lba=int(os.environ.get("VLLM_MOE_MFLASHKV_BASE_LBA", str(DEFAULT_BASE_LBA))),
            qid=qid,
            chunk_blocks=int(
                os.environ.get("VLLM_MOE_MFLASHKV_CHUNK_BLOCKS", str(DEFAULT_CHUNK_BLOCKS))
            ),
            vram_slots_per_layer=int(
                os.environ.get("VLLM_MOE_MFLASHKV_VRAM_SLOTS", str(DEFAULT_VRAM_SLOTS))
            ),
            ram_mib=int(os.environ.get("VLLM_MOE_MFLASHKV_RAM_MIB", str(DEFAULT_RAM_MIB))),
            stage_slots=int(
                os.environ.get("VLLM_MOE_MFLASHKV_STAGE_SLOTS", str(DEFAULT_STAGE_SLOTS))
            ),
            writeback_to_ram=os.environ.get("VLLM_MOE_MFLASHKV_RAM_WRITEBACK", "1") == "1",
            log_interval=int(os.environ.get("VLLM_MOE_MFLASHKV_LOG_INTERVAL", "2000")),
        )
        cls._INSTANCES[gpu] = store
        return store

    def close(self) -> None:
        if getattr(self, "_handle", None):
            try:
                self._lib.mflashkv_bridge_close(self._handle)
            except Exception:
                pass
            self._handle = None

    def _verify_spot_checks(self) -> None:
        checks = self.manifest.get("spot_checks", [])
        buf = np.empty(BLOCK_BYTES, dtype=np.uint8)
        for item in checks:
            lba = int(item["lba"])
            expected = str(item["sha256_16"])
            rc = self._lib.mflashkv_bridge_read_host(self._handle, lba, 1, buf.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"MFlashKV MoE spot-check read failed at LBA {lba}: rc={rc}")
            actual = hashlib.sha256(buf.tobytes()).hexdigest()[:16]
            if actual != expected:
                raise RuntimeError(
                    f"MFlashKV MoE spot-check mismatch at LBA {lba}: "
                    f"expected={expected}, actual={actual}. Repack Partition B."
                )

    def _ensure_stage_slots(self, count: int) -> None:
        if count <= self._stage_cap:
            return
        new_cap = max(count, self._stage_cap * 2 if self._stage_cap else count)
        backing, view = alloc_aligned_cuda_buffer(
            new_cap * self.layout.blob_bytes, self.device, BLOCK_BYTES
        )
        self._stage_backing = backing
        self._stage_view = view.view(new_cap, self.layout.blob_bytes)
        self._stage_cap = new_cap

    def _ensure_req_arrays(self, count: int) -> None:
        if count <= self._req_cap:
            return
        new_cap = max(count, 64)
        self._c_first_blocks = (ctypes.c_uint64 * new_cap)()
        self._c_block_counts = (ctypes.c_uint32 * new_cap)()
        self._c_gpu_ptrs = (ctypes.c_uint64 * new_cap)()
        self._req_cap = new_cap

    def expert_lba(self, layer_idx: int, global_expert_id: int) -> int:
        return (
            self.data_base_lba
            + (layer_idx * self.num_experts + global_expert_id) * self.layout.blocks_per_expert
        )

    def read_experts_to_stage(
        self, layer_idx: int, global_expert_ids: list[int], stream_ptr: int
    ) -> torch.Tensor:
        """Read `len(global_expert_ids)` experts from raw NVMe into 4 KiB-aligned GPU stage."""
        n = len(global_expert_ids)
        self._ensure_stage_slots(n)
        self._ensure_req_arrays(n)
        assert self._stage_view is not None
        base_ptr = self._stage_view.data_ptr()
        stride = self.layout.blob_bytes
        bpe = self.layout.blocks_per_expert
        for i, eid in enumerate(global_expert_ids):
            self._c_first_blocks[i] = self.expert_lba(layer_idx, eid)
            self._c_block_counts[i] = bpe
            self._c_gpu_ptrs[i] = base_ptr + i * stride

        rc = self._lib.mflashkv_bridge_read_slabs_gpu(
            self._handle,
            self._c_first_blocks,
            self._c_block_counts,
            self._c_gpu_ptrs,
            n,
            ctypes.c_void_p(stream_ptr),
            1,  # sync=1 ensures DMA completion and NVMe status check before scatter
        )
        if rc != 0:
            raise RuntimeError(
                f"MFlashKV MoE read_slabs_gpu failed: rc={rc} "
                f"(layer={layer_idx}, count={n}, first_eid={global_expert_ids[0]})"
            )
        return self._stage_view

    def register_layer(
        self,
        layer_idx: int,
        layer: Any,
        owned_experts: list[int],
        vram_slots: int,
    ) -> "MFlashKVLayerCache":
        cache = MFlashKVLayerCache(
            store=self,
            layer_idx=layer_idx,
            layer=layer,
            owned_experts=owned_experts,
            vram_slots=vram_slots,
        )
        self.layers[layer_idx] = cache
        return cache

    def maybe_log_stats(self) -> None:
        if self.log_interval <= 0 or (self.calls % self.log_interval) != 0:
            return
        total = max(1, self.total_expert_reqs)
        vram_pct = 100.0 * self.vram_hits / total
        ram_pct = 100.0 * self.ram_hits / total
        nvme_pct = 100.0 * self.nvme_misses / total
        nvme_gib = (self.nvme_misses * self.layout.blob_bytes) / (1024**3)
        nvme_gbps = (
            (self.nvme_misses * self.layout.blob_bytes) / (self.nvme_fetch_s * 1e9)
            if self.nvme_fetch_s > 0
            else 0.0
        )
        logger.info(
            "MFlashKV FP8 MoE stats [gpu=%d]: calls=%d reqs=%d "
            "vram_hit=%.1f%% ram_hit=%.1f%% nvme_miss=%.1f%% "
            "nvme_read=%.2f GiB (%.2f GB/s) ram_used=%d/%d windowed=%d",
            self.gpu,
            self.calls,
            self.total_expert_reqs,
            vram_pct,
            ram_pct,
            nvme_pct,
            nvme_gib,
            nvme_gbps,
            len(self.ram_pool._entries),
            self.ram_pool.num_slots,
            self.windowed_calls,
        )


class MFlashKVLayerCache:
    """Per-layer Tier-0 VRAM LRU cache + windowed execution adapter for Fp8SM70MoEMethod."""

    def __init__(
        self,
        *,
        store: MFlashKVFp8MoEStore,
        layer_idx: int,
        layer: Any,
        owned_experts: list[int],
        vram_slots: int,
    ) -> None:
        self.store = store
        self.layer_idx = layer_idx
        self.layer = layer
        self.owned_experts = sorted(owned_experts)
        self.owned_set = frozenset(self.owned_experts)
        self.vram_slots = vram_slots
        self.global_num_experts = int(layer.global_num_experts)

        self.slot_to_expert: list[int] = [-1] * vram_slots
        self.expert_to_slot: dict[int, int] = {}
        self.slot_last_used: list[int] = [0] * vram_slots
        self._clock = 0

        # Pageable CPU shadows of expert_map (2 KiB): CUDA driver stages <=64 KiB
        # pageable H2D copies before returning, so immediate host mutation is race-free.
        self._active_map_cpu = torch.full(
            (self.global_num_experts,), -1, dtype=torch.int32
        )
        self._window_map_cpu = torch.full(
            (self.global_num_experts,), -1, dtype=torch.int32
        )
        self._active_map_dirty = True

    def prewarm(self) -> None:
        """Populate initial VRAM slots 0..V-1 sequentially from raw NVMe at startup."""
        init_eids = self.owned_experts[: self.vram_slots]
        if not init_eids:
            return
        stream_ptr = torch.cuda.current_stream(self.store.device).cuda_stream
        batch_sz = max(1, min(32, self.store._stage_cap))
        layout = self.store.layout
        layer = self.layer

        for start in range(0, len(init_eids), batch_sz):
            chunk = init_eids[start : start + batch_sz]
            stage = self.store.read_experts_to_stage(self.layer_idx, chunk, stream_ptr)
            for i, eid in enumerate(chunk):
                slot = start + i
                layout.unpack_from_blob(
                    stage[i],
                    layer.w13_tm_weight[slot],
                    layer.w13_tm_scales[slot],
                    layer.w2_tm_weight[slot],
                    layer.w2_tm_scales[slot],
                    non_blocking=False,
                )
                self.slot_to_expert[slot] = eid
                self.expert_to_slot[eid] = slot
                self._clock += 1
                self.slot_last_used[slot] = self._clock
                self._active_map_cpu[eid] = slot

        self._sync_active_expert_map()

    def _sync_active_expert_map(self) -> None:
        self.layer._expert_map.copy_(self._active_map_cpu)
        self._active_map_dirty = False

    def _evict_slot_to_ram_if_needed(
        self, slot: int, victim_eid: int, protected_ram_slots: set[int]
    ) -> None:
        if victim_eid < 0 or not self.store.writeback_to_ram or not self.store.ram_pool.enabled:
            return
        key = (self.layer_idx, victim_eid)
        if self.store.ram_pool.contains(key):
            # Weights are immutable; just bump LRU in RAM pool without D2H copy.
            self.store.ram_pool.get_slot(key)
            return
        ram_slot = self.store.ram_pool.allocate_slot(key, protected_ram_slots)
        if ram_slot is None:
            return
        self.store.layout.pack_from_layer_slot(
            self.store.ram_pool.blob_view(ram_slot),
            self.layer.w13_tm_weight[slot],
            self.layer.w13_tm_scales[slot],
            self.layer.w2_tm_weight[slot],
            self.layer.w2_tm_scales[slot],
            non_blocking=True,
        )

    def _pick_victim_slot(self, pinned_slots: set[int]) -> int:
        best_slot = -1
        best_ts = 1 << 62
        for s in range(self.vram_slots):
            if s in pinned_slots:
                continue
            if self.slot_to_expert[s] < 0:
                return s
            ts = self.slot_last_used[s]
            if ts < best_ts:
                best_ts = ts
                best_slot = s
        if best_slot < 0:
            raise RuntimeError(
                f"MFlashKV MoE layer {self.layer_idx}: no unpinned VRAM slot available "
                f"(vram_slots={self.vram_slots}, pinned={len(pinned_slots)})"
            )
        return best_slot

    def ensure_resident(self, needed_eids: list[int]) -> None:
        """Ensure every global expert in `needed_eids` (len <= vram_slots) is in Tier-0 VRAM."""
        assert len(needed_eids) <= self.vram_slots
        self._clock += 1
        now = self._clock
        pinned_slots: set[int] = set()
        ram_hits: list[tuple[int, int]] = []  # (eid, ram_slot)
        nvme_misses: list[int] = []

        for eid in needed_eids:
            slot = self.expert_to_slot.get(eid)
            if slot is not None:
                self.slot_last_used[slot] = now
                pinned_slots.add(slot)
                self.store.vram_hits += 1
            else:
                ram_slot = (
                    self.store.ram_pool.get_slot((self.layer_idx, eid))
                    if self.store.ram_pool.enabled
                    else None
                )
                if ram_slot is not None:
                    ram_hits.append((eid, ram_slot))
                    self.store.ram_hits += 1
                else:
                    nvme_misses.append(eid)
                    self.store.nvme_misses += 1

        if not ram_hits and not nvme_misses:
            if self._active_map_dirty:
                self._sync_active_expert_map()
            return

        layout = self.store.layout
        layer = self.layer

        # 1. Assign victim slots for all incoming experts (both RAM hits and NVMe misses)
        protected_ram_slots = {ram_slot for _, ram_slot in ram_hits}
        ram_targets: list[tuple[int, int, int]] = []  # (eid, ram_slot, dst_vram_slot)
        nvme_targets: list[tuple[int, int]] = []  # (eid, dst_vram_slot)

        for eid, ram_slot in ram_hits:
            dst_slot = self._pick_victim_slot(pinned_slots)
            pinned_slots.add(dst_slot)
            victim_eid = self.slot_to_expert[dst_slot]
            if victim_eid >= 0:
                self._evict_slot_to_ram_if_needed(dst_slot, victim_eid, protected_ram_slots)
                del self.expert_to_slot[victim_eid]
                self._active_map_cpu[victim_eid] = -1
            self.slot_to_expert[dst_slot] = eid
            self.expert_to_slot[eid] = dst_slot
            self.slot_last_used[dst_slot] = now
            self._active_map_cpu[eid] = dst_slot
            ram_targets.append((eid, ram_slot, dst_slot))

        for eid in nvme_misses:
            dst_slot = self._pick_victim_slot(pinned_slots)
            pinned_slots.add(dst_slot)
            victim_eid = self.slot_to_expert[dst_slot]
            if victim_eid >= 0:
                self._evict_slot_to_ram_if_needed(dst_slot, victim_eid, protected_ram_slots)
                del self.expert_to_slot[victim_eid]
                self._active_map_cpu[victim_eid] = -1
            self.slot_to_expert[dst_slot] = eid
            self.expert_to_slot[eid] = dst_slot
            self.slot_last_used[dst_slot] = now
            self._active_map_cpu[eid] = dst_slot
            nvme_targets.append((eid, dst_slot))

        # 2. Fetch Tier-1 RAM hits via async H2D directly into destination VRAM slots
        if ram_targets:
            t0 = time.perf_counter()
            for _, ram_slot, dst_slot in ram_targets:
                layout.unpack_from_blob(
                    self.store.ram_pool.blob_view(ram_slot),
                    layer.w13_tm_weight[dst_slot],
                    layer.w13_tm_scales[dst_slot],
                    layer.w2_tm_weight[dst_slot],
                    layer.w2_tm_scales[dst_slot],
                    non_blocking=True,
                )
            self.store.ram_fetch_s += time.perf_counter() - t0

        # 3. Fetch Tier-2 NVMe misses in ONE batched GPU-driven DMA call, then HBM2 scatter
        if nvme_targets:
            t0 = time.perf_counter()
            stream_ptr = torch.cuda.current_stream(self.store.device).cuda_stream
            miss_eids = [eid for eid, _ in nvme_targets]
            stage = self.store.read_experts_to_stage(self.layer_idx, miss_eids, stream_ptr)
            for i, (_, dst_slot) in enumerate(nvme_targets):
                layout.unpack_from_blob(
                    stage[i],
                    layer.w13_tm_weight[dst_slot],
                    layer.w13_tm_scales[dst_slot],
                    layer.w2_tm_weight[dst_slot],
                    layer.w2_tm_scales[dst_slot],
                    non_blocking=True,
                )
            self.store.nvme_fetch_s += time.perf_counter() - t0

        self._sync_active_expert_map()

    def apply(
        self,
        method: Any,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MFlashKV FP8 MoE cannot run inside a FULL CUDA graph capture. "
                "Use cudagraph_mode='PIECEWISE' (with vllm::moe_forward / "
                "vllm::moe_forward_shared in splitting_ops) or cudagraph_mode='NONE'."
            )

        self.store.calls += 1
        num_tokens = x.shape[0]
        if num_tokens == 0 or topk_ids.numel() == 0:
            return torch.zeros_like(x)

        # Extract unique global expert IDs needed on this EP rank.
        # For decode (1..16 tokens x 10 topk), topk_ids is 40..640 bytes.
        unique_eids = torch.unique(topk_ids).cpu().tolist()
        local_needed = [e for e in unique_eids if e in self.owned_set]
        if not local_needed:
            self.store.maybe_log_stats()
            return torch.zeros(
                (num_tokens, layer.sm70_hidden_logical_size),
                dtype=x.dtype,
                device=x.device,
            )

        self.store.total_expert_reqs += len(local_needed)

        # Single-pass fast path (always taken for decode & small/medium prefill)
        if len(local_needed) <= self.vram_slots:
            self.ensure_resident(local_needed)
            out = method._apply_native(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
            self.store.maybe_log_stats()
            return out

        # Windowed prefill path (> vram_slots local experts active in one chunk):
        # Partition into disjoint windows of size <= vram_slots, mask non-window
        # experts to -1 in expert_map, and sum outputs bit-exactly.
        self.store.windowed_calls += 1
        total_out = torch.zeros(
            (num_tokens, layer.sm70_hidden_logical_size),
            dtype=x.dtype,
            device=x.device,
        )
        for start in range(0, len(local_needed), self.vram_slots):
            window_eids = local_needed[start : start + self.vram_slots]
            self.ensure_resident(window_eids)
            self._window_map_cpu.fill_(-1)
            for eid in window_eids:
                self._window_map_cpu[eid] = self.expert_to_slot[eid]
            layer._expert_map.copy_(self._window_map_cpu)
            win_out = method._apply_native(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
            total_out.add_(win_out)

        # Restore steady-state map for subsequent single-pass calls
        self._sync_active_expert_map()
        self.store.maybe_log_stats()
        return total_out


def process_weights_mflash_fp8_moe(method: Any, layer: Any) -> None:
    """Attach a RoutedExperts layer to MFlashKVFp8MoEStore using only [V, ...] VRAM slots."""
    from torch.nn import Parameter

    from vllm import _sm70_ops as sm70_ops

    if layer.w13_weight.is_meta:
        # Dedicated PLE offload worker builds the model skeleton on meta device.
        return

    device = layer.w13_weight.device
    layer_idx = extract_moe_layer_idx(getattr(layer, "layer_name", ""))
    if layer_idx < 0:
        raise RuntimeError(
            f"MFlashKV FP8 MoE could not extract layer_idx from layer_name="
            f"{getattr(layer, 'layer_name', None)!r}"
        )

    ep_rank = int(getattr(layer, "ep_rank", 0))
    ep_size = int(getattr(layer, "ep_size", 1))
    store = MFlashKVFp8MoEStore.get_or_create(device=device, ep_rank=ep_rank, ep_size=ep_size)

    if layer_idx not in store.packed_layers:
        raise RuntimeError(
            f"Layer {layer_idx} is not present in MFlashKV Partition B manifest "
            f"(packed_layers={sorted(store.packed_layers)[:8]}...)"
        )

    hidden_size = int(getattr(layer, "_mflash_hidden_size", store.hidden_size))
    intermediate_size = int(getattr(layer, "_mflash_intermediate_size", store.intermediate_size))
    if hidden_size != store.hidden_size or intermediate_size != store.intermediate_size:
        raise RuntimeError(
            f"MFlashKV FP8 MoE shape mismatch on layer {layer_idx}: "
            f"layer=(H={hidden_size}, I={intermediate_size}) vs "
            f"NVMe=(H={store.hidden_size}, I={store.intermediate_size}). "
            "Ensure --enable-expert-parallel is enabled so each rank owns unsharded experts."
        )
    if int(layer.global_num_experts) != store.num_experts:
        raise RuntimeError(
            f"MFlashKV FP8 MoE expert count mismatch: "
            f"layer={layer.global_num_experts} vs NVMe={store.num_experts}"
        )

    # Determine global experts owned by this rank BEFORE resizing local_num_experts to V
    if layer.expert_map is not None:
        emap_list = layer.expert_map.detach().cpu().tolist()
        owned_experts = [g for g, loc in enumerate(emap_list) if loc >= 0]
        if layer._expert_map.device != device:
            layer.register_buffer(
                "_expert_map",
                torch.full((layer.global_num_experts,), -1, dtype=torch.int32, device=device),
            )
    else:
        owned_experts = list(range(int(layer.global_num_experts)))
        layer.register_buffer(
            "_expert_map",
            torch.full((layer.global_num_experts,), -1, dtype=torch.int32, device=device),
        )

    if not owned_experts:
        raise RuntimeError(f"MFlashKV FP8 MoE layer {layer_idx} owns 0 experts on rank {ep_rank}")

    vram_slots = min(store.vram_slots_per_layer, len(owned_experts))
    layout = store.layout

    layer.w13_tm_weight = Parameter(
        torch.empty((vram_slots, *layout.w13_w_shape), dtype=torch.uint8, device=device),
        requires_grad=False,
    )
    layer.w13_tm_scales = Parameter(
        torch.empty((vram_slots, *layout.w13_s_shape), dtype=torch.float16, device=device),
        requires_grad=False,
    )
    w13_meta_1 = torch.tensor(layout.w13_meta, dtype=torch.int64, device=device)
    layer.w13_tm_meta = Parameter(
        w13_meta_1.unsqueeze(0).expand(vram_slots, 2).contiguous(),
        requires_grad=False,
    )
    layer.w2_tm_weight = Parameter(
        torch.empty((vram_slots, *layout.w2_w_shape), dtype=torch.uint8, device=device),
        requires_grad=False,
    )
    layer.w2_tm_scales = Parameter(
        torch.empty((vram_slots, *layout.w2_s_shape), dtype=torch.float16, device=device),
        requires_grad=False,
    )
    w2_meta_1 = torch.tensor(layout.w2_meta, dtype=torch.int64, device=device)
    layer.w2_tm_meta = Parameter(
        w2_meta_1.unsqueeze(0).expand(vram_slots, 2).contiguous(),
        requires_grad=False,
    )

    w13_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
        layer.w13_tm_weight,
        layer.w13_tm_scales,
        layout.w13_meta[0],
        layout.w13_meta[1],
        vram_slots,
    )
    w2_ptrs = sm70_ops.awq_moe_build_strided_ptrs(
        layer.w2_tm_weight,
        layer.w2_tm_scales,
        layout.w2_meta[0],
        layout.w2_meta[1],
        vram_slots,
    )
    layer.w13_strided_ptrs_w = Parameter(w13_ptrs[0], requires_grad=False)
    layer.w13_strided_ptrs_s = Parameter(w13_ptrs[1], requires_grad=False)
    layer.w2_strided_ptrs_w = Parameter(w2_ptrs[0], requires_grad=False)
    layer.w2_strided_ptrs_s = Parameter(w2_ptrs[1], requires_grad=False)
    ptr_row_bytes = int(layer.w13_strided_ptrs_w.numel() // vram_slots)
    layer.sm70_ptr_row_bytes = ptr_row_bytes
    layer.w13_strided_ptrs_w_rows = layer.w13_strided_ptrs_w.view(vram_slots, ptr_row_bytes)
    layer.w13_strided_ptrs_s_rows = layer.w13_strided_ptrs_s.view(vram_slots, ptr_row_bytes)
    layer.w2_strided_ptrs_w_rows = layer.w2_strided_ptrs_w.view(vram_slots, ptr_row_bytes)
    layer.w2_strided_ptrs_s_rows = layer.w2_strided_ptrs_s.view(vram_slots, ptr_row_bytes)

    layer.local_num_experts = vram_slots
    layer.sm70_num_experts = vram_slots
    layer.sm70_hidden_logical_size = hidden_size
    layer.sm70_w13_k_dim = int(layer.w13_tm_weight.shape[1])
    layer.sm70_w13_n_dim = int(layer.w13_tm_weight.shape[2])
    layer.sm70_w2_k_dim = int(layer.w2_tm_weight.shape[1])
    layer.sm70_w2_n_dim = int(layer.w2_tm_weight.shape[2])
    layer.sm70_intermediate_size = layer.sm70_w2_k_dim
    layer.sm70_fp8_moe_batched_gemm = method.use_batched_gemm
    layer.sm70_fp8_moe_batched_w13_per_expert_dispatch = (
        method.use_batched_w13_per_expert_dispatch
    )
    layer.sm70_fp8_moe_batched_w2_per_expert_dispatch = (
        method.use_batched_w2_per_expert_dispatch
    )
    layer.sm70_fp8_moe_permute_with_scratch = method.use_permute_with_scratch

    method._allocate_buffers(layer)
    del layer.w13_weight, layer.w2_weight
    del layer.w13_weight_scale_inv, layer.w2_weight_scale_inv

    cache = store.register_layer(layer_idx, layer, owned_experts, vram_slots)
    cache.prewarm()
    layer._mflash_moe_cache = cache


# =============================================================================
# Offline Packer & Verifier CLI
# =============================================================================

_EXPERT_KEY_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def _discover_checkpoint_experts(
    model_dir: Path,
    layers_filter: set[int] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[int, dict[str, tuple[str, str]]]]]:
    """Inspect config.json + safetensors index (or direct shard headers) for FP8 MoE experts.

    Returns (text_cfg, expert_map) where:
      expert_map[layer_idx][expert_id][field_key] = (shard_filename, tensor_name)
    with field_key in {"gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"}.
    """
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text())
    text_cfg = cfg.get("text_config", cfg)

    index_path = model_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        # Fallback for partial/test directories without an index file: scan shard headers
        shard_files = sorted(model_dir.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        for sf in shard_files:
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            for k in hdr:
                if k != "__metadata__":
                    weight_map[k] = sf.name

    field_lookup = {
        ("gate_proj", "weight"): "gate_w",
        ("gate_proj", "weight_scale_inv"): "gate_s",
        ("up_proj", "weight"): "up_w",
        ("up_proj", "weight_scale_inv"): "up_s",
        ("down_proj", "weight"): "down_w",
        ("down_proj", "weight_scale_inv"): "down_s",
    }

    experts: dict[int, dict[int, dict[str, tuple[str, str]]]] = {}
    for tname, fname in weight_map.items():
        if tname.startswith("mtp."):
            continue
        m = _EXPERT_KEY_RE.match(tname)
        if not m:
            continue
        layer_idx = int(m.group(1))
        if layers_filter is not None and layer_idx not in layers_filter:
            continue
        expert_id = int(m.group(2))
        fkey = field_lookup[(m.group(3), m.group(4))]
        experts.setdefault(layer_idx, {}).setdefault(expert_id, {})[fkey] = (fname, tname)

    return text_cfg, experts


def pack_fp8_moe_to_nvme(
    model_dir: str | Path,
    *,
    device_path: str = DEFAULT_DEVICE,
    base_lba: int = DEFAULT_BASE_LBA,
    gpu: int = 0,
    qid: int = DEFAULT_PACK_QID,
    chunk_blocks: int = DEFAULT_CHUNK_BLOCKS,
    batch_experts: int = 16,
    layers_filter: set[int] | None = None,
    bridge_lib: str | None = None,
) -> dict[str, Any]:
    """Stream FP8 MoE experts from safetensors, run fp8_sm70_prepare, write to raw NVMe."""
    from safetensors import safe_open

    from vllm import _sm70_ops as sm70_ops

    model_path = Path(model_dir)
    text_cfg, expert_index = _discover_checkpoint_experts(model_path, layers_filter)
    if not expert_index:
        raise RuntimeError(f"No FP8 MoE routed expert tensors found in {model_path}")

    num_layers = int(text_cfg["num_hidden_layers"])
    num_experts = int(text_cfg["num_experts"])
    hidden_size = int(text_cfg["hidden_size"])
    intermediate_size = int(text_cfg["moe_intermediate_size"])
    group_size = 128

    target_layers = sorted(expert_index.keys())
    required_fields = {"gate_w", "gate_s", "up_w", "up_s", "down_w", "down_s"}

    # Validate completeness for every layer we are packing
    for li in target_layers:
        if len(expert_index[li]) != num_experts:
            raise RuntimeError(
                f"Layer {li} has {len(expert_index[li])}/{num_experts} experts in {model_path} "
                "(checkpoint download incomplete?)."
            )
        for ei in range(num_experts):
            fields = expert_index[li].get(ei, {})
            missing = required_fields - set(fields.keys())
            if missing:
                raise RuntimeError(f"Layer {li} expert {ei} missing tensors: {sorted(missing)}")

    torch.cuda.set_device(gpu)
    cuda_dev = torch.device(f"cuda:{gpu}")

    # Probe exact TurboMind layout on expert (target_layers[0], 0)
    def _load_one_prepared(
        handles: dict[str, Any], fields: dict[str, tuple[str, str]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        def _get(fk: str) -> torch.Tensor:
            fname, tname = fields[fk]
            if fname not in handles:
                handles[fname] = safe_open(str(model_path / fname), framework="pt", device="cpu")
            return handles[fname].get_tensor(tname)

        gate_w = _get("gate_w").to(cuda_dev, non_blocking=True)
        up_w = _get("up_w").to(cuda_dev, non_blocking=True)
        gate_s = _get("gate_s").to(cuda_dev, dtype=torch.float32, non_blocking=True)
        up_s = _get("up_s").to(cuda_dev, dtype=torch.float32, non_blocking=True)
        w13_w = torch.cat([gate_w, up_w], dim=0)
        w13_s = torch.cat([gate_s, up_s], dim=0)
        r13 = sm70_ops.fp8_sm70_prepare(w13_w, w13_s, group_size, interleave_gated_silu=False)

        down_w = _get("down_w").to(cuda_dev, non_blocking=True)
        down_s = _get("down_s").to(cuda_dev, dtype=torch.float32, non_blocking=True)
        r2 = sm70_ops.fp8_sm70_prepare(down_w, down_s, group_size)
        return r13[0], r13[1], r13[2], r2[0], r2[1], r2[2]

    probe_handles: dict[str, Any] = {}
    probe = _load_one_prepared(probe_handles, expert_index[target_layers[0]][0])
    layout = BlobLayout.from_sample_tensors(*probe)
    probe_handles.clear()

    data_base_lba = base_lba + 1
    total_blocks = num_layers * num_experts * layout.blocks_per_expert
    end_lba = data_base_lba + total_blocks

    lib = load_bridge_lib(bridge_lib)
    handle = lib.mflashkv_bridge_open(gpu, 0, qid, device_path.encode("utf-8"), chunk_blocks)
    if not handle:
        raise RuntimeError(
            f"Failed to open {device_path} (gpu={gpu}, qid={qid}, chunk_blocks={chunk_blocks})"
        )

    try:
        stats = _MFlashKVStats()
        rc = lib.mflashkv_bridge_get_stats(handle, ctypes.byref(stats))
        if rc != 0:
            raise RuntimeError(f"mflashkv_bridge_get_stats failed: rc={rc}")
        if end_lba > stats.block_count:
            raise RuntimeError(
                f"Partition B end LBA {end_lba} exceeds NVMe capacity {stats.block_count} blocks"
            )

        print(
            f"[pack] model={model_path} layers={len(target_layers)}/{num_layers} "
            f"experts={num_experts} blob={layout.blob_bytes / (1024*1024):.3f} MiB "
            f"({layout.blocks_per_expert} blks) base_lba={base_lba} "
            f"span={total_blocks * BLOCK_BYTES / (1024**3):.2f} GiB -> {device_path} (qid={qid})",
            flush=True,
        )

        # 4 KiB-aligned GPU staging buffer for batched writes
        stage_backing, stage_flat = alloc_aligned_cuda_buffer(
            batch_experts * layout.blob_bytes, cuda_dev, BLOCK_BYTES
        )
        stage = stage_flat.view(batch_experts, layout.blob_bytes)
        c_lbas = (ctypes.c_uint64 * batch_experts)()
        c_cnts = (ctypes.c_uint32 * batch_experts)()
        c_ptrs = (ctypes.c_uint64 * batch_experts)()
        stage_base_ptr = stage.data_ptr()

        t_start = time.perf_counter()
        packed_count = 0
        total_to_pack = len(target_layers) * num_experts
        spot_candidates: list[tuple[int, int]] = [
            (target_layers[0], 0),
            (target_layers[0], num_experts - 1),
            (target_layers[len(target_layers) // 2], num_experts // 2),
            (target_layers[-1], 0),
            (target_layers[-1], num_experts - 1),
        ]
        seen_spots: set[tuple[int, int]] = set()
        spot_checks: list[dict[str, Any]] = []

        for li in target_layers:
            handles: dict[str, Any] = {}
            stream_ptr = torch.cuda.current_stream(cuda_dev).cuda_stream
            for bstart in range(0, num_experts, batch_experts):
                bend = min(num_experts, bstart + batch_experts)
                bsz = bend - bstart
                for i, ei in enumerate(range(bstart, bend)):
                    w13_w, w13_s, w13_m, w2_w, w2_s, w2_m = _load_one_prepared(
                        handles, expert_index[li][ei]
                    )
                    if (int(w13_m[0].item()), int(w13_m[1].item())) != layout.w13_meta or (
                        int(w2_m[0].item()),
                        int(w2_m[1].item()),
                    ) != layout.w2_meta:
                        raise RuntimeError(
                            f"Inconsistent TurboMind meta at layer={li} expert={ei}"
                        )
                    layout.pack_into_blob(stage[i], w13_w, w13_s, w2_w, w2_s)
                    lba = data_base_lba + (li * num_experts + ei) * layout.blocks_per_expert
                    c_lbas[i] = lba
                    c_cnts[i] = layout.blocks_per_expert
                    c_ptrs[i] = stage_base_ptr + i * layout.blob_bytes

                    if (li, ei) in spot_candidates and (li, ei) not in seen_spots:
                        seen_spots.add((li, ei))
                        first_blk = stage[i, :BLOCK_BYTES].cpu().numpy().tobytes()
                        spot_checks.append(
                            {
                                "lba": lba,
                                "sha256_16": hashlib.sha256(first_blk).hexdigest()[:16],
                            }
                        )

                rc = lib.mflashkv_bridge_write_slabs_gpu(
                    handle,
                    c_lbas,
                    c_cnts,
                    c_ptrs,
                    bsz,
                    ctypes.c_void_p(stream_ptr),
                    0,  # fua=0 for bulk write speed
                    1,  # sync=1
                )
                if rc != 0:
                    raise RuntimeError(
                        f"write_slabs_gpu failed at layer={li} expert={bstart}: rc={rc}"
                    )
                packed_count += bsz

            # Close file handles after each layer to keep open FDs & mmap RSS tiny
            handles.clear()
            elapsed = time.perf_counter() - t_start
            gib = (packed_count * layout.blob_bytes) / (1024**3)
            gbps = (packed_count * layout.blob_bytes) / (elapsed * 1e9) if elapsed > 0 else 0.0
            print(
                f"[pack] layer {li:2d} done ({packed_count}/{total_to_pack} experts, "
                f"{gib:.2f} GiB, {gbps:.2f} GB/s, {elapsed:.1f}s)",
                flush=True,
            )

        # Build & commit atomic MFMOE001 manifest at base_lba (FUA=1)
        fp_hasher = hashlib.sha256()
        fp_hasher.update(
            f"{num_layers}:{num_experts}:{hidden_size}:{intermediate_size}:{layout.blob_bytes}".encode()
        )
        for sc in spot_checks:
            fp_hasher.update(f"{sc['lba']}:{sc['sha256_16']}".encode())

        manifest: dict[str, Any] = {
            "version": 1,
            "format": "sm70_fp8_tm_ep",
            "model_fingerprint": fp_hasher.hexdigest()[:24],
            "num_layers": num_layers,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "group_size": group_size,
            "w13_weight_shape": list(layout.w13_w_shape),
            "w13_scale_shape": list(layout.w13_s_shape),
            "w13_meta": list(layout.w13_meta),
            "w2_weight_shape": list(layout.w2_w_shape),
            "w2_scale_shape": list(layout.w2_s_shape),
            "w2_meta": list(layout.w2_meta),
            "w13_weight_bytes": layout.w13_w_bytes,
            "w2_weight_bytes": layout.w2_w_bytes,
            "w13_scale_bytes": layout.w13_s_bytes,
            "w2_scale_bytes": layout.w2_s_bytes,
            "blob_bytes": layout.blob_bytes,
            "blocks_per_expert": layout.blocks_per_expert,
            "base_lba": base_lba,
            "data_base_lba": data_base_lba,
            "total_blocks": total_blocks,
            "packed_layers": target_layers if len(target_layers) < num_layers else None,
            "spot_checks": spot_checks,
        }
        if manifest["packed_layers"] is None:
            del manifest["packed_layers"]

        hdr_bytes = encode_header_block(manifest)
        hdr_arr = np.frombuffer(hdr_bytes, dtype=np.uint8).copy()
        rc = lib.mflashkv_bridge_write_host(handle, base_lba, 1, hdr_arr.ctypes.data, 1)
        if rc != 0:
            raise RuntimeError(f"Failed to write MFMOE001 header at LBA {base_lba}: rc={rc}")

        # Read-back verification of header + spot-checks
        chk_buf = np.empty(BLOCK_BYTES, dtype=np.uint8)
        rc = lib.mflashkv_bridge_read_host(handle, base_lba, 1, chk_buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"Header read-back failed: rc={rc}")
        decoded = decode_header_block(chk_buf.tobytes(), base_lba)
        for sc in decoded["spot_checks"]:
            rc = lib.mflashkv_bridge_read_host(handle, int(sc["lba"]), 1, chk_buf.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"Spot-check read-back failed at LBA {sc['lba']}: rc={rc}")
            actual = hashlib.sha256(chk_buf.tobytes()).hexdigest()[:16]
            if actual != sc["sha256_16"]:
                raise RuntimeError(
                    f"Spot-check read-back mismatch at LBA {sc['lba']}: "
                    f"expected={sc['sha256_16']} actual={actual}"
                )

        del stage_backing
        elapsed = time.perf_counter() - t_start
        print(
            f"[pack] DONE in {elapsed:.1f}s. Manifest committed at LBA {base_lba} "
            f"(fingerprint={manifest['model_fingerprint']}, spot_checks={len(spot_checks)} OK).",
            flush=True,
        )
        return manifest
    finally:
        lib.mflashkv_bridge_close(handle)


def verify_nvme_moe(
    *,
    device_path: str = DEFAULT_DEVICE,
    base_lba: int = DEFAULT_BASE_LBA,
    gpu: int = 0,
    qid: int = DEFAULT_PACK_QID,
    bridge_lib: str | None = None,
) -> dict[str, Any]:
    lib = load_bridge_lib(bridge_lib)
    handle = lib.mflashkv_bridge_open(gpu, 0, qid, device_path.encode("utf-8"), 32)
    if not handle:
        raise RuntimeError(f"Failed to open {device_path} (gpu={gpu}, qid={qid})")
    try:
        buf = np.empty(BLOCK_BYTES, dtype=np.uint8)
        rc = lib.mflashkv_bridge_read_host(handle, base_lba, 1, buf.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"Failed to read LBA {base_lba}: rc={rc}")
        manifest = decode_header_block(buf.tobytes(), base_lba)
        for sc in manifest.get("spot_checks", []):
            lba = int(sc["lba"])
            rc = lib.mflashkv_bridge_read_host(handle, lba, 1, buf.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"Spot-check read failed at LBA {lba}: rc={rc}")
            actual = hashlib.sha256(buf.tobytes()).hexdigest()[:16]
            if actual != sc["sha256_16"]:
                raise RuntimeError(
                    f"Spot-check mismatch at LBA {lba}: expected={sc['sha256_16']} actual={actual}"
                )
        return manifest
    finally:
        lib.mflashkv_bridge_close(handle)


def _parse_layers_arg(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m vllm.model_executor.offloader.mflash_fp8_moe",
        description="Pack or verify SM70 FP8 MoE experts on raw NVMe Partition B.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pre-pack FP8 MoE experts into raw NVMe Partition B")
    p_pack.add_argument("model_dir", help="Path to FP8 checkpoint directory")
    p_pack.add_argument("--device", default=DEFAULT_DEVICE)
    p_pack.add_argument("--base-lba", type=int, default=DEFAULT_BASE_LBA)
    p_pack.add_argument("--gpu", type=int, default=0)
    p_pack.add_argument("--qid", type=int, default=DEFAULT_PACK_QID)
    p_pack.add_argument("--chunk-blocks", type=int, default=DEFAULT_CHUNK_BLOCKS)
    p_pack.add_argument("--batch-experts", type=int, default=16)
    p_pack.add_argument(
        "--layers",
        default=None,
        help="Optional subset of layer indices (e.g. '0' or '0-3') for partial test packs",
    )

    p_ver = sub.add_parser("verify", help="Verify MFMOE001 manifest and spot-checks on raw NVMe")
    p_ver.add_argument("--device", default=DEFAULT_DEVICE)
    p_ver.add_argument("--base-lba", type=int, default=DEFAULT_BASE_LBA)
    p_ver.add_argument("--gpu", type=int, default=0)
    p_ver.add_argument("--qid", type=int, default=DEFAULT_PACK_QID)

    args = parser.parse_args(argv)
    if args.cmd == "pack":
        manifest = pack_fp8_moe_to_nvme(
            args.model_dir,
            device_path=args.device,
            base_lba=args.base_lba,
            gpu=args.gpu,
            qid=args.qid,
            chunk_blocks=args.chunk_blocks,
            batch_experts=args.batch_experts,
            layers_filter=_parse_layers_arg(args.layers),
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.cmd == "verify":
        manifest = verify_nvme_moe(
            device_path=args.device,
            base_lba=args.base_lba,
            gpu=args.gpu,
            qid=args.qid,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
