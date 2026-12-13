"""Direct GPU-NVMe expert weight store backed by MFlashKV-sm70 (`libmflashkv_bridge.so`).

Streams 4 KiB-aligned MoE expert slabs straight from raw NVMe (`/dev/mflashkv_target`)
into GPU VRAM using sliding-window multi-page NVMe PRP-list commands (`run_slab_batches`).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .nvme_expert_store import BLOCK_BYTES, HEADER_BLOCKS, ExpertSchema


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


def _load_bridge_lib() -> ctypes.CDLL:
    env_override = os.environ.get("MFLASHKV_BRIDGE_LIB")
    if env_override:
        lib_path = Path(env_override)
    else:
        repo_root = Path(__file__).resolve().parents[4]
        lib_path = repo_root / "csrc" / "mflash_moe_io" / "libmflashkv_bridge.so"
    if not lib_path.exists():
        raise RuntimeError(
            f"MFlashKV bridge library not found at {lib_path}. "
            "Build it with `make -C csrc/mflash_moe_io mflashkv MFLASHKV_ROOT=/path/to/MFlashKV-sm70`."
        )
    lib = ctypes.CDLL(str(lib_path))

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

    lib.mflashkv_bridge_sync_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mflashkv_bridge_sync_stream.restype = ctypes.c_int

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

    lib.mflashkv_bridge_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflashkv_bridge_reset_stats.restype = None

    return lib


_BRIDGE_LIB: ctypes.CDLL | None = None


def get_bridge_lib() -> ctypes.CDLL:
    global _BRIDGE_LIB
    if _BRIDGE_LIB is None:
        _BRIDGE_LIB = _load_bridge_lib()
    return _BRIDGE_LIB


class MFlashKVExpertStore:
    """Raw NVMe expert store backed directly by MFlashKV-sm70 GPU-initiated slab I/O."""

    supports_direct_vram: bool = True

    def __init__(
        self,
        schema: ExpertSchema | None = None,
        *,
        gpu: int = 0,
        target_index: int = 0,
        qid: int = 1,
        device_path: str = "/dev/mflashkv_target",
        chunk_blocks: int = 32,
        create: bool = False,
    ):
        self.gpu = int(gpu)
        self.target_index = int(target_index)
        self.qid = int(qid)
        self.device_path = str(device_path)
        self.chunk_blocks = int(chunk_blocks)
        self._lib = get_bridge_lib()

        handle = self._lib.mflashkv_bridge_open(
            ctypes.c_int(self.gpu),
            ctypes.c_uint32(self.target_index),
            ctypes.c_uint32(self.qid),
            self.device_path.encode("utf-8"),
            ctypes.c_uint32(self.chunk_blocks),
        )
        if not handle:
            raise OSError(
                f"mflashkv_bridge_open(gpu={gpu}, index={target_index}, qid={qid}, "
                f"dev={device_path!r}) failed"
            )
        self._handle = handle
        self._closed = False

        if create:
            if schema is None:
                raise ValueError("schema is required when create=True")
            self.schema = schema
            self._write_manifest(schema)
        else:
            self.schema = self._read_manifest() if schema is None else schema

    @property
    def backend_name(self) -> str:
        return f"mflashkv_sm70_slab({self.chunk_blocks * 4}KiB)"

    @property
    def is_direct(self) -> bool:
        return True

    def _write_manifest(self, schema: ExpertSchema) -> None:
        raw = schema.to_manifest_bytes()
        buf = np.zeros(HEADER_BLOCKS * BLOCK_BYTES, dtype=np.uint8)
        buf[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        rc = self._lib.mflashkv_bridge_write_host(
            self._handle,
            ctypes.c_uint64(0),
            ctypes.c_uint32(HEADER_BLOCKS),
            ctypes.c_void_p(buf.ctypes.data),
            ctypes.c_int(0),
        )
        if rc != 0:
            raise OSError(f"mflashkv_bridge_write_host(manifest) failed: rc={rc}")

    def _read_manifest(self) -> ExpertSchema:
        buf = np.empty(HEADER_BLOCKS * BLOCK_BYTES, dtype=np.uint8)
        rc = self._lib.mflashkv_bridge_read_host(
            self._handle,
            ctypes.c_uint64(0),
            ctypes.c_uint32(HEADER_BLOCKS),
            ctypes.c_void_p(buf.ctypes.data),
        )
        if rc != 0:
            raise OSError(f"mflashkv_bridge_read_host(manifest) failed: rc={rc}")
        return ExpertSchema.from_manifest_bytes(buf.tobytes())

    def write_contiguous_experts_host(
        self, start_layer: int, start_expert: int, packed_host_u8: np.ndarray, *, fua: bool = False
    ) -> None:
        """Write one or more consecutive packed experts in a single high-throughput slab write."""
        arr = np.ascontiguousarray(packed_host_u8, dtype=np.uint8)
        if arr.nbytes % BLOCK_BYTES != 0:
            raise ValueError(f"packed_host_u8 size ({arr.nbytes}) must be a multiple of 4096 bytes")
        first_block = self.schema.expert_start_block(start_layer, start_expert)
        num_blocks = arr.nbytes // BLOCK_BYTES
        rc = self._lib.mflashkv_bridge_write_host(
            self._handle,
            ctypes.c_uint64(first_block),
            ctypes.c_uint32(num_blocks),
            ctypes.c_void_p(arr.ctypes.data),
            ctypes.c_int(1 if fua else 0),
        )
        if rc != 0:
            raise OSError(f"mflashkv_bridge_write_host failed: rc={rc}")

    def write_expert_tensors(
        self,
        layer_id: int,
        expert_id: int,
        tensors: dict[str, np.ndarray],
        staging: np.ndarray | None = None,
    ) -> None:
        buf = (
            staging
            if staging is not None
            else np.empty(self.schema.aligned_expert_bytes, dtype=np.uint8)
        )
        self.schema.pack_into(buf, tensors)
        self.write_contiguous_experts_host(layer_id, expert_id, buf)

    def read_experts_direct_vram(
        self,
        expert_keys: Sequence[tuple[int, int]],
        vram_ptrs: Sequence[int],
        *,
        cuda_stream: int = 0,
        sync: bool = True,
    ) -> None:
        """Stream multiple experts directly from raw NVMe into GPU VRAM slots in one launch."""
        n = len(expert_keys)
        if n == 0:
            return
        if len(vram_ptrs) != n:
            raise ValueError("expert_keys and vram_ptrs must have identical length")
        first_blocks = (ctypes.c_uint64 * n)(
            *(self.schema.expert_start_block(l, e) for l, e in expert_keys)
        )
        block_counts = (ctypes.c_uint32 * n)(*(self.schema.blocks_per_expert for _ in range(n)))
        gpu_ptrs = (ctypes.c_uint64 * n)(*(int(p) for p in vram_ptrs))
        rc = self._lib.mflashkv_bridge_read_slabs_gpu(
            self._handle,
            first_blocks,
            block_counts,
            gpu_ptrs,
            ctypes.c_uint32(n),
            ctypes.c_void_p(int(cuda_stream)),
            ctypes.c_int(1 if sync else 0),
        )
        if rc != 0:
            raise OSError(f"mflashkv_bridge_read_slabs_gpu failed: rc={rc}")

    def sync_direct_vram(self, *, cuda_stream: int = 0) -> None:
        """Synchronize the async direct-VRAM NVMe stream and verify IoStatus."""
        rc = self._lib.mflashkv_bridge_sync_stream(self._handle, ctypes.c_void_p(int(cuda_stream)))
        if rc != 0:
            raise OSError(f"mflashkv_bridge_sync_stream failed: rc={rc}")

    def read_expert_sync(self, layer_id: int, expert_id: int, dst_ptr: int) -> None:
        first_block = self.schema.expert_start_block(layer_id, expert_id)
        rc = self._lib.mflashkv_bridge_read_host(
            self._handle,
            ctypes.c_uint64(first_block),
            ctypes.c_uint32(self.schema.blocks_per_expert),
            ctypes.c_void_p(int(dst_ptr)),
        )
        if rc != 0:
            raise OSError(f"mflashkv_bridge_read_host({layer_id}, {expert_id}) failed: rc={rc}")

    def submit_read_expert(
        self,
        layer_id: int,
        expert_id: int,
        dst_ptr: int,
        tag: int,
        *,
        use_scattered_block_api: bool = False,
    ) -> None:
        del tag, use_scattered_block_api
        self.read_expert_sync(layer_id, expert_id, dst_ptr)

    def wait_tag(self, tag: int) -> None:
        del tag

    def get_stats(self) -> dict:
        st = _MFlashKVStats()
        rc = self._lib.mflashkv_bridge_get_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise OSError(f"mflashkv_bridge_get_stats failed: rc={rc}")
        read_s = st.total_read_ns / 1e9 if st.total_read_ns else 0.0
        write_s = st.total_write_ns / 1e9 if st.total_write_ns else 0.0
        return {
            "backend": self.backend_name,
            "direct_io": True,
            "blocks_read": int(st.blocks_read),
            "blocks_written": int(st.blocks_written),
            "bytes_read": int(st.bytes_read),
            "bytes_written": int(st.bytes_written),
            "sqes_submitted": int(st.batches_submitted),
            "coalesced_runs": int(st.batches_submitted),
            "read_gbps": (st.bytes_read / 1e9 / read_s) if read_s > 0 else 0.0,
            "write_gbps": (st.bytes_written / 1e9 / write_s) if write_s > 0 else 0.0,
            "nvme_depth": int(st.depth),
            "chunk_blocks": int(st.chunk_blocks),
        }

    def reset_stats(self) -> None:
        self._lib.mflashkv_bridge_reset_stats(self._handle)

    def close(self) -> None:
        if not self._closed and self._handle:
            self._lib.mflashkv_bridge_close(self._handle)
            self._handle = None
            self._closed = True

    def __enter__(self) -> "MFlashKVExpertStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
