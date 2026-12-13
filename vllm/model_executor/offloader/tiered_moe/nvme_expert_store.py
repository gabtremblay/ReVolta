"""4 KiB-aligned raw NVMe expert weight store backed by libmflash_moe_io.so."""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BLOCK_BYTES = 4096
HEADER_MAGIC = b"MFM1"
HEADER_BLOCKS = 4  # 16 KiB manifest header (blocks 0..3)

BACKEND_AUTO = 0
BACKEND_IO_URING_DIRECT = 1
BACKEND_POSIX = 2
BACKEND_MFLASHKV_LOCAL = 3


class _MFlashIoStats(ctypes.Structure):
    _fields_ = [
        ("blocks_read", ctypes.c_uint64),
        ("blocks_written", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
        ("sqes_submitted", ctypes.c_uint64),
        ("coalesced_runs", ctypes.c_uint64),
        ("total_read_ns", ctypes.c_uint64),
        ("total_write_ns", ctypes.c_uint64),
        ("active_backend", ctypes.c_uint32),
        ("direct_io", ctypes.c_uint32),
    ]


def _load_native_lib() -> ctypes.CDLL:
    env_override = os.environ.get("MFLASH_MOE_IO_LIB")
    if env_override:
        lib_path = Path(env_override)
    else:
        repo_root = Path(__file__).resolve().parents[4]
        lib_path = repo_root / "csrc" / "mflash_moe_io" / "libmflash_moe_io.so"
    if not lib_path.exists():
        raise RuntimeError(
            f"Native I/O library not found at {lib_path}. "
            "Run `make -C csrc/mflash_moe_io` first (or set MFLASH_MOE_IO_LIB)."
        )
    lib = ctypes.CDLL(str(lib_path))

    lib.mflash_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.mflash_open.restype = ctypes.c_void_p

    lib.mflash_close.argtypes = [ctypes.c_void_p]
    lib.mflash_close.restype = ctypes.c_int

    lib.mflash_backend_name.argtypes = [ctypes.c_void_p]
    lib.mflash_backend_name.restype = ctypes.c_char_p

    lib.mflash_is_direct.argtypes = [ctypes.c_void_p]
    lib.mflash_is_direct.restype = ctypes.c_int

    lib.mflash_total_blocks.argtypes = [ctypes.c_void_p]
    lib.mflash_total_blocks.restype = ctypes.c_uint64

    lib.mflash_alloc_aligned.argtypes = [ctypes.c_size_t]
    lib.mflash_alloc_aligned.restype = ctypes.c_void_p

    lib.mflash_free_aligned.argtypes = [ctypes.c_void_p]
    lib.mflash_free_aligned.restype = None

    lib.mflash_write_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.mflash_write_run.restype = ctypes.c_int

    lib.mflash_read_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.mflash_read_run.restype = ctypes.c_int

    lib.mflash_submit_read_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.mflash_submit_read_run.restype = ctypes.c_int

    lib.mflash_submit_read_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.mflash_submit_read_blocks.restype = ctypes.c_int

    lib.mflash_wait_tag.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.mflash_wait_tag.restype = ctypes.c_int

    lib.mflash_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MFlashIoStats)]
    lib.mflash_get_stats.restype = ctypes.c_int

    lib.mflash_reset_stats.argtypes = [ctypes.c_void_p]
    lib.mflash_reset_stats.restype = None

    return lib


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_native_lib()
    return _LIB


class AlignedBuffer:
    """4 KiB-aligned host buffer usable with O_DIRECT, io_uring, and NumPy zero-copy views."""

    def __init__(self, nbytes: int):
        lib = get_lib()
        self.requested_bytes = int(nbytes)
        self.aligned_bytes = max(
            BLOCK_BYTES, ((self.requested_bytes + BLOCK_BYTES - 1) // BLOCK_BYTES) * BLOCK_BYTES
        )
        ptr = lib.mflash_alloc_aligned(self.aligned_bytes)
        if not ptr:
            raise MemoryError(f"mflash_alloc_aligned({self.aligned_bytes}) failed")
        self._ptr = int(ptr)
        raw_arr = (ctypes.c_uint8 * self.aligned_bytes).from_address(self._ptr)
        self._np_full = np.frombuffer(raw_arr, dtype=np.uint8)

    @property
    def ptr(self) -> int:
        return self._ptr

    @property
    def bytes_view(self) -> np.ndarray:
        return self._np_full[: self.requested_bytes]

    @property
    def aligned_view(self) -> np.ndarray:
        return self._np_full

    def close(self) -> None:
        if self._ptr:
            ptr = self._ptr
            self._ptr = 0
            self._np_full = np.empty(0, dtype=np.uint8)
            get_lib().mflash_free_aligned(ctypes.c_void_p(ptr))

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class TensorSpec:
    """Describes one tensor slice inside a packed per-expert blob."""

    name: str
    shape: tuple[int, ...]
    dtype: str  # numpy dtype string, e.g. 'float16', 'float32', 'int32', 'uint8'
    offset: int
    nbytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "offset": self.offset,
            "nbytes": self.nbytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TensorSpec":
        return cls(
            name=str(data["name"]),
            shape=tuple(int(x) for x in data["shape"]),
            dtype=str(data["dtype"]),
            offset=int(data["offset"]),
            nbytes=int(data["nbytes"]),
        )


@dataclass(frozen=True)
class ExpertSchema:
    """Layout of a single MoE expert packed into 4 KiB-aligned NVMe blocks."""

    num_layers: int
    num_experts: int
    tensors: tuple[TensorSpec, ...]
    payload_bytes: int
    blocks_per_expert: int

    @property
    def aligned_expert_bytes(self) -> int:
        return self.blocks_per_expert * BLOCK_BYTES

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.num_experts

    @property
    def total_blocks(self) -> int:
        return HEADER_BLOCKS + self.total_experts * self.blocks_per_expert

    @property
    def total_bytes(self) -> int:
        return self.total_blocks * BLOCK_BYTES

    def expert_start_block(self, layer_id: int, expert_id: int) -> int:
        if not (0 <= layer_id < self.num_layers and 0 <= expert_id < self.num_experts):
            raise IndexError(f"Invalid (layer={layer_id}, expert={expert_id})")
        flat_idx = layer_id * self.num_experts + expert_id
        return HEADER_BLOCKS + flat_idx * self.blocks_per_expert

    @classmethod
    def from_tensor_shapes(
        cls,
        num_layers: int,
        num_experts: int,
        tensor_shapes: dict[str, tuple[tuple[int, ...], str]],
        align_bytes: int = 256,
    ) -> "ExpertSchema":
        specs: list[TensorSpec] = []
        offset = 0
        for name, (shape, dtype_str) in tensor_shapes.items():
            dt = np.dtype(dtype_str)
            numel = 1
            for dim in shape:
                numel *= int(dim)
            nbytes = numel * dt.itemsize
            offset = ((offset + align_bytes - 1) // align_bytes) * align_bytes
            specs.append(
                TensorSpec(
                    name=name,
                    shape=tuple(int(d) for d in shape),
                    dtype=dt.name,
                    offset=offset,
                    nbytes=nbytes,
                )
            )
            offset += nbytes
        payload_bytes = offset
        blocks_per_expert = max(1, math.ceil(payload_bytes / BLOCK_BYTES))
        return cls(
            num_layers=num_layers,
            num_experts=num_experts,
            tensors=tuple(specs),
            payload_bytes=payload_bytes,
            blocks_per_expert=blocks_per_expert,
        )

    def unpack_views(self, raw_u8: np.ndarray) -> dict[str, np.ndarray]:
        """Return zero-copy NumPy views for every tensor in a packed expert buffer."""
        views: dict[str, np.ndarray] = {}
        for spec in self.tensors:
            chunk = raw_u8[spec.offset : spec.offset + spec.nbytes]
            views[spec.name] = chunk.view(np.dtype(spec.dtype)).reshape(spec.shape)
        return views

    def pack_into(self, dst_u8: np.ndarray, tensors: dict[str, np.ndarray]) -> None:
        """Pack a dictionary of per-expert arrays into a 4 KiB-aligned byte buffer."""
        dst_u8[: self.aligned_expert_bytes] = 0
        for spec in self.tensors:
            arr = np.ascontiguousarray(tensors[spec.name], dtype=np.dtype(spec.dtype))
            if arr.shape != spec.shape:
                raise ValueError(
                    f"Tensor {spec.name} shape mismatch: expected {spec.shape}, got {arr.shape}"
                )
            dst_u8[spec.offset : spec.offset + spec.nbytes] = arr.view(np.uint8).ravel()

    def to_manifest_bytes(self) -> bytes:
        meta = {
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "payload_bytes": self.payload_bytes,
            "blocks_per_expert": self.blocks_per_expert,
            "tensors": [t.to_dict() for t in self.tensors],
        }
        payload = json.dumps(meta, sort_keys=True).encode("utf-8")
        max_len = HEADER_BLOCKS * BLOCK_BYTES - 8
        if len(payload) > max_len:
            raise ValueError(f"Manifest too large ({len(payload)} > {max_len} bytes)")
        return HEADER_MAGIC + struct.pack("<I", len(payload)) + payload

    @classmethod
    def from_manifest_bytes(cls, data: bytes) -> "ExpertSchema":
        if data[:4] != HEADER_MAGIC:
            raise ValueError(f"Invalid NVMe store magic: {data[:4]!r}")
        length = struct.unpack("<I", data[4:8])[0]
        meta = json.loads(data[8 : 8 + length].decode("utf-8"))
        return cls(
            num_layers=int(meta["num_layers"]),
            num_experts=int(meta["num_experts"]),
            tensors=tuple(TensorSpec.from_dict(t) for t in meta["tensors"]),
            payload_bytes=int(meta["payload_bytes"]),
            blocks_per_expert=int(meta["blocks_per_expert"]),
        )


class NvmeExpertStore:
    """Raw NVMe / O_DIRECT block store for 4 KiB-aligned MoE expert weights."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        schema: ExpertSchema | None = None,
        *,
        backend: int = BACKEND_AUTO,
        queue_depth: int = 256,
        create: bool = False,
    ):
        self.path = str(path)
        self._lib = get_lib()
        create_bytes = schema.total_bytes if (create and schema is not None) else 0
        handle = self._lib.mflash_open(
            self.path.encode("utf-8"),
            ctypes.c_uint32(backend),
            ctypes.c_uint32(queue_depth),
            ctypes.c_uint64(create_bytes),
        )
        if not handle:
            raise OSError(f"mflash_open({self.path!r}) failed")
        self._handle = handle
        self._io_scratch = AlignedBuffer(HEADER_BLOCKS * BLOCK_BYTES)

        if create:
            if schema is None:
                raise ValueError("schema is required when create=True")
            self.schema = schema
            self._write_manifest(schema)
        else:
            self.schema = self._read_manifest() if schema is None else schema

    def _write_manifest(self, schema: ExpertSchema) -> None:
        raw = schema.to_manifest_bytes()
        buf = self._io_scratch.aligned_view
        buf[:] = 0
        buf[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        rc = self._lib.mflash_write_run(
            self._handle,
            ctypes.c_uint64(0),
            ctypes.c_uint32(HEADER_BLOCKS),
            ctypes.c_void_p(self._io_scratch.ptr),
        )
        if rc != 0:
            raise OSError(f"Failed writing NVMe store manifest: rc={rc}")

    def _read_manifest(self) -> ExpertSchema:
        rc = self._lib.mflash_read_run(
            self._handle,
            ctypes.c_uint64(0),
            ctypes.c_uint32(HEADER_BLOCKS),
            ctypes.c_void_p(self._io_scratch.ptr),
        )
        if rc != 0:
            raise OSError(f"Failed reading NVMe store manifest: rc={rc}")
        return ExpertSchema.from_manifest_bytes(bytes(self._io_scratch.aligned_view))

    @property
    def backend_name(self) -> str:
        return self._lib.mflash_backend_name(self._handle).decode("utf-8")

    @property
    def is_direct(self) -> bool:
        return bool(self._lib.mflash_is_direct(self._handle))

    @property
    def total_blocks(self) -> int:
        return int(self._lib.mflash_total_blocks(self._handle))

    def write_expert_buffer(
        self, layer_id: int, expert_id: int, src_buf: AlignedBuffer
    ) -> None:
        start_blk = self.schema.expert_start_block(layer_id, expert_id)
        rc = self._lib.mflash_write_run(
            self._handle,
            ctypes.c_uint64(start_blk),
            ctypes.c_uint32(self.schema.blocks_per_expert),
            ctypes.c_void_p(src_buf.ptr),
        )
        if rc != 0:
            raise OSError(
                f"mflash_write_run(layer={layer_id}, expert={expert_id}) failed: rc={rc}"
            )

    def write_expert_tensors(
        self,
        layer_id: int,
        expert_id: int,
        tensors: dict[str, np.ndarray],
        staging: AlignedBuffer | None = None,
    ) -> None:
        buf = staging if staging is not None else AlignedBuffer(self.schema.aligned_expert_bytes)
        try:
            self.schema.pack_into(buf.aligned_view, tensors)
            self.write_expert_buffer(layer_id, expert_id, buf)
        finally:
            if staging is None:
                buf.close()

    def submit_read_expert(
        self,
        layer_id: int,
        expert_id: int,
        dst_ptr: int,
        tag: int,
        *,
        use_scattered_block_api: bool = False,
    ) -> None:
        start_blk = self.schema.expert_start_block(layer_id, expert_id)
        nblocks = self.schema.blocks_per_expert
        if use_scattered_block_api:
            # Exercises the exact MFlashKV 4 KiB IoRequest block list interface
            blk_arr = (ctypes.c_uint64 * nblocks)(*(start_blk + i for i in range(nblocks)))
            dst_arr = (ctypes.c_uint64 * nblocks)(
                *(dst_ptr + i * BLOCK_BYTES for i in range(nblocks))
            )
            rc = self._lib.mflash_submit_read_blocks(
                self._handle,
                blk_arr,
                dst_arr,
                ctypes.c_uint32(nblocks),
                ctypes.c_uint64(tag),
            )
        else:
            rc = self._lib.mflash_submit_read_run(
                self._handle,
                ctypes.c_uint64(start_blk),
                ctypes.c_uint32(nblocks),
                ctypes.c_void_p(dst_ptr),
                ctypes.c_uint64(tag),
            )
        if rc != 0:
            raise OSError(
                f"NVMe async submit failed (layer={layer_id}, expert={expert_id}): rc={rc}"
            )

    def wait_tag(self, tag: int) -> None:
        rc = self._lib.mflash_wait_tag(self._handle, ctypes.c_uint64(tag))
        if rc != 0:
            raise OSError(f"mflash_wait_tag({tag}) failed: rc={rc}")

    def read_expert_sync(self, layer_id: int, expert_id: int, dst_ptr: int) -> None:
        start_blk = self.schema.expert_start_block(layer_id, expert_id)
        rc = self._lib.mflash_read_run(
            self._handle,
            ctypes.c_uint64(start_blk),
            ctypes.c_uint32(self.schema.blocks_per_expert),
            ctypes.c_void_p(dst_ptr),
        )
        if rc != 0:
            raise OSError(
                f"mflash_read_run(layer={layer_id}, expert={expert_id}) failed: rc={rc}"
            )

    def get_stats(self) -> dict[str, Any]:
        st = _MFlashIoStats()
        self._lib.mflash_get_stats(self._handle, ctypes.byref(st))
        read_sec = st.total_read_ns / 1e9 if st.total_read_ns > 0 else 0.0
        read_gbps = (st.bytes_read / 1e9) / read_sec if read_sec > 0 else 0.0
        return {
            "backend": self.backend_name,
            "direct_io": bool(st.direct_io),
            "blocks_read": int(st.blocks_read),
            "blocks_written": int(st.blocks_written),
            "bytes_read": int(st.bytes_read),
            "bytes_written": int(st.bytes_written),
            "sqes_submitted": int(st.sqes_submitted),
            "coalesced_runs": int(st.coalesced_runs),
            "total_read_ms": st.total_read_ns / 1e6,
            "read_gbps": read_gbps,
        }

    def reset_stats(self) -> None:
        self._lib.mflash_reset_stats(self._handle)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            h = self._handle
            self._handle = None
            self._lib.mflash_close(h)
        if getattr(self, "_io_scratch", None) is not None:
            self._io_scratch.close()
            self._io_scratch = None

    def __enter__(self) -> "NvmeExpertStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
