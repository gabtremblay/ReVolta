"""3-tier frequency-aware MoE expert cache: VRAM (Hot) -> Pinned RAM (Warm) -> Raw NVMe (Cold)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .nvme_expert_store import AlignedBuffer, ExpertSchema, NvmeExpertStore

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

ExpertKey = tuple[int, int]  # (layer_id, expert_id)


@dataclass
class TierConfig:
    """Sizing and replacement policy for the 3-tier MoE expert hierarchy."""

    vram_slots: int
    ram_slots: int
    staging_slots: int = 32
    freq_decay: float = 0.92
    decay_interval_steps: int = 32
    # Scan-resistant admission: a cold NVMe expert must beat the coldest RAM
    # slot's frequency score (or have free RAM slots) before being admitted to RAM.
    scan_resistant_admission: bool = True
    use_cuda: bool = False
    use_scattered_block_api: bool = False


@dataclass
class TierStats:
    """Cumulative hit/miss and latency telemetry across all three tiers."""

    vram_hits: int = 0
    ram_hits: int = 0
    nvme_misses: int = 0
    vram_evictions: int = 0
    ram_evictions: int = 0
    ram_admissions_rejected: int = 0
    prefetch_hits: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    nvme_bytes: int = 0
    total_prepare_ns: int = 0
    steps: int = 0
    nvme_io: dict = field(default_factory=dict)

    @property
    def total_lookups(self) -> int:
        return self.vram_hits + self.ram_hits + self.nvme_misses

    @property
    def vram_hit_rate(self) -> float:
        return self.vram_hits / self.total_lookups if self.total_lookups else 0.0

    @property
    def ram_hit_rate(self) -> float:
        return self.ram_hits / self.total_lookups if self.total_lookups else 0.0

    @property
    def nvme_miss_rate(self) -> float:
        return self.nvme_misses / self.total_lookups if self.total_lookups else 0.0


class TieredExpertCache:
    """Frequency-aware 3-tier MoE weight cache (VRAM -> Pinned RAM -> Raw NVMe).

    Design tailored for ReVolta's FusedMoE / MoERunner:
    - Tier 0 (VRAM): compact `[vram_slots, aligned_expert_bytes]` pool. Every
      active expert for the current layer is pinned into a VRAM slot, and the
      layer's `topk_ids` are remapped from `logical_expert_id -> vram_slot_id`
      so existing SM70 MoE GEMM kernels execute directly on the VRAM slot pool.
    - Tier 1 (Pinned Host RAM): 4 KiB-aligned pinned host slab holding warm
      experts. Because MoE weights are read-only, VRAM eviction never copies
      back over PCIe (D2H = 0).
    - Tier 2 (Raw NVMe via MFlashKV-Local / io_uring O_DIRECT): cold experts
      streamed asynchronously in a single deep batch per layer, overlapped with
      Tier 1 -> Tier 0 H2D copies.
    """

    def __init__(self, store: NvmeExpertStore, config: TierConfig):
        self.store = store
        self.schema: ExpertSchema = store.schema
        self.config = config
        self.slot_bytes = self.schema.aligned_expert_bytes

        if config.vram_slots < 1:
            raise ValueError("vram_slots must be >= 1")
        if config.ram_slots < 0:
            raise ValueError("ram_slots must be >= 0")

        self._use_torch_cuda = bool(
            config.use_cuda and _HAS_TORCH and torch.cuda.is_available()
        )
        self._direct_vram = bool(
            self._use_torch_cuda and getattr(store, "supports_direct_vram", False)
        )

        # Tier 0: VRAM slot pool (GPU tensor when CUDA active, else dedicated aligned host buffer)
        if self._use_torch_cuda:
            self._vram_torch = torch.empty(
                (config.vram_slots, self.slot_bytes),
                dtype=torch.uint8,
                device="cuda",
            )
            self._copy_stream = torch.cuda.Stream()
            self._nvme_stream = torch.cuda.Stream() if self._direct_vram else None
            self._d2h_stream = torch.cuda.Stream() if self._direct_vram else None
            self._vram_buf = None
            self._vram_np = None
        else:
            self._vram_torch = None
            self._copy_stream = None
            self._nvme_stream = None
            self._d2h_stream = None
            self._vram_buf = AlignedBuffer(config.vram_slots * self.slot_bytes)
            self._vram_np = self._vram_buf.aligned_view.reshape(
                config.vram_slots, self.slot_bytes
            )

        # Tier 1: Pinned host RAM warm cache.
        # - Direct MFlashKV-VRAM path uses CUDA pinned memory (~11.5 GB/s PCIe H2D/D2H).
        # - io_uring O_DIRECT path uses 4 KiB-aligned DMA-capable AlignedBuffer.
        if self._direct_vram:
            self._ram_buf = None
            self._ram_torch = (
                torch.empty(
                    (config.ram_slots, self.slot_bytes),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                if config.ram_slots > 0
                else None
            )
            self._ram_np = self._ram_torch.numpy() if self._ram_torch is not None else None
            self._staging_slots = 0
            self._staging_buf = None
            self._staging_np = None
        else:
            self._ram_torch = None
            self._ram_buf = (
                AlignedBuffer(config.ram_slots * self.slot_bytes)
                if config.ram_slots > 0
                else None
            )
            self._ram_np = (
                self._ram_buf.aligned_view.reshape(config.ram_slots, self.slot_bytes)
                if self._ram_buf is not None
                else None
            )
            # Reusable 4 KiB-aligned staging ring for cold NVMe reads that bypass RAM admission
            self._staging_slots = max(1, config.staging_slots)
            self._staging_buf = AlignedBuffer(self._staging_slots * self.slot_bytes)
            self._staging_np = self._staging_buf.aligned_view.reshape(
                self._staging_slots, self.slot_bytes
            )

        self._pending_d2h_vram: set[int] = set()
        self._pending_d2h_ram: set[int] = set()

        # Cache directory tables
        self._vram_map: dict[ExpertKey, int] = {}
        self._vram_owner: list[ExpertKey | None] = [None] * config.vram_slots

        self._ram_map: dict[ExpertKey, int] = {}
        self._ram_owner: list[ExpertKey | None] = [None] * config.ram_slots

        # Frequency-aware replacement metadata (EMA-decayed LFU + LRU tiebreak)
        self._freq: dict[ExpertKey, float] = {}
        self._last_step: dict[ExpertKey, int] = {}
        self._step_counter: int = 0
        self._next_io_tag: int = 1

        # In-flight prefetches: key -> (tag, target_kind, slot_idx)
        # target_kind is 'ram' or 'staging'
        self._inflight_prefetches: dict[ExpertKey, tuple[int, str, int]] = {}
        self._pinned_staging: set[int] = set()
        self._pinned_prefetch_ram: set[int] = set()

        self.stats = TierStats()

    def _ram_slot_ptr(self, ram_slot: int) -> int:
        if self._ram_torch is not None:
            return int(self._ram_torch[ram_slot].data_ptr())
        assert self._ram_buf is not None
        return self._ram_buf.ptr + ram_slot * self.slot_bytes

    def _vram_slot_ptr(self, vram_slot: int) -> int:
        assert self._vram_torch is not None
        return int(self._vram_torch[vram_slot].data_ptr())

    def _staging_slot_ptr(self, stg_slot: int) -> int:
        assert self._staging_buf is not None
        return self._staging_buf.ptr + stg_slot * self.slot_bytes

    def _sync_pending_d2h(self) -> None:
        if self._d2h_stream is not None and (self._pending_d2h_vram or self._pending_d2h_ram):
            self._d2h_stream.synchronize()
            self._pending_d2h_vram.clear()
            self._pending_d2h_ram.clear()

    def _copy_host_to_vram(self, src_u8: np.ndarray, vram_slot: int, *, ram_slot: int | None = None) -> None:
        if self._use_torch_cuda:
            assert self._vram_torch is not None and self._copy_stream is not None
            host_t = (
                self._ram_torch[ram_slot]
                if (ram_slot is not None and self._ram_torch is not None)
                else torch.from_numpy(src_u8)
            )
            with torch.cuda.stream(self._copy_stream):
                self._vram_torch[vram_slot].copy_(host_t, non_blocking=True)
        else:
            assert self._vram_np is not None
            self._vram_np[vram_slot] = src_u8
        self.stats.h2d_bytes += self.slot_bytes

    def _sync_h2d(self) -> None:
        if self._use_torch_cuda and self._copy_stream is not None:
            torch.cuda.current_stream().wait_stream(self._copy_stream)

    def _maybe_decay_frequencies(self) -> None:
        if (
            self.config.decay_interval_steps > 0
            and self._step_counter > 0
            and self._step_counter % self.config.decay_interval_steps == 0
        ):
            decay = self.config.freq_decay
            for k in self._freq:
                self._freq[k] *= decay

    def _touch(self, key: ExpertKey) -> float:
        score = self._freq.get(key, 0.0) + 1.0
        self._freq[key] = score
        self._last_step[key] = self._step_counter
        return score

    def _pick_vram_victim(self, pinned_vram_slots: set[int]) -> int:
        # 1. Free slot first
        for idx, owner in enumerate(self._vram_owner):
            if owner is None and idx not in pinned_vram_slots:
                return idx

        # 2. Evict lowest (frequency_score, last_used_step) among unpinned slots
        best_slot = -1
        best_rank = (float("inf"), 1 << 62)
        for idx, owner in enumerate(self._vram_owner):
            if idx in pinned_vram_slots or owner is None:
                continue
            rank = (self._freq.get(owner, 0.0), self._last_step.get(owner, 0))
            if rank < best_rank:
                best_rank = rank
                best_slot = idx

        if best_slot < 0:
            raise RuntimeError(
                f"No unpinned VRAM slots available (vram_slots={self.config.vram_slots}, "
                f"pinned={len(pinned_vram_slots)}). Increase vram_slots >= active experts per layer."
            )

        evicted = self._vram_owner[best_slot]
        if evicted is not None:
            del self._vram_map[evicted]
            self._vram_owner[best_slot] = None
            self.stats.vram_evictions += 1
        return best_slot

    def _try_allocate_ram_slot(
        self, key: ExpertKey, pinned_ram_slots: set[int]
    ) -> int | None:
        if self.config.ram_slots == 0:
            return None
        if key in self._ram_map:
            return self._ram_map[key]

        # 1. Free slot
        for idx, owner in enumerate(self._ram_owner):
            if owner is None and idx not in pinned_ram_slots:
                return idx

        # 2. Find coldest unpinned RAM victim
        victim_slot = -1
        victim_rank = (float("inf"), 1 << 62)
        for idx, owner in enumerate(self._ram_owner):
            if idx in pinned_ram_slots or owner is None:
                continue
            rank = (self._freq.get(owner, 0.0), self._last_step.get(owner, 0))
            if rank < victim_rank:
                victim_rank = rank
                victim_slot = idx

        if victim_slot < 0:
            return None

        candidate_score = self._freq.get(key, 0.0)
        if self.config.scan_resistant_admission and candidate_score < victim_rank[0]:
            self.stats.ram_admissions_rejected += 1
            return None

        evicted = self._ram_owner[victim_slot]
        if evicted is not None:
            del self._ram_map[evicted]
            self._ram_owner[victim_slot] = None
            self.stats.ram_evictions += 1
        return victim_slot

    def warm_start_from_frequency_table(
        self, frequency_prior: dict[ExpertKey, float]
    ) -> None:
        """Pre-populate Tier 0 (VRAM) and Tier 1 (RAM) with the hottest experts."""
        ranked = sorted(frequency_prior.items(), key=lambda kv: kv[1], reverse=True)
        for key, score in ranked:
            self._freq[key] = float(score)

        # Load top `ram_slots` into RAM, and top `vram_slots` into VRAM (inclusive)
        top_ram = ranked[: self.config.ram_slots]
        top_vram = ranked[: self.config.vram_slots]

        if self._direct_vram:
            assert self._vram_torch is not None and self._nvme_stream is not None
            # Stream top_vram straight from raw NVMe into V100 VRAM in one slab batch (~3.5 GB/s)
            vram_keys = [k for k, _ in top_vram]
            vram_ptrs = [self._vram_slot_ptr(i) for i in range(len(vram_keys))]
            self.store.read_experts_direct_vram(
                vram_keys, vram_ptrs, cuda_stream=self._nvme_stream.cuda_stream, sync=True
            )
            for v_idx, key in enumerate(vram_keys):
                self._vram_map[key] = v_idx
                self._vram_owner[v_idx] = key

            # Populate Tier 1 Pinned RAM: copy overlapping VRAM entries via D2H (~11.5 GB/s),
            # and stream the remaining warm entries from NVMe via a small reusable VRAM staging chunk.
            if top_ram and self._ram_torch is not None:
                rem_ram: list[tuple[int, ExpertKey]] = []
                for r_idx, (key, _) in enumerate(top_ram):
                    if key in self._vram_map:
                        self._ram_torch[r_idx].copy_(self._vram_torch[self._vram_map[key]], non_blocking=False)
                        self._ram_map[key] = r_idx
                        self._ram_owner[r_idx] = key
                    else:
                        rem_ram.append((r_idx, key))
                if rem_ram:
                    batch_cap = min(64, len(rem_ram))
                    tmp_vram = torch.empty((batch_cap, self.slot_bytes), dtype=torch.uint8, device="cuda")
                    for start in range(0, len(rem_ram), batch_cap):
                        chunk = rem_ram[start : start + batch_cap]
                        c_keys = [k for _, k in chunk]
                        c_ptrs = [int(tmp_vram[j].data_ptr()) for j in range(len(chunk))]
                        self.store.read_experts_direct_vram(
                            c_keys, c_ptrs, cuda_stream=self._nvme_stream.cuda_stream, sync=True
                        )
                        for j, (r_idx, key) in enumerate(chunk):
                            self._ram_torch[r_idx].copy_(tmp_vram[j], non_blocking=False)
                            self._ram_map[key] = r_idx
                            self._ram_owner[r_idx] = key
                    del tmp_vram
            torch.cuda.synchronize()
            self.store.reset_stats()
            self.stats = TierStats()
            return

        tag = self._next_io_tag
        self._next_io_tag += 1
        pending: list[tuple[ExpertKey, int]] = []
        for idx, (key, _) in enumerate(top_ram):
            layer_id, expert_id = key
            self.store.submit_read_expert(
                layer_id,
                expert_id,
                self._ram_slot_ptr(idx),
                tag,
                use_scattered_block_api=self.config.use_scattered_block_api,
            )
            pending.append((key, idx))
        if pending:
            self.store.wait_tag(tag)
            for key, idx in pending:
                self._ram_map[key] = idx
                self._ram_owner[idx] = key

        # Populate VRAM from RAM (or directly from NVMe if vram_slots > ram_slots)
        for v_idx, (key, _) in enumerate(top_vram):
            if key in self._ram_map and self._ram_np is not None:
                self._copy_host_to_vram(self._ram_np[self._ram_map[key]], v_idx)
            else:
                stg = 0
                self.store.read_expert_sync(key[0], key[1], self._staging_slot_ptr(stg))
                self._copy_host_to_vram(self._staging_np[stg], v_idx)
            self._vram_map[key] = v_idx
            self._vram_owner[v_idx] = key
        self._sync_h2d()
        self.store.reset_stats()
        self.stats = TierStats()

    def prefetch_experts(
        self, layer_id: int, predicted_expert_ids: Iterable[int]
    ) -> int:
        """Asynchronously prefetch predicted cold experts from raw NVMe into RAM/staging.

        Intended to run overlapped with the previous transformer layer's attention
        or shared-expert compute (or driven by ReVolta's MTP / DFlash2 draft lookahead).
        """
        submitted = 0
        pinned_ram = set(self._pinned_prefetch_ram)
        tag = self._next_io_tag
        self._next_io_tag += 1

        for eid in predicted_expert_ids:
            key = (layer_id, int(eid))
            if (
                key in self._vram_map
                or key in self._ram_map
                or key in self._inflight_prefetches
            ):
                continue

            ram_slot = self._try_allocate_ram_slot(key, pinned_ram)
            if ram_slot is not None:
                pinned_ram.add(ram_slot)
                self._pinned_prefetch_ram.add(ram_slot)
                self.store.submit_read_expert(
                    layer_id,
                    int(eid),
                    self._ram_slot_ptr(ram_slot),
                    tag,
                    use_scattered_block_api=self.config.use_scattered_block_api,
                )
                self._inflight_prefetches[key] = (tag, "ram", ram_slot)
                submitted += 1
            else:
                # Find free staging slot
                stg_slot = next(
                    (i for i in range(self._staging_slots) if i not in self._pinned_staging),
                    None,
                )
                if stg_slot is None:
                    break
                self._pinned_staging.add(stg_slot)
                self.store.submit_read_expert(
                    layer_id,
                    int(eid),
                    self._staging_slot_ptr(stg_slot),
                    tag,
                    use_scattered_block_api=self.config.use_scattered_block_api,
                )
                self._inflight_prefetches[key] = (tag, "staging", stg_slot)
                submitted += 1
        return submitted

    def prepare_layer_experts(
        self,
        layer_id: int,
        active_expert_ids: Iterable[int],
    ) -> dict[int, int]:
        """Ensure all `active_expert_ids` for `layer_id` are resident in VRAM slots.

        Returns a mapping `logical_expert_id -> vram_slot_id`.
        """
        t0 = time.perf_counter_ns()
        self._step_counter += 1
        self.stats.steps += 1
        self._maybe_decay_frequencies()

        unique_ids = list(dict.fromkeys(int(e) for e in active_expert_ids))
        if len(unique_ids) > self.config.vram_slots:
            raise RuntimeError(
                f"Active experts ({len(unique_ids)}) exceed vram_slots ({self.config.vram_slots})"
            )

        for eid in unique_ids:
            self._touch((layer_id, eid))

        slot_map: dict[int, int] = {}
        pinned_vram: set[int] = set()
        # Never reuse a RAM slot that is reserved for an in-flight lookahead prefetch!
        pinned_ram: set[int] = set(self._pinned_prefetch_ram)

        ram_hits: list[tuple[ExpertKey, int]] = []
        prefetched_hits: list[tuple[ExpertKey, int, str, int]] = []
        nvme_misses: list[ExpertKey] = []

        if self._direct_vram:
            return self._prepare_layer_direct_vram(layer_id, unique_ids, t0)

        # Pass 1: Pin all VRAM hits immediately so nothing in this batch gets evicted
        for eid in unique_ids:
            key = (layer_id, eid)
            if key in self._vram_map:
                vslot = self._vram_map[key]
                slot_map[eid] = vslot
                pinned_vram.add(vslot)
                self.stats.vram_hits += 1
            elif key in self._inflight_prefetches:
                tag, kind, idx = self._inflight_prefetches.pop(key)
                prefetched_hits.append((key, tag, kind, idx))
                if kind == "ram":
                    pinned_ram.add(idx)
                self.stats.prefetch_hits += 1
                self.stats.nvme_misses += 1
                self.stats.nvme_bytes += self.slot_bytes
            elif key in self._ram_map:
                rslot = self._ram_map[key]
                ram_hits.append((key, rslot))
                pinned_ram.add(rslot)
                self.stats.ram_hits += 1
            else:
                nvme_misses.append(key)
                self.stats.nvme_misses += 1
                self.stats.nvme_bytes += self.slot_bytes

        # Pass 2: Submit ALL cold NVMe misses concurrently as one deep async batch
        batch_tag = self._next_io_tag
        self._next_io_tag += 1
        nvme_in_flight: list[tuple[ExpertKey, str, int]] = []
        used_staging_this_step: list[int] = []

        for key in nvme_misses:
            ram_slot = self._try_allocate_ram_slot(key, pinned_ram)
            if ram_slot is not None:
                pinned_ram.add(ram_slot)
                self.store.submit_read_expert(
                    key[0],
                    key[1],
                    self._ram_slot_ptr(ram_slot),
                    batch_tag,
                    use_scattered_block_api=self.config.use_scattered_block_api,
                )
                nvme_in_flight.append((key, "ram", ram_slot))
            else:
                stg_slot = next(
                    (i for i in range(self._staging_slots) if i not in self._pinned_staging),
                    None,
                )
                if stg_slot is None:
                    # Wait for an earlier batch or grow staging dynamically if needed
                    self.store.wait_tag(batch_tag)
                    for s in used_staging_this_step:
                        self._pinned_staging.discard(s)
                    used_staging_this_step.clear()
                    stg_slot = 0
                self._pinned_staging.add(stg_slot)
                used_staging_this_step.append(stg_slot)
                self.store.submit_read_expert(
                    key[0],
                    key[1],
                    self._staging_slot_ptr(stg_slot),
                    batch_tag,
                    use_scattered_block_api=self.config.use_scattered_block_api,
                )
                nvme_in_flight.append((key, "staging", stg_slot))

        # Pass 3: While NVMe reads are in flight, overlap RAM -> VRAM H2D transfers!
        for key, rslot in ram_hits:
            assert self._ram_np is not None
            vslot = self._pick_vram_victim(pinned_vram)
            pinned_vram.add(vslot)
            self._copy_host_to_vram(self._ram_np[rslot], vslot)
            self._vram_map[key] = vslot
            self._vram_owner[vslot] = key
            slot_map[key[1]] = vslot

        # Pass 4: Drain prefetched experts and promote them to VRAM
        waited_tags: set[int] = set()
        for key, ptag, kind, idx in prefetched_hits:
            if ptag not in waited_tags:
                self.store.wait_tag(ptag)
                waited_tags.add(ptag)
            vslot = self._pick_vram_victim(pinned_vram)
            pinned_vram.add(vslot)
            if kind == "ram":
                assert self._ram_np is not None
                self._pinned_prefetch_ram.discard(idx)
                self._ram_map[key] = idx
                self._ram_owner[idx] = key
                self._copy_host_to_vram(self._ram_np[idx], vslot)
            else:
                self._copy_host_to_vram(self._staging_np[idx], vslot)
                self._pinned_staging.discard(idx)
            self._vram_map[key] = vslot
            self._vram_owner[vslot] = key
            slot_map[key[1]] = vslot

        # Pass 5: Wait for this layer's NVMe batch and promote to VRAM
        if nvme_in_flight:
            self.store.wait_tag(batch_tag)
            for key, kind, idx in nvme_in_flight:
                vslot = self._pick_vram_victim(pinned_vram)
                pinned_vram.add(vslot)
                if kind == "ram":
                    assert self._ram_np is not None
                    self._ram_map[key] = idx
                    self._ram_owner[idx] = key
                    self._copy_host_to_vram(self._ram_np[idx], vslot)
                else:
                    self._copy_host_to_vram(self._staging_np[idx], vslot)
                    self._pinned_staging.discard(idx)
                self._vram_map[key] = vslot
                self._vram_owner[vslot] = key
                slot_map[key[1]] = vslot

        self._sync_h2d()
        self.stats.total_prepare_ns += time.perf_counter_ns() - t0
        return slot_map

    def _prepare_layer_direct_vram(
        self, layer_id: int, unique_ids: list[int], t0: int
    ) -> dict[int, int]:
        """Direct GPU-NVMe fast path via MFlashKV-sm70 sliding-window slab streaming."""
        assert self._vram_torch is not None and self._nvme_stream is not None
        assert self._copy_stream is not None and self._d2h_stream is not None

        slot_map: dict[int, int] = {}
        pinned_vram: set[int] = set()
        pinned_ram: set[int] = set()

        ram_hits: list[tuple[ExpertKey, int]] = []
        nvme_misses: list[ExpertKey] = []

        # Pass 1: Pin VRAM hits and classify RAM hits vs cold NVMe misses
        for eid in unique_ids:
            key = (layer_id, eid)
            if key in self._vram_map:
                vslot = self._vram_map[key]
                slot_map[eid] = vslot
                pinned_vram.add(vslot)
                self.stats.vram_hits += 1
            elif key in self._ram_map:
                rslot = self._ram_map[key]
                ram_hits.append((key, rslot))
                pinned_ram.add(rslot)
                self.stats.ram_hits += 1
            else:
                nvme_misses.append(key)
                self.stats.nvme_misses += 1
                self.stats.nvme_bytes += self.slot_bytes

        # If any RAM hit has an in-flight async D2H warm admission, finish it before H2D.
        if any(rslot in self._pending_d2h_ram for _, rslot in ram_hits):
            self._sync_pending_d2h()

        # Pass 2: Allocate VRAM victim slots for cold NVMe misses and launch ONE direct
        # MFlashKV-sm70 slab batch straight from raw NVMe into V100 VRAM on _nvme_stream!
        miss_allocs: list[tuple[ExpertKey, int]] = []
        if nvme_misses:
            miss_ptrs: list[int] = []
            for key in nvme_misses:
                vslot = self._pick_vram_victim(pinned_vram)
                if vslot in self._pending_d2h_vram:
                    self._sync_pending_d2h()
                pinned_vram.add(vslot)
                miss_allocs.append((key, vslot))
                miss_ptrs.append(self._vram_slot_ptr(vslot))
            self.store.read_experts_direct_vram(
                nvme_misses,
                miss_ptrs,
                cuda_stream=self._nvme_stream.cuda_stream,
                sync=False,
            )

        # Pass 3: Overlapped with NVMe->VRAM, stream Tier 1 Pinned RAM hits on _copy_stream
        for key, rslot in ram_hits:
            assert self._ram_np is not None
            vslot = self._pick_vram_victim(pinned_vram)
            if vslot in self._pending_d2h_vram:
                self._sync_pending_d2h()
            pinned_vram.add(vslot)
            self._copy_host_to_vram(self._ram_np[rslot], vslot, ram_slot=rslot)
            self._vram_map[key] = vslot
            self._vram_owner[vslot] = key
            slot_map[key[1]] = vslot

        # Pass 4: Synchronize direct NVMe->VRAM + Pinned RAM->VRAM transfers
        if miss_allocs:
            self.store.sync_direct_vram(cuda_stream=self._nvme_stream.cuda_stream)
            for key, vslot in miss_allocs:
                self._vram_map[key] = vslot
                self._vram_owner[vslot] = key
                slot_map[key[1]] = vslot

        self._sync_h2d()

        # Pass 5: Non-blocking async warm admission (VRAM -> Pinned RAM on _d2h_stream)
        # for cold experts that pass scan-resistant frequency admission.
        if miss_allocs and self._ram_torch is not None:
            for key, vslot in miss_allocs:
                rslot = self._try_allocate_ram_slot(key, pinned_ram)
                if rslot is None:
                    continue
                if rslot in self._pending_d2h_ram:
                    self._sync_pending_d2h()
                pinned_ram.add(rslot)
                self._d2h_stream.wait_stream(self._nvme_stream)
                with torch.cuda.stream(self._d2h_stream):
                    self._ram_torch[rslot].copy_(self._vram_torch[vslot], non_blocking=True)
                self._pending_d2h_ram.add(rslot)
                self._pending_d2h_vram.add(vslot)
                self._ram_map[key] = rslot
                self._ram_owner[rslot] = key
                self.stats.d2h_bytes += self.slot_bytes

        self.stats.total_prepare_ns += time.perf_counter_ns() - t0
        return slot_map

    def get_vram_expert_views(self, vram_slot: int) -> dict[str, np.ndarray]:
        """Return zero-copy NumPy tensor views for a VRAM-resident expert slot (CPU test path)."""
        if self._vram_np is None:
            raise RuntimeError("VRAM is on CUDA; use get_vram_torch_tensor_views() instead.")
        return self.schema.unpack_views(self._vram_np[vram_slot])

    def get_vram_torch_pool(self):
        """Return the compact `[vram_slots, slot_bytes]` CUDA uint8 pool tensor."""
        if not self._use_torch_cuda or self._vram_torch is None:
            raise RuntimeError("CUDA VRAM pool is only active when use_cuda=True with PyTorch CUDA.")
        return self._vram_torch

    def residency_summary(self) -> dict[str, int]:
        return {
            "vram_used": len(self._vram_map),
            "vram_capacity": self.config.vram_slots,
            "ram_used": len(self._ram_map),
            "ram_capacity": self.config.ram_slots,
            "nvme_total_experts": self.schema.total_experts,
        }

    def snapshot_stats(self) -> TierStats:
        self.stats.nvme_io = self.store.get_stats()
        return self.stats

    def close(self) -> None:
        self._sync_pending_d2h()
        if self._inflight_prefetches:
            self.store.wait_tag(0)
            self._inflight_prefetches.clear()
        if self._vram_buf is not None:
            self._vram_buf.close()
            self._vram_buf = None
        if self._ram_buf is not None:
            self._ram_buf.close()
            self._ram_buf = None
        self._ram_torch = None
        if self._staging_buf is not None:
            self._staging_buf.close()
            self._staging_buf = None

    def __enter__(self) -> "TieredExpertCache":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
