"""ReVolta MoERunner / BaseOffloader integration adapter and executable MoE layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .nvme_expert_store import ExpertSchema, NvmeExpertStore
from .tier_manager import TieredExpertCache


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def remap_topk_ids(topk_ids: np.ndarray, slot_map: dict[int, int]) -> np.ndarray:
    """Remap logical expert IDs `[num_tokens, top_k]` -> compact VRAM slot IDs."""
    remapped = np.empty_like(topk_ids)
    for t in range(topk_ids.shape[0]):
        for k in range(topk_ids.shape[1]):
            remapped[t, k] = slot_map[int(topk_ids[t, k])]
    return remapped


class TieredMoELayer:
    """Executable SwiGLU MoE layer backed by TieredExpertCache (VRAM -> RAM -> Raw NVMe).

    Mirrors ReVolta's `MoERunner._apply_quant_method` flow:
      1. Router selects `(topk_weights, topk_ids)` from `router_logits`.
      2. `cache.prepare_layer_experts(layer_id, unique(topk_ids))` ensures all
         active experts are resident in VRAM slots (overlapping RAM->VRAM H2D
         with async raw NVMe `io_uring`/MFlashKV reads).
      3. `topk_ids` are remapped to compact VRAM slot indices (`0..vram_slots-1`).
      4. Expert SwiGLU GEMM (`w13`, `w2`) executes strictly against VRAM slots.
    """

    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        cache: TieredExpertCache,
        router_weight: np.ndarray | None = None,
    ):
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.cache = cache
        if router_weight is None:
            rng = np.random.default_rng(1000 + layer_id)
            router_weight = (
                rng.standard_normal((num_experts, hidden_size)).astype(np.float32) * 0.05
            )
        self.router_weight = router_weight

    def select_experts(
        self,
        hidden_states: np.ndarray,
        forced_topk_ids: np.ndarray | None = None,
        forced_topk_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if forced_topk_ids is not None:
            ids = np.asarray(forced_topk_ids, dtype=np.int32)
            if forced_topk_weights is not None:
                weights = np.asarray(forced_topk_weights, dtype=np.float32)
            else:
                weights = np.full(ids.shape, 1.0 / ids.shape[1], dtype=np.float32)
            return weights, ids

        logits = hidden_states.astype(np.float32) @ self.router_weight.T
        probs = _softmax(logits, axis=-1)
        topk_ids = np.argpartition(-probs, self.top_k, axis=-1)[:, : self.top_k].astype(
            np.int32
        )
        rows = np.arange(probs.shape[0])[:, None]
        topk_vals = probs[rows, topk_ids]
        order = np.argsort(-topk_vals, axis=-1)
        topk_ids = topk_ids[rows, order]
        topk_weights = topk_vals[rows, order]
        topk_weights = topk_weights / np.sum(topk_weights, axis=-1, keepdims=True)
        return topk_weights.astype(np.float32), topk_ids

    def forward(
        self,
        hidden_states: np.ndarray,
        *,
        forced_topk_ids: np.ndarray | None = None,
        forced_topk_weights: np.ndarray | None = None,
        next_layer_prefetch_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Run one MoE layer forward pass with 3-tier weight streaming."""
        x = np.asarray(hidden_states, dtype=np.float32)
        topk_weights, topk_ids = self.select_experts(
            x, forced_topk_ids=forced_topk_ids, forced_topk_weights=forced_topk_weights
        )

        # Optional: overlap next layer's predicted NVMe fetch with this layer's compute
        if next_layer_prefetch_ids and self.layer_id + 1 < self.cache.schema.num_layers:
            self.cache.prefetch_experts(self.layer_id + 1, next_layer_prefetch_ids)

        active_experts = np.unique(topk_ids).tolist()
        slot_map = self.cache.prepare_layer_experts(self.layer_id, active_experts)
        slot_topk_ids = remap_topk_ids(topk_ids, slot_map)

        out = np.zeros_like(x, dtype=np.float32)
        for tok_idx in range(x.shape[0]):
            x_tok = x[tok_idx]
            acc = np.zeros(self.hidden_size, dtype=np.float32)
            for k in range(self.top_k):
                vslot = int(slot_topk_ids[tok_idx, k])
                weight = float(topk_weights[tok_idx, k])
                views = self.cache.get_vram_expert_views(vslot)
                w13 = views["w13_weight"].astype(np.float32)  # [2*I, H]
                w2 = views["w2_weight"].astype(np.float32)  # [H, I]
                gate_up = w13 @ x_tok
                gate = gate_up[: self.intermediate_size]
                up = gate_up[self.intermediate_size :]
                hidden = _silu(gate) * up
                acc += weight * (w2 @ hidden)
            out[tok_idx] = acc
        return out


class TieredMoEModel:
    """Multi-layer MoE test model backed by one shared 3-tier VRAM->RAM->NVMe cache."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        cache: TieredExpertCache,
    ):
        self.layers = [
            TieredMoELayer(
                layer_id=i,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                top_k=top_k,
                cache=cache,
            )
            for i in range(num_layers)
        ]
        self.cache = cache

    def forward(
        self,
        hidden_states: np.ndarray,
        per_layer_topk_ids: Sequence[np.ndarray] | None = None,
        enable_lookahead_prefetch: bool = False,
    ) -> np.ndarray:
        x = np.asarray(hidden_states, dtype=np.float32)
        for idx, layer in enumerate(self.layers):
            forced_ids = per_layer_topk_ids[idx] if per_layer_topk_ids is not None else None
            next_ids = None
            if (
                enable_lookahead_prefetch
                and per_layer_topk_ids is not None
                and idx + 1 < len(self.layers)
            ):
                next_ids = np.unique(per_layer_topk_ids[idx + 1]).tolist()
            x = x + layer.forward(
                x,
                forced_topk_ids=forced_ids,
                next_layer_prefetch_ids=next_ids,
            )
        return x


class TieredMoEOffloaderAdapter:
    """Drop-in hook adapter showing how to attach TieredExpertCache to ReVolta's MoERunner.

    In `Leonccaa/ReVolta`:
      File: `vllm/model_executor/layers/fused_moe/runner/moe_runner.py`
      Method: `MoERunner._apply_quant_method` (around lines 761-786)

    Between `topk_weights, topk_ids = self.router.select_experts(...)` and
    `self._quant_method.apply(layer=layer, x=hidden_states, topk_weights=topk_weights, topk_ids=topk_ids, ...)`,
    calling `adapter.on_before_moe_apply(layer, layer_idx, topk_ids)` resolves
    all active experts into VRAM slots and returns `(slot_layer_proxy, slot_topk_ids)`.
    """

    def __init__(self, cache: TieredExpertCache):
        self.cache = cache

    def on_before_moe_apply(
        self, layer_idx: int, topk_ids: Any
    ) -> tuple[dict[int, int], Any]:
        """Resolve active experts into VRAM and remap topk_ids to VRAM slot indices."""
        if hasattr(topk_ids, "detach"):
            # PyTorch tensor path (ReVolta runtime)
            ids_cpu = topk_ids.detach().to("cpu", non_blocking=False)
            active = ids_cpu.unique().tolist()
            slot_map = self.cache.prepare_layer_experts(layer_idx, active)
            lut = [0] * self.cache.schema.num_experts
            for eid, slot in slot_map.items():
                lut[eid] = slot
            import torch  # type: ignore

            lut_t = torch.tensor(lut, dtype=topk_ids.dtype, device=topk_ids.device)
            return slot_map, lut_t[topk_ids]

        ids_np = np.asarray(topk_ids, dtype=np.int32)
        active = np.unique(ids_np).tolist()
        slot_map = self.cache.prepare_layer_experts(layer_idx, active)
        return slot_map, remap_topk_ids(ids_np, slot_map)


@dataclass(frozen=True)
class ModelTierBudget:
    model_name: str
    total_expert_gb: float
    per_expert_kib: float
    vram_cache_gb: float
    ram_cache_gb: float
    nvme_store_gb: float
    vram_coverage_pct: float
    ram_coverage_pct: float


def estimate_model_tier_budget(
    model_name: str,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    bits_per_weight: float,
    tp_size: int,
    vram_budget_gb_per_gpu: float,
    ram_budget_gb_per_gpu: float,
) -> ModelTierBudget:
    """Estimate per-GPU 3-tier VRAM/RAM/NVMe coverage for real ReVolta / large MoE models."""
    # 3 projections per SwiGLU expert: gate, up, down -> 3 * H * (I / tp_size)
    params_per_expert_per_gpu = 3 * hidden_size * (intermediate_size / tp_size)
    # Include ~12% overhead for AWQ/NVFP4 group scales & zero points
    bytes_per_expert = int(params_per_expert_per_gpu * (bits_per_weight / 8.0) * 1.12)
    aligned_expert = ((bytes_per_expert + 4095) // 4096) * 4096
    total_experts = num_layers * num_experts
    total_bytes = total_experts * aligned_expert

    vram_bytes = min(total_bytes, int(vram_budget_gb_per_gpu * (1024**3)))
    ram_bytes = min(total_bytes, int(ram_budget_gb_per_gpu * (1024**3)))

    return ModelTierBudget(
        model_name=model_name,
        total_expert_gb=total_bytes / (1024**3),
        per_expert_kib=aligned_expert / 1024.0,
        vram_cache_gb=vram_bytes / (1024**3),
        ram_cache_gb=ram_bytes / (1024**3),
        nvme_store_gb=total_bytes / (1024**3),
        vram_coverage_pct=100.0 * vram_bytes / total_bytes,
        ram_coverage_pct=100.0 * ram_bytes / total_bytes,
    )
