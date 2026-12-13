# SPDX-License-Identifier: Apache-2.0
"""End-to-end correctness and tiering tests for 3-tier MoE streaming (VRAM -> RAM -> Raw NVMe)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "vllm" / "model_executor" / "offloader" / "tiered_moe"


def _load_tiered_moe_pkg():
    """Load tiered_moe directly so tests run without importing heavy vllm/torch top-level init."""
    pkg_name = "revolta_tiered_moe_under_test"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        PKG_DIR / "__init__.py",
        submodule_search_locations=[str(PKG_DIR)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


_tm = _load_tiered_moe_pkg()
AlignedBuffer = _tm.AlignedBuffer
ExpertSchema = _tm.ExpertSchema
NvmeExpertStore = _tm.NvmeExpertStore
TierConfig = _tm.TierConfig
TieredExpertCache = _tm.TieredExpertCache
TieredMoEModel = _tm.TieredMoEModel
TieredMoEOffloaderAdapter = _tm.TieredMoEOffloaderAdapter
estimate_model_tier_budget = _tm.estimate_model_tier_budget


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _dense_reference_forward(
    x: np.ndarray,
    weights: dict[tuple[int, int], dict[str, np.ndarray]],
    per_layer_topk_ids: list[np.ndarray],
    intermediate_size: int,
) -> np.ndarray:
    h = x.astype(np.float32).copy()
    for layer_id, topk_ids in enumerate(per_layer_topk_ids):
        top_k = topk_ids.shape[1]
        layer_out = np.zeros_like(h)
        for tok in range(h.shape[0]):
            acc = np.zeros(h.shape[1], dtype=np.float32)
            for k in range(top_k):
                eid = int(topk_ids[tok, k])
                w13 = weights[(layer_id, eid)]["w13_weight"].astype(np.float32)
                w2 = weights[(layer_id, eid)]["w2_weight"].astype(np.float32)
                gu = w13 @ h[tok]
                hid = _silu(gu[:intermediate_size]) * gu[intermediate_size:]
                acc += (1.0 / top_k) * (w2 @ hid)
            layer_out[tok] = acc
        h = h + layer_out
    return h


class TestTieredMoEStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(dir=str(REPO_ROOT))
        self.store_path = Path(self.tmpdir.name) / "experts_raw.bin"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _build_synthetic_store(
        self,
        num_layers: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        seed: int = 42,
    ) -> tuple[ExpertSchema, dict[tuple[int, int], dict[str, np.ndarray]]]:
        rng = np.random.default_rng(seed)
        schema = ExpertSchema.from_tensor_shapes(
            num_layers=num_layers,
            num_experts=num_experts,
            tensor_shapes={
                "w13_weight": ((2 * intermediate_size, hidden_size), "float16"),
                "w2_weight": ((hidden_size, intermediate_size), "float16"),
            },
        )
        ref_weights: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        staging = AlignedBuffer(schema.aligned_expert_bytes)
        try:
            with NvmeExpertStore(self.store_path, schema, create=True) as store:
                for l_idx in range(num_layers):
                    for e_idx in range(num_experts):
                        w13 = (
                            rng.standard_normal((2 * intermediate_size, hidden_size)) * 0.04
                        ).astype(np.float16)
                        w2 = (
                            rng.standard_normal((hidden_size, intermediate_size)) * 0.04
                        ).astype(np.float16)
                        pair = {"w13_weight": w13, "w2_weight": w2}
                        ref_weights[(l_idx, e_idx)] = pair
                        store.write_expert_tensors(l_idx, e_idx, pair, staging=staging)
        finally:
            staging.close()
        return schema, ref_weights

    def test_bit_exact_3tier_forward_vs_reference(self) -> None:
        num_layers, num_experts, hidden, inter, top_k = 3, 24, 64, 32, 4
        schema, ref_weights = self._build_synthetic_store(
            num_layers, num_experts, hidden, inter
        )

        with NvmeExpertStore(self.store_path, create=False) as store:
            self.assertEqual(store.schema, schema)
            cfg = TierConfig(
                vram_slots=16,
                ram_slots=28,
                staging_slots=16,
                use_scattered_block_api=True,
            )
            with TieredExpertCache(store, cfg) as cache:
                model = TieredMoEModel(
                    num_layers=num_layers,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    num_experts=num_experts,
                    top_k=top_k,
                    cache=cache,
                )
                rng = np.random.default_rng(7)
                for step in range(12):
                    x = rng.standard_normal((2, hidden)).astype(np.float32)
                    per_layer_ids = [
                        np.array(
                            [
                                rng.choice(num_experts, size=top_k, replace=False)
                                for _ in range(2)
                            ],
                            dtype=np.int32,
                        )
                        for _ in range(num_layers)
                    ]
                    actual = model.forward(
                        x,
                        per_layer_topk_ids=per_layer_ids,
                        enable_lookahead_prefetch=(step % 2 == 0),
                    )
                    expected = _dense_reference_forward(
                        x, ref_weights, per_layer_ids, inter
                    )
                    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)

                st = cache.snapshot_stats()
                self.assertGreater(st.vram_hits, 0)
                self.assertGreater(st.nvme_misses, 0)
                self.assertGreater(st.vram_evictions, 0)
                self.assertGreater(st.prefetch_hits, 0)

    def test_frequency_skewed_tier_promotion_and_scan_resistance(self) -> None:
        self._build_synthetic_store(1, 64, 64, 32, seed=99)

        with NvmeExpertStore(self.store_path, create=False) as store:
            cfg = TierConfig(
                vram_slots=8,
                ram_slots=20,
                staging_slots=16,
                scan_resistant_admission=True,
                decay_interval_steps=1000,
            )
            with TieredExpertCache(store, cfg) as cache:
                hot = list(range(0, 6))
                warm = list(range(6, 20))
                cold = list(range(20, 64))

                for _ in range(20):
                    cache.prepare_layer_experts(0, hot)
                for _ in range(5):
                    cache.prepare_layer_experts(0, warm[:6])
                    cache.prepare_layer_experts(0, warm[6:12])
                    cache.prepare_layer_experts(0, warm[12:])
                for _ in range(15):
                    cache.prepare_layer_experts(0, hot)

                before_rejected = cache.stats.ram_admissions_rejected
                for idx in range(0, len(cold), 4):
                    cache.prepare_layer_experts(0, cold[idx : idx + 4])
                self.assertGreater(cache.stats.ram_admissions_rejected, before_rejected)

                misses_before = cache.stats.nvme_misses
                cache.prepare_layer_experts(0, hot)
                self.assertEqual(cache.stats.nvme_misses, misses_before)

    def test_revolta_adapter_and_budget_estimator(self) -> None:
        self._build_synthetic_store(2, 16, 32, 16, seed=123)

        with NvmeExpertStore(self.store_path, create=False) as store:
            with TieredExpertCache(store, TierConfig(vram_slots=8, ram_slots=8)) as cache:
                adapter = TieredMoEOffloaderAdapter(cache)
                topk_ids = np.array([[15, 3, 11, 0], [15, 7, 3, 2]], dtype=np.int32)
                slot_map, remapped = adapter.on_before_moe_apply(1, topk_ids)
                self.assertEqual(remapped.shape, topk_ids.shape)
                self.assertTrue(np.all((remapped >= 0) & (remapped < 8)))
                self.assertEqual(remapped[0, 0], remapped[1, 0])
                self.assertEqual(remapped[0, 1], remapped[1, 2])
                self.assertEqual(slot_map[15], int(remapped[0, 0]))

        budget = estimate_model_tier_budget(
            model_name="Qwen3.8-Flash-Next-AWQ-g32 (TP4)",
            num_layers=48,
            num_experts=512,
            hidden_size=2560,
            intermediate_size=640,
            bits_per_weight=4.0,
            tp_size=4,
            vram_budget_gb_per_gpu=18.0,
            ram_budget_gb_per_gpu=24.0,
        )
        self.assertGreater(budget.total_expert_gb, 10.0)
        self.assertGreater(budget.per_expert_kib, 200.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
