# SPDX-License-Identifier: Apache-2.0
"""Live O_DIRECT + io_uring 3-tier MoE streaming benchmark under Zipfian routing.

Supports benchmarking directly against a dedicated raw NVMe block device
(e.g. `--device /dev/nvme1n1`) or a temporary O_DIRECT flat file.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "vllm" / "model_executor" / "offloader" / "tiered_moe"


def _load_tiered_moe_pkg():
    pkg_name = "revolta_tiered_moe_bench"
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
MFlashKVExpertStore = _tm.MFlashKVExpertStore
NvmeExpertStore = _tm.NvmeExpertStore
TierConfig = _tm.TierConfig
TieredExpertCache = _tm.TieredExpertCache
estimate_model_tier_budget = _tm.estimate_model_tier_budget


def sample_zipf_experts(
    rng: np.random.Generator,
    num_experts: int,
    top_k: int,
    alpha: float,
    num_tokens: int,
) -> np.ndarray:
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, alpha)
    probs /= probs.sum()
    batch = np.empty((num_tokens, top_k), dtype=np.int32)
    for t in range(num_tokens):
        batch[t] = rng.choice(num_experts, size=top_k, replace=False, p=probs)
    return batch


def run_benchmark(args: argparse.Namespace) -> None:
    print("=== ReVolta + MFlashKV 3-Tier MoE Streaming Benchmark ===\n")

    print("Reference Model Tier Budgets (per GPU):")
    presets = [
        ("Qwen4-35B-A3B NVFP4 (TP1, 1x V100 32GB)", 40, 256, 2048, 512, 4.0, 1, 14.0, 24.0),
        ("Qwen3.8 Flash-Next AWQ-g32 (TP4, 4x V100)", 48, 512, 2560, 640, 4.0, 4, 16.0, 24.0),
        ("DeepSeek-V3/R1 671B AWQ-4b (TP4, 4x V100)", 58, 256, 7168, 2048, 4.0, 4, 16.0, 48.0),
        ("1T-class MoE 512E AWQ-4b (TP4, 4x V100)", 64, 512, 5120, 1536, 4.0, 4, 16.0, 64.0),
    ]
    for p in presets:
        b = estimate_model_tier_budget(*p)
        print(
            f"  - {b.model_name}: total={b.total_expert_gb:.1f} GiB/GPU "
            f"({b.per_expert_kib:.0f} KiB/expert) | "
            f"VRAM covers {b.vram_coverage_pct:.1f}% | "
            f"RAM covers {b.ram_coverage_pct:.1f}% | "
            f"NVMe holds 100%"
        )
    print()

    payload_bytes = args.expert_kib * 1024
    schema = ExpertSchema.from_tensor_shapes(
        num_layers=args.layers,
        num_experts=args.experts,
        tensor_shapes={"packed_expert": ((payload_bytes,), "uint8")},
    )
    total_mb = schema.total_bytes / (1024 * 1024)

    use_mflashkv = bool(args.mflashkv)
    use_cuda = bool(args.cuda or use_mflashkv)

    ctx = (
        nullcontext(args.mflashkv_device if use_mflashkv else args.device)
        if (use_mflashkv or args.device)
        else tempfile.TemporaryDirectory(dir=str(REPO_ROOT))
    )
    with ctx as loc:
        store_path = Path(loc) if (use_mflashkv or args.device) else Path(loc) / "moe_experts_nvme.raw"
        print(
            f"Packing {args.layers} layers x {args.experts} experts "
            f"({schema.aligned_expert_bytes // 1024} KiB/expert, {total_mb:.1f} MiB total) "
            f"to {store_path}..."
        )
        t_pack0 = time.perf_counter()
        rng = np.random.default_rng(2026)
        base_pattern = rng.integers(0, 255, size=payload_bytes, dtype=np.uint8)
        if use_mflashkv:
            # Pack one full layer at a time via high-throughput slab writes (~3 GB/s)
            layer_buf = np.zeros((args.experts, schema.aligned_expert_bytes), dtype=np.uint8)
            with MFlashKVExpertStore(
                schema,
                gpu=args.gpu,
                target_index=args.target_index,
                qid=args.qid,
                device_path=args.mflashkv_device,
                chunk_blocks=args.chunk_blocks,
                create=True,
            ) as store:
                for l_idx in range(args.layers):
                    for e_idx in range(args.experts):
                        base_pattern[0] = l_idx & 0xFF
                        base_pattern[1] = e_idx & 0xFF
                        base_pattern[-1] = (l_idx ^ e_idx ^ 0xA5) & 0xFF
                        layer_buf[e_idx, :payload_bytes] = base_pattern
                    store.write_contiguous_experts_host(l_idx, 0, layer_buf)
                backend = store.backend_name
                is_direct = store.is_direct
        else:
            staging = AlignedBuffer(schema.aligned_expert_bytes)
            with NvmeExpertStore(store_path, schema, create=True) as store:
                for l_idx in range(args.layers):
                    for e_idx in range(args.experts):
                        base_pattern[0] = l_idx & 0xFF
                        base_pattern[1] = e_idx & 0xFF
                        base_pattern[-1] = (l_idx ^ e_idx ^ 0xA5) & 0xFF
                        store.write_expert_tensors(
                            l_idx, e_idx, {"packed_expert": base_pattern}, staging=staging
                        )
                backend = store.backend_name
                is_direct = store.is_direct
            staging.close()
        t_pack = time.perf_counter() - t_pack0
        print(
            f"  Packed in {t_pack:.2f}s ({total_mb / t_pack:.0f} MiB/s) | "
            f"backend={backend} | O_DIRECT={is_direct}"
        )

        total_experts = args.layers * args.experts
        vram_slots = max(args.top_k * args.batch_size + 4, int(total_experts * args.vram_frac))
        ram_slots = max(vram_slots, int(total_experts * args.ram_frac))

        print(
            f"\nTier configuration: VRAM={vram_slots}/{total_experts} slots "
            f"({100.0 * vram_slots / total_experts:.1f}%), "
            f"RAM={ram_slots}/{total_experts} slots "
            f"({100.0 * ram_slots / total_experts:.1f}%), "
            f"NVMe={total_experts} experts (100%)"
        )
        print(
            f"Workload: {args.steps} decode steps, batch={args.batch_size}, "
            f"top_k={args.top_k}, Zipf alpha={args.zipf_alpha}, use_cuda={use_cuda}"
        )

        store_ctx = (
            MFlashKVExpertStore(
                gpu=args.gpu,
                target_index=args.target_index,
                qid=args.qid,
                device_path=args.mflashkv_device,
                chunk_blocks=args.chunk_blocks,
                create=False,
            )
            if use_mflashkv
            else NvmeExpertStore(store_path, create=False)
        )
        with store_ctx as store:
            cfg = TierConfig(
                vram_slots=vram_slots,
                ram_slots=ram_slots,
                staging_slots=max(32, args.top_k * args.batch_size),
                scan_resistant_admission=True,
                use_cuda=use_cuda,
            )
            with TieredExpertCache(store, cfg) as cache:
                ranks = np.arange(1, args.experts + 1, dtype=np.float64)
                prior_scores = 1.0 / np.power(ranks, args.zipf_alpha)
                prior = {
                    (l_idx, e_idx): float(prior_scores[e_idx])
                    for l_idx in range(args.layers)
                    for e_idx in range(args.experts)
                }
                cache.warm_start_from_frequency_table(prior)

                t0 = time.perf_counter()
                verified_slots = 0
                for step_idx in range(args.steps):
                    for l_idx in range(args.layers):
                        topk_ids = sample_zipf_experts(
                            rng, args.experts, args.top_k, args.zipf_alpha, args.batch_size
                        )
                        active = np.unique(topk_ids).tolist()
                        slot_map = cache.prepare_layer_experts(l_idx, active)
                        # Spot-check VRAM data integrity on final step (first/last bytes of every expert)
                        if args.verify and step_idx == args.steps - 1 and use_cuda:
                            pool = cache.get_vram_torch_pool()
                            for e_idx, vslot in slot_map.items():
                                hdr = pool[vslot, :2].cpu().numpy()
                                tail = int(pool[vslot, payload_bytes - 1].item())
                                if (
                                    int(hdr[0]) != (l_idx & 0xFF)
                                    or int(hdr[1]) != (e_idx & 0xFF)
                                    or tail != ((l_idx ^ e_idx ^ 0xA5) & 0xFF)
                                ):
                                    raise AssertionError(
                                        f"VRAM integrity mismatch at (L{l_idx}, E{e_idx}, slot {vslot}): "
                                        f"got ({hdr[0]}, {hdr[1]}, {tail})"
                                    )
                                verified_slots += 1
                if use_cuda:
                    import torch  # type: ignore

                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                st = cache.snapshot_stats()
                nvme_io = st.nvme_io
                ms_per_step = (elapsed * 1000.0) / args.steps
                print("\n=== Benchmark Results ===")
                print(f"  Backend:           {nvme_io['backend']} (O_DIRECT={nvme_io['direct_io']})")
                print(f"  Total lookups:     {st.total_lookups}")
                print(f"  Tier 0 VRAM hits:  {st.vram_hits} ({100.0 * st.vram_hit_rate:.2f}%)")
                print(f"  Tier 1 RAM hits:   {st.ram_hits} ({100.0 * st.ram_hit_rate:.2f}%)")
                print(f"  Tier 2 NVMe reads: {st.nvme_misses} ({100.0 * st.nvme_miss_rate:.2f}%)")
                print(f"  Scan-resistant RAM admissions rejected: {st.ram_admissions_rejected}")
                print(
                    f"  NVMe bytes read:   {nvme_io['bytes_read'] / (1024**2):.2f} MiB "
                    f"across {nvme_io['sqes_submitted']} batched I/O ops "
                    f"({nvme_io['read_gbps']:.2f} GB/s effective raw SSD read)"
                )
                print(
                    f"  RAM->VRAM H2D vol: {st.h2d_bytes / (1024**2):.2f} MiB | "
                    f"Warm-admit D2H vol: {st.d2h_bytes / (1024**2):.2f} MiB"
                )
                if verified_slots:
                    print(f"  VRAM integrity:    VERIFIED ({verified_slots} active slots exact match)")
                print(
                    f"  Avg weight-streaming overhead: {ms_per_step:.2f} ms / decode step "
                    f"({args.steps / elapsed:.1f} decode steps/s)"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="3-tier MoE streaming benchmark")
    parser.add_argument("--device", type=str, default=None, help="Raw NVMe device, e.g. /dev/nvme1n1")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--expert-kib", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--vram-frac", type=float, default=0.25)
    parser.add_argument("--ram-frac", type=float, default=0.60)
    parser.add_argument("--zipf-alpha", type=float, default=1.25)
    parser.add_argument("--cuda", action="store_true", help="Enable PyTorch CUDA VRAM pool + H2D stream")
    parser.add_argument("--mflashkv", action="store_true", help="Use MFlashKV-sm70 direct GPU-NVMe slab backend")
    parser.add_argument("--mflashkv-device", type=str, default="/dev/mflashkv_target")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--qid", type=int, default=1)
    parser.add_argument("--chunk-blocks", type=int, default=32, help="4 KiB blocks per NVMe slab command (32=128KiB)")
    parser.add_argument("--verify", action="store_true", help="Verify VRAM slot bytes on final step")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
