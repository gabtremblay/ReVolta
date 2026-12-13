# 3-Tier MoE Weight Streaming (VRAM -> Pinned RAM -> Raw NVMe / MFlashKV)

This branch (`feat/mflash-moe-tiering`) adds a 3-tier frequency-aware MoE expert streaming stack to ReVolta, paired with the SM70 + regular-NVMe port of MFlashKV (`gabtremblay/MFlashKV`, branch `port/sm70-regular-nvme`).

## Components

- `csrc/mflash_moe_io/` — C++17 `io_uring` + `O_DIRECT` 4 KiB raw NVMe I/O engine (`libmflash_moe_io.so`). Supports raw NVMe block devices (e.g. `/dev/nvme1n1`), contiguous 4 KiB -> 1 MiB run coalescing, and MFlashKV's scattered 4 KiB block-batch interface.
- `vllm/model_executor/offloader/tiered_moe/` —
  - `nvme_expert_store.py`: 4 KiB-aligned raw NVMe expert layout (`MFM1` manifest + per-`(layer, expert)` blocks).
  - `tier_manager.py`: `TieredExpertCache` (Tier 0 VRAM hot cache, Tier 1 pinned host RAM warm cache, Tier 2 raw NVMe cold store) with EMA-decayed LFU + scan-resistant RAM admission, zero-D2H eviction, overlapped RAM->VRAM + async NVMe reads, and lookahead prefetching.
  - `revolta_integration.py`: `TieredMoEOffloaderAdapter` hooked into `MoERunner._apply_quant_method` (`vllm/model_executor/layers/fused_moe/runner/moe_runner.py`), remapping logical `topk_ids` -> compact VRAM slot indices (`0..vram_slots-1`).
- `tests/offloader/test_tiered_moe.py` — End-to-end bit-exact forward and scan-resistance tests.
- `benchmarks/bench_tiered_moe_streaming.py` — Live `O_DIRECT` + `io_uring` Zipfian benchmark (supports `--device /dev/nvme1n1` and `--cuda`).

## Quick Start

```bash
# 1. Build the C++17 raw NVMe engine
make -C csrc/mflash_moe_io

# 2. Run unit tests
python3 -m unittest tests/offloader/test_tiered_moe.py -v

# 3. Benchmark directly against a dedicated raw NVMe SSD (e.g. /dev/nvme1n1)
python3 benchmarks/bench_tiered_moe_streaming.py --device /dev/nvme1n1 --cuda
```
