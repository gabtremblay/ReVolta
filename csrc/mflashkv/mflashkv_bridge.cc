// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C ABI bridge wrapping MFlashKV CUDA local NVMe transport
// (https://github.com/inscora-oss/MFlashKV-PLE-sm70, forked from
// MiniMax-AI/MFlashKV under MIT license).
#include "mflashkv_bridge.h"

#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

using namespace mflashkv;
using namespace mflashkv::cuda;

inline constexpr uint32_t kGatherMaxBlocks =
    4096u;  // 16 MiB mapped pinned staging (0 VRAM)
inline constexpr uint64_t kEmptyTag = ~uint64_t{0};

struct MissEntry {
  uint64_t lba;
  uint32_t out_index;
  uint16_t byte_off;
  uint16_t pad;
};

struct BlockCache2Way {
  uint8_t* blocks = nullptr;
  size_t bytes = 0;
  size_t num_sets = 0;
  size_t set_mask = 0;
  std::vector<uint64_t> tags;
  std::vector<uint8_t> lru;
  uint64_t filled = 0;

  void release() {
    if (blocks && bytes) {
      munmap(blocks, bytes);
    }
    blocks = nullptr;
    bytes = 0;
    num_sets = 0;
    set_mask = 0;
    tags.clear();
    lru.clear();
    filled = 0;
  }

  int configure(uint64_t cache_mib) {
    release();
    if (cache_mib == 0) return 0;
    // Exact 2-way set-associative sizing: no power-of-two rounding loss so
    // arbitrary host-RAM budgets (e.g. 28 GiB = 28672 MiB) use 100% of RAM.
    const uint64_t raw_slots = cache_mib * 256ULL;
    if (raw_slots < 2ULL) return 0;
    const size_t sets = static_cast<size_t>(raw_slots >> 1);
    const size_t slots = sets << 1;
    const size_t alloc_bytes = slots * static_cast<size_t>(kBlockBytes);
    void* p = mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return -ENOMEM;
    // Disable THP so random 4 KiB fills do not inflate RSS with 2 MiB pages.
    (void)madvise(p, alloc_bytes, MADV_NOHUGEPAGE);
    blocks = static_cast<uint8_t*>(p);
    bytes = alloc_bytes;
    num_sets = sets;
    set_mask = 0;  // unused with fastrange reduction
    tags.assign(slots, kEmptyTag);
    lru.assign(sets, 0u);
    filled = 0;
    return 0;
  }

  inline bool enabled() const { return blocks != nullptr && num_sets > 0; }

  inline size_t set_for(uint64_t lba) const {
    // SplitMix64 mix + fastrange 128-bit reduction (branchless, exact for any
    // num_sets).
    uint64_t x = lba + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return static_cast<size_t>((static_cast<unsigned __int128>(x) * num_sets) >>
                               64);
  }

  inline const uint8_t* lookup(uint64_t lba) {
    const size_t set_idx = set_for(lba);
    const size_t s0 = set_idx << 1;
    if (tags[s0] == lba) {
      lru[set_idx] = 1u;
      return blocks + s0 * static_cast<size_t>(kBlockBytes);
    }
    const size_t s1 = s0 + 1;
    if (tags[s1] == lba) {
      lru[set_idx] = 0u;
      return blocks + s1 * static_cast<size_t>(kBlockBytes);
    }
    return nullptr;
  }

  inline void insert(uint64_t lba, const uint8_t* block_data) {
    const size_t set_idx = set_for(lba);
    const size_t s0 = set_idx << 1;
    const size_t s1 = s0 + 1;
    size_t victim;
    if (tags[s0] == lba) {
      victim = s0;
      lru[set_idx] = 1u;
    } else if (tags[s1] == lba) {
      victim = s1;
      lru[set_idx] = 0u;
    } else {
      const uint8_t way = lru[set_idx];
      victim = s0 + way;
      lru[set_idx] = way ^ 1u;
      if (tags[victim] == kEmptyTag) ++filled;
      tags[victim] = lba;
    }
    std::memcpy(blocks + victim * static_cast<size_t>(kBlockBytes), block_data,
                kBlockBytes);
  }
};

struct BridgeHandle {
  int gpu = 0;
  uint32_t chunk_blocks = 32;
  IoLink link{};
  cudaStream_t own_stream = nullptr;
  std::mutex mu;

  SlabRequest* d_reqs = nullptr;
  uint32_t req_cap = 0;
  SlabBatch* d_batch = nullptr;
  IoStatus* d_res = nullptr;

  uint8_t* d_stage = nullptr;
  uint8_t* h_stage = nullptr;
  size_t stage_bytes = 0;

  // Random 4 KiB gather resources (zero-VRAM mapped pinned staging).
  uint8_t* h_io_stage = nullptr;
  uint8_t* d_io_stage = nullptr;
  IoRequest* h_io_reqs = nullptr;
  IoRequest* d_io_reqs = nullptr;
  IoStatus* h_io_res = nullptr;
  IoStatus* d_io_res = nullptr;
  uint32_t* d_io_count = nullptr;
  IoBatch* d_io_batch = nullptr;
  bool gather_ready = false;

  BlockCache2Way cache;
  std::vector<MissEntry> miss_scratch;
  std::vector<uint64_t> unique_lba_scratch;
  std::vector<uint32_t> unique_first_miss_scratch;

  std::chrono::steady_clock::time_point async_t0{};
  bool async_pending = false;
  Operation async_op = Operation::Read;

  MFlashKVStats stats{};
  MFlashKVGatherStats gather_stats{};

  int ensure_req_cap(uint32_t n) {
    if (n <= req_cap) return 0;
    if (d_reqs) {
      cudaFree(d_reqs);
      d_reqs = nullptr;
      req_cap = 0;
    }
    const uint32_t next_cap = n < 64u ? 64u : n;
    if (cudaMalloc(&d_reqs, next_cap * sizeof(SlabRequest)) != cudaSuccess)
      return -ENOMEM;
    req_cap = next_cap;
    return 0;
  }

  int ensure_stage(size_t bytes) {
    if (bytes <= stage_bytes) return 0;
    if (d_stage) {
      cudaFree(d_stage);
      d_stage = nullptr;
    }
    if (h_stage) {
      cudaFreeHost(h_stage);
      h_stage = nullptr;
    }
    stage_bytes = 0;
    if (cudaMalloc(&d_stage, bytes) != cudaSuccess) return -ENOMEM;
    if (cudaHostAlloc(&h_stage, bytes, cudaHostAllocDefault) != cudaSuccess) {
      cudaFree(d_stage);
      d_stage = nullptr;
      return -ENOMEM;
    }
    stage_bytes = bytes;
    return 0;
  }

  int ensure_gather_ready() {
    if (gather_ready) return 0;
    const size_t stage_sz = static_cast<size_t>(kGatherMaxBlocks) * kBlockBytes;
    if (cudaHostAlloc(&h_io_stage, stage_sz, cudaHostAllocMapped) !=
            cudaSuccess ||
        cudaHostGetDevicePointer(&d_io_stage, h_io_stage, 0) != cudaSuccess ||
        cudaHostAlloc(&h_io_reqs, kGatherMaxBlocks * sizeof(IoRequest),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_io_reqs, kGatherMaxBlocks * sizeof(IoRequest)) !=
            cudaSuccess ||
        cudaHostAlloc(&h_io_res, kGatherMaxBlocks * sizeof(IoStatus),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&d_io_res, kGatherMaxBlocks * sizeof(IoStatus)) !=
            cudaSuccess ||
        cudaMalloc(&d_io_count, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_io_batch, sizeof(IoBatch)) != cudaSuccess) {
      return -ENOMEM;
    }
    IoBatch h_batch{
        link.device, {d_io_reqs, d_io_count, kGatherMaxBlocks}, d_io_res};
    if (cudaMemcpy(d_io_batch, &h_batch, sizeof(IoBatch),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      return -EIO;
    }
    gather_ready = true;
    return 0;
  }

  void free_gather() {
    if (d_io_batch) cudaFree(d_io_batch);
    if (d_io_count) cudaFree(d_io_count);
    if (d_io_res) cudaFree(d_io_res);
    if (h_io_res) cudaFreeHost(h_io_res);
    if (d_io_reqs) cudaFree(d_io_reqs);
    if (h_io_reqs) cudaFreeHost(h_io_reqs);
    if (h_io_stage) cudaFreeHost(h_io_stage);
    d_io_batch = nullptr;
    d_io_count = nullptr;
    d_io_res = nullptr;
    h_io_res = nullptr;
    d_io_reqs = nullptr;
    h_io_reqs = nullptr;
    h_io_stage = nullptr;
    d_io_stage = nullptr;
    gather_ready = false;
  }
};

static int run_slabs_impl(BridgeHandle* h, const uint64_t* first_blocks,
                          const uint32_t* block_counts,
                          const uint64_t* gpu_ptrs, uint32_t num_slabs,
                          void* raw_stream, Operation op, bool fua, bool sync) {
  if (!h || !num_slabs || !first_blocks || !block_counts || !gpu_ptrs)
    return -EINVAL;
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  if (int rc = h->ensure_req_cap(num_slabs)) return rc;

  std::vector<SlabRequest> h_reqs(num_slabs);
  uint64_t total_blocks = 0;
  for (uint32_t i = 0; i < num_slabs; ++i) {
    h_reqs[i] = {
        first_blocks[i], block_counts[i], 0u,
        reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(gpu_ptrs[i]))};
    total_blocks += block_counts[i];
  }

  cudaStream_t stream =
      raw_stream ? reinterpret_cast<cudaStream_t>(raw_stream) : h->own_stream;
  SlabBatch h_batch{h->link.device, h->d_reqs, num_slabs, h->chunk_blocks,
                    h->d_res};

  const auto t0 = std::chrono::steady_clock::now();
  if (cudaMemcpyAsync(h->d_reqs, h_reqs.data(), num_slabs * sizeof(SlabRequest),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return -EIO;
  if (cudaMemcpyAsync(h->d_batch, &h_batch, sizeof(SlabBatch),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return -EIO;

  const int rc = run_slab_batches(h->d_batch, 1u, stream, op, fua);
  if (rc) return rc;

  if (sync) {
    IoStatus h_res{};
    if (cudaMemcpyAsync(&h_res, h->d_res, sizeof(IoStatus),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
      return -EIO;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -EIO;
    if (h_res.code != IoCode::Success) {
      std::fprintf(
          stderr, "mflashkv_bridge: slab I/O failed code=%u sct=%u sc=%u\n",
          static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
      return -EIO;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    if (op == Operation::Read)
      h->stats.total_read_ns += elapsed_ns;
    else
      h->stats.total_write_ns += elapsed_ns;
    h->async_pending = false;
  } else {
    h->async_t0 = t0;
    h->async_op = op;
    h->async_pending = true;
  }

  ++h->stats.batches_submitted;
  if (op == Operation::Read) {
    h->stats.blocks_read += total_blocks;
    h->stats.bytes_read += total_blocks * kBlockBytes;
  } else {
    h->stats.blocks_written += total_blocks;
    h->stats.bytes_written += total_blocks * kBlockBytes;
  }
  return 0;
}

}  // namespace

extern "C" {

void* mflashkv_bridge_open(int gpu, uint32_t target_index, uint32_t qid,
                           const char* device_path, uint32_t chunk_blocks) {
  auto* h = new (std::nothrow) BridgeHandle();
  if (!h) return nullptr;
  h->gpu = gpu;
  h->chunk_blocks = chunk_blocks ? chunk_blocks : 32u;

  if (cudaSetDevice(gpu) != cudaSuccess) {
    delete h;
    return nullptr;
  }

  LocalLinkOptions opt;
  opt.gpu = gpu;
  opt.index = target_index;
  opt.qid = qid;
  opt.target_device =
      (device_path && *device_path) ? device_path : "/dev/mflashkv_target";

  const int rc = open_local_link(opt, &h->link);
  if (rc) {
    std::fprintf(stderr,
                 "mflashkv_bridge_open: open_local_link failed: %d (%s)\n", rc,
                 std::strerror(-rc));
    delete h;
    return nullptr;
  }

  if (cudaStreamCreateWithFlags(&h->own_stream, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaMalloc(&h->d_batch, sizeof(SlabBatch)) != cudaSuccess ||
      cudaMalloc(&h->d_res, sizeof(IoStatus)) != cudaSuccess ||
      h->ensure_req_cap(64u) != 0) {
    (void)mflashkv_bridge_close(h);
    return nullptr;
  }

  h->stats.block_count = h->link.remote.nvme.block_count;
  h->stats.depth = h->link.remote.nvme.depth;
  h->stats.chunk_blocks = h->chunk_blocks;
  return h;
}

int mflashkv_bridge_close(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return 0;
  (void)cudaSetDevice(h->gpu);
  if (h->own_stream) {
    (void)cudaStreamSynchronize(h->own_stream);
    (void)cudaStreamDestroy(h->own_stream);
    h->own_stream = nullptr;
  }
  h->free_gather();
  h->cache.release();
  if (h->d_stage) cudaFree(h->d_stage);
  if (h->h_stage) cudaFreeHost(h->h_stage);
  if (h->d_reqs) cudaFree(h->d_reqs);
  if (h->d_batch) cudaFree(h->d_batch);
  if (h->d_res) cudaFree(h->d_res);
  const int rc = close_link(&h->link);
  delete h;
  return rc;
}

int mflashkv_bridge_read_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                   const uint32_t* block_counts,
                                   const uint64_t* gpu_ptrs, uint32_t num_slabs,
                                   void* cuda_stream, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, cuda_stream,
                        Operation::Read, false, sync != 0);
}

int mflashkv_bridge_sync_stream(void* handle, void* cuda_stream) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return -EINVAL;
  if (!h->async_pending) return 0;
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  cudaStream_t stream =
      cuda_stream ? reinterpret_cast<cudaStream_t>(cuda_stream) : h->own_stream;
  IoStatus h_res{};
  if (cudaMemcpyAsync(&h_res, h->d_res, sizeof(IoStatus),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    return -EIO;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -EIO;
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - h->async_t0)
          .count());
  if (h->async_op == Operation::Read)
    h->stats.total_read_ns += elapsed_ns;
  else
    h->stats.total_write_ns += elapsed_ns;
  h->async_pending = false;
  if (h_res.code != IoCode::Success) {
    std::fprintf(
        stderr, "mflashkv_bridge: async slab I/O failed code=%u sct=%u sc=%u\n",
        static_cast<unsigned>(h_res.code), h_res.nvme_sct, h_res.nvme_sc);
    return -EIO;
  }
  return 0;
}

int mflashkv_bridge_write_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                    const uint32_t* block_counts,
                                    const uint64_t* gpu_ptrs,
                                    uint32_t num_slabs, void* cuda_stream,
                                    int fua, int sync) {
  return run_slabs_impl(static_cast<BridgeHandle*>(handle), first_blocks,
                        block_counts, gpu_ptrs, num_slabs, cuda_stream,
                        Operation::Write, fua != 0, sync != 0);
}

int mflashkv_bridge_read_host(void* handle, uint64_t first_block,
                              uint32_t block_count, void* host_dst) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_dst) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  uint8_t* dst = static_cast<uint8_t*>(host_dst);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Read, false, true);
    if (rc) return rc;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    if (cudaMemcpyAsync(h->h_stage, h->d_stage, bytes, cudaMemcpyDeviceToHost,
                        h->own_stream) != cudaSuccess ||
        cudaStreamSynchronize(h->own_stream) != cudaSuccess)
      return -EIO;
    std::memcpy(dst + static_cast<size_t>(done) * kBlockBytes, h->h_stage,
                bytes);
    done += n;
  }
  return 0;
}

int mflashkv_bridge_write_host(void* handle, uint64_t first_block,
                               uint32_t block_count, const void* host_src,
                               int fua) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !block_count || !host_src) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
  constexpr uint32_t kMaxStageBlocks = 1024u;  // 4 MiB VRAM cap per queue
  const uint32_t stage_blocks =
      block_count < kMaxStageBlocks ? block_count : kMaxStageBlocks;
  if (int rc = h->ensure_stage(static_cast<size_t>(stage_blocks) * kBlockBytes))
    return rc;
  const uint64_t gpu_ptr =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h->d_stage));
  const uint8_t* src = static_cast<const uint8_t*>(host_src);
  uint32_t done = 0;
  while (done < block_count) {
    const uint32_t n = (block_count - done) < kMaxStageBlocks
                           ? (block_count - done)
                           : kMaxStageBlocks;
    const size_t bytes = static_cast<size_t>(n) * kBlockBytes;
    std::memcpy(h->h_stage, src + static_cast<size_t>(done) * kBlockBytes,
                bytes);
    if (cudaMemcpyAsync(h->d_stage, h->h_stage, bytes, cudaMemcpyHostToDevice,
                        h->own_stream) != cudaSuccess)
      return -EIO;
    const uint64_t lba = first_block + done;
    const int rc = run_slabs_impl(h, &lba, &n, &gpu_ptr, 1u, h->own_stream,
                                  Operation::Write, fua != 0, true);
    if (rc) return rc;
    done += n;
  }
  return 0;
}

int mflashkv_bridge_get_stats(void* handle, MFlashKVStats* out) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !out) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  *out = h->stats;
  return 0;
}

void mflashkv_bridge_reset_stats(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return;
  const uint64_t blocks = h->stats.block_count;
  const uint32_t depth = h->stats.depth;
  const uint32_t chunk = h->stats.chunk_blocks;
  std::memset(&h->stats, 0, sizeof(h->stats));
  h->stats.block_count = blocks;
  h->stats.depth = depth;
  h->stats.chunk_blocks = chunk;
}

int mflashkv_bridge_configure_block_cache(void* handle, uint64_t cache_mib) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  const int rc = h->cache.configure(cache_mib);
  if (rc) return rc;
  h->gather_stats.cache_slots = h->cache.num_sets * 2ULL;
  h->gather_stats.cache_filled = 0;
  return 0;
}

int mflashkv_bridge_gather_rows(void* handle, const int64_t* row_ids,
                                uint32_t num_rows, uint32_t row_bytes,
                                uint32_t rows_per_block, uint64_t base_lba,
                                uint8_t* out_rows) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !row_bytes || !rows_per_block ||
      row_bytes * rows_per_block > kBlockBytes)
    return -EINVAL;
  if (num_rows == 0) return 0;
  if (!row_ids || !out_rows) return -EINVAL;

  std::lock_guard<std::mutex> lock(h->mu);
  const auto t_start = std::chrono::steady_clock::now();

  h->miss_scratch.clear();
  if (h->miss_scratch.capacity() < num_rows) h->miss_scratch.reserve(num_rows);

  uint64_t hits = 0;
  const bool use_cache = h->cache.enabled();
  const uint64_t max_lba = h->link.remote.nvme.block_count;

  for (uint32_t i = 0; i < num_rows; ++i) {
    const int64_t rid = row_ids[i];
    if (rid < 0) return -EINVAL;
    const uint64_t u_rid = static_cast<uint64_t>(rid);
    const uint64_t lba = base_lba + (u_rid / rows_per_block);
    if (lba >= max_lba) return -ERANGE;
    const uint16_t byte_off =
        static_cast<uint16_t>((u_rid % rows_per_block) * row_bytes);
    if (use_cache) {
      if (const uint8_t* blk = h->cache.lookup(lba)) {
        std::memcpy(out_rows + static_cast<size_t>(i) * row_bytes,
                    blk + byte_off, row_bytes);
        ++hits;
        continue;
      }
    }
    h->miss_scratch.push_back(MissEntry{lba, i, byte_off, 0});
  }

  const uint32_t num_misses = static_cast<uint32_t>(h->miss_scratch.size());
  uint64_t nvme_blocks = 0;
  uint64_t nvme_ns = 0;

  if (num_misses > 0) {
    if (cudaSetDevice(h->gpu) != cudaSuccess) return -EIO;
    if (int rc = h->ensure_gather_ready()) return rc;

    if (num_misses > 1) {
      std::sort(
          h->miss_scratch.begin(), h->miss_scratch.end(),
          [](const MissEntry& a, const MissEntry& b) { return a.lba < b.lba; });
    }

    h->unique_lba_scratch.clear();
    h->unique_first_miss_scratch.clear();
    for (uint32_t m = 0; m < num_misses; ++m) {
      if (m == 0 || h->miss_scratch[m].lba != h->miss_scratch[m - 1].lba) {
        h->unique_lba_scratch.push_back(h->miss_scratch[m].lba);
        h->unique_first_miss_scratch.push_back(m);
      }
    }
    h->unique_first_miss_scratch.push_back(num_misses);

    const uint32_t num_unique =
        static_cast<uint32_t>(h->unique_lba_scratch.size());
    nvme_blocks = num_unique;

    for (uint32_t chunk_start = 0; chunk_start < num_unique;
         chunk_start += kGatherMaxBlocks) {
      const uint32_t chunk_n =
          std::min(kGatherMaxBlocks, num_unique - chunk_start);
      for (uint32_t j = 0; j < chunk_n; ++j) {
        h->h_io_reqs[j] = {
            h->unique_lba_scratch[chunk_start + j],
            h->d_io_stage + static_cast<size_t>(j) * kBlockBytes,
            0u,
        };
      }

      const auto t_nv0 = std::chrono::steady_clock::now();
      if (cudaMemcpyAsync(h->d_io_reqs, h->h_io_reqs,
                          chunk_n * sizeof(IoRequest), cudaMemcpyHostToDevice,
                          h->own_stream) != cudaSuccess ||
          cudaMemcpyAsync(h->d_io_count, &chunk_n, sizeof(uint32_t),
                          cudaMemcpyHostToDevice,
                          h->own_stream) != cudaSuccess) {
        return -EIO;
      }
      if (int rc =
              submit_batches(h->d_io_batch, 1u, h->own_stream, Operation::Read))
        return rc;
      if (int rc = finish_batches(h->d_io_batch, 1u, h->own_stream,
                                  ReadPolicy::Pipelined))
        return rc;
      if (cudaMemcpyAsync(h->h_io_res, h->d_io_res, chunk_n * sizeof(IoStatus),
                          cudaMemcpyDeviceToHost,
                          h->own_stream) != cudaSuccess ||
          cudaStreamSynchronize(h->own_stream) != cudaSuccess) {
        return -EIO;
      }
      const auto t_nv1 = std::chrono::steady_clock::now();
      nvme_ns += static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t_nv1 - t_nv0)
              .count());

      for (uint32_t j = 0; j < chunk_n; ++j) {
        if (h->h_io_res[j].code != IoCode::Success) {
          std::fprintf(
              stderr,
              "mflashkv_bridge_gather_rows: NVMe read failed lba=%llu code=%u "
              "sct=%u sc=%u\n",
              static_cast<unsigned long long>(
                  h->unique_lba_scratch[chunk_start + j]),
              static_cast<unsigned>(h->h_io_res[j].code),
              h->h_io_res[j].nvme_sct, h->h_io_res[j].nvme_sc);
          return -EIO;
        }
        const uint8_t* blk =
            h->h_io_stage + static_cast<size_t>(j) * kBlockBytes;
        if (use_cache)
          h->cache.insert(h->unique_lba_scratch[chunk_start + j], blk);
        const uint32_t m_begin = h->unique_first_miss_scratch[chunk_start + j];
        const uint32_t m_end =
            h->unique_first_miss_scratch[chunk_start + j + 1];
        for (uint32_t m = m_begin; m < m_end; ++m) {
          const MissEntry& e = h->miss_scratch[m];
          std::memcpy(out_rows + static_cast<size_t>(e.out_index) * row_bytes,
                      blk + e.byte_off, row_bytes);
        }
      }
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  h->gather_stats.calls += 1;
  h->gather_stats.rows_requested += num_rows;
  h->gather_stats.cache_hits += hits;
  h->gather_stats.cache_misses += num_misses;
  h->gather_stats.nvme_blocks_read += nvme_blocks;
  h->gather_stats.total_gather_ns += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start)
          .count());
  h->gather_stats.total_nvme_ns += nvme_ns;
  h->gather_stats.cache_slots = h->cache.num_sets * 2ULL;
  h->gather_stats.cache_filled = h->cache.filled;
  h->stats.blocks_read += nvme_blocks;
  h->stats.bytes_read += nvme_blocks * kBlockBytes;
  h->stats.total_read_ns += nvme_ns;
  return 0;
}

int mflashkv_bridge_get_gather_stats(void* handle, MFlashKVGatherStats* out) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h || !out) return -EINVAL;
  std::lock_guard<std::mutex> lock(h->mu);
  *out = h->gather_stats;
  return 0;
}

void mflashkv_bridge_reset_gather_stats(void* handle) {
  auto* h = static_cast<BridgeHandle*>(handle);
  if (!h) return;
  std::lock_guard<std::mutex> lock(h->mu);
  const uint64_t slots = h->cache.num_sets * 2ULL;
  const uint64_t filled = h->cache.filled;
  std::memset(&h->gather_stats, 0, sizeof(h->gather_stats));
  h->gather_stats.cache_slots = slots;
  h->gather_stats.cache_filled = filled;
}

}  // extern "C"
