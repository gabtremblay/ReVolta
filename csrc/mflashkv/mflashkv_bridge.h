// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// C ABI bridge wrapping MFlashKV CUDA local NVMe transport
// (https://github.com/inscora-oss/MFlashKV-PLE-sm70, forked from
// MiniMax-AI/MFlashKV under MIT license).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MFlashKVStats {
  uint64_t blocks_read;
  uint64_t blocks_written;
  uint64_t bytes_read;
  uint64_t bytes_written;
  uint64_t batches_submitted;
  uint64_t total_read_ns;
  uint64_t total_write_ns;
  uint64_t block_count;
  uint32_t depth;
  uint32_t chunk_blocks;
} MFlashKVStats;

void* mflashkv_bridge_open(int gpu, uint32_t target_index, uint32_t qid,
                           const char* device_path, uint32_t chunk_blocks);
int mflashkv_bridge_close(void* handle);

int mflashkv_bridge_read_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                   const uint32_t* block_counts,
                                   const uint64_t* gpu_ptrs, uint32_t num_slabs,
                                   void* cuda_stream, int sync);

int mflashkv_bridge_sync_stream(void* handle, void* cuda_stream);

int mflashkv_bridge_write_slabs_gpu(void* handle, const uint64_t* first_blocks,
                                    const uint32_t* block_counts,
                                    const uint64_t* gpu_ptrs,
                                    uint32_t num_slabs, void* cuda_stream,
                                    int fua, int sync);

int mflashkv_bridge_read_host(void* handle, uint64_t first_block,
                              uint32_t block_count, void* host_dst);

int mflashkv_bridge_write_host(void* handle, uint64_t first_block,
                               uint32_t block_count, const void* host_src,
                               int fua);

int mflashkv_bridge_get_stats(void* handle, MFlashKVStats* out);
void mflashkv_bridge_reset_stats(void* handle);

typedef struct MFlashKVGatherStats {
  uint64_t calls;
  uint64_t rows_requested;
  uint64_t cache_hits;
  uint64_t cache_misses;
  uint64_t nvme_blocks_read;
  uint64_t total_gather_ns;
  uint64_t total_nvme_ns;
  uint64_t cache_slots;
  uint64_t cache_filled;
} MFlashKVGatherStats;

/* Configure an optional 2-way set-associative host-RAM 4 KiB block cache
 * (cache_mib == 0 disables caching and sends every miss to raw NVMe). */
int mflashkv_bridge_configure_block_cache(void* handle, uint64_t cache_mib);

/* Gather num_rows fixed-size rows packed rows_per_block per 4 KiB NVMe block
 * starting at base_lba directly into host buffer out_rows. */
int mflashkv_bridge_gather_rows(void* handle, const int64_t* row_ids,
                                uint32_t num_rows, uint32_t row_bytes,
                                uint32_t rows_per_block, uint64_t base_lba,
                                uint8_t* out_rows);

int mflashkv_bridge_get_gather_stats(void* handle, MFlashKVGatherStats* out);
void mflashkv_bridge_reset_gather_stats(void* handle);

#ifdef __cplusplus
}
#endif
