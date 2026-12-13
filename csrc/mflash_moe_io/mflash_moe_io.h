#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MFLASH_BLOCK_BYTES 4096U

typedef enum mflash_backend_kind {
    MFLASH_BACKEND_AUTO = 0,
    MFLASH_BACKEND_IO_URING_DIRECT = 1,
    MFLASH_BACKEND_POSIX = 2,
    MFLASH_BACKEND_MFLASHKV_LOCAL = 3
} mflash_backend_kind_t;

typedef struct mflash_io_stats {
    uint64_t blocks_read;
    uint64_t blocks_written;
    uint64_t bytes_read;
    uint64_t bytes_written;
    uint64_t sqes_submitted;
    uint64_t coalesced_runs;
    uint64_t total_read_ns;
    uint64_t total_write_ns;
    uint32_t active_backend;
    uint32_t direct_io;
} mflash_io_stats_t;

typedef struct mflash_io_handle mflash_io_handle_t;

/*
 * Open a raw NVMe block device (e.g. /dev/nvme1n1 or /dev/nvme0n1p4) or a
 * preallocated flat file for 4 KiB-aligned block I/O.
 *
 * When create_size_bytes > 0 and path is a regular file, the file is created
 * or resized to a 4 KiB-aligned size.
 */
mflash_io_handle_t* mflash_open(const char* path,
                                uint32_t backend,
                                uint32_t queue_depth,
                                uint64_t create_size_bytes);

int mflash_close(mflash_io_handle_t* handle);
const char* mflash_backend_name(const mflash_io_handle_t* handle);
int mflash_is_direct(const mflash_io_handle_t* handle);
uint64_t mflash_total_blocks(const mflash_io_handle_t* handle);

void* mflash_alloc_aligned(size_t bytes);
void mflash_free_aligned(void* ptr);

/*
 * Write a contiguous run of 4 KiB blocks starting at start_block.
 * src_buf must be 4 KiB-aligned when O_DIRECT is active.
 */
int mflash_write_run(mflash_io_handle_t* handle,
                     uint64_t start_block,
                     uint32_t num_blocks,
                     const void* src_buf);

/*
 * Synchronously read a contiguous run of 4 KiB blocks into dst_buf.
 * Internally submits batched async io_uring SQEs (coalesced up to max_chunk_bytes).
 */
int mflash_read_run(mflash_io_handle_t* handle,
                    uint64_t start_block,
                    uint32_t num_blocks,
                    void* dst_buf);

/*
 * Submit an asynchronous read of a contiguous run of 4 KiB blocks under a
 * caller-supplied tag (> 0). Multiple runs can be submitted in-flight before
 * calling mflash_wait_all() or mflash_wait_tag().
 */
int mflash_submit_read_run(mflash_io_handle_t* handle,
                           uint64_t start_block,
                           uint32_t num_blocks,
                           void* dst_buf,
                           uint64_t tag);

/*
 * MFlashKV-compatible scattered 4 KiB block read batch:
 * submits reads for block_ids[i] -> dst_addrs[i] (each 4 KiB aligned).
 * Contiguous runs with contiguous destination addresses are automatically
 * coalesced into multi-block NVMe reads for high MoE weight throughput.
 */
int mflash_submit_read_blocks(mflash_io_handle_t* handle,
                              const uint64_t* block_ids,
                              uint64_t* dst_addrs,
                              uint32_t num_blocks,
                              uint64_t tag);

/*
 * Wait until all in-flight async reads submitted under `tag` complete.
 * If tag == 0, drains all pending completions.
 */
int mflash_wait_tag(mflash_io_handle_t* handle, uint64_t tag);

int mflash_get_stats(const mflash_io_handle_t* handle, mflash_io_stats_t* out);
void mflash_reset_stats(mflash_io_handle_t* handle);

#ifdef __cplusplus
}
#endif
