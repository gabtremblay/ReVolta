#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "mflash_moe_io.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <linux/fs.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <unordered_map>
#include <vector>

#ifdef MFLASH_ENABLE_CUDA_LOCAL
#include "mflashkv/cuda.hpp"
#endif

namespace {

constexpr uint32_t kMaxChunkBlocks = 256; // 1 MiB per NVMe/io_uring SQE
constexpr uint32_t kMaxChunkBytes = kMaxChunkBlocks * MFLASH_BLOCK_BYTES;

inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

struct InFlightOp {
    uint64_t tag;
    uint64_t submit_ns;
    size_t expected_bytes;
    uint32_t num_blocks;
};

} // namespace

struct mflash_io_handle {
    int fd = -1;
    uint32_t backend = MFLASH_BACKEND_POSIX;
    uint32_t queue_depth = 256;
    bool direct_io = false;
    bool ring_initialized = false;
    uint64_t total_blocks = 0;

    struct io_uring ring {};
    uint64_t next_op_id = 1;
    uint32_t unsubmitted_sqes = 0;

    std::unordered_map<uint64_t, InFlightOp> inflight;
    std::unordered_map<uint64_t, uint32_t> tag_pending;

    mflash_io_stats_t stats {};
};

static int drain_one_cqe(mflash_io_handle_t* h, bool wait_if_empty) {
    struct io_uring_cqe* cqe = nullptr;
    int rc = wait_if_empty ? io_uring_wait_cqe(&h->ring, &cqe)
                           : io_uring_peek_cqe(&h->ring, &cqe);
    if (rc == -EAGAIN || !cqe) {
        return 0;
    }
    if (rc < 0) {
        return rc;
    }

    const uint64_t op_id = io_uring_cqe_get_data64(cqe);
    const int res = cqe->res;
    io_uring_cqe_seen(&h->ring, cqe);

    auto it = h->inflight.find(op_id);
    if (it == h->inflight.end()) {
        return res < 0 ? res : 0;
    }

    const InFlightOp op = it->second;
    h->inflight.erase(it);

    auto tit = h->tag_pending.find(op.tag);
    if (tit != h->tag_pending.end()) {
        if (tit->second <= 1) {
            h->tag_pending.erase(tit);
        } else {
            tit->second -= 1;
        }
    }

    if (res < 0) {
        return res;
    }
    if (static_cast<size_t>(res) != op.expected_bytes) {
        return -EIO;
    }

    h->stats.blocks_read += op.num_blocks;
    h->stats.bytes_read += op.expected_bytes;
    return 1;
}

static int flush_ring_sqes(mflash_io_handle_t* h) {
    if (!h->ring_initialized || h->unsubmitted_sqes == 0) {
        return 0;
    }
    int rc = io_uring_submit(&h->ring);
    if (rc < 0) {
        return rc;
    }
    h->unsubmitted_sqes = 0;
    return 0;
}

static int enqueue_uring_read(mflash_io_handle_t* h,
                              uint64_t offset,
                              void* dst,
                              size_t bytes,
                              uint32_t num_blocks,
                              uint64_t tag) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&h->ring);
    while (!sqe) {
        int rc = flush_ring_sqes(h);
        if (rc < 0) return rc;
        rc = drain_one_cqe(h, true);
        if (rc < 0) return rc;
        sqe = io_uring_get_sqe(&h->ring);
    }

    const uint64_t op_id = h->next_op_id++;
    io_uring_prep_read(sqe, h->fd, dst, static_cast<unsigned>(bytes), offset);
    io_uring_sqe_set_data64(sqe, op_id);

    h->inflight[op_id] = InFlightOp{tag, monotonic_ns(), bytes, num_blocks};
    h->tag_pending[tag] += 1;
    h->unsubmitted_sqes += 1;
    h->stats.sqes_submitted += 1;
    h->stats.coalesced_runs += 1;
    return 0;
}

static int posix_read_chunked(mflash_io_handle_t* h,
                              uint64_t start_block,
                              uint32_t num_blocks,
                              void* dst_buf) {
    uint8_t* ptr = static_cast<uint8_t*>(dst_buf);
    uint64_t blk = start_block;
    uint32_t rem = num_blocks;
    const uint64_t t0 = monotonic_ns();

    while (rem > 0) {
        const uint32_t take = std::min(rem, kMaxChunkBlocks);
        const size_t bytes = static_cast<size_t>(take) * MFLASH_BLOCK_BYTES;
        const off_t off = static_cast<off_t>(blk * MFLASH_BLOCK_BYTES);

        size_t done = 0;
        while (done < bytes) {
            ssize_t n = pread(h->fd, ptr + done, bytes - done, off + static_cast<off_t>(done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return -errno;
            }
            if (n == 0) {
                return -EIO;
            }
            done += static_cast<size_t>(n);
        }
        h->stats.sqes_submitted += 1;
        h->stats.coalesced_runs += 1;
        h->stats.blocks_read += take;
        h->stats.bytes_read += bytes;

        ptr += bytes;
        blk += take;
        rem -= take;
    }
    h->stats.total_read_ns += (monotonic_ns() - t0);
    return 0;
}

extern "C" {

void* mflash_alloc_aligned(size_t bytes) {
    if (bytes == 0) bytes = MFLASH_BLOCK_BYTES;
    const size_t aligned = (bytes + MFLASH_BLOCK_BYTES - 1) & ~(size_t(MFLASH_BLOCK_BYTES) - 1);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, MFLASH_BLOCK_BYTES, aligned) != 0) {
        return nullptr;
    }
    memset(ptr, 0, aligned);
    return ptr;
}

void mflash_free_aligned(void* ptr) {
    free(ptr);
}

mflash_io_handle_t* mflash_open(const char* path,
                                uint32_t backend,
                                uint32_t queue_depth,
                                uint64_t create_size_bytes) {
    if (!path || !*path) {
        errno = EINVAL;
        return nullptr;
    }

    auto* h = new (std::nothrow) mflash_io_handle();
    if (!h) {
        errno = ENOMEM;
        return nullptr;
    }

    if (queue_depth < 16) queue_depth = 16;
    if (queue_depth > 2048) queue_depth = 2048;
    h->queue_depth = queue_depth;

    struct stat st {};
    const bool exists = (stat(path, &st) == 0);
    const bool is_block_dev = exists && S_ISBLK(st.st_mode);

    const bool want_direct =
        (backend == MFLASH_BACKEND_AUTO || backend == MFLASH_BACKEND_IO_URING_DIRECT);

    int flags = O_RDWR | O_CLOEXEC;
    if (!is_block_dev && create_size_bytes > 0) {
        flags |= O_CREAT;
    }

    if (want_direct) {
        h->fd = open(path, flags | O_DIRECT, 0644);
        if (h->fd >= 0) {
            h->direct_io = true;
        }
    }
    if (h->fd < 0) {
        // Fallback when filesystem does not support O_DIRECT (e.g. tmpfs)
        h->fd = open(path, flags, 0644);
        h->direct_io = false;
    }
    if (h->fd < 0) {
        int saved = errno;
        delete h;
        errno = saved;
        return nullptr;
    }

    if (is_block_dev) {
        uint64_t dev_bytes = 0;
        if (ioctl(h->fd, BLKGETSIZE64, &dev_bytes) == 0) {
            h->total_blocks = dev_bytes / MFLASH_BLOCK_BYTES;
        }
    } else {
        if (create_size_bytes > 0) {
            const uint64_t aligned_size =
                (create_size_bytes + MFLASH_BLOCK_BYTES - 1) & ~(uint64_t(MFLASH_BLOCK_BYTES) - 1);
            if (ftruncate(h->fd, static_cast<off_t>(aligned_size)) != 0) {
                int saved = errno;
                close(h->fd);
                delete h;
                errno = saved;
                return nullptr;
            }
            h->total_blocks = aligned_size / MFLASH_BLOCK_BYTES;
        } else if (fstat(h->fd, &st) == 0) {
            h->total_blocks = static_cast<uint64_t>(st.st_size) / MFLASH_BLOCK_BYTES;
        }
    }

    const bool want_uring =
        (backend == MFLASH_BACKEND_AUTO || backend == MFLASH_BACKEND_IO_URING_DIRECT);
    if (want_uring) {
        if (io_uring_queue_init(h->queue_depth, &h->ring, 0) == 0) {
            h->ring_initialized = true;
            h->backend = MFLASH_BACKEND_IO_URING_DIRECT;
        } else {
            h->ring_initialized = false;
            h->backend = MFLASH_BACKEND_POSIX;
        }
    } else {
        h->backend = MFLASH_BACKEND_POSIX;
    }

    h->stats.active_backend = h->backend;
    h->stats.direct_io = h->direct_io ? 1U : 0U;
    return h;
}

int mflash_close(mflash_io_handle_t* handle) {
    if (!handle) return 0;
    if (handle->ring_initialized) {
        mflash_wait_tag(handle, 0);
        io_uring_queue_exit(&handle->ring);
        handle->ring_initialized = false;
    }
    if (handle->fd >= 0) {
        close(handle->fd);
        handle->fd = -1;
    }
    delete handle;
    return 0;
}

const char* mflash_backend_name(const mflash_io_handle_t* handle) {
    if (!handle) return "none";
    switch (handle->backend) {
    case MFLASH_BACKEND_IO_URING_DIRECT:
        return handle->direct_io ? "io_uring_o_direct" : "io_uring_buffered";
    case MFLASH_BACKEND_MFLASHKV_LOCAL:
        return "mflashkv_local_cuda";
    case MFLASH_BACKEND_POSIX:
    default:
        return handle->direct_io ? "posix_o_direct" : "posix_buffered";
    }
}

int mflash_is_direct(const mflash_io_handle_t* handle) {
    return (handle && handle->direct_io) ? 1 : 0;
}

uint64_t mflash_total_blocks(const mflash_io_handle_t* handle) {
    return handle ? handle->total_blocks : 0;
}

int mflash_write_run(mflash_io_handle_t* handle,
                     uint64_t start_block,
                     uint32_t num_blocks,
                     const void* src_buf) {
    if (!handle || !src_buf || num_blocks == 0) return -EINVAL;
    if (handle->direct_io && (reinterpret_cast<uintptr_t>(src_buf) & (MFLASH_BLOCK_BYTES - 1)) != 0) {
        return -EINVAL;
    }

    const uint8_t* ptr = static_cast<const uint8_t*>(src_buf);
    uint64_t blk = start_block;
    uint32_t rem = num_blocks;
    const uint64_t t0 = monotonic_ns();

    while (rem > 0) {
        const uint32_t take = std::min(rem, kMaxChunkBlocks);
        const size_t bytes = static_cast<size_t>(take) * MFLASH_BLOCK_BYTES;
        const off_t off = static_cast<off_t>(blk * MFLASH_BLOCK_BYTES);

        size_t done = 0;
        while (done < bytes) {
            ssize_t n = pwrite(handle->fd, ptr + done, bytes - done, off + static_cast<off_t>(done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return -errno;
            }
            done += static_cast<size_t>(n);
        }
        handle->stats.blocks_written += take;
        handle->stats.bytes_written += bytes;

        ptr += bytes;
        blk += take;
        rem -= take;
    }

    handle->stats.total_write_ns += (monotonic_ns() - t0);
    if (start_block + num_blocks > handle->total_blocks) {
        handle->total_blocks = start_block + num_blocks;
    }
    return 0;
}

int mflash_submit_read_run(mflash_io_handle_t* handle,
                           uint64_t start_block,
                           uint32_t num_blocks,
                           void* dst_buf,
                           uint64_t tag) {
    if (!handle || !dst_buf || num_blocks == 0) return -EINVAL;
    if (handle->direct_io && (reinterpret_cast<uintptr_t>(dst_buf) & (MFLASH_BLOCK_BYTES - 1)) != 0) {
        return -EINVAL;
    }

    if (!handle->ring_initialized) {
        return posix_read_chunked(handle, start_block, num_blocks, dst_buf);
    }

    if (tag == 0) tag = 1;
    uint8_t* ptr = static_cast<uint8_t*>(dst_buf);
    uint64_t blk = start_block;
    uint32_t rem = num_blocks;

    while (rem > 0) {
        const uint32_t take = std::min(rem, kMaxChunkBlocks);
        const size_t bytes = static_cast<size_t>(take) * MFLASH_BLOCK_BYTES;
        const uint64_t offset = blk * MFLASH_BLOCK_BYTES;
        int rc = enqueue_uring_read(handle, offset, ptr, bytes, take, tag);
        if (rc < 0) return rc;

        ptr += bytes;
        blk += take;
        rem -= take;
    }
    return flush_ring_sqes(handle);
}

int mflash_submit_read_blocks(mflash_io_handle_t* handle,
                              const uint64_t* block_ids,
                              uint64_t* dst_addrs,
                              uint32_t num_blocks,
                              uint64_t tag) {
    if (!handle || !block_ids || !dst_addrs || num_blocks == 0) return -EINVAL;

    // Coalesce adjacent (block_id + 1, dst_addr + 4096) pairs into multi-block NVMe reads.
    uint32_t i = 0;
    while (i < num_blocks) {
        const uint64_t start_blk = block_ids[i];
        const uint64_t start_dst = dst_addrs[i];
        uint32_t run = 1;
        while (i + run < num_blocks && run < kMaxChunkBlocks &&
               block_ids[i + run] == start_blk + run &&
               dst_addrs[i + run] == start_dst + static_cast<uint64_t>(run) * MFLASH_BLOCK_BYTES) {
            ++run;
        }
        int rc = mflash_submit_read_run(
            handle, start_blk, run, reinterpret_cast<void*>(static_cast<uintptr_t>(start_dst)), tag);
        if (rc < 0) return rc;
        i += run;
    }
    return 0;
}

int mflash_wait_tag(mflash_io_handle_t* handle, uint64_t tag) {
    if (!handle) return -EINVAL;
    if (!handle->ring_initialized) return 0;

    int rc = flush_ring_sqes(handle);
    if (rc < 0) return rc;

    const uint64_t t0 = monotonic_ns();
    int first_error = 0;

    while (true) {
        if (tag == 0) {
            if (handle->inflight.empty()) break;
        } else {
            auto it = handle->tag_pending.find(tag);
            if (it == handle->tag_pending.end() || it->second == 0) break;
        }
        int drc = drain_one_cqe(handle, true);
        if (drc < 0 && first_error == 0) {
            first_error = drc;
        }
    }

    handle->stats.total_read_ns += (monotonic_ns() - t0);
    return first_error;
}

int mflash_read_run(mflash_io_handle_t* handle,
                    uint64_t start_block,
                    uint32_t num_blocks,
                    void* dst_buf) {
    if (!handle) return -EINVAL;
    const uint64_t tag = 0xFFFFFFFF00000001ULL;
    int rc = mflash_submit_read_run(handle, start_block, num_blocks, dst_buf, tag);
    if (rc < 0) return rc;
    return mflash_wait_tag(handle, tag);
}

int mflash_get_stats(const mflash_io_handle_t* handle, mflash_io_stats_t* out) {
    if (!handle || !out) return -EINVAL;
    *out = handle->stats;
    return 0;
}

void mflash_reset_stats(mflash_io_handle_t* handle) {
    if (!handle) return;
    const uint32_t b = handle->stats.active_backend;
    const uint32_t d = handle->stats.direct_io;
    memset(&handle->stats, 0, sizeof(handle->stats));
    handle->stats.active_backend = b;
    handle->stats.direct_io = d;
}

} // extern "C"
