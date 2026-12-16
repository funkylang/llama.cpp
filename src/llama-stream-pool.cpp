#include "llama-stream-pool.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// A throwaway ggml context used only to wrap raw device-buffer regions as temp
// tensors for a single data-movement operation. no_alloc + tiny mem_size: we never
// own the tensor data (it points into externally-managed buffers via tensor_alloc).
struct temp_ctx {
    ggml_context * c;

    temp_ctx() {
        ggml_init_params p;
        p.mem_size   = 1 << 20;   // metadata headroom only
        p.mem_buffer = nullptr;   // malloc'd internally, released by ~temp_ctx
        p.no_alloc   = true;      // tensor data lives elsewhere
        c = ggml_init(p);
    }

    ~temp_ctx() {
        if (c) {
            ggml_free(c);
        }
    }

    temp_ctx(const temp_ctx &) = delete;
    temp_ctx & operator=(const temp_ctx &) = delete;
};

// wrap [addr, addr+n_bytes) of 'buffer' as a temp tensor bound to that buffer's backend.
// n_bytes must be 4-byte aligned (true for all KV regions: bytes_per_cell is row-aligned).
ggml_tensor * wrap_region(ggml_context * ctx, ggml_backend_buffer_t buffer, void * addr, uint64_t n_bytes) {
    const int64_t nelem = (int64_t)(n_bytes / 4);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nelem);
    ggml_set_name(t, "stream_pool_kv_tmp");
    const enum ggml_status st = ggml_backend_tensor_alloc(buffer, t, addr);
    GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    return t;
}

bool is_cpu_buft(ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_cpu_buffer_type();
}

uint64_t round_up(uint64_t v, uint64_t multiple) {
    return (v + multiple - 1) / multiple * multiple;
}

// Device-resident zero bank size. Chunks of this size keep every D2D clear transfer
// in the bandwidth-saturated regime while bounding the lazy per-device VRAM overhead.
static constexpr uint64_t ZERO_BANK_BYTES = 64u * 1024u * 1024u;

} // namespace

llama_stream_pool_buffer::llama_stream_pool_buffer(
        ggml_backend_buffer_type_t buft,
        const llama_stream_pool_config & config,
        const char * pool_name) :
    buft_(buft),
    config_(config),
    pool_name_(pool_name ? pool_name : "") {
}

llama_stream_pool_buffer::~llama_stream_pool_buffer() {
    release_retained_region();
    if (buffer_) {
        void * const base = base_;
        const uint64_t nbytes = bytes_allocated();
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), base, (unsigned long long)nbytes);
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }
    if (zero_buf_) {
        ggml_backend_buffer_free(zero_buf_);
        zero_buf_  = nullptr;
        zero_base_ = nullptr;
        zero_bytes_ = 0;
    }
    base_ = nullptr;
}

bool llama_stream_pool_buffer::ensure_zero_bank() {
    if (zero_buf_) {
        return true;
    }
    zero_buf_ = ggml_backend_buft_alloc_buffer(buft_, ZERO_BANK_BYTES);
    if (!zero_buf_) {
        LLAMA_LOG_ERROR("stream-pool-kv: failed to allocate %llu bytes zero bank on %s\n",
                        (unsigned long long)ZERO_BANK_BYTES, ggml_backend_buft_name(buft_));
        return false;
    }
    zero_base_  = ggml_backend_buffer_get_base(zero_buf_);
    zero_bytes_ = ZERO_BANK_BYTES;

    // One-time H2D fill: this is the ONLY host-to-device transfer the clear path ever
    // performs (amortized over every future clear on this device).
    temp_ctx ctx;
    ggml_tensor * t = wrap_region(ctx.c, zero_buf_, zero_base_, ZERO_BANK_BYTES);
    std::vector<float> zeros(ZERO_BANK_BYTES / 4, 0.0f);
    ggml_backend_tensor_set(t, zeros.data(), 0, ZERO_BANK_BYTES);
    return true;
}

bool llama_stream_pool_buffer::alloc(uint32_t cells) {
    if (cells == 0 || config_.bytes_per_cell == 0) {
        return false;
    }
    const uint64_t cells_aligned = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    const size_t   nbytes        = size_t(cells_aligned) * config_.bytes_per_cell;

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!buf) {
        return false;
    }

    buffer_          = buf;
    base_            = ggml_backend_buffer_get_base(buf);
    cells_allocated_ = (uint32_t)cells_aligned;
    cells_used_      = 0;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), base_, (unsigned long long)nbytes);
    return true;
}

bool llama_stream_pool_buffer::grow_to(uint32_t cells) {
    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    if (needed <= cells_allocated_) {
        return true;  // already fits
    }

    const uint64_t n_bytes_preserve = (uint64_t)cells_used_ * config_.bytes_per_cell;
    const size_t   new_nbytes       = size_t(needed) * config_.bytes_per_cell;

    // ---- Tier 1: allocate the larger buffer while the old one is still alive, then copy ----
    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
    if (new_buf) {
        void * const new_base = ggml_backend_buffer_get_base(new_buf);
        LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), new_base, (unsigned long long)new_nbytes);
        LLAMA_LOG_WARN("[KV-MOVE] %s device=%s: %p -> %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), base_, new_base,
                       (unsigned long long)new_nbytes);
        if (move_data(buffer_, base_, new_buf, new_base, n_bytes_preserve)) {
            void * const old_base = base_;
            const uint64_t old_bytes = bytes_allocated();
            LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                           pool_name_, ggml_backend_buft_name(buft_), old_base, (unsigned long long)old_bytes);
            ggml_backend_buffer_free(buffer_);
            buffer_          = new_buf;
            base_            = new_base;
            cells_allocated_ = (uint32_t)needed;
            return true;
        }
        // unexpected: copy failed even with both buffers live; fall through to Tier 2
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), new_base, (unsigned long long)new_nbytes);
        ggml_backend_buffer_free(new_buf);
    }

    // ---- Tier 2: evacuate used bytes to host RAM, free old, alloc new, copy back ----
    if (n_bytes_preserve == 0) {
        if (buffer_) {
            void * const old_base = base_;
            const uint64_t old_bytes = bytes_allocated();
            LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                           pool_name_, ggml_backend_buft_name(buft_), old_base, (unsigned long long)old_bytes);
            ggml_backend_buffer_free(buffer_);
        }
        buffer_ = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
        if (!buffer_) {
            return false;
        }
        base_            = ggml_backend_buffer_get_base(buffer_);
        cells_allocated_ = (uint32_t)needed;
        cells_used_      = 0;
        LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), base_, (unsigned long long)new_nbytes);
        return true;
    }

    std::vector<uint8_t> host_staging(n_bytes_preserve);
    if (!read_back(base_, host_staging.data(), n_bytes_preserve)) {
        return false;
    }

    {
        void * const old_base = base_;
        const uint64_t old_bytes = bytes_allocated();
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), old_base, (unsigned long long)old_bytes);
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
        base_   = nullptr;
    }

    buffer_ = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
    if (!buffer_) {
        // OOM even after freeing the old region. Data survives in host_staging but this
        // object is now empty; report failure so the caller can react.
        cells_allocated_ = 0;
        return false;
    }

    base_            = ggml_backend_buffer_get_base(buffer_);
    cells_allocated_ = (uint32_t)needed;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), base_, (unsigned long long)new_nbytes);
    if (!write_back(host_staging.data(), base_, n_bytes_preserve)) {
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), base_, (unsigned long long)new_nbytes);
        ggml_backend_buffer_free(buffer_);
        buffer_          = nullptr;
        base_            = nullptr;
        cells_allocated_ = 0;
        return false;
    }

    return true;
}

// Copy n_bytes from (src_buf, src_base) to (dst_buf, dst_base).
// CPU: direct memcpy. GPU: wrap both regions as temp tensors and tensor_copy.
bool llama_stream_pool_buffer::move_data(
        ggml_backend_buffer_t src_buf, void * src_base,
        ggml_backend_buffer_t dst_buf, void * dst_base,
        uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    GGML_ASSERT(src_base && dst_base);

    if (is_cpu_buft(buft_)) {
        std::memcpy(dst_base, src_base, n_bytes);
        return true;
    }

    temp_ctx ctx;
    ggml_tensor * src_t = wrap_region(ctx.c, src_buf, src_base, n_bytes);
    ggml_tensor * dst_t = wrap_region(ctx.c, dst_buf, dst_base, n_bytes);
    ggml_backend_tensor_copy(src_t, dst_t);
    return true;
}

bool llama_stream_pool_buffer::read_back(void * dev_base, uint8_t * host, uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    if (is_cpu_buft(buft_)) {
        std::memcpy(host, dev_base, n_bytes);
        return true;
    }
    temp_ctx ctx;
    ggml_tensor * t = wrap_region(ctx.c, buffer_, dev_base, n_bytes);
    ggml_backend_tensor_get(t, host, 0, n_bytes);
    return true;
}

bool llama_stream_pool_buffer::write_back(const uint8_t * host, void * dev_base, uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    if (is_cpu_buft(buft_)) {
        std::memcpy(dev_base, host, n_bytes);
        return true;
    }
    temp_ctx ctx;
    ggml_tensor * t = wrap_region(ctx.c, buffer_, dev_base, n_bytes);
    ggml_backend_tensor_set(t, host, 0, n_bytes);
    return true;
}

// Copy n_bytes from (src_buf, src_base) to (dst_buf, dst_base).
// CPU: memcpy. GPU: wrap both regions as temp tensors bound to their buffers and tensor_copy.
bool llama_stream_pool_buffer::copy_range(
        ggml_backend_buffer_t dst_buf, void * dst_base,
        ggml_backend_buffer_t src_buf, const void * src_base, uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    GGML_ASSERT(dst_base && src_base);

    if (is_cpu_buft(buft_)) {
        std::memcpy(dst_base, src_base, n_bytes);
        return true;
    }

    temp_ctx ctx;
    ggml_tensor * dst_t = wrap_region(ctx.c, dst_buf, dst_base, n_bytes);
    ggml_tensor * src_t = wrap_region(ctx.c, src_buf, const_cast<void *>(src_base), n_bytes);
    ggml_backend_tensor_copy(src_t, dst_t);
    return true;
}

// Zero n_bytes at addr within buf. CPU: memset. GPU: chunked D2D copies from the
// device-resident zero bank — pure VRAM bandwidth, no host staging in the hot path.
bool llama_stream_pool_buffer::clear_range(ggml_backend_buffer_t buf, void * addr, uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    GGML_ASSERT(addr);

    if (is_cpu_buft(buft_)) {
        std::memset(addr, 0, n_bytes);
        return true;
    }

    if (!ensure_zero_bank()) {
        return false;
    }

    temp_ctx ctx;
    char * dst = static_cast<char *>(addr);
    const char * const src = static_cast<const char *>(zero_base_);
    uint64_t remaining = n_bytes;
    while (remaining > 0) {
        const uint64_t chunk = std::min(remaining, zero_bytes_);
        ggml_tensor * dst_t = wrap_region(ctx.c, buf, dst, chunk);
        ggml_tensor * src_t = wrap_region(ctx.c, zero_buf_, const_cast<char *>(src), chunk);
        ggml_backend_tensor_copy(src_t, dst_t);
        dst       += chunk;
        remaining -= chunk;
    }
    return true;
}

bool llama_stream_pool_buffer::grow_staged(uint32_t cells) {
    if (staged_buf_) {
        return true;  // already have a pending stage
    }
    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    if (needed <= cells_allocated_) {
        return true;  // already large enough — nothing to stage; caller checks has_staged()
    }
    const size_t nbytes = size_t(needed) * config_.bytes_per_cell;

    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!new_buf) {
        return false;
    }
    staged_buf_   = new_buf;
    staged_base_  = ggml_backend_buffer_get_base(new_buf);
    staged_cells_ = (uint32_t)needed;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), staged_base_, (unsigned long long)nbytes);
    return true;
}

bool llama_stream_pool_buffer::stage_resize(uint32_t cells) {
    if (staged_buf_) {
        return true;  // already have a pending stage
    }
    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    if (needed == cells_allocated_) {
        return true;  // exact match — nothing to stage; caller checks has_staged()
    }
    const size_t nbytes = size_t(needed) * config_.bytes_per_cell;
    LLAMA_LOG_WARN("[KV-STAGE-RESIZE] %s device=%s: staging %llu bytes (cells %u -> %llu)\n",
                   pool_name_, ggml_backend_buft_name(buft_),
                   (unsigned long long)nbytes, cells_allocated_, (unsigned long long)needed);

    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!new_buf) {
        LLAMA_LOG_ERROR("[KV-STAGE-RESIZE-FAIL] device=%s: FAILED to alloc %llu bytes\n",
                        ggml_backend_buft_name(buft_), (unsigned long long)nbytes);
        return false;
    }
    staged_buf_   = new_buf;
    staged_base_  = ggml_backend_buffer_get_base(new_buf);
    staged_cells_ = (uint32_t)needed;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), staged_base_, (unsigned long long)nbytes);
    return true;
}

// Tier-2 detour step (per-buffer-ram-detour-concept.txt D8): the caller has evacuated this
// device's live data to host; free the old region and stage a replacement — it fits now that
// the old is gone. The buffer then flows through the normal staged machinery; the caller
// restores the data with restore_staged() instead of D2D copy ops.
bool llama_stream_pool_buffer::detour_stage(uint32_t cells) {
    if (staged_buf_) {
        return true;  // already have a pending stage
    }
    if (buffer_ == nullptr || cells_allocated_ == 0) {
        return false; // nothing live to detour from
    }

    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    const size_t   nbytes = size_t(needed) * config_.bytes_per_cell;

    // Free the old region NOW: its live bytes are in the caller's host staging. This is the
    // whole point of the detour — the replacement allocation below has the device to itself.
    {
        void * const old_base = base_;
        const uint64_t old_bytes = bytes_allocated();
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes) [detour]\n",
                       pool_name_, ggml_backend_buft_name(buft_), old_base, (unsigned long long)old_bytes);
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
        base_   = nullptr;
    }

    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!new_buf) {
        // Even the post-evacuation allocation failed (fragmentation / driver trouble): the
        // object is now EMPTY — the caller must abort the resize and drop the stream. The
        // evacuated data belongs to the caller's staging and dies with it; the conversation
        // re-prefills cold on its next activation (progress > warmth).
        LLAMA_LOG_ERROR("[KV-STAGE-RESIZE-FAIL] %s device=%s: detour alloc of %llu bytes FAILED after freeing the old region\n",
                        pool_name_, ggml_backend_buft_name(buft_), (unsigned long long)nbytes);
        cells_allocated_ = 0;
        return false;
    }

    staged_buf_   = new_buf;
    staged_base_  = ggml_backend_buffer_get_base(new_buf);
    staged_cells_ = (uint32_t)needed;
    detoured_     = true;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes) [detour]\n",
                   pool_name_, ggml_backend_buft_name(buft_), staged_base_, (unsigned long long)nbytes);
    return true;
}

// Detour evacuation read: n_bytes at dev_base (inside the LIVE region) into host memory.
bool llama_stream_pool_buffer::evacuate(void * dev_base, uint8_t * host, uint64_t n_bytes) {
    return read_back(dev_base, host, n_bytes);
}

// Rollback after a FAILED detour: the old region was freed and the replacement could not be
// staged or filled. Re-allocate a region of 'cells' (the pre-detour size — it fit moments ago)
// and make it live again; the caller writes its host staging back into it, restoring the exact
// pre-detour state so the tensors' old pointers become valid once more. Returns the new base
// (never null in practice; null only if even this re-allocation fails — a true contract
// violation, the caller must report and abort: the data exists only in its staging).
void * llama_stream_pool_buffer::detour_rollback(uint32_t cells) {
    // Drop any pending stage first (the failed detour may have left one).
    if (staged_buf_) {
        grow_staged_abort();
    }
    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    const size_t   nbytes = size_t(needed) * config_.bytes_per_cell;

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!buf) {
        LLAMA_LOG_ERROR("[KV-ROLLBACK-FAIL] %s device=%s: re-allocation of %llu bytes FAILED — pool is unrecoverable\n",
                        pool_name_, ggml_backend_buft_name(buft_), (unsigned long long)nbytes);
        return nullptr;
    }
    buffer_          = buf;
    base_            = ggml_backend_buffer_get_base(buf);
    cells_allocated_ = (uint32_t)needed;
    detoured_        = false;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes) [detour rollback]\n",
                   pool_name_, ggml_backend_buft_name(buft_), base_, (unsigned long long)nbytes);
    return base_;
}

// Detour restoration write: one contiguous host block arranged in the NEW layout into the
// pending staged region. Binds to the staged handle — buffer_ is null until commit.
bool llama_stream_pool_buffer::restore_staged(const uint8_t * host, void * dev_base, uint64_t n_bytes) {
    if (n_bytes == 0) {
        return true;
    }
    if (!staged_buf_) {
        return false; // nothing staged to restore into
    }
    if (is_cpu_buft(buft_)) {
        std::memcpy(dev_base, host, n_bytes);
        return true;
    }
    temp_ctx ctx;
    ggml_tensor * t = wrap_region(ctx.c, staged_buf_, dev_base, n_bytes);
    ggml_backend_tensor_set(t, host, 0, n_bytes);
    return true;
}

bool llama_stream_pool_buffer::move_staged() {
    if (staged_buf_) {
        return true;  // already have a pending stage
    }
    if (buffer_ == nullptr || cells_allocated_ == 0) {
        return false;  // nothing live to move yet
    }
    const size_t nbytes = bytes_allocated();

    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, nbytes);
    if (!new_buf) {
        return false;
    }
    staged_buf_   = new_buf;
    staged_base_  = ggml_backend_buffer_get_base(new_buf);
    staged_cells_ = cells_allocated_;
    LLAMA_LOG_WARN("[KV-ALLOCATED] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), staged_base_, (unsigned long long)nbytes);
    return true;
}

bool llama_stream_pool_buffer::grow_staged_commit() {
    if (!staged_buf_) {
        return false;
    }
    if (buffer_) {
        // Normal path: the old region stayed alive until commit and is freed now.
        void * const old_base = base_;
        const uint64_t old_bytes = bytes_allocated();
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), old_base, (unsigned long long)old_bytes);
        ggml_backend_buffer_free(buffer_);
    }
    // Detoured path (detour_stage): the old region was already freed before the replacement
    // was allocated; nothing to free here — the host-restored staged buffer simply becomes live.
    buffer_          = staged_buf_;
    base_            = staged_base_;
    cells_allocated_ = staged_cells_;
    staged_buf_      = nullptr;
    staged_base_     = nullptr;
    staged_cells_    = 0;
    return true;
}

bool llama_stream_pool_buffer::grow_staged_commit_retain() {
    if (!staged_buf_) {
        return false;
    }
    // keep the old region alive so a later step can zero it (canary: any stale pointer that
    // still targets it will read zeros); free a previously retained one first (one move at a time)
    release_retained_region();

    void * const old_base = base_;
    const uint64_t new_bytes = size_t(staged_cells_) * config_.bytes_per_cell;
    LLAMA_LOG_WARN("[KV-MOVE] %s device=%s: %p -> %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), old_base, staged_base_, (unsigned long long)new_bytes);

    retained_buf_   = buffer_;
    retained_base_  = base_;
    retained_bytes_ = bytes_allocated();

    buffer_          = staged_buf_;
    base_            = staged_base_;
    cells_allocated_ = staged_cells_;
    staged_buf_      = nullptr;
    staged_base_     = nullptr;
    staged_cells_    = 0;
    return true;
}

bool llama_stream_pool_buffer::clear_retained_region() {
    if (!retained_buf_ || retained_bytes_ == 0) {
        return true;  // nothing retained
    }
    return clear_range(retained_buf_, retained_base_, retained_bytes_);
}

void llama_stream_pool_buffer::release_retained_region() {
    if (retained_buf_) {
        void * const base = retained_base_;
        const uint64_t nbytes = retained_bytes_;
        LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                       pool_name_, ggml_backend_buft_name(buft_), base, (unsigned long long)nbytes);
        ggml_backend_buffer_free(retained_buf_);
        retained_buf_   = nullptr;
        retained_base_  = nullptr;
        retained_bytes_ = 0;
    }
}

void llama_stream_pool_buffer::grow_staged_abort() {
    if (!staged_buf_) {
        return;
    }
    void * const base = staged_base_;
    const uint64_t nbytes = size_t(staged_cells_) * config_.bytes_per_cell;
    LLAMA_LOG_WARN("[KV-FREE] %s device=%s: %p (%llu bytes)\n",
                   pool_name_, ggml_backend_buft_name(buft_), base, (unsigned long long)nbytes);
    ggml_backend_buffer_free(staged_buf_);
    staged_buf_   = nullptr;
    staged_base_  = nullptr;
    staged_cells_ = 0;
}

// ============================================================================
// Multi-device KV allocator implementation
// ============================================================================

llama_stream_pool_allocator::llama_stream_pool_allocator(
    const std::map<ggml_backend_buffer_type_t, llama_stream_pool_device_config> & device_configs) {
    
    for (const auto & [buft, config] : device_configs) {
        devices_[buft] = { buft, config, nullptr };
    }
}

llama_stream_pool_allocator::~llama_stream_pool_allocator() {
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer) {
            delete dev_state.buffer;
            dev_state.buffer = nullptr;
        }
    }
}

bool llama_stream_pool_allocator::alloc_initial() {
    LLAMA_LOG_WARN( "stream-pool-kv: allocating initial KV regions for %zu device(s):\n", devices_.size());
    size_t total_bytes = 0;
    
    for (auto & [buft, dev_state] : devices_) {
        if (!dev_state.buffer) {
            // Create a buffer instance with the device-specific config
            llama_stream_pool_config kv_cfg;
            kv_cfg.bytes_per_cell = dev_state.config.bytes_per_cell;
            
            dev_state.buffer = new llama_stream_pool_buffer(buft, kv_cfg, name_);
            
            // Allocate initial region based on config's initial_cells
            if (!dev_state.buffer->alloc(dev_state.config.initial_cells)) {
                LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to allocate initial region for device %s\n", 
                       ggml_backend_buft_name(buft));
                return false;
            }
            
            total_bytes += dev_state.buffer->bytes_allocated();
        }
    }
    
    LLAMA_LOG_WARN( "stream-pool-kv: total allocation for this allocator: %.2f MiB\n",
           (double)total_bytes / (1024.0 * 1024.0));
    return true;
}

bool llama_stream_pool_allocator::ensure_cells(uint32_t cells) {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->grow_to(cells)) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to grow device %s buffer to %u cells\n", 
                   ggml_backend_buft_name(buft), cells);
            all_ok = false;
        }
    }
    return all_ok;
}

ggml_backend_buffer_t llama_stream_pool_allocator::get_buffer(ggml_backend_buffer_type_t buft) {
    auto it = devices_.find(buft);
    if (it == devices_.end()) {
        // A miss means the caller's memory falls back to internal allocation, which the
        // pool's resize/verify cannot cover - name what was wanted vs what the pool holds.
        std::string have;
        for (const auto & [kbuft, dstate] : devices_) {
            if (!have.empty()) {
                have += ", ";
            }
            have += ggml_backend_buft_name(kbuft);
        }
        LLAMA_LOG_WARN("stream-pool-kv: get_buffer MISS: wanted %s, pool has [%s]\n",
                       buft ? ggml_backend_buft_name(buft) : "(null)", have.c_str());
        return nullptr; // Unknown device type
    }

    auto & dev_state = it->second;

    // If buffer not yet allocated, allocate initial region
    if (!dev_state.buffer) {
        llama_stream_pool_config kv_cfg;
        kv_cfg.bytes_per_cell = dev_state.config.bytes_per_cell;
        
        dev_state.buffer = new llama_stream_pool_buffer(buft, kv_cfg, name_);
        
        if (!dev_state.buffer->alloc(dev_state.config.initial_cells)) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to allocate initial region for device %s\n", 
                   ggml_backend_buft_name(buft));
            return nullptr;
        }
    }

    return dev_state.buffer->buffer(); // Access the internal buffer via public method
}

bool llama_stream_pool_allocator::has_device(ggml_backend_buffer_type_t buft) const {
    return devices_.find(buft) != devices_.end();
}

size_t llama_stream_pool_allocator::total_bytes() const {
    size_t total = 0;
    for (const auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer) {
            total += dev_state.buffer->bytes_allocated();
        }
    }
    return total;
}

uint32_t llama_stream_pool_allocator::cells_allocated() const {
    uint32_t min_cells = 0xFFFFFFFF; // Start with max to find minimum
    
    for (const auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer) {
            uint32_t cur_cells = dev_state.buffer->cells_allocated();
            if (cur_cells < min_cells) {
                min_cells = cur_cells;
            }
        }
    }
    
    return (min_cells == 0xFFFFFFFF) ? 0 : min_cells; // Return 0 if no buffers allocated
}

bool llama_stream_pool_allocator::stage_grow(uint32_t cells) {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->grow_staged(cells)) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to stage grow device %s to %u cells\n",
                   ggml_backend_buft_name(buft), cells);
            all_ok = false;
        }
    }
    return all_ok;
}

bool llama_stream_pool_allocator::stage_resize(uint32_t cells) {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->stage_resize(cells)) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to stage resize device %s to %u cells\n",
                   ggml_backend_buft_name(buft), cells);
            all_ok = false;
        }
    }
    if (!all_ok) {
        // All-or-nothing staging: drop the buffers that did stage successfully,
        // otherwise they stay allocated (never committed, never released) and each
        // failed grow leaks its per-device share.
        LLAMA_LOG_WARN("stream-pool-kv: staging resize to %u cells failed on at least one device — aborting staged buffers\n", cells);
        stage_abort();
    }
    return all_ok;
}

// Per-device staging (per-buffer-ram-detour-concept.txt D8): devices that fit keep their
// staged buffer; devices that do not are reported in 'failed' and left untouched. Nothing is
// freed here — the caller either detours the failed devices or calls stage_abort() itself.
bool llama_stream_pool_allocator::stage_resize_partial(uint32_t cells, std::vector<ggml_backend_buffer_type_t> & failed) {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->stage_resize(cells)) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to stage resize device %s to %u cells\n",
                   ggml_backend_buft_name(buft), cells);
            failed.push_back(buft);
            all_ok = false;
        }
    }
    return all_ok;
}

bool llama_stream_pool_allocator::stage_move() {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->move_staged()) {
            LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to stage same-size move on device %s\n",
                   ggml_backend_buft_name(buft));
            all_ok = false;
        }
    }
    return all_ok;
}

bool llama_stream_pool_allocator::has_staged(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer && it->second.buffer->has_staged());
}

void * llama_stream_pool_allocator::base_old(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->base_old() : nullptr;
}

void * llama_stream_pool_allocator::base_new(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->base_new() : nullptr;
}

ggml_backend_buffer_t llama_stream_pool_allocator::buffer_old(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->buffer() : nullptr;
}

ggml_backend_buffer_t llama_stream_pool_allocator::buffer_new(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    if (it == devices_.end() || !it->second.buffer) return nullptr;
    return it->second.buffer->staged_buffer();
}

bool llama_stream_pool_allocator::copy_range(
        ggml_backend_buffer_type_t buft,
        void * dst_base, const void * src_base, uint64_t n_bytes) {
    auto it = devices_.find(buft);
    if (it == devices_.end() || !it->second.buffer) return false;
    return it->second.buffer->copy_range(
            buffer_new(buft), dst_base, buffer_old(buft), src_base, n_bytes);
}

bool llama_stream_pool_allocator::clear_range(
        ggml_backend_buffer_type_t buft, void * base_addr, uint64_t n_bytes) {
    auto it = devices_.find(buft);
    if (it == devices_.end() || !it->second.buffer) return false;
    // Zero in the NEW region if a stage is pending, else the live buffer.
    ggml_backend_buffer_t buf = it->second.buffer->has_staged()
        ? it->second.buffer->staged_buffer()
        : it->second.buffer->buffer();
    return it->second.buffer->clear_range(buf, base_addr, n_bytes);
}

bool llama_stream_pool_allocator::parallel_copy(
        const std::vector<llama_stream_pool_copy_op> & copy_ops,
        const std::vector<llama_stream_pool_clear_op> & clear_ops) {
    if (copy_ops.empty() && clear_ops.empty()) {
        return true;
    }

    // Phase 0 — validate EVERY op before submitting anything: a false return must mean
    // "nothing was enqueued", so the caller can safely roll back tensor placement.
    // A staged replacement must be pending on each op's device — otherwise dst would alias src.
    for (const auto & op : copy_ops) {
        auto it = devices_.find(op.buft);
        if (it == devices_.end() || !it->second.buffer || !op.n_bytes ||
            !it->second.buffer->has_staged()) {
            LLAMA_LOG_ERROR( "stream-pool-kv: parallel_copy: invalid op on %s\n",
                   ggml_backend_buft_name(op.buft));
            return false;
        }
    }

    for (const auto & op : clear_ops) {
        auto it = devices_.find(op.buft);
        if (it == devices_.end() || !it->second.buffer || !op.n_bytes ||
            !it->second.buffer->has_staged()) {
            LLAMA_LOG_ERROR( "stream-pool-kv: parallel_copy: invalid clear op on %s\n",
                   ggml_backend_buft_name(op.buft));
            return false;
        }
        // GPU clears read from the device-resident zero bank — guarantee it exists before
        // any async work is enqueued (allocation failure must not leave ops in flight).
        if (!is_cpu_buft(op.buft) && it->second.config.backend && !it->second.buffer->ensure_zero_bank()) {
            LLAMA_LOG_ERROR( "stream-pool-kv: parallel_copy: zero bank alloc failed on %s\n",
                   ggml_backend_buft_name(op.buft));
            return false;
        }
    }

    temp_ctx ctx;

    // [KV-COPY]: migration batch begins here (all validation passed, nothing moved yet).
    // Timestamp deltas from this marker to the first [KV-FREE] measure the full migration.
    {
        uint64_t n_bytes = 0;
        for (const auto & op : copy_ops) { n_bytes += op.n_bytes; }
        for (const auto & op : clear_ops) { n_bytes += op.n_bytes; }
        LLAMA_LOG_WARN("[KV-COPY] %s %zu copy + %zu clear ops, %llu bytes\n",
                       name_, copy_ops.size(), clear_ops.size(), (unsigned long long)n_bytes);
    }

    // Phase 1 — submit everything, no syncs. Each GPU backend runs on its own stream, so all
    // devices migrate concurrently; the calls only queue work and return. Copy ops and clear
    // ops touch disjoint byte ranges of each device's new region, so their order per stream
    // is irrelevant — only the final synchronization below matters.
    std::vector<ggml_backend_t> async_backends;
    bool ok = true;

    auto enqueue_async = [&](ggml_backend_t backend) {
        if (std::find(async_backends.begin(), async_backends.end(), backend) == async_backends.end()) {
            async_backends.push_back(backend);
        }
    };

    for (const auto & op : clear_ops) {
        auto it = devices_.find(op.buft);
        ggml_backend_buffer_t buf_new = it->second.buffer->staged_buffer();

        if (!is_cpu_buft(op.buft) && it->second.config.backend) {
            // GPU: chunked D2D copies from the device zero bank, enqueued async on the
            // backend's own stream — no host staging, no synchronization here.
            auto & zbuf = it->second.buffer;
            char * dst = static_cast<char *>(op.base);
            const char * const src = static_cast<const char *>(zbuf->zero_bank_base());
            uint64_t remaining = op.n_bytes;
            while (remaining > 0) {
                const uint64_t chunk = std::min(remaining, (uint64_t)zbuf->zero_bank_bytes());
                ggml_tensor * dst_t = wrap_region(ctx.c, buf_new, dst, chunk);
                ggml_tensor * src_t = wrap_region(ctx.c, zbuf->zero_bank_buffer(), const_cast<char *>(src), chunk);
                ggml_backend_tensor_copy_async(it->second.config.backend,
                                               it->second.config.backend,
                                               src_t, dst_t);
                dst       += chunk;
                remaining -= chunk;
            }
            enqueue_async(it->second.config.backend);
        } else {
            // CPU or unconfigured backend: synchronous zero-fill for this op.
            std::memset(op.base, 0, op.n_bytes);
        }
    }

    for (const auto & op : copy_ops) {
        auto it = devices_.find(op.buft);
        ggml_backend_buffer_t buf_new = it->second.buffer->staged_buffer();
        ggml_backend_buffer_t buf_old = it->second.buffer->buffer();

        if (!is_cpu_buft(op.buft) && it->second.config.backend) {
            // GPU: async on the backend's own stream — no synchronization here.
            ggml_tensor * dst_t = wrap_region(ctx.c, buf_new, op.dst_base, op.n_bytes);
            ggml_tensor * src_t = wrap_region(ctx.c, buf_old, const_cast<void *>(op.src_base), op.n_bytes);
            ggml_backend_tensor_copy_async(it->second.config.backend,
                                           it->second.config.backend,
                                           src_t, dst_t);
            enqueue_async(it->second.config.backend);
        } else {
            // CPU or unconfigured backend: synchronous copy for this op.
            if (!it->second.buffer->copy_range(buf_new, op.dst_base, buf_old, op.src_base, op.n_bytes)) {
                LLAMA_LOG_ERROR( "stream-pool-kv: parallel_copy sync copy failed on %s (%llu bytes)\n",
                       ggml_backend_buft_name(op.buft), (unsigned long long)op.n_bytes);
                ok = false;
                break;
            }
        }
    }

    // Phase 2 — ALWAYS synchronize every affected backend before returning (even on failure):
    // in-flight async work must finish before the caller is allowed to free the staged buffers.
    for (ggml_backend_t b : async_backends) {
        ggml_backend_synchronize(b);
    }

    return ok;
}

bool llama_stream_pool_allocator::stage_commit() {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && dev_state.buffer->has_staged()) {
            if (!dev_state.buffer->grow_staged_commit()) {
                LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to commit staged grow on device %s\n",
                       ggml_backend_buft_name(buft));
                all_ok = false;
            }
        }
    }
    return all_ok;
}

void llama_stream_pool_allocator::stage_abort() {
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && dev_state.buffer->has_staged()) {
            dev_state.buffer->grow_staged_abort();
        }
    }
}

bool llama_stream_pool_allocator::stage_commit_retain() {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && dev_state.buffer->has_staged()) {
            if (!dev_state.buffer->grow_staged_commit_retain()) {
                LLAMA_LOG_ERROR( "stream-pool-kv: FAILED to commit staged move on device %s\n",
                       ggml_backend_buft_name(buft));
                all_ok = false;
            }
        }
    }
    return all_ok;
}

void * llama_stream_pool_allocator::retained_base(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->retained_base() : nullptr;
}

uint64_t llama_stream_pool_allocator::retained_bytes(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->retained_bytes() : 0;
}

bool llama_stream_pool_allocator::clear_retained_regions() {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->clear_retained_region()) {
            all_ok = false;
        }
    }
    return all_ok;
}

void llama_stream_pool_allocator::release_retained_regions() {
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer) {
            dev_state.buffer->release_retained_region();
        }
    }
}

uint64_t llama_stream_pool_allocator::bytes_allocated(ggml_backend_buffer_type_t buft) const {
    auto it = devices_.find(buft);
    return (it != devices_.end() && it->second.buffer) ? it->second.buffer->bytes_allocated() : 0;
}
