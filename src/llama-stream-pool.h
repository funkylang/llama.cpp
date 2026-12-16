#pragma once

#include <ggml.h>
#include <ggml-backend.h>

#include <cstdint>
#include <map>
#include <functional>

// Initial capacity for stream allocators: one allocation multiple.
// Stream mode is grow-on-demand — slots must not pre-reserve full-context
// pools at startup (that exceeds the VRAM budget of a running server). The
// final admission-time sizing design may revisit this value.
static constexpr uint32_t LLAMA_STREAM_POOL_MIN_CELLS = 8192;

// stream-mode KV buffer (non-VMM variant)
//
// Owns a single dynamically-sized device buffer for ONE slot's KV cache.
// The buffer is allocated on demand and grown in fixed multiples; reallocation
// preserves existing data via a two-tier strategy:
//   - Tier 1: alloc a new larger buffer while the old still exists, copy old->new, free old
//   - Tier 2 (fallback when Tier 1 cannot fit): evacuate used bytes to host RAM, free old,
//           alloc new, copy back
//
// Backend-portable: works with any ggml backend buffer type (CPU, CUDA, HIP, ...).
// Data movement uses memcpy on the CPU backend and ggml tensor primitives elsewhere.
//
// Multi-device variant: llama_stream_pool_allocator owns multiple buffers (one per device),
// each with its own bytes_per_cell contribution. Used when KV is tensor-split across GPUs.

struct llama_stream_pool_config {
    // bytes held per token across all layers (K + V) for this slot's model
    uint64_t bytes_per_cell = 0;

    // grow allocations in multiples of this many cells (rounded up)
    uint32_t alloc_multiple_cells = 8192;

    // Round cells up to the allocation multiple.
    static inline uint64_t round_up_cells(uint64_t cells, uint32_t multiple) {
        return (cells + multiple - 1) / multiple * multiple;
    }
};

class llama_stream_pool_buffer {
public:
    // pool_name identifies this pool in logs (e.g. "main", "main-idx"); may be empty.
    llama_stream_pool_buffer(
        ggml_backend_buffer_type_t buft,
        const llama_stream_pool_config & config,
        const char * pool_name);
    ~llama_stream_pool_buffer();

    const char * pool_name() const { return pool_name_ ? pool_name_ : ""; }

    // not movable while a buffer is live (device pointer must stay stable)
    llama_stream_pool_buffer(const llama_stream_pool_buffer &) = delete;
    llama_stream_pool_buffer & operator=(const llama_stream_pool_buffer &) = delete;

    // allocate the initial region for 'cells' tokens (rounded up to the allocation multiple).
    // returns false if the backend cannot satisfy the request.
    bool alloc(uint32_t cells);

    // grow so that at least 'cells' tokens fit (rounded up to the allocation multiple).
    // existing data is preserved. returns false only if even CPU evacuation could not
    // provide the new size (effectively out of memory).
    bool grow_to(uint32_t cells);

    // resize so exactly 'cells' tokens fit (rounded up to the allocation multiple).
    // Works for both grow and shrink: stages a buffer of the new rounded size, preserving
    // existing data. Returns true on success or if already at the requested size.
    bool stage_resize(uint32_t cells);

    // ---- Tier-2 detour (per-buffer-ram-detour-concept.txt D8) ----
    // Used when this device's stage_resize FAILED (the new region does not fit beside the
    // old one). The caller evacuates the live data to host FIRST, then calls detour_stage():
    // the old region is freed and a replacement buffer staged — it fits now that the old is
    // gone. The buffer then flows through the normal staged machinery (pass-1 relocation,
    // pass-2 ops, commit); the caller supplies the data with H2D write_back instead of D2D
    // copy ops. Returns false when even the post-evacuation allocation fails — a true
    // failure: the object is left EMPTY (old freed) and the caller must abort the resize.
    bool detour_stage(uint32_t cells);

    // True when this buffer's live region was promoted through detour_stage (old already
    // freed, data restored from host staging by the caller).
    bool detoured() const { return detoured_; }

    // The number of cells that would be allocated for 'cells' tokens (rounded up).
    uint64_t rounded_cells(uint32_t cells) const {
        return llama_stream_pool_config::round_up_cells((uint64_t)cells, config_.alloc_multiple_cells);
    }

    // stable base pointer for the current allocation (null before alloc())
    void * base() const { return base_; }

    // capacity in cells and bytes of the current allocation
    uint32_t cells_allocated() const { return cells_allocated_; }
    size_t   bytes_allocated() const { return size_t(cells_allocated_) * config_.bytes_per_cell; }

    // how many cells are actually in use right now (bytes_used = cells_used * bytes_per_cell)
    void     set_cells_used(uint32_t n) { cells_used_ = n; }
    uint32_t cells_used() const { return cells_used_; }
    size_t   bytes_used() const { return size_t(cells_used_) * config_.bytes_per_cell; }

    // get the current backend buffer handle (for tensor placement)
    ggml_backend_buffer_t buffer() const { return buffer_; }

    // ---- Staged (two-phase) growth for layout-aware migration by a caller ----
    // A layout-aware consumer (llama_kv_cache) must migrate cell data between the old and
    // new buffers itself, because KV rows are placed layer-major and their byte offsets
    // shift when kv_size grows. These methods keep BOTH buffers alive until commit().
    // grow_staged(cells): alloc a larger buffer (rounded up); on success both bases are valid.
    //   Returns true even if already large enough (nothing staged) — caller must check needs_stage().
    bool grow_staged(uint32_t cells);
    // Stage a replacement buffer of the SAME size as the current allocation (pure-move
    // diagnostic: relocate data into a fresh block with an identical layout). True on success.
    bool move_staged();
    // True if a stage is pending (a larger buffer was allocated, awaiting commit/abort).
    bool has_staged() const { return staged_buf_ != nullptr; }
    // Base of the OLD region (current tensors still point here) / NEW region.
    void * base_old()  const { return base_; }
    void * base_new()  const { return staged_base_ ? staged_base_ : base_; }
    // The pending (newer) buffer handle, or null if nothing staged.
    ggml_backend_buffer_t staged_buffer() const { return staged_buf_; }
    // Backend buffer types for the old/new regions (same buft; used to pick copy strategy).
    ggml_backend_buffer_type_t buft() const { return buft_; }
    // Commit a pending stage: free old, promote new. No-op (false) if nothing staged.
    bool grow_staged_commit();
    // Commit a pending stage keeping the OLD region alive (pointer-update canary testing): the
    // promoted new buffer becomes live; the old one is retained so a consumer can zero or inspect
    // it later and confirm nothing still references it. Release with release_retained_region().
    bool grow_staged_commit_retain();
    // Retained old region (null/0 when none): base + size in bytes.
    void *   retained_base()  const { return retained_base_; }
    uint64_t retained_bytes() const { return retained_bytes_; }
    // Zero the retained region (backend-portable); no-op when none retained. Returns true on success.
    bool clear_retained_region();
    // Free the retained region; null-safe. Call only once no pointer can reference it anymore.
    void release_retained_region();
    // Abort a pending stage: free the new buffer, keep the old.
    void grow_staged_abort();

    // ---- Tier-2 detour transfers (per-buffer-ram-detour-concept.txt D8) ----
    // Evacuation read: n_bytes at dev_base (any pointer inside the LIVE region) into host
    // memory. Called while the old buffer is still bound. CPU buffers use memcpy directly.
    bool evacuate(void * dev_base, uint8_t * host, uint64_t n_bytes);
    // Restoration write: n_bytes of host staging into the PENDING staged region at dev_base
    // (an offset inside staged_base()). Used after detour_stage() freed the old buffer —
    // buffer_ is null until commit, so the transfer binds to the staged handle. The caller
    // supplies one contiguous block arranged in the new layout: a single H2D copy.
    bool restore_staged(const uint8_t * host, void * dev_base, uint64_t n_bytes);
    // Rollback after a FAILED detour (old already freed): re-allocate a region of 'cells'
    // (the pre-detour size) and make it live; returns its base so the caller can write its
    // host staging back and re-point the tensors. Null = even this failed — unrecoverable,
    // the caller must report and abort (the data exists only in its staging).
    void * detour_rollback(uint32_t cells);

    // Backend-portable copy helper for the consumer's per-row migration (CPU memcpy / GPU
    // tensor copy). Copies n_bytes from (src_buf, src_base) to (dst_buf, dst_base).
    bool copy_range(ggml_backend_buffer_t dst_buf, void * dst_base,
                    ggml_backend_buffer_t src_buf, const void * src_base, uint64_t n_bytes);
    // Zero n_bytes at addr within the given buffer. CPU: memset; GPU: chunked D2D copies
    // from a device-resident zero bank (VRAM bandwidth, no host staging).
    bool clear_range(ggml_backend_buffer_t buf, void * addr, uint64_t n_bytes);
    // Device-resident zero source for on-device clearing. Lazily allocates and fills the
    // bank on first use (GPU backends only). Exposed for parallel_copy() so async clear
    // ops can enqueue D2D copies from it without touching host memory in the batch path.
    bool     ensure_zero_bank();
    void *   zero_bank_base() const { return zero_base_; }
    size_t   zero_bank_bytes() const { return zero_bytes_; }
    ggml_backend_buffer_t zero_bank_buffer() const { return zero_buf_; }

private:
    ggml_backend_buffer_t staged_buf_ = nullptr;  // pending larger buffer
    void *                staged_base_ = nullptr;
    uint32_t              staged_cells_ = 0;

    // Device-resident zero bank (GPU only, lazy): one-time H2D fill at first use, then
    // pure D2D source for all subsequent clears. Never needed on the CPU backend.
    ggml_backend_buffer_t zero_buf_ = nullptr;
    void *                zero_base_ = nullptr;
    uint64_t              zero_bytes_ = 0;

    // old region kept alive by grow_staged_commit_retain() (canary testing), or null
    ggml_backend_buffer_t retained_buf_   = nullptr;
    void *                retained_base_  = nullptr;
    uint64_t              retained_bytes_ = 0;

    // copy n_bytes from one region to another; CPU uses memcpy, GPU wraps as temp tensors
    bool move_data(ggml_backend_buffer_t src_buf, void * src_base,
                   ggml_backend_buffer_t dst_buf, void * dst_base,
                   uint64_t n_bytes);

    // device<->host raw transfers used by the Tier-2 evacuation path (CPU = memcpy)
    bool read_back(void * dev_base, uint8_t * host, uint64_t n_bytes);
    bool write_back(const uint8_t * host, void * dev_base, uint64_t n_bytes);

    ggml_backend_buffer_type_t buft_;
    llama_stream_pool_config config_;
    // name of the owning pool, for logging; points at the allocator's name string,
    // which outlives every log use (allocator deletes its buffers in its own body).
    const char * pool_name_ = "";

    ggml_backend_buffer_t buffer_ = nullptr;  // current live device buffer
    void * base_ = nullptr;                   // its base pointer (stable until grow/alloc)

    uint32_t cells_allocated_ = 0;            // capacity of the current allocation
    uint32_t cells_used_ = 0;                 // live tokens stored so far

    // set by detour_stage(): the old region was freed before the new one was allocated and
    // the data is restored from host staging instead of a D2D copy (Tier-2 detour, D8).
    bool detoured_ = false;
};

// ============================================================================
// Multi-device KV allocator (for tensor-split across multiple GPUs)
// ============================================================================
// Owns a set of buffers, one per buffer type/device. Each device's region grows
// independently with its own bytes_per_cell contribution. Used when KV layers
// are distributed across devices (production scenario).
//
// The allocator is created by the server and passed down to memory creation.
// When present in llama_memory_params, the KV cache uses its buffers instead of
// allocating fresh per-context buffers via llama_memory_bufs::alloc_buf.

struct llama_stream_pool_device_config {
    // bytes held per token on this device (sum of K+V for layers assigned here)
    uint64_t bytes_per_cell = 0;
    
    // initial allocation in cells (rounded up to alloc_multiple_cells)
    uint32_t initial_cells = 8192;

    // the device's backend — enables async parallel migration on the backend's own stream.
    // When null, the allocator falls back to synchronous per-op copies for this device.
    ggml_backend_t backend = nullptr;
};

// One region copy within a parallel migration batch.
struct llama_stream_pool_copy_op {
    ggml_backend_buffer_type_t buft;
    void * dst_base;       // into this device's staged (new) buffer
    const void * src_base; // into this device's live (old) buffer
    uint64_t n_bytes;
};

// One gap zero within a parallel migration batch: clears the alignment padding between
// copied extents so no uninitialized bytes survive in the new region.
struct llama_stream_pool_clear_op {
    ggml_backend_buffer_type_t buft;
    void * base;           // into this device's staged (new) buffer
    uint64_t n_bytes;
};

class llama_stream_pool_allocator {
public:
    // Create an allocator for the given device configurations.
    // Maps buffer types to their per-device cell configs.
    explicit llama_stream_pool_allocator(
        const std::map<ggml_backend_buffer_type_t, llama_stream_pool_device_config> & device_configs);

    ~llama_stream_pool_allocator();

    // Non-copyable/movable (owns device buffers)
    llama_stream_pool_allocator(const llama_stream_pool_allocator &) = delete;
    llama_stream_pool_allocator & operator=(const llama_stream_pool_allocator &) = delete;

    // Human-readable pool name for logging (e.g. "main", "draft-idx"). Must be set before
    // alloc_initial()/get_buffer() so freshly created buffers log it. The string must outlive
    // the allocator.
    void set_name(const char * name) { name_ = name; }
    const char * name() const { return name_ ? name_ : ""; }

    // Allocate initial regions for all devices based on their config's initial_cells.
    // Returns false if any allocation fails.
    bool alloc_initial();

    // Grow all device buffers so they can each hold at least 'cells' tokens.
    // Each device's region is sized as (cells * that_device's bytes_per_cell).
    // Preserves existing data. Returns false only on OOM in Tier-2 evacuation.
    bool ensure_cells(uint32_t cells);

    // Get the current buffer for a device (allocates if needed)
    ggml_backend_buffer_t get_buffer(ggml_backend_buffer_type_t buft);

    // The pool-buffer OBJECT for a device (null when this pool does not span it). The Tier-2
    // detour in llama_kv_cache needs tensor-level evacuate/detour_stage/restore_staged calls,
    // which live on the buffer object rather than the raw ggml handle.
    llama_stream_pool_buffer * get_pool_buffer(ggml_backend_buffer_type_t buft) const {
        auto it = devices_.find(buft);
        return it == devices_.end() ? nullptr : it->second.buffer;
    }

    // Check if a device has an active buffer
    bool has_device(ggml_backend_buffer_type_t buft) const;

    // Get current allocated cells across all devices (min across all, or 0 if none)
    uint32_t cells_allocated() const;

    // Total bytes currently allocated across all device regions
    size_t total_bytes() const;

    // Sum of the per-device bytes-per-cell contributions: what ONE additional cell
    // row costs in total across all devices. Model-derived, identical for every
    // slot's pools; used by the server's VRAM precheck to size growth requests.
    uint64_t bytes_per_cell_total() const {
        uint64_t total = 0;
        for (const auto & [buft, dev_state] : devices_) {
            total += dev_state.config.bytes_per_cell;
        }
        return total;
    }

    // Per-device breakdown of the same data (per-buffer-ram-detour-concept.txt D5):
    // one entry per device this pool spans, in buft order. The server's per-device
    // precheck prices each (buffer, device) pair individually instead of one aggregate.
    std::vector<std::pair<ggml_backend_buffer_type_t, uint64_t>> device_bytes_per_cell() const {
        std::vector<std::pair<ggml_backend_buffer_type_t, uint64_t>> res;
        res.reserve(devices_.size());
        for (const auto & [buft, dev_state] : devices_) {
            res.emplace_back(buft, dev_state.config.bytes_per_cell);
        }
        return res;
    }

    // ---- Staged grow pass-throughs (for layout-aware KV migration by llama_kv_cache) ----
    // Stage a larger allocation on every device (both old+new buffers stay live). True on success
    // (or already large enough). Consumer checks has_staged(buft) to see if a stage is pending.
    bool     stage_grow(uint32_t cells);

    // Stage a resize (grow or shrink) on every device based on rounded allocation size.
    // Both old+new buffers stay live until commit/abort. True on success or exact match.
    bool     stage_resize(uint32_t cells);

    // Stage a resize with PER-DEVICE results instead of a blind all-or-nothing abort:
    // devices that fit keep their staged buffer; devices whose new region does not fit are
    // reported in 'failed' (unstaged, old region untouched) and nothing is freed here. The
    // caller decides what the failures mean — Tier-2 detour per failed device (D8) or a
    // stage_abort() of everything staged so far. True when every device staged (or matched).
    bool     stage_resize_partial(uint32_t cells, std::vector<ggml_backend_buffer_type_t> & failed);

    // Enqueue ALL ops asynchronously on each device's backend stream — no syncs in between, so
    // every device migrates concurrently (each backend runs on its own stream). Synchronizes
    // each affected backend exactly once at the end. Copy ops move data old->new; clear ops
    // zero the gaps the copies do not cover (alignment padding). Requires a staged replacement
    // to be pending on every op's device. Returns false if any submission failed; ops for
    // devices without a configured backend run synchronously.
    bool parallel_copy(const std::vector<llama_stream_pool_copy_op> & copy_ops,
                       const std::vector<llama_stream_pool_clear_op> & clear_ops);
    // Stage same-size replacement buffers on every device (pure-move diagnostic, no grow).
    bool     stage_move();
    bool     has_staged(ggml_backend_buffer_type_t buft) const;
    void *   base_old(ggml_backend_buffer_type_t buft) const;
    void *   base_new(ggml_backend_buffer_type_t buft) const;
    ggml_backend_buffer_t buffer_old(ggml_backend_buffer_type_t buft) const;
    ggml_backend_buffer_t buffer_new(ggml_backend_buffer_type_t buft) const;
    // Backend-portable per-row copy helper (delegates to the device buffer).
    bool     copy_range(ggml_backend_buffer_type_t buft,
                        void * dst_base, const void * src_base, uint64_t n_bytes);
    // Zero a byte range in a (staged or live) region. CPU: memset; GPU: tensor fill via set.
    bool     clear_range(ggml_backend_buffer_type_t buft, void * base_addr, uint64_t n_bytes);
    // Commit/abort all pending stages.
    bool     stage_commit();
    void     stage_abort();
    // Commit keeping every device's OLD region alive (pointer-update canary testing).
    bool     stage_commit_retain();
    // Retained (pre-move) region of one device: base + size, or null/0 when none.
    void *   retained_base(ggml_backend_buffer_type_t buft) const;
    uint64_t retained_bytes(ggml_backend_buffer_type_t buft) const;
    // Zero (or free) every device's retained region; no-ops when nothing is retained.
    bool     clear_retained_regions();
    void     release_retained_regions();
    // Bytes currently allocated on one device (its buffer region size), or 0 if none.
    uint64_t bytes_allocated(ggml_backend_buffer_type_t buft) const;

private:
    struct device_state {
        ggml_backend_buffer_type_t buft;
        llama_stream_pool_device_config config;
        llama_stream_pool_buffer * buffer = nullptr; // null until allocated
    };

    std::map<ggml_backend_buffer_type_t, device_state, std::less<>> devices_;

    // Pool name for logging (see set_name). Owned by caller; must outlive this allocator.
    const char * name_ = "";
};
