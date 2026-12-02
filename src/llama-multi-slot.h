#pragma once

#include <ggml.h>
#include <ggml-backend.h>

#include <cstdint>
#include <map>
#include <functional>

// multi-slot-mode KV buffer (non-VMM variant)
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
// Multi-device variant: llama_multi_slot_kv_allocator owns multiple buffers (one per device),
// each with its own bytes_per_cell contribution. Used when KV is tensor-split across GPUs.

struct llama_multi_slot_kv_config {
    // bytes held per token across all layers (K + V) for this slot's model
    uint64_t bytes_per_cell = 0;

    // grow allocations in multiples of this many cells (rounded up)
    uint32_t alloc_multiple_cells = 8192;
};

class llama_multi_slot_kv_buffer {
public:
    llama_multi_slot_kv_buffer(
        ggml_backend_buffer_type_t buft,
        const llama_multi_slot_kv_config & config);
    ~llama_multi_slot_kv_buffer();

    // not movable while a buffer is live (device pointer must stay stable)
    llama_multi_slot_kv_buffer(const llama_multi_slot_kv_buffer &) = delete;
    llama_multi_slot_kv_buffer & operator=(const llama_multi_slot_kv_buffer &) = delete;

    // allocate the initial region for 'cells' tokens (rounded up to the allocation multiple).
    // returns false if the backend cannot satisfy the request.
    bool alloc(uint32_t cells);

    // grow so that at least 'cells' tokens fit (rounded up to the allocation multiple).
    // existing data is preserved. returns false only if even CPU evacuation could not
    // provide the new size (effectively out of memory).
    bool grow_to(uint32_t cells);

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

private:
    // copy n_bytes from one region to another; CPU uses memcpy, GPU wraps as temp tensors
    bool move_data(ggml_backend_buffer_t src_buf, void * src_base,
                   ggml_backend_buffer_t dst_buf, void * dst_base,
                   uint64_t n_bytes);

    // device<->host raw transfers used by the Tier-2 evacuation path (CPU = memcpy)
    bool read_back(void * dev_base, uint8_t * host, uint64_t n_bytes);
    bool write_back(const uint8_t * host, void * dev_base, uint64_t n_bytes);

    ggml_backend_buffer_type_t buft_;
    llama_multi_slot_kv_config config_;

    ggml_backend_buffer_t buffer_ = nullptr;  // current live device buffer
    void * base_ = nullptr;                   // its base pointer (stable until grow/alloc)

    uint32_t cells_allocated_ = 0;            // capacity of the current allocation
    uint32_t cells_used_ = 0;                 // live tokens stored so far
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

struct llama_multi_slot_kv_device_config {
    // bytes held per token on this device (sum of K+V for layers assigned here)
    uint64_t bytes_per_cell = 0;
    
    // initial allocation in cells (rounded up to alloc_multiple_cells)
    uint32_t initial_cells = 8192;
};

class llama_multi_slot_kv_allocator {
public:
    // Create an allocator for the given device configurations.
    // Maps buffer types to their per-device cell configs.
    explicit llama_multi_slot_kv_allocator(
        const std::map<ggml_backend_buffer_type_t, llama_multi_slot_kv_device_config> & device_configs);

    ~llama_multi_slot_kv_allocator();

    // Non-copyable/movable (owns device buffers)
    llama_multi_slot_kv_allocator(const llama_multi_slot_kv_allocator &) = delete;
    llama_multi_slot_kv_allocator & operator=(const llama_multi_slot_kv_allocator &) = delete;

    // Allocate initial regions for all devices based on their config's initial_cells.
    // Returns false if any allocation fails.
    bool alloc_initial();

    // Grow all device buffers so they can each hold at least 'cells' tokens.
    // Each device's region is sized as (cells * that_device's bytes_per_cell).
    // Preserves existing data. Returns false only on OOM in Tier-2 evacuation.
    bool ensure_cells(uint32_t cells);

    // Get the current buffer for a device (allocates if needed)
    ggml_backend_buffer_t get_buffer(ggml_backend_buffer_type_t buft);

    // Check if a device has an active buffer
    bool has_device(ggml_backend_buffer_type_t buft) const;

    // Get current allocated cells across all devices (min across all, or 0 if none)
    uint32_t cells_allocated() const;

private:
    struct device_state {
        ggml_backend_buffer_type_t buft;
        llama_multi_slot_kv_device_config config;
        llama_multi_slot_kv_buffer * buffer = nullptr; // null until allocated
    };

    std::map<ggml_backend_buffer_type_t, device_state, std::less<>> devices_;
};
