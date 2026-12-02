#include "llama-multi-slot.h"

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
    ggml_set_name(t, "multi_slot_kv_tmp");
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

} // namespace

llama_multi_slot_kv_buffer::llama_multi_slot_kv_buffer(
        ggml_backend_buffer_type_t buft,
        const llama_multi_slot_kv_config & config) :
    buft_(buft),
    config_(config) {
}

llama_multi_slot_kv_buffer::~llama_multi_slot_kv_buffer() {
    if (buffer_) {
        ggml_backend_buffer_free(buffer_);
        buffer_ = nullptr;
    }
    base_ = nullptr;
}

bool llama_multi_slot_kv_buffer::alloc(uint32_t cells) {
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
    return true;
}

bool llama_multi_slot_kv_buffer::grow_to(uint32_t cells) {
    const uint64_t needed = round_up((uint64_t)cells, config_.alloc_multiple_cells);
    if (needed <= cells_allocated_) {
        return true;  // already fits
    }

    const uint64_t n_bytes_preserve = (uint64_t)cells_used_ * config_.bytes_per_cell;
    const size_t   new_nbytes       = size_t(needed) * config_.bytes_per_cell;

    // ---- Tier 1: allocate the larger buffer while the old one is still alive, then copy ----
    ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
    if (new_buf) {
        void * new_base = ggml_backend_buffer_get_base(new_buf);
        if (move_data(buffer_, base_, new_buf, new_base, n_bytes_preserve)) {
            ggml_backend_buffer_free(buffer_);
            buffer_          = new_buf;
            base_            = new_base;
            cells_allocated_ = (uint32_t)needed;
            return true;
        }
        // unexpected: copy failed even with both buffers live; fall through to Tier 2
        ggml_backend_buffer_free(new_buf);
    }

    // ---- Tier 2: evacuate used bytes to host RAM, free old, alloc new, copy back ----
    if (n_bytes_preserve == 0) {
        if (buffer_) {
            ggml_backend_buffer_free(buffer_);
        }
        buffer_ = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
        if (!buffer_) {
            return false;
        }
        base_            = ggml_backend_buffer_get_base(buffer_);
        cells_allocated_ = (uint32_t)needed;
        cells_used_      = 0;
        return true;
    }

    std::vector<uint8_t> host_staging(n_bytes_preserve);
    if (!read_back(base_, host_staging.data(), n_bytes_preserve)) {
        return false;
    }

    ggml_backend_buffer_free(buffer_);
    buffer_ = nullptr;
    base_   = nullptr;

    buffer_ = ggml_backend_buft_alloc_buffer(buft_, new_nbytes);
    if (!buffer_) {
        // OOM even after freeing the old region. Data survives in host_staging but this
        // object is now empty; report failure so the caller can react.
        cells_allocated_ = 0;
        return false;
    }

    base_            = ggml_backend_buffer_get_base(buffer_);
    cells_allocated_ = (uint32_t)needed;
    if (!write_back(host_staging.data(), base_, n_bytes_preserve)) {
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
bool llama_multi_slot_kv_buffer::move_data(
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

bool llama_multi_slot_kv_buffer::read_back(void * dev_base, uint8_t * host, uint64_t n_bytes) {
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

bool llama_multi_slot_kv_buffer::write_back(const uint8_t * host, void * dev_base, uint64_t n_bytes) {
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

// ============================================================================
// Multi-device KV allocator implementation
// ============================================================================

llama_multi_slot_kv_allocator::llama_multi_slot_kv_allocator(
    const std::map<ggml_backend_buffer_type_t, llama_multi_slot_kv_device_config> & device_configs) {
    
    for (const auto & [buft, config] : device_configs) {
        devices_[buft] = { buft, config, nullptr };
    }
}

llama_multi_slot_kv_allocator::~llama_multi_slot_kv_allocator() {
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer) {
            delete dev_state.buffer;
            dev_state.buffer = nullptr;
        }
    }
}

bool llama_multi_slot_kv_allocator::alloc_initial() {
    for (auto & [buft, dev_state] : devices_) {
        if (!dev_state.buffer) {
            // Create a buffer instance with the device-specific config
            llama_multi_slot_kv_config kv_cfg;
            kv_cfg.bytes_per_cell = dev_state.config.bytes_per_cell;
            
            dev_state.buffer = new llama_multi_slot_kv_buffer(buft, kv_cfg);
            
            // Allocate initial region based on config's initial_cells
            if (!dev_state.buffer->alloc(dev_state.config.initial_cells)) {
                fprintf(stderr, "multi-slot-kv: FAILED to allocate initial region for device %s\n", 
                       ggml_backend_buft_name(buft));
                return false;
            }
        }
    }
    return true;
}

bool llama_multi_slot_kv_allocator::ensure_cells(uint32_t cells) {
    bool all_ok = true;
    for (auto & [buft, dev_state] : devices_) {
        if (dev_state.buffer && !dev_state.buffer->grow_to(cells)) {
            fprintf(stderr, "multi-slot-kv: FAILED to grow device %s buffer to %u cells\n", 
                   ggml_backend_buft_name(buft), cells);
            all_ok = false;
        }
    }
    return all_ok;
}

ggml_backend_buffer_t llama_multi_slot_kv_allocator::get_buffer(ggml_backend_buffer_type_t buft) {
    auto it = devices_.find(buft);
    if (it == devices_.end()) {
        return nullptr; // Unknown device type
    }

    auto & dev_state = it->second;

    // If buffer not yet allocated, allocate initial region
    if (!dev_state.buffer) {
        llama_multi_slot_kv_config kv_cfg;
        kv_cfg.bytes_per_cell = dev_state.config.bytes_per_cell;
        
        dev_state.buffer = new llama_multi_slot_kv_buffer(buft, kv_cfg);
        
        if (!dev_state.buffer->alloc(dev_state.config.initial_cells)) {
            fprintf(stderr, "multi-slot-kv: FAILED to allocate initial region for device %s\n", 
                   ggml_backend_buft_name(buft));
            return nullptr;
        }
    }

    return dev_state.buffer->buffer(); // Access the internal buffer via public method
}

bool llama_multi_slot_kv_allocator::has_device(ggml_backend_buffer_type_t buft) const {
    return devices_.find(buft) != devices_.end();
}

uint32_t llama_multi_slot_kv_allocator::cells_allocated() const {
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
