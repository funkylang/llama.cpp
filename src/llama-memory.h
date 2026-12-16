#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

// Forward declaration for stream KV allocator
class llama_stream_pool_allocator;


struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;

    // explicit physical KV cache size in tokens (unified mode only; 0 = derive from context params)
    uint32_t n_kv_cache;

    // optional external allocator for stream mode - when set, KV buffers are allocated by this allocator instead of internally
    llama_stream_pool_allocator * kv_alloc = nullptr;

    // second external allocator for the indexer cache in hybrid_idx models (Qwen4 etc.) - 
    // when set, the indexer KV uses its own separate pool to avoid buffer overlap with main KV
    llama_stream_pool_allocator * kv_alloc_idx = nullptr;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) 
        : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // For stream mode: place tensors into an externally-provided buffer (from llama_stream_pool_allocator)
    // The buffer is NOT owned by this struct - it's managed externally
    // Returns the external buffer, for logging
    ggml_backend_buffer_t emplace_external(ggml_context_ptr ctx, ggml_backend_buffer_t external_buf);

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    // fork stream: when KV uses an external allocator buffer (emplace_external), the
    // ggml contexts are kept alive HERE (not in bufs, whose buffer the caller doesn't own).
    // Without this the context unique_ptrs would be destroyed, dangling every KV tensor.
    // Each entry records its device type so consumers can map rows to their allocator region.
    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ext_ctxs;

    const bool no_alloc;
    
    // Track whether we're using external buffers (managed by llama_stream_pool_allocator)
    bool use_external_buffers = false;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // fork stream: bytes of the attention KV cache per device. The external KV allocator
    // (llama_stream_pool_allocator) sizes its buffers by this number only - other memory
    // components (recurrent state, ...) must not count toward it, since they never use it.
    virtual std::map<ggml_backend_buffer_type_t, size_t> kv_breakdown() const { return memory_breakdown(); }

    // fork stream: attempt to grow this memory's externally-allocated KV pool so it can
    // hold at least n_cells. Used by the decode path when a batch no longer fits (a stream
    // slot's pool is small at startup and grows on demand). Returns true only if an actual
    // resize happened; false when growth is not applicable (no external allocator) or was
    // neither needed nor possible.
    virtual bool kv_grow_if_needed(uint32_t n_cells) { (void)n_cells; return false; }

    // fork stream: current KV pool capacity in cells (tokens). Returns 0 for memories
    // that do not track dynamic cell allocation.
    virtual uint32_t get_kv_allocated_cells() const { return 0; }

    // fork stream (marginal precheck, concepts/stream-admission-realloc-concept.txt item 1):
    // allocated capacity in ROWS PER STREAM - the unit stream_pool_required_cells() uses.
    // Distinct from get_kv_allocated_cells(), which for multi-stream memories reports TOTAL
    // stream-cells (rows x n_stream); mixing the two is the bd4555119 unit-bug class.
    // For single-stream caches (stream mode) the two coincide.
    virtual uint32_t get_kv_rows_allocated() const { return get_kv_allocated_cells(); }

    // fork stream test helper: relocate this memory's externally-allocated KV pool into a
    // fresh same-size buffer (one contiguous copy per device) and re-point every tensor at the
    // identical offsets. No shape or stride changes. The old region is retained, not freed, so a
    // follow-up step can zero it to verify that no stale pointer survived the move. Returns true
    // only if a move happened; false when not externally backed or on allocation failure.
    virtual bool kv_pure_move() { return false; }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i, std::function<void(llama_memory_i *)>>;
