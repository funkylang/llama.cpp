#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_buf


// allocate a single ctx buffer - for the memory instances that keep their own buffer layout
ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    
    if (no_alloc) {
        // dummy buffer for measurement only
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        // real buffer allocation
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    }
    
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    ggml_backend_buffer_ptr buf;
    
    if (no_alloc) {
        // dummy buffer for measurement only
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0));
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        // real buffer allocation
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    }
    
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

ggml_backend_buffer_t llama_memory_bufs::emplace_external(ggml_context_ptr ctx, ggml_backend_buffer_t external_buf) {
    // Place tensors into an externally-provided buffer using tallocr
    // The buffer is owned by llama_multi_slot_kv_allocator, not by us
    
    if (!external_buf) {
        throw std::runtime_error("failed to place tensors in external buffer: null external_buf");
    }
    
    // Use tallocr to allocate tensors within the external buffer
    struct ggml_tallocr tallocr = ggml_tallocr_new(external_buf);
    
    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->data == NULL) {  // only allocate tensors that don't have data yet
            if (t->view_src == NULL) {
                if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("failed to allocate tensor in external buffer");
                }
            } else if (t->buffer == NULL) {
                if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("failed to initialize view tensor in external buffer");
                }
            }
        }
    }
    
    // initialize the buffer to avoid NaNs in the padding (matches emplace behavior)
    ggml_backend_buffer_clear(external_buf, 0);
    
    // Store the ggml context so its tensor metadata stays alive (the buffer is owned by the
    // allocator, but the context holds the tensor structs we index into). Record the device
    // type so consumers can map each ctx's rows to their allocator region on resize.
    ext_ctxs.emplace_back(ggml_backend_buffer_get_type(external_buf), std::move(ctx));

    use_external_buffers = true;

    return external_buf;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
