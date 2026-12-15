// CPU test for resize_kv() migration correctness (stream pool mode).
//
// This test fills KV cells with a deterministic pattern, calls resize_kv() to grow,
// and verifies byte-for-byte continuity across ALL tensors and ALL cells.
// If any byte moves to the wrong location, we'll catch it.

#include <llama.h>
#include "../src/llama-kv-cache.h"
#include "../src/llama-stream-pool.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <set>

static int g_checks = 0;
#define CHECK(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } else { \
        std::fprintf(stdout, "PASS: %s\n", msg); \
    } \
} while (0)

// Structure to hold a tensor's snapshot data
struct TensorSnapshot {
    ggml_tensor * tensor;
    const char * name;
    const uint8_t * old_data_ptr;  // pointer to old buffer location
    size_t old_offset;       // offset within old buffer
    std::vector<uint8_t> bytes;  // copy of the data (pre-resize size)
    bool is_k;               // true for K, false for V
};

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    CHECK(model != nullptr, "model loaded");
    if (!model) {
        return 1;
    }

    // Use a small context so we can test growth
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 8192;  // initial allocation unit
    cparams.n_batch   = 256;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr, "context created");
    if (!ctx) {
        return 1;
    }

    // Create external KV allocator with initial size of 8192 cells
    void * alloc_handle = llama_context_create_kv_allocator(ctx, 8192, "test");
    CHECK(alloc_handle != nullptr, "external KV allocator created");
    if (!alloc_handle) {
        return 1;
    }

    auto * alloc = static_cast<llama_stream_pool_allocator *>(alloc_handle);
    ggml_backend_buffer_t buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    CHECK(buf != nullptr, "allocator has a CPU buffer");
    if (!buf) {
        return 1;
    }

    const uint8_t * base_ptr = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(buf));
    const size_t buf_size = ggml_backend_buffer_get_size(buf);
    std::fprintf(stdout, "Initial buffer: %p (size=%zu)\n", (void *)base_ptr, buf_size);

    // Create external-allocator-backed memory and make it ACTIVE
    llama_memory_t mem = llama_memory_create_with_alloc(ctx, alloc_handle);
    CHECK(mem != nullptr, "secondary memory created with allocator");
    if (!mem) {
        return 1;
    }
    llama_context_set_active_memory(ctx, mem);
    auto * kv = static_cast<llama_kv_cache *>(mem);
    CHECK(kv->uses_external_buffers(), "memory uses external buffers");

    // Before filling: take snapshot of all K and V storage tensors
    std::vector<TensorSnapshot> snapshots;
    const auto layer_ids = kv->get_layer_ids();

    for (int32_t il : layer_ids) {
        ggml_tensor * k = kv->get_k_storage(il);
        ggml_tensor * v = kv->get_v_storage(il);

        if (k && k->data) {
            // Capture old location and copy data
            size_t nbytes = ggml_nbytes(k);
            auto & snap = snapshots.emplace_back();
            snap.tensor = k;
            snap.name = strdup(k->name);
            snap.old_data_ptr = static_cast<const uint8_t *>(k->data);
            snap.old_offset = snap.old_data_ptr - base_ptr;
            snap.bytes.assign(snap.old_data_ptr, snap.old_data_ptr + nbytes);
            snap.is_k = true;
        }

        if (v && v->data) {
            size_t nbytes = ggml_nbytes(v);
            auto & snap = snapshots.emplace_back();
            snap.tensor = v;
            snap.name = strdup(v->name);
            snap.old_data_ptr = static_cast<const uint8_t *>(v->data);
            snap.old_offset = snap.old_data_ptr - base_ptr;
            snap.bytes.assign(snap.old_data_ptr, snap.old_data_ptr + nbytes);
            snap.is_k = false;
        }
    }

    std::fprintf(stdout, "Captured %zu tensor snapshots\n", snapshots.size());
    CHECK(!snapshots.empty(), "have tensors to verify");

    // Fill KV cells with a deterministic pattern: cell[i] = i ^ 0xA5A5A5A5
    const uint32_t kv_size_old = kv->get_allocated_cells();
    std::fprintf(stdout, "Old kv_size=%u\n", kv_size_old);

    for (int32_t il : layer_ids) {
        ggml_tensor * k = kv->get_k_storage(il);
        ggml_tensor * v = kv->get_v_storage(il);

        // For each tensor, fill each cell with a pattern based on its index
        auto fill_tensor = [&](ggml_tensor * t, uint32_t tensor_id) {
            const size_t row_bytes = t->nb[1];  // bytes per cell (position)
            for (uint32_t p = 0; p < kv_size_old; ++p) {
                uint8_t * cell_ptr = static_cast<uint8_t *>(t->data) + p * row_bytes;
                // Fill with pattern based on position and tensor id
                for (size_t j = 0; j < row_bytes; j += 4) {
                    uint32_t val = (p ^ (tensor_id << 16) ^ 0xA5A5A5A5);
                    std::memcpy(cell_ptr + j, &val, 4);
                }
            }
        };

        if (k && k->data) fill_tensor(k, il * 2);
        if (v && v->data) fill_tensor(v, il * 2 + 1);
    }

    // Take snapshot after filling but before resize
    for (auto & snap : snapshots) {
        snap.bytes.assign(snap.old_data_ptr, snap.old_data_ptr + ggml_nbytes(snap.tensor));
    }

    // Now grow the cache
    const uint32_t new_kv_size = kv_size_old + 8192;  // grow by one allocation unit
    std::fprintf(stdout, "Growing from %u to %u cells...\n", kv_size_old, new_kv_size);
    const bool resized = kv->resize_kv(new_kv_size);
    CHECK(resized, "resize_kv() succeeded");
    if (!resized) {
        return 1;
    }

    // After resize, verify all tensors' data is correct
    const uint8_t * new_base_ptr = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(alloc->get_buffer(ggml_backend_cpu_buffer_type())));
    std::fprintf(stdout, "New buffer: %p\n", (void *)new_base_ptr);

    int errors = 0;
    for (auto & snap : snapshots) {
        ggml_tensor * t = snap.tensor;
        const uint8_t * new_data = static_cast<const uint8_t *>(t->data);
        size_t nbytes = snap.bytes.size();  // pre-resize size - compare that range only

        // Verify bytes match what we captured
        if (std::memcmp(snap.bytes.data(), new_data, nbytes) != 0) {
            std::fprintf(stderr, "MISMATCH in %s (%s):\n", snap.name, snap.is_k ? "K" : "V");
            // Find first differing byte
            for (size_t i = 0; i < nbytes; ++i) {
                if (snap.bytes[i] != new_data[i]) {
                    std::fprintf(stderr, "  First diff at offset %zu: expected %02X got %02X\n", i, snap.bytes[i], new_data[i]);
                    break;
                }
            }
            ++errors;
        }
    }

    CHECK(errors == 0, "all tensor data preserved after resize");

    if (errors > 0) {
        std::fprintf(stderr, "\nFAILED: %d tensors had data corruption\n", errors);
        return 1;
    }

    // Clean up
    llama_memory_free(mem);
    llama_kv_allocator_free(alloc_handle);
    llama_free(ctx);
    llama_model_free(model);

    std::printf("\nAll resize_kv migration tests passed (%d checks, %zu tensors verified).\n", g_checks, snapshots.size());
    return 0;
}
