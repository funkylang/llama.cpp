// CPU test: KV migration across resize_kv() in NON-UNIFIED (multi-stream) mode.
//
// The single-stream test (test-kv-alloc-resize.cpp) passes, but production stream pool
// runs with n_seq_max>1 corrupt streams >= 1 after a grow. This test fills all three
// streams at distinct positions, grows the pool, and verifies byte-level continuity
// per stream (each stream s lives at offset s*nb[2] in the storage tensor).
//
// Usage: test-kv-alloc-resize-multi <model.gguf>

#include <llama.h>
#include "../src/llama-kv-cache.h"
#include "../src/llama-stream-pool.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

// Fill n cells of stream `seq` at absolute positions [pos_0 .. pos_0+n).
static bool fill_kv(llama_context * ctx, llama_batch_ext * batch, int32_t seq_id, int32_t tok_base, int n, int pos_0) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tok_base + i);
        llama_pos pos = pos_0 + i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    llama_batch_ext_set_output_logits(batch, n - 1, true);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("no model given - skipping kv-alloc-resize-multi test\n");
        return 0;
    }
    const char * model_path = argv[1];

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    CHECK(model != nullptr, "model loaded");
    if (!model) return 1;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 256;
    cparams.n_seq_max = 3;   // non-unified: one stream slice per sequence
    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr, "context created (n_seq_max=3)");
    if (!ctx) return 1;

    void * alloc_handle = llama_context_create_kv_allocator(ctx, 8192, "test");
    CHECK(alloc_handle != nullptr, "external KV allocator created");
    if (!alloc_handle) return 1;

    auto * alloc = static_cast<llama_stream_pool_allocator *>(alloc_handle);
    ggml_backend_buffer_t small_buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    const uint8_t * small_base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(small_buf));
    const size_t   small_size  = ggml_backend_buffer_get_size(small_buf);

    llama_memory_t mem = llama_memory_create_with_alloc(ctx, alloc_handle);
    CHECK(mem != nullptr, "secondary memory created with allocator");
    if (!mem) return 1;
    llama_context_set_active_memory(ctx, mem);
    CHECK(llama_get_memory(ctx) == mem, "context switched to the external-allocator memory");

    auto * kv = static_cast<llama_kv_cache *>(mem);
    CHECK(kv->uses_external_buffers(), "memory uses external (allocator) buffers");
    CHECK(kv->get_n_stream() == 3, "non-unified: n_stream == 3");

    // Fill all three streams at distinct positions.
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    CHECK(batch != nullptr, "batch initialized");
    CHECK(fill_kv(ctx, batch, 0, /*tok_base=*/ 10, /*n=*/ 4, /*pos_0=*/ 0), "filled stream 0 (pos 0..3)");
    CHECK(fill_kv(ctx, batch, 1, /*tok_base=*/ 100, /*n=*/ 3, /*pos_0=*/ 0), "filled stream 1 (pos 0..2)");
    CHECK(fill_kv(ctx, batch, 2, /*tok_base=*/ 200, /*n=*/ 5, /*pos_0=*/ 0), "filled stream 2 (pos 0..4)");
    llama_synchronize(ctx);

    const auto layer_ids = kv->get_layer_ids();
    CHECK(!layer_ids.empty(), "KV cache has layers");
    if (layer_ids.empty()) return 1;

    // ---- Fingerprint each stream's K cells BEFORE growth (layer 0) ----
    ggml_tensor * k0 = kv->get_k_storage(layer_ids[0]);
    const uint8_t * old_base = static_cast<const uint8_t *>(k0->data);
    CHECK(old_base >= small_base && old_base < small_base + small_size,
          "pre-grow K data inside the initial buffer");

    const size_t nb1     = k0->nb[1];          // per-cell byte stride (constant)
    const size_t nb2_old = k0->nb[2];          // per-stream stride before grow
    const int    n_streams = 3;
    const int    cells_per_stream[3] = {4, 3, 5};

    std::vector<std::vector<uint8_t>> before(n_streams);
    for (int s = 0; s < n_streams; ++s) {
        const size_t n = cells_per_stream[s];
        // Cells are not contiguous in memory per stream? No: within a stream, cell j is at
        // s*nb2 + j*nb1. Capture each cell separately (they ARE contiguous along nb1).
        before[s].resize(nb1 * n);
        for (size_t j = 0; j < n; ++j) {
            const uint8_t * src = old_base + size_t(s) * nb2_old + j * nb1;
            std::memcpy(before[s].data() + j * nb1, src, nb1);
        }
    }

    // ---- Grow: forces reallocation + migration of all streams ----
    const uint32_t new_cells = 20000;
    CHECK(kv->resize_kv(new_cells), "resize_kv() growth succeeded");

    ggml_backend_buffer_t big_buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    const uint8_t * big_base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(big_buf));
    const size_t   big_size  = ggml_backend_buffer_get_size(big_buf);
    CHECK(big_size > small_size, "allocator buffer grew (new + larger)");

    ggml_tensor * k0_after = kv->get_k_storage(layer_ids[0]);
    const uint8_t * new_base = static_cast<const uint8_t *>(k0_after->data);
    CHECK(new_base >= big_base && new_base < big_base + big_size,
          "post-grow K data inside the grown buffer");
    CHECK(new_base != old_base, "K data pointer moved to the new buffer");
    const size_t nb2_new = k0_after->nb[2];

    // ---- VERIFY: each stream's cells survive byte-for-byte at their new offsets ----
    for (int s = 0; s < n_streams; ++s) {
        const size_t n = cells_per_stream[s];
        std::vector<uint8_t> after(nb1 * n);
        bool ok = true;
        for (size_t j = 0; j < n; ++j) {
            const uint8_t * src = new_base + size_t(s) * nb2_new + j * nb1;
            std::memcpy(after.data() + j * nb1, src, nb1);
            if (std::memcmp(before[s].data() + j * nb1, after.data() + j * nb1, nb1) != 0) {
                ok = false;
                break;
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "stream %d KV cells preserved across growth", s);
        CHECK(ok, msg);
    }

    // ---- Decode further on each stream: graphs rebuild against new dims ----
    CHECK(fill_kv(ctx, batch, 0, 50, 1, 4), "stream 0 decode at pos 4 after grow");
    CHECK(fill_kv(ctx, batch, 1, 150, 1, 3), "stream 1 decode at pos 3 after grow");
    CHECK(fill_kv(ctx, batch, 2, 250, 1, 5), "stream 2 decode at pos 5 after grow");
    llama_synchronize(ctx);
    float * logits = llama_get_logits(ctx);
    bool any_real = false;
    if (logits) {
        for (int64_t i = 0; i < 1024 && !any_real; ++i) any_real = (logits[i] != 0.0f);
    }
    CHECK(any_real, "post-grow decoding produced non-trivial output");

    llama_batch_ext_free(batch);
    llama_memory_free(mem);
    llama_kv_allocator_free(alloc_handle);
    llama_free(ctx);
    llama_model_free(model);

    std::printf("\nAll kv-alloc-resize-multi tests passed (%d checks).\n", g_checks);
    return 0;
}
