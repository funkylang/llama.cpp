// CPU test for dynamic KV growth via resize_kv() (stream pool mode).
//
// Requires a model path as the first argument; skips cleanly if none is given.
// This is the correctness gate for the layer-major migration + tallocr-replacement
// in llama_kv_cache::resize_kv(). A wrong offset/padding computation here would
// silently corrupt KV data, so the test checks byte-level continuity across a grow.
//
// Mirrors production stream pool usage: create an external-allocator-backed memory,
// make it the context's active memory (abandoning the auto-created one), decode into
// it at explicit positions, then grow it mid-stream via resize_kv() and verify
// byte-level continuity + re-decode.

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

// Fill the KV cache at positions [pos_0 .. pos_0+n) using a persistent batch with explicit positions.
static bool fill_kv(llama_context * ctx, llama_batch_ext * batch, int32_t tok_base, int n, int pos_0) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/ 0, tok_base + i);
        llama_pos pos = pos_0 + i;  // absolute sequence position
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
            return false;
        }
    }
    llama_batch_ext_set_output_logits(batch, n - 1, true);
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("no model given - skipping kv-alloc-resize test\n");
        return 0;
    }
    const char * model_path = argv[1];

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    CHECK(model != nullptr, "model loaded");
    if (!model) {
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 256;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr, "context created");
    if (!ctx) {
        return 1;
    }

    // Create the external KV allocator and capture its initial buffer.
    void * alloc_handle = llama_context_create_kv_allocator(ctx, 8192, "test");
    CHECK(alloc_handle != nullptr, "external KV allocator created");
    if (!alloc_handle) {
        return 1;
    }

    auto * alloc = static_cast<llama_stream_pool_allocator *>(alloc_handle);
    ggml_backend_buffer_t small_buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    CHECK(small_buf != nullptr, "allocator has a CPU buffer");
    if (!small_buf) {
        return 1;
    }
    const uint8_t * small_base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(small_buf));
    const size_t   small_size  = ggml_backend_buffer_get_size(small_buf);

    // Create the external-allocator-backed memory and make it ACTIVE. This abandons the
    // context's auto-created memory (as production stream pool mode does per slot).
    llama_memory_t mem = llama_memory_create_with_alloc(ctx, alloc_handle);
    CHECK(mem != nullptr, "secondary memory created with allocator");
    if (!mem) {
        return 1;
    }
    llama_context_set_active_memory(ctx, mem);
    CHECK(llama_get_memory(ctx) == mem, "context switched to the external-allocator memory");

    auto * kv = static_cast<llama_kv_cache *>(mem);
    CHECK(kv->uses_external_buffers(), "memory uses external (allocator) buffers");

    // Fill 4 cells of the active cache with explicit positions.
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    CHECK(batch != nullptr, "batch initialized");
    const bool filled = fill_kv(ctx, batch, /*tok_base=*/ 10, /*n=*/ 4, /*pos_0=*/ 0);
    CHECK(filled, "filled 4 KV cells at positions 0..3");
    if (!filled) {
        return 1;
    }
    llama_synchronize(ctx);

    // Capture the K storage base pointer and a few cells' raw bytes BEFORE growth.
    const auto layer_ids = kv->get_layer_ids();
    CHECK(!layer_ids.empty(), "KV cache has layers");
    if (layer_ids.empty()) {
        return 1;
    }

    ggml_tensor * k0 = kv->get_k_storage(layer_ids[0]);
    CHECK(k0 != nullptr && k0->data != nullptr, "K storage tensor accessible pre-grow");
    if (!k0 || !k0->data) {
        return 1;
    }

    const uint8_t * old_base = static_cast<const uint8_t *>(k0->data);
    CHECK(old_base >= small_base && old_base < small_base + small_size,
          "pre-grow K data lies inside the initial buffer");

    // Capture a byte fingerprint of the live KV region: first 3 cells of layer 0's K row.
    const size_t cell_bytes = k0->nb[1];
    const size_t n_capture_cells = 3;
    std::vector<uint8_t> before(cell_bytes * n_capture_cells);
    std::memcpy(before.data(), old_base, before.size());

    // Grow the cache far enough to force a reallocation + migration of live cells.
    // The allocator rounds up to alloc_multiple_cells (8192) so we need > initial allocation.
    const uint32_t new_cells = 20000;
    const bool resized = kv->resize_kv(new_cells);
    CHECK(resized, "resize_kv() growth succeeded");
    if (!resized) {
        return 1;
    }

    // After growth the allocator's CPU buffer must be a NEW, larger region.
    ggml_backend_buffer_t big_buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    const uint8_t * big_base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(big_buf));
    const size_t   big_size  = ggml_backend_buffer_get_size(big_buf);
    CHECK(big_base != nullptr && big_size > small_size, "allocator buffer grew (new + larger)");

    // The K storage tensor must now live in the NEW buffer.
    ggml_tensor * k0_after = kv->get_k_storage(layer_ids[0]);
    const uint8_t * new_base = static_cast<const uint8_t *>(k0_after->data);
    CHECK(new_base >= big_base && new_base < big_base + big_size,
          "post-grow K data lies inside the grown buffer");
    CHECK(new_base != old_base, "K data pointer moved to the new buffer");

    // DATA CONTINUITY: the live KV cells must have been migrated byte-for-byte.
    std::vector<uint8_t> after(cell_bytes * n_capture_cells);
    std::memcpy(after.data(), new_base, after.size());
    CHECK(std::memcmp(before.data(), after.data(), before.size()) == 0,
          "live KV cells preserved across growth (tallocr layout migration)");

    // The grown tensor must reflect the larger cell dimension.
    CHECK(k0_after->ne[1] >= (int64_t)new_cells,
          "post-grow K tensor reports the enlarged cell count");

    // Decode further on the grown cache at a new position: proves graphs rebuild against the
    // new dims and that no dangling pointer / stale stream-view remains.
    const bool more_filled = fill_kv(ctx, batch, /*tok_base=*/ 50, /*n=*/ 1, /*pos_0=*/ 4);
    CHECK(more_filled, "decode succeeds on the grown cache at a fresh position");

    llama_synchronize(ctx);
    float * logits = llama_get_logits(ctx);
    bool any_real = false;
    if (logits) {
        for (int64_t i = 0; i < 1024 && !any_real; ++i) {
            any_real = (logits[i] != 0.0f);
        }
    }
    CHECK(any_real, "post-grow decoding produced non-trivial output");

    // Free in the correct order: batch, active external memory, allocator, context, model.
    llama_batch_ext_free(batch);
    llama_memory_free(mem);
    llama_kv_allocator_free(alloc_handle);
    llama_free(ctx);
    llama_model_free(model);

    std::printf("\nAll kv-alloc-resize tests passed (%d checks).\n", g_checks);
    return 0;
}
