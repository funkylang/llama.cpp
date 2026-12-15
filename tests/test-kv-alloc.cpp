// CPU test for kv_alloc threading through create_memory() (stream pool mode).
//
// Requires a model path as the first argument; skips cleanly if none is given.
// Uses a dense model (stories15M) to exercise the default llama_kv_cache path and
// confirms the external allocator actually backs the KV buffers end-to-end.
//
// Verifies:
//   1. An external KV allocator is created from the context's own KV layout.
//   2. A secondary memory created with that allocator reports uses_external_buffers().
//   3. The memory's K storage tensor data physically lies inside the allocator's buffer.
//
// This proves item-1 of the stream pool plan: kv_alloc is threaded through create_memory
// and consumed, so a memory built with an external allocator really uses its buffers.

#include <llama.h>
#include "../src/llama-kv-cache.h"
#include "../src/llama-stream-pool.h"

#include <cstdio>
#include <cstdlib>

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

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("no model given - skipping kv-alloc test\n");
        return 0;
    }
    const char * model_path = argv[1];

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    CHECK(model != nullptr, "model loaded");
    if (!model) {
        return 1;
    }

    // Dense small context: takes the default llama_kv_cache path in create_memory.
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 256;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    CHECK(ctx != nullptr, "context created");
    if (!ctx) {
        return 1;
    }

    // Create the external KV allocator from this context's own KV layout.
    const uint32_t n_ctx_seq = llama_n_ctx_seq(ctx);
    void * alloc_handle = llama_context_create_kv_allocator(ctx, n_ctx_seq, "test");
    CHECK(alloc_handle != nullptr, "external KV allocator created");
    if (!alloc_handle) {
        return 1;
    }

    auto * alloc = static_cast<llama_stream_pool_allocator *>(alloc_handle);

    // This test runs on the CPU backend; capture the allocator's CPU buffer.
    ggml_backend_buffer_t ext_buf = alloc->get_buffer(ggml_backend_cpu_buffer_type());
    CHECK(ext_buf != nullptr, "allocator has a CPU buffer");
    if (!ext_buf) {
        return 1;
    }

    const uint8_t * ext_base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(ext_buf));
    const size_t   ext_size  = ggml_backend_buffer_get_size(ext_buf);
    CHECK(ext_base != nullptr && ext_size > 0, "allocator buffer has a base + size");

    // Create a secondary memory backed by the external allocator.
    llama_memory_t mem = llama_memory_create_with_alloc(ctx, alloc_handle);
    CHECK(mem != nullptr, "secondary memory created with allocator");
    if (!mem) {
        return 1;
    }

    auto * kv = static_cast<llama_kv_cache *>(mem);
    CHECK(kv->uses_external_buffers(), "secondary memory uses external (allocator) buffers");

    // The K storage tensors must physically reside inside the allocator's buffer.
    const auto layer_ids = kv->get_layer_ids();
    CHECK(!layer_ids.empty(), "KV cache has layers");
    bool all_in_range = true;
    for (uint32_t il : layer_ids) {
        ggml_tensor * k = kv->get_k_storage(il);
        if (!k || !k->data) {
            all_in_range = false;
            break;
        }
        const uint8_t * kp = static_cast<const uint8_t *>(k->data);
        if (kp < ext_base || kp >= ext_base + ext_size) {
            all_in_range = false;
            break;
        }
    }
    CHECK(all_in_range, "K storage tensors lie inside the allocator's buffer");

    // Free everything in the correct order.
    llama_memory_free(mem);
    llama_kv_allocator_free(alloc_handle);
    llama_free(ctx);
    llama_model_free(model);

    std::printf("\nAll kv-alloc tests passed (%d checks).\n", g_checks);
    return 0;
}
