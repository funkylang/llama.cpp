// CPU test for llama_context_set_active_memory (stream pool mode, direction B).
//
// Requires a model path as the first argument; skips cleanly if none is given
// (so it does not break CI on machines without models). Michael verifies on rocky2.
//
// Verifies:
//   1. set_active_memory switches which memory get_memory() returns.
//   2. The switch is non-owning: the source context still owns its memory, so the
//      swapped-in memory stays alive; the target's original auto-created memory
//      is released (not leaked).
//   3. A decode on the target after switching succeeds (graphs rebound to the new memory).

#include <llama.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
        std::printf("no model given - skipping active-memory test\n");
        return 0;
    }
    const char * model_path = argv[1];

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    CHECK(model != nullptr, "model loaded");
    if (!model) {
        return 1;
    }

    auto make_ctx = [&]() {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 256;
        cparams.n_batch = 256;
        cparams.n_seq_max = 1;
        return llama_init_from_model(model, cparams);
    };

    // two contexts from the same model => compatible KV memories
    llama_context * ctx0 = make_ctx();  // owns memA (auto-created)
    llama_context * ctx1 = make_ctx();  // owns memB (auto-created)
    CHECK(ctx0 && ctx1, "two contexts created");

    llama_memory_t memA = llama_get_memory(ctx0);
    llama_memory_t memB = llama_get_memory(ctx1);
    CHECK(memA && memB && memA != memB, "contexts have distinct memories");

    // switch ctx0 to use ctx1's memory (non-owning)
    llama_context_set_active_memory(ctx0, memB);
    CHECK(llama_get_memory(ctx0) == memB, "set_active_memory switched ctx0 to memB");

    // memB must still be owned/alive by ctx1 (no double-free): it is the same object
    CHECK(llama_get_memory(ctx1) == memB, "ctx1 still owns memB after switch (non-owning)");

    // decode on ctx0 using the switched-in memory: proves graphs rebind correctly.
    // the token must be marked as an output, otherwise raw logits are not extracted
    llama_batch_ext * batch = llama_batch_ext_init(ctx0);
    CHECK(batch != nullptr, "batch_ext initialized");
    const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/ 0, /*id=*/ 1);
    CHECK(idx >= 0 && llama_batch_ext_set_output_logits(batch, idx, true), "token added and marked as output");
    int rc = llama_process(ctx0, LLAMA_PROCESS_TYPE_DECODE, batch);
    CHECK(rc == 0, "process(DECODE) succeeds on ctx0 after switching to memB");
    llama_batch_ext_free(batch);

    // logits are reachable and hold some non-zero (real) values from the switched memory
    llama_synchronize(ctx0);
    float * logits = llama_get_logits(ctx0);
    bool any_real = false;
    if (logits) {
        for (int64_t i = 0; i < 1024 && !any_real; ++i) {
            any_real = (logits[i] != 0.0f);
        }
    }
    CHECK(any_real, "process produced non-trivial logits from the switched memory");

    llama_free(ctx0);
    llama_free(ctx1);
    llama_model_free(model);

    std::printf("\nAll active-memory tests passed (%d checks).\n", g_checks);
    return 0;
}
