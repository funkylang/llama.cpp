// CPU unit test for llama_stream_pool_buffer (stream pool non-VMM allocator).
// Verifies allocation rounding, the staged-resize contract (exact match = no stage,
// commit/abort semantics), and the Tier-2 detour primitive round-trip on the CPU backend.

#include "../src/llama-stream-pool.h"
#include <ggml-backend.h>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        g_failures++; \
    } else { \
        std::fprintf(stdout, "PASS: %s\n", msg); \
    } \
} while (0)

static void fill_pattern(uint8_t * base, size_t n, uint8_t salt) {
    for (size_t i = 0; i < n; i++) {
        base[i] = (uint8_t)(salt + i * 7u);
    }
}

int main() {
    const ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

    const uint64_t bytes_per_cell   = 1024;          // pretend 1 KiB per token
    const uint32_t multiple         = 8;             // small multiple for the test (design: 8192)
    llama_stream_pool_config cfg;
    cfg.bytes_per_cell       = bytes_per_cell;
    cfg.alloc_multiple_cells = multiple;

    // ---- Test 1: basic alloc rounds up to the multiple ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        bool ok = kv.alloc(5);  // needs round_up(5,8)=8 cells
        CHECK(ok, "alloc(5) succeeds");
        CHECK(kv.base() != nullptr, "base() non-null after alloc");
        CHECK(kv.cells_allocated() == 8, "alloc rounds 5 -> 8 cells (multiple of 8)");
        CHECK(kv.bytes_allocated() == 8u * bytes_per_cell, "bytes_allocated matches cells*cell_size");
    }

    // ---- Test 2: stage_resize to the exact current size stages nothing ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(16), "alloc(16) ok");
        fill_pattern((uint8_t *) kv.base(), kv.bytes_allocated(), 9);
        void * before = kv.base();

        // 10 rounds up to 16 == cells_allocated_: no stage, stable pointer
        CHECK(kv.stage_resize(10), "stage_resize(10) within capacity succeeds");
        CHECK(!kv.has_staged(), "exact match stages nothing");
        CHECK(kv.base() == before, "pointer unchanged on exact-match stage_resize");
        CHECK(kv.cells_allocated() == 16, "capacity unchanged on exact-match stage_resize");
    }

    // ---- Test 3: stage_resize to a larger size stages a replacement; commit promotes ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "alloc(8) ok");
        fill_pattern((uint8_t *) kv.base(), kv.bytes_allocated(), 5);

        CHECK(kv.stage_resize(12), "stage_resize(12) succeeds (rounds to 16)");
        CHECK(kv.has_staged(), "a stage is pending after growing stage_resize");
        CHECK(kv.cells_allocated() == 8, "capacity unchanged while the stage is pending");

        // the consumer (resize_kv) migrates data old->new itself; mimic a minimal copy here
        CHECK(kv.copy_range(kv.staged_buffer(), kv.base_new(), kv.buffer(), kv.base(), kv.bytes_allocated()),
              "copy_range migrates the live bytes into the staged region");
        CHECK(kv.grow_staged_commit(), "commit promotes the staged buffer");
        CHECK(kv.cells_allocated() == 16, "capacity is 16 after commit");
        CHECK(!kv.has_staged(), "no stage pending after commit");

        uint8_t * np = (uint8_t *) kv.base();
        bool preserved = true;
        for (size_t i = 0; i < 8u * bytes_per_cell; i++) {
            if (np[i] != (uint8_t)(5 + i * 7u)) { preserved = false; break; }
        }
        CHECK(preserved, "migrated data intact at the same offsets after commit");
    }

    // ---- Test 4: abort drops the staged buffer, keeps the live one ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "alloc(8) ok");
        void * before = kv.base();

        CHECK(kv.stage_resize(16), "stage_resize(16) succeeds");
        CHECK(kv.has_staged(), "stage pending");
        kv.grow_staged_abort();
        CHECK(!kv.has_staged(), "abort clears the stage");
        CHECK(kv.base() == before, "abort keeps the live region");
        CHECK(kv.cells_allocated() == 8, "capacity unchanged after abort");
    }

    // ---- Test 5: alloc with zero config fails gracefully ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        bool ok = kv.alloc(0);
        CHECK(!ok, "alloc(0) returns false");
    }

    // ---- Test 6: Tier-2 detour primitives (D8 round-trip on the CPU backend) ----
    // evacuate -> detour_stage (frees old, stages larger) -> restore_staged -> commit.
    // Verifies the primitive sequence resize_kv uses when a device cannot stage Tier-1,
    // including the commit guard for an already-freed old region.
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "detour: alloc(8) ok");

        // seed a known pattern across the whole live region
        uint8_t * const p0 = (uint8_t *) kv.base();
        fill_pattern(p0, kv.bytes_allocated(), /*salt=*/11);

        std::vector<uint8_t> staging(kv.bytes_allocated());
        CHECK(kv.evacuate(p0, staging.data(), staging.size()), "detour: evacuate reads the live region");
        bool evac_ok = true;
        for (size_t i = 0; i < staging.size(); i++) {
            if (staging[i] != (uint8_t)(11 + i * 7u)) { evac_ok = false; break; }
        }
        CHECK(evac_ok, "detour: evacuated bytes match the seeded pattern");

        CHECK(kv.detour_stage(16), "detour: detour_stage(16) frees old and stages the replacement");
        CHECK(kv.has_staged(),     "detour: a stage is pending after detour_stage");
        CHECK(kv.detoured(),       "detour: buffer reports the detoured flag");
        CHECK(kv.base() == nullptr, "detour: the live region is gone (old freed before alloc)");

        void * const staged = kv.base_new(); // the pending replacement base
        CHECK(kv.restore_staged(staging.data(), staged, staging.size()), "detour: restore_staged writes host bytes");
        CHECK(kv.grow_staged_commit(), "detour: commit promotes with the old region already freed");
        CHECK(kv.cells_allocated() == 16, "detour: capacity is 16 after commit");

        uint8_t * const p1 = (uint8_t *) kv.base();
        bool preserved = true;
        for (size_t i = 0; i < staging.size(); i++) {
            if (p1[i] != staging[i]) { preserved = false; break; }
        }
        CHECK(preserved, "detour: restored data intact at the same offsets after commit");

        // detour_stage on an empty object is refused (nothing live to evacuate from)
        llama_stream_pool_buffer empty(buft, cfg, "test");
        CHECK(!empty.detour_stage(8), "detour: detour_stage refuses an unallocated buffer");
    }

    if (g_failures == 0) {
        std::printf("\nAll stream pool KV buffer tests passed.\n");
        return 0;
    } else {
        std::printf("\n%d test(s) FAILED\n", g_failures);
        return 1;
    }
}
