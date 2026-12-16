// CPU unit test for llama_stream_pool_buffer (stream pool non-VMM allocator).
// Verifies allocation rounding, data preservation across grow_to, pointer behaviour,
// and usage tracking on the CPU backend.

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
        CHECK(kv.cells_used() == 0, "cells_used starts at 0");
    }

    // ---- Test 2: grow_to preserves data (Tier 1 path) ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "alloc(8) ok");
        uint8_t * p0 = (uint8_t *) kv.base();

        // fill a known pattern into 4 used cells and mark them used
        kv.set_cells_used(4);
        fill_pattern(p0, kv.bytes_used(), /*salt=*/3);

        void * old_base = kv.base();
        CHECK(kv.grow_to(16), "grow_to(16) succeeds");
        // capacity should now be 16 cells
        CHECK(kv.cells_allocated() == 16, "cells_allocated is 16 after grow_to(16)");
        // pointer may move (realloc); if it did, data must have been copied
        void * new_base = kv.base();

        uint8_t * np = (uint8_t *) new_base;
        bool preserved = true;
        for (size_t i = 0; i < kv.bytes_used(); i++) {
            if (np[i] != (uint8_t)(3 + i * 7u)) { preserved = false; break; }
        }
        CHECK(preserved, "grow_to(16) preserves existing data pattern");
        (void) old_base;
    }

    // ---- Test 3: grow_to that already fits is a no-op (no realloc, stable pointer) ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(16), "alloc(16) ok");
        kv.set_cells_used(4);
        fill_pattern((uint8_t *) kv.base(), kv.bytes_used(), 9);
        void * before = kv.base();

        bool ok = kv.grow_to(10);  // 10 < 16 capacity, already fits
        CHECK(ok, "grow_to(10) within existing capacity succeeds");
        CHECK(kv.base() == before, "pointer unchanged when already fitting (no realloc)");
        CHECK(kv.cells_allocated() == 16, "capacity unchanged on no-op grow");
    }

    // ---- Test 4: repeated growth with data integrity each step ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "alloc(8) ok for multi-growth test");
        // keep 2 cells of meaningful data alive across several grows
        kv.set_cells_used(2);
        fill_pattern((uint8_t *) kv.base(), kv.bytes_used(), 42);

        bool all_ok = true;
        all_ok &= kv.grow_to(8);   // fits (8<=8) no-op
        all_ok &= kv.grow_to(9);   // ->16, realloc
        all_ok &= kv.grow_to(30);  // ->32, realloc
        all_ok &= kv.grow_to(40);  // ->40, realloc
        CHECK(all_ok, "successive grow_to calls all succeed");

        uint8_t * np = (uint8_t *) kv.base();
        bool preserved = true;
        for (size_t i = 0; i < kv.bytes_used(); i++) {
            if (np[i] != (uint8_t)(42 + i * 7u)) { preserved = false; break; }
        }
        CHECK(preserved, "seed data still intact after multiple grows");
        CHECK(kv.cells_allocated() == 40, "final capacity is 40 cells");
    }

    // ---- Test 5: bytes_used reflects set_cells_used ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        CHECK(kv.alloc(8), "alloc ok");
        kv.set_cells_used(3);
        CHECK(kv.bytes_used() == 3u * bytes_per_cell, "bytes_used == 3*cell_size after set_cells_used(3)");
    }

    // ---- Test 6: alloc with zero config fails gracefully ----
    {
        llama_stream_pool_buffer kv(buft, cfg, "test");
        bool ok = kv.alloc(0);
        CHECK(!ok, "alloc(0) returns false");
    }

    // ---- Test 7: Tier-2 detour primitives (D8 round-trip on the CPU backend) ----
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
