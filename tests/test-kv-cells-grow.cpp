// Unit test for llama_kv_cells::grow() - the state-preserving capacity growth used by
// llama_kv_cache::resize_kv().
//
// Regression: resize_kv() previously called cells.resize(new_kv), which runs reset() and
// wiped the cell tracker. The next insert then overwrote migrated KV rows at cell 0 and the
// attention span collapsed -> repeated-token garbage immediately after a grow.
//
// grow() must: keep every live cell's pos/ext/shift/seq metadata AND all sequence trackers
// untouched, pad new cells empty (pos=-1, no seqs, clear bits), and keep seq_bits lazily
// allocated.

#include "../src/llama-kv-cells.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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

struct CellState {
    llama_pos pos;
    int shift;
    llama_kv_cell_ext ext;

    bool operator==(const CellState & o) const {
        return pos == o.pos && shift == o.shift
            && ext.x == o.ext.x && ext.y == o.ext.y && ext.tok == o.ext.tok;
    }
};

// dump everything that is observable through the public API
struct TrackerState {
    uint32_t size = 0;
    uint32_t used_count = 0;
    uint32_t used_max_p1 = 0;
    std::map<uint32_t, CellState> cells;                                   // non-empty cells only
    std::map<int, std::set<std::pair<llama_pos, uint32_t>>> seq_pos_sets;  // only for sequences with cells
};

static TrackerState dump(const llama_kv_cells & c) {
    TrackerState t;
    t.size = c.size();
    t.used_count = c.get_used();
    t.used_max_p1 = c.used_max_p1();

    for (uint32_t i = 0; i < c.size(); ++i) {
        if (!c.is_empty(i)) {
            CellState cs;
            cs.pos = c.pos_get(i);
            cs.shift = c.get_shift(i);
            cs.ext = c.ext_get(i);
            t.cells[i] = cs;
        }
    }

    for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (c.seq_n_cells(s) > 0) {
            t.seq_pos_sets[s].insert(c.seq_pos_get(s).begin(), c.seq_pos_get(s).end());
        }
    }

    return t;
}

int main() {
    const uint32_t N0 = 64;
    const uint32_t N1 = 128;

    // ---- build a non-trivial cache: 9 live cells with pos/shift/ext + 3 sequences
    llama_kv_cells c;
    c.resize(N0);

    const uint32_t used_idxs[9] = { 0, 5, 17, 24, 33, 48, 55, 61, 63 };
    for (uint32_t k = 0; k < 9; ++k) {
        const uint32_t i = used_idxs[k];
        c.pos_set(i, (llama_pos)(k * 7));                       // positions 0,7,14,...
        c.ext_set(i, llama_kv_cell_ext{ (llama_pos)k, (llama_pos)(10 + k), (llama_token)k });
    }

    // sequence membership: overlapping sets on a few cells
    const llama_seq_id S_A = 0, S_B = 2, S_C = 5;
    c.seq_add(0, S_A);
    c.seq_add(5, S_A);
    c.seq_add(17, S_A);
    c.seq_add(24, S_A);
    c.seq_add(24, S_B);   // shared cell (S_A + S_B)
    c.seq_add(33, S_A);
    c.seq_add(48, S_B);
    c.seq_add(55, S_C);
    c.seq_add(61, S_A);
    c.seq_add(63, S_C);

    // shifts on two cells (pos += 3)
    c.pos_add(55, 3);   // 57+... -> 49+? compute: pos 49+? no: pos_set gave k*7 -> 42, +3 = 45... see below
    c.pos_add(63, 3);

    TrackerState before = dump(c);
    CHECK(before.cells.size() == 9, "pre-grow: 9 live cells");
    CHECK(before.used_count == 9, "pre-grow: used count 9");
    CHECK(before.seq_pos_sets.count(S_A) && c.seq_n_cells(S_A) == 6, "pre-grow: S_A on 6 cells");
    CHECK(c.seq_n_cells(S_B) == 2, "pre-grow: S_B on 2 cells");
    CHECK(c.seq_n_cells(S_C) == 2, "pre-grow: S_C on 2 cells");
    CHECK(c.get_has_shift(), "pre-grow: has_shift set");

    // ---- grow: the fix under test
    c.grow(N1);

    TrackerState after = dump(c);
    CHECK(after.size == N1, "post-grow: size is N1");

    // 1. every live cell keeps its metadata, position and sequence membership
    bool cells_ok = (after.cells == before.cells);
    CHECK(cells_ok, "post-grow: all 9 cell states (pos/ext/shift) preserved");
    if (!cells_ok) {
        for (const auto & kv : before.cells) {
            auto it = after.cells.find(kv.first);
            if (it == after.cells.end()) {
                std::fprintf(stderr, "  cell %u LOST\n", kv.first);
            } else if (!(kv.second == it->second)) {
                std::fprintf(stderr, "  cell %u CHANGED (pos %lld -> %lld, shift %d -> %d)\n",
                             kv.first, (long long)kv.second.pos, (long long)it->second.pos,
                             kv.second.shift, it->second.shift);
            }
        }
        return 1;
    }

    // 2. all sequence trackers intact
    bool seqs_ok = (after.seq_pos_sets == before.seq_pos_sets);
    CHECK(seqs_ok, "post-grow: seq_pos sets identical for all sequences");

    // 3. new cells are empty with empty sequence membership
    bool new_empty = true;
    for (uint32_t i = N0; i < N1; ++i) {
        if (!c.is_empty(i)) new_empty = false;
        else {
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (c.seq_has(i, s)) new_empty = false;
            }
        }
    }
    CHECK(new_empty, "post-grow: cells [N0..N1) empty with no sequence bits");

    // 4. high-level invariants unchanged (recomputed from the saved per-seq sets)
    CHECK(c.get_used() == before.used_count, "post-grow: get_used unchanged");
    CHECK(c.used_max_p1() == before.used_max_p1, "post-grow: used_max_p1 unchanged");
    bool minmax_ok = true;
    for (const auto & kv : before.seq_pos_sets) {
        const int s = kv.first;
        const llama_pos min_b = kv.second.begin()->first;
        const llama_pos max_b = kv.second.rbegin()->first;
        if (c.seq_pos_min(s) != min_b || c.seq_pos_max(s) != max_b) minmax_ok = false;
    }
    CHECK(minmax_ok, "post-grow: seq_pos_min/max unchanged for all sequences");

    // 5. grow() is a no-op that stays consistent when called at equal size... (asserts in release)
    // Skip: assert only; just ensure repeated grows keep working.
    c.grow(256);
    TrackerState after2 = dump(c);
    CHECK(after2.cells == before.cells, "double-grow: cells still preserved");
    CHECK(c.size() == 256, "double-grow: size updated");

    // 6. a fresh insert after grow works and never disturbs live cells
    {
        uint32_t free_cell = UINT32_MAX;
        for (uint32_t i = 0; i < c.size(); ++i) if (c.is_empty(i)) { free_cell = i; break; }
        CHECK(free_cell != UINT32_MAX, "post-grow: a free cell exists");
        // the allocator walks empty indices - any live index must be untouched by that walk
        bool live_intact = true;
        for (uint32_t i = 0; i < c.size(); ++i) {
            if (c.is_empty(i)) continue;
            if (!before.cells.count(i)) live_intact = false;
        }
        CHECK(live_intact, "post-grow: walk found no phantom/lost live cells");
        c.pos_set(free_cell, 100);
        CHECK(!c.is_empty(free_cell), "insert after grow works");
        CHECK(c.get_used() == before.used_count + 1, "used count now +1");
    }

    // 7. regression proof: the OLD path (resize) really did wipe state - sanity check that the
    //    test would have caught the bug.
    {
        llama_kv_cells c2;
        c2.resize(N0);
        c2.pos_set(3, 42);
        c2.grow(N1);          // fixed path keeps it...
        CHECK(!c2.is_empty(3) && c2.pos_get(3) == 42, "grow keeps a cell set before the grow");

        llama_kv_cells c3;
        c3.resize(N0);
        c3.pos_set(3, 42);
        c3.resize(N1);        // old buggy path wipes it
        CHECK(c3.is_empty(3), "resize (old path) still resets - test sensitivity confirmed");
    }

    std::printf("\nAll llama_kv_cells::grow() tests passed (%d checks).\n", g_checks);
    return 0;
}
