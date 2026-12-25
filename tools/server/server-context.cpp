#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-slot-table.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"
#include "../../src/llama-stream-pool.h"  // for stream KV allocator support

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>


// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// ============================================================================
// stream_status lifecycle events (negotiated by the client per request)
// ============================================================================
// For streaming requests that set "stream_status": true, the server emits
// lifecycle states as SSE COMMENT lines carrying single-line JSON:
//
//     : {"state":"queued","task_id":42,"wait_ms":1500}
//     : {"state":"prefill","task_id":42,"total":51200,"cache":0,"processed":512,"time_ms":1420}
//     : {"state":"generating","task_id":42}
//     : {"state":"error","task_id":42,"message":"..."}   (terminal, then close)
//
// Comments are part of the SSE protocol but NOT data events: strict OpenAI
// clients ignore them entirely (the same mechanism the bare ":\n\n" pings
// already rely on), so clients that do not negotiate the flag see zero change.
//
// HTTP-200 is committed BEFORE the first result for these requests, which fixes
// the silent-queue timeout class: a queued request now produces traffic from
// t=0. The cost (accepted by negotiation): errors that would have been a
// non-stream JSON response must instead ride INSIDE the stream as the terminal
// error event above — early-200 gives up the "first error is non-stream"
// invariant by design.
//
// Threading discipline: the emitter state below holds REQUEST-OWNED fields only
// (task id, timing, last progress payload copied out of a result). It never
// references slots, pools or queue internals; fleet-level counts are not
// available to the HTTP thread and are deliberately absent from v0 events.

struct stream_status_state {
    int     task_id       = -1;  // first task id of the request (event payload)
    int     interval_s    = 5;   // repeat cadence while waiting (-1 = edge event only)
    int64_t start_ms      = 0;   // acceptance time -> queued events carry wait_ms
    int64_t last_emit_ms  = 0;   // pacing for prefill repeats (0 = none emitted yet)
    int     phase         = 0;   // 0 = queued, 1 = prefill, 2 = generating
    json    last_progress;       // latest prompt_progress payload (prefill repeats)
};

// one status event as an SSE comment line; json::dump() is single-line by default
static std::string stream_status_event(const json & ev) {
    return ": " + ev.dump() + "\n\n";
}

// Stream mode: create per-slot KV backing for one context — n_parallel allocators
// (sized from THAT context's own KV layout; initial_cells = 0 means full pool size) plus
// one allocator-backed memory each. Common to the main and the draft/MTP contexts so
// both are relocated per prompt. The caller owns the returned objects (release them in
// reverse order: memories first, then allocators). With optional=true, a context without
// an independent KV cache (e.g. shared-memory MTP reading the target's KV) is skipped
// instead of failing.
// Stream mode support. Plain data describing the per-slot external KV backing; kept at
// file scope so the lazy-creation helper (below) can reference it before server_context_impl.
// When kv_cache_mode == STREAM, each slot gets its own allocator + memory, created lazily
// on first use (stream_pool_ensure_slot_backing) and switched per prompt in lockstep for both contexts.
// Stream mode (per-sequence pools): all KV access goes through seq_id 0 of the slot's own pool,
// so server slot ids must never reach the KV layer as seq_ids there; in every other mode each
// slot keeps its own seq_id as before.
static inline llama_seq_id kv_seq_of(int slot_id, llama_context * ctx) {
    return (ctx && llama_n_seq_max(ctx) <= 1) ? 0 : slot_id;
}

struct stream_mode_state {
    bool enabled = false;

    // Per-device allocators (one per buffer type/GPU)
    std::vector<std::unique_ptr<llama_stream_pool_allocator>> allocators;

    // Per-slot memories (one per server_slot), using public API type
    std::vector<llama_memory_t> slot_memories;

    // MTP (draft) context backing — same shape as above, created and sized in lockstep
    // via the same common helper so draft pools track the main pools.
    std::vector<std::unique_ptr<llama_stream_pool_allocator>> allocators_dft;
    std::vector<llama_memory_t> slot_memories_dft;

    // Separate allocator for the indexer cache (Qwen4 etc.) to avoid buffer overlap with main KV.
    // Created and managed alongside the main allocators for stream mode.
    std::vector<std::unique_ptr<llama_stream_pool_allocator>> allocators_idx;

    // Same, for the draft/MTP context's indexer cache: its mem_idx needs a dedicated pool too,
    // otherwise it falls back to internal allocation and fails lockstep resize with mem_attn.
    std::vector<std::unique_ptr<llama_stream_pool_allocator>> allocators_dft_idx;

    // Last-reported per-stream allocated size (rows/stream) for the [KV-SUMMARY] change
    // detector. 0 = slot unbacked or never reported. The summary emits ONLY when this
    // differs from the current state, so the line appears exactly at allocation changes.
    std::vector<uint32_t> kv_reported_rows;

    // Current active slot index (for tracking which memory is bound)
    int32_t active_slot = -1;

    // Sticky scheduler: lock onto a slot and keep serving it (prefill + generation)
    // until its generation stops for any reason, then pick the next slot with pending
    // work. Stream mode never mixes slots in one llama_process — each round builds
    // the batch for the focused slot only (see pre_decode / update_slots).
    int32_t sched_current = -1;   // locked slot, or -1 when none

    // Round-robin position for selecting next active slot
    int32_t rr_next = 0;          // index to start round-robin search from

    // Timeslice bookkeeping: ggml_time_ms() of the last (re)selection of sched_current.
    // A slot holding the lock longer than SCHED_SLICE_MS yields to the next live-work
    // slot even mid-generation, so no single stream can monopolize the server under
    // contention (2026-12-25: with lock-hold-only scheduling one stream ran at ~99.9%
    // while the others were starved; an earlier priority-preemption attempt chopped
    // fragile streams to death instead - fixed quanta, never arrival-frequency).
    int64_t sched_lock_since_ms = 0;
};

// Scheduler timeslice quantum: max continuous lock hold per slot while other slots have
// live work. 1 s amortizes the per-switch rebind cost over real work while bounding any
// stream's wait behind others to ~(n_live - 1) seconds (Fortuna's 36 s starvation becomes
// <= a few hundred ms with typical slot counts). A single active stream is never sliced
// (rotation only fires when n_live > 1), so lone work runs at full speed.
static constexpr int64_t SCHED_SLICE_MS = 1000;

// Stream pool admission sizing: cells required for a prompt = round_up(prompt + headroom, chunk).
// Used both when a stream's pools are first created and when later prompts outgrow them; the
// decode path grows in the same chunks if generation exhausts the pool. The chunk is the
// configured --kv-chunk-size (params_base.kv_chunk_size); callers pass it explicitly so there
// is no second hardcoded source of truth.
static uint32_t stream_pool_required_cells(uint32_t n_prompt, uint32_t n_chunk) {
    const uint32_t n_headroom = 4096;
    return (((n_prompt + n_headroom) + n_chunk - 1) / n_chunk) * n_chunk;
}

// Emit [KV-SUMMARY] ONLY when some stream's allocated buffer size changed since the
// last report (Michael, 2026-12-21): one number per stream — all pools of a stream
// (main/idx/draft/draft-idx) are lockstep-equal in rows, so a single size suffices —
// summed as A + B + ... + E = T. Change detection lives in sp.kv_reported_rows; the
// caller polls after admission resizes and at the end of every update_slots() round
// (decode-time growth inside libllama is invisible until the next poll).
static void server_kv_summary_check(stream_mode_state & sp) {
    bool changed = false;

    for (size_t i = 0; i < sp.slot_memories.size(); i++) {
        const uint32_t rows = sp.slot_memories[i]
                ? llama_memory_kv_rows_allocated(sp.slot_memories[i]) : 0;
        if (i >= sp.kv_reported_rows.size() || sp.kv_reported_rows[i] != rows) {
            changed = true;
        }
    }
    if (!changed) {
        return;
    }

    // Build the A + B + ... = T line from the CURRENT state, then record it.
    std::string parts;
    uint64_t total = 0;
    uint32_t n_streams = 0;

    sp.kv_reported_rows.assign(sp.slot_memories.size(), 0);
    for (size_t i = 0; i < sp.slot_memories.size(); i++) {
        const uint32_t rows = sp.slot_memories[i]
                ? llama_memory_kv_rows_allocated(sp.slot_memories[i]) : 0;
        sp.kv_reported_rows[i] = rows;
        if (rows == 0) {
            continue; // unbacked slot: not part of the sum
        }
        char buf[32];
        snprintf(buf, sizeof(buf), "%s%lluK", parts.empty() ? "" : " + ",
                (unsigned long long)(rows / 1024));
        parts += buf;
        total += rows;
        n_streams++;
    }

    if (n_streams == 0) {
        SRV_WRN("[KV-SUMMARY] no backed streams\n");
        return;
    }

    SRV_WRN("[KV-SUMMARY] %s = %lluK cells (%u stream%s)\n",
            parts.c_str(), (unsigned long long)(total / 1024),
            n_streams, n_streams > 1 ? "s" : "");
}

// Stream mode: create the KV backing (one allocator + one memory) for a single slot,
// lazily on its first assignment. Backs both the main and the draft/MTP context in lockstep
// with capacity taken from the stream's initial prompt (n_cells, see
// stream_pool_required_cells); pools only ever grow afterwards. The allocators are sized from
// each context's persisted bytes-per-cell (independent of any live pool — realloc-NULL style),
// so they can be created after the internal measurement pool has been released. `sp` vectors
// must already be resized; a non-null slot_memories[i] means that slot is already backed
// (nothing to do).
static bool stream_pool_ensure_slot_backing(
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
                    int i_slot,
            uint32_t n_cells,
                stream_mode_state & sp) {
    // Allocation failures inside memory construction THROW (llama_memory_bufs::emplace ->
    // std::runtime_error "failed to allocate buffer for kv cache"). An uncaught throw here
    // terminated the decode-loop thread and took down the whole server with all warm state
    // (2026-12-25 crash: draft-idx OOM on ROCm2 during a cache-restore backing creation,
    // 176 MiB short while the aggregate precheck had passed on the 3-device sum). Catch,
    // roll back everything THIS call created (reverse order: memory objects first, then the
    // allocators that own their device buffers), and report false so the caller fails just
    // the task. Pre-existing backings of other slots are untouched.
    bool main_created = false;
    bool dft_started  = false;

    try {
        // main context backing
        if (!sp.slot_memories[i_slot]) {
            void * handle = llama_context_create_kv_allocator(ctx_tgt, n_cells, "main");
            if (!handle) {
                SRV_ERR("stream: failed to create KV allocator for slot %d\n", i_slot);
                return false;
            }

            sp.allocators[i_slot].reset(static_cast<llama_stream_pool_allocator *>(handle));

            // Create a separate idx allocator for Qwen4/hybrid_idx models if needed.
            // Returns nullptr if this model has no indexer cache (non-Qwen4).
            void * idx_handle = llama_context_create_kv_allocator_idx(ctx_tgt, n_cells, "main-idx");
            sp.allocators_idx[i_slot].reset(static_cast<llama_stream_pool_allocator *>(idx_handle));

            if (sp.allocators_idx[i_slot]) {
                // Use the two-allocator variant for hybrid_idx models.
                sp.slot_memories[i_slot] = llama_memory_create_with_allocs(
                    ctx_tgt, sp.allocators[i_slot].get(), sp.allocators_idx[i_slot].get());

                SRV_INF("stream: slot %d main+idx backing created lazily (%u cells, ~%.0f MiB total)\n",
                        i_slot, sp.allocators[i_slot]->cells_allocated(),
                        (double)(sp.allocators[i_slot]->total_bytes() + sp.allocators_idx[i_slot]->total_bytes()) / (1024.0 * 1024.0));
            } else {
                // Standard single-allocator creation for non-hybrid_idx models.
                sp.slot_memories[i_slot] = llama_memory_create_with_alloc(
                    ctx_tgt, sp.allocators[i_slot].get());

                SRV_INF("stream: slot %d main backing created lazily (%u cells, ~%.0f MiB)\n",
                        i_slot, sp.allocators[i_slot]->cells_allocated(),
                        (double)sp.allocators[i_slot]->total_bytes() / (1024.0 * 1024.0));
            }

            if (!sp.slot_memories[i_slot]) {
                SRV_ERR("stream: failed to create KV memory for slot %d\n", i_slot);
                sp.allocators[i_slot].reset();
                sp.allocators_idx[i_slot].reset();
                return false;
            }
            main_created = true;
        }

        // draft/MTP context backing (lockstep; skipped when there is no independent draft KV)
        if (ctx_dft && i_slot < (int32_t)sp.slot_memories_dft.size() && !sp.slot_memories_dft[i_slot]) {
            dft_started = true;
            void * handle = llama_context_create_kv_allocator(ctx_dft, n_cells, "draft");
            if (!handle) {
                SRV_INF("stream: draft has no independent KV cache for slot %d - skipping\n", i_slot);
                return true;
            }

            sp.allocators_dft[i_slot].reset(static_cast<llama_stream_pool_allocator *>(handle));

            // A hybrid_idx draft context (Qwen4 MTP) also needs a separate idx allocator, or its
            // mem_idx falls back to internal allocation and fails lockstep resize with mem_attn.
            void * dft_idx_handle = llama_context_create_kv_allocator_idx(ctx_dft, n_cells, "draft-idx");
            sp.allocators_dft_idx[i_slot].reset(static_cast<llama_stream_pool_allocator *>(dft_idx_handle));

            if (sp.allocators_dft_idx[i_slot]) {
                sp.slot_memories_dft[i_slot] = llama_memory_create_with_allocs(
                    ctx_dft, sp.allocators_dft[i_slot].get(), sp.allocators_dft_idx[i_slot].get());
            } else {
                sp.slot_memories_dft[i_slot] = llama_memory_create_with_alloc(ctx_dft, sp.allocators_dft[i_slot].get());
            }
            if (!sp.slot_memories_dft[i_slot]) {
                SRV_ERR("stream: failed to create draft KV memory for slot %d\n", i_slot);
                sp.allocators_dft[i_slot].reset();
                sp.allocators_dft_idx[i_slot].reset();
                return false;
            }

            const double dft_bytes = sp.allocators_dft[i_slot]->total_bytes() +
                (sp.allocators_dft_idx[i_slot] ? sp.allocators_dft_idx[i_slot]->total_bytes() : 0.0);
            SRV_INF("stream: slot %d draft backing created lazily (%u cells, ~%.0f MiB%s)\n",
                    i_slot, sp.allocators_dft[i_slot]->cells_allocated(),
                    dft_bytes / (1024.0 * 1024.0),
                    sp.allocators_dft_idx[i_slot] ? " (incl. idx)" : "");
        }

        return true;
    } catch (const std::exception & e) {
        SRV_ERR("[BACKING-FAIL] stream: slot %d backing creation failed (%s) - rolling back this call's partial state\n",
                i_slot, e.what());
        if (dft_started) {
            if (sp.slot_memories_dft[i_slot]) {
                llama_memory_free(sp.slot_memories_dft[i_slot]);
                sp.slot_memories_dft[i_slot] = nullptr;
            }
            sp.allocators_dft_idx[i_slot].reset();
            sp.allocators_dft[i_slot].reset();
        }
        if (main_created) {
            if (sp.slot_memories[i_slot]) {
                llama_memory_free(sp.slot_memories[i_slot]);
                sp.slot_memories[i_slot] = nullptr;
            }
            sp.allocators_idx[i_slot].reset();
            sp.allocators[i_slot].reset();
        }
        return false;
    }
}

// Stream mode: bind the contexts to `i_slot`'s per-slot pool so KV/SSM/SWA state ops target it.
// Idempotent — no-op when already bound. Lazily creates the slot's backing on first activation.
// The prompt-cache save/restore path (prompt_save / restore_entry) reads/writes through the
// context's ACTIVE memory at seq 0, so it must run with this slot bound; otherwise it would hit
// whatever pool was last active (the previous round's focused slot). Main and draft/MTP contexts
// switch in lockstep. The batch/spec captured the prior active memory and are re-pointed because
// set_active_memory invalidates it underneath them (see update_slots).
static bool stream_ensure_active_slot(
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
    common_speculative * spec,
       llama_batch_ext * batch_view,
               int i_slot,
               int i_task,
        uint32_t n_cells,
            stream_mode_state & sp) {
    if (i_slot < 0 || i_slot == sp.active_slot) {
        return true; // nothing to bind / already bound
    }

    if (!sp.slot_memories[i_slot]) {
        if (!stream_pool_ensure_slot_backing(ctx_tgt, ctx_dft, i_slot, n_cells, sp)) {
            return false;
        }
        if (!sp.slot_memories[i_slot]) {
            return true; // no independent KV cache (e.g. shared-memory MTP): nothing to bind
        }
    }

    llama_context_set_active_memory(ctx_tgt, sp.slot_memories[i_slot]);
    if (batch_view) {
        llama_batch_ext_set_mem(batch_view, llama_get_memory(ctx_tgt));
    }

    if (ctx_dft && i_slot < (int32_t)sp.slot_memories_dft.size() && sp.slot_memories_dft[i_slot]) {
        llama_context_set_active_memory(ctx_dft, sp.slot_memories_dft[i_slot]);
        if (spec) {
            common_speculative_sync_batch_mem(spec, llama_get_memory(ctx_dft));
        }
    }

    SRV_INF("stream: active memory bound to slot %d (task %d)\n", i_slot, i_task);
    sp.active_slot = i_slot;
    return true;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
        params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// ---------------------------------------------------------------------------
// Free-VRAM source of truth (2026-12-25 root cause)
// ---------------------------------------------------------------------------
// The runtime APIs (hipMemGetInfo via ggml_backend_dev_memory) drifted from the
// kernel driver's accounting on ROCm under sustained memory churn: after ~1 h of
// grow/shrink/evict cycles the server reported 1 MiB free on a card that had
// ~11 GB actually free (sysfs and rocm-smi agreed with each other; allocations
// kept succeeding). Every admission decision trusted the runtime number, so a
// 503 storm followed while real VRAM was available.
//
// Fix: read the driver's own accounting from Linux sysfs
// (/sys/class/drm/cardN/device/mem_info_vram_{used,total} - exactly what
// rocm-smi reads), matched to backend devices by PCI bus id
// (ggml_backend_dev_props.device_id, "domain:bus:device.function"). The runtime
// number is kept only for comparison logging ([VRAM-PROBE] shows both).
// Non-Linux or unmapped devices fall back to the runtime API as before.
struct server_sysfs_vram_entry {
    size_t used  = 0;
    size_t total = 0;
};

static bool server_sysfs_vram_scan(std::map<std::string, server_sysfs_vram_entry> & out) {
#ifdef __linux__
    std::error_code ec;
    const auto root = std::filesystem::directory_iterator("/sys/class/drm", ec);
    if (ec) {
        return false;
    }
    bool any = false;
    for (const auto & card : root) {
        const std::string name = card.path().filename().string();
        if (name.rfind("card", 0) != 0) {
            continue; // not a DRM card node
        }
        // cardN/device is a symlink to the PCI device dir: .../0000:03:00.0
        std::error_code ec2;
        const auto target = std::filesystem::read_symlink(card.path() / "device", ec2);
        if (ec2) {
            continue;
        }
        std::string pci = target.filename().string();
        for (char & c : pci) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        const auto p_used  = card.path() / "device" / "mem_info_vram_used";
        const auto p_total = card.path() / "device" / "mem_info_vram_total";
        std::ifstream f_used(p_used), f_total(p_total);
        if (!f_used || !f_total) {
            continue; // no VRAM accounting on this card (iGPU / non-GPU DRM node)
        }
        unsigned long long used = 0, total = 0;
        if (!(f_used >> used) || !(f_total >> total)) {
            continue;
        }
        out[pci] = server_sysfs_vram_entry{ (size_t) used, (size_t) total };
        any = true;
    }
    return any;
#else
    (void) out;
    return false;
#endif
}

// Free VRAM bytes for one backend device. Prefers the kernel driver's sysfs
// accounting (*from_sysfs true); falls back to the runtime API
// (ggml_backend_dev_memory) otherwise. BOTH values are always reported via
// *sysfs_free / *runtime_free so every log site can show them side by side
// (the 2026-12-25 drift was only visible by comparing the two). Note: several
// backend devices sharing one physical GPU (virtual devices) would each see
// the full card free amount - acceptable for our 1:1 deployments; the runtime
// path divides by share_count.
static size_t server_dev_free_bytes(ggml_backend_dev_t dev,
                                    const std::map<std::string, server_sysfs_vram_entry> & sysfs_vram,
                                    size_t * sysfs_free,
                                    size_t * runtime_free,
                                    bool * from_sysfs) {
    *sysfs_free   = 0;
    *runtime_free = 0;
    *from_sysfs   = false;

    // runtime API value (also the fallback)
    size_t rt_free = 0, rt_total = 0;
    ggml_backend_dev_memory(dev, &rt_free, &rt_total);
    *runtime_free = rt_free;

#ifdef __linux__
    if (!sysfs_vram.empty()) {
        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (props.device_id) {
            std::string pci = props.device_id;
            for (char & c : pci) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            const auto it = sysfs_vram.find(pci);
            if (it != sysfs_vram.end() && it->second.total > 0) {
                *from_sysfs = true;
                const size_t used = std::min(it->second.used, it->second.total);
                *sysfs_free = it->second.total - used;
                return *sysfs_free;
            }
        }
    }
#else
    (void) sysfs_vram;
#endif
    return rt_free;
}

// Total usable free VRAM across GPU devices with the keep-free reserve applied.
// Single source of truth for the [VRAM-PRECHECK] numbers; /status reports the same
// quantity so schedulers never see a view that diverges from admission's.
static std::pair<size_t, int> server_vram_available_with_reserve(float keep_free_ratio) {
    // keep_free_ratio < 0 means --keep-free was not set, treat as 0
    const float ratio = std::max(0.0f, keep_free_ratio);

    std::map<std::string, server_sysfs_vram_entry> sysfs_vram;
    server_sysfs_vram_scan(sysfs_vram);

    size_t total_available_with_reserve = 0;
    int n_devices_checked = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto & dev = ggml_backend_dev_get(i);

        const auto t = ggml_backend_dev_type(dev);
        // Only check GPU devices (Vulkan, CUDA, SYCL, etc.)
        if (t == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }

        size_t sysfs_free = 0;
        size_t runtime_free = 0;
        bool from_sysfs = false;
        const size_t free_bytes = server_dev_free_bytes(dev, sysfs_vram, &sysfs_free, &runtime_free, &from_sysfs);

        // Apply keep-free reserve: available = free * (1 - ratio)
        const float available_factor = 1.0f - ratio;
        const size_t available_bytes = static_cast<size_t>(static_cast<float>(free_bytes) * available_factor);

        total_available_with_reserve += available_bytes;
        ++n_devices_checked;

        // Both free-VRAM sources per device at INFO (Michael, 2026-12-25): the aggregate
        // path (fresh slots / cache-restore selection) must show the sysfs-vs-runtime
        // comparison too, not only the per-device probe - the drift was invisible here.
        SRV_INF("  device %zu (%s): sysfs_free=%.0f MiB, runtime_free=%.0f MiB -> using %s: %.0f MiB, available=%.0f MiB (keep_free=%.3f)\n",
                i, ggml_backend_dev_name(dev),
                (double)sysfs_free / (1024.0 * 1024.0),
                (double)runtime_free / (1024.0 * 1024.0),
                from_sysfs ? "sysfs" : "runtime",
                (double)free_bytes / (1024.0 * 1024.0),
                (double)available_bytes / (1024.0 * 1024.0),
                ratio);
    }

    return { total_available_with_reserve, n_devices_checked };
}

// Check if an allocation of the specified size will fit in available VRAM
// considering the keep_free_ratio reserve. Logs the decision for observability.
static bool server_check_vram_available(float keep_free_ratio, size_t bytes_needed) {
    if (bytes_needed == 0) {
        return true; // nothing to allocate
    }

    const float ratio = std::max(0.0f, keep_free_ratio);

    const auto [total_available_with_reserve, n_devices_checked] = server_vram_available_with_reserve(ratio);

    // No GPU devices at all (CPU-only build/host): the VRAM question does not apply -
    // host RAM is effectively unbounded here and the real growth refusal happens at
    // the allocation site. Checking would fail every task vacuously on CPU agents.
    if (n_devices_checked == 0) {
        SRV_TRC("[VRAM-PRECHECK] no GPU devices: %zu bytes needed, check skipped (CPU-only)\n", bytes_needed);
        return true;
    }

    const bool fits = total_available_with_reserve >= bytes_needed;

    SRV_INF("[VRAM-PRECHECK] needed=%.2f MiB, available_with_reserve=%.2f MiB across %d devices (keep_free=%.3f): %s\n",
            (double)bytes_needed / (1024.0 * 1024.0),
            (double)total_available_with_reserve / (1024.0 * 1024.0),
            n_devices_checked,
            ratio,
            fits ? "OK" : "WOULD FAIL");

    return fits;
}

// Host RAM currently available to this process (MemAvailable, Linux). 0 when unknown —
// callers treat "unknown" as "not coverable" so the decision falls back to the safe path.
// First-pass gate input for the Tier-2 detour verdict (per-buffer-ram-detour-concept.txt
// D5); the full --cache-ram budget accounting with prompt-cache eviction as the pressure
// valve arrives with the startup-gate step (E).
static size_t server_host_ram_available() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    std::string unit;
    size_t kib = 0;
    while (f >> key >> kib) {
        std::getline(f, unit); // consume the rest of the line ("kB")
        if (key == "MemAvailable:") {
            return kib * 1024;
        }
    }
#endif
    return 0;
}

// Per-device VRAM fit for a stream-pool grow (per-buffer-ram-detour-concept.txt D5/D7,
// hardened after the 2026-12-22 capacity deadlock: concepts/precheck-deadlock-2026-12-22.txt).
//
// The aggregate check above cannot see per-device scarcity: a grow OOMs when ONE device
// cannot hold its share of the new region even though the total free across devices looks
// sufficient (observed 2026-12-16: ROCm1 needed 7.5 GB for its main-pool share). This
// check prices every (pool, device) pair individually:
//
//   - Pools resize sequentially; during pool P's staging, P's FULL new region must fit on
//     every device it spans — the old region stays resident until commit. After the commit
//     the net consumption is only the marginal rows (need - have), which is what later
//     pools still see as free.
//   - Within one pool the devices stage together and commit all-or-nothing: if ANY device
//     of the pool is short, that pool takes the Tier-2 detour path instead — and its
//     device-side delta feasibility is checked HERE (free-after-reserve >= growth delta,
//     deducted sequentially as pairs are planned), so a "RAM detour expected" admission
//     is keepable by construction. A detour that would miss by the leftover is exactly
//     the near-miss class this prevents: the caller evicts or refuses instead.
//   - Each pool is priced against its OWN allocated rows (main pair vs draft pair): the
//     four pools diverge after any declined resize (a committed main grow plus a rolled-
//     back draft pair was precisely the 2026-12-22 deadlock state), and a single handle's
//     row count once made a draft-short row read as "warm-resume, no growth".
//   - CPU-resident pairs are skipped (host RAM is not the contended resource — same guard
//     as the aggregate check).
struct server_vram_fit {
    bool        all_fit  = true; // every resizing pool fits on every device it spans
    size_t      shadow_bytes = 0; // live bytes the SHORT pairs would evacuate if they detour (host RAM need)
    // Device-side feasibility of the Tier-2 plan: a detour GROW frees the old region
    // and then allocates a LARGER new one, so success needs free-after-reserve >= delta
    // per short pair (the freed bytes can never cover their own delta). When this is
    // set, a "RAM detour expected" admission would be a near-miss by construction —
    // the caller must evict or refuse instead (2026-12-22 production deadlock:
    // draft-idx missed its detour alloc by exactly the 16 MiB growth delta).
    bool        detour_infeasible = false;
    std::string failures;        // one line per short pair, for the log
};

static server_vram_fit server_check_vram_per_device(
        float keep_free_ratio,
        uint32_t need_rows,     // chunk-rounded rows the pools must reach (prompt + headroom)
        uint32_t have_rows_main, // rows the main memory pair (main + main-idx) holds
        uint32_t have_rows_draft,// rows the draft memory pair (draft + draft-idx) holds
        const std::vector<std::pair<const char *, const llama_stream_pool_allocator *>> & pools) {

    server_vram_fit res;

    const float ratio = std::max(0.0f, keep_free_ratio);
    bool any_growth = false;

    // remaining usable free VRAM per GPU device (keep-free reserve applied).
    // Source of truth: kernel driver sysfs accounting (see server_sysfs_vram_scan);
    // runtime API only as fallback / divergence logging.
    std::map<std::string, server_sysfs_vram_entry> sysfs_vram;
    server_sysfs_vram_scan(sysfs_vram);

    std::map<ggml_backend_dev_t, size_t> free_rem;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto & dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        size_t sysfs_free = 0;
        size_t runtime_free = 0;
        bool from_sysfs = false;
        const size_t free_bytes = server_dev_free_bytes(dev, sysfs_vram, &sysfs_free, &runtime_free, &from_sysfs);
        free_rem[dev] = static_cast<size_t>(static_cast<float>(free_bytes) * (1.0f - ratio));
        // [VRAM-PROBE] both sources side by side: the 2026-12-25 503 storm was caused by
        // the runtime number (hipMemGetInfo) drifting to ~1 MiB free on ROCm2 while the
        // kernel driver (sysfs, = rocm-smi) showed ~11 GB free. sysfs drives the decision;
        // the runtime value is logged so divergence stays visible during rollout.
        LOG_INF("[VRAM-PROBE] %s: sysfs_free=%.0f MiB, runtime_free=%.0f MiB -> using %s: %.0f MiB, after_reserve=%.0f MiB (keep_free=%.3f)\n",
                ggml_backend_dev_name(dev),
                (double)sysfs_free / (1024.0 * 1024.0),
                (double)runtime_free / (1024.0 * 1024.0),
                from_sysfs ? "sysfs" : "runtime",
                (double)free_bytes / (1024.0 * 1024.0),
                (double)free_rem[dev] / (1024.0 * 1024.0),
                ratio);
    }

    for (const auto & [pool_name, alloc] : pools) {
        if (!alloc) {
            continue;
        }
        // the draft pools belong to the draft memory pair; price them against ITS rows
        const bool        is_draft = strncmp(pool_name, "draft", 5) == 0;
        const uint32_t   have_rows = is_draft ? have_rows_draft : have_rows_main;
        if (need_rows <= have_rows) {
            continue; // this pool is already warm — it costs nothing here
        }
        any_growth = true;

        const uint64_t marginal = uint64_t(need_rows) - have_rows;
        const auto dev_bpcs = alloc->device_bytes_per_cell();

        // pass 1: does EVERY device of this pool have room for its FULL new region?
        bool pool_ok = true;
        for (const auto & [buft, bpc] : dev_bpcs) {
            const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            const auto it_free = free_rem.find(dev);
            if (it_free == free_rem.end()) {
                continue; // CPU-resident: host RAM, not a VRAM constraint
            }
            const uint64_t required = uint64_t(need_rows) * bpc;
            if (it_free->second < required) {
                pool_ok = false;
                char buf[256];
                snprintf(buf, sizeof(buf),
                        "  %s on %s: new region needs %.0f MiB, only %.0f MiB available (keep_free=%.3f)\n",
                        pool_name, ggml_backend_dev_name(dev),
                        (double)required / (1024.0 * 1024.0),
                        (double)it_free->second / (1024.0 * 1024.0),
                        ratio);
                res.failures += buf;
                // Tier-2 detour candidate: this pair would evacuate its live rows to host.
                // The evacuation range is the pool's current rows on this device (the same
                // range resize_kv migrates), so the host shadow need is have_rows x bpc.
                res.shadow_bytes += (size_t)have_rows * bpc;
            }
        }

        if (pool_ok) {
            // pass 2: the pool commits on every device; net consumption afterwards is
            // the marginal rows alone (the old regions are freed at commit).
            for (const auto & [buft, bpc] : dev_bpcs) {
                const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                const auto it_free = free_rem.find(dev);
                if (it_free == free_rem.end()) {
                    continue;
                }
                it_free->second -= static_cast<size_t>(marginal * bpc);
            }
        } else {
            // Tier-1 does not fit somewhere — the D5 verdict below decides between
            // detour and refusal. Mark Tier-1 as not covering the task, then price
            // the detour plan device-by-device so the admission stays keepable:
            res.all_fit = false;
            for (const auto & [buft, bpc] : dev_bpcs) {
                const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                const auto it_free = free_rem.find(dev);
                if (it_free == free_rem.end()) {
                    continue; // CPU-resident: host RAM, not a VRAM constraint
                }
                const uint64_t delta = marginal * bpc;
                if (it_free->second >= delta) {
                    // feasible: the evac frees the old region, the new one needs only
                    // the delta on top of what is free. Deduct sequentially so later
                    // pools see the real remaining headroom.
                    it_free->second -= static_cast<size_t>(delta);
                } else {
                    res.detour_infeasible = true;
                    char buf[256];
                    snprintf(buf, sizeof(buf),
                            "  %s on %s: detour grow needs %.0f MiB headroom after reserve, only %.0f MiB available\n",
                            pool_name, ggml_backend_dev_name(dev),
                            (double)delta / (1024.0 * 1024.0),
                            (double)it_free->second / (1024.0 * 1024.0));
                    res.failures += buf;
                }
            }
        }
    }

    if (!any_growth) {
        // every pool of the row is already warm — nothing resizes
        return res;
    }
    return res;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    // stream mode: every pool holds a single sequence (seq_id 0); render must not leak
    // server slot ids into KV seq ids (set once in server_context_impl)
    bool single_seq = false;

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), single_seq ? 0 : t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], single_seq ? 0 : t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    std::mt19937 spec_synth_rng;

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    bool prompt_save(server_prompt_cache & prompt_cache, size_t min_tokens) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        if (prompt.tokens.size() < min_tokens) {
            SLT_TRC(*this, "prompt save skipped: %zu tokens < min %zu\n", prompt.tokens.size(), min_tokens);
            return false;
        }

        const int64_t t_start = ggml_time_us();

        // stream mode addresses seq 0 of this slot's active pool (kv_seq_of); raw slot ids
        // must never reach the KV/SSM layer there or the checkpoint captures the wrong seq
        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, kv_seq_of(id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, kv_seq_of(id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        const bool se_on = env_flag_on("LLAMA_STATE_EXTRACT_TRACE");

        int64_t se_t0 = se_on ? ggml_time_us() : 0;
        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        const int64_t se_alloc_ms = se_on ? (ggml_time_us() - se_t0) / 1000 : 0;
        if (cur == nullptr) {
            return false;
        }

        se_t0 = se_on ? ggml_time_us() : 0;
        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, kv_seq_of(id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_NONE);
        const int64_t se_get_tgt_ms = se_on ? (ggml_time_us() - se_t0) / 1000 : 0;

        se_t0 = se_on ? ggml_time_us() : 0;
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, kv_seq_of(id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        const int64_t se_get_dft_ms = se_on ? (ggml_time_us() - se_t0) / 1000 : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        // Instrumentation: stream evicted into the prompt cache — seq must be this slot's
        // KV seq (0 in stream mode) and the byte counts non-zero (KV + SSM/SWA captured).
        if (pc_instr_enabled()) {
            SLT_INF(*this, "PCACHE_EVICT seq=%d slot=%d tokens=%zu kv_bytes=%zu draft_bytes=%zu\n",
                    kv_seq_of(id, ctx_tgt), id, prompt.tokens.size(), cur_size_tgt, cur_size_dft);
        }

        if (se_on) {
            SLT_INF(*this, "[STATE-EXTRACT] prompt_save tok=%zu main=%.1fMB alloc=%lldms get_main=%lldms get_dft=%lldms total=%lldms\n",
                    prompt.tokens.size(), cur_size_tgt / (1024.0 * 1024.0),
                    (long long) se_alloc_ms, (long long) se_get_tgt_ms, (long long) se_get_dft_ms,
                    (long long) ((ggml_time_us() - t_start) / 1000));
        }

        return true;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(kv_seq_of(id, ctx_tgt), -1, -1);

        prompt.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // Phase 0 shadow observation (concepts/slot-table-impl-plan.txt): mirrors
    // the slot lifecycle into the table for divergence checking only.
    server_slot_table * slot_table = nullptr;

    // stream admission record (2026-12-16 incident, concepts/stream-admission-realloc-concept.txt):
    // the task last launched into this row and how much of its prompt the warm KV already
    // covers. The eviction candidate search protects a row whose reservation is exactly the
    // match a waiting task needs - evicting it destroyed the warm state and forced a cold
    // re-prefill loop in production. Cleared when the row's state goes (prompt_clear/reset).
    int id_admit_task   = -1;
    int id_admit_warm   = -1;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        // the admission record dies with the task: a released row keeps its warm KV but is
        // no longer "the row a waiting task matched" until a new task is launched into it.
        id_admit_task = -1;
        id_admit_warm = -1;

        spec_is_replay = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            // return the row to IDLE in the slot table, keeping its KV under
            // the conversation key (reservation); prompt_cache_key may not yet
            // match task->prompt_cache_key on child/edge paths, so the table
            // keeps whatever key begin_decode() recorded.
            if (slot_table) {
                slot_table->finish_or_stop(id);
            }

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless or non-cacheable slots - no task ever reuses them
            if (task->is_child() || task->is_stateless() || audio_stream ||
                task->type == SERVER_TASK_TYPE_REALTIME || !task->params.cache_prompt) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_pp() const {
        if (!pp_progress_enabled()) {
            return;
        }

        const double t_prompt_total = stats.t_prompt_ms();

        // no wall-clock throttle: every n_print_interval boundary must show up (fork 2026-11-08);
        // but skip the initial round where nothing has been processed yet (0/N, t=0.00 is noise)
        if (stats.n_prompt_processed <= 0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const int64_t total_processed = (int64_t) stats.n_prompt_cached + (int64_t) stats.n_prompt_processed;

        SLT_INF(*this, "prompt processing, %6d/%d tokens, t = %6.2f s / %.2f t/s\n",
                (int) total_processed, (int) task->n_tokens(), t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        // one-line completion summary: every position decided during generation (no
        // prefill) vs. the tokens kept. Each speculative round decides its main
        // position plus all draft candidates, and the main token is always kept —
        // so even zero draft acceptance leaves a positive fraction here
        // (mtp = 3, all rejected -> 1/4 = 25%).
        if (stats.n_gen == 0) {
            return;   // nothing was generated for this task: no summary to report
        }

        const uint64_t n_rounds = stats.n_gen - stats.n_draft_accepted;   // one main token per round
        const uint64_t n_evaluated = n_rounds + stats.n_draft_tokens;
        const double acceptance    = 100.0 * (double) stats.n_gen / (double) n_evaluated;

        SLT_INF(*this,
                "completion request summary for #%d: %llu tokens generated, %llu tokens accepted (%.1f%%)\n",
                id,
                (unsigned long long) n_evaluated, (unsigned long long) stats.n_gen, acceptance);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(kv_seq_of(other.id, ctx_tgt), -1, -1);
        mem.seq_cp(kv_seq_of(id, ctx_tgt), kv_seq_of(other.id, ctx_tgt), -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(kv_seq_of(other.id, ctx_tgt), -1, -1);
        mem.seq_cp(kv_seq_of(id, ctx_tgt), kv_seq_of(other.id, ctx_tgt), -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// Eviction tier evaluation for stream management (concepts/new-scheduler-design.txt)
// Returns priority score: lower = should be evicted first
static int server_eviction_tier(const server_slot & slot, int32_t rr_next_index, int32_t n_slots) {
    // Tier 1: Never evict streams currently generating tokens (has_live_work)
    const bool has_live_work = (slot.state == SLOT_STATE_STARTED ||
                                slot.state == SLOT_STATE_PROCESSING_PROMPT) ||
                               (slot.state == SLOT_STATE_GENERATING && slot.has_next_token);

    if (has_live_work) {
        return 100; // Highest priority to keep - never evict
    }

    // Tier 2: Prefer non-active streams over active streams
    // "Active" here means has a task assigned (even if not currently generating)
    const bool is_active = (slot.state != SLOT_STATE_IDLE);

    if (!is_active) {
        return 10; // Lower priority - evict first
    }

    // Tier 3 tie-breakers for active streams:

    // 3a. Evict stream without ID first (preserve IDs for matching)
    const bool has_id = !slot.prompt.cache_key.empty();
    if (!has_id) {
        return 20; // Lower priority - evict before those with IDs
    }

    // 3b. Evict stream NOT next in round-robin order (preserve rotation fairness)
    // Calculate current position relative to rr_next
    const int32_t index = slot.id % n_slots;
    const bool is_next_in_rr = (index == rr_next_index);

    if (!is_next_in_rr) {
        return 30; // Lower priority - not next in round-robin
    }

    // Highest priority among evictable: has ID and is next in round-robin
    return 40;
}

// Eviction support: actually free a slot's stream backing so VRAM is reclaimed.
// release() alone keeps the KV as a conversation-key reservation and reclaims
// nothing — the eviction cascade was structurally incapable of evicting.
// Teardown order mirrors destroy():
// free each memory first (it references its allocators' device buffers), then
// release the allocators (destructors log [KV-FREE] per device). The stream stays
// logically alive: the next bind recreates the backing lazily via
// stream_pool_ensure_slot_backing; with the row reservation dropped by the caller,
// re-prefill is cold.
static void stream_release_slot_backing(stream_mode_state & sp, int i_slot) {
    if (i_slot < 0 || i_slot >= (int32_t)sp.slot_memories.size()) {
        return;
    }
    if (sp.slot_memories[i_slot]) {
        llama_memory_free(sp.slot_memories[i_slot]);
        sp.slot_memories[i_slot] = nullptr;
    }
    sp.allocators[i_slot].reset(); // frees the pool's device buffers

    if (i_slot < (int32_t)sp.slot_memories_dft.size()) {
        if (sp.slot_memories_dft[i_slot]) {
            llama_memory_free(sp.slot_memories_dft[i_slot]);
            sp.slot_memories_dft[i_slot] = nullptr;
        }
        sp.allocators_dft[i_slot].reset();
    }

    // indexer pools belong to the same slot; their memories were freed above
    if (i_slot < (int32_t)sp.allocators_idx.size()) {
        sp.allocators_idx[i_slot].reset();
    }
    if (i_slot < (int32_t)sp.allocators_dft_idx.size()) {
        sp.allocators_dft_idx[i_slot].reset();
    }
}

// Find the best eviction candidate using tiered policy. Slots that are focused or
// bound right now (sched_current / active_slot) are never candidates: their memory
// is live in a context and freeing it would dangle.
//
// ADMISSION PROTECTION (concepts/stream-admission-realloc-concept.txt item 2): the row a
// waiting task's plan matched/planned onto is NEVER a victim - evicting it destroys the
// exact warm state the task resumes from (the 2026-12-16 prefill loop: the cascade evicted
// the task's own match holder, forcing a cold re-prefill that timed out and looped).
// When the only candidate would be the protected row, the search returns -1 and the
// caller refuses with 503 + Retry-After: warm state survives, the retry re-attaches.
//
// HARD LIVE-WORK PROTECTION (2026-12-16 cascade-warm-destruction incident): a stream with
// live work (tier 100) is NEVER a victim - not even as last resort. Evicting it destroys
// in-flight prefill/generation progress, the exact opposite of the liveness contract. When
// only tier-100 streams remain the search returns -1 and the caller refuses with 503 +
// Retry-After: the generating streams keep working, the new task waits its turn.
static int server_find_eviction_candidate(const std::vector<server_slot> & slots,
                                          int32_t rr_next_index,
                                          const stream_mode_state & sp,
                                          int id_protected_slot = -1,
                                          const std::vector<int> & skip_ids = {}) {
    if (slots.empty()) {
        return -1;
    }

    const int64_t now_us = ggml_time_us();
    const int32_t n_slots = static_cast<int32_t>(slots.size());
    int best_idx = -1;
    int best_tier = 101; // Start higher than any valid tier

    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & slot = slots[i];

        // live-bound protection: the focused slot and whatever memory is currently
        // bound to the contexts must not be freed under a running decode
        if (slot.id == sp.sched_current || slot.id == sp.active_slot) {
            continue;
        }

        // already-evicted this cascade pass: re-evicting an emptied row frees nothing and
        // would burn every attempt on the same victim (observed 2026-12-16: the loop evicted
        // one slot five times while other candidates went untried)
        if (std::find(skip_ids.begin(), skip_ids.end(), slot.id) != skip_ids.end()) {
            continue;
        }

        // admission protection: the row this task's plan matched/planned onto holds
        // its warm state - evicting it would force the cold re-prefill loop
        if (slot.id == id_protected_slot) {
            SRV_INF("[EVICT-SKIP] stream %d skipped as victim: admission match holder for pending task\n", slot.id);
            continue;
        }

        // Victim protection: a row holding an active grace-wait reservation, or a stream that
        // was just stopped and immediately re-acquired, must not be evicted - the handover is
        // about to reuse its warm KV.
        if (slot.slot_table) {
            int64_t ago_ms = 0;
            switch (slot.slot_table->eviction_guard(slot.id, now_us, &ago_ms)) {
                case server_slot_table::EVICT_GUARD_WAITER:
                    SRV_INF("[EVICT-SKIP] stream %d skipped as victim: waiter active\n", slot.id);
                    continue;
                case server_slot_table::EVICT_GUARD_REACTIVATED:
                    SRV_INF("[EVICT-SKIP] stream %d skipped as victim: reactivated %lld ms ago\n",
                            slot.id, (long long) ago_ms);
                    continue;
                default:
                    break;
            }
        }

        const int tier = server_eviction_tier(slot, rr_next_index, n_slots);

        // HARD live-work protection (2026-12-16 cascade-warm-destruction incident): tier 100
        // streams are mid-prefill or generating - evicting one destroys its in-flight work.
        // The tier function's own contract says "never evict"; with every other candidate
        // exhausted the old code degraded to least-worst and picked one anyway. Skip it:
        // when nothing else is left the search returns -1 and the caller 503s the newcomer.
        if (tier >= 100) {
            SRV_INF("[EVICT-SKIP] stream %d skipped as victim: live work in progress (tier=%d)\n", slot.id, tier);
            continue;
        }

        if (tier < best_tier) {
            best_tier = tier;
            best_idx = static_cast<int>(i);
        }
    }

    return best_idx;
}

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//


// ============================================================================
// Per-model context set: one llama_model/llama_context pair plus its
// speculative machinery, slots, and the task-driven decode loop that serves
// them. server_context_impl owns exactly one such set (multi-model support,
// Phase A); keeping all per-model state here is what lets additional sets
// run side by side later. The set object outlives sleeping states: destroy()
// empties its contents and a reload refills it - references bound into it
// stay valid for the life of the server.
// ==========================================================================
struct server_model_set {
    friend struct server_context_impl;
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    // its cross attention state is not part of the cached prompt, and it is shared by the slots
    bool is_enc_dec = false;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_queue    queue_tasks;
    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    // shared plumbing bound at construction: results post to the server-wide
    // response bus; state changes notify the shell's callback
    server_model_set(server_response & queue_results, server_state_callback_t & callback_state) :
        queue_results(queue_results), callback_state(callback_state) {}

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    server_response & queue_results;
    server_state_callback_t & callback_state;

    common_params params_base;

    // decision context for this model (routes read it through the shell)
    server_decision_context decision;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    bool table_stop_enabled = true; // env: LLAMA_SERVER_TABLE_STOP=0 -> legacy CANCEL close path

    int n_empty_consecutive = 0;

    // set by decode() when a stream-mode slot's KV pool grow failed (growth refusal); the eval-loop
    // catch block consumes it to soft-stop the round instead of aborting every slot
    bool stream_kv_grow_refused = false;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    // sticky big-prefill: keep dedicating rounds to the same slot until its
    // prompt is fully processed, enabling prefix sharing between concurrent starts.
    server_slot * sticky_prefill = nullptr;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    // slot coordination table: row lifecycle tracking + close->STOP routing (Phase 1)
    std::unique_ptr<server_slot_table> slot_table;

        // Stream mode support (the stream_mode_state struct is defined at file scope above)
    stream_mode_state sp;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    int64_t t_last_load_progress_ms = 0;

    struct load_progress_data {
        server_model_set * set;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_model_set * set, const std::string & stage) : set(set), stage(stage) {}
    };

    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->set->callback_state) {
            d->set->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // Apply the Phase 1 close routing to a response reader (see create_response).
    // A closed connection marks its tasks STOP in the slot table; the decode loop
    // honors STOP rows at the next cycle boundary. Tasks the table does not track
    // (still queued / never launched) fall back to the legacy CANCEL task, which
    // also cleans up their queue entries. No-op when disabled via
    // LLAMA_SERVER_TABLE_STOP=0 or before the table is built.
    void apply_task_cancel_routing(server_response_reader & reader) {
        if (!table_stop_enabled || !slot_table) {
            return;
        }

        reader.on_task_cancelled = [this](int id_task) {
            if (!slot_table->request_stop(id_task)) {
                server_task task(SERVER_TASK_TYPE_CANCEL);
                task.id        = queue_tasks.get_new_id();
                task.id_target = id_task;
                queue_tasks.post(std::move(task), true);
            }
        };
    }

    void destroy() {
        // Clean up stream mode before tearing down the context: free each slot's memory
        // first (it references its allocator's device buffers), then release the allocators.
        if (sp.enabled) {
            for (llama_memory_t mem : sp.slot_memories) {
                if (mem) {
                    llama_memory_free(mem);
                }
            }
            sp.slot_memories.clear();
            sp.allocators.clear(); // frees each allocator's device buffers

            for (llama_memory_t mem : sp.slot_memories_dft) {
                if (mem) {
                    llama_memory_free(mem);
                }
            }
            sp.slot_memories_dft.clear();
            sp.allocators_dft.clear(); // frees each allocator's device buffers

            sp.enabled = false;
        }

        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    bool load_model(common_params & params, bool is_resume) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");


        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        const std::string media_marker = get_media_marker();
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = media_marker.c_str();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }


        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        is_enc_dec = llama_model_has_encoder(model_tgt) && llama_model_has_decoder(model_tgt);
        if (is_enc_dec && params_base.n_parallel != 1) {
            SRV_ERR("%s", "encoder-decoder models only support one slot (-np 1)\n");
            return false;
        }

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        const uint32_t kv_pool = params_base.n_kv_cache > 0 ?
            GGML_PAD(params_base.n_kv_cache, 256u) : n_ctx_slot();
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_pool = %u tokens\n",
                params_base.n_parallel, n_ctx_slot(), kv_pool);

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        // Initialize stream mode if enabled
        if (params_base.kv_cache_mode == COMMON_KV_CACHE_MODE_STREAM) {
            
            sp.enabled = true;
            batch.single_seq = true;   // KV seq ids are always 0 in stream mode (see kv_seq_of)
            SRV_INF("%s", "stream mode enabled\n");

            // Release the internal (kv-fit / ctor) measurement pools first, so VRAM holds only
            // the model weights until real prompts arrive. Per-slot external pools are created
            // lazily on each slot's first assignment (stream_pool_ensure_slot_backing), sized from the
            // bytes-per-cell persisted in each context — never coexisting with these pools.
            llama_context_release_internal_kv(ctx_tgt);
            if (ctx_dft) {
                llama_context_release_internal_kv(ctx_dft);
            }

            // Reserve the per-slot backing vectors (filled lazily): one allocator + one memory
            // per slot for the main context, same shape for the draft/MTP context.
            sp.allocators.resize(params_base.n_parallel);
            sp.slot_memories.assign(params_base.n_parallel, nullptr);
            sp.allocators_dft.resize(params_base.n_parallel);
            sp.slot_memories_dft.assign(params_base.n_parallel, nullptr);
            // Separate idx allocator for hybrid_idx models (Qwen4 etc.). Resized to match
            // but may remain empty (nullptr entries) for non-hybrid models.
            sp.allocators_idx.resize(params_base.n_parallel);
            sp.allocators_dft_idx.resize(params_base.n_parallel);
            sp.kv_reported_rows.assign(params_base.n_parallel, 0);

            SRV_INF("stream: internal pools released; %d slot backing(s) deferred until first use\n",
                    params_base.n_parallel);
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        // build the slot table and bind each row to its server_slot. Phase 1:
        // lifecycle tracking + close->STOP routing are live; admission still
        // goes through select() (Phase 2). Set LLAMA_SERVER_TABLE_STOP=0 to
        // force the legacy CANCEL-task close path (full rollback).
        slot_table = std::make_unique<server_slot_table>(slots.size());
        for (size_t i = 0; i < slots.size(); i++) {
            slots[i].slot_table = slot_table.get();
            slot_table->bind_row((int) i, &slots[i]);
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * env_stop = getenv("LLAMA_SERVER_TABLE_STOP");
            table_stop_enabled = !(env_stop && atoi(env_stop) == 0);
            SRV_INF("%s", table_stop_enabled
                ? "slot_table stop routing: enabled\n"
                : "slot_table stop routing: disabled (legacy CANCEL path)\n");
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib = 0;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        SRV_INF("%s", pc_instr_enabled() ? "prompt cache instrumentation: ENABLED\n" : "prompt cache instrumentation: disabled\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);


        metrics.init();

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt });
        }
        return res;
    }

    // call only when the task is sure to launch on the slot
    // Returns false when the task MUST NOT launch: in stream mode the slot's KV backing
    // could not be (re)created - launching would decode against a dangling/absent memory.
    bool update_prompt_cache(server_slot & slot, int entry_index, bool is_move, int matched_len, llama_batch_ext * batch_view) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        // IMPORTANT: if a cache entry won, extract it FIRST (before the save),
        // so the alloc() inside prompt_save cannot evict the very entry we use.
        server_prompt_cache_state extracted;
        bool has_entry = false;

        if (entry_index >= 0) {
            extracted = prompt_cache->extract_entry((size_t) entry_index);
            has_entry = !extracted.prompt.tokens.empty();
        }

        // save of the displaced state (above min size), so nothing recoverable is lost
        slot.prompt_save(*prompt_cache, params_base.cache_save_min_tokens);

        if (has_entry) {
            // Stream mode: replace this slot's KV pools before restoring - unconditional
            // delete + fresh allocation sized for the restored conversation (same logic as
            // new requests: headroom + chunk alignment). No resize/copy: the displaced
            // contents were just saved above, and the restore replaces whatever remains.
            // The previously active pool pointer is invalidated by the swap, so re-bind.
            if (sp.enabled && slot.id < (int32_t)sp.slot_memories.size()) {
                const uint32_t n_prompt = extracted.prompt.n_tokens();
                const uint32_t n_cells  = stream_pool_required_cells(n_prompt, params_base.kv_chunk_size);

                if (sp.slot_memories[slot.id]) {
                    llama_memory_free(sp.slot_memories[slot.id]);
                    sp.slot_memories[slot.id] = nullptr;
                }
                sp.allocators[slot.id].reset(); // frees the old pool's device buffers

                if (!sp.slot_memories_dft.empty() && slot.id < (int32_t)sp.slot_memories_dft.size()) {
                    if (sp.slot_memories_dft[slot.id]) {
                        llama_memory_free(sp.slot_memories_dft[slot.id]);
                        sp.slot_memories_dft[slot.id] = nullptr;
                    }
                    sp.allocators_dft[slot.id].reset();
                }

                if (!stream_pool_ensure_slot_backing(ctx_tgt, ctx_dft, slot.id, n_cells, sp)) {
                    // Backing creation failed (VRAM). The old pools are already freed and the
                    // contexts' active memory points at them - do NOT re-point batches at a
                    // dangling memory, put the extracted entry back so the conversation stays
                    // restorable, unbind the stale active slot so the next round re-binds from
                    // scratch, and abort the launch (caller fails the task). 2026-12-25 crash:
                    // this path threw uncaught and terminated the whole server.
                    SRV_ERR("[CACHE-RESTORE-FAIL] stream: slot %d backing creation failed for cache restore (%u cells) - entry put back, task must not launch\n",
                            slot.id, n_cells);
                    prompt_cache->append_entry(std::move(extracted));
                    if (sp.active_slot == slot.id) {
                        sp.active_slot = -1;
                    }
                    prompt_cache->update();
                    return false;
                }

                if (sp.slot_memories[slot.id]) {
                    llama_context_set_active_memory(slot.ctx_tgt, sp.slot_memories[slot.id]);
                    SLT_INF(slot, "stream: pool replaced for cache restore (%u cells for prompt=%u + 4096 headroom)\n",
                            n_cells, n_prompt);
                }
                if (ctx_dft && slot.id < (int32_t)sp.slot_memories_dft.size() && sp.slot_memories_dft[slot.id]) {
                    llama_context_set_active_memory(slot.ctx_dft, sp.slot_memories_dft[slot.id]);
                }

                // the swap freed the memory objects the shared batch and the spec batches
                // captured: re-point them at the new active memory (same obligation as
                // stream_ensure_active_slot) - decode would otherwise dereference a dangling mem.
                llama_batch_ext_set_mem(batch_view, llama_get_memory(slot.ctx_tgt));
                if (ctx_dft) {
                    common_speculative_sync_batch_mem(spec.get(), llama_get_memory(ctx_dft));
                }
            }

            if (!prompt_cache->restore_entry(slot.prompt, extracted, slot.ctx_tgt, slot.ctx_dft, kv_seq_of(slot.id, slot.ctx_tgt), is_move, matched_len)) {
                slot.prompt_clear();
                prompt_cache->append_entry(std::move(extracted)); // not consumed: put it back
            } else if (!is_move) {
                prompt_cache->append_entry(std::move(extracted)); // COPY: the owner conversation stays restorable
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        return true;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        // victim choice: the same eviction order as get_free_slot_infos -
        // keyless rows before keyed rows, LRU within each group
        int victim_id = -1;
        for (const auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                continue;
            }
            const int group = slot.prompt.cache_key.empty() ? 1 : 2;
            if (victim_id != -1) {
                const int victim_group = slots[victim_id].prompt.cache_key.empty() ? 1 : 2;
                if (group > victim_group ||
                    (group == victim_group && slot.t_last_used >= slots[victim_id].t_last_used)) {
                    continue;
                }
            }
            victim_id = slot.id;
        }

        if (victim_id != -1) {
            server_slot & slot = slots[victim_id];
            SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

            // save the state to the prompt cache first, so the conversation comes back warm
            if (prompt_cache && slot.prompt_save(*prompt_cache, params_base.cache_save_min_tokens)) {
                prompt_cache->update();
            }

            // diagnostic: is the purged state recoverable from the prompt cache?
            bool recoverable = false;
            if (pc_instr_enabled() && prompt_cache) {
                for (const auto & st : prompt_cache->states) {
                    if (!st.data.main.empty() &&
                        st.prompt.tokens.get_common_prefix(slot.prompt.tokens) == slot.prompt.tokens.size()) {
                        recoverable = true;
                        break;
                    }
                }

                SLT_INF(slot, "PCACHE_EVICT source=kv-pressure prompt=%zu recoverable=%s\n",
                        (size_t) slot.prompt.tokens.size(), recoverable ? "yes" : "NO");
            }

            slot.prompt_clear();

            res = true;

            // clear slots one by one
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, kv_seq_of(slot.id, ctx_tgt), common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, kv_seq_of(slot.id, ctx_tgt), nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        // record the conversation owner: prompt_cache_key routing matches follow-up
        // requests against this tag, and it travels with the state into the prompt cache
        slot.prompt.cache_key = slot.task->prompt_cache_key;

        // record the task in the slot table: the row now owns its KV state
        // under the conversation key until the next release or takeover.
        if (slot.slot_table) {
            slot.slot_table->begin_decode(slot.id, slot.task->id, slot.task->prompt_cache_key);
        }

        // record the stream admission decision (2026-12-16 incident): which task was
        // launched into this row and how much of its prompt the warm KV already covers.
        // read by the eviction candidate search to protect a resume's own match -
        // clearing on release/reset ends the record when the row stops holding it.
        slot.id_admit_task   = slot.task->id;
        slot.id_admit_warm   = slot.task->admit_warm_len;

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, kv_seq_of(slot.id, slot.ctx_tgt));
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache, params_base.cache_save_min_tokens)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }


    // instrumentation (LLAMA_PROMPT_CACHE_INSTRUMENT): single message per eviction —
    // header line, then all checkpoint positions as a right-aligned grid (8 columns),
    // evicted entry marked with *, rows indented to align under the numbers.
    // Grid only shown for capacity-based evictions (reason contains "too-many" or "spacing");
    // other reasons (e.g. "invalidated") just log the header without the table.
    void log_checkpoint_delete(const server_slot & slot, int del_id_task, int64_t del_n_tokens,
                               const std::string & reason) const {
        // check if this is a capacity-based eviction that warrants showing the grid
        bool show_grid = (reason.find("too-many") != std::string::npos) ||
                         (reason.find("spacing") != std::string::npos);

        std::string msg = "CKPT_DELETE id_task=" + std::to_string(del_id_task)
                        + " tok=" + std::to_string(del_n_tokens) + " reason=" + reason;

        if (!show_grid) {
            // no grid for non-capacity evictions
            SLT_INF(slot, "%s\n", msg.c_str());
            return;
        }

        size_t width = 0;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            width = std::max(width, std::to_string(ckpt->n_tokens).size());
        }
        width = std::max(width, std::to_string(del_n_tokens).size());

        const int n_cols = 8;
        msg += "\n";
        const size_t row_indent = msg.size() - 1 + 11; // spaces before the first number of each grid row (+11 for alignment)
        size_t pos = 0;
        for (const auto & ckpt : slot.prompt.checkpoints) {
            if (pos % n_cols == 0) {
                msg += pos == 0 ? "" : "\n";
                msg.append(row_indent, ' ');
            }
            const bool marked = (ckpt->id_task == del_id_task) && (ckpt->n_tokens == del_n_tokens);
            const std::string tok_str = std::to_string(ckpt->n_tokens);
            msg += " " + std::string(width - tok_str.size(), ' ') + tok_str + (marked ? "*" : "");
            pos++;
        }
        SLT_INF(slot, "%s\n", msg.c_str());
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
        // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

            int64_t next = n_tokens_new;
            for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
                --it;
                const auto & cur = **it;

                const bool keep =
                    cur.id_task == id_task ||
                    it == slot.prompt.checkpoints.begin() ||
                    cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                    cur.n_tokens + params_base.checkpoint_min_step <= next;

                if (!keep) {
                    SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                            cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                    it = slot.prompt.checkpoints.erase(it);
                    continue;
                }

                next = cur.n_tokens;
            }
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);

                    if (pc_instr_enabled()) {
                        log_checkpoint_delete(slot, (*it)->id_task, (*it)->n_tokens, "superseded");
                    }

                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        // evict BEFORE adding the new checkpoint so the list never exceeds n_ctx_checkpoints;
        // the internal checkpoint minimizing gap_left + gap_right gets dropped (first and
        // last are protected). Ties break to the earliest candidate.
        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            int64_t best_dist = -1;
            auto best_it = slot.prompt.checkpoints.end();

            auto it_prev = slot.prompt.checkpoints.begin();
            for (auto it = std::next(slot.prompt.checkpoints.begin());
                    std::next(it) != slot.prompt.checkpoints.end(); it_prev = it, ++it) {
                const int64_t gap_left  = (*it)->n_tokens - (*it_prev)->n_tokens;
                const int64_t gap_right = (*(std::next(it)))->n_tokens - (*it)->n_tokens;
                const int64_t cost      = gap_left + gap_right;

                if (best_dist < 0 || cost < best_dist) { // ties keep the earliest candidate
                    best_dist = cost;
                    best_it = it;
                }
            }

            SLT_TRC(slot, "erasing context checkpoint with minimal neighbour gap sum (n_tokens = %" PRId64 ", gap_left + gap_right = %" PRId64 ", size = %.3f MiB)\n",
                    (*best_it)->n_tokens, best_dist, (float) (*best_it)->size() / 1024 / 1024);

            if (pc_instr_enabled()) {
                log_checkpoint_delete(slot, (*best_it)->id_task, (*best_it)->n_tokens,
                        "too-many (" + std::to_string(slot.prompt.checkpoints.size()) + ")");
            }

            slot.prompt.checkpoints.erase(best_it);
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, kv_seq_of(slot.id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), kv_seq_of(slot.id, ctx_dft), cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        if (pc_instr_enabled()) {
            SLT_INF(slot, "CKPT_CREATE id_task=%d tok=%" PRId64 " total=%zu\n",
                    cur.id_task, cur.n_tokens, slot.prompt.checkpoints.size());
        }

    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), kv_seq_of(slot.id, ctx_dft), -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), kv_seq_of(slot.id, ctx_dft), data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), kv_seq_of(slot.id, ctx_dft), -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), kv_seq_of(slot.id, ctx_dft), -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), kv_seq_of(slot.id, ctx_dft), data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET
                          && task.type != SERVER_TASK_TYPE_STATUS_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    //
                    // ORDERING (2026-12-16 cascade incident): this deferral runs BEFORE the VRAM
                    // pre-check below. A task with wait_row >= 0 parks and re-queues; running the
                    // admission machinery first would destructively evict for a cold fallback that
                    // never happens - after the STOP sweep, re-selection warm-resumes (marginal=0).
                    // The expired-window case falls through to the pre-check with plan.wait_row
                    // already accepted as busy.
                    //
                    // grace wait: the best content match is a row still decoding. We park on it
                    // for a short window - the steering close for such a row arrives within
                    // milliseconds of this request and its STOP handover reuses the warm KV.
                    // A second concurrent request on the same row is a client-side duplicate:
                    // reject it instead of queueing it indefinitely.
                    //
                    constexpr int64_t GRACE_WAIT_MS = 100;

                    if (plan.wait_row >= 0 && slot_table) {
                        const int64_t now = ggml_time_ms();
                        // a keyed task holds the row's waiter seat; a refusal is a same-key
                        // duplicate and gets rejected. Keyless waiters track the window in
                        // their own fields only - no identity, no rejection.
                        const bool keyed = !task.prompt_cache_key.empty();

                        if (task.grace_row != plan.wait_row) {
                            // first interest in this row (or moved): leave the old seat, if any,
                            // and park here with a fresh window. A keyed request whose owner is
                            // busy must live on that row; a keyless one parks only when its best
                            // match beats everything attachable (select already decided that).
                            if (task.grace_row >= 0 && keyed) {
                                slot_table->release_waiter(task.grace_row, task.id);
                            }
                            task.grace_row      = plan.wait_row;
                            task.grace_until_ms = now + GRACE_WAIT_MS;

                            if (keyed && !slot_table->reserve_waiter(plan.wait_row, task.id)) {
                                send_error(task, "another request for this conversation is already queued - client error", ERROR_TYPE_INVALID_REQUEST);
                                break; // drop the task
                            }
                            SRV_DBG("grace wait on row %d (keyed=%d), defer task, id_task = %d\n", plan.wait_row, keyed ? 1 : 0, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        } else if (now >= task.grace_until_ms) {
                            // same row, window over: give up the seat and fall through to the
                            // plan's fallback (a keyed request re-parks instead, see below).
                            // Reachable for keyless tasks via promote_due_deferred_tasks()
                            // (which clears grace_until_ms so this branch fires on re-offer);
                            // keyed waiters are promoted by their owner's STOP sweep instead.
                            if (keyed) {
                                slot_table->release_waiter(task.grace_row, task.id);
                                if (!slot_table->reserve_waiter(plan.wait_row, task.id)) {
                                    send_error(task, "another request for this conversation is already queued - client error", ERROR_TYPE_INVALID_REQUEST);
                                    break; // drop the task
                                }
                            }
                            SRV_INF("grace wait on row %d expired%s, id_task = %d\n",
                                    plan.wait_row, keyed ? ", keyed task re-parked" : ", taking fallback", id_task);
                            if (keyed) {
                                queue_tasks.defer(std::move(task));
                                break;
                            }
                        } else {
                            // still inside the window on the same row: keep waiting
                            SRV_DBG("grace wait active on row %d, defer task, id_task = %d\n", plan.wait_row, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    //
                    // carry the selection's warm-state knowledge to launch: the row records
                    // what its KV already covers (id_admit_warm) so the eviction search can
                    // protect a resume's own match instead of destroying it.
                    task.admit_warm_len = plan.warm_len;

                    //
                    // VRAM pre-check for stream mode (concepts/new-scheduler-design.txt):
                    // Verify enough VRAM is available before committing to this allocation.
                    // If not, trigger eviction cascade based on tiered eviction policy.
                    //
                    // Runs only for tasks that were NOT deferred above: deferral has no VRAM
                    // side effects, admission does (2026-12-16 cascade incident).
                    //
                    if (sp.enabled && plan.id_slot >= 0) {
                        // Calculate VRAM needed for this task's stream from the REAL
                        // bytes-per-cell of the live pool configs (model-derived, identical
                        // across slots), summed over all four pools that grow in lockstep.
                        // The previous hardcoded 256 B/cell underestimated reality ~80x on
                        // Qwen4 (main alone: 20480 B/cell), so the precheck passed vacuously
                        // and the eviction cascade never fired before a real OOM.
                        const uint32_t cells_needed = stream_pool_required_cells(task.n_tokens(), params_base.kv_chunk_size);

                        uint64_t bytes_per_cell_total = 0;
                        const auto first_live_bpc = [](const std::vector<std::unique_ptr<llama_stream_pool_allocator>> & allocs) -> uint64_t {
                            for (const auto & a : allocs) {
                                if (a) {
                                    return a->bytes_per_cell_total();
                                }
                            }
                            return 0;
                        };
                        bytes_per_cell_total += first_live_bpc(sp.allocators);
                        bytes_per_cell_total += first_live_bpc(sp.allocators_idx);
                        bytes_per_cell_total += first_live_bpc(sp.allocators_dft);
                        bytes_per_cell_total += first_live_bpc(sp.allocators_dft_idx);

                        // No pool created yet (very first task after startup): nothing to
                        // measure from; fall back to the old estimate. A failed grow is then
                        // caught cleanly by the pre_decode refusal path.
                        if (bytes_per_cell_total == 0) {
                            bytes_per_cell_total = 256;
                        }

                        // MARGINAL NEED (concepts/stream-admission-realloc-concept.txt item 1,
                        // refined by per-buffer-ram-detour-concept.txt D5):
                        // a task whose warm state already lives on the target row needs only
                        // the cells BEYOND what the row holds - not the whole allocation again.
                        // The prefill loop of 2026-12-16 started exactly here: a full-match
                        // resume (755712 of 834K tokens warm) was charged cold, failed the
                        // check by 1.5 GB and evicted its own match holder.
                        // UNITS: cells_needed / id_admit_warm are rows-per-stream; the pool
                        // reports TOTAL stream-cells (rows x n_stream), so have_rows comes
                        // from the memory handle's row-unit accessor, never from the allocator.
                        size_t bytes_needed = static_cast<size_t>(cells_needed) * bytes_per_cell_total;

                        const int id_slot_plan = plan.id_slot;
                        const bool warm_known  = plan.warm_len >= 0 &&
                                id_slot_plan >= 0 && id_slot_plan < (int) slots.size() &&
                                id_slot_plan < (int) sp.slot_memories.size();

                        // Per-device model (D5/D7): price every (pool, device) pair of the
                        // planned slot's pools individually. Used whenever the slot has a
                        // backing; the aggregate check below stays the fallback for the first
                        // task on a slot (pools are created lazily at bind time).
                        std::vector<std::pair<const char *, const llama_stream_pool_allocator *>> grow_pools;
                        uint32_t have_rows = 0;
                        uint32_t have_rows_draft = 0;
                        bool per_device_mode = false;

                        if (warm_known && sp.slot_memories[id_slot_plan]) {
                            have_rows = llama_memory_kv_rows_allocated(sp.slot_memories[id_slot_plan]);
                            // the draft pools can DIVERGE from the main pair after any
                            // declined resize (2026-12-22 deadlock: main grown, draft rolled
                            // back) — price them against their own memory handle's rows
                            have_rows_draft = (id_slot_plan < (int) sp.slot_memories_dft.size() &&
                                               sp.slot_memories_dft[id_slot_plan])
                                    ? llama_memory_kv_rows_allocated(sp.slot_memories_dft[id_slot_plan])
                                    : have_rows;   // no draft backing: those pools are absent anyway

                            const auto alloc_at = [](const std::vector<std::unique_ptr<llama_stream_pool_allocator>> & v, size_t i)
                                    -> const llama_stream_pool_allocator * {
                                return i < v.size() ? v[i].get() : nullptr;
                            };
                            grow_pools = {
                                { "main",      alloc_at(sp.allocators,        (size_t) id_slot_plan) },
                                { "main-idx",  alloc_at(sp.allocators_idx,    (size_t) id_slot_plan) },
                                { "draft",     alloc_at(sp.allocators_dft,    (size_t) id_slot_plan) },
                                { "draft-idx", alloc_at(sp.allocators_dft_idx,(size_t) id_slot_plan) },
                            };
                            per_device_mode = true;

                            // The pool must hold the ENTIRE prompt (warm + cold + headroom);
                            // warm tokens reduce COMPUTE cost, not MEMORY capacity. The true
                            // marginal is simply the capacity shortfall, chunk-aligned.
                            // (2026-12-16 production bug: a previous version compared the
                            // cold tail's chunk size to have_rows and concluded "no growth"
                            // while the row was actually one chunk short — the admission
                            // path then OOM'd trying to grow it.)
                            const int warm_tokens = std::min(plan.warm_len, task.n_tokens());
                            const uint32_t marginal = cells_needed > have_rows ? cells_needed - have_rows : 0;
                            bytes_needed = static_cast<size_t>(marginal) * bytes_per_cell_total;

                            LOG_INF("[VRAM-PRECHECK] task %d: marginal=%zu MiB (full=%.2f MiB, row %d holds %u/%u rows main, %u draft, warm=%d tokens): %s\n",
                                    id_task, bytes_needed / (1024 * 1024),
                                    (double) cells_needed * bytes_per_cell_total / (1024.0 * 1024.0),
                                    id_slot_plan, have_rows, cells_needed, have_rows_draft, warm_tokens,
                                    bytes_needed == 0 ? "warm-resume, no growth" : "marginal");
                        }

                        const float ratio = params_base.keep_free_ratio;

                        // One fit evaluation: per-device when the slot's pools exist,
                        // aggregate otherwise. Re-queried after every eviction (free VRAM moves).
                        auto vram_fits = [&]() -> server_vram_fit {
                            if (per_device_mode) {
                                return server_check_vram_per_device(ratio, cells_needed,
                                                                    have_rows, have_rows_draft, grow_pools);
                            }
                            // Aggregate mode (no backing yet): no detour verdict — a fresh pool
                            // has nothing to evacuate; a VRAM shortfall here is a real refusal.
                            return { server_check_vram_available(ratio, bytes_needed), 0, false, "" };
                        };

                        auto fit0 = vram_fits();
                        if (!fit0.all_fit && per_device_mode && fit0.shadow_bytes > 0 &&
                                !fit0.detour_infeasible &&
                                server_host_ram_available() >= fit0.shadow_bytes) {
                            // D5 middle verdict: VRAM is short for the Tier-1 staging of some
                            // (pool, device) pairs, but host RAM can cover their detour shadows.
                            // Admit WITHOUT evicting anyone — resize_kv evacuates the short
                            // pairs through system RAM and restores them in place. Destroying
                            // another stream's warm state to avoid a few-hundred-ms PCIe detour
                            // would be the wrong trade (liveness contract: progress > warmth).
                            SRV_INF("stream: task %d admitted with RAM detour expected: %.0f MiB host shadow for the short pairs\n%s",
                                    id_task, (double) fit0.shadow_bytes / (1024.0 * 1024.0), fit0.failures.c_str());
                        } else if (!fit0.all_fit) {
                            SRV_WRN("stream: VRAM pre-check failed for task %d, attempting eviction...\n%s", id_task, fit0.failures.c_str());

                            // Find and evict candidates using tiered policy. Each slot is
                            // evicted at most once per cascade: re-evicting an already-emptied
                            // row frees nothing (observed 2026-12-16 19:31: five passes burned
                            // on one victim while others went untried).
                            int attempts = 0;
                            const int max_attempts = static_cast<int>(slots.size());
                            std::vector<int> evicted_ids;

                            while (!vram_fits().all_fit && attempts < max_attempts) {
                                // Find best eviction candidate. The task's own planned row is
                                // protected: evicting it would destroy the warm state this very
                                // task resumes from (2026-12-16 prefill loop). When nothing else
                                // is evictable, the search returns -1 and the refusal path below
                                // 503s the task - warm state survives, retry re-attaches.
                                const int eviction_idx = server_find_eviction_candidate(slots, sp.rr_next, sp, plan.id_slot, evicted_ids);

                                if (eviction_idx < 0 || eviction_idx >= static_cast<int>(slots.size())) {
                                    SRV_WRN("stream: no more eviction candidates for task %d\n", id_task);
                                    break;
                                }

                                auto & victim = slots[eviction_idx];
                                evicted_ids.push_back(victim.id);
                                SRV_INF("stream: evicting slot %d (tier=%d) for task %d\n",
                                       eviction_idx,
                                       server_eviction_tier(victim, sp.rr_next, static_cast<int32_t>(slots.size())),
                                       id_task);

                                // Actually reclaim the victim's VRAM. release() alone keeps
                                // its KV as a conversation-key reservation and reclaims nothing.
                                // Free the stream backing ([KV-FREE] markers), drop the row
                                // reservation so a later keyed request re-prefills cold. A
                                // victim that is still processing gets its normal release first.
                                if (victim.is_processing()) {
                                    victim.release();
                                }
                                stream_release_slot_backing(sp, victim.id);
                                if (victim.slot_table) {
                                    victim.slot_table->clear_reservation(victim.id);
                                }
                                // Token-history-only clear: prompt_clear() would run seq_rm
                                // through the slot's common_memory wrapper, which resolves to
                                // the CONTEXT'S ACTIVE memory — for a non-focused victim that
                                // is another live slot's pool, and in stream mode every slot
                                // shares seq 0. That wipes an unrelated conversation's warm
                                // KV (observed 2026-12-16: pos_min==-1 abort on the next
                                // full-match task). The victim's cells die with its freed
                                // pool; only the stale token state needs dropping here.
                                victim.prompt.clear();

                                ++attempts;
                            }

                            auto fit_final = vram_fits();
                            if (!fit_final.all_fit) {
                                // growth refusal (case 2): even after evicting every candidate the
                                // server cannot create more space. Reject the task; the client is
                                // expected to requeue when it sees the overload error.
                                LOG_INF("[KV-GROW-REFUSED] task %d: VRAM exhausted after eviction attempts (need %u rows, have %u)\n%s",
                                        id_task, cells_needed, have_rows, fit_final.failures.c_str());
                                send_error(task, "stream overload: KV capacity exhausted", ERROR_TYPE_SERVER_OVERLOADED);
                                break; // drop the task
                            } else {
                                SRV_INF("stream: eviction succeeded, sufficient VRAM now available\n");
                            }
                        }
                    }
                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        // (stream mode: subject to the admission cap, see defer_capacity)
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer_capacity(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later;
                        // STOP rows count as unavailable: their release sweep does the teardown
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer_capacity(std::move(task));
                        break;
                    }

                    // the launch (or its decline) settles the row ownership: clear our
                    // grace state so a later re-park re-arms the window
                    if (slot && slot->id == task.grace_row) {
                        slot_table->release_waiter(task.grace_row, task.id);
                        task.grace_row = -1;
                        task.grace_until_ms = -1;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer_capacity(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    // Stream mode: bind this slot's pool so the prompt-cache save/restore below
                    // (prompt_save / restore_entry / shared-prefix) reads/writes its own KV +
                    // SSM/SWA, not whatever pool was last active from a previous round.
                    if (sp.enabled && slot) {
                        if (!stream_ensure_active_slot(ctx_tgt, ctx_dft, spec.get(), batch.view.batch.get(),
                                slot->id, task.id, stream_pool_required_cells(task.n_tokens(), params_base.kv_chunk_size), sp)) {
                            // KV backing could not be created/bound (VRAM). NEVER launch: decode
                            // would run against absent/dangling memory. Fail just this task - the
                            // client may retry; other slots' backings are untouched. 2026-12-25:
                            // before this check existed, a failed creation threw uncaught and
                            // terminated the whole server.
                            SRV_ERR("[BACKING-FAIL] stream: cannot create/bind KV backing for slot %d (task %d) - failing task\n",
                                    slot->id, task.id);
                            send_error(task, "stream overload: KV backing creation failed", ERROR_TYPE_SERVER_OVERLOADED);
                            break; // drop the task (not launched yet)
                        }
                    }

                    if (plan.update_cache && prompt_cache &&
                            !update_prompt_cache(*slot, plan.entry_index, plan.is_move, plan.matched_len, batch.view.batch.get())) {
                        // Cache-restore backing swap failed: update_prompt_cache put the
                        // extracted entry back and left the slot unbacked. Do NOT launch.
                        SRV_ERR("[CACHE-RESTORE-FAIL] stream: task %d not launched (slot %d backing failure)\n",
                                task.id, slot->id);
                        send_error(task, "stream overload: KV backing creation failed", ERROR_TYPE_SERVER_OVERLOADED);
                        break; // drop the task (not launched yet)
                    }

                    // PREFIX SHARING (2026-11-28 Phase 2): the plan picked a live row's
                    // checkpoint to restore into this fresh slot - apply it before the
                    // prompt is processed so the existing n_past logic picks up where it ends.
                    // The source row is untouched: reading its shared_ptr state changes nothing.
                    if (plan.share_ckpt && !task.is_parent() && !task.tokens.has_mtmd
                            && task.params.n_cache_reuse == 0) {
                        const bool share_enabled = prefix_share_enabled();

                        if (share_enabled) {
                            const auto & ck = *plan.share_ckpt;

                            bool ok = true;
                            if (!ck.data_tgt.empty()) {
                                const size_t n = llama_state_seq_set_data_ext(slot->ctx_tgt,
                                        ck.data_tgt.data(), ck.data_tgt.size(), kv_seq_of(slot->id, slot->ctx_tgt), LLAMA_STATE_SEQ_FLAGS_NONE);
                                ok = (n == ck.data_tgt.size());
                                if (!ok) {
                                    SLT_ERR(*slot, "failed to restore shared prefix state with size %zu\n", ck.data_tgt.size());
                                }
                            }
                            if (ok && slot->ctx_dft != nullptr && !ck.data_dft.empty()) {
                                const size_t n = llama_state_seq_set_data_ext(slot->ctx_dft,
                                        ck.data_dft.data(), ck.data_dft.size(), kv_seq_of(slot->id, slot->ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE);
                                ok = (n == ck.data_dft.size());
                                if (!ok) {
                                    SLT_WRN(*slot, "failed to restore shared draft prefix state with size %zu\n", ck.data_dft.size());
                                }
                            }
                            if (ok && spec.get() != nullptr && !ck.data_spec.empty()) {
                                common_speculative_set_state(spec.get(), kv_seq_of(slot->id, slot->ctx_dft), ck.data_spec);
                            }

                            if (ok) {
                                // seed the prompt with the shared prefix: n_past below becomes
                                // share_len and only [share_len, |prompt|) is decoded
                                const auto & all = task.tokens.get_tokens();
                                llama_tokens prefix(all.begin(), all.begin() + ck.n_tokens);
                                slot->prompt.tokens = server_tokens(prefix, false);

                                SLT_INF(*slot, "shared prefix from row %d: %" PRId64 " tokens (task %d)\n", plan.share_from, ck.n_tokens, id_task);
                                if (pc_instr_enabled()) {
                                    SLT_INF(*slot, "SHARE_USE slot=%d src=%d tok=%" PRId64 "\n", slot->id, plan.share_from, ck.n_tokens);
                                }
                            }
                        }
                    }

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // legacy close path (realtime, fallbacks): mark the row STOP
                    // and release its slot; the slot's release returns it to IDLE.
                    if (slot_table) {
                        slot_table->request_stop(task.id_target);
                    }

                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_STATUS_GET:
                {
                    // Instantaneous load snapshot for /status (concepts/status-endpoint-draft.txt).
                    // Sampled HERE, in the decode loop: slot/KV state belongs to this thread (P4).
                    auto res = std::make_unique<server_task_result_status>();
                    res->id               = task.id;
                    res->n_slots_total    = (int) slots.size();
                    res->n_tasks_deferred = queue_tasks.queue_tasks_deferred_size();
                    res->kv_chunk_size    = params_base.kv_chunk_size;
                    res->keep_free_ratio  = params_base.keep_free_ratio;

                    // global mode: one per server (P6); activity is per-stream below
                    res->kv_mode = sp.enabled       ? "stream"
                                : params_base.kv_unified ? "unified"
                                :                         "non-unified";

                    // per-stream entries + row aggregates. Rows exist only where a slot has
                    // KV backing (stream mode); other modes report mode.kv and empty streams[].
                    uint64_t rows_in_use_sum = 0;
                    uint64_t rows_alloc_sum  = 0;
                    for (size_t i = 0; i < slots.size(); ++i) {
                        server_slot & slot = slots[i];

                        if (slot.is_processing()) {
                            res->n_slots_busy++;
                        } else {
                            res->n_slots_idle++;
                        }

                        if (i >= sp.slot_memories.size() || sp.slot_memories[i] == nullptr) {
                            continue; // seat not backed (never assigned, or released)
                        }

                        llama_memory_t mem = sp.slot_memories[i];

                        // live occupancy of this stream: position count in its own memory.
                        // Seq ids are always 0 in stream mode (kv_seq_of); -1 when empty -> 0.
                        const llama_pos pos_max  = llama_memory_seq_pos_max(mem, 0);
                        const uint64_t rows_used = pos_max >= 0 ? (uint64_t) (pos_max + 1) : 0;

                        // allocated capacity of this stream's pool (rows-per-stream, unit-safe)
                        const uint64_t rows_alloc = llama_memory_kv_rows_allocated(mem);

                        rows_in_use_sum += rows_used;
                        rows_alloc_sum  += rows_alloc;

                        // conversation id: the slot's prompt-cache key. Reserved-idle seats keep
                        // their KV under that key, so it stays readable while the seat is idle.
                        const json cache_id = slot.prompt.cache_key.empty()
                                ? json(nullptr)
                                : json(slot.prompt.cache_key);

                        res->streams_data.push_back({
                            {"id_slot",      (int) i},
                            {"cache_id",     cache_id},
                            {"in_use_cells", rows_used},
                        });
                    }

                    res->kv_rows_in_use = rows_in_use_sum;
                    res->kv_rows_total  = rows_alloc_sum;

                    // VRAM admission headroom: the very quantity [VRAM-PRECHECK] logs
                    const auto vram = server_vram_available_with_reserve(params_base.keep_free_ratio);
                    res->vram_available_with_reserve = vram.first;

                    // stamps: wall-clock ms for consumers, monotonic uptime seconds
                    res->ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
                    if (metrics.t_start > 0) {
                        res->uptime_s = (ggml_time_us() - metrics.t_start) / 1000000;
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_CACHE_DELETE:
                {
                    // Targeted conversation reclamation by prompt_cache_key
                    // (concepts/cache-delete-endpoint.txt): delete everything the slot
                    // holds for this conversation - its stream buffers (stream mode),
                    // prompt state + checkpoints, any shared prompt-cache entries under
                    // the same key - and drop the row's key reservation.
                    const std::string key = task.prompt_cache_key;

                    // An empty key would match every UNKEYED row (their cache_key is ""):
                    // refuse at the source instead of deleting a random conversation.
                    if (key.empty()) {
                        send_error(task, "delete requires a prompt_cache_key", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // key -> slot resolution: same source /status reports.
                    server_slot * target = nullptr;
                    for (auto & s : slots) {
                        if (s.prompt.cache_key == key) {
                            if (target != nullptr) {
                                SRV_WRN("[CACHE-DELETE] DIVERGENCE: more than one slot claims key %.8s\n", key.c_str());
                            }
                            target = &s;
                            break;
                        }
                    }
                    if (target == nullptr) {
                        SRV_WRN("[CACHE-DELETE] task %d: no conversation with this id\n", task.id);
                        send_error(task, "no cached conversation with this id", ERROR_TYPE_NOT_FOUND);
                        break;
                    }

                    // Row-state semantics (design decision 1): IDLE -> delete. STOP means
                    // the connection closed but the server is still finishing its cycle -
                    // client-side close-then-delete is sequential, server-side it overlaps;
                    // defer until the row releases. A truly active conversation gets an
                    // HTTP error.
                    const bool stopped = target->slot_table && target->slot_table->is_stopped(target->id);
                    if (target->is_processing()) {
                        if (stopped) {
                            SRV_INF("[CACHE-DELETE] task %d: slot %d finishing a closed conversation - deferring\n",
                                    task.id, target->id);
                            queue_tasks.defer(std::move(task));
                        } else {
                            SRV_WRN("[CACHE-DELETE] task %d: REFUSED - slot %d is actively generating\n",
                                    task.id, target->id);
                            send_error(task, "conversation is active; delete refused", ERROR_TYPE_UNAVAILABLE);
                        }
                        break;
                    }

                    // Accounting BEFORE the release.
                    const size_t n_tokens_erased = target->prompt.tokens.size();
                    uint64_t freed_rows = 0;
                    double   freed_mib  = 0.0;

                    if (sp.enabled) {
                        // Stream mode: all four pools of the slot die together
                        // ([KV-FREE] markers from the allocators' destructors).
                        const int i_slot = target->id;
                        if (i_slot >= 0 && i_slot < (int32_t) sp.slot_memories.size() && sp.slot_memories[i_slot]) {
                            freed_rows = llama_memory_kv_rows_allocated(sp.slot_memories[i_slot]);
                        }
                        double bytes = 0.0;
                        auto add_pool_bytes = [&bytes](const std::vector<std::unique_ptr<llama_stream_pool_allocator>> & vec, int i) {
                            if (i >= 0 && i < (int32_t) vec.size() && vec[i]) {
                                bytes += (double) vec[i]->total_bytes();
                            }
                        };
                        add_pool_bytes(sp.allocators,          i_slot);
                        add_pool_bytes(sp.allocators_idx,      i_slot);
                        add_pool_bytes(sp.allocators_dft,      i_slot);
                        add_pool_bytes(sp.allocators_dft_idx,  i_slot);
                        freed_mib = bytes / (1024.0 * 1024.0);

                        // Bound-slot invariant (server_find_eviction_candidate): the contexts'
                        // active-memory pointers must never reference freed memory. An idle slot
                        // can still be the LAST BOUND one; unbind it here so the next round's
                        // ensure_active_slot re-binds (and re-points the batch/spec views)
                        // before any decode touches memory.
                        if (sp.active_slot   == i_slot) { sp.active_slot   = -1; }
                        if (sp.sched_current == i_slot) { sp.sched_current = -1; }

                        stream_release_slot_backing(sp, i_slot);

                        // The freed pools ARE an allocation change: emit the new total
                        // right away - no decode round follows a delete, so the
                        // per-round poll would not fire until unrelated traffic arrives.
                        server_kv_summary_check(sp);

                        // Token-history-only clear: prompt_clear() would run seq_rm through
                        // the context's ACTIVE memory, and in stream mode every slot shares
                        // seq 0 (the 2026-12-16 incident). The cells die with the freed pools.
                        target->prompt.clear();
                    } else {
                        // Unified / non-unified: each slot owns its seq_id in the shared
                        // pool, so prompt_clear()'s seq_rm targets exactly this slot's rows
                        // (SLOT_ERASE precedent).
                        target->prompt_clear();
                        freed_rows = n_tokens_erased; // rows logically freed (= erased tokens)
                    }

                    // Purge shared prompt-cache entries under the same key (host side).
                    // Checkpoints are shared_ptr<const ...>: erasing an entry only drops the
                    // cache's reference; live sharers keep their data. Same-thread mutation,
                    // same as every other states[] writer.
                    size_t n_entries_purged = 0;
                    double host_bytes_purged = 0.0;
                    if (prompt_cache) {
                        for (auto it = prompt_cache->states.begin(); it != prompt_cache->states.end(); ) {
                            if (it->prompt.cache_key == key) {
                                host_bytes_purged += (double) it->size();
                                it = prompt_cache->states.erase(it);
                                ++n_entries_purged;
                            } else {
                                ++it;
                            }
                        }
                        if (n_entries_purged > 0) {
                            prompt_cache->update();
                        }
                    }

                    bool reservation_cleared = false;
                    if (target->slot_table) {
                        target->slot_table->clear_reservation(target->id);
                        reservation_cleared = true;
                    }

                    // The conversation is FORGOTTEN: drop the slot-side owner record and
                    // the admission record (they describe state that no longer exists).
                    target->prompt.cache_key.clear();
                    target->id_admit_task = -1;
                    target->id_admit_warm = -1;

                    SRV_WRN("[CACHE-DELETE] task %d: slot %d key %.8s - freed %llu rows (%.1f MiB device), "
                            "erased %zu tokens, purged %zu cache entries (%.1f MiB host), reservation %s\n",
                            task.id, target->id, key.c_str(),
                            (unsigned long long) freed_rows, freed_mib,
                            n_tokens_erased, n_entries_purged, host_bytes_purged / (1024.0 * 1024.0),
                            reservation_cleared ? "cleared" : "kept");

                    auto res = std::make_unique<server_task_result_cache_delete>();
                    res->id                  = task.id;
                    res->id_slot             = target->id;
                    res->cache_id            = key;
                    res->stream_mode         = sp.enabled;
                    res->freed_rows          = freed_rows;
                    res->freed_mib           = freed_mib;
                    res->n_tokens_erased     = n_tokens_erased;
                    res->reservation_cleared = reservation_cleared;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();

                // the failed batch may not have reached the memory, so the cached prompt cannot be trusted
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // Phase 1: honor STOP rows marked by closed connections. The slot's
        // last decode cycle is already done, so release it now; its KV stays
        // under the conversation key as a reservation (release() does that).
        if (slot_table) {
            for (auto & slot : slots) {
                if (slot.is_processing() && slot_table->is_stopped(slot.id)) {
                    SLT_INF(slot, "%s", "releasing stopped slot (connection closed)\n");
                    slot.release();
                }
            }
        }

        // Multi-slot sequential scheduler: lock onto one slot at a time and keep it while it
        // has live work; otherwise take the next eligible slot (lowest id). A slot drops out
        // as soon as its generation stops for any reason (EOS, stop condition, release on
        // connection close) — those paths clear has_next_token / set the state to IDLE.
        //
        // Timesliced round-robin (2026-12-25): while MORE THAN ONE slot has live work, the
        // lock holder yields after SCHED_SLICE_MS even mid-generation, so no stream can
        // monopolize the server (one ran at ~99.9% and starved the others to death). The
        // yield is clock-bound, never arrival-bound: an earlier attempt that gave freshly
        // launched tasks priority chopped fragile streams whenever a busy session happened
        // to fire a task - fixed quanta treat every slot alike. A paused generation resumes
        // when the lock returns to it (per-slot KV state survives; the bind path re-points
        // the contexts). With a single live slot no rotation fires - lone work runs at full
        // speed, zero churn.
        if (sp.enabled) {
            const auto has_live_work = [](const server_slot & s) {
                return (s.state == SLOT_STATE_STARTED || s.state == SLOT_STATE_PROCESSING_PROMPT) ||
                       (s.state == SLOT_STATE_GENERATING && s.has_next_token);
            };

            int n_live = 0;
            for (const auto & s : slots) {
                if (has_live_work(s)) {
                    ++n_live;
                }
            }

            const int64_t now_ms = ggml_time_ms();
            const bool lock_invalid = !(sp.sched_current >= 0 && sp.sched_current < (int32_t) slots.size()
                                        && has_live_work(slots[sp.sched_current]));
            const bool slice_expired = (now_ms - sp.sched_lock_since_ms) >= SCHED_SLICE_MS;

            if (lock_invalid || (slice_expired && n_live > 1)) {
                if (!lock_invalid) {
                    SRV_INF("stream: timeslice expired on slot %d (%d live slots) - rotating\n",
                            sp.sched_current, n_live);
                }
                sp.sched_current = -1;

                // Round-robin selection among active slots (concepts/stream-management-scheduling.txt):
                // start from rr_next and cycle through slots with live work.
                const size_t n_slots = slots.size();
                for (size_t i = 0; i < n_slots; ++i) {
                    const size_t idx = (sp.rr_next + i) % n_slots;
                    if (has_live_work(slots[idx])) {
                        sp.sched_current = slots[idx].id;
                        // Set rr_next to the position after the selected slot for next time
                        sp.rr_next = (idx + 1) % n_slots;
                        sp.sched_lock_since_ms = now_ms;

                        SRV_INF("stream: round-robin -> slot %d\n", sp.sched_current);
                        break;
                    }
                }
            }

            // TTS and realtime conversations drive their own decode loops and cannot be served
            // through the per-slot memory switch — reject them in stream mode.
            for (auto & slot : slots) {
                if (slot.is_processing() && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                    SLT_ERR(slot, "%s", "rejected: TTS/realtime is not supported in stream mode\n");
                    send_error(slot, "TTS/realtime not supported in stream mode", ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }

        // Re-offer grace waiters whose 100ms window expired while their row stayed busy.
        // Promotion happens only on slot release (pop_deferred_task), so without this
        // sweep an expired keyless waiter would sit in queue_tasks_deferred forever and
        // never reach the fallback-admission path of process_single_task.
        queue_tasks.promote_due_deferred_tasks(ggml_time_ms());

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        // Switch the context's active memory to the focused slot BEFORE pre_decode: the batch
        // build runs prompt-cache and position queries (llama_get_memory) that must see the
        // focused slot's KV, not the previous round's. Only on change — consecutive rounds on
        // the same slot keep it.
        if (sp.enabled && sp.sched_current >= 0 && sp.sched_current != sp.active_slot) {
            // Lazily create this slot's KV backing on its first assignment and bind it as the
            // active memory (has_live_work guarantees a task for the capacity math).
            const uint32_t n_cells = stream_pool_required_cells(slots[sp.sched_current].task->n_tokens(), params_base.kv_chunk_size);
            if (!stream_ensure_active_slot(ctx_tgt, ctx_dft, spec.get(), batch.view.batch.get(),
                    sp.sched_current, slots[sp.sched_current].task->id, n_cells, sp)) {
                SRV_ERR("stream: failed to bind slot %d\n", sp.sched_current);
                abort_all_slots("stream: failed to bind slot " + std::to_string(sp.sched_current));
                return;
            }
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        // per-round log: tokens evaluated and their slot composition (fllama style)
        if (batch.size() > 0) {
            std::vector<bool> in_batch(slots.size(), false);
            int n_slots_in_batch = 0;
            int single_slot_id   = -1;
            std::vector<int> slot_ids;
            for (const auto & t : batch.tokens) {
                if (!in_batch[t.id_slot]) {
                    in_batch[t.id_slot] = true;
                    ++n_slots_in_batch;
                    single_slot_id     = t.id_slot;
                    slot_ids.push_back(t.id_slot);
                }
            }

            int64_t n_queued = 0;
            std::vector<int> queued_ids;
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_STARTED || slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                    if (slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME) {
                        const int64_t q = std::max(0, slot.task->n_tokens() - slot.prompt.n_tokens());
                        n_queued += q;
                        if (q > 0) {
                            queued_ids.push_back(slot.id);
                        }
                    }
                }
            }

            char queue_info[160] = "";
            if (n_queued > 0) {
                std::sort(queued_ids.begin(), queued_ids.end());
                if (queued_ids.size() == 1) {
                    snprintf(queue_info, sizeof(queue_info), " (%lld tokens queued in slot #%d)",
                             (long long) n_queued, queued_ids[0]);
                } else {
                    std::string ids;
                    for (int id : queued_ids) {
                        char one[16];
                        snprintf(one, sizeof(one), "%s#%d", ids.empty() ? "" : " ", id);
                        ids += one;
                    }
                    snprintf(queue_info, sizeof(queue_info), " (%lld tokens queued in %zu slots (%s))",
                             (long long) n_queued, queued_ids.size(), ids.c_str());
                }
            }
            char slot_desc[128];
            if (n_slots_in_batch == 1) {
                snprintf(slot_desc, sizeof(slot_desc), "slot #%d", single_slot_id);
            } else if (n_slots_in_batch <= 10) {
                std::sort(slot_ids.begin(), slot_ids.end());
                std::string ids;
                for (int id : slot_ids) {
                    char one[16];
                    snprintf(one, sizeof(one), "%s#%d", ids.empty() ? "" : " ", id);
                    ids += one;
                }
                snprintf(slot_desc, sizeof(slot_desc), "%d slots (%s)", n_slots_in_batch, ids.c_str());
            } else {
                snprintf(slot_desc, sizeof(slot_desc), "%d slots", n_slots_in_batch);
            }
            LOG_INF("srv  evaluating %d tokens in %s%s\n", batch.size(), slot_desc, queue_info);
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                if (stream_kv_grow_refused) {
                    // growth refusal for the focused stream only: that slot is already released and
                    // its client got the 503; end this round and keep every other stream running
                    stream_kv_grow_refused = false;
                    LOG_INF("srv: evaluation round ended by growth refusal, continuing with remaining streams\n");
                    break; // stop any further processing
                }

                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }

        // Per-round [KV-SUMMARY] poll: decode-time KV growth happens inside libllama
        // (llama-context.cpp decode path) and is invisible to the server mid-round;
        // this check emits only when some stream's allocation actually changed.
        if (sp.enabled) {
            server_kv_summary_check(sp);
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (kv_seq_of(slot.id, slot.ctx_tgt), n_keep            , n_keep + n_discard);
                slot.mem.seq_add(kv_seq_of(slot.id, slot.ctx_tgt), n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            // in stream mode only the focused slot is processed this round
            if (sp.enabled && slot.id != sp.sched_current) {
                return;
            }

            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), kv_seq_of(slot.id, ctx_dft)).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), kv_seq_of(slot.id, ctx_tgt)),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), kv_seq_of(slot.id, ctx_tgt)));

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), kv_seq_of(slot.id, ctx_dft)) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                common_speculative_draft(spec.get());
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), kv_seq_of(slot.id, ctx_dft), ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, kv_seq_of(slot.id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        // big-prefill rule: if some slot's pending prefill alone fills the whole batch,
        // dedicate this round to it (decode stalls one round). Never pick a slot whose
        // prompt cannot fit one empty batch - it would block everything forever.
        server_slot * big_prefill = nullptr;

        // check if sticky_prefill is still active
        // (in stream mode only the focused slot may claim a dedicated prefill round)
        if (sticky_prefill && sp.enabled && sticky_prefill->id != sp.sched_current) {
            sticky_prefill = nullptr;
        }
        if (sticky_prefill) {
            const auto & s = *sticky_prefill;
            // continue with the same slot if it's still in prefill state and has tokens to process
            if ((s.state == SLOT_STATE_STARTED || s.state == SLOT_STATE_PROCESSING_PROMPT) &&
                s.task->n_tokens() > s.prompt.n_tokens()) {
                big_prefill = sticky_prefill;
            } else {
                // sticky slot is done, clear it
                sticky_prefill = nullptr;
            }
        }

        if (!big_prefill) {
            iterate(slots, [&](server_slot & slot) {
                if (sp.enabled && slot.id != sp.sched_current) {
                    return;
                }

                if (slot.state != SLOT_STATE_STARTED && slot.state != SLOT_STATE_PROCESSING_PROMPT) {
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                const int pending = slot.task->n_tokens() - slot.prompt.n_tokens();
                if (pending < n_batch) {
                    return;
                }

                if (!slot.can_split()) {
                    const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                    if (slot.task->n_tokens() > n_batch_max) {
                        return; // will never fit one batch - cannot be dedicated
                    }
                }

                const int best    = big_prefill ? big_prefill->task->n_tokens() - big_prefill->prompt.n_tokens() : -1;
                if (pending > best) {
                    big_prefill = &slot;
                }
            });

            // remember the chosen slot for next round
            sticky_prefill = big_prefill;
        }

        if (big_prefill) {
            SLT_DBG(*big_prefill, "big prefill: %d tokens in queue (n_batch = %d), dedicating round\n",
                    big_prefill->task->n_tokens() - big_prefill->prompt.n_tokens(), n_batch);
        }

        // update the batch with the sampled/drafted tokens; skipped on big-prefill rounds (decode stalls one round)
        if (!big_prefill) {
            iterate(generating, [&](server_slot & slot) {
                if (sp.enabled && slot.id != sp.sched_current) {
                    return;
                }
                slot.handle_last_sampled_token(batch);
            });
        }

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                // in stream mode only the focused slot contributes tokens to this round
                if (sp.enabled && slot.id != sp.sched_current) {
                    return;
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // Stream mode: pre-allocate enough KV capacity for prompt + 4K generation headroom
                        if (sp.enabled && sp.sched_current >= 0 && sp.sched_current < (int32_t)sp.slot_memories.size()) {
                            const uint32_t n_prompt = slot.task->n_tokens();
                            const uint32_t n_required = stream_pool_required_cells(n_prompt, params_base.kv_chunk_size);

                            llama_memory_t slot_mem = sp.slot_memories[sp.sched_current];
                            if (slot_mem) {
                                // Grow this prompt's capacity if the pool is too small: pools are
                                // created from the first prompt's formula and only ever grow. Main
                                // and MTP stay in lockstep; generation-time exhaustion grows the
                                // same way via the context's decode path.
                                bool ok = llama_memory_ensure_kv_capacity(slot.ctx_tgt, slot_mem, n_required);

                                // Lockstep invariant: the draft pools may only grow when the
                                // main pools reached the required capacity. Growing draft while
                                // main failed lets draft run AHEAD of main — its extra chunk sits
                                // on the same devices and steals exactly the VRAM main's grow
                                // needs (observed 2026-12-16: main OOM'd on ROCm1/2, draft then
                                // grew one chunk ahead on ROCm2, making every retry harder).
                                if (ok && !sp.slot_memories_dft.empty() &&
                                    sp.sched_current < (int32_t)sp.slot_memories_dft.size() &&
                                    sp.slot_memories_dft[sp.sched_current]) {
                                    ok = llama_memory_ensure_kv_capacity(ctx_dft, sp.slot_memories_dft[sp.sched_current], n_required);
                                }

                                if (!ok) {
                                    SLT_WRN(slot, "stream: failed to pre-allocate KV capacity of %u cells\n", n_required);
                                    // Refuse the task outright. Returning alone is NOT enough:
                                    // the slot state already advanced to PROCESSING_PROMPT, so
                                    // the next round would skip this capacity check entirely and
                                    // evaluate on insufficient (possibly half-grown) capacity.
                                    // The client sees the overload error and requeues, per the
                                    // established growth-refusal semantics.
                                    send_error(slot, "stream overload: KV capacity exhausted", ERROR_TYPE_SERVER_OVERLOADED);
                                    slot.release();
                                    add_ok = false;
                                    return;
                                }

                                SLT_INF(slot, "stream: KV capacity ensured (%u cells for prompt=%u + 4096 headroom)\n",
                                        n_required, n_prompt);

                                // Emit summary iff some stream's allocation changed.
                                server_kv_summary_check(sp);
                            }
                        }

                        // RECHECK for shared prefix at prefill start (2026-11-28): scan other
                        // live slots' checkpoints now that sequential prefill has given them a chance
                        // to save their state. This catches the case where both tasks were planned
                        // simultaneously before either had saved any checkpoints.
                        {
                            const bool share_enabled = prefix_share_enabled();

                            if (share_enabled &&
                                !slot.task->is_parent() &&
                                !slot.task->tokens.has_mtmd &&
                                slot.task->params.n_cache_reuse == 0 &&
                                slot.prompt.tokens.empty()) {

                                // Find the best matching checkpoint from other slots
                                std::shared_ptr<const common_prompt_checkpoint> best_ckpt = nullptr;
                                int best_from_id = -1;
                                size_t best_len = 0;

                                for (auto & other : slots) {
                                    if (&other == &slot || other.id == slot.id) {
                                        continue;
                                    }

                                    if (other.prompt.tokens.empty()) {
                                        continue;
                                    }

                                    // Compute the common prefix length between this task and the other slot's prompt
                                    const size_t lcp = other.prompt.tokens.get_common_prefix(slot.task->tokens);
                                    if (lcp == 0) {
                                        continue;
                                    }

                                    // Find the largest checkpoint on the other slot that fits within this common prefix
                                    for (const auto & ck : other.prompt.checkpoints) {
                                        const auto & c = *ck;
                                        if (static_cast<size_t>(c.n_tokens) > lcp) {
                                            continue; // too far ahead
                                        }
                                        if (c.pos_min != 0 || c.data_tgt.empty()) {
                                            continue; // not a valid full-prefix state
                                        }

                                        if (!best_ckpt || c.n_tokens > best_ckpt->n_tokens) {
                                            best_ckpt = ck;
                                            best_from_id = other.id;
                                            best_len = c.n_tokens;
                                        }
                                    }
                                }

                                // If we found a good shared checkpoint, restore it
                                if (best_ckpt && best_len > 0) {
                                    bool ok = true;

                                    const auto & ck = *best_ckpt;

                                    if (!ck.data_tgt.empty()) {
                                        const size_t n = llama_state_seq_set_data_ext(ctx_tgt,
                                                ck.data_tgt.data(), ck.data_tgt.size(), kv_seq_of(slot.id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_NONE);
                                        ok = (n == ck.data_tgt.size());
                                        if (!ok) {
                                            SLT_ERR(slot, "failed to restore shared prefix state with size %zu\n", ck.data_tgt.size());
                                        }
                                    }

                                    if (ok && ctx_dft != nullptr && !ck.data_dft.empty()) {
                                        const size_t n = llama_state_seq_set_data_ext(ctx_dft,
                                                ck.data_dft.data(), ck.data_dft.size(), kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_NONE);
                                        ok = (n == ck.data_dft.size());
                                        if (!ok) {
                                            SLT_WRN(slot, "failed to restore shared draft prefix state with size %zu\n", ck.data_dft.size());
                                        }
                                    }

                                    if (ok && spec.get() != nullptr && !ck.data_spec.empty()) {
                                        common_speculative_set_state(spec.get(), kv_seq_of(slot.id, ctx_dft), ck.data_spec);
                                    }

                                    if (ok) {
                                        // Seed the prompt with the shared prefix tokens
                                        const auto & all = slot.task->tokens.get_tokens();
                                        llama_tokens prefix(all.begin(), all.begin() + best_len);
                                        slot.prompt.tokens = server_tokens(prefix, false);

                                        SLT_INF(slot, "RECHECK: shared prefix from row %d: %" PRId64 " tokens (task %d)\n",
                                                best_from_id, best_len, slot.task->id);

                                        if (pc_instr_enabled()) {
                                            SLT_INF(slot, "SHARE_USE_RECHECK slot=%d src=%d tok=%" PRId64 "\n",
                                                    slot.id, best_from_id, best_len);
                                        }
                                    }
                                }
                            }
                        }

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            // an encoder-decoder model processes the prompt again, so its media chunks go to the encoder again
                            if (slot.task->params.cache_prompt && !slot.task->is_stateless() && !is_enc_dec) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (kv_seq_of(slot.id, slot.ctx_tgt), head_p, head_c);
                                            slot.mem.seq_add(kv_seq_of(slot.id, slot.ctx_tgt), head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), kv_seq_of(slot.id, ctx_tgt));
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, kv_seq_of(slot.id, ctx_tgt), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, kv_seq_of(slot.id, ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), kv_seq_of(slot.id, ctx_dft), cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);

                                        if (pc_instr_enabled()) {
                                            SLT_INF(slot, "CKPT_USE id_task=%d tok=%" PRId64 "\n", cur.id_task, cur.n_tokens);
                                        }
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);

                                        if (pc_instr_enabled()) {
                                            log_checkpoint_delete(slot, cur.id_task, cur.n_tokens, "invalidated");
                                        }

                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(kv_seq_of(slot.id, slot.ctx_tgt), p0, -1);

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!big_prefill || big_prefill == &slot) {
                            if (!add_prompt_mixed(slot)) {
                                return;
                            }
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch;
                    // on big-prefill rounds only the dedicated slot adds tokens
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch && (!big_prefill || big_prefill == &slot)) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // this keeps trailing reasoning tokens outside the snapshot, so they are re-processed on resume
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }

                        // automatic checkpoint every checkpoint_min_step tokens (position-based)
                        if (do_checkpoint && params_base.checkpoint_min_step > 0) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto min_step = params_base.checkpoint_min_step;

                            // do not add one within half of min_step from the end of the prompt
                            if (pos % min_step == 0 && (slot.task->n_tokens() - pos) > min_step / 2) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), kv_seq_of(slot.id, ctx_tgt));
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), kv_seq_of(slot.id, ctx_tgt));

                    // Create an unconditional checkpoint at the very end of the prompt (before generation starts)
                    if (slot.state == SLOT_STATE_DONE_PROMPT && do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                        do_checkpoint = false; // prevent duplicate from the regular logic below
                    }

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // avoid creating checkpoints too close to the beginning or end of the prompt, or too close together
                    const bool near_prompt_start = n_tokens_start < params_base.checkpoint_min_step;
                    const bool near_prompt_end = (slot.task->n_tokens() - pos_max) < params_base.checkpoint_min_step / 2;
                    do_checkpoint = do_checkpoint && (
                            !near_prompt_start &&
                            !near_prompt_end &&
                            (slot.prompt.checkpoints.empty() || n_tokens_start >= slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step));
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            // stream mode: each slot has its own dedicated KV pool. A FAILED_PREPARE (ret == 1)
            // on the focused slot means its pool ran out and the chunk-grow could not create more
            // space - growth refusal for that one stream only. Send the shared overload signal so
            // the client can requeue; leave every other stream's independent pool untouched.
            if (sp.enabled && ret == 1) {
                for (auto & slot : slots) {
                    if (slot.id != sp.sched_current || !slot.is_processing()) {
                        continue;
                    }

                    LOG_INF("[KV-GROW-REFUSED] slot %d: KV pool grow failed during decode, off=%d, n_batch=%d\n",
                            sp.sched_current, off, n_batch);
                    stream_kv_grow_refused = true;
                    send_error(slot, "stream overload: KV capacity exhausted", ERROR_TYPE_SERVER_OVERLOADED);
                    slot.release();
                    slot.prompt_clear();
                }

                // throw so the caller leaves the evaluation loop (a plain return false would retry
                // this batch against the just-released slot); the catch block turns this specific
                // case into a soft stop that keeps every other stream running
                throw std::runtime_error("stream KV growth refused");
            }

            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            queue_tasks.yield_to_queue([&]() {
                ok = common_speculative_process(spec.get(), batch.view);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            // in stream mode only the focused slot has tokens in this round's batch;
            // stale indices from other slots must not be checked against this view
            if (sp.enabled && slot.id != sp.sched_current) {
                return;
            }

            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // in stream mode only the focused slot was decoded this round; skip all others
            if (sp.enabled && slot.id != sp.sched_current) {
                return;
            }

            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), kv_seq_of(slot.id, ctx_dft), slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // keep a copy of the speculative batch indices for populating probs later
            auto spec_i_batch = std::vector<int32_t>(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay) {
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }

                // keep the invariant required by pre_decode(): when spec_draft is empty
                // (i.e. after this acceptance), spec_i_batch must be empty too
                slot.spec_i_batch.clear();

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (size = %zu)\n", ckpt.size());

                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, kv_seq_of(slot.id, slot.ctx_tgt), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, kv_seq_of(slot.id, slot.ctx_dft), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(kv_seq_of(slot.id, slot.ctx_tgt), ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                common_speculative_accept(spec.get(), kv_seq_of(slot.id, ctx_dft), accepted.size() - 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            slot.mem.seq_rm(kv_seq_of(slot.id, slot.ctx_tgt), slot.prompt.tokens.pos_next(), -1);

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                if (slot.task->params.sampling.n_probs > 0) {
                    const int tok_idx = spec_i_batch[i] - off;
                    if (tok_idx >= 0 && tok_idx < static_cast<int>(n_batch_tokens)) {
                        populate_token_probs(slot, result, slot.task->params.post_sampling_probs,
                                params_base.special, tok_idx);
                    }
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        auto reader = server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
        apply_task_cancel_routing(reader);
        return reader;
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

struct server_context_impl {
    friend struct server_context;

public:
    // per-model context set (multi-model support, Phase A): model, contexts,
    // slots and the decode loop. Created once in the constructor so its queue
    // stays addressable before load_model(); survives sleeping states
    // (destroy() empties its contents, a reload refills it).
    std::unique_ptr<server_model_set> ms;

    // shared response bus: every model set posts results here; response readers
    // (server_routes, CLI) consume from this single object
    server_response queue_results;

    // state change notifications (loading / sleeping), registered via set_state_callback
    server_state_callback_t callback_state = [](server_state, json) -> void {};

    // pass-throughs to the current model set for routes/meta consumers
    bool has_cap_chat() const { return ms->has_cap_chat(); }
    bool has_cap_tts() const { return ms->has_cap_tts(); }
    int n_ctx_slot() const { return ms->n_ctx_slot(); }
    const server_decision_context & decision() const { return ms->decision; }

    // for metrics aggregation across model sets
    server_metrics get_metrics() const { return ms->get_metrics(); }
    void reset_metrics_bucket() { ms->reset_metrics_bucket(); }

    llama_model * model_tgt() const { return ms->model_tgt; }
    mtmd_context * mctx() const { return ms->mctx; }
    const mtmd_helper_cap & mtmd_cap() const { return ms->mtmd_cap; }
    const mtmd_helper_init_opt & init_opt() const { return ms->init_opt; }
    const llama_vocab * vocab() const { return ms->vocab; }
    const llama_tokens & asr_prompt() const { return ms->asr_prompt; }
    bool is_enc_dec() const { return ms->is_enc_dec; }

    // load the model and initialize llama_context (may resume from sleeping)
    // returns true on success
    bool load_model(common_params & params);

    // terminate the task queue of the current model set (readers get an error)
    void terminate() { ms->queue_tasks.terminate(); }

    // get a new response reader, used by CLI application
    server_response_reader get_response_reader() { return ms->get_response_reader(); }

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    server_context_meta get_meta() const;

    // Apply the Phase 1 close routing to a response reader (see create_response).
    // A closed connection marks its tasks STOP in the slot table; the decode loop
    // honors STOP rows at the next cycle boundary. Tasks the table does not track
    // (still queued / never launched) fall back to the legacy CANCEL task, which
    // also cleans up their queue entries. No-op when disabled via
    // LLAMA_SERVER_TABLE_STOP=0 or before the table is built.
    void apply_task_cancel_routing(server_response_reader & reader) {
        ms->apply_task_cancel_routing(reader);
    }

    server_context_impl() :
        ms(new server_model_set(queue_results, callback_state)) {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            ms->destroy();
        }
    }

private:
    bool sleeping = false;

    // parameters of the current model set, kept for wake-from-sleep reloads
    common_params params_saved;

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            ms->destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_saved)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }
};

// shell-side load: owns the params snapshot and wires the task queue to the
// set's loop once per fresh load (resumes reuse the existing wiring, exactly
// as the old init()-only-once behavior required)
bool server_context_impl::load_model(common_params & params) {
    params_saved = params;

    const bool is_resume = sleeping;
    if (!ms->load_model(params, is_resume)) {
        return false;
    }

    if (!is_resume) {
        // wiring up server queues
        ms->queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return ms->process_single_task(std::move(task), is_yielding);
        });
        ms->queue_tasks.on_update_slots([this]() {
            ms->update_slots();
        });
        ms->queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });
    }

    return true;
}


//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->ms->params_base;
    // Stream mode admission queue: cap the capacity waits so overload is reported to clients
    // (503 overloaded_error) instead of accumulating as unbounded waiting work. Non-stream
    // modes leave the queue unbounded (deferred_capacity_max stays -1).
    if (params.kv_cache_mode == COMMON_KV_CACHE_MODE_STREAM) {
        impl->ms->queue_tasks.set_deferred_capacity_max(params.stream_queue_max);
        impl->ms->queue_tasks.set_deferred_capacity_timeout_ms(params.stream_queue_timeout_ms);
        impl->ms->queue_tasks.on_defer_capacity_rejected_cb([this](server_task && task, const std::string & reason) {
            impl->ms->send_error(std::move(task), "stream overload: " + reason, ERROR_TYPE_SERVER_OVERLOADED);
        });
    }
    impl->ms->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->ms->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ms ? impl->ms->ctx_tgt : nullptr;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->ms->vocab);
    auto eos_id = llama_vocab_eos(impl->ms->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ms->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ms->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->ms->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->ms->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->ms->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->ms->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->ms->model_name,
        /* model_aliases           */ impl->ms->model_aliases,
        /* model_tags              */ impl->ms->model_tags,
        /* model_path              */ impl->ms->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->ms->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->ms->mctx != nullptr,
        /* has_inp_image           */ impl->ms->chat_params.allow_image,
        /* has_inp_audio           */ impl->ms->chat_params.allow_audio,
        /* has_inp_video           */ impl->ms->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->ms->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->ms->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ms->ctx_tgt),

        /* chat_params             */ impl->ms->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->ms->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->ms->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->ms->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->ms->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->ms->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->ms->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->ms->vocab),

        /* logit_bias_eog          */ impl->ms->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->ms->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->ms->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->ms->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->ms->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->ms->model_tgt),
        /* model_size              */ llama_model_size(impl->ms->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        // OpenAI-compatible overload pacing hint: header carries it, body stays standard
        if (json_value(error_data, "type", std::string("")) == "overloaded_error") {
            headers["Retry-After"] = std::to_string(json_value(error_data, "retry_after", SERVER_OVERLOAD_RETRY_AFTER_SEC));
            json body = error_data;
            body.erase("retry_after");
            data = safe_json_to_str({{ "error", body }});
            return;
        }
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->ms->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;
    int     status_task_id    = -1;   // set when the request negotiates stream_status
    int     status_interval_s = 5;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (ctx_server.mctx() != nullptr && chat_session.has_template()) {
            // chat path, only the media markers from the chat template are replaced by files
            inputs.push_back(process_mtmd_chat_prompt(ctx_server.mctx(), chat_session, files, ctx_server.init_opt()));
        } else if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx() != nullptr) {
            // OAI compatible path with MTMD and a raw prompt string. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx(), prompt.get<std::string>(), files, ctx_server.init_opt()));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab(), ctx_server.mctx(), prompt, true, true, ctx_server.init_opt());
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            // the cross attention reads the output of one encode, a long audio gives one media chunk per segment
            // TODO: one task per media chunk, then join the transcripts
            if (ctx_server.is_enc_dec() && inputs[i].n_media() > 1) {
                throw std::invalid_argument("this encoder-decoder model takes a single media chunk, the audio may be too long");
            }

            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab(),
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            task.prompt_cache_key = json_value(data, "prompt_cache_key", std::string());

            // observability: task id + client key join this request to every later line for it
            LOG_INF("New completion request (task %d) with %d tokens (prompt_cache_key = %s)\n",
                    task.id,
                    (int) task.tokens.size(),
                    task.prompt_cache_key.empty() ? "(no id)" : task.prompt_cache_key.c_str());
            sse_ping_interval = task.params.sse_ping_interval;

            // stream_status negotiation: the first task carries the event identity
            if (i == 0 && task.params.stream_status) {
                status_task_id    = task.id;
                status_interval_s = task.params.status_interval;
                // progress results are the prefill events' data source; force them
                // on internally so queued->prefill transitions and payloads exist
                // without the client also setting return_progress
                task.params.return_progress = true;
            }

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else if (status_task_id >= 0) {
        // Negotiated lifecycle status (stream_status): commit the HTTP headers NOW so a
        // queued request produces traffic from t=0 — this closes the silent-queue
        // timeout hole. The cost of the early 200 (accepted by negotiation): errors
        // that would have been a non-stream JSON response instead ride INSIDE the
        // stream as a terminal {"state":"error"} event, and a stream close without
        // [DONE] is therefore a terminal error, never a stall.
        auto st = std::make_shared<stream_status_state>();
        st->task_id    = status_task_id;
        st->interval_s = status_interval_s;
        st->start_ms   = ggml_time_ms();

        res->status       = 200;
        res->content_type = "text/event-stream";
        // the queued edge event goes out with the headers (the loop flushes data first)
        res->data = stream_status_event({
            {"state",   "queued"},
            {"task_id", st->task_id},
            {"wait_ms", 0},
        });

        const int32_t ping_interval = sse_ping_interval;   // keep-alive backstop while generating
        res->set_next([res_this = res.get(), st, res_type, ping_interval](std::string & output) -> bool {
            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    return false;
                }

                if (!res_this->data.empty()) {
                    // flush a pending event/chunk (queued edge, prefill event, ...)
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd_local = res_this->rd;

                if (!rd_local.has_next()) {
                    // all results received: the terminal signal follows the response
                    // type exactly like the non-negotiated streaming path
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;
                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    return false;
                }

                // wait for the next result, waking at status_interval to emit a
                // wait-state event (queued / prefill repeats); generating-phase
                // silence falls back to the bare sse ping as keep-alive
                bool timeout = false;
                const int64_t start_time = ggml_time_ms();
                auto result = rd_local.next([&timeout, &start_time, st, ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true;
                    }
                    const int64_t waited_ms = ggml_time_ms() - start_time;
                    if (st->phase < 2 && st->interval_s > 0 &&
                        waited_ms >= (int64_t) st->interval_s * 1000) {
                        timeout = true;
                        return true;
                    }
                    if (st->phase >= 2 && ping_interval > 0 &&
                        waited_ms >= (int64_t) ping_interval * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                });

                if (timeout) {
                    if (st->phase == 0) {
                        output = stream_status_event({
                            {"state",   "queued"},
                            {"task_id", st->task_id},
                            {"wait_ms", ggml_time_ms() - st->start_ms},
                        });
                    } else if (st->phase == 1) {
                        // prefill repeat: the last known payload — still truthful
                        // as of the emit time (the decode loop updates it per pass)
                        json ev = {
                            {"state",   "prefill"},
                            {"task_id", st->task_id},
                        };
                        if (!st->last_progress.is_null()) {
                            for (const auto & [key, value] : st->last_progress.items()) {
                                ev[key] = value;
                            }
                        }
                        output = stream_status_event(ev);
                    } else {
                        SRV_DBG("%s", "sending SSE ping\n");
                        output = ":\n\n";
                    }
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // C1: headers are already committed — an error rides INSIDE the
                // stream as the terminal event, then the stream closes
                if (result->is_error()) {
                    const json err_json = result->to_json();
                    output = stream_status_event({
                        {"state",   "error"},
                        {"task_id", st->task_id},
                        {"type",    json_value(err_json, "type", std::string("server_error"))},
                        {"message", json_value(err_json, "message", std::string(""))},
                    });
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                }

                GGML_ASSERT(
                    dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr ||
                    dynamic_cast<server_task_result_cmpl_final*>  (result.get()) != nullptr
                );
                // the final result is NOT a partial — all partial-specific handling
                // below must be guarded (unguarded access crashed the stream right at
                // the final result, agency smoke 2026-12-22)
                auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get());

                if (partial != nullptr) {
                    if (partial->is_begin) {
                        // header-trigger twin of the slot start; the prefill edge already
                        // went out via the forced progress partial — skip as a data chunk
                        if (st->phase == 0) {
                            st->phase = 1;
                        }
                        output = "";
                        return true;
                    }

                    if (partial->is_progress) {
                        // prefill event: edge on the first one, rate-limited repeats after
                        st->phase         = 1;
                        st->last_progress = partial->progress.to_json();
                        const int64_t now_ms = ggml_time_ms();
                        if (st->last_emit_ms == 0 ||
                            (st->interval_s > 0 &&
                             now_ms - st->last_emit_ms >= (int64_t) st->interval_s * 1000)) {
                            st->last_emit_ms = now_ms;
                            json ev = {
                                {"state",   "prefill"},
                                {"task_id", st->task_id},
                            };
                            for (const auto & [key, value] : st->last_progress.items()) {
                                ev[key] = value;
                            }
                            output = stream_status_event(ev);
                        } else {
                            output = "";   // consumed silently: a fresher one follows at the cadence
                        }
                        return true;
                    }

                    // first real generation chunk: transition marker once, then normal chunks
                    if (st->phase < 2) {
                        st->phase = 2;
                        res_this->data = stream_status_event({
                            {"state",   "generating"},
                            {"task_id", st->task_id},
                        });
                    }
                }

                json res_json = result->to_json();
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    output = format_anthropic_sse(res_json);
                } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    output = format_oai_resp_sse(res_json);
                } else {
                    output = format_oai_sse(res_json);
                }
                return true;

            } catch (const std::exception & e) {
                // C1: the stream is committed — the exception surfaces as the terminal event
                output = stream_status_event({
                    {"state",   "error"},
                    {"task_id", st->task_id},
                    {"message", e.what()},
                });
                return false;
            }
        });
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    auto res = std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);

    // Phase 1: route connection close through the slot table (see impl).
    ctx_server.apply_task_cancel_routing(res->rd);

    return res;
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->ms->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    // GET /status - instantaneous load snapshot for schedulers.
    // Design: concepts/status-endpoint-draft.txt (frozen v2). Always on, sampled in the
    // decode loop (P4); sleep handling follows get_props (bypass_sleep, reachable while
    // sleeping) + get_metrics (a task posted right before sleeping is never processed).
    auto status_sleeping_snapshot = [this]() {
        auto st = std::make_unique<server_task_result_status>();
        st->is_sleeping     = true;
        st->kv_mode         = params.kv_cache_mode == COMMON_KV_CACHE_MODE_STREAM ? "stream"
                            : params.kv_unified                                   ? "unified"
                            :                                                                           "non-unified";
        st->n_slots_total   = params.n_parallel;
        st->kv_chunk_size   = params.kv_chunk_size;
        st->keep_free_ratio = params.keep_free_ratio;

        // device-info query, thread-safe; slot/KV state does not exist while sleeping
        const auto vram = server_vram_available_with_reserve(params.keep_free_ratio);
        st->vram_available_with_reserve = vram.first;

        st->ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        // uptime_s stays 0: the monotonic start stamp lives with the (destroyed) metrics state
        return st;
    };

    this->get_status = [this, status_sleeping_snapshot](const server_http_req & req) {
        auto res = create_response(true); // bypass_sleep: must answer during sleep

        if (queue_tasks.is_sleeping()) {
            res->ok(status_sleeping_snapshot()->to_json());
            return res;
        }

        // request the snapshot via the task queue (sampled in the decode loop, P4)
        {
            server_task task(SERVER_TASK_TYPE_STATUS_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // a task posted right before sleeping is never processed, do not wait for it
        auto result = res->rd.next([&]{
            return req.should_stop() || queue_tasks.is_sleeping();
        });
        if (!result) {
            if (req.should_stop()) {
                // connection was closed
                GGML_ASSERT(req.should_stop());
                return res;
            }
            // fell asleep while waiting - answer with the sleeping snapshot
            res->ok(status_sleeping_snapshot()->to_json());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_status*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        res->ok(res_task->to_json());
        return res;
    };

    // POST /cache/delete?key=<prompt_cache_key> - targeted conversation reclamation
    // (concepts/cache-delete-endpoint.txt), for the Director/scheduler control plane:
    // deletes the buffers, prompt state and key reservation a slot holds for ONE
    // conversation. Row-state semantics (design decision 1): IDLE -> delete; the STOP
    // race (connection closed, server still finishing its cycle) -> the decode loop
    // defers the task until the row releases; a truly active conversation -> error.
    this->post_cache_delete = [this](const server_http_req & req) {
        auto res = create_response(true); // answer during sleep like /status: honest states, no hangs

        const std::string key = req.get_param("key");
        if (key.empty()) {
            res->error(format_error_response("missing 'key' parameter (the prompt_cache_key to delete)", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        if (queue_tasks.is_sleeping()) {
            // the decode loop is not running - a task would never be processed, and the
            // per-stream state was already released by the sleep. Report honestly.
            res->error(format_error_response("server is sleeping; delete not processed", ERROR_TYPE_UNAVAILABLE));
            return res;
        }

        {
            server_task task(SERVER_TASK_TYPE_CACHE_DELETE);
            task.id = res->rd.get_new_id();
            task.prompt_cache_key = key;
            res->rd.post_task(std::move(task), true); // high priority: reclamation must not wait behind the queue
        }

        // a task posted right before sleeping is never processed, do not wait for it
        auto result = res->rd.next([&]{
            return req.should_stop() || queue_tasks.is_sleeping();
        });
        if (!result) {
            if (req.should_stop()) {
                // connection was closed
                GGML_ASSERT(req.should_stop());
                return res;
            }
            res->error(format_error_response("server fell asleep while waiting; delete not processed", ERROR_TYPE_UNAVAILABLE));
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_cache_delete*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab()) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab()) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab()) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab(), ctx_server.mctx(), prompt, false, true, ctx_server.init_opt());
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab(),
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session,
            /* allow_media_marker_parts */ true);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt().empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap().audio_duplex || (ctx_server.mtmd_cap().audio_stream && ctx_server.mtmd_cap().chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx(), ctx_server.mtmd_cap(), ctx_server.vocab()}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx());
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab(), body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab(), token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab(), tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision();
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx(), ctx_server.init_opt(), task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx(), ctx_server.init_opt(), task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx(), ctx_server.init_opt(), task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab(), ctx_server.mctx(), meta->chat_params, p.at("content"), true, true, ctx_server.init_opt());
        }
        return tokenize_input_subprompt(ctx_server.vocab(), ctx_server.mctx(), p, true, true, ctx_server.init_opt());
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt(), ctx_server.vocab(), ctx_server.mctx(), query_str, documents[i], query_files, document_files[i], ctx_server.init_opt());
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx());

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx(), word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx(), voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx())) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx(), speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt());
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx(), 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx(), first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session;
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab(),
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx() != nullptr) {
        n_tokens = process_mtmd_chat_prompt(ctx_server.mctx(), session, files, ctx_server.init_opt(), true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab(), prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
