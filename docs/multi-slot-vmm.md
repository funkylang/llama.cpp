# Multi-Slot VMM Mode (Virtual Memory Management)

Multi-Slot VMM Mode provides efficient concurrent sequence memory isolation on NVIDIA GPUs using CUDA Virtual Memory Management. This feature enables multiple independent inference streams to share a single GPU while maintaining isolated, dynamically-allocated memory regions.

## Overview

In standard llama.cpp operation, all concurrent sequences share the same GPU memory pool with no isolation between them. Multi-Slot VMM Mode changes this by:

1. **Reserving large virtual address ranges** upfront for each potential "slot" (no physical memory allocated yet)
2. **Allocating physical memory on demand** as each slot's sequence grows
3. **Mapping physical pages into stable virtual addresses**, so CUDA graphs and pointer caches work normally
4. **Freeing physical memory immediately** when a sequence completes, making it available to other slots

This design is particularly useful for:
- Serving multiple independent conversations/requests on a single GPU
- Reducing memory fragmentation in long-running inference servers
- Allowing dynamic memory allocation patterns without pre-sizing everything upfront

## Prerequisites

- NVIDIA GPU with CUDA Virtual Memory Management support (Compute Capability 7.0+)
- llama.cpp compiled with CUDA backend (`GGML_CUDA` enabled)
- VMM is automatically detected and enabled if your GPU supports it

## Enabling Multi-Slot Mode

Enable multi-slot mode by setting the environment variable `GGML_CUDA_MULTI_SLOT_MODE` to any non-zero value:

```bash
GGML_CUDA_MULTI_SLOT_MODE=1 llama-server -m model.gguf --parallel 4
```

By default, this creates 4 slots (configurable via `GGML_CUDA_MS_NUM_SLOTS`).

## Configuration Options

All settings are controlled via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_CUDA_MULTI_SLOT_MODE` | `0` | Enable multi-slot VMM mode (set to 1 or any non-zero value) |
| `GGML_CUDA_MS_NUM_SLOTS` | `4` | Number of independent slots to create (each can handle one concurrent sequence) |
| `GGML_CUDA_MS_MAX_SIZE_GB` | `8` | Maximum VRAM reservation per slot in GB (reduces on memory pressure) |

### Example Configurations

**Basic setup with 4 concurrent sequences:**
```bash
export GGML_CUDA_MULTI_SLOT_MODE=1
llama-server -m model.gguf --parallel 4
```

**Custom configuration for 8 slots with larger per-slot budget:**
```bash
export GGML_CUDA_MULTI_SLOT_MODE=1
export GGML_CUDA_MS_NUM_SLOTS=8
export GGML_CUDA_MS_MAX_SIZE_GB=16
llama-server -m model.gguf --parallel 8
```

**High-density deployment (more slots, smaller per-slot allocation):**
```bash
export GGML_CUDA_MULTI_SLOT_MODE=1
export GGML_CUDA_MS_NUM_SLOTS=16
export GGML_CUDA_MS_MAX_SIZE_GB=4
llama-server -m model.gguf --parallel 16
```

## How It Works

### Virtual Memory Reservation

At startup, llama.cpp reserves large virtual address ranges for each slot:

- **Virtual-only**: No physical GPU memory is allocated yet (zero cost)
- **Stable addresses**: Virtual addresses remain constant, so captured CUDA graphs work correctly
- **Dynamic sizing**: Each slot can grow up to its maximum reservation as needed

### On-Demand Physical Memory Allocation

When a sequence begins or grows:

1. The allocation system checks which stream is currently active
2. Maps physical pages from GPU memory into the appropriate slot's virtual range
3. Returns pointers that appear normal to CUDA code (no changes needed at call sites)
4. Physical memory is only consumed when tokens are actually generated

### Automatic Stream-to-Slot Mapping

The system automatically routes different concurrent streams to different slots:

- **Stream 0** → Slot 0
- **Stream 1** → Slot 1  
- **Stream 2** → Slot 2
- ...and so on (modulo `GGML_CUDA_MS_NUM_SLOTS`)

This means you don't need to manually assign sequences to specific slots - it happens automatically based on the concurrent stream ID.

## Advantages Over Traditional Approaches

### 1. Simpler Than Paged KV Caches
No block tables, no complex allocation tracking, no global memory manager needed. The operating system's virtual memory system does the heavy lifting.

### 2. Works With Existing CUDA Graphs
Since virtual addresses are stable, captured graphs don't need to be invalidated when physical memory is added/removed underneath them.

### 3. Cleaner Memory Reclamation
When a sequence finishes and its data is freed:
- Physical memory is immediately returned to the GPU's memory pool
- The virtual reservation can be kept for future use (or freed entirely)
- No lingering fragmentation issues

## Use Cases

### High-Concurrency API Servers
Run many independent conversations with varying context lengths on a single GPU, maximizing resource utilization.

### Memory-Efficient Batch Processing
Process multiple inference requests in parallel without pre-allocating massive memory blocks for peak usage scenarios.

### Dynamic Workloads
Handle workloads where sequence lengths vary significantly - only pay for the memory actually used at any point in time.

## Monitoring and Debugging

Check logs for multi-slot initialization messages:

```bash
# Look for lines like:
# ggml_cuda_pool_ms[0]: Multi-slot VMM pool created with 4 slots, max 8.00 GiB per slot
# ggml_cuda_pool_ms[0]: Slot 0 allocated physical memory (stream->slot mapping enabled)
```

### Environment Variable Debugging

Set `GGML_CUDA_MS_DEBUG=1` to enable verbose logging of VMM operations:

```bash
export GGML_CUDA_MULTI_SLOT_MODE=1
export GGML_CUDA_MS_DEBUG=1
llama-server -m model.gguf --parallel 4 2>&1 | tee vmm_debug.log
```

## Limitations and Caveats

- **Not all GPUs support VMM**: The feature requires Compute Capability 7.0+ (Volta or newer). On unsupported hardware, llama.cpp automatically falls back to standard memory allocation.
- **Increased VRAM reservations**: Virtual address space is reserved upfront, so ensure your system can handle the total virtual memory footprint even though physical memory usage remains on-demand.
- **CUDA Graph capture timing**: Ensure graph capture happens after initial slot allocation (usually automatic in llama.cpp).

## Troubleshooting

### Common Issues

| Symptom | Solution |
|---------|----------|
| `CUDA_ERROR_NOT_SUPPORTED` at startup | Your GPU doesn't support VMM. Upgrade hardware or disable multi-slot mode. |
| Out of memory errors despite plenty of free VRAM | Reduce `GGML_CUDA_MS_MAX_SIZE_GB` to match your actual working set size. |
| CUDA graph errors or incorrect outputs | Make sure you're using a recent version of llama.cpp with proper graph capture timing. |
| Performance worse than expected | Try reducing the number of slots if you don't need that many concurrent sequences, or increase per-slot maximum size for better locality. |

### Fallback Behavior

If VMM initialization fails for any reason:
1. llama.cpp logs a warning
2. Falls back to standard memory allocation (single shared pool)
3. Continues normal operation (just without multi-slot isolation benefits)

This means enabling multi-slot mode is always safe - worst case, it just doesn't help!

## Compatibility Notes

- **Works with all CUDA backends**: NVIDIA datacenter GPUs, RTX cards, etc.
- **Independent of other optimizations**: Can be combined with Flash Attention, NCCL (for multi-GPU), etc.
- **No code changes required**: Existing llama.cpp applications work as-is, just benefit from better memory management

## See Also

- [CUDA Virtual Memory Management Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)
- [Using multiple GPUs with llama.cpp](./multi-gpu.md) - For multi-GPU configurations (orthogonal to this feature)
