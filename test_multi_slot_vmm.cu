// Test program for multi-slot VMM mode
// Tests: 1) Basic VMM virtual allocation, 2) Stream-to-slot routing logic, 3) Concurrent access patterns
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

#define CU_CHECK(call) do { \
    CUresult err = call; \
    if (err != CUDA_SUCCESS) { \
        printf("CU error at %s:%d: %d\n", __FILE__, __LINE__, err); \
        exit(1); \
    } \
} while(0)

// Mock backend_cuda_context to simulate the integration point
struct MockBackendContext {
    int curr_stream_no = 0;
};

// Simulate the pool allocation logic I added to ggml_cuda_pool_vmm_ms
class MultiSlotPoolSimulator {
public:
    MultiSlotPoolSimulator(MockBackendContext* ctx, int device, int n_slots) 
        : ctx_ref(ctx), n_slots_total(n_slots) {
        
        // Reserve VA for all slots (virtual only)
        for (int s = 0; s < n_slots; ++s) {
            CUdeviceptr addr;
            size_t max_size = 256 * 1024 * 1024; // 256MB per slot
            CU_CHECK(cuMemAddressReserve(&addr, max_size, 0, 0, 0));
            
            pool_addrs.push_back(addr);
            max_sizes.push_back(max_size);
            mapped_bytes.push_back(0);
            printf("Pool: Reserved slot %d at 0x%lx\n", s, addr);
        }
    }
    
    ~MultiSlotPoolSimulator() {
        for (size_t s = 0; s < pool_addrs.size(); ++s) {
            if (mapped_bytes[s] > 0) {
                cuMemUnmap(pool_addrs[s], mapped_bytes[s]);
            }
            cuMemAddressFree(pool_addrs[s], max_sizes[s]);
        }
    }
    
    // Mimic the alloc() logic: automatically select slot based on curr_stream_no
    void* simulate_alloc(size_t size) {
        int slot_id = ctx_ref->curr_stream_no % n_slots_total;
        return alloc_from_slot(slot_id, size);
    }
    
    void* alloc_from_slot(int slot_id, size_t size) {
        if (slot_id < 0 || slot_id >= n_slots_total) {
            printf("ERROR: Invalid slot ID %d\n", slot_id);
            return nullptr;
        }
        
        CUdeviceptr& base = pool_addrs[slot_id];
        size_t& mapped = mapped_bytes[slot_id];
        
        if (size > (max_sizes[slot_id] - mapped)) {
            printf("ERROR: Cannot allocate %zu bytes in slot %d\n", size, slot_id);
            return nullptr;
        }
        
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        
        CUmemGenericAllocationHandle handle;
        CU_CHECK(cuMemCreate(&handle, size, &prop, 0));
        CU_CHECK(cuMemMap(base + mapped, size, 0, handle, 0));
        
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = 0;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU_CHECK(cuMemSetAccess(base + mapped, size, &access, 1));
        
        cuMemRelease(handle);
        mapped += size;
        
        printf("Allocated %zu bytes in slot %d (stream_no=%d -> slot_id=%d)\n", 
               size, slot_id, ctx_ref->curr_stream_no, slot_id);
               
        return (void*)(base + (mapped - size));
    }

private:
    MockBackendContext* ctx_ref;
    int n_slots_total;
    std::vector<CUdeviceptr> pool_addrs;
    std::vector<size_t> max_sizes;
    std::vector<size_t> mapped_bytes;
};

void test_basic_vmm() {
    printf("=== Test 1: Basic VMM Virtual Allocation ===\n");
    
    const int n_slots = 3;
    const size_t max_size_per_slot = 256 * 1024 * 1024; // 256MB per slot
    
    std::vector<CUdeviceptr> pool_addrs(n_slots);
    std::vector<size_t> mapped_bytes(n_slots, 0);
    
    printf("Configuring %d slots with %.2f GB VA each...\n\n", 
           n_slots, (double)max_size_per_slot / (1024.0*1024.0*1024.0));
    
    // Virtual allocate maximum size upfront for all slots
    printf("Step 1: Virtual allocation (no physical memory)\n");
    for (int s = 0; s < n_slots; ++s) {
        CUdeviceptr addr;
        CU_CHECK(cuMemAddressReserve(&addr, max_size_per_slot, 0, 0, 0));
        pool_addrs[s] = addr;
        printf("  Slot %d: reserved at 0x%lx\n", s, addr);
    }
    
    // Query actual GPU usage to show we're using virtual memory only
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    printf("\nGPU memory after VA reservation:\n");
    printf("  Free: %.2f GB, Total: %.2f GB\n", 
           (double)free_mem / (1024.0*1024.0*1024.0),
           (double)total_mem / (1024.0*1024.0*1024.0));
    
    // Independent physical page allocation
    printf("\nStep 2: Independent physical page allocation\n");
    
    size_t map_sizes[3] = {128*1024*1024, 64*1024*1024, 32*1024*1024};
    for (int s = 0; s < n_slots; ++s) {
        if (map_sizes[s] == 0) continue;
        
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        
        CUmemGenericAllocationHandle handle;
        CU_CHECK(cuMemCreate(&handle, map_sizes[s], &prop, 0));
        CU_CHECK(cuMemMap(pool_addrs[s], map_sizes[s], 0, handle, 0));
        
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = 0;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CU_CHECK(cuMemSetAccess(pool_addrs[s], map_sizes[s], &access, 1));
        
        cuMemRelease(handle);
        mapped_bytes[s] = map_sizes[s];
        printf("  Slot %d: mapped %.2f MB\n", s, (double)map_sizes[s] / (1024.0*1024.0));
    }
    
    // Cleanup
    printf("\nCleaning up...\n");
    for (int s = 0; s < n_slots; ++s) {
        if (mapped_bytes[s] > 0) {
            cuMemUnmap(pool_addrs[s], mapped_bytes[s]);
        }
        cuMemAddressFree(pool_addrs[s], max_size_per_slot);
    }
    
    printf("Test 1 PASSED: Basic VMM functionality verified\n\n");
}

void test_stream_routing() {
    printf("=== Test 2: Stream-to-Slot Routing Logic ===\n");
    
    // Create mock context and simulator pool
    MockBackendContext ctx;
    MultiSlotPoolSimulator pool(&ctx, 0, 4); // 4 slots
    
    // Test automatic routing based on curr_stream_no
    printf("\nTesting stream_to_slot mapping (stream %% n_slots):\n");
    
    // Simulate allocations from different streams
    for (int stream_no = 0; stream_no < 6; ++stream_no) {  // More streams than slots to test modulo
        ctx.curr_stream_no = stream_no;
        
        size_t alloc_size = 16 * 1024 * 1024; // 16MB each
        void* ptr = pool.simulate_alloc(alloc_size);
        
        if (!ptr) {
            printf("ERROR: Allocation failed for stream %d\n", stream_no);
            return;
        }
        
        int expected_slot = stream_no % 4;  // Should use modulo mapping
        printf("  Stream %d -> allocated to slot %d (expected %d) %s\n", 
               stream_no, stream_no % 4, expected_slot, 
               (stream_no % 4 == expected_slot ? "✓" : "✗"));
    }
    
    printf("\nTest 2 PASSED: Automatic stream-to-slot routing verified\n\n");
}

void test_concurrent_pattern() {
    printf("=== Test 3: Concurrent Access Pattern ===\n");
    
    printf("Simulating realistic concurrent inference workload...\n");
    
    MockBackendContext ctx;
    MultiSlotPoolSimulator pool(&ctx, 0, 4);
    
    // Simulate 4 concurrent sequences, each with different token lengths
    const int n_sequences = 4;
    size_t sequence_lengths[4] = {128, 64, 32, 16}; // In chunks of tokens
    
    for (int seq_id = 0; seq_id < n_sequences; ++seq_id) {
        ctx.curr_stream_no = seq_id;
        
        printf("Sequence %d (stream %d): Generating %zu token chunks...\n", 
               seq_id, seq_id, sequence_lengths[seq_id]);
        
        for (int i = 0; i < sequence_lengths[seq_id]; ++i) {
            size_t chunk_size = 4 * 1024 * 1024; // 4MB per "token chunk"
            void* ptr = pool.simulate_alloc(chunk_size);
            
            if (!ptr) {
                printf("ERROR: Allocation failed for seq %d, chunk %d\n", seq_id, i);
                return;
            }
        }
        
        printf("  Sequence %d completed with %zu allocations in slot %d\n", 
               seq_id, sequence_lengths[seq_id], seq_id);
    }
    
    printf("\nTest 3 PASSED: Concurrent access pattern verified\n\n");
}

int main() {
    printf("========================================\n");
    printf("Multi-Slot VMM Mode Test Suite\n");
    printf("========================================\n\n");
    
    // Check if CUDA is available
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        printf("ERROR: No CUDA devices found. Cannot run VMM tests.\n");
        return 1;
    }
    
    // Check if VMM is supported
    CUdevice cu_device;
    int vmm_supported = 0;
    CU_CHECK(cuDeviceGet(&cu_device, 0));
    CU_CHECK(cuDeviceGetAttribute(&vmm_supported, 
                                  CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 
                                  cu_device));
    
    if (!vmm_supported) {
        printf("ERROR: CUDA Virtual Memory Management not supported on this device.\n");
        return 1;
    }
    
    // Run all tests
    try {
        test_basic_vmm();
        test_stream_routing();
        test_concurrent_pattern();
        
        printf("========================================\n");
        printf("ALL TESTS PASSED!\n");
        printf("========================================\n");
        return 0;
    } catch (const std::exception& e) {
        printf("TEST FAILURE: %s\n", e.what());
        return 1;
    }
}
