// Test program for multi-slot VMM mode
// Demonstrates: virtual allocation at startup, independent growth per slot
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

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

int main() {
    const int n_slots = 3;
    const size_t max_size_per_slot = 256 * 1024 * 1024; // 256MB per slot
    
    printf("=== Multi-Slot VMM Test: Virtual Allocation Demo ===\n");
    printf("Configuring %d slots with %.2f GB VA each...\n\n", 
           n_slots, (double)max_size_per_slot / (1024.0*1024.0*1024.0));
    
    std::vector<CUdeviceptr> pool_addrs(n_slots);
    std::vector<size_t> mapped_bytes(n_slots, 0);
    
    // Step 1: Virtual allocate maximum size upfront for all slots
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
    
    // Step 2: Simulate independent growth by mapping different amounts per slot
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
        
        CU_CHECK(cuMemRelease(handle));
        mapped_bytes[s] = map_sizes[s];
        printf("  Slot %d: mapped %.2f MB\n", s, (double)map_sizes[s] / (1024.0*1024.0));
    }
    
    // Query memory again to show physical allocation happened
    cudaMemGetInfo(&free_mem, &total_mem);
    printf("\nGPU memory after physical mapping:\n");
    printf("  Free: %.2f GB, Total: %.2f GB\n", 
           (double)free_mem / (1024.0*1024.0*1024.0),
           (double)total_mem / (1024.0*1024.0*1024.0));
    
    // Cleanup
    printf("\nCleaning up...\n");
    for (int s = 0; s < n_slots; ++s) {
        if (mapped_bytes[s] > 0) {
            CU_CHECK(cuMemUnmap(pool_addrs[s], mapped_bytes[s]));
            CU_CHECK(cuMemAddressFree(pool_addrs[s], max_size_per_slot));
        } else {
            CU_CHECK(cuMemAddressFree(pool_addrs[s], max_size_per_slot));
        }
    }
    
    printf("Done! Multi-slot VMM with virtual allocation demonstrated.\n");
    return 0;
}
