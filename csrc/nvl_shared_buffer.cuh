#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

static inline const char *nvl_cu_error_string(CUresult err) {
    const char *err_str = nullptr;
    if (cuGetErrorString(err, &err_str) != CUDA_SUCCESS || err_str == nullptr) {
        return "unknown CUDA driver error";
    }
    return err_str;
}

static inline void nvl_throw_cu_error(
    CUresult err, const char *op, size_t nbytes, int device_id
) {
    if (err == CUDA_ERROR_OUT_OF_MEMORY) {
        TORCH_CHECK_WITH(
            OutOfMemoryError, false,
            op, " failed to allocate ", nbytes, " bytes on device ", device_id,
            ": ", nvl_cu_error_string(err), " (CUresult=", static_cast<int>(err), ")");
    }
    TORCH_CHECK(
        false,
        op, " failed for ", nbytes, " bytes on device ", device_id,
        ": ", nvl_cu_error_string(err), " (CUresult=", static_cast<int>(err), ")");
}

#ifndef CUCHECK
#define CUCHECK(cmd) do {                                      \
    CUresult err = cmd;                                            \
    if (err != CUDA_SUCCESS) {                                     \
        const char *errStr;                                        \
        cuGetErrorString(err, &errStr);                            \
        fprintf(stderr, "Failed: CUDA error %s:%d '%s'\n",        \
            __FILE__, __LINE__, errStr);                           \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while(0)
#endif

#ifndef CUDACHECK
#define CUDACHECK(cmd) do {                                    \
    cudaError_t err = cmd;                                         \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "Failed: CUDA error %s:%d '%s'\n",        \
            __FILE__, __LINE__, cudaGetErrorString(err));          \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while(0)
#endif

static inline bool nvl_fabric_supported() {
    int device_id;
    CUDACHECK(cudaGetDevice(&device_id));
    CUdevice cu_device;
    CUCHECK(cuDeviceGet(&cu_device, device_id));
    int supported = 0;
    CUresult err = cuDeviceGetAttribute(&supported,
        CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, cu_device);
    // Older drivers do not know the attribute at all.
    if (err != CUDA_SUCCESS || !supported) return false;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    size_t size;
    if (cuMemGetAllocationGranularity(
            &size, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS)
        return false;

    CUmemGenericAllocationHandle handle;
    if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) return false;
    CUCHECK(cuMemRelease(handle));
    return true;
}

static inline size_t nvl_granularity_for(int device_id,
                                         CUmemAllocationHandleType ht) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = ht;

    size_t granularity;
    CUCHECK(cuMemGetAllocationGranularity(
        &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    return granularity;
}

static inline size_t nvl_granularity_max(int device_id) {
    size_t gran = nvl_granularity_for(
        device_id, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    if (nvl_fabric_supported()) {
        gran = std::max(
            gran, nvl_granularity_for(device_id, CU_MEM_HANDLE_TYPE_FABRIC));
    }
    return gran;
}

static inline CUmemAllocationHandleType nvl_handle_type(bool use_fabric) {
    return use_fabric ? CU_MEM_HANDLE_TYPE_FABRIC
                      : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
}

static inline std::tuple<size_t, size_t, int> nvl_prepare(
    const std::vector<int64_t> &shape,
    at::ScalarType dtype,
    bool use_fabric
) {
    TORCH_CHECK(!shape.empty(), "Shape must be non-empty");

    int device_id;
    CUDACHECK(cudaGetDevice(&device_id));

    size_t size = c10::elementSize(dtype);
    for (auto dim : shape) {
        TORCH_CHECK(dim > 0, "Size dimensions must be positive");
        size *= static_cast<size_t>(dim);
    }

    size_t granularity = nvl_granularity_for(
        device_id, nvl_handle_type(use_fabric));
    size_t allocated_size = (size + granularity - 1) / granularity * granularity;

    return {size, allocated_size, device_id};
}

static inline at::Tensor make_vmm_tensor(
    void *ptr,
    size_t nbytes,
    size_t allocated_size,
    int device_id,
    const std::vector<int64_t> &shape,
    at::ScalarType dtype,
    bool sync_device_on_release
) {
    auto deleter = [device_id, ptr, allocated_size, sync_device_on_release](void *p) {
        if (!p) return;
        c10::cuda::CUDAGuard guard(device_id);
        if (sync_device_on_release) {
            // ExpertPool.local views can outlive the pool and run on any stream.
            // PyTorch's caching allocator does not track this custom DataPtr.
            cudaError_t status = cudaDeviceSynchronize();
            if (status != cudaSuccess) {
                fprintf(stderr, "MoonEP: keeping expert pool mapped on device %d: %s\n",
                        device_id, cudaGetErrorString(status));
                return;
            }
        } else {
            cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream().stream());
        }
        cuMemUnmap(reinterpret_cast<CUdeviceptr>(ptr), allocated_size);
        cuMemAddressFree(reinterpret_cast<CUdeviceptr>(ptr), allocated_size);
    };

    struct VmmMappingGuard {
        CUdeviceptr dptr;
        size_t size;
        ~VmmMappingGuard() {
            if (dptr) {
                cuMemUnmap(dptr, size);
                cuMemAddressFree(dptr, size);
            }
        }
        void release() { dptr = 0; }
    };

    VmmMappingGuard mapping_guard{reinterpret_cast<CUdeviceptr>(ptr), allocated_size};
    auto data_ptr = at::InefficientStdFunctionContext::makeDataPtr(
        ptr, std::move(deleter), c10::Device(c10::kCUDA, device_id));
    mapping_guard.release();

    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        static_cast<int64_t>(nbytes),
        std::move(data_ptr),
        /*allocator=*/nullptr,
        /*resizable=*/false);

    auto impl = c10::make_intrusive<at::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(shape);
    return at::Tensor(std::move(impl));
}

static constexpr int64_t kFabricHandleBytes =
    static_cast<int64_t>(sizeof(CUmemFabricHandle::data));

// Export an allocation (or multicast object) as a CPU tensor matching
// `use_fabric`: uint8[64] holding a CUmemFabricHandle, or int64[] (a scalar
// tensor) holding a POSIX fd.
static inline at::Tensor nvl_export_shareable(
    CUmemGenericAllocationHandle handle, bool use_fabric
) {
    if (use_fabric) {
        CUmemFabricHandle fabric = {};
        CUresult err = cuMemExportToShareableHandle(
            &fabric, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0);
        TORCH_CHECK(
            err == CUDA_SUCCESS,
            "cuMemExportToShareableHandle(FABRIC) failed: ",
            nvl_cu_error_string(err), " (CUresult=", static_cast<int>(err), ")");
        auto out = at::empty({kFabricHandleBytes},
                             at::TensorOptions().dtype(at::kByte));
        std::memcpy(out.data_ptr(), fabric.data, sizeof(fabric.data));
        return out;
    }
    int fd = -1;
    CUresult err = cuMemExportToShareableHandle(
        &fd, handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    TORCH_CHECK(
        err == CUDA_SUCCESS,
        "cuMemExportToShareableHandle(POSIX_FD) failed: ",
        nvl_cu_error_string(err), " (CUresult=", static_cast<int>(err), ")");
    TORCH_CHECK(fd >= 0, "cuMemExportToShareableHandle returned invalid fd");
    return at::scalar_tensor(fd, at::TensorOptions().dtype(at::kLong));
}

static inline void nvl_check_handles(
    const at::Tensor &handles, int64_t world_size, bool use_fabric
) {
    TORCH_CHECK(handles.device().is_cpu() && handles.is_contiguous(),
        "shareable handles must be a contiguous CPU tensor, got device=",
        handles.device(), " contiguous=", handles.is_contiguous());
    if (use_fabric) {
        TORCH_CHECK(handles.scalar_type() == at::kByte && handles.dim() == 2
                    && handles.size(0) == world_size
                    && handles.size(1) == kFabricHandleBytes,
            "fabric handles must be uint8[", world_size, ", ",
            kFabricHandleBytes, "], got ", handles.scalar_type(), handles.sizes());
    } else {
        TORCH_CHECK(handles.scalar_type() == at::kLong
                    && handles.numel() == world_size,
            "fd handles must be int64 with ", world_size, " elements, got ",
            handles.scalar_type(), handles.sizes());
    }
}

// Import row `index` of a handle tensor already validated by nvl_check_handles.
static inline CUmemGenericAllocationHandle nvl_import_shareable(
    const at::Tensor &handles, int64_t index, bool use_fabric
) {
    CUmemGenericAllocationHandle handle;
    if (use_fabric) {
        CUmemFabricHandle fabric = {};
        std::memcpy(fabric.data,
                    handles.const_data_ptr<uint8_t>() + index * kFabricHandleBytes,
                    sizeof(fabric.data));
        CUCHECK(cuMemImportFromShareableHandle(
            &handle, &fabric, CU_MEM_HANDLE_TYPE_FABRIC));
    } else {
        int64_t fd = handles.const_data_ptr<int64_t>()[index];
        TORCH_CHECK(fd >= 0, "invalid fd ", fd, " at index ", index);
        CUCHECK(cuMemImportFromShareableHandle(
            &handle, reinterpret_cast<void *>(static_cast<intptr_t>(fd)),
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    }
    return handle;
}

// Returns (keepalive VA tensor, shareable handle, owned mem handle as int64).
// The caller must call nvl_release_mem_handle when done. The physical memory
// stays alive via the keepalive mapping and any imported compute aliases.
// The shareable handle is what peers or local aliases import: an int64 scalar
// tensor holding a POSIX fd the caller must close when done, or a uint8[64]
// fabric handle that needs no cleanup.
inline std::tuple<at::Tensor, at::Tensor, int64_t> nvl_dist_alloc(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    bool use_fabric,
    bool rdma_capable
) {
    auto [nbytes, allocated_size, device_id] =
        nvl_prepare(chunk_shape, dtype, use_fabric);

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = nvl_handle_type(use_fabric);

    size_t alignment = 0;
    // NCCL window registration can export POSIX fd or fabric handles regardless
    // of which shareable type the caller exports for its local compute alias.
    if (rdma_capable) {
        prop.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(
            prop.requestedHandleTypes | CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        if (!use_fabric && nvl_fabric_supported()) {
            prop.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(
                prop.requestedHandleTypes | CU_MEM_HANDLE_TYPE_FABRIC);
        }
        int supported = 0;
        CUresult attr_err = cuDeviceGetAttribute(&supported,
            CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device_id);
        if (attr_err != CUDA_SUCCESS) {
            nvl_throw_cu_error(attr_err, "cuDeviceGetAttribute", nbytes, device_id);
        }
        prop.allocFlags.gpuDirectRDMACapable = supported != 0;
        CUresult gran_err = cuMemGetAllocationGranularity(
            &alignment, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        if (gran_err != CUDA_SUCCESS) {
            nvl_throw_cu_error(gran_err, "cuMemGetAllocationGranularity", nbytes, device_id);
        }
        alignment = std::max(alignment, nvl_granularity_max(device_id));
        allocated_size = (nbytes + alignment - 1) / alignment * alignment;
    }

    CUmemGenericAllocationHandle mem_handle;
    CUresult err = cuMemCreate(&mem_handle, allocated_size, &prop, 0);
    if (err != CUDA_SUCCESS) {
        nvl_throw_cu_error(err, "cuMemCreate", allocated_size, device_id);
    }

    CUdeviceptr dptr = 0;
    err = cuMemAddressReserve(&dptr, allocated_size, alignment, 0, 0);
    if (err != CUDA_SUCCESS) {
        cuMemRelease(mem_handle);
        nvl_throw_cu_error(err, "cuMemAddressReserve", allocated_size, device_id);
    }
    err = cuMemMap(dptr, allocated_size, 0, mem_handle, 0);
    if (err != CUDA_SUCCESS) {
        cuMemAddressFree(dptr, allocated_size);
        cuMemRelease(mem_handle);
        nvl_throw_cu_error(err, "cuMemMap", allocated_size, device_id);
    }

    CUmemAccessDesc access_desc = {};
    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = device_id;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    err = cuMemSetAccess(dptr, allocated_size, &access_desc, 1);
    if (err != CUDA_SUCCESS) {
        cuMemUnmap(dptr, allocated_size);
        cuMemAddressFree(dptr, allocated_size);
        cuMemRelease(mem_handle);
        nvl_throw_cu_error(err, "cuMemSetAccess", allocated_size, device_id);
    }

    at::Tensor shareable;
    try {
        // Export for other processes to import. Do not release mem_handle: keep the
        // owned generic handle for multicast BindMem. The caller is responsible for
        // nvl_release_mem_handle. The physical memory is referenced by the unicast
        // map (keepalive) and (optionally) multicast; it is only truly freed after
        // all unmaps once the handle is released.
        shareable = nvl_export_shareable(mem_handle, use_fabric);
    } catch (...) {
        cuMemUnmap(dptr, allocated_size);
        cuMemAddressFree(dptr, allocated_size);
        cuMemRelease(mem_handle);
        throw;
    }

    // make_vmm_tensor takes sole ownership of (dptr, allocated_size) on entry.
    at::Tensor keepalive;
    try {
        keepalive = make_vmm_tensor(
            reinterpret_cast<void *>(dptr), rdma_capable ? allocated_size : nbytes,
            allocated_size, device_id, chunk_shape, dtype, /*sync_device_on_release=*/rdma_capable);
    } catch (...) {
        if (!use_fabric && shareable.defined()) {
            int fd = static_cast<int>(shareable.item<int64_t>());
            if (fd >= 0) {
                close(fd);
            }
        }
        cuMemRelease(mem_handle);
        throw;
    }

    return {std::move(keepalive), std::move(shareable),
            static_cast<int64_t>(mem_handle)};
}

// Release the owned mem handle returned by nvl_dist_alloc (the physical memory
// stays alive via the existing maps).
static inline void nvl_release_mem_handle(int64_t mem_handle_u64) {
    CUCHECK(cuMemRelease(static_cast<CUmemGenericAllocationHandle>(mem_handle_u64)));
}

/**
 * Map all chunk handles into a contiguous VA region.
 * Key difference from reference: ALL chunks get RW access (not just local_rank),
 * because dispatch needs to write to remote ranks' regions.
 *
 * `shareables` are the handles exported by each rank via nvl_dist_alloc and
 * routed to this process by the caller: POSIX fds (already valid here, the
 * caller may close them once imported) or 64-byte fabric blobs.
 */
inline at::Tensor nvl_dist_map(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    const at::Tensor &shareables,
    int64_t local_rank,
    int64_t world_size,
    bool use_fabric
) {
    nvl_check_handles(shareables, world_size, use_fabric);

    auto [chunk_nbytes, chunk_allocated_size, device_id] =
        nvl_prepare(chunk_shape, dtype, use_fabric);

    TORCH_CHECK(chunk_allocated_size == chunk_nbytes,
        "Chunk byte size (", chunk_nbytes, ") must be aligned to VMM granularity (",
        chunk_allocated_size, "). Adjust chunk dimensions so that the total bytes "
        "are a multiple of the allocation granularity.");

    size_t total_allocated_size = chunk_allocated_size * world_size;
    size_t total_nbytes = chunk_nbytes * world_size;

    CUdeviceptr dptr;
    CUCHECK(cuMemAddressReserve(&dptr, total_allocated_size, 0, 0, 0));

    for (int64_t i = 0; i < world_size; i++) {
        CUmemGenericAllocationHandle mem_handle =
            nvl_import_shareable(shareables, i, use_fabric);

        CUdeviceptr chunk_va = dptr + i * chunk_allocated_size;
        CUCHECK(cuMemMap(chunk_va, chunk_allocated_size, 0, mem_handle, 0));

        // All chunks get RW access for dispatch writes
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUCHECK(cuMemSetAccess(chunk_va, chunk_allocated_size, &access, 1));

        CUCHECK(cuMemRelease(mem_handle));
    }

    std::vector<int64_t> full_shape = chunk_shape;
    full_shape[0] *= world_size;

    int ws = world_size;
    size_t cas = chunk_allocated_size;
    size_t tas = total_allocated_size;
    auto deleter = [device_id, dptr, cas, ws, tas](void *p) {
        if (!p) return;
        c10::cuda::CUDAGuard guard(device_id);
        cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream().stream());
        for (int i = 0; i < ws; i++) {
            cuMemUnmap(dptr + i * cas, cas);
        }
        cuMemAddressFree(dptr, tas);
    };

    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        static_cast<int64_t>(total_nbytes),
        at::InefficientStdFunctionContext::makeDataPtr(
            reinterpret_cast<void *>(dptr), std::move(deleter),
            c10::Device(c10::kCUDA, device_id)),
        /*allocator=*/nullptr,
        /*resizable=*/false);

    auto impl = c10::make_intrusive<at::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(full_shape);
    return at::Tensor(std::move(impl));
}
