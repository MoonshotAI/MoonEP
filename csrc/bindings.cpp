#include <torch/extension.h>
#include "nvl_shared_buffer.cuh"

/**
 * Return the VMM allocation granularity in bytes for the current device.
 */
int64_t get_vmm_granularity() {
    int device_id;
    CUDACHECK(cudaGetDevice(&device_id));
    return static_cast<int64_t>(nvl_granularity_max(device_id));
}

PYBIND11_MODULE(_C, m) {
    m.attr("FABRIC_HANDLE_BYTES") = kFabricHandleBytes;
    m.def("nvl_dist_alloc", &nvl_dist_alloc,
          pybind11::arg("shape"), pybind11::arg("dtype"),
          pybind11::arg("use_fabric") = false, pybind11::arg("rdma_capable") = false,
          "Allocate a local chunk and export it for sharing, as a POSIX fd "
          "(same node) or a 64-byte fabric handle (same NVLink domain).");
    m.def("nvl_dist_map", &nvl_dist_map,
          pybind11::arg("chunk_shape"), pybind11::arg("dtype"),
          pybind11::arg("shareables"), pybind11::arg("local_rank"),
          pybind11::arg("world_size"), pybind11::arg("use_fabric") = false,
          "Map all ranks' chunks into a contiguous VA region (all RW).");
    m.def("nvl_fabric_supported", &nvl_fabric_supported,
          "Whether the current device can export/import fabric handles.");
    m.def("get_vmm_granularity", &get_vmm_granularity,
          "Return VMM allocation granularity in bytes.");
    m.def("nvl_release_mem_handle", &nvl_release_mem_handle,
          pybind11::arg("mem_handle"),
          "Release an owned mem handle returned by nvl_dist_alloc.");
}
