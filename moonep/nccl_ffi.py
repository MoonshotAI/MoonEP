"""NCCL handle adaptation for CuTe's TVM FFI launcher.

nccl4py 0.6's DevComm and Window views implement the native CuTe JIT protocol.
CuTe 4.7.1's TVM FFI accepts a native struct and an address for these two
arguments. Keep the dependency on nccl4py's private struct in this adapter.
"""

from contextlib import contextmanager

from cuda.bindings import driver as cuda
from cutlass import Uint8, extract_mlir_values, new_from_mlir_values
from cutlass._mlir import ir
from cutlass.base_dsl.runtime import cuda as cuda_runtime
import cutlass.cute as cute
from nccl.core.device.cute._structs import DevCommValue
from nccl.core.device.cute.runtime import make_fake_dev_comm, make_fake_window


def fake_comm():
    # A type-only native_struct. At launch TVM FFI copies its value from the
    # host address owned by the live NCCL DevCommResource.
    return object.__new__(DevCommValue)


def as_comm(value):
    return new_from_mlir_values(make_fake_dev_comm(), extract_mlir_values(value))


def as_window(handle):
    # ncclWindow_t is itself a device pointer, unlike the by-value ncclDevComm.
    ptr = cute.make_ptr(Uint8, handle).to_llvm_ptr()
    return new_from_mlir_values(make_fake_window(), [ptr])


@contextmanager
def inspect_kernel(compiled):
    """Inspect a single linked kernel with the same shared memory opt-in as its FFI launcher."""
    # CuTe 4.7's FFI entry owns its CUDA library and exposes no library handle.
    # Load its embedded fatbin for the query, without launching the collective.
    name, = compiled.kernel_info
    image = ir.SymbolTable(compiled.ir_module.operation)["kernels_binary"].value.value_bytes
    library = cuda_runtime.load_library_data(image)
    try:
        kernel = cuda_runtime.get_library_kernel(library, name)
        function = cuda_runtime.get_function_from_kernel(kernel)
        attr = cuda.CUfunction_attribute
        static = cuda_runtime.checkCudaErrors(
            cuda.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
        capacity = cuda_runtime.checkCudaErrors(cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            cuda_runtime.get_current_device()))
        cuda_runtime.set_kernel_attribute(
            function, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, capacity - static)
        yield function
    finally:
        cuda_runtime.unload_library(library)


def check_dynamic_smem(compiled, required, name):
    """Check the linked kernel's limit, including any static allocation."""
    with inspect_kernel(compiled) as function:
        status, limit = cuda.cuFuncGetAttribute(
            cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Cannot query {name} dynamic shared memory: {status}")
        if required > limit:
            raise ValueError(f"Compiled {name} needs {required} bytes of dynamic shared memory, "
                             f"device allows {limit} after static allocation")
