"""Compile Tensor-based CuTe entry points with TVM FFI."""
import cutlass.cute as cute
import torch


def supports_wide_ops() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def is_pdl_supported(device_index: int | torch.device | None = None) -> bool:
    """Return whether the CUDA device supports programmatic dependent launch."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device_index, torch.device) and device_index.type != "cuda":
        return False
    try:
        major = torch.cuda.get_device_capability(device_index)[0]
    except AttributeError:
        return False
    return isinstance(major, int) and major >= 9


def small_grid_cluster(blocks: int, max_blocks: int = 32, size: int = 4):
    """Use symmetric clusters for small cooperative grids on supported devices."""
    if blocks <= max_blocks and blocks % size == 0 and supports_wide_ops():
        return (size, 1, 1)
    return None


def fake_tensor(dtype, shape, *, stride=None, assumed_align=16):
    """Describe a row-major tensor, or a buffer with explicit rank padding."""
    if stride is not None:
        return cute.runtime.make_fake_tensor(
            dtype, shape, stride=stride, assumed_align=assumed_align,
        )
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape)))),
        assumed_align=assumed_align,
    )


def compile_kernel(kernel, *signature):
    """Bind the current framework stream using the entry point's GPU tensors.

    The entry point ends in a CUstream parameter; callers pass only its actual
    tensor and scalar arguments. Buffer orders async launches on its comm
    stream. Each returned MoonEPHandle retains the arguments of one launch.

    FFI validates tensor shapes, strides, alignment and devices before launch.
    Launchers retain checks needed before compilation and algorithm constraints.
    Exact integer dtype checks stay in Python: CuTe accepts either signedness
    for integers of the same width at the FFI boundary.
    """
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(kernel, *signature, stream, options='--enable-tvm-ffi')
