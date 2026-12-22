"""Build the MoonEP host bindings against PyTorch and CUDA."""

from glob import glob
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension


REPO_ROOT = Path(__file__).resolve().parent

# The bindings only call host APIs. CuTe compiles GPU kernels at runtime.
# Keep paths in the extension's diagnostics relative to the source tree.
cxx_flags = [
    "-O3",
    "-std=c++20",
    "-fno-strict-aliasing",
    "-Wno-psabi",
    "-g0",
    f"-ffile-prefix-map={REPO_ROOT}=.",
]


setup(
    name="moonep",
    version="0.1.0",
    packages=find_packages(include=["moonep", "moonep.*"]),
    install_requires=[
        "nvidia-cutlass-dsl[cu13]==4.7.1",
        "apache-tvm-ffi>=0.1.12",
        "nccl4py==0.6.0",
        "nvidia-nccl-cu13==2.32.3",
    ],
    ext_modules=[
        CUDAExtension(
            name="moonep._C",
            sources=["csrc/bindings.cpp"],
            depends=sorted(glob("csrc/*.cuh")),
            # A container may expose the driver only through the runtime loader.
            # Use the toolkit stub at link time, without adding a runtime path.
            library_dirs=[str(Path(CUDA_HOME) / "lib64" / "stubs")] if CUDA_HOME else [],
            libraries=["cuda"],
            extra_compile_args=cxx_flags,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
