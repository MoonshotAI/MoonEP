"""Construction-time layout of the expert tensors transferred by a Buffer."""

from dataclasses import dataclass
from math import prod

import torch


FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)
MXFP4_DTYPES = (torch.uint8,) + ((torch.float4_e2m1fn_x2,) if hasattr(torch, "float4_e2m1fn_x2") else ())


def _expert_range(experts, ranks, rank):
    """Contiguous home IDs; equal-width intervals of ranks differ by at most one expert."""
    return range(rank * experts // ranks, (rank + 1) * experts // ranks)


@dataclass(frozen=True)
class ExpertSpec:
    """Dtype and optional physical per-expert gate, up and down shapes.

    Supply weight shapes directly or infer them from existing tensors. An FP32
    gradient spec with dtype alone uses the unpacked weights' matrix shapes.
    MXFP4 packs two values along the last dimension. Scales declare all three shapes,
    including any padding or retiling. The leading expert axis is implicit.
    """

    dtype: torch.dtype | str
    gate: tuple[int, ...] | None = None
    up: tuple[int, ...] | None = None
    down: tuple[int, ...] | None = None

    def __post_init__(self):
        dtype = self.dtype
        if isinstance(dtype, str):
            dtype = {
                "bf16": torch.bfloat16,
                "fp8": torch.float8_e4m3fn,
                "mxfp4": torch.uint8,
                "fp32": torch.float32,
            }.get(dtype.lower())
        if not isinstance(dtype, torch.dtype):
            raise ValueError("spec dtype must be a torch dtype or a supported expert format")
        object.__setattr__(self, "dtype", dtype)
        if all(shape is None for shape in self.shapes):
            return
        for name in ("gate", "up", "down"):
            shape = getattr(self, name)
            if shape is None:
                raise ValueError("provide gate, up and down shapes together")
            shape = tuple(shape)
            if not shape or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError(f"{name} shape must have positive integer dimensions")
            object.__setattr__(self, name, shape)

    @property
    def shapes(self):
        return self.gate, self.up, self.down

    @classmethod
    def from_tensors(cls, gate, up, down):
        """Read dtype and shapes from three local [experts, ...] tensors."""
        tensors = (gate, up, down)
        if not all(isinstance(t, torch.Tensor) and t.ndim >= 2 for t in tensors):
            raise TypeError("provide three local expert tensors with an expert axis")
        if any(t.dtype != tensors[0].dtype or t.shape[0] != tensors[0].shape[0] for t in tensors):
            raise ValueError("gate, up and down must have the same dtype and expert count")
        return cls(tensors[0].dtype, *(tuple(t.shape[1:]) for t in tensors))

    @classmethod
    def from_gate_shape(cls, dtype, gate):
        """Standard MLP layout from the physical [out, packed_in] gate shape."""
        gate = tuple(gate)
        if len(gate) != 2 or any(type(n) is not int or n <= 0 for n in gate):
            raise ValueError("gate must be a positive two-dimensional shape")
        dt = cls(dtype).dtype
        pack = 2 if dt in MXFP4_DTYPES else 1
        rows, cols = gate
        if rows % pack:
            raise ValueError("packed down projection requires an even gate output dimension")
        return cls(dt, gate, gate, (cols * pack, rows // pack))

    @property
    def _row_bytes(self):
        return tuple(prod(shape) * self.dtype.itemsize for shape in self.shapes)

    def _validate(self, sources, epn, role):
        for name, source, shape in zip(("gate", "up", "down"), sources, self.shapes, strict=True):
            expected = (epn, *shape)
            if source.dtype != self.dtype or tuple(source.shape) != expected:
                raise ValueError(
                    f"{name} {role} expects {self.dtype} {expected}, got {source.dtype} {tuple(source.shape)}"
                )

    def _rdma_sources(self, transport, sources, pools, slots, role, local_experts=None):
        if (
            not isinstance(sources, (list, tuple))
            or not isinstance(pools, (list, tuple))
            or len(sources) != 3
            or len(pools) != 3
        ):
            raise ValueError(f"provide gate/up/down {role} tensors and pools together")
        tensors = tuple(transport.validate_expert_pair(x, p, slots) for x, p in zip(sources, pools, strict=True))
        self._validate(tensors, slots if local_experts is None else local_experts, role)
        source_writes = role == "gradient"
        spans = [(v.data_ptr(), v.nbytes, source_writes) for v in tensors]
        spans.extend((p.tensor.data_ptr(), p.nbytes, True) for p in pools)
        if role != "gradient" and any(start % 16 for start, _, _ in spans):
            raise ValueError("RDMA prefetch requires 16-byte aligned source and pool addresses")
        last_end = last_write_end = 0
        for start, length, writes in sorted(spans):
            if start < (last_end if writes else last_write_end):
                raise ValueError(f"{role} projection bindings must not overlap")
            last_end = max(last_end, start + length)
            if writes:
                last_write_end = max(last_write_end, start + length)
        return tensors


class ExpertLayout:
    def __init__(self, hidden_size, weight, grad, scale):
        if type(hidden_size) is not int or hidden_size <= 0:
            raise ValueError("H must be a positive integer")
        if not isinstance(weight, ExpertSpec):
            raise TypeError("weight must be an ExpertSpec")
        if weight.dtype not in (torch.bfloat16, *FP8_DTYPES, *MXFP4_DTYPES):
            raise ValueError("weight must specify BF16, FP8 E4M3/E5M2, or packed MXFP4")
        if grad is not None and not isinstance(grad, ExpertSpec):
            raise TypeError("grad must be an ExpertSpec or None")
        if grad is not None and grad.dtype != torch.float32:
            raise ValueError("training gradients must specify torch.float32")
        if scale is not None:
            if not isinstance(scale, ExpertSpec):
                raise TypeError("scale must be an ExpertSpec or None")
            if scale.gate is None:
                raise ValueError("scale must specify its physical gate, up and down shapes")
        pack = 2 if weight.dtype in MXFP4_DTYPES else 1
        if weight.gate is None:
            if grad is None or grad.gate is None:
                raise ValueError("provide per-expert projection shapes in the weight or gradient spec")
            if any(len(shape) != 2 or shape[-1] % pack for shape in grad.shapes):
                raise ValueError("gradient shapes must be matrices compatible with the weight packing")
            weight = ExpertSpec(weight.dtype, *((m, n // pack) for m, n in grad.shapes))
        if any(len(shape) != 2 for shape in weight.shapes):
            raise ValueError("weight shapes must be matrices")
        logical = tuple((m, n * pack) for m, n in weight.shapes)
        elements = prod(logical[0])
        if any(hidden_size not in shape or prod(shape) != elements for shape in logical):
            raise ValueError("unpacked gate, up and down must agree on H and the expert intermediate dimension")
        if grad is not None:
            if grad.gate is None:
                grad = ExpertSpec(grad.dtype, *logical)
            elif any(shape not in (matrix, matrix[::-1]) for shape, matrix in zip(grad.shapes, logical, strict=True)):
                raise ValueError("gradient shapes must match the logical weight matrices")
        self.weight, self.grad = weight, grad
        self.scale = scale
