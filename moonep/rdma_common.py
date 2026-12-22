"""Helpers shared by the RDMA dispatch and combine kernels."""

import cutlass
import cutlass.cute as cute
from cutlass import Int8, Int16, Int32, Uint8
import torch

from ._launch import fake_tensor


def channel_index_types(rows):
    """Signed channel-local row type with a distinct -1 sentinel."""
    if rows <= 128:
        return torch.int8, Int8
    if rows <= 32768:
        return torch.int16, Int16
    return torch.int32, Int32


def channel_table_signature(domains, channels, tokens, choices):
    """FFI tensors in RdmaPlan.tensors() order, shared by dispatch and combine."""
    rows = (tokens + channels - 1) // channels
    return (
        fake_tensor(channel_index_types(rows)[1], (domains - 1, tokens), assumed_align=4),
        fake_tensor(Int32, (domains - 1, channels, rows, choices), assumed_align=4),
        fake_tensor(Int32, (domains - 1, channels), assumed_align=4),
        fake_tensor(Uint8, (domains, channels, rows), assumed_align=4),
    )


@cute.jit
def remote_peer_domain(domain, channel, step, domains: cutlass.Constexpr):
    # Rotate each channel's starting peer within the remote domains.
    if cutlass.const_expr(domains > 2):
        step = (step + channel) % (domains - 1)
    return (domain + 1 + step) % domains
