"""
MoonEP shared CuTe DSL helpers (common to dispatch + combine).

The core works around two cp.async.bulk lowering limitations of
nvidia-cutlass-dsl 4.4.2:
1) the TMA descriptor of ``CopyBulkTensorTileG2SOp`` caps a single-dim box at
   256 elements, so one H=7168 bf16 row is split into 28 UTMA instructions;
2) the plain form of ``CopyBulkG2SOp`` force-inserts mapa.shared::cluster,
   which mismatches the mbar that PipelineTmaAsync allocates in shared::cta,
   causing a runtime hang.

We issue cp.async.bulk PTX directly via ``llvm.inline_asm``, matching the
semantics of CUTLASS C++ ``cute::SM90_BULK_COPY_{G2S,S2G}::copy``.

Note: cp.async.bulk is a single-thread instruction; callers must wrap the
inline asm in ``if cute.arch.lane_idx() == 0:``.
"""

import cutlass
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.cute as cute


# ============================================================================
# Cross-rank barrier constants and helpers
# ============================================================================

# grid_sync sentinel: per-round whole-grid increments sum to 0x80000000; a flipped top bit means all arrived.
GRID_SYNC_TAG = 0x80000000

# Same value as GRID_SYNC_TAG
WARP_SYNC_TAG = 0x80000000

# spin-wait timeout. Fail-fast on timeout to avoid further polluting the barrier state.
BARRIER_TIMEOUT_CYCLES = 100 * 2_000_000_000


@dsl_user_op
def named_barrier_sync(barrier_id, threads, *, loc=None, ip=None):
    """Synchronize a subset of complete warps in a warp-specialized CTA."""
    # PTX bar.sync implies .aligned even with an explicit count. Other
    # warps follow different branches and never execute this instruction.
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(threads).ir_value(loc=loc, ip=ip),
        aligned=False, loc=loc, ip=ip,
    )


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None) -> None:
    """Emit native ``nvvm.griddepcontrol wait`` (full intrinsic memory effects)."""
    nvvm.griddepcontrol(nvvm.GridDepActionKind.wait, loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None) -> None:
    """Emit native ``nvvm.griddepcontrol launch_dependents`` (full intrinsic memory effects)."""
    nvvm.griddepcontrol(nvvm.GridDepActionKind.launch_dependents, loc=loc, ip=ip)


@dsl_user_op
def clock64(*, loc=None, ip=None) -> Int64:
    """Corresponds to PTX ``mov.u64 ret, %clock64;``."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %clock64;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def device_trap(*, loc=None, ip=None) -> None:
    """Corresponds to PTX ``trap;``; used for device-side fail-fast."""
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_add_release_gpu(ptr_i64, val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.add.release.gpu.global.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_relaxed_gpu_s32(ptr_i64, val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.add.relaxed.gpu.global.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_cas_relaxed_gpu_s32(ptr_i64, expected, desired, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Int32(expected).ir_value(loc=loc, ip=ip), Int32(desired).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.cas.b32 $0, [$1], $2, $3;",
            "=r,l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_s32(ptr_i64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64],
            "ld.relaxed.gpu.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_min_relaxed_gpu_s32(ptr_i64, val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.min.relaxed.gpu.global.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )

@dsl_user_op
def atom_or_relaxed_gpu_s32(ptr_i64, val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.or.relaxed.gpu.global.b32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_or_relaxed_gpu_b32(ptr_i64, val, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64, Uint32(val).ir_value(loc=loc, ip=ip)],
            "atom.or.relaxed.gpu.global.b32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def popc_b32(val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ctz_b32(val, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros (bit position of lowest set bit).

    PTX ``brev.b32`` + ``clz.b32``: bit-reverse first, then count leading zeros
    = count trailing zeros. Returns 32 for input 0; the caller must guarantee
    non-zero input or handle that boundary.
    """
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "brev.b32 $0, $1; clz.b32 $0, $0;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_gpu_s32(ptr_i64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64],
            "ld.acquire.gpu.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_add_release_sys(ptr_i64, val, *, loc=None, ip=None) -> None:
    """Corresponds to PTX ``red.release.sys.global.add.s32 [ptr], val;`` (no return value)."""
    llvm.inline_asm(
        None,
        [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
        "red.release.sys.global.add.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire_sys_s32(ptr_i64, *, loc=None, ip=None) -> Int32:
    """Corresponds to PTX ``ld.acquire.sys.s32 ret, [ptr];``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i64],
            "ld.acquire.sys.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_release_sys_s32(ptr_i64, val, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [ptr_i64, Int32(val).ir_value(loc=loc, ip=ip)],
        "st.release.sys.global.s32 [$0], $1;", "l,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def nanosleep_u32(ns, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;", "r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def grid_sync(bar_ptr, nsm: Int32, tid: Int32, first_block: cutlass.Constexpr = 0):
    """Self-resetting cooperative grid barrier (modeled on DeepGEMM ``grid_sync``).

    ``bar_ptr[0]`` is the arrive counter: each round SM0 adds ``TAG-(nsm-1)``
    and every other SM adds 1, totaling exactly +0x80000000, so the low 31 bits
    stay 0 and no reset is needed; a flipped top bit means all have arrived.
    The fence is just ``bar.sync`` (=sync_threads); cross-SM ordering is
    guaranteed by release/acquire atomics.
    """
    cute.arch.sync_threads()
    if tid == 0:
        b0 = bar_ptr.toint().ir_value()
        pid = cute.arch.block_idx()[0]
        inc = Int32(1)
        if pid == first_block:
            inc = Int32(GRID_SYNC_TAG) - (nsm - 1)
        old = atom_add_release_gpu(b0, inc)
        done = cutlass.Boolean(False)
        while not done:
            new = ld_acquire_gpu_s32(b0)
            done = ((new ^ old) & GRID_SYNC_TAG) != 0
    cute.arch.sync_threads()


@cute.jit
def cross_warp_sync(
    bar_ptr,
    nparticipants: cutlass.Constexpr[int],
    leader: Int32,
):
    """All-participating-warp barrier: lane 0 of each participating warp
    arrives once and spin-waits until all have arrived. leader must be non-zero
    on exactly one participating warp (it contributes the large increment that
    makes the barrier self-resetting). Participants may span multiple SMs x
    multiple builder warps."""
    assert nparticipants > 0, (
        "cross_warp_sync requires at least one participating warp"
    )
    assert nparticipants < WARP_SYNC_TAG, (
        "cross_warp_sync participant count must be smaller than WARP_SYNC_TAG: "
        f"nparticipants={nparticipants}, tag={WARP_SYNC_TAG}"
    )
    # 1. Intra-warp sync: writes by the 32 lanes of this warp become visible to each other
    cute.arch.sync_warp()

    b0 = bar_ptr.toint().ir_value()
    lane = cute.arch.lane_idx()

    # 2. Release arrive
    inc = Int32(1)
    if leader != 0:
        inc = Int32(WARP_SYNC_TAG) - Int32(nparticipants - 1)   # self-reset: total increment = TAG

    # 3. ALL builder warps acquire-wait (not just bidx == 0)
    old = Int32(0)
    if lane == 0:
        old = atom_add_release_gpu(b0, inc)
        done = cutlass.Boolean(False)
        start = clock64()
        while not done:
            new = ld_acquire_gpu_s32(b0)
            done = ((new ^ old) & WARP_SYNC_TAG) != 0
            if (clock64() - start) >= Int64(BARRIER_TIMEOUT_CYCLES):
                cute.printf("MoonEP builder barrier timeout, trapping\n")
                device_trap()
    cute.arch.sync_warp()      # broadcast completion to all 32 lanes


# ============================================================================
# Bulk-copy tiles and inline-PTX wrappers
# ============================================================================


@cute.jit
def bulk_tile_elems(
    tile_idx: Int32,
    expert_elems: cutlass.Constexpr[int],
    full_tile_elems: cutlass.Constexpr[int],
):
    """Return how many elements to copy for this zero-based tile within one expert."""
    valid_elems = Int32(cutlass.const_expr(min(expert_elems, full_tile_elems)))
    if cutlass.const_expr(
        expert_elems > full_tile_elems and expert_elems % full_tile_elems != 0
    ):
        if tile_idx == expert_elems // full_tile_elems:
            valid_elems = Int32(expert_elems % full_tile_elems)
    return valid_elems


@dsl_user_op
def cp_async_bulk_g2s(
    dst_smem_i32, src_gmem_i64, size_i32, mbar_smem_i32,
    *, loc=None, ip=None,
) -> None:
    """Corresponds to PTX ``cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes``.

    On completion the copy automatically transaction-arrives ``size_i32``
    bytes on the mbar. Single-thread instruction; must be called by the
    elected lane.
    """
    llvm.inline_asm(
        None,
        [dst_smem_i32, src_gmem_i64, size_i32, mbar_smem_i32],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


@cute.jit
def bulk_load_stage(stage, source, nbytes, full):
    """The issuing lane arms the full barrier for exactly this 1D transfer."""
    cute.arch.mbarrier_arrive_and_expect_tx(full, nbytes)
    cp_async_bulk_g2s(stage.toint().ir_value(), source.ir_value(), nbytes.ir_value(), full.toint().ir_value())


@dsl_user_op
def cp_async_bulk_s2g(
    src_smem_i32, dst_gmem_i64, size_i32,
    *, loc=None, ip=None,
) -> None:
    """Corresponds to PTX ``cp.async.bulk.global.shared::cta.bulk_group [dst], [src], size;``.

    bulk_group form -- completion is tracked via ``cp_async_bulk_commit_group``
    / ``cp_async_bulk_wait_group<N>``; no mbar. Also a single-thread
    instruction.
    """
    llvm.inline_asm(
        None,
        [dst_gmem_i64, src_smem_i32, size_i32],
        "cp.async.bulk.global.shared::cta.bulk_group "
        "[$0], [$1], $2;",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


@dsl_user_op
def cp_reduce_async_bulk_add_f32(
    src_smem_i32, dst_gmem_i64, size_i32,
    *, loc=None, ip=None,
) -> None:
    """PTX ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32``.

    Requires 16-byte aligned ``src_smem_i32`` / ``dst_gmem_i64`` and
    ``size_i32 % 16 == 0``. Completion is tracked via ``cp_async_bulk_commit_group``
    and ``cp_async_bulk_wait_group``. Callers must restrict this path to devices
    that preserve FP32 subnormals in ``UBLKRED.G.S.ADD.F32.RN``.
    """
    llvm.inline_asm(
        None,
        [dst_gmem_i64, src_smem_i32, size_i32],
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 "
        "[$0], [$1], $2;",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )


@dsl_user_op
def match_any_b32(val, *, loc=None, ip=None) -> Uint32:
    """__match_any_sync(0xffffffff, val) -> peer mask."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Uint32(val).ir_value(loc=loc, ip=ip),
                  Uint32(0xFFFFFFFF).ir_value(loc=loc, ip=ip)],
        "match.any.sync.b32 $0, $1, $2;", "=r,r,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def canonical_destination(raw, peer, lane, group_size: cutlass.Constexpr, ranks: cutlass.Constexpr):
    # A lane group holds one token's choices; only the first choice for each
    # destination rank sends the payload. Inactive choices use peer -1.
    peers = match_any_b32(peer + (lane // group_size) * (ranks + 1))
    return raw if lane == ctz_b32(peers) else -raw - 1


@dsl_user_op
def st_global_v4_s32(addr_i64, x, y, z, w, *, loc=None, ip=None) -> None:
    """st.global.v4.s32 [addr], {x,y,z,w}: one 128bit store, NVLink transactions /4."""
    llvm.inline_asm(
        None,
        [addr_i64,
         Int32(x).ir_value(loc=loc, ip=ip), Int32(y).ir_value(loc=loc, ip=ip),
         Int32(z).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
        "st.global.v4.s32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
