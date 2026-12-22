from types import SimpleNamespace

import pytest

from moonep import api


@pytest.mark.parametrize(
    ("num_sms", "error", "match"),
    [
        (0, ValueError, "positive int"),
        (-1, ValueError, "positive int"),
        (1.5, TypeError, "float"),
        (True, TypeError, "bool"),
    ],
)
def test_create_context_rejects_invalid_num_sms(
    monkeypatch, num_sms, error, match
):
    monkeypatch.setattr(
        api.torch.cuda,
        "current_device",
        lambda: pytest.fail("invalid num_sms should fail before CUDA access"),
    )

    with pytest.raises(error, match=match):
        api._create_context(1, 1, 1, 1, 1, num_sms=num_sms)


def test_create_context_rejects_num_sms_above_device_count(monkeypatch):
    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        api.torch.cuda,
        "get_device_properties",
        lambda device: (
            SimpleNamespace(multi_processor_count=8)
            if device == 3
            else pytest.fail(f"unexpected device: {device}")
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"num_sms \(9\) must not exceed the device SM count \(8\)",
    ):
        api._create_context(1, 1, 1, 1, 1, num_sms=9)


def test_create_context_allows_num_sms_equal_to_device_count(monkeypatch):
    class ValidationPassed(Exception):
        pass

    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        api.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=8),
    )
    monkeypatch.setattr(
        api.dist,
        "get_rank",
        lambda **_kwargs: (_ for _ in ()).throw(ValidationPassed),
    )

    with pytest.raises(ValidationPassed):
        api._create_context(1, 1, 1, 1, 1, num_sms=8)


def test_create_context_allows_default_on_low_sm_device(monkeypatch):
    class ValidationPassed(Exception):
        pass

    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        api.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=8),
    )
    monkeypatch.setattr(
        api.dist,
        "get_rank",
        lambda **_kwargs: (_ for _ in ()).throw(ValidationPassed),
    )

    with pytest.raises(ValidationPassed):
        api._create_context(1, 1, 1, 1, 1)


def _make_stub_buffer(
    *,
    R: int = 2,
    E: int = 4,
    S: int = 2,
    K: int = 1,
    H: int = 128,
    token_padding: int = 2,
    NvS: int = 6,
    device: str = "cpu",
):
    import torch

    buf = object.__new__(api.Buffer)
    buf.explicitly_destroy = True
    buf.comm_stream_priority = -1
    buf.enable_pdl = False
    buf._comm_stream = None
    buf._destroyed = False
    buf._plan_owner_token = object()
    buf._ctx = {
        "R": R,
        "E": E,
        "S": S,
        "K": K,
        "H": H,
        "N": S * K,
        "NvS": NvS,
        "token_padding": token_padding,
        "device": 0,
        "meta_buf": torch.empty(1, dtype=torch.int32, device=device),
        "hidden_buf_local": torch.empty((NvS, H), dtype=torch.bfloat16, device=device),
        "weights_buf_local": torch.empty(NvS, dtype=torch.int32, device=device),
    }
    return buf


def _make_owned_plan(buf, *, device: str = "cpu"):
    from moonep.planning import allocate_planning_outputs

    ctx = buf._ctx
    plan, _cu = allocate_planning_outputs(
        ctx,
        owner_token=buf._plan_owner_token,
        context_signature=buf._plan_context_signature(ctx),
    )
    return plan


def test_plan_provenance_excluded_from_repr_and_equality():
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf = _make_stub_buffer(device=dev)
    owned = _make_owned_plan(buf, device=dev)
    manual = api.MoonEPCommPlan(
        dst=owned.dst,
        experts_to_copy=owned.experts_to_copy,
        zero_fill_ranges=owned.zero_fill_ranges,
        remote_stats=owned.remote_stats,
        dup_groups=owned.dup_groups,
        dup_loffs=owned.dup_loffs,
        dup_counts=owned.dup_counts,
        N=owned.N,
        R=owned.R,
        E=owned.E,
        NvS=owned.NvS,
        K=owned.K,
    )
    assert "_owner_token" not in repr(owned)
    assert "_context_signature" not in repr(owned)
    assert owned.N == manual.N and owned.NvS == manual.NvS
    assert owned._owner_token is buf._plan_owner_token
    assert manual._owner_token is None


def test_combine_rejects_foreign_plan_with_same_nvs_before_cuda(monkeypatch):
    """Concrete Issue #8 combine trigger: equal NvS=6, mismatched N (2 vs 6)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf_a = _make_stub_buffer(R=2, E=4, S=2, K=1, token_padding=2, NvS=6, device=dev)
    buf_b = _make_stub_buffer(R=2, E=4, S=6, K=1, token_padding=1, NvS=6, device=dev)
    plan_a = _make_owned_plan(buf_a, device=dev)

    monkeypatch.setattr(
        buf_b,
        "_run_combine_on_current_stream",
        lambda *_a, **_kw: pytest.fail("foreign plan must fail before combine launch"),
    )
    hidden_nvsh = torch.empty((6, 128), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="different Buffer"):
        buf_b.combine(plan=plan_a, hidden_nvsh=hidden_nvsh)


def test_prefetch_and_reduce_grad_reject_foreign_plan_before_cuda(monkeypatch):
    """Concrete Issue #8 prefetch/reduce_grad trigger: E=8 plan passed to E=4 Buffer."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf_a = _make_stub_buffer(R=2, E=8, S=2, K=1, token_padding=2, NvS=6, device=dev)
    buf_b = _make_stub_buffer(R=2, E=4, S=2, K=1, token_padding=2, NvS=6, device=dev)
    plan_a = _make_owned_plan(buf_a, device=dev)

    monkeypatch.setattr(
        buf_b,
        "_run_prefetch_weight_on_current_stream",
        lambda *_a, **_kw: pytest.fail("foreign plan must fail before prefetch launch"),
    )
    monkeypatch.setattr(
        buf_b,
        "_run_reduce_grad_on_current_stream",
        lambda *_a, **_kw: pytest.fail("foreign plan must fail before reduce_grad launch"),
    )
    epn = 2
    local_w = torch.empty((epn, 16, 16), dtype=torch.bfloat16, device=dev)
    pool_w = torch.empty((2, epn, 16, 16), dtype=torch.bfloat16, device=dev)
    with pytest.raises(ValueError, match="different Buffer"):
        buf_b.prefetch_weight(
            plan=plan_a,
            local_gate_weight=local_w,
            local_up_weight=local_w,
            local_down_weight=local_w,
            gate_prefetch_buffer=pool_w,
            up_prefetch_buffer=pool_w,
            down_prefetch_buffer=pool_w,
        )

    local_g = torch.empty((epn, 16, 16), dtype=torch.float32, device=dev)
    pool_g = torch.empty((2, epn, 16, 16), dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="different Buffer"):
        buf_b.reduce_grad(
            plan=plan_a,
            local_gate_grad=local_g,
            local_up_grad=local_g,
            local_down_grad=local_g,
            gate_reduce_buffer=pool_g,
            up_reduce_buffer=pool_g,
            down_reduce_buffer=pool_g,
        )


def test_dispatch_rejects_foreign_manual_deserialized_and_mismatched_plans(monkeypatch):
    import pickle
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf_a = _make_stub_buffer(device=dev)
    buf_b = _make_stub_buffer(device=dev)
    plan_a = _make_owned_plan(buf_a, device=dev)

    monkeypatch.setattr(
        buf_a,
        "_run_dispatch_on_current_stream",
        lambda *_a, **_kw: pytest.fail("invalid plan must fail before dispatch launch"),
    )
    monkeypatch.setattr(
        buf_b,
        "_run_dispatch_on_current_stream",
        lambda *_a, **_kw: pytest.fail("foreign plan must fail before dispatch launch"),
    )
    hidden = torch.empty((2, 128), dtype=torch.bfloat16, device=dev)

    # 1. Foreign Buffer plan rejected
    with pytest.raises(ValueError, match="different Buffer"):
        buf_b.dispatch(hidden, plan=plan_a)

    # 2. Manually constructed plan without ownership rejected
    manual = api.MoonEPCommPlan(
        dst=plan_a.dst,
        experts_to_copy=plan_a.experts_to_copy,
        zero_fill_ranges=plan_a.zero_fill_ranges,
        remote_stats=plan_a.remote_stats,
        dup_groups=plan_a.dup_groups,
        dup_loffs=plan_a.dup_loffs,
        dup_counts=plan_a.dup_counts,
        N=plan_a.N,
        R=plan_a.R,
        E=plan_a.E,
        NvS=plan_a.NvS,
        K=plan_a.K,
    )
    with pytest.raises(ValueError, match="no live Buffer ownership"):
        buf_a.dispatch(hidden, plan=manual)

    # 3. Pickled/deserialized plan stripped of live ownership and rejected even by original Buffer
    deserialized = pickle.loads(pickle.dumps(plan_a))
    with pytest.raises(ValueError, match="no live Buffer ownership"):
        buf_a.dispatch(hidden, plan=deserialized)

    # 4. Same-owner plan with incompatible stored context signature rejected
    bad_sig_plan = api.MoonEPCommPlan(
        dst=plan_a.dst,
        experts_to_copy=plan_a.experts_to_copy,
        zero_fill_ranges=plan_a.zero_fill_ranges,
        remote_stats=plan_a.remote_stats,
        dup_groups=plan_a.dup_groups,
        dup_loffs=plan_a.dup_loffs,
        dup_counts=plan_a.dup_counts,
        N=plan_a.N,
        R=plan_a.R,
        E=plan_a.E,
        NvS=plan_a.NvS,
        K=plan_a.K,
        _owner_token=buf_a._plan_owner_token,
        _context_signature=(999, 2, 4, 2, 6, 1, 2),
    )
    with pytest.raises(ValueError, match="context signature"):
        buf_a.dispatch(hidden, plan=bad_sig_plan)

    # 5. Non-plan object rejected with TypeError
    with pytest.raises(TypeError, match="MoonEPCommPlan"):
        buf_a.combine(plan="not-a-plan", hidden_nvsh=buf_a._ctx["hidden_buf_local"])


def test_same_owner_plan_and_clone_remain_reusable(monkeypatch):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    buf = _make_stub_buffer(device=dev)
    plan = _make_owned_plan(buf, device=dev)
    cloned = plan.clone()
    assert cloned._owner_token is buf._plan_owner_token
    assert cloned._context_signature == plan._context_signature

    calls = []
    monkeypatch.setattr(buf, "_run_dispatch_on_current_stream", lambda *_a, **_kw: calls.append("dispatch"))
    monkeypatch.setattr(buf, "_run_combine_on_current_stream", lambda *_a, **_kw: calls.append("combine"))
    monkeypatch.setattr(buf, "_run_prefetch_weight_on_current_stream", lambda *_a, **_kw: calls.append("prefetch"))
    monkeypatch.setattr(buf, "_run_reduce_grad_on_current_stream", lambda *_a, **_kw: calls.append("reduce"))

    hidden = torch.empty((2, 128), dtype=torch.bfloat16, device=dev)
    buf.dispatch(hidden, plan=plan)
    buf.dispatch(hidden, plan=cloned)
    buf.combine(plan=cloned, hidden_nvsh=buf._ctx["hidden_buf_local"])

    local_w = torch.empty((2, 16, 16), dtype=torch.bfloat16, device=dev)
    pool_w = torch.empty((2, 2, 16, 16), dtype=torch.bfloat16, device=dev)
    buf.prefetch_weight(
        plan=cloned,
        local_gate_weight=local_w,
        local_up_weight=local_w,
        local_down_weight=local_w,
        gate_prefetch_buffer=pool_w,
        up_prefetch_buffer=pool_w,
        down_prefetch_buffer=pool_w,
    )

    local_g = torch.empty((2, 16, 16), dtype=torch.float32, device=dev)
    pool_g = torch.empty((2, 2, 16, 16), dtype=torch.float32, device=dev)
    buf.reduce_grad(
        plan=cloned,
        local_gate_grad=local_g,
        local_up_grad=local_g,
        local_down_grad=local_g,
        gate_reduce_buffer=pool_g,
        up_reduce_buffer=pool_g,
        down_reduce_buffer=pool_g,
    )
    assert calls == ["dispatch", "dispatch", "combine", "prefetch", "reduce"]
