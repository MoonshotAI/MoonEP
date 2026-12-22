"""Completion and allocator lifetime of an individual async launch."""

from contextlib import nullcontext
import gc
from unittest.mock import Mock, call
import weakref

import pytest
import torch

from moonep import Buffer, MoonEPCommPlan, MoonEPHandle
import moonep.api as api
from moonep import _launch_order


class _Payload:
    pass


def make_handle(origin):
    payload = _Payload()
    event = Mock(spec=torch.cuda.Event)
    return MoonEPHandle(event, origin, (payload,)), event, weakref.ref(payload)


def test_wait_releases_only_its_own_payload_and_supports_later_waits(monkeypatch):
    origin, other = object(), object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: origin)
    first, event, payload = make_handle(origin)
    second, _, second_payload = make_handle(origin)

    first.wait(stream=other)
    assert payload() is not None
    second.wait()
    assert second_payload() is None
    assert payload() is not None

    first.wait()
    assert payload() is None
    first.wait(stream=other)
    assert [args[0] for args, _ in event.wait.call_args_list] == [other, origin, other]
    event.query.assert_not_called()
    event.synchronize.assert_not_called()


def test_host_completion_releases_payload():
    handle, event, payload = make_handle(object())
    event.query.return_value = False
    assert not handle.query()
    assert payload() is not None
    event.query.return_value = True
    assert handle.query()
    assert payload() is None

    handle, event, payload = make_handle(object())
    handle.synchronize()
    event.synchronize.assert_called_once_with()
    assert payload() is None


@pytest.mark.parametrize("unwind", [False, True])
def test_context_waits_at_exit(monkeypatch, unwind):
    origin = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: origin)
    handle, event, payload = make_handle(origin)
    with pytest.raises(ValueError, match="unwind") if unwind else nullcontext():
        with handle as entered:
            assert entered is handle
            assert payload() is not None
            event.wait.assert_not_called()
            if unwind:
                raise ValueError("unwind")
    event.wait.assert_called_once_with(origin)
    assert payload() is None
    del handle
    event.wait.assert_called_once_with(origin)


def test_dropped_handle_fences_origin_before_final_release(monkeypatch):
    origin, other = object(), object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: other)
    handle, event, payload = make_handle(origin)
    calls = []
    event.wait.side_effect = calls.append
    weakref.finalize(payload(), calls.append, "released")
    handle.wait()
    del handle
    assert calls == [other, origin, "released"]
    event.synchronize.assert_not_called()
    event.query.assert_not_called()


def test_drop_synchronizes_if_the_origin_wait_fails():
    origin = object()
    handle, event, payload = make_handle(origin)
    event.wait.side_effect = RuntimeError("wait failed")
    calls = []
    event.synchronize.side_effect = lambda: calls.append("synchronized")
    weakref.finalize(payload(), calls.append, "released")
    del handle
    event.wait.assert_called_once_with(origin)
    assert calls == ["synchronized", "released"]


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("fail_on_record", [False, True])
def test_partial_launch_drains_eager_and_fences_capture(monkeypatch, capturing, fail_on_record):
    origin, comm = Mock(), Mock()
    current_stream = Mock(return_value=origin)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    buf = Buffer.__new__(Buffer)
    buf._comm_stream = comm
    events = []
    payload_ref = None

    def on_sync():
        assert payload_ref() is not None
        events.append("comm_sync")

    def on_origin_wait(stream):
        assert payload_ref() is not None
        events.append(("origin_wait", stream))

    comm.synchronize.side_effect = on_sync
    origin.wait_stream.side_effect = on_origin_wait

    def launch(arg):
        comm.wait_stream.assert_called_once_with(origin)
        assert isinstance(arg, _Payload)
        if not fail_on_record:
            raise RuntimeError("launch failed")

    if fail_on_record:
        def fail_record():
            raise RuntimeError("record failed")

        comm.record_event.side_effect = fail_record

    def invoke():
        nonlocal payload_ref
        p = _Payload()
        payload_ref = weakref.ref(p)
        weakref.finalize(p, events.append, "released")
        buf._launch(True, launch, p)

    with pytest.raises(RuntimeError, match="failed"):
        invoke()
    gc.collect()
    current_stream.assert_called_once_with(comm.device)
    if capturing:
        assert events == [("origin_wait", comm), "released"]
        comm.synchronize.assert_not_called()
    else:
        assert events == ["comm_sync", "released"]
        origin.wait_stream.assert_not_called()


def test_partial_launch_eager_falls_back_to_origin_wait_if_sync_fails(monkeypatch):
    origin, comm = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: origin)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    comm.synchronize.side_effect = RuntimeError("sticky error")
    buf = Buffer.__new__(Buffer)
    buf._comm_stream = comm

    def launch():
        raise ValueError("original error")

    with pytest.raises(ValueError, match="original error"):
        buf._launch(True, launch)
    comm.synchronize.assert_called_once_with()
    origin.wait_stream.assert_called_once_with(comm)


def test_group_launch_order_lifetime(monkeypatch):
    drain = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", drain)
    group = object()
    a, b, c = _Payload(), _Payload(), _Payload()
    attach = _launch_order.LaunchOrder.attach
    order = attach(a, group, 0)
    assert not order.shared
    assert attach(b, group, 1) is not order
    assert attach(c, object(), 0) is not order
    drain.assert_not_called()
    assert attach(b, group, 0) is order and order.shared
    assert attach(c, group, 0) is order
    drain.assert_called_once_with(0)
    order.detach(b)
    assert order.shared
    order.detach(c)
    assert not order.shared
    ref = weakref.ref(order)
    del order
    assert ref() is None


def test_group_launch_order_separates_eager_and_successive_captures(monkeypatch):
    cuda = _launch_order.cuda
    order = _launch_order.LaunchOrder()
    a, b = Mock(cuda_stream=1), Mock(cuda_stream=2)
    capture = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture is not None)
    monkeypatch.setattr(cuda, "cuStreamGetCaptureInfo", lambda _: (
        cuda.CUresult.CUDA_SUCCESS, cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE, capture,
    ))

    def submit(stream):
        with order.lock:
            ident = order.wait(stream)
            event = object()
            order.record(ident, stream, event)
            return event

    eager = submit(a)
    captured = []
    for capture in (1, 2):
        captured.append(submit(a))
        submit(b)
    capture = None
    submit(b)
    a.wait_event.assert_not_called()
    assert b.wait_event.call_args_list == [call(event) for event in (*captured, eager)]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_ordered_sync_launch_uses_buffer_device_and_drains_on_error():
    group = object()
    buf, peer = Buffer.__new__(Buffer), Buffer.__new__(Buffer)
    buf._comm_stream = torch.cuda.Stream(device=0)
    buf._launch_order = _launch_order.LaunchOrder.attach(buf, group, 0)
    peer._launch_order = _launch_order.LaunchOrder.attach(peer, group, 0)
    stream = torch.cuda.Stream(device=0)
    submitted = torch.cuda.Event()

    def fail_after_launch():
        assert torch.cuda.current_stream() == stream
        torch.cuda._sleep(10_000_000)
        submitted.record()
        raise ValueError("partial launch")

    with torch.cuda.stream(stream), torch.cuda.device(1):
        with pytest.raises(ValueError, match="partial launch"):
            buf._launch(False, fail_after_launch)
        assert torch.cuda.current_device() == 1
        assert submitted.query()


def test_dispatch_validates_hidden_and_weights_before_launching(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    S, H, K, NvS, E, R = 4, 16, 2, 8, 4, 2
    buf = Buffer.__new__(Buffer)
    buf._destroyed = False
    buf._ctx = {
        "S": S, "H": H, "K": K, "N": S * K, "NvS": NvS, "E": E, "R": R,
        "num_experts": E, "rdma": None,
        "hidden_buf_local": torch.empty((NvS, H), dtype=torch.bfloat16, device=device),
        "weights_buf_local": torch.empty((NvS,), dtype=torch.int32, device=device),
        "meta_buf": torch.empty((1,), dtype=torch.int32, device=device),
    }
    buf._comm_stream = Mock(device=device)
    launched = []
    monkeypatch.setattr(buf, "_launch", lambda *a, **kw: launched.append((a, kw)))
    monkeypatch.setattr(api, "allocate_planning_outputs", lambda _ctx: (Mock(spec=MoonEPCommPlan), torch.empty(2, dtype=torch.int32, device=device)))

    topk = torch.zeros((S, K), dtype=torch.int32, device=device)
    tpe = torch.zeros((E,), dtype=torch.int32, device=device)
    bad_hidden = torch.zeros((S + 1, H), dtype=torch.bfloat16, device=device)
    with pytest.raises(AssertionError):
        buf.dispatch(bad_hidden, None, topk, tpe, async_finish=True)
    assert not launched

    good_hidden = torch.zeros((S, H), dtype=torch.bfloat16, device=device)
    bad_weights = torch.zeros((S, K + 1), dtype=torch.float32, device=device)
    with pytest.raises(AssertionError):
        buf.dispatch(good_hidden, bad_weights, topk, tpe, async_finish=True)
    assert not launched


@pytest.mark.parametrize("zero_copy", [False, True])
def test_autograd_aborted_dispatch_and_combine_release_without_cycle(monkeypatch, zero_copy):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    S, H, K, NvS, E, R = 4, 16, 2, 8, 4, 2

    origin = object()
    events = []

    def make_event():
        ev = Mock(spec=torch.cuda.Event)
        events.append(ev)
        return ev

    comm = Mock(device=device)
    comm.record_event.side_effect = make_event
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: origin)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    buf = Buffer.__new__(Buffer)
    buf._destroyed = False
    buf._comm_stream = comm
    buf._ctx = {
        "S": S, "H": H, "K": K, "N": S * K, "NvS": NvS, "E": E, "R": R,
        "num_experts": E, "rdma": None,
        "hidden_buf_local": torch.empty((NvS, H), dtype=torch.bfloat16, device=device),
        "weights_buf_local": torch.empty((NvS,), dtype=torch.int32, device=device),
        "meta_buf": torch.empty((1,), dtype=torch.int32, device=device),
    }

    class _FakePlan(MoonEPCommPlan):
        def __init__(self):
            pass

        def _check_expert_layout(self, _ctx):
            pass

    monkeypatch.setattr(
        api,
        "allocate_planning_outputs",
        lambda _ctx: (_FakePlan(), torch.zeros((2,), dtype=torch.int32, device=device)),
    )
    monkeypatch.setattr(buf, "_run_dispatch_on_current_stream", lambda *a, **kw: None)
    monkeypatch.setattr(buf, "_run_combine_on_current_stream", lambda *a, **kw: None)

    refs = {}

    class _DispatchStart(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden_sh, route_weights_sk, topk, tpe):
            h_nv, w_nv, cu, plan, handle = buf.dispatch(
                hidden_sh,
                route_weights_sk,
                topk,
                tpe,
                async_finish=True,
                zero_copy=zero_copy,
                router_weights_zero_copy=zero_copy,
            )
            ctx.handle = handle
            refs["dispatch_handle"] = weakref.ref(handle)
            refs["dispatch_plan"] = weakref.ref(plan)
            return h_nv, w_nv, cu

        @staticmethod
        def backward(ctx, *grad_outputs):
            return (None,) * 4

    class _CombineStart(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden_nvsh, route_weights_nvs, plan):
            h_sh, w_sk, handle = buf.combine(
                plan=plan,
                hidden_nvsh=hidden_nvsh,
                route_weights_nvs=route_weights_nvs,
                async_finish=True,
            )
            ctx.handle = handle
            refs["combine_handle"] = weakref.ref(handle)
            return h_sh, w_sk

        @staticmethod
        def backward(ctx, *grad_outputs):
            return (None,) * 3

    def run_aborted_dispatch():
        x = torch.zeros((S, H), dtype=torch.bfloat16, device=device, requires_grad=True)
        w = torch.zeros((S, K), dtype=torch.float32, device=device, requires_grad=True)
        topk = torch.zeros((S, K), dtype=torch.int32, device=device)
        tpe = torch.zeros((E,), dtype=torch.int32, device=device)
        h_nv, w_nv, _ = _DispatchStart.apply(x, w, topk, tpe)
        if zero_copy:
            assert h_nv.data_ptr() == buf._ctx["hidden_buf_local"].data_ptr()
            assert w_nv.data_ptr() == buf._ctx["weights_buf_local"].data_ptr()
        refs["dispatch_x"] = weakref.ref(x)
        refs["dispatch_h_nv"] = weakref.ref(h_nv)
        refs["dispatch_w_nv"] = weakref.ref(w_nv)
        # Drop without waiting, mimicking an aborted stage before DispatchEnd.

    def run_aborted_combine():
        h_nv = torch.zeros((NvS, H), dtype=torch.bfloat16, device=device, requires_grad=True)
        w_nv = torch.zeros((NvS,), dtype=torch.float32, device=device, requires_grad=True)
        plan = _FakePlan()
        h_sh, w_sk = _CombineStart.apply(h_nv, w_nv, plan)
        refs["combine_h_nv"] = weakref.ref(h_nv)
        refs["combine_h_sh"] = weakref.ref(h_sh)
        refs["combine_w_sk"] = weakref.ref(w_sk)
        refs["combine_plan"] = weakref.ref(plan)

    run_aborted_dispatch()
    run_aborted_combine()
    gc.collect()
    # Buffer stays alive across aborted launches and must not acquire grad_fn or retain handles.
    assert buf._ctx["hidden_buf_local"].grad_fn is None
    assert not buf._ctx["hidden_buf_local"].requires_grad
    assert {k: v() for k, v in refs.items()} == {k: None for k in refs}
    assert len(events) == 2
    for ev in events:
        ev.wait.assert_called_once_with(origin)
