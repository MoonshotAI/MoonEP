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


def _stub_cuda_and_dist(monkeypatch, *, world_size: int = 2, rank: int = 0):
    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        api.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(multi_processor_count=8),
    )
    monkeypatch.setattr(api.dist, "get_rank", lambda **_kw: rank)
    monkeypatch.setattr(api.dist, "get_world_size", lambda **_kw: world_size)
    monkeypatch.setattr(
        api,
        "pad_dim0_for_alignment",
        lambda *_a, **_kw: pytest.fail("invalid context config must fail before VMM setup"),
    )


def test_create_context_rejects_world_size_mismatch(monkeypatch):
    _stub_cuda_and_dist(monkeypatch, world_size=4)
    with pytest.raises(ValueError, match=r"num_ep_ranks \(2\) must equal group world size \(4\)"):
        api._create_context(S=4, H=128, K=2, E=4, num_ep_ranks=2)


def test_create_context_rejects_indivisible_experts(monkeypatch):
    _stub_cuda_and_dist(monkeypatch, world_size=2)
    with pytest.raises(ValueError, match=r"E \(3\) must be divisible by R \(2\)"):
        api._create_context(S=4, H=128, K=2, E=3, num_ep_ranks=2)


@pytest.mark.parametrize(
    ("token_padding", "error", "match"),
    [
        (0, ValueError, "positive int"),
        (-4, ValueError, "positive int"),
        (1.5, TypeError, "float"),
        (True, TypeError, "bool"),
    ],
)
def test_create_context_rejects_invalid_token_padding(
    monkeypatch, token_padding, error, match
):
    _stub_cuda_and_dist(monkeypatch, world_size=2)
    with pytest.raises(error, match=match):
        api._create_context(
            S=4, H=128, K=2, E=4, num_ep_ranks=2, token_padding=token_padding
        )


@pytest.mark.parametrize(("S", "K"), [(0, 2), (-1, 2), (2**31, 1)])
def test_create_context_rejects_invalid_token_slot_count(monkeypatch, S, K):
    _stub_cuda_and_dist(monkeypatch, world_size=2)
    with pytest.raises(ValueError, match=r"planning requires 0 < S\*K < int32_max"):
        api._create_context(S=S, H=128, K=K, E=4, num_ep_ranks=2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"comm_stream_priority": 1.5}, "comm_stream_priority must be an int"),
        ({"comm_stream_priority": True}, "comm_stream_priority must be an int"),
        ({"enable_pdl": 1}, "enable_pdl must be a bool"),
    ],
)
def test_buffer_init_rejects_invalid_option_types(monkeypatch, kwargs, match):
    monkeypatch.setattr(
        api,
        "_create_context",
        lambda *_a, **_kw: pytest.fail("invalid Buffer args must fail before _create_context"),
    )
    with pytest.raises(TypeError, match=match):
        api.Buffer(S=4, H=128, K=2, E=4, num_ep_ranks=2, **kwargs)
