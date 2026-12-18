import torch

from tests.generate_topk_routing import generate_topk_routing


def test_balanced_routing_uses_rank_shared_seed():
    topk_r0, tpe_r0 = generate_topk_routing(
        S=32, K=2, E=32, R=4, bias_ratio=0.0, dev="cpu", seed=123, rank=0
    )
    topk_r1, tpe_r1 = generate_topk_routing(
        S=32, K=2, E=32, R=4, bias_ratio=0.0, dev="cpu", seed=123, rank=1
    )
    assert torch.equal(topk_r0, topk_r1)
    assert torch.equal(tpe_r0, tpe_r1)

    topk_other_seed, _ = generate_topk_routing(
        S=32, K=2, E=32, R=4, bias_ratio=0.0, dev="cpu", seed=999, rank=0
    )
    assert not torch.equal(topk_r0, topk_other_seed)
