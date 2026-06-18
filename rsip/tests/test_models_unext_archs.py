import torch
import pytest

from torch import nn

from rsip.src.models.backbones.unext_archs import OverlapPatchEmbed, UNext_S, UNext, shiftmlp


def tiny_overfit(model):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    model.train()

    x = torch.randn(2, 1, 32, 32, 32, device=dev)
    target = torch.randint(0, 2, (2, 32, 32, 32), device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(20):
        opt.zero_grad()
        y = model(x)
        loss = torch.nn.functional.cross_entropy(y, target)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]

def test_unext_s_overfit():
    tiny_overfit(UNext_S(num_classes=2, input_channels=1))

def test_unext_overfit():
    tiny_overfit(UNext(num_classes=2, input_channels=1))


def test_unext_helper_weight_init_and_embed_validation():
    mixer = shiftmlp(in_features=5, hidden_features=5, shift_size=5)
    norm = nn.LayerNorm(5)
    norm.bias.data.fill_(9.0)
    norm.weight.data.fill_(3.0)

    mixer._init_weights(norm)

    assert torch.equal(norm.bias, torch.zeros_like(norm.bias))
    assert torch.equal(norm.weight, torch.ones_like(norm.weight))

    embed = OverlapPatchEmbed(in_chans=1, embed_dim=4)
    linear = nn.Linear(2, 2)
    linear.bias.data.fill_(7.0)
    embed._init_weights(linear)

    assert torch.equal(linear.bias, torch.zeros_like(linear.bias))

    with pytest.raises(ValueError, match="embed_dim must be provided"):
        OverlapPatchEmbed()

if __name__ == '__main__':
    test_unext_s_overfit()
    test_unext_overfit()
