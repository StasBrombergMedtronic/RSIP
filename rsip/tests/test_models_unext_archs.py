import torch

from rsip.src.models.backbones.unext_archs import UNext_S, UNext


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

if __name__ == '__main__':
    test_unext_s_overfit()
    test_unext_overfit()
