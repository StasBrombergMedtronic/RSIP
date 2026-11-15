import pytest
import torch

from rsip.src.data import AFFINE, IMG, CONTEXT_IMG
from rsip.src.models import prediction as prediction_module
from rsip.src.models.prediction import (
    forward_and_discard_deep_supervision_heads,
    predict_on_preprocessed_sample,
)


class StaticLogitsModule(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = logits

    def forward(self, _batch):
        return self.logits.clone()


def _sample(shape=(2, 2, 2)):
    return {
        IMG: torch.zeros((1,) + shape, dtype=torch.float32),
        AFFINE: torch.eye(4, dtype=torch.float32),
    }


def test_predict_binary_mode_uses_sigmoid_and_threshold(monkeypatch):
    logits = torch.tensor(
        [[[[[-2.0, 2.0], [0.0, 0.1]], [[1.0, -1.0], [3.0, -3.0]]]]],
        dtype=torch.float32,
    )
    module = StaticLogitsModule(logits)

    def fake_infer_patchwise(keys, model, sample_for_infer, patch_size, **kwargs):
        assert keys == [IMG]
        assert sample_for_infer[IMG].shape == (1, 1, 2, 2, 2)
        assert patch_size == (2, 2, 2)
        return model(sample_for_infer)

    monkeypatch.setattr(prediction_module,
                        "infer_patchwise", fake_infer_patchwise)

    pred_indices, pred_probs = predict_on_preprocessed_sample(
        module,
        _sample(),
        device="cpu",
        patch_size=(2, 2, 2),
        min_blob_size_mmc=None,
        segmentation_weights=[1.0, 1.0],
        binary_mode=True,
    )

    expected_probs = torch.sigmoid(logits.squeeze(0))
    assert torch.allclose(pred_probs, expected_probs)
    assert torch.equal(pred_indices, (expected_probs > 0.5).to(torch.uint8))


def test_predict_multiclass_applies_small_object_cleanup(monkeypatch):
    logits = torch.zeros((1, 2, 2, 2, 2), dtype=torch.float32)
    logits[:, 1, 0, 0, 0] = 5.0
    module = StaticLogitsModule(logits)
    cleanup_calls = []

    monkeypatch.setattr(
        prediction_module,
        "infer_patchwise",
        lambda _keys, model, sample_for_infer, _patch_size, **_kwargs: model(
            sample_for_infer),
    )

    def fake_remove_small_objects(pred_indices, min_blob_size_mmc, *, by_measure, pixdim):
        cleanup_calls.append((pred_indices.clone(
        ), min_blob_size_mmc, by_measure, tuple(float(v) for v in pixdim)))
        return torch.full_like(pred_indices, 7)

    monkeypatch.setattr(prediction_module,
                        "remove_small_objects", fake_remove_small_objects)

    pred_indices, pred_probs = predict_on_preprocessed_sample(
        module,
        _sample(),
        device="cpu",
        patch_size=(2, 2, 2),
        min_blob_size_mmc=3.5,
        segmentation_weights=[1.0, 1.0],
        binary_mode=False,
    )

    assert pred_probs.shape == (2, 2, 2, 2)
    assert torch.equal(pred_indices, torch.full(
        (1, 2, 2, 2), 7, dtype=torch.uint8))
    assert len(cleanup_calls) == 1
    cleanup_indices, min_blob_size_mmc, by_measure, pixdim = cleanup_calls[0]
    assert cleanup_indices[0, 0, 0, 0].item() == 1
    assert min_blob_size_mmc == 3.5
    assert by_measure is True
    assert pixdim == pytest.approx((1.0, 1.0, 1.0))


def test_predict_can_return_auxiliary_outputs(monkeypatch):
    logits = torch.zeros((1, 4, 2, 2, 2), dtype=torch.float32)
    logits[:, 1, ...] = 2.0
    logits[:, 2, ...] = 4.0
    logits[:, 3, ...] = -7.0
    module = StaticLogitsModule(logits)

    monkeypatch.setattr(
        prediction_module,
        "infer_patchwise",
        lambda _keys, model, sample_for_infer, _patch_size, **_kwargs: model(
            sample_for_infer),
    )

    pred_indices, pred_probs, auxiliary_outputs = predict_on_preprocessed_sample(
        module,
        _sample(),
        device="cpu",
        patch_size=(2, 2, 2),
        min_blob_size_mmc=None,
        segmentation_weights=[1.0, 1.0],
        binary_mode=False,
        num_segmentation_channels=2,
        return_auxiliary_outputs=True,
    )

    assert pred_indices.shape == (1, 2, 2, 2)
    assert pred_probs.shape == (2, 2, 2, 2)
    assert torch.equal(auxiliary_outputs, logits.squeeze(0)[2:])


def test_forward_and_discard_deep_supervision_heads_keeps_main_head():
    logits = torch.stack(
        [
            torch.ones((1, 2, 3, 3, 3)),
            2 * torch.ones((1, 2, 3, 3, 3)),
        ],
        dim=1,
    )

    result = forward_and_discard_deep_supervision_heads(
        StaticLogitsModule(logits), {IMG: torch.empty(0)})

    assert result.shape == (1, 2, 3, 3, 3)
    assert torch.equal(result, logits[:, 0, ...])


@pytest.mark.parametrize('binary_mode', [False, True])
@pytest.mark.parametrize('chunk_depth', [1, 2, 10])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_chunked_indices_match_full_reduction_and_preserve_probabilities(monkeypatch, binary_mode, chunk_depth, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    channels = 1 if binary_mode else 3
    logits = torch.arange((channels + 1) * 3 * 4 * 5, dtype=torch.float32).reshape(
        1, channels + 1, 3, 4, 5).sin()
    logits[:, :, 0, 0, 0] = 0  # ties and exact sigmoid threshold
    monkeypatch.setattr(prediction_module, 'infer_patchwise', lambda *a, **kw: logits.clone())
    kwargs = dict(device=device, patch_size=(3, 4, 5), min_blob_size_mmc=None,
                  segmentation_weights=None if binary_mode else [1., .01, 5.],
                  binary_mode=binary_mode, num_segmentation_channels=channels,
                  return_auxiliary_outputs=True)
    reference = predict_on_preprocessed_sample(StaticLogitsModule(logits), _sample((3, 4, 5)),
                                             index_chunk_depth=None, **kwargs)
    candidate = predict_on_preprocessed_sample(StaticLogitsModule(logits), _sample((3, 4, 5)),
                                             index_chunk_depth=chunk_depth, **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(reference, candidate))
    default = predict_on_preprocessed_sample(StaticLogitsModule(logits), _sample((3, 4, 5)), **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(reference, default))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("binary_mode", [False, True])
@pytest.mark.parametrize("return_auxiliary_outputs", [False, True])
def test_predict_reuses_cpu_probabilities(
        monkeypatch, device, binary_mode, return_auxiliary_outputs):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to check the GPU index-selection path")
    channels = 1 if binary_mode else 2
    logits = torch.arange((channels + 1) * 8, dtype=torch.float32).reshape(
        1, channels + 1, 2, 2, 2) / 8 - 1
    monkeypatch.setattr(prediction_module, "infer_patchwise",
                        lambda *args, **kwargs: logits)
    owner = torch if binary_mode else torch.nn.functional
    name = "sigmoid" if binary_mode else "softmax"
    activation = getattr(owner, name)
    cpu_probs = []

    def capture_probs(*args, **kwargs):
        result = activation(*args, **kwargs)
        cpu_probs.append(result)
        return result

    monkeypatch.setattr(owner, name, capture_probs)
    result = predict_on_preprocessed_sample(
        StaticLogitsModule(logits), _sample(), device=device,
        patch_size=(2, 2, 2), min_blob_size_mmc=None,
        segmentation_weights=[1.0, 0.25] if not binary_mode else None,
        binary_mode=binary_mode, num_segmentation_channels=channels,
        return_auxiliary_outputs=return_auxiliary_outputs,
    )
    indices, probs = result[:2]
    assert probs is cpu_probs[0]
    assert all(value.device.type == "cpu" for value in result)
    expected = (probs > 0.5) if binary_mode else (
        probs * torch.tensor([1.0, 0.25]).reshape(2, 1, 1, 1)
    ).argmax(dim=0, keepdim=True)
    assert torch.equal(indices, expected.to(torch.uint8))
    if return_auxiliary_outputs:
        assert torch.equal(result[2], logits.squeeze(0)[channels:])
