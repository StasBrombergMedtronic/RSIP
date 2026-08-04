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
