import pytest
import torch
from monai.inferers import AvgMerger, SlidingWindowSplitter

from rsip.src.utils.volumes.inference import (
    GaussianMerger,
    PatchInfererd,
    infer_patchwise,
)


def test_gaussian_merger_aggregates_and_rejects_after_finalize():
    merger = GaussianMerger(
        merged_shape=(1, 1, 4, 4, 4),
        cropped_shape=(1, 1, 4, 4, 4),
        device="cpu",
        sigma=1.0,
    )
    values = torch.ones((1, 1, 4, 4, 4), dtype=torch.float32)

    merger.aggregate(values, (0, 0, 0))
    finalized = merger.finalize()

    assert finalized.shape == (1, 1, 4, 4, 4)
    assert torch.all(finalized >= 0)
    assert torch.all(finalized <= 1)

    with pytest.raises(ValueError, match="already finalized"):
        merger.aggregate(values, (0, 0, 0))


def test_patch_infererd_concatenates_keys_and_splits_for_network():
    inferer = PatchInfererd(
        keys=("image", "mask"),
        splitter=SlidingWindowSplitter((4, 4, 4), overlap=0.5, pad_value=-1000),
        merger_cls=AvgMerger,
        batch_size=1,
        postprocessing=lambda patch: patch.to("cpu"),
        device="cpu",
    )
    inp = {
        "image": torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
        "mask": 2 * torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    def network(batch):
        assert set(batch.keys()) == {"image", "mask"}
        return batch["image"] + batch["mask"]

    result = inferer(inp, network)

    assert result.shape == (1, 1, 4, 4, 4)
    assert torch.allclose(result, 3 * torch.ones_like(result))


def test_infer_patchwise_runs_sliding_window_inference():
    inp = {
        "image": torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
        "mask": torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    def model(batch):
        return batch["image"] + 2 * batch["mask"]

    result = infer_patchwise(
        keys=("image", "mask"),
        model=model,
        inp=inp,
        patch_size=(4, 4, 4),
    )

    expected = 3 * torch.ones((1, 1, 4, 4, 4), dtype=torch.float32)
    assert torch.allclose(result, expected)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('with_context', [False, True])
def test_cpu_patch_streaming_preserves_overlaps_padding_and_context(device, with_context):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    image = torch.arange(7 * 8 * 9, dtype=torch.float32).reshape(1, 1, 7, 8, 9) / 100
    kwargs = {}
    if with_context:
        kwargs = dict(context_patch_scale=(2., 2., 2.), context_key='context')
    def model(batch):
        assert batch['image'].device.type == device
        result = batch['image'].square()
        if with_context:
            assert batch['context'].device.type == device
            result = result + batch['context'] * .25
        return result
    reference = infer_patchwise(
        ['image'], model, {'image': image.to(device)}, (4, 4, 4),
        context_source=image.to(device) if with_context else None, **kwargs)
    streamed = infer_patchwise(
        ['image'], model, {'image': image}, (4, 4, 4), patch_device=device,
        context_source=image if with_context else None, **kwargs)
    assert reference.shape == streamed.shape == image.shape
    assert torch.equal(reference, streamed)
