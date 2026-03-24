import pytest
import torch

from rsip.src.utils.volumes.inference import (
    CenterCropSafeAvgMerger,
    GaussianMerger,
    MaskCoverSplitter,
    PatchInfererd,
    infer_patchwise,
)


def test_mask_cover_splitter_validates_shape_and_reports_padded_shape():
    mask = torch.zeros((1, 1, 5, 5, 5), dtype=torch.bool)
    splitter = MaskCoverSplitter(mask, patch_size=(4, 4, 4))
    inputs = torch.zeros((1, 1, 5, 5, 5))

    assert splitter.get_input_shape(inputs) == (5, 5, 5)
    assert splitter.get_padded_shape(inputs) == (11, 11, 11)

    with pytest.raises(ValueError, match="must equal the mask_shape"):
        splitter.get_input_shape(torch.zeros((1, 1, 4, 5, 5)))


def test_mask_cover_splitter_yields_patch_and_corner():
    mask = torch.zeros((1, 1, 5, 5, 5), dtype=torch.bool)
    mask[0, 0, 2, 2, 2] = True
    splitter = MaskCoverSplitter(mask, patch_size=(4, 4, 4))
    inputs = torch.arange(5 * 5 * 5, dtype=torch.float32).reshape(1, 1, 5, 5, 5)

    patches = list(splitter(inputs))

    assert len(patches) == 1
    patch, corner = patches[0]
    assert patch.shape == (1, 1, 4, 4, 4)
    assert corner == [3, 3, 3]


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


def test_center_crop_safe_avg_merger_handles_zero_counts_and_center_crop():
    merger = CenterCropSafeAvgMerger(
        merged_shape=(1, 1, 6, 6, 6),
        cropped_shape=(1, 1, 4, 4, 4),
        device="cpu",
    )
    values = torch.ones((1, 1, 4, 4, 4), dtype=torch.float32)

    merger.aggregate(values, (1, 1, 1))
    finalized = merger.finalize()

    assert finalized.shape == (1, 1, 4, 4, 4)
    assert torch.all(finalized >= 0)
    assert torch.all(finalized <= 1)


def test_patch_infererd_concatenates_keys_and_splits_for_network():
    inferer = PatchInfererd(
        keys=("image", "mask"),
        splitter=MaskCoverSplitter(torch.ones((1, 1, 4, 4, 4), dtype=torch.bool), patch_size=(4, 4, 4)),
        merger_cls=CenterCropSafeAvgMerger,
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


def test_infer_patchwise_supports_sliding_window_and_mask_cover_modes():
    inp = {
        "image": torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
        "mask": torch.ones((1, 1, 4, 4, 4), dtype=torch.float32),
    }

    def model(batch):
        return batch["image"] + 2 * batch["mask"]

    sliding = infer_patchwise(
        keys=("image", "mask"),
        model=model,
        inp=inp,
        patch_size=(4, 4, 4),
        use_sliding_window=True,
        mask_key="mask",
    )
    mask_cover = infer_patchwise(
        keys=("image", "mask"),
        model=model,
        inp=inp,
        patch_size=(4, 4, 4),
        use_sliding_window=False,
        mask_key="mask",
    )

    expected = 3 * torch.ones((1, 1, 4, 4, 4), dtype=torch.float32)
    assert torch.allclose(sliding, expected)
    assert torch.allclose(mask_cover, expected)
