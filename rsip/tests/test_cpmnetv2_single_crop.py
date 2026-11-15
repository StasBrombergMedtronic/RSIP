"""Check single-crop CT preparation against the original resampling path."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rsip.src.config import Config
from rsip.src.data import AFFINE, IMG, TRUE_SEG_INDICES, normalize_orientation, normalize_spacing_for_inference
from rsip.src.modules import cpmnetv2_prediction as prediction
from rsip.src.modules.cpmnetv2_prediction import CPMNetV2Predictor, _normalize_lung_mask_spacing
from rsip.src.modules.typings import PipelineSample


@pytest.mark.parametrize('geometry', ['identity', 'anisotropic_flip', 'permuted_edge', 'empty', 'missing'])
def test_single_crop_matches_baseline_geometry_and_model_input(monkeypatch, geometry):
    payload = json.loads((Path(__file__).parents[1] / 'config/cpmnetv2.json').read_text())
    payload['data'].update(orientation='RAS', spacing=[1.0, 0.75, 0.9], patch_size=[16, 16, 16])
    payload['data']['preprocessor'][2].update(lung_margin_voxels=2, lung_dilation_iterations=2)
    payload['net']['net_kwargs']['first_stride'] = [1, 1, 1]
    payload['train']['instance_sampling'][2]['crop_grid_overlap'] = [0, 0, 0]
    payload['infer']['sliding_window'] = {'overlap_size': [0, 0, 0], 'batch_size': 1}
    cfg = Config(**payload)

    class FixedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._net = SimpleNamespace(has_segmentation_head=False, cls_activation='softmax')
            self.inputs = []

        def forward(self, image):
            self.inputs.append(image.clone())
            return {
                'Cls': image.new_tensor([-10., 10., -10.]).reshape(1, 3, 1, 1, 1),
                'Shape': image.new_ones((1, 3, 1, 1, 1)),
                'Offset': image.new_full((1, 3, 1, 1, 1), .5),
            }

    image = torch.linspace(-1200, 600, 40 * 44 * 48).reshape(1, 40, 44, 48)
    lung = torch.zeros_like(image, dtype=torch.bool)
    lung[:, 14:22, 17:25, 20:28] = True
    affine = torch.eye(4)
    if geometry == 'anisotropic_flip':
        affine[:3, :3] = torch.diag(torch.tensor([-1.7, -.8, 2.1]))
    elif geometry == 'permuted_edge':
        affine[:3, :3] = torch.tensor([[0., 0., -.8], [0., 1.7, 0.], [-2.1, 0., 0.]])
        lung.zero_()
        lung[:, :8, 17:25, 40:] = True
    elif geometry == 'empty':
        lung.zero_()
    elif geometry == 'missing':
        lung = None
    affine[:3, 3] = torch.tensor([123., -51., 27.])
    sample = PipelineSample(volumes={IMG: image}, affine=affine)
    mask_grids = []

    def capture_mask_grid(working, orientation):
        mask_grids.append((working[AFFINE].clone(), working[IMG].shape[-3:]))
        return normalize_orientation(working, orientation)

    monkeypatch.setattr(prediction, 'normalize_orientation', capture_mask_grid)
    model = FixedModel()
    debug = {}
    predictor = CPMNetV2Predictor('cpu')
    stage_log = Mock()
    timer = Mock()
    monkeypatch.setattr(predictor, '_log_stage', stage_log)
    monkeypatch.setattr(prediction, 'time', SimpleNamespace(perf_counter=timer))
    indices, roi, records, probabilities = predictor.predict(
        model, cfg, sample, model_name='test', preceding_lung_mask=lung,
        return_probabilities=True, debug_output=debug, debug_lung_mask=lung,
    )
    stage_log.assert_not_called()
    timer.assert_not_called()
    # Reconstruct the former CT preparation on the same coarse source grid.
    # The reference resamples CT before dilation/cropping, unlike production.
    coarse_affine, coarse_shape = mask_grids[0]
    offset = torch.linalg.solve(affine, coarse_affine)[:3, 3].round().long().tolist()
    slices = (slice(None), *(slice(start, start + size) for start, size in zip(offset, coarse_shape)))
    reference, _ = normalize_orientation({
        IMG: image[slices], AFFINE: coarse_affine,
        TRUE_SEG_INDICES: (lung if lung is not None and lung.any() else torch.ones_like(image))[slices],
    }, cfg.data.orientation)
    reference, _ = normalize_spacing_for_inference(reference, cfg.data.spacing)
    preprocessor = cfg.data.preprocessor[1]
    reference_roi = preprocessor.dilate_roi(reference[TRUE_SEG_INDICES].squeeze(0).numpy() > 0)
    reference_image, _, crop_slices = preprocessor.crop(
        reference[IMG].squeeze(0).numpy(), reference_roi, reference[AFFINE].numpy())
    expected = torch.from_numpy(preprocessor.preprocess(reference_image, reference_roi[crop_slices])).unsqueeze(0)
    starts = prediction._tile_starts(expected.shape[-3:], cfg.data.patch_size, cfg.infer.sliding_window.overlap_size)
    assert len(model.inputs) == len(starts)
    for actual, start in zip(model.inputs, starts):
        patch = prediction._crop_pad(expected, start, cfg.data.patch_size, preprocessor.pad_value)
        torch.testing.assert_close(actual, patch.unsqueeze(0), atol=1e-4, rtol=1e-4)
    assert indices.shape == roi.shape == image.shape
    assert probabilities.shape == (3, *image.shape[-3:])
    assert indices.any() and records
    assert debug['model_input_shape'] == tuple(expected.shape[-3:])


@pytest.mark.parametrize('spacing', [None, (1., 1., 1.), (1., .75, .9)])
def test_mask_spacing_preserves_discrete_and_continuous_inversion(spacing):
    image = torch.arange(8 * 9 * 10).reshape(1, 8, 9, 10).float()
    mask = image.remainder(3).eq(0)
    affine = torch.diag(torch.tensor([1.7, .8, 2.1, 1.]))
    affine[:3, 3] = torch.tensor([123., -51., 27.])
    sample = {IMG: image, TRUE_SEG_INDICES: mask, AFFINE: affine}
    before, invert_before = normalize_spacing_for_inference(sample, spacing)
    after, invert_after = _normalize_lung_mask_spacing(sample, spacing)
    torch.testing.assert_close(before[AFFINE], after[AFFINE])
    torch.testing.assert_close(before[TRUE_SEG_INDICES], after[TRUE_SEG_INDICES])
    values = torch.linspace(0, 1, after[IMG].numel()).reshape(after[IMG].shape)
    for key in (IMG, TRUE_SEG_INDICES):
        torch.testing.assert_close(
            invert_before(values, key=key), invert_after(values, key=key))
