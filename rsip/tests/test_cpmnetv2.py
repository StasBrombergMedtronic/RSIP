import json
from pathlib import Path
import random
from types import SimpleNamespace

import nibabel as nib
import nrrd
import numpy as np
import pytest
import torch
from scipy import ndimage
from monai.losses import DiceCELoss
from pydantic import ValidationError

from rsip.src.config import AdditionalInputConfig, Config
from rsip.src.data.cpmnetv2 import (
    _box_from_source_mask, box_from_mask, load_and_classify_instances, prepare_cpmnetv2_case,
)
from rsip.src.data.cpmnetv2_module import CPMCaseCropDataset, affine_augment_crop, crop_with_boxes
from rsip.src.data.instance_annotations import (
    CubeBoxTarget, InstanceAnnotation, InstanceMeasurements, NoduleOnlyClassifier, NrrdSegmentSource, OrderedRuleClassifier,
    TightBoxTarget,
)
from rsip.src.data.instance_sampling import RandomInstanceCropSampler
from rsip.src.data.prepared_cache import require_prepared_cache_kind, write_prepared_cache_manifest
from rsip.src.data import AFFINE, normalize_spacing
from rsip.src.data.keys import CONTEXT_IMG, DETECTION_BOXES, IMG, TRUE_SEG_INDICES, LOSS
from rsip.src.models.cpmnetv2 import (
    CPMDetectionLoss,
    CPMNetV2Backbone,
    CPMNetV2Module,
    DEEP_DETECTION_OUTPUTS,
    DEEP_SEGMENTATION_LOGITS,
    SEGMENTATION_LOGITS,
    decode_detections,
    gate_semantic_segmentation,
    nms_3d,
    rasterize_boxes,
    detection_boxes_mask,
)
from rsip.src.models.callbacks import SegmentationCallback
from rsip.src.modules.multi_model_prediction_merge import ModelOutputMerger
from rsip.src.modules.segmentation import SegmentationPipeline
from rsip.src.utils.pytorch.losses import MaskedDiceLoss
from rsip.src.modules.typings import DetectionRecord, PipelineSample
from rsip.src.modules.io import WriteResults
from rsip.src.modules.cpmnetv2_prediction import (
    CPMNetV2Predictor,
    _accumulate_semantic_logits,
    _lung_roi_overlay,
    _tile_starts,
)
from rsip.src.data import PRED_SEG_INDICES
from rsip.src.utils.schedulers import warmup_cosine


CONFIG_PATH = Path(__file__).parents[1] / 'config' / 'cpmnetv2.json'
JOINT_CONFIG_PATH = (
    Path(__file__).parents[1] / 'config' / 'cpmnetv2_nodule_detection_segmentation.json'
)
def test_spacing_inverter_uses_nearest_mode_for_discrete_segmentations():
    labelmap = torch.zeros((1, 3, 5, 5))
    labelmap[0, 1, 2, 2] = 2
    working, invert = normalize_spacing(
        {IMG: torch.zeros_like(labelmap), TRUE_SEG_INDICES: labelmap, AFFINE: torch.eye(4)},
        (1.0, 0.7, 0.7),
    )

    restored_probs = invert(working[TRUE_SEG_INDICES])
    restored_labels = invert(working[TRUE_SEG_INDICES], key=TRUE_SEG_INDICES)

    assert restored_probs[0, 1, 2, 2].item() == pytest.approx(1.4693878)
    assert restored_labels[0, 1, 2, 2].item() == 2


def test_cpm_config_is_compatible_and_ordered():
    cfg = Config.from_path(CONFIG_PATH)
    assert cfg.net.net_type == 'CPMNetV2'
    assert cfg.data.instance_annotations.classifier_object.num_classes == len(cfg.data.segmentation_fnames)
    payload = json.loads(CONFIG_PATH.read_text())
    def all_keys(value):
        if isinstance(value, dict):
            return set(value).union(*(all_keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(all_keys(item) for item in value))
        return set()
    assert 'cpmnetv2' not in all_keys(payload)
    assert Config(**cfg.model_dump()).model_dump() == cfg.model_dump()

    payload['net']['net_kwargs'].pop('reduce_largest_feature_map_rate')
    legacy_cfg = Config(**payload)
    assert legacy_cfg.net.net_kwargs['reduce_largest_feature_map_rate'] == 1.0

    payload = json.loads(CONFIG_PATH.read_text())
    payload['data']['instance_annotations']['classifier'][2]['classes'].pop()
    with pytest.raises(ValidationError, match='class count'):
        Config(**payload)


def test_joint_config_is_valid_and_uses_supplied_values():
    cfg = Config.from_path(JOINT_CONFIG_PATH)
    assert cfg.data.segmentation_fnames == ('nodule_seg.nii.gz',)
    assert isinstance(cfg.data.instance_annotations.classifier_object, NoduleOnlyClassifier)
    assert cfg.data.patch_size == (128, 128, 128)
    assert cfg.data.spacing == (1.0, 1.0, 1.0)
    assert cfg.net.net_kwargs['segmentation_head'] == {
        'channels': 32, 'num_blocks': 2,
    }
    assert cfg.infer.mask_refinement.box_expansion_factor == 1.25
    assert cfg.infer.detection.final_score_threshold == .2
    assert isinstance(cfg.train.losses[1][0], list)
    assert cfg.train.freeze_detection is False


def test_nodule_only_classifier_excludes_review_segments_without_configured_rules():
    classifier = NoduleOnlyClassifier()
    instance = lambda name: InstanceAnnotation(name, 'segment', np.ones((1, 1, 1), dtype=bool))
    measurements = InstanceMeasurements(1, 1, 1)

    assert classifier(instance('solid nodule'), measurements) == 0
    assert classifier(instance('Not  a  nodule maybe'), measurements) is None


def test_rule_name_and_size_bound_semantics():
    measurements = InstanceMeasurements(10.0, 5.0, 100.0)
    classifier = OrderedRuleClassifier(classes=[{'rules': [{
        'include_name_substrings': ['NODULE', 'solid'],
        'exclude_name_substrings': ['maybe'],
        'min_major_axis_mm': 10.0,
        'max_minor_axis_mm': 6.0,
        'min_volume_mm3': 100.0,
        'max_volume_mm3': 101.0,
    }]}])
    instance = lambda name: InstanceAnnotation(name, 'segment', np.ones((1, 1, 1), dtype=bool))
    assert classifier(instance('Solid pulmonary nodule'), measurements) == 0
    assert classifier(instance('Maybe solid pulmonary nodule'), measurements) is None
    assert classifier(instance('Solid pulmonary nodule'), InstanceMeasurements(10, 6, 100)) is None
    assert classifier(instance('Solid pulmonary nodule'), InstanceMeasurements(10, 5, 101)) is None


def test_ordered_rules_match_medtronic_exclusion_list():
    cfg = Config.from_path(CONFIG_PATH)
    classifier = cfg.data.instance_annotations.classifier_object
    measurements = InstanceMeasurements(1, 1, 1)
    nodule = classifier(InstanceAnnotation('solid nodule', '0', np.ones((1, 1, 1))), measurements)
    excluded = classifier(InstanceAnnotation('Not  a  nodule maybe', '1', np.ones((1, 1, 1))), measurements)
    assert (nodule, excluded) == (0, 1)


def test_tight_and_cube_boxes():
    mask = torch.zeros(8, 9, 10, dtype=torch.bool).numpy()
    mask[1:3, 2:6, 4:9] = True
    tight = box_from_mask(mask, box_target=TightBoxTarget(), class_index=0, class_name='lesion', source_segment_name='a')
    cube = box_from_mask(mask, box_target=CubeBoxTarget(), class_index=0, class_name='lesion', source_segment_name='a')
    assert tight.center_dhw == (1.5, 3.5, 6.0)
    assert tight.size_dhw == (2.0, 4.0, 5.0)
    assert cube.size_dhw == (5.0, 5.0, 5.0)


def test_detection_boxes_mask_covers_only_valid_box_regions():
    boxes = torch.tensor([[
        [3.0, 4.0, 5.0, 2.0, 4.0, 2.0, 0.0],
        [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    ]])

    mask = detection_boxes_mask(boxes, (8, 9, 10))

    assert mask.shape == (1, 1, 8, 9, 10)
    assert mask[:, :, 2:4, 2:6, 4:6].all()
    assert mask.sum().item() == 2 * 4 * 2


def test_lung_crop_updates_affine_without_masking_image_values():
    image = torch.arange(8 * 9 * 10).reshape(8, 9, 10).numpy()
    lung = torch.zeros(8, 9, 10, dtype=torch.bool).numpy()
    lung[2:5, 3:6, 4:7] = True
    affine = torch.eye(4).numpy()
    preprocessor = Config.from_path(CONFIG_PATH).data.preprocessor[1]
    preprocessor.lung_margin_voxels = 1
    cropped, cropped_affine, slices = preprocessor.crop(image, lung, affine)
    assert cropped.shape == (5, 5, 5)
    assert slices == (slice(1, 6), slice(2, 7), slice(3, 8))
    assert cropped_affine[:3, 3].tolist() == [1, 2, 3]
    assert cropped[0, 0, 0] == image[1, 2, 3]


def test_source_box_is_transformed_without_resampling_its_mask():
    mask = torch.zeros(8, 9, 10, dtype=torch.bool).numpy()
    mask[1:3, 2:6, 4:9] = True
    source_affine = torch.eye(4).numpy()
    target_affine = torch.eye(4).numpy()
    target_affine[:3, 3] = torch.tensor([1, 2, 3]).numpy()
    box = _box_from_source_mask(mask, source_affine, target_affine, box_target=TightBoxTarget(), class_index=0,
                                class_name='lesion', source_segment_name='a')
    assert box.center_dhw == (0.5, 1.5, 3.0)
    assert box.size_dhw == (2.0, 4.0, 5.0)


def test_matched_multicomponent_nrrd_is_kept(monkeypatch, tmp_path):
    data = torch.zeros(2, 8, 8, 8, dtype=torch.uint8).numpy()
    data[0, 1, 1, 1] = 1
    data[0, 6, 6, 6] = 1
    data[1, 2, 2, 2] = 1
    header = {
        'kinds': ['list', 'domain', 'domain', 'domain'],
        'Segment0_Name': 'lesion split', 'Segment0_LabelValue': 1, 'Segment0_Layer': 0,
        'Segment1_Name': 'unrelated', 'Segment1_LabelValue': 1, 'Segment1_Layer': 1,
    }
    monkeypatch.setattr('rsip.src.data.instance_annotations.read_nrrd', lambda _path: (data, header))
    monkeypatch.setattr('rsip.src.data.instance_annotations.nrrd_affine_to_ras', lambda _header: torch.eye(4).numpy())
    cfg = Config.from_path(CONFIG_PATH)
    matched, _, report = load_and_classify_instances(
        tmp_path / 'instances.nrrd', cfg.data.instance_annotations, len(cfg.data.segmentation_fnames))
    assert len(matched) == 2
    assert report.unmatched_segments == []

    cfg.data.instance_annotations.source_object.multi_component_policy = 'reject'
    with pytest.raises(ValueError, match='26-connected components'):
        load_and_classify_instances(
            tmp_path / 'instances.nrrd', cfg.data.instance_annotations, len(cfg.data.segmentation_fnames))


def test_invalid_classifier_index_rejects_the_affected_case(tmp_path):
    instance = InstanceAnnotation('bad class', '0', np.ones((2, 2, 2), dtype=bool))
    annotations = SimpleNamespace(
        source_object=SimpleNamespace(load=lambda _path: ([instance], np.eye(4))),
        classifier_object=lambda _instance, _measurements: 2,
    )
    with pytest.raises(ValueError, match=r'expected \[0, 1\]'):
        load_and_classify_instances(tmp_path / 'instances.nrrd', annotations, 2)


def test_preparation_needs_only_declared_raw_sources(tmp_path):
    affine = np.eye(4)
    ct = np.linspace(-1200, 600, 16 ** 3, dtype=np.float32).reshape(16, 16, 16)
    lung = np.zeros_like(ct, dtype=np.uint8)
    lung[2:14, 2:14, 2:14] = 1
    nib.save(nib.Nifti1Image(ct, affine), tmp_path / 'CT.nii.gz')
    nib.save(nib.Nifti1Image(lung, affine), tmp_path / 'lung_tissue_seg.nii.gz')
    segments = np.zeros((1, 16, 16, 16), dtype=np.uint8)
    segments[0, 6:9, 7:10, 8:11] = 1
    directions = np.array([
        [np.nan, np.nan, np.nan], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0],
    ])
    nrrd.write(str(tmp_path / 'lesions_overlap.seg.nrrd'), segments, {
        'space': 'right-anterior-superior',
        'space directions': directions,
        'space origin': [0.0, 0.0, 0.0],
        'kinds': ['list', 'domain', 'domain', 'domain'],
        'Segment0_Name': 'solid nodule',
        'Segment0_LabelValue': 1,
        'Segment0_Layer': 0,
    })
    cfg = Config.from_path(CONFIG_PATH)
    destinations = {
        IMG: tmp_path / 'image.npy',
        CONTEXT_IMG: tmp_path / 'context-image.npy',
        TRUE_SEG_INDICES: tmp_path / 'class-map.npy',
        DETECTION_BOXES: tmp_path / 'boxes.json',
    }
    assert prepare_cpmnetv2_case(
        tmp_path / 'CT.nii.gz', tmp_path / 'lesions_overlap.seg.nrrd',
        tmp_path / 'lung_tissue_seg.nii.gz', destinations,
        instance_annotations=cfg.data.instance_annotations,
        preprocessor=cfg.data.preprocessor[1],
        segmentation_fnames=cfg.data.segmentation_fnames,
        spacing=(1, 1, 1), orientation='RAS', context_patch_scale=(2, 2, 2),
    )
    assert np.load(destinations[IMG]).dtype == np.float32
    assert np.load(destinations[CONTEXT_IMG]).shape == (8, 8, 8)
    assert np.load(destinations[TRUE_SEG_INDICES]).max() == 1
    assert json.loads(destinations[DETECTION_BOXES].read_text())['boxes'][0]['size_dhw'] == [3.0] * 3


def test_segmentation_pipeline_reorients_gt_lung_fallback_and_verifies_target_grid(tmp_path):
    target = np.zeros((2, 3, 4), dtype=np.uint8)
    target[0, 1, 2] = 1
    target[1, 2, 3] = 1
    # Source voxel coordinates (i, j, k) map to target coordinates (k, j, i).
    source = target.transpose(2, 1, 0)
    source_affine = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    nib.save(nib.Nifti1Image(source, source_affine), tmp_path / 'lung_tissue_seg.nii.gz')
    (tmp_path / 'CT.nii.gz').touch()
    cfg = SimpleNamespace(data=SimpleNamespace(
        preprocessor=(None, SimpleNamespace(lung_mask_filename='lung_tissue_seg.nii.gz'))))
    sample = PipelineSample(
        volumes={IMG: torch.zeros((1, *target.shape))},
        affine=torch.eye(4),
        attributes={'_source_image_filename': str(tmp_path / 'CT.nii.gz')},
    )

    roi = SegmentationPipeline(
        0, filter_with_lung_tissue_gt_fallback=True,
    )._load_verified_gt_lung_filter(
        sample, {IMG: sample.volumes[IMG], AFFINE: sample.affine}, cfg)

    assert roi is not None
    assert tuple(roi.shape) == (1, *target.shape)
    expected = ndimage.binary_dilation(
        target > 0, structure=np.ones((9, 9, 9), dtype=bool))
    assert torch.equal(roi, torch.from_numpy(expected).unsqueeze(0))


def test_single_layer_nrrd_fast_path_matches_independent_mask_fallback(tmp_path):
    affine = np.eye(4)
    ct = np.linspace(-1200, 600, 16 ** 3, dtype=np.float32).reshape(16, 16, 16)
    lung = np.ones_like(ct, dtype=np.uint8)
    nib.save(nib.Nifti1Image(ct, affine), tmp_path / 'CT.nii.gz')
    nib.save(nib.Nifti1Image(lung, affine), tmp_path / 'lung_tissue_seg.nii.gz')
    labels = np.zeros((16, 16, 16), dtype=np.uint16)
    labels[2:5, 3:7, 4:9] = 1
    labels[8:12, 6:10, 5:8] = 2
    nrrd.write(str(tmp_path / 'lesions_overlap.seg.nrrd'), labels, {
        'space': 'right-anterior-superior',
        'space directions': np.eye(3),
        'space origin': [0.0, 0.0, 0.0],
        'kinds': ['domain', 'domain', 'domain'],
        'Segment0_Name': 'solid nodule', 'Segment0_LabelValue': 1, 'Segment0_Layer': 0,
        'Segment1_Name': 'not a nodule', 'Segment1_LabelValue': 2, 'Segment1_Layer': 0,
    })
    cfg = Config.from_path(CONFIG_PATH)
    fast_destinations = {
        IMG: tmp_path / 'fast-image.npy',
        TRUE_SEG_INDICES: tmp_path / 'fast-class-map.npy',
        DETECTION_BOXES: tmp_path / 'fast-boxes.json',
    }
    fallback_destinations = {
        IMG: tmp_path / 'fallback-image.npy',
        TRUE_SEG_INDICES: tmp_path / 'fallback-class-map.npy',
        DETECTION_BOXES: tmp_path / 'fallback-boxes.json',
    }
    assert prepare_cpmnetv2_case(
        tmp_path / 'CT.nii.gz', tmp_path / 'lesions_overlap.seg.nrrd',
        tmp_path / 'lung_tissue_seg.nii.gz', fast_destinations,
        instance_annotations=cfg.data.instance_annotations,
        preprocessor=cfg.data.preprocessor[1],
        segmentation_fnames=cfg.data.segmentation_fnames,
        spacing=(1, 1, 1), orientation='RAS',
    )
    fallback_annotations = SimpleNamespace(
        source_object=SimpleNamespace(load=NrrdSegmentSource('lesions_overlap.seg.nrrd').load),
        classifier_object=cfg.data.instance_annotations.classifier_object,
        box_target_object=cfg.data.instance_annotations.box_target_object,
    )
    assert prepare_cpmnetv2_case(
        tmp_path / 'CT.nii.gz', tmp_path / 'lesions_overlap.seg.nrrd',
        tmp_path / 'lung_tissue_seg.nii.gz', fallback_destinations,
        instance_annotations=fallback_annotations,
        preprocessor=cfg.data.preprocessor[1],
        segmentation_fnames=cfg.data.segmentation_fnames,
        spacing=(1, 1, 1), orientation='RAS',
    )
    assert np.array_equal(np.load(fast_destinations[IMG]), np.load(fallback_destinations[IMG]))
    assert np.array_equal(np.load(fast_destinations[TRUE_SEG_INDICES]), np.load(fallback_destinations[TRUE_SEG_INDICES]))
    assert json.loads(fast_destinations[DETECTION_BOXES].read_text()) == json.loads(fallback_destinations[DETECTION_BOXES].read_text())


def test_crop_translates_boxes_and_preserves_original_mask():
    image = torch.arange(10 * 10 * 10).reshape(1, 10, 10, 10).float()
    segmentation = torch.zeros_like(image).long()
    segmentation[:, 4:6, 4:6, 4:6] = 1
    boxes = torch.tensor([[5.0, 5.0, 5.0, 2.0, 2.0, 2.0, 0.0]])
    cropped_image, cropped_seg, cropped_boxes = crop_with_boxes(
        image, segmentation, boxes, start=(2, 3, 4), patch_size=(6, 6, 6))
    assert cropped_image.shape == (1, 6, 6, 6)
    assert cropped_seg.sum() == 8
    assert cropped_boxes[0, :3].tolist() == [3.0, 2.0, 1.0]


def test_affine_crop_preserves_fractional_sampling_center():
    image = torch.zeros(1, 8, 8, 8)
    segmentation = torch.zeros_like(image).long()
    boxes = torch.tensor([[3.5, 3.5, 3.5, 3.0, 3.0, 3.0, 0.0]])
    _, _, transformed = affine_augment_crop(
        image, segmentation, boxes, (0, 0, 0), (1, 1, 1), source_center=(3.5, 3.5, 3.5))
    assert transformed[0, :3].tolist() == [4.0, 4.0, 4.0]


def test_online_crops_load_memory_mapped_npy_case_cache(tmp_path):
    image_path, segmentation_path, boxes_path = (tmp_path / 'img.npy', tmp_path / 'true-seg.npy', tmp_path / 'boxes.json')
    np.save(image_path, np.zeros((8, 8, 8), dtype=np.float32))
    np.save(segmentation_path, np.ones((8, 8, 8), dtype=np.uint16))
    boxes_path.write_text(json.dumps({'boxes': [{'center_dhw': [4, 4, 4], 'size_dhw': [2, 2, 2], 'class_index': 0}]}))
    sampler = RandomInstanceCropSampler(
        samples_per_case=1, positive_fraction=1.0,
        crop_grid_overlap=(1, 1, 1), center_jitter_voxels=(0, 0, 0))
    dataset = CPMCaseCropDataset(
        [{IMG: str(image_path), TRUE_SEG_INDICES: str(segmentation_path), DETECTION_BOXES: str(boxes_path)}],
        patch_size=(4, 4, 4), sampler=sampler, image_pad_value=-1, training=False)
    sample = dataset[0]
    assert sample[IMG].shape == (1, 1, 4, 4, 4)
    assert sample[TRUE_SEG_INDICES].dtype == torch.long


def test_multiclass_heads_empty_loss_decode_and_nms():
    network = CPMNetV2Backbone(
        num_classes=2, n_blocks=(1, 1, 1, 1), n_filters=(8, 16, 24, 32), stem_filters=8,
        norm_type='groupnorm', head_norm='groupnorm')
    image = torch.randn(2, 1, 16, 32, 32)
    output = network(image)
    assert output['Cls'].shape[:2] == (2, 2)

    annotations = torch.full((2, 1, 7), -1.0)
    loss = CPMDetectionLoss(
        positive_anchor_topk=3,
        component_weights={'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1})
    loss.bind(input_size=(16, 32, 32), num_classes=2, cls_activation='sigmoid', spacing=(1, 1, 1))
    losses = loss(output, annotations)
    assert all(torch.isfinite(value) for value in losses.values())
    assert losses['shape'] == 0

    output['Cls'].data.fill_(-20)
    output['Cls'].data[0, 1, 0, 0, 0] = 20
    decoded = decode_detections(output, (16, 32, 32), cls_activation='sigmoid',
                                score_threshold=.5, top_k=10, nms_threshold=.1, keep_per_class=5)
    assert decoded[0][0, 0] == 1
    indices, probs = rasterize_boxes(decoded, (16, 32, 32), 2)
    assert indices.max() == 2
    assert probs.shape == (2, 3, 16, 32, 32)

    boxes = torch.tensor([[5., 5., 5., 4., 4., 4.], [5., 5., 5., 4., 4., 4.]])
    assert nms_3d(boxes, torch.tensor([.9, .8]), .1, 10).tolist() == [0]


def test_optional_dense_head_preserves_detection_only_state_and_output_shape():
    kwargs = dict(
        num_classes=2, n_blocks=(1, 1, 1, 1), n_filters=(8, 16, 24, 32),
        stem_filters=8, norm_type='groupnorm', head_norm='groupnorm',
        first_stride=(1, 2, 2),
    )
    detection_only = CPMNetV2Backbone(**kwargs)
    joint = CPMNetV2Backbone(
        **kwargs, segmentation_head={'channels': 8, 'num_blocks': 1})
    image = torch.randn(1, 1, 16, 32, 32)

    detection_output = detection_only(image)
    joint_output = joint(image)

    assert SEGMENTATION_LOGITS not in detection_output
    assert joint_output[SEGMENTATION_LOGITS].shape == (1, 3, 16, 32, 32)
    assert isinstance(joint.segmentation_head.up[0], torch.nn.ConvTranspose3d)
    assert not any(
        key.startswith('segmentation_head.')
        for key in detection_only.state_dict()
    )
    reloaded_detection_only = CPMNetV2Backbone(**kwargs)
    reloaded_detection_only.load_state_dict(detection_only.state_dict(), strict=True)


def test_cpm_detection_downsample_rate_controls_output_resolution():
    kwargs = dict(
        num_classes=1, n_blocks=(1, 1, 1, 1), n_filters=(8, 16, 24, 32),
        stem_filters=8, norm_type='groupnorm', head_norm='groupnorm',
    )
    image = torch.randn(1, 1, 32, 32, 32)
    low_resolution = CPMNetV2Backbone(**kwargs, downsample_rate=4)(image)
    half_resolution = CPMNetV2Backbone(**kwargs, downsample_rate=2)(image)
    full_resolution = CPMNetV2Backbone(**kwargs, downsample_rate=1)(image)
    assert low_resolution['Cls'].shape[-3:] == (8, 8, 8)
    assert half_resolution['Cls'].shape[-3:] == (16, 16, 16)
    assert full_resolution['Cls'].shape[-3:] == image.shape[-3:]


def test_cpm_rate_one_reduces_only_the_largest_detection_feature_map():
    kwargs = dict(
        num_classes=1, n_blocks=(1, 1, 1, 1), n_filters=(8, 16, 24, 32),
        stem_filters=8, norm_type='groupnorm', head_norm='groupnorm',
        downsample_rate=1,
    )
    reduced = CPMNetV2Backbone(
        **kwargs, reduce_largest_feature_map_rate=0.5)
    legacy_width = CPMNetV2Backbone(
        **kwargs, reduce_largest_feature_map_rate=1.0)

    assert reduced.detection_up0[0].out_channels == 4
    assert reduced.head.cls[0][0].in_channels == 4
    assert legacy_width.detection_up0[0].out_channels == 8
    assert legacy_width.head.cls[0][0].in_channels == 8


def test_reduced_rate_one_segmentation_head_starts_from_d0():
    kwargs = dict(
        num_classes=1, n_blocks=(1, 1, 1, 1), n_filters=(8, 16, 24, 32),
        stem_filters=8, norm_type='groupnorm', head_norm='groupnorm',
        downsample_rate=1, segmentation_head={'channels': 4, 'num_blocks': 1},
    )
    reduced = CPMNetV2Backbone(
        **kwargs, reduce_largest_feature_map_rate=0.5)
    legacy_width = CPMNetV2Backbone(
        **kwargs, reduce_largest_feature_map_rate=1.0)

    assert reduced._segmentation_from_d0 is True
    assert reduced.segmentation_head.project[0].in_channels == 4
    assert reduced(torch.randn(1, 1, 32, 32, 32))[SEGMENTATION_LOGITS].shape == (1, 2, 32, 32, 32)
    assert legacy_width._segmentation_from_d0 is False
    assert isinstance(legacy_width.segmentation_head.up[0], torch.nn.ConvTranspose3d)


def test_cpm_rate_one_full_width_checkpoint_loads_from_config(tmp_path):
    net_kwargs = {
        'n_blocks': (1, 1, 1, 1), 'n_filters': (8, 16, 24, 32),
        'stem_filters': 8, 'first_stride': (1, 2, 2), 'downsample_rate': 1,
        'reduce_largest_feature_map_rate': 1.0,
    }
    module = CPMNetV2Module(
        lr=1e-4, weight_decay=0, num_classes=1, patch_size=(16, 32, 32),
        spacing=(1, 1, 1), net_kwargs=net_kwargs,
        infer_kwargs={
            'candidate_score_threshold': .1, 'candidate_top_k': 10,
            'candidate_nms_iou_threshold': .1, 'candidate_keep_per_class': 5,
            'final_score_threshold': .9, 'final_nms_iou_threshold': .1,
            'final_top_k_per_class': 5,
        },
        losses=[(1.0, CPMDetectionLoss(
            positive_anchor_topk=1,
            component_weights={'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1},
        ))],
    )
    legacy_hparams = dict(module.hparams)
    legacy_hparams['net_kwargs'] = dict(legacy_hparams['net_kwargs'])
    legacy_hparams['net_kwargs'].pop('reduce_largest_feature_map_rate')
    checkpoint_path = tmp_path / 'legacy-rate-one.ckpt'
    torch.save({
        'state_dict': module.state_dict(),
        'hyper_parameters': legacy_hparams,
        'pytorch-lightning_version': '2.0.0',
    }, checkpoint_path)

    reloaded = CPMNetV2Module.load_from_checkpoint(
        checkpoint_path, map_location='cpu')

    assert reloaded._net.reduce_largest_feature_map_rate == 1.0
    assert reloaded._net.detection_up0[0].out_channels == 8


def test_semantic_gating_emits_masks_not_filled_boxes_and_reports_survival():
    logits = torch.full((1, 3, 10, 10, 10), -6.0)
    logits[:, 0] = 2.0
    logits[:, 1, 4:6, 4:6, 4:6] = 8.0
    retained = torch.tensor([
        [0.0, .95, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0],
        [1.0, .90, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    ])

    indices, probabilities, survival = gate_semantic_segmentation(
        [retained], logits, box_expansion_factor=1.25)

    assert survival == [[True, False]]
    assert indices.eq(1).sum().item() == 8
    assert indices.ne(0).sum().item() < 6 ** 3
    assert probabilities[0, 0, 0, 0, 0] == 1
    assert probabilities[0, 1, 4, 4, 4] > probabilities[0, 0, 4, 4, 4]


def test_semantic_gating_unions_overlapping_proposals_without_changing_mask():
    logits = torch.full((1, 2, 10, 10, 10), -6.0)
    logits[:, 0] = 2.0
    logits[:, 1, 4:6, 4:6, 4:6] = 8.0
    overlapping = torch.tensor([
        [0.0, .95, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0],
        [0.0, .90, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0],
    ])

    indices, _, survival = gate_semantic_segmentation(
        [overlapping], logits, box_expansion_factor=1.0)

    assert survival == [[True, True]]
    assert indices.eq(1).sum().item() == 8


def test_semantic_gating_weighted_classes_overlaps_and_gradients():
    logits = torch.zeros((1, 3, 4, 4, 4), requires_grad=True)
    with torch.no_grad():
        logits[0, 1, :2] = 2.0
        logits[0, 2, 2:] = 2.0
    detections = torch.tensor([
        [0., .9, 2., 2., 2., 4., 4., 4.],
        [1., .8, 2., 2., 2., 4., 4., 4.],
        [0., .7, 20., 20., 20., 1., 1., 1.],
    ])
    weights = (1.0, 0.5, 1.0)
    indices, probabilities, survival = gate_semantic_segmentation(
        [detections], logits, box_expansion_factor=1.0, segmentation_weights=weights)
    expected_probabilities = torch.softmax(logits, dim=1)
    expected_indices = (expected_probabilities * torch.tensor(weights).view(1, 3, 1, 1, 1)).argmax(dim=1)
    assert torch.equal(indices[:, 0], expected_indices)
    torch.testing.assert_close(probabilities, expected_probabilities)
    assert survival == [[True, True, False]]
    probabilities[:, 1].sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_splitcomb_semantic_merge_excludes_high_end_padding():
    accumulator = torch.zeros(3, 5, 5, 5)
    counts = torch.zeros(1, 5, 5, 5)
    patch = torch.ones(3, 4, 4, 4)
    _accumulate_semantic_logits(accumulator, counts, patch, (3, 3, 3))
    assert counts.sum().item() == 8
    assert accumulator.sum().item() == 24
    assert counts[:, 3:5, 3:5, 3:5].eq(1).all()

    second = torch.full((3, 4, 4, 4), 3.0)
    _accumulate_semantic_logits(accumulator, counts, second, (1, 1, 1))
    merged = accumulator / counts.clamp_min(1)
    assert merged[:, 3, 3, 3].eq(2).all()
    assert merged[:, 1, 1, 1].eq(3).all()


def test_lung_roi_overlay_uses_model_input_geometry_and_marks_boundary():
    image = np.zeros((5, 9, 11), dtype=np.float32)
    roi = np.zeros_like(image, dtype=bool)
    roi[3, 2:7, 3:9] = True

    overlay = _lung_roi_overlay(image, roi)

    # The largest ROI slice is used, and its boundary is red in the same
    # post-crop model-input geometry as the supplied image.
    assert overlay.shape == (9, 11, 3)
    assert overlay.dtype == np.uint8
    assert np.any(np.all(overlay == [255, 0, 0], axis=-1))


def test_predictor_with_nonempty_lung_mask_restores_original_geometry():
    payload = json.loads(CONFIG_PATH.read_text())
    payload['data'].update({
        'orientation': 'RAS', 'spacing': [1.0, 1.0, 1.0], 'patch_size': [8, 8, 8],
    })
    payload['data']['preprocessor'][2].update({
        'lung_margin_voxels': 0, 'lung_dilation_iterations': 0,
    })
    payload['net']['net_kwargs']['first_stride'] = [1, 1, 1]
    payload['train']['instance_sampling'][2]['crop_grid_overlap'] = [2, 2, 2]
    payload['infer']['sliding_window'] = {'overlap_size': [0, 0, 0], 'batch_size': 1}
    cfg = Config(**payload)

    class FixedDetectionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._net = SimpleNamespace(has_segmentation_head=False, cls_activation='softmax')
            self.inputs = []

        def forward(self, image):
            self.inputs.append(image.clone())
            # One confident class-0 box, centered in the patch with size 2.
            return {
                'Cls': image.new_tensor([-10.0, 10.0, -10.0]).reshape(1, 3, 1, 1, 1),
                'Shape': image.new_ones((1, 3, 1, 1, 1)),
                'Offset': image.new_full((1, 3, 1, 1, 1), 0.5),
            }

    image = torch.full((1, 80, 84, 88), -1200.0)
    lung = torch.zeros_like(image, dtype=torch.bool)
    lung[:, 36:44, 38:46, 40:48] = True
    image[lung] = 600.0
    affine = torch.eye(4)
    affine[:3, 3] = torch.tensor([10.0, 20.0, 30.0])
    sample = PipelineSample(volumes={IMG: image}, affine=affine)
    model = FixedDetectionModel()

    # The lung is far enough from every edge to exercise both the early
    # scan crop (30 mm margin) and the preprocessor's tighter lung crop.
    indices, roi, records, probabilities = CPMNetV2Predictor('cpu').predict(
        model, cfg, sample, model_name='cpm', preceding_lung_mask=lung,
        return_probabilities=True,
    )

    assert len(model.inputs) == 1
    torch.testing.assert_close(model.inputs[0], torch.ones(1, 1, 8, 8, 8))
    assert torch.equal(roi, lung)
    expected_indices = torch.zeros_like(image, dtype=torch.long)
    expected_indices[:, 39:41, 41:43, 43:45] = 1
    assert torch.equal(indices, expected_indices)
    expected_probabilities = torch.zeros((3, *image.shape[-3:]))
    expected_probabilities[0] = lung[0].float() - expected_indices[0].float()
    expected_probabilities[1] = expected_indices[0].float()
    torch.testing.assert_close(probabilities, expected_probabilities)
    assert len(records) == 1
    record = records[0]
    assert record.original_voxel_min == pytest.approx([39, 41, 43])
    assert record.original_voxel_max == pytest.approx([41, 43, 45])
    assert record.ras_mm_min == pytest.approx([49, 61, 73])
    assert record.ras_mm_max == pytest.approx([51, 63, 75])
    assert record.survived_final_postprocessing


def test_joint_predictor_keeps_mask_rejected_boxes_in_detection_records(tmp_path):
    payload = json.loads(JOINT_CONFIG_PATH.read_text())
    payload['data']['orientation'] = 'RAS'
    payload['data']['spacing'] = [1.0, 1.0, 1.0]
    payload['data']['patch_size'] = [16, 32, 32]
    payload['net']['net_kwargs'].update({
        'n_blocks': [1, 1, 1, 1],
        'n_filters': [8, 16, 24, 32],
        'stem_filters': 8,
        'first_stride': [1, 2, 2],
        'se': False,
        'segmentation_head': {'channels': 8, 'num_blocks': 1},
    })
    payload['train']['instance_sampling'][2]['crop_grid_overlap'] = [4, 8, 8]
    payload['infer']['sliding_window'] = {
        'overlap_size': [4, 8, 8], 'batch_size': 1,
    }
    payload['infer']['detection'].update({
        'candidate_score_threshold': 0.0,
        'candidate_top_k': 1,
        'candidate_keep_per_class': 1,
        'final_score_threshold': 0.0,
        'final_top_k_per_class': 1,
    })
    cfg = Config(**payload)
    module = CPMNetV2Module(
        lr=1e-4,
        weight_decay=0,
        num_classes=len(cfg.data.segmentation_fnames),
        patch_size=cfg.data.patch_size,
        spacing=cfg.data.spacing,
        net_kwargs=cfg.net.net_kwargs,
        infer_kwargs=cfg.infer.detection.model_dump(),
        mask_refinement_kwargs=cfg.infer.mask_refinement.model_dump(),
        # The prediction config intentionally leaves additional_input_channels
        # empty. A previously trained model must still construct its saved MIP
        # channel before inference.
        additional_input_channels=(AdditionalInputConfig(
            builder_module='rsip.src.models.additional_input_channels',
            builder_name='build_ct_mip_channel',
            builder_kwargs={'mip_dimensions': (2,), 'mip_kernel_size': 3},
        ),),
    )
    # Prediction commonly receives a checkpoint plus a config that has since
    # had MIP disabled. The checkpoint hparams must retain MIP construction.
    checkpoint_path = tmp_path / 'last-model.ckpt'
    torch.save({
        'state_dict': module.state_dict(),
        'hyper_parameters': module.hparams,
        'pytorch-lightning_version': '2.0.0',
    }, checkpoint_path)
    module = CPMNetV2Module.load_from_checkpoint(
        checkpoint_path, map_location='cpu', weights_only=False)

    sample = PipelineSample(
        volumes={IMG: torch.zeros(1, 12, 20, 20)},
        affine=torch.eye(4),
    )

    indices, roi, records = CPMNetV2Predictor('cpu').predict(
        module, cfg, sample, model_name='joint-cpm', preceding_lung_mask=None)

    assert indices.shape == (1, 12, 20, 20)
    assert module._net.stem[0][0].in_channels == 2
    assert roi.all()
    assert not indices.any()
    assert records
    assert all(not record.survived_final_postprocessing for record in records)


def test_joint_module_loss_and_gradients_use_final_gated_segmentation():
    detection_loss = CPMDetectionLoss(
        positive_anchor_topk=1,
        component_weights={
            'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1,
        },
    )
    module = CPMNetV2Module(
        lr=1e-4,
        weight_decay=0,
        num_classes=2,
        patch_size=(16, 32, 32),
        spacing=(1, 1, 1),
        net_kwargs={
            'n_blocks': (1, 1, 1, 1),
            'n_filters': (8, 16, 24, 32),
            'stem_filters': 8,
            'first_stride': (1, 2, 2),
            'segmentation_head': {'channels': 8, 'num_blocks': 1},
        },
        infer_kwargs={
            'candidate_score_threshold': .1,
            'candidate_top_k': 10,
            'candidate_nms_iou_threshold': .1,
            'candidate_keep_per_class': 5,
            'final_score_threshold': .9,
            'final_nms_iou_threshold': .1,
            'final_top_k_per_class': 5,
        },
        mask_refinement_kwargs={'box_expansion_factor': 1.25},
        losses=[
            (1.0, detection_loss),
            ([1.0, 1.0, 1.0], DiceCELoss(
                include_background=False, softmax=True)),
            ([0.0, 1.0, 0.0], MaskedDiceLoss(
                target_channels=[1], softmax=True,
                mask_key='detection-box-mask')),
        ],
    )
    true_seg = torch.zeros(1, 1, 16, 32, 32, dtype=torch.long)
    true_seg[:, :, 6:10, 12:18, 12:18] = 1
    batch = {
        IMG: torch.randn(1, 1, 16, 32, 32),
        TRUE_SEG_INDICES: true_seg,
        DETECTION_BOXES: torch.tensor(
            [[[8.0, 15.0, 15.0, 4.0, 6.0, 6.0, 0.0]]]),
    }

    output = module._step(batch, 'train')
    output['loss'].backward()

    assert torch.isfinite(output['loss'])
    assert 'segmentation-loss' in output
    assert output[PRED_SEG_INDICES].shape == true_seg.shape
    assert not any(key.startswith('raw-') or key.startswith('box-') for key in output)
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in module._net.stem.parameters()
    )
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in module._net.head.parameters()
    )
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in module._net.segmentation_head.parameters()
    )


@pytest.mark.parametrize('use_mip', [False, True])
def test_cpmnetv2_training_accepts_ct_with_and_without_mip_input(use_mip):
    mip_inputs = ()
    if use_mip:
        mip_inputs = (AdditionalInputConfig(
            builder_module='rsip.src.models.additional_input_channels',
            builder_name='build_ct_mip_channel',
            builder_kwargs={'mip_dimensions': (0, 2), 'mip_kernel_size': 3},
        ),)
    module = CPMNetV2Module(
        lr=1e-4,
        weight_decay=0,
        num_classes=1,
        patch_size=(16, 32, 32),
        spacing=(1, 1, 1),
        net_kwargs={
            'n_blocks': (1, 1, 1, 1),
            'n_filters': (8, 16, 24, 32),
            'stem_filters': 8,
            'first_stride': (1, 2, 2),
        },
        infer_kwargs={
            'candidate_score_threshold': .1, 'candidate_top_k': 10,
            'candidate_nms_iou_threshold': .1, 'candidate_keep_per_class': 5,
            'final_score_threshold': .9, 'final_nms_iou_threshold': .1,
            'final_top_k_per_class': 5,
        },
        losses=[(1.0, CPMDetectionLoss(
            positive_anchor_topk=1,
            component_weights={'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1},
        ))],
        additional_input_channels=mip_inputs,
    )
    batch = {
        IMG: torch.randn(1, 1, 16, 32, 32),
        DETECTION_BOXES: torch.tensor([[[8., 15., 15., 4., 6., 6., 0.]]]),
    }

    output = module.training_step(batch)
    output['loss'].backward()

    assert torch.isfinite(output['loss'])
    assert module._net.stem[0][0].in_channels == (2 if use_mip else 1)
    assert any(parameter.grad is not None for parameter in module._net.stem.parameters())


def test_cpmnetv2_deep_supervision_trains_detection_and_is_absent_at_inference():
    module = CPMNetV2Module(
        lr=1e-4, weight_decay=0, num_classes=1, patch_size=(16, 32, 32), spacing=(1, 1, 1),
        net_kwargs={
            'n_blocks': (1, 1, 1, 1), 'n_filters': (8, 16, 24, 32),
            'stem_filters': 8, 'first_stride': (1, 2, 2),
            'segmentation_head': {'channels': 8, 'num_blocks': 1},
        },
        infer_kwargs={
            'candidate_score_threshold': .1, 'candidate_top_k': 10,
            'candidate_nms_iou_threshold': .1, 'candidate_keep_per_class': 5,
            'final_score_threshold': .9, 'final_nms_iou_threshold': .1, 'final_top_k_per_class': 5,
        },
        mask_refinement_kwargs={'box_expansion_factor': 1.25},
        losses=[
            (1.0, CPMDetectionLoss(positive_anchor_topk=1, component_weights={
                'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1,
            })),
            ([1.0, 1.0], DiceCELoss(include_background=False, softmax=True)),
        ],
        deep_supervision_weight_mode='exp',
    )
    batch = {
        IMG: torch.randn(1, 1, 16, 32, 32),
        TRUE_SEG_INDICES: torch.zeros(1, 1, 16, 32, 32, dtype=torch.long),
        DETECTION_BOXES: torch.tensor([[[8., 15., 15., 4., 6., 6., 0.]]]),
    }
    module.train()
    output = module(batch)
    assert len(output[DEEP_DETECTION_OUTPUTS]) == 1
    assert len(output[DEEP_SEGMENTATION_LOGITS]) == 1
    step = module.training_step(batch)
    step['loss'].backward()
    assert 'classification_deep_1-loss' in step
    assert any(parameter.grad is not None for parameter in module._net.deep_detection_head.parameters())
    module.eval()
    inference_output = module(batch)
    assert DEEP_DETECTION_OUTPUTS not in inference_output
    assert DEEP_SEGMENTATION_LOGITS not in inference_output


def test_freeze_detection_trains_only_segmentation_and_preserves_detector(monkeypatch):
    detection_loss = CPMDetectionLoss(
        positive_anchor_topk=1,
        component_weights={
            'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1,
        },
    )
    module = CPMNetV2Module(
        lr=1e-3,
        weight_decay=0,
        num_classes=1,
        patch_size=(16, 32, 32),
        spacing=(1, 1, 1),
        net_kwargs={
            'n_blocks': (1, 1, 1, 1),
            'n_filters': (8, 16, 24, 32),
            'stem_filters': 8,
            'first_stride': (1, 2, 2),
            'norm_type': 'batchnorm',
            'head_norm': 'batchnorm',
            'segmentation_head': {'channels': 8, 'num_blocks': 1},
        },
        infer_kwargs={
            'candidate_score_threshold': .1,
            'candidate_top_k': 10,
            'candidate_nms_iou_threshold': .1,
            'candidate_keep_per_class': 5,
            'final_score_threshold': .9,
            'final_nms_iou_threshold': .1,
            'final_top_k_per_class': 5,
        },
        mask_refinement_kwargs={'box_expansion_factor': 1.25},
        losses=[
            (1.0, detection_loss),
            ([1.0, 1.0], DiceCELoss(
                include_background=False, softmax=True)),
        ],
        freeze_detection=True,
    )

    def fail_detection_loss(*_args, **_kwargs):
        raise AssertionError('detection loss must be skipped while frozen')

    monkeypatch.setattr(module._detection_losses[0], 'forward', fail_detection_loss)
    module.train()
    assert not module._net.training
    assert not module._net.stem.training
    assert not module._net.head.training
    assert module._net.segmentation_head.training

    segmentation_parameters = {
        id(parameter)
        for parameter in module._net.segmentation_head.parameters()
    }
    trainable_parameters = {
        id(parameter) for parameter in module.parameters() if parameter.requires_grad
    }
    assert trainable_parameters == segmentation_parameters
    optimizer = module.configure_optimizers()
    optimizer_parameters = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group['params']
    }
    assert optimizer_parameters == segmentation_parameters

    batch = {
        IMG: torch.randn(1, 1, 16, 32, 32),
        TRUE_SEG_INDICES: torch.zeros(1, 1, 16, 32, 32, dtype=torch.long),
        DETECTION_BOXES: torch.tensor(
            [[[8.0, 15.0, 15.0, 4.0, 6.0, 6.0, 0.0]]]),
    }
    batch[TRUE_SEG_INDICES][:, :, 6:10, 12:18, 12:18] = 1
    frozen_before = {
        name: parameter.detach().clone()
        for name, parameter in module.named_parameters()
        if not name.startswith('_net.segmentation_head.')
    }
    segmentation_before = {
        name: parameter.detach().clone()
        for name, parameter in module._net.segmentation_head.named_parameters()
    }
    with torch.no_grad():
        detection_before = {
            name: value.detach().clone()
            for name, value in module(batch).items()
            if name in {'Cls', 'Shape', 'Offset'}
        }

    optimizer.zero_grad()
    output = module._step(batch, 'train')
    assert not any(key.endswith('-loss') and key != 'segmentation-loss' for key in output)
    output['loss'].backward()
    optimizer.step()

    for name, parameter in module.named_parameters():
        if name in frozen_before:
            torch.testing.assert_close(parameter, frozen_before[name], rtol=0, atol=0)
    assert any(
        not torch.equal(parameter, segmentation_before[name])
        for name, parameter in module._net.segmentation_head.named_parameters()
    )
    with torch.no_grad():
        detection_after = module(batch)
    for name, expected in detection_before.items():
        torch.testing.assert_close(detection_after[name], expected, rtol=0, atol=0)


def test_splitcomb_grid_and_original_filled_box_bounds():
    starts = _tile_starts((100, 200, 250), (64, 128, 128), (16, 32, 32))
    assert starts[0] == (0, 0, 0)
    assert starts[-1] == (96, 192, 192)
    assert len(starts) == 3 * 3 * 3

    row = torch.tensor([[0.0, 0.9, 5.0, 5.0, 5.0, 4.0, 4.0, 4.0]])
    indices, _ = rasterize_boxes([row], (10, 10, 10), 1)
    assert indices.sum().item() == 4 ** 3
    assert indices[0, 0, 3:7, 3:7, 3:7].all()


def test_detection_threshold_accepts_scalar_or_ordered_list():
    scalar = Config.from_path(CONFIG_PATH)
    payload = json.loads(CONFIG_PATH.read_text())
    payload['infer']['detection']['final_score_threshold'] = [0.9, 0.9]
    ordered = Config(**payload)
    assert scalar.infer.detection.score_thresholds(2) == ordered.infer.detection.score_thresholds(2)

    payload['infer']['detection']['final_score_threshold'] = [0.9]
    with pytest.raises(ValidationError, match='must match'):
        Config(**payload)

    payload['infer']['detection']['final_score_threshold'] = [0.9, 1.1]
    with pytest.raises(ValidationError, match=r'must be in \[0, 1\]'):
        Config(**payload)


def test_prepared_cache_pipeline_kind_rejects_cross_pipeline_use(tmp_path):
    write_prepared_cache_manifest(tmp_path, 'segmentation')
    require_prepared_cache_kind(tmp_path, 'segmentation')
    with pytest.raises(ValueError, match="'segmentation'.*'detection-based'"):
        require_prepared_cache_kind(tmp_path, 'detection-based')

    missing = tmp_path / 'missing'
    with pytest.raises(FileNotFoundError, match='Run prepare'):
        require_prepared_cache_kind(missing, 'detection-based')
    require_prepared_cache_kind(missing, 'segmentation', allow_legacy_segmentation=True)


def test_detection_cache_requires_current_crop_format(tmp_path):
    write_prepared_cache_manifest(tmp_path, 'detection-based')
    require_prepared_cache_kind(tmp_path, 'detection-based')
    manifest = tmp_path / 'prepared-cache.json'
    payload = json.loads(manifest.read_text())
    payload['format_version'] = 1
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='requires version 3'):
        require_prepared_cache_kind(tmp_path, 'detection-based')


def test_pipeline_kind_rejects_cross_mode_fields():
    payload = json.loads(CONFIG_PATH.read_text())
    payload['data']['segmentation_fnames'] = [
        'class_a_seg.nii.gz', 'class_b_seg.nii.gz']
    payload['data']['pipeline_kind'] = 'segmentation'
    with pytest.raises(ValidationError, match='requires data.pipeline_kind'):
        Config(**payload)

    main_payload = json.loads((CONFIG_PATH.parent / 'main.json').read_text())
    main_payload['train']['scheduler'] = [
        'rsip.src.utils.schedulers', 'warmup_cosine',
        {'warmup_epochs': 1, 'warmup_multiplier': 1.0, 'cosine_t_max_epochs': 2, 'minimum_lr': 0.0},
    ]
    # Schedulers are supported for the detection-based CPMNetV2 path.
    assert Config(**main_payload).train.scheduler is not None

    main_payload = json.loads((CONFIG_PATH.parent / 'main.json').read_text())
    main_payload['train']['losses'][0][0] = 1.0
    # Detection losses use scalar weights, unlike segmentation losses.
    assert Config(**main_payload).train.losses[0][0] == 1.0


def test_joint_config_guards_and_detection_only_compatibility():
    payload = json.loads(JOINT_CONFIG_PATH.read_text())
    detection_only = json.loads(json.dumps(payload))
    detection_only['net']['net_kwargs'].pop('segmentation_head')
    detection_only['infer'].pop('mask_refinement')
    detection_only['train']['losses'] = detection_only['train']['losses'][:1]
    cfg = Config(**detection_only)
    assert 'segmentation_head' not in cfg.net.net_kwargs
    assert cfg.infer.mask_refinement is None

    missing_refinement = json.loads(json.dumps(payload))
    missing_refinement['infer'].pop('mask_refinement')
    with pytest.raises(ValidationError, match='requires infer.mask_refinement'):
        Config(**missing_refinement)

    wrong_loss_width = json.loads(json.dumps(payload))
    wrong_loss_width['train']['losses'][1][0] = [1.0]
    with pytest.raises(ValidationError, match='background plus'):
        Config(**wrong_loss_width)

    frozen = json.loads(json.dumps(payload))
    frozen['train']['freeze_detection'] = True
    with pytest.raises(ValidationError, match='requires train.pretrained_experiment_name'):
        Config(**frozen)
    frozen['train']['pretrained_experiment_name'] = ''
    with pytest.raises(ValidationError, match='requires train.pretrained_experiment_name'):
        Config(**frozen)
    frozen['train']['pretrained_experiment_name'] = 'existing-joint-run'
    assert Config(**frozen).train.freeze_detection is True

    frozen_detection_only = json.loads(json.dumps(detection_only))
    frozen_detection_only['train']['freeze_detection'] = True
    frozen_detection_only['train']['pretrained_experiment_name'] = 'existing-detector'
    with pytest.raises(ValidationError, match='requires net.net_kwargs.segmentation_head'):
        Config(**frozen_detection_only)

    detection_only['train']['losses'].append(payload['train']['losses'][1])
    with pytest.raises(ValidationError, match='Detection-only'):
        Config(**detection_only)


def test_original_candidate_grid_sampler_uses_group_probability_mass():
    sampler = RandomInstanceCropSampler(
        samples_per_case=8, positive_fraction=.75,
        crop_grid_overlap=(2, 2, 2), center_jitter_voxels=(0, 0, 0))
    boxes = torch.tensor([[3., 3., 3., 2., 2., 2., 0.]])
    np.random.seed(7)
    centers = sampler.sample_centers((8, 8, 8), (4, 4, 4), boxes, training=False)
    assert [value.tolist() for value in centers] == [
        [2., 2., 2.], [4., 6., 4.], [4., 2., 2.], [4., 4., 4.],
        [3., 3., 3.], [4., 2., 4.], [4., 2., 4.], [2., 2., 2.],
    ]


def test_dynamic_warmup_cosine_starts_at_base_lr():
    parameter = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.AdamW([parameter], lr=1e-4)
    scheduler = warmup_cosine(
        optimizer, warmup_epochs=2, warmup_multiplier=2,
        cosine_t_max_epochs=300, minimum_lr=1e-6)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(1e-4)
    optimizer.step(); scheduler.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(1.5e-4)
    optimizer.step(); scheduler.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(2e-4)
    optimizer.step(); scheduler.step()
    assert optimizer.param_groups[0]['lr'] == pytest.approx(2e-4)


def test_backbone_matches_original_medtronic_parameter_count():
    network = CPMNetV2Backbone(
        num_classes=2, n_blocks=(2, 3, 3, 3), n_filters=(64, 96, 128, 160), stem_filters=32,
        norm_type='groupnorm', head_norm='groupnorm', act_type='ReLU', se=False,
        first_stride=(1, 2, 2), cls_activation='sigmoid')
    assert sum(parameter.numel() for parameter in network.parameters()) == 16_527_592


def test_detection_loss_matches_original_sigmoid_multiclass_fixture():
    torch.manual_seed(7)
    output = {
        'Cls': torch.randn(2, 2, 16, 16, 16),
        'Shape': torch.rand(2, 3, 16, 16, 16) * 4 + .1,
        'Offset': torch.randn(2, 3, 16, 16, 16) * .2,
    }
    annotations = torch.full((2, 3, 7), -1.0)
    annotations[0, 0] = torch.tensor([8., 14., 15., 6., 8., 10., 0.])
    annotations[0, 1] = torch.tensor([3., 4., 5., 3., 4., 5., 1.])
    annotations[1, 0] = torch.tensor([15., 31., 31., 4., 6., 6., 1.])
    random.seed(123)
    loss = CPMDetectionLoss(
        positive_anchor_topk=5, classification_balance='balanced',
        component_weights={'classification': 1, 'shape': 1, 'offset': 1, 'iou': 1})
    loss.bind(input_size=(16, 32, 32), num_classes=2, cls_activation='sigmoid', spacing=(1, 1, 1))
    losses = loss(output, annotations)
    expected = {
        'classification': 1.0490195751190186,
        'shape': 1.5663280487060547,
        'offset': 0.4098968505859375,
        'iou': -0.11654557287693024,
    }
    for name, value in expected.items():
        torch.testing.assert_close(losses[name], torch.tensor(value), rtol=1e-6, atol=1e-7)


def test_cpm_window_preprocessing_keeps_continuous_float_intensities():
    cfg = Config.from_path(CONFIG_PATH)
    image = np.array([[[-1200., -300., 600.]]], dtype=np.float32)
    lung = np.array([[[True, True, False]]])
    processed = cfg.data.preprocessor[1].preprocess(image, lung)
    np.testing.assert_allclose(processed, [[[-1.0, 0.0, 1.0]]])

    cfg.data.preprocessor[1].mask_outside_lung = True
    masked = cfg.data.preprocessor[1].preprocess(image, lung)
    np.testing.assert_allclose(masked, [[[-1.0, 0.0, -1.0]]])


def test_authoritative_merge_clears_only_same_name_inside_roi():
    merger = ModelOutputMerger()
    combined_indices = torch.tensor([[[[1, 2, 1]]]])
    combined_probs = torch.zeros(3, 1, 1, 3)
    combined_probs[1, 0, 0] = torch.tensor([.8, 0., .8])
    combined_probs[2, 0, 0, 1] = .9
    model_indices = torch.zeros(1, 1, 1, 3).long()
    model_probs = torch.zeros(2, 1, 1, 3)
    model_probs[0] = 1
    roi = torch.tensor([[[[True, True, False]]]])
    indices, _, names = merger.merge(
        combined_indices, combined_probs, ['lesion', 'vessel'], model_indices, model_probs, ['lesion'], roi)
    assert names == ['lesion', 'vessel']
    assert indices.flatten().tolist() == [0, 2, 1]


def test_write_results_always_emits_box_json(tmp_path, monkeypatch):
    monkeypatch.setattr('rsip.src.modules.io.write_nifties', lambda *args, **kwargs: None)
    output_path = tmp_path / 'prediction.nii.gz'
    sample = PipelineSample(
        volumes={PRED_SEG_INDICES: torch.zeros(1, 2, 2, 2)},
        affine=torch.eye(4),
        detections=[DetectionRecord('lesion', .9, [1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6], 'cpm', True)],
    )
    WriteResults({PRED_SEG_INDICES: str(output_path)}, save_debug_nifti=True, save_npy_array=False)(sample)
    payload = json.loads((tmp_path / 'prediction_boxes.json').read_text())
    assert payload['detections'][0]['model_name'] == 'cpm'


def test_postprocessing_does_not_resurrect_mask_rejected_detection():
    record = DetectionRecord(
        'lesion', .9, [0, 0, 0], [2, 2, 2],
        [0, 0, 0], [2, 2, 2], 'cpm', False,
    )
    sample = PipelineSample(
        volumes={PRED_SEG_INDICES: torch.ones(1, 2, 2, 2, dtype=torch.long)},
        detections=[record],
    )
    SegmentationPipeline._update_detection_survival(sample, ['lesion'])
    assert record.survived_final_postprocessing is False


def test_joint_checkpoint_policy_publishes_loss_dice_and_periodic_artifacts():
    callback = SegmentationCallback.__new__(SegmentationCallback)
    callback._checkpoint_start_epoch = 1
    callback._checkpoint_every_n_epochs = 1
    callback._best_validation_loss = float('inf')
    callback._best_checkpoint_patch_dice = float('-inf')
    callback._experiment = SimpleNamespace(set_scalar=lambda *args, **kwargs: None)
    calls = []
    callback._save_detector_checkpoint = lambda *args, **kwargs: calls.append((args, kwargs))

    model = SimpleNamespace(
        _net=SimpleNamespace(has_segmentation_head=True))
    callback._report_detector_checkpoints(
        epoch=0, validation_loss=2.0, validation_patch_dice=.4, model=model)

    artifacts = {kwargs['artifact_name'] for _, kwargs in calls}
    assert artifacts == {
        'checkpoint-best-validation-loss.ckpt',
        'checkpoint-best-validation-mask-dice.ckpt',
        'checkpoint-epoch-0001.ckpt',
    }


def test_detection_only_checkpoint_policy_does_not_add_mask_dice_artifact():
    callback = SegmentationCallback.__new__(SegmentationCallback)
    callback._checkpoint_start_epoch = 1
    callback._checkpoint_every_n_epochs = 1
    callback._best_validation_loss = float('inf')
    callback._best_checkpoint_patch_dice = float('-inf')
    callback._experiment = SimpleNamespace(set_scalar=lambda *args, **kwargs: None)
    calls = []
    callback._save_detector_checkpoint = lambda *args, **kwargs: calls.append((args, kwargs))

    model = SimpleNamespace(
        _net=SimpleNamespace(has_segmentation_head=False))
    callback._report_detector_checkpoints(
        epoch=0, validation_loss=2.0, validation_patch_dice=.4, model=model)

    artifacts = {kwargs['artifact_name'] for _, kwargs in calls}
    assert artifacts == {
        'checkpoint-best-validation-loss.ckpt',
        'checkpoint-epoch-0001.ckpt',
    }
