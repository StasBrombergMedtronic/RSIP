import json
from functools import partial
from pathlib import Path
import shutil

import pytest
import torch
from pydantic import ValidationError

from rsip.src.config import (
    AdditionalInputConfig,
    Config,
    DataConfig,
    FineStructureMaskGroup,
    FineStructureMasksConfig,
    InferenceConfig,
)
from rsip.src.utils.config_base import _set_into_mapping, import_and_instantiate, import_and_make_partial


FIXTURE_PATH = Path(__file__).with_name("test_config_roundtrip.json")
TMP_DIR = Path(__file__).with_name("test_config_roundtrip_tmp")


def _load_payload():
    with FIXTURE_PATH.open("rt") as fp:
        return json.load(fp)


def _reset_tmp_dir():
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir()
    return TMP_DIR


def test_config_json_roundtrip():
    original_payload = _load_payload()

    config = Config.from_path(FIXTURE_PATH)
    assert config.data.num_classes == 4

    tmp_dir = _reset_tmp_dir()

    try:
        roundtrip_path = tmp_dir / "roundtrip_config.json"
        config.to_path(roundtrip_path)

        with roundtrip_path.open("rt") as fp:
            roundtrip_payload = json.load(fp)
    finally:
        shutil.rmtree(tmp_dir)

    # #print the differences between the original and roundtrip payloads for debugging. First print the different keys
    # original_keys = set(original_payload.keys())
    # roundtrip_keys = set(roundtrip_payload.keys())
    # if original_keys != roundtrip_keys:
    #     print(f"Different keys: {original_keys.symmetric_difference(roundtrip_keys)}")

    # # print diff for the different values for the same keys. If a key is another dict, print the diff of the dicts and not the whole dict
    # for key in original_keys.intersection(roundtrip_keys):
    #     if original_payload[key] != roundtrip_payload[key]:
    #         if isinstance(original_payload[key], dict) and isinstance(roundtrip_payload[key], dict):
    #             original_subkeys = set(original_payload[key].keys())
    #             roundtrip_subkeys = set(roundtrip_payload[key].keys())
    #             if original_subkeys != roundtrip_subkeys:
    #                 print(f"Different subkeys for key {key}: {original_subkeys.symmetric_difference(roundtrip_subkeys)}")
    #             else:
    #                 for subkey in original_subkeys.intersection(roundtrip_subkeys):
    #                     if original_payload[key][subkey] != roundtrip_payload[key][subkey]:
    #                         print(f"Different value for key {key} and subkey {subkey}: {original_payload[key][subkey]} vs {roundtrip_payload[key][subkey]}")
    #         else:
    #             print(f"Different value for key {key}: {original_payload[key]} vs {roundtrip_payload[key]}")

    assert roundtrip_payload == original_payload


def test_config_base_from_path_replace_and_nested_updates():
    config = Config.from_path(
        FIXTURE_PATH,
        **{
            "train.binary_mode": True,
            "data.segmentation_fnames": ["vessels_seg.nii.gz"],
        },
    )
    assert config.train.binary_mode is True
    assert list(config.data.segmentation_fnames) == ["vessels_seg.nii.gz"]

    replaced = config.replace(
        infer={"min_blob_size_mmc": 7.5, "segmentation_weights": [
            0.25, 1.0, 1.0, 1.0], "perform_postprocessing_clearml_metrics": True},
        **{"net.net_kwargs.dropout": 0.3},
    )

    assert replaced is not config
    assert replaced.net.net_kwargs["dropout"] == 0.3
    assert replaced.infer.min_blob_size_mmc == 7.5
    assert config.net.net_kwargs["dropout"] == 0.1


def _minimal_data_config_payload(**overrides):
    payload = {
        "segmentation_fnames": ["vessels_seg.nii.gz", "airways_seg.nii.gz"],
        "target_segmentation_fnames": None,
        "orientation": "RAS",
        "patch_size": [64, 64, 64],
        "spacing": None,
        "num_patches_per_label": None,
        "num_bg_patches": 1,
        "num_offline_augs": 0,
    }
    payload.update(overrides)
    return payload


def test_data_config_allows_labels_that_only_share_segmentation_suffix():
    config = DataConfig.model_validate(_minimal_data_config_payload())

    assert config.segmentation_fnames == (
        "vessels_seg.nii.gz",
        "airways_seg.nii.gz",
    )


def test_data_config_rejects_ambiguous_label_substrings():
    with pytest.raises(ValidationError, match="substrings of each other"):
        DataConfig.model_validate(
            _minimal_data_config_payload(
                segmentation_fnames=[
                    "vessels_seg.nii.gz",
                    "small_vessels_seg.nii.gz",
                ],
                target_segmentation_fnames=["vessels_seg.nii.gz"],
            )
        )


def test_set_into_mapping_updates_nested_dict_in_place():
    mapping = {"outer": {"inner": {"value": 1}}, "top": 2}

    _set_into_mapping(mapping, **{"outer.inner.value": 9, "top": 5})

    assert mapping == {"outer": {"inner": {"value": 9}}, "top": 5}


def test_import_and_instantiate_and_make_partial_cover_string_and_passthrough_paths(monkeypatch):
    tmp_dir = _reset_tmp_dir()
    try:
        module_path = tmp_dir / "test_config_runtime_helpers.py"
        module_path.write_text(
            "class DemoObject:\n"
            "    def __init__(self, value, scale=1):\n"
            "        self.value = value * scale\n"
            "\n"
            "def demo_function(value, offset=0):\n"
            "    return value + offset\n",
            encoding="ascii",
        )
        monkeypatch.syspath_prepend(str(tmp_dir))

        module_name, obj, kwargs = import_and_instantiate(
            ("test_config_runtime_helpers",
             "DemoObject", {"value": 3, "scale": 2})
        )
        assert module_name == "test_config_runtime_helpers"
        assert obj.__class__.__name__ == "DemoObject"
        assert obj.value == 6
        assert kwargs == {"value": 3, "scale": 2}

        existing_object = object()
        assert import_and_instantiate(("ignored.module", existing_object, {"x": 1})) == (
            "ignored.module",
            existing_object,
            {"x": 1},
        )

        module_name, func, kwargs = import_and_make_partial(
            ("test_config_runtime_helpers", "demo_function", {"offset": 4})
        )
        assert module_name == "test_config_runtime_helpers"
        assert isinstance(func, partial)
        assert func(3) == 7
        assert kwargs == {"offset": 4}

        def existing_callable(value):
            return value * 2

        same_module, same_func, same_kwargs = import_and_make_partial(
            ("ignored.module", existing_callable, {"offset": 1})
        )
        assert same_module == "ignored.module"
        assert same_func is existing_callable
        assert same_kwargs == {"offset": 1}
    finally:
        shutil.rmtree(tmp_dir)


# *************   FineStructureMaskGroup tests   ****************

def test_fine_structure_mask_group_instance_passthrough_and_scalar_target():
    group = FineStructureMaskGroup.model_validate(
        ["vessels_seg.nii.gz", ["rsip.src.data.mask_functions",
                                "keep_small_structures", {"radius": 1}]]
    )

    same_group = FineStructureMaskGroup._coerce_from_sequence(group)
    assert same_group is group
    assert group.targets == ["vessels_seg.nii.gz"]


def test_fine_structure_mask_group_dict_passthrough_and_compute_mask():
    group = FineStructureMaskGroup.model_validate(
        {
            "targets": ["vessels_seg.nii.gz"],
            "mask_module": "rsip.src.data.mask_functions",
            "mask_function": "keep_small_structures",
            "mask_kwargs": {"radius": 1},
        }
    )

    mask = group.compute_mask(torch.ones(1, 5, 5, 5))
    assert mask.shape == (1, 5, 5, 5)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([["vessels_seg.nii.gz"]], "exactly two elements"),
        ([["vessels_seg.nii.gz"], ["rsip.src.data.mask_functions",
         "keep_small_structures"]], "must be \\[module, function, kwargs\\]"),
        ([["vessels_seg.nii.gz"], ["rsip.src.data.mask_functions",
         "keep_small_structures", []]], "must be \\[str, str, dict\\]"),
    ],
)
def test_fine_structure_mask_group_invalid_inputs_raise(value, message):
    with pytest.raises(Exception, match=message):
        FineStructureMaskGroup.model_validate(value)


def test_fine_structure_mask_group_compute_mask_requires_initialized_callable():
    group = FineStructureMaskGroup.model_validate(
        ["vessels_seg.nii.gz", ["rsip.src.data.mask_functions",
                                "keep_small_structures", {"radius": 1}]]
    )
    group._mask_callable = None

    with pytest.raises(RuntimeError, match="was not initialized"):
        group.compute_mask(torch.ones(1, 5, 5, 5))


def test_fine_structure_masks_config_instance_none_list_and_helpers():
    empty_cfg = FineStructureMasksConfig.model_validate(None)
    assert empty_cfg.groups == []
    assert list(empty_cfg.iter_groups()) == []
    assert empty_cfg.target_fnames() == []
    assert empty_cfg.mask_function_label() == "none"
    assert empty_cfg.has_any_masks() is False

    single_cfg = FineStructureMasksConfig.model_validate(
        [[["vessels_seg.nii.gz"], ["rsip.src.data.mask_functions",
                                   "keep_small_structures", {"radius": 1}]]]
    )
    same_cfg = FineStructureMasksConfig._coerce_from_list(single_cfg)
    assert same_cfg is single_cfg
    assert list(single_cfg.iter_groups()) == single_cfg.groups
    assert single_cfg.target_fnames() == ["vessels_seg.nii.gz"]
    assert single_cfg.mask_function_label() == "keep_small_structures"
    assert single_cfg.has_any_masks() is True

    combined_cfg = FineStructureMasksConfig.model_validate(
        [
            [["vessels_seg.nii.gz"], ["rsip.src.data.mask_functions",
                                      "keep_small_structures", {"radius": 1}]],
            [["AirwaysSegmentation.nii.gz"], ["rsip.src.data.mask_functions",
                                              "keep_all_but_large_structures", {"radius": 1}]],
        ]
    )
    assert combined_cfg.target_fnames(
    ) == ["vessels_seg.nii.gz", "AirwaysSegmentation.nii.gz"]
    assert combined_cfg.mask_function_label() == "combined"


def test_fine_structure_masks_config_invalid_inputs_raise():
    with pytest.raises(ValidationError, match="must be a list of groups"):
        FineStructureMasksConfig.model_validate("bad-value")

    with pytest.raises(ValidationError, match="only supported for airways and vessels"):
        FineStructureMasksConfig.model_validate(
            [[["lesions_seg.nii.gz"], ["rsip.src.data.mask_functions",
                                       "keep_small_structures", {"radius": 1}]]]
        )


# *************   AdditionalInputConfig tests   ****************

def test_additional_input_config_instance_passthrough_and_success_paths():
    cfg = AdditionalInputConfig.model_validate(
        [
            "rsip.src.models.additional_input_channels",
            "build_ct_mip_channel",
            {"mip_dimensions": [1, 2], "mip_kernel_size": 3,
                "preprocess_with_conv": True},
        ]
    )

    same_cfg = AdditionalInputConfig._coerce_from_sequence(cfg)
    assert same_cfg is cfg
    assert cfg.preprocess_with_conv is True
    built = cfg.build(torch.ones(1, 1, 5, 5, 5))
    assert built.shape == (1, 2, 5, 5, 5)
    assert cfg.channel_count() == 2


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (["rsip.src.models.additional_input_channels",
         "build_ct_mip_channel"], "exactly three elements"),
        (["rsip.src.models.additional_input_channels",
         "build_ct_mip_channel", []], "must be \\[str, str, dict\\]"),
    ],
)
def test_additional_input_config_invalid_sequence_inputs_raise(value, message):
    with pytest.raises(Exception, match=message):
        AdditionalInputConfig.model_validate(value)


def test_additional_input_config_dict_passthrough_and_runtime_guards(monkeypatch):
    cfg = AdditionalInputConfig.model_validate(
        {
            "builder_module": "rsip.src.models.additional_input_channels",
            "builder_name": "build_ct_mip_channel",
            "builder_kwargs": {"mip_dimensions": [2], "mip_kernel_size": 3},
        }
    )
    assert AdditionalInputConfig._coerce_from_sequence({"x": 1}) == {"x": 1}

    cfg._builder_callable = None
    with pytest.raises(RuntimeError, match="was not initialized"):
        cfg.build(torch.ones(1, 1, 5, 5, 5))

    cfg = AdditionalInputConfig.model_validate(
        {
            "builder_module": "rsip.src.models.additional_input_channels",
            "builder_name": "build_ct_mip_channel",
            "builder_kwargs": {"mip_dimensions": [2], "mip_kernel_size": 3},
        }
    )
    cfg._channel_count_fn = None
    with pytest.raises(RuntimeError, match="missing channel count metadata"):
        cfg.channel_count()

    tmp_dir = _reset_tmp_dir()
    try:
        module_path = tmp_dir / "test_config_builders.py"
        module_path.write_text(
            "def builder_without_count(tensor):\n"
            "    return tensor\n"
            "\n"
            "def builder_with_int_count(tensor):\n"
            "    return tensor\n"
            "\n"
            "builder_with_int_count.channel_count = 3\n",
            encoding="ascii",
        )
        monkeypatch.syspath_prepend(str(tmp_dir))

        with pytest.raises(ValidationError, match='must expose a "channel_count" attribute'):
            AdditionalInputConfig.model_validate(
                ["test_config_builders", "builder_without_count", {}])

        int_cfg = AdditionalInputConfig.model_validate(
            ["test_config_builders", "builder_with_int_count", {}])
        assert int_cfg.channel_count() == 3
    finally:
        shutil.rmtree(tmp_dir)


# *************   output label tests   ****************
def test_config_output_segmentation_fnames_defaults_to_data_segmentation_fnames():
    payload = _load_payload()
    payload["data"]["target_segmentation_fnames"] = None

    config = Config(**payload)

    assert config.output_segmentation_fnames == tuple(
        payload["data"]["segmentation_fnames"]
    )
    assert config.target_segmentation_fnames == config.output_segmentation_fnames
    assert config.output_segmentation_label_indices == (1, 2, 3)
    assert config.target_segmentation_label_indices == (
        config.output_segmentation_label_indices
    )
    assert config.num_segmentation_channels == (
        len(payload["data"]["segmentation_fnames"]) + 1
    )


def test_config_binary_mode_uses_resolved_output_labels():
    payload = _load_payload()
    payload["train"]["binary_mode"] = True
    payload["data"]["target_segmentation_fnames"] = ["lesions_seg.nii.gz"]

    config = Config(**payload)

    assert config.output_segmentation_fnames == ("lesions_seg.nii.gz",)
    assert config.output_segmentation_label_indices == (3,)
    assert config.target_segmentation_label_indices == (
        config.output_segmentation_label_indices
    )
    assert config.num_segmentation_channels == 1


# *************   binary mode tests   ****************
def test_config_binary_mode_validation_error():
    payload = _load_payload()
    payload["train"]["binary_mode"] = True

    with pytest.raises(ValidationError, match="requires exactly one model output"):
        Config(**payload)


def test_edge_weighted_fn_loss_requires_prepared_distance_map():
    payload = _load_payload()
    payload["data"]["edt_maps"]["pleura_edge_distance_map"] = False
    payload["train"]["losses"].append(
        [
            [0.0, 0.1, 0.0, 0.0],
            [
                "rsip.src.utils.pytorch.losses",
                "EdgeWeightedFNLoss",
                {"target_channels": [1], "softmax": True},
            ],
        ]
    )

    with pytest.raises(ValidationError, match="edt_maps.pleura_edge_distance_map=True"):
        Config(**payload)


def test_legacy_background_down_weight_factor_guides_to_segmentation_weights():
    payload = _load_payload()
    payload["infer"].pop("segmentation_weights", None)
    payload["infer"]["background_down_weight_factor"] = 5.0

    with pytest.raises(ValidationError, match="segmentation_weights.*\\[1 / x, 1.0, ...\\]"):
        Config(**payload)


def test_inference_minimum_spacing_accepts_scalar_and_three_values():
    scalar_cfg = InferenceConfig.model_validate(
        {"minimum_inference_spacing": 0.8})
    assert scalar_cfg.minimum_inference_spacing == 0.8

    tuple_cfg = InferenceConfig.model_validate(
        {"minimum_inference_spacing": [0.7, 0.8, 1.0]})
    assert tuple_cfg.minimum_inference_spacing == (0.7, 0.8, 1.0)


@pytest.mark.parametrize(
    ("spacing", "message"),
    [
        ([0.8, 0.8], "exactly three"),
        ([0.8, 0.0, 0.8], "positive"),
        (0.0, "positive"),
        (float("nan"), "finite"),
        ([0.8, float("inf"), 0.8], "finite"),
    ],
)
def test_inference_minimum_spacing_rejects_invalid_values(spacing, message):
    with pytest.raises(ValidationError, match=message):
        InferenceConfig.model_validate(
            {"minimum_inference_spacing": spacing})


def test_sampling_center_source_accepts_skeleton_mode():
    payload = _load_payload()
    payload["data"]["sampling_center_source"] = "skeleton"

    config = Config(**payload)

    assert config.data.sampling_center_source == "skeleton"


def test_sampling_center_source_rejects_leaf_biased_mode():
    payload = _load_payload()
    payload["data"]["sampling_center_source"] = "segmentation_skeleton_leaf"

    with pytest.raises(ValidationError, match="sampling_center_source"):
        Config(**payload)


def test_signed_edt_loss_requires_prepared_distance_map():
    payload = _load_payload()
    payload["net"]["auxiliary_output_channels"] = 1
    payload["train"]["losses"].append(
        [
            [0.0, 0.0, 0.0, 0.0, 0.5],
            [
                "rsip.src.utils.pytorch.losses",
                "SignedEDTSmoothL1Loss",
                {"target_channels": [
                    4], "distance_map_key": "airway-signed-edt-distance-map"},
            ],
        ]
    )

    with pytest.raises(ValidationError, match="airway-signed-edt-distance-map"):
        Config(**payload)


def test_signed_edt_loss_validates_auxiliary_target_channel():
    payload = _load_payload()
    payload["data"]["edt_maps"]["airway_signed_edt_distance_map"] = True
    payload["net"]["auxiliary_output_channels"] = 1
    payload["train"]["losses"].append(
        [
            [0.0, 0.0, 0.0, 0.0, 0.5],
            [
                "rsip.src.utils.pytorch.losses",
                "SignedEDTSmoothL1Loss",
                {"target_channels": [
                    5], "distance_map_key": "airway-signed-edt-distance-map"},
            ],
        ]
    )

    with pytest.raises(ValidationError, match="outside"):
        Config(**payload)


def test_signed_edt_lower_caps_must_be_non_positive():
    payload = _load_payload()
    payload["data"]["edt_maps"]["airway_signed_edt_lower_cap"] = 1.0

    with pytest.raises(ValidationError, match="non-positive"):
        Config(**payload)


def test_context_patch_scale_accepts_scalar_and_three_value_scales():
    payload = _load_payload()
    payload["data"]["context_patch_scale"] = 2
    config = Config(**payload)
    assert config.data.context_patch_scale == (2.0, 2.0, 2.0)

    payload = _load_payload()
    payload["data"]["context_patch_scale"] = [1.0, 1.5, 2.0]
    config = Config(**payload)
    assert config.data.context_patch_scale == (1.0, 1.5, 2.0)


@pytest.mark.parametrize(
    ("scale", "message"),
    [
        (1.0, "must enlarge"),
        ([1.0, 0.5, 2.0], ">= 1"),
        ([1.0, 2.0], "exactly three"),
    ],
)
def test_context_patch_scale_rejects_invalid_values(scale, message):
    payload = _load_payload()
    payload["data"]["context_patch_scale"] = scale

    with pytest.raises(Exception, match=message):
        Config(**payload)
