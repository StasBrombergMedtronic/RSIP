from rsip.src.utils.label_utils import _keywords_to_lower, get_label_index_from_fnames


def test_keywords_to_lower_accepts_single_string():
    assert _keywords_to_lower("Vessel") == ("vessel",)


def test_keywords_to_lower_accepts_sequences():
    assert _keywords_to_lower(["Lung", "AirWay"]) == ("lung", "airway")


def test_get_label_index_from_fnames_returns_shifted_match():
    segmentation_fnames = ["lung_mask.nii.gz", "vessel_seg.nii.gz"]

    assert get_label_index_from_fnames(segmentation_fnames, "vessel") == 2


def test_get_label_index_from_fnames_returns_none_when_missing():
    segmentation_fnames = ["lung_mask.nii.gz", "pleura_seg.nii.gz"]

    assert get_label_index_from_fnames(segmentation_fnames, ("airway", "bronch")) is None


def test_get_label_index_from_fnames_treats_exact_nodule_name_as_lesion():
    segmentation_fnames = ["not_nodule_seg.nii.gz", "nodule_seg.nii.gz"]

    assert get_label_index_from_fnames(segmentation_fnames, "lesion") == 2


def test_get_label_index_from_fnames_honors_background_offset():
    segmentation_fnames = ["lung_mask.nii.gz", "vessel_seg.nii.gz"]

    assert get_label_index_from_fnames(segmentation_fnames, "vessel", background_offset=0) == 1
