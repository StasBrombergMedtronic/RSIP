import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from rsip.benchmarks.lesion_detection.benchmark.extract_maybe_and_not_a_nodule_masks import (
	_SegmentDefinition,
	_merge_segment_masks,
)


def test_merge_segment_masks_groups_labels_by_layer() -> None:
	segmentation = np.array(
		[
			[[[1, 2], [0, 0]], [[2, 0], [0, 0]]],
			[[[0, 0], [3, 0]], [[0, 3], [0, 0]]],
		]
	)
	segments = [
		_SegmentDefinition("a", label_value=1, layer=0),
		_SegmentDefinition("b", label_value=2, layer=0),
		_SegmentDefinition("c", label_value=3, layer=1),
	]

	actual = _merge_segment_masks(segmentation, {"kinds": ["list"]}, segments)
	expected = np.isin(segmentation[0], [1, 2]) | (segmentation[1] == 3)

	assert np.array_equal(actual, expected)
