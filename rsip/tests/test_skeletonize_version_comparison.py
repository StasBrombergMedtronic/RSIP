import inspect
import warnings

import numpy as np
import pytest
from skimage import morphology


skeletonize = getattr(morphology, "skeletonize", None)
skeletonize_3d = getattr(morphology, "skeletonize_3d", None)
supports_lee_3d = (
    skeletonize is not None
    and skeletonize_3d is not None
    and "method" in inspect.signature(skeletonize).parameters
)

pytestmark = pytest.mark.skipif(
    not supports_lee_3d,
    reason="installed scikit-image does not expose both skeletonize(..., method='lee') and skeletonize_3d",
)


def test_skeletonize_lee_matches_skeletonize_3d_for_3d_volume():
    volume = np.zeros((7, 7, 7), dtype=bool)
    volume[2:5, 2:5, 1:6] = True

    skeleton = skeletonize(volume, method="lee")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        skeleton_3d = skeletonize_3d(volume)

    assert np.array_equal(skeleton.astype(bool), skeleton_3d.astype(bool))
