import numpy as np
import pytest
import torch

from rsip.src.utils.pytorch import vesselness_torch as vesselness


def test_gaussian_kernel1d_orders_and_invalid_order():
    for order in (0, 1, 2):
        kernel = vesselness.gaussian_kernel1d(1.0, order=order, radius=2, device="cpu")
        assert kernel.shape == (5,)
        assert torch.isfinite(kernel).all()

    with pytest.raises(ValueError, match="Order must be"):
        vesselness.gaussian_kernel1d(1.0, order=3, radius=1, device="cpu")


def test_separable_conv3d_and_hessian_shapes():
    img = torch.zeros((5, 5, 5), dtype=torch.float32)
    img[2, 2, 2] = 1.0
    kernel = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)

    convolved = vesselness.separable_conv3d(img, kernel, kernel, kernel)
    hessian = vesselness.compute_hessian_gpu(img, sigma=1.0, device="cpu")

    assert convolved.shape == img.shape
    assert hessian.shape == (6, 5, 5, 5)


def test_eigenvalues_frangi_and_normalization_paths():
    shape = (2, 2, 2)
    hessian = torch.zeros((6,) + shape, dtype=torch.float32)
    hessian[0].fill_(1.0)
    hessian[1].fill_(2.0)
    hessian[2].fill_(3.0)

    eigvals = vesselness.eigenvalues_analytic_3x3(hessian)
    score = vesselness.frangi_vesselness(eigvals)
    normalized = vesselness.normalize_vesselness(torch.full(shape, 5.0))

    assert eigvals.shape == (3,) + shape
    assert score.shape == shape
    assert torch.all(score >= 0)
    assert torch.equal(normalized, torch.zeros(shape))

    negative_eigs = torch.stack(
        [
            torch.ones(shape),
            -torch.ones(shape),
            torch.ones(shape),
        ]
    )
    assert not vesselness.frangi_vesselness(negative_eigs).any()


def test_frangi_multiscale_gpu_supports_numpy_cpu_verbose_and_wrapper(capsys):
    img = np.zeros((5, 5, 5), dtype=np.float32)
    img[2, 2, 2] = 1.0

    result = vesselness.frangi_multiscale_gpu(
        img,
        sigmas=(0.7,),
        device="cpu",
        black_vesselness=True,
        invert_output=False,
        verbose=True,
    )
    wrapped = vesselness.frangi_multiscale_np_wrapper(
        img,
        sigmas=(0.7,),
        invert_output=True,
        black_vesselness=False,
        device="cpu",
    )

    assert "Processing sigma=0.7" in capsys.readouterr().out
    assert result.shape == torch.Size(img.shape)
    assert wrapped.shape == img.shape
    assert np.isfinite(wrapped).all()
