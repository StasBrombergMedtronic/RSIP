import pytest
import torch

from rsip.src.data import CONTEXT_IMG
from rsip.src.models.additional_input_channels import (
    build_context_patch_channel,
    build_ct_mip_channel,
    build_frangi_channel,
)


def test_build_context_patch_channel_preserves_prepared_context_tensor():
    context = torch.randn((2, 1, 4, 5, 6))

    result = build_context_patch_channel({CONTEXT_IMG: context}, context)
    assert result.shape == context.shape
    assert result.dtype == torch.float32

    with pytest.raises(ValueError, match='missing context-image'):
        build_context_patch_channel({}, context)


def test_build_ct_mip_channel_rejects_invalid_inputs():
    tensor = torch.zeros((1, 1, 3, 3))

    with pytest.raises(ValueError, match="requires tensors shaped"):
        build_ct_mip_channel({}, tensor)

    tensor = torch.zeros((1, 1, 3, 3, 3))

    with pytest.raises(ValueError, match="at least one entry"):
        build_ct_mip_channel({}, tensor, mip_dimensions=())

    with pytest.raises(ValueError, match="entries must be in"):
        build_ct_mip_channel({}, tensor, mip_dimensions=(3,))

    with pytest.raises(ValueError, match="must be >= 1"):
        build_ct_mip_channel({}, tensor, mip_kernel_size=0)

    with pytest.raises(ValueError, match="must be an odd number"):
        build_ct_mip_channel({}, tensor, mip_kernel_size=2)


def test_build_ct_mip_channel_builds_expected_multi_axis_mips():
    tensor = torch.arange(27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)

    result = build_ct_mip_channel({}, tensor, mip_dimensions=(0, 2), mip_kernel_size=3)

    expected_dim0 = torch.nn.functional.max_pool3d(
        tensor[:, 0:1, ...], kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0)
    )
    expected_dim2 = torch.nn.functional.max_pool3d(
        tensor[:, 0:1, ...], kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1)
    )

    assert result.shape == tensor.shape
    assert torch.equal(result, torch.maximum(expected_dim0, expected_dim2))



def test_build_frangi_channel_rejects_invalid_inputs():
    tensor = torch.zeros((1, 1, 3, 3))

    with pytest.raises(ValueError, match="requires tensors shaped"):
        build_frangi_channel({}, tensor)

    tensor = torch.zeros((1, 1, 3, 3, 3))

    with pytest.raises(ValueError, match="at least one value"):
        build_frangi_channel({}, tensor, frangi_sigmas=())

    with pytest.raises(ValueError, match="must be > 0"):
        build_frangi_channel({}, tensor, frangi_sigmas=(1.0, 0.0))


def test_build_frangi_channel_calls_backend_per_sample(monkeypatch):
    tensor = torch.arange(2 * 1 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 1, 2, 2, 2)
    calls = []

    def fake_frangi(sample, *, sigmas, device, black_vesselness, invert_output, verbose):
        calls.append(
            {
                "sample": sample.clone(),
                "sigmas": sigmas,
                "device": device,
                "black_vesselness": black_vesselness,
                "invert_output": invert_output,
                "verbose": verbose,
            }
        )
        return sample + 10

    monkeypatch.setattr(
        "rsip.src.models.additional_input_channels.frangi_multiscale_gpu",
        fake_frangi,
    )

    result = build_frangi_channel(
        {}, tensor,
        frangi_sigmas=(0.5, 1.5),
        frangi_invert_output=True,
        frangi_black_vesselness=True,
    )

    assert len(calls) == 2
    assert calls[0]["sigmas"] == (0.5, 1.5)
    assert calls[0]["device"] == tensor.device
    assert calls[0]["black_vesselness"] is True
    assert calls[0]["invert_output"] is True
    assert calls[0]["verbose"] is False
    assert torch.equal(calls[0]["sample"], tensor[0, 0, ...])
    assert torch.equal(calls[1]["sample"], tensor[1, 0, ...])
    assert result.shape == (2, 1, 2, 2, 2)
    assert torch.equal(result[:, 0, ...], tensor[:, 0, ...] + 10)
