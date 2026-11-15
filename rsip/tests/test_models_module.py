import types

import pytest
import torch

from rsip.src.constants import NetType
from rsip.src.data import IMG, CONTEXT_IMG, TRUE_SEG_INDICES
from rsip.src.models import module as model_module
from rsip.src.models.module import AdditionalInputProcessor, SegmentationModule


class _TinyNet(torch.nn.Module):
    def forward(self, tensor):
        return tensor[:, :1]


class _AdditionalCfg:
    preprocess_with_conv = False

    def __init__(self, channels=1):
        self._channels = channels

    def build(self, _batch, tensor):
        return torch.ones_like(tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('mode', ['inference', 'training', 'eval_with_grad', 'external_bfloat16'])
def test_inference_amp_is_backbone_only_and_respects_caller_precision(monkeypatch, mode):
    captured = {}
    class Processor(_AdditionalCfg):
        def build(self, batch, tensor):
            captured['preprocess'] = (tensor.dtype, torch.is_autocast_enabled('cuda'))
            return super().build(batch, tensor)
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(2, 2, 1)
        def forward(self, tensor):
            captured['backbone_autocast'] = torch.is_autocast_enabled('cuda')
            output = self.conv(tensor)
            captured['backbone_dtype'] = output.dtype
            return output
    monkeypatch.setattr(SegmentationModule, '_build_network', lambda *a, **kw: Backbone())
    module = SegmentationModule(lr=.001, num_output_channels=2, net_type=NetType.UNEXT_SMALL,
                                ignore_empty_channels=False, deep_supervision_weight_mode=None,
                                additional_input_channels=[Processor()]).cuda()
    module.train(mode == 'training')
    batch = {IMG: torch.linspace(-1000, 100, 64, device='cuda').reshape(1, 1, 4, 4, 4)}
    with torch.set_grad_enabled(mode in ('training', 'eval_with_grad')):
        if mode == 'external_bfloat16':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = module(batch)
        else:
            output = module(batch)
    assert captured['preprocess'][0] == torch.float32
    assert captured['preprocess'][1] == (mode == 'external_bfloat16')
    assert captured['backbone_autocast'] == (mode in ('inference', 'external_bfloat16'))
    assert captured['backbone_dtype'] == (torch.float16 if mode == 'inference' else
                                         torch.bfloat16 if mode == 'external_bfloat16' else torch.float32)
    assert output.dtype == (torch.bfloat16 if mode == 'external_bfloat16' else torch.float32)
    if mode in ('training', 'eval_with_grad'):
        output.sum().backward()
        assert torch.isfinite(module._net.conv.weight.grad).all()


def _module_for_direct_methods():
    module = SegmentationModule.__new__(SegmentationModule)
    torch.nn.Module.__init__(module)
    module._additional_input_processors = []
    module._num_output_channels = 3
    module._is_deep_supervision = False
    return module


def test_segmentation_module_init_guards_and_loss_setup(monkeypatch):
    monkeypatch.setattr(SegmentationModule, "_build_network", lambda self, net_type, net_kwargs: _TinyNet())

    with pytest.raises(ValueError, match="deprecated input_seg"):
        SegmentationModule(
            lr=0.1,
            num_output_channels=1,
            net_type=NetType.UNEXT_SMALL,
            ignore_empty_channels=False,
            deep_supervision_weight_mode=None,
            using_input_seg=True,
        )

    weighted_calls = {}

    class FakeWeightedLoss(torch.nn.Module):
        def __init__(self, losses, ignore_empty_channels, binary_mode):
            super().__init__()
            weighted_calls["args"] = (losses, ignore_empty_channels, binary_mode)

        def forward(self, y_pred, y_true):
            return torch.tensor(0.0)

    class FakeDeepSupervision(torch.nn.Module):
        def __init__(self, loss_module, mode):
            super().__init__()
            self.loss_module = loss_module
            self.mode = mode

    monkeypatch.setattr(model_module, "WeightedLossWrapper", FakeWeightedLoss)
    monkeypatch.setattr(model_module, "DeepSupervisionLoss", FakeDeepSupervision)

    module = SegmentationModule(
        lr=0.1,
        num_output_channels=1,
        net_type=NetType.UNEXT_SMALL,
        ignore_empty_channels=True,
        deep_supervision_weight_mode="same",
        losses=[(1.0, torch.nn.L1Loss())],
        smooth_gt_masks=True,
        binary_mode=True,
    )

    assert weighted_calls["args"][1:] == (True, True)
    assert isinstance(module._loss, FakeDeepSupervision)
    assert hasattr(module, "_gaussian_filter")


def test_forward_normalizes_and_appends_additional_channels(monkeypatch, capsys):
    monkeypatch.setattr(SegmentationModule, "_build_network", lambda self, net_type, net_kwargs: _TinyNet())
    monkeypatch.setattr(model_module, "normalize_ct_intensities", lambda tensor: tensor + 10)

    module = SegmentationModule(
        lr=0.1,
        num_output_channels=2,
        net_type=NetType.UNEXT_SMALL,
        ignore_empty_channels=False,
        deep_supervision_weight_mode=None,
        additional_input_channels=[_AdditionalCfg(channels=1)],
    )

    batch = {
        IMG: torch.tensor([[[[[-2000.0, 0.0], [1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]]]]]),
        TRUE_SEG_INDICES: torch.zeros(1, 1, 2, 2, 2, dtype=torch.long),
        "filename": [("case-a",)],
    }
    logits = module(batch)

    out = capsys.readouterr().out
    assert "HU range issue for case-a" in out
    assert "HU quantization suspected for case-a" in out
    assert "Missing labels for case-a" in out
    assert logits.shape == (1, 1, 2, 2, 2)


def test_build_network_branches(monkeypatch):
    module = _module_for_direct_methods()
    built = {}

    monkeypatch.setattr(model_module, "MedNeXt", lambda **kwargs: ("med", kwargs))
    assert module._build_network(NetType.MED_NEXT, {})[0] == "med"

    monkeypatch.setattr(model_module, "DynUNet", lambda **kwargs: ("dyn", kwargs))
    dyn = module._build_network(
        NetType.DYN_UNET,
        {"filters": [4, 8]},
    )
    assert dyn[0] == "dyn"

    with pytest.raises(ValueError, match='requires "filters"'):
        module._build_network(NetType.DYN_UNET, {})

    def fake_unext(**kwargs):
        built["unext"] = kwargs
        return "unext"

    def fake_unext_s(**kwargs):
        built["unext_s"] = kwargs
        return "unext_s"

    monkeypatch.setattr(model_module, "UNext", fake_unext)
    monkeypatch.setattr(model_module, "UNext_S", fake_unext_s)

    assert module._build_network(NetType.UNEXT, {}) == "unext"
    assert module._build_network("UNEXT_S", {}) == "unext_s"
    assert built["unext"]["num_classes"] == 3
    assert built["unext_s"]["input_channels"] == 1

    with pytest.raises(ValueError, match="Unsupported net_type"):
        module._build_network("unknown-net", {})


def test_sanity_checks_and_sample_name_fallbacks(capsys):
    module = _module_for_direct_methods()

    with pytest.raises(ValueError, match="at least one channel"):
        module._run_pre_normalization_sanity_checks({}, torch.ones(1, 0, 2, 2, 2))

    module._run_pre_normalization_sanity_checks(
        {TRUE_SEG_INDICES: torch.zeros(1, 1, 2, 2, 2, dtype=torch.long)},
        torch.zeros(1, 1, 2, 2, 2),
    )

    assert "sample_0" in capsys.readouterr().out
    assert SegmentationModule._resolve_sample_name(None, 3) == "sample_3"
    class BrokenFilenames:
        def __getitem__(self, index):
            raise IndexError

    assert SegmentationModule._resolve_sample_name(BrokenFilenames(), 0) == "sample_0"
    assert SegmentationModule._resolve_sample_name([["nested-name"]], 0) == "nested-name"


def test_additional_input_processor_identity_and_conv_paths():
    identity_processor = AdditionalInputProcessor(_AdditionalCfg(channels=1))
    assert identity_processor.channel_count == 1
    assert identity_processor(torch.zeros(1, 1, 3, 3, 3)).shape == (1, 1, 3, 3, 3)

    cfg = _AdditionalCfg(channels=2)
    cfg.preprocess_with_conv = True
    conv_processor = AdditionalInputProcessor(cfg)
    assert conv_processor.channel_count == 1
    assert conv_processor(torch.zeros(1, 1, 3, 3, 3)).shape == (1, 1, 3, 3, 3)


def test_training_and_validation_step_delegate_to_shared_step():
    module = _module_for_direct_methods()
    batch = {IMG: torch.zeros(1, 1, 2, 2, 2)}
    calls = []

    def fake_step(received_batch):
        calls.append(received_batch)
        return {"ok": True}

    module._step = fake_step

    assert module.training_step(batch) == {"ok": True}
    assert module.validation_step(batch) == {"ok": True}
    assert calls == [batch, batch]


def test_configure_optimizers_returns_adam_and_exponential_scheduler():
    module = _module_for_direct_methods()
    module._lr = 0.01
    module._weight_decay = 0.001
    module.register_parameter("dummy", torch.nn.Parameter(torch.ones(())))

    optimizers, schedulers = module.configure_optimizers()

    assert len(optimizers) == 1
    assert isinstance(optimizers[0], torch.optim.Adam)
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(0.01)
    assert optimizers[0].param_groups[0]["weight_decay"] == pytest.approx(0.001)
    assert len(schedulers) == 1
    assert isinstance(schedulers[0], torch.optim.lr_scheduler.ExponentialLR)


def test_step_raises_when_no_loss_is_configured():
    module = _module_for_direct_methods()
    module._loss = None

    with pytest.raises(TypeError, match="no loss function"):
        module._step({IMG: torch.zeros(1, 1, 2, 2, 2)})


def test_step_binary_mode_updates_weights_and_returns_predictions(monkeypatch):
    module = _module_for_direct_methods()
    module._num_output_channels = 2
    module._binary_mode = True
    module._smooth_gt_masks = False
    module._augmentations = []
    module.eval()

    class FakeWeightedLoss:
        def __init__(self):
            self.sample_weights = None
            self.batch = None

        def set_sample_label_weights(self, weights):
            self.sample_weights = weights

        def set_batch(self, batch):
            self.batch = batch

    class FakeLoss:
        def __init__(self):
            self.calls = []

        def __call__(self, y_pred, y_true):
            self.calls.append((y_pred.clone(), y_true.clone()))
            return torch.tensor(1.5)

    fake_weighted_loss = FakeWeightedLoss()
    fake_loss = FakeLoss()

    module._weighted_loss = fake_weighted_loss
    module._loss = fake_loss
    module.forward = types.MethodType(lambda self, batch: torch.zeros((1, 1, 2, 2, 2)), module)

    monkeypatch.setattr(model_module, "binarize", lambda tensor: (tensor > 0).to(torch.long))

    batch = {
        IMG: torch.zeros(1, 1, 2, 2, 2),
        TRUE_SEG_INDICES: torch.tensor([[[[[0, 1], [1, 0]], [[0, 0], [1, 1]]]]], dtype=torch.long),
        model_module.SAMPLE_LABEL_WEIGHTS: torch.tensor([0.25]),
    }

    result = module._step(batch)

    assert fake_weighted_loss.sample_weights.equal(torch.tensor([0.25]))
    assert fake_weighted_loss.batch is batch
    assert len(fake_loss.calls) == 1
    y_pred_arg, y_true_arg = fake_loss.calls[0]
    assert y_pred_arg.shape == (1, 1, 2, 2, 2)
    assert y_true_arg.dtype == torch.float32
    assert result[model_module.LOSS].item() == pytest.approx(1.5)
    assert result[model_module.PRED_SEG_PROBS].shape == (1, 1, 2, 2, 2)
    assert result[model_module.PRED_SEG_INDICES].dtype == torch.uint8


def test_smooth_gt_for_loss_keeps_original_values_and_skips_non_5d_inputs():
    module = _module_for_direct_methods()
    module._gaussian_filter = lambda tensor: tensor + 0.25

    non_5d = torch.ones(2, 3)
    assert module._smooth_gt_for_loss(non_5d) is non_5d

    y_true = torch.zeros((1, 2, 2, 2, 2), dtype=torch.float32)
    y_true[0, 0, 0, 0, 1] = 1.0
    y_true[0, 0, 1, 0, 0] = 1.0
    y_true[0, 1, 0, 1, 1] = 1.0
    y_true[0, 1, 1, 1, 0] = 1.0

    smoothed = module._smooth_gt_for_loss(y_true)

    assert smoothed.shape == y_true.shape
    assert torch.all(smoothed >= y_true)
    assert smoothed[0, 0, 0, 0, 0].item() == pytest.approx(0.25)


def test_forward_appends_normalized_context_patch_before_additional_channels(monkeypatch):
    captured = {}

    class CaptureNet(torch.nn.Module):
        def forward(self, tensor):
            captured["tensor"] = tensor.detach().clone()
            return tensor[:, :1]

    monkeypatch.setattr(SegmentationModule, "_build_network", lambda self, net_type, net_kwargs: CaptureNet())
    monkeypatch.setattr(model_module, "normalize_ct_intensities", lambda tensor: tensor + 10)

    module = SegmentationModule(
        lr=0.1,
        num_output_channels=2,
        net_type=NetType.UNEXT_SMALL,
        ignore_empty_channels=False,
        deep_supervision_weight_mode=None,
        using_context_patch_input=True,
        additional_input_channels=[_AdditionalCfg(channels=1)],
    )

    batch = {
        IMG: torch.zeros(1, 1, 2, 2, 2),
        CONTEXT_IMG: torch.ones(1, 1, 2, 2, 2),
        TRUE_SEG_INDICES: torch.zeros(1, 1, 2, 2, 2, dtype=torch.long),
    }

    module(batch)

    tensor = captured["tensor"]
    assert tensor.shape == (1, 4, 2, 2, 2)
    assert torch.equal(tensor[:, 0], torch.full((1, 2, 2, 2), 10.0))
    assert torch.equal(tensor[:, 1], torch.full((1, 2, 2, 2), 11.0))
    assert torch.equal(tensor[:, 2:], torch.ones(1, 2, 2, 2, 2))


def test_forward_requires_context_patch_when_configured(monkeypatch):
    monkeypatch.setattr(SegmentationModule, "_build_network", lambda self, net_type, net_kwargs: _TinyNet())

    module = SegmentationModule(
        lr=0.1,
        num_output_channels=2,
        net_type=NetType.UNEXT_SMALL,
        ignore_empty_channels=False,
        deep_supervision_weight_mode=None,
        using_context_patch_input=True,
    )

    with pytest.raises(ValueError, match="missing 'context-image'"):
        module({IMG: torch.zeros(1, 1, 2, 2, 2)})
