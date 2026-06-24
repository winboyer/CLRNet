import torch
from torch import nn

from clrnet.models.registry import BACKBONES


@BACKBONES.register_module
class TimmBackbone(nn.Module):
    """Backbone wrapper for timm models with feature pyramid outputs.

    This wrapper is intended for transformer/hybrid backbones such as MViTv2.
    It uses timm's features_only interface and optionally projects channels
    to match existing FPN configs.
    """

    def __init__(self,
                 model_name='mvitv2_tiny',
                 pretrained=True,
                 out_indices=(1, 2, 3),
                 project_channels=None,
                 freeze_backbone=False,
                 cfg=None):
        super(TimmBackbone, self).__init__()
        self.cfg = cfg
        self.freeze_backbone = freeze_backbone

        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                'timm is required for TimmBackbone. Please install timm.'
            ) from exc

        self.backbone = timm.create_model(model_name,
                                          pretrained=pretrained,
                                          features_only=True,
                                          out_indices=out_indices)

        in_channels = list(self.backbone.feature_info.channels())

        self.project_layers = None
        if project_channels is not None:
            if len(project_channels) != len(in_channels):
                raise ValueError(
                    'Length mismatch: project_channels={} vs feature maps={}'.
                    format(len(project_channels), len(in_channels)))
            self.project_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(inplace=True),
                ) for in_c, out_c in zip(in_channels, project_channels)
            ])

        if self.freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode=True):
        super(TimmBackbone, self).train(mode)
        if self.freeze_backbone:
            # Keep backbone frozen in eval mode while allowing projection
            # layers and upper modules (neck/head) to train.
            self.backbone.eval()
        return self

    def forward(self, x):
        features = self.backbone(x)
        if isinstance(features, tuple):
            features = list(features)

        if self.project_layers is not None:
            features = [
                proj(feat) for proj, feat in zip(self.project_layers, features)
            ]

        return features
