import torch.nn as nn
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, build_backbone
from detectron2.modeling.backbone.fpn import FPN, LastLevelMaxPool
from detectron2.layers import Conv2d, ShapeSpec

@BACKBONE_REGISTRY.register()
def build_mobilenetv3_small_backbone(cfg, input_shape: ShapeSpec):
    import torchvision.models as models

    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)

    stage1 = nn.Sequential(*model.features[:2])   # ~stride 4
    stage2 = nn.Sequential(*model.features[2:4])  # ~stride 8
    stage3 = nn.Sequential(*model.features[4:6])  # ~stride 16
    stage4 = nn.Sequential(*model.features[6:9])  # ~stride 16
    stage5 = nn.Sequential(*model.features[9:])   # ~stride 32

    class MobileNetV3Backbone(Backbone):
        def __init__(self):
            super().__init__()
            self.stage1 = stage1
            self.stage2 = stage2
            self.stage3 = stage3
            self.stage4 = stage4
            self.stage5 = stage5

            self.extra_p2 = nn.Sequential(
                Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU()
            )

            self.conv_p2 = Conv2d(16, 256, kernel_size=1, bias=False)
            self.conv_p3 = Conv2d(24, 256, kernel_size=1, bias=False)
            self.conv_p4 = Conv2d(48, 256, kernel_size=1, bias=False)
            self.conv_p5 = Conv2d(576, 256, kernel_size=1, bias=False)

        def forward(self, x):
            x = self.stage1(x)
            x_enhanced = self.extra_p2(x)
            p2 = self.conv_p2(x_enhanced)

            x = self.stage2(x)
            p3 = self.conv_p3(x)

            x = self.stage3(x)
            x = self.stage4(x)
            p4 = self.conv_p4(x)

            x = self.stage5(x)
            p5 = self.conv_p5(x)

            return {"p2": p2, "p3": p3, "p4": p4, "p5": p5}

        def output_shape(self):
            return {
                "p2": ShapeSpec(channels=256, stride=4),
                "p3": ShapeSpec(channels=256, stride=8),
                "p4": ShapeSpec(channels=256, stride=16),
                "p5": ShapeSpec(channels=256, stride=32),
            }

    return MobileNetV3Backbone()


@BACKBONE_REGISTRY.register()
def build_mobilenetv3_small_fpn_backbone(cfg, input_shape):
    bottom_up = build_mobilenetv3_small_backbone(cfg, input_shape)
    fpn = FPN(
        bottom_up=bottom_up,
        in_features=["p2", "p3", "p4", "p5"],
        out_channels=256,
        top_block=LastLevelMaxPool(),
        norm=cfg.MODEL.FPN.NORM,
        square_pad=cfg.MODEL.FPN.SQUARE_PAD
    )
    return fpn
