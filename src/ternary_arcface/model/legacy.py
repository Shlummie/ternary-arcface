"""Faithful PyTorch representation of the selected legacy InsightFace R100.

The block topology is the official iresnet100 (3,13,30,3), but the saved
MS1MV2 MXNet checkpoint uses eps=2e-5, dropout=0.4 and RAW RGB input.
Its graph embeds (pixels-127.5)/128. Do not use the modern x/127.5-1
preprocessing for this particular checkpoint. Raw output is 512 dimensions.
"""
import torch
from torch import nn
from .iresnet import IResNet, IBasicBlock


class LegacyR100(IResNet):
    architecture_id = "insightface_legacy_iresnet100_ms1mv2"
    input_contract = "RGB uint8-valued float32 NCHW 112x112; normalization in forward"

    def __init__(self):
        super().__init__(IBasicBlock, [3, 13, 30, 3], dropout=0.4, num_features=512, fp16=False)
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.eps = 2e-5

    def forward(self, pixels):
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 112, 112):
            raise ValueError("Selected R100 requires N x 3 x 112 x 112 aligned RGB pixels")
        x = (pixels.float() - 127.5) * 0.0078125
        # Precision is controlled by the caller's autocast context, avoiding
        # the legacy upstream forward's nested FP16-only autocast context.
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.dropout(torch.flatten(self.bn2(x), 1))
        return self.features(self.fc(x))
