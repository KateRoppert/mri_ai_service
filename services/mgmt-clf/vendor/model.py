import torch.nn as nn
import torch.nn.functional as F


class BinaryLogit(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        y = self.m(x)
        if y.dim() == 5:
            y = F.adaptive_avg_pool3d(y, 1).view(y.size(0), -1)
        return y


def build_model():
    from monai.networks.nets import DenseNet121

    return BinaryLogit(
        DenseNet121(
            spatial_dims=3,
            in_channels=4,
            out_channels=1,
            dropout_prob=0.10,
        )
    )
