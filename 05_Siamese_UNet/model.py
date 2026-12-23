"""Siamese U-Net (encodeur ResNet18 partagé) pour la détection de changements."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class Up(nn.Module):
    """Bloc décodeur : agrandissement, concaténation du skip, deux convolutions."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class SiameseUNet(nn.Module):
    """Entrées : images avant et après (N, 3, H, W). Sortie : logits (N, 1, H, W)."""

    def __init__(self, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        self.up4, self.up3 = Up(512, 256, 256), Up(256, 128, 128)
        self.up2, self.up1 = Up(128, 64, 64), Up(64, 64, 32)
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(True), nn.Conv2d(16, 1, 1))

    def encoder(self, x):
        f1 = self.stem(x)
        f2 = self.l1(self.pool(f1))
        f3 = self.l2(f2)
        f4 = self.l3(f3)
        f5 = self.l4(f4)
        return f1, f2, f3, f4, f5

    def forward(self, a, b):
        # Fusion : différence absolue des caractéristiques, à chaque niveau
        d = [(x - y).abs() for x, y in zip(self.encoder(a), self.encoder(b))]
        x = self.up4(d[4], d[3])
        x = self.up3(x, d[2])
        x = self.up2(x, d[1])
        x = self.up1(x, d[0])
        x = F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(x)


if __name__ == "__main__":   # test avec des tenseurs artificiels
    model = SiameseUNet(pretrained=False).eval()
    with torch.no_grad():
        y = model(torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256))
    assert y.shape == (2, 1, 256, 256)
    print("Sortie :", tuple(y.shape))
    print("Paramètres :", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M")
