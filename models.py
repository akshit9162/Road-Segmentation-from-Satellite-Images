# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Double Convolution Block
# -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

# -----------------------------
# Standard UNet
# -----------------------------
class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base_filters=32):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = DoubleConv(in_ch, f)
        self.enc2 = DoubleConv(f, f*2)
        self.enc3 = DoubleConv(f*2, f*4)
        self.enc4 = DoubleConv(f*4, f*8)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(f*8, f*16)

        # Decoder
        self.up4 = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(f*16, f*8)

        self.up3 = nn.ConvTranspose2d(f*8, f*4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(f*8, f*4)

        self.up2 = nn.ConvTranspose2d(f*4, f*2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(f*4, f*2)

        self.up1 = nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(f*2, f)

        # Output
        self.final = nn.Conv2d(f, out_ch, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder
        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.final(d1)
        return out  # logits

# -----------------------------
# UNet++
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNetPP(nn.Module):
    def __init__(self, n_classes=1):
        super().__init__()

        nb = [64, 128, 256, 512, 1024]

        self.c0_0 = ConvBlock(3, nb[0])
        self.c1_0 = ConvBlock(nb[0], nb[1])
        self.c2_0 = ConvBlock(nb[1], nb[2])
        self.c3_0 = ConvBlock(nb[2], nb[3])
        self.c4_0 = ConvBlock(nb[3], nb[4])

        self.c0_1 = ConvBlock(nb[0] + nb[1], nb[0])
        self.c1_1 = ConvBlock(nb[1] + nb[2], nb[1])
        self.c2_1 = ConvBlock(nb[2] + nb[3], nb[2])
        self.c3_1 = ConvBlock(nb[3] + nb[4], nb[3])

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.final = nn.Conv2d(nb[0], n_classes, kernel_size=1)

    def forward(self, x):
        x0_0 = self.c0_0(x)
        x1_0 = self.c1_0(self.pool(x0_0))
        x2_0 = self.c2_0(self.pool(x1_0))
        x3_0 = self.c3_0(self.pool(x2_0))
        x4_0 = self.c4_0(self.pool(x3_0))

        x0_1 = self.c0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))
        x1_1 = self.c1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x2_1 = self.c2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))
        x3_1 = self.c3_1(torch.cat([x3_0, self.up(x4_0)], dim=1))

        return self.final(x0_1)
