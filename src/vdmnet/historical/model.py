"""Network architecture (ResidualBlock, UNetSimple).

Copied without modification from training/train_and_evaluate.py, the script that trained
the released model. Do not edit: tests/test_historical_provenance.py checks every
definition against its recorded AST hash.
"""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, 1, 1)   # 3D
        self.gn1   = nn.GroupNorm(8, out_channels)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, 1, 1)  # 3D
        self.gn2   = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout3d(p=0.15)                           # 3D
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, 1),           # 3D
                nn.GroupNorm(8, out_channels))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        skip = self.skip(x)

        x = self.conv1(x)
        x = self.gn1(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.gn2(x)

        x = x + skip
        x = self.leaky_relu(x)
        return x

# in_channels = 2  (b0_norm [1,D,H,W] + t1_norm [1,D,H,W])
class UNetSimple(nn.Module):
    def __init__(self, in_channels=2, out_channels=1):   #  in_channels 2
        super().__init__()
        
        # ENCODER
        self.encoder1 = ResidualBlock(in_channels, 8)
        self.encoder2 = ResidualBlock(8,  16)
        self.encoder3 = ResidualBlock(16, 32)
        self.encoder4 = ResidualBlock(32, 64)
        # Bottleneck
        self.bottleneck = nn.Sequential(ResidualBlock(64, 128), nn.Dropout3d(p=0.2))
        # DECODER
        self.decoder4 = ResidualBlock(128, 64)
        self.decoder3 = ResidualBlock(64,  32)
        self.decoder2 = ResidualBlock(32,  16)
        self.decoder1 = ResidualBlock(16,  8)
        # POOL
        self.pool = nn.MaxPool3d(2)  

        def _up(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose3d(cin, cout, 2, 2),     
                nn.GroupNorm(8, cout),
                nn.LeakyReLU(0.2, inplace=True))
 
        self.upconv4 = _up(128, 64)
        self.upconv3 = _up(64,  32)
        self.upconv2 = _up(32,  16)
        self.upconv1 = _up(16,   8)
        self.output  = nn.Conv3d(8, out_channels, 1)    

    def forward(self, x):  # x: [B, 2, D, H, W]
        #  Encoder
        e1 = self.encoder1(x);  p1 = self.pool(e1)
        e2 = self.encoder2(p1); p2 = self.pool(e2)
        e3 = self.encoder3(p2); p3 = self.pool(e3)
        e4 = self.encoder4(p3); p4 = self.pool(e4)

        #  Bottleneck 
        b = self.bottleneck(p4)    

        #  Decoder 
        d4 = self.decoder4(torch.cat([e4, self.upconv4(b)],  1))
        d3 = self.decoder3(torch.cat([e3, self.upconv3(d4)], 1))
        d2 = self.decoder2(torch.cat([e2, self.upconv2(d3)], 1))
        d1 = self.decoder1(torch.cat([e1, self.upconv1(d2)], 1))
        return self.output(d1)                          # [B, 1, D, H, W]
