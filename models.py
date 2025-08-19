import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class CNNBlock(nn.Module):
    """Basic CNN convolutional block for feature extraction."""
    def __init__(self, in_channels, out_channels):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class TransformerBlock(nn.Module):
    """Transformer block for global context."""
    def __init__(self, embed_dim, num_heads=8, dim_feedforward=2048):
        super(TransformerBlock, self).__init__()
        encoder_layer = TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=dim_feedforward)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        # Flatten spatial dims for transformer input: (B, C, H, W) -> (B*H*W, C)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(2, 0, 1)  # (H*W, B, C)
        x = self.transformer(x)
        x = x.permute(1, 2, 0).view(B, C, H, W)  # Back to (B, C, H, W)
        return x

class HybridCNNTransformer(nn.Module):
    """Hybrid CNN-Transformer model for segmentation (U-Net like)."""
    def __init__(self, in_channels=3, num_classes=1):  # in_channels=3 after Pauli decomposition
        super(HybridCNNTransformer, self).__init__()
        # Encoder: CNN blocks + Transformer
        self.enc1 = CNNBlock(in_channels, 64)
        self.enc2 = CNNBlock(64, 128)
        self.enc3 = CNNBlock(128, 256)
        self.transformer = TransformerBlock(embed_dim=256)
        
        # Decoder: Upsample and CNN blocks
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = CNNBlock(128 + 128, 128)  # Skip connection
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = CNNBlock(64 + 64, 64)
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)
        self.sigmoid = nn.Sigmoid()  # For binary segmentation (flood/no-flood)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e1_pool = F.max_pool2d(e1, 2)
        e2 = self.enc2(e1_pool)
        e2_pool = F.max_pool2d(e2, 2)
        e3 = self.enc3(e2_pool)
        t = self.transformer(e3)  # Apply transformer at bottleneck
        
        # Decoder with skip connections
        d1 = self.up1(t)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.dec1(d1)
        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)
        out = self.final(d2)
        return self.sigmoid(out)''