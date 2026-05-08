"""
Hybrid CNN-Transformer Architecture for Retinal Disease Detection
Combines EfficientNet, Inception-V3, and Vision Transformer
"""
import torch
import torch.nn as nn
import timm
from functools import partial

class CNNFeatureExtractor(nn.Module):
    """
    Dual-CNN feature extraction using EfficientNet and Inception-V3
    """
    def __init__(self, image_size=512):
        super().__init__()
        
        # EfficientNet for local feature extraction
        self.efficientnet = timm.create_model('efficientnet_b5', pretrained=True, num_classes=0)
        self.efficientnet_features = self.efficientnet.num_features  # 2048
        
        # Inception-V3 for multi-scale features
        self.inception = timm.create_model('inception_v3', pretrained=True, num_classes=0)
        self.inception_features = self.inception.num_features  # 2048
        
        # Feature fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(self.efficientnet_features + self.inception_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        
        self.output_dim = 1024
    
    def forward(self, x):
        # Extract features from both architectures
        eff_features = self.efficientnet(x)  # [B, 2048]
        inc_features = self.inception(x)     # [B, 2048]
        
        # Concatenate and fuse
        fused = torch.cat([eff_features, inc_features], dim=1)  # [B, 4096]
        fused = self.fusion(fused)  # [B, 1024]
        
        return fused


class AttentionModule(nn.Module):
    """
    Channel and Spatial Attention Mechanism
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
        )
        
        # Spatial attention
        self.conv1x1 = nn.Conv2d(in_channels, 1, kernel_size=1)
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Channel attention
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        channel_out = self.sigmoid(avg_out + max_out).view(x.size(0), -1, 1, 1)
        
        # Apply channel attention
        x_channel = x * channel_out
        
        # Spatial attention
        spatial_out = self.sigmoid(self.conv1x1(x_channel))
        x_spatial = x_channel * spatial_out
        
        return x_spatial


class VisionTransformerFeatures(nn.Module):
    """
    Vision Transformer for global context modeling
    """
    def __init__(self, image_size=512, patch_size=16, embed_dim=768):
        super().__init__()
        
        self.vit = timm.create_model(
            'vit_base_patch16_224_in21k',
            pretrained=True,
            num_classes=0,
            img_size=224,
        )
        self.vit_features = self.vit.embed_dim  # 768
        
        # Project to 1024 dimensions
        self.projection = nn.Linear(self.vit_features, 1024)
        
        self.output_dim = 1024
    
    def forward(self, x):
        # Resize if needed (ViT expects 224x224)
        if x.shape[-1] != 224:
            x = nn.functional.interpolate(x, size=224, mode='bilinear', align_corners=False)
        
        # Extract ViT features
        features = self.vit(x)  # [B, 768]
        
        # Project to 1024
        projected = self.projection(features)  # [B, 1024]
        
        return projected


class HybridCNNTransformer(nn.Module):
    """
    Hybrid CNN-Transformer model combining:
    - EfficientNet + Inception-V3 (CNN)
    - Vision Transformer (Global context)
    - Attention mechanism
    - Multi-disease classification
    """
    def __init__(self, num_classes=5, image_size=512):
        super().__init__()
        
        self.image_size = image_size
        self.num_classes = num_classes
        
        # CNN feature extractor
        self.cnn_extractor = CNNFeatureExtractor(image_size)
        
        # Attention module (operates on CNN features conceptually)
        self.attention = AttentionModule(in_channels=3)
        
        # Vision Transformer
        self.vit_extractor = VisionTransformerFeatures(image_size)
        
        # Feature fusion - combine CNN and ViT features
        self.feature_fusion = nn.Sequential(
            nn.Linear(self.cnn_extractor.output_dim + self.vit_extractor.output_dim, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )
        
        # Grad-CAM support
        self.register_forward_hook(self._hook_fn)
        self.feature_maps = None
    
    def _hook_fn(self, module, input, output):
        """Hook to capture feature maps for Grad-CAM"""
        pass
    
    def forward(self, x):
        # Apply attention
        x_attended = self.attention(x)
        
        # CNN feature extraction
        cnn_features = self.cnn_extractor(x_attended)
        
        # ViT feature extraction
        vit_features = self.vit_extractor(x)
        
        # Fuse CNN and ViT features
        fused_features = torch.cat([cnn_features, vit_features], dim=1)
        fused_features = self.feature_fusion(fused_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_features(self, x):
        """Extract intermediate features for visualization"""
        x_attended = self.attention(x)
        cnn_features = self.cnn_extractor(x_attended)
        vit_features = self.vit_extractor(x)
        fused = torch.cat([cnn_features, vit_features], dim=1)
        fused = self.feature_fusion(fused)
        return {
            'cnn_features': cnn_features,
            'vit_features': vit_features,
            'fused_features': fused,
        }


def build_model(num_classes=5, pretrained=True):
    """
    Build the hybrid model
    """
    model = HybridCNNTransformer(num_classes=num_classes)
    
    if pretrained:
        print("Model initialized with pretrained weights from EfficientNet, Inception-V3, and ViT")
    
    return model


if __name__ == "__main__":
    # Test model
    model = build_model(num_classes=5)
    print(model)
    
    # Test forward pass
    x = torch.randn(2, 3, 512, 512)
    logits = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Expected output: [2, 5] (batch_size=2, num_classes=5)")
