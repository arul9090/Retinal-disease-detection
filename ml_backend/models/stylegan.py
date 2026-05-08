"""
StyleGAN for Synthetic Retinal Image Generation
Used for data augmentation to address class imbalance
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging

logger = logging.getLogger(__name__)


class AdaIN(nn.Module):
    """Adaptive Instance Normalization"""
    def __init__(self, in_channels, style_dim):
        super().__init__()
        self.in_channels = in_channels
        self.style_dim = style_dim
        
        self.instance_norm = nn.InstanceNorm2d(in_channels)
        self.fc_gamma = nn.Linear(style_dim, in_channels)
        self.fc_beta = nn.Linear(style_dim, in_channels)
        
        # Initialize scale and bias
        self.fc_gamma.weight.data.normal_(1, 0.02)
        self.fc_beta.weight.data.normal_(0, 0.02)
    
    def forward(self, x, style):
        """
        Args:
            x: Feature map [B, C, H, W]
            style: Style vector [B, style_dim]
        """
        normalized = self.instance_norm(x)
        
        gamma = self.fc_gamma(style).view(-1, self.in_channels, 1, 1)
        beta = self.fc_beta(style).view(-1, self.in_channels, 1, 1)
        
        return gamma * normalized + beta


class StyleBlock(nn.Module):
    """StyleGAN block with style modulation"""
    def __init__(self, in_channels, out_channels, style_dim, kernel_size=3, use_noise=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_noise = use_noise
        
        # Convolution
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        
        # Style modulation
        self.adain = AdaIN(out_channels, style_dim)
        
        # Noise injection
        if use_noise:
            self.register_buffer('noise_weight', torch.zeros(1, out_channels, 1, 1))
        
        # Activation
        self.activate = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x, style, noise=None):
        """
        Args:
            x: Feature map [B, C, H, W]
            style: Style vector [B, style_dim]
            noise: Optional noise tensor
        """
        # Convolution
        out = self.conv(x)
        
        # Noise injection
        if self.use_noise and noise is not None:
            out = out + self.noise_weight * noise
        
        # Style modulation
        out = self.adain(out, style)
        
        # Activation
        out = self.activate(out)
        
        return out


class StyleGANGenerator(nn.Module):
    """
    StyleGAN Generator for retinal image synthesis
    Generates synthetic retinal fundus images from random latent codes
    """
    def __init__(
        self,
        latent_dim=512,
        image_channels=3,
        num_layers=8,
        fmap_base=512,
        fmap_decay=1.0,
        fmap_min=16,
        fmap_max=512,
        image_size=512,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.image_channels = image_channels
        self.num_layers = num_layers
        self.image_size = image_size
        
        def get_fmap(layer):
            """Calculate feature map size for layer"""
            return int(np.clip(
                fmap_base / (2.0 ** (layer * fmap_decay)),
                fmap_min,
                fmap_max
            ))
        
        # Mapping network (style generation)
        mapping_layers = []
        for i in range(8):
            mapping_layers.extend([
                nn.Linear(latent_dim if i == 0 else latent_dim, latent_dim),
                nn.LeakyReLU(0.2, inplace=True),
            ])
        self.mapping_network = nn.Sequential(*mapping_layers)
        
        # Generator network
        self.initial_constant = nn.Parameter(torch.randn(1, get_fmap(0), 4, 4))
        
        self.style_blocks = nn.ModuleList()
        self.to_rgb = nn.ModuleList()
        
        # Build progressive layers
        for layer in range(num_layers):
            in_channels = get_fmap(layer)
            out_channels = get_fmap(layer + 1)
            
            self.style_blocks.append(StyleBlock(
                in_channels,
                out_channels,
                style_dim=latent_dim,
                kernel_size=3,
                use_noise=True,
            ))
            
            self.to_rgb.append(nn.Conv2d(out_channels, image_channels, kernel_size=1))
        
        logger.info(f"StyleGAN Generator initialized with {num_layers} layers")
    
    def forward(self, latent_code, noise_vectors=None):
        """
        Generate image from latent code
        
        Args:
            latent_code: Random latent vector [B, latent_dim]
            noise_vectors: Optional list of noise tensors for each layer
        
        Returns:
            Generated image [B, 3, image_size, image_size]
        """
        batch_size = latent_code.size(0)
        
        # Map latent code to style
        style = self.mapping_network(latent_code)
        
        # Start with constant
        x = self.initial_constant.expand(batch_size, -1, -1, -1)
        
        # Apply style blocks
        for idx, (style_block, to_rgb) in enumerate(zip(self.style_blocks, self.to_rgb)):
            # Get noise for this layer
            if noise_vectors is not None:
                noise = noise_vectors[idx]
            else:
                noise = torch.randn(batch_size, 1, x.size(-2), x.size(-1), 
                                   device=x.device, dtype=x.dtype)
            
            # Apply style block
            x = style_block(x, style, noise)
            
            # Upsample for next layer
            if idx < len(self.style_blocks) - 1:
                x = F.interpolate(x, scale_factor=2, mode='nearest')
        
        # Final RGB output
        rgb = self.to_rgb[-1](x)
        
        # Normalize to [0, 1]
        image = torch.tanh(rgb) / 2 + 0.5
        
        return image


class StyleGANDiscriminator(nn.Module):
    """
    StyleGAN Discriminator for image classification
    Distinguishes between real and synthetic retinal images
    """
    def __init__(
        self,
        image_channels=3,
        num_layers=8,
        fmap_base=512,
        fmap_decay=1.0,
        fmap_min=16,
        fmap_max=512,
        image_size=512,
        **kwargs,
    ):
        super().__init__()
        
        self.image_channels = image_channels
        self.num_layers = num_layers
        self.image_size = image_size
        
        def get_fmap(layer):
            return int(np.clip(
                fmap_base / (2.0 ** (layer * fmap_decay)),
                fmap_min,
                fmap_max
            ))
        
        # From RGB layer
        self.from_rgb = nn.Conv2d(image_channels, get_fmap(num_layers - 1), kernel_size=1)
        
        # Discriminator blocks
        self.disc_blocks = nn.ModuleList()
        
        for layer in range(num_layers - 1, 0, -1):
            in_channels = get_fmap(layer)
            out_channels = get_fmap(layer - 1)
            
            block = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.disc_blocks.append(block)
        
        # Final layers
        final_channels = get_fmap(0)
        self.final_block = nn.Sequential(
            nn.Conv2d(final_channels, final_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        
        self.classifier = nn.Linear(final_channels, 1)
        
        logger.info(f"StyleGAN Discriminator initialized with {num_layers} layers")
    
    def forward(self, image):
        """
        Classify image as real or fake
        
        Args:
            image: Image tensor [B, 3, image_size, image_size]
        
        Returns:
            Classification score [B, 1]
        """
        # From RGB
        x = self.from_rgb(image)
        
        # Discriminator blocks
        for block in self.disc_blocks:
            x = block(x)
            x = F.avg_pool2d(x, kernel_size=2)
        
        # Final classification
        x = self.final_block(x)
        score = self.classifier(x)
        
        return score


class StyleGAN(nn.Module):
    """
    Complete StyleGAN model for retinal image synthesis
    """
    def __init__(self, config=None):
        super().__init__()
        
        self.config = config or {
            'latent_dim': 512,
            'image_channels': 3,
            'num_layers': 8,
            'fmap_base': 512,
            'fmap_decay': 1.0,
            'fmap_min': 16,
            'fmap_max': 512,
            'image_size': 512,
        }
        
        self.generator = StyleGANGenerator(**self.config)
        self.discriminator = StyleGANDiscriminator(**self.config)
        self.encoder = nn.Sequential(
            nn.Conv2d(self.config['image_channels'], 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, self.config['latent_dim']),
            nn.Tanh(),
        )
    
    def generate_images(self, batch_size, device='cuda'):
        """Generate synthetic retinal images"""
        latent = torch.randn(batch_size, self.config['latent_dim'], device=device)
        with torch.no_grad():
            images = self.generator(latent)
        return images

    def image_to_latent(self, image_tensor):
        """Convert a source image to a latent style vector."""
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        return self.encoder(image_tensor)

    def generate_from_image(self, image_tensor, device='cuda'):
        """Generate a synthetic image conditioned on a source image."""
        image_tensor = image_tensor.to(device)
        latent = self.image_to_latent(image_tensor)
        with torch.no_grad():
            generated = self.generator(latent)
        return generated
    
    def forward(self, real_images):
        """Forward pass for training"""
        batch_size = real_images.size(0)
        device = real_images.device
        
        # Generate fake images
        latent = torch.randn(batch_size, self.config['latent_dim'], device=device)
        fake_images = self.generator(latent)
        
        # Discriminate
        real_scores = self.discriminator(real_images)
        fake_scores = self.discriminator(fake_images.detach())
        
        return {
            'real_scores': real_scores,
            'fake_scores': fake_scores,
            'fake_images': fake_images,
        }


def create_stylegan(config=None, pretrained=False, device='cuda'):
    """Create and optionally load pretrained StyleGAN"""
    from ml_backend.config import STYLEGAN_CHECKPOINT_PATH

    model = StyleGAN(config=config)
    model = model.to(device)

    if pretrained:
        if STYLEGAN_CHECKPOINT_PATH.exists():
            try:
                checkpoint = torch.load(STYLEGAN_CHECKPOINT_PATH, map_location=device)
                model.load_state_dict(checkpoint)
                logger.info(f"Loaded StyleGAN weights from {STYLEGAN_CHECKPOINT_PATH}")
            except Exception as e:
                logger.warning(f"Failed to load StyleGAN checkpoint: {e}")
                logger.warning("Using randomly initialized StyleGAN weights")
        else:
            logger.warning("StyleGAN checkpoint not found, using random initialization")

    return model


if __name__ == "__main__":
    # Test StyleGAN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Creating StyleGAN...")
    stylegan = create_stylegan(device=device)
    
    print("Generating synthetic images...")
    with torch.no_grad():
        synthetic_images = stylegan.generate_images(batch_size=4, device=device)
    
    print(f"Generated images shape: {synthetic_images.shape}")
    print(f"Image range: [{synthetic_images.min():.3f}, {synthetic_images.max():.3f}]")
