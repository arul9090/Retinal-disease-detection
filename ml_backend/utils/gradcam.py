"""
Grad-CAM (Gradient-weighted Class Activation Map) for model explainability
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt


class GradCAM:
    """
    Grad-CAM implementation for CNN feature visualization
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or 'cnn_extractor'
        self.gradients = None
        self.activations = None
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Register hooks on target layer
        target = self._get_target_layer(self.model)
        if target is not None:
            target.register_forward_hook(forward_hook)
            target.register_full_backward_hook(backward_hook)
    
    def _get_target_layer(self, model):
        """Get target layer by name"""
        for name, module in model.named_modules():
            if self.target_layer in name:
                return module
        return None
    
    def generate(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_image: Input tensor [1, 3, H, W]
            target_class: Target class index (if None, uses predicted class)
        
        Returns:
            heatmap: Grad-CAM heatmap [H, W]
        """
        batch_size, _, height, width = input_image.size()
        
        # Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()
        
        # Compute Grad-CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Compute weights
        weights = gradients.mean(dim=[1, 2])  # [C]
        
        # Compute weighted activation
        heatmap = torch.zeros(activations.shape[1], activations.shape[2])
        for i in range(activations.shape[0]):
            heatmap += weights[i] * activations[i]
        
        # ReLU and normalize
        heatmap = F.relu(heatmap)
        heatmap = heatmap / (heatmap.max() + 1e-8)
        
        return heatmap.cpu().numpy()
    
    @staticmethod
    def overlay_heatmap(image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            image: Original image (normalized, [0, 1])
            heatmap: Grad-CAM heatmap [H, W]
            alpha: Blend factor
            colormap: OpenCV colormap
        
        Returns:
            Overlay image
        """
        # Denormalize image if needed
        if image.max() <= 1:
            image = (image * 255).astype(np.uint8)
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        # Resize heatmap to match image
        h, w = image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_resized = (heatmap_resized * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_color = cv2.applyColorMap(heatmap_resized, colormap)
        
        # Blend
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
        
        return overlay


class IntegratedGradients:
    """
    Integrated Gradients for model interpretation
    """
    def __init__(self, model):
        self.model = model
    
    def generate(self, input_image, baseline=None, steps=50, target_class=None):
        """
        Generate Integrated Gradients
        
        Args:
            input_image: Input tensor [1, 3, H, W]
            baseline: Baseline image (default: black image)
            steps: Number of integration steps
            target_class: Target class
        
        Returns:
            Attribution map [H, W]
        """
        if baseline is None:
            baseline = torch.zeros_like(input_image)
        
        # Get target class
        with torch.no_grad():
            output = self.model(input_image)
            if target_class is None:
                target_class = output.argmax(dim=1).item()
        
        # Generate interpolated images
        accumulated_grads = torch.zeros_like(input_image)
        
        for step in range(steps):
            # Linear interpolation
            alpha = step / steps
            interpolated = baseline + alpha * (input_image - baseline)
            interpolated.requires_grad_(True)
            
            # Forward pass
            output = self.model(interpolated)
            target_score = output[0, target_class]
            
            # Backward pass
            self.model.zero_grad()
            target_score.backward()
            
            # Accumulate gradients
            accumulated_grads += interpolated.grad / steps
        
        # Compute attribution
        attribution = (input_image - baseline) * accumulated_grads
        attribution = attribution.squeeze().sum(dim=0)  # Sum across channels
        
        return attribution.cpu().detach().numpy()


def visualize_gradcam(image, model, class_names, save_path=None):
    """
    Visualize Grad-CAM for an image
    
    Args:
        image: Input image tensor [1, 3, H, W]
        model: Model
        class_names: List of class names
        save_path: Path to save visualization
    """
    gradcam = GradCAM(model)
    heatmap = gradcam.generate(image)
    
    # Denormalize image
    image_np = image[0].permute(1, 2, 0).cpu().numpy()
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    overlay = GradCAM.overlay_heatmap(image_np, heatmap)
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
