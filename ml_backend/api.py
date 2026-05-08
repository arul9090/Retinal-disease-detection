"""
Flask API for Retinal Disease Detection Model Inference
Serves predictions and Grad-CAM visualizations
"""
import os
import io
import random
import base64
from pathlib import Path
import logging
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from ml_backend.models import build_model
from ml_backend.config import DISEASE_CLASSES, MODEL_CONFIG, MODELS_DIR
from ml_backend.utils import GradCAM
from ml_backend.utils.image_enhancement import get_enhancer, RetinalEnhancer

# ── Deterministic / reproducible inference ────────────────────────────────────
_SEED = 42
random.seed(_SEED)
np.random.seed(_SEED)
torch.manual_seed(_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ─────────────────────────────────────────────────────────────────────────────

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask app
app = Flask(__name__)
CORS(app)

# Global model and device
model = None
device = None
gradcam = None
stylegan = None
from typing import Optional as _Optional
enhancer: _Optional[RetinalEnhancer] = None


def load_model():
    """Load trained model and initialise all sub-modules."""
    global model, device, gradcam, stylegan, enhancer

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Build model
    model = build_model(num_classes=len(DISEASE_CLASSES), pretrained=False)

    # Try to load checkpoint
    checkpoint_path = MODELS_DIR / 'best_model.pth'
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded checkpoint from {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")
            logger.info("Using model with pretrained weights only")
    else:
        logger.info("No checkpoint found, using pretrained weights")

    model = model.to(device)
    model.eval()
    gradcam = GradCAM(model)

    # Initialize StyleGAN
    from ml_backend.models import create_stylegan
    try:
        stylegan = create_stylegan(pretrained=True, device=device)
        logger.info("StyleGAN generator initialized")
    except Exception as e:
        logger.warning(f"Failed to initialize StyleGAN: {e}")

    # Initialize Retinal ESRGAN Enhancer
    esrgan_path = MODELS_DIR / 'esrgan_retinal.pth'
    enhancer = get_enhancer(
        device=device,
        esrgan_path=esrgan_path if esrgan_path.exists() else None,
        lite=not torch.cuda.is_available(),   # use full model on GPU, lite on CPU
    )
    logger.info(
        f"RetinalEnhancer ready — ESRGAN {'Lite' if not torch.cuda.is_available() else 'Full'} "
        f"| weights: {'pretrained' if esrgan_path.exists() else 'random (classical pipeline active)'}"
    )

    logger.info("All models loaded successfully")


def _get_image_data():
    """
    Extract raw image bytes/string from the current Flask request.
    Supports both multipart/form-data file uploads and JSON base64 payloads.
    Raises ValueError if no image is found.
    """
    if 'image' in request.files:
        return request.files['image'].read()
    json_body = request.get_json(silent=True) or {}
    if 'image' in json_body:
        return json_body['image']
    raise ValueError('No image provided — send file as multipart or base64 JSON')


def preprocess_image(image_data, enhance: bool = False):
    """
    Preprocess image for model inference.

    Args:
        image_data : bytes or base64 string
        enhance    : if True, run ESRGAN enhancement pipeline first

    Returns:
        Float32 tensor [1, 3, 512, 512] normalised with ImageNet stats.
    """
    try:
        # Handle different input formats
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data))
        elif isinstance(image_data, str):
            try:
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes))
            except Exception:
                image = Image.open(image_data)
        else:
            raise ValueError("Invalid image format")

        image = image.convert('RGB')

        if enhance and enhancer is not None:
            # ESRGAN enhancement: returns PIL at target_size
            image = enhancer.enhance(image)
        else:
            image = image.resize((512, 512), Image.Resampling.LANCZOS)

        # Normalise
        image_np = np.array(image, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        image_np = (image_np - mean) / std
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
        return image_tensor.to(device)

    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        raise


def preprocess_image_for_stylegan(image_data):
    """Preprocess an image for StyleGAN generation."""
    try:
        if isinstance(image_data, bytes):
            image = Image.open(io.BytesIO(image_data))
        elif isinstance(image_data, str):
            try:
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes))
            except Exception:
                image = Image.open(image_data)
        else:
            raise ValueError("Invalid stylegan image format")

        if image.mode != 'RGB':
            image = image.convert('RGB')

        image = image.resize((512, 512), Image.Resampling.LANCZOS)
        image_np = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
        return image_tensor.to(device)
    except Exception as e:
        logger.error(f"Error preprocessing stylegan image: {e}")
        raise


def _tta_transforms(image_tensor):
    """
    Generate test-time augmentation (TTA) variants of the image.
    Returns a list of tensors (original + flips + 90° rotations).
    Deterministic — no random ops, so same image → same variants every time.
    """
    variants = [
        image_tensor,                                                  # original
        torch.flip(image_tensor, dims=[3]),                            # horizontal flip
        torch.flip(image_tensor, dims=[2]),                            # vertical flip
        torch.rot90(image_tensor, k=1, dims=[2, 3]),                   # 90°
        torch.rot90(image_tensor, k=3, dims=[2, 3]),                   # 270°
    ]
    return variants


def predict(image_tensor, use_tta=True):
    """
    Make prediction with optional Test-Time Augmentation (TTA).
    TTA averages probabilities over multiple deterministic image variants
    so the same photo always returns the same answer and accuracy improves.

    Args:
        image_tensor: Preprocessed image tensor [1, 3, 512, 512]
        use_tta: Whether to use test-time augmentation (default True)

    Returns:
        Predictions and confidences
    """
    model.eval()
    with torch.no_grad():
        if use_tta:
            variants = _tta_transforms(image_tensor)
            all_probs = []
            for v in variants:
                out = model(v)
                all_probs.append(F.softmax(out, dim=1))
            # Average probabilities across all TTA variants
            probs = torch.stack(all_probs, dim=0).mean(dim=0)
        else:
            outputs = model(image_tensor)
            probs = F.softmax(outputs, dim=1)

        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

    # Get all class probabilities
    class_probs = probs[0].cpu().numpy()
    predictions = {
        DISEASE_CLASSES[i]: float(class_probs[i])
        for i in range(len(DISEASE_CLASSES))
    }

    return {
        'predicted_class': DISEASE_CLASSES[pred_class],
        'confidence': confidence,
        'class_probabilities': predictions,
        'class_id': pred_class,
    }


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'enhancer_loaded': enhancer is not None,
        'esrgan_mode': ('lite' if (enhancer and enhancer.lite) else 'full') if enhancer else 'unavailable',
        'device': str(device),
    })


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Main prediction endpoint.
    Optionally runs ESRGAN enhancement before classification.

    Expects  (multipart OR JSON):
        image          : image file / base64 string
        enhance (bool) : set true to apply ESRGAN before inference (default false)

    Returns:
        prediction, confidence, class_probabilities, enhanced (bool flag)
    """
    try:
        image_data = _get_image_data()
        json_body  = request.get_json(silent=True) or {}
        do_enhance = str(json_body.get('enhance', 'false')).lower() == 'true'

        image_tensor = preprocess_image(image_data, enhance=do_enhance)
        predictions  = predict(image_tensor)

        return jsonify({
            'success': True,
            'prediction': predictions['predicted_class'],
            'confidence': float(predictions['confidence']),
            'class_probabilities': predictions['class_probabilities'],
            'enhanced': do_enhance,
            'timestamp': datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict-with-gradcam', methods=['POST'])
def api_predict_with_gradcam():
    """
    Prediction with Grad-CAM visualization
    
    Returns:
        - predictions: Class probabilities
        - gradcam_heatmap: Base64 encoded heatmap
        - overlay_image: Base64 encoded overlay
    """
    try:
        # Get image
        if 'image' not in request.files and 'image' not in request.json:
            return jsonify({'error': 'No image provided'}), 400
        
        if 'image' in request.files:
            image_file = request.files['image']
            image_data = image_file.read()
        else:
            image_data = request.json.get('image')
        
        # Preprocess
        image_tensor = preprocess_image(image_data)
        
        # Predict
        predictions = predict(image_tensor)
        
        # Generate Grad-CAM
        target_class = predictions['class_id']
        heatmap = gradcam.generate(image_tensor, target_class=target_class)
        
        # Denormalize original image for visualization
        image_np = image_tensor[0].permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
        image_np = np.clip(image_np, 0, 1)
        
        # Create overlay
        overlay = GradCAM.overlay_heatmap(image_np, heatmap, alpha=0.5)
        
        # Convert to base64
        def image_to_base64(img):
            if img.max() > 1:
                img = (img / 255.0).astype(np.uint8)
            else:
                img = (img * 255).astype(np.uint8)
            
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            _, buffer = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            return base64.b64encode(buffer).decode()
        
        heatmap_b64 = image_to_base64((heatmap * 255).astype(np.uint8))
        overlay_b64 = image_to_base64(overlay)
        
        return jsonify({
            'success': True,
            'prediction': predictions['predicted_class'],
            'confidence': float(predictions['confidence']),
            'class_probabilities': predictions['class_probabilities'],
            'gradcam_heatmap': heatmap_b64,
            'overlay_image': overlay_b64,
            'timestamp': datetime.now().isoformat(),
        })
    
    except Exception as e:
        logger.error(f"Grad-CAM prediction error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_name': 'Hybrid CNN-Transformer',
        'num_classes': len(DISEASE_CLASSES),
        'classes': DISEASE_CLASSES,
        'input_size': MODEL_CONFIG['image_size'],
        'architecture': {
            'feature_extractor': ['EfficientNet B5', 'Inception-V3'],
            'global_context': 'Vision Transformer (ViT)',
            'attention': 'Channel & Spatial Attention',
            'classifier': 'Multi-layer Perceptron',
        },
        'explainability': 'Grad-CAM',
    })


@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Get list of detectable diseases"""
    return jsonify({
        'diseases': DISEASE_CLASSES,
        'count': len(DISEASE_CLASSES),
    })


@app.route('/api/enhance', methods=['POST'])
def api_enhance():
    """
    Retinal Image Enhancement endpoint.

    Applies the full ESRGAN + classical pipeline and returns the enhanced
    image as a base64-encoded PNG — useful for the frontend preview.

    Accepts (multipart OR JSON):
        image : retinal fundus image file / base64 string

    Returns:
        enhanced_image  : base64 PNG of the enhanced image
        enhancement_info: dict describing which stages were applied
    """
    try:
        image_data = _get_image_data()

        if enhancer is None:
            return jsonify({'error': 'Enhancer not initialised'}), 503

        enhanced_b64 = enhancer.enhance_to_base64(image_data)

        return jsonify({
            'success': True,
            'enhanced_image': enhanced_b64,
            'enhancement_info': {
                'clahe': True,
                'green_channel_eq': True,
                'unsharp_masking': True,
                'esrgan': enhancer._esrgan_model is not None,
                'esrgan_mode': 'lite' if enhancer.lite else 'full',
                'scale': enhancer._esrgan_model.scale if enhancer._esrgan_model else None,
                'target_size': enhancer.target_size,
            },
            'timestamp': datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error(f"Enhancement error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict-enhanced', methods=['POST'])
def api_predict_enhanced():
    """
    One-shot ESRGAN-enhanced prediction with Grad-CAM.

    Enhances the image first with ESRGAN + classical pipeline, then runs
    the classifier and Grad-CAM on the enhanced input.  The response
    includes the enhanced image preview so the UI can show before/after.

    Accepts (multipart OR JSON):
        image : retinal fundus image file / base64 string

    Returns:
        prediction, confidence, class_probabilities,
        enhanced_image (base64), gradcam_overlay (base64)
    """
    try:
        image_data = _get_image_data()

        if enhancer is None:
            return jsonify({'error': 'Enhancer not initialised'}), 503

        # Enhance — returns PIL
        enhanced_pil = enhancer.enhance(image_data)

        # Base64 for preview
        import io as _io
        buf = _io.BytesIO()
        enhanced_pil.save(buf, format='PNG')
        enhanced_b64 = base64.b64encode(buf.getvalue()).decode()

        # Tensor for classifier
        image_tensor = preprocess_image(enhanced_pil, enhance=False)

        # Predict with TTA
        predictions = predict(image_tensor)

        # Grad-CAM on enhanced image
        target_class = predictions['class_id']
        heatmap = gradcam.generate(image_tensor, target_class=target_class)

        img_np = image_tensor[0].permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img_np = np.clip(img_np * std + mean, 0, 1)
        overlay = GradCAM.overlay_heatmap(img_np, heatmap, alpha=0.5)

        def _to_b64(arr):
            if arr.max() <= 1.0:
                arr = (arr * 255).astype(np.uint8)
            _, buf = cv2.imencode('.png', cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            return base64.b64encode(buf).decode()

        return jsonify({
            'success': True,
            'prediction': predictions['predicted_class'],
            'confidence': float(predictions['confidence']),
            'class_probabilities': predictions['class_probabilities'],
            'enhanced_image': enhanced_b64,
            'gradcam_overlay': _to_b64(overlay),
            'enhancement_info': {
                'clahe': True,
                'esrgan': enhancer._esrgan_model is not None,
                'esrgan_mode': 'lite' if enhancer.lite else 'full',
            },
            'timestamp': datetime.now().isoformat(),
        })

    except Exception as e:
        logger.error(f"Enhanced-prediction error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/generate-synthetic', methods=['POST'])
def generate_synthetic():
    """
    Generate synthetic retinal images using StyleGAN
    """
    try:
        num_images = request.json.get('count', 1)
        num_images = min(max(1, num_images), 4) # Limit to 1-4

        source_image_data = None
        if 'source_image' in request.files:
            source_image_data = request.files['source_image'].read()
        elif request.json and request.json.get('source_image'):
            source_image_data = request.json.get('source_image')

        if stylegan is None:
            return jsonify({'error': 'StyleGAN not initialized'}), 503

        if source_image_data is not None:
            images = stylegan.generate_from_image(preprocess_image_for_stylegan(source_image_data), device=device)
        else:
            images = stylegan.generate_images(batch_size=num_images, device=device)

        # Convert to base64
        results = []
        for i in range(images.size(0)):
            img_np = images[i].permute(1, 2, 0).cpu().numpy()
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)

            _, buffer = cv2.imencode('.png', cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
            img_b64 = base64.b64encode(buffer).decode()
            results.append(img_b64)

        return jsonify({
            'success': True,
            'images': results,
            'count': len(results),
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Synthesis error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


def create_app():
    """Create Flask app with model loaded"""
    load_model()
    return app


if __name__ == '__main__':
    app = create_app()
    logger.info("Starting Flask API server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
