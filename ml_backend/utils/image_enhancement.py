"""
Retinal Image Enhancement Pipeline
====================================
Combines classical pre-processing with deep ESRGAN super-resolution to
enhance low-quality fundus photographs before disease classification.

Enhancement stages (applied in order):
  1. Green-channel extraction   — retinal vessels are most visible in green
  2. CLAHE                      — adaptive histogram equalisation
  3. Unsharp masking            — crisp vessel/disc edges
  4. Colour restoration         — blend enhanced luminance back into RGB
  5. ESRGAN upsampling          — deep SR for fine-detail recovery
  6. Resize to target           — bring to classifier input size (512×512)

All operations are deterministic (no random noise) so the same image
always produces the same enhanced output.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classical retinal pre-processing helpers
# ---------------------------------------------------------------------------

def _clahe_green_channel(image_bgr: np.ndarray,
                          clip_limit: float = 2.0,
                          tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE on the green channel (most informative for retinal vessels)
    and blend back into the full BGR image.

    Args:
        image_bgr  : uint8 BGR image [H, W, 3]
        clip_limit : CLAHE clip threshold (2.0 standard for retinal)
        tile_grid  : CLAHE tile size

    Returns:
        Enhanced BGR uint8 image.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_ch)

    lab_enhanced = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def _unsharp_mask(image_bgr: np.ndarray,
                  sigma: float = 1.0,
                  strength: float = 1.5) -> np.ndarray:
    """
    Unsharp masking to sharpen fine retinal features (vessels, drusen).
    strength=1.5 is gentle — avoids artefact amplification.
    """
    blur = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(image_bgr, 1 + strength, blur, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _green_channel_equalize(image_bgr: np.ndarray) -> np.ndarray:
    """
    Boost the green channel with histogram equalisation.
    Retinal vessels have highest contrast in the green channel.
    """
    b, g, r = cv2.split(image_bgr)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g_eq = clahe.apply(g)
    return cv2.merge([b, g_eq, r])


def classical_enhance(image_bgr: np.ndarray,
                       clahe_clip: float = 2.0,
                       unsharp_strength: float = 1.2) -> np.ndarray:
    """
    Full classical enhancement pipeline for retinal fundus images.

    Applies:
      • LAB-space CLAHE (preserves colour while boosting contrast)
      • Green-channel targeted equalisation
      • Unsharp masking

    Args:
        image_bgr        : uint8 BGR input
        clahe_clip       : CLAHE clip limit
        unsharp_strength : Unsharp mask weight

    Returns:
        Enhanced uint8 BGR image (same size as input).
    """
    img = _clahe_green_channel(image_bgr, clip_limit=clahe_clip)
    img = _green_channel_equalize(img)
    img = _unsharp_mask(img, sigma=1.0, strength=unsharp_strength)
    return img


# ---------------------------------------------------------------------------
# ESRGAN-based deep enhancement
# ---------------------------------------------------------------------------

class RetinalEnhancer:
    """
    Full retinal image enhancement pipeline.

    Usage::

        enhancer = RetinalEnhancer(device='cpu', lite=True)
        enhanced_pil = enhancer.enhance(raw_pil_image)

    The ESRGAN model is loaded lazily on first call.
    If no pretrained ESRGAN weights exist, the classical pipeline still runs
    (CLAHE + unsharp) giving meaningful improvement without deep SR.
    """

    def __init__(
        self,
        device: Union[str, torch.device] = 'cpu',
        esrgan_path: Optional[Path] = None,
        lite: bool = True,
        target_size: int = 512,
        use_esrgan: bool = True,
        clahe_clip: float = 2.0,
        unsharp_strength: float = 1.2,
    ):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.target_size = target_size
        self.esrgan_path = esrgan_path
        self.lite = lite
        self.use_esrgan = use_esrgan
        self.clahe_clip = clahe_clip
        self.unsharp_strength = unsharp_strength

        self._esrgan_model: Optional[torch.nn.Module] = None
        self._esrgan_loaded = False

    # ------------------------------------------------------------------
    # Lazy ESRGAN loading
    # ------------------------------------------------------------------

    def _load_esrgan(self) -> None:
        if self._esrgan_loaded:
            return
        try:
            from ml_backend.models.esrgan import create_esrgan
            self._esrgan_model = create_esrgan(
                lite=self.lite,
                pretrained_path=self.esrgan_path,
                device=self.device,
            )
            logger.info(
                f"RetinalESRGAN ({'Lite' if self.lite else 'Full'}) loaded "
                f"on {self.device}"
                + (f" from {self.esrgan_path}" if self.esrgan_path else
                   " (random weights — enhance with classical pipeline + SR architecture)")
            )
        except Exception as exc:
            logger.warning(f"ESRGAN load failed ({exc}); using classical pipeline only.")
            self._esrgan_model = None
        self._esrgan_loaded = True

    # ------------------------------------------------------------------
    # Image I/O helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
        rgb = np.array(pil_img.convert('RGB'), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    @staticmethod
    def _bgr_to_tensor(bgr: np.ndarray) -> torch.Tensor:
        """Convert uint8 BGR [H,W,3] → float32 tensor [1,3,H,W] in [0,1]."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
        return t

    @staticmethod
    def _tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
        """Convert float32 tensor [1,3,H,W] in [0,1] → uint8 BGR [H,W,3]."""
        arr = t.squeeze(0).permute(1, 2, 0).cpu().numpy()
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------------
    # Core enhancement
    # ------------------------------------------------------------------

    def enhance(self, image: Union[Image.Image, np.ndarray, bytes]) -> Image.Image:
        """
        Enhance a retinal fundus image.

        Accepts PIL Image, numpy BGR uint8, or raw bytes.
        Returns PIL Image at `target_size × target_size`.

        Enhancement stages:
          1. Classical (CLAHE + unsharp masking) — always applied
          2. ESRGAN deep super-resolution        — applied when available
          3. Resize to target_size               — normalise output shape
        """
        # --- Decode input ---
        if isinstance(image, bytes):
            pil = Image.open(io.BytesIO(image)).convert('RGB')
        elif isinstance(image, np.ndarray):
            pil = self._bgr_to_pil(image)
        else:
            pil = image.convert('RGB')

        bgr = self._pil_to_bgr(pil)

        # --- Stage 1: Classical pre-processing ---
        enhanced_bgr = classical_enhance(
            bgr,
            clahe_clip=self.clahe_clip,
            unsharp_strength=self.unsharp_strength,
        )

        # --- Stage 2: ESRGAN deep SR ---
        if self.use_esrgan:
            self._load_esrgan()

            if self._esrgan_model is not None:
                try:
                    enhanced_bgr = self._apply_esrgan(enhanced_bgr)
                except Exception as exc:
                    logger.warning(f"ESRGAN inference failed ({exc}); skipping SR.")

        # --- Stage 3: Resize to target_size ---
        result_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        pil_out = Image.fromarray(result_rgb).resize(
            (self.target_size, self.target_size),
            Image.Resampling.LANCZOS,
        )
        return pil_out

    def _apply_esrgan(self, bgr: np.ndarray) -> np.ndarray:
        """Run ESRGAN on a BGR uint8 image, return BGR uint8."""
        # Determine if we need to downsample first (ESRGAN upscales ×2 or ×4)
        h, w = bgr.shape[:2]
        scale = self._esrgan_model.scale  # type: ignore[union-attr]

        # Feed at ≤ 512 to avoid OOM; the SR output will be scale×
        feed_size = min(512, max(h, w))
        if h > feed_size or w > feed_size:
            bgr_feed = cv2.resize(bgr, (feed_size, feed_size),
                                  interpolation=cv2.INTER_AREA)
        else:
            bgr_feed = bgr

        tensor = self._bgr_to_tensor(bgr_feed).to(self.device)

        with torch.no_grad():
            sr_tensor = self._esrgan_model(tensor)

        sr_bgr = self._tensor_to_bgr(sr_tensor)
        return sr_bgr

    # ------------------------------------------------------------------
    # Convenience: enhance + return as base64 for API
    # ------------------------------------------------------------------

    def enhance_to_base64(
        self, image: Union[Image.Image, np.ndarray, bytes]
    ) -> str:
        """
        Enhance and encode the result as a PNG base64 string.
        Useful for returning enhanced previews from the Flask API.
        """
        import base64
        enhanced_pil = self.enhance(image)
        buf = io.BytesIO()
        enhanced_pil.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()

    # ------------------------------------------------------------------
    # Convenience: enhance → model-ready tensor
    # ------------------------------------------------------------------

    def enhance_to_tensor(
        self,
        image: Union[Image.Image, np.ndarray, bytes],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Enhance and return a normalised tensor ready for the classifier.

        Returns:
            Float32 tensor [1, 3, 512, 512] normalised with ImageNet stats.
        """
        pil = self.enhance(image)
        arr = np.array(pil, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr  = (arr - mean) / std
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return t.to(device or self.device)


# ---------------------------------------------------------------------------
# Singleton accessor (for reuse across API requests)
# ---------------------------------------------------------------------------
_enhancer_instance: Optional[RetinalEnhancer] = None


def get_enhancer(
    device: Union[torch.device, str] = 'cpu',
    esrgan_path: Optional[Path] = None,
    lite: bool = True,
) -> RetinalEnhancer:
    """Return a module-level singleton RetinalEnhancer (lazy init)."""
    global _enhancer_instance
    if _enhancer_instance is None:
        _enhancer_instance = RetinalEnhancer(
            device=device,
            esrgan_path=esrgan_path,
            lite=lite,
        )
    return _enhancer_instance
