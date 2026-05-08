#!/usr/bin/env python3
import argparse
from pathlib import Path
from PIL import Image
import torch
import numpy as np
import cv2
from ml_backend.models import create_stylegan


def preprocess_for_stylegan(image_path: Path):
    image = Image.open(image_path)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize((512, 512), Image.Resampling.LANCZOS)
    image_np = np.array(image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    return image_tensor


def save_image(tensor, output_path: Path):
    img_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), rgb)


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic OCT-style image with StyleGAN')
    parser.add_argument('--input', type=str, default=None, help='Path to source image to condition on')
    parser.add_argument('--output', type=str, default='generated_oct.png', help='Output image file path')
    parser.add_argument('--pretrained', action='store_true', help='Load pretrained StyleGAN weights if available')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    stylegan = create_stylegan(pretrained=args.pretrained, device=device)

    if args.input:
        source_path = Path(args.input)
        if not source_path.exists():
            raise FileNotFoundError(f'Input image not found: {source_path}')
        print(f'Loading source image: {source_path}')
        image_tensor = preprocess_for_stylegan(source_path).to(device)
        with torch.no_grad():
            generated = stylegan.generate_from_image(image_tensor, device=device)
    else:
        with torch.no_grad():
            generated = stylegan.generate_images(batch_size=1, device=device)

    output_path = Path(args.output)
    save_image(generated[0:1], output_path)
    print(f'Generated image saved to: {output_path}')


if __name__ == '__main__':
    main()
