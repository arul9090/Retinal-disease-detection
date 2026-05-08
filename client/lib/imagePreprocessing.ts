/**
 * Image Preprocessing Utilities
 * Handles image loading, resizing, normalization
 */

import * as tf from '@tensorflow/tfjs';

/**
 * Load image from File and return as tensor
 */
export async function loadImageFromFile(file: File): Promise<tf.Tensor3D> {
  console.log(`📁 Loading image file: ${file.name}`);

  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = (event) => {
      const img = new Image();

      img.onload = () => {
        console.log(`✓ Image dimensions: ${img.width}x${img.height}`);

        try {
          const tensor = tf.browser.fromPixels(img, 3) as tf.Tensor3D;
          console.log(`✓ Tensor created: shape=${tensor.shape}, dtype=${tensor.dtype}`);
          resolve(tensor);
        } catch (error) {
          reject(new Error(`Failed to create tensor: ${error}`));
        }
      };

      img.onerror = () => {
        reject(new Error('Failed to load image'));
      };

      img.src = event.target?.result as string;
    };

    reader.onerror = () => {
      reject(new Error('Failed to read file'));
    };

    reader.readAsDataURL(file);
  });
}

/**
 * Resize image to target dimensions
 */
export function resizeImage(
  tensor: tf.Tensor3D,
  width: number,
  height: number
): tf.Tensor3D {
  console.log(`🔄 Resizing from ${tensor.shape} to [${height}, ${width}, 3]`);

  const resized = tf.image.resizeBilinear(tensor, [height, width]) as tf.Tensor3D;
  tensor.dispose(); // Free original tensor

  console.log(`✓ Resized: ${resized.shape}`);
  return resized;
}

/**
 * Normalize image pixel values to [0, 1]
 */
export function normalizeImage(tensor: tf.Tensor3D): tf.Tensor3D {
  console.log('📊 Normalizing pixel values...');

  // Cast to float32
  let normalized = tf.cast(tensor, 'float32');

  // Divide by 255 to get [0, 1]
  normalized = tf.div(normalized, tf.scalar(255.0));

  tensor.dispose();

  console.log('✓ Normalized to [0, 1]');
  return normalized;
}

/**
 * Apply ImageNet normalization (standardization)
 * mean = [0.485, 0.456, 0.406]
 * std = [0.229, 0.224, 0.225]
 */
export function standardizeImage(tensor: tf.Tensor3D): tf.Tensor3D {
  console.log('🎨 Applying ImageNet standardization...');

  const mean = tf.tensor3d([0.485, 0.456, 0.406], [1, 1, 3]);
  const std = tf.tensor3d([0.229, 0.224, 0.225], [1, 1, 3]);

  let standardized = tf.cast(tensor, 'float32');
  
  // Normalize to [0, 1]
  standardized = tf.div(standardized, 255.0);
  
  // Apply ImageNet standardization
  standardized = tf.div(tf.sub(standardized, mean), std);

  mean.dispose();
  std.dispose();
  tensor.dispose();

  console.log('✓ Standardized with ImageNet mean/std');
  return standardized;
}

/**
 * Add batch dimension to image tensor
 */
export function addBatchDimension(tensor: tf.Tensor3D): tf.Tensor4D {
  console.log(`📦 Adding batch dimension to ${tensor.shape}`);

  const batched = tf.expandDims(tensor, 0) as tf.Tensor4D;
  tensor.dispose();

  console.log(`✓ Batch dimension added: ${batched.shape}`);
  return batched;
}

/**
 * Complete preprocessing pipeline
 */
export function preprocessImage(
  tensor: tf.Tensor3D,
  inputSize: number = 224,
  normalize: boolean = true,
  standardize: boolean = false
): tf.Tensor4D {
  console.log('🔧 Starting preprocessing pipeline...');
  console.log(`Input shape: ${tensor.shape}`);

  // Step 1: Resize
  let processed = resizeImage(tensor, inputSize, inputSize);

  // Step 2: Normalize to [0, 1]
  if (normalize) {
    processed = normalizeImage(processed);
  }

  // Step 3: Apply ImageNet standardization (optional)
  if (standardize) {
    processed = standardizeImage(processed);
  }

  // Step 4: Add batch dimension
  const batched = addBatchDimension(processed);

  console.log(`✓ Preprocessing complete: ${batched.shape}`);
  return batched;
}

/**
 * Load and preprocess image in one step
 */
export async function loadAndPreprocessImage(
  file: File,
  inputSize: number = 224,
  normalize: boolean = true
): Promise<tf.Tensor4D> {
  console.log('🚀 Loading and preprocessing image...');

  try {
    // Load image
    let tensor = await loadImageFromFile(file);

    // Preprocess
    const processed = preprocessImage(tensor, inputSize, normalize, false);

    console.log('✓ Image ready for model');
    return processed;
  } catch (error) {
    console.error('❌ Preprocessing failed:', error);
    throw error;
  }
}

/**
 * Load image from canvas
 */
export function loadImageFromCanvas(canvas: HTMLCanvasElement): tf.Tensor3D {
  console.log(`📷 Capturing from canvas (${canvas.width}x${canvas.height})`);

  try {
    const tensor = tf.browser.fromPixels(canvas, 3) as tf.Tensor3D;
    console.log(`✓ Canvas captured: ${tensor.shape}`);
    return tensor;
  } catch (error) {
    console.error('❌ Failed to capture canvas:', error);
    throw error;
  }
}

/**
 * Load image from video element
 */
export function loadImageFromVideo(video: HTMLVideoElement): tf.Tensor3D {
  console.log(`🎥 Capturing from video (${video.videoWidth}x${video.videoHeight})`);

  try {
    const tensor = tf.browser.fromPixels(video, 3) as tf.Tensor3D;
    console.log(`✓ Video frame captured: ${tensor.shape}`);
    return tensor;
  } catch (error) {
    console.error('❌ Failed to capture video:', error);
    throw error;
  }
}

/**
 * Cleanup tensor memory
 */
export function disposeTensor(tensor: tf.Tensor): void {
  if (tensor && !tensor.isDisposed) {
    tensor.dispose();
  }
}

/**
 * Cleanup multiple tensors
 */
export function disposeTensors(...tensors: (tf.Tensor | null | undefined)[]): void {
  tensors.forEach(tensor => {
    if (tensor && !tensor.isDisposed) {
      tensor.dispose();
    }
  });
}
