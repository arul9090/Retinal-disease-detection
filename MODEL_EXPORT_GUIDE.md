# Model Export Guide - PyTorch to TensorFlow.js

This guide explains how to convert your trained PyTorch model to TensorFlow.js format for web-based inference.

## Overview

After training your model using `train_real_data.py`, you need to:
1. Convert PyTorch model to ONNX format
2. Convert ONNX to TensorFlow
3. Convert TensorFlow to TensorFlow.js
4. Place model files in `public/model/` directory

## Step 1: Install Conversion Tools

```bash
# Install ONNX and conversion utilities
pip install onnx onnx-tf onnxruntime tf2onnx

# Install TensorFlow (if not already installed)
pip install tensorflow

# Install TensorFlow.js converter
npm install -g @tensorflow/tfjs-converter
```

## Step 2: Convert PyTorch to ONNX

Create a file `convert_to_onnx.py`:

```python
import torch
from ml_backend.models import build_model

# Load trained PyTorch model
print("Loading PyTorch model...")
model = build_model(num_classes=5, pretrained=False)

# Load checkpoint
checkpoint = torch.load('models/best_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Create dummy input
dummy_input = torch.randn(1, 3, 224, 224)

# Export to ONNX
print("Exporting to ONNX...")
torch.onnx.export(
    model,
    dummy_input,
    'retinal_model.onnx',
    input_names=['image'],
    output_names=['predictions'],
    opset_version=12,
    do_constant_folding=True,
    verbose=False
)

print("✓ ONNX model exported: retinal_model.onnx")
```

Run it:
```bash
python convert_to_onnx.py
```

Expected output: `retinal_model.onnx` file

## Step 3: Convert ONNX to TensorFlow

Create a file `convert_to_tensorflow.py`:

```python
import onnx
from onnx_tf.backend import prepare

print("Loading ONNX model...")
onnx_model = onnx.load('retinal_model.onnx')

print("Converting to TensorFlow...")
tf_rep = prepare(onnx_model)

print("Exporting TensorFlow model...")
tf_rep.export_graph('retinal_model_tf')

print("✓ TensorFlow model exported to: retinal_model_tf/")
```

Run it:
```bash
python convert_to_tensorflow.py
```

Expected output: `retinal_model_tf/` directory with TensorFlow SavedModel format

## Step 4: Convert TensorFlow to TensorFlow.js

```bash
# Convert TensorFlow SavedModel to TensorFlow.js
tensorflowjs_converter \
  --input_format tf_saved_model \
  retinal_model_tf \
  ./public/model

echo "✓ Model converted to TensorFlow.js"
```

This creates:
- `public/model/model.json` - Model architecture and weights metadata
- `public/model/group1-shard*.bin` - Model weight files

## Step 5: Verify Model Files

Check that you have:

```
public/
└── model/
    ├── model.json              (Architecture)
    ├── group1-shard1of1.bin   (Weights)
    └── weights.json            (Optional metadata)
```

## Step 6: Test in Browser

The web app will automatically:
1. Load `model.json` using TensorFlow.js
2. Download weight shards on demand
3. Run inference on uploaded images

Test by:
1. Opening the Detection page
2. Checking browser console for logs
3. Looking for: `✓ Model loaded successfully!`

## Complete Conversion Script

Create `convert_model_complete.py` to automate all steps:

```python
#!/usr/bin/env python3
"""
Complete model conversion pipeline
PyTorch → ONNX → TensorFlow → TensorFlow.js
"""
import os
import subprocess
import torch
from ml_backend.models import build_model
import onnx
from onnx_tf.backend import prepare

print("="*60)
print("MODEL CONVERSION PIPELINE")
print("="*60)

# Step 1: Load PyTorch model
print("\n1️⃣  Loading PyTorch model...")
model = build_model(num_classes=5, pretrained=False)
checkpoint = torch.load('models/best_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("✓ PyTorch model loaded")

# Step 2: Export to ONNX
print("\n2️⃣  Converting to ONNX...")
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    'retinal_model.onnx',
    input_names=['image'],
    output_names=['predictions'],
    opset_version=12,
)
print("✓ ONNX model exported")

# Step 3: Convert to TensorFlow
print("\n3️⃣  Converting to TensorFlow...")
onnx_model = onnx.load('retinal_model.onnx')
tf_rep = prepare(onnx_model)
tf_rep.export_graph('retinal_model_tf')
print("✓ TensorFlow model exported")

# Step 4: Convert to TensorFlow.js
print("\n4️⃣  Converting to TensorFlow.js...")
cmd = [
    'tensorflowjs_converter',
    '--input_format', 'tf_saved_model',
    'retinal_model_tf',
    './public/model'
]
subprocess.run(cmd, check=True)
print("✓ TensorFlow.js model created")

# Verify
print("\n" + "="*60)
print("VERIFICATION")
print("="*60)
model_files = os.listdir('./public/model')
print(f"Files in public/model/:")
for f in model_files:
    size = os.path.getsize(f'./public/model/{f}') / (1024*1024)
    print(f"  - {f} ({size:.2f} MB)")

print("\n✅ CONVERSION COMPLETE!")
print("Model is ready for web inference")
```

Run it:
```bash
python convert_model_complete.py
```

## Troubleshooting

### "ONNX export failed"
```python
# Try with simpler opset version
torch.onnx.export(..., opset_version=11)
```

### "TensorFlow conversion failed"
```bash
# Install specific versions
pip install onnx==1.12.0 onnx-tf==1.10.0
```

### "Model loads but predictions are wrong"
1. Check input preprocessing matches training
2. Verify model input/output shapes
3. Test with known images

### "Model file too large"
```bash
# Use quantization to reduce size
tensorflowjs_converter \
  --quantize_uint8 \
  --input_format tf_saved_model \
  retinal_model_tf \
  ./public/model
```

## Testing Conversion

Create `test_model.py` to verify:

```python
import tensorflow as tf

# Load TensorFlow model
model = tf.saved_model.load('retinal_model_tf')
print("Model inputs:", list(model.signatures['serving_default'].inputs.keys()))
print("Model outputs:", list(model.signatures['serving_default'].outputs.keys()))

# Test inference
import numpy as np
test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
predictions = model(test_input)
print("Predictions shape:", predictions.shape)
print("✓ Model works!")
```

## Model Structure in Web App

The web app uses these files:

```typescript
// In client/lib/modelService.ts
const modelPath = '/model/model.json';
const model = await tf.loadGraphModel(modelPath);

// TensorFlow.js automatically downloads:
// - model.json (metadata)
// - group1-shard1of1.bin (weights)
```

## Performance Tips

1. **Quantization**: Reduces model size by 4x
   ```bash
   tensorflowjs_converter --quantize_uint8 ...
   ```

2. **Sharding**: Split weights into multiple files
   ```bash
   tensorflowjs_converter --weight_shard_size 10485760 ...
   ```

3. **Compression**: Use gzip on server
   - Web servers should automatically gzip .bin files

4. **Caching**: Browser caches model files
   - First load: ~100-200 MB (depends on model size)
   - Subsequent loads: Instant (from cache)

## Next Steps

After exporting the model:

1. Place model files in `public/model/`
2. Install TensorFlow.js: `npm install @tensorflow/tfjs`
3. Run web app: `npm run dev`
4. Upload images to Detection page
5. Model automatically runs inference
6. See predictions with confidence scores

## Expected Model Performance

After training and converting to TensorFlow.js:

- **Accuracy**: ~92% on test images
- **Speed**: 
  - GPU: <500ms per image
  - CPU: 2-5 seconds per image
- **Size**: 100-200 MB (with weights)

## References

- [TensorFlow.js Model Conversion](https://js.tensorflow.org/guide/conversion)
- [ONNX Export from PyTorch](https://pytorch.org/docs/stable/onnx.html)
- [TensorFlow.js Conversion Options](https://github.com/tensorflow/tfjs/tree/master/tfjs-converter)

---

Once conversion is complete, your web app will make **real predictions** using the actual trained model! 🎯
