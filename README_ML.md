# Retinal Disease Detection – ML Backend

## Overview

This project implements a Deep Learning based system for automatic retinal disease detection from fundus images. The backend uses a hybrid architecture combining Convolutional Neural Networks (CNN) and Transformer models to extract both local and global features from retinal images.

The system can detect multiple retinal diseases and provides explainable predictions using Grad‑CAM visualizations.

## Detectable Diseases

* Diabetic Retinopathy
* Age‑Related Macular Degeneration (AMD)
* Glaucoma
* Retinal Detachment
* Normal Retina

## Architecture

The model is built using a hybrid deep learning approach:

* EfficientNet‑B5 – local feature extraction
* Inception‑V3 – multi‑scale pattern recognition
* Vision Transformer (ViT) – global context learning
* Attention mechanism – focus on disease‑affected regions
* Grad‑CAM – explainable AI visualization

## Synthetic Data Generation using StyleGAN

Medical datasets are often limited and imbalanced. To address this problem, the project uses StyleGAN to generate synthetic retinal images.

StyleGAN learns the distribution of real retinal images and generates new realistic images that can be used to expand the dataset.

Benefits:

* Increases dataset size
* Balances disease classes
* Improves model generalization
* Reduces overfitting

## Installation

### Requirements

* Python 3.9+
* CUDA 11.8 (optional for GPU)
* 16GB RAM recommended

### Setup

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

## Training

Quick demo training

```bash
python train.py --num-epochs 50 --num-train-samples 200 --num-val-samples 50
```

Custom dataset

```bash
python train.py --data-path /path/to/images --labels /path/to/labels.csv
```

Important parameters:

* epochs
* batch size
* learning rate
* device (cpu or cuda)

## Running the API

Start Flask API server

```bash
python -m ml_backend.api
```

Server will run at:

http://localhost:5000

## API Endpoints

Health check

`GET /health`

Prediction

`POST /api/predict`

Prediction with GradCAM

`POST /api/predict-with-gradcam`

Model information

`GET /api/model-info`

Disease information

`GET /api/diseases`

## Input

* Image size: 512x512
* RGB images
* ImageNet normalization

## Output

The model returns:

* predicted disease
* confidence score
* class probabilities
* GradCAM heatmap (optional)

## Evaluation Metrics

The model performance is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* AUC‑ROC

## Best Practices

* Use high quality retinal images
* Maintain balanced dataset
* Apply realistic augmentations
* Monitor training metrics
* Save best model checkpoints

## License

This project is intended for educational and research purposes.
