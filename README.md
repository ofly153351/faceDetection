# 🎯 Face Detection Project with YOLOv8

## 📋 Project Overview

This project implements a complete face detection system using YOLOv8 (You Only Look Once version 8) deep learning model. The system includes training, prediction, and a graphical user interface for easy interaction.

## 🏗️ Project Structure

```
faceDetection/
├── 📁 src/                    # Source code directory
│   ├── app.py                # GUI application with Tkinter
│   ├── train.py              # Model training script
│   ├── predict.py            # Advanced prediction script
│   ├── predict_simple.py     # Simple prediction script
│   ├── predict_with_display.py # Prediction with visualization
│   ├── predict_show.py       # Quick prediction script
│   └── run_training.py       # Easy-to-use training script
├── 📁 models/                # Model files
│   ├── yolov8n.pt           # YOLOv8 Nano model
│   └── yolov8l.pt           # YOLOv8 Large model
├── 📁 data/                  # Data directory
│   ├── istockphoto-1312824481-612x612.jpg
│   ├── Screenshot 2026-01-28 172131.png
│   └── sugarcount.v4-last-update.yolov8 (1).zip
├── 📁 outputs/               # Output directory
│   ├── predict_results/      # Prediction results
│   └── predictions_output/   # Additional prediction outputs
├── 📁 runs/                  # Training runs directory
│   └── detect/              # YOLO detection outputs
├── 📁 docs/                  # Documentation
├── 📁 configs/              # Configuration files
├── 📁 scripts/              # Utility scripts
└── README.md                # This file
```

## 🚀 Quick Start

### Prerequisites

```bash
# Install required packages
pip install ultralytics opencv-python pillow torch torchvision matplotlib
```

### 1. Training the Model

```bash
# Basic training with YOLOv8l
python src/train.py

# Using the easy training script
python src/run_training.py --model yolov8l --epochs 100

# Available models: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
```

### 2. Making Predictions

```bash
# Simple prediction
python src/predict_simple.py

# Advanced prediction with detailed output
python src/predict.py

# Prediction with visualization
python src/predict_with_display.py

# Quick prediction
python src/predict_show.py
```

### 3. Using the GUI Application

```bash
# Launch the graphical user interface
python src/app.py
```

## 📖 Detailed Usage

### Training Configuration

The training script (`train.py`) supports both GPU and CPU training with automatic resource detection:

```python
# GPU optimized parameters (auto-detected)
batch_size = 8    # Reduced for large models
workers = 4       # Reduced for large models
amp = True        # Automatic Mixed Precision enabled

# CPU optimized parameters
batch_size = 2    # Small batch size for CPU
workers = 2       # Few workers for CPU
amp = False       # AMP disabled for CPU
```

### Prediction Options

#### Basic Prediction
```python
from ultralytics import YOLO

# Load model
model = YOLO("models/yolov8n.pt")

# Make prediction
results = model.predict(
    source="data/your_image.jpg",
    conf=0.5,      # Confidence threshold
    save=True,     # Save results
    show=True      # Display results
)
```

#### Advanced Prediction with Custom Visualization
```python
# Using the custom predictor class
predictor = YOLOPredictor("models/yolov8l.pt")
result = predictor.predict_image(
    image_path="data/your_image.jpg",
    conf_threshold=0.5,
    save_dir="outputs/predictions"
)
```

### GUI Features

The GUI application (`app.py`) provides:
- 📁 Image upload functionality
- 🎯 Real-time object detection
- 📊 Confidence score display
- 🖼️ Annotated image visualization
- 🎨 Bounding boxes with labels

## 🔧 Configuration

### Model Selection

| Model | Size | Accuracy | Speed | Use Case |
|-------|------|----------|-------|----------|
| yolov8n | ~6MB | 37.3 mAP | ⚡ Fast | Real-time applications |
| yolov8l | ~87MB | 52.9 mAP | 🐢 Slow | High accuracy tasks |

### Training Parameters

Key training parameters in `train.py`:
- `epochs`: 100 (default)
- `batch_size`: Auto-detected based on hardware
- `imgsz`: 640 (image size)
- `conf`: 0.7 (confidence threshold)
- `save_period`: 10 (save checkpoint every 10 epochs)

## 📊 Output Files

### Training Outputs
```
runs/detect/train_v8l/
├── weights/
│   ├── best.pt    # Best model (highest accuracy)
│   └── last.pt    # Latest model (for resuming)
├── results.png    # Training metrics
├── confusion_matrix.png
└── args.yaml      # Training arguments
```

### Prediction Outputs
```
outputs/predict_results/
├── detected_image.jpg      # Image with bounding boxes
├── results_image.txt       # Detailed detection results
├── image_comparison.jpg    # Original vs detected
└── image_overlay.jpg       # Transparent overlay
```

## 🎯 Object Classes

The current model is trained to detect:
1. **box** - Box objects
2. **sack** - Sack objects

## ⚡ Performance Tips

1. **GPU Acceleration**: Enable CUDA for 10x faster training
2. **Batch Size**: Adjust based on available VRAM
3. **Image Size**: Use 640x640 for optimal speed/accuracy balance
4. **Confidence Threshold**: Start with 0.5, adjust based on needs

## 🔍 Troubleshooting

### Common Issues

1. **Model not found**
   ```bash
   # Download pre-trained model
   from ultralytics import YOLO
   model = YOLO("yolov8n.pt")  # Auto-downloads if not found
   ```

2. **Out of memory**
   ```python
   # Reduce batch size
   model.train(batch=4, workers=2)
   ```

3. **No GPU detected**
   ```python
   # Force CPU usage
   model.train(device='cpu')
   ```

### Debug Mode

Enable verbose output for debugging:
```python
model.train(verbose=True)
model.predict(verbose=True)
```

## 📈 Monitoring Training

Monitor training progress:
```bash
# View training metrics
tensorboard --logdir runs/detect

# Check GPU usage
nvidia-smi
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the Ultralytics documentation
3. Open an issue on GitHub

---

**Happy Detecting!** 🎯