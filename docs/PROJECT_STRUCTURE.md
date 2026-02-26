# 📁 Project Structure Documentation

## 🏗️ Overall Structure

```
faceDetection/
├── 📁 src/                    # Source Code (หลัก)
├── 📁 models/                # Model Files
├── 📁 data/                  # Data Directory
├── 📁 outputs/               # Output Results
├── 📁 runs/                  # Training Runs
├── 📁 docs/                  # Documentation
├── 📁 configs/              # Configuration Files
├── 📁 scripts/              # Utility Scripts
├── 📄 README.md             # Main Documentation
├── 📄 requirements.txt      # Python Dependencies
└── 📄 .gitignore           # Git Ignore File
```

## 📁 Source Code (src/)

### Core Application Files
```
src/
├── 🖥️  app.py                # GUI Application (Tkinter)
├── 🏋️‍♂️  train.py             # Model Training Script
├── 🔍 predict.py            # Advanced Prediction Script
├── 🔍 predict_simple.py     # Simple Prediction Script
├── 🔍 predict_with_display.py # Prediction with Visualization
├── 🔍 predict_show.py       # Quick Prediction Script
└── 🏃 run_training.py       # Easy Training Script
```

### File Descriptions

#### 🖥️ `app.py` - GUI Application
- **Purpose**: Graphical user interface for object detection
- **Features**:
  - Image upload functionality
  - Real-time object detection
  - Visual results with bounding boxes
  - Confidence scores display
- **Dependencies**: Tkinter, OpenCV, PIL, YOLOv8

#### 🏋️‍♂️ `train.py` - Model Training
- **Purpose**: Train YOLOv8 models on custom datasets
- **Features**:
  - Automatic GPU/CPU detection
  - Optimized parameters for different hardware
  - Progress tracking and logging
  - Model checkpoint saving
- **Parameters**: epochs, batch_size, imgsz, conf, device

#### 🔍 `predict.py` - Advanced Prediction
- **Purpose**: Detailed object detection with comprehensive output
- **Features**:
  - Multiple output formats (images, text, JSON)
  - Statistical analysis of detections
  - Confidence score filtering
  - Batch processing support
- **Outputs**: Annotated images, text reports, comparison images

#### 🔍 `predict_simple.py` - Simple Prediction
- **Purpose**: Easy-to-use prediction script
- **Features**:
  - Minimal configuration required
  - Quick results
  - Basic visualization
- **Use Case**: Quick testing and demonstration

#### 🔍 `predict_with_display.py` - Prediction with Visualization
- **Purpose**: Prediction with real-time display
- **Features**:
  - Matplotlib visualization
  - Side-by-side comparison
  - Interactive results
- **Use Case**: Presentations and demonstrations

#### 🔍 `predict_show.py` - Quick Prediction
- **Purpose**: Fast prediction with immediate results
- **Features**:
  - Minimal output
  - Quick processing
  - Basic statistics
- **Use Case**: Rapid testing

#### 🏃 `run_training.py` - Easy Training Script
- **Purpose**: User-friendly training interface
- **Features**:
  - Command-line arguments
  - Automatic resource detection
  - Progress monitoring
  - Error handling
- **Use Case**: Beginners and quick training sessions

## 📁 Models Directory

### Pre-trained Models
```
models/
├── 🐜 yolov8n.pt            # Nano (6MB) - Fastest, Lowest Accuracy
├── 🐁 yolov8s.pt            # Small (22MB) - Fast, Low Accuracy
├── 🐕 yolov8m.pt            # Medium (50MB) - Balanced
├── 🦁 yolov8l.pt            # Large (87MB) - High Accuracy (Default)
└── 🐘 yolov8x.pt            # XLarge (170MB) - Highest Accuracy, Slowest
```

### Model Characteristics
| Model | Size | Parameters | mAP | Speed | Use Case |
|-------|------|------------|-----|-------|----------|
| **yolov8n** | 6MB | 3.2M | 37.3 | ⚡ Fastest | Real-time, Mobile |
| **yolov8s** | 22MB | 11.2M | 44.9 | ⚡ Fast | General Purpose |
| **yolov8m** | 50MB | 25.9M | 50.2 | 🐢 Medium | Balanced |
| **yolov8l** | 87MB | 43.7M | 52.9 | 🐢 Slow | High Accuracy |
| **yolov8x** | 170MB | 68.2M | 53.9 | 🐢 Slowest | Maximum Accuracy |

## 📁 Data Directory

### Structure
```
data/
├── 📁 train/                # Training Data
│   ├── 📁 images/          # Training Images
│   └── 📁 labels/          # Training Labels (YOLO format)
├── 📁 val/                  # Validation Data
│   ├── 📁 images/          # Validation Images
│   └── 📁 labels/          # Validation Labels
├── 📁 test/                 # Test Data
│   ├── 📁 images/          # Test Images
│   └── 📁 labels/          # Test Labels
├── 📄 data.yaml            # Dataset Configuration
└── 📄 sample_images/       # Sample Images for Testing
```

### Data Formats
- **Images**: JPG, PNG, BMP, GIF
- **Labels**: YOLO format (normalized coordinates)
- **Configuration**: YAML file with class definitions

## 📁 Outputs Directory

### Prediction Outputs
```
outputs/
├── 📁 predict_results/      # Basic Prediction Results
│   ├── 📄 detected_*.jpg   # Annotated Images
│   ├── 📄 results_*.txt    # Text Results
│   ├── 📄 *_comparison.jpg # Comparison Images
│   └── 📄 *_overlay.jpg    # Overlay Images
├── 📁 predictions_output/   # Advanced Prediction Outputs
│   ├── 📁 images/          # Processed Images
│   ├── 📁 labels/          # Detection Labels
│   ├── 📁 statistics/      # Statistical Analysis
│   └── 📁 reports/         # Detailed Reports
└── 📁 logs/                # Log Files
    ├── 📄 training.log     # Training Logs
    ├── 📄 prediction.log   # Prediction Logs
    └── 📄 errors.log       # Error Logs
```

## 📁 Runs Directory (YOLO Outputs)

### Training Runs
```
runs/
└── 📁 detect/              # YOLO Detection Outputs
    ├── 📁 train/           # Training Run 1
    ├── 📁 train2/          # Training Run 2
    ├── 📁 train3/          # Training Run 3
    ├── 📁 train4/          # Training Run 4 (Current)
    ├── 📁 predict/         # Prediction Results
    ├── 📁 predict_simple/  # Simple Predictions
    └── 📁 predict_simple2/ # Additional Predictions
```

### Run Contents
```
train4/
├── 📁 weights/             # Model Weights
│   ├── 📄 best.pt         # Best Model (Highest mAP)
│   └── 📄 last.pt         # Last Model (For Resuming)
├── 📄 args.yaml           # Training Arguments
├── 📄 results.png         # Training Metrics
├── 📄 confusion_matrix.png # Confusion Matrix
├── 📄 val_batch0_labels.jpg # Validation Labels
├── 📄 val_batch0_pred.jpg  # Validation Predictions
└── 📁 events/             # TensorBoard Events
```

## 📁 Documentation (docs/)

### Documentation Files
```
docs/
├── 📄 USAGE_TH.md         # Thai Usage Documentation
├── 📄 PROJECT_STRUCTURE.md # This File
├── 📄 API_REFERENCE.md    # API Reference (Planned)
├── 📄 TROUBLESHOOTING.md  # Troubleshooting Guide (Planned)
└── 📄 EXAMPLES.md         # Code Examples (Planned)
```

## 📁 Configuration (configs/)

### Configuration Files
```
configs/
├── 📄 config.yaml         # Main Configuration
├── 📄 training.yaml       # Training Configuration
├── 📄 prediction.yaml     # Prediction Configuration
├── 📄 gui.yaml           # GUI Configuration
└── 📄 paths.yaml         # Path Configuration
```

### config.yaml Structure
```yaml
# Main Configuration Sections
project:          # Project metadata
model:            # Model settings
training:         # Training parameters
data:             # Data configuration
prediction:       # Prediction settings
gui:              # GUI configuration
paths:            # Path definitions
hardware:         # Hardware settings
logging:          # Logging configuration
performance:      # Performance optimization
```

## 📁 Scripts (scripts/)

### Utility Scripts
```
scripts/
├── 🚀 setup.py           # Project Setup Script
├── 🚀 quick_start.py     # Quick Start Script
├── 🔧 test_installation.py # Installation Test
├── 📊 analyze_results.py # Results Analysis
├── 🗂️  organize_data.py   # Data Organization
└── 📈 visualize_training.py # Training Visualization
```

### Script Descriptions
- **setup.py**: Complete project setup and installation
- **quick_start.py**: Easy access to common operations
- **test_installation.py**: Verify installation correctness
- **analyze_results.py**: Analyze prediction results
- **organize_data.py**: Organize and prepare data
- **visualize_training.py**: Visualize training progress

## 📄 Root Files

### Essential Files
```
📄 README.md              # Main project documentation
📄 requirements.txt       # Python dependencies
📄 .gitignore            # Git ignore patterns
📄 LICENSE               # Project license (if any)
📄 CHANGELOG.md          # Version history (planned)
📄 CONTRIBUTING.md       # Contribution guidelines (planned)
```

## 🔗 Dependencies

### Core Dependencies
```python
# Machine Learning
ultralytics>=8.0.0      # YOLOv8
torch>=2.0.0            # PyTorch
torchvision>=0.15.0     # Vision utilities

# Image Processing
opencv-python>=4.8.0    # OpenCV
pillow>=10.0.0          # PIL

# Visualization
matplotlib>=3.7.0       # Plotting
tkinter                # GUI (built-in)

# Utilities
numpy>=1.24.0           # Numerical operations
pandas>=2.0.0           # Data analysis
psutil>=5.9.0           # System monitoring
tqdm>=4.65.0            # Progress bars
```

## 🗂️ Directory Purpose Summary

| Directory | Purpose | Key Files |
|-----------|---------|-----------|
| **src/** | Source code | app.py, train.py, predict.py |
| **models/** | Model storage | yolov8n.pt, yolov8l.pt |
| **data/** | Data storage | Images, labels, configuration |
| **outputs/** | Results storage | Predictions, logs, reports |
| **runs/** | YOLO outputs | Training runs, predictions |
| **docs/** | Documentation | Usage guides, references |
| **configs/** | Configuration | Settings files |
| **scripts/** | Utilities | Setup, quick start, tools |

## 🚀 Quick Navigation

### Common Operations
1. **Start GUI**: `python src/app.py`
2. **Train Model**: `python src/train.py`
3. **Make Prediction**: `python src/predict_simple.py`
4. **Setup Project**: `python scripts/setup.py`
5. **Quick Start**: `python scripts/quick_start.py --gui`

### Path Shortcuts
- **Models**: `models/yolov8l.pt`
- **Data**: `data/`
- **Outputs**: `outputs/predict_results/`
- **Training Results**: `runs/detect/train4/`
- **Documentation**: `docs/USAGE_TH.md`

## 📊 File Size Guidelines

| File Type | Typical Size | Notes |
|-----------|--------------|-------|
| Model Files | 6MB - 170MB | Depends on model size |
| Training Images | 1KB - 5MB each | Recommended: 640x640 |
| Output Images | 100KB - 2MB each | Depends on annotation |
| Log Files | 1KB - 10MB | Can grow over time |
| Configuration | 1KB - 10KB | Usually small |

## 🔄 Update and Maintenance

### Regular Maintenance Tasks
1. **Clear old outputs**: Clean `outputs/` directory periodically
2. **Archive runs**: Move old training runs to archive
3. **Update models**: Download latest pre-trained models
4. **Backup data**: Regular backups of `data/` directory
5. **Update dependencies**: Check for package updates

### Version Control
- **Git Repository**: Recommended for code management
- **Data Versioning**: Consider DVC for data versioning
- **Model Versioning**: Track model versions with metadata

---

*Last Updated: 2024-01-28*
*Project Version: 1.0.0*