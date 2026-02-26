#!/usr/bin/env python3
"""
Quick Start Script for Face Detection Project
Easy-to-use script for common operations
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

class QuickStart:
    """Quick start utility for Face Detection Project"""

    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.src_dir = self.project_root / "src"
        self.models_dir = self.project_root / "models"
        self.data_dir = self.project_root / "data"
        self.outputs_dir = self.project_root / "outputs"

    def print_banner(self):
        """Print project banner"""
        banner = """
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║         🎯 Face Detection Quick Start                   ║
║                                                          ║
║         YOLOv8 Object Detection System                   ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""
        print(banner)

    def check_environment(self):
        """Check if required environment is set up"""
        print("🔍 Checking environment...")

        # Check directories
        required_dirs = [self.src_dir, self.models_dir, self.data_dir]
        for dir_path in required_dirs:
            if not dir_path.exists():
                print(f"❌ Directory not found: {dir_path}")
                return False

        # Check Python files
        required_files = [
            self.src_dir / "app.py",
            self.src_dir / "train.py",
            self.src_dir / "predict_simple.py"
        ]

        for file_path in required_files:
            if not file_path.exists():
                print(f"❌ File not found: {file_path}")
                return False

        print("✅ Environment check passed")
        return True

    def run_gui(self):
        """Run the GUI application"""
        print("\n🖥️  Starting GUI Application...")
        print("=" * 50)

        app_path = self.src_dir / "app.py"
        if not app_path.exists():
            print(f"❌ GUI application not found: {app_path}")
            return False

        try:
            subprocess.run([sys.executable, str(app_path)], check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to start GUI: {e}")
            return False
        except KeyboardInterrupt:
            print("\n👋 GUI application closed by user")
            return True

    def run_training(self, model="yolov8l", epochs=100):
        """Run model training"""
        print(f"\n🏋️‍♂️  Starting Training with {model}...")
        print("=" * 50)

        # Check if run_training.py exists
        training_script = self.src_dir / "run_training.py"
        if training_script.exists():
            cmd = [sys.executable, str(training_script), "--model", model, "--epochs", str(epochs)]
        else:
            # Fall back to train.py
            training_script = self.src_dir / "train.py"
            if not training_script.exists():
                print(f"❌ Training script not found")
                return False
            cmd = [sys.executable, str(training_script)]

        try:
            print(f"Command: {' '.join(cmd)}")
            print("\n📊 Training will start now...")
            print("⚠️  This may take a while depending on your hardware")
            print("⚠️  Press Ctrl+C to stop training\n")

            subprocess.run(cmd, check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Training failed: {e}")
            return False
        except KeyboardInterrupt:
            print("\n⏹️  Training stopped by user")
            return True

    def run_prediction(self, image_path=None, script="simple"):
        """Run prediction on an image"""
        print(f"\n🔍 Running Prediction ({script} mode)...")
        print("=" * 50)

        # Determine which script to use
        if script == "simple":
            script_file = self.src_dir / "predict_simple.py"
        elif script == "advanced":
            script_file = self.src_dir / "predict.py"
        elif script == "display":
            script_file = self.src_dir / "predict_with_display.py"
        elif script == "show":
            script_file = self.src_dir / "predict_show.py"
        else:
            print(f"❌ Unknown script type: {script}")
            return False

        if not script_file.exists():
            print(f"❌ Prediction script not found: {script_file}")
            return False

        # If image path is provided, modify the script temporarily
        cmd = [sys.executable, str(script_file)]

        try:
            print(f"Command: {' '.join(cmd)}")
            print("\n📸 Processing image...")

            subprocess.run(cmd, check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Prediction failed: {e}")
            return False

    def list_models(self):
        """List available models"""
        print("\n📦 Available Models:")
        print("=" * 50)

        if not self.models_dir.exists():
            print("❌ Models directory not found")
            return False

        models = list(self.models_dir.glob("*.pt"))

        if not models:
            print("No models found. Models will be downloaded on first use.")
            print("\nAvailable model types:")
            print("  • yolov8n.pt - Nano (fastest, lowest accuracy)")
            print("  • yolov8s.pt - Small")
            print("  • yolov8m.pt - Medium")
            print("  • yolov8l.pt - Large (default)")
            print("  • yolov8x.pt - XLarge (slowest, highest accuracy)")
        else:
            for model in models:
                size_mb = model.stat().st_size / (1024 * 1024)
                print(f"  • {model.name} ({size_mb:.1f} MB)")

        return True

    def list_images(self):
        """List available images for prediction"""
        print("\n📷 Available Images:")
        print("=" * 50)

        if not self.data_dir.exists():
            print("❌ Data directory not found")
            return False

        # Look for images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        images = []

        for ext in image_extensions:
            images.extend(self.data_dir.glob(f"*{ext}"))
            images.extend(self.data_dir.glob(f"*{ext.upper()}"))

        if not images:
            print("No images found in data directory.")
            print("\nYou can:")
            print("  1. Add images to the 'data' folder")
            print("  2. Use the GUI to upload images")
            print("  3. Modify prediction scripts to use your own image paths")
        else:
            for img in images[:10]:  # Show first 10
                size_mb = img.stat().st_size / (1024 * 1024)
                print(f"  • {img.name} ({size_mb:.1f} MB)")

            if len(images) > 10:
                print(f"  ... and {len(images) - 10} more images")

        return True

    def show_help(self):
        """Show help information"""
        print("\n📖 Quick Start Guide:")
        print("=" * 50)

        help_text = """
Available Commands:

1. 🖥️  GUI Application
   python scripts/quick_start.py --gui

   Features:
   • Upload images with button click
   • Real-time object detection
   • Visual results with bounding boxes
   • Confidence scores display

2. 🏋️‍♂️  Training
   python scripts/quick_start.py --train [--model MODEL] [--epochs N]

   Examples:
   • python scripts/quick_start.py --train
   • python scripts/quick_start.py --train --model yolov8n --epochs 50

   Available models: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x

3. 🔍 Prediction
   python scripts/quick_start.py --predict [--type TYPE]

   Prediction types:
   • --predict --type simple    (Simple prediction)
   • --predict --type advanced  (Detailed prediction)
   • --predict --type display   (Prediction with visualization)
   • --predict --type show      (Quick prediction)

4. 📋 Information
   python scripts/quick_start.py --list-models
   python scripts/quick_start.py --list-images
   python scripts/quick_start.py --help

5. 🚀 All-in-One
   python scripts/quick_start.py --all

   This will:
   1. Check environment
   2. List available models
   3. List available images
   4. Start GUI application

Project Structure:
• src/              - Source code
• models/           - Model files
• data/             - Images and data
• outputs/          - Prediction results
• docs/             - Documentation
• scripts/          - Utility scripts

Need Help?
• Read docs/USAGE_TH.md for Thai documentation
• Read README.md for English documentation
• Check configs/config.yaml for configuration options
"""
        print(help_text)

    def run_all(self):
        """Run all quick start steps"""
        print("\n🚀 Running All Quick Start Steps...")
        print("=" * 50)

        steps = [
            ("Environment Check", self.check_environment),
            ("List Models", self.list_models),
            ("List Images", self.list_images),
            ("Start GUI", self.run_gui),
        ]

        for step_name, step_func in steps:
            print(f"\n▶️  Step: {step_name}")
            print("-" * 30)

            if not step_func():
                print(f"⚠️  Step '{step_name}' had issues, continuing...")

        print("\n✅ All steps completed!")
        print("\n💡 Next: Try training a model with --train or make predictions with --predict")

    def main(self, args):
        """Main entry point"""
        self.print_banner()

        # Run based on arguments
        if args.all:
            return self.run_all()
        elif args.gui:
            return self.run_gui()
        elif args.train:
            return self.run_training(args.model, args.epochs)
        elif args.predict:
            return self.run_prediction(args.image, args.type)
        elif args.list_models:
            return self.list_models()
        elif args.list_images:
            return self.list_images()
        elif args.help:
            return self.show_help()
        else:
            # No arguments, show help
            self.show_help()
            return True

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(
        description="Quick Start for Face Detection Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start GUI application
  python quick_start.py --gui

  # Train a model
  python quick_start.py --train
  python quick_start.py --train --model yolov8n --epochs 50

  # Make predictions
  python quick_start.py --predict --type simple
  python quick_start.py --predict --type display

  # List available resources
  python quick_start.py --list-models
  python quick_start.py --list-images

  # Run all steps
  python quick_start.py --all

  # Show help
  python quick_start.py --help
        """
    )

    # Action arguments
    parser.add_argument("--gui", action="store_true",
                       help="Start GUI application")

    parser.add_argument("--train", action="store_true",
                       help="Train a model")

    parser.add_argument("--predict", action="store_true",
                       help="Make predictions")

    parser.add_argument("--all", action="store_true",
                       help="Run all quick start steps")

    # Option arguments
    parser.add_argument("--model", default="yolov8l",
                       choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
                       help="Model to use for training (default: yolov8l)")

    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs (default: 100)")

    parser.add_argument("--type", default="simple",
                       choices=["simple", "advanced", "display", "show"],
                       help="Prediction script type (default: simple)")

    parser.add_argument("--image", type=str,
                       help="Path to image for prediction")

    # Info arguments
    parser.add_argument("--list-models", action="store_true",
                       help="List available models")

    parser.add_argument("--list-images", action="store_true",
                       help="List available images")

    parser.add_argument("--help", action="store_true",
                       help="Show help information")

    args = parser.parse_args()

    # If no arguments provided, show help
    if len(sys.argv) == 1:
        args.help = True

    # Run quick start
    quick_start = QuickStart()
    success = quick_start.main(args)

    if success:
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
