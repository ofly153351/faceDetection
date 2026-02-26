#!/usr/bin/env python3
"""
Setup script for Face Detection Project
Easy installation and configuration script
"""

import os
import sys
import subprocess
import platform
import argparse
from pathlib import Path

class SetupScript:
    """Setup script for Face Detection Project"""

    def __init__(self):
        self.project_root = Path(__file__).parent.parent
        self.requirements_file = self.project_root / "requirements.txt"
        self.config_dir = self.project_root / "configs"
        self.data_dir = self.project_root / "data"
        self.models_dir = self.project_root / "models"
        self.outputs_dir = self.project_root / "outputs"
        self.docs_dir = self.project_root / "docs"
        self.scripts_dir = self.project_root / "scripts"

    def print_banner(self):
        """Print setup banner"""
        banner = """
        ╔══════════════════════════════════════════════════════════╗
        ║                                                          ║
        ║         🎯 Face Detection Project Setup                  ║
        ║                                                          ║
        ║         YOLOv8 Object Detection System                   ║
        ║                                                          ║
        ╚══════════════════════════════════════════════════════════╝
        """
        print(banner)

    def check_python_version(self):
        """Check Python version"""
        print("🔍 Checking Python version...")
        python_version = sys.version_info

        if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
            print(f"❌ Python 3.8+ is required. Current version: {sys.version}")
            print("Please upgrade Python and try again.")
            return False

        print(f"✅ Python {sys.version} detected")
        return True

    def create_directories(self):
        """Create necessary directories"""
        print("\n📁 Creating project directories...")

        directories = [
            self.data_dir,
            self.models_dir,
            self.outputs_dir,
            self.docs_dir,
            self.scripts_dir,
            self.outputs_dir / "predict_results",
            self.outputs_dir / "predictions_output",
            self.data_dir / "images",
            self.data_dir / "labels",
            self.data_dir / "train",
            self.data_dir / "val",
            self.data_dir / "test",
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"  ✅ Created: {directory.relative_to(self.project_root)}")

        return True

    def check_pip(self):
        """Check if pip is available"""
        print("\n📦 Checking pip installation...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "--version"],
                         check=True, capture_output=True)
            print("✅ pip is available")
            return True
        except subprocess.CalledProcessError:
            print("❌ pip is not available")
            print("Please install pip and try again.")
            return False

    def install_requirements(self, upgrade=False):
        """Install required packages"""
        print("\n📦 Installing required packages...")

        if not self.requirements_file.exists():
            print("❌ requirements.txt not found")
            return False

        pip_cmd = [sys.executable, "-m", "pip", "install"]

        if upgrade:
            pip_cmd.append("--upgrade")

        pip_cmd.extend(["-r", str(self.requirements_file)])

        try:
            print("Installing packages (this may take a few minutes)...")
            result = subprocess.run(pip_cmd, check=True, capture_output=True, text=True)
            print("✅ Packages installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install packages: {e}")
            print(f"Error output: {e.stderr}")
            return False

    def check_gpu(self):
        """Check GPU availability"""
        print("\n🎮 Checking GPU availability...")

        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✅ GPU detected: {gpu_name}")
                print(f"✅ Number of GPUs: {gpu_count}")

                # Check CUDA version
                cuda_version = torch.version.cuda
                print(f"✅ CUDA version: {cuda_version}")

                # Check memory
                for i in range(gpu_count):
                    memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                    print(f"  GPU {i}: {memory:.1f} GB")

                return True
            else:
                print("⚠️  No GPU detected. Training will use CPU (slower).")
                return False
        except ImportError:
            print("⚠️  PyTorch not installed yet. GPU check skipped.")
            return False

    def download_models(self):
        """Download pre-trained YOLO models"""
        print("\n⬇️  Downloading pre-trained models...")

        models_to_download = [
            "yolov8n.pt",  # Nano - fastest
            "yolov8l.pt",  # Large - most accurate
        ]

        try:
            from ultralytics import YOLO

            for model_name in models_to_download:
                model_path = self.models_dir / model_name

                if model_path.exists():
                    print(f"  ✅ {model_name} already exists")
                    continue

                print(f"  ⬇️  Downloading {model_name}...")
                try:
                    # This will download the model if not present
                    model = YOLO(model_name)
                    # Save to models directory
                    model.save(str(model_path))
                    print(f"  ✅ Downloaded {model_name}")
                except Exception as e:
                    print(f"  ❌ Failed to download {model_name}: {e}")

            return True
        except ImportError:
            print("  ⚠️  Ultralytics not installed yet. Models will be downloaded on first use.")
            return False

    def test_installation(self):
        """Test the installation"""
        print("\n🧪 Testing installation...")

        tests = [
            ("Ultralytics", "from ultralytics import YOLO"),
            ("OpenCV", "import cv2"),
            ("PyTorch", "import torch"),
            ("PIL", "from PIL import Image"),
        ]

        all_passed = True

        for package_name, import_statement in tests:
            try:
                exec(import_statement)
                print(f"  ✅ {package_name}: OK")
            except ImportError as e:
                print(f"  ❌ {package_name}: FAILED - {e}")
                all_passed = False

        if all_passed:
            print("\n✅ All tests passed!")
        else:
            print("\n⚠️  Some tests failed. Please check the installation.")

        return all_passed

    def create_sample_config(self):
        """Create sample configuration files"""
        print("\n⚙️  Creating sample configuration...")

        # Create sample data.yaml
        data_yaml = self.data_dir / "data.yaml"
        if not data_yaml.exists():
            data_yaml_content = """# Dataset configuration
path: ../data  # dataset root dir
train: train/images  # train images
val: val/images      # val images
test: test/images    # test images

# Classes
names:
  0: box
  1: sack

# Number of classes
nc: 2
"""
            data_yaml.write_text(data_yaml_content)
            print(f"  ✅ Created: {data_yaml.relative_to(self.project_root)}")

        # Create sample test script
        test_script = self.scripts_dir / "test_installation.py"
        if not test_script.exists():
            test_script_content = """#!/usr/bin/env python3
"""
            test_script.write_text(test_script_content)
            test_script.chmod(0o755)
            print(f"  ✅ Created: {test_script.relative_to(self.project_root)}")

        return True

    def print_next_steps(self):
        """Print next steps for the user"""
        print("\n" + "="*60)
        print("🚀 SETUP COMPLETE!")
        print("="*60)

        print("\n📋 Next steps:")
        print("1. 🏋️‍♂️ Train a model:")
        print("   python src/train.py")
        print("   python src/run_training.py --model yolov8l --epochs 100")

        print("\n2. 🔍 Make predictions:")
        print("   python src/predict_simple.py")
        print("   python src/predict_with_display.py")

        print("\n3. 🖥️  Use the GUI:")
        print("   python src/app.py")

        print("\n4. 📚 Read documentation:")
        print("   docs/USAGE_TH.md  - วิธีการใช้งานภาษาไทย")
        print("   README.md         - English documentation")

        print("\n5. ⚙️  Configure the project:")
        print("   Edit configs/config.yaml for custom settings")

        print("\n" + "="*60)
        print("💡 Quick test:")
        print("python -c \"from ultralytics import YOLO; print('✅ YOLOv8 ready!')\"")
        print("="*60)

    def run(self, args):
        """Run the setup script"""
        self.print_banner()

        print(f"📂 Project directory: {self.project_root}")
        print(f"🐍 Python executable: {sys.executable}")
        print(f"💻 Platform: {platform.system()} {platform.release()}")

        # Check Python version
        if not self.check_python_version():
            return False

        # Check pip
        if not self.check_pip():
            return False

        # Create directories
        if not self.create_directories():
            return False

        # Install requirements
        if args.install_packages:
            if not self.install_requirements(args.upgrade):
                return False

        # Check GPU
        if args.check_gpu:
            self.check_gpu()

        # Download models
        if args.download_models:
            self.download_models()

        # Create sample config
        if args.create_config:
            self.create_sample_config()

        # Test installation
        if args.test:
            self.test_installation()

        # Print next steps
        self.print_next_steps()

        return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Setup script for Face Detection Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full setup
  python setup.py --install --download-models --test

  # Minimal setup (just create directories)
  python setup.py

  # Upgrade packages
  python setup.py --install --upgrade

  # Check GPU only
  python setup.py --check-gpu
        """
    )

    parser.add_argument("--install", dest="install_packages",
                       action="store_true", default=True,
                       help="Install required packages (default: True)")

    parser.add_argument("--no-install", dest="install_packages",
                       action="store_false",
                       help="Skip package installation")

    parser.add_argument("--upgrade", action="store_true",
                       help="Upgrade existing packages")

    parser.add_argument("--download-models", action="store_true",
                       help="Download pre-trained YOLO models")

    parser.add_argument("--check-gpu", action="store_true",
                       help="Check GPU availability")

    parser.add_argument("--create-config", action="store_true", default=True,
                       help="Create sample configuration files (default: True)")

    parser.add_argument("--no-create-config", dest="create_config",
                       action="store_false",
                       help="Skip creating configuration files")

    parser.add_argument("--test", action="store_true", default=True,
                       help="Test installation (default: True)")

    parser.add_argument("--no-test", dest="test", action="store_false",
                       help="Skip testing installation")

    args = parser.parse_args()

    # Run setup
    setup = SetupScript()
    success = setup.run(args)

    if success:
        sys.exit(0)
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
