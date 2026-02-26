"""
run_training.py - Easy-to-use training script for YOLOv8 models
ไฟล์สำหรับฝึกโมเดล YOLOv8 แบบใช้งานง่าย

Features:
1. ใช้งานง่ายด้วย command line arguments
2. รองรับโมเดลทั้งหมด (n, s, m, l, x)
3. ตรวจสอบทรัพยากรอัตโนมัติ
4. บันทึกผลลัพธ์อย่างเป็นระบบ
5. รองรับการฝึกต่อจาก checkpoint
"""

import os
import sys
import time
import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO
import torch
import psutil


class EasyTrainer:
    """คลาสสำหรับฝึกโมเดล YOLOv8 แบบใช้งานง่าย"""
    
    def __init__(self):
        self.model = None
        self.model_name = None
        self.device = None
        self.results = {}
        
    def parse_arguments(self):
        """Parse command line arguments"""
        parser = argparse.ArgumentParser(
            description='Easy YOLOv8 Training Script',
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Train YOLOv8l model
  python run_training.py --model yolov8l --epochs 100
  
  # Train YOLOv8x with custom parameters
  python run_training.py --model yolov8x --epochs 120 --batch 4 --imgsz 640
  
  # Resume training from checkpoint
  python run_training.py --model runs/detect/train/weights/last.pt --resume
  
  # Train on specific GPU
  python run_training.py --model yolov8l --device 0
  
  # Train with custom data
  python run_training.py --model yolov8l --data custom_data.yaml
            """
        )
        
        # Required arguments
        parser.add_argument('--model', type=str, required=True,
                          help='Model to train: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x, or path to .pt file')
        
        # Data arguments
        parser.add_argument('--data', type=str, 
                          default=r'D:\project