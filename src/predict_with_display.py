import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from pathlib import Path

class YOLOPredictor:
    def __init__(self, model_path):
        """Initialize YOLO predictor with model path"""
        self.model_path = model_path
        self.model = None
        self.class_names = None
        self.load_model()

    def load_model(self):
        """Load YOLO model and get class names"""
        print(f"🔍 Loading model from: {self.model_path}")

        if not os.path.exists(self.model_path):
            print(f"❌ Error: Model file not found at {self.model_path}")
            print("Available model files:")
            for root, dirs, files in os.walk(r'D:\project\faceDetection\runs\detect'):
                for file in files:
                    if file.endswith('.pt'):
                        print(f"  - {os.path.join(root, file)}")
            exit(1)

        self.model = YOLO(self.model_path)
        self.class_names = self.model.names
        print(f"✅ Model loaded successfully!")
        print(f"📊 Classes: {self.class_names}")
        print(f"📊 Number of classes: {len(self.class_names)}")

    def predict_image(self, image_path, conf_threshold=0.5, save_dir=None):
        """Predict objects in a single image"""
        print(f"\n📷 Processing image: {image_path}")

        if not os.path.exists(image_path):
            print(f"❌ Error: Image file not found at {image_path}")
            return None

        # Load and check image
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Error: Cannot read image file")
            return None

        original_height, original_width = img.shape[:2]
        print(f"📐 Original image size: {original_width}x{original_height}")

        # Make prediction
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            imgsz=480,
            save=False,  # We'll save manually with custom visualization
            verbose=False
        )

        if not results:
            print("❌ No prediction results")
            return None

        result = results[0]

        # Display results
        self.display_results(image_path, result, img)

        # Save visualization if save_dir is provided
        if save_dir:
            self.save_visualization(image_path, result, img, save_dir)

        return result

    def display_results(self, image_path, result, original_img):
        """Display prediction results with visualization"""
        print("\n" + "="*60)
        print("🎯 PREDICTION RESULTS")
        print("="*60)

        # Get image filename
        img_name = os.path.basename(image_path)
        print(f"📷 Image: {img_name}")

        # Create visualization
        annotated_img = self.create_visualization(original_img.copy(), result)

        # Convert BGR to RGB for display
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

        # Display images using matplotlib
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))

        # Original image
        axes[0].imshow(original_rgb)
        axes[0].set_title(f'Original Image\n{img_name}', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # Annotated image
        axes[1].imshow(annotated_rgb)
        axes[1].set_title('Detected Objects', fontsize=14, fontweight='bold')
        axes[1].axis('off')

        # Add detection statistics as text
        if result.boxes is not None and len(result.boxes) > 0:
            stats_text = self.get_statistics_text(result)
            plt.figtext(0.5, 0.01, stats_text, ha='center', fontsize=11,
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))

        plt.tight_layout()
        plt.show()

        # Print detailed results
        self.print_detailed_results(result)

    def create_visualization(self, image, result):
        """Create custom visualization with bounding boxes and labels"""
        if result.boxes is None or len(result.boxes) == 0:
            return image

        # Define colors for different classes
        colors = {
            0: (0, 255, 0),    # Green for 'box'
            1: (255, 0, 0),    # Blue for 'sack'
        }

        # Default color if class not in colors dict
        default_color = (0, 255, 255)  # Yellow

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()

            # Get color for this class
            color = colors.get(class_id, default_color)

            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            # Create label
            class_name = self.class_names[class_id]
            label = f"{class_name}: {confidence:.1%}"

            # Calculate text size
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )

            # Draw label background
            cv2.rectangle(image, (x1, y1 - text_height - 10),
                         (x1 + text_width, y1), color, -1)

            # Draw label text
            cv2.putText(image, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Add object ID (optional)
            # obj_id = str(int(box.id[0])) if box.id is not None else ""
            # if obj_id:
            #     cv2.putText(image, f"ID: {obj_id}", (x1, y2 + 20),
            #                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return image

    def get_statistics_text(self, result):
        """Generate statistics text for display"""
        if result.boxes is None or len(result.boxes) == 0:
            return "No objects detected"

        # Count objects by class
        class_counts = {}
        total_confidence = 0

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = self.class_names[class_id]

            if class_name not in class_counts:
                class_counts[class_name] = {'count': 0, 'total_confidence': 0}

            class_counts[class_name]['count'] += 1
            class_counts[class_name]['total_confidence'] += confidence
            total_confidence += confidence

        # Build statistics text
        stats_lines = []
        stats_lines.append(f"📊 DETECTION STATISTICS")
        stats_lines.append("-" * 40)
        stats_lines.append(f"Total objects detected: {len(result.boxes)}")

        for class_name, data in class_counts.items():
            avg_conf = data['total_confidence'] / data['count']
            stats_lines.append(f"{class_name}: {data['count']} objects (avg confidence: {avg_conf:.1%})")

        stats_lines.append(f"\nAverage confidence: {total_confidence/len(result.boxes):.1%}")

        return "\n".join(stats_lines)

    def print_detailed_results(self, result):
        """Print detailed detection results to console"""
        if result.boxes is None or len(result.boxes) == 0:
            print("❌ No objects detected")
            return

        print(f"\n✅ Detected {len(result.boxes)} objects:")
        print("-" * 60)

        # Group by class
        class_groups = {}
        for idx, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            class_name = self.class_names[class_id]

            if class_name not in class_groups:
                class_groups[class_name] = []

            class_groups[class_name].append({
                'id': idx + 1,
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].tolist()
            })

        # Print by class
        for class_name, objects in class_groups.items():
            print(f"\n📦 Class: {class_name} ({len(objects)} objects)")
            print("-" * 40)

            # Sort by confidence
            objects.sort(key=lambda x: x['confidence'], reverse=True)

            for obj in objects[:10]:  # Show top 10 per class
                bbox = obj['bbox']
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                area = width * height

                print(f"  Object {obj['id']}:")
                print(f"    Confidence: {obj['confidence']:.2%}")
                print(f"    BBox: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
                print(f"    Size: {width:.0f}×{height:.0f} pixels")
                print(f"    Area: {area:.0f} pixels²")

            if len(objects) > 10:
                print(f"    ... and {len(objects) - 10} more objects")

    def save_visualization(self, image_path, result, original_img, save_dir):
        """Save visualization to file"""
        os.makedirs(save_dir, exist_ok=True)

        # Create annotated image
        annotated_img = self.create_visualization(original_img.copy(), result)

        # Save image
        img_name = os.path.basename(image_path)
        save_path = os.path.join(save_dir, f"detected_{img_name}")
        cv2.imwrite(save_path, annotated_img)

        print(f"\n💾 Visualization saved to: {save_path}")

        # Save results as text file
        txt_path = os.path.join(save_dir, f"results_{os.path.splitext(img_name)[0]}.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Detection Results for: {img_name}\n")
            f.write("="*50 + "\n")

            if result.boxes is not None and len(result.boxes) > 0:
                f.write(f"Total objects detected: {len(result.boxes)}\n\n")

                for idx, box in enumerate(result.boxes):
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = self.class_names[class_id]
                    bbox = box.xyxy[0].tolist()

                    f.write(f"Object {idx + 1}:\n")
                    f.write(f"  Class: {class_name}\n")
                    f.write(f"  Confidence: {confidence:.4f}\n")
                    f.write(f"  Bounding Box: {bbox}\n")
                    f.write("-"*30 + "\n")
            else:
                f.write("No objects detected\n")

        print(f"📝 Results saved to: {txt_path}")

def main():
    """Main function to run prediction"""
    print("="*60)
    print("🎯 YOLO OBJECT DETECTION PREDICTOR")
    print("="*60)

    # Configuration
    MODEL_PATH = r'D:\project\faceDetection\runs\detect\train4\weights\best.pt'

    # Create predictor
    predictor = YOLOPredictor(MODEL_PATH)

    # Test with different images
    test_images = [
        # Try with actual training images first
        r'D:\project\faceDetection\runs\detect\train4\sugarcount.v4-last-update.yolov8 (1)\train\images\LINE_ALBUM_-25kg-_250712_11_jpg.rf.1171b20a2ede90cb16b99b3f2cd00947.jpg',
        r'D:\project\faceDetection\runs\detect\train4\sugarcount.v4-last-update.yolov8 (1)\train\images\LINE_ALBUM_-25kg-_250712_12_jpg.rf.44e0f4a2ec945908ba6ce13a17c0bdcf.jpg',

        # You can add more test images here
        # r'D:\project\faceDetection\Screenshot 2026-01-28 172131.png',
    ]

    # Create output directory
    output_dir = r'D:\project\faceDetection\predictions_output'
    os.makedirs(output_dir, exist_ok=True)

    # Process each image
    for img_path in test_images:
        if os.path.exists(img_path):
            print(f"\n{'='*60}")
            print(f"Processing: {os.path.basename(img_path)}")
            print('='*60)

            # Make prediction
            result = predictor.predict_image(
                image_path=img_path,
                conf_threshold=0.5,
                save_dir=output_dir
            )
        else:
            print(f"\n⚠️  Image not found: {img_path}")
            print("Trying alternative image...")

            # Try to find any image in the project
            import glob
            jpg_files = glob.glob(r'D:\project\faceDetection\*.jpg')
            png_files = glob.glob(r'D:\project\faceDetection\*.png')

            all_images = jpg_files + png_files
            if all_images:
                test_img = all_images[0]
                print(f"Using: {test_img}")
                result = predictor.predict_image(
                    image_path=test_img,
                    conf_threshold=0.5,
                    save_dir=output_dir
                )
            else:
                print("❌ No test images found in the project directory")

    print("\n" + "="*60)
    print("✅ PREDICTION COMPLETED")
    print("="*60)
    print(f"\n📁 All outputs saved to: {output_dir}")
    print("\nTo use with your own image, modify the 'test_images' list")
    print("or create a simple interface:")

    # Example of simple interface
    print("\n" + "-"*60)
    print("QUICK INTERFACE EXAMPLE")
    print("-"*60)
    print("""
# To predict a single image:
predictor = YOLOPredictor(MODEL_PATH)
result = predictor.predict_image(
    image_path='your_image.jpg',
    conf_threshold=0.5,
    save_dir='output_folder'
)
    """)

if __name__ == "__main__":
    main()
