import os
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import time

class SimpleYOLOPredictor:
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

    def predict_and_save(self, image_path, conf_threshold=0.5, output_dir=None):
        """Predict objects in image and save results"""
        print(f"\n📷 Processing image: {image_path}")

        if not os.path.exists(image_path):
            print(f"❌ Error: Image file not found at {image_path}")
            return None

        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Error: Cannot read image file")
            return None

        original_height, original_width = img.shape[:2]
        print(f"📐 Original image size: {original_width}x{original_height}")

        # Start timing
        start_time = time.time()

        # Make prediction
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            imgsz=480,
            save=False,  # We'll save manually
            verbose=False
        )

        inference_time = time.time() - start_time

        if not results:
            print("❌ No prediction results")
            return None

        result = results[0]

        # Create output directory
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(image_path), "predictions")
        os.makedirs(output_dir, exist_ok=True)

        # Get image filename without extension
        img_name = os.path.basename(image_path)
        img_stem = Path(img_name).stem

        # 1. Save annotated image
        annotated_img = self.create_annotated_image(img.copy(), result)
        annotated_path = os.path.join(output_dir, f"{img_stem}_detected.jpg")
        cv2.imwrite(annotated_path, annotated_img)
        print(f"💾 Annotated image saved to: {annotated_path}")

        # 2. Save results as text file
        txt_path = os.path.join(output_dir, f"{img_stem}_results.txt")
        self.save_results_to_txt(result, txt_path, img_name, inference_time)
        print(f"📝 Results saved to: {txt_path}")

        # 3. Save comparison image (original vs detected)
        comparison_path = os.path.join(output_dir, f"{img_stem}_comparison.jpg")
        self.save_comparison_image(img, annotated_img, comparison_path)
        print(f"🔄 Comparison image saved to: {comparison_path}")

        # 4. Save detection overlay (transparent boxes)
        overlay_path = os.path.join(output_dir, f"{img_stem}_overlay.jpg")
        self.save_overlay_image(img, result, overlay_path)
        print(f"🎨 Detection overlay saved to: {overlay_path}")

        # Print summary to console
        self.print_summary(result, inference_time)

        return {
            'result': result,
            'annotated_path': annotated_path,
            'txt_path': txt_path,
            'comparison_path': comparison_path,
            'overlay_path': overlay_path
        }

    def create_annotated_image(self, image, result):
        """Create image with bounding boxes and labels"""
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

        return image

    def save_results_to_txt(self, result, txt_path, img_name, inference_time):
        """Save detection results to text file"""
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("YOLO OBJECT DETECTION RESULTS\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Image: {img_name}\n")
            f.write(f"Inference time: {inference_time:.3f} seconds\n")
            f.write("-" * 60 + "\n\n")

            if result.boxes is None or len(result.boxes) == 0:
                f.write("No objects detected\n")
            else:
                f.write(f"Total objects detected: {len(result.boxes)}\n\n")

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

                # Write by class
                for class_name, objects in class_groups.items():
                    f.write(f"\n{'='*40}\n")
                    f.write(f"CLASS: {class_name} ({len(objects)} objects)\n")
                    f.write('='*40 + "\n\n")

                    # Sort by confidence
                    objects.sort(key=lambda x: x['confidence'], reverse=True)

                    for obj in objects:
                        bbox = obj['bbox']
                        width = bbox[2] - bbox[0]
                        height = bbox[3] - bbox[1]
                        area = width * height

                        f.write(f"Object {obj['id']}:\n")
                        f.write(f"  Confidence: {obj['confidence']:.4f} ({obj['confidence']:.1%})\n")
                        f.write(f"  Bounding Box: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]\n")
                        f.write(f"  Width: {width:.1f} pixels\n")
                        f.write(f"  Height: {height:.1f} pixels\n")
                        f.write(f"  Area: {area:.1f} pixels²\n")
                        f.write("-" * 30 + "\n")

                # Summary statistics
                f.write("\n" + "=" * 60 + "\n")
                f.write("SUMMARY STATISTICS\n")
                f.write("=" * 60 + "\n\n")

                total_confidence = 0
                for class_name, objects in class_groups.items():
                    avg_conf = sum(obj['confidence'] for obj in objects) / len(objects)
                    f.write(f"{class_name}: {len(objects)} objects, Avg confidence: {avg_conf:.3f} ({avg_conf:.1%})\n")
                    total_confidence += sum(obj['confidence'] for obj in objects)

                if len(result.boxes) > 0:
                    overall_avg = total_confidence / len(result.boxes)
                    f.write(f"\nOverall average confidence: {overall_avg:.3f} ({overall_avg:.1%})\n")

    def save_comparison_image(self, original_img, annotated_img, output_path):
        """Save side-by-side comparison image"""
        # Resize images to same height if needed
        h1, w1 = original_img.shape[:2]
        h2, w2 = annotated_img.shape[:2]

        if h1 != h2:
            # Resize annotated image to match original height
            scale = h1 / h2
            new_w = int(w2 * scale)
            annotated_img = cv2.resize(annotated_img, (new_w, h1))
            h2, w2 = annotated_img.shape[:2]

        # Create comparison image
        comparison = np.zeros((max(h1, h2), w1 + w2 + 20, 3), dtype=np.uint8)
        comparison[:h1, :w1] = original_img
        comparison[:h2, w1 + 20:w1 + 20 + w2] = annotated_img

        # Add labels
        cv2.putText(comparison, "Original", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison, "Detected", (w1 + 30, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imwrite(output_path, comparison)

    def save_overlay_image(self, original_img, result, output_path):
        """Save image with semi-transparent detection overlay"""
        overlay = original_img.copy()

        if result.boxes is not None and len(result.boxes) > 0:
            # Create transparent overlay
            overlay_layer = np.zeros_like(original_img, dtype=np.uint8)

            # Define colors with transparency
            colors = {
                0: (0, 255, 0, 100),    # Green for 'box' with transparency
                1: (255, 0, 0, 100),    # Blue for 'sack' with transparency
            }
            default_color = (0, 255, 255, 100)  # Yellow with transparency

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()

                # Get color for this class
                color = colors.get(class_id, default_color)

                # Draw semi-transparent rectangle
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(overlay_layer, (x1, y1), (x2, y2), color[:3], -1)

                # Draw solid border
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color[:3], 2)

                # Add label
                class_name = self.class_names[class_id]
                label = f"{class_name}: {confidence:.1%}"

                (text_width, text_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )

                # Draw label background
                cv2.rectangle(overlay, (x1, y1 - text_height - 10),
                             (x1 + text_width, y1), color[:3], -1)

                # Draw label text
                cv2.putText(overlay, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Blend overlay
            overlay = cv2.addWeighted(overlay, 0.7, overlay_layer, 0.3, 0)

        cv2.imwrite(output_path, overlay)

    def print_summary(self, result, inference_time):
        """Print detection summary to console"""
        print("\n" + "="*60)
        print("📊 DETECTION SUMMARY")
        print("="*60)

        if result.boxes is None or len(result.boxes) == 0:
            print("❌ No objects detected")
            return

        print(f"✅ Total objects detected: {len(result.boxes)}")
        print(f"⏱️  Inference time: {inference_time:.3f} seconds")
        print(f"⚡ Speed: {inference_time/len(result.boxes)*1000:.1f} ms per object")

        # Count by class
        class_counts = {}
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = self.class_names[class_id]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        print("\n📦 Objects by class:")
        for class_name, count in class_counts.items():
            percentage = (count / len(result.boxes)) * 100
            print(f"  {class_name}: {count} objects ({percentage:.1f}%)")

        # Confidence statistics
        confidences = [float(box.conf[0]) for box in result.boxes]
        avg_confidence = np.mean(confidences)
        max_confidence = np.max(confidences)
        min_confidence = np.min(confidences)

        print(f"\n🎯 Confidence statistics:")
        print(f"  Average: {avg_confidence:.3f} ({avg_confidence:.1%})")
        print(f"  Maximum: {max_confidence:.3f} ({max_confidence:.1%})")
        print(f"  Minimum: {min_confidence:.3f} ({min_confidence:.1%})")

def main():
    """Main function"""
    print("="*60)
    print("🎯 SIMPLE YOLO PREDICTOR - SAVE IMAGES WITHOUT DISPLAY")
    print("="*60)

    # Configuration
    MODEL_PATH = r'D:\project\faceDetection\runs\detect\train4\weights\best.pt'

    # Create predictor
    predictor = SimpleYOLOPredictor(MODEL_PATH)

    # Test images - use actual training images
    test_images = [
        r'D:\project\faceDetection\runs\detect\train4\sugarcount.v4-last-update.yolov8 (1)\train\images\LINE_ALBUM_-25kg-_250712_11_jpg.rf.1171b20a2ede90cb16b99b3f2cd00947.jpg',
        r'D:\project\faceDetection\runs\detect\train4\sugarcount.v4-last-update.yolov8 (1)\train\images\LINE_ALBUM_-25kg-_250712_12_jpg.rf.44e0f4a2ec945908ba6ce13a17c0bdcf.jpg',
    ]

    # Or use a single test image
    single_test_image = r'D:\project\faceDetection\Screenshot 2026-01-28 172131.png'

    # Choose which image to process
    images_to_process = test_images  # Change to [single_test_image] to test with screenshot

    for img_path in images_to_process:
        if os.path.exists(img_path):
            print(f"\n{'='*60}")
            print(f"🔄 Processing: {os.path.basename(img_path)}")
            print('='*60)

            # Make prediction and save results
            results = predictor.predict_and_save(
                image_path=img_path,
                conf_threshold=0.5,
                output_dir=r'D:\project\faceDetection\predictions_output'
            )

            if results:
                print(f"\n✅ Processing complete!")
                print(f"📁 Output files saved in: {os.path.dirname(results['annotated_path'])}")
        else:
            print(f"\n⚠️  Image not found: {img_path}")

    print("\n" + "="*60)
    print("✅ ALL PREDICTIONS COMPLETED")
    print("="*60)

    # Instructions for custom use
    print("\n📋 HOW TO USE WITH YOUR OWN IMAGE:")
    print("""
1. Create predictor:
   predictor = SimpleYOLOPredictor('path/to/model.pt')

2. Predict and save:
   results = predictor.predict_and_save(
       image_path='your_image.jpg',
       conf_threshold=0.5,
       output_dir='output_folder'
   )

3. Output files created:
   - image_detected.jpg      (Image with bounding boxes)
   - image_results.txt       (Detailed detection results)
   - image_comparison.jpg    (Original vs detected side-by-side)
   - image_overlay.jpg       (Image with transparent overlay)
""")
