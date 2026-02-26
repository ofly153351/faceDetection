from ultralytics import YOLO
import os
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Use raw string for Windows paths to avoid escape sequence issues
model_path = r'D:\project\faceDetection\runs\detect\train4\weights\best.pt'
image_path = r'D:\project\faceDetection\Screenshot 2026-01-28 172131.png'

# Check if model file exists
if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
    print("Available model files:")
    for root, dirs, files in os.walk(r'D:\project\faceDetection\runs\detect'):
        for file in files:
            if file.endswith('.pt'):
                print(f"  - {os.path.join(root, file)}")
    exit(1)

# Check if image file exists
if not os.path.exists(image_path):
    print(f"Error: Image file not found at {image_path}")
    exit(1)

print(f"Loading model from: {model_path}")
print(f"Processing image: {image_path}")

# Load the trained model
model = YOLO(model_path)

# Make prediction with higher confidence threshold
results = model.predict(
    source=image_path,
    conf=0.7,  # Higher confidence threshold to reduce false positives
    save=True,  # Save the results
    imgsz=480,
    show=True,  # Show the results
    save_txt=True,  # Save labels as text files
    save_conf=True,  # Save confidence scores
    project=r'D:\project\faceDetection\runs\detect',
    name='predict',
    max_det=50  # Limit maximum detections
)

# Print detailed results
print("\n" + "="*50)
print("PREDICTION RESULTS")
print("="*50)

for i, result in enumerate(results):
    print(f"\n📷 Image: {os.path.basename(result.path)}")
    print(f"📐 Original size: {result.orig_shape}")
    print(f"🔍 Processed size: {result.orig_shape if hasattr(result, 'orig_shape') else 'N/A'}")

    # Load and display original image
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    # Create annotated image
    annotated_image = result.plot()

    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\n✅ Detected objects: {len(result.boxes)}")
        print("-" * 40)

        # Get class names from the model
        class_names = result.names
        print(f"Model classes: {class_names}")
        print("-" * 40)

        # Count objects by class with detailed information
        class_counts = {}
        object_details = []

        print("📋 Detailed detections:")
        print("-" * 40)

        for idx, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = class_names[class_id]
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

            # Calculate box dimensions
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height

            if class_name not in class_counts:
                class_counts[class_name] = 0
            class_counts[class_name] += 1

            object_details.append({
                'id': idx + 1,
                'class': class_name,
                'confidence': confidence,
                'bbox': bbox,
                'width': width,
                'height': height,
                'area': area
            })

            print(f"  Object {idx+1}:")
            print(f"    Class: {class_name}")
            print(f"    Confidence: {confidence:.2%}")
            print(f"    Bounding Box: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
            print(f"    Size: {width:.1f} x {height:.1f} pixels")
            print(f"    Area: {area:.1f} pixels²")
            print()

            if class_name not in class_counts:
                class_counts[class_name] = 0
            class_counts[class_name] += 1

        # Sort objects by confidence
        object_details.sort(key=lambda x: x['confidence'], reverse=True)

        print("\n🏆 Top 5 highest confidence detections:")
        print("-" * 40)
        for obj in object_details[:5]:
            print(f"  {obj['class']}: {obj['confidence']:.2%} (ID: {obj['id']})")

        print("\n📊 Summary by class:")
        print("-" * 40)
        total_objects = sum(class_counts.values())
        for class_name, count in class_counts.items():
            percentage = (count / total_objects) * 100
            print(f"  {class_name}: {count} objects ({percentage:.1f}%)")

        print(f"\n📈 Total objects detected: {total_objects}")

        # Calculate average confidence per class
        print("\n📈 Average confidence by class:")
        print("-" * 40)
        class_confidences = {}
        for obj in object_details:
            if obj['class'] not in class_confidences:
                class_confidences[obj['class']] = []
            class_confidences[obj['class']].append(obj['confidence'])

        for class_name, confidences in class_confidences.items():
            avg_confidence = sum(confidences) / len(confidences)
            print(f"  {class_name}: {avg_confidence:.2%} (based on {len(confidences)} detections)")
    else:
        print("\n❌ No objects detected with confidence ≥ 0.7")
        print("Try lowering the confidence threshold with conf=0.3 or conf=0.5")

print(f"\n💾 Results saved to: {r'D:\project\faceDetection\runs\detect\predict'}")
print(f"📁 Labels saved to: {r'D:\project\faceDetection\runs\detect\predict\labels'}")

# Display image statistics
print("\n📷 Image Analysis:")
print("-" * 40)
try:
    img = Image.open(image_path)
    print(f"  Format: {img.format}")
    print(f"  Mode: {img.mode}")
    print(f"  Size: {img.size} pixels")

    # Check if image needs resizing
    target_size = 480
    if max(img.size) > target_size:
        print(f"  ⚠️  Image was resized from {img.size} to {target_size}x{target_size}")
    else:
        print(f"  ✓ Image size is appropriate for model")

except Exception as e:
    print(f"  Error analyzing image: {e}")

print("\n" + "="*50)
print("PREDICTION COMPLETE")
print("="*50)
