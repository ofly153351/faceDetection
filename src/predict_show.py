import os
import cv2
from ultralytics import YOLO
import numpy as np

def main():
    print("=" * 60)
    print("YOLO OBJECT DETECTION - SIMPLE PREDICT")
    print("=" * 60)

    # 1. Load model
    model_path = r'D:\project\faceDetection\runs\detect\train4\weights\best.pt'

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Available models:")
        for root, dirs, files in os.walk(r'D:\project\faceDetection\runs\detect'):
            for file in files:
                if file.endswith('.pt'):
                    print(f"  - {os.path.join(root, file)}")
        return

    print(f"✅ Loading model: {model_path}")
    model = YOLO(model_path)
    print(f"✅ Model classes: {model.names}")

    # 2. Select image to predict
    # Try training image first
    image_path = r'D:\project\faceDetection\Screenshot 2026-01-28 172131.png'

    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        # Try any image in project
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            for root, dirs, files in os.walk('.'):
                for file in files:
                    if file.lower().endswith(ext):
                        image_path = os.path.join(root, file)
                        print(f"✅ Using image: {image_path}")
                        break
                if os.path.exists(image_path):
                    break
            if os.path.exists(image_path):
                break

    if not os.path.exists(image_path):
        print("❌ No image found for prediction")
        return

    print(f"📷 Predicting image: {image_path}")

    # 3. Make prediction
    results = model.predict(
        source=image_path,
        conf=0.5,
        imgsz=480,
        save=True,
        show=True,
        project=r'D:\project\faceDetection\runs\detect',
        name='predict_simple'
    )

    # 4. Show results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    result = results[0]

    if result.boxes is not None and len(result.boxes) > 0:
        print(f"✅ Detected {len(result.boxes)} objects")
        print(f"📊 Classes: {model.names}")

        # Count by class
        class_counts = {}
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            if class_name not in class_counts:
                class_counts[class_name] = {'count': 0, 'confidences': []}

            class_counts[class_name]['count'] += 1
            class_counts[class_name]['confidences'].append(confidence)

        print("\n📦 Objects by class:")
        for class_name, data in class_counts.items():
            avg_conf = sum(data['confidences']) / len(data['confidences'])
            print(f"  {class_name}: {data['count']} objects (avg confidence: {avg_conf:.1%})")

        # Show top 5 detections
        print("\n🏆 Top 5 detections:")
        confidences = [(i, float(box.conf[0]), model.names[int(box.cls[0])])
                      for i, box in enumerate(result.boxes)]
        confidences.sort(key=lambda x: x[1], reverse=True)

        for i, (idx, conf, cls) in enumerate(confidences[:5]):
            bbox = result.boxes[idx].xyxy[0].tolist()
            print(f"  {i+1}. {cls}: {conf:.1%} at {[int(x) for x in bbox]}")

    else:
        print("❌ No objects detected")

    print(f"\n💾 Results saved to: {r'D:\project\faceDetection\runs\detect\predict_simple'}")

    # 5. Create simple visualization
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATION")
    print("=" * 60)

    # Load original image
    img = cv2.imread(image_path)
    if img is not None:
        # Create output directory
        output_dir = r'D:\project\faceDetection\predict_results'
        os.makedirs(output_dir, exist_ok=True)

        # Create annotated image
        if result.boxes is not None and len(result.boxes) > 0:
            annotated = result.plot()

            # Save annotated image
            img_name = os.path.basename(image_path)
            output_path = os.path.join(output_dir, f"detected_{img_name}")
            cv2.imwrite(output_path, annotated)
            print(f"✅ Annotated image saved: {output_path}")

            # Save results text
            txt_path = os.path.join(output_dir, f"results_{os.path.splitext(img_name)[0]}.txt")
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(f"Detection results for: {img_name}\n")
                f.write("="*50 + "\n")
                f.write(f"Total objects: {len(result.boxes)}\n\n")

                for i, box in enumerate(result.boxes):
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])
                    bbox = box.xyxy[0].tolist()

                    f.write(f"Object {i+1}:\n")
                    f.write(f"  Class: {class_name}\n")
                    f.write(f"  Confidence: {confidence:.4f}\n")
                    f.write(f"  BBox: {bbox}\n")
                    f.write("-"*30 + "\n")

            print(f"✅ Results text saved: {txt_path}")
        else:
            print("⚠️  No objects to visualize")

    print("\n" + "=" * 60)
    print("PREDICTION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
