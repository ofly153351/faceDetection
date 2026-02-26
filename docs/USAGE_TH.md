# 📖 เอกสารวิธีการใช้โปรเจค Face Detection

## 🎯 ภาพรวมโปรเจค

โปรเจคนี้เป็นระบบตรวจจับวัตถุด้วยโมเดล YOLOv8 (You Only Look Once version 8) ที่ประกอบด้วยฟีเจอร์ครบวงจร:
- การฝึกโมเดล (Training)
- การทำนายผล (Prediction)
- หน้าจอผู้ใช้แบบกราฟิก (GUI)

## 📁 โครงสร้างโปรเจค

```
faceDetection/
├── 📁 src/                    # โค้ดต้นฉบับ
│   ├── app.py                # แอปพลิเคชัน GUI ด้วย Tkinter
│   ├── train.py              # สคริปต์ฝึกโมเดล
│   ├── predict.py            # สคริปต์ทำนายผลแบบละเอียด
│   ├── predict_simple.py     # สคริปต์ทำนายผลแบบง่าย
│   ├── predict_with_display.py # ทำนายผลพร้อมแสดงภาพ
│   ├── predict_show.py       # สคริปต์ทำนายผลแบบเร็ว
│   └── run_training.py       # สคริปต์ฝึกโมเดลแบบใช้ง่าย
├── 📁 models/                # ไฟล์โมเดล
│   ├── yolov8n.pt           # โมเดล YOLOv8 Nano (เล็ก)
│   └── yolov8l.pt           # โมเดล YOLOv8 Large (ใหญ่)
├── 📁 data/                  # ข้อมูลและรูปภาพ
├── 📁 outputs/               # ผลลัพธ์
├── 📁 runs/                  # ผลการฝึกโมเดล
├── 📁 docs/                  # เอกสาร
├── 📁 configs/              # ไฟล์คอนฟิก
├── 📁 scripts/              # สคริปต์ยูทิลิตี้
└── README.md                # เอกสารหลัก
```

## 🚀 การเริ่มต้นใช้งาน

### 1. ติดตั้งแพ็คเกจที่จำเป็น

```bash
# ติดตั้งแพ็คเกจทั้งหมด
pip install ultralytics opencv-python pillow torch torchvision matplotlib

# หรือติดตั้งทีละแพ็คเกจ
pip install ultralytics     # โมเดล YOLOv8
pip install opencv-python   # ประมวลผลภาพ
pip install pillow          # จัดการรูปภาพ
pip install torch torchvision # เรียนรู้เชิงลึก
pip install matplotlib      # แสดงผลกราฟ
```

### 2. ตรวจสอบการติดตั้ง

```python
# ทดสอบการติดตั้ง
python -c "from ultralytics import YOLO; print('✅ YOLOv8 ติดตั้งสำเร็จ')"
python -c "import cv2; print(f'✅ OpenCV version: {cv2.__version__}')"
python -c "import torch; print(f'✅ PyTorch version: {torch.__version__}')"
```

## 🏋️‍♂️ การฝึกโมเดล

### วิธีที่ 1: ใช้สคริปต์ฝึกโมเดลพื้นฐาน

```bash
# ฝึกโมเดลด้วย GPU (ถ้ามี)
python src/train.py

# ฝึกโมเดลด้วย CPU
python src/train.py --device cpu
```

### วิธีที่ 2: ใช้สคริปต์ฝึกโมเดลแบบใช้ง่าย

```bash
# ฝึกโมเดล YOLOv8l ด้วย 100 epochs
python src/run_training.py --model yolov8l --epochs 100

# ฝึกโมเดล YOLOv8n ด้วย 50 epochs
python src/run_training.py --model yolov8n --epochs 50

# ฝึกโมเดลด้วยข้อมูล custom
python src/run_training.py --model yolov8l --data custom_data.yaml

# ฝึกโมเดลต่อจาก checkpoint
python src/run_training.py --model runs/detect/train/weights/last.pt --resume
```

### พารามิเตอร์การฝึก

| พารามิเตอร์ | ค่าเริ่มต้น | คำอธิบาย |
|------------|------------|----------|
| `epochs` | 100 | จำนวนรอบการฝึก |
| `batch_size` | Auto | ขนาด batch (ปรับตามฮาร์ดแวร์) |
| `imgsz` | 640 | ขนาดภาพ |
| `conf` | 0.7 | ค่าความมั่นใจขั้นต่ำ |
| `device` | Auto | อุปกรณ์ (cuda/cpu) |
| `workers` | Auto | จำนวน worker threads |

## 🔍 การทำนายผล

### 1. ทำนายผลแบบพื้นฐาน

```bash
# ใช้สคริปต์ทำนายผลแบบง่าย
python src/predict_simple.py

# ใช้สคริปต์ทำนายผลแบบละเอียด
python src/predict.py
```

### 2. ทำนายผลพร้อมแสดงภาพ

```bash
# ทำนายผลพร้อมแสดงภาพผลลัพธ์
python src/predict_with_display.py

# ทำนายผลแบบเร็ว
python src/predict_show.py
```

### 3. ทำนายผลด้วยโค้ด Python

```python
from ultralytics import YOLO
import cv2

# โหลดโมเดล
model = YOLO("models/yolov8n.pt")

# ทำนายผลจากไฟล์ภาพ
results = model.predict(
    source="data/your_image.jpg",
    conf=0.5,      # ค่าความมั่นใจขั้นต่ำ
    save=True,     # บันทึกผลลัพธ์
    show=True,     # แสดงผลลัพธ์
    imgsz=640      # ขนาดภาพ
)

# แสดงผลลัพธ์
for result in results:
    print(f"พบวัตถุ: {len(result.boxes)} ชิ้น")
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names[class_id]
        print(f"  - {class_name}: {confidence:.1%}")
```

## 🖥️ การใช้แอปพลิเคชัน GUI

### เริ่มต้นใช้งาน GUI

```bash
# เปิดแอปพลิเคชัน
python src/app.py
```

### ฟีเจอร์ของ GUI

1. **อัปโหลดรูปภาพ** - คลิกปุ่ม "Upload Image" เพื่อเลือกรูป
2. **ตรวจจับวัตถุอัตโนมัติ** - โมเดลจะตรวจจับวัตถุทันที
3. **แสดงผลความมั่นใจ** - แสดงเปอร์เซ็นต์ความมั่นใจของแต่ละวัตถุ
4. **แสดงภาพที่มีกรอบ** - แสดงภาพพร้อมกรอบ bounding boxes
5. **ข้อมูลโมเดล** - แสดงข้อมูลโมเดลที่ใช้

### หน้าจอ GUI

```
┌─────────────────────────────────────┐
│     Object Detection with YOLO      │
├─────────────────────────────────────┤
│                                     │
│        [ Upload Image ]             │
│                                     │
│  ┌────────────────────────────┐    │
│  │                            │    │
│  │    ภาพที่มีกรอบวัตถุ       │    │
│  │                            │    │
│  └────────────────────────────┘    │
│                                     │
│  box: 95.2%                        │
│  sack: 87.5%                       │
│  box: 82.1%                        │
│                                     │
│  Using model: yolov8n.pt           │
└─────────────────────────────────────┘
```

## 📊 การจัดการข้อมูล

### โครงสร้างข้อมูลการฝึก

```
data/
├── train/           # ข้อมูลฝึก
│   ├── images/     # รูปภาพฝึก
│   └── labels/     # ฉลากฝึก
├── val/            # ข้อมูลตรวจสอบ
│   ├── images/     # รูปภาพตรวจสอบ
│   └── labels/     # ฉลากตรวจสอบ
└── test/           # ข้อมูลทดสอบ
    ├── images/     # รูปภาพทดสอบ
    └── labels/     # ฉลากทดสอบ
```

### รูปแบบไฟล์ฉลาก (YOLO format)

```
<class_id> <x_center> <y_center> <width> <height>
```

ตัวอย่าง:
```
0 0.5 0.5 0.2 0.3   # box ที่กลางภาพ
1 0.7 0.3 0.1 0.2   # sack ที่ตำแหน่งขวาบน
```

## ⚙️ การตั้งค่าโมเดล

### เลือกโมเดลที่เหมาะสม

| โมเดล | ขนาด | ความแม่นยำ | ความเร็ว | การใช้งาน |
|-------|------|------------|----------|----------|
| **yolov8n** | ~6MB | 37.3 mAP | ⚡ เร็วมาก | แอป real-time |
| **yolov8s** | ~22MB | 44.9 mAP | ⚡ เร็ว | การใช้งานทั่วไป |
| **yolov8m** | ~50MB | 50.2 mAP | 🐢 ปานกลาง | ความแม่นยำปานกลาง |
| **yolov8l** | ~87MB | 52.9 mAP | 🐢 ช้า | ความแม่นยำสูง |
| **yolov8x** | ~170MB | 53.9 mAP | 🐢 ช้ามาก | ความแม่นยำสูงสุด |

### การตั้งค่าพารามิเตอร์

ในไฟล์ `src/train.py`:

```python
# การตั้งค่าสำหรับ GPU
if torch.cuda.is_available():
    batch_size = 8      # ลดขนาด batch สำหรับโมเดลใหญ่
    workers = 4         # ลด workers สำหรับโมเดลใหญ่
    amp = True          # เปิดใช้งาน AMP

# การตั้งค่าสำหรับ CPU
else:
    batch_size = 2      # ขนาด batch เล็กสำหรับ CPU
    workers = 2         # workers น้อยสำหรับ CPU
    amp = False         # ปิดใช้งาน AMP
```

## 📈 การตรวจสอบผลลัพธ์

### ผลลัพธ์การฝึก

```
runs/detect/train_v8l/
├── weights/
│   ├── best.pt        # โมเดลที่ดีที่สุด
│   └── last.pt        # โมเดลล่าสุด
├── results.png        # กราฟผลการฝึก
├── confusion_matrix.png # เมทริกซ์ความสับสน
├── val_batch0_labels.jpg # ตัวอย่างฉลาก
├── val_batch0_pred.jpg   # ตัวอย่างการทำนาย
└── args.yaml          # พารามิเตอร์การฝึก
```

### ผลลัพธ์การทำนาย

```
outputs/predict_results/
├── detected_image.jpg      # ภาพที่มีกรอบวัตถุ
├── results_image.txt       # ผลลัพธ์แบบข้อความ
├── image_comparison.jpg    # เปรียบเทียบภาพเดิม vs ตรวจจับ
└── image_overlay.jpg       # ภาพที่มี overlay โปร่งใส
```

## 🔧 การแก้ไขปัญหา

### ปัญหาทั่วไป

1. **โมเดลไม่พบ**
   ```bash
   # โมเดลจะดาวน์โหลดอัตโนมัติ
   python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt')"
   ```

2. **หน่วยความจำไม่พอ**
   ```python
   # ลด batch size
   model.train(batch=4, workers=2)
   
   # ลดขนาดภาพ
   model.train(imgsz=320)
   ```

3. **GPU ไม่ทำงาน**
   ```python
   # ตรวจสอบ GPU
   import torch
   print(f"GPU available: {torch.cuda.is_available()}")
   print(f"GPU count: {torch.cuda.device_count()}")
   
   # ใช้ CPU แทน
   model.train(device='cpu')
   ```

4. **ข้อผิดพลาดเกี่ยวกับภาพ**
   ```python
   # ตรวจสอบไฟล์ภาพ
   import cv2
   img = cv2.imread("path/to/image.jpg")
   if img is None:
       print("⚠️ ไม่สามารถอ่านไฟล์ภาพได้")
   ```

### โหมดดีบัก

```python
# เปิดโหมด verbose
model.train(verbose=True)
model.predict(verbose=True)

# ตรวจสอบข้อมูลโมเดล
print(f"Classes: {model.names}")
print(f"Model size: {model.model}")
```

## 🚀 เคล็ดลับการใช้งาน

### เพิ่มความเร็ว

1. **ใช้ GPU**: เปิดใช้งาน CUDA สำหรับความเร็วเพิ่ม 10 เท่า
2. **ลดขนาดภาพ**: ใช้ imgsz=320 สำหรับความเร็วสูง
3. **ใช้โมเดลเล็ก**: ใช้ yolov8n สำหรับ real-time
4. **ปรับ batch size**: ปรับตามหน่วยความจำที่มี

### เพิ่มความแม่นยำ

1. **ใช้โมเดลใหญ่**: ใช้ yolov8l หรือ yolov8x
2. **เพิ่ม epochs**: เพิ่มจำนวนรอบการฝึก
3. **เพิ่มข้อมูล**: ใช้ข้อมูลฝึกที่หลากหลาย
4. **ปรับ augmentation**: เพิ่มการ augment ข้อมูล

### การบันทึกและโหลดโมเดล

```python
# บันทึกโมเดล
model.save("my_custom_model.pt")

# โหลดโมเดลที่บันทึกไว้
custom_model = YOLO("my_custom_model.pt")

# ฝึกโมเดลต่อ
custom_model.train(resume=True)
```

## 📱 การใช้งานกับแอปพลิเคชันอื่น

### ใช้งานกับเว็บแอป

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
model = YOLO("models/yolov8n.pt")

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    
    results = model(img)
    detections = []
    
    for result in results:
        for box in result.boxes:
            detections.append({
                'class': result.names[int(box.cls[0])],
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].tolist()
            })
    
    return jsonify({'detections': detections})

if __name__ == '__main__':
    app.run(debug=True)
```

### ใช้งานกับวิดีโอ

```python
import cv2
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")

# เปิดวิดีโอ
cap = cv2.VideoCapture("video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # ทำนายผล
    results = model(frame)
    
    # วาดกรอบ
    annotated_frame = results[0].plot()
    
    # แสดงผล
    cv2.imshow('YOLOv8 Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## 📚 ทรัพยากรเพิ่มเติม

### เอกสารอ้างอิง
- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)

### ตัวอย่างโค้ด
- [ตัวอย่างการฝึก](https://github.com/ultralytics/ultralytics)
- [ตัวอย่างการทำนาย](https://docs.ultralytics.com/modes/predict/)
- [ตัวอย่าง GUI](https://docs.ultralytics.com/integrations/tkinter/)

### ชุมชน
- [Ultralytics Discord](https://discord.gg/ultralytics)
- [GitHub Issues](https://github.com/ultralytics/ultralytics/issues)
- [Stack Overflow](https://stackoverflow.com/questions/tagged/ultralytics)

---

## 📞 การติดต่อและสนับสนุน

หากพบปัญหาในการใช้งาน:
1. ตรวจสอบส่วนการแก้ไขปัญหา
2. อ่านเอกสารของ Ultralytics
3. สอบถามในชุมชน Discord
4. รายงาน issue บน GitHub

**Happy Coding!** 🚀