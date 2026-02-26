from ultralytics import YOLO
import torch
import time
import os

def download_model_if_needed(model_name="yolov8l.pt"):
    """ดาวน์โหลดโมเดล pre-trained ถ้ายังไม่มี"""
    if not os.path.exists(model_name):
        print(f"🎯 กำลังดาวน์โหลดโมเดล {model_name} สำหรับความแม่นยำสูงสุด...")
        model = YOLO(model_name)  # จะดาวน์โหลดอัตโนมัติ
        print(f"✅ ดาวน์โหลดโมเดล {model_name} สำเร็จ!")
        return model
    else:
        print(f"✅ พบโมเดล {model_name} ในเครื่องแล้ว")
        return YOLO(model_name)

# Load YOLOv8l model for high accuracy
model = download_model_if_needed("yolov8l.pt")

# Train the model on the COCO8 example dataset for 80 epochs
if __name__ == '__main__':
    # Automatically detect and use GPU if available
    if torch.cuda.is_available():
        device = 0  # Use first GPU
        print(f"🎮 ใช้ GPU: {torch.cuda.get_device_name(0)}")
        # GPU optimized parameters for YOLOv8l
        batch_size = 8    # ลด batch size สำหรับโมเดลใหญ่
        workers = 4       # ลด workers สำหรับโมเดลใหญ่
        amp = True        # Enable AMP for GPU
    else:
        device = 'cpu'
        print("⚠️  ใช้ CPU (ไม่พบ GPU)")
        print("⚠️  หมายเหตุ: การฝึกโมเดล v8l บน CPU อาจใช้เวลานาน")
        # CPU optimized parameters for YOLOv8l
        batch_size = 2    # batch size เล็กสำหรับ CPU
        workers = 2       # workers น้อยสำหรับ CPU
        amp = False       # Disable AMP for CPU

    print(f"🎯 การฝึกโมเดล YOLOv8l (Large) สำหรับความแม่นยำสูงสุด")
    print(f"📊 พารามิเตอร์การฝึก: batch={batch_size}, workers={workers}, amp={amp}")
    print("⏳ เริ่มการฝึก...")
    start_time = time.time()

    # Train the model with optimized parameters for YOLOv8l
    model.train(
        data='./runs/detect/train4/sugarcount.v4-last-update.yolov8 (1)/data.yaml',
        save_period=10,    # เพิ่มระยะการบันทึก
        epochs=100,        # เพิ่ม epochs สำหรับการฝึกที่ละเอียด
        device=device,
        batch=batch_size,
        workers=workers,
        amp=amp,
        patience=10,       # เพิ่ม patience สำหรับโมเดลใหญ่
        verbose=True,      # Show detailed progress
        plots=True,        # Generate training plots
        cache=False,       # Disable cache to save memory
        single_cls=False,  # Multiple classes (box and sack)
        cos_lr=True,       # Cosine learning rate scheduler
        lrf=0.01,          # Final learning rate factor
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        # พารามิเตอร์เพิ่มเติมสำหรับโมเดลใหญ่
        lr0=0.01,          # Learning rate เริ่มต้น
        imgsz=640,         # ขนาดภาพ
        hsv_h=0.015,       # HSV augmentation
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,        # Flip left-right
        mosaic=1.0,        # Mosaic augmentation

        # โครงสร้างโมเดล
        dropout=0.0,       # Dropout rate

        # การบันทึก
        project='runs/detect',
        name='train_v8l',  # เปลี่ยนชื่อเป็น v8l
        exist_ok=True,     # อนุญาตให้เขียนทับได้
    )

    end_time = time.time()
    training_time = end_time - start_time

    print("\n" + "="*60)
    print("✅ การฝึกเสร็จสิ้น!")
    print("="*60)
    print(f"⏱️  เวลาที่ใช้: {training_time:.2f} วินาที ({training_time/60:.2f} นาที)")
    print(f"💾 โมเดลถูกบันทึกที่: runs/detect/train_v8l/weights/")

    # แสดงข้อมูลโมเดล
    print(f"\n🎯 โมเดล YOLOv8l (Large):")
    print(f"   • ความแม่นยำ: สูง (ประมาณ 52.9 mAP บน COCO)")
    print(f"   • ขนาดโมเดล: ~87 MB")
    print(f"   • พารามิเตอร์: 43.7 ล้าน")
    print(f"   • เหมาะสำหรับ: งานที่ต้องการความแม่นยำสูง")

    print("\n📁 ไฟล์โมเดลที่สำคัญ:")
    print("   • best.pt: โมเดลที่ดีที่สุด (ความแม่นยำสูงสุด)")
    print("   • last.pt: โมเดลล่าสุด (สำหรับฝึกต่อ)")
    print("   • ผลลัพธ์และกราฟ: อยู่ในโฟลเดอร์ runs/detect/train_v8l/")
