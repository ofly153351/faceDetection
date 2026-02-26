import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO
import cv2
from PIL import Image, ImageTk
import os

# โหลดโมเดล YOLO สำหรับการตรวจจับวัตถุ
model = YOLO("yolov8n.pt")

def upload_image():
    # เปิดกล่องโต้ตอบเพื่อเลือกไฟล์รูปภาพ
    image_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
    )

    if image_path:
        # โหลดรูปภาพจากที่อยู่ที่เลือก
        image = cv2.imread(image_path)

        if image is None:
            predictions_label.config(text="ไม่สามารถโหลดรูปภาพได้")
            return

        # ทำการทำนายด้วยโมเดล YOLO
        results = model(image)[0]

        # เตรียมข้อความสำหรับแสดงผลการคาดการณ์
        predictions_text = ""

        if results.boxes is not None and len(results.boxes) > 0:
            for i, box in enumerate(results.boxes):
                # ข้อมูลจากผลลัพธ์
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].tolist()

                # ตรวจสอบว่ามีชื่อคลาสหรือไม่
                class_name = results.names[class_id] if hasattr(results, 'names') and class_id in results.names else f"Class {class_id}"

                confidence_percentage = confidence * 100
                predictions_text += f"{class_name}: {confidence_percentage:.2f}%\n"

                # วาดกรอบบนรูปภาพ
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # เพิ่มข้อความบนกรอบ
                label = f"{class_name}: {confidence_percentage:.1f}%"
                cv2.putText(image, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            predictions_text = "ไม่พบวัตถุที่ตรวจจับได้"

        # แสดงรูปภาพที่มีการทำเครื่องหมาย
        show_annotated_image(image)

        # อัปเดตข้อความแสดงผลการคาดการณ์
        predictions_label.config(text=predictions_text)

def show_annotated_image(image):
    # แปลงรูปภาพที่มีการทำเครื่องหมายจากรูปแบบ OpenCV (BGR) เป็นรูปแบบ PIL (RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    # ปรับขนาดรูปภาพที่ทำเครื่องหมายให้พอดีกับเลเบล
    pil_image = pil_image.resize((400, 300), Image.LANCZOS)

    # แปลงรูปภาพ PIL เป็นรูปแบบ ImageTk สำหรับการแสดงใน Tkinter
    tk_image = ImageTk.PhotoImage(pil_image)

    # อัปเดตเลเบลรูปภาพที่ทำเครื่องหมาย
    annotated_image_label.config(image=tk_image)
    annotated_image_label.image = tk_image  # เก็บอ้างอิงเพื่อป้องกันการเก็บข้อมูลเสีย

# สร้างหน้าต่างหลัก
root = tk.Tk()
root.title("Object Detection with YOLO")  # ตั้งชื่อหน้าต่าง
root.geometry("500x600")  # กำหนดขนาดหน้าต่าง

# สร้างเฟรมสำหรับจัดองค์ประกอบ
frame = tk.Frame(root)
frame.pack(pady=20)

# สร้างปุ่มเพื่ออัปโหลดรูปภาพ
upload_button = tk.Button(frame, text="Upload Image", command=upload_image,
                         font=("Arial", 12), bg="blue", fg="white", padx=20, pady=10)
upload_button.pack()

# สร้างเลเบลสำหรับแสดงรูปภาพที่ทำเครื่องหมาย
annotated_image_label = tk.Label(root)
annotated_image_label.pack(pady=20)

# สร้างเลเบลสำหรับแสดงผลการคาดการณ์
predictions_label = tk.Label(root, text="", font=("Arial", 12), justify="left")
predictions_label.pack(pady=20)

# สร้างเลเบลแสดงข้อมูลโมเดล
model_label = tk.Label(root, text="Using model: yolov8n.pt", font=("Arial", 10), fg="gray")
model_label.pack()

# เริ่มต้นการทำงานของโปรแกรม
root.mainloop()
