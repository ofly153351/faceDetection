import tkinter as tk
from tkinter import filedialog
from inference import get_model
import supervision as sv
import cv2
from PIL import Image, ImageTk

# โหลดโมเดลที่ใช้สำหรับการตรวจจับอารมณ์
model = get_model(model_id="human-emotion-gj1kb/2")

def upload_image():
    # เปิดกล่องโต้ตอบเพื่อเลือกไฟล์รูปภาพ
    image_path = filedialog.askopenfilename()
    
    if image_path:
        # โหลดรูปภาพจากที่อยู่ที่เลือก
        image = cv2.imread(image_path)

        #model ทำการทำนาย และเก็บค่าในตัวแปล result 
        results = model.infer(image)[0]
        
        # เตรียมข้อความสำหรับแสดงผลการคาดการณ์
        predictions_text = ""
        for prediction in results.predictions:
            confidence_percentage = prediction.confidence * 100  # คำนวณความมั่นใจเป็นเปอร์เซ็นต์
            predictions_text += f"Class: {prediction.class_name}, Confidence: {confidence_percentage:.2f}%\n"

        # แสดงรูปภาพต้นฉบับใน GUI
        show_image(image)

        # แสดงรูปภาพที่มีการทำเครื่องหมาย (Annotated Image)
        annotated_image = annotate_image(image, results)
        show_annotated_image(annotated_image)

        # อัปเดตข้อความแสดงผลการคาดการณ์
        predictions_label.config(text=predictions_text)

def annotate_image(image, results):
    # โหลดผลลัพธ์ไปยัง API ของ Supervision Detections
    detections = sv.Detections.from_inference(results)

    # สร้าง Annotators สำหรับการทำเครื่องหมาย
    #     #ฟังก์ชันของ Annotators:
    # การวาดกรอบ (Bounding Boxes):

    # ทำเครื่องหมายวัตถุในภาพโดยการวาดกรอบรอบๆ วัตถุที่ตรวจพบ (bounding box)
    # การเพิ่มชื่อหรือป้ายกำกับ (Labels):

    # เพิ่มชื่อหรือข้อมูลจำเพาะอื่นๆ ให้กับวัตถุที่ถูกตรวจพบ เช่น ชื่อของวัตถุและระดับความมั่นใจ (confidence) ของการตรวจจับ
    # การแสดงผลข้อมูลเพิ่มเติม:

    # นอกจากกรอบและชื่อแล้ว อาจมีการแสดงข้อมูลอื่นๆ เช่น ข้อมูลทางสถิติหรือข้อมูลเชิงพาณิชย์ที่เกี่ยวข้องกับวัตถุในภาพ
    
    bounding_box_annotator = sv.BoundingBoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    # ทำเครื่องหมายบนรูปภาพด้วยผลลัพธ์ที่เราได้
    annotated_image = bounding_box_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)

    return annotated_image

def show_image(image):
    # แปลงรูปภาพจากรูปแบบ OpenCV (BGR) เป็นรูปแบบ PIL (RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    # ปรับขนาดรูปภาพให้พอดีกับเลเบล
    pil_image = pil_image.resize((400, 300), Image.LANCZOS) 

    # แปลงรูปภาพ PIL เป็นรูปแบบ ImageTk สำหรับการแสดงใน Tkinter
    tk_image = ImageTk.PhotoImage(pil_image)

    # อัปเดตเลเบลด้วยรูปภาพ
    # image_label.config(image=tk_image)
    # image_label.image = tk_image  # เก็บอ้างอิงเพื่อป้องกันการเก็บข้อมูลเสีย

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
root.title("Emotion Detection")  # ตั้งชื่อหน้าต่าง

# สร้างปุ่มเพื่ออัปโหลดรูปภาพ
upload_button = tk.Button(root, text="Upload Image", command=upload_image)
upload_button.pack()  # เพิ่มปุ่มในหน้าต่าง

# # สร้างเลเบลสำหรับแสดงรูปภาพต้นฉบับ
# image_label = tk.Label(root)
# image_label.pack()  # เพิ่มเลเบลในหน้าต่าง

# สร้างเลเบลสำหรับแสดงรูปภาพที่ทำเครื่องหมาย
annotated_image_label = tk.Label(root)
annotated_image_label.pack()  # เพิ่มเลเบลในหน้าต่าง

# สร้างเลเบลสำหรับแสดงผลการคาดการณ์
predictions_label = tk.Label(root, text="")
predictions_label.pack()  # เพิ่มเลเบลในหน้าต่าง

# เริ่มต้นการทำงานของโปรแกรม
root.mainloop()
