from ultralytics import YOLO 

model = YOLO('D:/comvision/runs/detect/train3/weights/best.pt') 

model.predict("D:/comvision/img_test/sad.jpg",conf=0.5,save=False,imgsz=480)