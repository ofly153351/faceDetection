
from ultralytics import YOLO

# Load a COCO-pretrained YOLOv8n model
model = YOLO("yolov8n.pt")

# Train the model on the COCO8 example dataset for 80 epochs
if __name__ == '__main__':
    model.train(data='D:/Human Emotion.v2i.yolov8/data.yaml', save_period=5,epochs=80,device=0,amp=False,patience=5)
