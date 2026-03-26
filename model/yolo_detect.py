from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def detect(image_path):
    results = model(image_path)
    results[0].show()