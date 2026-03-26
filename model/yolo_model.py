from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")  # lightweight model

def detect(image_path):
    results = model(image_path)

    img = cv2.imread(image_path)

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    output_path = "output.jpg"
    cv2.imwrite(output_path, img)

    return output_path