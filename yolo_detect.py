from ultralytics import YOLO
import json

# Load model
model = YOLO("best.pt")

def detect(image_path):

    # Chạy nhận diện
    results = model(image_path)

    # Lấy kết quả đầu tiên
    result = results[0]

    # Bounding box
    boxes = result.boxes.xyxy.cpu().numpy()

    # Class ID
    classes = result.boxes.cls.cpu().numpy()

    # Confidence
    confs = result.boxes.conf.cpu().numpy()

    detections = []

    # Lưu từng object
    for box, cls, conf in zip(boxes, classes, confs):

        xmin, ymin, xmax, ymax = box

        detections.append({

            "xmin": float(xmin),
            "ymin": float(ymin),
            "xmax": float(xmax),
            "ymax": float(ymax),

            "class": int(cls),

            "conf": float(conf)

        })

    # Trả JSON cho MATLAB
    return json.dumps(detections)