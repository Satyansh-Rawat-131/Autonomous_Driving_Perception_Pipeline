import cv2
import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path: str = "yolov8n.pt"):
        self.model = YOLO(model_path)
        # COCO IDs: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck, 9=traffic light
        self.target_classes = [0, 1, 2, 3, 5, 7, 9]
        # Classes that trigger proximity collision warnings (excludes traffic lights)
        self.hazard_classes = {0, 1, 2, 3, 5, 7}

    def process_frame(self, frame: np.ndarray, conf_threshold: float = 0.45):
        """Runs YOLOv8 inference and estimates relative distance for road agents."""
        results = self.model(
            frame,
            conf=conf_threshold,
            classes=self.target_classes,
            verbose=False,
        )[0]

        annotated_frame = frame.copy()
        detections = []
        warning_triggered = False
        frame_height = frame.shape[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])

            # Approximate relative distance (meters) from bounding box vertical span
            box_height = max(y2 - y1, 1)
            rel_distance = round((frame_height / box_height) * 2.5, 1)

            # Highlight close hazards in red
            is_close_hazard = rel_distance < 6.0 and cls_id in self.hazard_classes
            color = (0, 0, 255) if is_close_hazard else (0, 200, 255)
            if is_close_hazard:
                warning_triggered = True

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated_frame,
                f"{label} {rel_distance}m",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            detections.append({
                "Object": label,
                "Confidence": round(conf, 2),
                "Est. Distance (m)": rel_distance,
            })

        return annotated_frame, detections, warning_triggered