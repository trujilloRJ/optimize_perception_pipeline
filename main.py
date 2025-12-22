import cv2
import pandas as pd
from tracking.tracks import Track
from common import RELEVANT_CLASSES, ROOT_DATA_DIR
import os
from ultralytics import YOLO
from custom_types import Detection

if __name__ == "__main__":
    dataset_name = "kitti_object_tracking"
    data_path = os.path.join(ROOT_DATA_DIR, dataset_name)
    img_dir = os.path.join(data_path, "data_tracking_image_2/training/image_02")
    sequences = os.listdir(img_dir)

    model = YOLO('yolov8m.pt')

    seq = sequences[0]

    seq_path = os.path.join(img_dir, seq)
    img_files = sorted(os.listdir(seq_path))
    global_track_list: list[Track] = []

    for i, img_file in enumerate(img_files):
        # load image
        img_path = os.path.join(seq_path, img_file)
        img = cv2.imread(img_path)
        
        # object detection
        results = model(img)
        res = results[0] # only one image
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)  # [x1, y1, x2, y2]
        confs = res.boxes.conf.cpu().numpy()            # Confidence scores
        clss = res.boxes.cls.cpu().numpy().astype(int)   # Class IDs
        detections: list[Detection] = []
        for box, conf, cls in zip(boxes, confs, clss):
            label = model.names[cls]
            if label in RELEVANT_CLASSES:
                detections.append(
                    {
                        "left": box[0],
                        "top": box[1],
                        "right": box[2],
                        "bottom": box[3],
                        "type": label, # type: ignore
                        "confidence": conf
                    }
                )

        # object tracking
        det_df = pd.DataFrame.from_records(detections)

        print(det_df.head(5))


        break

